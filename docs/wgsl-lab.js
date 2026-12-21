/* ==========================================================================
   RattleGPU — WGSL Compiler Lab
   --------------------------------------------------------------------------
   The page is a thin renderer. Every artifact it shows — tokens, AST,
   semantic program, Naga-style IR, validation summary, emitted WGSL, error
   stage/message/line/column, round-trip stability — comes from the JSON
   report returned by docs/rattle_core.wasm (the real wgpu-rattle crate
   compiled to wasm32-unknown-unknown). There is no JS compiler here.

   Raw wasm ABI (tools/rattle-wasm/src/lib.rs):
     alloc(len) -> ptr
     dealloc(ptr, len)
     compile(src_ptr, src_len) -> report_ptr
     result_len() -> report_byte_length
     free_result(ptr, len)
     version_ptr() / version_len()
   ========================================================================== */
(function () {
  'use strict';

  // ------------------------------------------------------------------------
  // 1. Presets
  // ------------------------------------------------------------------------

  var PRESETS = [
    {
      id: 'particles',
      name: 'Particles',
      title: 'Compute · particle update',
      expect: 'compiles · stable',
      tone: 'ok',
      focus: 'emit',
      blurb: 'A particle update over a storage buffer: structs, a uniform, a helper function, arrayLength, an early return, and one load/store per invocation.',
      source: `// Particle update — one invocation per particle, one storage buffer.
struct Particle {
    position: vec2<f32>,
    velocity: vec2<f32>,
    life: f32,
    seed: f32,
};

struct SimParams {
    dt: f32,
    drag: f32,
    bounds: vec2<f32>,
};

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<uniform> params: SimParams;

const GRAVITY: vec2<f32> = vec2<f32>(0.0, -9.81);

fn respawn(i: u32) -> Particle {
    let h = f32(i) * 0.6180339;
    return Particle(
        vec2<f32>(0.0, params.bounds.y),
        vec2<f32>(h, 2.0 + h),
        1.0 + h,
        h,
    );
}

@compute @workgroup_size(8, 8, 1)
fn simulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&particles)) { return; }
    var p = particles[i];
    p.life = p.life - params.dt;
    if (p.life <= 0.0) {
        p = respawn(i);
    } else {
        p.velocity = p.velocity + GRAVITY * params.dt;
        p.velocity = p.velocity * (1.0 - params.drag * params.dt);
        p.position = p.position + p.velocity * params.dt;
        if (p.position.y < -params.bounds.y) {
            p.position.y = params.bounds.y;
            p.velocity.y = -p.velocity.y * 0.5;
        }
    }
    particles[i] = p;
}
`,
    },
    {
      id: 'textured',
      name: 'Textured',
      title: 'Vertex + fragment · textured quad',
      expect: 'compiles · stable',
      tone: 'ok',
      focus: 'emit',
      blurb: 'A fullscreen triangle and a textured fragment shader: two entry points, @location IO, a sampled texture, a sampler, and a uniform camera.',
      source: `// Fullscreen triangle + textured fragment shader.
struct Camera {
    tint: vec4<f32>,
    scroll: vec2<f32>,
    exposure: f32,
};

struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) shade: f32,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var albedo: texture_2d<f32>;
@group(0) @binding(2) var tex_sampler: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    var out: VertexOutput;
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    out.clip = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y) + camera.scroll;
    out.shade = 0.35 + 0.65 * x;
    return out;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let tex = textureSample(albedo, tex_sampler, input.uv);
    let vignette = 1.0 - 0.35 * length(input.uv - vec2<f32>(0.5, 0.5));
    let rgb = tex.rgb * camera.tint.rgb * (input.shade * vignette * camera.exposure);
    return vec4<f32>(rgb, tex.a);
}
`,
    },
    {
      id: 'switch',
      name: 'Switch',
      title: 'Switch · material classifier',
      expect: 'compiles · stable',
      tone: 'ok',
      focus: 'emit',
      blurb: 'Switch/case/default end-to-end: u32 multi-selector cases, const case values, a helper function that returns from inside a switch, and a default fallback.',
      source: `// Material classifier: u32 multi-selector cases, const cases and a default.
const GLOSSY: u32 = 3u;
const METAL: u32 = 7u;

struct Material {
    kind: u32,
    roughness: f32,
    metallic: f32,
    pad: f32,
};

fn classify(kind: u32) -> f32 {
    switch kind {
        case 0u, 1u: { return 0.05; }
        case GLOSSY: { return 0.30; }
        case METAL, 8u: { return 0.85; }
        default: { return 0.50; }
    }
}

@group(0) @binding(0) var<storage, read_write> materials: array<Material>;

@compute @workgroup_size(4)
fn shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&materials)) { return; }
    var m = materials[i];
    switch m.kind {
        case 0u: {
            m.roughness = classify(0u);
            m.metallic = 0.0;
            break;
        }
        case 1u, 2u: {
            m.roughness = 0.25;
            m.metallic = 0.0;
            break;
        }
        case GLOSSY, METAL: {
            m.roughness = classify(m.kind);
            m.metallic = 1.0;
            break;
        }
        default: {
            m.roughness = 0.5;
            m.metallic = 0.0;
            break;
        }
    }
    materials[i] = m;
}
`,
    },
    {
      id: 'overrides',
      name: 'Overrides',
      title: 'Overrides · workgroup tiling',
      expect: 'compiles · stable',
      tone: 'ok',
      focus: 'emit',
      blurb: 'Pipeline-overridable constants: @id, an override-sized workgroup array, a workgroup-size override expression, and a barrier before reduction.',
      source: `// Overridable dispatch: WORKGROUP sizes the grid, COUNT sizes workgroup storage.
override WORKGROUP: u32;
@id(7) override COUNT: u32;
override SCALE: f32 = 0.5f;

const BASE: u32 = 2u;
var<workgroup> values: array<f32, COUNT>;

@compute @workgroup_size(WORKGROUP, BASE, 1)
fn reduce(@builtin(local_invocation_index) li: u32) {
    let index = li % 4u;
    values[index] = SCALE * f32(li);
    workgroupBarrier();
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < COUNT; k++) {
        acc = acc + values[k];
    }
    values[index] = acc * 0.5;
}
`,
    },
    {
      id: 'directives',
      name: 'Directives',
      title: 'Module directives · enable + diagnostic',
      expect: 'compiles · stable',
      tone: 'ok',
      focus: 'emit',
      blurb: 'Module directives (v0.8.0): enable primitive_index; and diagnostic(off, derivative_uniformity);. The fragment uses @builtin(primitive_index) and both directives survive parse, semantics, IR, emit and round-trip.',
      source: `// Module directives — enable the primitive_index extension and silence a derivative rule.
enable primitive_index;
diagnostic(off, derivative_uniformity);

@fragment
fn fs(@builtin(primitive_index) pid: u32) -> @location(0) vec4<f32> {
    let hue = f32(pid & 7u) / 8.0;
    return vec4<f32>(hue, 1.0 - hue, 0.5 + 0.25 * hue, 1.0);
}
`,
    },
    {
      id: 'directive-gating',
      name: 'Directive gating',
      title: 'Directive gating · primitive_index without enable',
      expect: 'semantics error · BuiltinRequiresExtension',
      tone: 'error',
      focus: 'semantics',
      blurb: 'The same fragment without the enable directive. The extension-gated @builtin(primitive_index) is rejected at the Semantics stage with a span on the builtin attribute; add enable primitive_index; and it compiles.',
      source: `// Directive gating: without the enable directive the same fragment is rejected.
// Add "enable primitive_index;" above it and this module compiles.
@fragment
fn fs(@builtin(primitive_index) pid: u32) -> @location(0) vec4<f32> {
    let hue = f32(pid & 7u) / 8.0;
    return vec4<f32>(hue, 1.0 - hue, 0.5 + 0.25 * hue, 1.0);
}
`,
    },
    {
      id: 'parse-error',
      name: 'Parse error',
      title: 'Parse error · missing semicolon',
      expect: 'parse error · line 13',
      tone: 'error',
      focus: 'ast',
      blurb: 'The parser stops at a missing semicolon and points at the next token with a real source span. Tokens are still available; the AST and later stages are not reached.',
      source: `// Parse error: the var declaration is missing its semicolon.
struct Particle {
    position: vec2<f32>,
    life: f32,
};

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;

@compute @workgroup_size(8)
fn tick(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    var p = particles[i]
    p.life = p.life - 0.016;
    particles[i] = p;
}
`,
    },
    {
      id: 'semantic-error',
      name: 'Semantic error',
      title: 'Semantic error · two type mismatches',
      expect: 'semantics error · 2 diagnostics',
      tone: 'error',
      focus: 'semantics',
      blurb: 'The parser accepts the module; the type checker reports both mismatches at once, each with its own span. Click a diagnostic to select it in the editor.',
      source: `// Semantic error: the type checker reports both mismatches at once.
struct Light {
    color: vec3<f32>,
    intensity: f32,
};

@group(0) @binding(0) var<storage, read_write> lights: array<Light>;

@compute @workgroup_size(8)
fn shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    var light = lights[i];
    light.intensity = vec3<f32>(1.0, 0.5, 0.25);
    let gain: i32 = 2.0;
    lights[i] = light;
}
`,
    },
    {
      id: 'validate-error',
      name: 'Validate error',
      title: 'Validate error · float depth sample level',
      expect: 'validate error · IR-level',
      tone: 'error',
      focus: 'validation',
      blurb: 'The front end accepts this shader, but the IR validator rejects a float depth sample level. The diagnostic has no source span — it addresses entity handles.',
      source: `// Validation error: the front end accepts this shader, but the IR validator
// rejects a float depth sample level. Depth textures need an integer level.
@group(0) @binding(0) var depth_tex: texture_depth_2d;
@group(0) @binding(1) var tex_sampler: sampler;

@fragment
fn fs(@location(0) uv: vec2<f32>) -> @builtin(frag_depth) f32 {
    return textureSampleLevel(depth_tex, tex_sampler, uv, 0.0);
}
`,
    },
    {
      id: 'roundtrip-drift',
      name: 'Round-trip drift',
      title: 'Round-trip drift · valid, text differs',
      expect: 'compiles · unstable',
      tone: 'warn',
      focus: 'roundtrip',
      blurb: 'Valid on both passes, but recompiling the emitted WGSL moves a let temporary inside the loop. Both passes are valid — the round-trip badge records the textual drift.',
      source: `// Round-trip drift: valid on both passes. The emitter hoists the let
// temporary before the loop; recompiling the emitted WGSL places it inside.
var<private> x: i32 = 5i;

@compute @workgroup_size(1)
fn cs() {
    let t = x;
    while (t > 0i) {
        x = x - 1i;
    }
}
`,
    },
  ];

  // ------------------------------------------------------------------------
  // 2. Static metadata
  // ------------------------------------------------------------------------

  var STAGE_META = {
    tokens: {
      index: '01',
      title: 'Token stream',
      blurb: 'Identifiers, keywords, numeric literals with suffixes, punctuation and template-list brackets — each carrying a byte span that maps to line:column.',
    },
    ast: {
      index: '02',
      title: 'Syntax tree',
      blurb: 'The parsed module: module directives (enable / requires / diagnostic), declarations, attributes, types, statements and expressions. Every node is a real wgsl_parser AST node; labels are source-span slices.',
    },
    semantics: {
      index: '03',
      title: 'Resolved program',
      blurb: 'Name resolution, module directives (and extension gating), type checking, structure layout and constant folding from SemanticProgram::check — the checked program the lowerer consumes.',
    },
    ir: {
      index: '04',
      title: 'Naga-style IR module',
      blurb: 'Directives plus typed arenas and handle-indexed functions from wgsl_lower::lower_module: types, globals, expressions, named temporaries and entry points.',
    },
    validation: {
      index: '05',
      title: 'Validation result',
      blurb: 'naga_validate::validate_module checks capabilities, layouts, bindings, entry-point IO, stage masks and global use, returning a ModuleInfo.',
    },
    emit: {
      index: '06',
      title: 'Emitted WGSL',
      blurb: 'Canonical WGSL emitted from the validated IR by wgsl_emit::emit_validated: structured control flow, explicit temporaries, hex float literals.',
    },
    roundtrip: {
      index: '07',
      title: 'Round-trip stability',
      blurb: 'roundtrip_wgsl compiles the emitted WGSL a second time and compares both emissions byte-for-byte: Roundtrip::wgsl_stable().',
    },
  };

  var TOKEN_KIND_LABEL = {
    ident: 'identifier',
    keyword: 'keyword',
    number: 'number',
    punct: 'punct',
    reserved: 'reserved',
    string: 'string',
    doc: 'doc comment',
  };

  var REQUIRED_EXPORTS = ['alloc', 'dealloc', 'compile', 'result_len', 'free_result'];
  var WASM_URL = 'rattle_core.wasm';
  var AUTO_RUN_MS = 340;

  // ------------------------------------------------------------------------
  // 3. State + DOM
  // ------------------------------------------------------------------------

  var state = {
    presetId: 'particles',
    dirty: false,
    stage: 'emit',
    report: null,
    lastRunSource: '',
    lastRunMs: 0,
    wasm: null,
    wasmInfo: null,
    wasmError: null,
    ready: false,
    rawJson: '',
  };

  var encoder = new TextEncoder();
  var decoder = new TextDecoder();
  var autoTimer = 0;
  var toastTimer = 0;

  var els = {};

  function $(id) {
    return document.getElementById(id);
  }

  function cacheEls() {
    var ids = [
      'wasm-pill', 'wasm-pill-text', 'version-eyebrow', 'footer-version',
      'hero-bytes', 'hero-sha',
      'preset-tag', 'preset-bar', 'preset-note', 'editor-shell', 'gutter',
      'editor-highlight', 'editor', 'editor-stat', 'modified-tag', 'auto-run',
      'reset-btn', 'run-btn', 'run-label',
      'verdict-heading', 'rt-badge', 'time-badge', 'verdict-card',
      'stage-rail', 'stage-body', 'stage-kicker', 'stage-title', 'stage-blurb',
      'stage-method', 'stage-summary',
      'raw-drawer', 'raw-size', 'raw-copy-btn', 'raw-json',
      'fact-bytes', 'fact-sha', 'fact-version', 'fact-exports', 'fact-boot',
      'toast',
    ];
    ids.forEach(function (id) {
      els[id] = $(id);
    });
    els.wasmPill = els['wasm-pill'];
    els.wasmPillText = els['wasm-pill-text'];
    els.versionEyebrow = els['version-eyebrow'];
    els.footerVersion = els['footer-version'];
    els.heroBytes = els['hero-bytes'];
    els.heroSha = els['hero-sha'];
    els.presetTag = els['preset-tag'];
    els.presetBar = els['preset-bar'];
    els.presetNote = els['preset-note'];
    els.editorShell = els['editor-shell'];
    els.gutter = els.gutter;
    els.highlight = els['editor-highlight'];
    els.editor = els.editor;
    els.editorStat = els['editor-stat'];
    els.modifiedTag = els['modified-tag'];
    els.autoRun = els['auto-run'];
    els.resetBtn = els['reset-btn'];
    els.runBtn = els['run-btn'];
    els.runLabel = els['run-label'];
    els.verdictHeading = els['verdict-heading'];
    els.rtBadge = els['rt-badge'];
    els.timeBadge = els['time-badge'];
    els.verdictCard = els['verdict-card'];
    els.stageRail = els['stage-rail'];
    els.stageBody = els['stage-body'];
    els.stageKicker = els['stage-kicker'];
    els.stageTitle = els['stage-title'];
    els.stageBlurb = els['stage-blurb'];
    els.stageMethod = els['stage-method'];
    els.stageSummary = els['stage-summary'];
    els.rawDrawer = els['raw-drawer'];
    els.rawSize = els['raw-size'];
    els.rawCopyBtn = els['raw-copy-btn'];
    els.rawJson = els['raw-json'];
    els.factBytes = els['fact-bytes'];
    els.factSha = els['fact-sha'];
    els.factVersion = els['fact-version'];
    els.factExports = els['fact-exports'];
    els.factBoot = els['fact-boot'];
    els.toast = els.toast;
  }

  // ------------------------------------------------------------------------
  // 4. Small utilities
  // ------------------------------------------------------------------------

  function esc(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, function (ch) {
      return ch === '&' ? '&amp;' : ch === '<' ? '&lt;' : ch === '>' ? '&gt;' : ch === '"' ? '&quot;' : '&#39;';
    });
  }

  function fmtInt(n) {
    return Number(n).toLocaleString('en-US');
  }

  function fmtBytes(n) {
    if (n == null) return '—';
    if (n >= 1048576) return (n / 1048576).toFixed(2) + ' MB';
    if (n >= 1024) return (n / 1024).toFixed(1) + ' KB';
    return n + ' B';
  }

  function pad2(n) {
    return String(n).padStart(2, '0');
  }

  function pluralWord(count, singular, plural) {
    return count === 1 ? singular : plural;
  }

  function countLines(text) {
    if (!text) return 0;
    var parts = String(text).split('\n');
    if (String(text).charAt(String(text).length - 1) === '\n') parts.pop();
    return parts.length;
  }

  function lineStarts(text) {
    var starts = [0];
    var re = /\r\n|[\n\r\v\f\u0085\u2028\u2029]/g;
    var match;
    while ((match = re.exec(text)) !== null) {
      starts.push(match.index + match[0].length);
    }
    return starts;
  }

  function lineTextAt(text, line) {
    var starts = lineStarts(text);
    if (line < 1 || line > starts.length) return '';
    var start = starts[line - 1];
    var end = line < starts.length ? starts[line] : text.length;
    return text.slice(start, end).replace(/\r\n$|[\n\r\v\f\u0085\u2028\u2029]$/, '');
  }

  function positionToIndex(text, line, column) {
    var starts = lineStarts(text);
    var idx = Math.min(Math.max(line - 1, 0), starts.length - 1);
    var start = starts[idx];
    var end = idx + 1 < starts.length ? starts[idx + 1] : text.length;
    var lineText = text.slice(start, end).replace(/\r\n$|[\n\r\v\f\u0085\u2028\u2029]$/, '');
    var chars = Array.from(lineText).slice(0, Math.max(0, column - 1));
    return start + chars.join('').length;
  }

  function errorRange(error, text) {
    if (!error || !error.hasSpan || error.line == null) return null;
    var start = positionToIndex(text, error.line, error.column || 1);
    var end = positionToIndex(text, error.endLine || error.line, error.endColumn || (error.column || 1) + 1);
    if (end <= start) end = Math.min(text.length, start + 1);
    return [start, end];
  }

  function errorLines(report, source) {
    var set = {};
    if (!report || !report.error || report.ok) return set;
    var list = report.error.errors || [report.error];
    list.forEach(function (item) {
      if (item.hasSpan && item.line != null) set[item.line] = true;
    });
    return set;
  }

  function toast(message) {
    if (!els.toast) return;
    els.toast.textContent = message;
    els.toast.classList.add('is-show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      els.toast.classList.remove('is-show');
    }, 1900);
  }

  function scrollToStagePanel() {
    var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    var target = document.querySelector('.stage-panel');
    if (target) target.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
  }

  // ------------------------------------------------------------------------
  // 5. WGSL syntax highlighter (presentation only — not a compiler)
  // ------------------------------------------------------------------------

  var WGSL_KEYWORDS = {
    alias: 1, break: 1, case: 1, const: 1, const_assert: 1, continue: 1, continuing: 1,
    default: 1, diagnostic: 1, discard: 1, else: 1, enable: 1, false: 1, for: 1, fn: 1,
    if: 1, let: 1, loop: 1, override: 1, requires: 1, return: 1, struct: 1, switch: 1,
    true: 1, var: 1, while: 1,
  };

  var WGSL_TYPES = {
    bool: 1, f16: 1, f32: 1, f64: 1, i16: 1, i32: 1, i64: 1, u16: 1, u32: 1, u64: 1,
    array: 1, atomic: 1, ptr: 1,
    vec2: 1, vec3: 1, vec4: 1,
    mat2x2: 1, mat2x3: 1, mat2x4: 1, mat3x2: 1, mat3x3: 1, mat3x4: 1,
    mat4x2: 1, mat4x3: 1, mat4x4: 1,
    sampler: 1, sampler_comparison: 1,
    texture_1d: 1, texture_2d: 1, texture_2d_array: 1, texture_3d: 1,
    texture_cube: 1, texture_cube_array: 1, texture_multisampled_2d: 1,
    texture_depth_2d: 1, texture_depth_2d_array: 1, texture_depth_cube: 1,
    texture_depth_cube_array: 1, texture_depth_multisampled_2d: 1,
    texture_storage_1d: 1, texture_storage_2d: 1, texture_storage_2d_array: 1,
    texture_storage_3d: 1, texture_external: 1,
  };

  var WGSL_BUILTINS = {
    abs: 1, acos: 1, all: 1, any: 1, arrayLength: 1, asin: 1, atan: 1, atan2: 1,
    atomicAdd: 1, atomicAnd: 1, atomicCompareExchangeWeak: 1, atomicExchange: 1,
    atomicLoad: 1, atomicMax: 1, atomicMin: 1, atomicOr: 1, atomicStore: 1,
    atomicSub: 1, atomicXor: 1, ceil: 1, clamp: 1, cos: 1, cosh: 1, cross: 1,
    degrees: 1, determinant: 1, distance: 1, dot: 1, dpdx: 1, dpdy: 1, exp: 1,
    exp2: 1, faceForward: 1, floor: 1, fract: 1, fwidth: 1, inverseSqrt: 1,
    length: 1, log: 1, log2: 1, max: 1, min: 1, mix: 1, modf: 1, normalize: 1,
    pow: 1, radians: 1, reflect: 1, refract: 1, round: 1, saturate: 1, select: 1,
    sign: 1, sin: 1, sinh: 1, smoothstep: 1, sqrt: 1, step: 1, storageBarrier: 1,
    tan: 1, tanh: 1, textureBarrier: 1, textureDimensions: 1, textureGather: 1,
    textureGatherCompare: 1, textureLoad: 1, textureNumLayers: 1,
    textureNumLevels: 1, textureNumSamples: 1, textureSample: 1,
    textureSampleBias: 1, textureSampleCompare: 1, textureSampleCompareLevel: 1,
    textureSampleGrad: 1, textureSampleLevel: 1, textureStore: 1, transpose: 1,
    trunc: 1, workgroupBarrier: 1, workgroupUniformLoad: 1,
  };

  var NUMBER_RE = /^(?:0[xX][0-9a-fA-F]+(?:\.[0-9a-fA-F]+)?(?:[pP][+-]?\d+)?|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)[fhiu]?/;
  var IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]*/;
  var ATTR_RE = /^@[A-Za-z_][A-Za-z0-9_]*/;
  var WS_RE = /^\s+/;
  var STRING_RE = /^(?:"(?:\\[\s\S]|[^"\\])*")/;

  function nextNonSpace(text, from) {
    for (var i = from; i < text.length; i++) {
      var ch = text[i];
      if (ch !== ' ' && ch !== '\t' && ch !== '\n' && ch !== '\r') return ch;
    }
    return '';
  }

  /** Split WGSL text into classified chunks. Concatenation === input. */
  function tokenizeWGSL(code) {
    var chunks = [];
    var i = 0;
    var n = code.length;
    while (i < n) {
      var rest = code.slice(i);
      var ch = code[i];

      if (ch === '/' && code[i + 1] === '/') {
        var eol = i + 2;
        while (eol < n && code[eol] !== '\n' && code[eol] !== '\r') eol++;
        chunks.push({ type: 'comment', text: code.slice(i, eol) });
        i = eol;
        continue;
      }

      if (ch === '/' && code[i + 1] === '*') {
        var close = code.indexOf('*/', i + 2);
        var stop = close === -1 ? n : close + 2;
        chunks.push({ type: 'comment', text: code.slice(i, stop) });
        i = stop;
        continue;
      }

      if (ch === '"') {
        var sm = STRING_RE.exec(rest);
        if (sm) {
          chunks.push({ type: 'string', text: sm[0] });
          i += sm[0].length;
          continue;
        }
      }

      if (ch === '@') {
        var am = ATTR_RE.exec(rest);
        if (am) {
          chunks.push({ type: 'attribute', text: am[0] });
          i += am[0].length;
          continue;
        }
      }

      var ws = WS_RE.exec(rest);
      if (ws) {
        chunks.push({ type: 'space', text: ws[0] });
        i += ws[0].length;
        continue;
      }

      var nm = NUMBER_RE.exec(rest);
      if (nm && (ch >= '0' && ch <= '9' || (ch === '.' && rest.length > 1 && rest[1] >= '0' && rest[1] <= '9'))) {
        chunks.push({ type: 'number', text: nm[0] });
        i += nm[0].length;
        continue;
      }

      var idm = IDENT_RE.exec(rest);
      if (idm) {
        var word = idm[0];
        var after = nextNonSpace(code, i + word.length);
        var type = 'ident';
        if (WGSL_KEYWORDS[word]) type = 'keyword';
        else if (WGSL_TYPES[word]) type = 'type';
        else if (WGSL_BUILTINS[word] && after === '(') type = 'builtin';
        else if (after === '(') type = 'function';
        else if (word[0] >= 'A' && word[0] <= 'Z') type = 'type';
        chunks.push({ type: type, text: word });
        i += word.length;
        continue;
      }

      chunks.push({ type: 'punct', text: ch });
      i += 1;
    }
    return chunks;
  }

  function splitChunkByMarks(text, absStart, marks) {
    var absEnd = absStart + text.length;
    var pieces = [];
    var cursor = 0;
    for (var k = 0; k < marks.length; k++) {
      var a = Math.max(marks[k][0], absStart);
      var b = Math.min(marks[k][1], absEnd);
      if (b <= a) continue;
      if (a - absStart > cursor) pieces.push({ text: text.slice(cursor, a - absStart), mark: false });
      pieces.push({ text: text.slice(a - absStart, b - absStart), mark: true });
      cursor = b - absStart;
    }
    if (cursor < text.length) pieces.push({ text: text.slice(cursor), mark: false });
    return pieces.length ? pieces : [{ text: text, mark: false }];
  }

  /** Highlight WGSL into HTML. `marks` are [startIndex, endIndex] spans to emphasise. */
  function highlightWGSL(code, marks) {
    marks = (marks || []).slice().sort(function (a, b) { return a[0] - b[0]; });
    var chunks = tokenizeWGSL(code);
    var out = '';
    var pos = 0;
    for (var i = 0; i < chunks.length; i++) {
      var chunk = chunks[i];
      var start = pos;
      var end = pos + chunk.text.length;
      if (marks.length) {
        var pieces = splitChunkByMarks(chunk.text, start, marks);
        for (var k = 0; k < pieces.length; k++) {
          out += '<span class="tok-' + chunk.type + (pieces[k].mark ? ' err-mark' : '') + '">' + esc(pieces[k].text) + '</span>';
        }
      } else {
        out += '<span class="tok-' + chunk.type + '">' + esc(chunk.text) + '</span>';
      }
      pos = end;
    }
    return out;
  }

  // ------------------------------------------------------------------------
  // 6. Editor: presets, gutter, highlight overlay, scrolling, jump-to-span
  // ------------------------------------------------------------------------

  function currentPreset() {
    for (var i = 0; i < PRESETS.length; i++) if (PRESETS[i].id === state.presetId) return PRESETS[i];
    return PRESETS[0];
  }

  function renderPresetBar() {
    var html = '';
    for (var i = 0; i < PRESETS.length; i++) {
      var preset = PRESETS[i];
      var active = preset.id === state.presetId;
      html += '<button type="button" class="preset' + (active ? ' is-active' : '') + '" data-preset="' + esc(preset.id) + '" data-tone="' + esc(preset.tone) + '" aria-pressed="' + (active ? 'true' : 'false') + '" title="' + esc(preset.title + ' — ' + preset.expect) + '">' +
        '<span class="preset-dot" aria-hidden="true"></span>' + esc(preset.name) + '</button>';
    }
    els.presetBar.innerHTML = html;
  }

  function renderPresetNote() {
    var preset = currentPreset();
    var tone = preset.tone === 'error' ? 'is-error' : preset.tone === 'warn' ? 'is-warn' : 'is-ok';
    els.presetNote.innerHTML = '<span class="preset-expect ' + tone + '">' + esc(preset.expect) + '</span>' + esc(preset.blurb);
    els.presetTag.textContent = (state.dirty ? 'modified · ' : 'preset · ') + preset.id;
    var modified = state.dirty;
    els.modifiedTag.textContent = modified ? 'modified' : 'preset';
    els.modifiedTag.classList.toggle('is-modified', modified);
  }

  function editorMarksAndLines() {
    var source = els.editor.value;
    var marks = [];
    var errLineSet = {};
    if (state.report && state.lastRunSource === source && !state.report.ok && state.report.error) {
      var list = state.report.error.errors || [state.report.error];
      for (var i = 0; i < list.length; i++) {
        var range = errorRange(list[i], source);
        if (range) marks.push(range);
        if (list[i].hasSpan && list[i].line != null) errLineSet[list[i].line] = true;
      }
    }
    return { marks: marks, errLineSet: errLineSet };
  }

  function renderEditor() {
    var source = els.editor.value;
    var lines = source.split(/\r\n|[\n\r\v\f\u0085\u2028\u2029]/);
    var info = editorMarksAndLines();

    var gutter = '';
    for (var i = 0; i < lines.length; i++) {
      gutter += '<span class="gutter-line' + (info.errLineSet[i + 1] ? ' is-error' : '') + '">' + (i + 1) + '</span>';
    }
    els.gutter.innerHTML = gutter;
    els.highlight.innerHTML = highlightWGSL(source, info.marks);

    var bytes = encoder.encode(source).length;
    els.editorStat.textContent = lines.length + ' line' + (lines.length === 1 ? '' : 's') + ' · ' + fmtBytes(bytes);
    syncEditorScroll();
  }

  function syncEditorScroll() {
    if (!els.editor) return;
    els.gutter.scrollTop = els.editor.scrollTop;
    els.highlight.scrollTop = els.editor.scrollTop;
    els.highlight.scrollLeft = els.editor.scrollLeft;
  }

  function jumpToSpan(line, column, endLine, endColumn) {
    var text = els.editor.value;
    var start = positionToIndex(text, line, column || 1);
    var end = endLine ? positionToIndex(text, endLine, endColumn || column || 1) : start;
    if (end <= start) end = Math.min(text.length, start + 1);
    els.editor.focus({ preventScroll: true });
    els.editor.setSelectionRange(start, end);
    var style = window.getComputedStyle(els.editor);
    var lineHeight = parseFloat(style.lineHeight) || 22;
    var target = Math.max(0, (line - 1) * lineHeight - els.editor.clientHeight * 0.3);
    els.editor.scrollTop = target;
    syncEditorScroll();
    // If the editor is outside the viewport, bring it just into view.
    var rect = els.editorShell.getBoundingClientRect();
    if (rect.bottom < 80 || rect.top > window.innerHeight - 80) {
      els.editorShell.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }

  function applyPreset(id, options) {
    options = options || {};
    var preset = null;
    for (var i = 0; i < PRESETS.length; i++) if (PRESETS[i].id === id) preset = PRESETS[i];
    if (!preset) preset = PRESETS[0];
    state.presetId = preset.id;
    state.dirty = false;
    state.stage = preset.focus || 'emit';
    els.editor.value = preset.source;
    els.editor.scrollTop = 0;
    els.editor.scrollLeft = 0;
    state.lastRunSource = '';
    if (options.updateUrl !== false) {
      try {
        var url = new URL(window.location.href);
        url.searchParams.set('preset', preset.id);
        window.history.replaceState(null, '', url.toString());
      } catch (error) { /* ignore */ }
    }
    renderPresetBar();
    renderPresetNote();
    renderEditor();
  }

  function handleEditorInput() {
    var preset = currentPreset();
    state.dirty = els.editor.value !== preset.source;
    renderPresetNote();
    renderEditor();
    scheduleAutoRun();
  }

  function selectPreset(id) {
    applyPreset(id);
    runPipeline({ reason: 'preset' });
  }

  function resetPreset() {
    var preset = currentPreset();
    els.editor.value = preset.source;
    state.dirty = false;
    state.lastRunSource = '';
    renderPresetNote();
    renderEditor();
    runPipeline({ reason: 'manual' });
  }

  function insertTextAtCursor(text) {
    els.editor.focus();
    var inserted = false;
    try {
      inserted = document.execCommand('insertText', false, text);
    } catch (error) {
      inserted = false;
    }
    if (!inserted) {
      var start = els.editor.selectionStart;
      var end = els.editor.selectionEnd;
      els.editor.setRangeText(text, start, end, 'end');
      handleEditorInput();
    }
  }

  function scheduleAutoRun() {
    if (!els.autoRun.checked || !state.wasm) return;
    clearTimeout(autoTimer);
    autoTimer = setTimeout(function () {
      runPipeline({ reason: 'auto' });
    }, AUTO_RUN_MS);
  }

  // ------------------------------------------------------------------------
  // 7. WASM: load, compile, report
  // ------------------------------------------------------------------------

  function readVersion(ex) {
    try {
      if (typeof ex.version_ptr === 'function' && typeof ex.version_len === 'function') {
        var n = ex.version_len();
        var ptr = ex.version_ptr();
        return decoder.decode(new Uint8Array(ex.memory.buffer, ptr, n));
      }
    } catch (error) { /* fall through */ }
    return '0.9.0';
  }

  function sha256Hex(buffer) {
    if (!window.crypto || !window.crypto.subtle) return Promise.resolve('');
    return window.crypto.subtle.digest('SHA-256', buffer).then(function (digest) {
      var bytes = new Uint8Array(digest);
      var out = '';
      for (var i = 0; i < bytes.length; i++) out += bytes[i].toString(16).padStart(2, '0');
      return out;
    }).catch(function () {
      return '';
    });
  }

  /** Compile source inside the wasm module and parse the JSON report it returns. */
  function compileInWasm(source) {
    var ex = state.wasm;
    var input = encoder.encode(source);
    var inPtr = ex.alloc(input.length);
    if (!inPtr) throw new Error('wasm alloc() returned a null pointer');
    new Uint8Array(ex.memory.buffer, inPtr, input.length).set(input);
    var outPtr = 0;
    try {
      outPtr = ex.compile(inPtr, input.length);
    } finally {
      ex.dealloc(inPtr, input.length);
    }
    if (!outPtr) throw new Error('wasm compile() returned a null pointer');
    var length = ex.result_len();
    if (!length) throw new Error('wasm result_len() returned 0');
    var text;
    try {
      text = decoder.decode(new Uint8Array(ex.memory.buffer, outPtr, length));
    } finally {
      ex.free_result(outPtr, length);
    }
    return JSON.parse(text);
  }

  function updateWasmInfo() {
    var info = state.wasmInfo;
    if (!info) return;
    els.heroBytes.textContent = fmtBytes(info.size);
    els.heroBytes.title = fmtInt(info.size) + ' bytes (' + fmtBytes(info.size) + ')';
    els.heroSha.textContent = info.sha ? info.sha.slice(0, 16) + '…' : 'unavailable';
    els.heroSha.title = info.sha || '';
    els.factBytes.textContent = fmtInt(info.size) + ' bytes · ' + fmtBytes(info.size);
    els.factSha.textContent = info.sha || 'unavailable';
    els.factSha.title = info.sha || '';
    els.factVersion.textContent = 'wgpu-rattle v' + info.version + ' · wasm32-unknown-unknown';
    els.factExports.textContent = (info.exports || []).join(' · ');
    els.factBoot.textContent = info.bootMs.toFixed(1) + ' ms · fetch + instantiate';
    if (els.versionEyebrow) els.versionEyebrow.textContent = 'RattleGPU v' + info.version;
    if (els.footerVersion) els.footerVersion.textContent = 'RattleGPU v' + info.version;
  }

  function setWasmPill(kind, text) {
    els.wasmPill.classList.remove('is-loading', 'is-ready', 'is-error');
    els.wasmPill.classList.add('is-' + kind);
    els.wasmPillText.textContent = text;
  }

  async function bootWasm() {
    setWasmPill('loading', 'Booting WASM…');
    els.runBtn.disabled = true;
    var started = performance.now();
    try {
      var response = await fetch(WASM_URL, { cache: 'no-store' });
      if (!response.ok) throw new Error('HTTP ' + response.status + ' while fetching ' + WASM_URL);
      var buffer = await response.arrayBuffer();
      var size = buffer.byteLength;
      var sha = await sha256Hex(buffer);
      var instantiated = await WebAssembly.instantiate(buffer, {});
      var ex = instantiated.instance.exports;
      for (var i = 0; i < REQUIRED_EXPORTS.length; i++) {
        if (typeof ex[REQUIRED_EXPORTS[i]] !== 'function') {
          throw new Error('wasm is missing required export: ' + REQUIRED_EXPORTS[i]);
        }
      }
      if (!ex.memory || !(ex.memory.buffer instanceof ArrayBuffer)) {
        throw new Error('wasm is missing the memory export');
      }
      var bootMs = performance.now() - started;
      state.wasm = ex;
      state.wasmInfo = {
        size: size,
        sha: sha,
        version: readVersion(ex),
        bootMs: bootMs,
        exports: Object.keys(ex).filter(function (key) { return typeof ex[key] === 'function'; }),
      };
      state.wasmError = null;
      updateWasmInfo();
      setWasmPill('ready', 'WASM ready · ' + fmtBytes(size));
      els.runBtn.disabled = false;
      runPipeline({ reason: 'initial' });
      state.ready = true;
      document.documentElement.dataset.labReady = '1';
    } catch (error) {
      showWasmFailure(error);
    }
  }

  function showWasmFailure(error) {
    state.wasmError = String(error && error.message ? error.message : error);
    state.ready = false;
    document.documentElement.dataset.labReady = 'error';
    setWasmPill('error', 'WASM unavailable');
    els.runBtn.disabled = true;
    els.heroBytes.textContent = 'unavailable';
    els.heroSha.textContent = 'unavailable';
    els.factBytes.textContent = 'unavailable';
    els.factSha.textContent = 'unavailable';
    els.factVersion.textContent = 'unavailable';
    els.factExports.textContent = 'unavailable';
    els.factBoot.textContent = 'unavailable';
    els.verdictHeading.textContent = 'WASM unavailable';
    els.rtBadge.textContent = 'round-trip —';
    els.rtBadge.className = 'badge is-skipped';
    els.timeBadge.textContent = '— ms';
    els.stageRail.innerHTML = '';
    els.verdictCard.className = 'verdict verdict-error';
    els.verdictCard.innerHTML =
      '<div class="verdict-icon" aria-hidden="true">✕</div>' +
      '<div class="verdict-main">' +
      '<p class="verdict-kicker">Setup problem</p>' +
      '<p class="verdict-msg"><span class="kind-chip">load error</span>Could not load <code>rattle_core.wasm</code>: ' + esc(state.wasmError) + '</p>' +
      '<p class="verdict-footnote">The Lab needs the wasm module next to this page. Serve <code>docs/</code> over HTTP — for example <code>python3 -m http.server -d docs 8000</code> — then open <code>http://localhost:8000/wgsl-lab.html</code>. Opening the file directly with <code>file://</code> cannot fetch the module.</p>' +
      '<p class="verdict-footnote"><button type="button" class="btn btn-xs" data-reload>Reload the page</button></p>' +
      '</div>';
    els.stageKicker.textContent = 'STAGE — · SETUP';
    els.stageTitle.textContent = 'The wasm module did not load';
    els.stageBlurb.textContent = 'This Lab refuses to fall back to JavaScript: without rattle_core.wasm there is no compiler to show.';
    els.stageMethod.textContent = 'docs/rattle_core.wasm';
    els.stageSummary.textContent = 'unavailable';
    els.stageBody.innerHTML =
      '<div class="empty-state"><div class="empty-icon" aria-hidden="true">∅</div>' +
      '<div class="empty-title">No wasm, no compiler</div>' +
      '<p>Run <code>scripts/build-wasm.sh</code> to produce <code>docs/rattle_core.wasm</code>, then serve <code>docs/</code> over HTTP and reload this page.</p>' +
      '<div class="empty-actions"><button type="button" class="btn btn-xs" data-reload>Reload</button></div></div>';
  }

  // ------------------------------------------------------------------------
  // 8. Verdict rendering
  // ------------------------------------------------------------------------

  function setBadge(el, text, kind) {
    el.textContent = text;
    el.className = 'badge' + (kind ? ' is-' + kind : '');
  }

  function stageHeading(stageId) {
    switch (stageId) {
      case 'tokens': return 'Lex error';
      case 'ast': return 'Parse error';
      case 'semantics': return 'Semantics error';
      case 'ir': return 'Lowering error';
      case 'validation': return 'Validation error';
      case 'emit': return 'Emit error';
      case 'roundtrip': return 'Round-trip error';
      default: return 'Compile error';
    }
  }

  function entryPointsInline(report) {
    var eps = (report.semantics && report.semantics.entryPoints) || [];
    if (!eps.length) return 'no entry points';
    return eps.map(function (ep) {
      var wg = ep.workgroupSize ? ' · workgroup ' + ep.workgroupSize.join('×') : '';
      return esc(ep.name) + ' · ' + esc(ep.stage) + wg;
    }).join(' &nbsp;|&nbsp; ');
  }

  function snippetHtml(error, source) {
    if (!error || !error.hasSpan || error.line == null || !source) return '';
    var lineText = lineTextAt(source, error.line);
    var chars = Array.from(lineText);
    var col = Math.max(1, error.column || 1);
    var endCol = error.endLine === error.line ? Math.max(col, error.endColumn || col) : chars.length + 1;
    var before = chars.slice(0, col - 1).join('');
    var marked = chars.slice(col - 1, Math.max(col - 1, endCol - 1)).join('');
    if (!marked) marked = chars[col - 1] || ' ';
    var after = chars.slice(Math.max(col - 1, endCol - 1)).join('');
    var pad = before.replace(/[^\t]/g, ' ');
    var carets = '^'.repeat(Math.max(1, Array.from(marked).length));
    return '<pre class="snippet" aria-label="Source excerpt for the error at line ' + error.line + ', column ' + error.column + '">' +
      esc(before) + '<span class="snippet-mark">' + esc(marked) + '</span>' + esc(after) + '\n' +
      esc(pad) + '<span class="snippet-caret">' + carets + '</span></pre>';
  }

  function errorRowHtml(error) {
    var loc = error.hasSpan ? (error.line + ':' + error.column) : (error.context ? 'IR' : '—');
    var jump = '';
    if (error.hasSpan && error.line != null) {
      jump = ' data-jump-line="' + error.line + '" data-jump-column="' + (error.column || 1) + '"' +
        ' data-jump-end-line="' + (error.endLine || error.line) + '" data-jump-end-column="' + (error.endColumn || error.column || 1) + '"';
    }
    var tag = error.hasSpan && error.line != null ? 'button' : 'div';
    var type = tag === 'button' ? ' type="button"' : '';
    return '<' + tag + type + ' class="error-row"' + jump + '>' +
      '<span class="error-loc">' + esc(loc) + '</span>' +
      (error.kind ? '<span class="error-kind">' + esc(String(error.kind).slice(0, 28)) + '</span>' : '') +
      '<span class="error-msg">' + esc(error.message || '') + '</span>' +
      '</' + tag + '>';
  }

  function errorListHtml(error) {
    var list = (error && error.errors) || [];
    if (list.length < 2) return '';
    var rows = '';
    for (var i = 0; i < list.length; i++) rows += errorRowHtml(list[i]);
    return '<p class="verdict-footnote">' + list.length + ' diagnostics — click one to select its span in the editor.</p>' +
      '<ul class="error-list">' + rows + '</ul>';
  }

  function renderVerdict(report, ms) {
    var heading = els.verdictHeading;
    var card = els.verdictCard;
    var rt = report.roundtrip;
    var stages = report.stages || [];
    var errorStage = null;
    for (var i = 0; i < stages.length; i++) if (stages[i].status === 'error') { errorStage = stages[i]; break; }

    if (!rt) setBadge(els.rtBadge, 'round-trip not reached', 'is-skipped');
    else if (rt.error) setBadge(els.rtBadge, 'round-trip error', 'is-error');
    else if (rt.stable) setBadge(els.rtBadge, 'round-trip stable', 'is-ok');
    else setBadge(els.rtBadge, 'round-trip unstable', 'is-warn');

    els.timeBadge.textContent = ms.toFixed(1) + ' ms';
    els.timeBadge.title = 'Time spent inside wasm compile(): ' + ms.toFixed(2) + ' ms';

    if (!report.ok) {
      var error = report.error || {};
      var stageNo = errorStage ? stages.indexOf(errorStage) + 1 : 0;
      var stageLabel = errorStage ? errorStage.label : (error.label || 'Compile');
      heading.textContent = stageHeading(errorStage ? errorStage.id : String(error.stage || '').toLowerCase());
      var detail = '';
      if (error.hasSpan) detail += snippetHtml(error, state.lastRunSource);
      if (error.context) detail += '<p class="verdict-sub"><b>IR context</b> · ' + esc(error.context) + '</p>';
      detail += errorListHtml(error);
      if (stageNo) {
        detail += '<p class="verdict-footnote">Stopped at stage ' + pad2(stageNo) + ' of ' + pad2(stages.length) + '. Later stages were not reached; earlier stage output stays available in the tabs above.</p>';
      }
      if (errorStage && errorStage.id === 'validation') {
        detail += '<p class="verdict-footnote">IR validation diagnostics address entity handles instead of source spans — that is why there is no line/column here.</p>';
      }
      card.className = 'verdict verdict-error';
      card.innerHTML =
        '<div class="verdict-icon" aria-hidden="true">✕</div>' +
        '<div class="verdict-main">' +
        '<p class="verdict-kicker">Pipeline stopped · stage ' + pad2(stageNo) + ' of ' + pad2(stages.length) + ' · ' + esc(stageLabel) + '</p>' +
        '<p class="verdict-msg">' + (error.kind ? '<span class="kind-chip">' + esc(error.kind) + '</span>' : '') + esc(error.message || 'Unknown error') + '</p>' +
        detail +
        '</div>';
      return;
    }

    var emitted = report.emitted || '';
    var emittedBytes = (report.summary && report.summary.emittedBytes != null) ? report.summary.emittedBytes : emitted.length;

    if (rt && rt.error) {
      heading.textContent = 'Compiled · pass 2 failed';
      card.className = 'verdict verdict-warn';
      card.innerHTML =
        '<div class="verdict-icon" aria-hidden="true">!</div>' +
        '<div class="verdict-main">' +
        '<p class="verdict-kicker">Pass 1 compiled · round-trip could not finish</p>' +
        '<p class="verdict-msg">The source compiled, but recompiling its emitted WGSL failed: ' + esc(rt.error.message || 'unknown error') + '</p>' +
        '<p class="verdict-footnote">Open the Round-trip stage for the pass-2 diagnostic.</p>' +
        '</div>' +
        '<span class="stamp stamp-warn">Pass 2<small>failed</small></span>';
      return;
    }

    if (rt && !rt.stable) {
      heading.textContent = 'Compiled · drift';
      card.className = 'verdict verdict-warn';
      card.innerHTML =
        '<div class="verdict-icon" aria-hidden="true">!</div>' +
        '<div class="verdict-main">' +
        '<p class="verdict-kicker">Pipeline passed · round-trip differs</p>' +
        '<p class="verdict-msg">All five stages passed. Pass 2 is valid but not byte-identical to pass 1 — ' + entryPointsInline(report) + ' · ' + fmtBytes(emittedBytes) + ' emitted.</p>' +
        '<p class="verdict-footnote">Pass 1: ' + fmtBytes(rt.firstLength) + ' · fnv1a-64 ' + esc(rt.firstHash) + ' → Pass 2: ' + fmtBytes(rt.secondLength) + ' · fnv1a-64 ' + esc(rt.secondHash) + '. Both passes validated.</p>' +
        '</div>' +
        '<span class="stamp stamp-warn">Unstable<small>both valid</small></span>';
      return;
    }

    heading.textContent = 'Compiled';
    card.className = 'verdict verdict-ok';
    var hashLine = rt
      ? 'Pass 1 and pass 2 are both ' + fmtBytes(rt.firstLength) + ' · fnv1a-64 ' + esc(rt.firstHash) + ' = ' + esc(rt.secondHash) + '.'
      : 'roundtrip_wgsl did not report a stability verdict.';
    card.innerHTML =
      '<div class="verdict-icon" aria-hidden="true">✓</div>' +
      '<div class="verdict-main">' +
      '<p class="verdict-kicker">Pipeline passed · round-trip verified</p>' +
      '<p class="verdict-msg">All five stages passed and the emitted WGSL recompiled byte-identically — ' + entryPointsInline(report) + ' · ' + fmtBytes(emittedBytes) + ' emitted in ' + ms.toFixed(1) + ' ms.</p>' +
      '<p class="verdict-footnote">' + hashLine + ' · wgpu-rattle v' + esc(report.version || '?') + ' · wasm32-unknown-unknown</p>' +
      '</div>' +
      '<span class="stamp stamp-ok">Stable<small>round-trip</small></span>';
  }

  // ------------------------------------------------------------------------
  // 9. Stage rail + stage panel
  // ------------------------------------------------------------------------

  function stateGlyph(status) {
    if (status === 'ok') return '✓';
    if (status === 'error') return '✕';
    if (status === 'warn') return '!';
    return '–';
  }

  function renderStageRail(report) {
    var html = '';
    var stages = report.stages || [];
    for (var i = 0; i < stages.length; i++) {
      var stage = stages[i];
      var active = stage.id === state.stage;
      html += '<li><button type="button" class="stage-step is-' + esc(stage.status) + (active ? ' is-active' : '') + '" data-stage="' + esc(stage.id) + '" aria-pressed="' + (active ? 'true' : 'false') + '" title="' + esc(stage.label + ' — ' + (stage.summary || stage.status)) + '">' +
        '<span class="step-top"><span class="step-index">' + pad2(i + 1) + '</span><span class="step-state" aria-hidden="true">' + stateGlyph(stage.status) + '</span></span>' +
        '<span class="step-name">' + esc(stage.label) + '</span>' +
        '<span class="step-sum">' + esc(stage.summary || stage.status) + '</span>' +
        '</button></li>';
    }
    els.stageRail.innerHTML = html;
  }

  function selectStage(id) {
    if (!state.report) {
      scrollToStagePanel();
      return;
    }
    var found = false;
    for (var i = 0; i < state.report.stages.length; i++) if (state.report.stages[i].id === id) found = true;
    if (!found) return;
    state.stage = id;
    renderStageRail(state.report);
    renderStagePanel();
  }

  function renderPipeLives(report) {
    var nodes = document.querySelectorAll('[data-pipe-live]');
    for (var i = 0; i < nodes.length; i++) {
      var el = nodes[i];
      var id = el.getAttribute('data-pipe-live');
      var found = null;
      for (var k = 0; k < report.stages.length; k++) if (report.stages[k].id === id) found = report.stages[k];
      if (!found) continue;
      el.textContent = found.summary || found.status;
      el.title = found.label + ': ' + (found.summary || found.status);
      el.classList.remove('is-ok', 'is-error', 'is-warn', 'is-skipped');
      el.classList.add('is-' + found.status);
    }
  }

  function renderRaw(report) {
    try {
      state.rawJson = JSON.stringify(report, null, 2);
    } catch (error) {
      state.rawJson = String(report);
    }
    els.rawJson.textContent = state.rawJson;
    els.rawSize.textContent = fmtBytes(encoder.encode(state.rawJson).length) + ' JSON';
  }

  function runPipeline(options) {
    options = options || {};
    if (!state.wasm) return;
    var source = els.editor.value;
    var started = performance.now();
    var report;
    try {
      report = compileInWasm(source);
    } catch (error) {
      renderRuntimeError(error, source);
      return;
    }
    var ms = performance.now() - started;
    state.report = report;
    state.lastRunSource = source;
    state.lastRunMs = ms;

    var stages = report.stages || [];
    var errorStage = null;
    for (var i = 0; i < stages.length; i++) if (stages[i].status === 'error') { errorStage = stages[i]; break; }
    var current = null;
    for (var k = 0; k < stages.length; k++) if (stages[k].id === state.stage) current = stages[k];

    if (options.reason === 'preset' || options.reason === 'initial') {
      var preset = currentPreset();
      state.stage = errorStage ? errorStage.id : (preset.focus || 'emit');
    } else if (!current || current.status === 'skipped') {
      state.stage = errorStage ? errorStage.id : 'emit';
    }

    renderVerdict(report, ms);
    renderStageRail(report);
    renderStagePanel();
    renderPipeLives(report);
    renderRaw(report);
    renderEditor();
    document.documentElement.dataset.labReady = '1';
    if (window.__lab) window.__lab.lastReason = options.reason || 'manual';
  }

  function renderRuntimeError(error, source) {
    state.ready = false;
    document.documentElement.dataset.labReady = 'error-runtime';
    els.verdictHeading.textContent = 'Runtime error';
    els.rtBadge.textContent = 'round-trip —';
    els.rtBadge.className = 'badge is-error';
    els.timeBadge.textContent = '— ms';
    els.verdictCard.className = 'verdict verdict-error';
    els.verdictCard.innerHTML =
      '<div class="verdict-icon" aria-hidden="true">✕</div>' +
      '<div class="verdict-main">' +
      '<p class="verdict-kicker">The wasm call threw</p>' +
      '<p class="verdict-msg"><span class="kind-chip">runtime</span>' + esc(error && error.message ? error.message : error) + '</p>' +
      '<p class="verdict-footnote">The JavaScript wrapper failed while calling <code>compile()</code> or decoding its report; the WGSL itself was not classified.</p>' +
      '</div>';
    els.stageRail.innerHTML = '';
    els.stageKicker.textContent = 'STAGE — · RUNTIME';
    els.stageTitle.textContent = 'Wasm call failed';
    els.stageBlurb.textContent = 'No artifact was produced for this source.';
    els.stageMethod.textContent = 'rattle_core.wasm';
    els.stageSummary.textContent = 'runtime error';
    els.stageBody.innerHTML = '<div class="empty-state"><div class="empty-icon" aria-hidden="true">∅</div><div class="empty-title">No report</div><p>' + esc(error && error.stack ? error.stack : String(error)) + '</p></div>';
  }

  function renderStagePanel() {
    var report = state.report;
    if (!report) return;
    var stage = null;
    for (var i = 0; i < report.stages.length; i++) if (report.stages[i].id === state.stage) stage = report.stages[i];
    if (!stage) stage = report.stages[0];
    state.stage = stage.id;
    var meta = STAGE_META[stage.id] || { index: '—', title: stage.label, blurb: '' };

    els.stageKicker.textContent = 'STAGE ' + meta.index + ' · ' + stage.tag;
    els.stageTitle.textContent = meta.title;
    els.stageBlurb.textContent = meta.blurb;
    els.stageMethod.textContent = stage.method;
    els.stageSummary.textContent = stage.summary || '';

    var html;
    if (stage.status === 'skipped') {
      html = skippedStageHtml(stage, report);
    } else if (stage.status === 'error') {
      html = errorStageHtml(stage, report);
    } else {
      switch (stage.id) {
        case 'tokens': html = tokensStageHtml(report); break;
        case 'ast': html = astStageHtml(report); break;
        case 'semantics': html = semanticsStageHtml(report); break;
        case 'ir': html = irStageHtml(report); break;
        case 'validation': html = validationStageHtml(report); break;
        case 'emit': html = emitStageHtml(report); break;
        case 'roundtrip': html = roundtripStageHtml(report); break;
        default: html = '<div class="empty-state">No renderer for this stage.</div>';
      }
    }
    els.stageBody.innerHTML = html;
    els.stageBody.scrollTop = 0;
    bindStageBody();
  }

  function bindStageBody() {
    // No per-render listeners: all interaction is delegated from els.stageBody
    // and document (see bindEvents). Nothing to do here yet; kept as a seam for
    // stage-specific enhancement.
  }

  function skippedStageHtml(stage, report) {
    var failing = null;
    for (var i = 0; i < report.stages.length; i++) if (report.stages[i].status === 'error') { failing = report.stages[i]; break; }
    var label = failing ? failing.label : 'an earlier stage';
    return '<div class="empty-state">' +
      '<div class="empty-icon" aria-hidden="true">∅</div>' +
      '<div class="empty-title">Not reached</div>' +
      '<p>The pipeline stopped at <b>' + esc(label) + '</b>, so <b>' + esc(stage.label) + '</b> never ran. Fix the error and the stage will fill in.</p>' +
      (failing ? '<div class="empty-actions"><button type="button" class="btn btn-xs" data-goto-stage="' + esc(failing.id) + '">Open the ' + esc(failing.label) + ' stage →</button></div>' : '') +
      '</div>';
  }

  function errorStageHtml(stage, report) {
    var error = stage.id === 'roundtrip' ? (report.roundtrip && report.roundtrip.error) : report.error;
    if (!error) {
      return '<div class="empty-state"><div class="empty-title">No diagnostic was serialized for this stage.</div></div>';
    }
    var source = state.lastRunSource;
    var html = '<div class="stage-error-box">' +
      '<p class="stage-error-kicker">Stage failed · ' + esc(error.kind || 'error') + '</p>' +
      '<p class="stage-error-msg">' + esc(error.message || 'Unknown error') + '</p>';
    if (error.hasSpan) {
      html += '<p class="stage-error-meta"><b>line ' + error.line + ', column ' + error.column + '</b> · bytes ' + error.offset + '–' + (error.offset + error.length) + '</p>';
      html += snippetHtml(error, source);
    } else if (error.context) {
      html += '<p class="stage-error-meta"><b>IR context</b> · ' + esc(error.context) + '</p>';
    } else {
      html += '<p class="stage-error-meta">This stage has no source span.</p>';
    }
    html += '</div>';

    var list = (error.errors || []).slice();
    if (list.length > 1) {
      html += '<p class="stage-error-meta"><b>' + list.length + ' diagnostics</b> — click one to select its span in the editor.</p>';
      html += '<ul class="error-list">';
      for (var i = 0; i < list.length; i++) html += errorRowHtml(list[i]);
      html += '</ul>';
    }

    var hints = {
      tokens: 'The lexer rejected the source before a token stream existed. The token table is empty for this run.',
      ast: 'The parser stopped at this token. Everything before it was tokenized; no AST exists yet. Fix the syntax and run again.',
      semantics: 'The parser produced an AST, but the semantic checker rejected it. All collected diagnostics are listed above; the AST and token stream stay browsable.',
      ir: 'The checked AST could not be lowered to IR. This is a front-end limitation, not a WGSL error report.',
      validation: 'The IR validator rejected the module. Unlike the front-end stages, IR validation diagnostics address entity handles instead of source spans.',
      emit: 'The validated module could not be emitted back to WGSL.',
      roundtrip: 'Pass 1 compiled, but recompiling its emitted WGSL failed in pass 2.',
    };
    if (hints[stage.id]) html += '<p class="hint">' + esc(hints[stage.id]) + '</p>';
    if (stage.id === 'semantics' && list.length > 1) {
      html += '<p class="hint">Semantic errors are collected before returning: that is why one run can report several spans. Click a row above to jump to it.</p>';
    }
    if (stage.id === 'ast' || stage.id === 'semantics' || stage.id === 'ir' || stage.id === 'validation') {
      html += '<div class="empty-actions" style="margin-top:10px"><button type="button" class="btn btn-xs" data-stage="tokens">View the token stream →</button></div>';
    }
    return html;
  }

  // ------------------------------------------------------------------------
  // 10. Tokens stage
  // ------------------------------------------------------------------------

  function tokensStageHtml(report) {
    if (!report.tokens || !report.tokens.length) {
      return '<div class="empty-state"><div class="empty-icon" aria-hidden="true">∅</div><div class="empty-title">No tokens</div><p>The source is empty or contains only whitespace and comments, so <code>wgsl_lexer::lex</code> returned an empty stream.</p></div>';
    }
    var legend = '';
    (report.tokenKinds || []).forEach(function (item) {
      legend += '<span class="legend-item legend-' + esc(item.kind) + '"><i aria-hidden="true"></i>' + esc(item.label) + ' <b>' + item.count + '</b></span>';
    });
    var rows = '';
    for (var i = 0; i < report.tokens.length; i++) {
      var token = report.tokens[i];
      rows += '<button type="button" class="token-row" data-jump-line="' + token.line + '" data-jump-column="' + token.column + '" data-jump-end-line="' + token.endLine + '" data-jump-end-column="' + token.endColumn + '" title="Click to select this token in the editor">' +
        '<span class="token-index">' + String(i + 1).padStart(3, '0') + '</span>' +
        '<span class="token-text tok-' + esc(token.kind) + '">' + esc(token.text) + '</span>' +
        '<span class="token-kind">' + esc(TOKEN_KIND_LABEL[token.kind] || token.kind) + '</span>' +
        '<span class="token-pos">' + token.line + ':' + token.column + '</span>' +
        '</button>';
    }
    return '<div class="stage-toolbar">' +
      '<div class="toolbar-meta"><b>' + report.tokens.length + '</b> tokens from <code>wgsl_lexer::lex</code> · click a row to select it in the editor</div>' +
      '</div>' +
      '<div class="token-legend">' + legend + '</div>' +
      '<div class="token-table">' +
      '<div class="token-head"><span>#</span><span>lexeme</span><span>kind</span><span>line:col</span></div>' +
      rows +
      '</div>';
  }

  // ------------------------------------------------------------------------
  // 11. AST stage
  // ------------------------------------------------------------------------

  var AST_FAMILY = { module: 'module', directive: 'directive', decl: 'decl', stmt: 'stmt', expr: 'expr' };

  function astFamily(kind) {
    var dot = kind.indexOf('.');
    var head = dot === -1 ? kind : kind.slice(0, dot);
    return AST_FAMILY[head] || 'stmt';
  }

  function astNodeHtml(node, depth) {
    var kids = node.children || [];
    var label = node.label ? '<span class="ast-label">' + esc(node.label) + '</span>' : '';
    var detail = node.detail ? '<span class="ast-detail">' + esc(node.detail) + '</span>' : '';
    var tag = '<span class="ast-tag tag-' + astFamily(node.kind || '') + '">' + esc(node.tag || '') + '</span>';

    if (!kids.length) {
      return '<li class="ast-item"><div class="ast-row"><span class="ast-twist ast-twist-leaf" aria-hidden="true"></span>' + tag + label + detail + '</div></li>';
    }

    var open = depth <= 2 ? ' open' : '';
    var childHtml = '';
    for (var i = 0; i < kids.length; i++) childHtml += astNodeHtml(kids[i], depth + 1);
    return '<li class="ast-item"><details class="ast-details"' + open + '>' +
      '<summary class="ast-row"><span class="ast-twist" aria-hidden="true"></span>' + tag + label + detail + '<span class="ast-count">' + kids.length + '</span></summary>' +
      '<ul class="ast-children">' + childHtml + '</ul>' +
      '</details></li>';
  }

  function astStageHtml(report) {
    if (!report.ast) {
      return '<div class="empty-state"><div class="empty-icon" aria-hidden="true">∅</div><div class="empty-title">No AST</div><p>The parser did not produce a tree for this source.</p></div>';
    }
    var nodes = report.summary && report.summary.astNodes != null ? report.summary.astNodes : '—';
    var items = report.summary && report.summary.astItems != null ? report.summary.astItems : '—';
    var directiveCount = report.summary && report.summary.directives != null ? report.summary.directives : 0;
    var directivePart = directiveCount > 0 ? '<b>' + directiveCount + '</b> ' + pluralWord(directiveCount, 'directive', 'directives') + ' · ' : '';
    var itemWord = items === 1 ? 'item' : 'items';
    return '<div class="stage-toolbar">' +
      '<div class="toolbar-meta"><b>' + nodes + '</b> AST nodes · ' + directivePart + '<b>' + items + '</b> module ' + itemWord + ' · every node is a parsed <code>wgsl_parser</code> node</div>' +
      '<div class="toolbar-actions">' +
      '<button type="button" class="btn btn-xs" data-ast-action="expand">Expand all</button>' +
      '<button type="button" class="btn btn-xs" data-ast-action="collapse">Collapse all</button>' +
      '</div></div>' +
      '<ul class="ast-tree">' + astNodeHtml(report.ast, 0) + '</ul>';
  }

  // ------------------------------------------------------------------------
  // 12. Semantics stage
  // ------------------------------------------------------------------------

  function statChips(pairs) {
    var out = '';
    for (var i = 0; i < pairs.length; i++) out += '<span class="stat-chip"><b>' + pairs[i][1] + '</b> ' + esc(pairs[i][0]) + '</span>';
    return '<div class="stat-strip">' + out + '</div>';
  }

  function blockHead(title, count, note) {
    return '<div class="block-head"><h5 class="block-title">' + esc(title) + '</h5>' +
      '<span class="block-count">' + count + '</span>' +
      (note ? '<span class="block-note">' + esc(note) + '</span>' : '') + '</div>';
  }

  function semanticsStageHtml(report) {
    var sem = report.semantics;
    if (!sem) return '<div class="empty-state">No semantic program was serialized.</div>';
    var c = sem.counts || {};
    var html = statChips([
      [pluralWord(c.directives || 0, 'directive', 'directives'), c.directives || 0],
      [pluralWord(c.structs || 0, 'struct', 'structs'), c.structs || 0],
      [pluralWord(c.aliases || 0, 'alias', 'aliases'), c.aliases || 0],
      [pluralWord(c.globals || 0, 'global', 'globals'), c.globals || 0],
      [pluralWord(c.constants || 0, 'constant', 'constants'), c.constants || 0],
      [pluralWord(c.overrides || 0, 'override', 'overrides'), c.overrides || 0],
      [pluralWord(c.functions || 0, 'function', 'functions'), c.functions || 0],
      [pluralWord(c.entryPoints || 0, 'entry point', 'entry points'), c.entryPoints || 0],
    ]);

    if (sem.directives && sem.directives.length) {
      html += blockHead('Module directives', sem.directives.length, 'enable · requires · diagnostic');
      html += '<div class="decl-table">';
      for (var di = 0; di < sem.directives.length; di++) {
        var dir = sem.directives[di];
        var dirName = dir.kind === 'diagnostic' ? (dir.rule || dir.name) : dir.name;
        var dirTags = '';
        if (dir.kind === 'diagnostic') {
          dirTags = '<span class="decl-value">severity ' + esc(dir.severity || '?') + '</span><span class="chip">global diagnostic filter</span>';
        } else if (dir.kind === 'requires') {
          dirTags = '<span class="chip">language extension</span>';
        } else {
          dirTags = '<span class="chip">extension enabled</span>';
        }
        html += '<div class="decl-row"><code class="decl-name">' + esc(dir.kind) + '</code><span class="decl-type">' + esc(dirName) + '</span><span class="decl-tags">' + dirTags + '</span></div>';
      }
      html += '</div>';
      var extChips = '';
      if (sem.enabledExtensions && sem.enabledExtensions.length) extChips += '<span class="stat-chip"><b>enabled</b> ' + esc(sem.enabledExtensions.join(', ')) + '</span>';
      if (sem.requiredExtensions && sem.requiredExtensions.length) extChips += '<span class="stat-chip"><b>required</b> ' + esc(sem.requiredExtensions.join(', ')) + '</span>';
      if (extChips) html += '<div class="stat-strip" style="margin-top:6px">' + extChips + '</div>';
    }

    if (sem.entryPoints && sem.entryPoints.length) {
      html += blockHead('Entry points', sem.entryPoints.length, 'resolved @vertex / @fragment / @compute');
      for (var i = 0; i < sem.entryPoints.length; i++) {
        var ep = sem.entryPoints[i];
        html += '<div class="ep-card">' +
          '<span class="stage-pill ' + esc(ep.stage) + '">' + esc(ep.stage) + '</span>' +
          '<code class="ep-name">' + esc(ep.name) + '</code>' +
          (ep.workgroupSize ? '<span class="ep-wg">@workgroup_size(' + ep.workgroupSize.join(', ') + ')</span>' : '') +
          '<span class="ep-wg">→ function #' + ep.functionIndex + ' ' + esc(ep.function) + '</span>' +
          '</div>';
      }
    }

    if (sem.functions && sem.functions.length) {
      html += blockHead('Functions', sem.functions.length, 'resolved signatures and stages');
      html += '<div class="fn-table"><div class="fn-row is-head"><span>name</span><span>resolved signature</span><span>stage</span></div>';
      for (var f = 0; f < sem.functions.length; f++) {
        var fn = sem.functions[f];
        var params = fn.params.map(function (param) {
          return '<span class="fn-param">' + esc(param.name) + ': <span class="fn-type">' + esc(param.type) + '</span></span>';
        }).join(', ');
        var sig = '(<span class="fn-param">' + params + '</span>)';
        if (fn.result) sig += ' <span class="fn-kw">→</span> <span class="fn-type">' + esc(fn.result) + '</span>';
        var stageCell = '';
        if (fn.stage) {
          stageCell += '<span class="stage-pill ' + esc(fn.stage) + '">' + esc(fn.stage) + '</span>';
          if (fn.workgroupSize) stageCell += '<span class="fn-wg">' + fn.workgroupSize.join('×') + '</span>';
        } else {
          stageCell += '<span class="stage-pill helper">helper</span>';
        }
        if (fn.mustUse) stageCell += '<span class="stage-pill helper">must_use</span>';
        html += '<div class="fn-row"><span class="fn-name">' + esc(fn.name) + '</span><span class="fn-sig">' + sig + '</span><span class="fn-stage">' + stageCell + '</span></div>';
      }
      html += '</div>';
    }

    if (sem.structs && sem.structs.length) {
      html += blockHead('Structures', sem.structs.length, 'resolved layout: offset · size · align in bytes');
      for (var s = 0; s < sem.structs.length; s++) {
        var st = sem.structs[s];
        var layout = st.layout
          ? 'size ' + (st.layout.size == null ? 'runtime' : st.layout.size) + ' B · align ' + st.layout.align + ' B'
          : 'layout unavailable';
        html += '<div class="struct-card"><div class="struct-head"><span class="struct-name">struct ' + esc(st.name) + '</span><span class="layout-meta">' + layout + '</span></div>' +
          '<div class="member-row is-head"><span>member</span><span>resolved type</span><span class="member-num">offset</span><span class="member-num">size</span><span class="member-num">align</span></div>';
        for (var m = 0; m < st.members.length; m++) {
          var mb = st.members[m];
          html += '<div class="member-row">' +
            '<span class="member-name">' + esc(mb.name) + '</span>' +
            '<span class="member-type">' + esc(mb.type) + '</span>' +
            '<span class="member-num">' + (mb.offset == null ? '—' : mb.offset) + '</span>' +
            '<span class="member-num">' + (mb.size == null ? '—' : mb.size) + '</span>' +
            '<span class="member-num">' + (mb.align == null ? '—' : mb.align) + '</span>' +
            '</div>';
        }
        html += '</div>';
      }
    }

    if (sem.globals && sem.globals.length) {
      html += blockHead('Module-scope variables', sem.globals.length, 'resolved address space + access mode');
      html += '<div class="decl-table">';
      for (var g = 0; g < sem.globals.length; g++) {
        var gl = sem.globals[g];
        var space = gl.addressSpace === 'storage' ? 'storage · ' + gl.accessMode : gl.addressSpace;
        html += '<div class="decl-row">' +
          '<code class="decl-name">' + esc(gl.name) + '</code>' +
          '<span class="decl-type">' + esc(gl.type) + '</span>' +
          '<span class="decl-tags"><span class="chip">' + esc(space) + '</span>' + (gl.hasInitializer ? '<span class="chip">initializer</span>' : '') + '</span>' +
          '</div>';
      }
      html += '</div>';
    }

    if (sem.constants && sem.constants.length) {
      html += blockHead('Constants', sem.constants.length, 'folded values');
      html += '<div class="decl-table">';
      for (var cc = 0; cc < sem.constants.length; cc++) {
        var cn = sem.constants[cc];
        html += '<div class="decl-row">' +
          '<code class="decl-name">' + esc(cn.name) + '</code>' +
          '<span class="decl-type">' + esc(cn.type) + '</span>' +
          '<span class="decl-tags"><span class="decl-value">' + esc(cn.value == null ? 'value not folded' : cn.value) + '</span></span>' +
          '</div>';
      }
      html += '</div>';
    }

    if (sem.overrides && sem.overrides.length) {
      html += blockHead('Overrides', sem.overrides.length, 'pipeline-overridable constants');
      html += '<div class="decl-table">';
      for (var ov = 0; ov < sem.overrides.length; ov++) {
        var o = sem.overrides[ov];
        html += '<div class="decl-row">' +
          '<code class="decl-name">' + esc(o.name) + '</code>' +
          '<span class="decl-type">' + esc(o.type) + '</span>' +
          '<span class="decl-tags">' + (o.hasInitializer ? '<span class="decl-value">default ' + esc(o.defaultValue == null ? '?' : o.defaultValue) + '</span>' : '<span class="chip">no default</span>') + '</span>' +
          '</div>';
      }
      html += '</div>';
    }

    if (sem.aliases && sem.aliases.length) {
      html += blockHead('Aliases', sem.aliases.length, 'resolved type aliases');
      html += '<div class="decl-table">';
      for (var al = 0; al < sem.aliases.length; al++) {
        html += '<div class="decl-row"><code class="decl-name">' + esc(sem.aliases[al].name) + '</code><span class="decl-type">' + esc(sem.aliases[al].type) + '</span><span class="decl-tags"></span></div>';
      }
      html += '</div>';
    }

    return html;
  }

  // ------------------------------------------------------------------------
  // 13. IR stage
  // ------------------------------------------------------------------------

  function argListHtml(args) {
    if (!args || !args.length) return '<span class="ir-zero">no arguments</span>';
    var parts = [];
    for (var i = 0; i < args.length; i++) {
      var a = args[i];
      var text = esc(a.name || '_') + ': <span class="fn-type">' + esc(a.type) + '</span>';
      if (a.binding) text += ' <span class="ir-zero">' + esc(a.binding) + '</span>';
      parts.push(text);
    }
    return parts.join('<span class="ir-zero">, </span>');
  }

  function irFunctionCardHtml(item, isEntryPoint) {
    var s = item.summary || {};
    var html = '<div class="ir-card"><div class="ir-card-head">';
    if (isEntryPoint) {
      html += '<span class="stage-pill ' + esc(item.stage) + '">' + esc(item.stage) + '</span>';
    } else {
      html += '<span class="stage-pill helper">helper</span>';
    }
    html += '<code class="ir-name">' + esc(item.name) + '</code>';
    if (isEntryPoint) {
      var wg = item.workgroupSize || [];
      var compute = item.stage === 'compute';
      if (compute) {
        html += '<span class="ir-wg">@workgroup_size(' + wg.join(', ') + ')</span>';
        if (item.hasWorkgroupOverrides) html += '<span class="stage-pill helper">override dims</span>';
      }
    }
    html += '</div>';
    html += '<p class="ir-args"><b>args</b> (' + argListHtml(s.arguments) + ')' +
      (s.result ? ' → <span class="fn-type">' + esc(s.result) + '</span>' + (s.resultBinding ? ' <span class="ir-zero">' + esc(s.resultBinding) + '</span>' : '') : '') +
      '</p>';
    html += '<div class="ir-stats">' +
      '<span><b>' + (s.expressionCount == null ? '—' : s.expressionCount) + '</b> expressions</span>' +
      '<span><b>' + (s.statementCount == null ? '—' : s.statementCount) + '</b> statements</span>' +
      '<span><b>' + (s.localCount == null ? '—' : s.localCount) + '</b> locals</span>' +
      '<span><b>' + ((s.namedExpressions || []).length) + '</b> named let</span>' +
      '</div>';
    var uses = [];
    if (s.usedGlobals && s.usedGlobals.length) uses.push('<b>globals</b> ' + esc(s.usedGlobals.join(', ')));
    if (s.calledFunctions && s.calledFunctions.length) uses.push('<b>calls</b> ' + esc(s.calledFunctions.join(', ')));
    if (s.stageMask && s.stageMask.length) uses.push('<b>stage mask</b> ' + esc(s.stageMask.join(' + ')));
    if (s.namedExpressions && s.namedExpressions.length) uses.push('<b>let names</b> ' + esc(s.namedExpressions.join(', ')));
    if (isEntryPoint && (item.inputLocations || []).length) uses.push('<b>input locations</b> ' + esc(item.inputLocations.join(', ')));
    if (isEntryPoint && (item.outputLocations || []).length) uses.push('<b>output locations</b> ' + esc(item.outputLocations.join(', ')));
    if (isEntryPoint && (item.inputBuiltins || []).length) uses.push('<b>input builtins</b> ' + esc(item.inputBuiltins.join(', ')));
    if (isEntryPoint && (item.outputBuiltins || []).length) uses.push('<b>output builtins</b> ' + esc(item.outputBuiltins.join(', ')));
    if (uses.length) html += '<p class="ir-uses">' + uses.join('<span class="ir-zero"> · </span>') + '</p>';
    html += '</div>';
    return html;
  }

  function irStageHtml(report) {
    var ir = report.ir;
    if (!ir) return '<div class="empty-state">No IR module was serialized.</div>';
    var c = ir.counts || {};
    var html = '';
    html += '<div class="ir-arenas">' +
      arenaHtml('types', c.types) + arenaHtml('constants', c.constants) + arenaHtml('overrides', c.overrides) +
      arenaHtml('globals', c.globals) + arenaHtml('global exprs', c.globalExpressions) +
      arenaHtml('functions', c.functions) + arenaHtml('entry points', c.entryPoints) +
      '</div>';

    if (ir.directives && ir.directives.length) {
      html += blockHead('Module directives', ir.directives.length, 'carried through lowering · emitted before declarations');
      html += '<div class="decl-table">';
      for (var di = 0; di < ir.directives.length; di++) {
        var dir = ir.directives[di];
        html += '<div class="decl-row"><code class="decl-name">' + esc(dir.kind) + '</code><span class="decl-type">' + esc(dir.name) + '</span><span class="decl-tags">' +
          (dir.severity ? '<span class="decl-value">' + esc(dir.severity) + '</span>' : '') +
          '<span class="chip">directive</span></span></div>';
      }
      html += '</div>';
      var irExt = '';
      if (ir.enabledExtensions && ir.enabledExtensions.length) irExt += '<span class="stat-chip"><b>enabled</b> ' + esc(ir.enabledExtensions.join(', ')) + '</span>';
      if (ir.requiredExtensions && ir.requiredExtensions.length) irExt += '<span class="stat-chip"><b>required</b> ' + esc(ir.requiredExtensions.join(', ')) + '</span>';
      if (irExt) html += '<div class="stat-strip" style="margin-top:6px">' + irExt + '</div>';
    }

    if (ir.entryPoints && ir.entryPoints.length) {
      html += blockHead('Entry points', ir.entryPoints.length, 'externally visible entry points');
      for (var e = 0; e < ir.entryPoints.length; e++) html += irFunctionCardHtml(ir.entryPoints[e], true);
    }

    if (ir.functions && ir.functions.length) {
      html += blockHead('Helper functions', ir.functions.length, 'callable helpers in the function arena');
      for (var f = 0; f < ir.functions.length; f++) html += irFunctionCardHtml(ir.functions[f], false);
    }

    if (ir.globals && ir.globals.length) {
      html += blockHead('Global variables', ir.globals.length, 'bindings + address spaces');
      html += '<div class="decl-table">';
      for (var g = 0; g < ir.globals.length; g++) {
        var gl = ir.globals[g];
        html += '<div class="decl-row">' +
          '<code class="decl-name">' + esc(gl.name || '(unnamed)') + '</code>' +
          '<span class="decl-type">' + esc(gl.type) + '</span>' +
          '<span class="decl-tags">' +
          (gl.binding ? '<span class="chip">' + esc(gl.binding) + '</span>' : '') +
          '<span class="chip">var&lt;' + esc(gl.spaceDisplay) + '&gt;</span>' +
          (gl.hasInit ? '<span class="chip">init</span>' : '') +
          ((gl.decorations || []).length ? '<span class="chip">' + esc(gl.decorations.join(' · ')) + '</span>' : '') +
          '</span></div>';
      }
      html += '</div>';
    }

    if (ir.constants && ir.constants.length) {
      html += blockHead('Constants', ir.constants.length, 'initializer handle in the global expression arena');
      html += '<div class="decl-table">';
      for (var cc = 0; cc < ir.constants.length; cc++) {
        var cn = ir.constants[cc];
        html += '<div class="decl-row"><code class="decl-name">' + esc(cn.name || '#') + '</code><span class="decl-type">' + esc(cn.type) + '</span><span class="decl-tags"><span class="decl-value">init ' + esc(cn.init) + '</span></span></div>';
      }
      html += '</div>';
    }

    if (ir.overrides && ir.overrides.length) {
      html += blockHead('Overrides', ir.overrides.length, 'pipeline-overridable constants');
      html += '<div class="decl-table">';
      for (var ov = 0; ov < ir.overrides.length; ov++) {
        var o = ir.overrides[ov];
        html += '<div class="decl-row"><code class="decl-name">' + esc(o.name || '#') + '</code><span class="decl-type">' + esc(o.type) + '</span><span class="decl-tags">' +
          (o.id != null ? '<span class="chip">@id(' + o.id + ')</span>' : '') +
          (o.init ? '<span class="decl-value">init ' + esc(o.init) + '</span>' : '<span class="chip">no default</span>') +
          '</span></div>';
      }
      html += '</div>';
    }

    if (ir.types && ir.types.length) {
      html += blockHead('Type arena', ir.types.length, 'handle → resolved type');
      html += '<div class="type-table">';
      for (var t = 0; t < ir.types.length; t++) {
        var ty = ir.types[t];
        html += '<div class="type-row">' +
          '<span class="type-handle">#' + ty.handle + '</span>' +
          '<span class="type-display">' + esc(ty.display) + '</span>' +
          '<span class="type-kind">' + esc(ty.kind) + '</span>' +
          '<span class="type-detail">' + esc(ty.detail) + '</span>';
        if (ty.members && ty.members.length) {
          var chips = [];
          for (var mi = 0; mi < ty.members.length; mi++) {
            var mm = ty.members[mi];
            chips.push('<span>' + esc(mm.name || '_') + ': ' + esc(mm.type) + ' @' + mm.offset + '</span>');
          }
          html += '<span class="type-members">' + chips.join(' · ') + '</span>';
        }
        html += '</div>';
      }
      html += '</div>';
    }

    return html;
  }

  function arenaHtml(label, count) {
    return '<div class="arena"><b>' + (count == null ? '—' : count) + '</b><span>' + esc(label) + '</span></div>';
  }

  // ------------------------------------------------------------------------
  // 14. Validation stage
  // ------------------------------------------------------------------------

  function listOrNone(values) {
    if (!values || !values.length) return '<span class="muted">none</span>';
    return esc(values.join(', '));
  }

  function validationStageHtml(report) {
    var v = report.validation;
    if (!v) return '<div class="empty-state">No validation result was serialized.</div>';
    var c = v.counts || {};
    var html = '';
    html += '<div class="val-checks">' +
      valCheck('Type registry', c.types + ' ' + pluralWord(c.types, 'type', 'types') + ' typed; ' + c.typeLayouts + ' ' + pluralWord(c.typeLayouts, 'natural layout', 'natural layouts') + ' computed; capability flags checked.') +
      valCheck('Global expressions', c.globalExpressions + ' ' + pluralWord(c.globalExpressions, 'global expression', 'global expressions') + ' resolved and classified as const / override / runtime.') +
      valCheck('Declarations', c.constants + ' ' + pluralWord(c.constants, 'constant', 'constants') + ' · ' + c.overrides + ' ' + pluralWord(c.overrides, 'override', 'overrides') + ' · ' + c.globalVariables + ' ' + pluralWord(c.globalVariables, 'global variable', 'global variables') + ' checked.') +
      valCheck('Functions', c.functions + ' ' + pluralWord(c.functions, 'helper function', 'helper functions') + ' checked for stage masks, calls and global use.') +
      valCheck('Entry points', c.entryPoints + ' ' + pluralWord(c.entryPoints, 'entry point', 'entry points') + ': bindings, locations, built-ins, workgroup size and stage compatibility.') +
      valCheck('Expressions', c.expressionTypesResolved + ' ' + pluralWord(c.expressionTypesResolved, 'expression type', 'expression types') + ' resolved across functions and entry points.') +
      '</div>';

    if (c.directives) {
      var enabledList = (v.enabledExtensions || []).join(', ') || 'none';
      var requiredList = (v.requiredExtensions || []).join(', ') || 'none';
      html += '<div class="val-check"><span class="vicon" aria-hidden="true">✓</span><span><b>Module directives</b> — ' + c.directives + ' directive' + (c.directives === 1 ? '' : 's') + ' checked; enabled: <code>' + esc(enabledList) + '</code> · required: <code>' + esc(requiredList) + '</code>.</span></div>';
    }

    html += '<div class="val-check"><span class="vicon">✓</span><span><b>Verdict</b> — <code>naga_validate::validate_module</code> accepted the module with <code>ValidationOptions::default()</code>.</span></div>';

    if (v.entryPoints && v.entryPoints.length) {
      html += blockHead('Entry-point interface', v.entryPoints.length, 'checked bindings, IO and stage masks');
      for (var e = 0; e < v.entryPoints.length; e++) {
        var ep = v.entryPoints[e];
        var wg = ep.workgroupSize || [];
        html += '<div class="val-card"><div class="val-card-head">' +
          '<span class="stage-pill ' + esc(ep.stage) + '">' + esc(ep.stage) + '</span>' +
          '<code class="ir-name">' + esc(ep.name) + '</code>' +
          (ep.stage === 'compute' ? '<span class="ir-wg">@workgroup_size(' + wg.join(', ') + ')</span>' : '') +
          (ep.hasWorkgroupOverrides ? '<span class="stage-pill helper">override dims</span>' : '') +
          '<span class="ir-wg">' + ep.expressionCount + ' expressions</span>' +
          '</div><dl class="val-kv">' +
          '<dt>argument bindings</dt><dd>' + listOrNone(ep.argumentBindings) + '</dd>' +
          '<dt>result binding</dt><dd>' + (ep.resultBinding ? esc(ep.resultBinding) : '<span class="muted">none</span>') + '</dd>' +
          '<dt>input locations</dt><dd>' + listOrNone(ep.inputLocations) + '</dd>' +
          '<dt>output locations</dt><dd>' + listOrNone(ep.outputLocations) + '</dd>' +
          '<dt>input builtins</dt><dd>' + listOrNone(ep.inputBuiltins) + '</dd>' +
          '<dt>output builtins</dt><dd>' + listOrNone(ep.outputBuiltins) + '</dd>' +
          '<dt>stage mask</dt><dd>' + listOrNone(ep.stageMask) + '</dd>' +
          '<dt>used globals</dt><dd>' + listOrNone(ep.usedGlobals) + '</dd>' +
          '<dt>called fns</dt><dd>' + listOrNone(ep.calledFunctions) + '</dd>' +
          '</dl></div>';
      }
    }

    if (v.functions && v.functions.length) {
      html += blockHead('Helper functions', v.functions.length, 'stage requirements + transitive global use');
      for (var f = 0; f < v.functions.length; f++) {
        var fn = v.functions[f];
        html += '<div class="val-card"><div class="val-card-head">' +
          '<span class="stage-pill helper">helper</span><code class="ir-name">' + esc(fn.name) + '</code>' +
          '<span class="ir-wg">' + fn.expressionCount + ' expressions</span>' +
          '</div><dl class="val-kv">' +
          '<dt>stage mask</dt><dd>' + listOrNone(fn.stageMask) + '</dd>' +
          '<dt>used globals</dt><dd>' + listOrNone(fn.usedGlobals) + '</dd>' +
          '<dt>called fns</dt><dd>' + listOrNone(fn.calledFunctions) + '</dd>' +
          '</dl></div>';
      }
    }

    return html;
  }

  function valCheck(title, text) {
    return '<div class="val-check"><span class="vicon" aria-hidden="true">✓</span><span><b>' + esc(title) + '</b> — ' + esc(text) + '</span></div>';
  }

  // ------------------------------------------------------------------------
  // 15. Emit + round-trip
  // ------------------------------------------------------------------------

  function codeFrameHtml(code) {
    var total = countLines(code);
    var gutter = '';
    for (var i = 0; i < total; i++) gutter += (i + 1) + (i === total - 1 ? '' : '\n');
    return '<div class="code-frame">' +
      '<div class="code-gutter" aria-hidden="true">' + gutter + '</div>' +
      '<pre class="code-scroll" tabindex="0"><code>' + highlightWGSL(code) + '</code></pre>' +
      '</div>';
  }

  function emitStageHtml(report) {
    var emitted = report.emitted;
    if (emitted == null) return '<div class="empty-state">No emitted WGSL was serialized.</div>';
    if (!emitted.length) {
      return '<div class="empty-state"><div class="empty-icon" aria-hidden="true">∅</div><div class="empty-title">Nothing to emit</div><p>The module contains no declarations, so <code>emit_validated</code> produced empty output — which is itself valid WGSL.</p></div>';
    }
    var bytes = encoder.encode(emitted).length;
    var lines = countLines(emitted);
    return '<div class="code-toolbar">' +
      '<div class="code-stats"><b>' + fmtInt(bytes) + '</b> bytes · <b>' + lines + '</b> lines · emitted by <code>wgsl_emit::emit_validated</code></div>' +
      '<div class="code-actions">' +
      '<button type="button" class="btn btn-xs" data-copy="emitted">Copy WGSL</button>' +
      '<button type="button" class="btn btn-xs" data-download="emitted">Download .wgsl</button>' +
      '</div></div>' +
      codeFrameHtml(emitted) +
      '<p class="hint">This is canonical, re-emittable WGSL — the exact text pass 2 recompiles for the round-trip check. The emitter expands expressions into SSA-style temporaries and prints float literals as hex floats.</p>';
  }

  function diffLines(a, b) {
    var n = a.length;
    var m = b.length;
    // Guard huge inputs: fall back to a simple index-wise diff.
    if (n * m > 5000000) {
      var rows = [];
      var len = Math.max(n, m);
      for (var i = 0; i < len; i++) {
        if (i < n && i < m && a[i] === b[i]) rows.push({ type: 'same', a: i, b: i });
        else {
          if (i < n) rows.push({ type: 'del', a: i });
          if (i < m) rows.push({ type: 'add', b: i });
        }
      }
      return rows;
    }
    var dp = [];
    for (var r = 0; r <= n; r++) dp.push(new Uint32Array(m + 1));
    for (var x = n - 1; x >= 0; x--) {
      for (var y = m - 1; y >= 0; y--) {
        dp[x][y] = a[x] === b[y] ? dp[x + 1][y + 1] + 1 : Math.max(dp[x + 1][y], dp[x][y + 1]);
      }
    }
    var out = [];
    x = 0;
    y = 0;
    while (x < n && y < m) {
      if (a[x] === b[y]) {
        out.push({ type: 'same', a: x, b: y });
        x++;
        y++;
      } else if (dp[x + 1][y] >= dp[x][y + 1]) {
        out.push({ type: 'del', a: x });
        x++;
      } else {
        out.push({ type: 'add', b: y });
        y++;
      }
    }
    while (x < n) { out.push({ type: 'del', a: x }); x++; }
    while (y < m) { out.push({ type: 'add', b: y }); y++; }
    return out;
  }

  function diffHtml(first, second) {
    var a = first.split('\n');
    var b = second.split('\n');
    var rows = diffLines(a, b);
    var html = '<div class="diff-frame"><div class="diff-grid">' +
      '<div class="diff-colhead">Pass 1 · emit_validated</div>' +
      '<div class="diff-colhead">Pass 2 · recompiled emission</div>';
    for (var i = 0; i < rows.length; i++) {
      var row = rows[i];
      html += diffCellHtml(row.type, row.a, row.b, a, b);
      html += diffCellHtml(row.type, row.a, row.b, a, b, true);
    }
    html += '</div></div>';
    return html;
  }

  function diffCellHtml(type, ai, bi, a, b, right) {
    var hasLine = right ? (bi != null && type !== 'del') : (ai != null && type !== 'add');
    var cls = 'diff-cell';
    if (!hasLine) cls += ' diff-empty';
    else if (type === 'del') cls += ' diff-del';
    else if (type === 'add') cls += ' diff-add';
    else cls += ' diff-same';
    var lineNo = '';
    var mark = '';
    var text = '';
    if (hasLine) {
      if (right) {
        lineNo = bi + 1;
        text = b[bi];
        mark = type === 'add' ? '+' : ' ';
      } else {
        lineNo = ai + 1;
        text = a[ai];
        mark = type === 'del' ? '−' : ' ';
      }
    }
    return '<div class="' + cls + '">' +
      '<span class="diff-mark" aria-hidden="true">' + mark + '</span>' +
      '<span class="diff-ln">' + lineNo + '</span>' +
      '<span class="diff-tx">' + esc(text || ' ') + '</span>' +
      '</div>';
  }

  function roundtripStageHtml(report) {
    var rt = report.roundtrip;
    if (!rt) {
      return '<div class="empty-state"><div class="empty-icon" aria-hidden="true">∅</div><div class="empty-title">Round-trip not run</div><p>The pipeline stopped before the round-trip check.</p></div>';
    }
    if (rt.error) {
      return '<div class="stage-error-box">' +
        '<p class="stage-error-kicker">Pass 2 failed · ' + esc(rt.error.kind || 'error') + '</p>' +
        '<p class="stage-error-msg">' + esc(rt.error.message || 'Unknown error') + '</p>' +
        '</div>' +
        '<p class="hint">Pass 1 compiled and emitted <code>emitted</code>; recompiling that text failed, so no stability verdict exists.</p>';
    }

    var first = report.emitted || '';
    var second = rt.second || '';
    var stable = !!rt.stable;
    var html = '';
    if (stable) {
      html += '<div class="rt-head rt-ok">' +
        '<span class="rt-icon" aria-hidden="true">✓</span>' +
        '<div class="rt-copy"><p class="rt-kicker">Round-trip stable</p>' +
        '<p class="rt-title">Pass 2 is byte-identical to pass 1.</p>' +
        '<p class="rt-desc"><code>roundtrip_wgsl</code> compiled the source, recompiled the emitted WGSL, and both emissions hash to the same bytes. <code>Roundtrip::wgsl_stable() == true</code>.</p></div>' +
        '<span class="rt-stamp">Stable</span>' +
        '</div>';
    } else {
      html += '<div class="rt-head rt-warn">' +
        '<span class="rt-icon" aria-hidden="true">!</span>' +
        '<div class="rt-copy"><p class="rt-kicker">Round-trip unstable</p>' +
        '<p class="rt-title">Pass 2 is valid, but the text differs.</p>' +
        '<p class="rt-desc">Both passes compiled and validated; re-emitting the first emission canonicalizes a temporary differently. <code>Roundtrip::wgsl_stable() == false</code> — this is exactly the drift the badge exists to surface.</p></div>' +
        '<span class="rt-stamp">Unstable</span>' +
        '</div>';
    }

    html += '<div class="fact-grid">' +
      '<div class="fact"><span>passes</span><b>2 · compile → emit → recompile</b></div>' +
      '<div class="fact"><span>pass 1</span><b>' + fmtBytes(rt.firstLength) + ' · ' + rt.firstLines + ' lines</b></div>' +
      '<div class="fact"><span>pass 2</span><b>' + fmtBytes(rt.secondLength) + ' · ' + rt.secondLines + ' lines</b></div>' +
      '<div class="fact"><span>fnv1a-64</span><b>' + (stable ? 'equal · ' + esc(rt.firstHash) : esc(rt.firstHash) + ' → ' + esc(rt.secondHash)) + '</b></div>' +
      '</div>';

    if (stable) {
      html += '<div class="code-toolbar"><div class="code-stats">Pass 2 output — identical bytes to pass 1 · <code>wgsl_stable() == true</code></div>' +
        '<div class="code-actions"><button type="button" class="btn btn-xs" data-copy="emitted">Copy WGSL</button></div></div>' +
        codeFrameHtml(second);
      return html;
    }

    html += '<div class="code-toolbar"><div class="code-stats">Line diff · <span style="color:var(--danger-soft)">pass 1 only</span> / <span style="color:var(--accent)">pass 2 only</span> · both passes validated</div></div>';
    html += diffHtml(first, second);
    html += '<p class="hint">Stability is textual, not semantic: the flat IR has no declaration marker for a hoisted <code>let</code>, so re-lowering the emitted WGSL can place it inside the block that uses it. Both programs remain valid — the badge just refuses to call them identical.</p>';
    return html;
  }

  // ------------------------------------------------------------------------
  // 16. Clipboard, downloads, events
  // ------------------------------------------------------------------------

  var cloneTextarea = null;

  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text).then(function () { return true; }).catch(function () { return legacyCopy(text); });
    }
    return Promise.resolve(legacyCopy(text));
  }

  function legacyCopy(text) {
    try {
      if (!cloneTextarea) {
        cloneTextarea = document.createElement('textarea');
        cloneTextarea.style.position = 'fixed';
        cloneTextarea.style.opacity = '0';
        cloneTextarea.style.pointerEvents = 'none';
        cloneTextarea.setAttribute('aria-hidden', 'true');
        document.body.appendChild(cloneTextarea);
      }
      cloneTextarea.value = text;
      cloneTextarea.select();
      var ok = document.execCommand('copy');
      return !!ok;
    } catch (error) {
      return false;
    }
  }

  function downloadText(filename, text) {
    try {
      var blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
      var url = URL.createObjectURL(blob);
      var link = document.createElement('a');
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(function () { URL.revokeObjectURL(url); }, 1500);
      toast('Downloaded ' + filename);
    } catch (error) {
      toast('Download failed');
    }
  }

  function bindEvents() {
    els.presetBar.addEventListener('click', function (event) {
      var button = event.target.closest('[data-preset]');
      if (!button) return;
      selectPreset(button.getAttribute('data-preset'));
    });

    els.editor.addEventListener('input', handleEditorInput);
    els.editor.addEventListener('scroll', syncEditorScroll);
    els.editor.addEventListener('keydown', function (event) {
      if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
        event.preventDefault();
        runPipeline({ reason: 'manual' });
        return;
      }
      if (event.key === 'Tab' && !event.shiftKey && !event.metaKey && !event.ctrlKey && !event.altKey) {
        event.preventDefault();
        insertTextAtCursor('  ');
      }
    });

    document.addEventListener('keydown', function (event) {
      if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
        var tag = (event.target && event.target.tagName) || '';
        if (tag !== 'TEXTAREA' && tag !== 'INPUT') {
          event.preventDefault();
          runPipeline({ reason: 'manual' });
        }
      }
    });

    els.runBtn.addEventListener('click', function () {
      runPipeline({ reason: 'manual' });
    });

    els.resetBtn.addEventListener('click', resetPreset);

    els.autoRun.addEventListener('change', function () {
      if (els.autoRun.checked) scheduleAutoRun();
    });

    els.stageRail.addEventListener('click', function (event) {
      var button = event.target.closest('[data-stage]');
      if (!button) return;
      selectStage(button.getAttribute('data-stage'));
    });

    els.stageBody.addEventListener('click', function (event) {
      var astButton = event.target.closest('[data-ast-action]');
      if (astButton) {
        var open = astButton.getAttribute('data-ast-action') === 'expand';
        var details = els.stageBody.querySelectorAll('details.ast-details');
        for (var i = 0; i < details.length; i++) details[i].open = open;
        return;
      }
      var copyButton = event.target.closest('[data-copy]');
      if (copyButton) {
        var kind = copyButton.getAttribute('data-copy');
        var text = kind === 'emitted' ? (state.report && state.report.emitted) || '' : state.rawJson;
        copyText(text).then(function (ok) {
          toast(ok ? (kind === 'emitted' ? 'Emitted WGSL copied' : 'Report JSON copied') : 'Copy failed — select the text manually');
        });
        return;
      }
      var downloadButton = event.target.closest('[data-download]');
      if (downloadButton) {
        if (state.report && state.report.emitted != null) downloadText('emitted.wgsl', state.report.emitted);
        return;
      }
    });

    // Stage buttons that live inside stage content (error/skipped views) are
    // handled here as well as the pipeline cards below, via the global click.
    document.addEventListener('click', function (event) {
      var jump = event.target.closest('[data-jump-line]');
      if (jump) {
        jumpToSpan(
          Number(jump.getAttribute('data-jump-line')),
          Number(jump.getAttribute('data-jump-column') || '1'),
          Number(jump.getAttribute('data-jump-end-line') || jump.getAttribute('data-jump-line')),
          Number(jump.getAttribute('data-jump-end-column') || jump.getAttribute('data-jump-column') || '1')
        );
        return;
      }
      var goto = event.target.closest('[data-goto-stage]');
      if (goto) {
        var id = goto.getAttribute('data-goto-stage');
        selectStage(id);
        if (state.report) scrollToStagePanel();
        return;
      }
      var stageButton = event.target.closest('[data-stage]');
      if (stageButton && !event.target.closest('#stage-rail')) {
        selectStage(stageButton.getAttribute('data-stage'));
        return;
      }
      if (event.target.closest('[data-reload]')) {
        window.location.reload();
      }
    });

    els.rawCopyBtn.addEventListener('click', function () {
      copyText(state.rawJson).then(function (ok) {
        toast(ok ? 'Report JSON copied' : 'Copy failed — select the text manually');
      });
    });
  }

  // ------------------------------------------------------------------------
  // 17. Boot
  // ------------------------------------------------------------------------

  function init() {
    cacheEls();
    bindEvents();

    var initialId = 'particles';
    try {
      var params = new URLSearchParams(window.location.search);
      var requested = params.get('preset');
      if (requested) {
        for (var i = 0; i < PRESETS.length; i++) if (PRESETS[i].id === requested) initialId = requested;
      }
    } catch (error) { /* ignore */ }

    document.documentElement.dataset.labReady = 'loading';
    applyPreset(initialId, { updateUrl: false });
    window.__lab = {
      state: state,
      presets: PRESETS,
      ready: function () { return state.ready === true; },
      run: function () { runPipeline({ reason: 'manual' }); },
      selectPreset: function (id) { selectPreset(id); },
      selectStage: function (id) { selectStage(id); },
      jump: function (line, column, endLine, endColumn) { jumpToSpan(line, column, endLine, endColumn); },
      getReport: function () { return state.report; },
      getSource: function () { return els.editor.value; },
      getRaw: function () { return state.rawJson; },
      getStage: function () { return state.stage; },
      setSource: function (source) {
        els.editor.value = source;
        handleEditorInput();
      },
      runNow: function () {
        clearTimeout(autoTimer);
        runPipeline({ reason: 'manual' });
      },
      wasmInfo: function () { return state.wasmInfo; },
      lastReason: 'initial',
    };

    bootWasm();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
