# Phase-10 independent audit — v0.8.0: WGSL module directives (`enable` / `requires` / `diagnostic`) and extension-gated built-ins end-to-end, IR directives + validator, wasm/lab refresh, fresh stage-1 + Rattle proof

Auditor: independent reviewer (`auditor`), 2026-12-20 23:47 – 2026-12-21 00:30 CST.
The auditor did not write `src/`; the files written by the auditor are this report,
`tests/phase10_audit.rs` (12 new root probes, 915 lines) and a v0.8.0 refresh of
`tests/phase9_audit.rs` (8 probes, kept at 8). `tests/phase8_audit.rs` and
`tests/phase7_audit.rs` were already version-agnostic and are unchanged. Task: `task-90`.

**Batch (v0.8.0, minor release; eight existing `src/` modules extended, no new module):**
WGSL **module directives** `enable` / `requires` / `diagnostic` now parse into
`wgsl_parser::Module::directives` (registry, spans, ordering, grammar errors), are
validated by `wgsl_semantics` (unknown extension, duplicate, enable/requires
conflict, diagnostic rule), gate the extension-only `@builtin` value names
(`primitive_index`, `clip_distances`, the `linear_indexing` pair
`global_invocation_index`/`workgroup_index`, and the four `subgroups` built-ins) in
both `wgsl_semantics` and `wgsl_interface` (with `clip_distances` required to be a
fixed-size `array<f32, N>`, N > 0), are carried through `wgsl_lower` as
`naga_ir::Module::directives` (source spelling kept, severity typed), are validated
by `naga_validate` (directive errors reported first, `ModuleInfo` exposes canonical
sets; new capabilities `LINEAR_INDEXING` and `SUBGROUP` gate the built-ins), and are
re-emitted before all declarations by `wgsl_emit` (comma lists flattened to one
directive per line; aliases preserved; round-trip stable). The wasm build, the
WGSL Compiler Lab (now **10 presets**, adding `directives` and
`directive-gating`), the report schema and the docs were refreshed for v0.8.0; a
fresh arm64 stage-1 build and a fresh full Rattle `--proved` run replace the
carried-forward v0.7.0 evidence.

**Verdict:** one real contract defect was found in the new validator capability
work, reported immediately, fixed and re-audited: **F1 — `Capabilities` had no
`SUBGROUP` bit and the four `subgroups` built-ins were not capability-gated**, so
`ValidationOptions::wgsl_core()` (capabilities `NONE`) accepted a module using
`@builtin(subgroup_size)` whereas `primitive_index`, `clip_distances` and the
`linear_indexing` built-ins were rejected with `MissingCapability`. The owner added
`Capabilities::SUBGROUP = 1 << 19`, gated `SubgroupSize` / `SubgroupInvocationId` /
`SubgroupId` / `NumSubgroups`, extended `ALL`/`default`, and added two owner tests;
the auditor re-ran the matrix (§6.2): `wgsl_core()` → `MissingCapability` naming
`SUBGROUP`, explicit `SUBGROUP`/`ALL`/default → OK. `src/naga_validate.rs` changed
(`src/` `24d9c614…` → `607d13dd…`); the 23:52 stage-1/proof were discarded as stale
and the final stage-1 + full `--proved` evidence in §9 is built from `607d13dd…`.

Everything else passed. Parser forms/spans/errors, semantics rules and error spans,
extension gating in semantics and interface, IR directives, validator directive
rules and precedence, emit text and 18-shader round-trip fixed points, pipeline stage
attribution, the refreshed wasm/report/lab, docs and the fresh evidence all match
the module headers, the WGSL spec expectations noted below and the versioning
policy. Findings F2–F8 are INFO notes / documented deviations / caveats. Final root
suite: **1974 passed, 0 failed, 4 ignored, 0 warnings = 1964 unit/integration across
45 targets + 10 doc-tests** (includes the 12 new `tests/phase10_audit.rs` probes and
the 8 refreshed `tests/phase9_audit.rs` probes; owner-only 1954 = 1944 + 10 across
44 targets).

---

## 1. Snapshot (final)

### 1.1 Changed core source (`src/` tree `607d13ddff1d2a78…`)

| file | bytes | lines | SHA-256 (first 16) |
|---|---:|---:|---|
| `src/wgsl_parser.rs` | 136016 | 3759 | `5a9da46d6e3f0b56` |
| `src/wgsl_semantics.rs` | 464686 | 12118 | `69d5291f5f763091` |
| `src/wgsl_interface.rs` | 152343 | 3952 | `cf4b065179dc6efb` |
| `src/naga_ir.rs` | 126839 | 3638 | `a18191d949dc2fb6` |
| `src/wgsl_lower.rs` | 287909 | 7800 | `cdbeb3f6b3aa5e4a` |
| `src/naga_validate.rs` (post-F1) | 371156 | 9296 | `af040b7407fa4ef4` |
| `src/wgsl_emit.rs` | 191575 | 5184 | `0beec31c93b0a84f` |
| `src/wgsl_pipeline.rs` | 14641 | 412 | `054f1c9808bb1877` |

`src/` is still **37 `.rs` = 35 public modules + `lib.rs` + `tests.rs`**; no module
was added. `VERSION` is `0.8.0`; `Cargo.toml` / `Cargo.lock` root `wgpu-rattle` are
0.8.0; `tools/rattle-wasm` is now `rattle-wasm` **0.8.0** → `wgpu-rattle` 0.8.0.

### 1.2 Tests, tools, smoke

| file | bytes | lines | SHA-256 (first 16) |
|---|---:|---:|---|
| `tests/wgsl_parser_tests.rs` (+4 net) | 125925 | 3252 | `eb3b7d25ee098a14` |
| `tests/wgsl_semantics_tests.rs` (+4) | 133282 | 3303 | `658b4fd6b2137ff5` |
| `tests/wgsl_interface_tests.rs` (+2) | 128099 | 3760 | `66aad9eab04015cc` |
| `tests/wgsl_lower_tests.rs` (+3) | 113548 | 3222 | `e45da900543266de` |
| `tests/wgsl_emit_tests.rs` (+4) | 70232 | 2022 | `14f4ef1b7df3ae46` |
| `tests/naga_ir_tests.rs` (+2) | 158839 | 4039 | `e0bab4008942f355` |
| `tests/naga_validate_tests.rs` (+4, incl. 2 F1) | 333784 | 7694 | `ddad1be75dd61ff9` |
| `tests/wgsl_pipeline_tests.rs` (+4) | 32566 | 782 | `1e7eb400bcdc8194` |
| `tests/phase4_audit.rs` (directive probes replaced) | 89957 | 2376 | `8b51b35e7fe9db28` |
| `tests/phase9_audit.rs` (auditor, v0.8.0 refresh) | 21821 | 508 | `e41d5964a762145d` |
| `tests/phase10_audit.rs` (new, auditor) | 50583 | 915 | `feccbc2a985d5e2b` |
| `tools/rattle-smoke/src/main.rs` (extended) | 22701 | 694 | `76ae793cc09d5e07` |
| `tools/rattle-wasm/src/ast.rs` | 28018 | 875 | `0c5bb375e7071169` |
| `tools/rattle-wasm/src/report.rs` | 71231 | 2050 | `c43d5e3195cb4432` |
| `tools/rattle-wasm/tests/presets.rs` (12 tests) | 21784 | 481 | `2f3fde728c95d04a` |
| `tools/rattle-wasm/tests/browser_check.py` (250 checks) | 47409 | 986 | `f194cc65c99be209` |
| `scripts/build-wasm.sh` (unchanged) | 5139 | 160 | `06d726485e99f94d` |

Source fingerprints: `src/` **`607d13ddff1d2a7861f7accfecc2720fe499f5260522b54ebfda58af5b131ad2`**,
`tools/rattle-smoke/src` **`115eca05714ce712f6ba1982514f537865c8b8fbc4de362d54514b90e655e55c`**,
`rattle/library/third_party` `d3b8b36a…` (unchanged).

Owner test deltas vs v0.7.1 (+27): parser +4, semantics +4, interface +2, lower +3,
emit +4, naga_ir +2, naga_validate +4 (2 directive + 2 F1 capability), pipeline +4;
`phase4_audit` keeps 10 tests (its old “directives are `UnsupportedConstruct`”
assertions were replaced by directive-parse probes — reviewed: the old expectation
is obsolete because directives are now supported, not weakened).

### 1.3 Wasm, lab, docs (final; see §7/§8 for details)

| file | bytes | lines | SHA-256 (first 16) |
|---|---:|---:|---|
| `docs/rattle_core.wasm` (v0.8.0) | **905608** | — | **`8f58dd3211ad9372…`** |
| `docs/wgsl-lab.js` (10 presets) | 102962 | 2344 | 71cbb055c0094051 |
| `docs/wgsl-lab.html` | 25579 | 411 | a5142e1ef73eb300 |
| `docs/wgsl-lab.css` | 74659 | 4056 | 98ad50bc18af740f |
| `docs/wgsl-lab.md` | 35889 | 547 | d80d4960aafa8b5c |
| `tools/rattle-wasm/README.md` | 4260 | 87 | 138a6b1a20dd778e |
| `docs/versioning.md` (v0.8.0 entry) | 2633 | 46 | `617d62aba106346f` |
| `README.md` | 142550 | 590 | e1aad9ab5a03b4f4 |
| `README.zh-CN.md` | 135035 | 598 | d28c267e6440cda2 |
| `docs/index.html` | 135918 | 1584 | 1d0acc338629ab75 |
| `docs/demo.md` | 85289 | 1294 | c80d73d442a65ca4 |
| `docs/local-rattle-arm64.md` | 128483 | 1706 | d2c7a998ee3d7186 |
| `docs/screenshot.png` | 1324273 | — | 8cc894369c57d105 |

Wasm SHA-256: `8f58dd3211ad9372aeef15e24163f736fd7b829dcf1a814d68b1a25cd1bff8fa`.
Screenshots: the refreshed `docs/screenshot.png` and the new lab captures are
described in §7.

---

## 2. Scope and method

* Read the full `git diff` of the eight changed `src/` modules (parser registry +
  directive parsing, semantics directive checks + builtin gating, interface
  `required_extension` / `BuiltinRequiresExtension` / `InvalidClipDistancesType`,
  IR directive types + new `BuiltIn` names, lowering copy + builtin map, validator
  directive rules + capabilities, emitter directive writer, pipeline docs) and of
  the owner tests; checked the module headers' documented rules, deviations and
  omissions.
* Wrote an independent 12-probe suite, `tests/phase10_audit.rs`, from the WGSL
  grammar / directive expectations and the documented contract (not from the owner
  tests): parser forms + spans + error kinds/spans; semantics valid/error matrix;
  builtin gating in semantics and in the interface; documented omissions; lowering /
  IR / `ModuleInfo`; validator directive rules + precedence; validator capability
  masks (incl. the F1 regression); 18-shader round-trip fixed points; emitted text
  and error stage attribution; version discipline. Diagnostic matrices were run
  first in a throw-away harness and then turned into assertions (see §10).
* Re-ran the refreshed wasm crate tests and the headless-Chrome acceptance, read the
  refreshed report code, and independently ran the native `rattle-report --raw`
  over the two new lab presets (`directives`, `directive-gating`) to verify the
  v0.8.0 report fields (§7).
* Verified evidence from scratch: stage-1 `SHA256SUMS`, smoke ELF hash/BuildID,
  qemu run, proof crate regeneration for the new `src/` + smoke, proof
  `SHA256SUMS`, proof ELF hash/BuildID and qemu run, and the proof-crate/main.rs
  bytes (§9).
* Audited the refreshed docs (README, README.zh-CN, index, demo, local-rattle,
  wgsl-lab, wasm README, versioning) for version/test/proof/wasm numbers and links
  about the directive behaviour (§8). The auditor did not modify `src/`, wasm, labs
  or docs other than this report and the two test files.

The audit was deliberately adversarial about the *new* surfaces: AST span fidelity
for directives, alias vs canonical comparisons in every layer, duplicate/conflict
ordering, diagnostic severity/rule validation in both AST and hand-built IR,
whether `primitive_index` (the phase-5 F3 over-accept) is now really gated in both
layers, `clip_distances` type handling, capability gating of every gated builtin,
and whether directives survive lowering / validation / emission / a second parse
without drift.

---

## 3. Parser (`wgsl_parser`)

### 3.1 Accepted forms (probe `directive_parser_forms_probe`)

| form | result |
|---|---|
| `enable f16;` | 1 `Enable` directive, name `f16`, severity `None`, `rule` `None` |
| `enable f16, clip_distances;` | 2 entries in list order; both carry the span of the whole directive (`enable f16, clip_distances;`), each has its own `name_span` (`f16`, `clip_distances`) |
| `enable f16,;` / `enable f16, clip_distances,;` | trailing comma accepted; 1 / 2 entries |
| `requires packed_4x8_integer_dot_product, unrestricted_pointer_parameters, pointer_composite_access, readonly_and_readwrite_storage_textures;` | 4 `Requires` entries in order |
| `diagnostic(off, derivative_uniformity);` | `Diagnostic`, `severity=Off`, `name=rule="derivative_uniformity"`, `rule` set; span covers the whole `diagnostic(...);`, `name_span` covers `derivative_uniformity`, `severity_span` covers `off` |
| `diagnostic(warning, myns.rule);` | namespaced rule accepted, `name = rule = "myns.rule"` |
| `diagnostic(off, derivative_uniformity,);` | trailing comma accepted |
| all four severities `error` / `warning` / `info` / `off` | map to the matching `DiagnosticSeverity`; `as_str()` round-trips |
| standard rules `derivative_uniformity`, `subgroup_uniformity`; namespaced `a.b` | all accepted |
| mixed order `diagnostic; requires; enable; diagnostic;` | source order preserved across kinds |
| `enable primitive-index, shader-f16;` | hyphenated aliases accepted as one name each (`primitive-index`, `shader-f16`); source spelling kept in the AST |
| `requires unrestricted-pointer-parameters;` | hyphenated alias accepted |
| `enable alias;` | context-dependent names may be keywords/reserved words; name `alias` |
| comments between directives, empty `;` statements, `; enable f16; fn …` | accepted |
| `diagnostic(...); const_assert true; fn …` | directive before a `const_assert` accepted |
| `@diagnostic(off, derivative_uniformity) fn f() {}` | **not** a module directive: `directives` empty, the function carries one generic attribute |
| empty module / module with no directives | `directives` empty |

Details: a comma-separated list is flattened into one `ModuleDirective` per name
(parser header documents this), all entries share the whole-directive span; the
`name_span` is the name token; aliases are not canonicalized in the AST or IR (so
emission round-trips the source spelling) — canonicalization happens in
`canonical_extension_name` at the semantics / interface / validator layers.

### 3.2 Rejected forms (probe `directive_parser_errors_probe`) — kind and error-span text

| source | kind | span text |
|---|---|---|
| `enable;` | `ExpectedIdentifier` | `;` |
| `enable , f16;` | `ExpectedIdentifier` | `,` |
| `enable f16 fn f() {}` | `UnexpectedToken` | `fn` |
| `enable 1;` | `ExpectedIdentifier` | `1` |
| `requires;` | `ExpectedIdentifier` | `;` |
| `fn f() {} enable f16;` | `MisplacedDirective` | `enable` |
| `const_assert true; enable f16;` | `MisplacedDirective` | `enable` |
| `struct S { a: i32 } enable f16;` | `MisplacedDirective` | `enable` |
| `@id(0) enable f16;` | `MisplacedDirective` | `enable` |
| `@id(0) fn f() {} enable f16;` | `MisplacedDirective` | `enable` |
| `diagnostic(fatal, derivative_uniformity);` | `InvalidModuleDirective` | `fatal` |
| `diagnostic(derivative_uniformity);` | `InvalidModuleDirective` | `derivative_uniformity` (read as the severity name; message says unknown diagnostic severity) |
| `diagnostic(off, a.b.c);` | `UnexpectedToken` | `.` (after two-segment rule) |
| `diagnostic(off, .b);` | `ExpectedIdentifier` | `.` |
| `diagnostic(off, derivative_uniformity;` | `UnexpectedToken` | `;` |
| `diagnostic(off);` | `UnexpectedToken` | `)` |
| `diagnostic(off, derivative_uniformity, extra);` | `UnexpectedToken` | `extra` |
| `enable f16, ` (EOF) | `UnexpectedEndOfInput` | at EOF |

`@diagnostic(off, derivative_uniformity)` on a **statement** is a parse error
(attributes on statements are not supported; see F2). Duplicate directives and
`enable primitive_index, primitive-index;` parse fine (semantics rejects them).
`enable f16x;` parses as the unknown name `f16x` (no prefix match); `enable F16`
is a different (unknown) name — names are case-sensitive.

Ordering is enforced at the directive keyword: after a declaration, `const_assert`,
`struct`, or function attribute the error is `MisplacedDirective` at the directive
keyword, not at the item start. A directive is accepted after stray `;` and after
comments. All these match the parser header and the WGSL "directives precede
declarations" rule.

---

## 4. Semantics (`wgsl_semantics`)

### 4.1 Valid modules and exposed state (probe `directive_semantics_rules_probe`)

* `enable primitive_index, clip_distances, linear_indexing, subgroups, f16, f64,
  dual_source_blending;` → `SemanticProgram::enabled_extensions` is exactly that
  canonical order; `is_extension_enabled("primitive_index")` true.
* `requires packed_4x8_integer_dot_product;` → `required_extensions` =
  `["packed_4x8_integer_dot_product"]`, `is_extension_required(...)` true;
  `diagnostic(off, derivative_uniformity);` is recorded in `program.directives`
  (9 directives kept in source order in the mixed case).
* Aliases: `enable primitive-index, shader-f16; requires packed_4x8_integer_dot_product;
  diagnostic(info, myns.rule);` → **canonical** sets `["primitive_index","f16"]` /
  `["packed_4x8_integer_dot_product"]`; the queries accept canonical and alias
  spellings; `program.directives[0].name` keeps `"primitive-index"`.
* All four language extensions in `requires` accepted.
* Diagnostic directives: standard rules, `subgroup_uniformity`, namespaced
  `myns.rule`, and **repeated** diagnostics (even with different severities) are
  accepted — documented: they have no effect (there is no uniformity analysis).
* A directives-only module (`enable f16;` / `diagnostic(...);`) and the empty module
  are valid; `SemanticProgram::directives` is `[]` for the empty module.
* Documented deviations verified: `enable packed_4x8_integer_dot_product;` and
  `requires f16;` are accepted (any known extension in either directive; WGSL's
  enable-/language-extension sets are disjoint); extension scalar types are **not**
  gated — `var x: f16` / `f64` / `i64` / `u64` are accepted without `enable`.

### 4.2 Errors (same probe) — all spans point at the offending name token

* `enable nope;` → `UnknownExtension` at `nope`; `requires nope;` → same;
  `enable F16;` → `UnknownExtension` (case-sensitive).
* `enable f16; enable f16;` → `DuplicateExtensionDirective` at the second `f16`;
  `enable f16; enable shader-f16;` → duplicate at `shader-f16` (canonical compare);
  `enable f16, f16;` → duplicate at the second `f16` inside the list;
  `requires f16; requires f16;` → duplicate.
* `enable f16; requires f16;` and the reverse → `ConflictingExtensionDirectives` at
  the second name; `enable primitive_index; requires primitive-index;` → conflict
  (alias vs canonical).
* `diagnostic(off, not_a_rule);` → `InvalidDiagnosticDirective` at `not_a_rule`;
  `diagnostic(off, Derivative_Uniformity);` → invalid (case-sensitive).
* Multiple independent errors are all collected and span-sorted:
  `enable nope; enable f16; enable f16; fn f() {}` →
  `[UnknownExtension, DuplicateExtensionDirective]`;
  `diagnostic(off, bad_rule); enable nope; fn f() {}` →
  `[InvalidDiagnosticDirective, UnknownExtension]` in span order.
* Diagnostic directives themselves never affect errors (e.g. an `off` rule next to
  an unrelated type error is inert).

### 4.3 Builtin gating (probe `builtin_gating_semantics_probe`)

Without the matching `enable`, the attribute is rejected with
`SemanticErrorKind::BuiltinRequiresExtension`; the error span is the whole
`@builtin(...)` attribute (e.g. `@builtin(primitive_index)`), and the message names
the extension and suggests `enable <ext>;`. With `enable <ext>;` (or an alias) it
is accepted.

| builtin(s) | required extension | gated without | accepted with |
|---|---|---|---|
| `primitive_index` (fragment input, direct or via struct `In`) | `primitive_index` | ✓ (`@builtin(primitive_index)` span) | `enable primitive_index;` / `enable primitive-index;` |
| `global_invocation_index`, `workgroup_index` | `linear_indexing` | ✓ | `enable linear_indexing;` |
| `subgroup_size`, `subgroup_invocation_id`, `subgroup_id`, `num_subgroups` | `subgroups` | ✓ | `enable subgroups;` |
| `clip_distances` (vertex output struct member) | `clip_distances` | ✓ | `enable clip_distances;` |

Also verified: a different extension does not satisfy the gate (`enable
clip_distances;` / `enable f16;` + `@builtin(primitive_index)` still errors); a
`@builtin(primitive_index)` struct member is gated even when the struct is unused
and when used through `struct In`; a `clip_distances` struct member in an **unused**
struct is gated too (the semantic layer inspects every `@builtin` attribute);
core builtins (`front_facing`, `local_invocation_index`) work with no directive;
`enable primitive_index;` does not enable the other extensions. The semantic layer
only gates names here — stage/direction and type rules are enforced later by the
interface/validator (verified: `compile_wgsl` reports `Validate` for those cases,
§6.4).

---

## 5. Interface (`wgsl_interface`)

Probe `builtin_gating_interface_probe` (and the phase-5 F3 closure):

* **`primitive_index` is now really gated** (this was phase-5 F3: it used to be
  treated as a core fragment input). Without `enable primitive_index;`:
  `BuiltinRequiresExtension { builtin: PrimitiveIndex, extension: "primitive_index" }`;
  with `enable primitive_index;` or `enable primitive-index;` → accepted (also via
  `struct In { @builtin(primitive_index) p: u32 }`); a different enable does not
  help. With the extension enabled the old stage/type rules still apply:
  vertex input → `BuiltinNotAvailable`; `vec2<u32>` → `InvalidBuiltinType`; the
  correct type is `u32`.
* **`linear_indexing`**: `global_invocation_index` / `workgroup_index` are
  `BuiltinRequiresExtension` without `enable linear_indexing;`, accepted with it,
  and `BuiltinNotAvailable` in a fragment entry point.
* **`subgroups`**: `subgroup_size`, `subgroup_invocation_id`, `subgroup_id`,
  `num_subgroups` are gated on `enable subgroups;`; `subgroup_invocation_id` is
  allowed as a fragment input; `subgroup_id` in a fragment input is
  `BuiltinNotAvailable`; all four are allowed as compute inputs.
* **`clip_distances`**: gated on `enable clip_distances;`; when enabled it must be
  a vertex output of a fixed-size `array<f32, N>` with `N > 0`:
  - OK: `array<f32, 1>`, `array<f32, 2>`, `array<f32, 3>` (the optional
    `max_clip_distances` limit is deliberately not checked — documented);
  - `InvalidClipDistancesType`: `array<f32>` (runtime-sized), `array<i32, 2>`,
    `array<f32, 0>`, `vec4<f32>`, `f32`;
  - as a fragment input: `BuiltinNotAvailable`; as a direct vertex result without a
    `position` output: `MissingVertexPosition`.
* Extension scalar types are still ungated in interface IO: a fragment input of
  type `f16` is accepted without `enable f16;` (documented).
* **`@blend_src` is not gated on `enable dual_source_blending;`** — the valid
  dual-source output structure is accepted both with and without the directive
  (documented omission, §5 of the interface header; recorded as F3/INFO, not a
  defect against the documented contract).

The interface error payloads are structured (`BuiltinRequiresExtension { builtin,
extension }`, `BuiltinNotAvailable { builtin, stage, direction }`,
`InvalidBuiltinType { builtin, expected, found }`) and the messages name the
required `enable <ext>;` directive.

---

## 6. Lowering, IR, validator, emit, pipeline

### 6.1 IR directives (`directive_lowering_ir_probe`)

* `enable f16, clip_distances; requires packed_4x8_integer_dot_product;
  diagnostic(warning, myns.rule); fn f() {}` lowers to exactly
  `[Enable:f16, Enable:clip_distances, Requires:packed_4x8_integer_dot_product,
  Diagnostic:myns.rule(Some(Warning))]` in source order — no spans in the IR.
* Aliases preserve their source spelling in `Module::directives`
  (`primitive-index`, `shader-f16`) while `Module::enabled_extensions()` returns
  canonical names (`["primitive_index", "f16"]`); `is_extension_enabled` accepts
  canonical and alias spellings; `Module::required_extensions()` likewise.
* All four `DiagnosticSeverity` values map to the matching IR enum
  (`error/warning/info/off`).
* `validate_module` returns `ModuleInfo` with canonical `enabled_extensions` /
  `required_extensions`.
* Gated builtins lower to the right IR `BuiltIn` variants (inspected on the
  lowered `FunctionArgument::binding`): `PrimitiveIndex`,
  `GlobalInvocationIndex`, `WorkgroupIndex`, `SubgroupSize`,
  `SubgroupInvocationId`, `SubgroupId`, `NumSubgroups`; `clip_distances` is a
  struct-member binding (the IR entry-point result carries no direct binding for a
  struct result), and the emitted text re-creates the `@builtin(clip_distances)`
  member (§6.3). Round-trip of the `clip` shader is stable.

### 6.2 Validator (`validator_directives_probe`, `validator_capability_gates_probe`)

Hand-built / mutated IR modules exercise every directive rule; errors carry
`ValidationErrorKind` and `context.directive_index`:

| IR directive shape | error |
|---|---|
| `Enable`/`Requires` unknown name | `UnknownExtension` |
| `Enable f16` + `Enable shader-f16` (or duplicate `Requires`) | `DuplicateExtension` |
| `Enable f16` + `Requires f16` | `ConflictingExtension` |
| `Diagnostic` with `severity: None` | `InvalidDirective` |
| `Diagnostic` with `name: "nope"` / `name: ""` | `InvalidDirective` |
| `Enable`/`Requires` with `severity: Some(..)` | `InvalidDirective` |
| `Enable` with empty name | `UnknownExtension` |
| namespaced `Diagnostic(Info, "myns.rule")`, aliases (`primitive-index`, `shader-f16`) | OK |

`directive_index` is `Some(1)` for the second directive. **Precedence:** a module
with an unknown directive *and* a broken type arena reports the directive error
first (`UnknownExtension` before the type error) — validator order step 1 holds.
The validator does **not** require an `enable` directive for extension builtins:
clearing the directives of a valid `primitive_index` module still validates under
the default (all-capability) options, and is rejected under `wgsl_core()`.

**Capabilities (`validator_capability_gates_probe`, includes the F1 regression):**

| module builtin | `wgsl_core()` (NONE) | explicit capability | default / ALL |
|---|---|---|---|
| `primitive_index` | `MissingCapability` | `PRIMITIVE_INDEX` → OK | OK |
| `clip_distances` | `MissingCapability` | `CLIP_DISTANCES` → OK | OK |
| `global_invocation_index` | `MissingCapability` | `LINEAR_INDEXING` → OK | OK |
| `subgroup_size` (all four subgroup builtins) | **`MissingCapability`** (after F1) | `SUBGROUP` → OK | OK |

`Capabilities::ALL` and `Capabilities::default()` contain `SUBGROUP`; the
`MissingCapability` message names `SUBGROUP`. See F1 for the before/after.

### 6.3 Emitter and round-trip (`directive_roundtrip_probe`)

* 18 shaders round-trip to a **fixed point**: basic `enable`, alias
  `enable primitive-index`, comma list, trailing commas, mixed directive order
  with namespaced rule, diagnostic-only, requires-only, enable-only module, empty
  module, `linear_indexing` + both builtins, all four subgroups builtins,
  `clip_distances` struct output, switch + directive, all seven enable
  extensions, comments/newlines, duplicate diagnostic, alias list, and all four
  language extensions. For each: `rt.wgsl_stable()`, the IR directive summary of
  the first and second compile is identical, and a third compile equals the second
  text.
* Emitted text: directives come first, one per line, before every declaration;
  a comma list is split (`enable primitive-index;\nenable shader-f16;\n...`), the
  source alias spelling is kept, `diagnostic(<severity>, <rule>);` has a space
  after the comma, and the order is the IR order:
  `enable primitive-index;` < `enable shader-f16;` < `requires …;` <
  `diagnostic(warning, myns.rule);` < `@compute`. An `enable`-only module emits
  `enable f16;` followed by the next declaration on the next line; the empty module
  emits `""`. The second pass is a fixed point for comma lists (`enable f16;\nenable
  clip_distances;`) too.
* Invalid IR directives are rejected with `EmitErrorKind::InvalidIr`: empty
  `Enable` name; `Diagnostic` without severity; and an unknown extension via
  `emit_module` (which validates first; the validation message is wrapped as
  `InvalidIr`). Valid alias/namespaced directives emit fine.

### 6.4 Pipeline stages (`directive_pipeline_and_emit_errors_probe`)

| input | stage |
|---|---|
| `enable nope;`, `requires nope;`, `diagnostic(off, nope);` | `Semantics` |
| duplicate `enable f16; enable f16;`, `enable f16; requires f16;` | `Semantics` |
| `@builtin(primitive_index)` without `enable primitive_index;` | `Semantics` |
| directive after a declaration (`… enable f16;`), bad severity `diagnostic(fatal, …)` | `Parse` |
| `@builtin(primitive_index)` with a wrong type (`vec2<u32>`) | `Validate` |
| `clip_distances` with a wrong type (`vec4<f32>`) | `Validate` |
| wrong stage for a gated builtin (`subgroup_size` as a vertex input) | `Validate` |

All error cases carry a source span. A valid module with four directives
(`enable f16, clip_distances; requires packed_4x8_integer_dot_product;
diagnostic(off, derivative_uniformity);`) carries all four through every stage:
`Compilation::ast.directives` (4), `semantics.directives` (4),
`module.directives` (4), `semantics.enabled_extensions` /
`info.enabled_extensions` = `["f16","clip_distances"]`, `required_extensions` =
`["packed_4x8_integer_dot_product"]`, and the emitted text starts with the four
directive lines in order.

Owner pipeline tests additionally cover the directive shader fixed point and the
list-flattening stability; the auditor's 18-case round-trip probe covers the same
surface independently.

---

## 7. Wasm, report and WGSL Compiler Lab refresh

* **`docs/rattle_core.wasm`**: rebuilt for v0.8.0 from the final `src/` (mtime
  23:57:35 CST), **905 608 B**, SHA-256
  `8f58dd3211ad9372aeef15e24163f736fd7b829dcf1a814d68b1a25cd1bff8fa` (was
  883 796 B / `97de34da…` in v0.7.1). The ABI probe re-checks: wasm magic,
  no imports, no custom sections, the raw exports, the embedded Rust panic
  strings, and the embedded current version `0.8.0` (the v0.7.1 `0.7.1` needle was
  updated). `tools/rattle-wasm/Cargo.toml` + lock are `rattle-wasm` 0.8.0 →
  `wgpu-rattle` 0.8.0; `tools/rattle-wasm/README.md` and `docs/wgsl-lab.md` state
  the same 905 608 B / `8f58dd32…` / 12 Cargo tests / 250 browser checks.
* **Report schema (v0.8.0)**: `ast` now includes `directive.enable` /
  `directive.requires` / `directive.diagnostic` nodes with `tag` `Enable` /
  `Requires` / `Diagnostic`, the directive name as label and the directive text as
  detail (`severity off · diagnostic(off, derivative_uniformity);`); `semantics`
  has `counts.directives`, `directives[]` (`{kind,name,severity,rule}`),
  `enabledExtensions` / `requiredExtensions`; `ir` has `counts.directives`,
  `directives[]` (`{kind,name,severity}`) and `enabledExtensions` /
  `requiredExtensions`; `validation` has `counts.{directives,enabledExtensions,
  requiredExtensions}` and the two sets; `summary` has `directives` and
  `enabledExtensions`. Native `rattle-report --raw` over the lab's `directives`
  preset: `version: "0.8.0"`, `ok: true`, 2 directives, `enabledExtensions:
  ["primitive_index"]`, both AST directive nodes, both semantic directives
  (severity `"off"`), both IR directives, validation enabled
  `["primitive_index"]`, and emitted text starting with
  `enable primitive_index;\ndiagnostic(off, derivative_uniformity);\n` with
  `roundtrip.stable = true` (identical first/second hash). Over the
  `directive-gating` preset: `ok: false`, `stage: "semantics"`, error kind
  `BuiltinRequiresExtension`, message “…requires the `primitive_index` language
  extension; add `enable primitive_index;` to the module”, **line 4, column 7**,
  and the IR/Validate/Emit/Round-trip stages are `skipped`.
* **Lab**: `docs/wgsl-lab.js` now has **10 presets** — `particles`, `textured`,
  `switch`, `overrides`, **`directives`**, **`directive-gating`**, `parse-error`,
  `semantic-error`, `validate-error`, `roundtrip-drift` (8 in v0.7.1); the two new
  presets deep-link (`?preset=directives`, `?preset=directive-gating`); the AST
  family includes `directive`; the semantics view shows module directives and the
  enabled/required sets; the stage views show the directive content.
* **Independent runs (auditor):** `cargo test --manifest-path
  tools/rattle-wasm/Cargo.toml` → **12 passed, 0 failed** (10 in v0.7.1; +2
  directive report tests); `python3 tools/rattle-wasm/tests/browser_check.py` →
  **250 checks passed, 0 failed** (195 in v0.7.1; +55 directive/lab checks;
  includes the `directives` stage tabs, the `directive-gating` verdict line 4 col
  7 and the single error stage, and the raw report fields), screenshots written to
  `/tmp/p10-shots2/` (20 PNGs incl. `lab-directives.png`,
  `lab-directive-gating.png`, `stage-directives-ast.png`,
  `stage-directives-semantics.png`, `stage-directives-ir.png`,
  `stage-directives-validation.png`). `docs/wgsl-lab.md` describes 10 presets, 12
  Cargo tests, 250 checks, the directive report fields, and the 905 608 B artifact.
* The wasm itself was rebuilt by the owner (not the auditor); the auditor verified
  size/hash/embedded version, ran the crate tests and the browser acceptance
  against the shipped wasm, and inspected the native report over the new presets.
  Not re-run by the auditor: a byte-for-byte wasm-vs-native report differential for
  every preset (phase 9 did that for the old builder; both paths share `report.rs`
  and the wasm tests + 250 browser checks exercise the new fields). See §12.

---

## 8. Version discipline and docs (v0.8.0)

* `VERSION` **0.8.0** (single line); `Cargo.toml` `version = "0.8.0"`; `Cargo.lock`
  root `wgpu-rattle` 0.8.0; `tools/rattle-wasm/Cargo.lock` `wgpu-rattle` 0.8.0 and
  `rattle-wasm` 0.8.0; the wasm embeds `0.8.0` (ABI probe + report version).
* `docs/versioning.md` (2 633 B, 46 lines, `617d62ab…`): the current series adds
  **v0.8.0** — “WGSL module directives (`enable`, `requires`, `diagnostic`) and
  extension-gated built-ins (`primitive_index`, `clip_distances`,
  `linear_indexing`, `subgroups`) end-to-end; directives carried in the IR and
  re-emitted; new functional language surface.” The v0.7.1/v0.7.0 entries, the
  MINOR/PATCH rules and the release checklist are kept.
* `README.md`, `README.zh-CN.md`, `docs/index.html`, `docs/demo.md` are refreshed
  to **v0.8.0** (2026-12-21) and state the new counts: **1974 passed / 0 failed /
  4 ignored**, 1 964 unit/integration across 45 targets + 10 doc-tests; 35 modules;
  wasm 905 608 B / 8f58dd32…; 12 Cargo tests / 250 browser checks / 10 presets;
  fresh stage-1 (154 s, smoke 4,674,264 B / `bebefbd1…` / BuildID `6cec3bda…`) and
  fresh proof numbers (§9); the phase-10 audit summary and the directive feature
  description; proof/test tables (`1974`, `1,724` rules, `157` audit oracles,
  `45` targets) match the suite and this report. §8.1 lists the audited bytes.
* `docs/local-rattle-arm64.md` and `docs/screenshot.png` are refreshed for
  v0.8.0 (fresh proof numbers; the old “carried forward / no rerun” v0.7.1 wording
  is replaced by the v0.8.0 re-run). See §9.
* `docs/wgsl-lab.md` / `tools/rattle-wasm/README.md`: 905 608 B, `8f58dd32…`,
  wgpu-rattle 0.8.0, 12 Cargo tests, 250 browser checks, 10 presets (`directives`,
  `directive-gating`), the new report fields.
* `docs/versioning.md`'s checklist (“both READMEs, docs/index.html and the Rattle
  evidence snapshot must agree with VERSION”) holds: the auditor grepped
  README/zh/index/demo/versioning/wgsl-lab/local-rattle/proof tables for the
  current numbers and found no stale `0.7.1` current-release claim (historic
  v0.7.0/v0.7.1 sections remain as history).
* Transient during the batch (fixed before final): the wasm was rebuilt to
  905 608 B / `8f58dd32…` at 00:04, but the first doc refresh still cited the
  earlier 905 436 B / `93dd1b9d…` build (built 23:54–23:57, before the F1 src
  change); `docs/wgsl-lab.md` and `tools/rattle-wasm/README.md` were corrected to
  905 608 / `8f58dd32…` by 00:02. Also observed mid-refresh: `README.md` briefly
  had `@@…@@`-style placeholders waiting for the proof; they are filled
  in the final snapshot. No stale number remains in the audited final docs.

### 8.1 Final docs snapshot

Final docs snapshot (all hashes re-read after the docs refresh; none of the files below changed after this snapshot).

* `README.md` — **142,550 B / 590 lines / `e1aad9ab5a03b4f4…`**: v0.8.0, 1974 passed / 1964 / 45 targets /
  10 doc-tests; 35 modules; `src/` `607d13dd…`, smoke `115eca05…`; fresh stage-1 **154 s**
  (smoke 4,674,264 B / `bebefbd1…` / BuildID `6cec3bda9db5ef05`); fresh proof **1279 s**,
  ELF **2,414,080 B** / `6647c9ff…` / BuildID `f22586f9ee1ae8db`, theorem 292,926,279 B /
  `9de859c7…`, SUMS 217/217, 994 symbols; wasm 905,608 B / `8f58dd32…`, 10 presets, 12
  Cargo tests, 250 browser checks; phase-10 audit summary (F1) and the `docs/phase10-review.md`
  section-9 pointer. Test table: 14 + 69 + 1,724 + 157 + 10 = 1974. Remaining old numbers
  (`1218`, `2,362,336 B`, `319ff44d…`, `1935`, `195`, `883,796`, `97de34da…`, `968`) are in
  historical/release-history/phase-8/9 rows, not current evidence (checked by context).
* `README.zh-CN.md` — **135,035 B / 598 lines / `d28c267e6440cda2…`**: same numbers in Chinese
  (1974, 1,964, 1,724, 157, 154 s, 4,674,264 B / `bebefbd1…`, 1279 s, 2,414,080 B /
  `6647c9ff…`, 905,608 B / `8f58dd32…`, 12 wasm tests, 250 checks, 10 presets, F1); the
  "carried-forward evidence" wording is confined to the v0.7.1 history entries.
* `docs/index.html` — **135,918 B / 1584 lines / `1d0acc338629ab75…`**: release banner
  `v0.8.0 · directives + extension gating`; footer `VERSION 0.8.0`; proof card "Current
  `--proved` run · phase 10 · v0.8.0" with 1279 s / 2,414,080 B / `6647c9ff…` / BuildID
  `f22586f9ee1ae8db`; 1974 tests / 1,964 / 1,724 / 157; wasm 905,608 B / `8f58dd32…` /
  10 presets; 154 s stage-1 / `bebefbd1…`; phase-10 audit card; 13 audit reports (phase-10
  card added); no `@@` tokens left.
* `docs/demo.md` — **85,289 B / 1294 lines / `c80d73d442a65ca4…`**: 1974 tests / 1964 /
  45 targets, stage-1 `4,674,264 B` / `bebefbd1…` / `6cec3bda…` / 154 s; proof 1279 s /
  2,414,080 B / `6647c9ff…`; 12 Cargo tests / 250 checks / 10 presets; phase-10 audit row
  (F1, 12 probes, 18-shader round trip); screenshot recapture row.
* `docs/local-rattle-arm64.md` — **128,483 B / 1706 lines / `d2c7a998ee3d7186…`**: v0.8.0
  is CURRENT (src `607d13dd…`, smoke `115eca05…`, proof crate 36 files `bed7330d…` / main
  24,737 B, proof ELF 2,414,080 B / `6647c9ff…` / BuildID `f22586f9ee1ae8db`, 1279 s from
  00:00:56, qemu exit 0; stage-1 154 s at 23:58:17, wgpu 143 s [15/57/15/56], smoke 5 s;
  smoke ELF 4,674,264 B / `bebefbd1…` / `6cec3bda9db5ef05`; SUMS 31/31 and 217/217); the
  v0.7.1 "carried forward / no rerun" is marked historical; pre-fix v0.8.0 runs marked not
  accepted. Matches the artifacts (hash/bytes/timings).
* `docs/screenshot.png` — **1,324,273 B / 1440×2600 / `8cc894369c57d105…`**: recaptured
  2026-12-21 for v0.8.0 (per demo.md row; the image is 1440×2600).
* `docs/wgsl-lab.md` — **35,889 B / 547 lines / `d80d4960aafa8b5c…`**: 905,608 B /
  `8f58dd32…`, wgpu-rattle 0.8.0, 12 Cargo tests, 250 checks, 10 presets; directive report
  fields; links resolve (auditor probe).
* `tools/rattle-wasm/README.md` — **4,260 B / 87 lines / `138a6b1a20dd778e…`**: 905,608 B /
  `8f58dd32…`, 0.8.0, 12 passed, 250 checks.
* `docs/versioning.md` — 2,633 B / 46 lines / `617d62ab…` (v0.8.0 entry; unchanged in the
  refresh).
* Links: README ↔ `docs/phase10-review.md`, phase-10 audit card on index, demo.md audit row
  all resolve; the phase-9/phase-8 rows and release-history entries keep their historical
  numbers.

---

## 9. Evidence: fresh stage-1 build and full Rattle `--proved` for v0.8.0

The batch changes eight `src/` modules and the smoke main, so the v0.7.0 proof is
**not** carried forward: stage-1 and `--proved` were re-run from `src/`
`607d13dd…` + smoke `115eca05…`. (An earlier 23:52 stage-1 for `24d9c614…` was
discarded when F1 changed `src/naga_validate.rs`; the final run below started
23:58:17 CST.)

### 9.1 Stage 1 (native arm64 → x86-64 Linux ELF): 154 s

* `build/rattle-arm64/summary.txt`: date 2026-12-20T15:58:17Z; src
  `607d13dd…`; smoke `115eca05…`; `wgpu_rattle` steps **4 built**
  (interface 15 s, object 57 s, `--tests` interface 15 s, `--tests` object 56 s =
  143 s); smoke steps **3 built** (interface 1 s, object 2 s, link 2 s = 5 s);
  **total wall time 154 s**; 31 artifacts.
* `build/rattle-arm64/SHA256SUMS`: **31 entries, 31/31 OK**.
* smoke ELF: **4 674 264 B**, SHA-256
  `bebefbd19ac9acf03372b9f7ad66c2be4829b6938efd0ae25421eb63688c32b4`, BuildID
  `6cec3bda9db5ef05` (xxHash), `ELF 64-bit LSB pie executable, x86-64, … static-pie
  linked`. Ran under qemu: **exit 0** (`run-linux.sh`).
* **Extended smoke**: `tools/rattle-smoke/src/main.rs` (22 701 B, 694 lines,
  `76ae793c…`, +12 lines vs v0.7.1) now also compiles + round-trips
  `enable primitive_index;\ndiagnostic(off, derivative_uniformity);\n@fragment fn
  fs_dir(@builtin(primitive_index) p: u32) -> …` (requires stable round-trip →
  else exit 125) and checks the **gating negative**: compiling
  `@fragment fn fs_gate(@builtin(primitive_index) p: u32) -> …` without the enable
  must fail (else exit 126). The smoke run exits 0, so both new assertions hold in
  the Rattle-compiled binary.
* The auditor re-ran the smoke ELF at 00:01 CST → exit 0.

### 9.2 Proof crate regeneration (auditor check)

* proof crate: 36 `.rs` files (35 modules + generated `main.rs`), generated from
  `src/ 607d13dd…` minus `lib.rs`/`tests.rs` + smoke main; **`main.rs` 24 737 B**;
  tree hash **`bed7330d7b8b222dcf86609f9c81455e53e3330768249db78507a3b143c20116`**.
  (v0.7.0's crate was `fb5e4bd3…` / 24 178 B — new `main.rs` includes the extended
  smoke.)
* Generated-file rules inspected: proof `src/` = 36 files (no `lib.rs`/`tests.rs`,
  no `#[cfg(test)] mod tests;`), smoke leading `//!` lines stripped, `use
  wgpu_rattle::` → `use crate::`. The auditor regenerated the crate independently
  into `/tmp/p10-proof-src` with the `prove.sh` generator from the current `src/` +
  smoke main: **36 files**, `main.rs` 24 737 B (`58e77e68…`), tree hash
  **`bed7330d…`** — identical to the tree in
  `/Users/xiaojun/rattle/local/proof-wgpu/src` and to the prove log.

### 9.3 Full Rattle `--proved`: 1279 s

* command: `rattle-run --proved --build-only --threads 2` on the single-crate proof
  (35 modules + smoke main), in the arm64 Alpine Lima VM under qemu-x86_64;
  upstream commit `3237c1496…`, release `rattle-3237c1496`.
* **exit 0**, wall time **real 21m19.443s / user 41m23.564s / sys 0m25.132s**, **1279 s**;
  proof date 2026-12-20T16:00:56Z.
* proof ELF: **2,414,080 B**, SHA-256
  `6647c9fff87cb855d0b8a0dd51d371524380c0c8752ae8dfa300b4494343a1df`, BuildID `f22586f9ee1ae8db`; re-ran under qemu at 00:24 CST
  → **exit 0**.
* `proof/SHA256SUMS`: **217 entries, 217/217 OK**; §9.2 crate hash `bed7330d…`.
* theorem/guest numbers: theorem `proof_wgpu.theorem` 292,926,279 B, SHA-256 `9de859c7e1a72ee35398b242d63dab5b3545045e7a6f28de34d30da232925b5f`; `proof_wgpu.rtb` 6,761,316 B, SHA-256 `c25569e77eaaef908100bc0a528d7c58261289b9148ada79f822a4cb5c1cdace`; `proof_wgpu.rtg` 1,817,005 B, SHA-256 `add3b89e9509f5bf1c37eb52d2dd1f3d4c0a747c2d506426c413fcf7a9f5f2d5` (guest cache `/home/xiaojun.guest/.cache/rattleup/proof_wgpu-aaa8a771a68147d1/`, hashes read from the VM by the auditor; the proved `proof_wgpu.bin` is the verdict, identical to `proof_wgpu.verdict`)
* Reachability: `nm -C` on the proved ELF: **994 `proof_wgpu::` symbols** excluding `proof_wgpu::main` and `proof_wgpu::main.thunk` (996 raw lines; 992 unique names; v0.7.0 had 968 by the same raw-minus-main count) — `wgsl_semantics` 187, `wgsl_lower` 149, `wgsl_const_eval` 128, `naga_validate` 100, `wgsl_parser` 90, `wgsl_emit` 87, `wgsl_interface` 48, `wgsl_lexer` 45, `naga_ir` 34 (docs quote 32 = unique names; the raw lines include three `naga_ir::impl-Arena-T::append` instantiations), `wgsl_pipeline` 10, `pipeline` 14, `format` 13, `bind_group_resource` 13, `bind_group` 13, `pass` 10, `view`/`copy_command`/`copy` 7 each, … **partial**: the smoke executes the directive round trip + the `primitive_index` gating-negative under qemu, while most directive/gating error paths and the validator `Capabilities` gates are theorem-only (README §3 / F7).
* The proof is from the final `607d13dd…` tree (after F1); the earlier 23:52
  stage-1 (for `24d9c614…`) is stale and was superseded by this run.

---

## 10. Tests and coverage

* **Root Cargo** (`cargo test --locked`, Rust 1.88, after the docs refresh):
  **1974 passed, 0 failed, 4 ignored, 0 warnings** = **1964 unit/integration
  across 45 `Running` targets + 10 doc-tests**. Composition: owner-only 1954
  (= 1944 across 44 + 10) + 8 `phase9_audit` + 12 `phase10_audit`. `tests/` holds
  44 integration files + `src/lib.rs` unit target = 45 targets. Test mix: unit 14,
  differential 69, rules 1 724 (1 697 + 27 owner tests), audits 157
  (`validation_oracle` 21 + phase-1..9 137 + phase-10 12 − see README table), doc
  10 → 1974. (README's table matches these numbers: 1974 / 1 964 / 45 targets.)
* **Owner tests added (+27 vs v0.7.1):** parser +4 (5 new directive/registry
  functions replace the old `unsupported_constructs_are_explicit`);
  semantics +4 (directive exposure, name validation, extension-builtin gating,
  scalar types ungated); interface +2 (`enabled_extension_builtins_are_accepted`,
  `enabled_clip_distances_requires_fixed_f32_array`); lower +3; emit +4; pipeline
  +4; IR +2; validator +4 (directive/ModuleInfo, linear_indexing capability, and
  F1's `subgroup_capability_gates_subgroup_builtins` +
  `subgroup_capability_applies_to_lowered_wgsl`).
* **`tools/rattle-wasm`**: **12 passed, 0 failed** (`presets.rs` 12 tests;
  `directives_are_serialized_and_round_trip_in_order` etc.). Root `cargo test` does
  not include this crate.
* **Headless Chrome** (`browser_check.py`): **250 checks passed, 0 failed**,
  20 screenshots; includes the directives preset stage views, `directive-gating`
  (BuiltinRequiresExtension, “enable primitive_index;”, line 4 column 7, one error
  stage), raw-report drawer, no-wasm failure state, mobile.
* **Auditor probes** (`tests/phase10_audit.rs`, 12):
  1. `directive_parser_forms_probe` — accepted directive forms, AST fields, spans,
     aliases, order, attributes vs directives;
  2. `directive_parser_errors_probe` — 16 parse-error kinds/spans + trailing comma,
     missing/extra tokens, misplaced forms, statement attribute;
  3. `directive_semantics_rules_probe` — valid sets/queries, aliases, diagnostics,
     every semantic error + spans, multi-error sorting, documented deviations;
  4. `builtin_gating_semantics_probe` — all 8 gated builtins ± enable/alias, wrong
     extension, struct members/unused structs, core builtins;
  5. `builtin_gating_interface_probe` — all gated builtins, stage/direction/type,
     `clip_distances` type matrix, struct IO, f16 ungated, F3 closure;
  6. `documented_omissions_probe` — `@blend_src` ungated, `@diagnostic` attribute
     drop, duplicate-enable strictness, cross-kind enable/requires;
  7. `directive_lowering_ir_probe` — IR directives/severity/canonical sets,
     `ModuleInfo`, lowered `BuiltIn` variants;
  8. `validator_directives_probe` — all validator directive errors, shapes,
     aliases/namespaced, precedence, `directive_index`;
  9. `validator_capability_gates_probe` — capability matrix incl. F1 regression;
  10. `directive_roundtrip_probe` — 18-shader fixed-point round trip, emitted text,
      list flattening, aliases, spacing;
  11. `directive_pipeline_and_emit_errors_probe` — stage attribution, four-stage
      directive carriage, invalid-IR `InvalidIr`;
  12. `version_discipline_080_probe` — VERSION/Cargo/locks/versioning/READMEs/
      index/demo current version.
* **Refreshed `tests/phase9_audit.rs`** (8 probes): version probe made
  version-agnostic (follows `VERSION`, requires Cargo/lock/tool lock, versioning
  history + current, READMEs/index/demo current, 35 modules); wasm ABI probe
  updated to 905 608 B / embedded 0.8.0 plus directive-report strings; WGSL-lab static (10 presets incl.
  `directives`, `directive-gating`); layouts; labs wiring; wasm crate/build-script
  contract updated to 12 tests / 250 checks / new README hashes; `wgsl_lab_docs`
  updated to 905 608 B / `8f58dd32…` / 12 Cargo tests / 250 / 0.8.0 / 10 preset
  ids; core snapshot probe no longer pins old proof hashes (the batch's proof
  changed; proof numbers are pinned by `phase10_audit` / docs). The phase-8 audit
  version probe was already version-agnostic and needed no change; `phase-10` adds
  the batch-specific version probe.
* **Phase-4 audit**: its three old `UnsupportedConstruct` assertions for
  `enable`/`requires`/`diagnostic` were replaced by directive-parse probes (now
  valid); reviewed as a legitimate expectation update (same as phase-8's switch
  replacement), not a weakening.
* **Repro of the auditor's matrices:** `cargo test --locked --test phase10_audit`;
  `cargo test --locked --test phase9_audit`; `cargo test --locked`.

---

## 11. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH="$HOME/.cargo/bin:$PATH"

# root suite (1974 = 1964 unit/integration, 45 targets + 10 doc-tests)
cargo test --locked
cargo test --locked --test phase10_audit
cargo test --locked --test phase9_audit

# wasm crate (12 tests) and the headless-Chrome acceptance (250 checks)
cargo test --manifest-path tools/rattle-wasm/Cargo.toml
python3 tools/rattle-wasm/tests/browser_check.py --screenshots /tmp/p10-shots

# native report over the new presets (same builder as the wasm export)
cargo run --manifest-path tools/rattle-wasm/Cargo.toml --bin rattle-report -- \
  /tmp/directives.wgsl --raw        # ok:true, 2 directives, enabled [primitive_index]
# /tmp/directive-gating.wgsl --raw   # ok:false, semantics, BuiltinRequiresExtension, line 4 col 7

# evidence: stage-1 checksums + smoke (qemu), proof sums + proved ELF (qemu)
(cd build/rattle-arm64 && shasum -a 256 -c SHA256SUMS)
scripts/rattle-arm64/run-linux.sh build/rattle-arm64/wgpu_rattle_smoke.elf
(cd proof && shasum -a 256 -c SHA256SUMS)
scripts/rattle-arm64/run-linux.sh proof/proof_wgpu.bin
```

---

## 12. Unverified / residual risk

* The auditor did not re-run the wasm↔native **byte-for-byte report differential**
  for all 10 presets on the v0.8.0 builder (phase 9 did this for the old builder).
  The wasm crate's 12 tests and the 250 browser checks exercise the new report
  fields in the shipped wasm; the auditor independently ran the native report on
  the two new presets; `report.rs` is the single builder for both paths.
* No fuzzing / random grammar generation for directives: the probe matrices are
  hand-derived (accepted forms, 16+ rejected forms, builtin gates, capability
  matrix). WGSL directives are a small grammar; the parser is shared with the rest
  of the language.
* `@diagnostic(...)` is a **range attribute**, not a module directive: the parser
  accepts it on a function as a generic attribute (no effect) but emits nothing
  for it, and statement attributes are a parse error. This is recorded as F2
  (INFO) — the batch's claim is the module-level `diagnostic(...)` directive, which
  works end-to-end; the range attribute and diagnostic filtering were already
  outside the slice.
* Documented deviations from WGSL remain and are not defects: scalar f16/f64/i64/
  u64 ungated; `@blend_src` not gated on `dual_source_blending`; duplicate `enable`
  rejected (WGSL permits redundant enables); any known extension accepted in
  either directive; `max_clip_distances` / inter-stage counting not checked;
  diagnostic filters have no effect; validator does not require `enable`; `enable`
  aliases are a lenient extension (WGSL spells with underscores).
* Stage-1 has no verdict and the `--tests` bodies are only compiled, not executed;
  the proof is a memory-safety verdict for the proof crate, not functional
  correctness. The proof runs under qemu (not native).
* `tools/rattle-wasm/tests/presets.rs` and `browser_check.py` are the owner's
  acceptance harnesses (now 12 and 250); the auditor ran them, but they are not
  independent oracles for the wasm report contents beyond what they assert.
* The audit ran on the final `607d13dd…` tree; if `src/`, smoke, wasm, docs or the
  proof change after this snapshot, the hashes/tables in §1/§8/§9 must be
  re-checked.

---

## 13. Findings

### F1 — FUNCTIONAL (found → fixed → re-audited): validator capability mask did not gate the `subgroups` builtins

* **Found (auditor, before the fix):** `Capabilities` had bits 0..=18 with
  `LINEAR_INDEXING = 1<<18` as the last one and **no `SUBGROUP`**; the validator's
  `builtin_capability` returned `Some` for `PrimitiveIndex`, `ClipDistances`,
  `CullDistance`, `SampleIndex`, `GlobalInvocationIndex`, `WorkgroupIndex` and
  `None` for `SubgroupSize | SubgroupInvocationId | SubgroupId | NumSubgroups`.
  Consequently `validate_module(&m, &ValidationOptions::wgsl_core())`
  (capabilities `NONE`) accepted
  `enable subgroups; @compute @workgroup_size(1) fn cs(@builtin(subgroup_size) s: u32) {}`
  while the same module with `primitive_index` / `clip_distances` /
  `linear_indexing` gave `MissingCapability`. The validator header says capability
  names follow naga 31's `Capabilities` where the concept exists (naga has
  `SUBGROUP`), and `wgsl_core()` is documented as “strict WGSL-core modules (no
  extension capabilities)”, so a subgroup-extension builtin being accepted there
  contradicts the capability contract. The semantic/interface layers correctly
  reject the module without `enable subgroups;`; only the caller-supplied validator
  mask was wrong. Reported to the lead immediately; the owner accepted F1 and fixed
  it in `src/naga_validate.rs`.
* **Fix (owner):** `pub const SUBGROUP: Capabilities = Capabilities(1 << 19);`
  `Capabilities::ALL` (`0xf_ffff`, bits 0..=19) / default contain it;
  `builtin_capability` maps the four subgroup builtins to `SUBGROUP`; the
  capability-name helper prints `SUBGROUP`; docs updated; tests
  `subgroup_capability_gates_subgroup_builtins` and
  `subgroup_capability_applies_to_lowered_wgsl` added in
  `tests/naga_validate_tests.rs`. `src/` hash `24d9c614…` → `607d13dd…`.
* **Re-audited (after the fix, `validator_capability_gates_probe`):**
  `wgsl_core()`/`NONE` → `MissingCapability` for all four subgroup builtins and
  the error message names `SUBGROUP`; explicit `Capabilities::SUBGROUP` → OK;
  `ALL`/default → OK; `ALL.contains(SUBGROUP)` and `default.contains(SUBGROUP)`;
  primitive_index/clip_distances/linear_indexing remain gated as before. F1 is
  closed. The 23:52 stage-1/proof were discarded; §9 is built from `607d13dd…`.
* **Who wrote what:** auditor found/reported, did not edit `src/`; owner fixed.
  **Status: FIXED, re-audited.**

### F2 — INFO: `@diagnostic(...)` range attribute is not modelled (function attribute is dropped on emission; statement attribute is a parse error)

WGSL has both the module-level `diagnostic(severity, rule);` **directive** (the
batch's subject; verified end-to-end) and the `@diagnostic(severity, rule)`
**attribute** that filters a source range (a function declaration or a statement).
The parser accepts `@diagnostic(off, derivative_uniformity)` on a function as an
ordinary generic attribute (`Module::directives` stays empty, no semantic effect);
`wgsl_lower` ignores it and `wgsl_emit` does not re-emit it, so
`roundtrip_wgsl` reports `wgsl_stable() == true` while the attribute is silently
lost (it emits only `@compute @workgroup_size(1, 1, 1) fn cs()`); `@diagnostic` on
a statement is a parse error. The parser docs say the attribute is “stored as an
ordinary generic attribute with no effect” and diagnostic directives have no
filtering effect (no uniformity analysis), so this is consistent with the
documented slice, but the emit-side loss is not stated in the emit header. Not a
defect against the batch's module-directive claim; recorded so the limitation is
visible. **No fix requested; INFO.**

### F3 — INFO: documented WGSL deviations / omissions in the new directive & gating surface

All verified against the headers; none contradicts the documented contract:

* **Duplicate `enable` rejected** (`DuplicateExtensionDirective`) though WGSL
  permits a redundant enable directive (semantics “Assumptions and deliberate
  omissions” says so); aliases compare canonical (`enable f16; enable shader-f16;`
  is a duplicate).
* **Any known extension in either directive** (`enable <language-extension>`,
  `requires <enable-extension>`) is accepted, although WGSL's enable-extension and
  language-extension name sets are disjoint (documented).
* **Extension scalar types are not gated**: `f16`, `f64`, `i64`, `u64` accepted
  without any `enable` in semantics and interface IO (documented).
* **`@blend_src` is not gated on `enable dual_source_blending`** (interface
  omissions; verified accepted both ways).
* **`max_clip_distances`** (and inter-stage counting for clip distances) not
  checked: `array<f32, 3>` is accepted when enabled (documented).
* **Diagnostic directives do not filter diagnostics**; repeated diagnostics with
  different severities are allowed (documented; no uniformity analysis).
* **Validator does not require `enable`**: clearing directives still validates
  under default capabilities (documented: separate layers).
* **Lenient name features**: hyphenated aliases (`primitive-index`, `shader-f16`),
  keyword/reserved names as context-dependent names, namespaced diagnostic rules
  (`a.b`), zero-or-one trailing comma, and duplicate diagnostic directives are
  accepted; AST/IR keep the source spelling and canonicalize only for set
  comparisons. (Documented in the parser header.)
* `clip_distances` type is checked only in `wgsl_interface` (not in
  `wgsl_semantics`); `compile_wgsl` catches a wrong type later at `Validate`
  (§6.4). Documented split.

**INFO.**

### F4 — INFO: `tests/phase9_audit.rs` refreshed for v0.8.0 (probe expectations moved, not weakened)

Phase 9's probes pinned v0.7.1 artifacts (wasm 883 796 B / `97de34da…`, 8 presets,
10 Cargo tests, 195 browser checks, old proof numbers). For v0.8.0 the auditor
updated: the wasm ABI probe (905 608 B / embedded `0.8.0`), WGSL-Lab static probe
(10 presets incl. `directives`, `directive-gating`), labs wiring / wasm-crate
probes (12 tests / 250 checks / new README hash/size), `wgsl_lab_docs` (905 608 /
`8f58dd32…` / 12 Cargo tests / 250 / 0.8.0 / 10 ids), the version probe made
version-agnostic (follows `VERSION`; `rattle-wasm` crate version now follows the
release — 0.8.0, was 0.1.0), and `core_snapshot_probe` no longer pins the old
proof numbers (they genuinely changed; pinned in `phase10_audit`/docs). The
phase-8 probe needed no change (already version-agnostic). `tests/phase8_audit.rs`
and `tests/phase7_audit.rs` hashes are unchanged. **INFO (auditor changes).**

### F5 — INFO: transient docs/wasm number mismatch during the refresh (fixed)

After the F1 src change the wasm was rebuilt twice: 23:54:46 → 905 436 B /
`93dd1b9d…` (built before the 23:54:53 `naga_validate.rs` edit), then 23:57:03 →
905 608 B / `8f58dd32…` (rebuilt after). The first doc refresh still cited
905 436 / `93dd1b9d…`; `docs/wgsl-lab.md` and `tools/rattle-wasm/README.md` were
corrected by ~00:02 and the auditor re-checked the shipped wasm (905 608 /
`8f58dd32…`) against both docs and the README/zh/index/demo numbers. No mismatch
remains in the final snapshot. **INFO (process note).**

### F6 — INFO: test-count bookkeeping for the batch

Root suite: 1935 (v0.7.1) → **1974** = +27 owner tests + 12 `phase10_audit` (the
9→8 `phase9_audit` count is unchanged; `phase4_audit` stays 10). 1964
unit/integration across 45 targets + 10 doc-tests; audit oracles 157; rules 1 724.
`tools/rattle-wasm` 10 → 12 Cargo tests; browser 195 → 250 checks; lab presets
8 → 10. Docs (README/zh/index/demo) were refreshed to these numbers; the auditor
cross-checked the README table (1974 / 1 964 / 45 targets) against the suite and
this report. **INFO.**

### F7 — EVIDENCE (fresh, not carried forward): stage-1 + full `--proved` re-run for v0.8.0

Unlike v0.7.1 (front-end-only patch, proof carried forward), v0.8.0 changes
`src/`, so the evidence is fresh: stage-1 154 s (smoke extended with the directive
round-trip + gating-negative, exit 0), proof crate 36 files / main 24 737 B /
`bed7330d…`, full `--proved` 1279 s with the final `607d13dd…` tree,
proof ELF 2,414,080 B / `6647c9ff…` / BuildID `f22586f9ee1ae8db`,
sums 217 entries, 217/217 OK, qemu exit 0. See §9 for sizes/hashes and §12 for what the
evidence does and does not establish. **Verified by the auditor.**

### F8 — INFO: audit scope

Independent 12-probe root suite + refreshed phase-9 probes; parser/semantics/
interface/IR/validator/emit/pipeline matrices; wasm crate tests + 250 browser
checks + native report on the two new presets; docs/version audit; fresh evidence
checks. Not covered: wasm↔native byte differential per preset, fuzzing, full WGSL
directive semantics beyond the documented slice (diagnostic filtering, scalar type
gating, `@diagnostic` attributes, subgroups operations). These bound the claim;
see §12.
