# Phase-5 batch independent review — WGSL semantics (name resolution / type checker / layout), entry-point interface, constant evaluator; 0.x versioning and READMEs

Auditor: independent reviewer (`auditor`), 2026-12-20 03:22–04:02 CST.
Task: shared `task-56`. Write scope: this file and `tests/phase5_audit.rs` only (no `src/`
edits; no owner tests/docs modified by the auditor).

Upstream references for this batch are the **WGSL specification** (W3C CRD WGSL; sections
"Type Expressions / Structure Layout", "Declarations and Scope", "Expressions",
"Statements and Control Flow", "Entry Point Declaration", "Inter-stage Input and Output
Interface", "Resource Interface", "Built-in Input and Output Values", "Arithmetic
Expressions", "Bit Expressions", "Bitwise Expressions", "Numeric Built-in Functions")
plus the pinned wgpu-core `validation.rs` limit semantics (inter-stage location /
invocation / workgroup-size limits; commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`)
used by `wgsl_interface`. These three modules are **hand-written WGSL checkers, not
ports of naga's validator**: `/tmp/wgpu-src` contains only the naga lexer/numbers/parser
excerpts (used in phase 4), not naga's `valid/` code, so this review is a
spec-based audit (independent probes + code reading), not a naga differential. No
`naga` crate is available in the workspace/network for an oracle.

Reviewed snapshot (phase-5 batch; parser/lexer unchanged from phase 4):

| file | bytes | lines | SHA-256 (first 16) |
|---|---|---|---|
| `src/wgsl_semantics.rs` (new) | 431089 | 11407 | `e1e093bc5e3aca03` |
| `src/wgsl_interface.rs` (new) | 146831 | 3817 | `d9d21546ceebb575` |
| `src/wgsl_const_eval.rs` (new) | 229121 | 6310 | `7a882efd68733edd` |
| `tests/wgsl_semantics_tests.rs` (new) | 117013 | 2927 | `3277a0671f14ea7d` |
| `tests/wgsl_interface_tests.rs` (new) | 121304 | 3574 | `9980678d6159bf6f` |
| `tests/wgsl_const_eval_tests.rs` (new) | 138189 | 3462 | `6c4412b18604f08a` |
| `tests/phase5_audit.rs` (new, auditor) | 67430 | 1571 | `42461250c9585b32` |
| `Cargo.toml` (version 0.5.0) | 389 | 15 | `12eabdc0052ec285` |
| `src/` tree hash | — | 32 `.rs` = 30 modules + `lib.rs` + `tests.rs` | `60efeaef5d84ef7f…` |
| `tools/rattle-smoke/src` tree | — | — | `452275f560c594a7…` |
| `README.md` (v0.5.0 refresh) | 83032 | 487 | `fcd4d251837218f1` |
| `README.zh-CN.md` (v0.5.0 refresh) | 74794 | 481 | `d6988278f9dc5c18` |
| `docs/index.html` (v0.5.0 refresh) | 81437 | 1046 | `cd8daeb6f6488d86` |
| `docs/screenshot.png` (v0.5.0 refresh) | 959743 | — | `ce29d13ed8057871` |
| `docs/local-rattle-arm64.md` (v0.5.0 refresh) | 100496 | 1385 | `def103cccaa705fc` |

The first audit snapshot was taken before the F1/F10 fixes (src `ea090ddb…`, 1656
tests, 13 probes); the table above is the final post-fix state (src `60efeaef…`,
30 modules / 32 `.rs`, 1678 tests, 18 probes; proof from `60efeaef…` on 31 files).
The earlier pre-fix proof was superseded and not used. Doc rows are the final
v0.5.0 refresh (03:54–03:57).

---

## 1. Executive summary

* The phase-5 batch adds three WGSL semantic layers on top of the phase-4 parser:
  **`wgsl_semantics.rs`** (11 407 lines / 71 tests: name resolution, type system, layout,
  type checking of expressions/statements, entry-point structure),
  **`wgsl_interface.rs`** (3 817 lines / 57 tests: stage IO, built-ins, interpolation,
  `@invariant`/`@blend_src`, workgroup size, resource bindings, inter-stage matching) and
  **`wgsl_const_eval.rs`** (6 310 lines / 109 tests: a standalone constant evaluator for
  `const`/`override` expressions, array lengths and workgroup sizes).
* **`cargo test --locked` (final, after the F1/F10 fixes): 1678 passed, 0 failed, 4
  ignored, 0 warnings** = **1671 unit/integration across 35 Running targets + 7
  doc-tests** (previous 1420 = 1416 + 4). New owner suites: `wgsl_semantics_tests` 71
  (+2 after the must-use fix), `wgsl_interface_tests` 57, `wgsl_const_eval_tests` 109
  (+2 after the F1 fix); `phase5_audit` 18 (auditor); +3 doc-tests.
* **No panic / memory-safety issue, and no accept/reject or ordering defect was found in
  `wgsl_semantics.rs` or `wgsl_interface.rs`** by the independent probes: type/layout,
  name scopes, shadowing, pointers/references, address spaces/access modes, layout
  `@align`/`@size`, runtime/override-sized arrays, constructors, operators, built-ins,
  control flow, return-path analysis, entry-point rules, built-in stage/type table,
  location/count/workgroup limits, interpolation, invariant, bindings, inter-stage
  matching — all behaved as the WGSL spec/documented subset says.
* **DEFECT F1 (found 03:29, fixed by the owner 03:36–03:38, re-audited & RESOLVED):** at
  the first audit snapshot `wgsl_const_eval.rs`'s operator type rules diverged from
  current WGSL and from `wgsl_semantics` — it rejected valid WGSL constant expressions
  (mixed scalar/vector `+ - * /`, floating-point `%`), accepted invalid WGSL (`i32`
  shift amount, `bool ^`), and mis-typed integer `dot` as an abstract float. The owner
  fixed all five; the re-audit (18 probes, incl. value/boundary checks) passes and the
  semantic checker agrees. Details/citations in §6/F1.
* **DEFECT F10 (found ~03:34, fixed by the owner ~03:36, re-audited & RESOLVED):**
  `wgsl_semantics` did not enforce WGSL `@must_use` for built-ins (`sin(1.0);` was
  accepted). Now builtin & constructor call statements are rejected (`MustUseResult`),
  while `_ = sin(1.0);`, `let x = sin(1.0);` etc. are accepted and void/side-effecting
  builtins (barriers, `textureStore`, atomics) remain non-must-use. No open functional
  defect remains after the fixes.
* Documented limitations remain and are recorded in F3–F6 (e.g. `primitive_index` is
  treated as a core fragment input although WGSL gates it behind `enable
  primitive_index`; uniform-address-space 16-byte array-stride rules are not enforced;
  multi-letter swizzle assignment is unsupported; override values are approximated by
  their defaults; no uniformity/behaviour analysis; no naga-differential).
* **Versioning / docs**: the 0.x renumbering is clean in the working tree (Cargo
  0.5.0 on top of v0.4.0 commit `79cffc2`; READMEs at audit start were the v0.4 texts;
  no stray `v1.x` strings in current docs); the previously missing `v0.4.0` tag was
  added by the lead at ~03:38 (tags now v0.1.0–v0.4.0). Docs were refreshed to v0.5.0
  (03:54–03:57) and re-audited: README.md 83,032 B / 487 lines / `fcd4d251…` (8 CJK
  chars = 简体中文 labels only), README.zh-CN.md 74,794 / 481 / `d6988278…` (9,853 CJK),
  150 / 150 links, 0 broken, stats match the final proof (30 modules, 1,678 = 1,671 +
  7 across 35 targets, 792 s, 1,332,712 B, `1562b593…`, 118/118 sums), F1/F10/F2
  reflected; old numbers only as labelled history (§7/F8).
* **Rattle evidence (phase 5):** stage 1 full build **100 s** (93 s wgpu + 3 s smoke);
  smoke ELF **2 869 808 B**, SHA-256 `22360033…`, BuildID `c9592d72d27bd48f`, qemu
  exit 0; full `--proved` **exit 0 in 792 s**, proved ELF **1 332 712 B**, SHA-256
  `1562b593…`, BuildID `50236b590d90c284`, qemu exit 0; proof crate 31 files/tree
  `40607f83…`/main 22 977 B regenerated byte-identically; theorem 206 433 775 B names
  the new modules; proof `SHA256SUMS` 118/118 OK. **Partial reachability caveat F2**
  (most semantics/interface/const-eval paths theorem-only, not executed by qemu).

---

## 2. Scope and method

* Read the three module headers (what is checked / deliberate omissions / Rattle
  notes), the public type and error models, and the core algorithms: semantic type
  resolution/layout, scopes, expression and statement typing, pointers, entry points;
  interface built-in table, interpolation/blend/invariant checks, limits, bindings,
  inter-stage; const-eval value model, conversions/operators/shifts, constructors,
  built-ins, module constants/overrides.
* Wrote 18 independent probes in `tests/phase5_audit.rs` from the WGSL spec: const-eval
  operators/conversions/vectors/builtins/module constants; interface built-ins /
  locations / workgroup / interpolation / invariant / bindings / inter-stage; semantics
  types/layout/scoping / declarations / expressions+pointers / statements+entry points /
  extra scoping+const-context; cross-module consistency and mixed scalar/vector
  arithmetic. Probe expectations were derived from WGSL, not copied from owner tests.
* Checked the owner test lists (69 / 57 / 107); ran the full suite; checked
  `cargo test --locked` warnings and counts; checked module headers against the code for
  the documented omissions.
* Rattle: verified stage-1 sums/ELF/BuildID/qemu exit and symbols, and the fresh
  `--proved` artifacts (crate regeneration, ELF hash/BuildID, qemu exit, SHA256SUMS,
  theorem names/symbols, reachability) — §10.
* `src/` was not edited; `tests/phase5_audit.rs` and this report are the auditor's only
  files.

---

## 3. `src/wgsl_const_eval.rs` — constant evaluator (6 310 lines / 109 tests, final)

A **standalone** evaluator over the parser AST and a caller-built `ConstEnv`; it is not
called by `wgsl_semantics` (whose own mini evaluator is independent) and is not a port
of naga's constant evaluator. Entry points: `evaluate_expr`, `evaluate_module_constants`
(+`_with_overrides`), `eval_array_length(_expr)`, `eval_workgroup_size`,
`eval_function_workgroup_size`, `eval_workgroup_size_exprs`, plus the
`ConstValue`/`ConstType`/`ConstScalar`/`ScalarValue`/`ConstEnv`/`ConstEvalError` model
and 17 `ConstEvalErrorKind` categories with spans and `position()`.

| area | implemented (verified in probes) |
|---|---|
| literal typing | unsuffixed integer → `AbstractInt`, unsuffixed float → `AbstractFloat`; `i/u/li/lu/h/f/lf` suffixes → concrete; the evaluator keeps 10 scalar tags incl. `F16`/`F64`/`I64`/`U64` |
| operators | `+ - * / %`, shifts, comparisons, `& ^ |`, `&& ||` (short-circuit); precedence as in the parser; integer arithmetic checked (`Overflow`), division/remainder by zero → `DivisionByZero`; signed division truncates; `u32(-1i)` wraps by explicit conversion; abstract→concrete unification; concrete types don't mix; `-1u`, `~bool` rejected; **mixed scalar/vector `+ - * / %`** (either side, component-wise), **float `%`** = `e1 - e2·trunc(e1/e2)`, shift RHS only `u32`/abstract (vector RHS same shape), `^` integer-only (`&`/`|` also bool), integer `dot` → integer (all after the F1 fix; see §6) |
| vectors | `vecN<T>(...)` (splat/flatten/zero), inferred `vecN(...)`, component-wise arithmetic/comparison, equality → bool vector, constant indexing (bounds checked), swizzles (reads incl. repeats; mixed alphabets rejected) |
| constructors / conversions | scalar explicit conversions (wrap/truncate/range-checked), float→int truncation & range checks, `bitcast<T>` scalar/vector same shape/width (abstract & bool rejected) |
| built-ins | `select` (scalar/vector cond; returns `t` when true), `min`, `max`, `clamp`, `abs`, `sign` (float & signed int), `floor`, `ceil`, `round` (ties-to-even), `trunc`, `fract`, `saturate`, `degrees`, `radians`, `sqrt`, `inverseSqrt`, `mix`, `step`, `smoothstep`, `dot`, `length`, `distance`, `normalize`, `cross`, `all`, `any`, `countOneBits`, `reverseBits`; non-finite arithmetic/NaN → errors; unknown/unsupported builtins → `Unsupported`/`NonConstExpression` |
| modules | lazy `const` evaluation (forward refs, dependency `DependencyCycle`), untyped consts stay abstract, typed consts coerce implicitly, duplicate const/override/alias names, `override` default values, `evaluate_module_constants_with_overrides` (supplied values win, untyped overrides materialise to i32/f32), unresolved overrides, `const_assert` evaluation (`ConstAssertFailed`, non-bool → type error), scalar/vector aliases |
| sizes | `eval_array_length`: 1..=u32::MAX, zero/negative/runtime-sized rejected; `eval_workgroup_size`: 1–3 args, missing y/z = 1, positive ≤ u32::MAX, saturation-safe `total()` |

Auditor probes that pass: literal types; precedence/associativity; checked integer
overflow & min-value cases (`i32::MAX+1`, `-(-2147483647i-1i)`, `(-2147483647i-1i)/-1i`),
u32 underflow, division/remainder by zero, signed division/remainder signs; abstract
adoption; concrete mismatch; `~0u`, masks, bool `&`/`|`; float arithmetic/rounding
(`round` ties-to-even, `fract(-0.25)=0.75`, `saturate`, `degrees`/`radians`, `sqrt`,
`inverseSqrt`, `mix`/`step`/`smoothstep` values, `normalize(vec2(3,4))`,
`cross`, `all`/`any`, `countOneBits`/`reverseBits`); vector constructors (splat /
flatten / inferred / zero / errors), swizzles, indexing, bitcast; module forward refs /
cycle / duplicates / unknown / non-const; overrides (defaults, supplied, untyped
materialisation, unresolved); `const_assert`; array lengths; workgroup sizes; env lookup.

**Documented limitations (not defects by themselves):** scalar/vector values only (no
matrices/arrays/structs/pointers/textures); abstract-int is an `i64` and abstract-float
an `f64` (documented); checked overflow/div-by-zero instead of WGSL's unbounded/wrapping
const rules; single f64 intermediate per node; shifts simplified; only the built-in
subset above (`sin`/`cos`/`exp`/`pow`/`extractBits`… → `Unsupported`). The five
operator-typing gaps found by this audit (F1: mixed scalar/vector arithmetic, float `%`,
shift RHS type, bool `^`, integer `dot`) were fixed by the owner and re-audited; see §6.

---

## 4. `src/wgsl_interface.rs` — entry-point interface, workgroup size, bindings (3 817 lines / 57 tests)

`validate_shader_interface(&Module, &InterfaceValidationContext)` returns a
`ShaderInterface` (entry points in module order, bindings in module order) or the first
`InterfaceError { kind, message, span }`; `validate_inter_stage(vertex, fragment)`
checks a validated vertex/fragment pair; `InterfaceValidationContext` carries `Limits`
and a `check_limits` switch (`without_limit_checks`); `Builtin` models the 20 built-ins
of the WGSL table with stage/direction/type/extension metadata.

| area | checked (auditor probes) |
|---|---|
| entry points | stage attribute count/arity (`MultipleStageAttributes`, `InvalidAttribute`), unique entry point names, `@workgroup_size` only on compute (required), compute no return & no user-defined inputs, vertex return required + `@builtin(position)` required, fragment optional return; IO attributes only on entry-point params/results |
| stage IO | leaf `@location`/`@builtin` exactly one; struct IO members; nested IO struct rejected; `@location` non-negative integer constant expression (small evaluator), `@location`/`@builtin` unique per direction, same number allowed on input and output; user-defined IO types only numeric scalar/vector (bool/matrix/array/atomic/pointer/struct rejected); aliases expanded with depth guard |
| built-ins | full stage/direction availability table (`vertex_index`/`instance_index` vertex in; `position` vertex out & fragment in; `front_facing`, `frag_depth`, `sample_index`, `sample_mask`, compute built-ins); exact expected types (`position` vec4<f32>, `front_facing` bool, `frag_depth` f32, ids u32 / vec3<u32>); duplicate built-in per direction; extension-gated built-ins (`clip_distances`, `linear_indexing`, `subgroups`) recognised and rejected (`BuiltinRequiresExtension`) |
| interpolation | `@interpolate(type[, sampling])` requires `@location`; allowed type/sampling combinations, `flat` only with first/either; expected defaults (float → perspective+center; integer requires `@interpolate(flat)`, else `InterpolationMissing`, or `InvalidInterpolation`); only significant on vertex outputs / fragment inputs |
| `@invariant`, `@blend_src` | `@invariant` only on `@builtin(position)`, no args; `@blend_src(0|1)` only on fragment-output structure members with `@location`, dual-source pair at the same `@location(0)`, same type; invalid placement → `InvariantNotAllowed`/`BlendSrcNotAllowed`/`DualSourceBlendingMismatch` |
| workgroup size | 1–3 arguments, y/z default 1; positive integer constant expression of one concrete type (`i32`/`u32`; abstract adopts; mixing rejected); per-dimension limits and total-invocation limit (saturating product), defaults 256/256/64/256; my probes: `(8,4,2)` → `[8,4,2]`, `(8)` → `[8,1,1]`, `0`/`-1` → `WorkgroupSizeNotPositive`, `257` → `WorkgroupSizeTooLarge`, `(8,8,5)` and `(16,16,1)`… boundaries: `16*16*1=256` OK, `8*8*4=256` OK, `(1,1,65)` → `WorkgroupSizeTooLarge` (z), `(8,8,5)` → `WorkgroupInvocationsTooLarge` |
| resource bindings | resource variables = uniform/storage address space, texture/sampler types, binding arrays; require both `@group` and `@binding`; non-negative integer constant expressions; `(group,binding)` unique; group < max_bind_groups, binding < max_bindings_per_bind_group; `@group`/`@binding` on non-resources rejected; handles (implicit handle space) are resources; limits can be disabled |
| inter-stage | user-defined fragment inputs must find a vertex output at the same `@location`; identical scalar/vector type; identical interpolation kind+sampling; extra vertex outputs allowed; wrong stages rejected |
| location limits | vertex inputs < max_vertex_attributes (16 default); vertex outputs & fragment inputs < max_inter_stage_shader_variables (16) and the *count* of user-defined values per direction ≤ the same limit (count checked before location bounds); fragment outputs < max_color_attachments (8) |
| order | structs (module order) → entry points (module order) → bindings (module order); inter-stage is a separate call |

Auditor probes that pass: the valid vertex/fragment pair (extraction, entry-point
lookup, `validate_vertex_fragment`/`validate_inter_stage`), builtin stage/type errors,
`front_facing`/`frag_depth`/`sample_mask` accepted, vertex missing position/return,
compute rules, `@workgroup_size` placement on helper/vertex, workgroup limits and
boundaries, location bounds/duplicates/count-before-bounds (17-output struct →
`TooManyInterStageVariables`), custom limits + `check_limits`, integer-interpolation
missing + float defaults + invalid sampling → `InvalidAttribute`, `@invariant` on a
location rejected and on position accepted, binding extraction/duplicates/missing
group or binding/limits/binding-on-non-resource/handles, run-time limit toggle,
inter-stage missing output / type mismatch / interpolation mismatch / success.

**Documented omissions / deviations (F5):** function bodies not inspected; no full WGSL
validator (no type checking, uniformity, const-eval beyond the small integer subset,
duplicate declarations beyond entry-point names and IO/binding rules, `@must_use`,
`@diagnostic`, `@subgroup_size`, `@align`/`@size`/`@id` validation); alias resolution
first-wins/no duplicate diagnosis; `primitive_index` treated as a core fragment input
(see F3); extension scalar types accepted; `clip_distances`/`linear_indexing`/
`subgroups` built-ins rejected; vertex-input locations checked only against
`max_vertex_attributes` (the pipeline's vertex-buffer path is in `vertex.rs`);
inter-stage limit deductions and `invariant` inter-stage checks omitted; per-entry-point
resource usage / binding-type compatibility / workgroup-storage size / mesh-task limits
omitted; attribute placement outside IO declarations not validated; error order is the
port's order, and wgpu-core's combined workgroup error is split into per-dimension and
total-invocation errors.

---

## 5. `src/wgsl_semantics.rs` — name resolution, type system, type checker, layout (11 407 lines / 71 tests, final)

`check_module(&Module)` / `SemanticProgram::check` runs a multi-diagnostic checker
(up to `MAX_ERRORS = 200`; errors sorted by span start, stable for equal starts) and
returns `SemanticProgram { structs, aliases, globals, constants, overrides, functions,
entry_points }` with queries (`layout_of`, `is_constructible`, `is_host_shareable`,
`is_creation_fixed`, `is_fixed_footprint`, `type_name`, `find_*`). The `Type` model has
concrete scalars, `AbstractInt`/`AbstractFloat`, vector, matrix, fixed/override/runtime
arrays, struct indexes, atomic, pointer (address space/target/access), textures
(sampled/depth/multisampled/depth-multisampled/storage/external + texel/format/access),
samplers, binding arrays, `Void` and an `Error` recovery sentinel.

| area | checked (auditor probes) |
|---|---|
| type resolution | aliases (with cycle detection), struct types, vector/matrix element types, `array<T[, N]>` (length constant integer, > 0), `atomic<T>`, `ptr<AS,T[,AM]>`, texture/sampler/binding-array templates, unknown types (`UnknownType`), wrong template args; `Type::Error` suppresses cascades |
| layout | `AlignOf`/`SizeOf`/`StrideOf` for scalars, vectors (`vec3<f32>` align 16/size 12), matrices (`mat3x2<f32>` 8/24, `mat2x3<f32>` 16/32), arrays (stride `roundUp(align,size)`), structs; member `@align(n)`/`@size(n)`; structural rules: non-empty structs, unique members, host-shareable members where required, runtime-sized array only as the last member, no arrays of runtime-sized arrays, no by-value cycles, array elements constructible etc. Probes: `struct S{a:f32,b:vec2<f32>}` align 8 size 16 (b offset 8); `@align(16)` → align 16 size 32 / offset 16; `@size(8)` → size 12 / b offset 4 size 8; `@align(3)`/`@size(2)` → `InvalidAttribute`; runtime array last vs not; `array<array<f32>,4>` → `InvalidType`; runtime arrays not constructible (`NotConstructible`); struct cycles → `CyclicType` |
| names & scopes | module single namespace across struct/alias/const/override/var/fn (duplicates); predeclared names shadowable; local scopes: same-scope/params duplicates, nested block shadowing; use-before-declaration (`UnknownIdentifier`); forward module references allowed; `for` header variable not visible after the loop; a later same-scope declaration after a nested shadow is still a duplicate |
| declaration rules | module consts/overrides type-checked & lazily resolved (forward refs, cycles); module-scope vars: `private` concrete constructible + optional const/override init; `workgroup` concrete plain fixed-footprint (outermost array may be override-sized), no init, atomics allowed; `storage` read/read_write concrete host-shareable, no init, runtime arrays, atomics only read_write; `uniform` constructible host-shareable, no init; handles implicit handle space (explicit `private` rejected as `InvalidAddressSpace`); module `var` without address space must be a handle (`InvalidAddressSpace`); function `var`/`let` concrete constructible; `let` concretises abstract literals while local `const` keeps them abstract; `const_assert` bool / `ConstAssertFailed`; literal representability (`LiteralOutOfRange`) |
| expressions | literals & abstract conversion/inference; unary `- ! ~ * &` with reference tracking (address space/access); all binary operators incl. WGSL mixed scalar/vector arithmetic, matrix-vector/matrix-matrix/matrix-scalar multiply, vector comparisons, bool `&`/`|` but not `^`, shifts with u32/abstract RHS only, float `%`; constructors (scalar conversions, vector splat/flatten/inferred/zero, matrix from columns, arrays, structs, zero values, aliases); user calls (argument count/types, return type, entry points not callable, recursion graph, `@must_use`); builtins (numeric/logical/texture/atomic/barriers/workgroupUniformLoad/bitcast/select/…); member access & swizzles; indexing (vector/matrix/array, integer index, constant OOB); pointers (deref/address-of, pointer parameters, writes through `let`/uniform/read-only storage/handles rejected) |
| statements & control flow | `let`/`var`/`const`/`return`/`if`/`for`/`while`/`loop`/`continuing`/`break if`/`break`/`continue`/`discard`/`const_assert`/assignments/compound assignment/`++`/`--`/phony `_`/expression statements; bool conditions; `break`/`continue` outside loops; `break`/`continue`/`return` in `continuing` (`InvalidBreak`/`InvalidContinue`/`ReturnInContinuing`); conservative return-path analysis (`if/else` both return; `loop` without break + body returns; `while`/`for` never always-return); `discard` only in functions reachable from a fragment entry point; `@must_use` result must be used |
| entry points | `@vertex`/`@fragment`/`@compute` (multiple stage attrs); `@workgroup_size` required on compute; compute result must be void and params builtins-only; vertex result must provide `@builtin(position)`; fragment result `vec4<f32>`/attributed/struct; entry-point call/recursion rules; `workgroup_size` evaluated and returned |

Auditor probes that pass: the full set in `tests/phase5_audit.rs` (aliases/layout, struct
layout + `@align`/`@size`, runtime/override arrays, address spaces/access/atomics,
module/local scope rules, let/const abstraction, literal range, pointer/reference
rules, constructors, mixed arithmetic, bool bitwise vs `^`, shift typing, swizzles,
indexing, statements/return paths, break/continue/continuing, discard reachability,
recursion/entry call/must_use, entry-point checks, workgroup size, plus extra
shadowing/const-context probes).

**Documented omissions / deviations (F4):** override declarations approximated by their
default initializer (override-expression-ness not tracked; override without default
evaluates as unknown for array lengths/workgroup sizes); abstract numeric semantics
follow WGSL conversions but not every overflow/precision rule; the module-local mini
const evaluator supports only a subset (literals, const/override, unary/binary,
scalar/vector constructors, `min/max/clamp/abs/select`) so valid WGSL const-functions
outside it may be rejected for array lengths/workgroup sizes; uniform address-space
16-byte array-stride rules are not enforced; return-path analysis is conservative
(`while`/`for` never count as always-returning); multi-letter swizzle assignment /
`pointer_composite_access` unsupported; entry-point interface rules are structural only
(the real table is in `wgsl_interface`); attribute validation limited to semantically
relevant attributes (`@workgroup_size`, `@must_use`, stage attrs, member `@align`/
`@size`, the `@builtin(position)`/`@location` tests); some WGSL builtins
(`frexp`, `modf`, `atomicCompareExchangeWeak`, `atomicStoreMin/Max`, subgroup/quad,
`bufferView`/`bufferArrayView`) → `UnknownBuiltin`; texture builtin overload checking
approximate; no uniformity/behaviour analysis, pipeline-creation rules, `switch`/
directives (parser), PHI/alias analysis, or full naga validation.

---

## 6. Cross-module consistency — F1: `wgsl_const_eval` operator rules were out of date with WGSL and disagreed with `wgsl_semantics` (found, reported, fixed, re-audited — RESOLVED)

Both `wgsl_semantics` (which type-checks the whole module) and `wgsl_const_eval` (a
standalone evaluator for the same expression language) implement WGSL operator typing.
Independent probes of the same expressions show five contradictions. In every pair
below the WGSL-correct behaviour is the one `wgsl_semantics` implements; the
`wgsl_const_eval` result is wrong.

| WGSL rule | expression | `wgsl_semantics` (`check_module`) | `wgsl_const_eval` (`evaluate_expr` / `evaluate_module_constants`) |
|---|---|---|---|
| **Mixed scalar/vector arithmetic** is allowed for `+ - * /` with a numeric scalar on either side (WGSL table "Binary arithmetic expressions with mixed scalar and vector operands": `ev op es`, `es op ev`, `ev op V(es)` → `V`) | `vec2<f32>(1.0, 2.0) * 2.0`, `2.0 * vec2<f32>(1.0, 2.0)`, `vec2 + 1.0`, `1.0 + vec2`, `vec2 - 1.0`, `2.0 - vec2`, `vec2 / 2.0`, `2.0 / vec2` | **accepts** (`let a = vec2<f32>(1.0) + 2.0;` passes) | **rejects all 8** with `TypeMismatch` "binary operator requires both operands to be scalars or vectors of the same size" |
| **Floating-point remainder** is defined: `e1 - e2 * trunc(e1 / e2)` (WGSL "Remainder": "If T is a floating point type, the result is equal to: e1 - e2 * trunc(e1 / e2)") | `1.0 % 1.0`, `1.5 % 1.0`, `vec2<f32>(1.0, 2.0) % 1.0` | **accepts** (`let r: f32 = 1.5 % 1.0;` passes) | **rejects** (`TypeMismatch` / "float remainder is not defined") |
| **Shift amount must be `u32` (or `abstract-int`)**; `e2: TS`, `TS` is `u32` when `T` is a scalar, `vecN<u32>` for vectors (WGSL "Bit Expressions") | `1u << 1i` | **rejects** (`InvalidOperand`) | **accepts** → `U32(2)` (`shift_amount` accepts `I32`/`I64`/`U64`) |
| **`^` is integer-only**; `&` and `|` accept `bool`/`vecN<bool>`, `^` does not (WGSL "Bit Expressions": the bool rows are for `&`/`|`; "Bitwise-exclusive-or" is integer) | `true ^ false` | **rejects** (`InvalidOperand`) | **accepts** → `Bool(true)` (`bitwise_scalar` bool branch includes `BitXor`) |
| **`dot` on integer vectors returns the integer type** (`dot(e1: vecN<T>, e2: vecN<T>) -> T`, T includes `AbstractInt`/`i32`/`u32`) | `dot(vec2(1, 2), vec2(3, 4))` | **accepts & types as integer** (`let d: i32 = dot(vec2(1, 2), vec2(3, 4));` passes) | returns **`AbstractFloat(11.0)`** (header says "float vectors"; silently converts) |

Example user-visible consequence:

```wgsl
const V = vec2<f32>(1.0, 2.0) * 2.0;   // valid WGSL mixed arithmetic
const R = 1.5 % 1.0;                    // valid WGSL float remainder
```

`check_module` accepts both modules, while `evaluate_module_constants` returns
`Err(TypeMismatch)` for the first (span = whole binary expression) and the second. Also
`evaluate_module_constants("const S = 1u << 1i;")` succeeds although the semantic checker
rejects the same module, and `const B = true ^ false;` succeeds in const_eval while
semantics rejects it. Section 6 of `tests/phase5_audit.rs`
(`wgsl_mixed_scalar_vector_arithmetic_probe`, the `const_eval_*` tests and
`cross_module_wgsl_rule_consistency_probe`) reproduces all five.

The module header itself stated some of these premises ("WGSL does not broadcast scalar
operands into vectors for ordinary arithmetic"; "`%` on floats ... type errors"; shift
amount "any integer type"; `^` "logical on bool scalar/vector"). They reflected an older
WGSL reading; the current spec (and the sibling semantic checker) allows mixed
scalar/vector arithmetic and float `%`, restricts shifts to `u32` amounts and `^` to
integers, and defines integer `dot` for integer vectors. The header/doc text was updated
together with the code.

**Status: RESOLVED.** Reported to the lead at 03:29; the const-eval owner fixed all five
in `src/wgsl_const_eval.rs` (03:36–03:37, 222 799 → 229 121 B, 6 173 → 6 310 lines;
`af9a5e29…` → `7a882efd…`; tests 107 → 109). The re-audit (03:39–03:41) confirms:

* mixed scalar/vector `+ - * / %` on either side is accepted and component-wise:
  `vec2<f32>(1,2)*2 → [2,4]`, `2.0*vec2 → [2,4]`, `vec2+1 → [2,3]`, `1+vec2 → [2,3]`,
  `vec2-1 → [0,1]`, `2-vec2 → [1,0]`, `vec2/2 → [0.5,1]`, `2/vec2 → [2,1]`,
  `vec2<f32>(5,-5)%2 → [1,-1]`, `5%vec2<f32>(2,3) → [1,2]`; abstract/int variants
  (`vec2(1,2)*2`, `vec2<i32>(5,4)%2`, `2*vec2<i32>(1,2)`) work; concrete-mismatch
  (`vec2<i32>*2.0`, `vec2<f32>*2i`, `2.0+vec2<i32>`) and vector-shape mismatch still
  error;
* float `%` = `e1 - e2*trunc(e1/e2)` for abstract/f32/f64 and vectors
  (`1.5%1.0=0.5`, `-1.5%1.0=-0.5`, `5.5%2.0=1.5`, `1.5f%1.0f=0.5`, `1.5lf%1.0lf=0.5`,
  `vec2<f32>(5,-5)%vec2(2,2)=[1,-1]`), `%0.0 → DivisionByZero`;
* shift RHS: `1u<<1i`, `1u<<2li`, `1u<<2lu` → `TypeMismatch`; `1u<<2u`, `1u<<2`,
  `1i<<2u`, `vec2<u32><<vec2<u32>` ok; `vec<<scalar`, `scalar<<vec`,
  `vec2<u32><<vec2<i32>` rejected;
* `true ^ false` → `TypeMismatch`; `vec2<bool> ^ vec2<bool>` rejected; bool `&`/`|`
  still accepted;
* `dot(vec2(1,2),vec2(3,4)) = AbstractInt(11)`, `dot(vec2(1u,2u),vec2(3u,4u)) = U32(11)`,
  `dot(vec2(1i,2i),vec2(3i,4i)) = I32(11)`, `dot(vec2(1u,2u),vec2(3,4)) = U32(11)`,
  float dot still `AbstractFloat`, checked accumulation overflow → `Overflow`,
  non-vector `dot` rejected.

`tests/phase5_audit.rs::const_eval_fix_verification_probe` contains these checks (18
probes total, all pass after the fix).

Agreements verified: `const N = 4; const M: u32 = N; const_assert N == 4;` accepted by
both; invalid `const X: u32 = 1i;` / out-of-range `const X: i32 = 2147483648;` rejected
by both; `@workgroup_size(N, 2)` evaluates to `[4, 2, 1]` in `wgsl_semantics`,
`wgsl_interface` and `wgsl_const_eval`; `array<f32, N>` length 4 agrees between
`wgsl_semantics` and `eval_array_length`.

---

## 7. Versioning (1.x → 0.x) and docs

* Commit `79cffc2` ("Renumber pre-1.0 releases to 0.x and add versioning policy")
  changes `Cargo.toml`/`Cargo.lock` to **0.4.0** and renumbers all releases in
  `README.md`, `README.zh-CN.md` (v1.3→v0.4, v1.2→v0.3, v1.1→v0.2, v1.0.0→v0.1.0) and
  the version strings in `docs/demo.md`, `docs/index.html`, `docs/phase2-review.md`,
  `docs/phase4-review.md`; README adds the versioning note "RattleGPU is pre-1.0.
  Releases use `0.x`; there is no 1.0 yet. Earlier milestone labels were renumbered to
  `v0.1.0`–`v0.4.0`."
* Audit of the working tree: **no `v1.x` / `1.3.0` / `1.2.0` / `1.1.0` release strings
  remain** in `README*`, `ARCHITECTURE.md`, `docs/` (including phase1–phase4 reviews,
  local-rattle, demo, verification-plan, roadmap, port guide, upstream docs) or
  `docs/index.html`. `v0.1.0`–`v0.4.0` appear consistently (README 55/58 `v0.x`
  mentions; phase4-review 18; phase2-review 6; etc.). No mixed vocabulary such as
  "v0.4 / old v1.3" was found.
* `Cargo.toml` / `Cargo.lock` were then bumped to **0.5.0** (03:25) for this batch;
  READMEs/INDEX at audit start still described v0.4 (docs refresh after the proof — see
  §5/F8).
* **Git tags:** at 03:28 the local tag refs are `v0.1.0` (04b9ce3), `v0.2.0` (376cb3a),
  `v0.3.0` (34808ae); **`v0.4.0` is not present** — `git describe` gives
  `v0.3.0-2-g79cffc2`. If the release/tag migration is meant to include v0.4.0, the tag
  on `79cffc2` still has to be created (F7).
* **Final docs refresh (v0.5.0, 03:54–03:57) audited:**
  `README.md` **83 032 B / 487 lines / `fcd4d251…`**: English default, exactly **8 CJK
  chars** (the 简体中文 link labels), **150 links, 0 broken**; `README.zh-CN.md`
  **74 794 B / 481 lines / `d6988278…`**: complete Chinese, 9 853 CJK chars, 150 links, 0
  broken; cross-links both ways. Both: **v0.5.0**, **30 modules** / 32 `src/*.rs`,
  `cargo test --locked` **1,678 passed = 1,671 unit/integration across 35 targets + 7
  doc-tests**, 4 ignored, 0 warnings; test-mix table sums to 1,678 (14 + 69 + 1,502 +
  86 + 7; rules row includes `wgsl_semantics_tests` 71, `wgsl_interface_tests` 57,
  `wgsl_const_eval_tests` 109; audit row includes `phase5_audit` 18); **792 s** proved
  ELF **1,332,712 B**, `1562b593…`, BuildID `50236b590d90c284`, 580 `proof_wgpu::`
  symbols (partial reachability F2), 118/118 proof sums, 31-file proof crate
  `40607f83…` / main 22 977 B; stage1 **100 s**, smoke ELF 2,869,808 B `22360033…` /
  `c9592d72d27bd48f`; 12 GiB VM / 11,000,000 kB threshold. The audit table now has
  **eight reports** with a `phase5-review.md` row; the module table has the WGSL
  semantics group (3); README describes F1 and F10 as found & fixed and F2 as the
  reachability caveat; boundaries updated to "WGSL — a lexer, parser and semantic
  subset, not a full front end" / v0.5.0 corners; old numbers only as labelled history.
  **No stale current-release claim or broken link found.**
* `docs/index.html` **81 437 B / 1 046 lines / `cd8daeb6…`**: 1678, 792, 1,332,712,
  `1562b593`, 30 modules, 580-symbol caveat, 18 audit probes; no old current stats; 72
  `href`/`src` refs, 3 local refs all exist. `docs/screenshot.png` **959 743 B /
  1440×2600 / `ce29d13e…`** recaptured and viewed: **v0.5.0**, **1678**, **792 s /
  1,332,712 B / `1562b593…`**.
* `docs/local-rattle-arm64.md` **100 496 B / 1 385 lines / `def103cc…`**: phase-5 record
  (792 s, 1,332,712 B, `1562b593…`, proof crate `40607f83…`, 31 files, 580 symbols,
  118-line `proof/SHA256SUMS` — 118 entries verified, 125 files = 118 listed + 7
  `SHA256SUMS` manifests), 12 GiB / **11,000,000 kB** guard matching `prove.sh`
  (`6ce3b364…`, 24,245 B); history clearly labelled. `docs/demo.md` 45 649 B /
  `ec1a8182…`; `ARCHITECTURE.md` 21 167 B / 309 / `85f8acd9…` (WGSL semantics module map,
  v0.5); `docs/verification-plan.md` 15 430 B / `b41d9a00…` (792 s, 1,332,712 B,
  `1562b593…`); `docs/porting-roadmap.md` 12 202 B / `4c3174a5…`;
  `docs/rattle-port-guide.md` 65 617 B / `35860924…`; `docs/upstream-semantics.md`
  109 708 B / `442a23b6…`; `docs/upstream-test-vectors.md` 22 750 B / `bb183963…`;
  `Cargo.toml` **0.5.0** (`12eabdc0…`).
* At final audit the batch is an **uncommitted working-tree change** (new modules,
  `lib.rs`, `Cargo.toml/lock`, docs, tests; `git status` shows them). The v0.5.0
  commit and tag are expected to be created at release; `v0.4.0` tag exists on
  `79cffc2`.

---

## 8. Tests, coverage, gaps

| target | before batch | now (owner) | auditor |
|---|---|---|---|
| `wgsl_semantics_tests` | — | 71 (+1 doc-test) | — |
| `wgsl_interface_tests` | — | 57 (+1 doc-test) | — |
| `wgsl_const_eval_tests` | — | 109 (+1 doc-test) | — |
| `phase5_audit` | — | — | 18 |
| earlier targets (1420 total incl. 4 doc-tests / 31 Running targets) | 1420 | 1420 | — |
| **total passed** | **1420** | **1678** | **1678** (incl. 18 audit probes; 35 Running targets + doc-tests) |

* `cargo test --locked` (final, after fixes): **1678 passed, 0 failed, 4 ignored, 0
  warnings** = 1671 unit/integration across 35 Running targets (31 previous + 3 new
  suites + `phase5_audit`) + 7 passing doc-tests. At the first snapshot (pre-fix) it was
  1656 = 1649 + 7 across 34 Running targets. New doc-tests: `wgsl_semantics` 1,
  `wgsl_interface` 1, `wgsl_const_eval` 1 (4 → 7); ignored stay 4.
* Owner suites (final): 71 + 57 + 109 = 237 new tests, 0 warnings. `tests/phase5_audit.rs`
  (auditor): 18 tests — const-eval operators/conversions, built-ins, modules/array
  length/workgroup size, interface built-ins/locations/workgroup, interpolation/
  bindings/inter-stage, const/override expressions, semantics types/layout/scoping,
  declaration rules, expressions/pointers, statements/entry points, extra
  scoping/const context, must-use phony workaround, cross-module consistency, mixed
  scalar/vector arithmetic, integer dot/float remainder, F1-fix verification and
  builtin/constructor must-use.
* My auditor file is not a second full type checker; the owner suites are the broad
  matrix (the names show layout, pointers, builtins, atomic, texture, control flow,
  entry points, interpolation, dual-source blending, limits). The probes are targeted
  WGSL-spec cases chosen independently.
* Rattle symbol/theorem coverage is a subset (§10, F2).

---

## 9. Findings

### F1 — RESOLVED (found 03:29, reported immediately, fixed 03:36–03:38, re-audited): `wgsl_const_eval` operator type rules were out of date with WGSL and `wgsl_semantics`

At the first snapshot: `wgsl_const_eval` rejected valid WGSL mixed scalar/vector
arithmetic and float `%`, accepted invalid `i32` shift amounts and bool `^`, and
mis-typed integer `dot` as an abstract float. See §6 for the five-case table, exact
outputs, WGSL citations and reproduction; the semantic checker implemented the current
WGSL side in every pair. Functional-fidelity defect in a public module (valid constant
expressions failed in `evaluate_expr`/`evaluate_module_constants`; invalid ones
succeeded), not a memory-safety or panic issue. **Fixed by the const-eval owner in
`src/wgsl_const_eval.rs` (222 799 → 229 121 B; 6 173 → 6 310 lines; tests 107 → 109,
incl. new WGSL-rule tests) and re-audited: all five behaviours now match WGSL and
`wgsl_semantics`, with value/boundary checks; §6 records the verification, and
`const_eval_fix_verification_probe` in `tests/phase5_audit.rs` pins them. Closed.**

### F2 — EVIDENCE CAVEAT: phase-5 proved-ELF reachability is partial (same shape as phase-4 F9)

The post-fix proved ELF has **580 `proof_wgpu::` symbols** (phase-4: 226): `wgsl_semantics`
177 (incl. 93 `impl-Checker::*` methods), `wgsl_interface` 46, `wgsl_const_eval` 124,
`wgsl_parser` 72, `wgsl_lexer` 43, old `command` 3, `pipeline_limits` 1, `pass_query`
0; `evaluate_module_constants_with_overrides`, `validate_shader_interface`,
`validate_bindings`, `builtin_is_must_use` are present. The smoke's new calls are only:
`check_module` + `evaluate_module_constants` on `fn main() -> f32 { return 1.0; }`, and
`validate_shader_interface` on one valid vertex+fragment pair (two inputs, a pipeline
return, no resources/interpolation/invariant/blend_src/limits). Everything else in the
new modules is compiled and named in the theorem but **not executed by qemu**: the
type-checker's error paths and most type/layout/pointer/control-flow rules, the whole
builtin availability/interpolation/`@invariant`/`@blend_src` error matrix,
resource-binding validation errors, inter-stage matching, and all const-eval paths
except literal folding — **`validate_inter_stage`, `eval_array_length`,
`eval_workgroup_size`, `eval_function_workgroup_size`, `eval_workgroup_size_exprs` have
no symbols in the ELF at all** (theorem greps: 227 / 239 / 248 / 109). The theorem
names/symbols cover the code, so this is the same **coverage caveat** as phase-4 F9
(not a code defect); the owner's 237 tests and the 18 auditor probes cover those paths
only in Cargo, outside the proof crate.

### F3 — INFO: `primitive_index` is treated as a core fragment input (WGSL gates it behind `enable primitive_index`)

WGSL's `primitive_index` built-in is part of the `primitive-index` feature and requires
`enable primitive_index;`. The parser rejects `enable` directives, so
`wgsl_interface` accepts `@builtin(primitive_index)` as a core fragment input
(`Builtin::required_extension` returns `None` for it). The limitation is documented in
the module header ("primitive_index is treated as a core fragment input"). This is a
deliberate over-accept in this slice; `clip_distances`, `linear_indexing` and
`subgroups` built-ins are correctly rejected with `BuiltinRequiresExtension`, and
extension scalar types (`f16`/`f64`/`i64`/`u64`) are likewise accepted ungated because
`enable` cannot be represented.

### F4 — INFO: documented `wgsl_semantics` subset/omissions

See §5: override values approximated by defaults; mini const-evaluator subset (valid
WGSL const-functions may be rejected for array lengths/workgroup sizes); uniform
address-space 16-byte array-stride rules not enforced; conservative return-path
analysis (`while`/`for` never always-returning; `loop` rules); multi-letter swizzle
assignment/`pointer_composite_access` unsupported; attribute validation limited to the
semantically relevant set; unknown builtins (`frexp`, `modf`, `atomicCompareExchangeWeak`,
`atomicStoreMin/Max`, subgroup/quad, bufferView/bufferArrayView); approximate texture
built-in overloads; no uniformity/behaviour analysis/PHI; no duplicate diagnosis beyond
the listed scopes; `MAX_ERRORS = 200` and span-sorted diagnostics. `switch`/directives
are rejected by the parser. None of these contradicts the documented contract; they
bound the claim.

### F5 — INFO: documented `wgsl_interface` omissions

See §4: function bodies not inspected; no full WGSL validator; const-eval subset for
`@location`/`@group`/`@binding`/`@workgroup_size` (integer expression subset only);
duplicate declarations beyond entry-point names & IO/binding rules not diagnosed;
aliases first-wins; extension-gated built-ins rejected; vertex-input limit is a
necessary condition only; no inter-stage `invariant` check or limit deductions;
per-entry-point resource usage, binding-type/pipeline-layout compatibility, workgroup
storage size and mesh/task limits out of scope; `@interpolate` on vertex inputs /
fragment outputs accepted and ignored; error order is the port's own, and the combined
wgpu-core workgroup error is split per dimension / total.

### F6 — INFO: documented `wgsl_const_eval` simplifications (outside F1)

See §3: scalar/vector value domain only; abstract i64/f64; checked overflow and
div-by-zero (stricter than WGSL's unbounded/wrapping const rules); single f64
intermediate per node; simplified shifts (out-of-width counts → 0 / -1); limited
built-in set (others `Unsupported`); explicit conversions wrap/truncate as documented;
`bitcast` lacks cross-shape support; strict first-error reporting. These are
documented "WGSL-ish" deviations; F1 covered the five operator-typing gaps that also
contradicted the sibling semantic checker and current WGSL (now fixed).

### F7 — RESOLVED (minor): `v0.4.0` tag was missing; added by the lead

§7: 0.x renumbering in commit `79cffc2` is consistent (no stray `v1.x`/`1.x` strings);
Cargo/lock at 0.5.0 for this batch; READMEs at audit start still v0.4. At 03:28 local
tags contained v0.1.0–v0.3.0 only (`git describe` = `v0.3.0-2-g79cffc2`); the reviewer
reported the missing `v0.4.0` tag and the lead added it (~03:38). Tags are now
`v0.1.0`, `v0.2.0`, `v0.3.0`, `v0.4.0` (the last on `79cffc2`). The release/tag list now
matches the README's "Earlier milestone labels were renumbered to v0.1.0–v0.4.0".

### F8 — INFO: docs refresh to v0.5.0 (audit after proof)

Final docs were refreshed to v0.5.0 at 03:54–03:57 and re-audited (§7):
`README.md` 83 032 B / 487 lines / `fcd4d251…`, English default (8 CJK chars = 简体中文
labels only), 150 links all resolve; `README.zh-CN.md` 74 794 B / 481 lines /
`d6988278…`, 9 853 CJK chars, 150 links all resolve; both 30 modules, 1,678 = 1,671
unit/integration across 35 targets + 7 doc-tests, 4 ignored, 792 s, 1,332,712 B,
`1562b593…`, 118/118 sums, stage1 100 s, 580 symbols F2; test-mix table 14+69+1,502+86+7
= 1,678; "eight reports" audit table with the phase-5 row; WGSL semantics group (3) in
the module table; boundaries updated to "WGSL — a lexer, parser and semantic subset, not
a full front end"; F1/F10 described as found & fixed; F2 reachability described.
`docs/index.html` 81 437 B / `cd8daeb6…` + recaptured screenshot 959 743 B /
`ce29d13e…` (viewed: v0.5.0, 1678, 792 s, 1,332,712 B, `1562b593`) consistent; no old
stats; 72 refs, 3 local all exist. `docs/local-rattle-arm64.md` 100 496 B /
`def103cc…` (118-line sums, 12 GiB / 11,000,000 kB guard matching `prove.sh`),
`demo.md`, `ARCHITECTURE.md`, `verification-plan.md`, roadmap, port guide and upstream
docs refreshed. No stale current-release claim or broken link found — **F8 closed**.

### F9 — INFO: audit scope / unverified items

No naga validator source or crate was available (only naga's lexer/parser excerpt in
`/tmp/wgpu-src`), so this is a **WGSL-spec + independent-probe audit**, not a
differential against naga or another implementation. The owner suites are the broad
matrix; the 18 auditor probes are targeted spec cases (and found F1 and F10). No browser/GPU
runtime check; no AnTT contracts; Rattle verdict is memory safety only; tests are
outside the proof crate. Error-category choices where WGSL only requires rejection
(e.g. `InvalidAssignmentTarget` for assigning to a `let`, `AddressOfNonReference` for
`&let`, `InvalidConversion` for a vector constructor with too many components,
`InvalidType` for an array of runtime-sized arrays, `NotConstructible` for
private/uniform atomic or runtime arrays, `InvalidAddressSpace` for a module `var`
without an address space, `InvalidAttribute` for a malformed `@interpolate` argument)
were accepted as reasonable; WGSL-correct acceptance/rejection was what the probes
checked.

### F10 — RESOLVED (found ~03:34, fixed ~03:36, re-audited): WGSL `@must_use` was not enforced for built-ins/constructors

At the first snapshot `wgsl_semantics` only tracked `@must_use` on user functions, so a
call statement discarding a builtin result was accepted: `fn f() { sin(1.0); }` and
`fn f() { abs(-1.0); }` passed `check_module`, although WGSL marks side-effect-free
value-returning builtins `@must_use` (a call to a `@must_use` function must not be the
entirety of a call statement; the spec's value constructors are `@must_use` builtins
too). Reported to the lead at ~03:34; fixed by the semantics owner (~03:36, plus 2
tests, 69 → 71) before this report was finalized. Re-audit: `sin(1.0);`,
`vec2<f32>(0.0);`, `array<f32,2>(0.0, 0.0);` → `MustUseResult`; `let x = sin(1.0);`,
`_ = sin(1.0);`, `_ = vec2<f32>(0.0);`, `return sin(1.0);` accepted; call statements to
void/side-effecting builtins (`workgroupBarrier`, `storageBarrier`, `textureBarrier`)
and to user functions without `@must_use` still accepted. `tests/phase5_audit.rs::
semantics_builtin_must_use_probe` / `semantics_builtin_must_use_extended_probe` and the
owner tests pin this. Closed.
---

## 10. Rattle evidence — phase 5

Verified by the auditor from the fresh artifacts (2026-12-20 03:24–04:02 CST).

### 10.1 Stage 1 (native arm64)

* `scripts/rattle-arm64/build.sh` (post-fix phase5b run, 19:39:15Z / 03:39:15 CST):
  **RATTLE BUILD OK**, **100 s** total — 10 s + 36 s `wgpu_rattle` interface/object,
  10 s + 37 s `--tests` interface/object (93 s), smoke 1+1+1 s (3 s); library steps
  cached. (Earlier pre-fix run: 98 s full + 6 s incremental after a smoke-source
  update; superseded.) Final `summary.txt`: `src/` = `60efeaef5d84ef7f…`,
  `tools/rattle-smoke/src` = `452275f5…` (656 lines / 21 025 B).
* `build/rattle-arm64/SHA256SUMS`: 31 entries, **31/31 OK**.
* Smoke now also calls (on valid inputs): `check_module` and
  `evaluate_module_constants` on `fn main() -> f32 { return 1.0; }`, and
  `validate_shader_interface` on a two-entry-point vertex+fragment module.
* `build/rattle-arm64/wgpu_rattle_smoke.elf`: **2 869 808 B**, SHA-256
  `223600337c00bfbbe16c0de8e01addb8f15694e274233b04a398b1d1d5f300b4`, BuildID
  `c9592d72d27bd48f` (bytes present in ELF). Auditor ran it via `run-linux.sh` under
  qemu: **exit 0**.
* Stage-1 smoke ELF symbols (`nm`): `wgsl_semantics` 563, `wgsl_interface` 145,
  `wgsl_const_eval` 389 (lexer 183, parser 205). `validate_inter_stage`,
  `eval_array_length`, `eval_workgroup_size`, `eval_function_workgroup_size` are **not**
  in the smoke ELF (not called); `evaluate_expr`,
  `evaluate_module_constants(_with_overrides)`, `validate_shader_interface`,
  `check_module`, `validate_bindings` are.

### 10.2 Full Rattle `--proved`

* Proof run: official full Rattle `3237c149…` under qemu x86-64 in the Lima VM
  (4 CPUs / 12 GiB, guest MemTotal 12 231 984 kB; preflight ≥ 7 500 000 kB OK);
  `rattle-run --proved --build-only --threads 2`, started 19:41:01Z (03:41:01 CST):
  **exit 0 in 792 s** (13 min 12 s). Proof crate regenerated from `src/` minus
  `lib.rs`/`tests.rs` + smoke main: **31 `.rs` files (30 modules + `main.rs`), tree
  `40607f83555f357490c381e3dc1ade71f6e52a66168199333cce2f5efd45269b`, main
  `22 977 B`**. The auditor independently regenerated it (same rule) into
  `/tmp/auditor-p5-regen`: byte-identical (`diff -r` clean, same tree hash).
* Proved ELF: **1 332 712 B**, SHA-256
  `1562b593bfa3144534f56b92ca2a8178043fc275f0f276bda0df8fa6ef24c436`, BuildID
  `50236b590d90c284` (bytes present in ELF), not stripped. Auditor ran it under qemu →
  **exit 0**.
* Proof `SHA256SUMS`: **118 entries, 118 OK** (125 files in `proof/` = 118 listed + 7
  historical `SHA256SUMS` manifests incl. `phase-4/SHA256SUMS`). Guest artifacts (sha256 checked in the VM):
  `proof_wgpu.rtb` 4 345 188 B `30827b85…`, `proof_wgpu.rtg` 1 350 363 B `07e439ae…`,
  `proof_wgpu.theorem` 206 433 775 B `5e7d3ab7…`, `proof_wgpu.bin` ==
  `proof_wgpu.verdict` SHA-256 `1562b593…`.
* **Theorem names cover the new modules/functions** (grep counts in
  `proof_wgpu.theorem`): `wgsl_semantics::` 1914, `wgsl_interface::` 772,
  `wgsl_const_eval::` 858 (lexer 798, parser 817 unchanged); `check_module` 109,
  `validate_shader_interface` 111, `validate_inter_stage` 227, `evaluate_expr` 94,
  `evaluate_module_constants` 261, `eval_array_length` 239, `eval_workgroup_size` 248,
  `eval_function_workgroup_size` 109, `must_use` 308, `builtin_is_must_use` 192,
  `check_must_use` 76, `validate_bindings` 11, `SemanticError` 3235,
  `InterfaceError` 3289, `ConstEvalError` 3996.
* **Proved-ELF symbols (`strings -n 8 | grep '^proof_wgpu::' | sort -u`): 580**
  (phase-4: 226; +354): `wgsl_semantics` 177 (incl. 93 `proof_wgpu::wgsl_semantics::
  impl-Checker::*` methods), `wgsl_interface` 46, `wgsl_const_eval` 124, `wgsl_parser`
  72, `wgsl_lexer` 43; `command` 3 (old), `pipeline_limits` 1, `pass_query` 0.
  Present as symbols: `validate_shader_interface`, `validate_bindings`,
  `builtin_is_must_use`, `evaluate_module_constants_with_overrides`. Absent from the
  ELF (theorem-only): `validate_inter_stage`, `eval_array_length`,
  `eval_workgroup_size`, `eval_function_workgroup_size`, `eval_workgroup_size_exprs`,
  and `evaluate_expr` as a distinct symbol (inlined).
* What the verdict establishes: a Rattle **memory-safety verdict** for the
  single-crate Rust-dialect program (30 modules minus lib/tests + smoke main);
  NOT AnTT functional contracts (no specs/proofs), functional correctness,
  termination or panic-freedom; the integration tests and `src/tests.rs` are not in
  the proof crate; produced by full Rattle under qemu, not by native stage-1
  (unproved).

### 10.3 Reachability caveat (F2)

The phase-5 smoke's new calls are two tiny valid modules: `check_module` +
`evaluate_module_constants` on `fn main() -> f32 { return 1.0; }`, and
`validate_shader_interface` on one vertex+fragment pair (with no resources, no
interpolation, no blend_src). Everything else in the new modules is compiled/typed by
Rattle but **not exercised at runtime by qemu**: the type-checker error paths, layout
and data-race/alignment rules, pointer/reference paths, control-flow return analysis,
entry-point errors, the whole built-in availability/interpolation/`@invariant`/
`@blend_src` error matrix, resource-binding validation errors, inter-stage matching,
all `wgsl_const_eval` builtins/module/override/array/workgroup paths, etc. The theorem
names/symbols cover the code (§10.2), so this is the same **coverage caveat** as
phase-4 F9 (not a code defect). The audit probes in `tests/phase5_audit.rs` and the
owner's 233 tests cover those paths only in Cargo, outside the proof crate.

---

## 11. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH="$HOME/.cargo/bin:$PATH"

# full suite: 1678 passed, 0 failed, 4 ignored, 0 warnings
# (= 1671 unit/integration across 35 Running targets + 7 passing doc-tests)
cargo test --locked
cargo test --locked --test wgsl_semantics_tests    # 71 (final)
cargo test --locked --test wgsl_interface_tests    # 57
cargo test --locked --test wgsl_const_eval_tests   # 109 (final)
cargo test --locked --test phase5_audit            # 18 auditor probes

# source fingerprints
source scripts/rattle-arm64/lib.sh
rattle_tree_hash src                               # 60efeaef…
rattle_tree_hash tools/rattle-smoke/src            # 452275f5…

# stage-1 artifacts
cat build/rattle-arm64/summary.txt
(cd build/rattle-arm64 && shasum -a 256 -c SHA256SUMS)
shasum -a 256 build/rattle-arm64/wgpu_rattle_smoke.elf

# proof artifacts
cat build/rattle-arm64/proof/proof-summary.txt
shasum -a 256 build/rattle-arm64/proof/proof_wgpu.bin
(cd build/rattle-arm64/proof && shasum -a 256 -c SHA256SUMS)
```

---

## 12. Unverified / residual risk

* F1 (const_eval operator typing) and F10 (builtin `@must_use`) were found, reported,
  fixed by the owners and re-audited — both RESOLVED (§6/§9). No open functional defect
  is known at report finalization.
* No naga/validator differential was possible (no `naga` crate/validator source); the
  audit is WGSL-spec based with independent probes. Owner suites + 18 probes do not
  exhaust the 11k-line type checker or the builtin set.
* WGSL edge cases that the modules document as out of scope or approximate: const
  evaluation in semantics (only a subset), override-expression tracking, uniform
  address-space alignment rules, multi-letter swizzle assignment, return-path
  conservatism, uniformity/behaviour analysis, texture built-in overload precision,
  inter-stage limit deductions, per-entry-point resource use, workgroup-storage size.
* `primitive_index` extension gating (F3) and the other documented omissions (F4/F5/F6).
* Versioning: `v0.4.0` tag was missing at 03:28 and added by the lead (F7, resolved).
  READMEs/docs were still v0.4 at audit start and refreshed to v0.5.0 after the proof
  (F8, §7).
* Rattle: F2 partial reachability (most semantics/interface/const-eval paths
  theorem-only; `validate_inter_stage`/`eval_*` absent from the ELF); the verdict is
  memory safety only, not functional correctness/termination/panic-freedom or AnTT
  contracts; tests are outside the proof crate; full Rattle runs under qemu x86-64
  (792 s), not native arm64; stage 1 unproved.
* No browser/GPU runtime check.
