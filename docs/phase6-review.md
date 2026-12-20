# Phase-6 independent audit — Naga-style IR, WGSL→IR lowering and IR validator

Auditor: independent reviewer (`auditor`), 2026-12-20 08:05–08:50 CST. The
auditor did not write `src/`; this report and `tests/phase6_audit.rs` are the
only files written by the auditor. Task: `task-64`.

**Batch:** `src/naga_ir.rs` (new, Naga-style IR data model), `src/wgsl_lower.rs`
(new, WGSL AST + semantic program → IR), `src/naga_validate.rs` (new, IR
validator + `ModuleInfo`), plus three new owner test suites. This batch is
**v0.6.0**: `Cargo.toml`/`Cargo.lock` were bumped to 0.6.0 at 08:24:27 and the
docs were refreshed to v0.6.0 at 08:43–08:46 (re-audited, §7/F8). The batch is
uncommitted at audit close (the v0.6.0 commit/tag is the next step).

**Verdict:** one functional defect was found in cross-module behaviour and
reported immediately (**F1**, shadowed `let` names and `let` aliases → duplicate
named expressions/handles → the validator rejects valid lowered WGSL). It was
fixed by the owner and re-audited green (see F1 and §6). One minor API
information-loss issue was also found and fixed (**F2**, `BuiltIn::Position {
invariant }` was canonicalised in `EntryPointInfo::output_builtins`; now
preserved). Two remaining naga-fidelity notes are recorded: **F3**
(`AtomicResult { comparison: true }` requires both members to be the atomic
scalar, while naga uses `exchanged: bool`; only reachable with hand-built IR)
and **F4** (`&&`/`||` do not short-circuit RHS calls — documented). Everything
else probed held: the data model mirrors naga 31 where claimed, lowering is
faithful on the supported subset except the documented short-circuit
deviation, and the validator is strict, ordered and panic-free on the malformed
IR probed. After the fixes the full suite (with the auditor's 26 probes) is
**1837 passed, 0 failed, 4 ignored, 0 warnings**. The fixes are included in this snapshot; the accepted proof is the post-fix 1150 s / 2 143 080 B run (§10).

---

## 1. Snapshot

| file | bytes | lines | SHA-256 (first 16) |
|---|---|---|---|
| `src/naga_ir.rs` (new) | 118294 | 3409 | `879216a0995814f2` |
| `src/wgsl_lower.rs` (new, post-fix) | 275229 | 7503 | `18127bb456c63b69` |
| `src/naga_validate.rs` (new, post-fix) | 360518 | 9083 | `5314c81cc0c45097` |
| `src/lib.rs` (updated) | 2493 | 74 | `3af4018b8ffdcf34` |
| `tests/naga_ir_tests.rs` (new) | 155478 | 3964 | `237b33f304d651e7` |
| `tests/wgsl_lower_tests.rs` (new, post-fix) | 101746 | 2840 | `a654ad03513f6307` |
| `tests/naga_validate_tests.rs` (new, post-fix) | 321536 | 7399 | `2910202f7753535b` |
| `tests/phase6_audit.rs` (new, auditor) | 91929 | 2252 | `0b6648ed4c211b8f` |
| `Cargo.toml` (0.6.0) | 389 | 15 | `ed683bb2eb4211d6` |
| `src/` tree (35 `.rs` = 33 modules + `lib.rs` + `tests.rs`) | — | — | `08cf991836e21e99…` |
| `tests/` tree | — | — | `9949e751db1f4027…` |
| `tools/rattle-smoke/src` tree | — | main 21 579 B / 669 lines | `0b10e549639207d7…` |
| proof crate (34 `.rs` = 33 modules + `main.rs` 23 579 B) | — | — | `b8571134ae71ace2…` |

New in this batch: `33 modules` in `src/` (30 at v0.5 + `naga_ir`,
`wgsl_lower`, `naga_validate`), 35 `.rs` files (33 modules + `lib.rs` +
`tests.rs`). `src/wgsl_semantics.rs` is unchanged (`e1e093bc5e3aca03`).
The first audit snapshot was pre-fix (`src` `227d5b32…`, 1804 tests = 41 + 16 + 67
owner suites, 22 probes): F1/F2 were found on it. The table above is the final
post-fix state after the owner fixes (`src` `08cf9918…`, 1837 tests = 41 + 20 +
70 owner suites + 26 audit probes) and the post-fix stage1/proof. All accepted
evidence (§10) is from `08cf9918…`; the pre-fix stage1 (136 s, 4 090 016 B) and
the proof run started 08:08 were superseded/killed and are not used. Doc rows
are the final v0.6.0 refresh (08:43–08:46).

---

## 2. Scope and method

The audit is WGSL-spec + naga-31-source based. Unlike phase 5, the pinned
naga source is available in `/tmp/wgpu-src` and was used directly:

* `naga-ir-mod.rs` (121 907 B), `naga-ir-block.rs` (3 510 B), `naga-proc-mod.rs`
  (44 895 B), `naga-valid-mod.rs` (39 769 B), `naga-valid-type.rs` (44 378 B),
  `naga-valid-expression.rs` (74 252 B), `naga-valid-function.rs` (111 872 B),
  `naga-valid-interface.rs` (75 762 B); a few others (`naga-lib.rs`,
  `naga-wgsl-ast.rs`, `naga-types__src__lib.rs`) are present but were not
  central.
* There is no naga crate built/available as an oracle, so this is **not** a
  differential run against naga; the naga sources were used to check names,
  tables, rules and error semantics by inspection.

What the auditor did:

1. Read the three modules' headers, public API, core validation functions and
   deviation lists; compared the data model's enum tables with the naga 31
   source programmatically (StorageFormat, operators, math functions,
   atomics, relational functions, image/sampling/interpolation enums, BuiltIn).
2. Was the first consumer of the new public API from a test in a separate
   crate: wrote **26 independent probes** in `tests/phase6_audit.rs`
   (lowering → validation round-trips; hand-built valid and malformed IR
   modules; precedence, flags, malformed handles).
3. Ran `cargo test --locked`, stage-1 evidence and the `--proved` proof
   (fresh artifacts, hashes and qemu runs; see §10).
4. Looked for cross-module defects (the lowering output is the validator's
   input; names/descriptions/values must be consistent) and for valid WGSL
   that lowers to IR the validator rejects — that is where **F1** came from.

**Out of scope / not verified:** any differential against a running naga
validator or naga WGSL front end; GPU execution or SPIR-V/WGSL emission;
performance; uniformity analysis; naga's uniform/storage layouter (documented
out of scope by the validator); all unimplemented WGSL syntax that the parser
or semantic layer already rejects (`switch`, mesh/task/ray stages, cooperative
matrices, etc.). See §12.

---

## 3. `src/naga_ir.rs` — the data model (3 409 lines, 41 tests)

### 3.1 What it is

A pure data model: handle newtypes, `Arena<T>`, `Module` (one arena per
module-level entity + `Vec<EntryPoint>`, entry point owns its `Function`), two
expression arenas (module `global_expressions`; per-function `expressions`),
`Type`/`TypeInner`, `Constant`/`Override`/`GlobalVariable`, `Function` /
`EntryPoint`, and naga-style `Expression` / `Statement` / `Block` /
`SwitchCase` / `SampleLevel` / `ImageQuery` / operator enums. No type checking,
evaluation or emission; small constructors, lookups, classification helpers.
The header lists twelve invariants the data model *assumes but does not
enforce*; they are exactly the validator's job and §5 checks that it does.

### 3.2 naga-31 table comparison (programmatic)

Extracted the variant name sets of the port and of `naga-ir-mod.rs`:

| enum | naga 31 | port | result |
|---|---|---|---|
| `StorageFormat` | 41 | 41 | identical names (order preserved) |
| `BinaryOperator` | 18 | 18 | identical |
| `UnaryOperator` | 3 | 3 | identical (`Negate`, `LogicalNot`, `BitwiseNot`) |
| `MathFunction` | 79 | 79 | identical names |
| `AtomicFunction` | 8 | 8 | identical |
| `RelationalFunction` | 4 | 4 | identical |
| `ImageClass` / `ImageDimension` | 4 / 4 | 4 / 4 | identical |
| `Interpolation` / `Sampling` | 4 / 5 | 4 / 5 | identical |
| `BuiltIn` | 50 | 20 | **WGSL-core subset**, documented (header lines 891–897): mesh/task/ray builtins (`ViewIndex`, `BaseInstance`, `BaseVertex`, `PointSize`, `DrawIndex`, `Barycentric`, …) and mesh stages omitted; `Position` carries `invariant` |

`Scalar` is naga's `{kind, width}` (`BOOL` width 1, `F16` width 2, …);
`Scalar::ABSTRACT_INT/FLOAT` exist for the pre-concretization abstract
literals; `Literal::F16` uses the crate's `F16` wrapper. `ArraySize` =
`Constant(u32) | Pending(OverrideHandle) | Dynamic`. `StorageAccess`,
`Barrier` and `MemoryDecorations` are `u32` bitsets with naga's bit values.
`ImageClass::Storage { format, access }`, `Sampling`, `Interpolation`, and
`Binding::Location { location, interpolation, sampling, blend_src }` carry the
same facts as naga's IR (naga's mesh-only `per_primitive` is omitted,
documented).

The header's "naga differences" list is candid: no `ValuePointer`,
`CooperativeMatrix`, `HitObject`, ray-query expressions/statements, mesh
stages, mesh-only binding flags, `Emit` (flat arena), and the deliberate
adaptations (one `CallResult`-style expression per result-producing statement;
result expressions like `AtomicResult` / `WorkGroupUniformLoadResult` carry a
type because the IR is not interned).

### 3.3 Probes that passed (`naga_ir_data_model_probe`)

* Scalar constants/kind/width/`is_*`/`byte_size`; `VectorSize` counts and
  `from_count`; `StorageAccess`/`Barrier`/`AddressSpace` helpers
  (`READ_WRITE == LOAD|STORE`, `ATOMIC` bit, `wgsl_name`, `is_writable`).
* `Arena`: append/get/get_mut/set/as_slice and out-of-range `None`/`false`.
* `Module`: `add_unnamed_type`/`add_named_type`/`find_type`, all
  `get_*`/`find_*`; out-of-range handles (`u32::MAX`) return `None` — no
  panic. `Type::is_handle`, `TypeInner::is_dynamic_array`.
* `Literal::scalar`/`is_abstract`; `Expression` constructors (`literal`,
  `i32`/`u32`/`f32`/`f64`/`boolean`, `zero_value`, `splat`, `binary`, `unary`,
  `math`, `swizzle`, `access_index`).
* `Function` helpers: arguments, result, `add_expression`/`get_expression`,
  named expressions (lookup/name), local variables, out-of-range expression
  handle → `None`.
* `Binding::location`/`built_in`; `ResourceBinding::new`;
  `Override::with_id`; `Block` push/get/len; a hand-built minimal compute
  entry point validates (41 owner tests and the auditor's data-model probe
  pass).

No data-model defect was found. The only observation is cosmetic: the
`StorageAccess::READ`/`WRITE` aliases are `LOAD`/`STORE` duplicates (naga's
names; harmless).

---

## 4. `src/wgsl_lower.rs` — WGSL AST + semantics → IR (7 503 lines, 20 tests)

### 4.1 Shape

`lower_module(&ast, &semantics) -> Result<naga_ir::Module, LowerError>`;
`LowerError { kind: LowerErrorKind, message: String, span: Span }`, 8 kinds
(`UnsupportedConstruct`, `UnsupportedBuiltin`, `UnsupportedType`,
`UnsupportedExpression`, `InvalidModule`, `TypeMismatch`, `UnresolvedName`,
`Internal`). The lowerer consumes an AST that has already passed
`SemanticProgram::check`; module-level types/layouts come from the semantic
program, local types are re-resolved from the AST (documented: the semantic
layer does not publish per-local types). Deterministic and non-mutating
(owner test); no `unsafe`/`panic!`/`unwrap`/`format!`/iterator adapters in
non-doc code (verified by grep: all hits are doc comments).

### 4.2 What was probed, and what held

Every module below was lowered with `lower_module` after a successful
`SemanticProgram::check`, then passed to `validate_module(default)`:

| probe | lowered shape checked |
|---|---|
| minimal entries | `@compute @workgroup_size(8,4,2)` → stage Compute, `[8,4,2]`, no overrides, empty body; vertex `@builtin(vertex_index)` arg + `@builtin(position)` result → `Binding::BuiltIn(VertexIndex)` / `Position{invariant:false}`, `[0,0,0]`, body `Return{Some(_)}`; fragment `@location(0)` float input → `Location{location:0, interpolation:Some(Perspective)}`; `ModuleInfo.input_builtins/output_builtins` consistent |
| types / layout | `struct S { a: f32, @align(16) b: vec2<f32>, c: f32 }` → IR offsets (0,16,24), align (4,16,4), size (4,8,4), struct size 32 exactly matching the semantic layout; `array<vec3<f32>,2>` → stride 16, `Constant(2)`; `mat2x3<f32>` → columns Bi, rows Tri, scalar F32 |
| globals | uniform `@group(0)@binding(0)` → `ResourceBinding{0,0}`, `Uniform`; storage `read_write` → `READ_WRITE_ATOMIC` (LOAD+STORE+ATOMIC; permission superset documented in lowerer), storage `read` → LOAD only; texture/sampler → `AddressSpace::Handle` with bindings and handle types; workgroup var → `WorkGroup`, no binding |
| constants/overrides | `N`→`u32`, `K = N*2` global expression after N's; `O: f32 = 1.5` init Some, `W` init None; workgroup `(W, 2)` → `workgroup_size[1]==2`, `workgroup_size_overrides == Some([Some(_),None,None])`; `@id(7)` → `id == Some(7)`; static `X,4` → `[8,4,1]`, no overrides; **override expression `@workgroup_size(X + 1u, 2)`** → `overrides[0]` a global override expression, validates; `var<private> g: i32 = 5` → `init` Some, initializer type i32; composite `const A = array<f32,2>(1.0,2.0)` → global `Compose` expression |
| override-sized arrays | `override N: u32; var<workgroup> w: array<f32, N>` → `ArraySize::Pending(OverrideHandle(0))`, stride 4; with `N = 4u` default → `Constant(4)` (folded, documented) |
| control flow / calls | helper `fn helper(x:i32)->i32` + entry calling it: `Statement::Call` + `CallResult` pairing, `ModuleInfo` `called_functions` contains helper; `for`, `if/else`, `while`, `loop`/`continuing`/`break if` (Loop has `break_if: Some`, non-empty continuing kept), `select`, `bitcast<u32>`, vector ctor/index/swizzle, array ctor, casts; `let` names recorded; all validates |
| pointers / atomics / barriers / textures | local `&x` / `*p` → Load/Store with function pointers; `atomicAdd(&w[0],1u)` → `Statement::Atomic`; `workgroupBarrier()` → barrier statement; `workgroupUniformLoad(&wa[0])` → `WorkGroupUniformLoad` (+result); `textureSample` → `ImageSample`, type vec4; `textureStore` on `texture_storage_2d<rgba8unorm, write>` → Image Storage{format `Rgba8Unorm`, access STORE}; `arrayLength(&storage_array)` → `ArrayLength`, validates |
| IO structs | `struct O { @builtin(position) @invariant pos: vec4<f32>, @location(0) @interpolate(flat) c: f32 }` → member bindings `Position{invariant:true}` and `Location{0, interpolation:Some(Flat)}`; validates |
| swizzle lvalues, pointer args | `v.x = 3.0; v.x += 1.0; let y = v.y` valid; `fn put(p: ptr<function,i32>)` + `put(&x)` valid with pointer argument; `fn sum(a:array<f32,3>)`, `fn flip(p:P)->P`, vector `select`, vector `bitcast<vec2<u32>>` all round-trip; `@fragment fn fs() -> @builtin(frag_depth) f32` → `BuiltIn::FragDepth`; `discard` inside `if` → `Statement::Kill` |
| more round-trips (post-fix) | `select` on `vec2`, `bitcast<vec2<u32>>`, `array<f32,3>` and a struct by value as function argument/result (`fn sum`, `fn flip`); override-expression workgroup size `@workgroup_size(X + 1u, 2)` → overrides[0] Some; `@builtin(frag_depth)` result → `BuiltIn::FragDepth`; `discard` inside `if` → `Statement::Kill`; `_ = sin(1.0)` phony assignment adds **no** named expression; alias probe `let x; let y = x; let z = y` plus `var`/pointer/struct aliases (post-fix: unique names + unique handles, validates); 8 shadowing patterns validate |
| error paths (should reach lowering) | `array<f32, N * 2>` → `UnsupportedExpression`; `@interpolate(bogus)` → `UnsupportedConstruct`; `@id(70000)` → `InvalidModule` |

Lowering fidelity vs the semantic layer looked consistent on all of the
above: layout numbers come from the semantic program (not recomputed),
storage access bits follow the lowerer's documented mapping, and IR typing is
recovered from the AST for locals. No silent inconsistency (widths, shapes,
spans) was observed.

### 4.3 Documented deviations and subset limits (confirmed, not defects)

* **Flat expression arena, no `Emit`.** Side-effecting expressions are hoisted
  to statements at the current evaluation point. `&&`/`||` lower to
  `Binary { op: LogicalAnd/LogicalOr }` and **do not short-circuit RHS calls**:
  in `if (c && side())` the probe saw `Statement::Call` before the `If` — the
  call is unconditional. This is explicitly documented in the lowerer header
  ("Consequently `&&`/`||` do not short-circuit calls on the right operand")
  and is a real semantic fidelity gap relative to WGSL; it is **not** a
  regression, but the IR is only WGSL-faithful for pure right operands.
* Local variables always get an explicit `Statement::Store` at the
  declaration point (`LocalVariable::init` is None), so loop re-initialization
  is explicit; `var x: T;` stores `ZeroValue(T)`.
* Interpolation defaults are materialised (`Perspective` for float locations,
  `Flat` for non-float), as naga's IR expects.
* `switch` is not in the parser AST subset; `atomicCompareExchangeWeak`,
  `modf`, `frexp` are only partly modelled; complex override array lengths
  other than a bare override identifier are rejected; defaulted overrides fold
  to constants; handles only at module scope; local types re-resolved from
  the AST.
* `LowerErrorKind::UnsupportedBuiltin` is a defensive fallback: the semantic
  layer already rejects `modf`/`frexp`/`atomicCompareExchangeWeak` and other
  unsupported builtins before lowering, so that branch is not reachable
  through the normal `check_module → lower_module` pipeline (not a defect;
  noted so nobody mistakes the lowerer's "produce a clear error" claim for
  reachable behaviour).
* naga's own `EntryPoint` has no workgroup-size lowering from WGSL; the port's
  `workgroup_size_overrides` mapping (including zero base dimension with an
  override, and `X + 1` override expressions) was validated by probe and by
  owner tests.

### 4.4 Defect found (F1)

**Shadowing a `let` name in an inner scope lowers to duplicate named
expressions, and the validator rejects the module** with
`DuplicateNamedExpression`. This is a valid WGSL pattern (the semantic checker
accepts it) and is a flat lowering↔validator incompatibility. Details and
repro in §6 / §9 F1.

---

## 5. `src/naga_validate.rs` — the IR validator (9 083 lines, 70 tests)

### 5.1 Shape

`validate_module(&Module, &ValidationOptions) -> Result<ModuleInfo,
ValidationError>`; `ValidationError { kind: ValidationErrorKind (132 variants),
message: String, context: ValidationContext }`; `ValidationContext` names the
type/constant/override/global/function/entry point/expression/local/argument/
member and a statement path. `ValidationOptions` = `flags`
(`STRUCT_LAYOUTS`, `CONSTANTS`, `BINDINGS`, `BLOCKS`, `STAGE_RULES`, ALL
default), `capabilities` (`Capabilities::ALL` default; `wgsl_core()` = NONE),
`max_type_size` (`i32::MAX`), `max_workgroup_size` (`0x4000`),
`max_workgroup_invocations` (`u32::MAX`), `require_override_initializers`
(false). `ModuleInfo` exposes `type_flags`, `type_layouts`,
`global_expression_types/kinds`, `constant_types`, `override_types`,
`global_variable_types`, per-function `FunctionInfo` (argument/result types,
local types, expression types/kinds, named expressions, stage requirement,
used globals, called functions) and per-entry-point `EntryPointInfo`
(workgroup size/overrides, argument/result bindings, locations, builtins,
FunctionInfo).

Documented order (the first error wins): types depth-first (dependency first
with context pointing at the dependency); global expressions; initializer
cycles; constants; overrides; globals; **all function signatures, then all
bodies**; call graph/recursion; entry points. `ValidationFlags` only skip
optional rule groups, never handle/type/typing validation.

Documented deviations from naga (header): no uniformity; no `Emit` dominance
(only `operand < user` + result-expression pairing); no constant evaluation
(no shift/zero-divisor/override-consistency checks; literal `Access` indices
are bounds-checked); no `special_types` (`Modf`/`Frexp` rejected); no
host-shareable layout re-derivation or uniform/storage address-space layout
typing; float atomics rejected; `Binding::interpolation` may be absent on
floating locations; workgroup limits caller-provided; overrides may be bool/
float and without default (unless `require_override_initializers`); nested IO
structs rejected as not IO-shareable; `@blend_src` structure only partly
checked; pointer parameters only function/private; storage atomics require the
`ATOMIC` access bit (an IR-specific rule naga 31 does not check: naga only
checks writability); stage availability checked for kill/derivative/
implicit-LOD sampling/barriers/`workgroupUniformLoad`; no `ImageAtomic`,
cooperative matrices, ray queries, etc.

### 5.2 What the probes checked (all pass unless noted)

**Type arena** (`validate_type_arena_probe`): scalar width vs kind
(`Float` width 3, `Bool` width 4 → `InvalidScalarWidth`), abstract scalar →
`AbstractScalar`, F16/I64 under `wgsl_core()` → `MissingCapability` (pass under
default), integer matrix → `MatrixElementNotFloat`, `Atomic(F32/BOOL)` →
`InvalidAtomicScalar` (atomic u32 ok), pointer in `Handle` space →
`InvalidPointerSpace`, pointer to runtime-sized array in `Function` →
`PointerToUnsized` (allowed in storage), array stride 6 and stride 2 →
`InvalidArrayStride`, `Constant(0)` size → `InvalidArraySize`, empty struct →
`EmptyStruct`, overlapping struct members → `StructMemberOverlap`, member
align 2 for f32 → `StructMemberAlignment`, dynamic array not last →
`InvalidDynamicArrayPosition`, self-referential struct → `CyclicType`,
`max_type_size=16` for a 32-byte array → `TypeTooLarge` (default accepts).
Forward type reference reports the invalid dependency first, with
`context.type_handle == Some(1)` (the dependency) — as documented.

**Expressions** (`validate_expression_typing_probe`): valid `i32 + i32` resolves
to scalar i32 (`expression_type`); operand index == user index →
`ExpressionOperandOutOfOrder`; out-of-range operand → error (`InvalidHandle`/
`InvalidExpressionOperand`); abstract literal → `AbstractLiteral`;
`±inf`/`NaN` F32 literal → `LiteralNotFinite`; `!i32`, `~f32` →
`InvalidUnaryOperand`; `i32 + bool` → `InvalidBinaryOperand`; non-bool
`select` condition → `InvalidSelectOperand`; `AccessIndex(vec2, 2)` →
`AccessOutOfBounds`; `Access(vec2, -1)` → `NegativeAccessIndex`; non-bool
`If` condition → `InvalidIfCondition`.

**Statements** (`validate_statement_rules_probe`): `Break`/`Continue` outside
a loop → `BreakOutsideLoopOrSwitch` / `ContinueOutsideLoop`; `Return{Some}`
in a void entry → return-type error; `Store` through a non-pointer →
`InvalidStorePointer`; `Store` f32 through `ptr<private,i32>` →
`StoreTypeMismatch`; store through a uniform pointer → `StoreToReadOnly`;
`Load` in a global expression → `ExpressionNotAllowedInGlobal`; constant
initialized from an override → `ConstantInitializerNotConst`; override
initializer type mismatch → `OverrideInitializerTypeMismatch`; override
without default accepted by default and `OverrideMissingInitializer` with
`require_override_initializers`; duplicate override id →
`DuplicateOverrideId`; uniform global without binding →
`GlobalVariableBindingMissing`; private var with binding →
`GlobalVariableBindingUnexpected`; uniform with initializer →
`GlobalVariableInitNotAllowed`; global in `Function` space →
`InvalidGlobalVariableSpace`.

**Calls / loops / results** (`validate_result_pairing_and_loop_probe`):
`Loop::break_if` non-bool → `InvalidLoopBreakCondition`; value-returning
helper called with `result: None` → `CallResultMismatch`; an unpaired
`CallResult` expression → `ResultExpressionUnused`; the same `CallResult`
produced by two `Call` statements → `ResultExpressionMultipleUses`; wrong
argument count → `CallArgumentCount`; `ArrayLength` on a storage runtime
array resolves to u32 (validated; `validate_ok`).

**Entry points, calls, flags** (`validate_calls_entrypoints_and_flags_probe`,
`validate_entrypoint_io_and_misc_probe`,
`validate_entrypoint_binding_collision_probe`): self-recursive function →
`RecursiveCall` (and a valid helper call passes with `called_functions`);
duplicate `(name, stage)` → `EntryPointConflict`; compute result →
`UnexpectedComputeShaderResult`; vertex without position →
`MissingVertexOutputPosition`; `vertex_index` on a fragment input →
`InvalidBuiltInStage`/`InvalidBuiltInType`; integer location without `Flat`
→ `InvalidInterpolation`; `Position` output of `vec3<f32>` →
`InvalidBuiltInType`; valid vertex `vec4<f32>` position passes; argument
without binding → `MissingBinding`; duplicate input location →
`BindingCollision`; `Kill` in a vertex entry → `ForbiddenStageOperation`;
storage-pointer function argument → `ArgumentPointerSpace`; duplicate named
expressions → `DuplicateNamedExpression`; local initializer that is a
function argument → `LocalInitializerNotConst`; workgroup dimension 0 →
`WorkgroupSizeOutOfRange`; caller `max_workgroup_invocations=16` rejects
`[8,8,1]`; `flags=NONE` accepts a struct-overlap module rejected by default;
two used uniform globals with the same `(group,binding)` in one entry point →
`EntryPointBindingCollision` (distinct bindings pass); `STAGE_RULES` off makes
the vertex-`Kill` module pass.

**More edge rules** (`validate_more_edge_probe`,
`atomic_compare_exchange_convention_probe`): struct IO member without
`@location`/`@builtin` → `StructMemberMissingBinding`; matrix member in an IO
struct → `NotIOShareableType`; the same entry-point name in two different
stages is not an `EntryPointConflict` (the `(name, stage)` rule; the next
reported error is the missing vertex position); the `AtomicResult {
comparison: true }` convention is probed in F3.

**Precedence and robustness** (`validate_order_precedence_and_flags_probe`,
`validate_malformed_handles_are_errors_not_panics_probe`): globals are validated
before functions; all function signatures before any body (a later function's
bad signature wins over an earlier function's bad body); forward type
dependency precedence; out-of-range expression/statement/call/override/pointer
handles return `Err` and do not panic.

### 5.3 naga comparison notes

* The `(stage, name)` uniqueness rule matches naga's `FastHashSet<(stage,
  &name)>` in `naga-valid-mod.rs` (not name-only).
* naga's `MAX_WORKGROUP_SIZE = 0x4000` matches the default; naga 31's validator
  does **not** inspect `workgroup_size_overrides` at all and requires every
  compute dimension non-zero. The port adds the override-aware rule (a zero
  dimension is accepted when an override covers it) and validates the
  override expression's kind/type — a documented port adaptation, exercised
  by owner tests and by audit probes (`X + 1u` expression).
* naga does not check `StorageAccess::ATOMIC` for storage atomics (only
  writability); the port requires the ATOMIC bit (IR invariant 10) and the
  lowerer advertises the bit on every writable storage global. Consistent
  within the port; documented as an IR-specific rule.
* naga's validator (31) does not appear to enforce WGSL stage restrictions
  (derivatives/discard/implicit-LOD/barriers) in `valid/`; the port does, as
  documented `STAGE_RULES`. The audit checked they fire on the expected
  cases (Kill in vertex, implicit-LOD sample are classified fragment; barriers
  and `workgroupUniformLoad` compute).
* Error *kinds* are the port's own 132-variant enum; they were accepted as
  reasonable and are tested by specific kind in the probes.
* **AtomicResult comparison convention**: naga requires
  `{ old_value: T, exchanged: bool }`; this port requires both members to be
  the atomic's scalar type (F3). Names `old_value`/`exchanged` are enforced in
  both. Only reachable with hand-built IR (the builtin is not lowered).
* **F2** below: the validator canonicalises `Position { invariant }` in the
  public `EntryPointInfo` builtin lists (internal duplicate detection needs
  that, but the public list loses the declared invariant).

---

## 6. Cross-module consistency

### F1 — functional: shadowed `let` names and `let` aliases → `DuplicateNamedExpression` (found 08:10, reported 08:11, fixed 08:18–08:19, re-audited **RESOLVED**)

Repro:

```wgsl
@compute @workgroup_size(1) fn cs() {
  let x = 1;
  { let x = 2; let y = x; }
  let z = x;
}
```

`parse_module` + `SemanticProgram::check` succeed (the semantic layer allows
nested shadowing); `lower_module` succeeds and produces
`function.named_expressions = [("x",0),("x",1),("y",1),("z",0)]`;
`validate_module(default)` returns `Err(kind = DuplicateNamedExpression)`.

Also reproduced for `if c { let t=1; } else { let t=2; }`, sibling blocks
`{ let t=1; } { let t=2; }`, nested `let` shadowing an outer `let`, local
`const` shadowing a `let`, and shadowing with a different type. Not triggered
by `let` shadowing a function parameter (inside a block) or by `var` shadowing
a `let` (vars are local variables, not named expressions).

**Second trigger (same root, broader):** `let y = x;` where `x` is an
already-named expression reused the *same* expression handle for `y`; the
validator requires named handles to be unique as well ("an expression may be
named at most once"), so an alias alone also produced
`DuplicateNamedExpression`. The pre-fix probe's `[("x",0),("x",1),("y",1),
("z",0)]` showed both duplicate names and two names on handle 1 / handle 0.
So F1 covered every `let y = x` alias, not only shadowing.

Cause: the lowerer registers every local `let`/`const` name in one flat
per-function list (`wgsl_lower.rs::add_named` → `Function::add_named_expression`,
`add_named_expression` at 2578) with the raw source name; the validator checks
duplicate names across that whole list (correctly: the IR has no scopes).
Owner lowering tests had no shadowing case (grep `shadow` = 0 before the fix).

**Fix (owner, `wgsl_lower.rs` 7 410 → 7 503 lines, 16 → 20 tests):**
`FnState` gains a `named_names: Vec<String>`; `unique_named_name` keeps the
first source spelling and gives later shadowing declarations `_2`, `_3`, …;
a `let` that aliases an already-named numeric scalar/vector/matrix expression
gets a fresh identity `As` conversion so both names can be recorded, while
aliases of other shapes (structs, arrays, pointers) stay unnamed (IR names are
debug-only). New lower tests: `lowers_nested_shadowing_with_unique_named_expressions`,
`lowers_sibling_block_shadowing_with_unique_named_expressions`,
`lowers_if_else_shadowing_with_unique_named_expressions`,
`lowered_modules_pass_validator_roundtrip`; validator test
`lowered_shadowed_let_names_validate`. Lowerer header §"deviations" documents
the renaming (lines 80–88).

**Re-audit (08:20–08:22):** the shadowing probe now sees unique names and
unique handles, validates; `lower_shadow_patterns_validate_probe` passes all
8 patterns (nested-block, if/else, sibling blocks, let-over-param, var-over-let,
for-body, local-const, different-type); `lower_named_expression_alias_probe`
passes (`let x → let y = x → let z = y` with numeric and pointer/struct aliases
validates; both `x` and `y` are present under distinct handles).

### F2 — minor: `BuiltIn::Position { invariant }` canonicalised in `EntryPointInfo` (found 08:11, fixed 08:18:59 by naga-validate-port, re-audited **RESOLVED**)

`naga_validate.rs` (around line 8185–8195 in the audited snapshot) maps every
`BuiltIn::Position { .. }` to `Position { invariant: false }` as `canonical`
and pushes **that** into `state.input_builtins` / `state.output_builtins`
(and compares for duplicates). For an entry point with
`@builtin(position) @invariant pos: vec4<f32>`, the module's binding is
`Position { invariant: true }`, but
`EntryPointInfo::output_builtins == [Position { invariant: false }]` and
`has_output_builtin(Position { invariant: true })` is false. The public field
docs merely say "built-ins in first-use order" without mentioning the
canonicalisation; the invariant is not observable through
`argument_bindings`/`result_binding` either for struct IO (bindings live on
members).

**Fix (naga-validate-port, `naga_validate.rs` 9 043 → 9 083 lines, 67 → 70
tests):** `input_builtins`/`output_builtins` now store the originally declared
`BuiltIn` (so `Position { invariant: true }` is preserved); `canonical_builtin`
is used only for duplicate detection; `has_input_builtin`/`has_output_builtin`
match exactly; field docs + deviations updated. New tests:
`builtin_position_invariant_is_preserved_in_entry_info`,
`lowered_invariant_position_preserves_flag`, `lowered_shadowed_let_names_validate`.
**Re-audit:** the lowered `@invariant` vertex now yields
`output_builtins == [Position { invariant: true }]`, `has_output_builtin(true)`
is true and `has_output_builtin(false)` false; a duplicate-position IO struct
with one invariant and one non-invariant member is still `DuplicateBuiltIn`
(invariant-insensitive duplicate detection kept).

### Other cross-module observations (not defects)

* `&&`/`||` RHS calls are hoisted (documented; §4.3). The lowered IR is
  semantically different from WGSL when the RHS has side effects; callers
  relying on pure operands are fine.
* Writably storage globals always carry the `ATOMIC` access bit even when no
  atomics are used (lowerer `global_space`: `… || address_space == Storage`),
  whereas `naga_ir` invariant 10's wording says ATOMIC "is added when atomic
  operations are performed". This is a permission superset (not observable as
  incorrect for any valid program), slightly looser than the invariant text;
  no probe/reject disagreement.
* `LowerErrorKind::UnsupportedBuiltin` is unreachable through the normal
  pipeline because the semantic layer already rejects those builtins (§4.3).
* The lowerer's `naga_address_space`/`naga_storage_access` comment describes
  `read_write → LOAD|STORE|ATOMIC` and the code path for globals adds ATOMIC
  for any storage global; consistent with the validator's ATOMIC rule.

*Round-trip invariant:* for every shader used by the auditor, a successful
`SemanticProgram::check` + `lower_module` yields a module that
`validate_module(default)` accepts, except F1 (shadowing). The F1 regression
probes fail before the fix and are expected to pass after it.

---

## 7. Versioning and docs state (v0.6.0 refresh audited)

The batch landed as v0.6.0: `Cargo.toml`/`Cargo.lock` were bumped to **0.6.0**
at 08:24:27 (`Cargo.toml` 389 B / 15 lines / `ed683bb2…`; `Cargo.lock` root
version 0.6.0), and after the final proof the docs were refreshed to v0.6.0 at
08:43–08:46 (README, zh, index, screenshot, local-rattle, demo, ARCHITECTURE,
verification-plan, roadmap, guide, upstream docs). At first snapshot (08:05)
they were still the v0.5.0 state (`Cargo.toml` 0.5.0 `12eabdc0…`, README 83 032
B / 487 `fcd4d251…`, index 81 437 `cd8daeb6…`, no `naga_*` mention) — expected
while the proof was pending; that snapshot is superseded. `git log` still ends
at `093bc56` ("Add WGSL semantic validation … v0.5.0"); the working tree has
`M src/lib.rs`, the three new modules/tests and docs changes, and is
uncommitted at audit close. Tags remain v0.1.0–v0.4.0 (v0.5.0 is a commit, not
a tag; the v0.6.0 commit/tag is expected at release).
**Final docs refresh (v0.6.0, 08:43–08:46) audited — consistent:**
`README.md` **92 219 B / 505 lines / `ffa4160e…`**: English default, exactly
**8 CJK chars** (简体中文 link labels only), **158 links, 0 broken**;
`README.zh-CN.md` **82 990 B / 500 lines / `74a6c356…`**: 10 623 CJK chars,
159 links, 0 broken; cross-links both ways. Both: **v0.6.0**, **33 modules** /
35 `.rs`, `cargo test --locked` **1837 passed = 1828 unit/integration across 39
targets + 9 doc-tests**, 4 ignored, 0 warnings; test-mix table sums to **1 837**
(14 + 69 + 1 633 + 112 + 9; rules 1 633 = 1 502 + 131 owner, audits 112 = 86 +
26); **1150 s**, proved ELF **2 143 080 B**, `a3d6a8fd…`, BuildID
`219f2ba011d7a207`, 855 `proof_wgpu::` symbols (partial reachability F9),
125/125 sums, 34-file proof crate `b8571134…` / main 23 579 B; stage1 **143 s**
(133 wgpu + 4 smoke), smoke ELF 4 099 832 B `b78c22a4…` / `779e7e2d2ed32a54`;
12 GiB VM / 11,000,000 kB. The audit table now has **nine reports** with the
`phase6-review.md` row; the module table has the Naga-style IR group (3);
README describes F1/F2 as found-and-fixed and F3–F10 as documented limits or
audit notes; boundaries updated to the v0.6.0 Naga-style IR subset; old numbers
only as labelled history. `docs/index.html` **85 503 B / 1 077 lines /
`7c87f879…`**: 1837, 1150, 2,143,080, `a3d6a8fd`, `219f2ba0`, 33 modules,
4 099 832 `b78c22a4`, 143 s, 12 GiB; no old current stats; 77 `href`/`src`
refs, 3 local all exist. `docs/screenshot.png` **960 533 B / 1440×2600 /
`adafcfdb…`** recaptured and viewed: **v0.6.0**, **1837**, **1150 s /
2 143 080 B / `a3d6a8fd…`**. `docs/local-rattle-arm64.md` **103 355 B /
1 417 lines / `5936a963…`**: v0.6 record (1150 s, 2 143 080 B, `a3d6a8fd…`,
proof crate `b8571134…` 34 files, 125-line `proof/SHA256SUMS` — 125 entries
verified, 133 files = 125 listed + 8 historical manifests, 12 GiB /
11,000,000 kB, stage1 143 s), history clearly labelled. `docs/demo.md`
45 845 B / 781 / `83aab3a1…`; `ARCHITECTURE.md` 22 109 B / 318 / `36d33cd3…`
(Naga-style IR module map, v0.6); `docs/verification-plan.md` 15 483 B /
`c7b2889a…` (1150 s, 2 143 080 B, `a3d6a8fd…`); `docs/porting-roadmap.md`
12 408 B / `690e5c4e…`; `docs/rattle-port-guide.md` 65 668 B / `ff395248…`;
`docs/upstream-semantics.md` 110 143 B / `50f4f989…`;
`docs/upstream-test-vectors.md` 22 993 B / `5440f17e…`; `Cargo.toml`
**0.6.0** (`ed683bb2…`, 389 B / 15 lines; `Cargo.lock` root version 0.6.0).
At audit close the batch is an **uncommitted working-tree change** (`git log`
ends at v0.5.0 `093bc56`; tags v0.1.0–v0.4.0); the v0.6.0 commit/tag is
expected at release.

Re-audit result: no stale current-release claim and no broken link found; the
v0.6.0 docs match the final post-fix proof, stage1 and test counts. F8 is
closed; the only remaining state item is the commit/tag itself.

---

## 8. Tests, coverage, and the test mix

`cargo test --locked` at first snapshot (pre-fix, without the auditor's
probes): **1804 passed, 0 failed, 4 ignored, 0 warnings** = **1795
unit/integration across 38 `Running` targets + 9 doc-tests** (39 result lines
including `Doc-tests wgpu_rattle`; the 4 ignored are pre-existing doc-tests).
Pre-batch was 1678 = 1671 + 7; the batch added **124 owner tests** (naga_ir 41,
wgsl_lower 16, naga_validate 67) and **2 doc-tests** (`src/naga_ir.rs` line
226, `src/wgsl_lower.rs` line 11; doc-tests now 9 passed + 4 ignored).

The F1/F2 fixes added **7 owner regression tests** (wgsl_lower 16 → 20:
nested/sibling/if-else shadowing + round-trip; naga_validate 67 → 70:
invariant-preservation ×2 + lowered shadowing), and the auditor's probe file
has **26 tests**. Final state: **1837 passed, 0 failed, 4 ignored, 0
warnings** = **1828 unit/integration across 39 `Running` targets + 9
doc-tests** (40 result lines including `Doc-tests wgpu_rattle`). Owner-only =
1811 = 1802 unit/integration (38 targets) + 9 doc-tests; 1837 = 1804 + 3 + 4 +
26. Logs: `/tmp/phase6-cargo-baseline.log` (1804),
`/tmp/phase6-cargo-after-fix.log` (1836, before the last alias probe),
`/tmp/phase6-cargo-final-candidate.log` (1837).

Snapshot of the phase-6 suites (post-fix):

| suite | tests | bytes | lines |
|---|---:|---:|---:|
| `tests/naga_ir_tests.rs` | 41 | 155478 | 3964 |
| `tests/wgsl_lower_tests.rs` | 20 | 101746 | 2840 |
| `tests/naga_validate_tests.rs` | 70 | 321536 | 7399 |
| `tests/phase6_audit.rs` (auditor) | 26 | 91929 | 2252 |
| **new in batch** | **131 owner + 26 audit** | | |

Owner coverage is broad: naga_ir (arena/handles, tables, all constructors,
expression/statement variants, source-stays-Rattle-friendly), wgsl_lower
(real compute and vertex+fragment shaders, constants/overrides/globals,
workgroup size forms, types/layouts, helpers, control flow/pointers,
forward calls, math/texture/atomic/barrier builtins, bindings/interpolation/
invariant, error cases, determinism; post-fix: shadowing names, alias
identities, lowered-module validator round-trip), naga_validate (type rules,
globals, constants/overrides, cycles, handle ordering, exprs, statements,
calls, entry points, stage rules, flags, `ModuleInfo`; post-fix: invariant
preservation, lowered shadowing round-trip). The auditor's 26 probes are
intentionally independent and focused on cross-module behaviour, naga table
comparisons, precedence and malformed-input robustness.

---

## 9. Findings

### F1 — functional: shadowed `let` names → duplicate named expressions → validator rejects valid lowered WGSL

Found ~08:10 CST, reported to the lead immediately (08:11), fixed by the owner
08:18–08:19, re-audited **RESOLVED** (08:20–08:22). Details in §6. Repro shader, root cause
(`wgsl_lower.rs` `add_named`/`add_named_expression` at ~2578 vs
`naga_validate.rs` `DuplicateNamedExpression`), and the shadowing patterns
(nested block, if/else, sibling blocks) are in §6 and in
`tests/phase6_audit.rs`. Severity: valid WGSL → IR that the validator rejects
(medium/high; very common pattern).

### F2 — minor/INFO: `Position { invariant }` canonicalised in `EntryPointInfo` lists

Found at 08:11; `naga_validate.rs` pushed `canonical = Position { invariant:
false }` into `input_builtins`/`output_builtins`; `has_output_builtin(Position{
invariant:true})` was false for an `@invariant` output while the module's
binding carried `invariant: true`. Fixed 08:18:59, re-audited **RESOLVED**
(declare-preserving lists; canonical only for duplicate detection). Details in
§6.

### F3 — INFO/minor: `AtomicResult { comparison: true }` convention differs from naga

naga 31 (`naga-ir-mod.rs` 1905–1925, `naga-valid-mod.rs`
`validate_atomic_compare_exchange_struct`, `naga-valid-function.rs` ~650) defines
the comparison result struct as `{ old_value: T, exchanged: bool }` and
requires `exchanged` to be `BOOL`. This port requires **both** members to have
the atomic's scalar type and names `old_value` / `exchanged`
(`naga_validate.rs` expression typing ~5575 and `validate_atomic_stmt` ~7115):
`{ old_value: u32, exchanged: u32 }` validates, the naga shape
`{ old_value: u32, exchanged: bool }` is rejected with
`InvalidAtomicResultType`, and wrong names are rejected too. Confirmed by
`atomic_compare_exchange_convention_probe`. Since `atomicCompareExchangeWeak`
is not lowered (the semantic layer rejects it and the lowerer documents that
it does not lower it), no lowered module reaches this expression; the
divergence only matters for hand-built IR / naga interop. The `naga_ir` header
says "`old_value` / `exchanged` members, as naga documents", so either align
the shape with naga (`exchanged: bool`) or document the port convention.

### F4 — INFO: `&&`/`||` do not short-circuit RHS calls (documented deviation)

Confirmed by lowering probe: `if (c && side())` yields `Statement::Call` before
the `If` and a `Binary LogicalAnd`. Documented in `wgsl_lower.rs`; WGSL
requires short-circuit evaluation, so this is a semantic-fidelity limitation
(pure RHS operands unaffected).

### F5 — INFO: lowering/IR subset limits (documented)

`switch` unsupported (parser); `atomicCompareExchangeWeak`/`modf`/`frexp`
rejected before lowering (so `LowerErrorKind::UnsupportedBuiltin` is not
reachable via the normal pipeline); only bare-override array lengths; defaulted
overrides fold to constant array sizes; handles only module scope; no `Emit`;
local `let` names flat (§F1). `LowerErrorKind` also has `UnresolvedName`/
`Internal` defensive kinds.

### F6 — INFO: validator is a deliberate naga subset / adaptation

Documented in the header (§5.1): no uniformity, no dominance, no constant
evaluation beyond literal indices, no host-shareable layout re-derivation or
address-space layout typing, no `special_types`, float atomics rejected,
no image atomics/cooperative matrix/ray queries, blend-src structure only
partly checked, overrides more permissive (bool/float, optional default),
storage atomics need the ATOMIC bit, stage rules enforced where naga 31 does
not, override-aware workgroup size where naga 31 is not. Probes did not turn
up an undocumented rule gap in the areas tested; the list is the honest
boundary.

### F7 — INFO: naga_ir data-model subset

41 StorageFormat, 18 BinaryOperator, 79 MathFunction, 8 AtomicFunction, 4
RelationalFunction, 3 UnaryOperator all match naga 31's names; `BuiltIn` is
20 of naga's 50 (WGSL-core subset; mesh/task/ray builtins + stages omitted and
documented). `Emit`, `ValuePointer`, `CooperativeMatrix`, `HitObject`, ray
query expressions/statements omitted (documented). No data-model defect found.

### F8 — INFO: docs/version were v0.5.0 at the first snapshot; v0.6.0 refresh re-audited **RESOLVED**

At the first snapshot `Cargo.toml` was 0.5.0 and docs were the v0.5.0 refresh
(no phase-6 mention in README/index; batch uncommitted) — expected while the
proof was pending. After the proof, the docs were refreshed to v0.6.0
(08:43–08:46), `Cargo.toml`/`Cargo.lock` were bumped to 0.6.0, and the refresh
was re-audited: all stats match the final proof (1837 = 1828 + 9, 33 modules,
1150 s, 2 143 080 B, `a3d6a8fd…`, 125/125, 855 symbols, 143 s, 12 GiB), links
all resolve (README 158, zh 159, zero broken), test-mix sums to 1837, the
audit table has nine reports, F1/F2 are described as fixed and F3–F10 as
notes/limits; old numbers appear only as history. No stale current claim or
broken link found. See §7 for sizes/hashes. The only non-doc state item:
the commit/tag is the lead's next step at audit close.

### F9 — EVIDENCE CAVEAT: proved-ELF reachability is partial (final post-fix ELF)

The proved ELF has 855 distinct `proof_wgpu::` symbols (580 in v0.5.0) —
`naga_validate` 99, `wgsl_lower` 145, `naga_ir` 27 — and the theorem has
34 161 / 7 655 / 91 246 name occurrences for the three modules, but the
qemu smoke executes only a **small success path**: `lower_module` +
`validate_module(default)` on one two-entry-point vertex+fragment module
(`@builtin(vertex_index)` → `@builtin(position) vec4<f32>` returning
`vec4<f32>(0.0)`; a fragment returning `vec4<f32>(1.0)` at `@location(0)`).
No error/rejection path, no constants/overrides/globals, no helpers or calls,
no structs/arrays/matrices, no statement except `Return`, no atomics/images/
barriers, no flags/capability gating and no stage-rule violations are
executed. This is the same shape as phase-5 F2. See §10.3 for details.

### F10 — INFO: audit scope

Independent reviewer; no src edits (only `docs/phase6-review.md` and
`tests/phase6_audit.rs`); WGSL-spec + naga-31-source based, no running naga
oracle (naga crate not built); probes are targeted, not exhaustive; owner
suites are broad but were not modified. Where a probe's first expectation was
wrong (e.g. `&&` is `LogicalAnd`, not `And`; a value-returning vertex must
return a value; a `ReadWrite` storage global carries ATOMIC) it was corrected
against the code/docs/spec — those were probe-author mistakes, not port
defects.

---

## 10. Rattle evidence (phase 6)

All accepted evidence is from the **post-fix** `src/` `08cf9918…` (F1/F2 fixed)
and the unchanged smoke source `0b10e549…`. The pre-fix stage1 (136 s, smoke
4 090 016 B `a19f9d6f…`, BuildID `23b517d2…`) and the pre-fix proof run
started 08:08:20 were **superseded** (the proof was killed after the fixes
landed; nothing from it is used). Logs: `/private/tmp/rattle-build-phase6b.log`,
`/private/tmp/rattle-prove-phase6b.out`.

### 10.1 Stage 1 — final (native arm64 stage1: interface + object + link, smoke)

Built 08:21:46–08:24:09 CST. **143 s total** per `build/rattle-arm64/summary.txt`:
7 library interfaces + 7 library objects cached (0 s); `wgpu` 14 + 52 + 14 + 53 =
**133 s**; smoke 0 + 2 + 2 = **4 s**; the remaining ~6 s is copying artifacts
and logs. `src/` = `08cf9918…`, smoke source tree = `0b10e549…` (unchanged).

* `build/rattle-arm64/SHA256SUMS`: **31/31 OK** (auditor ran `shasum -c`).
* smoke ELF `build/rattle-arm64/wgpu_rattle_smoke.elf`: **4 099 832 B**,
  SHA-256 `b78c22a437da6a23b50b0384246797138cd01794c7b23e78f9958ce99b89bb28`,
  BuildID `779e7e2d2ed32a54` (x86-64 static-pie).
* **auditor ran it under qemu** (`scripts/rattle-arm64/run-linux.sh
  build/rattle-arm64/wgpu_rattle_smoke.elf`, 08:25 CST): `exit code 0`
  (`qemu-x86_64 version 11.0.5`, VM aarch64 Alpine 3.24.4).
* smoke ELF symbols (`nm -C`, new modules): `wgsl_lower` 445,
  `naga_validate` 382, `naga_ir` 297; `wgsl_semantics` 574, `wgsl_parser` 207,
  `wgsl_interface` 145, `wgsl_const_eval` 398; `wgsl_lower::lower_module` and
  `naga_validate::validate_module` are present.
* Stage 1 accepted the new modules, both `--tests` bodies, and the extended
  smoke main (now calls `lower_module` and `validate_module`).

### 10.2 `--proved` run — final (post-fix)

* Started 08:24:15 CST (date `2026-12-20T00:24:15Z`), finished 08:43:25;
  `rattle-run --proved --build-only --threads 2`: **exit 0 in 1150 s**.
  VM 4 CPUs / 12 GiB, guest MemTotal **12 231 984 kB**, preflight
  ≥ 11,000,000 kB OK. Log ends `RATTLE PROOF OK` / `EXIT=0`.
* proof crate: **34 `.rs` files** (33 modules + `main.rs` 23 579 B), tree
  **`b8571134ae71ace20c72ae7616def51252af6af7f4eedf65a7e06ae607226210`**;
  from `src/` `08cf9918…` + smoke tree `0b10e549…`. The auditor regenerated
  the crate from `src/` + smoke main into `/tmp/auditor-p6-regen` and got the
  same tree hash with `diff -rq` clean (byte-identical; main 23,579 B).
* proved ELF `build/rattle-arm64/proof/proof_wgpu.bin`: **2 143 080 B**,
  SHA-256 **`a3d6a8fd7cccc84856b9c9d85248c9d27181fbcf1b360b15ec3e12dda805607c`**,
  BuildID **`219f2ba011d7a207`** (x86-64 static-pie); **auditor ran it under
  qemu → exit 0** (08:43 CST).
* `build/rattle-arm64/proof/SHA256SUMS`: **125 entries, 125/125 OK** (`133`
  files = 125 listed + 8 historical `SHA256SUMS` manifests incl
  `phase-5/SHA256SUMS`).
* guest artifacts (sha256 read on the VM):
  `proof_wgpu.rtb` 6 102 714 B `2893374bc9cdf0f0480ad74a3d8aa8dc98ac4ef22ba06615a171148d9ee3b0cb`;
  `proof_wgpu.rtg` 1 736 455 B `5db62490ed855829309b119aaf64bf9bafd5e70733e196e54064c7f7eeeb8383`;
  `proof_wgpu.theorem` **273 766 506 B** `3ce6b2701588790b2353a9e8c67e7f5edc6ee54bfa42673a44e93d1f696bfe44`;
  `proof_wgpu.verdict` 2 143 080 B **== `proof_wgpu.bin`** (`a3d6a8fd…`).
* theorem name counts (`grep -o` on `proof_wgpu.theorem`; theorem names use
  `module-name-…` hyphens, not `::`): `naga_validate-` **34 161**,
  `wgsl_lower-` **7 655**, `naga_ir-` **91 246**; `validate_module` 111,
  `lower_module` 103, `validate_type_arena` 1, `validate_function_body` 22,
  `validate_entry_point_io` 16, `wgsl_lower-impl-Lowerer` 664,
  `wgsl_lower-FnState` 322, `wgsl_lower-impl-ExprCtx` 26,
  `naga_validate-impl-ExprEnv` 35, `naga_ir-Module` 954,
  `naga_ir-TypeInner` 1 319.
* proved-ELF symbol counts: **855 distinct `proof_wgpu::` symbols** (857 `nm`
  lines; 580 in v0.5.0): `naga_validate` 99, `wgsl_lower` 145, `naga_ir` 27
  (new, 271); `wgsl_semantics` 179 (177), `wgsl_parser` 72, `wgsl_interface`
  46, `wgsl_const_eval` 128 (124). Present as symbols: `validate_module`,
  `validate_type_arena`, `validate_type_at`, `validate_global_expressions`,
  `validate_constants`, `validate_overrides`, `validate_global_variables`,
  `validate_function_signature`, `validate_function_body`, `validate_block`,
  `validate_entry_points`, `validate_entry_point_io`, `validate_varying`,
  `validate_atomic_stmt`, `validate_call_stmt`, `validate_image_store_stmt`,
  `validate_workgroup_uniform_load_stmt`, `check_initializer_cycles`,
  `check_call_graph_cycles`, `resolve_expression`, `expression_kind`,
  `check_expression_operands`, `builtin_allowed`, `builtin_type_matches`,
  `image_facts`, `lower_module`, `lower_stmt`, `lower_value`,
  `lower_block_into`, `lower_type_with_ast`, `lower_struct`,
  `lower_global_initializers`, `lower_local_let`, `lower_local_var`,
  `lower_entry_points`, `unique_named_name`, `add_named`, and monomorphised
  `impl-Lowerer-*::lower_expr_core/lower_binary_expr/lower_texture_expr/
  lower_atomic_expr/lower_for_stmt/lower_loop_stmt/lower_while_stmt/...`.
  Not standalone symbols (inlined or monomorphised into the callers):
  `validate_expression_typing`, `validate_entry_point`, `validate_statement`
  (the per-expression/per-statement rules live in `validate_function_body` /
  `validate_block` / `validate_*_stmt` / `impl-ExprEnv` / `resolve_expression`
  / `impl-Lowerer-*` methods).

### 10.3 Reachability of the new code in the proved ELF — **partial** (F9)

The smoke's new block (`tools/rattle-smoke/src/main.rs` ~633–651) calls:
`parse_module` + `check_module` on a vertex+fragment source, then
`lower_module(&module, &program)` and
`validate_module(&ir_module, &ValidationOptions::default())` (success expected;
returns 121/122 on failure). The source is:

```wgsl
@vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
```

**Executed under qemu:** entry-point lowering for two entries (f32/u32/vec4
types, `@builtin(vertex_index)`, `@builtin(position)`, `@location(0)`
bindings, `vec4<f32>(literal)` constructor, `Return`), and the validator's
success path over that module (type arena, empty global/constant/override/
global-variable arenas, signatures, two bodies, call graph, entry-point IO and
builtin checks, `ModuleInfo` construction), plus the smoke's own usage checks.

**Theorem-only, not executed by the smoke:** every rejection/error path of the
validator (all 132 error kinds; F1/F2 regression inputs; precedence tests);
constants/overrides and their initializer/cycle rules; global variables;
helpers/calls/recursion; structs/arrays/matrices; all statements except
`Return` (if/loop/switch/store/atomic/barrier/`workgroupUniformLoad`/
`imageStore`); all expressions except the literal/splat/compose/`Return`
path; textures/samplers; workgroup-size overrides and limits; capability
gating; flags; stage rules; `ModuleInfo` inspection. Likewise only a tiny part
of the lowerer runs (no local `let`/`var`, loops, operators, calls, swizzles,
atomics, textures, override expressions...). The data model's 41-entry
`StorageFormat` table etc. is theorem-level names only.

This is the same shape as phase-5 F2: the proved ELF has 855 `proof_wgpu::`
symbols covering the new layer and the theorem has 34 161 / 7 655 / 91 246
name occurrences for the three new modules, but the qemu smoke executes a
small success path. **The Rattle verdict covers memory safety of the proven
crate, not functional correctness of the validator/lowerer; the 26 audit
probes + 131 owner tests are the evidence for behaviour.**

---

## 11. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH="$HOME/.cargo/bin:$PATH"

# 1. full suite: 1837 = 1828 unit/integration + 9 doc-tests (39 targets), 0 warnings
cargo test --locked

# 2. auditor probes (26)
cargo test --locked --test phase6_audit

# 3. stage 1 (final, post-fix: 143 s) and its sums
sh scripts/rattle-arm64/build.sh
(cd build/rattle-arm64 && shasum -a 256 -c SHA256SUMS)
scripts/rattle-arm64/run-linux.sh build/rattle-arm64/wgpu_rattle_smoke.elf

# 4. proof (VM 4 CPU / 12 GiB, preflight 11,000,000 kB; final: 1150 s)
scripts/rattle-arm64/prove.sh --proved --threads 2
(cd build/rattle-arm64/proof && shasum -a 256 -c SHA256SUMS)
scripts/rattle-arm64/run-linux.sh build/rattle-arm64/proof/proof_wgpu.bin
```

Useful paths: `build/rattle-arm64/{summary.txt,SHA256SUMS}`,
`build/rattle-arm64/proof/{proof-summary.txt,SHA256SUMS}`; logs
`/private/tmp/rattle-build-phase6b.log`, `/private/tmp/rattle-prove-phase6b.out`,
`run-logs/`; `src/` tree `08cf9918…`; proof crate
`/Users/xiaojun/rattle/local/proof-wgpu` (34 files, `b8571134…`, `main.rs`
23 579 B). Auditor logs: `/tmp/phase6-cargo-baseline.log` (1804, pre-fix),
`/tmp/phase6-cargo-final-candidate.log` (1837), `/tmp/auditor-p6-regen` (proof
crate regeneration), `/tmp/auditor-p6-validate-syms.txt`,
`/tmp/auditor-p6-lower-syms.txt`.

---

## 12. Unverified / residual risk

* No differential against naga (no built naga oracle); naga comparison is by
  source inspection + table extraction only.
* No GPU/WGSL emission backend: the IR is a validated data model, not an
  executed shader. No lowerer→backend round-trip exists yet.
* The audit is a sample: 26 independent probes + 131 owner tests + review of
  rules — not a proof; untested corners remain (e.g. obscure image query/
  gather combinations, `binding_array` details, blend-src combinations,
  per-stage builtin matrices beyond the probed ones, deep switch/loop corner
  cases — `switch` is not lowered at all).
* `&&`/`||` non-short-circuit (F4), the `AtomicResult` comparison convention
  (F3) and F1's shadowing/alias class are semantic/IR fidelity issues to keep
  visible in the docs/boundaries.
* Proof reachability is **partial** (§10.3): theorem-level evidence names
  many validator/lowerer functions and the ELF has 855 `proof_wgpu::` symbols,
  but smoke calls only `lower_module` + `validate_module` on one small
  vertex+fragment module (success path).
* The batch is uncommitted at audit close; the v0.6.0 commit/tag is the lead's
  next step. Final docs state (v0.6.0) was re-audited (§7, F8).
