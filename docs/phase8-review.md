# Phase-8 independent audit — v0.7.0: WGSL `switch` / `case` / `default` end-to-end

Auditor: independent reviewer (`auditor`), 2026-12-20 17:30–18:00 CST. The
auditor did not write `src/`; this report and `tests/phase8_audit.rs` are the
only files written by the auditor (plus the release-version update of
`tests/phase7_audit.rs`, see §7). Task: `task-77`.

**Batch:** WGSL `switch` / `case` / `default` implemented end-to-end — parser
(new AST `StatementKind::Switch { selector, cases }`, `SwitchCase`,
`SwitchSelector`), semantic checking (selector/case types, const selectors,
duplicates, exactly one `default`, break/continue/return), lowering to the
Naga-style IR `Statement::Switch` / `SwitchValue` (multi-selector expansion,
`default` in selector lists, constant folding), and emission/round-trip
(`switch (…) { case …: { … } default: { … } }`, clause-local temporaries).
Version: **0.7.0** (VERSION/Cargo/Cargo.lock); docs/versioning.md, ARCHITECTURE
and roadmap refreshed; READMEs/index/local-rattle refreshed after the proof
(§7). The previous release was v0.6.1 (commit `e8a34aa`); tags v0.1.0–v0.6.1
exist, v0.7.0 is the release step at the end.

**Verdict:** the switch implementation passed every independent probe: parser
forms/spans/errors, all semantic accept/reject rules, lowering shape, emit
text, round-trip stability and capture/flush ordering, and pipeline stages.
**No functional defect was found in the switch feature**, and no defect in the
version bump; the only defects found in the batch were four stale
current-release `0.6.1` strings in the refreshed READMEs (F6 — fixed and
re-verified). The findings below are INFO notes (documented subset
approximations, canonicalisation and audit-scope/evidence caveats): F1
mini-evaluator limits for case selectors; F2 override-default approximation;
F3 conservative return analysis; F4 canonicalising multi-selector expansion;
F5 emitter literal spelling change; F6 version/docs state; F7 evidence
reachability; F8 audit scope. Final state after the docs refresh:
**cargo test --locked = 1927 passed, 0 failed, 4 ignored, 0 warnings** =
**1917 unit/integration across 43 `Running` targets + 10 doc-tests** (owner-only
1915 = 1905 + 10 across 42; 12 auditor probes).

---

## 1. Snapshot (final)

| file | bytes | lines | SHA-256 (first 16) |
|---|---|---|---|
| `src/wgsl_parser.rs` (switch) | 111613 | 3126 | `5e189f7d81e26190` |
| `src/wgsl_semantics.rs` (switch) | 449485 | 11807 | `4f2cbb1d1e8ae609` |
| `src/wgsl_lower.rs` (switch) | 286085 | 7762 | `8a971437c6f6d564` |
| `src/wgsl_emit.rs` (switch) | 188283 | 5112 | `4530ae89c51362fa` |
| `src/wgsl_pipeline.rs` (unchanged) | 14194 | 406 | `45bdaef70fc72f8f` |
| `src/lib.rs` (unchanged) | 2535 | 76 | `3d0797f422431b38` |
| `tests/wgsl_parser_tests.rs` | 113900 | 3005 | `3eca54044bd2f6a4` |
| `tests/wgsl_semantics_tests.rs` | 126426 | 3164 | `cbab679233a81513` |
| `tests/wgsl_lower_tests.rs` | 109058 | 3093 | `0268a304bbbcfbe6` |
| `tests/wgsl_emit_tests.rs` | 64636 | 1904 | `aec24759d390e87f` |
| `tests/wgsl_pipeline_tests.rs` | 22852 | 576 | `f67c4d8d1e4e4d48` |
| `tests/phase4_audit.rs` (owner-updated switch probe) | 89325 | 2360 | `5cd515cb3842fc69` |
| `tests/phase7_audit.rs` (version probe → 0.7.0) | 43357 | 965 | `67ce9d60ef5e653b` |
| `tests/phase8_audit.rs` (new, auditor) | 47512 | 809 | `ed8adb02cc998253` |
| `VERSION` | 6 | 1 | `967d9afb10134666` |
| `Cargo.toml` (0.7.0) | 389 | 15 | `543960240c898fd1` |
| `Cargo.lock` (root 0.7.0) | 7951 | 296 | `2f4fcd6f7dcc2355` |
| `src/` tree (37 `.rs` = 35 modules + `lib.rs` + `tests.rs`) | — | — | `7ed15807ea6c7858…` |
| `tests/` tree | — | — | `32eda70d5d33321e…` |
| `tools/rattle-smoke/src` tree (main 22 142 B / 682 lines) | — | — | `efd5bcbc69477947…` |

`src/` is still 37 `.rs` files (35 modules + `lib.rs` + `tests.rs`); the switch
batch changed four modules (`wgsl_parser`, `wgsl_semantics`, `wgsl_lower`,
`wgsl_emit`) and no public module list. Suite sizes: parser 67, semantics 74,
lower 24, emit 35, pipeline 18 (v0.6.1: 63 / 71 / 20 / 30 / 14 → +20 switch
tests). `tests/phase4_audit.rs` had an obsolete "`switch` is an unsupported
construct" assertion replaced by a real switch-AST probe when the feature
landed (the owner updated it; reviewed — it is a legitimate replacement, not a
weakening; the audit's other phase-4 expectations are untouched).
`tests/phase7_audit.rs`'s `version_discipline_probe` was re-pointed from
0.6.1 to 0.7.0 by the auditor (documented in §7) so the suite is green.

Final docs snapshot (after the 17:57 fixes; §7): `README.md` 111 943 B / 538
lines / `8566f6d8…`, `README.zh-CN.md` 101 096 / 537 / `95519e81…`,
`docs/index.html` 97 947 / 1 168 / `7c6da64c…`, `docs/local-rattle-arm64.md`
110 537 / 1 485 / `434eff3d…`, `docs/screenshot.png` 1 381 451 B (1440×2600) /
`759fee6f…`, `docs/demo.md` 52 153 / 840 / `75adc56e…`,
`docs/verification-plan.md` 15 529 / 271 / `24ae0fdc…`, `docs/versioning.md`
2 093 / 38 / `a7b9cee6…`, `ARCHITECTURE.md` 23 236 / 330 / `825afbe5…`,
`docs/porting-roadmap.md` 12 736 / 228 / `1eec6be8…`.

---

## 2. Scope and method

1. Read the parser/semantics/lower/emit switch documentation and public AST
   types; inspected the switch implementation in each module (and the diff
   relative to v0.6.1 for shared-code regressions).
2. Wrote **12 independent probes** in `tests/phase8_audit.rs`: parser forms,
   spans & syntax errors; semantic valid forms (26) and error rules (29 + 6
   control-flow + span checks); lowering IR shape (multi-selector expansion,
   default order, type concretisation, value folding, validator acceptance);
   round-trip stability (24 shaders + 7 clause-construct + 6 numeric-edge
   cases), emit text, clause-local temp flushing and captured-load ordering,
   and pipeline stage attribution.
3. Reviewed the interaction with pre-existing features (loops, continuing,
   break/continue/return/discard, function calls, atomics/textures, scoped
   `let`/`var`/`const`, overrides, emission flushing).
4. Ran `cargo test --locked`, verified the fresh stage1 and `--proved`
   artifacts once complete (§9), and re-audited the v0.7.0 docs refresh (§7).
5. Looked for valid WGSL switch programs that are rejected, invalid WGSL that
   is accepted, wrong IR values, unstable/unparsable emission, or wrong
   control-flow targets. None was found.

**Out of scope:** no differential against naga/Tint; no GPU execution; no
exhaustive grammar fuzzing; the pre-existing non-switch behaviour was only
regression-checked through the full suite and spot probes. See §11.

---

## 3. Parser — `switch` grammar, AST, spans, errors

**Implemented (probe `switch_parser_forms_probe`):** the statement is
`switch <expr> { <clause>+ }` with `case <expr>,(...)[,][:] <block>` and
`default[:] <block>` (colon after the selector list / `default` optional),
optional trailing comma, `default` as one of several selectors
(`case 1, default:`), `default`-alone (`case default:` accepted too), clauses
in any order (default first/middle), nested switches, parenthesised selector
expressions and selector calls (`switch (x + 1)`, `switch g()`), constant
selector expressions (`C`, `1 + 2`, `0x10`). AST: `StatementKind::Switch {
selector, cases }`, `SwitchCase { selectors, body, span }`,
`SwitchSelector::Expr(Expr) | Default(Span)` — selector order is preserved
literally and each clause keeps its `Span`. Verified span text: the switch
statement covers `switch x { … }`, clause spans cover `case 1, 2: { y; }` and
`default: { }`, selector spans cover the selector expression.

**Syntax errors (probe `switch_parser_errors_probe`, 8 forms):** empty switch
(`at least one case/default clause`), missing `{`, `case` without a compound
body, empty selector list (`case :`), missing selector expression, missing
comma (`case 1 2`), unterminated switch (EOF), and switch used as an
expression — all `ParseError` with a message and a span within the source
(EOF error has an empty span at end, all others point at the offending
token). `default` twice in one selector list is accepted by the parser and
rejected semantically (§4), as are duplicate values.

No parser defect found. Note: the previous phase-4 audit's
`switch → UnsupportedConstruct` expectation is obsolete and was legitimately
replaced by the owner with a switch-AST assertion (re-reviewed).

---

## 4. Semantics — selector/case types, defaults, duplicates, control flow

### 4.1 Rules verified as accepted (probe `switch_semantics_valid_forms_probe`, 26 forms)

* Selector `i32` or `u32`; all-abstract selectors become `i32`; an abstract
  selector with concrete case selectors is concretised to the case type (e.g.
  `switch 1 { case 1u: … }` → `u32`); abstract case selectors are concretised
  to the selector's concrete type (`switch x:u32 { case 1: … }`).
* `default` first / middle / last, `default` in a selector list at any
  position (`case 0, default, 1:`, `case default, 1:`), only-default switches,
  `default`-only selector list.
* Const-expression selectors: module/local `const`, arithmetic, shifts,
  bitwise, casts, `i32::MIN`, `u32::MAX`, hex, unary minus; local `const`
  shadowing a module const resolves to the local value (emitted literal is
  `2i`); forward references to later module consts; override with a default
  (approximation, F2).
* Clauses are separate scopes: `let`/`var` declared in one clause are not
  visible in another (the leak attempts fail with `UnknownIdentifier`);
  same-named `let` in different clauses is fine (and round-trips, §5).
* Control flow: `break` in a switch clause (trailing or not) exits the switch;
  `break` in a nested loop inside a clause targets that loop; `continue` in a
  switch inside a loop targets the loop; `switch` inside a `continuing` block
  is allowed, and `break` inside its clauses is allowed (exits the switch);
  `continue`/`return` inside a switch in a continuing block are rejected
  (`InvalidContinue` / `ReturnInContinuing`); `break` directly in continuing
  is `InvalidBreak`; `switch` in a loop with `break`/`continue`; `discard`
  inside a fragment switch clause; `const_assert` inside a clause.
* Return analysis: `switch` counts as always-returning only when it has a
  `default` and **every** clause body always returns
  (`fn f(x:i32)->i32 { switch x { case 0: { return 1; } default: { return 2; } } }`
  OK; `default` first or `default` inside a selector list also OK;
  `if/else` both returning inside a clause OK; `loop { return 1; }` OK).
  A switch with a `break` clause, an empty clause or a clause falling off the
  end does not count as returning (`MissingReturn` unless a later `return`).

### 4.2 Rules verified as rejected (probe `switch_semantics_error_rules_probe`, 29 + 6)

| rule | error kind |
|---|---|
| selector f32 / bool / vec2<i32> / f16 / i64 | `InvalidSwitchSelector` |
| case type mismatch (`1u` with i32 selector), non-integer case (bool/f32/vec) | `InvalidSwitchCase` |
| case abstract value out of range (u32 `-1`, i32 `2147483648`, abstract selector `2147483648`) | `LiteralOutOfRange` |
| non-const case selector (parameter) | `NonConstExpression` |
| duplicate value, same list / across clauses / abstract-vs-concrete (`1u`+`1`) | `DuplicateSwitchCase` |
| no default | `MissingSwitchDefault` |
| second default, across clauses or within one list | `DuplicateSwitchDefault` |
| case const-eval division by zero / negative shift | `InvalidConstantExpression` |
| `continue` in switch outside any loop | `ContinueOutsideLoop` |
| `continue` in switch inside continuing; `return` likewise | `InvalidContinue` / `ReturnInContinuing` |
| `break` directly in continuing | `InvalidBreak` |
| one clause returns, others don't; breaker clause; nested switch break only | `MissingReturn` |
| `@must_use` result discarded inside a clause (`sin(1.0);`) | `MustUseResult` |

Error spans point at the offending construct (second duplicate selector `1`,
selector `x`, mismatch `1u`, `default` token, `continue;`, `return;`; missing
default spans the whole `switch … { … }`). `override O: i32 = 2; switch x {
case O: … }` is accepted as a case selector because overrides with defaults
are approximated by their defaults throughout this semantic layer (F2).

### 4.3 Concretisation/const-eval consistency

22 case-selector expressions were compared between the semantic
mini-evaluator and lowering: arithmetic precedence, shifts, division/modulo
(sign), casts (`i32(3.9)`, `i32(-3.9)`), `~0`, `-(1 + 1)`, const chains,
`V.x` swizzle, hex, out-of-range (`LiteralOutOfRange`), div-by-zero /
invalid shift (`InvalidConstantExpression`), mixed types (`InvalidSwitchCase`)
— all agreed with the lowering's `wgsl_const_eval` results (IR values in §5).
Two documented mini-evaluator limits stay visible (F1): `case A[1]:` (const
array indexing) and `case bitcast<i32>(2u):` are rejected by semantics with
`InvalidSwitchCase` even though they are valid const-expressions in WGSL.

No semantic defect found.

---

## 5. Lowering — Naga-style `Statement::Switch` / `SwitchValue`

Probe `switch_lowering_ir_probe` inspects the IR and validates it
(`naga_validate::validate_module(default)` = Ok in all cases):

* basic `switch x { case 1: {x=5;} default: {x=6;} }` → one `Statement::Switch`
  with 2 `SwitchCase`s: `I32(1)` then `Default`, each `fall_through=false`,
  body length 1.
* **multi-selector** `case 1, 2: {x=5;}` → **one case per selector**
  (`I32(1)`, `I32(2)`) each with its own cloned body (length 1); `default`
  follows. `case 1, default:` → `I32(1)`, `Default`; `case default, 1:` →
  `Default`, `I32(1)` (selector order preserved).
* source order of `default` is preserved (default-first / default-middle stay
  in that order in the IR; the validator does not require default last).
* types: u32 selector → `U32(0)`, `U32(2)` values; abstract case selectors in
  a u32 switch → `U32`; all-abstract switch → `I32`; abstract selector with
  u32 cases → `U32`; `i32::MIN`, `-1`, `u32::MAX` preserved exactly.
* const folding: `6 / 2` → 3, `1 << 2` → 4, `-7 + 2` → -5, hex → decimal;
  override default (2) and local `const` (2) become literal case values;
  module/local const chains (4) resolve.
* clauses keep the lowered statements (`break`, `continue`, calls, stores,
  nested `Switch`, …); switch inside `loop`/`continuing` retains its IR shape.
* the validator accepts all lowered modules (default options) and in
  particular allows `break` inside switch clause bodies and switches nested in
  continuing blocks.

No lowering defect found. Handle/body cloning for multi-selector clauses was
also checked through emission (§6: calls are duplicated per case, not shared).

---

## 6. Emit and round-trip

### 6.1 Round-trip stability (probe `switch_roundtrip_stability_probe`, 24 shaders + 7 clause constructs + 6 numeric edges)

For every shader: `roundtrip_wgsl` succeeds; first and second emission are
**textually identical**; entry-point shape (names/stages/workgroup sizes/
argument counts/result presence) and the **IR switch summary** (clause count,
each `I32/U32/Default` value, `fall_through`, body length, nested switches)
are unchanged; a third emission equals the second (fixed point).

Covered: basic; u32 with multi-selector; default first/middle/in-list;
trailing break; nested switch; switch in loop (`continue`/`break`);
switch in continuing (both body and continuing); selector call
(`switch (g() + 1)`); clause-local temporaries; shared values; per-clause
calls; non-void returns; `discard`; shadowed `let`; abstract selector/cases;
`u32` + abstract cases; `i32::MIN`; `u32::MAX`/`0x80000000u`; only-default;
local-const / override-default selectors; atomics, barriers,
`workgroupUniformLoad`, `textureSample`, `textureStore`, global stores and
`dpdx` inside clauses; numeric edge cases (`4294967295`/`0xffffffff` abstract,
`(-2147483648)`, `-2147483648 + 0`, `1u << 31u`, `-2147483648 / 2`).

### 6.2 Emitted text (probe `switch_emit_text_probe`)

* `switch (<selector temp>) {\n  case 1i:\n  {\n    …\n  }\n  default:\n  {\n …`,
  clause bodies are brace blocks; selector is materialised as a temp when it
  is a load/access (or inlined when it is a leaf).
* u32 values: `case 0u:`; i32 values: `case 1i:`; `i32::MIN`:
  `case -2147483648:` (the value-faithful abstract spelling, stable and
  re-parsed as i32::MIN); negative values `case -1i:`.
* default order preserved (`default:` before `case 7i:` when the source had
  it first).
* multi-selector clauses are split into single-selector clauses
  (`case 1i: {…} case 2i: {…}`); no `fallthrough` word is invented
  (`fall_through=true` hand-built IR would be `UnsupportedStatement`, as
  before); default-in-list is split similarly.
* const / override / local-const selectors are folded to literals in the
  emitted text (the source names disappear); trailing `break;` is preserved.

### 6.3 Clause-local temporaries and capture ordering (probe `switch_flush_and_capture_probe`)

The new `flush_before_switch` logic was stress-tested:

* a multi-selector clause body with calls is duplicated per case: `g()` calls
  appear inside `case 0u` and again inside `case 1u`, none before the switch
  and none in the default clause;
* a `let k = bump();` **call statement** before the switch stays before the
  switch and runs unconditionally even when only one clause uses `k`;
* a `let k = y;` load of a mutable local captured before the switch remains
  **before** the write `y = 9` in the emitted text — even when it is emitted
  inside the clause (selector is an argument alias), so the captured value is
  the old one; otherwise it is hoisted before the switch;
* a value used in more than one clause (incl. the selector's own `let`) is
  hoisted before the switch; selector-only and after-switch uses too;
* a per-clause `let` that is not shared stays inside its clause (no call is
  hoisted before the switch);
* nested-switch shared selector values, multi-selector shared calls, and
  clause-local temps all round-trip stably.

No emission or round-trip defect found. (The multi-selector expansion is a
canonicalising transformation of the *source* text, not an instability: the
first emitted text is already expanded and is a fixed point — F4.)

### 6.4 Pipeline (probe `switch_pipeline_probe`)

`compile_wgsl` on a 4-case u32 switch produces one entry point, a valid
`ModuleInfo`, emitted `switch (…)`, `switch_summary` = one Switch with 4 cases
(`u32(0)`, `u32(1)`, `u32(2)`, `default`), `roundtrip_wgsl` stable and
identical to the first emission. A syntax error inside a switch → `Parse`
stage with a span; a duplicate case → `Semantics` stage with a span and a
`duplicate` message. The old `switch → UnsupportedConstruct` parse error is
gone.

---

## 7. Version discipline and docs (v0.7.0)

* **`VERSION` = `0.7.0`** (6 B, `967d9afb…`), `Cargo.toml` `version = "0.7.0"`
  (`54396024…`), `Cargo.lock` root `wgpu-rattle` entry `0.7.0` (`2f4fcd6f…`) —
  all agree (probe `version_discipline_070_probe`).
* `docs/versioning.md` refreshed to the new minor series: the MINOR example is
  `0.6.0 → 0.7.0`, and "Current series" now lists `v0.7.0` — WGSL `switch` /
  `case` / `default` support end-to-end (new functional language surface).
* **Tags:** `v0.1.0 … v0.6.1` (seven) exist; `v0.6.1` is commit `e8a34aa`.
  **`v0.7.0` is not tagged yet** — expected: the v0.7.0 commit/tag is the
  release step after this audit. `git log` ends at `e8a34aa`; the v0.7.0 batch
  is an uncommitted working tree (19 entries: 4 src modules, 5 owner test
  suites, phase4/phase7 audit updates, smoke main, VERSION/Cargo, docs).
* `tests/phase7_audit.rs` `version_discipline_probe` originally required
  `VERSION`/Cargo/Cargo.lock = `0.6.1` (written for the phase-7 release). As
  the release is now 0.7.0 the **auditor re-pointed that probe to 0.7.0**
  (VERSION/Cargo/Cargo.lock; the policy invariants are unchanged and the
  batch-specific 0.7.0 docs checks live in `phase8_audit`). No other phase-7
  probe needed a switch-related change (the phase-7 suite never assumed
  `switch` was unsupported; the obsolete phase-4 assertion was owner-updated,
  §3).
* `tests/phase4_audit.rs` update reviewed: the old
  `parse_module("fn f() { switch (x) { default { } } }") → UnsupportedConstruct`
  assertion is replaced by a parse-and-inspect probe for `StatementKind::Switch`
  (selector ident, 2 cases, first case 2 selectors, default selected, body
  statement counts). Legitimate: the construct is now supported.

### 7.1 Refreshed docs snapshot (final, 17:57 fixes applied)

| document | bytes | lines | SHA-256 (first 16) |
|---|---:|---:|---|
| `README.md` | 111943 | 538 | `8566f6d873df26b7` |
| `README.zh-CN.md` | 101096 | 537 | `95519e818f483b4e` |
| `docs/index.html` | 97947 | 1168 | `7c6da64c362ca0ca` |
| `docs/local-rattle-arm64.md` | 110537 | 1485 | `434eff3d1756cbe8` |
| `docs/screenshot.png` (1440×2600) | 1381451 | — | `759fee6f801170de` |
| `docs/demo.md` | 52153 | 840 | `75adc56e1a1964c3` |
| `docs/verification-plan.md` | 15529 | 271 | `24ae0fdc8cc3f9dc` |
| `docs/versioning.md` | 2093 | 38 | `a7b9cee669914c03` |
| `ARCHITECTURE.md` | 23236 | 330 | `825afbe5098c395d` |
| `docs/porting-roadmap.md` | 12736 | 228 | `1eec6be80776bb12` |

All refreshed between 17:37 (`versioning.md`/`ARCHITECTURE`/roadmap) and 17:56
(READMEs/index/local-rattle/demo/screenshot); the four stale current-release
strings and a proof-README wording nit found by this audit were fixed at
17:57:52 (F6). v0.6.1 → v0.7.0
snapshot deltas: README 104 384 → 111 943 B, zh 93 999 → 101 096, index
95 496 → 97 947, local-rattle 107 003 → 110 537, screenshot 1 371 787 →
1 381 451, demo 52 147 → 52 153, versioning.md 1 941 → 2 093,
ARCHITECTURE 22 882 → 23 236, verification-plan 15 516 → 15 529.

### 7.2 Version/discipline content audit

* Headline and current-version text say **v0.7.0** in every refreshed doc
  (`README.md` 9/36/74/131…, `README.zh-CN.md` 9/36, `docs/index.html` 66/84/
  619/621/657, `docs/demo.md` 31/35, `docs/verification-plan.md` 8,
  `ARCHITECTURE.md` 295, `docs/porting-roadmap.md` 69/119, local-rattle), and
  v0.6.1 appears only as history (release history, "v0.6.1 emitted…" scope,
  proof archive comparisons).
* **Stale switch claims are gone.** Searching README/zh/index/local-rattle/
  verification-plan/demo/ARCHITECTURE/roadmap for "switch … not
  re-parseable / unsupported / not supported" finds nothing; the old phase-7
  boundary ("`switch` emitted but not re-parseable") is replaced by "`switch`
  itself became end-to-end in v0.7.0" and the v0.7.0 switch narrative
  (parser AST → semantics → IR `Statement::Switch` → emitter/round-trip,
  clause-local temp flushing, `switch` in the capability matrix ✅, F1–F8
  note, reachability F7, `switch` corners in the adaptations list).
* `docs/versioning.md`: MINOR example `0.6.0 → 0.7.0`, PATCH example kept,
  "Current series" lists v0.7.0 (WGSL `switch`/`case`/`default` end-to-end,
  new functional language surface); VERSION/Cargo/Cargo.lock agree.
* **Counts cross-checked against the actual cargo log** (not just read): the
  README test-mix table's per-target counts were compared with the per-suite
  test results from the final run — all 26 rules targets and all 11 audit
  targets match exactly; subtotals 14 + 69 + 1 697 + 137 + 10 = **1 927**;
  totals say 43 targets + 10 doc-tests; switch suites 67 / 74 / 24 / 35 / 18;
  35 modules / 37 `.rs`; 12 probes; 20 new owner switch tests; 4 ignored
  doc-tests; history correctly keeps 1 895 for v0.6.1. `tests/` is 42
  integration files = 43 targets with `src/tests.rs`. Both READMEs agree.
* **Evidence numbers agree with the auditor's independent measurements**
  (§9): 1 218 s; proved ELF 2 362 336 B / `319ff44d…` / BuildID
  `f2b15ae6d652d60c`; 36-file proof crate / `fb5e4bd3…` / main 24 178 B;
  `src/` `7ed15807…`; smoke tree `efd5bcbc…`; smoke ELF 4 585 800 B /
  `10e7e71a…` / BuildID `9d46ed9d98a6657a`; stage-1 145 s (138 + 5); 968
  `proof_wgpu::` symbols (956) / per-module deltas; theorem 286 643 106 B /
  `9045d5d3…`; proof `SHA256SUMS` 173/173 OK (183 files = 173 listed + 10
  unlisted manifests); 31/31 stage-1 sums; 4 585 800-byte smoke.
* **Links:** README 174 markdown links (82 unique local, 12 external; v0.6.1:
  171) and zh 179 (82 unique local, 12 external; v0.6.1: 175); every local
  target exists. index.html local hrefs resolve (`demo.css` present);
  local-rattle 21 links / 12 unique, demo 24 / 19, verification-plan 2 — all
  resolve. The docs index lists **11 audit reports** (incl
  `docs/phase8-review.md`, linked from README:277/477, zh:279 and index:641).
* **Render Lab:** headless Chrome (`--headless=new`, virtual time 9 s) loaded
  `docs/index.html` → `id="render-shell" data-backend="2d"
  data-scene="crystal"`; `?scene=wave` → `data-scene="wave"`; DOM (112 565 B)
  contains v0.7.0, 1 927, 1 218, the switch banner and the Phase-8 review link;
  title `RattleGPU — wgpu, rewritten in Rattle`; only the platform
  CVDisplayLink stderr noise. `docs/screenshot.png` is 1440×2600, 1 381 451 B,
  SHA-256 `759fee6f…`, and visibly shows the v0.7.0 "WGSL SWITCH RELEASE"
  banner, 1 927 cargo tests, 1 218 s, 2 362 336 B and `319ff44d…`, with the
  Wave grid tab selected. (demo.md's Chrome-159/WebGPU `apple · metal-3`/60 fps
  recapture note is owner evidence; this headless environment has no GPU and
  only exercises the 2D fallback, as in phase 7 — no contradiction found.)
* Historical archive note: `proof/phase-7/` (v0.6.1) was added at 17:54 as a
  **record-only** archive — its proved ELF (`6f588ad3…`, 2 323 616 B) and
  generated `src/` were overwritten by the v0.7.0 run before copying; the
  directory holds README/summary/build-summary/err + its own 4-entry
  `SHA256SUMS` (verified OK). This is disclosed in `proof/README.txt`,
  `proof/phase-7/README.txt` and local-rattle (§Phase-7). It does not affect
  the v0.7.0 evidence; phase-6 and older full archives remain intact.

### 7.3 Docs findings and resolution (F6)

The refresh was accurate except for **four stale current-release `0.6.1`
strings**: `README.md:453` ("the release version (`0.6.1`)"), and
`README.zh-CN.md:423` ("单一事实来源（0.6.1；…）"), `:440` ("版本 0.6.1 与
VERSION 一致") and `:441` ("单一事实来源（`0.6.1`）"). Reported to the lead;
the docs owner fixed them at 17:57:52 (now `0.7.0`), plus a wording nit in
`build/rattle-arm64/proof/README.txt` ("SHA256SUMS covers every file here
except itself **and the 9 historical ARCHIVE `SHA256SUMS`**" — 183 files =
173 listed + 10 unlisted). Re-checked: no stale current-version `0.6.1`
string remains in either README; all other `0.6.1` occurrences are history.
No other docs inconsistency or dead link was found.


---

## 8. Tests and coverage

`cargo test --locked` at the start (owner suites, after the auditor re-pointed
the phase-7 version probe): **1915 passed, 0 failed, 4 ignored, 0 warnings** =
**1905 unit/integration across 42 `Running` targets + 10 doc-tests**. Pre-batch
(v0.6.1) was 1895 = 1885 + 10 across 42. The switch batch adds **20 owner
tests**: parser 63 → 67 (+4), semantics 71 → 74 (+3), lower 20 → 24 (+4),
emit 30 → 35 (+5), pipeline 14 → 18 (+4); doc-tests stay 10. With the
auditor's **12 probes** (`tests/phase8_audit.rs`):
**1927 passed, 0 failed, 4 ignored, 0 warnings** = **1917 unit/integration
across 43 `Running` targets + 10 doc-tests** (1927 = 1915 + 12).

| suite | tests | bytes | lines |
|---|---:|---:|---:|
| `tests/wgsl_parser_tests.rs` | 67 | 113900 | 3005 |
| `tests/wgsl_semantics_tests.rs` | 74 | 126426 | 3164 |
| `tests/wgsl_lower_tests.rs` | 24 | 109058 | 3093 |
| `tests/wgsl_emit_tests.rs` | 35 | 64636 | 1904 |
| `tests/wgsl_pipeline_tests.rs` | 18 | 22852 | 576 |
| `tests/phase8_audit.rs` (auditor) | 12 | 47512 | 809 |
| **new in batch** | **20 owner + 12 audit** | | |

Logs: `/tmp/phase8-cargo-baseline.log` (owner suites 1915, after the version
probe update; pre-update `cargo-phase8.log` is the 1914 + 1 version-failure
run), `/tmp/phase8-cargo-interim2.log` (1925 with 10 audit probes, version
skipped), `/tmp/phase8-cargo-final.log` (final 1927). Owner switch coverage:
parser (forms, selectors, spans, syntax errors), semantics (valid forms,
selector/case/default errors, control flow, override/const selectors), lower
(switch-to-naga cases, u32/abstract, break/continue/nested, const-valued
selectors), emit (switch roundtrips, abstract selectors, text + fall-through
rejection, let-selector/shared clause values, clause-local temps, nested),
pipeline (switch shader artifacts, roundtrip stability, semantics/parse stage
errors). The auditor's 12 probes are listed in §3–§7.

---

## 9. Rattle evidence (v0.7.0)

### 9.1 Stage 1 — final (native arm64 stage1, `src` `7ed15807…`)

Started 17:30:22 CST (`summary date 2026-12-20T09:30:22Z`), **145 s total**
per `build/rattle-arm64/summary.txt`: 7 library interfaces + 7 library objects
cached (0 s); `wgpu_rattle` 15 + 54 + 14 + 55 = **138 s**; smoke 1 + 2 + 2 =
**5 s**; ~2 s copying/logs. `src/` = `7ed15807…` (the final v0.7.0 tree),
`tools/rattle-smoke/src` tree = `efd5bcbc…` (main **22 142 B / 682 lines** —
the switch `roundtrip_wgsl` block was added; it was 21 724 B / 673 lines in
v0.6.1).

* `build/rattle-arm64/SHA256SUMS`: **31/31 OK** (auditor ran `shasum -c`).
* smoke ELF `build/rattle-arm64/wgpu_rattle_smoke.elf`: **4 585 800 B**
  (v0.6.1: 4 517 224 B), SHA-256
  **`10e7e71a746f6d164cdd417f973239b393aadb6223f5e75dfe139fc2daf388f5`**,
  BuildID **`9d46ed9d98a6657a`** (x86-64 static-pie; `file`).
* **auditor ran it under qemu** (`scripts/rattle-arm64/run-linux.sh
  build/rattle-arm64/wgpu_rattle_smoke.elf`, 17:31 CST): `exit code 0`.
* smoke ELF symbols (`nm -C`): `wgsl_semantics` **583** (574), `wgsl_lower`
  **453** (445), `wgsl_const_eval` 398, `naga_validate` 382, `naga_ir` 339
  (337), `wgsl_emit` **241** (238), `wgsl_parser` **214** (207), `wgsl_lexer`
  195, `wgsl_interface` 145, `wgsl_pipeline` **22** (16); `wgsl_pipeline::
  roundtrip_wgsl`, `wgsl_emit::impl-FnEmitter::flush_before_switch`,
  `wgsl_lower::impl-Lowerer::lower_switch_stmt`,
  `wgsl_lower::eval_switch_case_constant`, `wgsl_lower::
  switch_value_from_constant`, `wgsl_parser::impl-Parser::
  parse_switch_statement`/`parse_switch_case`, `wgsl_semantics::
  impl-Checker::check_switch` and `naga_ir::SwitchCase`/`SwitchValue`
  symbols are present. (Parentheses: v0.6.1 counts; deltas are the switch
  code.)
* The smoke's new block (after `compile_wgsl(interface_source)`) calls
  `roundtrip_wgsl(switch_source)` on:

```wgsl
@compute @workgroup_size(1) fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) { var x: u32 = gid.x; switch x { case 0u: { x = 1u; } case 1u, 2u: { x = 2u; } default: { x = 3u; } } }
```

and requires `rt.is_stable()` (returns 124 on error or instability), i.e. the
switch parse → semantics → lower → validate → emit → re-parse/re-compile
path (success path, u32 multi-selector + default) runs under qemu. Earlier
stage1 runs were not used; only this 145 s build from `7ed15807…` is accepted.


### 9.2 `--proved` run — final (`src` `7ed15807…`)

* Started 17:32:55 CST (`date 2026-12-20T09:32:55Z`), finished 17:53:13;
  `rattle-run --proved --build-only --threads 2`: **exit 0 in 1218 s**
  (`real 20m18.641s`, `user 39m41.164s`, `sys 0m14.011s`). VM 4 CPUs / 12 GiB;
  guest MemTotal **12 231 984 kB** (~11.67 GiB) ≥ 11 000 000 kB preflight OK;
  log ends `RATTLE PROOF OK` / `EXIT=0`.
* proof crate: **36 `.rs` files** (35 modules + `main.rs` **24 178 B**), tree
  **`fb5e4bd3afdd996e25bf8ab74f167af0f449f6ed80723e6268b7a1727b07df2c`**,
  from `src/` `7ed15807…` + smoke tree `efd5bcbc…`. The auditor regenerated
  the crate independently from `src/*.rs` (minus `lib.rs`/`tests.rs`) plus the
  smoke `main.rs` into `/tmp/phase8-proof-regen`: 36/36 files byte-identical
  (`diff` count 0), same tree hash, main 24 178 B /
  `d8cfa1c83748f84d35f8b295355b64cc2c7c5818925949713c3acf211a34e049`;
  `build/rattle-arm64/proof/src` tree is the same `fb5e4bd3…`.
* proved ELF `build/rattle-arm64/proof/proof_wgpu.bin`: **2 362 336 B**
  (v0.6.1: 2 323 616), SHA-256
  **`319ff44dbd03669888235819a402c2271370b4f08ba4e4f2fa35ad5f4e6c103d`**,
  BuildID **`f2b15ae6d652d60c`** (x86-64 static-pie, not stripped;
  `file` + `shasum`). **auditor ran it under qemu**
  (`scripts/rattle-arm64/run-linux.sh build/rattle-arm64/proof/proof_wgpu.bin`,
  17:56 CST): **exit 0**.
* `build/rattle-arm64/proof/SHA256SUMS`: **169 entries, 169/169 OK**
  (178 files = 169 listed + 9 unlisted historical manifests:
  `SHA256SUMS`, `batch-2-first/SHA256SUMS`, `final-batch-first/SHA256SUMS`,
  `final-batch/SHA256SUMS`, `next-batch/SHA256SUMS`, `phase-3/SHA256SUMS`,
  `phase-4/SHA256SUMS`, `phase-5/SHA256SUMS`, `phase-6/SHA256SUMS`).
  The 36 proof-crate sources in `proof/src` hash-match the final
  `src/wgsl_*.rs` (e.g. `wgsl_parser.rs` `5e189f7d…`, `wgsl_emit.rs`
  `4530ae89…`, `wgsl_lower.rs` `8a971437…`, `wgsl_semantics.rs`
  `4f2cbb1d…`).
* guest artifacts (`/home/xiaojun.guest/.cache/rattleup/proof_wgpu-
  aaa8a771a68147d1/`, via ssh): `proof_wgpu.bin` 2 362 336 B
  `319ff44d…`; `proof_wgpu.rtb` **6 613 177 B**
  `c5f6da5b141bef129f075da2c982f41fadd34f2b6d6e7f02ca7ec0fdd3ab6bfa`;
  `proof_wgpu.rtg` **1 778 878 B**
  `e86db4c5d5f4446e36a4e77fa32d52999b1ca694043d4ed5efea26afe4c8930e`;
  `proof_wgpu.theorem` **286 643 106 B** (v0.6.1: 284 762 133)
  `9045d5d39866cc1e41a84a190563e0f87a52dc087d1449f165676b8098a39281`;
  `proof_wgpu.verdict` 2 362 336 B **== `proof_wgpu.bin`** (`319ff44d…`).
* theorem name counts (`grep -aoE … | sort | uniq -c` over the 286 MB
  theorem; substring occurrences): `wgsl_semantics-` **108 471**,
  `wgsl_parser-` **91 539**, `naga_validate-` 85 870, `wgsl_const_eval-`
  57 993, `wgsl_lower-` **25 250**, `wgsl_emit-` **24 776**, `wgsl_pipeline-`
  **15 920**, `naga_ir-` 211 362. Switch-specific: `SwitchCase` **6 330**,
  `SwitchValue` 2 730, `SwitchSelector` 2 017; `check_switch` 266,
  `lower_switch_stmt` **118**, `switch_value_from_constant` 108,
  `flush_before_switch` **72**, `parse_switch_statement` 52,
  `parse_switch_case` 52, `eval_switch_case_constant` 51; `compile_wgsl`
  439, `roundtrip_wgsl` 224, `emit_module` 519, `emit_validated` 216.
* proved-ELF symbol counts: **968 distinct `proof_wgpu::` symbols** (970
  `nm` lines; v0.6.1: 956/958): `wgsl_semantics` **184** (179), `wgsl_lower`
  **148** (145), `wgsl_const_eval` 128, `naga_validate` 99, `wgsl_emit` **86**
  (85), `wgsl_parser` **74** (72), `wgsl_interface` 46, `wgsl_lexer` 45,
  `naga_ir` 32, `wgsl_pipeline` **10** (9). Present: `compile_wgsl`,
  `compile_wgsl_with_options`, **`roundtrip_wgsl`** (now also a standalone
  symbol — the smoke calls it), `PipelineError::from_{parse,semantics,lower,
  validate,emit}`, `impl-Emitter::emit_module`, `flush_before_switch`,
  `lower_switch_stmt`, `eval_switch_case_constant`,
  `switch_value_from_constant`, `parse_switch_statement`, `parse_switch_case`,
  `check_switch`, `record_switch_case_value`, `report_switch_case_eval_error`,
  `report_switch_case_type` (10 switch-named symbols in the proved ELF).
  Not standalone symbols (inlined/eliminated): `emit_validated`,
  `emit_module_with_options`, `compile_ir`, `parse_and_check`; no
  `SwitchCase`/`SwitchValue`/`SwitchSelector` helper symbols survive in the
  proved ELF (13 such `nm` lines are present in the stage-1 smoke ELF).


### 9.3 Reachability of the new code in the proved ELF — **partial** (F7)

The smoke (22 142 B / 682 lines) keeps the phase-6/7 blocks and adds one call:
after `compile_wgsl(interface_source)` it calls
`roundtrip_wgsl(switch_source)` and requires `rt.is_stable()` (returns 124 on
error or instability). `switch_source` is:

```wgsl
@compute @workgroup_size(1) fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) { var x: u32 = gid.x; switch x { case 0u: { x = 1u; } case 1u, 2u: { x = 2u; } default: { x = 3u; } } }
```

**Executed under qemu (success path only):** this is a u32 switch with a
multi-selector clause and a trailing default. It runs the switch parser
(`switch`/`case`/`default`, optional colon-less/colon forms not exercised —
the source uses `case 0u:`/`case 1u, 2u:`/`default:`), the semantic valid
path (u32 selector, u32 case values, multi-selector clause, exactly one
default), lowering (`lower_switch_stmt`: 4 IR cases `u32(0)`, `u32(1)`,
`u32(2)`, `default`; multi-selector body cloned), IR validation, switch
emission (`flush_before_switch` success path, `case 0u:` … `default: {…}`),
the reparse/re-lower/re-emit of the emitted text and the textual stability
comparison (`roundtrip_wgsl`). The `roundtrip_wgsl` symbol and the emitter's
`emit_module` are present and called.

**Theorem-only, not executed by the smoke:** every switch *error* path
(`InvalidSwitchSelector`, `InvalidSwitchCase`, `DuplicateSwitchCase`,
`MissingSwitchDefault`, `DuplicateSwitchDefault`, `LiteralOutOfRange`,
`InvalidConstantExpression`, `NonConstExpression`, `MustUseResult`,
`InvalidContinue`, `ReturnInContinuing`, `InvalidBreak`, `MissingReturn`);
parser syntax-error paths; `default` first/middle/in-selector-list and
`case default:`; i32 switches, abstract selector/case concretisation
(`switch 1 { case 2u: … }`, all-abstract → i32), const-expression / const-chain
/ override-default / local-const selectors, negative / min / max values;
nested switch; switch in `loop`/`continuing` with `break`/`continue`;
`discard`; switch clauses containing calls, atomics, barriers,
`workgroupUniformLoad`, textures, derivatives; `let`-before-switch and
captured-load flushing, multi-selector clause calls (duplicated per clause),
shared selector/let hoisting, per-clause temporaries; `fall_through=true`
rejection; runtime loop/switch control flow generally. The 266 / 118 / 72 /
52 / 52 / 51 / 108 switch theorem-name occurrences and the 10 switch-named
ELF symbols are theorem/symbol evidence, not executed behaviour. Most
switch code paths are covered by the 12 audit probes + 20 new owner tests
+ full suite, not by the qemu run.

This is the same shape as phase-5 F2 / phase-6 F9 / phase-7 F8: the proved
ELF has 968 `proof_wgpu::` symbols (+12 vs 956) and a 286 MB theorem, but the
qemu smoke runs only a small success path. **The Rattle verdict covers memory
safety of the proven crate, not functional correctness of switch; the 12
audit probes + 20 owner switch tests + full suite are the behavioural
evidence.**


---

## 10. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH="$HOME/.cargo/bin:$PATH"

# 1. full suite: 1927 = 1917 unit/integration (43 targets) + 10 doc-tests, 0 warnings
cargo test --locked

# 2. auditor probes (12)
cargo test --locked --test phase8_audit

# 3. stage 1 (final) and sums
sh scripts/rattle-arm64/build.sh
(cd build/rattle-arm64 && shasum -a 256 -c SHA256SUMS)
scripts/rattle-arm64/run-linux.sh build/rattle-arm64/wgpu_rattle_smoke.elf

# 4. proof (VM 4 CPU / 12 GiB)
scripts/rattle-arm64/prove.sh --proved --threads 2
(cd build/rattle-arm64/proof && shasum -a 256 -c SHA256SUMS)
scripts/rattle-arm64/run-linux.sh build/rattle-arm64/proof/proof_wgpu.bin
```

Useful paths: `build/rattle-arm64/{summary.txt,SHA256SUMS}`,
`build/rattle-arm64/proof/{proof-summary.txt,SHA256SUMS}`; logs
`/private/tmp/rattle-build-phase8.log`, `/private/tmp/rattle-prove-phase8.out`,
`run-logs/`; `src/` tree `7ed15807…`; proof crate
`/Users/xiaojun/rattle/local/proof-wgpu`; auditor logs
`/tmp/phase8-cargo-baseline.log`, `/tmp/phase8-cargo-interim2.log`,
`/tmp/phase8-cargo-final.log`, `/tmp/phase8-cargo-interim.log`.

---

## 11. Unverified / residual risk

* No differential against naga/Tint; no GPU execution. The switch checks are
  WGSL-spec + contract based.
* The audit is a sample: 12 independent probes + 20 new owner switch tests +
  full suite; not a proof. Not fuzzed: every combination of nested
  switch/loop/continuing/if and unusual selectors — the probe matrix covers
  the important interactions but is finite.
* Known/documented semantic approximations relevant to switch: case selectors
  are evaluated by the small mini-evaluator (array indexing, bitcast and other
  const-expr forms it cannot fold are rejected as `InvalidSwitchCase`); an
  override with a default is approximated as that default and accepted as a
  case selector (WGSL would require a const-expression); return analysis is
  conservative (a switch must have a default and all clause bodies must
  always return for the function to be considered returning); `override`
  without default is rejected. See F1–F3.
* Canonicalisation: multi-selector clauses and `default`-in-selector-list are
  expanded to one IR case per selector; the first emitted text is already
  expanded and is stable/fixed-point thereafter (F4). No semantic change.
* Emitter literal spelling: i32::MIN case values are emitted as
  `case -2147483648:` (abstract spelling) rather than the old parenthesised
  arithmetic spelling; re-parsed as i32::MIN and stable (F5).
* Evidence reachability is partial (§9): the smoke calls `roundtrip_wgsl` on
  one small u32 switch (success path only); most switch paths and error
  branches are theorem/owner/auditor-test evidence.
* Release state at audit close: v0.7.0 commit/tag not yet created (expected);
  docs/versioning.md & docs refresh audited in §7.

---

## 12. Findings

### F1 — INFO: case selectors are limited to the semantic mini-evaluator

`case` selectors must be const-expression; the semantic checker evaluates
them with its small internal evaluator. `case A[1]:` (const array indexing)
and `case bitcast<i32>(2u):` are rejected (`InvalidSwitchCase`: could not be
evaluated) even though WGSL accepts such const-expressions. Documented in
`wgsl_semantics` (switch deviations). All tested evaluable forms agree with
lowering's `wgsl_const_eval` (§4.3). Not a defect.

### F2 — INFO: override-with-default accepted as a switch case selector

Because overrides with a default are approximated by their default
throughout this semantic layer, `override O: i32 = 2; switch x { case O: … }`
is accepted and lowered to `case 2i:`. WGSL would require a const-expression
here. Documented approximation; an override without a default is rejected.

### F3 — INFO: conservative return analysis for switch

A switch counts as always-returning only when it has a `default` and every
clause body always returns; a `break` clause / empty clause / clause falling
off the end does not count (so a `return` after the switch is required). A
`loop` without a `break` targeting it is treated as possibly falling through.
Sound and conservative; probe-verified (`MissingReturn` cases behave as
described). Not a defect.

### F4 — INFO/canonicalisation: multi-selector clauses are expanded

A clause with several selectors (`case 1, 2: { … }`) or `default` inside a
selector list is lowered to one `SwitchCase` per selector with a cloned body;
re-emission therefore splits the clause into single-selector clauses. The
first emitted text is already expanded and is a stable fixed point; entry
shape, values and IR switch shape are preserved (§6.1/§6.3). Documented in
`wgsl_lower`. No semantic change; no defect.

### F5 — INFO: i32::MIN case-value spelling

`case -2147483648:` is emitted (value-faithful unsuffixed abstract literal),
not the old `(-2147483647i - 1i)` form; it re-parses as i32::MIN and is
textually stable. Matches the value-faithful direction of the phase-7 F2
fix; no defect.

### F6 — INFO: version / docs state (four stale 0.6.1 strings — fixed & re-verified)

VERSION/Cargo/Cargo.lock 0.7.0; docs/versioning.md updated for the minor
series; tags v0.1.0–v0.6.1, v0.7.0 pending; batch uncommitted. The phase-7
version probe was re-pointed to 0.7.0. The v0.7.0 docs refresh was audited in
§7: all counts/evidence agree with the auditor's measurements, links resolve,
the gallery renders, and no stale "switch unsupported" claim remains. **Four**
stale current-release `0.6.1` strings in the two READMEs (VERSION/Cargo rows
— `README.md:453`; `README.zh-CN.md:423/440/441`) plus a proof-README wording
nit were found, reported and fixed at 17:57:52, then re-verified. v0.7.0 is
not yet committed/tagged at audit close (expected — the release step follows
this report). The v0.6.1 proof archive is now record-only (binary not
preserved; disclosed, §7.2).

### F7 — EVIDENCE CAVEAT: proved-ELF reachability is partial

The smoke executes only the success path of a small u32 multi-selector +
default switch round trip (`roundtrip_wgsl(switch_source)` → `rt.is_stable()`);
the switch error paths, default/selector-list orderings, i32/abstract/
const-folded selectors, nested switch, switch in loops/continuing, calls and
clause-local temp flushing variants, and `fall_through` rejection are
theorem/symbol + 12-probe/owner-test evidence, not executed by qemu (details
§9.3). Rattle's verdict is a memory-safety verdict for the 36-file proof
crate, not functional correctness of switch. Also historical: the v0.6.1
`proof/phase-7/` archive is record-only because its binary/src were
overwritten by the v0.7.0 run before copying (disclosed in the archive README
and local-rattle; no effect on v0.7.0 evidence).

### F8 — INFO: audit scope

Independent reviewer; only `docs/phase8-review.md`, `tests/phase8_audit.rs`
and the version-probe update in `tests/phase7_audit.rs` written; no src
edits. WGSL-spec + contract based, not a differential; probe expectations
corrected where wrong (e.g. `u32` selector + abstract `case 1` is valid;
i32::MIN case spelling; EOF parse-error span is empty; a trailing-break probe
assigned to a function parameter — params are immutable). Those were
probe-author mistakes, not port defects. No switch defect found.
