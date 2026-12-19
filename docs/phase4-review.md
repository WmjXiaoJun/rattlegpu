# Phase-4 batch independent review — WGSL lexer and parser, pass-query state machine, pipeline limits, mesh/task commands, clean READMEs

Auditor: independent reviewer (`auditor`), 2026-12-20 02:25–02:53 CST.
Task: shared `task-48`. Write scope: this file and `tests/phase4_audit.rs` only (no `src/`
edits; no owner tests/docs modified by the auditor).

Upstream is pinned at wgpu commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`.
New `/tmp/wgpu-src/` excerpts used for this batch:
`naga/src/front/wgsl/parse/lexer.rs` (`naga-wgsl-lexer.rs`, including its 11 `#[test]`
functions at lines 778–1319), `naga/src/front/wgsl/parse/number.rs`
(`naga-wgsl-number.rs`), `naga/src/front/wgsl/{mod,ast,conv}.rs`,
`wgpu-core/src/command/pass.rs` (`write_timestamp`), `wgpu-core/src/command/draw.rs`
(8 598 B, 197 lines; fetched during the review after a first request,
`validate_mesh_draw_multiview`), alongside the earlier
`command/{render,compute,query,mod}.rs`, `device/resource.rs`, `validation.rs` and
`wgpu-types/src/lib.rs`.

Reviewed snapshot (phase-4 batch; `src/` changed only by the parser landing — see §7):

| file | bytes | lines | SHA-256 (first 16) |
|---|---|---|---|
| `src/wgsl_lexer.rs` (new) | 127681 | 4102 | `ce9e9dd627ddf5f8` |
| `src/pass_query.rs` (new) | 56559 | 1199 | `5a42b350d323a756` |
| `src/pipeline_limits.rs` (new) | 16616 | 348 | `26909cc5d28caf4d` |
| `src/command.rs` (mesh/task additions) | 87348 | 2044 | `7aa2a925844106f0` |
| `src/wgsl_parser.rs` (new) | 105121 | 2973 | `57095fb88a810245` |
| `tests/wgsl_lexer_tests.rs` (new) | 92563 | 2497 | `426eadb6c7d5848e` |
| `tests/pass_query_tests.rs` (new) | 81841 | 2148 | `f8b6a1c3b2ffdc5d` |
| `tests/pipeline_limits_tests.rs` (new) | 26571 | 692 | `0d6351d7c33b6e3e` |
| `tests/command_tests.rs` (extended) | 144840 | 4387 | `e9956c08242e7f4b` |
| `tests/phase4_audit.rs` (new, auditor) | 88530 | 2343 | `d89db70a9accd640` |
| `tests/wgsl_parser_tests.rs` (new) | 103780 | 2768 | `d753713473dd42f0` |
| `README.md` (v0.4 refresh) | 73183 | 467 | `3ce75e70917047bf` |
| `README.zh-CN.md` (v0.4 refresh) | 66370 | 465 | `ee9b29febd0ffa0e` |
| `docs/index.html` (v0.4 refresh) | 77624 | 1015 | `003ef6eaa870ccf3` |
| `docs/screenshot.png` (v0.4 refresh) | 958429 | — | `37db0f39a9313314` |
| `docs/local-rattle-arm64.md` (v0.4 refresh) | 96496 | 1344 | `258884466132b0dc` |
| `src/` tree hash | — | 29 `.rs` = 27 modules + `lib.rs` + `tests.rs` | `e1c19ce7f8bcf838…` |

The parser landed at 02:34–02:35 while this review was in flight; the hashes above are the
final, stable state (source tree `e1c19ce7…`), which is also the tree the fresh stage-1
build and proof run used. `tests/phase4_audit.rs` grew from 7 to 10 tests when the
parser landed (three parser-probe tests appended). Docs were refreshed to the v0.4
phase-4 snapshot at 02:46–02:50; the table's doc rows and §8 are the final audit of
that refreshed set.

---

## 1. Executive summary

* **No functional accept/reject, payload or ordering defect was found in the phase-4
  slices** (`wgsl_lexer.rs`, `wgsl_parser.rs`, `pass_query.rs`, `pipeline_limits.rs`,
  `command.rs` mesh/task additions). The parser landed late in the review window and
  was audited as a syntax-only WGSL subset (§7).
* **WGSL lexer: naga's own test vectors pass.** The auditor transcribed naga's pinned
  lexer tests (`test_numbers`, `double_floats`, `test_tokens`, `test_variable_decl`,
  `test_template_list`, `test_comments`, `test_doc_comments*`, module-doc/nested/long
  doc comments) into `tests/phase4_audit.rs` and mapped them onto the port's token
  kinds: **all pass**, including the min/max integer and f32 boundary values, the
  seven template-list discovery cases, unicode identifiers, string literals
  (`debugPrintf`), block-comment/doc-comment corner cases and the `0x1.2f` hex-digit
  suffix rules. The only differences from the naga pin are the documented deviations
  (hex `f16` implemented; >128-bit hex mantissas handled; errors as `LexError` with
  spans; keyword/reserved classification; no `End` token) — see §3/F4.
* **`pass_query.rs` closes phase-3 F3**: `QueryUseError::{AlreadyStarted,
  AlreadyStopped, MissingEnd}` are now produced. The auditor verified the render used
  map, the two separate active slots, `AlreadyStarted` taking/clearing the old active
  query, `AlreadyStopped`, `MissingEnd` order (occlusion before pipeline statistics),
  the pinned-upstream **compute-pass `MissingEnd` quirk** (compute `finish()` returns
  `Ok(())` with an active query), compute passes having no used-query tracker, pass
  timestamp writes marking beginning/end slots only in render passes, and
  `fill_arc_desc` order (validate timestamp writes → occlusion-set type check).
* **`pipeline_limits.rs`** ports the two vertex-pipeline resource-count limits
  (`max_bind_groups_plus_vertex_buffers`; conditional
  `max_buffers_and_acceleration_structures_per_shader_stage` skipped under strict
  compliance), with the mesh-pipeline skip; order, boundaries, strict behaviour and the
  documented u32::MAX clamp were verified with probes.
* **`command.rs` mesh/task additions**: `DrawCommandFamily::DrawMeshTasks` (12-byte
  `DispatchIndirectArgs`), `validate_draw_mesh_tasks` (mesh multiview gate first, then
  `WorkgroupSizeCheck` with the mesh or task limit pair), `validate_mesh_draw_multiview`,
  and mesh/task indirect + count wrappers (multiview gate before downlevel/usage/
  alignment/bounds/capability). Order, payloads, description strings, zero-count and
  saturation behaviour verified. `validate_mesh_draw_multiview` was verified against the
  fetched upstream `command/draw.rs` and matches exactly (F3 resolved).
* **Tests:** `cargo test --locked` (final) → **1420 passed, 0 failed, 4 ignored
  doc-tests, 0 warnings** = 1416 unit/integration + 4 passing doc-tests; 1346
  pre-parser + 63 `wgsl_parser_tests` + 10 auditor tests + 1 new parser doc-test.
  New owner suites: `wgsl_lexer_tests` 80 (plus 3 passing doc-tests),
  `wgsl_parser_tests` 63 (plus 1 doc-test), `pass_query_tests` 50,
  `pipeline_limits_tests` 11, `command_tests` 73 (+14); existing 1188 unchanged.
  (At the parser's first landing there were 16 failing parser tests and one
  unused-import warning; the owner fixed both before the final run.)
* **READMEs/docs:** after the phase-4 refresh (02:46–02:50) `README.md` is clean
  English (only 8 CJK chars: the 「简体中文」 link label) and `README.zh-CN.md` a
  complete Chinese translation (8 646 CJK chars); 467/465 lines, 142/143 links each,
  **0 broken relative links**; cross-links in both directions; both state the same
  v0.4 facts (27 modules, 1 420 tests = 1 416 unit/integration + 4 doc-tests, 524 s,
  635,912 B, `2cf62fe4…`) consistent with the fresh proof; index + recaptured
  screenshot + local-rattle/demo/ARCHITECTURE etc. refreshed (F1 resolved, §8).
* **Rattle evidence (phase 4):** stage-1 full build **66 s**; smoke ELF **1 197 512 B**,
  SHA-256 `d8213451…`, BuildID `73387214b0c9c523`, qemu exit 0; full `--proved`
  **exit 0 in 524 s**, proved ELF **635 912 B**, SHA-256 `2cf62fe4…`, BuildID
  `f3ce270d33e3b5bd`, qemu exit 0; theorem 150 458 151 B names all new modules;
  proof `SHA256SUMS` 111/111 OK; proof crate 28 files/tree `d0b05ec6…` regenerated
  byte-identically. **Partial reachability caveat F9** (mesh/task + most pass-query
  commands theorem-only, not executed by qemu).
* **Docs state (F1):** RESOLVED — docs refreshed to v0.4 and re-audited: `README.md` English default (8 CJK chars = 简体中文 link only), `README.zh-CN.md` full Chinese (8 646 CJK), 142 / 143 links all resolve, cross-links both ways; stats match the fresh proof (27 modules, 1420 passed = 1416 unit/integration + 4 doc-tests, 524 s, 635,912 B, `2cf62fe4…`); index + recaptured screenshot + local-rattle + demo + ARCHITECTURE etc. refreshed; old numbers only as labelled history (§8).

---

## 2. Scope and method

* `wgsl_lexer.rs`: read the module header, tables, number grammar and lexer state
  machine; compared with `naga-wgsl-lexer.rs` and `naga-wgsl-number.rs`; transcribed
  naga's own lexer tests (including number boundary values) into
  `tests/phase4_audit.rs`; probed keyword/reserved tables, identifier rules, every
  `Punct` variant, template-list discovery on/off, trivia/doc-comment options,
  spans/line-column positions, error kinds/spans and sticky-error streaming.
* `pass_query.rs`: compared with upstream `pass.rs`/`render.rs`/`compute.rs`/`query.rs`
  (write_timestamp gate, `fill_arc_desc` order, start-time timestamp mark, command loop,
  end-of-pass `MissingEnd`); independent state-machine probes.
* `pipeline_limits.rs`: compared with `create_render_pipeline_or_error_inner`
  (5274–5306); boundary/strict/overflow probes using real `PipelineLayoutInfo` values.
* `command.rs`: compared the mesh/task additions with `draw_mesh_tasks` (3151–3199),
  `multi_draw_indirect`/`_count`'s mesh-gate and stride rules, and
  `validation.rs::WorkgroupSizeCheck`; probes for order/payloads.
* READMEs: CJK-character count, link resolution, cross-links, stats consistency with
  the accepted phase-3 snapshot, repo claims.
* `src/` was not edited; on the lexer/state-machine slices `tests/phase4_audit.rs` is
  the only added test file. `format_features`, Render Lab, etc. are unchanged from
  earlier reviews.

---

## 3. `src/wgsl_lexer.rs` — WGSL tokens and numeric literals

Ports naga's WGSL lexer + number parser at the pin, plus the WGSL keyword/reserved/
syntactic-token tables. 4102 lines (≈2 500 of them generated XID_Start/XID_Continue
range tables), 80 owner tests.

| area | upstream | port / audit |
|---|---|---|
| keywords | WGSL 26 keywords | `KEYWORDS` (26, sorted, unique) → `TokenKind::Keyword`; `Keyword::lookup`/`as_str`; owner + audit check every entry |
| reserved words | WGSL 146 reserved words (naga `keywords::wgsl::RESERVED`) | `RESERVED_WORDS` (146, sorted, unique) → `TokenKind::ReservedWord`; `is_reserved_word` binary search; `is_valid_identifier` rejects them; audit checks every entry |
| identifiers | XID_Start/XID_Continue, `_` allowed start, `__` prefix reserved, no keyword/reserved | `is_identifier_start/continue` generated tables; `is_valid_identifier` (`_` alone, `__…`, keyword/reserved, digit-start invalid); lexer emits `_` as `Punct::Underscore` and `__x` as an identifier token (parser rejects) |
| numeric literals | naga number grammar: dec/hex int with `i/u/li/lu`; dec float (`0h`, `[0-9]*.[0-9]+`, `[0-9]+.[0-9]*`, exponent, `h/f/lf`); hex float with `p` exponent; WGSL overflow/exactness rules | `parse_number` / `parse_int_literal` / `parse_float_literal`; `Number`: AbstractInt/AbstractFloat/I32/U32/I64/U64/F16/F32/F64; `NumberError::{Invalid,NotRepresentable}`; audit: upstream min/max + f32 boundary + f64 vectors all pass |
| hex f16 | naga pin: **all** hex f16 → `NotRepresentable` (TODO, issue #7046) | port implements hex f16 (`0x3p+2h`→F16(12.0), `0x3.2p+2h`→F16(12.5)); documented deviation |
| >128-bit hex mantissa | naga pin wraps `u128` (bug) | all-zero dropped digits shift exponent; any nonzero dropped digit → `NotRepresentable`; documented deviation |
| template lists | WGSL/naga template list discovery (`<` after a word, matched by `>` at same nesting; `>>`/`>=` split when closing) | on by default; `LexOptions::template_lists = false` gives raw `<`, `>`, `>>`, `>=`, `<<=`, …; all 7 naga `test_template_list` cases + variable-decl cases pass |
| punctuation | every WGSL syntactic token | `Punct` covers delimiters, `@`, `: , ; . _`, all single-char operators, `++ --`, compound assignments, comparisons/logical, shifts + shift-assign, `->`, template variants; audit lexes all 48 in one stream |
| comments / doc comments | line, nested block; `///`, `/**`, `//!`, `/*!`; doc comments skipped by parser default | nested block comments; doc comments default dropped; `include_doc_comments` emits `DocComment`/`ModuleDocComment` with full text; naga's doc-comment tests (single, multi-line, nested, long unicode, module) pass; `include_trivia` emits `Whitespace`/`Comment` and token text reconstructs the source |
| strings | naga `debugPrintf` `"..."` extension, raw content | `TokenKind::StringLiteral(raw)`; no escape decoding; unterminated → `LexErrorKind::UnterminatedStringLiteral` (naga emits `Unknown('"')`) |
| spans / positions | `Span` byte range; naga `Span` | `Span {start,end}` half-open bytes, `Span::text`, `start_position/end_position`; `position_at`: 1-based lines/columns in scalar values, CRLF one break, clamped offset; audit checks multi-byte/emoji/CRLF/EOF |
| errors | naga returns `Unknown(c)`, `Number(Err)`, `UnterminatedBlockComment` tokens for the parser | `LexError { kind, span }` with `LexErrorKind::{InvalidCharacter, InvalidNumber, UnterminatedBlockComment, UnterminatedStringLiteral}`; naga's consumed-prefix spans (`0xg`→`0x`, `0x1p+q`→`0x1p+`); sticky streaming error |
| streaming vs buffered | `Lexer::next` | `Lexer::next_token` (`Ok(None)` at EOF; no `End` token), `lex`, `lex_with_options` |

**Audit result:** the transcribed naga vectors and number boundary probes all pass.
The documented deviations are the only differences found; none is an accept/reject
regression for valid WGSL (hex f16 becomes *more* permissive, matching WGSL; malformed
literals now produce spanned errors instead of parser tokens). Rattle-safety: no
closures/iterators/`unsafe`/`unwrap`/`panic!` in code (only doc mentions); generated
tables are plain `#[u64]` arrays; `Number::F16` is a self-contained `u16` wrapper.
Unicode tables come from Python 3.9 Unicode 13.0 rather than naga's newer
`unicode-ident` (difference only for post-13 code points; documented).

---

## 4. `src/pass_query.rs` — pass-level query state machine (closes phase-3 F3)

`PassQueryState` models one render or compute pass: the render `QueryResetMap`
(`used: Vec<UsedQuerySet>` keyed by `QuerySetRef { id, info }`), separate
`active_occlusion_query` / `active_pipeline_statistics_query` slots, and the pass's
occlusion query set. Features come from `QueryFeatureToggles`; query sets are
`QuerySetInfo` + caller-chosen stable `id`.

| operation | upstream order | port / audit |
|---|---|---|
| `new_render` | `fill_arc_desc`: an occlusion query set must be `Occlusion` (else `IncompatibleType{set_type, query_type: Occlusion}`) | constructor returns `Result`; same check; `None` accepted |
| `new_render_with_timestamp_writes` | validate pass timestamp writes **first**, then occlusion-set type | same order (auditor: bad timestamp writes + non-occlusion set → timestamp error wins); on success render marks beginning then end slots used (ignoring "already used") |
| `write_timestamp` | `pass::write_timestamp`: require `TIMESTAMP_QUERY_INSIDE_PASSES`; then `validate_query(Timestamp, idx, reset_state)` — bounds → (render) mark/UsedTwice → type | same; **port addition:** also requires `TIMESTAMP_QUERY` for unvalidated sets (only differs for inside_passes=true, timestamp_query=false) |
| `begin_occlusion_query` | render only; no set → `MissingOcclusionQuerySet`; validate (bounds → mark → type); if active: **take/clear** it and `AlreadyStarted{active,new}`; else set active | same; compute → port-local `OcclusionQueryNotSupportedInComputePass` |
| `end_occlusion_query` | take active or `AlreadyStopped`; does not touch pipeline-statistics slot | same; compute → same port-local error |
| `begin_pipeline_statistics_query` | validate (render: bounds → mark → type; compute: bounds → type only); if active: take/clear + `AlreadyStarted`; else set active | same; empty `PipelineStatisticsTypes` bits valid (simplified type only) |
| `end_pipeline_statistics_query` | take active or `AlreadyStopped` | same (compute's single active slot) |
| `finish` | render: active occlusion → `MissingEnd(Occlusion)`, then active pipeline statistics → `MissingEnd(PipelineStatistics)`, else Ok | same; **compute: no MissingEnd** — pinned `encode_compute_pass` has none (verified upstream: only DebugGroupError::MissingPop then end_compute_pass) |
| `apply_pass_timestamp_writes` | `validate_pass_timestamp_writes` (`TIMESTAMP_QUERY`; beginning then end index bounds/type; equal → `IndicesEqual`; both None → `IndicesMissing`); render marks beginning/end used | same; compute marks nothing; invalid leaves state unchanged; re-apply is idempotent (mark ignores already-set) |

Auditor probes (all pass): render begin/AlreadyStarted clears the old active; end
after AlreadyStarted → AlreadyStopped; used slots cannot be begun again; missing set →
MissingOcclusionQuerySet; non-occlusion set constructor error; fill_arc_desc ordering;
timestamp writes mark used slots; separate set ids are separate slots; invalid apply
leaves state untouched; write_timestamp feature gates (inside_passes missing; port's
timestamp_query re-check); bounds-before-mark; mark kept after type error; compute
no-tracker/repeat allowed; compute begin-twice AlreadyStarted+clear; compute `finish`
quirk; render `MissingEnd` order; ending the other kind leaves the active slot;
render begin-pipeline-statistics with a timestamp set marks then reports
`IncompatibleType`.

Gaps remaining after F3: `QueryResetMap`'s hardware reset runs (`reset_queries`) and
multiple sets per map are modelled as one `Vec` per `QuerySetRef`; the actual
`write_timestamp`/`begin_query`/`end_query` HAL calls are omitted; the timing of
"pass start" is folded into the constructors (no encoder prefix). `finish` is
non-consuming. All documented in the module header.

---

## 5. `src/pipeline_limits.rs`

Ports the two vertex-pipeline resource-count checks of
`create_render_pipeline_or_error_inner` (lines 5274–5306):

| # | upstream | port / notes |
|---|---|---|
| guard | only `RenderPipelineVertexProcessor::Vertex` | `PipelineVertexProcessor::{Vertex{vertex_buffer_count}, Mesh}`; mesh → `Ok(None)`, neither check runs |
| 1 | `bind_group_layouts.len() + vertex.buffers.len() > max_bind_groups_plus_vertex_buffers` → `TooManyBindGroupsPlusVertexBuffers{given,limit}`; equality allowed | same; `len()` counts None/empty layout slots; `vertex_buffer_count` counts every slot incl. None; `u32::try_from(..).unwrap()` totalized: sum in u64, clamps `given` to `u32::MAX` (synthetic only; upstream would panic) |
| 2 | `buffers_and_acceleration_structures_in_vertex_stage.saturating_add(vertex.buffers.len() as u32) > max_buffers_and_acceleration_structures_per_shader_stage` **unless** `STRICT_WEBGPU_COMPLIANCE` → `TooManyBuffersAndAccelerationStructuresInVertexStage{given,limit}` | same; `ctx.strict_webgpu_compliance`; saturating add like upstream; strict skips only this check |

Auditor probes (all pass): 3 layout slots `[Some(2 vertex buffers), None, empty]` → len
3 and vertex-stage count 2; both limits equality allowed; check order (bind-groups
first); second check when the first limit is raised; strict compliance skips only the
second check; mesh skips both even with zero limits; Vertex wrapper; saturating/clamp
behaviour at `u32::MAX` (saturated given == limit passes; `u32::MAX-1` limits error with
`given: u32::MAX`). No defect.

---

## 6. `src/command.rs` — mesh/task additions

| item | upstream | port / audit |
|---|---|---|
| `DrawCommandFamily::DrawMeshTasks` | 12 bytes (`size_of::<DispatchIndirectArgs>()`) | added; `get_src_stride_of_indirect_args` → 12; audit checks |
| `WorkgroupSizeCheck` | `validation.rs` 2332–2379: total = saturating product of 3 dims; error if total > total_limit **or** any dim > its per-dim limit; `Zero` not produced by this helper | exact port; payload `LimitExceeded{dimensions, per_dimension_limits, *_desc, total, total_limit, total_limit_desc}`; audit checks saturation & zero-dim |
| `validate_draw_mesh_tasks` | `draw_mesh_tasks` 3151–3199 after `is_ready`/flushes: `validate_mesh_draw_multiview`; limits chosen by `has_task_shader` (task pair `max_task_workgroups_per_dimension`/`max_task_workgroup_total_count`, else mesh pair); per-dim limit `[limit;3]`; description strings always `"max_task_mesh_workgroups_per_dimension"` / `"max_task_mesh_workgroup_total_count"` in both branches; returns total (0 allowed; raw draw skipped only when 0) | same; `has_task_shader` caller-supplied; audit checks per-dim, total, task/mesh pairs, zero counts, default limits (all 0: `[0,0,0]` ok, any nonzero dim fails), multiview gate first |
| `validate_mesh_draw_multiview` | `command/draw.rs` ~173–195 (verified from fetched file): `highest_bit = 31 - mv.leading_zeros()`; with `Some(mask)` require `Features::EXPERIMENTAL_MESH_SHADER_MULTIVIEW` **and** `highest_bit < max_mesh_multiview_view_count`, else `MeshPipelineMultiviewLimitsViolated{highest_view_index: highest_bit, max_multiviews: max_mesh_multiview_view_count}` | exact port (same condition, `leading_zeros` highest-bit, payload); `Some(0)` → None (totalizes upstream `NonZeroU32`); `None` always ok; audit checks masks 1/2/4, capability off, limit 2, Some(0), order before workgroup limits |
| mesh indirect wrappers | `multi_draw_indirect` with `DrawMeshTasks` family: mesh multiview gate **first**, then downlevel → usage → align 4 → 12-byte fit | `validate_draw_mesh_tasks_indirect` (count 1), `validate_multi_draw_mesh_tasks_indirect` (count), `validate_multi_draw_mesh_tasks_indirect_count` (mesh gate *before* `MULTI_DRAW_INDIRECT_COUNT`, then the count-family checks); audit checks order, 12-byte bounds, payloads, count buffer |

Auditor probes (all pass): stride 12; mask handling; `cannot` capability vs limit;
mesh/task `draw_mesh_tasks` limits/payloads/zero/saturation; default limits; mesh gate
before workgroup; indirect/count order; `IndirectBufferOverrun{args_size:12}`; count
buffer overrun; `WorkgroupSizeCheck` saturation; `Some(0)` totalization.

**F3 resolved:** after the lead fetched `wgpu-core/src/command/draw.rs`
(8 598 B), `validate_mesh_draw_multiview` was read directly and matches the port
exactly (condition, `highest_bit = 31 - mv.leading_zeros()`, payload). The only
port-only behaviour is `Some(0)` → `None` (upstream takes a `NonZeroU32`).

---

## 7. WGSL parser (`src/wgsl_parser.rs`)

Snapshot: `src/wgsl_parser.rs` 105 121 B, 2 973 lines, `57095fb8…` (landed 02:34–02:35
while this review was in flight); `tests/wgsl_parser_tests.rs` 103 780 B, 2 768 lines,
63 tests, `d7537134…`, plus 1 passing doc-test. Hand-written recursive-descent parser
over `wgsl_lexer::lex` (default template-list discovery) producing an owned,
span-carrying AST; **syntax-only** (no name resolution, type checking, const
evaluation, attribute validation or naga-IR lowering).

Entry points: `parse_module`, `parse_expression`, `parse_type` (the latter two require
the whole input); `Parser::{new, from_tokens, parse_module, parse_expression,
parse_type}`; `MAX_RECURSION_DEPTH = 128`; `Module::{entry_points, find_function,
find_struct, find_global_var}`; `FunctionDecl::{stage, attribute, has_attribute}`.

| area | grammar covered | audit |
|---|---|---|
| module items | `struct` (member attributes, trailing comma, optional `;`), `alias`, global `var` (`var<address_space[, access_mode]>`), `const`, `override`, `fn`, `const_assert`; stray `;` skipped; module directives (`enable`/`requires`/`diagnostic`) → `UnsupportedConstruct`; attributes parsed generically (`@name` / `@name(expr, …)`), placement/arity not validated | probes: all 8 item kinds, attribute args, member/result/param attributes, spans, `find_*`, `entry_points`/workgroup_size |
| types | scalars bool/i32/u32/f16/f32/f64/i64/u64; `vec2..4<T>`; all nine `matCxR<T>`; `array<T[, N]>`; `atomic<T>`; `ptr<space, T[, mode]>`; named; generic with ordered `TemplateArg::{Type, Expr}` (`texture_2d<f32>`, `texture_storage_2d<rgba8unorm, write>`, `binding_array<texture_2d<f32>, 4>`); trailing comma; `TemplateList`/`ExpectedType` errors | probes: each form + argument kind, optional count, ptr modes, errors (`vec2`, `f32<u32>`, `vec2<f32, f32>`) |
| statements | empty, block, local `var`/`let`/`const`, `return [x];`, `if`/`else if`/`else` (else-if = nested `If` inside an `else` block), `for (init; cond; update)`, `while`, `loop` + optional `continuing { … break if expr; }`, `break`, `continue`, `discard`, `const_assert`, `_ = expr;`, assignment + all compound assignments, `++`/`--`, expression/call statements; `switch` → `UnsupportedConstruct` | probes: else-if nesting, `for` var/empty/update, continuing/break-if last-statement and duplicate rules, loop-body-after-continuing rejected, phony/compound/inc/dec, unsupported constructs |
| expressions | bool/number/string literals; identifiers (± template args); parens preserved; unary `- ! ~ * &`; binary per WGSL precedence table (below); postfix call/index/member; generic calls; `_` only in phony assignment | probes below |
| precedence | `* / %` (9) > `+ -` (8) > `<< >>` (7) > relational+equality all six (6) > `&` (5) > `^` (4) > `\|` (3) > `&&` (2) > `\|\|` (1); all left-associative; shift and relational/equality are non-associative and must be parenthesised when chained | probes: `1+2*3`, `1-2-3`, `1<<2+3`, `a&b==c`, `a==b&c`, `a\|b^c&d`, `a\|\|b&&c`, unary/postfix, `(a+b)*c`; errors for `a<b<c`, `a==b==c`, `a<b==c`, `a==b<c`, `a<<b<<c`; parenthesised accepted |
| error model | first error only; `ParseError { kind, message, span }`; `ParseErrorKind::{Lex, UnexpectedToken, UnexpectedEndOfInput, ExpectedIdentifier, ExpectedType, ExpectedExpression, ExpectedStatement, ExpectedModuleItem, TemplateList, UnsupportedConstruct, RecursionLimitExceeded}`; lex errors keep original `LexErrorKind` + span; `position()` 1-based line/column | probes: kinds, spans, `position` on line 2, lex error wrapping, trailing tokens, empty input |
| spans | every AST node `Span`; decl span starts at first leading attribute and ends at last token (not `;`); statement span includes `;` (blocks include braces); loop body span includes the continuing block | probes: `@vertex` start, block braces, `x = 1;` span, whole-expression span |
| safety | `MAX_RECURSION_DEPTH = 128`; 400 nested parens → `RecursionLimitExceeded` (no stack overflow); no closures/iterators/unsafe/unwrap/panic/format! in code (Vec/String/Box, plain loops) | probe: 400 parens; source scan |

**Audit result:** no defect found. 3 auditor tests (100+ assertions) plus the owner's
63 tests all pass. Precedence/associativity were checked against the WGSL spec
([W3C WGSL — Operator Precedence and Associativity](https://www.w3.org/TR/2025/CRD-WGSL-20250611/#15):
the relational group contains `a<b … a==b, a!=b` and "Requires parentheses"; shift
likewise); the port's single precedence level 6/non-associative grouping and the
"all above" binding match that table.

**Declared omissions / boundaries (not defects of this syntax-only layer):** module
directives and `switch`/`case`/`default` → explicit `UnsupportedConstruct`;
attributes on statements/blocks not parsed; `_` only in phony assignment; `for`
update accepts a block leniently (documented); no semantic/behaviour analysis, so e.g.
WGSL's "continue/break must not transfer to/from an enclosing continuing block", bool
condition typing, const/override evaluation, duplicate declarations and entry-point
interface rules are not enforced; no error recovery; the AST is intentionally not a
naga AST (no arenas/handles/lowerer). The parser source was not compared to the
upstream naga parser (not in the snapshot; this is a WGSL-grammar-based hand-written
subset).

**Test hygiene:** the first landing of `tests/wgsl_parser_tests.rs` had 16 failing
tests and an unused-import warning while `wgsl-parser-port` was still iterating; the
final file (02:34:50) has 63 passing tests and no warning; the final `cargo test
--locked` run reports 0 warnings.

---

## 8. READMEs and refreshed docs — clean English default + complete Chinese, cross-linked (F1 resolved)

The docs were first rewritten English-default / full-Chinese while still describing
the v0.3 phase-3 snapshot; after the phase-4 proof the owner refreshed all docs
(02:46–02:50) and this is the final audit of the refreshed set (§10 F1).

* `README.md` (73 183 B, 467 lines, `3ce75e70…`): English default. **Only 8 CJK
  characters** in the whole file — the `简体中文` link label (top and bottom); no
  Chinese prose. Links to `README.zh-CN.md` at top and bottom. **142 links, 0 broken
  relative links.**
* `README.zh-CN.md` (66 370 B, 465 lines, `ee9b29fe…`): complete Chinese translation
  (8 646 CJK chars); **143 links, 0 broken relative links**; links back to
  `README.md` at top and bottom ("English README").
* Both state the same v0.4 facts (checked against the fresh artifacts, §11): **27
  modules** / 29 `src/*.rs`; `cargo test --locked` **1420 passed / 0 failed / 4
  ignored** = **1,416 unit/integration across 31 targets + 4 passing doc-tests**
  (`wgsl_lexer` 3, `wgsl_parser` 1); test-mix table sums to 1420 (14 + 69 + 1,265 +
  68 + 4; the rules row includes `wgsl_lexer_tests` 80, `wgsl_parser_tests` 63,
  `command_tests` 73, `pass_query_tests` 50, `pipeline_limits_tests` 11; the audit
  row includes `phase4_audit` 10); **524 s**, proved ELF **635,912 B**, SHA-256
  `2cf62fe4…`, BuildID `f3ce270d33e3b5bd`, qemu exit 0; 28-file proof crate
  `d0b05ec6…` / main 22 058 B; theorem 150,458,151 B; 226 `proof_wgpu::` symbols
  with partial reachability F9; stage1 66 s, smoke ELF 1,197,512 B `d8213451…`
  BuildID `73387214b0c9c523`, qemu exit 0; 8 GiB VM; `proof/SHA256SUMS` 111/111.
  The VM facts match: Alpine 3.24.4, MemTotal 8,123,708 kB, 4 CPUs, qemu 11.0.5.
* README structure updated: the module table has the 27 modules (WGSL front end
  group: `wgsl_lexer`, `wgsl_parser`); the audit section now lists **seven** reports
  including `phase4-review.md` / `phase4_audit`; the boundary table says the WGSL
  lexer + syntax-only parser is a ✅ start and only naga IR / type checking / code
  generation remain ❌; "Explicitly not included" now says only the front-end start
  exists (no more "No WGSL lexer, parser"); the pass-query / mesh / pipeline-limit
  additions are listed; old 1,188 / 383,480 / `e916271e…` / 23-module numbers appear
  only in clearly labelled history ("Earlier releases", "Release history", v0.3…);
  the current-release claims are the v0.4 ones. No stale current claim, wrong count
  or broken link found.
* `docs/index.html` (77 624 B, 1 015 lines, `003ef6ea…`): stats updated (1420, 524,
  635,912, `2cf62fe4…`, 27 modules, 16 demo scenarios, 118 formats); no old
  1,188 / 383,480 / `e916271e` strings; 67 `href`/`src` refs, 3 local refs all exist.
  `docs/screenshot.png` (958 429 B, 1440×2600, `37db0f39…`) was recaptured; the
  reviewer viewed it: header shows **v0.4**, **1420** Cargo tests, **524 s / 635,912
  B / 2cf62fe4…**, 0 failed tests and the live Render Lab scene.
* `docs/local-rattle-arm64.md` (96 496 B, 1 344 lines, `25888446…`): current phase-4
  proof record (524 s, 635,912 B, `2cf62fe4…`, 28 files, 226 symbols, 111/111),
  8 GiB / 7,500,000 kB guard (matches `prove.sh`; historical 4 vCPU / 6 GiB run
  clearly labelled); `docs/demo.md` (45 351 B, `e1446265…`); `ARCHITECTURE.md`
  (20 266 B, `10ec4076…`, module map includes the 4 new modules + parser);
  `docs/verification-plan.md` (15 403 B, `bdde1c3b…`, 524 s / 635,912 B /
  `2cf62fe4…`); `docs/porting-roadmap.md`, `docs/rattle-port-guide.md`,
  `docs/upstream-semantics.md`, `docs/upstream-test-vectors.md` refreshed 02:46
  (no stale 1,188 / 383,480 / `e916271e` current claims); `Cargo.toml` **0.4.0**
  (`711a7f92…`); `scripts/rattle-arm64/prove.sh` `d3858a36…` (threshold now
  `7,500,000` kB, matching docs).
---

## 9. Tests, coverage, gaps

| target | before batch | now (owner) | + auditor |
|---|---|---|---|
| `wgsl_lexer_tests` | — | 80 (+3 passing doc-tests) | — |
| `wgsl_parser_tests` | — | 63 (+1 passing doc-test) | — |
| `pass_query_tests` | — | 50 | — |
| `pipeline_limits_tests` | — | 11 | — |
| `command_tests` | 59 | 73 (+14) | — |
| `phase4_audit` | — | — | 10 |
| all earlier targets (1 188 total incl. 7 `phase3_audit`) | 1 188 | 1 188 | — |
| **integration/unit total** | **1 183** | **1 335** | **1 345** |
| doc-tests | 3 pass + 4 ignored | 4 pass + 4 ignored | — |
| **`cargo test` total passed** | **1 188** | **1 346** (pre-parser) | **1 420** (final) |

* `cargo test --locked` (final) → **1420 passed / 0 failed / 4 ignored doc-tests / 0
  warnings** = 1416 unit/integration + 4 passing doc-tests; 1346 pre-parser + 63
  parser tests + 10 audit tests + 1 parser doc-test. (The pre-parser baseline was
  1346 passed incl. 3 doc-tests, 0 warnings.)
* `tests/phase4_audit.rs`: 10 tests — naga lexer test vectors (transcribed), numeric
  boundary vectors, tables/options/spans/errors, render pass-query state machine,
  compute/finish/timestamp gates, pipeline limits, mesh/task commands, and 3 parser
  probe tests (module/types, expression precedence, statements/errors/recursion).
  All pass. Not a full second model for the lexer or parser (selected upstream vectors
  + boundary vectors + spec-based grammar probes).

---

## 10. Findings

No functional code defect (accept/reject, ordering or payload) was found in the
audited phase-4 slices. The items below are gaps, documented deviations/port-only
choices or doc-state.

### F1 — RESOLVED (doc state): docs refreshed to v0.4; clean English default + complete Chinese, links and stats verified

At 02:25–02:35 the READMEs were the clean-English / complete-Chinese rewrite of the
v0.3 phase-3 snapshot (23 modules, 1,188 tests, 400 s, 383,480 B) and did not
mention the phase-4 modules; the reviewer recorded this as F1. The owner refreshed
`README.md`, `README.zh-CN.md`, `docs/index.html`, `docs/screenshot.png`,
`docs/demo.md`, `docs/local-rattle-arm64.md`, `ARCHITECTURE.md`,
`docs/porting-roadmap.md`, `docs/rattle-port-guide.md`, `docs/upstream-*.md` and
`docs/verification-plan.md` at 02:36–02:50 (`Cargo.toml` 0.4.0; `prove.sh` 8 GiB
guard). Re-audit of the refreshed docs (§8): **language separation holds**
(`README.md` has 8 CJK chars = the 简体中文 link labels only; `README.zh-CN.md` is
complete Chinese, 8 646 CJK chars); **cross-links both ways**; **142 / 143 links, 0
broken relative links**; **stats consistent with the fresh proof** (27 modules,
1,420 tests = 1,416 unit/integration across 31 targets + 4 doc-tests, 4 ignored,
524 s, 635,912 B, `2cf62fe4…`, 226 symbols partial reachability, 111/111 sums);
the audit table lists seven reports including phase 4; the boundary table and "not
included" sections now describe the WGSL lexer/parser as a syntax-only front-end
start; old numbers occur only as labelled history. `docs/index.html` and the
recaptured screenshot were reviewed (v0.4, 1420, 524 s, 635,912 B). **No stale
current-release claim or broken link found — F1 closed.**

### F2 — CLOSED (phase-3 F3): pass-query state machine now produces AlreadyStarted / AlreadyStopped / MissingEnd

See §4. `pass_query.rs` closes the phase-3 gap: the render used-query map, separate
active occlusion / pipeline-statistics slots, begin/end state transitions, `MissingEnd`
order and the upstream compute-pass quirk are modelled. Residual scope: query reset
runs (`reset_queries`) and HAL calls are omitted; one `Vec<bool>` tracker per
`QuerySetRef`; `finish` is non-consuming; `apply_pass_timestamp_writes` is the
constructor-time validation step.

### F3 — RESOLVED: `validate_mesh_draw_multiview` verified against fetched `command/draw.rs`

The lead fetched `wgpu-core/src/command/draw.rs` (8 598 B, 197 lines) into
`/tmp/wgpu-src/`. The upstream body is exactly: with `Some(mv)`,
`highest_bit = 31 - mv.leading_zeros()`; if
`!features.contains(EXPERIMENTAL_MESH_SHADER_MULTIVIEW) || highest_bit >= limits.max_mesh_multiview_view_count`
→ `Err(MeshPipelineMultiviewLimitsViolated { highest_view_index: highest_bit,
max_multiviews: limits.max_mesh_multiview_view_count })`; `None` → `Ok(())`.
The port's `validate_mesh_draw_multiview` matches the condition, the `leading_zeros`
highest-bit calculation and the payload exactly. The only port-only behaviour is
`Some(0)` → `None` (upstream's parameter is `NonZeroU32`, so 0 cannot occur). No defect.

### F4 — INFO: documented deviations from the naga pin in `wgsl_lexer.rs`

* **Hex f16 implemented** where naga pin returns `NotRepresentable` for *every* hex
  f16 literal (upstream TODO / issue #7046): `0x3p+2h` → F16(12.0), `0x3.2p+2h` →
  F16(12.5). Decimal f16 follows naga. The port is more permissive than the pin and
  matches WGSL semantics; the owner's tests pin the port's values (bits `0x4A00`,
  `0x4A40`).
* **>128-bit hex mantissa**: all-zero dropped digits shift the exponent; a nonzero
  dropped digit is `NotRepresentable` (naga pin wraps `u128` silently).
* Errors are `LexError {kind, span}` instead of naga's `Token::Unknown(c)` /
  `Token::Number(Err(..))` / `Token::UnterminatedBlockComment` tokens: invalid
  character, invalid/not-representable number (span = consumed prefix), unterminated
  block comment, unterminated string. A lexical error is sticky in the streaming lexer.
* Keyword/reserved classification at lex time (`Keyword`/`ReservedWord`, 26/146),
  `_` as `Punct::Underscore`, no `End` token (`Ok(None)`), `is_valid_identifier`
  helper for the parser's `__`/keyword/reserved rules.
* Unicode XID tables from Python 3.9 / Unicode 13.0 (naga's `unicode-ident` tracks a
  newer release); difference confined to code points added after Unicode 13.
* `Some` of these are tested in the owner suite; the auditor confirmed the naga-pin
  vectors agree except for the two hex-f16 cases and the >128-bit-mantissa case.

### F5 — INFO: pass_query / pipeline_limits port-only choices and totalizations

* `pass_query`: `QuerySetRef {id, info}` replaces `Arc<QuerySet>`/tracker index; two
  refs are equal only when id **and** info match (contract: distinct sets need
  distinct ids); `TIMESTAMP_QUERY` re-check in in-pass `write_timestamp` (only differs
  for `inside_passes=true, timestamp_query=false`); compute occlusion methods return
  the port-local `OcclusionQueryNotSupportedInComputePass`; flattened `PassQueryError`;
  pass timestamp writes validated in constructors.
* `pipeline_limits`: `u32::try_from(..).unwrap()` totalized to a clamp at `u32::MAX`
  (synthetic `1 + u32::MAX` passes when limit is `u32::MAX`; upstream panics); second
  `given` uses `saturating_add` like upstream; `strict_webgpu_compliance` bool;
  `PipelineResourceCounts` exposes the computed `given` values.
* `command` mesh: `has_task_shader` is caller-supplied (no pipeline object);
  `Some(0)` multiview mask → `None` (upstream `NonZeroU32` cannot be 0); the
  `EXPERIMENTAL_MESH_SHADER_MULTIVIEW` capability and the `MeshPipelineMultiviewLimitsViolated`
  gate are port-mapped; `WorkgroupSizeCheck::Zero` exists but is never produced by the
  helper (upstream only for shader/pipeline creation).

### F6 — INFO: preserved upstream quirks (verified where probed)

* compute-pass `finish()` has **no** `MissingEnd` check in the pinned revision (only
  DebugGroupError::MissingPop); active pipeline-statistics query survives `finish`
  (`active_pipeline_statistics_query` still reports it) — the port follows the pin.
* `AlreadyStarted` takes/clears the old active query before returning; a failed
  `begin_*` still marks its slot used (render); `OutOfBounds` never touches the map.
* pass timestamp writes require `TIMESTAMP_QUERY` only (not `INSIDE_PASSES`);
  in-pass `write_timestamp` requires `INSIDE_PASSES` (port also checks
  `TIMESTAMP_QUERY`); encoder writes require `INSIDE_ENCODERS`.
* `draw_mesh_tasks` uses the mesh limit pair only for mesh-only pipelines and the task
  pair when `has_task_shader`; the description strings are the same in both branches;
  all four mesh/task limits default to 0; the compute dispatch limit is not consulted.
* indirect count-family payload `count: 1`; count-buffer offset alignment not checked
  (phase-3);
* mesh indirect/count check order: multiview gate first, then downlevel/capability etc.

### F7 — INFO: README/doc audit (final; see F1 and §8)

Final docs: language separation/default English holds (`README.md` 8 CJK chars =
简体中文 link labels only; `README.zh-CN.md` 8 646 CJK chars, complete Chinese);
142 / 143 links, 0 broken relative links; cross-links both ways; current v0.4 stats
match the fresh proof (27 modules, 1 420 tests = 1 416 unit/integration across 31
targets + 4 doc-tests, 4 ignored, 524 s, 635,912 B, `2cf62fe4…`); old numbers only as
labelled history; `docs/index.html`, recaptured screenshot, `local-rattle-arm64.md`,
`demo.md`, `ARCHITECTURE.md`, roadmap, port guide, upstream docs and verification plan
re-audited (§8). No factual error or broken link found.

### F8 — INFO: audit scope / unverified items

Lexer verification = naga's upstream test vectors (transcribed) + upstream boundary
vectors + table/option/position/error probes; not an exhaustive differential against
naga (no `naga` crate in the workspace and the network was unavailable, so naga's
`keywords::wgsl` module and the naga parser source could not be fetched for a direct
comparison; `command/draw.rs` was fetched by the lead and verified). `pass_query` /
`pipeline_limits` / mesh / parser probes are hand-written from upstream sources and the
WGSL spec. No browser/GPU runtime checks (unchanged demo). Parser audit is in §7;
Rattle evidence in §11.

### F9 — EVIDENCE CAVEAT: phase-4 proved-ELF reachability is partial (smoke calls a subset of the new API)

The phase-4 smoke adds only: `lex` on one short program, `parse_module` on the same
text, `PassQueryState::new_compute(QueryFeatureToggles::NONE)` + `finish()`, and
`validate_render_pipeline_resource_limits(..., Mesh, ...)`. The proved ELF has **226
`proof_wgpu::` symbols** (phase-3: 117; +109) with `wgsl_lexer` 42, `wgsl_parser` 66,
`pipeline_limits` 1, old `command` 3, and **0 `pass_query`, 0 mesh/task command
symbols, no `WorkgroupSizeCheck`**. `write_timestamp`, `begin_*`/`end_*` queries,
`apply_pass_timestamp_writes`, `new_render*`, the Vertex branch of the pipeline-limits wrapper,
all `validate_mesh_draw_multiview` / `validate_draw_mesh_tasks*` / indirect / count
wrappers and `WorkgroupSizeCheck` have **no call path from the smoke roots**: they are
compiled and named in the theorem (`proof_wgpu.theorem` greps: pass_query:: 141,
pipeline_limits:: 60, validate_mesh_draw_multiview 93, validate_draw_mesh_tasks 210,
WorkgroupSizeCheck 794, write_timestamp 111, …) but are theorem-only and not executed
by qemu. Lexer/parser bodies are largely compiled, but the runtime parses only one tiny
program. This matches the phase-3 F9 caveat (not a code defect); extending the smoke
for these entry points and re-proving would remove the gap. Also note the verdict is a
memory-safety verdict, not functional correctness; tests are outside the proof crate.

---

## 11. Rattle evidence — phase 4

Verified by the auditor from the fresh artifacts (2026-12-20 02:36–02:46 CST), not
copied from the build log.

### 11.1 Stage 1 (native arm64)

* `scripts/rattle-arm64/build.sh`: **RATTLE BUILD OK**; full rebuild **66 s** (60 s
  `wgpu_rattle` interface/object + `--tests` interface/object; 2 s smoke object;
  link 0 s; 4 cached library steps). Summary: `build/rattle-arm64/summary.txt`;
  `SHA256SUMS` 31 entries, **31/31 OK**.
* Source fingerprints: `src/` = `e1c19ce7f8bcf838…` (29 `.rs` = 27 modules + lib +
  tests), `tools/rattle-smoke/src` = `2e110815…`.
* Smoke now exercises the new modules: `lex("fn main() -> f32 { return 1.0; }")`,
  `parse_module(same)`, `PassQueryState::new_compute(QueryFeatureToggles::NONE)` +
  `finish()`, and `validate_render_pipeline_resource_limits(..., Mesh, ...)`.
* `build/rattle-arm64/wgpu_rattle_smoke.elf`: **1 197 512 B**, SHA-256
  `d82134515eafd0bad991abf3151acf52032c23fb2f9acb4fa203c84d010f447a`, BuildID
  `73387214b0c9c523`. Auditor ran it under qemu: **exit 0** (`run-linux.sh`).
* Stage-1 smoke ELF symbols (`nm`): 982 `wgpu_rattle::` symbols, including
  `wgsl_lexer` 169, `wgsl_parser` 175, `pass_query` 9 (new_compute/finish/drop),
  `pipeline_limits` 5; 0 mesh/task command symbols.

### 11.2 Full Rattle `--proved`

* Proof run: official full Rattle `3237c149…` under qemu x86-64 in the Lima VM
  (8 GiB, 2 threads); `rattle-run --proved --build-only`: **exit 0 in 524 s**.
  Proof crate regenerated from `src/` minus `lib.rs`/`tests.rs` + smoke main:
  **28 `.rs` files (27 modules + `main.rs`), tree
  `d0b05ec652ee65fab95194556cbdad75114c311c42f36a4d64c02227a7056ecd`, main
  `22 058 B`**. The auditor independently regenerated it (same rule) into
  `/tmp/auditor-regen`: byte-identical (`diff -r` clean, same tree hash).
* Proved ELF: **635 912 B**, SHA-256
  `2cf62fe47438f247f15b7af5e31fd1783bd92ae803ddb66296fb8d9fdd1f0641`, BuildID
  `f3ce270d33e3b5bd` (bytes present in ELF), not stripped. Auditor ran it under
  qemu → **exit 0**.
* Proof `SHA256SUMS`: **111 entries, 111 OK** (117 files in `proof/` = 111 listed + 6
  historical `SHA256SUMS` manifests); guest artifacts
  (sha256 checked in the VM):
  `proof_wgpu.rtb` 2 373 989 B `f08f394d…`,
  `proof_wgpu.rtg` 1 123 587 B `19cbd7b1…`,
  `proof_wgpu.theorem` 150 458 151 B `a48d9446…`,
  `proof_wgpu.bin` == `proof_wgpu.verdict` SHA-256 `2cf62fe4…`.
* **Theorem names cover the new modules/functions** (grep counts in
  `proof_wgpu.theorem`): `wgsl_lexer::` 798, `wgsl_parser::` 817, `pass_query::` 141,
  `pipeline_limits::` 60; `validate_mesh_draw_multiview` 93,
  `validate_draw_mesh_tasks` 210, `_indirect` 93, `_multi_draw_mesh_tasks_indirect`
  186, `_multi_draw_mesh_tasks_indirect_count` 94, `WorkgroupSizeCheck` 794,
  `write_timestamp` 111, `begin_occlusion_query` 107, `end_occlusion_query` 107,
  `begin_pipeline_statistics_query` 110, `end_pipeline_statistics_query` 92,
  `validate_vertex_pipeline_resource_limits` 95,
  `validate_render_pipeline_resource_limits` 98, `parse_module` 338,
  `parse_expression` 256, `parse_type` 418,
  `TooManyBindGroupsPlusVertexBuffers` 37, `MeshPipelineMultiviewLimitsViolated` 38.
* **Proved-ELF symbols (`strings -n 8 | grep '^proof_wgpu::' | sort -u`): 226**
  (phase-3: 117; +109): `wgsl_lexer` 42, `wgsl_parser` 66, `pipeline_limits` 1
  (`validate_render_pipeline_resource_limits`), `command` 3 (old
  `validate_dispatch_workgroups`, `validate_set_vertex_buffer`,
  `Default::default`), `pass_query` 0 (`new_compute`/`finish` inlined into `main`),
  **0 mesh/task validators, no `WorkgroupSizeCheck`**.
* **Evidence caveat F9 (partial reachability, same shape as phase-3):** the smoke's
  new calls are `lex` on one short program, `parse_module` on the same text,
  `PassQueryState::new_compute(NONE)` + `finish()`, and
  `validate_render_pipeline_resource_limits(..., Mesh, ...)`. Not on any path from
  the smoke roots (compiled and named in the theorem, but not executed by qemu):
  `write_timestamp`, `begin_*`/`end_*` occlusion and pipeline-statistics queries,
  `apply_pass_timestamp_writes`, `new_render*`, the Vertex branch of the pipeline
  limits (Mesh short-circuits before it) and `validate_vertex_pipeline_resource_limits`
  as a separate ELF symbol, all mesh/task validators (`validate_mesh_draw_multiview`,
  `validate_draw_mesh_tasks*`, indirect/count wrappers) and `WorkgroupSizeCheck`;
  the lexer/parser bodies are largely compiled (42/66 symbols) but only one tiny
  program is parsed at runtime (most grammar paths not executed). This is a
  **coverage caveat, not a code defect**: all function names are in the theorem, and
  the same pattern as the phase-3 F9 (which recommended extending the smoke).
* What the verdict establishes: a Rattle **memory-safety verdict** for the
  single-crate Rust-dialect program (src modules minus lib/tests + smoke main);
  NOT AnTT functional contracts (no specs/proofs), functional correctness,
  termination or panic-freedom; the integration tests and `src/tests.rs` are not in
  the proof crate; produced by full Rattle under qemu, not by native stage-1
  (unproved).

---


## 12. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH="$HOME/.cargo/bin:$PATH"

# full suite: 1420 passed, 0 failed, 4 ignored doc-tests, 0 warnings
# (= 1416 unit/integration + 4 passing doc-tests)
cargo test --locked
cargo test --locked --test phase4_audit           # 10 auditor probes
cargo test --locked --test wgsl_parser_tests      # 63
cargo test --locked --test wgsl_lexer_tests       # 80
cargo test --locked --test pass_query_tests       # 50
cargo test --locked --test pipeline_limits_tests  # 11
cargo test --locked --test command_tests          # 73

# source fingerprints
source scripts/rattle-arm64/lib.sh
rattle_tree_hash src                              # e1c19ce7…
shasum -a 256 src/wgsl_lexer.rs src/pass_query.rs src/pipeline_limits.rs src/command.rs

# stage-1 artifacts / sums
cat build/rattle-arm64/summary.txt
(cd build/rattle-arm64 && shasum -a 256 -c SHA256SUMS)

# proof artifacts (after the run completes)
cat build/rattle-arm64/proof/proof-summary.txt
shasum -a 256 build/rattle-arm64/proof/proof_wgpu.bin
(cd build/rattle-arm64/proof && shasum -a 256 -c SHA256SUMS)
```

---

## 13. Unverified / residual risk

* WGSL parser is a syntax-only subset with explicitly omitted constructs and no
  semantic/behaviour analysis (§7); it is not a naga-AST clone and was audited against
  the WGSL grammar/spec + probes, not against upstream parser source (not in snapshot).
* Lexer deviations from the naga pin (hex f16, >128-bit hex mantissa, error model,
  keyword classification, Unicode 13 tables) are documented (F4).
* `pass_query` / `pipeline_limits` / mesh port choices and totalizations (F5/F6).
* Docs: F1 resolved — the docs were refreshed to v0.4 and re-audited (§8). Residual:
  they describe the proof's partial reachability caveat (F9), and the lexer/parser
  evidence is representative upstream vectors + probes, not an exhaustive naga
  differential (F8).
* No browser/GPU runtime check; no AnTT contracts; tests outside the proof bundle;
  stage 1 unproved; full Rattle runs under qemu x86-64; the smoke/proof ELF reachability is partial (F9: mesh/task validators and most pass-query commands are theorem-only, not executed by qemu), and the theorem/verdict establishes memory safety only
