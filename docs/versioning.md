# Versioning and release process

RattleGPU is **pre-1.0**. Releases use `0.MINOR.PATCH`; there is no `1.0` yet.
Earlier provisional `v1.x` labels were withdrawn and renumbered to `v0.1.0`–`v0.4.0`.

## Rules

* **MINOR** (`0.6.0 → 0.7.0`) — a new functional layer or capability that changes the
  public surface (for example the WGSL semantics layer or the Naga-style IR).
* **PATCH** (`0.6.0 → 0.6.1`) — demos, documentation, fixes, tests and small
  additive helpers that do not break existing APIs.
* No compatibility promise before `1.0`; breaking API changes stay in `0.MINOR`.
* The **`VERSION` file is the single source of truth** for the current release.
  `Cargo.toml` (and the root package entry in `Cargo.lock`), both READMEs,
  `docs/index.html` and the Rattle evidence snapshot must agree with it.
* Historical numbers in audits/proof archives are never rewritten; only the
  current-release labels are updated.

## Release checklist

1. Update `VERSION`, `Cargo.toml`, the root `wgpu-rattle` entry in `Cargo.lock`.
2. Refresh `README.md`, `README.zh-CN.md`, `docs/index.html` (+ `docs/demo.md`),
   `docs/local-rattle-arm64.md`, `docs/verification-plan.md`, roadmap links.
3. Run `cargo test --locked` (expect 0 failed, 0 warnings), the native arm64
   stage-1 build, the full Rattle `--proved` run, and qemu smoke/proof runs.
4. Run the independent audit and record findings in `docs/phase*-review.md`.
5. Commit, push `main`, create a GitHub release/tag exactly matching `VERSION`
   (title `RattleGPU vX.Y.Z — …`), wait for GitHub Pages, and verify the live
   page reports the same version/tests/proof hash.
6. Never reuse or delete a published `0.x` tag; supersede with a new patch/minor.

## Current series

* `v0.6.0` — Naga-style IR, WGSL lowering and IR validator.
* `v0.6.1` — more Render Lab scenes, IR→WGSL emitter and round-trip pipeline,
  version-control hardening (this guide + `VERSION`).
* `v0.7.0` — WGSL `switch` / `case` / `default` support end-to-end (parser,
  semantics, lowering, emit round-trip; new functional language surface).
* `v0.7.1` — front-end demo pack: in-browser WGSL Compiler Lab powered by a
  real WebAssembly build of the Rust pipeline, plus new interactive
  Validation Labs (texture view, vertex layout, render pipeline). Core `src/`
  and the v0.7.0 Rattle proof are unchanged.
* `v0.8.0` — WGSL module directives (`enable`, `requires`, `diagnostic`) and
  extension-gated built-ins (`primitive_index`, `clip_distances`,
  `linear_indexing`, `subgroups`) end-to-end; directives carried in the IR and
  re-emitted; new functional language surface.
* `v0.9.0` — usage-scope compatibility validation (`src/usage_scope.rs`):
  `BufferUses` / `TextureUses` flags, whole-resource usage accumulation and
  conflict detection following wgpu-core's `any(exclusive) XOR one(exclusive)`
  rule; new functional validation layer.
