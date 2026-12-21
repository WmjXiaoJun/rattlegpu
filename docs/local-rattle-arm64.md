# Local native arm64 macOS Rattle workflow

How to reproduce the **native arm64 macOS Rattle compile of `wgpu_rattle`** without Docker,
Rosetta or a multi-hour source bootstrap, using the prebuilt stage 1 compiler from the
`punnerud/rattle` `arm64-macos` fork — and, separately, how to run a **real Rattle `--proved`
verdict** on the same Rust-dialect crate with the official prebuilt full Rattle (x86-64
Linux) inside an arm64 Alpine Linux VM under `qemu-x86_64`.

> **Status (2026-12-20) — two results, do not conflate them:**
>
> 1. **Native arm64 stage 1 compile (unproved).** The stage 1 compiler runs natively on this
>    Mac and `interface` / `object --baseline` / `link` exit 0, producing Rattle x86-64
>    objects and an x86-64 Linux static-pie ELF. **No memory-safety verdict or proof on this
>    path** (the bootstrap compiler has no verdict step; the stage 1 release itself is
>    unproved). The ELF cannot run natively on arm64 macOS; it was run under `qemu-x86_64` in
>    an arm64 Alpine Lima VM and exited 0.
> 2. **Real Rattle `--proved` verdict (full Rattle x86-64 Linux under qemu).** The official
>    prebuilt full Rattle distribution (upstream `3237c149…`) ran
>    `rattle-run --proved` (bodies + theorem + verdict) on a single-crate copy of `src/` +
>    the smoke main: **exit 0**, a Rust-dialect **memory-safety verdict**, and a proved
>    x86-64 ELF `proof_wgpu.bin` (**2 434 704 bytes, SHA-256 `87073224…`**, exit 0 under qemu).
>    This is **not** AnTT functional contracts; `src/tests.rs` and the Cargo tests are excluded.
>
> **Snapshot: v0.9.0 usage-scope compatibility layer (current, 2026-12-21 ~15:00–15:45).**
> `src/` tree hash `53b190ba…` — 38 `.rs` files (36 modules + `lib.rs` + `tests.rs`); **new
> module `usage_scope.rs`** (module 36: `BufferUses` 16 flags / `TextureUses` 19 flags,
> `INCLUSIVE` / `EXCLUSIVE`, `is_invalid` incl. depth/stencil override, whole-resource
> `UsageScope` add/merge/query/clear + `ResourceUsageCompatibilityError`); `lib.rs` updated;
> `tools/rattle-smoke/src` `077af64e…` (24 036 B); proof crate **37 `.rs` files** (36 modules
> + `main.rs`, 26 087 B), tree hash `a7d6cd90…`; proved ELF **2 434 704 B, SHA-256
> `87073224…`** (1292 s run from 2026-12-21 15:23:55; stage-1 154 s at 15:21:14). v0.9.0 also
> rebuilt the wasm lab artifact `docs/rattle_core.wasm` (905 608 B, SHA-256 `90a2f040…`);
> `VERSION` is 0.9.0. **Historical:** phase-10 / v0.8.0 (WGSL directives + extension gating;
> `6647c9ff…`, 2 414 080 B, 1279 s; proof crate `bed7330d…`, 36 files) in `proof/phase-10/`;
> phase-9 / v0.7.1 (front-end patch; v0.7.0 proof carried unchanged — `319ff44d…`, 2 362 336 B,
> 1218 s; `fb5e4bd3…`, 36 files) in `proof/phase-9/`; phase-7 / v0.6.1 (`6f588ad3…`, 2 323 616
> B, 1205 s; `9daf32db…`, 36 files) in `proof/phase-7/`; phase-6 / v0.6 Naga-IR (`a3d6a8fd…`,
> 2 143 080 B, 1150 s; `b8571134…`, 34 files) in `proof/phase-6/`; phase-5 (`1562b593…`,
> 1 332 712 B, 792 s; `40607f83…`, 31 files) in `proof/phase-5/`; phase-4 (`2cf62fe4…`,
> 635 912 B, 524 s; `d0b05ec6…`, 28 files) in `proof/phase-4/`; phase-3 (`e916271e…`,
> 383 480 B, 400 s; `3bb27cb8…`, 24 files) in `proof/phase-3/`; next-batch (`6cdac30d…`,
> 360 896 B, 292 s; `3bc43ad2…`, 20 files) in `proof/next-batch/`; final-batch
> (`d6ce51c7…`, 295 592 B, 336 s; `e9a15f6a…`, 17 files) in `proof/final-batch/`;
> final-batch-first (`1187e90b…`, 264 976 B, 386 s; `e472ec6f…`) in
> `proof/final-batch-first/`; batch-2 extended smoke (`0b230298…`, 247 768 B, 259 s;
> `112400f2…`) in `proof/batch-2/`; batch-2-first (`77043f08…`, 234 248 B, 260 s;
> `61c5dd46…`) in `proof/batch-2-first/`; phase 1 (`229b0083…`, 230 152 B, 12-file proof
> crate, 3m14/3m12/3m36) in `proof/phase-1/` + `proof/lead-manual/`. Do not quote them as
> current. Pre-fix v0.9.0 runs (before the F1 `is_all` fix) are **NOT accepted**: stage-1
> 151 s at 15:11:11 from `src/` `e3567ce8…`; a proof attempt started 15:15:28 from
> `e3567ce8…` (proof crate `8fc7c7ed…`, unfinished). Earlier pre-fix v0.8.0 stage-1 runs
> were not used (only the 154 s build from `607d13dd…` was accepted).
>
> See [What this establishes](#what-this-establishes),
> [Full Rattle proved verdict](#full-rattle-proved-verdict), and
> [Target limitation](#target-limitation-and-upgrade-path).
>
> Verified 2026-12-19 on Apple M1 (8 cores), macOS 26.5.2 (25F84), system bash 3.2.57;
> Alpine 3.24.4 aarch64 Lima VM `rattle-alpine` (Lima 2.3.1), `qemu-x86_64` 11.0.5.
> Scripts: [`scripts/rattle-arm64/`](../scripts/rattle-arm64/); artifacts:
> [`build/rattle-arm64/`](../build/rattle-arm64/) (not checked in; generated).

## TL;DR

```sh
scripts/rattle-arm64/setup.sh      # pinned fork checkout + stage1 release, SHA-256 verified
scripts/rattle-arm64/build.sh      # stage1 compile + link + copy artifacts (add --force to rebuild all)
scripts/rattle-arm64/run-linux.sh  # optional: run the smoke ELF via qemu-x86_64 in the Alpine VM
scripts/rattle-arm64/prove.sh      # full Rattle --proved verdict via qemu in the VM (~4 min)

# artifacts: build/rattle-arm64/{libs/,wgpu_rattle*,logs/,SHA256SUMS,summary.txt} + proof/
source scripts/rattle-arm64/env.sh # optional: RATTLE_DIR, RATTLE_WS, RATTLE_BIN, GNU tools on PATH
```

- `setup.sh` is idempotent and does not delete or reset an existing checkout. It pins
  `punnerud/rattle` at `5926ed3a…` and verifies the three release assets against SHA-256.
- `build.sh` is idempotent: it hashes the source trees (including the symlinked
  `rattle/library/third_party` sources) and reuses cached library/wgpu artifacts when nothing
  changed; `--force` rebuilds everything. It works with the existing populated
  `/Users/xiaojun/rattle` state and from a clean `RATTLE_DIR`.
- The only required build host is **arm64 macOS** with `git`, `curl` and `shasum`. No Xcode,
  Bazel, Docker or GNU tools are needed for this stage 1 release path. GNU tools are optional
  and only relevant to a future full source bootstrap (see [GNU tools](#gnu-tools-optional)).
- Running the ELF additionally uses Lima + an arm64 Alpine VM with `qemu-x86_64` (optional,
  VM-free build; see [Running the ELF](#running-the-x86-64-elf-qemu-in-an-arm64-linux-vm)).
  `run-linux.sh` checks the VM/qemu and prints setup instructions when something is missing.
- `prove.sh` is a separate, stronger path: it runs the official prebuilt **full Rattle**
  x86-64 Linux distribution's `--proved` pipeline (bodies + theorem + verdict) inside the
  same VM, on a single-crate copy of `src/` + smoke main. It downloads / verifies / extracts
  the pinned full-rattle release on first use, writes `$RATTLE_DIR/local/proof-wgpu`, and
  copies the proved ELF + logs to `build/rattle-arm64/proof/`. Result: a Rust-dialect
  memory-safety verdict (not AnTT functional contracts; `tests.rs` excluded); current
  v0.9.0 proved ELF: 2 434 704 B, SHA-256 `87073224…`; see
  [Full Rattle proved verdict](#full-rattle-proved-verdict).
- **v0.9.0 adds the usage-scope compatibility layer** (`src/usage_scope.rs`, module 36:
  `BufferUses` / `TextureUses`, `is_invalid`, whole-resource `UsageScope`) and rebuilds the
  wasm lab at the same size (`docs/rattle_core.wasm` 905 608 B, `90a2f040…`). v0.8.0 was the
  WGSL module-directives + extension-gating batch that preceded it. See
  [v0.9.0 usage-scope batch](#v090-usage-scope-compatibility-layer-current).

## What this establishes

`build.sh` runs these Rust-dialect inputs through the **native arm64 stage 1 compiler**:

| Input | Steps | Outputs (in `build/rattle-arm64/`) |
|---|---|---|
| Rattle standard library: `core os access global alloc heap std` | `interface` + `object --baseline` | `libs/<crate>.rti`, `.rtc`, `.object` |
| `src/` (`wgpu_rattle`) | `interface`, `object --baseline` | `wgpu_rattle.rti`, `.rtc`, `.object` |
| `src/` with `--tests` | `interface --tests`, `object --tests` | `wgpu_rattle_tests.rti`, `.rtc`, `.object` |
| `tools/rattle-smoke/src/main.rs` | `interface`, `object --baseline`, `link` | `wgpu_rattle_smoke.rti`, `.rtc`, `.object`, `.elf` |

Every step exited 0. Concretely, that is evidence that:

- the Rattle front end accepts the current `src/` (and the test bodies) and produces the
  interfaces/codegen interfaces, i.e. **the source parses, resolves and type-checks** in
  Rattle's dialect (the `interface` / `object` steps completed without diagnostics);
- the baseline generator lowers `wgpu_rattle` and the smoke `main` to **Rattle x86-64 object
  code**, and `link` combines them (with the library objects) into a well-formed **x86-64
  Linux static-pie ELF** (`file` confirms the architecture);
- the smoke ELF, run under **`qemu-x86_64` 11.0.5 in an arm64 Alpine 3.24.4 Lima VM, exited
  with code 0** (command and result below), i.e. its built-in checks passed under x86-64 Linux
  user-mode emulation. That is one functional run, not a proof or verdict.

**Separate, stronger path — `prove.sh`:** the official full Rattle x86-64 Linux distribution
runs its real `--proved` pipeline (bodies + theorem + verdict) under qemu on a single-crate
copy of `src/` + smoke main and exits 0, producing a **Rattle memory-safety verdict** and a
proved x86-64 ELF (current v0.9.0 `proof_wgpu.bin`, **2 434 704 bytes, SHA-256 `87073224…`**,
exit 0 under qemu; historical: phase-10 `6647c9ff…`, phase-9 `319ff44d…` (v0.7.1 carried
the v0.7.0 proof), phase-7 `6f588ad3…`, phase-6 `a3d6a8fd…`, phase-5 `1562b593…`,
phase-4 `2cf62fe4…`, phase-3 `e916271e…`, next-batch `6cdac30d…`, final-batch `d6ce51c7…`,
final-batch-first `1187e90b…`, batch-2 `0b230298…`, batch-2-first `77043f08…`, phase-1
`229b0083…`). That verdict is **not** produced by the stage 1 compiler above and is **not**
an AnTT functional-contracts proof; see [Full Rattle proved verdict](#full-rattle-proved-verdict).

The list below is about what the **stage 1 compile path** (`build.sh`) establishes. It does
**not** establish any of the following:

- **No memory-safety verdict from stage 1.** The verification/verdict step (`verdict`, with
  the AnTT theorem and contracts) is not part of this bootstrap compiler. This is the same
  status as an *unproved* code build in Rattle's terms: "no verdict, no guarantees, even for
  safe code" ([`docs/rattle-port-guide.md`](rattle-port-guide.md)). The stage 1 compiler
  itself was released **unproved** (`SKIP_BACKEND_PROOF=1`). (The separate `prove.sh` path
  uses the full Rattle compiler and does produce a memory-safety verdict; it does not change
  what `build.sh` establishes.)
- **No general functional correctness, termination or panic-freedom.** The smoke binary
  returning 0 under QEMU is one empirical data point about its built-in checks, not a proof.
  The test bodies in `wgpu_rattle_tests.object` were **compiled, not executed**: the bootstrap
  compiler has no test harness / `test-list` / `interpret` step.
- **No native arm64 code.** The output targets x86-64 Linux only (see below). It cannot run
  natively on arm64 macOS; the only execution recorded here is under QEMU user-mode emulation
  in an arm64 Linux VM.

## Why this shape: fork + prebuilt stage 1 + sparse library

- **Upstream Rattle is x86-64 Linux only.** [`scripts/check-rattle.sh`](../scripts/check-rattle.sh)
  and the Bazel/Bazelisk rules are the upstream route; they require an x86-64 Linux host with
  AVX2, gcc, Bazelisk, a bootstrapped Rattle checkout and (for bootstrapping) the sibling
  `../antt` and `../x86-model` trees, GNU bash ≥ 4.4, GNU coreutils ≥ 8.31, 32 GiB RAM and
  four to six hours on 12 cores. This host is arm64 macOS, so that path cannot run here.
- **The fork adds a native arm64 stage 0/AnTT and a native stage 1.** `punnerud/rattle`
  branch `arm64-macos` (see its `ARM64-MACOS.md`) reached M2 on 2026-12-19: stage 0 on the
  Mac built all 76 stage-1 crates natively into an arm64 Mach-O executable. Re-running that
  bootstrap here would cost hours (release notes: 14 282 s ≈ 4 h on an M3 Pro, 8.7 GB peak) and
  needs the full fork source (compiler + AnTT), not just `rattle/library`.
- **The release gives the same compiler without the 4 h build.** We download the published
  stage 1 binary and only sparse-checkout `rattle/library` (35 MB) — the only Rattle source
  this workflow compiles. The compiler source/AnTT is not needed.
- **Using the release loses no target capability today.** The stage 1 release still emits
  x86-64: the compiler's x86 assembler is wired in and the A64 assembler
  (`compiler/backend/arm64/assembler`) is not swapped in yet (work package P3.10, milestone
  M3). `--target aarch64-macos` fails with
  ``error: this compiler's assembler can't write code for `aarch64-macos` ``. A source
  bootstrap now would still emit x86-64; see [Upgrade path](#target-limitation-and-upgrade-path).
- **GNU tools were prepared but are not needed here.** The upstream/source bootstrap scripts
  need GNU bash/sed/grep/awk/findutils/coreutils. A micromamba env was created at
  `~/.local/mamba/rattle` (GNU bash 5.3.0, GNU sed 4.10, …) for the future full bootstrap and
  for upstream x86-64 tooling. `env.sh` prepends it when present, but the stage 1 release
  workflow does not call any of those scripts.

## Pinned provenance

### Rattle fork checkout

| Item | Value |
|---|---|
| Repository | <https://github.com/punnerud/rattle> |
| Branch | `arm64-macos` |
| **Pinned commit** | `5926ed3a3bb267ddfe2b8cbf9dc4f3f7f21e37f2` (`tools/modal: stage0 on Modal measured; one container is slower than the Mac`) |
| Clone form | blobless (`--filter=blob:none`), sparse (`rattle/library` only), no `--depth` in `setup.sh` |
| Checkout size | `rattle/library` 35 MB; `.git` 12 MB (clean blobless clone, full history) |
| Upstream reference | `anthropics/rattle` (the fork is Apache-2.0; README pins upstream `3237c1496bb7566637d2bacf51c67d8c984d4e56` for the port) |

The branch tip moved while this work was being written: a clean clone at 14:45 UTC got
`724619597f6c5e21cf90ae3094e33ccb93666d99` and another clean clone at 14:53 UTC saw the tip at
`ff5cea23dfc2e1e360fc3435d6f4e6f98f1348e5`. `setup.sh` therefore **checks out the pinned
commit** after cloning (it also fetches the pinned commit explicitly if an existing shallow
clone lacks it); both clean clones were detached to `5926ed3a…`. The original
`/Users/xiaojun/rattle` checkout was made with `--depth 1` and was already at `5926ed3a…`;
`setup.sh` leaves it there.

### Stage 1 release

| Item | Value |
|---|---|
| Release | <https://github.com/punnerud/rattle/releases/tag/stage1-arm64-macos-2026-12-19> (prerelease, asset `SHA256SUMS`, `stage1-bootstrap.crates`, `stage1-bootstrap-arm64-macos`) |
| `stage1-bootstrap-arm64-macos` | 115 103 032 bytes, Mach-O 64-bit executable arm64, SHA-256 `6678f0efbea0835b3f699e78c5ce998bcb02e249efb67bd01d89b92a89fa3829` |
| `stage1-bootstrap.crates` | 10 274 bytes, SHA-256 `681da2848b0505544147e063b767a4d52ef32c787a168bd86cdf3e75dfa475af` (the stage 0 crate list; paths are the build machine's) |
| `SHA256SUMS` | 185 bytes, SHA-256 `fb4825e031010c7b2c0c94d4f259c32cef1ada0456989efcb879338a28da6967` (its two entries match the hashes above) |
| Release notes: built from | fork commit `6527661` (a `git archive` snapshot), `SKIP_BACKEND_PROOF=1`, 14 282 s on an M3 Pro, peak 8.7 GB |
| Release notes: caveats | minimum macOS 13, ad hoc signed; 5 functions are stubs that trap (`mul_add` f32/f64, `round` ties-away, two interpreter float helpers); **still emits x86-64 Linux**; not security audited |

The release notes and GitHub API comparison were read during the session: `5926ed3a…`
is **16 commits ahead of `6527661`**, with **0 files under `rattle/library/` changed** and 23
files under `rattle/compiler/` changed. So the compiled library sources are byte-identical
between the release's build commit and our pinned checkout, while the compiler binary is 16
commits behind the checkout (no library-relevant drift; we did not rebuild stage 1). The
release is a mutable prerelease, which is why `setup.sh` pins and verifies all three SHA-256s.

### Our source snapshot

The compiled `wgpu_rattle` source is the working tree's `src/` at build time — not a released
tag. `build.sh` fingerprints it (and `tools/rattle-smoke/src`) and writes the fingerprints and
the full artifact `SHA256SUMS` into `build/rattle-arm64/summary.txt` / `SHA256SUMS`.

**Current snapshot: v0.9.0 usage-scope compatibility layer (2026-12-21 ~15:00–15:45).**

| Tree | SHA-256 of the content tree hash |
|---|---|
| `rattle/library/third_party` | `d3b8b36a537408418864d9ca2256672a4dc27b0cfc1520d60ca270401f86fe98` |
| `src/` | `53b190bada1a200f5b6854860a26aeb121bbeff3754038c68f07b0c7748b10b1` |
| `tools/rattle-smoke/src` | `077af64ed2c695042d63883bde2312d65618992f6f3bdfec976917658106dd1d` |

Module counts for this snapshot: **`src/` has 38 `.rs` files = 36 modules + `lib.rs` +
`tests.rs`**; the proof crate (which excludes `lib.rs`/`tests.rs` and adds the smoke `main`)
has **37 `.rs` files = 36 modules + `main.rs`**, tree hash
`a7d6cd90afb16c63140b64477c5d33bafdb4ba456241ec1e5cb3658cdb2db27e` (`main.rs` 26 087 bytes;
every module file is byte-identical to `src/`; `main.rs` regenerates exactly from `lib.rs` +
the smoke main, which is 24 036 B / 728 lines).

Modules (36): `attachment_overlap`, `bind_group`, `bind_group_resource`, `binding`,
`buffer`, `command`, `copy`, `copy_command`, `extent`, `flags`, `format`, `format_features`,
`limits`, `naga_ir`, `naga_validate`, `origin`, `pass`, `pass_query`, `pipeline`,
`pipeline_layout`, `pipeline_limits`, `query`, `sampler`, `texture`, `units`, `usage_scope`,
`vertex`, `view`, `wgsl_const_eval`, `wgsl_emit`, `wgsl_interface`, `wgsl_lexer`,
`wgsl_lower`, `wgsl_parser`, `wgsl_pipeline`, `wgsl_semantics`.
**v0.9.0 added `usage_scope.rs`** (module 36: `BufferUses` 16 flags / `TextureUses` 19 flags,
`INCLUSIVE` / `EXCLUSIVE`, `is_invalid` including the seven-combination depth/stencil
`valid_ds` override, whole-resource `UsageScope` add/merge/query/clear +
`ResourceUsageCompatibilityError`); `lib.rs` updated. Previous batches: v0.8.0 added no
module (module directives + extension gating across parser/semantics/interface/lower/emit +
`naga_ir`/`naga_validate`/`wgsl_pipeline`); v0.7.0 added no module (switch); v0.6.1 added
`wgsl_emit.rs`, `wgsl_pipeline.rs`; v0.6 added `naga_ir.rs`, `wgsl_lower.rs`,
`naga_validate.rs`; v0.5 added `wgsl_semantics.rs`, `wgsl_interface.rs`,
`wgsl_const_eval.rs`; phase-4 added `pass_query.rs`, `pipeline_limits.rs`, `wgsl_lexer.rs`,
`wgsl_parser.rs` (+ `command.rs`); phase-3 added `pipeline_layout.rs`, `query.rs`,
`command.rs`, `attachment_overlap.rs`; next batch added `pass.rs`, `bind_group_resource.rs`,
`format_features.rs`; final batch added `copy_command.rs` + `pipeline.rs`; batch 2 added
`bind_group.rs`, `vertex.rs`, `view.rs`; the B2-1 ascending-order fix stays in
`bind_group.rs`. `tools/rattle-smoke/src/main.rs` was extended for v0.9.0 (24 036 B / 728
lines; +1 335 B, +34 lines: a `usage_scope` smoke block — inclusive add/query for a buffer
and a texture, incompatible add rejection, `is_empty`) → smoke hash `077af64e…` (was
`115eca05…`); the current smoke ELF is 4 799 616 bytes (`d2feec7b…`).

The workspace git HEAD was `aad9868` with the ported source present (untracked/modified files
under `src/` and `tools/`). The tree hashes, not the commit, are what the cache keys use: if
`src/` changes, the next `build.sh` rebuilds the wgpu/smoke steps automatically.

**v0.9.0 (usage-scope compatibility layer).** Adds a new module `src/usage_scope.rs`
(module 36): `BufferUses` (16 flags) / `TextureUses` (19 flags) with `INCLUSIVE` /
`EXCLUSIVE` masks, `is_invalid` (the `any(exclusive) && popcount != 1` rule plus the
seven-combination depth/stencil `valid_ds` override), and a whole-resource `UsageScope`
(add/merge/query/clear, `ResourceUsageCompatibilityError`); no selectors / HAL tracking yet.
`VERSION` is 0.9.0 and the wasm lab artifact was rebuilt at the same size
(`docs/rattle_core.wasm` 905 608 B, SHA-256 `90a2f040…`). Cargo suite: 2031 tests = 2021
unit/integration across 47 targets + 10 doc-tests, 0 failed, 4 ignored (see
[v0.9.0 usage-scope batch](#v090-usage-scope-compatibility-layer-current)).

**v0.8.0 (WGSL directives + extension gating; historical).** Adds WGSL module directives (`enable`,
`requires`, `diagnostic`) and extension gating end to end: parser → semantics → interface →
lowering → IR/validate → emit roundtrip. `primitive_index` is now gated behind
`enable primitive_index;` (the phase-5 F3 gap), as are `clip_distances`,
`linear_indexing` and `subgroups`; scalar `f16` / `f64` / `i64` remain ungated (documented
omission). `VERSION` is 0.8.0 and the wasm lab artifact was rebuilt
(`docs/rattle_core.wasm` 905 608 B, SHA-256 `8f58dd32…`; 10 presets, 12 wasm tests).
The Cargo suite is 1974 tests (1964 unit/integration across 45 targets + 10 doc-tests; see
[v0.8.0 directives batch](#v080-wgsl-directives--extension-gating-historical)).

**v0.7.1 (front end only; core unchanged; now historical).** `VERSION` was 0.7.1; `src/` and
`tools/rattle-smoke/src` were byte-identical to v0.7.0, so **no build or proof was rerun and
the v0.7.0 evidence was carried forward unchanged** (recorded in `proof/phase-9/`). Front-end
additions were: `docs/wgsl-lab.html` (+ `wgsl-lab.css/.js/.md`), the real wasm compiler
`docs/rattle_core.wasm` (883 796 B, SHA-256 `97de34da…`), `tools/rattle-wasm/`,
`scripts/build-wasm.sh`, and `docs/labs.js` (3 new interactive labs).

**Snapshot history.** The source changed several times during this work; the recorded runs saw
these states:

| Run | `src/` tree hash | `tools/rattle-smoke/src` | What happened |
|---|---|---|---|
| lead manual pass, 22:27–22:36 (phase 1) | older | old smoke | all 21 library artifacts + smoke `.rti/.rtc` ended up byte-identical to later builds; the 8 wgpu/smoke artifacts differ; its timings remain valid for the same commands |
| scripted `--force`, 22:49–22:57 (phase 1) | `f0e86299…` | `6f1fdd…` read at start; smoke edited 22:52 during run | all 21 steps built; the next run detected the smoke edit and rebuilt only the 3 smoke steps |
| cached + `src/tests.rs` edit, 23:05–23:09 (phase 1) | `f0e86299…` → `1a44580c…` | `2352e4c9…` | wgpu 4 + smoke 3 rebuilt in 23 s (14 library steps cached) → phase-1 artifacts (historical) |
| clean-checkout cold build, 23:01–23:09 (phase 1) | read at start `f0e86299…`; `tests.rs` edited 23:05:45 mid-run | `2352e4c9…` | all 21 built in 435 s; 28/31 hashes matched the repo build; after a repo rebuild all 31 matched the clean build (phase-1) |
| batch-2 pre-fix, 23:23–23:38 (**not accepted**) | `945444d3…` (build 23:33:06) | `2352e4c9…` | new modules landed; a pre-fix proof run at 23:38 (15-file proof crate `030fbe77…`, ~279 s) predates B2-1 — not batch-2 evidence |
| batch-2 post-fix, first proof, 23:38–23:44 | `ee8a7aee…` | `2352e4c9…` | `build.sh` 26 s at 23:39:46 (wgpu 4 + smoke 3); `prove.sh` 23:40:17 + 260 s → proved ELF `77043f08…`, proof crate `61c5dd46…` — historical intermediate (`proof/batch-2-first/`) |
| batch-2 extended smoke, 23:47–23:52 | `ee8a7aee…` | `3b7460ef…` | smoke extended 23:47 → `build.sh` 6 s at 23:47:40 (smoke 3 only); `prove.sh` 23:47:52 + 259 s → proved ELF `0b230298…` (247 768 B), proof crate `112400f2…` (15 files) — historical (`proof/batch-2/`) |
| final batch, first proof, 00:10–00:36 | `8084e13a…` | `97752894…` | new `copy_command.rs` + `pipeline.rs`; `build.sh` 35 s full (~00:22) then 5 s smoke-only at 00:29:55; `prove.sh` 00:30:06 + 386 s → proved ELF `1187e90b…` (264 976 B), proof crate `e472ec6f…` (17 files) — historical intermediate (`proof/final-batch-first/`) |
| final batch, fully-extended smoke, 00:39–00:45 | `8084e13a…` | `b5c473c1…` | smoke extended 00:39 to all 4 copy commands + full `validate_render_pipeline_state`; `build.sh` 5 s at 00:39:59; `prove.sh` 00:40:08 + 336 s → proved ELF `d6ce51c7…` (295 592 B), proof crate `e9a15f6a…` (17 files) — historical (`proof/final-batch/`) |
| next batch, 01:00–01:29 | `1fdd16bd…` | `b4667d04…` | new `pass.rs`, `bind_group_resource.rs`, `format_features.rs`; `build.sh` 46 s full (~01:13) then 6 s smoke-only at 01:16:39; `prove.sh` 01:24:01 + 292 s → proved ELF `6cdac30d…` (360 896 B), proof crate `3bc43ad2…` (20 files) — historical (`proof/next-batch/`) |
| phase-3 batch, 01:48–02:04 | `a77dc59b…` | `fc070fd5…` | new `pipeline_layout.rs`, `query.rs`, `command.rs`, `attachment_overlap.rs`; `build.sh` 52 s full at 01:57:16 (wgpu 46 s + smoke 3 s); `prove.sh` 01:58:14 + 400 s → proved ELF `e916271e…` (383 480 B), proof crate `3bb27cb8…` (24 files); ran on the 6 GiB VM — historical (`proof/phase-3/`) |
| phase-4 / phase-2/3-completion, 02:10–02:46 | `e1c19ce7…` | `2e110815…` | new `pass_query.rs`, `pipeline_limits.rs`, `wgsl_lexer.rs`, `wgsl_parser.rs`; `command.rs` + `lib.rs` updated; `build.sh` 66 s full at 02:35:39 (wgpu 60 s [8/21/8/23] + smoke 2 s [0/2/0]); `prove.sh` 02:37:16 + 524 s → proved ELF `2cf62fe4…` (635 912 B), proof crate `d0b05ec6…` (28 files); ran on the 8 GiB VM — historical (`proof/phase-4/`) |
| v0.5 WGSL semantics batch, 03:00–03:54 | `60efeaef…` | `452275f5…` | new `wgsl_semantics.rs`, `wgsl_interface.rs`, `wgsl_const_eval.rs`; `lib.rs` updated; `build.sh` 100 s full at 03:39:15 (wgpu 93 s [10/36/10/37] + smoke 3 s [1/1/1]); `prove.sh` 03:41:01 + 792 s → proved ELF `1562b593…` (1 332 712 B), proof crate `40607f83…` (31 files); ran on the 12 GiB VM — historical (`proof/phase-5/`) |
| v0.6 Naga-IR batch, 07:30–08:43 | `08cf9918…` | `0b10e549…` | new `naga_ir.rs`, `wgsl_lower.rs`, `naga_validate.rs`; `lib.rs` updated; `build.sh` 143 s full at 08:21:46 (wgpu 133 s [14/52/14/53] + smoke 4 s [0/2/2]); `prove.sh` 08:24:15 + 1150 s → proved ELF `a3d6a8fd…` (2 143 080 B), proof crate `b8571134…` (34 files); ran on the 12 GiB VM — historical, FULL archive (`proof/phase-6/`) |
| v0.6.1 final fixed source, 14:21–15:18 | `8fc3b92d…` | `3858904d…` | new `wgsl_emit.rs`, `wgsl_pipeline.rs`; `lib.rs` updated; `build.sh` 143 s full at 14:56:22 (wgpu 135 s [14/54/13/54] + smoke 4 s [1/1/2]); `prove.sh` 14:58:51 + 1205 s → proved ELF `6f588ad3…` (2 323 616 B), proof crate `9daf32db…` (36 files); ran on the 12 GiB VM — historical (`proof/phase-7/`, record only) |
| v0.7.0 WGSL switch support, 17:00–17:53 (core; carried into v0.7.1) | `7ed15807…` | `efd5bcbc…` | no new module; switch extended in `wgsl_parser.rs`, `wgsl_semantics.rs`, `wgsl_lower.rs`, `wgsl_emit.rs`; `build.sh` **145 s** full at 17:30:22 (wgpu 138 s [15/54/14/55] + smoke 5 s [1/2/2]; library cached); `prove.sh` 17:32:55 + **1218 s** → proved ELF **`319ff44d…`** (2 362 336 B), proof crate `fb5e4bd3…` (36 files), qemu exit 0 — accepted core evidence; VM 4 CPUs / 12 GiB |
| v0.7.1 front-end-only patch, 18:38–19:01 (phase-9; historical) | `7ed15807…` (unchanged) | `efd5bcbc…` (unchanged) | no core src change; `VERSION` 0.7.1; new `docs/wgsl-lab.html` + real wasm `docs/rattle_core.wasm` (883 796 B, `97de34da…`), `docs/labs.js` 3 labs, `tools/rattle-wasm`, `scripts/build-wasm.sh`; **proof evidence carried forward unchanged (no rerun; ELF `319ff44d…` 2 362 336 B, 1218 s; stage-1 145 s); record `proof/phase-9/` |
| v0.8.0 WGSL directives + extension gating, 23:40–00:22 (phase-10; historical) | `607d13dd…` | `115eca05…` | no new module; directives (`enable`/`requires`/`diagnostic`) and extension gating extended parser/semantics/interface/lower/emit/naga_ir/naga_validate/pipeline; `build.sh` **154 s** full at 23:58:17 (wgpu 143 s [15/57/15/56] + smoke 5 s [1/2/2]; library cached); `prove.sh` 00:00:56 + **1279 s** → proved ELF **`6647c9ff…`** (2 414 080 B), proof crate `bed7330d…` (36 files), qemu exit 0 — accepted core evidence; VM 4 CPUs / 12 GiB |
| **v0.9.0 usage-scope compatibility layer, 15:00–15:45 (CURRENT)** | `53b190ba…` | `077af64e…` | new `usage_scope.rs` (module 36); `lib.rs` updated; `build.sh` **154 s** full at 15:21:14 (wgpu 146 s [16/58/15/57] + smoke 5 s [1/1/3]; library cached); `prove.sh` 15:23:55 + **1292 s** → proved ELF **`87073224…`** (2 434 704 B), proof crate `a7d6cd90…` (37 files), qemu exit 0 — **accepted current evidence**; VM 4 CPUs / 12 GiB |

Known limit of the cache fingerprint: it is sampled at the **start** of a run, so editing
`src/` while `build.sh` runs can leave a stamp that does not match the bytes that were
compiled (the phase-1 clean build briefly did). Re-run `build.sh` after edits settle. The
current repo state (`summary.txt` / `SHA256SUMS`) is consistent with `src/` = `53b190ba…` +
smoke `077af64e…`. The phase-1 clean-checkout build evidence is kept under
`build/rattle-arm64/clean-checkout-build/` and marked historical.

The **proof crate** (`prove.sh`) excludes `src/lib.rs` and `src/tests.rs` from its
single-crate copy and does not compile `tests.rs`; its inputs are `src/*.rs` minus those two +
the smoke main (36 modules + `main.rs` = 37 `.rs` files now): current hash `a7d6cd90…`
(main.rs 26 087 B); phase-10 `bed7330d…` (main 24 737 B); phase-9 (v0.7.1, carried
v0.7.0) `fb5e4bd3…` (main 24 178 B);
phase-7 `9daf32db…` (main 23 760 B); phase-6 `b8571134…` (main
23 579 B); phase-5 `40607f83…` (main 22 977 B); phase-4 `d0b05ec6…` (main 22 058 B);
phase-3 `3bb27cb8…` (main 20 725 B); next-batch `3bc43ad2…` (main 18 825 B);
final-batch `e9a15f6a…` (main 15 377 B); final-batch-first `e472ec6f…` (main 11 484 B);
batch-2 `112400f2…` (main 10 529 B); batch-2-first `61c5dd46…` (main 7 983 B); phase-1 12
`.rs` files `045ba965…` (main 7 933 B). See [Full Rattle proved verdict](#full-rattle-proved-verdict).

Superseded pre-fix runs — **not accepted**: for v0.9.0 (all before the F1 `is_all` fix), a
stage-1 build at 15:11:11 (151 s; `src/` `e3567ce8…`) produced the **pre-F1 rejected** smoke
ELF **4 799 616 B, `77a8e52e…`, BuildID `21999561b779e134`** (NOT accepted; accepted post-F1
is 4 799 616 B `d2feec7b…` BuildID `438500924fc59662`), and a proof attempt started 15:15:28
from `src/` `e3567ce8…` (proof crate `8fc7c7ed…`) that did not finish; for v0.8.0, a
stage-1 build at 23:49:36
(150 s; `src/` `24d9c614…`) and a proof attempt started 23:52:15 from `src/` `24d9c614…`
(proof crate `27efcb67…`) that did not finish; earlier v0.7.0 stage-1 runs were not used
(only the 145 s build from `7ed15807…` is accepted); for v0.6.1, stage-1 at 14:45:57 (144 s;
`src/` `0deb501e…`), stage-1 at 14:51:46 (149 s; `src/` `eba33a36…`) and a proof attempt
started 14:48:27 from `0deb501e…` (proof crate `902fe069…`) that did not finish; for v0.6,
stage-1 at 08:05:55–08:08 (136 s; `src/` `227d5b32…`) and a proof attempt around 08:08 that
was killed; for v0.5, stage-1 98 s + 6 s smoke-only and a pre-fix proof of 809 s. Their
artifacts were overwritten.

## What `setup.sh` does

1. Requires `Darwin`/`arm64` and `git`/`curl`.
2. **Checkout** at `$RATTLE_DIR` (default `~/rattle`):
   - missing/empty → `git clone --filter=blob:none --sparse --branch arm64-macos …` into a
     temporary sibling, then rename into place (a failed clone leaves no partial
     `$RATTLE_DIR`);
   - existing git checkout → reused in place, never reset or deleted;
   - enables `git sparse-checkout set rattle/library` when the checkout is sparse;
   - ensures the pinned commit exists (fetches the branch or commit if a shallow clone lacks
     it), then `git checkout --detach 5926ed3a…` if HEAD differs (a checkout that would
     overwrite local changes fails with a message rather than discarding them);
   - verifies the seven library crates and `core/src/lib.rt` are present and that HEAD is the
     pinned commit.
3. **Release assets** in `$RATTLE_DIR/release/`: downloads any missing asset (or all with
   `--force`) over HTTPS, verifies each against the pinned SHA-256, cross-checks
   `SHA256SUMS`, marks the binary executable, and checks `file` says Mach-O arm64.
4. **Optional GNU tools**: reports an existing `$RATTLE_GNU_DIR`; `--with-gnu-tools` creates
   it with micromamba if absent (downloads micromamba if needed). Not needed for this
   workflow; skipped by default.
5. Prints the resolved paths and the next command.

Version/provenance values live in one place: [`scripts/rattle-arm64/env.sh`](../scripts/rattle-arm64/env.sh)
(`RATTLE_COMMIT`, `RATTLE_STAGE1_RELEASE_TAG`, `RATTLE_STAGE1_SHA256`,
`RATTLE_BOOTSTRAP_CRATES_SHA256`, `RATTLE_SHA256SUMS_SHA256`, …).

## What `build.sh` does

The build order mirrors the commands that were verified manually. `--library-crates` is always
`core,os,access,heap,global,alloc,std`.

1. **Library interfaces** (7): for each crate in dependency order,
   `interface --library-crates … --crate-name <crate> --output libs/<crate>.rti
   --codegen-output libs/<crate>.rtc <crate>/src/lib.rt`, passing
   `--interface`/`--codegen-interface` for the crate's direct dependencies:
   `os: core`; `access: core,os`; `global: core`; `alloc: core,global`;
   `heap: core,access,os`; `std: core,access,alloc,global,heap,os`.
2. **Library objects** (7): `object --library-crates … --crate-name <crate> --output
   libs/<crate>.object` plus `--interface`/`--codegen-interface` for every earlier crate in
   build order, `--baseline <crate>/src/lib.rt`.
3. **`wgpu_rattle`**: `interface` and `object --baseline` over `src/lib.rs` (all seven library
   interfaces as dependencies), then the same two steps with `--tests`
   (`wgpu_rattle_tests.*`; test bodies only — no test harness is run).
4. **Smoke**: `interface`, `object --baseline` for `tools/rattle-smoke/src/main.rs` with the
   library interfaces *and* `wgpu_rattle.rti/.rtc` as dependencies; then
   `link --library-crates … --crate-name wgpu_rattle_smoke --output
   wgpu_rattle_smoke.elf --unproved <7 library objects> wgpu_rattle.object
   wgpu_rattle_smoke.object`.
5. **Copy**: library artifacts to `build/rattle-arm64/libs/`, wgpu/smoke artifacts flat in
   `build/rattle-arm64/`, every log (`*.out`, `*.err`, and the exact `*.cmd` argv) to
   `build/rattle-arm64/logs/`, and writes `SHA256SUMS` (31 artifact entries) and
   `summary.txt`. It refuses to report success unless the linked file is an x86-64 ELF.

There is deliberately **no** `build`, `verdict`, `theorem`, `contracts`, `typing`,
`test-list` or `interpret` step: the bootstrap compiler does not implement them
(`build` returns `error: the bootstrap compiler doesn't have this step`), and the release
itself was built unproved.

### Caching and `--force`

- Working cache lives in `$RATTLE_DIR/local/` (`libs/`, `wgpu/`, `logs/`, `stamps/`), which
  is also where the original manual build left its artifacts. `build.sh` writes/overwrites
  there and copies the results to `build/rattle-arm64/`.
- A step is reused only if its stamp exists, matches the current fingerprint, and all its
  outputs exist and are non-empty. A fingerprint is
  `sha256(recipe version, step, stage1 SHA-256, source tree hash, dependency fingerprints)`.
  Library source hashing covers symlinks and their target contents plus
  `rattle/library/third_party` — many `rattle/library/*/src` files are symlinks into
  `third_party`, so hashing only regular files would miss changes.
- Changing any `src/` file invalidates the wgpu steps (and, through the interface fingerprints,
  the smoke steps); changing a library crate invalidates that crate and every dependent step;
  changing the stage 1 binary invalidates everything. Changing `build.sh`'s command lines
  requires bumping `RATTLE_RECIPE_VERSION` in [`scripts/rattle-arm64/lib.sh`](../scripts/rattle-arm64/lib.sh).
- `--force` ignores all stamps and rebuilds every step (it never deletes artifacts first;
  outputs are overwritten as each step succeeds).
- Removing `$RATTLE_DIR/local/stamps` equivalent to a cache miss; `--force` is the supported
  way.

## Exact commands (manual equivalents)

The complete argv for every step is recorded in `build/rattle-arm64/logs/<label>.cmd`
(one line, already shell-quoted). Labels: `<crate>-interface`, `<crate>-object`
(`core` … `std`), `wgpu-interface`, `wgpu-object`, `wgpu-tests-interface`,
`wgpu-tests-object`, `smoke-interface`, `smoke-object`, `smoke-link`.

For reference, with
`B=$RATTLE_DIR/release/stage1-bootstrap-arm64-macos`, `L=$RATTLE_DIR/local/libs`,
`W=$RATTLE_DIR/local/wgpu`, `R=$RATTLE_WS/library`, and
`libs="--library-crates core,os,access,heap,global,alloc,std"`, the command families are:

```sh
# library interface (per crate; add --interface/--codegen-interface for direct deps)
"$B" interface $libs --crate-name core --output "$L/core.rti" --codegen-output "$L/core.rtc" \
  "$R/core/src/lib.rt"
# library object (per crate; all earlier crates' interfaces; no --tests for the library)
"$B" object $libs --crate-name core --output "$L/core.object" --baseline "$R/core/src/lib.rt"

# wgpu_rattle: all 7 libs as --interface/--codegen-interface deps
"$B" interface $libs --crate-name wgpu_rattle --output "$W/wgpu_rattle.rti" \
  --codegen-output "$W/wgpu_rattle.rtc" $ifs "$RATTLE_WGPU_ROOT/src/lib.rs"
"$B" object $libs --crate-name wgpu_rattle --output "$W/wgpu_rattle.object" $ifs \
  --baseline "$RATTLE_WGPU_ROOT/src/lib.rs"
"$B" interface --tests $libs --crate-name wgpu_rattle --output "$W/wgpu_rattle_tests.rti" \
  --codegen-output "$W/wgpu_rattle_tests.rtc" $ifs "$RATTLE_WGPU_ROOT/src/lib.rs"
"$B" object --tests $libs --crate-name wgpu_rattle --output "$W/wgpu_rattle_tests.object" \
  $ifs --baseline "$RATTLE_WGPU_ROOT/src/lib.rs"

# smoke: libs + wgpu_rattle.rti/.rtc as deps; then link the object files
"$B" interface $libs --crate-name wgpu_rattle_smoke --output "$W/wgpu_rattle_smoke.rti" \
  --codegen-output "$W/wgpu_rattle_smoke.rtc" $ifs \
  --interface "$W/wgpu_rattle.rti" --codegen-interface "$W/wgpu_rattle.rtc" \
  "$RATTLE_WGPU_ROOT/tools/rattle-smoke/src/main.rs"
"$B" object $libs --crate-name wgpu_rattle_smoke --output "$W/wgpu_rattle_smoke.object" \
  $ifs --interface "$W/wgpu_rattle.rti" --codegen-interface "$W/wgpu_rattle.rtc" \
  --baseline "$RATTLE_WGPU_ROOT/tools/rattle-smoke/src/main.rs"
"$B" link $libs --crate-name wgpu_rattle_smoke --output "$W/wgpu_rattle_smoke.elf" --unproved \
  "$L/core.object" "$L/os.object" "$L/access.object" "$L/global.object" "$L/alloc.object" \
  "$L/heap.object" "$L/std.object" "$W/wgpu_rattle.object" "$W/wgpu_rattle_smoke.object"
```

(`$ifs` stands for `--interface "$L/core.rti" --codegen-interface "$L/core.rtc" …` for the
seven crates in build order. The `.cmd` files use absolute paths, so they are unambiguous.)

The manual commands below were run directly before the scripts existed (the scripts reproduce
them):

```sh
# 1. fork checkout (the original was a shallow sparse clone; setup.sh clones blobless,
#    full history, then detaches at the pinned commit)
git clone --depth 1 --filter=blob:none --sparse --branch arm64-macos \
  https://github.com/punnerud/rattle.git /Users/xiaojun/rattle
git -C /Users/xiaojun/rattle sparse-checkout set rattle/library

# 2. stage1 release assets (the lead's manual run used `gh release download`; setup.sh uses curl)
gh release download stage1-arm64-macos-2026-12-19 -R punnerud/rattle \
  --pattern 'stage1-bootstrap-arm64-macos' --pattern 'SHA256SUMS' --pattern 'stage1-bootstrap.crates'
cd /Users/xiaojun/rattle/release && shasum -a 256 stage1-bootstrap-arm64-macos
# 6678f0efbea0835b3f699e78c5ce998bcb02e249efb67bd01d89b92a89fa3829  stage1-bootstrap-arm64-macos

# 3. everything else is build.sh; the exact per-step argv is in build/rattle-arm64/logs/*.cmd
```

Two commands were tried and rejected during the investigation (kept as evidence of the
limits):

```sh
# target aarch64-macos -> exit 1
$B object $libs --crate-name wgpu_rattle --target aarch64-macos --output "$W/wgpu_rattle.arm64.object" \
  $ifs --baseline /Users/xiaojun/wgpu/src/lib.rs
# error: this compiler's assembler can't write code for `aarch64-macos`

# `build` (the all-in-one step) -> exit 1
$B build $libs --crate-name wgpu_rattle_smoke --output "$W/wgpu_rattle_smoke.elf" --unproved \
  core=$L/core.rti ... wgpu_rattle=$W/wgpu_rattle.rti \
  wgpu_rattle_smoke=/Users/xiaojun/wgpu/tools/rattle-smoke/src/main.rs,wgpu_rattle,std
# error: the bootstrap compiler doesn't have this step
```

## Results and timings

Host for all numbers: Apple M1, 8 cores, macOS 26.5.2, system bash 3.2.57; stage 1 runs
natively (one step at a time).

### First manual pass (before the scripts; lead session — phase-1 history)

| Step | Wall time |
|---|---:|
| `core` interface (single, first warm-up) | 1 m 28.1 s |
| library interfaces: `core` 114 s, `os` 3 s, `access` 0 s, `global` 2 s, `alloc` 6 s, `heap` 1 s, `std` 95 s | 3 m 41.9 s total |
| library objects: `core` 75 s, `os` 3 s, `access` 0 s, `global` 2 s, `alloc` 7 s, `heap` 2 s, `std` 79 s | 2 m 49.1 s total |
| `wgpu_rattle` interface / object | 1.877 s / 3.511 s |
| `wgpu_rattle --tests` interface / object | 1.873 s / 4.434 s |
| smoke interface / object | sub-second each (not separately timed) |
| smoke link | 0.395 s |
| rejected: `build` step | 0.013 s → error |
| rejected: `--target aarch64-macos` | immediate error, no output file |

The first smoke `object` attempt failed with `error: expected ';'` at `main.rs:28` because the
smoke source used an `if Extent3d { … }.max_mips(…)` struct literal in a condition; binding it
to `let e = Extent3d { … };` first fixed it. The committed `tools/rattle-smoke/src/main.rs`
is the fixed version. (`object` log labels retain their `local/logs/smoke-object.*` history;
the final run is exit 0.)

### Scripted rebuild (`build.sh --force`, 22:49 UTC — phase-1 history)

`/bin/bash ./scripts/rattle-arm64/build.sh --force` (the system bash 3.2, to prove the scripts
do not need GNU bash). `/bin/bash` 3.2.57; exit 0; final `RATTLE BUILD OK`; 21 of 21 steps built.

| Phase | Steps | Built | Time and per-step wall time |
|---|---:|---:|---|
| library interfaces | 7 | 7 | **217 s** — core 111, os 3, access 1, global 2, alloc 6, heap 1, std 93 |
| library objects | 7 | 7 | **163 s** — core 73, os 4, access 0, global 2, alloc 7, heap 1, std 76 |
| wgpu_rattle | 4 | 4 | **14 s** — interface 2, object 5, tests interface 2, tests object 5 |
| smoke | 3 | 3 | **1 s** — interface 1, object 0, link 0 |
| **total** | **21** | **21** | **399 s** (~6 m 39 s), including source hashing and copying |

This is the cold-cache path (`--force` ignores stamps). `/bin/bash` was used deliberately
(system bash 3.2, not GNU bash 5) to show the scripts do not need the optional GNU tools.
Compared with the pre-script snapshot: 21 library artifacts + smoke `.rti/.rtc` are
byte-identical; the 8 wgpu/smoke artifacts differ because `src/`/the smoke source changed
between the manual pass and the rebuild (see [Our source snapshot](#our-source-snapshot)).


### Cached re-run (`build.sh`, no `--force`)

The next `./scripts/rattle-arm64/build.sh` (shebang; 5.3 s wall, exit 0) found 18 of 21
stamps valid — all library and wgpu steps **cached** — and rebuilt only the 3 smoke steps
(2 s) because `tools/rattle-smoke/src/main.rs` had been edited at 22:52 (source hash
`6f1fdd…` → `2352e4c9…`). A further run then reported **21 of 21 steps cached, 0 built,
3 s wall, exit 0**; a run with `RATTLE_GNU_DIR=/nonexistent` (no GNU tools on `PATH`; system
BSD `find`/`sort`/`sed`/`awk`) also reused all 21 in 3 s. So the cache invalidates exactly
the dependent steps on a real source change, and a warm no-op costs ~3–5 s.

`build/rattle-arm64/logs/*.cmd` were rewritten on each run with the exact argv; the `.out` /
`.err` files are from the last execution of each step.

After another agent edited `src/tests.rs` at 23:05:45, a further `build.sh` run took **23 s**
and rebuilt the 4 wgpu steps (16 s) + the 3 smoke steps (2 s) while keeping all 14 library
steps cached — the source hash changed from `f0e86299…` to `1a44580c…`. That run produced the
phase-1 artifacts (now historical). A phase-1 no-op run (23:14:55) reported **0 built,
21 cached, 4 s wall, exit 0**; run-level console logs for all phase-1 runs are in
`build/rattle-arm64/run-logs/`.

**v0.9.0 rebuilds (current).** After the v0.9.0 usage-scope work landed (`usage_scope.rs` new;
`lib.rs` updated):

- a **154 s full rebuild** at **15:21:14** (current `summary.txt`; wgpu artifacts mtime
  15:21:32–15:23:47): all 14 library steps cached; the 4 wgpu steps rebuilt in 146 s
  (interface 16, object 58, tests interface 15, tests object 57) and the 3 smoke steps in 5 s
  (interface 1, object 1, link 3) → `src/` `53b190ba…`, smoke `077af64e…`, `RATTLE BUILD OK`.
  The summary was not overwritten by a later smoke-only run (copy:
  `run-logs/build-phase11.out`).
- earlier: v0.8.0 was 154 s full at 23:58:17; v0.7.0/v0.7.1 were 145 s full at 17:30:22
  (v0.7.1 did not rebuild); v0.6.1 143 s full at 14:56:22; v0.6 143 s full at 08:21:46;
  v0.5 100 s full at 03:39:15; phase-4 66 s full at 02:35:39; phase-3 52 s full at
  01:57:16; next-batch 46 s full (~01:13) then 6 s smoke-only at 01:16:39. Pre-fix v0.9.0
  stage-1 at 15:11:11 (151 s; `src/` `e3567ce8…`, before the F1 `is_all` fix;
  `run-logs/build-prefix-phase11.out`) is superseded and **not accepted**; only the 154 s
  build from `53b190ba…` is accepted. Pre-fix v0.6.1 stage-1 builds at 14:45:57
  (144 s; `src/` `0deb501e…`) and 14:51:46 (149 s; `src/` `eba33a36…`) are superseded and
  **not accepted** (`run-logs/build-prefix-phase7.out`, `build-prefix-phase7b.out`). Older
  logs are in `run-logs/` (`build-phase11.out`, `build-phase10.out`, `build-phase8.out`,
  `build-phase7.out`, `build-phase6.out`, `build-phase5.out`, …).

The 31-line `SHA256SUMS` was verified with `shasum -a 256 -c`. No `--force` cold rebuild was
run for v0.9.0 (the library is pinned and its 21 artifacts are unchanged; a cold full build
is ~6–7 min as measured in phase 1).

### Idempotent `setup.sh` on the existing state

`./scripts/rattle-arm64/setup.sh` re-verified the existing checkout and all three release
assets and reused the GNU tools env; ~6.2 s wall, no downloads, exit 0. The same run with
`--with-gnu-tools` reported the existing `~/.local/mamba/rattle` env (bash 5.3.0, GNU sed
4.10) and exited 0 (the fresh-creation branch was not needed).

### Clean-state checks (phase-1 snapshot; historical)

- A fresh blobless sparse clone of the fork (before the scripts existed) took **1 m 20 s** for
  `git clone --filter=blob:none --sparse --branch arm64-macos …`, **3 m 31.5 s** for
  `git sparse-checkout set rattle/library` (35 MB of library blobs over this network), then
  **0.16 s** to `git checkout --detach 5926ed3a…`. The resulting `core` source tree hash was
  identical to the existing `/Users/xiaojun/rattle` checkout:
  `7f656681e8a72710f6c69c7052d242fe58c43af05a1064a1d8023e3b24737ed6`.
- **`setup.sh` from a clean target** (`RATTLE_DIR=/tmp/rattle-setup-clean`, nonexistent):
  an earlier attempt hit a transient GitHub clone error (`fatal: expected flush after ref
  listing`); a 3-attempt clone retry was added to `setup.sh`. The next run cloned, enabled
  sparse `rattle/library`, detached at the pinned commit (`5926ed3a…`; the branch tip was
  `ff5cea23…` at that moment), and downloaded + verified `SHA256SUMS` and
  `stage1-bootstrap.crates`; the clone/sparse/pin took ~5 m 40 s on this network. The 110 MB
  stage1 download was still in progress at ~40 KB/s (≈7 MB in 3 min) when the test run was
  stopped, so the large-asset download over the *current* slow network was not timed to
  completion (the same assets were already downloaded and verified in the original setup
  run; `fetch_asset`'s download + SHA-256 + `mv` path was exercised for the two smaller
  assets). The clean checkout's `release/` was then seeded with the already-verified stage1
  binary (same pinned SHA-256) to run the clean-cache build below.
- **Cold build from the clean checkout**: `RATTLE_DIR=/tmp/rattle-setup-clean
  RATTLE_BUILD_DIR=/tmp/rattle-clean-build ./scripts/rattle-arm64/build.sh` (no cache; system
  bash 3.2) rebuilt all 21 steps and exited 0 in **435 s** (`library interfaces 234 s`,
  `library objects 180 s`, `wgpu 16 s`, `smoke 1 s`). `src/tests.rs` was edited at 23:05:45
  while this build was running, so the source hash read at its start (`f0e86299…`) was stale
  for the three `--tests` artifacts: 28 of 31 hashes matched the repo build, and
  `wgpu_rattle_tests.{rti,rtc,object}` were built from the newer tests. A repo `build.sh` run
  against the current `src/` (`1a44580c…`) then produced the same 31 hashes as the clean
  build — **`diff /tmp/rattle-clean-build/SHA256SUMS build/rattle-arm64/SHA256SUMS` is
  empty**. This also shows a cache-fingerprint caveat: do not edit `src/` while `build.sh`
  is running. Evidence kept in `build/rattle-arm64/clean-checkout-build/` (`summary.txt`,
  `SHA256SUMS`, `README.txt`) and the run-level console log
  `build/rattle-arm64/run-logs/clean-checkout-build.{out,err}`.
- Timing here is network-dependent; the 35 MB fetch is by far the slowest part of a clean
  setup. All build steps themselves are local CPU work.

### Artifacts

`build/rattle-arm64/` is generated: 31 artifacts (21 library files + 10 wgpu/smoke files),
`SHA256SUMS` (all 31 artifact hashes), `summary.txt` (the v0.9.0 154 s full rebuild), and
`logs/` (all `.out`/`.err`/`.cmd`). It also holds the evidence archive: `run-logs/` (run-level
console logs + `README.txt`), `clean-checkout-build/` (phase-1 history: `summary.txt`,
`SHA256SUMS`, `README.txt`), `proof/` (current v0.9.0 proved ELF + logs + `src/` +
`README.txt` + `SHA256SUMS`; historical `proof/phase-10/` (FULL archive: v0.8.0),
`proof/phase-9/` (FULL archive: v0.7.1 carried the v0.7.0 proof), `proof/phase-7/` (v0.6.1
record), `proof/phase-6/` (full archive), `proof/phase-5/`, `proof/phase-4/`, `proof/phase-3/`,
`proof/next-batch/`, `proof/final-batch/`, `proof/final-batch-first/`, `proof/batch-2/`,
`proof/batch-2-first/`, `proof/phase-1/`, `proof/lead-manual/`).

The hashes below are the **current v0.9.0 snapshot** (`src/` = `53b190ba…`, smoke =
`077af64e…`); `shasum -a 256 -c build/rattle-arm64/SHA256SUMS` passes (31 lines).

**Library artifacts** (`.rti` interface, `.rtc` codegen interface, `.object` baseline object):

| Crate | `.rti` bytes | `.rtc` bytes | `.object` bytes |
|---|---:|---:|---:|
| core | 1 107 265 | 517 518 | 13 292 550 |
| os | 4 198 | 1 274 | 45 307 |
| access | 7 531 | 791 | 244 |
| global | 1 909 | 545 | 956 |
| alloc | 170 011 | 25 535 | 725 013 |
| heap | 3 978 | 1 740 | 260 875 |
| std | 956 215 | 292 454 | 10 476 094 |

The 21 library files are byte-identical to the lead's manual build (SHA-256 of `core.rti`
`04bb4ab4…`, `core.object` `31fd958c…`, `std.rti` `6130d706…`, `std.object` `acf80c7c…`) and
never changed across the rebuilds (the library source is pinned; only wgpu/smoke changed).

**wgpu / smoke artifacts** (current v0.9.0 state; `src/` `53b190ba…`, smoke `077af64e…`):

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `wgpu_rattle.rti` | 1 327 162 | `b9dabef3d396a86d24ac14fe20974e1d21b5b69666b596ee478f269fd4771a2c` |
| `wgpu_rattle.rtc` | 438 057 | `b86cd4c21f1b23dd46447561eecf067a7a8b51f9cbee68bbabb5592d11d32fa3` |
| `wgpu_rattle.object` | 12 963 456 | `5480b432697de39ea00010d4f857820e0e9b177558bb1ebfe94b2c3af4884424` |
| `wgpu_rattle_tests.rti` | 1 329 802 | `fe9157d35ffcc268ea230119df3ce35a043223a701978003d0a1e0d2dfc3dd94` |
| `wgpu_rattle_tests.rtc` | 438 057 | `4bc5006d9cd4763924728022a392524a5d45b5907bfdbcd09b518530900f5bc8` |
| `wgpu_rattle_tests.object` | 13 103 558 | `f8053f6275e6639e5133e75ccfa0f717e86f2ab443665a7a5f53f0ca3e60bb98` |
| `wgpu_rattle_smoke.rti` | 301 | `75efc7de2a346de9bdd925fc11c00df278f6b5c118022e10c7aed402e2f96977` |
| `wgpu_rattle_smoke.rtc` | 214 | `767e5688e1f0bd978b2768fb07816488c696d17d8da29f3974a5205a21a2fb37` |
| `wgpu_rattle_smoke.object` | 226 124 | `7244d4aa960b8da34ec66e6ac286827cc1261aa3bb3cb85ee99ecbd36591f55a` |
| `wgpu_rattle_smoke.elf` | 4 799 616 | `d2feec7b09170d093b0a862217d6e4ad6f3a20b9d804489a4a0108ab9b2c4f09` |

The current smoke ELF is `ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), static-pie
linked, BuildID[xxHash]=438500924fc59662, not stripped`, 4 799 616 bytes, SHA-256
`d2feec7b…`; it **exited 0 under qemu-x86_64 via `run-linux.sh`** (15:46). Previous smoke
ELFs (all exit 0): phase-10/v0.8.0 `bebefbd1…` (4 674 264 B, BuildID `6cec3bda…`),
phase-9/v0.7.1 `10e7e71a…` (4 585 800 B, BuildID `9d46ed9d…`), phase-7 `9fa97084…`
(4 517 224 B, BuildID `66ea959c…`), phase-6 `b78c22a4…` (4 099 832 B, BuildID
`779e7e2d…`), phase-5 `22360033…` (2 869 808 B, BuildID `c9592d72…`), phase-4 `d8213451…`
(1 197 512 B, BuildID `73387214…`), phase-3 `287ebce4…` (717 096 B, BuildID `a55f8f8f…`),
next-batch `f986f3b2…` (668 352 B, BuildID `0cdee809…`), final-batch `6a8beb4d…` (523 744 B,
BuildID `94073e45…`), final-batch-first `843a2363…` (460 864 B, BuildID `f592cba5…`),
batch-2 `3a1e2291…` (432 856 B, BuildID `41ecbe75…`), batch-2-first/phase-1 `562994b7…`
(365 872 B, BuildID `b2af2885…`), manual pass `654fac…` (330 360 B, BuildID `4ad9b04b…`).
The intermediate `*.object` files are Rattle objects, not ELF relocatables: `file` reports
`data`.

**Historical hashes (files overwritten; recorded here / in earlier `summary.txt`).**

- **phase-10 / v0.8.0** (`src/` `607d13dd…`, smoke `115eca05…`): wgpu `wgpu_rattle.rti`
  1 292 126 / `e5eb1d59…`, `.rtc` 422 633 / `e93f10aa…`, `.object` 12 792 170 / `dc19e2da…`;
  tests `.rti` 1 294 766 / `742d19c4…`, `.rtc` 422 633 / `c0421ec6…`, `.object` 12 932 272 /
  `ee447168…`; smoke `.object` 215 141 / `7d7c9265…`, ELF 4 674 264 / `bebefbd1…`, proved
  ELF `6647c9ff…` (2 414 080 B) — **FULL archive** in `proof/phase-10/` (binary + src + logs).
- **phase-9 / v0.7.1** (same as v0.7.0; `src/` `7ed15807…`, smoke `efd5bcbc…`): wgpu
  `wgpu_rattle.rti` 1 264 023 / `e8d64fbc…`, `.rtc` 412 988 / `aaec3b9c…`, `.object`
  12 519 594 / `7a33cf12…`; tests `.rti` 1 266 655 / `827c88a9…`, `.rtc` 412 988 /
  `f4b96c40…`, `.object` 12 659 696 / `7c94de8f…`; smoke `.object` 210 522 / `c27449cb…`,
  ELF 4 585 800 / `10e7e71a…`, proved ELF `319ff44d…` (2 362 336 B) — **FULL archive** in
  `proof/phase-9/` (binary + src + logs; carried through v0.7.1).
- **phase-7 / v0.6.1** (`src/` `8fc3b92d…`, smoke `3858904d…`): wgpu `wgpu_rattle.rti`
  1 259 667 / `1460d055…`, `.rtc` 411 422 / `06c22c75…`, `.object` 12 397 312 / `7ddd6738…`;
  tests `.rti` 1 262 315 / `c29a73a9…`, `.rtc` 411 422 / `9973c127…`, `.object` 12 537 414 /
  `d7368149…`; smoke `.object` 207 203 / `0e00976f…`, ELF 4 517 224 / `9fa97084…`, proved
  ELF `6f588ad3…` (2 323 616 B) recorded in `proof/phase-7/` (record only).
- **phase-6 / v0.6 Naga-IR** (`src/` `08cf9918…`, smoke `0b10e549…`): wgpu `wgpu_rattle.rti`
  1 232 266 / `65b8e957…`, `.rtc` 403 445 / `2c3c7c4e…`, `.object` 11 670 758 / `e899bfcb…`;
  tests `.rti` 1 234 906 / `56039328…`, `.rtc` 403 445 / `dedd8536…`, `.object` 11 810 860 /
  `8999b22d…`; smoke `.object` 203 886 / `c55be06c…`, ELF 4 099 832 / `b78c22a4…`, proved
  ELF `a3d6a8fd…` (2 143 080 B) — **FULL archive** in `proof/phase-6/` (binary + src + logs).
- **phase-5 / v0.5 WGSL semantics** (`src/` `60efeaef…`, smoke `452275f5…`): wgpu
  `wgpu_rattle.rti` 942 809 / `17310156…`, `.rtc` 319 114 / `ad2b7975…`, `.object` 8 427 019
  / `a9507853…`; tests `.rti` 945 449 / `00719553…`, `.rtc` 319 114 / `877a6fce…`, `.object`
  8 567 538 / `246c4ce5…`; smoke `.object` 176 489 / `31d8ed2f…`, ELF 2 869 808 /
  `22360033…`, proved ELF `1562b593…` (1 332 712 B) recorded in `proof/phase-5/` (binary not
  preserved).
- **phase-4 / phase-2/3-completion** (`src/` `e1c19ce7…`, smoke `2e110815…`): wgpu
  `wgpu_rattle.rti` 776 648 / `a458c112…`, `.rtc` 277 102 / `becda7c2…`, `.object` 4 889 831
  / `e7f84613…`; tests `.rti` 779 288 / `4ce88afe…`, `.rtc` 277 102 / `f43ad740…`, `.object`
  5 030 350 / `a0806c09…`; smoke `.object` 154 161 / `449ef5cb…`, ELF 1 197 512 /
  `d8213451…`, proved ELF `2cf62fe4…` (635 912 B) recorded in `proof/phase-4/` (binary not
  preserved).
- **phase-3** (`src/` `a77dc59b…`, smoke `fc070fd5…`): wgpu `wgpu_rattle.rti` 609 167 /
  `ae7fb10c…`, `.rtc` 201 006 / `d3bd5b66…`, `.object` 3 320 500 / `243fb921…`; tests
  `.rti` 611 807 / `4dba9a4a…`, `.rtc` 201 006 / `5d3bb1cc…`, `.object` 3 461 019 /
  `4ea3eca0…`; smoke `.object` 129 971 / `91a852d1…`, ELF 717 096 / `287ebce4…`, proved ELF
  `e916271e…` (383 480 B) recorded in `proof/phase-3/` (binary not preserved).
- **next-batch** (`src/` `1fdd16bd…`, smoke `b4667d04…`): wgpu `wgpu_rattle.rti` 488 586 /
  `71ffc045…`, `.rtc` 163 555 / `4d2d0d70…`, `.object` 2 738 824 / `01ce5df9…`; tests
  `.rti` 491 226 / `92a17c4c…`, `.rtc` 163 555 / `bb7d2615…`, `.object` 2 879 359 /
  `b7eede78…`; smoke `.object` 111 357 / `dc05d46e…`, ELF 668 352 / `f986f3b2…`, proved ELF
  `6cdac30d…` (360 896 B) recorded in `proof/next-batch/` (binary not preserved).
- **final-batch** (`src/` `8084e13a…`, smoke `b5c473c1…`) and **final-batch-first** (`src/`
  `8084e13a…`, smoke `97752894…`): the 6 wgpu artifacts were `wgpu_rattle.rti` 395 087 /
  `160c9b0a…`, `.rtc` 134 046 / `4656c090…`, `.object` 2 137 425 / `3665a424…`;
  tests `.rti` 397 727 / `9f9e64a0…`, `.rtc` 134 046 / `2f7b19f8…`, `.object` 2 277 944 /
  `e96b63e0…`. Smoke: final-batch `.object` 87 862 / `e0df85d3…`, ELF 523 744 / `6a8beb4d…`,
  proved ELF `d6ce51c7…` (295 592 B) recorded in `proof/final-batch/`; final-batch-first
  `.object` 73 859 / `39b82c38…`, ELF 460 864 / `843a2363…`, proved ELF `1187e90b…`
  (264 976 B) in `proof/final-batch-first/`.
- **batch-2 extended smoke** (`src/` `ee8a7aee…`, smoke `3b7460ef…`): wgpu `wgpu_rattle.rti`
  262 862 / `c6f2dbbf…`, `.rtc` 93 224 / `a965f4eb…`, `.object` 1 463 438 / `4b9b2224…`;
  tests `.rti` 265 502 / `abf10f1f…`, `.rtc` 93 224 / `2dc6679f…`, `.object` 1 604 246 /
  `968d79cb…`; smoke `.object` 62 155 / `41b4cf1f…`; smoke ELF 432 856 / `3a1e2291…`;
  proved ELF `0b230298…` (247 768 B) recorded in `proof/batch-2/` (binary not preserved).
- **batch-2-first** (`src/` `ee8a7aee…`, smoke `2352e4c9…`): same 6 wgpu artifacts as
  batch-2; smoke `.object` 44 494 / `298486a4…`; smoke ELF 365 872 / `562994b7…`; proved ELF
  `77043f08…` (234 248 B) in `proof/batch-2-first/`.
- **phase 1** (`src/` `1a44580c…`): wgpu/smoke were `wgpu_rattle.rti` 171 369 / `1a35e7e4…`,
  `.rtc` 59 963 / `370d5ac4…`, `.object` 964 321 / `fed693fd…`; tests `.rti` 174 009 /
  `1c8d0dde…`, `.rtc` 59 963 / `20f81609…`, `.object` 1 108 270 / `0fa1c871…`; smoke
  `.object` 44 494 / `e7e9cb72…`; smoke ELF `562994b7…`; proved ELF `229b0083…` (230 152 B)
  in `proof/lead-manual/` and `proof/phase-1/`.

## Running the x86-64 ELF (qemu in an arm64 Linux VM)

Because the output is x86-64 Linux, it cannot run natively on this Mac. The recorded way to
execute it is **QEMU user-mode emulation inside an arm64 Alpine Linux VM** — no Rosetta and no
x86 hardware. This part is optional: `setup.sh` and `build.sh` never use the VM.

The VM used in this session (Lima 2.3.1; created 2026-12-19 after the build artifacts existed):

| Property | Value |
|---|---|
| Lima / `limactl` | Lima v2.3.1; `limactl` at `~/.local/lima/bin/limactl` (Darwin-arm64 release tarball) |
| Instance | `rattle-alpine`, `template:alpine`, created with `--cpus=2 --memory=2 --disk=8`, mounts `/Users/xiaojun/wgpu:w` and `/Users/xiaojun/rattle:w`; resized to 4 CPUs / 6 GiB (next-batch, phase-3), then 4 CPUs / 8 GiB (phase-4), then **4 CPUs / 12 GiB** for v0.5, v0.6, v0.6.1, v0.7.0/v0.7.1, v0.8.0 and v0.9.0 (`limactl list`: CPUS 4, MEMORY 12GiB) |
| Guest | Alpine Linux 3.24.4, `Linux … aarch64` (kernel 6.18.60-0-virt), 2 vCPUs / 2 GiB at creation (4 vCPUs / 12 GiB now) |
| Emulator | `qemu-x86_64` 11.0.5-r0 from Alpine (`/usr/bin/qemu-x86_64`) |
| ELF run | manual-pass 330 360 B `654fac…`; phase-1 / batch-2-first 365 872 B `562994b7…`; batch-2 432 856 B `3a1e2291…`; final-batch-first 460 864 B `843a2363…`; final-batch 523 744 B `6a8beb4d…`; next-batch 668 352 B `f986f3b2…`; phase-3 717 096 B `287ebce4…`; phase-4 1 197 512 B `d8213451…`; phase-5 2 869 808 B `22360033…`; phase-6 4 099 832 B `b78c22a4…`; phase-7 4 517 224 B `9fa97084…`; phase-9/v0.7.1 4 585 800 B `10e7e71a…`; phase-10/v0.8.0 4 674 264 B `bebefbd1…`; **current v0.9.0 4 799 616 B `d2feec7b…`** — **all exit 0** |

One-time setup commands (as recorded; network is needed for the Alpine image and `apk`):

```sh
export PATH="$HOME/.local/lima/bin:$PATH"
limactl create --name rattle-alpine --tty=false --cpus=2 --memory=2 --disk=8 \
  --mount=/Users/xiaojun/wgpu:w --mount=/Users/xiaojun/rattle:w template:alpine
limactl start rattle-alpine --tty=false
limactl shell rattle-alpine -- sudo apk add --no-cache qemu-x86_64
```

(A fresh VM for the current 36-module proof should be created with `--cpus=4 --memory=12` —
that is what `prove.sh`'s printed setup instructions now use. The recorded VM was created
2 GiB / 2 CPU and later resized; `prove.sh` refuses a guest below 11,000,000 kB (~12 GiB)
with exit 2 and resize commands.)

**VM sizing, OOM history, and the prove.sh memory guard.** The 19-module (next-batch) proof
OOM-killed the 2 GiB / 2 CPU VM (exit 137 at 397 s, during the theorem phase; see
[Recorded results](#recorded-results)). The VM was resized to **4 CPUs / 6 GiB**, where the
next-batch proof (292 s) and the 23-module phase-3 proof (400 s) succeeded; it was then
raised to **4 CPUs / 8 GiB** for the 27-module phase-4 proof (524 s, guest MemTotal
8123708 kB), and to **4 CPUs / 12 GiB** for the 30-module v0.5 proof (792 s), the 33-module
v0.6 proof (1150 s), the 35-module v0.6.1 proof (1205 s), the 35-module v0.7.0 proof
(1218 s), the 35-module v0.8.0 proof (1279 s) and the 36-module v0.9.0 proof
(1292 s; guest MemTotal 12231984 kB, no `antt: memory is short` warnings). A 6 GiB or 8 GiB
VM is no longer proven sufficient for the current proof.
`scripts/rattle-arm64/prove.sh` has a **preflight memory guard** before the proof run:
it reads the guest's `MemTotal` (`awk '/^MemTotal:/{print $2}' /proc/meminfo`); if that is
below **11,000,000 kB** (~10.5 GiB — a 12 GiB VM reports 12,231,984 kB here, an 8 GiB VM
8,123,708 kB, a 6 GiB VM 6,063,432 kB, and the default 2 GiB VM 1969 MB, ≈2,000,000 kB), it
prints a clear error explaining that the current 36-module proof needs 12 GiB (an 8 GiB VM
is no longer proven sufficient; the 19-module next-batch proof was OOM-killed on the default
2 GiB VM), shows the exact remediation below, and **exits 2**. It never auto-resizes the VM.
The remediation it prints:

```sh
limactl stop rattle-alpine
limactl edit rattle-alpine --memory 12 --cpus 4
limactl start rattle-alpine
```

`prove.sh`'s printed VM setup instructions now create the VM with `--cpus=4 --memory=12`;
an existing smaller VM (e.g. the recorded 2 GiB-created one, or the 6/8 GiB ones used for
next-batch, phase-3 and phase-4) must be resized as above before the proof run. A passing
preflight is recorded in `proof-summary.txt` (`VM memory preflight: guest MemTotal … >= … kB;
OK`), and `scripts/rattle-arm64/prove.sh --preflight` runs only the VM/guest-tool/memory
checks (no proof crate generation, no proof run) and exits 0. The accepted v0.9.0
proof-summary line reads `VM memory preflight: guest MemTotal 12231984 kB (~11.67 GiB) >=
11000000 kB; OK` (threshold 11,000,000 kB since the v0.5 follow-up).

The recorded run, which exited 0 (lead's direct run; the ELF was the manual-pass build,
SHA-256 `654fac…`):

```sh
limactl shell rattle-alpine -- qemu-x86_64 /Users/xiaojun/rattle/local/wgpu/wgpu_rattle_smoke.elf
# -> exit code 0  (the lead's run printed smoke_exit=0)
```

or, through the checked-in helper (default: `build/rattle-arm64/wgpu_rattle_smoke.elf`):

```sh
scripts/rattle-arm64/run-linux.sh
# == running x86-64 Rattle output via qemu-x86_64 in Lima VM 'rattle-alpine' ==
#   ...
#   exit code 0 (the program returned success)
```

The smoke ELF changed with each smoke extension: `562994b7…` (365 872 B) from phase 1
through batch-2-first, `3a1e2291…` (432 856 B) for batch-2 extended smoke, `843a2363…`
(460 864 B) for final-batch-first, `6a8beb4d…` (523 744 B) for final-batch, `f986f3b2…`
(668 352 B) for next-batch, `287ebce4…` (717 096 B) for phase-3, `d8213451…` (1 197 512 B)
for phase-4, `22360033…` (2 869 808 B) for phase-5, `b78c22a4…` (4 099 832 B) for phase-6,
`9fa97084…` (4 517 224 B) for phase-7, `10e7e71a…` (4 585 800 B) for phase-9/v0.7.1, and
`bebefbd1…` (4 674 264 B, BuildID `6cec3b3da…`) for phase-10/v0.8.0, and the current
`d2feec7b…` (4 799 616 B, BuildID `438500924fc59662`) for v0.9.0. `run-linux.sh` ran the
current artifact at 15:46 → exit 0; all
earlier ELFs also exited 0. The `run-linux.sh` error paths were exercised too: missing VM →
setup instructions + exit 2; missing `limactl` → instructions + exit 1; non-x86-64 ELF
(`/bin/ls`) and missing ELF → clear error.

`run-linux.sh [ELF]` checks/prints setup instructions if `limactl`, the VM, `qemu-x86_64`
inside the VM, or the ELF inside the VM is missing; it starts a stopped VM, refuses a
non-x86-64 ELF, passes through the VM's exit code, and prints the ELF path + SHA-256 it ran.
The recorded VM mounts `$RATTLE_WGPU_ROOT` and `$RATTLE_DIR` writable at the same paths, so
`build/rattle-arm64/wgpu_rattle_smoke.elf` and `$RATTLE_DIR/local/wgpu/wgpu_rattle_smoke.elf`
are both visible inside it (`run-linux.sh` prefers the `build/` copy, falls back to the
`local/wgpu` one). Environment overrides: `RATTLE_LIMA_VM` (default `rattle-alpine`),
`RATTLE_LIMACTL`.

**What the exit 0 means and does not mean.** The smoke `main` returns 0 only if its checks
(extent/mip math, format table, texture/buffer/binding/copy/pass/WGSL parsing, semantics,
interface and const-eval, IR lowering and validation, emit/roundtrip pipeline, the switch
roundtrip path, the v0.8.0 directive roundtrip + `primitive_index` gating negative, and the
v0.9.0 usage-scope block (inclusive add/query, incompatible add rejection, is_empty) —
parse → semantics → lower → validate → emit → re-parse/re-compile) all match. So this is real evidence that the compiled program behaves as intended on x86-64
Linux under QEMU user-mode emulation. It is **not** native arm64 execution, **not** a Rattle
memory-safety verdict or AnTT proof, and **not** a general correctness result. QEMU emulation
is a run, not a proof; it also does not make the ELF runnable natively on macOS.

`run-linux.sh` accepts any x86-64 ELF produced by this workflow; `wgpu_rattle_tests.object`
has no `main` and is not runnable (test bodies were compiled, not executed).

## v0.9.0 usage-scope compatibility layer (current)

**v0.9.0 (2026-12-21 ~15:00–15:45) adds the whole-resource usage-scope compatibility layer.**

- **New module `src/usage_scope.rs` (module 36)**: `BufferUses` (16 flags) and `TextureUses`
  (19 flags), `INCLUSIVE` / `EXCLUSIVE` masks, `is_invalid` (`any(exclusive) && popcount != 1`,
  plus the seven-combination depth/stencil `valid_ds` override), and a whole-resource
  `UsageScope` with add/merge/query/clear and `ResourceUsageCompatibilityError`. No
  selectors / HAL tracking yet.
- **Cargo suite** (`cargo test --locked`): **2031 passed = 2021 unit/integration across 47
  targets + 10 doc-tests**, 0 failed, 4 ignored; independent audit oracles **172** (incl.
  `tests/phase11_audit.rs` **15** probes). These Cargo tests are outside the Rattle proof
  crate and are not Rattle evidence.
- **Front end rebuilt**: `docs/rattle_core.wasm` 905 608 B, SHA-256
  `90a2f040208c3bde9c7f44d89aed7ecb28d5548dac27d56a57eec3e19a092564` (wgpu-rattle 0.9.0;
  10 presets, 12 wasm tests, 250-check Chrome run). `VERSION` is 0.9.0.
- **Audit F1 fixed**: `is_all()` was `self == KNOWN` and returned false with retained unknown
  bits; both `is_all` implementations now follow bitflags 2.x `contains(all())` semantics (the
  `is_all_ignores_retained_unknown_bits_like_bitflags_2` regression test was added).

**Verified for v0.9.0.** `src/` tree hash `53b190ba…`; smoke `077af64e…`; proof crate 37 `.rs`
`a7d6cd90…` (`main.rs` 26 087 B); proved ELF **2 434 704 B, `87073224…`, BuildID
`bc2cdf68fe6ef467`**, 1292 s run from 2026-12-21 15:23:55, `qemu-x86_64` exit 0; stage-1
**154 s** full at 15:21:14 → smoke ELF 4 799 616 B `d2feec7b…` BuildID `438500924fc59662`;
`build/rattle-arm64/SHA256SUMS` 31/31 OK; `build/rattle-arm64/proof/SHA256SUMS` 262/262 OK
(includes the 44-file `phase-10/` archive); every module file cmp-identical and `main.rs`
regenerates exactly.

**Pre-F1 rejected — NOT accepted.** Before the F1 `is_all` fix: stage-1 at 15:11:11 ran 151 s
from `src/` `e3567ce8…`, producing the **pre-F1 rejected** smoke ELF **4 799 616 B,
`77a8e52e…` (SHA-256 `77a8e52e30e1904f05e323ab38e30941e34ae1405f249a2f09cacb673afd7b04`),
BuildID `21999561b779e134`** — NOT accepted; a proof attempt started 15:15:28 from
`e3567ce8…` (proof crate `8fc7c7ed…`) did not finish. Superseded; artifacts overwritten.
**Accepted post-F1**: smoke ELF 4 799 616 B, `d2feec7b…`, BuildID `438500924fc59662`, from
`src/` `53b190ba…`; proved ELF 2 434 704 B, `87073224…`, BuildID `bc2cdf68fe6ef467`.

**Boundaries** are the same as below: the proved artifact is the x86-64 Linux ELF from the
36-module single-crate snapshot; the wasm lab is a demo artifact (no Rattle analysis over
wasm32), and the JS labs are teaching mirrors, not the Rust validators.

## v0.8.0 WGSL directives + extension gating (historical)

**v0.8.0 (2026-12-20 ~23:40 – 2026-12-21 00:22) adds WGSL module directives and extension
gating end to end.**

- **Module directives**: `enable <extension>;`, `requires <extension>;` and
  `diagnostic(<severity>, <rule>);` are parsed before all declarations, semantically checked,
  carried in `Module::directives`, validated, emitted first and round-tripped.
- **Extension gating**: `primitive_index` now requires `enable primitive_index;` (closes the
  phase-5 F3 gap); `clip_distances`, `linear_indexing` (`global_invocation_index` /
  `workgroup_index`) and the `subgroups` built-ins are gated too. Scalar `f16` / `f64` / `i64`
  / `u64` stay ungated (documented omission).
- **Front end rebuilt**: `docs/rattle_core.wasm` 905 608 B, SHA-256
  `8f58dd3211ad9372aeef15e24163f736fd7b829dcf1a814d68b1a25cd1bff8fa`
  (wgpu-rattle 0.8.0; 10 presets incl. `directives` and `directive-gating`; 12 wasm tests;
  250-check headless-Chrome run). `VERSION` is 0.8.0.
- **Cargo suite** (`cargo test --locked`): **1974 passed = 1964 unit/integration across 45
  targets + 10 doc-tests**, 0 failed, 4 ignored; independent audit oracles **157** (incl.
  `tests/phase10_audit.rs` **12** probes). These Cargo tests are outside the Rattle proof
  crate and are not Rattle evidence.

**Verified for v0.8.0.** `src/` tree hash `607d13dd…`; smoke `115eca05…`; proof crate 36 `.rs`
`bed7330d…` (`main.rs` 24 737 B); proved ELF **2 414 080 B, `6647c9ff…`, BuildID
`f22586f9ee1ae8db`**, 1279 s run from 2026-12-21 00:00:56, `qemu-x86_64` exit 0; stage-1
**154 s** full at 23:58:17 → smoke ELF 4 674 264 B `bebefbd1…` BuildID `6cec3bda9db5ef05`;
`build/rattle-arm64/SHA256SUMS` 31/31 OK; `build/rattle-arm64/proof/SHA256SUMS` 217/217 OK
(now includes the 44-file `phase-9/` archive); every module file cmp-identical and `main.rs`
regenerates exactly.

**Pre-fix v0.8.0 runs — not accepted.** Stage-1 at 23:49:36 was 150 s from `src/`
`24d9c614…`; a proof attempt started 23:52:15 from `24d9c614…` (proof crate `27efcb67…`) did
not finish. Superseded; artifacts overwritten.

**Boundaries** are the same as below: the proved artifact is the x86-64 Linux ELF from the
35-module single-crate snapshot; the wasm lab is a demo artifact (no Rattle analysis over
wasm32), and the JS labs are teaching mirrors, not the Rust validators.

## v0.7.1 front-end only (historical): the v0.7.0 proof carried forward unchanged

**v0.7.1 (2026-12-20 ~18:38–19:01) is a front-end demo + version patch.** The compiled core
source and the Rattle evidence are **unchanged from v0.7.0**; neither `build.sh` nor
`prove.sh` was rerun for the version bump:

| Item | v0.7.1 (same as v0.7.0) |
|---|---|
| `src/` tree hash | `7ed15807…` (37 `.rs` = 35 modules + `lib.rs` + `tests.rs`) |
| smoke tree | `efd5bcbc…` (22 142 B) |
| proof crate | 36 `.rs`, tree `fb5e4bd3…`, `main.rs` 24 178 B |
| proved ELF | 2 362 336 B, SHA-256 `319ff44d…`, BuildID `f2b15ae6d652d60c` — 1218 s run (17:32:55), `qemu-x86_64` exit 0 |
| stage 1 | 145 s full at 17:30:22 → smoke ELF 4 585 800 B, `10e7e71a…`, BuildID `9d46ed9d98a6657a` |
| proof manifests | `proof/SHA256SUMS` 173 lines; all 173 verify |

Re-verified for v0.7.1 without rerunning the proof: `src/` tree hash still `7ed15807…`;
smoke `efd5bcbc…`; proof crate `fb5e4bd3…`; `build/rattle-arm64/SHA256SUMS` 31/31 OK;
`build/rattle-arm64/proof/SHA256SUMS` 173/173 OK; proved ELF SHA-256 `319ff44d…`;
`qemu-x86_64` exit 0. (While checking, the top-level `proof/SHA256SUMS` `README.txt` entry
was stale because `proof/README.txt` had been amended after the last regeneration; the
manifest was regenerated over the same files — the README entry is the only changed line,
no proof artifact changed — and all 173 lines verify.)

**Cargo tests and auditor probes at v0.7.1 (context — not Rattle evidence).**

| Surface | v0.7.1 |
|---|---|
| Root Cargo suite (`cargo test --locked`) | **1935 passed** = **1925** unit/integration across **44 targets** + **10** doc-tests; 0 failed, 4 ignored |
| Independent audit oracles | **145** = `validation_oracle` 21 + phase audits 124; includes the new `tests/phase9_audit.rs` **8** probes |

The root suite's 44 test targets include the auditor's new `tests/phase9_audit.rs` (8
probes: version discipline, wasm artifact ABI/size/exports, WGSL Compiler Lab page, 3-lab
wiring and 45 preset tables, byte-cost regression, rattle-wasm crate/build-script contract,
lab docs/links, carried-forward core/proof snapshot). These Cargo tests are **outside** the
Rattle proof crate (`src/tests.rs` and Cargo integration tests are excluded from
`prove.sh`), and the audit probes are not Rattle evidence.

**What v0.7.1 adds (front end only):**

- **`docs/wgsl-lab.html`** (+ `wgsl-lab.css`, `wgsl-lab.js`, `wgsl-lab.md`) — a standalone
  "WGSL Compiler Lab": the **real** Rust `wgpu-rattle` pipeline compiled to WebAssembly
  (`compile_wgsl` / `roundtrip_wgsl` behind raw exports `alloc`, `dealloc`, `compile`,
  `result_len`, `free_result`, `version_ptr`, `version_len`), rendering tokens, AST,
  semantics, IR, validation, emitted WGSL, round-trip diff and errors produced by the
  actual compiler.
- **`docs/rattle_core.wasm`** — **883 796 B, SHA-256
  `97de34da83db5c169c22e13e8d74795b1319751a2982b247ae851a73fee3203b`**;
  `wasm32-unknown-unknown` release (opt-level=z, LTO, strip), built from this `src/` by
  `scripts/build-wasm.sh` (wgpu-rattle `0.7.1`). `scripts/build-wasm.sh --check` reproduced
  exactly 883 796 B / `97de34da…` (docs copy and src hash unchanged). The build passes
  `-A arithmetic_overflow` for the guarded `>> 32` helpers that are dead code on 32-bit
  wasm; root `src/` is not changed.
- **`tools/rattle-wasm/`** — the raw wasm bridge crate (ABI, report JSON, AST/IR/validation
  serializers, native report CLI, 10 Cargo tests, headless-Chrome acceptance + screenshots)
  and **`scripts/build-wasm.sh`** (build → `docs/rattle_core.wasm`; `--check` builds only).
- **`docs/labs.js`** — **3 new interactive validation labs** as independent JavaScript
  teaching mirrors next to `docs/demo.js`: **Texture View Lab** (`validate_texture_view`,
  its 15 ordered checks and resolved `TextureViewInfo`), **Vertex Layout Lab**
  (`validate_vertex_buffers` / `_steps`), **Render Pipeline Lab**
  (`validate_render_pipeline_state` and its sub-validators). They are a teaching model,
  **not** the Rust validators and **not** a proof; the Rust validators in `src/` (and
  Rattle's verdict over them) are authoritative.
- **`VERSION` = 0.7.1**, Cargo.toml / Cargo.lock version strings, and refreshed
  docs/demos. No `src/` or `tools/rattle-smoke/` change.

**Boundaries.** The wasm module is a front-end demonstration artifact: it is **not** a
Rattle verdict target (the proved artifact remains the x86-64 Linux ELF built from the same
`src/`), and no Rattle analysis was run over `wasm32-unknown-unknown`. The JS labs are not
evidence for memory safety or validator correctness beyond their own modeling. The v0.7.0
proof was the current Rattle evidence through v0.7.1 (carried forward unchanged because the
source tree hash was identical); it is now superseded by the v0.8.0 proof above and archived
in `proof/phase-9/`.

## Full Rattle proved verdict

`prove.sh` adds a second, stronger result that `build.sh` cannot give: a **real Rattle
`--proved` run (bodies + theorem + verdict)** on the same Rust-dialect code, using the
official prebuilt **full** Rattle distribution for x86-64 Linux. It runs inside the same
Alpine arm64 Lima VM under `qemu-x86_64` (the full compiler is x86-64).

### Three levels, do not conflate them

| Level | Command | Compiler | Steps | Evidence | What it establishes |
|---|---|---|---|---|---|
| stage 1 compile (unproved) | `build.sh` | native arm64 stage 1 from the fork release | `interface` / `object --baseline` / `link` | exit 0; x86-64 objects + ELF | parses / type-checks, lowers to x86-64 Rattle objects, links — **no verdict, no proof** |
| full Rattle `--proved` | `prove.sh` | official full Rattle, x86-64 Linux, upstream `3237c149…` (under qemu) | `bodies` + `theorem` + `verdict` | exit 0; non-empty verdict; proved ELF; binary runs exit 0 | **Rattle memory-safety verdict for the Rust-dialect crate**; a proof-carrying x86-64 static-pie ELF |
| AnTT functional contracts | (not run) | — | `--spec` / `--antt` + proofs | — | **not done**: the proof crate has no `specs/` or `proofs/`; no functional correctness, termination or panic-freedom is proved |

Rattle's memory-safety verdict means the Rust-dialect functions have no undefined behaviour
for any input and any thread schedule (checked arithmetic, indexing and casts become aborts
rather than UB). It does not prove functional correctness or termination
(cf. [`docs/rattle-port-guide.md`](rattle-port-guide.md)). The stage 1 path remains unproved;
`prove.sh` uses the separate full compiler and does not touch or validate stage 1's output.

### Provenance of the full Rattle distribution

| Item | Value |
|---|---|
| Source | [mikamika06/rattleup](https://github.com/mikamika06/rattleup) release `rattle-3237c1496` (official prebuilt full Rattle for x86-64 Linux) |
| Asset | `rattle-x86_64-linux.tar.zst`, 924 747 905 bytes, SHA-256 `71fce15c5c67b74e81a5236d9e5d1a3018adb6ad7244cd82bafa6cd810b3d78f` |
| `.sha256` / `BUILD-INFO` | pinned SHA-256 `0e3a3497…` / `2dedb236…` (same content as the release assets) |
| Upstream Rattle | commit `3237c1496bb7566637d2bacf51c67d8c984d4e56` (2026-12-17; the upstream commit the repo README pins) |
| `BUILD-INFO` | `compiler_sha256` `f33002fb…` (= `bin/rattle.real`), `checked_sha256` `5e7eba55…` (= `checked.tar.gz`), bootstrapped 2026-12-18 18:46:28Z → 22:21:35Z, packaged 22:28:02Z, rattleup commit `9e70ea86…`, rustc 1.99.0-nightly, bazel 9.3.1, Ubuntu 24.04.5, AMD EPYC 7B13 |
| Extracted | `$RATTLE_DIR/local/full-rattle` (3.7 GB; `bin/rattle.real` is the x86-64 compiler; `bin/rattle-run` and `toolchain/` included) |

`prove.sh` re-verifies `bin/rattle.real`, `checked.tar.gz` and the `BUILD-INFO` upstream
commit on every run. The x86-64 `bin/rattle` from the tarball is kept as `bin/rattle.real`;
`prove.sh` writes `bin/rattle` as a `/bin/sh` wrapper
`exec /usr/bin/qemu-x86_64 <...>/bin/rattle.real "$@"`, which `rattle-run` calls inside the VM.

`prove.sh` downloads / extracts the release if missing: the tarball, `.sha256` and
`BUILD-INFO` are fetched from the release URL into `$RATTLE_FULL_RELEASE_DIR` (default
`~/.local/rattle-linux`) and verified against the pins; extraction needs `zstd` (the optional
micromamba env provides it; `env.sh` puts it on PATH) and takes a while; 3.7 GB extracted.
In this session the distribution was already downloaded and extracted by the lead, so the
download/extract path was not re-run end-to-end; the hashes above were verified and the
existing tree was reused.

### What `prove.sh` does

1. Check the Lima VM `rattle-alpine`, that `bash`, `coreutils` and `qemu-x86_64` are installed
   in it, and that `$RATTLE_DIR` is visible at the same path inside the VM. (Install once:
   `limactl shell rattle-alpine -- sudo apk add --no-cache bash coreutils qemu-x86_64`.)
   It then runs the **memory preflight**: read guest `MemTotal` from `/proc/meminfo`
   (`awk '/^MemTotal:/{print $2}'`); if below 11,000,000 kB (~10.5 GiB; a 12 GiB VM reports
   12,231,984 kB, an 8 GiB VM 8,123,708 kB, a 6 GiB VM 6,063,432 kB), print a clear error
   (the current 36-module proof needs 12 GiB — an 8 GiB VM is no longer proven sufficient;
   the 19-module next-batch proof was OOM-killed on the default 2 GiB VM) and the exact
   resize commands (`limactl stop rattle-alpine; limactl edit rattle-alpine --memory 12
   --cpus 4; limactl start rattle-alpine`) and **exit 2**. It never resizes the VM itself.
   `--preflight` stops after these checks (exit 0) without generating the proof crate or
   running the proof.
2. Ensure the full Rattle release (download / verify / extract if missing; see above).
3. Generate `$RATTLE_DIR/local/proof-wgpu` (default `/Users/xiaojun/rattle/local/proof-wgpu`)
   from the current sources:
   - copy `src/*.rs` except `lib.rs` and `tests.rs`;
   - `main.rs` = `src/lib.rs` with the `#[cfg(test)] mod tests;` pair removed, then the smoke
     `tools/rattle-smoke/src/main.rs` body with leading `//!` doc lines stripped and
     `use wgpu_rattle::` rewritten to `use crate::`;
   - no `specs/`, no `proofs/`; `tests.rs` and the Cargo integration tests are **not** in the
     proof crate.
   For the current v0.9.0 `src/` (`53b190ba…` + smoke `077af64e…`) the generated crate is
   **37 `.rs` files** (36 modules + `main.rs`), tree hash
   `a7d6cd90afb16c63140b64477c5d33bafdb4ba456241ec1e5cb3658cdb2db27e`; `main.rs` is 26 087
   bytes and every module file is byte-identical to `src/` (cmp; `main.rs` regenerates exactly
   from `lib.rs` + the smoke main, which is 24 036 B). Historical: phase-10 36 files
   `bed7330d…` (main 24 737 B); phase-9 36 files
   `fb5e4bd3…` (main 24 178 B); phase-7 36 files
   `9daf32db…` (main 23 760 B); phase-6 34 files `b8571134…` (main 23 579 B); phase-5 31
   files `40607f83…` (main 22 977 B); phase-4 28 files `d0b05ec6…` (main 22 058 B); phase-3
   24 files `3bb27cb8…` (main 20 725 B); next-batch 20 files `3bc43ad2…` (main 18 825 B);
   final-batch 17 files `e9a15f6a…` (main 15 377 B); final-batch-first 17 files `e472ec6f…`
   (main 11 484 B); batch-2 15 files `112400f2…` (main 10 529 B); batch-2-first 15 files
   `61c5dd46…` (main 7 983 B); phase-1 12 `.rs` files `045ba965…` (main 7 933 B). `prove.sh`
   records the proof-crate file count and tree hash in `proof-summary.txt` (the batch-2-first
   run used the previous revision of the script, so that block was restored from the
   preserved generated `src/`).
4. Run inside the VM, from the full-rattle directory, with the qemu wrapper:
   `./bin/rattle-run --proved --build-only --threads 2 /Users/xiaojun/rattle/local/proof-wgpu`
   (override threads with `--threads N` or `RATTLE_PROOF_THREADS`; 2 is the recorded value
   for the VM at 4 CPUs / 12 GiB in the phase-4 run).
5. Parse the guest path printed by `--build-only`, copy the proved ELF out with
   `limactl copy` (the guest could not write through the virtiofs mounts in this session —
   `touch` returned `Read-only file system` despite `(rw)` in `mount`), verify it is an
   x86-64 ELF, install it at `$RATTLE_DIR/local/proof-wgpu/proof_wgpu.bin`, and run it under
   `qemu-x86_64` in the VM (the smoke `main` should exit 0).
6. Copy `proof_wgpu.bin`, the logs, `proof-summary.txt`, the generated `src/*.rs` and a
   `SHA256SUMS` to `build/rattle-arm64/proof/`.

`prove.sh` refuses to start if another `rattle-run` / `rattle.real` process is already
running in the VM: `rattle-run`'s cache directory is keyed by the crate path + mode, so two
concurrent runs on `proof-wgpu` would collide (this happened during the session — an audit
rerun and the lead's run shared `~/.cache/rattleup/proof_wgpu-aaa8a771a68147d1`).

### Recorded results

#### Current — v0.9.0 usage-scope compatibility layer (accepted)

Fresh `prove.sh` on the v0.9.0 snapshot: started **2026-12-21 15:23:55**, `--threads 2`,
**exit 0 in 1292 s** (`rattle-run` reported `real 21m32.154s / user 41m47.704s / sys
0m25.547s`; stderr only the timing block — no `antt: memory is short…` notices). VM at
**4 CPUs / 12 GiB** (guest MemTotal 12231984 kB). `proof-summary.txt` starts with the
memory-preflight line: `VM memory preflight: guest MemTotal 12231984 kB (~11.67 GiB) >=
11000000 kB; OK`. Guest output path
`/home/xiaojun.guest/.cache/rattleup/proof_wgpu-aaa8a771a68147d1/proof_wgpu.bin`; the proved
ELF was copied out with `limactl copy` and checked:

- **2 434 704 bytes, SHA-256 `870732245d65eecc94c0fe193f817bd845d56ceaa72f656c6d69d9c218198676`**;
- `ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), static-pie linked,
  BuildID[xxHash]=bc2cdf68fe6ef467, not stripped`;
- run under `qemu-x86_64` in the VM: **exit 0** (`rattle-proof-run.{out,err}`);
- proof crate: **37 `.rs` files** = 36 modules + `main.rs` (26 087 B), tree hash
  `a7d6cd90afb16c63140b64477c5d33bafdb4ba456241ec1e5cb3658cdb2db27e`; every module file is
  byte-identical to `src/`; inputs `src/` = `53b190ba…` + smoke `077af64e…` (smoke adds a
  `usage_scope` block: inclusive add/query for a buffer and a texture, incompatible add
  rejection, `clear()`/`is_empty`; plus earlier checks).

The same snapshot was compiled by the native stage-1 `build.sh`: **154 s** full rebuild at
15:21:14 (all 14 library steps cached; wgpu 4 built 146 s [16/58/15/57]; smoke 3 built 5 s
[1/1/3]) → current smoke ELF 4 799 616 B `d2feec7b…`, `run-linux.sh` exit 0. Accepted v0.9.0
evidence = this stage-1 full build plus the `--proved` run (`87073224…`). Logs:
`build/rattle-arm64/proof/proof-summary.txt` (includes the preflight line and proof-crate
hash lines), `rattle-proof-wgpu.{out,err}`, `rattle-proof-run.{out,err}`; copies in
`build/rattle-arm64/run-logs/{prove-phase11.*, prove-phase11-console.out, build-phase11.out}`.

**Pre-F1 rejected — NOT accepted.** Before the F1 `is_all` fix, stage-1 at 15:11:11 (151 s)
from `src/` `e3567ce8…` produced the **pre-F1 rejected** smoke ELF **4 799 616 B,
`77a8e52e…`, BuildID `21999561b779e134`** (NOT accepted); a proof attempt started 15:15:28
from `e3567ce8…` (proof crate `8fc7c7ed…`) did not finish. Accepted post-F1 smoke ELF:
4 799 616 B, `d2feec7b…`, BuildID `438500924fc59662`.

#### Phase-10 / v0.8.0 — WGSL directives + extension gating (historical)

Fresh `prove.sh` on the v0.8.0 snapshot: started **2026-12-21 00:00:56**, `--threads 2`,
**exit 0 in 1279 s** (`rattle-run` reported `real 21m19.443s / user 41m23.564s / sys
0m25.132s`; stderr was only the timing block — no `antt: memory is short…` notices). The VM
was at **4 CPUs / 12 GiB** (guest MemTotal 12231984 kB). `proof-summary.txt` starts with the
memory-preflight line: `VM memory preflight: guest MemTotal 12231984 kB (~11.67 GiB) >=
11000000 kB; OK`. Guest output path
`/home/xiaojun.guest/.cache/rattleup/proof_wgpu-aaa8a771a68147d1/proof_wgpu.bin`; the proved
ELF was copied out with `limactl copy` and checked:

- **2 414 080 bytes, SHA-256 `6647c9fff87cb855d0b8a0dd51d371524380c0c8752ae8dfa300b4494343a1df`**;
- `ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), static-pie linked,
  BuildID[xxHash]=f22586f9ee1ae8db, not stripped`;
- run under `qemu-x86_64` in the VM: **exit 0** (`rattle-proof-run.{out,err}`);
- proof crate: **36 `.rs` files** = 35 modules + `main.rs` (24 737 B), tree hash
  `bed7330d7b8b222dcf86609f9c81455e53e3330768249db78507a3b143c20116`; every module file is
  byte-identical to `src/`; inputs `src/` = `607d13dd…` + smoke `115eca05…` (smoke adds a
  directive roundtrip (`enable primitive_index; diagnostic(off, derivative_uniformity);` +
  `@builtin(primitive_index)` fragment) and a gating negative: `@builtin(primitive_index)`
  without `enable primitive_index;` must be rejected; plus earlier checks).

The same snapshot was compiled by the native stage-1 `build.sh`: **154 s** full rebuild at
23:58:17 (all 14 library steps cached; wgpu 4 built 143 s [15/57/15/56]; smoke 3 built 5 s
[1/2/2]) → v0.8.0 smoke ELF 4 674 264 B `bebefbd1…`, `run-linux.sh` exit 0. Accepted v0.8.0
evidence = this stage-1 full build plus the `--proved` run (`6647c9ff…`). Logs:
`build/rattle-arm64/proof/proof-summary.txt` (includes the preflight line and proof-crate
hash lines), `rattle-proof-wgpu.{out,err}`, `rattle-proof-run.{out,err}`; copies in
`build/rattle-arm64/run-logs/{prove-phase10.*, prove-phase10-console.out, build-phase10.out}`.

**Pre-fix v0.8.0 runs — not accepted.** Stage-1 at 23:49:36 was 150 s from `src/`
`24d9c614…`; a proof attempt started 23:52:15 from `24d9c614…` (proof crate `27efcb67…`) did
not finish. Superseded; artifacts overwritten.

#### Phase-9 / v0.7.1 — v0.7.0 WGSL switch support (historical; carried forward unchanged)

**v0.7.1 note (historical):** core `src/` was unchanged (`7ed15807…`), so this record was
the v0.7.1 proof evidence too; no build/proof rerun was done for the version bump. It is now
superseded by the v0.8.0 proof above; the full record is preserved in `proof/phase-9/`.

Fresh `prove.sh` on the v0.7.0 snapshot: started **2026-12-20 17:32:55**, `--threads 2`,
**exit 0 in 1218 s** (`rattle-run` reported `real 20m18.641s / user 39m41.164s / sys
0m14.011s`; stderr was only the timing block — no `antt: memory is short…` notices). The VM
was at **4 CPUs / 12 GiB** (guest MemTotal 12231984 kB). `proof-summary.txt` starts with the
memory-preflight line: `VM memory preflight: guest MemTotal 12231984 kB (~11.67 GiB) >=
11000000 kB; OK`. Guest output path
`/home/xiaojun.guest/.cache/rattleup/proof_wgpu-aaa8a771a68147d1/proof_wgpu.bin`; the proved
ELF was copied out with `limactl copy` and checked:

- **2 362 336 bytes, SHA-256 `319ff44dbd03669888235819a402c2271370b4f08ba4e4f2fa35ad5f4e6c103d`**;
- `ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), static-pie linked,
  BuildID[xxHash]=f2b15ae6d652d60c, not stripped`;
- run under `qemu-x86_64` in the VM: **exit 0** (`rattle-proof-run.{out,err}`);
- proof crate: **36 `.rs` files** = 35 modules + `main.rs` (24 178 B), tree hash
  `fb5e4bd3afdd996e25bf8ab74f167af0f449f6ed80723e6268b7a1727b07df2c`; every module file is
  byte-identical to `src/`; inputs `src/` = `7ed15807…` + smoke `efd5bcbc…` (smoke adds a
  `roundtrip_wgsl(switch_source)` block: parse → semantics → lower → validate → emit →
  re-parse/re-compile, u32 multi-selector + default; plus earlier checks).

The same snapshot was compiled by the native stage-1 `build.sh`: **145 s** full rebuild at
17:30:22 (all 14 library steps cached; wgpu 4 built 138 s [15/54/14/55]; smoke 3 built 5 s
[1/2/2]) → current smoke ELF 4 585 800 B `10e7e71a…`, `run-linux.sh` exit 0. No OOM or
failed attempt occurred for this snapshot. Accepted v0.7.0 evidence = this stage-1 full
build plus the `--proved` run (`319ff44d…`). Logs:
`build/rattle-arm64/proof/proof-summary.txt` (includes the preflight line and proof-crate
hash lines), `rattle-proof-wgpu.{out,err}`, `rattle-proof-run.{out,err}`; copies in
`build/rattle-arm64/run-logs/{prove-phase8.*, prove-phase8-console.out, build-phase8.out}`.

**Pre-fix v0.7.0 runs — not used.** Earlier v0.7.0 stage-1 runs (before the final switch
fixes) were not used; only the 145 s build from `7ed15807…` is accepted. Their artifacts
were overwritten; no separate archive.

#### Phase-7 / v0.6.1 final fixed source — historical (record only; binary not preserved)

Started 14:58:51, `--threads 2`, exit 0 in **1205 s** (`real 20m4.763s / user 39m11.777s /
sys 0m14.770s`); proved ELF **2 323 616 bytes, SHA-256 `6f588ad3…`, BuildID
`6e4afe9c1ed9863a`**, qemu exit 0; proof crate 36 `.rs` files, tree hash `9daf32db…`
(`main.rs` 23 760 B); inputs `src/` `8fc3b92d…` + smoke `3858904d…` (4 517 224 B,
`9fa97084…`). It ran on the 4 CPUs / **12 GiB** VM (guest MemTotal 12231984 kB). The proved
binary and generated `src/` were overwritten by the v0.7.0 run before they could be copied;
the record is `build/rattle-arm64/proof/phase-7/` (README, summary, timing err, build
summary) + `run-logs/prove-phase7.*`. (v0.6.1 pre-fix attempts — stage-1 144 s / 149 s and a
proof started 14:48:27 that did not finish — remain not accepted.)

#### Phase-6 / v0.6 Naga-IR — historical (FULL archive, binary + src preserved)

Started 08:24:15, `--threads 2`, exit 0 in **1150 s** (`real 19m9.991s / user 37m25.699s /
sys 0m13.764s`); proved ELF **2 143 080 bytes, SHA-256 `a3d6a8fd…`, BuildID
`219f2ba011d7a207`**, qemu exit 0; proof crate 34 `.rs` files, tree hash `b8571134…`
(`main.rs` 23 579 B); inputs `src/` `08cf9918…` + smoke `0b10e549…` (4 099 832 B,
`b78c22a4…`). It ran on the 4 CPUs / **12 GiB** VM (guest MemTotal 12231984 kB) with the
11,000,000 kB preflight. Archived in full at `build/rattle-arm64/proof/phase-6/` (binary +
logs + `src/` + README), because the v0.6 archive was created before the v0.6.1 run
overwrote the top-level proof files; `phase-6/SHA256SUMS` has 42 entries (includes its own
`src/`).

#### Phase-5 / v0.5 WGSL semantics — historical (record only; binary not preserved)

Started 03:41:01, `--threads 2`, exit 0 in **792 s** (`real 13m11.422s / user 25m41.530s /
sys 0m9.816s`); proved ELF **1 332 712 bytes, SHA-256 `1562b593…`, BuildID
`50236b590d90c284`**, qemu exit 0; proof crate 31 `.rs` files, tree hash `40607f83…`
(`main.rs` 22 977 B); inputs `src/` `60efeaef…` + smoke `452275f5…` (2 869 808 B,
`22360033…`). It ran on the 4 CPUs / **12 GiB** VM (guest MemTotal 12231984 kB); its
`proof-summary.txt` preflight line still reflects the then-current 7,500,000 kB threshold.
The proved binary and generated `src/` were overwritten by the v0.6 run before they could be
copied; the record is `build/rattle-arm64/proof/phase-5/` (README, summary, timing err,
build summary) + `run-logs/prove-phase5.*`.

#### Phase-4 / phase-2/3-completion (WGSL) — historical (record only; binary not preserved)

Started 02:37:16, `--threads 2`, exit 0 in **524 s** (`real 8m44.094s / user 16m57.166s /
sys 0m6.620s`); proved ELF **635 912 bytes, SHA-256 `2cf62fe4…`, BuildID
`f3ce270d33e3b5bd`**, qemu exit 0; proof crate 28 `.rs` files, tree hash `d0b05ec6…`
(`main.rs` 22 058 B); inputs `src/` `e1c19ce7…` + smoke `2e110815…` (1 197 512 B,
`d8213451…`). It ran on the 4 CPUs / **8 GiB** VM (guest MemTotal 8123708 kB). The proved
binary and generated `src/` were overwritten by the v0.5 run before they could be copied;
the record is `build/rattle-arm64/proof/phase-4/` (README, summary, timing err, build
summary) + `run-logs/prove-phase4.*`.

#### Phase-3 batch — historical (record only; binary not preserved)

Started 01:58:14, `--threads 2`, exit 0 in **400 s** (`real 6m40.023s / user 12m52.254s /
sys 0m8.556s`); proved ELF **383 480 bytes, SHA-256 `e916271e…`, BuildID
`b300c01dfa6824f6`**, qemu exit 0; proof crate 24 `.rs` files, tree hash `3bb27cb8…`
(`main.rs` 20 725 B); inputs `src/` `a77dc59b…` + smoke `fc070fd5…` (717 096 B,
`287ebce4…`). It ran on the 4 CPUs / **6 GiB** VM (guest MemTotal 6063432 kB) and its
`proof-summary.txt` records the then-current preflight line `>= 5500000 kB; OK`. The proved
binary and generated `src/` were overwritten by the phase-4 run before they could be
copied; the record is `build/rattle-arm64/proof/phase-3/` (README, summary, timing err,
build summary) + `run-logs/prove-phase3.*`.

#### Next-batch — historical (and the OOM attempts that led to the guard)

Started 01:24:01, `--threads 2`, exit 0 in **292 s** (`real 4m52.338s / user 9m20.937s /
sys 0m4.922s`); proved ELF **360 896 bytes, SHA-256 `6cdac30d…`, BuildID
`55ce830f0a9c4fa6`**, qemu exit 0; proof crate 20 `.rs` files, tree hash `3bc43ad2…`
(`main.rs` 18 825 B); inputs `src/` `1fdd16bd…` + smoke `b4667d04…` (668 352 B,
`f986f3b2…`). The proved binary and generated `src/` were overwritten by the phase-3 run
before they could be copied; the record is `build/rattle-arm64/proof/next-batch/` (README,
console log, summary, timing err, 6 s smoke summary, attempt logs) + `run-logs/prove-next-batch.*`.

Attempts before that accepted next-batch run (not evidence):

- **attempt 1** (17:16:32Z): failed in **1 s** — `error: nothing named wgpu_rattle is in
  scope` at proof `main.rs:555`; the smoke used an inline
  `wgpu_rattle::pipeline::FormatFeaturesEntry` path. Fixed by importing the type (smoke
  `db8c0eef…` → `b4667d04…`; proof crate `0c610a08…`, main 18 871 B).
- **attempt 2** (17:16:49Z): **OOM-killed** — exit **137** after **397 s**
  (`real 6m37.068s / user 7m6.716s / sys 0m2.991s`; `Killed`, `antt: memory is short…
  369 MiB are left to take`) on the **2 GiB / 2 CPU** VM during the theorem phase.
- **VM resized to 4 CPUs / 6 GiB** (`limactl list`: `CPUS 4`, `MEMORY 6GiB`); the 292 s
  attempt is the accepted next-batch run. The `prove.sh` memory-preflight guard was added
  after this (and verified with `--preflight`; see [Verified vs expected](#verified-vs-expected-be-precise-when-quoting-this));
  the phase-3 proof was the first accepted run whose `proof-summary.txt` recorded the passing
  preflight line. The VM was later raised to **4 CPUs / 8 GiB** for phase-4 and **4 CPUs /
  12 GiB** for phase-5 (v0.5), v0.6, v0.6.1 and v0.7.0.

#### Final-batch — historical (record only; binary not preserved)

Started 00:40:08, `--threads 2`, exit 0 in **336 s** (`real 5m36.272s / user 6m27.342s /
sys 0m3.484s`); proved ELF **295 592 bytes, SHA-256 `d6ce51c7…`, BuildID
`a129ffa1d200f3ea`**, qemu exit 0; proof crate 17 `.rs` files, tree hash `e9a15f6a…`
(`main.rs` 15 377 B); inputs `src/` `8084e13a…` + smoke `b5c473c1…` (523 744 B,
`6a8beb4d…`). The proved binary and generated `src/` were overwritten by the next-batch run
before they could be copied; the record is `build/rattle-arm64/proof/final-batch/`
(`README.txt`, console log, summary, timing err, 5 s smoke summary) + `run-logs/prove-final-batch.*`.

#### Final-batch-first — historical intermediate (preserved)

Started 00:30:06, `--threads 2`, exit 0 in **386 s** (`real 6m26.669s / user 7m20.130s /
sys 0m4.596s`); proved ELF **264 976 bytes, SHA-256 `1187e90b…`, BuildID
`424b8923f7bd9d20`**, qemu exit 0; proof crate 17 `.rs` files, tree hash `e472ec6f…`
(`main.rs` 11 484 B); inputs `src/` `8084e13a…` + smoke `97752894…` (only a subset of
final-batch entry points). Archived in `build/rattle-arm64/proof/final-batch-first/` (binary,
logs, summary, src, README, SHA256SUMS).

#### Batch-2 extended smoke — historical (record only; binary not preserved)

Started 23:47:52, `--threads 2`, exit 0 in **259 s** (`real 4m19.338s / user 5m10.192s /
sys 0m3.281s`); proved ELF **247 768 bytes, SHA-256 `0b230298…`, BuildID
`a115a8d0d1dfd74b`**, qemu exit 0; proof crate 15 `.rs` files, tree hash `112400f2…`
(`main.rs` 10 529 B); inputs `src/` `ee8a7aee…` + smoke `3b7460ef…`. The proved binary and
generated `src/` were overwritten by the final run before they could be copied; the record is
`build/rattle-arm64/proof/batch-2/` (`README.txt`, console log, timing err, 6 s smoke summary)
+ `run-logs/prove-batch2-final.*`.

#### Batch-2-first — historical intermediate (preserved)

Started 23:40:17, `--threads 2`, exit 0 in **260 s** (`real 4m20.270s / user 5m16.736s /
sys 0m3.275s`), proved ELF **234 248 bytes, SHA-256 `77043f08…`, BuildID
`3c5b21372ae887ea`**, qemu exit 0; proof crate 15 `.rs` files, tree hash `61c5dd46…`
(`main.rs` 7 983 B; smoke `2352e4c9…`); inputs `src/` `ee8a7aee…`. Archived in
`build/rattle-arm64/proof/batch-2-first/` (binary, logs, summary, `src/`, README, SHA256SUMS).

**Not accepted — batch-2 pre-fix run.** A stage-1 build at 23:33:06 (`src/` `945444d3…`) and a
23:38 proof run (15-file proof crate, tree hash `030fbe77…`, ~279 s) predate the B2-1 fix:
their `bind_group.rs` had no ascending-order loop. The auditor flagged this; they are
recorded only as history and are **not** batch-2 evidence. (The pre-fix and post-fix runs
overwrote the same working proof files; only the post-fix artifacts above are kept.)

#### Phase-1 (pre-batch-2) — historical, preserved

The phase-1 roll-up, all byte-identical proved ELF SHA-256
`229b00837eb4c1862dcb6610829528bd94694abafca52aaaaf367726e0d68cb5` (230 152 bytes,
BuildID `4544375bcfe79e45`; proof crate 12 `.rs` files, tree hash `045ba965…`; `src/`
`1a44580c…`):

- **lead's run** (23:00–23:04, `--threads 2`): exit 0, `real 3m14.073s / user 4m3.997s /
  sys 0m3.373s`, two `antt: memory is short…` notices (501/505 MiB left); the original
  artifacts are in `build/rattle-arm64/proof/lead-manual/` (binary + logs + `NOTE.txt`), kept
  at that path so phase-1 review references remain valid;
- **auditor's independent rerun** (`--proved --build-only --name proof_wgpu`, 12 threads,
  23:06–23:10): exit 0 in **3 m 36.813 s**, rebuilt a byte-identical ELF; both the copied
  and rebuilt ELF exited 0 under qemu;
- **`prove.sh` rerun** (23:10:40–23:13:54, `--threads 2`): exit 0 in **193 s** host wall,
  `real 3m12.925s / user 4m1.501s / sys 0m3.264s`, `RATTLE PROOF OK`; console log
  `build/rattle-arm64/proof/phase-1/prove-rerun.out`; its artifacts were copied to `proof/`
  at the time and were later replaced by the batch-2 run.

**Phase-10, phase-9, phase-7, phase-6, phase-5, phase-4, phase-3, next-batch, final-batch,
final-batch-first, batch-2, batch-2-first and phase-1 are historical: do not quote
`6647c9ff…` / 2 414 080 B, `319ff44d…` / 2 362 336 B, `6f588ad3…` / 2 323 616 B,
`a3d6a8fd…` / 2 143 080 B, `1562b593…` / 1 332 712 B, `2cf62fe4…` / 635 912 B,
`e916271e…` / 383 480 B, `6cdac30d…` / 360 896 B, `d6ce51c7…` / 295 592 B,
`1187e90b…` / 264 976 B, `0b230298…` / 247 768 B, `77043f08…` / 234 248 B or
`229b0083…` / 230 152 B as current.** The current accepted proof is the v0.9.0
`87073224…` / 2 434 704 B ELF above. See `build/rattle-arm64/proof/README.txt`, the archive
READMEs, and `build/rattle-arm64/proof/SHA256SUMS` (262 lines; `shasum -a 256 -c` passes).

### What the verdict does and does not mean

- **Does:** gives Rattle's memory-safety verdict for the Rust-dialect functions in the
  generated single-crate proof snapshot (the same `src/*.rs` minus `lib.rs`/`tests.rs`, plus
  the smoke `main`) and produces a proved x86-64 static-pie ELF.
- **Does not:** prove AnTT functional contracts — the proof crate has no `specs/` or
  `proofs/`, so there are no functional specifications to prove. It does not prove functional
  correctness, termination or panic-freedom. It does not cover `src/tests.rs` or the Cargo
  integration tests (they are excluded from the proof crate and were not run). It does not
  change the fact that the **stage 1 compile path is unproved**, and it is not a statement
  about the stage 1 compiler or its output. It is not a security audit.
- The verdict was produced by the **full upstream Rattle x86-64 Linux compiler under
  qemu-x86_64**, not by a native arm64 Rattle compiler. Native arm64 full Rattle (M4)
  remains future work; the proof is a verdict about the program, and emulating the compiler
  does not invalidate it.
- The proved ELF is x86-64 Linux; it ran under qemu in the Alpine VM (exit 0) and cannot run
  natively on arm64 macOS.

### Artifacts from `prove.sh`

- working: `$RATTLE_DIR/local/proof-wgpu/{src/, proof_wgpu.bin, rattle-proof-wgpu.out/.err,
  rattle-proof-run.out/.err, proof-summary.txt}` — **current v0.9.0** artifacts (2 434 704 B
  ELF `87073224…`; 37-file `src/`, hash `a7d6cd90…`); full distribution:
  `$RATTLE_DIR/local/full-rattle/`; tarball: `$RATTLE_FULL_RELEASE_DIR/` (default
  `~/.local/rattle-linux/`).
- copied: `build/rattle-arm64/proof/{proof_wgpu.bin, rattle-proof-wgpu.out,
  rattle-proof-wgpu.err, rattle-proof-run.out, rattle-proof-run.err, proof-summary.txt,
  README.txt, src/*.rs (37), SHA256SUMS}`.
- historical archives: `proof/phase-10/` (the 1279 s / `6647c9ff…` / 2 414 080 B record,
  v0.8.0; **FULL** archive: binary + logs + `src/` + README + build summary, 44 files);
  `proof/phase-9/` (the 1218 s / `319ff44d…` / 2 362 336 B record,
  v0.7.0 run carried through v0.7.1 unchanged; **FULL** archive: binary + logs + `src/` +
  README + build summary, 44 files); `proof/phase-7/` (the 1205 s / `6f588ad3…` / 2 323 616 B
  record; summary + logs only — binary not preserved); `proof/phase-6/` (the 1150 s /
  `a3d6a8fd…` / 2 143 080 B **FULL** archive: binary + logs + `src/` + README, 42 files);
  `proof/phase-5/` (the 792 s / `1562b593…` / 1 332 712 B record; summary + logs only);
  `proof/phase-4/` (the 524 s / `2cf62fe4…` / 635 912 B record; summary + logs only);
  `proof/phase-3/` (the 400 s / `e916271e…` / 383 480 B record; summary + logs only);
  `proof/next-batch/` (the 292 s / `6cdac30d…` / 360 896 B record + its two failed-attempt
  logs; binary not preserved); `proof/final-batch/` (the 336 s / `d6ce51c7…` / 295 592 B
  record; logs only); `proof/final-batch-first/` (the 386 s / `1187e90b…` / 264 976 B proof;
  binary + logs + summary + src + README + own SHA256SUMS); `proof/batch-2/` (`0b230298…` /
  247 768 B record; binary not preserved); `proof/batch-2-first/` (`77043f08…` / 234 248 B
  proof, binary preserved); `proof/phase-1/` + `proof/lead-manual/` (the phase-1
  `229b0083…` / 230 152 B run). The proof `SHA256SUMS` covers 262 files including all
  archives (`shasum -a 256 -c SHA256SUMS` passes).
- `build/rattle-arm64/SHA256SUMS` covers only the 31 stage-1 artifacts;
  `build/rattle-arm64/proof/SHA256SUMS` covers the proof artifacts.

## Target limitation and upgrade path

**Today's hard limit:** the stage 1 release is an arm64 *host* compiler with only an x86-64
*code generator*. `--target aarch64-macos` is rejected
(``this compiler's assembler can't write code for `aarch64-macos` ``). So:

- the generated smoke ELF cannot run natively on this Mac — it is x86-64 Linux static-pie;
- to execute it here, use QEMU user-mode emulation in an arm64 Linux VM (the recorded
  `qemu-x86_64` run exited 0 — see
  [Running the ELF](#running-the-x86-64-elf-qemu-in-an-arm64-linux-vm)); an x86-64 Linux host
  works too. Neither is native arm64 execution;
- no arm64 Mach-O object/executable is produced by the stage 1 steps, and none is expected
  from them. The `--proved` path also runs the full Rattle x86-64 Linux compiler under qemu
  and produces an x86-64 ELF; it is a memory-safety verdict, not arm64 codegen.

**Roadmap context** (from the fork's `ARM64-MACOS.md` / release notes, as read during the
session):

| Milestone | Meaning | State at the time |
|---|---|---|
| M2 | stage 0 on the Mac builds native stage 1; compiles `core` + an app, links x86-64 output | done 2026-12-19 |
| M3 | compiler targets `aarch64-macos` (baseline); stage 1 emits arm64 and rebuilds itself | in progress; P3.10 = stage 1 with the A64 assembler being built |
| M4 | full `rattle` (AnTT linked in) builds itself on the Mac | months out |
| M5 / M6–M7 | quick codegen / O3 and proofs for arm64 | later |

**Upgrade path (what to do when P3.10 / M4 land):**

1. Update the pins in [`scripts/rattle-arm64/env.sh`](../scripts/rattle-arm64/env.sh):
   `RATTLE_COMMIT`, `RATTLE_STAGE1_RELEASE_TAG`, `RATTLE_STAGE1_SHA256`,
   `RATTLE_BOOTSTRAP_CRATES_SHA256`, `RATTLE_SHA256SUMS_SHA256`; bump
   `RATTLE_RECIPE_VERSION` in [`lib.sh`](../scripts/rattle-arm64/lib.sh) if command lines
   change; run `setup.sh --force` then `build.sh --force`.
2. When stage 1 can emit arm64: add `--target aarch64-macos` to the `object`/`link` invocations
   (the release notes say the A64 assembler is already in the compiler; P3.10 swaps it in),
   expect Mach-O objects, and run the smoke binary natively; re-check the `file` assertion in
   `build.sh` (it currently requires x86-64 ELF).
3. When M4 provides a `verdict`/proof-capable native `rattle` (or a native bootstrap that
   includes the proof checker): run the real proof/verdict and test path natively on arm64,
   and treat `build.sh`'s output as the unproved code build it is. Until then the aggregate
   proof path remains the upstream x86-64 Linux one below; a real Rattle memory-safety
   verdict is already available here through the official full Rattle distribution under
   qemu (`prove.sh`), which is separate from the native stage 1 path.
4. Until a new stage 1 is published, do not move the pins: the branch is live (it already
   moved from `5926ed3a…` to `72461959…` to `ff5cea23…` during this work) and the release is
   not immutable.
5. For a new full-rattle distribution: update the `RATTLE_FULL_*` pins in
   [`scripts/rattle-arm64/env.sh`](../scripts/rattle-arm64/env.sh); for a new upstream Rattle
   commit, also update the `src/` snapshot documented here.

### The upstream x86-64 Linux proof path

[`scripts/check-rattle.sh`](../scripts/check-rattle.sh) is unchanged. It remains the entry
point for the upstream x86-64 Linux Bazel route (`bazel build //:wgpu_rattle`,
`bazel test //:wgpu_rattle_test`), which would also run the Rattle test harness and any
AnTT contracts/proofs in the repository. It refuses to run on macOS/arm64 and was not run
here. The native arm64 stage 1 workflow and the full-Rattle-under-qemu `prove.sh` path are
supplements to it: `prove.sh` does give a real Rattle memory-safety verdict for the
single-crate source (plus smoke main), but it does **not** run the Rattle test harness or
AnTT functional contracts. The Cargo shadow suite (`cargo test`) remains a Cargo-only
differential check, not a Rattle proof.

## How to use it next time

```sh
# from anywhere in the repo
scripts/rattle-arm64/setup.sh                 # only needed once; re-run to re-verify
scripts/rattle-arm64/build.sh                 # rebuild only what changed; copy artifacts
scripts/rattle-arm64/build.sh --force         # rebuild all steps
scripts/rattle-arm64/build.sh --help
scripts/rattle-arm64/setup.sh --help

# optional: run the x86-64 smoke ELF via qemu-x86_64 in the arm64 Alpine Lima VM
scripts/rattle-arm64/run-linux.sh
scripts/rattle-arm64/run-linux.sh path/to/some.elf
scripts/rattle-arm64/run-linux.sh --help

# full Rattle --proved verdict (first use downloads/extracts full-rattle; ~6 min run)
scripts/rattle-arm64/prove.sh
scripts/rattle-arm64/prove.sh --threads 2
scripts/rattle-arm64/prove.sh --preflight   # VM / guest-tool / memory checks only; no proof run
scripts/rattle-arm64/prove.sh --help

# environment for ad-hoc use (bash or zsh; plain sh from the repo root)
. scripts/rattle-arm64/env.sh
"$RATTLE_BIN" --help
```

Environment overrides (all read by `env.sh`, see its comments):
`RATTLE_DIR` (fork checkout, default `$HOME/rattle`), `RATTLE_WS`, `RATTLE_BIN`,
`RATTLE_BUILD_DIR` (default `$RATTLE_WGPU_ROOT/build/rattle-arm64`), `RATTLE_GNU_DIR`
(default `$HOME/.local/mamba/rattle`), `RATTLE_GNU_BIN`; for `run-linux.sh`:
`RATTLE_LIMA_VM` (default `rattle-alpine`) and `RATTLE_LIMACTL` (default: `limactl` on PATH,
then `~/.local/lima/bin/limactl`). For `prove.sh`: `RATTLE_FULL_RELEASE_DIR` (default
`~/.local/rattle-linux`), `RATTLE_FULL_HOME` (default `$RATTLE_DIR/local/full-rattle`),
`RATTLE_PROOF_DIR` (default `$RATTLE_DIR/local/proof-wgpu`), `RATTLE_PROOF_THREADS` (default
2), and `RATTLE_PROOF_MIN_MEM_KB` (test hook for the prove.sh memory preflight; default
11000000). `setup.sh`/`build.sh` also honour the pinned provenance variables, but overriding
them is only for experimenting with another release.

Common situations:

- **Network needed only at setup.** Clone + release download need GitHub (set
  `HTTPS_PROXY`/`HTTP_PROXY` if your network needs a proxy). Once the checkout and release
  assets exist, `build.sh` is fully offline.
- **A clean setup on another machine**: `RATTLE_DIR=/path/to/checkout scripts/rattle-arm64/setup.sh`
  (clone ~35 MB sparse + 110 MB release; then `build.sh`, ~6–7 min from cold cache on an M1).
- **Branch moved**: `setup.sh` fetches/checks out `5926ed3a…`; it will report a mismatch
  rather than silently compiling another commit.
- **Want the working cache back**: files are in `$RATTLE_DIR/local/{libs,wgpu,logs,stamps}`;
  `build/rattle-arm64` is a copy (plus `summary.txt`, `SHA256SUMS`). The original helper
  scripts `$RATTLE_DIR/local/build_libs.sh` and `build_lib_objects.sh` are left in place but
  are superseded by `build.sh`.
- **A step failed**: `build/rattle-arm64/logs/<label>.err` has stderr, `<label>.cmd` the
  exact argv; `summary.txt` records the failing step and stderr tail. Fix the cause and
  re-run; add `--force` if you suspect a stale stamp.
- **Run the ELF**: `scripts/rattle-arm64/run-linux.sh` (default smoke ELF) needs the Lima VM
  `rattle-alpine` with `qemu-x86_64`; the script prints the `limactl create`/`apk add`
  commands if the VM, qemu or a writable mount is missing. The build itself does not need
  the VM. `RATTLE_LIMA_VM=... RATTLE_LIMACTL=...` select another instance/path.
- **Run the real verdict**: `scripts/rattle-arm64/prove.sh` (first use: needs network to fetch
  the full-rattle tarball ~925 MB / extract 3.7 GB; needs `zstd` for the `.tar.zst`; later
  runs reuse `$RATTLE_DIR/local/full-rattle`). It needs the VM with `bash`, `coreutils`,
  `qemu-x86_64` (see the `apk add` line above), `python3` on the host, and `$RATTLE_DIR`
  visible at the same path in the VM. It refuses to start while another `rattle-run` /
  `rattle.real` is active in the VM (the proof cache is shared). Typical run: ~20 min with
  `--threads 2` once the VM is sized for it (1218 s current; 1205 s phase-7; 1150 s phase-6;
  792 s phase-5; 524 s phase-4; 400 s phase-3; 292 s next-batch; 336 s final-batch;
  386 s final-batch-first; 259 s batch-2; 260 s batch-2-first; phase-1 took 193 s /
  3 m 14.073 s). The current 36-module proof needs the VM at **4 CPUs / 12 GiB** — an 8 GiB
  VM (enough for the 27-module phase-4 proof) is no longer proven sufficient; a 6 GiB VM
  was enough for phase-3; the 19-module next-batch proof OOM-killed the 2 GiB / 2 CPU VM
  after 397 s (exit 137). `prove.sh` guards this with a preflight `MemTotal` check: below
  11,000,000 kB (~10.5 GiB) it prints the explanation + `limactl stop/edit/start` commands
  (`--memory 12 --cpus 4`) and exits 2 (no auto-resize); `prove.sh --preflight` checks only.
  Run it after `src/` edits have settled: the proof is about the source snapshot recorded in
  `proof-summary.txt` (which records the proof-crate file count + tree hash and, since
  phase 3, the passing preflight line) and `proof/README.txt` says which snapshot is
  current. Historical archives: `build/rattle-arm64/proof/phase-7/` (6f588ad3… record),
  `phase-6/` (a3d6a8fd… full archive), `phase-5/` (1562b593… record), `phase-4/`
  (2cf62fe4… record), `phase-3/` (e916271e… record), `proof/next-batch/` (6cdac30d…
  record), `proof/final-batch/` (d6ce51c7… record), `final-batch-first/` (1187e90b…),
  `proof/batch-2/` (0b230298… record), `proof/batch-2-first/` (77043f08…), and
  `proof/phase-1/` + `proof/lead-manual/` (lead's phase-1 run, marked PHASE-1); the
  batch-2 pre-fix run is not accepted.
- **AnTT functional contracts**: not attempted and not available from `prove.sh` — the proof
  crate has no `specs/` or `proofs/`. That, plus the Rattle test harness, is the upstream
  x86-64 Linux Bazel route ([`scripts/check-rattle.sh`](../scripts/check-rattle.sh)).

### GNU tools (optional)

`~/.local/mamba/rattle` (micromamba env `bash coreutils findutils gawk sed grep`; bash 5.3.0,
GNU sed 4.10) was created for a future **full source bootstrap** / upstream x86-64 tooling.
`env.sh` prepends it (and Homebrew GNU paths, if present) to `PATH`; `setup.sh --with-gnu-tools`
creates it if missing. The stage 1 release workflow does not invoke any GNU-only script, and
the scripts are written for bash 3.2; `build.sh` was run under `/bin/bash` (3.2.57), and a
cached run with `RATTLE_GNU_DIR=/nonexistent` (no GNU tools on PATH) also succeeded. The GNU
env also happens to provide `zstd`, which `tar` needs to unpack the full-rattle `.tar.zst`
(`prove.sh` checks for it and prints a hint if absent); apart from that, GNU tools are a
convenience for the next stage, not a dependency of the stage 1 path.

## Verified vs expected (be precise when quoting this)

**Verified for the current v0.9.0 snapshot (`src/` `53b190ba…`, smoke `077af64e…`):**

- `build.sh` at 15:21:14: **154 s** full rebuild, exit 0, `RATTLE BUILD OK`; all 14 library
  steps cached; wgpu 4 built in 146 s (interface 16, object 58, tests interface 15, tests
  object 57) + smoke 3 built in 5 s (interface 1, object 1, link 3); 31-line
  `build/rattle-arm64/SHA256SUMS` verifies with `shasum -a 256 -c`; current smoke ELF
  **4 799 616 B, SHA-256 `d2feec7b…`, BuildID `438500924fc59662`** exits 0 under `qemu-x86_64` via
  `run-linux.sh` (15:46).
- current `prove.sh` (15:23:55 + 1292 s, `--threads 2`, VM 4 CPUs / 12 GiB; stderr only the
  timing block): exit 0; proved ELF **2 434 704 B, SHA-256 `87073224…`, BuildID
  `bc2cdf68fe6ef467`**; exits 0 under qemu; proof crate **37 `.rs` files** (36 modules +
  `main.rs`, 26 087 B), tree hash `a7d6cd90…`; every module file is byte-identical to `src/`
  and `main.rs` regenerates exactly; 262-line `build/rattle-arm64/proof/SHA256SUMS` verifies.
  The proof summary starts with the memory-preflight OK line. Logs:
  `proof/proof-summary.txt`, `rattle-proof-wgpu.{out,err}`, `rattle-proof-run.{out,err}`;
  `run-logs/prove-phase11.*`.
- module counts: `src/` = 38 `.rs` files (36 modules + `lib.rs` + `tests.rs`); proof crate =
  37 `.rs` files (36 modules + `main.rs`); this batch added `usage_scope.rs` (module 36:
  `BufferUses` / `TextureUses`, `is_invalid`, whole-resource `UsageScope`); `lib.rs` updated;
  the smoke adds a usage-scope block (inclusive add/query, incompatible add rejection,
  clear/is_empty).
- memory preflight guard: the accepted v0.9.0 `proof-summary.txt` starts with
  `VM memory preflight: guest MemTotal 12231984 kB (~11.67 GiB) >= 11000000 kB; OK` (the
  threshold has been 11,000,000 kB since the v0.5 follow-up). On this 12 GiB VM
  `prove.sh --preflight` passes (`guest MemTotal 12231984 kB (~11.67 GiB) >= 11000000 kB;
  OK`, exit 0, no proof run, evidence unchanged), and with
  `RATTLE_PROOF_MIN_MEM_KB=999999999` it prints the 36-module/12 GiB explanation +
  `limactl stop/edit/start --memory 12 --cpus 4` remediation and exits 2. `bash -n` passes.
- **pre-F1 rejected / NOT accepted**: stage-1 151 s at 15:11:11 (`src/` `e3567ce8…`) produced
  the rejected smoke ELF **4 799 616 B, `77a8e52e…`, BuildID `21999561b779e134`**; a proof
  attempt started 15:15:28 from `e3567ce8…` (proof crate `8fc7c7ed…`) did not finish.
  Accepted post-F1: 4 799 616 B `d2feec7b…`, BuildID `438500924fc59662`; proved ELF
  `87073224…`, BuildID `bc2cdf68fe6ef467`.
- pre-fix v0.8.0 (NOT accepted): stage-1 150 s at 23:49:36 (`src/` `24d9c614…`), and a proof
  attempt started 23:52:15 from `src/` `24d9c614…` (proof crate 36 files, tree `27efcb67…`)
  that did not finish. All superseded, not evidence.

**Verified for the v0.8.0 directives snapshot (historical; phase-10):**


- `build.sh` at 23:58:17: **154 s** full rebuild, exit 0, `RATTLE BUILD OK`; all 14 library
  steps cached; wgpu 4 built in 143 s (interface 15, object 57, tests interface 15, tests
  object 56) + smoke 3 built in 5 s (interface 1, object 2, link 2); 31-line
  `build/rattle-arm64/SHA256SUMS` verifies with `shasum -a 256 -c`; v0.8.0 smoke ELF
  **4 674 264 B, SHA-256 `bebefbd1…`, BuildID `6cec3bda…`** exits 0 under `qemu-x86_64` via
  `run-linux.sh` (00:22).
- v0.8.0 `prove.sh` (00:00:56 + 1279 s, `--threads 2`, VM 4 CPUs / 12 GiB; stderr only the
  timing block): exit 0; proved ELF **2 414 080 B, SHA-256 `6647c9ff…`, BuildID
  `f22586f9ee1ae8db`**; exits 0 under qemu; proof crate **36 `.rs` files** (35 modules +
  `main.rs`, 24 737 B), tree hash `bed7330d…`; every module file is byte-identical to `src/`
  and `main.rs` regenerates exactly; 217-line `build/rattle-arm64/proof/SHA256SUMS` verifies.
  The proof summary starts with the memory-preflight OK line. Logs:
  `proof/proof-summary.txt`, `rattle-proof-wgpu.{out,err}`, `rattle-proof-run.{out,err}`;
  `run-logs/prove-phase10.*`.
- module counts: `src/` = 37 `.rs` files (35 modules + `lib.rs` + `tests.rs`); proof crate =
  36 `.rs` files (35 modules + `main.rs`); this batch added no module: module directives
  (`enable` / `requires` / `diagnostic`) and extension gating were extended in
  `wgsl_parser.rs`, `wgsl_semantics.rs`, `wgsl_interface.rs`, `wgsl_lower.rs`, `wgsl_emit.rs`,
  `naga_ir.rs`, `naga_validate.rs`, `wgsl_pipeline.rs`; the smoke adds a directive roundtrip
  and a `primitive_index` gating negative.
- memory preflight guard: the accepted v0.8.0 `proof-summary.txt` starts with
  `VM memory preflight: guest MemTotal 12231984 kB (~11.67 GiB) >= 11000000 kB; OK` (the
  threshold has been 11,000,000 kB since the v0.5 follow-up). On this 12 GiB VM
  `prove.sh --preflight` passes (`guest MemTotal 12231984 kB (~11.67 GiB) >= 11000000 kB;
  OK`, exit 0, no proof run, evidence unchanged), and with
  `RATTLE_PROOF_MIN_MEM_KB=999999999` it prints the 35-module/12 GiB explanation +
  `limactl stop/edit/start --memory 12 --cpus 4` remediation and exits 2. `bash -n` passes.
- pre-fix v0.8.0 (NOT accepted): stage-1 150 s at 23:49:36 (`src/` `24d9c614…`), and a proof
  attempt started 23:52:15 from `src/` `24d9c614…` (proof crate 36 files, tree `27efcb67…`)
  that did not finish. All superseded, not evidence.

**Verified for the v0.7.0/v0.7.1 core snapshot (historical; phase-9):**


- v0.7.1 front-end patch: core `src/` tree hash still `7ed15807…`, smoke `efd5bcbc…`, proof
  crate `fb5e4bd3…`; `build/rattle-arm64/SHA256SUMS` 31/31 OK; `build/rattle-arm64/proof/SHA256SUMS`
  173/173 OK (README entry regenerated — README-only; no proof artifact changed); proved ELF
  SHA-256 `319ff44d…`; `qemu-x86_64` exit 0; `docs/rattle_core.wasm` 883 796 B / SHA-256
  `97de34da…`, and `scripts/build-wasm.sh --check` reproduces exactly that (docs copy and
  src hash unchanged). No build/proof rerun for v0.7.1.
- `build.sh` at 17:30:22: **145 s** full rebuild, exit 0, `RATTLE BUILD OK`; all 14 library
  steps cached; wgpu 4 built in 138 s (interface 15, object 54, tests interface 14, tests
  object 55) + smoke 3 built in 5 s (interface 1, object 2, link 2); 31-line
  `build/rattle-arm64/SHA256SUMS` verifies with `shasum -a 256 -c`; v0.7.0 smoke ELF
  **4 585 800 B, SHA-256 `10e7e71a…`, BuildID `9d46ed9d…`** exits 0 under `qemu-x86_64` via
  `run-linux.sh` (17:54).
- v0.7.0 `prove.sh` (17:32:55 + 1218 s, `--threads 2`, VM 4 CPUs / 12 GiB; stderr only the
  timing block): exit 0; proved ELF **2 362 336 B, SHA-256 `319ff44d…`, BuildID
  `f2b15ae6d652d60c`**; exits 0 under qemu; proof crate **36 `.rs` files** (35 modules +
  `main.rs`, 24 178 B), tree hash `fb5e4bd3…`; every module file is byte-identical to `src/`
  and `main.rs` regenerates exactly; 173-line `build/rattle-arm64/proof/SHA256SUMS` verifies.
  The proof summary starts with the memory-preflight OK line. Logs:
  `proof/proof-summary.txt`, `rattle-proof-wgpu.{out,err}`, `rattle-proof-run.{out,err}`;
  `run-logs/prove-phase8.*`.
- module counts: `src/` = 37 `.rs` files (35 modules + `lib.rs` + `tests.rs`); proof crate =
  36 `.rs` files (35 modules + `main.rs`); this batch added no module: switch support was
  extended in `wgsl_parser.rs`, `wgsl_semantics.rs`, `wgsl_lower.rs`, `wgsl_emit.rs`; the
  smoke adds a `roundtrip_wgsl(switch_source)` block (parse → semantics → lower → validate
  → emit → re-parse/re-compile, u32 multi-selector + default; plus earlier checks).
- memory preflight guard: the accepted v0.7.0 `proof-summary.txt` starts with
  `VM memory preflight: guest MemTotal 12231984 kB (~11.67 GiB) >= 11000000 kB; OK` (the
  threshold has been 11,000,000 kB since the v0.5 follow-up). On this 12 GiB VM
  `prove.sh --preflight` passes (`guest MemTotal 12231984 kB (~11.67 GiB) >= 11000000 kB;
  OK`, exit 0, no proof run, evidence unchanged), and with
  `RATTLE_PROOF_MIN_MEM_KB=999999999` it prints the 35-module/12 GiB explanation +
  `limactl stop/edit/start --memory 12 --cpus 4` remediation and exits 2. `bash -n` passes.
- pre-fix v0.7.0: earlier stage-1 runs were not used; only the 145 s build from `7ed15807…`
  is accepted (their artifacts were overwritten; no separate archive).
- pre-fix v0.6.1 (NOT accepted): stage-1 144 s at 14:45:57 (`src/` `0deb501e…`), stage-1
  149 s at 14:51:46 (`src/` `eba33a36…`), and a proof attempt started 14:48:27 from
  `src/` `0deb501e…` (proof crate 36 files, tree `902fe069…`, main 23 760 B) that did not
  finish. All superseded, not evidence.
- pre-fix v0.6 (NOT accepted): stage-1 at 08:05:55–08:08 was 136 s (`src/` `227d5b32…`,
  smoke ELF 4 090 016 B `a19f9d6f…`, BuildID `23b517d24ea95ef2`), and a proof attempt
  around 08:08 was killed.
- historical phase-7 (v0.6.1): 1205 s; proved ELF 2 323 616 B `6f588ad3…`, proof crate 36
  files `9daf32db…` (main 23 760 B), smoke `3858904d…`/4 517 224 B `9fa97084…`; ran on the
  12 GiB VM; record in `proof/phase-7/` (binary not preserved), not current.
- historical phase-6 (v0.6 Naga-IR): 1150 s; proved ELF 2 143 080 B `a3d6a8fd…`, proof crate
  34 files `b8571134…` (main 23 579 B), smoke `0b10e549…`/4 099 832 B `b78c22a4…`; ran on
  the 12 GiB VM; **full archive** in `proof/phase-6/` (binary + src + logs), not current.
- historical phase-5 (v0.5 WGSL semantics): 792 s; proved ELF 1 332 712 B `1562b593…`, proof
  crate 31 files `40607f83…` (main 22 977 B), smoke `452275f5…`/2 869 808 B `22360033…`;
  ran on the 12 GiB VM; record in `proof/phase-5/` (binary not preserved), not current.
- historical phase-4 (phase-2/3-completion): 524 s; proved ELF 635 912 B `2cf62fe4…`, proof
  crate 28 files `d0b05ec6…` (main 22 058 B), smoke `2e110815…`/1 197 512 B `d8213451…`;
  ran on the 8 GiB VM; record in `proof/phase-4/` (binary not preserved), not current.
- historical phase-3: 400 s; proved ELF 383 480 B `e916271e…`, proof crate 24 files
  `3bb27cb8…` (main 20 725 B), smoke `fc070fd5…`/717 096 B `287ebce4…`; ran on the 6 GiB
  VM; record in `proof/phase-3/` (binary not preserved), not current.
- historical next-batch: 292 s; proved ELF 360 896 B `6cdac30d…`, proof crate 20 files
  `3bc43ad2…` (main 18 825 B), smoke `b4667d04…`/668 352 B `f986f3b2…`; record in
  `proof/next-batch/` (binary not preserved), not current. Its history includes the 2 GiB
  **OOM-kill** (exit 137 at 397 s), the 1 s compile-error attempt, and the resize to
  4 CPUs / 6 GiB.
- historical final-batch (fully-extended smoke): 336 s; proved ELF 295 592 B `d6ce51c7…`,
  proof crate 17 files `e9a15f6a…`, smoke `b5c473c1…`/523 744 B `6a8beb4d…`; record in
  `proof/final-batch/` (binary not preserved), not current.
- historical final-batch-first (before the smoke covered all entry points): 386 s; proved ELF
  264 976 B `1187e90b…`, proof crate 17 files `e472ec6f…`, smoke `97752894…`/460 864 B
  `843a2363…`; preserved in `proof/final-batch-first/`, not current.
- historical batch-2 (extended smoke): 259 s; proved ELF 247 768 B `0b230298…`, proof crate
  15 files `112400f2…`; record in `proof/batch-2/` (binary not preserved), not current.
- historical batch-2-first: 260 s; proved ELF 234 248 B `77043f08…`, proof crate 15 files
  `61c5dd46…`; preserved in `proof/batch-2-first/`, not current.
- a 23:33:06 pre-fix build (`src/` `945444d3…`) and a 23:38 pre-fix proof run (proof crate
  `030fbe77…`, ~279 s) existed; they are **not accepted** as batch-2 evidence. Earlier
  pre-fix v0.5 attempts (809 s proof; 98 s stage-1) are not accepted either.

**Verified in phase 1 (pre-batch-2; historical, evidence preserved):**

- release asset byte sizes/hashes and the stage1 `file` type; `setup.sh` verification and
  idempotent re-run;
- checkout at `5926ed3a…`, sparse `rattle/library` present; clean blobless clone + sparse +
  pinned checkout worked (network timings above); library source tree hash matches the
  existing checkout;
- all 14 library interface/object steps, 4 wgpu steps, 3 smoke steps exit 0; `build.sh --force`
  full rebuild (399 s), cached re-runs (~3–5 s), invalidation on real source edits, and a
  23 s partial rebuild after the `tests.rs` edit (phase-1 `src/` `1a44580c…`);
- clean-checkout cold build (fresh clone at the pinned commit, `/tmp/rattle-setup-clean`,
  cold cache, 435 s) exits 0 and its 31 artifact hashes were identical to the phase-1 repo
  `SHA256SUMS` after syncing on `src/` `1a44580c…` (historical; not repeated for batch 2);
- `--target aarch64-macos` rejected with the exact error; `build` step rejected as
  unsupported; test bodies compile via `--tests` (but are not run);
- the smoke ELF ran under `qemu-x86_64` 11.0.5 in the Alpine 3.24.4 aarch64 Lima VM with
  exit code 0: the manual-pass ELF (SHA-256 `654fac…`) and the phase-1 rebuilt ELF (SHA-256
  `562994b7…`, later unchanged through batch-2-first). `run-linux.sh`'s VM/limactl/ELF error
  paths were exercised;
- the phase-1 `--proved` verdict (all same proved ELF `229b0083…`, 230 152 B): lead's run
  3 m 14.073 s, auditor rerun 3 m 36.813 s, `prove.sh` rerun 193 s (23:10:40–23:13:54);
  proof crate 12 `.rs` files `045ba965…`. **Historical — phase-1 only, not current;**
  preserved under `build/rattle-arm64/proof/phase-1/` + `proof/lead-manual/`;
- `scripts/check-rattle.sh` itself was **not** run (requires x86-64 Linux); its requirements
  are quoted from its own header.

**Expected but not verified here:**

- native execution of the emitted ELF (stage 1 or proved) on a real x86-64 Linux host — only
  `qemu-x86_64` user-mode emulation in the arm64 VM was run;
- a **cold** (`--force`) rebuild or fresh clean-checkout build for v0.9.0: it was incremental
  (154 s full rebuild of wgpu+smoke; library steps cached, 21 library artifacts unchanged
  since phase 1); the 435 s clean-checkout identity result is phase-1 only;
- a fresh `build.sh`/`prove.sh` rerun for v0.7.1: none (carried forward unchanged from
  v0.7.0); v0.8.0 and v0.9.0 did run both fresh;
- a Rattle verdict over the wasm build: `docs/rattle_core.wasm` is a front-end demo artifact
  (`wasm32-unknown-unknown`); the proved artifact remains the x86-64 Linux ELF, and the JS
  labs in `docs/labs.js` are teaching mirrors, not the Rust validators;
- the full-rattle **download + extraction from scratch** (`prove.sh`'s first-use path): the
  lead had already downloaded the tarball and extracted `local/full-rattle`; the pins were
  verified and the existing tree reused, but the 925 MB fetch / `tar` extraction through the
  script was not re-run end-to-end. The 110 MB stage-1 download in a clean `setup.sh` test
  was also too slow to finish (~40 KB/s; the two small assets and clone/pin/sparse did
  complete);
- `--with-gnu-tools` fresh installation (the env already existed; the flag was not needed and
  not exercised end-to-end);
- AnTT functional contracts, Rattle test-harness execution, full source bootstrap, P3.10 /
  native arm64 codegen, M4 native full Rattle.

**Open caveats:**

- The stage 1 binary is **unproved**, from fork commit `6527661` (16 commits behind the pinned
  checkout; zero `rattle/library/` files changed between them) and has five trapping stubs
  (`mul_add` f32/f64, `round` ties-away, two interpreter float helpers). Our `interface` /
  `object` / `link` steps did not hit them; do not rely on this compiler for anything that
  matters. Rattle and this port are not security audited.
- The output is x86-64 Linux only; no arm64 code. The stage 1 path produces no verdict, and
  test bodies were not executed. The smoke ELF's exit 0 came from QEMU user-mode emulation in
  an arm64 Linux VM, not from native x86-64 hardware and not from a Rattle verdict.
- The `prove.sh` memory-safety verdict applies to the generated single-crate snapshot at the
  recorded tree hash (current: `src/` `53b190ba…` + smoke `077af64e…` → proof crate 37 files
  `a7d6cd90…`); it does not cover `src/tests.rs`/Cargo integration tests, and there are no
  AnTT functional contracts. A source edit invalidates it for the new source — re-run
  `prove.sh` after edits settle. It is not a security audit, and the proved binary is
  x86-64 Linux (run under qemu here). Phase-10 (`6647c9ff…`), phase-9 (`319ff44d…`; v0.7.1
  carried the v0.7.0 proof), phase-7 (`6f588ad3…`), phase-6 (`a3d6a8fd…`), phase-5
  (`1562b593…`), phase-4 (`2cf62fe4…`), phase-3 (`e916271e…`), next-batch (`6cdac30d…`),
  final-batch (`d6ce51c7…`), final-batch-first (`1187e90b…`), batch-2 (`0b230298…`),
  batch-2-first (`77043f08…`) and phase-1 (`229b0083…`) hashes are historical; the batch-2
  pre-fix run is not batch-2 evidence, and the pre-fix v0.5 proof (809 s), pre-fix v0.6
  attempts (136 s stage-1; proof killed ~08:08), pre-fix v0.6.1 attempts (144 s / 149 s
  stage-1; proof started 14:48:27, unfinished), earlier v0.7.0 stage-1 runs, pre-fix v0.8.0
  attempts (150 s stage-1 at 23:49:36; proof started 23:52:15, unfinished) and pre-F1 v0.9.0
  attempts (stage-1 151 s at 15:11:11 from `src/` `e3567ce8…`, rejected smoke ELF
  4 799 616 B `77a8e52e…` BuildID `21999561b779e134`; proof started 15:15:28, unfinished)
  are not accepted. The 19-module next-batch proof required resizing the VM from 2 GiB /
  2 CPU to 4 CPUs / 6 GiB after an OOM-kill (exit 137 at 397 s); phase-4 needed 8 GiB and
  the v0.5, v0.6, v0.6.1, v0.7.0, v0.8.0 and v0.9.0 proofs needed **12 GiB** (6 or 8 GiB is
  no longer proven sufficient). `prove.sh` guards this with a preflight `MemTotal` check
  (below 11,000,000 kB → exit 2 with `--memory 12 --cpus 4` resize commands; it never
  auto-resizes), its printed VM setup instructions create a 12 GiB / 4 CPU VM, and the
  accepted v0.9.0 proof ran on 12 GiB with the preflight OK line recorded in
  `proof-summary.txt` (threshold 11,000,000 kB).
- The `.rti/.rtc/.object` formats are Rattle-internal, not stable public formats.

## File and artifact map

| Path | Role |
|---|---|
| [`scripts/rattle-arm64/env.sh`](../scripts/rattle-arm64/env.sh) | exports `RATTLE_DIR`, `RATTLE_WS`, `RATTLE_BIN`, `RATTLE_BUILD_DIR`, pinned provenance, optional GNU PATH; source-safe |
| [`scripts/rattle-arm64/lib.sh`](../scripts/rattle-arm64/lib.sh) | shared helpers (SHA-256, source tree hash, host check); `RATTLE_RECIPE_VERSION` |
| [`scripts/rattle-arm64/setup.sh`](../scripts/rattle-arm64/setup.sh) | pinned fork checkout + stage1 release download/verify; optional GNU tools |
| [`scripts/rattle-arm64/build.sh`](../scripts/rattle-arm64/build.sh) | stage1 compile/cache/link/copy; `--force`, `--help` |
| [`scripts/rattle-arm64/run-linux.sh`](../scripts/rattle-arm64/run-linux.sh) | optional: run an x86-64 ELF (default smoke) via `qemu-x86_64` in the `rattle-alpine` Lima VM; checks VM/qemu and prints setup instructions |
| [`scripts/rattle-arm64/prove.sh`](../scripts/rattle-arm64/prove.sh) | full Rattle `--proved` verdict via the VM; downloads/verifies/extracts full-rattle if missing; generates `proof-wgpu`; copies proved ELF + logs to `build/rattle-arm64/proof/`; `--threads N` |
| [`scripts/build-wasm.sh`](../scripts/build-wasm.sh) | build `tools/rattle-wasm` (wasm32 release) → `docs/rattle_core.wasm`; `--check` builds only, verifies wasm header + exports and prints size/SHA-256 |
| [`tools/rattle-wasm/`](../tools/rattle-wasm/) | raw wasm32 bridge crate (extern "C" ABI, manual JSON report, AST/IR/validation serializers, native report CLI, 12 Cargo tests, 250-check headless-Chrome acceptance + screenshots) |
| [`docs/wgsl-lab.html`](wgsl-lab.html) | WGSL Compiler Lab page — a front end for the real wasm `wgpu-rattle` pipeline (plus `wgsl-lab.css`, `wgsl-lab.js`, `wgsl-lab.md`; 10 presets incl. `directives` and `directive-gating` in v0.8.0) |
| [`docs/rattle_core.wasm`](rattle_core.wasm) | v0.9.0: 905 608 B, SHA-256 `90a2f040…`; wasm32-unknown-unknown release build from this `src/` (wgpu-rattle 0.9.0; 10 presets, 12 wasm tests) |
| [`docs/labs.js`](labs.js) | v0.7.1: 3 JS teaching labs (Texture View, Vertex Layout, Render Pipeline) — mirrors, not the Rust validators or a proof |
| [`tests/phase9_audit.rs`](../tests/phase9_audit.rs) | v0.7.1 auditor probes (8 tests): version discipline 0.7.1, wasm ABI/size/exports, WGSL Compiler Lab page, 3-lab wiring/45 presets, byte-cost regression, rattle-wasm crate/build script, lab docs/links, carried-forward core/proof snapshot — Cargo/audit evidence, not Rattle evidence |
| [`tests/phase10_audit.rs`](../tests/phase10_audit.rs) | v0.8.0 auditor probes (12 tests): directive parser forms/errors, semantic directive rules and gated built-ins, interface gating, lowering to `Module::directives`, validator gates, round-trip stability, pipeline/emit errors, version discipline — Cargo/audit evidence, not Rattle evidence |
| [`tests/phase11_audit.rs`](../tests/phase11_audit.rs) | v0.9.0 auditor probes (15 tests): flag tables/masks, exhaustive `is_invalid`, `valid_ds` combinations, `UsageScope` add/merge/query/clear, randomised model differential, bitflags differential vs `wgpu_types` (incl. the F1 `is_all` regression), version/wiring/smoke checks — Cargo/audit evidence, not Rattle evidence |
| [`docs/local-rattle-arm64.md`](local-rattle-arm64.md) | this document |
| [`tools/rattle-smoke/src/main.rs`](../tools/rattle-smoke/src/main.rs) | smoke source (not modified here; the proof crate embeds it as `main`) |
| `build/rattle-arm64/` | generated: `libs/` (21 files), 10 flat wgpu/smoke artifacts, `logs/`, `summary.txt`, `SHA256SUMS` |
| `build/rattle-arm64/logs/` | every `.out`/`.err` and the exact per-step `*.cmd` argv, copied from `$RATTLE_DIR/local/logs` |
| `build/rattle-arm64/proof/` | generated by `prove.sh`: current v0.9.0 `proof_wgpu.bin` (2 434 704 B, `87073224…`), `rattle-proof-wgpu.{out,err}`, `rattle-proof-run.{out,err}`, `proof-summary.txt`, `README.txt`, `src/` (37 `.rs`, hash `a7d6cd90…`), `SHA256SUMS` (262 files); historical `phase-10/` (6647c9ff… FULL archive: v0.8.0; binary + src + logs), `phase-9/` (319ff44d… FULL archive: the v0.7.0 proof carried through v0.7.1; binary + src + logs), `phase-7/` (6f588ad3… record), `phase-6/` (a3d6a8fd… FULL archive: binary + src + logs), `phase-5/` (1562b593… record), `phase-4/` (2cf62fe4… record), `phase-3/` (e916271e… record), `next-batch/` (6cdac30d… record + attempt logs), `final-batch/` (d6ce51c7… record), `final-batch-first/` (1187e90b…), `batch-2/` (0b230298… record), `batch-2-first/` (77043f08…), `phase-1/`, `lead-manual/` (lead's phase-1 run, marked PHASE-1) |
| `build/rattle-arm64/run-logs/` | run-level logs + `README.txt`: phase-1 `build-force`, `build-cached-smoke-rebuilt`, `build-all-cached`, `build-rebuild-after-tests-edit`, `build-final-all-cached`, `clean-checkout-build`, `prove`, `clean-setup-partial`, `setup-bad-url-retry`; batch-2-first `build-batch2-first-rebuild.out`, `prove-batch2-first.{out,err}`; batch-2 extended `build-batch2-smoke-extend.out`, `prove-batch2-final.{out,err}`, `prove-batch2-final-timing.err`; final-batch-first `build-final-batch-first-smoke-extend.out`, `prove-final-batch-first.{out,err}`; final-batch `build-final-batch-smoke-extend.out`, `prove-final-batch-console.out`, `prove-final-batch.{out,err}`, `prove-final-batch-timing.err`; next-batch `build-next-batch-smoke-extend.out`, `prove-next-batch-console.out`, `prove-next-batch.{out,err}`, `prove-next-batch-timing.err`, `prove-next-batch-attempt1-failed.{out,err}`, `prove-next-batch-attempt2-oom.{out,err}`; phase-3 `build-phase3.out`, `prove-phase3.out`, `prove-phase3-timing.err`; phase-4 `build-phase4.out`, `prove-phase4.out`, `prove-phase4-timing.err`; phase-5 `build-phase5.out`, `prove-phase5.out`, `prove-phase5-timing.err`; phase-6 `build-phase6.out`, `prove-phase6.out`, `prove-phase6-timing.err`; phase-7 `build-phase7.out`, `prove-phase7.out`, `prove-phase7-console.out`, `prove-phase7-timing.err`, plus pre-fix logs `build-prefix-phase7.out`, `build-prefix-phase7b.out`, `prove-prefix-phase7-attempt.out`; phase-9/v0.7.0 `build-phase8.out`, `prove-phase8.out`, `prove-phase8-console.out`, `prove-phase8-timing.err`; phase-10/v0.8.0 `build-phase10.out`, `prove-phase10.out`, `prove-phase10-console.out`, `prove-phase10-timing.err`, plus pre-fix `build-prefix-phase10.out`, `prove-prefix-phase10-attempt.out`; current v0.9.0 `build-phase11.out`, `prove-phase11.out`, `prove-phase11-console.out`, `prove-phase11-timing.err`, plus pre-fix `build-prefix-phase11.out`, `prove-prefix-phase11-attempt.out` |
| `build/rattle-arm64/clean-checkout-build/` | phase-1 historical clean-checkout cold build evidence: `summary.txt`, `SHA256SUMS`, `README.txt` (not current; see `README.txt`) |
| `$RATTLE_DIR/local/{libs,wgpu,logs,stamps}` | stage1 working cache; stamps drive incremental rebuilds |
| `$RATTLE_DIR/local/proof-wgpu/` | generated proof crate (`src/`, no tests) + proved ELF + proof logs/summary |
| `$RATTLE_DIR/local/full-rattle/` | extracted full Rattle distribution (3.7 GB, x86-64); `bin/rattle.real` + qemu wrapper `bin/rattle`, `bin/rattle-run`, `toolchain/`, `BUILD-INFO` |
| `~/.local/rattle-linux/` | full-rattle release tarball + `.sha256` + `BUILD-INFO` (pinned hashes) |
| [`scripts/check-rattle.sh`](../scripts/check-rattle.sh) | unchanged upstream x86-64 Linux Bazel proof/build entry point (not run here) |

Artifacts are generated output under the git-ignored `build/` directory; they can be
regenerated with `build.sh` (and removed with `rm -rf build/rattle-arm64` if desired). The
`/Users/xiaojun/rattle` checkout and its `local/` artifacts were preserved; `build.sh --force`
overwrites the same working artifacts (the logs retain both the earlier manual attempts and
the scripted runs).
