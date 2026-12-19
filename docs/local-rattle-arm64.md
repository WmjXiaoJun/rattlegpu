# Local native arm64 macOS Rattle workflow

How to reproduce the **native arm64 macOS Rattle compile of `wgpu_rattle`** without Docker,
Rosetta or a multi-hour source bootstrap, using the prebuilt stage 1 compiler from the
`punnerud/rattle` `arm64-macos` fork — and, separately, how to run a **real Rattle `--proved`
verdict** on the same Rust-dialect crate with the official prebuilt full Rattle (x86-64
Linux) inside an arm64 Alpine Linux VM under `qemu-x86_64`.

> **Status (2026-12-19) — two results, do not conflate them:**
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
>    x86-64 ELF `proof_wgpu.bin` (**247 768 bytes, SHA-256 `0b230298…`**, exit 0 under qemu).
>    This is **not** AnTT functional contracts; `src/tests.rs` and the Cargo tests are excluded.
>
> **Snapshot: batch 2, post-B2-1 fix, extended smoke (current).** `src/` tree hash
> `ee8a7aee…` — 16 `.rs` files (14 modules + `lib.rs` + `tests.rs`);
> `tools/rattle-smoke/src` `3b7460ef…` (extended at 23:47 with bind_group/view/vertex checks);
> proof crate 15 `.rs` files (14 modules + `main.rs`, 10 529 B), tree hash `112400f2…`; proved
> ELF 247 768 B, SHA-256 `0b230298…`. **Historical:** batch-2-first (`77043f08…`, 234 248 B,
> 260 s; proof crate `61c5dd46…`) is in `build/rattle-arm64/proof/batch-2-first/`; phase 1
> (`229b0083…`, 230 152 B, 12-file proof crate, 3m14/3m12/3m36) is in
> `build/rattle-arm64/proof/phase-1/` + `proof/lead-manual/`. Do not quote either as current.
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
  batch-2 (extended-smoke) proved ELF: 247 768 B, SHA-256 `0b230298…`; see
  [Full Rattle proved verdict](#full-rattle-proved-verdict).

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
proved x86-64 ELF (current batch-2 extended-smoke `proof_wgpu.bin`, **247 768 bytes,
SHA-256 `0b230298…`**, exit 0 under qemu; the earlier batch-2-first `77043f08…` and phase-1
`229b0083…` ELFs are historical). That verdict is **not** produced by the stage 1 compiler
above and is **not** an AnTT functional-contracts proof; see
[Full Rattle proved verdict](#full-rattle-proved-verdict).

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

**Current snapshot: batch 2, post-B2-1 fix, extended smoke (2026-12-19 ~23:38–23:52).**

| Tree | SHA-256 of the content tree hash |
|---|---|
| `rattle/library/third_party` | `d3b8b36a537408418864d9ca2256672a4dc27b0cfc1520d60ca270401f86fe98` |
| `src/` | `ee8a7aee9a176a7feb8ea1f08ca935ba08eed1c6bbb48fe0af2ac50ca439770c` |
| `tools/rattle-smoke/src` | `3b7460ef19d51be168e4b9637ab22339d1086f3450b227f9906a5658ab9e1524` |

Module counts for this snapshot: **`src/` has 16 `.rs` files = 14 modules + `lib.rs` +
`tests.rs`**; the proof crate (which excludes `lib.rs`/`tests.rs` and adds the smoke `main`)
has **15 `.rs` files = 14 modules + `main.rs`**, tree hash
`112400f2e10091fed47f827434b4b31ac8dad94d4c586524b9b13a9dc1496385` (`main.rs` 10 529 bytes).

Modules: `bind_group`, `binding`, `buffer`, `copy`, `extent`, `flags`, `format`, `limits`,
`origin`, `sampler`, `texture`, `units`, `vertex`, `view`. Batch 2 added `bind_group.rs`,
`vertex.rs` and `view.rs`, and updated `flags.rs` and `lib.rs`. The B2-1 fix (whole-layout
bind-group errors reported in ascending binding order) is in `bind_group.rs` (mtime 23:38);
the generated proof crate's `bind_group.rs` is byte-identical to `src/bind_group.rs`.
`tools/rattle-smoke/src/main.rs` was extended at 23:47 (+74 lines: bind_group, view and
vertex checks) → smoke hash `3b7460ef…` (was `2352e4c9…`); the current smoke ELF grew from
365 872 to 432 856 bytes (`3a1e2291…`).

The workspace git HEAD was `aad9868` with the ported source present (untracked/modified files
under `src/` and `tools/`). The tree hashes, not the commit, are what the cache keys use: if
`src/` changes, the next `build.sh` rebuilds the wgpu/smoke steps automatically.

**Snapshot history.** The source changed several times during this work; the recorded runs saw
these states:

| Run | `src/` tree hash | `tools/rattle-smoke/src` | What happened |
|---|---|---|---|
| lead manual pass, 22:27–22:36 (phase 1) | older | old smoke | all 21 library artifacts + smoke `.rti/.rtc` ended up byte-identical to later builds; the 8 wgpu/smoke artifacts differ; its timings remain valid for the same commands |
| scripted `--force`, 22:49–22:57 (phase 1) | `f0e86299…` | `6f1fdd…` read at start; smoke edited 22:52 during run | all 21 steps built; the next run detected the smoke edit and rebuilt only the 3 smoke steps |
| cached + `src/tests.rs` edit, 23:05–23:09 (phase 1) | `f0e86299…` → `1a44580c…` | `2352e4c9…` | wgpu 4 + smoke 3 rebuilt in 23 s (14 library steps cached) → phase-1 artifacts (now historical) |
| clean-checkout cold build, 23:01–23:09 (phase 1) | read at start `f0e86299…`; `tests.rs` edited 23:05:45 mid-run | `2352e4c9…` | all 21 built in 435 s; 28/31 hashes matched the repo build; after a repo rebuild all 31 matched the clean build (phase-1) |
| batch-2 pre-fix, 23:23–23:38 (**not accepted**) | `945444d3…` (build 23:33:06) | `2352e4c9…` | new modules landed; a pre-fix proof run at 23:38 (15-file proof crate `030fbe77…`, ~279 s) predates B2-1 — not batch-2 evidence |
| batch-2 post-fix, first proof, 23:38–23:44 | `ee8a7aee…` | `2352e4c9…` | `build.sh` **26 s** at 23:39:46 (wgpu 4 + smoke 3); `prove.sh` 23:40:17 + 260 s → proved ELF `77043f08…`, proof crate `61c5dd46…` — now historical intermediate (`proof/batch-2-first/`) |
| **batch-2 post-fix, extended smoke, 23:47–23:52 (CURRENT)** | `ee8a7aee…` | `3b7460ef…` | smoke extended (23:47) → `build.sh` **6 s** at 23:47:40 (smoke 3 only); fresh `prove.sh` 23:47:52 + 259 s → proved ELF **`0b230298…`** (247 768 B), proof crate `112400f2…`, qemu exit 0 — **accepted batch-2 evidence** |

Known limit of the cache fingerprint: it is sampled at the **start** of a run, so editing
`src/` while `build.sh` runs can leave a stamp that does not match the bytes that were
compiled (the phase-1 clean build briefly did). Re-run `build.sh` after edits settle. The
current repo state (`summary.txt` / `SHA256SUMS`) is consistent with `src/` = `ee8a7aee…` +
smoke `3b7460ef…`. The phase-1 clean-checkout build evidence is kept under
`build/rattle-arm64/clean-checkout-build/` and marked historical.

The **proof crate** (`prove.sh`) excludes `src/lib.rs` and `src/tests.rs` from its
single-crate copy and does not compile `tests.rs`; its inputs are `src/*.rs` minus those two +
the smoke main (14 modules + `main.rs` = 15 `.rs` files now): current hash `112400f2…`
(main.rs 10 529 B), batch-2-first `61c5dd46…` (main.rs 7 983 B), phase-1 12 `.rs` files
`045ba965…` (main.rs 7 933 B). See [Full Rattle proved verdict](#full-rattle-proved-verdict).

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

**Batch-2 rebuilds (current).** After batch 2 landed (new `bind_group.rs`, `vertex.rs`,
`view.rs`; updated `flags.rs`, `lib.rs`) and the B2-1 fix (23:38), a `build.sh` run at
**23:39:46** took **26 s**: all 14 library steps cached; the 4 wgpu steps 21 s (interface 3,
object 7, tests interface 3, tests object 8) + 3 smoke steps 1 s (interface 0, object 1,
link 0) → `src/` `ee8a7aee…`, smoke `2352e4c9…`, `RATTLE BUILD OK`. The smoke was then
extended at 23:47 (hash `3b7460ef…`); a second run at **23:47:40** took **6 s** and rebuilt
only the 3 smoke steps (2 s: interface 1, object 0, link 1) → current smoke ELF 432 856 B
`3a1e2291…` (wgpu + library cached). `build/rattle-arm64/summary.txt` is this 6 s run; the
26 s summary is `build/rattle-arm64/run-logs/build-batch2-first-rebuild.out`. The 31-line
`SHA256SUMS` was verified with `shasum -a 256 -c`. No `--force` cold rebuild was run for
batch 2 (the library is pinned and its 21 artifacts are unchanged; a cold full build is
~6–7 min as measured in phase 1). The pre-fix 23:33 build (`945444d3…`) was superseded and is
not batch-2 evidence.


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
`SHA256SUMS` (all 31 artifact hashes), `summary.txt` (the batch-2 6 s smoke-extension
rebuild), and `logs/` (all `.out`/`.err`/`.cmd`). It also holds the evidence archive:
`run-logs/` (run-level console logs + `README.txt`), `clean-checkout-build/` (phase-1
history: `summary.txt`, `SHA256SUMS`, `README.txt`), `proof/` (current batch-2
extended-smoke proved ELF + logs + `src/` + `README.txt` + `SHA256SUMS`; historical
`proof/batch-2-first/`, `proof/phase-1/` and `proof/lead-manual/`).

The hashes below are the **current batch-2 extended-smoke snapshot** (`src/` = `ee8a7aee…`,
smoke = `3b7460ef…`); `shasum -a 256 -c build/rattle-arm64/SHA256SUMS` passes (31 lines).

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

**wgpu / smoke artifacts** (current batch-2 extended-smoke state; `src/` `ee8a7aee…`, smoke `3b7460ef…`):

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `wgpu_rattle.rti` | 262 862 | `c6f2dbbfa19593443403e7878de7a32708ea572a2a1df94cf6591c491fae0427` |
| `wgpu_rattle.rtc` | 93 224 | `a965f4eb0d2bdc4d211ad538a6ff8a848163bc1cb96acecf57c67b5830ecd479` |
| `wgpu_rattle.object` | 1 463 438 | `4b9b222477766041f29783c7b3476ea611c1395a64b32468318868cf2f6ead8f` |
| `wgpu_rattle_tests.rti` | 265 502 | `abf10f1f06bcd22f7259bb46544a9d713417edef3611478d7186d75357678cc0` |
| `wgpu_rattle_tests.rtc` | 93 224 | `2dc6679f0add2d4c26fdb01cfdb4f930b5ca266b10d9de0b3a33bff496fb385e` |
| `wgpu_rattle_tests.object` | 1 604 246 | `968d79cb103faf0aeecf64110c1fa4f48d45656f6b52a0ed61d719fea6b95a3d` |
| `wgpu_rattle_smoke.rti` | 301 | `75efc7de2a346de9bdd925fc11c00df278f6b5c118022e10c7aed402e2f96977` |
| `wgpu_rattle_smoke.rtc` | 214 | `767e5688e1f0bd978b2768fb07816488c696d17d8da29f3974a5205a21a2fb37` |
| `wgpu_rattle_smoke.object` | 62 155 | `41b4cf1f022ab362119ee058af16d10489a75cefb2e066f5ab19ea87bfe124cf` |
| `wgpu_rattle_smoke.elf` | 432 856 | `3a1e229193b5a7823cd79929572d4fafc7c62399a672d3d841712f3ec0ab87b2` |

The current smoke ELF is `ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), static-pie
linked, BuildID[xxHash]=41ecbe75696647b9, not stripped`, 432 856 bytes, SHA-256 `3a1e2291…`;
it **exited 0 under qemu-x86_64 via `run-linux.sh`** (23:52). The previous batch-2-first ELF
was `562994b7…` (365 872 B, BuildID `b2af2885751f46cf` — the same ELF as phase 1, because the
pre-extension smoke main did not use the new batch-2 modules); it also exited 0, as did the
pre-script manual-pass ELF (330 360 B, `654fac…`, BuildID `4ad9b04b71588ff0`). The
intermediate `*.object` files are Rattle objects, not ELF relocatables: `file` reports `data`.

**Historical hashes (files overwritten; recorded here / in earlier `summary.txt`).**

- **Phase 1** (pre-batch-2; `src/` `1a44580c…`): wgpu/smoke were `wgpu_rattle.rti` 171 369 /
  `1a35e7e4…`, `.rtc` 59 963 / `370d5ac4…`, `.object` 964 321 / `fed693fd…`;
  tests `.rti` 174 009 / `1c8d0dde…`, `.rtc` 59 963 / `20f81609…`, `.object` 1 108 270 /
  `0fa1c871…`; smoke `.object` 44 494 / `e7e9cb72…`; smoke ELF `562994b7…` (365 872 B).
- **Batch-2-first** (`src/` `ee8a7aee…`, smoke `2352e4c9…`): the 6 wgpu artifacts are the
  same as current; smoke `.object` 44 494 / `298486a4…`; smoke ELF `562994b7…` (365 872 B);
  proved ELF `77043f08…` (234 248 B) preserved in `build/rattle-arm64/proof/batch-2-first/`.
- **Phase-1 proved ELF** `229b0083…` (230 152 B) is preserved in
  `build/rattle-arm64/proof/lead-manual/` and `proof/phase-1/`.

## Running the x86-64 ELF (qemu in an arm64 Linux VM)

Because the output is x86-64 Linux, it cannot run natively on this Mac. The recorded way to
execute it is **QEMU user-mode emulation inside an arm64 Alpine Linux VM** — no Rosetta and no
x86 hardware. This part is optional: `setup.sh` and `build.sh` never use the VM.

The VM used in this session (Lima 2.3.1; created 2026-12-19 after the build artifacts existed):

| Property | Value |
|---|---|
| Lima / `limactl` | Lima v2.3.1; `limactl` at `~/.local/lima/bin/limactl` (Darwin-arm64 release tarball) |
| Instance | `rattle-alpine`, `template:alpine`, created with `--cpus=2 --memory=2 --disk=8`, mounts `/Users/xiaojun/wgpu:w` and `/Users/xiaojun/rattle:w` |
| Guest | Alpine Linux 3.24.4, `Linux … aarch64` (kernel 6.18.60-0-virt), 2 vCPUs / 2 GiB |
| Emulator | `qemu-x86_64` 11.0.5-r0 from Alpine (`/usr/bin/qemu-x86_64`) |
| ELF run | manual-pass 330 360 B `654fac…`; phase-1 / batch-2-first 365 872 B `562994b7…`; current extended-smoke 432 856 B `3a1e2291…` — **all exit 0** |

One-time setup commands (as recorded; network is needed for the Alpine image and `apk`):

```sh
export PATH="$HOME/.local/lima/bin:$PATH"
limactl create --name rattle-alpine --tty=false --cpus=2 --memory=2 --disk=8 \
  --mount=/Users/xiaojun/wgpu:w --mount=/Users/xiaojun/rattle:w template:alpine
limactl start rattle-alpine --tty=false
limactl shell rattle-alpine -- sudo apk add --no-cache qemu-x86_64
```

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

The smoke ELF was `562994b7…` (365 872 B) from the phase-1 rebuild through the
batch-2-first rebuild; after the smoke was extended at 23:47 it became `3a1e2291…`
(432 856 B, BuildID `41ecbe75696647b9`). `run-linux.sh` ran the current batch-2 artifact at
23:52 → exit 0; the earlier `562994b7…` and manual-pass `654fac…` ELFs also exited 0. The
`run-linux.sh` error paths were exercised too: missing VM → setup instructions + exit 2;
missing `limactl` → instructions + exit 1; non-x86-64 ELF (`/bin/ls`) and missing ELF →
clear error.

`run-linux.sh [ELF]` checks/prints setup instructions if `limactl`, the VM, `qemu-x86_64`
inside the VM, or the ELF inside the VM is missing; it starts a stopped VM, refuses a
non-x86-64 ELF, passes through the VM's exit code, and prints the ELF path + SHA-256 it ran.
The recorded VM mounts `$RATTLE_WGPU_ROOT` and `$RATTLE_DIR` writable at the same paths, so
`build/rattle-arm64/wgpu_rattle_smoke.elf` and `$RATTLE_DIR/local/wgpu/wgpu_rattle_smoke.elf`
are both visible inside it (`run-linux.sh` prefers the `build/` copy, falls back to the
`local/wgpu` one). Environment overrides: `RATTLE_LIMA_VM` (default `rattle-alpine`),
`RATTLE_LIMACTL`.

**What the exit 0 means and does not mean.** The smoke `main` returns 0 only if its checks
(extent/mip math, format table, texture/buffer/binding/copy validation branches) all match.
So this is real evidence that the compiled program behaves as intended on x86-64 Linux under
QEMU user-mode emulation. It is **not** native arm64 execution, **not** a Rattle memory-safety
verdict or AnTT proof, and **not** a general correctness result. QEMU emulation is a run, not
a proof; it also does not make the ELF runnable natively on macOS.

`run-linux.sh` accepts any x86-64 ELF produced by this workflow; `wgpu_rattle_tests.object`
has no `main` and is not runnable (test bodies were compiled, not executed).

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
2. Ensure the full Rattle release (download / verify / extract if missing; see above).
3. Generate `$RATTLE_DIR/local/proof-wgpu` (default `/Users/xiaojun/rattle/local/proof-wgpu`)
   from the current sources:
   - copy `src/*.rs` except `lib.rs` and `tests.rs`;
   - `main.rs` = `src/lib.rs` with the `#[cfg(test)] mod tests;` pair removed, then the smoke
     `tools/rattle-smoke/src/main.rs` body with leading `//!` doc lines stripped and
     `use wgpu_rattle::` rewritten to `use crate::`;
   - no `specs/`, no `proofs/`; `tests.rs` and the Cargo integration tests are **not** in the
     proof crate.
   For the current extended-smoke batch-2 `src/` (`ee8a7aee…` + smoke `3b7460ef…`) the
   generated crate is **15 `.rs` files** (14 modules + `main.rs`), tree hash
   `112400f2e10091fed47f827434b4b31ac8dad94d4c586524b9b13a9dc1496385`; `main.rs` is 10 529
   bytes and its `bind_group.rs` is byte-identical to `src/bind_group.rs` (B2-1 ascending
   fix). The batch-2-first crate (same modules + the pre-extension smoke) was 15 `.rs` files,
   tree hash `61c5dd46…`, `main.rs` 7 983 B; the phase-1 crate was 12 `.rs` files (11 modules
   + `main.rs`), tree hash `045ba965…`, `main.rs` 7 933 B. `prove.sh` records the proof-crate
   file count and tree hash in `proof-summary.txt` (the batch-2-first run used the previous
   revision of the script, so that block was restored from the preserved generated `src/`).
4. Run inside the VM, from the full-rattle directory, with the qemu wrapper:
   `./bin/rattle-run --proved --build-only --threads 2 /Users/xiaojun/rattle/local/proof-wgpu`
   (override threads with `--threads N` or `RATTLE_PROOF_THREADS`; 2 is the recorded value
   for the 2 GiB / 2 vCPU VM).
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

#### Current — batch 2, post-B2-1 fix, extended smoke (accepted)

Fresh `prove.sh` on the extended-smoke snapshot: started **2026-12-19 23:47:52**,
`--threads 2`, **exit 0 in 259 s** (`rattle-run` reported `real 4m19.338s / user 5m10.192s /
sys 0m3.281s`; two `antt: memory is short…` notices, 511/423 MiB left). Guest output path
`/home/xiaojun.guest/.cache/rattleup/proof_wgpu-aaa8a771a68147d1/proof_wgpu.bin`; the proved
ELF was copied out with `limactl copy` and checked:

- **247 768 bytes, SHA-256 `0b230298472fe3907817e85a70f284c5354ae04a66ce93a2b0f0ea083f6a170f`**;
- `ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), static-pie linked,
  BuildID[xxHash]=a115a8d0d1dfd74b, not stripped`;
- run under `qemu-x86_64` in the VM: **exit 0** (`rattle-proof-run.{out,err}`);
- proof crate: **15 `.rs` files** = 14 modules + `main.rs` (10 529 B), tree hash
  `112400f2e10091fed47f827434b4b31ac8dad94d4c586524b9b13a9dc1496385`; `bind_group.rs`
  byte-identical to `src/bind_group.rs` (B2-1 ascending fix); inputs `src/` = `ee8a7aee…` +
  smoke `3b7460ef…`.

The same snapshot was compiled by the native stage-1 `build.sh`: **26 s** at 23:39:46 (after
the `src/` change; wgpu 4 + smoke 3), then **6 s** at 23:47:40 (extended smoke only; smoke 3
rebuilt, wgpu + library cached) → current smoke ELF 432 856 B `3a1e2291…`, `run-linux.sh`
exit 0. The accepted batch-2 evidence is those stage-1 builds **plus** this `--proved` run
(`0b230298…`). Logs: `build/rattle-arm64/proof/proof-summary.txt` (includes the proof-crate
hash lines), `rattle-proof-wgpu.{out,err}`, `rattle-proof-run.{out,err}`; console copies in
`build/rattle-arm64/run-logs/{prove-batch2-final.*, build-batch2-smoke-extend.out}`.

#### Batch-2-first — post-B2-1 fix, before the smoke extension (historical intermediate, preserved)

Started 23:40:17, `--threads 2`, exit 0 in **260 s** (`real 4m20.270s / user 5m16.736s /
sys 0m3.275s`), proved ELF **234 248 bytes, SHA-256 `77043f08…`, BuildID
`3c5b21372ae887ea`**, qemu exit 0; proof crate 15 `.rs` files, tree hash `61c5dd46…`
(`main.rs` 7 983 B; smoke `2352e4c9…`); inputs `src/` `ee8a7aee…`. Archived in
`build/rattle-arm64/proof/batch-2-first/` (binary, logs, summary, `src/`, README, SHA256SUMS);
superseded by the extended-smoke current run above.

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

**Phase-1 and batch-2-first are historical: do not quote `229b0083…` / 230 152 B (phase 1)
or `77043f08…` / 234 248 B (batch-2-first) as current.** The current accepted proof is the
batch-2 extended-smoke `0b230298…` / 247 768 B ELF above. See
`build/rattle-arm64/proof/README.txt`, `proof/phase-1/README.txt`,
`proof/batch-2-first/README.txt`, and `build/rattle-arm64/proof/SHA256SUMS` (51 lines;
`shasum -a 256 -c` passes).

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
  rattle-proof-run.out/.err, proof-summary.txt}` — **current batch-2 extended-smoke**
  artifacts (247 768 B ELF `0b230298…`; 15-file `src/`, hash `112400f2…`); full distribution:
  `$RATTLE_DIR/local/full-rattle/`; tarball: `$RATTLE_FULL_RELEASE_DIR/` (default
  `~/.local/rattle-linux/`).
- copied: `build/rattle-arm64/proof/{proof_wgpu.bin, rattle-proof-wgpu.out,
  rattle-proof-wgpu.err, rattle-proof-run.out, rattle-proof-run.err, proof-summary.txt,
  README.txt, src/*.rs (15), SHA256SUMS}`.
- historical archives: `proof/batch-2-first/` (the 77043f/234 248 B proof, pre-smoke-extension;
  own README + SHA256SUMS), `proof/phase-1/` (`README.txt`, `prove-rerun.{out,err}`) and
  `proof/lead-manual/` (lead's original phase-1 `229b0083…` ELF + logs + `NOTE.txt`, marked
  PHASE-1). The proof `SHA256SUMS` covers 51 files including all archives
  (`shasum -a 256 -c SHA256SUMS` passes).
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

# full Rattle --proved verdict (first use downloads/extracts full-rattle; ~4 min run)
scripts/rattle-arm64/prove.sh
scripts/rattle-arm64/prove.sh --threads 2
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
2). `setup.sh`/`build.sh` also honour the pinned provenance variables, but overriding them is
only for experimenting with another release.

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
  `rattle.real` is active in the VM (the proof cache is shared). Typical run: ~4 min with
  `--threads 2` (259 s current; 260 s batch-2-first; phase-1 took 193 s / 3 m 14.073 s). Run
  it after `src/` edits have settled: the proof is about the source snapshot recorded in
  `proof-summary.txt` (which now records the proof-crate file count + tree hash) and
  `proof/README.txt` says which snapshot is current. Historical archives:
  `build/rattle-arm64/proof/batch-2-first/` (77043f08…, pre-smoke-extension) and
  `proof/phase-1/` + `proof/lead-manual/` (lead's phase-1 run, marked PHASE-1); the batch-2
  pre-fix run is not accepted.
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

**Verified for the current batch-2 snapshot (post-B2-1 fix, extended smoke; `src/`
`ee8a7aee…`, smoke `3b7460ef…`):**

- post-fix `build.sh` at 23:39:46: **26 s**, exit 0, `RATTLE BUILD OK`; all 14 library steps
  cached; wgpu 4 steps (21 s) + smoke 3 steps (1 s) built (smoke then `2352e4c9…`).
- after the 23:47 smoke extension (smoke `3b7460ef…`): `build.sh` at 23:47:40 in **6 s**
  rebuilt only the 3 smoke steps (2 s; wgpu + library cached); current smoke ELF **432 856 B,
  SHA-256 `3a1e2291…`, BuildID `41ecbe75…`** exits 0 under `qemu-x86_64` via `run-linux.sh`
  (23:52); 31-line `build/rattle-arm64/SHA256SUMS` verifies with `shasum -a 256 -c`.
- current `prove.sh` (23:47:52 + 259 s, `--threads 2`): exit 0; proved ELF **247 768 B,
  SHA-256 `0b230298…`, BuildID `a115a8d0d1dfd74b`**; exits 0 under qemu; proof crate **15
  `.rs` files** (14 modules + `main.rs`, 10 529 B), tree hash `112400f2…`; `bind_group.rs`
  is byte-identical to `src/bind_group.rs` (B2-1 ascending fix); 51-line
  `build/rattle-arm64/proof/SHA256SUMS` verifies. Logs: `proof/proof-summary.txt`,
  `rattle-proof-wgpu.{out,err}`, `rattle-proof-run.{out,err}`; `run-logs/prove-batch2-final.*`.
- module counts: `src/` = 16 `.rs` files (14 modules + `lib.rs` + `tests.rs`); proof crate =
  15 `.rs` files (14 modules + `main.rs`); batch 2 added `bind_group.rs`, `vertex.rs`,
  `view.rs`; the smoke was extended at 23:47 to cover them.
- historical batch-2-first (post-B2-1 fix, before the smoke extension): 260 s; proved ELF
  234 248 B `77043f08…`, proof crate 15 files `61c5dd46…`; preserved in
  `proof/batch-2-first/`, not current.
- a 23:33:06 pre-fix build (`src/` `945444d3…`) and a 23:38 pre-fix proof run (proof crate
  `030fbe77…`, ~279 s) existed; they are **not accepted** as batch-2 evidence.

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
- a **cold** (`--force`) rebuild or fresh clean-checkout build for batch 2: batch 2 was
  incremental (26 s for the `src/` change + 6 s for the smoke extension; library steps
  cached, 21 library artifacts unchanged since phase 1); the 435 s clean-checkout identity
  result is phase-1 only;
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
  recorded tree hash (current: `src/` `ee8a7aee…` + smoke `3b7460ef…` → proof crate 15 files
  `112400f2…`); it does not cover `src/tests.rs`/Cargo integration tests, and there are no
  AnTT functional contracts. A source edit invalidates it for the new source — re-run
  `prove.sh` after edits settle. It is not a security audit, and the proved binary is
  x86-64 Linux (run under qemu here). Batch-2-first (`77043f08…`) and phase-1 (`229b0083…`)
  hashes are historical; the batch-2 pre-fix run is not batch-2 evidence.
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
| [`docs/local-rattle-arm64.md`](local-rattle-arm64.md) | this document |
| [`tools/rattle-smoke/src/main.rs`](../tools/rattle-smoke/src/main.rs) | smoke source (not modified here; the proof crate embeds it as `main`) |
| `build/rattle-arm64/` | generated: `libs/` (21 files), 10 flat wgpu/smoke artifacts, `logs/`, `summary.txt`, `SHA256SUMS` |
| `build/rattle-arm64/logs/` | every `.out`/`.err` and the exact per-step `*.cmd` argv, copied from `$RATTLE_DIR/local/logs` |
| `build/rattle-arm64/proof/` | generated by `prove.sh`: current batch-2 extended-smoke `proof_wgpu.bin` (247 768 B, `0b230298…`), `rattle-proof-wgpu.{out,err}`, `rattle-proof-run.{out,err}`, `proof-summary.txt`, `README.txt`, `src/` (15 `.rs`, hash `112400f2…`), `SHA256SUMS` (51 files); historical `batch-2-first/` (77043f08…), `phase-1/`, `lead-manual/` (lead's phase-1 run, marked PHASE-1) |
| `build/rattle-arm64/run-logs/` | run-level logs + `README.txt`: phase-1 `build-force`, `build-cached-smoke-rebuilt`, `build-all-cached`, `build-rebuild-after-tests-edit`, `build-final-all-cached`, `clean-checkout-build`, `prove`, `clean-setup-partial`, `setup-bad-url-retry`; batch-2-first `build-batch2-first-rebuild.out`, `prove-batch2-first.{out,err}`; batch-2 current `build-batch2-smoke-extend.out`, `prove-batch2-final.{out,err}`, `prove-batch2-final-timing.err` |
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
