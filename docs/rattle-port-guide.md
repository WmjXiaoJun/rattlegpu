# Rattle port guide: building and verifying `wgpu_rattle`

This guide explains how this repository is meant to be built and verified with
[Rattle](https://github.com/anthropics/rattle), what Rattle's Rust dialect does
to our source, and what its verdict does and does not mean. It is written
primarily for the upstream x86-64 Linux Bazel path. **Update (2026-12-19):**
a native arm64 macOS workflow was subsequently set up and run; stage 1
compiled the crate and the full Rattle `rattle-run --proved` pipeline produced
a verdict for the Rust-dialect proof bundle. See
[`local-rattle-arm64.md`](local-rattle-arm64.md) and
[Status](#status-what-has-and-has-not-been-run) below. The Linux Bazel path
described here was still not run.

The port is a Rattle crate named **`wgpu_rattle`** whose source is ordinary
`.rs` files in **Rattle's Rust dialect**. There are no `requires`/`ensures`
contracts and no AnTT proofs in this repository yet: the Rattle build's
guarantee is a **memory-safety verdict** (checked arithmetic, no undefined
behaviour), while functional correctness is covered by tests against
`wgpu-types` 31.0.1. `docs/verification-plan.md` has the assurance statement
and the planned AnTT obligations; `docs/porting-roadmap.md` has the staged
plan for the rest of wgpu.

Upstream references are to the `anthropics/rattle` snapshot
`3237c1496bb7566637d2bacf51c67d8c984d4e56` (the tree reviewed for this port).
Paths are relative to that repository's root; its Bazel workspace is the
`rattle/` subdirectory. The "[Upstream sources](#upstream-sources)" section at
the end links every file and section cited here.

---

## 1. Short version

| Question | Answer |
|---|---|
| Rattle crate identifier | `wgpu_rattle` — the **Bazel target name**, not the Cargo package name `wgpu-rattle` |
| Crate root | `src/lib.rs`; modules are `src/*.rs` (`mod name;` finds `name.rs`) |
| Language | Rattle's Rust dialect: every `.rs` file is in the dialect with no attribute |
| Contracts / proofs | None yet. `.rs` files may not contain contracts, ghost code or `#![dialect(..)]`; `specs/` and `proofs/` are empty |
| Build target | `//:wgpu_rattle` (`rattle_library`), in `BUILD.bazel` |
| Test target | `//:wgpu_rattle_test` (`rattle_test`, `crate = ":wgpu_rattle"`) |
| Rattle-run tests | `#[test]` items under `src/`, included by `#[cfg(test)] mod tests;` → `src/tests.rs` (currently 14 tests, oracle-free) |
| Cargo-only tests | `tests/*.rs`: differential oracle against crates.io `wgpu-types` 31.0.1. **Rattle cannot compile these** (no package manager / external crates). `cargo test` runs them; the Rattle build does not |
| Build command (Linux) | `bazel build //:wgpu_rattle`, then `bazel test //:wgpu_rattle_test` |
| Or | `scripts/check-rattle.sh` (preflight + both, or `--build`, `--test`, `--preflight`, `--unproved`) |
| This host | macOS/arm64: upstream Bazel path cannot run. The native arm64 workflow in `scripts/rattle-arm64/` does run: stage 1 compile + full Rattle `--proved` verdict under qemu; see `local-rattle-arm64.md` |
| Local arm64 commands | `scripts/rattle-arm64/setup.sh`, `build.sh`, `prove.sh`, `run-linux.sh` |
| What a green Rattle build means | Rust-dialect functions and the test harness have Rattle's memory-safety verdict for x86-64 Linux. It does **not** prove functional correctness, termination or panic-freedom |
| Without proofs | `bazel build --output_groups=code //:wgpu_rattle` or `rattle build --unproved`: no verdict, no guarantees, even for safe code |

---

## 2. What Rattle sees in this repository

`rattle_library` reads the package's `src/`, `specs/`, `proofs/`, `lemmas/` and
`BUILD.bazel`; `_defaults` in `rattle/bazel/rules.bzl` globs `src/**` and
`proofs/**/*.antt` and sets the root to `src/lib.{rs,rt}`. So:

| Path | Rattle build | Cargo shadow suite |
|---|---|---|
| `src/lib.rs`, `src/*.rs` | Crate source (Rust dialect) | Same files, compiled by rustc |
| `src/tests.rs` | Tests via `#[cfg(test)] mod tests;`; proved and run by `rattle_test` | Also compiled by `cargo test` as unit tests |
| `tests/*.rs`, `tests/common/mod.rs` | **Not part of the build** (outside `src/**`; use `wgpu-types` from crates.io) | Differential and validation tests |
| `Cargo.toml`, `Cargo.lock` | Ignored. Rattle has no package manager and reads no Cargo metadata | Package manifest / dev-dependency |
| `specs/`, `proofs/`, `lemmas/` | Picked up if they ever contain `.antt` files; currently empty | Ignored |
| `BUILD.bazel`, `MODULE.bazel`, `.bazelrc`, `.bazelversion` | Build definition | Ignored |
| `docs/`, `scripts/` | Not part of the crate | Not part of the crate |

Consequences worth remembering:

* **The crate name is the target name.** `rattle/bazel/rules.bzl` says "A crate
  is identified by its target's name alone, so two crates in one program can't
  share one." `REFERENCE.md` §"A crate": "The rule's name is the crate's, so it
  has to be an identifier, and not a keyword." The Cargo package `wgpu-rattle`
  and the manifest are invisible to Rattle. Any AnTT names would be
  `Rattle.wgpu_rattle...`; renaming the target is a crate-identity change.
* **Every `.rs` file is in the dialect**, with no attribute, and "it covers that
  file alone" (DIALECT §".rs files"). A `.rt` submodule would be plain Rattle
  unless it had `#![dialect(Rust)]`; we have none.
* **A `.rs` crate root makes the crate unconfined.** DIALECT §".rs files": "As a
  root, it makes its crate unconfined." That is why `assert!`/`assert_eq!` in
  `src/tests.rs` may print messages, and why the crate can panic with a message.
  It also means `panic!`, `assert!` and the like are ordinary names in `.rs`.
* **`.rs` is responsible for the whole crate's dialect status.** Plain Rattle's
  linearity rules do not leak into `.rs` code: "types are dropped with no
  `derive`" (DIALECT intro), and `struct S` gets implicit `Drop`.
* **The root may be `.rt` too, but ours is `.rs`.** Moving the root to `.rt`
  with `#![dialect(Rust)]` would let us write contracts and crate attributes
  such as `#![targets(..)]`, but then `.rt` rules apply as well (marks become
  contracts, and the dialect's `unconfined_by_default` setting is documented
  for a `.rs` root). Do not do that casually.
* **Tests in `src/` are proved too.** `rattle/tests/runner/README.md`: "Tests
  and their helpers are proved like any other function, by every build of a
  proved crate." A failing proof in a test fails the build, not just the test
  run.

---

## 3. Rattle's Rust dialect: rules that shape our source

The dialect is defined in `rattle/tests/dialect/README.md` (DIALECT below) and
summarised in `GUIDE.md` §"Starting without proofs" and `REFERENCE.md`
§"Starting with no proofs". The key sentence is the opening of DIALECT:

> "It is sugar for ordinary Rattle. The borrow checker, MIR, the logic and the
> backends never see it, so its programs get ordinary verdicts. Like the rest
> of the front end, the desugaring is trusted. It is proved safe, but it has no
> spec, and only tests check what it does."

### 3.1 Files, editions, attributes

* `.rs` = dialect; `mod name;` finds `name.rt`, `name.rs` or `name/mod.rs`.
  `#[path = ".."]` is limited to the crate root's folder and reads `.rs`.
* `.rs` gets **edition 2024** rules unless the rule's `crate_edition` says
  2015/2018/2021. `Cargo.toml` is edition 2024 and our `.rs` files rely on
  2024 defaults (e.g. array `into_iter()` yielding values), so **no
  `crate_edition` attribute is set**.
* `.rs` may use `cfg`, `cfg_attr` and `cfg!`. The target fixes every condition
  except `test`, `debug_assertions` and the features; `target_feature` never
  holds. Features come from the `crate_features` rule attribute, `env!` /
  `option_env!` only see `crate_env` (DIALECT §"Conditions"). We use none of
  these; if `cfg(feature = "…")` is ever added, put the features in
  `crate_features` in `BUILD.bazel`.
* **No lints.** DIALECT §"Conditions": "There are no lints, so in any file
  `allow`, `deny`, `forbid` and the like are erased too." `src/lib.rs` has
  `#![forbid(unsafe_code)]` and `#![allow(dead_code)]`: rustc enforces/uses them;
  Rattle erases them, so they add no Rattle guarantee (and no Rattle error).
* **No contracts, ghost code, or `#![dialect(..)]` in `.rs`.** "Marks such as
  `#[total]` count as contracts." We cannot add `#[total]`,
  `#[never_panics]`, `requires`, `ensures` or `#[unconfined]` to a `.rs` file.
* `#[must_use]`, `#[non_exhaustive]` and `#[inline]` are accepted; `must_use`
  is currently a no-op (`rattle/compiler/resolve/src/attributes.rt`: "Nothing
  reads `must_use` yet"). Our only `#[must_use]` is on `Limits::defaults`.
* `#[derive(..)]` supports the built-in derives (`Clone`, `Copy`, `Debug`,
  `Default`, `PartialEq`, `Eq`, `Hash`, …). No procedural macros; a hand-written
  `PartialEq`/`Ord`/`Hash` is a *lawful* trait and needs AnTT specs/proofs
  (`REFERENCE.md` §"Other rules": "A written `PartialEq` or `Ord` states its
  function in `specs/Impls.antt`, and proves its laws in `proofs/Impls.antt`").
  We only **derive** comparisons/hashes, which in the dialect are the loose
  versions (see §3.5) and need no proof.
* Doc comments, `#[derive(Default)]` on tuple structs, `#[derive(Hash)]` on
  enums, `#[must_use]`, `&'static str`, `matches!`, `assert!`/`assert_eq!` and
  `Vec` are all used by Rattle's own code or documented in the dialect. They
  still get exercised on the first real Linux run — this host cannot do it.

### 3.2 Checked operations instead of proof obligations

In the dialect:

> "integer overflow, division by zero, a shift that is out of range and a bad
> index all panic, and a panic aborts. A cast between integers truncates, and
> one from a float to an integer saturates. A float may be a NaN, and types are
> dropped with no `derive`." (DIALECT intro)

The settings table maps these to desugarings: `a + b`, `a[i]`, `&s[i..j]`,
casts and `sqrt`, `split_at` become checked operations (DIALECT §"Settings",
`checked_operations` / `lossy_casts` rows). In a **function body** the dialect's
rule is: "So in a function, no operator, cast or index leaves a goal. The
exception is `j` in a receiver like `rows[i][j]`, if both index slices and the
call's arguments write to `rows`." (DIALECT §"Settings", after the table.)

For this port that means:

* `a + b`, `a - b`, `a * b`, `a / b`, `a % b`, `a << n`, `a[i]` are **runtime
  checks that panic**. They are memory-safe (no UB, no wraparound) but they are
  not `Err` values. `src/copy.rs` and `src/binding.rs` use
  `checked_add`/`checked_mul`/`checked_sub` where an overflow must become an
  `Err`, and the copy helpers return explicit errors where upstream would
  `unwrap()` or divide by zero. Review new code the same way: a reachable panic
  on a valid argument is a functional bug even though it is not UB.
* `x as u64` on a `u32` (and similar widening) is lossless and leaves no goal.
  A narrowing cast truncates; a float→int cast saturates. Upstream casts that
  rely on Rust's semantics must be checked case by case.
* **Constants and statics keep Rattle's proof rules**, not the dialect's runtime
  checks. DIALECT §"Settings": "A constant or a static keeps Rattle's operators
  and indices, except that a static or a scalar constant may compute a NaN. In
  a constant that is one expression, its arithmetic's goals come with their
  answers, but for a shift of a `usize` or an `isize`." So a one-expression
  `pub const COPY_SRC: Self = Self(1 << 0);` (as in `src/flags.rs`) is fine,
  but do **not** write a `const` that shifts `usize`/`isize`, or that calls a
  library `const fn` (`AtomicUsize::new(0)`, `size_of`, …): those need the rule
  attribute **`const_eval = True`**. We have no such constants today.
* `#[derive(Default)]` and `impl Default` are ordinary trait machinery; default
  values in `src/limits.rs` (`Limits::defaults()`) are a normal function, not a
  `const`.
* `u32::leading_zeros` exists in Rattle's core (`rattle/library/core/src/num/
  bits.rt`; used by `num/counting.rt`), so `src/extent.rs`'s `max_mips` is fine.
* `u32`/`u64` arithmetic is what the buffer/texture limits are expressed in.
  Keep it that way: `usize` is only an index type here.

### 3.3 Panics abort; there is no unwinding

* "There is no unwinding, so a panic kills the process with `SIGILL` without
  running any destructors." (GUIDE §"Panics abort"; REFERENCE §"A panic
  aborts" adds: "A stack overflow prints nothing, and dies by `SIGTRAP`.")
* So: no `catch_unwind`, no unwinding-based cleanup, no recovery from a
  failed `assert!` inside a test process. `rattle_test` runs each test "in a
  process of its own, so an abort or a timeout fails only that test"
  (`tests/runner/README.md`).
* In the unconfined `.rs` crate, `panic!`, `assert!` and `assert_eq!` can print
  their message; a failed `assert_eq!` shows the values. (Outside an unconfined
  crate they have no message — DIALECT/runner README.)
* A panic is **not** an `Err`. `docs/verification-plan.md` states the rule for
  this port: every externally reachable invalid input must return an `Err`
  variant, not abort. The dialect's proof does not enforce that; tests and
  review do. The arithmetic-heavy helpers were totalized for extreme
  arguments: `theoretical_memory_footprint` uses `saturating_mul`,
  `align_to` uses `saturating_add`, `padded_buffer_size` uses
  `saturating_add`, and `physical_size` multiplies with `saturating_mul`.
  For inputs within the validation limits this is identical to upstream;
  outside them the value saturates rather than panicking.

### 3.4 Linearity, drops, and generics

* In the dialect, implicit `Drop` is on: "`struct S`" gets the behaviour of
  `#[derive(Drop)]`, and "types are dropped with no `derive`" (DIALECT intro
  and Settings table, `implicit_drop`). Our structs/enums are ordinary Rust
  value types.
* Plain-Rattle linear values stay linear: "Rattle's linear types stay linear.
  So do the parameters of a Rattle trait's method…" (DIALECT §"Limits"). None
  of our types use linearity; we only use `std` containers and own types.
* Traits are dropped implicitly too (`trait A` implies `A: Drop` in dialect
  terms); generic code that drops a `T` is accepted. We have no generic code.
* Generic functions are proved once and compiled once; monomorphization is
  optional (GUIDE §"Monomorphization is optional"). Generic code can abort if a
  type is too large, nests too deeply (default depth 128,
  `--//bazel:max_type_depth`) or contains itself (REFERENCE §"Generic code is
  compiled once"; §"What is missing"). We are almost entirely monomorphic;
  `Limits`' 61 fields are about four 16-field depth levels. If the crate grows
  generic machinery, watch this limit.
* An executable reserves 256 MiB of address space for generic type tables by
  default (`table_space` attribute); irrelevant to the validation slice, worth
  knowing for a future `wgpu-core` port.

### 3.5 Comparisons and collections are "loose"

`DIALECT` §"Comparisons": in the dialect `PartialEq`, `Eq`, `PartialOrd`, `Ord`
and `Hash` mean `std::lang::rust`'s **loose** traits, "which have none [laws],
and may compare two types. The maps, the sets, the heap and sorting are that
module's too, and are proved only safe."

* Our derives of `PartialEq`, `Eq` and `Hash` are loose; that is fine for
  validation predicates and tests, which never rely on ordering laws or use
  these types as lawful `BTreeMap`/`HashMap` keys in proved code. We use no
  maps, sets or sorting in `src/`.
* **Do not add `HashMap`/`HashSet` without reading this:** "`HashMap::new()` and
  `HashSet::new()` have a fixed seed here too, so keys that an adversary picks
  can make them quadratic." (DIALECT §"Comparisons"). A server-like use needs
  `RandomState`. Our slice has none.
* Loose collections are different types from the lawful ones
  (`from_native`/`into_native` convert); "A loose type doesn't meet a lawful
  bound." Do not mix them with lawful bounds.
* `derive(Hash)` on an enum "tells variants apart by their position, as a
  `usize`" (DIALECT §"Comparisons"); no code depends on hash values.
* If functional proofs ever need ordered comparisons, the lawful traits are
  `std::lang::rust::native`'s and then a hand-written impl needs AnTT laws
  (`REFERENCE.md` §"Other rules"). Stay with derives for now.

### 3.6 No `str`, `[T]` or `dyn Trait` types; `?Sized` is restricted

DIALECT §"What has no size": "`str`, `[T]` and `dyn A` aren't types here either,
so a `?Sized` parameter is never one of them." A `&str` or `&[T]` is a two-word
library struct; a generic `P: ?Sized` can be passed a `&str`/`&[T]` only under
particular bounds ("The reference then stands in as `P`"), and "No code may take
or print the address of a `?Sized` value, or take its size or the size of a type
that may point to one."

Practical rules for the port:

* Use `&str`, `&[T]`, `String`, `Vec<T>` and `Option<T>` the way `src/` already
  does. Do not introduce `T: ?Sized` APIs, `dyn Trait` values, `impl Trait`
  returns over unsized types, or `str`/`[T]` impls.
* `Box<dyn Trait>` is a library struct and is supported as a pointer value, but
  it brings the "What has no size" and "Gotchas in lookup" limits with it. The
  validation slice needs no trait objects.
* There is no `&dyn Error` / `Box<dyn Error>` error plumbing in our design:
  error types are concrete enums with derived `Debug`/`PartialEq`/`Eq`. Keep it
  that way; it is both more Rattle-friendly and easier to test.

### 3.7 Method lookup can differ from rustc

DIALECT §"Gotchas in lookup" is a long list. The headline: "a call takes the
first method that fits, by Rattle's types and Rattle's library. That may not be
the one that you expect, and nothing warns of it yet. A verdict is about the
method that runs. To be sure of one, call it through its trait, as
`Trait::name(&value)`." Examples relevant to us: library extra methods can
shadow user trait methods; "A reference is `Drop`, so calling your own
`fn drop(self)` through one finds `Drop::drop`"; "`clone` and `to_owned` copy a
reference to a library type that lacks `Clone`"; `String` is not `Deref` or
`Index<RangeFull>`.

Our `src/` uses inherent methods, primitive methods, `Vec` methods and derived
traits only; no user-defined trait impls except `Default` and `From` (neither
has lookup traps in the list). New code that adds a trait with a common method
name (`to_string`, `len`, `cmp`, `as_ref`, `clone`, `is`, `downcast_*`) should
call the trait path explicitly and get a Rattle run before being relied on.

### 3.8 Threads, async, pinning, unsafe

These are available in Rattle but **deliberately not used by this slice**:

* **Threads**: `std::thread`, `Mutex` (plain `Mutex` "needs no proof, and may
  deadlock"; `Mutex<T, Leveled>` is the deadlock-free variant), atomics;
  dropping a `JoinHandle` detaches; a `Relaxed` atomic "acts as an acquire or a
  release" (REFERENCE §"Threads"). A verified program is UB-free for any thread
  schedule, but deadlock freedom needs a `#[total]` `main` and leveled locks —
  neither expressible in a `.rs` file. `src/` has no shared mutable state.
* **Async / pinning**: futures are polled through `&pin mut`, `Pin<Box<T>>` and
  `Pin<&mut T>` are aliases, `async` blocks can carry clauses, an audit of
  futures must account for `Send`/`Sync`, a linear value cannot live across an
  `await`, and polling a ready future again panics (REFERENCE §"Other rules").
  Rattle's std has no `futures`/Tokio ecosystem. The wgpu async device/queue
  API is out of scope (see §4).
* **Unsafe**: "`unsafe` marks where the borrow checker isn't enough and safety
  is shown in the logic" (REFERENCE §"Other rules"). Raw-pointer code "is
  proved by hand in separation logic" (`BY_HAND.md`), and "For now, this is
  also true of some safe code" (GUIDE; see also
  `compiler/proving/derivation/README.md` §"when you prove by hand"). `src/`
  contains no `unsafe` (and `Cargo.toml`/lib.rs `forbid(unsafe_code)` for
  rustc). If any is ever added, budget for AnTT proofs, not just a Rattle
  build.
* **Inline asm** (`asm fn`), `core::arch`, `repr(packed)`, `union`, `static
  mut`, `repr(C)` on enums, `GlobalAlloc`, `read_volatile`, `#[link]`,
  `extern "system"` and statics in `extern` blocks are absent or refused
  (REFERENCE §"What is missing"). None are used.

### 3.9 Macros and `include_*`

We use no `macro_rules!` of our own; `assert!`, `assert_eq!` and `matches!` are
standard. `MACROS.md` is about contracts inside macros (not applicable to
`.rs`). `include_bytes!` is missing; `include_str!` exists but has lookup limits
when the path comes from a macro (DIALECT §"Limits"). None are used in `src/`.

---

## 4. What can and cannot be ported today

Rattle's own summary (`rattle/README.md` §"Limitations"): "Rattle only supports
x86-64 Linux. The language and standard library are incomplete." And
`GUIDE.md` §"What is missing": no `static mut`, `union`, `repr(packed)`,
`repr(C)`/128-bit `repr` on enums, `asm!`, `core::arch`, `include_bytes!`, no
procedural macros, no build scripts, no package manager; "a full standard
library" is missing; "verified FFI" is missing; proof generation is incomplete;
compile-time checks for generic types are missing.

| Part of wgpu | Ported here? | Could it be ported today? |
|---|---|---|
| Host-independent **validation core** (`wgpu-types` metadata, extent/format/copy/buffer/binding/texture validation) | **Yes — this slice** (`src/*.rs`) | It is ordinary safe Rust over `u32`/`u64`, enums, slices, `Option`/`Result`; a natural Rust-dialect target. Memory-safety verdict achievable; functional correctness still only tested |
| Rest of the pure `wgpu-types` model (descriptors, feature tables, limits laws, more copy checks) | No | **Feasible next.** Pure data and arithmetic; `serde`/`bitflags`/`bytemuck` derives must be written by hand or dropped (as `src/flags.rs` already does for bitflags). No proc macros, no external crates |
| `naga` — WGSL front end, IR, validators, backends | No | **Not today.** It is pure Rust in principle, but huge (roadmap: ~5.1 MB), uses many external crates/derives/collections, allocates heavily and uses recursion; Rattle's std lacks many methods and there is no package manager/proc macros. Could start with a lexer/parser using only `Vec`/`String`/enums, or keep Rust naga behind a trusted boundary (not a theorem) |
| `wgpu-core` state machines (device/queue, handles, tracking, bind group/pipeline validation, error scopes, submissions) | No | **Later, in stages.** Pure algorithms, but heavy shared state, interior mutability, `Arc`/ids, async callbacks and large invariants. Rattle has `Arc`, `Mutex`, threads and `async`, but not unwinding; deadlock/termination need explicit proofs; a hand-written executor/state machine and many `std` gaps come first |
| `wgpu-hal` Vulkan/Metal/DX12/GLES/WebGPU backends | No | **Not with today's Rattle.** They are FFI over the Vulkan/Metal/DX12/GL drivers and OS surfaces. "Verifying a program prints these axioms … These programs are only verified down to MIR, so we also trust the backend's handling of them, the linker, libc and everything else in the executable" (THREAT_MODEL §"With foreign code"). "One that foreign code calls needs `proved = False`" (REFERENCE §"What is missing"). Rattle's only target is x86-64 Linux, so Metal, DX12 and browser WebGPU are excluded outright. A Linux Vulkan path could only be **conditional on trusted driver/loader axioms**, and `os::linux` lacks `mmap`, `mprotect`, `sigaltstack`, `io_uring` (REFERENCE §"What is missing") |
| Windowing, surfaces, swapchains, presentation (`winit`, `raw-window-handle`, compositor protocols) | No | **Not today.** OS/windowing FFI plus platform-specific code; same FFI and target limits. No `os::linux` coverage for the needed calls |
| Async device/queue, mapping callbacks, `Waker` plumbing, `pollster`/`futures` crates | No | **Not today as-is.** Rattle supports `async`, pinning and threads, but there is no futures/Tokio ecosystem in std, no unwinding, and polling/lifetime limits are substantial. A purpose-built executor is a research-scale subproject (Rattle's own `tests/dialect/executor` exists, but does not make wgpu's async stack portable) |
| `bitflags!`, `serde` derives, `bytemuck`, `thiserror`, `macro_rules_attribute`, build scripts | No | **No.** Proc macros and build scripts do not exist. Hand-write the generated code (`flags.rs` is exactly this) or drop the feature (serde, bytemuck) / use a small hand parser |
| `wgpu`'s public Rust API as a drop-in replacement, wgpu's tracing/serialization, wgpu's examples and integration with `winit`, `wgc`, the WebGPU CTS | No | **Not today.** Rattle has no package registry/ecosystem; the host-facing shim would itself be a port. `docs/porting-roadmap.md` phase 5 |

Two structural facts worth repeating:

* `no_std`, custom allocators and `GlobalAlloc` are not a way out: `GlobalAlloc`
  is refused and "`#![no_std]` changes nothing" in a `.rs` root (DIALECT §".rs
  files"); the compiler and std are Rattle's.
* FFI is not just "hard to prove" — the current guarantee is defined to stop
  at MIR for foreign calls. Any GPU backend would put most of the interesting
  code outside the theorem.

So: **this repository is a verified-core bootstrap, not "wgpu rewritten in
Rattle".** `docs/porting-roadmap.md` lays out phases 1–5 and the risk table.

---

## 5. Build and verification workflow (x86-64 Linux)

### 5.1 Prerequisites and cost

From `rattle/README.md` §"Getting started" and §"Building from source":

* x86-64 Linux **with AVX2**, network access, about 10 GB of disk, **gcc**, and
  **Bazelisk installed as `bazel`**. To build/run programs from a bootstrapped
  checkout: about **16 GiB** of memory.
* Bootstrapping the compiler from source also needs **rustup**, Bash ≥ 4.4,
  GNU coreutils ≥ 8.31, the `antt/` and `x86-model/` trees (in the same full
  clone), **32 GiB** of memory, and takes **four to six hours on 12 cores**.
  "A healthy run can be silent for an hour" and it "prints a harmless note
  that some functions aren't compiled."
* The Rattle rules pin **Bazel 9.3.1** in `rattle/.bazelversion`; this
  repository copies that pin in `.bazelversion` so Bazelisk picks the same
  version. `scripts/check-rattle.sh` also exports `USE_BAZEL_VERSION` from
  Rattle's file.
* The first Rattle build of our module "checks the logic and standard library,
  which takes about 5 minutes on 12 cores" (README §"Getting started").
  `REFERENCE.md` §"A crate": "Each module checks the logic and the library's
  proofs again." Budget for it; later builds are cached.

### 5.2 Get the Rattle checkout and bootstrap it

A **full clone** is required, because bootstrap reads `../antt` and
`../x86-model` relative to the `rattle/` workspace, and the workspace's
`rattle/antt` symlinks point into the repository's `antt/`. The repository
layout is:

```
../rattle/                 # git clone (repo root: README, antt/, x86-model/)
  antt/
  x86-model/
  rattle/                  # <-- Rattle Bazel module root
    MODULE.bazel
    .bazelversion          # 9.3.1
    bazel/rules.bzl
    library/std, library/core, ...
    build/rattle           # created by ./bootstrap.sh (the compiler)
    tests/outside/         # upstream example of a separate Bazel module
```

From `/Users/xiaojun/wgpu` (or whatever this repo's path is):

```sh
git clone https://github.com/anthropics/rattle.git ../rattle

cd ../rattle/rattle
(cd ../antt && rustup target add x86_64-unknown-linux-musl)
./bootstrap.sh
# ... 4-6 h on 12 cores, 32 GiB RAM. Result: ../rattle/rattle/build/rattle
cd -
```

If you already have Rattle's `build/rattle`, do not re-bootstrap. After
editing Rattle itself, `./bootstrap.sh build/rattle` rebuilds from the existing
compiler in about 45 minutes (README).

Our `MODULE.bazel` defaults `local_path_override(path = "../rattle/rattle")`,
which is exactly the module root in this layout. If you cloned Rattle
somewhere else, see §5.6.

### 5.3 Build and test the port

From this repository:

```sh
# Prove and build the crate. Success = exit status 0.
bazel build //:wgpu_rattle

# Prove the crate + test harness and run the in-crate #[test]s.
bazel test //:wgpu_rattle_test
```

Or let the helper script do the preflight and both steps:

```sh
scripts/check-rattle.sh              # preflight + build + test
scripts/check-rattle.sh --preflight  # checks only, runs no Bazel
scripts/check-rattle.sh --build      # bazel build //:wgpu_rattle
scripts/check-rattle.sh --test       # bazel test //:wgpu_rattle_test
```

The script resolves `RATTLE_DIR` (default `../rattle`), auto-detects the Bazel
module root (either `$RATTLE_DIR` itself or `$RATTLE_DIR/rattle`), verifies
`build/rattle` and the Rattle tree, checks the host/tools, and runs Bazel with
`--override_module=rattle=<absolute module root>` so a non-default checkout
works without editing `MODULE.bazel`.

Reading the result:

* `REFERENCE.md` §"A crate": "A proved build that passes usually prints nothing.
  Its verdict prints any axioms, and notes on unusual options, such as changed
  limits or a small stack. `NAME.verdict` is the verified executable, and
  `bazel-bin/PACKAGE/NAME` is a copy of it. Both are the last successful
  build's, and can stay there after a build that fails. So go by Bazel's exit
  status, and not by whether they exist."
* A green `bazel build //:wgpu_rattle` means the Rust-dialect crate passed
  Rattle's proof generation and checking (plus its dependencies' proofs) and
  compiled; `bazel test //:wgpu_rattle_test` additionally runs the tests one
  process each. A non-zero exit is the only failure signal you should trust.
* The test runner prints each test's result; a failed `assert_eq!` in this
  unconfined `.rs` crate shows its values. `--test_output=errors` is set in
  `.bazelrc` so a pass is quiet.

### 5.4 Fast iteration, and building without proofs

* **Code-only Bazel build** (no proof checked):
  `bazel build --output_groups=code //:wgpu_rattle`. `rules.bzl`'s header:
  "Building an unproved one proves nothing, and nor does building a library
  with `--output_groups=code`." The `scripts/check-rattle.sh --unproved` mode
  runs exactly this and prints a warning.
* **`rattle build --unproved`** (no Bazel, incremental/watch): `GUIDE.md`
  §"Skipping proofs" and README §"Building without proofs" document it. The
  README's own example — run from the Rattle workspace — is:

  ```sh
  bazel build --output_groups=code //library/{core,os,access,heap,global,alloc,std}
  build/rattle build --unproved --crate-name bank --output build/bank \
      --library-crates core,os,access,heap,global,alloc,std \
      $(for c in core os access heap global alloc std; do echo $c=bazel-bin/library/$c/$c.rti; done) \
      bank=tests/first_programs/bank/src/main.rt,core,std
  build/bank
  ```

  The CLI names the crate, its root file and the `.rti` interfaces of the
  `--library-crates` (a library crate's root is `src/lib.rs`). This path is
  not wired into `scripts/check-rattle.sh` and has not been exercised for this
  repository; `rattle --help` lists the options. Use it for fast local
  iteration only. The Bazel `bazel build --output_groups=code //:wgpu_rattle`
  mode above is the supported quick check here.
* **`proved = False` in the rule** skips proofs and the proofs of its
  dependencies, and "a proved crate can't depend on it" (GUIDE); it is not a
  flag to toggle casually. Use `--output_groups=code` for "no proof" rather
  than changing `BUILD.bazel`.
* **Incremental recheck** (no verdict): `bazel run //:wgpu_rattle.dev` rechecks
  only what changed; add `-- --only PREFIX` to narrow it. `GUIDE.md`
  §"Setting up a crate": "You still need a normal build to verify the whole
  program." `REFERENCE.md` adds that `.dev` "gives no verdict". The rules create
  `.dev` targets for proved crates (`_add_dev` in `rules.bzl`); our library gets
  `wgpu_rattle.dev` and `wgpu_rattle.tests.dev`.
* **Editing during a build** is a known hole (THREAT_MODEL §"Known holes"):
  "If you save a file while it is being verified, the result may describe its
  earlier text. Delete the build's outputs and caches, and then build again."
  Do not edit sources while a proof build is running.
* Every `--unproved` / code-only build comes with: "Rattle makes no
  guarantees for these builds, even for safe code." (GUIDE).

### 5.5 Fallback: the Cargo shadow suite (any host)

`cargo test` compiles the same `src/*.rs` plus `src/tests.rs` and the Cargo-only
`tests/*.rs` with rustc and runs them. It needs Rust (edition 2024, rustc ≥ 1.88
per `Cargo.toml`), network access for the crates.io dev-dependency
`wgpu-types = "31.0.1"`, and nothing else. On this macOS/arm64 host it is the
only thing that can run.

What it covers (per `docs/verification-plan.md`):

* exhaustive/deterministic comparison of `TextureFormat` metadata and
  `get_buffer_texture_copy_info` against `wgpu-types` 31.0.1;
* upstream-derived golden vectors for `Extent3d`, copy alignment, bounds and
  contiguity;
* descriptor/buffer/binding validation rules and their precedence;
* invariants and the 14 oracle-free tests in `src/tests.rs`.

What it is not: a proof. A `cargo test` pass says nothing about Rattle
accepting the source (rustc accepts things Rattle rejects), nothing about
memory safety beyond rustc's checks, and nothing about inputs the tests do not
cover. **A change is not "Rattle-clean" until `bazel build //:wgpu_rattle`
passes on the Linux host.** Conversely, `cargo test` is what gives any
functional signal on this host, so keep running it.

### 5.6 Non-default Rattle locations

The default layout is the full clone at `../rattle` (§5.2). Otherwise:

* **Let the script find it:** `RATTLE_DIR=/abs/path/to/rattle
  scripts/check-rattle.sh` (the path may be the full repo root or a directory
  that itself contains `rattle/MODULE.bazel`). The script passes
  `--override_module=rattle=<absolute module root>` to Bazel. Handy if the
  checkout is read-only or shared.
* **Bazel by hand:** add `--override_module=rattle=/abs/path/to/rattle/rattle`
  to each `bazel build`/`bazel test` command, or put
  `build --override_module=rattle=/abs/path/to/rattle/rattle` in
  `user.bazelrc` (`.bazelrc` has `try-import %workspace%/user.bazelrc`).
* **Or edit `local_path_override` in `MODULE.bazel`.** The path must be the
  directory containing Rattle's `MODULE.bazel`, `bazel/`, `library/` and
  `build/rattle`.
* A checkout that is *only* the `rattle/` directory (no sibling `antt/` and
  `x86-model/`) cannot be bootstrapped; it can still be used if `build/rattle`
  already exists. Prefer the full clone.

`--override_module` covers a checkout in another place. If Bazel still
complains about the default `local_path_override` path not existing (because
your layout is not `../rattle/rattle`), edit that path or make `../rattle/rattle`
a symlink to the real module root.

### 5.7 Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `check-rattle: error: Rattle supports x86-64 Linux only; this host is Darwin/arm64.` | Expected on this host. Use `cargo test`; run Rattle on x86-64 Linux |
| `Rattle is not bootstrapped: '…/build/rattle' is missing or not executable` | Run `./bootstrap.sh` in the Rattle module root (`../rattle/rattle`). It needs the full clone, rustup, gcc, 32 GiB and 4–6 h. See §5.2 |
| `Bazelisk is not installed as 'bazel'` | Install Bazelisk as `bazel` (https://bazel.build/install/bazelisk) or set `BAZEL=/path/to/bazelisk` |
| `… does not look like a Rattle checkout` | `RATTLE_DIR` must be the full repo root or Rattle's module root. Clone the full repo; do not point at this repository |
| `module rattle … not found` / registry error | Rattle is not on a registry. `MODULE.bazel` must keep the `local_path_override` (or pass `--override_module=…`); see §5.6 |
| `local_path_override … does not exist` | Your checkout is not at `../rattle/rattle`. Use `scripts/check-rattle.sh`, edit the path in `MODULE.bazel`, or symlink it (§5.6) |
| Bazel cannot fetch `rules_rust` / AnTT crates | First build needs network; Rattle's module pulls its dependencies from the Bazel registry/URLs |
| Rattle prints goal listings / proof failures for `.rs` code | Some safe code does not get an automatic proof (GUIDE §"Proofs": "For now, this is also true of some safe code"; BY_HAND). Simplify the code first; the long-term route is to move that function/type to a `.rt` file with `#![dialect(Rust)]`, add `requires`/`ensures` and write specs/proofs. This slice was written to stay in the automatic fragment; do not assume every new pattern is |
| `compiler bug: the proof generated … doesn't check` | Upstream known limitation (REFERENCE §"What is missing"); reduce the function / avoid the pattern and report it. It is not a passing verdict |
| An "expected constant" / const-eval error | Add `const_eval = True` to the `rattle_library` (and matching test rule) if a `const` calls another crate's `const fn`, uses `size_of`, or needs another crate's layout; or simplify the constant |
| Build/test timeout | First builds prove Rattle's logic and std too. `.bazelrc` sets `test --test_timeout=600,1800,10800,10800`; allow the first build to finish |
| Weird stale result after editing during a build | Delete outputs/caches and rebuild (THREAT_MODEL §"Known holes") |
| A `#[test]` in `src/tests.rs` fails to compile | `src/tests.rs` is compiled by **both** Rust and Rattle. It must be plain Rust (crate API + std macros) with no crates.io/runtime-only helpers. Differential helpers belong in `tests/*.rs` |

---

## 6. Targets and attributes, in detail

The annotated `BUILD.bazel` is the source of truth; this is why it looks the
way it does.

```python
load("@rattle//bazel:rules.bzl", "rattle_library", "rattle_test")

rattle_library(
    name = "wgpu_rattle",
    deps = ["@rattle//library/std"],
)

rattle_test(
    name = "wgpu_rattle_test",
    size = "small",
    crate = ":wgpu_rattle",
)
```

* **`load("@rattle//bazel:rules.bzl", …)`** — we are a separate Bazel module,
  so `@rattle` is the apparent repo name of the `bazel_dep(name = "rattle")`
  module. Upstream's `tests/outside/BUILD.bazel` does the same (`rattle_binary`
  there, with `deps = ["@rattle//library/std"]`).
* **`rattle_library(name = "wgpu_rattle")`** — `src/lib.rs` is found by
  `_root("src/lib", kwargs)`; `srcs` default-globs `src/**`. The macro also
  creates the generated `wgpu_rattle.tests` library and a `wgpu_rattle.dev`
  recheck target, and attaches `.tests` to the crate via `with_tests`.
  `visibility` defaults to public (`_defaults`).
* **`deps = ["@rattle//library/std"]`** — the validation core uses `Vec`,
  `Option`, `Result`, `match`, numeric primitives and asserts. `uses_core`
  defaults to `True`, so `rattle_library` prepends `@rattle//library/core`; a
  `.rs` root that depends on `std` makes `core` and `alloc` name `std` too
  (DIALECT §".rs files").
* **`rattle_test(name = "wgpu_rattle_test", crate = ":wgpu_rattle", size =
  "small")`** — follows upstream's naming (`tests/runner/stack/BUILD.bazel`:
  crate `stack` → `stack_test`, `size = "small"`, `crate = ":stack"`). The
  macro builds the `.tests` variant of the crate and two harness binaries
  (`rattle_binary` with `//bazel/harness:plain.rt` and `with_io.rt`), then runs
  them with `bazel/run_tests.sh`. Do not point it at a different crate.
* **Attributes intentionally not set**: `axioms` (no AnTT specs/proofs use
  axioms), `logic` (default `//bazel:checked_logic`), `processor` (no `asm
  fn`s), `const_eval` (no library `const fn` calls), `crate_edition` (`.rs`
  default is 2024, matching `Cargo.toml`), `crate_features`/`crate_env` (no
  `cfg` features or `env!`), `test_deps` (no test-only Rattle crates),
  `unproved`/`unproved_tests` (nothing is unproved), `proved = False` (never),
  `o3`/`whole_program` (not needed for validation; add to a future binary if
  release code is wanted).
* **If you add `axioms` or `processor` to `wgpu_rattle`**, give
  `wgpu_rattle_test` the same values: `rules.bzl`'s `rattle_test` docstring
  says "It needs the crate's `processor` and `axioms` too", and the harness is
  a `rattle_binary` that has to agree with the library. `test_deps` are the
  crates that only tests name; `unproved_tests` names test modules to leave
  unproved (`tests/runner/README.md`).
* **`MODULE.bazel`** — `module(name = "wgpu_rattle")`,
  `bazel_dep(name = "rattle")` and `local_path_override(module_name = "rattle",
  path = "../rattle/rattle")`. Rattle is not on a registry; this mirrors
  `rattle/tests/outside/MODULE.bazel` (whose override path is `../..`, the
  Rattle module root). No version is needed on the `bazel_dep` because the
  override supplies the module.
* **`.bazelrc`** — mirrors the parts of Rattle's `.bazelrc` that matter here:
  strict action env, no sandbox network by default, `--keep_going`,
  `test --test_output=errors`, Rattle's test timeouts, and
  `try-import %workspace%/user.bazelrc` for machine-specific options. It does
  **not** copy Rattle's rust-toolchain flags: those build the compiler and
  AnTT's Rust crates, not this port (the compiler is the prebuilt
  `build/rattle`).
* **`.bazelversion`** — `9.3.1`, copied from Rattle's. `REFERENCE.md` §"A
  crate": "A crate may be in a Bazel module of your own, as this one is. Copy
  `.bazelversion` there, and write our labels as `@rattle//library/std`…".
  Upstream's `tests/outside` also has one. Bazelisk reads ours; the script
  additionally exports Rattle's version via `USE_BAZEL_VERSION`.
* **`MODULE.bazel.lock`** is generated by Bazel in the workspace root. It is
  not currently in `.gitignore`; commit it if you want reproducible resolution
  (upstream's `tests/outside/.gitignore` ignores it; either choice is fine for
  one machine).

---

## 7. Tests: what runs where, and what Rattle's test rules mean

### 7.1 The two suites

| Suite | Files | Runner | Oracle | Part of Rattle build? |
|---|---|---|---|---|
| Rattle in-crate tests | `src/tests.rs` + any `#[cfg(test)]` items under `src/` | `bazel test //:wgpu_rattle_test` (and `cargo test` unit tests) | Self-contained, crate API only | **Yes** — proved and run |
| Cargo differential / golden suite | `tests/*_oracle.rs`, `tests/validation_tests.rs`, `tests/common/mod.rs` | `cargo test` only | crates.io `wgpu-types` 31.0.1 + pinned upstream vectors | **No** — Rattle cannot compile crates.io deps |

`src/lib.rs` ends with `#[cfg(test)] mod tests;`, which pulls in
`src/tests.rs`. `src/tests.rs` is deliberately Rattle-compatible: only the
crate's own API, `assert!`/`assert_eq!`, `Vec`, and plain Rust. It currently
has 10 `#[test]` functions (extent geometry, format count/metadata, limits,
copy layout, texture/buffer/binding validation cases). `cargo test` also runs
it as unit tests because it is inside the library crate.

`tests/*.rs` are Cargo integration tests: they `use wgpu_types::{…}` and
compare every format and many validation vectors with the released oracle.
Rattle has "no package manager", "no procedural macro", "no build script"
(REFERENCE §"What is missing"), so nothing there is visible to the Bazel
build: `srcs` is `native.glob(["src/**"])`, and `tests/` is not globbed. Do not
try to make the Bazel test target depend on them.

### 7.2 Rattle test semantics (`tests/runner/README.md`)

* Each `#[test] fn name() { .. }` **passes if it returns**, and runs in a
  process of its own; an abort or timeout fails only that test. "Tests are
  proved": every proved build proves the tests and their helpers too.
* A test may return a `Result`; it "fails if that is an `Err` or a `u8` other
  than 0". `#[should_panic]` passes only if it panics; with
  `(expected = "text")` the message must contain that text. `#[ignore]`
  compiles and proves but does not run.
* Tests can have no `ghost`/`spec` clause and no `requires` except `requires
  io`; in `.rs` there are no clauses at all.
* In our unconfined `.rs` crate, `assert!`/`assert_eq!` print their messages
  (DIALECT: "In an unconfined crate `assert!` prints, so a test with `io`
  clauses can't use it"). Our tests have no `io` clauses and use asserts
  freely.
* A test in the crate's root cannot be called `main`.
* "Impls with the same header are numbered in order, so a test's must come
  after the crate's own"; "a test's item that changes another item's MIR"
  is refused unless the crate root is a `.rs` file — ours is, so that limit
  does not apply.
* Tests run on the default allocator, even if the crate had a
  `#[global_allocator]` (not used). The harness uses `std`, so tests inside
  `std` or below cannot run (not our case).
* If `rattle_test` refuses to prove a test, do not silence it with
  `proved = False`; simplify the test or move it to `unproved_tests` only if
  you accept losing its proof, and then `rattle_test` has to say
  `proved = False` too (runner README §"Tests are proved").

### 7.3 Adding tests

* Rattle-run: add `#[test] fn …` to `src/tests.rs` (or a `#[cfg(test)]` item in
  a `src/` module). It must use only the crate API + Rattle-supported std and
  must compile under rustc too.
* Cargo oracle/golden: add to `tests/*.rs`; these may use `wgpu-types` and
  every Rust feature. They never affect the Rattle verdict.
* A test that passes in Cargo can still fail to be accepted by Rattle (or
  need a proof); a Rattle test build failure is the authoritative signal.

---

## 8. Verification boundary: what the Rattle build does and does not prove

### 8.1 What a successful build establishes

Assuming Rattle's trusted base is correct, `THREAT_MODEL.md` §"What a verified
build guarantees": every run of a verified executable

* "Has no undefined behavior, for any input and any thread schedule."
* "Meets `main`'s contract, including never panicking if the contract says
  so."
* "Terminates if `main` is total, no thread is starved, and Linux answers the
  runtime's calls."

For this library crate there is no `main` and no `requires`/`ensures`
contracts. The Rust dialect's `unconfined` default and lack of `#[total]` mean
none of the three bullets turns into "returns `Ok`/`Err` as WebGPU requires",
"never panics", or "terminates". What the build establishes is the part that
comes from the dialect's semantics: **the compiled code is memory-safe and free
of undefined behaviour**, with overflow/shift/index/bad-cast cases becoming
aborts (not wraps or UB). The test harness's verdict additionally covers the
in-crate tests.

The dialect itself is trusted sugar: DIALECT: "It is proved safe, but it has
no spec, and only tests check what it does." Its checked-operation
desugaring is part of the trusted front end (THREAT_MODEL: "The front end:
Proofs are about MIR…").

### 8.2 What it does not establish

* **Functional correctness.** There are no `requires`/`ensures` and no AnTT
  proofs in this repository. `GUIDE.md` §"Starting without proofs": the
  dialect "only shows that the program is safe, so it may still panic, run
  forever or print the wrong answer." Whether the right error is returned, in
  the right order, for every descriptor is the obligation of
  `docs/verification-plan.md` (E1–E4, F1–F6, C1–C5, V1–V3, B1, R1), and is
  currently covered only by tests and review.
* **Panic-freedom / totality.** Dialect arithmetic panics on overflow, bad
  index, etc.; there is no `#[total]`/`#[never_panics]` in a `.rs` file. The
  port returns `Err` for invalid input and the arithmetic-heavy metadata
  helpers saturate on extreme arguments rather than overflow (see §3.3).
  `docs/verification-plan.md` notes the deliberate totalization of upstream's
  two reachable copy-helper panics; any other reachable panic is a functional
  bug, not a safety bug.
* **Termination.** Loops are finite by construction in the current code, but
  nothing in Rattle proves it without a plain-Rattle `#[total]`/measure.
* **Concurrency.** The slice has no threads/async; the safety verdict includes
  data-race freedom for any schedule if that changes, but deadlock-freedom is
  a separate proof requiring leveled locks and `#[total]` main.
* **Resource bounds.** "A verified program can still abort by running out of a
  resource, such as stack, heap or threads, and the backend's theorem allows a
  stack overflow at any call." (THREAT_MODEL). We make no time/memory/side-
  channel claims.
* **Upstream parity / exhaustiveness.** The differential tests compare to
  crates.io `wgpu-types` 31.0.1 (not the pinned trunk commit for all rules);
  validation rules not public in `wgpu-types` are taken from pinned
  `wgpu-core` code. This is testing, not proof; see `docs/verification-plan.md`.
* **FFI / unsafe / foreign code.** None in this slice. If added: each foreign
  contract is an axiom and "no theorem covers the resulting executable"; code
  called *from* foreign code needs `proved = False` (THREAT_MODEL §"With
  foreign code"; REFERENCE §"What is missing"); unsafe code needs hand proofs
  in AnTT (BY_HAND). Any such change voids or narrows the guarantees above.
* **The trusted base.** THREAT_MODEL §"What is trusted": AnTT (kernel,
  elaborator, cache), the front end, the definitions/logic, the x86 and Linux
  models, the driver, the `rattle` executable (bootstrapped, statically links
  AnTT and musl, "not verified"), and the build (Bazel, rules, caches,
  SHA-256). Rattle is a research preview, "not security audited", and "should
  not be used for deployment or verification of untrusted or malicious code"
  (root README warning). Known holes include stale AnTT caches, editing during
  a build, misleading contracts, unlinked libraries and front-end
  miscompilations (THREAT_MODEL §"Known holes" and §"Known bugs in the front
  end").
* **Builds without proofs** (`--output_groups=code`, `proved = False`,
  `rattle build --unproved`): no guarantee at all, "even for safe code".

### 8.3 Status: what has and has not been run

* **Reviewed against upstream docs and source** (this host): the Rust-dialect
  compatibility of the intended source, the Bazel rule attributes, the
  `MODULE.bazel` / `.bazelrc` / `.bazelversion` shape, and the preflight script.
  The script's Linux path was exercised only with a stub `bazel`/`uname` to
  check its logic and command lines; the real path was not run.
* **Not run here**: `bazel build //:wgpu_rattle`, `bazel test
  //:wgpu_rattle_test`, `./bootstrap.sh`, `rattle build --unproved` on the
  upstream Linux Bazel route. This host is macOS/arm64 and that route requires
  x86-64 Linux.
* **Actually run here (2026-12-19)**: the `punnerud/rattle` `arm64-macos`
  stage-1 compiler natively accepted `src/` (including `--tests` bodies), and
  the official full Rattle distribution (`rattle-3237c1496`, x86-64 Linux)
  ran `rattle-run --proved` under qemu in an arm64 Alpine VM, producing a
  proved ELF. Evidence, exact commands, SHA-256 and the scope of that verdict
  (all `src/*.rs` modules + smoke main; not `src/tests.rs` or Cargo tests; no
  AnTT functional contracts) are in [`local-rattle-arm64.md`](local-rattle-arm64.md).
* **Runnable here**: `cargo test` (shadow suite), subject to the crates.io
  network dependency. It remains the functional signal from tests, not a
  proof of functional correctness. See `docs/verification-plan.md` §"Status
  at a glance".
* Do not describe this port as a "verified implementation of WebGPU": the
  Rattle verdict is memory safety for the Rust-dialect bundle; functional
  correctness still rests on tests and the planned AnTT contracts.

---

## 9. Compatibility checklist / red flags for this codebase

Use this when reviewing new `src/*.rs` changes. "Current" describes the source
at the time of writing (`src/lib.rs`, `extent.rs`, `format.rs`, `flags.rs`,
`limits.rs`, `units.rs`, `copy.rs`, `origin.rs`, `texture.rs`, `buffer.rs`,
`binding.rs`, `sampler.rs`, `view.rs`, `vertex.rs`, `bind_group.rs`,
`copy_command.rs`, `pipeline.rs`, `pass.rs`, `bind_group_resource.rs`, `format_features.rs`, `pipeline_layout.rs`, `query.rs`, `command.rs`, `attachment_overlap.rs`, `pass_query.rs`, `pipeline_limits.rs`, `wgsl_lexer.rs`, `wgsl_parser.rs`, `wgsl_const_eval.rs`, `wgsl_semantics.rs`, `wgsl_interface.rs`, `naga_ir.rs`, `wgsl_lower.rs`, `naga_validate.rs`, `wgsl_emit.rs`, `wgsl_pipeline.rs`, `tests.rs`, `src/tests.rs`).

### Hard avoid (won't build, or needs proofs/trust we do not have)

- [ ] `unsafe`, raw-pointer arithmetic, `unsafe fn` — hand-written AnTT proof;
      none is present (only the `forbid(unsafe_code)` lint, which Rattle erases).
- [ ] `extern`/FFI, `#[link]`, `extern "system"`, foreign callbacks — axioms /
      `proved = False`; none present.
- [ ] `static mut`, `union`, `repr(packed)`, `repr(C)` on enums, `asm!`,
      `core::arch`, `GlobalAlloc`, `read_volatile`, `include_bytes!` — refused
      or absent upstream. None present.
- [ ] Procedural macros, build scripts, crates.io dependencies, `serde`,
      `bytemuck`, `bitflags!` — Rattle has no package manager/proc macros.
      `src/tests.rs` and `src/` import only the crate and std. Bit-flag types
      are hand-written (`src/flags.rs`).
- [ ] Contracts/`#[total]`/`#[never_panics]`/`#![dialect]`/ghost code in `.rs`
      — invalid in the dialect. None.
- [ ] `str`, `[T]`, `dyn Trait` as types; `T: ?Sized`; `Box<dyn Error>`
      plumbing — use `&str`, `&[T]`, concrete error enums as now.
- [ ] Hand-written `PartialEq`, `Ord`, `Hash` impls — need AnTT laws in
      `specs/Impls.antt` + `proofs/Impls.antt`. All are derived. `Default` and
      `From` impls are fine.
- [ ] `HashMap`/`HashSet`/sorting assumptions — loose/fixed-seed semantics and
      no lawful bounds. None present.

### Review carefully (memory-safe but functionally risky, or dialect edge cases)

- [x] **Arithmetic overflow in helpers (addressed)**: `src/copy.rs` uses
      explicit checked arithmetic for overflow cases it must report.
      `theoretical_memory_footprint` (`src/format.rs`) and `physical_size`
      (`src/extent.rs`) use `saturating_mul`; `align_to` (`src/units.rs`) and
      `padded_buffer_size` (`src/buffer.rs`) use `saturating_add`.
      `src/units.rs::shr_u32` makes shifts total. Re-check any new `+`, `-`,
      `*`, shift or narrowing cast; widening a helper should keep this
      property. In-domain results are identical to upstream.
- [ ] **`const` arithmetic**: one-expression constants get their arithmetic
      goals answered (`src/flags.rs`'s `1 << n`, `Self::KNOWN.0 | …`, and
      `Limits::defaults`'s `64 << 10u64`, etc. are all fine), but a `const`
      shifting `usize`/`isize` does not, and a `const` calling a library
      `const fn` needs `const_eval = True`. Keep constants simple; there are
      no `const fn`s or statics in `src/`.
- [ ] **`usize` is not assumed to be 64-bit**: without
      `#![targets("x86_64-linux")]`, goals must hold for a 32-bit `usize` too
      (REFERENCE §"A crate"). `usize` occurs only as the local loop index in
      `src/texture.rs` (`i < 3`, `i < view_formats.len()`), never for buffer
      sizes/offsets (those are `u32`/`u64`). If you need a 64-bit assumption,
      prefer `u64` arithmetic; `#![targets("x86_64-linux")]` is the documented
      crate-level option but, as a crate mark, verify the dialect accepts it
      in a `.rs` root before relying on it (otherwise a `.rt` root would be
      needed).
- [ ] **`u32 as u64` / `as` casts**: widening casts leave no goal and are
      lossless; bitset arithmetic uses `u32`. Keep casts explicit and
      non-narrowing; a truncating cast would silently change validation
      arithmetic (dialect: integer-to-integer casts truncate).
- [ ] **Methods that may differ under lookup**: if you add a trait impl or a
      name like `len`, `is_empty`, `clone`, `to_owned`, `as_ref`, `cmp`,
      `to_string`, `is`, `downcast_*`, call through the trait path if the
      exact method matters (DIALECT §"Gotchas in lookup"). Current code uses
      inherent methods and derived traits only.
- [ ] **`cfg`**: target conditions are fixed by the build; only `test`,
      `debug_assertions` and `crate_features` vary. If a `cfg(feature = "…")`
      is added, add `crate_features = ["…"]` to the rule; `env!` needs
      `crate_env`. `debug_assert!` that is off is still checked. None used.
- [ ] **Large enum/struct/match growth**: `TextureFormat` already has 118
      variants and `Limits` 61 fields; the crate is ~3.4k lines + ~0.8k test
      lines. Rattle warns about very large crates and type depth (128
      levels; 16 fields per level). The current size is modest; keep large
      generated tables out of one function if the compiler starts to struggle
      (`threads`/`proof_megabytes`/`large` attributes exist for the library).
- [ ] **`Vec`/`String` APIs**: Rattle's std "has most of the usual types, but
      lacks their rarer methods". Current code uses only `Vec::new`, `push`,
      `len`, indexing, `iter`-free loops, `Option`/`Result`, arrays. If a new
      rarer method is used, it may not exist; a Cargo pass does not prove
      Rattle accepts it.
- [ ] **`#[cfg(test)]` file(s)**: `mod tests;` must resolve (`src/tests.rs`),
      and the file must be Rattle-compatible (it is compiled by Rattle's
      `.tests` build) as well as by rustc (it is a Cargo unit test module).
      Currently 14 oracle-free tests; `tests/*.rs` stay Cargo-only.
- [ ] **`#[derive]` list / `#[must_use]` / `#[allow]`**: built-in derives only;
      `must_use` is accepted-but-unread; `allow`/`deny`/`forbid` are erased.
      All fine today; do not add a custom derive.
- [ ] **`&'static str` labels** (`src/binding.rs`): static references are fine;
      `static mut` is not. No `static` items or `thread_local!` exist, so no
      `const_eval`.

### Current clean signals (reviewed)

- No `unsafe`, no `extern`, no threads/async/atomics, no `Box`/`dyn`, no
  `HashMap`, no `format!`/`Display`/`to_string`, no `macro_rules!`, no
  user-defined `const fn`, no manual `PartialEq`/`Ord`/`Hash`, no iterator
  adapters/`collect`, no `unwrap`/`expect`/`panic!` in `src/` (only in
  comments explaining the upstream panic that was totalized). `#[derive]`
  covers `Clone`, `Copy`, `Debug`, `Default`, `PartialEq`, `Eq`, `Hash`.
- `src/lib.rs` has the required `#[cfg(test)] mod tests;`; `src/tests.rs`
  exists and imports only `crate::…`.

Re-run this checklist after any change; `cargo test` and (on Linux)
`scripts/check-rattle.sh` are the two gates. Only the second one is a Rattle
verdict.

---

## 10. Cheat sheet

```sh
# Any host (functional signal only; NOT a Rattle proof):
cargo test

# x86-64 Linux, once per checkout (4-6 h, 32 GiB, rustup, gcc):
git clone https://github.com/anthropics/rattle.git ../rattle
cd ../rattle/rattle && (cd ../antt && rustup target add x86_64-unknown-linux-musl) && ./bootstrap.sh && cd -

# x86-64 Linux, from this repo:
scripts/check-rattle.sh --preflight
scripts/check-rattle.sh --build        # bazel build //:wgpu_rattle
scripts/check-rattle.sh --test         # bazel test //:wgpu_rattle_test
scripts/check-rattle.sh                # both

# Equivalent plain Bazel (default checkout at ../rattle):
bazel build //:wgpu_rattle
bazel test //:wgpu_rattle_test

# Other checkout location:
RATTLE_DIR=/abs/path/to/rattle scripts/check-rattle.sh
bazel build --override_module=rattle=/abs/path/to/rattle/rattle //:wgpu_rattle

# No proofs (NO verdict, NO guarantee):
scripts/check-rattle.sh --unproved
bazel build --output_groups=code //:wgpu_rattle

# Faster partial recheck (no verdict):
bazel run //:wgpu_rattle.dev -- --only validate_texture_descriptor
```

---

## Upstream sources

All links are to commit
`3237c1496bb7566637d2bacf51c67d8c984d4e56` of
[anthropics/rattle](https://github.com/anthropics/rattle). The Bazel workspace
is the `rattle/` subdirectory of that repository; the file paths below are
relative to the repository root.

| File | Sections used here | Link |
|---|---|---|
| `rattle/README.md` | Limitations; Getting started; Building without proofs; Building from source; Testing | [README](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md) |
| `rattle/docs/GUIDE.md` | Setting up a crate; Starting without proofs; Operators need proofs; Types are linear unless they implement Drop; Panics abort; Monomorphization is optional; Every type has a size; Threads; Pinning and async; What is missing | [GUIDE.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/GUIDE.md) |
| `rattle/docs/REFERENCE.md` | A crate; A rule's attributes; Starting with no proofs; Operators need a proof; A type is linear unless it has Drop; A panic aborts; Generic code is compiled once; Every type has a size; Threads; Other rules; What is missing | [REFERENCE.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/REFERENCE.md) |
| `rattle/tests/dialect/README.md` | The Rust dialect; `.rs` files; Conditions; Older editions; Settings; Comparisons; What has no size; Gotchas in lookup; Macros; What still needs a proof; Limits | [dialect README](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/tests/dialect/README.md) |
| `rattle/tests/runner/README.md` | Running tests; Tests are proved; Tests that do IO; Tests don't ship; Limits | [runner README](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/tests/runner/README.md) |
| `rattle/docs/THREAT_MODEL.md` | What a verified build guarantees; What is trusted; The machine; With foreign code; Known holes; Known bugs in the front end; Testing | [THREAT_MODEL.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md) |
| `rattle/docs/BY_HAND.md` | intro (raw pointers and some safe code need handwritten proofs) | [BY_HAND.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/BY_HAND.md) |
| `rattle/docs/MACROS.md` | Contracts in macros (not applicable to `.rs`) | [MACROS.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/MACROS.md) |
| `rattle/bazel/rules.bzl` | module docstring; `_ATTRIBUTES`; `_defaults`; `_with_tests`; `rattle_library`; `rattle_test` | [rules.bzl](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/bazel/rules.bzl) |
| `rattle/bazel/proofs.bzl` | `PROOF_ATTRIBUTES` (`proved`, `axioms`, `processor`, `logic`, …) | [proofs.bzl](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/bazel/proofs.bzl) |
| `rattle/tests/outside/` | `MODULE.bazel`, `.bazelrc`, `.bazelversion`, `BUILD.bazel`, `src/` — the separate-module example | [outside](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/tests/outside) |
| `rattle/tests/runner/stack/BUILD.bazel` | crate `stack` + `rattle_test(name = "stack_test", size = "small", crate = ":stack")` | [stack/BUILD.bazel](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/tests/runner/stack/BUILD.bazel) |
| `rattle/examples/chunks/BUILD.bazel` | `rattle_library(name = "chunks", deps = ["//library/std"])` | [chunks/BUILD.bazel](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/chunks/BUILD.bazel) |
| `rattle/MODULE.bazel`, `rattle/.bazelrc`, `rattle/.bazelversion` | toolchain/deps; `--incompatible_strict_action_env`, test timeouts; Bazel 9.3.1 | [MODULE.bazel](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/MODULE.bazel), [.bazelrc](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/.bazelrc), [.bazelversion](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/.bazelversion) |
| `rattle/bootstrap.sh`, `rattle/bootstrap/steps.sh` | bootstrap stages; `../antt` and `../x86-model` paths | [bootstrap.sh](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/bootstrap.sh) |
| `rattle/compiler/resolve/src/attributes.rt` | `must_use` accepted as a no-op ("Nothing reads `must_use` yet") | [attributes.rt](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/compiler/resolve/src/attributes.rt) |
| `rattle/library/core/src/num/bits.rt`, `num/counting.rt` | `leading_zeros` for primitive integers | [bits.rt](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/library/core/src/num/bits.rt), [counting.rt](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/library/core/src/num/counting.rt) |
| `rattle/compiler/elaborate/src/derived.rt` | `default_method` — derived `Default` fills every field of a struct | [derived.rt](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/compiler/elaborate/src/derived.rt) |
| `rattle/tools/frames/cli/src/bytes.rt` | upstream uses `#[derive(Default)]` | [bytes.rt](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/tools/frames/cli/src/bytes.rt) |

Internal references: [BUILD.bazel](../BUILD.bazel),
[MODULE.bazel](../MODULE.bazel), [.bazelrc](../.bazelrc),
[.bazelversion](../.bazelversion),
[scripts/check-rattle.sh](../scripts/check-rattle.sh),
[docs/verification-plan.md](verification-plan.md),
[docs/porting-roadmap.md](porting-roadmap.md).
