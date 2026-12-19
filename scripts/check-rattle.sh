#!/usr/bin/env bash
# Copyright the wgpu_rattle authors.
#
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Preflight and build/test driver for the Rattle port of wgpu's validation
# core. Rattle supports x86-64 Linux only, so this script refuses to run
# anywhere else instead of failing later with a confusing compiler or Bazel
# error. On macOS/arm64 (or any other non-x86-64-Linux host) use the Cargo
# shadow suite instead: `cargo test` (tests only; it is NOT a Rattle proof).
#
# Usage:
#   scripts/check-rattle.sh                  # preflight, then prove+build and test
#   scripts/check-rattle.sh --preflight      # checks only; runs no Bazel command
#   scripts/check-rattle.sh --build          # prove+build //:wgpu_rattle only
#   scripts/check-rattle.sh --test           # prove+run //:wgpu_rattle_test only
#   scripts/check-rattle.sh --unproved       # code-only build, NO proof / no verdict
#   scripts/check-rattle.sh --help
#
# Environment:
#   RATTLE_DIR   Rattle checkout: either the full anthropics/rattle repository
#                root (contains rattle/, antt/, x86-model/) or the Rattle Bazel
#                module root (contains MODULE.bazel, bazel/rules.bzl,
#                library/, build/rattle). Default: ../rattle.
#                Relative paths are resolved from the repository root.
#   RATTLE_WS    Optional explicit Rattle Bazel module root (overrides the
#                detection above).
#   BAZEL        Bazelisk command / path. Default: bazel.
#   USE_BAZEL_VERSION  Bazel version for Bazelisk. Default: the version in
#                Rattle's .bazelversion (9.3.1 for the pinned checkout).
#
# Requirements (Rattle's README "Getting started" and "Building from source"):
#   x86-64 Linux with AVX2, gcc, Bazelisk installed as `bazel`, and a Rattle
#   checkout that has already been bootstrapped (`build/rattle` exists).
#   Building/using a bootstrapped checkout needs about 16 GiB of RAM and 10 GB
#   of disk; bootstrapping the compiler itself needs rustup, Bash >= 4.4, GNU
#   coreutils >= 8.31, the ../antt and ../x86-model trees of the full clone,
#   32 GiB of RAM, and four to six hours on 12 cores. This script does not
#   bootstrap Rattle; see docs/rattle-port-guide.md.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

say()  { printf 'check-rattle: %s\n' "$*"; }
warn() { printf 'check-rattle: warning: %s\n' "$*" >&2; }
fail() { printf 'check-rattle: error: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'EOF'
Usage: scripts/check-rattle.sh [OPTIONS]

Preflight, then prove and test the wgpu_rattle crate with Rattle.
Rattle supports x86-64 Linux only.

Options:
  --preflight, --check  Run the environment/checkout checks, then stop.
  --build               Prove and build //:wgpu_rattle (no test target).
  --test                Prove and run //:wgpu_rattle_test.
  --unproved            Build code only: bazel build --output_groups=code
                        //:wgpu_rattle. NO proof is checked; Rattle makes no
                        guarantee about the result.
  -h, --help            Show this help.

With no option, the script does a preflight and then runs both the proved
build (//:wgpu_rattle) and the test target (//:wgpu_rattle_test).

Environment:
  RATTLE_DIR   Rattle checkout (full repo root, or its rattle/ module root).
               Default: ../rattle. Relative paths are resolved from the
               repository root.
  RATTLE_WS    Explicit Rattle Bazel module root (the directory with
               MODULE.bazel, bazel/rules.bzl, library/, build/rattle).
  BAZEL        Bazelisk command or path. Default: bazel.
  USE_BAZEL_VERSION  Bazel version for Bazelisk. Default: Rattle's
               .bazelversion (9.3.1 in the pinned checkout).

Examples:
  scripts/check-rattle.sh --preflight
  RATTLE_DIR=/opt/rattle scripts/check-rattle.sh
  scripts/check-rattle.sh --build
  scripts/check-rattle.sh --unproved
EOF
}

# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

PREFLIGHT_ONLY=0
DO_BUILD=0
DO_TEST=0
DO_UNPROVED=0

for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --preflight|--check) PREFLIGHT_ONLY=1 ;;
        --build) DO_BUILD=1 ;;
        --test) DO_TEST=1 ;;
        --unproved) DO_UNPROVED=1 ;;
        *) fail "unknown option '$arg' (try --help)" ;;
    esac
done

if [ "$PREFLIGHT_ONLY" -eq 1 ] && { [ "$DO_BUILD" -eq 1 ] || [ "$DO_TEST" -eq 1 ] || [ "$DO_UNPROVED" -eq 1 ]; }; then
    fail "--preflight cannot be combined with --build, --test or --unproved"
fi
if [ "$DO_UNPROVED" -eq 1 ] && { [ "$DO_BUILD" -eq 1 ] || [ "$DO_TEST" -eq 1 ]; }; then
    fail "--unproved is a code-only build; do not combine it with --build or --test"
fi
if [ "$PREFLIGHT_ONLY" -eq 0 ] && [ "$DO_BUILD" -eq 0 ] && [ "$DO_TEST" -eq 0 ] && [ "$DO_UNPROVED" -eq 0 ]; then
    # Default: prove the library and run the in-crate tests.
    DO_BUILD=1
    DO_TEST=1
fi

# ---------------------------------------------------------------------------
# 1. Host: Rattle supports x86-64 Linux only (rattle/README.md "Limitations")
# ---------------------------------------------------------------------------

HOST_OS="$(uname -s 2>/dev/null || echo unknown)"
HOST_ARCH="$(uname -m 2>/dev/null || echo unknown)"
if [ "$HOST_OS" != "Linux" ] || [ "$HOST_ARCH" != "x86_64" ]; then
    cat >&2 <<EOF
check-rattle: error: Rattle supports x86-64 Linux only; this host is $HOST_OS/$HOST_ARCH.
check-rattle: nothing was built or proved.

  Rattle upstream (rattle/README.md "Limitations") supports only x86-64 Linux.
  On any other host, run the Cargo shadow suite instead:

      cargo test

  Cargo only runs the differential/unit tests; it is not a Rattle proof and
  gives no memory-safety verdict. See docs/rattle-port-guide.md.
EOF
    exit 1
fi

# Rattle's README asks for an x86-64 CPU with AVX2.
if [ -r /proc/cpuinfo ]; then
    if ! grep -qw avx2 /proc/cpuinfo; then
        fail "this CPU does not report AVX2; Rattle's README requires x86-64 with AVX2"
    fi
else
    warn "cannot read /proc/cpuinfo; could not check for AVX2"
fi

# Best-effort resource warnings (not errors: the crate itself is tiny).
if [ -r /proc/meminfo ]; then
    mem_kb="$(awk '/^MemTotal:/ { print $2; exit }' /proc/meminfo)"
    if [ -n "${mem_kb:-}" ]; then
        mem_gib=$((mem_kb / 1024 / 1024))
        if [ "$mem_gib" -lt 16 ]; then
            warn "only ${mem_gib} GiB RAM: Rattle's README asks for 16 GiB to build programs (32 GiB to bootstrap the compiler)"
        fi
    fi
fi
disk_kb="$(df -Pk "$ROOT" 2>/dev/null | awk 'NR == 2 { print $4; exit }' || true)"
if [ -n "${disk_kb:-}" ]; then
    if [ "$disk_kb" -lt $((10 * 1024 * 1024)) ]; then
        warn "less than 10 GB free under $ROOT: Rattle's README asks for about 10 GB of disk"
    fi
fi

# ---------------------------------------------------------------------------
# 2. Tools
# ---------------------------------------------------------------------------

BAZEL="${BAZEL:-bazel}"
if ! command -v "$BAZEL" >/dev/null 2>&1; then
    fail "Bazelisk is not installed as '$BAZEL'. Rattle's README requires Bazelisk installed as 'bazel' (https://bazel.build/install/bazelisk); install it, or set BAZEL=/path/to/bazelisk"
fi
BAZEL_BIN="$(command -v "$BAZEL")"

# gcc is on Rattle's prerequisite list (README "Getting started").
if ! command -v gcc >/dev/null 2>&1 && ! command -v cc >/dev/null 2>&1; then
    fail "no C compiler found (gcc or cc). Rattle's README lists gcc as a prerequisite for the toolchain and its link steps"
fi

# ---------------------------------------------------------------------------
# 3. Rattle checkout and its Bazel module root
# ---------------------------------------------------------------------------

if [ -n "${RATTLE_WS:-}" ]; then
    # An explicit Bazel module root wins; RATTLE_DIR is not needed then.
    case "$RATTLE_WS" in
        /*) ;;
        *) RATTLE_WS="$ROOT/$RATTLE_WS" ;;
    esac
    if [ ! -d "$RATTLE_WS" ]; then
        fail "RATTLE_WS='$RATTLE_WS' does not exist"
    fi
    [ -f "$RATTLE_WS/MODULE.bazel" ] || fail "RATTLE_WS='$RATTLE_WS' does not contain Rattle's MODULE.bazel"
    RATTLE_WS="$(cd "$RATTLE_WS" && pwd -P)"
    if [ -z "${RATTLE_DIR:-}" ]; then
        RATTLE_DIR="$RATTLE_WS"
    else
        case "$RATTLE_DIR" in
            /*) ;;
            *) RATTLE_DIR="$ROOT/$RATTLE_DIR" ;;
        esac
        [ -d "$RATTLE_DIR" ] && RATTLE_DIR="$(cd "$RATTLE_DIR" && pwd -P)" || RATTLE_DIR="$RATTLE_WS"
    fi
else
    RATTLE_DIR="${RATTLE_DIR:-../rattle}"
    case "$RATTLE_DIR" in
        /*) ;;
        *) RATTLE_DIR="$ROOT/$RATTLE_DIR" ;;
    esac
    if [ ! -d "$RATTLE_DIR" ]; then
        fail "Rattle checkout not found at '$RATTLE_DIR'. Clone the full repository into ../rattle (git clone https://github.com/anthropics/rattle.git ../rattle) or set RATTLE_DIR=/path/to/rattle; see docs/rattle-port-guide.md"
    fi
    RATTLE_DIR="$(cd "$RATTLE_DIR" && pwd -P)"

    if [ -f "$RATTLE_DIR/MODULE.bazel" ] && [ -d "$RATTLE_DIR/bazel" ]; then
        # RATTLE_DIR is already the Bazel module root (the rattle/ tree itself).
        RATTLE_WS="$RATTLE_DIR"
    elif [ -f "$RATTLE_DIR/rattle/MODULE.bazel" ] && [ -d "$RATTLE_DIR/rattle/bazel" ]; then
        # Full anthropics/rattle clone at RATTLE_DIR: the Bazel workspace is its
        # rattle/ subdirectory (bootstrap uses the sibling antt/ and x86-model/).
        RATTLE_WS="$RATTLE_DIR/rattle"
    else
        fail "'$RATTLE_DIR' does not look like a Rattle checkout: no MODULE.bazel + bazel/ there or in its rattle/ subdirectory. Clone https://github.com/anthropics/rattle (full repo, so ../antt and ../x86-model exist for bootstrap), or point RATTLE_DIR / RATTLE_WS at the right directory"
    fi
fi

# The repository root that holds antt/ and x86-model/ (used by bootstrap, and
# by rattle/antt's symlinks). Prefer the parent of the module root when it
# looks like the repo root; otherwise fall back to RATTLE_DIR for the message.
if [ -d "$RATTLE_WS/../antt" ] || [ -d "$RATTLE_WS/../x86-model" ]; then
    RATTLE_REPO="$(cd "$RATTLE_WS/.." && pwd -P)"
else
    RATTLE_REPO="$RATTLE_DIR"
fi

for required in MODULE.bazel bazel/rules.bzl bazel/proofs.bzl; do
    [ -e "$RATTLE_WS/$required" ] || fail "Rattle module root '$RATTLE_WS' is incomplete: missing $required. Is this a full anthropics/rattle checkout at the pinned commit?"
done
[ -d "$RATTLE_WS/library/std" ] || fail "Rattle module root '$RATTLE_WS' is incomplete: missing library/std"
[ -d "$RATTLE_WS/library/core" ] || fail "Rattle module root '$RATTLE_WS' is incomplete: missing library/core"

if [ ! -x "$RATTLE_WS/build/rattle" ]; then
    fail "Rattle is not bootstrapped: '$RATTLE_WS/build/rattle' is missing or not executable. In '$RATTLE_WS' run: (cd ../antt && rustup target add x86_64-unknown-linux-musl) && ./bootstrap.sh   # 4-6 h on 12 cores, 32 GiB RAM, rustup, gcc, and the full clone's ../antt and ../x86-model; see docs/rattle-port-guide.md"
fi

if [ ! -d "$RATTLE_REPO/antt" ] || [ ! -d "$RATTLE_REPO/x86-model" ]; then
    warn "no antt/ and x86-model/ beside '$RATTLE_WS'. A full clone is needed to bootstrap Rattle (it is not needed to build this crate from an existing build/rattle), and Rattle's bazel rules may read rattle/antt/ symlinks into ../antt"
fi

# Bazelisk picks the Bazel version from .bazelversion. Bazel reads the root
# module's .bazelversion (this repository's), not Rattle's, so export Rattle's
# pinned version to Bazelisk unless the caller chose one.
if [ -z "${USE_BAZEL_VERSION:-}" ]; then
    if [ -r "$RATTLE_WS/.bazelversion" ]; then
        USE_BAZEL_VERSION="$(tr -d '[:space:]' < "$RATTLE_WS/.bazelversion")"
        export USE_BAZEL_VERSION
    fi
fi
if [ -n "${USE_BAZEL_VERSION:-}" ] && [ -r "$ROOT/.bazelversion" ]; then
    expected_version="$(tr -d '[:space:]' < "$ROOT/.bazelversion")"
    if [ "$USE_BAZEL_VERSION" != "$expected_version" ]; then
        warn "USE_BAZEL_VERSION=$USE_BAZEL_VERSION differs from this repository's .bazelversion ($expected_version); Rattle's rules are pinned to $expected_version"
    fi
fi

# Workspace sanity: the script must be run from the wgpu_rattle repository.
[ -f "$ROOT/MODULE.bazel" ] || fail "'$ROOT' has no MODULE.bazel; scripts/check-rattle.sh must live in the wgpu_rattle repository's scripts/ directory"
[ -f "$ROOT/BUILD.bazel" ] || fail "'$ROOT' has no BUILD.bazel"
[ -f "$ROOT/src/lib.rs" ] || fail "'$ROOT/src/lib.rs' is missing; the Rattle crate root is src/lib.rs"

# Use an absolute override so the result does not depend on MODULE.bazel's
# relative local_path_override when the checkout is not in the default place.
OVERRIDE="--override_module=rattle=$RATTLE_WS"

say "host: $HOST_OS/$HOST_ARCH (ok)"
say "workspace: $ROOT"
say "Rattle checkout: $RATTLE_DIR"
say "Rattle Bazel module: $RATTLE_WS"
say "Rattle compiler: $RATTLE_WS/build/rattle"
say "Bazel: $BAZEL_BIN (USE_BAZEL_VERSION=${USE_BAZEL_VERSION:-<Bazelisk default>})"
say "override: $OVERRIDE"

# ---------------------------------------------------------------------------
# 4. Preflight only
# ---------------------------------------------------------------------------

if [ "$PREFLIGHT_ONLY" -eq 1 ]; then
    say "preflight OK; not running Bazel (--preflight)"
    say "next (from $ROOT): scripts/check-rattle.sh --build  and  scripts/check-rattle.sh --test"
    exit 0
fi

# ---------------------------------------------------------------------------
# 5. Run Bazel
# ---------------------------------------------------------------------------

cd "$ROOT"

run_bazel() {
    # run_bazel DESCRIPTION ARGS...
    local description="$1"
    shift
    say "$description"
    say "+ $BAZEL $*"
    if ! "$BAZEL" "$@"; then
        printf '\n' >&2
        fail "$description failed (see the Bazel output above). Go by Bazel's exit status, not by whether output files exist; docs/rattle-port-guide.md has troubleshooting notes"
    fi
}

if [ "$DO_UNPROVED" -eq 1 ]; then
    say "WARNING: --unproved checks no proofs. Rattle makes no guarantees for this build, even about safe code; it may corrupt memory."
    run_bazel "code-only build (NO verdict): //:wgpu_rattle" \
        build "$OVERRIDE" --output_groups=code //:wgpu_rattle
    say "done: code-only build finished; this is not a verification result"
    exit 0
fi

if [ "$DO_BUILD" -eq 1 ]; then
    run_bazel "prove+build: //:wgpu_rattle" \
        build "$OVERRIDE" //:wgpu_rattle
fi

if [ "$DO_TEST" -eq 1 ]; then
    run_bazel "prove+run in-crate #[test]s: //:wgpu_rattle_test" \
        test "$OVERRIDE" //:wgpu_rattle_test
fi

if [ "$DO_BUILD" -eq 1 ] && [ "$DO_TEST" -eq 1 ]; then
    say "OK: Rattle exited 0 on //:wgpu_rattle and //:wgpu_rattle_test (Rust-dialect memory-safety verdict + in-crate tests passed)"
elif [ "$DO_BUILD" -eq 1 ]; then
    say "OK: Rattle exited 0 on //:wgpu_rattle (Rust-dialect memory-safety verdict; no tests were run)"
else
    say "OK: Rattle exited 0 on //:wgpu_rattle_test"
fi
