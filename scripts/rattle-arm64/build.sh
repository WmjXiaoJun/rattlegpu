#!/usr/bin/env bash
# build.sh -- compile wgpu_rattle (+ its test bodies) and the smoke binary with
# the native arm64 stage1 Rattle compiler, then copy artifacts and logs to
# build/rattle-arm64/.
#
#   scripts/rattle-arm64/build.sh [--force]
#
# What this establishes: the sources parse, type-check and lower through
# Rattle's front end and baseline generator to Rattle x86-64 objects, and the
# smoke binary links into an x86-64 Linux static-pie ELF.  It does NOT produce
# a memory-safety verdict or an AnTT proof, and the ELF cannot run natively on
# arm64 (run-linux.sh runs it via qemu-x86_64 in an Alpine Lima VM).
# See docs/local-rattle-arm64.md.
#
# Caching: library interfaces/objects are cached under $RATTLE_DIR/local/libs
# and invalidated by source content hashes (including the symlinked
# third_party sources), the stage1 SHA-256, dependency fingerprints and
# RATTLE_RECIPE_VERSION.  `--force` rebuilds everything.
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck source=env.sh
. "$SCRIPT_DIR/env.sh"
# shellcheck source=lib.sh
. "$SCRIPT_DIR/lib.sh"

usage() {
  cat <<'EOF'
usage: scripts/rattle-arm64/build.sh [OPTIONS]

Compile wgpu_rattle, its --tests interface/object, and tools/rattle-smoke with
the pinned native arm64 stage1 Rattle compiler.  Reuses valid cached library
and wgpu artifacts; copies final artifacts + logs to build/rattle-arm64/.

  --force       rebuild every step (ignore cache stamps)
  -h, --help    show this help

Run scripts/rattle-arm64/setup.sh first.  The stage1 compiler runs natively on
arm64 macOS but emits x86-64 Linux code only; there is no proof/verdict step.
EOF
}

FORCE=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --force) FORCE=1 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'error: unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

# --- paths and constants ----------------------------------------------------
REPO_ROOT="$RATTLE_WGPU_ROOT"
SRC_DIR="$REPO_ROOT/src"
SMOKE_SRC_DIR="$REPO_ROOT/tools/rattle-smoke/src"
SMOKE_SRC="$SMOKE_SRC_DIR/main.rs"
LIBS_DIR="$RATTLE_LOCAL_DIR/libs"
WGPU_DIR="$RATTLE_LOCAL_DIR/wgpu"
LOGS_DIR="$RATTLE_LOCAL_DIR/logs"
STAMPS_DIR="$RATTLE_LOCAL_DIR/stamps"
OUT_DIR="$RATTLE_BUILD_DIR"
SUMMARY="$OUT_DIR/summary.txt"

# Build order used throughout (also the order of `--library-crates`).
LIB_NAMES=(core os access global alloc heap std)
LIB_CRATES="core,os,access,heap,global,alloc,std"
WGPU_ARTIFACTS=(
  wgpu_rattle.rti wgpu_rattle.rtc wgpu_rattle.object
  wgpu_rattle_tests.rti wgpu_rattle_tests.rtc wgpu_rattle_tests.object
  wgpu_rattle_smoke.rti wgpu_rattle_smoke.rtc wgpu_rattle_smoke.object
  wgpu_rattle_smoke.elf
)

# --- small output helpers ---------------------------------------------------
mkdir -p "$LIBS_DIR" "$WGPU_DIR" "$LOGS_DIR" "$STAMPS_DIR" "$OUT_DIR"
: > "$SUMMARY"

say() {
  printf '%s\n' "$*"
  printf '%s\n' "$*" >> "$SUMMARY"
}

fail() {
  rattle_warn "$*"
  printf 'FAILED: %s\n' "$*" >> "$SUMMARY" 2>/dev/null || true
  exit 1
}

# --- preflight --------------------------------------------------------------
rattle_require_host
START_EPOCH=$(rattle_epoch)
START_ISO=$(rattle_iso_now)

[ -x "$RATTLE_BIN" ] || fail "stage1 compiler missing or not executable: $RATTLE_BIN; run scripts/rattle-arm64/setup.sh first"
STAGE1_SHA=$(rattle_sha256_file "$RATTLE_BIN")
if [ "$STAGE1_SHA" != "$RATTLE_STAGE1_SHA256" ]; then
  fail "stage1 compiler SHA-256 is $STAGE1_SHA, expected pinned $RATTLE_STAGE1_SHA256; run setup.sh --force"
fi
for _lib in "${LIB_NAMES[@]}"; do
  [ -f "$RATTLE_WS/library/$_lib/src/lib.rt" ] \
    || fail "missing $RATTLE_WS/library/$_lib/src/lib.rt; run scripts/rattle-arm64/setup.sh"
done
unset _lib
[ -f "$SRC_DIR/lib.rs" ] || fail "missing $SRC_DIR/lib.rs; run from the wgpu-rattle repository"
[ -f "$SMOKE_SRC" ] || fail "missing $SMOKE_SRC"

CHECKOUT_COMMIT=$(git -C "$RATTLE_DIR" rev-parse HEAD 2>/dev/null || echo unknown)

say "== rattle-arm64 build =="
say "  date:      $START_ISO"
say "  host:      $(uname -s) $(uname -m), macOS $(rattle_macos_version), $(rattle_cpu_name)"
say "  repo:      $REPO_ROOT"
say "  rattle:    $RATTLE_DIR"
if [ "$CHECKOUT_COMMIT" = "$RATTLE_COMMIT" ]; then
  say "  checkout:  $CHECKOUT_COMMIT (pinned)"
else
  say "  checkout:  $CHECKOUT_COMMIT (WARNING: expected pinned $RATTLE_COMMIT)"
  rattle_warn "Rattle checkout is at $CHECKOUT_COMMIT, not the pinned $RATTLE_COMMIT; results may not be reproducible"
fi
say "  stage1:    $RATTLE_BIN"
say "             sha256 $STAGE1_SHA (verified)"
say "  build dir: $OUT_DIR"
if [ "$FORCE" = 1 ]; then
  say "  mode:      --force (rebuild every step)"
else
  say "  mode:      reuse valid cache stamps, rebuild missing/stale steps"
fi

# --- source fingerprints (cheap; also drives cache invalidation) -------------
say ""
say "== source fingerprints =="
THIRD_PARTY_HASH=$(rattle_tree_hash "$RATTLE_WS/library/third_party")
WGPU_SRC_HASH=$(rattle_tree_hash "$SRC_DIR")
SMOKE_SRC_HASH=$(rattle_tree_hash "$SMOKE_SRC_DIR")
say "  rattle/library/third_party  $THIRD_PARTY_HASH"
say "  src/                        $WGPU_SRC_HASH"
say "  tools/rattle-smoke/src      $SMOKE_SRC_HASH"

LIB_SRC_FPS=()
_idx=0
while [ "$_idx" -lt "${#LIB_NAMES[@]}" ]; do
  _name=${LIB_NAMES[$_idx]}
  _fp=$( {
    printf 'crate=%s\n' "$_name"
    rattle_tree_hash "$RATTLE_WS/library/$_name"
    printf 'third_party=%s\n' "$THIRD_PARTY_HASH"
  } | rattle_sha256_stream )
  LIB_SRC_FPS+=("$_fp")
  _idx=$((_idx + 1))
done
unset _idx _name _fp

# --- step engine + cache stamps ---------------------------------------------
# A stamp contains one fingerprint: recipe + step + stage1 SHA-256 + source
# hashes + dependency fingerprints.  A step is reused only when the stamp
# matches and every declared output exists and is non-empty.
lib_direct_deps() {
  case "$1" in
    core) printf '\n' ;;
    os) printf 'core\n' ;;
    access) printf 'core,os\n' ;;
    global) printf 'core\n' ;;
    alloc) printf 'core,global\n' ;;
    heap) printf 'core,access,os\n' ;;
    std) printf 'core,access,alloc,global,heap,os\n' ;;
    *) rattle_die "unknown library crate: $1" ;;
  esac
}

lib_index() {
  case "$1" in
    core) printf '0\n' ;;
    os) printf '1\n' ;;
    access) printf '2\n' ;;
    global) printf '3\n' ;;
    alloc) printf '4\n' ;;
    heap) printf '5\n' ;;
    std) printf '6\n' ;;
    *) rattle_die "unknown library crate: $1" ;;
  esac
}

record_cmd() {
  local label=$1
  shift
  { printf '%q ' "$RATTLE_BIN"; printf '%q ' "$@"; printf '\n'; } > "$LOGS_DIR/$label.cmd"
}

is_cached() {
  local stamp=$1 fp=$2 f
  shift 2
  [ "$FORCE" = 0 ] || return 1
  [ -f "$stamp" ] || return 1
  [ "$(cat "$stamp" 2>/dev/null || true)" = "$fp" ] || return 1
  for f in "$@"; do
    [ -s "$f" ] || return 1
  done
  return 0
}

copy_logs_to_build() {
  [ -d "$LOGS_DIR" ] || return 0
  mkdir -p "$OUT_DIR/logs" 2>/dev/null || return 0
  local f
  for f in "$LOGS_DIR"/*.out "$LOGS_DIR"/*.err "$LOGS_DIR"/*.cmd; do
    if [ -f "$f" ]; then
      cp -p "$f" "$OUT_DIR/logs/" 2>/dev/null || true
    fi
  done
  return 0
}

# step_run LABEL STAMP FP OUTPUT... -- COMMAND...
# Sets STEP_STATUS to "built" or "cached" and STEP_SECONDS to the wall time.
step_run() {
  local label=$1 stamp=$2 fp=$3
  shift 3
  local -a outputs cmd
  local a sep
  outputs=(); cmd=(); sep=0
  for a in "$@"; do
    if [ "$sep" = 0 ] && [ "$a" = "--" ]; then
      sep=1
      continue
    fi
    if [ "$sep" = 0 ]; then outputs+=("$a"); else cmd+=("$a"); fi
  done

  STEP_STATUS=""
  STEP_SECONDS=0
  record_cmd "$label" "${cmd[@]}"

  if is_cached "$stamp" "$fp" "${outputs[@]}"; then
    STEP_STATUS="cached"
    return 0
  fi

  local out="$LOGS_DIR/$label.out"
  local err="$LOGS_DIR/$label.err"
  local t0 rc elapsed
  t0=$(rattle_epoch)
  rc=0
  "$RATTLE_BIN" "${cmd[@]}" > "$out" 2> "$err" || rc=$?
  elapsed=$(( $(rattle_epoch) - t0 ))
  STEP_SECONDS=$elapsed

  if [ "$rc" -ne 0 ]; then
    printf '\n' >&2
    rattle_warn "step '$label' failed (exit $rc, ${elapsed}s)"
    rattle_warn "command: $(cat "$LOGS_DIR/$label.cmd")"
    rattle_warn "stderr tail:"
    tail -n 40 "$err" >&2 || true
    rattle_warn "logs: $out , $err"
    say "  FAILED  $label (exit $rc, ${elapsed}s); stderr tail:"
    tail -n 10 "$err" | sed 's/^/          /' >> "$SUMMARY" || true
    copy_logs_to_build || true
    exit 1
  fi

  local f
  for f in "${outputs[@]}"; do
    if [ ! -s "$f" ]; then
      rattle_warn "step '$label' exited 0 but output is missing or empty: $f"
      say "  FAILED  $label (missing output $f)"
      copy_logs_to_build || true
      exit 1
    fi
  done

  printf '%s\n' "$fp" > "$stamp"
  STEP_STATUS="built"
  return 0
}

report_step() {
  # $1 = step description, $2 = output detail
  say "$(printf '  %-7s %-31s %5ss  %s' "$STEP_STATUS" "$1" "$STEP_SECONDS" "$2")"
}

# --- phase counters ---------------------------------------------------------
LI_IFACE_BUILT=0; LI_IFACE_CACHED=0; LI_IFACE_SECS=0
LI_OBJ_BUILT=0;   LI_OBJ_CACHED=0;   LI_OBJ_SECS=0
WGPU_BUILT=0;     WGPU_CACHED=0;     WGPU_SECS=0
SMOKE_BUILT=0;    SMOKE_CACHED=0;    SMOKE_SECS=0

# ---------------------------------------------------------------------------
# 1. library interfaces: stage1 interface --codegen-output, dependency order
# ---------------------------------------------------------------------------
say ""
say "-- library interfaces: $LIB_CRATES --"
LIB_IFACE_FPS=()
_idx=0
while [ "$_idx" -lt "${#LIB_NAMES[@]}" ]; do
  _name=${LIB_NAMES[$_idx]}
  _deps=$(lib_direct_deps "$_name")
  _fp=$( {
    printf 'recipe=%s\n' "$RATTLE_RECIPE_VERSION"
    printf 'step=library-interface\n'
    printf 'crate=%s\n' "$_name"
    printf 'stage1=%s\n' "$STAGE1_SHA"
    printf 'source=%s\n' "${LIB_SRC_FPS[$_idx]}"
    if [ -n "$_deps" ]; then
      IFS=',' read -r -a _dep_names <<< "$_deps"
      for _d in "${_dep_names[@]}"; do
        _di=$(lib_index "$_d")
        printf 'dep-iface[%s]=%s\n' "$_d" "${LIB_IFACE_FPS[$_di]}"
      done
    fi
  } | rattle_sha256_stream )

  _args=(interface --library-crates "$LIB_CRATES" --crate-name "$_name" \
    --output "$LIBS_DIR/$_name.rti" --codegen-output "$LIBS_DIR/$_name.rtc")
  if [ -n "$_deps" ]; then
    IFS=',' read -r -a _dep_names <<< "$_deps"
    for _d in "${_dep_names[@]}"; do
      _args+=(--interface "$LIBS_DIR/$_d.rti" --codegen-interface "$LIBS_DIR/$_d.rtc")
    done
  fi
  _args+=("$RATTLE_WS/library/$_name/src/lib.rt")

  step_run "$_name-interface" "$STAMPS_DIR/lib-interface-$_name.stamp" "$_fp" \
    "$LIBS_DIR/$_name.rti" "$LIBS_DIR/$_name.rtc" -- "${_args[@]}"
  if [ "$STEP_STATUS" = "built" ]; then LI_IFACE_BUILT=$((LI_IFACE_BUILT + 1)); else LI_IFACE_CACHED=$((LI_IFACE_CACHED + 1)); fi
  LI_IFACE_SECS=$((LI_IFACE_SECS + STEP_SECONDS))
  report_step "interface $_name" \
    "$_name.rti $(rattle_human_bytes "$(rattle_bytes "$LIBS_DIR/$_name.rti")"), $_name.rtc $(rattle_human_bytes "$(rattle_bytes "$LIBS_DIR/$_name.rtc")")"
  LIB_IFACE_FPS+=("$_fp")
  _idx=$((_idx + 1))
done
unset _idx _name _deps _fp _args _dep_names _d _di

# ---------------------------------------------------------------------------
# 2. library objects: stage1 object --baseline, with every earlier interface
# ---------------------------------------------------------------------------
say ""
say "-- library objects: stage1 object --baseline --"
LIB_OBJ_FPS=()
_idx=0
while [ "$_idx" -lt "${#LIB_NAMES[@]}" ]; do
  _name=${LIB_NAMES[$_idx]}
  _fp=$( {
    printf 'recipe=%s\n' "$RATTLE_RECIPE_VERSION"
    printf 'step=library-object\n'
    printf 'crate=%s\n' "$_name"
    printf 'stage1=%s\n' "$STAGE1_SHA"
    printf 'source=%s\n' "${LIB_SRC_FPS[$_idx]}"
    _j=0
    while [ "$_j" -lt "$_idx" ]; do
      printf 'dep-iface[%s]=%s\n' "${LIB_NAMES[$_j]}" "${LIB_IFACE_FPS[$_j]}"
      _j=$((_j + 1))
    done
  } | rattle_sha256_stream )

  _args=(object --library-crates "$LIB_CRATES" --crate-name "$_name" --output "$LIBS_DIR/$_name.object")
  _j=0
  while [ "$_j" -lt "$_idx" ]; do
    _d=${LIB_NAMES[$_j]}
    _args+=(--interface "$LIBS_DIR/$_d.rti" --codegen-interface "$LIBS_DIR/$_d.rtc")
    _j=$((_j + 1))
  done
  _args+=(--baseline "$RATTLE_WS/library/$_name/src/lib.rt")

  step_run "$_name-object" "$STAMPS_DIR/lib-object-$_name.stamp" "$_fp" \
    "$LIBS_DIR/$_name.object" -- "${_args[@]}"
  if [ "$STEP_STATUS" = "built" ]; then LI_OBJ_BUILT=$((LI_OBJ_BUILT + 1)); else LI_OBJ_CACHED=$((LI_OBJ_CACHED + 1)); fi
  LI_OBJ_SECS=$((LI_OBJ_SECS + STEP_SECONDS))
  report_step "object $_name" \
    "$_name.object $(rattle_human_bytes "$(rattle_bytes "$LIBS_DIR/$_name.object")")"
  LIB_OBJ_FPS+=("$_fp")
  _idx=$((_idx + 1))
done
unset _idx _name _fp _args _j _d

# Helper: emit `--interface/--codegen-interface` for every library crate.
lib_dep_args() {
  _i=0
  while [ "$_i" -lt "${#LIB_NAMES[@]}" ]; do
    _n=${LIB_NAMES[$_i]}
    _args+=(--interface "$LIBS_DIR/$_n.rti" --codegen-interface "$LIBS_DIR/$_n.rtc")
    _i=$((_i + 1))
  done
}

lib_iface_fp_lines() {
  _i=0
  while [ "$_i" -lt "${#LIB_NAMES[@]}" ]; do
    printf 'lib-iface[%s]=%s\n' "${LIB_NAMES[$_i]}" "${LIB_IFACE_FPS[$_i]}"
    _i=$((_i + 1))
  done
}

# ---------------------------------------------------------------------------
# 3. wgpu_rattle: interface, object, and the same two steps with --tests
# ---------------------------------------------------------------------------
say ""
say "-- wgpu_rattle: interface, object, --tests interface, --tests object --"

# 3a. interface
_fp=$( {
  printf 'recipe=%s\n' "$RATTLE_RECIPE_VERSION"
  printf 'step=wgpu-interface\n'
  printf 'stage1=%s\n' "$STAGE1_SHA"
  printf 'source=%s\n' "$WGPU_SRC_HASH"
  lib_iface_fp_lines
} | rattle_sha256_stream )
_args=(interface --library-crates "$LIB_CRATES" --crate-name wgpu_rattle \
  --output "$WGPU_DIR/wgpu_rattle.rti" --codegen-output "$WGPU_DIR/wgpu_rattle.rtc")
lib_dep_args
_args+=("$SRC_DIR/lib.rs")
step_run "wgpu-interface" "$STAMPS_DIR/wgpu-interface.stamp" "$_fp" \
  "$WGPU_DIR/wgpu_rattle.rti" "$WGPU_DIR/wgpu_rattle.rtc" -- "${_args[@]}"
if [ "$STEP_STATUS" = "built" ]; then WGPU_BUILT=$((WGPU_BUILT + 1)); else WGPU_CACHED=$((WGPU_CACHED + 1)); fi
WGPU_SECS=$((WGPU_SECS + STEP_SECONDS))
report_step "interface wgpu_rattle" \
  "wgpu_rattle.rti $(rattle_human_bytes "$(rattle_bytes "$WGPU_DIR/wgpu_rattle.rti")"), wgpu_rattle.rtc $(rattle_human_bytes "$(rattle_bytes "$WGPU_DIR/wgpu_rattle.rtc")")"
WGPU_IFACE_FP=$_fp

# 3b. object
_fp=$( {
  printf 'recipe=%s\n' "$RATTLE_RECIPE_VERSION"
  printf 'step=wgpu-object\n'
  printf 'stage1=%s\n' "$STAGE1_SHA"
  printf 'source=%s\n' "$WGPU_SRC_HASH"
  lib_iface_fp_lines
  printf 'wgpu-iface=%s\n' "$WGPU_IFACE_FP"
} | rattle_sha256_stream )
_args=(object --library-crates "$LIB_CRATES" --crate-name wgpu_rattle \
  --output "$WGPU_DIR/wgpu_rattle.object")
lib_dep_args
_args+=(--baseline "$SRC_DIR/lib.rs")
step_run "wgpu-object" "$STAMPS_DIR/wgpu-object.stamp" "$_fp" \
  "$WGPU_DIR/wgpu_rattle.object" -- "${_args[@]}"
if [ "$STEP_STATUS" = "built" ]; then WGPU_BUILT=$((WGPU_BUILT + 1)); else WGPU_CACHED=$((WGPU_CACHED + 1)); fi
WGPU_SECS=$((WGPU_SECS + STEP_SECONDS))
report_step "object wgpu_rattle" \
  "wgpu_rattle.object $(rattle_human_bytes "$(rattle_bytes "$WGPU_DIR/wgpu_rattle.object")")"
WGPU_OBJ_FP=$_fp

# 3c. --tests interface
_fp=$( {
  printf 'recipe=%s\n' "$RATTLE_RECIPE_VERSION"
  printf 'step=wgpu-tests-interface\n'
  printf 'tests=1\n'
  printf 'stage1=%s\n' "$STAGE1_SHA"
  printf 'source=%s\n' "$WGPU_SRC_HASH"
  lib_iface_fp_lines
} | rattle_sha256_stream )
_args=(interface --tests --library-crates "$LIB_CRATES" --crate-name wgpu_rattle \
  --output "$WGPU_DIR/wgpu_rattle_tests.rti" --codegen-output "$WGPU_DIR/wgpu_rattle_tests.rtc")
lib_dep_args
_args+=("$SRC_DIR/lib.rs")
step_run "wgpu-tests-interface" "$STAMPS_DIR/wgpu-tests-interface.stamp" "$_fp" \
  "$WGPU_DIR/wgpu_rattle_tests.rti" "$WGPU_DIR/wgpu_rattle_tests.rtc" -- "${_args[@]}"
if [ "$STEP_STATUS" = "built" ]; then WGPU_BUILT=$((WGPU_BUILT + 1)); else WGPU_CACHED=$((WGPU_CACHED + 1)); fi
WGPU_SECS=$((WGPU_SECS + STEP_SECONDS))
report_step "interface wgpu_rattle --tests" \
  "wgpu_rattle_tests.rti $(rattle_human_bytes "$(rattle_bytes "$WGPU_DIR/wgpu_rattle_tests.rti")"), wgpu_rattle_tests.rtc $(rattle_human_bytes "$(rattle_bytes "$WGPU_DIR/wgpu_rattle_tests.rtc")")"
WGPU_TESTS_IFACE_FP=$_fp

# 3d. --tests object
_fp=$( {
  printf 'recipe=%s\n' "$RATTLE_RECIPE_VERSION"
  printf 'step=wgpu-tests-object\n'
  printf 'tests=1\n'
  printf 'stage1=%s\n' "$STAGE1_SHA"
  printf 'source=%s\n' "$WGPU_SRC_HASH"
  lib_iface_fp_lines
  printf 'wgpu-tests-iface=%s\n' "$WGPU_TESTS_IFACE_FP"
} | rattle_sha256_stream )
_args=(object --tests --library-crates "$LIB_CRATES" --crate-name wgpu_rattle \
  --output "$WGPU_DIR/wgpu_rattle_tests.object")
lib_dep_args
_args+=(--baseline "$SRC_DIR/lib.rs")
step_run "wgpu-tests-object" "$STAMPS_DIR/wgpu-tests-object.stamp" "$_fp" \
  "$WGPU_DIR/wgpu_rattle_tests.object" -- "${_args[@]}"
if [ "$STEP_STATUS" = "built" ]; then WGPU_BUILT=$((WGPU_BUILT + 1)); else WGPU_CACHED=$((WGPU_CACHED + 1)); fi
WGPU_SECS=$((WGPU_SECS + STEP_SECONDS))
report_step "object wgpu_rattle --tests" \
  "wgpu_rattle_tests.object $(rattle_human_bytes "$(rattle_bytes "$WGPU_DIR/wgpu_rattle_tests.object")")"
WGPU_TESTS_OBJ_FP=$_fp

# ---------------------------------------------------------------------------
# 4. smoke executable: interface, object, link
# ---------------------------------------------------------------------------
say ""
say "-- smoke executable: tools/rattle-smoke/src/main.rs --"

# 4a. smoke interface (dependencies: 7 library interfaces + wgpu_rattle)
_fp=$( {
  printf 'recipe=%s\n' "$RATTLE_RECIPE_VERSION"
  printf 'step=smoke-interface\n'
  printf 'stage1=%s\n' "$STAGE1_SHA"
  printf 'source=%s\n' "$SMOKE_SRC_HASH"
  lib_iface_fp_lines
  printf 'wgpu-iface=%s\n' "$WGPU_IFACE_FP"
} | rattle_sha256_stream )
_args=(interface --library-crates "$LIB_CRATES" --crate-name wgpu_rattle_smoke \
  --output "$WGPU_DIR/wgpu_rattle_smoke.rti" --codegen-output "$WGPU_DIR/wgpu_rattle_smoke.rtc")
lib_dep_args
_args+=(--interface "$WGPU_DIR/wgpu_rattle.rti" --codegen-interface "$WGPU_DIR/wgpu_rattle.rtc")
_args+=("$SMOKE_SRC")
step_run "smoke-interface" "$STAMPS_DIR/smoke-interface.stamp" "$_fp" \
  "$WGPU_DIR/wgpu_rattle_smoke.rti" "$WGPU_DIR/wgpu_rattle_smoke.rtc" -- "${_args[@]}"
if [ "$STEP_STATUS" = "built" ]; then SMOKE_BUILT=$((SMOKE_BUILT + 1)); else SMOKE_CACHED=$((SMOKE_CACHED + 1)); fi
SMOKE_SECS=$((SMOKE_SECS + STEP_SECONDS))
report_step "interface smoke" \
  "wgpu_rattle_smoke.rti $(rattle_human_bytes "$(rattle_bytes "$WGPU_DIR/wgpu_rattle_smoke.rti")"), wgpu_rattle_smoke.rtc $(rattle_human_bytes "$(rattle_bytes "$WGPU_DIR/wgpu_rattle_smoke.rtc")")"
SMOKE_IFACE_FP=$_fp

# 4b. smoke object
_fp=$( {
  printf 'recipe=%s\n' "$RATTLE_RECIPE_VERSION"
  printf 'step=smoke-object\n'
  printf 'stage1=%s\n' "$STAGE1_SHA"
  printf 'source=%s\n' "$SMOKE_SRC_HASH"
  lib_iface_fp_lines
  printf 'wgpu-iface=%s\n' "$WGPU_IFACE_FP"
  printf 'smoke-iface=%s\n' "$SMOKE_IFACE_FP"
} | rattle_sha256_stream )
_args=(object --library-crates "$LIB_CRATES" --crate-name wgpu_rattle_smoke \
  --output "$WGPU_DIR/wgpu_rattle_smoke.object")
lib_dep_args
_args+=(--interface "$WGPU_DIR/wgpu_rattle.rti" --codegen-interface "$WGPU_DIR/wgpu_rattle.rtc")
_args+=(--baseline "$SMOKE_SRC")
step_run "smoke-object" "$STAMPS_DIR/smoke-object.stamp" "$_fp" \
  "$WGPU_DIR/wgpu_rattle_smoke.object" -- "${_args[@]}"
if [ "$STEP_STATUS" = "built" ]; then SMOKE_BUILT=$((SMOKE_BUILT + 1)); else SMOKE_CACHED=$((SMOKE_CACHED + 1)); fi
SMOKE_SECS=$((SMOKE_SECS + STEP_SECONDS))
report_step "object smoke" \
  "wgpu_rattle_smoke.object $(rattle_human_bytes "$(rattle_bytes "$WGPU_DIR/wgpu_rattle_smoke.object")")"
SMOKE_OBJ_FP=$_fp

# 4c. link: 7 library objects + wgpu_rattle.object + smoke object -> x86-64 ELF
_fp=$( {
  printf 'recipe=%s\n' "$RATTLE_RECIPE_VERSION"
  printf 'step=smoke-link\n'
  printf 'stage1=%s\n' "$STAGE1_SHA"
  _i=0
  while [ "$_i" -lt "${#LIB_NAMES[@]}" ]; do
    printf 'lib-object[%s]=%s\n' "${LIB_NAMES[$_i]}" "${LIB_OBJ_FPS[$_i]}"
    _i=$((_i + 1))
  done
  printf 'wgpu-object=%s\n' "$WGPU_OBJ_FP"
  printf 'smoke-object=%s\n' "$SMOKE_OBJ_FP"
} | rattle_sha256_stream )
_args=(link --library-crates "$LIB_CRATES" --crate-name wgpu_rattle_smoke \
  --output "$WGPU_DIR/wgpu_rattle_smoke.elf" --unproved)
_i=0
while [ "$_i" -lt "${#LIB_NAMES[@]}" ]; do
  _args+=("$LIBS_DIR/${LIB_NAMES[$_i]}.object")
  _i=$((_i + 1))
done
_args+=("$WGPU_DIR/wgpu_rattle.object" "$WGPU_DIR/wgpu_rattle_smoke.object")
step_run "smoke-link" "$STAMPS_DIR/smoke-link.stamp" "$_fp" \
  "$WGPU_DIR/wgpu_rattle_smoke.elf" -- "${_args[@]}"
if [ "$STEP_STATUS" = "built" ]; then SMOKE_BUILT=$((SMOKE_BUILT + 1)); else SMOKE_CACHED=$((SMOKE_CACHED + 1)); fi
SMOKE_SECS=$((SMOKE_SECS + STEP_SECONDS))
report_step "link smoke" \
  "wgpu_rattle_smoke.elf $(rattle_human_bytes "$(rattle_bytes "$WGPU_DIR/wgpu_rattle_smoke.elf")")"

# ---------------------------------------------------------------------------
# 5. copy artifacts + logs to build/rattle-arm64, write SHA256SUMS
# ---------------------------------------------------------------------------
say ""
say "-- copying artifacts + logs --"

copy_artifacts() {
  mkdir -p "$OUT_DIR/libs" "$OUT_DIR/logs"
  local c e f
  for c in "${LIB_NAMES[@]}"; do
    for e in rti rtc object; do
      cp -p "$LIBS_DIR/$c.$e" "$OUT_DIR/libs/$c.$e" || fail "failed to copy $c.$e to $OUT_DIR/libs"
    done
  done
  for f in "${WGPU_ARTIFACTS[@]}"; do
    cp -p "$WGPU_DIR/$f" "$OUT_DIR/$f" || fail "failed to copy $f to $OUT_DIR"
  done
  copy_logs_to_build

  # Checksums of the copied artifacts (paths relative to build/rattle-arm64).
  (
    cd "$OUT_DIR" || exit 1
    {
      find libs -type f -print | LC_ALL=C sort
      for f in "${WGPU_ARTIFACTS[@]}"; do printf '%s\n' "$f"; done
    } | while IFS= read -r f; do
        printf '%s  %s\n' "$(rattle_sha256_file "$f")" "$f"
      done > SHA256SUMS.tmp
    mv SHA256SUMS.tmp SHA256SUMS
  ) || fail "failed to write $OUT_DIR/SHA256SUMS"
}

copy_artifacts

# The one thing the pipeline is supposed to prove about its output: an
# x86-64 Linux ELF, not an arm64 one.  Running it is a separate (x86-64) step.
ELF_DESC="(file(1) not available; type not checked)"
if command -v file >/dev/null 2>&1; then
  ELF_DESC=$(file -b "$OUT_DIR/wgpu_rattle_smoke.elf" 2>/dev/null || true)
  case "$ELF_DESC" in
    *ELF*64-bit*x86-64*) ;;
    *) fail "expected an x86-64 ELF from stage1 link, got: ${ELF_DESC:-<empty>}" ;;
  esac
fi

TOTAL_SECONDS=$(( $(rattle_epoch) - START_EPOCH ))
ART_COUNT=$(( ${#LIB_NAMES[@]} * 3 + ${#WGPU_ARTIFACTS[@]} ))

say ""
say "== result =="
say "  library interfaces: $LI_IFACE_BUILT built, $LI_IFACE_CACHED cached (${LI_IFACE_SECS}s)"
say "  library objects:    $LI_OBJ_BUILT built, $LI_OBJ_CACHED cached (${LI_OBJ_SECS}s)"
say "  wgpu_rattle steps:  $WGPU_BUILT built, $WGPU_CACHED cached (${WGPU_SECS}s)"
say "  smoke steps:        $SMOKE_BUILT built, $SMOKE_CACHED cached (${SMOKE_SECS}s)"
say "  total wall time:    ${TOTAL_SECONDS}s"
say "  artifacts:          $ART_COUNT files in $OUT_DIR (checksums: SHA256SUMS)"
say "  logs:               $OUT_DIR/logs"
say "  ELF:                $ELF_DESC"
say ""
say "  Established: wgpu_rattle and its --tests bodies, and the smoke binary, parse,"
say "  type-check and lower through Rattle's baseline generator to x86-64 Rattle"
say "  objects; the smoke ELF links as an x86-64 Linux static-pie executable."
say "  NOT established: no memory-safety verdict or AnTT proof. The ELF cannot run"
say "  natively on arm64; run it via scripts/rattle-arm64/run-linux.sh (qemu-x86_64"
say "  in the Alpine Lima VM). See docs/local-rattle-arm64.md."
say ""
say "RATTLE BUILD OK"
