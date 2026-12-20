#!/usr/bin/env bash
# prove.sh -- run a real Rattle `--proved` build (bodies + theorem + verdict) of
# wgpu_rattle + the smoke main, using the official prebuilt *full* Rattle
# distribution (x86-64 Linux) under qemu-x86_64 in the arm64 Alpine Lima VM.
#
#   scripts/rattle-arm64/prove.sh [--threads N] [--preflight] [--help]
#
# This is a different, stronger result than build.sh's stage1 compile:
#   * build.sh: native arm64 stage1 compiler, UNPROVED x86-64 objects/ELF
#               (no memory-safety verdict, no AnTT proof);
#   * prove.sh: full upstream Rattle 3237c149... `--proved` = bodies + theorem +
#               verdict -> a Rust-dialect memory-safety verdict, and a
#               proof-carrying (proved) x86-64 static-pie ELF.
# It is NOT an AnTT functional-contracts proof: the generated proof crate has
# no specs/ or proofs/ (only src/main.rs with the crate + smoke main), and the
# Rattle verdict does not prove functional correctness, termination or
# panic-freedom.  `src/tests.rs` and the Cargo integration tests are NOT part
# of this verdict.
#
# Preconditions:
#   * arm64 macOS, Lima VM `rattle-alpine` running, with bash + coreutils +
#     qemu-x86_64 installed in the VM (setup printed below if missing);
#   * the VM has ~12 GiB RAM / 4 CPUs: the current 35-module proof needs a
#     12 GiB guest (an 8 GiB VM was enough for the 27-module phase-4 proof
#     but is no longer proven sufficient; the 19-module next-batch proof was
#     OOM-killed on the 2 GiB default VM).  prove.sh reads guest MemTotal
#     before the proof run and exits 2 with resize instructions if it is too
#     small (it never auto-resizes); `--preflight` runs only the
#     VM/tool/memory checks;
#   * $RATTLE_DIR is visible at the same path inside the VM (the recorded VM
#     mounts /Users/xiaojun/rattle and /Users/xiaojun/wgpu);
#   * the full Rattle release is downloaded / verified / extracted into
#     $RATTLE_DIR/local/full-rattle (prove.sh does this on first use; ~925 MB
#     download, 3.7 GB extracted; needs `zstd` for the .tar.zst);
#   * python3 on the host for generating the proof crate.
#
# See docs/local-rattle-arm64.md ("Full Rattle --proved verdict").
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck source=env.sh
. "$SCRIPT_DIR/env.sh"
# shellcheck source=lib.sh
. "$SCRIPT_DIR/lib.sh"

usage() {
  cat <<'EOF'
usage: scripts/rattle-arm64/prove.sh [OPTIONS]

Run the official full Rattle `--proved` pipeline (bodies + theorem + verdict)
on a single-crate copy of src/*.rs + the smoke main, inside the arm64 Alpine
Lima VM under qemu-x86_64.  Downloads/verifies/extracts the pinned full Rattle
release if missing, copies the proved ELF + logs to build/rattle-arm64/proof/.

  --threads N   compiler threads (default: $RATTLE_PROOF_THREADS or 2)
  --preflight   run the VM / guest-tool / memory preflight checks and exit
                without generating the proof crate or starting a proof run
  -h, --help    show this help

Preflight: the current 35-module proof needs a 12 GiB guest (an 8 GiB VM is no
longer proven sufficient; the 2 GiB default VM was OOM-killed during the theorem
phase).  prove.sh reads the guest's MemTotal and exits 2 with resize instructions
if it is below 11,000,000 kB; it never resizes the VM.

This yields a Rattle memory-safety verdict for the Rust-dialect crate (not
AnTT functional contracts; tests are excluded).  It is separate from build.sh's
unproved stage1 compile.  See docs/local-rattle-arm64.md.
EOF
}

THREADS="${RATTLE_PROOF_THREADS:-2}"
PREFLIGHT_ONLY=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --threads)
      [ "$#" -ge 2 ] || { printf 'error: --threads needs a value\n' >&2; exit 2; }
      THREADS=$2
      shift
      ;;
    --threads=*) THREADS=${1#*=} ;;
    --preflight) PREFLIGHT_ONLY=1 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'error: unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
case "$THREADS" in
  ''|*[!0-9]*) printf 'error: --threads must be a positive integer (got %s)\n' "$THREADS" >&2; exit 2 ;;
esac
[ "$THREADS" -ge 1 ] || { printf 'error: --threads must be >= 1\n' >&2; exit 2; }

rattle_require_host
for _cmd in python3; do
  command -v "$_cmd" >/dev/null 2>&1 || rattle_die "required command not found: $_cmd (needed to generate the proof crate)"
done
unset _cmd

REPO_ROOT="$RATTLE_WGPU_ROOT"
FULL_HOME="$RATTLE_FULL_HOME"
FULL_RELEASE_DIR="$RATTLE_FULL_RELEASE_DIR"
PROOF_DIR="$RATTLE_PROOF_DIR"
OUT_PROOF="$RATTLE_BUILD_DIR/proof"
TARBALL="$FULL_RELEASE_DIR/$RATTLE_FULL_TARBALL"
SHAFILE="$FULL_RELEASE_DIR/$RATTLE_FULL_TARBALL.sha256"
BUILDINFO="$FULL_RELEASE_DIR/BUILD-INFO"
VM="${RATTLE_LIMA_VM:-rattle-alpine}"
LIMACTL="${RATTLE_LIMACTL:-}"
if [ -z "$LIMACTL" ]; then
  if command -v limactl >/dev/null 2>&1; then
    LIMACTL=$(command -v limactl)
  elif [ -x "$HOME/.local/lima/bin/limactl" ]; then
    LIMACTL="$HOME/.local/lima/bin/limactl"
  fi
fi

mkdir -p "$RATTLE_BUILD_DIR" "$OUT_PROOF" "$PROOF_DIR"
PROOF_SUMMARY="$PROOF_DIR/proof-summary.txt"
if [ "$PREFLIGHT_ONLY" -eq 1 ]; then
  # --preflight must not clobber the recorded proof summary.
  PROOF_SUMMARY=/dev/null
else
  : > "$PROOF_SUMMARY"
fi
say() {
  printf '%s\n' "$*"
  printf '%s\n' "$*" >> "$PROOF_SUMMARY"
}
fail() {
  rattle_warn "$*"
  printf 'FAILED: %s\n' "$*" >> "$PROOF_SUMMARY" 2>/dev/null || true
  exit 1
}

print_vm_instructions() {
  cat >&2 <<EOF

Set up the VM once on this arm64 Mac (Lima 2.x; this session used Lima 2.3.1 at
\$HOME/.local/lima/bin/limactl, template:alpine, Alpine 3.24.4 aarch64):

  export PATH="\$HOME/.local/lima/bin:\$PATH"
  limactl create --name $VM --tty=false --cpus=4 --memory=12 --disk=8 \\
    --mount="$RATTLE_DIR:w" --mount="$RATTLE_WGPU_ROOT:w" template:alpine
  limactl start $VM --tty=false
  limactl shell $VM -- sudo apk add --no-cache bash coreutils qemu-x86_64

prove.sh needs $RATTLE_DIR visible at the same path inside the VM (the recorded
VM mounts it writable).  The current 35-module proof needs 12 GiB: if your VM
already exists with less (e.g. 8 GiB), resize it before the proof run (prove.sh
checks this and exits 2 with these commands):

  limactl stop $VM; limactl edit $VM --memory 12 --cpus 4; limactl start $VM

Then re-run: $0
EOF
}

# ---------------------------------------------------------------------------
# Lima VM checks
# ---------------------------------------------------------------------------
if [ -z "$LIMACTL" ] || [ ! -x "$LIMACTL" ]; then
  rattle_warn "limactl not found (looked on PATH and at \$HOME/.local/lima/bin/limactl)"
  print_vm_instructions
  rattle_die "Lima is not available; install Lima and create VM '$VM' (instructions above)"
fi
if ! "$LIMACTL" list --json "$VM" >/dev/null 2>&1; then
  rattle_warn "Lima VM '$VM' not found"
  print_vm_instructions
  exit 2
fi
_vm_status=$("$LIMACTL" list --json "$VM" 2>/dev/null | grep -o '"status":"[^"]*"' | head -n 1 | cut -d'"' -f4 || true)
if [ "$_vm_status" != "Running" ]; then
  say "Lima VM '$VM' is ${_vm_status:-not running}; starting it ..."
  "$LIMACTL" start "$VM" --tty=false || { rattle_warn "could not start Lima VM '$VM'"; exit 2; }
  _vm_status=$("$LIMACTL" list --json "$VM" 2>/dev/null | grep -o '"status":"[^"]*"' | head -n 1 | cut -d'"' -f4 || true)
  if [ "$_vm_status" != "Running" ]; then
    rattle_warn "Lima VM '$VM' is still not running (status: ${_vm_status:-unknown})"
    exit 2
  fi
fi
unset _vm_status

# Guest needs bash (rattle-run is a bash script), coreutils (sha256sum,
# readlink -f) and qemu-x86_64 (the rattle wrapper and proved-ELF run).
if ! "$LIMACTL" shell "$VM" -- bash -lc 'command -v qemu-x86_64 >/dev/null 2>&1 && command -v sha256sum >/dev/null 2>&1 && command -v readlink >/dev/null 2>&1' 2>/dev/null; then
  rattle_warn "the VM '$VM' is missing bash/coreutils/qemu-x86_64"
  cat >&2 <<EOF

Install them once inside the VM:
  $LIMACTL shell $VM -- sudo apk add --no-cache bash coreutils qemu-x86_64
EOF
  exit 2
fi

# ---------------------------------------------------------------------------
# Memory preflight: the current 35-module proof needs ~12 GiB of guest RAM.
# An 8 GiB VM was enough for the 27-module phase-4 proof, but is no longer
# proven sufficient; the 19-module next-batch proof was OOM-killed on the
# default 2 GiB VM during the theorem phase (exit 137 after 397 s).  Read the
# guest's MemTotal and refuse early with the exact remediation; prove.sh
# never resizes the VM automatically.
# A 12 GiB VM reports 12,231,984 kB MemTotal after kernel reservations here, so
# the threshold is 11,000,000 kB (~10.5 GiB): 12 GiB passes, 8 GiB and below fail.
# RATTLE_PROOF_MIN_MEM_KB is a test hook (override only to exercise the guard).
# ---------------------------------------------------------------------------
MIN_PROOF_MEM_KB="${RATTLE_PROOF_MIN_MEM_KB:-11000000}"
case "$MIN_PROOF_MEM_KB" in
  ''|*[!0-9]*) rattle_die "RATTLE_PROOF_MIN_MEM_KB must be a positive integer (got: $MIN_PROOF_MEM_KB)" ;;
esac
_guest_mem_kb=$("$LIMACTL" shell "$VM" -- awk '/^MemTotal:/{print $2}' /proc/meminfo 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)
case "$_guest_mem_kb" in
  ''|*[!0-9]*) _guest_mem_kb=0 ;;
esac
if [ "$_guest_mem_kb" -le 0 ]; then
  rattle_warn "could not read guest MemTotal from VM '$VM' (awk '/^MemTotal:/' /proc/meminfo); refusing to start the proof run"
  exit 2
fi
_guest_mem_gib=$(awk -v kb="$_guest_mem_kb" 'BEGIN { printf "%.2f", kb / 1048576 }')
if [ "$_guest_mem_kb" -lt "$MIN_PROOF_MEM_KB" ]; then
  rattle_warn "VM '$VM' has too little memory for the 35-module Rattle --proved run (guest MemTotal ${_guest_mem_kb} kB ≈ ${_guest_mem_gib} GiB; need ~12 GiB)"
  cat >&2 <<EOF

  The current 35-module proof needs a 12 GiB guest.  An 8 GiB VM is no longer
  proven sufficient for it; the 19-module next-batch proof was OOM-killed on
  the default 2 GiB VM during the theorem phase (exit 137 after 397 s).
  prove.sh does NOT resize the VM automatically.

  Resize the VM to 4 CPUs / 12 GiB and retry:

    limactl stop $VM
    limactl edit $VM --memory 12 --cpus 4
    limactl start $VM

  (If limactl is not on PATH, use $LIMACTL.  Keep the existing mounts; check with:
   limactl shell $VM -- awk '/^MemTotal:/{print \$2}' /proc/meminfo)
EOF
  printf 'FAILED: VM memory preflight: guest MemTotal %s kB < %s kB (need ~12 GiB)\n' "$_guest_mem_kb" "$MIN_PROOF_MEM_KB" >> "$PROOF_SUMMARY" 2>/dev/null || true
  exit 2
fi
say "  VM memory preflight: guest MemTotal ${_guest_mem_kb} kB (~${_guest_mem_gib} GiB) >= ${MIN_PROOF_MEM_KB} kB; OK"
unset _guest_mem_kb _guest_mem_gib MIN_PROOF_MEM_KB

if [ "$PREFLIGHT_ONLY" -eq 1 ]; then
  printf 'preflight OK: VM %s running; guest memory guard passed; bash/coreutils/qemu-x86_64 present (no proof run)\n' "$VM"
  exit 0
fi

# ---------------------------------------------------------------------------
# Full Rattle distribution: download / verify / extract if missing
# ---------------------------------------------------------------------------
full_extracted() {
  [ -f "$FULL_HOME/bin/rattle-run" ] && [ -f "$FULL_HOME/toolchain/steps/layout" ] \
    && [ -f "$FULL_HOME/BUILD-INFO" ] \
    && { [ -f "$FULL_HOME/bin/rattle.real" ] || [ -f "$FULL_HOME/bin/rattle" ]; }
}

fetch_full_asset() {
  local name=$1 expected=$2 label=$3 dest actual tmp
  dest="$FULL_RELEASE_DIR/$name"
  if [ -f "$dest" ]; then
    if rattle_verify_sha256 "$dest" "$expected" "$label"; then
      return 0
    fi
    rattle_die "existing $dest does not match the pinned SHA-256; move it aside and re-run prove.sh"
  fi
  rattle_say "  downloading $name from $RATTLE_FULL_RELEASE_BASE_URL"
  mkdir -p "$FULL_RELEASE_DIR"
  tmp="$dest.download.$$"
  if ! curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 -sS -o "$tmp" "$RATTLE_FULL_RELEASE_BASE_URL/$name"; then
    rm -f -- "$tmp" 2>/dev/null || true
    rattle_die "download failed: $RATTLE_FULL_RELEASE_BASE_URL/$name (set HTTPS_PROXY/HTTP_PROXY if needed)"
  fi
  actual=$(rattle_sha256_file "$tmp")
  if [ "$actual" != "$expected" ]; then
    rm -f -- "$tmp" 2>/dev/null || true
    rattle_die "SHA-256 mismatch for downloaded $name: expected $expected, got $actual"
  fi
  mv -- "$tmp" "$dest"
  rattle_say "  verified $name ($(rattle_human_bytes "$(rattle_bytes "$dest")"))"
}

ensure_full_assets() {
  mkdir -p "$FULL_RELEASE_DIR"
  fetch_full_asset "$RATTLE_FULL_TARBALL" "$RATTLE_FULL_TARBALL_SHA256" "$RATTLE_FULL_TARBALL"
  fetch_full_asset "$RATTLE_FULL_TARBALL.sha256" "$RATTLE_FULL_SHAFILE_SHA256" "$RATTLE_FULL_TARBALL.sha256"
  fetch_full_asset "BUILD-INFO" "$RATTLE_FULL_BUILD_INFO_SHA256" "BUILD-INFO"

  local size
  size=$(rattle_bytes "$TARBALL")
  if [ "$size" != "$RATTLE_FULL_TARBALL_SIZE" ]; then
    rattle_die "unexpected size for $TARBALL: $size bytes (expected $RATTLE_FULL_TARBALL_SIZE)"
  fi
  if ! grep -q "$RATTLE_FULL_TARBALL_SHA256" "$SHAFILE"; then
    rattle_die "$SHAFILE does not contain the pinned tarball hash $RATTLE_FULL_TARBALL_SHA256"
  fi
  if ! grep -q "upstream_commit: $RATTLE_FULL_UPSTREAM_COMMIT" "$BUILDINFO"; then
    rattle_die "$BUILDINFO does not record upstream commit $RATTLE_FULL_UPSTREAM_COMMIT"
  fi
}

ensure_full_rattle() {
  rattle_say "== full Rattle distribution (x86-64 Linux; for --proved) =="
  if ! full_extracted; then
    ensure_full_assets
    if ! command -v zstd >/dev/null 2>&1; then
      rattle_die "zstd is needed to unpack $RATTLE_FULL_TARBALL (.tar.zst). Install zstd (e.g. brew install zstd) or use the optional micromamba env (setup.sh --with-gnu-tools puts its zstd on PATH via env.sh)."
    fi
    rattle_say "  extracting $RATTLE_FULL_TARBALL -> $FULL_HOME (3.7 GB; takes a while)"
    mkdir -p "$FULL_HOME"
    tar -xf "$TARBALL" -C "$FULL_HOME" --strip-components=1 \
      || rattle_die "tar extraction of $TARBALL failed (need tar with zstd support and `zstd` on PATH)"
  else
    rattle_say "  using extracted distribution: $FULL_HOME"
  fi

  # The distribution's bin/rattle is the x86-64 compiler.  Keep it as
  # bin/rattle.real and put a qemu wrapper at bin/rattle (rattle-run calls it).
  if [ ! -f "$FULL_HOME/bin/rattle.real" ]; then
    [ -f "$FULL_HOME/bin/rattle" ] || rattle_die "full Rattle is missing bin/rattle and bin/rattle.real in $FULL_HOME"
    mv "$FULL_HOME/bin/rattle" "$FULL_HOME/bin/rattle.real"
  fi
  {
    printf '#!/bin/sh\n'
    printf 'exec /usr/bin/qemu-x86_64 "%s" "$@"\n' "$FULL_HOME/bin/rattle.real"
  } > "$FULL_HOME/bin/rattle"
  chmod +x "$FULL_HOME/bin/rattle" "$FULL_HOME/bin/rattle.real"

  # Provenance checks on the extracted tree.
  if ! grep -q "upstream_commit: $RATTLE_FULL_UPSTREAM_COMMIT" "$FULL_HOME/BUILD-INFO"; then
    rattle_die "$FULL_HOME/BUILD-INFO does not record upstream commit $RATTLE_FULL_UPSTREAM_COMMIT"
  fi
  local actual
  actual=$(rattle_sha256_file "$FULL_HOME/bin/rattle.real")
  if [ "$actual" != "$RATTLE_FULL_COMPILER_SHA256" ]; then
    rattle_die "full Rattle compiler SHA-256 mismatch: expected $RATTLE_FULL_COMPILER_SHA256, got $actual"
  fi
  if [ -f "$FULL_HOME/checked.tar.gz" ]; then
    actual=$(rattle_sha256_file "$FULL_HOME/checked.tar.gz")
    if [ "$actual" != "$RATTLE_FULL_CHECKED_SHA256" ]; then
      rattle_die "full Rattle checked.tar.gz SHA-256 mismatch: expected $RATTLE_FULL_CHECKED_SHA256, got $actual"
    fi
  else
    rattle_warn "checked.tar.gz not present in $FULL_HOME; its pinned hash was not verified"
  fi
  rattle_say "  upstream commit: $RATTLE_FULL_UPSTREAM_COMMIT (Rattle)"
  rattle_say "  release:         mikamika06/rattleup $RATTLE_FULL_RELEASE_TAG (compiler sha256 $(printf '%s' "$RATTLE_FULL_COMPILER_SHA256" | cut -c1-16)…)"
  rattle_say "  extracted:       $FULL_HOME"
}

# ---------------------------------------------------------------------------
# Generate the single-crate proof crate from src/ + the smoke main
# ---------------------------------------------------------------------------
generate_proof_crate() {
  say "== proof crate: $PROOF_DIR =="
  mkdir -p "$PROOF_DIR/src"
  python3 - "$REPO_ROOT/src" "$REPO_ROOT/tools/rattle-smoke/src/main.rs" "$PROOF_DIR/src" <<'PY'
import re
import sys
from pathlib import Path

src_dir = Path(sys.argv[1])
smoke_path = Path(sys.argv[2])
out_dir = Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)

generated = {}
for p in sorted(src_dir.glob("*.rs")):
    if p.name in ("lib.rs", "tests.rs"):
        continue
    generated[p.name] = p.read_text()

lib = (src_dir / "lib.rs").read_text()
lib2, n = re.subn(r"#\[cfg\(test\)\]\s*\n\s*mod tests;\s*\n", "", lib, count=1)
if "mod tests;" in lib2:
    sys.exit("error: could not remove `mod tests;` from src/lib.rs")

smoke = smoke_path.read_text()
lines = smoke.splitlines()
while lines and (lines[0].startswith("//!") or lines[0].strip() == ""):
    lines.pop(0)
smoke = "\n".join(lines).replace("use wgpu_rattle::", "use crate::")
generated["main.rs"] = lib2.rstrip() + "\n\n" + smoke + "\n"

# Remove stale generated files, then write the current set (never touches
# proof_wgpu.bin / logs that live one level up).
for old in sorted(out_dir.glob("*.rs")):
    if old.name not in generated:
        old.unlink()
for name in sorted(generated):
    (out_dir / name).write_text(generated[name])

print("generated %d Rust files in %s (main.rs %d bytes)" % (len(generated), out_dir, len(generated["main.rs"])))
PY
  PROOF_SRC_HASH=$(rattle_tree_hash "$PROOF_DIR/src")
  REPO_SRC_HASH=$(rattle_tree_hash "$REPO_ROOT/src")
  SMOKE_SRC_HASH=$(rattle_tree_hash "$REPO_ROOT/tools/rattle-smoke/src")
  say "  proof crate: $(ls "$PROOF_DIR/src"/*.rs | wc -l | tr -d ' ') .rs files (modules + main.rs); tree hash $PROOF_SRC_HASH"
  say "  from src/ $REPO_SRC_HASH and tools/rattle-smoke/src/ $SMOKE_SRC_HASH"
}

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
ensure_full_rattle

# Both the full Rattle tree and the proof crate must be visible inside the VM
# at the same paths (the recorded VM mounts $RATTLE_DIR writable at this path).
if ! "$LIMACTL" shell "$VM" -- test -f "$FULL_HOME/bin/rattle-run" 2>/dev/null; then
  rattle_warn "full Rattle is not visible inside VM '$VM' at $FULL_HOME"
  cat >&2 <<EOF

prove.sh needs RATTLE_DIR visible inside the VM at the same path.  The recorded
VM mounts $RATTLE_DIR writable.  If RATTLE_DIR is elsewhere, recreate the VM
with --mount=<RATTLE_DIR>:w, or use the default RATTLE_DIR=/Users/xiaojun/rattle.
EOF
  exit 2
fi

generate_proof_crate

if ! "$LIMACTL" shell "$VM" -- test -f "$PROOF_DIR/src/main.rs" 2>/dev/null; then
  rattle_warn "proof crate is not visible inside VM '$VM' at $PROOF_DIR"
  exit 2
fi

# Guard against a concurrent proof build: rattle-run's cache directory is
# keyed by crate path + mode, so two runs on the same crate would collide.
if "$LIMACTL" shell "$VM" -- sh -c 'ps aux 2>/dev/null | grep -E "[r]attle-run|[r]attle\.real" >/dev/null 2>&1'; then
  rattle_warn "another rattle-run / rattle.real is already running in VM '$VM' (shared proof cache); wait for it to finish and re-run"
  exit 2
fi

PROOF_OUT="$PROOF_DIR/rattle-proof-wgpu.out"
PROOF_ERR="$PROOF_DIR/rattle-proof-wgpu.err"
RUN_OUT="$PROOF_DIR/rattle-proof-run.out"
RUN_ERR="$PROOF_DIR/rattle-proof-run.err"

say "== Rattle --proved (bodies + theorem + verdict) =="
say "  date:     $(rattle_iso_now)"
say "  host:     $(uname -s) $(uname -m), macOS $(rattle_macos_version), $(rattle_cpu_name)"
say "  VM:       Lima VM '$VM' (aarch64), ./bin/rattle-run -> qemu-x86_64 bin/rattle.real"
say "  threads:  $THREADS"
say "  crate:    $PROOF_DIR (single crate: src/*.rs minus lib.rs/tests.rs + smoke main)"
say "  command:  cd $FULL_HOME && ./bin/rattle-run --proved --build-only --threads $THREADS $PROOF_DIR"
say ""

_inner="cd \"$FULL_HOME\" && time ./bin/rattle-run --proved --build-only --threads $THREADS \"$PROOF_DIR\""
_t0=$(rattle_epoch)
_rc=0
"$LIMACTL" shell "$VM" -- bash -lc "$_inner" > "$PROOF_OUT" 2> "$PROOF_ERR" || _rc=$?
_wall=$(( $(rattle_epoch) - _t0 ))
if [ "$_rc" -ne 0 ]; then
  rattle_warn "rattle-run --proved failed (exit $_rc, ${_wall}s)"
  rattle_warn "stderr tail:"
  tail -n 40 "$PROOF_ERR" >&2 || true
  say "  FAILED: rattle-run --proved exit $_rc after ${_wall}s"
  say "  logs: $PROOF_OUT , $PROOF_ERR"
  mkdir -p "$OUT_PROOF"
  cp -p "$PROOF_OUT" "$PROOF_ERR" "$PROOF_SUMMARY" "$OUT_PROOF/" 2>/dev/null || true
  exit 1
fi

# stdout of --build-only is the guest path of the proved ELF.
_guest_bin=$(tail -n 1 "$PROOF_OUT" | tr -d '\r')
case "$_guest_bin" in
  /*) ;;
  *) _guest_bin="" ;;
esac
if [ -z "$_guest_bin" ] || ! "$LIMACTL" shell "$VM" -- test -f "$_guest_bin" 2>/dev/null; then
  _guest_bin=$("$LIMACTL" shell "$VM" -- sh -c 'ls -t "$HOME"/.cache/rattleup/proof_wgpu-*/proof_wgpu.bin 2>/dev/null | head -n 1' 2>/dev/null | tail -n 1 | tr -d '\r')
fi
[ -n "$_guest_bin" ] || fail "rattle-run exited 0 but its proved ELF path could not be found (see $PROOF_OUT)"
if ! "$LIMACTL" shell "$VM" -- test -f "$_guest_bin" 2>/dev/null; then
  fail "proved ELF not found in VM: $_guest_bin"
fi

# Copy it out.  The VM's writable virtiofs mounts turned out not to be
# writable from the guest (touch -> Read-only file system), so use limactl copy.
_tmp="$PROOF_DIR/proof_wgpu.bin.new.$$"
if ! "$LIMACTL" copy "$VM:$_guest_bin" "$_tmp"; then
  rm -f -- "$_tmp" 2>/dev/null || true
  fail "limactl copy of $_guest_bin failed"
fi
[ -s "$_tmp" ] || fail "copied proved ELF is empty"
if command -v file >/dev/null 2>&1; then
  _desc=$(file -b "$_tmp")
  case "$_desc" in
    *ELF*64-bit*x86-64*) ;;
    *) rm -f -- "$_tmp"; fail "proved binary is not an x86-64 ELF: ${_desc:-<empty>}" ;;
  esac
fi
chmod +x "$_tmp"
mv -f -- "$_tmp" "$PROOF_DIR/proof_wgpu.bin"
PROOF_BIN_SHA=$(rattle_sha256_file "$PROOF_DIR/proof_wgpu.bin")
PROOF_BIN_SIZE=$(rattle_bytes "$PROOF_DIR/proof_wgpu.bin")
PROOF_BIN_DESC=$(file -b "$PROOF_DIR/proof_wgpu.bin" 2>/dev/null || echo "(file not available)")

# Run the proved ELF through qemu in the VM (the smoke main's exit code).
_run_rc=0
"$LIMACTL" shell "$VM" -- qemu-x86_64 "$PROOF_DIR/proof_wgpu.bin" > "$RUN_OUT" 2> "$RUN_ERR" || _run_rc=$?

say "  rattle-run --proved: exit 0 in ${_wall}s (guest: $_guest_bin)"
say "  proved ELF: $PROOF_DIR/proof_wgpu.bin"
say "              $PROOF_BIN_SIZE bytes, sha256 $PROOF_BIN_SHA"
say "              $PROOF_BIN_DESC"
say "  proved ELF under qemu-x86_64: exit $_run_rc"
say "  logs: $PROOF_OUT , $PROOF_ERR ; run: $RUN_OUT , $RUN_ERR"
say ""
say "  Established: Rattle --proved (bodies + theorem + verdict) exited 0 and wrote"
say "  a proved x86-64 static-pie ELF; this is a Rattle memory-safety verdict for"
say "  the Rust-dialect crate (single crate: src minus lib.rs/tests.rs + smoke main)."
say "  NOT established: AnTT functional contracts (no specs/ or proofs/), functional"
say "  correctness, termination or panic-freedom; src/tests.rs and Cargo integration"
say "  tests are not part of the proof crate. The verdict was produced by the"
say "  official full Rattle x86-64 Linux compiler under qemu, not by the native"
say "  arm64 stage1 compiler (which remains unproved)."
say ""

# Copy artifacts + logs + generated crate source to build/rattle-arm64/proof/.
mkdir -p "$OUT_PROOF/src"
cp -p "$PROOF_DIR/proof_wgpu.bin" "$OUT_PROOF/proof_wgpu.bin" || fail "failed to copy proved ELF to $OUT_PROOF"
cp -p "$PROOF_OUT" "$PROOF_ERR" "$RUN_OUT" "$RUN_ERR" "$PROOF_SUMMARY" "$OUT_PROOF/" || fail "failed to copy proof logs to $OUT_PROOF"
cp -p "$PROOF_DIR"/src/*.rs "$OUT_PROOF/src/" || fail "failed to copy proof crate source to $OUT_PROOF/src"
(
  cd "$OUT_PROOF" || exit 1
  {
    find . -type f ! -name 'SHA256SUMS*' -print | LC_ALL=C sort
  } | while IFS= read -r f; do
      printf '%s  %s\n' "$(rattle_sha256_file "$f")" "$f"
    done > SHA256SUMS.tmp
  mv SHA256SUMS.tmp SHA256SUMS
) || fail "failed to write $OUT_PROOF/SHA256SUMS"

say "  artifacts: $OUT_PROOF/proof_wgpu.bin, logs, src/, proof-summary.txt, SHA256SUMS"

if [ "$_run_rc" -ne 0 ]; then
  rattle_warn "the proved ELF exited $_run_rc under qemu (expected 0; the smoke main returns 0 only when its checks pass)"
  say "RATTLE PROOF FAILED: proved ELF exited $_run_rc"
  exit 1
fi
say "RATTLE PROOF OK"
