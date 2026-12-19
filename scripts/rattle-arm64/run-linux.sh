#!/usr/bin/env bash
# run-linux.sh -- run an x86-64 Rattle output (default: the smoke ELF) under
# qemu-x86_64 inside an arm64 Alpine Lima VM.
#
#   scripts/rattle-arm64/run-linux.sh [ELF]
#
# The stage 1 compiler emits x86-64 Linux code only, and this host is arm64
# macOS, so the ELF cannot run natively here.  This script checks that the
# Lima VM exists (and starts it if it is stopped), checks that qemu-x86_64 is
# installed in it, checks the ELF is visible inside the VM, and runs
#   limactl shell <vm> -- qemu-x86_64 <ELF>
# exiting with the ELF's exit code.
#
# This is a functional run under QEMU user-mode emulation -- NOT a Rattle
# verdict or proof.  See docs/local-rattle-arm64.md.
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck source=env.sh
. "$SCRIPT_DIR/env.sh"
# shellcheck source=lib.sh
. "$SCRIPT_DIR/lib.sh"

usage() {
  cat <<'EOF'
usage: scripts/rattle-arm64/run-linux.sh [OPTIONS] [ELF]

Run an x86-64 Linux ELF produced by the arm64 stage1 Rattle compiler inside
the arm64 Alpine Lima VM (default name: rattle-alpine) with qemu-x86_64.
With no ELF, runs build/rattle-arm64/wgpu_rattle_smoke.elf (falling back to
$RATTLE_DIR/local/wgpu/wgpu_rattle_smoke.elf).  The exit status is the ELF's.

Options:
  -h, --help    show this help

Environment overrides:
  RATTLE_LIMA_VM   Lima instance name (default: rattle-alpine)
  RATTLE_LIMACTL   path to limactl (default: `limactl` on PATH, then
                   ~/.local/lima/bin/limactl)

Prerequisites (one-time; the script prints the commands if they are missing):
  * lima 2.x (this session used the v2.3.1 Darwin-arm64 tarball in
    ~/.local/lima; `brew install lima` also works)
  * an arm64 Alpine VM created from template:alpine with the wgpu repo and the
    Rattle checkout mounted writable at the same paths
  * qemu-x86_64 installed in the VM:
      limactl shell rattle-alpine -- sudo apk add --no-cache qemu-x86_64

The ELF must be visible at the same path inside the VM (the recorded VM mounts
$RATTLE_WGPU_ROOT and $RATTLE_DIR writable).  This is a functional execution
only; it is not a proof and does not change the missing Rattle verdict.
EOF
}

ELF=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    -*) printf 'error: unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    *)
      if [ -n "$ELF" ]; then
        printf 'error: more than one ELF argument: %s\n' "$1" >&2
        usage >&2
        exit 2
      fi
      ELF=$1
      ;;
  esac
  shift
done

rattle_require_host

VM="${RATTLE_LIMA_VM:-rattle-alpine}"
LIMACTL="${RATTLE_LIMACTL:-}"
if [ -z "$LIMACTL" ]; then
  if command -v limactl >/dev/null 2>&1; then
    LIMACTL=$(command -v limactl)
  elif [ -x "$HOME/.local/lima/bin/limactl" ]; then
    LIMACTL="$HOME/.local/lima/bin/limactl"
  fi
fi

print_setup_instructions() {
  cat >&2 <<EOF

Set up the VM once on this arm64 Mac (Lima 2.x; this session used the
v2.3.1 Darwin-arm64 tarball unpacked into \$HOME/.local/lima):

  export PATH="\$HOME/.local/lima/bin:\$PATH"    # if limactl is not already on PATH
  limactl create --name $VM --tty=false --cpus=2 --memory=2 --disk=8 \\
    --mount="$RATTLE_WGPU_ROOT:w" --mount="$RATTLE_DIR:w" template:alpine
  limactl start $VM --tty=false
  limactl shell $VM -- sudo apk add --no-cache qemu-x86_64

Then re-run: $0
EOF
}

if [ -z "$LIMACTL" ] || [ ! -x "$LIMACTL" ]; then
  rattle_warn "limactl not found (looked on PATH and at \$HOME/.local/lima/bin/limactl)"
  print_setup_instructions
  rattle_die "Lima is not available; install Lima and create VM '$VM' (instructions above)"
fi

# --- resolve and sanity-check the ELF ---------------------------------------
if [ -z "$ELF" ]; then
  if [ -f "$RATTLE_BUILD_DIR/wgpu_rattle_smoke.elf" ]; then
    ELF="$RATTLE_BUILD_DIR/wgpu_rattle_smoke.elf"
  elif [ -f "$RATTLE_DIR/local/wgpu/wgpu_rattle_smoke.elf" ]; then
    ELF="$RATTLE_DIR/local/wgpu/wgpu_rattle_smoke.elf"
  else
    rattle_die "no smoke ELF found (looked in $RATTLE_BUILD_DIR and $RATTLE_DIR/local/wgpu); run scripts/rattle-arm64/build.sh first"
  fi
fi
case "$ELF" in
  /*) ;;
  *) ELF="$PWD/$ELF" ;;
esac
[ -f "$ELF" ] || rattle_die "ELF not found: $ELF (run scripts/rattle-arm64/build.sh first)"
if command -v file >/dev/null 2>&1; then
  _desc=$(file -b "$ELF")
  case "$_desc" in
    *ELF*x86-64*) ;;
    *) rattle_die "not an x86-64 ELF: $ELF ($_desc); run-linux.sh runs the stage1 x86-64 output under qemu-x86_64" ;;
  esac
  unset _desc
fi

# --- VM must exist (start it if stopped) ------------------------------------
if ! "$LIMACTL" list --json "$VM" >/dev/null 2>&1; then
  rattle_warn "Lima VM '$VM' not found"
  print_setup_instructions
  exit 2
fi

_vm_status=$("$LIMACTL" list --json "$VM" 2>/dev/null | grep -o '"status":"[^"]*"' | head -n 1 | cut -d'"' -f4 || true)
if [ "$_vm_status" != "Running" ]; then
  rattle_say "Lima VM '$VM' is ${_vm_status:-not running}; starting it ..."
  if ! "$LIMACTL" start "$VM" --tty=false; then
    rattle_warn "could not start Lima VM '$VM'"
    exit 2
  fi
  _vm_status=$("$LIMACTL" list --json "$VM" 2>/dev/null | grep -o '"status":"[^"]*"' | head -n 1 | cut -d'"' -f4 || true)
  if [ "$_vm_status" != "Running" ]; then
    rattle_warn "Lima VM '$VM' is still not running (status: ${_vm_status:-unknown})"
    exit 2
  fi
fi
unset _vm_status

# --- qemu-x86_64 must be installed in the VM --------------------------------
if ! "$LIMACTL" shell "$VM" -- sh -c 'command -v qemu-x86_64 >/dev/null 2>&1'; then
  rattle_warn "qemu-x86_64 is not installed in Lima VM '$VM'"
  cat >&2 <<EOF

Install it once inside the VM:
  $LIMACTL shell $VM -- sudo apk add --no-cache qemu-x86_64
EOF
  exit 2
fi

# --- the ELF must be visible at the same path inside the VM -----------------
if ! "$LIMACTL" shell "$VM" -- test -f "$ELF"; then
  rattle_warn "ELF not visible inside Lima VM '$VM': $ELF"
  cat >&2 <<EOF

The VM must mount the ELF's directory (at the same path). The recorded VM mounts
  $RATTLE_WGPU_ROOT  and  $RATTLE_DIR  writable.
Put the ELF under one of those directories, or mount its directory in the VM.
EOF
  exit 2
fi

# --- run it -----------------------------------------------------------------
rattle_say "== running x86-64 Rattle output via qemu-x86_64 in Lima VM '$VM' =="
rattle_say "  ELF:    $ELF ($(rattle_human_bytes "$(rattle_bytes "$ELF")"))"
rattle_say "  sha256: $(rattle_sha256_file "$ELF")"
rattle_say "  VM:     $("$LIMACTL" shell "$VM" -- sh -c 'uname -m; cat /etc/alpine-release' 2>/dev/null | tr '\n' ' ' | sed 's/ $//')"
rattle_say "  qemu:   $("$LIMACTL" shell "$VM" -- qemu-x86_64 --version 2>/dev/null | head -n 1)"
rattle_say ""

_rc=0
"$LIMACTL" shell "$VM" -- qemu-x86_64 "$ELF" || _rc=$?

if [ "$_rc" -eq 0 ]; then
  rattle_say "  exit code 0 (the program returned success)"
else
  rattle_say "  exit code $_rc"
fi
rattle_say "  note: this is a functional run under QEMU user-mode emulation, not a Rattle verdict/proof."
exit "$_rc"
