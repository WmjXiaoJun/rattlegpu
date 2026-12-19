# shellcheck shell=sh
# env.sh -- environment for the native arm64 macOS Rattle workflow.
#
# Usage (bash or zsh):
#   . scripts/rattle-arm64/env.sh
#   source scripts/rattle-arm64/env.sh
#
# Source-safe: no `exit`, no `set -e`, no work beyond exporting variables and
# prepending the optional GNU tool directories to PATH.  Works under bash 3.2
# (the macOS /bin/bash) and zsh.  If you source it from a plain POSIX sh, do so
# from the repository root or preset RATTLE_WGPU_ROOT.
#
# Everything can be overridden from the environment before sourcing; the
# values below are defaults only.  The pinned provenance values in this file
# are the source of truth for scripts/rattle-arm64/setup.sh and build.sh.

# --- locate this file (and therefore the repo root) without relying on cwd ---
_rattle_env_file=""
if [ -n "${BASH_SOURCE:-}" ]; then
  eval '_rattle_env_file="${BASH_SOURCE[0]}"'
elif [ -n "${ZSH_VERSION:-}" ]; then
  eval '_rattle_env_file="${(%):-%x}"'
else
  _rattle_env_file="${0:-}"
fi
_rattle_scripts_dir=""
if [ -n "$_rattle_env_file" ]; then
  _rattle_scripts_dir=$(CDPATH= cd -- "$(dirname -- "$_rattle_env_file")" 2>/dev/null && pwd -P) || true
fi
_rattle_repo_root=""
if [ -n "$_rattle_scripts_dir" ]; then
  _rattle_repo_root=$(CDPATH= cd -- "$_rattle_scripts_dir/../.." 2>/dev/null && pwd -P) || true
fi
if [ -z "$_rattle_repo_root" ] || [ ! -f "$_rattle_repo_root/scripts/rattle-arm64/env.sh" ]; then
  if [ -n "${RATTLE_WGPU_ROOT:-}" ]; then
    _rattle_repo_root="$RATTLE_WGPU_ROOT"
  else
    _rattle_repo_root="$PWD"
  fi
fi

# Workspace root of this repository (contains src/, tools/rattle-smoke/, docs/).
RATTLE_WGPU_ROOT="${RATTLE_WGPU_ROOT:-$_rattle_repo_root}"

# Root of the Rattle fork checkout that setup.sh prepares.  Override RATTLE_DIR
# to point at an existing checkout elsewhere.
RATTLE_DIR="${RATTLE_DIR:-$HOME/rattle}"
case "$RATTLE_DIR" in
  /*) ;;
  *) RATTLE_DIR="$PWD/$RATTLE_DIR" ;;
esac

# The Rattle module root inside the fork (the directory that contains library/).
RATTLE_WS="${RATTLE_WS:-$RATTLE_DIR/rattle}"
case "$RATTLE_WS" in
  /*) ;;
  *) RATTLE_WS="$PWD/$RATTLE_WS" ;;
esac

# Where setup.sh keeps the release assets and the stage1 compiler.
RATTLE_RELEASE_DIR="${RATTLE_RELEASE_DIR:-$RATTLE_DIR/release}"
RATTLE_BIN="${RATTLE_BIN:-$RATTLE_RELEASE_DIR/stage1-bootstrap-arm64-macos}"

# Working cache (library .rti/.rtc/.object, wgpu artifacts, logs, stamps).
RATTLE_LOCAL_DIR="${RATTLE_LOCAL_DIR:-$RATTLE_DIR/local}"

# Where build.sh copies the final artifacts and logs.
RATTLE_BUILD_DIR="${RATTLE_BUILD_DIR:-$RATTLE_WGPU_ROOT/build/rattle-arm64}"
case "$RATTLE_BUILD_DIR" in
  /*) ;;
  *) RATTLE_BUILD_DIR="$PWD/$RATTLE_BUILD_DIR" ;;
esac

# --- pinned provenance -------------------------------------------------------
# Fork checkout: punnerud/rattle, branch arm64-macos, pinned commit.
# 5926ed3 is the commit the working setup was verified at (2026-12-19).  The
# branch tip has since moved on; setup.sh always checks out this exact commit.
RATTLE_REPO_URL="${RATTLE_REPO_URL:-https://github.com/punnerud/rattle.git}"
RATTLE_BRANCH="${RATTLE_BRANCH:-arm64-macos}"
RATTLE_COMMIT="${RATTLE_COMMIT:-5926ed3a3bb267ddfe2b8cbf9dc4f3f7f21e37f2}"

# Prebuilt native arm64 stage1 compiler: GitHub release asset, not built here.
RATTLE_STAGE1_RELEASE_TAG="${RATTLE_STAGE1_RELEASE_TAG:-stage1-arm64-macos-2026-12-19}"
RATTLE_STAGE1_RELEASE_BASE_URL="${RATTLE_STAGE1_RELEASE_BASE_URL:-https://github.com/punnerud/rattle/releases/download/$RATTLE_STAGE1_RELEASE_TAG}"
RATTLE_STAGE1_BUILD_COMMIT="${RATTLE_STAGE1_BUILD_COMMIT:-6527661}"
RATTLE_STAGE1_SHA256="${RATTLE_STAGE1_SHA256:-6678f0efbea0835b3f699e78c5ce998bcb02e249efb67bd01d89b92a89fa3829}"
RATTLE_BOOTSTRAP_CRATES_SHA256="${RATTLE_BOOTSTRAP_CRATES_SHA256:-681da2848b0505544147e063b767a4d52ef32c787a168bd86cdf3e75dfa475af}"
RATTLE_SHA256SUMS_SHA256="${RATTLE_SHA256SUMS_SHA256:-fb4825e031010c7b2c0c94d4f259c32cef1ada0456989efcb879338a28da6967}"

# --- full Rattle (x86-64 Linux) for a real `--proved` verdict ----------------
# Official prebuilt full Rattle distribution from mikamika06/rattleup, release
# rattle-3237c1496: upstream Rattle 3237c1496bb7566637d2bacf51c67d8c984d4e56.
# It is x86-64 Linux, so prove.sh runs it (and its qemu wrapper) inside the
# arm64 Alpine Lima VM.  `--proved` runs bodies + theorem + verdict and gives a
# memory-safety verdict for the Rust-dialect crate (not AnTT functional
# contracts).  This is separate from the stage1 compile path.
RATTLE_FULL_RELEASE_TAG="${RATTLE_FULL_RELEASE_TAG:-rattle-3237c1496}"
RATTLE_FULL_RELEASE_BASE_URL="${RATTLE_FULL_RELEASE_BASE_URL:-https://github.com/mikamika06/rattleup/releases/download/$RATTLE_FULL_RELEASE_TAG}"
RATTLE_FULL_TARBALL="${RATTLE_FULL_TARBALL:-rattle-x86_64-linux.tar.zst}"
RATTLE_FULL_TARBALL_SHA256="${RATTLE_FULL_TARBALL_SHA256:-71fce15c5c67b74e81a5236d9e5d1a3018adb6ad7244cd82bafa6cd810b3d78f}"
RATTLE_FULL_TARBALL_SIZE="${RATTLE_FULL_TARBALL_SIZE:-924747905}"
RATTLE_FULL_BUILD_INFO_SHA256="${RATTLE_FULL_BUILD_INFO_SHA256:-2dedb23610167dd798b638566f07a31286d6fa912569f741a9b2b329dd8d3485}"
RATTLE_FULL_SHAFILE_SHA256="${RATTLE_FULL_SHAFILE_SHA256:-0e3a3497887a99b7131833d65ce18625994f60b05dd6443e9327095bc93a0a3f}"
RATTLE_FULL_UPSTREAM_COMMIT="${RATTLE_FULL_UPSTREAM_COMMIT:-3237c1496bb7566637d2bacf51c67d8c984d4e56}"
RATTLE_FULL_COMPILER_SHA256="${RATTLE_FULL_COMPILER_SHA256:-f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0}"
RATTLE_FULL_CHECKED_SHA256="${RATTLE_FULL_CHECKED_SHA256:-5e7eba556b6e8ea40790132df99c77328b25a58ea0beb02f2bbf1f9613d0f785}"

# Where the release tarball is kept, where it is extracted, and where the
# generated proof crate / proved ELF live.
RATTLE_FULL_RELEASE_DIR="${RATTLE_FULL_RELEASE_DIR:-$HOME/.local/rattle-linux}"
RATTLE_FULL_HOME="${RATTLE_FULL_HOME:-$RATTLE_LOCAL_DIR/full-rattle}"
RATTLE_PROOF_DIR="${RATTLE_PROOF_DIR:-$RATTLE_LOCAL_DIR/proof-wgpu}"
RATTLE_PROOF_THREADS="${RATTLE_PROOF_THREADS:-2}"

# Optional GNU tools (only needed for the full source bootstrap / x86-64
# upstream tooling; the stage1 release workflow does not use them).
RATTLE_GNU_DIR="${RATTLE_GNU_DIR:-$HOME/.local/mamba/rattle}"
RATTLE_MICROMAMBA="${RATTLE_MICROMAMBA:-$HOME/.local/bin/micromamba}"

export RATTLE_WGPU_ROOT RATTLE_DIR RATTLE_WS RATTLE_RELEASE_DIR RATTLE_BIN
export RATTLE_LOCAL_DIR RATTLE_BUILD_DIR
export RATTLE_REPO_URL RATTLE_BRANCH RATTLE_COMMIT
export RATTLE_STAGE1_RELEASE_TAG RATTLE_STAGE1_RELEASE_BASE_URL
export RATTLE_STAGE1_BUILD_COMMIT
export RATTLE_STAGE1_SHA256 RATTLE_BOOTSTRAP_CRATES_SHA256 RATTLE_SHA256SUMS_SHA256
export RATTLE_FULL_RELEASE_TAG RATTLE_FULL_RELEASE_BASE_URL RATTLE_FULL_TARBALL
export RATTLE_FULL_TARBALL_SHA256 RATTLE_FULL_TARBALL_SIZE
export RATTLE_FULL_BUILD_INFO_SHA256 RATTLE_FULL_SHAFILE_SHA256
export RATTLE_FULL_UPSTREAM_COMMIT RATTLE_FULL_COMPILER_SHA256 RATTLE_FULL_CHECKED_SHA256
export RATTLE_FULL_RELEASE_DIR RATTLE_FULL_HOME RATTLE_PROOF_DIR RATTLE_PROOF_THREADS
export RATTLE_GNU_DIR RATTLE_MICROMAMBA
if [ -n "${RATTLE_GNU_BIN:-}" ]; then export RATTLE_GNU_BIN; fi

# --- optional GNU tools on PATH ---------------------------------------------
# Prefer the micromamba env prepared by `setup.sh --with-gnu-tools`, then any
# Homebrew GNU coreutils/findutils/gawk/gnu-sed/grep, then Homebrew's bash.
# Directories that do not exist are skipped; already-present entries are not
# duplicated, so sourcing this file repeatedly is safe.
_rattle_add_path() {
  [ -d "$1" ] || return 0
  case ":$PATH:" in
    *":$1:"*) return 0 ;;
  esac
  PATH="$1:$PATH"
  return 0
}
if [ -n "${RATTLE_GNU_BIN:-}" ]; then
  _rattle_add_path "$RATTLE_GNU_BIN"
fi
_rattle_add_path "$RATTLE_GNU_DIR/bin"
_rattle_brew="${HOMEBREW_PREFIX:-/opt/homebrew}"
for _rattle_d in \
  "$_rattle_brew/opt/coreutils/libexec/gnubin" \
  "$_rattle_brew/opt/findutils/libexec/gnubin" \
  "$_rattle_brew/opt/gawk/libexec/gnubin" \
  "$_rattle_brew/opt/gnu-sed/libexec/gnubin" \
  "$_rattle_brew/opt/grep/libexec/gnubin" \
  "$_rattle_brew/bin"
do
  _rattle_add_path "$_rattle_d"
done
export PATH
unset -f _rattle_add_path
unset _rattle_env_file _rattle_scripts_dir _rattle_repo_root _rattle_brew _rattle_d
