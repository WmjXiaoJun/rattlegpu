# shellcheck shell=bash
# lib.sh -- shared helpers for scripts/rattle-arm64/{setup,build}.sh.
#
# Source scripts/rattle-arm64/env.sh first.  Bash 3.2 compatible: the macOS
# /bin/bash is 3.2, and the shebang scripts must work before any GNU bash 5
# from the optional micromamba env is on PATH.

# Bump this whenever the command lines or the cache key layout in build.sh
# change; it is part of every cache fingerprint.
RATTLE_RECIPE_VERSION="1"

rattle_say() { printf '%s\n' "$*"; }
rattle_warn() { printf 'warning: %s\n' "$*" >&2; }
rattle_die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# This workflow is only meaningful on the host the stage1 release targets.
rattle_require_host() {
  local os arch
  os=$(uname -s)
  arch=$(uname -m)
  if [ "$os" != "Darwin" ] || [ "$arch" != "arm64" ]; then
    rattle_die "this workflow needs arm64 macOS (found $os/$arch); the stage1 compiler is an arm64 Mach-O binary"
  fi
}

rattle_iso_now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
rattle_epoch() { date '+%s'; }
rattle_macos_version() { sw_vers -productVersion 2>/dev/null || uname -r; }
rattle_cpu_name() { sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m; }

rattle_bytes() { wc -c < "$1" | tr -d ' '; }

rattle_human_bytes() {
  local n=$1
  awk -v n="$n" 'BEGIN {
    if (n >= 1073741824) printf "%.2f GiB", n / 1073741824;
    else if (n >= 1048576) printf "%.1f MiB", n / 1048576;
    else if (n >= 1024) printf "%.1f KiB", n / 1024;
    else printf "%d B", n;
  }'
}

# rattle_sha256_file FILE -> one lowercase hex digest on stdout.
# Prefers shasum (always present on macOS); falls back to sha256sum.
rattle_sha256_file() {
  local f=$1 out
  [ -f "$f" ] || rattle_die "cannot hash missing file: $f"
  if command -v shasum >/dev/null 2>&1; then
    out=$(shasum -a 256 "$f") || rattle_die "shasum failed: $f"
  elif command -v sha256sum >/dev/null 2>&1; then
    out=$(sha256sum "$f") || rattle_die "sha256sum failed: $f"
  else
    rattle_die "no SHA-256 tool found (need shasum or sha256sum)"
  fi
  printf '%s\n' "${out%% *}"
}

# rattle_sha256_stream -> hash whatever is on stdin.
rattle_sha256_stream() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum | awk '{print $1}'
  else
    rattle_die "no SHA-256 tool found (need shasum or sha256sum)"
  fi
}

# rattle_verify_sha256 FILE EXPECTED [LABEL]
# 0 on match; prints a warning and returns 1 on mismatch/missing file.
rattle_verify_sha256() {
  local f=$1 expected=$2 label=${3:-$1} actual
  if [ ! -f "$f" ]; then
    rattle_warn "$label: missing file $f"
    return 1
  fi
  actual=$(rattle_sha256_file "$f") || return 1
  if [ "$actual" = "$expected" ]; then
    return 0
  fi
  rattle_warn "$label: SHA-256 mismatch for $f"
  rattle_warn "  expected $expected"
  rattle_warn "  actual   $actual"
  return 1
}

# rattle_tree_hash DIR -> deterministic digest of a source tree.
# Covers regular files, symlink *target contents* (many library sources are
# symlinks into rattle/library/third_party) and the symlink target paths.
# `shasum FILE` follows symlinks, so a change in a target file changes the hash.
rattle_tree_hash() {
  local dir=$1 shacmd
  [ -d "$dir" ] || rattle_die "source directory not found: $dir"
  if command -v shasum >/dev/null 2>&1; then
    shacmd=shasum
  elif command -v sha256sum >/dev/null 2>&1; then
    shacmd=sha256sum
  else
    rattle_die "no SHA-256 tool found (need shasum or sha256sum)"
  fi
  (
    cd "$dir" || exit 1
    if [ "$shacmd" = "shasum" ]; then
      find . \( -type f -o -type l \) -exec shasum -a 256 {} + | LC_ALL=C sort
    else
      find . \( -type f -o -type l \) -exec sha256sum {} + | LC_ALL=C sort
    fi
    find . -type l -exec sh -c 'for l do printf "link %s -> %s\n" "$l" "$(readlink "$l")"; done' sh {} +
  ) | rattle_sha256_stream
}
