#!/usr/bin/env bash
# setup.sh -- prepare the pinned Rattle fork checkout and the native arm64
# stage1 compiler used by scripts/rattle-arm64/build.sh.
#
#   scripts/rattle-arm64/setup.sh [--force] [--with-gnu-tools]
#
# Idempotent: an existing checkout and already-verified release assets are
# reused.  Nothing is deleted or reset: an existing checkout is moved to the
# pinned commit only if that succeeds without overwriting local changes.
# Network is needed only for pieces that are missing (or with --force).
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck source=env.sh
. "$SCRIPT_DIR/env.sh"
# shellcheck source=lib.sh
. "$SCRIPT_DIR/lib.sh"

usage() {
  cat <<'EOF'
usage: scripts/rattle-arm64/setup.sh [OPTIONS]

Ensure the pinned Rattle fork checkout (rattle/library) and the native arm64
stage1 compiler are ready.  See docs/local-rattle-arm64.md.

  --force             re-download the pinned release assets and re-run the
                      pinned checkout (does not discard local modifications)
  --with-gnu-tools    create the optional GNU tools environment with micromamba
                      if it is missing (bash, coreutils, findutils, gawk, sed,
                      grep); not needed for the stage1 release workflow
  -h, --help          show this help

Environment overrides:
  RATTLE_DIR          fork checkout (default: ~/rattle)
  RATTLE_GNU_DIR      optional GNU tools env (default: ~/.local/mamba/rattle)
  RATTLE_MICROMAMBA   micromamba binary (default: ~/.local/bin/micromamba)
EOF
}

FORCE=0
GNU_MODE=auto
while [ "$#" -gt 0 ]; do
  case "$1" in
    --force) FORCE=1 ;;
    --with-gnu-tools) GNU_MODE=install ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'error: unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

rattle_require_host

for _rattle_cmd in git curl; do
  if ! command -v "$_rattle_cmd" >/dev/null 2>&1; then
    rattle_die "required command not found: $_rattle_cmd"
  fi
done
unset _rattle_cmd

# ---------------------------------------------------------------------------
# Rattle fork checkout (blobless sparse clone of punnerud/rattle arm64-macos)
# ---------------------------------------------------------------------------

ensure_sparse_library() {
  # Only for sparse checkouts: make sure rattle/library is in the cone.
  if [ "$(git -C "$RATTLE_DIR" config --bool core.sparseCheckout 2>/dev/null || true)" = "true" ]; then
    local listed
    listed=$(git -C "$RATTLE_DIR" sparse-checkout list 2>/dev/null || true)
    case "$listed" in
      *rattle/library*) ;;
      *)
        rattle_say "  enabling sparse checkout of rattle/library"
        git -C "$RATTLE_DIR" sparse-checkout set rattle/library \
          || rattle_die "git sparse-checkout set rattle/library failed in $RATTLE_DIR"
        ;;
    esac
  fi
}

setup_checkout() {
  rattle_say "== Rattle checkout =="

  if [ -e "$RATTLE_DIR" ] && [ ! -d "$RATTLE_DIR" ]; then
    rattle_die "$RATTLE_DIR exists and is not a directory; set RATTLE_DIR to another path"
  fi

  if [ -d "$RATTLE_DIR/.git" ]; then
    rattle_say "  using existing checkout: $RATTLE_DIR"
  elif [ -d "$RATTLE_DIR" ] && [ -n "$(ls -A "$RATTLE_DIR" 2>/dev/null)" ]; then
    rattle_die "$RATTLE_DIR exists but is not a git checkout; move it aside or set RATTLE_DIR to another path"
  else
    # Clone into a temporary sibling and rename into place, so a failed clone
    # does not leave a half-written $RATTLE_DIR behind.
    local parent tmp had_dir
    parent=$(dirname -- "$RATTLE_DIR")
    mkdir -p "$parent"
    had_dir=0
    if [ -d "$RATTLE_DIR" ]; then had_dir=1; fi
    tmp=$(mktemp -d "$parent/.rattle-clone.XXXXXX")
    rattle_say "  cloning $RATTLE_REPO_URL"
    rattle_say "  (branch $RATTLE_BRANCH, blobless + sparse; one-time network fetch; retries 3x)"
    local attempt ok
    attempt=1
    ok=0
    while [ "$attempt" -le 3 ]; do
      if git clone --filter=blob:none --sparse --branch "$RATTLE_BRANCH" "$RATTLE_REPO_URL" "$tmp"; then
        ok=1
        break
      fi
      rattle_warn "git clone attempt $attempt/3 failed"
      case "$tmp" in
        "$parent"/.rattle-clone.*) rm -rf -- "$tmp" ;;
      esac
      if [ "$attempt" -lt 3 ]; then
        sleep 5
        tmp=$(mktemp -d "$parent/.rattle-clone.XXXXXX")
      fi
      attempt=$((attempt + 1))
    done
    if [ "$ok" != 1 ]; then
      rattle_die "git clone failed after 3 attempts; check network access (HTTPS_PROXY/HTTP_PROXY) and git >= 2.25"
    fi
    if [ "$had_dir" = 1 ]; then
      if ! rmdir "$RATTLE_DIR" 2>/dev/null; then
        rattle_warn "could not remove empty $RATTLE_DIR; leaving clone at $tmp"
        rattle_die "set RATTLE_DIR to a path that does not exist, or remove the empty directory"
      fi
    fi
    mv "$tmp" "$RATTLE_DIR"
  fi

  ensure_sparse_library

  # Make the pinned commit available locally.  A full (blobless) clone already
  # has it; an older shallow clone may need a fetch of the commit itself.
  if ! git -C "$RATTLE_DIR" cat-file -e "$RATTLE_COMMIT^{commit}" 2>/dev/null; then
    rattle_say "  fetching branch $RATTLE_BRANCH from origin"
    git -C "$RATTLE_DIR" fetch --filter=blob:none origin "$RATTLE_BRANCH" || true
  fi
  if ! git -C "$RATTLE_DIR" cat-file -e "$RATTLE_COMMIT^{commit}" 2>/dev/null; then
    rattle_say "  fetching pinned commit $RATTLE_COMMIT"
    git -C "$RATTLE_DIR" fetch --filter=blob:none origin "$RATTLE_COMMIT" \
      || rattle_die "could not fetch pinned commit $RATTLE_COMMIT from origin; check network access"
  fi

  local current
  current=$(git -C "$RATTLE_DIR" rev-parse HEAD 2>/dev/null || true)
  if [ "$current" != "$RATTLE_COMMIT" ]; then
    rattle_say "  checking out pinned commit $RATTLE_COMMIT (was ${current:-unknown}; branch tip may have moved)"
    if ! git -C "$RATTLE_DIR" checkout --detach "$RATTLE_COMMIT"; then
      rattle_die "could not check out $RATTLE_COMMIT; if tracked files are modified, commit/stash them or use a fresh RATTLE_DIR"
    fi
  fi

  # The sparse tree may not have been populated for this commit yet.
  if [ ! -f "$RATTLE_WS/library/core/src/lib.rt" ]; then
    ensure_sparse_library
    if [ ! -f "$RATTLE_WS/library/core/src/lib.rt" ]; then
      rattle_die "rattle/library is missing after checkout; run: git -C $RATTLE_DIR sparse-checkout set rattle/library"
    fi
  fi

  local missing="" crate
  for crate in core os access global alloc heap std; do
    [ -f "$RATTLE_WS/library/$crate/src/lib.rt" ] || missing="$missing $crate"
  done
  if [ -n "$missing" ]; then
    rattle_die "rattle/library is incomplete (missing:$missing); run: git -C $RATTLE_DIR sparse-checkout set rattle/library"
  fi

  local head origin
  head=$(git -C "$RATTLE_DIR" rev-parse HEAD)
  if [ "$head" != "$RATTLE_COMMIT" ]; then
    rattle_die "checkout is at $head, expected pinned commit $RATTLE_COMMIT"
  fi
  origin=$(git -C "$RATTLE_DIR" remote get-url origin 2>/dev/null || true)
  if [ "$origin" != "$RATTLE_REPO_URL" ]; then
    rattle_warn "origin is '$origin', expected '$RATTLE_REPO_URL' (continuing: pinned commit matches)"
  fi
  if [ "$(git -C "$RATTLE_DIR" status --porcelain --untracked-files=no | wc -l | tr -d ' ')" != "0" ]; then
    rattle_warn "checkout has modified tracked files; the pinned source tree may not match $RATTLE_COMMIT"
  fi

  rattle_say "  checkout: $head (pinned, branch $RATTLE_BRANCH)"
  rattle_say "  library:  $RATTLE_WS/library ($(du -sh "$RATTLE_WS/library" 2>/dev/null | awk '{print $1}'))"
}

# ---------------------------------------------------------------------------
# Prebuilt native arm64 stage1 compiler (GitHub release assets)
# ---------------------------------------------------------------------------

fetch_asset() {
  local name=$1 expected=$2 executable=${3:-0}
  local dest="$RATTLE_RELEASE_DIR/$name"
  local url="$RATTLE_STAGE1_RELEASE_BASE_URL/$name"
  local tmp="$dest.download.$$"
  local actual

  if [ "$FORCE" = 1 ] || [ ! -f "$dest" ]; then
    rattle_say "  downloading $name"
    if ! curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 -sS -o "$tmp" "$url"; then
      rm -f -- "$tmp" 2>/dev/null || true
      rattle_die "download failed: $url (set HTTPS_PROXY/HTTP_PROXY if the network needs a proxy)"
    fi
    actual=$(rattle_sha256_file "$tmp")
    if [ "$actual" != "$expected" ]; then
      rm -f -- "$tmp" 2>/dev/null || true
      rattle_die "SHA-256 mismatch for downloaded $name: expected $expected, got $actual"
    fi
    mv -- "$tmp" "$dest"
    rattle_say "  verified $name ($(rattle_human_bytes "$(rattle_bytes "$dest")"))"
  else
    if ! rattle_verify_sha256 "$dest" "$expected" "$name"; then
      rattle_die "existing $dest does not match the pinned SHA-256; re-run with --force to re-download it"
    fi
    rattle_say "  verified existing $name ($(rattle_human_bytes "$(rattle_bytes "$dest")"))"
  fi

  if [ "$executable" = 1 ]; then
    chmod +x "$dest"
  fi
}

setup_release() {
  rattle_say "== Stage1 compiler release =="
  mkdir -p "$RATTLE_RELEASE_DIR"

  fetch_asset "SHA256SUMS" "$RATTLE_SHA256SUMS_SHA256" 0
  fetch_asset "stage1-bootstrap.crates" "$RATTLE_BOOTSTRAP_CRATES_SHA256" 0
  fetch_asset "stage1-bootstrap-arm64-macos" "$RATTLE_STAGE1_SHA256" 1

  # Cross-check the release's own manifest against the files we just verified.
  if ! ( cd "$RATTLE_RELEASE_DIR" && shasum -a 256 -c SHA256SUMS >/dev/null 2>&1 ); then
    rattle_die "SHA256SUMS does not match the downloaded files in $RATTLE_RELEASE_DIR"
  fi

  if command -v file >/dev/null 2>&1; then
    local desc
    desc=$(file -b "$RATTLE_BIN")
    case "$desc" in
      *Mach-O*arm64*) ;;
      *) rattle_warn "unexpected stage1 file type: $desc" ;;
    esac
    rattle_say "  type:     $desc"
  fi

  rattle_say "  stage1:   $RATTLE_BIN"
  rattle_say "            sha256 $RATTLE_STAGE1_SHA256 (verified)"
  rattle_say "            $(rattle_bytes "$RATTLE_BIN") bytes; release $RATTLE_STAGE1_RELEASE_TAG"
  rattle_say "            built from fork commit $RATTLE_STAGE1_BUILD_COMMIT (unproved, emits x86-64 only)"
}

# ---------------------------------------------------------------------------
# Optional GNU tools env (micromamba); never required for the stage1 build.
# ---------------------------------------------------------------------------

setup_gnu_tools() {
  rattle_say "== GNU tools (optional; only for source bootstrap / x86-64 tooling) =="
  local g="$RATTLE_GNU_DIR"

  if [ -x "$g/bin/bash" ] && [ -x "$g/bin/sed" ] && [ -x "$g/bin/awk" ] && [ -x "$g/bin/find" ]; then
    rattle_say "  GNU tools environment present: $g"
    rattle_say "  $("$g/bin/bash" --version 2>/dev/null | head -n 1)"
    rattle_say "  $("$g/bin/sed" --version 2>/dev/null | head -n 1)"
    rattle_say "  env.sh prepends its bin/ when present; the stage1 build does not need it."
    return 0
  fi

  if [ "$GNU_MODE" != "install" ]; then
    rattle_say "  not found at $g (not needed for the stage1 release build)."
    rattle_say "  To prepare it for a future source bootstrap, re-run with: --with-gnu-tools"
    return 0
  fi

  mkdir -p "$(dirname -- "$RATTLE_GNU_DIR")" "$(dirname -- "$RATTLE_MICROMAMBA")"
  if [ ! -x "$RATTLE_MICROMAMBA" ]; then
    rattle_say "  micromamba not found; downloading it to $RATTLE_MICROMAMBA"
    local tmpdir
    tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/rattle-micromamba.XXXXXX")
    if ! curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 -sS \
      -o "$tmpdir/micromamba.tar.bz2" "https://micro.mamba.pm/api/micromamba/osx-arm64/latest"; then
      rattle_die "could not download micromamba (set HTTPS_PROXY/HTTP_PROXY if needed)"
    fi
    if ! tar -xjf "$tmpdir/micromamba.tar.bz2" -C "$tmpdir"; then
      rattle_die "could not unpack micromamba into $tmpdir"
    fi
    cp "$tmpdir/bin/micromamba" "$RATTLE_MICROMAMBA"
    chmod +x "$RATTLE_MICROMAMBA"
    case "$tmpdir" in
      "${TMPDIR:-/tmp}"/rattle-micromamba.*) rm -rf -- "$tmpdir" ;;
    esac
  fi

  rattle_say "  creating micromamba env $RATTLE_GNU_DIR (may take a few minutes)"
  if ! "$RATTLE_MICROMAMBA" create -y -p "$RATTLE_GNU_DIR" -c conda-forge \
    bash coreutils findutils gawk sed grep; then
    rattle_die "micromamba env creation failed"
  fi
  rattle_say "  created: $("$RATTLE_GNU_DIR/bin/bash" --version 2>/dev/null | head -n 1)"
}

setup_checkout
setup_release
setup_gnu_tools

rattle_say ""
rattle_say "== setup complete =="
rattle_say "  Rattle checkout: $RATTLE_DIR"
rattle_say "  pinned commit:   $RATTLE_COMMIT ($RATTLE_BRANCH)"
rattle_say "  stage1 compiler: $RATTLE_BIN"
rattle_say "  next:            $RATTLE_WGPU_ROOT/scripts/rattle-arm64/build.sh"
rattle_say "  (or in this shell: . $RATTLE_WGPU_ROOT/scripts/rattle-arm64/env.sh)"
