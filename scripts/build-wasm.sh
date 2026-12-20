#!/usr/bin/env bash
# Copyright the wgpu_rattle authors.
#
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Build the real WebAssembly compiler behind docs/wgsl-lab.html.
#
#   scripts/build-wasm.sh            build release wasm, copy to docs/rattle_core.wasm
#   scripts/build-wasm.sh --check    build only, do not touch docs/rattle_core.wasm
#   scripts/build-wasm.sh --help
#
# What it does
# ------------
#   1. cargo build --lib --release --target wasm32-unknown-unknown for
#      tools/rattle-wasm. That crate is a cdylib with a path dependency on the
#      root wgpu-rattle library and plain extern "C" exports (alloc / dealloc /
#      compile / result_len / free_result) — no wasm-bindgen, no JS mirror.
#   2. Copies the resulting wasm to docs/rattle_core.wasm and prints its size,
#      SHA-256, and the export list.
#
# Notes
# -----
#   * The wasm target must be installed: `rustup target add wasm32-unknown-unknown`.
#   * RUSTFLAGS adds `-A arithmetic_overflow`. On wasm32, usize is 32 bits, so
#     the root crate's guarded `if value > u32::MAX as usize { value >> 32 }`
#     helpers (src/wgsl_semantics.rs, src/naga_validate.rs) have a shift by 32
#     in a branch that is dead on 32-bit targets. rustc's release-mode
#     arithmetic_overflow lint rejects that shift; allowing the lint is safe
#     because the branch is unreachable when usize is 32 bits. The root source
#     is deliberately left untouched.
#   * Requires cargo 1.88+ (Rust 2024, `#[unsafe(no_mangle)]`) and bash.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOL_DIR="${ROOT}/tools/rattle-wasm"
OUT="${ROOT}/docs/rattle_core.wasm"
TARGET="wasm32-unknown-unknown"
WASM="${TOOL_DIR}/target/${TARGET}/release/rattle_wasm.wasm"
MODE="copy"

usage() {
  sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

for arg in "$@"; do
  case "${arg}" in
    --help|-h) usage; exit 0 ;;
    --check) MODE="check" ;;
    *)
      echo "build-wasm: unknown argument: ${arg}" >&2
      echo "usage: scripts/build-wasm.sh [--check]" >&2
      exit 2
      ;;
  esac
done

# rustup/cargo are not always on a non-login shell's PATH (notably in CI and
# agent sessions); prefer the user's cargo bin dir when it exists.
if ! command -v cargo >/dev/null 2>&1 && [ -x "${HOME}/.cargo/bin/cargo" ]; then
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "build-wasm: cargo not found (install Rust 1.88+ or add ~/.cargo/bin to PATH)" >&2
  exit 127
fi

if command -v rustup >/dev/null 2>&1; then
  if ! rustup target list --installed 2>/dev/null | grep -qx "${TARGET}"; then
    echo "build-wasm: ${TARGET} is not installed; run: rustup target add ${TARGET}" >&2
    exit 1
  fi
fi

echo "==> building tools/rattle-wasm (${TARGET}, release, opt-level=z, LTO, strip)"
echo "    wgpu-rattle version: $(cat "${ROOT}/VERSION" 2>/dev/null || echo unknown)"

# See the note above: on 32-bit wasm the guarded >> 32 helpers are dead code,
# but release rustc still lints the shift as arithmetic_overflow in the
# dependency. Allow only that lint.
export RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-A arithmetic_overflow"

cargo build \
  --manifest-path "${TOOL_DIR}/Cargo.toml" \
  --lib \
  --release \
  --target "${TARGET}"

if [ ! -f "${WASM}" ]; then
  echo "build-wasm: expected artifact missing: ${WASM}" >&2
  exit 1
fi

# Verify the wasm header and that every export the page calls is present.
python3 - "${WASM}" <<'PY'
import struct
import sys

path = sys.argv[1]
data = open(path, "rb").read()
if data[:8] != b"\x00asm\x01\x00\x00\x00":
    sys.exit(f"build-wasm: {path} is not a wasm 1.0 binary")

def uleb(buf, i):
    value = 0
    shift = 0
    while True:
        byte = buf[i]
        i += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, i
        shift += 7

i = 8
exports = []
while i < len(data):
    section = data[i]
    i += 1
    size, i = uleb(data, i)
    end = i + size
    if section == 7:  # export section
        count, j = uleb(data, i)
        for _ in range(count):
            n, j = uleb(data, j)
            name = data[j:j + n].decode("utf-8")
            j += n
            kind = data[j]
            j += 1
            _index, j = uleb(data, j)
            exports.append((name, kind))
    i = end

wanted = ["alloc", "dealloc", "compile", "result_len", "free_result"]
names = {name for name, _kind in exports}
missing = [name for name in wanted if name not in names]
print("    exports: " + ", ".join(sorted(names)))
if missing:
    sys.exit("build-wasm: missing exports: " + ", ".join(missing))
print("    export check: OK (" + ", ".join(wanted) + ")")
PY

SIZE="$(wc -c < "${WASM}" | tr -d ' ')"
HASH="$(shasum -a 256 "${WASM}" | awk '{print $1}')"

if [ "${MODE}" = "copy" ]; then
  mkdir -p "$(dirname "${OUT}")"
  cp "${WASM}" "${OUT}.tmp"
  mv "${OUT}.tmp" "${OUT}"
  echo "==> wrote docs/rattle_core.wasm"
fi

echo "    bytes:  ${SIZE}"
echo "    sha256: ${HASH}"
if [ "${MODE}" = "copy" ]; then
  echo "==> done: ${OUT}"
else
  echo "==> done (--check: docs/rattle_core.wasm not modified)"
fi
