# Rattle smoke executable

`src/main.rs` is a small Rust-dialect Rattle binary that imports the
`wgpu_rattle` library and exercises the validation core on native arm64 macOS.
It is not part of the Cargo package; `scripts/compile-with-rattle.sh` compiles
it with the native stage-1 Rattle compiler from the arm64 macOS port.

The compiled binary targets x86-64 Linux (the stage-1 compiler's only code
generator), so it can be linked on macOS but must be run on x86-64 Linux or
under emulation. Exit code 0 means all checks passed.
