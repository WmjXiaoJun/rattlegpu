# Notices and provenance

This is an **unofficial** research port. It is not affiliated with or endorsed
by the wgpu maintainers or Anthropic.

## wgpu

The algorithms, constants, validation rules, type definitions and some test
vectors in this repository are derived from
[`gfx-rs/wgpu`](https://github.com/gfx-rs/wgpu) at commit
`cf742e1dc3c66830644fee5e7ce2b97712ecc64a` (trunk, 2026-12-18).

wgpu is dual-licensed under the MIT License and the Apache License 2.0. Copies
of those licenses are in [`LICENSE.MIT`](LICENSE.MIT) and
[`LICENSE.APACHE`](LICENSE.APACHE). The port keeps the same dual-license choice.

Upstream source files that were used as the specification are listed with
line references in [`docs/upstream-semantics.md`](docs/upstream-semantics.md).

## Rattle

The build configuration and Rust-dialect conventions follow
[`anthropics/rattle`](https://github.com/anthropics/rattle) at commit
`3237c1496bb7566637d2bacf51c67d8c984d4e56`. Rattle is Copyright 2026 Anthropic
PBC and licensed under the Apache License 2.0; a copy is in
[`LICENSE.RATTLE`](LICENSE.RATTLE). No Rattle compiler code is included in this
repository.

## Scope

This repository contains a host-independent validation slice only. It does not
contain wgpu's GPU backends, shader compiler, device/queue implementation,
window-system integration or any other executable graphics functionality.
