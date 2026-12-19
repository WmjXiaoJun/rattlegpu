# wgpu-rattle

**用 [Anthropic Rattle](https://github.com/anthropics/rattle) 重写开源
[wgpu](https://github.com/gfx-rs/wgpu) 的第一阶段：把与 GPU 无关的 WebGPU
验证核心移植到 Rattle。**

> **这不是 wgpu 的完整替代品。** 它没有设备、队列、WGSL 编译器、交换链或任何
> GPU 后端，也不是 drop-in API。它是一块可独立验证、可差分测试的纵向切片，
> 以及一份可执行的后续移植路线图。完整说明见
> [`docs/porting-roadmap.md`](docs/porting-roadmap.md)。

**当前可执行状态：** `cargo test --locked` 共 **147 个测试通过，0 失败**；
其中 `tests/format_oracle.rs` 与 `tests/copy_oracle.rs` 对 crates.io
`wgpu-types` 31.0.1 做了上百万次差分比较，`tests/validation_oracle.rs` 用独立
oracle 对纹理/缓冲区/绑定规则做了黄金用例、边界与抽样矩阵测试，且独立审计
[`docs/conformance-review.md`](docs/conformance-review.md) 未发现未解决的高危
一致性缺陷。**Rattle 编译器尚未在本机实际运行**：它只支持 x86-64 Linux，且
启动自举成本很高；因此以上只是 Cargo 可执行证据，不是 Rattle 判决。

## 中文摘要

- **移植了什么**：`wgpu-types` / `wgpu-core` 中纯 CPU、无驱动依赖的验证层：
  `Extent3d` 几何与 mip 规则、全部 118 个 `TextureFormat` 取值、
  真实 `Limits` 的 61 个字段及 WebGPU 默认值、纹理描述符验证、
  缓冲区描述符验证、uniform/storage buffer binding 验证、以及
  buffer↔texture 拷贝的 WebGPU “validating linear texture data” 算法。
- **为什么是这一块**：Rattle 目前只支持 x86-64 Linux，没有已证明的 FFI，
  没有包管理器 / proc macro，标准库也不完整；wgpu 的 GPU 后端、naga 和
  async 设备状态机都不可能一次重写。验证层是进入 FFI 前的最后一道纯逻辑
  安全边界，最适合 Rattle，也能先用差分测试严格对齐上游语义。
- **用了哪些 Rattle**：`src/*.rs` 按 Rattle Rust 方言编写（普通 `.rs` 即
  Rust dialect），由 Rattle 的借用检查 / MIR 安全判定覆盖内存安全；源码不含
  `unsafe`、FFI、线程或 proc macro。`BUILD.bazel` 提供 `wgpu_rattle` 与
  `wgpu_rattle_test` 目标。Cargo 仅作差分测试影子工程，Rattle 不依赖它。
- **验证到了什么**：本机是 macOS arm64，而上游 Rattle 只支持 x86-64 Linux，
  启动自举需 4–6 小时 / 32 GiB 内存，因此**本轮没有实际运行 Rattle 编译器**。
  可执行验证由 Cargo 完成：用 crates.io `wgpu-types` 31.0.1 对格式元数据和
  拷贝布局做穷举/矩阵差分，并对纹理、缓冲区、绑定规则做黄金用例与边界测试。
- **尚未做到**：AnTT 功能正确性证明（证明义务见
  [`docs/verification-plan.md`](docs/verification-plan.md)）、Rattle 编译器
  实跑、完整 `wgpu-types` / `naga` / `wgpu-core` / `wgpu-hal` / GPU 后端。

## What is in this repo

| Path | Contents |
|---|---|
| [`src/extent.rs`](src/extent.rs) | `Extent3d`, `TextureDimension`, `TextureViewDimension`; `max_mips`, `mip_level_size`, `physical_size` |
| [`src/format.rs`](src/format.rs) | `TextureFormat` (76 non-ASTC variants + 42 ASTC combinations), `TextureAspect`, block/aspect/sRGB/footprint metadata, `required_features()` |
| [`src/limits.rs`](src/limits.rs) | all 61 `Limits` fields and `Limits::defaults()` matching WebGPU / `wgpu-types` |
| [`src/flags.rs`](src/flags.rs) | manual bitflags for texture/buffer usages, format feature flags, feature and downlevel subsets |
| [`src/texture.rs`](src/texture.rs) | `validate_texture_descriptor`, `validate_texture_dimension_size`, texture error types |
| [`src/buffer.rs`](src/buffer.rs) | `validate_buffer_descriptor`, `padded_buffer_size`, buffer error types |
| [`src/binding.rs`](src/binding.rs) | `validate_buffer_binding`, offset/range/size/alignment checks |
| [`src/copy.rs`](src/copy.rs) | `get_buffer_texture_copy_info`, `validate_linear_texture_data`, copy source/destination format guards |
| [`src/tests.rs`](src/tests.rs) | oracle-free tests compiled by both Cargo and Rattle |
| [`tests/`](tests) | Cargo differential oracle: exhaustive metadata/copy comparisons against `wgpu-types` 31.0.1 plus validation tests |
| [`BUILD.bazel`](BUILD.bazel), [`MODULE.bazel`](MODULE.bazel), [`.bazelversion`](.bazelversion) | Rattle/Bazel integration |
| [`scripts/check-rattle.sh`](scripts/check-rattle.sh) | preflight + Rattle test entry point for an x86-64 Linux host |
| [`docs/upstream-semantics.md`](docs/upstream-semantics.md) | rule-by-rule upstream specification with pinned source line references |
| [`docs/upstream-test-vectors.md`](docs/upstream-test-vectors.md) | literal vectors extracted/derived from upstream tests |
| [`docs/rattle-port-guide.md`](docs/rattle-port-guide.md) | Rattle Rust-dialect rules, build procedure, limitations and red flags |
| [`docs/verification-plan.md`](docs/verification-plan.md) | safety vs. functional verification boundary, formal model and AnTT proof obligations |
| [`docs/porting-roadmap.md`](docs/porting-roadmap.md) | honest feasibility analysis and phased plan for the rest of wgpu |
| [`docs/conformance-review.md`](docs/conformance-review.md) | independent rule-by-rule audit and Rattle compatibility findings |

## Run the tests

The shadow suite needs Rust 1.88+ only for Cargo. Rattle itself is **not**
required for this check.

```sh
cargo test
```

The integration suite downloads `wgpu-types = "31.0.1"` as a dev-dependency
and uses it as an oracle. The crate's own `[dependencies]` is empty.

To build/verify with Rattle, follow [`docs/rattle-port-guide.md`](docs/rattle-port-guide.md).
In short, on an x86-64 Linux host with a sibling Rattle checkout at `../rattle`
and a bootstrapped `../rattle/rattle/build/rattle`:

```sh
./scripts/check-rattle.sh
# or, after sourcing the environment described in the guide:
bazel build //:wgpu_rattle
bazel test //:wgpu_rattle_test
```

Upstream Rattle needs x86-64 Linux with AVX2, 16 GiB RAM to run programs and
32 GiB to bootstrap; bootstrapping takes 4–6 hours. See the Rattle repository's
own README before starting.

## What "rewritten in Rattle" means here — and what it does not

**It does mean:**

* The core validation source is Rust-dialect Rattle: one crate, `.rs` root,
  no contracts, no `unsafe`, no FFI, no threads, no proc macros.
* Under Rattle, the crate would receive the dialect's memory-safety verdict:
  checked arithmetic, bounds and borrows are enforced by the compiler and its
  MIR program logic. The Rust-dialect rules and source-level caveats are in
  [`docs/rattle-port-guide.md`](docs/rattle-port-guide.md).
* The algorithms, constants, error categories and check order are ported from
  pinned upstream source (`cf742e1dc3c66830644fee5e7ce2b97712ecc64a`) and
  backed by exhaustive/deterministic tests.

**It does not mean:**

* **It is not yet checked by the Rattle compiler in this workspace.** The
  available host is arm64 macOS; upstream Rattle requires x86-64 Linux and a
  long bootstrap. Everything reported as passing below was run with Cargo/rustc
  against the same source. No Rattle verdict is claimed.
* **No AnTT functional proofs are checked.** The port uses the Rust dialect,
  which gives memory safety but not `ensures` theorems. The formal model and
  proof obligations are written down in
  [`docs/verification-plan.md`](docs/verification-plan.md); proof files are not
  included because they could not be machine-checked here.
* **It is not a complete wgpu.** See the roadmap for what remains: `naga`,
  command/pipeline validation, resource tracking, async device/queue, and the
  GPU backends/FFI. A full rewrite is a multi-phase program, and today's Rattle
  cannot target Metal, DX12 or WebGPU at all.

## Scope boundaries worth knowing

* Adapter-dependent facts are explicit inputs, not proved: `Limits`,
  `Features`, `DownlevelFlags` and `TextureFormatFeatures` are supplied in a
  validation context. The port does not query a GPU.
* Labels and device/error-scope plumbing are omitted because they do not affect
  validation; view formats are a separate slice argument so descriptors need no
  lifetime.
* `Features` and `DownlevelFlags` are semantic subsets with port-local bit
  positions. Usage flags and format feature flags keep upstream bit values.
* Two reachable upstream panics in the copy helpers are totalized into explicit
  errors (`UnsupportedFormatAspect` / `InvalidFormatAspect`, and
  `InvalidBlockDimensions`); valid-input results match upstream.
* Error payloads are adapted to the port's types (no resource identifiers or
  `Vec<u32>` sample lists). Variant names and precedence follow upstream.

## Provenance and license

Algorithms and test vectors are derived from `gfx-rs/wgpu` at commit
`cf742e1dc3c66830644fee5e7ce2b97712ecc64a`; Rattle build conventions follow
`anthropics/rattle` at `3237c1496bb7566637d2bacf51c67d8c984d4e56`. See
[`NOTICE.md`](NOTICE.md) and the license files. The port is dual-licensed
MIT OR Apache-2.0. This is an unofficial research port, not affiliated with or
endorsed by the wgpu maintainers or Anthropic.
