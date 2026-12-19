# RattleGPU

> **wgpu, rewritten in Rattle — from the parser-safe validation core to a proved executable.**

**[▶ Live demo](https://wmjxiaojun.github.io/rattlegpu/)** · **[GitHub](https://github.com/WmjXiaoJun/rattlegpu)** · `cargo run --example demo`

**简体中文：[README.zh-CN.md](README.zh-CN.md)** — 完整中文说明（项目是什么、23 个模块、1188 个测试、Rattle `--proved` 证据、Demo、快速开始与边界）。

[![RattleGPU — hero, live Render Lab and Validation Lab](docs/screenshot.png)](https://wmjxiaojun.github.io/rattlegpu/)

**用 [Anthropic Rattle](https://github.com/anthropics/rattle) 重写开源
[wgpu](https://github.com/gfx-rs/wgpu) 的第一阶段：把与 GPU 无关的 WebGPU
验证核心移植到 Rattle。**

> **这不是 wgpu 的完整替代品。** 它没有设备、队列、WGSL 编译器、交换链或任何
> GPU 后端，也不是 drop-in API。它是一块可独立验证、可差分测试的纵向切片，
> 以及一份可执行的后续移植路线图。完整说明见
> [`docs/porting-roadmap.md`](docs/porting-roadmap.md)。

**当前可执行状态（2026-12-20）：**

- `cargo test --locked` 共 **1188 个测试通过，0 失败**（另有 3 个 ignored
  doc-test）：格式/拷贝布局对 crates.io `wgpu-types` 31.0.1 的上百万次差分、
  独立 oracle 的黄金/边界/抽样测试，以及 texture view、vertex layout、
  bind-group counts/arrays/acceleration/external、copy commands、pipeline
  state、render-pass、bind-group resource、format feature tables，以及最新的
  pipeline-layout、query、command-state 与 attachment-overlap 测试。
- **本机 arm64 macOS 上已经实际运行 Rattle**：[`scripts/rattle-arm64/`](scripts/rattle-arm64)
  使用 `punnerud/rattle` 的 `arm64-macos` stage 1 编译器原生编译了 `src/`
  （含 `--tests` bodies）与 smoke 程序；生成的 x86-64 Linux ELF 在 Alpine
  arm64 VM 的 `qemu-x86_64` 下退出码为 0。
- **已经取得 Rattle 的 `--proved` verdict**：用官方预编译 Linux 版 full Rattle
  （`rattle-3237c1496`）对 `src/*.rs` + smoke main 组成的单 crate proof bundle
  运行 `rattle-run --proved`。phase-3 的最新一轮 **400 秒**成功，产出
  **383 480 字节**的 proved ELF（SHA-256 `e916271e…`），在 qemu 下退出码为 0；
  smoke 已覆盖最新 bind-group/copy-command/pipeline 以及 pass、
  bind-group-resource、format-features 验证入口。
  **这是 Rust 方言的内存安全 verdict**（测试源码不在 proof bundle 内），
  不是 AnTT 功能契约证明，也不是完整 wgpu 的证明。
- **Demo**：[在线 Validation Lab + 3D Render Lab](https://wmjxiaojun.github.io/rattlegpu/)
  与 `cargo run --example demo`（16 个场景，8 accept / 8 reject）。Render Lab
  用 WebGPU（无则 WebGL2→Canvas 2D）实时渲染 24 切面晶体，详见
  [`docs/demo.md`](docs/demo.md)。页面由 GitHub Pages 从 `docs/` 发布。
- 证据、SHA-256、命令与限制见
  [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md)；独立复核见
  [`docs/phase1-review.md`](docs/phase1-review.md)、
  [`docs/phase1-batch2-review.md`](docs/phase1-batch2-review.md)、
  [`docs/phase1-final-review.md`](docs/phase1-final-review.md)、
  [`docs/phase2-review.md`](docs/phase2-review.md) 与
  [`docs/phase3-review.md`](docs/phase3-review.md)。

## 中文摘要

- **移植了什么**：`wgpu-types` / `wgpu-core` 中纯 CPU、无驱动依赖的验证层：
  `Extent3d` 几何与 mip 规则、全部 118 个 `TextureFormat` 取值、
  真实 `Limits` 的 61 个字段及 WebGPU 默认值、纹理描述符验证、
  缓冲区描述符验证、uniform/storage buffer binding 验证、
  buffer↔texture 拷贝的 WebGPU “validating linear texture data” 算法；
  phase 1 又加入了 `Limits` 比较/裁剪运算、`validate_texture_copy_range`
  与 sampler 描述符验证；batch 2 继续加入 texture view 创建验证、全部 46
  种 `VertexFormat` 与 vertex-buffer layout 验证、bind-group layout entry
  与 dynamic-offset 验证；最终 batch 补齐 bind-group counts/arrays/
  acceleration/external、四条 copy command 的整体验证，以及 primitive/
  multisample/color/depth-stencil 的 render-pipeline state 验证；下一批
  继续补齐 render-pass attachment 验证、bind-group resource entry 验证、
  格式 `sample_type` / `guaranteed_format_features` 表，以及最新的
  pipeline-layout、query set/timestamp/query resolve、command-state
  （vertex/index/indirect draw/dispatch）与 attachment-overlap 验证。
- **为什么是这一块**：Rattle 目前只支持 x86-64 Linux，没有已证明的 FFI，
  没有包管理器 / proc macro，标准库也不完整；wgpu 的 GPU 后端、naga 和
  async 设备状态机都不可能一次重写。验证层是进入 FFI 前的最后一道纯逻辑
  安全边界，最适合 Rattle，也能先用差分测试严格对齐上游语义。
- **用了哪些 Rattle**：`src/*.rs` 按 Rattle Rust 方言编写（普通 `.rs` 即
  Rust dialect），由 Rattle 的借用检查 / MIR 安全判定覆盖内存安全；源码不含
  `unsafe`、FFI、线程或 proc macro。`BUILD.bazel` 提供 `wgpu_rattle` 与
  `wgpu_rattle_test` 目标。Cargo 仅作差分测试影子工程，Rattle 不依赖它。
- **验证到了什么**：本机 arm64 macOS 上已用 `arm64-macos` fork 的 stage 1
  实际编译，并用官方 full Rattle 跑通 `rattle-run --proved`（Rust 方言
  内存安全 verdict；最新一轮数字见本地工具链文档）；
  Cargo 现有 1188 个测试，包括对 `wgpu-types` 31.0.1 的差分和独立 oracle。
  所有证据、命令与限制见
  [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md)。
- **尚未做到**：AnTT 功能正确性契约证明（目前只有 Rust 方言的安全 verdict
  和 Cargo 测试；证明义务见
  [`docs/verification-plan.md`](docs/verification-plan.md)）、完整
  `wgpu-types` / `naga` / `wgpu-core` / `wgpu-hal` / GPU 后端。

## What is in this repo

| Path | Contents |
|---|---|
| [`src/extent.rs`](src/extent.rs) | `Extent3d`, `TextureDimension`, `TextureViewDimension`; `max_mips`, `mip_level_size`, `physical_size` |
| [`src/format.rs`](src/format.rs) | `TextureFormat` (76 non-ASTC variants + 42 ASTC combinations), `TextureAspect`, block/aspect/sRGB/footprint metadata, `required_features()` |
| [`src/limits.rs`](src/limits.rs) | all 61 `Limits` fields, WebGPU defaults, phase-1 defaults/clamp/compare/zero operations |
| [`src/flags.rs`](src/flags.rs) | manual bitflags for texture/buffer usages, format feature flags, feature and downlevel subsets |
| [`src/texture.rs`](src/texture.rs) | `validate_texture_descriptor`, `validate_texture_dimension_size`, texture error types |
| [`src/buffer.rs`](src/buffer.rs) | `validate_buffer_descriptor`, `padded_buffer_size`, buffer error types |
| [`src/binding.rs`](src/binding.rs) | `validate_buffer_binding`, offset/range/size/alignment checks |
| [`src/copy.rs`](src/copy.rs) | copy layout/linear-data validation, copy format guards, phase-1 `validate_texture_copy_range` |
| [`src/origin.rs`](src/origin.rs) | `Origin2d/3d`, copy extent/base/selector geometry, total `plane_size` |
| [`src/sampler.rs`](src/sampler.rs) | sampler descriptor validation and effective anisotropy clamp |
| [`src/view.rs`](src/view.rs) | `TextureViewDescriptor`, defaults resolution, aspect/format/layer/mip/renderability validation |
| [`src/vertex.rs`](src/vertex.rs) | 46 `VertexFormat`s, vertex attributes/buffer layouts, stride/alignment/limit/duplicate validation |
| [`src/bind_group.rs`](src/bind_group.rs) | `ShaderStages`, full `BindingType` (incl. acceleration/external), entry validation, count/array validator, ascending binding order, dynamic offsets |
| [`src/copy_command.rs`](src/copy_command.rs) | full buffer↔buffer, buffer↔texture and texture↔texture copy-command validation incl. usages, alignment, depth-stencil, overlap |
| [`src/pipeline.rs`](src/pipeline.rs) | primitive, multisample, color-target compatibility/blending and depth-stencil state validation |
| [`src/pass.rs`](src/pass.rs) | render-pass attachment validation: formats, sample counts/extents, resolve targets, load/store, depth-stencil, multiview |
| [`src/bind_group_resource.rs`](src/bind_group_resource.rs) | bind-group resource entries vs layout declarations, buffers/samplers/textures/arrays, dynamic binding data |
| [`src/format_features.rs`](src/format_features.rs) | `sample_type` and `guaranteed_format_features` tables (port-local toggles for missing feature bits) |
| [`src/pipeline_layout.rs`](src/pipeline_layout.rs) | pipeline-layout validation: group count, immediate size/feature/alignment, merged bind-group counts |
| [`src/query.rs`](src/query.rs) | query sets, query use/index/type checks, pass timestamp writes, query resolve |
| [`src/command.rs`](src/command.rs) | vertex/index buffer state, draw/draw-indexed, indirect draw count, dispatch and indirect dispatch |
| [`src/attachment_overlap.rs`](src/attachment_overlap.rs) | subresource-overlap helper for color/resolve (and port-extended depth) attachments with caller-supplied texture identity |
| [`src/tests.rs`](src/tests.rs) | oracle-free tests compiled by both Cargo and Rattle |
| [`tests/`](tests) | Cargo differential oracle: exhaustive metadata/copy comparisons against `wgpu-types` 31.0.1 plus validation tests |
| [`BUILD.bazel`](BUILD.bazel), [`MODULE.bazel`](MODULE.bazel), [`.bazelversion`](.bazelversion) | Rattle/Bazel integration |
| [`scripts/check-rattle.sh`](scripts/check-rattle.sh) | preflight + Rattle test entry point for an x86-64 Linux host |
| [`scripts/rattle-arm64/`](scripts/rattle-arm64) | reproducible **native arm64 macOS** Rattle setup/compile/prove/run-linux workflow |
| [`tools/rattle-smoke/`](tools/rattle-smoke) | Rattle-compiled smoke executable over the validation core |
| [`docs/upstream-semantics.md`](docs/upstream-semantics.md) | rule-by-rule upstream specification with pinned source line references |
| [`docs/upstream-test-vectors.md`](docs/upstream-test-vectors.md) | literal vectors extracted/derived from upstream tests |
| [`docs/rattle-port-guide.md`](docs/rattle-port-guide.md) | Rattle Rust-dialect rules, build procedure, limitations and red flags |
| [`docs/verification-plan.md`](docs/verification-plan.md) | safety vs. functional verification boundary, formal model and AnTT proof obligations |
| [`docs/porting-roadmap.md`](docs/porting-roadmap.md) | honest feasibility analysis and phased plan for the rest of wgpu |
| [`docs/conformance-review.md`](docs/conformance-review.md) | independent phase-0 rule-by-rule audit and Rattle compatibility findings |
| [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md) | local arm64 Rattle toolchain: provenance, compile/prove results, qemu run, limits |
| [`docs/phase1-review.md`](docs/phase1-review.md) | independent phase-1 audit of limits ops, copy range, sampler + Rattle proof evidence |
| [`docs/phase1-batch2-review.md`](docs/phase1-batch2-review.md) | independent batch-2 audit: texture view, vertex layout, bind-group/dynamic offsets, fresh proof evidence |
| [`docs/phase1-final-review.md`](docs/phase1-final-review.md) | independent final-batch audit: bind counts/accel/external, copy commands, pipeline state, demo |
| [`docs/phase2-review.md`](docs/phase2-review.md) | independent review of the next validation batch, Render Lab and Chinese README |
| [`docs/phase3-review.md`](docs/phase3-review.md) | independent review of the phase-3 batch: pipeline layout, query, command state, attachment overlap |
| [`examples/demo.rs`](examples/demo.rs), [`docs/index.html`](docs/index.html), [`docs/scene.js`](docs/scene.js), [`docs/demo.md`](docs/demo.md) | CLI + browser Validation Lab + live WebGPU/WebGL2 3D Render Lab and demo guide |
| [`README.zh-CN.md`](README.zh-CN.md) | 完整中文说明（项目、验证、Demo、证据与边界） |

## Run the tests

The shadow suite needs Rust 1.88+ only for Cargo. Rattle itself is **not**
required for this check.

```sh
cargo test
```

The integration suite downloads `wgpu-types = "31.0.1"` as a dev-dependency
and uses it as an oracle. The crate's own `[dependencies]` is empty.

### Demo

```sh
cargo run --example demo          # 16-scenario validation report (8 accept / 8 reject)
cargo run --example demo -- --json
```

The offline browser **Validation Lab** lives at
**https://wmjxiaojun.github.io/rattlegpu/** (GitHub Pages, source in
[`docs/`](docs/)). It includes a live texture-descriptor validator, a copy
layout calculator and a 61-field limits checker; all other validators are
covered by the Rust CLI. See [`docs/demo.md`](docs/demo.md) for how the page
is served and how its JavaScript demo model relates to the authoritative
Rust/Rattle validators.

### 本机 arm64 macOS：Rattle 编译与 `--proved` 验证（已执行）

无需等 Linux 主机；本仓库的 [`scripts/rattle-arm64/`](scripts/rattle-arm64)
已把原生 arm64 Rattle 工作流固化下来：

```sh
scripts/rattle-arm64/setup.sh      # sparse fork checkout + pinned stage1 release + SHA-256
scripts/rattle-arm64/build.sh      # native arm64 stage1 compiles src, tests bodies, smoke ELF
scripts/rattle-arm64/run-linux.sh  # run the x86-64 smoke ELF via qemu in an arm64 Alpine VM
scripts/rattle-arm64/prove.sh      # full Rattle --proved verdict + proved ELF
```

完整步骤、SHA-256、耗时和“证明了什么/没证明什么”见
[`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md)。
其中已实际验证：

* native arm64 **stage 1** 编译 `src/`（包括 `--tests` bodies）成功；
* native stage 1 生成并链接的 smoke ELF 在 Alpine arm64 VM 的
  `qemu-x86_64` 下退出码为 0；
* 官方 full Rattle（`rattle-3237c1496`，x86-64 Linux）在 qemu 下对由
  `src/*.rs` + smoke main 组成的单 crate proof bundle 运行
  `rattle-run --proved` 成功，3 分 14 秒后产出 proved ELF，并在 qemu 下
  退出码为 0。

### Upstream x86-64 Linux Bazel path

For the full upstream build/proof test path, follow
[`docs/rattle-port-guide.md`](docs/rattle-port-guide.md). On an x86-64 Linux
host with a sibling Rattle checkout at `../rattle` and a bootstrapped
`../rattle/rattle/build/rattle`:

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
* **Rattle has actually compiled it here, and the full `--proved` pipeline has
  returned a verdict for the Rust-dialect proof bundle.** Checked arithmetic,
  bounds and borrows are enforced by Rattle's front end and MIR program logic.
  The native arm64 compile/run evidence and the full Rattle verdict are
  documented in [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md); the
  Rust-dialect rules and source-level caveats are in
  [`docs/rattle-port-guide.md`](docs/rattle-port-guide.md).
* The algorithms, constants, error categories and check order are ported from
  pinned upstream source (`cf742e1dc3c66830644fee5e7ce2b97712ecc64a`) and
  backed by exhaustive/deterministic tests.

**It does not mean:**

* **The Rattle verdict is memory safety only, not functional correctness.**
  The proof bundle is a generated single-crate copy of `src/*.rs` plus the
  smoke main; it does not include `src/tests.rs` or the Cargo integration tests.
  There are no AnTT `requires`/`ensures` contracts for these functions yet.
  The formal model and proof obligations are written down in
  [`docs/verification-plan.md`](docs/verification-plan.md).
* **The compiled ELF is x86-64 Linux, not native arm64.** The native arm64
  stage 1 compiler currently has only the x86-64 baseline code generator; it
  runs on this Mac, and its output is executed under qemu in an arm64 Alpine
  Linux VM. Full native arm64 code generation is fork work package P3.10 / M3.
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
