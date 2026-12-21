# RattleGPU

> **用 Rattle 重写 wgpu：从「解析器安全」的验证核心，到经过证明的可执行文件。**

**[在线 Demo](https://wmjxiaojun.github.io/rattlegpu/)** · **[GitHub](https://github.com/WmjXiaoJun/rattlegpu)** · **[English README](README.md)** · `cargo run --example demo`

[![RattleGPU 在线演示：Validation Lab、3D Render Lab、证明证据与架构](docs/screenshot.png)](https://wmjxiaojun.github.io/rattlegpu/)

**v0.9.0** · 阶段一验证核心 + 阶段二 WGSL 前端 / Naga 风格 IR / 往返 / `switch` / 模块指令与扩展门控 / usage-scope 兼容层 / 真 wasm Compiler Lab（phase-11 batch）· 2026-12-21 · 历史版本：v0.8.0、v0.7.1、v0.7.0、v0.6.1、v0.6.0、v0.5.0、v0.4、v0.3、v0.2、v0.1.0

> **版本说明：** RattleGPU 尚未到 1.0，发布版本一律使用 `0.x`；目前没有 1.0。当前版本 `0.9.0` 由 [`VERSION`](VERSION) 文件统一声明（`Cargo.toml` / `Cargo.lock` 与两版 README 同步）；`0.x` 的 MINOR/PATCH 规则、发布 checklist，以及「早期里程碑已统一重编号为 `v0.1.0`–`v0.6.0`」见 [`docs/versioning.md`](docs/versioning.md)。

用 [Anthropic Rattle](https://github.com/anthropics/rattle) 重写开源 [wgpu](https://github.com/gfx-rs/wgpu) 的第一阶段：把与 GPU 无关的 WebGPU 验证核心移植到 Rattle。

> **先说清楚：这不是 wgpu 的完整替代品。** 它没有设备、队列、WGSL 编译器、交换链，也没有任何 GPU 后端，更不是可以直接换掉 wgpu 的 drop-in API。它是一块能够独立验证、能够与上游做差分测试的纵向切片，外加一份诚实、可执行的后续移植路线图。完整分析见 [`docs/porting-roadmap.md`](docs/porting-roadmap.md)。

## 目录

- [项目是什么](#项目是什么) · [名字的含义](#名字的含义)
- [在线 Demo](#在线-demo)
- [为什么做](#为什么做)
- [已实现范围](#已实现范围)
- [验证与证据](#验证与证据)
- [Demo](#demo)
- [快速开始](#快速开始)
- [仓库结构](#仓库结构)
- [边界与未完成](#边界与未完成)
- [许可证与来源](#许可证与来源)

## 项目是什么

**RattleGPU 是 wgpu 验证层的一次「纵向切片」式重写。** 它不包装 wgpu，也不调用 wgpu：`src/` 中的代码是与上游算法逐条对应、用 Rattle 的 Rust 方言写成的重新实现。输入是一个 WebGPU 描述符或拷贝请求，再加上一份**显式传入**的能力上下文（`Limits`、`Features`、`DownlevelFlags`、`TextureFormatFeatures`）；输出只有两种——`Ok(())`，或按上游检查顺序选出的那个具体错误。

它覆盖的对象包括：纹理与缓冲区描述符、缓冲区绑定、采样器、纹理视图、顶点缓冲布局、bind-group layout（含 binding 计数与数组）与 bind-group 资源 entry、四条 copy command、texture copy range、render-pipeline 的固定功能状态与资源计数上限、render-pass 描述符与 attachment 子资源重叠、pipeline-layout 描述符、query set / timestamp / query resolve 与 pass 级 query 状态机、draw / draw_indexed / indirect draw / dispatch（v0.4 起含 mesh/task）的命令状态，以及这些规则所依赖的格式元数据（含 `sample_type` 与 `guaranteed_format_features` 表）、几何与 limits 运算。**WGSL 前端从 v0.4 起步、在 v0.5.0 补上语义层、在 v0.6.0 接到一份 Naga 风格 IR**：`wgsl_lexer` 负责词法与数字字面量，`wgsl_parser` 是递归下降解析器，`wgsl_semantics` 做名字解析、类型系统与布局/类型检查，`wgsl_const_eval` 求值 `const` / `override` 表达式，`wgsl_interface` 验证入口点接口、绑定与 inter-stage 匹配；`wgsl_lower` 把 AST + 语义程序降级为 `naga_ir::Module`，`naga_validate` 校验 IR 并返回 `ModuleInfo`；v0.6.1 再加入 `wgsl_emit`（IR→WGSL）与 `wgsl_pipeline`（parse → semantics → lower → validate → emit 的往返管线），并把 Render Lab 扩成四场景 gallery。**v0.7.0 把 WGSL 的 `switch` / `case` / `default` 从 parser 一路打通到语义、lowering（`Statement::Switch` / `SwitchValue`）、emit 与 roundtrip**；模块数仍是 35。**v0.7.1 是前端演示版本**：不新增验证规则、`src/` 与 v0.7.0 逐字节相同（因此 v0.7.0 的 Rattle 证明原样沿用、没有重跑）；它新增独立的 **WGSL Compiler Lab**（[`docs/wgsl-lab.html`](docs/wgsl-lab.html)），用真正的 [`docs/rattle_core.wasm`](docs/rattle_core.wasm)（本项目 Rust 管线编成 wasm32；v0.9.0 为 905,608 B，SHA-256 `90a2f040…`）在浏览器里跑完整的 WGSL pipeline，并把 Validation Lab 从三个页签扩到六个（新增 texture view、vertex layout、render pipeline，共 45 个新预设）；四场景 Render Lab 不变。**v0.8.0 加入 WGSL 模块指令（`enable` / `requires` / `diagnostic`）与扩展门控内建**：指令在声明前解析并校验（已知扩展名、重复、enable/requires 冲突、diagnostic 规则）、带进 `naga_ir::Module::directives`、被 validator 检查、按源序 emit 并 roundtrip；`primitive_index` 现在由 `enable primitive_index;` 门控（修复 phase-5 F3），`clip_distances`、`linear_indexing` 的 `global_invocation_index` / `workgroup_index` 与 `subgroups` 的四个内建也同样门控；标量 `f16` / `f64` / `i64` / `u64` 仍不门控（已文档化）；wasm Compiler Lab 也重建到 v0.8.0（10 个预设，新增 `directives` / `directive-gating`）。**v0.9.0 新增 [`src/usage_scope.rs`](src/usage_scope.rs)（wgpu-core usage-scope 兼容层的第一片）**：16 个 `BufferUses` / 19 个 `TextureUses` 位标志、`any(exclusive) && popcount != 1` 的 `is_invalid`（含 texture 的七个 `valid_ds` 深度/模板覆盖）、whole-resource `UsageScope` 的 add / merge / query / entries / clear，以及 `InvalidUse` / `ResourceUsageCompatibilityError`（含 `UnsupportedTextureUses` 输入门控）；模块数 35 → **36**，`src/` 38 个 `.rs`，wasm 重建到 v0.9.0（905,608 B，SHA-256 `90a2f040…`）。36 个模块的清单见[已实现范围](#已实现范围)。

> **当前版本：v0.9.0（2026-12-21）。** phase-11 批次（MINOR）：新增 [`src/usage_scope.rs`](src/usage_scope.rs)（**第 36 个模块**；`src/` 共 38 个 `.rs`）——wgpu-core **usage-scope 兼容层**的第一片：16 个 `BufferUses` 与 19 个 `TextureUses` 位标志、`INCLUSIVE` / `EXCLUSIVE` 与 depth/stencil `valid_ds` 覆盖的 `is_invalid`，whole-resource `UsageScope`（add / merge / query / entries / clear）与 `InvalidUse` / `ResourceUsageCompatibilityError`（含 `UnsupportedTextureUses` 输入门控）。`cargo test --locked` **2031 passed / 0 failed / 4 ignored**（2021 unit/integration across 47 targets + 10 passed doc-tests；mix 14+69+1766+172+10；新增 `usage_scope_tests` 42 与 `phase11_audit` 15）；wasm 重建到 v0.9.0：905,608 B / SHA-256 `90a2f040…`（10 预设、12 个 wasm 测试、250 项 headless-Chrome 检查）；官方 full Rattle `--proved` 新跑一轮：**1292 秒**，proved ELF **2,434,704 字节**，SHA-256 `87073224…`、BuildID `bc2cdf68fe6ef467`，qemu 下退出码 0。**v0.8.0（WGSL 模块指令 / 扩展门控 / 1279 s / 2,414,080 B）、v0.7.1（前端演示包 / 1935 测试）、v0.7.0（switch 端到端 / 1927 测试 / 1218 s / 2,362,336 B）、v0.6.1（35 模块 / 1895 测试 / 1205 s / 2,323,616 B）、v0.6.0（33 模块 / 1837 测试 / 1150 s / 2,143,080 B）、v0.5.0（30 模块 / 1678 测试 / 792 s / 1,332,712 B）、v0.4（27 模块 / 1420 测试 / 524 s / 635,912 B）、v0.3（23 模块 / 1188 测试 / 400 s / 383,480 B）、v0.2（19 模块 / 968 测试 / 292 s / 360,896 B）与 v0.1.0（16 模块 / 619 测试 / 336 s / 295,592 B）仍是此前的发布版本。** 这是 Rust 方言的**内存安全 verdict**，不是功能正确性证明——细节与限制见[验证与证据](#验证与证据)和[边界与未完成](#边界与未完成)。

### 名字的含义

**RattleGPU = Rattle + GPU。** Rattle 是 [Anthropic 开源的、面向验证的 Rust 方言与编译器](https://github.com/anthropics/rattle)；GPU 指向它服务的领域——[wgpu](https://github.com/gfx-rs/wgpu) 与 WebGPU。仓库里的 crate 名是 `wgpu_rattle`（Cargo 包名 `wgpu-rattle`），项目与 Demo 的品牌名是 **RattleGPU**，那句英文标语是 “**wgpu, rewritten in Rattle**”。

这个名字一半是直白，一半是自嘲。直白的是组合：用 Rattle 写 wgpu 的验证层。自嘲的是 rattle 的本义——小孩手里的摇铃，咔哒作响，却不是一台轰鸣的图形引擎。这个项目目前也只拧紧了其中一颗螺丝：把最纯、最该被严格检查的那一层做扎实，并且诚实地写下自己没有做什么。

## 在线 Demo

**主页面：<https://wmjxiaojun.github.io/rattlegpu/>** · **WGSL Compiler Lab：<https://wmjxiaojun.github.io/rattlegpu/wgsl-lab.html>**

页面直接从本仓库的 [`docs/`](docs) 目录由 GitHub Pages 发布：纯静态 HTML/CSS/JS（外加一个 wasm 模块），**没有构建步骤，没有外部字体、图片或脚本，也没有统计埋点**。主页面只用到本地的 `demo.css`、`demo.js`、`labs.js`、`scenes.js` 与 `scene.js`；独立的 Compiler Lab 只用到 `wgsl-lab.css`、`wgsl-lab.js` 与 `rattle_core.wasm`（外加 data-URI favicon）。

打开页面后，有四块可以动手玩的内容：

- **WGSL Compiler Lab（WGSL 编译实验室）**——独立的 [`docs/wgsl-lab.html`](docs/wgsl-lab.html)：输入 WGSL，按 **Run pipeline**，看到真实编译器的判定与 7 个阶段视图（Tokens → AST → Semantics → IR → Validate → Emit → Round-trip）；失败时给出精确的 stage / message / 行 / 列与 raw JSON report。它由本 crate 的**真实 WebAssembly 构建** `docs/rattle_core.wasm`（905,608 B，SHA-256 `90a2f040…`）驱动，不是 JavaScript 镜像；10 个预设覆盖成功、parse / semantic / validation 错误、扩展门控失败与 round-trip drift。详见 [Demo → WGSL Compiler Lab](#wgsl-compiler-labwgsl-编译实验室) 与 [`docs/wgsl-lab.md`](docs/wgsl-lab.md)。
- **Render Lab（渲染实验室）**——四场景的实时浏览器 GPU gallery（Crystal、Wave grid、Particle vortex、Fractal plasma；页面在 hero 之后先放这一节），详见 [Demo → 3D Render Lab](#3d-render-lab渲染实验室)。
- **Validation Lab（验证实验室）**——六个页签：纹理描述符（按上游顺序的 13 步检查）、拷贝布局计算器（用 `BigInt` 模拟 checked-u64 算术）、61 字段 limits 检查器，以及 v0.7.1 新增的 texture view（15 步有序检查）、vertex layout（全部 46 个 `VertexFormat`）与 render pipeline（固定功能状态）。共 45 个新预设（14 + 11 + 20），改一个输入就立刻得到 accept / reject 与错误名；带可分享的 URL hash 状态与键盘操作。
- **证据与文档**——测试数、`--proved` 数据、架构图，以及通往源码和文档的链接。

> **分清主次。** Validation Lab（包括 `docs/labs.js` 里三个新页签）里的 JavaScript 只是 Rust 规则的一个**独立小镜像**，用于教学和探索：它不参与证明，也不是 Rust 代码，更不是权威实现。权威始终是 [`src/`](src) 里的 Rust 验证器，以及 Rattle 对它的 verdict。**WGSL Compiler Lab 不一样**：它跑的是编译成 wasm 的真实 `wgpu-rattle` Rust 代码，所以判定与产物就是这个 crate 自己的；但它仍是**前端演示**，不在证明包 / Rattle verdict 里。Render Lab 则是独立的浏览器图形程序（四场景 gallery），同样不属于 Rattle 验证核心，也不在证明包里。三个浏览器页面都不在 `--proved` 的覆盖范围内。

本地打开页面的方法见[快速开始](#快速开始)；更细的页面说明（每个预设、每步检查、可访问性）见 [`docs/demo.md`](docs/demo.md)，Compiler Lab 有单独的 [`docs/wgsl-lab.md`](docs/wgsl-lab.md)。

## 为什么做

把整个 wgpu 一次搬进 Rattle，在今天行不通——原因不是不够努力，而是结构性的：

- **目标与工具链不匹配。** Rattle 目前只生成 x86-64 Linux 代码，Metal、DX12、WebGPU 后端不在其列；它没有经过验证的 FFI 方案，而 wgpu 几乎每一层都在跨外部边界（Vulkan loader、驱动、窗口系统、浏览器 WebGPU）。Rattle 也没有包管理器与过程宏，标准库并不完整；而 wgpu 的运行时 crates 约有 900 个 Rust 文件、15 MB 源码、38 万行。
- **但有一块恰好适合。** 纯 CPU、与宿主无关的验证层，是任何不受信任指针或驱动句柄出现之前的最后一道纯逻辑边界：描述符验证错了，就可能变成越界拷贝或驱动崩溃。它不需要 GPU、窗口系统、分配器或驱动；同一份输入在任何宿主上都应该得到同一个判定——这让差分测试真正有意义。WebGPU 规范与固定提交的上游源码还给出了精确的算法与检查顺序，可以逐条移植。
- **它可以被增量采用。** 一个纯验证函数将来可以被宿主适配层包起来，或在特性开关后与上游并行对比；不必一次重写整个世界。

所以这个仓库先做**验证核心**：类型与元数据全部对齐上游；每个规则都有错误分支和钉住顺序的测试；源码保持 Rattle Rust 方言可接受；文档逐条说明“证了什么、没证什么”。

更完整的可行性与分阶段计划（phase 0–5、风险表）见 [`docs/porting-roadmap.md`](docs/porting-roadmap.md)。结论很直白：**这是一次「可验证核心」的起步，不是「wgpu 已经被重写完毕」。**

## 已实现范围

v0.9.0 的验证核心是 **36 个模块**：新增 [`src/usage_scope.rs`](src/usage_scope.rs)——wgpu-core 资源跟踪的 **usage-scope 兼容层**（`BufferUses` / `TextureUses` 位标志、`is_invalid` 组合规则、whole-resource `UsageScope` 与冲突错误）；其余 35 个模块沿用 v0.8.0（WGSL 模块指令 / 扩展门控等）。`src/` 共 38 个 `.rs` 文件（36 个模块 + `lib.rs` + `tests.rs`），其中 `src/tests.rs` 是 14 个不依赖外部 oracle 的单元测试。它们覆盖从「描述符 / 命令 / WGSL 源码 / 资源使用进来」到「按上游顺序给出判定」的这条纵线：

```text
  描述符 / 拷贝请求 / WGSL 源码
        │
        │  显式上下文：Limits · Features · DownlevelFlags · TextureFormatFeatures
        ▼
  validate_* / check_* / parse_* / eval_*（src/*.rs） ──►  Ok(())
                                                  └─►  Err(按上游优先级选中的具体错误)

  WGSL 源码 → wgsl_lexer::lex → wgsl_parser::parse_module → wgsl_semantics::check_module
            → wgsl_lower::lower_module → naga_ir::Module → naga_validate::validate_module
            → ModuleInfo / ValidationError → wgsl_emit::emit_module → WGSL 源码（往返）
  （整条链路由 wgsl_pipeline::compile_wgsl 串起；roundtrip_wgsl 检查第二次 emit 是否逐字相同）
```

### 36 个模块分组表

| 分组 | 模块 | 移植内容 |
|---|---|---|
| 基础数据与元数据（6） | [`src/units.rs`](src/units.rs) | 标量别名、`align_to` 与整除向上取整等辅助、`MAX_MIP_LEVELS` |
| 基础数据与元数据（6） | [`src/extent.rs`](src/extent.rs) | `Extent3d`、`TextureDimension` / `TextureViewDimension`、`max_mips`、`mip_level_size`、`physical_size` |
| 基础数据与元数据（6） | [`src/format.rs`](src/format.rs) | 全部 77 个 `TextureFormat` 变体（76 个非 ASTC + `Astc`，共 118 个取值）：块几何、aspect、sRGB、多平面、物理占用等元数据与 `required_features()` |
| 基础数据与元数据（6） | [`src/limits.rs`](src/limits.rs) | 全部 61 个字段的 `Limits`、WebGPU 默认值，以及 `check_limits` / `check_limits_with_fail_fn`、`or_better_values_from` / `or_worse_values_from`、`using_*`、`zero_native_only` |
| 基础数据与元数据（6） | [`src/flags.rs`](src/flags.rs) | 手写位标志：纹理/缓冲区用途、格式特性位、`Features` 与 `DownlevelFlags` 子集（不使用 `bitflags` 过程宏） |
| 基础数据与元数据（6） | [`src/format_features.rs`](src/format_features.rs) | `TextureFormat::sample_type` 与 `guaranteed_format_features` / `guaranteed_format_features_checked`：全部 118 个格式 × aspect × 开关的 sample type 与 WebGPU 保证特性表；`FormatFeatureToggles` 补 `Features` 之外的 4 个格式门 |
| 描述符验证（5） | [`src/texture.rs`](src/texture.rs) | `validate_texture_descriptor` / `validate_texture_dimension_size`：usage、尺寸、mip、MSAA、格式特性、`view_formats`、binding view dimension |
| 描述符验证（5） | [`src/buffer.rs`](src/buffer.rs) | `validate_buffer_descriptor`（大小上限、映射用法、对齐等）与 `padded_buffer_size` |
| 描述符验证（5） | [`src/binding.rs`](src/binding.rs) | `validate_buffer_binding`：用途、offset 对齐、范围解析、storage 大小对齐、`min_binding_size` |
| 描述符验证（5） | [`src/sampler.rs`](src/sampler.rs) | `validate_sampler_descriptor`：地址模式/边界色特性门、LOD、各向异性、过滤模式规则；`effective_anisotropy_clamp` |
| 描述符验证（5） | [`src/view.rs`](src/view.rs) | `validate_texture_view` 与默认值解析：aspect/格式重解释、层/立方体/mip/数组范围、可渲染性 |
| 拷贝与几何（2） | [`src/origin.rs`](src/origin.rs) | `Origin2d` / `Origin3d`、拷贝 extent/base/selector 几何、`plane_size` |
| 拷贝与几何（2） | [`src/copy.rs`](src/copy.rs) | WebGPU「validating linear texture data」算法、`validate_texture_copy_range`、方向相关的源/目标格式守卫 |
| 顶点与绑定（3） | [`src/vertex.rs`](src/vertex.rs) | 46 个 `VertexFormat`、顶点属性与缓冲区布局：stride、对齐、offset、重复 location、64-bit 特征等 |
| 顶点与绑定（3） | [`src/bind_group.rs`](src/bind_group.rs) | `ShaderStages`、完整 `BindingType`（含 acceleration structure / external texture）、entry 校验、binding 升序、dynamic offsets、`BindingTypeMaxCountValidator` 与 binding-array 约束 |
| 顶点与绑定（3） | [`src/bind_group_resource.rs`](src/bind_group_resource.rs) | `validate_bind_group` / `validate_bind_group_entry`：entry 数量与 layout 声明查找；Buffer / Sampler / TextureView / AccelerationStructure / ExternalTexture 及数组；buffer 绑定/对齐/范围、sampler 过滤/比较、texture use、重复 binding、dynamic offsets、late-sized bindings |
| 命令、管线与查询（9） | [`src/copy_command.rs`](src/copy_command.rs) | 四条 copy command（buffer↔buffer、buffer→texture、texture→buffer、texture→texture）与 same-texture overlap 的完整验证 |
| 命令、管线与查询（9） | [`src/pipeline.rs`](src/pipeline.rs) | `validate_render_pipeline_state`：primitive、multisample、color target 兼容性/混合、bytes-per-sample、depth-stencil state |
| 命令、管线与查询（9） | [`src/pass.rs`](src/pass.rs) | `validate_render_pass`：两阶段 render-pass 校验——阶段 1 `fill_arc_desc` 的附件数量/load-store/transient/depth-stencil 通道，阶段 2 `RenderPassInfo::start` 的附件格式/采样数/范围、resolve target、bytes-per-sample、multiview mask 与维度 |
| 命令、管线与查询（9） | [`src/pipeline_layout.rs`](src/pipeline_layout.rs) | `validate_pipeline_layout`：bind-group layout 数量上限、immediate size 的特性/上限/4 字节对齐、按 descriptor 顺序合并各 layout 的 binding 计数并校验（保留上游 `merge` 的语义） |
| 命令、管线与查询（9） | [`src/query.rs`](src/query.rs) | `validate_query_set_descriptor`、`validate_query_use`、`validate_pass_timestamp_writes`、`validate_encoder_timestamp_write`、`validate_query_resolve`：query set、query 使用、pass/encoder 时间戳与 resolve 的顺序与边界检查 |
| 命令、管线与查询（9） | [`src/command.rs`](src/command.rs) | `validate_set_index_buffer` / `validate_set_vertex_buffer`、`validate_draw` / `validate_draw_indexed`、indirect / multi-draw 家族、`validate_dispatch_workgroups` 与 indirect dispatch；v0.4 加入 mesh/task：`validate_draw_mesh_tasks`、`validate_mesh_draw_multiview`、mesh/task indirect 与 count 家族（`DrawCommandFamily::DrawMeshTasks`，12 字节 stride）；`IndexState` / `VertexLimits` 与绑定范围解析 |
| 命令、管线与查询（9） | [`src/attachment_overlap.rs`](src/attachment_overlap.rs) | `validate_attachment_overlaps` / `validate_color_attachment_overlaps` / `validate_render_pass_attachment_overlaps`：用调用方提供的 `AttachmentIdentity` 检测 render-pass color / resolve（及 port 扩展的 depth）附件子资源重叠，关闭 phase-2 F2；`pass.rs` 不变 |
| 命令、管线与查询（9） | [`src/pass_query.rs`](src/pass_query.rs) | `PassQueryState`：render/compute pass 内的 query / timestamp 状态机——`new_render*` / `new_compute*`、`write_timestamp`、occlusion 与 pipeline-statistics 的 begin/end、`apply_pass_timestamp_writes`、`finish`；`AlreadyStarted` / `AlreadyStopped` / `MissingEnd` 在 v0.4 真正产生，关闭 phase-3 F3 |
| 命令、管线与查询（9） | [`src/pipeline_limits.rs`](src/pipeline_limits.rs) | `validate_vertex_pipeline_resource_limits` / `validate_render_pipeline_resource_limits`：`max_bind_groups_plus_vertex_buffers` 与（非 strict 时）`max_buffers_and_acceleration_structures_per_shader_stage` 两条顶点管线资源计数上限；mesh pipeline 跳过 |
| 资源跟踪（1） | [`src/usage_scope.rs`](src/usage_scope.rs) | **usage-scope 兼容层（v0.9.0 新增，1,039 行）**：16 个 `BufferUses`（`u16`）/ 19 个 `TextureUses`（`u32`）手写位标志、`INCLUSIVE` / `EXCLUSIVE` / `KNOWN` 与 depth/stencil `valid_ds` 覆盖的 `is_invalid`；whole-resource `UsageScope`（`new` / `add_buffer` / `add_texture` / `merge` / `query_*` / `*_entries` / `clear` / 长度）、`InvalidUse<T>` 与 `ResourceUsageCompatibilityError`（含 `UnsupportedTextureUses` 输入门控）；与 `wgpu-types` 31.0.1 的位表差分；无 tracker / HAL / subresource selector |
| WGSL 前端（5） | [`src/wgsl_lexer.rs`](src/wgsl_lexer.rs) | WGSL 词法与数字字面量：26 个关键字、146 个保留字、Unicode identifier、全部数字字面量（含 f16 / hex float）、标点、注释 / doc comment、template-list discovery、span 与行列位置、带 span 的 `LexError`；入口 `lex` / `Lexer` / `parse_number` |
| WGSL 前端（5） | [`src/wgsl_parser.rs`](src/wgsl_parser.rs) | 手写递归下降的 WGSL **语法**前端：module item / 类型 / 语句 / 表达式 / 属性 / span，运算符优先级与非结合规则，`MAX_RECURSION_DEPTH = 128` 防栈溢出；产出 owned span-carrying AST（`parse_module` / `parse_expression` / `parse_type`）；v0.7.0 起支持 `switch` / `case` / `default`（`StatementKind::Switch` / `SwitchCase` / `SwitchSelector`，可选冒号 / 尾逗号、多 selector 与 `default` 混列）；v0.8.0 起解析模块指令 `enable` / `requires` / `diagnostic`（`Module::directives`、`ModuleDirective`、`DiagnosticSeverity`，带 span 与别名） |
| WGSL 前端（5） | [`src/wgsl_semantics.rs`](src/wgsl_semantics.rs) | `check_module` / `SemanticProgram`：WGSL 语义检查——名字解析、类型系统（标量/向量/矩阵/数组/结构体/原子/指针/纹理/采样器/binding array）、结构布局（`AlignOf` / `SizeOf` / `StrideOf`，`@align` / `@size`）、表达式与语句类型检查、入口点结构、`@must_use` 等；多诊断（最多 `MAX_ERRORS = 200` 条，按 span 排序）；v0.7.0 起检查 `switch` 的 selector/case 类型、常量 case 值、重复 case、唯一 `default` 与 break/continue/return；v0.8.0 起校验模块指令（已知扩展名、重复、enable/requires 冲突、diagnostic 规则）并门控扩展内建（`BuiltinRequiresExtension`），暴露 `enabled_extensions` / `required_extensions` |
| WGSL 前端（5） | [`src/wgsl_interface.rs`](src/wgsl_interface.rs) | `validate_shader_interface` / `validate_inter_stage`：入口点接口——stage IO（`@location` / `@builtin` / `@interpolate` / `@invariant` / `@blend_src`）、20 个 built-in 的阶段/方向/类型表（其中 8 个扩展内建需匹配的 `enable`）、workgroup size 与 limits、资源绑定 `@group` / `@binding`、inter-stage 匹配；v0.8.0 起扩展内建门控（`primitive_index` / `clip_distances` / `linear_indexing` / `subgroups`，`BuiltinRequiresExtension`），`clip_distances` 须为 `array<f32, N>`（N > 0） |
| WGSL 前端（5） | [`src/wgsl_const_eval.rs`](src/wgsl_const_eval.rs) | `evaluate_expr` / `evaluate_module_constants(_with_overrides)` / `eval_array_length` / `eval_workgroup_size`：`const` / `override` 常量求值——标量/向量、运算符/转换、构造函数、内建函数、`const_assert`、模块常量与依赖环；独立求值器（不调用语义层的 mini evaluator） |
| Naga 风格 IR 与往返（5） | [`src/naga_ir.rs`](src/naga_ir.rs) | Naga 风格的 IR 数据模型（3,638 行）：handle newtypes 与 `Arena<T>`；`Module` 的 types / constants / overrides / global variables / functions / entry points 各 arena；函数内 expression arena；`Type` / `TypeInner`、naga 风格的 `Expression` / `Statement` / `Block` / `SwitchCase` 与运算符 enums；v0.8.0 加入 `Module::directives` / `ModuleDirective` / `DiagnosticSeverity`。纯数据：不类型检查、不求值、不发射 |
| Naga 风格 IR 与往返（5） | [`src/wgsl_lower.rs`](src/wgsl_lower.rs) | `lower_module(&ast, &semantics)`：WGSL AST + `SemanticProgram` → IR（7,800 行）——类型与布局、常量/overrides/globals、函数与 entry points、控制流、指针、atomics/barriers/textures、IO bindings/interpolation/`@invariant`；v0.7.0 起把 `switch` 降为 `Statement::Switch` / `SwitchCase` / `SwitchValue`（多 selector 展开、`default` 顺序保留、常量折叠）；v0.8.0 起把 AST 指令按源序复制到 `Module::directives` 并降级扩展内建；带 span 的 `LowerError { kind, message, span }` |
| Naga 风格 IR 与往返（5） | [`src/naga_validate.rs`](src/naga_validate.rs) | `validate_module(&Module, &ValidationOptions)` → `ModuleInfo` 或 `ValidationError { kind, message, context }`（9,296 行）：136 个 error kind、`ValidationFlags` 与 capability mask；固定顺序（**module directives** → types → global expressions → initializers → constants → overrides → globals → signatures → bodies → call graph → entry points）；v0.8.0 起先校验 `Module::directives`，并按 `Capabilities::{PRIMITIVE_INDEX, CLIP_DISTANCES, LINEAR_INDEXING, SUBGROUP}` 门控扩展内建；对 malformed IR 的 handle 不 panic |
| Naga 风格 IR 与往返（5） | [`src/wgsl_emit.rs`](src/wgsl_emit.rs) | `emit_module` / `emit_module_with_options` / `emit_validated`：已校验 IR → WGSL 源码（5,184 行）——三地址重建（非叶子表达式生成 `let _emit_tN = …`）、struct 布局 `@align` / `@size`、常量 / overrides / 全局初始化、控制流、纹理 / atomic / barrier、IO bindings / 插值 / `@invariant` / `@blend_src`；v0.7.0 起 emit `switch (…) { case …: { … } default: { … } }`，含 clause 局部临时量与 `flush_before_switch`；v0.8.0 起按源序 emit 模块指令（逗号列表拆成一行一条、保留别名拼写）；16 个 `EmitErrorKind`，对 malformed IR 不 panic |
| Naga 风格 IR 与往返（5） | [`src/wgsl_pipeline.rs`](src/wgsl_pipeline.rs) | `compile_wgsl` / `compile_wgsl_with_options` / `compile_ir` / `roundtrip_wgsl` / `parse_and_check`：parse → semantics → lower → validate → emit 的往返管线（412 行）；`PipelineError` 带 stage / span / 原始错误；`Roundtrip::wgsl_stable` 报告 re-emission 是否逐字一致；v0.8.0 起指令与 `enabledExtensions` / `requiredExtensions` 贯穿各阶段 |

表中的「分组」是七个层次：**基础数据 → 描述符验证 → 拷贝几何 → 顶点与绑定 → 命令、管线与查询 → WGSL 前端 → Naga 风格 IR 与往返**。每个模块对应的上游文件、函数与行号，见 [`ARCHITECTURE.md`](ARCHITECTURE.md) 的模块映射表和 [`docs/upstream-semantics.md`](docs/upstream-semantics.md) 的规则级规格。

**验证核心之外的前端演示层（v0.7.1 起）**：`docs/wgsl-lab.html` / `wgsl-lab.css` / `wgsl-lab.js` / `wgsl-lab.md` 与真实 wasm 构建 `docs/rattle_core.wasm`（v0.9.0：905,608 B，SHA-256 `90a2f040…`）；`tools/rattle-wasm/`（cdylib 桥、report 序列化、native CLI 与 12 个测试）；`scripts/build-wasm.sh`；以及 `docs/labs.js`（texture view / vertex layout / render pipeline 三个新 Validation Lab，共 45 个预设）。这些不属于 35 个 `src/` 模块，也不在 `--proved` 证明包里。

**版本沿革。** v0.1.0（2026-12-20）是第一阶段的验证核心：16 个模块、619 个测试、336 s / 295,592 B 的证明。v0.2 加入 next batch 的 3 个模块（19 模块 / 968 测试 / 292 s / 360,896 B）。v0.3 再加 `pipeline_layout`、`query`、`command`、`attachment_overlap` 4 个模块（23 模块 / 1188 测试 / 400 s / 383,480 B）。v0.4 开始 WGSL 前端并收尾 phase 3：`wgsl_lexer`、`wgsl_parser`、`pass_query`、`pipeline_limits` 与 mesh/task（27 模块 / 1420 测试 / 524 s / 635,912 B）。v0.5.0 加入 WGSL 语义层：`wgsl_semantics`、`wgsl_interface`、`wgsl_const_eval`（30 模块 / 1678 测试 / 792 s / 1,332,712 B）。v0.6.0 新增 `naga_ir`、`wgsl_lower`、`naga_validate`，把 WGSL 前端接到 Naga 风格 IR 与 IR validator（33 模块 / 1837 测试 / 1150 s / 2,143,080 B）。v0.6.1 新增 `wgsl_emit` 与 `wgsl_pipeline`（IR→WGSL emitter 与往返管线）、Render Lab 四场景 gallery、`VERSION` 与 `docs/versioning.md`（35 模块 / 1895 测试 / 1205 s / 2,323,616 B）。v0.7.0 把 WGSL `switch` / `case` / `default` 从 parser 到 emit / roundtrip 端到端打通（35 模块 / 1927 测试 / 1218 s / 2,362,336 B）。v0.7.1 是前端演示 PATCH：不新增验证规则，`src/` 与 v0.7.0 逐字节相同；新增真 wasm WGSL Compiler Lab、三个新 Validation Lab（六页签 / 45 新预设）与版本更新（35 模块 / 1935 测试；proof 沿用 v0.7.0 的 1218 s / 2,362,336 B）。v0.8.0 加入 WGSL 模块指令（`enable` / `requires` / `diagnostic`）与扩展门控内建（`primitive_index`、`clip_distances`、`linear_indexing`、`subgroups`）端到端，修复 phase-5 F3（`primitive_index` 门控），并重建 wasm Compiler Lab（35 模块 / 1974 测试 / 1279 s / 2,414,080 B）。v0.9.0 是当前这一版（MINOR）：新增 `usage_scope` 资源跟踪兼容层（`BufferUses` / `TextureUses`、`is_invalid`、`UsageScope`），模块数 35 → 36，`src/` 38 个 `.rs`（36 模块 / 2031 测试 / 1292 s / 2,434,704 B）。**v0.8.0、v0.7.1、v0.7.0、v0.6.1、v0.6.0、v0.5.0、v0.4、v0.3、v0.2 与 v0.1.0 仍是此前的发布版本**；本 README 描述 v0.9.0 的当前状态。

v0.6.1 把 WGSL 前端闭合成一次往返：`WGSL 源码 → AST → 语义 → IR → validator → WGSL 源码`，`roundtrip_wgsl` 检查第二次 emission 是否与第一次逐字一致。v0.7.0 把这个往返补上了 `switch`：parser 产出 `StatementKind::Switch` / `SwitchCase` / `SwitchSelector`，语义层检查 selector/case 类型、重复 case、唯一 `default` 与控制流，lowering 产出 `Statement::Switch` / `SwitchValue`，emit 生成稳定的 `switch` 文本，`compile_wgsl` 与 `roundtrip_wgsl` 同样走通。`wgsl_emit` / `wgsl_pipeline` 仍是**手写子集**——不是 naga crate，也没有 SPIR-V / HLSL / MSL / GLSL 后端或 GPU 执行。v0.7.1 不碰这些验证核心；它把这条真实的 Rust pipeline 通过 WebAssembly 搬进一个独立的 Compiler Lab，并把主页面 Validation Lab 扩到六页签——详见 [Demo](#demo) 与[验证与证据](#验证与证据)。v0.8.0 再把 WGSL 的模块指令与扩展门控接到这条链路上：`enable` / `requires` / `diagnostic` 从 parser 的 `Module::directives` 出发，经语义校验、接口门控、`naga_ir::Module::directives`、validator，再到 emit / roundtrip；`primitive_index` 不再是核心 fragment built-in，而是 `enable primitive_index;` 门控的扩展内建（phase-5 F3 已修复）。v0.9.0 把资源使用兼容性加入验证核心：新的 `usage_scope` 模块移植 wgpu-core `ResourceUses::is_invalid` 规则与 whole-resource `UsageScope` 的 add / merge / 冲突检测，并给出确定顺序的 entries / query / clear；它不依赖 WGSL 前端，也不改动既有 35 个模块的规则。

### 验证入口速查

| 想验证什么 | 入口 |
|---|---|
| 纹理描述符 | `validate_texture_descriptor`（内部调用 `validate_texture_dimension_size`） |
| 格式 sample type / 保证特性 | `TextureFormat::sample_type`、`TextureFormat::guaranteed_format_features`（配 `guaranteed_format_features_checked`） |
| 缓冲区描述符 / 分配大小 | `validate_buffer_descriptor` / `padded_buffer_size` |
| 缓冲区绑定（offset、range、size） | `validate_buffer_binding` |
| 缓冲↔纹理拷贝的线性布局 | `validate_texture_buffer_copy` + `validate_linear_texture_data` |
| 纹理拷贝范围 | `validate_texture_copy_range`（配 `src/origin.rs` 的几何类型） |
| 采样器 | `validate_sampler_descriptor` |
| 纹理视图 | `validate_texture_view`（配 `resolve_texture_view_defaults`） |
| 顶点缓冲布局 | `validate_vertex_buffers` / `validate_vertex_steps` |
| bind-group layout / 动态偏移 | `validate_bind_group_layout_with_options` / `validate_dynamic_bindings` |
| bind-group 资源 entry | `validate_bind_group` / `validate_bind_group_entry` |
| pipeline-layout 描述符 | `validate_pipeline_layout` |
| query set / query 使用 / 时间戳 / resolve | `validate_query_set_descriptor`、`validate_query_use`、`validate_pass_timestamp_writes`、`validate_encoder_timestamp_write`、`validate_query_resolve` |
| 命令状态（index/vertex buffer、draw、indirect、dispatch、mesh/task） | `validate_set_index_buffer`、`validate_set_vertex_buffer`、`validate_draw` / `validate_draw_indexed`、`validate_draw_indirect` / `validate_multi_draw_indirect*`、`validate_dispatch_workgroups` / `validate_dispatch_workgroups_indirect`、`validate_draw_mesh_tasks` / `validate_mesh_draw_multiview` / `validate_multi_draw_mesh_tasks_indirect*` |
| pass 级 query 状态机 | `PassQueryState::{new_render, new_render_with_timestamp_writes, new_compute, write_timestamp, begin_occlusion_query, end_occlusion_query, begin_pipeline_statistics_query, end_pipeline_statistics_query, apply_pass_timestamp_writes, finish}` |
| 顶点管线资源计数上限 | `validate_vertex_pipeline_resource_limits` / `validate_render_pipeline_resource_limits` |
| WGSL 词法 / 数字字面量 | `wgsl_lexer::lex`、`Lexer`、`parse_number`、`is_valid_identifier` |
| WGSL 语法（module / expression / type） | `wgsl_parser::parse_module`、`parse_expression`、`parse_type` |
| WGSL 语义（名字解析 / 类型检查 / 布局） | `wgsl_semantics::check_module`、`SemanticProgram`（`layout_of` / `type_name` / `is_constructible` 等） |
| WGSL 入口点接口 / inter-stage | `validate_shader_interface`、`validate_inter_stage` |
| WGSL 常量求值 | `evaluate_expr`、`evaluate_module_constants`（`_with_overrides`）、`eval_array_length`、`eval_workgroup_size` |
| WGSL → Naga 风格 IR lowering | `wgsl_lower::lower_module(&ast, &semantics)`、`LowerError { kind, message, span }` |
| Naga 风格 IR 数据模型 | `naga_ir::Module`、`Arena<T>`、handle newtypes、`Type` / `TypeInner`、`Expression` / `Statement` / `Block`、`Function` / `EntryPoint` |
| IR 校验 | `naga_validate::validate_module(&Module, &ValidationOptions)`、`ModuleInfo`、`ValidationError`、`ValidationFlags`、`Capabilities` |
| IR → WGSL emitter | `wgsl_emit::emit_module` / `emit_module_with_options`、`EmitOptions`、`EmitError` |
| WGSL 往返 pipeline | `wgsl_pipeline::compile_wgsl`、`compile_wgsl_with_options`、`compile_ir`、`roundtrip_wgsl`、`parse_and_check` |
| WGSL `switch` / `case` / `default` | `parse_module`（`StatementKind::Switch` / `SwitchCase` / `SwitchSelector`）、`check_module`、`lower_module`（`Statement::Switch` / `SwitchValue`）、`emit_module`、`roundtrip_wgsl` |
| WGSL 模块指令 `enable` / `requires` / `diagnostic` | `parse_module`（`Module::directives` / `ModuleDirective` / `DiagnosticSeverity`）、`check_module`（`enabled_extensions` / `required_extensions`）、`lower_module`（`naga_ir::Module::directives`）、`validate_module`、`emit_module`、`roundtrip_wgsl` |
| 扩展门控内建 | `enable primitive_index` / `clip_distances` / `linear_indexing` / `subgroups`；`BuiltinRequiresExtension`；`Capabilities::{PRIMITIVE_INDEX, CLIP_DISTANCES, LINEAR_INDEXING, SUBGROUP}` |
| usage-scope 兼容规则（v0.9.0） | `BufferUses::is_invalid` / `TextureUses::is_invalid`（`INCLUSIVE` / `EXCLUSIVE` 掩码、七个 `valid_ds` 组合）、`is_supported_scope_input` |
| 整资源 usage scope（v0.9.0） | `UsageScope::{new, add_buffer, add_texture, merge, query_buffer, query_texture, buffer_entries, texture_entries, clear}`、`ResourceUsageCompatibilityError`、`InvalidUse`、`ResourceKind` |
| WGSL Compiler Lab（真 wasm） | [`docs/wgsl-lab.html`](docs/wgsl-lab.html) → [`docs/rattle_core.wasm`](docs/rattle_core.wasm)；`scripts/build-wasm.sh`；`cargo test --manifest-path tools/rattle-wasm/Cargo.toml` |
| 六页签 Validation Lab（JS 镜像） | [`docs/index.html`](docs/index.html) + [`docs/labs.js`](docs/labs.js)：`validateTextureView`、`validateVertexLayout`、`validateRenderPipeline` |
| render-pass attachment 重叠 | `validate_color_attachment_overlaps` / `validate_render_pass_attachment_overlaps` |
| 四条 copy command | `validate_buffer_to_buffer`、`validate_buffer_to_texture`、`validate_texture_to_buffer`、`validate_texture_to_texture`、`validate_copy_within_same_texture` |
| render-pipeline 固定功能状态 | `validate_render_pipeline_state`（以及 `validate_primitive_state` 等分项） |
| render pass 描述符 | `validate_render_pass` |

### 几条设计约定

- **能力输入显式化。** 所有依赖适配器的事实——`Limits`、`Features`、`DownlevelFlags`、`TextureFormatFeatures`——都由调用方放进上下文显式传入；验证函数不查询 GPU，也不持有设备状态。
- **语义与顺序对齐上游。** 规则、错误变体名与检查优先级都对照固定提交的 wgpu 源码；拒绝路径必须有确定的上游错误类别。错误载荷则适配成这个 crate 自己的类型（不带 resource id、不逐字复制 `Display` 文本）。
- **不碰 `unsafe`、FFI、线程与过程宏。** `#![forbid(unsafe_code)]`；`[dependencies]` 为空；源码是普通 `.rs`，可直接被 Rattle 的 Rust 方言接受。Cargo 只是供差分测试用的**影子工程**，`wgpu-types` 31.0.1 仅是 `[dev-dependencies]` 里的 oracle，Rattle 不依赖它。
- **每一批新增都沿用同一套显式边界。** `pass` 接收纯视图状态 `AttachmentView` 与 `PassValidationContext`；`bind_group_resource` 接收 `BufferResource` / `SamplerResource` / `TextureViewResource` 等元数据；`format_features` 用 `FormatFeatureToggles` 表达 32 位 `Features` 之外的 4 个格式特性门（`RG11B10UFLOAT_RENDERABLE`、`BGRA8UNORM_STORAGE`、`FLOAT32_FILTERABLE`、`FLOAT32_BLENDABLE`），并把「先检查 `required_features` 再取保证表」包装成 `guaranteed_format_features_checked`。v0.3 的 `attachment_overlap` 把 texture identity 作为调用方输入（`AttachmentIdentity`），因此 `pass.rs` 的 `AttachmentView` 保持纯视图状态、`validate_render_pass` 的签名不变；`query` 用 `QueryFeatureToggles` 补 4 个特性门，`command` 用 `CommandStateCapabilities` 补 `MULTI_DRAW_INDIRECT_COUNT` / `BASE_VERTEX`，`pipeline_layout` 接收已校验 layout 的 `BindGroupLayoutSummary` 而不重复验证 entry。
- **Naga 风格 IR 是手写子集，不是 naga crate。** `naga_ir` 按 naga 31 的 IR 建模（handle newtypes、`Arena<T>`、每类实体一个 module arena、函数内 expression arena、naga 风格表达式/语句/运算符；`StorageFormat` 41、`MathFunction` 79 等表与 naga 31 同名同序，`BuiltIn` 取 WGSL 核心 20 项子集）；`wgsl_lower` 消费已通过 `check_module` 的 AST，`naga_validate` 是严格、固定顺序、对 malformed IR 不 panic 的 validator（136 个 error kind、`ModuleInfo`）。边界：**flat expression arena、没有 `Emit`**；`&&` / `||` 不短路右侧调用；没有 uniformity / dominance 分析、常量求值 / 类型布局重推、`special_types`（`Modf`/`Frexp` 被拒）、host-shareable 布局重推或地址空间 layout typing；不是 naga 的 drop-in 替代，也没有 naga-crate round-trip 或后端。完整清单见 [`docs/phase6-review.md`](docs/phase6-review.md) 与本 README 的[边界与未完成](#边界与未完成)。
- **IR→WGSL emitter 与往返 pipeline 也是手写子集。** `wgsl_emit` 先 `validate_module` 再发射（invalid IR → `InvalidIr`），非叶子表达式提成 `let _emit_tN = …;`；`wgsl_pipeline` 把 parse → semantics → lower → validate → emit 串起，每个失败都带 stage / span / 原始错误。已记录的边界：v0.7.0 起 `switch` 可反复往返（多 selector 子句在第一次 emit 时展开为单 selector 子句，之后是固定点）；`fall_through` 仍报 `UnsupportedStatement`；compare-exchange / `@coherent` / `@volatile` / sub-group barrier / 16-bit int / 非有限与 abstract 字面量 / handle-space pointer / acceleration structure / ray query 明确报错；arrayed sampling 参数顺序随本前端；canonicalization（matrix 构造、loop 前捕获的 `let`、多 selector `switch` 子句展开）第一次可能变化、第二次起固定点；module-scope `i32::MIN` 写成 `-2147483648`、局部 temp 用 `bitcast<i32>(2147483648u)`；F1/F2 修复后比较链 / 位移链自动加括号、i32::MIN 往返值保真。
- **v0.7.0：`switch` / `case` / `default` 端到端。** parser 支持 `switch <expr> { <clause>+ }`、`case <expr>,(…)[,][:] <block>`、`default[:] <block>`（冒号与尾逗号可省、`default` 可混在 selector 列表、子句顺序自由、可嵌套、selector 可为调用/括号表达式），产出 `StatementKind::Switch` / `SwitchCase` / `SwitchSelector` 与 span；语义层检查 selector（`i32` / `u32`，abstract 会具体化）与 case 的 const 值、重复 case（含不同拼写同值）、恰好一个 `default`、break/continue/return/discard 与类型；lowering 产出 `Statement::Switch` / `SwitchCase` / `SwitchValue`（多 selector 展开、`default` 顺序保留、常量折叠），validator 接受；emit 生成 `switch (…) { case 1i: { … } default: { … } }`，处理 clause 局部临时量与 `flush_before_switch` 捕获顺序，`roundtrip_wgsl` 对 24 个 switch shader + 7 个 clause 构造 + 6 个数值边界稳定（第三次 emission 与第二次相同），`compile_wgsl` 走通。已记录的近似/边界：case 值由语义层小型 mini evaluator 求值，`case A[1]:` 与 `case bitcast<i32>(2u):` 仍被拒（F1）；带默认值的 override 可作 case selector（F2）；`switch` 只在有 `default` 且每个子句必然 return 时才视为必然 return（F3）；多 selector 子句被展开为单 selector 子句（F4）；`case -2147483648:` 用值保真抽象字面量（F5）；`fall_through` 不支持。
- **v0.7.1：真 wasm Compiler Lab，以及仍是 JS 镜像的 Validation Lab。** [`docs/wgsl-lab.html`](docs/wgsl-lab.html) 不是 JS 重写：它 fetch [`docs/rattle_core.wasm`](docs/rattle_core.wasm)——用 [`tools/rattle-wasm`](tools/rattle-wasm)（`cdylib`，手写 `extern "C"` ABI：`alloc` / `dealloc` / `compile` / `result_len` / `free_result` / `version_ptr` / `version_len`）把本 crate 的 `src/` 编成 `wasm32-unknown-unknown`（[`scripts/build-wasm.sh`](scripts/build-wasm.sh)，`opt-level = "z"`、LTO、strip、无 imports / custom sections；`-A arithmetic_overflow` 只为 wasm32 上 dead 的 `>> 32` 分支，不改 `src/`）。页面从 wasm 返回的 JSON report 显示 7 个阶段（Tokens → AST → Semantics → IR → Validate → Emit → Round-trip）和 10 个预设（5 个编译成功、4 个错误、1 个 round-trip drift），没有 JS fallback；`cargo test --manifest-path tools/rattle-wasm/Cargo.toml` 有 12 个测试（不在根 `cargo test` 里）。它跑的是真实 Rust 代码（但不经 Rattle，也不在证明包 / `--proved` 里）。三个新 Validation Lab（[`docs/labs.js`](docs/labs.js)：texture view 15 步有序检查、vertex layout 全 46 个 `VertexFormat`、render pipeline 固定功能状态）和旧的三个一样，是独立的 JS 小镜像；`src/` 仍是权威。
- **v0.8.0：WGSL 模块指令与扩展门控内建。** `enable` / `requires` 接受已知扩展名（7 个 enable 扩展：`primitive_index`、`clip_distances`、`linear_indexing`、`subgroups`、`f16`、`f64`、`dual_source_blending`；4 个 language 扩展：`packed_4x8_integer_dot_product`、`unrestricted_pointer_parameters`、`pointer_composite_access`、`readonly_and_readwrite_storage_textures`）与连字符别名（`primitive-index`、`shader-f16` → canonical）；`diagnostic(severity, rule)` 接受 4 种 severity 与 2 个标准规则 + namespaced `ns.rule`。parser 产出带 span 的 `Module::directives`（`ModuleDirective` / `ModuleDirectiveKind` / `DiagnosticSeverity`），只允许在声明 / `const_assert` 之前（之后报 `MisplacedDirective`）；逗号列表拆成逐项、可选尾逗号、可只有指令或空模块。语义层校验 known / duplicate / conflict / invalid diagnostic，`enabled_extensions` / `required_extensions` 规范化；并门控扩展内建：`primitive_index`（fragment input，`enable primitive_index`，修复 phase-5 F3）、`clip_distances`（vertex output `array<f32, N>`，N>0）、`linear_indexing` 的 `global_invocation_index` / `workgroup_index`、`subgroups` 的 `subgroup_size` / `subgroup_invocation_id` / `subgroup_id` / `num_subgroups`——缺 `enable` 在语义层与接口层都报 `BuiltinRequiresExtension`；enable 后阶段/方向/类型规则照常。lowering 把指令按源序复制进 `naga_ir::Module::directives` 并把内建降为 IR `BuiltIn::PrimitiveIndex` 等；validator 先校验 `Module::directives`（`UnknownExtension` / `DuplicateExtension` / `ConflictingExtension` / `InvalidDirective`），并新增 `Capabilities::SUBGROUP`、按 capability 门控四个扩展内建（**不**看 `enable`）；emit 先按源序输出指令（逗号列表拆成一行一条、保留别名拼写），roundtrip 稳定。已记录近似：标量 `f16` / `f64` / `i64` / `u64` 不按 `enable` 门控；`@blend_src` 不按 `dual_source_blending` 门控；`diagnostic` 无过滤效果（无 uniformity 分析）；`@diagnostic` 属性只是普通属性且不重新 emit；重复 `enable` 被拒（比 WGSL 严）、任一已知扩展可用于任一指令（比 WGSL 宽）；`cull_distance` / `point_coord` / `@subgroup_size` 不在表内；`clip_distances` 不查 `max_clip_distances`；IR 指令不携带 span。
- **v0.9.0：`usage_scope` 资源使用兼容层（wgpu-core 资源跟踪的第一片）。** 新模块 [`src/usage_scope.rs`](src/usage_scope.rs)（1,039 行）：16 个 `BufferUses`（`u16`，位 0–15）与 19 个 `TextureUses`（`u32`，位 0–18）手写 bitflags，`INCLUSIVE` / `EXCLUSIVE` / `KNOWN` 与 `wgpu-types` 31.0.1 同名同序（`QUERY_RESOLVE` / `ACCELERATION_STRUCTURE_QUERY` 不在 buffer 的任何掩码里；texture 的 `UNINITIALIZED`、`DEPTH_WRITE`、`STENCIL_WRITE`、`TRANSIENT`、`COMPLEX`、`UNKNOWN`、`DEPTH_SAMPLED`、`STENCIL_SAMPLED` 也不在）。`is_invalid` 是上游 `ResourceUses` 默认规则 `any(exclusive) && bits().count_ones() != 1`；`TextureUses::is_invalid` 另加 depth/stencil 覆盖——含 `DEPTH_WRITE` / `STENCIL_WRITE` 且 count != 1 时只有七个 `valid_ds` 组合有效（两项 write、write + 另一 aspect read、再加 `RESOURCE` 与匹配的 `*_SAMPLED`）。`UsageScope` 用两个 `BTreeMap<u64, …>` 保存 whole-resource 状态：`new` / `add_buffer` / `add_texture`（与当前状态 union 后按 `is_invalid` 判定，冲突时该项不变）、`merge`（先 buffer 后 texture，各按 id 升序；首个冲突即返回，之前已合并项保留、之后不访问）、`query_buffer` / `query_texture`、`buffer_entries` / `texture_entries`、`clear`、`is_empty` / `len` / `buffer_len` / `texture_len`。错误是 `ResourceUsageCompatibilityError::{Buffer { buffer_id, invalid_use }, Texture { texture_id, invalid_use }, UnsupportedTextureUses { texture_id, uses }}`；`InvalidUse<T> { current_state, new_state }` 记录冲突前状态与新状态（untracked 的非法首用把 `strict_assert!` 全化为 `current_state == empty()`），`exclusive_uses()` 给出 `(current | new) & EXCLUSIVE`，`resource_kind()` / `resource_id()` / `is_conflict()` / `is_unsupported()` 无需模式匹配。输入门控（port 新增）：texture 的未知位与 `TRANSIENT` / `COMPLEX` / `UNKNOWN`（`SCOPE_UNSUPPORTED`）在改动任何状态前报 `UnsupportedTextureUses`，`is_supported_scope_input()` 查询；buffer 全部 16 位都已知。位标志按 bitflags 2.x 语义（`from_bits` / `from_bits_truncate` / `from_bits_retain`、`complement` 按 `KNOWN`、`is_all() == contains(KNOWN)`，phase-11 F1 已修）。已记录边界：**whole-resource**——没有 per-mip / per-layer selector、`ComplexTextureState`、tracker / `TrackerIndex` / `Arc` / `ResourceMetadata`、ordered-use 掩码、HAL transitions、command / bind-group / render-bundle 状态或 pool；资源 id 是调用方 `u64`；没有 `Display` / `Error` 实现与格式化消息；`ResourceUses` trait 写成 inherent 方法；`BTreeMap` 保证 id 升序；验证路径不使用闭包、iterator 适配器、排序、`unwrap` / `expect` / `panic!`。
- **WGSL 前端：从词法/语法走到语义，但不是 naga 移植。** v0.4 的 `wgsl_lexer`（26 个关键字、146 个保留字、Unicode 13 XID、template-list discovery、带 span 的 `LexError`）与 `wgsl_parser`（手写递归下降、span-carrying AST、`MAX_RECURSION_DEPTH = 128`）仍是基础；lexer 有已记录的 naga-pin 偏离（hex f16、>128 位尾数、`LexError` 形态等），parser 对未知构造报 `UnsupportedConstruct`（`switch` 自 v0.7.0、module 指令自 v0.8.0 起已支持）。v0.5.0 按 WGSL 规范手写了三个语义层（**不是 naga 移植**）：`wgsl_semantics`（名字解析、类型系统、结构布局、表达式/语句类型检查、入口点结构）、`wgsl_interface`（入口点接口、built-in、插值 / `@invariant` / `@blend_src`、workgroup size、资源绑定、inter-stage）、`wgsl_const_eval`（`const` / `override` 求值）。**它们是「有用的 WGSL 子集」的检查器，不是完整 WGSL 验证器**：不做 uniformity/行为分析或 IR；override 以默认值近似；语义层自带的 mini const evaluator 只支持子集；扩展内建由 `enable` 门控（`primitive_index` 自 v0.8.0 起受门控，修复 phase-5 F3）；未知 built-in 报 `UnknownBuiltin`；也没有 naga differential。v0.4 的 `pass_query` 用 `QuerySetRef { id, info }` + `QueryFeatureToggles`，`pipeline_limits` 用 `PipelineVertexProcessor::{Vertex, Mesh}` + `strict_webgpu_compliance` 布尔。
- **与上游的刻意差异**（均有测试与文档）：省略 `label` 与设备/日志；`view_formats` 作为单独参数传入，使描述符不带生命周期；`Features` / `DownlevelFlags` 使用本地 bit 位（命名常量才是 API，整数字面量不保证稳定）；两个上游可达 panic 被全化成显式错误（`UnsupportedFormatAspect` / `InvalidFormatAspect`、`InvalidBlockDimensions`）；`subsampling_factors` 对非法 plane 返回 `(1,1)` 而不是 panic；`pass` 的 `bytes-per-sample` 对非颜色/压缩格式返回 `UnsupportedTargetFormat` 而不是 panic，`multiview_mask` 的 `Some(0)` 与 ≥32 层做了全化处理。完整清单见 [`ARCHITECTURE.md`](ARCHITECTURE.md) 与 [`docs/rattle-port-guide.md`](docs/rattle-port-guide.md)。

## 验证与证据

先看全貌——**三层证据回答三个不同的问题，不能互相替代**。**v0.9.0 是新增 `usage_scope` 资源跟踪兼容层的 MINOR 版本**：`src/` 已变（`607d13dd…` → `53b190ba…`）、smoke 也变了（`115eca05…` → `077af64e…`），所以 stage 1 与 `--proved` 都**重新跑过**；审计 F1 修复前 `e3567ce8…` 的 15:13 stage-1 / proof 尝试已作废。`tools/rattle-wasm`、wasm 与 JS labs 仍**不在证明包里**。

| # | 实际执行的是什么 | 结果 | 它能说明什么 |
|---|---|---|---|
| 1 | `cargo test --locked`（Rust 1.88 影子套件） | **2031 passed / 0 failed / 4 ignored**（2021 unit/integration + 10 passed doc-tests） | 规则、检查顺序与错误载荷与固定上游一致（差分测试 + 独立 oracle） |
| 2 | 原生 arm64 Rattle **stage 1** 编译 + smoke | 编译、链接通过；smoke ELF 4,799,616 B（`d2feec7b…`），qemu 下 exit 0 | 源码能被 Rattle 前端解析、类型检查并降级；这是一次实际运行，**不是证明** |
| 3 | 官方 full Rattle **`--proved`**（x86-64 Linux，qemu 下） | **1292 s**；proved ELF **2,434,704 B**，SHA-256 `87073224…`，qemu 下 exit 0 | 对证明包（36 个模块 + smoke main，37 个文件）的 Rust 方言**内存安全 verdict** |

表里的 qemu 指 arm64 Alpine Linux 虚拟机里的 `qemu-x86_64`。下面逐层展开。

### 1. Cargo 影子套件：2031 个测试

`cargo test --locked` 在 Rust 1.88 上得到 **2031 passed、0 failed、4 ignored**，无编译警告：其中 **2021** 个 unit/integration 测试（47 个 target，含新增的 `usage_scope_tests` 42 个 owner 测试与 `phase11_audit` 15 个 probe）与 **10** 个通过的 doc-test（`wgsl_lexer` 3 个、`wgsl_parser` 1 个、`wgsl_semantics` 1 个、`wgsl_interface` 1 个、`wgsl_const_eval` 1 个、`naga_ir` 1 个、`wgsl_lower` 1 个、`wgsl_pipeline` 1 个）。四个被忽略的分别是 `src/view.rs`、`src/pass.rs`、`src/pipeline_layout.rs` 与 `src/pipeline_limits.rs` 里上下文文档中的 `ignore` doc-test 示例，不是失败用例。与 v0.8.0 相比，owner 套件 +42（新增 `usage_scope_tests` 42），`phase11_audit` +15；`phase9_audit` / `phase10_audit` 数量不变（8 / 12，仅刷新版本探针）；其余不变。`tools/rattle-wasm` 的 12 个测试与 250 项 headless-Chrome 检查不计入这 2031。

| 类别 | 测试目标（数量） | 小计 |
|---|---|---:|
| 不依赖 oracle 的单元测试 | `unit`（`src/tests.rs`，Rattle 也能编译）14 | 14 |
| 对 crates.io `wgpu-types` 31.0.1 的差分 | `format_oracle` 6、`extent_oracle` 7、`copy_oracle` 19、`limits_oracle` 15、`format_features_tests` 22（穷举） | 69 |
| 规则 / 边界 / 黄金向量 | `validation_tests` 80、`view_tests` 82、`vertex_tests` 67、`bind_group_tests` 102、`copy_command_tests` 53、`pipeline_tests` 82、`sampler_tests` 21、`copy_range_oracle` 26、`pass_tests` 166、`bind_group_resource_tests` 155、`pipeline_layout_tests` 49、`query_tests` 35、`command_tests` 73、`attachment_overlap_tests` 70、`pass_query_tests` 50、`pipeline_limits_tests` 11、`wgsl_lexer_tests` 80、`wgsl_parser_tests` 71、`wgsl_semantics_tests` 78、`wgsl_interface_tests` 59、`wgsl_const_eval_tests` 109、`naga_ir_tests` 43、`wgsl_lower_tests` 27、`naga_validate_tests` 74、`wgsl_emit_tests` 39、`wgsl_pipeline_tests` 22、`usage_scope_tests` 42 | 1766 |
| 独立审计 oracle | `validation_oracle` 21、`phase1_audit` 10、`phase1_batch2_audit` 9、`phase1_final_audit` 5、`phase2_audit` 6、`phase3_audit` 7、`phase4_audit` 10、`phase5_audit` 18、`phase6_audit` 26、`phase7_audit` 13、`phase8_audit` 12、`phase9_audit` 8、`phase10_audit` 12、`phase11_audit` 15 | 172 |
| 通过的 doc-test | `wgsl_lexer` 3、`wgsl_parser` 1、`wgsl_semantics` 1、`wgsl_interface` 1、`wgsl_const_eval` 1、`naga_ir` 1、`wgsl_lower` 1、`wgsl_pipeline` 1 | 10 |
| **合计** | 47 个测试目标 + doc-tests | **2031** |

这套测试的分量在后面三类：

- **对上游的差分**：`format_oracle` 遍历全部 118 个格式取值与 6 种 aspect、`extent_oracle` 覆盖 118 个格式的 mip/物理尺寸、`copy_oracle` 把线性拷贝布局的每个字段与 `wgpu-types` 31.0.1 对比、`limits_oracle` 跑遍 61 个字段与三类默认值；`format_features_tests` 对 118 个格式 × 16 个 toggle mask × `TEXTURE_ATOMIC` 开/关做 3,776 次 `guaranteed_format_features` 对比，以及 118 × 7 个 aspect × 16 个 mask 的 13,216 次 `sample_type` 对比。对上游的差分合计达到百万次量级；上游只作为 **oracle（参照实现）**，不进入被移植的 crate。 v0.9.0 的 `usage_scope_tests` 另外对 `wgpu-types` 31.0.1 的 `BufferUses` / `TextureUses` 位表做差分：全部 16 + 19 个 flag 位与 `INCLUSIVE` / `EXCLUSIVE` / `KNOWN` 掩码一致，全部 65,536 个 buffer 与 524,288 个 texture 19 位模式的 `is_invalid` 对独立字面掩码 oracle 一致，并逐项对比 bitflags 2.x 风格 API。
- **规则与顺序**：每个错误变体都有对应输入，多个规则同时被违反时断言的是上游**最先**触发的那一个。`copy_range_oracle` 没有 `wgpu-core` 依赖，用的是从上游实现与 WebGPU 规范逐条推导的黄金向量。
- **独立 oracle**：`phase1_audit`、`phase1_batch2_audit`、`phase1_final_audit` 由不参与实现的审计者写成，用第二套实现做随机抽样核对（仅这几份就约 24.5 万个随机/抽样样本）；`phase2_audit` 是 6 个定向 probe，覆盖新模块的优先级与成功路径；`phase3_audit` 是 7 个 probe（6 组定向 probe + 1 个 1,500 次随机 identity 列表的朴素集合模型）；`phase4_audit` 是 10 个 probe（转写 naga 的 lexer 测试向量、数值边界、lexer/parser、pass-query 状态机、pipeline limits、mesh/task 命令）；`phase5_audit` 是 18 个 probe（WGSL 规范基线的 const-eval 运算符/转换/向量/内建、interface 的 built-in/location/workgroup/插值/绑定/inter-stage、semantics 的类型/布局/作用域/表达式/语句/入口点、`@must_use`，以及 F1/F10 修复后的复核）；`phase6_audit` 是 26 个 probe（naga 31 表比较、lower→validate round-trip、手写 valid/malformed IR、F1/F2 修复后的复核）；`phase7_audit` 是 13 个 probe（15 shader 往返语料与比较链/位移链回归、i32::MIN 稳定性、常量值保真、emit error kind、确定性与缩进、gallery 静态接线与版本文件检查、F1/F2 复核）；`phase8_audit` 是 12 个 probe（`switch` parser 形式/span/错误、语义接受/拒绝规则、lowering IR 形状、roundtrip 稳定性（24 shader + 7 clause 构造 + 6 数值边界）、emit 文本、clause 局部临时量与捕获顺序、pipeline stage 归属、版本文件检查）；`phase9_audit` 是 8 个 probe（v0.7.1 版本纪律、wasm 产物 ABI 与大小/导出、WGSL Compiler Lab 静态接线、六页签 Validation Lab 与 45 个预设、F1 byte-cost 回归、rattle-wasm crate / build 脚本契约、core/proof 原样沿用、wgsl-lab 文档与链接）；`phase10_audit` 是 12 个 probe（模块指令的 parser 形式与 16 类错误、语义接受/拒绝规则、扩展内建门控（semantics + interface）、`@blend_src`/`@diagnostic`/标量类型等已记录省略、lowering 的 `Module::directives` 与 IR 内建、validator 的指令顺序与 capability 门控、18 个 roundtrip 用例、emitted 文本 / comma 拆分 / 别名、pipeline stage 归属与 emit 错误、v0.8.0 版本纪律）；`phase11_audit` 是 15 个 probe（buffer / texture 位表与掩码、65,536 + 524,288 个状态穷举 `is_invalid` 对独立字面掩码 oracle、七个 `valid_ds` 组合与 near-miss、输入门控与优先级、add / merge / query / clear、20,000 步随机模型差分、bitflags 对 `wgpu_types` 31.0.1 的 65,536 + 2^19 + 3,000 随机值差分、`is_all` F1 回归、版本 / 接线 / 证据探针）。它们**不调用**移植代码里的判定谓词，因此能发现「实现与自己的测试一起错」的情况。

审计者同时指出：除 `format_features` 的穷举差分以外，这些 oracle 是**有代表性的抽样**，不是对全部 `2^32` 用法掩码的穷举；边界与优先级由黄金向量钉住。完整清单与每个测试的意图在 [`tests/`](tests) 与十四份审计报告中。

**wasm / 前端测试（不计入上面的 2031）。** `cargo test --manifest-path tools/rattle-wasm/Cargo.toml` → **12 passed, 0 failed**（从 `docs/wgsl-lab.js` 抽 10 个预设；7-stage report、错误路径与 span、drift、raw ABI、version、directives 与 directive-gating 等）；`python3 tools/rattle-wasm/tests/browser_check.py` → **250 checks passed**（headless Chrome，0 console error）。phase-9 审计做过 12 份 wasm 与 native report 的**逐字节**对比、45/45 预设点击与 97 个手写 lab 差分（修复 F1 后 0 不一致）；v0.8.0 的 250 项 Chrome 验收覆盖 10 个预设与 directive artifacts（AST 的 `Enable` / `Diagnostic` 节点、semantics 的 `Module directives` 块、IR 的 directives、validation 的 `Module directives — 2 directives checked`）。v0.9.0 把 wasm 重建为 0.9.0（905,608 B / `90a2f040…`；10 预设、12 测试、250 项不变）；phase-11 审计复核了 wasm ABI、嵌入的 0.9.0 版本、12 个 wasm 测试、250 项 headless-Chrome 检查与静态 lab 接线。`tools/rattle-wasm` 不是 workspace member，根 `cargo test` 不会运行它。

### 2. 原生 arm64 macOS：stage 1 真的编译了它

上游 Rattle 假定 x86-64 Linux 主机（AVX2；bootstrap 需要 32 GiB 内存与 4–6 小时）。本仓库在 Apple M1 / arm64 macOS 上，用 `punnerud/rattle` 的 `arm64-macos` fork 预编译的 **stage 1** 编译器，把整条流程固化在 [`scripts/rattle-arm64/`](scripts/rattle-arm64)：

```sh
scripts/rattle-arm64/setup.sh      # 稀疏检出 arm64-macos fork + 固定 stage 1 release，逐项 SHA-256 校验
scripts/rattle-arm64/build.sh      # 原生 arm64 stage 1：src/、--tests bodies、smoke → x86-64 Linux ELF
scripts/rattle-arm64/run-linux.sh  # 在 arm64 Alpine Lima VM 的 qemu-x86_64 下运行 smoke ELF
scripts/rattle-arm64/prove.sh      # 官方 full Rattle 的 --proved（见下一节）
```

v0.9.0 这一轮的实际结果（`src/` tree hash `53b190ba…`，smoke 源码 tree hash `077af64e…`）：

- stage 1 **解析、类型检查并降级**了 `src/`（36 个模块）、`--tests` 测试体与 smoke main；`interface`、`object --baseline`、`link` 全部退出 0。本轮完整重建 154 s（`wgpu_rattle` 4 步 146 s + smoke 3 步 5 s；library 14 步 cached）。
- 产出的 **smoke ELF** 为 4,799,616 字节的 x86-64 Linux static-pie，SHA-256 `d2feec7b09170d093b0a862217d6e4ad6f3a20b9d804489a4a0108ab9b2c4f09`、BuildID `438500924fc59662`；在 arm64 Alpine 3.24.4 的 Lima VM 里用 `qemu-x86_64` 11.0.5 运行，**退出码 0**。扩展后的 smoke 在同一 `interface_source` 上走完 `check_module` → `lower_module` → `validate_module` 之后，调用 `wgsl_pipeline::compile_wgsl`（parse → semantics → lower → validate → emit 全链路，失败返回 123），再对一段 u32 `switch`（多 selector + `default`）调用 `roundtrip_wgsl(switch_source)` 并要求 `is_stable()`（失败或不稳定返回 124）；随后对 `enable primitive_index;` + `diagnostic(off, derivative_uniformity);` 的 fragment 调用 `roundtrip_wgsl(directive_source)` 并要求 `is_stable()`（失败返回 125），并确认无 `enable` 的同一 fragment 的 `compile_wgsl` **必须失败**（否则返回 126）；v0.9.0 的 usage-scope block 新建 `UsageScope`，加入 buffer 1 的 `UNIFORM | VERTEX` 与 texture 1 的 `RESOURCE | DEPTH_READ` 并确认 query 结果与 `is_empty()`，再要求 `add_buffer(1, COPY_DST)` 与 `add_texture(1, COLOR_TARGET)` 均返回冲突且两项状态保持不变（否则返回 128；正向检查失败返回 127），最后 `clear()` 并确认 scope 为空；此外还有上一批的 `check_module` + `evaluate_module_constants` 与 `validate_shader_interface` 等入口。

**v0.9.0 重新构建并再次运行。** `src/` 树为 `53b190ba…`、smoke 源码为 `077af64e…`（smoke main 728 行 / 24,036 B），这是 v0.9.0 的 154 s 构建（`summary.txt` date `2026-12-21T07:21:14Z`，即 CST 2026-12-21 15:21:14）。独立审计复核 `build/rattle-arm64/SHA256SUMS` **31/31 OK**，并在 qemu 下重跑该 smoke ELF → **exit 0**。审计 F1 修复前 `e3567ce8…` 的 15:13 stage-1 / proof 尝试已作废（见 phase-11 review §9.1）。

**这一层证不了什么，也要说清楚**：stage 1 编译器没有 verdict 步骤（它自己也是以未证明状态发布的），`--tests` 的测试体只是被编译、没有被执行；输出是 x86-64 Linux ELF，不能在 arm64 上原生运行，只能经 qemu 执行。所以「原生 arm64 stage 1 编译通过」证明的是 **Rattle 前端接受这份源码并成功降级/链接**，外加一次 smoke 实际运行；**内存安全 verdict 来自下一节的 full Rattle**。完整命令、校验和与目标限制见 [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md)。

### 3. 官方 full Rattle `--proved`：1292 秒换来的一份内存安全判定

官方发布的完整 Rattle（`rattle-3237c1496`，对应上游 commit `3237c1496…`）是 x86-64 Linux 程序。`prove.sh` 在同一个 arm64 Alpine VM 里用 qemu 运行 `rattle-run --proved --build-only --threads 2`，对象是一份**单 crate 证明包**：

- 36 个 `src/*.rs` 模块（与 v0.9.0 的 `src/` **逐字节一致**，tree `53b190ba…`）＋ 由 [`tools/rattle-smoke/src/main.rs`](tools/rattle-smoke/src/main.rs)（728 行 / 24,036 B）生成的 `main.rs`（26,087 B），共 **37 个 `.rs` 文件**，tree hash `a7d6cd90…`。
- 证明包**不包含** `src/lib.rs` 与 `src/tests.rs`，也不包含 `tests/` 下的 Cargo 集成测试。

v0.9.0 这一轮（2026-12-21）的结果：

| 项目 | 值 |
|---|---|
| `rattle-run --proved --build-only --threads 2` | **exit 0，1292 s**（实际耗时 21m32.154s） |
| proved ELF | **2,434,704 字节**，x86-64 static-pie，BuildID `bc2cdf68fe6ef467` |
| proved ELF SHA-256 | `870732245d65eecc94c0fe193f817bd845d56ceaa72f656c6d69d9c218198676` |
| qemu-x86_64 运行 | exit 0（lead 的脚本与独立审计者分别运行） |
| 证明产物 | theorem 299,055,555 B（SHA-256 `df2cfb20…`）；`proof/SHA256SUMS` 262/262 校验通过 |
| 可达性 | proved ELF 含 **999 个 `proof_wgpu::` 符号**（v0.8.0 为 994）——**部分可达**，见下（F7） |

**它证明了什么。** Rattle 对这份 37 文件 Rust 方言 bundle 给出的是**内存安全 verdict**：在 Rattle 的检查模型下，bundle 中的算术、边界与借用是安全的。这是这个项目目前能拿到的最强机器检查结论，而且它覆盖的是整个证明包的全部路径，不只是测试跑到的那些。

**v0.9.0 的 proof 是新跑的，不是沿用。** `src/`（新增 `usage_scope`）与 smoke 都在 v0.9.0 变化（`53b190ba…` / `077af64e…`），所以证据必须重跑；审计 F1 修复前 `e3567ce8…` 的 15:13 stage-1 / proof 尝试被作废。独立审计重新生成证明包（`a7d6cd90…`，37 文件 / main 26,087 B），复核 `proof/SHA256SUMS` **262/262 OK**，并在 qemu 下重跑 proved ELF → **exit 0**。v0.9.0 的 wasm、Compiler Lab 与 JS labs 仍不在证明包里。

**关于可达性（F7）。** proved ELF 的 999 个 `proof_wgpu::` 符号（`wgsl_parser` 90、`wgsl_semantics` 187、`wgsl_interface` 48、`naga_ir` 32、`wgsl_lower` 149、`naga_validate` 100、`wgsl_emit` 87、`wgsl_pipeline` 10、`usage_scope` 5）说明 v0.9.0 的 `usage_scope` 已被编译进来；smoke 的新调用只有：`UsageScope::new()` 加入 buffer 1 的 `UNIFORM | VERTEX` 与 texture 1 的 `RESOURCE | DEPTH_READ`，查 query 与 `is_empty()`，拒绝 `add_buffer(1, COPY_DST)` 与 `add_texture(1, COLOR_TARGET)` 并确认状态保留，最后 `clear()` 并确认空（失败哨兵 127 / 128）。所以只跑了一条 inclusive 累积路径、两条 exclusive 冲突路径与一次 clear；65,536 个 buffer / 524,288 个 texture 状态的 `is_invalid` 穷举、七个 `valid_ds` 组合、`merge` 的顺序与部分合并、`UnsupportedTextureUses` 输入门控、`is_all` 的 F1 路径、query / entries / 长度 / 克隆等只在 theorem、owner tests 与 15 个审计 probe 中。更早轮次的 F9 / F2 残留（`validate_query_use`、`validate_draw`、indirect、`validate_render_pass_attachment_overlaps`、`validate_inter_stage` 等）也仍在。不是代码缺陷；这是八轮证据已记录的覆盖 caveat（见[验证与证据](#验证与证据)）。

**它没有证明什么。** 它不是功能正确性证明，不是终止性或 panic-freedom 证明，也不是 AnTT 的 `requires` / `ensures` 契约证明——目前 `specs/` 与 `proofs/` 是空的，证明义务写在 [`docs/verification-plan.md`](docs/verification-plan.md)。2031 个 Cargo 测试与 `src/tests.rs` 不在证明包里（`tools/rattle-wasm` 的 12 个测试也不在）；smoke 主要执行**合法输入**的路径（另有两条冲突负例），非法路径大多由 theorem 覆盖、而不是被 qemu 执行到；stage 1 编译本身没有 verdict；完整 Rattle 是跑在 qemu 下的 x86-64 程序，也不是原生 arm64 代码生成。

**关于虚拟机与 preflight。** v0.2 的 292 s 证明在成功前曾有两次失败尝试（1 秒的内联 `wgpu_rattle::` 路径编译错误；一次在 2 GiB VM 上于 theorem 阶段被 OOM 杀死，exit 137、397 s），之后 VM 被扩到 4 vCPU / 6 GiB，`prove.sh` 也加入了内存 preflight。v0.3 在 6 GiB 上 400 s 成功，v0.4 在 8 GiB 上 524 s 成功，v0.5.0 在 12 GiB 上 792 s 成功，v0.6.0 在 12 GiB 上 1150 s 成功，v0.6.1 在 12 GiB 上 1205 s 成功，v0.7.0 在 12 GiB 上 1218 s 成功（v0.7.1 沿用），v0.8.0 在 12 GiB 上 1279 s 成功；`prove.sh` 的阈值随后提高到 **11,000,000 kB**，新建 VM 的说明为 `--cpus=4 --memory=12`。v0.9.0 的 proof 同样在 **4 vCPU / 12 GiB** 上运行：guest MemTotal 12,231,984 kB（~11.67 GiB），本轮 preflight 行是 `VM memory preflight: guest MemTotal 12231984 kB (~11.67 GiB) >= 11000000 kB; OK`（阈值已是 11,000,000 kB；低于则 exit 2 并打印扩容命令，不会自动改 VM；`--preflight` 只跑 VM/工具/内存检查）。v0.9.0 的 proof-summary date 为 `2026-12-21T07:23:55Z`（CST `2026-12-21 15:23:55`），host real 21m32.154s。本轮 stage 1（154 s，`summary.txt` date `2026-12-21T07:21:14Z`）与 proof 均基于审计 F1 修复后的最终 `src/` `53b190ba…`；早前 `e3567ce8…` 的 15:13 stage-1 / proof 尝试已被弃用。

所有 SHA-256、日志、历史归档与逐条限制见 [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md)；独立审计对这轮证据的逐项复核见 [`docs/phase11-review.md`](docs/phase11-review.md) 第 10 节。v0.8.0 的 proof 归档在 `phase-10/`；v0.7.1 沿用 v0.7.0 的 proof 归档在 `phase-9/`；更早的 v0.6.1（`phase-7/`，只保留记录/日志）、v0.6.0（`phase-6/`）、v0.5.0（`phase-5/`，只保留记录/日志）、v0.4（`phase-4/`）、v0.3（`phase-3/`）、v0.2（`next-batch/`）与 v0.1.0（`final-batch/` 等）的 proof 归档都在 `build/rattle-arm64/proof/` 下（部分早期归档未保留二进制，见 `proof/README.txt`）。

### 4. 独立审计：十四份报告、已修复缺陷与已关闭缺口

代码不能自己说了算。仓库保留了十四份由**独立审计者**（不参与实现，只写报告与自己的审计测试：`tests/validation_oracle.rs`、`tests/phase1_*_audit.rs`、`tests/phase2_audit.rs`、`tests/phase3_audit.rs`、`tests/phase4_audit.rs`、`tests/phase5_audit.rs`、`tests/phase6_audit.rs`、`tests/phase7_audit.rs`、`tests/phase8_audit.rs`、`tests/phase9_audit.rs`、`tests/phase10_audit.rs`、`tests/phase11_audit.rs`）完成的逐规则复核——phase 0 一份，phase 1 三轮（batch 1、batch 2、final）各一份，phase 2、phase 3、phase 4、phase 5、phase 6、phase 7、phase 8、phase 9、phase 10、phase 11 各一份：

| 文档 | 审计对象 | 结论 |
|---|---|---|
| [`docs/conformance-review.md`](docs/conformance-review.md) | phase 0：extent、format、limits、flags、texture、buffer、binding、copy | 逐条规则对照上游；无功能缺陷；记录 Rattle 兼容性与覆盖缺口 |
| [`docs/phase1-review.md`](docs/phase1-review.md) | phase 1：limits 运算、copy range、sampler | 无功能缺陷；独立 oracle 40,000 个 copy-range + 20,000 个 sampler 样本 0 不一致；复跑 `--proved` 并比对 ELF |
| [`docs/phase1-batch2-review.md`](docs/phase1-batch2-review.md) | batch 2：texture view、vertex layout、bind-group layout、dynamic offsets | **发现 1 个真实缺陷 B2-1**；修复后复验；独立 oracle 0 不一致 |
| [`docs/phase1-final-review.md`](docs/phase1-final-review.md) | final batch：bind 计数/数组/accel/external、四条 copy command、pipeline state、demo | 无 accept/reject 或错误载荷缺陷；复核 619 tests、336 s / 295,592 B 的证明与 demo（v0.1.0 快照）；遗留项均为 Low/Info |
| [`docs/phase2-review.md`](docs/phase2-review.md) | phase 2（next batch）：render pass、bind-group resources、format features、Render Lab、中文 README | 无 accept/reject 或错误载荷缺陷；6 个独立 probe 测试全过；`format_features` 的穷举差分与 pinned 上游一致；复核 292 s / 360,896 B 证明；遗留项为已文档化的缺口与工具链注记 |
| [`docs/phase3-review.md`](docs/phase3-review.md) | phase 3：pipeline layout、query、command state、attachment overlap、Render Lab / 中文 README 状态 | 无 accept/reject、顺序或 payload 缺陷；7 个独立 probe（含 1,500 次随机 identity 的 overlap 集合模型）全过；F2 关闭；复核 400 s / 383,480 B 证明；F9 记录部分可达性 |
| [`docs/phase4-review.md`](docs/phase4-review.md) | phase 4：WGSL lexer / parser、pass-query 状态机、pipeline limits、mesh/task 命令、README 清洁度 | 无 accept/reject、payload 或顺序缺陷；10 个独立 probe（含 naga lexer 测试向量转写与 parser probes）全过；F3 关闭；复核 524 s / 635,912 B 证明；F9 记录部分可达性 |
| [`docs/phase5-review.md`](docs/phase5-review.md) | phase 5：WGSL 语义（名字解析/类型检查/布局）、入口点接口、常量求值、0.x 版本与 README | **发现 2 个真实缺陷 F1（const-eval 运算符类型规则）与 F10（内建/构造函数 `@must_use` 未强制）**；均已修复、补测并复验；18 个独立 probe 全过；复核 792 s / 1,332,712 B 证明；F2 记录部分可达性 |
| [`docs/phase6-review.md`](docs/phase6-review.md) | phase 6：Naga 风格 IR、WGSL→IR lowering、IR validator、0.x 版本与 README | **发现 2 个真实缺陷 F1（shadowed `let`/别名 → `DuplicateNamedExpression`）与 F2（`BuiltIn::Position { invariant }` 在 `EntryPointInfo` 中被规范化）；均已修复、补测并复验；26 个独立 probe 全过；复核 1150 s / 2,143,080 B 证明；F9 记录部分可达性 |
| [`docs/phase7-review.md`](docs/phase7-review.md) | phase 7：IR→WGSL emitter、往返 pipeline、Render Lab 四场景 gallery、VERSION / 版本纪律 | **发现 2 个真实缺陷 F1（module-scope 比较链 / 位移链缺少括号）与 F2（module-scope i32::MIN 往返漂移）；均已修复、补测并复验；13 个独立 probe 全过；复核 1205 s / 2,323,616 B 证明；F8 记录部分可达性 |
| [`docs/phase8-review.md`](docs/phase8-review.md) | phase 8：WGSL `switch` / `case` / `default` 端到端、0.7.0 版本与 README | **未发现功能缺陷**；12 个独立 probe（parser / semantics / lowering / emit / roundtrip / pipeline）全过；F1–F8 为 INFO / 证据 caveat；复核 1218 s / 2,362,336 B 证明；F7 记录部分可达性 |
| [`docs/phase9-review.md`](docs/phase9-review.md) | phase 9：真 wasm WGSL Compiler Lab、三个新 Validation Lab、VERSION 0.7.1 / 文档 | **发现 1 个真实缺陷 F1（Render Pipeline Lab 的 `target_pixel_byte_cost` 4→8）**，已修复、补测并复验；8 个独立 probe 全过；wasm 与 native report 12 份逐字节一致、195 项 headless-Chrome 检查、45/45 预设点击；复核 proof 原样沿用（1218 s / 2,362,336 B）；F7 记录沿用证明与可达性不变 |
| [`docs/phase10-review.md`](docs/phase10-review.md) | phase 10：WGSL 模块指令 / 扩展门控内建、IR 指令、validator capability 门控、VERSION 0.8.0 / 文档 | **发现 1 个真实缺陷 F1（`Capabilities` 无 `SUBGROUP`，`subgroups` 内建未被 capability 门控）**；已修复、补测并复验；12 个独立 probe 全过；parser 16 类语法错误、语义 / 接口 gating、18 个 roundtrip 用例、validator 顺序、12 个 wasm 测试 / 250 项 Chrome 检查；复核新 154 s stage-1 与 1279 s 证明；F7 记录新证据与可达性 |
| [`docs/phase11-review.md`](docs/phase11-review.md) | phase 11：usage-scope 兼容层（`BufferUses` / `TextureUses`、`is_invalid`、`UsageScope`）、wasm / VERSION 0.9.0 / 文档 | **发现 1 个 LOW 契约缺陷 F1（`is_all()` 曾为 `self == KNOWN`，应 `contains(KNOWN)`）**，已修复、补测并复验；15 个独立 probe 全过；65,536 + 524,288 个状态穷举、七个 `valid_ds` 组合、20,000 步随机模型差分、bitflags 对 `wgpu_types` 31.0.1 差分 0 不一致；wasm 905,608 B / `90a2f040…`、10 预设、12 wasm 测试 / 250 Chrome 检查；复核新 154 s stage-1 与 1292 s 证明；F2–F8 为 INFO / 证据 caveat |

**F2 的关闭方式（overlap helper）。** phase-2 审计记录的 F2（`validate_render_pass` 没有 texture identity，因而接受同一 texture/mip/layer 的附件别名）在 v0.3 由 [`src/attachment_overlap.rs`](src/attachment_overlap.rs) 关闭：调用方以 `AttachmentIdentity`（`texture_id` 取代 tracker index）传入 identity，`validate_color_attachment_overlaps` 精确复刻上游的 color + resolve 重叠集合（depth-stencil 不参与），`validate_render_pass_attachment_overlaps` 是 port 扩展、把 depth-stencil 也纳入（**比上游更严格**；要精确上游行为时用 color helper）。**`pass.rs` 未改**：`validate_render_pass` 本身仍不查 overlap，调用方必须在与 pass 错误顺序一致的位置、用同一批 identity 调 helper。该模块的 1,500 次随机朴素集合模型与多组定向 probe 全过。

**phase-3 F3 的关闭（pass-query 状态机）。** phase-3 审计留下的 F3（`query.rs` 只验证单次 query use，没有 pass 内 begin/end 状态机）由 v0.4 的 [`src/pass_query.rs`](src/pass_query.rs) 关闭：`QueryUseError::{AlreadyStarted, AlreadyStopped, MissingEnd}` 现在会真正产生；render 的 used-query map、两个分开的 active slot、`MissingEnd` 顺序（occlusion 先于 pipeline statistics）、compute pass 的 `MissingEnd` quirk、`apply_pass_timestamp_writes` 的标记时机都在 `PassQueryState` 里建模。残余：`reset_queries` 的硬件 reset run 与 HAL 调用仍未做，`finish` 非 consuming（phase-4 F2）。

**phase-8：`switch` 端到端，无功能缺陷。** 独立审计的 12 个 probe 覆盖 `switch` parser 形式 / span / 8 类语法错误、语义的 26 个合法形式与 29 + 6 条拒绝规则、lowering 的 IR 形状（多 selector 展开、`default` 顺序、常量折叠）、emit 文本与 24 + 7 + 6 个 roundtrip 用例、clause 局部临时量 / 捕获顺序、pipeline 的 stage 归属与版本检查；没有发现 accept/reject、IR 值、控制流目标或 roundtrip 稳定性缺陷。`phase4_audit` 里旧的 `switch → UnsupportedConstruct` 断言已由 owner 正当替换为 switch-AST probe（审计者复核）；`phase7_audit` 的版本探针由审计者改指 0.7.0（策略不变量未变）。仅有 INFO 记录：F1（case selector 受语义层 mini evaluator 限制：`case A[1]:` / `case bitcast<i32>(2u):` 被拒）、F2（带默认值的 override 可作 case selector）、F3（switch 的保守 return 分析）、F4（多 selector 展开的 canonicalisation）、F5（`i32::MIN` 的 case 拼写）、F7（可达性 caveat）。

**phase-9 的真实缺陷：F1（已修复并复验）。** Render Pipeline Lab 的 `target_pixel_byte_cost` 把 `Rgba8Unorm` / `Rgba8UnormSrgb` / `Bgra8Unorm` 写成 4，而 Rust `src/pipeline.rs` 是 8——于是 `bytes-per-sample` 合计与判定和上游不一致（如 5×`Rgba8Unorm`：JS 以 20 B 接受，Rust 以 `TooManyBytesPerSample { total: 40, limit: 32 }` 拒绝；9 个 target 去掉一个的翻转也是错的）。修复把 `docs/labs.js` 的 `byteCost` 改为 8，并更新 5×=40 / 8×=64 两个预设与 `docs/demo.md`；补了 `labs_byte_cost_regression_probe`。复验：43 个 pipeline 差分 0 不一致、12 行 format 表一致、45/45 预设点击通过。除此之外 phase 9 没有别的功能缺陷；F2–F8 为 INFO / 证据 caveat（wasm32 `-A arithmetic_overflow`、owner 差分 harness 未入库、labs 是 JS 镜像、build 脚本 export 检查范围、版本状态、proof 沿用与可达性、审计范围）。

**phase-10 的真实缺陷：F1（已修复并复验）。** 新 validator capability 工作里 `Capabilities` 没有 `SUBGROUP` 位，四个 `subgroups` 内建也未被 capability 门控——于是 `ValidationOptions::wgsl_core()`（capabilities 为 `NONE`）会接受使用 `@builtin(subgroup_size)` 的模块，而 `primitive_index` / `clip_distances` / `linear_indexing` 在同一选项下都报 `MissingCapability`。修复：新增 `Capabilities::SUBGROUP = 1 << 19`，把 `SubgroupSize` / `SubgroupInvocationId` / `SubgroupId` / `NumSubgroups` 映射到它，并扩展 `ALL` / default；补了 2 个 owner 测试。复验：`wgsl_core()` → `MissingCapability`（消息点名 `SUBGROUP`），显式 `SUBGROUP` / `ALL` / default → OK；`primitive_index` / `clip_distances` / `linear_indexing` 的门控不变。F1 修复把 `src/` 从 `24d9c614…` 变成 `607d13dd…`；23:52 的 stage-1 / proof 因此作废，最终 stage-1 154 s 与 1279 s 的 proof 都基于 `607d13dd…`。除此之外 phase 10 未发现其它功能缺陷：12 个独立 probe 覆盖 parser 16 类错误、语义规则、扩展内建门控（semantics + interface）、IR 指令、validator 顺序与 capability、18 个 roundtrip 用例、pipeline stage、0.8.0 版本；F2–F8 为 INFO / 证据 caveat（`@diagnostic` 属性不建模、文档化 WGSL 偏差 / 省略、phase9 探针刷新、wasm 数字瞬态、测试计数、新证据与可达性、审计范围）。

**phase-11 的真实缺陷：F1（LOW，已修复并复验）。** 新的位标志 API 里 `is_all()` 实现成 `self == KNOWN`；于是 `TextureUses::from_bits_retain(0x80000 | all()).is_all()` 返回 `false`，尽管每个已知标志都置位——这违反了文档的 “True when every known flag is set” 与 bitflags 2.x 的 `is_all() == contains(all())` 语义（只有保留未知位这条路可达；usage scope 会把这类输入拒掉，所以没有 accept/reject 或兼容性影响）。修复：`BufferUses` / `TextureUses` 的 `is_all()` 都改成 `self.contains(Self::KNOWN)`，并补了 `is_all_ignores_retained_unknown_bits_like_bitflags_2` 回归测试（owner 套件 41 → 42）。复验：回归 probe 通过；对 `wgpu_types` 31.0.1 的完整 bitflags 差分（全部 65,536 个 buffer 值、2^19 个 texture 状态、3,000 个带未知位的随机 `u32`）0 不一致。修复把 `src/` 从 `e3567ce8…` 变成 `53b190ba…`，15:13 的 stage-1 / proof 作废，最终证据来自 `53b190ba…`。除此之外 phase 11 没有其它功能缺陷：15 个 probe 覆盖位表 / 掩码、65,536 与 524,288 个状态的 `is_invalid` 穷举、七个 `valid_ds` 组合、输入门控、add / merge / query / clear、20,000 步随机模型差分与版本 / 接线；F2–F8 为 INFO / 证据 caveat（whole-resource 等文档化限制、输入门控细节、审计探针刷新、测试计数、wasm 字节数不变但 SHA / 版本变、新证据与可达性、审计范围）。

**phase-5 F3 的关闭（v0.8.0）。** v0.5 审计记录的 F3 是 `wgsl_interface` 把 `primitive_index` 当作核心 fragment 输入（并接受 extension scalar types ungated）。v0.8.0 起 parser / semantics 支持 `enable` 指令，`wgsl_semantics` 与 `wgsl_interface` 都按 `enable primitive_index` 门控 `@builtin(primitive_index)`（缺则报 `BuiltinRequiresExtension`）；标量 `f16` / `f64` / `i64` / `u64` 仍不门控（有意省略、已文档化），因此 F3 的 `primitive_index` 部分关闭，标量类型部分保留为明确省略。

**phase-7 的两个真实缺陷：F1 与 F2（均已修复并复验）。** F1：module-scope 表达式里的链式比较 / 相等（`const I: bool = (1 < 2) == true;`）与链式位移（`(1 << 2) << 3`）在 emit 时丢了 WGSL 语法 / 本 parser 要求的括号，产出 `1i < 2i == true` 这种无法重新解析的 WGSL（`roundtrip_wgsl` 在 Parse 失败）；修复把六个比较运算符归入同一个非结合优先级类、位移归入另一类，并对两边操作数加括号（30 个 emitter 测试，25→30）。F2：module-scope 的 `-2147483648` 第一次 re-emission 会从 `-((-2147483647i - 1i))` 漂成 `-(-2147483647i - 1i)`（一处未文档化的规范化）；最终修复为直接 emit 值保真的抽象字面量 `-2147483648`（temp 路径仍用 `bitcast<i32>(2147483648u)`），双向 `ConstInfo.value` 都是 `Some(I32(i32::MIN))`。两项都由 `phase7_audit` probe 复验。

**phase-6 的两个真实缺陷：F1 与 F2（均已修复并复验）。** F1：`wgsl_lower` 把同一函数内所有 `let` / `const` 的源名直接登记进 `named_expressions`，而 IR 没有作用域——于是合法的内层 shadowing（`let x = 1; { let x = 2; let y = x; } let z = x;`）、`if` / `else` 或兄弟块里的同名 `let`，以及 `let y = x` 别名（复用同一 expression handle）都会让 validator 报 `DuplicateNamedExpression`。修复：`FnState` 记录已用名，后出现的 shadowing 声明改名成 `_2`、`_3`…；数值标量/向量/矩阵别名获得新的 identity（`As` 转换），其他形状的别名不命名；补了 4 个 lowerer 测试（16→20）与 1 个 validator 测试。F2：`naga_validate` 把 `EntryPointInfo::output_builtins` / `input_builtins` 中的 `BuiltIn::Position { invariant }` 规范化成 `invariant: false`，导致 `@invariant` 的 position 查询不到；修复为保存原始声明、只用规范化形式做重复检测（测试 67→70）。两项都由 `phase6_audit` probe 复验。

**phase-5 的两个真实缺陷：F1 与 F10（均已修复并复验）。** F1 是 `wgsl_const_eval` 的运算符类型规则滞后于当前 WGSL、也与 `wgsl_semantics` 不一致：它拒绝了合法的标量/向量混合 `+ - * /` 与浮点 `%`，接受了非法的 `i32` 位移量与 `bool ^`，还把整数 `dot` 误判成 abstract float。修正后五项行为与 WGSL 和语义层一致（混合标量/向量逐分量、浮点 `%` = `e1 - e2·trunc(e1/e2)`、位移 RHS 只许 `u32`/abstract、`^` 只接受整数、整数 `dot` 返回整数类型），测试从 107 增至 109 并加了复核 probe。F10 是 `wgsl_semantics` 没有对内建函数/构造函数强制 WGSL 的 `@must_use`（`sin(1.0);` 被接受）。修正后内建与构造函数的调用语句报 `MustUseResult`，而 `_ = sin(1.0);`、`let x = sin(1.0);`、`return sin(1.0);` 与 void/副作用内建（barriers、`textureStore`、atomic）仍被接受。两项都由独立的 `phase5_audit` probe 固定。

**B2-1：整表校验的错误顺序曾与上游相反（已修复并复验）。** 上游 `create_bind_group_layout_impl` 先用 `EntryMap::from_entries` 在**切片顺序**做重复 binding 的预检，随后按键**升序**遍历 entry；而当时的 `validate_bind_group_layout` 直接按切片顺序验证 entry。结果是：accept / reject 完全相同，但当两个 entry 同时有错时，返回的是错误的那个错误。审计给出的反例（binding 5 的非法 visibility + binding 2 的 multisampled float-filterable 纹理）里，上游报告 binding 2 的 `SampleTypeFloatFilterableBindingMultisampled`，旧实现却报告 binding 5 的 `InvalidVisibility`。修复保留了切片顺序的重复预检，随后对索引做按 binding 的插入排序再逐项验证；两个旧测试改成升序版本，并由独立 oracle 用 20,000 个随机 layout 核对。B2-1 是那次审计最有价值的发现：它不影响「接不接受」，但会影响调用方看到的**第一错误**——而错误优先级正是上游兼容性的一部分。

审计报告里其余发现（B2-2 起的缺口、final review 的 F4–F10、phase 2 的 F2–F11、phase 3 的 F2–F9、phase 4 的 F1–F9、phase 5 的 F1–F10、phase 6 的 F1–F10、phase 7 的 F1–F9、phase 8 的 F1–F8、phase 9 的 F1–F8、phase 10 的 F1–F8、phase 11 的 F1–F8 等）没有被藏起来：它们作为已知缺口列在[边界与未完成](#边界与未完成)里。**到目前为止，审计发现并修复了十个真实的功能性缺陷**：B2-1（phase-1 batch 2，错误优先级）、phase-5 的 F1 与 F10（const-eval 运算符类型规则；`@must_use` 未强制）、phase-6 的 F1 与 F2（shadowed `let` / 别名产生重名表达式；`@invariant` position 在 `EntryPointInfo` 中被规范化丢失）、phase-7 的 F1 与 F2（module-scope 比较链 / 位移链缺少括号；module-scope `i32::MIN` 往返漂移）、phase-9 的 F1（Render Pipeline Lab 的 `target_pixel_byte_cost` 4→8）、phase-10 的 F1（`Capabilities` 缺少 `SUBGROUP` / `subgroups` 内建未被 capability 门控）、phase-11 的 F1（`is_all()` 未按 `contains(KNOWN)` 处理保留的未知位）；十者都已修复、补测并由审计者复验。phase 3/4 没有发现功能缺陷——找到的是文档化缺口与证据 caveat（2 GiB VM 的 OOM、部分可达性 F9）；phase 5 还发现并补上了缺失的 `v0.4.0` git tag（F7）；**phase 8 没有发现功能缺陷**（F1–F8 均为 INFO / 证据 caveat）；phase 9 修复了 F1，其余为 INFO / 证据 caveat；phase 10 修复了 F1（`SUBGROUP` capability），其余为 INFO / 证据 caveat；phase 11 修复了 F1（`is_all`），其余为 INFO / 证据 caveat。

## Demo

Demo 有两套前端：**Rust CLI（权威）** 与**浏览器页面**（教学、展示：六页签 Validation Lab、四场景 Render Lab 与独立的 WGSL Compiler Lab）。

### CLI：16 个场景

```sh
cargo run --example demo             # 人类可读表格；16/16 时退出码 0
cargo run --example demo -- --json   # 机器可读：schema rattlegpu.demo.report.v1
cargo run --example demo -- --quiet  # 只打印失败场景与汇总
cargo run --example demo -- --help
```

- 16 个场景、**8 accept / 8 reject**，覆盖 8 个领域，每个领域 1 个合法 + 1 个非法：纹理描述符、纹理视图、顶点布局、bind-group layout、dynamic offsets、copy range、sampler、limits。
- 每个场景都调用 `src/` 里**真实的验证器**，把结果与硬编码的预期比较；拒绝场景还必须匹配**具体 Rust 错误变体名**——「拒绝对了但错误错了」同样算失败。
- 退出码：0 表示全部符合，1 表示有场景不符，2 表示命令行参数错误。`--color=auto|always|never`、`--no-color` 控制 ANSI；`--json` 优先于 `--quiet`。
- 上下文是显式构造的（`Limits::defaults()`、`BC | NV12` 特性、全部 downlevel flags、按格式的 usage/MSAA 表），与网页 Lab 声明的上下文一致。
- 16 个场景的完整表格、`--json` 字段说明、每个假设的上下文，见 [`docs/demo.md`](docs/demo.md)。源码在 [`examples/demo.rs`](examples/demo.rs)。

### 浏览器 Validation Lab

在线地址：**<https://wmjxiaojun.github.io/rattlegpu/>**。Lab 是六个页签，全部离线、输入即算、无网络请求；前三个模型在 [`docs/demo.js`](docs/demo.js)，后三个（v0.7.1 新增）在 [`docs/labs.js`](docs/labs.js)：

| 页签 | 对应 Rust 实现 | 能力 |
|---|---|---|
| 纹理描述符 | `src/texture.rs::validate_texture_descriptor` | 10 种格式、D1/D2/D3、尺寸/层/mip/采样数/6 个 usage；按上游顺序展示 13 步检查 trace；带预设 |
| 拷贝布局计算器 | `src/copy.rs` 的 `validate_texture_buffer_copy` + `validate_linear_texture_data` | `BigInt` 精确模拟 checked-u64；展示 `row_dense`、`row_stride`、`image_stride_bytes`、`bytes_in_copy`、`contiguous` 等；7 个预设 |
| Limits 检查 | `src/limits.rs::Limits::check_limits` | 全部 61 个字段、4 个 profile（WebGPU 默认 / Downlevel GLES 3.1 / WebGL2 downlevel / Unlimited）、单字段覆盖；列出全部越界项并标出 Rust 会先报告的那个 |
| Texture view（v0.7.1 新增） | `src/view.rs::validate_texture_view`、`resolve_texture_view_defaults`、`resolve_texture_view_usage` | 15 步有序检查：源 format / dimension / size / layers / mips / samples / usage，view format、dimension、mip 与 layer 范围、aspect、component swizzle；14 个预设 |
| Vertex layout（v0.7.1 新增） | `src/vertex.rs::validate_vertex_buffers` / `validate_vertex_steps` | 默认 limits；动态增加 buffer / attribute 行；全部 46 个 `VertexFormat` 与精确大小；stride、对齐、location、重复 location 与 `VERTEX_ATTRIBUTE_64BIT` 规则；11 个预设 |
| Render pipeline（v0.7.1 新增） | `src/pipeline.rs::validate_render_pipeline_state` 及其子验证器 | topology / strip index、cull / front face、polygon / unclipped / conservative、multisample count、colour target + write mask + blend 预设、depth/stencil、7 个 capability 门；20 个预设 |

三个新页签增加 **45 个预设**（14 view + 11 vertex + 20 pipeline；`data-lab-preset` 芯片与表格一致），六页签网格在桌面为 3×2、<600 px 为 2×3。页面还带 URL hash 状态（可分享 permalink，现覆盖全部六个页签）、键盘 / ARIA 操作（六个页签的箭头键 / `Home` / `End`）与 `prefers-reduced-motion` 支持。开发时用临时 harness 对原三个页签的 JS 模型与 Rust 验证器交叉核对了 1,417 个生成用例（0 不一致），对新页签做了 158 个差分用例 + 12 行 format 表（0 不一致）；独立审计又核对了 38 view + 16 vertex + 43 pipeline 个手写用例（修复 F1 后 0 不一致），但这些 harness 没有入库；**权威仍是 Rust 的 `src/`、`cargo test` 与 CLI**。

JS 镜像的边界也是明确的：六个页签是各自独立的浅模型，共享固定上下文（默认 limits、全部 downlevel flags、BC + NV12、12 个格式子集）；不模拟 texture creation、方向相关的 copy format guard、`validate_texture_copy_range`、大部分扩展或真实 GPU。详见 [`docs/demo.md`](docs/demo.md) 第 5、6 节。

### WGSL Compiler Lab（WGSL 编译实验室）

[`docs/wgsl-lab.html`](docs/wgsl-lab.html) 是面向真实 WGSL 编译器的独立页面。它**不是 JavaScript 镜像**：它 fetch [`docs/rattle_core.wasm`](docs/rattle_core.wasm)——把 `wgpu-rattle` crate 编成 `wasm32-unknown-unknown`——并渲染 WebAssembly 里由 Rust 测试同一套 `compile_wgsl` / `roundtrip_wgsl` 函数产出的 JSON report。

- **编辑器与预设**：带语法高亮的 textarea、10 个 WGSL 预设（compute particles、textured vertex+fragment、`switch`、overrides、`directives`、`directive-gating`、parse error、semantic error、validation error、round-trip drift），⌘/Ctrl+Enter 与 debounce auto-run，`?preset=switch` / `?preset=directives` / `?preset=directive-gating` 深链。Tokens、AST、semantics 与 IR 都是真实 pipeline 产物，不是重写的 parser。其中 **`directives`**（`enable primitive_index;` + `diagnostic(off, derivative_uniformity);`）展示 v0.8.0 的指令解析 / 门控 / lowering / emit / roundtrip；**`directive-gating`** 是同一 fragment 去掉 `enable` 后，在语义层报 `BuiltinRequiresExtension`（line 4, column 7）。
- **七阶段轨道**：Tokens → AST → Semantics → IR → Validate → Emit → Round-trip。每个阶段显示自己的产物（带 line:col 的 token 表、AST 树、解析后的语义程序、Naga 风格 IR arenas、validation 结果、pretty emitted WGSL 与 copy/download、round-trip 事实与 drift 时的 line diff）。失败时 stage / message / error kind / 行 / 列来自 Rust 的 `PipelineError` / `Span`，被跳过的阶段会说明是哪个阶段停住了 pipeline。
- **判定与 raw report**：`Compiled` / `Compiled · drift` / `Lex error` / `Parse error` / `Semantics error` / `Lowering error` / `Validation error` / `Emit error`、**STABLE / UNSTABLE** round-trip 戳，以及装有 wasm `compile` export 返回的原始 JSON 的抽屉。
- **wasm 构建**：[`tools/rattle-wasm`](tools/rattle-wasm) 是一个 `cdylib`，带原始 `extern "C"` ABI（`alloc`、`dealloc`、`compile`、`result_len`、`free_result`、`version_ptr`、`version_len`）、基于 `compile_wgsl` / `roundtrip_wgsl` 的手写 JSON report 与 native `rattle-report` CLI；[`scripts/build-wasm.sh`](scripts/build-wasm.sh) 构建 release wasm32 并复制到 `docs/rattle_core.wasm`（v0.9.0：905,608 B，SHA-256 `90a2f040…`，wgpu-rattle 0.9.0；无 imports、无 custom sections、无 wasm-bindgen；wasm crate 不引用新的 `usage_scope`，所以字节数不变，只有嵌入版本与 SHA 变了）。`cargo test --manifest-path tools/rattle-wasm/Cargo.toml` 运行它的 **12 个 Cargo 测试**（不在根 `cargo test` 里）。
- **证据**：**250 项 headless-Chrome 验收**（[`tools/rattle-wasm/tests/browser_check.py`](tools/rattle-wasm/tests/browser_check.py)）、[`tools/rattle-wasm/screenshots/`](tools/rattle-wasm/screenshots/) 下的截图、phase-9 审计的 **12 份 wasm 与 native 逐字节相同的 report JSON**（v0.7.1 时）与 45 次预设点击；v0.8.0 的 250 项 Chrome 验收覆盖 10 个预设与 directive artifacts（AST 的 `Enable` / `Diagnostic` 节点、semantics 的 `Module directives` 块、IR 的 directives、validation 的 `Module directives — 2 directives checked`）；v0.9.0 重建 wasm 后，phase-11 审计复跑了 250 项 Chrome 验收、12 个 wasm 测试与 ABI 检查，预设数 / 阶段数 / report schema 均未变，版本为 0.9.0。完整指南：[`docs/wgsl-lab.md`](docs/wgsl-lab.md)。
- **边界**：这个 lab 只编译 WGSL，从不执行它（没有 WebGPU、没有像素——Render Lab 才是 GPU 展示）。它需要 HTTP(S)，因为 `fetch` 不能从 `file://` 读 wasm；模块缺失时页面显示 **WASM unavailable** 状态，不会回退到 JavaScript。`scripts/build-wasm.sh` 为 root crate 里 wasm32 上 dead 的 shift 传 `-A arithmetic_overflow`，不改 `src/`。wasm、Compiler Lab 与 JS labs 都**不在证明包**里。

### 3D Render Lab（渲染实验室）

页面上的 `#render-lab` 是 hero 之后的第一个区块（eyebrow：`01 · Render Lab · live GPU raster`），现在是一个**四场景的实时 GPU gallery**（默认 crystal，另三个由 [`docs/scenes.js`](docs/scenes.js) 注册）：每个场景先试 WebGPU（WGSL 着色器），再退回 WebGL2（GLSL ES 3.00），最后退回 Canvas 2D 画家算法。

| 页签 | 场景 | 画什么 | 场景专属控件 |
|---|---|---|---|
| 01 · Crystal（默认） | **RattleGPU 晶体** | 24 个平面切面、三条倾斜轨道环、520 个加色四边形 + 2 个光晕的星空、渐隐地面网格 | Wireframe、Quality、orbit / reset |
| 02 · Wave grid | **波动网格** | 四组叠加波的解析高度场 `y = f(x, z, t)`，深青→薄荷色表面、发光晶格与加色线框 | Wireframe（减弱表面、提亮晶格）、Quality（网格 48/72/96/112）、orbit / reset |
| 03 · Particle vortex（`galaxy`） | **粒子涡旋** | 3 臂螺旋 + 光晕尘埃，4,000–14,000 个加色实例化 sprite（Low 4,000 / Medium 6,500 / Auto 9,000 / High 14,000）绕暖色核心差速旋转 | Quality（sprite 数量）、orbit / reset |
| 04 · Fractal plasma | **分形等离子** | 全屏 Julia 集（`z ↦ z² + c`）、轨道陷阱细丝、分带调色板与流动脉络；轨道相机状态驱动 `c` | Quality（迭代 44/64/80/112）、steer / reset |

- **交互**：四个场景页签（`role="tablist"` / `role="tab"`，`aria-selected`、方向键 / `Home` / `End`；`?scene=wave|galaxy|plasma` 可直达场景）；`Pause motion` / `Resume motion`、`Wireframe`（crystal / wave 才显示）、`Quality`、`Reset view`；拖拽环绕观察，方向键旋转（`Shift` 加大步进，`Home` 或 `0` 重置，`prefers-reduced-motion` 下默认暂停）。
- **后端顺序**：优先 **WebGPU**（WGSL 顶点/片元着色器；crystal 用 4× MSAA + `depth24plus`，wave 用带深度的表面 + 加色 `line-list`，vortex 用实例化加色 quad，plasma 是一枚全屏三角形）；不可用时退回 **WebGL2**（GLSL ES 3.00 等效实现）；两者都不可用时退回 **Canvas 2D** 的画家算法软渲染。实时徽标显示当前后端（WebGPU / WebGL2 / Canvas 2D）、FPS 与画布绘制缓冲分辨率。
- **调试钩子**：`?renderer=webgpu|webgl2|2d` 可优先尝试指定后端（失败仍按默认顺序回退）；`window.RattleRenderLab.state()` / `.probe()` 暴露实时状态与画布亮度采样。
- **零外部资源**：默认 crystal 的几何、光照、矩阵与 WGSL/GLSL 着色器都在 [`docs/scene.js`](docs/scene.js) 内；wave / galaxy / plasma 在 [`docs/scenes.js`](docs/scenes.js) 里通过 `window.RattleSceneDefs` 注册，复用同一套 tabs / controls / badges / quality 与 fallback ladder。没有库、模型、贴图、字体或网络请求。
- **已实测**：owner 的 headless Chrome 159（Apple M1）24 组合矩阵（4 场景 × 3 后端 × 2 视口）与 60 fps / 亮度测量记录在 [`docs/demo.md`](docs/demo.md)；独立审计者用 headless Chrome 验证了四个 `?scene=` 的页签状态、`data-scene` / `aria-selected` 与 Canvas 2D 回退（控制台 0 消息），但审计环境没有 GPU 后端，WebGPU / WebGL2 路径与 owner 的矩阵/帧率数字仍属 owner evidence。

> **注意它的定位。** 浏览器 GPU 光栅化器画出的才是这段场景「真正的渲染输出」；RattleGPU 的 Rust/Rattle 验证器守的是 CPU 侧描述符这一关（格式、拷贝布局、顶点 stride、pipeline state）——RattleGPU 不编译 WGSL/GLSL，也不做任何光栅化；3D 场景本身**不是** Rattle 验证或证明的对象，Render Lab 也不在 `--proved` 的证明包里。它展示的是「GPU 真正画东西」与「把 GPU 之前的那层逻辑严格验证」之间的分工。

### 本地运行网页 Demo

```sh
python3 -m http.server -d docs 8000
# 打开 http://localhost:8000/
```

没有构建步骤，也不需要安装依赖（已检入的 `docs/rattle_core.wasm` 可直接用；要重建时运行 `scripts/build-wasm.sh`）。主页面只加载 [`docs/index.html`](docs/index.html)、[`docs/demo.css`](docs/demo.css)、[`docs/demo.js`](docs/demo.js)、[`docs/labs.js`](docs/labs.js)、[`docs/scene.js`](docs/scene.js) 与 [`docs/scenes.js`](docs/scenes.js)；独立的 Compiler Lab 在 [`docs/wgsl-lab.html`](docs/wgsl-lab.html)，加载 `wgsl-lab.css`、`wgsl-lab.js` 与 `rattle_core.wasm`（打开 `http://localhost:8000/wgsl-lab.html`）。用 `file://` 直接打开主页面 [`docs/index.html`](docs/index.html) 也能看，但 URL hash 状态与「复制永久链接」在 `http://localhost` 下最可靠；另外 **WebGPU 需要安全上下文**（`https://` 或 `http://localhost`），如果浏览器在 `file://` 下不暴露 WebGPU，Render Lab 会自动改用 WebGL2——仍然是真实的 GPU 渲染。**WGSL Compiler Lab 必须经 HTTP(S) 打开**（`fetch` 不能读 `file://` 的 wasm）。页面是纯静态、无外部字体/图片/脚本、无分析；[`docs/screenshot.png`](docs/screenshot.png) 是它的当前截图。

## 快速开始

唯一硬性要求：**Rust 1.88+ 与 Cargo**（用于影子测试和 CLI）。Rattle 本身不需要安装。

```sh
git clone https://github.com/WmjXiaoJun/rattlegpu.git
cd rattlegpu

# 1) 2031 个 Cargo 测试（2021 unit/integration + 10 passed doc-tests）
cargo test --locked
cargo test --locked --test usage_scope_tests          # 42 个 usage-scope owner 测试
cargo test --manifest-path tools/rattle-wasm/Cargo.toml   # 12 个 wasm crate 测试（不在根 cargo test 里）

# 2) 16 场景 CLI Demo
cargo run --example demo
cargo run --example demo -- --json
cargo run --example demo -- --quiet

# 3) 离线网页 Demo（含六页签 Validation Lab、Render Lab 与 WGSL Compiler Lab）
python3 -m http.server -d docs 8000
# 浏览器打开 http://localhost:8000/ 与 http://localhost:8000/wgsl-lab.html

# 4)（可选）重建 wasm（已检入 docs/rattle_core.wasm；需要 wasm32-unknown-unknown target）
scripts/build-wasm.sh
```

首次运行会由 Cargo 下载 dev-dependency `wgpu-types = "31.0.1"` 与锁文件里的依赖；crate 自身的 `[dependencies]` 为空，示例只用 `std` 与公开 API。Compiler Lab 的 `tools/rattle-wasm` 是独立 crate（不是 workspace member）：`cargo test --locked` 不运行它的 12 个测试，也不运行不需要构建的 250 项 headless-Chrome 检查。CI（[`.github/workflows/ci.yml`](.github/workflows/ci.yml)）在 `ubuntu-latest` 上跑 `cargo test --locked`，并检查 Rattle 脚本的 bash 语法——**不跑 Rattle 证明**。

### 在 arm64 macOS 上复现 Rattle 证据

```sh
scripts/rattle-arm64/setup.sh      # 稀疏检出 fork + 固定 stage 1 release，SHA-256 校验
scripts/rattle-arm64/build.sh      # 原生 arm64 stage 1：编译 src、--tests bodies、smoke
scripts/rattle-arm64/run-linux.sh  # 在 arm64 Alpine VM 的 qemu-x86_64 下运行 smoke ELF
scripts/rattle-arm64/prove.sh      # 官方 full Rattle --proved（本轮 1292 s）
```

- 只跑 `build.sh` 不需要虚拟机：要求 arm64 macOS 主机，加上 `git`、`curl`、`shasum`。
- `run-linux.sh` 与 `prove.sh` 需要 Lima + arm64 Alpine 虚拟机 + `qemu-x86_64`；`prove.sh` 首次会下载并校验约 925 MB 的 full Rattle 发行包，然后在 qemu 下跑完整 `--proved`（本轮 1292 s）。**内存**：proof 需要 12 GiB 级 VM（本轮 4 vCPU / 12 GiB，guest MemTotal 12,231,984 kB）；`prove.sh` 自带 preflight——阈值 **11,000,000 kB**，低于它直接 exit 2 并打印扩容命令（不会自动改 VM），新建 VM 的说明是 `--cpus=4 --memory=12`，也可用 `--preflight` 只做 VM/工具/内存检查。历史教训与 F11 见 [`docs/phase2-review.md`](docs/phase2-review.md)。
- 两条路径不能混：`build.sh` 用**原生 arm64 stage 1**，没有 verdict；`prove.sh` 用**官方 x86-64 full Rattle**，才有 `--proved`。前置条件、固定 SHA-256、逐条命令与限制都在 [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md)。

### 上游 x86-64 Linux / Bazel 路径（可选）

在 x86-64 Linux 主机上，且 sibling 目录有 Rattle checkout（`../rattle`）并 bootstrap 好 `../rattle/rattle/build/rattle` 时：

```sh
./scripts/check-rattle.sh
# 或按 docs/rattle-port-guide.md 配好环境后：
bazel build //:wgpu_rattle
bazel test //:wgpu_rattle_test
```

这是上游 Rattle 的路线：需要 x86-64 Linux + AVX2、bootstrap 要 32 GiB 内存与 4–6 小时，运行程序要 16 GiB 内存（见 [`docs/rattle-port-guide.md`](docs/rattle-port-guide.md)）。今天大多数读者不需要走这条路。

## 仓库结构

```text
.
├── src/                    36 个验证模块 + lib.rs（crate 根）+ tests.rs（14 个 oracle-free 单元测试）
├── tests/                  46 个集成测试文件：Cargo 差分 / 规则 / 独立审计 oracle（共 47 个测试目标）
├── examples/demo.rs        16 场景 CLI Demo
├── docs/                   静态网页 Demo（index.html / demo.css / demo.js / labs.js / scene.js / scenes.js /
│                           wgsl-lab.html / wgsl-lab.css / wgsl-lab.js / rattle_core.wasm / screenshot.png）
│                           + 规格、审计、验证证据与路线图文档
├── scripts/
│   ├── build-wasm.sh       wasm32 构建 → docs/rattle_core.wasm（真实 WGSL 管线）
│   ├── check-rattle.sh     x86-64 Linux 上游 Rattle preflight / 测试入口
│   └── rattle-arm64/       arm64 macOS 可复现的 setup / build / run-linux / prove 工作流
├── tools/rattle-wasm/      wasm 桥（cdylib、JSON report、native CLI、12 个测试）
├── tools/rattle-smoke/     被 Rattle 编译的 smoke 主程序（也是证明包里的 main）
├── ARCHITECTURE.md         架构、模块→上游映射、验证流程、设计取舍
├── BUILD.bazel / MODULE.bazel / .bazelrc / .bazelversion   Rattle / Bazel 集成
├── Cargo.toml / Cargo.lock Cargo 影子工程（dev-dependency 只有 wgpu-types 31.0.1）
├── VERSION                 当前版本的单一事实来源（0.9.0；政策见 docs/versioning.md）
├── .github/workflows/ci.yml
├── LICENSE.MIT / LICENSE.APACHE / LICENSE.RATTLE / NOTICE.md
└── build/rattle-arm64/     本机 Rattle 产物与证明证据（被 .gitignore 忽略，需自行生成）
```

| 路径 | 内容 |
|---|---|
| [`src/`](src) | v0.9.0 的 36 个验证模块（新增 `usage_scope`；含 WGSL 模块指令与扩展门控）+ `lib.rs` + `tests.rs`；`src/tests.rs` 是 Cargo 与 Rattle 都能编译的 oracle-free 单元测试 |
| [`tests/`](tests) | 46 个集成测试文件（连同 `src/tests.rs` 单元测试共 47 个 Cargo 测试目标，另有 10 个通过的 doc-test）：对 `wgpu-types` 31.0.1 的差分、黄金向量、规则/顺序测试，以及审计者写的独立 oracle（新增 `usage_scope_tests` 42、`phase11_audit` 15） |
| [`examples/demo.rs`](examples/demo.rs) | 16 场景终端报告（`--json` / `--quiet` / `--color` / `--help`） |
| [`docs/`](docs) | GitHub Pages 站点与全部文档（见下表） |
| [`docs/wgsl-lab.html`](docs/wgsl-lab.html) / [`docs/wgsl-lab.md`](docs/wgsl-lab.md) | 真 wasm WGSL Compiler Lab 的页面与指南（7 阶段、10 预设、wasm ABI、250 项验收） |
| [`tools/rattle-wasm/`](tools/rattle-wasm) | wasm 桥：`cdylib` + raw `extern "C"` ABI、手写 JSON report、native `rattle-report` CLI、12 个测试与 250 项 headless-Chrome 验收 |
| [`scripts/build-wasm.sh`](scripts/build-wasm.sh) | 可复现的 wasm32 构建 → `docs/rattle_core.wasm`（905,608 B，`90a2f040…`） |
| [`scripts/rattle-arm64/`](scripts/rattle-arm64) | 原生 arm64 stage 1 编译、qemu 运行与 full Rattle `--proved` 的可复现脚本 |
| [`scripts/check-rattle.sh`](scripts/check-rattle.sh) | 上游 x86-64 Linux Bazel 路径的 preflight + 测试入口 |
| [`tools/rattle-smoke/`](tools/rattle-smoke) | 被编译进证明包的 smoke 可执行程序（覆盖各验证入口的合法调用） |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | 这个切片是什么、模块到上游的映射、验证流程与设计上的偏离 |
| [`BUILD.bazel`](BUILD.bazel)、[`MODULE.bazel`](MODULE.bazel)、[`.bazelrc`](.bazelrc)、[`.bazelversion`](.bazelversion) | Rattle / Bazel 构建集成 |
| [`Cargo.toml`](Cargo.toml)、[`Cargo.lock`](Cargo.lock) | Cargo 影子工程；`wgpu-types` 只在 `[dev-dependencies]`；版本 0.9.0 与 [`VERSION`](VERSION) 一致 |
| [`VERSION`](VERSION) | 当前版本的单一事实来源（`0.9.0`）；`0.x` 政策与发布 checklist 见 [`docs/versioning.md`](docs/versioning.md) |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | GitHub Actions：Cargo 影子测试 + Rattle 脚本语法检查 |

### 文档索引

| 文档 | 读它了解什么 |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | 切片的结构、验证流程细节、与上游的取舍 |
| [`docs/porting-roadmap.md`](docs/porting-roadmap.md) | 为什么先做验证层、phase 0–5 路线、可行性与风险 |
| [`docs/verification-plan.md`](docs/verification-plan.md) | 「安全」与「功能」的验证边界、形式模型与 AnTT 证明义务 |
| [`docs/upstream-semantics.md`](docs/upstream-semantics.md) | 规则级上游规格，带固定提交的行号引用 |
| [`docs/upstream-test-vectors.md`](docs/upstream-test-vectors.md) | 从上游测试提取/推导的字面向量 |
| [`docs/rattle-port-guide.md`](docs/rattle-port-guide.md) | Rattle Rust 方言规则、构建步骤、限制与红旗 |
| [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md) | arm64 Rattle 工具链、编译/证明结果、qemu 运行、SHA-256 与限制 |
| [`docs/versioning.md`](docs/versioning.md) | `0.x` 版本政策、`VERSION` 单一事实来源、发布 checklist 与当前系列 |
| [`docs/conformance-review.md`](docs/conformance-review.md) | phase 0 独立审计：逐规则矩阵与 Rattle 兼容性发现 |
| [`docs/phase1-review.md`](docs/phase1-review.md) | phase 1 独立审计：limits 运算、copy range、sampler |
| [`docs/phase1-batch2-review.md`](docs/phase1-batch2-review.md) | batch 2 独立审计：texture view、vertex layout、bind group（含 B2-1） |
| [`docs/phase1-final-review.md`](docs/phase1-final-review.md) | final batch 独立审计：bind 计数/数组、copy command、pipeline、demo |
| [`docs/phase2-review.md`](docs/phase2-review.md) | phase 2（next batch）独立审计：render pass、bind-group resource、format features、Render Lab、中文 README |
| [`docs/phase3-review.md`](docs/phase3-review.md) | phase 3 独立审计：pipeline layout、query、command state、attachment overlap、Render Lab / 中文 README 状态 |
| [`docs/phase4-review.md`](docs/phase4-review.md) | phase 4 独立审计：WGSL lexer / parser、pass-query 状态机、pipeline limits、mesh/task 命令、README 清洁度 |
| [`docs/phase5-review.md`](docs/phase5-review.md) | phase 5 独立审计：WGSL 语义（名字解析/类型检查/布局）、入口点接口、常量求值、0.x 版本与 README |
| [`docs/phase6-review.md`](docs/phase6-review.md) | phase 6 独立审计：Naga 风格 IR、WGSL→IR lowering、IR validator、0.x 版本与 README |
| [`docs/phase7-review.md`](docs/phase7-review.md) | phase 7 独立审计：IR→WGSL emitter、往返 pipeline、Render Lab 四场景 gallery、VERSION / 版本纪律 |
| [`docs/phase8-review.md`](docs/phase8-review.md) | phase 8 独立审计：WGSL `switch` / `case` / `default` 端到端、0.7.0 版本与 README |
| [`docs/phase9-review.md`](docs/phase9-review.md) | phase 9 独立审计：真 wasm WGSL Compiler Lab、三个新 Validation Lab、VERSION 0.7.1 / 文档 |
| [`docs/phase10-review.md`](docs/phase10-review.md) | phase 10 独立审计：WGSL 模块指令、扩展门控内建、IR 指令、VERSION 0.8.0 / 文档 |
| [`docs/phase11-review.md`](docs/phase11-review.md) | phase 11 独立审计：usage-scope 兼容层（`BufferUses` / `TextureUses`、`is_invalid`、`UsageScope`）、VERSION 0.9.0 / 文档 |
| [`docs/wgsl-lab.md`](docs/wgsl-lab.md) | WGSL Compiler Lab 指南：页面、wasm ABI、报告 schema、构建、测试与证据 |
| [`docs/demo.md`](docs/demo.md) | CLI、Render Lab、Validation Lab 的完整说明、预设与边界 |
| [`NOTICE.md`](NOTICE.md) | 上游来源、许可与「非官方」声明 |

## 边界与未完成

v0.9.0 是新增 `usage_scope` 资源跟踪兼容层的 MINOR 版本：`BufferUses` / `TextureUses` 位标志、`is_invalid` 组合规则与 whole-resource `UsageScope` 的 add / merge / query / clear 进入验证核心——但离完整的 wgpu 仍然很远。下面这张表是诚实的边界：

| 能力 | v0.9.0 | 说明 |
|---|---|---|
| 36 个模块的纯验证逻辑（含 WGSL 前端、Naga 风格 IR、往返、`switch`、模块指令与扩展门控、usage-scope 兼容层） | ✅ | 见[已实现范围](#已实现范围) |
| Cargo 差分 / oracle 测试 | ✅ 2031 passed | `cargo test --locked`；2021 unit/integration across 47 targets + 10 passed doc-tests；另有 4 个 ignored doc-test |
| 原生 arm64 Rattle stage 1 编译 | ✅ | 编译 + smoke 运行通过；**不是**证明，也没有 verdict |
| full Rattle `--proved` | ✅ 内存安全 verdict | v0.9.0 重新运行：1292 s / 2,434,704 B / `87073224…`；只针对 37 文件证明包；qemu 可达性是**部分**的（F7） |
| WGSL `switch` / `case` / `default`（v0.7.0 新增） | ✅ | parser → semantics → lowering → IR validator → emit / roundtrip 全链路；case selector 受 mini evaluator 限制（F1）、override 默认值近似（F2）、保守 return 分析（F3）、多 selector 展开（F4） |
| WGSL 模块指令与扩展门控（v0.8.0 新增） | ✅ | `enable` / `requires` / `diagnostic` 从 parser 到 emit / roundtrip；`primitive_index`（phase-5 F3 修复）、`clip_distances`、`linear_indexing`、`subgroups` 按 `enable` 门控；标量 `f16` / `f64` / `i64` / `u64` 不 gate（已文档化） |
| usage-scope 兼容层（v0.9.0 新增） | ✅ | `src/usage_scope.rs`：16 个 `BufferUses` / 19 个 `TextureUses` 位标志、`is_invalid`（含七个 depth/stencil `valid_ds` 组合）、whole-resource `UsageScope` 的 add / merge / query / entries / clear、`InvalidUse` 与 `ResourceUsageCompatibilityError`（含 `UnsupportedTextureUses` 输入门控）；无 tracker / HAL / subresource selector |
| WGSL Compiler Lab（v0.7.1 新增；v0.9.0 重建） | ✅ 真 wasm，展示，不在证明内 | `docs/wgsl-lab.html` + `docs/rattle_core.wasm`（905,608 B / `90a2f040…`）；7 阶段 / 10 预设；`tools/rattle-wasm`；无 JS fallback；不含 `usage_scope` |
| Validation Lab 六页签（v0.7.1 新增 3 个） | ✅ 展示，不在证明内 | 新增 texture view / vertex layout / render pipeline 的 JS 小镜像，共 45 个新预设；`docs/labs.js` |
| Render Lab 四场景 gallery（v0.6.1） | ✅ 展示，不在证明内 | crystal / wave / galaxy / plasma × WebGPU → WebGL2 → Canvas 2D；审计验证了 Canvas 2D 回退，GPU 路径是 owner evidence |
| 版本纪律（v0.6.1 起） | ✅ `VERSION` + `docs/versioning.md` | `0.x` 政策、`VERSION` 单一事实来源、发布 checklist；尚无脚本自动读取 `VERSION` |
| render-pass、bind-group 资源 entry、format feature 表（v0.2） | ✅ | 附带的 F2 overlap 缺口在 v0.3 用 helper 关闭（`pass.rs` 未变） |
| pipeline-layout、query、command state、attachment-overlap（v0.3） | ✅ | query 的 pass 内状态机在 v0.4 补上（`pass_query`，关闭 phase-3 F3） |
| pass-query 状态机、pipeline limits、mesh/task 命令、WGSL 词法 + 语法（v0.4） | ✅ | WGSL 词法/语法仍是基础 |
| WGSL 语义（名字解析/类型系统/布局/类型检查）、入口点接口、常量求值（v0.5.0） | ✅ | 手写的 WGSL 子集检查器（不是 naga 移植） |
| Naga 风格 IR 数据模型、WGSL→IR lowering、IR validator（v0.6.0） | ✅ | 手写的 Naga 风格子集：flat expression arena / 无 `Emit`、逻辑与/或不短路、校验器无 uniformity/dominance/常量求值 |
| IR→WGSL emitter、往返 pipeline（v0.6.1） | ✅ | 手写子集：无 naga/Tint differential；详见下 |
| AnTT 功能契约证明 | ❌ | `specs/`、`proofs/` 为空；`docs/verification-plan.md` 记录证明义务 |
| naga crate 集成 / 代码生成 / WGSL 后端 | ❌ | v0.9.0 的 IR 与 emitter 仍是自有的 Naga 风格实现；没有 naga crate 往返，也没有 SPIR-V / HLSL / MSL / GLSL 后端、shader module 编译或 GPU 执行 |
| 完整命令编码与资源状态机 | ❌ | phase 3：已有 copy / render-pass / pipeline-layout / query / command-state / pass-query 的纯校验与 v0.9.0 的 usage-scope 兼容层，但仍不是完整 encoder / resource tracker / state machine |
| GPU 后端 / FFI / device / queue / swapchain | ❌ | phase 4；今天的 Rattle 也到不了 Metal / DX12 / WebGPU |
| 原生 arm64 代码生成 | ❌ | stage 1 只发 x86-64 代码 |
| drop-in wgpu API | ❌ | 类型独立，不是兼容层 |

### 明确不在里面的东西

- **WGSL、Naga 风格 IR、emitter 与后端：链路到 IR→WGSL 往返为止。** v0.9.0 有 `wgsl_lexer`、`wgsl_parser`、`wgsl_semantics`（名字解析、类型系统、结构布局、表达式/语句类型检查）、`wgsl_interface`（入口点接口、built-in、插值 / `@invariant` / `@blend_src`、workgroup size、资源绑定、inter-stage）、`wgsl_const_eval`（`const` / `override` 求值）、`naga_ir`（Naga 风格数据模型）、`wgsl_lower`（WGSL AST + 语义程序 → IR）、`naga_validate`（IR validator + `ModuleInfo`）、`wgsl_emit`（IR → WGSL）与 `wgsl_pipeline`（往返管线）。仍缺：**naga crate 集成与任何代码生成**（SPIR-V / HLSL / MSL / GLSL）、shader module 编译、GPU 执行；uniformity / 行为分析、dominance 分析、IR 层的常量求值与 host-shareable 布局重推、`special_types`（`Modf`/`Frexp` 被拒）、image atomics / cooperative matrices / ray queries；`atomicCompareExchangeWeak` / `modf` / `frexp` 等在语义层被拒；复杂 override 数组长度（只支持裸 override 名）、defaulted override 折叠为常量、`&&` / `||` 不短路右侧调用；完整 built-in 集与精确 overload 检查（`frexp`、`modf`、`atomicCompareExchangeWeak`、subgroup / quad 运算、`bufferView` 等报 `UnknownBuiltin`）；inter-stage 的 limit 扣减与 `invariant` inter-stage 检查；per-entry-point 资源用量、binding-type 兼容性、workgroup storage 大小。扩展内建（`primitive_index`、`clip_distances`、`linear_indexing`、`subgroups`）自 v0.8.0 起按 `enable` 门控（`primitive_index` 修复 phase-5 F3）；标量 `f16` / `f64` / `i64` / `u64` 仍未 gate（已文档化）。`switch` 自 v0.7.0、模块指令自 v0.8.0 起支持（见下面专门条目）。
- **完整的命令编码状态机。** v0.9.0 已有：四条 copy command、render-pipeline 固定功能状态与资源计数上限、render-pass 描述符与 attachment-overlap helper、bind-group 资源 entry、pipeline-layout 描述符、query set / 使用 / 时间戳 / resolve 与 **pass 级 query 状态机**、draw / draw_indexed / indirect draw / dispatch（含 mesh/task）的命令状态；v0.9.0 另加 `usage_scope` 资源使用兼容层（`BufferUses` / `TextureUses`、`is_invalid`、whole-resource `UsageScope`，不含 tracker / HAL）。仍未做：**query 的状态机残余**（`reset_queries` 的硬件 reset run 与 HAL 调用、`finish` 非 consuming，phase-4 F2）；**command 的 resource / pass state** 与 **indirect validation readback**（`is_ready`、缺 pipeline/index/vertex buffer、bind groups / immediates、blend constant、error scope、encoder state；indirect 参数内容、`first_instance` 特性、per-draw limits 未校验；mesh/task 同样没有 state，F4）；**pipeline-layout 验证是 summary 输入**（entry 不重验，exclusive pipeline / derived layout / HAL 8-layout 上限省略，F5）；以及 **compute pass**（上游 `begin_compute_pass_inner` 除 timestamp writes 外没有别的描述符校验）、**资源跟踪的其余部分**（v0.9.0 只做了 whole-resource 兼容性，没有 tracker / HAL / transitions）、初始化、提交顺序、device lost。
- **GPU 后端与 FFI。** 没有 adapter 枚举、device 创建、queue 提交、资源分配、shader 编译、swapchain 或窗口系统；没有 Vulkan / Metal / DX12 / GLES / 浏览器 WebGPU 后端。Rattle 目前只面向 x86-64 Linux，也没有经过验证的 FFI 故事。
- **AnTT 功能正确性证明。** 目前只有 Rust 方言的**内存安全 verdict** 与 Cargo 测试；没有 `requires` / `ensures` 契约，`specs/` 与 `proofs/` 为空。Rattle verdict 不包含 `src/tests.rs` 与 2031 个测试（`tools/rattle-wasm` 的 12 个测试也不在），也不代表功能正确性、终止性或 panic-freedom。要补的证明义务列在 [`docs/verification-plan.md`](docs/verification-plan.md)。
- **适配器事实是输入，不是已证事实。** `Limits`、`Features`、`DownlevelFlags`、`TextureFormatFeatures` 由调用方显式给出；移植代码不查询 GPU。调用方若给出与真实适配器不符的表，验证结论也只对那张表成立。
- **已知的边角与适配（v0.4 及更早）。** `label` 与设备/日志被省略；`view_formats` 是单独参数；`Features` / `DownlevelFlags` 用本地 bit 位；错误 payload 有适配（不保证与上游 `Display` 文本逐字一致）；上游可达 panic 被全化成错误。v0.4 的适配/差异：lexer 相对 naga pin 有已记录偏离（hex f16 按 WGSL 语义实现、>128 位 hex 尾数不回绕、`LexError` / `ParseError` 带 span、关键字/保留字在词法期分类、Unicode 13 的 XID 表，F4）；parser 是语法子集（属性通用解析但不校验，无错误恢复，`MAX_RECURSION_DEPTH = 128`，F8；`switch` 自 v0.7.0、module 指令自 v0.8.0 起已支持）；`pass_query` 用 `QuerySetRef { id, info }` 替代 Arc / tracker index、in-pass `write_timestamp` 额外要求 `TIMESTAMP_QUERY`、compute occlusion 是 port-local 错误、`PassQueryError` 拍平（F5）；`pipeline_limits` 的 `u32::MAX` 截断替代 upstream panic、`strict_webgpu_compliance` 是布尔（F5）；mesh 的 `has_task_shader` 由调用方给、`Some(0)` multiview → None（F5）。**保留的上游 quirk**：compute `finish()` 没有 `MissingEnd`；`AlreadyStarted` 先 take/clear 旧 active；失败的 begin 仍 mark slot used；pass timestamp writes 只要 `TIMESTAMP_QUERY`（不要求 `INSIDE_PASSES`）；mesh 的 limits 对按 `has_task_shader` 选；indirect count payload `count` 恒为 1；`draw_indexed` 不查 vertex limit；pipeline layout `merge` 丢掉 ray-tracing 桶；未知 pipeline-statistics 位也计数（F6/F7）。**更早批次的适配**：`attachment_overlap` 用 `texture_id` 代替 tracker index、错误新增 `first_location`、`validate_render_pass_attachment_overlaps` 把 depth-stencil 也纳入（比上游严格，F2）；`bytes-per-sample` / multiview mask 全化；`strict_webgpu_compliance` / `selective_multiview` / `float32_filterable` 是调用方布尔；`TextureViewResource` 默认值；storage texture 的 format `required_features` 门未建模；pipeline 的 7 个 capability 门由调用方传布尔；独立审计的随机模型是抽样（`format_features` 穷举除外）。
- **v0.5.0 的 WGSL 语义子集与偏差。** 三个语义模块是 WGSL 规范驱动的手写实现，不是 naga 差分移植。`wgsl_semantics`：override 以默认值近似（不跟踪 override-expression-ness；无默认值的 override 对数组长度/workgroup size 视为未知）；模块内 mini const evaluator 只支持子集（合法 const-function 仍可能被拒）；return-path 分析保守（`while`/`for` 不视为必然 return）；uniform 地址空间 16 字节数组 stride 未强制；多字母 swizzle 赋值不支持；只校验语义相关属性；`MAX_ERRORS = 200` 且按 span 排序；不做 uniformity / PHI / 行为分析。`wgsl_interface`：不检查函数体；alias first-wins；无 inter-stage invariant 检查与 limit 扣减；per-entry-point 资源用量与 binding-type 兼容性不做；`@interpolate` 在 vertex input / fragment output 上被接受并忽略；workgroup 的合并错误拆成 per-dimension 与 total 两个错误；错误顺序为 port 自身。`wgsl_const_eval`：只覆盖标量与向量（无矩阵/数组/结构体/指针/纹理）；abstract-int 是 i64、abstract-float 是 f64；checked overflow 与 div-by-zero（比 WGSL 的 unbounded/wrapping 更严）；f64 单中间值；有限 built-in 集（`sin`/`cos`/`exp`/`pow`/`extractBits` 等报 `Unsupported`）；首个错误即返回。审计还记录：`primitive_index` 曾被视为核心 fragment 输入（F3，已在 v0.8.0 由 `enable primitive_index` 门控修复）；无 naga/validator differential，审计基于 WGSL 规范 + 独立 probe（F9）；F1/F10 两个真实缺陷已修复并复验；proved ELF 部分可达（F2）。
- **v0.6.0 的 Naga 风格 IR 子集与偏差。** 这些是**手写的 Naga 风格**模型/降级/校验器，不是 naga crate，也不是 naga 的完整规则集。`naga_ir`：`StorageFormat` 41、`BinaryOperator` 18、`MathFunction` 79、`AtomicFunction` 8、`RelationalFunction` 4、`UnaryOperator` 3 与 naga 31 同名同序，但 `BuiltIn` 只取 WGSL 核心 20 项（naga 50 项；mesh/task/ray builtin 与 stage 省略）；`Emit`、`ValuePointer`、`CooperativeMatrix`、`HitObject`、ray-query 表达式/语句省略；`AtomicResult { comparison: true }` 的约定与 naga 不同（port 要求两个成员都是 atomic 标量类型，naga 是 `{ old_value: T, exchanged: bool }`，只在手写 IR 可达，F3）。`wgsl_lower`：flat expression arena、无 `Emit`；side-effecting 表达式提升为语句；`&&`/`||` 不短路右侧调用（F4）；局部变量总在声明处显式 `Store`；插值默认值物化；只支持裸 override 名做数组长度、defaulted override 折叠为常量；handle 只在 module scope；局部类型从 AST 重解析；`LowerErrorKind::UnsupportedBuiltin` 在正常 `check_module → lower_module` 链路不可达（语义层已先拒）。`naga_validate`：无 uniformity、无 dominance（只检查 `operand < user` 与 result 配对）、无常量求值（只对字面量 `Access` 做边界检查）、无 host-shareable 布局重推或地址空间 layout typing、无 `special_types`、拒绝 float atomics、无 image atomics / cooperative matrix / ray query；`@blend_src` 结构只部分检查；override 更宽松（允许 bool/float、可无默认）；storage atomics 要求 `ATOMIC` 位（naga 只查可写）；对 stage 规则与 override-aware workgroup size 的检查比 naga 31 更多；错误类型 132 种、`ValidationFlags` 只跳过可选规则组。也没有 naga differential：审计基于 naga 31 源码比较 + 26 个独立 probe（F6/F9/F10）。
- **v0.6.1 的 emitter / 往返 pipeline 子集与偏差。** `wgsl_emit` 先 `validate_module` 再发射（invalid IR → `InvalidIr`）；非叶子表达式提成 `let _emit_tN = …`，局部 `var` 在第一个 `Store` 处重建，结果表达式由所在语句绑定（`ResultUsedBeforeDefinition`）；16 个 `EmitErrorKind`，对 malformed IR 不 panic。已记录的边界：`fall_through`、compare-exchange、`@coherent` / `@volatile`、sub-group / 未知 barrier、16-bit int、abstract / 非有限字面量、handle-space pointer、acceleration structure、ray query 都是明确错误；不可表示或未命名的布局 / 成员是 `UnsupportedLayout` 之类的错误；arrayed sampling 参数顺序随本前端；canonicalization（matrix 构造、loop 前捕获的 `let`，以及 v0.7.0 的多 selector `switch` 子句展开）第一次可能变化、第二次起固定点；module-scope `i32::MIN` 写成值保真的抽象字面量 `-2147483648`，局部 temp 仍用 `bitcast<i32>(2147483648u)`；F1/F2 修复后比较链 / 位移链自动加括号、i32::MIN 往返值保真。`wgsl_pipeline` 的 `PipelineError` 带 stage / span / 原始错误，span 只对 Parse / Semantics / Lower 存在；`compile_wgsl` 只走默认 `ValidationOptions`；`compile_ir` 不重新 parse；`roundtrip_wgsl` 只对**本 crate 的**前端检查逐字稳定，不是 naga / Tint differential。
- **v0.7.0 的 `switch` 子集与近似。** `switch` 支持的是 WGSL 的一个子集：`switch` 是语句而非表达式；至少一个 `case` / `default` 子句；`case` selector 必须可由语义层的 mini const evaluator 求值（`case A[1]:` 的 const 数组索引与 `case bitcast<i32>(2u):` 会被拒为 `InvalidSwitchCase`，F1）；带默认值的 `override` 可作 case selector（语义层以默认值近似，F2）；`switch` 只有带 `default` 且每个子句都必然 return 时才视为必然 return（`break` / 空子句 / 落出子句末尾都不算，F3）；多 selector 子句与 `default`-in-list 被展开为多个单 selector 的 IR case（子句体复制，第一次 emit 即展开并是固定点，F4）；`case -2147483648:` 用值保真的抽象字面量（F5）；`fall_through = true` 的手写 IR 仍报 `UnsupportedStatement`（不 invent `fallthrough`）；`switch` 内的 `break` 只作用于该 switch，`continue` / `return` / `discard` 正常工作；selector 是调用或被表达式时用一个 temp；子句局部临时量按 `flush_before_switch` 规则处理捕获顺序。没有 naga/Tint differential，也没有 GPU 执行；`switch` 错误仅在成功路径的 smoke 里被间接覆盖（F7）。
- **v0.7.1 的前端演示层边界。** Compiler Lab 是真 wasm，但仍是前端演示：wasm 是 rustc 编译的普通 Rust（`wasm32-unknown-unknown`），**不是 Rattle 产物，也不在 `--proved` 证明包**；它只编译 WGSL、不执行（无 WebGPU / 无像素）。`scripts/build-wasm.sh` 用 `-A arithmetic_overflow`（wasm32 上 `usize` 32 位，root 的 guarded `>> 32` 是 dead code；不改 `src/`）；`tools/rattle-wasm` 是独立 crate（不是 workspace member，根 `cargo test` 不运行其 12 个测试）；wasm 需经 HTTP(S) 提供，没有 JS fallback，模块缺失时显示 **WASM unavailable**。三个新 Validation Lab（`docs/labs.js`）是独立 JS 小镜像，固定上下文（默认 limits、全部 downlevel flags、BC + NV12、12 个格式子集），不覆盖 texture creation 等；审计发现并修复 F1（byteCost 4→8），owner 的临时 differential harness 没有入库（F3）。12 份 wasm-vs-native report 逐字节一致只是一个样本，不是 naga/Tint differential。
- **v0.8.0 的模块指令与扩展门控边界。** parser 只在声明 / `const_assert` 之前接受 `enable` / `requires` / `diagnostic`（之后是 `MisplacedDirective`）；允许逗号列表、可选尾逗号、连字符别名与只有指令 / 空模块。扩展注册表是 7 个 enable 扩展 + 4 个 language 扩展 + 2 个标准 diagnostic 规则（另接受 namespaced）；`enable` 与 `requires` 共用同一个已知扩展表（**比 WGSL 宽**），重复 `enable` / `requires` 会被拒（**比 WGSL 严**），同一扩展同时 enable 和 requires 也报错。`diagnostic` 只校验 severity / 规则名，**没有过滤效果**（没有 uniformity 分析）；`@diagnostic(...)` 函数属性只是普通属性（不重新 emit）。门控只覆盖 `primitive_index`、`clip_distances`（须为 `array<f32, N>`，N > 0）、`linear_indexing` 的 2 个内建和 `subgroups` 的 4 个内建：缺 `enable` 在语义层与接口层都会报 `BuiltinRequiresExtension`，enable 后阶段 / 方向 / 类型规则照常；标量 `f16` / `f64` / `i64` / `u64`、`@blend_src` / `dual_source_blending` 等**不**受门控（已文档化）；`cull_distance`、`point_coord`、`@subgroup_size` 不在表内；不查 `max_clip_distances`。lowering 保留源拼写 / 源序并把指令放进 IR（IR 指令不带 span）；validator 先校验指令、再按 `Capabilities`（`PRIMITIVE_INDEX` / `CLIP_DISTANCES` / `LINEAR_INDEXING` / 新增 `SUBGROUP`）门控内建，**不**要求 `enable` 指令；emit 把逗号列表拆成一行一条、保留别名拼写并优先于声明。
- **v0.9.0 的 usage-scope 边界。** 这是 wgpu-core 资源跟踪的第一片：**whole-resource** —— 一个 resource 只有一个 `BufferUses` / `TextureUses` 状态；没有 per-mip / per-layer selector、`ComplexTextureState`、`TextureSelector`、tracker / `TrackerIndex` / `Arc` / `ResourceMetadata`、ordered-use 掩码、pending transitions / barriers、start/end tracker 状态、command buffer / bind-group / render-bundle 状态或 usage-scope pool。资源身份是调用方 `u64`（只做相等性）；错误是 `u64` id + `InvalidUse`（无 `ResourceErrorIdent` / mip-layer range，无 `Display` / `Error` 格式化）；`ResourceUses` trait 写成 inherent 方法。输入门控是 port 新增：texture 的未知位与 `TRANSIENT` / `COMPLEX` / `UNKNOWN` 会在改动状态前报 `UnsupportedTextureUses`（`is_invalid` 本身**不**拒未知位，也照常计数；`TRANSIENT` / `COMPLEX` / `UNKNOWN` 单独看 `is_invalid` 是“可兼容”的）；untracked 的非法首用被全化为 `current_state == empty()` 的冲突（上游 `strict_assert!`）；`merge` 按 buffer 升序 → texture 升序、首个冲突即返回、不事务回滚（此前项保留、之后不访问）；`is_all` / `complement` 按 bitflags 2.x 语义（`is_all() == contains(KNOWN)`，保留未知位不影响）；`is_supported_scope_input` 只对 texture 有实际过滤。**没有** command state / barrier / transition planning、资源生命周期或 GPU 执行；`usage_scope` 也不在 wasm / Compiler Lab（wasm crate 不引用它，905,608 B 不变）与 JS labs 里。
- **Render Lab 与版本纪律的边界（v0.6.1 起）。** Render Lab 是四场景、三后端 fallback ladder 的展示，不属于验证核心也不在证明包；独立审计验证了 `?scene=` 选择器、页签状态与 Canvas 2D 回退，但 WebGPU / WebGL2 路径、owner 的 24 组合矩阵与 60 fps / 亮度数字是 owner evidence（审计环境无 GPU 后端）。`VERSION`（0.9.0）与 `Cargo.toml` / `Cargo.lock` 一致，`docs/versioning.md` 定义 0.x 的 MINOR/PATCH 规则与发布 checklist（v0.7.0 是 MINOR：新增 `switch` 语言面；v0.7.1 是前端演示 PATCH；v0.8.0 是 MINOR：新增模块指令与扩展门控；v0.9.0 是 MINOR：新增 usage-scope 兼容层）；但**没有脚本读取 `VERSION`**——它由 checklist 与审计的人工检查保障，不是自动化强制。
- **Rattle Rust 方言的边界。** 单 crate、普通 `.rs`、无外部依赖、无 `unsafe`、无 FFI、无线程、无过程宏；没有包管理器。`src/tests.rs` 能被 Rattle 编译，但 `--proved` 证明包不含它。

**F2 的关闭方式与边界（v0.3）。** phase-2 的 F2 在 v0.3 由 [`src/attachment_overlap.rs`](src/attachment_overlap.rs) 的 helper 关闭：调用方传入 `AttachmentIdentity`，`validate_color_attachment_overlaps` 精确复刻上游的 color + resolve 重叠集合，`validate_render_pass_attachment_overlaps` 额外把 depth-stencil 纳入（比上游严格）。**`pass.rs` 未改**——`validate_render_pass` 本身仍不检查 overlap，调用方必须在与 pass 错误顺序一致的位置、用同一批 identity 显式调用 helper。细节见[验证与证据](#验证与证据)与 [`docs/phase3-review.md`](docs/phase3-review.md) §3。

**phase-3 F3 的关闭（pass-query 状态机）。** v0.4 的 [`src/pass_query.rs`](src/pass_query.rs) 让 `AlreadyStarted` / `AlreadyStopped` / `MissingEnd` 真正产生，并建模 render 的 used-query map、两个 active slot、`MissingEnd` 顺序与 compute `finish()` quirk；残余只有 `reset_queries` 与实际 HAL 调用。

**phase-5 的 F1 与 F10（已修复并复验）。** `wgsl_const_eval` 的五项运算符类型规则（混合标量/向量 `+ - * / %`、浮点 `%`、位移 RHS 只许 `u32`/abstract、`^` 仅整数、整数 `dot` 返回整数类型）与 `wgsl_semantics` 的 `@must_use` 强制（内建函数与构造函数）都已修好并补了独立 probe；详见[验证与证据](#验证与证据)与 [`docs/phase5-review.md`](docs/phase5-review.md) 的 F1/F10。

**phase-6 的 F1 与 F2（已修复并复验）。** `wgsl_lower` 的 shadowed `let` / `let` 别名会产生重名 named expression 与重复 handle（validator 报 `DuplicateNamedExpression`），修复为唯一命名（`_2`、`_3`…）与别名新 identity；`naga_validate` 的 `EntryPointInfo` 不再把 `BuiltIn::Position { invariant }` 规范化成 `invariant: false`（重复检测仍用规范化值）。详见[验证与证据](#验证与证据)与 [`docs/phase6-review.md`](docs/phase6-review.md) 的 F1/F2。

**phase-7 的 F1 与 F2（已修复并复验）。** emitter 的比较链 / 位移链现在按 WGSL 语法加括号；module-scope `i32::MIN` 的首次 re-emission 漂移已由值保真的抽象字面量修复（`ConstInfo.value` 双向保持 `Some`）。详见[验证与证据](#验证与证据)与 [`docs/phase7-review.md`](docs/phase7-review.md) 的 F1/F2。

**phase-8：`switch` 端到端，无功能缺陷。** 12 个独立 probe 覆盖 parser / semantics / lowering / emit / roundtrip / pipeline；F1–F8 都是 INFO / 证据 caveat（见上）。旧 `switch → UnsupportedConstruct` 断言已被正当替换为 switch-AST probe。详见[验证与证据](#验证与证据)与 [`docs/phase8-review.md`](docs/phase8-review.md)。

**phase-9 的真实缺陷：F1（已修复并复验）。** Render Pipeline Lab 的 `target_pixel_byte_cost` 把 `Rgba8Unorm` / `Rgba8UnormSrgb` / `Bgra8Unorm` 写成 4，而 Rust `src/pipeline.rs` 是 8——于是 `bytes-per-sample` 合计与判定和上游不一致（如 5×`Rgba8Unorm`：JS 以 20 B 接受，Rust 以 `TooManyBytesPerSample { total: 40, limit: 32 }` 拒绝；9 个 target 去掉一个的翻转也是错的）。修复把 `docs/labs.js` 的 `byteCost` 改为 8，并更新 5×=40 / 8×=64 两个预设与 `docs/demo.md`；补了 `labs_byte_cost_regression_probe`。复验：43 个 pipeline 差分 0 不一致、12 行 format 表一致、45/45 预设点击通过。除此之外 phase 9 没有别的功能缺陷；F2–F8 为 INFO / 证据 caveat（wasm32 `-A arithmetic_overflow`、owner 差分 harness 未入库、labs 是 JS 镜像、build 脚本 export 检查范围、版本状态、proof 沿用与可达性、审计范围）。

**phase-10 的真实缺陷：F1（已修复并复验）。** `Capabilities` 新增 `SUBGROUP`（`1 << 19`）并把 `subgroup_size` / `subgroup_invocation_id` / `subgroup_id` / `num_subgroups` 映射到它——修复前 `wgsl_core()` 会接受 subgroup 内建，而 `primitive_index` / `clip_distances` / `linear_indexing` 的门控正常。修复后 `wgsl_core()` 报 `MissingCapability`（消息点名 `SUBGROUP`），显式 `SUBGROUP` / `ALL` / default 均 OK；修复把 `src/` 变为 `607d13dd…`，早前 `24d9c614…` 的 23:52 stage-1 / proof 作废，上面的 154 s 与 1279 s 是修复后的最终证据。其余 F2–F8 为 INFO / 证据 caveat（`@diagnostic` 属性不建模、文档化 WGSL 偏差 / 省略、phase9 探针刷新、wasm 数字瞬态、测试计数、新证据与可达性、审计范围）；phase 10 没有其它功能缺陷。

**phase-5 F3 的关闭（v0.8.0）。** v0.5 的 F3 是 `wgsl_interface` 把 `primitive_index` 当作核心 fragment 输入（并接受 extension scalar types ungated）。v0.8.0 起 `wgsl_semantics` 与 `wgsl_interface` 都按 `enable primitive_index` 门控 `@builtin(primitive_index)`（缺则 `BuiltinRequiresExtension`）；标量 `f16` / `f64` / `i64` / `u64` 仍不门控（有意省略、已文档化），因此 F3 的 `primitive_index` 部分关闭，标量类型部分保留为明确省略。

**phase-11 的真实缺陷：F1（LOW，已修复并复验）。** 新的位标志 API 起初把 `is_all()` 实现成 `self == KNOWN`，于是 `TextureUses::from_bits_retain(0x80000 | all()).is_all()` 为 `false`，违反文档与 bitflags 2.x 的 `is_all() == contains(all())` 语义；只有保留未知位可达，而 usage scope 会拒绝这类输入，所以不影响 accept/reject 或兼容性。修复为 `contains(Self::KNOWN)` 并补 `is_all_ignores_retained_unknown_bits_like_bitflags_2` 回归测试（owner 41 → 42）。复验：回归 probe + 全量 bitflags 差分 0 不一致。修复使 `src/` 从 `e3567ce8…` 变成 `53b190ba…`；15:13 的 stage-1 / proof 作废，最终证据来自 `53b190ba…`。其余 F2–F8 为 INFO / 证据 caveat（whole-resource 限制、输入门控 nuances、审计探针刷新、测试计数、wasm 字节数不变 / SHA 变、新证据、审计范围）；phase 11 没有其它功能缺陷。

**可达性（F7）。** proved ELF 的 999 个 `proof_wgpu::` 符号（`wgsl_parser` 90、`wgsl_semantics` 187、`wgsl_interface` 48、`naga_ir` 32、`wgsl_lower` 149、`naga_validate` 100、`wgsl_emit` 87、`wgsl_pipeline` 10、`usage_scope` 5）说明 v0.9.0 的 `usage_scope` 已被编译进来；smoke 的新调用只有：`UsageScope::new()` 加入 buffer 1 的 `UNIFORM | VERTEX` 与 texture 1 的 `RESOURCE | DEPTH_READ`，查 query 与 `is_empty()`，拒绝 `add_buffer(1, COPY_DST)` 与 `add_texture(1, COLOR_TARGET)` 并确认状态保留，最后 `clear()` 并确认空（失败哨兵 127 / 128）。所以只跑了一条 inclusive 累积路径、两条 exclusive 冲突路径与一次 clear；65,536 个 buffer / 524,288 个 texture 状态的 `is_invalid` 穷举、七个 `valid_ds` 组合、`merge` 的顺序与部分合并、`UnsupportedTextureUses` 输入门控、`is_all` 的 F1 路径、query / entries / 长度 / 克隆等只在 theorem、owner tests 与 15 个审计 probe 中。更早轮次的 F9 / F2 残留（`validate_query_use`、`validate_draw`、indirect、`validate_render_pass_attachment_overlaps`、`validate_inter_stage` 等）也仍在。不是代码缺陷；这是八轮证据已记录的覆盖 caveat（见[验证与证据](#验证与证据)）。

路线图里 phase 2 已从 WGSL 词法/语法走到语义、IR、IR→WGSL 往返、`switch` 与模块指令 / 扩展门控；余下的是 naga 风格的代码生成后端（SPIR-V / HLSL / MSL / GLSL）与 uniformity/行为分析、shader module 编译等，以及 wgpu-core 状态机、GPU 后端（phase 3–4）。完整顺序与理由见 [`docs/porting-roadmap.md`](docs/porting-roadmap.md)。

## 许可证与来源

- **许可证**：**MIT OR Apache-2.0** 双许可（任选其一）。副本：[`LICENSE.MIT`](LICENSE.MIT)、[`LICENSE.APACHE`](LICENSE.APACHE)。Rattle 的 Apache-2.0 许可证副本在 [`LICENSE.RATTLE`](LICENSE.RATTLE)；本仓库不包含 Rattle 编译器代码。
- **来源**：算法、常量、验证规则、类型与部分测试向量改写自 [`gfx-rs/wgpu`](https://github.com/gfx-rs/wgpu) 的固定提交 `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`（trunk，2026-12-18）；Rattle 构建约定遵循 [`anthropics/rattle`](https://github.com/anthropics/rattle) 的提交 `3237c1496bb7566637d2bacf51c67d8c984d4e56`；`--proved` 使用官方发行版 `rattle-3237c1496`。原生 arm64 stage 1 来自 [`punnerud/rattle`](https://github.com/punnerud/rattle) 的 `arm64-macos` fork，release 资产逐项做 SHA-256 校验。
- **声明**：这是一个**非官方**研究性移植，与 wgpu 维护者或 Anthropic 无关联，也未获其背书。详见 [`NOTICE.md`](NOTICE.md) 与 [`docs/upstream-semantics.md`](docs/upstream-semantics.md) 中带行号的来源标注。

---

**RattleGPU v0.9.0** · [在线 Demo](https://wmjxiaojun.github.io/rattlegpu/) · [GitHub](https://github.com/WmjXiaoJun/rattlegpu) · [English README](README.md) · [MIT OR Apache-2.0](LICENSE.MIT)

它离完整的 wgpu 还很远；但它站得住，而且把「还差什么」写在了明面上。
