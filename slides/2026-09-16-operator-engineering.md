---
layout: slides
title: "算子工程：从一个 kernel 到算子库生态"
subtitle: "系列精华 · 十五篇正文每篇一页：一份契约、多个实现、一层选择，再加正确、性能、交付三套持续的保证"
permalink: /slides/operator-engineering.html
series: operator-engineering
date: 2026-09-16 23:30:00 +0800
author: arganzheng
description: "《算子工程》系列的分享用幻灯片：一个算子的六样组成、四条实现路线、推理与训练一步的算子来源、契约统一实现分离、四层与六条判据、四套选择机制、数值契约与一致性四级、调优配置与性能回归、依赖与 ABI、准入与生命周期、算子在库之间的流动、多硬件生态的兼容。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> **一个算子 = 一份契约 + 多个实现 + 一层选择**：契约只写一份、由框架持有，实现按负载和硬件分开、按判据放进不同的库，选择、正确、性能、交付各有一套持续的保证。

| vLLM v0.28.0 里的现象 | 数 |
|---|---|
| 同一个 RMSNorm 的实现 | `native`、`vllm_c`、`oink`、`aiter` 四个 |
| 低比特线性层在 CUDA 上的候选 | 8 个，按性能排序 |
| `fused_moe/configs/` 下按 GPU 型号调好的 JSON | 330 个 |
| 钉的 FlashInfer 版本 | vLLM 0.6.16.post3，SGLang 0.6.18 |

<aside class="notes" markdown="1">
总纲：/operator-engineering-from-kernel-to-library-ecosystem.html。
已有系列回答「一个算子怎么做出来」，本系列回答「几百个算子作为一个整体怎么组织、怎么管」。
训练那边：Megatron-LM 的优化器在 Transformer Engine、Apex、PyTorch 三个库之间回退。
基线：vLLM v0.28.0、PyTorch v2.14.0、torchtitan v0.3.0、Megatron-LM core_v0.18.0、TE v2.18、SGLang v0.5.19、FlashInfer v0.6.18，硬件默认 H100 SXM。
</aside>

---

## 主线：作用范围从小到大

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 170}}}%%
%% 图：本系列主线：四部分按算子的作用范围从小到大
flowchart LR
    subgraph P1["一、单个算子"]
        direction TB
        N01["01 需求到交付"] --> N02["02 实现路线"] --> N02R["03 运行与排障"]
    end
    subgraph P2["二、两类负载"]
        direction TB
        N03["04 推理侧"] --> N05["06 训推对比"]
        N04["05 训练侧"] --> N05
    end
    subgraph P3["三、算子治理"]
        direction TB
        N06["07 分层 · 08 放置"] --> N08["09 选择与回退"] --> N09["10 · 11 · 12<br/>正确、性能、交付"] --> N12["13 准入与生命周期"]
    end
    subgraph P4["四、生态"]
        direction TB
        N13["14 库之间的流动"] --> N14["15 多硬件生态"]
    end
    P1 --> P2 --> P3 --> P4
    classDef one fill:#f5f5f5,stroke:#616161;
    classDef two fill:#e3f2fd,stroke:#1565c0;
    classDef gov fill:#fff8e1,stroke:#f9a825;
    classDef eco fill:#e8f5e9,stroke:#2e7d32;
    class N01,N02,N02R one;
    class N03,N04,N05 two;
    class N06,N08,N09,N12 gov;
    class N13,N14 eco;
```

<aside class="notes" markdown="1">
10《数值契约与训推一致》、11《调优配置与性能回归》、12《依赖、构建与交付》是同一处多实现的三类持续保证（正确、性能、交付），并列后汇入 13。
第一部分建立词汇（契约、实现、注册、分发、参考语义、容忍度，四条实现路线）；第二部分建立事实（锚点场景里每个算子的真实来源与契约）；第三部分是重心：放在哪、归谁、多个实现怎样共存，正确、性能、交付三类持续保证分开讲（由不同的人负责、按不同节奏变化），准入与生命周期把关口串起来；第四部分看库与库、硬件与硬件之间。
</aside>

---

## 和算子有关的东西各活多久

| 活多久 | 东西 |
|---|---|
| 一步之内 | 保存给反向的张量、RMSNorm 的 `rstd` |
| 跨步，到请求结束 | KV cache |
| 跨迭代，随 checkpoint 跨任务 | FP8 的 scale 与 amax 历史、优化器的矩 |
| 进程 | 算子注册表、选择结果、CUDA Graph |
| 跨进程、跨版本 | 编译产物、JIT kernel、wheel、调优配置 |
| 永久 | 参考实现、容忍度、测试用例 |

**治理管的是活得比进程长的那几行，调优配置最危险**

<aside class="notes" markdown="1">
总纲「一步跑起来时，和算子有关的东西各活多久」。
三条结论：训练状态要从前向留到反向、FP8 scale 跨迭代；推理不留给反向，但 KV cache 跨步——这是两类契约分叉的一个来源。
选择结果会被固化：开编译时选中的实现进编译缓存（vLLM 缓存键含 IR 优先级与实现源文件哈希），CUDA Graph 把 kernel 和参数录进图。
调优配置：kernel 改了，旧配置不报错，只会悄悄变慢（61 个文件带的 `triton_version` 加载时被丢掉）。
</aside>

---

## 01 · 一个算子从需求到交付

**先做成 PyTorch 算子，再在上面加一层 IR 算子；签名错在注册时报错**

![vLLM v0.28.0 中 rms_norm 的 IrOp 对象与四个 IrOpImpl](/img/in-post/anatomy-of-an-operator-irop-rms-norm.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /operator-from-requirement-to-delivery.html。
分两层。PyTorch 算子这一层（第三章，以 `_C::rms_norm` 为例）：schema、各 DispatchKey 上的实现、Fake 路径、测试与 `opcheck`、`.so` 与 wheel，各推理引擎通用。`_C::rms_norm` 只改写输出缓冲区的数据、不返回张量，Fake 路径直接返回 `None`。模型层先有 `CustomOp`（四.1）：一份模型代码跑多种硬件、平台判断收在 `dispatch_forward` 一处、每层带 `forward_native` 兜底并在开编译时交给 Inductor、外部平台不改 vLLM 就能整类替换。但一个键、一个平台都只挂一个实现，同一块 GPU 上的多个实现没处放，编译器又要能拆开的原语和能整体替换的节点（第四章；SGLang v0.5.18 在模型层的 `BaseFusedOp` 里选：外层 backend 优先级加平台方法，`forward_cuda` 里的 `if` 外层看不到），所以 vLLM 在上面加 IR 算子，分四步：设计契约、写实现并注册、测试、交付；kernel 只是「写实现」一步里的一部分。IR 算子挂在 `CompositeExplicitAutograd` 上，经过 AOTAutograd 仍是一个节点。选择和与编译器的接口在运行时起作用，由 vLLM IR 统一提供，放在 03 讲。一次调用依次穿过三层（四.5）：`CustomOp` 构造时按 `custom_ops` 和平台选定 `forward_*`；`RMSNorm.forward_cuda` 转调 `forward_native` 进 `ir.ops.rms_norm`，`IrOp.dispatch` 按优先级表选 provider；`vllm_c` 再调 `_C.rms_norm`，Dispatcher 按 CUDA 键找到 kernel。不开编译时 torch wrap 默认关，IR 层不经过 Dispatcher；`CompositeExplicitAutograd` 只在开编译时起作用，让节点挺过 AOTAutograd，留给 lowering pass 选实现。别名键（`CompositeExplicitAutograd`、`CompositeImplicitAutograd`）只在注册时出现：函数先记进注册账本，再按固定顺序（专用实现 > Explicit > Implicit）展开到具体键的格子；运行时张量身上和表的列都只有具体键。同一个原语写的 RMSNorm 挂在 `CPU`、Explicit、Implicit 上，Dynamo 的图都是一个节点，AOTAutograd 之后只有 Implicit 展开成 `pow → mean → add → rsqrt → mul → mul`。有了 IR 还留着 `CustomOp`：层要保管 `weight` 等状态，`forward_cuda` 还有批不变分支，外部平台的整类替换要继续可用；设计文档的终点是改成 `PluggableLayer`，v0.28.0 里 IR 算子 2 个、`CustomOp` 子类 42 个。stable ABI：普通扩展把 `TensorImpl` 的字段偏移编进机器码，libtorch 换了布局就读错；stable ABI 的扩展只调 `aoti_torch_*` C 函数，偏移留在 libtorch 里，编一次跨版本可用。
一个新 provider 依次过四关：注册（签名不符抛 `ValueError`）、装表（`supported` 为假被去掉）、选择（`supports_args` 为假轮到下一个）、测试；后三关里平台或参数不支持会回退，数值超差会让测试失败。
CPU 练习用 vLLM v0.28.0 IR 源码验证注册、数值和回退。上游 pytest 的 GPU 用例另跑；拒绝参数与断言选到 `native` 是两项检查。
契约 = 名字、schema、可执行的参考语义（在 fp32 里算平方均值的那段 Python）、按数据类型的容忍度；参考实现同时是语义定义、`native` provider 和 Fake 实现。
多一个 `block_size: int = 256` 的 provider：`import` 时 `infer_schema` 逐字比对，抛 `ValueError`，错误信息打印两份 schema。
`native_functions.yaml` 2585 个 schema 条目。
</aside>

<!-- v -->

### 先算一行：四个数手算一遍

![rms_norm 参考实现在一行 4 个数上的逐步结果](/img/in-post/anatomy-of-an-operator-rms-norm-toy.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /operator-from-requirement-to-delivery.html 二.2，参考实现在五.1。这七行就是 vLLM 的参考实现，也就是契约里的语义。x = [1, 2, 3, 4]、weight = [1, 0.5, 1.7, 1]（bf16 存成 1.703125）。唯一的规约是求平方均值 7.5，在 fp32 里做：bf16 逐个累加 4096 个 1 会停在 256。参考实现先舍入成 bf16 再乘 weight，第三个元素得 1.859375。
</aside>

<!-- v -->

### 容忍度 = 允许差几个最低位

![bf16 在 1.859375 附近的可表示数与 rms_norm 的容忍度带](/img/in-post/anatomy-of-an-operator-bf16-tolerance.svg){: style="max-height: 300px"}

- CUDA kernel 在 fp32 里连乘 `x × 系数 × weight`、舍入一次：1.8671875
- 参考实现先舍入再乘：1.859375，差一格（0.0078125）
- bf16 默认 atol 1e-3、rtol 1.6e-2：允许 ±0.03075，上下各 3 格

<aside class="notes" markdown="1">
原文 /operator-from-requirement-to-delivery.html 二.3、二.4，容忍度全表在五.2，测试在七.1。两个都对的实现因为舍入顺序不同差一格，容忍度按数据类型给，就是在规定允许差几个最低位。atol 是固定的差，给接近 0 的元素兜底；rtol 是比例，随基准值变。`test_impls` 对每个 `supported` 为真的 provider（`native` 除外，它是基准）按 3 种 dtype × 6 种 token 数 × 5 种隐藏维度 × 2 种 epsilon = 180 组参数化，`supports_args` 不接的组合跳过，其余做四项比对；`opcheck` 是另一个用例。界随基准值变：第三个元素换成 1.890625（差 4 格）就不过。
</aside>

<!-- v -->

### 常见误区

- 「算子 = kernel」——没有契约就没法判断新实现对不对
- 「provider 多一个参数，调用时才出错」——`import` 时就抛 `ValueError`
- 「放宽容忍度让测试通过」——放宽是改契约，要写在契约文件里并写明原因

---

---

## 02 · 算子的实现路线

**手写 kernel 只在单独跑时快：开编译时它挡住融合**

| 单次读写模型 | 不开编译（RMSNorm） | 开编译（加残差 + RMSNorm + FP8 量化） |
|---|---|---|
| `native` | 8 个 kernel、36 B / 元素 | 融成 1 个，**7 B** |
| `vllm_c` | **1 个、4 B**（两遍读 `x` 全计入是 6 B） | 不透明，2 个，11 B |
| 默认表 | `["vllm_c", "native"]` | `["native"]` |

<aside class="notes" markdown="1">
8192 token 的加残差 + RMSNorm + 静态 FP8 量化：按主体张量单次读写计，不开编译 352 MiB，开编译默认 224 MiB；按峰值带宽估算约 110 µs 和 70 µs，不是实测。
同一段在 CPU eager 下追踪到 16 次 ATen 调用。逐步物化模型每元素 87 字节，只计主体输入输出则是 7 字节。约 8 次运算除以 7 字节，约 1.1 FLOP/B，按 H100 屋顶模型估算属于带宽受限。
原文 /operator-implementation-routes.html。
四条路线：原语组合、编译器生成、图上按模式替换、直接手写，不互斥，要放到整张图上算。
Inductor 对非 Triton 的外部节点一律不融。例外：块量化 FP8 权重在 H100 上手写分组量化更快，vLLM 自动打开 `quant_fp8`，由 `RMSNormQuantFusionPass` 把断开的融合接回去。
</aside>

<!-- v -->

### 三步在一行 4 个数上：截断发生在量化

![加残差、RMSNorm、静态 FP8 量化在一行 4 个数上的逐步结果](/img/in-post/operator-implementation-routes-toy-three-steps.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /operator-implementation-routes.html 第二章开头。沿用[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)的玩具数：x = [0, 1, 2, 3]，residual = [1, 1, 1, 1]，weight = [1, 0.5, 1.7, 1]，静态 scale 0.004。和 [1, 2, 3, 4] 同时作为新 residual 交出；均值 7.5，系数 0.36515；乘 250 后第三个数 464.8 超过 448 被截断；FP8 结果 [88, 88, 448, 352]。e4m3 在 64 到 128 间隔 8，256 到 448 间隔 32。手写融合 kernel 的中间值是 1.86719（参考实现 1.85938，差 bf16 一格），FP8 结果相同。
</aside>

<!-- v -->

### 16 个原语，融合模型每元素搬 7 字节

![加残差、RMSNorm、静态 FP8 量化的 16 个 FX 节点与单 kernel 融合示意](/img/in-post/operator-implementation-routes-fx-fused.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /operator-implementation-routes.html 二.1、二.2。节点来自 CPU 上的 make_fx 追踪。T = 64，按主体张量单次读写计：逐步物化 21.75 MiB；单 kernel 融合模型 1.75 MiB；拆成两个手写 kernel 2.75 MiB。原语组合仍要求目标后端支持这些操作和 dtype。
</aside>

<!-- v -->

### 技术栈：按场景押注、控制数量

| 场景 | 押注 |
|---|---|
| GEMM、attention 主路径 | CUTLASS / CuTe 系 |
| 大量融合算子 | 先交给编译器，做不了再用 Triton 一类块级语言 |
| 其他硬件 | 厂商语言 |
| 新语言 | TileLang、Helion 先在少数算子上试 |

**vLLM v0.28.0 用到六种手写技术栈，每多一种就多一套构建、测试、调优和人才成本**

<aside class="notes" markdown="1">
原文 /operator-implementation-routes.html 四.1、四.2。
六种：CUDA C++、CUTLASS / CuTe、CuTe DSL、Triton、TileLang、Helion（Helion 的 kernel 只在测试里调用）。
每多一种：构建或 JIT 预热、测试、调优配置和人才成本各多一套。
</aside>

---

## 03 · 算子的运行与排障

**启动失败先看报错，运行异常先确认执行路径**

| 症状 | 先看什么 | 修在哪一层 |
|---|---|---|
| 进程起不来 | 导入、注册、装表的报错 | 交付、provider 签名或配置 |
| 选错或悄悄回退 | 合并表、装表日志、实际执行路径 | 优先级配置、`supports_args` |
| 数值对不上 | 用同一输入比独立参考 | 输入、参考实现或 kernel |
| 变慢 | 是否回退到 `native`、是否挡住融合 | 配置 |

<aside class="notes" markdown="1">
原文 /operator-runtime-and-troubleshooting.html。
以同一次无残差 RMSNorm 为例：启动装表；不开编译每次用真实张量选，开编译在 lowering 时用 Fake 张量选，复用编译结果时不再选。默认编译表只有 native，没用上 vllm_c 不等于回退。
`VLLM_LOGGING_LEVEL=DEBUG` 看装表、跳过和新编译的选择汇总。没有跳过日志不能证明选中了某个 provider；命中缓存也可能没有选择汇总。`selected_impls` 仅供调试 lowering，必要时用 trace 确认。
对照时固定输入和优先级，先单关 CUDA Graph 再切 eager；切 `native` 恢复不等于原 kernel 算错。
三种机制分层（三.2）：PluggableLayer 21 个管整层，CustomOp 42 个构造时按平台选一次方法（模板方法），IR 算子 2 个按优先级表选；RMSNorm 的 forward_cuda 转调 forward_native，把选择交给 IR。
torch.compile 里 vLLM 插手三处（五.1）：Dynamo 之后切图；Inductor pre-grad 钩子；AOTAutograd 之后的 post-grad 钩子跑融合与 lowering，之后 Inductor 才降成循环生成 Triton。
</aside>

<!-- v -->

### 一次 RMSNorm 调用经过什么（不开编译）

- 模型层 `RMSNorm`（`CustomOp`，构造时选定 `forward_cuda`）
- 批不变：结果不随拼批或批内位置改变；不开就调 `forward_native` → IR 算子 `ir.ops.rms_norm`
- `IrOp.dispatch` 按优先级表 `["vllm_c", "native"]` 和 `supports_args` 选出 `vllm_c`
- `torch.ops._C.rms_norm`：这里才第一次经过 PyTorch 的 Dispatcher
- 开编译（默认）：`CustomOp` 关掉，`VllmIRLoweringPass` 用 Fake 张量调同一个 `dispatch`，选中 `native`
{: .fragments}

<aside class="notes" markdown="1">
原文 /operator-runtime-and-troubleshooting.html 二.2、三.1。不开编译时这次调用上有四个选择点：`CustomOp` 选方法、批不变开关、`IrOp.dispatch`、PyTorch Dispatcher，按可配置策略选的只有 `IrOp.dispatch`。首层先保存未归一化输入为 residual；之后融合归一化返回两路，残差和走旁路，归一化结果送进 attention 或 MLP。构造时由 `dispatch_forward` 显式映射平台入口，外部平台走 `forward_oot`。Dynamo 捕获 FX 图；vLLM 的 lowering 挂在 Inductor 后端的 post-grad hook，Triton 再编译目标代码。

`supported` 管平台、注册时算一次；`supports_args` 管参数、每次选择时求值，编译期只有 Fake 张量，读不到数值。装表时过滤掉平台不支持的，表尾必有一个什么都接的实现，所以选择不会落空。优先级表和 provider 源文件的哈希都进编译缓存键。
</aside>

<!-- v -->

### 调用两次：每次都选 vs 编译期选一次

![同一行 RMSNorm 调用两次：不开编译与开编译经过的站](/img/in-post/anatomy-of-an-operator-dispatch-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /operator-runtime-and-troubleshooting.html 二.4，原文里这张图可以逐步播放。不开编译：构造时 `dispatch_forward` 选定 `forward_cuda`，之后每次调用都走五站：批不变检查、`_inner_call`、`IrOp.dispatch` 按 `["vllm_c", "native"]` 选中 `vllm_c`、`torch.ops._C.rms_norm` 在 Dispatcher 按 CUDA 键查表、CUDA kernel。开编译：编译期 `VllmIRLoweringPass` 用 Fake 张量调用一次 `IrOp.dispatch`，优先级表 `["native"]`，替换成原语、Inductor 融合成 Triton kernel；之后每次调用只启动这个 kernel。
</aside>

<!-- v -->

### 优先级表：合并只追加，装表遇到 native 就截断

![rms_norm 的优先级表从合并到装表（H100，不开编译，部署者写了 oink,native）](/img/in-post/anatomy-of-an-operator-priority-merge.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /operator-runtime-and-troubleshooting.html 三.2。部署者写 `oink, native`，平台默认 `vllm_c, native` 只追加没出现的 `vllm_c`；装表时 `oink` 在 H100 上 `supported` 为假被去掉，`native` 接受任何参数，放入后截断，`vllm_c` 不再看。结果只剩 `native`：写在第二位的 `native` 等于关掉了 `vllm_c`。
</aside>

<!-- v -->

### 融合 pass：补 Inductor 做不到的三类

![RMSNormQuantFusionPass 在 FX 图上的匹配与替换（示意）](/img/in-post/operator-implementation-routes-pattern-replace.svg){: style="max-height: 420px"}

- 13 个文件、18 个 pass 类（7 个只在 ROCm 上用）：不透明的手写算子、通信、引擎私有状态

<aside class="notes" markdown="1">
原文 /operator-runtime-and-troubleshooting.html 五.3、五.2。
H100 单卡 bf16 默认一个 pass 都不开，两卡只多开 `AllReduceFusionPass`。
默认 `FULL_AND_PIECEWISE` 在 attention 处切图，切分在 Inductor 编译之前，融合只能在段内做；超过 512 个 token 的 batch 不用 CUDA Graph。
不透明算子的四项代价：融合断开、要写 Fake 实现、原地修改要绕函数化、选择结果固化进编译产物。
</aside>

<!-- v -->

### 外部调用两头都不能融

![情形③在 Inductor 调度器里的节点与融合判定](/img/in-post/operator-implementation-routes-scheduler-extern.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /operator-runtime-and-troubleshooting.html 六.1。开编译但优先级表选 vllm_c、又没有融合 kernel：_C.fused_add_rms_norm 是 FallbackKernel，调度节点是 ExternKernelSchedulerNode；Scheduler._can_fuse 对「node1 是外部且不是 Triton kernel」「node2 是外部」都返回 False，量化只能单独生成一个 Triton kernel，两个矩阵乘之间 2 个 kernel，默认配置只有 1 个。
</aside>

<!-- v -->

### 常见误区

- 「DispatchKey 能选出最快的实现」——它只按张量身份选，一个键上只挂一个实现
- 「provider 注册上了就会被用到」——不在表里、被 `native` 截断、参数不接，都不报错

---

## 04 · 推理侧算子

**prefill 与 decode 用同一批 kernel，差在形状**

![down_proj（K = 14336，N = 4096，bf16）在 H100 屋顶模型上的位置](/img/in-post/inference-side-operators-roofline.svg){: style="max-height: 400px"}

- 算术强度 $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$：decode batch 64 是 62.7，prefill 8192 token 是 2294，拐点 295

<aside class="notes" markdown="1">
原文 /inference-side-operators.html。
算子（operator / op）有名称、输入输出约定和语义。图节点是一次调用，GPU kernel 是设备上实际执行的函数。一次调用可以对应一个或多个 kernel，多个调用也可以融合成一个 kernel。
能用同一个调用：vLLM 在 CUDA 上对未量化线性层一律 `F.linear`，按形状挑 kernel 是 cuBLAS 内部的事。唯一不同的选择是 CUDA Graph：纯 decode 补齐后录整图，含 prefill 的 batch 在 512 token 以内分段捕获，超过 512 不用图。
读一遍 15.0 GB 权重至少 4.48 ms；4 bit 约 1.12 ms（不计 scale）；越过拐点要 M 在 319 到 345 之间。
一步推理的 kernel 来自五处：cuBLAS、Inductor 生成的 Triton、vLLM 自己的 kernel、vLLM 维护的 FlashAttention 分支、FlashInfer。
</aside>

<!-- v -->

### 推理多出的五类契约

| 契约 | 为了什么 |
|---|---|
| 预分配输出 | 调用者决定输出放在哪，重放时地址不变 |
| 跨步状态（原地写 KV cache） | 不重算已处理 token 的 K、V |
| 低比特权重格式 | 带宽受限的 decode 上少读字节 |
| 采样 | 「对」按分布定义 |
| 可被 CUDA Graph 捕获 | 省掉 decode 每步三百多次 kernel 启动 |

<aside class="notes" markdown="1">
decode attention 的算术强度 = 4，与 batch 无关。
两卡 all-reduce：decode 512 KiB、8K prefill 64 MiB；融合 pass 启用且编译区间上界不超过 8192 token（64 MiB）时，匹配点走 FlashInfer 的 `allreduce_fusion`；不开编译时 custom all-reduce（小于 8 MiB）→ 对称内存（不超过 64 MiB）→ NCCL。
</aside>

<!-- v -->

### slot_mapping：KV 写到哪

![一个 decode 步里 slot_mapping 的计算与 KV cache 的写入位置（block_size = 16）](/img/in-post/inference-side-operators-slot-mapping.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
slot = `block_table[req, pos // 16]` × 16 + `pos % 16`，补齐行写 -1，`reshape_and_cache_flash` 见 -1 跳过。
误区：「logits 对每个 token 都算」——只对每个请求的最后一个 token 算。「decode 加大 batch 会更慢」——带宽受限时读权重的下限不变，batch 64 → 128 吞吐接近翻倍。
</aside>

<!-- v -->

### slot_mapping：写按 slot，读按 block_table

![slot_mapping：合成 slot、按 slot 写入 KV cache、按 block_table 读回](/img/in-post/inference-side-operators-slot-mapping-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /inference-side-operators.html 四.3，原文里这张图可以逐步播放。位置 20、5、16 → slot 3×16+4 = 52、5×16+5 = 85、9×16+0 = 144，补齐行 -1；`reshape_and_cache_flash` 把 slot 拆回块号与偏移写入，-1 直接返回。attention 按 `block_table` 读回：A 读块 7 的 16 个和块 3 的 5 个共 21 个，B 读 6 个，C 读 16 + 1 = 17 个。
slot 52 的元素地址：块步长 32768、slot 步长 2048、head 步长 256（K、V 拼在一起），key_dst 从第 3 × 32768 + 4 × 2048 = 106496 个元素起。
</aside>

<!-- v -->

### 一层 10 个算子：两种运行方式与图的切口

![一层 decoder 的 10 个算子在两种运行方式下的 kernel 与编译图的切分（vLLM v0.28.0，H100）](/img/in-post/inference-side-operators-compile-pieces.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /inference-side-operators.html 二.3。左列是逻辑数据流：先投影并切出 Q/K/V，再对 Q/K 做 RoPE，不是 kernel 时间线。投影、KV 写入、attention 两条路径相同；归一化、RoPE、激活不开编译是 vLLM 的 `_C` kernel，开编译由 Inductor 生成。FlashInfer 采样与 FlashAttention 后端独立选择。
</aside>

<!-- v -->

### decode 攒 batch：读权重的 4.48 ms 摊给更多 token

![一步全部投影的时间下限随 M 的变化（Llama 3 8B，bf16，H100）](/img/in-post/inference-side-operators-batch-bound.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /inference-side-operators.html 三.4。读 15.0 GB 权重 4.48 ms，与 M 无关；计算 2 × 7.50 B × M ÷ 989 TFLOPS。两线交于 M ≈ 295，正是 H100 的拐点。M = 64 与 128 下限都是 4.48 ms，每 token 从 70 µs 降到 35 µs；M = 512 变成 7.77 ms。
decode 还要读 KV：64 个请求各 2048 token 时 17.2 GB，下限 9.61 ms；各 4096 时 34.4 GB，14.74 ms。
</aside>

<!-- v -->

### 一次 varlen 调用算完 decode 与 prefill

![一次 flash_attn_varlen_func 怎样同时算 decode 与 prefill 请求（混合 batch 示例）](/img/in-post/inference-side-operators-varlen.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /inference-side-operators.html 四.2。query 首尾相接，`cu_seqlens_q` = [0, 1, 7, 8] 标出 A、D、B 的行；`seqused_k` = [21, 6, 6]；`block_table` = [[7, 3], [4], [5]]。D 是因果掩码下三角，decode 请求 Q 长 1。decode attention 的算术强度 = 4 × 512 FLOP ÷ 512 B = 4，与 batch 无关。
</aside>

<!-- v -->

### 4 bit 权重：8 个数打包进一个 int32

![8 个 bf16 权重量化成 4 bit、打包进一个 int32 与解量化（组大小 8 的玩具例子）](/img/in-post/inference-side-operators-int4-pack.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /inference-side-operators.html 六.3。scale = 0.3105 ÷ 7，q = round(w ÷ scale)，存 q + 8（`uint4b8`），8 个 4 位数打包成 0xd58a2f7b；kernel 在寄存器里减 8 乘 scale。组大小 128 时每权重 4.125 bit，15.0 GB → 3.87 GB，读权重下限约 1.15 ms。H100 上 GPTQ 4 bit、组 128、bf16 激活选 Machete（CutlassW4A8 要 FP8 激活，被拒）。
</aside>

---

## 05 · 训练侧算子

**训练算子多出来的都是状态：保存的张量、RNG、矩、FP8 scale**

![Megatron SwiGLUFunction 打开 fp8_input_store 时 ctx 保存的张量与反向的取用](/img/in-post/training-side-operators-swiglu-ctx.svg){: style="max-height: 400px"}

- SwiGLU 一层为反向保存：逐元素 672 MiB，`SwiGLUFunction` 448 MiB，FP8 保存 224 MiB（32 层 21 / 14 / 7 GiB）

<aside class="notes" markdown="1">
原文 /training-side-operators.html。Llama 3 8B、seq 8192、bf16。
FP8 保存的代价：转换不带 scale，绝对值超过 448 饱和、很小的值变 0，反向的输入与梯度带误差（前向输出不受影响）；前向、反向各多一次约 0.21 ms 的转换；反向转回 bf16 时临时多出 448 MiB。
`derivatives.yaml` 688 条求导规则，公式引用了什么就保存什么；`_fused_rms_norm` 多返回 32 KiB 的 `rstd`。
</aside>

<!-- v -->

### 两种做法，两种分层

| | torchtitan | Megatron-LM + TE |
|---|---|---|
| 归一化 + 投影 | `_fused_rms_norm`、cuBLAS | `TELayerNormColumnParallelLinear` |
| attention | FlexAttention + Inductor | TE 的三后端之一 |
| SwiGLU、交叉熵 | ATen | Megatron 自己的融合算子 |
| 优化器 | fused AdamW，28 B / 参数 | TE → Apex → PyTorch（foreach 80 B） |

<aside class="notes" markdown="1">
torchtitan 几乎全部用框架与编译器层；Megatron-LM 把归一化加投影、attention 交给 TE。两边通信都经 `torch.distributed` 调 NCCL。
优化器退到 PyTorch 时 `--use-precision-aware-optimizer` 抛 `RuntimeError`。
TE delayed scaling 的状态每个线性层前向 [1024, 3]、反向 [1024, 2]，经 `get_extra_state` 进 checkpoint；丢了它，恢复后第一步用 scale 1。
同一份保存的张量三种省法：换格式（FP8）、换位置（CPU 卸载）、不存（重计算）；Megatron 不允许卸载与重计算同时打开。
</aside>

<!-- v -->

### 常见误区

- 「Megatron 的 SwiGLU 用 `torch.compile` 生成，属于框架层」——定义由 Megatron 维护、随它发版，属于引擎专属层
- 「FP8 保存只省显存、没有代价」——没有 scale，饱和与下溢会进梯度
- 「参数用 bf16 存就够了」——约 0.0003 的 Adam 更新在 1.0 附近被舍入掉，参数不动
- 「重计算不恢复 RNG 只是有点噪声」——掩码换了，梯度对应另一个网络，不报错

<!-- v -->

### autograd 图：前向时建、存，反向时走、放

![s = silu(y1) * y2 前向时建出的 autograd 图](/img/in-post/training-side-operators-autograd-graph.svg){: style="max-height: 440px"}

**求导规则引用了什么，节点就保存什么**

<aside class="notes" markdown="1">
原文 /training-side-operators.html 三.1。y1 = [1, -2]，y2 = [2, 0.5]，PyTorch 2.2.2 CPU 实跑：`MulBackward0` 存 h 与 y2，`SiluBackward0` 存 y1；y1.grad = [1.8553, -0.0454]。反向后保存的张量被释放，再读会报 Trying to backward through the graph a second time。
手写反向用 float64 小形状的 `gradcheck` 查：把 `(1 - s)` 写成 `(1 + s)`，前向一致，gradcheck 报数值 0.0879 对解析 0.1212。
保存不复制，保存后原地修改会被版本号拦下（is at version 1; expected version 0）。
</aside>

<!-- v -->

### 保存的激活：前向堆到 32 层，反向一层层放

![一步训练中 SwiGLUFunction 为反向保存的字节数](/img/in-post/training-side-operators-saved-memory.svg){: style="max-height: 420px"}

**峰值在前向刚结束时：bf16 14 GiB，FP8 7 GiB**

<aside class="notes" markdown="1">
原文 /training-side-operators.html 四.1、四.3、四.5。FP8 保存的 7 个玩具数：普通值误差约 3%，0.0009 变 0，470 饱和到 448；[64, 512] 上反向梯度误差 2.9%（bf16 舍入本身 0.17%）。CPU 端 PyTorch v2.13.0 之前超范围转 e4m3fn 得 NaN，CUDA 端一直饱和。
三种省法的账（一层）：FP8 保存省 224 MiB、多约 0.42 ms；卸载省 448 MiB、PCIe 单向约 7.3 ms；重算 MLP 省至少 672 MiB、多约 2.9 ms。先算够不够，再算时间占比，最后看精度与互斥。
</aside>

<!-- v -->

### torchtitan SelectiveAC：每层存 5 个里的 4 个大输出

![torchtitan SelectiveAC 对 Llama 3 8B 一层中每个算子的决定](/img/in-post/training-side-operators-selective-ac.svg){: style="max-height: 400px"}

**矩阵乘隔一个重算，逐元素全部重算：一层约 512 MiB**

<aside class="notes" markdown="1">
原文 /training-side-operators.html 五.1。计数器每层重建，第 1、3、5 个矩阵乘（wqkv、w1、w2）保存，wo、w3 重算；flex_attention 保存。32 层约 16 GiB；FullAC 只存层输入 2 GiB，多一整遍前向（约 +33% GEMM）。
不恢复 RNG 的反例：CPU 上 checkpoint 一段 dropout，preserve_rng_state=False 时 w 的梯度最大差 6.44。
</aside>

<!-- v -->

### 参数为什么用 float32 存

![bf16 在 1.0 附近的可表示数与一次 -0.0003 的更新](/img/in-post/training-side-operators-bf16-update.svg){: style="max-height: 300px"}

**Adam 更新约等于学习率，bf16 在 1.0 附近一格 0.0078**

<aside class="notes" markdown="1">
原文 /training-side-operators.html 六.1。AdamW 第一步更新量恰为学习率：p = [1.0, -0.5]、g = [0.2, -0.01] 时都是 0.0003。每卡模型状态 16 字节 / 参数（参数、梯度、两个矩各 4 字节），torchtitan 8 卡约 16.1 GB。fused AdamW 在 GPU 0 上 227 个分片、15381 块、49 次启动（CUDA 12 构建），for-loop 1816 次。
Megatron 示例 `--grad-reduce-in-bf16`：16 个 micro-batch 在 bf16 里累加，误差 0.53%（fp32 7.7e-8）。
TE v2.18 加载 delayed scaling 的 `_extra_state` 默认拒绝（pickle），要设 NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1；空的 `_extra_state` 会被静默跳过。
</aside>

<!-- v -->

### 重计算：RNG 与 scale 换回第一遍的值

![重计算前后 RNG 状态与 FP8 scale 的暂存和恢复](/img/in-post/training-side-operators-recompute-state-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /training-side-operators.html 五.2–五.3，原文里这张图可以逐步播放。TE v2.18 的 `checkpoint`：第一遍前向存 RNG 副本 S0，`copy_forward_fp8_meta_tensors_for_recompute` 把 scale 224 连同 amax 历史克隆进队列；之后 RNG 前进到 S5、scale 更新为 448 / 3.2 = 140。反向重算前记下 S5、换回 S0，`get_old_fp8_meta_tensors_for_recompute` 另存 140、取回 224，重算出的 y′ 与 y 一致；结束时 `restore_fp8_meta_tensors` 写回 140，RNG 恢复成 S5。
</aside>

<!-- v -->

### delayed scaling：一次尖峰管 history_len 步

![delayed scaling：amax 历史滚动与 scale 更新（历史缩小为 4 行）](/img/in-post/training-side-operators-delayed-scaling-steps.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /training-side-operators.html 七.1，原文里这张图可以逐步播放。scale 来自历史：第 t 步的尖峰 3.2 × 224 = 717 饱和；写进第 0 行后历史最大 3.2，新 scale = 448 / 3.2 = 140；滚动时整体上移一行、本步值移到最后一行、第 0 行清零（TE v2.18 `delayed_scaling.cu`）。尖峰要滚 4 次才被挤掉，真实 history_len 1024。
</aside>

---

## 06 · 训练算子与推理算子的对比

**契约统一、实现分离：分叉的根源是要不要反向、M 多大**

![同一个 SwiGLU 在训练与推理两侧的输入、输出与保存](/img/in-post/training-vs-inference-operators-swiglu.svg){: style="max-height: 420px"}

- `gate_up` 训练 2493、decode 62.9，拐点 295，相差 40 倍

<aside class="notes" markdown="1">
原文 /training-vs-inference-operators.html。
共享：同一套 schema（2585 条定义，训练多出 209 条带 `backward` 的定义和 688 条求导规则）、参考实现、`F.linear` → cuBLAS、FlashAttention 一族与 FlexAttention、NCCL。
同一个 SwiGLU：Megatron 返回新张量、存 448 MiB；vLLM 的 `silu_and_mul(Tensor! result, Tensor input) -> ()` 由调用者分配输出、什么都不存。玩具行 [1, −1, 2, 3] 两边都得 [1.46212, −0.80682]。
</aside>

<!-- v -->

### 瓶颈相反：屋顶模型上的位置

![H100 屋顶模型上训练与 decode 的主要算子](/img/in-post/training-vs-inference-operators-roofline.svg){: style="max-height: 440px"}

**gate_up 的交叉点在 M ≈ 322；RMSNorm 两边都在最左下角**

<aside class="notes" markdown="1">
算术强度 = 1 / (1/M + 1/K + 1/N)。dgrad、wgrad 与前向同样三个维度，算术强度都是 2493，一层投影是前向的 3 倍计算量；wgrad 沿 8192 个 token 求和，只有训练有。
decode 攒到 256 仍是 238.9，带宽受限；4 bit 权重把交叉点降到约 81。
训练靠 FP8 Tensor Core 提算力、靠融合 / FP8 保存 / 重计算省显存；decode 靠低比特少读字节，靠攒 batch、CUDA Graph、split-KV。
</aside>

<!-- v -->

### 同一个 RMSNorm 的账

| | 训练（M = 8192） | decode（M = 64） |
|---|---|---|
| 契约 | 返回输出和 `rstd` | `Tensor!` 原地改写，`-> ()` |
| 一步的 kernel | 前向 65 + 残差 64，反向 130 | 65 |
| 为反向保存 | 约 4.06 GiB | 0 |
| 一次前向访存 | 128 MiB，≥ 40 µs | 2 MiB，≥ 0.63 µs |
| 线程块 | 固定，与 M 无关 | token < 256 用 1024，否则 256 |

<aside class="notes" markdown="1">
65 次调用 = 32 层 × 2 + 最后一次。训练每次存 input 64 MiB + rstd 32 KiB；反向 2 个 kernel（dx、沿 8192 行求和的 dweight）。只有访存一行来自 M 的大小（正好 128 倍）；其余来自要不要反向和 M 变不变。
坑：权重与输入类型不一致时 PyTorch 打印 Mismatch dtype ... Cannot dispatch to fused implementation，退回 8 次 ATen 调用的组合实现。
65 个请求补齐到 72 行；RMSNorm 一行一行独立，补齐行无害，KV 写入靠 slot_mapping = −1 跳过。
</aside>

<!-- v -->

### CUDA Graph 与确定性

| | 训练 | decode |
|---|---|---|
| CUDA Graph | torchtitan 前向 + 反向录一张，形状变了抛 `ValueError` | 按 51 个 token 数各录一张并补齐 |
| 确定性 | 两次运行相同，难在反向 | 批不变，难在 split-K、split-KV、随 token 数变的线程块 |

<aside class="notes" markdown="1">
浮点加法不满足结合律：bf16 的 [256, 1, 1, 1] 三种顺序得 256、258、260。vLLM 的批不变模式把 fused_add_rms_norm 的线程块固定为 1024、split-KV 段数固定为 1。
误区：「训练和推理的算子是两套，应该各管各的」——契约也分两套，训推不一致就没有基准可比；「kernel 只留一套最省事」——瓶颈相反，一套两边都不最优。
训推不一致的玩具：RMSNorm 第三个元素，PyTorch kernel 舍入一次得 1.8671875，vLLM IR 参考实现舍入两次得 1.859375，差一格。
</aside>

---

## 07 · 算子库的分层与归属

**四层按作用范围分，与工具链正交；承诺签在算子契约这一层**

![四层算子库与正交的工具链](/img/in-post/operator-library-layering-and-ownership-four-layers.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /operator-library-layering-and-ownership.html。
四层：硬件厂商库（cuBLAS、cuDNN、NCCL）、独立领域库（FlashInfer、FlashAttention、DeepGEMM、TE）、框架与编译器（ATen、SDPA、FlexAttention、Inductor）、引擎专属（vLLM `csrc`、SGLang kernel 包、Megatron-LM `fusions`）。
分层看维护者、发版单位、作用范围，不看技术栈；依赖只指向作用范围更大的层。
性能承诺写在契约层、由框架持有：schema、参考实现、容忍度、真实形状集合，加指定硬件、性能基线与退化阈值，自动验收。
</aside>

<!-- v -->

### 发版节奏与钉版本

![2026 年 6 月到 9 月各库的发版时间线与钉版本关系](/img/in-post/operator-library-layering-and-ownership-release-timeline.svg){: style="max-height: 420px"}

- NCCL 约 16 周、PyTorch 约 8 周、TE 约 4.5 周、FlashInfer 与引擎约 2 周；NCCL 2.29.7 到 vLLM 用了 178 天

<aside class="notes" markdown="1">
NCCL 2.29.7（2026-02-27）经 PyTorch 2.13.0（隔 126 天）、vLLM v0.28.0（再隔 52 天）。
归属按调用点和配置说：同一个 RMSNorm，TP=2 时，融合 pass 启用且编译区间上界不超过融合上限，匹配点才走 FlashInfer；未融合时由 Inductor 生成，`--enforce-eager` 是 vLLM 自己的 kernel。
层间契约四种形式：精确 wheel 版本、版本范围加运行时探测、C ABI（pynccl）、算子 schema 与 Python API。Megatron-LM 120 处 `is_te_min_version`。
`benchmark_rmsnorm.py` 有三层实现对比和 40 组形状，但缺硬件约定、阈值，不进 CI，还不是承诺。验收流程：CI 触发 → 固定硬件 → 按 tolerances.py 比数值 → 40 组形状计时 → 与基线比，超阈值打回；脚本只有中间两步。
</aside>

<!-- v -->

### 修复与止血：到达用户的时间不同

![TP=2 的 RMSNorm 出错时，止血与修复各自到达用户的时间](/img/in-post/operator-library-layering-and-ownership-fix-vs-stopgap.svg){: style="max-height: 420px"}

**修复写在出错的那一层，止血写在离用户最近的那一层**

<aside class="notes" markdown="1">
例子：vLLM v0.28.0、TP=2，RMSNorm 走 FlashInfer 的 allreduce_fusion 时输出不对，要求两周内修好。
部署者当天用 `-cc '{"pass_config": {"fuse_allreduce_rms": false}}'` 关 pass：用户给的值优先于 -O2 默认值。vLLM 下一版（约 2 周）对受影响配置默认关 pass。
修复要串两个发版单位：FlashInfer 发版 → vLLM 改钉 flashinfer-python==0.6.16.post3 → vLLM 发版，2 到 6 周；到达后重新打开 pass。
</aside>

<!-- v -->

### 定层三问：代码在哪个 wheel、谁维护、几个使用方

| 调用 | 实际代码所在 | 使用方 | 层 |
|---|---|---|---|
| KV 写入 `reshape_and_cache_flash` | `vllm` | 只有 vLLM | 引擎专属 |
| 采样 `top_k_top_p_sampling_from_logits` | `flashinfer-python` | 多个引擎 | 领域库 |
| `F.linear` 的矩阵乘 | `cuda-toolkit`（cuBLAS） | 整个 CUDA 生态 | 厂商库 |
| Megatron 的 `swiglu` | `megatron-core` | 只有 Megatron | 引擎专属 |

**接口由谁的私有数据结构决定，算子就归谁**

<aside class="notes" markdown="1">
KV 写入按 vLLM 的 slot_mapping 寻址：slot 115、block_size 16 → 第 7 块第 3 行；FlashInfer 的 append_paged_kv_cache 要 batch_indices、positions、kv_indices、kv_indptr、kv_last_page_len 五个张量。挪进 FlashInfer，vLLM 每改一次 KV 布局都要等 2 到 6 周。
Gemma 的 RMSNorm（乘 1 + w）不新增算子：forward_native 算出 1 + w 后调已有的 IR 算子 rms_norm，TP > 1 时融合模式把 weight_bias 设成 1.0。
Megatron 的优化器在 import 时按装了哪个包三选一：TE → Apex → PyTorch AdamW。
</aside>

<!-- v -->

### 同一个 RMSNorm：融合 pass 把两个节点换成一个

![AllReduceFusionPass 替换前后一个 rank 上的 FX 图与缓冲区（玩具：hidden 4，两卡）](/img/in-post/operator-library-layering-and-ownership-fx-replace.svg){: style="max-height: 440px"}

**H100、TP=2：融合候选为 64 处带残差 + 1 处无残差**

<aside class="notes" markdown="1">
玩具：两卡部分和 [1,0,1,1] + [0,1,1,1] = [1,1,2,2]，加残差 [0,1,1,2] 得 [1,2,3,4]，rstd 0.36515，bf16 输出 [0.36523, 0.73047, 1.09375, 1.46094]。
真实规模 batch 64：带残差模式从约 3 MiB 降至 2 MiB，64 处约少读写 64 MiB。首层是无残差模式，不计入这笔估算；实际启动数看 trace。融合只在 pass 启用且编译区间上界不超过融合上限时发生。
上限 = min(字节上限 ÷ 8 KiB, max_num_batched_tokens)：TP=2 是 8192，TP=8 是 64；只为 eps 1e-5、1e-6 注册模式。
认错层的后果：改 vLLM csrc 的 RMSNorm kernel 不影响 FlashInfer 的融合路径。用 VLLM_LOGGING_LEVEL=DEBUG 看 Replaced N patterns；要测引擎 kernel 用 --enforce-eager。
</aside>

<!-- v -->

### 约束写错了层：NCCL 下限

![nvidia-nccl-cu13 的版本约束求交（版本不按比例）](/img/in-post/operator-library-layering-and-ownership-pip-conflict.svg){: style="max-height: 420px"}

**NCCL 版本归框架拥有，领域库只能在运行时检查**

<aside class="notes" markdown="1">
torch 2.13.0 钉 ==2.29.7，FlashInfer 若写 >=2.30.7，交集为空，pip 换掉 torch，aarch64 上退到 CPU 版 torch 2.10.0。
FlashInfer v0.6.18 实际只在 nccl_ep 后端、compute capability ≥ 10.0 时运行时比较，低于 2.30.7 抛 MoEEpConfigError。
pynccl 直接签 C ABI：18 个 ctypes 声明由 vLLM 自己维护，必需符号缺失时 pynccl 被停用，参数布局错了 ctypes 查不出来。
</aside>

---

## 08 · 算子的放置判据

**六条判据，状态耦合优先：读状态的 kernel 交出去，翻译层留下**

![reshape_and_cache_flash 与 fp8_gemm_nt 的参数各由谁产出](/img/in-post/operator-placement-criteria-arg-sources.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /operator-placement-criteria.html。
`reshape_and_cache_flash` 八个参数六个来自 vLLM 私有结构；DeepGEMM `fp8_gemm_nt` 只有激活、权重、各自的 scale 和输出。
六条：状态耦合、跨框架复用、算法收敛、硬件亲和、发版节奏、维护归属。
</aside>

<!-- v -->

### KV 写入对 FP8 block GEMM

| 判据 | KV 写入 | DeepGEMM FP8 GEMM |
|---|---|---|
| 状态耦合 | 8 个参数 6 个来自私有结构 | 无私有状态 |
| 跨框架复用 | 只有 vLLM 用 | vLLM、SGLang、FlashInfer |
| 算法收敛 | 存储类型 5 → 17 种 | 1 × 128 激活、128 × 128 权重 |
| 硬件亲和 | 带宽受限的拷贝 | 按 `9.0a`、`10.0f`、`12.0f` 编译 |
| 发版 / 维护 | 随 vLLM 两周一版 | 钉上游，DeepSeek 维护 |

<aside class="notes" markdown="1">
KV 存储类型从 v0.10.0 的 5 种变成 v0.28.0 的 17 种。交出去的只是 kernel，分组检查、按模型排除、权重布局转换仍在 vLLM 里。
七个算子：KV 写入、custom all-reduce 留在引擎；FP8 块量化 GEMM、decode attention 进领域库；RMSNorm 交给框架与编译器；MoE 框架在引擎、专家 GEMM 在领域库；采样 kernel 在领域库、请求状态与回退在引擎。
放错层的代价不对称：太高是复制（SGLang 的 custom all-reduce 改编自 vLLM v0.8.2，MoE 配置 330 对 370 个），可以事后下沉；有状态的放太低，格式两个仓库共同拥有，很难收回。
</aside>

<!-- v -->

### 一个 -1 就离不开引擎

**不认识 -1 的写入，每个补齐行每步改坏 64 KiB 的 KV**

![补齐行的 -1 交给通用下标写入与交给 vLLM 写入 kernel 的结果](/img/in-post/operator-placement-criteria-neg-slot.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
玩具：8 个 slot，`slot_mapping = [4, 5, 6, -1]`。`cache[slot_mapping] = key` 把 -1 读成最后一个，slot 7 里请求 B 的 [9, 9] 被改成 [0, 0]（PyTorch 2.2.2 CPU 实跑）；`reshape_and_cache_flash` 见 `slot_idx < 0` 直接 return。
真实规模：Llama 3 8B、TP=2，每卡 4 个 KV head，一个 token 一层 2 KiB，32 层 64 KiB。SGLang 用预留的 0 号 slot 吸收补齐行，两套约定交叉使用就出错；库的通用测试不保证覆盖引擎私有约定，要用集成测试守住，两边也可共享契约样例。
</aside>

<!-- v -->

### 修复到达用户的天数

**每往下一层，等待叠加一段：15、35、116、296 天**

![一个修复合入不同的层之后，最晚多少天随 vLLM 到达用户](/img/in-post/operator-placement-criteria-arrival-delay.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
发版间隔取最近几个版本里最长的一次（vLLM 15、FlashInfer 18、PyTorch 64、NCCL 118 天），钉版本延迟取 vLLM v0.28.0 一例（FlashInfer 17、PyTorch 52、NCCL 到 PyTorch 126 天）。
KV 存储类型 13 个月加了 12 种；写入 kernel 若在 FlashInfer，每种多等 20 天。
硬件亲和要按真实形状算：FP8 qkv_proj decode（M = 64）算术强度 122 FLOP/B，带宽受限；prefill（M = 8192）2114，算力受限；RMSNorm 约 1，交给编译器。
排查：启动日志 `Selected <类名> for Fp8LinearMethod`；`Custom allreduce is disabled ...`；带 `seed` 的请求让整批采样离开 FlashInfer。
FP8 块量化线性层的选择分两次：启动时按 8 项候选表挑类（H100 上第 1 项 `FlashInferFp8DeepGEMMDynamicBlockScaledKernel` 要求 FlashInfer 与 DeepGEMM 同时可用，B200 上落到第 2 项 DeepGEMM），之后每次前向用 `torch.cond` 按 M 分：M < 32 走 FlashInfer，M ≥ 32 走 DeepGEMM（DeepSeek-V3.1 的 GSM8K 88% 对 95%）。
状态耦合为什么优先：KV 格式由 vLLM 里四处共同定义（block_table、slot_mapping 及两种 -1、cache_dtype、KV 布局），写入 kernel 是交汇点；读路径跨仓库的只有块号这种显式参数。
</aside>

<!-- v -->

### 采样按整批回退

**一个请求带种子，整批采样离开 FlashInfer**

![带种子的请求让整批采样离开 FlashInfer](/img/in-post/operator-placement-criteria-seed-fallback.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
`SamplingStates` 按请求槽位存温度、top_p、`seeds_set`、`seeds`；`Sampler.sample` 用 `np.any(seeds_set[idx_mapping_np])` 判整批。没传 seed 的槽位也有随机种子，`seeds_set` 才区分用户要不要可复现。
真实规模：batch 64 里 1 个请求带种子，64 行一起改走 `apply_top_k_top_p` 加 `gumbel_sample`；没有逐步日志，启动时只打一次 `Using FlashInfer for top-p & top-k sampling.`。
</aside>

<!-- v -->

### 常见误区

- 「硬件亲和度高就该放进厂商库」——custom all-reduce 亲和度很高，仍因状态耦合留在引擎
- 「FlashInfer 有 `append_paged_kv_cache`，KV 写入就该用它」——要改用 FlashInfer 定义的格式，两个引擎都不用
- 「功能一样就能共用」——vLLM 与 SGLang 的 KV 写入做同一件事，补齐约定是 -1 对 0，契约不同

---

## 09 · 多实现的选择与回退

**四套选择机制并存，决定时间点随耦合程度；没有一套满足全部四条件**

![choose_mp_linear_kernel 在 H100 上对两个 MPLinearLayerConfig 逐个检查 CUDA 候选表](/img/in-post/multiple-implementations-selection-and-fallback-mp-candidates.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /multiple-implementations-selection-and-fallback.html。
四套：`CustomOp` 按平台选整层 forward；低比特线性层每平台一张有序表选第一个 `can_implement`；IR 算子按优先级与 `supports_args`；attention 后端全部求值后取优先级最高。牵动权重或 KV 布局的只能构造时选一次。
H100 上 Llama-3-8B GPTQ 的 `qkv_proj` 先被 `CutlassW4A8LinearKernel` 拒绝（要 FP8 激活），再被 `MacheteLinearKernel` 接受，权重随即重排：`machete_prepack_B` 后 `qweight` 仍是 int32 (512, 6144)，换成 Marlin 则是 (256, 12288)，字节数相同、布局互不相认，运行时想换 kernel 就得存两份（Llama-3-8B 多约 3.49 GB）。全被拒时拼出全部拒绝理由抛 `ValueError`，CUDA 表没有兜底。
</aside>

<!-- v -->

### 同一模型，四个投影选到不同 kernel

| 层（Llama-2-7B，act-order，TP=4） | 每卡 `partition_weight_shape` | 选中 |
|---|---|---|
| `qkv_proj` | (4096, 3072) | Machete |
| `o_proj` | (1024, 4096) | Marlin |
| `gate_up_proj` | (4096, 5504) | Machete |
| `down_proj` | (2752, 4096) | 八个全拒，`ValueError` |

**行并行切开输入维 + act-order，是大 TP 下最常见的失败**

<aside class="notes" markdown="1">
按 v0.28.0 各候选 `can_implement` 推出，未实跑。down_proj 的八条理由逐条追加进 `failure_reasons`，循环结束后拼进异常消息（图见原文第二章第 4 节）。
修法：TP 改 2，每卡输入维 5504 是 128 的倍数，Marlin 能做；或换 `desc_act: false` 的 checkpoint，TP=4 时 Machete 能做（Marlin 反而不行：2752 不能被 group size 128 整除）。`--quantization gptq` 仍走同一个 `AutoGPTQConfig`，没用。
</aside>

<!-- v -->

### 开关与排查：实际跑的是哪个 kernel

![六种开关设置下情形一的八个候选各自的结果（H100，Llama-3-8B 的 qkv_proj）](/img/in-post/multiple-implementations-selection-and-fallback-switches.svg){: style="max-height: 380px"}

**开关只能删候选；写错不报错，改完看日志里的 kernel 名**

<aside class="notes" markdown="1">
① 默认 Machete；② `VLLM_DISABLED_KERNELS=MacheteLinearKernel` → Marlin；③ 写成 "MacheteLinearKernel, MarlinLinearKernel"，`split(",")` 留下前导空格，Marlin 没被禁，仍是 Marlin（本想要 Triton）；④ `--linear-backend marlin` → Marlin；⑤ `cutlass` → 只剩 CutlassW4A8，被拒，`ValueError`；⑥ `deep_gemm` → 家族里没有，告警后不过滤，Machete。
排查四层：INFO 日志「Using … for AutoGPTQLinearMethod」（每种一行，无层名）；`VLLM_LOGGING_LEVEL=DEBUG`（attention、IR、CustomOp 的理由；低比特成功时的理由不记）；`LLM.apply_model` 读每层 `quant_method.kernel`（多进程要 `VLLM_ALLOW_INSECURE_SERIALIZATION=1`）；profiler 里 `_C::machete_mm` / `_C::marlin_gemm`。
</aside>

<!-- v -->

### 好的选择层四个条件

- 有序候选：平台给默认、部署者可覆盖
- 实现自己声明能力
- 表尾有必定成功的实现
- 选择结果可解释、可观测
- 回退越细、越频繁、越属正常工况越该静默并计数；越违背部署者意图越该报错

<aside class="notes" markdown="1">
IR 优先级表满足前三条，attention 后端可观测性最好。显式指定的 attention 后端不可用直接报错。
整层算子只在结构稳定、收益显著处做（MoE，经不透明的 `moe_forward`）；代价：`FusedMoEFactory` 48 个参数、编译器看不见、每个后端实现整层。
越层写法三处：模型代码、kernel 的 launch 函数、环境变量（16 个 `VLLM_ROCM_USE_AITER*`）。launch 函数那一处：Python 层选中 `CutlassFP8ScaledMMLinearKernel` 后，C++ 的 `cutlass_scaled_mm` 再按 SM 版本和编译宏选一代；构建时没开 `ENABLE_SCALED_MM_SM90`，H100 就落到 Ampere 分支，日志里看不出。
</aside>

<!-- v -->

### 反量化兜底的代价

![qkv_proj 一次 decode 调用的权重访存：原生 W4A16 kernel 与反量化再乘（H100，3.35 TB/s，条长按字节数成比例）](/img/in-post/multiple-implementations-selection-and-fallback-dequant-bytes.svg){: style="max-height: 300px"}

**多出来的是一份写回再读出的 bf16 权重：访存约 8.8 倍**

<aside class="notes" markdown="1">
`qkv_proj`（4096 × 6144）：原生 kernel 读 4 bit 权重 + scale 12.98 MB，3.9 µs；反量化再乘多写、多读一份 50.33 MB 的 bf16 权重，合计 113.64 MB，33.9 µs。
整个 Llama-3-8B 线性层每个 decode 步的权重访存下限从约 1.07 ms 变成约 9.4 ms。所以 CUDA 表宁可在启动时报错，也不放这样的兜底。
</aside>

<!-- v -->

### 常见误区

- 「选择失败会自动退到一个慢但能用的实现」——低比特线性层在 CUDA 上没有兜底，直接报错
- 「排在表里就可能被选中」——NVFP4 表把恒为真的模拟实现排在 Humming 前面，Humming 永远轮不到

---

## 10 · 数值契约与训推一致

**根源是浮点加法不满足结合律：换一种分段求和，结果就不同**

![同一行 8 个数在三种分段下的求和顺序与结果（bf16 累加，示意）](/img/in-post/numerical-contracts-and-train-inference-consistency-reduction-orders.svg){: style="max-height: 400px"}

- 同一请求单独跑与成批跑输出不同，默认不是 bug；开了 `VLLM_BATCH_INVARIANT=1` 仍不同才是

<aside class="notes" markdown="1">
原文 /numerical-contracts-and-train-inference-consistency.html。
三种不一致：同实现随 batch 组成、不同实现之间、精度格式。判别顺序：固定 batch → 确认精度格式 → 各自和高精度参考比，在容忍度内就是规约顺序的噪声。
批相关来源：`rms_norm` 线程上限 1024 或 256（hidden 4096、bf16 时实际 512 或 256 个线程），Triton attention 请求少时把 KV 切 16 段，cuBLAS split-K，张量并行 4 时 all-reduce 在 1024 个 token（8 MiB）处从 custom all-reduce 换到对称内存。
Hopper：cuBLASLt workspace 1 KiB、`CUBLAS_WORKSPACE_CONFIG=:16:8` 关 split-K；Ampere：把 `mm`、`addmm`、`matmul`、`linear` 换成 Triton persistent matmul。
四个选择（线程数、切 K、切 KV、all-reduce 实现）只看 num_tokens、num_seqs、有没有 prefill，这一行的数据不参与（原文二.2 的图）。末位差的去向：贪心解码要两个候选的 logit 比末位差还近才翻转，RL 的 ρ = exp(Δ) 没有门槛，每个 token 的差都进梯度（原文二.3 的图）。
</aside>

<!-- v -->

### 浮点格式：每个区间只有一排等距的数

![四种浮点格式的位布局与 bf16 在 256 附近的舍入](/img/in-post/numerical-contracts-and-train-inference-consistency-float-formats.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
bf16 尾数 7 位，[256, 512) 里格宽 2，只能表示偶数；257、263 正好在两格中间，舍入到偶数变成 256、264。机器精度：fp32 1.2e-7、fp16 9.8e-4、bf16 7.8e-3、e4m3 0.125，一次舍入的最大相对误差是它的一半。
</aside>

<!-- v -->

### rms_norm：token 数变了，累加顺序就变了

![rms_norm 按 token 数选线程数：同一行平方和的两种累加顺序](/img/in-post/numerical-contracts-and-train-inference-consistency-rmsnorm-steps.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /numerical-contracts-and-train-inference-consistency.html 三.1，原文里这张图可以逐步播放。平方值 [256, 1 ×7]，bf16 逐次舍入：单独跑 block 512 线程（画成 4 个），部分和 256、2、2、2 → 262；混在 300 个 token 里 block 256 线程（画成 2 个），线程 0 的三个 1 都被舍掉，256 + 4 → 260。block = min(4096 / 8, 上限)，批不变模式把上限固定为 1024，hidden 4096 时恒为 512。
</aside>

<!-- v -->

### MoE gate：差 fp32 一个最低位，第 8 个专家换人

![路由 gate 的分数差 fp32 一个最低位，bf16 舍入后 top-8 的第 8 名换人](/img/in-post/numerical-contracts-and-train-inference-consistency-moe-flip.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
CPU 复现：hidden 4096、64 个专家选 8 个，20 万个随机 token 里 1 个翻转。26 号专家 A 是 0x3fe97fff、B 是 0x3fe98000，B 正好在 bf16 中点上，舍入到偶数进到 1.828125。TitanRL 因此把推理侧 gate 的 bmm 换成和训练器一样的实现。
</aside>

<!-- v -->

### 逐层定位：回放同一份输入，和 fp64 比

![逐层定位：先用 hook 记录每个模块的输入输出，再把同一份输入回放给三份模块](/img/in-post/numerical-contracts-and-train-inference-consistency-layer-replay.svg){: style="max-height: 420px"}

**端到端只看出差异从哪放大，回放才能定位到算子**

<aside class="notes" markdown="1">
4 层小模型实跑：端到端第 0 层就差 1.56e-2（舍入位置不同，不是 bug），第 2 层的 norm 跳到 1.41e-1。回放后只有推理侧 layers.2.norm 是容差的 2.303 倍（bf16 累加平方和）。vLLM 上：enforce_eager=True，llm.apply_model 挂 hook（需 VLLM_ALLOW_INSECURE_SERIALIZATION=1），VLLM_DEBUG_DUMP_PATH 导出 FX 图看实际 kernel。
</aside>

<!-- v -->

### 为新算子定容差：参考要比两边都精确

| 比较对象（log_softmax，词表 128256） | 最大误差 |
|---|---:|
| 分块 kernel 对 fp64 | 2.15e-6 |
| PyTorch fp32 参考对 fp64 | 4.75e-5 |
| bug：bf16 累加 / bf16 输出 | 9.9e-2 / 1.25e-1 |

**拿 fp32 参考比，正确的 kernel 有 39 万个元素不过**

<aside class="notes" markdown="1">
六步：写契约 → 列误差来源 → 和更精确的参考实测 → 留余量定值 → 注入 bug 反向验证 → 写进 override_tolerance。logsumexp 的规约误差变成 logprob 的绝对误差，主要调 atol。两个办法：参考改 fp64、用默认值；或保留 fp32 参考，放宽到 atol 1e-4、rtol 0（实测最大差 4.96e-5）。Intel Mac、PyTorch 2.2.2 CPU 实测。
</aside>

<!-- v -->

### Hopper 关 split-K：两道闸落在同一次算法查询上

```mermaid
%% 图：默认配置与批不变模式下 cuBLASLt 挑算法时的限制（H100，PyTorch v2.14.0）
flowchart LR
    subgraph DEF["默认配置"]
        direction TB
        D2["<b>cublasLtMatmulPreference</b><br/>规约方案不限，workspace 1024 KiB"]
        D3["<b>AlgoGetHeuristic 挑 1 个</b><br/>M = 4 时可能挑中切 K 的算法"]
        D2 --> D3
    end
    subgraph BI["批不变模式"]
        direction TB
        B2["<b>cublasLtMatmulPreference</b><br/>REDUCTION_SCHEME_NONE，workspace 1 KiB"]
        B3["<b>AlgoGetHeuristic 挑 1 个</b><br/>只剩不跨 CTA 规约的算法"]
        B2 --> B3
    end
    DEF ~~~ BI
```

**不跨 CTA 规约、放不下部分和：M 再变也不切 K**

<aside class="notes" markdown="1">
原文六.3。`allow_bf16_reduced_precision_reduction = (False, False)` 让 PyTorch 给 preference 设 `CUBLASLT_REDUCTION_SCHEME_NONE`；`CUBLASLT_WORKSPACE_SIZE=1` 让 `MAX_WORKSPACE_BYTES` 是 1024。第三道 `preferred_blas_library("cublaslt")` 让 bf16 矩阵乘走这条路。M = 4、N = 6144 切 4 段的部分和要 384 KiB。
</aside>

<!-- v -->

### 容忍度与一致性四级

| 一致性 | 代价 / 例子 |
|---|---|
| 跨实现逐位相同 | 两边逐算子同一个 kernel，慢 2.4 到 2.9 倍 |
| 同实现批不变 | 固定规约顺序，关 split-K |
| 容忍度内（框架默认） | bf16 rtol 1.6e-2；`rms_norm` float16 放宽到 atol 1e-2 |
| 分布一致 | FP8 对 bf16 的误差有方向，只能分布级验收 |

**要哪一级由结果的使用者决定，每一级都要落成一个会失败的检查**

<aside class="notes" markdown="1">
容忍度默认表：float16 atol 1e-3、rtol 1e-3，bfloat16 rtol 1.6e-2（约 2 个机器精度），float8_e4m3fn 1e-1；`rms_norm` float16 放宽到 atol 1e-2、rtol 2e-3，理由（32768×16384 大形状上规约的舍入累积）写在同一个契约文件里。
dense 模型训推之间逐 token logprob 差在 1e-4 到 1e-3；FP8 权重在一个点积上差 −2.7e-2，六种分段下都一样。GSM8K 验收：0.375 − 0.08 = 0.295，1319 题至少答对 390 道。
误区：「批不变就是确定性」——批不变更强；「两边都开了批不变，训推就逐位一致」——两边 kernel 不同，规约顺序本来就不同。
</aside>

---

## 11 · 调优配置与性能回归

**调优配置是 kernel 的一部分却分开存放：缺了只打一条警告**

![调优文件名的字段、JSON 的键与按 M 取最近键的过程](/img/in-post/tuning-configs-and-performance-regression-config-lookup.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /tuning-configs-and-performance-regression.html。
新 GPU 没有 MoE 调优文件：`get_moe_configs` 打一条「Using default MoE config. Performance might be sub-optimal!」的 `warning_once`，改用 `get_default_config`；结果正确，可能更慢，没有指标、没有异常。修复是跑 `benchmark_moe.py --tune`。
330 个 JSON 覆盖 30 种 GPU 型号；键是 batch 大小，取离 M 最近的键；文件名里没有隐藏维度、top-k 和 kernel 版本。
文件名里的 N 是 `w2.shape[2]` = 7168：TP=2 把 gate、up、down 沿中间维 14336 切两半，一块卡上 gate 半块和 up 半块拼成 `w13_weight`（8, 14336, 4096），`w2_weight` 是（8, 4096, 7168）；一块卡一层专家权重 1344 MiB。
</aside>

<!-- v -->

### 找不到文件时：默认配置是几级阶梯

![Mixtral 在 18 个键上调优文件与默认配置的分块参数对比](/img/in-post/tuning-configs-and-performance-regression-default-vs-tuned.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
`get_default_config` 通用分支按 M 的几条阈值换档：BLOCK_SIZE_M 在 32 / 96 / 512，BLOCK_SIZE_N、K 在 64，num_warps 在 128，num_stages 在 32，GROUP_SIZE_M 看 M // E > 128（E=8 时 M ≥ 1032）。
和 H100 SXM 的调优文件逐键比：18 个键每个至少差一项，共 44 处，M = 256、512 各差 4 项。参数不同不等于耗时不同，要用 benchmark_moe.py 在卡上测。
</aside>

<!-- v -->

### kernel 改了，旧配置照样加载

![fused_moe_kernel 的源码改动与两个调优文件的修改时间](/img/in-post/tuning-configs-and-performance-regression-config-timeline.svg){: style="max-height: 300px"}

- Mixtral 在 H100 上的文件自 2024-03-14 未变，其间 `fused_moe_kernel` 改了 30 次
- 61 个文件带 `triton_version`，加载时被丢掉；9 个文件名加载器永远拼不出
- 生成一份：18 个 batch × 1920 个组合，34560 次带 JIT 编译的测量

<aside class="notes" markdown="1">
调优脚本用 Ray 每块卡起一个 BenchmarkWorker，按下标轮流派发 18 个 batch 大小，每块卡上串行测；ray.get 按派发顺序收齐后 zip 成 {M: 配置} 写一个文件，任何一个任务失败就一个文件也不写。
四种选择策略：静态优先级表、按形状的规则、离线调优表、在线 autotune；只有在线 autotune 把 kernel 源码哈希放进缓存键。
退化定位顺序：后端 → 调优文件命中 → kernel 层对比 → 用 `VLLM_TUNED_CONFIG_FOLDER` 换配置复原。
误区：「CI 会拦住性能退化」——MoE 的 CI 只比数值，性能基准手动触发、只给比值。
</aside>

<!-- v -->

### 分块参数决定程序块数与空行

![Mixtral 在 M = 16 时 fused_moe_kernel 的程序块网格（第一个 GEMM）](/img/in-post/tuning-configs-and-performance-regression-moe-grid.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
网格 = cdiv(32 + 8 × 15, 16) × cdiv(14336, 128) = 10 × 112 = 1120 个程序块；896 个有活，每块 16 行里 4 行是真 token；键 256 的 BLOCK_SIZE_M = 64 时只剩 6%。
共享内存估算 (BM·BK + BK·BN) × 2 B × stages：键 16 约 144 KiB，H100 单块上限 227 KiB；1920 个搜索组合里约三分之一超限，编译时 OutOfResources。
</aside>

<!-- v -->

### 为新卡补一份配置：六步

1. 日志里 `Using default MoE config` → 缺哪个文件
2. `benchmark_moe.py` 不加 `--tune`：默认配置的基线
3. 加 `--tune --save-dir`：生成 JSON
4. `VLLM_TUNED_CONFIG_FOLDER` 指向新目录再测：逐个 batch 大小比
5. `vllm bench latency` 前后各跑：端到端确认
6. 部署设环境变量上线，同时提 PR 进 `configs/`

<aside class="notes" markdown="1">
调优只比 20 次重放的平均值，噪声以内的组合谁被选中看运气：评审新配置看不加 --tune 的前后对比（100 次重放，每次 10 次算子调用；总耗时除以 100 × 10）。
两组样本独立时，均值差达到合并标准误 √(se₁² + se₂²) 的两三倍可触发复测；独立启动并交替跑新旧版本，复现后再对照可接受退化比例。
提交定位：v0.27.0 → v0.28.0 分叉点以来 601 个提交，59 个改 fused_moe/，3 个改 configs/（都不是 Mixtral 的 H100 文件），fused_moe_kernel 0 次；缩不下来用 git bisect run + kernel 层脚本。
</aside>

---

## 12 · 依赖、构建与交付

**三类交付物、三种接入方式、三层 ABI；JIT 与 AOT 不是二选一**

![vLLM v0.28.0 部署里的三类产物与各自钉版本的位置](/img/in-post/dependencies-build-and-delivery-artifacts.svg){: style="max-height: 420px"}

- vLLM 钉 FlashInfer `==0.6.16.post3`，SGLang 钉 `==0.6.18`：pip 无解，装不进同一个环境

<aside class="notes" markdown="1">
原文 /dependencies-build-and-delivery.html。
三类交付物：编进 wheel（vLLM 0.28.0 的 wheel 299.9 MiB，FlashAttention 占一半，CI 卡 500 MiB）、pip 装进来（FlashInfer 拆成源码包和两个超过 1 GB 的预编译包）、运行时 JIT 写进磁盘（`~/.cache/flashinfer/<版本>/<架构>/cached_ops`，H100 是 `90a`）。
0.6.17、0.6.18 的修复只有 SGLang 用户拿到；FlashInfer 改了接口，vLLM 只探测能力、不查版本，要到下次改钉版本才发现。
装不进同一环境的冲突只在 `flashinfer-python` 一个包上（`torch==2.13.0`、`apache-tvm-ffi==0.1.11` 两边相同）；拆开后 JIT 目录也分开：vLLM 用 `~/.cache/flashinfer/0.6.16.post3/90a/`，SGLang 用 `~/.cache/sglang/.cache/flashinfer/0.6.18/90a/`，同一个模块各编一次。
</aside>

<!-- v -->

### 三种接入方式

| 方式 | 适合 | 代价 |
|---|---|---|
| 按 commit 从源码构建（8 个 `external_projects`） | 要改代码、统一编译设置，或上游无可用发布 | 构建、体积、ABI 算在引擎头上 |
| pip 钉版本 | 接口稳定、上游自己发版与预编译 | 跟上游节奏，一个环境一个版本 |
| 运行时接入（插件、`kernels` 包） | 只有部分部署需要 | 兼容性交给部署者，出错只表现为静默回退 |

<aside class="notes" markdown="1">
8 个 `external_projects`：5 个自己组织、3 个钉上游。
三层 ABI：Python（`cp38-abi3`，DeepGEMM 的 pybind11 绑定例外，5 份 `_C.cpython-3XX`）、libtorch（`_C_stable_libtorch` 兼容 PyTorch ≥ 2.11）、CUDA 工具包与 GPU 架构。wheel 标签 `manylinux_2_28` 来自 `_rust_tool_parser` 引用的 `GLIBC_2.28`，算子扩展最高只要 2.14。架构列表决定体积：CUDA 12.9 的版本为 500 MiB 少编两个架构。
升 FlashInfer 0.6.16.post3 → 0.6.18 改四处：`requirements/cuda.txt` 两行、`docker/Dockerfile` 的 `FLASHINFER_VERSION`、重新生成 `docker/versions.json`；cubin 与 `flashinfer-python` 版本逐字相同、jit-cache 以同一版本开头，否则 `import flashinfer` 抛 `RuntimeError`。
误区：「`pip install vllm` 就带了 FlashInfer 的全部 kernel」——只带源码包，没有 `nvcc` 时 `has_flashinfer()` 为假。
</aside>

<!-- v -->

### FlashInfer 三个包：版本写在两处，导入时才核对

**忘改 Dockerfile：装包不报错，`import flashinfer` 才抛错**

```mermaid
%% 图：vLLM v0.28.0 镜像里 FlashInfer 三个包的版本写在哪、由谁检查
flowchart TB
    R["<b>requirements/cuda.txt</b><br/>python、cubin ==0.6.16.post3"]
    DF["<b>docker/Dockerfile</b><br/>FLASHINFER_VERSION=0.6.16.post3"]
    P["<b>flashinfer-python</b><br/>0.6.16.post3"]
    C["<b>flashinfer-cubin</b><br/>0.6.16.post3"]
    J["<b>flashinfer-jit-cache</b><br/>0.6.16.post3+cu130"]
    E["<b>import flashinfer：jit/env.py</b><br/>cubin 逐字相同，jit-cache 前缀相同，否则 RuntimeError"]
    R -. "只靠一行注释对齐" .- DF
    R --> P
    R --> C
    DF --> J
    P --> E
    C --> E
    J --> E
```

<aside class="notes" markdown="1">
原文 /dependencies-build-and-delivery.html 三.2。两个预编译包的 `pyproject.toml` 写 `dependencies = []`，pip 不知道它们和 `flashinfer-python` 有关；改了 `requirements/cuda.txt` 没改 Dockerfile，jit-cache 还是 `0.6.16.post3+cu130`，`startswith("0.6.18")` 为假，导入时报错。vLLM 的 `has_flashinfer()` 只看包在不在，不看版本。
缓存键（四.2）：FlashInfer 把版本、架构、模块名（9 个模板参数）写进路径，哪段变了在哪层分叉；Triton 把版本与自身文件、源码与特化、ptxas 版本与架构、编译选项、环境变量拼起来算 SHA-256，base32 成目录名。升级 FlashInfer 或把缓存挂到 B200（`100a`）都要整套重编；`python -m flashinfer clear-cache` 只删当前版本、当前架构的目录。
</aside>

<!-- v -->

### FlashInfer 模块加载：一把文件锁，只编一次

![FlashInfer 加载 sampling 模块：3 个 worker 抢文件锁，第一个编译、其余直接加载](/img/in-post/dependencies-build-and-delivery-flashinfer-lock-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /dependencies-build-and-delivery.html 四.1，原文里这张图可以逐步播放。没装 `flashinfer-jit-cache` 时 `try_load` 只认 `aot_path`，每个 worker 都返回 None、都去拿 `tmp/sampling.lock`；第一个拿到的跑 ninja + nvcc 编出 `sampling.so`，后面的依次拿锁，`build()` 里 ninja 发现产物已是最新、什么也不做，加载同一个 `.so`。张量并行 8 卡时是 1 次编译 + 7 次空跑（FlashInfer v0.6.18 `jit/core.py`）。
</aside>

<!-- v -->

### 架构列表决定 fatbin 的大小

![架构列表与 fatbin 大小：_C_stable_libtorch 每个架构的字节数，以及三个扩展 .so 的组成](/img/in-post/dependencies-build-and-delivery-fatbin.svg){: style="max-height: 440px"}

- `_C_stable_libtorch` 77.2 MiB 里 fatbin 占 52.9 MiB，每个架构的 SASS 平均 5.2 MiB

<aside class="notes" markdown="1">
原文 /dependencies-build-and-delivery.html 五.2。数字是用 pyelftools 读 PyPI 上 vLLM 0.28.0 x86_64 wheel 的 `.nv_fatbin` 段，按条目类型和架构号累加（条目在 `--compress-mode=size` 下压缩存放）。
nvcc 为每个架构编一份 SASS，按需加 PTX。SASS 只在同一主版本、次版本不低于它的 GPU 上跑；PTX 由驱动现编；`9.0a` 只在 9.0 上跑，`10.0f` 覆盖 10.x 一族。
FA2 整个扩展只为 8.0 编（SASS 221.4 + PTX 62.0 MiB），H100、B200 上走到 FA2 只能靠驱动现编 PTX；FA3 只有 sm_90。
PTX 只有 compute_80 / 89 / 90 三种，对应带 `+PTX` 的 kernel 列表：Marlin 的 `8.0+PTX`、`9.0+PTX`，`scaled_mm_c2x` 的 `7.5;8.0;8.7;8.9+PTX` 取松交集后得到 `7.5;8.0;8.9+PTX`。
</aside>

<!-- v -->

### 构建与加载错误：按出错的时刻查

| 时刻 | 报错 | 先查 |
|---|---|---|
| 构建 | `No supported CUDA architectures` | `TORCH_CUDA_ARCH_LIST` 与 `CUDA_SUPPORTED_ARCHS` |
| 导入 | `undefined symbol: _ZN2at…` | `c++filt` 还原；`torch.__version__` 对钉住的 2.13.0 |
| 调用 | `no kernel image is available` | `compute_cap` 对 `cuobjdump --list-elf` |
| 不报错 | INFO「Vendored deep_gemm not found either」 | 单独 `import vllm.third_party.deep_gemm` 看真错误 |

<aside class="notes" markdown="1">
原文 /dependencies-build-and-delivery.html 五.1、五.4。`_C_stable_libtorch.abi3.so` 的未定义符号里 libtorch C++ 0 个、C shim 88 个、CPython 1 个；DeepGEMM 的 `_C.cpython-312` 里 libtorch C++ 64 个、CPython 130 个（含 `_PyType_Lookup`），修饰名把参数类型编进名字，所以只能配编译时的 `torch`。
换了 `torch` 后 vLLM 仍能启动（stable ABI），但 DeepGEMM 的导入失败只打 INFO，`_moe_C_stable_libtorch` 的导入失败被 `contextlib.suppress` 吞掉。
CUDA 12.9 版本 wheel 在 B300（10.3）上：Blackwell 专用 kernel 只有 `10.0a`，报 no kernel image；CUDA 13 的 wheel 用 `10.0f` 覆盖。
</aside>

---

## 13 · 算子的准入与生命周期

**正确性由 CI 签字，进默认靠基准和人；删除沿引用链倒着拆**

![一个 vLLM 算子的五个状态：关口与产物（v0.28.0）](/img/in-post/operator-admission-and-lifecycle-states.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /operator-admission-and-lifecycle.html。
五个状态：提议 → 实验 → 默认 → 弃用 → 删除。四道自动检查：schema 逐字比对、注册矩阵、`test_impls` 的容忍度比对、`test_torch_opcheck`；只在 `vllm/ir` 或 `vllm/kernels` 改动时触发。进默认：`benchmarks/kernels/ir/` 下的基准手动运行，CODEOWNERS 维护者批准，写进 `get_default_ir_op_priority`。
稳定集合两种：PyTorch `core` 193 个条目（164 个算子），不许破坏；vLLM 是平台默认优先级表和默认 pass，改一行就换。
</aside>

<!-- v -->

### 删掉 PagedAttention 的引用链

![vLLM「Delete PagedAttention」（#47361）删掉的引用链](/img/in-post/operator-admission-and-lifecycle-paged-attention.svg){: style="max-height: 440px"}

- 最后一个包内调用者 2025-11-28 消失，2026-07-02 才删：中间七个月靠 CMake、测试和基准「活着」

<aside class="notes" markdown="1">
kernel 不在弃用政策覆盖范围内，可以一次删掉；用户可见的开关走三段：标弃用、默认关、再删。
`fused_add_rms_norm_static_fp8_quant`：2024-11 随 PR #9138 进入，默认配置下被 Inductor 融合取代，只在 `rms_norm` 或 `quant_fp8` 用手写 kernel 时启用，还有调用者，不能删。
它在 v0.28.0 的引用链：`fuse_norm_quant` 开关 → `rms_quant_fusion.py` 的 `FUSED_OPS` → `_C` 算子（schema 与 CUDA 实现）→ `layernorm_quant_kernels.cu` 与 CMake；`fix_functionalization.py` 按名字认它；`git grep` 搜名字找到 10 个文件，`CMakeLists.txt`、`test_fusion.py`（经 `FUSED_OPS`）和开关搜不到。
PyTorch 删 ATen 算子要在兼容性 allowlist 里加带日期的豁免，core 算子不能豁免。
</aside>

<!-- v -->

### 新 IR 算子交了什么：#36823

![PR #36823 往 IR 登记表里加的条目（vLLM）](/img/in-post/operator-admission-and-lifecycle-ir-admission.svg){: style="max-height: 420px"}

- 参考实现、容忍度例外、输入生成器、配置字段、测试，一个 PR 交齐

<aside class="notes" markdown="1">
`fused_add_rms_norm` 2026-05-02（UTC）随 #36823 进入：参考实现、fp16 容忍度例外（atol 1e-2、rtol 2e-3）、输入生成器都在 `vllm/ir/ops/layernorm.py`；`IrOpPriorityConfig` 加字段；`tests/kernels/ir/test_layernorm.py` 加注册矩阵和 4 个测试；4 个 provider；CUDA 默认表与 `rms_norm` 相同。
44 个文件，19 个没有 CODEOWNERS；作者是 `/vllm/ir` 唯一负责人，批准来自 zou3519（`/vllm/compilation`）和 xinyu-intel。
最常被打回：DCO 签名、pre-commit、没人 `/ci run`、为过 `test_impls` 放宽容忍度。
PyTorch 一侧：一条 `native_functions.yaml` 条目由 torchgen 生成绑定、分发注册和 c_shim（头文件不同就构建失败），求导、分解、vmap、DTensor、`overrides.py` 五处手写登记。合入看 `merge_rules.yaml`：规则要覆盖全部文件，#153666 的 21 个文件只有 `'*'` 规则接得住，按 v2.14.0 规则重放落在 Core Reviewers（ngimel 批准）。
</aside>

<!-- v -->

### 弃用的实际节奏

![vLLM 弃用政策与两次实际弃用的版本时间线](/img/in-post/operator-admission-and-lifecycle-deprecation-timeline.svg){: style="max-height: 440px"}

**gptq_marlin_24 两个版本后删除；环境变量改名当版就失效**

<aside class="notes" markdown="1">
`gptq_marlin_24`：2024-05 #4790 准入（v0.4.3）；2026-01-08 #31688 进入 `DEPRECATED_QUANTIZATION_METHODS`，v0.14、v0.15 默认报错，`--allow-deprecated-quantization` 可重开；#32688 删除，随 v0.16.0。没有替代 kernel，迁移就是换模型。
删除 PR 20 个文件，按名字 `git grep` 只找到 11 个；`_custom_ops.py` 的条件块里还有另外 9 个算子的 Fake 实现，要挪走而不是整块删。
PyTorch `torch.cholesky`：v1.9 起警告里写好替换写法（`torch.linalg.cholesky(A).mH`），v2.14.0 删除，留一个只会报错的同名函数，allowlist 两条永久豁免。
</aside>

---

## 14 · 算子在库之间的流动

**下沉三步：库里有、引擎切过去、引擎删掉自己的**

![融合 all-reduce + RMSNorm 在 FlashInfer、SGLang、vLLM 之间的时间线](/img/in-post/operators-flowing-between-libraries-ar-norm-timeline.svg){: style="max-height: 320px"}

- 融合 all-reduce + RMSNorm：进 FlashInfer 到 vLLM 默认打开，215 天

<aside class="notes" markdown="1">
原文 /operators-flowing-between-libraries.html。
2025-06-18 移植进 FlashInfer，vLLM 2026-02-11 在 `-O2` 下默认打开。2026-02-15 发现 DeepSeek V3 NVFP4 上出错，vLLM 对未显式设置的用户关掉默认，02-20 升 FlashInfer 后重新打开。
来源是 TensorRT-LLM 的内部 kernel；SGLang 07-02、vLLM 07-11 接入。止血的前提是引擎留着不融合的路径（FlashInfer 0.6.3 → 0.6.4）。
PagedAttention 走完三步（2026-07-02 删除 1472 行，ROCm 的一份还在）；custom all-reduce 被复制进 SGLang 与 FlashInfer，没有引擎切过去，是复制不是下沉。
跨引擎复用：kernel 一份、接入代码两份（vLLM 在编译 pass 里替换，SGLang 在模型层调用）。
沉到框架：torchtitan 改用 `nn.RMSNorm`，吞吐 5233 → 5173，约 1.1%。
</aside>

<!-- v -->

### 拿回四种程度：分支对钉上游

![vLLM 的 FlashAttention 分支与上游，以及 DeepGEMM 的两种钉法（提交图）](/img/in-post/operators-flowing-between-libraries-fork-vs-pin.svg){: style="max-height: 420px"}

- 钉上游 → 维护分支 → 打补丁 → 移植；FlashAttention 分支一年改 32 次钉的提交、88 个独有提交

<aside class="notes" markdown="1">
分支里装的是 vLLM 持续要改的：上游没有的参数（`cp_world_size`、`s_aux`、`fa_version`）、自己的 CMake 与包名、stable ABI 绑定；一年 32 次改钉的提交、3 次回滚。
DeepGEMM vLLM 不改，钉上游 `nv_dev` 的一个提交，代价是按 Python 版本构建、ABI 白名单、兼容层。SGLang 对 DeepGEMM 做了相反选择：维护 TVM FFI 绑定的分支。
误区：「库里有了就算下沉了」——引擎没删自己的那份，负担没转移；「钉上游没有代价」。
</aside>

<!-- v -->

### 跨引擎复用：kernel 一份，接入两套

```mermaid
%% 图：同一个 allreduce_fusion 的两条接入路径（H100，TP=2，Llama 3 8B）
flowchart TB
    subgraph VL["vLLM v0.28.0：编译期决定"]
        direction TB
        V1["<b>AllReduceFusionPass</b><br/>≤ 8192 个 token 的区间替换"]
        V2["<b>call_trtllm_fused_allreduce_norm</b><br/>≤ 32 MiB one-shot，fp32_acc=True，原地"]
        V1 --> V2
    end
    subgraph SG["SGLang v0.5.19：调用时决定"]
        direction TB
        S1["<b>RMSNorm 前向</b><br/>≤ 2048 个 token 才融合"]
        S2["<b>flashinfer_allreduce_residual_rmsnorm</b><br/>one-shot 交给 FlashInfer，fp32_acc=False"]
        S1 --> S2
    end
    K["<b>flashinfer.comm.allreduce_fusion</b><br/>同一个 kernel"]
    V2 --> K
    S2 --> K
```

**8192 个 token 的块：vLLM 融合走 two-shot，SGLang 不融合**

<aside class="notes" markdown="1">
vLLM 在编译期按区间替换（上限 8192 个 token），one-shot 门槛 32 MiB 是自己的表；SGLang 在调用时判断，本步超过 2048 个 token（`FUSE_ALLREDUCE_MAX_BATCH_SIZE`）不融合，one-shot 交给 FlashInfer 的启发式（TP=2 时通信量 ≤ 512 MiB）。2048 个 token 时两边都是 one-shot。
钉不同版本：vLLM 的 0.6.16.post3 在 07-25 分出的补丁分支上，比 #3903 晚十天发版却不含它；SGLang 的 0.6.18 含 #3903 与 #4358。查包含关系用 `git merge-base --is-ancestor`，不看版本号和日期。
按 kernel 分发：SGLang 登记了 kernel hub 的 `sgl-flash-attn3`，但 `SGLANG_USE_SGL_FA3_KERNEL` 默认为真，FA3 默认来自 `sglang-kernel`；设成 0 才去 hub，任何异常都回退。
</aside>

<!-- v -->

### 新旧实现并存：按编译区间分工

![vLLM v0.28.0 里新旧两份实现并存的数据结构：编译区间与每个区间的图（H100，Llama 3 8B）](/img/in-post/operators-flowing-between-libraries-ranges.svg){: style="max-height: 440px"}

**两卡默认配置只有一个区间，全部融合**

<aside class="notes" markdown="1">
上限 64 MiB ÷ 8 KiB = 8192 个 token，正好等于 H100 上 `vllm serve` 默认的 `max_num_batched_tokens`，`_set_compile_ranges` 只在「小于」时加切点。四卡时 2 MiB 折合 256 个 token，切出不融合的 `Range(257, 8192)`。
FlashInfer 接过 kernel 也接过状态：`trtllm` 后端每张卡约 512 MiB 工作区（128 MiB buffer + 3 × 128 MiB lamport + 2 KiB 标志位），进程组只在创建时用一次。
</aside>

<!-- v -->

### 一次迁移的五步与三类坑

| 步骤 | vLLM 的做法（融合 all-reduce） |
|---|---|
| 接口适配 | 注册自定义算子 + fake 实现，原地语义对齐 |
| 双实现对拍 | `assert_close` 1e-2 + 替换次数 65 + 基准 |
| 切换开关 | `fuse_allreduce_rms` 三态，`-O2` 给默认 |
| 删除旧实现 | 还没到：旧 kernel 仍是别的配置的主实现 |

Table: 迁移五步（判断何时迁之后）

**先关开关二分新旧路径，再查版本和替换次数**

<aside class="notes" markdown="1">
数值不一致：#43103（2026-05-20）让 16 个 token 以内提前发 PDL 完成信号，one-shot 读到未写完的 lamport 缓冲区出 NaN；#45448（06-18）改回，29 天，只改适配层一个参数。
版本错配：旧 FlashInfer 没有统一接口，导入探测失败，pass 只打 warning 不融合；`mnnvl` 默认后端依赖 FlashInfer 0.6.12 起的修复。
静默回退：工作区建不起来时整体停用；用 DEBUG 日志数 `Replaced 65 patterns`。TP+DP、TP+PP 下这个融合已知是坏的（#34458、#35426）。
对拍只比数值不数替换，pattern 一处没匹配上时测试照样通过。
</aside>

---

## 15 · 多硬件生态的形态与兼容

**一份契约 + 开放的登记簿 + 平台给的默认选择；attention 必须由平台提供**

![平台 × 实现：Llama 一层的四类算子在五个平台上的候选（vLLM v0.28.0）](/img/in-post/multi-hardware-ecosystems-and-compatibility-provider-matrix.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /multi-hardware-ecosystems-and-compatibility.html。
几种生态的差别在厂商覆盖到哪一层：CUDA 领域库由第三方填满；ROCm 基础库与 CUDA 一一对应，领域库层由 AITER 提供；XPU 的引擎 kernel 在外部包；TPU 连平台类都在外部包。
IR 算子与 `CustomOp` 不覆盖时走参考实现；attention 与低比特线性层不覆盖时报错（attention 没有参考实现）。
ROCm 满足条件时 `rms_norm` 默认表是 `aiter, native`，`--enforce-eager` 时是 `vllm_c, native`。
</aside>

<!-- v -->

### 新卡的工作落在插件里

| 插件里的四类 | 不该碰的 |
|---|---|
| PyTorch 设备扩展（`PrivateUse1`，最小 12 个算子） | 算子契约与参考实现、容忍度表 |
| vLLM 平台类（`PlatformEnum.OOT`） | 模型代码 |
| 算子实现与默认选择（provider、优先级、attention 后端） | 调度器与 KV cache 管理 |
| 覆盖矩阵里的缺口与回退 | 其他平台的优先级表 |

**要改模型代码才能跑，说明那个算子的选择层没有分出来**

<aside class="notes" markdown="1">
插件优先于内置平台，同时只能激活一个；`_enum` 是 `OOT`，框架判断不出是哪块卡。视图算子不能回退 CPU。
四条回退：参考实现、模拟实现、组合实现是倍数级代价（NVFP4 模拟约 8 倍）；`cpu_fallback` 是数量级（8192 token 时一次 RMSNorm 光拷贝约 17 ms、每步约 1.1 s）。
兼容成本是乘出来的：低比特 9 种格式 × 4 个平台、95 个条目、71 个类；主流水线 211 个步骤，AMD 另有 192 个，插件平台只有一个 soft fail 的步骤。
</aside>

<!-- v -->

### 软件栈七层：新卡几乎每层都要自己带

![四种硬件生态的软件栈分层与提供方](/img/in-post/multi-hardware-ecosystems-and-compatibility-stacks.svg){: style="max-height: 440px"}

**ROCm 靠 hipify 改名、HIP 冒充 CUDA；新卡只有 `PrivateUse1` 是现成的**

<aside class="notes" markdown="1">
七层：运行时与驱动、编译器、厂商基础库、PyTorch 设备层、领域库与模板、引擎专属 kernel、vLLM 平台类。
hipify 映射表（PyTorch v2.14.0）五张共 3404 条；ROCm 构建先跑 `hipify_all` 再用 HIP 编译器编同一份 `.cu`，注册在 `CUDA` 键上。
对不上的是语义：GFX9 的 wavefront 64 线程，写死 32 的 warp 规约让 RMSNorm 输出偏大约 41%；vLLM 用 `csrc/cuda_compat.h` 的 `WARP_SIZE` 处理。
</aside>

<!-- v -->

### 同一个 rms_norm，四条路径

![同一个 rms_norm 在四个平台上从 provider 到 kernel 的路径](/img/in-post/multi-hardware-ecosystems-and-compatibility-rms-paths.svg){: style="max-height: 440px"}

**CUDA 与 ROCm 同名同键同源码；XPU 同名不同包；新卡从 provider 起就是自己的**

<aside class="notes" markdown="1">
ROCm 上 `vllm_c` 先把超过 2 维或不连续的输入 reshape 成 2 维。XPU 不导入 `vllm._C`，`_C.rms_norm` 来自 `vllm_xpu_kernels._C`。
mycard：`TORCH_LIBRARY(_mycard)` 定义与 `_C.rms_norm` 同样的 schema，`TORCH_LIBRARY_IMPL(_mycard, PrivateUse1)` 挂实现；provider 函数体与 `vllm_c` 同形。
默认优先级：没有 Inductor 后端时 `mycard, native`（单次读写模型 36 B 对 4 B）；有的话开编译时 `native`（融合 7 B 对 11 B）。
有没有 Inductor 后端看三张按设备名查的表：`device_interfaces`、`device_codegens`、`device_op_overrides_dict`；一张没登记就只能 `--enforce-eager`，或由平台类的 `get_compile_backend()` 给出插件自己的编译器。
</aside>

<!-- v -->

### 验收与排查

| 症状 | 先看哪里 |
|---|---|
| 没有 `Platform plugin mycard is activated` | 探测函数的返回值和异常（被静默吞掉） |
| RMSNorm 一直走 `native` | DEBUG 日志：优先级表、`Skipping provider` |
| `Invalid attention backend for mycard` | `get_attn_backend_cls` 没覆盖 |
| 能跑但很慢 | profiler 里的 `aten::_to_cpu` |
| CI 全绿 | 树内 kernel 测试在插件平台上全部 skip |

**验收三件事：登记对、算得对、真被选中**

<aside class="notes" markdown="1">
算得对：与 `native` 比，用契约的容忍度（bf16 atol 1e-3、rtol 1.6e-2）；bf16 累加平方和的 kernel 在 hidden 4096、全 1 输入上输出 4 而不是 1，hidden 8 时发现不了。
真被选中：DEBUG 日志 `Priority for vllm.ir.rms_norm set to ['mycard', 'native']`，profiler 里是 `_mycard::rms_norm`。
`register_linear_kernel` 只认 7 种 kernel_type，FP8 分块与 WFP8A16 两张表插件登记不进去（v0.28.0）。
五条设计原则各有反例：attention 没有参考实现，启动即报错；`is_rocm()` 168 行特判对插件平台全为假；`silu` 退回 CPU，decode 每步多约 2.8 ms。
</aside>

---

## 贯穿线：同一个 RMSNorm 的十几面

| 篇 | 看到的那一面 |
|---|---|
| 01 · 02 · 03 | 四个 provider；不开编译 8 个 kernel / 36 B 对 1 个 / 4 B，开编译融合 7 B（均按主体张量单次读写） |
| 05 · 06 | 训练多返回 32 KiB `rstd`；PyTorch 舍入一次，vLLM 参考实现舍入两次 |
| 07 · 08 | TP=2：pass 启用且编译区间上界未超限，匹配点走 FlashInfer；未融合由 Inductor 生成，eager 走 vLLM |
| 10 · 13 | float16 放宽到 atol 1e-2；融合变体被 Inductor 取代但还不能删 |
| 14 · 15 | 融合 all-reduce + RMSNorm 215 天；ROCm `aiter, native`，新卡只剩 `native` |

**契约只写一份：它才能在 Inductor、FlashInfer、AITER、新卡之间换来换去而结果可比**

<aside class="notes" markdown="1">
系列总结「RMSNorm 线」。同一个 RMSNorm 在十五篇里没有换过契约，换的是实现、选择、层和版本。
线程数随 token 数在 1024、256 之间换（10）；torchtitan 换 `nn.RMSNorm` 约 1.1%（14）。
</aside>

---

## 贯穿线：锚点表的一格，每部分加一层

| 一格 | 契约 | 归属 | 换实现时什么失效 |
|---|---|---|---|
| decode 投影 | `F.linear`，62.7 FLOP/B | 厂商库 cuBLAS | 低比特选中即重排权重 |
| attention | 预分配 `output`，读分页 KV | 领域库（FA 分支） | 后端决定 KV 形状，构造时选一次 |
| KV 写入 | 原地写，-1 跳过补齐行 | 引擎专属 | 存储类型 5 → 17 种 |
| MoE | 不透明的 `moe_forward` | 框架在引擎，GEMM 在领域库 | 调优文件缺失只打警告 |
| 训练 SwiGLU | 返回新张量，存 448 MiB | 引擎专属（`fusions`） | FP8 保存带误差进梯度 |

<aside class="notes" markdown="1">
系列总结「锚点线」的八格取五格。第四部分那一列：attention 没有参考实现，插件不覆盖 `get_attn_backend_cls` 就报错；新卡上 `F.linear` 落到 `aten::addmm` 的 `PrivateUse1` 实现，没有就退 CPU；ROCm 上 MoE 由 AITER 提供。
「换实现时什么会失效」多半落在活得比进程长的东西上：编译缓存、调优文件、钉的版本、JIT 缓存。
同一格的归属会随配置换层（all-reduce + RMSNorm：TP=1 由 Inductor、eager 是 vLLM 自己的）。
</aside>

---

## 贯穿线：四个决定在四部分各走一步

| 决定 | 第三部分给的判据 | 第四部分：在生态上 |
|---|---|---|
| 拆多细 | 原语与复合算子为主，整层只在 MoE | 选择层没分出来，新卡就得改模型代码 |
| 放哪层 | 四层 + 六条判据，状态耦合优先 | 下沉三步、拿回四种程度 |
| 谁先谁后 | 选择层四条件；四种选择策略 | 默认顺序由平台对象给出 |
| 承诺到哪一级一致性 | 一致性四级；正确性 CI 签字、性能靠人 | 跨引擎各钉各的版本、各自回滚 |

<aside class="notes" markdown="1">
系列总结「判据线」。总纲说每个问题的答案都是「看情况」，这张表就是「看什么情况」：第三部分那一格可以逐条检查，第四部分那一格说明它在生态尺度上仍然成立，代价变成版本错配与按平台乘出来的测试。
</aside>

---

## 常见误区（一）

- 「算子就是 kernel」——还有契约、选择、编译器接口、测试、交付
- 「手写 kernel 总比编译器生成的快」——单次读写模型下，开编译时 11 B 对 7 B
- 「prefill 和 decode 是两套算子」——同一批 kernel，差在形状
- 「FP8 保存激活没有代价」——饱和与下溢进梯度
- 「用 Triton 写的就属于编译器层」——层由谁维护定义决定
- 「硬件亲和度高就该进厂商库」——状态耦合优先
{: .fragments}

---

## 常见误区（二）

- 「选择失败总会退到能用的实现」——CUDA 低比特表直接报错
- 「成批跑输出变了是 bug」——开了批不变仍不同才是
- 「新 GPU 没有 MoE 调优文件会报错」——只打警告，可能更慢
- 「vLLM 与 SGLang 能装进同一环境」——FlashInfer 各钉一个 `==`
- 「库里有了就算下沉了」——引擎删掉自己那份才算
- 「新卡缺算子就退 CPU」——每层都调的算子退 CPU，一步慢到秒级
{: .fragments}

---

## 各篇的一个核对点

| 篇 | 数字或线索 | 篇 | 数字或线索 |
|---|---|---|---|
| 01 | 4 个 provider | 09 | 8 个候选；1.07 → 9.4 ms |
| 02 | 单次读写：36 / 4；7 / 11 B | 10 | bf16 rtol 1.6e-2；逐位慢 2.4–2.9× |
| 03 | 4 个选择点 | 11 | 330 个 JSON、30 种 GPU |
| 04 | 62.7 vs 2294，拐点 295 | 12 | 0.6.16.post3 vs 0.6.18 |
| 05 | 672 / 448 / 224 MiB | 13 | `core` 193 条；四道检查 |
| 06 | 2493 vs 62.9 | 14 | 215 天；32 次改钉 |
| 07 | 16 / 8 / 4.5 / 2 周；178 天 | 15 | 12 个算子；CPU 回退 1.1 s / 步 |
| 08 | 6 / 8 个参数；5 → 17 种 | | |

<aside class="notes" markdown="1">
系列总结「必须脱口而出的数字」：算术强度公式与 H100 拐点 295；fused AdamW 28 B 对 foreach 80 B；2585 个 schema、209 条 `backward`、688 条求导规则；18 × 1920 次测量、61 个带 `triton_version`、9 个拼不出；8 个外部项目（5 + 3）；低比特 95 个条目。
</aside>

---

## 下一步

- **往下**：《GPU Kernel 工程》——怎样写一个快的 kernel；《PyTorch 深度实践》——schema、DispatchKey、`torch.library`
- **往旁**：《大模型推理系统揭秘》——调度、KV cache、Platform 抽象；《大规模训练工程》——并行策略与显存账
- **通信与量化**：《通信与互联》——NCCL 的算法与通道；《高效推理与压缩》——GPTQ、FP8 / FP4 的精度取舍
- **训推不一致的算法侧**：《RL 后训练基础设施》——重要性采样修正
- [《系列总结与通关自测》：RMSNorm 通关任务](/operator-engineering-series-recap-and-self-test.html#rmsnorm-capstone)

<aside class="notes" markdown="1">
本系列在地图上的位置：AI-Infra 学习地图 L4 引擎层的最后。先做[《C++ 扩展与自定义算子》中的 Python 实现](/pytorch-cpp-extension-and-custom-operators.html#五阶段一python-实现建立契约)，再用 CPU 跑 RMSNorm 通关任务。
四份验收产物：参考实现、两个 provider 与反例；热路径覆盖表与可失败的性能门禁；两个消费方共享的契约检查与支持矩阵；改默认、回滚验证和删除条件。CPU 只验机制，真实性能另在目标卡上测；生态案例以推理为主。
</aside>
