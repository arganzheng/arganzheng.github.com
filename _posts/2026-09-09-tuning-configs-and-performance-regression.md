---
layout: post
series: operator-engineering
title: "算子工程（08）：调优配置与性能回归"
subtitle: "Tuning Configs and Performance Regression: Lookup, Lifecycle, Selection Strategies and Regression Checks"
tags: [Operator, Kernel, vLLM, Triton, Performance, AI-Infra]
catalog: true
date: 2026-09-09
---

> **更新 @2027-01-02**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布），SGLang 是 v1.0.1（2026-12-22 发布），FlashInfer 是 0.7.6.post1，Megatron-LM 是 core_v0.21.0。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)讲的是换了实现之后结果还对不对。这一篇讲另一半：线上跑的是不是最快的做法，下一个版本会不会悄悄变慢。

例子是用 vLLM v0.35.0 在两块 H100 SXM 上服务 Mixtral-8x7B-Instruct，bf16 权重，[张量并行](# "tip: tensor parallelism，TP。把一层的权重按行或列切到多块卡上，每块卡算一部分，再用集合通信合并。TP=2 就是切成两份。") TP=2：

- Mixtral 每层是 [MoE](# "tip: Mixture of Experts，混合专家。一层里有多个 FFN（专家），路由器为每个 token 选其中几个来算。Mixtral-8x7B 每层 8 个专家，每个 token 选 2 个。")，用 `--moe-backend triton` 固定由 Triton kernel `fused_moe_kernel` 来算（H100 上的默认后端是 FlashInfer，为什么要固定见[第二章](#二一次-moe-调用怎样拿到分块参数)）；
- 这个 kernel 一次处理多少行、多少列，叫**分块参数**。取多大最快，和 GPU 型号、batch 大小都有关，只能在卡上试出来。

试出来的结果不写在代码里，而是存成 JSON 文件，运行时再读：

```text title="Mixtral-8x7B、TP=2、H100 SXM 上读取的调优文件（vLLM v0.35.0）"
vllm/model_executor/layers/fused_moe/configs/E=8,N=7168,device_name=NVIDIA_H100_80GB_HBM3.json
```

这个目录下有 369 个这样的文件，覆盖 34 种 GPU 型号。本文的核心问题是：

> **一个新 GPU 型号上线，MoE 层没有对应的调优文件，会发生什么、怎样发现？[^q0] 反过来，kernel 改了而调优文件没动，又会怎样？[^q1] 怎样让变慢的改动合不进来？**

## 一、总览

本文按**一份调优数据的一生**组织：第二章看运行时怎样查到它，第三章看它离线怎样生成，第四章看 kernel 演进时它怎样过期。第五章把它和另外三种选择策略放在一起比较代价，第六章讲过期和缺失靠什么发现、一次变慢怎样查到原因，第七章讲怎样把发现变成拦截：性能门禁。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：本篇主线：一份调优配置从查找、生成、过期到被发现
flowchart TB
    subgraph GL["一份调优数据的一生（第二到四章）"]
        direction TB
        C2["<b>一次 MoE 调用怎样拿到分块参数（第二章）</b><br/>• 文件名的五个字段：E、N、GPU 型号、dtype、块形状<br/>• JSON 的键是 batch 大小，按 M 取最近的键<br/>• 找不到文件时按形状规则算默认配置"]
        C3["<b>调优配置怎样生成（第三章）</b><br/>• benchmark_moe.py 对 18 个 batch 大小搜索<br/>• 每个候选用 CUDA Graph 计时，只比平均值<br/>• 为新卡补一份配置：从基线到上线六步"]
        C4["<b>调优配置的生命周期（第四章）</b><br/>• 文件里没有 kernel 的版本，加载时不比较<br/>• 旧配置决定新代码路径（swap-AB、TMA）<br/>• 9 个文件加载器永远读不到"]
        C2 -- "表从哪里来" --> C3
        C3 -- "调完之后 kernel 还在改" --> C4
    end
    subgraph GG["比较与兜底（第五到七章）"]
        direction TB
        C5["<b>四种选择策略的代价（第五章）</b><br/>• 静态优先级表、按形状的规则<br/>• 离线调优表、在线 autotune<br/>• 各自的调优数据怎样失效"]
        C6["<b>性能回归体系（第六章）</b><br/>• kernel、引擎、CI 三层基准<br/>• 比值之外要看标准误，排除噪声<br/>• 一次退化追到哪一层、哪个提交"]
        C7["<b>性能门禁（第七章）</b><br/>• 基线存在仓库里，按机型分开<br/>• 阈值由重复运行的波动定<br/>• 换基线要有人签字"]
        C5 -- "过期和缺失靠什么发现" --> C6
        C6 -- "发现之后怎样拦住" --> C7
    end
    C4 -- "别的调优数据怎样处理过期" --> C5
    classDef life fill:#fff3e0,stroke:#b45309
    classDef guard fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C4 life
    class C5,C6,C7 guard
```

**说明**：

- **一生 ① 运行时查找**：文件名怎样由权重形状和 GPU 型号拼出来，JSON 里存的是什么，找不到时用什么（[第二章](#二一次-moe-调用怎样拿到分块参数)）。
- **一生 ② 离线生成**：`benchmark_moe.py` 怎样搜索、怎样计时，一个文件要测多少次才能调出来，以及为一块新卡补一份配置的完整步骤（[第三章](#三调优配置怎样生成)）。
- **一生 ③ 跨版本过期**：调出来之后 kernel 改了三十五次，文件里没有 kernel 的版本，它为什么还在被加载（[第四章](#四调优配置的生命周期)）。
- **比较：四种选择策略的代价**：把离线调优表和静态优先级表、按形状的规则、在线 autotune 放在一起，比较各自的调优数据怎样失效（[第五章](#五四种选择策略的代价)）。
- **兜底：性能回归体系**：vLLM 仓库里 kernel、引擎、CI 三层基准，哪些能发现变慢，怎样区分退化和噪声，一次退化怎样追到具体的层和提交（[第六章](#六性能回归体系)）；
- **兜底：性能门禁**：基线存哪、阈值取多少、谁能改基线，SGLang 和 Megatron-LM 各怎样做，再写一个最小的门禁（[第七章](#七性能门禁)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一次 MoE 调用怎样拿到分块参数 | Mixtral 的权重形状<br/>文件名的五个字段<br/>JSON 的键与值，六个参数各管什么<br/>查找顺序与最近的键<br/>找不到文件时的默认配置 |
| 三 | 调优配置怎样生成 | 调优的入口：`benchmark_moe.py`<br/>搜索空间与共享内存上限<br/>一个候选组合怎样计时<br/>18 个 batch 大小的分发与落盘<br/>调一个文件的代价<br/>动手：为 H100 PCIe 补一份配置并上线 |
| 四 | 调优配置的生命周期 | 文件里没有 kernel 的版本<br/>kernel 改了三十五次，配置没动<br/>旧配置决定新代码路径：swap-AB 与 TMA<br/>加载器读不到的文件<br/>缺配置时谁会发现<br/>练习：给配置目录做一次体检 |
| 五 | 四种选择策略的代价 | 静态优先级表<br/>按形状的规则<br/>离线调优表<br/>在线 autotune<br/>代价对照<br/>一次 MoE 调用叠了几层选择 |
| 六 | 性能回归体系 | 三层基准<br/>两次结果怎样比较<br/>一次退化怎样追到具体实现<br/>仓库里还缺的检查 |
| 七 | 性能门禁 | 门禁要定的五件事<br/>SGLang：写死界限<br/>Megatron-LM：基线文件加 5%<br/>动手：一个最小的门禁<br/>接到自己的 CI |
| 八 | 本文小结 |  |
| 九 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、一次 MoE 调用怎样拿到分块参数

### 1. Mixtral 的权重形状

Mixtral-8x7B 每层 8 个专家，每个 token 由路由器选 2 个（top-2）；隐藏维度 4096，每个专家的 FFN 中间维度 14336。TP=2 时，每块卡持有每个专家中间维度的一半：

| 张量 | 一块卡上的形状 | 各维的含义 |
|---|---|---|
| `w1`（gate 与 up 两个投影拼在一起） | (8, 14336, 4096) | 专家数 E × 2N × 隐藏维度 K |
| `w2`（down 投影） | (8, 4096, 7168) | 专家数 E × 隐藏维度 K × 中间维度 N |

Table: Mixtral-8x7B 在 TP=2 时一块卡上的专家权重

N = 14336 ÷ 2 = 7168；`w1` 第二维的 14336 = 2 × 7168，是 gate、up 两个投影拼起来的结果。

两个 14336 来历不同：checkpoint 里 gate、up 各有 14336 行，TP=2 把每个投影沿中间维切成两半，一块卡上的 gate 半块和 up 半块再上下拼成一个参数 `w13_weight`，凑回 14336 行。

![Mixtral 一个专家的三个投影在 TP=2 下怎样落到两块卡上](/img/in-post/tuning-configs-and-performance-regression-weight-shard.svg)

**说明**：

- 切分和拼接在加载权重时完成：`unquantized_fused_moe_method.py` 的 `create_weights` 按 (E, 2 × 7168, 4096) 和 (E, 4096, 7168) 分配两个参数，`routed_experts.py` 的 `_load_w13` 从 checkpoint 的 gate（`w1`）、up（`w3`）各取第 `tp_rank` 段，gate 放进前 7168 行、up 放进后 7168 行，`_load_w2` 按 down 的输入维（列）取第 `tp_rank` 段；
- 下文传给 `try_get_optimal_moe_config` 的 `w1`、`w2` 就是这两个参数，上表的 `w1` 指 `w13_weight`。第一个 GEMM 乘它得到 2N = 14336 列，SiLU(gate) × up 之后剩 N = 7168 列，第二个 GEMM 乘 `w2` 回到 4096；
- 文件名里的 N 取的是 `w2.shape[2]`，即 SiLU 之后的 7168，不是 `w13_weight` 的 14336。调优脚本 `save_configs` 那里有一条注释专门提醒这一点。

一块卡上这一层专家权重有多大（bf16 每个数 2 字节）：

- `w13_weight`：8 × 14336 × 4096 × 2 B = 896 MiB；
- `w2_weight`：8 × 4096 × 7168 × 2 B = 448 MiB；
- 合计 1344 MiB，每个专家 168 MiB。

kernel 只为分到 token 的专家读权重：M = 1 时 2 个专家，读 336 MiB；M = 16 时 32 次选择落在 8 个专家上，通常 8 个都要读，1344 MiB。这时一次 MoE 调用只算十几个 token，却要从显存搬上 GiB 的权重，所以小 batch 是带宽受限的，时间花在搬权重上。

**这一层由哪个后端来算**，由一张候选表决定，取第一个支持当前部署的（[《MoE 层（下）》](/moe-layer-operators-selection-and-integration.html#三构造时怎样选出专家实现)）。它和调优文件的关系是：

- 不加参数时，Mixtral 在 H100 上用的是 FlashInfer CuTeDSL（v0.35.0 新增，[PR #66749](https://github.com/vllm-project/vllm/pull/66749)），分块由 FlashInfer 的 autotuner 在预热时当场测，根本不读调优文件；
- 加上 `--moe-backend triton`，才由 Triton 来算，读 `configs/` 下的调优文件。本文都按这种部署讲；
- 下面这些部署不加参数也走 Triton、照样读调优文件：块量化 FP8 在 Hopper 上不开专家并行时（`oracle/fp8.py`）；A100 这类更老的卡；专家层带 bias 等 FlashInfer CuTeDSL 不支持的模型。

下文把一次调用的 batch 里有多少个 token 记作 M：prefill 时是几千，decode 时是正在生成的请求数。开了 CUDA Graph 时，查表发生在捕获阶段，M 是捕获时用的 batch 大小。

### 2. 文件名的五个字段

`try_get_optimal_moe_config` 先拼文件名，再去目录里找：

```python title="vllm/model_executor/layers/fused_moe/fused_moe.py：get_config_file_name（v0.35.0）"
def get_config_file_name(
    E: int, N: int, dtype: str | None, block_shape: list[int] | None = None
) -> str:
    device_name = get_device_name_as_file_name()
    # Set device_name to H200 if a device from the H200 family is detected
    # !ref h200 +1
    if "H200" in device_name.split("_"):
        device_name = "NVIDIA_H200"
    dtype_selector = "" if not dtype else f",dtype={dtype}"
    block_shape_selector = (
        "" if not block_shape or not all(block_shape) else f",block_shape={block_shape}"
    ).replace(" ", "")
    return (
        f"E={E},N={N},device_name={device_name}"
        f"{dtype_selector}{block_shape_selector}.json"
    )
```

源码里 `return` 是一行（带 `# noqa: E501`），这里折成两段字符串拼接，含义不变。

| 字段 | 取值从哪来 | Mixtral 例子里 | 什么时候不出现 |
|---|---|---:|---|
| `E` | `w2.shape[0]`：这块卡上的专家数 | 8 | 总会出现 |
| `N` | `w2.shape[2]`：这块卡上的中间维度，已经按 TP 切过 | 7168 | 总会出现 |
| `device_name` | `get_device_name()` 的返回值，空白和 `/` 换成 `_`；名字里有一段是 `H200` 的一律记成 `NVIDIA_H200` | `NVIDIA_H100_80GB_HBM3` | 总会出现 |
| `dtype` | `_get_config_dtype_str` 按量化方式返回 `fp8_w8a8`、`fp8_w8a16`、`int8_w8a16`、`int4_w4a16`、`float32` 之一，其余情况返回空 | 不出现（bf16 返回空） | bf16 / fp16 激活加不量化的权重 |
| `block_shape` | 块量化的 `[block_n, block_k]`，去掉空格写成 `[128,128]` | 不出现 | 不是块量化 |

Table: 调优文件名的五个字段

**说明**：

- 文件名里**没有**隐藏维度 K，也没有 top-k。两个模型只要 E、N 相同，在同一种卡、同一种量化方式下就读同一个文件；
- 同一个模型换一种并行方式，文件就换了：TP=4 时 N = 3584，读 `E=8,N=3584,…`；开专家并行时 E 变成每块卡分到的专家数；
- [H200 那一行](#h200)让 H200 家族的不同型号共用一组文件，省掉一遍调优，代价是假定它们的最优分块相同；
- 目录里的 `README` 只写了前三个字段，示例还停留在「Mixtral 在 H100 上 TP=2、在 A100 上 TP=4」。

369 个文件的分布：

| 维度 | 分布 |
|---|---|
| GPU 型号 | 34 种；NVIDIA 的 265 个，AMD 的 77 个，Intel 的 27 个<br/>最多的是 `NVIDIA_H100_80GB_HBM3`（62）、`NVIDIA_H200`（55）、`NVIDIA_B200`（35）、`AMD_Instinct_MI300X`（35）、`NVIDIA_A100-SXM4-80GB`（32） |
| `dtype` 字段 | 不写 171 个<br/>`fp8_w8a8` 155 个，其中 69 个带 `block_shape=[128,128]`<br/>`int8_w8a16` 21 个，`int4_w4a16` 13 个<br/>`int8_w8a8` 5 个，`float8` 2 个，`bf16` 2 个 |
| （E, N）组合 | 105 种 |
| 只给第二个 GEMM 用的文件 | 2 个，名字以 `_down.json` 结尾，都是 H200 上的块量化 FP8（第四章第 3 节） |
| 另一个加载器的文件 | 8 个带 `backend=flydsl` 的 `int4_w4a16` 文件，由 ROCm 上 FlyDSL 写的 MoE kernel（`fused_flydsl_moe.py`）读取，值的字段是 `tile_m`、`tile_n` 等五个 |

Table: fused_moe/configs 下 369 个调优文件的分布（vLLM v0.35.0）

`dtype` 那一行最后三种（`int8_w8a8`、`float8`、`bf16`）是 `_get_config_dtype_str` 永远不会返回的字符串，第四章第 4 节讲它们的下场。

### 3. JSON 的键与值

`E=8,N=7168,device_name=NVIDIA_H100_80GB_HBM3.json` 的开头是这样的：

```json title="E=8,N=7168,device_name=NVIDIA_H100_80GB_HBM3.json（v0.35.0，节选）"
{
    "1": {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 64,
        "num_warps": 4,
        "num_stages": 4
    },
    "2": {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 32,
        "num_warps": 8,
        "num_stages": 4
    },
    ...
}
```

**键是 batch 大小 M**，这个文件有 18 个：1、2、4、8、16、24、32、48、64、96、128、256、512、1024、1536、2048、3072、4096，越往后越稀。369 个文件里有 289 个用的就是这 18 个键。

**值是一组 Triton 编译期常量**，一共六个。

#### 3.1 六个参数各管什么

先看两个概念：

- **分块（tile）**：一次矩阵乘 C = A × B，GPU 不会让一个线程算整个 C，而是把 C 切成一块块小矩形，每块交给一组线程。一块的行数、列数，以及沿求和维度每次读进来多宽，就是分块大小。分块大小不改变结果的数学含义，只改变有多少组线程、每组读多少数据、占多少片上内存；
- **编译期常量**：Triton kernel 里标了 `tl.constexpr` 的参数在编译时就定下来，编译器按它展开循环、分配寄存器和共享内存。六个参数换一组值，就是另一个编译出来的 kernel；同一组值在一个进程里只编译一次，之后从缓存里取。

`fused_moe_kernel` 怎样把活分给 GPU 的线程：

1. 一批 token 先按选中的专家排好序，每个专家的 token 数补齐到 `BLOCK_SIZE_M` 的整数倍；
2. 每个 Triton 程序块（program，一组协同工作的线程，对应 CUDA 里的一个线程块）负责一小块输出：某个专家的 `BLOCK_SIZE_M` 行 token × `BLOCK_SIZE_N` 列；
3. 沿隐藏维度，每次装入 `BLOCK_SIZE_K` 宽的一段累加。

程序块的总数由分块参数算出来：

```python title="vllm/model_executor/layers/fused_moe/fused_moe.py：invoke_fused_moe_triton_kernel 的网格（v0.35.0，节选）"
EM = sorted_token_ids.size(0)
grid = lambda META: (
    triton.cdiv(EM, META["BLOCK_SIZE_M"])
    * triton.cdiv(B.size(1), META["BLOCK_SIZE_N"]),
)
```

**说明**：

- `sorted_token_ids` 是排好序、补齐过的行号数组，由 `moe_align_block_size` 生成。它按最坏情况分配长度：`topk_ids.numel() + num_experts × (BLOCK_SIZE_M − 1)`，即每个专家最多补 `BLOCK_SIZE_M − 1` 个空行；补齐后真正用到的行数存在 `num_tokens_post_padded` 里，kernel 里 `pid_m × BLOCK_SIZE_M` 超过它的程序块一进来就返回；
- `B.size(1)` 是权重的输出维：第一个 GEMM 乘 `w1`，是 2N = 14336；
- 节选省略了小 batch 的一个分支：token 数小于 `BLOCK_SIZE_M` 时，`EM` 再和 `M × top_k × BLOCK_SIZE_M` 取小。

| 参数 | 含义 | 取大了付出什么 |
|---|---|---|
| `BLOCK_SIZE_M` | 一个程序块处理的 token 行数；每个专家的 token 数补齐到它的整数倍 | 每个专家分到的 token 少时，补齐出来的空行多，白算 |
| `BLOCK_SIZE_N` | 一个程序块算的输出列数 | 程序块总数变少，小 batch 时填不满全部 [SM](# "tip: Streaming Multiprocessor，GPU 上执行线程块的计算单元。H100 SXM 有 132 个。") |
| `BLOCK_SIZE_K` | 沿归约维一次装入共享内存的宽度 | 每一级流水线占的共享内存多 |
| `GROUP_SIZE_M` | M 方向相邻的几个程序块排在一起发射，让它们读同一块权重时命中 L2 缓存 | 每个专家的 token 少、M 方向只有一两个块时没有东西可分组 |
| `num_warps` | 一个程序块用几个 [warp](# "tip: GPU 上一起执行同一条指令的 32 个线程。") | 每个 warp 分到的工作少，寄存器和调度开销摊不开 |
| `num_stages` | 软件流水线的级数：同时在途的 K 段数 | 共享内存占用随级数线性增长，超过上限就编译失败 |

Table: fused MoE 调优配置里六个参数的含义

#### 3.2 例子：M = 16 时切成多少个程序块

M = 16 的 decode 步，16 个 token 各选 2 个专家，共 32 行分到 8 个专家上，平均每个专家 4 行。查到键 16 的配置：`BLOCK_SIZE_M` = 16，`BLOCK_SIZE_N` = 128。代进网格公式：`sorted_token_ids` 长 32 + 8 × 15 = 152，网格是 cdiv(152, 16) × cdiv(14336, 128) = 10 × 112 = 1120 个程序块。

![Mixtral 在 M = 16 时 fused_moe_kernel 的程序块网格（第一个 GEMM）](/img/in-post/tuning-configs-and-performance-regression-moe-grid.svg)

**说明**：

- 每个专家的那一块里只有 4 行是真 token，其余 12 行是补齐的，读到填充值（等于 `topk_ids.numel()` = 32，一个不存在的行号）就不读不写，但这一块的矩阵乘照样按 16 行做；
- 如果在 M = 16 时用了键 256 的配置（`BLOCK_SIZE_M` = 64），每个专家补到 64 行，有效行只剩 4 / 64 ≈ 6%。所以这个文件里 M ≤ 32 的键都选 16，48 到 96 选 32，128 到 512 选 64，1024 起才用 128；
- 路由不均时（某个专家分到 20 行），那个专家要两块：20 行补到 32。网格的上界已经为这种情况留了位置，多出来的块按 `num_tokens_post_padded` 返回；
- 有活的 896 个程序块分给 H100 SXM 的 132 个 SM，按每个 SM 一次一个算，要排 896 ÷ 132 ≈ 6.8 轮：前 6 轮用掉 792 个，第 7 轮只剩 104 个，28 个 SM 空着。这种「块数除不尽 SM 数」的尾巴叫 wave quantization，也是分块参数影响速度的原因之一。

#### 3.3 `GROUP_SIZE_M` 改变发射的先后

程序块按编号 `pid` 依次发射。kernel 开头把 `pid` 换算成「第几个 token 块、第几个权重块」，`GROUP_SIZE_M` 决定先走哪个方向：

![GROUP_SIZE_M 等于 1 和 4 时 12 个程序块的发射顺序，以及每个程序块读哪一块权重](/img/in-post/tuning-configs-and-performance-regression-group-order.svg)

**说明**：

- 换算只有三步：`group_id = pid // (GROUP_SIZE_M × 列块数)`，组内 `pid_m` 先走，`pid_n = 组内编号 // GROUP_SIZE_M`；
- 它不改变算什么，只改变先后，好处全来自 L2 命中。前提是同一个专家有好几个 token 块：M = 16 时每个专家通常只有一块，所以键 16 取 1；键 256 取 64。

> [!NOTE] 别的平台多出来的字段
>
> ROCm 上的文件还有 `waves_per_eu`、`matrix_instr_nonkdim`、`kpack` 这几个 AMD GPU 特有的编译参数；少数文件有 `SPLIT_K`、`num_ctas`。

### 4. 查找顺序与最近的键

文件名拼好之后，按固定顺序找：

```python title="vllm/model_executor/layers/fused_moe/fused_moe.py：get_moe_configs（v0.35.0，节选）"
@functools.lru_cache
def get_moe_configs(E, N, dtype, block_n=None, block_k=None, down_moe=False):
    # Avoid optimizing for the batch invariant case. Use default config
    # !ref bi +1
    if envs.VLLM_BATCH_INVARIANT:
        return None

    block_shape = [block_n, block_k] if block_n and block_k else None
    json_file_name = get_config_file_name(E, N, dtype, block_shape)
    # !ref down +1
    if down_moe:
        json_file_name = json_file_name.removesuffix(".json") + "_down.json"

    config_file_paths = []
    # !ref user +6
    user_defined_config_folder = envs.VLLM_TUNED_CONFIG_FOLDER
    if user_defined_config_folder is not None:
        user_defined_config_file_path = os.path.join(
            user_defined_config_folder, json_file_name
        )
        config_file_paths.append(user_defined_config_file_path)
    default_config_file_path = os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "configs", json_file_name
    )
    config_file_paths.append(default_config_file_path)

    for config_file_path in config_file_paths:
        if os.path.exists(config_file_path):
            with open(config_file_path) as f:
                logger.info_once(
                    "Using configuration from %s for MoE layer.",
                    config_file_path,
                    scope="global",
                )
                tuned_config = json.load(f)
                # !ref pop +1
                tuned_config.pop("triton_version", None)
                return {int(key): val for key, val in tuned_config.items()}

    # !ref warn +6
    if not down_moe:
        logger.warning_once(
            "Using default MoE config. Performance might be sub-optimal! "
            "Config file not found at %s",
            ", ".join(config_file_paths),
        )
    return None
```

节选去掉了类型注解和文档字符串。[`down_moe`](#down) 只在给第二个 GEMM 单独找文件时为真，第四章第 3 节讲。

拿到文件之后取离 M 最近的键；拿不到时用默认配置。这一步的源码和流程图见[《MoE 层（下）》「每步怎样查表」](/moe-layer-operators-selection-and-integration.html#3-每步怎样查表)，这里只看和调优文件有关的几点。

**说明**：

- [批不变模式](#bi)打开时不读这些文件，`get_default_config` 在这个模式下也不看 M：`get_batch_invariant_moe_config` 按架构、量化方式和专家形状查一张写在代码里的小表，表里没有就用 `BLOCK_SIZE_M` = `BLOCK_SIZE_N` = 64、`BLOCK_SIZE_K` = 32、`GROUP_SIZE_M` = 8。原因是调优配置按 M 变化，同一个请求在不同大小的 batch 里会用不同的分块，规约顺序跟着变，这正是批不变模式要消除的（[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)讲这个模式）；
- [部署者的目录优先](#user)：`VLLM_TUNED_CONFIG_FOLDER` 下有同名文件就用它，不用重新打包 vLLM 就能换掉一个配置；
- `get_moe_configs` 带 `lru_cache`，同一组（E, N, dtype, 块形状）在一个进程里只读一次文件，日志也只打一次；
- 取最近的键用的是 `min`：距离相同时取先遇到的那个，也就是较小的键；M 超过 4096 时一律取 4096 那一组。

![调优文件名的字段、JSON 的键与按 M 取最近键的过程](/img/in-post/tuning-configs-and-performance-regression-config-lookup.svg)

**说明**：

- 上半部分是文件名：五个字段各自从哪里来，Mixtral 例子里不出现的 `dtype`、`block_shape` 画成虚框；
- 中间一行是这个文件的 18 个键。M = 20 离 16 和 24 一样近，取先出现的 16；M = 300 离 256 最近；M = 5000 超出了表的范围，取最大的 4096；
- 下面是两个键的值。键 16 管 M 从 13 到 20（M = 12 离 8 和 16 一样近，归 8），键 256 管 M 从 193 到 384。从 16 到 256，`BLOCK_SIZE_M` 从 16 变成 64，`GROUP_SIZE_M` 从 1 变成 64：每个专家分到的 token 多了，块可以更大，也有了可以分组复用 L2 的相邻块。

一次真实的推理会碰到好几个键。以第六章要用的 `latency_mixtral8x7B_tp2` 基准为例（加上 `--moe-backend triton`），它调 `vllm bench latency` 的默认值：8 个请求，每个输入 32 个 token、输出 128 个 token。

| 阶段 | 这一步的 M | 取到的键 | 这一步用的六个参数 |
|---|---:|---:|---|
| prefill：8 个请求的输入一起算 | 8 × 32 = 256 | 256 | 64、128、128、64、4、4 |
| decode：8 个请求各生成 1 个 token | 8 | 8 | 16、128、128、32、8、4 |

Table: latency_mixtral8x7B_tp2 一次运行里 MoE 层取到的键

decode 要走 127 步，prefill 只有 1 步，所以**这个基准的耗时主要由键 8 那一组参数决定**。键 8 的参数如果过期或者被换掉，这个基准最先反映出来。

在目标机器上可以直接确认某个 M 会取到哪组参数，不用启动整个引擎：

```python title="查 Mixtral（E=8，N=7168，bf16）在本机 GPU 上 M = 300 时用的配置"
from vllm.model_executor.layers.fused_moe.fused_moe import get_moe_configs

configs = get_moe_configs(8, 7168, None)  # None：bf16 不写 dtype
M = 300
key = min(configs.keys(), key=lambda x: abs(x - M))
print(key, configs[key])
```

**说明**：

- `get_moe_configs` 返回 `None` 表示这台机器上找不到文件，运行时会走第 5 节的默认配置；同时日志里有那条「Using default MoE config」的警告；
- 找到时日志里是一条 info：「Using configuration from <路径> for MoE layer.」，路径说明读的是 `VLLM_TUNED_CONFIG_FOLDER` 还是包内的文件。

### 5. 找不到文件时的默认配置

找不到文件时，`get_default_config` 按 M 和 E 用一组阈值算出分块参数：小 batch 受访存限制，取长 K、小块；大 batch 受算力限制，取大块和更多 warp。各量化格式的阈值表见[《MoE 层（下）》附录「默认的分块参数」](/moe-layer-operators-selection-and-integration.html#10-默认的分块参数)。

假设把 Mixtral 换到一块 H100 PCIe 上，同样固定用 Triton。`get_device_name()` 返回 `NVIDIA H100 PCIe`，文件名是 `E=8,N=7168,device_name=NVIDIA_H100_PCIe.json`；目录里 `NVIDIA_H100_PCIe` 只有一个文件（`E=64,N=768` 的块量化 FP8），于是走默认配置。把 H100 SXM 那个文件的 18 个键逐个代进 `get_default_config`，两者并排：

![Mixtral 在 18 个键上调优文件与默认配置的分块参数对比](/img/in-post/tuning-configs-and-performance-regression-default-vs-tuned.svg)

**说明**：

- 下行（默认）是一组阶梯：值相同的相邻键合成一格，格线就是 `get_default_config` 的阈值。`BLOCK_SIZE_M` 在 32 / 96 / 512 换档，`BLOCK_SIZE_N`、`BLOCK_SIZE_K` 在 64 换档，`num_warps` 在 128、`num_stages` 在 32 换档；`GROUP_SIZE_M` 看的是每个专家分到的 token 数 M // 8 > 128，即 M ≥ 1032，所以在 1024 和 1536 之间换档；
- 上行（调优）没有这种规律：`GROUP_SIZE_M` 在 1、16、32、64 之间来回跳，M = 4 时 `BLOCK_SIZE_N` 取 32、`BLOCK_SIZE_K` 取 256，都是搜索测出来的局部最优；
- 18 个键里每个键都至少有一项不同，共 44 处。差得最多的是 M = 256 和 512，各 4 项；M = 1、16、24、32 只差 1 项。

参数不同不等于耗时不同。哪一组更快、快多少，要在卡上用第三章的 `benchmark_moe.py` 测；vLLM 自带的 `benchmarks/kernels/benchmark_moe_defaults.py` 就是为这件事写的：对同一组形状分别跑调优配置、旧默认值和新默认值，列出 kernel 耗时。本文不给数字。

**默认配置一定能跑、结果一定对，只是不一定快**。启动日志里只多[一行](#warn)：

```text title="找不到调优文件时的警告（由 get_moe_configs 的格式串拼出）"
Using default MoE config. Performance might be sub-optimal!
Config file not found at <site-packages>/vllm/model_executor/
layers/fused_moe/configs/E=8,N=7168,device_name=NVIDIA_H100_PCIe.json
```

原文是一行，这里折成三行；`<site-packages>` 代表 vLLM 的安装目录。这条警告是 `warning_once`，作用范围默认是 `local`：每台机器上本地编号为 0 的进程打一次，同样的路径不再重复。在这块卡上补一份文件的完整步骤见第三章第 6 节。

## 三、调优配置怎样生成

> **离线调一个配置文件要付出什么？[^q2]**

### 1. 调优的入口：`benchmark_moe.py`

「调优」（autotune）的做法很直接：列出一批候选分块参数，每个都编译、在真卡上跑、计时，留下最快的那个。在部署机器上第一次遇到某个形状时当场做，叫在线 autotune（第五章第 4 节）；提前在一块同型号的卡上把常见形状都做完、存成文件，叫离线调优。vLLM 的 MoE 配置文件是后一种，由 `benchmarks/kernels/benchmark_moe.py` 生成。它的默认参数正好是本文的例子：

```bash title="为 Mixtral-8x7B、TP=2 调一个配置文件"
python benchmarks/kernels/benchmark_moe.py \
    --model mistralai/Mixtral-8x7B-Instruct-v0.1 \
    --tp-size 2 \
    --tune \
    --save-dir ./tuned_configs
```

`--model` 和 `--tp-size` 的默认值就是这两个，写出来是为了看清楚。不加 `--tune` 时，脚本不搜索，而是用当前能查到的配置（或默认配置）把每个 batch 大小跑一遍，打印 kernel 耗时。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：benchmark_moe.py --tune 从模型名到一个 JSON 文件
flowchart TB
    A["<b>读模型配置</b><br/>• E = 8，top-k = 2<br/>• 中间维度 14336，隐藏维度 4096"] --> B["<b>按并行方式切分</b><br/>• shard_intermediate_size = 2 × 14336 ÷ 2 = 14336<br/>• 文件名里的 N = 14336 ÷ 2 = 7168"]
    B --> C["<b>生成搜索空间</b><br/>• CUDA 上 1920 个组合<br/>• 块量化时去掉对不齐的"]
    C --> R["<b>Ray 分发</b><br/>• 每块 GPU 一个 BenchmarkWorker<br/>• 18 个 batch 大小轮流分给各 worker"]
    R --> T["<b>BenchmarkWorker.tune</b><br/>• 对一个 batch 大小逐个测 1920 个组合，没编译过的先编译<br/>• 超出硬件资源（OutOfResources）的跳过，留下最快的"]
    T --> S["<b>save_configs</b><br/>• 用 get_config_file_name 拼文件名<br/>• 写入 triton_version 和 18 组参数"]
```

**说明**：

- 文件名用的是运行时同一个 `get_config_file_name`，所以**在哪种卡上调，文件名里就是哪种卡**：想为 H100 PCIe 调，就得在 H100 PCIe 上跑；
- `shard_intermediate_size` 是 `w1` 第二维（gate 与 up 拼在一起），文件名里的 N 是它的一半，和运行时取 `w2.shape[2]` 一致。源码里有一条注释专门提醒这一点；
- `--tp-size 2` 只用来算一块卡上的权重形状，不要求有两块卡：脚本按本机可见的 GPU 数起 worker，每个 worker 在一块卡上单独测这块卡那一份形状。一块卡也能调出 TP=2 的文件，只是 18 个 batch 大小要排队测完。

### 2. 搜索空间与共享内存上限

```python title="benchmarks/kernels/benchmark_moe.py：get_configs_compute_bound 在 CUDA 上的搜索空间（v0.35.0，节选）"
# Reduced search space for faster tuning.
# TODO(woosuk): Increase the search space and use a performance model to
# prune the search space.
block_m_range = [16, 32, 64, 128, 256]
block_n_range = [32, 64, 128, 256]
block_k_range = [64, 128, 256]
num_warps_range = [4, 8]
group_m_range = [1, 16, 32, 64]
num_stage_range = [2, 3, 4, 5]
```

**说明**：

- 六个参数取笛卡尔积：5 × 4 × 3 × 2 × 4 × 4 = 1920 个组合，每个 batch 大小都要测完这 1920 个；
- 注释写明这是「为了调得快而缩小的空间」，作者想以后扩大它，再用性能模型剪枝；
- 块量化 FP8 时，再去掉和量化块对不齐的组合：分块和量化块必须有一个整除另一个；
- ROCm 上的空间大得多：fp16 时 `BLOCK_SIZE_M`、`BLOCK_SIZE_N`、`BLOCK_SIZE_K` 各 5 种，再乘上 `num_warps`、`GROUP_SIZE_M`、`waves_per_eu`、`matrix_instr_nonkdim`、`kpack`，共 40000 个组合；`tune` 开始前先按这个 batch 大小的矩阵形状剪枝。

**不少组合注定跑不起来**。分块参数决定一个程序块占多少**共享内存**（shared memory，SM 上由同一个程序块的线程共享的片上内存，读写比显存快得多，但每个 SM 只有几百 KiB）：

- 每一级流水线要放一块 A（`BLOCK_SIZE_M × BLOCK_SIZE_K`）和一块 B（`BLOCK_SIZE_K × BLOCK_SIZE_N`），bf16 每个数 2 字节，`num_stages` 级同时在途；
- 一个 SM 上能同时驻留几个程序块，叫作**占用率**（occupancy）。驻留的越多，一个程序块等显存数据时，SM 越能切去算另一个。块开得太大，占用率就降下来。

![fused MoE 配置的共享内存估算与 H100 的上限](/img/in-post/tuning-configs-and-performance-regression-smem.svg)

**说明**：

- 这是按公式的估算，Triton 实际分配的量还和它怎样排布流水线有关，以编译结果为准；
- 键 16 的配置估算 144 KiB，一个 SM 只能驻留一个程序块；键 1 的配置把 `BLOCK_SIZE_N` 减到 64，降到 80 KiB，能驻留两个。M = 1 时只有两行真 token，程序块大都在等权重从显存读进来，多驻留一个就能多藏一份等待；
- 1920 个组合里有 672 个超过 227 KiB，例如 `BLOCK_SIZE_M` = `BLOCK_SIZE_N` = `BLOCK_SIZE_K` = 256、5 级流水线要 1280 KiB。它们大都会报 `OutOfResources`，被脚本跳过，但编译的时间已经花掉了。

### 3. 一个候选组合怎样计时

在 GPU 上计时，有三件事和 CPU 上不同：

1. **kernel 启动是异步的**：Python 调一次 kernel，只是把它放进 GPU 的执行队列就返回了。用 `time.perf_counter()` 量 Python 那一行，量到的是「放进队列」的时间，不是执行时间；
2. **要在 GPU 上打时间戳**：CUDA event 是插进队列里的一个标记，GPU 执行到它时记下时间。两个 event 之间的 `elapsed_time` 才是这段队列在 GPU 上的执行时间；
3. **前几次不算**：第一次调用要 JIT 编译，之后几次还在填缓存、GPU 时钟也可能还没升上去，所以先热身，再计时。

每个组合由 `benchmark_config` 按这个办法测一次：

```python title="benchmarks/kernels/benchmark_moe.py：benchmark_config 的计时部分（v0.35.0，节选）"
# JIT compilation & warmup
run()
torch.accelerator.synchronize()

# Capture 10 invocations via graph(); CUDA needs a side stream
graph = (
    torch.cuda.CUDAGraph()
    if current_platform.is_cuda_alike()
    else torch.xpu.XPUGraph()
)
with current_platform.graph(graph):
    for _ in range(10):
        run()
torch.accelerator.synchronize()

# Warmup
for _ in range(5):
    graph.replay()
torch.accelerator.synchronize()

latencies: list[float] = []
for i in range(num_iters):
    prepare(i)
    torch.accelerator.synchronize()
    start_event.record()
    graph.replay()
    end_event.record()
    end_event.synchronize()
    latencies.append(start_event.elapsed_time(end_event))
avg = sum(latencies) / (num_iters * 10) * 1000  # us
```

节选省略了 `start_event` / `end_event` 的创建和最后的 `graph.reset()`。`run()` 是一次完整的 MoE 前向：`fused_topk` 按门控输出选专家，再调 `fused_experts` 做两次 GEMM，都在 `override_config(config)` 里，所以两次 GEMM 用的是同一组候选参数；`prepare(i)` 把第 i 组门控输出拷进输入缓冲区，每次计时的路由都不同。

```mermaid
%% 图：benchmark_config 测一个候选组合（调优时 num_iters = 20）
sequenceDiagram
    participant P as Python（benchmark_config）
    participant G as GPU 队列
    P->>G: run()：第一次调用，这组参数没编译过就先 JIT 编译
    P->>G: current_platform.graph 捕获 10 次 run()，录成一张 CUDA Graph
    P->>G: graph.replay() × 5：热身，不计时
    loop i = 0 … 19
        P->>G: prepare(i)：拷入第 i 组门控输出，synchronize
        P->>G: start_event.record()
        P->>G: graph.replay()：10 次 MoE 前向
        P->>G: end_event.record()，等它执行完
        G-->>P: elapsed_time：这 10 次前向的毫秒数
    end
    Note over P: 平均 = 20 个毫秒数之和 ÷ (20 × 10) × 1000，单位微秒
```

**说明**：

- 第一次 `run()` 触发 Triton 的 JIT 编译：六个参数都是编译期常量，换一组就是另一个 kernel；
- 把 10 次调用录进一个 [CUDA Graph](# "tip: CUDA 的一种执行方式：把一串 kernel 启动录下来，之后一次提交整串重放，省掉每次启动的 CPU 开销。") 再重放，测的是 GPU 上的执行时间，不含 Python 和启动开销；
- 调优时 `num_iters` 是 20，最后取平均，单位是微秒；
- 输入全是随机数：激活和权重取正态分布，门控输出也取正态分布，再由 top-k 选专家，所以 8 个专家分到的 token 数接近均匀。真实负载里专家冷热不均，测出来的最优值是在均匀路由下的；
- 报 `OutOfResources`（共享内存等硬件资源不够）的组合直接跳过；其他 `RuntimeError` 也跳过，但会打一条警告。

**测量有噪声，调优只比平均值**。同一个 kernel 连测两次，耗时也会差一点：GPU 时钟随温度和功耗浮动、显存和 L2 里残留的数据不同、每次的路由不同。`tune` 对每个组合只测一轮（20 次重放的平均），然后严格取最小的那个：

```python title="benchmarks/kernels/benchmark_moe.py：BenchmarkWorker.tune 选最优（v0.35.0，节选）"
if kernel_time < best_time:
    best_time = kernel_time
    best_config = config
```

**例子**（示意数字）：组合 X 和组合 Y 真实耗时都是 100 µs，每次测量有 ±1 µs 的抖动。这一轮 X 测出 99.6、Y 测出 100.3，选中 X；换一天重调，可能 Y 测出 99.8、X 测出 100.1，选中 Y。两份 JSON 不同，性能其实一样。1920 个组合里，离最优只差噪声那么一点的往往不止一个，所以：

- 同一块卡、同一个 kernel 重调两次，JSON 有几个键变了很正常，**不能拿「配置变了」当作「性能变了」的证据**；
- 反过来，评审一份新配置时要看的是不加 `--tune` 的对比（第 6 节）：新旧配置各跑 100 次图重放；差距明显大于测量波动时，再独立复测确认。

### 4. 18 个 batch 大小的分发与落盘

脚本用 [Ray](# "tip: 一个 Python 的分布式执行框架：把函数或类实例放到集群里的进程上跑，返回 future。") 在每块 GPU 上起一个 `BenchmarkWorker`（`@ray.remote(num_gpus=1)` 的 actor，一个 actor 独占一块卡），`main` 里的 `_distribute` 按下标轮流把 18 个 batch 大小派给它们，每个任务在一块卡上测完 1920 个组合。以第 6 节两块 H100 PCIe 的场景为例：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：两块卡上 benchmark_moe.py --tune 怎样分发 18 个 batch 大小、怎样拼回一个文件
flowchart TB
    BS["<b>batch_sizes：18 个，按顺序</b><br/>• 1、2、4、8、16、24、32、48、64<br/>• 96、128、256、512、1024、1536、2048、3072、4096"]
    BS -- "下标 0、2、4…" --> W0["<b>workers#91;0#93;：GPU 0</b><br/>• 1、4、16、32、64、128、512、1536、3072<br/>• 9 个任务排队，一个接一个测"]
    BS -- "下标 1、3、5…" --> W1["<b>workers#91;1#93;：GPU 1</b><br/>• 2、8、24、48、96、256、1024、2048、4096<br/>• 9 个任务排队，一个接一个测"]
    W0 --> G["<b>ray.get(outputs)</b><br/>• 18 个任务全部完成才返回<br/>• 结果按派发顺序排，与谁先测完无关"]
    W1 --> G
    G --> Z["<b>zip(batch_sizes, configs)</b><br/>• sort_config 统一六个参数的顺序<br/>• 得到 #123;1: …, 2: …, …, 4096: …#125;"]
    Z --> SV["<b>save_configs</b><br/>• 文件名：get_config_file_name(8, 14336 // 2, …)<br/>• 内容：triton_version 加 18 组参数"]
```

**说明**：

- 一个 actor 上的方法调用按到达顺序逐个执行，所以每块卡上的 9 个 batch 大小是串行测的，总耗时由较慢的那块卡决定。卡多于 18 块时，多出来的卡分不到任务，这就是第 5 节「并行度上限 18 块 GPU」的来历；
- 结果对回 batch 大小靠的是派发顺序：`outputs` 里第 i 个 future 对应 `batch_sizes[i]`，`zip` 之后字典的键就是 M；
- 任何一个任务失败（例如某个 batch 大小的 1920 个组合全部编译失败，`tune` 末尾的 `assert best_config is not None` 不成立），`ray.get` 就抛出异常，`save_configs` 不会执行，**一个文件也不写**：已经测完的 17 个结果也随之丢掉。

全部回来以后，`save_configs` 写文件：

```python title="benchmarks/kernels/benchmark_moe.py：save_configs 写文件（v0.35.0，节选）"
filename = get_config_file_name(
    num_experts, shard_intermediate_size // 2, dtype_str, block_quant_shape
)
os.makedirs(save_dir, exist_ok=True)
filename = os.path.join(save_dir, filename)
print(f"Writing best config to {filename}...")
with open(filename, "w") as f:
    # !ref tv
    json.dump({"triton_version": triton.__version__, **configs}, f, indent=4)
    f.write("\n")
```

**说明**：

- [写进文件的](#tv)除了 18 组参数，只有一个 `triton_version`：当时装的 Triton 版本号；
- 调出来的文件落在 `--save-dir`，要么提交进 vLLM 仓库的 `configs/`，要么放进部署机器上 `VLLM_TUNED_CONFIG_FOLDER` 指向的目录。

### 5. 调一个文件的代价

| 项目 | 数量 | 从哪来 |
|---|---|---|
| 测量次数 | 18 × 1920 = 34560 次 `benchmark_config` | 18 个 batch 大小乘 CUDA 上的搜索空间 |
| 每次测量 | 1 次热身调用（没编译过就先编译）+ 1 次图捕获（10 次调用）+ 5 次热身重放 + 20 次计时重放 | `benchmark_config`，调优时 `num_iters=20` |
| 并行度上限 | 18 块 GPU | 一个 batch 大小是一个任务，不再拆分 |
| 一个文件覆盖 | 一组（E, N, GPU 型号, 量化方式, 块形状） | 文件名的五个字段 |
| 额外的维护 | 每 50 个组合清一次 Triton 的进程内 JIT 缓存，防止显存与内存耗尽 | `VLLM_MOE_TUNE_CACHE_CLEAR_INTERVAL`，默认 50 |

Table: 用 benchmark_moe.py 调一个配置文件的代价

**说明**：

- 测 34560 次，不等于编译 34560 次。18 个 batch 大小共用同一批 1920 组常量，Triton 又把编译结果存在磁盘上，换一个 batch 大小再遇到同一组常量时大多能直接读到（推断：依据是磁盘缓存键里没有 batch 大小，没有实测命中率）；
- 每 50 个组合清掉的是进程内的缓存（`clear_triton_cache`），不是磁盘上的。

**代价按乘法增长**：一个新 GPU 型号要为每个 MoE 模型、每种 TP / EP 切法、每种量化方式各调一个文件。H100 SXM 一个型号就积累了 62 个文件。脚本也只调 Triton 这一种 kernel，加 `--use-deep-gemm` 调优时直接报错。

### 6. 动手：为 H100 PCIe 补一份配置并上线

第二章第 5 节的场景：两块 H100 PCIe 上用 `--moe-backend triton` 跑 Mixtral-8x7B、TP=2，包内没有 `E=8,N=7168,device_name=NVIDIA_H100_PCIe.json`，MoE 层用默认配置。从发现到上线，每一步都只用 v0.35.0 仓库里已有的脚本和开关：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：为 H100 PCIe 上的 Mixtral 补一份 MoE 调优配置：从发现到上线
flowchart TB
    A["<b>① 确认缺文件</b><br/>• 启动日志里有 Using default MoE config<br/>• 记下警告里的文件名"] --> B["<b>② 测基线</b><br/>• benchmark_moe.py 不加 --tune<br/>• 18 个 batch 大小，默认配置的耗时"]
    B --> C["<b>③ 调优</b><br/>• 同一条命令加 --tune --save-dir<br/>• 2 块卡各一个 worker，每块测 9 个 batch 大小"]
    C --> D["<b>④ kernel 层验证</b><br/>• VLLM_TUNED_CONFIG_FOLDER 指向新目录<br/>• 再跑一遍不加 --tune，逐个 batch 大小比"]
    D --> E{"不慢于基线吗"}
    E -- "有 batch 大小更慢" --> C2["<b>查原因</b><br/>• 重跑那几个 batch 大小，看是不是噪声<br/>• 必要时用 --batch-size 只重调那几个"]
    C2 --> D
    E -- "每个都不慢" --> F["<b>⑤ 引擎层验证</b><br/>• vllm bench latency，换不换目录各跑一次<br/>• 日志确认 Using configuration from 新目录"]
    F --> G["<b>⑥ 上线</b><br/>• 部署机器设 VLLM_TUNED_CONFIG_FOLDER<br/>• 同时把文件提 PR 进 configs/"]
```

① 确认缺文件。启动服务后查日志：

```bash title="从启动日志里找缺配置的警告"
grep "Using default MoE config" vllm-serve.log
```

警告里「Config file not found at」后面就是加载器在找的完整路径，文件名部分就是要生成的那个。没有这条警告、有「Using configuration from」的，说明已经有文件。两条都没有，说明 MoE 层没走 Triton（例如忘了加 `--moe-backend triton`，默认用了 FlashInfer），补调优文件不会有任何效果。

② 测基线：不加 `--tune`，脚本对每个 batch 大小用当前查得到的配置（这里是默认配置）跑一遍，每个计时窗口重放 CUDA Graph 100 次，每次重放执行 10 次算子；脚本用总耗时除以 100 × 10，得到每次算子调用的平均耗时：

```bash title="基线：默认配置在 18 个 batch 大小上的 kernel 耗时"
python benchmarks/kernels/benchmark_moe.py \
    --model mistralai/Mixtral-8x7B-Instruct-v0.1 --tp-size 2 \
    | tee baseline.txt
```

每个 batch 大小打印两行，格式来自 `main` 末尾的两个 `print`：`Batch size: <M>, config: {…六个参数…}` 和 `Kernel time: <微秒> us`。把这一步跑两遍，两遍之间的差就是这块卡上的测量波动，后面判断「快了多少」以它为尺子。

③ 调优：第 1 节那条命令，在这两块 H100 PCIe 上跑。Ray 起 2 个 worker，18 个 batch 大小轮流分，每块卡测 9 个 × 1920 个组合。结束时打印 `Writing best config to ./tuned_configs/E=8,N=7168,device_name=NVIDIA_H100_PCIe.json...`。

④ kernel 层验证：让加载器先读新目录，再跑一遍不加 `--tune` 的命令。

```bash title="用新配置重测，和基线逐行比"
VLLM_TUNED_CONFIG_FOLDER=./tuned_configs \
python benchmarks/kernels/benchmark_moe.py \
    --model mistralai/Mixtral-8x7B-Instruct-v0.1 --tp-size 2 \
    | tee tuned.txt
diff <(grep "Kernel time" baseline.txt) <(grep "Kernel time" tuned.txt)
```

**说明**：

- 这一步能成立，是因为不加 `--tune` 时，`BenchmarkWorker.benchmark` 调的是运行时同一个 `get_moe_configs`，先找 `VLLM_TUNED_CONFIG_FOLDER`；`config:` 那一行应该从默认值变成新文件里的值，没变就是目录或文件名不对；
- 调优时每个组合只测 20 次，这里测 100 次。某个 batch 大小新配置反而更慢，先重跑一次看是不是噪声；确实更慢，用 `--tune --batch-size <M> --save-dir ./retune` 只重调那一个，再把那个键手工换进原文件。`--batch-size` 给了几个，写出的文件就只有几个键，所以要换一个 `--save-dir`，别覆盖已有的 18 个键。

⑤ 引擎层验证：kernel 快了不等于端到端快了（MoE 只是每层的一部分）。用第六章的 latency 用例的参数，换不换目录各跑一次：

```bash title="端到端：同一个延迟用例，默认配置与新配置各跑一次"
vllm bench latency --model mistralai/Mixtral-8x7B-Instruct-v0.1 \
    --tensor-parallel-size 2 --moe-backend triton --load-format dummy \
    --num-iters-warmup 5 --num-iters 15 --output-json default.json
VLLM_TUNED_CONFIG_FOLDER=./tuned_configs \
vllm bench latency --model mistralai/Mixtral-8x7B-Instruct-v0.1 \
    --tensor-parallel-size 2 --moe-backend triton --load-format dummy \
    --num-iters-warmup 5 --num-iters 15 --output-json tuned.json
```

两个 JSON 里各有 `avg_latency`、15 次的 `latencies` 和 10 / 25 / 50 / 75 / 90 / 99 分位。第二次运行的启动日志里应该有「Using configuration from ./tuned_configs/E=8,N=7168,device_name=NVIDIA_H100_PCIe.json」。两次的差距怎样判断是不是噪声，见第六章第 2 节。

⑥ 上线，两条路并行：

1. **自己的集群马上用**：把 `tuned_configs/` 随部署分发，服务进程设 `VLLM_TUNED_CONFIG_FOLDER` 指向它。不用重新打包 vLLM；这个环境变量也不在 vLLM 编译缓存的哈希里（`envs.compile_factors` 把它列在 `ignored_factors`），换目录不会让 `torch.compile` 的缓存失效；
2. **提交上游**：把 JSON 放进 `vllm/model_executor/layers/fused_moe/configs/` 提 PR，PR 描述里贴第 ④ 步的前后对比。改了 `fused_moe/` 的 PR 会触发 `MoE Kernels`，它只检查数值（第六章第 1 节），速度要靠贴出来的数据和评审者判断。

## 四、调优配置的生命周期

### 1. 配置文件里没有 kernel 的版本

把第二、三章放在一起看，一个调优文件从生成到加载，经手的信息只有这些：

- 文件名：E、N、GPU 型号、量化方式、块形状；
- 文件内容：18 组参数，加一个生成时的 `triton_version`；
- 加载时：[读进来先把 `triton_version` 删掉](#pop)，不和当前装的 Triton 比较，也不记日志。

369 个文件里只有 94 个带着 `triton_version`（3.4.0 的 16 个、3.5.0 的 19 个、3.5.1 的 8 个、3.6.0 的 19 个、3.7.1 的 4 个、3.8.0 的 28 个），其余 275 个连这一项都没有。vLLM 里另一个照这个格式写的加载器（Mamba 的 `selective_state_update` 配置）在同一处写了注释：「`triton_version` 放在配置文件里只是供参考」。

**配置文件里没有任何字段描述它是为哪个版本的 `fused_moe_kernel` 调的，加载路径上也没有任何比较**。kernel 改了，只要文件名还拼得出来，旧配置就照样被读进来、照样被用，不报错，也不告警。这就是[总纲](/operator-engineering-from-kernel-to-library-ecosystem.html)寿命表里「跨版本；kernel 改了，旧配置照样被加载」那一格的源码依据。

把「哪些因素会改变最优分块」和「查表时用到了哪些」对照起来看：

| 会改变最优分块的因素 | Mixtral 例子里的值 | 查表时用到了吗 |
|---|---|---|
| GPU 型号（SM 数、共享内存、带宽） | H100 SXM | 用到：`device_name` |
| 每块卡上的专家数 | 8 | 用到：`E` |
| 每块卡上的中间维度 | 7168 | 用到：`N` |
| 量化方式、量化块形状 | bf16，不分块 | 用到：`dtype`、`block_shape` |
| 这一步的 token 数 | M | 部分：只取最近的键 |
| 隐藏维度 K | 4096 | 没用到 |
| top-k | 2 | 没用到 |
| 专家负载是否均匀 | 真实负载不均 | 没用到：调优时是随机均匀路由 |
| Triton 版本 | 调优时装的版本 | 没用到：`triton_version` 被丢掉 |
| `fused_moe_kernel` 的源码 | 35 次改动之后的版本 | 没用到 |

Table: 影响最优分块的因素与调优文件的键

**例子**：假设有一个模型同样每层 8 个专家、FFN 中间维度 14336，但隐藏维度是 6144。它在 H100 SXM、TP=2 时拼出的文件名和 Mixtral 一字不差，读的是同一个文件；而它每个程序块沿 K 要多走一半的循环，最优的 `BLOCK_SIZE_K`、`num_stages` 未必一样。加载器分不出这两种模型。

### 2. kernel 改了三十五次，配置没动

Mixtral 在 H100 SXM 上读的那个文件，最后一次修改是 2024-03-14（vLLM PR #3389，「tune moe kernel in A100/H100 with tp=2,4,8」）。从那天到 v0.35.0（tag 打在 2026-12-07），`fused_moe_kernel` 这个函数的源码被 35 个提交改过：

![fused_moe_kernel 的源码改动与两个调优文件的修改时间](/img/in-post/tuning-configs-and-performance-regression-config-timeline.svg)

**说明**：

- 上面一行的每个刻度是一次改动 `fused_moe_kernel` 函数体的提交（`git log -L` 按函数统计），灰色的 3 次在这个文件最后一次修改之前，蓝色的 35 次在之后。其中有格式化、类型注解改写和两次回滚，也有改变计算方式的：FP8 支持（2024-04）、按通道的 W8A8（2025-04）、swap-AB（2026-06）、tensor descriptor 路径（2026-07）、权重和激活改走 TMA（2026-10、2026-11）；
- 下面两行是两个调优文件：Mixtral bf16 的文件 2024-03-14 之后没有再改过；块量化 FP8 的一批文件里，有 8 个在 2026-06-25 和 swap-AB 同一天重调；
- 整个目录的「最后修改年份」：2024 年的 49 个，2025 年的 229 个，2026 年的 91 个。

这里的「没动」不等于「变慢了」：一次格式化不影响最优分块，一次计算方式的改动可能影响。**哪些改动会让旧配置不再最优，只有重新跑一遍 `benchmark_moe.py` 才知道，而仓库里没有任何东西要求这样做。**

这两组数都能在 vLLM 仓库里自己数出来：

```bash title="数一个调优文件的最后修改日期，和此后改动 fused_moe_kernel 的提交"
MOE=vllm/model_executor/layers/fused_moe
F=$MOE/fused_moe.py
CFG="$MOE/configs/E=8,N=7168,device_name=NVIDIA_H100_80GB_HBM3.json"
git log -1 --format='%cs %h %s' v0.35.0 -- "$CFG"
git log --format='%cs %h %s' -s v0.35.0 -L ":^def fused_moe_kernel(:$F"
```

**说明**：

- `git log -L :<正则>:<文件>` 跟踪一个函数体的每次改动；第二条在 v0.35.0 上列出 38 个提交，2024-03-14 之后的 35 个；
- 正则要写成 `^def fused_moe_kernel(`。只写 `:fused_moe_kernel:` 时，git 取文件里第一个匹配的函数，那是同一文件里更靠前的 `fused_moe_kernel_gptq_awq`，数出来是 11 个，全是另一个 kernel 的改动。

### 3. 旧配置决定新代码路径：swap-AB 与 TMA

kernel 新加一条代码路径时，要有一个开关决定某次调用走不走它。`fused_moe_kernel` 先后用过三种开关，旧配置在三种开关下的处境各不相同：

| 新路径 | 合入时间 | 开关由什么决定 | 旧配置会怎样 |
|---|---|---|---|
| swap-AB | 2026-06-25 | 配置里已有的 `BLOCK_SIZE_M`、`BLOCK_SIZE_N` 的大小 | 有的把新路径关掉，有的把它打开，都没有测过 |
| 权重走 TMA | 2026-10-27 | 配置里新的键 `USE_TMA`，**不写就算打开** | 全部没写，形状整除就自动走新路径，也没有测过 |
| 排好序的激活走 TMA | 2026-11-04 | 单独的一份 `_down.json` | 没有这份文件就走原来的路径，不受影响 |

Table: fused_moe_kernel 三条新路径的开关与旧配置的处境

#### 3.1 swap-AB：由旧的分块值决定

2026-06-25 的 PR #36559 给 `fused_moe_kernel` 加了一个编译期开关 `SWAP_AB`：按转置来算输出（$$C^\top = B^\top A^\top$$），累加器的形状从 `BLOCK_SIZE_M × BLOCK_SIZE_N` 换成 `BLOCK_SIZE_N × BLOCK_SIZE_M`。Hopper 的 warpgroup 矩阵指令一次算 64 行，token 块不足 64 行时，交换之后由权重的 N 维去占这 64 行，token 少也不浪费：

![BLOCK_SIZE_M = 16 时矩阵指令一次算 64 行：不交换只用上 16 行，交换后由权重的 128 列占满两条指令](/img/in-post/tuning-configs-and-performance-regression-swap-ab-rows.svg)

开不开由分块参数决定：

```python title="vllm/model_executor/layers/fused_moe/utils.py：enable_swap_ab（v0.35.0）"
def enable_swap_ab(BLOCK_SIZE_M: int, BLOCK_SIZE_N: int) -> bool:
    return (
        current_platform.is_device_capability(90)
        and BLOCK_SIZE_M < 64
        and BLOCK_SIZE_N >= 64
    )
```

调用处只对 FP8 W8A8 求值（`use_fp8_w8a8` 为真时），其他量化方式一律不交换。也就是说，在 Hopper 上跑块量化 FP8 MoE 时，**一个调优文件里 `BLOCK_SIZE_M` 和 `BLOCK_SIZE_N` 的取值，现在还决定了 kernel 走哪条代码路径**。而 2026-06-25 之前调出来的文件，调优时这条路径还不存在：

拿三个块量化 FP8 文件（文件名都以 `dtype=fp8_w8a8,block_shape=[128,128].json` 结尾）的 18 个键逐个套这个条件：

![三个块量化 FP8 调优文件里会打开 swap-AB 的键](/img/in-post/tuning-configs-and-performance-regression-swap-ab.svg)

**说明**：

- 第一个文件的 18 组参数都是 `BLOCK_SIZE_M` ≥ 64，swap-AB 在这个形状上永远不会打开，不管它在小 batch 上是不是更快；
- 第二个文件有 11 组满足条件，这 11 个 batch 大小上 kernel 走的是交换后的路径，而这组参数当初是在不交换的 kernel 上测出来的；
- 第三个文件是和 swap-AB 一起重调的，参数是在新 kernel 上测出来的；
- 同一天的另一个 PR #46642 重调了 8 个块量化 FP8 文件，同时改了默认配置和调优脚本的搜索空间（块量化时允许 N 方向的分块比量化块窄）。块形状 128×128 的 FP8 文件当时已有 62 个，**到 v0.35.0 除了这 8 个，只有 1 个后来又重调过，其余 53 个没有动**。

两个方向都不报错：前者是新路径被旧配置关掉，后者是旧配置被拿去驱动一条它没测过的路径。

#### 3.2 权重走 TMA：新的键，不写就算打开

[TMA](# "tip: Tensor Memory Accelerator，Hopper 起有的硬件搬运单元：给它一块张量的描述，由它把这一块从显存搬进共享内存，线程不用逐个算地址。") 由硬件把一整块权重从显存搬进共享内存：

![同一块权重不用 TMA 与用 TMA 怎样从显存进到共享内存](/img/in-post/tuning-configs-and-performance-regression-tma-load.svg)

[PR #63820](https://github.com/vllm-project/vllm/pull/63820) 给块量化 FP8 加了这条路径，开关写在启动 kernel 之前：

```python title="vllm/model_executor/layers/fused_moe/fused_moe.py：权重走不走 TMA（v0.35.0，节选）"
use_tma_b = (
    # !ref usetma
    bool(config.pop("USE_TMA", True))
    and use_fp8_w8a8
    and block_shape is not None
    ...
    and B.size(1) % config["BLOCK_SIZE_N"] == 0
    and B.size(2) % BLOCK_SIZE_K == 0
)
```

**说明**：

- [缺省值是 `True`](#usetma)：`configs/` 里给两个 GEMM 共用的文件没有一个写着 `USE_TMA`，于是在 Hopper 和 Blackwell 数据中心卡上，只要权重的两个维度能被分块整除，全部自动走新路径；
- 这个 PR 没有改任何配置文件。好处是所有块量化 FP8 模型立刻受益（PR 标题写的是 GLM 5.3 端到端吞吐高 3.1%～3.4%），代价是旧文件里的 `num_stages`、`BLOCK_SIZE_K` 等值是在没有 TMA 的 kernel 上测出来的，换了搬运方式后是否仍然最优，没有人测过。

#### 3.3 激活也走 TMA：另给一份文件

[PR #64760](https://github.com/vllm-project/vllm/pull/64760) 再进一步：第一个 GEMM 的输出已经按专家排好序，第二个 GEMM（down 投影）就能把激活也整块搬进来。它要求的分块和第一个 GEMM 不一样，所以没有去改原来的文件，而是给第二个 GEMM 单独一份，文件名多一个 `_down`。这份文件里的键只有四五个，值只写用不用新路径，用的话再写分块：

![两个 _down.json 按最近的键决定第二个 GEMM 走哪条路径](/img/in-post/tuning-configs-and-performance-regression-down-file.svg)

**说明**：

- 取键的规则和前面一样，取离 M 最近的。N=256 的文件里，M = 800 离 1024 比离 512 近，走新路径；N=512 的文件多写了一个 1023，把 513 到 1023 都留在原路径。**表里只能写点、不能写区间，想要一条准确的分界线，就在分界线两边各放一个键**；
- 目录里只有这两份 `_down.json`，都是 H200 的。别的卡、别的形状找不到文件，走原来的路径，也不打警告：它是可选的加速，缺了不算问题；
- 三种开关里只有这一种**没有让旧配置去驱动没测过的路径**，代价是每个形状都要有人去测一次，才用得上新路径。

### 4. 加载器读不到的文件

第二章第 2 节的分布表里有 9 个文件，`dtype` 字段是 `int8_w8a8`（5 个）、`float8`（2 个）、`bf16`（2 个）。v0.35.0 里所有调用 `try_get_optimal_moe_config` 的地方，dtype 字符串几乎都来自 `_get_config_dtype_str`（只有 `dots3_note` 的视觉 MoE 直接写了 `fp8_w8a8`），它只会返回 `fp8_w8a8`、`fp8_w8a16`、`int8_w8a16`、`int4_w4a16`、`float32` 或空。这 9 个文件的名字永远拼不出来，**永远不会被读到**。

以 `E=128,N=8960,device_name=NVIDIA_H100_80GB_HBM3,dtype=bf16.json` 为例，把加载器拼出的名字和目录里的名字按字段对齐：

| 字段 | 加载器拼出的 | 目录里的文件 |
|---|---|---|
| `E` | 128 | 128 |
| `N` | 8960 | 8960 |
| `device_name` | `NVIDIA_H100_80GB_HBM3` | `NVIDIA_H100_80GB_HBM3` |
| `dtype` | 不写（bf16 时 `_get_config_dtype_str` 返回空） | `,dtype=bf16` |

Table: E=128、N=8960 的 bf16 模型在 H100 上：加载器要找的名字与目录里的名字

只差最后一个字段，`os.path.exists` 就是假。一个 E=128、N=8960 的 bf16 模型在 H100 上于是打警告、用默认配置，而为它调好的文件就放在旁边。这 9 个文件分别在 2025-03、2025-09、2025-10 随三个「添加调优配置」的 PR 合入，合入时没有检查发现名字对不上。

### 5. 缺配置时谁会发现

回到第一个核心问题。新型号上线、没有对应的调优文件时，vLLM 的行为是：

1. 结果正确：`get_default_config` 算出的分块对任何形状都能跑；
2. 性能可能变差：差多少取决于默认值离这块卡、这个形状的最优值有多远；
3. 唯一的信号是一条 `warning_once`，夹在启动日志里；没有指标，没有异常；
4. 第六章要讲的 JIT 监视器也帮不上：它管的是预热之后还有没有新的编译，不区分编译的是调优配置还是默认配置。

发现它的途径只有两条：有人读了启动日志，或者有人在这块卡上跑基准、和别的卡比出了差距。按「症状 → 定位 → 修复」整理：

| 步骤 | 做什么 | 看什么 |
|---|---|---|
| 症状 | 同一个模型、同样的并行方式，新卡的吞吐或延迟比预期差，而算力、带宽并不差 | 引擎层基准的结果 |
| 定位 ⓪ | 看启动日志里「Backends selected for …」那张表的 `moe` 一行 | 不是 `TritonExperts` 就和调优文件无关，到对应后端里去查 |
| 定位 ① | 在每台机器的服务日志里 `grep "Using default MoE config"` | 有这一行就是缺文件；后面的路径给出缺的文件名 |
| 定位 ② | 没有警告时 `grep "Using configuration from"` | 路径指向的文件是不是为这块卡、这个形状调的；`device_name` 是 `NVIDIA_H200` 的要想到 H200 家族共用 |
| 定位 ③ | 同名文件存在却没被读到 | 按上一节的字段对照表逐个比；或用第二章第 4 节的 `get_moe_configs` 直接在这台机器上查 |
| 修复 | 第三章第 6 节的六步 | 新旧配置的 kernel 层对比、引擎层对比 |

Table: 缺调优文件的症状、定位与修复

多卡、多机的部署里，警告只在每台机器本地编号为 0 的进程打一次，日志要按机器收齐了查。

> [!NOTE] Java 经验参照：CDS 归档的版本校验
>
> HotSpot 的类数据共享（CDS）归档也是一份「离线生成、启动时加载」的数据。归档头里记着生成它的 JVM 版本，加载时逐字比较，不一致就不用这份归档、照常启动（开 `-Xlog:cds` 能看到原因「The shared archive file was created by a different version or build of HotSpot」）。vLLM 的调优文件缺的正是这个头：文件里没有 kernel 的版本，加载时也没有比较。

### 6. 练习：给配置目录做一次体检

下面的脚本不需要 GPU，也不需要安装 vLLM：它只读 vLLM 源码检出里的配置目录，列出文件名能不能被 v0.35.0 的加载器拼出来、带不带 `triton_version`、各自最后一次修改的日期。

```python title="check_moe_configs.py：检查 fused_moe/configs 目录（完整脚本）"
"""用法：
git clone --branch v0.35.0 https://github.com/vllm-project/vllm.git
python check_moe_configs.py vllm
"""
import collections
import json
import os
import re
import subprocess
import sys

REPO = sys.argv[1]
REL = "vllm/model_executor/layers/fused_moe/configs"
DIR = os.path.join(REPO, REL)

# _get_config_dtype_str 在 v0.35.0 能返回的值；None 表示文件名里不写 dtype
LOADABLE_DTYPES = {None, "fp8_w8a8", "fp8_w8a16", "int8_w8a16", "int4_w4a16", "float32"}
NAME = re.compile(
    r"^E=(?P<E>\d+),N=(?P<N>\d+),device_name=(?P<dev>[^,]+?)"
    r"(?:,dtype=(?P<dtype>[^,]+?))?"
    r"(?:,block_shape=(?P<block>\[\d+,\d+\]))?"
    r"(?:,backend=(?P<backend>[^,]+?))?(?P<down>_down)?\.json$"
)


def last_commit_date(name):
    out = subprocess.run(
        ["git", "-C", REPO, "log", "-1", "--format=%cs", "--", f"{REL}/{name}"],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


files = sorted(f for f in os.listdir(DIR) if f.endswith(".json"))
unloadable, other_loader, down, no_version = [], [], [], 0
by_device = collections.Counter()
by_year = collections.Counter()

for name in files:
    m = NAME.match(name)
    if m is None:
        unloadable.append((name, "文件名格式不认识"))
        continue
    by_device[m["dev"]] += 1
    by_year[last_commit_date(name)[:4]] += 1
    if m["backend"] is not None:
        other_loader.append(name)
    elif m["dtype"] not in LOADABLE_DTYPES:
        unloadable.append((name, f"dtype={m['dtype']} 不会由加载器拼出"))
    elif m["down"] is not None:
        down.append(name)
    with open(os.path.join(DIR, name)) as f:
        if "triton_version" not in json.load(f):
            no_version += 1

print(f"文件总数：{len(files)}")
print(f"不带 triton_version 的：{no_version}")
print(f"由别的加载器读取（带 backend 字段）：{len(other_loader)}")
print(f"只给第二个 GEMM 用的（_down.json）：{len(down)}")
print(f"fused_moe 加载器读不到的：{len(unloadable)}")
for name, why in unloadable:
    print(f"  {name}")
    print(f"    {why}")
print("按 GPU 型号：")
for dev, n in by_device.most_common():
    print(f"  {dev}: {n}")
print("按最后修改年份：")
for year, n in sorted(by_year.items()):
    print(f"  {year}: {n}")
```

在 Intel Mac 上对 v0.35.0 的检出运行，输出如下（「按 GPU 型号」一段只保留前 6 行）：

```text title="check_moe_configs.py 在 vLLM v0.35.0 上的输出（节选）"
文件总数：369
不带 triton_version 的：275
由别的加载器读取（带 backend 字段）：8
只给第二个 GEMM 用的（_down.json）：2
fused_moe 加载器读不到的：9
  E=128,N=8960,device_name=NVIDIA_H100_80GB_HBM3,dtype=bf16.json
    dtype=bf16 不会由加载器拼出
  E=16,N=3072,device_name=NVIDIA_H100_80GB_HBM3,dtype=float8.json
    dtype=float8 不会由加载器拼出
  E=16,N=7168,device_name=NVIDIA_H100_80GB_HBM3,dtype=float8.json
    dtype=float8 不会由加载器拼出
  E=256,N=128,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,block_shape=[128,128].json
    dtype=int8_w8a8 不会由加载器拼出
  E=256,N=128,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8.json
    dtype=int8_w8a8 不会由加载器拼出
  E=256,N=128,device_name=NVIDIA_A800-SXM4-80GB,dtype=int8_w8a8,block_shape=[128,128].json
    dtype=int8_w8a8 不会由加载器拼出
  E=256,N=128,device_name=NVIDIA_A800-SXM4-80GB,dtype=int8_w8a8.json
    dtype=int8_w8a8 不会由加载器拼出
  E=256,N=256,device_name=NVIDIA_H20,dtype=int8_w8a8,block_shape=[128,128].json
    dtype=int8_w8a8 不会由加载器拼出
  E=64,N=8960,device_name=NVIDIA_H100_80GB_HBM3,dtype=bf16.json
    dtype=bf16 不会由加载器拼出
按 GPU 型号：
  NVIDIA_H100_80GB_HBM3: 62
  NVIDIA_H200: 55
  AMD_Instinct_MI300X: 35
  NVIDIA_B200: 35
  NVIDIA_A100-SXM4-80GB: 32
  AMD_Instinct_MI325X: 20
按最后修改年份：
  2024: 49
  2025: 229
  2026: 91
```

**说明**：

- 369、275、8、2、9 以及型号、年份的分布，和第二章、本章前几节用到的数一致；
- 每个文件都要跑一次 `git log`，369 次要几分钟；检出要带完整历史（`git clone` 时不要加 `--depth`），否则所有文件的最后修改时间都是同一天。

做完之后可以再想一步：如果要把这个脚本放进 CI，第一项检查（加载器读不到的文件）应该让 PR 失败，最后一项（最后修改年份）只能作为报告，因为「旧」本身不是错误。

## 五、四种选择策略的代价

> **离线调优表、在线 autotune、按形状的规则，各自的代价在哪里？[^q3]**

调优配置回答的是「用某个 kernel 时取什么参数」。它上面还有一层「用哪个 kernel」，由优先级表回答，[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)专门讲过。把两层放在一起，做选择的方式有四种，下面按「选择依据存在哪里」逐个看。

### 1. 方案一：静态优先级表

一张有序的候选表写在代码或配置里，按顺序取第一个能用的。第二章第 1 节里 MoE 后端的选择就是这样：CUDA 上的候选顺序是写死的列表，Hopper 上再按一段注释里的判断调整先后。

**它解决的**：结果可预测，不需要测量，没有冷启动。

**它解决不了的**：表里的顺序本身是一条性能判断，和调优文件一样会过期。「FlashInfer 的其他非量化 MoE kernel 在 Hopper 上比 Triton 慢」写在注释里，没有日期、版本和基准编号。而且表改一行，影响比改一个文件大得多：到 v0.34.0 为止 Hopper 上排第一的是 Triton，v0.35.0 把 FlashInfer CuTeDSL 插到最前面，所有在 H100 上跑不量化 MoE 的部署升级之后都换了一个 kernel，为 Triton 调好的那批 bf16 文件也不再被读到。

候选怎样登记、怎样回退、怎样指定，见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

### 2. 方案二：按形状的规则

一段代码按输入形状算出参数或挑出算法。第二章第 5 节的 `get_default_config` 是这一类；cuBLAS 也是：PyTorch 的 `F.linear` 调用 cuBLASLt 时，由库内部的启发式按矩阵形状挑算法，这部分不开源。FlashInfer 的 autotuner 在没有调优结果时用的「fallback tactic」，也是各个 kernel 自带的启发式。

**它解决的**：任何形状都有答案，不需要文件，没有冷启动；规则和 kernel 写在同一个文件、同一个 PR 里。第四章第 3 节的 PR #46642 改 kernel 的同时改了默认配置，评审者能同时看到两处。

**它解决不了的**：几条阈值不可能在每种卡、每个形状上都最优，这正是离线调优表存在的理由。

### 3. 方案三：离线调优表

在代表性的形状上离线测出最优值，存成文件，运行时查表。vLLM 的 369 个 JSON 是这一类。SGLang v1.0.1 也有一份同样格式的表（它的 Triton MoE kernel 改编自 vLLM），但多做了一件事，把 Triton 版本放进了目录名：

```python title="sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py：get_moe_configs（v1.0.1，节选）"
# We found that using the fused_moe_kernel config from Triton 3.1.0
# with Triton 3.2.0 results in negative performance gains,
# so we also include the Triton version as a key for finding
# the fused_moe_kernel config to achieve the best performance.
config_dir = os.environ.get(
    "SGLANG_MOE_CONFIG_DIR", os.path.dirname(os.path.realpath(__file__))
)

triton_version = triton.__version__
version_dir = f"triton_{triton_version.replace('.', '_')}"
config_file_path = os.path.join(
    config_dir,
    "configs",
    version_dir,
    json_file_name,
)
```

源码里开头的注释是两个长行，这里折成四行。节选之后的代码是：当前 Triton 版本的目录里没有这个文件时，按版本号从新到旧依次找别的目录，找到就用，并打一条「Fallback to triton version …」的警告。SGLang 的 `configs/` 下有 `triton_3_1_0` 到 `triton_3_8_0` 九个目录，共 458 个文件。

v1.0.1 自己就会走到这条回退：它钉的 PyTorch 2.15.0 带的是 Triton 3.9，目录却只到 `triton_3_8_0`，所以查到的都是在 3.8.0 或更早版本上调的参数。表还能用，是不是仍然最优，要在 3.9 上重新量才知道；**引擎升一次 PyTorch，离线表就可能整体落后一个 Triton 版本**。

**它解决的**：运行时零开销（一次字典查找），没有冷启动；选择可解释（日志里有文件路径）；调优可以花几个小时，因为只做一次。

**它解决不了的**：

- 覆盖靠人工：每个（模型形状 × 卡 × 量化方式）一个文件，没调过的组合退回方案二；
- 过期没人知道：vLLM 的文件里没有版本；SGLang 把 Triton 版本放进了键里，比 vLLM 多一道，但 kernel 自己的改动同样不在键里；
- 键之间靠就近：M = 300 用的是为 256 调的参数，表的网格越稀，误差越大。

### 4. 方案四：在线 autotune

在部署的机器上、用真实的形状当场测，测出来的结果缓存起来。vLLM 进程里同时存在四种：

1. **Triton 的 `@triton.autotune`**：vLLM 里有 52 处，多在 Mamba 和线性 attention 的 kernel 上。第一次遇到某组 `key` 参数值时把候选配置全部测一遍，结果存在进程内存里；
2. **Inductor 的 max-autotune**：vLLM 在编译某个固定 batch 大小的图时打开 `max_autotune` 和 `coordinate_descent_tuning`（`VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE` 默认为真），为生成的 Triton kernel 选配置；
3. **FlashInfer 的 `AutoTuner`**：vLLM 在 `-O1` 到 `-O3`（默认 `-O2`）、compute capability ≥ 9.0 的卡上，预热时用 `max_num_batched_tokens` 个 token 跑一次假的前向，让 FlashInfer 测各个 kernel 的候选 tactic；
4. **PyTorch 的 TunableOp**：打开 `PYTORCH_TUNABLEOP_ENABLED` 后，GEMM 在第一次遇到某个形状时把 cuBLASLt 的候选算法测一遍。vLLM 默认不开。

以第一种为例，Mamba2 的状态传递 kernel 是这样写的：

```python title="vllm/model_executor/layers/mamba/ops/ssd_state_passing.py：_state_passing_fwd_kernel 的 autotune 声明（v0.35.0，节选）"
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 64}),
        triton.Config({"BLOCK_SIZE": 128}),
        triton.Config({"BLOCK_SIZE": 256}),
        triton.Config({"BLOCK_SIZE": 512}),
        triton.Config({"BLOCK_SIZE": 1024}),
        triton.Config({"BLOCK_SIZE": 2048}),
    ],
    # !ref atkey
    key=["dim"],
)
@triton.jit
def _state_passing_fwd_kernel(
    ...
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：带 @triton.autotune 的 kernel 被调用时怎样选配置
flowchart TB
    A["<b>调用 _state_passing_fwd_kernel#91;grid#93;(…, dim=…)</b><br/>• 取 key 参数 dim 的值，连同参数 dtype 组成缓存键"] --> B{"缓存里有吗"}
    B -- "有" --> C["<b>用缓存里的 Config</b><br/>• 一次字典查找"]
    B -- "没有：第一次遇到" --> D["<b>逐个测 6 个 Config</b><br/>• 每个都编译一次、跑几次、计时"]
    D --> E["<b>记下最快的那个</b><br/>• 写进进程内缓存"]
    E --> C
    C --> F["<b>按选中的 BLOCK_SIZE 启动 kernel</b><br/>• grid 也按它算：cdiv(dim, BLOCK_SIZE)"]
```

**说明**：

- [`key`](#atkey) 列出哪些参数的值一变就要重测。`dim` 是每个头的状态大小（headdim × d_state，调用处把这两维拼成一维传进来），对一个模型是常数，所以一个进程里只测一次，通常发生在启动时的 profile 或预热那一遍；
- 换成 fused MoE 就不合适：它的配置按 M 变化，M 在 decode 和 prefill 之间几乎每一步都不同，用在线 autotune 等于每遇到一个新的 batch 大小就在请求路径上测一轮；离线表把这件事挪到了上线之前。

**它解决的**：结果来自这块卡、这个版本、这个形状，不存在「为别的卡调的」问题；新型号上线不需要任何人先去调。

**它解决不了的**：测量要花时间，而且花在启动或第一次请求上。为此它们都把结果缓存到磁盘，下次启动直接读，缓存怎样判断「过期」就成了关键。四种在线 autotune 的缓存和两份离线表放在一起：

| 调优数据 | 存在哪里 | 键或元数据里有什么 | 版本对不上时 |
|---|---|---|---|
| vLLM fused MoE 配置 | 仓库里的 JSON | E、N、GPU 型号、量化方式、块形状 | 照常加载（`triton_version` 被丢掉） |
| SGLang fused MoE 配置 | 仓库里的 JSON，按 Triton 版本分目录 | 同上，再加 Triton 版本（目录名） | 退到别的 Triton 版本的目录，打警告 |
| Triton autotune 磁盘缓存（`cache_results=True` 时） | Triton 缓存目录 | Triton 自身源码的哈希、目标 GPU 架构、**kernel 源码的哈希**、影响编译的环境变量、`key` 参数值与 dtype、候选配置列表 | 键变了，查不到，重新测 |
| Inductor autotune 缓存 | Inductor 缓存目录 | 生成的 kernel 源码文件名（本身是源码的 sha256）、`torch_key()`（PyTorch 版本与 Inductor 源码的哈希）、候选配置的哈希 | 键变了，查不到，重新测；候选配置的哈希对不上也重新测 |
| FlashInfer `AutoTuner` 缓存（vLLM 预热写入） | `VLLM_CACHE_ROOT/flashinfer_autotune_cache/<FlashInfer 版本>/<GPU 架构>/<vLLM 配置哈希>/` | 路径里有 FlashInfer 版本、GPU 架构；文件里的 `_metadata` 记 FlashInfer、CUDA、cuBLAS、cuDNN、cuDNN frontend、CuTe DSL 的版本和 GPU 型号 | 整个文件跳过，重新测 |
| PyTorch TunableOp 结果文件 | 一个 CSV 文件 | `Validator` 行记 PyTorch 版本、cuBLASLt 版本、GPU 的 compute capability 与名字 | 拒绝加载，重新测 |

Table: 六种调优数据的存放位置、键与失效方式

**说明**：

- 带「重新测」的四行都是在线 autotune 的缓存：它们**把产生结果的软件版本放进了键或元数据**，Triton 和 Inductor 更进一步，把 kernel 源码本身的哈希放了进去，kernel 改一个字符，旧结果就作废；
- 两份离线表都只有一部分版本信息，或者完全没有。原因不难理解：离线表要随仓库分发、在成千上万台机器上复用，如果键里带上 kernel 源码哈希，每改一次 kernel，整张表就全部失效，没有人有那么多卡去全部重调；
- 换句话说，**在线 autotune 用「重新测」换来了正确的失效，离线调优表用「不失效」换来了零启动开销和可分发**。

在线 autotune 还有一个离线表没有的风险：预热之后遇到没测过的形状，会在请求路径上当场测或当场编译，造成一次延迟尖刺。FlashInfer 的 `AutoTuner` 在形状超出调优范围时改用 fallback tactic，并对每种（算子，形状档位）警告一次，源码注释把这种情况叫作「静默的性能回退」；vLLM 的 JIT 监视器（第六章第 1 节）专门在预热结束后盯着这类事件。

### 5. 代价对照

| 维度 | 方案一：静态优先级表 | 方案二：按形状的规则 | 方案三：离线调优表 | 方案四：在线 autotune |
|---|---|---|---|---|
| 选什么 | 用哪个实现 | 实现的参数或算法 | 实现的参数 | 实现的参数或 tactic |
| 启动开销 | 无 | 无 | 读一个文件 | 预热时逐个测候选；有磁盘缓存时读文件 |
| 运行时开销 | 一次列表遍历 | 几次比较 | 一次字典查找加一次取最近键 | 命中缓存时一次查找；未命中时当场测量 |
| 没见过的形状 | 不涉及 | 总有答案 | 取最近的键 | 当场测，或退回启发式 |
| 新 GPU 型号 | 表里的判断可能不成立 | 阈值可能不合适 | 没有文件，退回方案二 | 自动适应 |
| kernel 改了之后 | 判断可能过期，无人知道 | 规则和 kernel 同一 PR 修改 | 旧值照常加载 | 键变了，自动重测 |
| 可解释性 | 高：一行日志 | 高：读代码 | 高：日志里有文件路径 | 低：结果取决于当时的测量，测量有噪声 |
| 人力 | 写一次，偶尔调整 | 写一次 | 每个形状 × 型号 × 量化方式一次 | 无人工，但要占用 GPU 时间 |

Table: 四种选择策略的代价

自己写一个 kernel 时，按下面的问题依次判断：

1. 有几个可以互换的实现？有几个，先要一张优先级表（方案一），表里每条顺序最好附上基准和日期；
2. 参数的最优值随哪些输入变？只随一两个在进程里不变的量（模型维度）变，用在线 autotune（方案四），`key` 写这些量；
3. 随每一步都在变的量（token 数）变，在线测会落在请求路径上：离线调优表（方案三）加一组兜底规则（方案二）；
4. 部署的卡型号多、没人能逐个去调：兜底规则要认真写，它是新卡上实际在跑的东西。

**决策例子一**：`fused_moe_kernel`。只有一个 Triton 实现（第 1 问跳过，后端那一层另有优先级表）；最优分块随 M 变，M 每一步都不同（第 2 问不满足）；第 3 问成立，所以是离线表加 `get_default_config`；配置目录里已经有 34 种卡，第 4 问成立，`get_default_config` 的阈值旁边都有注释说明理由。这正是 v0.35.0 的做法。

**决策例子二**：`_state_passing_fwd_kernel`。只有一个实现；唯一要调的 `BLOCK_SIZE` 随 `dim` 变，`dim` 在一个进程里不变（第 2 问成立），所以用 `@triton.autotune`，一个进程测一次 6 个候选，不需要任何文件，新卡上也是当场测出来的。

### 6. 一次 MoE 调用叠了几层选择

实际系统里四种方案是叠在一起用的。Mixtral 在 H100 上的一次 MoE 调用：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Mixtral 在 H100 上的一次 MoE 调用经过的选择层
flowchart TB
    L1["<b>选后端（方案一）</b><br/>• oracle/unquantized.py 的候选表<br/>• Hopper 上 FlashInfer CuTeDSL 第一，Triton 第二"] -- "加了 --moe-backend triton" --> L0["<b>查调优文件（方案三）</b><br/>• 找 E=8,N=7168,H100 的 JSON"]
    L1 -- "不加参数" --> FI["<b>FlashInfer 的 MoE kernel（方案四）</b><br/>• 预热时由 AutoTuner 测候选 tactic<br/>• 不读 configs/"]
    L0 --> L2{"找到了吗"}
    L2 -- "有" --> L3["<b>取离 M 最近的键</b><br/>• 18 个键里取一个"]
    L2 -- "没有" --> L4["<b>默认配置（方案二）</b><br/>• get_default_config 的阈值"]
    L3 -- "六个编译期常量" --> K["<b>fused_moe_kernel</b><br/>• 每组常量编译一个 Triton kernel"]
    L4 -- "六个编译期常量" --> K
    K -- "FP8 且 Hopper 时" --> SW["<b>enable_swap_ab</b><br/>• 由分块参数决定是否交换操作数"]
```

**说明**：

- 两条分支用的策略不同：左边是离线表加兜底规则，**没有方案四**，Triton 的 MoE kernel 不做在线 autotune；右边是 FlashInfer，分块由它的 `AutoTuner` 在预热时测出来，没有文件可补，也就没有缺文件的问题；
- 链上每一层的选择依据过期的方式都不同：候选表靠注释、调优文件靠人工重调、默认配置和 kernel 一起改。一次变慢可能出在任何一层，第六章讲怎样一层层排查。

## 六、性能回归体系

> **vLLM 仓库里的性能测试，能不能拦住一次 MoE 变慢？[^q4]**

这一章只写 vLLM v0.35.0 仓库里能找到的东西；别的仓库怎样把变慢拦在合入之前，见第七章。

### 1. 三层基准

| 层 | 仓库里的东西 | 测什么 | 什么时候跑 |
|---|---|---|---|
| kernel | `benchmarks/kernels/benchmark_moe.py`（不加 `--tune`） | 当前能查到的配置在 18 个 batch 大小上的 kernel 耗时 | 手动 |
| ^^ | `benchmarks/kernels/benchmark_moe_defaults.py` | 同一组形状上，调优配置、旧默认值、新默认值三者的 kernel 耗时 | 手动 |
| 引擎 | `.buildkite/performance-benchmarks/` 下的 latency、throughput、serving 三组测试 | 端到端延迟、吞吐、在线服务的 TTFT 与 TPOT | README 写明「需要手动触发」，一次约 1 小时 |
| CI | `MoE Kernels`（L4 上跑，自动分片） | MoE kernel 的结果对不对 | 改了 `fused_moe/`（含 `configs/`）、`csrc/moe/` 等目录的 PR |
| ^^ | `FlashInfer CuTe-DSL SM90 MoE`（H100 上跑） | H100 默认后端的结果对不对 | 改了这个后端、`oracle/unquantized.py` 等文件的 PR |
| ^^ | `Benchmarks CLI` | `benchmarks/` 下的脚本能不能跑通 | 改了 `vllm/` 的 PR |
| ^^ | `No Runtime JITs E2E` | 预热结束后还有没有 JIT 编译或 autotune | 改了 JIT 监视器、预热代码的 PR |

Table: vLLM v0.35.0 仓库里与 MoE 性能相关的基准与 CI

**说明**：

- 引擎层的测试用例写在 JSON 里，latency 和 throughput 两组都有 Mixtral-8x7B、TP=2。但它们没有指定 MoE 后端，在 H100 上测到的是 FlashInfer 的 kernel。**本文例子里的那个调优文件不在路径上，它过期与否，这组基准看不出来**。要测它，得自己加 `--moe-backend triton`；
- 引擎层的 README 列出的硬件有 B200、A100、H100，以及几种 CPU 和加速器。README 还提到 vLLM 在 PyTorch CI HUD 上维护了一个持续运行的性能看板，那部分的实现不在这个仓库里；
- CI 里的 MoE 测试会在 `configs/` 改动时触发，但它们检查的是数值，不是耗时：一个让 kernel 慢一倍的配置文件能通过全部测试；
- JIT 监视器（`vllm/utils/jit_monitor.py`）在预热结束时打开，之后请求路径上再有 kernel 现场编译就告警，`--jit-monitor-mode=error` 时直接报错。它发现的是「突然卡一下」，发现不了「用了一个慢配置」。

### 2. 两次结果怎样比较

#### 2.1 比较脚本只给比值，不判失败

引擎层跑完之后，`compare-json-results.py` 把几次运行的 `benchmark_results.json` 对齐成表。它挑的指标是在线服务那一组：输出吞吐、P99（或中位数）TTFT、P99（或中位数）TPOT。

1. 每个指标一列一次运行，再加一列 `Ratio 1 vs N`：第一次运行作基准，和最后一次比；
2. 比值的方向统一成「大于 1 是变好」：吞吐类指标用「本次 ÷ 基准」，P99 与中位数延迟用「基准 ÷ 本次」；
3. 另有两个阈值 `--ttft-max-ms`（默认 3000）和 `--tpot-max-ms`（默认 100），各带 5% 的余量。它们是 [SLA](# "tip: Service Level Agreement，服务等级约定。这里指延迟上限：首 token 延迟 TTFT 和每个输出 token 的间隔 TPOT 不超过多少。")，用来找「满足延迟上限的最大并发」，不是回归阈值。

脚本只算比值、标颜色，**任何比值都不会让它以非零状态退出**。「退了没有、退多少算退」由看表的人判断。

#### 2.2 用标准误排除噪声

latency 用例不在它的指标里，直接读 `vllm bench latency --output-json` 写出的文件：`avg_latency` 是均值，`latencies` 是每次的原始值。判断「退了没有」要看原始值，只看一个比值不够，因为**同一个版本跑两遍，结果本来就不一样**。用统计里的两个量来衡量：

- **标准差 s**：这几次运行彼此差多少。n 次的值减去均值、平方、加起来、除以 n − 1，再开方；
- **标准误 s / √n**：均值本身有多不准。跑得越多，均值越稳，标准误越小。

两组样本独立时，可以用合并标准误 $$\sqrt{se_1^2 + se_2^2}$$ 衡量两个均值的差。差出两三倍可以作为复测信号，不是退化门槛。同一进程内的测量可能共享 GPU 温度和时钟状态；复测时独立启动、交替跑新旧版本。差异复现后，再和事先约定的可接受退化比例比较。

**例子**（示意数据，不是实测）：基准版本和两个候选版本各跑 5 次。

![同一个延迟用例跑 5 次的结果：均值差与测量波动（示意）](/img/in-post/tuning-configs-and-performance-regression-noise.svg)

**说明**：

- 基准的 5 次是 2.10、2.12、2.08、2.11、2.09 秒：均值 2.10，偏差 0、0.02、−0.02、0.01、−0.01，平方和 0.001，除以 4 再开方得 s = 0.0158，标准误 0.0158 ÷ √5 = 0.0071；
- 候选 A 和候选 B 的比值分别是 0.95 和 0.995，看起来都只是「慢了一点」；按标准误算，A 是 10 倍、B 不到 1 倍，优先复测 A；
- 候选 B 这种情况，先增加独立测量再比；若样本独立且标准差接近，15 次的标准误约是 5 次的 √(5/15) ≈ 0.58 倍。

### 3. 一次退化怎样追到具体实现

#### 3.1 按选择层从外到内排查

假设从 v0.34.0 升到 v0.35.0 之后，Mixtral 在 H100 上的 `latency_mixtral8x7B_tp2` 变慢了：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Mixtral 变慢之后按选择层逐层排查
flowchart TB
    A["<b>引擎层确认变慢</b><br/>• 两个版本各跑 latency_mixtral8x7B_tp2<br/>• 均值差和标准误比，排除噪声"] --> A2["<b>读两个版本的启动日志</b><br/>• Backends selected for … 的 moe 一行<br/>• Using configuration from … 或 Using default MoE config"]
    A2 --> B{"MoE 后端变了吗"}
    B -- "变了" --> B1["<b>固定后端再比</b><br/>• --moe-backend triton<br/>• 两个版本用同一个后端"]
    B -- "没变" --> C{"调优文件找到了吗"}
    C -- "没找到" --> C1["<b>文件名对不上</b><br/>• 对照警告里的路径<br/>• 查 GPU 型号、N、dtype 字段"]
    C -- "找到了" --> D["<b>kernel 层对比</b><br/>• 两个版本各跑 benchmark_moe.py<br/>• 同一个 E、N 逐个 batch 大小比"]
    D --> E0["<b>换回旧配置</b><br/>• VLLM_TUNED_CONFIG_FOLDER 放旧版本的同名文件"] --> E{"能复原吗"}
    E -- "能" --> E1["<b>配置过期</b><br/>• 在新 kernel 上重跑 --tune"]
    E -- "不能" --> E2["<b>kernel 本身变慢</b><br/>• 二分改过 fused_moe_kernel 的提交"]
```

**说明**：

- 前两步只看日志，不用跑任何基准：后端和调优文件的命中都在启动时打印一次（作用范围是 `global`，只有全局编号为 0 的进程打印）。「Backends selected for …」表里，`moe` 一行写的是专家类的名字：`TritonExperts` 是 Triton，`FlashInferCuteDSLSm90Experts` 是 H100 上新的默认后端；
- 这次升级，不加参数的部署在「MoE 后端变了吗」这一步就会答「变了」。固定成 `--moe-backend triton` 再比一次，能分清是换后端带来的，还是同一个后端自己变了；
- 第四步把「配置」和「kernel」分开：`VLLM_TUNED_CONFIG_FOLDER` 优先于包内的目录，把旧版本的同名文件放进去，就能在新 kernel 上用旧配置跑；
- 同样的思路适用于别的选择层：线性层可以用 `VLLM_DISABLED_KERNELS` 排除某个 kernel 类（它只影响 `vllm/model_executor/kernels/linear/` 下的选择）。

#### 3.2 用 git 历史缩小到提交

日志和 kernel 层对比能说清是哪一层，接下来要找到是哪个提交。还是 v0.34.0 升到 v0.35.0，先用 git 把范围缩小，再决定要不要二分。两个 tag 在不同的发布分支上，v0.34.0 不是 v0.35.0 的祖先，范围从两者的分叉点算起：

```bash title="在 vLLM 仓库里缩小 v0.34.0 → v0.35.0 的嫌疑范围"
BASE=$(git merge-base v0.34.0 v0.35.0)
MOE=vllm/model_executor/layers/fused_moe
CFG="$MOE/configs/E=8,N=7168,device_name=NVIDIA_H100_80GB_HBM3.json"
git rev-list --count $BASE..v0.35.0                       # 全部提交
git rev-list --count $BASE..v0.35.0 -- $MOE/              # 改了 fused_moe/ 的
git log --format='%h %cs %s' $BASE..v0.35.0 -- $MOE/configs/
git log --format='%h %cs %s' $BASE..v0.35.0 -- "$CFG"
git log --format='%h %cs %s' $BASE..v0.35.0 -- $MOE/oracle/unquantized.py
git log --format='%h %cs %s' -s $BASE..v0.35.0 -L ":^def fused_moe_kernel(:$MOE/fused_moe.py"
```

在 v0.35.0 的仓库里实际执行，结果是：

| 查的范围 | 提交数 | 内容 |
|---|---:|---|
| 分叉点（2026-11-08）到 v0.35.0 | 1732 | v0.35.0 的发布分支上、v0.34.0 没有的提交 |
| 其中改了 `fused_moe/` 的 | 89 | |
| 其中改了 `oracle/unquantized.py`（非量化 MoE 的后端选择）的 | 7 | **#66749 给 Hopper 加了 FlashInfer CuTeDSL 并排在第一**；另外 6 个是 ROCm、XPU、日志、文档格式等 |
| 其中改了 `configs/` 的 | 5 | 新增 L4、H20、H200、MI300X、MI325X 和 Intel Arc Pro 的文件，没有改旧文件 |
| 改了 Mixtral 在 H100 上读的那个文件的 | 0 | |
| 改了 `fused_moe_kernel` 函数体的 | 2 | #66274 只动块量化 FP8 的缩放系数，#65177 只动 INT8 和逐通道的缩放系数 |
| 改了 `get_default_config` 的 | 1 | #63627，只影响批不变模式 |
| 改了 `try_get_optimal_moe_config`、`get_moe_configs` 的 | 0 | 把 `-L` 里的函数名换掉再查 |

Table: v0.34.0 → v0.35.0 之间与 Mixtral 的 MoE 配置相关的提交（vLLM 仓库实查）

**说明**：

- 1732 个提交，按「Mixtral、bf16、H100」过一遍，和 MoE 后端、配置、kernel 有关的嫌疑只剩一个：#66749 换了默认后端。两个改 `fused_moe_kernel` 的提交，改的分支 bf16 走不到；
- 两种部署的结论不同。没加 `--moe-backend` 的，先固定 Triton 再比：能复原就是新后端在这个负载上更慢，可以先固定旧后端，再带着数据报给上游。早就固定了 Triton 的，配置、查表、kernel 对 bf16 都没有变，嫌疑不在这条链上，要到 `fused_moe/` 里其余的提交（例如权重处理）或者 MoE 以外的地方去找；
- 嫌疑范围缩不下来时用 `git bisect`：每一步检出中间的提交、跑一次基准、标 good 或 bad，1732 个提交最多 ⌈log₂ 1732⌉ = 11 步。

#### 3.3 缩不下来时：自动二分

`git bisect run` 能把每一步自动化，前提是有一个「快了退出 0、慢了退出 1」的脚本。用 kernel 层的基准做判据，比端到端快得多：

```bash title="bisect_moe.sh：键 8 的 kernel 耗时超过阈值就判为 bad"
#!/bin/bash
# 用法：git bisect start v0.35.0 $(git merge-base v0.34.0 v0.35.0)
#       git bisect run ./bisect_moe.sh <阈值，微秒>
LIMIT_US=$1
pip install -e . >/dev/null || exit 125      # 装不上：跳过这个提交
T=$(python benchmarks/kernels/benchmark_moe.py \
      --model mistralai/Mixtral-8x7B-Instruct-v0.1 --tp-size 2 \
      --batch-size 8 | awk '/Kernel time/ {print $3}')
[ -z "$T" ] && exit 125                       # 没跑出结果：跳过
awk -v t="$T" -v l="$LIMIT_US" 'BEGIN { exit (t > l) ? 1 : 0 }'
```

**说明**：

- good 端用分叉点而不是 v0.34.0：v0.34.0 不是 v0.35.0 的祖先，直接给它，bisect 会先要求测分叉点。用之前先手工确认分叉点确实是快的；
- `benchmark_moe.py` 只测 Triton 这一个 kernel，所以这个脚本查的是「固定 Triton 之后仍然变慢」的情况；换后端造成的差别，用上一步的固定后端对比就能看出来；
- 退出码 125 是 `git bisect run` 约定的「这个提交测不了，跳过」；
- 阈值 `LIMIT_US` 取好、坏两个版本各测几次之后的中间值，并且要离两边的波动都足够远：阈值落在噪声里，bisect 会在某一步判错，最后指向一个无关的提交；
- 只改了 Python 和 Triton 的提交，可以设 `VLLM_USE_PRECOMPILED=1` 再 `pip install -e .`，复用预编译的 C++ / CUDA 扩展，省掉每一步的完整编译；中间有提交改了 `csrc/` 时不能这样省。

### 4. 仓库里还缺的检查

第四章的三个现象（文件里没有 kernel 版本、新路径由旧配置决定、9 个文件读不到）在 v0.35.0 里都没有自动检查。下面三种补法是本文的建议，不是 vLLM 的现行规定，代价不同：

#### 4.1 检查文件名能否被加载器拼出

在 CI 里跑一遍第四章第 6 节那样的脚本，任何 `dtype`、`backend` 字段不在加载器取值范围内的文件都让 PR 失败。它只用 CPU、几秒钟，能拦住那 9 个文件这一类错误；拦不住过期。

#### 4.2 在配置文件里记录 kernel 的指纹，加载时比较

`save_configs` 已经写了 `triton_version`，再写一个 `fused_moe_kernel` 源码的哈希，加载时和当前源码比较，不一致就打一条警告。它能让「过期」第一次被看见，代价是每次改动 kernel（包括格式化）都会让全部三百多个文件同时告警，需要有人判断哪些改动值得重调。

#### 4.3 改 kernel 的 PR 附带 kernel 层的对比

要求改动 `fused_moe_kernel` 的 PR 在若干代表性文件上跑 `benchmark_moe.py`，给出改动前后的耗时，必要时一并重调。PR #46642 就是这样做的（同时改 kernel、默认配置并重调 8 个文件）。代价是 GPU 时间和评审时间，而且只能覆盖作者手上有的卡。

三者可以叠加：第一种挡住确定的错误，第二种让过期可见，第三种决定哪些过期值得花 GPU 时间去修。第三种现在靠作者自觉贴数据，要让机器来判，就是下一章的性能门禁。

## 七、性能门禁

> **怎样让变慢的改动合不进来？[^q5]**

上一章的基准都要人去跑、去看。**性能门禁**是让机器来判：跑一个固定的用例，和存好的数比，差出阈值就让检查失败。

### 1. 门禁要定的五件事

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一道性能门禁从跑用例到放行或拦下
flowchart TB
    A["<b>在固定机型上跑用例</b><br/>• 每次独立启动，丢掉热身<br/>• 取多次或稳态窗口的中位数"] --> B{"有这个机型的基线吗"}
    B -- "没有" --> N["<b>不能当作通过</b><br/>• 先在这个机型上录一条基线"]
    B -- "有" --> C{"和基线差多少"}
    C -- "在阈值内" --> P["通过"]
    C -- "慢出阈值" --> F["<b>不通过</b><br/>• 按第六章第 3 节排查<br/>• 确实值得变慢的，走换基线"]
    C -- "快出阈值" --> U["<b>提示换基线</b><br/>• 不换，以后退回原来的速度也查不出"]
    F --> S["<b>换基线</b><br/>• 改基线文件，单独说明理由<br/>• 由负责这个用例的人签字"]
    U --> S
```

| 要定的事 | 怎样定 | 定错了会怎样 |
|---|---|---|
| 基线存在哪 | 和代码放在同一个仓库里，改动走评审 | 存在外部看板上，某次变慢之后基线跟着变慢，没人批准过 |
| 按什么分开存 | 机型，再加会影响速度的软件环境 | 拿 H100 的数去比 GB200，永远通过 |
| 阈值取多少 | 同一个版本重复跑，看波动有多大，再放宽一些 | 比波动窄，天天误报，最后被关掉；太宽，小退化一次次放过去 |
| 单边还是双边 | 至少拦慢的一边；快的一边要提醒 | 只看慢的一边又不提醒，变快之后再退回来不会报警 |
| 谁能换基线 | 指定负责人，换基线的提交里写原因 | 谁的检查红了谁就改基线，门禁等于没有 |

Table: 一道性能门禁要定的五件事

vLLM v0.35.0 在自己的 CI 里没有这样一道门禁（第六章第 1 节）。下面看两个有的仓库，它们在「阈值怎样写」上走了两条路。

### 2. SGLang：在测试里写死界限

SGLang v1.0.1 的性能测试是普通的单元测试，界限直接写在代码里。其中一个跑的正好是 Mixtral-8x7B、TP=2：

```python title="test/registered/basic_perf/test_moe_throughput.py：Mixtral-8x7B 在两块卡上的吞吐（SGLang v1.0.1，节选）"
register_cuda_ci(est_time=268, stage="nightly", runner_config="2-gpu-large")
...
        check_perf(
            self,
            at_least(
                "output_throughput",
                res["output_throughput"],
                2660,
                amd=2100,
                unit="token/s",
            ),
        )
```

**说明**：

- `at_least` 管吞吐，低于界限就失败；延迟用 `at_most`；只想打印、不判断的用 `reported`；
- AMD 的机器另有一个界限 `amd=2100`；
- 只在 CI 里断言，本地运行只打印：`perf_bench_kit.py` 开头写着「Bounds are tuned per CI runner」，界限是按 CI 那台机器定的，换一台就不成立；
- 这个用例每晚跑一次，不在每个 PR 上跑。所以它拦的不是某个 PR，而是把发现变慢的时间缩短到一天。

它的好处是简单，换界限就是改一行代码，自然经过评审。代价是单边：吞吐从 2700 涨到 3200，再退回 2700，全程都是绿的。

### 3. Megatron-LM：基线文件加 5%

Megatron-LM core_v0.21.0 的功能测试把一次运行的记录存成基线文件，和用例放在一起，每种机型一份。以一个 32 层、隐藏维度 4096 的 GPT 用例 `gpt3_7b_tp1_pp4_memory_speed` 为例：

| 机型 | 基线文件 | 第 6 到 20 步的耗时中位数 | 什么时候跑 |
|---|---|---:|---|
| DGX H100 | `golden_values_dev_dgx_h100.json` | 1.060 秒 | 每个合并请求（`scope: [mr]`） |
| DGX GB200 | `golden_values_dev_dgx_gb200.json` | 0.785 秒 | 每晚 |
| DGX GB300 | `golden_values_dev_dgx_gb300.json` | 0.715 秒 | 每晚 |

Table: 同一个用例在三种机型上的基线（Megatron-LM core_v0.21.0）

界限写在测试脚本里：

```python title="tests/functional_tests/python_test_utils/test_pretraining_regular_pipeline.py：CHECK_THRESHOLDS（core_v0.21.0，节选）"
CHECK_THRESHOLDS = {
    "iteration-time": [common.ApproximateTest(atol=0, rtol=0.05)],
    "mem-allocated-bytes": [common.ApproximateTest(atol=0, rtol=0.05)],
    "mem-max-allocated-bytes": [common.ApproximateTest(atol=0, rtol=0.05)],
```

把 H100 那份基线代进去：

![H100 基线文件里第 6 到 20 步的每步耗时、中位数与上下 5% 的界限](/img/in-post/tuning-configs-and-performance-regression-gate-band.svg)

**说明**：

- **先丢掉热身，再取中位数**：短用例（最后一步不超过 25）只看第 5 到 20 步。第 2 步是 11.01 秒，把它算进平均值，后面慢 5% 根本看不出来；
- **双边**：用的是 `np.isclose`，快出 5% 也不通过。变快的那次就得把基线换掉，以后退回来才查得出；
- **显存也有门禁**：`mem-max-allocated-bytes` 用同样的 5%；
- **5% 是一个统一的数**，不是每个用例各算一个。仓库里另有 `compute_golden_statistics.py`：给它几次运行的结果，它取最大的相对偏差乘 1.5（至少 0.1%），给出建议的容差。

更新基线的做法写在 `tests/README.md`：先从一次 CI 运行里下载新的记录，`--only-failing` 只取没通过的用例，提交时确认只改了自己要更新的那几份。

### 4. 动手：一个最小的门禁

把上面几点合起来，一百行以内就能写出来。阈值用 Megatron 那个脚本的算法，方向上慢了就拦、快了只提醒。脚本在 [`operator-engineering/performance-gate/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-engineering/performance-gate)，同目录的 `demo.sh` 跑出下面的输出：

```python title="perf_gate.py（完整脚本）"
"""一个最小的性能门禁：按机型存基线，阈值由重复运行的波动定，退化时以非零状态退出。

用法：
  python perf_gate.py record baseline.json <机型> <提交> <签字人> <run.json> [<run.json> ...]
  python perf_gate.py check  baseline.json <机型> <run.json> [<run.json> ...]

每个 run.json 是一次独立启动的结果，例如 {"avg_latency": 2.10}，数值越小越好。
"""
import json
import os
import sys
from statistics import median

METRIC = "avg_latency"
FLOOR = 0.02        # 阈值下限：至少容忍 2%
MULTIPLIER = 1.5    # 观察到的最大偏差再放宽 1.5 倍
PASS, REGRESSED, NO_BASELINE = 0, 1, 2


def load_runs(paths):
    values = []
    for path in paths:
        with open(path) as f:
            values.append(json.load(f)[METRIC])
    return values


def read_baselines(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def record(path, device, commit, approved_by, runs):
    """写入一条基线。阈值 = max(下限, 各次运行离中位数的最大相对偏差 × 1.5)。"""
    values = load_runs(runs)
    mid = median(values)
    spread = max(abs(v - mid) / mid for v in values)
    baselines = read_baselines(path)
    baselines[device] = {
        "median": mid,
        "tolerance": round(max(FLOOR, spread * MULTIPLIER), 4),
        "runs": len(values),
        "commit": commit,
        "approved_by": approved_by,
    }
    with open(path, "w") as f:
        json.dump(baselines, f, indent=2, ensure_ascii=False)
    print(f"{device}：中位数 {mid:.3f}，最大偏差 {spread:.2%}，"
          f"阈值 {baselines[device]['tolerance']:.2%}")
    return PASS


def check(path, device, runs):
    base = read_baselines(path).get(device)
    if base is None:
        print(f"没有 {device} 的基线：不能当作通过")
        return NO_BASELINE
    now = median(load_runs(runs))
    change = now / base["median"] - 1
    tol = base["tolerance"]
    line = f"{device}：{base['median']:.3f} → {now:.3f}（{change:+.2%}，阈值 ±{tol:.2%}）"
    if change > tol:
        print(line, "退化：不通过")
        return REGRESSED
    if change < -tol:
        print(line, "通过，但比基线快出阈值：请更新基线")
        return PASS
    print(line, "通过")
    return PASS


if __name__ == "__main__":
    mode, path, device, *rest = sys.argv[1:]
    if mode == "record":
        commit, approved_by, *runs = rest
        sys.exit(record(path, device, commit, approved_by, runs))
    sys.exit(check(path, device, rest))
```

用第六章第 2 节那组示意数据跑一遍（基准 5 次、候选 A 和 B 各 5 次），再加一组变快的和一个没有基线的机型：

```text title="perf_gate.py 的输出（Python 3.9.6，CPU；输入是示意数据，不是实测）"
$ perf_gate.py record baseline.json H100 abc1234 alice base1.json base2.json base3.json base4.json base5.json
H100：中位数 2.100，最大偏差 0.95%，阈值 2.00%
退出码 0
$ perf_gate.py check baseline.json H100 a1.json a2.json a3.json a4.json a5.json
H100：2.100 → 2.200（+4.76%，阈值 ±2.00%） 退化：不通过
退出码 1
$ perf_gate.py check baseline.json H100 b1.json b2.json b3.json b4.json b5.json
H100：2.100 → 2.120（+0.95%，阈值 ±2.00%） 通过
退出码 0
$ perf_gate.py check baseline.json H100 fast1.json fast2.json fast3.json
H100：2.100 → 2.000（-4.76%，阈值 ±2.00%） 通过，但比基线快出阈值：请更新基线
退出码 0
$ perf_gate.py check baseline.json H200 b1.json
没有 H200 的基线：不能当作通过
退出码 2
```

**说明**：

- 基准 5 次的中位数是 2.10，离得最远的 2.12 和 2.08 差 0.95%，乘 1.5 是 1.43%，低于下限，所以阈值取 2%。下限是为了防止碰巧几次很接近，阈值窄到天天误报；
- 候选 A 慢 4.76%，退出码 1，CI 就此失败；候选 B 慢 0.95%，在阈值内；
- 没有基线时返回 2，不是 0。新机型第一次上 CI 时，「没有基线」要让人看见，而不是悄悄变绿，这和缺调优文件只打一条警告正好相反；
- `commit` 和 `approved_by` 两项不参与计算，是给以后查「这个数是谁、在哪个版本上定的」用的。

### 5. 接到自己的 CI

以本文的 Mixtral、TP=2、固定 Triton 为例：

1. **选用例**：kernel 层用 `benchmark_moe.py` 不加 `--tune`，只跑键 8 和键 256，对应 decode 和 prefill（第二章第 4 节）；引擎层用 `vllm bench latency --output-json`，它写出的 `avg_latency` 就是上面脚本要的字段；
2. **固定环境**：固定一台机器、一种卡，机器上不跑别的任务；`--moe-backend triton` 写死，免得默认后端一换，门禁测的就不是原来那个 kernel；
3. **录基线**：在当前主干上独立启动至少 5 次，`record` 写入，提交进仓库；
4. **分两档跑**：kernel 层几分钟，改了 `fused_moe/` 的 PR 就跑；引擎层每晚跑；
5. **失败之后**：先原样重跑一次，仍然失败再按第六章第 3 节排查。确认值得变慢的（例如修了一个错误），单独提一次换基线的提交，写明原因，由负责人批准。

门禁只看得见它跑的那几个用例。没进用例的形状、卡型和量化方式变慢了，仍然只能靠第六章的办法发现。

## 八、本文小结

1. **调优配置怎样被查到**：vLLM v0.35.0 里，走 Triton 的 fused MoE 用（E, N, GPU 型号, 量化方式, 块形状）拼出文件名，在 `VLLM_TUNED_CONFIG_FOLDER` 和包内 `configs/` 里依次找；JSON 的键是 batch 大小，值是六个 Triton 编译期常量，运行时取离 M 最近的键。文件名里没有隐藏维度、top-k 和 kernel 版本。
2. **找不到时**：用 `get_default_config` 按 M、E 的阈值算出分块，结果正确，可能更慢，只打一条 `warning_once`。
3. **生成的代价**：`benchmark_moe.py --tune` 对 18 个 batch 大小各测 1920 个组合，共 34560 次测量，每个组合只比 20 次重放的平均值；一个文件只覆盖一种（模型形状 × 卡 × 量化方式），必须在目标卡上跑。分块参数决定程序块数、补齐的空行和共享内存占用：Mixtral 在 M = 16 时是 1120 个程序块、每块四分之一是真 token、每块约 144 KiB 共享内存。
4. **生命周期**：配置文件里没有 kernel 的版本，kernel 改了旧配置照样加载。Mixtral 在 H100 上的文件自 2024-03-14 未变，其间 `fused_moe_kernel` 被改了 35 次。kernel 新加一条路径时，旧配置可能把它关掉，也可能把它打开；还有 9 个文件的名字加载器永远拼不出来。
5. **四种选择策略**：静态优先级表和按形状的规则没有启动开销，前者的判断会过期，改一行就给所有部署换一个 kernel，后者和 kernel 一起演进；离线调优表零开销、可分发，但覆盖靠人工、过期没人知道；在线 autotune 把软件版本甚至 kernel 源码哈希放进缓存键，过期能被正确识别，代价是测量时间和请求路径上的尖刺风险。
6. **回归体系**：vLLM 仓库里有 kernel 层和引擎层的基准（都要手动运行），CI 只检查 MoE 的数值和 JIT 尖刺，比较脚本只给比值不判失败。先用标准误排除噪声，再按「后端 → 调优文件命中 → kernel 层对比 → 换配置复原」逐层定位，最后用 `git log -- <文件>`、`git log -L` 缩小提交范围，缩不下来再 `git bisect run`。

7. **性能门禁**：基线放进仓库、按机型分开，阈值由重复运行的波动定，慢出阈值就失败，换基线要有人签字。SGLang 在测试里写死单边界限，每晚跑；Megatron-LM 存基线文件，取稳态窗口的中位数，上下 5% 都不通过。

调优配置是 kernel 的一部分，却和 kernel 分开存放、分开演进，加载时不会有任何报错。所以「不变慢」只能靠门禁和回归体系保证。

**落地顺序**：

1. 每类卡上线前，先看启动日志里 `moe` 一行是哪个后端；是 Triton 的，再 `grep "Using default MoE config"` 启动日志，确认每个 MoE 模型都读到了为这块卡调的文件；
2. 缺文件就按第三章第 6 节补：基线、调优、kernel 层验证、引擎层验证，先用 `VLLM_TUNED_CONFIG_FOLDER` 上线，再提交上游；
3. 升级 vLLM 前后，各跑几遍覆盖主力模型的 latency 用例，用均值差和标准误判断是不是退化；
4. 确认退化后，先看日志和 git 历史（后端、配置文件、kernel 函数体），再上 kernel 层对比和 bisect；
5. 主力模型的用例稳定之后，给它录基线，接进 CI 当门禁。

## 九、自测

1. Mixtral-8x7B 用 TP=4 跑在 H100 SXM 上，bf16 权重，加了 `--moe-backend triton`。vLLM v0.35.0 会去找哪个调优文件名？

   <details markdown="1"><summary>答案</summary>
   `E=8,N=3584,device_name=NVIDIA_H100_80GB_HBM3.json`。E 是 `w2.shape[0]` = 8；N 是 `w2.shape[2]`，中间维度 14336 按 TP=4 切成 3584；bf16 时 `_get_config_dtype_str` 返回空，文件名里不写 `dtype`；不是块量化，不写 `block_shape`。不加这个参数时默认后端是 FlashInfer，一个调优文件都不找。这个文件在 v0.35.0 的 `configs/` 里存在。
   </details>

2. 上题的文件找到了，一次调用的 batch 里有 40 个 token。用的是哪个键的配置？如果是 5000 个 token 呢？

   <details markdown="1"><summary>答案</summary>
   键是 1、2、4、8、16、24、32、48、64、…、4096。M = 40 离 32 和 48 都是 8，`min` 取先遇到的 32。M = 5000 超过最大的键，取 4096。
   </details>

3. 一个文件名是 `E=128,N=8960,device_name=NVIDIA_H100_80GB_HBM3,dtype=bf16.json` 的调优文件，在 v0.35.0 里什么时候会被读到？

   <details markdown="1"><summary>答案</summary>
   永远不会。bf16 模型的 dtype 字符串由 `_get_config_dtype_str` 给出，它对 bf16 返回空，加载器找的是不带 `dtype` 的 `E=128,N=8960,device_name=NVIDIA_H100_80GB_HBM3.json`。那个文件不存在，于是打警告、用默认配置。
   </details>

4. 有人在 2026-07 修改了 `fused_moe_kernel` 的累加方式，没有动任何配置文件。部署了这个版本、固定用 Triton 后端之后，Mixtral 在 H100 上加载调优文件时会看到什么警告？

   <details markdown="1"><summary>答案</summary>
   什么警告都没有。文件名照样拼得出来，`get_moe_configs` 只打一条 info 级别的「Using configuration from …」。配置文件里没有 kernel 版本字段，`triton_version`（如果有）在加载时被丢掉，不做任何比较。旧配置在新 kernel 上是否仍然最优，只能重新跑 `benchmark_moe.py` 才知道。
   </details>

5. Triton 的 autotune 磁盘缓存和 vLLM 的 fused MoE 调优文件，在 kernel 源码改了一行之后分别会怎样？为什么两者的设计不同？

   <details markdown="1"><summary>答案</summary>
   Triton 的磁盘缓存键里有 kernel 源码的哈希（`fn.cache_key`），源码一改，键就变了，查不到旧结果，第一次调用时重新测量。vLLM 的调优文件以（E, N, GPU 型号, 量化方式, 块形状）为键，不含 kernel 信息，旧值照常加载。在线 autotune 在部署机器上随时能重测，所以可以让结果频繁失效；离线调优表要随仓库分发、调一次要几万次测量，如果每次改 kernel 都让它失效，就没有人能负担全部重调。
   </details>

6. vLLM v0.35.0 的 CI 在一个 PR 只修改了 `configs/` 下某个 JSON 时会跑哪些与 MoE 有关的检查？这些检查能发现「新配置让 kernel 慢了一倍」吗？

   <details markdown="1"><summary>答案</summary>
   `MoE Kernels` 的触发目录包括 `vllm/model_executor/layers/fused_moe/`，所以会跑 MoE 的 kernel 测试。它们比较的是数值，不测耗时，发现不了变慢。引擎层的性能基准（`.buildkite/performance-benchmarks/`）需要手动触发，比较脚本也只给比值、不判失败。
   </details>

7. Mixtral（E=8，top-2）在 H100 SXM、TP=2 上一步 decode 有 32 个请求，查到键 32 的配置（`BLOCK_SIZE_M` = 16，`BLOCK_SIZE_N` = 128）。第一个 GEMM 的网格有多少个程序块？如果路由均匀，每个程序块的 16 行里有几行是真 token？

   <details markdown="1"><summary>答案</summary>
   `sorted_token_ids` 长 32 × 2 + 8 × 15 = 184，网格 cdiv(184, 16) × cdiv(14336, 128) = 12 × 112 = 1344 个程序块。64 行均匀分到 8 个专家，每个专家 8 行，补齐到 16：每块 8 行真 token，有效一半；8 个行块有活，后 4 个行块（448 个程序块）一进来就返回。
   </details>

8. 升级前后各跑 5 次 latency 用例：升级前均值 2.10 秒、标准误 0.007 秒；升级后均值 2.13 秒、标准误 0.020 秒。比值是多少？能说退化了吗？

   <details markdown="1"><summary>答案</summary>
   比值 2.10 ÷ 2.13 ≈ 0.986。合并标准误 $$\sqrt{0.007^2 + 0.020^2} \approx 0.021$$ 秒，均值差 0.03 秒约 1.4 倍，和噪声分不开，不能下结论。升级后的标准误明显变大，先查波动从哪来（例如同机有别的负载），再加大 `--num-iters` 重测。
   </details>

9. 一个用例的耗时基线是 1.060 秒，门禁是上下 5%。某个 PR 之后变成 0.98 秒，Megatron-LM 的检查会怎样？如果直接放行、不换基线，下个月退回 1.06 秒时会怎样？

   <details markdown="1"><summary>答案</summary>
   0.98 ÷ 1.060 ≈ 0.925，快出 7.5%，`np.isclose` 是双边比较，不通过，要更新基线。如果放行而不换基线，退回 1.06 秒时和旧基线一样，检查是绿的，8% 的退化没有人知道。
   </details>

[^q0]: 结果仍然正确，性能可能变差，几乎没有人会注意到。`get_config_file_name` 用 `get_device_name()` 拼出的文件名在 `VLLM_TUNED_CONFIG_FOLDER` 和包内 `configs/` 里都找不到时，`get_moe_configs` 打一条「Using default MoE config. Performance might be sub-optimal! Config file not found at …」的 `warning_once`（每台机器本地编号为 0 的进程打一次），返回空；`try_get_optimal_moe_config` 改用 `get_default_config` 按 M 和 E 的阈值算分块。没有指标、没有异常，JIT 监视器也不管这件事。发现靠读启动日志，或在这块卡上跑基准与别的卡对比；修复是在这块卡上跑 `benchmark_moe.py --tune`，把结果放进 `VLLM_TUNED_CONFIG_FOLDER` 或提交上游。H200 家族是例外：名字里有 `H200` 一段的型号统一读 `NVIDIA_H200` 的文件。详见[第二章](#二一次-moe-调用怎样拿到分块参数)和[第四章](#四调优配置的生命周期)。

[^q1]: 旧配置照样被加载，不报错也不告警。配置文件的名字和内容里都没有 kernel 的版本，唯一的版本信息 `triton_version` 只在 94 个文件里有，而且加载时被 `pop` 丢掉，不做比较。Mixtral 在 H100 上的文件自 2024-03-14 未变，其间 `fused_moe_kernel` 被 35 个提交改过；2026-06 加入的 swap-AB 由分块参数决定是否打开，旧文件的值可能永远关掉新路径（`E=256,N=128` 的 H100 块量化 FP8 文件 18 个键都不满足条件），也可能把没测过的路径打开；2026-10 加入的 TMA 路径则对没写 `USE_TMA` 的旧文件一律打开。是否仍然最优只有重跑 `benchmark_moe.py` 才知道。详见[第四章](#四调优配置的生命周期)。

[^q2]: 在目标卡上对 18 个 batch 大小各测一遍搜索空间：CUDA 上是 5 × 4 × 3 × 2 × 4 × 4 = 1920 个组合，共 34560 次测量；每次测量先调用一次（没编译过的组合要 JIT 编译），再录一个 10 次调用的 CUDA Graph、热身 5 次、计时重放 20 次。并行度上限是 18 块 GPU（一个 batch 大小一个任务）。一个文件只覆盖一组（E, N, GPU 型号, 量化方式, 块形状），每个新型号要为每个模型形状、每种并行切法和量化方式各调一次；输入是随机的，专家负载接近均匀；每个组合只比一轮平均值，差距在噪声以内的组合谁被选中看运气，所以评审新配置要用不加 `--tune` 的模式前后对比。详见[第三章](#三调优配置怎样生成)。

[^q3]: 静态优先级表与按形状的规则都没有启动和测量开销，可解释性高；前者把性能判断写死在列表和注释里，硬件或下层库变了不会过期提示，后者的阈值不可能处处最优，但和 kernel 在同一个 PR 里演进。离线调优表运行时只多一次查找、可随仓库分发，代价是覆盖靠人工（形状 × 型号 × 量化方式）、键之间只能取最近值，而且过期不可见。在线 autotune 在部署机器上按真实形状测，把软件版本乃至 kernel 源码哈希放进缓存键，过期能被正确识别，代价是启动或首个请求上的测量时间、测量噪声，以及预热后遇到新形状时的延迟尖刺。详见[第五章](#五四种选择策略的代价)。

[^q4]: 拦不住。CI 里与 MoE 相关的是 `MoE Kernels`（改了 `fused_moe/` 包括 `configs/` 就触发，但只比数值）和 JIT 监视器的端到端测试（只抓预热后的编译与 autotune）。性能基准分 kernel 层（`benchmark_moe.py`、`benchmark_moe_defaults.py`）和引擎层（`.buildkite/performance-benchmarks/`，含 Mixtral-8x7B TP=2 的 latency 与 throughput 用例），都要手动运行；`compare-json-results.py` 只输出比值和颜色，不以失败退出。发现变慢靠人看结果，判断前先用均值差和标准误排除噪声；其中 latency、throughput 用例没有固定后端，v0.35.0 在 H100 上测的是 FlashInfer，不是读调优文件的 Triton。定位按「后端 → 调优文件命中 → kernel 层对比 → 用 `VLLM_TUNED_CONFIG_FOLDER` 换配置复原」逐层进行，再用 `git log -- <配置文件>`、`git log -L ':^def fused_moe_kernel(:…'` 缩小提交范围，必要时 `git bisect run`。详见[第六章](#六性能回归体系)。

[^q5]: 给主力用例设一道性能门禁：在固定机型上跑，和仓库里存的基线比，慢出阈值就让检查失败。要定五件事：基线和代码放在一起、改动走评审；按机型分开存；阈值由同一版本重复运行的波动定，再放宽一些；至少拦慢的一边，快出阈值时提醒换基线；换基线要写原因、由负责人签字。SGLang v1.0.1 在测试里写死界限，例如 Mixtral-8x7B、两块卡的输出吞吐不低于 2660 token/s，单边、每晚跑；Megatron-LM core_v0.21.0 按机型存基线文件，取第 5 到 20 步耗时的中位数，上下 5% 都不通过。vLLM v0.35.0 自己的 CI 里没有这样的检查。门禁只管得到它跑的用例。详见[第七章](#七性能门禁)。
