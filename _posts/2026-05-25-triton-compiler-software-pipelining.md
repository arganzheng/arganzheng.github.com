---
layout: post
series: ml-compilers
title: "ML 编译器内部（09）：Triton 编译器（五）——软件流水：让下一块的 load 和这一块的 dot 重叠"
subtitle: "The Triton Compiler V: Software Pipelining"
tags: [Compiler, MLIR, Triton, GPU, CUDA, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-25
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Triton v3.8.0（2026-08-28）发布于本文日期之后。

到[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)为止，matmul kernel 的 layout 已经定好，Tensor Core 也喂得进去，但 K 方向的循环还是朴素的：每次迭代先等 A、B 两块从 global memory 到达，再算 `dot`，再发下一次 load。global memory 的一次访问要几百个时钟，一条 `mma` 只要十几个时钟，Tensor Core 大部分时间在等数据。

解法是**软件流水**：算第 i 块的时候，第 i+1、i+2 块已经在路上。在 Triton 里写一个 `num_stages=3` 就有了，源码一行都不用改；怎样选这个值，[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)从用户的角度讲过。编译器要做的是把一个 `scf.for` 改写成带提前发送、多个缓冲和显式等待的循环。

贯穿本文的核心问题是：

> **`num_stages=3` 的 matmul 循环流水化之后，循环开始前先发几次 load？循环体里的 `async_wait` 等的是哪一批？shared memory 里有几个缓冲，为什么不是 3 个？[^q0]**

## 一、总览

本文按**一次改写的先后**组织：先看不流水慢在哪、提前发 load 要付什么代价；再看编译器怎样排出一张「谁先做、谁后做」的表，怎样照着表改写循环；然后对着编译出来的 IR 读一遍；最后看哪些循环排不了。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：本篇主线：先看提前发 load 的好处和代价，再排一张调度表、照表改写循环，对着 IR 核对，最后看哪些循环流水不了
flowchart TB
    C2["<b>为什么要流水，代价是什么（第二章）</b><br/>• 不流水：load 和 dot 轮流等<br/>• 提前发 load，数据就要有地方放：多缓冲<br/>• cp.async 发完就走，按组等待"]
    subgraph GP["编译器怎样改写：先定时间，再定空间（第三、四章）"]
        direction TB
        C3["<b>排出一张调度表（第三章）</b><br/>• AssignLatencies：每个 load 提前 2 个迭代<br/>• ScheduleLoops：load 在 stage 0，dot 在 stage 2<br/>• 同一轮里先算 dot，后发 load"]
        C4["<b>按表改写循环（第四章）</b><br/>• LowerLoops：缓冲数 = stage 差 = 2<br/>• PipelineExpander：循环前先发 2 次 load<br/>• Prefetch：K = 32 拆成两个 16"]
        C3 -->|"有了 stage，才知道要几个缓冲"| C4
    end
    subgraph GR["改写的结果，和它的边界（第五、六章）"]
        direction TB
        C5["<b>对着 IR 读一遍（第五章）</b><br/>• async_wait 的 num = 2：最新 2 组可以还在路上<br/>• 先读完缓冲 0，再往里写迭代 2<br/>• num_stages 从 1 到 4，缓冲是 0、1、2、3 个"]
        C6["<b>哪些循环流水不了（第六章）</b><br/>• 外层循环、含 barrier 或 print 的循环不做<br/>• 每线程不到 4 字节的 load 不参与<br/>• 间接寻址要平分提前量"]
        C5 -->|"换一个循环，这些数还成立吗"| C6
    end
    C2 -->|"提前几个迭代、谁先谁后，要先定下来"| C3
    C4 -->|"几步合起来的产物"| C5
    classDef gp fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef gr fill:#e8f5e9,stroke:#2e7d32,color:#222;
    classDef other fill:#fff3e0,stroke:#ef6c00,color:#222;
    class C3,C4 gp;
    class C5,C6 gr;
    class C2 other;
```

**说明**：

- **为什么要流水，代价是什么**：用 4 次迭代的时间表看提前 0、1、2、3 个迭代各要多久，并定义 stage、prologue、多缓冲和 commit group（[第二章](#二为什么要流水代价是什么)）。
- **排出一张调度表**：循环体里每个 op 落在哪个 stage、同一轮里谁先执行（[第三章](#三排出一张调度表)）。
- **按表改写循环**：一条 load 拆成四个 op，缓冲下标轮转，展开成 prologue 加循环体（[第四章](#四按表改写循环)）。
- **对着 IR 读一遍**：`num_stages = 3` 编译出来的 TTGIR，分三段读；核心问题在这里回答（[第五章](#五对着-ir-读一遍)）。
- **哪些循环流水不了**：循环、load、间接寻址三方面的限制（[第六章](#六哪些循环流水不了)）。

全文用同一个例子：`[128, 128]` 的 bf16 tile，`BLOCK_K = 32`，K = 128，K 循环正好 4 次迭代；目标 `cuda:80`，`num_warps = 4`，`num_stages = 3`。一直跟着的是 **A 的缓冲 0**，它一共装过两块数据：

| 时刻 | 缓冲 0 里是谁 | 发生了什么 | 在哪一章 |
|---|---|---|---|
| 循环开始前 | 迭代 0 的 A[:, 0:32] | 发出拷贝，还在路上 | 二、四 |
| 循环开始前，等待之后 | 迭代 0，已到齐 | 前一半 K[0:16] 读进寄存器 | 四、五 |
| k = 0 这一轮，前半 | 迭代 0 | 后一半 K[16:32] 读进寄存器，缓冲空出来 | 五 |
| k = 0 这一轮，后半 | 迭代 2 的 A[:, 64:96] | 新的拷贝写进来 | 四、五 |
| k = 64 这一轮 | 迭代 2 | 剩下的一半读完，之后不再装新数据 | 五 |

Table: 缓冲 0 在 4 次迭代里依次装着谁

所有图里，迭代 0、1、2、3 依次用橙、蓝、绿、紫四种颜色。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 为什么要流水，代价是什么 | 不流水的时间表<br/>提前 1、2、3 个迭代<br/>stage、prologue、epilogue<br/>`cp.async` 与 commit group<br/>四个 pass 的分工 |
| 三 | 排出一张调度表 | `AssignLatencies` 的公式<br/>stage 怎么算<br/>cluster 与同一轮里的先后<br/>地址递增为什么在 stage 1 |
| 四 | 按表改写循环 | 缓冲数等于 stage 差<br/>load 拆成四个 op<br/>缓冲下标轮转<br/>展开成 prologue 与循环体<br/>`Prefetch` |
| 五 | 对着 IR 读一遍 | 时间线<br/>prologue、循环体、收尾三段 IR<br/>15 个 iter_args<br/>`num_stages` 从 1 到 4<br/>用 Python 核对 |
| 六 | 哪些循环流水不了 | 循环的条件<br/>load 的条件<br/>间接寻址 |
| 七 | 本文小结 |  |
| 八 | 自测 | 4 道题 |

Table: 本文的章节安排

源码：`lib/Dialect/TritonGPU/Transforms/Pipeliner/`（`AssignLatencies.cpp`、`ScheduleLoops.cpp`、`LowerLoops.cpp`、`PipelineExpander.cpp`、`SoftwarePipeliner.cpp`、`PipeliningUtility.cpp`、`WGMMAPipeline.cpp`）、`include/triton/Dialect/TritonGPU/Transforms/Schedule.h`、`lib/Dialect/TritonGPU/Transforms/Prefetch.cpp` 与 `ReorderInstructions.cpp`。文中的 IR 和计数，是在 Linux CPU 机器上用 Triton v3.8.0 编译得到的，不需要 GPU；时间表里的格数是示意，不是实测。

## 二、为什么要流水，代价是什么

### 1. 不流水，时间花在哪

```python title="K 循环的源码"
for start in range(0, K, BK):          # K = 128，BK = 32，4 次迭代
    acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc)
    a_ptrs += BK
    b_ptrs += BK * stride_bk
```

照字面执行，每次迭代是「发 load → 等数据到 → 算 `dot`」。设一次迭代里 load 占 4 格时间、`dot` 占 2 格：一次迭代 6 格，4 次 24 格，其中 Tensor Core 只忙了 8 格。剩下的 16 格它在等，而等的时候 global memory 的带宽也只用来搬一块数据。

### 2. 提前发 load，要付什么代价

#### 2.1 提前几个迭代才够

第 i 块的 load 不必等到第 i 次迭代才发。把它提前若干个迭代发出去，数据在路上的时候，Tensor Core 在算前面的块：

![提前 0、1、2、3 个迭代发 load 的时间表](/img/in-post/triton-compiler-software-pipelining-time-grid.svg)

提前多少才够，看一条不等式：

$$
\text{提前的迭代数} \times \text{一次 dot 的时间} \ge \text{一次 load 的时间}
$$

代入 load 4 格、`dot` 2 格：

- 提前 1 个迭代：1 × 2 < 4，每次还要等 2 格，一共 18 格；
- 提前 2 个迭代：2 × 2 = 4，除了最开始的 4 格，后面不用再等，一共 12 格；
- 提前 3 个迭代：还是 12 格。Tensor Core 已经排满，再提前也没有用。

#### 2.2 代价是缓冲

数据提前到了，`dot` 还没轮到它，就要有地方放。放在 shared memory 里，一批数据占一个**缓冲**；同时有几批没用完，就要几个缓冲，这叫**多缓冲**（multi-buffering）。

本例 A 的一块是 128 × 32 × 2 字节 = 8 KB，B 的一块也是 8 KB。提前 2 个迭代要 2 份，共 32 KB；提前 3 个迭代要 3 份，共 48 KB，而时间没有变短。`num_stages` 不是越大越好，原因就在这里。

#### 2.3 stage、prologue、epilogue

三个名字，都可以在上面「提前 2 个迭代」的那一格里找到：

- **stage**：把一次迭代的工作按时间切成几段，每一段叫一个 stage。提前 2 个迭代时，一次迭代要跨过 3 轮：第 1 轮发 load（stage 0），第 2 轮数据在路上（stage 1），第 3 轮算 `dot`（stage 2）。`num_stages = 3` 说的就是切成 3 段。
- **prologue**：循环开始之前先做的那一段。第一次 `dot` 要用迭代 0 的数据，第二次要用迭代 1 的，所以两次 load 要先发出去。
- **epilogue**：循环快结束时补完剩余 stage 的那一段。Triton 默认不单独生成它，后面会看到它怎样折进循环里。

把循环体切成 S 个 stage，让第 i 次迭代的 stage s 和第 i+1 次的 stage s−1 在同一轮里执行，编译器教科书里叫 **modulo scheduling**。CPU 编译器用它填满多条流水线，这里用它盖住访存延迟。

### 3. `cp.async`：发出就走，按组等待

提前发 load，前提是有一种「发完不等」的 load。普通的 `ld.global` 把结果写进寄存器，提前发就要让寄存器占着好几个迭代。Ampere 起有了 **`cp.async`**：把数据从 global memory 直接拷进 shared memory，不经过寄存器，线程发完就能去做别的。

什么时候数据到齐，靠**分组**来问：

- `cp.async.commit_group`：把这个线程到目前为止发出、还没归组的拷贝打成一组；
- `cp.async.wait_group N`：等到**最多还有 N 组没完成**为止。组按提交的先后排，所以它等的是最老的那些组，最新的 N 组可以还在路上。

每次迭代 A、B 各提交一组。假如已经按 A0、B0、A1、B1 的次序提交了 4 组，执行 `wait_group 2` 返回之后，A0、B0 一定到齐了，A1、B1 不保证。

TTGIR 里对应的 op 是 `ttg.async_copy_global_to_local`、`ttg.async_commit_group` 和 `ttg.async_wait {num = N}`。

### 4. 四个 pass 各做一个决定

Triton 把改写拆成几步，每一步只做一个决定。`make_ttgir` 里依次是 `add_assign_latencies`、`add_schedule_loops`、`add_pipeline`，最后一个内部再分 `LowerLoops` 与 `PipelineExpander`；sm_80 上后面还有一步 `add_prefetch`：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：软件流水的四个 pass，以及它们之后的 Prefetch：每一步决定什么、留下什么
flowchart TB
    L["<b>AssignLatencies</b><br/>• 决定：哪些 load 值得流水、提前几个迭代<br/>• 输出：op 上的 tt.latency 属性"]
    S["<b>ScheduleLoops</b><br/>• 决定：每个 op 属于哪个 stage、同一轮里的顺序（cluster）<br/>• 输出：op 上的 loop.stage / loop.cluster 属性"]
    LL["<b>LowerLoops</b><br/>• 决定：load 变成什么，要几个缓冲、在哪里等<br/>• 输出：缓冲、异步拷贝、等待、local_load、下标的 iter_args"]
    E["<b>PipelineExpander</b><br/>• 不做决定，按 stage 机械展开<br/>• 输出：prologue 和新的 scf.for"]
    P["<b>Prefetch</b><br/>• 决定：把 shared memory 到寄存器的 local_load 提前半块<br/>• 输出：每轮两条 tt.dot"]
    L -->|"提前量"| S
    S -->|"stage 与先后"| LL
    LL -->|"带 stage 的异步 op"| E
    E -->|"流水化的循环"| P
```

每一步的结果都写成 IR 上的属性或 op，可以单独测试、单独替换。给单个 load 挂上 `tt.latency` 就跳过第一步的自动分配；`ScheduleLoops` 也给别的硬件路径用。

## 三、排出一张调度表

### 1. 先看排好的表

`AssignLatencies` 和 `ScheduleLoops` 跑完，循环体里的每个 op 都有了归属。本例一共七个 op：

| op | 提前几个迭代 | 到 yield 的距离 | stage | 同一轮里第几个做 |
|---|---|---|---|---|
| `tt.load`（A） | 2 | 2 | 0 | 最后（cluster 3） |
| `tt.load`（B） | 2 | 2 | 0 | 最后（cluster 3） |
| `ttg.convert_layout`（A） | 无 | 0 | 2 | 最先（cluster 0） |
| `ttg.convert_layout`（B） | 无 | 0 | 2 | 最先（cluster 0） |
| `tt.dot` | 无 | 0 | 2 | 最先（cluster 0） |
| `tt.addptr` ×2（指针递增） | 无 | 不计算 | 1 | 在 load 之前（cluster 2） |

Table: matmul K 循环的调度表，`num_stages = 3`

这一章剩下的内容，就是这张表的每一列怎么算出来。

### 2. 第一列：AssignLatencies 决定提前几个迭代

本例的结论是每个 load 提前 2 个迭代，也就是 `num_stages − 1`。源码是一行公式：

```cpp title="lib/Dialect/TritonGPU/Transforms/Pipeliner/AssignLatencies.cpp：AssignLoadLatencies::run"
    // Calculate the stage distance between applicable loads.
    int maxIndirectionLevel = 0;
    for (auto &[loadOp, info] : loadOpToIndLevel)
      maxIndirectionLevel = std::max(maxIndirectionLevel, info.first);
    unsigned loadLatency = (numStages - 1) / (maxIndirectionLevel + 1);

    for (auto [loadOp, dist] : loadOpToIndLevel) {
      opLatency[loadOp] = loadLatency;
    }
```

`loadOpToIndLevel` 是一张表，记着哪些 load 值得流水，以及每个 load 的**间接层级**。它从 `dot` 出发，沿 A、B 两个操作数往回找（累加器那一路不找），遇到的第一个 load 是层级 0；如果这个 load 的地址又来自另一个 load，那一个是层级 1。

本例 A、B 的 load 地址都不来自别的 load，最大层级是 0，所以 `(3 − 1) / (0 + 1) = 2`。有一层间接寻址时要除以 2，留到[第六章](#六哪些循环流水不了)。

这里可以读出 `num_stages` 的含义：**一次迭代从发 load 到算 `dot`，最多跨 `num_stages − 1` 个迭代**，有几层 load 就由几层来分。

> [!NOTE] 从源码里改提前量的两种方式
> - `tl.range(…, num_stages=N)` 写在循环上，在 `scf.for` 上留下 `tt.num_stages` 属性。它除了改 N，还改了范围：编译选项里的 `num_stages` 只流水喂给 `dot` 的 load，写在循环上则会尝试循环里的大多数 load，没有 `dot` 的循环也可以流水。
> - IR 里的 op 带 `tt.latency` 属性时，`AssignLatencies` 直接用这个值，不再自动计算。写 `.mlir` 测试时常用。

### 3. 第二、三列：stage 怎么算

`ScheduleLoops` 把「提前几个迭代」换算成 stage，分两步：

1. 对每个 op 求**到 yield 的距离**：从它出发，沿使用者一路走到循环末尾，把沿途的提前量加起来，取最长的一条；
2. stage = 最大距离 − 自己的距离。离循环末尾越远，做得越早。

```cpp title="lib/Dialect/TritonGPU/Transforms/Pipeliner/ScheduleLoops.cpp：scheduleKeyOps"
    // If an op has no users (maxDist == -1) but has latency, we include its
    // latency otherwise it contributes 0 to the distance.
    int d = lat + (maxDist < 0 ? 0 : maxDist);
    distance[op] = d;
    // ...
    if (dist >= 0)
      opToStage[op] = maxDistance - dist;
```

代入本例，从后往前算：

- `dot` 只被 yield 使用，自己没有提前量，距离 0；
- `convert_layout` 只喂 `dot`，距离 0 + 0 = 0；
- load 自己的提前量是 2，后面是 `convert_layout`，距离 2 + 0 = 2；
- 最大距离 2，所以 load 的 stage 是 2 − 2 = 0，`convert_layout` 和 `dot` 是 2 − 0 = 2。

没有 op 的距离是 1，stage 1 暂时是空的：那一轮 load 在路上，什么都不用做。

### 4. 第四列：同一轮里谁先执行

一轮循环里，三个 stage 都有活干，但属于不同的迭代：第 i 次迭代的 stage 2、第 i+1 次的 stage 1、第 i+2 次的 stage 0。它们之间谁先谁后，由 **cluster** 决定。cluster 是同一轮之内的分组，编号小的先执行。

`scheduleKeyOps` 按 stage 从高到低建 cluster，于是**每一轮先算 `dot`，后发 load**。这个顺序让缓冲可以少一个：`dot` 先把缓冲 0 里迭代 0 的数据读走，紧接着的 load 就能把迭代 2 写进同一个缓冲。反过来先发 load，迭代 2 就得另找一个缓冲。

### 5. 地址递增为什么在 stage 1

表里还剩两条 `tt.addptr`。它们不在任何 load 的下游，上面的公式算不到它们，由另一步 `scheduleDistanceOneDependencies` 来放。

load 要用的地址，是上一次迭代的 `addptr` 算出来的。这种「这次用上一次的结果」叫**距离为 1 的依赖**。规则是：load 在 stage s，它依赖的 `addptr` 放进 stage s + 1，同时排到 load 前面的一个新 cluster 里。

代入 k = 0 这一轮：

- 这一轮要发迭代 2 的 load（stage 0），需要迭代 2 的地址；
- 迭代 2 的地址 = 迭代 1 的地址 + 32，由迭代 1 的 `addptr` 算出；
- 迭代 1 的 stage 1 正好也在这一轮执行，cluster 2 又在 cluster 3 之前，所以先算地址、后发 load。

如果把 `addptr` 也放在 stage 0，迭代 1 的那条在上一轮就做完了，新地址要多占一轮寄存器。

> [!NOTE] 剩下的 op 放在哪
> - 既不在 load 下游、也不是距离 1 依赖的 op，由 `scheduleRemainingToLastStage` 放进最后一个 stage。
> - 循环里的 `scf.if` 会被挪进排在最末尾的 epilogue cluster，前提是没有已排好的 op 依赖它。
> - 整张表在内存里是 `CoarseSchedule`（`Schedule.h`），用 `insert`、`splitClusterBefore`、`isOpBefore` 等方法操作；写回 IR 就是每个 op 上的 `loop.stage`、`loop.cluster` 两个属性，用 `triton-opt --tritongpu-schedule-loops` 可以直接看到。

## 四、按表改写循环

### 1. 缓冲数等于 stage 差

数据从 load 发出的那一轮起占着缓冲，到 `dot` 读走的那一轮才空出来。load 在 stage 0、`dot` 在 stage 2，中间隔两轮，所以同一时刻最多有 2 批数据占着缓冲：

$$
\text{缓冲数} = \text{使用者的 stage} - \text{load 的 stage} = 2 - 0 = 2
$$

不是 3：`num_stages` 数的是一次迭代切成几段，缓冲数是首尾两段的差。

`LowerLoops` 据此在循环外分配 shared memory，类型是 `!ttg.memdesc<2x128x32xbf16, …>`。原来的一块是 `128x32`，多出来的第一维就是缓冲下标。

Hopper 上的 `wgmma` 要再多一个缓冲，因为它发出之后还在读 shared memory。`mma.sync` 从寄存器取操作数，没有这个问题。

### 2. 一条 load 拆成四个 op

`tt.load` 是「发出请求并拿到结果」，一个 op 没法跨两个 stage。`LowerLoops` 把它拆开，前两个留在 load 的 stage，后两个放到使用者的 stage：

| op | stage | 做什么 |
|---|---|---|
| `ttg.async_copy_global_to_local` | 0 | 发出 `cp.async`，从 global memory 拷进缓冲 |
| `ttg.async_commit_group` | 0 | 把这次拷贝打成一组，返回一个 token |
| `ttg.async_wait` | 2 | 拿着 token 等这一组完成 |
| `ttg.local_load` | 2 | 从缓冲读进寄存器，直接读成 `dot` 要的 `#dot_op` layout |

Table: 一条 `tt.load` 拆成的四个 op

A、B 各拆一次。`async_copy` 上还带着 `contiguity = 8`，来自[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)：每个线程手上有 8 个连续的 bf16，也就是 16 字节，正好是一条 `cp.async` 能搬的最大宽度。

`async_wait` 在这一步写的都是 `num = 0`，正确的数要等循环展开之后才能数出来。

### 3. 缓冲下标怎样轮转

拷贝写哪个缓冲、`local_load` 读哪个缓冲，由两个下标决定：`insertIdx` 管写，`extractIdx` 管读。两个都从 −1 开始，每次使用前加 1，到 2 就回到 0：

![两个缓冲、4 次迭代：每一轮写哪个、读哪个](/img/in-post/triton-compiler-software-pipelining-buffer-index.svg)

- 迭代 i 的数据总在缓冲 i % 2；
- 写比读领先两次迭代，而 2 % 2 = 0，所以同一轮里读和写落在**同一个**缓冲上，靠「先读后写」错开。

两个下标要跨轮传递，所以成了循环的 iter_args。IR 里那串 `addi`、`cmpi sge`、`select` 就是「加 1，到 2 归零」。

### 4. 展开成 prologue 加循环体

每个 op 有了 stage，剩下的是照表搬运，由 `PipelineExpander` 完成。把第 j 次迭代的 stage s 放进第 j + s 列：

| 列 | 迭代 0 | 迭代 1 | 迭代 2 | 迭代 3 |
|---|---|---|---|---|
| prologue，i = 0 | 发 load |  |  |  |
| prologue，i = 1 | 算下一个地址 | 发 load |  |  |
| 循环，k = 0 | **`dot`** | 算下一个地址 | 发 load |  |
| 循环，k = 32 |  | **`dot`** | 算下一个地址 | 发 load |
| 循环，k = 64 |  |  | **`dot`** | 算下一个地址 |
| 循环，k = 96 |  |  |  | **`dot`** |

Table: 4 次迭代展开之后，每一轮做谁的哪个 stage

- **prologue** 是最后一个 stage 还轮不到做的那几列，长度是 `num_stages − 1 = 2`，所以循环前发 2 次 load；
- **循环体** 每轮做三件事，迭代次数还是 4；
- **没有单独的 epilogue**。k = 64 和 k = 96 两轮本来要发迭代 4、5 的 load，它们不存在。Triton 设了 `options.peelEpilogue = false`，循环体不变，用一个 mask 把越界的拷贝关掉。prologue 里的拷贝也带 mask，K 太小、连迭代 1 都没有时同样不会越界。

跨轮传递的值都要变成 iter_args：指针、token、缓冲下标，后面数 IR 时会看到 15 个。

展开之后，`async_wait` 的 `num` 就能数了。迭代 0 提交 A0、B0 两组，到 k = 0 等待它们时，后面又提交了 A1、B1 两组，所以 `num` 从 0 改成 2。这一步是 `updateWaits`，在展开之后马上做。一般的公式是：

$$
\text{num} = (\text{缓冲数} - 1) \times \text{每次迭代提交几组} = (2 - 1) \times 2 = 2
$$

> [!NOTE] PipelineExpander 从哪来
> 它是 MLIR 上游 `scf` 循环流水器的一个分支，文件头列着改动：支持次数在运行时才知道的循环、给 prologue 里的 op 加谓词、支持非 index 类型的循环变量等。调度的决定都在前面做完了，它只按 stage 搬运；「怎样给一个 op 加 mask」由外面传进来的 `predicateFn` 决定。

### 5. Prefetch：把 `local_load` 也提前半块

流水到这里，`dot` 不用等 global memory 了，但还要等 shared memory：`local_load` 会变成 `ldmatrix`，数据从 shared memory 到寄存器也要几十个时钟。`local_load` 和用它的 `dot` 紧挨着，这段时间 Tensor Core 又空着。

`Prefetch` 用同样的办法再提前一次，只是单位更小。`BLOCK_K = 32`，它切成两个宽 16 的子块，每轮改成：

1. 读本次迭代的后一半 K[16:32]；
2. 算本次迭代的前一半，它的操作数在上一轮末尾就读好了；
3. 读下一次迭代的前一半 K[0:16]；
4. 算本次迭代的后一半。

每条 `dot` 和它自己的 `local_load` 之间，都隔着另一条 `dot` 或别的工作。代价是寄存器：多半块操作数要跨轮放在寄存器里，不像前面那样放在 shared memory。

> [!NOTE] 之后还有一次指令重排
> `ReorderInstructions` 在后面再调整一遍次序，目标是少占寄存器：把会增大寄存器占用的 `convert_layout` 推迟到使用者跟前，把循环外的 `local_load` 沉进用它的循环，把 `local_alloc` 提到紧跟它的来源之后，好早点释放寄存器。

下面把前面几步连起来走一遍：

{% include anim.html name="triton-compiler-software-pipelining-stages-steps" title="四个 pass 逐步改写 matmul K 循环的逐步演示（4 次迭代）" %}

## 五、对着 IR 读一遍

### 1. 先看时间线

下面是 prologue 和头两轮循环，每一行是一步执行完之后的状态。A、B 各有两个缓冲，同一下标的状态相同，合画成一格；圈码和后面三段 IR 对应：

![两个缓冲与未完成的 commit group 在 prologue 和头两轮循环里的变化](/img/in-post/triton-compiler-software-pipelining-buffers-timeline.svg)

跟着缓冲 0 从上往下看：装入迭代 0（③）→ 到齐（⑤）→ 读前一半（⑥）→ 读后一半（⑨）→ 装入迭代 2（⑪）→ 下一轮到齐（⑫）。右边一列里，每次 `async_wait` 之后都只剩最新的两组。

### 2. prologue：发两次 load，读半块

删掉类型和地址运算，流水化之后的 TTGIR 第一段是：

```mlir title="prologue"
%acc    = ttg.local_alloc : () -> !ttg.memdesc<2x128x32xbf16, #shared, #smem, mutable>       // ① A 的 2 个缓冲
%acc_33 = ttg.local_alloc : () -> !ttg.memdesc<2x32x128xbf16, #shared1, #smem, mutable>      //    B 的 2 个缓冲
%acc_34 = arith.cmpi sgt, %K, %c0_i32 : i32                                                  // ② 迭代 0 存在吗
%acc_35 = ttg.memdesc_index %acc[%c0_i32]
%acc_37 = ttg.async_copy_global_to_local %a_ptrs_21, %acc_35 mask %acc_36 {contiguity = 8 : i32}   // ③ A0 → 缓冲 0
%acc_38 = ttg.async_commit_group tokens %acc_37
%acc_41 = ttg.async_copy_global_to_local %b_ptrs_30, %acc_39 mask %acc_40 {contiguity = 8 : i32}   //    B0 → 缓冲 0
%acc_42 = ttg.async_commit_group tokens %acc_41
%acc_43 = arith.cmpi sgt, %K, %c32_i32 : i32                                                 //    迭代 1 存在吗
%acc_48 = ttg.async_copy_global_to_local %a_ptrs_44, %acc_46 mask %acc_47 {contiguity = 8 : i32}   // ④ A1 → 缓冲 1
%acc_49 = ttg.async_commit_group tokens %acc_48
%acc_52 = ttg.async_copy_global_to_local %b_ptrs_45, %acc_50 mask %acc_51 {contiguity = 8 : i32}   //    B1 → 缓冲 1
%acc_53 = ttg.async_commit_group tokens %acc_52
%acc_54 = ttg.async_wait %acc_38, %acc_42 {num = 2 : i32}                                    // ⑤ 等 A0、B0
%acc_56 = ttg.local_load %acc_55 token %acc_54 : ... -> tensor<128x16xbf16, #dot_op>         // ⑥ A0 的 K[0:16]
%acc_58 = ttg.local_load %acc_57 token %acc_54 : ... -> tensor<16x128xbf16, #dot_op>         //    B0 的 K[0:16]
```

- ① 两个 `memdesc` 的第一维都是 2：每个操作数 2 个缓冲。
- ② 的结果铺成 mask，交给 ③。K = 128 时迭代 0、1 都存在，mask 全为真。
- ③ ④ 是两次 load，每次 A、B 各一条，共 4 条拷贝、4 个 commit group。
- ⑤ 的 `num = 2` 允许最新的 A1、B1 还在路上，等的是 A0、B0。
- ⑥ 是 `Prefetch` 加的：循环第一条 `dot` 的操作数，在循环外先读好。

### 3. 循环体：算第 i 次，发第 i + 2 次

```mlir title="循环体"
%acc_59:15 = scf.for %acc_67 = %c0_i32 to %K step %c32_i32 iter_args(%acc_68 = %cst, ...) {  // ⑦ 15 个 iter_args
  %acc_82 = arith.subi %K, %c64_i32 : i32
  %acc_83 = arith.cmpi slt, %acc_67, %acc_82 : i32                                           //    迭代 i + 2 存在吗
  %acc_87 = ttg.async_wait %acc_72, %acc_74 {num = 2 : i32}                                  // ⑧ 等迭代 i，已经到齐
  %acc_89 = ttg.local_load %acc_88 token %acc_78                                             // ⑨ 迭代 i 的 K[16:32]
  %acc_91 = ttg.local_load %acc_90 token %acc_79
  %acc_92 = tt.dot %acc_80, %acc_81, %acc_68                                                 // ⑩ 迭代 i 的前一半
  %a_ptrs_93 = tt.addptr %a_ptrs_69, %cst_0
  %b_ptrs_94 = tt.addptr %b_ptrs_70, %b_ptrs_32
  %acc_100 = ttg.async_copy_global_to_local %a_ptrs_93, %acc_98 mask %acc_99 {contiguity = 8 : i32}    // ⑪ 发迭代 i + 2
  %acc_101 = ttg.async_commit_group tokens %acc_100
  %acc_104 = ttg.async_copy_global_to_local %b_ptrs_94, %acc_102 mask %acc_103 {contiguity = 8 : i32}
  %acc_105 = ttg.async_commit_group tokens %acc_104
  %acc_111 = ttg.async_wait %acc_73, %acc_75 {num = 2 : i32}                                 // ⑫ 等迭代 i + 1
  %acc_112 = ttg.async_wait %acc_73, %acc_75 {num = 2 : i32}                                 //    同样的等待，重复一条
  %acc_114 = ttg.local_load %acc_113 token %acc_111                                          // ⑬ 迭代 i + 1 的 K[0:16]
  %acc_116 = ttg.local_load %acc_115 token %acc_112
  %acc_117 = tt.dot %acc_89, %acc_91, %acc_92                                                // ⑭ 迭代 i 的后一半
  scf.yield %acc_117, %a_ptrs_93, %b_ptrs_94, ...
}
```

代入 k = 0，i = 0：

- ⑧ 等 A0、B0。它们在 ⑤ 已经到齐，这条不会阻塞。这是流水化时生成的那条 wait，`Prefetch` 之后真正的等待已经挪到了 ⑤ 和 ⑫。
- ⑨ 读完缓冲 0 的后一半。前一半在 ⑥ 读过，到这里迭代 0 的数据全部进了寄存器，**缓冲 0 空了**。
- ⑪ 发迭代 2 的 load，写的就是刚空出来的缓冲 0。mask 是 `0 < 128 − 64`，成立；到 k = 64 时 `64 < 64` 不成立，拷贝被关掉。
- ⑫ 等 A1、B1。这时未完成的最多是 A1、B1、A2、B2 四组，`num = 2` 放过最新的 A2、B2。整个循环真正会停下来等数据的是这里。A、B 的 `local_load` 各带来一条 wait，第二条执行时已经满足。
- ⑬ 读下一次迭代的前一半，作为 iter_args 交给下一轮的 ⑩。

> [!NOTE] 同一个缓冲先读后写，谁来保证
> ⑨ 读缓冲 0，⑪ 写缓冲 0。对单个线程，先后由指令次序保证；但 128 个线程并不齐步走，一个快的线程可能已经写了，慢的线程还没读。需要一条 `bar.sync` 让大家在 ⑨ 之后对齐。TTGIR 里没有写它，由后面的 `Membar` 分析插入，见[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)。

### 4. 收尾：等所有组完成

```mlir title="循环之后"
%acc_60 = ttg.async_wait {num = 0 : i32}                                                     // ⑮
ttg.local_dealloc %acc_33
ttg.local_dealloc %acc
```

⑮ 等到一组都不剩，然后才能把两块 shared memory 交还，后面的代码可能要复用它们。

### 5. 15 个 iter_args 各是什么

源码里跨迭代的只有 3 个：累加器和两个指针。流水化之后，凡是这一轮产生、后面某一轮才用的值，都要由 iter_args 传：

| 用途 | 个数 | 说明 |
|---|---|---|
| 累加器 | 1 | 源码就有 |
| 指针 | 2 | 源码就有，A、B 各一个 |
| 缓冲下标 | 2 | `insertIdx`、`extractIdx` |
| commit group 的 token | 4 | A、B 各两个：迭代 i 的和迭代 i + 1 的 |
| 当前缓冲的视图 | 2 | `Prefetch` 加的，⑨ 用它取后一半 |
| wait 的 token | 2 | `Prefetch` 加的，A、B 各一个 |
| 预先读好的半块 | 2 | `Prefetch` 加的，⑩ 的两个操作数 |

Table: 15 个 iter_args 的用途

它们大多不占多少寄存器：token 在下降到 LLVM 后不带数据，下标是一个整数；真正有分量的是累加器和最后一行的半块操作数。

### 6. 核心问题的答案，以及换个 num_stages

| 问 | 答 | 在 IR 里看哪里 |
|---|---|---|
| 循环前先发几次 load | 2 次，迭代 0 和 1，每次 A、B 各一条 | ③ ④ |
| `async_wait` 等哪一批 | 最老的一批：`num = 2` 放过最新的两组 | ⑤ ⑫ |
| 几个缓冲 | 每个操作数 2 个，是 load 与 `dot` 的 stage 差 | ① |

Table: 核心问题的三个答案

把 `num_stages` 从 1 改到 4，各编译一次：

| `num_stages` | 缓冲数（A、B 各） | shared memory | prologue 发几次 load | 循环体里 `async_wait` 的 `num` |
|---|---|---|---|---|
| 1 | 不做流水 | 16 KB | 0 | 没有 `async_wait` |
| 2 | 1 | 16 KB | 1 | 0 |
| 3 | 2 | 32 KB | 2 | 2 |
| 4 | 3 | 48 KB | 3 | 4 |

Table: `num_stages` 从 1 到 4 的编译结果

- `num_stages = 1` 时 load 还是普通的 `tt.load`，先进寄存器，再写进 shared memory 换成 `dot` 要的 layout，每次迭代都同步等待；
- `num_stages = 2` 只有 1 个缓冲也能重叠：每轮先把缓冲读空，再往里发下一次的拷贝。`num = 0` 表示用之前必须全部到齐。不过 `Prefetch` 把这次等待提前到了同一轮的后一半 `dot` 之前，刚发出的拷贝马上就要等，能盖住的时间很短。

再往下看一层，`num_stages = 3` 编成 PTX 后各段的指令条数：

| 指令 | prologue | 循环体 | 循环之后 |
|---|---|---|---|
| `cp.async` 拷贝 | 16 | 8 | 0 |
| `cp.async.commit_group` | 4 | 2 | 0 |
| `cp.async.wait_group` | 1 | 3 | 1 |
| `ldmatrix` | 8 | 16 | 0 |
| `mma.sync` | 0 | 64 | 0 |

Table: `num_stages = 3` 的 PTX 静态指令条数

循环体的 8 条 `cp.async` 是每个线程的份额：8 条 × 16 字节 × 128 个线程 = 16 KB，正好是 A、B 各一块。prologue 是 16 条，两次 load。`cp.async.wait_group` 的 1、3、1 对应 ⑤，⑧ 和 ⑫ 的两条，以及 ⑮。

### 7. 用 Python 核对

缓冲数、`num`、每一轮写哪个缓冲，都可以不装 Triton 自己推一遍：

```python title="推出每一轮的缓冲和 num"
def show(num_stages, iters=4, groups=2):
    ahead = num_stages - 1                     # AssignLatencies：load 提前几个迭代
    bufs = ahead                               # LowerLoops：缓冲数 = stage 差
    commits, last = 0, {}                      # 一共提交了几组；迭代 i 的最后一组是第几组

    def copy(i):
        nonlocal commits
        commits += groups                      # mask 关掉的拷贝照样提交空组
        last[i] = commits
        return f"拷贝 {i} → 缓冲 {i % bufs}" if i < iters else "拷贝被 mask 关掉"

    print(f"num_stages = {num_stages}：{bufs} 个缓冲")
    for i in range(ahead):
        print("  prologue ", copy(i))
    for i in range(iters):
        num = commits - last[i]                # updateWaits：提交迭代 i 之后又提交了几组
        print(f"  k = {i * 32:<4} ", f"wait num = {num}，dot {i} 读缓冲 {i % bufs}，", copy(i + ahead))

for n in (2, 3, 4):
    show(n)
```

```text title="输出"
num_stages = 2：1 个缓冲
  prologue  拷贝 0 → 缓冲 0
  k = 0     wait num = 0，dot 0 读缓冲 0， 拷贝 1 → 缓冲 0
  k = 32    wait num = 0，dot 1 读缓冲 0， 拷贝 2 → 缓冲 0
  k = 64    wait num = 0，dot 2 读缓冲 0， 拷贝 3 → 缓冲 0
  k = 96    wait num = 0，dot 3 读缓冲 0， 拷贝被 mask 关掉
num_stages = 3：2 个缓冲
  prologue  拷贝 0 → 缓冲 0
  prologue  拷贝 1 → 缓冲 1
  k = 0     wait num = 2，dot 0 读缓冲 0， 拷贝 2 → 缓冲 0
  k = 32    wait num = 2，dot 1 读缓冲 1， 拷贝 3 → 缓冲 1
  k = 64    wait num = 2，dot 2 读缓冲 0， 拷贝被 mask 关掉
  k = 96    wait num = 2，dot 3 读缓冲 1， 拷贝被 mask 关掉
num_stages = 4：3 个缓冲
  prologue  拷贝 0 → 缓冲 0
  prologue  拷贝 1 → 缓冲 1
  prologue  拷贝 2 → 缓冲 2
  k = 0     wait num = 4，dot 0 读缓冲 0， 拷贝 3 → 缓冲 0
  k = 32    wait num = 4，dot 1 读缓冲 1， 拷贝被 mask 关掉
  k = 64    wait num = 4，dot 2 读缓冲 2， 拷贝被 mask 关掉
  k = 96    wait num = 4，dot 3 读缓冲 0， 拷贝被 mask 关掉
```

`num` 是数出来的，没有套公式。把 `groups` 改成 1，就是只有一个操作数需要 load 的情形。

## 六、哪些循环流水不了

上面的数都来自一个规整的循环。换一个循环，先看它能不能流水，再看里面的 load 能不能参与。

### 1. 对循环的要求

`ScheduleLoops` 先过一遍 `isSafeToPipeline`，有一条不满足就整个循环保持原样：

```cpp title="lib/Dialect/TritonGPU/Transforms/Pipeliner/ScheduleLoops.cpp：isSafeToPipeline"
bool isSafeToPipeline(scf::ForOp forOp) {
  // Skip loop with distance > 1.
  if (loopHasDistGreaterThanOne(forOp))
    return false;
  // Don't pipeline outer loops.
  if (isOuterLoop(forOp))
    return false;
  // Skip loops with barriers, asserts or prints
  if (containsAny<ttg::BarrierOp, tt::AssertOp, tt::PrintOp>(forOp))
    return false;

  return true;
}
```

- **依赖距离大于 1**：第 i 次迭代用到第 i − 2 次的结果，例如循环里写了 `prev2 = prev` 再 `prev = cur`。展开器只会处理「上一次」。
- **外层循环**：循环体里还有循环。只有最内层会流水。两层都很短时，可以写 `tl.range(…, flatten=True)`，先把两层合成一层再流水。
- **含 barrier、`assert` 或 `print`**：它们的次序是语义的一部分，不能和别的迭代交错。为了调试在 K 循环里加一句 `tl.device_print`，流水就关掉了，这时测到的时间没有参考价值。

### 2. 对 load 的要求

循环可以流水，里面的某个 load 仍然可能被跳过。`AssignLatencies` 只收下满足这些条件的 load：

- **每个线程至少有 4 个连续字节。** `cp.async` 一条搬 4、8 或 16 字节，更窄的发不出来。连续多少由 AxisInfo 推出；推不出连续性，load 就流水不了。带 mask 的 load 还要看 mask 在几个元素之内保持不变。
- **使用者能接受同一种 shared memory layout。** 数据要先在 shared memory 里停一下，再按 `#dot_op` 读出。同一个 load 喂给两个要求不同的 `dot`，就没有统一的放法。
- **在循环体的第一层。** 写在 `if` 里的 load 不处理。

mask 之外的位置填非零值（`tl.load(…, other=1.0)`）不影响流水。异步拷贝这个 op 目前只处理填 0 的情形，编译器在 `local_load` 之后补一个 `select` 换成 `other`。

不能用 `cp.async` 的 load 也可能被排进较早的 stage，例如下一节里被别的 load 带着走，或者手工挂了 `tt.latency`。这时它保持为普通的 `tt.load`，结果放在寄存器里等。如果要等超过 1 个 stage，编译器会给出提示：

```text title="在寄存器里流水时的 remark"
Pipelining load that cannot use vectorized copy. This will likely lead to pipelining in registers and severe performance degradation.
```

只隔 1 个 stage 时没有这条提示：同一轮里使用者先执行、load 后执行，新旧两份数据不会同时占着寄存器。

### 3. 间接寻址：两层 load 平分提前量

有的循环要先读一个下标，再用下标去读数据：

```python title="间接寻址的 K 循环"
idx = tl.load(p + (i + k) * 2)                     # 内层：读下标
x = tl.load(q + idx[:, None] * BN + n[None, :])    # 外层：用下标读数据
acc = tl.dot(a, x, acc)                            # a 是常量，不用 load
```

`x` 直接喂给 `dot`，层级 0；`idx` 给 `x` 提供地址，层级 1。`num_stages = 3` 时，结果取决于下标的宽度。下标是跳着读的，每个线程只有 1 个连续元素：

![同一个循环，下标用 int32 和 int16 时的两种排法](/img/in-post/triton-compiler-software-pipelining-indirect-load.svg)

- **int32 下标**，每线程 4 字节，刚好够 `cp.async`。两层都参与，各提前 `(3 − 1) / (1 + 1) = 1` 个迭代。三个 stage 各有一件事：读下标、读数据、`dot`。每层 1 个缓冲。
- **int16 下标**，每线程 2 字节，不够。内层从表里去掉，最大层级变回 0，外层独占 `(3 − 1) / 1 = 2` 个迭代，要 2 个缓冲。`idx` 是 `x` 的操作数，跟着排进 stage 0，保持为普通 load，同一轮里读完就用。

第二种情况里，发 `x` 的 load 之前必须先等 `idx` 回来，这段等待每轮都在，没有被流水盖住。窄下标省了显存，丢掉的是重叠。

`num_stages = 2` 时没有第二个迭代可分：层级大于等于 `num_stages − 1` 的 load 会被去掉，只流水外层。`triton-opt` 可以单独跑这几个 pass，测试文件 `test/TritonGPU/loop-pipeline-indirect-load.mlir` 就是这个例子，第一行写着命令：

```text title="test/TritonGPU/loop-pipeline-indirect-load.mlir：第一行"
// RUN: triton-opt %s -tritongpu-assign-latencies=num-stages=2 -tritongpu-schedule-loops -tritongpu-pipeline=num-stages=2 | FileCheck %s
```

## 七、本文小结

1. 不流水时，每次迭代都在等 load。提前发 load 可以盖住等待，条件是「提前的迭代数 × `dot` 时间 ≥ load 时间」，代价是 shared memory 里的缓冲。
2. `AssignLatencies` 定提前量：`(num_stages − 1) / (间接层级 + 1)`。`ScheduleLoops` 把它换成 stage：load 在 stage 0，`dot` 在 stage 2，指针递增在 stage 1；同一轮里先算 `dot`、后发 load。
3. `LowerLoops` 把 load 拆成拷贝、提交、等待、`local_load` 四个 op，缓冲数等于 stage 差。`PipelineExpander` 照 stage 展开成 prologue 加循环体，越界的拷贝用 mask 关掉，不单独生成 epilogue。`Prefetch` 再把 shared memory 到寄存器的读取提前半块。
4. `num_stages = 3` 的 matmul：prologue 发 2 次 load，2 个缓冲，`async_wait {num = 2}` 等最老的一批，15 个 iter_args。缓冲 0 先装迭代 0，读空之后再装迭代 2。
5. 外层循环、依赖距离大于 1 的循环、含 barrier / `assert` / `print` 的循环不流水。每线程不到 4 个连续字节的 load 不参与。间接寻址时，两层 load 平分提前量。

## 八、自测

1. `num_stages = 4`、有一层间接寻址的循环，下标和数据的 load 每线程都不少于 4 字节。两层 load 各提前几个迭代，各要几个缓冲？如果下标每线程只有 2 字节呢？

   <details markdown="1"><summary>答案</summary>
   都够宽时，最大层级是 1，`(4 − 1) / (1 + 1) = 1`，整除丢掉了 1：两层各提前 1 个迭代，stage 依次是 0、1、2，各要 1 个缓冲，总共只提前了 2 个迭代，`num_stages = 4` 和 3 的结果一样。

   下标只有 2 字节时，内层不参与，最大层级是 0，外层提前 `(4 − 1) / 1 = 3` 个迭代，要 3 个缓冲，`dot` 在 stage 3。内层跟着外层在 stage 0，是一条普通的 `tt.load`，结果在同一轮里就用掉。
   </details>

2. 本文的例子为什么是 `async_wait {num = 2}` 而不是 `{num = 1}`？如果循环里只有一个 load（B 是常量），这个数是几？只有一个 load、`num_stages = 4` 呢？原来的两个 load、`num_stages = 4` 呢？

   <details markdown="1"><summary>答案</summary>
   `num` 是等待之后允许还没完成的组数。每次迭代提交 A、B 两组，等迭代 i 时，后面只提交了迭代 i + 1 的两组，所以是 2。写成 1 结果仍然正确，但会多等一组：迭代 i + 1 的 A 也要到齐才能往下走，重叠变少。

   按 `num = (缓冲数 − 1) × 每次迭代的组数`：只有一个 load 时 `(2 − 1) × 1 = 1`；一个 load、`num_stages = 4` 时 `(3 − 1) × 1 = 2`；两个 load、`num_stages = 4` 时 `(3 − 1) × 2 = 4`。
   </details>

3. K 改成 64，`num_stages` 仍是 3。循环几轮？循环体里的拷贝有几轮是真的发出去的？K = 32 时 prologue 会不会越界读？

   <details markdown="1"><summary>答案</summary>
   K = 64 只有迭代 0 和 1，两次 load 都在 prologue 里发完了。循环 2 轮，每轮的 mask 是 `k < 64 − 64`，都不成立，循环体里一次拷贝也没有真正发出。

   K = 32 时，prologue 里迭代 1 的 mask 是 `32 > 32`，不成立，拷贝被关掉，不会越界。空的 commit group 照样提交，`num = 2` 的含义不变，等的还是迭代 0。
   </details>

4. 为了查一个数值问题，在 K 循环里加了一句 `tl.device_print("acc", acc)`，kernel 慢了很多。除了打印本身的开销，还有什么原因？怎样既能看到值，又保留流水？

   <details markdown="1"><summary>答案</summary>
   循环里有 `tt.print`，`isSafeToPipeline` 返回假，整个循环退回不流水：每次迭代同步等 load，没有提前发出的拷贝。把打印移到循环之后就能保留流水，但只看得到最终的累加结果；要看每次迭代的值，就接受它慢，不要拿这一次的时间做性能判断。
   </details>

[^q0]: 循环开始前先发 **2 次** load，迭代 0 和迭代 1 的，每次 A、B 各一条 `async_copy_global_to_local` 加一个 commit group，各带一个「这次迭代存在吗」的 mask。循环体里 `async_wait {num = 2}` 等的是**最老的一批**：`num` 是允许还没完成的组数，每次迭代提交 A、B 两组，放过最新的两组，等于要求再往前那次迭代的数据到齐。shared memory 里 A、B 各 **2 个缓冲**（`memdesc<2x128x32>`、`memdesc<2x32x128>`）：`AssignLatencies` 让 load 提前 `(3 − 1) / 1 = 2` 个迭代，`ScheduleLoops` 把 load 放在 stage 0、`dot` 放在 stage 2，缓冲数等于这两个 stage 的差，`num_stages` 数的是一次迭代切成几段，比它大 1。见[第三章](#三排出一张调度表)、[第四章](#四按表改写循环)与[第五章](#五对着-ir-读一遍)。
