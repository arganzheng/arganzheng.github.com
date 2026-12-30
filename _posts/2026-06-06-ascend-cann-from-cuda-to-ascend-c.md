---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（16）：从 CUDA 到昇腾——用 Ascend C 重写一个算子"
subtitle: "From CUDA to Ascend: Rewriting One Operator in Ascend C"
tags: [CUDA, GPU, NPU, Ascend, AI, AI-Infra]
catalog: true
date: 2026-06-06
---

前十五篇把一个 kernel 的快与慢拆成了两个数——字节与 FLOPs——以及一套固定动作：先算下界、再测实际、再用 profiler 解释差距。这套方法不依赖 CUDA，但前十五篇的每一行代码都依赖 NVIDIA 的编程模型。[《Kernel DSL 的版图——同一个 GEMM 的九种写法》](/kernel-dsl-landscape-one-gemm-nine-ways.html)里的九种写法把决定权在程序员和编译器之间挪了一遍，底下仍是同一套概念：`threadIdx`、warp、shared memory、`__syncthreads()`、`mma.sync`。

国内的推理与训练集群里已经有相当规模的昇腾卡，框架侧（PyTorch 的 `torch_npu`、vLLM 的 Ascend 插件、MindSpore）屏蔽了大部分差异，但算子层屏蔽不掉：一个在 A100 上写好的融合 kernel 搬到昇腾上，要重写。这一篇就回答「重写意味着什么」：**哪些概念是一对一映射的，哪些没有对应物，哪些看着像却不是**。

本篇是系列里唯一一篇不写 CUDA 的正文，也只写一个算子——`z = x + y`。选它的理由和[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)选 elementwise 一样：它简单到可以把编程模型的每一行都讲完，借此把编程模型带来的迁移成本单独拆开（工具链、算子覆盖和框架兼容另有成本）。GEMM 放在[第八章](#八从-add-到-matmulcube-与高阶-api)，只讲 Cube 单元与 `Matmul` 高阶 API 的入口。

总纲给这一篇的核心问题是：

> **把[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的 elementwise kernel 迁到昇腾上，哪些概念一对一映射、哪些没有对应物？[^q0] 为什么 Ascend C 要你显式写出搬入、计算、搬出三段，而 CUDA 不用？[^q1]**

**这一篇没有真机数据。** 写作环境没有 CANN、没有昇腾设备：样例没有在本地编译，CPU 调试、仿真、NPU 三种模式都没有运行，没有吞吐、带宽或双缓冲收益的实测数字。凡是性能判断，本篇只给机制和应该怎么测，不给数字——这与前十五篇先算下界、再测实际的做法不同，是必须说明的缺口。本篇做到了哪一步、没做哪一步，[第九章](#3-本篇的验证做到哪一步)一次说清，后文不再重复声明。

## 一、总览

### 1. 本篇的主线

本文按一个 CUDA 程序员迁移时遇到的先后次序组织：先把 CANN 的各层与 CUDA 工具链对上号（第二章），再看硬件上计算单元与核内存储长什么样（第三章），然后逐段读一个 Add 算子（第四章）。读这份代码会卡在两处：核内 buffer 的分配与段间同步（第五章）、数据怎么切给多核和多个 tile（第六章）。往外一层是 host 侧怎么启动、怎么验证（第七章），往上一层是 GEMM 为什么要换成高阶 API（第八章），然后汇总一张概念映射表和迁移清单（第九章）；最后一章把昇腾上手写 Ascend C 之外的几种写法与[《Kernel DSL 的版图——同一个 GEMM 的九种写法》](/kernel-dsl-landscape-one-gemm-nine-ways.html)的版图对上（第十章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从 CANN 分层与 AI Core 硬件，到读完一个 Add，再补上 buffer 管理、切分、host 侧与 Cube，最后汇总映射并看昇腾上的其他写法
flowchart TB
    subgraph G1["硬件与工具链的对应（第二、三章）"]
        direction TB
        C2["<b>CANN 的分层（第二章）</b><br/>• 与 CUDA 工具链层层对照<br/>• Kernel Launch 与框架接入两条路都走一遍<br/>• 框架接入：torch_npu 到 aclnn 到算子包，照 vllm-ascend 的目录读"]
        C3["<b>AI Core（第三章）</b><br/>• Vector 与 Cube 两种计算单元<br/>• 耦合与分离架构：融合算子的中间结果落在哪<br/>• 核内存储 UB、L1、L0 与搬运单元 MTE"]
        C2 -->|"工具链对上了，看硬件本身"| C3
    end
    subgraph G2["读一个 Add：代码与它卡住的两处（第四到六章）"]
        direction TB
        C4["<b>一个 Add 的全文（第四章）</b><br/>• 先看数据怎么切：16384 到 8 核到 16 轮到 128 个<br/>• Init、Process 与搬入、计算、搬出三段"]
        C5["<b>TPipe 与 TQue（第五章）</b><br/>• 逻辑位置说的是角色不是存储<br/>• 深度与块数是两个参数<br/>• 两对调用各挡住哪一种依赖"]
        C6["<b>切分（第六章）</b><br/>• blockDim 是核数，核内没有线程<br/>• 双缓冲重叠什么、不保证什么<br/>• 尾块与对齐：真实算子按型号分支"]
        C4 -->|"代码里的队列是怎么回事"| C5
        C5 -->|"buffer 之外，数据怎么切"| C6
    end
    subgraph G3["往外与往上：host 侧与 Cube（第七、八章）"]
        direction TB
        C7["<b>host 侧与三种运行模式（第七章）</b><br/>• AscendCL 与 CUDA 运行时逐个对应<br/>• tiling 为什么由 host 按型号算<br/>• CPU 调试、仿真、真机各能回答什么"]
        C8["<b>从 Add 到 Matmul（第八章）</b><br/>• Cube 多走 L1、L0 两级<br/>• 分形布局要求的是什么<br/>• Matmul 高阶 API 把流水收进一次调用"]
        C7 -->|"GEMM 要多走两级存储"| C8
    end
    C9["<b>映射总表与迁移清单（第九章）</b><br/>• 一对一、要改写、没有对应物三类<br/>• 本篇验证做到哪一步"]
    C10["<b>昇腾上的其他写法（第十章）</b><br/>• triton-ascend、TileLang 的昇腾后端、CATLASS<br/>• 和《Kernel DSL 的版图》对上：哪几种写法在这边也有"]
    C3 -->|"有了硬件图，读一份完整代码"| C4
    C6 -->|"切分方案由 host 算出并传进来"| C7
    C8 -->|"把两边的概念对齐成一张表"| C9
    C9 -->|"手写之外还有哪些选择"| C10
    classDef map fill:#e3f2fd,stroke:#1565c0
    classDef code fill:#fff3e0,stroke:#b45309
    classDef out fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C9 map
    class C4,C5,C6 code
    class C7,C8,C10 out
```

**说明**：

- **CANN 的分层**：驱动、运行时、算子库、编译器各层与 CUDA 的对应物；写算子有 Kernel Launch 和框架接入两条路，本篇的样例走前者，框架接入那条路照 `vllm-ascend` 的目录读一遍（[第二章](#二cann-的分层与-cuda-工具链对照)）。
- **AI Core**：Vector 和 Cube 两种计算单元，各自的输入输出只能放在核内 buffer 里，GM 与核内之间的搬运由独立的 MTE 单元执行；耦合与分离架构决定融合算子的中间结果落在哪（[第三章](#三ai-corevectorcube-与核内的存储层次)）。
- **一个 Add 的全文**：官方样例逐段读，`CopyIn → Compute → CopyOut` 三段代替了 CUDA 里「线程直接读写全局地址」的写法（[第四章](#四一个-add-的全文)）。
- **TPipe 与 TQue**：`TPipe` 预先划好核内空间，`TQue` 按块发放，`EnQue` / `DeQue` 展开成硬件的 set / wait 信号（[第五章](#五tpipe-与-tque核内-buffer-的分配器与段间同步)）。
- **切分**：`blockDim` 是核数而不是线程块数；tile 大小受核内空间约束；双缓冲让搬运与计算落到不同单元上；尾块与对齐是样例回避、真实算子必须正面处理的问题（[第六章](#六切分blocktile双缓冲尾块与对齐)）。
- **host 侧与三种运行模式**：`aclInit`、`aclrtMalloc`、stream 与 CUDA 运行时几乎逐个对应，真实算子的切分在这里算好传进来；同一份 kernel 源码可在 CPU、仿真器和真机上跑（[第七章](#七host-侧与三种运行模式)）。
- **从 Add 到 Matmul**：Cube 路径多出 L1 与 L0 两级和一套分形布局要求，所以官方给的是 `Matmul` 高阶 API（[第八章](#八从-add-到-matmulcube-与高阶-api)）。
- **映射总表与迁移清单**：哪些概念一对一搬过来、哪些要改写、哪些在另一边没有对应物，以及本篇的验证做到哪一步（[第九章](#九概念映射总表与迁移清单)）。
- **昇腾上的其他写法**：`triton-ascend` 把 Triton 编到昇腾，TileLang 有昇腾后端，CATLASS 是对标 CUTLASS 的 C++ 模板库——[《Kernel DSL 的版图——同一个 GEMM 的九种写法》](/kernel-dsl-landscape-one-gemm-nine-ways.html)里的几种写法在这边有对应物（[第十章](#十昇腾上的其他写法tritontilelang-与-catlass)）。

本文的章节安排：

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | CANN 的分层 | 与 CUDA 工具链的层层对照；Kernel Launch 与框架接入两条路各走一遍 |
| 三 | AI Core | Vector 与 Cube、耦合与分离架构、核内存储层次与搬运单元 |
| 四 | 一个 Add 的全文 | 先看切分，再逐段读官方样例：`Init`、`Process`、三段流水 |
| 五 | TPipe 与 TQue | 逻辑位置、深度与块数、两对调用各挡哪种依赖，以及它为什么不是 warp |
| 六 | 切分 | 核间划分、tile 大小、双缓冲、尾块与对齐 |
| 七 | host 侧与调试 | AscendCL 对照、三种运行模式、tiling 放在 host 的原因 |
| 八 | 从 Add 到 Matmul | Cube 的数据流、分形布局、`TCubeTiling` 与高阶 API |
| 九 | 概念映射总表与迁移清单 | 一对一、要改写、没有对应物三类；本篇的验证做到哪一步 |
| 十 | 昇腾上的其他写法 | `triton-ascend`、TileLang 的昇腾后端、CATLASS |
| 十一 | 本文小结 |  |
| 十二 | 自测 | 8 道题 |

Table: 本文的章节安排

### 2. 一个算子跑起来要经过哪些站

一个 Ascend C 算子跑起来是这样一条路：host 侧把数据放进 Global Memory 并启动若干个核，每个核认领一段数据，把其中一个 tile 从核外搬进核内 buffer、在 Vector 单元上算完、再搬回核外，循环到本核那段做完。路上的每一站与它所在的章节：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：一个 Ascend C 算子从 host 启动到 AI Core 内搬入、计算、搬出的完整路径
flowchart TB
    H["<b>host 侧：AscendCL 与 tiling</b><br/>• 分配 GM、拷入数据、建 stream（第七章）<br/>• 内核调用符的三个参数是核数 blockDim、保留参数、stream<br/>• 真实算子的切分由 host 按 shape 与型号算好传进来（第七章）"]
    H -- "启动 blockDim 个核，每核一个实例" --> GM
    GM["<b>Global Memory：x、y、z</b><br/>• 核函数入参是 GM_ADDR，数据在核外<br/>• 每个核按 GetBlockIdx() 偏移到自己那 2048 个元素（第四、六章）"]
    GM -- "CopyIn：MTE2 把 128 个元素搬进核内（第四章）" --> UB
    UB["<b>Unified Buffer：TPipe 预分配、TQue 发放</b><br/>• Vector 的输入输出只能放在核内 buffer 里（第三章）<br/>• AllocTensor 取一块、EnQue 交给下一段（第五章）"]
    UB -- "DeQue 拿到两个输入" --> V
    V["<b>Vector 单元：Add</b><br/>• 一条 API 处理一个 tile 的 128 个元素，没有线程维度（第四章）<br/>• 结果写回核内 buffer，EnQue 给搬出段"]
    V -- "CopyOut：MTE3 搬回核外（第四章）" --> GMO["<b>Global Memory：结果 z</b><br/>DataCopy 的目标换成 GlobalTensor 的切片，方向就反过来"]
    DB["<b>队列深度 BUFFER_NUM：双缓冲（第六章）</b><br/>• 深度为 2 时，下一轮的搬运可以在本轮计算还没做完时就发出<br/>• 搬运由 MTE、计算由 Vector 执行，可能重叠，但不保证更快"]
    DB -. "决定每个队列有几块 buffer、每块多大" .-> UB
    CU["<b>Cube 路径：GEMM 要多走两级（第八章）</b><br/>• GM 到 L1、再到 L0A/L0B，结果落在 L0C，经 FixPipe 搬出<br/>• Matmul 高阶 API 把这套流水收进一次 IterateAll"]
    GM -. "Add 不走这条" .-> CU
    MS["<b>怎么验证：三种运行模式（第七章）</b><br/>• CPU 调试看逻辑<br/>• 仿真看流水<br/>• 真机用 msprof 测性能"]
    MS -. "同一份 kernel 源码" .-> V
```

- **host 侧**：`aclInit`、`aclrtMalloc`、`aclrtMemcpy`、stream 与 CUDA 运行时几乎逐个对应，是迁移里最不用重学的一层；真实算子的切分方案也在这里算（[第七章](#七host-侧与三种运行模式)）。
- **Global Memory**：唯一在两边同名同义的存储。核函数入参统一是 `GM_ADDR`，`Init` 里按 `GetBlockIdx()` 加偏移，等价于 CUDA 的 `x + blockIdx.x * block_len`（[第四章](#四一个-add-的全文)）。
- **核内 buffer（UB）**：`TPipe` 预先划好空间，`TQue` 按固定块大小发放；Vector 的源与目的都必须在这里，这是整篇最大的结构性差异（[第三章](#三ai-corevectorcube-与核内的存储层次)、[第五章](#五tpipe-与-tque核内-buffer-的分配器与段间同步)）。
- **搬运单元 MTE**：GM 与核内之间的数据由独立的搬运单元执行，由你的代码（`DataCopy`）指挥，不是硬件 cache 顺手做的（[第三章](#三ai-corevectorcube-与核内的存储层次)）。
- **Vector 单元**：`Add(dst, src0, src1, count)` 一条 API 算完一个 tile，核内没有 `threadIdx`，并行度由向量长度表达（[第四章](#四一个-add-的全文)、[「核间划分」一节](#1-核间划分blockdim-不是-cuda-的-block)）。
- **队列深度**：唯一的性能旋钮，机制是让搬运与计算落到不同硬件单元上重叠；代价是多占核内空间或让单块变小（[「双缓冲」一节](#3-双缓冲为什么它能重叠以及它不保证什么)）。
- **Cube 路径**：GEMM 多两级存储和一套分形布局要求，所以官方给的是 `Matmul` 高阶 API 而不是让你手写流水（[第八章](#八从-add-到-matmulcube-与高阶-api)）。
- **三种运行模式**：同一份 kernel 源码可以在宿主机 CPU 上单步、在仿真器上看流水、在真机上测性能，这是 CUDA 侧没有对应物的开发体验（[第七章](#七host-侧与三种运行模式)）。

## 二、CANN 的分层：与 CUDA 工具链对照

### 1. 各层的对应物

CUDA 这个词在日常使用里至少指四样东西：一门语言（CUDA C++）、一套运行时 API（`cudaMalloc`、`cudaMemcpy`、`<<<>>>`）、一组库（cuBLAS、cuDNN）、一个驱动。昇腾侧的 CANN（Compute Architecture for Neural Networks）也是这样一个合称，层次大致可以这样对上：

| CUDA 侧 | 昇腾侧 | 说明 |
|---|---|---|
| CUDA C++ | Ascend C | 写 kernel 的语言，C++ 语法 + 一套 API 与 `__aicore__` 修饰 |
| `cudaMalloc` / `cudaMemcpy` / stream | AscendCL（`aclrtMalloc`、`aclrtMemcpy`、`aclrtStream`） | host 侧运行时，概念几乎一一对应 |
| `<<<grid, block, shm, stream>>>` | `<<<blockDim, nullptr, stream>>>` / `ACLRT_LAUNCH_KERNEL` | 启动语法，但 `blockDim` 的含义不同（[第六章](#六切分blocktile双缓冲尾块与对齐)） |
| nvcc | CANN 的 Ascend C 编译工具链 | CPU 调试走调测库；sim / npu 走设备侧编译，运行环境不同 |
| cuBLAS / cuDNN | CANN 的算子库与 `Matmul` 等高阶 API | 前者是库调用，后者还能在自己的 kernel 里用 |
| Nsight Systems / Compute | msprof | 剖析工具（[第七章](#七host-侧与三种运行模式)） |
| PyTorch CUDA 后端 | `torch_npu` / MindSpore | 框架接入 |

Table: CUDA 工具链与 CANN 的层次对照

### 2. 两条路：Kernel Launch 与框架接入

写自定义算子有两条路，差别和 CUDA 侧「写个 `.cu` 直接 launch」与「注册成 PyTorch 算子」是一回事：

- **Kernel Launch**：自己写 host 侧 `main`，分配显存、拷数据、启动 kernel、取回结果。调试快、依赖少，本篇读的那份代码走这条路；
- **框架接入**：把 kernel 挂到 PyTorch 的算子表上，由模型代码调用。这是算子最终要落到的形态。

两条路的 kernel 源码是同一份——`__aicore__` 的类、`TPipe`、`TQue`、三段流水都不变，变的只是外面那层壳。下一节把这层壳拆开。

### 3. 框架接入这条路：从一次 Python 调用到 AI Core

`vllm-ascend` v0.35.0rc1 的 `csrc/` 目录把这条路的两种形态都摆在那里，照着读一遍比看目录约定清楚。

**第一种形态：自己写的 Ascend C kernel + 一层 PyTorch 自定义算子。** 以 LoRA 的 `sgmv_shrink` 为例，从 Python 往下有四站：

```cpp title="vllm-ascend 的 sgmv_shrink：把一个 Ascend C kernel 注册成 PyTorch 算子"
// csrc/torch_binding.cpp：注册到 PyTorch 的算子表，设备类型是 PrivateUse1
TORCH_LIBRARY_EXPAND(CONCAT(_C, _ascend), ops) {
    ops.def("sgmv_shrink(Tensor x, Tensor weight, Tensor lora_indices, "
            "Tensor seq_len, Tensor(a!) y, float scale) -> ()");
    ops.impl("sgmv_shrink", torch::kPrivateUse1, &vllm_ascend::sgmv_shrink);
}

// 同一个文件里的实现：取流、按型号算核数、把 launch 挂进 NPU 的 stream
// !ref fw-stream
aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
// !ref fw-cap +1
TORCH_CHECK(aclGetDeviceCapability(device_id,
    ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aiv_num) == ACL_SUCCESS);
// !ref fw-split
int num_tokens_per_core = (batch_size + aiv_num - 1) / aiv_num;
at_npu::native::OpCommand cmd;
cmd.Name("sgmv_shrink");
cmd.SetCustomHandler([...]() -> int { sgmv_shrink_impl(...); return 0; });
// !ref fw-run
cmd.Run();

// csrc/kernels/sgmv_shrink.cpp：kernel 侧，和本篇的 Add 一个写法
// !ref fw-launch +1
uint32_t blockDim = (batchSize + numTokensPerCore - 1) / numTokensPerCore;
sgmv_shrink_half<<<blockDim, nullptr, stream>>>(x, weight, /* ... */);
```

- PyTorch 把 NPU 当成 [`PrivateUse1`](# "tip: PyTorch 预留给第三方后端的设备类型。torch_npu 把昇腾注册在这个槽位上，所以 NPU 张量的 device.type 是 privateuseone。") 设备，`ops.impl(..., torch::kPrivateUse1, ...)` 这一行就是 CUDA 侧 `ops.impl(..., torch::kCUDA, ...)` 的对应物；Python 侧调的是 `torch.ops._C_ascend.sgmv_shrink(...)`；
- [取流](#fw-stream)：`c10_npu::getCurrentNPUStream().stream()` 拿到的就是一个 `aclrtStream`，对应 `at::cuda::getCurrentCUDAStream()`；
- [按型号算核数](#fw-cap)：`aclGetDeviceCapability(..., ACL_DEVICE_INFO_VECTOR_CORE_NUM, ...)` 查这张卡有几个 AIV，再[除出每核几个 token](#fw-split)，最后在 kernel 侧[反算 `blockDim`](#fw-launch)。CUDA 侧对应的是 `cudaGetDeviceProperties` 查 SM 数再定 grid——同一件事（[第七章](#七host-侧与三种运行模式)）；
- [入队](#fw-run)：`OpCommand` + `SetCustomHandler` 把这次 launch 放进 NPU 的任务流，而不是当场同步执行。

**第二种形态：按算子工程的目录写，编成算子包，走 `aclnn`。** `csrc/attention/` 下每个算子是一个目录，里面固定两半：

| 文件 | 作用 | CUDA 侧没有的部分 |
|---|---|---|
| `op_host/*_def.cpp` | 用 `OpDef` 声明输入输出的名字、dtype、format，以及支持哪些型号（`AddConfig("ascend910b")`） | 算子的类型签名要写成数据，供编译器生成接口 |
| `op_host/*_tiling.cpp` | 按 shape 与型号算切分：`GetCoreNumAiv()`、`GetCoreMemSize(UB, ubSize)`、`SetBlockDim()`、`SetTilingKey()` | tiling 是编译期产物的一部分，不是 kernel 里的 `if` |
| `op_host/*_proto.cpp` | shape 与 dtype 推导 | 对应 PyTorch 的 meta 函数 |
| `op_kernel/*.cpp` | Ascend C 的 kernel 本体 | 无，这部分和 Kernel Launch 那条路一样 |

Table: 一个 Ascend C 算子工程的目录与各文件的职责（`csrc/attention/rms_norm_dynamic_quant/`）

`csrc/build_aclnn.sh` 把这些目录编成算子包，装好以后框架侧就能按 `aclnn` 接口调用。**迁移时真正要新学的是 `op_host/` 这一半**：CUDA 侧把 shape 推导交给 PyTorch 的注册表、把配置选择写在 host 代码里，昇腾侧把它们做成了算子工程里的三个文件；`op_kernel/` 那一半才是本篇后面七章要讲的编程模型。

## 三、AI Core：Vector、Cube 与核内的存储层次

### 1. 三类计算单元

CUDA 的执行单元是 SM，SM 内部是 CUDA Core 加 Tensor Core 加 shared memory 加 L1。昇腾的执行单元是 **AI Core**，内部有三类计算单元和一套自己的存储：

- **Scalar**：标量运算与流程控制，相当于 kernel 里算 index、判断分支的那部分；
- **Vector**：向量运算单元，[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)与[《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html)那类 elementwise 与归约跑在这里；
- **Cube**：矩阵乘加单元，对应 Tensor Core，[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html)到[《Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html)那几篇的 GEMM 与 attention 要靠它。

### 2. 耦合架构与分离架构：融合算子的中间结果落在哪

按[官方架构文档](https://www.hiascend.com/doc_center/source/zh/canncommercial/800/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html)，AI Core 有两种架构：

- **耦合架构**：Cube 与 Vector 在同一个核里，共用一个 Scalar 和一份代码段。Atlas 推理系列、Atlas 训练系列是这种；
- **分离架构**：Cube 与 Vector 拆成 **AI Cube**（AIC）与 **AI Vector**（AIV）两个独立的核，各有自己的 Scalar 与代码段。Atlas A2 训练系列 / Atlas 800I A2 推理产品、Atlas 200I/500 A2 推理产品是这种。

对本篇的 Add 来说这个差异不重要——它只用 Vector。对融合算子就很重要：分离架构下 AIV 与 AIC 之间**通过 Global Memory 传数据**，所以把一个 Cube 算子和一个 Vector 算子「融合」进一个 kernel，中间结果可能仍要落回 GM，省掉的只是一次 launch 和一次读回 host 的往返，不是一次 HBM 往返。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：耦合架构与分离架构下，一个 Cube 算子接一个 Vector 算子的中间结果各落在哪
flowchart LR
    subgraph CP["耦合架构：Cube 与 Vector 同核"]
        direction TB
        CP1["<b>一个 AI Core</b><br/>• Cube 算完，结果在 L0C<br/>• FixPipe 可以搬到 UB<br/>• Vector 接着在核内算<br/>• 中间结果不必回 GM"]
    end
    subgraph SP["分离架构：AIC 与 AIV 是两个核"]
        direction TB
        SP1["<b>AI Cube 核</b><br/>• 有 L1、L0A、L0B、L0C<br/>• 没有 Vector 单元<br/>• 结果只能经 FixPipe 写到 GM"]
        SP2["<b>Global Memory</b><br/>• 两个核之间唯一的共同存储<br/>• 融合算子的中间结果落在这里"]
        SP3["<b>AI Vector 核</b><br/>• 有 UB，没有 L1 / L0<br/>• MTE2 从 GM 把中间结果搬进来<br/>• 算完 MTE3 再搬回 GM"]
        SP1 --> SP2 --> SP3
    end
```

- **说明**：一个「GEMM 后接 bias + GELU」的融合算子，在耦合架构上真的省掉了中间矩阵的一次写回加一次读入；在分离架构上，中间矩阵仍要在 GM 上走一个来回，省的是 launch 开销和框架侧的调度，不是访存。[《融合与 MoE——GEMM 之外的 kernel》](/fused-and-moe-kernels.html)里算融合收益的那笔账（省几次 HBM 往返），换到分离架构上要先确认两个算子落在同一个核上。

### 3. 核内的存储层次

存储层次是迁移里最需要重新建立直觉的部分：

| CUDA 侧 | 昇腾侧 | 差别 |
|---|---|---|
| Global Memory（HBM） | Global Memory（GM） | 同一个概念，kernel 参数是 `GM_ADDR` |
| L2 cache | —— | Ascend C 编程模型里不作为可编程对象出现 |
| L1 cache（自动） | L1 Buffer（显式） | 昇腾侧是可编程的中转区，不是透明 cache |
| shared memory（显式） | Unified Buffer（UB，Vector 的输入输出所在） | 都是核内可编程空间，但 UB 的读写由搬运单元完成 |
| 寄存器 | 寄存器 | —— |
| Tensor Core 的 fragment | L0A / L0B / L0C | Cube 的输入输出专用 buffer |
| （无显式对应） | MTE1/MTE2/MTE3 搬运单元 | 层间搬运由独立单元执行，可与计算并行 |

Table: CUDA 与昇腾的存储层次对照

两条典型数据流（官方文档给的）把这张表串起来：Vector 计算是 `GM → UB → [Vector] → UB → GM`；Cube 计算是 `GM → L1 → L0A/L0B → Cube → L0C → FixPipe → GM`（或回 L1）。搬运单元不是一个笼统的「DMA」，每条通路各有归属：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：Vector 与 Cube 两条数据流各走哪些存储、各由哪个搬运单元负责
flowchart TB
    GM["<b>Global Memory（核外）</b><br/>所有经搬运单元读写 GM 的数据缺省被 L2 Cache 缓存"]
    GM -- "MTE2" --> UB["<b>Unified Buffer</b><br/>Vector 与 Scalar 计算的输入输出"]
    UB -- "Vector 计算：源与目的都在 UB" --> UB2["<b>Unified Buffer：结果</b>"]
    UB2 -- "MTE3" --> GM2["<b>Global Memory：Vector 的结果</b>"]
    GM -- "MTE2" --> L1["<b>L1 Buffer</b><br/>核内较大的数据中转区，供反复使用的数据暂存"]
    L1 -- "MTE1" --> L0AB["<b>L0A / L0B Buffer</b><br/>Cube 指令的左右矩阵输入"]
    L0AB -- "Cube 计算" --> L0C["<b>L0C Buffer</b><br/>Cube 的输出，累加时也是输入"]
    L0C -- "FixPipe：可随路做格式与类型转换" --> GM3["<b>Global Memory 或 L1：Cube 的结果</b>"]
    SC["<b>Scalar 单元</b><br/>算地址、控流程，并把计算、搬运、同步指令发给各单元的指令队列"]
    SC -. "指令流与同步信号" .-> UB
    SC -. "指令流与同步信号" .-> L1
```

分离架构下这两条路分属两个核：AI Vector 核只有 MTE2、MTE3、Vector、Scalar 四个执行单元和 GM、UB 两种存储；AI Cube 核有 MTE1、MTE2、Cube、Scalar 四个执行单元，以及 L1、L0A、L0B、L0C、BT Buffer、Fixpipe Buffer 加 GM（L0C 的结果由 FixPipe 搬出）。

各级存储的实际容量随型号不同，官方[存储单元文档](https://www.hiascend.com/doc_center/source/zh/canncommercial/800/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0010.html)的说法是「不同类型的 AI 处理器，存储单元大小不同，开发者可通过 `GetCoreMemSize` 接口获取」——所以不要把某一款的容量当通用值，tile 大小也就不存在跨型号的推荐值。[第二章](#3-框架接入这条路从一次-python-调用到-ai-core)那个算子工程的 tiling 文件里，`GetCoreMemSize(UB, ubSize)` 正是这么用的。

**Vector 与 Cube 的张量计算以核内 buffer 为输入输出**——这一句是整个编程模型的根。CUDA 里 `c[i] = a[i] + b[i]` 之所以能直接写全局地址，是因为硬件用 cache 和访存流水把搬运隐藏了；昇腾把搬运交给 MTE 单元，而指挥 MTE 的是你的代码。于是 CUDA 里一个线程「直接读一个全局地址再加一下」的写法在 Ascend C 里不存在，取而代之的是 `CopyIn → Compute → CopyOut` 三段，和一套管理核内 buffer 与段间同步的队列。一句话概括两边的差别：**普通 CUDA elementwise 用线程直接发全局 load/store，Ascend C 的 Vector Add 用显式搬运把 GM 数据送进核内再做向量运算**。这是迁移里唯一的结构性差异；其余概念（多核切分、分块、双缓冲、host 侧 launch）在 CUDA 里都有对应物，只是名字和显式程度不同。

## 四、一个 Add 的全文

### 1. 先看数据怎么切

先把同一份 FP16 连续输入写成最小 CUDA kernel（[《访存合并与 elementwise kernel》的「实践：把 BF16 add 推到 90%」一节](/memory-coalescing-and-elementwise-kernels.html#八实践把-bf16-add-推到-90)用 BF16；这里换成 half，与官方样例的 dtype 对齐）：

```cpp title="CUDA 对照：每个线程加载两个 half 并写回一个 half"
#include <cuda_fp16.h>

__global__ void add_cuda(const half* x, const half* y, half* z, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] = __hadd(x[i], y[i]);
}
```

Ascend C 这边，这一行要拆成四级切分，先把四级的数字摆出来，后面读代码时每一行都能对上。下面按方法摘录官方 `KernelAdd`（方法体保持原样）：它包含 `kernel_operator.h`，类内有公开的 `Init`、`Process`，私有的三段方法及[第五章](#五tpipe-与-tque核内-buffer-的分配器与段间同步)的成员，类外入口见本章末尾；完整可编译工程而非独立代码片段在配套仓库 `vendor/`。

```cpp title="官方 Add 样例的编译期常量：总长度、核数、每核长度与 tile 划分"
constexpr int32_t TOTAL_LENGTH = 8 * 2048;                            // total length of data
constexpr int32_t USE_CORE_NUM = 8;                                   // num of core used
constexpr int32_t BLOCK_LENGTH = TOTAL_LENGTH / USE_CORE_NUM;         // length computed of each core
constexpr int32_t TILE_NUM = 8;                                       // split data into 8 tiles for each core
constexpr int32_t BUFFER_NUM = 2;                                     // tensor num for each queue
constexpr int32_t TILE_LENGTH = BLOCK_LENGTH / TILE_NUM / BUFFER_NUM; // separate to 2 parts, due to double buffer
```

六个常量就是这个算子的全部切分方案：16384 个 half，8 个核各 2048 个，每核再切成 `TILE_NUM * BUFFER_NUM = 16` 次、每次 128 个元素。注意 `TILE_LENGTH` 的定义里除了 `BUFFER_NUM`——这是样例的一个取舍：队列深度 2 的同时保持每核 buffer 总量不变，于是单次搬运的粒度减半。

把这四级画成一条数据的去向，并取第 3 号核的第 2 轮走一遍：

![官方 Add 样例的四级切分：16384 个 half 到 8 个核、16 轮、每轮 128 个](/img/in-post/ascend-cann-from-cuda-to-ascend-c-split.svg)

手算一次寻址就能检查是否重复乘了核偏移。第 3 号核的 GM 起点是 `3 * 2048 = 6144`，它第 2 轮处理 `[6400, 6528)`；第 7 号核的第 15 轮处理 `[16256, 16384)`，刚好止于总长度。`CopyIn` 里的 `progress * 128` 只能在本核视图上加一次，不能再乘 `GetBlockIdx()`——这是迁移时最容易犯的错，因为 CUDA 里 `blockIdx.x * blockDim.x + threadIdx.x` 把两级偏移写在同一行。

### 2. Init：绑 GM 与申请核内 buffer

```cpp title="Init：把 GM 指针按 block 偏移绑成 GlobalTensor，并向 TPipe 申请核内 buffer"
__aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    xGm.SetGlobalBuffer((__gm__ half *)x + BLOCK_LENGTH * AscendC::GetBlockIdx(), BLOCK_LENGTH);
    yGm.SetGlobalBuffer((__gm__ half *)y + BLOCK_LENGTH * AscendC::GetBlockIdx(), BLOCK_LENGTH);
    zGm.SetGlobalBuffer((__gm__ half *)z + BLOCK_LENGTH * AscendC::GetBlockIdx(), BLOCK_LENGTH);
    pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
    pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(half));
    pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(half));
}
```

`Init` 做两件事。第一件是**多核数据切分**：`GetBlockIdx()` 返回当前核的序号，乘上 `BLOCK_LENGTH` 就是这个核负责的那一段的起点。`SetGlobalBuffer(ptr, len)` 把一段 GM 地址包装成 `GlobalTensor`，之后 `xGm[offset]` 的下标都是**相对本核那一段**的——这一步等价于 CUDA 里 `const float* x_block = x + blockIdx.x * block_len;`，只是必须显式写出长度。

第二件是**核内 buffer 的预分配**：`pipe.InitBuffer(queue, num, bytes)` 向 `TPipe` 申请 `num` 块、每块 `bytes` 字节的空间给这个队列。三个队列各要 2 × 256 B，共 1536 B 的数据 buffer payload（不含其它资源与管理开销）。CUDA 侧的对应物是 `__shared__` 数组或动态 shared memory 的大小——都是编译期/启动期定下的核内空间预算。

### 3. Process 与搬入、计算、搬出三段

```cpp title="Process：把每核的工作切成 16 轮搬入、计算、搬出"
__aicore__ inline void Process()
{
    int32_t loopCount = TILE_NUM * BUFFER_NUM;
    for (int32_t i = 0; i < loopCount; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}
```

这个循环读起来像完全串行：搬进来、算、搬出去，再搬下一块。实际的重叠不在这段代码里，而在队列的深度（第五、六章）。

```cpp title="CopyIn：申请 LocalTensor、让搬运单元把一个 tile 从 GM 搬进核内、入队"
__aicore__ inline void CopyIn(int32_t progress)
{
    AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
    AscendC::LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
    AscendC::DataCopy(xLocal, xGm[progress * TILE_LENGTH], TILE_LENGTH);
    AscendC::DataCopy(yLocal, yGm[progress * TILE_LENGTH], TILE_LENGTH);
    inQueueX.EnQue(xLocal);
    inQueueY.EnQue(yLocal);
}
```

`AllocTensor` 从队列预分配的空间里拿一块，得到一个 `LocalTensor`——核内张量，计算单元能读写的东西。`DataCopy(dst, src, count)` 是搬运指令：这里 `src` 是 `GlobalTensor` 的一个切片，`dst` 是 `LocalTensor`，于是它是一次 GM → 核内的搬运。`EnQue` 把这块数据交给队列，表示「搬运已经发出，谁要用它请去 `DeQue`」。

```cpp title="Compute：从队列取出两个输入、在核内做向量加、把结果入队并释放输入"
__aicore__ inline void Compute(int32_t progress)
{
    AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
    AscendC::LocalTensor<half> yLocal = inQueueY.DeQue<half>();
    AscendC::LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
    AscendC::Add(zLocal, xLocal, yLocal, TILE_LENGTH);
    outQueueZ.EnQue<half>(zLocal);
    inQueueX.FreeTensor(xLocal);
    inQueueY.FreeTensor(yLocal);
}
```

`EnQue` / `DeQue` 表达生产者到消费者的数据依赖，让消费者的计算不能早于输入搬运完成。它不是 CUDA 的 block 全体线程栅栏，也不能把 C++ 方法返回理解成所有设备操作已同步完成。`Add(dst, src0, src1, count)` 是 Vector 单元上的向量加，一条 API 处理 `count` 个元素，不需要写 `for` 循环，也没有「每个线程算一个元素」的概念。算完 `EnQue` 输出、`FreeTensor` 还回两个输入的空间——这是 buffer 生命周期管理；`FreeTensor` 交还使用权，正确的依赖链还必须防止后续搬运在先前消费者完成前覆盖这块空间。

```cpp title="CopyOut：取出结果、搬回 GM、释放核内空间"
__aicore__ inline void CopyOut(int32_t progress)
{
    AscendC::LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
    AscendC::DataCopy(zGm[progress * TILE_LENGTH], zLocal, TILE_LENGTH);
    outQueueZ.FreeTensor(zLocal);
}
```

对称的一段：`DataCopy` 的目标是 `GlobalTensor` 的切片，于是方向变成核内 → GM。

### 4. kernel 入口与 host 侧的启动包装

```cpp title="kernel 入口及 host 侧启动包装"
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    KernelAdd op;
    op.Init(x, y, z);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
void add_custom_do(uint32_t blockDim, void *stream, uint8_t *x, uint8_t *y, uint8_t *z)
{
    add_custom<<<blockDim, nullptr, stream>>>(x, y, z);
}
#endif
```

入口函数签名里的 `__global__` 和 `<<<>>>` 让 CUDA 读者有宾至如归感，但要当心三处：

1. `__aicore__` 表示这段代码跑在 AI Core 上；
2. `GM_ADDR` 是 GM 地址，不是 `half*`（类型转换在 `Init` 里做）；
3. `<<<blockDim, nullptr, stream>>>` 的三个参数是**核数、保留参数、stream**，没有「block 内多少线程」这一项。

这个包装函数只在非 CPU 调试时编译——CPU 调试走另一条路（[第七章](#七host-侧与三种运行模式)）。

## 五、TPipe 与 TQue：核内 buffer 的分配器与段间同步

### 1. 三个声明：TPipe、TQue 与 LocalTensor

类成员那几行是整个编程模型的声明式部分：

```cpp title="KernelAdd 的成员：一个 TPipe、三个 TQue、三个 GlobalTensor"
AscendC::TPipe pipe;
AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
AscendC::GlobalTensor<half> xGm;
AscendC::GlobalTensor<half> yGm;
AscendC::GlobalTensor<half> zGm;
```

- **`TPipe`** 是核内存储的分配器，本样例在每个逻辑 block 的 KernelAdd 实例中持有一个。`InitBuffer` 从它管理的空间里划给各个队列。
- **`TQue<position, depth>`** 是一个有位置属性和深度的队列，下面两小节各讲它的一个参数。
- **`LocalTensor`** 是从队列里取出的那块数据的句柄，带元素类型。

**逻辑位置说的是角色，不是存储。** 位置参数是 Ascend C 的**逻辑位置**（TPosition），写代码时说的是「这块数据在流水里扮演什么角色」，映射到哪块片上存储由它和架构一起决定：

| 逻辑位置 | 角色 | 映射到的物理存储 |
|---|---|---|
| `VECIN` | Vector 计算的搬入侧 | Unified Buffer |
| `VECOUT` | Vector 计算的搬出侧 | Unified Buffer |
| `VECCALC` | Vector 计算的临时变量（用 `TBuf` 声明，不排队） | Unified Buffer |
| `A1` / `B1` | Cube 的左右矩阵，从 GM 搬进来的那一级 | L1 Buffer |
| `A2` / `B2` | Cube 指令直接吃的左右矩阵 | L0A / L0B Buffer |
| `CO1` | Cube 的累加结果 | L0C Buffer |

Table: Ascend C 的逻辑位置与它们映射到的物理存储

所以 `VECIN` 和 `VECOUT` 这两个队列的 buffer 落在同一块 UB 上，分开写只是因为它们在流水里一个是上游、一个是下游。[第二章](#3-框架接入这条路从一次-python-调用到-ai-core)提到的 `sgmv_shrink` 里，中间累加用的是 `TBuf<AscendC::QuePosition::VECCALC>`——不排队、不参与 `EnQue` / `DeQue`，只是从 UB 里要一块能反复写的空间。

**深度与块数是两个参数。** 模板参数 `depth` 描述这个队列的排队能力，`InitBuffer(queue, num, bytes)` 的 `num` 决定实际分配几块 buffer。本样例把两者都设成 2，读起来像一个东西，但它们不是：换个写法完全可以是深度 2、只分配 1 块。真实算子里也常见 `BUFFER_NUM = 1`——`vllm-ascend` 的 `sgmv_shrink` 就是，输入队列只有一块，靠别的方式重叠。

### 2. 两对调用各挡住哪一种依赖

`TQue` 身上有两个职责，分开看才不容易混：

1. **空间管理**：`AllocTensor` / `FreeTensor` 是一对，像一个固定块大小的小型分配器；
2. **执行序约束**：`EnQue` / `DeQue` 是一对，表达「生产者发出的搬运必须在消费者使用前完成」。

这两对不是风格上的对称，而是对应两类不同的数据依赖。官方[编程范式文档](https://www.hiascend.com/doc_center/source/zh/canncommercial/800/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0016.html)把它们展开成了硬件同步指令：`EnQue` 发一个 set 信号、`DeQue` 发一个 wait 并等它，解决的是对内存的**写后读**（搬运还没写完，计算就来读）；`AllocTensor` 发 wait 等这块内存被读完、`FreeTensor` 发 set 通知可以重复写，解决的是**读后写**（上一轮的消费者还在读，下一轮的搬运就来覆盖）。跟着一块 buffer 走一圈，四个调用各自卡在哪里：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：输入队列里一块 buffer 的一生，以及四个调用各自挡住哪一种依赖
flowchart TB
    A["<b>空闲：队列里的一块 256 B 空间</b><br/>Init 时由 pipe.InitBuffer 划出，整个 kernel 期间复用"]
    A -- "AllocTensor：等这块的上一位读者读完（读后写）" --> B["<b>已分配：拿到 LocalTensor 句柄</b><br/>CopyIn 可以把它当搬运目标"]
    B -- "DataCopy 发给 MTE2，搬一个 tile 进来" --> C["<b>正在写入</b><br/>搬运单元在干活，Scalar 已经去发下一条指令"]
    C -- "EnQue：发 set 信号，宣布这块交给下游" --> D["<b>在队列里待取</b>"]
    D -- "DeQue：等 set 才继续（写后读）" --> E["<b>被 Compute 读取</b><br/>Vector 单元以它为源操作数做 Add"]
    E -- "FreeTensor：发 set，宣布可以重复写" --> A
```

> [!NOTE] Java 经验参照：容量为 2 的阻塞队列
> 把 `CopyIn` 和 `Compute` 想成两个线程、`TQue` 想成它们之间的 `ArrayBlockingQueue`，`BUFFER_NUM` 就是队列容量：容量 1 时生产者放一个就得等消费者取走，两边几乎串行；容量 2 时生产者可以提前备好下一块，两边才真正重叠。对得上的是「容量决定能不能重叠」这件事。对不上的有两处：Java 队列里传的是对象引用，用完由 GC 回收，这里传的是固定块 buffer 的**使用权**，必须自己 `FreeTensor` 还回去（这正是 `AllocTensor` 要等上一位读者读完的原因）；Java 的两端是两个线程，这里的两端是同一串指令被 Scalar 发给不同的硬件单元（搬运给 MTE、计算给 Vector）。

### 3. 它不是 warp，也不是 stream

warp 是 32 个线程的调度单位，Ascend C 里没有对应物（线程在这个模型里不存在）；stream 是 host 侧的任务队列，对应的是 `aclrtStream`。`TQue` 管的是单个核内部一段 buffer 的生命周期和两段代码之间的次序，用于理解的 CUDA 类比是**一块显式暂存区加生产者/消费者同步**，但它不等价于 block 全体线程参加的 `__syncthreads()`——或者 Hopper 上 producer/consumer warp specialization 里的那个 mbarrier。

### 4. 这些对象谁分配、在哪、活多久

容易混的地方是「谁分配、在哪一级存储、活多久、谁看得见」——本篇的 Add 里三个队列各 2 块、每块 128 个 half：

| 对象 | 谁分配、何时产生 | 在哪一级存储 | 活多久 | 谁看得见 |
|---|---|---|---|---|
| 输入输出数据 | host 侧 `aclrtMalloc` + `aclrtMemcpy`，kernel 里 `SetGlobalBuffer` 绑成 `GlobalTensor` | Global Memory（核外） | 整个 kernel，由 host 释放 | 所有核都看得见同一块，各自按 `GetBlockIdx()` 偏移 |
| `TPipe` 对象 | kernel 里的成员，随算子类构造 | 核内存储的管理者本身 | kernel 执行期间 | 本核 |
| 队列的 buffer 块 | `Init` 里 `pipe.InitBuffer(queue, 2, 256)`，一次划定 | Unified Buffer | kernel 执行期间，反复复用 | 本核 |
| `LocalTensor` | `AllocTensor` 从队列里取一块，或 `DeQue` 拿到上游交来的一块 | Unified Buffer（逻辑位置 `VECIN` / `VECOUT`） | 到 `FreeTensor` 为止 | 本核，只有核内计算单元能读写 |
| 段间同步信号 | `EnQue` / `DeQue` 与 `AllocTensor` / `FreeTensor` 展开出来的 set / wait 指令 | 硬件的事件同步机制 | 一对 set–wait 之间 | 本核的各执行单元 |
| tiling 结构体 | host 侧按 shape 与型号算好，拷到设备上（Add 里退化成编译期常量） | GM，kernel 读进核内 | kernel 执行期间，只读 | 所有核 |
| L0A / L0B / L0C 上的分块（仅 Cube 路径） | `Matmul` 对象按 tiling 自己管 | L1 与 L0 Buffer | 一次 `Iterate` 之内 | 本核 |

Table: 本篇几个对象的分配者、所在存储、寿命与可见范围

## 六、切分：block、tile、双缓冲、尾块与对齐

### 1. 核间划分：`blockDim` 不是 CUDA 的 block

host 侧 `uint32_t blockDim = 8;`，kernel 侧 `GetBlockIdx()` 返回 0–7。这里的 `block` 是**核间划分的逻辑任务**（本篇只讨论纯 Vector Add），不是 CUDA 里「一个 block 的若干线程」。按官方[核函数文档](https://www.hiascend.com/doc_center/source/zh/canncommercial/800/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0014.html)，它是逻辑核的概念，取值范围 `[1, 65535]`，一般设成物理核数或其倍数；纯 Vector 算子设的是启动多少个 AIV 实例，纯 Cube 算子设的是多少个 AIC 实例，Vector/Cube 融合算子按「几个 AIV 加一个 AIC」的组合数来设，这时逻辑核数不能超过物理核数。物理核数本身由 `GetCoreNumAiv` / `GetCoreNumAic` 查，`GetBlockIdx()` 不是物理核 ID 的查询接口。所以：

| CUDA | Ascend C | 说明 |
|---|---|---|
| `gridDim.x` | `blockDim`（launch 参数） | 都是「切成几份」 |
| `blockIdx.x` | `GetBlockIdx()` | 都是「是第几份」 |
| `blockDim.x` / `threadIdx.x` | 无对应物 | 核内并行由 Vector API 的向量长度表达 |

Table: CUDA 与 Ascend C 的并行维度对照

一个直接后果是：CUDA kernel 里常见的 `int i = blockIdx.x * blockDim.x + threadIdx.x;` 在迁移时不是改个变量名的事，而是整段循环结构要换成「本核的一段 + 段内分块」。

### 2. 核内分块：tile 大小的约束

每核 2048 个元素为什么要切成 16 次、每次 128 个，而不是一次搬完？和[《GEMM——从 naive 到分块》的「tile 取多大」一章](/gemm-from-naive-to-tiled.html#九tile-取多大)选 tile 大小一样，是容量与流水的取舍：

- 核内 buffer 的容量有上限，一次搬入的量必须放得下，而且三个队列要共享这个预算；
- 队列深度大于 1 时，同一队列的多块数据同时占用空间，单块就得更小；
- 块太小则每次搬运的字节数太少，搬运单元的效率下降、循环与同步的开销占比上升。

这个样例把 `TILE_LENGTH` 定成 128 个 half（256 B）是教学取值，不是性能建议。**选 tile 大小必须按目标型号的 buffer 容量和实测来定**，不存在跨型号的推荐值。

### 3. 双缓冲：为什么它能重叠，以及它不保证什么

`BUFFER_NUM = 2` 是这个样例里唯一的「性能」开关：队列深度为 2 时，`CopyIn(i+1)` 的 `AllocTensor` 可以拿到另一块空间——因为 `Compute(i)` 用的那块还没还、但空间不只一块——于是第 `i+1` 轮的搬运可以在第 `i` 轮的计算还在进行时就发出。搬运由 MTE 单元执行、计算由 Vector 单元执行，两者是不同的硬件单元，因此**可能**在时间上重叠：

```mermaid
%% 图：两个输入 buffer 的复用依赖，不代表实测时间线
flowchart LR
    A["buffer 0：搬入 tile i"] --> B["Vector：计算 tile i"]
    C["buffer 1：搬入 tile i+1"] --> D["Vector：计算 tile i+1"]
    A -. "不同 buffer，允许提交后续搬运" .-> C
    B --> E["buffer 0 可复用：搬入 tile i+2"]
    B --> O["输出 buffer：搬回结果 i"]
```

图中只画数据与复用依赖，不代表实测时间或固定串行顺序。GM→UB 与 UB→GM 也不是同一个搬运方向；即使输入只有一个 buffer，不同输出队列的搬出也未必与下一次搬入完全串行。

{% include anim.html name="ascend-cann-from-cuda-to-ascend-c-tque-steps" title="inQueueX 两块 buffer 的 set / wait 怎样放行、怎样挡住的逐步演示（缩小为前 3 个 tile，只讲依赖不画耗时）" %}

**边界**：

- 重叠的前提是两个单元都有活干。搬运远长于计算（大尺寸流式 Add 常见的情况；这个固定小样例也可能主要受启动与 cache 影响）时，加深队列只能把计算藏进搬运，总时间仍由搬运决定——和[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)「到了带宽墙只能减字节」是同一条道理；
- 深度加倍要么占用更多核内空间，要么（像这个样例）把单块变小；单块变小本身可能降低搬运效率；
- 因此「开双缓冲一定更快」是错的。要知道它在某个算子上值不值，得按[第七章](#七host-侧与三种运行模式)的方式用 msprof 测。

### 4. 尾块与对齐：这个样例回避了的问题

样例的 shape 是写死的 `8 * 2048`：能被核数整除，每核能被 tile 整除，没有尾块。真实算子不能这样假设，泛化时至少要处理三件事：

- **核间不整除**：`n` 不是核数的整数倍时，前若干核多分一个块，或最后一个核处理余数；
- **核内不整除**：最后一个 tile 不足 `TILE_LENGTH`，分别记录有效长度与合法搬运长度，不能只把 `DataCopy` 的 count 改成余数；
- **对齐**：搬运指令对起止地址与长度有对齐要求，把一个非整数倍长度直接当最后一块搬，可能既不合法也不高效；若按对齐粒度补齐，必须在 host 分配/初始化真实 padding，不能把 count 向上取整后越过原张量读写；也可以按型号选择支持非对齐搬运的 API，或单独实现尾块路径。该版本样例的 256 B 搬运长度与偏移均为 32 B 的整数倍。

把样例的 `8 * 2048` 换成 10,000 个 half，用这个样例的参数（8 核、tile 128）手算一遍：

| 量 | 值 | 怎么来的 |
|---|---:|---|
| 总长度 | 10,000 | 假设的输入 |
| 核数 | 8 | `blockDim` |
| 每核元素数 | 1,250 | 10,000 / 8，这一级刚好整除 |
| 整 tile 轮数 | 9 | 1,250 / 128 取整 |
| 尾块元素数 | 98 | 1,250 − 9 × 128 |
| 尾块字节数 | 196 | 98 × 2 |
| 32 B 对齐后 | 112 个 half（224 B） | 196 向上取到 32 的倍数，再换回元素数 |

Table: 10,000 个 half、8 核、tile 128 时的尾块算术

两个数字在这里是硬的。一是 32 B：官方[计算单元文档](https://www.hiascend.com/doc_center/source/zh/canncommercial/800/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0009.html)写明 Vector 的源数据与目标数据都要求存放在 Unified Buffer 中，指令的首地址和操作长度「通常要求 32B 对齐，具体对齐要求参考 API 的约束描述」；硬件搬运的基本单位 datablock 也是 32 B。二是「不能只把 count 改成余数」的后果：`DataCopy` 的[普通数据搬运接口说明](https://www.hiascend.com/doc_center/source/zh/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0102.html)要求 `calCount * sizeof(T)` 按 32 B 对齐，**不对齐时搬运量会对 32 B 向下取整**——传 98 个 half（196 B）进去，实际只搬 192 B 即 96 个元素，最后 2 个元素悄悄丢了，结果错但程序不报错。所以尾块要么补齐到 112 个元素并保证那 14 个位置在 host 侧真实分配过，要么走非对齐搬运接口 `DataCopyPad`（[API 说明](https://www.hiascend.com/doc_center/source/zh/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0265.html)，通路是 GM ↔ VECIN/VECOUT，按字节给长度），要么为尾块单独写一条路径。

真实算子长什么样？`vllm-ascend` 的 `csrc/kernels/sgmv_shrink.cpp` 是个现成的例子——同样是一个 Ascend C 的 Vector 算子，`TILE_LENGTH` 和搬出方式都按型号分了两支：

```cpp title="vllm-ascend 的 sgmv_shrink：tile 大小与搬出接口都按型号分支"
static constexpr uint64_t BUFFER_NUM = 1;
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
    // 7680 keeps the total UB footprint ... at ~120 KB so it also fits Atlas
    // 310P. A single tile still covers the common hidden sizes (e.g. 2560).
    static constexpr uint64_t TILE_LENGTH = 7680;
#else
    static constexpr uint64_t TILE_LENGTH = 11776;  // optimal performance tile length
#endif

// CopyOut 里：
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
    // Plain DataCopy is used on Atlas 310P, where DataCopyPad is not
    // supported and this store is the only way the LoRA delta reaches GM.
    uint16_t blockLen = static_cast<uint16_t>(maxLoRARank_ * sizeof(Y_T) / 32);
    DataCopy(yOutGm_[maxLoRARank_ * idx], yOutLocal, {1, blockLen, 0, 0});
#else
    uint16_t blockLen = static_cast<uint16_t>(maxLoRARank_ * sizeof(Y_T));
    DataCopyPad(yOutGm_[maxLoRARank_ * idx], yOutLocal, {1, blockLen, 0, 0});
#endif
```

三处和本篇的样例对得上：

- **tile 大小按 UB 容量倒推**，不是拍一个数：`__CCE_AICORE__ == 200` 这一支（Atlas 310P）把 `TILE_LENGTH` 压到 7680，注释写明是为了让这个 kernel 的 UB 总占用落在约 120 KB，能塞进 310P；
- **`BUFFER_NUM = 1`**：这个算子没开双缓冲，印证上一节「开双缓冲不一定更快」——它把 UB 预算全给了单块的大小；
- **尾块的两条路在同一个文件里**：310P 上没有 `DataCopyPad`，只能用普通 `DataCopy` 并把长度按 32 B 换算成 block 数；别的型号直接用 `DataCopyPad` 按字节给长度。这正是上面说的「要么补齐、要么用 `DataCopyPad`、要么单独写一条路径」，真实算子是**三条路按型号都写上**。

这三件事在 CUDA 里对应的是 `if (i < n)` 这一行边界检查加上向量化访存的尾部处理（[《访存合并与 elementwise kernel》的「对齐要求、reinterpret_cast 与尾部处理」一节](/memory-coalescing-and-elementwise-kernels.html#3-对齐要求reinterpret_cast-与尾部处理)）。差别在于：CUDA 的逐线程边界判断并不能原样替代批量搬运的边界设计。某些昇腾型号支持 Scalar 读写 GM，但那不等于本 Vector 样例自动具有通用尾块路径；是否采用带 padding 的搬运接口或其它路径，必须核对型号和版本。配套工程的 README 列了一组必须覆盖的输入（`n = 0 / 1 / 127 / 129 / 16385`、非连续、改 dtype）——都不在官方样例的支持范围内。

## 七、host 侧与三种运行模式

### 1. AscendCL 与 CUDA 运行时逐个对应

host 侧（`vendor/main.cpp`）的 NPU 分支与 CUDA 程序几乎逐行对应：

| CUDA | AscendCL | 作用 |
|---|---|---|
| `cudaSetDevice` | `aclInit` + `aclrtSetDevice` | 初始化与选设备 |
| `cudaStreamCreate` | `aclrtCreateStream` | 创建流 |
| `cudaMallocHost` / `cudaMalloc` | `aclrtMallocHost` / `aclrtMalloc` | host / device 分配 |
| `cudaMemcpy` | `aclrtMemcpy` | 拷贝，方向由枚举指定 |
| `kernel<<<...>>>` | `add_custom_do(...)` → `<<<blockDim, nullptr, stream>>>` | 启动 |
| `cudaStreamSynchronize` | `aclrtSynchronizeStream` | 等待 |
| `cudaFree` | `aclrtFree` / `aclrtFreeHost` | 释放 |

Table: host 侧 API 对照（CUDA 与 AscendCL）

### 2. 三种运行模式

三种运行模式是昇腾侧开发体验里和 CUDA 差别最大、也最实用的一点。`run.sh -r {cpu,sim,npu}` 用同一份 kernel 源码选择构建与运行路径（sim / npu 共用设备编译配置）：

| 模式 | 怎么跑 | 能回答什么 | 不能回答什么 |
|---|---|---|---|
| CPU 调试 | 宿主机 CPU 上执行，`ICPU_RUN_KF` 宏启动，`AscendC::GmAlloc` 代替设备内存 | 逻辑对不对，可以用 gdb、printf | 任何性能问题 |
| 仿真 | 指令级仿真器，`msprof op simulator` 可取时间线 | 流水是否重叠、指令级行为 | 不等于真机时间 |
| NPU | 真机，`msprof op` 取性能数据 | 正确性与性能 | 需要匹配型号的硬件与驱动 |

Table: Ascend C 的三种运行模式及各自能回答的问题

CUDA 侧没有「同一份 kernel 直接在 CPU 上单步」的标准做法（`cuda-gdb` 是在设备上调试），这条路对写第一个算子的人很友好。但要注意两点：CPU 调试可按 `blockDim` 执行逻辑块、检查结果，但**不能据此证明真实多核并发与硬件同步正确，更不能用它的耗时谈性能**；`ASCENDC_CPU_DEBUG` 宏切换的是 host 侧代码路径，所以两种模式下 `main.cpp` 走的是不同分支。

有匹配的 CANN 开发环境时，三种模式都由官方样例的 `run.sh` 一个参数切换：

```bash title="有 CANN 时切换三种运行模式"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash run.sh -r cpu -v Ascend910B1   # 也可以 -r sim / -r npu，SoC 按实际型号改
```

`run.sh` 会重建工程并生成随机正数输入，所以**先编译、再写确定性输入、再直接执行产物**，不要重跑会覆盖输入的 `run.sh`；测性能用 `RUN_WITH_TOOLCHAIN=1` 进入脚本的 `msprof op` 路径，另加 warmup、重复与设备侧计时，分开 H2D/D2H、kernel 与端到端耗时，并报告 SoC、CANN 版本、输入与编译配置——单次小 Add 的 profiler 时间不是稳定的带宽 benchmark。完整命令和要覆盖的输入（signed / zeros / tile 与 block 边界）见配套工程的 README。

### 3. tiling 为什么放在 host 侧

Add 的切分是编译期常量，所以样例里看不出 tiling 的分量。真实算子的 shape 在运行时才知道，于是切分方案（用几个核、每核几块、每块多大、尾块怎么办）由 host 侧根据 shape 与芯片规格算好，打包成一个结构体传给 kernel。[第八章](#八从-add-到-matmulcube-与高阶-api)的 Matmul 样例就是这样做的：host 侧调 tiling API 生成 `TCubeTiling`，拷到设备上，kernel 再读出来。CUDA 侧的对应物是「host 侧按 shape 选 kernel 配置或模板实例」——同一件事，只是昇腾侧把它固化成了 API 与结构体。

## 八、从 Add 到 Matmul：Cube 与高阶 API

### 1. 多出来的两级存储与一套布局要求

Add 只用到 Vector。GEMM 要用 Cube，数据流从 `GM → UB → GM` 变成 `GM → L1 → L0A/L0B → Cube → L0C → FixPipe → GM`。如果照[第四章](#四一个-add-的全文)的方式手写，要管的 buffer 从 1 层变成 3 层，还要处理 Cube 对分形布局的要求——这正是 Ascend C 提供高阶 API 的原因。[同一 tag 的官方 Matmul 样例](https://gitee.com/ascend/samples/tree/v0.2-8.0.0.beta1/operator/ascendc/0_introduction/11_matmul_kernellaunch/MatmulInvocationNeo)的 kernel 主体是这样的：

```cpp title="Matmul 样例的 kernel 主体：注册 Matmul 对象、设置 A/B/尾块、迭代输出"
Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, A_T>,
       MatmulType<AscendC::TPosition::GM, CubeFormat::ND, B_T>,
       MatmulType<AscendC::TPosition::GM, CubeFormat::ND, C_T>> mm;
REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling);
mm.SetTensorA(gmA, isTransA);
mm.SetTensorB(gmB, isTransB);
mm.SetTail(tailM, tailN);
mm.IterateAll(gmC);
mm.End();
```

对照[《Tensor Core GEMM（下）——Hopper 与 CUTLASS》的「读一个 Hopper 实例：vLLM 的量化 GEMM」一节](/tensor-core-gemm-hopper-and-cutlass.html#3-读一个-hopper-实例vllm-的量化-gemm)读这段：模板参数里 `TPosition::GM` + `CubeFormat::ND` + dtype 描述三个矩阵「在哪、什么布局、什么类型」，和 CUTLASS 3.x 的 GEMM 模板参数（layout、element type、arch tag）是同一类信息；`tiling` 里的 `singleCoreM/N`、`baseM/baseN` 描述每核任务与基本分块，可与 CUTLASS 的分层 tile 思路类比，但不能把 `baseM/baseN` 机械等同于 WarpShape。`IterateAll` 把「按 K 维迭代、累加在 L0C、结果经 FixPipe 写出」这套循环收进了一次调用——换 CUDA 的话，相当于直接用 CUTLASS 的 collective API 而不是自己写 `mma.sync` 的主循环。

### 3. host 侧的 tiling：按 shape 与型号算配置

host 侧的 tiling 给出了「按 shape 算配置」的具体形态：

```cpp title="Matmul 样例的 host 侧 tiling：按 SoC 规格与 shape 生成 TCubeTiling"
auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(socVersion);
MultiCoreMatmulTiling tilingApi(*ascendcPlatform);
tilingApi.SetDim(usedCoreNum);
tilingApi.SetAType(leftPosition, leftFormat, leftDtype, isTransA);
tilingApi.SetBType(rightPosition, rightFormat, rightDtype, isTransB);
tilingApi.SetCType(resultPosition, resultFormat, resultDtype);
tilingApi.SetOrgShape(M, N, K);
tilingApi.SetShape(M, N, K);
tilingApi.SetFixSplit(baseM, baseN, -1);
tilingApi.GetTiling(tilingData);
```

注意 `GetInstance(socVersion)`：切分方案依赖**具体型号**的核数与 buffer 容量。这是和 CUDA 侧 `cudaGetDeviceProperties` 之后按 SM 数与 shared memory 上限调参一样的事，只是昇腾侧把它做成了 tiling API 的必要输入——也因此，昇腾算子的一份 tiling 换型号就要重算。

高阶 API 还有一层含义：kernel 侧的 `Matmul` 对象自己管 L1/L0 的 buffer 与流水，意味着[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html)与[《Tensor Core GEMM（下）——Hopper 与 CUTLASS》](/tensor-core-gemm-hopper-and-cutlass.html)那种「自己调 tile 大小与双缓冲深度」的优化空间，在这里变成了「调 tiling 参数」。手写 Cube 流水当然可行，但那是另一篇的内容。

## 九、概念映射总表与迁移清单

### 1. 概念映射总表

把前面几章压成一张表：

| CUDA 概念 | 昇腾侧 | 迁移性质 |
|---|---|---|
| `gridDim` / `blockIdx` | `blockDim` / `GetBlockIdx()` | 一对一 |
| host 运行时与 stream | AscendCL 与 `aclrtStream` | 一对一 |
| Global Memory | GM，`GM_ADDR` | 一对一 |
| Tensor Core | Cube 单元 | 功能角色类比，不是指令或布局一对一 |
| cuBLAS / CUTLASS | host 算子库 / kernel 内 `Matmul` API | 先区分 host 调用与 kernel 内库对象 |
| shared memory 分块 | `TPipe` + `TQue` + `LocalTensor` | 要改写：显式搬运三段 |
| `__syncthreads()` | `EnQue` / `DeQue` 的次序约束 | 要改写：粒度是一块数据 |
| 向量化访存（`float4`） | `DataCopy` 的长度与对齐要求 | 要改写 |
| 边界检查 `if (i < n)` | tiling 的尾块与对齐处理 | 要改写：本样例未提供通用尾块路径 |
| `cp.async` 双缓冲 | 队列深度 `BUFFER_NUM` | 要改写（概念相同） |
| Nsight Compute | msprof | 要改写（指标体系不同） |
| `threadIdx` / warp / shuffle | 无对应物 | 没有对应物：核内并行由向量 API 表达 |
| 自动 cache 与显式暂存区 | `GlobalTensor` 不代表绕过硬件 cache；UB/L1 Buffer 需显式管理 | 不能把两边的 L1/L2 按同名等同 |
| `__ldg` / 直接读全局地址做计算 | 必须先 `DataCopy` 进核内 | 没有对应物 |

Table: CUDA 与 Ascend C 的概念映射

### 2. 最小迁移清单

按本篇的顺序：

1. 确认算子落在 Vector 还是 Cube，以及目标型号是耦合还是分离架构（[第三章](#三ai-corevectorcube-与核内的存储层次)）；
2. 把「每线程一个元素」的循环改成「本核一段 + 段内分块」（[第四章](#四一个-add-的全文)、[第六章](#六切分blocktile双缓冲尾块与对齐)）；
3. 把隐式的访存改成 `CopyIn / Compute / CopyOut` 三段，并为每段数据定好 `TQue` 的位置与深度（[第四章](#四一个-add-的全文)、[第五章](#五tpipe-与-tque核内-buffer-的分配器与段间同步)）；
4. 把 shape 相关的切分从编译期常量挪到 host 侧 tiling，处理不整除与对齐（[第六章](#六切分blocktile双缓冲尾块与对齐)、[第七章](#七host-侧与三种运行模式)）；
5. 先用 CPU 调试过正确性，再上仿真看流水，最后在真机上测性能（[第七章](#七host-侧与三种运行模式)）；
6. 正确性验收要逐元素比对，不要只看「误差比例在容限内」。官方样例的验证脚本允许一定比例的元素不匹配，配套工程另给了一个严格的逐元素验证器。

### 3. 本篇的验证做到哪一步

固定 Add 的逻辑账本是 $$16384$$ 次加法、每元素两读一写各 2 B，共 $$98304$$ B，算术强度 $$1/6$$ FLOP/B。它是程序的逻辑流量，不保证每次都从 HBM 取数；小输入受 cache 和 launch 影响，不能用这三个数冒充测出的 HBM 带宽。

配套工程里，普通机器可以执行：

```bash title="不依赖 CANN 的分块合同检查"
python3 reference.py audit
```

下面是真实的 **NumPy 账本输出，不是 Ascend C kernel 输出**：

```text title="固定 shape 的覆盖、资源与流量检查结果"
signed: NumPy tiling covers 16384 elements exactly once
zeros: NumPy tiling covers 16384 elements exactly once
boundaries: NumPy tiling covers 16384 elements exactly once
unsupported shape/stride: rejected
block=2048, tile=128, iterations=16, queue_payload_bytes=1536
logical_global_bytes=98304, flops=16384, intensity=1/6
NumPy contract check only; no Ascend C compilation or execution
```

写作环境没有 CANN 也没有昇腾硬件，所以本篇只做了三件事：

1. 逐文件原样收录官方样例并核对内容；
2. 用一个 NumPy 账本复核切分契约（8 核 × 2048、16 轮 × 128、覆盖恰好一次、1536 B 队列占用、98304 B 逻辑读写量、算术强度 1/6），顺带验证不支持的 shape 与非连续输入被拒绝；
3. 对新增 Python 跑 ruff 与 mypy。

**没有**编译、没有 CPU 调试、没有仿真、没有真机，所以本篇不给任何昇腾侧的性能数字；配套 README 写明了有 CANN 时该怎么跑这三种模式，以及性能测试该怎么做。

## 十、昇腾上的其他写法：triton-ascend、TileLang 与 CATLASS

前九章只走了一条路：手写 Ascend C。[《Kernel DSL 的版图——同一个 GEMM 的九种写法》](/kernel-dsl-landscape-one-gemm-nine-ways.html)在 NVIDIA 这边数出九种写法，昇腾这边也不止一种——而且是同样三类：对标 CUTLASS 的 C++ 模板库、把 Triton 编过来、以及 TileLang 这样的块级 DSL。这一章把它们各自的入口、成熟度和限制说清楚，最后对回那张版图。

> [!NOTE] 这一章的版本不跟系列的统一版本表
> 系列其余各篇统一钉在一组版本上（vLLM v0.35.0、TileLang 0.1.12 等）。这一章讲的三个项目在昇腾上的支持都比那组版本新：TileLang 的昇腾后端要 v0.1.15 以上，`triton-ascend` 与 `vllm-ascend` 走的是华为云 nightly 构建。所以下面每一项各自标版本，不套系列的版本表。

### 1. triton-ascend：Triton kernel 的 kernel 体基本不用改

`triton-ascend` 是 Triton 的昇腾后端，仓库在 [`triton-lang/triton-ascend`](https://github.com/triton-lang/triton-ascend)（早期在 gitee、gitcode 上，3.2.1 起迁到 GitHub），最新发布版 v3.6.0.post4（2026-12-28），PyPI 包名 `triton-ascend`。它按 Triton 上游的 third-party backend 机制接进去，代码在 `third_party/ascend/`，和 CUDA、AMD 后端同级。支持 Atlas A2 / A3 产品与 Ascend 950PR&DT。`vllm-ascend` v0.35.0rc1 的 `requirements.txt` 钉的是 `triton-ascend===3.6.0+dev20261215`，这条线不在 PyPI 上，要从华为云的 nightly 索引装。

迁移一个 Triton kernel 要改什么？官方迁移指南的说法是**先别动 kernel 体**：

> "1. Add `import torch_npu` to the Python file. 2. Find `device="cuda"` … change them to `device="npu"` … 5. Keep the Triton kernel body unchanged at first, and use NPU tensors to verify compilation and correctness."

改的是宿主代码。真正要重新适应的是约束，而且这些约束前面几章都见过：

| 限制 | 本篇哪一章讲过同一件事 |
|---|---|
| 优先用一维 grid；二维会被合并成一维 | [六.1](#1-核间划分blockdim-不是-cuda-的-block)：`blockDim` 是核数，核内没有线程维度 |
| `coreDim` 不能超过 65535 | [六.1](#1-核间划分blockdim-不是-cuda-的-block)：逻辑核号的取值范围 `[1, 65535]` |
| Vector 算子要求 32 B 访存对齐，Cube-Vector 融合算子要求 512 B | [六.4](#4-尾块与对齐这个样例回避了的问题)：`DataCopy` 的 32 B 对齐 |
| UB 溢出报 `requires xxxx bits while 1572864 bits available`（192 KB） | [六.2](#2-核内分块tile-大小的约束)：tile 大小受核内 buffer 容量约束 |
| `triton.Config` 的 `num_stages`、`num_ctas` 在昇腾上不适用 | [六.3](#3-双缓冲为什么它能重叠以及它不保证什么)：这边的旋钮是队列深度，不是 stage 数 |

Table: `triton-ascend` 的主要限制，以及本篇哪一章讲过同一件事

另一侧它还**扩展**了 Triton 语言：`triton.language.extra.cann.extension` 下有 `copy_from_ub_to_l1`、`sync_block_set` / `sync_block_wait`、`multibuffer` 等算子。这些名字就是前面几章的概念——UB 到 L1 的搬运、核间同步、多缓冲。换句话说，标准 Triton 表达不了的那部分（Cube 与 Vector 的跨核协同、显式搬运），还是要落回昇腾自己的概念。GEMM 的例子在 `third_party/ascend/tutorials/03-matrix-multiplication.py`。

### 2. TileLang 的昇腾后端：显式存储层级换成 UB、L1、L0

TileLang 主仓从 **v0.1.15**（2026-09-30）起原生支持昇腾，release notes 的第一条 highlight 是「Native Huawei Ascend 950 support ... an end-to-end NPU backend with native code generation, automatic Cube/Vector scheduling and synchronization, and mixed SIMD/SIMT programming」。v0.1.16 又加了一条 `target="pto"` 的代码生成路径。

和[《Kernel DSL 的版图》的 TileLang 一章](/kernel-dsl-landscape-one-gemm-nine-ways.html#七tilelang块级写法存储层级与流水由程序员标)比，差别集中在三处：

- **装法与入口**：CUDA 侧有预编译 wheel，昇腾侧要源码编译（`USE_ASCEND=ON`），还要 CANN、`torch_npu` 和 BiSheng 编译器；语言模块换成 `import tilelang.ascend.language as T`，target 写 `"ascend"`（Ascend 950 默认架构 `dav-3510`）；
- **存储层级换了一套**：CUDA 侧是 `T.alloc_shared` 加 `T.alloc_fragment` 两级，昇腾侧写的是 `T.alloc_l1`、`T.alloc_l0c` 和 UB 上的 `T.alloc_shared`——正是[第三章](#3-核内的存储层次)那张存储层次表；Cube 上跑 `T.gemm`，Vector 侧的计算放进 `T.SimdVF` / `T.SimtVF` 区域，核的分配与同步交给编译器；
- **型号覆盖窄**：主仓只支持 Ascend 950，Atlas A2 / A3 在社区维护的 `tilelang-ascend` 与 `tilelang-mlir-ascend` 两个仓库里，README 把它们标为 `Ecosystem`：「not included in TileLang release wheels, and may follow independent compatibility schedules」。

例子在 `examples/ascend/`：`example_gemm.py`、`example_vecadd.py`、`example_rmsnorm.py`，以及 `deepgemm/`、`flash_attention/`、`flashmla/` 三个目录。

### 3. CATLASS：昇腾的 CUTLASS

[CATLASS](https://gitcode.com/cann/catlass)（CANN Templates for Linear Algebra Subroutines）连名字都和 CUTLASS 对仗，做的事也一样：把矩阵乘类算子拆成分层模板，让你按需替换其中一层。当前 v2.3.0（2026/11）。README 的说法是「通过抽象分层的方式将矩阵类算子代码模板化，从而实现算子计算逻辑的白盒化组装」。

分层比 CUTLASS 少一级——**没有 warp 层**，因为昇腾没有 warp：

| CATLASS | 对应的 CUTLASS 3.x 组件 | 说明 |
|---|---|---|
| `gemm/device` | `GemmUniversalAdapter` | host 侧入口 |
| `gemm/kernel` | `GemmUniversal` | 所有 block 在 NPU 上的执行逻辑 |
| `gemm/block` | `CollectiveMma` | MMAD 主循环 |
| `gemm/tile` | （CUTLASS 的 warp 层 + atom） | 用基础 API 构建的微内核 |
| `epilogue/block`、`epilogue/tile` | `CollectiveEpilogue` | 尾处理 |
| `include/tla` | CuTe 的 `Layout` + `Tensor` | 多维数组的抽象访问 |

Table: CATLASS 的分层与 CUTLASS 3.x 的对应组件

`vllm-ascend` 把它作为子模块 `csrc/third_party/catlass` 引进来当头文件库用。MC2 的 `dispatch_ffn_combine` 算子里这段，和[《Tensor Core GEMM（下）——Hopper 与 CUTLASS》](/tensor-core-gemm-hopper-and-cutlass.html)里的 CUTLASS 模板几乎可以逐行对读：

```cpp title="vllm-ascend 的 dispatch_ffn_combine：用 CATLASS 模板拼一个 INT8 GEMM 加尾处理"
using ArchTag = Arch::AtlasA2;
using L1TileShape = GemmShape<128, 256, 512>;   // M, N, K
using L0TileShape = GemmShape<128, 256, 128>;
using DispatchPolicy = Gemm::MmadAtlasA2PreloadAsyncFixpipe<
    preloadStages, l1Stages, l0AStages, l0BStages, l0CStages,
    enableUnitFlag, enableShuffleK>;
using AType = Gemm::GemmType<int8_t, layout::RowMajor>;
using BType = Gemm::GemmType<int8_t, LayoutB>;
using CType = Gemm::GemmType<float16_t, layout::RowMajor>;
using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape,
                                         AType, BType, CType>;
using BlockEpilogue1 = Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy1, CType,
    PerTokenScaleType, D1Type, TileElemWiseMuls, TileCopy1>;
using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<9, 1>;
using MatmulKernel = Gemm::Kernel::DispatchFFNCombineKernel<BlockMmad,
    BlockScheduler, ElementGroupList, BlockEpilogue1, BlockEpilogue2, BlockEpilogue3>;
```

`ArchTag` 对应 `cutlass::arch::Sm90`，`DispatchPolicy` 对应 CUTLASS 的 kernel schedule，`GemmIdentityBlockSwizzle` 对应 threadblock swizzle，`BlockEpilogue` 对应 `CollectiveEpilogue`。不同的是分块形状有两个：`L1TileShape` 和 `L0TileShape`——因为[第三章](#3-核内的存储层次)那条 Cube 数据流要经过 L1 和 L0 两级，每一级的分块都要给。CUTLASS 那边只给一个 `TileShape` 加一个 `ClusterShape`。

从 2.0.0 起 CATLASS 还多了一个 Python 前端：把 TLA 操作在 Python 里写出来，降级成 MLIR，再由 AscendNPU-IR 工具链编成核函数——位置相当于 NVIDIA 那边的 CuTe DSL。它只支持 Ascend 950PR&DT。

### 4. 和九种写法的版图对上

| 九种写法里的一种 | 昇腾上的对应物 | 成熟度 |
|---|---|---|
| CUDA C++ | Ascend C | 本篇前九章，官方主路径 |
| CUTLASS C++ | CATLASS | v2.3.0，分层少一级（没有 warp 层） |
| CuTe DSL | CATLASS Python 前端 | 2.0.0 起，仅 Ascend 950 |
| Triton | `triton-ascend` | kernel 体基本不改，约束按昇腾来 |
| TileLang | TileLang 的 `ascend` / `pto` 后端 | 0.1.15 起，主仓仅 950；A2/A3 在生态仓库 |
| Gluon | 没有对应物 | Triton 的昇腾后端没有暴露同一层的方言 |
| ThunderKittens、Helion | 没有对应物 | |
| cuTile、FlyDSL | 没有对应物 | 分别绑定 NVIDIA 与 AMD 的硬件 |

Table: 九种写法在昇腾上有没有对应物

两条结论。一是**[《Kernel DSL 的版图——同一个 GEMM 的九种写法》](/kernel-dsl-landscape-one-gemm-nine-ways.html)那张「七个决定各由谁做」的表在这边一样成立**，只是最下面那一层换了名字：block tile 形状、搬运、流水深度这些决定还是要有人做，手写 Ascend C 是全都自己做，CATLASS 是用模板参数做，`triton-ascend` 和 TileLang 是交给编译器。二是**选择面比 CUDA 那边窄**，而且窄在同一个地方：块级 DSL 的昇腾支持要么只覆盖最新型号（TileLang 只到 950），要么要用 nightly 构建（`triton-ascend`）。所以[第九章](#1-概念映射总表)的迁移清单仍然按手写 Ascend C 来列——它是唯一在全部型号上都走得通的路。

## 十一、本文小结

- CANN 对 CUDA 的工具链是层层对应的：Ascend C ↔ CUDA C++、AscendCL ↔ CUDA 运行时、msprof ↔ Nsight、`torch_npu` ↔ PyTorch CUDA 后端。写自定义算子有 Kernel Launch 与框架接入两条路，两条路的 kernel 源码是同一份，差的是外面那层壳：框架接入要多写 `op_host/` 下的算子定义、shape 推导与 tiling；
- AI Core 内有 Scalar / Vector / Cube 三类计算单元，Cube 与 Vector 可能同核（耦合）或分核（分离）。**Vector/Cube 的张量运算依赖核内 buffer**，GM 与核内之间的搬运由 MTE 单元执行、由你的代码指挥——这是迁移里唯一真正的结构性改动；
- 一个 Ascend C 算子的骨架是 `Init`（绑 GM、分配核内 buffer）+ `Process`（循环）+ `CopyIn / Compute / CopyOut`。`TPipe` 是核内空间的分配器，`TQue` 同时承担空间管理（`AllocTensor` / `FreeTensor`，挡读后写）与执行序约束（`EnQue` / `DeQue`，挡写后读）；它不是 warp，也不是 stream；
- `blockDim` 是「用几个核」，核内没有线程维度，并行由向量 API 的长度表达。`threadIdx`、warp、shuffle 没有对应物；
- 双缓冲（队列深度 2）让搬运与计算**可能**重叠，但它要么多占核内空间、要么让单块变小，在 memory-bound 的算子上收益受搬运时间封顶。要不要开，得测；
- 官方 Add 样例写死 `8 * 2048`，回避了核间不整除、核内尾块与对齐三件事；它们在泛化实现里是必须正面处理的，而且不能只把 CUDA 的单元素 if 换个名字；
- GEMM 用 Cube，数据流是 `GM → L1 → L0A/L0B → Cube → L0C → FixPipe`。`Matmul` 高阶 API 把这套流水收进 `IterateAll`，优化空间从「写流水」变成「调 tiling」；tiling 依赖具体型号，换型号要重算；
- 昇腾上手写 Ascend C 之外还有三种写法：`triton-ascend`（Triton kernel 体基本不改，约束换成昇腾的 32 B 对齐、UB 容量与 65535 个核）、TileLang 的昇腾后端（0.1.15 起，主仓只支持 Ascend 950，存储层级写成 `T.alloc_l1` / `T.alloc_l0c`）、CATLASS（对标 CUTLASS 的分层模板库，没有 warp 层，分块形状要给 L1 与 L0 两个）。选择面比 CUDA 那边窄，手写 Ascend C 是唯一全型号走得通的路；
- 迁移成本的分布很清楚：host 侧几乎不用重学，切分逻辑要改写，访存与同步要重写，核内并行的思维方式要换掉。

## 十二、自测

1. CUDA kernel 里 `int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) z[i] = x[i] + y[i];` 迁到 Ascend C，这一行拆成了哪几部分？

   <details markdown="1"><summary>答案</summary>

   `blockIdx.x` → `GetBlockIdx()` 与 `Init` 里的 GM 偏移；`threadIdx.x` 与 block 内线程数没有直接对应物，核内并行由 `Add(..., TILE_LENGTH)` 的向量长度表达；`z[i] = x[i] + y[i]` 拆成 `DataCopy` 搬入、`Add` 计算、`DataCopy` 搬出三段，加上 `AllocTensor` / `EnQue` / `DeQue` / `FreeTensor` 管空间与次序；`if (i < n)` 变成 host 侧 tiling 的尾块与对齐处理。

   </details>

2. `TQue` 和 CUDA 的 warp、stream 分别差在哪里？

   <details markdown="1"><summary>答案</summary>

   warp 是 32 个线程的调度单位，Ascend C 里没有线程，没有对应物；stream 是 host 侧的任务队列，对应 `aclrtStream`。`TQue` 是单核内一段 buffer 的分配器 + 两段代码之间的执行序约束，可以类比显式暂存区加生产者/消费者依赖，但不等价于 block 级全体线程栅栏。

   </details>

3. 官方样例里 `TILE_LENGTH = BLOCK_LENGTH / TILE_NUM / BUFFER_NUM`。为什么分母里有 `BUFFER_NUM`？把 `BUFFER_NUM` 从 2 改成 1 会发生什么？

   <details markdown="1"><summary>答案</summary>

   为了在加深队列的同时保持每个队列占用的核内空间不变（深度 × 单块大小恒定）。改成 1：单块增到 256 个 half（512 B），轮数减为 8，数据 buffer 总量仍是 1536 B。输入 buffer 的复用依赖更紧，但单次搬运更大、循环更少。净效果必须实测，不能断言更快。

   </details>

4. 一个 memory-bound 的 elementwise 算子，在昇腾上开双缓冲后没有变快。给两个合理的解释。

   <details markdown="1"><summary>答案</summary>

   一是搬运时间远大于计算时间，重叠只能把计算藏进搬运，总时间仍由搬运决定——到了带宽墙只能减字节（[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的同一条结论）；二是为了腾出队列深度把单块减半，搬运效率下降，抵掉了重叠的收益。另外也要先确认测法本身可靠（warmup、重复、设备侧计时）。

   </details>

5. 只有一台没有昇腾卡的开发机，能验证一个 Ascend C 算子的哪些部分？

   <details markdown="1"><summary>答案</summary>

   装了 CANN 的话可以编译并跑 CPU 调试（逻辑正确性，可用 gdb）和仿真（流水行为），都不能用来谈真机性能。完全没有 CANN 时只能做静态检查和「把切分契约用 NumPy 复核一遍」这类参考实现验证——它不验证队列同步，也不是 CPU 调试的替代品。性能必须在匹配型号的真机上用 msprof 测。

   </details>

6. `AllocTensor` / `FreeTensor` 与 `EnQue` / `DeQue` 各自挡住哪一种数据依赖？

   <details markdown="1"><summary>答案</summary>

   `EnQue` / `DeQue` 挡写后读：搬运还没把数据写完，计算不能来读（`EnQue` 发 set 信号，`DeQue` 等这个 set）。`AllocTensor` / `FreeTensor` 挡读后写：上一轮的消费者还在读这块 buffer，下一轮的搬运不能来覆盖（`FreeTensor` 发 set 宣布可以重复写，`AllocTensor` 等这个 set）。所以只写 `EnQue` / `DeQue` 而不配对管空间，复用 buffer 时就会踩到覆盖。

   </details>

7. 把输入换成 10,000 个 half，仍用 8 个核、tile 128。每核的尾块有多少个元素？直接把 `DataCopy` 的 `calCount` 设成这个数会发生什么？

   <details markdown="1"><summary>答案</summary>

   每核 1,250 个元素 = 9 × 128 + 98，尾块 98 个 half、196 B。196 不是 32 的倍数，而 `DataCopy` 的搬运量不对齐时会对 32 B 向下取整，于是实际只搬 192 B（96 个元素），最后 2 个元素被静默丢掉，结果错但程序不报错。要么补齐到 112 个元素（224 B）并保证那些位置在 host 侧真实分配过，要么用 `DataCopyPad`，要么为尾块单独写一条路径。

   </details>

8. 一个在 A100 上写好的 Triton kernel，用 `triton-ascend` 搬到昇腾上。kernel 体可以先不动，那么哪些地方多半要改？

   <details markdown="1"><summary>答案</summary>

   宿主代码先改：`import torch_npu`、`device="cuda"` 换成 `device="npu"`。接着是约束：grid 优先写成一维（二维会被合并），核数不能超过 65535；`triton.Config` 里的 `num_stages`、`num_ctas` 在昇腾上不起作用，调优旋钮换成块大小与昇腾自己的多缓冲；访存要满足 Vector 的 32 B 对齐（Cube-Vector 融合算子是 512 B）；一个 tile 占的 UB 超了会直接报 `ub overflow`，所以 `BLOCK_SIZE` 要按 UB 容量重新选。涉及 Cube 与 Vector 跨核协同、UB 到 L1 搬运的部分，标准 Triton 表达不了，要用 `triton.language.extra.cann` 下的扩展算子。

   </details>

[^q0]: 一对一的有：核间切分（`gridDim`/`blockIdx` ↔ `blockDim`/`GetBlockIdx()`）、host 运行时与 stream（AscendCL 与 CUDA 运行时逐个对应）、Global Memory、Tensor Core ↔ Cube、库调用 ↔ 算子库与高阶 API（[第二](#二cann-的分层与-cuda-工具链对照)、[三](#三ai-corevectorcube-与核内的存储层次)、[七章](#七host-侧与三种运行模式)）。**没有对应物**的有三件：`threadIdx` / warp / shuffle——Ascend C 里不存在线程维度，核内并行由向量 API 的长度表达；CUDA cache 与昇腾的 UB/L1 Buffer 不能按同名直译（这不意味着昇腾没有硬件 cache）；「直接读全局地址做计算」——这里的 Vector `Add` 操作 `LocalTensor`，必须先搬入（[第三](#三ai-corevectorcube-与核内的存储层次)、[六章](#六切分blocktile双缓冲尾块与对齐)）。**要改写但概念相同**的是 shared memory 分块 ↔ `TPipe`/`TQue`/`LocalTensor`、`__syncthreads()` ↔ `EnQue`/`DeQue`、向量化访存 ↔ `DataCopy` 的对齐要求、边界检查 ↔ tiling 的尾块处理、`cp.async` 双缓冲 ↔ 队列深度（[第四](#四一个-add-的全文)、[五](#五tpipe-与-tque核内-buffer-的分配器与段间同步)、[六章](#六切分blocktile双缓冲尾块与对齐)）。
[^q1]: 因为这里的 Vector/Cube 张量计算操作核内 buffer（UB、L0A/L0B/L0C 等），GM 与核内之间的搬运由独立的 MTE 搬运单元完成（[第三章](#三ai-corevectorcube-与核内的存储层次)）。CUDA 的 SM 可以直接对全局地址发访存指令，硬件用 cache 与访存流水把搬运隐藏起来，所以 `c[i] = a[i] + b[i]` 能一行写完；昇腾把这层交给程序，于是搬入、计算、搬出必须分段写出，段与段之间还要显式表达次序（`EnQue`/`DeQue`）。代价是代码变长，收益是搬运与计算的重叠由你控制——队列深度就是这个控制旋钮（[第六章](#六切分blocktile双缓冲尾块与对齐)）。
