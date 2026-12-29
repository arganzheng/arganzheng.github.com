---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（14）：PyTorch 的工程体系——一次改动如何安全地到达用户"
subtitle: "The Engineering System of PyTorch: How a Change Travels Safely from Commit to Production"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

前十篇讲的是 PyTorch **是什么、怎么运行**：Tensor 怎么存、Autograd 怎么记、算子怎么分发、Kernel 怎么写、编译器怎么融合、性能怎么测、多卡怎么通信。每一篇都在描述一个已经存在、并且正确运行的系统。

这一篇换一个问题：**它是怎么做到一直正确、一直可用的？[^q0]**

PyTorch 的 `native_functions.yaml` 里有两千多条算子声明（含重载），每个算子最多有十几种 dtype、两个以上后端、无数种 shape 和 stride 组合，还要在 eager、`torch.compile`、Meta、Autograd、分布式等模式下行为一致。每天有几十个 PR 合入主干，每个 PR 都可能碰到其中任何一层；大约每两个月发一个小版本，几百万用户的代码、几十个硬件后端、无数已保存的 checkpoint 都要在新版本上继续工作。

> **一个框架的工程体系，就是一次改动从写下到进入用户生产环境所经过的全部关卡，以及每个关卡守住什么。**

本文沿着这条路走一遍：改动先要在开发者机器上**构建**起来，然后证明自己**正确**、**没有变慢**，通过**审查与 CI 合入**主干，随一个版本**发布**成二进制制品，最后到达用户手里时**不能破坏**他们的代码、扩展和 checkpoint。走完这条路，再站到使用者一侧，看 AI-Infra 工程师应当怎样跟随这条演进线；最后把整套方法收回到[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)做出的自定义算子上，作为全系列的实践终点。

与《C++ 扩展与自定义算子》的关系：它的[「测试与 Benchmark」](/extending-pytorch-cpp-extensions-and-custom-operators.html#九测试与-benchmark)和[「构建、ABI 与分发」](/extending-pytorch-cpp-extensions-and-custom-operators.html#十构建abi-与分发)两章讲过单个自定义算子怎么用 `opcheck`、`gradcheck`、Benchmark 验证以及 ABI 为什么会坏，本文不重复那些 API 的用法，而是回答它们背后的问题——PyTorch 自己是怎么系统性地做这些事的。

## 一、总览：一次改动的七个关卡

本篇按一次改动从源码到用户手里依次要过的七个关卡组织：第二到七章是框架维护者一侧的前六关，从本地构建、测试、性能、合入、发布到兼容承诺；第八章换到使用者一侧，是第七关；第九章让[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)写出的树外扩展 `myops` 把七关走一遍。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：维护者一侧的前六关，使用者一侧的第七关，再让树外扩展走一遍
flowchart TB
    subgraph MAINT["维护者一侧：前六关（第二至七章）"]
        direction TB
        C2["<b>第一关：本地构建能跑（第二章）</b><br/>• 仓库地图<br/>• 构建流程与 Codegen 的位置<br/>• 从源码构建、调试到 C++"]
        C3["<b>第二关：结果正确（第三章）</b><br/>• 五种 oracle<br/>• OpInfo：一处声明，万处生成<br/>• 设备与 dtype 泛化、gradcheck<br/>• 确定性、test/ 目录导读"]
        C4["<b>第三关：没有变慢（第四章）</b><br/>• 微基准与指令数<br/>• TorchBench 与编译器看板<br/>• 噪声、阈值与归因"]
        C5["<b>第四关：审查、CI 与合入（第五章）</b><br/>• CI 分层与目标确定<br/>• flaky 的流程化处理<br/>• 审批、合入与回滚"]
        C6["<b>第五关：发布（第六章）</b><br/>• 节奏与分支<br/>• wheel 矩阵与 ABI<br/>• 平台支持窗口与治理"]
        C7["<b>第六关：用户升级不坏（第七章）</b><br/>• 特性阶段与 Python API 弃用<br/>• 算子 Schema 的 BC 与 FC<br/>• C++ API 与序列化版本"]
        C2 -- "编得出来，再看结果对不对" --> C3
        C3 -- "对了，还要没变慢" --> C4
        C4 -- "检查交给 CI，审批后合入" --> C5
        C5 -- "主干上的提交随版本发出" --> C6
        C6 -- "wheel 带着兼容承诺到用户手里" --> C7
    end
    C8["<b>第七关：使用者如何跟随演进（第八章）</b><br/>• 版本策略：pin 什么、跟多紧<br/>• 升级 playbook 与兼容矩阵<br/>• nightly 与 RC 提前暴露问题"]
    C9["<b>实践终点：myops 走完七关（第九章）</b><br/>• 复用 PyTorch 的测试基础设施<br/>• Benchmark、CI 矩阵与发布<br/>• Schema 契约与检查清单"]
    C7 -- "换到使用者一侧：怎样升级、回退" --> C8
    C8 -- "树外扩展两侧都占，把七关再走一遍" --> C9
    classDef maint fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef usr fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef prac fill:#fde7c8,stroke:#c98a00,color:#222
    class C2,C3,C4,C5,C6,C7 maint
    class C8 usr
    class C9 prac
```

**说明**：

- **第一关：本地构建能跑**：改一个 `.cu` 之后，torchgen 生成代码、Ninja 编译链接出 `libtorch_*.so`，再调试到 C++；后面每一关验证的都是它的产物（[第二章](#二第一关本地构建能跑)）。
- **第二关：结果正确**：标准答案来自五种 oracle，测试由 `op_db` 里的 `OpInfo` 与测试模板、设备、dtype 相乘生成（[第三章](#三第二关结果正确)）。
- **第三关：没有变慢**：CPU 侧开销用指令数衡量，GPU 侧与整模型看 TorchBench 等基准的逐日曲线；难点在噪声、阈值与归因（[第四章](#四第三关没有变慢)）。
- **第四关：审查、CI 与合入**：PR 过了 `pull` 层 CI 和按路径指定的审批后，评论 `merge` 会再触发一遍 `trunk` 层，通过才由机器人合入；更慢的 `periodic` 等层在主干上继续跑，红了回滚（[第五章](#五第四关审查ci-与合入)）。
- **第五关：发布**：主干每天出 nightly，定期 cut release 分支、经 RC 发成正式版；每个版本是一组按 Python × 加速后端 × 平台分格的 wheel（[第六章](#六第五关发布)）。
- **第六关：用户升级不坏**：兼容承诺按接口面分级：Python API 有弃用周期，算子 Schema 有自动化的 BC / FC 检查，C++ API 没有保证，序列化格式有版本机制（[第七章](#七第六关用户升级不坏)）。
- **第七关：使用者如何跟随演进**：使用者把驱动、CUDA、PyTorch、扩展和上层框架的版本写成一组，按 playbook 升级，坏了按组回退（[第八章](#八第七关使用者如何跟随演进)）。
- **实践终点**：`myops` 对 PyTorch 是使用者，对自己的用户是维护者，从目录结构、测试、Benchmark 到 CI、发布和 Schema 契约把七关走一遍（[第九章](#九实践终点把c-扩展与自定义算子的-myops-走完这七关)）。

以"给某个 CUDA Kernel 换一种更快的实现"为例，这次改动从源码到用户的训练作业，依次变成下面几样东西，每变一次过一道关：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：一次改动从源码到用户训练作业经过的产物与关卡
flowchart TB
    subgraph DEV["维护者一侧：前六关"]
        direction TB
        SRC["<b>源码改动</b><br/>aten/ 下的 .cpp / .cu，或 native_functions.yaml"]
        SO["<b>① 本地构建产物（第二章）</b><br/>• torchgen 生成代码 → Ninja 编译链接<br/>• libtorch_cpu.so、libtorch_cuda.so、libtorch_python.so"]
        TEST["<b>② 测试实例（第三章）</b><br/>• op_db 里的 OpInfo × 测试模板 × 设备 × dtype<br/>• 五种 oracle 提供标准答案"]
        BENCH["<b>③ 性能数字（第四章）</b><br/>微基准与指令数、TorchBench 与编译器看板"]
        MAIN["<b>④ 主干上的提交（第五章）</b><br/>• pull 层全绿、按 merge_rules.yaml 审批<br/>• 评论 merge 后再过 trunk 层，由机器人合入<br/>• 合入后 trunk / periodic 层继续跑，红了回滚"]
        WHEEL["<b>⑤ 发布制品（第六章）</b><br/>• nightly → release 分支 → RC → 正式版<br/>• Python × 加速后端 × 平台的 wheel 矩阵"]
        SRC --> SO --> TEST --> BENCH --> MAIN --> WHEEL
    end
    CONTRACT["<b>⑥ 五个接口面的兼容承诺（第七章）</b><br/>• Python API<br/>• 算子 Schema<br/>• C++ API<br/>• 序列化格式<br/>• 平台"]
    subgraph USR["使用者一侧：第七关"]
        direction TB
        IMG["<b>⑦ 版本化的镜像（第八章）</b><br/>驱动 × CUDA × PyTorch × C++ 扩展 × 上层框架"]
        JOB["<b>用户的训练作业</b><br/>原有代码、扩展、checkpoint 继续可用"]
        IMG --> JOB
    end
    MYOPS["<b>树外扩展 myops（第九章）</b><br/>既依赖 PyTorch，又有自己的用户：把七关再走一遍"]
    DEV -->|"wheel 带着这些承诺到达用户"| CONTRACT
    CONTRACT -->|"按升级 playbook 逐层验证"| USR
    USR -.-> MYOPS

    classDef dev fill:#e3f2fd,stroke:#1565c0;
    classDef mid fill:#fff8e1,stroke:#f9a825;
    classDef usr fill:#e8f5e9,stroke:#2e7d32;
    class SRC,SO,TEST,BENCH,MAIN,WHEEL dev;
    class CONTRACT,MYOPS mid;
    class IMG,JOB usr;
```

- **本地构建产物**：开发者机器上的一组共享库。torchgen 先从 `native_functions.yaml` 等声明文件生成注册代码与 Python 绑定，Ninja 再把上万个 `.cpp` / `.cu` 编译链接成 `libtorch_*.so`；后面每一关验证的都是它。
- **测试实例**：不是手写的用例，而是运行测试时由 `op_db`（每个算子一个 `OpInfo`）与几十个测试模板、设备、dtype 相乘生成的，共几十万个；判断对错的标准答案来自五种 oracle。
- **性能数字**：CPU 侧开销用确定的指令数衡量，GPU 侧与整模型用 TorchBench 等基准的逐日曲线衡量；大部分在合入之后才产生。
- **主干上的提交**：PR 通过 `pull` 层 CI 和按路径指定的审批人之后，再过一遍 `trunk` 层，由机器人合入；`trunk` 和更慢的 `periodic` 层在主干上继续跑，出问题靠回滚处理。
- **发布制品**：主干每天构建 nightly；大约每两个月从主干 cut 一个 release 分支，经 RC 发成正式版。每个版本是一组 wheel，一个 wheel 对应 Python 版本 × 加速后端 × 平台的一个组合。
- **兼容承诺**：wheel 到用户手里时附带的保证，按接口面分级——Python API 有弃用周期，算子 Schema 有自动化检查，C++ API 没有保证，序列化格式有版本机制，平台支持是滑动窗口。
- **版本化的镜像**：使用者一侧的产物。驱动、CUDA、PyTorch、C++ 扩展、上层框架五个版本写成一组，一组对应一个镜像 tag；升级和回退都以它为单位。
- **myops**：[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)写出的树外扩展。它对 PyTorch 是使用者，对自己的用户是维护者，所以第九章让它把七关都走一遍。

### 1. 生命周期

七关各自要回答的问题：

| 关卡 | 要回答的问题 | 章节 |
|---|---|---|
| ① 本地构建能跑 | 改一个 .cu 文件后多久能重新编译、加载、跑通一个测试？ | 第二章 |
| ② 结果正确 | 新 Kernel 与旧实现、与 CPU、与 fp64 参考、与 compile 后一致吗？ | 第三章 |
| ③ 没有变慢 | 它快了，有没有让别的 shape 慢？CPU 侧开销有没有变化？ | 第四章 |
| ④ 审查与 CI 合入 | 谁有权批准？几十万个测试怎么在有限时间内跑完？红了怎么办？ | 第五章 |
| ⑤ 随版本发布 | 进 nightly 还是等下个小版本？编成多少个 wheel？ | 第六章 |
| ⑥ 用户升级不坏 | 用户的代码、C++ 扩展、保存的 checkpoint 在新版本上还能用吗？ | 第七章 |
| ⑦ 使用者跟随演进 | 用户侧：什么时候升级、怎么升级、升级坏了怎么回退？ | 第八章 |

Table: 一次改动从写下到进入用户训练作业的七个关卡

前六关是框架维护者的视角，第七关是使用者的视角。两者对 AI-Infra 工程师都重要：读源码、给 PyTorch 提 PR、维护树外后端时是前者；升级集群、维护自己的 C++ 扩展、保证 checkpoint 可加载时是后者。

> [!NOTE] Java 经验参照：七个关卡
> 这条链路的形状与 Java 开源项目相同：本地 `mvn verify` → PR 检查 → 合入 → 按固定节奏发版 → 用户改依赖的版本号。不同在每一关的规模和绑定：测试是几十万个实例而不是几千个；制品是按平台 × Python × CUDA 分格的 wheel，而不是一个平台无关的 jar；用户升级时 C++ 扩展要重新编译，不是只改 `pom.xml` 里的版本号。

### 2. 关卡守住的三件事

七个关卡并非各守一样东西。归纳起来，整条链路要给出三个保证：

| 要守住的 | 含义 | 谁来守 |
|---|---|---|
| 正确性 | 改了之后结果还对 | 主要由 ② 守；④ 把它自动化 |
| 性能 | 改了之后没有变慢 | 主要由 ③ 守；④⑤ 用看板持续监测 |
| 兼容性 | 改了之后用户的东西还能用 | 主要由 ⑥ 守；⑤ 的制品矩阵和 ⑦ 的升级实践是它的两端 |

Table: 工程系统要守住的三件事与对应的机制

构建（①）不守任何一项，但三项都要在它的产物上验证；合入（④）与发布（⑤）是流程，把前面的验证变成强制的、自动的。

### 3. 为什么框架的关卡与应用不同：组合爆炸

应用代码的测试是**枚举**：一个函数有几个分支，写几个用例覆盖。框架代码面对的是**组合爆炸**：

- **测试空间 = 算子（2000+，含重载）**
  - × dtype（float16 / bfloat16 / float32 / float64 / complex / int8 ... 约 15 种）
  - × 设备（CPU / CUDA / MPS / XPU ...）
  - × shape（标量 / 空 Tensor / 一维 / 高维 / 广播）
  - × layout（contiguous / non-contiguous / channels_last / 转置视图 / 有 offset 的切片）
  - × 执行模式（eager / compile / Meta / Autograd 一阶 / 二阶 / forward AD / 分布式）

哪怕每个维度只取几个值，乘起来也是几十万个测试点。手写不可能，每个 PR 全跑一遍也不可能。这个事实塑造了第三章的数据驱动测试、第五章的 CI 分层，以及第七章"接口面按稳定程度分级"的策略——框架工程的大多数设计，都是在组合爆炸下求可行。

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 第一关：本地构建能跑 | 仓库地图 · 构建流程与 Codegen · 环境变量与构建类型 · 调试到 C++ |
| 三 | 第二关：结果正确 | 五种 oracle · OpInfo · 设备与 dtype 泛化 · gradcheck 内部 · 确定性 · 编译器与分布式测试 · test/ 导读 |
| 四 | 第三关：没有变慢 | 微基准与指令数 · TorchBench 与看板 · 噪声、阈值、归因 |
| 五 | 第四关：审查、CI 与合入 | CI 分层与目标确定 · flaky 的流程化处理 · 审批规则、MergeBot、回滚、lintrunner |
| 六 | 第五关：发布 | 节奏与分支 · wheel 矩阵与 ABI · 平台支持窗口 · 治理 |
| 七 | 第六关：用户升级不坏 | 接口面的稳定分级 · Python API 弃用 · Schema BC/FC · C++ 与稳定 ABI、PrivateUse1 · 序列化版本 |
| 八 | 第七关：使用者如何跟随演进 | 版本策略 · 升级 playbook · 兼容矩阵 · 回退 |
| 九 | 实践终点：把《C++ 扩展与自定义算子》的 myops 走完这七关 | 目录结构 · 测试 · Benchmark · CI 与发布 · Schema 契约 · 检查清单 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、第一关：本地构建能跑

改动的第一步是在自己机器上把它编出来、加载、跑通一个测试。这一步多快，决定了后面所有关卡的反馈周期。理解构建体系还有第二个价值：遇到"在开发机上能跑"的问题时，知道二进制到底绑定了什么。

### 1. 仓库地图

[《PyTorch 整体介绍》第七章「代码视角——源码目录与库的分层」](/pytorch-overall-introduction.html#七第三张地图代码视角源码目录与库的分层)按库给过一张四层的代码地图（`torch/` → `torch/csrc/` → `aten/src/ATen/` → `c10/`）并把各层对应到系列各篇。这里把它展开成构建者需要的完整目录：

- **pytorch/**
  - c10/                     核心基础库：TensorImpl、Storage（[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)）、Device、ScalarType、DispatchKey（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)）、Allocator（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)）、intrusive_ptr
    - core/  cuda/  util/
  - aten/src/ATen/           Tensor 库（《Dispatcher 与算子系统》）
    - native/              算子实现：native_functions.yaml 与 CPU 实现
      - cpu/             CPU Kernel（向量化、TensorIterator 循环）
      - cuda/            CUDA Kernel
      - ...              sparse/ quantized/ mkldnn/ 等后端
    - core/                Tensor、TensorBase、Dispatcher、boxing
    - TensorIterator.*     [《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)用过的 stride 处理机制
  - torch/                   Python 包
    - csrc/                C++ 侧的 Python 绑定与运行时
      - autograd/        Autograd 引擎（[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)）、generated/（Codegen 产物）
      - jit/             TorchScript 的 C++ 运行时、算子 upgraders（第七章 §3）
      - distributed/     c10d：ProcessGroup、NCCL 后端、Reducer（[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)）
      - dynamo/          Dynamo 的 C 扩展（帧求值 hook，[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）
      - inductor/        AOTInductor 运行时、C shim（第七章 §4）
      - api/             C++ 前端（libtorch 的 torch::nn 等）
    - nn/  optim/  fx/  distributed/  testing/      Python 实现
    - _dynamo/  _inductor/  _functorch/             编译栈（《编译执行与图优化》）
    - _refs/  _prims/  _decomp/                     参考实现与分解（第三章 §1）
    - _C/                  编译出的扩展模块的类型桩
  - torchgen/                Codegen（[《Dispatcher 与算子系统》第五章「Codegen」](/pytorch-dispatcher-and-operator-system.html#五开发态横向机制codegen)）
  - tools/                   构建脚本、autograd/derivatives.yaml、linter、测试基础设施
  - test/                    测试（第三章 §7）
  - benchmarks/              基准（第四章）
  - third_party/             子模块：pybind11、fmt、cutlass、cudnn-frontend、gloo、oneDNN、XNNPACK、tensorpipe、protobuf...
  - cmake/  CMakeLists.txt   构建定义
  - pyproject.toml           Python 包的构建入口：scikit-build-core 驱动 CMake（setup.py 只剩转发和弃用提示）
  - .github/                 CI workflows、merge_rules.yaml、pytorchbot 脚本（第五章）
  - .ci/                     Docker 镜像定义、CI 内的构建与测试脚本
  - docs/                    Sphinx 文档源

前十篇的每一个概念都能在这张图上找到位置。读源码时的路径通常是：Python API（`torch/`）→ 绑定（`torch/csrc/`）→ 算子声明（`native_functions.yaml`）→ 实现（`aten/src/ATen/native/`）→ 基础类型（`c10/`）。

### 2. 构建流程与 Codegen 的位置

1. `python -m pip install --no-build-isolation -v -e .`
2. pip 按 `pyproject.toml` 调用 scikit-build-core：把 `DEBUG` 等环境变量换成 CMake 的构建类型 → 执行 CMake configure
3. CMake 生成 `build.ninja`；其中包含一条 custom command：运行 torchgen
4. torchgen 读 `native_functions.yaml`、`derivatives.yaml`、`tags.yaml` → 生成
   - `build/aten/src/ATen/*.cpp`（算子注册、`at::` API、`RegisterCPU.cpp` / `RegisterCUDA.cpp`）
   - `torch/csrc/autograd/generated/*`（VariableType：Autograd 包装、反向 Function 类）
   - `torch/csrc/autograd/generated/python_*_functions.cpp`（Python 绑定）
   - `torch/_C/_VariableFunctions.pyi`（类型桩）
5. Ninja 编译上万个 .cpp / .cu → 链接成共享库
   - `libc10.so`、`libc10_cuda.so`
   - `libtorch_cpu.so`、`libtorch_cuda.so`、`libtorch.so`（伞形库）
   - `libtorch_python.so`：Python 绑定层
   - `torch/_C.cpython-*.so`：很薄的入口模块，动态链接到 `libtorch_python.so`（[《C++ 在 AI-Infra（01 上）：编译模型》的「动态链接与加载」一章](/cpp-compilation-model-from-cpp-to-shared-object.html#六动态链接与加载)拆过这层）
6. 可编辑安装（`-e`）下 Python 源码原地使用；只有 C++ 改动需要重新构建

[《Dispatcher 与算子系统》的「Codegen」一章](/pytorch-dispatcher-and-operator-system.html#五开发态横向机制codegen)讲了 Codegen **生成什么**；这里的重点是它**何时运行**——它是构建的一步，`native_functions.yaml` 改一行，会触发大量生成文件重新编译。这就是为什么改一个算子的 Schema 比改它的实现要慢得多，也是第七章 §3 中"Schema 是契约、轻易不动"的工程侧理由。

> [!NOTE] Java 经验参照：构建定义与代码生成
> `CMakeLists.txt` 加 `pyproject.toml` 的位置相当于 `pom.xml` / `build.gradle`：前者描述 C++ 目标怎么编，后者把结果装成 Python 包。torchgen 相当于 Maven `generate-sources` 阶段的 protoc、ANTLR 这类插件——输入是独立的声明文件，输出是参与编译的源码；它不像 annotation processor 那样读源码里的注解。差别在下游的代价：`native_functions.yaml` 改一行，生成的头文件随之变化，包含它们的大量 C++ 文件都要重新编译。

### 3. 从源码构建

```bash title="从源码构建 PyTorch：常用开关"
git clone --recursive https://github.com/pytorch/pytorch && cd pytorch
pip install --group dev                                # 构建与开发依赖，写在 pyproject.toml 里
export CMAKE_PREFIX_PATH=$(python -c "import sysconfig; print(sysconfig.get_paths()['data'])")

# 常用开关
export USE_CUDA=1  TORCH_CUDA_ARCH_LIST="8.0;9.0"      # 只为需要的 GPU 架构编 Kernel，构建时间与二进制大小成倍下降
export USE_DISTRIBUTED=1  USE_NCCL=1
export BUILD_TEST=0                                    # 不编 C++ gtest，省时间
export MAX_JOBS=32                                     # 并行度；内存不足时降低（CUDA 文件每个编译进程可能占几 GB）
export CMAKE_C_COMPILER_LAUNCHER=ccache CMAKE_CXX_COMPILER_LAUNCHER=ccache CMAKE_CUDA_COMPILER_LAUNCHER=ccache

python -m pip install --no-build-isolation -v -e .
```

三种构建类型：

- **默认（Release）**：-O3，无调试符号；最快
- **REL_WITH_DEB_INFO=1**：-O2 -g；有符号可以用 gdb 看栈，优化后变量可能看不到；日常调试的选择
- **DEBUG=1**：-O0 -g；变量全部可见，断言全开；慢 5～10 倍，二进制大数倍，某些测试会超时

首次完整 CUDA 构建最慢；之后增量构建只编译改动的文件及依赖它的文件——改一个 `.cu` 只重编这一个文件再重新链接，改 `c10/` 里的头文件则会触发大量文件重编。`ccache` 让切分支后的重建命中缓存。只改 Python 代码不需要构建（可编辑安装）。

> [!NOTE] Java 经验参照：增量编译
> Maven / Gradle 的增量编译以类为单位：改一个方法体，通常只重编这个类，签名变了才波及依赖它的类。C++ 的头文件是按文本包含进每个翻译单元的，`c10/` 里一个头文件改任何一行，所有直接或间接 `#include` 它的 `.cpp` 都要重编。Ninja 负责只编这些文件，ccache 负责在预处理后的内容没变时复用旧的目标文件。

`TORCH_CUDA_ARCH_LIST` 不设置时会为所有支持的架构生成代码，构建时间和 `libtorch_cuda.so` 的体积都翻几倍。这也是[《C++ 扩展与自定义算子》「构建、ABI 与分发」一章](/extending-pytorch-cpp-extensions-and-custom-operators.html#十构建abi-与分发)里"no kernel image is available"错误的另一面。

### 4. 调试到 C++

Python 栈在 `torch._C` 处断掉。接上 C++ 栈的方法：

```bash title="接上 C++ 栈的几种方法"
TORCH_SHOW_CPP_STACKTRACES=1 python test.py          # C++ 异常附带 C++ 栈（需要有符号的构建）
gdb --args python test.py                            # 在 gdb 里 run；C++ 崩溃时 bt 看栈
(gdb) break at::native::add_out                      # 在 C++ 函数上下断点，Python 调过来时停下
CUDA_LAUNCH_BLOCKING=1                               # CUDA 错误在 launch 处同步报出，而不是在之后某个同步点（见《性能优化与调试》）
compute-sanitizer python test.py                     # CUDA 的越界 / 竞态检测
```

[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)的分发路径、[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)的 Autograd 引擎，用 `REL_WITH_DEB_INFO` 构建加 gdb 单步走一遍，是理解它们最直接的方式。

## 三、第二关：结果正确

### 1. "对"的定义：五种 oracle

测试要有一个"标准答案"（oracle）。应用测试的 oracle 是需求：输入 X 应该输出 Y。框架算子的 oracle 没那么直接——`torch.matmul` 的正确输出是什么？PyTorch 用五种 oracle，每种覆盖一类错误：

| oracle | 检查什么 | 抓什么 bug | 例子 |
|---|---|---|---|
| **参考实现** | 与一个更慢但更可信的实现比对 | 算法错误 | NumPy / SciPy<br/>`torch._refs` 中用基本算子写的 Python 参考实现<br/>fp64 下的同一算子 |
| **数学恒等式** | 结果满足某个必然成立的关系 | 反向公式错误 | `gradcheck`：解析梯度 vs 有限差分；`x.conj().conj() == x` |
| **跨后端一致** | CPU 与 CUDA 结果一致 | 某个 Kernel 的实现错误 | 同一 OpInfo 在两个设备上跑同一模板 |
| **跨模式一致** | eager 与 compile / out= 变体 / inplace 变体 / 视图 结果一致 | 编译器变换错误、变体实现不同步 | `test_variant_consistency_eager`、Inductor 的 OpInfo 测试 |
| **元数据一致** | Meta / Fake 实现的 shape、dtype、stride 与真实实现一致 | 编译器和 FSDP 依赖的"不算数只推 shape"路径出错 | `test_fake`、`opcheck` |

Table: PyTorch 测试用的五种 oracle

前两种回答"算得对不对"，后三种回答"不同路径是否一致"。**一个新算子至少要有第一种或第二种作为绝对标准**，否则跨后端一致只能证明两个实现错得一样。

`torch._refs` 是一组用 PyTorch 基本算子（`torch._prims`）写成的 Python 参考实现，覆盖数百个算子。它同时是三样东西：测试 oracle、`torch.compile` 分解的来源（[《编译执行与图优化》「中端：AOTAutograd 变换」一章](/pytorch-compilation-and-graph-optimization.html#四中端aotautograd-变换)的 decomposition 很多来自这里）、以及新后端的兜底实现。一份代码三种用途，是框架工程里"参考实现"的典型价值。

### 2. OpInfo：一处声明，万处生成

第一章 §3 的组合爆炸怎么解？把"算子是什么"声明一次，把"要检查什么"写成模板，让框架做笛卡尔积。

`torch/testing/_internal/common_methods_invocations.py` 里有一个列表 `op_db`，约 700 个条目，光这一个文件就有两万七千行。每个元素是一个 `OpInfo`（或它的子类），描述一个算子的**测试相关元数据**。`add` 的条目节选如下：

```python title="op_db 里一个 OpInfo 的样子"
BinaryUfuncInfo('add',                               # OpInfo 的子类，专门描述二元逐元素算子
    ref=lambda input, other, *, alpha=1: (           # NumPy 参考实现：np.add 没有 alpha，这里补上
        np.add(input, other) if alpha == 1
        else np.add(input, np.multiply(alpha, other))),
    dtypes=all_types_and_complex_and(torch.bool, torch.bfloat16,
                                     torch.float16, torch.chalf),   # 支持哪些 dtype
    sample_inputs_func=sample_inputs_add_sub,        # 生成一组有代表性的输入
    supports_fwgrad_bwgrad=True,                     # 支持 forward-over-backward（二阶）
    supports_forward_ad=True,                        # 支持 forward-mode AD
    skips=(
        DecorateInfo(unittest.skip("Skipped!"),      # 精确到 测试类 × 测试函数 × dtype × 设备 的跳过
                     'TestCommon', 'test_numpy_refs',
                     dtypes=(torch.complex128,)),
        ...
    ),
)
```

其他常用字段：`dtypesIfCUDA`（CUDA 上不同的 dtype 集）、`supports_out`（有没有 `out=` 变体，默认有）、`reference_inputs_func`（更大更全的输入集）、`error_inputs_func`（应当报错的输入及期望的错误信息）。

另一边，`test/test_ops.py` 等文件里的测试是**模板**，用 `@ops(op_db)` 装饰，表示"对 `op_db` 里每一个算子都生成一个实例"。每个模板还可以用 `allowed_dtypes` / `dtypes` 限定只跑哪些 dtype（函数体有简化）：

```python title="@ops(op_db) 装饰的测试模板"
class TestCommon(TestCase):
    @ops(op_db, allowed_dtypes=(torch.float32, torch.long, torch.complex64))
    def test_noncontiguous_samples(self, device, dtype, op):
        for sample in op.sample_inputs(device, dtype):
            expected = op(sample.input, *sample.args, **sample.kwargs)
            nc_sample = sample.noncontiguous()                       # 把所有 Tensor 变成非连续视图
            actual = op(nc_sample.input, *nc_sample.args, **nc_sample.kwargs)
            self.assertEqual(actual, expected)

    @ops(_ref_test_ops, allowed_dtypes=(torch.float64, torch.long, torch.complex128))
    def test_numpy_ref(self, device, dtype, op): ...               # 只跑有 ref 的算子，与 op.ref 比对
    @_variant_ops(op_db)
    def test_variant_consistency_eager(self, device, dtype, op): ... # 函数 / 方法 / inplace 变体一致
    @ops(ops_and_refs, dtypes=OpDTypes.none)
    def test_dtypes(self, device, op): ...                         # 没有 dtype 参数：在函数里逐个试，核对声明与实际
    @ops(ops_and_refs, dtypes=OpDTypes.any_one)
    def test_out(self, device, dtype, op): ...                     # out= 变体的 shape / dtype / 别名语义，任选一种 dtype
```

`@ops(op_db)` × `instantiate_device_type_tests`（下一节）把每个模板展开成 `test_noncontiguous_samples_add_cpu_float32`、`test_noncontiguous_samples_add_cuda_complex64`……几十个模板 × 约 700 个条目 × 每个模板选取的 dtype × 设备，再加上各专项测试，就是几十万个测试实例的来源。**添加一个算子的测试，就是往 `op_db` 加一个 `OpInfo`**——所有模板自动覆盖它。

OpInfo 的每个字段都是一个"声明"，而模板负责验证声明属实：声明 `supports_forward_ad=True`，就会有模板去检查 forward AD；声明某个 dtype，就会有模板去跑那个 dtype。声明与实际不符时测试失败——所以 `op_db` 同时是**算子能力的权威清单**，新后端（第七章 §4）用它衡量自己覆盖了多少。

`skips` 与 `xfail` 的区别是工程纪律：`skip` 是"不测"，`xfail`（`DecorateInfo(unittest.expectedFailure, ...)`）是"预期失败，一旦意外通过就报错"——后者防止 bug 被修好后 skip 条目永远留在那里。

> [!NOTE] Java 经验参照：参数化测试与 TCK
> `@ops(op_db)` 加 `sample_inputs_func` 的结构与 JUnit 5 的 `@ParameterizedTest` + `@MethodSource` 相同：数据源与测试模板分开写。不同在数据源的角色——`op_db` 是整个算子集合的能力声明，几十个模板与它做笛卡尔积，得到的是一套后端一致性测试。这更接近 TCK（Technology Compatibility Kit）：Servlet、JPA 的实现要通过 TCK 才能声称兼容。边界是 OpInfo 没有认证流程，树外后端拿它当算子覆盖率的度量，而不是准入门槛。

### 3. 设备与 dtype 泛化

组合中设备和 dtype 两维靠 `torch/testing/_internal/common_device_type.py` 处理。一个测试类写一次，按设备实例化多份：

```python title="instantiate_device_type_tests：按设备与 dtype 实例化"
from torch.testing._internal.common_device_type import instantiate_device_type_tests, dtypes, onlyCUDA, skipCUDAIfNoMagma

class TestFoo(TestCase):
    @dtypes(torch.float32, torch.float64)                # 每个 dtype 生成一个测试
    def test_basic(self, device, dtype):                 # device 是字符串："cpu" / "cuda:0"
        x = torch.randn(3, device=device, dtype=dtype)
        ...

    @onlyCUDA
    @dtypes(torch.half)
    def test_cuda_only(self, device, dtype): ...

instantiate_device_type_tests(TestFoo, globals())        # 生成 TestFooCPU、TestFooCUDA（有 GPU 时）
                                                         # 并从 globals() 里删掉泛型类 TestFoo，免得它被当成测试运行
```

`instantiate_device_type_tests` 为每种可用设备生成一个子类，并**自己**把泛型类从传入的命名空间里删掉（源码 `common_device_type.py` 末尾的 `del scope[generic_test_class.__name__]`），所以之后再写一句 `del TestFoo` 会 `NameError`——老教程里常见的这一行是多余的。测试名加上 `_cpu` / `_cuda` 后缀和 dtype 后缀。可用的装饰器包括 `@dtypes`、`@dtypesIfCUDA`（CUDA 上不同的 dtype 集）、`@onlyCPU` / `@onlyCUDA` / `@onlyNativeDeviceTypes`、`@skipCUDAIf(cond)`、`@precisionOverride({torch.half: 1e-2})`、`@largeTensorTest("20GB")`（显存不够时跳过）、`@deviceCountAtLeast(2)`。

这套机制对外部后端也开放：新设备通过 `common_device_type` 的注册接口挂进来，同一份测试就会在它上面实例化——这就是"OpInfo 是后端一致性套件"的含义。

**比较与容差**。`torch.testing.assert_close(actual, expected, rtol=..., atol=...)` 是标准比较函数，默认容差按 dtype：

| dtype | rtol | atol |
|---|---|---|
| float64 | 1e-7 | 1e-7 |
| float32 | 1.3e-6 | 1e-5 |
| float16 | 1e-3 | 1e-5 |
| bfloat16 | 1.6e-2 | 1e-5 |

Table: torch.testing.assert_close 各 dtype 的默认容差

它还检查 dtype、device、shape 是否相同（可关闭），处理 NaN（`equal_nan`）、复数、稀疏与量化 Tensor。[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)讨论过混合精度的容差需要"有依据"；这张表就是依据的起点——bf16 的有效精度只有 8 位二进制（含隐含位），相邻两数的相对间隔（eps）是 2⁻⁷ ≈ 7.8e-3，1.6e-2 约为它的两倍。

**构造输入**。`torch.testing.make_tensor(shape, device=, dtype=, low=, high=, noncontiguous=True, requires_grad=True)` 是 OpInfo 的 `sample_inputs_func` 大量使用的工具：对整数 dtype 给整数、对 bool 给 bool、可以要求非连续、可以排除零（测除法）、可以在指定区间取值。

### 4. gradcheck 的内部

[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)说"用 `gradcheck`，必须 float64"。这一节说它做了什么，从而知道它能抓什么、抓不到什么。

`torch.autograd.gradcheck(fn, inputs)` 的核心是比较两个 Jacobian——左边一列完全不碰被测的反向代码，右边一列完全依赖它：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：gradcheck 的内部：数值 Jacobian 与实现无关，解析 Jacobian 完全依赖被测的反向实现，逐元素比较
flowchart TB
    IN["<b>被测函数 $$y = f(x)$$</b><br/>$$x$$ 为 float64 且 requires_grad=True"]
    subgraph num["数值 Jacobian：与实现无关的真值"]
        N1["<b>对每个输入元素 $$x_i$$：</b><br/>• 把 $$x_i$$ 改成 $$x_i$$ + eps 和 $$x_i$$ − eps<br/>• 各跑一次前向（共 2 × 输入元素数 次）"]
        N2["$$J_{\text{num}}$$ 的第 $$i$$ 列 = $$\dfrac{f(x_i + \text{eps}) - f(x_i - \text{eps})}{2\,\text{eps}}$$<br/>• eps 默认 1e-6<br/>• float32 的差分淹没在舍入里，所以必须 float64"]
        N1 --> N2
    end
    subgraph ana["解析 Jacobian：被测的反向实现"]
        A1["<b>对每个输出元素 $$y_j$$：</b><br/>• grad_output = one-hot 向量 $$e_j$$<br/>• 调用一次 backward（共 输出元素数 次）"]
        A2["$$J_{\text{ana}}$$ 的第 $$j$$ 行 = $$\partial y_j / \partial x$$<br/>来自 derivatives.yaml 或自定义 backward"]
        A1 --> A2
    end
    CMP["<b>逐元素比较 $$J_{\text{num}}$$ 与 $$J_{\text{ana}}$$</b><br/>allclose，atol=1e-5、rtol=1e-3"]
    FAST["<b>快模式 fast_mode=True</b><br/>• 取随机向量 $$u$$、$$v$$<br/>• 左边只算 $$v^\top J u$$ 的数值值<br/>• 右边只算一次 $$v^\top J$$ 再点乘 $$u$$<br/>• O(1) 次前向 + O(1) 次反向"]
    IN --> N1
    IN --> A1
    N2 --> CMP
    A2 --> CMP
    CMP -.- FAST

    classDef truth fill:#e8f5e9,stroke:#2e7d32;
    classDef tested fill:#fff8e1,stroke:#f9a825;
    classDef note fill:#f4f4f4,stroke:#888;
    class N1,N2 truth;
    class A1,A2 tested;
    class FAST note;
```

| Jacobian | 怎么算 | 代表什么 |
|---|---|---|
| 数值 Jacobian $$J_{\text{num}}$$ | 对每个输入元素 $$x_i$$ 加减 eps，各重新算一次前向，第 $$i$$ 列是 $$\dfrac{f(x_i + \text{eps}) - f(x_i - \text{eps})}{2\,\text{eps}}$$ | 与实现无关的真值 |
| 解析 Jacobian $$J_{\text{ana}}$$ | 对每个输出元素 $$y_j$$，用 one-hot 的 grad_output 调用一次 backward，第 $$j$$ 行是 $$\partial y_j / \partial x$$ | 被测的反向实现 |

Table: gradcheck 比较的两个 Jacobian

两者逐元素在 `atol=1e-5, rtol=1e-3` 内一致则通过。为什么必须 float64：eps 默认 1e-6，float32 只有 7 位有效数字，`f(x+eps) - f(x-eps)` 的差本身就在舍入误差里；float64 有 16 位，差分才有意义。

**慢模式**的代价是 O(输入元素数) 次前向 + O(输出元素数) 次反向，大 Tensor 不可行。**快模式**（`fast_mode=True`）用随机向量投影：取随机向量 $$u$$、$$v$$，比较 $$v^\top J u$$ 的数值与解析结果——只需 O(1) 次前向和反向。理论上可能漏掉恰好与 $$u$$、$$v$$ 正交的错误，实践中概率可忽略。PyTorch 自己的测试默认用快模式。

`gradcheck` 还能检查几件容易忽略的事。`check_undefined_grad` 和非确定性检测默认开启，其余三项要显式打开：

- **`check_undefined_grad`**：某些输出的 grad_output 为 None（未使用）时反向不崩；
- **`check_batched_grad`**：反向对 vmap 友好（批量 grad_output）；
- **`check_forward_ad`**：forward-mode AD（dual number）的结果与数值 Jacobian 一致；
- **`check_grad_dtypes`**：梯度 dtype 与输入一致；
- **非确定性检测**：同一输入算两次反向结果不同 → 报 nondeterministic 错误，而不是模糊的数值不匹配。

`gradgradcheck` 对**反向函数本身**做 gradcheck：把 backward 当成一个从 (input, grad_output) 到 grad_input 的函数，检查它的导数。这抓的是"反向公式里某个中间量没有接入计算图"这类错误——一阶 gradcheck 发现不了，二阶优化（如 Hessian-vector product、梯度惩罚）时才会炸。对线性算子（《C++ 扩展与自定义算子》的 `scale_shift`）二阶导恒为零，`gradgradcheck` 平凡通过；对 gelu、softmax、attention 这类非线性算子，它是必要的。

> [!NOTE] Java 经验参照：基于性质的测试
> `gradcheck` 断言的不是某个期望值，而是"解析导数 = 数值导数"这条对任何输入都应成立的性质，这一点与 jqwik 这类 property-based testing 相同。不同的是输入由调用者给定：它不随机生成输入，也不会把失败用例缩小，覆盖哪些 shape、哪些数值区间仍要靠 `sample_inputs_func` 来选。

### 5. 确定性

框架测试有一个应用测试很少遇到的敌人：**同一份代码同一输入，两次结果不同**。来源：

- **GPU 归约顺序**：浮点加法不满足结合律，atomicAdd 的顺序随线程调度变化 → index_add、scatter_add、embedding 反向；
- **cuBLAS / cuDNN**：算法自动选择（不同 workspace、不同 split-K）→ 结果在容差内不同；
- **随机数**：Dropout、randn；多进程时各 rank 的种子；
- **异步与竞态**：Stream 依赖没建对，偶发读到旧数据。

工具：`torch.use_deterministic_algorithms(True)` 让非确定性算子改用确定性实现或直接报错（配合 `CUBLAS_WORKSPACE_CONFIG=:4096:8`）；`torch.manual_seed` 与 `torch.testing._internal.common_utils.TestCase` 每个测试前重置种子；`freeze_rng_state()` 上下文。

即使如此，几十万个测试实例中总有一些偶发失败（flaky）。它不是靠更仔细写测试能消灭的，只能靠流程管理——放在第五章 §2 讲。

### 6. 编译器与分布式的测试

**编译器**的 oracle 是 eager：同一函数 `torch.compile` 后结果应与不编译一致。`test/inductor/test_torchinductor_opinfo.py` 把整个 `op_db` 在 Inductor 下跑一遍，与 eager 比对，容差放宽（融合改变了浮点运算顺序）；`inductor_expected_failures_single_sample` 列出已知不支持的算子。Dynamo 测试关心捕获行为：`torch._dynamo.testing.CompileCounter` 统计触发了几次编译、几个 graph break，`fullgraph=True` 断言没有 break。[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)讨论的 Guard、动态 shape、重编译都有对应的测试类。

**分布式**的困难是每个测试需要多个进程。`torch.testing._internal.common_distributed.MultiProcessTestCase` 为每个测试方法 spawn `world_size` 个进程，每个进程跑同一个测试函数，rank 从 `self.rank` 取；`@skip_if_lt_x_gpu(2)` 在 GPU 不够时跳过。它慢（每个测试重新初始化进程组），所以有两个轻量替代：`MultiThreadedTestCase` 用线程模拟 rank（共享一个进程，快，但只能测逻辑不能测 NCCL）；`FakeProcessGroup`（`FakeStore` 后端）让集合通信直接返回而不真正通信，用于单进程验证 DTensor 的 shape 推导和 FSDP 的分片逻辑。[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)讨论的 DTensor 有专门的 `DTensorTestBase` 和 `@with_comms` 装饰器。

### 7. `test/` 目录导读

- **test/**
  - test_torch.py                 Tensor 基础操作、大杂烩（历史原因最大的文件）
  - test_ops.py                   OpInfo 模板：一致性、dtype、out=、非连续、参考实现
  - test_ops_gradients.py         OpInfo 模板：gradcheck / gradgradcheck
  - test_ops_fwd_gradients.py     OpInfo 模板：forward AD
  - test_autograd.py              Autograd 引擎本身：图构建、hook、异常、checkpoint
  - test_nn.py                    nn.Module 与各层
  - test_binary_ufuncs.py / test_unary_ufuncs.py / test_reductions.py    按算子类别的专项模板
  - test_tensor_creation_ops.py / test_view_ops.py / test_indexing.py
  - test_cuda.py                  CUDA 运行时：Stream、Event、Caching Allocator、Graphs
  - test_meta.py                  Meta 实现与真实实现一致
  - test_decomp.py                _refs / decomposition 与原算子一致
  - test_fake_tensor.py
  - dynamo/                       Dynamo：捕获、Guard、graph break、重编译
  - inductor/                     Inductor：codegen、融合、OpInfo 全量、CUDA Graphs
  - distributed/                  进程组、DDP、FSDP、TP、PP、DTensor、checkpoint
  - cpp_extensions/               C++ 扩展的构建与加载
  - cpp/                          C++ 单元测试（gtest）：api、jit、c10d、profiler 等（c10 与 ATen 的在各自目录的 test/ 下）
  - forward_backward_compatibility/    算子 Schema 的 BC/FC 检查（第七章 §3）
  - run_test.py                   统一入口：分片、超时、重跑、禁用列表

跑单个文件：`python test/test_ops.py -k test_noncontiguous_samples_add`；跑一类：`python test/run_test.py -i test_autograd`。C++ 测试在构建时 `BUILD_TEST=1` 生成到 `build/bin/`。

## 四、第三关：没有变慢

正确性有明确的 oracle；性能没有——"变慢了"要先回答"比什么慢、慢多少算问题、噪声有多大"。[《性能优化与调试》的「Benchmark 方法」一章](/pytorch-performance-optimization-and-debugging.html#三度量2benchmark-方法怎么得到可信的数字)建立了单次测量的纪律（同步、warmup、中位数、口径），这一章讨论把它变成**持续的、自动的**检查。

### 1. 微基准与指令数

`torch.utils.benchmark` 是《性能优化与调试》用过的工具，`Compare` 把多组结果排成表：

```python title="用 Timer 与 Compare 对比 native 与 fused"
from torch.utils.benchmark import Timer, Compare

results = []
for n in [1 << 10, 1 << 16, 1 << 22]:
    for label, stmt in [("native", "2.0 * x + 1.0"), ("fused", "myops.scale_shift(x, 2.0, 1.0)")]:
        x = torch.randn(n, device="cuda")
        results.append(Timer(stmt, globals={"x": x, "myops": myops}, label="scale_shift", sub_label=f"n={n}",
                             description=label).blocked_autorange(min_run_time=1))
Compare(results).print()      # 每行一个 sub_label（n），每列一个 description（native / fused）
```

GPU 时间有噪声（时钟、温度、其他进程），CPU 侧的框架开销更是如此。对 CPU 开销，`Timer.collect_callgrind()` 用 Valgrind 统计**指令数**而不是时间。指令数不受时钟和其他进程影响，除了程序自身的不确定性和 Python 解释器带来的少量抖动，结果是确定的，很小的变化也能看出来。PyTorch 用它衡量 Dispatcher 和 Python 绑定层的开销（`benchmarks/instruction_counts/`）：[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)讨论的"每个算子在 CPU 上的固定成本"就是这样被盯住的。

`benchmarks/operator_benchmark/` 是算子级的基准集合：每个算子按几种典型 shape 和 dtype 定义配置，输出可比较的 JSON。

> [!NOTE] Java 经验参照：JMH 与指令数
> `torch.utils.benchmark.Timer` 的位置相当于 JMH：自动确定迭代次数、多轮测量、报告中位数与离散程度，在 GPU 上还替调用者在计时边界做同步。`collect_callgrind` 的指令数回归在 JVM 上难以照搬：同一段 Java 代码执行多少条指令取决于 JIT 编译到了哪一级、GC 何时介入，逐次运行不同，JMH 因此靠多个 fork、多轮预热后的时间分布下结论。PyTorch 的 C++ 分发路径是提前编译好的，同一输入的指令数基本固定，才能用它检测很小的变化。

### 2. 端到端：TorchBench 与编译器看板

微基准看不到的问题（算子组合、显存分配模式、编译器的融合决策）要靠整模型。**TorchBench**（`pytorch/benchmark` 仓库）收集了上百个真实模型的可运行版本，统一接口；`benchmarks/dynamo/` 下的脚本在它之上加上 HuggingFace 和 TIMM 两个套件，构成 `torch.compile` 的三大基准集：

```bash title="benchmarks/dynamo/ 下的三大基准集脚本"
python benchmarks/dynamo/torchbench.py --performance --training --amp --backend=inductor --only=resnet50
python benchmarks/dynamo/huggingface.py --accuracy --inference --bfloat16 --backend=inductor
```

`--performance` 报告相对 eager 的加速比、编译时间、显存压缩比；`--accuracy` 用放宽容差的 `torch._dynamo.utils.same` 比对结果——这是编译器的正确性测试，与第三章 §6 互补：OpInfo 测单算子，这里测整模型。

这些基准每晚在固定的 A100 / H100 / B200 机器上跑，结果汇总到 HUD（hud.pytorch.org）的 TorchInductor Performance Dashboard：几何平均加速比、通过率、编译时间的逐日曲线。**回归的定义是曲线上的拐点**：假设某天加速比从 1.8× 掉到 1.6×，就在那天合入的 PR 里 bisect。

### 3. 性能守门的三个难题

**噪声**。GPU 基准的运行间方差常有 2–5%，比很多真实回归还大。手段：锁定 GPU 时钟（`nvidia-smi -lgc`）、固定机器、多次运行取中位数、A/B 交替运行而不是先跑完 A 再跑 B；对 CPU 侧用指令数替代时间。

**阈值**。每个 PR 都跑全套基准太贵（几小时 GPU 时间），所以分层：PR 上只跑少量 smoke 模型、宽阈值；主干每晚跑全套；回归确认后人工 bisect。阈值定得太严，噪声触发误报，大家开始忽略；定得太松，回归积累到看板上才发现，此时已经有几十个 PR 需要排查。

**归因**。性能回归常常不是某个 PR 直接导致的：一个改动让某个融合决策变了，另一个改动让某个 Kernel 的 occupancy 掉了。nightly 之间 bisect 到 PR 后，还要用[《性能优化与调试》「Profiler 与 Nsight」一章](/pytorch-performance-optimization-and-debugging.html#四度量3profiler-与-nsight怎么看出瓶颈属于哪一类)的 Profiler 定位到具体 Kernel。这是"性能测试比正确性测试更依赖人"的原因，也是为什么性能守门大部分放在合入**之后**（第五章 §1 的分层）。

## 五、第四关：审查、CI 与合入

前两关是开发者自己做的验证。合入主干意味着改动开始影响所有人，所以验证必须变成**强制的、自动的、有人负责的**。

### 1. CI 分层与目标确定

第一章 §3 说过，每个 PR 跑全部几十万测试不可能。PyTorch 的 CI 分成几层：

- **pull**：每个 PR 的每次提交触发。Linux CPU 上的构建和分片后的测试；CUDA、ROCm、XPU 只编译不测试。目标：拦住大多数错误
- **trunk**：在 PR 下评论 `@pytorchbot merge` 时，机器人自动加上 `ciflow/trunk` 标签触发，通过才合入（也可以提前手动加标签）；合入后在主干的提交上再跑。CUDA 测试（含多 GPU）、macOS、Windows、ROCm 都在这一层
- **periodic**：主干上定时，工作日每天六次、周末每天两次。单机多卡、Debug 构建、慢模式的 gradcheck、更新的 CUDA 版本
- **slow**：标记为慢的测试单独一个 workflow，在主干上跑
- **inductor**：编译器的正确性与基准（第四章 §2）。改到编译器相关文件的 PR 会自动带上 `ciflow/inductor` 标签，主干上每个提交也跑；完整的性能基准每晚跑

在 `pull` 层内部，**目标确定**（Target Determination）按改动的文件排序测试：改了 `aten/native/cuda/Reduce.cu` 就先跑 reduction 相关的测试文件，历史上被这个文件的改动弄红过的测试排在前面。测试文件再被**分片**到多台机器并行。这是在"不能全跑"的前提下把漏网概率压到可接受的折中。

把几层和合入、回滚（§3）放在一张图里，能看到验证是分两段的：合入**前**先过 `pull`，评论 `merge` 后再过 `trunk`；合入**后**更慢更全的层在主干上继续跑，红了就回滚：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：CI 分层与合入、回滚：合入前过 pull 和 trunk 两层，合入后 trunk / periodic / slow / inductor 在主干上继续跑，红了就回滚
flowchart TB
    PR["PR 提交 / 更新"]
    TD["<b>Target Determination</b><br/>• 按改动文件给测试文件排序<br/>• 历史上被它弄红过的排前面，再分片到多机"]
    PULL["<b>pull 层：PR 的每次提交</b><br/>• Linux CPU 构建 + 测试<br/>• CUDA / ROCm / XPU 只编译"]
    FIX["回到 PR 修复"]
    REVIEW["<b>审批</b><br/>merge_rules.yaml 按路径指定批准人"]
    BOT["<b>评论 @pytorchbot merge</b><br/>机器人自动加 ciflow/trunk 标签"]
    TRUNK["<b>trunk 层：合入前</b><br/>• CUDA 测试（含多 GPU）<br/>• macOS、Windows、ROCm"]
    MERGE["<b>合入主干</b><br/>所需 CI 全绿后由机器人执行"]
    TRUNK2["<b>trunk 层：主干上再跑</b><br/>对每个合入后的提交"]
    PERIODIC["<b>periodic / slow：在主干上跑</b><br/>• 单机多卡<br/>• Debug 构建<br/>• 慢模式 gradcheck<br/>• 慢测试"]
    IND["<b>inductor 专项</b><br/>编译器正确性在提交上跑，完整性能基准每晚跑"]
    REVERT["<b>@pytorchbot revert -m 原因</b><br/>先恢复主干再讨论"]
    NIGHTLY["主干保持绿色 → 每晚构建 nightly"]

    PR --> TD --> PULL
    PULL -->|"红"| FIX --> PR
    PULL -->|"绿"| REVIEW --> BOT --> TRUNK
    TRUNK -->|"红"| FIX
    TRUNK -->|"绿"| MERGE
    MERGE --> TRUNK2 --> NIGHTLY
    MERGE --> PERIODIC
    MERGE --> IND
    TRUNK2 -.->|"红"| REVERT
    PERIODIC -.->|"红"| REVERT
    IND -.->|"看板出现拐点，bisect 到 PR"| REVERT
    REVERT -.-> FIX

    classDef pre fill:#e3f2fd,stroke:#1565c0;
    classDef post fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef bot fill:#fff8e1,stroke:#f9a825;
    class TD,PULL,TRUNK pre;
    class TRUNK2,PERIODIC,IND,NIGHTLY post;
    class FIX,REVERT bad;
    class REVIEW,BOT,MERGE bot;
```

蓝色是合入前的验证，绿色是合入后的验证：越慢、越依赖特殊硬件的测试越靠后，代价是它们发现的问题要靠回滚而不是靠拦截来处理。

> [!NOTE] Java 经验参照：CI 分层与选测试
> `pull` / `trunk` / `periodic` 三层大致对应 Java 项目里常见的 PR 检查 / 合并队列里的检查 / 定时构建。目标确定在 Java 这边没有同等的默认机制：Gradle 默认只在输入没变时整体跳过一个模块的 `test` 任务，粒度是模块。PyTorch 的测试集中在一个仓库的 `test/` 目录下，没有模块边界可用，所以按改动的文件和历史失败记录给测试文件排序。

### 2. flaky 的流程化处理

第三章 §5 说过，几十万个测试实例中总有偶发失败。处理它的机制必须是自动的，否则**flaky 测试的成本不是那一个测试，而是它让所有人开始忽略红色的 CI**：

- **CI 检测到某测试在主干上偶发失败**
  - → 机器人自动开一个 "DISABLED test_xxx (__main__.TestFoo)" issue
  - → 测试运行器启动时拉取这个列表，跳过其中的测试；PR 不再因它变红
  - → 定期任务 rerun-disabled-tests 重跑被禁用的测试
  - → 连续通过一段时间后自动关 issue，测试恢复

被禁用的测试列表是公开的，一个模块下禁用测试堆积，是该模块维护者的待办。

> [!NOTE] Java 经验参照：flaky 测试
> Java 项目处理 flaky 测试多半靠人：给测试加 `@Disabled`，或在 Surefire 里配 `rerunFailingTestsCount` 重跑，何时恢复取决于有没有人记得。PyTorch 把"发现 → 禁用 → 定期重跑 → 恢复"整条链交给机器人，是因为几十万个测试实例下人工跟不过来。

### 3. 审批、合入与回滚

**审批规则**在 `.github/merge_rules.yaml` 中按路径定义：改 `aten/src/ATen/native/cuda/` 需要哪些人批准，改 `torch/distributed/` 需要哪些人，改 `native_functions.yaml`（第七章 §3 的契约）有额外的审批要求。这是把"谁对哪块代码负责"写成机器可执行的规则。

**合入**由机器人执行：审批通过后在 PR 下评论 `@pytorchbot merge`，机器人触发 `trunk` 层，等所需的 CI 通过后合入；`-f "原因"` 可以在紧急情况下跳过这些检查，但必须写明原因。人不直接点合并按钮，是为了让"CI 必须绿"成为默认规则，例外都留下记录。

**回滚**同样机器化：主干红了，任何维护者评论 `@pytorchbot revert -m "原因" -c nosignal`，先恢复主干再讨论——主干保持绿色的优先级高于任何单个改动。

**lint** 统一由 `lintrunner` 运行：ruff、clang-format、clang-tidy、Pyrefly（类型检查）以及几十个自定义规则（比如禁止在某些目录 `#include` 某些头文件），本地 `lintrunner -a` 自动修复，CI 用同一配置——本地过了 CI 就不会因格式变红。

改动合入了。它现在在主干上，每晚随 nightly 构建。但到用户手里还要等下一个版本。

## 六、第五关：发布

### 1. 节奏与分支

2.10（2026 年 1 月）及以前，小版本大约三个月一个；2026 年起缩短到大约两个月：2.11 在 3 月，之后依次是 5 月、7 月、9 月、10 月，2.16 在 12 月。补丁版本不是每个小版本都有，近几个小版本最多出一个。流程：

1. 主干持续合入 → 每天构建 nightly（pip install --pre torch --index-url .../nightly/cu132）
2. 发布前约 3～4 周 cut 出 release/2.x 分支 → 发布候选 RC1、RC2 …（分支只接受 cherry-pick：在 "release tracker" issue 里申请，限于回归修复、关键 bug、文档）
3. 正式发布 2.x.0
4. 补丁 2.x.1、2.x.2：同样走 cherry-pick 流程

下面的分支图里，主干一直往前走并每天出 nightly，release 分支从 cut 那一刻起只靠 cherry-pick 前进，RC 和正式版、补丁版都是它上面的 tag：

```mermaid
%% 图：节奏与分支：主干每天出 nightly，release 分支从 cut 起只靠 cherry-pick 前进，RC 与正式版是它上面的 tag
gitGraph TB:
    commit id: "PR 合入（每天出 nightly）"
    commit id: "更多 PR 合入"
    branch release/2.x
    checkout release/2.x
    commit id: "cut：距发布约 3～4 周"
    commit id: "RC1" tag: "v2.x.0-rc1"
    checkout main
    commit id: "新特性 A（进下个版本）"
    commit id: "回归修复 B"
    checkout release/2.x
    cherry-pick id: "回归修复 B"
    commit id: "RC2" tag: "v2.x.0-rc2"
    commit id: "正式发布" tag: "v2.x.0"
    checkout main
    commit id: "新特性 C"
    commit id: "关键 bug 修复 D"
    checkout release/2.x
    cherry-pick id: "关键 bug 修复 D"
    commit id: "补丁" tag: "v2.x.1"
    checkout main
    commit id: "继续合入 → 下次 cut"
```

一个改动合入主干后，落在哪个版本取决于它相对 cut 日期的位置。想让用户尽早用到、或想让用户尽早暴露问题，就是 nightly 存在的理由——第八章会讲使用者怎样利用它。

> [!NOTE] Java 经验参照：发布节奏与 LTS
> JDK 每六个月一个特性版本，每两年有一个由各厂商长期维护的 LTS，团队可以在一个 LTS 上停几年，只收安全补丁。PyTorch 大约两个月一个小版本，没有 LTS，补丁版本通常只出给最近的小版本。所以第八章的跟随策略对使用者是必需的，不是可选的。

### 2. 制品：wheel 矩阵与 ABI

用户装的是预编译 wheel。2.16 发布的矩阵：

- **Python 版本**：× 3.11 ~ 3.15，3.14 和 3.15 另有自由线程版（3.14t、3.15t）
- **加速后端**：× CPU / CUDA 13.2（PyPI 默认）/ CUDA 13.4 / CUDA 13.5 / ROCm 10.1 / ROCm 10.2 / XPU
- **平台**：× Linux x86_64 / Linux aarch64 / Windows / macOS arm64，不是每种后端都有全部平台

三个维度各自绑定一部分 ABI，[《C++ 扩展与自定义算子》「构建、ABI 与分发」一章](/extending-pytorch-cpp-extensions-and-custom-operators.html#十构建abi-与分发)列出的因素可以逐一归到某一维上：

| 维度 | 取值（2.16） | 落在这一维上的 ABI 约束 |
|---|---|---|
| Python 版本 | 3.11 / 3.12 / 3.13 / 3.14 / 3.15 | CPython 扩展 ABI：wheel 文件名里的 `cp312-cp312` 标签，`torch/_C.cpython-*.so` 只能被同一小版本的解释器加载 |
| 加速后端 | CPU / CUDA 13.2、13.4、13.5 / ROCm 10.1、10.2 / XPU | `+cu132` 本地版本标识<br/>CUDA minor version compatibility——13.x 编出的 wheel 可以在任何 13.y 的驱动上运行，但 C++ 扩展仍要用与 wheel 相同的 CUDA 版本编译<br/>`nvidia-*` PyPI 包（cuBLAS、cuDNN、NCCL）的版本随之固定 |
| 平台 | Linux x86_64 / Linux aarch64 / Windows / macOS arm64 | manylinux 标签规定 glibc 最低版本（`manylinux_2_28` 即 glibc 2.28）<br/>libstdc++ 的 CXX11 ABI（Linux 官方 wheel 2.6 起部分、2.7 起全部切到 cxx11 ABI；v2.16.0 里 `torch._C._GLIBCXX_USE_CXX11_ABI` 恒为 `True`）<br/>C++ 标准：2.12 起是 C++20，扩展也要用支持 C++20 的编译器<br/>Windows 绑定 MSVC 运行时<br/>macOS 绑定最低系统版本 |

Table: wheel 矩阵的三个维度与 ABI 约束

每个组合一个 wheel，`torch==2.16.0+cu132` 的 `+cu132` 是本地版本标识（[《Python 在 AI-Infra（17）：项目工程化与生产交付》的「AI-Infra 的依赖难题」一章](/python-engineering-and-production-delivery.html#五ai-infra-的依赖难题)讨论过）。CUDA wheel 不再打包整个 CUDA Toolkit，而是依赖 NVIDIA 发布在 PyPI 上的包（`cuda-toolkit`、`nvidia-cublas`、`nvidia-cudnn-cu13`、`nvidia-nccl-cu13` 等），Linux 上 `libtorch_cuda.so` 在加载时通过 rpath 找到它们；Windows 的 CUDA wheel 从 2.16 起也改成这样。`libtorch` 压缩包提供纯 C++ 使用（CMake 的 `find_package(Torch)`）。

《C++ 扩展与自定义算子》列出的五个因素在这里有了全貌：wheel 的每个维度都是 ABI 的一部分，C++ 扩展必须与其中一个具体组合匹配。Linux wheel 从 2.6 起分批、到 2.7 全部切到 cxx11 ABI（此前长期是旧 ABI），这是一次典型的"制品层面的破坏性变更"，扩展作者需要重新编译。2.12 把 C++ 标准从 C++17 提到 C++20 是另一次：头文件里用到 C++20，仍用 `-std=c++17` 编译的扩展会编不过。这是第七章 §4 的话题。

> [!NOTE] Java 经验参照：jar 与 wheel
> Maven Central 上的一个 jar 装的是字节码，同一个文件可以在任何平台、任何不低于其目标版本的 JVM 上运行。一个 torch wheel 装的是机器码，只在矩阵的一个格子里能用：换 Python 小版本、换 CUDA 大版本、换操作系统，都要换一个文件。Java 里最接近的是带 JNI 本地库的 jar（例如按 `linux-x86_64` 这类 classifier 分发的 netty-tcnative），但它绑定的只有操作系统和 CPU 架构；这里编译器的标准库 ABI、CUDA 版本、GPU 架构也都是二进制兼容性的一部分。

### 3. 平台支持窗口

每个版本支持的 CUDA、Python、操作系统和 GPU 架构是一个滑动窗口，在 cut 分支时决定：

- **CUDA**：通常同时支持两到三个版本，新版本加入时最老的退出：2.14 有 12.6、13.0、13.2，2.15 有 13.2、13.4，2.16 有 13.2、13.4、13.5。CUDA 12 的 wheel 到 2.14 为止，驱动还停在 CUDA 12 的集群要先规划驱动升级
- **Python**：新 Python 先以实验状态加入，再转为正式支持；到 EOL 前后移除，2.15 起不再支持 3.10
- **GPU 架构**：老架构陆续从默认 wheel 的 TORCH_CUDA_ARCH_LIST 中移除，需要时自行从源码构建（第二章 §3）。现在的 x86_64 wheel 从 Turing（7.5）起，Maxwell、Pascal、Volta 都已不在内
- **操作系统**：macOS x86_64 wheel 最后一个版本是 2.2，2.3 起只有 arm64

具体窗口以每个版本的发布说明为准。对 AI-Infra 工程师的含义是：**集群的驱动版本、容器镜像的 CUDA 版本和 PyTorch 版本是一个需要一起规划的矩阵**，[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)优化报告里"版本"一栏、第八章的兼容矩阵管理都是这个原因。

### 4. 治理

PyTorch 于 2022 年进入 Linux Foundation 下的 PyTorch Foundation。技术决策由核心维护者与各模块维护者（`docs/source/community/persons_of_interest.md`）负责，第五章 §3 的 `merge_rules.yaml` 是这份名单的机器可读版本；大的设计变更先在 `pytorch/rfcs` 仓库提 RFC 讨论。对使用者的意义是：一个功能的走向可以在 RFC 和 issue 里提前看到，而不是等发布说明。

> [!NOTE] Java 经验参照：设计提案与治理
> `pytorch/rfcs` 里的 RFC 相当于 OpenJDK 的 JEP：大的设计变更先写成公开文档讨论，再进入实现。PyTorch Foundation 加各模块维护者的结构，对应 OpenJDK 的治理章程加各 Project 的 lead 与 reviewer。差别是 Java 另有一份独立于实现的语言与虚拟机规范（经 JCP 的 JSR 定稿），PyTorch 没有规范文档，"正确行为"由主干实现和它的测试定义。

改动随 2.x.0 发布了。最后一关，也是最难的一关：用户升级之后，他们的东西还能用吗？

## 七、第六关：用户升级不坏

正确性和性能是"这一版对不对"，兼容性是"下一版还能不能用"。PyTorch 有多个需要兼容的接口面，稳定程度差别很大，**分级**是在组合爆炸下唯一可行的策略：

| 接口面 | 稳定程度 | 机制 |
|---|---|---|
| Python API | stable 特性保证 BC；有明确的弃用流程 | §2 |
| 算子 Schema | 自动化 BC/FC 检查；序列化模型依赖它 | §3 |
| C++ API | 无 BC 保证；每个小版本都可能破坏扩展 | §4（稳定 ABI 子集、PrivateUse1 是缓解） |
| 序列化格式 | `torch.save` / state_dict 有版本机制 | §5 |
| 平台 | 滑动窗口，定期移除 | 第六章 §3 |

Table: 五个接口面的稳定程度与兼容机制

### 1. 特性阶段

PyTorch 文档把特性按成熟度分两级：

- **API-Stable**：长期维护，一般没有大的性能限制和文档缺口，预期保持向后兼容；确要破坏时，提前一个版本通知
- **API-Unstable**：仍在开发，API 和性能特征都可能随反馈、性能需要或算子覆盖情况改变

没有标 Unstable 的不等于都稳定，具体模块的文档开头常另有一行说明：DTensor（`torch.distributed.tensor`）和 `torch.distributed.pipelining` 都写着处于 alpha、仍在开发，`torch.compiler.precompile` 写的是 prototype。上生产之前先看这一行，它决定了升级时要不要预留改代码的时间。

### 2. Python API：弃用周期

stable API 的弃用流程：先在一个版本中发出警告（`FutureWarning` 或 `DeprecationWarning`，说明替代方案和删除时间），保留至少一个小版本（通常两个），然后删除。例如 `torch.symeig` 在 1.9 弃用、2.0 移除；`torch.jit.script` / `trace` / `load` 等 TorchScript 前端在 2.5 标为弃用、2.16 移除，调用直接报 `AttributeError`；`torch.load` 的 `weights_only` 默认值从 False 改为 True，在 2.4 开始警告、2.6 切换。**用户看到 `FutureWarning` 就应当改代码——它不是噪音，是倒计时**（第八章 §2 会把它变成 CI 规则）。

> [!NOTE] Java 经验参照：弃用标记
> `FutureWarning` 的作用相当于 `@Deprecated(since = "…", forRemoval = true)`：告诉调用者这个接口将被删除、该改用什么。区别在发现的时机：Java 的弃用在编译期由 `javac` 报出，没被执行到的调用点也看得见；Python 的警告在运行到那一行时才发出，测试没覆盖的调用路径要到接口被删除的那个版本才报错。

### 3. 算子 Schema：BC 与 FC

[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html#二开发态1定义算子)说 Schema 是算子的契约。它被写进 `torch.export` 保存的图（`.pt2`）和过去保存的 TorchScript 模型，所以改 Schema 会影响已保存的模型。两个方向：

- **BC（向后兼容）**：新版本 PyTorch 能加载旧版本保存的模型 → 旧 Schema 的调用在新版本上仍能解析；
- **FC（向前兼容）**：旧版本 PyTorch 能加载新版本保存的模型 → 新 Schema 的调用在旧版本上仍能解析。

允许与不允许的改动：

| 改动 | BC | FC | 说明 |
|---|---|---|---|
| 新增算子 / 新增 overload | ✓ | ✗ | 旧版本不认识新算子 |
| 在末尾新增带默认值的参数 | ✓ | ✗ | 旧模型不传它，用默认值；新模型传了它，旧版本解析失败 |
| 删除参数、重命名、改类型、改默认值 | ✗ | ✗ | 直接禁止；要变化就新增 overload 并弃用旧的 |
| 修改实现（不改 Schema） | ✓ | ✓ | 但可能改变数值结果 |

Table: 算子 Schema 改动的 BC 与 FC

CI 里的 `test/forward_backward_compatibility/check_forward_backward_compatibility.py` 把当前构建的所有 Schema 与基线比较，任何 BC 破坏都会失败。PR 上的基线是**合并基点**（merge base）：CI 在那个提交上另编一份 PyTorch，导出它的全部 Schema（文件名仍叫 `nightly_schemas.txt`）；确有必要的改动加进 `ALLOW_LIST`，附带过期日期——防止列表无限增长。这就是第五章 §3 说 `native_functions.yaml` 有额外审批要求的原因。

语义变更走 **upgrader**：1.6 把 `torch.div` 从整数截断改为真除法，旧 TorchScript 模型里的 `div` 节点在加载时被 `torch/csrc/jit/operator_upgraders/` 中的规则替换：输入有浮点就用 `true_divide`，都是整数就用 `divide(rounding_mode="trunc")`，行为不变。模型文件里记录了保存时的算子版本号，加载时按版本号决定要应用哪些 upgrader。2.16 移除了 Python 侧的 `torch.jit.load`，这套规则只在 C++ 的 `torch::jit::load` 里还用得到；要在 Python 里读旧模型，得用 2.15 或更早的版本。

> [!NOTE] Java 经验参照：class 文件版本
> Schema 的 BC / FC 与 class 文件主版本号是同一种不对称：新 JVM 能加载旧版本编译出的 class（BC），旧 JVM 遇到更高主版本的 class 直接抛 `UnsupportedClassVersionError`（没有 FC）。不同在语义变更的处理：JVM 不改写旧字节码，靠的是已有指令的语义不变；PyTorch 允许算子语义变化，所以要在模型文件里记下算子版本号，加载时由 upgrader 把旧节点改写成等价的新调用。

### 4. C++ API：无保证、稳定子集与后端扩展点

`at::Tensor`、`c10::TensorImpl`、`TORCH_LIBRARY` 这些 C++ 接口**没有 BC 承诺**。每个小版本都可能改内部结构，[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)那样的扩展要针对具体 PyTorch 版本重新编译。这是有意为之的：C++ 层是实现，锁定它会让框架无法演进。

两个缓解措施：

**稳定 ABI 子集**。`torch/csrc/stable/` 提供一组有 ABI 稳定承诺的接口（`STABLE_TORCH_LIBRARY`、`torch::stable::Tensor`），底层通过 C 接口（`torch/csrc/inductor/aoti_torch/c/shim.h`，AOTInductor 也用它）与 libtorch 交互，隔开了 C++ 类布局。用它写的扩展一次编译可以跨多个 PyTorch 版本加载：编译时用宏 `TORCH_TARGET_VERSION` 指定要兼容的最低版本，用到比它更新的接口会编译失败。C 接口承诺至少两年不变。它只覆盖一部分功能，目的不是取代完整的 C++ API；源码层面也仍可能要改，例如目标版本设到 2.16 及以上时，Schema 里有 `SymInt` 的 Kernel 必须改用 `torch::stable::SymInt`。

**PrivateUse1**。[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)的 DispatchKey 列表里预留了 `PrivateUse1` 等几个 Key 给树外后端。一个新硬件厂商不需要把代码合进 PyTorch 主干，而是在自己的包里向 `PrivateUse1` 注册算子实现（十几个管内存的算子必须有，其余缺的先靠默认实现或退回 CPU）、用 `torch.utils.rename_privateuse1_backend("npu")` 起名、注册设备模块和 Allocator，用户就能写 `x.to("npu")`。Ascend NPU（`torch_npu`）等就是这样接入的。它把硬件后端的发布周期与 PyTorch 解耦，代价是后端要自己跟上每个版本的 C++ API 变化——而 OpInfo（第三章 §2）给了它们衡量算子覆盖度的标尺。

### 5. 序列化：`torch.save` 与 `state_dict` 的版本

`torch.save` 的文件是一个 zip 包：

```text title="torch.save 产物的 zip 结构"
model.pt（zip 包，所有记录都在顶层目录 model/ 下，目录名取自文件名）
└── model/
    ├── data.pkl      pickle 序列化的对象图（不含 Tensor 数据本身）
    │                 OrderedDict（state_dict）
    │                 ├── "bn.weight" → Tensor 引用：
    │                 │     ("storage", FloatStorage, key="0", "cpu", numel=64)
    │                 ├── "bn.bias"   → ("storage", FloatStorage, key="1", ...)
    │                 ├── ...
    │                 └── _metadata["bn"]["version"] = 2   ← nn.Module._version
    ├── data/0        storage key "0" 的原始字节（bn.weight）
    ├── data/1        storage key "1" 的原始字节（bn.bias）
    ├── data/...
    ├── version       zip 容器的格式版本号
    ├── byteorder     "little" / "big"，跨字节序机器加载时用
    ├── .format_version          "1"：storage 按 key 的数值顺序写入
    ├── .storage_alignment       "64"：data/<key> 在 zip 里按 64 字节对齐
    └── .data/serialization_id   这次保存的唯一 id
```

`data.pkl` 里只有对象图和 Tensor 的"引用"，真正的字节在 `data/<key>` 里，因此 `mmap=True` 才能按需读取；`_metadata` 挂在 `state_dict` 上，每个子模块前缀一条，`version` 就来自下面要说的 `_version`。

pickle 带来的问题是安全：反序列化可以执行任意代码。`torch.load(weights_only=True)` 使用受限的 unpickler，只允许 Tensor、基本容器和显式加入白名单（`torch.serialization.add_safe_globals`）的类型；2.6 起它是默认值；2.16 起这个模式还拒绝 1.6 之前的非 zip 格式，可信的旧文件要用 `weights_only=False` 读一次再重新保存。这是 §2 弃用流程的一个实例，也是为什么很多旧代码在 2.6 上报 `UnpicklingError`。`mmap=True` 让大 checkpoint 按需读取而不是一次载入内存。

> [!NOTE] Java 经验参照：反序列化过滤
> pickle 与 Java 原生序列化有同一个问题：反序列化时由数据决定实例化哪些类型，构造恶意数据就能执行代码。`weights_only=True` 对应 Java 的 `ObjectInputFilter`（JEP 290）：用白名单限定允许出现的类型。两边的默认值不同：Java 的过滤器要应用自己配置才生效；`torch.load` 从 2.6 起默认就是受限模式，要放宽的类型由调用者显式加入白名单。

**`state_dict` 的版本**。`nn.Module` 子类有一个类属性 `_version`，保存进 `state_dict` 的 metadata；加载时 `_load_from_state_dict` 拿到旧版本号，可以做升级：

```python title="_BatchNorm 用 _version 升级旧 state_dict"
class _BatchNorm(nn.Module):
    _version = 2
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        version = local_metadata.get("version", None)
        if (version is None or version < 2) and self.track_running_stats:
            # 版本 2 新增了 num_batches_tracked；旧 checkpoint 没有，补一个默认值
            key = prefix + "num_batches_tracked"
            if key not in state_dict:
                state_dict[key] = torch.tensor(0, dtype=torch.long)      # 有简化：源码优先用模块自己的初值
        super()._load_from_state_dict(...)
```

保存与加载两侧的版本号怎样对上、旧 checkpoint 在哪一步被"升级"：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 620}}}%%
%% 图：state_dict 的版本升级：保存时写入 _metadata 的 version，加载时 _load_from_state_dict 按版本补字段
flowchart TB
    SAVE["<b>保存时（旧版本代码）</b><br/>• _BatchNorm._version = 1<br/>• state_dict 只有 weight / bias / running_mean / running_var"]
    META["state_dict._metadata#91;'bn'#93;#91;'version'#93; = 1<br/>随 data.pkl 一起写进 model.pt"]
    LOAD["<b>加载时（新版本代码）</b><br/>_BatchNorm._version = 2，期望多一个 num_batches_tracked"]
    HOOK["load_state_dict 逐模块调用 _load_from_state_dict<br/>传入 local_metadata = _metadata#91;prefix#93;"]
    JUDGE{"version 缺失<br/>或低于 2？"}
    PATCH["补 state_dict#91;prefix + 'num_batches_tracked'#93; = 0<br/>再交给父类按名字装载"]
    PASS["直接按名字装载"]
    OK["加载成功，无需用户改 checkpoint"]
    SAVE --> META --> LOAD --> HOOK --> JUDGE
    JUDGE -->|"是（旧 checkpoint）"| PATCH --> OK
    JUDGE -->|"否（新 checkpoint）"| PASS --> OK

    classDef old fill:#fff8e1,stroke:#f9a825;
    classDef new fill:#e3f2fd,stroke:#1565c0;
    classDef good fill:#e8f5e9,stroke:#2e7d32;
    class SAVE,META old;
    class LOAD,HOOK,PATCH,PASS new;
    class OK good;
```

这就是 BatchNorm 在 1.0 之前加字段而旧 checkpoint 仍能加载的机制。自己写的 Module 加了 buffer 或改了参数名，应该走同样的路，而不是让用户手动改 checkpoint。[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)的 DCP 在此之上加了分片与 reshard；生态中的 `safetensors` 用纯 Tensor 字典 + JSON 头绕开了 pickle。

> [!NOTE] Java 经验参照：序列化版本号
> 两边都是"旧数据缺字段，由加载代码补上"：Java 在 `readObject` 里给旧流中没有的字段赋值，`_load_from_state_dict` 给旧 checkpoint 补 `num_batches_tracked`。不同在版本号的用法：`serialVersionUID` 只用来判等，不一致就抛 `InvalidClassException`，兼容演进时要保持它不变，`readObject` 也就无从知道数据是哪一版写的；`_version` 是随数据保存的递增整数，加载代码可以按"低于 2"这样的条件分支。



## 八、第七关：使用者如何跟随演进

前六关是 PyTorch 团队的事。但兼容性保证只是"框架不主动破坏你"，不等于"你什么都不用做"。AI-Infra 工程师维护的集群、镜像、C++ 扩展和 checkpoint，需要自己的一套跟随策略。

### 1. 版本策略：pin 什么、跟多紧

| 场景 | 版本策略 |
|---|---|
| 生产训练 / 推理 | pin 到具体版本（torch==2.16.0+cu132），连同 CUDA、驱动、扩展一起进镜像；只在计划内升级 |
| 开发与实验 | 跟最近的稳定小版本；每个小版本发布后一到两周内评估 |
| 关注中的新特性 | 用 nightly 或 RC 单独起环境试跑，不进主开发环境 |

Table: 三种场景的 PyTorch 版本策略

跟得太紧，每次小版本都在处理 FutureWarning 和扩展重编译；跟得太松，一次跨两三个版本的升级会同时撞上所有弃用，且性能改进（第四章看板上那些曲线）拿不到。可以采用的节奏是**每个小版本评估、每两个小版本升级一次**，按现在的发布节奏大约四个月一次。

### 2. 把弃用警告变成 CI 错误

第七章 §2 说 `FutureWarning` 是倒计时。让它在自己的 CI 里变成错误，就不会在升级那天集中爆发：

```bash title="pytest 里把弃用警告变成错误"
python -W error::FutureWarning -W error::DeprecationWarning -m pytest tests/
```

配合 pytest 的 `filterwarnings` 可以精确到具体消息，对暂时无法处理的加白名单并注明版本。这样每个小版本的弃用都在它发出警告的那个版本被处理掉，而不是在删除的版本才发现。

> [!NOTE] Java 经验参照：弃用即错误
> 这相当于给 `javac` 加 `-Xlint:deprecation -Werror`，让弃用在自己的构建里就失败。差别仍是编译期与运行期：`javac` 检查全部源码，`-W error::FutureWarning` 只对测试执行到的代码生效，这条规则管多宽取决于测试覆盖率。

### 3. 升级 playbook

一次升级按风险从低到高分层验证，每层都有明确的通过标准：

- **1. 读发布说明**：先看 "Backwards Incompatible Changes" 和 "Deprecations"，再看与自己相关的模块；核对第六章 §3 的平台窗口
- **2. 重编译扩展**：所有 C++ / CUDA 扩展针对新版本重编译（第七章 §4：C++ 无 BC 保证），同时核对编译器够不够新（2.12 起要 C++20）；扩展自己的测试全过
- **3. CPU 单元测试**：自己项目的测试套件在新版本上跑一遍；FutureWarning 当错误
- **4. 单卡功能测试**：小模型跑几十步，loss 曲线与旧版本在容差内一致（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)的正确性测试）
- **5. checkpoint 兼容**：用旧版本保存的 checkpoint 在新版本加载并继续训练；注意 weights_only 之类的默认值变化（第七章 §5）
- **6. 多卡与 compile**：DDP / FSDP 与 torch.compile 各跑一轮；编译时间与 graph break 数量对比
- **7. 性能基线**：与旧版本在同一硬件上对比 Benchmark（《性能优化与调试》的口径）；变慢的项归因后再决定是否接受
- **8. 灰度**：先升级一部分作业或一个集群分区，观察一段时间再全量

流程图里每一步都有明确的输出物，通过才进下一步，失败则回到旧镜像 tag——回退的成本在每一层都一样低，这是分层的前提：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：升级 playbook 的八步：每步有明确输出物，通过才进下一步，失败则换回旧镜像 tag
flowchart TB
    S1["<b>1. 读发布说明</b><br/>输出：BC 变更与弃用清单、平台窗口核对结果"]
    S2["<b>2. 重编译 C++ / CUDA 扩展</b><br/>输出：针对新版本的扩展制品，扩展自测全过"]
    S3["<b>3. 在隔离环境安装 + CPU 单元测试</b><br/>输出：-W error::FutureWarning 下测试全绿"]
    S4["<b>4. 单卡功能测试</b><br/>输出：小模型几十步 loss 曲线，与旧版本容差内一致"]
    S5["<b>5. checkpoint 兼容</b><br/>输出：旧 checkpoint 在新版本加载并续训成功"]
    S6["<b>6. 多卡与 compile</b><br/>输出：DDP / FSDP / torch.compile 各一轮，编译时间与 graph break 对比"]
    S7["<b>7. 性能基线对比</b><br/>输出：同硬件 Benchmark 表，变慢项已归因并决定是否接受"]
    S8["<b>8. 灰度</b><br/>输出：部分作业或一个分区运行一段时间的观察记录"]
    DONE["<b>全量升级</b><br/>新镜像 tag 成为默认"]
    BACK["<b>回退：换回旧镜像 tag</b><br/>镜像含完整兼容矩阵，不在启动时 pip install"]
    S1 -->|"通过"| S2 -->|"通过"| S3 -->|"通过"| S4 -->|"通过"| S5 -->|"通过"| S6 -->|"通过"| S7 -->|"通过"| S8 -->|"通过"| DONE
    S1 -.->|"有无法接受的 BC 变更"| BACK
    S2 -.->|"失败"| BACK
    S3 -.->|"失败"| BACK
    S4 -.->|"失败"| BACK
    S5 -.->|"失败"| BACK
    S6 -.->|"失败"| BACK
    S7 -.->|"回归不可接受"| BACK
    S8 -.->|"线上异常"| BACK

    classDef low fill:#e8f5e9,stroke:#2e7d32;
    classDef mid fill:#fff8e1,stroke:#f9a825;
    classDef high fill:#e3f2fd,stroke:#1565c0;
    classDef bad fill:#ffebee,stroke:#c62828;
    class S1,S2,S3 low;
    class S4,S5,S6,S7 mid;
    class S8,DONE high;
    class BACK bad;
```

每一层失败都有回退路径：镜像是版本化的，回退就是换回旧 tag。所以**镜像必须包含完整的兼容矩阵**（下一节），而不是在启动时 `pip install`。

### 4. 兼容矩阵管理

一个训练环境至少有五个相互约束的版本：

- **NVIDIA 驱动**：≥ CUDA 运行时要求的最低版本；集群级，升级最慢
- **CUDA 运行时**：由 torch wheel 的 +cuXXX 决定（第六章 §2）
- **PyTorch**：小版本
- **C++ 扩展**：针对具体 torch × CUDA 编译（FlashAttention、自定义算子、Apex ...）
- **上层框架**：Lightning、DeepSpeed、Megatron、vLLM 等各自声明的 torch 版本范围

五者是一条单向的约束链：上游限定下游能取的值，而升级频率恰好反过来——越靠上游越慢：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：兼容矩阵的单向约束链：驱动 → CUDA → PyTorch → C++ 扩展 → 上层框架，越靠上游升级越慢
flowchart TB
    DRV["<b>NVIDIA 驱动</b><br/>• 集群级、随节点镜像走，升级最慢<br/>• 决定了 CUDA 版本的上限"]
    CUDA["<b>CUDA 运行时</b><br/>由 torch wheel 的 +cuXXX 与 nvidia-* PyPI 包决定"]
    PT["<b>PyTorch 小版本</b><br/>torch==2.x.y+cuXXX"]
    EXT["<b>C++ 扩展（ABI 绑定）</b><br/>• FlashAttention<br/>• Apex<br/>• 自定义算子 ..."]
    FW["<b>上层框架</b><br/>• Lightning<br/>• DeepSpeed<br/>• Megatron<br/>• vLLM"]
    NOTE["<b>三条规律</b><br/>• 约束方向：自上而下，上游限定下游<br/>• 升级频率：自上而下，从慢到快<br/>• 规划升级：从驱动开始倒推"]

    DRV -->|"驱动版本 ≥ 运行时要求的最低版本"| CUDA
    CUDA -->|"一个 wheel 只为一个 CUDA 版本编译"| PT
    PT -->|"针对具体 torch × CUDA 编译，C++ 无 BC"| EXT
    PT -->|"各自声明 torch 版本范围"| FW
    EXT -->|"框架依赖扩展的具体版本"| FW
    DRV ~~~ NOTE

    classDef slow fill:#e3f2fd,stroke:#1565c0;
    classDef mid fill:#e8f5e9,stroke:#2e7d32;
    classDef fast fill:#fff8e1,stroke:#f9a825;
    classDef note fill:#f4f4f4,stroke:#888;
    class DRV,CUDA slow;
    class PT,EXT mid;
    class FW fast;
    class NOTE note;
```

管理方式是把这个矩阵**写下来并版本化**：一个镜像对应一组确定的版本，镜像 tag 就是矩阵的名字。任何一项的升级都产生新的镜像 tag，并走 §3 的 playbook。驱动是最慢的一项，往往决定了 CUDA 版本的上限，从而决定了能用的 PyTorch 版本——规划升级时从它开始倒推。

### 5. 提前暴露问题：nightly 与 RC

第六章 §1 说 nightly 存在的理由之一是让用户提前暴露问题。反过来，使用者也应利用它：对依赖重的项目，在 RC 阶段用 RC 跑一遍自己的测试和一个短训练，发现问题在 release tracker issue 里报告——此时修复还能进正式版本；等正式发布后再发现，就要等补丁版本或自己 patch。这是使用者参与前六关的方式，成本很低，收益是升级日不再有惊喜。

## 九、实践终点：把《C++ 扩展与自定义算子》的 `myops` 走完这七关

[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)做出了 `myops::scale_shift`：Schema、CPU、CUDA、Autograd、Meta 都有，`opcheck` 和 `gradcheck` 通过。那是"一个算子能用"。这一章让它也走一遍前面七关，变成"一个能持续维护的工程"。给骨架和关键片段，重点是**为什么这样组织**。

### 1. 目录结构

- **myops/**
  - pyproject.toml / setup.py       第一关：cpp_extension.CUDAExtension；把构建时的 torch 版本写进包元数据
  - myops/
    - __init__.py                 import _C（触发 TORCH_LIBRARY）；注册 autograd / fake；运行时版本检查（[《C++ 扩展与自定义算子》「构建、ABI 与分发」一章的「运行时检查」](/extending-pytorch-cpp-extensions-and-custom-operators.html#4-运行时检查)）
    - _autograd.py                backward、setup_context、fake
    - ops.py                      面向用户的 Python 函数；弃用垫片放这里（第六关）
  - csrc/
    - scale_shift.cpp             TORCH_LIBRARY 定义 + CPU 实现
    - scale_shift_cuda.cu
  - test/                           第二关
    - test_ops.py                 设备泛化 × dtype 矩阵 × layout × 参考实现 × 错误输入
    - test_autograd.py            gradcheck / gradgradcheck / forward AD
    - test_compile.py             eager vs compile；Fake 与真实 shape 一致
    - test_distributed.py         DDP 下与单进程大 batch 一致
    - test_schema.py              Schema 快照，防止无意的契约变更（第六关）
  - benchmarks/                     第三关
    - bench_scale_shift.py        Compare 表 + JSON 输出
    - baseline.json               基线；CI 中比较
  - .github/workflows/ci.yml        第四、五关：lint → build → test → bench 的矩阵；tag 触发构建 wheel

三个分离：**实现（csrc/）、契约（Schema + Python 垫片）、验证（test/ + benchmarks/）**各自独立演进；测试按 oracle 分文件（第三章 §1 的五种 oracle 各有归属）；性能基线入库，让"变慢了"有可比对象。

### 2. 第二关：复用 PyTorch 的测试基础设施

`torch.testing._internal` 虽然名字带 internal，却是扩展项目最值得复用的部分——设备泛化、dtype 参数化、容差比较都不用自己写：

```python title="test/test_ops.py：复用 PyTorch 的测试基础设施"
# test/test_ops.py
import torch, myops
from torch.testing import assert_close, make_tensor
from torch.testing._internal.common_utils import TestCase, run_tests
from torch.testing._internal.common_device_type import instantiate_device_type_tests, dtypes

SHAPES = [(), (0,), (1,), (7,), (3, 5), (2, 3, 4, 5)]

def ref_scale_shift(x, alpha, beta):                              # oracle 1：参考实现，在 fp64 上算再 cast 回来
    return (x.double() * alpha + beta).to(x.dtype)

class TestScaleShift(TestCase):
    @dtypes(torch.float32, torch.float64, torch.float16, torch.bfloat16)
    def test_reference(self, device, dtype):
        for shape in SHAPES:
            for noncontig in (False, True):
                x = make_tensor(shape, device=device, dtype=dtype, noncontiguous=noncontig)
                assert_close(myops.scale_shift(x, 2.0, 1.0), ref_scale_shift(x, 2.0, 1.0))     # 默认按 dtype 容差

    @dtypes(torch.float32)
    def test_cpu_cuda_consistency(self, device, dtype):           # oracle 3：跨后端一致
        if device == "cpu": self.skipTest("需要 CUDA 对照")
        x = make_tensor((3, 5), device="cpu", dtype=dtype)
        assert_close(myops.scale_shift(x.to(device), 2.0, 1.0).cpu(), myops.scale_shift(x, 2.0, 1.0))

    @dtypes(torch.float32)
    def test_error_inputs(self, device, dtype):                   # 非法输入必须是清晰的错误，不是崩溃
        with self.assertRaisesRegex(RuntimeError, "floating point"):
            myops.scale_shift(torch.ones(3, device=device, dtype=torch.int32), 2.0, 1.0)

    @dtypes(torch.float32, torch.float64)
    def test_opcheck(self, device, dtype):                        # oracle 5：Schema / Fake / Autograd 注册一致
        for shape in SHAPES:
            x = make_tensor(shape, device=device, dtype=dtype, requires_grad=True)
            torch.library.opcheck(torch.ops.myops.scale_shift, (x, 2.0, 1.0))

instantiate_device_type_tests(TestScaleShift, globals())
if __name__ == "__main__":
    run_tests()
```

`SHAPES` 覆盖了标量、空 Tensor、一维、高维；`noncontiguous=True` 覆盖 layout；`@dtypes` 覆盖 dtype；`instantiate_device_type_tests` 覆盖设备。极端数值（inf / nan / 极大 alpha）加一个 `test_extremal` 用 `torch.tensor([float("inf"), float("nan"), 1e38])` 与参考实现比对（`equal_nan=True`）。

Autograd 测试独立一个文件，因为它的输入要求（fp64、`requires_grad`）不同：

```python title="test/test_autograd.py：gradcheck"
# test/test_autograd.py
from torch.autograd import gradcheck, gradgradcheck

class TestScaleShiftGrad(TestCase):
    @dtypes(torch.float64)
    def test_grad(self, device, dtype):
        x = make_tensor((3, 5), device=device, dtype=dtype, requires_grad=True)
        fn = lambda t: torch.ops.myops.scale_shift(t, 2.0, 1.0)
        self.assertTrue(gradcheck(fn, (x,), check_forward_ad=False, fast_mode=True))
        self.assertTrue(gradgradcheck(fn, (x,)))                  # 线性算子上平凡通过；换成非线性算子时它才是真正的守卫
```

编译器一致性（oracle 4）：

```python title="test/test_compile.py：编译与 eager 一致"
# test/test_compile.py
def test_compile_matches_eager(self, device, dtype):
    x = make_tensor((64, 128), device=device, dtype=dtype, requires_grad=True)
    fn = lambda t: torch.ops.myops.scale_shift(t, 2.0, 1.0).sin().sum()      # 让它处在一个会被融合的上下文里
    compiled = torch.compile(fn, fullgraph=True)                              # fullgraph：没有 Fake 实现会在这里直接失败
    assert_close(compiled(x), fn(x))
    (g_c,) = torch.autograd.grad(compiled(x), x); (g_e,) = torch.autograd.grad(fn(x), x)
    assert_close(g_c, g_e)
```

`fullgraph=True` 是关键：[《C++ 扩展与自定义算子》「阶段四：Autograd 与 Meta」一章](/extending-pytorch-cpp-extensions-and-custom-operators.html#八阶段四autograd-与-meta)注册的 Fake 实现如果缺失或 shape 推错，Dynamo 会 graph break 或报错，测试立刻失败，而不是静默退化成 eager。

分布式测试用第三章 §6 的 `MultiProcessTestCase`，oracle 是"DDP 两卡各 batch/2 的梯度 == 单进程整 batch 的梯度"（[《分布式 PyTorch（上）》第三章的「只分片数据」](/pytorch-distributed-ddp-and-fsdp2.html#1-只分片数据)里的数学等价）：

```python title="test/test_distributed.py：DDP 与单进程梯度等价"
# test/test_distributed.py
from torch.testing._internal.common_distributed import MultiProcessTestCase, skip_if_lt_x_gpu

class TestScaleShiftDDP(MultiProcessTestCase):
    @property
    def world_size(self): return 2
    def setUp(self): super().setUp(); self._spawn_processes()

    @skip_if_lt_x_gpu(2)
    def test_ddp_grad_matches_single(self):
        dist.init_process_group("nccl", rank=self.rank, world_size=self.world_size, init_method=f"file://{self.file_name}")
        torch.manual_seed(0); x = torch.randn(8, 16, device=f"cuda:{self.rank}")   # 所有 rank 同一份全量数据
        model = Model().cuda(self.rank)                                              # 内部调用 myops.scale_shift
        ddp = DDP(copy.deepcopy(model), device_ids=[self.rank])
        ddp(x.chunk(2)[self.rank]).sum().backward()                                 # 每个 rank 一半
        model(x).sum().backward()                                                   # 单进程全量
        for p_d, p_s in zip(ddp.parameters(), model.parameters()):
            assert_close(p_d.grad, p_s.grad / 2)                                    # DDP 求的是平均
        dist.destroy_process_group()
```

### 3. 第三关：Benchmark 与回归阈值

```python title="benchmarks/bench_scale_shift.py：记录回归阈值"
# benchmarks/bench_scale_shift.py
results, record = [], {}
for n in [1 << 10, 1 << 16, 1 << 22]:
    x = torch.randn(n, device="cuda")
    for label, stmt in [("native", "2.0 * x + 1.0"), ("fused", "myops.scale_shift(x, 2.0, 1.0)")]:
        m = Timer(stmt, globals={"x": x, "myops": myops}, label="scale_shift", sub_label=f"n={n}", description=label).blocked_autorange(min_run_time=1)
        results.append(m); record[f"{label}/n={n}"] = m.median
Compare(results).print()
json.dump({"torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "median_s": record}, open(sys.argv[1], "w"))
```

CI 中与 `baseline.json` 比较：同一 GPU 型号下任一项中位数慢 15% 以上则失败。15% 是给 GPU 噪声留的余量（第四章 §3）；基线随硬件与 PyTorch 版本入库，更新基线是一次显式的、需要审查的提交。报告按[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)的五个问题写：这个融合算子节省的是访存和一次 launch，不增加显存，不改变精度，对 shape 无依赖，无编译成本。

### 4. 第四、五关：CI 矩阵与发布

{% raw %}
```yaml title=".github/workflows/ci.yml 的结构示意"
# .github/workflows/ci.yml（结构示意：矩阵与阶段依赖是重点，步骤内容压成了一行伪码，
# 不是可直接运行的 workflow——真实文件里每个 step 是 uses:/run: 键值，镜像 tag 也不能带通配）
jobs:
  lint:  { runs-on: ubuntu-latest, steps: [ruff, clang-format --dry-run] }
  test:
    needs: lint
    strategy:
      matrix:
        torch: ["2.15.0", "2.16.0"]          # 支持窗口内的版本；与第六章 §3 的平台窗口对齐
        cuda:  ["13.2"]
        python: ["3.11", "3.13"]
    runs-on: [self-hosted, gpu]
    container: pytorch/pytorch:${{ matrix.torch }}-cuda${{ matrix.cuda }}-cudnn9-devel   # 镜像只决定 torch/CUDA
    steps:
      - uses: actions/setup-python@v5        # python 维度要显式选解释器，镜像不会替你换
        with: { python-version: ${{ matrix.python }} }
      - run: pip install -e . --no-build-isolation
      - run: python -W error::FutureWarning -m pytest test/ -x -q        # 第八章 §2：弃用警告即错误
      - run: python benchmarks/bench_scale_shift.py out.json && python benchmarks/compare.py baseline.json out.json --tol 0.15
  wheel:
    needs: test
    if: startsWith(github.ref, 'refs/tags/v')                              # 打 tag 才构建制品
    runs-on: [self-hosted, gpu]
    strategy: { matrix: { torch: ["2.15.0", "2.16.0"], python: ["3.11", "3.13"] } }
    steps: [build wheel, 上传到内部 index；文件名带 +torch2.16cu132 本地版本标识]
```
{% endraw %}

矩阵的每个格子对应第六章 §2 wheel 矩阵的一个格子——扩展与 PyTorch 的 ABI 绑定在这里变成了显式的构建配置。矩阵不能无限大：选支持窗口内的两个 PyTorch 版本、一个 CUDA、两个 Python，其余组合靠 ABI 规则推断。发布用 tag 触发，制品名里带上它针对的 torch 版本，这是第八章 §4 兼容矩阵的"可写下来"的前提。

### 5. 第六关：契约的守卫与一次向后兼容的演进

**Schema 快照**：

```python title="test/test_schema.py：Schema 快照"
# test/test_schema.py
EXPECTED = "myops::scale_shift(Tensor x, float alpha, float beta) -> Tensor"

def test_schema_unchanged():
    assert str(torch.ops.myops.scale_shift.default._schema) == EXPECTED
```

这是第七章 §3 那个 BC/FC 检查的最小版本。改 Schema 时这个测试必然失败，迫使作者更新 `EXPECTED`——在代码审查里，这一行 diff 就是"改了契约"的显式信号。

**一次演进**：需求是给 `scale_shift` 加一个可选的 `mask`。按第七章 §3 的表，**末尾新增带默认值的参数**是 BC 的：

```text title="BC 演进：末尾新增带默认值的 mask"
myops::scale_shift(Tensor x, float alpha, float beta, Tensor? mask=None) -> Tensor
```

旧调用 `scale_shift(x, 2.0, 1.0)` 不受影响；CPU、CUDA、Autograd（mask 不需要梯度，但反向要乘 mask）、Fake 四处实现同步更新；`test_schema.py` 的 `EXPECTED` 更新；测试加 `mask` 的样例（None、全 True、随机、广播形状）。FC 被破坏——用新版本导出的图在旧版本上加载会失败——如果有人依赖导出，就要在发布说明里写明。

如果需求是改语义（比如 `beta` 改成先加再乘），不能改原 Schema：新增 `scale_shift.v2` 或新算子，旧的在 `ops.py` 里加 `FutureWarning` 指向新的，两个版本后删除——第七章 §2 的流程原样照搬。

### 6. 第七关：作为使用者

`myops` 依赖 PyTorch，所以它也要走第八章：`setup.py` 里声明 `torch>=2.15,<2.17`，每个 PyTorch 小版本发布后把 CI 矩阵加一列、跑一遍、必要时重编译并发新 tag；`__init__.py` 里的运行时版本检查（[《C++ 扩展与自定义算子》「构建、ABI 与分发」一章的「运行时检查」](/extending-pytorch-cpp-extensions-and-custom-operators.html#4-运行时检查)）把 ABI 不匹配变成明确的 `ImportError`。

### 7. 检查清单

| 正确性覆盖 | 靠什么 | 工程质量 | 靠什么 |
|---|---|---|---|
| 多种 shape | `SHAPES × make_tensor` | 单元测试 | `test/` 四个文件，设备泛化 |
| 多种 dtype | `@dtypes` | gradcheck | `test_autograd.py`，fp64，含 gradgradcheck |
| CPU / CUDA | `instantiate_device_type` | Benchmark | `Compare` + `baseline.json` |
| contiguous / non-contiguous | `noncontiguous=True` | 文档 | Schema 即文档；`ops.py` 的 docstring |
| 空 Tensor / 标量 | `SHAPES` 里的 `(0,)` 和 `()` | CI | 矩阵 × lint → build → test → bench → wheel |
| 广播 | mask 的广播样例 | 性能回归 | 15% 阈值，基线入库 |
| requires_grad | opcheck + gradcheck | | |
| 极端数值 / NaN | `test_extremal` | | |
| 非法输入 | `test_error_inputs` | | |

Table: 自定义算子项目的正确性覆盖与工程质量两张清单

"支持 CPU、CUDA、Autograd、Meta，并具有完整测试和 Benchmark 的自定义算子"到这里在**结构上**完成——本章给的是骨架与关键片段（`test_autograd.py`、`test_compile.py` 只有节选，没有完整 `__main__` 与注册），CI 文件是结构示意；这些片段没有编译运行过，使用前要补齐文件，并在有 CUDA 的机器上跑通。它把前十篇串成了一条线：Schema（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)）→ stride 与 dtype 处理（[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)、[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)）→ 反向（[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)）→ Fake 与 compile（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）→ Benchmark（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)）→ DDP 一致性（[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)）→ 七个关卡（本篇）。

## 十、本文小结

一次改动从提交到被用户安全地用上，要过七个关卡；本文按关卡的顺序把 PyTorch 的工程体系走了一遍：

- **本地构建能跑**：仓库按 `torch/` → `torch/csrc/` → `aten/` → `c10/` 分层，Codegen 是构建的一步，改 Schema 比改实现代价高得多；
- **结果正确**：五种 oracle 定义“对”，OpInfo 用“一处声明、万处生成”化解设备 × dtype × 布局的组合爆炸，gradcheck 守住反向；
- **没有变慢**：微基准与指令数守 CPU 侧开销，TorchBench 与编译器看板守端到端性能，噪声、阈值与归因是三个难题；
- **审查、CI 与合入**：CI 分层与目标确定让几十万测试在有限时间内跑完，flaky 靠流程而不是靠人，审批规则与回滚机器可执行；
- **发布**：固定节奏与 release 分支，wheel 矩阵的每个维度都是 ABI 的一部分，平台支持是滑动窗口；
- **用户升级不坏**：接口面按稳定程度分级——Python API 有弃用周期，算子 Schema 有自动化 BC/FC 检查，C++ API 无保证但有稳定子集与 PrivateUse1，序列化有版本机制；
- **使用者跟随演进**：pin 什么、跟多紧，把弃用警告变成 CI 错误，升级 playbook 与版本化的兼容矩阵，用 nightly / RC 提前暴露问题。

[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)的 `myops` 走完这七关的实践表明：一个树外扩展只要复用 PyTorch 的测试基础设施、把契约与实现分离、把性能基线入库，就能以很低的成本获得同样的保障。

## 十一、自测

1. 改一个算子的 Schema（比如给 `add` 加一个参数）比改它的 CPU 实现多经过哪些环节？

   <details markdown="1"><summary>答案</summary>

   Codegen 重跑（C++ 入口、Python 绑定、注册代码全部重新生成，几乎整个 `aten` 重编）；BC / FC 检查（按旧 Schema 保存的模型文件还能不能加载）；`derivatives.yaml` 与 OpInfo 的同步更新；文档。改实现只重编一个 `.cpp` 并跑相关测试。

   </details>

2. OpInfo 解决的是什么组合爆炸？一个算子加进 OpInfo 后自动获得哪些测试？

   <details markdown="1"><summary>答案</summary>

   算子 × 设备（CPU / CUDA）× dtype（十几种）× 布局 × 前向 / 反向 × compile —— 手写不可能；一处声明采样输入与支持的 dtype，自动获得数值对照参考实现、`gradcheck`、别名与 out 变体一致性、FakeTensor、`torch.compile` 等几十组测试。

   </details>

3. 一个测试在 CI 上 5% 概率失败，正确的处理流程是什么？为什么不是“让作者重跑到过”？

   <details markdown="1"><summary>答案</summary>

   自动检测 flaky 后标记并隔离（disable issue），不阻塞他人合入，同时开单让 owner 修；重跑到过让噩梦扩散——几十万测试里 5% 的 flaky 会让每个 PR 都红，且掩盖真回归。

   </details>

4. PyTorch 的 wheel 矩阵有哪几个维度？为什么每个维度都是 ABI 的一部分？

   <details markdown="1"><summary>答案</summary>

   Python 版本、CUDA 版本（含 ROCm / CPU）、操作系统 / 架构、libstdc++ ABI 标签；任一维度不同，`.so` 的符号或对象布局就不同，加载或调用会崩——所以扩展必须与对应的 wheel 一致编译。

   </details>

5. 作为 PyTorch 的使用者（比如推理引擎），版本该 pin 到什么粒度？弃用警告该怎么处理？

   <details markdown="1"><summary>答案</summary>

   生产环境 pin 到具体版本（如 `torch==2.16.0+cu132`），连同 CUDA、驱动、扩展一起写进一张版本化的兼容矩阵；把 `FutureWarning` 和 `DeprecationWarning` 在 CI 里变成错误（`-W error::FutureWarning -W error::DeprecationWarning`）以便在弃用周期内修，而不是在删除时崩；用 nightly / RC 跑一组冒烟测试提前发现破坏。

   </details>

[^q0]: 一次改动要过七道关，每道关守住一类事故。**本地构建能跑**：仓库分层与 Codegen 是构建的一步，改 Schema 比改实现代价高得多（[第二章](#二第一关本地构建能跑)）。**结果正确**：五种 oracle 定义「对」（参考实现、数学恒等式、跨后端一致、跨模式一致、元数据一致），OpInfo 用「一处声明、万处生成」化解设备 × dtype × 布局的组合爆炸（[第三章](#三第二关结果正确)）。**没有变慢**：微基准与指令数守 CPU 侧开销，TorchBench 守端到端（[第四章](#四第三关没有变慢)）。**审查、CI 与合入**：CI 分层（合入前过 pull 和 trunk，合入后再跑 periodic 等，另有 inductor 专项）与目标确定让几十万测试在有限时间内跑完，flaky 靠自动禁用与定期重跑的流程，回滚由机器执行（[第五章](#五第四关审查ci-与合入)）。**发布**：固定节奏与 release 分支，wheel 矩阵的每个维度（Python、CUDA、平台、ABI）都是 ABI 的一部分（[第六章](#六第五关发布)）。**用户升级不坏**：接口面按稳定程度分级——Python API 有弃用周期，算子 Schema 有自动化 BC / FC 检查，C++ API 无保证但有稳定子集（[第七章](#七第六关用户升级不坏)）。**使用者跟随演进**：pin 什么、跟多紧，把弃用警告变成 CI 错误，用 nightly / RC 提前暴露问题（[第八章](#八第七关使用者如何跟随演进)）。
