---
layout: post
series: contributing-to-ai-infra-open-source
title: "AI-Infra 开源贡献指南（01）：读懂一个百万行的代码库"
subtitle: "Reading a Million-Line Codebase: Maps, Entry Points, Symbols, Tests and History"
tags: [Open Source, PyTorch, vLLM, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-10-14
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.16.0 发布于本文日期之后。

一位工程师在 GitHub 上看到 PyTorch 的一个 issue：`torch.logaddexp` 遇到 complex128，CPU 正常返回结果，CUDA 却抛异常。他会写 CUDA，觉得这是个好的第一个 PR。克隆仓库，`rg logaddexp` 一下，两百多个匹配；打开 `torch/__init__.py` 想找 `def logaddexp`，没有；点 IDE 的"跳转到定义"，跳到一个 `.pyi` 文件里的类型签名就断了；再往下找 C++ 实现，发现 `aten/src/ATen/native/BinaryOps.cpp` 里只有一行宏 `CREATE_BINARY_TORCH_IMPL_FUNC(logaddexp_out, logaddexp_stub)`，而 clangd 对整个 `aten/` 目录报"找不到头文件 `ATen/ops/logaddexp_native.h`"——这个文件在仓库里确实不存在。两个小时过去，他还没有找到那个要改的 kernel 在哪个文件。

他读得懂 CUDA kernel，也会给 kernel 补一个 dtype，缺的是两样东西：

- **读法**：百万行的仓库不能通读，只能带着一个目标去检索。从头按目录读、随便点开一个文件往下追、被生成代码卡住、只读代码不看测试和历史，都会走进死路。
- **对项目的了解**：每个大项目都给读代码的人留了辅助。PyTorch 有一份写明目录职责的文档，有一张登记了所有算子的表；找不到的那个头文件，是构建时才生成的。

vLLM 也一样。`vllm serve` 从哪里开始执行？`torch.ops._C.rms_norm` 的定义在哪？只搜 Python 代码，会停在一行包装函数上，真正的 kernel 在 `csrc/` 下的一个 `.cu` 文件里。

本文讲这套读法，每一步都给出 PyTorch 和 vLLM 的真实路径。源码以 **PyTorch v2.16.0** 和 **vLLM v0.35.0** 为准；讲历史上的报错时，会写明它出自哪个旧版本。

本篇的核心问题：

> **给你一个从未见过的百万行仓库和一个报错信息，两小时之内你能把它定位到一个文件的一个函数吗？[^q0] 靠什么？[^q1]**

## 一、总览

全文跟着引言里的那个报错走。先定位：从报错走到一个函数。再确认：这个函数该有什么行为，为什么写成现在这样。最后把每一步排进两个小时，并记进一张自己的项目地图。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一个报错走到一个函数，再确认该不该改
flowchart TB
I0["<b>一个 issue：torch.logaddexp 遇到 complex128，CPU 正常、CUDA 抛异常</b><br/>• 先看 issue 状态、有没有人已经修了<br/>• 再在最新版上复现，拿到完整报错"]
subgraph S1["定位：从报错走到一个函数（第二到四章）"]
direction TB
A["<b>先画地图（第二章）</b><br/>• 目录分层：c10 → aten → torch/csrc → torch<br/>• 项目自带的地图：CONTRIBUTING.md、AGENTS.md"]
B["<b>找到入口点（第三章）</b><br/>• 两条路：报错里的字符串直接搜，或从 API 名沿登记表追<br/>• PyTorch：yaml → 分发表 → logaddexp_kernel_cuda<br/>• vLLM：vllm serve → API server → ZMQ → EngineCore"]
G["<b>生成代码与「找不到定义」（第四章）</b><br/>• 哪些文件构建时才有，由谁生成<br/>• 不用先构建：回到登记表就能继续追"]
A -->|"知道该在哪一层搜"| B
B -->|"追到一半，定义不在仓库里"| G
end
subgraph S2["确认：它该有什么行为，为什么写成这样（第五到七章）"]
direction TB
D["<b>构建一次（第五章）</b><br/>• 只改 Python 和要改 C++ 是两条路<br/>• 得到 compile_commands.json，跳转才能用"]
T["<b>用测试当文档（第六章）</b><br/>• CPU 和 CUDA 跑同一个测试，差别一眼可见<br/>• 从 CI 里的测试名找回源码"]
H["<b>读历史（第七章）</b><br/>• blame / log -S 找到引入这一行的 PR<br/>• 修复进了哪个版本"]
D -->|"能编、能跳转了，看它该有什么行为"| T
T -->|"行为清楚了，看为什么这样写"| H
end
R["<b>两小时定位流程（第八章）</b><br/>• 六步排成一张时间表，构建可选<br/>• 用 logaddexp 和一个 vLLM 真实报错各走一遍"]
L["<b>贡献日志：项目地图（第九章）</b><br/>• 目录职责、常用搜索、追过的路径<br/>• 每一项都记命令，不记当时的输出"]
I0 --> A
G -->|"找到函数了，动手前先确认"| D
H -->|"六步排进两个小时"| R
R -->|"记下来，下次从这里开始"| L

classDef a fill:#f5f5f5,stroke:#616161;
classDef b fill:#e3f2fd,stroke:#1565c0;
classDef c fill:#fff3e0,stroke:#b45309;
classDef d fill:#f3e5f5,stroke:#7b1fa2;
classDef e fill:#e8f5e9,stroke:#2e7d32;
classDef r fill:#fdecea,stroke:#c62828;
class I0 r;
class A,B,G b;
class D,T,H c;
class R d;
class L e;
```

**说明**：

- **先画地图**：知道每个顶层目录管什么，才知道该在哪一层搜（[第二章](#二先画地图)）。
- **找到入口点**：报错里往往有一段字符串能直接搜到函数；没有的话，从 API 名出发，沿登记表往下追（[第三章](#三找到入口点)）。
- **生成代码**：追到一半发现定义不在仓库里，回到登记表继续（[第四章](#四生成代码与找不到定义)）。
- **构建一次**：动手改之前需要，定位时不需要（[第五章](#五构建一次)）。
- **用测试当文档**：测试写明了这个函数该有什么行为，也是改完要跑的东西（[第六章](#六用测试当文档)）。
- **读历史**：找到引入这一行的 PR，看当时为什么这样写，问题是不是已经修好（[第七章](#七读历史)）。
- **两小时定位流程**：把前面几步排成时间表，再用两个真实报错各走一遍（[第八章](#八两小时定位流程)）。
- **项目地图**：把查到的东西记进贡献日志，下次从这里开始（[第九章](#九贡献日志项目地图)）。

## 二、先画地图

### 1. PyTorch 的目录

在 v2.16.0 上统计：`git ls-files` 列出约 2.2 万个文件、560 万行，不含 `third_party/` 子模块。行数包括数据文件，只用来看量级。与贡献者直接相关的有八个目录：

| 目录 | 文件数 | 行数（约） | 职责 |
|---|---:|---:|---|
| `c10/` | 447 | 9.3 万 | 最底层的核心库：`Device`、`ScalarType`、`TensorImpl`、`DispatchKey`、分配器；server 与 mobile 都用 |
| `aten/` | 2841 | 84.7 万 | C++ 张量库，不含 autograd<br/>`aten/src/ATen/native/` 是算子实现<br/>其中的 `native_functions.yaml` 是算子登记表<br/>`cpu/`、`cuda/`、`mps/` 等子目录是各后端 kernel |
| `torch/csrc/` | 2143 | 54.6 万 | PyTorch 库的 C++ 部分：Python 绑定（文件名通常以 `python_` 开头）、`autograd/`、`jit/`、`distributed/`、`inductor/` |
| `torch/` | 5017 | 203.2 万 | Python 包本体，文件数和行数含上一行的 `csrc/`：`nn/`、`optim/`、`distributed/`、`_dynamo/`、`_inductor/`、`testing/` 等 |
| `torchgen/` | 89 | 2.7 万 | 代码生成器：读 `native_functions.yaml`，生成 C++ 与 Python 绑定。`gen.py` 是入口，`model.py` 的 `NativeFunction` 对应 yaml 里的一条记录 |
| `test/` | 11455 | 167.5 万 | 测试：159 个 `test_*.py` 加 49 个子目录 |
| `tools/` | 436 | 9.4 万 | 构建与开发脚本：`nightly.py`、`autograd/`（Python 绑定的模板与生成器）、`pyi/gen_pyi.py`、`testing/` |
| `benchmarks/` | 545 | 10.3 万 | 按子系统组织的 benchmark：`operator_benchmark/`、`dynamo/`、`inductor_backends/`、`distributed/`、`transformer/` 等 |

Table: PyTorch v2.16.0 的目录地图

分层关系是 **`c10/` → `aten/` → `torch/csrc/` → `torch/`**，从底到顶，下层不依赖上层。判断一个符号该在哪一层找：

- Tensor 的基本属性（dtype、device、stride）：`c10/`。
- 算子：`aten/`。
- Python 能看到的东西的 C++ 那一半：`torch/csrc/`。
- 纯 Python 的模块：`torch/` 的其他目录。

### 2. vLLM 的目录

在 v0.35.0 上统计：约 1 万个文件、350 万行。

| 目录 | 文件数 | 行数（约） | 职责 |
|---|---:|---:|---|
| `vllm/` | 4448 | 163.8 万 | Python 包本体：`config/`、`engine/`、`v1/`、`model_executor/`、`entrypoints/`、`distributed/`、`compilation/`、`lora/`、`multimodal/`、`platforms/`、`_custom_ops.py` 等 |
| `vllm/v1/` | 500 | 20.9 万 | 引擎核心：`engine/`（`AsyncLLM`、`EngineCore`、`EngineCoreClient`）、`core/`（KV cache 管理与 `sched/` 调度器）、`worker/`、`executor/`、`attention/`、`sample/`、`spec_decode/`、`metrics/` |
| `vllm/model_executor/` | 1544 | 50.4 万 | 模型与层：`models/`（292 个条目）、`layers/`、`model_loader/`<br/>其中 647 个 `.json` 是 fused <span class="inline-tip" data-tip="mixture of experts，每个 token 只走部分专家网络">MoE</span> 的 kernel 调优配置 |
| `vllm/entrypoints/` | 251 | 5.1 万 | 用户入口：`cli/`（`vllm` 命令的子命令）、`launchers/`（启动服务）、`openai/`（OpenAI 兼容接口）、`llm.py`（离线 `LLM` 类）、`anthropic/` 等 |
| `csrc/` | 410 | 17.7 万 | CUDA/C++ kernel：`attention/`、`moe/`、`quantization/`、`cpu/`、`rocm/`、`cutlass_extensions/`；`torch_bindings.cpp` 是登记表 |
| `tests/` | 3010 | 104.6 万 | pytest 测试，41 个子目录按子系统组织 |
| `benchmarks/` | 152 | 4.5 万 | `benchmark_serving.py` 等端到端脚本；`kernels/`、`fused_kernels/`、`attention_benchmarks/` 是 kernel 级 |
| `docs/contributing/` | 21 | 0.4 万 | 贡献文档：`README.md`、`agent-workflow.md`、`incremental_build.md`、`labels.md`、`release_process.md`、`deprecation_policy.md`、`profiling.md`、`jit_kernel_warmup.md`；子目录 `ci/`、`model/`、`dockerfile/` |

Table: vLLM v0.35.0 的目录地图

vLLM 的分层比 PyTorch 简单：**`csrc/`（kernel）→ `vllm/`（其他一切）**，Python 占多数。难点在 `vllm/` 内部的分工：请求从 `entrypoints/` 进来，到 `v1/engine/`，由 `v1/core/sched/` 调度，`v1/worker/` 执行，最后在 `model_executor/` 里算出来。第三章会走一遍这条链。

### 3. 两个项目自带的地图

画地图之前，先找项目自己写好的。

**1、PyTorch：有一份目录职责说明。**

- `CONTRIBUTING.md` 的 "Codebase structure" 一节是一棵带链接的目录树，逐条解释 `c10`、`aten`、`torch`、`tools`、`torchgen`、`test`，细到 `native/` 下 `cpu/`、`cuda/`、`mps/`、`sparse/`、`quantized/` 各放什么。它对 `aten/src/ATen/native/` 的注释是："If you want to write a new operator, here is where it should go"。
- 各子目录有自己的 README。追算子最有用的是 `aten/src/ATen/native/README.md`，它解释 `native_functions.yaml` 每个字段的含义。`torch/csrc/`、`torch/csrc/autograd/`、`torch/csrc/jit/`、`tools/` 也各有一份。
- `docs/source/community/persons_of_interest.md` 列出每个模块的维护者，找 reviewer 时用得上。同目录的 `contribution_guide.md` 开头已标注 "This page has been deprecated"，指向 GitHub wiki 上的 "The Ultimate Guide to PyTorch Contributions"。

**2、vLLM：没有目录职责表，但有一份核心文件清单。**

- 根目录的 `AGENTS.md` 写给 AI 编程助手，人读也有用。它的 "Core Files" 一节列出最关键的文件：`v1/engine/core.py`、`v1/core/sched/scheduler.py`、`v1/worker/gpu/model_runner.py` 等。改这些文件会受到更严格的 review，读引擎也应该从它们开始。
- 同一份文件的 "Domain-Specific Guides" 一节，给出各目录自己的指南：`tests/AGENTS.md`、`csrc/AGENTS.md`、`rust/AGENTS.md`、`vllm/parser/AGENTS.md` 等。
- `docs/design/` 讲设计，先读 `arch_overview.md`；`docs/contributing/model/` 讲加一个模型要改哪些文件；`docs/contributing/README.md` 讲流程，不讲目录。

所以读 vLLM 的第一步，是自己补一张目录表，也就是上一节那张。

## 三、找到入口点

一个报错摆在面前，有两条路能走到函数：

- **搜字符串**：报错文字里，往往有一段写在函数自己的文件里。搜到它就到了，通常一条命令。
- **沿登记表追**：没有报错，只知道 API 名或命令名时，从名字出发，找项目里把名字映射到实现的那张表。

先试第一条，不行再走第二条。

### 1. 搜报错里的字符串

引言那个 issue 是 [#158429](https://github.com/pytorch/pytorch/issues/158429)。复现代码对两个全零的 3×3 complex128 矩阵调用 `torch.logaddexp`：CPU 返回结果，CUDA 抛异常。issue 里没有贴报错原文，但可以按当时的源码（v2.9.0）推出来：

```text title="按 v2.9.0 源码推出的报错"
"logaddexp_cuda" not implemented for 'ComplexDouble'
```

这句话在源码里搜不到，因为它是运行时拼出来的。拆开看，三段文字来自两个地方：

![一句报错的三段文字各来自哪个源文件](/img/in-post/reading-a-million-line-codebase-error-to-source.svg)

**说明**：

- **最具体的一段最有用**。`not implemented for` 写在公共的宏里，几百个 kernel 都用它；`logaddexp_cuda` 只写在这一个 kernel 里。
- **带变量的部分搜不到**。`ComplexDouble` 是传进来的 dtype。遇到数字、形状、类型名、文件路径，都先去掉。

所以搜最具体的那一段：

```bash title="搜报错里最具体的一段"
# 在 pytorch/ 根目录执行
rg -n 'logaddexp_cuda' aten/src
```

```text title="搜索结果（v2.16.0）"
aten/src/ATen/native/cuda/LogAddExpKernel.cu:245:    AT_DISPATCH_COMPLEX_TYPES_AND(at::ScalarType::ComplexHalf, iter.dtype(), "logaddexp_cuda", [&]() {
aten/src/ATen/native/cuda/LogAddExpKernel.cu:253:    AT_DISPATCH_COMPLEX_TYPES_AND(at::ScalarType::ComplexHalf, iter.dtype(), "logaddexp_cuda", [&]() {
aten/src/ATen/native/cuda/LogAddExpKernel.cu:265:      iter.dtype(), "logaddexp_cuda",
```

三处都在同一个文件、同一个函数里：**`aten/src/ATen/native/cuda/LogAddExpKernel.cu` 的 `logaddexp_kernel_cuda()`**。一条命令，从报错到了函数。

再看为什么会抛异常。v2.9.0 里这个函数开头是这样的：

```cpp title="logaddexp_kernel_cuda 的开头（v2.9.0，CUDA 抛异常）"
void logaddexp_kernel_cuda(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      ScalarType::BFloat16, ScalarType::Half,
      iter.dtype(), "logaddexp_cuda",
      [&]() { /* 实数的计算 */ });
}
```

`AT_DISPATCH_FLOATING_TYPES_AND2` 展开后是一个按 dtype 分支的 `switch`，只有 Double、Float、BFloat16、Half 四个 case。complex128 对不上任何一个，走到 `default`，就抛出上面那句话。v2.16.0 的同一个函数多了一层判断：

```cpp title="logaddexp_kernel_cuda 的结构（v2.16.0，省略函数体）"
void logaddexp_kernel_cuda(TensorIteratorBase& iter) {
  if (at::isComplexType(iter.dtype())) {
    AT_DISPATCH_COMPLEX_TYPES_AND(at::ScalarType::ComplexHalf, iter.dtype(), "logaddexp_cuda", [&]() { /* 复数的计算 */ });
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(ScalarType::BFloat16, ScalarType::Half, iter.dtype(), "logaddexp_cuda", [&]() { /* 实数的计算 */ });
  }
}
```

原因就清楚了：旧版本缺复数分支。它在 v2.16.0 里已经补上，也就是说这个 issue 早就修好了。怎样在动手之前就知道这一点，见[第八章](#八两小时定位流程)。

### 2. PyTorch：从 `torch.logaddexp` 沿登记表追

很多时候手里没有报错，例如结果算错了，或者想给算子加一个 dtype。这时从 API 名出发，同样能走到 `logaddexp_kernel_cuda()`。

#### 2.1 四步追到 kernel

**第一步：确认它是一个 ATen 算子。** `torch/__init__.py` 里没有 `def logaddexp`，因为它不是 Python 定义的。文件里有一句 `from torch._C._VariableFunctions import *`，后面跟着一个循环 `for __name in dir(_C._VariableFunctions)`，把 C++ 模块 `torch._C._VariableFunctions` 上的函数都挂到 `torch` 下。所以 `torch.logaddexp` 是一个 C++ 绑定。

**第二步：查登记表。** ATen 算子都登记在 `native_functions.yaml`：

```bash title="第二步：查 native_functions.yaml"
rg -n -A5 '^- func: logaddexp[.(]' aten/src/ATen/native/native_functions.yaml
```

```yaml title="native_functions.yaml 里的 logaddexp 条目（v2.16.0）"
- func: logaddexp.out(Tensor self, Tensor other, *, Tensor(a!) out) -> Tensor(a!)
  structured: True
  structured_inherits: TensorIteratorBase
  dispatch:
    CPU, CUDA, MPS, XPU: logaddexp_out
  tags: pointwise

- func: logaddexp(Tensor self, Tensor other) -> Tensor
  variants: method, function
  structured_delegate: logaddexp.out
  tags: pointwise
```

命令里的 `[.(]` 用来排除 `logaddexp2` 自己的匹配（末尾还会带出下一条记录的第一行，这里省去）。这两条记录说明：

1. `variants: method, function`：`x.logaddexp(y)` 和 `torch.logaddexp(x, y)` 都存在。
2. `structured_delegate: logaddexp.out`：它自己没有实现，交给 `logaddexp.out`。
3. `dispatch:`：CPU、CUDA、MPS、XPU 都用同一个 C++ 函数名 `logaddexp_out`。

**第三步：找 `dispatch:` 指向的 C++ 函数。**

```bash title="第三步：找 logaddexp_out"
rg -n 'logaddexp[^2]' aten/src/ATen/native/BinaryOps.cpp aten/src/ATen/native/BinaryOps.h
```

```text title="搜索结果（v2.16.0）"
aten/src/ATen/native/BinaryOps.cpp:77:#include <ATen/ops/logaddexp_native.h>
aten/src/ATen/native/BinaryOps.cpp:325:CREATE_BINARY_META_FUNC(logaddexp)
aten/src/ATen/native/BinaryOps.cpp:408:DEFINE_DISPATCH(logaddexp_stub);
aten/src/ATen/native/BinaryOps.cpp:549:CREATE_BINARY_TORCH_IMPL_FUNC(logaddexp_out, logaddexp_stub)
aten/src/ATen/native/BinaryOps.h:95:DECLARE_DISPATCH(structured_binary_fn, logaddexp_stub)
```

"跳转到定义"会在这里失效，原因有两个：

- 第 77 行的头文件不在仓库里，由 `torchgen` 在构建时生成，见[第四章](#四生成代码与找不到定义)。
- 第 549 行是一个宏，展开后的函数体只有一句：`logaddexp_stub(device_type(), *this)`。真正的计算不在这里。

**第四步：找谁注册了 `logaddexp_stub`。** stub 是 PyTorch 按设备分发的一张小表：每个后端把自己的 kernel 指针填进对应的格子，调用时按 `device_type()` 取出来执行。

![logaddexp_stub 按设备存放的 kernel 指针](/img/in-post/reading-a-million-line-codebase-dispatch-stub.svg)

填表的动作叫注册，所以搜注册语句：

```bash title="第四步：找谁注册了 logaddexp_stub"
rg -n 'DISPATCH\(logaddexp_stub, ' aten/src/ATen/native
```

```text title="搜索结果（v2.16.0）"
aten/src/ATen/native/cpu/BinaryOpsKernel.cpp:1518:ALSO_REGISTER_AVX512_DISPATCH(logaddexp_stub, &logaddexp_kernel)
aten/src/ATen/native/cuda/LogAddExpKernel.cu:302:REGISTER_DISPATCH(logaddexp_stub, &logaddexp_kernel_cuda)
aten/src/ATen/native/mps/operations/BinaryKernel.mm:362:REGISTER_DISPATCH(logaddexp_stub, &logaddexp_mps_kernel);
```

CUDA 那一行指向 `logaddexp_kernel_cuda`，和搜报错字符串得到的是同一个函数。全程不需要构建，也不需要 IDE。

#### 2.2 换一个算子，链条可能不一样

`logaddexp` 是最完整的一种。v2.16.0 的 yaml 里有 2597 条记录，其中 1672 条写了 `dispatch:`，其余的要按别的线索找。`torch.xxx` 也不一定登记在 yaml 里：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：torch.xxx 的实现去哪里找
flowchart TB
    A["torch.xxx"] --> Q1{"torch/functional.py 里<br/>有 def xxx 吗？"}
    Q1 -->|"有"| PY["<b>Python 函数</b><br/>• einsum、stft、norm<br/>• 读它的函数体，看里面又调用了谁"]
    Q1 -->|"没有"| Q2{"yaml 里 - func: xxx<br/>写了什么？"}
    Q2 -->|"structured_delegate:"| D1["<b>委托给另一条记录</b><br/>• 例：logaddexp 交给 logaddexp.out<br/>• 到那一条里再看一遍"]
    Q2 -->|"dispatch:"| D2["<b>写明了函数名</b><br/>• 在 aten/src/ATen/native/ 里搜这个名字<br/>• 函数体里是 xxx_stub 的，再搜谁注册了它"]
    Q2 -->|"ufunc_inner_loop:"| D3["<b>只写了标量公式</b><br/>• 例：add 在 native/ufunc/add.h<br/>• 循环由 torchgen 生成"]
    Q2 -->|"都没有"| D4["<b>由其他算子组合而成</b><br/>• 归入 CompositeImplicitAutograd<br/>• 在 native/ 里搜同名的 C++ 函数"]
    D1 --> Q2
```

yaml 与 Python 之间还有一层：`torch._C._VariableFunctions` 的 C++ 实现也是生成的。

- `tools/autograd/templates/python_torch_functions.cpp` 是模板。
- `tools/autograd/gen_python_functions.py` 按 yaml 给每个算子生成一个 `THPVariable_<op>` 函数，分成三个文件（`num_shards=3`）输出到 `torch/csrc/autograd/generated/`。
- `torch/csrc/autograd/python_torch_functions_manual.cpp` 的 `gatherTorchFunctions()` 把三份收集起来，`initTorchFunctions()` 注册成模块。

### 3. vLLM：从 `vllm serve` 追到调度器

vLLM 的入口是一条命令。目标：执行 `vllm serve <model>` 之后，请求由哪个类处理，调度器在哪里。

#### 3.1 从命令到引擎对象

**第一步：命令从哪里进来。** 登记表在 `pyproject.toml`：

```bash title="第一步：查 pyproject.toml 的入口"
# 在 vllm/ 根目录执行
rg -n -A1 'project.scripts' pyproject.toml
```

```toml title="[project.scripts] 里的 vllm 入口"
[project.scripts]
vllm = "vllm.entrypoints.cli.main:main"
```

**第二步：分到哪个子命令。** `vllm/entrypoints/cli/` 目录就是子命令清单，`main.py` 的 `CMD_MODULES` 把它们注册进来：

```text title="vllm/entrypoints/cli/（v0.35.0）"
vllm/entrypoints/cli/
├── main.py              # main()：注册子命令、解析参数、分发
├── serve.py             # vllm serve
├── openai.py            # vllm chat / vllm complete
├── benchmark/           # vllm bench ...
├── run_batch.py         # vllm run-batch
├── collect_env.py       # vllm collect-env
├── download_kernels.py  # vllm download-kernels
├── launch.py
├── preload.py
├── snapshot.py
└── types.py             # CLISubcommand 基类
```

**第三步：`serve` 走哪条分支。** `serve.py` 的 `ServeSubcommand.cmd()` 按参数分成五条路：

| 条件 | 调用 |
|---|---|
| `--grpc` | `launchers/grpc_server.py` 的 `serve_grpc()` |
| `--data-parallel-multi-port-external-lb` | `run_dp_supervisor()` |
| `--headless`，这台机器不起 API server | `run_headless()` |
| `--api-server-count` 大于 1，或启用 Rust 前端 | `run_multi_api_server()` |
| 其余情况，也就是最常见的单进程 API server | `run_server()` |

Table: vllm serve 的五条分支（v0.35.0）

**第四步：服务与引擎对象在哪里创建。** `run_server()` 在 `vllm/entrypoints/launchers/api_server/entry.py`：`run_server()` → `run_server_worker()` → `build_async_engine_client()` → `build_async_engine_client_from_engine_args()`，最后这个函数里有一句 `AsyncLLM.from_vllm_config(...)`。

同一条路上的另外两处：

- HTTP 路由按接口拆开，例如 `vllm/entrypoints/openai/chat_completion/api_router.py`，处理请求的类在同目录的 `serving.py`。
- `init_app_state()` 在 `launchers/api_server/app_state.py`。

网上的很多教程会让你去看 `vllm/entrypoints/openai/api_server.py`。它在 v0.35.0 里只剩转发和一条弃用警告，写明 v0.37.0 删除。

#### 3.2 从 API server 到引擎进程，中间隔着 ZMQ

到 `AsyncLLM` 为止，用搜索加"跳转到定义"就能走完。再往下会断：`AsyncLLM.__init__()` 调用 `EngineCoreClient.make_async_mp_client()` 得到一个客户端，而真正的引擎在另一个进程里。两边用 <span class="inline-tip" data-tip="一个消息队列库，这里用它在进程之间传请求和结果">ZMQ</span> 传消息，没有哪一行代码直接调用对方。

![一条请求在 vLLM 两个进程之间的路径](/img/in-post/reading-a-million-line-codebase-vllm-processes.svg)

断开的地方有两处，各有一个接上的办法：

**1、引擎进程从哪里启动？搜 `Process(`。** 顺着客户端往下是 `AsyncMPClient`，它的父类 `MPClient` 调用 `launch_core_engines()`，后者创建子进程：

```python title="vllm/v1/engine/utils.py：引擎进程的起点（节选）"
context.Process(
    target=EngineCoreProc.run_engine_core,
    name=f"EngineCore_DP{global_index}" if is_dp else "EngineCore",
    ...
)
```

`target=` 就是另一个进程的入口函数：`vllm/v1/engine/core.py` 的 `EngineCoreProc.run_engine_core()`。

**2、一条消息由谁处理？搜消息类型。** 客户端发出的是 `EngineCoreRequestType.ADD`，在引擎侧搜这个名字：

```bash title="搜消息类型，接上断开的调用链"
rg -n 'EngineCoreRequestType.ADD' vllm/v1/engine/core.py vllm/v1/engine/core_client.py
```

接上之后：`process_input_sockets()` 在单独的线程里收消息，放进 `input_queue`；主循环 `run_busy_loop()` 取出来，经 `_handle_client_request()` 和 `add_request()` 交给调度器。调度器类由 `EngineCore.__init__()` 里的 `scheduler_config.get_scheduler_cls()` 决定，代码在 `vllm/v1/core/sched/`。

把整条链连起来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：vllm serve 到调度器的调用链（v0.35.0）
flowchart TB
    A["<b>pyproject.toml</b><br/>vllm = vllm.entrypoints.cli.main:main"] --> C["<b>vllm/entrypoints/cli/main.py</b><br/>main()"]
    C --> D["<b>vllm/entrypoints/cli/serve.py</b><br/>ServeSubcommand.cmd()"]
    D --> E["<b>vllm/entrypoints/launchers/api_server/entry.py</b><br/>run_server() 到 build_async_engine_client_from_engine_args()"]
    E --> F["<b>vllm/v1/engine/async_llm.py</b><br/>AsyncLLM"]
    F --> G["<b>vllm/v1/engine/core_client.py</b><br/>EngineCoreClient.make_async_mp_client() 返回 AsyncMPClient"]
    G -->|"跨进程：搜 Process( 和消息类型"| H["<b>vllm/v1/engine/core.py</b><br/>EngineCoreProc.run_engine_core()"]
    H --> I["<b>vllm/v1/core/sched/</b><br/>get_scheduler_cls() 选出的调度器"]
```

#### 3.3 再往下，进入编译好的 kernel

vLLM 的语言边界在更下面。以 `RMSNorm` 为例：

1. `vllm/model_executor/layers/layernorm.py` 的 `forward_native()` 调用 `ir.ops.rms_norm(...)`（`from vllm import ir`）。
2. `vllm/kernels/vllm_c.py` 里用 `register_impl("vllm_c", ...)` 注册了它的一种实现，函数体是 `torch.ops._C.rms_norm(output, x, weight, epsilon)`。`vllm/_custom_ops.py` 的 `rms_norm()` 也只有这样一行。

Python 侧到这里就到头了。`torch.ops._C` 是编译好的扩展模块注册进来的算子，下一章讲怎么追。

### 4. 两条追踪的共同点

两个项目的结构差别很大，追踪方法是一样的：**找到登记表**，也就是把名字映射到实现的地方。

| 从什么名字出发 | 登记表 |
|---|---|
| `torch.<op>` | PyTorch 的 `native_functions.yaml` |
| `<op>_stub` | PyTorch 的 `REGISTER_DISPATCH` 语句 |
| `vllm` 命令 | vLLM 的 `pyproject.toml`，`[project.scripts]` |
| `torch.ops._C.<op>` | vLLM 的 `csrc/torch_bindings.cpp` |
| 模型架构名 | vLLM 的 `vllm/model_executor/models/registry.py` |

Table: 两个项目里的五张登记表

## 四、生成代码与"找不到定义"

### 1. torchgen 生成什么

PyTorch 有大量代码不在仓库里，构建时才由 `torchgen/` 与 `tools/autograd/` 从 `native_functions.yaml` 和模板生成。贡献者会遇到三种现象：

- `#include` 的头文件在仓库里不存在。
- 明明能 `import` 的函数，`rg` 搜不到定义。
- IDE 的"跳转到定义"落到 `.pyi` 里的类型签名就断了。

以 `logaddexp` 为例，同一份 yaml 生成了这些东西：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：logaddexp 的一条 yaml 记录生成了哪些文件
flowchart TB
    Y["<b>仓库里有的：native_functions.yaml</b><br/>• - func: logaddexp<br/>• - func: logaddexp.out"]
    T1["<b>仓库里有的：模板</b><br/>• tools/autograd/templates/python_torch_functions.cpp"]
    T2["<b>仓库里有的：模板</b><br/>• torch/_C/_VariableFunctions.pyi.in"]
    G1["torchgen/gen.py"]
    G2["tools/autograd/gen_python_functions.py"]
    G3["tools/pyi/gen_pyi.py"]
    O1["<b>构建后才有：C++ 头文件和注册</b><br/>• ATen/ops/logaddexp_native.h<br/>• RegisterCPU.cpp、RegisterCUDA.cpp"]
    O2["<b>构建后才有：Python 绑定</b><br/>• THPVariable_logaddexp<br/>• 在 python_torch_functions_0/1/2.cpp 之一"]
    O3["<b>构建后才有：类型签名</b><br/>• _VariableFunctions.pyi 里的 def logaddexp"]
    Y --> G1 --> O1
    Y --> G2 --> O2
    T1 --> G2
    Y --> G3 --> O3
    T2 --> G3
    classDef src fill:#e8f5e9,stroke:#2e7d32;
    classDef out fill:#fff3e0,stroke:#b45309;
    class Y,T1,T2 src;
    class O1,O2,O3 out;
```

生成物的完整位置，以 v2.16.0 的 `.gitignore` 与 `cmake/Codegen.cmake` 为准：

| 生成物 | 位置 | 来源 |
|---|---|---|
| `ATen/ops/<op>.h`、`<op>_native.h`、`<op>_ops.h` 等 | `build/aten/src/ATen/ops/`（安装后 `torch/include/ATen/ops/`） | `torchgen/gen.py` 读 `native_functions.yaml` |
| `RegisterCPU.cpp`、`RegisterCUDA.cpp` 等分发注册 | `build/aten/src/ATen/` | `torchgen/gen.py` |
| `python_torch_functions_{0,1,2}.cpp` 等 Python 绑定 | `torch/csrc/autograd/generated/`（`.gitignore` 整目录） | `tools/autograd/gen_python_functions.py` + `tools/autograd/templates/` |
| `VariableType_N.cpp` 等 autograd 包装 | `torch/csrc/autograd/generated/` | `tools/autograd/` 的模板 |
| `torch/_C/_VariableFunctions.pyi`、`__init__.pyi`、`_nn.pyi` | `torch/_C/`（`.gitignore` 逐文件列出） | `tools/pyi/gen_pyi.py` 从同名 `.pyi.in` 生成 |
| `torch/_VF.pyi`、`torch/return_types.pyi`、`torch/nn/functional.pyi` | `torch/`、`torch/nn/`（`.gitignore` 逐文件列出） | `tools/pyi/gen_pyi.py`：`_VF.pyi` 从 `torch/_C/_VariableFunctions.pyi.in`，`return_types.pyi` 从 `torch/_C/return_types.pyi.in`，`functional.pyi` 从同名 `torch/nn/functional.pyi.in` |

Table: torchgen 生成物的位置

`cmake/Codegen.cmake` 先用 `--dry-run` 跑一次 `torchgen`，得到 `ops_generated_*.cmake` 等清单，再 `include` 进来。所以 `BinaryOps.cpp` 能 `#include <ATen/ops/logaddexp_native.h>`：这个文件在 `build/aten/src/ATen/ops/` 下，构建后 `torch/include/ATen/ops/` 里也有一份。

### 2. 不构建也能继续追

**1、看到 `ATen/ops/` 头文件，回到 yaml。** `ATen/ops/logaddexp_native.h` 里是 `at::native::logaddexp_out` 等声明，内容完全由 yaml 里 `logaddexp` 条目的 `dispatch:` 决定。要知道它声明了什么，读 yaml 比读生成的头文件快。

**2、改 `.pyi.in`，不改 `.pyi`。** `torch/_C/_VariableFunctions.pyi.in`、`torch/_C/__init__.pyi.in`、`torch/_C/_nn.pyi.in`、`torch/_C/return_types.pyi.in` 是模板，`tools/pyi/gen_pyi.py` 的 `gen_pyi()` 把 yaml 里的签名填进去生成 `.pyi`。`.pyi` 在 `.gitignore` 里，改了也提交不上去。PyTorch 的 `AGENTS.md` 也写了这一条："Many `.pyi` files are generated from corresponding `.pyi.in` templates. Always edit the `.pyi.in` file, not the generated `.pyi`."

**3、`torch.<op>` 在 Python 侧找不到定义是正常的，去查 yaml。** IDE 跳转到 `_VariableFunctions.pyi` 就停了，因为往下是 C++。这时候不要试图从 `.pyi` 继续跳，直接 `rg '^- func: <op>[.(]' aten/src/ATen/native/native_functions.yaml`。

如果一定要在 C++ 侧用 clangd 跳转（比如想跟进 `TORCH_IMPL_FUNC` 宏展开后的函数、或者看 `RegisterCUDA.cpp` 里生成的分发代码），就要先构建一次，见[第五章](#五构建一次)。

> [!NOTE] Java 经验参照：annotation processor 生成的代码
>
> `torchgen` 做的事你见过：Lombok 的 `@Data`、MapStruct 的 mapper、protobuf 的 `*OuterClass`，源码里都没有，答案在 `target/generated-sources/` 下。"改模板，不改产物"这条也一样。
>
> 有两处不同：
>
> - **代价**：`mvn compile` 几秒到几十秒就有全部生成物，所以 Java 侧的习惯是先 build 一次。PyTorch 的生成物要连着整个 C++ 后端一起编，所以先不构建，回 yaml 查。
> - **提示**：IDE 默认把 `generated-sources` 加进 source root，跳转至少能看到生成的类。clangd 只会说"找不到头文件"，容易让人以为仓库克隆坏了。

### 3. vLLM 的 `_C` 扩展

vLLM 没有源码级的代码生成，但有另一种"找不到定义"：**编译进 `.so` 的算子**。`torch.ops._C` 这个命名空间，在扩展模块加载时才填充。继续追第三章里的 `rms_norm`：

```bash title="追 torch.ops._C.rms_norm"
# 在 vllm/ 根目录执行
rg -n '"rms_norm' csrc/torch_bindings.cpp          # 登记：签名与绑定
rg -ln 'void rms_norm\(' csrc -g '*.cu' -g '*.cpp'  # 实现
```

- 第一条命中 `csrc/torch_bindings.cpp`。`STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops)` 块里的 `ops.def("rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) ...")` 是签名，后面 `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops)` 块里的 `ops.impl` 把它绑到 C++ 函数。
- 第二条命中 `csrc/layernorm_kernels.cu`（CUDA 实现）与 `csrc/cpu/layernorm.cpp`（CPU 实现）。声明在 `csrc/ops.h` 与 `csrc/cpu/ops.h`。

扩展模块在 `vllm/platforms/cuda.py` 里加载：`import vllm._C_stable_libtorch`。`CudaPlatform.import_kernels()` 还会导入 `vllm._moe_C_stable_libtorch`。这些 `.so` 由 `CMakeLists.txt` 定义，`*.so` 在 `.gitignore` 里。`CMakeLists.txt` 的注释说明，CUDA 算子都编进 `_C_stable_libtorch`，旧的 `_C` 只留给 ROCm。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：vLLM 从 Python 层到 kernel 的调用链
flowchart TB
    A["<b>vllm/model_executor/layers/&lt;layer&gt;.py</b>"] --> B["<b>vllm/_custom_ops.py（或 vllm/kernels/vllm_c.py 的 IR 实现）</b><br/>def &lt;name&gt;()：torch.ops._C.&lt;name&gt;(...)"]
    B -->|CUDA| C["<b>csrc/torch_bindings.cpp</b><br/>ops.def(#quot;&lt;name&gt;(...)#quot;) / ops.impl(...)"]
    B -->|CPU| D["<b>csrc/cpu/torch_bindings.cpp</b><br/>ops.def(#quot;&lt;name&gt;(...)#quot;) / ops.impl(..., torch::kCPU, ...)"]
    C --> E["<b>csrc/&lt;kernel&gt;.cu</b>"]
    D --> F["<b>csrc/cpu/&lt;kernel&gt;.cpp</b>"]
```

## 五、构建一次

### 1. 为什么必须构建

用 `rg` 追符号、读 yaml、读 Python、读测试、读 git 历史，都不需要构建，第三章的两条追踪就是这样完成的。需要构建的是三件事：

- **clangd 跨文件跳转。** clangd 需要 `compile_commands.json` 才知道每个 `.cpp` 的 include 路径与宏定义；没有它，`aten/` 下每个文件都报一堆找不到头文件的错，"跳转到定义"对宏和模板完全失效。PyTorch `CONTRIBUTING.md` 的 "Code completion and IDE support" 一节写明：`python -m pip install -e . -v --no-build-isolation` 会生成 `compile_commands.json`，并提示 `pip install ninja` 以得到 `torch/csrc` 部分的准确信息。`compile_commands.json` 本身在 `.gitignore` 里。
- **看到生成代码。** `torch/include/ATen/ops/`、`torch/csrc/autograd/generated/`、`torch/_C/*.pyi` 只在构建后存在。
- **跑测试。** 改了 C++ 或 CUDA 之后要验证，必须有一个能 `import` 的本地构建。

所以构建排在定位之后、动手改之前。

### 2. PyTorch 的构建命令

`CONTRIBUTING.md` 与 `AGENTS.md` 给出的命令是同一条：

```bash title="PyTorch 全量构建"
# 在 pytorch/ 根目录执行；C++/CUDA 全量构建
python -m pip install -e . -v --no-build-isolation
```

codegen、C++、Python 三部分都由这一条命令完成。`spin develop` 是同一件事的统一入口，环境变量的用法不变。`CONTRIBUTING.md` 的 "Tips and Debugging" 一节解释了 `-e` 的含义：Python 文件改了不用重装，但 `.pyi`、`.pyi.in`、`.cpp`、`.cu`、`.h` 改了要重装（或者按同一节的说法，把 `build/lib/libtorch_cpu.*` 软链到 `torch/lib/` 之后用 `ninja torch_cpu` 增量编译）。

首次构建可以关掉不需要的部分。"Build only what you need" 一节列出了 `USE_CUDA=0`、`USE_DISTRIBUTED=0`、`BUILD_TEST=0`、`USE_MKLDNN=0`、`USE_FLASH_ATTENTION=0` 等环境变量，并给了一个最小配置的 alias：

```bash title="BUILD_CONFIG alias：最小构建"
alias BUILD_CONFIG='CMAKE_GENERATOR=Ninja USE_DISTRIBUTED=0 USE_FLASH_ATTENTION=0 USE_MEM_EFF_ATTENTION=0 USE_MKLDNN=0 USE_CUDA=0 BUILD_TEST=0 USE_FBGEMM=0 USE_XNNPACK=0 BUILD_LAZY_TS_BACKEND=0 USE_PYTORCH_QNNPACK=0 USE_CPU_VECTORIZATION=0 USE_COLORIZE_OUTPUT=1'
BUILD_CONFIG pip install --no-build-isolation -v -e .              # 最小 CPU 构建
BUILD_CONFIG USE_CUDA=1 pip install --no-build-isolation -v -e .   # 加上 CUDA
```

对第三章那个 CUDA kernel 的修复，需要 `USE_CUDA=1`；对一个纯 Python 的改动（比如 `torch/nn/` 或 `torch/_dynamo/`），不需要编译 C++，用 `tools/nightly.py` 就行。`CONTRIBUTING.md` 的 "Nightly Checkout & Pull" 一节：

```bash title="tools/nightly.py：纯 Python 改动不编 C++"
./tools/nightly.py checkout -b my-nightly-branch          # 新建分支并安装 nightly 预编译二进制到仓库目录
./tools/nightly.py checkout -b my-nightly-branch --cuda   # CUDA 版
./tools/nightly.py pull                                   # 把 nightly 提交拉进当前分支并重装
source venv/bin/activate
```

原文对它的定位是 "to ease pure Python development of PyTorch ... This is like a development or editable install, but without needing the ability to compile any C++ code"。代价是它不编译 C++，C++ 侧仍然没法用 clangd 跳转。

`CONTRIBUTING.md` 的 "Spin" 一节列出了其他开发命令：`spin clean` 清理构建产物，`spin lint` 跑 lint，`spin quickfix` 自动改掉能改的，`spin test` 跑测试，`spin regenerate-type-stubs` 单独重新生成 `.pyi`。[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)会用到 lint 部分。

### 3. vLLM 的构建命令

`docs/contributing/README.md` 的 "Developing" 一节把两种情况分开（下面的构建命令都引自文档，耗时随机器差别很大，这里不给数字）：

```bash title="vLLM 的两种安装方式"
# 在 vllm/ 根目录执行
# 只改 Python：用预编译的 kernel
VLLM_USE_PRECOMPILED=1 uv pip install -e .
vllm download-kernels

# 也改 CUDA/C++：先装 torch，再装构建依赖，再全量编译
uv pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu132
grep -v '^torch==' requirements/build/cuda.txt | uv pip install -r -
uv pip install -e . --no-build-isolation
```

`VLLM_USE_PRECOMPILED=1` 让只改 Python 的贡献者完全跳过 CUDA 编译。`docs/contributing/agent-workflow.md` 给的是同一条命令加 `--torch-backend=auto`。官方建议用 Python 3.14 开发，和 CI 一致。

改 kernel 时，每次 `uv pip install -e .` 全量重编太慢。`docs/contributing/incremental_build.md` 给出的做法是绕过 pip，直接用 CMake 增量编译。前提是已经做过一次 editable 安装，用预编译 kernel 的那种就行：

```bash title="vLLM 的 CMake 增量编译"
# 在 vllm/ 根目录执行
python tools/generate_cmake_presets.py       # 生成 CMakeUserPresets.json（自动探测 nvcc、Python、核数）
cmake --preset release                       # 配置，构建目录 cmake-build-release/
cmake --build --preset release --target install   # 编译并把 _C_stable_libtorch.abi3.so 等装回 vllm/ 源码树；改完再跑一次即增量
```

这份文档的 "Verifying the Build" 一节列出了 `cmake-build-release/` 下的产物，并说明 `--target install` 把编译出的 `.so` 拷回 `vllm` 包目录，让 editable install 直接用上新 kernel。CMake 配置里 `CMAKE_C_COMPILER_LAUNCHER` 等设为 `ccache`，第二次起编译只重编改过的文件。要让 clangd 能在 `csrc/` 下跳转，在 `CMakeUserPresets.json` 的 `cacheVariables` 里加一项 `"CMAKE_EXPORT_COMPILE_COMMANDS": "ON"`（CPU 后端的 `cmake/cpu_extension.cmake` 已默认打开，CUDA 构建需要自己加），`cmake --preset release` 之后 `cmake-build-release/compile_commands.json` 就有了。

### 4. 两个项目的对照

| 环节 | PyTorch v2.16.0 | vLLM v0.35.0 |
|---|---|---|
| 只改 Python | `tools/nightly.py checkout`（nightly 预编译二进制） | `VLLM_USE_PRECOMPILED=1 uv pip install -e .`，再 `vllm download-kernels` |
| 改 C++/CUDA | `pip install -e . -v --no-build-isolation`（可用环境变量裁剪） | `uv pip install -e . --no-build-isolation` |
| 增量编译 | `build/` 下 `ninja <target>`；或 `SKBUILD_EDITABLE_REBUILD` | `cmake --build --preset release --target install` |
| `compile_commands` | `pip install -e` 生成（需 ninja） | `cmake --preset` 生成于 `cmake-build-release/`（preset 需打开导出） |
| 统一入口 | `spin`（develop / clean / lint / test / regenerate-*） | 无；uv + pre-commit |

Table: 两个项目构建方式的对照

## 六、用测试当文档

想知道一个函数该有什么行为，读它的测试比读 docstring 准：测试写明了哪些输入、期望什么输出、跳过了哪些设备与 dtype。测试也是改动之后要跑、要补的东西，[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)讲规范，本章只讲怎么找到与读懂。

### 1. PyTorch：`test/` 的组织

`test/` 顶层有 159 个 `test_*.py` 与 49 个子目录（v2.16.0）。顶层文件按主题命名，子目录按子系统。想知道改动该看哪个文件，先对这张表：

| 要看什么 | 文件或目录 | 里面测什么 |
|---|---|---|
| 所有算子的共性 | `test_ops.py` | 对每个登记过的算子跑同一组检查：与 numpy 比、CPU 与 CUDA 比、`out=` 写法、非连续输入、支持哪些 dtype |
| 算子的梯度 | `test_ops_gradients.py`<br/>`test_ops_fwd_gradients.py` | 反向梯度和二阶梯度<br/>前向模式自动微分 |
| 某一类算子 | `test_binary_ufuncs.py`、`test_unary_ufuncs.py`<br/>`test_reductions.py`、`test_linalg.py`<br/>`test_tensor_creation_ops.py`、`test_view_ops.py`、`test_indexing.py` | 这一类算子特有的行为，例如广播、按维度求和、线性代数、view 是否共享存储 |
| 不算数值、只推 shape 的实现 | `test_meta.py`、`test_fake_tensor.py` | 推出的 shape、dtype 与真实计算一致 |
| 算子的分解 | `test_decomp.py` | 拆成基本算子以后，结果与原算子一致 |
| Tensor 的基础操作 | `test_torch.py` | 历史最久，内容很杂 |
| 自动求导引擎 | `test_autograd.py` | 建图、hook、异常、checkpoint |
| 模块与各种层 | `test_nn.py`、`nn/` | `nn.Module` 的行为和各层的前向、反向 |
| CUDA 运行时 | `test_cuda.py` | Stream、Event、显存分配器、CUDA Graphs |
| Apple GPU 后端 | `test_mps.py` | MPS 上的算子 |
| 编译 | `dynamo/`、`inductor/`、`export/`、`fx/` | 捕获与 Guard、代码生成与融合、导出、图的变换 |
| 分布式 | `distributed/` | 进程组、DDP、FSDP、TP、PP、DTensor、checkpoint |
| C++ 扩展 | `cpp_extensions/` | 扩展能不能编出来、加载进来 |
| C++ 单元测试 | `cpp/` | C++ API、c10d、profiler 等；`c10` 和 ATen 的放在各自目录的 `test/` 下 |
| Schema 有没有破坏兼容 | `forward_backward_compatibility/` | 拿当前全部算子的 Schema 与旧版本的对比 |

Table: PyTorch test/ 里常看的文件与目录

其余子目录还有 `functorch/`、`jit/`、`onnx/`、`quantization/`、`optim/`、`profiler/`、`expect/`（expecttest 的期望文件）等。

常用的几种跑法（`CONTRIBUTING.md` 的 "Python Unit Testing" 与 "C++ Unit Testing" 两节）：

```bash title="只跑需要的那部分测试"
# 在 pytorch/ 根目录执行
python test/test_jit.py TestJit.test_Sequential                 # 一个文件里的一个测试
python test/test_ops.py -k test_noncontiguous_samples_add_cpu   # 一个文件里名字匹配的测试
pytest test/test_nn.py -k Loss -v                               # 用 pytest 也能跑
spin test test/test_nn.py -k Linear                             # spin 的入口，转给 pytest
python test/run_test.py -i test_autograd                        # 统一入口：只跑列出的文件，也管分片、超时和重跑
./build/bin/test_jit --gtest_filter=ContainerAliasingTest.MayContainAlias   # C++ 测试
```

C++ 测试是 gtest，构建时没有用 `BUILD_TEST=0` 关掉，才会生成到 `build/bin/` 下。

找一个算子的测试：

```bash title="找 logaddexp 的测试"
# 在 pytorch/ 根目录执行
rg -l 'logaddexp' test/*.py
```

输出：

```text title="含 logaddexp 的测试文件（v2.16.0）"
test/test_ops_gradients.py
test/test_linalg.py
test/test_meta.py
test/test_decomp.py
test/test_binary_ufuncs.py
```

`test/test_binary_ufuncs.py` 里有 `_test_logaddexp(self, device, dtype, base2)`，用参考实现核对结果：实数用 numpy 的 `np.logaddexp`；复数 numpy 没有实现，用测试里自己写的 `complex_logaddexp`。CPU 和 CUDA 跑的是同一个测试，所以"两个后端都要支持，结果都要对"就写在这里。

这个例子也提醒你要看跳过项：Python 3.12 及以上，复数的几个 dtype 会被跳过，理由写着 "complex flaky in 3.12"。用新版 Python 在本机跑到全绿，并不说明复数分支被测过。

### 2. PyTorch：测试框架的三样东西

PyTorch 的测试建立在 `torch/testing/_internal/` 上。

#### 2.1 `TestCase` 与 `run_tests`

在 `common_utils.py`。`class TestCase(expecttest.TestCase)` 是所有测试类的基类，提供 `assertEqual`（对 Tensor 做带容差的比较）等断言；`run_tests()` 是每个测试文件末尾 `if __name__ == "__main__": run_tests()` 调用的入口，处理命令行参数、并行、重试等。`AGENTS.md` 的 "Testing" 一节给的骨架：

```python title="PyTorch 测试文件的骨架"
from torch.testing._internal.common_utils import run_tests, TestCase

class TestFeature(TestCase):
    ...

if __name__ == "__main__":
    run_tests()
```

#### 2.2 `instantiate_device_type_tests`：一份测试，按设备展开

在 `common_device_type.py`。一个测试类写一次，按设备实例化成多个类。`test/test_binary_ufuncs.py` 末尾：

```python title="instantiate_device_type_tests 的用法"
instantiate_device_type_tests(TestBinaryUfuncsDevice, globals(), allow_xpu=True)
instantiate_device_type_tests(TestBinaryUfuncsCUDA, globals(), only_for="cuda")
```

这一行把 `TestBinaryUfuncsDevice` 变成 `TestBinaryUfuncsDeviceCPU`、`TestBinaryUfuncsDeviceCUDA` 等，测试方法的 `device` 参数由框架填入。所以 CI 日志里的测试名在源码里搜不到，要去掉设备和 dtype 后缀再找：

| CI 日志里的名字 | 去掉的后缀 | 源码里的名字 |
|---|---|---|
| `TestBinaryUfuncsDeviceCUDA` | `CUDA` | `class TestBinaryUfuncsDevice` |
| `test_logaddexp_cuda_complex128` | `_cuda_complex128` | `def test_logaddexp` |

Table: 从 CI 里的测试名找回源码

`AGENTS.md` 的要求是 "For any test that checks numerics of the on-device implementation, use `instantiate_device_type_tests` to write device-generic tests"。

#### 2.3 OpInfo：每个算子支持什么

在 `common_methods_invocations.py`。这是 PyTorch 对每个算子的元数据登记：支持的 dtype、是否支持 forward AD（automatic differentiation，自动微分）、样例输入生成器、已知的跳过项。`logaddexp` 的条目：

```python title="logaddexp 的 OpInfo 条目"
BinaryUfuncInfo('logaddexp',
                dtypes=floating_and_complex_types_and(torch.bfloat16, torch.float16),
                dtypesIfCUDA=floating_and_complex_types_and(torch.bfloat16, torch.float16, torch.complex32),
                dtypesIfHpu=custom_types(torch.float32, torch.bfloat16),
                supports_forward_ad=True,
                supports_fwgrad_bwgrad=True,
                supports_rhs_python_scalar=False,
                skips=(...)),
```

`test/test_ops.py` 的 `TestCommon` 用 `@ops(op_db, ...)` 装饰器，对 `op_db` 里每个 OpInfo 跑一组通用测试；梯度在 `test_ops_gradients.py`，分解在 `test_decomp.py`，用的是同一份 `op_db`。所以**给一个算子加了新 dtype 支持，通常只需要改它的 OpInfo，通用测试会自动覆盖。** 反过来，读一个算子的 OpInfo 是最快知道"它在哪些 dtype 和设备上可用"的方式：`dtypesIfCUDA` 比 `dtypes` 多了 `torch.complex32`，说明 CUDA 上支持 chalf 而 CPU 不支持。

> [!NOTE] Java 经验参照：参数化测试与 CI 里报出来的测试名
>
> `instantiate_device_type_tests` 相当于 JUnit 5 的 `@ParameterizedTest` 加 `@MethodSource`：一份测试体，多组参数，生成多个独立的测试。OpInfo 相当于把参数源做成全项目共享的注册表，新算子往 `op_db` 里加一条，通用测试就自动覆盖它。
>
> 有两处不同：
>
> - **参数是设备和 dtype**：同一个断言在 CPU 上过，在 CUDA 上可能不过，引言那个 issue 就是这样。
> - **测试名要还原才能搜**：Java 的 `displayName` 虽然也是拼的，类名和方法名照样能搜到。

### 3. vLLM：`tests/` 的组织

vLLM 用 pytest，跑单个文件是 `.venv/bin/python -m pytest tests/path/to/test_file.py -v`。`docs/contributing/README.md` 的 "Testing" 一节提醒："Currently, not all unit tests pass when run on CPU platforms"，没有 GPU 的贡献者要靠 CI。

`tests/` 有 41 个子目录、顶层 28 个 `test_*.py`（v0.35.0）。子目录与 `vllm/` 的子系统大致一一对应：

| 测试目录 | 对应 |
|---|---|
| `tests/kernels/` | 对应 `csrc/` 与 `vllm/model_executor/layers/`：`attention/`、`moe/`、`quantization/`、`mamba/`、`core/`、`ir/` 等 |
| `tests/v1/` | 对应 `vllm/v1/`：`engine/`、`core/`、`worker/`、`executor/`、`attention/`、`sample/`、`spec_decode/`、`kv_connector/`、`structured_output/`、`e2e/` |
| `tests/entrypoints/` | 对应 `vllm/entrypoints/`：`openai/`、`llm/`、`launchers/`、`serve/`、`anthropic/`、`tool_parsers/` |
| `tests/models/` | 模型正确性：与 HF transformers 对比 |
| `tests/distributed/` | 多卡与多节点 |
| `tests/quantization/` | 量化方案 |
| `tests/lora/` | LoRA |
| `tests/evals/` | 模型评测，影响模型输出的改动要跑（`tests/AGENTS.md`） |
| `tests/benchmarks/` | benchmark 脚本自身的测试 |

Table: vLLM tests/ 子目录与子系统的对应

其余还有 `tests/basic_correctness/`、`tests/compile/`、`tests/multimodal/`、`tests/tool_use/`、`tests/model_executor/` 等。

找一个改动对应的测试目录的规则是：`vllm/v1/engine/` 的改动看 `tests/v1/engine/`，`csrc/` 的 kernel 看 `tests/kernels/`，`vllm/entrypoints/openai/` 看 `tests/entrypoints/openai/`。例如 `vllm/v1/core/kv_cache_planning.py` 对应 `tests/v1/core/test_kv_cache_planning.py`。

vLLM 没有 PyTorch 那样厚的测试框架层，`tests/conftest.py` 与各子目录的 `conftest.py` 提供 fixture（模型加载、`VllmRunner`、`HfRunner` 等）。写新测试的要求集中在 `tests/AGENTS.md`：先想清楚防的是什么失败，优先扩充已有的测试文件，贴出修复前失败的输出，等等。细节见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

## 七、读历史

### 1. 三条命令

代码写的是"它是什么"，历史能查到"它为什么是这样"。三条 git 命令够用：

```bash title="三条 git 历史命令"
# 这一行/这一段是谁在哪次改动里写的（-w 忽略空白改动，-C 跟踪跨文件移动）
git blame -w -C -L <start>,<end> --date=short <file>

# 哪些 commit 增删过这个字符串（-S 找出现次数变化的提交，比 --grep 准）
git log -S'<symbol>' --format='%h %cs %s' -- <path>

# 一个 commit 的完整信息与改动统计
git show -s --format='%H%n%an%n%cs%n%B' <sha>
git show --stat --format= <sha>
```

大型项目经常做格式化和文件搬迁。不带 `-w -C`，`blame` 会把很多行归到某次 "fix typos" 或 "move file" 上。

### 2. PyTorch："为什么"在 commit 正文里

以第三章那个 CUDA kernel 为例：

```bash title="看 LogAddExpKernel.cu 的提交记录"
# 在 pytorch/ 根目录执行
git log -6 --format='%h %cs %s' -- aten/src/ATen/native/cuda/LogAddExpKernel.cu
```

```text title="LogAddExpKernel.cu 的提交记录（v2.16.0）"
a9c7bb87776 2026-08-18 [BE][Ez]: Update c10::complex kernels to use sincos (#193729)
5a541831922 2026-08-18 Revert "[BE][Ez]: Update c10::complex kernels to use sincos (#193729)"
e734072b6f4 2026-08-16 [BE][Ez]: Update c10::complex kernels to use sincos (#193729)
1ccb743b7b5 2025-11-29 [BE][4/5] fix typos in aten/ (aten/src/ATen/native/) (#157553)
2ddcf53e1a9 2025-11-17 Logaddexp complex inconsistent bw cpu and cuda (#163509)
57a49018b10 2024-11-03 [5/N] Fix Wextra-semi warning  (#139465)
```

六条里有五条与行为无关：改错别字、修编译警告，还有一次合入、撤回、再合入的重构占了三条。真正改了行为的是 2025-11-17 那条，它修的正是引言那个 issue。看完整信息：

```bash title="查看 2ddcf53e1a9 的完整信息"
git show -s --format='%H%n%an%n%cs%n%B' 2ddcf53e1a9
```

```text title="commit 2ddcf53e1a9 的正文"
2ddcf53e1a98d4453a2d2ff2422af19bc04bd26e
Chris Leonard
2025-11-17
Logaddexp complex inconsistent bw cpu and cuda (#163509)

Fixes #158429

Updated LogAddExpKernel.cu to allow for complex numbers. Also, updated unittest to run test_logaddexp on CUDA with complex data types and added a unit test in test_linalg.py to compare results between CUDA and cpu.

@drisspg
Pull Request resolved: https://github.com/pytorch/pytorch/pull/163509
Approved by: https://github.com/isuruf
```

PyTorch 的 commit message 是由合入机器人生成的，格式固定，四个部分：

1. 标题末尾的 `(#163509)` 是 PR 号
2. 正文是 PR 描述
3. `Fixes #158429` 关联 issue
4. 末尾两个 trailer `Pull Request resolved:` 与 `Approved by:` 分别是 PR 链接与批准者

顺着 `Pull Request resolved:` 的链接（或 `gh pr view 163509 --repo pytorch/pytorch --comments`）能看到当时的 review 对话；顺着 `Fixes #158429`（`gh issue view 158429 --repo pytorch/pytorch`）能看到 issue 原文。

`git show --stat --format= 2ddcf53e1a9` 显示这个 commit 改了四个文件：`aten/src/ATen/native/cuda/LogAddExpKernel.cu`（+234 −1）、`test/test_binary_ufuncs.py`、`test/test_linalg.py`、`torch/testing/_internal/common_methods_invocations.py`。一个 kernel 修复，要改的是 kernel 文件、直接测试、CPU 与 CUDA 的对比测试，以及 OpInfo 的 dtype。自己动手时照着这四处检查。

再看一个 `git blame` 的例子：CPU kernel `logaddexp_kernel` 的前三行是谁写的。

```bash title="git blame logaddexp_kernel 的前三行"
git blame -w -C -L '/^void logaddexp_kernel/,+3' --date=short aten/src/ATen/native/cpu/BinaryOpsKernel.cpp
```

```text title="blame 输出：三行的作者与日期"
0503105bc287 (Freey0 2021-05-07 1070) void logaddexp_kernel(TensorIteratorBase& iter) {
455241bbd362 (CaoE   2023-11-06 1071)   if (at::isReducedFloatingType(iter.dtype())) {
455241bbd362 (CaoE   2023-11-06 1072)     AT_DISPATCH_REDUCED_FLOATING_TYPES(iter.dtype(), "logaddexp_cpu", [&]() {
```

`-L '/正则/,+3'` 的 `+3` 是从匹配行起共 3 行。函数签名那一行来自 2021 年的 #57629 "Port logaddexp and logaddexp2 to structured"，reduced-float 分支是 2023 年的 #112138 "Add Half for aten2, logaddexp, logaddexp2, hypot, and nextafter on CPU" 加的；`git log -S'logaddexp_kernel' -- aten/src/ATen/native/cpu/BinaryOpsKernel.cpp` 再往前追到 `05f097b5bbf 2020-05-27 Implement logaddexp (#38384)`，这个算子就是那时加进来的。

### 3. vLLM："为什么"在 PR 页面上

vLLM 的 commit 是 GitHub squash merge 产生的，形态不同。这里用另一个真实问题：启动时报 KV cache 不够，由 `vllm/v1/core/kv_cache_planning.py` 的 `_check_enough_kv_cache_memory()` 抛出（怎样从报错走到这里，见[第八章](#八两小时定位流程)）。看修过它的一次提交：

```bash title="查看 c5a66d1697 的完整信息"
# 在 vllm/ 根目录执行
git show -s --format='%H%n%an%n%cs%n%B' c5a66d1697
```

```text title="commit c5a66d1697 的正文"
c5a66d16970fbbc4633761d30f12ec1fc98a9523
junuxyz
2026-02-10
[Core][BugFix] Fix PP KV cache sharding memory validation (#33698)

Signed-off-by: junuxyz <216036880+junuxyz@users.noreply.github.com>
```

标题带 `[Core][BugFix]` 前缀，末尾 `(#33698)` 是 PR 号；正文里只有 trailer。`Signed-off-by` 是 DCO 签名，每个 commit 必须有；用了 AI 助手的提交，还会有一行 `Co-authored-by` 写明是哪个助手。

**"为什么改"不在 commit 里，在 PR 页面上。** 所以读 vLLM 历史，第二步总是 `gh pr view`：

```bash title="读 PR 描述与讨论"
gh pr view 33698 --repo vllm-project/vllm --comments
```

#33698 的描述写得很完整：开头是 `Fixes #32105`，点名问题由 #29431 引入；`Purpose` 一节解释为什么流水线并行时会误报；后面是改法、测试计划和修复前后的对比。

| 环节 | PyTorch | vLLM |
|---|---|---|
| commit 正文 | PR 描述全文 + `Fixes #` + `Pull Request resolved:` + `Approved by:` | 通常只有 `Signed-off-by` / `Co-authored-by` |
| PR 号 | 标题末尾 `(#N)`，正文也有链接 | 标题末尾 `(#N)` |
| "为什么"在哪 | commit 里基本能读到；review 细节在 PR 页 | 只在 PR 页，必须 `gh pr view` |
| 关联 issue | 正文 `Fixes #N` | 在 PR 描述里，commit 不带 |

Table: 两个项目 commit 形态的对比

### 4. 代码搬过家，历史会断

#33698 改的是 `vllm/v1/core/kv_cache_utils.py`，而 v0.35.0 里这个函数在 `kv_cache_planning.py`。直接看新文件的历史，最早只到 2026-10-13：

```text title="git log -- vllm/v1/core/kv_cache_planning.py 的最后一条"
df6c7ad031 2026-10-13 [Core][Refactor] Move KV cache planning logic to kv_cache_planning.py (#61183)
```

这是一次搬家：1637 行从旧文件移到新文件。大项目里经常这样，看到标题里有 move、refactor、split，就要接着往前找。两个办法：

- `git log -S'_check_enough_kv_cache_memory'`，后面不写路径，搜整个仓库的历史，搬家前后都能找到。
- `git blame -C -C`，让 blame 去别的文件里找这几行的来源。

### 5. 这个修复进了哪个版本

合入不等于发布。用户报的问题在 main 上修好了，他手里的版本可能还没有。查法是看哪些 tag 包含这个 commit：

```bash title="找包含某个 commit 的最早版本"
git tag --contains 2ddcf53e1a9 | grep '^v' | sort -V | head -3   # PyTorch #163509
git tag --contains c5a66d16970 | grep '^v' | sort -V | head -3   # vLLM #33698
```

- PyTorch 的 #163509：最早的 tag 是 `v2.10.0-rc1`，正式版本是 `v2.10.0`（2026-01-21 发布）。`grep '^v'` 用来去掉大量 `ciflow/*` 这类 CI 自己用的 tag。
- vLLM 的 #33698：2026-02-10 合入，2026-02-25 发布的 v0.16.0 里没有，第一个包含它的正式版本是 v0.17.0（2026-03-07）。

第二个例子说明，不能拿合入日期和发布日期比大小：v0.16.0 的发布分支在 #33698 合入之前就切出去了。发布分支怎样切、什么修复能补进去，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

**说明**：这两条命令要在完整克隆里跑。`git clone --depth 1` 得到的浅克隆没有历史，什么也列不出。没有完整克隆时，在 GitHub 的 commit 页面上也能看到包含它的 tag。

## 八、两小时定位流程

回到核心问题：两小时之内，从一个报错走到一个文件的一个函数。靠的是一套固定的流程，不需要事先熟悉这个项目。

### 1. 流程清单

时间是建议的分配，不是实测。第一步最重要：先确认这件事还需要做。

| 时间 | 步骤 | 做法 | 产出 |
|---|---|---|---|
| 0:00 | 确认问题还在 | `gh issue view <N>` 看状态<br/>`gh search prs <N> --repo <repo>` 看有没有人修过<br/>在最新版上复现，拿到完整报错 | 值得继续，或者到此为止 |
| 0:15 | 提取搜索词 | 从报错和 traceback 里挑 2–3 个最具体的：固定的文字片段、函数名、类名；去掉数字、形状、类型名 | 一张搜索词表 |
| 0:20 | 搜字符串 | `rg -F '<片段>'`，限定到最可能的目录 | 多数报错到这里就有函数了 |
| 0:30 | 画顶层地图 | `ls` 根目录<br/>读项目自带的地图：PyTorch 的 "Codebase structure"，vLLM 的 "Core Files" | 知道这个函数在哪一层，上下游是谁 |
| 0:40 | 沿登记表追 | 搜不到字符串时用：PyTorch 从 yaml 的 `dispatch:` 开始；vLLM 从 `pyproject.toml` 或 `csrc/torch_bindings.cpp` 开始 | 目标文件 + 函数名 |
| 0:55 | 认出生成代码 | `ATen/ops/...` 回 yaml<br/>`.pyi` 回 `.pyi.in`<br/>`torch.ops._C.<x>` 回 `torch_bindings.cpp` | 不再被"找不到定义"卡住 |
| 1:05 | 读测试 | `rg -l '<符号>' test/*.py` 或 `tests/<子系统>/`<br/>读断言与跳过项；PyTorch 再看 OpInfo 条目 | 该有的行为；改完要跑的文件 |
| 1:25 | 读历史 | `git log -S'<符号>'`<br/>PyTorch 读 commit 正文，vLLM 读 `gh pr view <N>` | 为什么是这样，谁熟悉这段代码 |
| 1:45 | 写进项目地图 | 追过的路径、有用的命令、测试文件 | 第九章的一页 |
| 2:00 | （可选）开始构建 | 确定要改 C++/CUDA，再按第五章启动构建 | `compile_commands.json` |

Table: 两小时定位一个报错的流程清单

定位阶段的每一步都不依赖构建，也不依赖事先熟悉这个项目。

### 2. 三个常见的岔路

**1、符号太常见。** `rg 'forward'` 在两个仓库都是上万条。改用报错里的固定文字，或者限定目录、加上 `def`：`rg 'def forward' vllm/model_executor/layers/layernorm.py`。

**2、追到宏或装饰器就停了。** 例如 PyTorch 的 `TORCH_IMPL_FUNC`、`REGISTER_DISPATCH`、`AT_DISPATCH_*`，vLLM 的 `@CustomOp.register`、`@support_torch_compile`。把宏名当作符号再搜一次，看它展开成什么。PyTorch 的 stub 宏都在 `aten/src/ATen/native/DispatchStub.h`，看一次就够。

**3、有多个实现，不知道运行时走哪个。** PyTorch 可以直接问分发器，它会列出每个后端登记了哪个函数、写在哪个文件：

```python title="看一个算子在各后端登记了什么"
import torch
print(torch._C._dispatch_dump("aten::logaddexp"))
```

vLLM 的一个层常有多个后端实现，在 Python 侧加断点看最快。也可以读测试：参数化列表写明了哪些组合要支持。

### 3. 两个真实报错各走一遍

**1、PyTorch #158429：`logaddexp` 在 CUDA 上抛异常。**

- **确认问题还在**：`gh issue view 158429 --repo pytorch/pytorch` 显示 CLOSED，2025-11-17 关闭；`gh search prs 158429 --repo pytorch/pytorch` 找到 #163509。**到这里就该停下**：问题已经修好，在 v2.10.0 里。引言那位工程师的两个小时，这一步就能省下来。
- **如果继续读**：搜 `logaddexp_cuda` 直达 `LogAddExpKernel.cu` 的 `logaddexp_kernel_cuda()`；测试是 `test/test_binary_ufuncs.py` 的 `test_logaddexp`；#163509 给这个函数补了复数分支。issue 标题写的是 "Inconsistent torch.logaddexp results"，复现代码显示的却是抛异常。标题和现象不一致很常见，以复现代码为准。

**2、vLLM #32105：三张卡流水线并行，启动失败。**

用户用三张 24 GB 的显卡启动一个模型，日志末尾是（只保留相关的行，省略号是原日志里的内容太长）：

```text title="#32105 日志里的报错（节选）"
(EngineCore_DP0 pid=3258054)   File ".../vllm/v1/core/kv_cache_utils.py", line 1514, in get_kv_cache_configs
(EngineCore_DP0 pid=3258054)     _check_enough_kv_cache_memory(
(EngineCore_DP0 pid=3258054)         min(available_memory),
(EngineCore_DP0 pid=3258054) ValueError: To serve at least one request with the models's max seq len (262144), (24.0 GiB KV cache is needed, which is larger than the available KV cache memory (9.05 GiB). ...
```

- **先分清是哪个进程**。行首的 `EngineCore_DP0` 说明错误出在引擎进程里。API server 进程随后也会报一句 "Engine core initialization failed. See root cause above."，它只是转告，搜这句会走到错误的地方。
- **提取搜索词**：`262144`、`24.0`、`9.05` 是变量，去掉；剩下的固定文字挑一段：

  ```bash title="搜报错里的固定文字"
  rg -n -F 'To serve at least one request' vllm
  ```

  v0.35.0 里只命中一处：**`vllm/v1/core/kv_cache_planning.py` 的 `_check_enough_kv_cache_memory()`**。日志里写的是 `kv_cache_utils.py`，那是搬家之前的位置。
- **看调用它的地方**。日志里传进去的是 `min(available_memory)`，也就是三张卡里最小的那份可用显存，9.05 GiB；而需要的 24.0 GiB 是整个模型所有层的。流水线并行时，每张卡只放一部分层，拿全部层去和一张卡比，就误报了。
- **看历史**：#33698 修好了它，改成逐张卡检查自己那几层，配套测试 `test_get_kv_cache_configs_pp_sharding`。第一个包含它的版本是 v0.17.0。**结论：升级就行，不用改代码。**

两个案例的结论都是"已经修好"。这也是流程的产出：它省下的是一个注定会被关掉的 PR。真正还没修的问题去哪里找，见[《找到切入点》](/finding-your-entry-point-in-open-source.html)。

## 九、贡献日志：项目地图

本系列的贯穿实践是一份贡献日志 `contrib-log.md`。本篇写它的第一页：**项目地图**，内容是目录职责、构建命令、测试入口、常用搜索命令和追过的符号路径。

记的时候注意两点：

- **记命令，不记当时的输出**。文件数每天变，行号每个版本变，查它们的那条命令能用很久。
- **每一项都写出处**：一条命令、一个路径或一个章节名。

### 1. 模板

```markdown title="项目地图模板"
项目地图：<项目> <版本 tag>（<填写日期>）

[目录职责]
| 目录 | 职责 | 出处 |
|---|---|---|

[自带的地图]
- <文件路径 + 章节名>

[构建]
- 只改 Python：<命令>
- 改 C++/CUDA：<命令>
- 增量：<命令>
- compile_commands.json 在：<路径>

[测试入口]
- 跑单个文件：<命令>
- 测试目录与源码目录的对应：<规则>
- 框架约定：<基类 / fixture / 元数据>

[常用 grep 模式]
| 想找什么 | 命令 |
|---|---|

[追过的符号路径（≥3 条）]
1. <起点> → ... → <终点文件:函数>（日期）
```

### 2. 样例：PyTorch v2.16.0

```markdown title="项目地图样例：PyTorch v2.16.0"
项目地图：PyTorch v2.16.0（2026-12-30）

[目录职责]
| 目录 | 职责 | 出处 |
|---|---|---|
| c10/ | 核心类型与分发键，最底层 | CONTRIBUTING.md "Codebase structure" |
| aten/src/ATen/native/ | 算子实现<br/>native_functions.yaml 是登记表<br/>cpu/ cuda/ mps/ 是后端 kernel | 同上；aten/src/ATen/native/README.md |
| torch/csrc/ | C++ 绑定与 autograd/jit/distributed/inductor 的 C++ 侧 | 同上；torch/csrc/README.md |
| torch/ | Python 包；_dynamo/ _inductor/ nn/ distributed/ testing/ | 同上 |
| torchgen/ + tools/autograd/ | 代码生成器与模板 | torchgen/gen.py；tools/autograd/templates/ |
| test/ | 按主题的 test_*.py + 按子系统的子目录 | ls test |
| benchmarks/ | operator_benchmark/ dynamo/ inductor_backends/ 等 | ls benchmarks |

[自带的地图]
- CONTRIBUTING.md "Codebase structure"
- aten/src/ATen/native/README.md（yaml 字段）
- docs/source/community/persons_of_interest.md（模块维护者）
- AGENTS.md（构建、测试、.pyi.in 三条规则）

[构建]
- 只改 Python：./tools/nightly.py checkout -b <branch> [--cuda]；source venv/bin/activate
- 改 C++/CUDA：python -m pip install -e . -v --no-build-isolation（可加 USE_CUDA=0 等裁剪，见 "Build only what you need"）
- 增量：cd build && ninja <target>；或 SKBUILD_EDITABLE_REBUILD=true spin develop
- compile_commands.json 在：仓库根目录（pip install -e 生成，需 ninja）
- 重新生成 .pyi：spin regenerate-type-stubs

[测试入口]
- 跑单个文件：python test/test_binary_ufuncs.py TestBinaryUfuncsDeviceCPU.test_logaddexp_cpu_float32；或 pytest test/test_nn.py -k Loss -v
- 对应规则：算子 → test/test_<family>_ufuncs.py / test_ops.py + OpInfo；子系统 → test/<subsystem>/
- 框架约定：torch/testing/_internal/common_utils.py TestCase/run_tests；common_device_type.py instantiate_device_type_tests（CI 里的类名去掉 CPU/CUDA 后缀）；common_methods_invocations.py OpInfo

[常用 grep 模式]
| 想找什么 | 命令 |
|---|---|
| 算子登记 | rg -n -A8 '^- func: <op>[.(]' aten/src/ATen/native/native_functions.yaml |
| dispatch 指向的 C++ 函数 | rg -n '<name>' aten/src/ATen/native/*.cpp aten/src/ATen/native/*.h |
| 后端 kernel | rg -n 'DISPATCH\(<op>_stub, ' aten/src/ATen/native |
| Python 绑定的模板 | rg -n '<op>' tools/autograd/templates/ tools/autograd/*.yaml |
| 算子的测试 | rg -l '<op>' test/*.py；rg -n "'<op>'" torch/testing/_internal/common_methods_invocations.py |
| 错误字符串 | rg -F -n '<报错里的固定文字>' aten torch/csrc torch |

[追过的符号路径]
1. torch.logaddexp → torch/__init__.py（from torch._C._VariableFunctions import *）→ native_functions.yaml logaddexp / logaddexp.out（dispatch: CPU, CUDA, MPS, XPU: logaddexp_out）→ aten/src/ATen/native/BinaryOps.cpp CREATE_BINARY_TORCH_IMPL_FUNC(logaddexp_out, logaddexp_stub) → aten/src/ATen/native/cuda/LogAddExpKernel.cu logaddexp_kernel_cuda；CPU 在 cpu/BinaryOpsKernel.cpp logaddexp_kernel（2026-12-30）
2. torch._C._VariableFunctions 本身 → tools/autograd/templates/python_torch_functions.cpp + gen_python_functions.py（num_shards=3）→ 生成 torch/csrc/autograd/generated/python_torch_functions_{0,1,2}.cpp → torch/csrc/autograd/python_torch_functions_manual.cpp gatherTorchFunctions() / initTorchFunctions()（2026-12-30）
3. #include <ATen/ops/logaddexp_native.h> → 仓库中不存在 → cmake/Codegen.cmake 调 torchgen 生成到 build/aten/src/ATen/ops/，安装后 torch/include/ATen/ops/（2026-12-30）

[历史]
- LogAddExpKernel.cu 最近的实质改动：2ddcf53e1a9 2025-11-17 #163509 "Logaddexp complex inconsistent bw cpu and cuda"，Fixes #158429，进入 v2.10.0
- 修复进了哪个版本：git tag --contains <sha> | grep '^v' | sort -V | head -3
```

### 3. 样例：vLLM v0.35.0

```markdown title="项目地图样例：vLLM v0.35.0"
项目地图：vLLM v0.35.0（2026-12-30）

[目录职责]
| 目录 | 职责 | 出处 |
|---|---|---|
| vllm/entrypoints/ | cli/（vllm 子命令）、launchers/（起服务）、openai/（接口）、llm.py（离线 LLM） | ls vllm/entrypoints |
| vllm/v1/ | engine/（AsyncLLM、EngineCore、EngineCoreClient）、core/sched/（调度）、worker/、executor/、attention/ | ls vllm/v1 |
| vllm/model_executor/ | models/、layers/、model_loader/；fused_moe 的 JSON 调优配置 | ls vllm/model_executor |
| vllm/_custom_ops.py | Python → torch.ops._C.<op> 的包装 | rg 'torch.ops._C' vllm/_custom_ops.py |
| csrc/ | CUDA/C++ kernel；torch_bindings.cpp 是登记表 | ls csrc |
| tests/ | 子目录与 vllm/ 子系统对应 | ls tests |
| benchmarks/ | benchmark_serving/throughput/latency.py；kernels/ | ls benchmarks |
| docs/contributing/ | README.md、agent-workflow.md、incremental_build.md、ci/、model/ | ls docs/contributing |

[自带的地图]
- docs/contributing/README.md（流程，不含目录）
- docs/contributing/model/（加模型要改的文件）
- AGENTS.md（核心文件清单、各目录指南的索引、贡献政策）
- docs/contributing/agent-workflow.md（uv 环境、查重命令、commit trailer）
- tests/AGENTS.md（写测试的要求）
- docs/design/arch_overview.md（架构）
- 没有目录职责表，用上表

[构建]
- 只改 Python：VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto；vllm download-kernels
- 改 C++/CUDA：uv pip install torch ... --extra-index-url .../cu132；grep -v '^torch==' requirements/build/cuda.txt | uv pip install -r -；uv pip install -e . --no-build-isolation
- 增量：python tools/generate_cmake_presets.py；cmake --preset release；cmake --build --preset release --target install（docs/contributing/incremental_build.md）
- compile_commands.json 在：cmake-build-release/（preset 的 cacheVariables 需加 CMAKE_EXPORT_COMPILE_COMMANDS: ON）

[测试入口]
- 跑单个文件：.venv/bin/python -m pytest tests/v1/core/test_kv_cache_planning.py -v
- 对应规则：vllm/v1/<x>/ → tests/v1/<x>/；csrc/ → tests/kernels/；vllm/entrypoints/openai/ → tests/entrypoints/openai/；模型 → tests/models/
- 框架约定：pytest；tests/conftest.py 的 fixture；影响模型输出的改动要跑 tests/evals/ 或 vllm bench（tests/AGENTS.md）
- 注意：CPU 上不是所有测试都能过（docs/contributing/README.md "Testing"）

[常用 grep 模式]
| 想找什么 | 命令 |
|---|---|
| CLI 子命令 | ls vllm/entrypoints/cli/；rg -n 'class .*Subcommand' vllm/entrypoints/cli/ |
| HTTP 路由 | rg -n '@router\.(get\|post)' vllm/entrypoints/openai/ （命中各接口的 api_router.py） |
| 一个 custom op 的 kernel | rg -n '<op>' csrc/torch_bindings.cpp；rg -ln 'void <op>\(' csrc |
| 一个层的实现 | rg -n 'class <Layer>' vllm/model_executor/layers/ |
| 一个模型 | ls vllm/model_executor/models/ \| rg -i <name> |
| 配置项 | rg -n '<field>' vllm/config/ vllm/engine/arg_utils.py |
| 错误字符串 | rg -F -n '<报错里的固定文字>' vllm |

[追过的符号路径]
1. vllm serve → pyproject.toml [project.scripts] → vllm/entrypoints/cli/main.py main() → vllm/entrypoints/cli/serve.py ServeSubcommand.cmd() → vllm/entrypoints/launchers/api_server/entry.py run_server() / build_async_engine_client_from_engine_args() → vllm/v1/engine/async_llm.py AsyncLLM.from_vllm_config → vllm/v1/engine/core_client.py EngineCoreClient.make_async_mp_client →（跨进程）vllm/v1/engine/core.py EngineCoreProc.run_engine_core → get_scheduler_cls（2026-12-30）
2. RMSNorm.forward_native → vllm/model_executor/layers/layernorm.py ir.ops.rms_norm → vllm/kernels/vllm_c.py rms_norm()（register_impl("vllm_c")）: torch.ops._C.rms_norm → csrc/torch_bindings.cpp STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) ops.def("rms_norm(...)") → csrc/layernorm_kernels.cu rms_norm；CPU 在 csrc/cpu/layernorm.cpp（2026-12-30）
3. torch.ops._C 从哪来 → vllm/platforms/cuda.py import vllm._C_stable_libtorch（"trigger op registration"）→ CMakeLists.txt 的 _C_stable_libtorch 目标 → *.so 在 .gitignore（2026-12-30）
4. "To serve at least one request ..." 启动报错 → vllm/v1/core/kv_cache_planning.py _check_enough_kv_cache_memory（2026-12-30）

[历史]
- "为什么改"在 PR 页：gh pr view <N> --repo vllm-project/vllm --comments
- KV cache 规划代码 2026-10-13 从 kv_cache_utils.py 搬到 kv_cache_planning.py（#61183），查历史用 git log -S，不写路径
```

读者填自己的那份时，第一条符号路径写自己遇到的那个问题，不必用本文的例子。

## 十、本文小结

### 1. 要点回顾

- **带着目标检索**。百万行的代码不能通读，从报错、符号或 issue 出发，只读路径上的东西。
- **先确认问题还在**。看 issue 状态、搜已有的 PR、在最新版复现，这三步放在最前面。
- **先搜报错，再查登记表**。报错里的固定文字常常直接指到函数；搜不到时，从名字出发找登记表：PyTorch 是 `native_functions.yaml` 与 `REGISTER_DISPATCH`，vLLM 是 `pyproject.toml` 与 `csrc/torch_bindings.cpp`。
- **知道搜索会在哪里断**：
  - PyTorch 断在构建时生成的代码，回到 yaml 或 `.pyi.in`。
  - vLLM 断在进程边界，搜 `Process(` 和消息类型；也断在 `.so`，回到 `torch_bindings.cpp`。
- **构建放在定位之后**。只改 Python 时，两个项目都能跳过 C++ 编译。
- **测试写明了该有的行为**。PyTorch 看 OpInfo 和 `test_ops.py` 一类通用测试，vLLM 看与源码目录对应的测试目录；跳过项也要看。
- **历史写明了原因**。PyTorch 读 commit 正文，vLLM 读 PR 页面；修复进了哪个版本，用 `git tag --contains` 查。

### 2. PyTorch 与 vLLM 对照

| 环节 | PyTorch v2.16.0 | vLLM v0.35.0 |
|---|---|---|
| 规模 | 约 2.2 万个文件、560 万行（不含 `third_party/`） | 约 1 万个文件、350 万行 |
| 分层 | `c10/` → `aten/` → `torch/csrc/` → `torch/` | `csrc/` → `vllm/` |
| 自带地图 | `CONTRIBUTING.md` 的 "Codebase structure"<br/>子目录 README<br/>`persons_of_interest.md` | `AGENTS.md` 的核心文件清单与各目录指南<br/>`docs/design/arch_overview.md`<br/>没有目录职责表 |
| 登记表 | `native_functions.yaml`<br/>`REGISTER_DISPATCH` | `pyproject.toml` 的 `[project.scripts]`<br/>`csrc/torch_bindings.cpp`<br/>`models/registry.py` |
| 搜索断在哪里 | 构建时生成的 `ATen/ops/*.h`、`autograd/generated/`、`.pyi` | API server 与引擎之间的 ZMQ<br/>编译好的 `_C_stable_libtorch.abi3.so` |
| 只改 Python 的构建 | `tools/nightly.py checkout` | `VLLM_USE_PRECOMPILED=1 uv pip install -e .` |
| 改 C++/CUDA 的构建 | `pip install -e . -v --no-build-isolation` | `uv pip install -e . --no-build-isolation`；增量用 `cmake --preset release` |
| 测试框架 | unittest：`TestCase`、`run_tests`、`instantiate_device_type_tests`、OpInfo | pytest：`conftest.py` 里的 fixture |
| 测试目录 | `test/test_*.py` 按主题，子目录按子系统 | `tests/` 的子目录对应 `vllm/` 子系统 |
| commit 形态 | 正文 = PR 描述 + `Fixes #` + `Pull Request resolved:` + `Approved by:` | 标题 `[Tag] ... (#N)`；正文只有 `Signed-off-by`、`Co-authored-by` |

Table: 读代码各环节的 PyTorch 与 vLLM 对照

第九章两份样例里已经列出常用文件。样例没写到、本文用到的还有这些：

| 路径 | 内容 |
|---|---|
| pytorch `aten/src/ATen/native/DispatchStub.h` | `DECLARE_DISPATCH`、`DEFINE_DISPATCH`、`REGISTER_DISPATCH` 三个宏 |
| pytorch `torch/headeronly/core/Dispatch.h` | "not implemented for" 这句报错拼接的地方 |
| pytorch `aten/src/ATen/native/ufunc/add.h` | `torch.add` 的标量公式 |
| pytorch `torchgen/model.py` | `NativeFunction`，yaml 一条记录的内存表示 |
| pytorch `torch/testing/_internal/` | `common_utils.py`、`common_device_type.py`、`common_methods_invocations.py` |
| vllm `vllm/v1/engine/utils.py` | `launch_core_engines()`；创建引擎进程的 `context.Process(...)` |
| vllm `vllm/v1/engine/__init__.py` | `EngineCoreRequestType`，两个进程之间的消息类型 |
| vllm `tests/v1/core/test_kv_cache_planning.py` | `test_get_kv_cache_configs_pp_sharding` |

Table: 样例之外用到的源码位置

## 十一、自测

1. 报错 `RuntimeError: expected scalar type Float but found Half`，在 PyTorch 源码里怎样找到抛出点？为什么整句搜不到？

   <details markdown="1"><summary>答案</summary>

   `Float` 和 `Half` 是运行时填进去的类型名，要去掉，只搜固定文字：`rg -F 'expected scalar type' aten c10`。通用的抛出点在 `aten/src/ATen/templates/TensorMethods.cpp` 的 `check_type()`，它是模板文件，构建时生成对应的 `.cpp`。到了这里只知道类型检查没过，是哪个算子触发的，要看 traceback。

   </details>

2. `torch.add` 的 Python 函数体在源码树里为什么找不到？它的计算公式写在哪？

   <details markdown="1"><summary>答案</summary>

   Python 绑定由 `tools/autograd/gen_python_functions.py` 按 yaml 生成，构建前不存在。查 yaml：`add.out` 写的是 `ufunc_inner_loop: Generic: add`，公式在 `aten/src/ATen/native/ufunc/add.h`，就是 `self + alpha * other`；外面的循环由 `torchgen` 生成。

   </details>

3. vLLM 里 `torch.ops._C.rms_norm` 的 kernel 在哪？为什么 `rg "def rms_norm"` 找不到？

   <details markdown="1"><summary>答案</summary>

   它由扩展模块 `_C_stable_libtorch.abi3.so` 在加载时注册，`rg "def rms_norm"` 只能找到 Python 包装。去 `csrc/torch_bindings.cpp` 找 `ops.def("rms_norm(...)")`，实现在 `csrc/layernorm_kernels.cu`，CPU 版在 `csrc/cpu/layernorm.cpp`。

   </details>

4. CI 报 `TestBinaryUfuncsDeviceCUDA.test_logaddexp_cuda_complex128` 失败，在源码里搜什么？想知道 `logaddexp` 在 CUDA 上支持哪些 dtype，看哪里？

   <details markdown="1"><summary>答案</summary>

   去掉设备和 dtype 后缀，搜 `class TestBinaryUfuncsDevice` 和 `def test_logaddexp`。支持的 dtype 看 `torch/testing/_internal/common_methods_invocations.py` 里 `logaddexp` 那条 OpInfo 的 `dtypesIfCUDA`。

   </details>

5. vLLM 日志最后一行是 `Engine core initialization failed. See root cause above.`，为什么不该搜这一句？该搜什么？

   <details markdown="1"><summary>答案</summary>

   这句由 API server 进程抛出，只是转告引擎进程没起来，所有启动失败都会有它。往上找行首是 `EngineCore` 的 traceback，取最后一行里的固定文字去搜。

   </details>

6. 一个修复 2026-02-10 合入 vLLM 的 main，v0.16.0 在 2026-02-25 发布。能断定 v0.16.0 包含它吗？怎样查？

   <details markdown="1"><summary>答案</summary>

   不能。发布分支可能在合入之前就切出去了，#33698 就是这样，第一个包含它的正式版本是 v0.17.0。在完整克隆里跑 `git tag --contains <sha> | grep '^v' | sort -V | head -3`。

   </details>

[^q0]: **能**，前提是报错里有可以搜的固定文字，或者知道是从哪个 API、哪条命令触发的。引言的案例，一条 `rg 'logaddexp_cuda'` 就到了 `LogAddExpKernel.cu` 的 `logaddexp_kernel_cuda()`；vLLM #32105 的启动报错，一条 `rg -F 'To serve at least one request'` 就到了 `kv_cache_planning.py` 的 `_check_enough_kv_cache_memory()`。其余时间花在确认上：问题还在不在、该有什么行为、为什么这样写。时间表是建议的分配，不是实测。详见[第八章](#八两小时定位流程)。
[^q1]: 靠一套固定的检索流程：先看 issue 状态、搜已有的 PR，在最新版复现（[第八章](#八两小时定位流程)）；再搜报错里的固定文字，搜不到就从名字出发找登记表，PyTorch 是 `native_functions.yaml`，vLLM 是 `pyproject.toml` 与 `csrc/torch_bindings.cpp`（[第三章](#三找到入口点)）；遇到生成的代码，回到 yaml 或模板（[第四章](#四生成代码与找不到定义)）；最后用测试确认行为（[第六章](#六用测试当文档)），用历史确认原因（[第七章](#七读历史)）。全程不需要先构建。
