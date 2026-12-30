---
layout: post
series: operator-development
title: "算子开发（03）：算子接入——把 kernel 接进 PyTorch 和 vLLM"
subtitle: "Integrating an Operator: Registering a Kernel with PyTorch, Dispatching It in vLLM, Testing and Shipping"
date: 2026-09-04 12:00:00 +0800
tags: [Operator, Kernel, PyTorch, vLLM, Architecture, AI-Infra]
catalog: true
---

> **说明**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期），PyTorch 基于 v2.14.0。vLLM IR 在 v0.35.0 里仍在使用，但上游已标为弃用，本文只讲它的思想。

[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)写出了几个 kernel，也算清了什么时候该用哪一个。这一篇接着往下做：kernel 写好了，怎样让模型代码用上它，怎样证明它没算错，怎样送到用户的机器上。

例子换成 SwiGLU 的激活 `SiluAndMul`。它的接法最完整、中间没有多余的层：一个手写的 CUDA kernel，注册成一个 PyTorch 算子，再由 vLLM 的一个层按平台调到它。Llama 解码层的 MLP 里，模型代码只有这一行：

```python title="vllm/model_executor/models/llama.py：LlamaMLP 里用到激活的两处（v0.35.0，节选）"
self.act_fn = SiluAndMul()                                   # __init__
x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)    # forward
```

`down_proj` 没有量化时，第二行就是 `self.act_fn(x)`。从这一行到 GPU 上的 kernel，中间要接好几处。核心问题是：

> **一个写好的 kernel，怎样让 Python 调到它？什么情况下必须注册成 PyTorch 算子？[^q0] `torch.ops._C.silu_and_mul` 这个名字背后是哪几样东西，各写在哪个文件里？[^q1] 同一行 `self.act_fn(x)`，在 CUDA、ROCm、CPU 上各走到哪个方法，是什么时候定下来的？[^q2] 一个新实现用什么证据证明它没算错？[^q3]**

## 一、总览

本文按一个 kernel 接入时的先后来讲：先让 PyTorch 认识它，再让 vLLM 按平台用上它，然后证明它对、打包发出去。前面这些对每个算子都一样，最后一章讲别的算子在这个基础上还要多交什么。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一个写好的 kernel 怎样被 PyTorch 认识、被 vLLM 用上、验收并交付
flowchart TB
    subgraph G1["让 PyTorch 认识它（第二、三章）"]
        direction TB
        C2["<b>Python 怎样调到一个 kernel（第二章）</b><br/>• 三种入口：注册成算子、直接调函数、import 外部库<br/>• 什么情况下才需要注册"]
        C3["<b>注册成 PyTorch 算子（第三章）</b><br/>• schema：调用者分配输出<br/>• Dispatcher：把 kernel 挂到 CUDA 键<br/>• Fake 实现：编译时只推形状<br/>• 三种入口在编译图里的样子"]
        C2 -- "要进编译图、要按设备分发，就得注册" --> C3
    end
    subgraph G2["让 vLLM 用上它（第四、五章）"]
        direction TB
        C4["<b>接进 vLLM：CustomOp（第四章）</b><br/>• 两张注册表里装着什么<br/>• 构造时选定 forward_* 方法<br/>• SiluAndMul 与 RMSNorm 的方法对照"]
        C5["<b>由什么开关选到哪种实现（第五章）</b><br/>• 几个开关起作用的先后<br/>• 开编译与不开编译时的默认值"]
        C4 -- "构造时按什么选" --> C5
    end
    subgraph G3["证明它对，再发出去（第六、七章）"]
        direction TB
        C6["<b>测试与验收（第六章）</b><br/>• 模型层比对与 opcheck<br/>• 每个实现按容忍度和参考实现比<br/>• 每类检查挡哪种错"]
        C7["<b>交付（第七章）</b><br/>• .so 与 wheel：构建、加载<br/>• stable ABI：PyTorch 升级后不用重编"]
        C6 -- "对了，才打包" --> C7
    end
    C8["<b>别的算子多交什么（第八章）</b><br/>• 绑了权重布局、KV cache、通信或反向，各加哪几项<br/>• 缺一样，会在什么时候暴露"]
    C3 -- "PyTorch 能调了，模型代码怎样按平台调到它" --> C4
    C5 -- "同一层背后有几个实现，要证明能互换" --> C6
    C7 -- "换一个算子，清单要加哪几项" --> C8
    classDef b fill:#fff3e0,stroke:#b45309
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef d fill:#f5f5f5,stroke:#616161
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 b
    class C4,C5 a
    class C6,C7 d
    class C8 c
```

**说明**：

- **[Python 怎样调到一个 kernel（第二章）](#二python-怎样调到一个-kernel)**：kernel 用什么写，决定了入口长什么样。C++ 写的要注册，Triton 写的可以直接调，库里的 import 就行；
- **[注册成 PyTorch 算子（第三章）](#三注册成-pytorch-算子)**：把 `silu_and_mul` 的注册逐项走一遍。这些是 PyTorch 的规矩，与用哪个推理引擎无关；
- **[接进 vLLM：`CustomOp`（第四章）](#四接进-vllmcustomop)**：同一份模型代码要跑在多种硬件上，`CustomOp` 负责按平台选方法；
- **[由什么开关选到哪种实现（第五章）](#五由什么开关选到哪种实现)**：几个开关各在哪一步起作用，开编译与不开编译时默认值怎样变；
- **[测试与验收（第六章）](#六测试与验收)**：几种实现要能互换，就得有同一把尺子；
- **[交付（第七章）](#七交付sowheel-与-stable-abi)**：编好的代码怎样装到没有编译器的机器上；
- **[别的算子多交什么（第八章）](#八别的算子多交什么)**：低比特线性层、attention、MoE 等在这份清单上各加哪几项，以及缺一项会在什么时候暴露。

| 章节 | 标题 | 内容 |
|---|---|---|
| 二 | Python 怎样调到一个 kernel | 三种入口；什么情况下才需要注册 |
| 三 | 注册成 PyTorch 算子 | 一个算子要交的六样；schema；Dispatcher；Fake 实现；三种入口在编译图里的样子 |
| 四 | 接进 vLLM：`CustomOp` | 为什么要有这一层；注册、构造、调用三步；`SiluAndMul` 与 `RMSNorm` 的方法；已弃用的 vLLM IR |
| 五 | 由什么开关选到哪种实现 | 开关起作用的先后；开编译与不开编译时的默认值 |
| 六 | 测试与验收 | 模型层比对与 `opcheck`；每个实现与参考实现比；每类检查挡哪种错 |
| 七 | 交付：`.so`、wheel 与 stable ABI | 构建与加载；为什么 PyTorch 升级后不用重编 |
| 八 | 别的算子多交什么 | 各类算子的加项；缺一样会怎样 |

表：本文的章节安排

## 二、Python 怎样调到一个 kernel

模型代码是 Python 写的，kernel 写好之后要有一个 Python 里能调用的入口。入口怎么做，看 kernel 是用什么写的。

### 1. 三种入口

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：三种 kernel 从 Python 调到 GPU 各经过什么
flowchart LR
    subgraph A["① 注册成 PyTorch 算子"]
        direction TB
        A1["<b>torch.ops._C.silu_and_mul(out, x)</b>"]
        A2["<b>PyTorch 的 Dispatcher</b><br/>• 转换参数<br/>• 按张量所在设备找函数"]
        A3["<b>C++ 函数</b><br/>• 启动 CUDA kernel"]
        A1 --> A2 --> A3
    end
    subgraph B["② 直接调 Python 函数"]
        direction TB
        B1["<b>kernel#91;grid#93;(out, x, …)</b><br/>• kernel 本身就是 Python 对象"]
        B2["<b>Triton 运行时</b><br/>• 第一次调用时编译成机器码<br/>• 启动 kernel"]
        B1 --> B2
    end
    subgraph C["③ import 外部库"]
        direction TB
        C1["<b>flashinfer 里的 wrapper.run(…)</b>"]
        C2["<b>库自己的 Python 绑定</b><br/>• 启动库里编好的 kernel"]
        C1 --> C2
    end
    A ~~~ B ~~~ C
```

| 入口 | Python 里的样子 | 适用的 kernel | vLLM v0.35.0 里的例子 |
|---|---|---|---|
| ① 注册成 PyTorch 算子 | `torch.ops.<命名空间>.<名字>(…)` | C++ / CUDA / CUTLASS 写的，编在扩展库里 | `csrc/torch_bindings.cpp` 里登记 `silu_and_mul`<br/>`SiluAndMul.forward_cuda` 里调用 `torch.ops._C.silu_and_mul(out, x)` |
| ② 直接调 Python 函数 | `kernel[grid](…)`，或包着它的一个普通函数 | Triton 这类 Python DSL 写的：kernel 本身就是一个 Python 对象 | `vllm/model_executor/layers/activation.py` 里 `@triton.jit` 的 `_swiglustep_and_mul_kernel`<br/>`SwigluStepAndMul.forward_cuda` 调 `swiglustep_and_mul_triton(out, x, self.limit)`，后者调 `_swiglustep_and_mul_kernel[grid](…)` |
| ③ import 外部库的 Python 包 | `from flashinfer import …`，再调它的函数或对象 | 库里现成的 kernel，库自己做好了 Python 绑定 | `vllm/v1/attention/backends/flashinfer.py` 开头 `from flashinfer import (BatchDecodeWithPagedKVCacheWrapper, …)`<br/>`FlashInferImpl.forward` 里调 `decode_wrapper.run(…)` |

Table: 手写的 kernel 让 Python 调到的三种入口（vLLM v0.35.0）

**说明**：

- **①** 要写的东西最多，由 PyTorch 负责转换参数、按设备找函数，第三章逐项讲；
- **②** 不经过任何注册：`@triton.jit` 修饰过的函数是一个 Python 对象，`kernel[grid](参数…)` 这一句就是启动它，`grid` 说明开多少个线程块。Triton 在第一次调用时把它编译成 GPU 机器码；
- **③** 的入口由库提供。FlashInfer 的 attention 是一组 wrapper 对象，分两步调：`plan` 在每步构建元数据时调（`FlashInferMetadataBuilder.build`），`run` 在各层的前向里调；
- 同一个引擎里三种入口并存：vLLM 里 CUDA C++ 和 CUTLASS 写的 kernel 走 ①，Triton 走 ②，FlashInfer 走 ③。

### 2. 什么情况下才需要注册成 PyTorch 算子

① 要写 schema、挂到设备上的那一行、给编译器用的 Fake 实现，还有 `.so` 的构建和加载。只有下面两种情况需要它：

1. **kernel 是 C++ / CUDA 写的**。编译好的 C++ 函数 Python 调不到，要有人把 Python 的张量参数转成 C++ 的、按张量所在的设备找到对应的函数。注册成 PyTorch 算子后，这两件事由 PyTorch 的 Dispatcher 做；
2. **要让它带着 schema 出现在 `torch.compile` 的图里**。编译器追踪模型时要知道一次调用改写了哪些参数、输出是什么形状和类型；pass 要在图里按名字认出它，才能匹配、替换。这两样都要求它是一个登记过的算子：改写谁写在 schema 里，形状由 Fake 实现给出。

Triton 写的 kernel 和库里的函数在不开编译时直接调就行，不必注册。

`silu_and_mul` 是 CUDA C++ 写的，属于第一种。下一章把它的注册逐项走一遍。

## 三、注册成 PyTorch 算子

### 1. 一个算子要交的六样

一个算子接进推理引擎，要交六样东西。先把它们列全，后面各章逐样讲：

| 部分 | 回答的问题 | `SiluAndMul` 里是什么 | 写在哪 | 在哪讲 |
|---|---|---|---|---|
| 契约 | 参数和返回值是什么，哪些参数会被改写；什么输出算对 | schema：`silu_and_mul(Tensor! result, Tensor input) -> ()`<br/>参考实现：`forward_native` 里的两行原语 | `csrc/torch_bindings.cpp`<br/>`layers/activation.py` | 本章第 2 节 |
| 实现 | 张量在某种设备上时，调用哪个函数 | `CUDA` 键上的 C++ 函数 `silu_and_mul`，由它启动 `act_and_mul_kernel` | `csrc/activation_kernels.cu`<br/>`csrc/torch_bindings.cpp` | 本章第 3、4 节 |
| 与编译器的接口 | 编译时不算数值，输出是什么形状和类型 | 没有单独写 Fake 实现：它只改写参数、没有返回值，PyTorch 自动处理 | — | 本章第 5、6 节 |
| 选择 | 有几种实现时用哪个 | `CustomOp` 的子类 `SiluAndMul`，每个平台一个 `forward_*` 方法 | `layers/activation.py` | 第四、五章 |
| 测试 | 怎样证明它算对了、登记得对 | 与参考实现比对<br/>`opcheck` | `tests/kernels/core/test_activation.py` | 第六章 |
| 交付 | 编好的代码怎样到达用户的机器 | `_C_stable_libtorch` 扩展，打进 wheel | `CMakeLists.txt` | 第七章 |

表：一个算子要交的六样东西（以 vLLM v0.35.0 的 SiluAndMul 为例，layers/ 指 vllm/model_executor/layers/）

除了「选择」，另外五样都是 PyTorch 定的规矩，换一个引擎照样要交。本章讲前三样。

一次调用从 Python 走到 GPU，经过三层：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：调用 torch.ops._C.silu_and_mul 时从 Python 到 GPU 经过的三层
flowchart TB
    P["<b>Python 里的调用</b><br/>• out = torch.empty(#91;4, 14336#93;)：先分配好输出<br/>• torch.ops._C.silu_and_mul(out, x)"]
    D["<b>PyTorch Dispatcher</b><br/>• 按 schema 解析参数<br/>• 按张量的 DispatchKey 查表，落到 CUDA 那一格"]
    C["<b>C++ 函数 silu_and_mul</b><br/>• 在 activation_kernels.cu<br/>• 按形状算启动参数：4 行就是 4 个线程块"]
    K["<b>CUDA kernel act_and_mul_kernel</b><br/>• 一个线程块处理一行<br/>• 结果写进 out"]
    P --> D
    D -- "CUDA 格里的函数" --> C
    C -- "启动 kernel，网格大小 = 行数" --> K
```

**说明**：

- Python 这一侧找不到 `_C.silu_and_mul` 的定义，它是 `.so` 被加载时登记进 Dispatcher 的（[第七章](#七交付sowheel-与-stable-abi)）；
- Dispatcher 和 kernel 之间隔着一个普通的 C++ 函数：它按输入的形状和数据类型算出启动参数，再启动 kernel。kernel 里面怎样把一行分给线程，见《无状态小算子——RMSNorm、激活与 RoPE》的[「激活的几种实现」](/stateless-operators-rmsnorm-activation-and-rope.html#6-激活的几种实现)。

### 2. schema：调用者分配输出

#### 2.1 schema 里写了什么

PyTorch 的 **schema** 是一种描述算子签名的小语言，写成一行字符串。`silu_and_mul` 的是：

```text
silu_and_mul(Tensor! result, Tensor input) -> ()
```

- `Tensor! result`：类型后面的 `!` 表示这个参数会被原地写入；
- `Tensor input`：不带标记，只读；
- `-> ()`：没有返回值。结果写进第一个参数 `result`，调用者要先把它分配好。

参数多一些的算子还会用到别的写法。下图是 `_C::rms_norm` 的 schema，每一段下面是它的含义：`Tensor? weight` 的 `?` 表示可以传 `None`，`float epsilon` 是一个普通的数。

![_C::rms_norm 的 schema 逐段含义](/img/in-post/stateless-operators-rmsnorm-activation-and-rope-schema-parts.svg)

有三处要读这一行字符串：

- **Dispatcher** 按它解析参数：第几个参数是张量、哪些可以为空、默认值是多少；
- **编译时推输出**（本章第 5 节）按它知道输出有几个、是不是张量；
- **编译器**按 `!` 判断哪些输入会被改写。改写了输入的节点不能随意重排或删掉。

#### 2.2 输出由谁分配

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：调用者分配输出与函数式两种 schema 下，输出缓冲区由谁分配
flowchart LR
    subgraph CA["调用者分配：_C::silu_and_mul"]
        direction TB
        CA1["<b>调用者</b><br/>• out = torch.empty(…)：分配 112 KiB<br/>• 把 out 连同 x 传进去"]
        CA2["<b>算子</b><br/>• 结果写进 out<br/>• 不返回任何东西"]
        CA3["<b>调用之后</b><br/>• 结果在调用者分配的 out 里"]
        CA1 -- "silu_and_mul(out, x)" --> CA2
        CA2 --> CA3
    end
    subgraph FN["函数式：算子自己分配输出"]
        direction TB
        FN1["<b>调用者</b><br/>• 只传 x"]
        FN2["<b>算子</b><br/>• 自己分配 112 KiB 的输出<br/>• 结果写进去并返回"]
        FN3["<b>调用之后</b><br/>• 结果在返回的新张量里<br/>• 没有任何输入被改写"]
        FN1 -- "y = silu_and_mul(x)" --> FN2
        FN2 --> FN3
    end
    CA ~~~ FN
```

**说明**：图里的 112 KiB 是 Llama 3 8B 一步 decode、4 个 token 时的输出，形状 `[4, 14336]`、bf16。

- **左边：调用者分配**。手写 kernel 常见的写法是 `Tensor! result` 加 `-> ()`，调用者能决定输出放在哪。它可以复用一块已有的内存，也可以让输出落在 [CUDA Graph](# "tip: CUDA 的一种执行方式：先把一串 kernel 启动连同它们读写的显存地址录下来，之后整串一次重放，省掉逐个启动的 CPU 开销。代价是重放时地址不能变，输入输出都要放在录制时的那几块显存里。vLLM 的 decode 默认用它。") 录制时固定下来的地址上；
- **右边：函数式**。算子自己分配输出并返回，不改任何输入，schema 写成 `(Tensor input) -> Tensor`。好处是编译器看得懂：输入不会被改，输出是新的，节点之间只有数据依赖。第四章第 4 节的 `ir.ops.rms_norm` 用的就是函数式写法。

### 3. Dispatcher：按设备找到函数

**Dispatcher** 是 PyTorch 里负责「一个算子调用该交给哪个函数」的部件。它维护一张大表：每个 PyTorch 算子占一行，每一列是一个 **DispatchKey**，每个格子里最多放一个函数。DispatchKey 是一组名字（枚举值，见 `c10/core/DispatchKey.h`），描述「张量是什么样的」：在 CPU 上、在 CUDA 上、需不需要记录求导信息。

#### 3.1 一次调用怎样查表

![一次 silu_and_mul 调用怎样在 Dispatcher 的表里查到 C++ 函数](/img/in-post/operator-integration-pytorch-and-vllm-dispatch-row.svg)

**说明**：

1. **认键**：`x` 在 `cuda:0` 上，身上带着 `CUDA` 这个键；
2. **找格子**：行是 `_C::silu_and_mul`，列是 `CUDA`；
3. **执行**：取出格子里的 C++ 函数 `silu_and_mul`，把参数交给它。

`x` 换成 CPU 张量，查到的是 `CPU` 那一格。装的是 CUDA 版的 vLLM 时，这一格没人填，直接报错。

`AutogradCUDA` 这一格也空着，对推理没有影响：vLLM 的 `execute_model` 带着 `@torch.inference_mode()` 装饰器，前向里产生的张量都不带求导相关的键，Dispatcher 直接落到后端那一格。

#### 3.2 列有哪几类

- **后端键**：`CPU`、`CUDA`、`XPU`、`Meta`（只推形状、不算数值）等。格里是真正干活的函数，通常就是启动 kernel；
- **功能键**：`AutogradCUDA` 等。格里的函数不算结果，只做一件附加的事（比如记录反向要用的信息），做完把调用转给下一个键；
- **别名键**：`CompositeExplicitAutograd`、`CompositeImplicitAutograd`。它们在表里没有自己的列，是注册时的简写：往别名键上注册一个函数，PyTorch 把它填进一组列里还空着的格子。`_C::silu_and_mul` 没有用它，所以上图里那几格是空的。

#### 3.3 Dispatcher 不管什么

本文后面要用到它的两个性质：

- **按身份选，不按策略选**：键描述的是「这是什么张量」，不描述「这次用哪个 kernel 更快」；
- **一个格子只放一个函数**，后注册的覆盖先注册的，没有「排第几」。同一块 GPU 上有几个实现可选时，它帮不上忙，要由上面的一层来选（第四章）。

键的优先级顺序、功能键怎样把调用转给下一个键、别名键展开到哪些列，在[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)的[「按优先级选 Key，查表」](/pytorch-dispatcher-and-operator-system.html#3-按优先级选-key查表)、[「功能 Key 与再次分发」](/pytorch-dispatcher-and-operator-system.html#4-功能-key-与再次分发)和[「别名 Key 怎样展开成格子」](/pytorch-dispatcher-and-operator-system.html#5-别名-key-怎样展开成格子)三节。

### 4. 把 kernel 挂到 CUDA 键上

上图下方的两个块，在源码里是这样写的：

```cpp title="csrc/torch_bindings.cpp：_C::silu_and_mul 的注册（v0.35.0，节选）"
// Register ops with STABLE_TORCH_LIBRARY for libtorch stable ABI compatibility.
// Note: We register under namespace "_C" so ops are accessible as
// torch.ops._C.<op_name> for compatibility with existing code.
STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ...
  // !ref def
  ops.def("silu_and_mul(Tensor! result, Tensor input) -> ()");
  ...
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  ...
  // !ref impl
  ops.impl("silu_and_mul", TORCH_BOX(&silu_and_mul));
  ...
}
```

**说明**：

- `FRAGMENT` 块[登记 schema](#def)，表里从此有了这一行；`IMPL(_C, CUDA, ...)` 块把 C++ 函数[填进 `CUDA` 这一格](#impl)。两个块都在 `.so` 被加载时执行；
- 命名空间 `_C` 是宏的第一个参数，所以 Python 里写作 `torch.ops._C.silu_and_mul`；
- 宏的名字是 `STABLE_TORCH_LIBRARY`，不是常见的 `TORCH_LIBRARY`：它只用 PyTorch 头文件 `torch/csrc/stable/` 下的稳定接口，`TORCH_BOX` 把普通 C++ 函数包装成稳定接口要求的形式。为什么要用稳定接口，见[第七章第 2 节](#2-stable-abipytorch-升级后不用重编)。

C++ 函数本身在 `csrc/activation_kernels.cu`，参数和 schema 一一对应：

```cpp title="csrc/activation_kernels.cu：silu_and_mul（v0.35.0）"
void silu_and_mul(torch::stable::Tensor& out,    // [..., d]
                  torch::stable::Tensor& input)  // [..., 2 * d]
{
  LAUNCH_ACTIVATION_GATE_KERNEL(vllm::silu_kernel, vllm::packed_silu_kernel,
                                true, false, 0.0f, 1.0f, 0.0f);
}
```

`LAUNCH_ACTIVATION_GATE_KERNEL` 是一个宏，几个「激活 + 门控」的算子共用。它做三件事：

1. 从形状算出 `d` 和 token 数。token 数是 0 就直接返回；
2. 算启动参数：一行一个线程块，decode 这一步 4 行就是 4 个；`d` 能被向量宽度整除时，每个线程一次读写 128 位，也就是 8 个 bf16；
3. 按数据类型选模板实例，启动 `act_and_mul_kernel`。

> [!NOTE] 别的算子在这一步多检查什么
> `silu_and_mul` 直接按连续内存取址，不检查输入的步长。`rms_norm` 的 C++ 函数多一步：最后一维不连续时先复制一份连续的，行与行之间的距离从步长里取。写自己的 kernel 时，要么像它这样处理，要么在调用前保证输入连续，否则会读错位置而不报错。见[「步长与连续」](/stateless-operators-rmsnorm-activation-and-rope.html#2-rmsnorm-的-cuda-kernel-vllm_c一行交给一个线程块)。

### 5. Fake 实现：编译时只推形状

#### 5.1 FakeTensor 是什么

`torch.compile` 追踪模型时，张量都是 Fake 张量（FakeTensor）：只有形状、数据类型、设备和步长，没有数据。遇到一个算子，追踪器不能真的启动 kernel，要调用这个算子的 **Fake 实现**，拿到一个同样是 Fake 的输出，再继续往下追。

| | 运行时的真张量 | 编译期的 FakeTensor |
|---|---|---|
| 形状、数据类型、设备、步长 | 有 | 有，与真张量相同 |
| 数据 | HBM 上 224 KiB | 没有 |
| 遇到 `_C::silu_and_mul` 时 | 启动 CUDA kernel，写入 `result` | 不运行 kernel，直接返回 `None`；`result` 的元数据已经给定 |

表：真张量与 FakeTensor 遇到同一个算子时的区别（[4, 28672] bf16 的 x）

> [!NOTE] 形状里可以带符号
> 把某一维标成动态时，FakeTensor 的这一维记成一个符号。vLLM 编译模型时调的是 `torch.compile(..., dynamic=False)`，只把 token 数这一维用 `mark_dynamic` / `mark_unbacked` 单独标出来（`vllm/compilation/decorators.py`）：token 数记成符号 `s0`，`x` 的形状是 `[s0, 28672]`，同一份编译结果对 4 行、8 行、256 行都能用，不必每个 batch 大小各编一次。Fake 实现推出的输出形状也带着 `s0`。符号形状怎样建立、什么时候会被特化成具体的数，见[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#3-dynamic-shape不为每个-shape-重编)。

#### 5.2 什么算子要自己写 Fake 实现

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：追踪时遇到两种自定义算子：只改写参数的走空操作，返回新张量的要有 Fake 实现
flowchart LR
    subgraph L["只改写参数、没有返回值：_C::silu_and_mul"]
        direction TB
        L1["<b>追踪时调用</b><br/>• silu_and_mul(result, x)<br/>• result 是 FakeTensor #91;4, 14336#93;，x 是 #91;4, 28672#93;"]
        L2["<b>can_generate_trivial_fake_impl</b><br/>• 不是 PyTorch 内置算子<br/>• schema 里有带 ! 的参数<br/>• 没有返回值"]
        L3["<b>直接返回 None</b><br/>• 不跑 kernel<br/>• result 的元数据调用前就定了，追踪继续"]
        L1 --> L2
        L2 -- "三条都成立" --> L3
    end
    subgraph R["返回新张量：-> Tensor，只挂了后端键"]
        direction TB
        R1["<b>追踪时调用</b><br/>• y = silu_and_mul(x)<br/>• y 的形状、类型要有人推出来"]
        R2{"登记了 Fake 实现吗"}
        R3["<b>register_fake 登记的函数</b><br/>• 返回 FakeTensor #91;4, 14336#93; bf16<br/>• 追踪继续"]
        R4["<b>UnsupportedOperatorException</b><br/>• opcheck 的 test_faketensor 同样失败"]
        R1 --> R2
        R2 -- "是" --> R3
        R2 -- "否" --> R4
    end
    L ~~~ R
```

**说明**：

- **左边不用写**：它只改写 `result` 的数据，不改形状、类型等元数据，也没有返回值。PyTorch 2.14.0 的 `can_generate_trivial_fake_impl` 按图里的三条识别这类算子（按命名惯例认出的 `out=` 和原地版本，更早就直接放行），FakeTensor 遇到它直接返回 `None`；
- **右边必须写**：输出的形状和类型没人给定，要有一个 Fake 实现把它推出来，通常用 `torch.library.register_fake` 登记。

在 macOS arm64、PyTorch 2.14.0 CPU 上，用 `rms_norm` 的签名把两边各试了一次：

- **左边**：用同样的 `Tensor! result`、`-> ()` 签名注册一个写入 RMSNorm 输出的 CPU 实现，不注册 Fake。`FakeTensorMode` 下调用返回 `None`，`torch.compile(backend="aot_eager", fullgraph=True, dynamic=True)` 的结果和参考实现一致，`opcheck` 的四项（第六章第 1 节）都返回 `SUCCESS`；
- **右边**：把它改成返回张量、仍只注册 CPU 实现，Fake 调用和 `test_faketensor` 都报 `UnsupportedOperatorException`。用能处理 Fake 张量的 PyTorch 原语写成复合实现，则可以借用那些原语的 Fake 支持，不必单独登记。

### 6. 三种入口在编译图里的样子

第二章的另外两种入口也会遇到编译器：一个 Python 函数想作为一个节点进编译图，同样要登记成 PyTorch 算子，只是登记这一步在 Python 里做，不用写 C++。v0.35.0 里能看到三种做法：

| 做法 | 例子 | 编译器看到什么 |
|---|---|---|
| 把调库的 Python 函数登记成自定义算子 | `vllm/compilation/passes/fusion/rms_quant_fusion.py`：`direct_register_custom_op(op_name="flashinfer_fused_add_rms_norm_nvfp4_quant", …, mutates_args=[…], fake_impl=…)`，函数体里调 FlashInfer 的 `add_rmsnorm_fp4quant` | 一个不透明的节点 `torch.ops.vllm.flashinfer_fused_add_rms_norm_nvfp4_quant`：知道它改写哪三个参数、输出什么形状，看不到里面 |
| 把整段调用包进一个大的自定义算子 | `vllm/model_executor/layers/attention/attention.py`：整个 attention 的前向登记成 `unified_attention_with_output`，`mutates_args=["output", "output_block_scale"]`。CUDA 平台的 `opaque_attention_op()` 返回真，模型层调的是 `torch.ops.vllm.unified_attention_with_output(…)` | 一个不透明的节点。后端是 FlashAttention、FlashInfer 还是 Triton，都在这个算子的函数体里，编译器看不到；开编译时 vLLM 默认还在这个算子处把图切开（`splitting_ops`） |
| 用 `torch.library.triton_op` 登记 Triton kernel | `vllm/kernels/triton/activation.py`：`@triton_op("vllm::gelu_and_mul_sparse_triton", mutates_args=())`，函数体里用 `wrap_triton(_gelu_and_mul_sparse_kernel)[grid](…)` 启动 kernel | 一个算子节点，而且实现对编译器可见：PyTorch v2.14.0 的文档写明，`custom_op` 登记的算子 `torch.compile` 不会追踪进去，`triton_op` 让实现对它可见 |

Table: Python 函数进编译图的三种做法（vLLM v0.35.0）

**说明**：

- `direct_register_custom_op` 是 vLLM 自己的登记函数（`vllm/utils/torch_utils.py`）：从 Python 函数的类型注解推出 schema，把函数挂到当前平台的 DispatchKey 上，再登记 Fake 实现。`vllm/` 下有 91 个文件、212 处直接调用它；
- 第一种和注册 C++ 算子交的东西一样（schema、挂到设备上、Fake 实现），区别只在 kernel 不是自己写的。所以调外部库时要写的「薄封装」，在开编译的引擎里通常就包含这一步；
- `SwigluStepAndMul` 那个直接调用的 Triton kernel 没有登记成算子。开编译时 `custom_ops` 默认是 `none`，这个层走 `forward_native` 的原语，交给 Inductor 生成 kernel，手写的 Triton kernel 不进图。

## 四、接进 vLLM：`CustomOp`

`torch.ops._C.silu_and_mul` 在 H100 上已经能用了，但模型代码并不直接调它。`llama.py` 里的 `self.act_fn` 是一个 `SiluAndMul` 层，`SiluAndMul` 是 **`CustomOp`** 的子类。`CustomOp` 是 vLLM 放在模型层和 PyTorch 算子之间的一层，按平台分方法。这一层是 vLLM 自己的做法，别的引擎各有各的写法。

### 1. 为什么要有 `CustomOp`

vLLM 的模型代码只有一份：`llama.py` 在 H100、AMD 的 MI300、x86 CPU、TPU 上是同一个文件。各种硬件手里的 kernel 却不一样。同一句 `self.act_fn(x)`，在 v0.35.0 里落到这些地方：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一行模型代码、同一个 SiluAndMul 层，在不同平台和配置下落到不同的实现（vLLM v0.35.0）
flowchart LR
    M["<b>llama.py 里的一次调用</b><br/>• self.act_fn(x)，由 maybe_fused_act_quant 转调<br/>• 所有硬件共用这一份代码"]
    L["<b>SiluAndMul（CustomOp 的子类）</b><br/>• 构造时按配置和平台选一个方法"]
    P1["<b>H100、MI300、Intel GPU</b><br/>• forward_cuda（ROCm、XPU 的方法转调它）<br/>• torch.ops._C.silu_and_mul，手写 kernel"]
    P2["<b>x86 CPU</b><br/>• forward_cpu<br/>• 转调 forward_native：PyTorch 原语"]
    P3["<b>TPU</b><br/>• forward_tpu，用基类的默认<br/>• 转调 forward_native：PyTorch 原语"]
    P4["<b>外部平台插件</b><br/>• forward_oot，或用 register_oot 把整个类换掉<br/>• 插件自己的 kernel"]
    P5["<b>任何平台，开编译时（vLLM 默认）</b><br/>• custom_ops 默认 none，不启用<br/>• forward_native，交给 Inductor 融合"]
    M --> L
    L -- "启用，按平台" --> P1
    L -- "启用，按平台" --> P2
    L -- "启用，按平台" --> P3
    L -- "启用，按平台" --> P4
    L -- "不启用" --> P5
```

**说明**：`CustomOp` 存在，是为了下面三件事：

- **一份模型代码跑在多种硬件上，平台判断只写一处**：`torch.ops._C.silu_and_mul` 只在 CUDA、ROCm、XPU 和 CPU 的构建里有，TPU 上调它直接报错。没有 `CustomOp`，每个层、每个模型文件都要自己写一串「是哪个平台」的 `if`。`CustomOp` 把这串判断收进基类的一个函数（`dispatch_forward`），层只管写 `forward_cuda`、`forward_cpu` 这些方法，没写的方法由基类兜底：ROCm 默认用 `forward_cuda`，CPU、XPU、TPU、外部平台默认用 `forward_native`；
- **每个层都带一份 PyTorch 原语写的 `forward_native`**：没有 kernel 的平台用它；开编译时也故意用它，让 Inductor 看见原语、和前后的运算融合（`custom_ops` 默认 `none` 就是这个用意）；
- **硬件厂商不改 vLLM 的代码就能换实现**：外部平台插件（例如昇腾的 vllm-ascend）用 `register_oot` 把某个层的类整个换成自己的，或者实现 `forward_oot`，vLLM 的模型代码一行不动。

> [!NOTE] 为什么不交给 PyTorch 的 Dispatcher
> 这件事看着像 Dispatcher 的活（按设备选函数），但选的依据不同。x86 CPU 的构建里也有 `_C.silu_and_mul`，CPU 那一格并不空，vLLM 却只在 POWERPC 的 CPU 上用它，其余 CPU 走原语（`SiluAndMul.forward_cpu`）；开编译时更是故意不用 kernel。这些是 vLLM 按平台和配置定的策略，「张量在哪个设备上」回答不了。外部平台要换的也常常是整个层（层里持有的参数、调用的几个算子），不只是一个算子。

### 2. 注册、构造时选方法、调用

v0.35.0 的 `vllm/` 下一共有 48 个类用 `@CustomOp.register` 登记，46 个继承 `vllm/model_executor/custom_op.py` 里的 `CustomOp`，另外 2 个在 `vllm/model_executor/hw_agnostic/` 下，继承那个目录自己的同名基类。一个子类给每个平台写一个方法（`forward_cuda`、`forward_hip`、`forward_cpu` 等），再写一个用 PyTorch 原语的 `forward_native`。

#### 2.1 用到的三样数据

![op_registry、op_registry_oot 与一个 SiluAndMul 实例里的 _forward_method](/img/in-post/operator-integration-pytorch-and-vllm-customop-tables.svg)

**说明**：

- **`op_registry`**：注册名到类的字典。`@CustomOp.register("silu_and_mul")` 往里加一项，并把名字记在类的 `name` 属性上，后面的开关按这个名字找它；
- **`op_registry_oot`**：**类名**到替换类的字典，注意键不是注册名。{% include tip.html text="外部平台（OOT）" tip="Out-of-Tree：不在 vLLM 主仓库里、以独立 Python 包发布的硬件适配，例如昇腾的 vllm-ascend。它可以用 CustomOp.register_oot 把某个层整类换成自己的实现；平台判断里的 is_out_of_tree 和 forward_oot 也是给它用的。" url="/hardware-shapes-platform-and-plugins.html#六硬件插件实现放在主仓库之外" %}的插件往里填，H100 上没有插件，是空的；
- **`_forward_method`**：每个层实例自己的字段，存着选中的那个方法。Llama 3 8B 有 32 层，就有 32 个 `SiluAndMul` 实例，各存一份。

#### 2.2 三步各在什么时候发生

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 的 CustomOp 从注册、构造到调用的三步（H100 上的 SiluAndMul，不开编译）
flowchart TB
    subgraph R["① 注册：import 模块时，一次"]
        R1["<b>@CustomOp.register('silu_and_mul')</b><br/>• 给类记下名字 silu_and_mul<br/>• 把类登记进 op_registry"]
    end
    subgraph C["② 构造：建模型、创建这个层时，每个层一次"]
        direction TB
        C1["<b>__new__</b><br/>• 查 op_registry_oot：外部平台用 register_oot 换过这个类吗<br/>• 换过就构造替换的类"]
        C2{"dispatch_forward：custom_ops 启用它吗"}
        C3["<b>不启用：forward_native</b><br/>• PyTorch 原语，留给编译器融合"]
        C4{"启用：当前是哪个平台"}
        C5["<b>CUDA：forward_cuda</b><br/>• ROCm 是 forward_hip，CPU 是 forward_cpu<br/>• XPU、TPU、外部平台各有一个"]
        C6["<b>self._forward_method</b><br/>• 选中的方法存在这里"]
        C1 --> C2
        C2 -- "否" --> C3
        C2 -- "是" --> C4
        C4 --> C5
        C3 --> C6
        C5 --> C6
    end
    subgraph K["③ 调用：每次前向"]
        direction TB
        K1["<b>forward(x)</b><br/>• 直接调 self._forward_method(x)<br/>• 不再判断平台"]
        K2["<b>SiluAndMul.forward_cuda</b><br/>• torch.empty 分配输出<br/>• 调 torch.ops._C.silu_and_mul"]
        K1 --> K2
    end
    R1 --> C1
    C6 --> K1
```

**说明**：

- **① 注册**：只做登记，不涉及平台；
- **② 构造时先查替换、再选方法**：`__new__` 按类名查 `op_registry_oot`，看外部平台有没有把这个类整个换掉。之后 `__init__` 调 `dispatch_forward` 选方法：先看配置 `custom_ops` 启不启用它，启用了再按平台走一串 `if/elif`。一个层实例只选这一次；
- **③ 调用时不再选**：`forward` 只有一行，直接调构造时存下的方法。

② 的源码：

```python title="vllm/model_executor/custom_op.py：CustomOp.dispatch_forward（v0.35.0，节选）"
def dispatch_forward(self, compile_native: bool):
    # NOTE(woosuk): Here we assume that vLLM was built for only one
    # specific backend. Currently, we do not support dynamic dispatching.
    ...
    enabled = self._enforce_enable or self.enabled()
    ...
    if not enabled:
        return self.maybe_compile(self.forward_native, enable=compile_native)

    if current_platform.is_rocm():
        return self.forward_hip
    elif current_platform.is_cpu():
        return self.forward_cpu
    elif current_platform.is_tpu():
        return self.forward_tpu
    elif current_platform.is_xpu():
        return self.forward_xpu
    elif current_platform.is_out_of_tree():
        return self.forward_oot
    else:
        return self.forward_cuda
```

节选省略了把启用与否记进 `compilation_config` 的几行。源码注释写明了这种做法的前提：一个 vLLM 只为一种后端构建，不做动态分发。

#### 2.3 同一块 H100，三种配置选到的方法

| 配置 | `custom_ops` | 选中的方法 | 最终调用 |
|---|---|---|---|
| 不开编译（`--enforce-eager`） | 默认 `all` | `forward_cuda` | `torch.ops._C.silu_and_mul`，一个手写 kernel |
| 开编译（vLLM 默认） | 默认 `none` | `forward_native` | `F.silu(x[..., :d]) * x[..., d:]`，由 Inductor 和前后的运算融合 |
| 开编译，部署者写了 `+silu_and_mul` | `none,+silu_and_mul` | `forward_cuda` | 手写 kernel，编译图里是一个不透明的调用 |

表：H100 上 SiluAndMul 在三种配置下选中的方法（vLLM v0.35.0）

`custom_ops` 以 `all` 或 `none` 打底，再用 `+silu_and_mul`、`-silu_and_mul` 单独打开或关掉某一个。开编译时默认打底是 `none`：关掉的算子走 `forward_native`，编译器看得见原语，才能和前后的运算融合。

> [!NOTE] 背景：vLLM 默认开编译
> vLLM v0.35.0 的优化级别默认是 O2（`VllmConfig.optimization_level`）：模型用 `torch.compile` 编译（编译模式 `VLLM_COMPILE`，后端 Inductor），还录 CUDA Graph。部署者加 `--enforce-eager` 或 `-O0` 才不编译：编译模式变成 `NONE`，也不录 CUDA Graph。本文说「开编译」就是这个默认配置，「不开编译」指加了 `--enforce-eager` 的配置。
>
> 开编译时融合由谁来做、O0 到 O3 各打开什么、`--enforce-eager` 与 `-O0` 差在哪，见[《大模型推理系统揭秘（07）：GPU 执行：如何让每个 Token 算得更快？》](/gpu-execution-kernels-and-graphs.html#4-编译期融合开编译时由-pass-在图上换成融合-kernel)的「编译期融合」一节。

> [!NOTE] 另一套 CustomOp，和 SGLang 的同类做法
> - **`hw_agnostic/`**：`vllm/model_executor/hw_agnostic/` 下有一个同名的 `CustomOp` 基类和它的两个子类（`RMSNorm`、`SiluAndMul`），带自己的一张 `op_registry_oot`。环境变量 `VLLM_USE_HW_AGNOSTIC=1` 打开时，[Transformers 建模后端](# "tip: vLLM 加载模型的一条路径：不用 vLLM 自己重写的模型文件，直接复用 Hugging Face Transformers 里的模型定义。")从这里取层；`llama.py` 这类 vLLM 自己实现的模型不受影响，用的仍是 `vllm/model_executor/layers/` 下的类。外部平台想两条路径都换掉，按 `docs/design/custom_op.md` 的写法，先用 `hw_agnostic.resolve(...)` 取到类，再调这个类的 `register_oot`；
> - **SGLang**：v1.0.0 的 `RMSNorm` 继承 `BaseFusedOp`，也是按平台分方法，外层多了几样：环境变量 `SGLANG_FORCE_FUSED_OP_BACKEND` 可以全模型强制走某个后端（比如 `native`，用来排查数值），可以按 `priority` 挑后端，`enable_fused_op_trace` 能记下每次调用走了哪条路径。`RMSNorm` 在 CUDA 上仍落到 `forward_cuda`，方法体里用 `if` 在 `sgl_kernel` 的 `rmsnorm`、`fused_add_rmsnorm`、运行时编译的同名 kernel（只为 Blackwell 调过，别的卡不走）、批不变 kernel 和 `forward_native` 之间挑，外层看不到这一层的选择。ROCm 上没开 AITER 时，它从 `vllm._custom_ops` 导入 `rms_norm`，调的就是 vLLM 的 `torch.ops._C.rms_norm`，没装 vLLM 才退到 `forward_native`：PyTorch 算子这一层确实与引擎无关。

### 3. 每个平台的方法里写什么

#### 3.1 `SiluAndMul`：每个方法就是一次调用

```python title="vllm/model_executor/layers/activation.py：SiluAndMul 的几个方法（v0.35.0，节选）"
@CustomOp.register("silu_and_mul")
class SiluAndMul(CustomOp):
    def __init__(self, *, compile_native: bool = True):
        super().__init__(compile_native=compile_native)
        if (current_platform.is_cuda_alike() or current_platform.is_xpu() or ...):
            self.op = torch.ops._C.silu_and_mul

    @staticmethod
    def forward_native(x: torch.Tensor) -> torch.Tensor:
        """PyTorch-native implementation equivalent to forward()."""
        # !ref native +1
        d = x.shape[-1] // 2
        return F.silu(x[..., :d]) * x[..., d:]

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        output_shape = x.shape[:-1] + (d,)
        # !ref alloc +1
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        self.op(out, x)
        return out

    def forward_xpu(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_cuda(x)

    def forward_cpu(self, x: torch.Tensor) -> torch.Tensor:
        if current_platform.get_cpu_architecture() == CpuArchEnum.POWERPC:
            return self.forward_cuda(x)
        return self.forward_native(x)
```

**说明**：

- [`forward_native`](#native) 是参考实现，两行原语；
- [`forward_cuda`](#alloc) 分配好输出，调 PyTorch 算子，再经 Dispatcher 落到 CUDA 那一格。前面说的「调用者分配输出」，调用者就是它；
- `forward_hip` 没有写，用基类的默认：转调 `forward_cuda`。ROCm 的构建里 `_C.silu_and_mul` 由 `csrc/` 下同一份源码经 HIP 编译而来；
- `forward_tpu`、`forward_oot` 也没有写，基类默认转调 `forward_native`。

#### 3.2 `RMSNorm`：平台方法几乎都汇到 `forward_native`

对照着看 `RMSNorm`。它自己写了 `forward_native`、`forward_cuda`、`forward_xpu` 三个方法：

```python title="vllm/model_executor/layers/layernorm.py：RMSNorm.forward_cuda（v0.35.0，节选）"
def forward_cuda(self, x, residual=None):
    # !ref bi
    if envs.VLLM_BATCH_INVARIANT:
        ...
        return rms_norm_batch_invariant(
            x,
            self.weight.data if pass_weight else None,
            self.variance_epsilon,
            residual=residual,
        )

    # !ref to-native
    return self.forward_native(x, residual)
```

**说明**：

- [第一个分支](#bi)只管{% include tip.html text="批不变模式" tip="环境变量 VLLM_BATCH_INVARIANT=1 打开：同一个请求的输出不随它和哪些请求拼成一个 batch 而变，逐位相同。做法是换成规约顺序固定的 kernel，代价是变慢。" url="/shared-memory-reduction-and-softmax.html#十一批不变规约顺序与-batch-组成" %}：打开时调 `rms_norm_batch_invariant`；
- 其余情况[转调 `forward_native`](#to-native)。方法体里没有出现 `torch.ops._C.rms_norm`；
- 第二个参数 `residual` 是可选的：Llama 解码层里，除了第一层的第一次归一化，每次归一化之前都要先加残差，模型代码写成 `self.input_layernorm(hidden_states, residual)` 和 `self.post_attention_layernorm(hidden_states, residual)`，把「加残差」和归一化合成一次调用。下面只跟不带 `residual` 的调用。

| 方法 | 写在哪 | 做什么 |
|---|---|---|
| `forward_native` | `RMSNorm` | 调 `ir.ops.rms_norm`（第 4 节）<br/>传了 `residual` 时调带残差相加的 `ir.ops.fused_add_rms_norm` |
| `forward_cuda` | `RMSNorm` | 批不变模式打开：调 `rms_norm_batch_invariant`<br/>否则：转调 `forward_native` |
| `forward_xpu` | `RMSNorm` | 批不变模式打开且传了 `residual`：直接调带残差版本的参考实现<br/>否则：转调 `forward_cuda` |
| `forward_hip` | 基类 `CustomOp` | 转调 `forward_cuda` |
| `forward_cpu`、`forward_tpu`、`forward_oot` | 基类 `CustomOp` | 转调 `forward_native` |

表：RMSNorm 各平台方法的出处与内容（vLLM v0.35.0）

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：RMSNorm 在各平台上选中的方法与最后走到的地方（vLLM v0.35.0，不带 residual）
flowchart LR
    D{"custom_ops 启用 rms_norm 吗"}
    PL{"当前是哪个平台"}
    C["<b>CUDA：forward_cuda</b><br/>• RMSNorm 自己写的"]
    H["<b>ROCm：forward_hip</b><br/>• 基类的默认"]
    X["<b>XPU：forward_xpu</b><br/>• RMSNorm 自己写的"]
    P["<b>CPU、TPU、外部平台</b><br/>• forward_cpu、forward_tpu、forward_oot<br/>• 基类的默认"]
    B["<b>rms_norm_batch_invariant</b><br/>• 批不变模式用的实现"]
    N["<b>forward_native</b><br/>• 调 ir.ops.rms_norm"]
    D -- "是：不开编译时的默认" --> PL
    D -- "否：开编译时的默认" --> N
    PL --> C
    PL --> H
    PL --> X
    PL --> P
    H -- "转调" --> C
    X -- "转调" --> C
    C -- "VLLM_BATCH_INVARIANT 打开" --> B
    C -- "其余情况" --> N
    P -- "转调" --> N
```

**说明**：

- **各条路最后都汇到 `forward_native`**，例外只有批不变模式。v0.35.0 的 `RMSNorm` 在 `CustomOp` 这一层没有直接调手写 kernel，这一点和 `SiluAndMul` 不同；
- **`forward_native` 里也不是一串原语**，而是又一次调用 `ir.ops.rms_norm`。手写 kernel 还是原语，是在那里面选的，见第 4 节。

#### 3.3 `CustomOp` 不管什么

`CustomOp` 管的是「这个层在这个平台上走哪个方法」。下面三件事它不管：

1. **同一个平台上的多个实现**。H100 上能算 RMSNorm 的有两个：`_C::rms_norm` 这个手写 kernel，和参考实现那七行 PyTorch 原语；Blackwell 上还有外部插件 Oink 的 kernel，AMD 的 GPU 上还有 AITER 库的 kernel（[「外部库：Oink 与 AITER」](/stateless-operators-rmsnorm-activation-and-rope.html#5-外部库oink-与-aiter)）。`CustomOp` 一个平台只有一个方法，同一平台上想在几个实现之间选（比如 `_C::rms_norm` 要求 `weight` 和输入是同一种数据类型，不一致时要退回原语），要么在方法体里写 `if`，要么再加一层。`forward_cuda` 里的批不变分支是前一种写法；v0.35.0 的 RMSNorm 在几个 kernel 之间选，用的是后一种，见第 4 节。PyTorch 的 Dispatcher 在这里同样帮不上：这几个实现处理的都是 GPU 上的张量，只能往 `CUDA` 这一格放，而一格只放一个；
2. **编译器要什么**。`custom_ops` 打开，编译出的图里是一个看不进去的 kernel 调用；关掉，图里是一串原语，没有一个代表整个算子的节点。编译器对一个算子的这两个要求，以及 vLLM 怎样同时满足，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#四编译器要什么)的「与编译器的接口」一章；
3. **「对」的定义**。`forward_native` 是现成的基准，但允许差多少没有和算子写在一起，由测试给（第六章）。

### 4. 多一层的写法：vLLM IR（已弃用）

v0.35.0 里有五个算子在 `CustomOp` 下面还多一层，RMSNorm 和 RoPE 都在其中。写新算子用不到这一层，读现有代码会遇到它。

> [!WARNING] vLLM IR 已弃用
> 上游在 [PR #63371](https://github.com/vllm-project/vllm/pull/63371) 把 vLLM IR 标为弃用，`docs/design/vllm_ir.md` 顶部写明「Do not port new ops to vLLM IR」。该 PR 列出的后续步骤是把 IR 里的算子迁回 `CustomOp` 分发，再删除 `vllm/ir`。写新算子时，平台的选择写在 `CustomOp` 的 `forward_*` 方法里（本章第 2、3 节）。

#### 4.1 它的三条想法

`RMSNorm.forward_native` 没有直接写公式，而是调了一个函数：

```python title="vllm/model_executor/layers/layernorm.py：RMSNorm.forward_native（v0.35.0，节选）"
def forward_native(self, x, residual=None):
    if residual is None:
        # !ref ir-call
        return ir.ops.rms_norm(
            x,
            self.weight.data if self.pass_weight else None,
            self.variance_epsilon,
            self.variance_size_override,
        )
```

[`ir.ops.rms_norm`](#ir-call) 属于 vLLM IR（`vllm/ir/`）。它在模型层和各家 kernel 之间又加了一层，想法有三条：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：vLLM IR 的三条想法：一份参考实现当语义，各家实现登记在它名下，优先级表取第一个能用的（v0.35.0）
flowchart LR
    L["<b>RMSNorm.forward_native</b><br/>• 调 ir.ops.rms_norm"]
    subgraph IR["IR 算子 rms_norm"]
        direction TB
        R["<b>① 参考实现</b><br/>• vllm/ir/ops/layernorm.py<br/>• 只用 PyTorch 原语写<br/>• 它就是这个算子的语义"]
        P["<b>③ 优先级表</b><br/>• CUDA 不开编译：vllm_c、native<br/>• CUDA 开编译：native<br/>• 从前往后取第一个能用的"]
    end
    subgraph IMPL["② 登记在它名下的实现"]
        direction TB
        I1["<b>native</b><br/>• 就是参考实现"]
        I2["<b>vllm_c</b><br/>• 调 torch.ops._C.rms_norm"]
        I3["<b>oink、aiter</b><br/>• 外部库的 kernel"]
    end
    L --> P
    P --> I1
    P --> I2
    P -.-> I3
    I2 --> K["<b>PyTorch 算子 _C::rms_norm</b><br/>• Dispatcher 按设备找到 CUDA kernel"]
```

**说明**：

1. **语义和实现分开**。`vllm/ir/ops/layernorm.py` 里有一个只用 PyTorch 原语写的 `rms_norm` 函数（转成 float32、平方、求均值、乘 `rsqrt`、乘权重、转回原类型）。它既是能跑的实现（名字叫 `native`），也是「这个算子应该算出什么」的定义，别的实现都拿它当基准；
2. **各家实现登记在算子名下**。`vllm/kernels/vllm_c.py` 用 `@ir.ops.rms_norm.register_impl("vllm_c", …)` 登记一个实现，函数体里调的就是 PyTorch 算子 `torch.ops._C.rms_norm`。登记时声明自己在哪些平台可用、能处理哪些参数；
3. **一张优先级表决定用哪个**。每个平台给一份有序的名单，调用时从前往后取第一个能用的。CUDA 上不开编译时是 `["vllm_c", "native"]`，开编译时只有 `["native"]`（`vllm/platforms/cuda.py` 的 `get_default_ir_op_priority`）。开编译时用参考实现的原因见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#六什么时候选哪种实现)。

有两条做法和这层代码无关，IR 删掉之后还会用到：

- **拿一份原语写的参考实现当基准**，别的实现都和它比。第六章的测试就是这么做的，`CustomOp` 的 `forward_native` 本来也是这个角色；
- **实现自己声明能力，选择的一方按顺序取第一个能用的**。低比特线性层的候选表、attention 后端的选择都是这个形状，见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

#### 4.2 一次 `rms_norm` 调用依次穿过三层

`CustomOp` 选方法，IR 选实现，PyTorch 的 Dispatcher 按 DispatchKey 选函数，三层一层套一层。下图用 H100 上 Llama 第一层的 `input_layernorm` 走一遍，输入是 `[4, 4096]` bf16，`weight` 也是 bf16；左栏不开编译，右栏开编译：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：一次 rms_norm 调用怎样依次穿过 CustomOp、IR 算子、PyTorch Dispatcher 三层（H100，vLLM v0.35.0）
flowchart LR
    subgraph E["不开编译（--enforce-eager）：每次调用都走一遍"]
        direction TB
        E1["<b>模型代码</b><br/>• self.input_layernorm(x)"]
        E2["<b>CustomOp 层</b><br/>• RMSNorm.forward 调 _forward_method<br/>• 构造时已选定 forward_cuda"]
        E3["<b>forward_cuda → forward_native</b><br/>• 没开批不变模式<br/>• 转调 forward_native<br/>• forward_native 调 ir.ops.rms_norm"]
        E4["<b>IR 层：IrOp.__call__</b><br/>• torch wrap 关着（不开编译时的默认）<br/>• 直接进 _inner_call<br/>• 不经过 Dispatcher"]
        E5["<b>IR 层：按优先级表选实现</b><br/>• 优先级表 #91;vllm_c, native#93;<br/>• vllm_c 声明能处理这组参数<br/>• 选中 vllm_c"]
        E6["<b>vllm_c 这个实现的函数</b><br/>• torch.empty 分配输出<br/>• 调 torch.ops._C.rms_norm"]
        E7["<b>PyTorch Dispatcher</b><br/>• 按 CUDA 键找到 C++ 函数 rms_norm"]
        E8["<b>CUDA kernel</b><br/>• 4 行，4 个线程块"]
        E1 --> E2 --> E3 --> E4 --> E5 --> E6 --> E7 --> E8
    end
    subgraph G["开编译（默认）：选择在编译时做一次"]
        direction TB
        G1["<b>编译时：Dynamo 追踪模型</b><br/>• custom_ops 默认 none<br/>• CustomOp 层选 forward_native"]
        G2["<b>IR 层：IrOp.__call__</b><br/>• torch wrap 开着<br/>• 调 PyTorch 算子 torch.ops.vllm_ir.rms_norm"]
        G3["<b>图里留下一个 vllm_ir.rms_norm 节点</b><br/>• Dynamo 不进函数体<br/>• 用 Fake 实现推出输出形状"]
        G4["<b>AOTAutograd</b><br/>• 节点挂在 CompositeExplicitAutograd 上<br/>• 不拆开"]
        G5["<b>VllmIRLoweringPass</b><br/>• 拿 Fake 张量查同一张优先级表<br/>• 开编译时默认表 #91;native#93;<br/>• 节点换成参考实现的一串原语"]
        G6["<b>Inductor</b><br/>• 原语和前后的运算融成 Triton kernel"]
        G7["<b>运行时</b><br/>• 直接跑编译好的 kernel<br/>• 不再经过 CustomOp 和 IR 层"]
        G1 --> G2 --> G3 --> G4 --> G5 --> G6 --> G7
    end
    E ~~~ G
    classDef co fill:#e3f2fd,stroke:#1565c0
    classDef ir fill:#fff3e0,stroke:#b45309
    classDef pt fill:#e8f5e9,stroke:#2e7d32
    class E2,E3,G1 co
    class E4,E5,E6,G2,G3,G5 ir
    class E7,E8,G4,G6 pt
```

**说明**：

- **三层各选一次，各管一件事**（蓝色是 `CustomOp`，橙色是 IR，绿色是 PyTorch）：`CustomOp` 选「这个层用哪个方法」，按配置和平台，构造时选一次；IR 选「用哪个实现」，按优先级表和这一次的参数；Dispatcher 选「这个 PyTorch 算子在这种设备上用哪个函数」，按 DispatchKey。CUDA 上 `RMSNorm` 的 `CustomOp` 层只剩一个决定：批不变模式打开时改走 `rms_norm_batch_invariant`，其余都转进 IR 层；
- **两栏查的是同一张优先级表**：左栏每次调用时用真张量查，右栏在编译时用 Fake 张量查一次；
- **torch wrap** 是 IR 这一层的一个开关：调用 `ir.ops.rms_norm` 时，要不要套上一个同名的 PyTorch 算子 `torch.ops.vllm_ir.rms_norm`。不开编译时默认关，省掉一次 Dispatcher 分发，左栏里 Dispatcher 只在最后 `_C.rms_norm` 那一站出现一次；开编译时默认开，编译器追踪时才能把这次调用记成图里的一个节点；
- **右栏的节点一直留到 lowering pass**：这个 PyTorch 算子的实现注册在别名键 `CompositeExplicitAutograd` 上，AOTAutograd 只把 `CompositeImplicitAutograd` 的实现拆成原语，所以不拆它。`VllmIRLoweringPass` 是 vLLM 插在 AOTAutograd 之后、Inductor 生成代码之前的一个 pass，lowering 指把高层的节点换成更底层的实现：它拿节点上记录的 Fake 张量按优先级表选出实现，换掉这个节点。选中默认表里的 `native`，换上的是参考实现的原语，Inductor 能把它们和前后的运算融在一起；部署者把表改成 `vllm_c, native` 时，换上的是 `torch.empty` 加一个 `_C.rms_norm` 调用，融合在这里断开。替换前后的图见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-换成选中的实现)；
- **`weight` 换成 fp32 时**（输入仍是 bf16）：左栏在选实现那一站，`vllm_c` 声明不接这组参数（它要求 `weight` 与输入是同一种数据类型），轮到表里的下一个 `native`，于是不再调 `_C.rms_norm`，而是逐个执行参考实现里的原语，每个原语各自经过 Dispatcher 的 CUDA 格。

v0.35.0 里 RMSNorm 仍然是「`CustomOp` + IR」两层：`RMSNorm` 是 `CustomOp` 的子类，保管 `weight`、`eps` 这些属于这一层的状态；选哪个实现交给 `forward_native` 里的 `ir.ops.rms_norm`。上游的方向是去掉 IR 这一层，由平台直接选 kernel：`vllm/config/kernel.py` 里优先级表配置项的文档写的是「Kernels will be selected by the platform, as for other custom ops」。`CustomOp` 和 `PluggableLayer`（`custom_op.py` 里的另一个基类：外部平台可以把整个类换掉，但不按平台分 `forward_*` 方法）的分工，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#1-四个选择点)的「CustomOp、IR 算子与 PluggableLayer 的分工」一节；左栏每一站的源码在同篇的[「同一行代码的两条路径」](/operator-runtime-and-troubleshooting.html#2-同一行代码的两条路径)一节。

## 五、由什么开关选到哪种实现

前面出现了好几处「选」：类可以被替换，`custom_ops` 可以开关，平台决定方法，IR 还有一张优先级表。这一章把它们排出先后，再给出默认值。

### 1. 几个开关起作用的先后

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个层最后用哪个实现，几个开关按什么顺序起作用（vLLM v0.35.0）
flowchart TB
    S1["<b>① 模型代码：前后能不能合成一次调用</b><br/>• 例：maybe_fused_act_quant 看下游线性层的量化格式<br/>• 查到融合 kernel 就直接调它，不再往下走"]
    S2["<b>② 类被替换了吗</b><br/>• op_registry_oot 里有这个类名，就用插件的类<br/>• 由外部平台插件决定"]
    S3{"③ 启用平台实现吗"}
    S4["<b>④ 当前平台的方法</b><br/>• forward_cuda、forward_hip 等<br/>• 一个构建只有一种平台"]
    S5["<b>forward_native</b><br/>• 参考实现"]
    S6["<b>⑤ 方法体里再选一次（部分算子有）</b><br/>• RMSNorm：批不变模式；IR 的优先级表<br/>• 前面的选不中，取下一个"]
    S1 -- "没有融合 kernel" --> S2
    S2 --> S3
    S3 -- "custom_ops 里打开" --> S4
    S3 -- "custom_ops 里关掉" --> S5
    S4 --> S6
    S5 --> S6
    classDef dep fill:#fff3e0,stroke:#b45309
    classDef code fill:#e3f2fd,stroke:#1565c0
    class S3,S6 dep
    class S1,S2,S4 code
```

**说明**：橙色的两步部署者能用命令行参数改，蓝色的由代码、插件和构建决定。

- **① 在前向里判断**，每次调用都问一遍；②③④ 在构造层时各做一次；⑤ 不开编译时每次调用都选，开编译时在编译期选一次；
- **③ 的取值顺序**：构造时写了 `enforce_enable=True` 的实例一定启用；否则看 `custom_ops` 里有没有 `-名字`，有就关；再看有没有 `+名字`，有就开；都没有，看打底的是 `all` 还是 `none`。同一个名字既写 `+` 又写 `-` 直接报错。

### 2. 开编译与不开编译时的默认值

有几步计算在 v0.35.0 里同时有原语、手写、外部库的实现。拿「加残差 + RMSNorm + FP8 量化」这三步看，选它们的是两套机制：

| 步骤 | 模型里调用的 | 选实现的机制 | 候选实现 | 部署者怎样改 |
|---|---|---|---|---|
| 加残差 + RMSNorm | `RMSNorm` 层；它是一个 `CustomOp`，但除批不变模式外，`forward_cuda` 和 `forward_native` 最后都调 `ir.ops.fused_add_rms_norm` | vLLM IR 的优先级表：一个有序的实现名单，从前往后取第一个能用的 | `native`：参考实现，一串原语<br/>`vllm_c`：手写的 `_C.fused_add_rms_norm`<br/>`aiter`、`oink`：外部库 | `--ir-op-priority` 按算子名给名单；这个参数已弃用，v0.35.0 里仍生效，会打一条警告 |
| 量化成 FP8 | `QuantFP8` 层，`CustomOp` 名为 `quant_fp8` | `CustomOp` 构造时按 `custom_ops` 选一个方法，之后每次调用不再选 | `forward_native`：原语<br/>`forward_cuda`：手写的 `_C.static_scaled_fp8_quant` | `--compilation-config` 里的 `custom_ops`：`all` 或 `none` 打底，再写 `+quant_fp8`、`-quant_fp8` 单独打开或关掉 |

Table: 加残差、RMSNorm、量化三步各由哪套机制选实现（H100，vLLM v0.35.0）

**说明**：加残差和 RMSNorm 走 IR 的优先级表（[第四章第 4 节](#4-多一层的写法vllm-ir已弃用)），量化走 `CustomOp` 自己的开关。写新算子只用后一套。

两套机制的默认值都跟着「开没开编译」变：

| 项目 | 开编译（默认，`-O2`） | 不开编译（`--enforce-eager` 或 `-O0`） |
|---|---|---|
| `torch.compile` | 编译模式 `VLLM_COMPILE`，后端 Inductor | 编译模式 `NONE`，不编译 |
| [CUDA Graph](# "tip: 把一串 GPU kernel 的启动录成一张图，之后整张图一次提交重放，省掉逐个启动 kernel 的 CPU 开销。录下的是固定形状、固定显存地址的 kernel 序列。") | `FULL_AND_PIECEWISE`：decode 整串录下来重放 | 关 |
| `custom_ops` | `none`：`SiluAndMul`、`QuantFP8` 走 `forward_native` | `all`：两者都走 `forward_cuda` |
| 优先级表（`rms_norm`、`fused_add_rms_norm`） | `["native"]` | `["vllm_c", "native"]` |
| `fuse_norm_quant`：RMSNorm + 量化的融合 pass | 由 `enable_norm_fusion` 算出，默认配置下为假（[条件](/stateless-operators-rmsnorm-activation-and-rope.html#2-开编译参考实现能被融合)） | 不编译，pass 不跑 |

Table: 开编译与不开编译时各开关的默认值（H100，vLLM v0.35.0）

**说明**：

- 两列的差别出自同一个考虑：开编译时有 Inductor 做融合，就把原语留给它，所以 `CustomOp` 全关、优先级表只剩 `native`；不开编译时没有人融合，就用手写 kernel。[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#六什么时候选哪种实现)把这笔账算清；
- 默认值出处：`VllmConfig.optimization_level` 默认 `O2`；`--enforce-eager` 把编译模式和 `cudagraph_mode` 都设成 `NONE`；`custom_ops` 的默认值在 `VllmConfig.__post_init__` 里按编译模式和后端定；优先级表的默认值在 `CudaPlatformBase.get_default_ir_op_priority`（[源码](/stateless-operators-rmsnorm-activation-and-rope.html#1-不开编译手写-kernel-单点快)）。

## 六、测试与验收

> **一个新实现用什么证据证明它没算错？[^q3]**

「算对」的定义在[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#4-什么样的输出算对atol-与-rtol)里定好了：指定原语写的那一份当基准，其他实现的每个元素与它的差不超过 atol + rtol × 基准值。atol 是固定的差，rtol 是比例，按数据类型取值。测试就是把这句话跑成代码，再加一类查登记的检查。

### 1. 模型层的比对与 `opcheck`

`tests/kernels/core/test_activation.py` 的 `test_act_and_mul` 对 `SiluAndMul` 做两类检查：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：test_act_and_mul 对 SiluAndMul 的两类检查：数值比对与登记检查
flowchart TB
    IN["<b>参数化的一组输入</b><br/>• num_tokens 取 7、83、2048；d 取 512、13824<br/>• dtype 取 fp16、bf16、fp32<br/>• x 是随机数，形状 #91;num_tokens, 2d#93;"]
    subgraph NUM["① 数值：同一个 x 走两条路"]
        direction LR
        A["<b>layer.forward_native(x)</b><br/>• 参考实现"]
        B["<b>layer(x)</b><br/>• CustomOp 选中的方法"]
    end
    CMP["<b>torch.testing.assert_close</b><br/>• atol = 0，rtol = 0：要求逐位相同"]
    OC["<b>② 登记：opcheck</b><br/>• 对象：torch.ops._C.silu_and_mul(out, x)<br/>• test_schema、test_autograd_registration<br/>• test_faketensor、test_aot_dispatch_dynamic"]
    IN --> NUM
    NUM -- "两个输出" --> CMP
    CMP -- "通过后" --> OC
```

#### 1.1 先确认比的是哪两份代码

`layer(x)` 走哪个方法，由上一章的开关决定，测试也不例外。这个测试用的配置是默认的 `VllmConfig()`：开编译，`custom_ops` 打底是 `none`，所以 `SiluAndMul` 选中的就是 `forward_native`。① 的两边是同一份原语代码，它证明不了手写 kernel 的数值；这个测试里真正调到 `_C.silu_and_mul` 的是 ②。

要让 ① 测到手写 kernel，得先打开它，再断言确实选中了。同一个文件里的 `test_silu_and_mul_with_clamp` 就是这样写的：

```python title="tests/kernels/core/test_activation.py：test_silu_and_mul_with_clamp（v0.35.0，节选）"
default_vllm_config.compilation_config.custom_ops = [
    "none",
    "+silu_and_mul_with_clamp",
]
layer = SiluAndMulWithClamp(swiglu_limit, alpha=alpha, beta=beta, compile_native=False)
...
assert layer._forward_method == layer.forward_cuda
out = layer(x)
...
ref_out = layer.forward_native(x)
```

`tests/kernels/core/test_layernorm.py` 的 `test_rms_norm` 情况相同：默认配置下 `RMSNorm` 选中的也是 `forward_native`，容忍度 atol = rtol = 1e-2，查的是模型层有没有接错。`_C::rms_norm` 自己的数值比对在另一个文件里，见下一节。

**给自己的 kernel 写测试时，先断言选中的是它，再比数值。**

RoPE 是反过来的例子，比的确实是两份代码。`tests/kernels/core/test_pos_encoding.py` 的 `test_rotary_embedding` 先把优先级表设成 `["native"]` 算出基准，再设成 `["vllm_c", "native"]` 调 `rope.forward`，两边按 RoPE 的容忍度比；`opcheck` 在另一个文件 `test_rotary_embedding.py` 里。基准要先算，因为手写 kernel 会原地改写 query 和 key。

#### 1.2 `opcheck` 查什么

`torch.library.opcheck` 不拿输出和参考实现对比；它检查登记是否合规，并比较同一算子在 eager 和编译下的结果：

| 检查项 | 检查什么 | 挡住的错 |
|---|---|---|
| `test_schema` | 实际改写、输入输出是否共享存储，与 schema 的声明是否一致 | 改写了 `input` 却没标 `!`，编译器会把节点重排错 |
| `test_autograd_registration` | 对需要梯度的输入，求导规则是否正确登记；不验证梯度的数值 | 要支持训练却没登记求导规则 |
| `test_faketensor` | Fake 实现推出的元数据与真实输出是否一致 | 编译时推出的形状和运行时的对不上 |
| `test_aot_dispatch_dynamic` | 用动态形状走编译路径，并比较 eager 与编译的输出和适用时的梯度 | 追踪失败，或编译后行为与 eager 不一致 |

表：torch.library.opcheck 的四项检查（PyTorch v2.14.0）

### 2. 每个实现与参考实现比

一个算子有好几份实现时，要逐个和参考实现比。`rms_norm` 的测试是现成的样子：`tests/kernels/ir/test_layernorm.py` 的 `test_impls` 把当前平台可用的每个实现（`native` 除外，它是基准）各跑一遍。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：test_impls 对一个实现、一组参数做的四项比对
flowchart TB
    G["<b>一组参数化的输入</b><br/>• 由 num_tokens、hidden_size、dtype、epsilon 生成<br/>• 得到 x、weight、epsilon"]
    S{"这个实现接这组参数吗"}
    SK["<b>跳过这一组</b>"]
    C1["<b>① 和参考实现比</b><br/>• 输出与 native 的输出<br/>• 用这个算子、这个 dtype 的容忍度"]
    C2["<b>② 经过选择和直接调用比</b><br/>• 把优先级表设成 #91;这个实现, native#93; 后调用 ir.ops.rms_norm<br/>• 与直接调用这个实现的函数逐位相同"]
    C3["<b>③ 不支持的参数被拒绝</b><br/>• 传 variance_size=4 时，实现声明不接"]
    C4["<b>④ weight 为空等于全 1</b><br/>• 不传 weight 的输出<br/>• 与传全 1 的 weight 在容忍度内相同"]
    G --> S
    S -- "否" --> SK
    S -- "是" --> C1
    C1 --> C2
    C2 --> C3
    C3 --> C4
```

**说明**：

1. **和参考实现比**：同一组输入，这个实现的输出和 `native` 的输出用上面说的容忍度比。两个都对的实现差一格（1.859375 与 1.8671875），就是在这里被判为通过的；
2. **经过选择和直接调用比**：两次结果要**逐位相同**（atol 和 rtol 都是 0），证明选择这一层只是转发，没有改动参数或结果；
3. **不支持的参数确实被拒绝**：`rms_norm` 有一个可选参数 `variance_size`（只用前几维求平方均值），登记的几个 kernel 都不支持它，这一项断言它们声明不接；
4. **`weight` 为空的行为**：不传 `weight` 和传一个全 1 的 `weight` 结果要相同。

参数化的范围：数据类型三种（fp16、bf16、fp32），token 数六种（1 到 2048），隐藏维度五种（2048 到 8192，对应 Llama 3.2 1B、Llama 3 8B、Llama 4 Scout、DeepSeek V3、Llama 3 70B），epsilon 两种。在 H100 上可用的只有 `vllm_c`，一共 3 × 6 × 5 × 2 = 180 组。

同一个文件里还有两个用例：

- **`test_native_semantics` 查基准自己对不对**：输出的形状、数据类型、设备与输入一致；输入放大 2 倍，输出在容忍度内不变（epsilon 不随输入放大，所以只是近似相等）；除掉 `weight` 后每行的平方均值接近 1；`weight` 为空等于全 1。基准没有别的实现可比，只能查它该有的性质；
- **`test_torch_opcheck` 对每个实现跑 `opcheck`**：把优先级表设成「这个实现在前、`native` 在后」，经过选择调用到它。实现的名单（`vllm_c`、`aiter`、`native`）写在测试里，新实现要自己加进去。

在装了 vLLM 开发环境的 GPU 机器上，用一条命令运行：

```bash title="运行 rms_norm 与 fused_add_rms_norm 的测试"
pytest tests/kernels/ir/test_layernorm.py
```

**一个新实现只要登记上、在当前平台可用，测试矩阵里它能接的组合就自动进入这四项比对**；矩阵以外的参数要另写用例。

### 3. 每类检查挡哪种错

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：几种实现错误分别被哪一项检查挡住
flowchart LR
    E1["<b>kernel 在 bf16 里累加平方和</b>"]
    E2["<b>选择这一层没有原样转发参数</b>"]
    E3["<b>能力声明漏了 variance_size</b>"]
    E4["<b>weight 为 None 时漏了分支</b>"]
    E5["<b>Fake 推出的元数据和真实输出对不上</b>"]
    C1["<b>① 和参考实现比</b><br/>• 差值超出容忍度"]
    C2["<b>② 经过选择和直接调用比</b><br/>• 两次结果不是逐位相同"]
    C3["<b>③ 不支持的参数被拒绝</b><br/>• 对 variance_size=4 声明了能接"]
    C4["<b>④ weight 为空等于全 1</b><br/>• 两次结果超出容忍度"]
    C5["<b>opcheck 的 test_faketensor</b>"]
    E1 --> C1
    E2 --> C2
    E3 --> C3
    E4 --> C4
    E5 --> C5
    classDef num fill:#e8f5e9,stroke:#2e7d32
    classDef cap fill:#fff3e0,stroke:#b45309
    classDef comp fill:#e3f2fd,stroke:#1565c0
    class C1,C4 num
    class C2,C3 cap
    class C5 comp
```

**说明**：左边是写实现时容易犯的错，右边是挡住它的那一项（①②③④ 是上一节的四项），按颜色分成三类：

- **数值比对**（①、④，绿色）挡算错。例如参考实现先把输入转成 fp32 再求平方均值；kernel 如果直接在 bf16 里累加，bf16 只有 8 位有效位，逐个累加 4096 个 1，加到 256 就不再增长（256 + 1 舍入回 256），平方均值差出 16 倍，在 ① 露出来；
- **对选择这一层的断言**（②、③，橙色）分别检查经过选择的结果与直接调用是否一致，以及能力声明是否拒绝了不支持的参数；
- **`opcheck`**（蓝色）挡编译期推出的形状、类型与真实输出不一致。

这三类与中间有没有 IR 这一层无关。只用 `CustomOp` 的算子，数值比对和 `opcheck` 同样要有；中间一类查的是选择，模型层和 kernel 之间有几层选择，就各查一次。

## 七、交付：`.so`、wheel 与 stable ABI

### 1. 从源码到可调用：构建与加载

从源码到 Python 里能调用 `torch.ops._C.silu_and_mul`，中间隔着构建和加载两段。用户机器上没有编译器也能用，是因为 vLLM 以 wheel 发布：wheel 是 Python 的二进制安装包（一个 zip），`pip install` 解开就能用，里面带着事先编好的 `.so`（Linux 的动态链接库，运行时由进程加载）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：_C::silu_and_mul 从源码到可调用的两段（构建期与运行时）
flowchart TB
    subgraph BUILD["构建期：打 wheel 时"]
        direction TB
        B1["<b>CMake 编译</b><br/>• csrc/activation_kernels.cu<br/>• csrc/torch_bindings.cpp 等"]
        B2["<b>vllm/_C_stable_libtorch.abi3.so</b><br/>• 打进 vLLM 的 wheel"]
        B1 -- "链接" --> B2
    end
    subgraph RUN["运行时：vLLM 进程启动"]
        direction TB
        R1["<b>vllm/platforms/cuda.py</b><br/>• 模块开头 import vllm._C_stable_libtorch"]
        R2["<b>.so 加载时的静态初始化</b><br/>• 执行 STABLE_TORCH_LIBRARY_FRAGMENT：登记 schema<br/>• 执行 STABLE_TORCH_LIBRARY_IMPL：挂上 CUDA 实现"]
        R3["<b>torch.ops._C.silu_and_mul 可以调用</b><br/>• Dispatcher 表里有了 CUDA 这一格"]
        R1 -- "dlopen" --> R2
        R2 -- "登记完成" --> R3
    end
    B2 -- "pip install 后在用户机器上" --> R1
```

**说明**：`_C.silu_and_mul` 是在 `.so` 被导入的那一刻，由两个宏展开出的静态初始化代码登记进 Dispatcher 的。导入失败（比如 `.so` 和机器上的 PyTorch 对不上）时，`vllm/platforms/cuda.py` 开头那一行直接抛 `ImportError`，CUDA 平台加载不起来，进程在启动阶段就退出。

### 2. stable ABI：PyTorch 升级后不用重编

vLLM 的 `CMakeLists.txt` 里，CUDA 算子已经整体迁到一个叫 `_C_stable_libtorch` 的扩展里构建；旧的 `_C` 扩展的注释写着「ROCm only — CUDA ops migrated to _C_stable_libtorch」。迁移换来的是不随 PyTorch 版本重编。

**ABI**（Application Binary Interface，二进制接口）是编译好的代码之间的约定：函数的符号名、参数怎么传、对象的每个字段在第几个字节。C++ 把字段偏移直接编进调用方的机器码：扩展里调一次内联的取步长函数，`.so` 里留下的是「从对象地址 + 某个固定偏移处读数」的指令，不是字段名。libtorch 升级后只要类的布局变了，旧 `.so` 照样能加载，却读错位置。

**stable ABI** 换一种访问方式：扩展只拿一个不透明句柄，读任何属性都调 libtorch 导出的 C 函数（`aoti_torch_get_strides` 等）。偏移写在 libtorch 自己的机器码里，跟着 libtorch 一起编；扩展只记函数名，PyTorch 承诺这组函数跨版本保留。

一个字段偏移的玩具例子（含实测的机器码和内存图）见[《C++ 在 AI-Infra（07）：与 Python 之间——pybind11、Python C API 与 ABI》第十章](/cpp-pybind11-python-c-api-and-abi.html#十abiname-mangling_glibcxx_use_cxx11_abiglibcxx_34x-与-manylinux)开头；libtorch stable ABI 的头文件、句柄和 C 函数见同篇[第九章第 3 节](/cpp-pybind11-python-c-api-and-abi.html#3-libtorch-stable-abipytorch-torchcsrcstable-的现状vllm-015-尚未使用)。

落到 vLLM 上：普通的 C++ 扩展直接用 libtorch 的 C++ 类（`at::Tensor` 等），要针对每个 PyTorch 版本各编一份；stable ABI 的扩展编一次，PyTorch 升级后不用重编。

![普通 C++ 扩展与 stable ABI 扩展对 libtorch 的依赖](/img/in-post/anatomy-of-an-operator-abi-stacks.svg)

**说明**：

- `rms_norm` 的 C++ 函数里有一句 `input.stride(-2)`。左边的写法里，它是 `at::Tensor` 的内联成员函数，编译时直接按 2.14 里 `TensorImpl` 的内存布局去读字段；PyTorch 2.15 只要调整了这个布局，旧 `.so` 读到的就是错的位置；
- 右边的写法里，同一句经过 `torch::stable::Tensor` 转成 `aoti_torch_get_strides(handle, &strides)`，一个 `extern "C"` 函数，布局由 libtorch 自己解释。`.so` 只记着这个函数名，PyTorch 承诺这组函数跨版本保留；
- 代价是每次取步长、取数据指针都多一次函数调用。这些调用都发生在 kernel 启动前的 CPU 上，次数等于 C++ 函数里取属性的次数，与张量大小无关。

vLLM v0.35.0 自己钉的是 PyTorch 2.14.0（`requirements/cuda.txt`）。`_C_stable_libtorch` 则是按 `TORCH_TARGET_VERSION` 为 2.11 编的：`CMakeLists.txt` 的注释写着只用 PyTorch 2.11 里就有的 C 接口，这个扩展「abi compatible with PyTorch >= TORCH_TARGET_VERSION」。钉的版本和扩展兼容的最低版本是两个数，交付这一层随工具链变化，变化的节奏和契约、实现都不一样。

注意命名空间仍然叫 `_C`：**交付方式换了，契约（`torch.ops._C.silu_and_mul` 这个名字和它的 schema）没有动，调用它的上层代码一行不用改**。

## 八、别的算子多交什么

第三章第 1 节的六样（契约、实现、与编译器的接口、选择、测试、交付）是每个算子都要交的。`SiluAndMul` 什么都不绑，交完这六样就够了。别的算子绑了别的东西，要在这上面加几项。

### 1. 各类算子的加项

| 算子 | 绑什么 | 在六样的基础上多交的 | 哪一篇讲 |
|---|---|---|---|
| 低比特线性层 | 权重的内存布局 | 读懂权重格式<br/>加载后把权重重排成 kernel 要的布局<br/>声明能处理哪些格式和位宽 | [《低比特线性层》](/low-bit-linear-layer-operators.html) |
| attention 后端 | 跨步存在的 KV cache | 对 KV cache 的布局和块大小提的要求<br/>每步的写入和读取<br/>把公共元数据加工成 kernel 要的每步元数据<br/>CUDA Graph 能支持到哪一级 | [《attention 后端与 KV cache（下）》](/attention-backends-selection-and-integration.html) |
| MoE 层 | 专家权重布局、跨卡通信、本步 token 数 | 路由、分发、专家计算、合并各段的接口<br/>各段怎样拼装<br/>按 GPU 型号调好的分块参数 | [《MoE 层（上）：算什么、怎样分段、现有实现》](/moe-layer-operators-computation-and-implementations.html) |
| all-reduce、采样 | 本步的消息大小、请求参数 | 每个实现一个「这个输入我接不接」的判断，调用时逐个问 | [《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html) |
| 训练算子 | autograd 图里为反向保存的张量 | 反向怎么算<br/>为反向保存哪些张量<br/>重计算时能否原样重放 | [《带反向的算子》](/operators-with-backward.html) |

表：各类算子在六样的基础上多交的东西

**说明**：

- 表里每一行，「绑什么」决定了「多交什么」：绑权重布局就得交重排权重的代码，绑 KV cache 就得把 cache 的形状一起定下来；
- 它也决定了用哪个实现最晚什么时候定：`SiluAndMul` 什么都不绑，构造模型层时定就行；线性层的权重一旦重排就不能换 kernel，所以在加载时定；all-reduce 要看这一步的消息有多大，只能到调用时定。总纲的[「这些算子为什么不能用同一套办法接」](/operator-development-from-kernel-to-engine.html#这些算子为什么不能用同一套办法接)一节有完整的表。

### 2. 缺一样会怎样

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：缺了哪一样，会在加实现、换平台、开编译、升版本中的哪个时候暴露
flowchart LR
    M1["<b>契约没有参考实现</b>"]
    M5["<b>测试不成体系</b>"]
    M2["<b>选择写进了实现</b>"]
    M3["<b>选择写进了模型代码</b>"]
    M4["<b>实现绕过编译器接口</b>"]
    M6["<b>交付绑死版本</b>"]
    E1["<b>加一个实现时</b><br/>• 只能和老 kernel 对拍<br/>• 阈值各写各的，误差算不算 bug 没有定论"]
    E2["<b>换一个平台时</b><br/>• kernel 里的 if 配不了、看不到<br/>• 每个模型文件都要改"]
    E3["<b>开编译或 CUDA Graph 时</b><br/>• 没有能融合的版本、没有 Fake 实现<br/>• 报错、断图或捕获失败"]
    E4["<b>升 PyTorch 版本时</b><br/>• 扩展要重编、重新发布"]
    M1 --> E1
    M5 --> E1
    M2 --> E2
    M3 --> E2
    M1 --> E3
    M4 --> E3
    M6 --> E4
```

六样东西少了任何一样，问题不会马上出现，但会在图右边这几个时候出现：加实现、换平台、开编译、升版本。逐项的样子和后果：

| 缺了什么 | 典型样子 | 后果 |
|---|---|---|
| 契约没有参考实现 | 第一个 CUDA kernel 就是定义，没有 PyTorch 原语写的版本 | 新实现只能和老 kernel 对拍，老 kernel 的 bug 成了契约；没有可以回退的实现；编译器拿不到能融合的版本；也没有现成的 Fake 实现 |
| 选择写进了实现 | kernel 的 launch 函数里 `if (sm >= 90) launch_a(); else launch_b();` | 无法配置、无法观测；CI 只覆盖碰巧走到的那条分支；选择结果不进编译缓存键 |
| 选择写进了模型代码 | 模型文件里 `if current_platform.is_rocm(): ...` | 每加一个平台要改所有模型文件 |
| 实现绕过编译器接口 | 返回张量的后端算子没有 Fake 路径；在 forward 里直接调用 ctypes 加载的函数 | 编译时可能报错或[断图](# "tip: graph break：Dynamo 遇到录不进图的调用时，把模型切成两张图，中间那段回到 eager 执行；切开处前后的运算不能融合。")；CUDA Graph 捕获也可能失败 |
| 测试不成体系 | 每个 kernel 的测试由作者自由发挥，阈值各写各的 | 同一个 dtype 在不同测试里阈值差十倍，「这个误差算不算 bug」没有统一答案 |
| 交付绑死版本 | 扩展直接使用 libtorch 的 C++ 类 | PyTorch 每升一个版本，扩展都要重编、重新发布 |

表：缺少某个组成部分时的典型样子与后果

成熟的框架里也能找到这些痕迹，而且框架自己通常知道：`CustomOp.maybe_compile` 的注释提醒，不透明算子内部即使编译了 `forward_native`，也得不到跨算子的融合，所以不透明的算子应该尽量拆开。

## 九、本文小结

1. **三种入口**：C++ / CUDA 写的 kernel 注册成 PyTorch 算子（`torch.ops._C.silu_and_mul`）；Triton kernel 本身是 Python 对象，直接调；外部库 import 它的包。必须注册的情况有两种：kernel 是 C++ 写的，Python 调不到；或者要让它带着 schema 作为一个节点进编译图。
2. **一个算子交六样**：契约（schema 与参考实现）、实现（挂在 DispatchKey 上的函数和它启动的 kernel）、与编译器的接口（Fake 实现）、选择、测试、交付。
3. **schema 写明谁会被改写**：`Tensor! result` 加 `-> ()` 是调用者分配输出，调用者能决定输出放在哪；函数式写法由算子自己分配，编译器更容易处理。
4. **Dispatcher 按张量的身份查表**：一行一个算子，一列一个键，一格一个函数。它不管哪个实现更快，同一种设备上有几个实现时，要由上面的一层来选。
5. **Fake 实现**：只改写参数、没有返回值的算子不用写；返回新张量、又只挂了后端键的必须写，否则追踪时报错。
6. **`CustomOp` 构造时选一次**：先按类名查 `op_registry_oot`，再看 `custom_ops` 启不启用，启用了按平台取一个 `forward_*`，存进 `_forward_method`。前向时直接调它。
7. **默认值跟着「开没开编译」变**：开编译时 `custom_ops` 打底是 `none`，走 `forward_native`，交给编译器融合；不开编译时是 `all`，走手写 kernel。
8. **vLLM IR 已弃用**，留下来的是两条做法：拿一份原语写的参考实现当基准；实现自己声明能力，选择的一方按顺序取第一个能用的。
9. **测试先断言选中的是谁，再比数值**：默认配置下 `layer(x)` 选中的是 `forward_native`，不打开 `custom_ops` 就测不到手写 kernel。数值比对挡算错，对选择的断言挡转发和能力声明的错，`opcheck` 挡登记和编译期元数据的错。
10. **stable ABI** 让 `.so` 不随 PyTorch 版本重编：属性都经 libtorch 导出的 C 函数去读，不把字段偏移编进自己的机器码。
11. **别的算子**绑了权重布局、KV cache、通信或反向，在这六样上各加几项；绑的东西也决定了最晚什么时候必须定下用哪个实现。

**落地顺序**：

1. 先写 `forward_native`，用原语，它是契约、兜底，也是测试的基准；
2. kernel 是 C++ 写的，在 `csrc/torch_bindings.cpp` 加一行 `ops.def` 和一行 `ops.impl`；是 Triton 写的，直接在 `forward_cuda` 里调；
3. 算子返回新张量时补 Fake 实现；
4. 写 `CustomOp` 子类，用 `@CustomOp.register` 登记名字，`forward_cuda` 里分配输出并调 kernel；
5. 写测试：把 `custom_ops` 设成 `["none", "+名字"]`，断言选中了自己的方法，与 `forward_native` 按数据类型的容忍度比，再对 PyTorch 算子跑 `opcheck`；
6. 开编译和不开编译各跑一遍模型，确认默认值选到的是想要的那个。

## 十、自测

1. `SwigluStepAndMul.forward_cuda` 用的 Triton kernel `_swiglustep_and_mul_kernel` 注册成 PyTorch 算子了吗？Python 里怎样调到它？什么情况下一个 kernel 才需要注册成 PyTorch 算子？

   <details markdown="1"><summary>答案</summary>
   没有注册。`@triton.jit` 修饰过的 kernel 本身是一个 Python 对象，`swiglustep_and_mul_triton` 里用 `_swiglustep_and_mul_kernel[grid](…)` 直接启动它。需要注册的情况有两种：kernel 是 C++ / CUDA 写的，Python 调不到；或者要让它带着 schema 作为一个节点出现在 `torch.compile` 的图里。
   </details>

2. `_C::rms_norm` 的 schema 是 `rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()`。`!`、`?`、`-> ()` 各表示什么？调用之前调用者要先做什么？

   <details markdown="1"><summary>答案</summary>
   `!` 表示这个参数会被原地写入，`?` 表示可以传 `None`，`-> ()` 表示没有返回值。结果写进第一个参数 `result`，所以调用者要先把它分配好，例如 `out = torch.empty_like(x)`。
   </details>

3. 装的是 CUDA 版的 vLLM，把一个 CPU 上的张量传给 `torch.ops._C.silu_and_mul` 会怎样？为什么？

   <details markdown="1"><summary>答案</summary>
   Dispatcher 报错，说这个算子在 CPU 后端上没有实现。`csrc/torch_bindings.cpp` 只在 `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops)` 块里给它挂了 `CUDA` 这一格，没有往 `CPU` 键或别名键上注册，CPU 那一格是空的。
   </details>

4. `_C::silu_and_mul` 没有写 Fake 实现，开编译时为什么不出错？如果把它的 schema 改成函数式的 `silu_and_mul(Tensor input) -> Tensor`，实现仍只挂在 `CUDA` 键上，还能不写吗？

   <details markdown="1"><summary>答案</summary>
   它只改写 `result` 的数据，不改元数据，也没有返回值；PyTorch 2.14.0 的 FakeTensor 路径可以直接返回 `None`。仍然只挂 `CUDA` 键的函数式版本不再符合这个条件：它要返回新张量，必须另有能推导输出元数据的实现，比如用 `torch.library.register_fake` 注册一个，否则追踪和 `test_faketensor` 都会失败。
   </details>

5. CUDA 平台上开编译时，编译器在图里看到的 attention 是什么？它看得出后端是 FlashAttention 还是 FlashInfer 吗？

   <details markdown="1"><summary>答案</summary>
   看到的是一个不透明的自定义算子节点 `torch.ops.vllm.unified_attention_with_output`：`vllm/model_executor/layers/attention/attention.py` 用 `direct_register_custom_op` 把整个 attention 的前向登记成它，声明它改写 `output` 和 `output_block_scale`。看不出后端：调哪个库都在这个算子的函数体里。
   </details>

6. `CustomOp` 在什么时候选方法？一次前向里 `forward` 做几次平台判断？外部平台想换掉 `SiluAndMul`，往哪张表里填，键是什么？

   <details markdown="1"><summary>答案</summary>
   构造时：`CustomOp.__init__` 调 `dispatch_forward`，把选中的方法存进 `self._forward_method`，一个层实例只选一次。前向里 0 次：`forward` 只有一行，直接调 `self._forward_method`。外部平台用 `register_oot` 填 `op_registry_oot`，键是类名 `SiluAndMul`，不是注册名 `silu_and_mul`。
   </details>

7. H100 上用 vLLM 的默认配置，`SiluAndMul` 选中哪个方法？加 `--enforce-eager` 呢？想在开编译时仍用手写 kernel，怎么配？

   <details markdown="1"><summary>答案</summary>
   默认开编译，`custom_ops` 默认 `none`，选中 `forward_native`，原语交给 Inductor 融合。加 `--enforce-eager` 后 `custom_ops` 默认 `all`，按平台选中 `forward_cuda`，调 `torch.ops._C.silu_and_mul`。开编译时想用手写 kernel：`--compilation-config '{"custom_ops": ["none", "+silu_and_mul"]}'`，编译出的图里它是一个不透明的调用。
   </details>

8. H100 上不开编译，输入是 bf16、`weight` 是 fp32。这一次 RMSNorm 最后由哪个实现算？

   <details markdown="1"><summary>答案</summary>
   `native`，也就是参考实现的那串原语。不开编译时 `rms_norm` 的优先级表是 `vllm_c, native`；`vllm_c` 要求 `weight` 与输入是同一种数据类型，这组参数它不接，轮到下一个 `native`，原语逐个经过 Dispatcher 的 CUDA 格执行。
   </details>

9. 你给一个新的 CUDA kernel 写了 `CustomOp` 子类，测试里构造层、比较 `layer(x)` 和 `layer.forward_native(x)`，用的是默认配置，全部通过。这能说明 kernel 算对了吗？

   <details markdown="1"><summary>答案</summary>
   不能。默认配置开编译，`custom_ops` 打底是 `none`，`layer(x)` 选中的就是 `forward_native`，两边是同一份代码。要先把 `custom_ops` 设成 `["none", "+你的算子名"]`，断言 `layer._forward_method == layer.forward_cuda`，再比数值。
   </details>

10. 一个新实现在 bf16 上对某个元素算出 1.875，参考实现的输出是 1.859375（1 到 2 之间 bf16 相邻两个数相差 0.0078125）。这个元素能通过和参考实现的比对吗？差几格？

    <details markdown="1"><summary>答案</summary>
    能通过。差值 0.015625，是 2 格；bf16 的容忍度是 $$10^{-3} + 1.6 \times 10^{-2} \times 1.859375 = 0.03075$$，0.015625 在范围内。`rms_norm` 只对 fp16 放宽过容忍度，bf16 用默认值。
    </details>

[^q0]: 三种入口。C++ / CUDA 写的 kernel 注册成 PyTorch 算子，Python 里是 `torch.ops.<命名空间>.<名字>`，例如 `torch.ops._C.silu_and_mul`；Triton 这类 Python DSL 写的 kernel 本身是 Python 对象，`kernel[grid](…)` 直接调，例如 `SwigluStepAndMul.forward_cuda` 用的 `_swiglustep_and_mul_kernel`；外部库有自己的 Python 包，import 后调它的函数，例如 `flashinfer` 的 attention wrapper。需要注册成 PyTorch 算子的情况只有两种：kernel 是 C++ / CUDA 写的；或者要让它带着 schema 作为一个节点出现在 `torch.compile` 的图里，后一种情况下 Python 函数也要登记，vLLM 用 `direct_register_custom_op` 或 `torch.library.triton_op`。详见[第二章](#二python-怎样调到一个-kernel)。

[^q1]: 五样。schema：一行字符串，写在 `csrc/torch_bindings.cpp` 的 `STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops)` 块里。`CUDA` 这个 DispatchKey 上的实现：C++ 函数 `silu_and_mul` 和它启动的 `act_and_mul_kernel` 在 `csrc/activation_kernels.cu`，挂到 `CUDA` 键的那一行在 `csrc/torch_bindings.cpp` 的 `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops)` 块里。Fake 实现：没有单独写，它只改写参数、没有返回值，PyTorch 按空操作处理。测试：`tests/kernels/core/test_activation.py`。交付：`CMakeLists.txt` 里的 `_C_stable_libtorch` 扩展，编成 `.so` 打进 wheel，`vllm/platforms/cuda.py` 导入它时登记进 Dispatcher。第六样「选择」在 PyTorch 算子之外，是 vLLM 的 `CustomOp`。详见[第三章](#三注册成-pytorch-算子)和[第七章](#七交付sowheel-与-stable-abi)。

[^q2]: 构造时定：`CustomOp.__init__` 调 `dispatch_forward` 选一个方法存进 `self._forward_method`，之后每次 `forward` 直接调它。`custom_ops` 没启用 `silu_and_mul` 时（开编译时的默认），任何平台都是 `forward_native`。启用时（不开编译时的默认）：CUDA 是 `forward_cuda`，调 `torch.ops._C.silu_and_mul`；ROCm 是 `forward_hip`，基类里它转调 `forward_cuda`；CPU 是 `forward_cpu`，POWERPC 上转调 `forward_cuda`，其余转调 `forward_native`。详见[第四章第 2 节](#2-注册构造时选方法调用)和[第 3 节](#3-每个平台的方法里写什么)。

[^q3]: 证据是和参考实现的比对全部通过。同一组输入，新实现的输出与参考实现逐元素相差不超过 atol + rtol × 基准值（bf16 默认是 1e-3 和 1.6e-2），而且测试要先断言选中的确实是这个新实现。中间有选择层时，经过选择调用与直接调用逐位相同，不支持的参数被拒绝。另有 `opcheck` 检查 schema、Fake 实现和真实实现三者一致。v0.35.0 的 `test_impls` 把 `rms_norm` 的比对参数化到三种数据类型、六种 token 数、五种隐藏维度、两种 epsilon 上。详见[第六章](#六测试与验收)。
