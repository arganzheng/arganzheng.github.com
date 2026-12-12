---
layout: post
series: operator-engineering
title: "算子工程（01）：一个算子的构成"
subtitle: "Anatomy of an Operator: Contract, Implementations, Dispatch, Compiler Interface, Tests and Delivery"
tags: [Operator, Kernel, PyTorch, vLLM, Architecture, AI-Infra]
catalog: true
---

[《算子工程：从一个 kernel 到算子库生态》](/operator-engineering-from-kernel-to-library-ecosystem.html)的总纲说，这个系列先讲一个算子本身，再讲一类负载、一个框架、整个生态。这一篇是起点：拿一个最常见的算子，把它拆开，看一个工业级算子除了 kernel 之外还由哪些东西组成。

例子是 vLLM v0.28.0 里 Llama 解码层的第一行：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer.forward 的第一层归一化（v0.28.0）"
hidden_states = self.input_layernorm(hidden_states)
```

`input_layernorm` 是一个 [RMSNorm](# "tip: Root Mean Square Layer Normalization，均方根归一化：x / sqrt(mean(x²) + eps) × weight。Llama 一族每层用两次。")。这一行最终会在 GPU 上跑一个 kernel，但在那之前，它要经过一个按平台分派的模块、一份用 Python 写成的参考语义、一张实现优先级表、一个参数检查函数，开了编译还要经过一个把算子替换成具体实现的编译 pass。本文的核心问题是：

> **vLLM v0.28.0 里一次 RMSNorm 调用，从模型代码到 CUDA kernel 依次经过哪几样东西？[^q0] 一个新 provider 的签名比参考实现多了一个带默认值的参数，会在什么时候、以什么方式失败？[^q1]**

> **一个算子不只是一个 kernel。kernel 只是「实现」这一样，另外还有契约、选择、与编译器的接口、测试和交付五样，缺任何一样，这个算子都没法在框架里长期维护。**

## 一、总览

本文按**一个算子由哪几样东西组成**来组织。第二章先跟着这一行代码走完全程，把途经的对象都点一遍名；第三到第八章把这些对象归成六个组成部分，一章讲一个，两两一组：定义（契约、实现）、运行（选择、与编译器的接口）、保证（测试、交付）；第九章换到 PyTorch，看同样的六样东西在训练框架里各是什么，缺了哪一样会出什么问题。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一次 RMSNorm 调用拆出六个组成部分
flowchart TB
    C2["<b>一次调用的全过程（第二章）</b><br/>• 不开编译：CustomOp → IR 算子 → vllm_c → CUDA kernel<br/>• 开编译：IR 算子节点 → lowering pass → Inductor 融合"]
    subgraph GD["定义：契约与实现（第三、四章）"]
        direction TB
        C3["<b>契约（第三章）</b><br/>• 名字、schema<br/>• 参考语义、容忍度"]
        C4["<b>实现（第四章）</b><br/>• 四个 provider<br/>• 注册时的检查"]
        C3 -- "按契约写实现" --> C4
    end
    subgraph GR["运行：选择与编译器接口（第五、六章）"]
        direction TB
        C5["<b>选择（第五章）</b><br/>• 两次分发<br/>• 装表与 dispatch 循环"]
        C6["<b>与编译器的接口（第六章）</b><br/>• Fake 实现、lowering pass<br/>• 编译缓存键"]
        C5 -- "编译期也要选" --> C6
    end
    subgraph GK["保证：测试与交付（第七、八章）"]
        direction TB
        C7["<b>测试（第七章）</b><br/>• 容忍度表、输入生成器<br/>• 与参考实现自动比对"]
        C8["<b>交付（第八章）</b><br/>• STABLE_TORCH_LIBRARY<br/>• _C_stable_libtorch 与 stable ABI"]
        C7 -- "验证过的怎样发出去" --> C8
    end
    C9["<b>串起来（第九章）</b><br/>• PyTorch 里的同一套组成部分<br/>• 缺一样会怎样"]
    C2 -- "先看它是什么" --> C3
    C4 -- "多个实现里挑一个" --> C5
    C6 -- "选中的实现对不对" --> C7
    C8 -- "换一个框架检验" --> C9
    classDef map fill:#f5f5f5,stroke:#616161
    classDef def fill:#fff3e0,stroke:#b45309
    classDef run fill:#e3f2fd,stroke:#1565c0
    classDef keep fill:#e8f5e9,stroke:#2e7d32
    class C2,C9 map
    class C3,C4 def
    class C5,C6 run
    class C7,C8 keep
```

**说明**：

- **一次调用的全过程**：同一行代码走两遍，不开编译时一路到 CUDA kernel，开编译时到 Inductor 生成的 Triton kernel；两条路径共用的对象，就是后面六章的主角（[第二章](#二一次调用的全过程)）。
- **定义 ① 契约**：这个算子是什么：参考实现就是语义，schema 从签名推出，容忍度按数据类型给（[第三章](#三契约名字schema参考语义容忍度)）。
- **定义 ② 实现**：同一契约下有哪些做法：四个 provider，`supported` 与 `supports_args` 分开声明能力，以及注册时的检查（[第四章](#四实现同一契约下的四个-provider)）。
- **运行 ① 选择**：这一次用哪个做法：外层 PyTorch 的 DispatchKey 按张量的身份选，vLLM 的优先级表按策略再选一次（[第五章](#五选择两次分发)）。
- **运行 ② 与编译器的接口**：编译器怎样看见它：Fake 实现、`VllmIRLoweringPass` 的替换、编译缓存键（[第六章](#六与编译器的接口)）。
- **保证 ① 测试**：怎样证明换了实现还对：容忍度表、输入生成器，`test_impls` 与参考实现自动比对（[第七章](#七测试与参考实现自动比对)）。
- **保证 ② 交付**：怎样把二进制发到用户机器上：`STABLE_TORCH_LIBRARY` 注册、`_C_stable_libtorch` 扩展与 stable ABI（[第八章](#八交付从-c-源码到-torchops_crms_norm)）。
- **串起来**：把六个组成部分放到 PyTorch 里对照，并列出缺一样时的后果（[第九章](#九串起来)）。

六个组成部分在 `rms_norm` 里各是什么、由谁写、什么时候起作用：

| 组成部分 | 回答的问题 | `rms_norm` 里是什么 | 谁写 | 什么时候起作用 |
|---|---|---|---|---|
| 契约 | 它算什么、什么样的输出算对 | `vllm/ir/ops/layernorm.py` 里的参考实现<br/>由它推出的 schema<br/>按数据类型的容忍度 | vLLM IR 的维护者 | 导入模块时（`@register_op`） |
| 实现 | 在某块硬件上怎么算 | `native`、`vllm_c`、`oink`、`aiter` 四个 provider | kernel 作者、硬件厂商、插件作者 | 导入 `vllm.kernels` 时（`register_impl`） |
| 选择 | 这一次用哪个实现 | 平台给的默认优先级表<br/>`supported` 与 `supports_args`<br/>外面一层 `CustomOp.dispatch_forward` | 平台维护者给默认值，部署者可以覆盖 | worker 启动时装表；每次调用或编译时选 |
| 与编译器的接口 | 编译器能不能把它留在图里、换成具体实现 | Fake 实现、`VllmIRLoweringPass`、编译缓存键 | 编译集成的维护者 | `torch.compile` 时 |
| 测试 | 怎样证明一个新实现是对的 | 容忍度表、输入生成器、`test_impls`、`opcheck` | 框架提供基础设施，实现作者补用例 | CI |
| 交付 | C++ / CUDA 代码怎样到达用户的机器 | `STABLE_TORCH_LIBRARY` 注册、`_C_stable_libtorch` 扩展 | 构建与发布的负责人 | 构建 wheel 时 |

Table: 一个算子的六个组成部分在 rms_norm 里的对应物

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一次调用的全过程 | 不开编译的路径<br/>开编译的路径<br/>两条路径的分叉点 |
| 三 | 契约 | 参考实现就是语义<br/>`@register_op` 做的四件事<br/>schema 怎样从签名推出来<br/>原地修改的重载 |
| 四 | 实现 | 四个 provider<br/>`supported` 与 `supports_args` 为什么分开<br/>注册时的检查 |
| 五 | 选择 | PyTorch 的 DispatchKey<br/>vLLM 的优先级表：装表与 dispatch 循环<br/>热路径上的开销 |
| 六 | 与编译器的接口 | Fake 实现<br/>`VllmIRLoweringPass` 的替换<br/>编译缓存键<br/>原地实现怎样保持函数式语义 |
| 七 | 测试 | 容忍度表<br/>输入生成器<br/>`test_impls` 做的三项比对 |
| 八 | 交付 | `STABLE_TORCH_LIBRARY`<br/>`_C_stable_libtorch`<br/>stable ABI 换来什么 |
| 九 | 串起来 | PyTorch 里的同一套组成部分<br/>缺一样会怎样 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、一次调用的全过程

这一章不展开任何细节，只把 `self.input_layernorm(hidden_states)` 落到 kernel 之前经过的对象按顺序列出来。vLLM 有两种运行方式，这一行在两种方式下走的路不一样。

### 1. 不开编译的路径

用 `--enforce-eager` 启动时，vLLM 不调用 `torch.compile`，模型代码逐行在 Python 里执行。`input_layernorm` 是 `vllm/model_executor/layers/layernorm.py` 里的 `RMSNorm`：

```python title="vllm/model_executor/layers/layernorm.py：RMSNorm 的两个 forward（v0.28.0，节选）"
@CustomOp.register("rms_norm")
class RMSNorm(CustomOp):
    def forward_native(self, x, residual=None):
        if residual is None:
            # !ref ir-call +5
            return ir.ops.rms_norm(
                x,
                self.weight.data if self.pass_weight else None,
                self.variance_epsilon,
                self.variance_size_override,
            )
        else:
            # !ref ir-inplace
            return ir.ops.fused_add_rms_norm.maybe_inplace(
                x,
                residual,
                self.weight.data if self.pass_weight_add else None,
                self.variance_epsilon,
                self.variance_size_override,
            )

    def forward_cuda(self, x, residual=None):
        # !ref bi-branch
        if envs.VLLM_BATCH_INVARIANT:
            ...
            return rms_norm_batch_invariant(...)

        return self.forward_native(x, residual)
```

节选省略了 `__init__`、`forward_xpu` 和批不变分支里的参数准备，类型注解也去掉了。

**说明**：

- `RMSNorm` 继承 `CustomOp`。`CustomOp` 是 vLLM 用来「同一个层、按平台走不同方法」的基类：层构造时，它的 `dispatch_forward` 决定这个实例以后一直调用哪个方法。不开编译时 `custom_ops` 默认是 `all`（全部启用），在 CUDA 上选中的是 `forward_cuda`；
- `forward_cuda` 只多做一件事：[批不变模式](#bi-branch)打开时走另一个 kernel（这个模式在[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)一篇讲）。没打开就调 `forward_native`；
- `forward_native` [调用的是 `ir.ops.rms_norm`](#ir-call)，一个 vLLM IR 算子。带残差的第二次归一化调用的是 [`fused_add_rms_norm.maybe_inplace`](#ir-inplace)，第三章第 4 节讲它。

`ir.ops.rms_norm(...)` 之后的路径，源码分散在 `vllm/ir/op.py`、`vllm/kernels/vllm_c.py`、`csrc/libtorch_stable/` 三处，按调用顺序是：

1. `IrOp.__call__`：不开编译时 torch wrap 默认关闭，直接调用 `IrOp._inner_call`，**不经过 PyTorch 的 Dispatcher**；
2. `IrOp.dispatch`：按优先级表 `["vllm_c", "native"]` 逐个检查，`vllm_c` 的参数检查通过，选中它；
3. `vllm_c` 这个 provider 的函数体：分配输出张量，调用 `torch.ops._C.rms_norm(output, x, weight, epsilon)`；
4. `torch.ops._C.rms_norm` 是一个 PyTorch 算子，这里才第一次进入 PyTorch 的 Dispatcher，按 CUDA 这个 DispatchKey 找到 `_C_stable_libtorch` 扩展里注册的 C++ 函数；
5. C++ 函数启动 `csrc/libtorch_stable/layernorm_kernels.cu` 里的 CUDA kernel。

### 2. 开编译的路径

vLLM 在 CUDA 上的默认配置是开编译：`torch.compile` 用 Inductor 后端，编译模式为 `VLLM_COMPILE`。这时有两个默认值变了：

- `custom_ops` 默认是 `none`，`RMSNorm` 这个 `CustomOp` 被关掉，`dispatch_forward` 直接返回 `forward_native`，`forward_cuda` 里的批不变检查不再经过；
- torch wrap 默认打开，`IrOp.__call__` 调用的是一个真正的 PyTorch 算子 `torch.ops.vllm_ir.rms_norm`。

同一行代码于是变成下面的样子：

1. Dynamo 追踪模型时，把 `torch.ops.vllm_ir.rms_norm` 记成图里的一个节点，靠这个算子的 Fake 实现推出输出的形状和数据类型，不打断图；
2. vLLM 的编译 pass `VllmIRLoweringPass` 找到这个节点，用节点参数的 Fake 张量调用 `IrOp.dispatch`。开编译时 CUDA 的默认优先级表是 `["native"]`，选中 `native`；
3. pass 把 `native` 的函数体追踪成一串 PyTorch 原语（转 fp32、平方、求均值、`rsqrt`、乘），替换掉这个节点；
4. Inductor 把这串原语和前后的加残差、量化等操作一起融合，生成一个 Triton kernel。

### 3. 两条路径的分叉点

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一行 self.input_layernorm(x) 在两种运行方式下经过的对象
flowchart TB
    M["<b>self.input_layernorm(x)</b>"]
    subgraph EAGER["不开编译（--enforce-eager）"]
        direction TB
        E1["<b>CustomOp.dispatch_forward</b><br/>• custom_ops = all，选中 forward_cuda<br/>• 检查批不变模式"]
        E2["<b>ir.ops.rms_norm</b><br/>• torch wrap 关闭，直接 _inner_call"]
        E3["<b>IrOp.dispatch</b><br/>• 优先级表 vllm_c, native<br/>• 选中 vllm_c"]
        E4["<b>torch.ops._C.rms_norm</b><br/>• PyTorch Dispatcher 按 CUDA 键查表"]
        E5["<b>CUDA kernel</b><br/>• layernorm_kernels.cu"]
        E1 -- "调用 forward_native" --> E2
        E2 -- "选实现" --> E3
        E3 -- "provider 函数体" --> E4
        E4 -- "启动" --> E5
    end
    subgraph COMPILE["开编译（Inductor + VLLM_COMPILE，默认）"]
        direction TB
        G1["<b>CustomOp.dispatch_forward</b><br/>• custom_ops = none，直接用 forward_native"]
        G2["<b>torch.ops.vllm_ir.rms_norm</b><br/>• torch wrap 打开<br/>• Dynamo 用 Fake 实现记成图节点"]
        G3["<b>VllmIRLoweringPass</b><br/>• 用 Fake 张量调用 IrOp.dispatch<br/>• 优先级表 native，选中 native"]
        G4["<b>一串 PyTorch 原语</b><br/>• 替换掉原来的节点"]
        G5["<b>Triton kernel</b><br/>• Inductor 与前后操作融合生成"]
        G1 -- "调用 ir.ops.rms_norm" --> G2
        G2 -- "编译时" --> G3
        G3 -- "追踪 native 的函数体" --> G4
        G4 -- "融合、代码生成" --> G5
    end
    M --> EAGER
    M --> COMPILE
```

**说明**：

- 两条路径在模型代码和 kernel 之间各有五站，名字不同，但都绕不开同一个 `IrOp` 对象：它的参考实现、它的 provider 登记簿、它的优先级表、它的 `dispatch` 方法；
- 不开编译时，选择发生在**每一次调用**里；开编译时，选择发生在**编译期**，运行时只剩下 Inductor 生成的 kernel；
- 同一块 H100 上，两种运行方式默认跑的不是同一个 RMSNorm kernel：一个是手写的 CUDA kernel，一个是 Inductor 生成的 Triton kernel。为什么开编译时默认选参考实现，是[《算子的实现路线》](/operator-implementation-routes.html)一篇的问题，本文只需要知道这个选择由一张优先级表决定。

{% include anim.html name="anatomy-of-an-operator-dispatch-steps" title="同一行 RMSNorm 调用两次：不开编译每次都选、开编译只在编译期选一次的逐步演示" %}

两条路径共用的对象，按职责分成六类，就是本文的六个组成部分。下面一章讲一个。

## 三、契约：名字、schema、参考语义、容忍度

契约回答「这个算子算什么、什么样的输出算对」。vLLM 把 `rms_norm` 的契约写成了一个普通的 Python 函数。

### 1. 参考实现就是语义

```python title="vllm/ir/ops/layernorm.py：rms_norm 的契约（v0.28.0，节选）"
@register_op
def rms_norm(
    x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None = None
) -> Tensor:
    """Weighted root-mean-square layer normalization"""
    # !ref fp32 +1
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    x_var = x if variance_size is None else x[..., :variance_size]
    variance = x_var.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + epsilon)
    if weight is not None:
        x = x.to(weight.dtype) * weight
    # !ref back
    return x.to(orig_dtype)


# !ref tol
rms_norm.override_tolerance(torch.float16, atol=1e-2, rtol=2e-3)
```

节选省略了同一文件里的输入生成器（第七章讲）和 `fused_add_rms_norm` 的定义。

**说明**：

- 函数体就是这个算子的语义：[先转成 fp32](#fp32) 再算方差，`variance_size` 不为空时只对前 `variance_size` 维求方差，乘完权重后[转回输入的数据类型](#back)。这些细节没有写在任何文档里，也不需要写：**任何实现「对不对」，都是拿它的输出和这段代码的输出比**；
- [最后一行](#tol)给 float16 单独放宽容忍度，第七章讲为什么；
- 同一个文件就是契约的全部：名字（函数名）、参数与返回值（签名）、语义（函数体）、容忍度（`override_tolerance`）。

### 2. `@register_op` 做的四件事

`@register_op` 用这个函数构造一个 `IrOp` 对象，登记到 `IrOp.registry` 里。`IrOp.__init__` 做了四件事：

1. 用 PyTorch 的 `torch.library.infer_schema` 从函数签名推出 schema 字符串，存进 `_schema_str`。后来注册的任何实现，都必须推出**逐字相同**的 schema；
2. 把这个函数登记为名叫 `native` 的实现，`supported=True`、`supports_args=None`，表示任何平台、任何参数都能用；
3. 在 `vllm_ir` 命名空间下定义一个 PyTorch 算子 `torch.ops.vllm_ir.rms_norm`：实现挂在 `CompositeExplicitAutograd` 这个 DispatchKey 上，Fake 实现默认就用 `native` 本身；
4. 留出容忍度（`_tolerance_overrides`）和输入生成器（`_input_generator`）两个槽位给测试用。

另外还有两条约定：

- 参数名以 `x` 开头的被当作激活（activation），`rms_norm` 里是 `x`，`fused_add_rms_norm` 里是 `x` 和 `x_residual`。原地修改的重载只允许修改激活；
- 参数不能是只能按关键字传的（keyword-only），否则构造时就抛 `ValueError`。源码给的理由是编译 pass 替换节点时不允许带关键字参数。

### 3. schema 怎样从签名推出来

PyTorch 的 schema 是一种描述算子签名的小语言，Dispatcher、Dynamo、Inductor 都读它。`infer_schema` 按固定的规则把 Python 注解翻译过去：

| Python 参数 | schema 里的写法 | 规则 |
|---|---|---|
| `x: Tensor` | `Tensor x` | 张量 |
| `weight: Tensor \| None` | `Tensor? weight` | 可以为空的类型加 `?` |
| `epsilon: float` | `float epsilon` | 浮点数 |
| `variance_size: int \| None = None` | `SymInt? variance_size=None` | Python 的 `int` 写成 `SymInt`（可以是符号整数，编译时形状可能是符号）；默认值原样写进去 |
| 返回值 `-> Tensor` | `-> Tensor` | 一个张量输出 |

Table: rms_norm 的 Python 签名与推出的 schema

合起来，`rms_norm` 的契约 schema 是：

```text title="由 infer_schema 的映射规则推出的 rms_norm schema"
(Tensor x, Tensor? weight, float epsilon, SymInt? variance_size=None) -> Tensor
```

注意这个 schema 里**没有感叹号**：IR 算子是函数式的，不修改任何输入，输出是新分配的张量。对照第八章要讲的 C++ 算子 `torch.ops._C.rms_norm`：

```text title="csrc/libtorch_stable/torch_bindings.cpp 里 _C::rms_norm 的 schema（v0.28.0）"
rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()
```

`Tensor!` 表示这个参数会被原地写入，`-> ()` 表示没有返回值：调用者先分配好 `result`，kernel 把结果写进去。两份 schema 描述的是同一个计算，一份给编译器看（函数式，便于分析和融合），一份给 kernel 用（调用者管内存，省一次分配）。**契约层的 schema 是函数式的，实现层的 schema 可以不是**，第四章的 `vllm_c` provider 就是在两者之间做转换的那层胶水。

### 4. 原地修改的重载

模型里第二次及以后的归一化带着残差：`hidden_states, residual = self.input_layernorm(hidden_states, residual)`。这一步要先算 `x + residual`，把和存回 `residual`，再对和做 RMSNorm。手写 kernel 最省的做法是原地改写两个输入，不分配新张量。

可是契约要求函数式。vLLM 的办法是注册时加 `allow_inplace=True`：

```python title="vllm/ir/ops/layernorm.py：fused_add_rms_norm 的注册（v0.28.0，节选）"
@register_op(allow_inplace=True)
def fused_add_rms_norm(
    x: Tensor,
    x_residual: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    ...
```

这时构造出来的是 `IrOpInplace`，它比 `IrOp` 多一个 `maybe_inplace` 重载，schema 由同一个参考实现推出，只是把激活标成可写：

```text title="fused_add_rms_norm 的两个重载（由 infer_schema 的映射规则推出）"
默认重载：
(Tensor x, Tensor x_residual, Tensor? weight,
 float epsilon, SymInt? variance_size=None) -> (Tensor, Tensor)

maybe_inplace：
(Tensor(a0!) x, Tensor(a1!) x_residual, Tensor? weight,
 float epsilon, SymInt? variance_size=None) -> (Tensor, Tensor)
```

`Tensor(a0!)` 表示这个参数可能被原地写入，`a0` 是别名标记。调用 `maybe_inplace` 的人（这里是 `RMSNorm.forward_native`）承诺：调用之后不再使用 `x` 和 `x_residual` 原来的值。于是实现可以原地写，也可以不写，「maybe」就是这个意思。默认重载仍然是函数式的，第六章讲它怎样在原地实现之上保住函数式语义。

## 四、实现：同一契约下的四个 provider

实现回答「在某块硬件上怎么算」。`rms_norm` 在 `vllm/kernels/` 下另外注册了三个实现，vLLM 把每个实现叫一个 provider。

### 1. 四个 provider

`vllm_c` 的注册是最典型的写法：

```python title="vllm/kernels/vllm_c.py：把 C++ kernel 注册成 rms_norm 的一个 provider（v0.28.0，节选）"
GPGPU_DEVICE = CUDA_ALIKE or current_platform.is_xpu()

# !ref sa
rms_no_var_size = lambda x, weight, epsilon, variance_size=None: (
    variance_size is None and (weight is None or weight.dtype == x.dtype)
)

@ir.ops.rms_norm.register_impl(
    "vllm_c", supports_args=rms_no_var_size, supported=GPGPU_DEVICE
)
def rms_norm(
    x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None = None
) -> Tensor:
    assert variance_size is None
    # !ref glue +2
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    torch.ops._C.rms_norm(output, x, weight, epsilon)
    return output
```

节选省略了 ROCm 上把高维输入展平成二维的分支。

**说明**：

- [`supports_args`](#sa) 是一个和参考实现签名完全相同的函数，返回这组参数能不能用这个实现：C++ kernel 不支持 `variance_size`，也要求权重和输入同一种数据类型；
- [函数体](#glue)就是上一章说的胶水：先按函数式契约分配输出，再按 C++ 算子的「调用者管内存」约定把它传进去；
- 函数签名照抄参考实现，连 `variance_size: int | None = None` 这个它根本不支持的参数也照抄。原因在本章第 3 节。

四个 provider 放在一起：

| provider | 文件 | 最终调用 | `supported`：这个平台能不能用 | `supports_args`：这组参数能不能用 |
|---|---|---|---|---|
| `native` | `vllm/ir/ops/layernorm.py` | 一串 PyTorch 原语 | 恒为真 | 全部支持 |
| `vllm_c` | `vllm/kernels/vllm_c.py` | `torch.ops._C.rms_norm`（vLLM 自己的 CUDA kernel） | CUDA、ROCm、XPU | 没有 `variance_size`<br/>权重为空或与输入同 dtype |
| `oink` | `vllm/kernels/oink_ops.py` | `torch.ops.oink.rmsnorm`（外部插件注册的算子） | compute capability ≥ 10.0（Blackwell），且有插件注册了 `oink::rmsnorm` | 没有 `variance_size`<br/>权重不为空、连续、与输入同 dtype<br/>输入能不复制地看成二维，行步长满足对齐 |
| `aiter` | `vllm/kernels/aiter_ops.py` | `torch.ops.vllm_aiter.rms_norm`（AMD 的 [AITER](# "tip: AI Tensor Engine for ROCm，AMD 为 ROCm 提供的高性能算子库。") 库） | 装了 AITER | 没有 `variance_size`<br/>输入只能是 fp16 或 bf16<br/>权重为空或与输入同 dtype |

Table: rms_norm 的四个 provider（vLLM v0.28.0）

`oink` 的情况值得多看一眼：vLLM 不依赖 oink 这个包，`oink_ops.py` 的文件说明写着，外部插件通过 vLLM 的通用插件机制往 `oink::` 命名空间注册算子，注册了，这个 provider 就变成可用。**一个算子的实现可以来自引擎之外**，契约和选择机制都不用为它改一行。

![vLLM v0.28.0 中 rms_norm 的 IrOp 对象与四个 IrOpImpl](/img/in-post/anatomy-of-an-operator-irop-rms-norm.svg)

**说明**：

- 左边的 `IrOp` 是契约与选择的交汇点：`name`、`torch_op`、`_schema_str`、`_fake_fn` 属于契约和编译器接口，`impls` 是实现的登记簿，`_priority_impls` 是装表后的选择结果，`_tolerance_overrides` 和 `_input_generator` 属于测试；
- 右边四个 `IrOpImpl` 各带两道检查：`supported` 在注册时就算好，是一个布尔值；`supports_args` 是一个函数，每次选择时求值；
- 绿色的两个在 CUDA、不开编译的默认配置下进了优先级表；`oink`、`aiter` 已经登记，但不在表里，不会被选中。

### 2. `supported` 与 `supports_args` 为什么分开

两道检查都是「能不能用」，分开写是因为它们的求值时机和代价不同：

- `supported` 回答平台问题：这块硬件、这个库在不在。进程启动后不会变，注册时算一次，装表时就把不支持的过滤掉；
- `supports_args` 回答参数问题：这组张量的数据类型、形状、步长行不行。每次选择都要求值，所以要写得很便宜。

`register_impl` 的文档还规定了第三件事：任何依赖全局状态的启用逻辑（比如环境变量）都不该写在这两处，而要写进优先级表。文档没有写理由，从第六章的编译缓存键能看出一个：优先级表和 provider 源文件的哈希进缓存键；环境变量只有登记在 `vllm/envs.py` 里的才进（`envs.compile_factors()` 把它们算进哈希），provider 作者自己读的、没有登记的环境变量不进。启用逻辑写在 `supports_args` 里读这样一个环境变量，它一变，磁盘上的旧编译结果仍按原来的选择编出，就会用错实现。

### 3. 注册时的检查

`register_impl` 构造一个 `IrOpImpl`，构造函数在注册时就做完下面这些检查，任何一项不满足都当场抛异常：

1. 同一个 provider 名不能注册两次，也不能用保留的名字；
2. 实现函数用 `infer_schema` 推出的 schema，必须和参考实现的逐字相同。源码注释说这一项「管住了名字、类型和默认值」；
3. `supports_args` 不能有只能按关键字传的参数；
4. `supports_args` 的参数个数必须和参考实现相同；
5. `supports_args` 每个参数的名字和默认值必须和参考实现一一对应。源码注释给的理由是：签名一致，热路径上的分发就可以直接把参数原样转发，不用做任何适配。

第 2 项回答了本文的第二个核心问题。假设有人给 `rms_norm` 写了一个新 provider，签名多了一个调参用的 `block_size: int = 256`：

```python title="一个签名多了参数的 provider（示意）"
@ir.ops.rms_norm.register_impl("my_kernel", supported=True)
def rms_norm(x, weight, epsilon, variance_size=None, block_size=256):
    ...
```

`infer_schema` 推出的 schema 末尾多了一段 `SymInt block_size=256`，和参考实现的不同。`IrOpImpl.__init__` 的这几行在 `import` 这个模块时就会执行：

```python title="vllm/ir/op.py：IrOpImpl.__init__ 里的 schema 检查（v0.28.0）"
# Enforce the exact same schema as the native implementation.
# This takes care of names, types, and defaults.
schema = infer_schema(impl_fn, mutates_args=[])
if schema != op._schema_str:
    raise ValueError(
        f"Implementation for provider {provider} has schema '{schema}' which "
        f"does not match native schema '{op._schema_str}' for op {op.name}."
    )
```

**签名不一致在注册时失败，参数不支持在调用时回退**：前者是契约错了，越早暴露越好；后者是这个实现做不了这组参数，交给表里的下一个实现。`block_size` 这类调参的东西属于实现内部，应该写在函数体里或者调优配置里，不能扩进契约。

## 五、选择：两次分发

> **PyTorch 已经有 Dispatcher，vLLM 为什么还要在它上面再选一次？[^q2]**

### 1. PyTorch 按张量的身份选

PyTorch 的 Dispatcher 用 DispatchKey 选实现：每个输入张量带一组 DispatchKey（在哪种设备上、要不要求导、是不是 Fake 张量……），合并后取优先级最高的键，查表得到实现。机制在[《PyTorch 深度实践（06）：Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里讲过，这里只用它的两个性质：

- **按身份选，不按策略选**：键描述的是「这是什么张量」，不描述「这次用哪个 kernel 更快」。同一个 CUDA 张量，一个算子在 CUDA 键上只有一个实现；
- **后注册的覆盖先注册的**：一个键上只能挂一个实现，没有「排第几」。

对训练框架来说这通常够用：一个算子在一个设备上有一个实现，按形状挑算法的事交给 cuBLAS 内部的启发式。可 `rms_norm` 在同一块 H100 上有 `native` 和 `vllm_c` 两个能用的实现（Blackwell 上还有 `oink`），哪个更快取决于开不开编译，能不能用取决于参数。**DispatchKey 只能回答「这是什么张量」，回答不了「这次用哪个实现」**，所以 vLLM 在它上面又加了一层按策略选择的机制。

`torch.ops.vllm_ir.rms_norm` 自己也是 PyTorch 算子，只是实现挂在 `CompositeExplicitAutograd` 这一个键上：不管张量在哪个设备上，Dispatcher 都把调用交给 `IrOp._inner_call`，真正的选择在那里面做。

### 2. vLLM 按优先级表选

优先级表有三个来源，按顺序合并：

1. 部署者在 `KernelConfig.ir_op_priority` 里写的表，例如 `rms_norm=oink,vllm_c`；
2. 平台对象 `get_default_ir_op_priority` 给的默认表，追加在部署者的表后面（去掉重复的）；
3. 所有表最后都由装表逻辑保证以一个「什么参数都接」的实现结尾。

CUDA 平台的默认表是这样给的：

```python title="vllm/platforms/cuda.py：IR 算子的默认优先级（v0.28.0，节选）"
def get_default_ir_op_priority(cls, vllm_config):
    cc = vllm_config.compilation_config
    using_inductor = cc.backend == "inductor" and cc.mode != CompilationMode.NONE
    default = ["native"] if using_inductor else ["vllm_c", "native"]

    # TODO(Laurawly/luka): remove this env var,
    #  users can just use IR op priority directly
    rms_norm = default
    if envs.VLLM_USE_OINK_OPS:
        rms_norm = ["oink"] + default

    return IrOpPriorityConfig.with_default(
        default, rms_norm=rms_norm, fused_add_rms_norm=rms_norm
    )
```

worker 进程启动时，`WorkerBase.__init__` 调用 `ir_op_priority.set_default()`，把每张表装进对应的 `IrOp`。装表时 `_filter_priority_impls` 做一次过滤，规则是：

1. `supported` 为假的 provider 直接去掉；
2. 遇到第一个「支持全部参数」（`supports_args` 为空）的 provider，就把它放进去并截断，后面的不要了；
3. 一直没遇到，就在末尾补上 `native`，并告警一次「表里没有一个支持全部参数的实现」。

| 场景 | 装表前 | 过滤掉 | 装表后（`_priority_impls`） |
|---|---|---|---|
| H100，不开编译 | `vllm_c, native` | 无 | `vllm_c, native` |
| H100，开编译 | `native` | 无 | `native` |
| H100，设置了 `VLLM_USE_OINK_OPS=1` | `oink, vllm_c, native` | `oink`（H100 不是 Blackwell） | `vllm_c, native` |
| CPU 平台，部署者写了 `vllm_c` | `vllm_c` | `vllm_c`（`supported` 为假） | `native`（自动补上） |

Table: 四种场景下 rms_norm 的优先级表装表前后

所以**装好的表一定以一个什么参数都接的实现结尾**。这个保证让调用时的选择变成一个不会落空的循环：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：IrOp.dispatch 在一次调用时怎样挑实现
flowchart TB
    S["<b>IrOp.dispatch(x, weight, epsilon, variance_size)</b>"] --> E{"_priority_impls 是空的吗"}
    E -- "是：还没装表" --> N["返回 native，告警一次"]
    E -- "否" --> L["取表中下一个 provider"]
    L --> A{"supports_args(...) 为真吗"}
    A -- "是" --> R["返回这个 provider"]
    A -- "否：记一条 debug 日志" --> L
```

**说明**：

- 回到第二章不开编译的例子：表是 `vllm_c, native`，`x` 和 `weight` 都是 bf16、`variance_size` 为空，`vllm_c` 的检查通过，第一轮就返回；
- 假设把模型换成只对前一部分维度求方差的（`variance_size` 不为空），`vllm_c` 的检查不通过，循环走到 `native`，这次调用静默回退到参考实现，只留一条 debug 日志；
- 循环跑到表尾还没返回，只可能是装表逻辑有 bug，源码在这里抛 `RuntimeError`。

### 3. 热路径上的开销

不开编译时，这个循环在每一层、每一步都要跑一次。一个 32 层的 Llama 每步做 65 次 RMSNorm（每层两次，加上最后一层之后的一次），每次都要过一遍 `dispatch`。vLLM 为这条路径做了三处省开销的安排：

- `dispatch` 的文档字符串写着「在热路径上，必须快」：循环里只调用 `supports_args`，日志用惰性求值，非 debug 级别不格式化字符串；
- 第四章第 3 节的签名检查，让 `dispatch` 能把参数原样转给 `supports_args`，不做任何参数绑定；
- 不开编译时 torch wrap 默认关闭，`ir.ops.rms_norm(...)` 直接调用 `_inner_call`，跳过一次 PyTorch 自定义算子的分发。`CompilationConfig.ir_enable_torch_wrap` 的文档把这一点写成了关闭它的理由：避免 eager 模式下自定义算子的开销。

开编译时这些开销都不存在：选择在编译期做完，运行时的图里已经没有 `vllm_ir` 节点了。

### 4. 两层选择叠在一起

回到 `RMSNorm`：在 CUDA、不开编译时，`CustomOp.dispatch_forward` 先按平台选了 `forward_cuda`，`forward_cuda` 里按环境变量 `VLLM_BATCH_INVARIANT` 又选了一次，最后 `IrOp.dispatch` 按优先级表选 provider。要回答「这一次到底跑的是哪个 kernel」，得看三个地方。

`CustomOp` 是更早的机制，粒度是整个层；IR 算子是更新的机制，粒度是单个算子，而且选择可配置、可以在编译期执行、会算进编译缓存键。`RMSNorm.forward_cuda` 里只剩批不变这一个分支，说明层级的选择在变薄，算子级的选择在承担主要工作。三套选择机制（还有低比特线性层的 `choose_mp_linear_kernel`）怎样比较、一个好的选择层要满足什么条件，是[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)一篇的内容。

## 六、与编译器的接口

> **为什么 `supports_args` 只能看形状、数据类型和步长，不能看张量里的数值？[^q3]**

开编译时，算子要回答编译器的两个问题：我输出什么形状、什么类型（不然 Dynamo 没法继续往下追踪）；我在图里应该被换成什么（不然 Inductor 拿到的是一个不透明的调用）。

### 1. Fake 实现：只推形状，不算数值

Dynamo 追踪模型时，张量都是 Fake 张量：只有形状、数据类型、设备和步长，没有数据。遇到 `torch.ops.vllm_ir.rms_norm` 这个节点，Dynamo 调用它注册的 Fake 实现，拿到一个同样是 Fake 的输出，继续往下追。

`IrOp` 默认把 Fake 实现指向 `native` 本身：参考实现只用了 `to`、`pow`、`mean`、`rsqrt` 这些 PyTorch 原语，在 Fake 张量上照样能跑，跑出来的就是正确的输出形状和类型。需要时可以用 `register_fake` 换一个专门的 Fake 实现。**一个用 PyTorch 原语写成的参考实现，同时充当了语义定义、`native` provider 和 Fake 实现三个角色。**

### 2. `VllmIRLoweringPass` 的替换

`VllmIRLoweringPass` 是 vLLM 注册给 Inductor 的一个图 pass，对图里每个 `vllm_ir` 节点做三步：

```python title="vllm/compilation/passes/ir/lowering_pass.py：lower_matched_op（v0.28.0，节选）"
def lower_matched_op(self, match: Match, *args, **kwargs):
    node = match.nodes[0]
    ir_op = get_ir_op(node)

    # !ref fake-dispatch +2
    fake_args = fx.map_arg(node.args, lambda arg: arg.meta["val"])
    ir_op_impl = ir_op.dispatch(*fake_args)
    self.selected_impls[ir_op.name][node.name] = ir_op_impl.provider

    # !ref replace +4
    bound_args = ir_op._py_signature.bind(*node.args)
    bound_args.apply_defaults()
    match.replace_by_example(
        ir_op_impl.func_impl_fn, bound_args.args, run_functional_passes=False
    )
```

节选省略了几处 `assert` 和作者留的 TODO 注释。

**说明**：

- [用 Fake 张量选实现](#fake-dispatch)：`arg.meta["val"]` 是 Dynamo 追踪时记在节点上的 Fake 张量，拿它调用的是和运行时**同一个** `dispatch`。这就是本章开头那个问题的答案：编译期的 `supports_args` 拿到的张量没有数据，所以它只能看元数据；
- [追踪选中实现的函数体并替换节点](#replace)：`replace_by_example` 把 `func_impl_fn` 在示例参数上追踪一遍，得到一段子图，换掉原来的节点。参数先补齐默认值，因为节点上记录的参数可能省略了带默认值的那几个；
- pass 结束时检查图里还有没有残留的 `vllm_ir` 节点，有就告警「Failed to lower vLLM IR ops」。

![VllmIRLoweringPass 替换 rms_norm 节点前后的计算图（示意）](/img/in-post/anatomy-of-an-operator-lowering.svg)

**说明**：

- 左栏是 Dynamo 追踪出来的图，取 Llama 第一层：`hidden_states` 之后是一个 `vllm_ir.rms_norm` 节点，之后是 QKV 投影的矩阵乘；
- 中栏是选中 `native` 时的替换结果：一个节点变成参考实现里的八个 PyTorch 原语，Inductor 把这一段融成一个 Triton kernel。前后如果还有加残差、量化这类逐元素操作，也能一起融进去；
- 右栏是假设把优先级表改成 `vllm_c, native` 时的结果：一个 `empty` 加一个 `_C.rms_norm` 外部调用，Inductor 看不进 `_C.rms_norm` 里面，**融合在这里断开**；
- 节点用的是参考实现里的 PyTorch 方法名，Inductor 实际处理的是对应的 aten 算子，名字不完全相同，所以图题标了「示意」。

### 3. 编译缓存键

vLLM 会把编译结果缓存到磁盘，下次启动直接加载。如果有人改了优先级表，或者改了某个 provider 的源码，旧的缓存就可能是用错的实现编出来的。`VllmIRLoweringPass.uuid()` 把两样东西拼进了缓存键：

- 每个 IR 算子当前的优先级表，例如 `rms_norm=native`；
- 表里每个 provider 的 `uuid()`，它是这个 provider 所在**源文件内容的哈希**。

此外，vLLM 在 `vllm/envs.py` 里登记的环境变量（除去一份与编译无关的忽略清单）经 `envs.compile_factors()` 也进缓存键，所以 `VLLM_USE_OINK_OPS` 这类变量变了，缓存同样作废。

`IrOpPriorityConfig.compute_hash()` 也把同样的 provider 哈希算进配置的哈希里。源码注释给了原因：provider 的函数对 Dynamo 不可见，不会出现在 Dynamo 记录的「追踪过的文件」列表里，只能手动加进去。改一行 provider 源码，缓存自动作废，代价是同一个文件里任何无关的改动也会让缓存作废。

### 4. 原地实现怎样保持函数式语义

第三章第 4 节说过，`fused_add_rms_norm` 的 `vllm_c` provider 注册时带了 `inplace=True`，它会原地改写 `x` 和 `x_residual`。可默认重载的契约是函数式的，编译器假定调用后输入不变。`IrOpImpl.func_impl_fn` 处理这个矛盾：

- 实现不是原地的，直接调用；
- 实现是原地的，先把所有激活参数 `clone()` 一份，在副本上调用，原输入不受影响。

lowering pass 用的正是 `func_impl_fn`。代价是多一次拷贝；想省掉这次拷贝的调用者，改调 `maybe_inplace` 重载，它直接调用 `impl_fn`，不复制。`RMSNorm.forward_native` 走的就是这条路。

## 七、测试：与参考实现自动比对

测试回答「怎样证明一个新实现是对的」。参考实现已经定义了语义，剩下要定的是：差多少算对，用什么输入去比。

### 1. 容忍度表

`vllm/ir/tolerances.py` 按数据类型给出默认容忍度，每一行的注释都写了数值从哪来：

| dtype | 尾数位 | atol | rtol | 数值来源（源码注释） |
|---|---:|---:|---:|---|
| float64 | 52 | 1e-8 | 1e-8 | — |
| float32 | 23 | 1e-5 | 1.3e-6 | PyTorch `test_transformers.py` 的默认值 |
| float16 | 10 | 1e-3 | 1e-3 | vLLM kernel 测试的常用值 |
| bfloat16 | 7 | 1e-3 | 1.6e-2 | 尾数更粗，rtol 比 float16 放宽 |
| float8_e4m3fn | 3 | 1e-1 | 1e-1 | vLLM 的 fp8 kernel 测试 |
| float8_e5m2 | 2 | 2e-1 | 2e-1 | 尾数比 e4m3 少一位，再放宽 |
| float4_e2m1fn_x2 | 1 | 3e-1 | 3e-1 | vLLM 的 fp4 测试 |
| int8 | — | 1 | 0 | 舍入差一是正常的；小整数的相对误差没有意义 |

Table: vLLM IR 算子的默认容忍度（v0.28.0 tolerances.py）

判定用的是 `torch.testing.assert_close`：每个元素满足 $$\lvert a - e \rvert \le \text{atol} + \text{rtol} \times \lvert e \rvert$$ 就算过。

`rms_norm` 在默认值之上把 float16 放宽到 atol 1e-2、rtol 2e-3。源码注释写了理由：规约（求均值）在 32768×16384 这样的大形状上累积舍入误差，几百万个元素里会有少数几个超出默认容忍度。**放宽容忍度是契约的一部分，要写在契约文件里、写明原因**，而不是在某个测试里悄悄改一个阈值。

### 2. 输入生成器

参考实现文件里还注册了一个输入生成器：

```python title="vllm/ir/ops/layernorm.py：rms_norm 的输入生成器（v0.28.0）"
@rms_norm.register_input_generator
def _rms_norm_input_generator(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    epsilon: float = 1e-5,
    device: torch.device | str | None = None,
) -> tuple:
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)
    return x, weight, epsilon
```

它把「这个算子的合法输入长什么样」也放进了契约：给定 token 数、隐藏维度和数据类型，生成一组可以直接传给任何 provider 的参数。测试不用为每个 provider 各写一遍造数据的代码。

### 3. `test_impls` 做的三项比对

`tests/kernels/ir/test_layernorm.py` 用参数化把每个可用的 provider（`native` 除外）跑一遍，数据类型取 fp16、bf16、fp32，再乘上几组 token 数、隐藏维度和 epsilon。对每个 provider 做三项比对：

1. **和参考实现比**：同一组输入，provider 的输出和 `native` 的输出用这个算子的容忍度比；超了，报错信息里直接提示「用 `ir.ops.rms_norm.override_tolerance(...)` 调整」；
2. **经过分发和直接调用比**：用 `set_priority([provider, "native"])` 把这个 provider 排到第一，经 `ir.ops.rms_norm(...)` 调用一次，再直接调用它的函数一次，两次结果要**逐位相同**（atol 和 rtol 都是 0），证明分发层没有改动参数或结果；
3. **不支持的参数确实被拒绝**：`supports_args` 对 `variance_size=4` 必须返回假，保证这类调用会回退到 `native`，而不是让 kernel 悄悄算错。

另有一个用例对 `torch.ops.vllm_ir.rms_norm` 跑 `torch.library.opcheck`，检查 schema、Fake 实现和真实实现三者是否一致。这一项保护的是第六章的接口：Fake 实现推出的形状和真实输出对不上，编译后的图就会出错。

**一个新 provider 只要注册上，就自动进入这三项比对**：作者不用写比对代码，也没法绕开它。

## 八、交付：从 C++ 源码到 `torch.ops._C.rms_norm`

交付回答「这段 C++ / CUDA 代码怎样到达用户的机器」。`vllm_c` 调用的 `torch.ops._C.rms_norm`，schema 和实现注册在 `csrc/libtorch_stable/torch_bindings.cpp`：

```cpp title="csrc/libtorch_stable/torch_bindings.cpp：_C::rms_norm 的注册（v0.28.0，节选）"
// Register ops with STABLE_TORCH_LIBRARY for libtorch stable ABI compatibility.
// Note: We register under namespace "_C" so ops are accessible as
// torch.ops._C.<op_name> for compatibility with existing code.
STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  // !ref def +4
  // Apply Root Mean Square (RMS) Normalization to the input tensor.
  ops.def(
      "rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) "
      "-> ()");
  ...
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  // !ref impl
  ops.impl("rms_norm", TORCH_BOX(&rms_norm));
  ...
}
```

**说明**：

- `FRAGMENT` 块[定义 schema](#def)，`IMPL(_C, CUDA, ...)` 块把 C++ 函数[挂到 CUDA 这个 DispatchKey 上](#impl)。这就是第二章第 1 节第 4 步里 Dispatcher 查到的那张表；
- 宏的名字是 `STABLE_TORCH_LIBRARY`，不是常见的 `TORCH_LIBRARY`：它只用 PyTorch 头文件 `torch/csrc/stable/` 下的稳定接口，`TORCH_BOX` 把普通 C++ 函数包装成稳定接口要求的形式。

vLLM 的 `CMakeLists.txt` 里，CUDA 算子已经整体迁到一个叫 `_C_stable_libtorch` 的扩展里构建；旧的 `_C` 扩展的注释写着「ROCm only — CUDA ops migrated to _C_stable_libtorch」。迁移换来的是什么，要从 [ABI](# "tip: Application Binary Interface，二进制接口：编译好的 .so 之间调用时对符号名、对象布局、调用约定的约定。ABI 变了，旧的 .so 就不能直接加载。") 说起：

- 普通的 PyTorch C++ 扩展直接使用 libtorch 的 C++ 类（`at::Tensor` 等），编出来的 `.so` 依赖这些类的内存布局和符号名。PyTorch 每发一个版本，这些都可能变，扩展就要针对每个 PyTorch 版本各编一份；
- stable ABI 只暴露一组 C 风格的接口，PyTorch 承诺这组接口跨版本不变。用它编出来的扩展，PyTorch 升级后不用重编。

vLLM v0.28.0 自己钉的是 PyTorch 2.13.0（`requirements/cuda.txt`），`CMakeLists.txt` 里还为 2.13 打了一个稳定头文件的补丁，注释写着「升到 2.14 后删掉」。交付这一层随工具链变化，变化的节奏和契约、实现都不一样。

注意命名空间仍然叫 `_C`：**交付方式换了，契约（`torch.ops._C.rms_norm` 这个名字和它的 schema）没有动，上面的 provider 一行不用改**。

## 九、串起来

### 1. PyTorch 里的同一套组成部分

六个组成部分不是 vLLM 特有的。PyTorch v2.14.0 里每一样都有对应物：

| 组成部分 | PyTorch v2.14.0 | vLLM v0.28.0 |
|---|---|---|
| 契约 | `native_functions.yaml` 的 2585 个 schema 条目<br/>`derivatives.yaml` 的 688 条求导规则<br/>`tags.yaml` 的标签（193 个条目带 `core`） | IR 算子的参考实现与推出的 schema<br/>`STABLE_TORCH_LIBRARY_FRAGMENT` 里的 schema 字符串 |
| 实现 | `aten/src/ATen/native/` 下各设备的 kernel<br/>cuBLAS、cuDNN 调用<br/>`CompositeImplicitAutograd` 的组合实现 | `vllm/kernels/` 下的 provider<br/>`csrc/` 下的 CUDA kernel |
| 选择 | Dispatcher（按 DispatchKey）<br/>cuBLAS、cuDNN 内部的启发式 | `CustomOp`、IR 优先级表、`choose_mp_linear_kernel` |
| 与编译器的接口 | Meta / Fake 实现<br/>decomposition 表<br/>core ATen 算子集 | Fake 实现<br/>`VllmIRLoweringPass`<br/>编译缓存键 |
| 测试 | OpInfo 测试数据库<br/>`torch.library.opcheck`、`gradcheck` | `tolerances.py`、输入生成器、`tests/kernels/ir/` |
| 交付 | 按 CUDA 版本分别构建的 wheel<br/>`torch/csrc/stable/` 的 stable ABI | `_C_stable_libtorch` 扩展 |

Table: PyTorch 与 vLLM 在六个组成部分上的对应物

两边的重心不同，看 PyTorch 自己的 RMSNorm 就清楚：

```yaml title="aten/src/ATen/native/native_functions.yaml 与 tools/autograd/derivatives.yaml：_fused_rms_norm（v2.14.0，节选）"
# native_functions.yaml
- func: _fused_rms_norm(Tensor input, int[] normalized_shape,
    Tensor? weight, float? eps) -> (Tensor, Tensor)
  dispatch:
    CUDA: _fused_rms_norm_cuda
    MPS: _fused_rms_norm_mps
    XPU: _fused_rms_norm_xpu
    CompositeImplicitAutograd: rms_norm_composite

# derivatives.yaml
- name: _fused_rms_norm(Tensor input, int[] normalized_shape,
    Tensor? weight, float? eps) -> (Tensor, Tensor)
  input, weight: "... _fused_rms_norm_backward(grads[0], input,
    normalized_shape, result1, weight, grad_input_mask) ..."
```

两处签名和求导公式在源文件里各占一行，这里为了排版折成两行（YAML 的普通标量可以跨行，含义不变）；`derivatives.yaml` 的求导公式很长，节选只留了用到的部分。

**说明**：

- PyTorch 的 `_fused_rms_norm` 返回**两个**张量：归一化的结果，和每一行的 `rstd`（方差加 epsilon 后开方的倒数）。第二个输出不是给调用者用的，是存下来留给反向 `_fused_rms_norm_backward` 用的（求导规则里的 `result1`）；
- vLLM 的 `rms_norm` 只返回一个张量，没有求导规则，也不保存任何东西：推理不做反向；
- PyTorch 的契约是几百万用户代码依赖的公共接口，每个算子要有 schema、别名标注、求导规则和标签，契约这一样最重；选择交给 DispatchKey 机械地完成，最薄。推理引擎正相反：契约多是内部接口（`torch.ops._C.*` 不对外承诺），选择最厚。

同一个 RMSNorm，训练要多出一个输出、一条求导规则和一个反向 kernel。训练侧还要多出哪些东西，是[《训练侧算子》](/training-side-operators.html)一篇的内容；两边放在一起对照，是[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)一篇的内容。

> [!NOTE] Java 经验参照：JDBC 的 Driver 与 DriverManager
>
> 契约加多个实现加按顺序挑选，Java 后端工程师在 JDBC 里见过：`java.sql.Driver` 是契约，各家数据库的驱动是实现，`DriverManager.getConnection` 按注册顺序逐个问 `acceptsURL`，用第一个接受的。`IrOp.dispatch` 按优先级表逐个问 `supports_args`，用第一个返回真的，是同一个结构。
>
> 对不上的地方有两处。第一，JDBC 驱动之间没有「参考实现」和「容忍度」：一个驱动返回的结果要么对要么错，而两个 RMSNorm kernel 的输出本来就差几个最低位，「对」要靠一张按数据类型分档的容忍度表来定义。第二，`DriverManager` 不检查驱动的方法签名，签名不对要到调用时才暴露；`IrOpImpl` 在注册时就把 schema 逐字比对了。

### 2. 缺一样会怎样

六样东西少了任何一样，问题不会马上出现，但会在换平台、升版本、加实现的时候出现：

| 缺了什么 | 典型样子 | 后果 |
|---|---|---|
| 契约没有参考实现 | 第一个 CUDA kernel 就是定义，没有 PyTorch 原语写的版本 | 新实现只能和老 kernel 对拍，老 kernel 的 bug 成了契约；没有可以回退的实现；编译器拿不到能融合的版本；也没有现成的 Fake 实现 |
| 选择写进了实现 | kernel 的 launch 函数里 `if (sm >= 90) launch_a(); else launch_b();` | 无法配置、无法观测；CI 只覆盖碰巧走到的那条分支；选择结果不进编译缓存键 |
| 选择写进了模型代码 | 模型文件里 `if current_platform.is_rocm(): ...` | 每加一个平台要改所有模型文件 |
| 实现绕过编译器接口 | 没有 Fake 实现的自定义算子；在 forward 里直接调用 ctypes 加载的函数 | 编译时图断开；CUDA Graph 捕获失败 |
| 测试不成体系 | 每个 kernel 的测试由作者自由发挥，阈值各写各的 | 同一个 dtype 在不同测试里阈值差十倍，「这个误差算不算 bug」没有统一答案 |
| 交付绑死版本 | 扩展直接使用 libtorch 的 C++ 类 | PyTorch 每升一个版本，扩展都要重编、重新发布 |

Table: 缺少某个组成部分时的典型样子与后果

成熟的框架里也能找到这些痕迹，而且框架自己通常知道：CUDA 平台用环境变量 `VLLM_USE_OINK_OPS` 把 `oink` 加进优先级表，旁边的 TODO 写着「这个环境变量应该删掉，用户可以直接用 IR 优先级配置」；`CustomOp.maybe_compile` 的注释提醒，不透明算子内部即使编译了 `forward_native`，也得不到跨算子的融合。

## 十、本文小结

1. **一个算子由六样东西组成**：契约、实现、选择、与编译器的接口、测试、交付。kernel 只是「实现」里的一项。
2. **契约**：vLLM 把 `rms_norm` 的契约写成一个 PyTorch 原语组成的函数。它同时是语义定义、`native` provider 和 Fake 实现；schema 由 `infer_schema` 从签名推出，是函数式的；容忍度和放宽的理由写在同一个文件里。需要原地修改时，用 `allow_inplace=True` 多注册一个 `maybe_inplace` 重载，不改默认重载的函数式语义。
3. **实现**：`rms_norm` 有 `native`、`vllm_c`、`oink`、`aiter` 四个 provider，可以来自引擎之外。`supported` 管平台，注册时算一次；`supports_args` 管参数，每次选择时求值。实现的签名必须和参考实现逐字相同，否则注册时就抛 `ValueError`。
4. **选择**：PyTorch 的 DispatchKey 按张量的身份选，vLLM 的优先级表按策略选。表由部署者配置和平台默认值合并而成；装表时过滤掉平台不支持的，并保证表尾是一个什么参数都接的实现，所以调用时的选择是一个不会落空的循环。
5. **与编译器的接口**：Fake 实现让算子能留在图里；`VllmIRLoweringPass` 用 Fake 张量调用同一个 `dispatch`，把节点替换成选中实现的函数体。选中 `native` 时 Inductor 能跨算子融合，选中 `vllm_c` 时融合在不透明调用处断开。优先级表和 provider 源文件的哈希都进编译缓存键。
6. **测试**：按数据类型的容忍度表、输入生成器和参数化的 `test_impls`，让每个新注册的 provider 自动和参考实现比对。
7. **交付**：`STABLE_TORCH_LIBRARY` 注册加 `_C_stable_libtorch` 扩展，让二进制不随 PyTorch 版本重编；命名空间不变，契约不受影响。
8. **训练与推理的重心不同**：PyTorch 的契约最重（求导规则、为反向多返回的 `rstd`），选择最薄；推理引擎的选择最厚。

## 十一、自测

1. vLLM v0.28.0 里，`rms_norm` 的语义由什么定义？一个新 provider 在 bf16 上的输出和它差多少算对？

   <details markdown="1"><summary>答案</summary>
   由 `vllm/ir/ops/layernorm.py` 里那段参考实现定义：转 fp32 算方差，乘权重后转回输入的数据类型。bf16 用 `tolerances.py` 的默认值：每个元素满足 $$\lvert a - e \rvert \le 10^{-3} + 1.6 \times 10^{-2} \times \lvert e \rvert$$ 就算对。`rms_norm` 只对 float16 单独放宽，bf16 没有放宽。
   </details>

2. CUDA 平台上，开 Inductor 编译与不开编译时，`rms_norm` 的默认优先级表分别是什么？设置了 `VLLM_USE_OINK_OPS=1`、跑在 H100 上时，装好的表是什么？

   <details markdown="1"><summary>答案</summary>
   开编译：`native`；不开编译：`vllm_c, native`。设置 `VLLM_USE_OINK_OPS=1` 后装表前是 `oink, ...` 加默认表，但 `oink` 要求 compute capability ≥ 10.0，H100 是 9.0，`supported` 为假，装表时被过滤掉，所以装好的表和没设置时一样。
   </details>

3. 一个 provider 的 `supports_args` 写成 `lambda x, weight, eps, variance_size=None: ...`（第三个参数名是 `eps`，参考实现里叫 `epsilon`），会发生什么？

   <details markdown="1"><summary>答案</summary>
   注册时抛 `ValueError`。`IrOpImpl.__init__` 逐个比较 `supports_args` 和参考实现的参数名与默认值，`eps` 和 `epsilon` 对不上就报错。要求一致是为了让 `dispatch` 在热路径上把参数原样转发给 `supports_args`。
   </details>

4. 有人想让某个 provider 只在环境变量 `MY_FAST_RMS=1` 时启用，于是在 `supports_args` 里读这个环境变量。这样写有什么问题？应该怎样写？

   <details markdown="1"><summary>答案</summary>
   `MY_FAST_RMS` 没有登记在 `vllm/envs.py` 里，不进编译缓存键，`supports_args` 的结果也不进：开编译时，这个环境变量变了，磁盘上缓存的编译结果仍然是按旧的选择编出来的，会用错实现。`register_impl` 的文档要求依赖全局状态的启用逻辑写进优先级表：部署者在 `KernelConfig.ir_op_priority` 里把它排进去，优先级表本身进缓存键。
   </details>

5. 开编译时，`fused_add_rms_norm` 的 `vllm_c` 实现是原地改写输入的，而默认重载的契约是函数式的。lowering pass 怎样保证替换后的图仍然满足函数式语义？代价是什么？

   <details markdown="1"><summary>答案</summary>
   lowering pass 追踪的是 `func_impl_fn`：对原地实现，它先把所有激活参数（`x`、`x_residual`）`clone()` 一份，在副本上调用，原输入不变。代价是每次多两次张量拷贝。想省掉拷贝的调用者改调 `maybe_inplace` 重载，并承诺调用后不再使用原来的输入。
   </details>

6. PyTorch 的 `_fused_rms_norm` 返回两个张量，vLLM 的 `rms_norm` 只返回一个。多出来的那个是什么？为什么推理不需要它？

   <details markdown="1"><summary>答案</summary>
   每一行的 `rstd`（方差加 epsilon 后开方的倒数）。它是为反向准备的：`derivatives.yaml` 里 `_fused_rms_norm` 的求导规则把它作为 `result1` 传给 `_fused_rms_norm_backward`，反向不必重算方差。推理不做反向，存它只会多占显存。
   </details>

[^q0]: 不开编译时依次经过六站：模型层的 `RMSNorm`（一个 `CustomOp`，构造时 `dispatch_forward` 在 CUDA 上选定 `forward_cuda`）；`forward_cuda` 里的批不变检查，不开就调 `forward_native`；IR 算子 `ir.ops.rms_norm`，torch wrap 默认关闭，直接进 `IrOp._inner_call`；`IrOp.dispatch` 按优先级表 `["vllm_c", "native"]` 和 `supports_args` 选出 `vllm_c`；`vllm_c` provider 分配输出、调用 `torch.ops._C.rms_norm`，这里才第一次经过 PyTorch 的 Dispatcher，按 CUDA 键查到 `_C_stable_libtorch` 里注册的函数；最后启动 `layernorm_kernels.cu` 里的 CUDA kernel。开编译（默认）时，`CustomOp` 被关掉，`torch.ops.vllm_ir.rms_norm` 被 Dynamo 记成图节点，`VllmIRLoweringPass` 用 Fake 张量调用 `dispatch` 选中 `native`，把节点替换成一串 PyTorch 原语，由 Inductor 融合生成 Triton kernel。详见[第二章](#二一次调用的全过程)。

[^q1]: 在 `import` 注册这个 provider 的模块时就失败，抛 `ValueError`。`register_impl` 构造 `IrOpImpl` 时，用 `torch.library.infer_schema` 从实现函数推出 schema，与参考实现的 schema 逐字比较：多一个 `block_size: int = 256`，schema 末尾就多一段 `SymInt block_size=256`，比较不通过，错误信息里同时打印两份 schema。签名属于契约，契约错了在注册时暴露；参数不支持则属于选择，在调用时静默回退到表里的下一个实现。详见[第四章第 3 节](#3-注册时的检查)。

[^q2]: 因为 DispatchKey 按张量的身份选实现（在哪种设备上、要不要求导、是不是 Fake 张量），一个算子在一个键上只能挂一个实现，后注册的覆盖先注册的。推理引擎里同一个算子在同一块卡上有多个能用的实现（H100 上的 `rms_norm` 有 `native` 和 `vllm_c`），能不能用取决于参数，哪个更快取决于开不开编译和部署配置，这需要一个按策略选的层：有序的候选表、实现自己声明能力（`supported`、`supports_args`）、表尾保证有一个什么都接的实现。`torch.ops.vllm_ir.rms_norm` 本身只挂在 `CompositeExplicitAutograd` 一个键上，Dispatcher 把调用交给 `IrOp._inner_call`，真正的选择在里面做。详见[第五章](#五选择两次分发)。

[^q3]: 因为开编译时，`VllmIRLoweringPass` 用节点上记录的 Fake 张量调用同一个 `IrOp.dispatch` 来选实现，Fake 张量只有形状、数据类型、设备和步长，没有数据。读数值的检查在编译期无法求值；即使能求值，编译期选定的实现也要对之后所有输入都成立，而数值每一步都不同。详见[第六章第 2 节](#2-vllmirloweringpass-的替换)。
