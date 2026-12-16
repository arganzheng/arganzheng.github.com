---
layout: post
series: operator-engineering
title: "算子工程（01）：一个算子的构成"
subtitle: "Anatomy of an Operator: Contract, Implementations, Dispatch, Compiler Interface, Tests and Delivery"
date: 2026-09-03 08:00:00 +0800
tags: [Operator, Kernel, PyTorch, vLLM, Architecture, AI-Infra]
catalog: true
---

[《算子工程：从一个 kernel 到算子库生态》](/operator-engineering-from-kernel-to-library-ecosystem.html)的总纲说，这个系列先讲一个算子本身，再讲一类负载、一个框架、整个生态。这一篇是起点：拿一个最常见的算子，把它拆开，看一个工业级算子除了 kernel 之外还由哪些东西组成。

例子是 vLLM v0.28.0 里 Llama 解码层的第一行：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer.forward 的第一层归一化（v0.28.0）"
hidden_states = self.input_layernorm(hidden_states)
```

`input_layernorm` 是一个 RMSNorm（Root Mean Square Layer Normalization，均方根归一化；第二章先用四个数把它手算一遍）。这一行最终会在 GPU 上跑一个 kernel，但在那之前，它要经过一个按平台分派的模块、一份用 Python 写成的参考语义、一张实现优先级表、一个参数检查函数，开了编译还要经过一个把算子替换成具体实现的编译 pass。本文的核心问题是：

> **vLLM v0.28.0 里一次 RMSNorm 调用，从模型代码到 CUDA kernel 依次经过哪几样东西？[^q0] 一个新 provider 的签名比参考实现多了一个带默认值的参数，会在什么时候、以什么方式失败？[^q1]**

> **一个算子不只是一个 kernel。kernel 只是「实现」这一样，另外还有契约、选择、与编译器的接口、测试和交付五样，缺任何一样，这个算子都没法在框架里长期维护。**

## 一、总览

本文按**一个算子由哪几样东西组成**来组织。第二章先不看框架代码，用四个数把 RMSNorm 手算一遍，并看两个都对的实现为什么会差一格；第三章跟着模型里的这一行走完全程，把途经的对象都点一遍名；第四到第九章把这些对象归成六个组成部分，一章讲一个，两两一组：定义（契约、实现）、运行（选择、与编译器的接口）、保证（测试、交付）；第十章把六样东西收成一张表，再换到 PyTorch，看它们在训练框架里各是什么，缺了哪一样会出什么问题。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一次 RMSNorm 调用拆出六个组成部分
flowchart TB
    C2["<b>RMSNorm 算什么、怎样算对（第二章）</b><br/>• 四个数手算一遍<br/>• 两个都对的实现差一格"]
    C3["<b>一次调用的全过程（第三章）</b><br/>• 不开编译：CustomOp → IR 算子 → vllm_c → CUDA kernel<br/>• 开编译：IR 算子节点 → lowering pass → Inductor 融合"]
    subgraph GD["定义：契约与实现（第四、五章）"]
        direction TB
        C4["<b>契约（第四章）</b><br/>• 名字、schema<br/>• 参考语义、容忍度"]
        C5["<b>实现（第五章）</b><br/>• 四个 provider<br/>• 注册时的检查"]
        C4 -- "按契约写实现" --> C5
    end
    subgraph GR["运行：选择与编译器接口（第六、七章）"]
        direction TB
        C6["<b>选择（第六章）</b><br/>• 四个选择点<br/>• 优先级表：装表与 dispatch 循环"]
        C7["<b>与编译器的接口（第七章）</b><br/>• Fake 实现、lowering pass<br/>• 编译缓存键"]
        C6 -- "编译期也要选" --> C7
    end
    subgraph GK["保证：测试与交付（第八、九章）"]
        direction TB
        C8["<b>测试（第八章）</b><br/>• 容忍度表、输入生成器<br/>• 与参考实现自动比对"]
        C9["<b>交付（第九章）</b><br/>• STABLE_TORCH_LIBRARY<br/>• _C_stable_libtorch 与 stable ABI"]
        C8 -- "验证过的怎样发出去" --> C9
    end
    C10["<b>串起来（第十章）</b><br/>• 六个组成部分的对应物<br/>• PyTorch 里的同一套、缺一样会怎样"]
    C2 -- "放进引擎里怎样被调用" --> C3
    C3 -- "途经的对象归成六类" --> C4
    C5 -- "多个实现里挑一个" --> C6
    C7 -- "选中的实现对不对" --> C8
    C9 -- "换一个框架检验" --> C10
    classDef map fill:#f5f5f5,stroke:#616161
    classDef def fill:#fff3e0,stroke:#b45309
    classDef run fill:#e3f2fd,stroke:#1565c0
    classDef keep fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C10 map
    class C4,C5 def
    class C6,C7 run
    class C8,C9 keep
```

**说明**：

- **RMSNorm 算什么、怎样算对**：`[1, 2, 3, 4]` 一行手算出结果；两种乘法顺序得到 1.859375 和 1.8671875，都算对（[第二章](#二rmsnorm-算什么怎样算对)）。
- **一次调用的全过程**：同一行代码走两遍，不开编译时一路到 CUDA kernel，开编译时到 Inductor 生成的 Triton kernel；两条路径共用的对象，就是后面六章的主角（[第三章](#三一次调用的全过程)）。
- **定义 ① 契约**：这个算子是什么：参考实现就是语义，schema 从签名推出，容忍度按数据类型给（[第四章](#四契约名字schema参考语义容忍度)）。
- **定义 ② 实现**：同一契约下有哪些做法：四个 provider，`supported` 与 `supports_args` 分开声明能力，以及注册时的检查（[第五章](#五实现同一契约下的四个-provider)）。
- **运行 ① 选择**：这一次用哪个做法：一次调用上有四个选择点，按策略选的只有 vLLM 的优先级表这一个（[第六章](#六选择四个选择点与一张优先级表)）。
- **运行 ② 与编译器的接口**：编译器怎样看见它：Fake 实现、`VllmIRLoweringPass` 的替换、编译缓存键（[第七章](#七与编译器的接口)）。
- **保证 ① 测试**：怎样证明换了实现还对：容忍度表、输入生成器，`test_impls` 与参考实现自动比对（[第八章](#八测试与参考实现自动比对)）。
- **保证 ② 交付**：怎样把二进制发到用户机器上：`STABLE_TORCH_LIBRARY` 注册、`_C_stable_libtorch` 扩展与 stable ABI（[第九章](#九交付从-c-源码到-torchops_crms_norm)）。
- **串起来**：六个组成部分在 `rms_norm` 里的对应物收成一张表，再放到 PyTorch 里对照，并列出缺一样时的后果（[第十章](#十串起来)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | RMSNorm 算什么、怎样算对 | 公式与一行的循环<br/>四个数手算一遍<br/>两个都对的实现差一格<br/>从这个例子到六个组成部分 |
| 三 | 一次调用的全过程 | 不开编译的路径<br/>开编译的路径<br/>两条路径的分叉点 |
| 四 | 契约 | 参考实现就是语义<br/>`@register_op` 做的四件事<br/>schema 怎样从签名推出来<br/>原地修改的重载 |
| 五 | 实现 | 四个 provider<br/>`vllm_c` 的 kernel 怎样把一行分给线程<br/>`supported` 与 `supports_args` 为什么分开<br/>注册时的检查 |
| 六 | 选择 | 一次调用上的四个选择点<br/>vLLM 的优先级表：装表与 dispatch 循环<br/>热路径上的开销<br/>PyTorch 的 Dispatcher 为什么替代不了优先级表 |
| 七 | 与编译器的接口 | Fake 实现<br/>`VllmIRLoweringPass` 的替换<br/>选中 `native` 时融合省了什么<br/>编译缓存键<br/>原地实现怎样保持函数式语义 |
| 八 | 测试 | 容忍度表<br/>输入生成器<br/>`test_impls` 做的四项比对 |
| 九 | 交付 | `STABLE_TORCH_LIBRARY`<br/>`_C_stable_libtorch`<br/>stable ABI 换来什么 |
| 十 | 串起来 | 六个组成部分在 `rms_norm` 里的对应物<br/>PyTorch 里的同一套组成部分<br/>缺一样会怎样 |
| 十一 | 本文小结 |  |
| 十二 | 自测 | 8 道题 |

Table: 本文的章节安排

## 二、RMSNorm 算什么、怎样算对

这一章只用纸笔和几行 PyTorch，不涉及 vLLM 的代码。

全文用同一个场景：Llama 3 8B（`hidden_size` 4096，32 层，[bf16](# "tip: bfloat16，16 位浮点：8 位指数、7 位尾数，有效位只有 8 位（fp32 是 24 位），指数范围与 fp32 相同。") 权重）在一块 H100 上做一步 decode，batch 里有 4 个请求。推理引擎生成文本分两个阶段：prefill 一次处理整段提示词，decode 每一步给每个请求生成 1 个新 token。所以 decode 这一步，每个请求只有 1 个 token 进模型，4 个请求拼成 4 行。于是 `hidden_states` 是一个形状 `[4, 4096]`、数据类型 bf16 的张量：每行是一个 token 的 4096 维向量，占 4 × 4096 × 2 B = 32 KiB；`weight` 是 4096 个 bf16，占 8 KiB。

### 1. 公式与一行的循环

RMSNorm 对每一行单独做：先求这一行 4096 个数的平方的均值，开方取倒数，得到一个缩放系数；再把这一行每个数乘这个系数，最后逐个乘一个可学习的 `weight`。写成公式，第 $$i$$ 个数的输出是

$$y_i = \frac{x_i}{\sqrt{\frac{1}{n}\sum_{j=1}^{n} x_j^2 + \epsilon}} \cdot w_i$$

其中 $$n$$ = 4096，$$\epsilon$$ 是防止除以 0 的小常数，Llama 3 8B 取 1e-5。换成循环就是：

```python title="RMSNorm 一行的计算（示意：纯 Python 循环）"
def rms_norm_row(x, w, eps):
    n = len(x)
    s = 0.0
    for j in range(n):          # 唯一的规约：一行求平方和
        s += x[j] * x[j]
    r = 1.0 / (s / n + eps) ** 0.5
    return [x[i] * r * w[i] for i in range(n)]
```

**说明**：

- 输入一行 `x` 和一个 `weight`，输出同样长度的一行。行与行之间互不相干，`[4, 4096]` 的输入就是把这个函数对 4 行各做一遍；
- 它的作用是把每个 token 向量的大小拉回到同一个量级：不管上一层输出的数是大是小，归一化之后这一行的均方根都接近 1，再由 `weight` 按维度缩放。这样几十层叠起来，数值不会越传越大或越传越小。Llama 3 8B 每层用两次，32 层之后再用一次，一步推理一共 65 次；
- 根号里的 $$\frac{1}{n}\sum x_j^2$$ 是**平方的均值**，没有减去均值，不是统计上的方差。vLLM 的源码把它存在名叫 `variance` 的变量里，相关的参数也叫 `variance_epsilon`、`variance_size`；本文提到这个量时叫平方均值，只在引用源码标识符时保留 `variance`。

### 2. 四个数手算一遍

把 `hidden_size` 缩到 4，拿一行能手算的数走一遍：`x = [1, 2, 3, 4]`，`weight = [1, 0.5, 1.7, 1]`，两者都是 bf16（1.7 存成 bf16 是 1.703125），`epsilon = 1e-5`。图里每一行左边是 PyTorch 的写法，右边是这一步之后的数：

![rms_norm 参考实现在一行 4 个数上的逐步结果](/img/in-post/anatomy-of-an-operator-rms-norm-toy.svg)

**说明**：

- 第三步是整个算子里唯一的**规约**：一行 4 个数汇成一个平方均值 (1 + 4 + 9 + 16) / 4 = 7.5。其余各步都是逐元素的，彼此独立；
- 第五步把同一个缩放系数 0.36515 乘到这一行的每个位置上。真实形状下，一行 4096 个数共用一个系数，4 行各有各的系数；
- 平方、求均值、乘系数都在 fp32 里做，第六步才舍入回 bf16，第七步的乘 `weight` 是 bf16 乘法，乘完又舍入一次。第三个元素的结果是 1.859375；
- 图题里的「参考实现」是 vLLM 对这七行写法的叫法，[第四章](#四契约名字schema参考语义容忍度)看它的原文。

### 3. 两个都对的实现差一格

公式只规定了乘哪几个数，没有规定在哪种数据类型里乘、什么时候舍入。最后两步至少有两种写法：

1. **先舍入再乘**：`x × 系数` 先舍入成 bf16，再做 bf16 乘法乘 `weight`，乘完再舍入一次。上一节的图就是这样算的；
2. **连乘完再舍入**：在 fp32 里把 `x × 系数 × weight` 一次乘完，最后只舍入一次。

vLLM 里这两种写法都有：第一种是用 PyTorch 原语写的那份参考实现，第二种是手写的 CUDA kernel，第三章会看到它们各在哪。在一台 Intel Mac、PyTorch 2.2.2（CPU）上按两种顺序各算一遍，第三个元素的结果不同：

| 计算顺序 | 第三个元素 |
|---|---:|
| 先舍入再乘：舍入成 bf16 → 乘 weight → 再舍入 | 1.859375 |
| 连乘完再舍入：fp32 里连乘 → 舍入一次 | 1.8671875 |

Table: 两种乘法顺序在玩具输入第三个元素上的结果

```python title="按两种顺序计算玩具输入的 rms_norm"
import torch

bf = torch.bfloat16
x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=bf)
w = torch.tensor([1.0, 0.5, 1.7, 1.0], dtype=bf)
r = torch.rsqrt(x.float().pow(2).mean() + 1e-5)

native = ((x.float() * r).to(bf) * w).to(bf)       # 先舍入再乘：参考实现的顺序
kernel = (x.float() * r * w.float()).to(bf)        # 连乘完再舍入：CUDA kernel 的顺序
print(native[2].item(), kernel[2].item())          # 1.859375 1.8671875
torch.testing.assert_close(kernel, native, atol=1e-3, rtol=1.6e-2)  # 通过
```

两者相差 0.0078125，正好是 1 到 2 之间 bf16 相邻两个数的间距，也就是差了一格。两个结果都符合公式，没有哪个是错的。所以「算对」不能定义成和某个结果逐位相等，只能这样定义：

1. 指定一个实现当基准，vLLM 指定的是先舍入再乘的那份参考实现；
2. 其他实现的输出 $$a$$ 和基准的输出 $$e$$ 逐个元素比，满足 $$\lvert a - e \rvert \le \text{atol} + \text{rtol} \times \lvert e \rvert$$ 就算对。`atol`、`rtol` 按数据类型给，vLLM 给 bf16 的是 1e-3 和 1.6e-2（各数据类型的值在[第八章第 1 节](#1-容忍度表)）。

代入第三个元素：$$10^{-3} + 1.6 \times 10^{-2} \times 1.859375 = 0.03075$$，差值 0.0078125 远在其内。上面代码最后一行的 `assert_close` 做的就是这个判定。

界随基准值变化，每个元素各算各的。这一行的四个基准值是 0.365234375、0.365234375、1.859375、1.4609375，界分别是 0.00684、0.00684、0.03075、0.02438。假设某个实现在第三个元素上算出 1.890625，差 0.03125，是 4 格，超过 0.03075，这一行就判为不过（同一台机器、同一个 PyTorch 版本上的输出）：

```python title="第三个元素差 4 格时的判定"
bad = native.clone()
bad[2] = 1.890625
torch.testing.assert_close(bad, native, atol=1e-3, rtol=1.6e-2)
```

```text title="assert_close 的报错"
Tensor-likes are not close!

Mismatched elements: 1 / 4 (25.0%)
Greatest absolute difference: 0.03125 at index (2,) (up to 0.001 allowed)
Greatest relative difference: 0.016845703125 at index (2,) (up to 0.016 allowed)
```

报错里的两个 allowed 分别是 `atol` 和 `rtol` 本身；判定用的是两者合起来的界 0.03075。

![bf16 在 1.859375 附近的可表示数与 rms_norm 的容忍度带](/img/in-post/anatomy-of-an-operator-bf16-tolerance.svg)

**说明**：

- 图里的 `native` 是参考实现在 vLLM 里的名字，`vllm_c` 是那个手写 CUDA kernel 的名字；
- bf16 的 rtol 定成 1.6e-2，大约是它的机器精度 7.8e-3 的两倍，加上 atol，在 1.86 附近允许上下各 3 格；
- **容忍度按数据类型给，本质上是在说「允许差几个最低位」**：舍入顺序不同造成的一两格差别算对，差得更多就要查实现。

### 4. 从这个例子到六个组成部分

上面的手算只用到一个公式和两种乘法顺序。要让这个算子在推理引擎里长期用下去，还有六个问题要回答，每个问题对应算子的一个组成部分：

| 组成部分 | 回答的问题 | 放到上面的例子里 |
|---|---|---|
| 契约 | 它算什么、什么样的输出算对 | 以先舍入再乘的写法为基准，每个元素的差不超过 atol + rtol × 基准值（bf16 下第三个元素的界是 0.03075） |
| 实现 | 在某块硬件上怎么算 | 两种乘法顺序各是一个实现，一个用 PyTorch 原语写，一个是手写的 CUDA kernel |
| 选择 | 这一次用哪个实现 | 同一块 H100 上两个实现都能跑，这次调用跑哪一个 |
| 与编译器的接口 | 编译器能不能把它留在图里、换成具体实现 | 开编译后，这几步乘法能不能和前后的操作合成一个 kernel |
| 测试 | 怎样证明一个新实现是对的 | 谁来拿 1.8671875 和 1.859375 比，用什么输入比 |
| 交付 | C++ / CUDA 代码怎样到达用户的机器 | CUDA kernel 是编译好的二进制，用户 `pip install` 之后怎样就能调用 |

Table: 六个组成部分各自回答的问题

## 三、一次调用的全过程

这一章把 `self.input_layernorm(hidden_states)` 落到 kernel 之前经过的对象按顺序列出来，每个对象只说它做什么，细节留给后面各章。追的是第一层入口这一次不带残差的调用：输入一个 `[4, 4096]` 的 bf16 张量，输出一个同样形状的张量。其余 64 次调用带着残差，用的是另一个算子 `fused_add_rms_norm`，[第四章第 4 节](#4-原地修改的重载)讲。

vLLM 有两种运行方式，这一行在两种方式下走的路不一样。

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

- `RMSNorm` 继承 `CustomOp`。`CustomOp` 在构造时按平台给这个实例选定一个 `forward_*` 方法，之后每次调用都走它。H100 上不开编译时选中 `forward_cuda`；各平台对应哪个方法，在[第六章第 1 节](#1-一次调用上的四个选择点)；
- `forward_cuda` 只多做一件事：[批不变模式](#bi-branch)打开时走一个专用的 kernel（同一节讲），没打开就转调 `forward_native`；
- **走 `forward_native` 不等于跑 `native` 实现**。`CustomOp` 给 `forward_native` 的定位是「只用 PyTorch 写的版本」，但 `RMSNorm.forward_native` 里[调用的是 `ir.ops.rms_norm`](#ir-call)，一个 vLLM 的 IR 算子。IR 是 Intermediate Representation（中间表示）的缩写：模型调用 IR 算子，由这一层再选具体实现，编译器也在这一层做替换。H100 上不开编译时，它选中的是手写的 CUDA kernel；
- v0.28.0 的两个 IR 算子是 `rms_norm` 和 `fused_add_rms_norm`，带残差的调用走 [`fused_add_rms_norm.maybe_inplace`](#ir-inplace)。

`ir.ops.rms_norm(...)` 之后的路径，源码分散在 `vllm/ir/op.py`、`vllm/kernels/vllm_c.py`、`csrc/libtorch_stable/` 三处，按调用顺序是：

1. `IrOp.__call__`：不开编译时 torch wrap 默认关闭，直接调用 `IrOp._inner_call`，**不经过 PyTorch 的 Dispatcher**；
2. `IrOp.dispatch`：按优先级表 `["vllm_c", "native"]` 逐个检查，`vllm_c` 的参数检查通过，选中它；
3. `vllm_c` 这个 provider 的函数体：分配输出张量，调用 `torch.ops._C.rms_norm(output, x, weight, epsilon)`；
4. `torch.ops._C.rms_norm` 是一个 PyTorch 算子，这里才第一次进入 PyTorch 的 Dispatcher，按 CUDA 这个 DispatchKey 找到 `_C_stable_libtorch` 扩展里注册的 C++ 函数；
5. C++ 函数启动 `csrc/libtorch_stable/layernorm_kernels.cu` 里的 CUDA kernel。

把 `[4, 4096]` 这个张量代进去，每一站收到什么、交出什么：

```mermaid
%% 图：不开编译时一次 rms_norm 调用的逐站参数（Llama 3 8B，4 个请求的 decode）
sequenceDiagram
    participant L as RMSNorm.forward_cuda
    participant I as IrOp（rms_norm）
    participant P as vllm_c provider
    participant D as PyTorch Dispatcher
    participant K as C++ rms_norm 与 CUDA kernel
    L->>I: ir.ops.rms_norm(x [4, 4096] bf16, weight [4096] bf16, 1e-5, None)
    I->>I: dispatch：vllm_c.supports_args(...) 为真
    I->>P: 调用 vllm_c 的函数体
    P->>P: output = torch.empty([4, 4096], bf16)，新分配 32 KiB
    P->>D: torch.ops._C.rms_norm(output, x, weight, 1e-5)
    D->>K: 按 CUDA 键查到 _C_stable_libtorch 里的函数
    K->>K: 启动 kernel：grid 4 个 block，每个 block 512 个线程
    K-->>P: 结果已写进 output，没有返回值
    P-->>L: 返回 output [4, 4096] bf16
```

**说明**：

- `epsilon` 是 Llama 3 8B 配置里的 `rms_norm_eps`，取 1e-5；
- 只有最后两站在 C++ 和 GPU 上，前面全是 Python。PyTorch 的 Dispatcher 到第 4 站才第一次出现；
- 第二章的两种乘法顺序在这里对上了号：`native` 是参考实现，先舍入再乘；这次选中的 `vllm_c` 调用手写的 CUDA kernel，连乘完再舍入；
- kernel 启动 4 个 block、每个 block 512 个线程，是 C++ 函数按输入形状算出来的，[第五章第 2 节](#2-vllm_c-的-kernel-怎样把一行分给线程)展开。

### 2. 开编译的路径

vLLM 在 CUDA 上的默认配置是开编译：`torch.compile` 用 Inductor 后端，编译模式为 `VLLM_COMPILE`。这时有两个默认值变了：

- `custom_ops` 默认是 `none`，`RMSNorm` 这个 `CustomOp` 被关掉，`dispatch_forward` 直接返回 `forward_native`，`forward_cuda` 里的批不变检查不再经过；
- torch wrap 默认打开，`IrOp.__call__` 调用的是一个真正的 PyTorch 算子 `torch.ops.vllm_ir.rms_norm`。

「torch wrap」指 `IrOp.__call__` 要不要绕道一个注册在 PyTorch 里的算子。不绕道时它就是普通的 Python 函数调用，直接进 vLLM 自己的选择逻辑；绕道时调用的是 `torch.ops.vllm_ir.rms_norm`。开编译时必须绕道：Dynamo（`torch.compile` 里负责把模型代码记成计算图的那一步，下面的表里有）遇到普通的 Python 函数会追踪进函数体，记下的是里面的一个个调用，图里就没有一个代表整个 `rms_norm` 的节点；注册成 PyTorch 算子后，Dynamo 把它当成一个整体，图里是一个完整的节点 `vllm_ir.rms_norm`，编译 pass 才能认出它、整个换掉。

同一行代码于是变成下面的样子：

1. Dynamo 追踪模型时，把 `torch.ops.vllm_ir.rms_norm` 记成图里的一个节点，靠这个算子的 Fake 实现推出输出的形状和数据类型，不打断图（Dynamo 遇到记不下来的代码时，只好把图切成两段，中间回到 Python 执行，两段之间不能融合，这叫图断开）；
2. vLLM 的编译 pass `VllmIRLoweringPass` 找到这个节点，用节点参数的 Fake 张量调用 `IrOp.dispatch`。开编译时 CUDA 的默认优先级表是 `["native"]`，选中 `native`；
3. pass 把 `native` 的函数体追踪成一串 PyTorch 原语（转 fp32、平方、求均值、`rsqrt`、乘），替换掉这个节点；
4. Inductor 把这串原语融合，生成 Triton kernel；前后相邻的逐元素操作（如加残差、量化）在可融合时也并进来。融合省了什么，[第七章第 3 节](#3-选中-native-时融合省了什么)算。

下表只跟踪推理前向里的这一个节点。[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)讲的是前端、中端和后端的完整分工；这里不展开捕获到生成代码之间的通用图处理。FX 图是各阶段传递的数据结构，Fake 张量给节点提供张量元数据，两者都不是编译阶段。

| 在整体流程中的位置 | 角色 | 在这一行上的输入 | 在这一行上的输出 |
|---|---|---|---|
| 前端：捕获模型代码 | Dynamo 用 Fake 张量捕获计算 | Python `forward` | 含 `vllm_ir.rms_norm` 节点的 FX 图；节点带 `[4, 4096]` bf16 等张量元数据 |
| Inductor 后端：图改写 | vLLM 的 `VllmIRLoweringPass`，挂在 Inductor 的 post-grad hook | 含 `vllm_ir.rms_norm` 的 FX 图 | 该节点换成八个原语 |
| Inductor 后端：融合与代码生成 | Inductor | 改写后的 FX 图 | Triton kernel 源码 |
| 目标编译 | Triton 编译器 | Triton 源码 | GPU 上可执行的 kernel |

Table: 开编译时这一行经过的编译栈角色

**这些角色只在编译时工作**：编译结果写进磁盘缓存（[第七章第 4 节](#4-编译缓存键)），之后命中这份编译结果的每一步 decode 直接运行编译好的 kernel，不再经过 Dynamo 和图 pass。输入落到已编译范围之外时，会再编译一次。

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

## 四、契约：名字、schema、参考语义、容忍度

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

节选省略了同一文件里的输入生成器（第八章讲）和 `fused_add_rms_norm` 的定义。

**说明**：

- 函数体就是这个算子的语义：[先转成 fp32](#fp32) 再算平方均值（变量名叫 `variance`），`variance_size` 不为空时只用前 `variance_size` 维求平方均值，乘完权重后[转回输入的数据类型](#back)。这些细节没有写在任何文档里，也不需要写：**任何实现「对不对」，都是拿它的输出和这段代码的输出比**；
- [最后一行](#tol)给 float16 单独放宽容忍度，[第八章第 1 节](#1-容忍度表)讲为什么；
- 同一个文件就是契约的全部：名字（函数名）、参数与返回值（签名）、语义（函数体）、容忍度（`override_tolerance`）。

第二章手算图里的七行，对应这段代码从 `x.to(torch.float32)` 到 `* weight` 的七个操作；「先舍入再乘」的 1.859375 是它算出来的。

**为什么先转 fp32**：求平方均值那一步要把一行 4096 个平方加起来。假设一行全是 1，在 bf16 里逐个累加，和加到 256 以后就不再增长：bf16 只有 8 位有效位，256 附近相邻两个数相差 2，256 + 1 舍入回 256。最后均值算成 256 / 4096 = 0.0625，不是 1，缩放系数差了 4 倍。在一台 Intel Mac、PyTorch 2.2.2（CPU）上逐个累加的结果：

```python title="bf16 与 fp32 逐个累加 4096 个 1"
import torch

s = torch.tensor(0.0, dtype=torch.bfloat16)
for _ in range(4096):
    s = s + 1
print(s.item())     # 256.0

s = torch.tensor(0.0, dtype=torch.float32)
for _ in range(4096):
    s = s + 1
print(s.item())     # 4096.0
```

GPU 上的 kernel 不是逐个累加，而是分组求和再汇总，误差没有这么极端，但道理相同：**规约要在更宽的类型里做**。参考实现把这一点写进了语义，任何 provider 用 bf16 累加，都会在和它比对时露出来。

### 2. `@register_op` 做的四件事

`@register_op` 用这个函数构造一个 `IrOp` 对象，登记到 `IrOp.registry` 里。`IrOp.__init__` 做了四件事：

1. 用 PyTorch 的 `torch.library.infer_schema` 从函数签名推出 schema 字符串，存进 `_schema_str`。后来注册的任何实现，都必须推出**逐字相同**的 schema；
2. 把这个函数登记为名叫 `native` 的实现，`supported=True`、`supports_args=None`，表示任何平台、任何参数都能用；
3. 在 `vllm_ir` 命名空间下定义一个 PyTorch 算子 `torch.ops.vllm_ir.rms_norm`：实现挂在 `CompositeExplicitAutograd` 这个 DispatchKey 上，Fake 实现默认就用 `native` 本身；
4. 留出容忍度（`_tolerance_overrides`）和输入生成器（`_input_generator`）两个槽位给测试用。

`import vllm.ir.ops.layernorm` 执行到 `@register_op` 这一行时，一个 Python 函数被登记到了四个地方：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：@register_op 把一个参考函数登记到的四个地方
flowchart TB
    F["<b>参考实现 rms_norm</b><br/>• def rms_norm(x, weight, epsilon, variance_size=None)<br/>• 在 vllm/ir/ops/layernorm.py"]
    O["<b>IrOp 对象</b><br/>• IrOp.registry#91;'rms_norm'#93; 指向它<br/>• ir.ops.rms_norm 就是它"]
    S["<b>_schema_str</b><br/>• infer_schema 从签名推出的字符串"]
    N["<b>impls#91;'native'#93;</b><br/>• 一个 IrOpImpl，impl_fn 就是这个函数<br/>• supported = True，supports_args = None"]
    T["<b>torch.ops.vllm_ir.rms_norm</b><br/>• lib.define：登记 schema<br/>• CompositeExplicitAutograd 键 → IrOp._inner_call<br/>• Fake 实现 → _fake_call → 这个函数"]
    Q["<b>两个空槽位</b><br/>• _tolerance_overrides<br/>• _input_generator"]
    F -- "@register_op 构造" --> O
    O -- "签名" --> S
    O -- "函数本身" --> N
    O -- "PyTorch 算子" --> T
    O -- "留给测试" --> Q
```

**说明**：

- 同一个函数在图里出现了三次：作为 `native` 的 `impl_fn`、作为 Fake 实现（第七章第 1 节）、作为推出 schema 的来源；
- `torch.ops.vllm_ir.rms_norm` 的真实实现挂在 `CompositeExplicitAutograd` 这一个键上，所以无论张量在哪个设备上，PyTorch 都把调用交回 `IrOp._inner_call`，由 vLLM 自己再选（第六章第 4 节）；
- 这时还没有任何 GPU 实现，`vllm_c` 等 provider 要等 `vllm/kernels/` 被导入时才登记进 `impls`（第五章）。

另外还有两条约定：

- 参数名以 `x` 开头的被当作激活（activation），`rms_norm` 里是 `x`，`fused_add_rms_norm` 里是 `x` 和 `x_residual`。原地修改的重载只允许修改激活；
- 参数不能是只能按关键字传的（keyword-only），否则构造时就抛 `ValueError`。源码给的理由是编译 pass 替换节点时不允许带关键字参数。

### 3. schema 怎样从签名推出来

PyTorch 的 schema 是一种描述算子签名的小语言，写成一行字符串。几个读它的地方各取所需：

- Dispatcher 按它解析参数：第几个参数是张量、哪些可以为空、默认值是多少；
- Dynamo 和 Fake 实现按它知道输出有几个、是不是张量；
- 编译器按它里面的 `!` 标记判断哪些输入会被改写，改写了输入的节点不能随意重排或删掉。

`infer_schema` 按固定的规则把 Python 注解翻译过去：

| Python 参数 | schema 里的写法 | 规则 |
|---|---|---|
| `x: Tensor` | `Tensor x` | 张量 |
| `weight: Tensor | None` | `Tensor? weight` | 可以为空的类型加 `?` |
| `epsilon: float` | `float epsilon` | 浮点数 |
| `variance_size: int | None = None` | `SymInt? variance_size=None` | Python 的 `int` 写成 `SymInt`（可以是符号整数，编译时形状可能是符号）；默认值原样写进去 |
| 返回值 `-> Tensor` | `-> Tensor` | 一个张量输出 |

Table: rms_norm 的 Python 签名与推出的 schema

`SymInt` 是「符号整数」：编译时某个整数可能还不是具体的数，而是一个符号。vLLM 编译模型时不把 token 数当成固定的 4，而是记成符号（比如 `s0`），`x` 的形状记成 `[s0, 4096]`，同一份编译结果对 4 行、8 行、256 行都能用。参数写成 `SymInt`，就允许调用者传进一个由这类形状算出来的整数。

合起来，`rms_norm` 的契约 schema 是：

```text title="由 infer_schema 的映射规则推出的 rms_norm schema"
(Tensor x, Tensor? weight, float epsilon, SymInt? variance_size=None) -> Tensor
```

注意这个 schema 里**没有感叹号**：IR 算子是函数式的，不修改任何输入，输出是新分配的张量。对照第九章要讲的 C++ 算子 `torch.ops._C.rms_norm`：

```text title="csrc/libtorch_stable/torch_bindings.cpp 里 _C::rms_norm 的 schema（v0.28.0）"
rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()
```

`Tensor!` 表示这个参数会被原地写入，`-> ()` 表示没有返回值：调用者先分配好 `result`，kernel 把结果写进去。两份 schema 描述的是同一个计算，一份给编译器看（函数式，便于分析和融合），一份给 kernel 用（调用者管内存，省一次分配）。**契约层的 schema 是函数式的，实现层的 schema 可以不是**，第五章的 `vllm_c` provider 就是在两者之间做转换的那层胶水。

两种写法的差别在于输出缓冲区由谁分配。用第二章的 `[4, 4096]` 输入画出来：

![函数式 schema 与调用者分配输出的 schema：输出缓冲区由谁分配](/img/in-post/anatomy-of-an-operator-out-variant.svg)

**说明**：

- 两种写法读写的缓冲区一样多：读 x（32 KiB）和 weight（8 KiB），写一块 32 KiB 的输出。差别只在 `torch.empty` 写在算子里面还是外面；
- 调用者分配的好处是调用者能决定输出放在哪：可以复用一块已有的内存，也可以让它落在 [CUDA Graph](# "tip: CUDA 的一种执行方式：先把一串 kernel 启动连同它们读写的显存地址录下来，之后整串一次重放，省掉逐个启动的 CPU 开销。代价是重放时地址不能变，输入输出都要放在录制时的那几块显存里。vLLM 的 decode 默认用它。") 录制时固定下来的地址上。函数式的好处是编译器看得懂：输入不会被改，输出是新的，节点之间只有数据依赖；
- `vllm_c` 的函数体正好是下半部分的「调用者」：它在 Python 里 `torch.empty` 出 `output`，再交给 `_C.rms_norm`。从外面看，它又是上半部分那个函数式的算子。

### 4. 原地修改的重载

Llama 每层用两次 RMSNorm，attention 前一次、MLP 前一次；32 层之后再用一次，一共 65 次。除了第一层入口的那一次，其余 64 次都带着残差：vLLM 的 `LlamaDecoderLayer.forward` 把「加残差」和 RMSNorm 合在一次调用里。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 的 Llama 解码层里两次 RMSNorm 的位置
flowchart TB
    IN["<b>层输入</b><br/>• hidden_states #91;4, 4096#93;<br/>• residual #91;4, 4096#93;（首层入口为 None）"]
    N1["<b>input_layernorm</b><br/>• 首层：存原输入为 residual，再归一化<br/>• 其余层：先相加更新 residual，再归一化"]
    AT["<b>self_attn</b><br/>• QKV 投影、attention、输出投影"]
    N2["<b>post_attention_layernorm</b><br/>• attention 输出 + residual，存为新 residual，再归一化"]
    ML["<b>mlp</b><br/>• gate、up、down 三个投影"]
    OUT["<b>交给下一层</b><br/>• hidden_states：MLP 输出<br/>• residual：未归一化的残差和"]
    IN --> N1
    N1 -- "归一化结果" --> AT
    N1 -- "未归一化的 residual" --> N2
    AT -- "attention 输出" --> N2
    N2 -- "归一化结果" --> ML
    N2 -- "未归一化的 residual" --> OUT
    ML --> OUT
```

**说明**：`residual` 是沿旁路传递的未归一化累加值。`fused_add_rms_norm` 把当前子层的输出加进去，返回两路：未归一化的和作为新 `residual`，归一化的结果送进 attention 或 MLP。MLP 的输出留到下一层开头再加；最后一层由模型末尾的 `self.norm` 完成这次相加和归一化。

带残差的调用写作 `hidden_states, residual = self.input_layernorm(hidden_states, residual)`。这一步要先算 `x + residual`，把和存回 `residual`，再对和做 RMSNorm。手写 kernel 最省的做法是原地改写两个输入，不分配新张量。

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

`Tensor(a0!)` 表示这个参数可能被原地写入，`a0` 是别名标记。调用 `maybe_inplace` 的人（这里是 `RMSNorm.forward_native`）承诺：调用之后不再使用 `x` 和 `x_residual` 原来的值。于是实现可以原地写，也可以不写，「maybe」就是这个意思。默认重载仍然是函数式的，[第七章第 5 节](#5-原地实现怎样保持函数式语义)讲它怎样在原地实现之上保住函数式语义。

用一组小数看两个重载的差别：`x = [0, 1, 2, 3]`，`x_residual = [1, 1, 1, 1]`，`weight` 沿用第二章的 `[1, 0.5, 1.7, 1]`。`x + x_residual = [1, 2, 3, 4]`，正好是第二章的输入，所以归一化的结果也和第二章一样。

![fused_add_rms_norm 两个重载调用前后的缓冲区](/img/in-post/anatomy-of-an-operator-inplace-buffers.svg)

**说明**：

- 默认重载：调用前后 `x` 和 `x_residual` 都没变，两个结果放在新分配的张量里。真实形状下多分配两块 32 KiB，一层一次；
- `maybe_inplace`：没有新张量，`x` 变成归一化结果，`x_residual` 变成相加的和，返回的两个张量就是传进去的那两个。调用者之后只能用返回值，`x` 原来的 `[0, 1, 2, 3]` 已经没了；
- Llama 的解码层正好满足这个承诺：下一步只需要「归一化结果」送进 attention、「相加的和」作为新的残差，旧的 `x` 和 `x_residual` 都不再用。

## 五、实现：同一契约下的四个 provider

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
- 函数签名照抄参考实现，连 `variance_size: int | None = None` 这个它根本不支持的参数也照抄。原因在本章第 4 节。

四个 provider 放在一起：

| provider | 文件 | 最终调用 | `supported`：这个平台能不能用 | `supports_args`：这组参数能不能用 |
|---|---|---|---|---|
| `native` | `vllm/ir/ops/layernorm.py` | 一串 PyTorch 原语 | 恒为真 | 全部支持 |
| `vllm_c` | `vllm/kernels/vllm_c.py` | `torch.ops._C.rms_norm`（vLLM 自己的 CUDA kernel） | CUDA、ROCm、XPU | 没有 `variance_size`<br/>权重为空或与输入同 dtype |
| `oink` | `vllm/kernels/oink_ops.py` | `torch.ops.oink.rmsnorm`（外部插件注册的算子） | [compute capability](# "tip: NVIDIA 给每代 GPU 架构编的版本号：A100 是 8.0，H100 是 9.0，B200 是 10.0。kernel 用到的硬件指令要求这个号不低于某个值。") ≥ 10.0（Blackwell），且有插件注册了 `oink::rmsnorm` | 没有 `variance_size`<br/>权重不为空、连续、与输入同 dtype<br/>输入能不复制地看成二维，行步长满足对齐 |
| `aiter` | `vllm/kernels/aiter_ops.py` | `torch.ops.vllm_aiter.rms_norm`（AMD 的 [AITER](# "tip: AI Tensor Engine for ROCm，AMD 为 ROCm 提供的高性能算子库。") 库） | 装了 AITER | 没有 `variance_size`<br/>输入只能是 fp16 或 bf16<br/>权重为空或与输入同 dtype |

Table: rms_norm 的四个 provider（vLLM v0.28.0）

`oink` 的情况值得多看一眼：vLLM 不依赖 oink 这个包，`oink_ops.py` 的文件说明写着，外部插件通过 vLLM 的通用插件机制往 `oink::` 命名空间注册算子，注册了，这个 provider 就变成可用。**一个算子的实现可以来自引擎之外**，契约和选择机制都不用为它改一行。

![vLLM v0.28.0 中 rms_norm 的 IrOp 对象与四个 IrOpImpl](/img/in-post/anatomy-of-an-operator-irop-rms-norm.svg)

**说明**：

- 左边的 `IrOp` 是契约与选择的交汇点：`name`、`torch_op`、`_schema_str`、`_fake_fn` 属于契约和编译器接口，`impls` 是实现的登记簿，`_priority_impls` 是装表后的选择结果，`_tolerance_overrides` 和 `_input_generator` 属于测试；
- 右边四个 `IrOpImpl` 各带两道检查：`supported` 在注册时就算好，是一个布尔值；`supports_args` 是一个函数，每次选择时求值；
- 绿色的两个在 CUDA、不开编译的默认配置下进了优先级表；`oink`、`aiter` 已经登记，但不在表里，不会被选中。

两道检查在 H100 上对三种调用的结果：调用一是第三章的那次；调用二把 `weight` 换成 fp32（输入仍是 bf16）；调用三带 `variance_size=4`，只用每行前 4 个数求平方均值。

| provider | `supported`（H100） | 调用一：bf16，`weight` bf16 | 调用二：`weight` 换成 fp32 | 调用三：`variance_size=4` |
|---|---|---|---|---|
| `native` | 真 | 接受 | 接受 | 接受 |
| `vllm_c` | 真 | 接受 | 拒绝：dtype 不一致 | 拒绝：不支持 `variance_size` |
| `oink` | 假：compute capability 9.0 < 10.0 | 不检查 | 不检查 | 不检查 |
| `aiter` | 假：没装 AITER | 不检查 | 不检查 | 不检查 |

Table: 三种调用在 H100 上各被哪些 provider 接受

`supported` 为假的 provider 在装表时就被拿掉了，调用时根本轮不到它的 `supports_args`。调用二、调用三在 H100 上都只剩 `native` 能接，这就是[第六章第 2 节](#2-vllm-按优先级表选)「表尾必须有一个什么都接的实现」的用处。

### 2. `vllm_c` 的 kernel 怎样把一行分给线程

`vllm_c` 最后调用的 C++ 函数在 `csrc/libtorch_stable/layernorm_kernels.cu` 里启动一个 CUDA kernel。四个 provider 里只有它的 kernel 是 vLLM 自己写的，拿第三章的 `[4, 4096]` 输入看它里面怎样分工。

**kernel、grid、block、线程**：GPU 上的一个 kernel 是一段由成千上万个线程同时执行的函数。启动时要说明开多少线程，分两级：线程分成若干 block（线程块），同一个 block 里的线程能通过共享内存（shared memory，每个 block 私有的一小块片上存储）交换数据、能互相等待；所有 block 合起来叫 grid。`rms_norm` 的 C++ 函数这样定这两个数：grid 取 token 数，一行交给一个 block；一个线程一次读 16 字节，也就是 8 个 bf16，所以一行 4096 个数要 4096 / 8 = 512 个线程（token 数少于 256 时一个 block 最多 1024 个线程，大于等于 256 时最多 256 个）。

![vllm_c 的 rms_norm kernel 怎样把 [4, 4096] 分给线程](/img/in-post/anatomy-of-an-operator-kernel-threads.svg)

**说明**：

- 四个 block 互不通信，各算各的一行：RMSNorm 的规约只在一行之内，行与行之间没有依赖；
- 一行之内要把 4096 个平方加起来，分两步：先每个线程把自己的 8 个数加成一个部分和，再由 `cub::BlockReduce`（NVIDIA CUB 库提供的 block 内规约）把 512 个部分和加成一个。这一步要线程之间交换数据，所以必须在同一个 block 里；
- 缩放系数只算一次，由线程 0 写进共享内存，其他线程等它写完（`__syncthreads()`）再读，然后各自把自己那 8 个数乘完写回。整个 kernel 读两遍 `x`（求平方和一遍，乘系数一遍）、读一遍 `weight`、写一遍输出；
- 图里两个黄色方框是整个 block 只有一份的值，存放的位置不同。`s_variance` 是 kernel 里声明的共享内存变量（`__shared__ float s_variance`），线程 0 写、其余线程读；它存的是缩放系数（平方均值加 epsilon 后开方的倒数），名字沿用源码。Σx² 是 `BlockReduce` 的返回值，是每个线程的局部变量，源码只在线程 0 里用它，它不是 kernel 声明的共享内存变量；`BlockReduce` 做规约的中间过程用了另一块共享内存当临时存储（源码里的 `reduceStore`），图里没有画。

同一个文件里带残差的那个 kernel，[《算子的实现路线》](/operator-implementation-routes.html)逐行读了一遍源码。

### 3. `supported` 与 `supports_args` 为什么分开

两道检查都是「能不能用」，分开写是因为它们的求值时机和代价不同：

- `supported` 回答平台问题：这块硬件、这个库在不在。进程启动后不会变，注册时算一次，装表时就把不支持的过滤掉；
- `supports_args` 回答参数问题：这组张量的数据类型、形状、步长行不行。每次选择都要求值，所以要写得很便宜。

按一个 vLLM 进程的生命周期排开，两道检查各在哪一刻起作用：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：supported 与 supports_args 在进程生命周期里的求值时刻
flowchart TB
    A["<b>导入 vllm.kernels</b><br/>• register_impl 构造 IrOpImpl<br/>• supported 在这里算成一个布尔值，存进对象"]
    B["<b>worker 启动：装表</b><br/>• set_default 调用 _filter_priority_impls<br/>• 读 supported：为假的直接去掉"]
    C["<b>不开编译：每次调用</b><br/>• dispatch 逐个调用 supports_args<br/>• 一步 decode 65 次 RMSNorm，每次都求值"]
    D["<b>开编译：编译期，每个节点一次</b><br/>• lowering pass 用 Fake 张量调用 supports_args<br/>• 运行时不再求值"]
    A -- "表里的候选已定" --> B
    B -- "--enforce-eager" --> C
    B -- "默认" --> D
```

**说明**：`supported` 在第一个方框里就定死了，之后只是被读；`supports_args` 要等到有了具体参数才能求值，不开编译时它在热路径上，开编译时它在编译期。

`register_impl` 的文档还规定了第三件事：任何依赖全局状态的启用逻辑（比如环境变量）都不该写在这两处，而要写进优先级表。文档没有写理由，从第七章的编译缓存键能看出一个：优先级表和 provider 源文件的哈希进缓存键；环境变量只有登记在 `vllm/envs.py` 里的才进（`envs.compile_factors()` 把它们算进哈希），provider 作者自己读的、没有登记的环境变量不进。启用逻辑写在 `supports_args` 里读这样一个环境变量，它一变，磁盘上的旧编译结果仍按原来的选择编出，就会用错实现。

### 4. 注册时的检查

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

两份 schema 只有末尾不同（为了排版折成两行）：

```text title="参考实现与 my_kernel 推出的 schema（按 infer_schema 的映射规则写出）"
native：
(Tensor x, Tensor? weight, float epsilon,
 SymInt? variance_size=None) -> Tensor

my_kernel：
(Tensor x, Tensor? weight, float epsilon,
 SymInt? variance_size=None, SymInt block_size=256) -> Tensor
```

比较的是整个字符串，所以下面这些改动同样过不了：把 `epsilon` 改名成 `eps`、把 `variance_size` 的默认值改成 `0`、把 `weight` 的注解去掉 `| None`。错误在 `import vllm.kernels` 时抛出（`vllm/model_executor/layers/layernorm.py` 在文件开头就导入它），这时模型权重还没开始加载，报错信息里两份 schema 并排打印。

**签名不一致在注册时失败，参数不支持在调用时回退**：前者是契约错了，越早暴露越好；后者是这个实现做不了这组参数，交给表里的下一个实现。`block_size` 这类调参的东西属于实现内部，应该写在函数体里或者调优配置里，不能扩进契约。

## 六、选择：四个选择点与一张优先级表

选择回答「这一次用哪个实现」。第三章不开编译的那次调用，从模型代码到 kernel 一共做了四次选择，其中按可配置的策略选的只有一次。

### 1. 一次调用上的四个选择点

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：CUDA 上一次 RMSNorm 调用经过的四个选择点（不开编译）
flowchart TB
    S["<b>self.input_layernorm(x)</b>"]
    C{"① CustomOp 选方法"}
    B{"② 批不变开关"}
    I{"③ IrOp.dispatch"}
    P{"④ PyTorch Dispatcher"}
    KB["<b>rms_norm_batch_invariant</b><br/>• 固定规约顺序的 Triton kernel"]
    KC["<b>手写 CUDA kernel</b><br/>• _C_stable_libtorch 里的 C++ 函数启动"]
    KN["<b>native</b><br/>• 一串 PyTorch 原语，逐个启动 kernel"]
    FN["<b>forward_native</b><br/>• 直接进 ③"]
    S --> C
    C -- "CUDA，custom_ops = all：forward_cuda" --> B
    C -- "custom_ops 没启用 rms_norm" --> FN
    FN --> I
    B -- "VLLM_BATCH_INVARIANT=1" --> KB
    B -- "没开：调用 forward_native" --> I
    I -- "调用一：选中 vllm_c，调用 _C.rms_norm" --> P
    I -- "调用二、调用三：选中 native" --> KN
    P -- "CUDA 键只有一格" --> KC
```

调用一、二、三是[第五章第 1 节](#1-四个-provider)的三种调用：调用一是第三章的那次，调用二的 `weight` 是 fp32，调用三带 `variance_size=4`。四个选择点各按什么选：

| 选择点 | 按什么选 | 候选写在哪 | 调用一的结果 |
|---|---|---|---|
| ① `CustomOp.dispatch_forward` | 平台、`custom_ops` 配置 | 模型层 `RMSNorm` 类的 `forward_*` 方法 | `forward_cuda` |
| ② `forward_cuda` 里的批不变开关 | 环境变量 `VLLM_BATCH_INVARIANT` | `forward_cuda` 的函数体 | 没开，转调 `forward_native` |
| ③ `IrOp.dispatch` | 优先级表、每个 provider 的 `supports_args` | 部署配置与 provider 的注册 | `vllm_c` |
| ④ PyTorch Dispatcher | 张量身上的 DispatchKey | `_C::rms_norm` 在 C++ 里的注册 | CUDA 键上的 C++ 函数 |

Table: 不开编译时一次 rms_norm 调用上的四个选择点

**说明**：

- ①、② 写在模型层的代码里，改它们要改 `RMSNorm` 这个类；
- ③ 由优先级表驱动，改它只要改配置。它跳过了哪些 provider 会写进 debug 日志，开编译时 lowering pass 还把每个节点选中的 provider 记在 `selected_impls` 里。本章第 2、3 节讲它；
- ④ 每个键上只有一个实现，没有可挑的。本章第 4 节讲它为什么替代不了 ③。

**① 的平台入口**：基类 `CustomOp` 在构造时由 `dispatch_forward` 选定实例的入口。下面的方法名是分支直接引用的，不会按平台名称动态查找，也不要求子类全部覆写。

| 条件 | 选中的入口 | 子类未覆写该入口时 |
|---|---|---|
| 此算子未启用 | `forward_native` | 抛出 `NotImplementedError` |
| ROCm | `forward_hip` | 转调 `forward_cuda` |
| CPU、TPU、XPU、外部平台 | 分别走 `forward_cpu`、`forward_tpu`、`forward_xpu`、`forward_oot` | 转调 `forward_native` |
| 其余（包括 CUDA） | `forward_cuda` | 抛出 `NotImplementedError` |

Table: vLLM v0.28.0 的 CustomOp 平台入口与基类默认行为

例如 `RMSNorm` 覆写了 `forward_xpu`，使它转调 `forward_cuda`。外部平台可以用 `register_oot` 注册替换类并覆写 `forward_oot`；另加一个 `forward_某平台` 不会被自动选中。不开编译时 `custom_ops` 默认是 `all`，所以 H100 选中 `forward_cuda`。

**② 的批不变模式**：这个模式要求同一个请求在其他设置不变时，无论单独执行、与别的请求拼批，还是换一个批内位置，结果都不因这些变化而改变。打开它时，不带残差的调用走专用的 Triton kernel `rms_norm_batch_invariant`，带残差时调用已有的 `fused_add_rms_norm`；没打开则转调 `forward_native`。详见[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)。

`CustomOp` 是更早的机制，粒度是整个层；IR 算子是更新的机制，粒度是单个算子，而且选择可配置、可以在编译期执行、会算进编译缓存键。`RMSNorm.forward_cuda` 里只剩批不变这一个分支，说明层级的选择在变薄，算子级的选择在承担主要工作。三套选择机制（还有低比特线性层的 `choose_mp_linear_kernel`）怎样比较、一个好的选择层要满足什么条件，是[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)一篇的内容。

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

假设部署者在 H100 上不开编译，写了 `--ir-op-priority '{"rms_norm": ["oink", "native"]}'`，想先试 `oink`、不行就用参考实现。合并和过滤两步会把它变成：

![rms_norm 的优先级表从合并到装表（H100，不开编译，部署者写了 oink,native）](/img/in-post/anatomy-of-an-operator-priority-merge.svg)

**说明**：

- 合并只做追加：平台默认表 `vllm_c, native` 里，`native` 已经在部署者的表里，只追加 `vllm_c`，追加在最后；
- 过滤时 `native` 排在 `vllm_c` 前面，放进去就截断了。结果是部署者把 `native` 写在第二位，就等于关掉了 `vllm_c`：这一步每次 RMSNorm 都跑参考实现的那串 PyTorch 原语，不再跑手写的 CUDA kernel；
- 想要「先 `oink`、再 `vllm_c`」，部署者应该只写 `oink`，让平台默认把 `vllm_c, native` 接在后面。

常见的四种场景：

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

- 回到第三章不开编译的例子：表是 `vllm_c, native`，`x` 和 `weight` 都是 bf16、`variance_size` 为空，`vllm_c` 的检查通过，第一轮就返回；
- 假设把模型换成只用前一部分维度求平方均值的（`variance_size` 不为空），`vllm_c` 的检查不通过，循环走到 `native`，这次调用静默回退到参考实现，只留一条 debug 日志；
- 循环跑到表尾还没返回，只可能是装表逻辑有 bug，源码在这里抛 `RuntimeError`。

### 3. 热路径上的开销

不开编译时，这个循环在每一层、每一步都要跑一次。一个 32 层的 Llama 每步做 65 次 RMSNorm（每层两次，加上最后一层之后的一次），每次都要过一遍 `dispatch`。循环本身很短：

```python title="vllm/ir/op.py：IrOp.dispatch（v0.28.0，节选）"
def dispatch(self, *args, **kwargs) -> "IrOpImpl":
    """
    THIS FUNCTION IS ON THE HOT PATH (OP DISPATCH), MUST BE FAST.
    """
    if not self._priority_impls:
        ...
        return self.impls["native"]

    for impl in self._priority_impls:
        if not impl.supported:
            raise ValueError(...)
        # !ref hot-check
        if impl.supports_args(*args, **kwargs):
            return impl

        if not torch.compiler.is_compiling():
            # !ref hot-log +6
            logger.debug(
                "Skipping provider %s because it does not support "
                "%s with args=%s kwargs=%s",
                impl.provider,
                self.name,
                lazy(lambda: tensors_str_no_data(args)),
                lazy(lambda: tensors_str_no_data(kwargs)),
            )

    raise RuntimeError(...)
```

节选省略了文档字符串的前半段、未装表时的告警和两处异常的消息文字。

调用一走这段代码：表是 `[vllm_c, native]`，第一轮就在[这一行](#hot-check)返回 `vllm_c`，总共一次属性读取、一次 `supports_args` 调用（一个 lambda，比较两个 dtype、判断一个 `None`）。走到[日志](#hot-log)那里的只有被拒绝的调用，`lazy` 包住的格式化只在 debug 级别真正打印时才执行。vLLM 为这条路径做了三处省开销的安排：

- `dispatch` 的文档字符串写着「在热路径上，必须快」：循环里只调用 `supports_args`，日志用惰性求值，非 debug 级别不格式化字符串；
- 第五章第 4 节的签名检查，让 `dispatch` 能把参数原样转给 `supports_args`，不做任何参数绑定；
- 不开编译时 torch wrap 默认关闭，`ir.ops.rms_norm(...)` 直接调用 `_inner_call`，跳过一次 PyTorch 自定义算子的分发。`CompilationConfig.ir_enable_torch_wrap` 的文档把这一点写成了关闭它的理由：避免 eager 模式下自定义算子的开销。

开编译时这些开销都不存在：选择在编译期做完，运行时的图里已经没有 `vllm_ir` 节点了。

### 4. PyTorch 的 Dispatcher 为什么替代不了优先级表

> **PyTorch 已经有 Dispatcher，vLLM 为什么还要在它上面再选一次？[^q2]**

PyTorch 的每个算子（`torch.add`、`torch.ops._C.rms_norm` 都是）在 Dispatcher 里有一张表：一列一个 DispatchKey，每格最多挂一个函数。常见的键有三类：

- 后端键：`CPU`、`CUDA`、`Meta`（只推形状、不算数值）等，格里是真正干活的 kernel；
- 功能键：`AutogradCUDA` 等，格里的函数不算结果，只做一件附加的事（比如记录反向要用的信息），做完把调用转给下一个键；
- 通用键：`CompositeExplicitAutograd`、`CompositeImplicitAutograd`，格里的函数对所有后端都适用。张量不论在哪个设备上，只要它的后端那一格是空的，就落到这一格。

一次调用时，Dispatcher 把所有输入张量身上的键合成一个集合（DispatchKeySet，实现上是一个 64 位的位图），再按线程上的开关加减几个键，取其中优先级最高的一个去查表。用 `torch.add(a, b)` 举两个例子：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torch.add 在两种情况下怎样经过 Dispatcher
flowchart TB
    subgraph T1["训练：a、b 是 requires_grad=True 的 CUDA 张量"]
        direction TB
        A1["<b>键集合</b><br/>• AutogradCUDA、CUDA 等"]
        A2["<b>AutogradCUDA 格</b><br/>• 记下反向要用的节点"]
        A3["<b>CUDA 格</b><br/>• 启动加法 kernel"]
        A1 -- "最高的是 AutogradCUDA" --> A2
        A2 -- "转给下一个键" --> A3
    end
    subgraph T2["vLLM 推理：torch.inference_mode() 下的 CUDA 张量"]
        direction TB
        B1["<b>键集合</b><br/>• 没有 Autograd 类的键"]
        B3["<b>CUDA 格</b><br/>• 启动加法 kernel"]
        B1 -- "最高的是 CUDA" --> B3
    end
    T1 ~~~ T2
```

**说明**：vLLM 的 `execute_model` 带着 `@torch.inference_mode()` 装饰器，前向里产生的张量都不带求导相关的键，Dispatcher 直接落到后端那一格，少走一站。更细的机制（键的优先级顺序、redispatch）在[《PyTorch 深度实践（06）：Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里，本文用到的只是下面两个性质：

- **按身份选，不按策略选**：键描述的是「这是什么张量」，不描述「这次用哪个 kernel 更快」。同一个 CUDA 张量，一个算子在 CUDA 键上只有一个实现；
- **后注册的覆盖先注册的**：一个键上只能挂一个实现，没有「排第几」。

对训练框架来说这通常够用：一个算子在一个设备上有一个实现，按形状挑算法的事交给 [cuBLAS](# "tip: NVIDIA 的矩阵乘法库。同一个矩阵乘有多种分块算法，cuBLAS 按矩阵形状在库内部挑一种，调用者看不到。") 内部的启发式。可 `rms_norm` 在同一块 H100 上有 `native` 和 `vllm_c` 两个能用的实现（Blackwell 上还有 `oink`），哪个更快取决于开不开编译，能不能用取决于参数。**DispatchKey 只能回答「这是什么张量」，回答不了「这次用哪个实现」**，所以 vLLM 在它上面又加了一层按策略选择的机制。

`torch.ops.vllm_ir.rms_norm` 自己也是 PyTorch 算子，只是实现挂在 `CompositeExplicitAutograd` 这一个键上：不管张量在哪个设备上，Dispatcher 都把调用交给 `IrOp._inner_call`，真正的选择在那里面做。

把本文涉及的两个 PyTorch 算子在 Dispatcher 里登记的内容列出来：

| 算子 | DispatchKey | 挂的实现 | 谁注册的 |
|---|---|---|---|
| `vllm_ir::rms_norm` | `CompositeExplicitAutograd` | `IrOp._inner_call`：再按优先级表选 provider | `IrOp.__init__` 里的 `lib.impl` |
| ^^ | Fake（编译期） | `IrOp._fake_call` → 参考实现 | `IrOp.__init__` 里的 `lib._register_fake` |
| `_C::rms_norm` | `CUDA` | C++ 函数 `rms_norm`，启动 CUDA kernel | `torch_bindings.cpp` 里的 `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ...)` |

Table: 两个 rms_norm 相关算子在 PyTorch Dispatcher 里的登记

**说明**：

- 每个键只有一格。第三章那个 `[4, 4096]` 的 CUDA 张量调用 `_C::rms_norm`，Dispatcher 查到 `CUDA` 这一格，就是那个 C++ 函数，没有第二个候选；
- `vllm_ir::rms_norm` 只登记了一个与设备无关的键，等于告诉 Dispatcher「这个算子你不用选，交给我」。vLLM 的选择层就挂在这里；
- 为什么是 `CompositeExplicitAutograd` 而不是 `CompositeImplicitAutograd`：后者的含义是「这个函数由其他 PyTorch 算子组合而成，求导和编译时可以把它拆开」，编译器会把它展开成里面的原语，图里就不再有 `vllm_ir.rms_norm` 这个节点；前者表示「把我当成一个整体」。`IrOp.__init__` 旁边的源码注释写的就是这个理由：AOTAutograd（编译时生成前向、反向图的那一步）做 ATen 规范化时不会拆开 `CompositeExplicitAutograd` 的算子，节点能一直保留到 vLLM 的 lowering pass 来替换。

## 七、与编译器的接口

> **为什么 `supports_args` 只能看形状、数据类型和步长，不能看张量里的数值？[^q3]**

开编译时，算子要回答编译器的两个问题：我输出什么形状、什么类型（不然 Dynamo 没法继续往下追踪）；我在图里应该被换成什么（不然 Inductor 拿到的是一个不透明的调用）。

### 1. Fake 实现：只推形状，不算数值

Dynamo 追踪模型时，张量都是 Fake 张量：只有形状、数据类型、设备和步长，没有数据。遇到 `torch.ops.vllm_ir.rms_norm` 这个节点，Dynamo 调用它注册的 Fake 实现，拿到一个同样是 Fake 的输出，继续往下追。

![运行时的真张量与编译期的 FakeTensor](/img/in-post/anatomy-of-an-operator-fake-tensor.svg)

**说明**：

- 两列的元数据完全一样，FakeTensor 连 `device` 都报告 `cuda:0`，差别只在数据：真张量在 HBM 上有 32 KiB，FakeTensor 底下是一个不占显存的 meta 存储；
- 在 FakeTensor 上跑 `native`，`pow`、`mean`、`rsqrt` 这些原语只推算输出的形状和类型，不做任何算术，所以编译期不需要 GPU 算一遍；
- 绿色的字段就是 `supports_args` 能读的全部。`vllm_c` 的检查读 `weight.dtype == x.dtype` 和 `variance_size is None`，两列都能答；假设有人写 `x.abs().max() < 100`，在右列上没有数可比，本章第 2 节说明这为什么不允许。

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
- 中栏是选中 `native` 时的替换结果：一个节点变成参考实现里的八个 PyTorch 原语，Inductor 把这一段融合生成 Triton kernel。前后如果还有加残差、量化这类逐元素操作，也能一起融进去；
- 右栏是假设把优先级表改成 `vllm_c, native` 时的结果：一个 `empty` 加一个 `_C.rms_norm` 外部调用，Inductor 看不进 `_C.rms_norm` 里面，**融合在这里断开**；
- 节点用的是参考实现里的 PyTorch 方法名，Inductor 实际处理的是对应的 aten 算子，名字不完全相同，所以图题标了「示意」。

### 3. 选中 `native` 时融合省了什么

选中 `native` 时，一个 `vllm_ir.rms_norm` 节点被换成参考实现的八个原语。假设不融合、一个原语一个 kernel 地跑，每个 kernel 都要把整块数据从显存（HBM）读进来、再写回去。按 `[4, 4096]` 逐个算一遍账：

| 原语 | 读 | 写 |
|---|---:|---:|
| `to(float32)` | 32 KiB（bf16） | 64 KiB（fp32） |
| `pow(2)` | 64 KiB | 64 KiB |
| `mean(-1)` | 64 KiB | 16 B（4 个数） |
| `add(1e-5)`、`rsqrt` | 16 B | 16 B |
| `mul`（乘缩放系数） | 64 KiB | 64 KiB |
| `to(bfloat16)` | 64 KiB | 32 KiB |
| `mul(weight)` | 32 KiB + 8 KiB | 32 KiB |
| **合计：8 个 kernel** | **约 328 KiB** | **约 256 KiB** |
| **融合后：`x` 读两遍，`weight` 读一遍** | **72 KiB** | **32 KiB** |

Table: 参考实现逐个原语执行与融合后的显存读写量（[4, 4096] bf16，按数据大小计算）

融合后中间结果（fp32 的平方、乘了系数的值）只在寄存器里待一下，不落显存；`x` 仍要读两遍，求平方和一遍，系数算出来以后乘一遍。读写量从约 584 KiB 降到 104 KiB。decode 这一步数据很小，H100 的显存带宽是 3.35 TB/s，584 KiB 只要不到 0.2 微秒，真正的大头是启动 8 个 kernel 的固定开销。融合后还剩几次启动，由 Inductor 的融合规则决定；这张表只按数据大小算，没有在 H100 上实测 kernel 数。vLLM 手写的 CUDA kernel 是一个 kernel 做完，同样读两遍 `x`，读写量与表的最后一行相同；Inductor 的额外好处是，相邻的逐元素操作（如加残差、量化）可融合时能并进同一个 kernel。

### 4. 编译缓存键

vLLM 会把编译结果缓存到磁盘，下次启动直接加载。如果有人改了优先级表，或者改了某个 provider 的源码，旧的缓存就可能是用错的实现编出来的。`VllmIRLoweringPass.uuid()` 把两样东西拼进了缓存键：

- 每个 IR 算子当前的优先级表，例如 `rms_norm=native`；
- 表里每个 provider 的 `uuid()`，它是这个 provider 所在**源文件内容的哈希**。

此外，vLLM 在 `vllm/envs.py` 里登记的环境变量（除去一份与编译无关的忽略清单）经 `envs.compile_factors()` 也进缓存键，所以 `VLLM_USE_OINK_OPS` 这类变量变了，缓存同样作废。

`IrOpPriorityConfig.compute_hash()` 也把同样的 provider 哈希算进配置的哈希里。源码注释给了原因：provider 的函数对 Dynamo 不可见，不会出现在 Dynamo 记录的「追踪过的文件」列表里，只能手动加进去。改一行 provider 源码，缓存自动作废，代价是同一个文件里任何无关的改动也会让缓存作废。

`VllmIRLoweringPass.uuid()` 拼出来的字符串由三段组成，中间用 `|` 隔开：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：VllmIRLoweringPass.uuid() 的三段与各自的来源（H100，开编译）
flowchart TB
    U["<b>uuid() = 第一段 | 第二段 | 第三段</b>"]
    P1["<b>第一段：pass 自身</b><br/>• InductorPass.uuid()：本 pass 类源码的哈希"]
    P2["<b>第二段：每个 IR 算子的优先级表</b><br/>• rms_norm=native<br/>• fused_add_rms_norm=native"]
    P3["<b>第三段：表里每个 provider 的 uuid()</b><br/>• native：vllm/ir/ops/layernorm.py 全文的 SHA-256<br/>• 表里有 vllm_c 时：vllm/kernels/vllm_c.py 全文的 SHA-256"]
    U --> P1
    U --> P2
    U --> P3
```

拿两个改动试一下：

1. 部署者加上 `--ir-op-priority '{"rms_norm": ["vllm_c"]}'`：第二段从 `rms_norm=native` 变成 `rms_norm=vllm_c,native`，第三段多出 `vllm_c.py` 的哈希，旧缓存不命中，重新编译，这次 lowering 换上 `_C.rms_norm`；
2. 有人只在 `vllm/ir/ops/layernorm.py` 里改了一行注释：语义没变，但文件哈希变了，第三段跟着变，同样重新编译一次。这是用「整个文件的哈希」代替「函数的语义」付出的代价。

### 5. 原地实现怎样保持函数式语义

第四章第 4 节说过，`fused_add_rms_norm` 的 `vllm_c` provider 注册时带了 `inplace=True`，它会原地改写 `x` 和 `x_residual`。可默认重载的契约是函数式的，编译器假定调用后输入不变。`IrOpImpl.func_impl_fn` 处理这个矛盾：

```python title="vllm/ir/op.py：IrOpImpl.func_impl_fn（v0.28.0，节选）"
def func_impl_fn(self, *args, **kwargs) -> Any:
    if not self.inplace:
        return self.impl_fn(*args, **kwargs)

    # copy activations to ensure functional semantics
    new_args = list(args)
    # !ref clone-loop +3
    for i in self.op.activation_indices:
        assert isinstance(args[i], torch.Tensor)
        new_args[i] = args[i].clone()

    return self.impl_fn(*new_args, **kwargs)
```

**说明**：

- 实现不是原地的，直接调用；
- 实现是原地的，[把每个激活参数 `clone()` 一份](#clone-loop)，在副本上调用，原输入不受影响。`activation_indices` 是第四章第 2 节那条约定算出来的：参数名以 `x` 开头的位置，`fused_add_rms_norm` 里是第 0 和第 1 个。

拿第四章第 4 节的小例子对照：默认重载那一列里「`x`、`x_residual` 原值未动，另有两个新张量」，在 `vllm_c` 上就是这样做到的。两个新张量其实是 `x` 和 `x_residual` 的副本，`_C.fused_add_rms_norm` 在副本上原地写完，函数把副本返回。

lowering pass 用的正是 `func_impl_fn`。代价是拷贝：真实形状下每次调用复制两块 32 KiB；一步 decode 里 `fused_add_rms_norm` 调用 64 次（除第一层的 `input_layernorm` 外，每个 RMSNorm 都带残差），都走默认重载就是 128 次拷贝。想省掉拷贝的调用者，改调 `maybe_inplace` 重载，它直接调用 `impl_fn`，不复制。`RMSNorm.forward_native` 走的就是这条路。

## 八、测试：与参考实现自动比对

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

[第二章第 3 节](#3-两个都对的实现差一格)的两种乘法顺序，就是参考实现和 `vllm_c` 的 CUDA kernel：第三个元素差 0.0078125，bf16 这一行的界在 1.86 附近是 0.03075，判为通过。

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

它把「这个算子的合法输入长什么样」也放进了契约：给定 token 数、隐藏维度和数据类型，生成一组可以直接传给任何 provider 的参数。测试不用为每个 provider 各写一遍造数据的代码。比如 `generate_inputs(num_tokens=4, hidden_size=4096, dtype=torch.bfloat16)` 得到的正是第二章那组形状：`x` 是 `[4, 4096]` bf16，`weight` 是 4096 个 bf16，`epsilon` 取默认的 1e-5。`weight` 用 `randn` 生成而不是全 1，有正有负、大小不一，kernel 里把 `weight` 读错位置、漏乘一次，都会在比对里露出来。

### 3. `test_impls` 做的四项比对

`tests/kernels/ir/test_layernorm.py` 用参数化把每个可用的 provider（`native` 除外）跑一遍：数据类型取 fp16、bf16、fp32 三种，token 数取 1、8、17、32、512、2048 六种，隐藏维度取 2048、4096、5120、7168、8192 五种（对应 Llama 3.2 1B、Llama 3 8B、Llama 4 Scout、DeepSeek V3、Llama 3 70B），epsilon 取 1e-6、1e-5 两种。在 H100 上可用的 provider 只有 `vllm_c`，参数化出 3 × 6 × 5 × 2 = 180 组。`supports_args` 不接的组合会被跳过，不算失败；生成器给出的输入 `vllm_c` 全部接受，所以这 180 组都真正执行。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：test_impls 对一个 provider、一组参数做的四项比对
flowchart TB
    G["<b>输入生成器</b><br/>• generate_inputs(num_tokens, hidden_size, dtype, epsilon)<br/>• 得到 x、weight、epsilon"]
    S{"supports_args 接受吗"}
    SK["<b>跳过这一组</b>"]
    C1["<b>① 和参考实现比</b><br/>• 输出与 native 的输出<br/>• 用这个算子、这个 dtype 的容忍度"]
    C2["<b>② 经过分发和直接调用比</b><br/>• set_priority(#91;provider, native#93;) 后调用 ir.ops.rms_norm<br/>• 与直接调用 impl_fn 逐位相同"]
    C3["<b>③ 不支持的参数被拒绝</b><br/>• supports_args(x, weight, eps, 4) 为假"]
    C4["<b>④ weight 为空等于全 1</b><br/>• impl_fn(x, None, eps)<br/>• 与 impl_fn(x, ones, eps) 在容忍度内相同"]
    G --> S
    S -- "否" --> SK
    S -- "是" --> C1
    C1 --> C2
    C2 --> C3
    C3 --> C4
```

**说明**：

1. **和参考实现比**：同一组输入，provider 的输出和 `native` 的输出用本章第 1 节的容忍度比。第二章那个差一格的 1.8671875 就是在这里被判为通过的；超了，报错信息里直接提示「用 `ir.ops.rms_norm.override_tolerance(...)` 调整」；
2. **经过分发和直接调用比**：两次结果要**逐位相同**（atol 和 rtol 都是 0），证明分发层只是转发，没有改动参数或结果；
3. **不支持的参数确实被拒绝**：`supports_args` 对 `variance_size=4` 必须返回假，保证这类调用会回退到 `native`，而不是让 kernel 悄悄算错。这一项按位置参数和关键字参数各检查一次；
4. **`weight` 为空的行为**：不传 `weight` 和传一个全 1 的 `weight` 结果要相同，对应参考实现里 `if weight is not None` 那个分支。

`native` 不进 `test_impls`，它是比对的基准。它自己的性质由 `test_native_semantics` 检查：输出的形状、数据类型、设备与输入一致，输入放大 2 倍输出不变，除掉 `weight` 后每行的平方均值接近 1，`weight` 为空等于全 1。

`test_torch_opcheck` 是另一个独立的用例：对 `vllm_c`、`aiter`、`native` 三个 provider（平台不支持的跳过）各把优先级设成 `[provider, native]`，经分发对 `torch.ops.vllm_ir.rms_norm` 跑 `torch.library.opcheck`，检查 schema、Fake 实现和真实实现三者是否一致。这三个名字是写在测试里的，新 provider 要自己加进去。这一项保护的是第七章的接口：Fake 实现推出的形状和真实输出对不上，编译后的图就会出错。

**一个新 provider 只要注册上、`supported` 为真，它接受的每一组参数就自动进入这四项比对**：作者不用写比对代码，也没法绕开它。

三类检查各挡一种错：

- 数值比对（①、④）挡算错；
- 分发与拒绝的断言（②、③）挡选错实现，以及该回退却没回退；
- `opcheck` 挡编译期推出的形状、类型与真实输出不一致。

## 九、交付：从 C++ 源码到 `torch.ops._C.rms_norm`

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

- `FRAGMENT` 块[定义 schema](#def)，`IMPL(_C, CUDA, ...)` 块把 C++ 函数[挂到 CUDA 这个 DispatchKey 上](#impl)。这就是第三章第 1 节第 4 步里 Dispatcher 查到的那张表；
- 宏的名字是 `STABLE_TORCH_LIBRARY`，不是常见的 `TORCH_LIBRARY`：它只用 PyTorch 头文件 `torch/csrc/stable/` 下的稳定接口，`TORCH_BOX` 把普通 C++ 函数包装成稳定接口要求的形式。

从源码到 Python 里能调用 `torch.ops._C.rms_norm`，中间隔着构建和加载两段。用户机器上没有编译器也能用，是因为 vLLM 以 wheel 发布：wheel 是 Python 的二进制安装包（一个 zip），`pip install` 解开就能用，里面带着事先编好的 `.so`（Linux 的动态链接库，运行时由进程加载）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：_C::rms_norm 从源码到可调用的两段（构建期与运行时）
flowchart TB
    subgraph BUILD["构建期：打 wheel 时"]
        direction TB
        B1["<b>CMake 编译</b><br/>• csrc/libtorch_stable/layernorm_kernels.cu<br/>• csrc/libtorch_stable/torch_bindings.cpp 等"]
        B2["<b>vllm/_C_stable_libtorch.abi3.so</b><br/>• 打进 vLLM 的 wheel"]
        B1 -- "链接" --> B2
    end
    subgraph RUN["运行时：vLLM 进程启动"]
        direction TB
        R1["<b>vllm/platforms/cuda.py</b><br/>• 模块开头 import vllm._C_stable_libtorch"]
        R2["<b>.so 加载时的静态初始化</b><br/>• 执行 STABLE_TORCH_LIBRARY_FRAGMENT：登记 schema<br/>• 执行 STABLE_TORCH_LIBRARY_IMPL：挂上 CUDA 实现"]
        R3["<b>torch.ops._C.rms_norm 可以调用</b><br/>• Dispatcher 表里有了 CUDA 这一格"]
        R1 -- "dlopen" --> R2
        R2 -- "登记完成" --> R3
    end
    B2 -- "pip install 后在用户机器上" --> R1
```

**说明**：Python 代码里找不到 `_C.rms_norm` 的定义，它是在 `.so` 被导入的那一刻，由两个宏展开出的静态初始化代码登记进 Dispatcher 的。导入失败（比如 `.so` 和机器上的 PyTorch 对不上）时，`vllm/platforms/cuda.py` 开头那一行直接抛 `ImportError`，CUDA 平台加载不起来，进程在启动阶段就退出。

vLLM 的 `CMakeLists.txt` 里，CUDA 算子已经整体迁到一个叫 `_C_stable_libtorch` 的扩展里构建；旧的 `_C` 扩展的注释写着「ROCm only — CUDA ops migrated to _C_stable_libtorch」。迁移换来的是什么，要从 [ABI](# "tip: Application Binary Interface，二进制接口：编译好的 .so 之间调用时对符号名、对象布局、调用约定的约定。ABI 变了，旧的 .so 就不能直接加载。") 说起：

- 普通的 PyTorch C++ 扩展直接使用 libtorch 的 C++ 类（`at::Tensor` 等），编出来的 `.so` 依赖这些类的内存布局和符号名。PyTorch 每发一个版本，这些都可能变，扩展就要针对每个 PyTorch 版本各编一份；
- stable ABI 只暴露一组 C 风格的接口，PyTorch 承诺这组接口跨版本不变。用它编出来的扩展，PyTorch 升级后不用重编。

![普通 C++ 扩展与 stable ABI 扩展对 libtorch 的依赖](/img/in-post/anatomy-of-an-operator-abi-stacks.svg)

**说明**：

- 第三章那个 C++ 函数里有一句 `input.stride(-2)`。左边的写法里，它是 `at::Tensor` 的内联成员函数，编译时直接按 2.13 里 `TensorImpl` 的内存布局去读字段；PyTorch 2.14 只要调整了这个布局，旧 `.so` 读到的就是错的位置；
- 右边的写法里，同一句经过 `torch::stable::Tensor` 转成 `aoti_torch_get_strides(handle, &strides)`，一个 `extern "C"` 函数，布局由 libtorch 自己解释。`.so` 只记着这个函数名，PyTorch 承诺这组函数跨版本保留；
- 代价是每次取步长、取数据指针都多一次函数调用。这些调用都发生在 kernel 启动前的 CPU 上，次数等于 C++ 函数里取属性的次数，与张量大小无关。

vLLM v0.28.0 自己钉的是 PyTorch 2.13.0（`requirements/cuda.txt`），`CMakeLists.txt` 里还为 2.13 打了一个稳定头文件的补丁，注释写着「升到 2.14 后删掉」。交付这一层随工具链变化，变化的节奏和契约、实现都不一样。

注意命名空间仍然叫 `_C`：**交付方式换了，契约（`torch.ops._C.rms_norm` 这个名字和它的 schema）没有动，上面的 provider 一行不用改**。

## 十、串起来

### 1. 六个组成部分在 `rms_norm` 里的对应物

第二章第 4 节的六个问题，第四到第九章各答了一个。六个组成部分在 `rms_norm` 里各是什么、由谁写、什么时候起作用：

| 组成部分 | 回答的问题 | `rms_norm` 里是什么 | 谁写 | 什么时候起作用 |
|---|---|---|---|---|
| 契约 | 它算什么、什么样的输出算对 | `vllm/ir/ops/layernorm.py` 里的参考实现<br/>由它推出的 schema<br/>按数据类型的容忍度 | vLLM IR 的维护者 | 导入模块时（`@register_op`） |
| 实现 | 在某块硬件上怎么算 | `native`、`vllm_c`、`oink`、`aiter` 四个 provider | kernel 作者、硬件厂商、插件作者 | 导入 `vllm.kernels` 时（`register_impl`） |
| 选择 | 这一次用哪个实现 | 平台给的默认优先级表<br/>`supported` 与 `supports_args`<br/>外面一层 `CustomOp.dispatch_forward` | 平台维护者给默认值，部署者可以覆盖 | worker 启动时装表；每次调用或编译时选 |
| 与编译器的接口 | 编译器能不能把它留在图里、换成具体实现 | Fake 实现、`VllmIRLoweringPass`、编译缓存键 | 编译集成的维护者 | `torch.compile` 时 |
| 测试 | 怎样证明一个新实现是对的 | 容忍度表、输入生成器、`test_impls`、`opcheck` | 框架提供基础设施，实现作者补用例 | CI |
| 交付 | C++ / CUDA 代码怎样到达用户的机器 | `STABLE_TORCH_LIBRARY` 注册、`_C_stable_libtorch` 扩展 | 构建与发布的负责人 | 构建 wheel 时 |

Table: 一个算子的六个组成部分在 rms_norm 里的对应物

### 2. PyTorch 里的同一套组成部分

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

- PyTorch 的 `_fused_rms_norm` 返回**两个**张量：归一化的结果，和每一行的 `rstd`（平方均值加 epsilon 后开方的倒数）。第二个输出不是给调用者用的，是存下来留给反向 `_fused_rms_norm_backward` 用的（求导规则里的 `result1`）；
- vLLM 的 `rms_norm` 只返回一个张量，没有求导规则，也不保存任何东西：推理不做反向；

为什么反向要 `rstd`：训练时要算损失对输入的梯度。记 $$r = 1/\sqrt{\frac{1}{n}\sum_j x_j^2 + \epsilon}$$（就是 `rstd`），$$g_i$$ 是从后面传回来的、损失对 $$y_i$$ 的梯度，对 $$y_i = x_i \, r \, w_i$$ 求导得到

$$\frac{\partial L}{\partial x_i} = r \, w_i \, g_i - \frac{r^3}{n} \, x_i \sum_{j=1}^{n} w_j \, g_j \, x_j$$

两项里都有 $$r$$。前向已经算过它，存下来每行只要一个 fp32，`[4, 4096]` 的输入一共 4 个数、16 字节；不存的话，反向要把 `x` 整个再读一遍（32 KiB）、再做一次规约。**这是训练侧算子契约比推理侧多出来的典型东西：为反向多交一个输出**。
- PyTorch 的契约是几百万用户代码依赖的公共接口，每个算子要有 schema、别名标注、求导规则和标签，契约这一样最重；选择交给 DispatchKey 机械地完成，最薄。推理引擎正相反：契约多是内部接口（`torch.ops._C.*` 不对外承诺），选择最厚。

同一个 RMSNorm，训练要多出一个输出、一条求导规则和一个反向 kernel。训练侧还要多出哪些东西，是[《训练侧算子》](/training-side-operators.html)一篇的内容；两边放在一起对照，是[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)一篇的内容。

> [!NOTE] Java 经验参照：JDBC 的 Driver 与 DriverManager
>
> 契约加多个实现加按顺序挑选，Java 后端工程师在 JDBC 里见过：`java.sql.Driver` 是契约，各家数据库的驱动是实现，`DriverManager.getConnection` 按注册顺序逐个问 `acceptsURL`，用第一个接受的。`IrOp.dispatch` 按优先级表逐个问 `supports_args`，用第一个返回真的，是同一个结构。
>
> 对不上的地方有两处。第一，JDBC 驱动之间没有「参考实现」和「容忍度」：一个驱动返回的结果要么对要么错，而两个 RMSNorm kernel 的输出本来就差几个最低位，「对」要靠一张按数据类型分档的容忍度表来定义。第二，`DriverManager` 不检查驱动的方法签名，签名不对要到调用时才暴露；`IrOpImpl` 在注册时就把 schema 逐字比对了。

### 3. 缺一样会怎样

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

## 十一、本文小结

1. **一个算子由六样东西组成**：契约、实现、选择、与编译器的接口、测试、交付。kernel 只是「实现」里的一项。
2. **契约**：vLLM 把 `rms_norm` 的契约写成一个 PyTorch 原语组成的函数，连「规约在 fp32 里做」这样的细节也写在函数体里。它同时是语义定义、`native` provider 和 Fake 实现；schema 由 `infer_schema` 从签名推出，是函数式的；容忍度和放宽的理由写在同一个文件里。需要原地修改时，用 `allow_inplace=True` 多注册一个 `maybe_inplace` 重载，不改默认重载的函数式语义。
3. **实现**：`rms_norm` 有 `native`、`vllm_c`、`oink`、`aiter` 四个 provider，可以来自引擎之外。`supported` 管平台，注册时算一次；`supports_args` 管参数，每次选择时求值。实现的签名必须和参考实现逐字相同，否则注册时就抛 `ValueError`。
4. **选择**：不开编译时一次调用上有四个选择点，按可配置的策略选的只有 vLLM 的优先级表；PyTorch 的 DispatchKey 按张量的身份选，一个键上只有一个实现。表由部署者配置和平台默认值合并而成；装表时过滤掉平台不支持的，并保证表尾是一个什么参数都接的实现，所以调用时的选择是一个不会落空的循环。
5. **与编译器的接口**：Fake 实现让算子能留在图里；`VllmIRLoweringPass` 用 Fake 张量调用同一个 `dispatch`，把节点替换成选中实现的函数体。选中 `native` 时 Inductor 能跨算子融合，选中 `vllm_c` 时融合在不透明调用处断开。优先级表和 provider 源文件的哈希都进编译缓存键。
6. **测试**：按数据类型的容忍度表、输入生成器和参数化的 `test_impls`，让每个新注册的 provider 自动和参考实现比对。容忍度说的是「允许差几个最低位」：bf16 在 1.86 附近允许上下各 3 格，舍入顺序不同造成的一格差别算对。
7. **交付**：`STABLE_TORCH_LIBRARY` 注册加 `_C_stable_libtorch` 扩展，让二进制不随 PyTorch 版本重编；命名空间不变，契约不受影响。
8. **训练与推理的重心不同**：PyTorch 的契约最重（求导规则、为反向多返回的 `rstd`），选择最薄；推理引擎的选择最厚。

## 十二、自测

1. vLLM v0.28.0 里，`rms_norm` 的语义由什么定义？一个新 provider 在 bf16 上的输出和它差多少算对？

   <details markdown="1"><summary>答案</summary>
   由 `vllm/ir/ops/layernorm.py` 里那段参考实现定义：转 fp32 算平方均值，乘权重后转回输入的数据类型。bf16 用 `tolerances.py` 的默认值：每个元素满足 $$\lvert a - e \rvert \le 10^{-3} + 1.6 \times 10^{-2} \times \lvert e \rvert$$ 就算对。`rms_norm` 只对 float16 单独放宽，bf16 没有放宽。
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
   每一行的 `rstd`（平方均值加 epsilon 后开方的倒数）。它是为反向准备的：`derivatives.yaml` 里 `_fused_rms_norm` 的求导规则把它作为 `result1` 传给 `_fused_rms_norm_backward`，反向不必重算平方均值。推理不做反向，存它只会多占显存。
   </details>

7. 在 H100 上不开编译，部署者用 `--ir-op-priority` 把 `rms_norm` 的表写成 `native, vllm_c`。装好的表是什么？这一步 decode 里 RMSNorm 跑的是哪个实现？

   <details markdown="1"><summary>答案</summary>
   合并时平台默认表 `vllm_c, native` 的两项都已出现，什么也不追加，仍是 `native, vllm_c`。装表时 `native` 排第一，它接受任何参数，放进去就截断，装好的表只有 `native`。每次 RMSNorm 都跑参考实现的那串 PyTorch 原语，手写的 CUDA kernel 不会被用到。
   </details>

8. 一个新 provider 在 bf16 上对某个元素算出 1.875，`native` 的输出是 1.859375（1 到 2 之间 bf16 相邻两个数相差 0.0078125）。这个元素能通过 `test_impls` 的第一项比对吗？差几格？

   <details markdown="1"><summary>答案</summary>
   能通过。差值 0.015625，是 2 格；bf16 的默认容忍度是 $$10^{-3} + 1.6 \times 10^{-2} \times 1.859375 = 0.03075$$，0.015625 在范围内。`rms_norm` 只对 float16 放宽过容忍度，bf16 用默认值。
   </details>

[^q0]: 不开编译时依次经过六站：模型层的 `RMSNorm`（一个 `CustomOp`，构造时 `dispatch_forward` 在 CUDA 上选定 `forward_cuda`）；`forward_cuda` 里的批不变检查，不开就调 `forward_native`；IR 算子 `ir.ops.rms_norm`，torch wrap 默认关闭，直接进 `IrOp._inner_call`；`IrOp.dispatch` 按优先级表 `["vllm_c", "native"]` 和 `supports_args` 选出 `vllm_c`；`vllm_c` provider 分配输出、调用 `torch.ops._C.rms_norm`，这里才第一次经过 PyTorch 的 Dispatcher，按 CUDA 键查到 `_C_stable_libtorch` 里注册的函数；最后启动 `layernorm_kernels.cu` 里的 CUDA kernel。开编译（默认）时，`CustomOp` 被关掉，`torch.ops.vllm_ir.rms_norm` 被 Dynamo 记成图节点，`VllmIRLoweringPass` 用 Fake 张量调用 `dispatch` 选中 `native`，把节点替换成一串 PyTorch 原语，由 Inductor 融合生成 Triton kernel。详见[第三章](#三一次调用的全过程)。

[^q1]: 在 `import` 注册这个 provider 的模块时就失败，抛 `ValueError`。`register_impl` 构造 `IrOpImpl` 时，用 `torch.library.infer_schema` 从实现函数推出 schema，与参考实现的 schema 逐字比较：多一个 `block_size: int = 256`，schema 末尾就多一段 `SymInt block_size=256`，比较不通过，错误信息里同时打印两份 schema。签名属于契约，契约错了在注册时暴露；参数不支持则属于选择，在调用时静默回退到表里的下一个实现。详见[第五章第 4 节](#4-注册时的检查)。

[^q2]: 因为 DispatchKey 按张量的身份选实现（在哪种设备上、要不要求导、是不是 Fake 张量），一个算子在一个键上只能挂一个实现，后注册的覆盖先注册的。推理引擎里同一个算子在同一块卡上有多个能用的实现（H100 上的 `rms_norm` 有 `native` 和 `vllm_c`），能不能用取决于参数，哪个更快取决于开不开编译和部署配置，这需要一个按策略选的层：有序的候选表、实现自己声明能力（`supported`、`supports_args`）、表尾保证有一个什么都接的实现。`torch.ops.vllm_ir.rms_norm` 本身只挂在 `CompositeExplicitAutograd` 一个键上，Dispatcher 把调用交给 `IrOp._inner_call`，真正的选择在里面做。详见[第六章](#六选择四个选择点与一张优先级表)。

[^q3]: 因为开编译时，`VllmIRLoweringPass` 用节点上记录的 Fake 张量调用同一个 `IrOp.dispatch` 来选实现，Fake 张量只有形状、数据类型、设备和步长，没有数据。读数值的检查在编译期无法求值；即使能求值，编译期选定的实现也要对之后所有输入都成立，而数值每一步都不同。详见[第七章第 2 节](#2-vllmirloweringpass-的替换)。
