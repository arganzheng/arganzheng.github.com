---
layout: post
series: operator-engineering
title: "算子工程（02）：算子的实现路线"
subtitle: "Operator Implementation Routes: Composition, Compiler Generation, Pattern Replacement and Hand-Written Kernels"
tags: [Operator, Kernel, vLLM, PyTorch, Inductor, Triton, CUTLASS, AI-Infra]
catalog: true
---

[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)把 vLLM v0.28.0 的 RMSNorm 从需求做到了交付，其中「写实现」一步有一个决定没有展开：同一份契约用哪种办法实现。它直接关系到一个现象：同一块 H100 上，开编译时默认跑的是参考实现经 [Inductor](# "tip: torch.compile 的默认后端编译器：拿到 PyTorch 原语组成的计算图，把能合并的操作合成少数几个 kernel，在 GPU 上生成 Triton 代码。") 生成的 [Triton](# "tip: OpenAI 开源的 GPU kernel 语言，用 Python 写，以一块数据（tile）为单位编程，首次调用时编译成 GPU 机器码。") kernel，不开编译时默认跑的是手写的 CUDA kernel。这一篇回答这个问题，并把「实现」这一步展开：同一个契约，有几种完全不同的做法。

例子换成 Llama 解码层里带残差的那次归一化，并假设模型是 FP8 静态量化的（激活用一个 per-tensor 的 scale；FP8 和 scale 是什么，第二章开头讲）：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer.forward 里带残差的归一化（v0.28.0，节选）"
hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
hidden_states = self.mlp(hidden_states)
```

第一行做两件事：`residual = hidden_states + residual`，再对和做 RMSNorm。第二行的 `mlp` 第一步是 `gate_up_proj` 这个 FP8 线性层，它要先把输入量化成 FP8 才能做矩阵乘。所以从 bf16 的 `hidden_states` 到 FP8 的矩阵乘输入，中间是三步逐元素或按行的计算：**加残差、RMSNorm、量化**。全文都用这三步做例子。本文的核心问题是：

> **同一个 RMSNorm，vLLM 开 Inductor 时默认用参考实现，不开时默认用手写 kernel，为什么？[^q0] 一个算子团队应该押注哪几种 kernel 技术栈？[^q1]**

> **手写 kernel 比编译器生成的快，只在它单独跑的时候成立。一个不透明的手写 kernel 会挡住编译器的跨算子融合，所以「快不快」要放到整张图上算。**

## 一、总览

本文按**一段计算从源码到 kernel 走哪条路**来组织。第二章把「加残差、RMSNorm、量化」这三步按四条路线各实现一遍；第三章展开其中 vLLM 自己维护的那一条，即图上的融合 pass；第四章用前两章的结果回答核心问题：vLLM 的默认值为什么这样定；第五到七章讲选了手写 kernel 之后的约束：第五、六章是不透明算子的代价、与 CUDA Graph 的配合，第七章回到手写这条路线，看可选的技术栈。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从四条实现路线到默认值、约束与技术栈
flowchart TB
    subgraph GR["路线（第二、三章）"]
        direction TB
        C2["<b>四条实现路线（第二章）</b><br/>• 原语组合、编译器生成<br/>• 图上按模式替换、直接手写"]
        C3["<b>vLLM 的融合 pass（第三章）</b><br/>• 13 个文件、18 个 pass 类<br/>• 先融合、再 lowering"]
        C2 -- "第三条由 vLLM 维护" --> C3
    end
    C4["<b>开编译时默认走参考实现（第四章）</b><br/>• 不开编译：手写 kernel 单点快<br/>• 开编译：参考实现能被融合"]
    subgraph GC["选手写 kernel 的约束（第五到七章）"]
        direction TB
        C5["<b>不透明算子的代价（第五章）</b><br/>• Inductor 不融合外部调用<br/>• Fake 实现、函数化的拷贝"]
        C6["<b>与 CUDA Graph 的配合（第六章）</b><br/>• FULL_AND_PIECEWISE，在 attention 处切开<br/>• 切口也是融合的边界"]
        C7["<b>手写的技术栈（第七章）</b><br/>• CUDA C++、CUTLASS、CuTe DSL<br/>• Triton、TileLang、Helion"]
        C5 -- "非手写不可时用什么写" --> C7
        C6 -- "JIT 栈要在捕获前编译" --> C7
    end
    C3 -- "两条融合路线何时生效" --> C4
    C4 -- "选手写 kernel 要付什么" --> C5
    C4 -- "选中的 kernel 还要能被捕获" --> C6
    classDef route fill:#fff3e0,stroke:#b45309
    classDef why fill:#e3f2fd,stroke:#1565c0
    classDef cons fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 route
    class C4 why
    class C5,C6,C7 cons
```

**说明**：

- **路线 ① 四条实现路线**：同一段计算的四种做法：原语组合、编译器生成、图上按模式替换、直接手写（[第二章](#二四条实现路线)）。
- **路线 ② vLLM 的融合 pass**：四条里最依赖引擎的一条，由 vLLM 自己维护：13 个文件、18 个 pass 类，先融合、再 [lowering](# "tip: vLLM 的编译 pass VllmIRLoweringPass 把图里的 IR 算子节点换成优先级表选中的那个实现：选中 native 就换成一串 PyTorch 原语，选中 vllm_c 就换成一次 torch.ops._C 调用。")（[第三章](#三vllm-的融合-pass)）。
- **取舍：开编译时默认走参考实现**：把前两章的四种做法放到 vLLM 的两种运行方式里比，得出默认值（[第四章](#四开编译时默认走参考实现的原因)）。
- **约束 ① 不透明算子的代价**：编译器一侧：Inductor 不融合外部调用，还要补 [Fake 实现](# "tip: 只根据输入的形状、数据类型推出输出的形状、数据类型，不做真实计算的函数。编译器追踪模型时用它代替真 kernel。")、付[函数化](# "tip: 编译器把会原地修改输入的算子改写成「先拷贝、再改拷贝、返回拷贝」的纯函数形式，图上的分析和变换才好做。第五章第 2 节有缓冲区图。")的拷贝（[第五章](#五不透明算子的代价)）。
- **约束 ② 与 [CUDA Graph](# "tip: 把一串 kernel 启动录下来，之后一次回放，省掉每个 kernel 的 CPU 启动开销。第六章第 1 节展开。") 的配合**：选中的 kernel 还要能被捕获；在 attention 处切开的切口也是融合的边界（[第六章](#六与-cuda-graph-的配合)）。
- **约束 ③ 手写的技术栈**：人力一侧：非手写不可时用什么写，六种技术栈各自换来什么、锁定什么（[第七章](#七手写的技术栈)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 四条实现路线 | 场景、FP8 与一行的手算<br/>原语组合：eager 下 16 个原语<br/>编译器生成：16 个节点融成 1 个 kernel<br/>图上按模式替换：`FUSED_OPS` 表<br/>直接手写：一行两遍循环<br/>`rms_norm` kernel 怎样把一行分给线程<br/>四条路线的对比 |
| 三 | vLLM 的融合 pass | 13 个文件、18 个 pass 类，在一层里的位置<br/>pass 的执行顺序，各步之后的节点<br/>一个 pass 的内部：模式、替换、匹配过程<br/>默认打开哪些：五种部署 |
| 四 | 开编译时默认走参考实现的原因 | 不开编译：手写 kernel 单点快<br/>开编译：参考实现能被融合，带宽受限<br/>例外：块量化模型打开 CustomOp 再用融合 pass 补回来<br/>练习 |
| 五 | 不透明算子的代价 | Inductor 怎样对待外部调用：调度节点与融合判定<br/>四项代价，函数化的拷贝<br/>vLLM 接受不透明的地方 |
| 六 | 与 CUDA Graph 的配合 | 捕获、回放与 51 个档位<br/>FULL_AND_PIECEWISE<br/>切口也是融合的边界<br/>手写 kernel 要满足的条件 |
| 七 | 手写的技术栈 | vLLM v0.28.0 里用到的六种，从源码到机器码<br/>各自换来什么、锁定什么<br/>押注几种 |
| 八 | 本文小结 |  |
| 九 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、四条实现路线

三步计算的语义由 IR 算子 `fused_add_rms_norm` 的参考实现和量化层的参考实现共同给出。IR 算子是 vLLM 在模型代码和各家 kernel 之间定义的一层算子：模型只调用 `vllm.ir.ops.fused_add_rms_norm`，具体跑哪个实现（vLLM 叫 provider：只用 PyTorch 原语写的 `native`、手写 CUDA 的 `vllm_c` 等）由一张按平台给的优先级表决定，编译器也在这一层上做替换。同一段语义有四种落到 kernel 上的办法。先把场景和三步各算什么讲清楚。

**场景**：Llama 3 8B（`hidden_size` 4096，32 层，`rms_norm_eps` 1e-5）的 FP8 静态量化版本，跑在一块 H100 上。decode（推理引擎每一步给每个请求生成 1 个 token 的阶段）一步有 64 个请求，每个请求 1 个 token 进模型，所以 `hidden_states` 和 `residual` 都是 `[64, 4096]` 的 bf16，各占 64 × 4096 × 2 B = 512 KiB；prefill（一次处理整段提示词的阶段）一个 8192 token 的 batch 时是 `[8192, 4096]`，各占 64 MiB。下文用 T 表示这一步的 token 数。

**FP8 和静态 scale**：FP8 是 8 位浮点数。H100 的 Tensor Core（GPU 上专做矩阵乘的单元）能直接算 FP8 × FP8 的矩阵乘，读的字节是 bf16 的一半，所以 FP8 模型的线性层要求输入也是 FP8。vLLM 用的 `float8_e4m3fn` 格式有 1 位符号、4 位指数、3 位尾数，最大只能表示 448，而且数越大越稀：64 到 128 之间每隔 8 才有一个可表示数，256 到 448 之间每隔 32 一个。所以 bf16 的激活不能直接转，要先除以一个 scale，把数值压到 ±448 以内再转；矩阵乘之后再乘回 scale。「静态 per-tensor」指整个激活张量共用一个 scale，而且这个 scale 是离线用样本数据标定好、存在权重文件里的常数，运行时不用再算（第 1 节有三种量化粒度的对比图）。

**手算一行**：沿用[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)的玩具数，一行只有 4 个数：`x` = [0, 1, 2, 3]，`residual` = [1, 1, 1, 1]，`weight` = [1, 0.5, 1.7, 1]（bf16 存不下 1.7，存成 1.703125），scale 取 0.004。下图每一步的数值都在 PyTorch 2.2.2（CPU）上按参考实现算过：

![加残差、RMSNorm、静态 FP8 量化在一行 4 个数上的逐步结果](/img/in-post/operator-implementation-routes-toy-three-steps.svg)

**说明**：

- 加残差得到的和 [1, 2, 3, 4] 有两个去处：交给 RMSNorm，同时作为新的 `residual` 传给下一层。所以这一段有两个输出；
- RMSNorm 里唯一要看整行的是求平方的均值 7.5，其余都是逐个元素算。RMSNorm 的公式和它在 Llama 一层里的位置见[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)；
- 第三个数 1.85938 乘 250 是 464.8，超过 448，被截成 448：标定 scale 时见过的最大值是 448 × 0.004 = 1.792，这一行比它大。转成 FP8 后，矩阵乘看到的这一行相当于 [0.352, 0.352, 1.792, 1.408]（每个数乘回 0.004）；
- 三步里只有第二步要看整行，第一步和第三步都只看自己那个元素。所以**三步可以合进一个「一行交给一组线程」的 kernel**，四条路线的差别在于由谁、在什么时候把它们合起来。

### 1. 原语组合：参考实现本身就能跑

第一条路线是只用 PyTorch 原语写，不写任何 kernel。vLLM 的契约文件就是这么写的：

```python title="vllm/ir/ops/layernorm.py：fused_add_rms_norm 的参考实现（v0.28.0，节选）"
@register_op(allow_inplace=True)
def fused_add_rms_norm(x, x_residual, weight, epsilon, variance_size=None):
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    # !ref add +1
    x = x + x_residual.to(torch.float32)
    x_residual = x.to(orig_dtype)
    # !ref norm +4
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + epsilon)
    if weight is not None:
        x = x.to(weight.dtype) * weight
    return x.to(orig_dtype), x_residual
```

节选去掉了类型注解和 `variance_size` 的分支。量化那一步也有一个原语版本，在 `QuantFP8.forward_native` 里：

```python title="vllm/model_executor/layers/quantization/input_quant_fp8.py：QuantFP8.forward_native 的静态量化分支（v0.28.0，节选）"
# !ref q-scale +3
out = (
    x.to(torch.float32)
    * group_broadcast(scale.to(torch.float32), x.shape[-2:]).reciprocal()
)
# !ref q-cast
out = out.clamp(_FP8_MIN, _FP8_MAX).to(_FP8_DTYPE)
```

**说明**：

- [加残差](#add)、[归一化](#norm)、[乘 scale 的倒数](#q-scale)、[截断并转成 FP8](#q-cast)，每一行都是一两个 PyTorch 原语；
- eager 模式（不编译，Python 执行到哪一行就算哪一行）下，**每个原语都是一次独立的 kernel 启动**：CPU 把这一个原语对应的 kernel 发给 GPU，GPU 算完把结果整个写回 [HBM](# "tip: High Bandwidth Memory，GPU 的显存。H100 SXM 的 HBM3 读写合计约 3.35 TB/s。")，下一个原语再从 HBM 读出来；
- 这条路线换来的是：哪块硬件都能跑，是[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)说的语义定义、`native` provider 和 Fake 实现，也是其他三条路线的对拍基准。

`_FP8_MIN`、`_FP8_MAX` 是 ±448，`_FP8_DTYPE` 在 NVIDIA GPU 上是 `torch.float8_e4m3fn`。`group_broadcast` 把 scale 扩展成能和 `x` 逐元素相乘的形状：静态 per-tensor 的 scale 只有一个数，不用扩展；按组量化时每组一个 scale，要先沿组内方向复制。三种粒度的 scale 形状如下：

![三种 FP8 量化粒度的 scale 形状](/img/in-post/operator-implementation-routes-quant-granularity.svg)

**说明**：

- 颜色相同的元素共用一个 scale。粒度越细，每个 scale 管的数越少，截断和舍入的误差越小，代价是 scale 要在运行时算（「动态」）、要多存；
- 本文的例子是最左边那种：一个离线标定的数，量化就是「乘它的倒数、截断、转 FP8」三个逐元素操作；
- 动态 per-token 和 per-group 要先求每行或每组的绝对值最大值，再除以 448 得到 scale，这一步本身是一次规约。第四章第 3 节的块量化模型用的是最右边那种。

把两段参考实现接起来、在 T = 64 的输入上执行一遍，用 PyTorch 的 `TorchDispatchMode`（能截获每一次 ATen 原语调用的钩子；ATen 是 PyTorch 的 C++ 算子库）记下实际调用的原语，在 PyTorch 2.2.2（CPU）上得到 16 次调用。按每个张量读或写一次计 HBM 流量，`[T, 1]` 和 `[1]` 的小张量忽略：

| # | ATen 原语 | 输出 | 每元素读 + 写（B） |
|---:|---|---|---:|
| 1 | `_to_copy`（x 转 fp32） | `[64, 4096]` fp32 | 2 + 4 |
| 2 | `_to_copy`（residual 转 fp32） | `[64, 4096]` fp32 | 2 + 4 |
| 3 | `add`（加残差） | `[64, 4096]` fp32 | 8 + 4 |
| 4 | `_to_copy`（和转 bf16，新 residual） | `[64, 4096]` bf16 | 4 + 2 |
| 5 | `pow` | `[64, 4096]` fp32 | 4 + 4 |
| 6 | `mean` | `[64, 1]` fp32 | 4 + 0 |
| 7 | `add`（加 epsilon） | `[64, 1]` fp32 | 0 |
| 8 | `rsqrt` | `[64, 1]` fp32 | 0 |
| 9 | `mul`（乘系数） | `[64, 4096]` fp32 | 4 + 4 |
| 10 | `_to_copy`（转 bf16） | `[64, 4096]` bf16 | 4 + 2 |
| 11 | `mul`（乘 weight） | `[64, 4096]` bf16 | 2 + 2 |
| 12 | `_to_copy`（转 fp32） | `[64, 4096]` fp32 | 2 + 4 |
| 13 | `reciprocal`（scale 取倒数） | `[1]` fp32 | 0 |
| 14 | `mul` | `[64, 4096]` fp32 | 4 + 4 |
| 15 | `clamp` | `[64, 4096]` fp32 | 4 + 4 |
| 16 | `_to_copy`（转 FP8） | `[64, 4096]` fp8 | 4 + 1 |
| | 合计 | | 87 |

Table: eager 下加残差、RMSNorm、静态 FP8 量化逐个执行的 16 个原语

**说明**：

- 参考实现末尾的 `x.to(orig_dtype)` 没有出现在表里：`x` 已经是 bf16，转成同一类型直接返回自己，不启动 kernel；
- 16 次 kernel 启动、每元素 87 字节，T = 64 时是 262,144 × 87 B = 21.75 MiB。真正必须经过 HBM 的只有读 `x`、`residual` 和写新 `residual`、FP8 输出：每元素 2 + 2 + 2 + 1 = 7 B，即 1.75 MiB。多出来的 80 字节都是中间结果写下去又读回来；
- 下面三条路线做的都是同一件事：把这 16 步放进一个 kernel，只留下那 7 字节。

### 2. 编译器生成：Inductor 把原语融成一个 kernel

第二条路线是把同样的原语交给 `torch.compile`。它分三步：Dynamo 执行模型的 Python 代码，把遇到的 PyTorch 操作记成一张 [FX](# "tip: torch.fx，PyTorch 的图表示：一串 Node，每个 Node 是一次函数或算子调用，记录参数和输出。") 图；AOTAutograd 把图拆到 ATen 原语一级，并改写成没有原地修改的函数式图；Inductor 的调度器把相邻的逐元素和规约操作合并成一个节点，再为每个合并后的节点生成一个 Triton kernel（在 CPU 上生成 C++ kernel）。

这三步的原语在图里是什么样子，可以用 `make_fx`（不经过 Dynamo、直接把一个函数追踪成 ATen 一级 FX 图的工具）看到。下面是 PyTorch 2.2.2（CPU）上追踪「加残差 + RMSNorm + 静态量化」得到的图，形状用的是 `[4, 4096]`：

```text
def forward(self, x_1, residual_1, weight_1, scale_1):
    _to_copy = torch.ops.aten._to_copy.default(x_1, dtype = torch.float32)
    _to_copy_1 = torch.ops.aten._to_copy.default(residual_1, dtype = torch.float32)
    add = torch.ops.aten.add.Tensor(_to_copy, _to_copy_1)
    _to_copy_2 = torch.ops.aten._to_copy.default(add, dtype = torch.bfloat16)
    pow_1 = torch.ops.aten.pow.Tensor_Scalar(add, 2)
    mean = torch.ops.aten.mean.dim(pow_1, [-1], True)
    add_1 = torch.ops.aten.add.Tensor(mean, 1e-05)
    rsqrt = torch.ops.aten.rsqrt.default(add_1)
    mul = torch.ops.aten.mul.Tensor(add, rsqrt)
    _to_copy_3 = torch.ops.aten._to_copy.default(mul, dtype = torch.bfloat16)
    mul_1 = torch.ops.aten.mul.Tensor(_to_copy_3, weight_1)
    _to_copy_4 = torch.ops.aten._to_copy.default(mul_1, dtype = torch.float32)
    reciprocal = torch.ops.aten.reciprocal.default(scale_1)
    mul_2 = torch.ops.aten.mul.Tensor(_to_copy_4, reciprocal)
    clamp = torch.ops.aten.clamp.default(mul_2, -448.0, 448.0)
    _to_copy_5 = torch.ops.aten._to_copy.default(clamp, dtype = torch.float8_e4m3fn)
    return (_to_copy_5, _to_copy_2)
```

输出里每行末尾原本还有 `;  x_1 = None` 这类标记（FX 生成代码时标出「这个变量之后不再用」），这里去掉了。16 个节点和上一节 eager 下的 16 次调用一一对应。Inductor 拿到这样一张图，能把 16 个节点合进一个 kernel：每一行做一次规约，规约结果直接在寄存器（每个 GPU 线程私有、最快的存储）里用于后面的逐元素计算，中间结果不落 HBM。

![加残差、RMSNorm、静态 FP8 量化的 16 个 FX 节点融合成一个 kernel](/img/in-post/operator-implementation-routes-fx-fused.svg)

**说明**：

- 左边 4 个输入只在第一次用到时从 HBM 读一次，右边 2 个输出只写一次；中间 14 个节点的结果都留在寄存器里，T = 64 时 HBM 流量从 21.75 MiB 降到 1.75 MiB；
- 能合并的前提是每一行的计算互不依赖：`mean` 只在一行之内求和，所以一行交给一组线程，这组线程算完均值接着把这一行剩下的步骤做完；
- `_to_copy_2`（新 `residual`）在规约之前就能写出：`add` 的结果转成 bf16 写回 HBM，同一份 `add` 留在寄存器里接着求平方和、乘系数，不用再从 HBM 读一次。

vLLM 的配置文档把这一点写成了默认值的依据：`CompilationConfig.custom_ops` 的说明里写着「Inductor generates (fused) Triton kernels for disabled custom ops」，判断是否打开归一化融合 pass 的函数 `enable_norm_fusion` 的文档写着「otherwise Inductor handles fusion」。

这条路线不用写 kernel，换来的融合范围由编译器决定：前后接什么逐元素操作，它都能一起融。代价在启动时间：vLLM 把编译结果缓存到磁盘（缓存键见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)），但第一次启动要等编译。`OptimizationLevel` 的文档把它写成一个档位选择：O0 不编译、启动最快，默认的 O2 编译并捕获 CUDA Graph，「用启动时间换性能」。

### 3. 图上按模式替换：认出一段子图，换成手写的融合 kernel

第三条路线也开编译，但不让 Inductor 生成这一段，而是在图上认出「`fused_add_rms_norm` 后面跟着一次静态 FP8 量化」这个模式，把它整段换成一个手写的融合算子 `torch.ops._C.fused_add_rms_norm_static_fp8_quant`。「模式」是一小段用算子写成的 Python 函数，追踪成一张小 FX 图；「认出」是在模型的大图里找一组节点，它们调用的算子和彼此的连接方式与小图完全相同。做这件事的是 vLLM 的 `RMSNormQuantFusionPass`，第三章第 3 节有匹配前后的图。

这条路线换来的是：手写 kernel 的单点性能，加上跨算子融合。代价是**每一种组合都要有人先写好一个融合 kernel、再写一个模式**。pass 用一张表查「这种组合有没有现成的融合 kernel」：

```python title="vllm/compilation/passes/fusion/rms_quant_fusion.py：FusedRMSQuantKey 与 FUSED_OPS（v0.28.0，节选）"
class FusedRMSQuantKey(NamedTuple):
    quant: QuantKey
    fused_add: bool


FUSED_OPS: dict[FusedRMSQuantKey, OpOverload] = {
    FusedRMSQuantKey(
        kFp8StaticTensorSym, False
    ): torch.ops._C.rms_norm_static_fp8_quant.default,
    # !ref fo-static +2
    FusedRMSQuantKey(
        kFp8StaticTensorSym, True
    ): torch.ops._C.fused_add_rms_norm_static_fp8_quant.default,
    FusedRMSQuantKey(
        kFp8DynamicTokenSym, False
    ): torch.ops._C.rms_norm_dynamic_per_token_quant.default,
    FusedRMSQuantKey(
        kFp8DynamicTokenSym, True
    ): torch.ops._C.rms_norm_dynamic_per_token_quant.default,
}
# !ref fo-block +6
if hasattr(torch.ops._C, "rms_norm_per_block_quant"):
    _rms_norm_per_block_quant = torch.ops._C.rms_norm_per_block_quant.default
    FUSED_OPS[FusedRMSQuantKey(kFp8Dynamic128Sym, False)] = _rms_norm_per_block_quant
    FUSED_OPS[FusedRMSQuantKey(kFp8Dynamic128Sym, True)] = _rms_norm_per_block_quant
    FUSED_OPS[FusedRMSQuantKey(kFp8Dynamic64Sym, False)] = _rms_norm_per_block_quant
    FUSED_OPS[FusedRMSQuantKey(kFp8Dynamic64Sym, True)] = _rms_norm_per_block_quant
```

节选去掉了 `FusedRMSQuantKey` 的文档字符串、`__str__` 和 `# noqa` 注释。键的两个字段：`quant` 是量化方式（数据类型、scale 的粒度、静态还是动态、是否对称），`fused_add` 是归一化之前有没有加残差。

**说明**：

- 本文的例子是[第二项](#fo-static)：键（`kFp8StaticTensorSym`，`True`），即静态 per-tensor 的对称 FP8 量化、带残差，值就是那个手写融合算子；
- [按组量化](#fo-block)的四项只在 `_C` 扩展里编了 `rms_norm_per_block_quant` 时才加进表（它只有 CUDA 版本），分组大小 128 和 64、有无残差共用一个算子；
- 一共 8 项。换成 NVFP4（NVIDIA 的 4 位浮点格式）量化、或者归一化换成 LayerNorm，表里没有，这条路线就不生效。每多一种组合，就要多写一个 CUDA kernel、多注册一个模式。

### 4. 直接手写：在 kernel 里把三步做完

第四条路线是直接写 kernel。被第三条路线换进图里的，就是 `csrc/libtorch_stable/layernorm_quant_kernels.cu` 里的这个 CUDA kernel：

```cpp title="csrc/libtorch_stable/layernorm_quant_kernels.cu：fused_add_rms_norm_static_fp8_quant_kernel 的通用版本（v0.28.0，节选）"
// 一个 block 处理一行（一个 token）
for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
  scalar_t z = input[blockIdx.x * input_stride + idx];
  // !ref k-add +3
  z += residual[blockIdx.x * hidden_size + idx];
  float x = (float)z;
  variance += x * x;
  residual[blockIdx.x * hidden_size + idx] = z;
}
// !ref k-reduce
variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);
if (threadIdx.x == 0) {
  s_variance = rsqrtf(variance / hidden_size + epsilon);
}
__syncthreads();

float const scale_inv = 1.0f / *scale;
for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
  float x = (float)residual[blockIdx.x * hidden_size + idx];
  float w = (float)weight[idx];
  // !ref k-round
  scalar_t out_norm = static_cast<scalar_t>(x * s_variance * w);
  // !ref k-quant +1
  out[blockIdx.x * hidden_size + idx] = scaled_fp8_conversion<true, fp8_type>(
      static_cast<float>(out_norm), scale_inv);
}
```

节选省略了函数签名和 `__shared__` 变量的声明。同一个文件里还有一个按 16 字节向量读写的特化版本，用于 fp16 / bf16 输入。

读这段代码要知道 CUDA 的几个内置变量。一个 kernel 启动时开出一个 grid，grid 由若干 block（线程块）组成，每个 block 里有若干线程；`blockIdx.x` 是当前 block 的编号，`threadIdx.x` 是线程在 block 里的编号，`blockDim.x` 是一个 block 的线程数。这个 kernel 的 grid 取 token 数，`blockIdx.x` 就是行号；`idx += blockDim.x` 的循环让一个 block 的线程轮流认领一行里的元素。同一个 block 的线程能通过共享内存（`__shared__`，每个 block 私有的一小块片上存储）交换数据，`__syncthreads()` 让它们等齐。把它放到玩具那一行上，假设一个 block 只有 2 个线程：

![fused_add_rms_norm_static_fp8_quant_kernel 在一行上的两遍循环](/img/in-post/operator-implementation-routes-fused-kernel-threads.svg)

**说明**：

- 第一个循环[加残差、累加平方和、把和写回 `residual`](#k-add)，用 CUB（NVIDIA 的 CUDA 基础算法库）的 [`BlockReduce`](#k-reduce) 在 block 内把各线程的部分和加起来，再由线程 0 算出这一行的 `rsqrt` 放进共享内存；
- 第二个循环重新读一遍刚写回的 `residual`（这一行 8 KiB，多半还在缓存里），[先把归一化结果舍入到输入的数据类型](#k-round)，再[乘 scale 的倒数并转 FP8](#k-quant)。`scaled_fp8_conversion` 做的就是「乘 `scale_inv`、截到 ±448、用硬件指令转 FP8」；
- 这个 kernel 只认「加残差 + RMSNorm + 静态 per-tensor FP8 量化」这一种组合。换成动态 per-token 量化，要另一个 kernel（`rms_norm_dynamic_per_token_quant`）。

图里第三个数的归一化结果是 1.86719，参考实现算出来是 1.85938，差了 bf16 的一个最小单位（0.0078125）：kernel 在 fp32 里连乘 `x × s_variance × w` 后舍入一次，参考实现先舍入成 bf16 再乘 `weight`，又舍入一次。两者乘 250 都超过 448，FP8 结果都是 448；其余三个数两边相同。源码注释说先舍入到 `scalar_t` 再量化，是为了在 FP8 的边界上和「先归一化、再单独量化」的组合路径结果一致：组合路径里量化 kernel 读到的就是 bf16 的归一化结果。**手写 kernel 不仅要快，还要和参考实现对得上**，这是[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)的话题。

### 5. `vllm_c` 的 `rms_norm` kernel 怎样把一行分给线程

第 4 节的融合 kernel 把三步做在一起。只做归一化的 `rms_norm` kernel（`csrc/libtorch_stable/layernorm_kernels.cu`，`vllm_c` 这个 provider 最后调用的就是它）步骤更少，适合看清一行数据怎样分给线程。输入取 4 个请求的一步 decode：`x` 是 `[4, 4096]` 的 bf16，共 32 KiB。

**kernel、grid、block、线程**：GPU 上的一个 kernel 是一段由成千上万个线程同时执行的函数。启动时要说明开多少线程，分两级：线程分成若干 block（线程块），同一个 block 里的线程能通过共享内存（shared memory，每个 block 私有的一小块片上存储）交换数据、能互相等待；所有 block 合起来叫 grid。`rms_norm` 的 C++ 函数这样定这两个数：grid 取 token 数，一行交给一个 block；一个线程一次读 16 字节，也就是 8 个 bf16，所以一行 4096 个数要 4096 / 8 = 512 个线程（token 数少于 256 时一个 block 最多 1024 个线程，大于等于 256 时最多 256 个）。

![vllm_c 的 rms_norm kernel 怎样把 [4, 4096] 分给线程](/img/in-post/anatomy-of-an-operator-kernel-threads.svg)

**说明**：

- 四个 block 互不通信，各算各的一行：RMSNorm 的规约只在一行之内，行与行之间没有依赖；
- 一行之内要把 4096 个平方加起来，分两步：先每个线程把自己的 8 个数加成一个部分和，再由 `cub::BlockReduce`（NVIDIA CUB 库提供的 block 内规约）把 512 个部分和加成一个。这一步要线程之间交换数据，所以必须在同一个 block 里；
- 缩放系数只算一次，由线程 0 写进共享内存，其他线程等它写完（`__syncthreads()`）再读，然后各自把自己那 8 个数乘完写回。整个 kernel 读两遍 `x`（求平方和一遍，乘系数一遍）、读一遍 `weight`、写一遍输出；
- 图里两个黄色方框是整个 block 只有一份的值，存放的位置不同。`s_variance` 是 kernel 里声明的共享内存变量（`__shared__ float s_variance`），线程 0 写、其余线程读；它存的是缩放系数（平方均值加 epsilon 后开方的倒数），名字沿用源码。Σx² 是 `BlockReduce` 的返回值，是每个线程的局部变量，源码只在线程 0 里用它，它不是 kernel 声明的共享内存变量；`BlockReduce` 做规约的中间过程用了另一块共享内存当临时存储（源码里的 `reduceStore`），图里没有画。

### 6. 四条路线的对比

| 路线 | 例子里的写法 | kernel 由谁写 | 能和前后的算子融合吗 | T = 64 时的 kernel 数与 HBM 读写 | 主要代价 |
|---|---|---|---|---|---|
| 原语组合 | `fused_add_rms_norm` 与 `QuantFP8.forward_native` 的函数体 | 不写，每个原语调一次 ATen kernel | 不能（eager 下逐个执行） | 16 个，21.75 MiB | 多次 kernel 启动、中间结果往返 HBM |
| 编译器生成 | 同样的原语，交给 `torch.compile` | Inductor 生成 Triton | 能，范围由编译器决定 | 1 个，1.75 MiB | 编译时间；单点性能取决于编译器 |
| 图上按模式替换 | `RMSNormQuantFusionPass` 把子图换成 `_C.fused_add_rms_norm_static_fp8_quant` | 人写 kernel，pass 负责换进图 | 只融模式里写明的那几步 | 1 个，1.75 MiB | 每种组合一个 kernel 加一个模式 |
| 直接手写 | `_C.fused_add_rms_norm` 加 `_C.static_scaled_fp8_quant`，或一个融合 kernel | 人写 CUDA / CUTLASS / Triton 等 | 不能，对编译器不透明 | 两个 kernel 时 2 个，2.75 MiB | 人力；每块硬件一份；挡住编译器 |

Table: 加残差、RMSNorm、量化三步的四条实现路线

**说明**：

- HBM 读写的口径和第 1 节相同：每个张量按读或写一次计，权重和 scale 忽略。两个手写 kernel 时，归一化结果要写回 HBM 再被量化 kernel 读出，每元素 11 字节，第四章第 2 节有逐个张量的图；
- 玩具那一行走四条路线，FP8 结果都是 [88, 88, 448, 352]：前两条按参考实现的顺序舍入，后两条用手写 kernel 的顺序，中间值差的那一位被截断吃掉了。

**四条路线不互斥**：开编译时，同一张图里 RMSNorm 可以由 Inductor 生成，矩阵乘由 cuBLAS 做，attention 是手写 kernel，三者共存。要定的是每一段计算走哪条。

## 三、vLLM 的融合 pass

> **Inductor 已经会融合，vLLM 为什么还要自己维护一批融合 pass？[^q2]**

### 1. 13 个文件、18 个 pass 类

`vllm/compilation/passes/fusion/` 下除去 `__init__.py` 和放公共匹配器的 `matcher_utils.py`，有 13 个文件，定义了 18 个 pass 类。按融合对象分组：

| 融合对象 | pass 类 | `PassConfig` 开关 | 平台 |
|---|---|---|---|
| RMSNorm + 量化 | `RMSNormQuantFusionPass`<br/>`RocmAiterRMSNormQuantFusionPass` | `fuse_norm_quant` | CUDA、XPU<br/>ROCm（AITER） |
| 激活 + 量化 | `ActivationQuantFusionPass`<br/>`RocmAiterSiluMulFp8GroupQuantFusionPass` | `fuse_act_quant` | CUDA、XPU<br/>ROCm（AITER） |
| attention + 量化 | `AttnQuantFusionPass`<br/>`MLAAttnQuantFusionPass` | `fuse_attn_quant` | CUDA、ROCm |
| all-reduce + RMSNorm | `AllReduceFusionPass`<br/>`RocmAiterAllReduceFusionPass` | `fuse_allreduce_rms` | CUDA（FlashInfer）<br/>ROCm（AITER） |
| 序列并行、通信与 GEMM 重叠 | `SequenceParallelismPass`<br/>`AsyncTPPass` | `enable_sp`<br/>`fuse_gemm_comms` | CUDA 等<br/>CUDA |
| QK-Norm、RoPE、KV 写入 | `QKNormRoPEFusionPass`<br/>`QkNormRopeKvCacheFusionPass`<br/>`RopeKVCacheFusionPass`<br/>`MLARoPEKVCacheCatFusionPass` | `enable_qk_norm_rope_fusion`<br/>`fuse_qk_norm_rope_kvcache`<br/>`fuse_rope_kvcache`<br/>`fuse_rope_kvcache_cat_mla` | CUDA 等<br/>ROCm<br/>ROCm<br/>CUDA、ROCm |
| 其他归一化变形 | `AddRMSNormFusionPass`<br/>`RMSNormReshapeFusionPass`<br/>`RocmAiterTritonAddRMSNormPadFusionPass`<br/>`MLADualRMSNormFusionPass` | Transformers 后端的规范化<br/>同上<br/>`fuse_act_padding`<br/>`fuse_mla_dual_rms_norm` | CUDA 等<br/>CUDA 等<br/>ROCm<br/>ROCm |

Table: vllm/compilation/passes/fusion/ 下的 18 个 pass 类（v0.28.0）

**说明**：

- 7 个 pass 只在 ROCm 上用（类名带 `RocmAiter` 的 4 个，加上 `MLADualRMSNormFusionPass`、`QkNormRopeKvCacheFusionPass`、`RopeKVCacheFusionPass`：`PassConfig` 在非 ROCm 平台上会把后三者的开关强制关掉）；
- 第一列的融合对象回答了本章的问题。它们分三类，都是 Inductor 自己做不到的：
  1. **一边是不透明的手写算子**：FP8 / FP4 量化、attention、`silu_and_mul` 的手写版本被打开时，Inductor 看不进去，只能由 pass 把它和邻居一起换成手写的融合 kernel；
  2. **一边是通信**：all-reduce 是 NCCL 或 FlashInfer 的集合通信，Inductor 不会把它和 RMSNorm 合成一个 kernel，`AllReduceFusionPass` 换成 FlashInfer 的 all-reduce + RMSNorm 融合算子；
  3. **一边是引擎私有的状态**：KV cache 的写入是 vLLM 的分页布局，只有 vLLM 自己知道怎样把 RoPE 和写入合在一起。

表里的名字大多是 Llama 一层里相邻的两三步。按一层的执行顺序排，各 pass 管的是哪几步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Llama 解码层里各融合 pass 作用的位置（张量并行、FP8 量化）
flowchart TB
    A["<b>all-reduce → 加残差 + RMSNorm → 量化</b><br/>• 上一层 down_proj 的部分和在这里相加<br/>• AllReduceFusionPass、RMSNormQuantFusionPass"]
    B["<b>qkv_proj → RoPE → 写 KV cache</b><br/>• RopeKVCacheFusionPass（ROCm）<br/>• 有 QK-Norm 的模型还有 QKNormRoPEFusionPass"]
    C["<b>attention → 输出量化</b><br/>• AttnQuantFusionPass、MLAAttnQuantFusionPass"]
    D["<b>o_proj → all-reduce → 加残差 + RMSNorm → 量化</b><br/>• AllReduceFusionPass、RMSNormQuantFusionPass<br/>• 本文的例子在这里"]
    E["<b>gate_up_proj → SiLU × up → 量化</b><br/>• ActivationQuantFusionPass"]
    F["<b>down_proj → all-reduce</b><br/>• 交给下一层开头的那一格"]
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
```

**说明**：

- **all-reduce**：张量并行时每张卡只算一部分，`o_proj` 和 `down_proj` 之后要把各卡的部分和加起来，这次集合通信叫 all-reduce。所以 all-reduce 后面紧跟的就是加残差和 RMSNorm，`AllReduceFusionPass` 把三者换成 FlashInfer（一个推理用的 GPU kernel 库）的一个融合算子；
- **RoPE 与 KV cache**：RoPE（Rotary Position Embedding，旋转位置编码）按 token 的位置旋转 q、k 向量；KV cache 是已经算过的 token 的 k、v，存在显存里供后面的 token 做 attention，vLLM 把它切成固定大小的块分页存放。QK-Norm 是 Qwen3 等模型在 RoPE 之前对 q、k 各做一次 RMSNorm；
- **平台名**：ROCm 是 AMD GPU 的软件栈，AITER 是 AMD 给 ROCm 写的推理算子库；XPU 指 Intel GPU。MLA（Multi-head Latent Attention）是 DeepSeek 系模型的 attention 结构，有自己的一组 pass；
- 一层里有 4 处「某某 + 量化」，2 处 all-reduce。哪些 pass 默认打开，第 4 节逐个算。

### 2. pass 的执行顺序：先融合，再 lowering

所有 pass 由 `PostGradPassManager` 按固定顺序跑，位置在 Inductor 的 post-grad 阶段，即 AOTAutograd 已经把图拆到 ATen 原语、改写成函数式之后，Inductor 调度和生成代码之前（pre-grad 指 AOTAutograd 之前）。函数式的图里，原地修改输入的算子被包进一个叫 `auto_functionalized` 的高阶算子：它的语义是「先拷贝要改的输入，再让算子改拷贝，返回拷贝」，第五章第 2 节有缓冲区图：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 的自定义 pass 在 Inductor 编译流程中的位置
flowchart TB
    D["<b>Dynamo 追踪出的 FX 图</b><br/>• vllm_ir.fused_add_rms_norm.maybe_inplace 等节点"]
    P0["<b>VllmIRInplaceFunctionalizationPass（pre-grad）</b><br/>• maybe_inplace 换回默认重载，图变成函数式"]
    P1["<b>按 PassConfig 开关依次跑的融合 pass</b><br/>• NoOpEliminationPass、序列并行、all-reduce 融合<br/>• RMSNorm + 量化、激活 + 量化、RoPE、attention + 量化"]
    P2["<b>PostCleanupPass</b><br/>• 清掉融合留下的死节点"]
    P3["<b>VllmIRLoweringPass</b><br/>• 剩下的 vllm_ir 节点按优先级换成选中实现的函数体"]
    P4["<b>UnsafeCloneEliminationPass、PostCleanupPass</b><br/>• 去掉多余的 clone 与死节点"]
    P5["<b>FixFunctionalizationPass</b><br/>• auto_functionalized 节点还原成原地调用，省拷贝"]
    I["<b>Inductor 调度与代码生成</b><br/>• 合并逐元素与规约节点，生成 Triton kernel"]
    D --> P0
    P0 -- "AOTAutograd 之后" --> P1
    P1 --> P2
    P2 --> P3
    P3 --> P4
    P4 --> P5
    P5 --> I
```

**说明**：

- **融合 pass 在 `VllmIRLoweringPass` 之前**。所以模式里写的是 IR 算子 `vllm.ir.ops.fused_add_rms_norm`，匹配的是图里的 `vllm_ir` 节点，而不是某个 provider 的函数体。模式和优先级表因此互不依赖：不管优先级表选的是 `native` 还是 `vllm_c`，模式都认得出这一段；
- 匹配上的子图被换成手写的融合算子，图里就没有这个 IR 节点了，lowering 也就不会再处理它；没匹配上的 IR 节点才按优先级表 lowering；
- `PostGradPassManager.uuid()` 把每个 pass 的 `uuid()` 和 `PassConfig` 的哈希拼进编译缓存键，开关一变，旧的编译结果作废。

把本文这段图代进去，看两种配置下每一步之后图里剩下什么节点。左边是开编译的默认配置，右边是部署者在 `custom_ops` 里写了 `+quant_fp8`（打开手写的 FP8 量化），`fuse_norm_quant` 因此打开：

![同一段图在 vLLM 各个 pass 之后的节点：默认配置与打开 quant_fp8](/img/in-post/operator-implementation-routes-pass-stages.svg)

**说明**：

- 默认配置下，融合 pass 一个都没跑，所有活都留给 lowering 和 Inductor：lowering 把 IR 节点展开成 11 个原语，加上量化的 5 个，正好是第二章第 2 节那张 16 个节点的图；
- 打开 `quant_fp8` 后，量化在 Dynamo 追踪时就是一次 `_C.static_scaled_fp8_quant` 调用，Inductor 看不进去。融合 pass 抢在 lowering 之前把 IR 节点和它一起换掉，lowering 就没有活了；
- 右边最后一步的 `FixFunctionalizationPass` 去掉了 `auto_functionalized` 的拷贝语义，Inductor 看到的是一次原地调用，不生成 kernel。两边最后都是一个 kernel，只是一个由编译器写、一个由人写。

### 3. 一个 pass 的内部：模式、替换与额外检查

`RMSNormQuantFusionPass` 处理本文的例子。它在构造时登记一批（模式函数，替换函数）对，调用时对整张图做一次模式匹配：

```python title="vllm/compilation/passes/fusion/rms_quant_fusion.py：FusedAddRMSNormStaticQuantPattern.register（v0.28.0，节选）"
def pattern(input, weight, residual, scale):
    # !ref pat +4
    result_rms, residual = vllm.ir.ops.fused_add_rms_norm(
        input, residual, weight, self.epsilon
    )
    result, _ = self.quant_matcher(result_rms, scale)
    return result, residual

def replacement(input, weight, residual, scale):
    input = input.to(dtype=self.model_dtype)
    result = torch.empty_like(input, dtype=self.quant_dtype)
    # !ref rep +8
    at = auto_functionalized(
        self.FUSED_OP,
        result=result,
        input=input,
        residual=residual,
        weight=weight,
        scale=scale,
        epsilon=self.epsilon,
    )
    return at[1], at[2]

# !ref reg +7
pm.register_replacement(
    pattern,
    replacement,
    inputs,
    pm.fwd_only,
    pm_pass,
    extra_check=_rms_input_weight_dtype_match,
)
```

节选去掉了类型注解和 `inputs` 的构造（几个形状为 `(5, 16)` 的空 bf16 张量，只用来把模式函数追踪成图）。

**说明**：

- [模式](#pat)是用 IR 算子和量化匹配器写成的一段 Python，`register_replacement` 用示例输入把它追踪成一个小图，再到模型的大图里找同构的子图；
- [替换](#rep)分配 FP8 输出，调用 `FUSED_OP`，也就是 `torch.ops._C.fused_add_rms_norm_static_fp8_quant`。这个算子原地写 `result` 和 `residual`，所以用 `auto_functionalized` 包一层，保持图是函数式的；
- [注册时](#reg)带一个 `extra_check`：输入和权重的数据类型不同就不替换，因为手写 kernel 不支持混合类型，源码在这里留了一个 TODO；
- `self.epsilon` 是模式里的**常量**。`__init__` 只对 1e-5 和 1e-6 两个值各注册一遍，每个 epsilon 注册 4 个 per-tensor / per-token 模式，加上 group 量化的 32 个（2 种分组大小 × 3 个布尔选项的 8 种取值 × 有无残差），两个 epsilon 合计 72 个模式。一个 `rms_norm_eps` 是 1e-8 的模型，这个 pass 一个也匹配不上。

![RMSNormQuantFusionPass 在 FX 图上的匹配与替换（示意）](/img/in-post/operator-implementation-routes-pattern-replace.svg)

**说明**：

- 上方是 pass 持有的 `PatternMatcherPass` 对象，所有模式都登记在它里面；
- 左栏红框是匹配到的子图：一个 IR 节点、两个 `getitem`、一个 `auto_functionalized` 包着的量化算子。前提是量化走的是手写算子（`quant_fp8` 这个 CustomOp 打开）；它关着时，量化匹配器改用原语版本的模式，替换结果相同；
- 右栏绿框是替换成的子图：一个 `auto_functionalized` 节点，从它取出 FP8 的 `out` 和新的 `residual`。四个输入、两个输出都没变，图的其余部分不受影响；
- 图里节点的参数做了简化（省略了 `result` 的分配节点），所以图题标了「示意」。

从注册到替换，PyTorch Inductor 的模式匹配器（`torch/_inductor/pattern_matcher.py`）按下面的步骤工作：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个模式从注册到替换的过程（RMSNormQuantFusionPass，PyTorch v2.14.0 的模式匹配器）
flowchart TB
    R["<b>注册：构造 pass 时做一次</b><br/>• 用 (5, 16) 的空 bf16 张量把 pattern 追踪成小图<br/>• 按小图输出节点调用的算子登记进 PatternMatcherPass"]
    A["<b>apply：每次编译时对整张图做一次</b><br/>• 只看大图里调用同一个算子的节点<br/>• 从后往前，逐个往上对照小图"]
    M{"结构和常量相同？"}
    X{"extra_check？"}
    P["<b>替换</b><br/>• 把 replacement 追踪成图，接到原来的输入和输出上<br/>• 原来那几个节点从图里去掉"]
    S["<b>这个位置不动</b><br/>• 留给 lowering 和 Inductor"]
    R --> A
    A --> M
    M -- "是" --> X
    M -- "否：例如 epsilon 是 1e-8" --> S
    X -- "是" --> P
    X -- "否：dtype 不同" --> S
```

**说明**：

- 小图用 `(5, 16)` 追踪，大图里是 `[64, 4096]`，照样能匹配：对照的是每个节点调用哪个算子、输入接在谁身上，张量的形状不比；
- 常量要比：`epsilon` 作为常量写进了小图，所以 Llama 3 8B 的 1e-5 能匹配上为 1e-5 注册的模式，1e-8 两个模式都匹配不上；
- 一个模式可能在一张图里匹配很多处。32 层的模型，每层的 `post_attention_layernorm` 和第二层起的 `input_layernorm` 各是一处。

### 4. 默认打开哪些

`PassConfig` 的开关默认都是 `None`，由优化级别（默认 O2）按函数填值。和本文例子有关的三个：

```python title="vllm/config/vllm.py：决定融合 pass 是否打开的三个函数（v0.28.0，节选）"
def enable_norm_fusion(cfg: "VllmConfig") -> bool:
    """Enable if either RMS norm or quant FP8 custom op is active;
    otherwise Inductor handles fusion."""
    # !ref nf +5
    return (
        cfg.compilation_config.is_custom_op_enabled("rms_norm")
        or cfg.compilation_config.is_custom_op_enabled("quant_fp8")
        or cfg.kernel_config.ir_op_priority.rms_norm[0] != "native"
    )


def enable_act_fusion(cfg: "VllmConfig") -> bool:
    # !ref af +5
    return (
        cfg.compilation_config.is_custom_op_enabled("silu_and_mul")
        or cfg.compilation_config.is_custom_op_enabled("quant_fp8")
        or (cfg.model_config is not None and cfg.model_config.is_nvfp4_quantized())
    )


def enable_allreduce_rms_fusion(cfg: "VllmConfig") -> bool:
    # !ref ar +9
    return (
        cfg.parallel_config.tensor_parallel_size > 1
        and current_platform.is_cuda()
        and has_flashinfer()
        and (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability(90)
        )
    )
```

节选省略了 `enable_act_fusion` 和 `enable_allreduce_rms_fusion` 的文档字符串，以及后者的 ROCm 分支。

**说明**：

- [RMSNorm + 量化的融合 pass](#nf) 只在三种情况下打开：`rms_norm` 这个 CustomOp 被打开、`quant_fp8` 这个 CustomOp 被打开、RMSNorm 的优先级表第一项不是 `native`。三者都不成立时，图里的 RMSNorm 和量化都是原语，**交给 Inductor 融合就够了，不需要 pass**；
- [激活 + 量化](#af)同理，多一个条件：NVFP4 模型的 FP4 量化只有手写版本，Inductor 融不了，所以 NVFP4 模型总是打开；
- [all-reduce + RMSNorm](#ar) 不看 CustomOp：只要[张量并行](# "tip: Tensor Parallel，TP：把一层的权重切到多张卡上，每层结束时用 all-reduce 把部分和加起来。")大于 1、在 CUDA 上、装了 FlashInfer、是 Hopper（compute capability 9.0）或 Blackwell 数据中心卡，就打开。通信这一类 Inductor 怎样都做不了，所以没有「交给 Inductor」的选项；
- O2 下 `fuse_attn_quant`、`enable_sp`、`fuse_gemm_comms` 的默认值是常量 `False`（源码里的 `IS_QUANTIZED`、`IS_DENSE` 两个占位变量，注释说「目前在所有情况下都设为 False」）。

把这三个函数代进几种常见部署（都用默认的 O2，`custom_ops` 和优先级表都不改）：

| 部署 | `quant_fp8` 是否打开 | `fuse_norm_quant` | `fuse_act_quant` | `fuse_allreduce_rms` | 打开的融合 pass |
|---|---|---|---|---|---|
| bf16 Llama 3 8B，H100 单卡 | 否 | 否 | 否 | 否 | 无 |
| 同上，两卡张量并行，装了 FlashInfer | 否 | 否 | 否 | 是 | `AllReduceFusionPass` |
| FP8 静态 per-tensor（本文场景），H100 单卡 | 否 | 否 | 否 | 否 | 无 |
| FP8 块量化权重，H100 单卡 | 是，自动加 `+quant_fp8` | 是 | 是 | 否 | `RMSNormQuantFusionPass`<br/>`ActivationQuantFusionPass` |
| NVFP4 量化，B200 单卡 | 否 | 否 | 是 | 否 | `ActivationQuantFusionPass` |

Table: 几种部署在 O2 默认配置下打开的融合 pass（vLLM v0.28.0，CUDA）

**说明**：

- 本文的场景在第三行：量化是静态 per-tensor，`quant_fp8` 默认关着，RMSNorm 和量化都是原语，交给 Inductor 融。第二章第 3 节的那个手写融合 kernel 在默认部署里用不上；
- 第四行的「自动加」来自 `VllmConfig.__post_init__`，第四章第 3 节讲它为什么这样做；
- 第五行：NVFP4 的激活量化只有手写版本，`enable_act_fusion` 对 NVFP4 模型总是返回真。

按这些规则，H100 上用默认配置跑一个 bf16 的 Llama：单卡时 18 个融合 pass 一个都不开，归一化和激活的融合全部由 Inductor 完成；两卡张量并行时只多开 `AllReduceFusionPass`。**vLLM 的融合 pass 补的是 Inductor 的空缺，不是替代 Inductor。**

## 四、开编译时默认走参考实现的原因

前两章给出了四条路线，这一章把它们放进 vLLM 的两种运行方式里，回答本文的第一个核心问题。

### 1. 不开编译：手写 kernel 单点快

不开编译时，没有编译器去融合原语，`native` 只能按原语组合的方式逐个执行。以不带残差的 `rms_norm` 为例，对 `[T, 4096]` 的 bf16 输入，按每个张量读或写一次计 HBM 流量（`[T, 1]` 的方差和 `[4096]` 的权重忽略）：

| 实现 | kernel 数 | 每元素读写的字节 | 怎样算 |
|---|---:|---:|---|
| `native`，eager 逐个执行 | 8 | 36 | `to(float32)` 2+4<br/>`pow(2)` 4+4<br/>`mean` 4<br/>`mul(rsqrt)` 4+4<br/>`to(bfloat16)` 4+2<br/>`mul(weight)` 2+2<br/>`add`、`rsqrt` 只处理 `[T, 1]` |
| `vllm_c`：`_C.rms_norm` | 1 | 4 | 读 `x` 2，写 `out` 2 |

Table: 不开编译时 rms_norm 两个 provider 的 kernel 数与 HBM 流量

8 个原语正是第二章第 1 节那张 16 行表里 RMSNorm 的部分（第 5 到 11 行，加上开头把 `x` 转 fp32 的一次）。代入 T = 64：`native` 是 8 次启动、262,144 × 36 B = 9 MiB，`vllm_c` 是 1 次启动、1 MiB。手写 kernel 少 7 次启动，字节只有九分之一。CUDA 平台的默认优先级表于是按「开没开编译」分两种：

```python title="vllm/platforms/cuda.py：CudaPlatformBase.get_default_ir_op_priority（v0.28.0，节选）"
# Native used by default when compiling,
# use vllm_c kernels where available when no codegen
cc = vllm_config.compilation_config
# !ref prio-inductor +1
using_inductor = cc.backend == "inductor" and cc.mode != CompilationMode.NONE
default = ["native"] if using_inductor else ["vllm_c", "native"]
```

节选省略了 `VLLM_USE_OINK_OPS` 打开时在 `rms_norm` 前面加 `oink` 的分支，以及最后把 `default` 装进 `IrOpPriorityConfig` 的一行。

**说明**：

- [判断条件](#prio-inductor)只看两件事：编译后端是不是 Inductor、编译模式是不是 `NONE`。`--enforce-eager` 和 `-O0` 都会让编译模式变成 `NONE`；
- 不开编译时 `vllm_c` 排第一，`native` 的作用只剩兜底：`vllm_c` 的 `supports_args` 不接受的参数（例如 `variance_size`）回退到它；
- 开编译时表里只有 `native`，`vllm_c` 根本不在候选里。下一节说为什么。

### 2. 开编译：参考实现能被融合

开编译时，问题变成「这一段计算在整张图里会变成几个 kernel」。把本文的三步放进四种配置，对比 kernel 数和中间结果：

![加残差、RMSNorm 与静态 FP8 量化在四种配置下的 kernel 与 buffer](/img/in-post/operator-implementation-routes-norm-quant-buffers.svg)

**说明**：

- 字节数的口径和上一节相同：每个张量按读或写一次计，权重和 scale 忽略。手写的融合 kernel 第二个循环会再读一遍刚写回的那一行 `residual`，一行 8 KiB，这里不计；
- ① 不开编译：两个手写 kernel 各自单点最快，但 `_C.fused_add_rms_norm` 必须把归一化结果写回 `x`（它是原地算子），`_C.static_scaled_fp8_quant` 再把它读出来。每元素 11 字节；
- ② 开编译的默认配置：`custom_ops` 为 `none`，`QuantFP8` 和 `RMSNorm` 都走原语，`rms_norm` 和 `fused_add_rms_norm` 的优先级表都是 `["native"]`。lowering 之后三步全是原语，Inductor 生成一个 kernel，每元素 7 字节；
- ③ 假设开编译但优先级表把 `vllm_c` 排第一，又没有对应的融合 kernel：lowering 换进图的是 `_C.fused_add_rms_norm` 这个外部调用，Inductor 只能把后面的量化单独生成一个 kernel。手写 kernel 单点更快，整段反而回到 11 字节、两次启动；
- ④ 开编译、融合 pass 匹配成功：也是一个 kernel、7 字节，kernel 由人写。

为什么可以只看字节数：这三步每个元素只做 8 次左右的浮点运算（加残差 1 次、平方 1 次、累加 1 次、乘系数 1 次、乘 weight 1 次、乘 scale 倒数 1 次、截断的上下限比较 2 次），却要读写至少 7 字节，约 1.1 FLOP/B。H100 SXM 不用 Tensor Core 的 fp32 算力约 67 TFLOPS，HBM 读写合计约 3.35 TB/s（NVIDIA H100 数据手册），两者之比约 20 FLOP/B：每读写 1 字节的时间够做 20 次运算。1.1 远小于 20，算的时间只占搬数据时间的零头，这类计算叫**带宽受限**，快慢由读写的字节数决定。按 3.35 TB/s 算两种口径相差的时间：

| 场景 | 元素数（T × 4096） | ①③：11 B/元素 | ②④：7 B/元素 |
|---|---:|---:|---:|
| decode，64 个请求 | 262,144 | 2.75 MiB，0.86 µs | 1.75 MiB，0.55 µs |
| prefill，8192 个 token | 33,554,432 | 352 MiB，110 µs | 224 MiB，70 µs |

Table: 加残差、RMSNorm、静态 FP8 量化一次调用的 HBM 流量与按带宽算出的下限时间

**说明**：

- 时间是「字节数 ÷ 3.35 TB/s」得到的下限，不是实测；这三步是带宽受限的，实际时间在这个下限之上；
- 带残差的归一化每层两次（attention 前、MLP 前），但第一层 attention 前那次没有残差可加，再加上最后的 `model.norm`，32 层的模型每步做 31 + 32 + 1 = 64 次，其中 63 次后面接量化（最后的 `model.norm` 后面是通常不量化的 `lm_head`）。prefill 时每次差 40 µs，63 次约 2.5 ms；
- decode 时字节数很小，两次启动和一次启动的差别比字节数的差别更显眼。

②和④的结果一样，那为什么默认选②？因为④要求每一种「归一化 + 后继操作」的组合都有人写好融合 kernel 和模式（第三章第 3 节的 72 个模式只覆盖 RMSNorm 后接 FP8 量化），而②对后面接什么都适用：换一种量化方式、换成 Gemma 那样权重加一的 RMSNorm、后面多一个逐元素操作，Inductor 都照样融。**开编译时默认 `["native"]`，是让编译器拿到能融合的原语；不开编译时默认 `["vllm_c", "native"]`，是因为没有编译器，单点快就是全部。**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：加残差、RMSNorm、量化三步在 vLLM 里最终变成什么 kernel
flowchart TB
    S["<b>加残差 + RMSNorm + 量化</b><br/>• post_attention_layernorm 加 gate_up_proj 的输入量化"] --> C{"开编译了吗"}
    C -- "否：--enforce-eager 或 -O0" --> E["<b>①两个手写 kernel</b><br/>• _C.fused_add_rms_norm<br/>• _C.static_scaled_fp8_quant"]
    C -- "是" --> N{"CustomOp 全关、首项 native 吗"}
    N -- "是：默认" --> G["<b>②Inductor 生成一个 Triton kernel</b><br/>• fuse_norm_quant 不打开"]
    N -- "否：fuse_norm_quant 打开" --> F{"模式匹配上了吗"}
    F -- "是" --> H["<b>④一个手写融合 kernel</b><br/>• _C.fused_add_rms_norm_static_fp8_quant"]
    F -- "否：epsilon、量化方式或 dtype 不在模式里" --> B["<b>③外部调用加 Inductor kernel</b><br/>• 或两个手写 kernel，看哪一侧不透明"]
```

**说明**：

- 默认配置走中间那条，结果是②；
- 进入右边的分支有两种常见原因：部署者显式打开了 CustomOp 或改了优先级表；vLLM 自己打开了 `quant_fp8`，下一节讲。

### 3. 例外：单点快得多时，打开 CustomOp 再用融合 pass 补回来

默认值也有例外，出在「块量化」的 FP8 模型上。块量化指权重按 128 × 128 的块各存一个 scale；与之配套，激活在运行时按每个 token 每 128 个元素一组做动态量化，即第二章第 1 节那张图最右边的粒度。`hidden_size` 4096 的激活 `[T, 4096]`，每行 32 组，要在运行时求出 `[T, 32]` 个 scale：每组先求 128 个数的绝对值最大值，再除以 448。

`VllmConfig.__post_init__` 里有这样一段：

```python title="vllm/config/vllm.py：块量化权重时打开 quant_fp8 这个 CustomOp（v0.28.0，节选）"
# Enable quant_fp8 CUDA ops (TODO disable in follow up)
# On H100 the CUDA kernel is faster than
# native implementation
# https://github.com/vllm-project/vllm/issues/25094
if has_blocked_weights():
    custom_ops = self.compilation_config.custom_ops
    if "-quant_fp8" not in custom_ops:
        custom_ops.append("+quant_fp8")
```

**说明**：

- 权重按块量化的 FP8 模型（激活按每 128 个元素一组做动态量化），在 H100 上手写的分组量化 kernel 比 Inductor 生成的快，vLLM 于是自动打开 `quant_fp8`；
- `quant_fp8` 一打开，量化在图里就成了不透明的 `_C.per_token_group_fp8_quant`，Inductor 不能把它和 RMSNorm 融在一起；
- 同时 `enable_norm_fusion` 因为 `quant_fp8` 打开而返回真，`RMSNormQuantFusionPass` 随之打开，用 group 量化的模式把「`fused_add_rms_norm` + 分组量化」换成手写的 `_C.rms_norm_per_block_quant`，融合被补回来。

同一段图在三种情况下变成几个 kernel：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：块量化 FP8 模型里融合怎样被打断又接回
flowchart TB
    subgraph G1["假如不打开 quant_fp8"]
        direction TB
        A1["<b>全部交给 Inductor 生成</b><br/>• 加残差、RMSNorm、求每组最大值、量化都是原语"]
    end
    subgraph G2["打开 quant_fp8，没有融合 pass"]
        direction TB
        B1["<b>Inductor 生成的 kernel</b><br/>• 加残差、RMSNorm，结果写回 HBM"]
        B2["<b>_C.per_token_group_fp8_quant</b><br/>• 手写分组量化，读回归一化结果"]
        B1 --> B2
    end
    subgraph G3["打开 quant_fp8，RMSNormQuantFusionPass 匹配成功"]
        direction TB
        C1["<b>_C.rms_norm_per_block_quant</b><br/>• 手写的 1 个 kernel：加残差、RMSNorm、分组量化"]
    end
    G1 -- "量化改用手写：融合断开" --> G2
    G2 -- "融合 pass 接回" --> G3
```

**说明**：

- 第一种只是对照：vLLM 在 H100 上不这样做，源码注释说 H100 上手写的 CUDA kernel 比原语实现快（注释指向 vLLM 的 issue 25094）；
- 第二种是只打开 CustomOp 的结果：手写量化快了，但归一化结果多了一次写回和读出，又回到第二章第 6 节两个 kernel 的情形；
- 第三种是 vLLM 实际得到的：手写的单点速度和融合都要到了，代价是 `rms_norm_per_block_quant` 这个 kernel 和那 32 个 group 模式要有人写、有人维护。

这是第三条路线存在的典型场景：**某一步的手写 kernel 单点快到值得关掉编译器生成，融合 pass 负责把因此断开的融合接回去。**用户可以写 `-quant_fp8` 关掉这个行为，判断条件里留了这个口子。

### 4. 练习：在 CPU 上看融合在哪里断开

下面的脚本在 CPU 上用 Inductor 编译同一段「加残差 + RMSNorm + 量化」两次：一次全用原语，一次把加残差和 RMSNorm 包成一个只注册了 Fake 实现的自定义算子，模拟 `vllm_c` 那样的不透明调用。CPU 上用 int8 量化代替 FP8，因为这里只看 kernel 的个数。需要 PyTorch 2.4 及以上（`torch.library.custom_op`）和一个 C++ 编译器。

```python title="inductor_fusion_demo.py：原语版本与不透明算子版本各生成几个 kernel"
import re

import torch
from torch._inductor.utils import run_and_get_code

H = 4096
EPS = 1e-5


def add_rms_norm_ref(x, residual, weight):
    # 与 vllm/ir/ops/layernorm.py 的 fused_add_rms_norm 同一算法
    orig = x.dtype
    s = x.float() + residual.float()
    new_residual = s.to(orig)
    var = s.pow(2).mean(dim=-1, keepdim=True)
    y = (s * torch.rsqrt(var + EPS)).to(orig) * weight
    return y, new_residual


def quant_int8(y, scale):
    q = (y.float() * (1.0 / scale)).round()
    return q.clamp(-128, 127).to(torch.int8)


def layer_native(x, residual, weight, scale):
    y, residual = add_rms_norm_ref(x, residual, weight)
    return quant_int8(y, scale), residual


@torch.library.custom_op("demo::add_rms_norm", mutates_args=())
def add_rms_norm_opaque(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return add_rms_norm_ref(x, residual, weight)


@add_rms_norm_opaque.register_fake
def _(x, residual, weight):
    return torch.empty_like(x), torch.empty_like(residual)


def layer_opaque(x, residual, weight, scale):
    y, residual = torch.ops.demo.add_rms_norm(x, residual, weight)
    return quant_int8(y, scale), residual


def kernels(fn):
    torch._dynamo.reset()
    x = torch.randn(64, H, dtype=torch.bfloat16)
    residual = torch.randn(64, H, dtype=torch.bfloat16)
    weight = torch.randn(H, dtype=torch.bfloat16)
    scale = torch.tensor(0.05)
    compiled = torch.compile(fn, backend="inductor")
    _, codes = run_and_get_code(compiled, x, residual, weight, scale)
    code = "\n".join(codes)
    names = re.findall(r"^(cpp_fused_\w+|triton_\w+) = async_compile", code, re.M)
    extern = re.findall(r"torch\.ops\.demo\.add_rms_norm\.default", code)
    return names, len(extern)


for fn in (layer_native, layer_opaque):
    names, extern = kernels(fn)
    print(fn.__name__, "generated kernels:", names, "extern calls:", extern)
```

运行 `python inductor_fusion_demo.py`，对比两行输出里生成的 kernel 个数，以及第二行的外部调用次数。想看生成的代码本身，运行时加上环境变量 `TORCH_LOGS=output_code`。

## 五、不透明算子的代价

> **把一个算子写成手写 kernel、注册成自定义算子，在编译这一侧要付出什么？[^q3]**

### 1. Inductor 怎样对待一个外部调用

`torch.ops._C.fused_add_rms_norm` 这样的自定义算子，Inductor 不知道它的内部，在自己的 IR 里把它表示成 `FallbackKernel`（「表示 Inductor 不直接支持的算子」），调度时是一个 `ExternKernelSchedulerNode`。调度器判断两个节点能不能合并时，对外部节点有两条硬规则：

```python title="torch/_inductor/scheduler.py：Scheduler._can_fuse 里对外部节点的两条规则（v2.14.0，节选）"
if isinstance(node1, ExternKernelSchedulerNode):
    # !ref ext1 +3
    if not isinstance(node1.node, ir.UserDefinedTritonKernel):
        why("node1 is extern but not a triton kernel")
        return False
    ...

# !ref ext2 +5
if (
    isinstance(node2, (ExternKernelSchedulerNode, NopKernelSchedulerNode))
    and not node2.is_template()
):
    why("node2 is extern or nop")
    return False
```

**说明**：

- [外部节点在前](#ext1)：只有用户自己写的 Triton kernel 可以在满足条件时带上后面的逐元素尾巴，CUDA 写的自定义算子一律不融；
- [外部节点在后](#ext2)：不能把任何东西融进去；
- 这就是第四章第 2 节③里融合断开的原因：`_C.fused_add_rms_norm` 两头都不能接。

Inductor 的调度器把图里的每个计算变成一个调度节点：自己能生成代码的是 `SchedulerNode`，外部调用是 `ExternKernelSchedulerNode`，然后两两调用 `_can_fuse` 决定谁和谁合成一个 kernel。把情形③那一段（前后各带一个 FP8 矩阵乘）放进去：

![情形③在 Inductor 调度器里的节点与融合判定](/img/in-post/operator-implementation-routes-scheduler-extern.svg)

**说明**：

- 量化的乘倒数、截断、转 FP8 三个原语在 Inductor 降级成自己的 IR 时就内联成了一个 `Pointwise` 计算，所以只有一个 `SchedulerNode`；
- 它上面和下面都是外部节点，三对相邻节点的 `_can_fuse` 都是 False，量化只能自己成一个 kernel；
- 对比默认配置（情形②）：那时图里没有 `_C.fused_add_rms_norm`，加残差和 RMSNorm 也是 `SchedulerNode`，和量化合成一个 kernel，两个矩阵乘之间只有 1 个 kernel。

### 2. 四项代价

**1、跨算子融合在这里断开。**

外部调用前后的逐元素操作各自成为独立的 kernel，中间结果必须完整地写回 HBM。第四章的例子里这一项是每元素多 4 字节、多一次启动。`CustomOp.maybe_compile` 的文档字符串直接提醒了这件事：

```python title="vllm/model_executor/custom_op.py：CustomOp.maybe_compile 的文档字符串（v0.28.0）"
"""
Compile fn if compilation enabled.
Useful for CustomOp instances called from within a torch custom op,
meaning the forward call is hidden from the model-level torch.compile.

NOTE: this does not enable fusion across ops, so opaque custom ops
should still be unwrapped wherever possible.
"""
```

这个方法服务的场景是：一个 CustomOp 被调用的位置本身在一个不透明算子里面（例如 MLA attention 内部的 `QuantFP8`，构造时传 `compile_native=True`），模型级的 `torch.compile` 看不到它，vLLM 就单独编译它的 `forward_native`。这样能把它内部的原语融起来，但它和外面的算子之间仍然隔着那层不透明的边界。所以注释说：**能拆开的不透明算子还是要拆开**。

**2、必须有 Fake 实现。**

Dynamo 追踪时要知道外部调用输出什么形状，否则图在这里断开、回到 Python 执行。这一点[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)讲过：IR 算子用参考实现充当 Fake 实现，免费得到；一个只有 CUDA 实现的手写算子，要额外写一个，并保证它和真实实现推出的形状一致。

**3、原地修改要绕一圈函数化。**

手写 kernel 为了省一次分配，常写成原地修改（`fused_add_rms_norm(Tensor! input, Tensor! residual, ...)`，schema 里的 `Tensor!` 表示这个参数会被改写）。图在 AOTAutograd 之后是函数式的，原地算子被包进 `auto_functionalized`，语义上等于「先拷贝一份再改」：

![原地算子在 auto_functionalized 语义下与还原后的缓冲区](/img/in-post/operator-implementation-routes-functionalization.svg)

**说明**：

- 中间一列的拷贝是 `auto_functionalized` 真正执行时的样子（`torch/_higher_order_ops/auto_functionalize.py` 对要改的参数逐个 `clone`），kernel 改写的是拷贝，原张量不动；
- 情形③下，32 层的 Llama 每步调用 `_C.fused_add_rms_norm` 64 次（第一层的 `input_layernorm` 不带残差，其余 63 次加上最后的 `model.norm`），不还原就每步多 128 次拷贝；
- 拷贝不会让结果出错，只会变慢，所以漏掉了没有任何报错。

vLLM 用 `FixFunctionalizationPass` 在最后把认识的节点还原成原地调用，省掉拷贝；这个 pass 的文档写着「要还原新的节点，在 `__call__` 的 if-elif 链里加一支」。v0.28.0 里这条链认识 RoPE、`_C.rms_norm`、`_C.fused_add_rms_norm`、几个归一化与量化的融合算子、`_C.silu_and_mul` 系列和 FlashInfer 的 all-reduce 归一化融合算子。**每加一个原地的手写算子，就要记得在这里登记，否则多出来的拷贝没人报错，只是变慢。**

**4、选择结果被固化进编译产物。**

开编译时，用哪个 provider、哪个模式匹配成功，在编译期就定了，写进磁盘缓存。换实现要让缓存失效（vLLM 用优先级表和 provider 源文件的哈希做缓存键）。

### 3. vLLM 接受不透明的地方

不透明并不总是错的。v0.28.0 里有几类算子明确保持不透明：

| 算子 | 为什么不透明 | 付出的代价 |
|---|---|---|
| attention（`vllm::unified_attention_with_output` 等 14 个） | 要读写分页 KV cache，按 batch 构造元数据，编译器生成不了 | 默认在这里把图切开，见第六章 |
| [MoE](# "tip: Mixture of Experts，混合专家：一层里有很多个专家 FFN，每个 token 只按路由结果送进其中几个。") 层（`FusedMoE` 经 `vllm::moe_forward` 调用） | 路由、排序、grouped [GEMM](# "tip: General Matrix Multiply，通用矩阵乘。") 放进一个算子，结构稳定、收益大 | 内部的 CustomOp 对模型级编译不可见，`dispatch_forward` 的注释把它列为要单独编译的例子 |
| DeepSeek V4 的 [mHC](# "tip: DeepSeek V4 的 hyper-connections 结构：残差流复制成 hc_mult 份（[T, H] 变成 [T, hc, H]），mHC 前后处理负责在每层前后拆分与合并这几份。") 前后处理（`MHCPreOp`、`MHCPostOp`） | `enabled()` 被改写成恒为真，开编译也在 CUDA 上走 TileLang kernel | 和相邻算子之间不融合 |
| 块量化的 FP8 激活量化 | H100 上手写 kernel 更快（第四章第 3 节） | 需要融合 pass 把和 RMSNorm 的融合接回来 |

Table: vLLM v0.28.0 里保持不透明的几类算子

整层大算子（`FusedMoE`）什么时候值得做，是[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)的问题。这里只需要看到：**不透明是一个要算账的决定**，单点快多少、断开了哪些融合、要不要再写一个融合 pass 接回去，三件事一起算。

> [!NOTE] Java 经验参照：JNI 调用与 HotSpot intrinsic
>
> HotSpot 的 C2 编译器能把调用链上的 Java 方法内联到一起，再做逃逸分析、消除临时对象，这和 Inductor 把原语融成一个 kernel、消除中间张量是同一类优化。一个 JNI 调用对 C2 是不透明的：本地代码本身可能更快，但调用点前后的内联和逃逸分析都在这里中断，传过去的对象也逃逸了。
>
> HotSpot 也有第三条路线：`System.arraycopy`、`String.indexOf` 这类标了 `@IntrinsicCandidate` 的方法，C2 认出调用后换成手写的汇编桩，既有手写代码的速度，又留在 JIT 的视野里。对不上的地方是粒度：intrinsic 替换的是一个方法调用，vLLM 的融合 pass 替换的是一段由几个算子组成的子图，而且换上去的 kernel 和原来的组合在数值上只保证在容忍度内一致，不是逐位相同。

## 六、与 CUDA Graph 的配合

> **vLLM 默认怎样捕获 CUDA Graph，这和融合有什么关系？[^q4]**

### 1. FULL_AND_PIECEWISE：默认的捕获方式

不用 CUDA Graph 时，每个 kernel 都由 CPU 上的 Python 和 C++ 代码一个一个发给 GPU：算参数、选 kernel、调用 CUDA 的启动接口。decode 时一个 batch 只有几十个 token，单个 kernel 在 GPU 上往往只跑一两微秒（第四章第 2 节算过，64 个请求时三步融合后的下限是 0.55 µs），CPU 发一次命令的时间与之相当甚至更长，GPU 常常在等 CPU。CUDA Graph 的做法是**录一次、放多次**：启动时用一组固定的输入缓冲区把整串 kernel 跑一遍并录下来（捕获），记下每个 kernel、它的启动参数和它读写的显存地址；之后每一步只要把新数据拷进这组缓冲区，再一次调用回放整串 kernel，CPU 一侧只剩一次调用。

录下来的东西回放时不能变，所以每种 batch 大小都要单独录一张图。vLLM 只录一组固定的大小（档位），实际的 batch 向上填充到最近的档位。H100 默认的档位如下：

![H100 默认的 51 个 CUDA Graph 捕获档位与 batch 的落点](/img/in-post/operator-implementation-routes-capture-sizes.svg)

**说明**：

- 档位表由 `VllmConfig._set_cudagraph_sizes` 生成：1、2、4，8 到 248 每隔 8 一档，256 到上限每隔 16 一档，上限的算法见下面流程图后的说明；
- 填充的行是白算的：50 个请求填到 56，这一步多算 6 行，约 12%。档位越密填充越少，但要录的图越多、启动越慢、占的显存越多；
- 本文场景的 64 个请求正好落在一档上，不用填充。

O2 的默认 `cudagraph_mode` 是 `FULL_AND_PIECEWISE`，`CompilationConfig` 的文档这样描述它：「对 decode batch 捕获完整的图，对 prefill 和 prefill、decode 混合的 batch 做分段捕获」。

分段的切口由 `splitting_ops` 决定。它为 `None` 时默认取 `_attention_ops` 这张表（`vllm::unified_attention_with_output`、`vllm::unified_mla_attention_with_output` 和 Mamba、线性 attention 等，共 14 个），不开 Inductor graph partition 时再追加 KV cache 写入的两个算子。`split_graph` 在这些算子处把 Dynamo 的图切成子图：attention 单独成段、不进 CUDA Graph，其余各段**在 Inductor 编译之前**就分开，各自编译、各自捕获。

运行时，`CudagraphDispatcher.dispatch` 按 batch 选模式：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：CudagraphDispatcher.dispatch 按 batch 选择 CUDA Graph 模式
flowchart TB
    B["<b>一个 batch</b><br/>• num_tokens、是否全是 decode"] --> M{"超过捕获上限吗"}
    M -- "是：H100 默认上限 512" --> NO["<b>NONE</b><br/>• 不回放图，各段编译产物直接执行"]
    M -- "否" --> U{"纯 decode 且有完整图吗"}
    U -- "是" --> FULL["<b>FULL</b><br/>• 整个前向一次回放，attention 也在图里"]
    U -- "否：含 prefill" --> PW["<b>PIECEWISE</b><br/>• attention 之间各段分别回放<br/>• attention 在图外执行"]
```

**说明**：

- 上限 512 来自 `_set_cudagraph_sizes`：`min(max_num_seqs × decode 查询长度 × 2, 512)`，H100 80 GB 上 `max_num_seqs` 默认 1024，取到 512（数据中心 Blackwell 上是 1024）。一个 8192 token 的 prefill batch 不用 CUDA Graph，它的 kernel 启动开销相对计算量可以忽略；
- decode batch 每步只有几十到几百个 token，CPU 启动开销占比大，完整图收益最大。完整图要求 attention 后端支持（`AttentionCGSupport`），这是[《推理侧算子》](/inference-side-operators.html)的内容。

### 2. 切口也是融合的边界

因为分段发生在 Inductor 编译之前，每一段是一张独立的图，融合 pass 和 Inductor 都只在段内工作。**跨过 attention 的融合，在默认配置下做不了。**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：分段捕获时 Llama 一层附近的切口与受影响的融合
flowchart TB
    S0["<b>段 k（编译并捕获）</b><br/>• 上一层的 down_proj、加残差 + RMSNorm + 量化<br/>• qkv_proj（输入先量化成 FP8）、RoPE"]
    A["<b>attention k（图外执行）</b><br/>• KV 写入：unified_kv_cache_update<br/>• attention：unified_attention_with_output，不进 CUDA Graph"]
    S1["<b>段 k+1（编译并捕获）</b><br/>• attention 输出的量化、o_proj<br/>• 加残差 + RMSNorm + 量化：本文的例子，在段内<br/>• gate_up_proj、SiLU、down_proj"]
    S0 -- "切口：RoPE + KV 写入融合不了" --> A
    A -- "切口：attention + 量化融合不了" --> S1
```

**说明**：

- 本文的「加残差 + RMSNorm + 量化」在段内，不受影响；
- RoPE 和 KV 写入的融合（`fuse_rope_kvcache`、`fuse_qk_norm_rope_kvcache`）要跨过第一个切口。`set_splitting_ops_for_v1` 在默认切法下会把这两个开关关掉并告警，提示「把 `splitting_ops` 设成空表，或打开 `use_inductor_graph_partition`」；
- attention 输出直接量化成 FP8 的融合（`fuse_attn_quant`）要跨过第二个切口。打开它时，`set_splitting_ops_for_attn_fusion` 把 `splitting_ops` 设成空表，并把 `cudagraph_mode` 改成 `FULL`：图不再分段，所有 batch 都要整图捕获，attention 后端必须支持；
- 另一条出路是 `use_inductor_graph_partition=True`：切分推迟到 Inductor 所有 pass 和融合做完之后，融合看得到整张图，捕获时再把 attention 排除在外。O0 到 O3 的默认值都是 `False`。

### 3. 手写 kernel 要满足的条件

一个手写 kernel 要能进 CUDA Graph，需要满足：

1. **不做主机同步**：kernel 的启动路径上不能读回 GPU 上的数值（`.item()`、按数值分配大小），否则捕获失败；
2. **启动参数在捕获时固定**：grid 大小、指针在回放时不变，所以 batch 大小向上填充到最近的捕获档位（1、2、4、8、16、24……）；
3. **JIT 编译在捕获之前完成**：CuTe DSL、TileLang、Helion 这类在 Python 里写、首次调用时编译的 kernel，不能让第一次编译发生在捕获过程中。vLLM 为此做了预热：skinny GEMM 的 `ShapeDynamicSkinnyGemm` 在捕获前「请求编译测过的配置」（`register_cutedsl_warmup_provider`）；DeepSeek V4 的 mHC 有专门的 `deepseek_v4_mhc_warmup.py`，按 1、2、4…… 一直到 16384 个 token 的档位预编译 TileLang kernel。代价是启动时间。

三个条件放到启动和运行的时间线上：

```mermaid
%% 图：一个 JIT 编译的手写 kernel 从预热、捕获到回放（H100 默认的 51 个档位）
sequenceDiagram
    participant W as vLLM worker
    participant J as JIT 编译器（TileLang、CuTe DSL）
    participant G as CUDA Graph
    W->>J: 预热：按档位各调用一次手写 kernel
    J-->>W: 每种形状编译一次，结果缓存
    W->>G: 捕获：按 51 个档位录图
    Note over W,G: 捕获期间不能 .item()，不能触发编译
    W->>G: 第 1 步 decode，50 个请求：拷入输入，回放 56 档的图
    W->>G: 第 2 步 decode，64 个请求：回放 64 档的图
```

**说明**：

- 预热和捕获都在服务开始接请求之前做完，所以 JIT 类技术栈的代价算在启动时间上；
- 回放时 CPU 只做两件事：把这一步的输入拷进捕获时用的那组缓冲区，调用一次回放。图里录下的 grid 大小、显存地址都不变，这就是条件 2 要求启动参数固定的原因。

## 七、手写的技术栈

前面几章决定了「什么时候手写」，这一章看「用什么写」。只列 vLLM v0.28.0 源码和依赖里能找到的。

### 1. vLLM v0.28.0 里用到的六种

| 技术栈 | 在 vLLM v0.28.0 里的证据 | 例子 |
|---|---|---|
| CUDA C++ | `csrc/` 下 98 个 `.cu` 文件 | `layernorm_quant_kernels.cu` 的融合归一化量化 |
| [CUTLASS](# "tip: CUDA Templates for Linear Algebra Subroutines，NVIDIA 的 C++ 模板库，用来拼装高性能 GEMM 与卷积；CuTe 是它从 3.x 起的张量与布局抽象。") / CuTe（C++ 模板） | `CMakeLists.txt` 钉 `CUTLASS_REVISION` v4.4.2 | `quantization/w8a8/cutlass/` 下按 sm75、sm80、sm89、sm90、sm100、sm120 分文件的 scaled_mm |
| CuTe [DSL](# "tip: Domain-Specific Language，领域专用语言。CuTe DSL 是 CUTLASS 4 提供的 Python 写法，用 Python 描述 CuTe 的布局与拷贝，运行时 JIT 编译。")（Python） | `requirements/cuda.txt` 钉 `nvidia-cutlass-dsl[cu13]==4.6.2`；`vllm/` 下 23 个文件用 `@cute.jit` / `@cute.kernel` | `kernels/linear/cute_dsl/` 的 skinny GEMM；FlashAttention 4 的 mask |
| Triton | `vllm/` 下 191 个文件、478 个 `@triton.jit` 函数 | `fused_moe` 的 Triton kernel 与 330 个调优 JSON；批不变模式的 matmul |
| TileLang | `requirements/cuda.txt` 钉 `tilelang==0.1.12`；8 个 `@tilelang.jit` kernel | DeepSeek V4 的 mHC，在 CUDA 上默认用它 |
| Helion | `setup.py` 的可选依赖 `helion==1.4.0`；`vllm/kernels/helion/ops/` 下 7 个算子 | `rms_norm_dynamic_per_token_quant` 等，带 H100、B200 的预调配置；v0.28.0 里只在测试中调用 |

Table: vLLM v0.28.0 里能找到的 kernel 技术栈

**说明**：

- 硬件厂商自己的 kernel 语言在 vLLM 里只间接出现：ROCm 上的 AITER 自带 Triton、Gluon（Triton 项目里更底层的一种写法）与汇编实现，vLLM 的 `VLLM_ROCM_AITER_MLA_ASM_PADDING` 开关就在 AITER 的 Gluon 与汇编两种 MLA 解码之间选；
- Helion 是 PyTorch 生态里的块级 DSL，PyTorch v2.14 的 Inductor 把它当作一种外部 Triton 模板后端（`select_algorithm.py` 的 `ExternalTritonTemplateKernel`），即它最终生成的也是 Triton；
- 同一个算子可以同时有几种技术栈的实现。mHC 在 `vllm/model_executor/kernels/mhc/` 下有 CUDA、AITER、TileLang、PyTorch、Triton 五套；MoE 路由的 `GateLinear` 按条件在 CuTe DSL、专用 CUDA kernel、cuBLAS、`F.linear` 之间分六级挑选。

本文的例子在这张表上有三个落点：`vllm_c` 的 `_C.fused_add_rms_norm` 与融合量化 kernel 是 CUDA C++；开编译时 Inductor 生成的是 Triton；Helion 下的 `rms_norm_dynamic_per_token_quant` 是同一类计算（加残差、RMSNorm、动态 per-token 量化）的 Helion 版本，带一个用原语写的 `baseline` 函数供自动调优时对拍。它的写法和第二章第 4 节的 CUDA kernel 可以直接对照：

```python title="vllm/kernels/helion/ops/rms_norm_dynamic_per_token_quant.py：求每行的 rsqrt（v0.28.0，节选）"
# !ref h-tile-m
for tile_m in hl.tile(num_tokens, block_size=1):
    rms = hl.zeros([tile_m], dtype=torch.float32)
    # !ref h-tile-n +4
    for tile_n in hl.tile(hidden_size):
        x_blk = input[tile_m, tile_n].to(torch.float32)
        if residual is not None:
            x_blk = x_blk + residual[tile_m, tile_n]
        rms = rms + x_blk.pow(2).sum(dim=-1)

    rms = torch.rsqrt(rms * (1.0 / hidden_size) + epsilon)
```

节选只取外层循环的开头：后面还有两遍 `tile_n` 循环，一遍求每行绝对值的最大值算动态 scale，一遍写回 `residual` 和量化结果。

**说明**：

- [`hl.tile(num_tokens, block_size=1)`](#h-tile-m) 等于 CUDA 版的「一行交给一个 block」，只是不用写 `blockIdx.x`：Helion 把外层循环的每一次迭代映射成一个 block；
- [内层的 `hl.tile(hidden_size)`](#h-tile-n) 把一行切成若干块，块多大不写死，由自动调优在 H100、B200 上分别试出来存进配置文件；块内的计算直接写 PyTorch 操作（`.to`、`pow`、`sum`），对应 CUDA 版里每个线程的循环、`BlockReduce` 和共享内存，由 Helion 生成的 Triton 代码去做；
- 同样一段计算，CUDA 版要人决定线程数、向量宽度、规约方式，Helion 版只决定「按什么切块」。这就是下表「换来」一列的差别。

六种技术栈写出来的东西最后都要变成 GPU 的机器码，区别在于这一步发生在什么时候、经过哪些中间层：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：六种手写技术栈从源码到 GPU 机器码的路径
flowchart TB
    subgraph BUILD["构建 wheel 时编译"]
        direction TB
        B1["<b>CUDA C++、CUTLASS / CuTe</b><br/>• nvcc 按 arch 列表编译<br/>• 机器码打进 _C 扩展"]
    end
    subgraph JIT["运行时第一次调用时编译（JIT）"]
        direction TB
        J1["<b>Helion</b><br/>• 生成 Triton 代码"]
        J2["<b>Triton</b><br/>• Triton 编译器生成 PTX 再到机器码"]
        J3["<b>CuTe DSL</b><br/>• 经 MLIR 生成机器码"]
        J4["<b>TileLang</b><br/>• 经 TVM 生成 CUDA 源码再编译"]
        J1 --> J2
    end
    G["<b>GPU 机器码</b><br/>• 由 CUDA 驱动加载到 GPU 上执行"]
    B1 --> G
    J2 --> G
    J3 --> G
    J4 --> G
```

**说明**：

- 构建期编译的两种，wheel 里就带着每个 arch 的机器码：安装后马上能用，但每多支持一个 arch，构建时间和包体积就涨一截；
- JIT 的四种，wheel 里只有 Python 源码，第一次用某个形状时才编译，所以有第六章第 3 节的预热问题；
- PTX 是 NVIDIA GPU 的中间汇编，MLIR 和 TVM 是两套编译器基础设施；这里只需要知道它们都在运行时才把 kernel 编成机器码。

### 2. 各自换来什么、锁定什么

| 技术栈 | 换来 | 锁定 | 在 vLLM 里的可见代价 |
|---|---|---|---|
| CUDA C++ | 完全控制线程、共享内存、向量化读写 | 只在 NVIDIA（经 HIP 兼容层也编给 ROCm）；每个 kernel 是一份要维护的 C++ | 随 wheel 预编译，编译时间与包体积随 arch 列表增长 |
| CUTLASS / CuTe C++ | Tensor Core、TMA、warp 特化等新硬件特性最早可用 | 绑定架构：sm90 的 kernel 要 `9.0a` 这类架构专属目标，换代要新写一份；模板代码只有少数人能改 | 每个架构一组 `.cu`，`CMakeLists.txt` 按 arch 交集决定编哪些 |
| CuTe DSL | CuTe 的表达力加 Python 的迭代速度 | 仍绑定 NVIDIA 架构；JIT 编译依赖 `nvidia-cutlass-dsl` 版本 | 首次调用要编译，捕获 CUDA Graph 前要预热 |
| Triton | 块级编程，一个人能写一批融合 kernel；Inductor 本身也生成它 | 极限性能依赖编译器；版本随 PyTorch 走；分块参数要按 GPU 型号调 | `fused_moe/configs/` 下 330 个调优 JSON |
| TileLang | 用块级写法描述分块与流水线，写出接近手写的融合 kernel | 版本更新快（CUDA 与 ROCm 的依赖分别钉 0.1.12、0.1.10） | 首次编译慢，mHC 要专门的预热脚本 |
| Helion | 写法接近 PyTorch，自动调优分块参数 | 生成 Triton，继承 Triton 的约束；调优结果按 GPU 型号存 | `configs/<算子>/nvidia_h100.json`、`nvidia_b200.json` 逐个型号维护 |

Table: 六种手写技术栈换来与锁定的东西

**说明**：

- 越往下（CUDA C++、CUTLASS）越能榨干硬件，也越锁定在一个厂商、一个架构和少数专家身上；越往上（Triton、Helion）越容易写、越接近编译器的世界，极限性能和可预测性越差；
- 「JIT 编译」类技术栈（CuTe DSL、TileLang、Helion、Triton）把编译从构建期挪到了运行期：wheel 小了、不用为每个 arch 预编译，但启动时间、预热、和 CUDA Graph 的配合都要另外管。构建期的这笔账是[《依赖、构建与交付》](/dependencies-build-and-delivery.html)的内容。

### 3. 押注几种

vLLM v0.28.0 一个仓库就用到了六种，这是一个社区项目吸收各方贡献的结果，不等于一个算子团队也该同时维护六种。按场景押注：

1. **极限性能的核心路径**（GEMM、attention 主路径、MoE 的 grouped GEMM）：用 CUTLASS / CuTe 或其 Python DSL。换来新硬件特性的第一时间支持，锁定在单一厂商的硬件和少数专家；
2. **数量多、迭代快的融合算子**（归一化、激活、量化、RoPE 的各种组合）：优先交给编译器（Inductor 生成 Triton），编译器做不了的再用 Triton 一类块级语言手写，换来开发效率和一定的可移植性，代价是极限性能和对编译器版本的依赖；
3. **其他硬件**：用各自厂商的 kernel 语言或算子库，经 provider 和优先级表接入（[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)）。

**每多一种技术栈，就多一套构建或 JIT 预热、一套测试与调优配置、一批能看懂它的人。**TileLang、Helion 这类新语言，先在一两个算子上用（mHC、`vllm/kernels/helion/` 都是这种规模），证明收益后再扩大。

## 八、本文小结

1. **同一个契约有四条实现路线**：原语组合、编译器生成、图上按模式替换、直接手写。「加残差 + RMSNorm + 静态 FP8 量化」在 eager 下是 16 个原语、每元素 87 字节，后三条路线都把它压成一个 kernel、7 字节。它们不互斥，同一张图里各段可以走不同的路线。
2. **vLLM 的融合 pass 补的是 Inductor 做不到的融合**：`vllm/compilation/passes/fusion/` 下 13 个文件、18 个 pass 类，对象是不透明的手写算子、通信、引擎私有状态三类。它们在 `VllmIRLoweringPass` 之前运行，匹配的是 IR 节点，与优先级表互不依赖。
3. **不开编译时手写 kernel 单点快**：`rms_norm` 的 `native` 在 eager 下是 8 个 kernel、每元素 36 字节，`vllm_c` 是 1 个 kernel、4 字节，所以默认表是 `["vllm_c", "native"]`。
4. **开编译时参考实现能被融合**：「加残差 + RMSNorm + 静态 FP8 量化」默认由 Inductor 生成一个 kernel，每元素 7 字节；若选 `vllm_c` 又没有融合 kernel，是两个 kernel、11 字节。默认表是 `["native"]`，融合 pass 只在 CustomOp 打开或优先级表首项不是 `native` 时打开。
5. **单点快得多时，关掉编译器生成、用融合 pass 补回融合**：块量化 FP8 模型在 H100 上自动打开 `quant_fp8`，`RMSNormQuantFusionPass` 随之打开，把 RMSNorm 与分组量化换成手写的 `rms_norm_per_block_quant`。
6. **不透明算子有四项代价**：融合断开（Inductor 对非 Triton 的外部节点一律不融）、要写 Fake 实现、原地修改要绕函数化、选择结果固化进编译产物。
7. **CUDA Graph 的切口也是融合的边界**：默认 `FULL_AND_PIECEWISE` 在 attention 处切图，切分发生在编译之前，所以 RoPE + KV 写入、attention + 量化的融合默认做不了；要做就得改成整图捕获或 Inductor graph partition。超过 512 个 token 的 batch 在 H100 上不用 CUDA Graph。
8. **技术栈按场景押注、控制数量**：核心路径用 CUTLASS / CuTe 系，大量融合算子交给编译器或 Triton 系，其他硬件用厂商语言；JIT 类技术栈要在捕获 CUDA Graph 前预热。

## 九、自测

1. 不开编译时，`rms_norm` 的 `native` provider 对一个 `[T, 4096]` 的 bf16 输入要启动几个 kernel、每元素读写多少字节？`vllm_c` 呢？

   <details markdown="1"><summary>答案</summary>
   `native`：8 个 kernel（`to(float32)`、`pow`、`mean`、`add`、`rsqrt`、`mul`、`to(bfloat16)`、`mul(weight)`），按每个张量读写一次计，每元素 36 字节。`vllm_c`：1 个 kernel，读 2 写 2，每元素 4 字节。
   </details>

2. H100 上 prefill 一个 8192 token 的 batch，`hidden_size` 为 4096，一次「加残差 + RMSNorm + 静态 FP8 量化」在不开编译和开编译默认配置下各读写多少 HBM？按 3.35 TB/s 算的下限时间各是多少？

   <details markdown="1"><summary>答案</summary>
   元素数 8192 × 4096 = 33,554,432。不开编译是两个 kernel，每元素 11 字节，共 352 MiB，下限约 110 µs；开编译默认由 Inductor 生成一个 kernel，每元素 7 字节，共 224 MiB，下限约 70 µs。
   </details>

3. 一个 FP8 静态量化的模型，`rms_norm_eps` 是 1e-8，部署者把 `rms_norm` 的优先级表改成 `vllm_c,native` 并开编译。`RMSNormQuantFusionPass` 会打开吗？能把 RMSNorm 和量化融起来吗？

   <details markdown="1"><summary>答案</summary>
   会打开：优先级表首项不是 `native`，`enable_norm_fusion` 返回真。但匹配不上：模式里的 epsilon 是常量，只注册了 1e-5 和 1e-6。结果是 lowering 把 RMSNorm 换成外部调用 `_C.fused_add_rms_norm`，量化单独一个 kernel，两个 kernel、每元素 11 字节，比默认配置差。
   </details>

4. 打开 `fuse_attn_quant` 后，vLLM 为什么把 `cudagraph_mode` 从 `FULL_AND_PIECEWISE` 改成 `FULL`？

   <details markdown="1"><summary>答案</summary>
   默认切法在 attention 处把图切开，且切分发生在 Inductor 编译之前，attention 和它后面的输出量化落在不同的子图里，融合 pass 看不到这一对。要融合就得不切（`splitting_ops` 设为空表），图不分段就没有 piecewise 可言，只能整图捕获。
   </details>

5. H100 上用默认配置（O2）跑一个 bf16 的 Llama，单卡时有几个融合 pass 打开？两卡张量并行呢？

   <details markdown="1"><summary>答案</summary>
   单卡：0 个。CustomOp 默认关闭、优先级表是 `["native"]`，归一化与激活的融合 pass 不开；all-reduce 融合要求张量并行大于 1；attention 量化、序列并行在 O2 下默认是 `False`；RoPE 相关的几个只在 ROCm 上或需要改切法。两卡：多开 `AllReduceFusionPass`（CUDA、装了 FlashInfer、compute capability 9.0）。
   </details>

6. H100 上默认配置，一个 600 token 的混合 batch 和一个 64 个请求的纯 decode batch，各用哪种 CUDA Graph 模式？

   <details markdown="1"><summary>答案</summary>
   600 token 超过默认捕获上限 512，用 `NONE`：各段编译产物直接执行，不回放图。64 个请求的纯 decode batch 有对应大小的完整图，用 `FULL`。
   </details>

7. vLLM v0.28.0 的 `vllm/kernels/helion/` 下有一个 `rms_norm_dynamic_per_token_quant`，它会在默认部署里被调用吗？它为每个 GPU 型号准备了什么？

   <details markdown="1"><summary>答案</summary>
   不会。Helion 是 `setup.py` 里的可选依赖 `helion==1.4.0`，v0.28.0 里这些 kernel 只在 `tests/kernels/helion/` 里调用，没有接进模型路径。它为 H100、B200 各准备了一份预调好的配置（`configs/rms_norm_dynamic_per_token_quant/nvidia_h100.json`、`nvidia_b200.json`），运行时按 `hidden_size` 和 token 数挑最近的一份，不在线调优。
   </details>

8. 一行 `x` = [0, 1, 2, 3]、`residual` = [1, 1, 1, 1]、`weight` = [1, 0.5, 1.7, 1]，静态 scale 为 0.004。按参考实现做「加残差 + RMSNorm + FP8 量化」，FP8 输出是什么？哪个数被截断了？

   <details markdown="1"><summary>答案</summary>
   和是 [1, 2, 3, 4]，平方的均值 7.5，系数 0.36515，乘 weight 后为 [0.36523, 0.36523, 1.85938, 1.46094]。乘 250 得 [91.3, 91.3, 464.8, 365.2]；第三个超过 448，截成 448。转 FP8（64 到 128 间隔 8，256 到 448 间隔 32）得 [88, 88, 448, 352]。
   </details>

9. 本文场景（T = 64）下，同一段「加残差 + RMSNorm + 静态 FP8 量化」在 eager 下逐个执行原语、由 Inductor 融合、用两个手写 kernel，各启动几个 kernel、读写多少 HBM？

   <details markdown="1"><summary>答案</summary>
   元素数 64 × 4096 = 262,144。eager：16 个 kernel，每元素 87 字节，共 21.75 MiB。Inductor 融合：1 个 kernel，每元素 7 字节，共 1.75 MiB。两个手写 kernel：2 个，每元素 11 字节，共 2.75 MiB。
   </details>

[^q0]: 因为开编译时有融合可做，不开时没有。不开编译时，`native` 只能按原语逐个执行（`rms_norm` 是 8 个 kernel、每元素 36 字节），手写的 `vllm_c` 是 1 个 kernel、4 字节，单点快就是全部，所以默认表是 `["vllm_c", "native"]`。开编译时，`VllmIRLoweringPass` 把 `native` 的原语替换进图，Inductor 能把加残差、RMSNorm 和后面的量化融成一个 kernel（每元素 7 字节）；若选 `vllm_c`，换进图的是不透明的外部调用，Inductor 对非 Triton 的外部节点一律不融，整段变成两个 kernel、11 字节，所以默认表是 `["native"]`。手写融合 kernel 加融合 pass 也能做到一个 kernel，但每种组合都要人写，Inductor 对任何后继操作都适用，所以融合 pass 只在 CustomOp 打开或优先级表首项不是 `native` 时打开。详见[第四章](#四开编译时默认走参考实现的原因)。

[^q1]: 按场景分层押注，并控制数量。极限性能的核心路径（GEMM、attention 主路径）用 CUTLASS / CuTe 或其 Python DSL，换来新硬件特性的第一时间支持，锁定在单一厂商、单一架构和少数专家；数量多、迭代快的融合算子先交给编译器（Inductor 生成 Triton），做不了的再用 Triton 一类块级语言手写，换来开发效率与一定的可移植性，代价是极限性能、对编译器版本的依赖和按 GPU 型号的调优配置；其他硬件用各自厂商的 kernel 语言。TileLang、Helion 这类新语言先在少数算子上试。每多一种技术栈，就多一套构建或 JIT 预热、测试、调优配置和人才成本。vLLM v0.28.0 自己用到了 CUDA C++、CUTLASS、CuTe DSL、Triton、TileLang、Helion 六种。详见[第七章](#七手写的技术栈)。

[^q2]: 因为有三类融合 Inductor 做不到：一边是不透明的手写算子（FP8 / FP4 量化、attention、手写的 `silu_and_mul` 被打开时，Inductor 看不进去）；一边是通信（all-reduce 与 RMSNorm 的融合要换成 FlashInfer 的融合算子）；一边是引擎私有的状态（RoPE 与分页 KV cache 写入的融合）。v0.28.0 的 `vllm/compilation/passes/fusion/` 下有 13 个文件、18 个 pass 类，其中 7 个只在 ROCm 上用。它们在 `VllmIRLoweringPass` 之前运行、匹配 IR 节点。默认配置下，单卡 bf16 的 Llama 一个融合 pass 都不开，融合全部由 Inductor 完成。详见[第三章](#三vllm-的融合-pass)。

[^q3]: 四项。第一，跨算子融合断开：Inductor 把它表示成 `FallbackKernel`，调度器对非 Triton 的外部节点不做任何融合，前后的逐元素操作各成一个 kernel，中间结果写回 HBM；`CustomOp.maybe_compile` 的注释提醒，单独编译不透明算子内部也得不到跨算子融合，能拆开的仍应拆开。第二，必须写 Fake 实现，否则 Dynamo 在这里断图。第三，原地修改的算子被包进 `auto_functionalized`，要在 `FixFunctionalizationPass` 的 if-elif 链里登记才能还原成原地调用，否则多出拷贝。第四，选择结果固化进编译产物，换实现要靠缓存键让缓存失效。详见[第五章](#五不透明算子的代价)。

[^q4]: O2 默认是 `FULL_AND_PIECEWISE`：纯 decode 的 batch 回放完整的图；含 prefill 的 batch 在 attention 处分段，attention 在图外执行，其余各段分别回放；超过 `max_cudagraph_capture_size`（H100 上默认 512）的 batch 不用 CUDA Graph。分段发生在 Inductor 编译之前，每段是独立的图，融合只能在段内做：RoPE 与 KV 写入的融合在默认切法下被关掉，打开 attention 与输出量化的融合会把 `splitting_ops` 设为空表、`cudagraph_mode` 改成 `FULL`；`use_inductor_graph_partition` 能把切分推迟到融合之后，但默认关闭。手写 kernel 还要不做主机同步、启动参数固定，JIT 编译的要在捕获前预热。详见[第六章](#六与-cuda-graph-的配合)。
