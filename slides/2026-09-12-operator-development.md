---
layout: slides
title: "算子开发：从一个 kernel 到接进训练与推理引擎"
subtitle: "系列精华 · 正文每篇一页：算子绑什么、多交什么、有哪几种实现、什么时候选哪种、怎样接进引擎"
permalink: /slides/operator-development.html
series: operator-development
date: 2026-09-12 23:30:00 +0800
author: arganzheng
description: "《算子开发》系列的分享用幻灯片：五条实现路线、无状态小算子（RMSNorm、激活与 RoPE）、低比特线性层、attention 后端与 KV cache、MoE 层、all-reduce 与采样、带反向的算子、融合优化器与有状态的 FP8、运行与排障、多实现的选择与回退。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> **算子绑了什么**，决定 kernel 之外要多交什么，也决定「用哪个实现」最早、最晚什么时候定。

| 算子 | kernel 之外还要做的事 |
|---|---|
| RMSNorm | 定契约、注册成 PyTorch 算子、形状推导、按平台接进模型层、测试、打包 |
| 低比特线性层 | 再加：读懂权重格式，加载后重排权重，声明能处理哪些格式 |
| attention 后端 | 再加：KV cache 的布局、每步写入和读取、调度元数据、CUDA Graph 约束 |
| MoE 层 | 再加：路由、按专家重排、专家计算、合并，跨卡时还有通信 |
| 训练算子 | 再加：反向、为反向保存的张量、重计算时能否原样重放 |

<aside class="notes" markdown="1">
总纲：/operator-development-from-kernel-to-engine.html。
读者：要自己实现算子的工程师。读完能做三件事：拿到任何一类算子的需求，知道要写哪些东西、各写在哪里，并把它接进引擎；说得出这类算子现有的几种实现各是怎么做的；知道什么情况下选哪一种。
《GPU Kernel 工程》讲 kernel 的内层循环，本系列讲 kernel 之外的那些工作。
基线：vLLM v0.35.0；训练侧 PyTorch v2.14.0、Megatron-LM core_v0.18.0、Transformer Engine v2.18、torchtitan v0.3.0。
vLLM IR（`vllm/ir/`）在 v0.35.0 里仍在使用，上游已在 PR #63371 标为弃用；本系列只讲它的思想。
</aside>

---

## 手里有一个 kernel，离被调到还差什么

| 一步 decode 里碰到的算子 | 它的实现绑了什么 |
|---|---|
| RMSNorm、RoPE、SiluAndMul | 不绑任何状态 |
| `qkv_proj` 等线性层 | 权重的存放格式：量化模型里是 4 bit 或 8 bit |
| attention | KV cache 的内存布局 |
| all-reduce（张量并行时） | 本步的消息大小 |
| 采样 | 本步各请求的采样参数 |
| MoE 层（MoE 模型） | 专家权重的格式、跨卡通信方式、本步的 token 数 |

**模型代码里各是一行调用，差别在实现绑了什么**

<aside class="notes" markdown="1">
总纲「锚点：一步 decode 里碰到的算子」，以 Llama 3 8B 为例（32 层 decoder）。
RMSNorm 的输出只由这一次的输入决定；线性层的 kernel 要求权重按它规定的方式排好；attention 的 kernel 要读一块跨步存在的显存；all-reduce 用哪种做法取决于这一步消息有多大。
训练时同样是这些算子，每个都要再配一个反向，另外多出优化器。
</aside>

---

## 绑什么，决定什么时候定

| 算子 | 绑什么 | 什么时候定 | 篇 |
|---|---|---|---|
| RMSNorm、激活、RoPE | 不绑 | 构造模型层时 | 02 |
| 低比特线性层 | 各 kernel 互不兼容的权重布局 | 构造层时选，加载后重排 | 03 |
| attention | 各后端互不兼容的 KV cache 布局、每步的元数据 | 构造 attention 层时 | 04 |
| MoE 层 | 专家权重布局、跨卡通信；本步 token 数 | 分两次：构造时、每步 | 05 |
| all-reduce、采样 | 本步的消息大小、采样参数 | 每次调用、每步 | 06 |
| 训练算子 | 为反向保存的张量 | 每次前向时建图 | 07、08 |

**绑持久布局的构造时定，绑本步属性的调用时定，不绑的都行**

<aside class="notes" markdown="1">
总纲「这些算子为什么不能用同一套办法接」。
三条：候选实现各要一份互不兼容的持久布局的，最晚在加载或构造时定，定了不能换（权重按某个 kernel 重排、KV cache 按某个后端分配）；两个 kernel 读同一份布局时可以在运行中切换，低比特线性层和 MoE 里各有一例；绑本步属性的，最早到调用时才能定；什么都不绑的，哪个时间点定都行。
v0.35.0 里对应的机制：`CustomOp`（一个平台一个 `forward_*` 方法）、`kernels/linear/` 下的 9 张候选表、`get_attn_backend`、`fused_moe/oracle/` 加 369 个调优 JSON、`CudaCommunicator.all_reduce` 的判断链、`Sampler.sample`、`derivatives.yaml` 或 `torch.autograd.Function`。
读源码时先问「它绑了什么」，再去找对应的那一套。逐套的比较在 10《多实现的选择与回退》的主表。`PluggableLayer` 与这些正交：它不选 kernel，换的是整个层的类。
</aside>

---

## 主线：绑的东西从少到多

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 190}}}%%
%% 图：本系列主线：先讲实现路线，再按算子绑的东西由少到多分篇，最后讲排障与选择
flowchart LR
    subgraph P1["一、实现路线与最简单的一类"]
        direction TB
        N01["01 实现路线"] --> N02["02 无状态小算子<br/>什么都不绑"]
    end
    subgraph P2["二、绑了东西的推理算子"]
        direction TB
        N03["03 低比特线性层<br/>绑权重布局"] --> N04["04 attention 后端<br/>绑跨步的状态"] --> N05["05 MoE 层<br/>几样都绑"] --> N06["06 all-reduce 与采样<br/>每步才能定"]
    end
    subgraph P3["三、训练侧的算子"]
        direction TB
        N07["07 带反向的算子"] --> N08["08 融合优化器<br/>有状态的 FP8"]
    end
    subgraph P4["四、多个实现放在一起"]
        direction TB
        N09["09 运行与排障"] --> N10["10 选择与回退"]
    end
    P1 -- "同样的步骤，多绑一样东西" --> P2 -- "再多一个反向" --> P3 -- "每类都有多个实现" --> P4
    classDef a fill:#f5f5f5,stroke:#616161;
    classDef b fill:#e3f2fd,stroke:#1565c0;
    classDef c fill:#fff8e1,stroke:#f9a825;
    classDef d fill:#e8f5e9,stroke:#2e7d32;
    class N01,N02 a;
    class N03,N04,N05,N06 b;
    class N07,N08 c;
    class N09,N10 d;
```

<aside class="notes" markdown="1">
总纲「系列的整体主线」。
从 02 起每篇同一个骨架：算什么（公式加一个能手算的小例子）→ 自己实现一个最小的（CPU 上能跑）→ 现有几种实现各是怎么做的 → 什么时候选哪种 → 接进引擎要实现哪些接口、怎么被选中 → 测试与验收。
第一部分：01 讲五条实现路线和取舍，后面各篇讲「几种做法」时都用这五条路线的名字；02 是这个骨架用在最简单的一类算子上，注册成 PyTorch 算子、用 `CustomOp` 接进 vLLM 的完整过程也在这一篇。第四部分放最后：排障的办法对前面每一类都适用；横向比较要等读者把每一类都见过。
</aside>

---

## 01 · 算子的实现路线

**五条路线不互斥，每一段计算各选一条**

![五条实现路线按 kernel 由谁写、能否融合摆放](/img/in-post/operator-implementation-routes-routes-grid.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /operator-implementation-routes.html，图在第五章第 1 节。
五条：原语组合、编译器生成、图上按模式替换、直接手写、调外部库。后面各篇讲「现有几种实现」时用的就是这五个名字。
例子是「加残差、RMSNorm、静态 FP8 量化」三步。开编译时同一张图里 RMSNorm 可以由 Inductor 生成，没量化的矩阵乘由 cuBLAS 做，attention 调 FlashAttention 或 FlashInfer，三者共存。
把整个模型导出给 TensorRT、ONNX Runtime 这类图编译器是整图级的另一类（第五章第 2 节），vLLM 不走。
</aside>

<!-- v -->

### 五条路线是两个维度

| 路线 | kernel 从哪来 | 怎样和前后的算子融合 |
|---|---|---|
| 原语组合 | 后端已有的原语 kernel | 不融合：不开编译时一个原语一个 kernel |
| 编译器生成 | 编译器从原语生成 | 编译器自动融 |
| 图上按模式替换 | 不产出 kernel | pass 按模式把子图换成融合 kernel |
| 直接手写 | 自己写 | 自己不会融：把几步写进同一个 kernel |
| 调外部库 | 库的维护者写 | 同直接手写：库里有融合版时用库的 |

**kernel 有四种来源，融合有三种办法**

<aside class="notes" markdown="1">
原文第二章第 1 节。kernel 的来源有四种：原语、编译器生成、手写、外部库。「图上按模式替换」不在其中，它把手写的或库里的融合 kernel 接回编译图。
融合的三种办法：编译器自动融；pass 在图上按模式替换；在模型代码里直接调融合算子。第三种不依赖编译，v0.35.0 的 `LlamaMLP.forward` 就这样调「激活 + 量化」的融合 kernel。
</aside>

<!-- v -->

### 三步在一行 4 个数上

![加残差、RMSNorm、静态 FP8 量化在一行 4 个数上的逐步结果](/img/in-post/operator-implementation-routes-toy-three-steps.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文第二章第 2 节。玩具那一行走前四条路线，FP8 结果都是 [88, 88, 448, 352]：前两条按参考实现的顺序舍入，后两条用手写 kernel 的顺序，中间值差的那一位被截断吃掉了。
</aside>

<!-- v -->

### 五条路线的对比

| 路线 | kernel 由谁写 | 能和前后融合吗 | T = 64 的估算读写量 |
|---|---|---|---|
| 原语组合 | 不另写，调已有原语 | 不能（eager 逐个执行） | 16 次 ATen 调用，21.75 MiB |
| 编译器生成 | Inductor 生成 Triton | 能，范围由编译器定 | 1 个 kernel，1.75 MiB |
| 图上按模式替换 | 人写，pass 换进图 | 只融模式里写明的几步 | 1 个，1.75 MiB |
| 直接手写 | 自己写 | 不能，对编译器不透明 | 2 个，2.75 MiB |
| 调外部库 | 库的维护者 | 不能，库有融合版时用库的 | 看库里有什么 |

<aside class="notes" markdown="1">
原文第五章第 1 节。字节数按主体张量每次读写只计一遍，是数据搬运模型，不是实测。
图上按模式替换的例子：`RMSNormQuantFusionPass` 把子图换成 `_C.fused_add_rms_norm_static_fp8_quant`。调外部库的例子：ROCm 上 AITER 的加残差与 RMSNorm；Blackwell 上 FlashInfer 的 `add_rmsnorm_fp4quant`。
调外部库交的是封装、版本钉和能力声明（第二章第 7 节）；换来不用随硬件换代写 kernel，锁定的是库的布局约定、版本和功能边界。
</aside>

<!-- v -->

### 16 次原语调用，融成一个 kernel

![加残差、RMSNorm、静态 FP8 量化的 16 个 FX 节点与单 kernel 融合示意](/img/in-post/operator-implementation-routes-fx-fused.svg){: style="max-height: 440px"}

**逐步物化每元素 87 字节，融成一个 kernel 是 7 字节**

<aside class="notes" markdown="1">
原文第二章第 3、4 节。CPU eager 追踪到 16 次 ATen 调用。三步每个元素约 8 次浮点运算，按单次读写模型搬 7 字节，约 1.1 FLOP/B，远小于 H100 的约 20 FLOP/B：这段计算带宽受限，融合比单点快重要。
开编译时默认走参考实现的那笔账（不开编译 `native` 8 个 kernel 对 `vllm_c` 1 个；开编译 7 B 对 11 B）在《无状态小算子——RMSNorm、激活与 RoPE》的第五章，见 02 部分。
</aside>

<!-- v -->

### 七种手写技术栈：人决定多少、锁定什么

![七种手写技术栈：人决定多少、锁定什么、何时编译](/img/in-post/operator-implementation-routes-stack-spectrum.svg){: style="max-height: 440px"}

**每多一种技术栈，多一套构建或预热、测试、调优配置和人**

<aside class="notes" markdown="1">
原文第三章第 1、3 节。vLLM v0.35.0 在 GPU 上用到七种：CUDA C++（`csrc/` 下 145 个 `.cu`）、CUTLASS / CuTe、CuTe DSL、FlyDSL、Triton（1240 处 `@triton.jit`）、TileLang、Helion（只在测试中调用）。
越往左换来控制力和新硬件特性最早可用，锁定一家厂商的架构和少数专家；越往右写得越快，锁定编译器版本和每种 GPU 型号一份的分块配置。JIT 类技术栈要在捕获 CUDA Graph 前预热。
</aside>

<!-- v -->

### 技术栈按场景押注

| 场景 | 押注 |
|---|---|
| NVIDIA 的核心路径：GEMM、attention、MoE | 先看库；自己写用 CUTLASS / CuTe 或 CuTe DSL |
| 数量多、迭代快的融合算子 | 先交给编译器，做不了再用 Triton 一类块级语言 |
| AMD GPU | CUDA C++ 经 HIP，或 Triton；核心路径来自 AITER 和 FlyDSL |
| CPU | 小算子先用原语；手写用向量类型加 OpenMP |
| 其他硬件 | 厂商的 kernel 语言或算子库，经硬件插件接入 |

<aside class="notes" markdown="1">
原文第三章第 4 节。一个仓库用到七种是社区项目吸收各方贡献的结果，不等于一个算子团队也该同时维护七种。TileLang、Helion 这类新语言先在一两个算子上用（mHC、`vllm/kernels/helion/`），证明收益后再扩大。CPU 上的矩阵乘先看 oneDNN、zentorch（第三章第 2 节）。
</aside>

<!-- v -->

### 手写的 kernel 怎样让 Python 调到

| 入口 | Python 里的样子 | 适用的 kernel |
|---|---|---|
| 注册成 PyTorch 算子 | `torch.ops._C.rms_norm(…)` | C++ / CUDA / CUTLASS 写的 |
| 直接调 Python 函数 | `kernel[grid](…)` | Triton 这类 Python DSL 写的 |
| import 外部库的包 | `from flashinfer import …` | 库里现成的 kernel |

**只有 C++ / CUDA 写的，或要带 schema 进编译图的，才需要注册**

<aside class="notes" markdown="1">
原文第四章。例子：`csrc/torch_bindings.cpp` 在 `STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops)` 里登记 `rms_norm`；`SwigluStepAndMul.forward_cuda` 直接启动 `@triton.jit` 的 `_swiglustep_and_mul_kernel`，没有注册；`FlashInferImpl.forward` 调 `decode_wrapper.run(…)`。
要进编译图时 Python 函数也要登记（第四章第 3 节）：调库的函数用 `direct_register_custom_op` 登记成不透明节点（`vllm/` 下 91 个文件、212 处调用）；整个 attention 前向包成不透明的 `unified_attention_with_output`；`torch.library.triton_op` 登记的 Triton kernel 对编译器可见。
注册这一条的完整演示（schema、Dispatcher、Fake 实现、`opcheck`、交付）在《无状态小算子——RMSNorm、激活与 RoPE》，见 02 部分。
</aside>

<!-- v -->

### 一段计算走哪条：先问热路径，再问耗时由什么决定

- 先用 PyTorch 原语写出参考实现；不在每步都跑的热路径上的，到此为止
- 分清耗时由什么决定：归一化、激活、量化看搬多少字节，矩阵乘、attention 看运算量
- 搬字节的小算子，开编译时先看 Inductor 从原语生成的够不够
- 不够、不开编译，或者是算运算量的大算子：先查现成的库，没有再选一种技术栈手写
- kernel 前后有能并进来的小算子时，补一个融合 kernel
{: .fragments}

<aside class="notes" markdown="1">
原文第五章第 1 节的判断图与小结的落地顺序。补融合 kernel 有两种接法：开编译时用融合 pass 换进图，不开编译时在模型代码里直接调。
小算子开编译时先交给编译器，即使库里有它的 kernel 也一样：AITER 和 Oink 都有 RMSNorm，但 vLLM 开编译时把 `custom_ops` 设成 `none`、优先级表设成 `["native"]`。
</aside>

<!-- v -->

### 常见误区

- 「手写 kernel 总是更快」——开编译时它对编译器不透明，挡住前后的融合
- 「五条路线只能选一条」——同一张图里各段可以走不同的路线
- 「Python 要调 kernel，先得注册成 PyTorch 算子」——Triton kernel 直接启动
- 「调外部库就不用交东西」——要交封装、版本钉和能力声明

---

## 02 · 无状态小算子——RMSNorm、激活与 RoPE

**写一个算子要交六样，kernel 只是「实现」里的一步**

| 要交的 | RMSNorm 交的是什么 |
|---|---|
| 契约 | 公式，加按数据类型的容忍度 |
| 实现 | 原语写的参考实现，加 CUDA kernel |
| 选择 | `CustomOp` 的 `forward_*` 方法 |
| 与编译器的接口 | schema 和 Fake 实现 |
| 测试 | 与参考实现比对，加 `opcheck` |
| 交付 | `.so` 和 wheel |

<aside class="notes" markdown="1">
原文 /operator-from-requirement-to-delivery.html。
RMSNorm、激活、RoPE 什么都不绑：不绑权重布局，也不绑跨步的状态，「用哪个实现」哪个时间点定都行；每个元素只做几次运算，耗时由搬多少字节决定，能不能和前后融合比单个 kernel 快不快重要。
这一篇用后面各篇共用的六块骨架走 RMSNorm：算什么、最小实现、现有实现、什么时候选哪种、接进引擎、测试；第八章换成同一类的激活与 RoPE，第九章看别的算子在这六样上各多交什么。
例子是 vLLM v0.35.0 里 Llama 解码层的 `self.input_layernorm(hidden_states)`。
</aside>

<!-- v -->

### 算什么：四个数手算一遍

![rms_norm 参考实现在一行 4 个数上的逐步结果](/img/in-post/anatomy-of-an-operator-rms-norm-toy.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文第二章第 2 节。x = [1, 2, 3, 4]，平方均值 7.5；weight = [1, 0.5, 1.7, 1]。参考实现的四个输出是 0.365234375、0.365234375、1.859375、1.4609375。
这组数后面各篇（实现路线、带反向的算子）沿用。
</aside>

<!-- v -->

### 算对 = 差不超过 atol + rtol × 基准值

![bf16 在 1.859375 附近的可表示数与 rms_norm 的容忍度带](/img/in-post/anatomy-of-an-operator-bf16-tolerance.svg){: style="max-height: 300px"}

- 两种乘法顺序得到 1.859375 和 1.8671875，差一格（0.0078125），都符合公式
- bf16 的 atol = 1e-3、rtol = 1.6e-2：第三个元素的界是 0.03075，约 3.9 格
- 差 4 格的 1.890625 判为不过

<aside class="notes" markdown="1">
原文第二章第 3、4 节。atol 是固定的差，给接近 0 的元素兜底；rtol 是比例，随数值大小变化。容忍度按数据类型给，本质是在说「允许差几个最低位」。
vLLM 的默认取值在 `vllm/ir/tolerances.py`：fp32 是 1e-5、1.3e-6；fp16 是 1e-3、1e-3，`rms_norm` 单独放宽到 atol = 1e-2、rtol = 2e-3（大形状下规约累积舍入误差）；bf16 用默认值。
</aside>

<!-- v -->

### 最小实现：七行原语

```python
def rms_norm_ref(x, weight, eps):
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    if weight is not None:
        x = x.to(weight.dtype) * weight
    return x.to(orig_dtype)
```

**它就是 vLLM 里 `ir.ops.rms_norm` 的参考实现：语义、兜底、融合的原料**

<aside class="notes" markdown="1">
原文第三章。平方和在 fp32 里累加：bf16 只有 8 位有效位，逐个累加 4096 个 1，加到 256 就不再增长。先把 `x` 转成 `weight` 的类型再乘，就是「先舍入再乘」的顺序，第三个元素得 1.859375。
它是五条路线里的「原语组合」，不写任何 kernel，PyTorch 支持的设备上都能跑，也是后面每一种实现对拍的基准。
</aside>

<!-- v -->

### 现有实现各是怎么做的

| 实现 | 路线 | 什么时候用到 |
|---|---|---|
| 参考实现 `native` | 原语组合 | 兜底；开编译时作为融合的原料 |
| `vllm_c`：一行交给一个线程块 | 直接手写 | CUDA、ROCm 不开编译时的默认 |
| Inductor 生成的 kernel | 编译器生成 | 开编译时的默认 |
| 加残差、量化的融合 kernel | 手写，模型层或融合 pass 接入 | 带残差的调用；量化模型打开融合 pass 时 |
| `oink`、`aiter` | 调外部库 | Blackwell 装了 Oink 插件；ROCm 打开 AITER |

<aside class="notes" markdown="1">
原文第四章。`native`、`vllm_c`、`oink`、`aiter` 登记在同一个算子名 `rms_norm` 下，每个平台一份有序的名单（优先级表），调用时从前往后取第一个能用的。
两个外部库交的东西和 `vllm_c` 一样少：一个转调的 Python 函数，加一条能力声明。AITER 的 kernel 只收稠密的二维输入，所以先判断「摊平是不是免费的」。
</aside>

<!-- v -->

### 不开编译：手写 kernel 单点快

![不开编译时 rms_norm 的 native 与 vllm_c：kernel 启动次数与每元素读写字节](/img/in-post/operator-implementation-routes-rms-norm-eager-bytes.svg){: style="max-height: 440px"}

**`native` 8 个 kernel、36 B / 元素，`vllm_c` 1 个、4 B**

<aside class="notes" markdown="1">
原文第五章第 1 节。按主体张量单次读写计；把读两遍 `x` 都算上是 6 字节。所以不开编译时默认名单是 `["vllm_c", "native"]`。
</aside>

<!-- v -->

### 开编译：参考实现能被融合

![加残差、RMSNorm 与静态 FP8 量化在四种配置下的 kernel 与 buffer（主体张量单次读写模型）](/img/in-post/operator-implementation-routes-norm-quant-buffers.svg){: style="max-height: 440px"}

**默认融成 1 个 kernel、7 B；手写挡住融合是 2 个、11 B**

<aside class="notes" markdown="1">
原文第五章第 2 节。① 不开编译，两个手写 kernel，11 B；② 开编译默认，`custom_ops` 为 `none`、优先级表 `["native"]`，Inductor 生成一个 kernel，7 B；③ 开编译但把 `vllm_c` 排第一、又没有融合 kernel，回到 11 B、两次启动；④ 融合 pass 匹配成功，一个手写的融合 kernel，7 B。
按峰值带宽 3.35 TB/s 估算：decode 64 个请求 0.86 µs 对 0.55 µs；prefill 8192 token 110 µs 对 70 µs。不是实测。
例外（第五章第 3 节）：块量化 FP8 模型在 H100 上自动打开 `quant_fp8`，`RMSNormQuantFusionPass` 随之打开，把 RMSNorm 与分组量化换成手写的 `rms_norm_per_block_quant`。
融合也在从编译器挪进模型代码（第五章第 4 节）：`LlamaMLP.forward` 用 `maybe_fused_act_quant` 直接调「激活 + 量化」的融合 kernel，代价是每个模型、每种硬件各写一份。
</aside>

<!-- v -->

### 一个 PyTorch 算子的五个部分

| 部分 | 回答的问题 | `_C::rms_norm` 写在哪 |
|---|---|---|
| schema | 参数是什么，哪些会被改写 | `csrc/torch_bindings.cpp` |
| 各 DispatchKey 上的实现 | 张量在某种设备上时调哪个函数 | `csrc/layernorm_kernels.cu` |
| Fake 实现 | 编译时输出是什么形状和类型 | 不用单独写，自动生成 |
| 测试 | 算对了吗，登记得对吗 | `tests/kernels/core/test_layernorm.py` |
| 交付 | 编好的代码怎样到用户的机器 | `CMakeLists.txt` |

**这一层是 PyTorch 定的规矩，换一个推理引擎也一样**

<aside class="notes" markdown="1">
原文第六章第 1 至 7 节。Fake 实现不用单独写的原因：它只改写参数、没有返回值。交付是 `_C_stable_libtorch` 扩展，打进 wheel；stable ABI 让 `.so` 不随 PyTorch 版本重编。
`opcheck` 四项：`test_schema`、`test_autograd_registration`、`test_faketensor`、`test_aot_dispatch_dynamic`（PyTorch v2.14.0）。它检查登记是否合规、编译后的行为是否一致，不拿输出和数学参考比。
SGLang v0.5.18 在 ROCm 上没开 AITER 时直接调 vLLM 的 `torch.ops._C.rms_norm`：PyTorch 算子这一层与引擎无关。
</aside>

<!-- v -->

### schema：调用者分配输出

![_C::rms_norm 的 schema 逐段含义](/img/in-post/operator-from-requirement-to-delivery-schema-parts.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第六章第 2 节。`rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()`：`!` 标出会被改写的参数，`?` 是可选，返回值为空。输出缓冲区由调用者分配。
</aside>

<!-- v -->

### 一个 DispatchKey 只挂一个实现

![torch_bindings.cpp 的两个宏块与 Dispatcher 里 _C::rms_norm 的表](/img/in-post/operator-from-requirement-to-delivery-dispatch-row.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第六章第 3、4 节。Dispatcher 的表一行一个算子、一列一个 DispatchKey，格子里放函数；它按张量身上的键查表。同一块 GPU 上的多个实现没处放，所以「选哪个实现」要另有一层。
AOTAutograd 展开 `CompositeImplicitAutograd`，默认保留 `CompositeExplicitAutograd` 和后端键上的节点。
</aside>

<!-- v -->

### CustomOp：一个平台一个方法，构造时选一次

| H100 上的配置 | `custom_ops` | `SiluAndMul` 选中的方法 |
|---|---|---|
| 不开编译（`--enforce-eager`） | 默认 `all` | `forward_cuda`：一个手写 kernel |
| 开编译（vLLM 默认） | 默认 `none` | `forward_native`：原语，交给 Inductor 融合 |
| 开编译，写了 `+silu_and_mul` | `none,+silu_and_mul` | `forward_cuda`：图里一个不透明的调用 |

Table: H100 上 SiluAndMul 在三种配置下选中的方法

- 一份模型代码跑多种硬件，平台判断收在 `dispatch_forward` 一处
- 每个层都带原语写的 `forward_native`；外部平台用 `register_oot` 整类替换

<aside class="notes" markdown="1">
原文第六章第 8、9 节。构造时 `dispatch_forward` 先看 `custom_ops` 启不启用这个算子，再按平台选一个 `forward_*` 存进 `self._forward_method`，之后每次前向直接调它。ROCm 默认用 `forward_cuda`，CPU、XPU、TPU、外部平台默认用 `forward_native`。v0.35.0 的 `vllm/` 下有 46 个 `CustomOp` 子类。
这件事看着像 Dispatcher 的活，但依据不同：x86 CPU 的构建里也有 `_C.silu_and_mul`，vLLM 却只在 POWERPC 上用它；开编译时更是故意不用 kernel。这是按平台和配置定的策略。
SGLang v0.5.18 的 `BaseFusedOp` 是同类做法，外层多了强制后端的环境变量、按 `priority` 挑后端和调用追踪。
</aside>

<!-- v -->

### RMSNorm 的几个方法各写了什么

| 方法 | 写在哪 | 做什么 |
|---|---|---|
| `forward_native` | `RMSNorm` | 调 `ir.ops.rms_norm`，带残差时调 `fused_add_rms_norm` |
| `forward_cuda` | `RMSNorm` | 批不变模式调专用 kernel，否则转调 `forward_native` |
| `forward_xpu` | `RMSNorm` | 多数情况转调 `forward_cuda` |
| `forward_hip` | 基类 | 转调 `forward_cuda` |
| `forward_cpu`、`forward_tpu`、`forward_oot` | 基类 | 转调 `forward_native` |

**`forward_cuda` 的方法体里没有出现 `_C.rms_norm`**

<aside class="notes" markdown="1">
原文第六章第 10 节（v0.35.0）。`RMSNorm` 用 `@CustomOp.register("rms_norm")` 注册，自己写了三个方法，其余用基类默认。
批不变模式由 `VLLM_BATCH_INVARIANT=1` 打开：同一个请求的输出不随拼批对象而变，做法是换成规约顺序固定的 kernel。
`forward_native` 没有直接写公式，手写 kernel 是经下一页的 vLLM IR 才调到的。
</aside>

<!-- v -->

### vLLM IR：思想留下，这一层已弃用

- 一份只用 PyTorch 原语写的参考实现：既是能跑的 `native`，也是语义的定义
- 各家实现（`vllm_c`、`oink`、`aiter`）登记在算子名下，自己声明能力
- 一张优先级表从前往后取第一个能用的：CUDA 不开编译 `vllm_c, native`，开编译 `native`
- 上游 PR #63371 标为弃用，文档写明「Do not port new ops to vLLM IR」
- v0.35.0 里 `rms_norm` 等五个算子仍经过它；新算子的平台选择写在 `CustomOp` 的 `forward_*` 里

<aside class="notes" markdown="1">
原文第六章第 11、12 节。v0.35.0 里 RMSNorm 的一次调用依次穿过三层：`CustomOp` 选方法，IR 选实现，PyTorch Dispatcher 选设备上的 kernel。上游列出的后续步骤是把 IR 里的算子迁回 `CustomOp` 分发，再删除 `vllm/ir`。
留下来的两条做法和这层代码无关：拿一份原语写的参考实现当基准，别的实现都和它比；实现自己声明能力，选择的一方按顺序取第一个能用的（低比特线性层的候选表、attention 后端的选择都是这个形状）。
本系列其余各篇只把它当 v0.35.0 的现状交代，不当推荐做法。
</aside>

<!-- v -->

### 测试：三类检查各挡一种错

| 检查 | 挡住的错 |
|---|---|
| 数值比对：和参考实现比，`weight` 为空等于全 1 | 算错，例如在 bf16 里累加平方和 |
| 对选择的断言：经过选择与直接调用逐位相同；不支持的参数被拒绝 | 转发改了参数，能力声明漏了条件 |
| `opcheck` | 编译期推出的形状、类型与真实输出不一致 |

**新实现登记上、在当前平台可用，就自动进入这些比对**

<aside class="notes" markdown="1">
原文第七章。`tests/kernels/ir/test_layernorm.py` 的 `test_impls`：3 种数据类型 × 6 种 token 数 × 5 种隐藏维度 × 2 种 epsilon，H100 上 180 组。
bf16 只有 8 位有效位，逐个累加 4096 个 1，加到 256 就不再增长，平方均值差出 16 倍，在数值比对里露出来。
这三类与中间有没有 IR 这一层无关：只用 `CustomOp` 的算子，数值比对和 `opcheck` 同样要有；模型层和 kernel 之间有几层选择，就各查一次。
</aside>

<!-- v -->

### 同一类的激活与 RoPE

| 算子 | 手写实现 | 经过 vLLM IR 吗 |
|---|---|---|
| `SiluAndMul` | `_C.silu_and_mul`，`forward_cuda` 直接调 | 不经过 |
| `SwigluStepAndMul` | Triton kernel，直接启动、不注册 | 不经过 |
| `GeluAndMulSparse` | Triton kernel；CUDA 上优先级表 `["triton", "native"]` | 经过 |
| `RotaryEmbedding` | `_C.rotary_embedding`；融合由两个 pass 换进图 | 经过 |

**换一个同类的算子：公式和 kernel 换掉，算对的定义、那笔账、接法都不变**

<aside class="notes" markdown="1">
原文第八章。`SiluAndMul` 纯逐元素、没有规约，线程之间不用交换数据；它的融合写在模型代码里（`maybe_fused_act_quant`）。`GeluAndMulSparse` 有按行的规约，和 RMSNorm 一样一行交给一个线程块。
RoPE 多两个输入：位置，和一张构造时算好的 cos/sin 表；cos/sin 表不算「绑状态」，它由配置算出、不进 checkpoint，每一步只读。RoPE 的融合 kernel（和 q/k 归一化、写 KV cache 做在一起）由 `QKNormRoPEFusionPass`、`RopeKVCacheFusionPass` 换进图。
vLLM IR 弃用之后，新算子都按 `SiluAndMul` 的写法：`forward_native` 写原语，`forward_cuda` 调手写 kernel。测试同样是和 `forward_native` 比，再对 `_C` 算子跑 `opcheck`。
</aside>

<!-- v -->

### 缺一样，会在什么时候暴露

| 缺了什么 | 什么时候暴露 |
|---|---|
| 契约没有参考实现，测试不成体系 | 加一个实现时：只能和老 kernel 对拍 |
| 选择写进了实现或模型代码 | 换一个平台时：配不了、看不到，每个模型文件都要改 |
| 实现绕过编译器接口 | 开编译或 CUDA Graph 时：报错、断图或捕获失败 |
| 交付绑死版本 | 升 PyTorch 版本时：扩展要重编、重新发布 |

<aside class="notes" markdown="1">
原文第九章第 2 节。六样东西少了任何一样，问题不会马上出现。
「选择写进了实现」的典型样子是 kernel 的 launch 函数里按 SM 版本分支：无法配置、无法观测，CI 只覆盖碰巧走到的那条分支。
训练与推理的重心不同（第九章第 1 节）：PyTorch 的契约最重（求导规则、为反向多返回的 `rstd`），选择最薄；推理引擎的选择最厚。
</aside>

<!-- v -->

### 常见误区

- 「算子 = kernel」——kernel 只是六样里「实现」的一步
- 「DispatchKey 能选出最快的实现」——它按张量身上的键查表，一个键只挂一个实现
- 「两个实现结果不逐位相同，就有一个错了」——舍入顺序不同差一格，都对
- 「融合成一个 kernel 必须手写」——参考实现交给 Inductor 也能融成一个
- 「放宽容忍度让测试通过」——超出容忍度先修 kernel，确有理由才在契约里放宽

---

## 03 · 低比特线性层

**选了 kernel 就定了权重布局，所以只能在加载时选一次**

| `qkv_proj` 加载后 | `qweight` 形状（int32） | 一个 int32 里的 8 个权重 |
|---|---|---|
| GPTQ checkpoint | `(512, 6144)` | 同一输出通道、8 个相邻输入位置 |
| Marlin | `(256, 12288)` | 一个线程在 Tensor Core 里持有的 8 个 |
| Machete | `(512, 6144)` | 按 64 × 128 的块预打包 |
| ExLlama | `(512, 6144)` | 原地洗牌后的顺序 |
| Triton W4A16 | `(4096, 768)` | 同一输入位置、8 个相邻输出通道 |
| CPU WNA16 | `(384, 8192)` | 沿输出维打包，每 16 个输出通道一行 |

<aside class="notes" markdown="1">
原文 /low-bit-linear-layer-operators.html。
例子是 Llama 3 8B 的 `qkv_proj`：K = 4096，N = 6144，对称 4 bit，group_size 128。未量化约 50.3 MB，4 bit 约 12.6 MB。六行的 `qweight` 字节数相同，没有任何两个 kernel 的布局相同，连 zero point 的处理都各不相同。
布局、把 checkpoint 排成这个布局的重排函数、按这个布局读权重的 kernel，三者一起设计。运行中换 kernel 只有两条路：重新加载并重排，或同时存两份布局（Llama 3 8B 全部线性层 4 bit 一份约 3.5 GB）。
唯一的例外：ROCm 的 `RDNAHybridW4A16LinearKernel` 运行中按 token 数切换，靠的是两个 kernel 读同一份缓冲区。
</aside>

<!-- v -->

### 两类低比特线性层算什么

| 类别 | 权重怎么存 | 激活 | 最内层循环 |
|---|---|---|---|
| W4A16 | 4 bit 整数，每组一个 scale | bf16 / fp16，不量化 | `acc += x * ((u - z) * s)` |
| W8A8（int8） | int8，带 scale | int8，带 scale | 整数乘加，最后乘两个 scale |
| W8A8（FP8） | 8 bit 浮点，带 scale | 8 bit 浮点，带 scale | 8 bit 浮点乘加，最后乘两个 scale |

Table: W4A16 与 W8A8 的权重、激活和最内层循环

- 最小实现四步：解包、减偏置、乘 scale、矩阵乘
- 真实 kernel 把四步合进内层循环，解量化后的权重不落显存

<aside class="notes" markdown="1">
原文第二、三章。对称量化存 q + 8，类型 `uint4b8`；非对称多一个 zero point，类型 `uint4`。`group_size` 是沿输入维多少个权重共用一个 scale。W8A8 这个算子叫 scaled_mm。另有 MXFP4、NVFP4、MXFP8、MXFP6 四种按块带 scale 的浮点格式。
M、N、K 分别是 token 数、输出维、输入维。
int8 和 FP8 哪个更准看激活的分布（第三章第 5 节，K = 256、N = 64，整个张量一个 scale）：没有异常值时 int8 误差 0.0117、FP8 0.0383；前 2 个通道乘 50 之后 int8 变成 0.0502（23.14% 的激活被量化成 0），FP8 是 0.0258。
</aside>

<!-- v -->

### 同一份权重的两种打包布局

| | 布局 A：沿输入维打包 | 布局 B：沿输出维打包 |
|---|---|---|
| 张量形状 | `[K // 8, N]` | `[K, N // 8]` |
| 一个 int32 里的 8 个权重 | 同一输出通道，输入位置 k 到 k+7 | 同一输入位置，输出通道 n 到 n+7 |
| 读出后能直接算 | 一个输出通道的 8 项乘加 | 一个激活对 8 个输出通道的贡献 |
| v0.35.0 里谁用 | GPTQ checkpoint 的 `qweight` | Triton W4A16 重排后的 `qweight` |

**布局读错不报错、形状也对得上，只有结果是错的**

<aside class="notes" markdown="1">
原文第三章第 4 节。两种布局用各自的解包函数读，解出来的整数矩阵完全相同，前向结果逐位相同。一个 kernel 的内层循环按某一种布局写死：打包布局、重排函数、内层循环三者是一套。
AWQ checkpoint 也沿输出维打包，但位序不同。
</aside>

<!-- v -->

### 三个时间点：选、重排、调

| 时间点 | 发生什么 | 调到的方法 |
|---|---|---|
| ① 构造层时（权重还没读） | 只看形状、类型、group_size，选出 kernel 类 | `is_supported`、`can_implement` |
| ② 权重加载之后（每层一次） | 把层上的参数原地换成 kernel 的布局 | `process_weights_after_loading` |
| ③ 每次前向 | 直接转给构造时存下的 kernel 实例 | `apply_weights` |

**② 不可逆：之后 checkpoint 的布局不在显存里了**

<aside class="notes" markdown="1">
原文第六章第 1、2 节。`is_supported` 回答这台机器能不能跑，`can_implement(config)` 回答这一层能不能做，都是类方法，返回（能否，理由）。③ 里没有任何选择。
量化方法类（如 `AutoGPTQLinearMethod`）懂 checkpoint，把它归一成约定的布局并填配置；kernel 从约定的布局排成自己的。
调用点在 `layers/linear.py`（`create_weights`、`apply`）和 `model_loader/utils.py`（遍历所有带 `quant_method` 的模块）。
</aside>

<!-- v -->

### 什么时候选哪种：按硬件和格式

| 格式 | 硬件 | 选到 |
|---|---|---|
| W4A16（对称，bf16 激活，group 128） | H100 | Machete |
| 同上 | T4、A100、L4、B200 | Marlin |
| 同上 | AMD MI300 | Triton W4A16 |
| W4A8（FP8 激活） | H100 | CutlassW4A8 |
| FP8，按张量 scale，激活动态量化 | H100 | CUTLASS |
| NVFP4、MXFP4、MXFP8、MXFP6 | 没有专用 kernel 的 GPU | 模拟实现 |

<aside class="notes" markdown="1">
原文第五章。`kernels/linear/__init__.py` 里九张候选表共 110 个条目，按格式分、按平台列、按性能排，从前往后取第一个能用的。
依据：CutlassW4A8 要 FP8 激活；Machete 要求算力正好是 90，形状是 64 / 128 的倍数；T4、A100、L4 上前两个候选最低算力是 90；B200 上 Machete 不接。
新实现排在哪：只覆盖一代 GPU 或一种形状但更快的排前面；适用面广的排在专用的后面；纯解量化的兜底排最后。
</aside>

<!-- v -->

### 候选全被拒时：多数表直接报错

| 表 | 有必定成功的实现吗 | 全都做不了时 |
|---|---|---|
| mixed precision、int8、FP8 | 没有 | 抛 `ValueError`，每个候选一条理由 |
| NVFP4 | 有，模拟实现 | 退到模拟实现并打告警 |
| MXFP4、MXFP8、MXFP6 | CUDA、ROCm 上有 | 退到模拟实现 |

**W4A16 没有兜底：解量化再乘要读 4 倍的权重字节**

<aside class="notes" markdown="1">
原文第六章第 5、6 节。报错发生在构造模型时，权重还没开始读，服务没上线就能看到。
部署者能动的开关：`VLLM_DISABLED_KERNELS`（按类名删候选，解析只有一次 `split(",")`，带空格的那一项不生效也不报错）、`--linear-backend`（21 个取值，按后端过滤）。两个都只能删，不能排。
`desc_act: true` 的 GPTQ checkpoint 在读配置时就被拒绝。
</aside>

<!-- v -->

### 写一个新 kernel 要交五样

| 要交的 | 写在哪 |
|---|---|
| kernel 本身 | `csrc/quantization/`，或 Python 文件里的 Triton kernel，或外部包 |
| 重排函数 | kernel 旁边：约定的布局进，kernel 的布局出 |
| 包装类 | `kernels/linear/mixed_precision/`，继承 `MPLinearKernel` |
| 登记 | `kernels/linear/__init__.py`；树外用 `register_linear_kernel` |
| 测试 | `tests/kernels/quantization/` |

**`can_implement` 的每一条限制都返回一句人能读懂的理由**

<aside class="notes" markdown="1">
原文第六章第 8 节。包装类四个方法：`get_min_capability`、`can_implement`、`process_weights_after_loading`、`apply_weights`。全部候选被拒时，这些理由就是部署者看到的错误信息。
落地顺序：先定布局 → 用 PyTorch 写重排函数和解量化再矩阵乘的参考前向，在 CPU 上和 `F.linear` 对上 → 写 kernel 和 GPU 上的重排 → 写包装类 → 登记、定位置、补选择测试 → 在真实 checkpoint 上读层对象确认。
</aside>

<!-- v -->

### 测试分三类，再确认选中了谁

| 类别 | 测什么 | 和什么比 |
|---|---|---|
| 重排 | 重排函数的输出 | Python 写的参考重排，逐元素相等 |
| 矩阵乘 | kernel 的输出 | 激活 × 解量化后的权重，容忍度较宽 |
| 选择 | 给定配置和平台选到的类名 | 写死的期望类名 |

Table: 低比特线性层的三类测试

- 选中了谁在 DEBUG 日志里，每种 kernel 一行；逐层要读 `quant_method.kernel`
- 选择成功时，被跳过的候选的理由不记日志

<aside class="notes" markdown="1">
原文第七章。`tests/kernels/quantization/` 下 58 个文件。矩阵乘的参考是「激活 × 解量化后的权重」，不是未量化的权重；容忍度各测试不同，如 `test_marlin_gemm` 的平均相对误差小于 0.04，`test_triton_w4a16` 的 rtol 0.01、atol 0.01。
选择是逐层的，同一个模型里形状不同的层可能选到不同的 kernel；FP8 读 `quant_method.fp8_linear`。
</aside>

<!-- v -->

### 常见误区

- 「候选都做不了会退到一个慢实现」——mixed precision、int8、FP8 的表直接抛 `ValueError`
- 「权重读错布局会报错」——不报错，只是算出另一组权重
- 「`VLLM_DISABLED_KERNELS` 能调候选的顺序」——只能删，不能排
- 「运行中可以按 batch 换 kernel」——权重已重排；能换的前提是两个 kernel 读同一份缓冲区

---

## 04 · attention 后端与 KV cache

**布局、写入、读取、元数据两两有约定，要换一起换**

![同一块 KV cache 在各后端下的显存排列（2 个 KV head、每块 4 个 token 的小例子）](/img/in-post/attention-backends-and-kv-cache-operators-layouts.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /attention-backends-and-kv-cache-operators.html。
`self.attn(q, k, v)` 接到的只有本步新 token 的那几行，背后两个动作：先把本步的 K、V 写进 KV cache，再读出全部历史来算。vLLM 把「写 KV、读 KV、算 attention」这一组实现叫 attention 后端；v0.35.0 的登记表 `AttentionBackendEnum` 里有 54 个名字。
四样东西：一块形状约定好的显存、按 `slot_mapping` 写的函数、按 `block_table` 读并计算的 kernel、每步的元数据。
把 `FLASH_ATTN` 的读取 kernel 单独换成 `ROCM_ATTN` 的，它会按「K 一个平面、V 一个平面」去读一块「K、V 拼在一起」的显存，读到的全是错的。
</aside>

<!-- v -->

### 分页 KV cache：写按 slot，读按 block_table

![两个请求的 block_table、slot 号与一个 decode 步写入的位置（block_size = 4）](/img/in-post/attention-backends-and-kv-cache-operators-paging.svg){: style="max-height: 440px"}

**slot 号 = 块号 × `block_size` + 块内偏移**

<aside class="notes" markdown="1">
原文第二章第 4 节。A 的位置 6：6 // 4 = 1，查 A 行第 1 列得块 1，偏移 2，slot = 1 × 4 + 2 = 6；B 的位置 3：块 4、偏移 3，slot = 19。本步 `slot_mapping` = [6, 19]。
写的是本步的几个 token，按 token 给地址最直接；读的是一个请求的全部历史，按块给地址，kernel 才能一次搬一整块。块 0 留作空块。各层用同一张 `block_table` 和同一份 `slot_mapping`。
v0.35.0 的 `block_size` 默认 64。
</aside>

<!-- v -->

### 每步的公共元数据

| 字段 | 含义 | 例子里 decode 步的值 |
|---|---|---|
| `query_start_loc` | 前缀和：每个请求本步的 token 占哪几行 | [0, 1, 2] |
| `seq_lens` | 每个请求算完本步后的总长度 | [7, 4] |
| `block_table` | 每个请求一行，按顺序记它占的块号 | [[3, 1, 0], [4, 0, 0]] |
| `slot_mapping` | 本步每个新 token 一个 slot 号 | [6, 19] |
| `max_query_len`、`max_seq_len` | 上面两个数组里的最大值 | 1、7 |

<aside class="notes" markdown="1">
原文第二章第 5 节。vLLM 不把各请求补齐成矩形，而是让所有请求的 token 首尾相接排成一个张量，另用这几个小数组说明哪几行属于哪个请求。它们是 `CommonAttentionMetadata` 的成员（块表字段名是 `block_table_tensor`），由 model runner 每步填好，再交给各后端加工成自己的格式。
</aside>

<!-- v -->

### 统一约定：一个逻辑形状，六种物理布局

| 维 | 含义 | Llama 3 8B 默认配置 |
|---|---|---|
| B | 块 | 启动时按可用显存算出 |
| H | KV head | 8 |
| N | 块内的 token | 64 |
| C | 一个格子的内容：K 接 V | 512 字节，按 bf16 是 256 个数 |

**一个块在一层里占 8 × 64 × 512 = 262144 字节（256 KiB）**

<aside class="notes" markdown="1">
原文第四章第 1 节。v0.35.0 里整个模型所有层的 KV cache 是一块一维的字节缓冲区，每层拿到的是它上面的一个四维视图。加上层这一维共五个逻辑维 `[L, B, H, N, C]`，物理布局说的是这五维在显存里从外到内的顺序，六种之一，全模型统一。
后端通过 `customize_spec`、`supported_kv_cache_layouts`、`get_supported_kernel_block_sizes` 提要求。
</aside>

<!-- v -->

### 现有后端各怎么做

| 后端 | 写入 | 读取 | 元数据里多出来的 |
|---|---|---|---|
| `FLASH_ATTN` | `reshape_and_cache_flash` | 一个 kernel 管 prefill 和 decode | `scheduler_metadata` |
| `FLASHINFER` | 同上 | prefill、decode 两套 | 压缩行格式的块号表、提前 `plan` |
| `TRITON_ATTN` | Triton 版写入 | `unified_attention`（Triton） | 分段 softmax 的工作区 |
| `ROCM_ATTN` | `reshape_and_cache` 或 Triton 版 | prefill、decode 各一个 kernel | 无 |
| `FLEX_ATTENTION` | `reshape_and_cache_flash` | `flex_attention` | `BlockMask`、反查表 |
| MLA 类 | `concat_and_cache_mla` | `forward_mha` 与 `forward_mqa` | 各后端自己的规划结果 |

<aside class="notes" markdown="1">
原文第四章第 9 节的对比表，另有 `CPU_ATTN` 一行（每个 head 里 K 一段、V 一段，写入读取都是 C++）。表里没有两行完全一样。
`FLASH_ATTN`、`TRITON_ATTN`、`FLEX_ATTENTION` 把 K、V 拼在最后一维，所以能共用写入函数；`ROCM_ATTN` 把 K、V 拆成两个平面；MLA 只存一个潜向量（H = 1，C 是 `kv_c` 接 `k_pe`）。
`TRITON_ATTN` 不依赖任何 C++ 扩展，数据类型支持最全，怀疑默认后端算错时换它对照。
</aside>

<!-- v -->

### 怎么选：全部检查，取最靠前的

| H100 上的配置 | `FLASH_ATTN` | `FLASHINFER` | `TRITON_ATTN` | 选中 |
|---|---|---|---|---|
| Llama 3 8B，bf16，head 128 | 合格 | 合格 | 合格 | `FLASH_ATTN` |
| 同上，激活 float32 | dtype 不支持 | dtype 不支持 | 合格 | `TRITON_ATTN` |
| float32，head 16 | dtype 不支持 | head、dtype 不支持 | head 不支持 | `FLEX_ATTENTION` |

**一个都不合格，或指定的不合格，都是 `ValueError`，没有兜底**

<aside class="notes" markdown="1">
原文第五章。层构造时，平台给优先级表，每个后端的 `validate_configuration` 说行不行。全部检查而不是遇到第一个合格的就停，是为了报错和日志里能列出每一个被拒的后端和原因；导入失败也算一条不合格的原因。
第三行是 `test_attention_selector.py` 的 `test_fp32_fallback`：`TRITON_ATTN` 要求 head 维数不小于 32。
B200 上表的第一项是 `FLASHINFER`；MLA 模型在 9.x 上是 `FLASH_ATTN_MLA`，10.x 上是 `FLASHINFER_MLA`；AMD 上普通 attention 是 `ROCM_ATTN`；CPU 上是 `CPU_ATTN`。
</aside>

<!-- v -->

### 一个后端的三个类

| 类 | 实例有几个 | 管什么 |
|---|---|---|
| `AttentionBackend` 的子类 | 没有实例，只用类方法 | 声明能力，指出另外两个类，对 KV cache 形状提要求 |
| `AttentionMetadataBuilder` 的子类 | 每组配置相同的层一个 | 每步把公共元数据加工成本后端的元数据 |
| `AttentionImpl` 的子类 | 每个 attention 层一个 | 写 KV，算 attention |
| 元数据的数据类 | 每步每组一个 | builder 交给 impl 的东西 |

<aside class="notes" markdown="1">
原文第六章，基类在 `vllm/v1/attention/backend.py`。`AttentionBackend` 必须实现三个静态方法：`get_name()`（名字必须是 `AttentionBackendEnum` 里有的成员名）、`get_impl_cls()`、`get_builder_cls()`。
Llama 3 8B 的 32 层是一组，共用一个 builder 和每步的一份元数据。`AttentionImpl` 每层每步两次调用：`do_kv_cache_update` 和 `forward`，一步是 32 次写、32 次读。`Attention` 层用两个自定义算子和一个假依赖保证先写后读。
</aside>

<!-- v -->

### 时间线：启动一次，每步一轮

| 引擎启动（一次） | 每步（循环） |
|---|---|
| ① 构造模型：每层 `get_attn_backend`，建出 impl | ⑥ 调度：定本步请求，分配新块 |
| ② worker 上报每层的 spec 和接受的布局 | ⑦ 取块表行，算每个 token 的 slot |
| ③ EngineCore 定物理布局和块数 | ⑧ 填公共元数据，每组一次 `builder.build` |
| ④ 层分组建 builder，分配缓冲区并绑定视图 | ⑨ 元数据进前向上下文 |
| ⑤ 录 CUDA Graph | ⑩ 每层：`do_kv_cache_update`，再 `forward` |

<aside class="notes" markdown="1">
原文第六章第 7 节。① 在 ③ 之前：层和后端要先建出来，才报得出 spec 和能接受的布局，所以后端类的类方法不能依赖实例，也不能依赖 KV cache 已经存在。④ 里建 builder 在分配 KV cache 之前，builder 的 `__init__` 里不能读 `kv_cache`。
⑦ 的两个函数各是一个 Triton kernel，算 slot 的一行是 `slot_ids = block_numbers * kv_block_size + block_offsets`，补齐的位置写 −1。
</aside>

<!-- v -->

### CUDA Graph：后端声明能到哪一级

| 级别 | 含义 | 例 |
|---|---|---|
| `ALWAYS` | 任何 batch 都能整图重放 | `FLASH_ATTN`（第 3、4 版）、`TRITON_ATTN` |
| `UNIFORM_BATCH` | 各请求本步 token 数相同才能重放 | `FLASH_ATTN`（第 2 版） |
| `UNIFORM_SINGLE_TOKEN_DECODE` | 只有纯 decode 的 batch 能重放 | `CUTLASS_MLA` |
| `NEVER` | 不能整图重放 | 基类默认值、`CPU_ATTN` |

**全模型取所有组里最低的一级**

<aside class="notes" markdown="1">
原文第六章第 8 节。约束：每步变化的张量只能原地改写；补齐的行不能影响结果；看数据才能定的事放进 `build`。`FLASHINFER` 视硬件与配置落在 `UNIFORM_BATCH` 或 `UNIFORM_SINGLE_TOKEN_DECODE`。
用户要整图而最低级别不是 `ALWAYS` 时，降成 `FULL_AND_PIECEWISE` 或 `FULL_DECODE_ONLY`，并打一条 warning。
自己写后端时 `_cudagraph_support` 先设 `NEVER`，把 `forward` 里的分配和分支挪进 `build` 后逐级提高。
</aside>

<!-- v -->

### 测试与落地顺序

- 正确性：分页 KV cache（块号打乱）上的输出，和连续历史上的参考实现比
- 容忍度默认 `atol=1e-2`、`rtol=1e-2`；KV cache 是 FP8 时放宽
- 落地：先定 KV 的排法，能沿用「K、V 拼在最后一维」就沿用
- 再写 `do_kv_cache_update`、读取 kernel 与 `forward`：先过纯 decode，再过 prefill 和混合 batch
- 然后 builder、声明与登记，用 `--attention-backend` 指定着跑通
- 最后才处理 CUDA Graph、进优先级表、加量化
{: .fragments}

<aside class="notes" markdown="1">
原文第七章与小结。`tests/v1/attention/test_attention_backends.py`：参考结果在连续的 K、V 上用 `flex_attention` 加因果掩码算出；被测后端 `FLASH_ATTN`、`FLASHINFER`、`FLEX_ATTENTION`、`TRITON_ATTN`；FP8 的 KV cache 放宽到 atol 不小于 6e-2、rtol 不小于 1e-1。
什么时候要自己写一个后端：一块新硬件有自己的 attention kernel；一种新的 KV cache 存法；一种新的 attention 结构（像 MLA）。
</aside>

<!-- v -->

### 常见误区

- 「换 attention 后端只是换一个 kernel」——布局、写入、元数据和 CUDA Graph 支持程度一起换
- 「指定的后端不合格会退回默认」——抛 `ValueError`，没有兜底
- 「遇到第一个合格的后端就停」——全部检查后取最靠前的，为的是列全被拒的原因
- 「CUDA Graph 支持各层各算」——全模型取最低的一级

---

## 05 · MoE 层

**同时绑三样，决定拆成两次：构造时选专家实现，每步查分块参数**

| | 第一次决定 | 第二次决定 |
|---|---|---|
| 绑什么 | 专家权重的布局、跨卡通信方式 | 本步的 token 数 |
| 什么时候 | 构造时选；加载后转换权重、拼装 | 每步，专家实现的 `apply` 开头 |
| 候选在哪 | `fused_moe/oracle/` 的九个文件 | `fused_moe/configs/` 下 369 个调优 JSON |
| 选不到时 | 多数 oracle 抛 `NotImplementedError` | 用默认配置，打一条 warning |
| 结果存在哪 | 层上的 `quant_method.moe_kernel` | 不存 |

<aside class="notes" markdown="1">
原文 /moe-layer-operators.html。
MoE 把每层的 FFN 换成一组结构相同、权重不同的专家，每个 token 只进其中几个：Mixtral-8x7B 每层 8 个专家选 2 个，DeepSeek-V3 每层 256 个选 8 个。
引擎要做四件事：路由、分发、专家计算、合并。v0.35.0 的 `fused_moe/` 下 `router/` 有 18 个文件，`prepare_finalize/` 有 15 个，`experts/` 有 44 个。
每步的决定只能在不改变权重摆法和激活格式的范围内做。开了 CUDA Graph 时它们只在捕获时执行，M 是捕获尺寸。
</aside>

<!-- v -->

### 算什么：按专家排序，一个 kernel 做完

| 排序后的行 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| 专家 | e0 | e0 | e0 | e1 | e2 | e2 | e3 | e3 |
| token | t0 | t2 | t3 | t0 | t1 | t2 | t1 | t3 |

Table: 按专家排序后每一行属于谁

- 4 个 token、4 个专家、top-2：算 8 次 FFN，全算是 16 次
- 逐专家循环的 kernel 启动次数随专家数线性增长
- fused：把（token，专家）对按专家排序，一次启动里做一组形状不同的矩阵乘

<aside class="notes" markdown="1">
原文第二章。排好之后每个专家对应连续的一段行：e0 是第 0–2 行，e1 是第 3 行，e2 是第 4–5 行，e3 是第 6–7 行。这种「一次启动里做一组形状不同的矩阵乘」叫 grouped GEMM。
逐专家循环是参考实现的写法，vLLM 的测试就拿它当比较对象。块内矩阵乘的写法在《GPU Kernel 工程》的 Triton 与量化融合两篇。
</aside>

<!-- v -->

### 排序版比朴素版多三个索引数组

| 下标 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `flat_ids[r]`：展平下标 r 的专家 | 0 | 1 | 3 | 2 | 2 | 0 | 0 | 3 |
| `order[p]`：第 p 行来自哪个 r | 0 | 5 | 6 | 1 | 3 | 4 | 2 | 7 |
| `order[p] // 2`：取哪个 token 的输入 | 0 | 2 | 3 | 0 | 1 | 2 | 1 | 3 |
| `inv[r]`：r 排到了第几行 | 0 | 3 | 6 | 4 | 5 | 1 | 2 | 7 |

**`offsets = [0, 3, 4, 6, 8]`：每个专家行数的前缀和**

<aside class="notes" markdown="1">
原文第三章第 3 节。`order` 是按专家的稳定排序，`inv` 是 `order` 的逆排列；取输入用 `order // top_k`，还原用 `y_perm[inv]`。验算：展平下标 5（t2 选 e0）在 `order` 里排在第 1 位，所以 `inv[5] = 1`。
GPU 上每个专家的段还要补齐到块大小的整数倍，补位填 M × top_k。
</aside>

<!-- v -->

### 四段与两种接口

| 接口 | 专家段拿到什么 | 路由由谁做 | 代表 |
|---|---|---|---|
| Modular | `topk_weights`、`topk_ids` | vLLM 的 router | `TritonExperts`、`DeepGemmExperts`、`MarlinExperts` |
| Monolithic | `router_logits` | 专家 kernel 自己 | `TrtLlmBf16ExpertsMonolithic` |

Table: 专家段的两种接口

- 四段：路由、prepare、专家计算、finalize；prepare 和 finalize 由同一个类实现
- 两段必须同为 Modular 或同为 Monolithic，混搭抛 `ValueError`
- 分段之后，17 个 prepare/finalize 类和专家类各写各的：组合数从相乘变成相加

<aside class="notes" markdown="1">
原文第四章。Monolithic 接口留给把路由和专家计算做进同一个 kernel 的外部库。
如果不分段，「DeepEP low-latency + FP8 + DeepGEMM」和「单卡 + FP8 + DeepGEMM」是两个不同的整层实现，通信方式数乘以专家 kernel 数都要写一遍。
加权求和由谁做，通过 `TopKWeightAndReduce` 对象商定（NoOP、Contiguous、NaiveBatched、Delegate 四个实现）。
</aside>

<!-- v -->

### 激活格式：哪两段能拼在一起

| 值 | 形状 | 含义 |
|---|---|---|
| `Standard` | (token 数, K) | 一行一个 token，和输入的摆法相同 |
| `BatchedExperts` | (专家数, 每个专家的最大 token 数, K) | 每个专家一格 |
| `PaddedStandard` | (行数上限, K) | 行数是上限，无效行的 `topk_ids` 全是 −1 |

**专家声明的格式要包含 prepare 输出的格式**

<aside class="notes" markdown="1">
原文第四章第 3、9 节。两段能不能拼，由三样决定：接口同为 Modular 或 Monolithic；激活格式满足 `is_superset`；专家实现的 `_supports_parallel_config` 接受这种通信方式。前两条在 `make_moe_kernel` 和 `FusedMoEKernel` 构造时检查，第三条在选择时检查。
17 个 prepare/finalize 类里，输出 Standard 的 11 个，BatchedExperts 的 5 个，PaddedStandard 的 1 个（DeepEP v2）。
</aside>

<!-- v -->

### 现有的专家实现差在三处

| 专家类 | 排序结果怎样交给 kernel | 加载后权重的处理 |
|---|---|---|
| `TritonExperts` | 只交索引，kernel 按索引取行 | 不变 |
| `DeepGemmExperts` | 拷成按专家连续、对齐的缓冲 | `prepare_fp8_weights` |
| `CutlassExpertsFp8` | 拷成按专家连续的缓冲 | 不变 |
| `TrtLlmBf16ExpertsMonolithic` | kernel 内部完成，连路由一起 | 中间维补到 128 的倍数 |
| `MarlinExperts` | 只交索引 | `gptq_marlin_moe_repack` 重排 |
| `BatchedTritonExperts` | 不需要：输入已按专家分格 | 不变 |

<aside class="notes" markdown="1">
原文第五章的对照表。第三处差别是加权求和在专家段做（NoOP）还是交给 finalize（`BatchedTritonExperts` 是 Delegate）。
kernel 位置：`fused_moe.py`（Triton）、外部库 `deep_gemm`、`csrc/quantization/w8a8/cutlass/moe/`、外部库 `flashinfer`、`csrc/moe/marlin_moe_wna16/`、`fused_batched_moe.py`。
</aside>

<!-- v -->

### 第一次决定：跨卡通信方式筛掉候选

| 通信方式（`--all2all-backend`） | 这一层的激活格式 | 还能选的专家类 |
|---|---|---|
| 不用 all2all kernel、`allgather_reducescatter`、`deepep_high_throughput` 等 | Standard | 声明 `Standard` 或 `PaddedStandard` 的 |
| `deepep_v2` | PaddedStandard | 只有声明 `PaddedStandard` 的 |
| `deepep_low_latency`、`nixl_ep`、`mooncake_ep`、`alltoall_batched` | BatchedExperts | 只有各家的 batched 版 |

**选中之后才转换权重、拼 kernel，之后不能再换**

<aside class="notes" markdown="1">
原文第六章。`quant_method.__init__` 调对应量化格式的 `select_*_moe_backend`，按平台和配置排出候选，逐个 `try_backend`；每个专家类用 `is_supported_config` 的 14 项检查回答能不能做。
`_supports_parallel_config` 是第二道筛子：`CutlassExpertsFp8` 不接受 DeepEP high-throughput 和两种 FlashInfer NVLink；`TritonExperts` 和 `DeepGemmExperts` 全部接受。
手动指定用 `--moe-backend`，指定的后端不支持时报错，不退回自动选择。
</aside>

<!-- v -->

### 第二次决定：每步按 token 数查分块参数

- `TritonExperts.apply` 拿到本步 token 数 M，权重形状给出 E、N
- 先看 `override_config` 设的覆盖值
- 再看用户目录或 `configs/` 下有没有对应文件：有就取与本步 M 差得最少的键
- 都没有：`get_default_config` 按 M 分段的经验值，并打一条警告
- `BLOCK_SIZE_M` 交给 `moe_align_block_size`，整个字典作为 Triton kernel 的编译期常量
{: .fragments}

<aside class="notes" markdown="1">
原文第七章。入口是 `try_get_optimal_moe_config`；`VLLM_TUNED_CONFIG_FOLDER` 指向自己的调优文件。同样每步才定的还有要不要排序、DeepGEMM 还是 Triton（`TritonOrDeepGemmExperts`）。
没有本机 GPU 的调优文件不报错，只有告警 `Using default MoE config. Performance might be sub-optimal!`。
</aside>

<!-- v -->

### 加一种专家实现

- 写一个 `FusedMoEExpertsModular` 的子类
- 实现六个能力声明，加 `workspace_shapes`、`finalize_weight_and_reduce_impl`、`apply`
- 在对应 oracle 的枚举、`backend_to_kernel_cls`、候选表、名字映射里登记
- 先排在候选表末尾，用 `--moe-backend` 手动指定验证，有性能数据再往前挪
- 能力声明宁可少报，让 oracle 落到别的后端，也不要答应了做不对
{: .fragments}

<aside class="notes" markdown="1">
原文第八、九章。落地第一步：先用 PyTorch 原语把专家计算写成子类，声明 `Standard`、自己做加权求和，在组合测试里和 `torch_experts` 对上，再把 `apply` 里的计算换成自己的 kernel。
`test_modular_kernel_combinations.py` 把登记的 prepare/finalize 类和专家类两两配对，和逐专家循环的 `torch_experts` 比，bf16、FP8、INT8 的容忍度是 3e-2。
树外插件用 `Platform.get_moe_backends()`（v0.35.0 只有 FP8 的 oracle 接了）、`CustomOp.register_oot` 或 `PluggableLayer.register_oot`。确认线上选中了谁，看 DEBUG 日志或读 `quant_method.moe_kernel`。
</aside>

<!-- v -->

### 常见误区

- 「`--moe-backend` 指定的后端不支持时会退回自动选择」——报错
- 「新 GPU 没有调优文件会报错」——用默认配置，只打一条警告
- 「每步的决定可以换权重摆法」——只能在不改变权重摆法和激活格式的范围内做
- 「通信方式和专家 kernel 各自独立选」——通信方式经激活格式筛掉一批专家类

---

## 06 · all-reduce 与采样：每步才能定

**候选启动时建好、常驻，每次调用逐个问「这个输入接不接」**

| | all-reduce | 采样 |
|---|---|---|
| 判断依据 | 这次调用的张量：字节数、dtype、形状 | 这一批请求的采样参数 |
| 判断写在哪 | `CudaCommunicator.all_reduce` 里的一串 `if` | `Sampler.sample` 的 `fused_sampler_eligible` |
| 谁回答「接不接」 | 每个候选自己的 `should_*` | 调用方统一判断 |
| 启动时定的部分 | 每个候选的 `disabled` | `use_flashinfer`、`use_xpu_sampler` |
| 兜底 | pynccl，再到 `torch.distributed` | 过滤 + Gumbel |

<aside class="notes" markdown="1">
原文 /per-step-selected-operators-all-reduce-and-sampling.html。
all-reduce 的最优实现取决于消息大小，消息大小取决于这一步的 token 数；融合采样能不能用取决于这一批里有没有贪心、带 seed、要处理后 logprobs 的请求。这些启动时都不知道。
两级：启动时把「这台机器上永远不可能用」的候选排除掉，存成一个布尔值；每步在剩下的里面按输入选。判断只读元信息或 CPU 上的数组，不碰 GPU。
</aside>

<!-- v -->

### 一次 all-reduce 的消息多大

| 场景（Llama 3 8B，bf16） | token 数 | 一次 all-reduce 的消息 |
|---|---|---|
| 1 个请求 decode | 1 | 8 KiB |
| 64 个请求一起 decode | 64 | 512 KiB |
| 一步 prefill 8192 个 token | 8192 | 64 MiB |

**同一个进程里消息大小跨四个数量级，每步 65 次**

<aside class="notes" markdown="1">
原文第二章。张量并行下行并行线性层的输出是部分和：2 张卡、4 个数的手算里两张卡的部分和是 [1, 2] 和 [10, −1]，相加得 [11, 1]。消息大小和卡数无关，只和输出形状有关。
一层两次（`o_proj`、`down_proj`），32 层 64 次，加嵌入层一次，合计 65 次。8 KiB 的消息时间全花在固定开销上，64 MiB 的全花在搬数据上；固定开销小的实现和带宽利用高的实现不是同一个。
</aside>

<!-- v -->

### 现有的 all-reduce 实现

| 实现 | 数据通路 | 接的消息 | 默认 |
|---|---|---|---|
| vLLM custom all-reduce | 读对方显存 | 小于上限（默认 8 MiB） | 开 |
| PyTorch 对称内存 | 交换机多播，或两阶段读对方显存 | 不超过上限（4 到 128 MiB），只接 bf16 | 开 |
| FlashInfer | 多播，或读对方显存 | 不超过上限（0.5 到 64 MiB） | 开 |
| NCCL 对称内存 | NCCL 针对对称内存的 kernel | 4、8 卡时小段和大段 | 关 |
| pynccl | NCCL 的环、树 | 全接 | 开，垫底 |

<aside class="notes" markdown="1">
原文第四章。三类数据通路：直接读对方显存（固定开销最小，要 P2P）、交换机多播（大消息带宽高，要 NVSwitch）、NCCL（什么都接）。
`CudaCommunicator` 里有 8 个候选加一个 `torch.distributed` 兜底；表里没列的还有 FlashInfer PCIe IPC（默认关）、ROCm 上的 AITER custom all-reduce 和 QuickReduce。各自的范围是一张按 compute capability 和卡数查的上限表。
custom all-reduce 的硬件条件：单机，2 卡或多卡全互连，不超过 8 卡。
</aside>

<!-- v -->

### H100 上各消息大小落到哪个实现

| TP | FlashInfer | vLLM custom | PyTorch 对称内存 | pynccl |
|---|---|---|---|---|
| 2 | S ≤ 64 MiB | FlashInfer 不接时，S < 8 MiB | FlashInfer 不接时，S ≤ 64 MiB | 其余 |
| 4 | S ≤ 2 MiB | 2 MiB < S < 8 MiB | 8 MiB ≤ S ≤ 32 MiB | S > 32 MiB |
| 6 | 不支持 6 卡 | S < 512 KiB | 512 KiB ≤ S ≤ 64 MiB | S > 64 MiB |
| 8 | S ≤ 0.5 MiB | FlashInfer 不接时，S < 256 KiB | 0.5 MiB < S ≤ 64 MiB | S > 64 MiB |

**TP = 4：64 个请求 decode 走 FlashInfer，8192 token 的 prefill 走 pynccl**

<aside class="notes" markdown="1">
原文第五章第 4 节。场景：单机 H100，卡都接在 NVSwitch 上，默认开关，bf16，隐藏维 4096，不开编译。由 v0.35.0 源码里的上限推出，FlashInfer 一列是上界，实际接的范围可能更窄。
判断链的顺序：先问 FlashInfer 并记下答案 → NCCL 对称内存 → QuickReduce → FlashInfer PCIe IPC → FlashInfer → AITER custom → vLLM custom → PyTorch 对称内存 → pynccl → `torch.distributed.all_reduce`。链里没有 `else`：每个候选要么 `return`，要么掉到下一个。
日志里列的顺序和这条链不完全一样，排查时以代码为准。
</aside>

<!-- v -->

### 开编译时：all-reduce 与 RMSNorm 融成一个 kernel

- all-reduce 后面总是跟着 RMSNorm，融合由 `PassConfig.fuse_allreduce_rms` 控制
- CUDA 上打开的条件：TP > 1、装了 FlashInfer、compute capability 是 9.0 或 10.x
- ROCm 上：开了 AITER 且 TP > 1
- 批不变模式下恒为关：融合路径不是批不变的
- 只对 token 数不超过 `max_token_num` 的编译范围生效，范围之外仍走判断链

<aside class="notes" markdown="1">
原文第六章。O2 和 O3 下由 `enable_allreduce_rms_fusion` 算出，O0、O1 下恒为关。CUDA 上的 pass 是 `AllReduceFusionPass`，ROCm 上是 `RocmAiterAllReduceFusionPass`，都在 `vllm/compilation/passes/fusion/allreduce_rms_fusion.py`。
一个「每步才定」的东西在编译期按 token 数范围定下，一个范围一份图。
</aside>

<!-- v -->

### 采样的两条路

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：vLLM v0.35.0 一步采样的两条路与分叉点
flowchart LR
    LG["logits<br/>每个请求一行"] --> PRE["前处理（原地）<br/>bias、惩罚、temperature、min-p"] --> DEC{"这一批能走<br/>融合采样？"}
    DEC -- "是" --> FUS["融合采样<br/>过滤和抽样在一个 kernel 里"] --> OUT["每个请求<br/>一个 token 编号"]
    DEC -- "否" --> FIL["过滤<br/>apply_top_k_top_p"] --> GUM["Gumbel-max 抽样<br/>gumbel_sample"] --> OUT
```

**融合 kernel 的随机数不受每请求的 seed 控制**

<aside class="notes" markdown="1">
原文第十章第 1 节。融合采样是 `flashinfer_sample` 或 `xpu_sample`，随机数来自库自己或设备默认的发生器。分步采样的 Gumbel kernel 噪声由（seed，位置，token 编号）散列得到，所以能按请求复现、能和贪心混批；temperature 为 0 的行直接 argmax。
采样四步：temperature、top-k、top-p、抽样；Gumbel-max 不做 softmax 也能按概率抽。
</aside>

<!-- v -->

### 一批请求不走融合采样的四个条件

| 这一批的属性 | 为什么融合采样做不了 |
|---|---|
| 没有任何请求开 top-k 或 top-p | 没有东西可融合，Gumbel kernel 直接抽 |
| 有请求要处理后的 logprobs | 要的是过滤之后的 logits，融合 kernel 不产出 |
| 有请求的 temperature 是 0 | 融合 kernel 对每一行都随机抽 |
| 有请求显式带了 `seed` | 融合 kernel 的随机数不受每请求的 seed 控制 |

**四个条件任一成立，整批都走分步采样**

<aside class="notes" markdown="1">
原文第十章第 2、8 节。判断是 `Sampler.sample` 里的 `fused_sampler_eligible`，读的是 CPU 上的 NumPy 数组。FlashInfer 采样不可用的 CUDA 机器上，分步是 Triton 过滤 + Gumbel；CPU 上是 CPU 过滤 + `gumbel_sample_cpu`。
加一种融合采样 kernel 要改四处，kernel 的契约是统计等价：先过支撑集测试和健壮性测试，再过分布检验。
</aside>

<!-- v -->

### 每步才定的四项代价

- 每步多几次判断：都不碰 GPU，但排在每一步的 CPU 时间里
- 所有候选都要常驻：每个候选的缓冲区一直占着显存，启动时各自探测
- 结果可能随 batch 的组成而变：拼批对象不同，走的实现不同
- 测试矩阵变大：每个候选、候选之间的边界、混合批都要测

**批不变：all-reduce 一侧 `VLLM_BATCH_INVARIANT=1`，采样一侧带 `seed`**

<aside class="notes" markdown="1">
原文第十二章第 2 节。H100、TP = 4、默认开关下每个 rank：custom all-reduce 的数据缓冲区 16 MiB、`rank_data` 8 MiB；PyTorch 对称内存 32 MiB；FlashInfer 一个按 `max_token_num` 定大小的工作区。
同一个请求和不同的请求拼批，T 不同，all-reduce 走的实现不同，浮点加法顺序不同，隐藏状态的末位可能不同；和带 seed 的请求拼在一批就从融合采样换到分步采样，抽到的 token 可能不同（分布相同）。
</aside>

<!-- v -->

### 和 CUDA Graph、编译的配合

| 运行方式 | all-reduce 的选择什么时候做 | 做几次 |
|---|---|---|
| 不捕获、不编译（eager） | 每次调用 | 每步 65 次（Llama 3 8B） |
| CUDA Graph | 捕获每张图时 | 每个捕获大小、每个位置各一次 |
| 编译 + 融合 | 编译每个 token 数范围时 | 每个范围一次 |

**图和编译把「每步定」变成「每种形状定一次」**

<aside class="notes" markdown="1">
原文第十二章第 3 节。采样在图外，每步都判断。all-reduce 在 `forward` 里面：捕获时 Python 完整执行一遍，被选中的实现发起的 kernel 被录进图里，重放时判断链不再走。一张图对应一个固定的 T，所以捕获时的选择对每次重放都成立。
对 `should_*` 的约束：答案只能依赖捕获时就确定的东西（形状、dtype、卡数、拓扑）。
</aside>

<!-- v -->

### 常见误区

- 「all-reduce 用哪个实现启动时就定了」——启动时只排除不可能用的，每次调用按消息大小选
- 「带 seed 的请求也能走融合采样」——它所在的整批都走分步采样
- 「开了 CUDA Graph，判断链照样每步走」——只在捕获每张图时走一次
- 「没被选中的候选不占资源」——每个候选的缓冲区常驻

---

## 07 · 带反向的算子

**训练算子多三样：反向、留到反向的张量、能原样重放**

![RMSNorm 两种写法在四个数上建出的 autograd 图：节点、边与保存的张量](/img/in-post/operators-with-backward-autograd-graph.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /operators-with-backward.html。源码版本：PyTorch v2.14.0、Megatron-LM core_v0.18.0、Transformer Engine v2.18、torchtitan v0.3.0。
把《无状态小算子——RMSNorm、激活与 RoPE》里只有前向的 RMSNorm 改成能训练的算子，沿用 x = [1, 2, 3, 4]、weight = [1, 0.5, 1.7, 1]。
反向写得对不对，一个 `gradcheck` 就能查出来；后两样决定显存够不够用、重计算之后梯度还对不对，出了错程序不会报。
图：前向每调一次可求导的算子建一个节点，`next_functions` 是边，`_saved_*` 是保存的张量。原语写法建六个节点，多存一份和输入一样大的 `u = x * r`；反向公式里并不需要它。
</aside>

<!-- v -->

### 反向算什么：公式里的前向量决定保存什么

| 算子 | 反向要用的前向输入 | 要用的中间结果 | 不需要的 |
|---|---|---|---|
| RMSNorm | `x`、`weight` | `r`（也可以从 `x` 重算） | 输出 `y` |
| SwiGLU | `a`、`b` | $$\sigma(a)$$、$$\mathrm{silu}(a)$$（可从 `a` 重算） | 输出 `s` |

Table: 两个算子的反向各要用哪些前向的量

- 输入是损失对输出的梯度和前向留下的量，输出是损失对每个输入的梯度
- g = [1, 0, −1, 2] 时，对 `x` 的梯度是 [0.317679, −0.094938, −0.763159, 0.540419]
- 有限差分给出同样的数

<aside class="notes" markdown="1">
原文第二章。RMSNorm 对 `x` 的梯度有两项：直接的一条和经过 r 的一条，后一项是整行的一次规约。
为了反向，前向的输出会多一项：PyTorch 的 `_fused_rms_norm`、TE 的 `nvte_rmsnorm_fwd` 和本文的 custom_op 版都多返回每行的 r。
</aside>

<!-- v -->

### 写反向的五种方式

| 方式 | 保存什么 | 正确性由谁保证 |
|---|---|---|
| 什么都不写（原语自动求导） | 每个原语各存各的，常多出中间结果 | PyTorch |
| `derivatives.yaml` | 公式引用了什么就存什么 | PyTorch 的测试 |
| `torch.autograd.Function` | 作者定，可以换格式 | 作者 |
| `custom_op` 的 `register_autograd` | 作者定，只能从输入和输出里取 | 作者 |
| 前向反向各一个手写融合 kernel | 作者定 | 作者，kernel 也要自己测 |

<aside class="notes" markdown="1">
原文第四章。前两种是 PyTorch 自带算子的做法，后三种是自己写算子时的做法。`derivatives.yaml` 必须进 PyTorch 主仓库，构建时生成节点类；`register_autograd` 只接受函数式算子；手写融合 kernel 套在后两种里面，前向反向各一个 kernel。
「什么都不写」要求前向能用原语拼出来，前向反向的 kernel 数各等于原语个数。
</aside>

<!-- v -->

### RMSNorm 三个版本各保存什么

| 版本 | 节点数 | 不同的存储 | 字节数 |
|---|---|---|---|
| 原语版 | 8 | `x`、`w`、`r`、`u` | 1120 |
| Function 版 | 3 | `x`、`w`、`r` | 608 |
| custom_op 版 | 3 | `x`、`w`、`r` | 608 |

**差的 512 字节是 `u = x * r`，和输入一样大**

<aside class="notes" markdown="1">
原文第五章第 5 节。[8, 16] 的 float32 输入，按求导规则推出，不是运行输出；节点数含两个 `AccumulateGrad`。
换到 Llama 3 8B 的一层、8192 个 token（bf16）：`x` 是 64 MiB，原语版每个 RMSNorm 多存 64 MiB；每层两个、32 层，一共多 4 GiB。`r` 只有 16 KiB。
三个版本先在四个数上核对，再用 float64 的小形状跑 `gradcheck`。
</aside>

<!-- v -->

### SwiGLU 三种写法为反向保存多少

| 写法 | 保存的张量 | 一层 | 32 层 |
|---|---|---|---|
| 原语：torchtitan 的 `F.silu(w1(x)) * w3(x)` | `silu` 的输入，乘法的两个乘数 | 672 MiB | 21 GiB |
| Megatron-LM 的 `SwiGLUFunction` | 输入 `y`，bf16 | 448 MiB | 14 GiB |
| 同上，打开 `fp8_input_store` | `y` 的 FP8 副本 | 224 MiB | 7 GiB |

**峰值在前向刚结束、反向刚开始的那一刻**

<aside class="notes" markdown="1">
原文第六章第 2 节。Llama 3 8B，8192 个 token，不开重计算、不开编译，按求导规则和源码推出。FFN 中间维度 14336，一个 [8192, 14336] 的 bf16 张量是 224 MiB。
节点存的是对前向那块内存的引用加一个版本号，原地修改被保存的张量会在反向时报错，所以训练算子默认是函数式的。
torchtitan 的 `llama3_8b` 配置用 `SelectiveAC`，这一段实际保存的比第一行少。
</aside>

<!-- v -->

### 几种省法的账（SwiGLU 一层）

| 做法 | 这一段保存 | 多花的时间 | 别的代价 |
|---|---|---|---|
| 原语写法 | 672 MiB | 无 | 无 |
| 只存输入 | 448 MiB | 反向多算一次 sigmoid | 反向要自己写、自己测 |
| 只存输入，再转 FP8 | 224 MiB | 两次类型转换，各约 0.21 ms | 反向梯度带量化误差 |
| 只存输入，再卸载到 CPU | GPU 上 0 | 前向、反向各约 7.3 ms | 占主机内存，和重计算互斥 |
| 重算整个 MLP | 0 | 约 2.9 ms | 这一段必须能重放 |

<aside class="notes" markdown="1">
原文第六章第 6 节。时间都是按硬件峰值算的下限估计，不是实测：0.21 ms 是 672 MiB 除以 H100 的 3.35 TB/s；7.3 ms 是 448 MiB 除以 PCIe Gen5 x16 单向约 64 GB/s；2.9 ms 是两个线性层的浮点运算量除以 989 TFLOPS。
用它们排序够了：转 FP8 最便宜但动了数值，卸载最贵，重算居中但对算子有要求。转 FP8 反向时还临时多 448 MiB。
</aside>

<!-- v -->

### 重计算对段内算子的三条要求

| 要求 | 违反时会怎样 |
|---|---|
| 随机数从全局默认生成器取 | 两遍的随机数不同，梯度对应的是另一个网络 |
| 前向不能有只该发生一次的副作用 | 统计量被更新两次；两遍读到的状态不同 |
| 不原地修改这一段的输入 | 第二遍读到的输入已经不是第一遍的输入 |

**前两条违反时程序不报错，损失照样算得出，梯度是错的**

<aside class="notes" markdown="1">
原文第七章。重算把一段前向执行两遍，并且假定两遍给出同样的结果。`torch.utils.checkpoint` 默认只恢复 CPU 和当前设备的默认 RNG 状态，只比两遍张量的形状；算子自建的 `torch.Generator`、框架自管的命名状态不恢复。第三条有第六章的版本检查兜着。
Megatron-LM 为命名的 RNG 状态自己写了 `CheckpointFunction`，TE 为 FP8 的 scale 在重算前换回旧值。
</aside>

<!-- v -->

### 验收：三类检查各查一样东西

| 检查 | 查什么 | 不查什么 |
|---|---|---|
| `gradcheck` / `gradgradcheck` | 反向公式和前向在数学上对得上 | kernel 在 bf16 下的数值、登记是否合规 |
| `opcheck` | 登记是否合规，编译后的结果与梯度是否一致 | 公式本身对不对 |
| 数值比对 | 融合 kernel 的输出和参考实现在容忍度内一致 | 见 02 的测试一页 |

Table: 带反向的算子的三类检查

- 随机算子再加一项：同一个种子，开、关重计算各跑一次比梯度

<aside class="notes" markdown="1">
原文第八章。`gradcheck` 用 float64 的有限差分查公式，所以训练算子还要有一条 float64 的路径。`opcheck` 里和反向有关的两项是 `test_autograd_registration` 和 `test_aot_dispatch_dynamic`，样例输入要有需要梯度的。
落地顺序：先写原语版并手算核对 → 逐个原语列出保存什么，换成真实形状算字节数乘上层数 → 保存量或 kernel 数成问题、编译器又解决不了时写 `autograd.Function` 或 `custom_op` → `gradcheck`、`opcheck` → 需要时把 `backward` 换成融合 kernel → 有随机数或状态时开关重计算比梯度。
</aside>

<!-- v -->

### 同一个算子在推理与训练里各交什么

| 项目 | 推理算子 | 训练算子多交的 |
|---|---|---|
| 契约里的输出 | 只有 `y` | 可能多一个留给反向的输出，如 `r` |
| 保存 | 什么都不存 | 反向要用的张量从前向占到反向 |
| 原地修改 | 常把输出写回输入的内存 | 默认函数式 |
| 可重放 | 不需要 | 随机数可恢复，前向没有一次性副作用 |
| 数据类型 | 部署用的类型，如 bf16 | 还要一条 float64 的路径 |
| 谁决定用哪个实现 | 推理引擎的选择层 | 训练框架的后端与配置开关 |

<aside class="notes" markdown="1">
原文第八章第 5 节。训练侧换实现会改变保存量。Megatron-LM core_v0.18.0 里一个层算子有几种实现，由后端与配置开关选。
</aside>

<!-- v -->

### 常见误区

- 「`gradcheck` 过了就验收完了」——保存量和重放出错时程序不报
- 「原语拼出来的最省事也最省显存」——RMSNorm 的原语版多存一份和输入一样大的张量
- 「`torch.utils.checkpoint` 会恢复全部随机状态」——只恢复默认生成器
- 「存 FP8 只省显存」——反向的梯度带量化误差

---

## 08 · 融合优化器与有状态的 FP8

**跨步状态丢了不报错，验收必须有「存、读、再走一步」的对照**

| 问题 | 优化器状态（AdamW） | FP8 的 scale 与 amax 历史 |
|---|---|---|
| 多大 | 参数的 2 倍：Llama 3 8B 是 64.2 GB | 每个模块约 20 KiB |
| 存在哪 | 优化器对象的 `self.state[p]` | 模块的 `fp8_meta` 字典 |
| 谁更新、何时 | `step()`，每步一次，在反向之后 | 量化 kernel 写 amax；前向、反向结束时各更新一次 scale |
| 怎样进 checkpoint | `optimizer.state_dict()` | `get_extra_state()`，pickle 成 `uint8` 张量 |
| 丢了会怎样 | 不报错，$$m$$、$$v$$ 从 0 重新累积 | 不报错，scale 回到 1，第一步严重失真 |

<aside class="notes" markdown="1">
原文 /training-only-operators-fused-optimizers-and-stateful-fp8.html。用 Llama 3 8B（8,030,261,248 个参数）做账，源码对着 PyTorch v2.14.0、TE v2.18、Megatron-LM core_v0.18.0、torchtitan v0.3.0。
两类算子推理侧没有对应物，都带跨步的状态：这一步算出来的东西下一步还要用。状态的四个问题：存在哪里、谁在什么时候更新、怎样进 checkpoint、一段前向被重放时怎么办。
和 KV cache 的分界在「活多久」：KV cache 是可以重算出来的缓存，训练状态是算不回来的历史。写一个带跨步状态的新算子，对着这张表的行逐个回答，就是它的设计文档。
</aside>

<!-- v -->

### 优化器一步碰到的四份张量

| 内容 | 字节 / 参数 | 合计 |
|---|---|---|
| 参数 | 4 | 32.1 GB |
| 梯度 | 4 | 32.1 GB |
| `exp_avg`（$$m$$） | 4 | 32.1 GB |
| `exp_avg_sq`（$$v$$） | 4 | 32.1 GB |
| 优化器状态小计（$$m$$ + $$v$$ + `step`） | 8 | 64.2 GB |

**优化器的一步是作用在全部参数上的原地算子**

<aside class="notes" markdown="1">
原文第二章。Llama 3 8B 用 float32 的 AdamW。AdamW 每个元素读参数、梯度、m、v，写参数、m、v。状态是每个参数张量一份 `exp_avg`、`exp_avg_sq` 和一个 `step`（291 个标量），惰性创建。
它不在模型的前向里，每步训练的最后调用一次。
</aside>

<!-- v -->

### 三种实现算同一个公式

| 实现 | 算子调用次数 | kernel 启动（CUDA 12 构建） | 每个参数读写的字节 |
|---|---|---|---|
| for-loop | 2619 | 2328 | 80 |
| foreach | 9 | 约 3072 | 80 |
| fused | 2 | 384 | 28 |

**「融合成一个 kernel」不等于「启动一次」**

<aside class="notes" markdown="1">
原文第四章。Llama 3 8B 的 291 个参数张量，账面数字，按 v2.14.0 的装表规则推算，未在 GPU 上实测。for-loop 每个参数张量 9 次运算；foreach 用 `torch._foreach_*` 变成 9 次算子调用，但每个元素仍被读写 20 次；fused 是 `_foreach_add_` 加一次 `_fused_adamw_`，每个元素读写 7 次。
`_fused_adamw_` 按 65536 个元素一块、每次启动最多 320 块（CUDA 13 构建时 2240 块）分批：384 次或 55 次启动。
对这种大模型，foreach 的 kernel 启动次数不比 for-loop 少，省的是 Python 和 Dispatcher 的调用次数。一步合计访存：for-loop 与 foreach 642 GB，fused 225 GB；两个矩用 bf16 时 161 GB。
</aside>

<!-- v -->

### 默认不是 fused，框架各有选法

- PyTorch：`fused`、`foreach` 都不指定时，参数全在 CUDA 等设备上用 foreach，在 CPU 上用 for-loop
- fused 必须显式传；不支持对优化器求导和 TorchScript
- torchtitan：配置项默认 `"fused"`，另有把 $$m$$、$$v$$ 存成 bf16 的选项
- Megatron-LM：按 `import` 是否成功在 TE、Apex、PyTorch 之间回退
- 退到 PyTorch 时没有传 `fused`，走的是 foreach，并失去 precision-aware 选项

<aside class="notes" markdown="1">
原文第四章第 4、5 节与第五章。fused 配合 `GradScaler` 时把反缩放和 inf 检查并进 kernel（每参数 32 字节）。
TE 的 `FusedAdam`：步数每个参数组一个，m、v 的类型可选 float32、float16、bfloat16、uint8（表示 FP8），`master_weights=True` 时多存一份高精度参数副本；只支持 GPU，不支持 AMSGrad。
Megatron-LM 的回退只有一条 `warnings.warn`，看模块变量 `USING_PYTORCH_OPTIMIZER`。
</aside>

<!-- v -->

### 自己写一个融合优化器交四样

- kernel：逐元素融合，每个元素读写 7 次
- schema：张量列表上的原地算子，用 `Tensor(a!)[]` 标出会被写的列表
- `Optimizer` 子类：状态放在 `self.state[p]` 里，`step` 里调这个算子
- 测试：与单张量循环版逐步比对参数和状态，float64，至少走过两步
- 测试要覆盖「没有梯度的一步」和「存、读 checkpoint」

<aside class="notes" markdown="1">
原文第六章。CUDA 上 `_fused_adamw_` 经 `FusedAdamWKernel.cu`、`fused_adamw_impl.cu` 到 `fused_adam_utils.cuh` 的 `adam_math`。
PyTorch v2.14.0 的 `test/test_optim.py`：`test_foreach_matches_forloop`、`test_fused_matches_forloop`、`test_fused_does_not_step_if_foundinf`、`test_fused_mixed_precision_state_init`。
上多卡前登记 DTensor 的分片策略，在 profiler 的 `Optimizer.step#…` 区间里确认调用的是自己的算子。
</aside>

<!-- v -->

### delayed scaling：用历史的 amax 定这一步的 scale

| 定 scale 的办法 | scale | 0.5 | 1.9 | −3.0 |
|---|---|---|---|---|
| delayed，取历史最大（2.5） | 179.2 | 0.5022 | 1.8973 | **−2.5** |
| delayed，取最近一步（1.6） | 280 | 0.5 | **1.6** | **−1.6** |
| current，取本步（3.0） | 149.33 | 0.5022 | 1.9018 | −3.0 |

**挡不住第一次出现的尖峰，只能在下一步改正**

<aside class="notes" markdown="1">
原文第七章。前三步的 amax 是 2.0、2.5、1.6，scale = 448 / 2.5 = 179.2；第四步输入 [0.5, 1.9, −3.0]。整数舍入模拟，不是真实的 E4M3 间距：−3.0 × 179.2 = −537.6，截成 −448，除回得 −2.5，误差 17%。
current scaling 每个要量化的张量多读一遍，多卡时还要在前向中间归约 amax；delayed scaling 省掉这一遍读和插在前向中间的通信，换来跨步状态。这一步结束后 3.0 被记进历史，下一步 scale 变成 149.33。
</aside>

<!-- v -->

### TE 的 fp8_meta：状态的数据结构

| 张量 | 形状 | 含义 |
|---|---|---|
| `scaling_fwd.scale` | [3] | 输入、权重、输出各一个 scale，初值全 1 |
| `scaling_fwd.amax_history` | [1024, 3] | 三个量化点最近的 amax，初值全 0 |
| `scaling_bwd.scale` | [2] | 输出的梯度、输入的梯度各一个 |
| `scaling_bwd.amax_history` | [1024, 2] | 同上 |

**前向只读 scale、只写历史第 0 行；退出 autocast 时归约、更新、滚动**

<aside class="notes" markdown="1">
原文第九章，TE v2.18 的一个 `Linear` 模块，`amax_history_len` = 1024。这些张量被模块、量化器、全局缓冲三处同时引用，不复制。
这份状态经 `get_extra_state` pickle 成 `uint8` 张量进 checkpoint，键是 `<模块路径>._extra_state`：它在第一次前向时才创建，不能登记成 buffer。TE v2.18 默认拒绝加载这份 pickle，要设 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`；空的 `_extra_state` 被静默跳过。
</aside>

<!-- v -->

### 跨步状态带来三条约束

| 场景 | 要求 |
|---|---|
| 重计算 | 第二遍前向要换回第一遍之前的 scale 和历史，结束后恢复 |
| 多卡 | 默认把 amax 在组内取最大；关掉则每个 rank 都要存状态 |
| CUDA Graph | 状态在 GPU 上、地址不变；更新放在回放之外或录进图里 |

**推理侧的 scale 加载时定死，三条都不存在**

<aside class="notes" markdown="1">
原文第十章。Megatron-LM 因此在 FP8 时改用 TE 的 `checkpoint`。多卡归约是一步两次 all-reduce。
优化器在 CUDA Graph 下：步数要是 GPU 上的张量（`capturable=True`），否则回放时不会涨；TE `FusedAdam(capturable=True)` 把步数和学习率都变成 GPU 上的张量。
验收：存、读、再走一步，与不中断的一致；只恢复参数时应当不一致（确认测试真的测到了状态）；开、关重计算同一个种子比梯度；开归约时各 rank 的 scale 相等。
</aside>

<!-- v -->

### 常见误区

- 「`torch.optim.AdamW` 默认就是 fused」——默认是 foreach 或 for-loop，fused 要显式传
- 「foreach 一定省 kernel 启动」——大模型上不比 for-loop 少，省的是算子调用次数
- 「checkpoint 丢了优化器状态会报错」——不报错，恢复后的训练和不中断的不一样
- 「TE 的 FP8 状态是普通 buffer」——它第一次前向才创建，经 `get_extra_state` 进 checkpoint

---

## 09 · 算子的运行与排障

**先确认实际跑的是哪个实现，再按症状查**

| 症状 | 先看什么 | 修在哪一层 |
|---|---|---|
| 进程起不来 | 报错类型：导入、登记、装表、参数解析 | 交付，或实现的签名、配置 |
| 选错实现或悄悄回退 | DEBUG 日志、层对象、判断条件 | 配置，或实现的能力声明 |
| 数值对不上 | 确认实现后，用同一份输入和参考实现比 | kernel；确有理由才在契约里放宽容忍度 |
| 变慢 | 是不是回退、融合没发生、缓存键变了 | 多数在配置 |

<aside class="notes" markdown="1">
原文 /operator-runtime-and-troubleshooting.html。
例子仍是 `self.input_layernorm(hidden_states)`：Llama 3 8B 在 H100 上一步 decode，4 个请求，`[4, 4096]` 的 bf16。选 RMSNorm 是因为它在 v0.35.0 里经过的层最多。
落地顺序：带 `VLLM_LOGGING_LEVEL=DEBUG` 启动一次，存下启动日志 → 找到出问题的那类算子选中了谁 → 起不来的看报错类型，在运行的按数值、性能两类症状查 → 做隔离实验时一次只改一个开关，并用 profiler 核对实际启动的 kernel。
对照实验时固定输入，依次单关 CUDA Graph、切 eager，别用一个开关直接给故障归因。
</aside>

<!-- v -->

### 两种运行方式，选择发生在不同的时刻

| 什么时候 | 不开编译 | 开编译（默认） |
|---|---|---|
| worker 启动 | 定下候选顺序：`vllm_c, native` | 定下候选顺序：`native` |
| 决定用哪个实现 | 调用到这一行时，用真实张量检查候选 | 编译时，用 Fake 张量检查候选 |
| 执行请求 | 调用手写的 CUDA kernel | 执行 Inductor 生成的代码，不再选 |

**同一块 H100 上，两种方式默认跑的不是同一个 RMSNorm kernel**

<aside class="notes" markdown="1">
原文第二章，跟踪的是不带残差的那一次调用（其余 64 次带残差，用 `fused_add_rms_norm`）。默认开编译：优化级别 `-O2`，编译模式 `VLLM_COMPILE`、后端 Inductor；加 `--enforce-eager` 或 `-O0` 才不开。v0.35.0 在 CUDA 上给 44 个模型架构默认打开另一种 CUDA Graph 分段方式、把编译模式设成 `NONE`，它们走不开编译时的 `custom_ops` 和优先级表。
随编译开关变的五个默认值：`custom_ops`（`none` 对 `all`）、torch wrap（开对关）、`rms_norm` 的默认候选顺序、CUDA Graph（`FULL_AND_PIECEWISE` 对 `NONE`）、融合 pass 的开关（按部署算出，bf16 单卡全关）。
候选顺序这一层在 v0.35.0 里由已弃用的 vLLM IR 承担，排障时绕不开，但不是新算子该用的写法。
</aside>

<!-- v -->

### 一次 RMSNorm 调用上的四个选择点

| 选择点 | 按什么选 | 什么时候选 | 怎样确认 |
|---|---|---|---|
| ① `CustomOp.dispatch_forward` | 平台、`custom_ops` | 构造层时，一次 | 读实例的 `_forward_method` |
| ② 批不变开关 | `VLLM_BATCH_INVARIANT` | 每次调用 `forward_cuda` 时 | 看进程的环境变量 |
| ③ 实现的候选顺序 | 顺序，加实现接不接这组参数 | 不开编译每次调用，开编译时编译一次 | info 与 debug 日志 |
| ④ PyTorch Dispatcher | 张量身上的 DispatchKey | 每次调用 | 一个键只有一个函数，看 profiler |

<aside class="notes" markdown="1">
原文第三章第 1 节（不开编译，CUDA）。① 的日志是 debug 级的 `enabled custom ops: …`、`disabled custom ops: …`。③ 是 vLLM IR 的优先级表（已弃用，v0.35.0 里五个算子仍经过它）：info 日志 `Final IR op priority after setting platform defaults: …`，debug 日志 `Skipping provider …`、`Selected implementations: …`；`--ir-op-priority` 写了会告警。
RMSNorm 什么状态都不绑，所以它的选择可以放在每次调用里，也可以挪到编译时。
</aside>

<!-- v -->

### 各类算子怎样确认实际跑的是哪个实现

| 算子 | `VLLM_LOGGING_LEVEL=DEBUG` 才有的 | 逐层、逐次确认 |
|---|---|---|
| 低比特线性层 | `Using … for mixed-precision linear` | 读每层的 `quant_method.kernel` |
| attention 后端 | `Using … attention backend out of potential backends` | 打印模型，看 `backend=` |
| MoE 层 | `Using … MoE backend out of potential backends` | 读 `quant_method.moe_kernel` |
| all-reduce | 无；INFO 列出可用的候选 | 拿消息大小对照判断链，或看 profiler |
| 采样 | 无；INFO 有启动探测 | 看这一批有没有触发排除条件 |
| 融合 pass（开编译时） | `fusion pass matches: {…}` | `-cc.debug_dump_path` 看每个 pass 前后的图 |

**构造时选的读层对象，每步才选的对照判断条件，最后看 profiler**

<aside class="notes" markdown="1">
原文第八章第 1 节，日志原文出自 v0.35.0 的源码。线性层、attention、MoE 选中了谁的日志都是 debug 级，先带 DEBUG 重启一次。INFO 级别下 MoE 能看到 `Using configuration from <路径> for MoE layer.` 或告警 `Using default MoE config. Performance might be sub-optimal!`；attention 能看到 `Using <布局名> KV cache layout.`。
</aside>

<!-- v -->

### 融合 pass：补 Inductor 做不到的融合

![RMSNormQuantFusionPass 在 FX 图上的匹配与替换（示意）](/img/in-post/operator-implementation-routes-pattern-replace.svg){: style="max-height: 400px"}

- `vllm/compilation/passes/fusion/` 下 13 个文件、18 个 pass 类
- 对象是三类：不透明的手写算子、通信、引擎私有状态

<aside class="notes" markdown="1">
原文第五章。vLLM 在 `torch.compile` 流水线里插手三处：Dynamo 之后切图；AOTAutograd 之前跑一个 pre-grad pass；AOTAutograd 之后跑一串 post-grad pass（先融合，再 lowering）。
O2 默认配置下打开的融合 pass：bf16 Llama 3 8B 的 H100 单卡一个都不开；两卡张量并行、装了 FlashInfer 时开 `AllReduceFusionPass`；FP8 块量化权重的 H100 单卡开 `RMSNormQuantFusionPass` 和 `ActivationQuantFusionPass`；NVFP4 的 B200 单卡开 `ActivationQuantFusionPass`。
v0.35.0 里融合也开始直接写进模型代码，这种融合不看编译开关。
确认融合有没有生效（第五章第 6 节）：编译器生成的看 profiler 里 `triton_` 开头的 kernel；融合 pass 换的看 debug 日志 `fusion pass matches` 和各 pass 的 `Replaced N patterns`，命中编译缓存时没有；模型代码里写的看调用点查表查到了什么。
与编译器的接口（原文第四章）：编译器既要看得见原语（才能融合），又要一个能整体替换的节点（融合 pass 才能匹配）。换进图的是原语时 Inductor 能跨算子融合，换进手写 kernel 时融合在不透明调用处断开。编译时选实现只能看 Fake 张量的元数据（形状、类型），读不到数值。选择结果和实现源文件的哈希都进编译缓存键，缓存目录里的 `cache_key_factors.json` 记着全部因素。
</aside>

<!-- v -->

### 不透明算子的四项代价

![配置 ③ 在 Inductor 调度器里的节点与融合判定](/img/in-post/operator-implementation-routes-scheduler-extern.svg){: style="max-height: 400px"}

- 融合断开；要写 Fake 实现；原地修改要绕函数化；选择结果固化进编译产物

<aside class="notes" markdown="1">
原文第六章。Inductor 对非 Triton 的外部节点一律不融：外部调用前后的逐元素操作各自成为独立的 kernel，中间结果完整写回 HBM，按单次读写模型每元素多搬 4 字节、多一次启动。`CustomOp.maybe_compile` 的文档字符串提醒：不透明的 custom op 应该尽量拆开。
v0.35.0 里保持不透明的几类：attention、MoE 层、DeepSeek V4 的 mHC 前后处理、块量化的 FP8 激活量化。不透明是一个要算账的决定：单点快多少、断开了哪些融合、要不要再写一个融合 pass 接回去。
</aside>

<!-- v -->

### CUDA Graph 的切口也是融合的边界

![H100 默认的 51 个 CUDA Graph 捕获档位与 batch 的落点](/img/in-post/operator-implementation-routes-capture-sizes.svg){: style="max-height: 380px"}

- 默认 `FULL_AND_PIECEWISE`：纯 decode 回放完整的图，含 prefill 的分段回放
- 切口在 attention 处，切分在 Inductor 编译之前；超过 512 个 token 的 batch 不用图

<aside class="notes" markdown="1">
原文第七章。档位：1、2、4，8 到 248 每隔 8 一档，256 到上限每隔 16 一档，共 51 档；实际的 batch 向上填充到最近的档位（50 个请求填到 56，多算约 12%）。上限 512 是 H100 的默认值；数据中心 Blackwell 上平台给了另一组默认值。
切分在编译之前，所以 RoPE + KV 写入、attention + 量化的融合默认做不了；要做就得改成整图捕获或 Inductor graph partition。
手写 kernel 要进 CUDA Graph 的三个条件：不做主机同步；启动参数在捕获时固定；JIT 编译在捕获之前完成（启动时 `kernel_warmup` 预热）。
</aside>

<!-- v -->

### 进程起不来：按报错类型查

| 报错 | 原因 | 修在哪一层 |
|---|---|---|
| `ImportError` | `.so` 没装上，或和 PyTorch、CUDA 对不上 | 交付：重装匹配的 wheel 或重新构建 |
| `ValueError`：schema 不匹配 | 实现的函数签名与参考实现不是逐字相同 | 实现：把签名改回一致 |
| `AssertionError`：名字没登记 | 候选名拼错，或登记它的模块没导入 | 配置或交付 |
| `ValueError`：两处都写了 | 同一个算子的顺序写进了两个参数 | 配置：只留一处 |

<aside class="notes" markdown="1">
原文第八章第 3 节（v0.35.0）。第一行发生在 `vllm/platforms/cuda.py` 开头导入 `vllm._C_stable_libtorch`。后三行出自 v0.35.0 里仍在用的 vLLM IR：`Implementation for provider … has schema … which does not match native schema`、`All providers in priority must be registered implementations.`、`Op priority for … specified via both ir_op_priority and KernelConfig.ir_op_priority`。
低比特线性层、attention 后端候选全被拒的 `ValueError` 也发生在启动时，消息里有每个候选的理由。
</aside>

<!-- v -->

### 与算子有关的几种变慢

| 现象 | 原因 | 修在哪 |
|---|---|---|
| 不开编译，RMSNorm 明显变慢 | 回退到原语：1 个 kernel 变成 8 个 | 配置，或实现的能力声明 |
| 开编译，改用手写 kernel 后反而变慢 | 不透明，前后不能融合 | 配置：改回默认 |
| 指望的融合 pass 没有生效 | 开关没开、模式里的常量对不上、已在模型代码里融合 | 配置，或给模式补常量 |
| 每次启动都重新编译 | 编译缓存键变了 | 对比 `cache_key_factors.json` |
| `--enforce-eager` 后头几个请求特别慢 | JIT kernel 预热一起被关掉 | 改用 `-cc.mode=none -cc.cudagraph_mode=none` |

<aside class="notes" markdown="1">
原文第八章第 6 节，另有一种：带残差的调用经默认重载调用了原地实现，每次多两次 `clone()`，调用后不再使用原输入时改用 `maybe_inplace`。
kernel 本身的快慢是选实现路线时的账，在《算子的实现路线》。MoE 的调优配置没找到造成的变慢，看《MoE 层》的「每步的决定」和那条告警。
</aside>

<!-- v -->

### 常见误区

- 「INFO 日志里能看到每层选了哪个 kernel」——线性层、attention、MoE 的日志都是 debug 级
- 「开编译时把手写 kernel 排到前面更快」——它挡住融合，整体可能更慢
- 「`--enforce-eager` 只关编译」——连 CUDA Graph 和 JIT kernel 预热一起关
- 「切到参考实现后恢复正常，就是原 kernel 算错」——只说明问题与原路径有关，要用同一份输入离线再比

---

## 10 · 多实现的选择与回退

**评判选择层有四个条件，没有一套机制全部满足**

| 机制 | 有序候选，可覆盖 | 自声明能力 | 必定成功的兜底 | 可观测 |
|---|---|---|---|---|
| `CustomOp` | 没有候选表 | 只看有没有这个方法 | 有：`forward_native` | debug 级 |
| 低比特线性层 | 只能删或过滤 | 满足 | 多数表没有 | 成功时不留理由 |
| attention 后端 | 只能指定一个 | 满足，每项一条理由 | 没有 | debug 级，最完整 |
| MoE 专家实现 | 只能指定一个 | 满足 | 没有 | debug 级 |
| all-reduce | 只能开关 | 满足 | 满足 | 只有候选列表 |
| 采样 | 没有表 | 调用方判断 | 满足 | 只有启动探测 |

<aside class="notes" markdown="1">
原文 /multiple-implementations-selection-and-fallback.html，对照表在第四章第 5 节。
四个条件：有序候选（平台给默认、部署者可覆盖）、实现自己声明能力、表尾有一个必定成功的实现、选择结果可解释可观测。原文的对照表另有两行：已弃用的 vLLM IR 优先级表（满足得最多）和编译期的融合 pass（兜底是原图）。
有兜底的都是不绑布局的；绑互不兼容持久布局的三套都没有兜底。低比特线性层缺的可解释性成本很低就能补上：把 `failure_reasons` 在 debug 级别打出来。
IR 满足前三条仍被弃用：四个条件评的是选择层做得好不好，不评这里该不该有一层。上游改成每家硬件一份模型代码、融合写进模型之后，同一份代码里要选的东西少了（RFC #42770、PR #63371）。
</aside>

<!-- v -->

### 一次选择里的五个问题

| 问题 | `qkv_proj` 在 H100 上的答案 |
|---|---|
| 候选在哪登记，按什么排 | `_POSSIBLE_KERNELS`，每个平台一张按性能排好的列表 |
| 谁判断一个候选能不能做 | 候选自己：`is_supported`、`can_implement(config)` |
| 几个都能做时取谁 | 从前往后第一个通过的，后面的不再问 |
| 全都不能做怎么办 | 抛 `ValueError`，每个候选一条理由 |
| 怎么知道选了谁 | debug 日志每种 kernel 一行；逐层读 `quant_method.kernel` |

**`CutlassW4A8` 因激活不是 FP8 被拒，选中 Machete**

<aside class="notes" markdown="1">
原文第二章。Llama 3 8B GPTQ 4 bit、group size 128 的 `qkv_proj`（4096 × 6144），CUDA 上的候选有七个。Machete 能做：算力正好是 90，`uint4b8` 和 group size 128 都支持，4096 是 64 的倍数、6144 是 128 的倍数。
还藏着第六件事：时间。选择发生在构造层的时候，选中之后权重被重排成 Machete 的布局，别的 kernel 读不了。
</aside>

<!-- v -->

### 一次启动里各套机制何时做决定

| 什么时候 | 做哪些选择 |
|---|---|
| 导入与 worker 启动 | 按硬件分开的模型目录；all-reduce 逐个构造候选、探测硬件 |
| 构造模型 | `PluggableLayer`、`CustomOp`、线性层 kernel、attention 后端、MoE 专家实现 |
| 加载权重之后 | 线性层权重重排；MoE 专家权重转换并拼装 kernel |
| 编译（开编译时） | 融合 pass 按模式替换，每个 token 数范围一次 |
| 分配 KV cache、捕获 CUDA Graph | 布局和块大小按选中的后端定；图内的每步选择录进图里 |
| 每一步 | all-reduce 判断链、MoE 查分块参数、采样选融合或分步 |

<aside class="notes" markdown="1">
原文第三章第 1 节的时间线。前三格里的选择都只做一次；其中改写了数据布局的两项（线性层 kernel、MoE 专家实现）和决定 KV cache 布局的一项（attention 后端）必须落在这里；`CustomOp` 落在这里是因为早定省事，不是因为不能晚。
每往下走一格，前面的选择被固化得更深：重排过的权重、编译缓存、CUDA Graph 里录下的 kernel。改了靠前的选择，要么重新加载，要么让缓存失效、重新捕获。
</aside>

<!-- v -->

### 主表（一）：不绑的与绑持久布局的

| 机制 | 绑什么 | 什么时候定 | 结果存在哪、改写了什么 | 能否在运行中换 |
|---|---|---|---|---|
| `CustomOp` | 不绑 | 构造层时 | `_forward_method`；不改写数据 | 原理上能；机制只选一次 |
| vLLM IR 的优先级表（已弃用） | 不绑 | 装表在 worker 启动时；选择在编译时，不开编译则每次调用 | `IrOp._priority_impls`；不改写数据 | 能：不开编译时每次重选 |
| 低比特线性层的候选表 | 各 kernel 互不兼容的权重布局 | 构造层时选；加载后重排 | `quant_method.kernel`；改写权重 | 不能；候选内部共用权重的可以 |
| attention 后端 | 各后端互不兼容的 KV cache 布局与块大小；每步的元数据 | 构造 attention 层时 | `attn_backend` 与 `impl`；决定 KV cache 布局 | 不能：要重新分配 KV cache |
| MoE 层 | 各专家实现互不兼容的专家权重布局；跨卡通信方式 | 构造时选；加载后转换、拼装 | `quant_method.moe_kernel`；改写专家权重 | 不能；候选内部共用权重的可以 |

**改写了别的数据的选择，只能做一次**

<aside class="notes" markdown="1">
原文第三章第 2 节。主表十一行，每行选的是 kernel 或实现；这一页是前五行，下一页是后六行。单元格里的措辞照原文主表略作压缩。
低比特线性层的结果在 FP8 层上是 `quant_method.fp8_linear`；attention 的选择结果按配置缓存；MoE 层的 `moe_kernel` 里有 `fused_experts` 和 `prepare_finalize`。
「候选内部共用权重的可以」指 `RDNAHybridW4A16LinearKernel` 和 `TritonOrDeepGemmExperts`，见后面的一页。
`PluggableLayer`（换整个层的类）和按硬件分开的模型目录（换整个模型的实现）不选 kernel，不在主表里，原文第三章第 13 节单列。
</aside>

<!-- v -->

### 主表（二）：每步、编译时、训练侧

| 机制 | 绑什么 | 什么时候定 | 结果存在哪 | 能否在运行中换 |
|---|---|---|---|---|
| MoE 的分块参数 | 本步的 token 数 | 每步；回放 CUDA Graph 时每个捕获尺寸一次 | 不存 | 能：下一步重新查 |
| all-reduce | 本步消息的大小 | 启动时建候选；每次调用走判断链 | 不存 | 能：读写同一个普通张量 |
| 采样 | 本步这一批请求的采样参数 | 启动时探测；每步判断 | 不存 | 能：两条路读同一份 logits |
| 编译期的融合 pass | 图里相邻的算子模式 | 编译时，每个 token 数范围一次 | 编译出的图，进编译缓存 | 不换：改了开关就重新编译 |
| 优化器实现（PyTorch） | 不绑：三种实现读写同一份状态 | 构造优化器时传参 | `param_groups` 的 `foreach`、`fused` | 原理上能 |
| 优化器实现（Megatron-LM） | 不绑；按装了哪些库探测 | 导入 `megatron.core.optimizer` 时 | `Adam` 这个名字指向的类 | 进程内不换 |

**Megatron-LM 定在导入时，是因为依赖探测，不是绑了什么**

<aside class="notes" markdown="1">
原文第三章第 2、8–11 节。训练侧两行对着 PyTorch v2.14.0、Megatron-LM core_v0.18.0。PyTorch 的优化器都没传 `foreach=`、`fused=` 时，每次 `step` 判断一次，结果不变；Megatron-LM 用三级 `try` / `except ImportError` 在 Transformer Engine、Apex、PyTorch 之间回退，最后一个默认落到 foreach，每个参数一步读写的字节数从 28 变成 80。
all-reduce 回放 CUDA Graph 时也是每个捕获尺寸定一次（下下页）。「不存」的三行在 CUDA Graph 下有一个隐含的存放处：捕获时被选中的 kernel 录在图里，回放时不再判断。
显式要求而不满足时报错：`VLLM_USE_FLASHINFER_SAMPLER` 设为 1 而不可用抛 `RuntimeError`；`fused=True` 而不满足抛 `RuntimeError`。
</aside>

<!-- v -->

### 两个反例：共用一份布局，就能在运行中切换

| 类 | 持久布局 | 运行中在谁之间切换 |
|---|---|---|
| `RDNAHybridW4A16LinearKernel`（ROCm 的 W4A16） | 4 bit 权重只存一份：int8，[N, K/2] | 按激活行数：行数少的走 HIP 的 skinny GEMM，其余走 Triton |
| `TritonOrDeepGemmExperts`（块量化 FP8 的 MoE） | 专家权重只做一套加载后处理 | 每步按形状：DeepGEMM 或 Triton |

**看的是候选之间是否共用同一份持久布局，不是算子有没有持久布局**

<aside class="notes" markdown="1">
原文第三章第 1 节。行数少的上限是 5 行（gfx1151 上 8 行）。skinny kernel 直接读这份缓冲区，Triton kernel 用 `w_q.view(torch.int32)` 把同一块内存看成 [N, K/8]；`TritonOrDeepGemmExperts` 的 `apply` 把同一对 `w1`、`w2` 交给选中的专家实现。
两个类都把切换做在一个候选的内部：对选择层来说它们各是一个候选，构造时照常只选一次。Machete 和 Marlin 之间做不到这一点，要的是两种排法，想在运行中换就得存两份权重。
所以主表的「绑什么」一列写的是「各实现互不兼容的持久布局」。
</aside>

<!-- v -->

### 执行方式改写「每步定」

| 选择 | 不捕获、不编译 | 回放 CUDA Graph | 开编译且融合 pass 生效 |
|---|---|---|---|
| all-reduce 用哪个实现 | 每次调用走判断链 | 每个捕获尺寸定一次 | T ≤ `max_token_num` 的范围：编译时换成融合 kernel |
| MoE 的分块参数 | 每步查 | 每个捕获尺寸定一次 | 不受影响：`moe_forward` 不透明 |
| 采样走融合还是分步 | 每步判断 | 每步判断：采样不进图 | 每步判断 |

**时间点由「算子绑什么」和「执行图怎样捕获」共同决定**

<aside class="notes" markdown="1">
原文第三章第 12 节。CUDA Graph 只对落在捕获档位内的 batch 回放：H100 默认上限 512 个 token，一个 8192 token 的 prefill 不回放图，图内的两项对它仍然每步定。
捕获时的选择对这张图的每次回放都成立，所以 `should_*` 的答案只能依赖捕获时就确定的东西（形状、dtype、卡数、拓扑）。
`AllReduceFusionPass.is_applicable_for_range` 只有一行判断：`compile_range.end <= self.max_token_num`。H100、TP = 4、Llama 3 8B 上 `max_token_num` 是 256；更大的范围图里仍是 all-reduce 节点，运行时照旧走判断链。
绑本步属性的选择能提前，是因为捕获和编译把形状离散成了有限个档位或范围。
</aside>
<!-- v -->

### 回退：静默、告警还是报错

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 190}}}%%
%% 图：选择失败时该静默回退、告警回退还是报错
flowchart LR
    Q1{"部署者显式<br/>指定了这个实现吗"}
    Q2{"失败发生在每次调用<br/>随形状或参数变化吗"}
    Q3{"表尾有必定成功<br/>的兜底吗"}
    R1["报错"]
    R2["静默回退<br/>留下计数或 debug 日志"]
    R3["回退到兜底<br/>打 warning 并列出理由"]
    R4["报错<br/>附全部候选的理由"]
    Q1 -- "是" --> R1
    Q1 -- "否" --> Q2
    Q2 -- "是：正常工况" --> R2
    Q2 -- "否：启动时一次性决定" --> Q3
    Q3 -- "有" --> R3
    Q3 -- "没有" --> R4
```

**越细越频繁越该静默；越粗、越违背部署者意图越该报错**

<aside class="notes" markdown="1">
原文第五章第 5 节。例：CUDA 上指定的 attention 后端不合格抛 `ValueError`；all-reduce 的判断链和 `TritonOrDeepGemmExperts` 静默回退；NVFP4 选到模拟实现打 warning 并列出理由；`choose_mp_linear_kernel` 抛 `ValueError`。
每次调用的回退不能告警：decode 每一步都在发生，告警会淹没日志；它需要的是能事后统计。v0.35.0 的 `TritonOrDeepGemmExperts` 用 `debug_once`：能查到，但查不到比例。
`--linear-backend` 只做到一半：后端有 kernel 但做不了时报错，后端在这种格式里没有 kernel 时回退。
失败的三个时间点：导入与登记时（写代码的人的错，越早暴露越好）、启动时、每次调用。
</aside>

<!-- v -->

### 参考实现兜底的代价

![qkv_proj 一次 decode 调用的权重访存：原生 W4A16 kernel 与解量化再乘（H100，3.35 TB/s，条长按字节数成比例）](/img/in-post/multiple-implementations-selection-and-fallback-dequant-bytes.svg){: style="max-height: 300px"}

**多出一份写回再读出的 bf16 权重：访存约 8.8 倍**

<aside class="notes" markdown="1">
原文第五章第 4 节。`qkv_proj`（4096 × 6144）：原生 kernel 读 4 bit 权重加 scale 共 12.98 MB，带宽下限 3.9 µs；解量化再乘多写、多读一份 50.33 MB 的 bf16 权重，合计 113.64 MB，33.9 µs。
整个 Llama 3 8B 的线性层每个 decode 步的权重访存下限从约 1.07 ms 变成约 9.4 ms。所以 mixed precision 的表宁可在启动时报错。
兜底的另两项代价：显存或速度二选一（`VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD`）；掩盖首选实现的失效，所以兜底要配一条足够响的信号。
</aside>

<!-- v -->

### 算子拆多细

| 粒度 | vLLM v0.35.0 的例子 | 编译器看得见里面吗 | 回退 |
|---|---|---|---|
| 原语 | RMSNorm、RoPE、一次 GEMM | 参考实现是原语时看得见 | 表尾的参考实现 |
| 复合算子 | `fused_add_rms_norm`、`fused_qk_norm_rope` | 看不见，由 pass 替换或模型代码直接调 | 原图就是回退 |
| 整层算子 | MoE 层，经 `moe_forward` 调用 | 看不见 | 要专门写一条原语路径 |

**整层算子只在结构稳定且收益显著的地方做**

<aside class="notes" markdown="1">
原文第六章。原语和复合算子的回退最便宜，都不用专门写。MoE 层的路由、按专家重排、两次分组矩阵乘、加权合并在多个模型间结构一致，值得做成整层；代价是接口随模型变体膨胀（`FusedMoEFactory` 有 56 个参数）、编译器看不见内部、每个后端要实现整层，所以内部按段拆开。
粒度越粗，选择越集中，能力声明越长：RMSNorm 的能力声明是一两个条件，MoE 专家类的 `is_supported_config` 要依次检查十几项。
</aside>

<!-- v -->

### 判断一处选择是否越层：三个问题

- 部署者能不能不改代码就换掉它
- 选择结果能不能在日志里看到
- 加一个新实现要不要改调用方
- 越层的三种写法：写进共用的模型代码、kernel 的 launch 函数、环境变量
- 公共层（线性层 kernel、attention 后端、all-reduce）里这三个问题仍然该问

<aside class="notes" markdown="1">
原文第七章。对应的选择层写法：平台方法或 `register_oot`；每一代 kernel 登记为独立候选，算力上下限写在能力声明里；统一的后端参数（`--linear-backend`、`--moe-backend`、`--attention-backend`）；由 kernel 的 `process_weights_after_loading` 改写权重。
三个问题衡量的是一处选择放弃了什么，不直接等于好坏：上游给新模型选的方向（按硬件分开的模型目录、模型代码里直接分派）在这三个问题上答的都是「不能」，换来每家硬件的模型代码不经过任何间接层、可以单独优化。
</aside>

<!-- v -->

### 常见误区

- 「选择失败总会退到一个慢但能用的实现」——绑持久布局的三套都没有兜底
- 「权重重排过，运行中就换不了实现」——候选内部共用一份权重的能换
- 「回退都应该告警」——每次调用的回退告警会淹没日志，要的是计数
- 「部署者可以给候选重新排序」——多数机制只能指定一个，或只能删、开关候选
- 「满足的条件多，这个选择层就该留着」——四个条件不评这里该不该有一层

---

## 贯穿线：绑什么，就多交什么

| 算子 | 绑什么 | 在 RMSNorm 的基础上多交的 |
|---|---|---|
| 低比特线性层 | 权重的内存布局 | 读懂权重格式；加载后重排；声明能处理的格式和位宽 |
| attention 后端 | 跨步存在的 KV cache | KV cache 的形状；每步的写入和读取；元数据；CUDA Graph 约束 |
| MoE 层 | 专家权重布局、跨卡通信、本步 token 数 | 各段的接口；各段怎样拼装；按 GPU 型号调好的分块参数 |
| all-reduce、采样 | 本步的消息大小、请求参数 | 每个实现一个「这个输入我接不接」的判断 |
| 训练算子 | 为反向保存的张量 | 反向；保存哪些张量；重计算时能否原样重放 |

<aside class="notes" markdown="1">
《无状态小算子——RMSNorm、激活与 RoPE》第九章「别的算子多交什么」。RMSNorm 交的六样（契约、实现、选择、与编译器的接口、测试、交付）每个算子都要交；绑权重布局就得交重排权重的代码，绑 KV cache 就得把 cache 的形状一起定下来。
训练特有的两类再加一条：跨步状态要回答存在哪、谁更新、怎样进 checkpoint、重放时怎么办。
</aside>

---

## 贯穿线：选择发生的三个时间点

| 算子 | 什么时候定 | 运行中能换吗 | 没被选中的实现占资源吗 |
|---|---|---|---|
| RMSNorm、激活 | 构造层时 | 不换 | 不占 |
| 低比特线性层 | 构造层时选，加载后重排 | 不能：权重已排成它要的样子 | 不占 |
| attention 后端 | 构造 attention 层时 | 不能：KV cache 已按它分配 | 不占 |
| all-reduce | 每次调用（或每张图、每个编译范围） | 每次都可能换 | 占：缓冲区常驻 |
| 采样 | 每步 | 每步都可能换 | 几乎不占 |

<aside class="notes" markdown="1">
《每步动态选择的算子——all-reduce 与采样》第十二章第 4 节的对比表。MoE 层每步按 token 数查一次分块参数，属于同一类「每步才定」；它的专家实现在构造时定。
定得越早，结果固化得越深（重排过的权重、按后端分配的 KV cache、编译缓存、CUDA Graph）；定得越晚，代价换成每步的判断、常驻的候选和随拼批而变的结果。
</aside>

---

## 贯穿线：每一类算子同一个骨架

- 算什么：公式，加一个能手算的小例子
- 自己实现一个最小的：CPU 上用 PyTorch 能跑，验证的是算得对
- 现有几种实现各是怎么做的：读真实源码，看数据布局
- 什么时候选哪种：一张按硬件、格式、形状的判断表
- 接进引擎：要实现哪些接口、怎么登记、怎么被选中、选不到会怎样
- 测试与验收：和谁比、容忍度多大、怎么确认真的被选中了
{: .fragments}

<aside class="notes" markdown="1">
总纲「系列的整体主线」与「贯穿全系列的实践线」。没有 NVIDIA 显卡也能做完全部练习；性能数字只引用上游 PR 和基准里有出处的；Marlin、FlashAttention、FlashInfer 等真实实现通过读源码讲清做法和数据布局，内层循环指向《GPU Kernel 工程》的对应篇。
拿到一类新算子，按这六块逐项回答，就是它的开发计划。
</aside>

---

## 常见误区（一）

- 「算子 = kernel」——kernel 只是契约、实现、选择、编译器接口、测试、交付里的一步
- 「手写 kernel 总是更快」——开编译时它挡住前后的融合
- 「低比特线性层选不到会退到慢实现」——多数候选表直接抛 `ValueError`
- 「换 attention 后端只是换一个 kernel」——KV cache 的布局、写入、元数据一起换
- 「MoE 的通信方式和专家 kernel 各自独立选」——通信方式经激活格式筛掉一批专家类
{: .fragments}

---

## 常见误区（二）

- 「all-reduce 用哪个实现启动时就定了」——每次调用按消息大小选
- 「`gradcheck` 过了，训练算子就验收完了」——保存量和重放出错时程序不报
- 「优化器状态丢了会报错」——不报错，只是和不中断的训练不一样
- 「回退都应该告警」——每次调用的回退要的是计数，不是告警
- 「INFO 日志里能看到每层选了哪个 kernel」——多数选择结果在 debug 级或层对象上
{: .fragments}

---

## 各篇的一个核对点

| 篇 | 数字或线索 | 篇 | 数字或线索 |
|---|---|---|---|
| 01 | 87 B → 7 B；挡住融合 11 B；七种技术栈 | 06 | 每步 65 次；8 KiB 到 64 MiB |
| 02 | bf16：atol 1e-3、rtol 1.6e-2；差一格；8 个 kernel 对 1 个 | 07 | 672 / 448 / 224 MiB |
| 03 | 九张表 110 个条目；`qweight` 约 12.6 MB | 08 | 状态 64.2 GB；80 B 对 28 B |
| 04 | 54 个后端名；一页 256 KiB | 09 | 18 个 pass 类；51 档，上限 512 |
| 05 | 369 个 JSON；14 项检查；17 个类 | 10 | 主表十一行；约 8.8 倍 |

<aside class="notes" markdown="1">
各篇小结里的数字，都对着 vLLM v0.35.0（训练侧 PyTorch v2.14.0、TE v2.18、Megatron-LM core_v0.18.0、torchtitan v0.3.0）。02：bf16 在 1.86 附近允许上下各 3 格。09：CUDA 上 44 个模型架构默认不开编译。05：17 个 prepare/finalize 类。08：fused 一步 384 次（CUDA 12 构建）或 55 次（CUDA 13 构建）kernel 启动，账面数字。
</aside>

---

## 回顾：读完能做的三件事

> 读者读完能够实现训练和推理引擎中的任何一类算子，包括低比特线性层算子，某个 attention 后端等。而且读者能够知道有哪些实现方式，知道什么时候该选择哪一种实现方式。

- 给 vLLM 加一种新的低比特线性层 kernel
- 给一块新硬件写一个 attention 后端
- 给 MoE 层加一种专家计算的实现
- 把一个推理用的融合算子改成能训练的
- 在一个算子的几种实现方式之间做选择，并说得出理由

<aside class="notes" markdown="1">
总纲「最终目标」。每一项对应的篇：03、04、05、07 与 08、01 与 10。各篇小结里的「落地顺序」就是这项任务的步骤，共同点是先用 PyTorch 在 CPU 上写出参考实现并对上，再写 kernel 和能力声明，最后在真实模型上确认选中的是它。
出了问题按《算子的运行与排障》的顺序查：先确认实际跑的是哪个实现。
</aside>

---

## 下一步

- **往上**：《算子工程：从一个 kernel 到算子库生态》——几百个算子怎样分层、放在哪个库、怎样保持数值一致和性能不退
- **往下**：[《GPU Kernel 工程》](/gpu-kernel-engineering.html)——kernel 的内层循环：GEMM、Tensor Core、FlashAttention、量化与融合
- **前置**：[《PyTorch 深度实践》](/deep-dive-into-pytorch.html)——Dispatcher、自定义算子、autograd
- **往旁**：[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)——一个请求怎样穿过 vLLM，KV cache 与调度
- [《系列总结与通关自测》](/operator-development-series-recap-and-self-test.html)

<aside class="notes" markdown="1">
本系列在 AI-Infra 学习地图的引擎层，排在《GPU Kernel 工程》和《大模型推理系统揭秘》之后；《算子工程》以本系列为前置。
配套练习在 `ai-learning-labs` 仓库的 `operator-development/` 下，各篇一个目录，只依赖 PyTorch，在笔记本的 CPU 上就能跑。
</aside>
