---
layout: slides
title: "算子开发：从一个 kernel 到接进训练与推理引擎"
subtitle: "系列精华 · 正文每篇一组：算子绑什么、多交什么、有哪几种实现、什么时候选哪种、怎样接进引擎"
permalink: /slides/operator-development.html
series: operator-development
date: 2026-09-16 23:30:00 +0800
author: arganzheng
description: "《算子开发》系列的分享用幻灯片：实现路线、无状态小算子、低比特线性层、LoRA、attention 后端与 KV cache、线性注意力与 SSM、MoE 层、通信算子、采样算子、带反向的算子、融合优化器、FP8 训练算子、运行与排障、多实现的选择与回退。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> **算子绑了什么**，决定 kernel 之外要多交什么，也决定「用哪个实现」最早、最晚什么时候定。

| 算子 | 它的实现绑了什么 | 篇 |
|---|---|---|
| RMSNorm、激活、RoPE | 不绑任何状态 | 02 |
| 低比特线性层、LoRA | 权重布局；LoRA 再加每步的「行 → 槽位」编号表 | 03、04 |
| attention、线性注意力与 SSM | 跨步的 KV cache；定长、原地改写的递推状态 | 05、06 |
| MoE 层 | 专家权重布局、跨卡通信方式、本步的 token 数 | 07、08 |
| all-reduce、采样 | 本步的消息大小、本步各请求的采样参数 | 09、10 |
| 训练算子 | 为反向保存的张量；优化器与 FP8 的跨步状态 | 11–13 |

<aside class="notes" markdown="1">
总纲：/operator-development-from-kernel-to-engine.html，「锚点：一步 decode 里碰到的算子」与「这些算子为什么不能用同一套办法接」。
读者：要自己实现算子的工程师。读完能做三件事：拿到任何一类算子的需求，知道要写哪些东西、各写在哪里，并把它接进引擎；说得出这类算子现有的几种实现各是怎么做的；知道什么情况下选哪一种。
锚点是 Llama 3 8B 的一步 decode：RMSNorm、`qkv_proj`、RoPE、attention、`o_proj`、RMSNorm、`gate_up_proj`、SiluAndMul、`down_proj`，在模型代码里各是一行调用（残差加法融合在两个 RMSNorm 里），差别在实现绑了什么。训练时同样是这些算子，每个都要再配一个反向，另外多出优化器和带跨步状态的 FP8 线性层。
《GPU Kernel 工程》讲 kernel 的内层循环，本系列讲 kernel 之外的那些工作。基线：vLLM v0.35.0；训练侧 PyTorch v2.14.0、Megatron-LM core_v0.18.0、Transformer Engine v2.18、torchtitan v0.3.0。vLLM IR（`vllm/ir/`）在 v0.35.0 里仍在使用，上游已在 PR #63371 标为弃用；本系列只讲它的思想。
</aside>

---

## 主线：绑的东西从少到多

| 部分 | 篇 | 绑什么 |
|---|---|---|
| 实现路线与无状态小算子 | 01 实现路线 · 02 无状态小算子 | 不绑 |
| 绑布局或请求的线性层 | 03 低比特线性层 · 04 LoRA | 权重布局；每个请求的 adapter |
| 绑跨步状态的序列算子 | 05 attention 后端 · 06 线性注意力与 SSM | 随序列增长的 KV cache；定长递推状态 |
| 整层算子 | 07 MoE 层（上）· 08 MoE 层（下） | 专家权重布局、通信方式、本步 token 数 |
| 每步才定的算子 | 09 通信算子 · 10 采样算子 | 本次消息大小；这一批的采样参数 |
| 训练侧 | 11 带反向 · 12 融合优化器 · 13 FP8 训练 | 为反向保存的张量；优化器状态；scale |
| 运行、排障与选择 | 14 运行与排障 · 15 选择与回退 | 横向：各类都见过之后 |

Table: 本系列主线：先讲实现路线，再按算子绑的东西由少到多分篇，最后讲排障与选择

<aside class="notes" markdown="1">
总纲「系列的整体主线」。01 讲三条实现路线和三种融合办法，后面各篇讲「现有几种实现」时都用这些名字；02 起每篇同一个骨架：算什么（公式加一个能手算的小例子）→ 自己实现一个最小的（CPU 上能跑；03 到 06 和 11 再用 Triton 写一个只抓这类算子 GPU 难点的最小 kernel，和 CPU 参考对拍）→ 现有几种实现各是怎么做的 → 什么时候选哪种 → 接进引擎要实现哪些接口、怎么被选中 → 测试与验收。拿到一类新算子，按这六块逐项回答，就是它的开发计划。
分组之间的过渡：同样的步骤，多绑一样东西（权重布局 → 槽位与编号表 → KV cache → 定长递推状态）；再到几样都绑的整层算子和每步才能定的算子；再多一个反向和跨步的状态；最后各类都有多个实现，讲选完怎么查、多个实现怎么选。排障与横向比较放最后，要等读者把每一类都见过。
没有 NVIDIA 显卡也能做完全部练习；性能数字只引用上游源码注释、PR 和基准里有出处的；真实实现通过读源码讲做法和数据布局，内层循环指向《GPU Kernel 工程》。
</aside>

---

## 01 · 算子的实现路线

**先定 kernel 从哪来，再定怎样和前后融合**

![三条实现路线与融合办法的组合：加残差、RMSNorm、量化三步的 kernel 数与读写量](/img/in-post/operator-implementation-routes-routes-grid.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /operator-implementation-routes.html，图在第六章第 1 节。
两个问题（第二章第 1 节）：kernel 从哪来，三条路线（原语组合、直接手写、调外部库）；怎样和前后融合，三种办法（编译器自动融合、图上按模式替换、在模型代码里直接调融合算子）。编译器自动融合不算实现路线：交出的还是那份原语代码，开不开编译是部署时的开关。「图上按模式替换」自己不产出 kernel。
例子是「加残差、RMSNorm、静态 FP8 量化」三步（第二章第 2 节）：玩具那一行用原语（融合或不融合）和手写 kernel（两个或一个融合 kernel）各走一遍，FP8 结果都是 [88, 88, 448, 352]。CPU eager 追踪到 16 次 ATen 调用，逐步物化每元素 87 字节，融成一个 kernel 是 7 字节；约 1.1 FLOP/B，远小于 H100 的约 20 FLOP/B，这段带宽受限，融合比单点快重要（第二章第 3 节、第三章第 1 节）。
同一张图里 RMSNorm 由 Inductor 生成、没量化的矩阵乘由 cuBLAS 做、attention 调 FlashAttention 或 FlashInfer，三者共存。把整个模型导出给 TensorRT、ONNX Runtime 是整图级的另一类，vLLM 不走（第六章第 3 节）。
</aside>

<!-- v -->

### 几种组合的对比

| 组合 | kernel 由谁写 | 怎样和前后融合 | T = 64 的估算读写量 |
|---|---|---|---|
| 原语组合，不融合 | 不另写，调已有原语 | eager 逐个执行 | 16 次 ATen 调用，21.75 MiB |
| 原语组合 + 编译器自动融合 | Inductor 生成 Triton | 范围由编译器定 | 1 个 kernel，1.75 MiB |
| 直接手写 + 图上按模式替换 | 人写，pass 换进图 | 只融模式里写明的几步 | 1 个，1.75 MiB |
| 直接手写，不融合 | 自己写 | 对编译器不透明 | 2 个，2.75 MiB |
| 调外部库 | 库的维护者 | 库有融合版时，由 pass 或模型代码接入 | 看库里有什么 |

**kernel 有三个来源，融合有三种办法**

<aside class="notes" markdown="1">
原文第六章第 1 节。字节数按主体张量每次读写只计一遍，是数据搬运模型，不是实测。
图上按模式替换的例子：`RMSNormQuantFusionPass` 把子图换成 `_C.fused_add_rms_norm_static_fp8_quant`。调外部库的例子：ROCm 上 AITER 的加残差与 RMSNorm；Blackwell 上 FlashInfer 的 `add_rmsnorm_fp4quant`。
直接手写交的是 kernel、Python 入口、对拍测试，每块硬件、每种组合各一份。调外部库交的是封装、版本钉和能力声明（第二章第 5 节）；换来不用随硬件换代写 kernel，锁定的是库的布局约定、版本和功能边界。
融合的第三种办法不依赖编译：v0.35.0 的 `LlamaMLP.forward` 在模型代码里直接调「激活 + 量化」的融合 kernel。
</aside>

<!-- v -->

### 延迟展开：先让融合 pass 认节点，再展开成原语

![fused_add_rms_norm 节点从 AOTAutograd 之后到 Inductor 的变化：整节点保留、融合 pass 认领、没认领的展开](/img/in-post/operator-implementation-routes-deferred-lowering.svg){: style="max-height: 440px"}

**拆不拆看注册方式，不看函数体里写了什么**

<aside class="notes" markdown="1">
原文第三章第 2 节。`fused_add_rms_norm` 注册在 `CompositeExplicitAutograd` 键上，AOTAutograd 只拆 `CompositeImplicitAutograd` 键上的算子，所以它留成一个整节点。融合 pass 先按整节点匹配，匹配不上的由 `VllmIRLoweringPass` 展开：选中 `native` 时变成原语，再由 Inductor 和量化一起融合；选中 `vllm_c` 时是一次外部调用。
</aside>

<!-- v -->

### 同一行数据，几种技术栈怎样分给线程

![一行 32 个元素分给线程的四种写法：CUDA C++ 轮流认领、CuTe DSL 用布局描述、Triton 整行一个张量、Helion 按块循环](/img/in-post/operator-implementation-routes-row-to-threads.svg){: style="max-height: 400px"}

**写 RMSNorm 要做同一批决定，差别在由人做还是由编译器做**

<aside class="notes" markdown="1">
原文第四章第 2 到 8 节，五份 vLLM v0.35.0 的真实源码。六个决定：一行交给谁、行内元素怎么分、一次读写多宽、部分和怎么合并、系数怎么交回、怎么编译启动。CUDA C++ 和 CuTe DSL 写到线程一级；Triton、TileLang 按块写；Helion 只写 PyTorch 操作和切块，先生成 Triton 源码。CUTLASS 用来拼矩阵乘，不用来写 RMSNorm。
</aside>

<!-- v -->

### 七种手写技术栈：人决定多少、锁定什么

![七种手写技术栈：人决定多少、锁定什么、何时编译](/img/in-post/operator-implementation-routes-stack-spectrum.svg){: style="max-height: 440px"}

**每多一种技术栈，多一套构建或预热、测试、调优配置和人**

<aside class="notes" markdown="1">
原文第四章第 1、10、11、12 节。vLLM v0.35.0 在 GPU 上用到七种：CUDA C++（`csrc/` 下 145 个 `.cu`）、CUTLASS / CuTe、CuTe DSL、FlyDSL、Triton（1240 处 `@triton.jit`）、TileLang、Helion（只在测试中调用）。越往左换来控制力和新硬件特性最早可用，锁定一家厂商的架构和少数专家；越往右写得越快，锁定编译器版本和每种 GPU 型号一份的分块配置。JIT 类技术栈要在捕获 CUDA Graph 前预热。
按场景押注：NVIDIA 的核心路径（GEMM、attention、MoE）先看库，自己写用 CUTLASS / CuTe 或 CuTe DSL；数量多、迭代快的融合算子先交给编译器，做不了再用 Triton 一类块级语言；AMD 上是 HIP、Triton 加 FlyDSL 与 AITER；CPU 上小算子先用原语，手写用向量类型加 OpenMP，矩阵乘先看 oneDNN、zentorch（第四章第 9 节）；其他硬件用厂商的 kernel 语言或算子库，经硬件插件接入。一个仓库用到七种是社区项目吸收各方贡献的结果，不等于一个算子团队也该同时维护七种。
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
原文第六章第 2 节的判断图与小结的落地顺序。补融合 kernel 有两种接法：开编译时用融合 pass 换进图，不开编译时在模型代码里直接调。小算子开编译时先交给编译器，即使库里有它的 kernel 也一样：AITER 和 Oink 都有 RMSNorm，但 vLLM 开编译时把 `custom_ops` 设成 `none`、优先级表设成 `["native"]`。
手写的 kernel 怎样让 Python 调到（第五章）：注册成 PyTorch 算子（`torch.ops._C.rms_norm`）、直接调 Python 函数（Triton 的 `kernel[grid](…)`）、import 外部库的包（`from flashinfer import …`）。只有 C++ / CUDA 写的，或要带 schema 进编译图的，才需要注册；调库的函数用 `direct_register_custom_op` 登记成不透明节点，`torch.library.triton_op` 登记的 Triton kernel 对编译器可见。
本篇常见误区：「手写 kernel 总是更快」（开编译时挡住融合）；「三条路线只能选一条」；「Python 要调 kernel 先得注册」（Triton kernel 直接启动）；「调外部库就不用交东西」（要交封装、版本钉和能力声明）。
</aside>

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
原文 /stateless-operators-rmsnorm-activation-and-rope.html。RMSNorm、激活、RoPE 什么都不绑，「用哪个实现」哪个时间点定都行；每个元素只做几次运算，耗时由搬多少字节决定，能不能和前后融合比单个 kernel 快不快重要。例子是 Llama 解码层的 `self.input_layernorm(hidden_states)`。
算什么（第二章第 2 节）：x = [1, 2, 3, 4]，平方均值 7.5；weight = [1, 0.5, 1.7, 1]；参考实现的四个输出是 0.365234375、0.365234375、1.859375、1.4609375。这组数《带反向的算子》沿用。
最小实现（第三章）：七行原语，平方和在 fp32 里累加（bf16 只有 8 位有效位，逐个累加 4096 个 1 加到 256 就不再增长）；它就是 vLLM 里 `ir.ops.rms_norm` 的参考实现，是语义、兜底、融合的原料，也是后面每一种实现对拍的基准。
缺一样会在什么时候暴露（第十章第 2 节）：没有参考实现，加实现时只能和老 kernel 对拍；选择写进实现，换平台时每个模型文件都要改；绕过编译器接口，开编译或 CUDA Graph 时报错；交付绑死版本，升 PyTorch 时要重编。
</aside>

<!-- v -->

### 算对 = 差不超过 atol + rtol × 基准值

![bf16 在 1.859375 附近的可表示数与 rms_norm 的容忍度带](/img/in-post/anatomy-of-an-operator-bf16-tolerance.svg){: style="max-height: 300px"}

- 两种乘法顺序得到 1.859375 和 1.8671875，差一格（0.0078125），都符合公式
- bf16 的 atol = 1e-3、rtol = 1.6e-2：第三个元素的界是 0.03075，约 3.9 格
- 差 4 格的 1.890625 判为不过

<aside class="notes" markdown="1">
原文第二章第 3、4 节。atol 是固定的差，给接近 0 的元素兜底；rtol 是比例，随数值大小变化。容忍度按数据类型给，本质是在说「允许差几个最低位」。
vLLM 的默认取值在 `vllm/ir/tolerances.py`：fp32 是 1e-5、1.3e-6；fp16 是 1e-3、1e-3，`rms_norm` 单独放宽到 atol = 1e-2、rtol = 2e-3；bf16 用默认值。超出容忍度先修 kernel，确有理由才在契约里放宽。
</aside>

<!-- v -->

### 现有实现各是怎么做的

| 做法 | 实现路线 | 怎样融合 | 什么时候用到 |
|---|---|---|---|
| `native`，不开编译 | 原语组合 | 不融合 | 兜底 |
| `native`，开编译 | 原语组合 | 编译器自动融合 | 开编译时的默认 |
| `vllm_c`：一行交给一个线程块 | 直接手写 | 不融合 | CUDA、ROCm 不开编译时的默认 |
| 加残差、量化的融合 kernel | 直接手写 | 模型层直接调，或 pass 换进图 | 带残差的调用；量化模型打开融合 pass 时 |
| `oink`、`aiter` | 调外部库 | 不融合 | Blackwell 装了 Oink 插件；ROCm 打开 AITER |

<aside class="notes" markdown="1">
原文第四章。前两行是同一份原语代码，差别只在部署时开不开编译。`vllm_c` 不算外部库：kernel 在 vLLM 自己的 `csrc/` 里。`native`、`vllm_c`、`oink`、`aiter` 登记在同一个算子名 `rms_norm` 下，每个平台一份有序的名单（优先级表），调用时从前往后取第一个能用的。两个外部库交的东西和 `vllm_c` 一样少：一个转调的 Python 函数，加一条能力声明。AITER 的 kernel 只收稠密的二维输入，所以先判断「摊平是不是免费的」。
同一类的激活与 RoPE（第九章）：`SiluAndMul` 的 `forward_cuda` 直接调 `_C.silu_and_mul`；`SwigluStepAndMul` 直接启动 Triton kernel、不注册；`GeluAndMulSparse` 经 vLLM IR，CUDA 上优先级表 `["triton", "native"]`；RoPE 多一张构造时算好的 cos/sin 表（由配置算出、不进 checkpoint，不算绑状态），融合由 `QKNormRoPEFusionPass`、`RopeKVCacheFusionPass` 换进图。换一个同类的算子：公式和 kernel 换掉，算对的定义、开不开编译的那笔账、接法都不变。
</aside>

<!-- v -->

### 开编译与不开编译，默认的不是同一个实现

![加残差、RMSNorm 与静态 FP8 量化在四种配置下的 kernel 与 buffer（主体张量单次读写模型）](/img/in-post/operator-implementation-routes-norm-quant-buffers.svg){: style="max-height: 440px"}

**开编译默认融成 1 个 kernel、7 B；手写挡住融合是 2 个、11 B**

<aside class="notes" markdown="1">
原文第五章第 1、2 节。不开编译时手写 kernel 单点快：`rms_norm` 的 `native` 是 8 个 kernel、每元素 36 字节，`vllm_c` 是 1 个、4 字节，所以默认名单是 `["vllm_c", "native"]`。
图里四种配置：① 不开编译，两个手写 kernel，11 B；② 开编译默认，`custom_ops` 为 `none`、优先级表 `["native"]`，Inductor 生成一个 kernel，7 B；③ 开编译但把 `vllm_c` 排第一、又没有融合 kernel，回到 11 B、两次启动；④ 融合 pass 匹配成功，一个手写的融合 kernel，7 B。按 3.35 TB/s 估算：decode 64 个请求 0.86 µs 对 0.55 µs；prefill 8192 token 110 µs 对 70 µs，不是实测。
例外（第五章第 3 节）：块量化 FP8 模型在 H100 上自动打开 `quant_fp8`，`RMSNormQuantFusionPass` 随之把融合补回来。融合也在从编译器挪进模型代码（第五章第 4 节）：`LlamaMLP.forward` 用 `maybe_fused_act_quant` 直接调融合 kernel，代价是每个模型、每种硬件各写一份。
</aside>

<!-- v -->

### 接进引擎：CustomOp 一个平台一个方法，构造时选一次

| H100 上的配置 | `custom_ops` | `SiluAndMul` 选中的方法 |
|---|---|---|
| 不开编译（`--enforce-eager`） | 默认 `all` | `forward_cuda`：一个手写 kernel |
| 开编译（vLLM 默认） | 默认 `none` | `forward_native`：原语，交给 Inductor 融合 |
| 开编译，写了 `+silu_and_mul` | `none,+silu_and_mul` | `forward_cuda`：图里一个不透明的调用 |

Table: H100 上 SiluAndMul 在三种配置下选中的方法

- 下面一层是 PyTorch 的规矩：schema、按 DispatchKey 挂实现、Fake 实现、`opcheck`、`.so`
- 测试三类：和参考实现比数值，断言选择与能力声明，`opcheck`

<aside class="notes" markdown="1">
原文第七章第 1、2 节。构造时 `dispatch_forward` 先看 `custom_ops` 启不启用这个算子，再按平台选一个 `forward_*` 存进 `self._forward_method`，之后每次前向直接调它。ROCm 默认用 `forward_cuda`，CPU、XPU、TPU、外部平台默认用 `forward_native`；外部平台用 `register_oot` 整类替换。v0.35.0 的 `vllm/` 下有 46 个 `CustomOp` 子类。这看着像 Dispatcher 的活，但依据是平台和配置定的策略：Dispatcher 的表一个 DispatchKey 只挂一个实现，同一块 GPU 上的多个实现没处放（第七章第 1、3 节；「一个键只挂一个实现」在第六章第 3 节）。
PyTorch 算子的五个部分（第六章、第八章第 1 节）：schema `rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()`，`!` 标出会被改写的参数，调用者分配输出；CUDA 实现在 `csrc/layernorm_kernels.cu`；Fake 实现自动生成；交付是 `_C_stable_libtorch` 扩展，stable ABI 让 `.so` 不随 PyTorch 版本重编。`opcheck` 四项：`test_schema`、`test_autograd_registration`、`test_faketensor`、`test_aot_dispatch_dynamic`。
vLLM IR（第七章第 4、5 节）：v0.35.0 里 RMSNorm 的一次调用穿过三层：`CustomOp` 选方法，IR 选实现，Dispatcher 选设备上的 kernel。上游 PR #63371 标为弃用（「Do not port new ops to vLLM IR」）；留下的两条做法：一份原语参考实现当基准；实现自己声明能力，选择的一方按顺序取第一个能用的。新算子照 `SiluAndMul` 的写法。
测试（第八章）：`test_impls` 在 H100 上 180 组；数值比对挡算错，对选择的断言挡转发和能力声明的错，`opcheck` 挡编译期推出的元数据与真实输出不一致。
本篇常见误区：「算子 = kernel」；「DispatchKey 能选出最快的实现」；「两个实现不逐位相同就有一个错了」；「融合成一个 kernel 必须手写」；「放宽容忍度让测试通过」。
</aside>

---

## 03 · 低比特线性层

**选了 kernel 就定了权重布局，所以只能在加载时选一次**

![同一组权重在四种布局里各落在哪](/img/in-post/low-bit-linear-layer-operators-four-layouts-slide.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /low-bit-linear-layer-operators.html，图和完整的表在第四章第 11 节。例子是 Llama 3 8B 的 `qkv_proj`：K = 4096，N = 6144，对称 4 bit，group_size 128；未量化约 50.3 MB，4 bit 约 12.6 MB。六行字节数相同，没有任何两个 kernel 的布局相同。
图怎么看：每栏按内存地址从小到大列 int32，一格是一个 4 bit 数。橙色是同一列相邻的 8 个权重，GPTQ 里在 1 个 int32 里，Marlin 分进 4 个（每个线程拿两列、各四个位置），Triton 和 CPU 分进 8 个；CPU 每 16 列一块，所以挨得近。
名字（第二章第 1 节）：W 后面是权重的 bit 数，A 后面是激活的 bit 数。算什么（第二章）：W4A16 权重 4 bit、每组一个 scale，激活 bf16，内层 `acc += x * ((u - z) * s)`；W8A8（int8 或 FP8）权重和激活都低精度，矩阵乘后乘两个 scale，这个算子叫 scaled_mm。最小实现四步：解包、减偏置、乘 scale、矩阵乘，真实 kernel 把四步合进内层循环。最小 Triton kernel（第三章第 6–9 节）只抓这一个难点：权重一直是打包的 int32，K 循环里边读边解包、乘本组 scale 再 `tl.dot`，解出的权重只活在寄存器里；先解包落回显存一步要搬 113.6 MB，边读边解包 13.0 MB。约束是一个 K 块不跨组（`group_size % BLOCK_K == 0`），跨了不报错、结果错。
同一份权重的两种打包布局（第三章第 4 节）：沿输入维 `[K // 8, N]` 或沿输出维 `[K, N // 8]`；读错布局不报错、形状也对得上，只有结果是错的。布局、重排函数、内层循环三者是一套。运行中换 kernel 只能重新加载并重排，或存两份权重。
</aside>

<!-- v -->

### 最小 Triton kernel：边读边解包

![W4A16 kernel 的两轮 K 循环](/img/in-post/low-bit-linear-layer-operators-k-loop.svg){: style="max-height: 440px"}

**解出来的权重只活在寄存器里，不写回显存**

<aside class="notes" markdown="1">
原文第三章第 7 节的步进动画（缩小到 K = 16、N = 4）。第 0 列前 8 个权重是第二章手算的那一组，第 0 轮的 acc 是 −0.36。`qkv_proj` 一步搬的字节：不量化 50.3 MB，先解包写回再乘 113.6 MB，边读边解包 13.0 MB。真实的 BLOCK_K 是 32，一轮读 4 行 int32。
</aside>

<!-- v -->

### 三个时间点：选、重排、调

![一层 qkv_proj 的参数在四个时刻是什么样](/img/in-post/low-bit-linear-layer-operators-layer-states.svg){: style="max-height: 420px"}

**② 不可逆：之后 checkpoint 的布局不在显存里了**

<aside class="notes" markdown="1">
原文第四章第 1 节，接口细节在第七章第 1、2 节。`is_supported` 回答这台机器能不能跑，`can_implement(config)` 回答这一层能不能做，都是类方法，返回（能否，理由）。③ 里没有任何选择。
量化方法类（如 `AutoGPTQLinearMethod`）懂 checkpoint，把它归一成约定的布局并填配置；kernel 从约定的布局排成自己的。调用点在 `layers/linear.py`（`create_weights`、`apply`）和 `model_loader/utils.py`。
能在运行中切换的前提是布局相同：ROCm 的 `RDNAHybridW4A16LinearKernel` 按 token 数切换；按块 FP8 表里排第一的 `FlashInferFp8DeepGEMMDynamicBlockScaledKernel` 在 M < 32 时用 FlashInfer、M ≥ 32 时用 DeepGEMM（第四章第 11 节）。两者都靠几个 kernel 读同一份缓冲区。
</aside>

<!-- v -->

### 部署者选格式：先看这一步受访存还是算力限制

![三种格式的时间下界随 M 的变化](/img/in-post/low-bit-linear-layer-operators-time-bound.svg){: style="max-height: 420px"}

**H100 上 M 小于 164 选 W4A16，以上选 FP8 W8A8**

<aside class="notes" markdown="1">
原文第五章第 1 节。M 是一步的 token 数：decode 时约等于同时在跑的请求数。M = 8 的访存下界：BF16 15.07 µs、W4A16 3.92 µs、FP8 7.55 µs；M = 4096 的算力下界：BF16 与 W4A16 208.45 µs、FP8 104.17 µs。H100 SXM 标称值：BF16 dense 989 TFLOPS，FP8 dense 1979 TFLOPS，HBM3 3.35 TB/s；`format_roofline.py` 的输出。各条线自己的拐弯处：W4A16 在 M = 87 转为受算力限制，BF16 在 336，FP8 在 366；换格式的分界是两条线相交的地方：W4A16 与 FP8 在 164，与 BF16 在 336。这些都是下界：W4A16 的 kernel 每个权重多几条解包、乘 scale 的指令；W8A8 每次前向多一次激活量化。
</aside>

<!-- v -->

### 部署者选格式：再看 GPU 是哪一代、激活有没有异常值

![五代 GPU 加载各种量化格式时实际怎样算](/img/in-post/low-bit-linear-layer-operators-gpu-format.svg){: style="max-height: 380px"}

- 激活有异常值：FP8 比 int8 稳；分布均匀：int8 误差略小

<aside class="notes" markdown="1">
原文第五章第 2–4 节。只量化权重的后备从 Turing（75）起就有，所以「checkpoint 能不能加载」和「能不能用上低精度的 Tensor Core」是两回事；H100 上加载 NVFP4 checkpoint，默认按只量化权重跑；L4（89）上按块 FP8 落到 Marlin 的 W8A16 并打告警。
int8 还是 FP8 看激活的分布（第五章第 3 节）：没有异常值时 int8 误差 0.0117、FP8 0.0383；前 2 个通道乘 50 之后 int8 变成 0.0502（23.14% 的激活被量化成 0），FP8 是 0.0258。按块 FP8 是 `Fp8Config` 带 `weight_block_size` 的情形（权重 128 × 128 一个 scale，激活每 token 每 128 个一个、只能动态），走单独的候选表。
</aside>

<!-- v -->

### 选哪个 kernel：按硬件和格式查候选表

| 格式 | 硬件 | 选到 |
|---|---|---|
| W4A16（对称，bf16 激活，group 128） | H100 | Machete |
| 同上 | T4、A100、L4、B200 | Marlin |
| 同上 | AMD MI300 | Triton W4A16 |
| W4A8（FP8 激活） | H100 | CutlassW4A8 |
| FP8，按张量 scale，激活动态量化 | H100 | CUTLASS |
| NVFP4、MXFP4、MXFP8、MXFP6 | 没有专用 kernel 的 GPU | 模拟实现 |

<aside class="notes" markdown="1">
原文第六章。`kernels/linear/__init__.py` 里九张候选表共 110 个条目，按格式分、按平台列、按性能排，从前往后取第一个能用的。依据：CutlassW4A8 要 FP8 激活；Machete 要求 compute capability 正好是 90，形状是 64 / 128 的倍数；B200 上 Machete 不接。新实现排在哪：只覆盖一代 GPU 或一种形状但更快的排前面；适用面广的排在专用的后面；纯解量化的兜底排最后。
Humming（第四章第 10 节）：PyPI 包 `humming-kernels`（v0.35.0 的 CUDA 依赖钉 0.1.20），九张表的 CUDA 列表里各有一个包装类，最低 compute capability 75，能跑 int8、FP8 激活的 W4A8；H100 上 `prioritize_humming` 把它挪到 Marlin 前。
</aside>

<!-- v -->

### 接进与验收：写一个新 kernel 要交五样

| 要交的 | 写在哪 |
|---|---|
| kernel 本身 | `csrc/quantization/`，或 Python 文件里的 Triton kernel，或外部包 |
| 重排函数 | kernel 旁边：约定的布局进，kernel 的布局出 |
| 包装类 | `kernels/linear/mixed_precision/`，继承 `MPLinearKernel` |
| 登记 | `kernels/linear/__init__.py`；树外用 `register_linear_kernel` |
| 测试 | `tests/kernels/quantization/`：重排、矩阵乘、选择三类 |

**`can_implement` 的每一条限制都返回一句人能读懂的理由**

<aside class="notes" markdown="1">
原文第七章、第八章；选不到时与开关在第六章第 5、6 节。全部候选被拒时，这些理由就是部署者看到的错误信息：mixed precision、int8、FP8 的表没有兜底，构造模型时抛 `ValueError`，每个候选一条理由；NVFP4、MXFP4、MXFP8、MXFP6 退到模拟实现（NVFP4 打告警）。W4A16 不兜底是有意的：解量化再乘要读 4 倍的权重字节。部署者能动的开关 `VLLM_DISABLED_KERNELS`、`--linear-backend` 只能删，不能排。
测试：重排和 Python 参考逐元素相等；矩阵乘和「激活 × 解量化后的权重」比（`test_marlin_gemm` 平均相对误差小于 0.04，`test_triton_w4a16` rtol、atol 0.01）；选择断言期望的类名。选中了谁在 DEBUG 日志里每种 kernel 一行，逐层读 `quant_method.kernel`（FP8 是 `quant_method.fp8_linear`）。
落地顺序：先定布局 → PyTorch 写重排和解量化再乘的参考前向，在 CPU 上和 `F.linear` 对上 → 写 kernel 和 GPU 上的重排 → 包装类 → 登记、定位置、补选择测试 → 在真实 checkpoint 上读层对象确认。
本篇常见误区：「候选都做不了会退到一个慢实现」；「权重读错布局会报错」；「`VLLM_DISABLED_KERNELS` 能调顺序」；「运行中可以按 batch 换 kernel」。
</aside>

---

## 04 · LoRA：按请求挂不同 adapter 的线性层

**基座整批共用，A、B 每行不同：难在取权重，不在算力**

![基座整批共用一个 W，LoRA 每行用自己的 A、B、s](/img/in-post/lora-operators-shared-w-own-ab.svg){: style="max-height: 340px"}

- 计算量不到基座的 1%：Llama 3 8B 一层、rank 16 时是 0.60%
- 绑两样、分两次定：启动时按 `max_loras` 分槽位；每步建「行 → 槽位」编号表

<aside class="notes" markdown="1">
原文 /lora-operators.html，手算在第二章第 3 节。shrink 是 $$xA$$（d_in 维压到 r 维），expand 是 $$(xA)B$$（展回 d_out 维）。例子是 5 个请求拼成的 7 行，一行是一个 token：R0 在 prefill 占 t0–t2，R1 到 R4 各一行。基座 7 行能一次矩阵乘，因为乘的是同一个 W；LoRA 那一半 t0 要乘 $$A_0$$、t4 要乘 $$A_1$$，「X 乘一个矩阵」写不出来（第二章第 4 节）。
rank 不同的 adapter 补 0 到 `max_lora_rank`：补的 0 不改变结果，只多算乘 0；缩放系数在加载时乘进 B（`LoRALayerWeights.optimize`），kernel 传的 scale 固定是 1.0（第二章第 5 节）。
和低比特线性层的关系（第二章第 6 节）：基座可以是任何实现，LoRA 一侧不读也不改低比特布局；LoRA 要原始的 bf16 激活，`requires_unquantized_input = True` 让前一个算子不把激活提前量化。
最小实现（第三章）：按请求循环、按连续段（SGMV）、按 adapter 分组、gather 成批量矩阵乘（BGMV），矩阵乘次数依次是请求数 × 2、段数 × 2、adapter 数 × 2、恒为 2 次；结果在容忍度内相等，不逐位相等。最小 Triton kernel（第三章第 7 节）抓的难点：每组行数每步都变，grid 却要在启动前定。做法是把排序索引表交给 kernel，grid 按（组内 M 块，第二维，组）开满，行数不够的 program 读 `counts` 后早退，不用把 `counts` 读回主机；按行号间接取 `x`、按槽位号直接读 A、B，都不复制；shrink 的第二维做 split-K。
</aside>

<!-- v -->

### 槽位布局：adapter 按槽位堆成大张量

![adapter 权重按槽位堆叠，每个 token 按槽位号取一片](/img/in-post/lora-operators-slot-layout.svg){: style="max-height: 440px"}

**槽位启动时按最大 rank 一次分配，和加载了几个 adapter 无关**

<aside class="notes" markdown="1">
原文第四章第 3 节、第六章第 3 节。`lora_a_stacked` 每片 `[max_loras, 1, max_lora_rank, in]`，`lora_b_stacked` 每片 `[max_loras, 1, out, max_lora_rank]`；`qkv_proj` 三片、`gate_up_proj` 两片。写入一个槽位是 `set_lora`：先清零再拷进 A、B，rank 小的部分保持 0。每个 token 的槽位号（`token_lora_mapping`）决定取哪一片，-1 不取。
显存账：Llama 3 8B、rank 16、bf16，一层每个槽位 2.5 MiB，32 层 80 MiB；`max_loras` 设成 8 是 640 MiB，`max_lora_rank` 再设成 64 是 2.5 GiB。这块显存在 `load_model` 里分配，算进模型占用，KV cache 只能用剩下的。
对照 S-LoRA（arXiv 2311.03285，第五章第 1 节、第六章第 4 节）：adapter 平时在主机内存，GPU 上 adapter 与 KV cache 共用一个页池，一页是一个长 H 的向量，rank r 的 A 占 r 页，按真实 rank 分、不补 0，kernel（MBGMM、MBGMV）按页表取权重。代价是多一层间接寻址、和 KV cache 共用分配器。8 个槽位、`max_lora_rank = 64` 时槽位区 2.5 GiB，若实际多是 rank 8 只要 320 MiB：adapter 成千上万、rank 差别大时选统一分页；adapter 少、rank 相近、要 CUDA Graph 时固定槽位（vLLM v0.35.0、SGLang v0.5.19 都是）。
</aside>

<!-- v -->

### 四种做法：同样 7 行，各圈成几次矩阵乘

![同样 7 行，四种做法各圈成几次矩阵乘，谁在用](/img/in-post/lora-operators-four-ways.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第二章第 4 节，逐个的图在第三章第 2 到 4 节。红框里的行一起乘一次 A、一次 B。按请求 8 次，R3、R4 挂同一个 adapter 也分开乘；按连续段 6 次，t5、t6 合上了，t0–t2 被 t3、t4 隔开合不进来；按 adapter 分组 4 次，先排行号再按行号取行，x 不搬动；每行各取是 2 次批量矩阵乘，但同一份权重重复读。GPU 上的主流是按 adapter 分组：vLLM 用它，SGLang 默认的 csgmv 再把每组切成定长的小段。
</aside>

<!-- v -->

### 四种做法怎么选

| 做法 | 每步启动次数 | 合适 | 不合适 |
|---|---|---|---|
| 按请求循环 | 挂 adapter 的请求数 × 2 | 只做参考实现和测试 | decode：每次一行 |
| SGMV（按连续段） | 段数 × 2 | prefill 为主 | decode 时 adapter 交错 |
| 排序后按组（vLLM Triton） | 2 次 | adapter 混杂的任何批 | 只有少数行挂 LoRA 时空跑多 |
| BGMV（每行取自己的） | 2 次 | decode 小批、混杂程度高 | prefill 长段：同一片权重读几百遍 |
| 整批单 adapter 的 dense GEMM | 2 次 | 整批一个 adapter、token 数大 | 混批；进 CUDA Graph 的批 |
| 合并进基座 $$W' = W + sAB$$ | 0 次 | 只服务一个 adapter | 多 adapter |

<aside class="notes" markdown="1">
原文第六章第 1 节；实现在第四、五章。原文判断表另有两行：SGLang 的 `csgmv`（排序后按组、组再切定长段，按真实 rank 屏蔽补 0 的列，省计算不省显存）和 S-LoRA 的统一分页。SGMV（Segmented Gather Matrix-Vector Multiplication）、BGMV（Batched Gather Matrix-Vector Multiplication）来自 Punica（arXiv 2310.18547）：SGMV 一段交给一组线程、段内共享一片权重；BGMV 每行独立去取。FlashInfer v0.6.18 没有 SGMV kernel，`SegmentGEMMWrapper` 用 CUTLASS 的 grouped GEMM 做严格的按连续段矩阵乘。训练侧（第五章第 3 节）一个任务只训一个 adapter，没有槽位和编号表，重点换成反向（算 dA 要存整个 x）、按基座的张量并行切法摆 A、B、用 TE 的 op fuser 融合。`PunicaWrapperCPU` 是 prefill 走 `sgmv_*`、decode 走 `bgmv_*`。
CUDA、ROCm 上 vLLM 用两个 Triton kernel：稳定排序得到按槽位排好的行号表，grid 第三维遍历组，每个线程块按行号从原矩阵取行，`x` 不搬动；prefill、decode 一套 kernel，只在分块上区分（M < 128 时 `split_k` 64）。shrink 沿 `in` 做 split-K、原子加进 float32 缓冲区，expand 沿 `out` 分块加回基座输出，两步之间要等 shrink 全部加完，所以分成两次启动。XPU 用外部包的 BGMV，整批一个 adapter 且 token 数 × rank ≥ 8192 时改用两次 dense GEMM。合并进基座是部署时的选择，vLLM 的 LoRA 层不动基座权重。
MoE 层上的 LoRA（第四章第 7 节）：槽位多一维专家，增量插在专家实现内部，专家类混入 `LoRAExpertsMixin` 才能和 LoRA 一起用。
</aside>

<!-- v -->

### 接进 vLLM：换层、槽位、每步的编号表

- 基座权重处理完后，`from_layer` 把层换成 23 个 `*WithLoRA` 之一
- 前向 = 基座 `quant_method.apply` + `punica_wrapper.add_lora_linear`
- 一个平台一个 `PunicaWrapper`，没有候选表；树外平台从 `get_punica_wrapper` 返回自己的
- 编号表和槽位预分配、原地写，grid 第三维固定为 `max_loras + 1`，进得了 CUDA Graph
- 测试和逐 adapter 循环的参考比：bf16 层测试 `rtol = 3e-2`、`atol = 2e-2`

<aside class="notes" markdown="1">
原文第七章、第八章。时间线（第七章第 1 节）：加载基座（含 `process_weights_after_loading`）→ `load_lora_model` 建管理器、按平台选 wrapper → `_create_lora_modules` 换层、分配槽位；每一步 `make_lora_inputs` → `set_active_adapters`（不在槽位里的逐层 `set_lora`）→ `convert_mapping` 把 id 翻成槽位号、`LoRAKernelMeta.prepare_tensors` 排序计数 → 前向。槽位由两层 LRU 管理，调度器保证一批不超过 `max_loras` 个 adapter。
CUDA Graph 与编译（第七章第 5 节）：按 0 和 `max_loras + 1` 两档捕获；「有没有 LoRA」「几组」存成 CPU 张量，在注册成自定义算子的 kernel 内部才读。
加一种 kernel（第七章第 6 节）：新平台写一个 `PunicaWrapperBase` 子类（至少六个方法）并从平台类返回；同平台换 kernel 要改 wrapper。确认用的是哪个实现：看日志里的 wrapper 名，读层对象的类型。
落地顺序：定布局 → PyTorch 写按请求循环的参考和 gather 版 → 编号表构造与 kernel 取行逻辑用小例子手算核对 → shrink、expand 各自和参考比，再拼起来比（rank 1 到最大、片数 1 到 3、有「不挂」的行）→ wrapper 子类，所有每步变化的张量预分配 → 真实模型上用量化基座端到端跑一遍。
</aside>

---

## 05 · attention 后端与 KV cache

**布局、写入、读取、元数据两两有约定，要换一起换**

![同一块 KV cache 在各后端下的显存排列（2 个 KV head、每块 4 个 token 的小例子）](/img/in-post/attention-backends-and-kv-cache-operators-layouts.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /attention-backends-and-kv-cache-operators.html，图在第四章第 9 节。`self.attn(q, k, v)` 接到的只有本步新 token 的那几行，背后两个动作：先把本步的 K、V 写进 KV cache，再读出全部历史来算。vLLM 把「写 KV、读 KV、算 attention」这一组实现叫 attention 后端；v0.35.0 的 `AttentionBackendEnum` 里有 54 个名字。
四样东西：一块形状约定好的显存、按 `slot_mapping` 写的函数、按 `block_table` 读并计算的 kernel、每步的元数据。把 `FLASH_ATTN` 的读取 kernel 单独换成 `ROCM_ATTN` 的，它会按「K 一个平面、V 一个平面」去读一块「K、V 拼在一起」的显存，读到的全是错的。
统一约定（第四章第 1 节）：所有层的 KV cache 是一块一维字节缓冲区，每层拿到逻辑形状 `[B, H, N, C]` 的视图，物理布局六种之一、全模型统一。Llama 3 8B：H = 8，N = 64，C 是 K 接 V 共 512 字节，一个块在一层里占 256 KiB。后端通过 `customize_spec`、`supported_kv_cache_layouts`、`get_supported_kernel_block_sizes` 提要求。
</aside>

<!-- v -->

### 分页 KV cache：写按 slot，读按 block_table

![5 个请求的块表，和本步 7 个 token 写到的 slot（每块 4 个）](/img/in-post/attention-backends-and-kv-cache-operators-paging.svg){: style="max-height: 440px"}

**slot 号 = 块号 × `block_size` + 块内偏移**

<aside class="notes" markdown="1">
原文第二章第 4、5 节。和 LoRA 一节是同一批：R0 prefill 3 个 token，R1 到 R4 各 decode 1 个；model runner 把 decode 的排在前面。R1 的位置 6：6 // 4 = 1，查 R1 行第 1 列得块 1，偏移 2，slot = 6；R3 的位置 4 落进新块 6，slot = 24。写的是本步的几个 token，按 token 给地址；读的是一个请求的全部历史，按块给地址。块 0 留作空块。v0.35.0 的 `block_size` 默认 64。
每步的公共元数据（`CommonAttentionMetadata`）：`query_start_loc`（前缀和）、`seq_lens`、`block_table_tensor`、`slot_mapping`、`max_query_len`、`max_seq_len`；由 model runner 每步填好，再交给各后端加工。
最小 Triton kernel（第三章第 6 节）抓的难点是「读」：CPU 版先把几块拷成连续历史再算，GPU 版不拷，一个 program 负责（请求，query head），在 kernel 里查 `block_table` 得物理块号、一页一页直接读 K、V；看不到全部分数就没法算 softmax，所以边读边维护 m、l、acc 三个量（online softmax）。GQA 按 `h // GROUP` 读 KV head，不复制；最后一页里超出 `seq_len` 的位置分数设成 −∞。
滑动窗口与 prefix caching（第七章第 9 节）：滑动窗口层和全注意力层分在不同的 KV cache 组，每组一张块表、一份 `slot_mapping`；窗口外的块在块表里换成 0 号块，kernel 必须按窗口算。prefix caching 按整块命中、最后一个 token 一定重算，命中的 token 不进本步的 query，块表前几列和别的请求共用。
</aside>

<!-- v -->

### 每步的元数据：几个小数组

![一步 attention 的元数据在内存里是哪几个数组](/img/in-post/attention-backends-and-kv-cache-operators-metadata.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第二章第 5 节，那里有一张图，以 R1 为例画出写到哪、从哪读。写只用 `slot_mapping`；读用另外三个：`query_start_loc` 找到自己的 q，`seq_lens` 说读几个，`block_table` 说去哪几块读。第三章第 6 节还有一个动画，看 Triton kernel 怎样逐页读、边读边更新 softmax。
</aside>

<!-- v -->

### 现有后端各怎么做

| 后端 | K、V 怎么放 | 读取 | 元数据里多出来的 |
|---|---|---|---|
| `FLASH_ATTN` | 拼在最后一维 | 一个 kernel 管 prefill 和 decode | `scheduler_metadata` |
| `FLASHINFER` | 同上 | prefill、decode 两套 | 压缩行格式的块号表、提前 `plan` |
| `TRITON_ATTN` | 同上 | `unified_attention`（Triton） | 分段 softmax 的工作区 |
| `ROCM_ATTN` | K、V 两个平面 | prefill、decode 各一个 kernel | 无 |
| MLA 类 | 每 token 一个潜向量 | `forward_mha` 与 `forward_mqa` | 各后端自己的规划结果 |

Table: 现有 attention 后端的布局、读取与元数据

- FP8 KV 的 scale：按张量的取自 checkpoint，没有就是 1.0；按 head、按 token 的只各有一个后端支持
- 读 FP8 KV 两种做法：读入时乘 scale 反量化，或把 Q 也量化、scale 并进分数；NVFP4 KV 只有 `FLASHINFER`

<aside class="notes" markdown="1">
原文第四章第 2 到 8 节。另有 `FLEX_ATTENTION`（把整个 KV cache 当一条长序列，用 `BlockMask` 表达分页，写入同 `FLASH_ATTN`）和 `CPU_ATTN`（每个 head 里 K 一段、V 一段，写入读取都是 C++）。`TRITON_ATTN` 不依赖任何 C++ 扩展，数据类型支持最全，怀疑默认后端算错时换它对照。
FP8 与 NVFP4 KV cache（第五章）：按张量的 `k_scale`、`v_scale` 是静态的，没有就取 1.0，数值小的层误差会大很多；按 KV head 的只有 `FLASH_ATTN` 支持，按 token 按 head 的只有 `TRITON_ATTN`（写入时现算）。读入时反量化：`TRITON_MLA`、Q 不是 FP8 时的 `TRITON_ATTN`；Q 也量化成 FP8、把 scale 并进分数和输出：`FLASH_ATTN`、CUDA 上的 `TRITON_ATTN`、`FLASHMLA`、`FLASHINFER_MLA`，以及 Q 是 FP8 时的 `FLASHINFER`。
</aside>

<!-- v -->

### 怎么选：全部检查，取最靠前的

![同一个模型在几种 GPU 上选到哪个后端](/img/in-post/attention-backends-and-kv-cache-operators-selection.svg){: style="max-height: 380px"}

**一个都不合格，或指定的不合格，都是 `ValueError`，没有兜底**

<aside class="notes" markdown="1">
原文第六章。层构造时，平台给优先级表，每个后端的 `validate_configuration` 说行不行。全部检查而不是遇到第一个合格的就停，是为了报错和日志里能列出每一个被拒的后端和原因；导入失败也算一条不合格的原因。激活是 float32、head 又只有 16 维时，前三个都出局，落到 `FLEX_ATTENTION`（测试里的 `test_fp32_fallback`）。
B200 上表的第一项是 `FLASHINFER`；MLA 模型在 9.x 上是 `FLASH_ATTN_MLA`，10.x 上是 `FLASHINFER_MLA`；AMD 上是 `ROCM_ATTN`；CPU 上是 `CPU_ATTN`。优先级的依据（第六章第 8 节）：源码里能找到的多是「某后端在某代硬件上不合格」，如 T4 上 `FLASH_ATTN` 要 8.0 起、`FLASHINFER` 因已知问题把下限提到 8.0，于是落到 `TRITON_ATTN`；「两个都合格时为什么这个在前」写明理由的只有 Blackwell 的因果 attention、`TOKENSPEED_MLA` 和稀疏 MLA 三处，H100 上 `FLASH_ATTN` 和 `FLASHINFER` 谁快只能自己测。手动指定用 `--attention-backend`。
</aside>

<!-- v -->

### 接进 vLLM：一个后端的三个类

| 类 | 实例有几个 | 管什么 |
|---|---|---|
| `AttentionBackend` 的子类 | 没有实例，只用类方法 | 声明能力，指出另外两个类，对 KV cache 形状提要求 |
| `AttentionMetadataBuilder` 的子类 | 每组配置相同的层一个 | 每步把公共元数据加工成本后端的元数据 |
| `AttentionImpl` 的子类 | 每个 attention 层一个 | `do_kv_cache_update` 写 KV，`forward` 算 attention |

Table: 一个 attention 后端的三个类

- CUDA Graph：后端声明 `ALWAYS` 到 `NEVER` 四级，全模型取所有组里最低的一级
- 测试：分页 KV cache（块号打乱）上的输出，和连续历史上的参考实现比

<aside class="notes" markdown="1">
原文第七章、第八章。`AttentionBackend` 必须实现 `get_name()`（必须是 `AttentionBackendEnum` 的成员名）、`get_impl_cls()`、`get_builder_cls()`。Llama 3 8B 的 32 层是一组，共用一个 builder；`Attention` 层用两个自定义算子和一个假依赖保证先写后读。
时间线（第七章第 7 节）：构造模型时每层 `get_attn_backend` → worker 上报 spec 和接受的布局 → EngineCore 定物理布局和块数 → 建 builder、分配缓冲区并绑定视图 → 录 CUDA Graph；每步：调度、算 slot、填公共元数据、每组一次 `builder.build`、每层先写后读。后端类的类方法不能依赖实例或 KV cache 已经存在。
CUDA Graph（第七章第 8 节）：每步变化的张量只能原地改写；补齐的行不能影响结果；看数据才能定的事放进 `build`。`FLASH_ATTN`（第 3、4 版）和 `TRITON_ATTN` 是 `ALWAYS`，`CPU_ATTN` 是 `NEVER`。
测试：参考结果在连续的 K、V 上用 `flex_attention` 加因果掩码算出；默认 `atol=1e-2`、`rtol=1e-2`，FP8 KV cache 放宽到 atol 不小于 6e-2、rtol 不小于 1e-1。
落地顺序：先定 KV 的排法（能沿用「K、V 拼在最后一维」就沿用）→ `do_kv_cache_update` → 读取 kernel 与 `forward`，先纯 decode 再 prefill 和混合 batch → builder，`_cudagraph_support` 先设 `NEVER` → 声明与登记，用 `--attention-backend` 指定着跑通 → 逐级提高 CUDA Graph 级别 → 最后进优先级表、加量化。
本篇常见误区：「换后端只是换一个 kernel」；「指定的后端不合格会退回默认」；「遇到第一个合格的就停」；「CUDA Graph 支持各层各算」。
</aside>

---

## 06 · 线性注意力与 SSM：带定长递推状态的算子

**状态定长、原地改写，不随序列增长**

| 上下文 | 12 层 attention 的 KV | 36 层 GDN 的状态 | 若 48 层全是 attention |
|---|---|---|---|
| 1024 | 24 MiB | 37.7 MiB | 96 MiB |
| 4096 | 96 MiB | 37.7 MiB | 384 MiB |
| 32768 | 768 MiB | 37.7 MiB | 3072 MiB |
| 262144 | 6144 MiB | 37.7 MiB | 24576 MiB |

Table: Qwen3-Next 一个请求的 KV 与 GDN 状态（bf16，TP = 1）

- 一个 GDN 层的状态 ≈ 一个 attention 层 536 个 token 的 KV：短请求不省，长上下文才省
- 每个 token：先衰减旧状态，再写入，再读出

<aside class="notes" markdown="1">
原文 /linear-attention-and-ssm-operators.html，表在第三章第 9 节。Qwen3-Next-80B-A3B：48 层，每 4 层 1 层 attention、3 层 Gated DeltaNet（GDN）；GDN 16 个 key head、32 个 value head，head 维 128，卷积宽 4。一个 GDN 层一个请求：conv_state `(3, 8192)` 49,152 B，ssm_state `(32, 128, 128)` 1,048,576 B，合计约 1.05 MiB；ssm_state 占 95.5%，可用 `--mamba-ssm-cache-dtype float32` 单独改成 fp32。
算什么（第二章）：线性注意力 $$S_t = \gamma_t S_{t-1} + k_t v_t^\top$$，$$o_t = S_t^\top q_t$$；GDN 的衰减由当前 token 算出，写进状态的是「新值减去状态里已存的旧值」；Mamba2 的 $$C$$、$$B$$、$$\Delta x$$ 就是 q、k、v。递推前还有一个宽度 4 的短卷积，要留最近 3 个输入（conv_state）。
Mamba-1 与 Mamba-2 的分界（第二章第 6 节，推导在附录）：Mamba-1（S6）的 $$A$$ 是 $$D \times N$$ 的矩阵，每个通道、每个状态维各有自己的衰减，块内项里 $$n$$ 同时出现在 $$C_i B_j$$ 和指数里，写不成矩阵乘，只能用并行前缀扫描，用不上 Tensor Core；Mamba-2 每个 head 一个标量衰减，块内是 $$(CB^\top) \circ \Gamma$$ 再乘 $$\Delta x$$，两次矩阵乘，这就是 SSD。代价是一个 head 共用一个衰减。
</aside>

<!-- v -->

### 每来一个 token：旧状态衰减，加上新的，再读

![线性注意力逐 token 更新状态（衰减 0.5）](/img/in-post/linear-attention-and-ssm-operators-state-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第二章第 1 节。R0 的 3 个 token，衰减取 0.5。状态一直是 2 × 2，不随 token 数变大；输出是用 q 对状态的两行加权。GDN 再多一步：写之前先减去这个 key 上的旧值，只写差额（第二章第 2 节）。
</aside>

<!-- v -->

### 同一个递推：prefill 按块扫描，decode 单步更新

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：prefill 按块扫描与 decode 单步更新读写同一个状态槽位
flowchart TB
    subgraph PF["prefill：T 个 token 按块扫描"]
        direction LR
        P0["读初始状态<br/>新请求全 0"] --> P1["块 1<br/>块内 C × C 矩阵乘"] -- "块末状态" --> P2["块 2 … 块 T/C<br/>块内项可并行"] --> P3["只写回<br/>最后一块的末状态"]
    end
    subgraph DC["decode：每步 1 个 token"]
        direction LR
        D0["读槽位<br/>一个状态"] --> D1["更新一次<br/>衰减、写差额、读出"] --> D2["原地写回<br/>旧状态被覆盖"]
    end
    PF -. "下一步从同一个槽位接着走" .-> DC
```

**递推、矩阵、按块三种算法结果相同，两套 kernel 读写同一个槽位**

<aside class="notes" markdown="1">
原文第二章第 5 节。3 个 token 的手算用递推、矩阵、按块（C = 2）三种算法各算一遍，块末状态就是递推的 $$S_2$$、$$S_3$$。按块：各块的块内项互不依赖，只有块间那条状态链是串行的，T 个 token 只串行 T/C 步；GDN 的块长是 64，一个 4096 token 的 prompt 串行 64 步。decode 每个请求只有 1 个 token，单步 kernel 一次把「读状态、更新、写回」做完，逐元素运算，没有矩阵乘。chunked prefill 时每段从槽位读出上一段留下的状态。
最小实现（第三章）：逐 token 递推与按块在 fp64 下对到舍入误差；GDN 块内多一个 C × C 的下三角方程组。
NaN 坑（第三章第 4 节）：块内衰减比要先掩码再取指数。先取指数时 $$j > i$$ 那一半是大于 1 的数，块长 64、每 token $$g = -2$$ 时 190 个上溢成 inf，乘掩码变 NaN；末状态是对的，输出第 0 到 18 行全成 NaN，只比末状态的测试抓不到；fp16 的上溢阈值只有 11.09。把块起点状态从方程组里拆出 u、w（第 5 节）后，解方程组的一步所有块并行，串行的只剩 $$U = u - wS$$。
最小 Triton kernel（第 7 节）只做 decode 一步：按 `state_indices` 找槽位、补齐行早退；一个 program 负责（请求，value head，`BV` 行），`[BV, BK]` 的状态块读进寄存器、fp32 更新、原地写回，中间不落显存；$$d_k$$、$$d_v$$ 不是 2 的幂时靠掩码。
</aside>

<!-- v -->

### 现有实现与怎么选：层类定后端，层里选 kernel

| 层与硬件 | prefill 用 | decode 用 |
|---|---|---|
| GDN，H100（$$d_k = d_v = 128$$） | FlashInfer（首次 JIT） | FLA packed decode |
| GDN，B200 一类（CUDA ≥ 13） | FlashInfer；指定 `cutedsl` 时 CuTe DSL | 同上 |
| GDN，A100 等其他 NVIDIA | Triton/FLA | 同上 |
| GDN，MI300 一类（AITER 可用） | AITER FlyDSL | AITER 的 Triton decode |
| Mamba2，NVIDIA / AMD GPU | Triton SSD | Triton `selective_state_update` |
| CPU | C++ 算子 | C++ 算子 |

**都有 Triton 写的通用实现兜底，这一点和 attention 后端不同**

<aside class="notes" markdown="1">
原文第四到六章。GDN 的 kernel 拷自 flash-linear-attention（Triton，分块六步），Mamba2 的拷自 state-spaces/mamba（Triton，SSD 五步），另有 FlashInfer、CuTe DSL、AITER、SYCL、CPU 几套；不依赖 pip 上的 `fla`、`mamba_ssm`。ReplaySSM（第七章第 3 节，`--use-replayssm`，默认关、实验性）：槽位里的状态只在 flush 时写，平时把每步写进状态的 $$u_t$$、$$k_t$$、$$g_t$$ 追加进长 16 的环，用时从检查点重放。省的是每步整份状态的写回（读没有省，环还多占显存）；Mamba2 投机解码时不用给每个草稿 token 多留状态块，GDN 开投机解码则直接报错。
两层选择（第六章第 1 节）：后端由层类型一对一定下，`MambaAttentionBackendEnum` 有 MAMBA2、SHORT_CONV、LINEAR、GDN_ATTN 四个成员（另有 CUSTOM 占位），`get_mamba_attn_backend` 没有候选、没有排序。kernel 在层的构造函数里按平台和开关选：`--gdn-prefill-backend` 不给时是 `auto`，硬件和维度满足 FlashInfer 就用它，否则 Triton；指定 `flashinfer` 或 `cutedsl` 而条件不满足时打 warning 退回 Triton。Mamba2 的 `--mamba-backend`、`--mamba-prefill-backend flashinfer` 条件更窄（SM100、SM103，head_dim 64、d_state 128、bf16），不满足时直接 `ValueError`。CPU 上在模块导入时把函数名整个替换掉。
选中谁：GDN prefill 打一行 `Using %s GDN prefill kernel (requested=%s, head_k_dim=%s).`。
</aside>

<!-- v -->

### 状态被覆盖了，怎样回到过去

![要回到处理完 t1 时的状态：三种办法](/img/in-post/linear-attention-and-ssm-operators-three-ways-back.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文第七章。prefix caching 在块边界存一份快照：跨块之前把状态拷进新槽位，旧槽位就是快照，prefill 也切在块边界上。投机解码给每个草稿 token 留一个状态槽位，接受几个就从第几个槽位读。ReplaySSM 只存检查点和最近几步的输入，用时重放，Mamba2 的投机解码因此不用多留槽位。
</aside>

<!-- v -->

### 接进 vLLM：和 attention 后端对照

| | attention 后端 | 线性注意力 / SSM 后端 |
|---|---|---|
| 类 | 声明类、builder、`AttentionImpl` | 只有声明类和 builder，计算写在层里 |
| 状态 | 每 token 一份 K、V，随序列增长 | 每请求一份定长状态，原地改写 |
| 每步元数据 | `slot_mapping`、`block_table`、`seq_lens` | `state_indices`、`has_initial_states`、块边界 |
| 显存 | KV cache 池，按块分页 | 同一个池，一个状态槽位就是一页 |
| 选不到 | `ValueError`，没有兜底 | Triton 兜底 |

**状态是覆盖写的，要回到过去得提前另存**

<aside class="notes" markdown="1">
原文第八章，表在第八章第 1 节；状态布局图 `linear-attention-and-ssm-operators-state-layout.svg` 在第四章第 5 节。层继承 `MambaBase`（`AttentionLayerBase` 的子类），实现 `get_state_shape()`、`get_state_dtype()`、`mamba_type` 等；模型类实现 `IsHybrid`。
和 KV cache 共用块池（第八章第 4 节）：一页按归属的组解读，归 attention 组时是若干 token 的 K、V，归 GDN 组时是一个请求的 conv_state + ssm_state、补零到同样大；混合模型为了让页一样大，把 attention 的 `block_size` 调大（Qwen3-Next 上 576）。不开 prefix caching 时一个请求在一个 GDN 组里只占 1 块。
CUDA Graph（第八章第 5 节）只在纯 decode 的 batch 上整图重放。
测试（第九章）：和逐 token 递推比；测单步（输出和状态）、分块（对参考、切段对不切段）、prefill 接 decode、整模型开关 prefix caching 输出一致。
落地顺序：递推参考 → 按块实现在 fp64 下对上 → decode 一步按槽位读写（补齐行指向 0 号槽位时跳过）→ 层类继承 `MambaBase`、把计算包成注册过的算子并加进断点列表 → 模型类实现 `IsHybrid` → 上面四类测试。
</aside>

---

## 07 · MoE 层（上）：算什么、怎样分段、现有实现

**按专家排序，一个 kernel 做完所有专家的矩阵乘**

![排序版：14 行按专家重排、分段相乘、再放回原位](/img/in-post/moe-layer-operators-computation-and-implementations-sort-and-restore.svg){: style="max-height: 400px"}

- 7 个 token、4 个专家、每个选 2 个：算 14 次 FFN，全算是 28 次

<aside class="notes" markdown="1">
原文 /moe-layer-operators-computation-and-implementations.html，第二章、第三章第 3 节。逐专家循环的 kernel 启动次数随专家数线性增长：Qwen3-Next 每层 512 个专家选 10 个，循环最多要启动 2560 次。fused 是把（token，专家）对按专家排序，排好之后每个专家对应连续的一段行：e0 是第 0–4 行，e1 是第 5–6 行，e2 是第 7–10 行，e3 是第 11–13 行；这种「一次启动里做一组形状不同的矩阵乘」叫 grouped GEMM。
排序版比朴素版多三个索引数组：`order` 是按专家的稳定排序（[0, 5, 6, 10, 12, 1, 8, 3, 4, 9, 11, 2, 7, 13]），`offsets` 是每个专家行数的前缀和（[0, 5, 7, 11, 14]），`inv` 是 `order` 的逆排列；取输入用 `order // top_k`，还原用 `y_perm[inv]`。GPU 上每个专家的段还要补齐到块大小的整数倍，补位填 M × top_k（第三章第 4 节）。第三章第 5 节用 Triton 写了一个最小的分组矩阵乘：一个 program 处理一个行块，按 `expert_ids` 找权重、按下标取行和写回。块内矩阵乘的写法在《GPU Kernel 工程》的 Triton 与量化融合两篇。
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
原文第四章第 1、3 节、第五章第 4 节。Monolithic 接口留给把路由和专家计算做进同一个 kernel 的外部库。如果不分段，「DeepEP low-latency + FP8 + DeepGEMM」和「单卡 + FP8 + DeepGEMM」是两个不同的整层实现，通信方式数乘以专家 kernel 数都要写一遍。加权求和由谁做，通过 `TopKWeightAndReduce` 对象商定（NoOP、Contiguous、NaiveBatched、Delegate）。v0.35.0 的 `fused_moe/` 下 `router/` 18 个文件，`prepare_finalize/` 15 个，`experts/` 44 个。
</aside>

<!-- v -->

### 专家分在多张卡上：token 去找专家，算完再回来

![专家分在两张卡上，做法二：只发给需要的卡](/img/in-post/moe-layer-operators-computation-and-implementations-two-cards-alltoall.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第五章第 1 节。另一种做法是每张卡都收齐全部 token、只算自己有的专家，再跨卡相加（vLLM 默认的 `allgather_reducescatter`）：简单，但卡越多浪费越大。怎样发出去就得怎样收回来，所以 prepare 和 finalize 是同一个类。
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
原文第五章第 2、3 节。两段能不能拼，由三样决定：接口同为 Modular 或 Monolithic；激活格式满足 `is_superset`；专家实现的 `_supports_parallel_config` 接受这种通信方式。前两条在 `make_moe_kernel` 和 `FusedMoEKernel` 构造时检查，第三条在选择时检查。17 个 prepare/finalize 类里，输出 Standard 的 11 个，BatchedExperts 的 5 个，PaddedStandard 的 1 个（DeepEP v2）。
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
原文第六章第 1、9 节。第三处差别是加权求和在专家段做（NoOP）还是交给 finalize（`BatchedTritonExperts` 是 Delegate）。kernel 位置：`fused_moe.py`（Triton）、外部库 `deep_gemm`、`csrc/quantization/w8a8/cutlass/moe/`、外部库 `flashinfer`、`csrc/moe/marlin_moe_wna16/`、`fused_batched_moe.py`。
专家段能和哪些 prepare/finalize 拼、能做哪些量化格式，都写在专家类的能力声明里；构造模型时逐个询问这些声明来选实现，在《MoE 层（下）：选择、调参与接入》。
</aside>

---

## 08 · MoE 层（下）：选择、调参与接入

**同时绑三样，决定拆成两次：构造时选专家实现，每步查分块参数**

| | 第一次决定 | 第二次决定 |
|---|---|---|
| 绑什么 | 专家权重的布局、跨卡通信方式 | 本步的 token 数 |
| 什么时候 | 构造时选；加载后转换权重、拼装 | 每步，专家实现的 `apply` 开头 |
| 候选在哪 | `fused_moe/oracle/` 的九个文件 | `fused_moe/configs/` 下 369 个调优 JSON |
| 选不到时 | 报错 | 用默认配置，打一条 warning |
| 结果存在哪 | 层上的 `quant_method.moe_kernel` | 不存 |

<aside class="notes" markdown="1">
原文 /moe-layer-operators-selection-and-integration.html，第二、三、五章。第一次：`quant_method.__init__` 调对应量化格式的 `select_*_moe_backend`，按平台和配置排出候选，逐个 `try_backend`；每个专家类用 `is_supported_config` 的 14 项检查回答能不能做（第三章第 3 节）。选中之后才转换权重、拼 kernel，之后不能再换（第三章第 6 节）。手动指定用 `--moe-backend`，指定的后端不支持时报错，不退回自动选择；自动选择走完候选表没人答应也报错（第三章第 5 节）。
跨卡通信方式经激活格式筛掉候选（附录第 7 节）：不用 all2all kernel、`allgather_reducescatter`、`deepep_high_throughput` 等是 Standard；`deepep_v2` 是 PaddedStandard；`deepep_low_latency`、`nixl_ep`、`mooncake_ep`、`alltoall_batched` 是 BatchedExperts，只剩各家的 batched 版。`_supports_parallel_config` 是第二道筛子。
每步的决定只能在不改变权重摆法和激活格式的范围内做；开了 CUDA Graph 时只在捕获时执行，M 是捕获尺寸（第五章第 6 节）。
</aside>

<!-- v -->

### 逐个问，第一个全过的就用它

![换成 DeepEP low-latency 之后，前 10 个候选各卡在哪一项检查](/img/in-post/moe-layer-operators-selection-and-integration-rejected-chain.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文第三章第 2 节。Qwen3-Next 的 FP8 版，两张 H100，专家分到两张卡，通信用 DeepEP low-latency。它收到的数据是一个专家一格（`BatchedExperts`），多数实现只写了一行一个 token 的版本。只开张量并行时问第一个 `TritonExperts` 就选中了。
</aside>

<!-- v -->

### 常见部署选到谁

![六种量化格式在 H100、B200 上各选到哪种专家实现](/img/in-post/moe-layer-operators-selection-and-integration-who-gets-picked.svg){: style="max-height: 440px"}

**同一种格式，结果随 GPU 和并行方式变**

<aside class="notes" markdown="1">
原文第四章第 1 节、附录第 7 节的判断表（按 v0.35.0 源码推出，未运行）。H100 bf16 行：装的 FlashInfer 没有 `cute_dsl_fused_moe_bf16` 时是 `TritonExperts`。H100 FP8 分块：`ep_size` 为 1 时 Triton 提到最前，大于 1 时 FlashInfer CUTLASS 提到最前；DeepEP low-latency 时是 `BatchedDeepGemmExperts`。B200 上换并行方式会换类，不一定换 kernel 库：TRT-LLM 的几个后端都是「Monolithic 版优先，开了 all2all 就落到 Modular 版」，因为 Monolithic 版自己做路由，只看得到本卡的 token。
H100 上 NVFP4 其实按 W4A16 跑：没有一个 9.0 上的后端执行 NVFP4 的激活量化，日志有 `runs … activations as unquantized` 的警告；设 `VLLM_STRICT_QUANT_SCHEME=1` 让它落到更慢的模拟实现。没装 humming-kernels 时 W4A16、NVFP4 落到 `MarlinExperts`。AMD 上默认落到 Triton，设了 `VLLM_ROCM_USE_AITER=1` 才用 AITER。
候选顺序的依据（附录第 6 节）分三种：注释写了原因的（DeepEP v2 的补齐行、Hopper 上未量化 FlashInfer kernel 比 Triton 慢、consumer Blackwell 的共享内存限制）；只写了偏好、没附基准的（Hopper 上分块 FP8「张量并行偏好 Triton、专家并行偏好 FlashInfer CUTLASS」，Humming 只在 9.0 上排到 Marlin 前）；只写偏好、但能从接口推出原因的（TRT-LLM 的 Monolithic 版排在 Modular 版前：它只接不用 all2all 的部署，排前面不会让谁选不到 TRT-LLM，两者都答应时它连路由一起做、做的事更少）。
</aside>

<!-- v -->

### 块取多大，看每个专家分到几行

![同样 1024 个 token，Qwen3-Next 平均每个专家 20 行，Mixtral 平均 256 行](/img/in-post/moe-layer-operators-selection-and-integration-rows-per-expert.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第五章第 1、2 节。一块只能有一个专家，不满的补空位：块大了空位多，块小了同一个专家的权重要重复读。平均行数是 M × top_k ÷ E。图里的 32 和 128 都来自 vLLM v0.35.0 自带的调优文件（FP8、两张 H100 张量并行）。行数的 4 倍不超过专家数时连排序都省了：Qwen3-Next 上是一步不超过 12 个 token。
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
原文第五章第 3–5 节。入口是 `try_get_optimal_moe_config`；`VLLM_TUNED_CONFIG_FOLDER` 指向自己的调优文件。没有本机 GPU 的调优文件不报错，只有告警 `Using default MoE config. Performance might be sub-optimal!`。同样每步才定的还有要不要排序、DeepGEMM 还是 Triton（`TritonOrDeepGemmExperts`）、共享专家和谁重叠。
共享专家的重叠（第六章）：prepare/finalize 支持异步时，`_finalize` 发起合并之后、等它完成之前算共享专家。DeepEP high-throughput 的合并跑在通信 stream 上，和计算 stream 上的共享专家同时进行；DeepEP low-latency 把合并拆成「发」和「收」两次启动，共享专家排在中间。
</aside>

<!-- v -->

### 加一种专家实现与验收

- 写一个 `FusedMoEExpertsModular` 的子类
- 实现六个能力声明，加 `workspace_shapes`、`finalize_weight_and_reduce_impl`、`apply`
- 在对应 oracle 的枚举、`backend_to_kernel_cls`、候选表、名字映射里登记
- 先排在候选表末尾，用 `--moe-backend` 手动指定验证，有性能数据再往前挪
- 能力声明宁可少报，让 oracle 落到别的后端，也不要答应了做不对
- 组合测试和逐专家循环的 `torch_experts` 比，bf16、FP8、INT8 容忍度 3e-2
{: .fragments}

<aside class="notes" markdown="1">
原文第七章、第八章。落地第一步：先用 PyTorch 原语把专家计算写成子类，声明 `Standard`、自己做加权求和，在组合测试里和 `torch_experts` 对上，再把 `apply` 里的计算换成自己的 kernel、写权重转换；kernel 有分块参数的，补默认值和目标 GPU 的调优配置；要支持 DeepEP low-latency 一类通信方式的，再写一个声明 `BatchedExperts` 的版本。
`test_modular_kernel_combinations.py` 把登记的 prepare/finalize 类和专家类两两配对。树外插件用 `Platform.get_moe_backends()`（v0.35.0 只有 FP8 的 oracle 接了）、`CustomOp.register_oot` 或 `PluggableLayer.register_oot`。确认线上选中了谁，看 DEBUG 日志或读 `quant_method.moe_kernel`。
MoE 两篇的常见误区：「`--moe-backend` 指定的后端不支持时会退回自动选择」；「新 GPU 没有调优文件会报错」；「每步的决定可以换权重摆法」；「通信方式和专家 kernel 各自独立选」。
</aside>

---

## 09 · 通信算子——all-reduce 及其与计算的重叠

**消息大小跨四个数量级，每次调用按大小挑实现**

| 场景（Llama 3 8B，bf16） | token 数 | 一次 all-reduce 的消息 |
|---|---|---|
| 1 个请求 decode | 1 | 8 KiB |
| 64 个请求一起 decode | 64 | 512 KiB |
| 一步 prefill 8192 个 token | 8192 | 64 MiB |

<aside class="notes" markdown="1">
原文 /communication-operators-all-reduce-and-overlap.html，第二章。张量并行下行并行线性层的输出是部分和：2 张卡、4 个数的手算里两张卡的部分和是 [1, 2] 和 [10, −1]，相加得 [11, 1]。消息大小和卡数无关，只和输出形状有关。一层两次（`o_proj`、`down_proj`），32 层 64 次，加嵌入层一次，每步 65 次。8 KiB 的消息时间全花在固定开销上，64 MiB 的全花在搬数据上；固定开销小的实现和带宽利用高的实现不是同一个。
结构是两级：启动时每个候选探测一次，结果存成 `disabled` 一类的布尔值；每次调用按固定顺序问 `should_*`，第一个答应的执行，最后一个候选无条件接。判断只读元信息，不碰 GPU。最小实现（第三章）用张量列表模拟多个 rank。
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
原文第四章。三类数据通路：直接读对方显存（固定开销最小，要 P2P）、交换机多播（大消息带宽高，要 NVSwitch）、NCCL（什么都接）。`CudaCommunicator` 里有 8 个候选加一个 `torch.distributed` 兜底；表里没列的还有 FlashInfer PCIe IPC（默认关）、ROCm 上的 AITER custom all-reduce 和 QuickReduce。各自的范围是一张按 compute capability 和卡数查的上限表。custom all-reduce 的硬件条件：单机，2 卡或多卡全互连，不超过 8 卡。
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
原文第五章第 2、4 节。单机 H100，NVSwitch，默认开关，bf16，隐藏维 4096，不开编译；FlashInfer 一列是上界。判断链顺序：先问 FlashInfer 并记下答案 → NCCL 对称内存 → QuickReduce → FlashInfer PCIe IPC → FlashInfer → AITER custom → vLLM custom → PyTorch 对称内存 → pynccl → `torch.distributed.all_reduce`。链里没有 `else`。日志里列的顺序和这条链不完全一样，排查时以代码为准。
开编译时 all-reduce 与 RMSNorm 融成一个 kernel（第六章）：`PassConfig.fuse_allreduce_rms`，CUDA 上要 TP > 1、装了 FlashInfer、算力 9.0 或 10.x；只对 token 数不超过 `max_token_num` 的编译范围生效（H100、TP = 4 上是 256），范围之外仍走判断链。
代价与 CUDA Graph（第八章）：所有候选的缓冲区常驻（TP = 4 时 custom all-reduce 16 MiB + 8 MiB，PyTorch 对称内存 32 MiB）；同一个请求的结果可能随拼批对象而变（`VLLM_BATCH_INVARIANT=1` 管住）；all-reduce 在图内，判断在捕获每张图时做一次，所以 `should_*` 只能依赖捕获时就确定的东西。
加一个候选（第七章）：默认 `disabled = True` 逐项放开；`should_use` 上限先取保守值；先放在 pynccl 之前的最后一位；做基准再定上限和位置。
</aside>

<!-- v -->

### 拆成 reduce-scatter + all-gather，才能和 GEMM 重叠

![行并行 GEMM 与 reduce-scatter 的三种排法：不重叠、分块流水、单 kernel 融合（TP = 4，rank 0，示意）](/img/in-post/communication-operators-all-reduce-and-overlap-timeline.svg){: style="max-height: 440px"}

**拆开后每块数据只有一个去向，GEMM 算完一块传一块**

<aside class="notes" markdown="1">
原文第九章，图在第九章第 3 节。序列并行把行并行层之后的 all-reduce 换成 reduce-scatter，列并行层之前加 all-gather，中间逐 token 的加残差、RMSNorm 每卡只做 1/n；搬的字节数没有变多。手算：两张卡 [1, 2, 3, 4] 与 [10, 20, 30, 40]，reduce-scatter 后 rank 0 得 [11, 22]、rank 1 得 [33, 44]，all-gather 后与 all-reduce 相同。
三种做法（第十章第 1 节）：分解成几次小 GEMM、两条 stream 交替（PyTorch `fused_matmul_reduce_scatter`、Transformer Engine 的 `pipeline` / `ring_exchange`）；一个 kernel 里 GEMM warp 写 tile、通信 warp 用交换机规约（vLLM `GemmRsAr`，Blackwell）；GEMM kernel 按信号读输入（PyTorch `_async_input_mm`）。要求的硬件条件一种比一种多，适用范围一种比一种窄。
</aside>

<!-- v -->

### 重叠怎么选：token 够多才融合

| 场景 | 选什么 |
|---|---|
| 模型没写序列并行（vLLM 里的大多数模型，包括 Llama） | all-reduce 的判断链 |
| 序列并行开着，行并行层之后每卡 token 少于 128 | 普通 GEMM + `sp_reduce_scatter` |
| 同上，token 够多，SM100，`VLLM_ENABLE_GEMM_RS=1` | `GemmRsAr`（RS 模式） |
| 列并行层之前，每卡至少 1024 个 token、bf16、不在捕获 CUDA Graph | `fused_all_gather_matmul` |
| 训练，Megatron-LM + Transformer Engine | `--sequence-parallel --tp-comm-overlap` |

**门槛和 all-reduce 相反：GEMM 越大越值得切开交错**

<aside class="notes" markdown="1">
原文第十章第 6、7 节。门槛的出处：`should_run` 的注释（小 M 走不融合的路径更快）；MiniMax-M3 的常量注释（少于 1024，TP4 GB300 上测得）；`_FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK` 的注释（B300、TP4、K = 8192 上测得）。torchtitan 用 `torch.compile` 时打开 `_micro_pipeline_tp`，由 Inductor 改写成 PyTorch 的两个融合算子。vLLM v0.35.0 没有通用的序列并行改写，由模型代码调 `sequence_parallel.py`。
接一种新的 GEMM + reduce-scatter 融合 kernel：进程级对象与 `maybe_init_xxx`、`can_run(linear)`（构造时对每个投影层调一次）、`should_run(x)`（每次调用，只看形状）、`apply`、`kernel_warmup` 登记预热、默认关的开关、模型代码里选。没有统一的判断链可插：只有模型代码知道哪个线性层后面跟着 reduce-scatter。
测试（第十一章）：kernel 和「`torch.mm` + `dist.reduce_scatter_single`」比，覆盖 token 数不是 128、不是卡数倍数的形状；all-reduce 候选和直接相加逐位比。
本篇常见误区：「all-reduce 用哪个实现启动时就定了」；「开了 CUDA Graph 判断链照样每步走」；「没被选中的候选不占资源」。
</aside>

---

## 10 · 采样算子——每步按请求选实现

**这一批能不能走融合采样，要看本步各请求的参数**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：vLLM v0.35.0 一步采样的两条路与分叉点
flowchart LR
    LG["logits<br/>每个请求一行"] --> PRE["前处理（原地）<br/>bias、惩罚、temperature、min-p"] --> DEC{"这一批能走<br/>融合采样？"}
    DEC -- "是" --> FUS["融合采样<br/>过滤和抽样在一个 kernel 里"] --> OUT["每个请求<br/>一个 token 编号"]
    DEC -- "否" --> FIL["过滤<br/>apply_top_k_top_p"] --> GUM["Gumbel-max 抽样<br/>gumbel_sample"] --> OUT
```

<aside class="notes" markdown="1">
原文 /sampling-operators.html，图在第四章第 1 节。采样四步：temperature、top-k、top-p、抽样；Gumbel-max 不做 softmax 也能按概率抽（第二章）。融合采样是 `flashinfer_sample` 或 `xpu_sample`，随机数来自库自己或设备默认的发生器；分步采样的 Gumbel kernel 噪声由（seed，位置，token 编号）散列得到，所以能按请求复现、能和贪心混批，temperature 为 0 的行直接 argmax（第三章第 3、4 节）。
采样之前的改写（第六章）：model runner 里先屏蔽固定 token、应用结构化输出的 bitmask；`Sampler` 里依次是 logit bias、惩罚、屏蔽词、自定义 processor、思考预算、温度、min-p。都是一个 kernel 处理整批，每行按请求槽位读自己的参数；它们只改 logits 的值，不影响融合采样的选择，融合 kernel 要保证 −∞ 的 token 不被抽到。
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
原文第四章第 2–8 节。判断是 `Sampler.sample` 里的 `fused_sampler_eligible`，读的是 CPU 上的 NumPy 数组。启动时探测一次融合 kernel 能不能用（`use_flashinfer`、`use_xpu_sampler`）。FlashInfer 采样不可用的 CUDA 机器上，分步是 Triton 过滤 + Gumbel；CPU 上是 CPU 过滤 + `gumbel_sample_cpu`。FlashInfer 采样要一张 SM 数多于 16 的 NVIDIA 卡。
</aside>

<!-- v -->

### 投机解码：有草稿 token 时整批走拒绝采样

| 这一步的 batch | 走哪条路 |
|---|---|
| 没开投机解码，或所有请求都没有草稿 token | `Sampler`：按四个条件在融合与分步之间选 |
| 至少一个请求有草稿 token | `RejectionSampler`：整批走四个 Triton kernel |

Table: 普通采样与投机解码验证的选择

- 逐个按 min(1, p/q) 接受；第一个被拒处从 (p − q)+ 归一化后重采样；全接受再抽一个 bonus
- 每个位置的输出分布严格等于目标分布
- `RejectionSampler` 里没有融合采样，四个排除条件不起作用

<aside class="notes" markdown="1">
原文第七章，表在第七章第 4 节。一轮输出 1 到 k + 1 个 token；一个位置上输出 x 的概率是 $$\min(p(x), q(x))$$ 加上被拒后从剩余分布抽中 x 的概率，两部分相加正好是 $$p(x)$$。贪心请求：草稿 token 等于目标的 argmax 就接受，否则直接输出目标的 argmax。vLLM 的 `draft_sample_method` 默认 `greedy`，草稿概率按 one-hot 处理；`probabilistic` 要完整的草稿 logits，多占显存。
四个 Triton kernel 复用 `Sampler` 的前处理和种子；这一步没有草稿的请求只抽 bonus，结果和普通采样的分步路径相同。选择在 `GPUModelRunner.sample` 里按 `num_draft_tokens` 二选一。
</aside>

<!-- v -->

### 每步才定的代价与接入

- 每步多几次判断：都不碰 GPU，但排在每一步的 CPU 时间里
- 结果可能随 batch 的组成而变：和带 seed 的请求拼批，就从融合换到分步
- 采样在 CUDA Graph 之外，每步都真的判断
- 测试矩阵变大：每个候选、候选之间的边界、混合批都要测
- 加一种融合 kernel 改四处，契约是统计等价：支撑集、健壮性、分布检验

<aside class="notes" markdown="1">
原文第九章、第五章、第八章。all-reduce 与采样的共同结构（第九章第 1 节）：都是两级，启动时把这台机器上永远不可能用的候选排除掉，存成一个布尔值；每步在剩下的里面按输入选。all-reduce 由每个候选自己的 `should_*` 回答，采样由调用方统一判断（候选少，条件相同）；兜底分别是 pynccl 和「过滤 + Gumbel」。
批不变：需要「同一个请求不管和谁拼批，输出都一样」时，采样一侧给请求带上 `seed`，它所在的批就都走由（seed，位置）决定噪声的 Gumbel kernel。
加一种融合采样 kernel 的落地顺序：先过支撑集测试和健壮性测试（含大量 −∞ 的输入）→ 分布检验（只有 top-k、只有 top-p、两者都有）→ 写 `xxx_sampler_supported` 接进 `Sampler.__init__` → 接进 `sample` 和 `_sample_random`，核对四个排除条件哪些对它仍然成立 → 登记预热。
本篇常见误区：「带 seed 的请求也能走融合采样」（整批都走分步）；「开了投机解码还会用融合采样」（有草稿的步整批走拒绝采样）。
</aside>

---

## 11 · 带反向的算子

**训练算子多三样：反向、留到反向的张量、能原样重放**

![RMSNorm 两种写法在四个数上建出的 autograd 图：节点、边与保存的张量](/img/in-post/operators-with-backward-autograd-graph.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /operators-with-backward.html，图在第三章第 2 节。源码版本：PyTorch v2.14.0、Megatron-LM core_v0.18.0、Transformer Engine v2.18、torchtitan v0.3.0。沿用 x = [1, 2, 3, 4]、weight = [1, 0.5, 1.7, 1]。
反向算什么（第二章）：输入是损失对输出的梯度和前向留下的量，输出是损失对每个输入的梯度；RMSNorm 对 `x` 的梯度有两项，直接的一条和经过 r 的一条（整行一次规约）。g = [1, 0, −1, 2] 时梯度是 [0.317679, −0.094938, −0.763159, 0.540419]，有限差分给出同样的数。为了反向，前向会多返回每行的 r（PyTorch 的 `_fused_rms_norm`、TE 的 `nvte_rmsnorm_fwd`）。
图：前向每调一次可求导的算子建一个节点，`_saved_*` 是保存的张量。原语写法多存一份和输入一样大的 `u = x * r`，反向公式里并不需要它。三个版本（第五章第 5 节）：[8, 16] float32 输入，原语版 8 个节点、1120 字节；Function 版、custom_op 版 3 个节点、608 字节。换到 Llama 3 8B、8192 个 token，原语版每个 RMSNorm 多存 64 MiB，32 层一共多 4 GiB。
反向写得对不对 `gradcheck` 能查出来；保存量和重放决定显存够不够、重计算之后梯度还对不对，出了错程序不会报。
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
原文第四章。前两种是 PyTorch 自带算子的做法，后三种是自己写算子时的做法。`derivatives.yaml` 必须进 PyTorch 主仓库，构建时生成节点类；`register_autograd` 的 `setup_context` 只看得到输入和输出，只接受函数式算子；手写融合 kernel 套在后两种里面。「什么都不写」要求前向能用原语拼出来，前向反向的 kernel 数各等于原语个数。什么时候选哪种在第四章第 6 节。
第五种的最小 Triton 版（第五章第 6–8 节）：前向一个 program 算一行，留下每行的 `rstd`；反向 `dx` 也按行算，难点是 `dw` 要把所有行加起来，而 program 之间不能互等。原子加和分组加锁的结果随调度变；这里每个 program 负责固定的一组行、在寄存器里加完写一行部分和，第二步按列相加，结果逐位可复现（TE 的 `rmsnorm_bwd` 也这样做）。两个 kernel 照 custom_op 版接成算子，Fake 实现要按累加精度报 `rstd` 的类型，再和 CPU 参考对拍、跑 `gradcheck`。
</aside>

<!-- v -->

### 为反向保存多少：SwiGLU 三种写法

| 写法 | 保存的张量 | 一层 | 32 层 |
|---|---|---|---|
| 原语：torchtitan 的 `F.silu(w1(x)) * w3(x)` | `silu` 的输入，乘法的两个乘数 | 672 MiB | 21 GiB |
| Megatron-LM 的 `SwiGLUFunction` | 输入 `y`，bf16 | 448 MiB | 14 GiB |
| 同上，打开 `fp8_input_store` | `y` 的 FP8 副本 | 224 MiB | 7 GiB |

**峰值在前向刚结束、反向刚开始的那一刻**

<aside class="notes" markdown="1">
原文第六章第 1、2、6 节。Llama 3 8B，8192 个 token，不开重计算、不开编译，按求导规则和源码推出；FFN 中间维度 14336，一个 [8192, 14336] 的 bf16 张量是 224 MiB。节点存的是对前向那块内存的引用加一个版本号，原地修改被保存的张量会在反向时报错，所以训练算子默认是函数式的。
几种省法的账（SwiGLU 一层，按硬件峰值算的下限估计）：只存输入 448 MiB，反向多算一次 sigmoid；再转 FP8 224 MiB，两次类型转换各约 0.21 ms，反向梯度带量化误差（随机输入上 `swiglu_back` 的梯度误差实测 2.9%，bf16 舍入是 0.17%）；卸载到 CPU，GPU 上 0，前向反向各约 7.3 ms（PCIe Gen5 x16）；重算整个 MLP，0，约 2.9 ms，这一段必须能重放。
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
原文第七章第 2–4 节。重算把一段前向执行两遍，并且假定两遍给出同样的结果。`torch.utils.checkpoint` 默认只恢复 CPU 和当前设备的默认 RNG 状态，只比两遍张量的形状；算子自建的 `torch.Generator`、框架自管的命名状态不恢复。第三条有版本检查兜着。Megatron-LM 为命名的 RNG 状态自己写了 `CheckpointFunction`，TE 为 FP8 的 scale 在重算前换回旧值。
</aside>

<!-- v -->

### 验收：三类检查各查一样东西

| 检查 | 查什么 | 不查什么 |
|---|---|---|
| `gradcheck` / `gradgradcheck` | 反向公式和前向在数学上对得上 | kernel 在 bf16 下的数值、登记是否合规 |
| `opcheck` | 登记是否合规，编译后的结果与梯度是否一致 | 公式本身对不对 |
| 数值比对 | 融合 kernel 的输出和参考实现在容忍度内一致 | 公式与登记 |

Table: 带反向的算子的三类检查

- 随机算子再加一项：同一个种子，开、关重计算各跑一次比梯度

<aside class="notes" markdown="1">
原文第八章。`gradcheck` 用 float64 的有限差分查公式，所以训练算子还要有一条 float64 的路径。`opcheck` 里和反向有关的两项是 `test_autograd_registration` 和 `test_aot_dispatch_dynamic`，样例输入要有需要梯度的。
同一个算子在推理与训练里各交什么（第八章第 5 节）：训练算子的契约里可能多一个留给反向的输出（如 r）；反向要用的张量从前向占到反向；默认函数式，不原地写回；随机数可恢复、前向没有一次性副作用；还要一条 float64 的路径；用哪个实现由训练框架的后端与配置开关定（Megatron-LM 里一个层算子有几种实现，第八章第 4 节）。
落地顺序：原语版手算核对 → 逐个原语列出保存什么，换成真实形状算字节数乘上层数 → 保存量或 kernel 数成问题、编译器又解决不了时写 `autograd.Function` 或 `custom_op` → `gradcheck`、`opcheck` → 需要时把 `backward` 换成融合 kernel → 有随机数或状态时开关重计算比梯度。
本篇常见误区：「`gradcheck` 过了就验收完了」；「原语拼出来的最省事也最省显存」；「`torch.utils.checkpoint` 会恢复全部随机状态」；「存 FP8 只省显存」。
</aside>

---

## 12 · 融合优化器

**优化器的一步是作用在全部参数上的原地算子**

| 内容 | 字节 / 参数 | 合计 |
|---|---|---|
| 参数 | 4 | 32.1 GB |
| 梯度 | 4 | 32.1 GB |
| `exp_avg`（$$m$$） | 4 | 32.1 GB |
| `exp_avg_sq`（$$v$$） | 4 | 32.1 GB |
| 优化器状态小计（$$m$$ + $$v$$ + `step`） | 8 | 64.2 GB |

<aside class="notes" markdown="1">
原文 /fused-optimizer-operators.html，第二章第 3 节。Llama 3 8B（8,030,261,248 个参数）用 float32 的 AdamW。AdamW 每个元素读参数、梯度、m、v，写参数、m、v。状态是每个参数张量一份 `exp_avg`、`exp_avg_sq` 和一个 `step`（291 个参数张量），惰性创建。它不在模型的前向里，每步训练的最后调用一次。最小实现（第三章）在 CPU 上写单张量循环、foreach、逐元素融合三种，与 `torch.optim.AdamW` 逐步比对。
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
原文第四章第 1–3、7 节。账面数字，按 v2.14.0 的装表规则推算，未在 GPU 上实测。for-loop 每个参数张量 9 次运算；foreach 用 `torch._foreach_*` 变成 9 次算子调用，但每个元素仍被读写 20 次；fused 是 `_foreach_add_` 加一次 `_fused_adamw_`，每个元素读写 7 次。`_fused_adamw_` 按 65536 个元素一块、每次启动最多 320 块（CUDA 13 构建时 2240 块）分批：384 次或 55 次启动。对这种大模型，foreach 的 kernel 启动次数不比 for-loop 少，省的是 Python 和 Dispatcher 的调用次数。一步合计访存：for-loop 与 foreach 642 GB，fused 225 GB；两个矩用 bf16 时 161 GB。
</aside>

<!-- v -->

### 默认不是 fused，框架各有选法

- PyTorch：`fused`、`foreach` 都不指定时，参数全在 CUDA 等设备上用 foreach，在 CPU 上用 for-loop
- fused 必须显式传；不支持对优化器求导和 TorchScript
- torchtitan：配置项默认 `"fused"`，另有把 $$m$$、$$v$$ 存成 bf16 的选项
- Megatron-LM：按 `import` 是否成功在 TE、Apex、PyTorch 之间回退
- 退到 PyTorch 时没有传 `fused`，走的是 foreach，并失去 precision-aware 选项

<aside class="notes" markdown="1">
原文第四章第 4–6 节、第五章。fused 配合 `GradScaler` 时把反缩放和 inf 检查并进 kernel（每参数 32 字节）。TE 的 `FusedAdam`：m、v 的类型可选 float32、float16、bfloat16、uint8（表示 FP8），`master_weights=True` 时多存一份高精度参数副本；只支持 GPU，不支持 AMSGrad。Megatron-LM 的回退只有一条 `warnings.warn`，看模块变量 `USING_PYTORCH_OPTIMIZER`；它定在导入时是因为依赖探测，不是绑了什么。
</aside>

<!-- v -->

### 自己写一个融合优化器交四样

- kernel：逐元素融合，每个元素读写 7 次
- schema：张量列表上的原地算子，用 `Tensor(a!)[]` 标出会被写的列表
- `Optimizer` 子类：状态放在 `self.state[p]` 里，`step` 里调这个算子
- 测试：与单张量循环版逐步比对参数和状态，float64，至少走过两步
- 状态丢了不报错：验收要有「存、读、再走一步」，并确认只恢复参数时结果确实不同

<aside class="notes" markdown="1">
原文第六章、第七章。CUDA 上 `_fused_adamw_` 经 `FusedAdamWKernel.cu`、`fused_adamw_impl.cu` 到 `fused_adam_utils.cuh` 的 `adam_math`。PyTorch v2.14.0 的 `test/test_optim.py`：`test_foreach_matches_forloop`、`test_fused_matches_forloop`、`test_fused_does_not_step_if_foundinf`、`test_fused_mixed_precision_state_init`。测试要覆盖「没有梯度的一步」。
优化器状态的约束（第七章）：不在前向里，不受重计算和多卡归约牵扯，跟着参数切分；要录进 CUDA Graph 时步数必须在 GPU 上，参数组设 `capturable=True`（TE `FusedAdam(capturable=True)` 把步数和学习率都变成 GPU 上的张量）。上多卡前登记 DTensor 的分片策略，在 profiler 的 `Optimizer.step#…` 区间里确认调用的是自己的算子。
本篇常见误区：「`torch.optim.AdamW` 默认就是 fused」；「foreach 一定省 kernel 启动」；「checkpoint 丢了优化器状态会报错」。
</aside>

---

## 13 · FP8 训练算子：缩放系数从哪来

**delayed scaling 用历史的 amax 定 scale，挡不住第一次出现的尖峰**

| 定 scale 的办法 | scale | 0.5 | 1.9 | −3.0 |
|---|---|---|---|---|
| delayed，取历史最大（2.5） | 179.2 | 0.5022 | 1.8973 | **−2.5** |
| delayed，取最近一步（1.6） | 280 | 0.5 | **1.6** | **−1.6** |
| current，取本步（3.0） | 149.33 | 0.5022 | 1.9018 | −3.0 |

<aside class="notes" markdown="1">
原文 /fp8-training-operators.html，第二章第 3 节。前三步的 amax 是 2.0、2.5、1.6，scale = 448 / 2.5 = 179.2；第四步输入 [0.5, 1.9, −3.0]。整数舍入模拟：−3.0 × 179.2 = −537.6，截成 −448，除回得 −2.5，误差 17%。这一步结束后 3.0 被记进历史，下一步 scale 变成 149.33。delayed scaling 省掉量化前求 amax 的那一遍读和插在前向中间的通信，换来跨步状态。
TE 的 `fp8_meta`（第四章第 1 节）：一个 `Linear` 前向 `scale` [3]、`amax_history` [1024, 3]，反向 [2]、[1024, 2]，约 20 KiB；前向只读 scale、只写历史第 0 行，退出 autocast 时归约、更新、滚动。这份状态经 `get_extra_state` pickle 成 `uint8` 张量进 checkpoint（第一次前向才创建，不能登记成 buffer）；TE v2.18 默认拒绝加载这份 pickle，要设 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`；空的 `_extra_state` 被静默跳过。
</aside>

<!-- v -->

### 四种 recipe 的 scale 各从哪来

| recipe 类 | scale 从哪来 | 粒度 | 跨步状态 |
|---|---|---|---|
| `DelayedScaling` | 前面若干步的 amax | 整个张量，FP32 | 有：`scale` 与 `amax_history` |
| `Float8CurrentScaling` | 这一步、这个张量的 amax | 整个张量，FP32 | 无 |
| `Float8BlockScaling` | 这一步、这一块的 amax | 1×128 或 128×128，默认取 2 的幂 | 无 |
| `MXFP8BlockScaling` | 这一步、这一块的 amax | 1×32，E8M0 | 无 |

**只有 delayed 带跨步状态，另外三种的 scale 都取自这一步**

<aside class="notes" markdown="1">
原文第六章第 1 节（TE v2.18）。默认激活和梯度 1×128、权重 128×128；32 是 `MXFP8_BLOCK_SCALING_SIZE`。另有 4 bit 的 `NVFP4BlockScaling`（每 16 个一个 E4M3 scale 加一个全局 FP32 scale）和 `CustomRecipe`。读几遍输入：delayed 一遍；current 两遍（第一遍只为求 amax，TE 文档列为它的主要开销）；按块与 MXFP8 在一个 kernel 里求 amax 和转换，一遍。
E4M3 每个 2 的幂区间只有 8 个值（第六章第 2 节）；scale 取 2 的幂只改指数不改尾数，粒度的作用是让量级差很多的部分各自不掉进次正规数区：量级差到 $$10^5$$ 时整个张量一个 scale 有 44% 的元素被舍成 0（112 / 256），按块时误差不变（第七章第 6 节）；尖峰放大到 40000 时，整个张量一个 scale 把没有尖峰的行拖进次正规数区（768 个里 51 个变 0），按块和 MXFP8 的这几行不受影响，尖峰所在那一块则谁也救不了（第七章第 5 节，汇总在第 10 节）。行内有一列通道异常值时，1×32 比 1×128 少舍掉很多元素，这是 MXFP8 把块缩到 32 的理由（第七章第 7 节）；反向梯度上，delayed 和 current 默认用 E5M2，按块与 MXFP8 用 E4M3，误差约差一倍，来自格式而不是块长（第七章第 8 节）。scale 开销（第六章第 6 节）：`qkv_proj` 权重 1×128 或 MXFP8 1×32 都是 3.1%，128×128 是 0.024%。1×128、1×32 的行、列两份布局各自从高精度输入量化（第七章第 9 节、第八章第 5 节）。
</aside>

<!-- v -->

### 跨步状态带来的约束，换 recipe 就消失

| 约束 | delayed | current | 按块、MXFP8 |
|---|---|---|---|
| 重计算 | 要换回第一遍之前的状态 | 不用 | 不用 |
| 多卡 | 每步前向、反向各归约一次 amax | 序列并行时每次量化一次 all-reduce | 不需要 |
| checkpoint | pickle 成 `uint8` 张量 | `_extra_state` 是空张量 | 同 current |
| CUDA Graph | 登记、归约、更新放在回放之外 | 无事要放在回放之外 | 同 current |
| `torch.compile` | 不支持 | 可以 | 可以 |

**推理侧的 scale 加载时定死，这些约束本来就不存在**

<aside class="notes" markdown="1">
原文第五章、第九章第 1 节。Megatron-LM 因重计算在 FP8 时改用 TE 的 `checkpoint`；TE 的暂存、换回、恢复三个方法开头都写着「delayed scaling only function, noop for any other recipe」。多卡归约关掉时每个 rank 都要存状态。`check_recipe_support`：「DelayedScaling is not supported under torch.compile.」
状态的四个问题（第十一章第 1 节，对照优化器状态与 KV cache）：存在哪、谁在什么时候更新、怎样进 checkpoint、重放时怎么办。两类训练状态的共同点是丢了不报错：都有合法初值（0 和 1），算子照样能算，只是和不中断的训练不一样。它们和 KV cache 的分界在「活多久」：KV cache 是可以重算出来的缓存，训练状态是算不回来的历史。
</aside>

<!-- v -->

### 什么时候选哪种 recipe

| 情形 | 选 |
|---|---|
| GPU 是 SM 10.x | `MXFP8BlockScaling`（TE 在这类 GPU 上的默认） |
| GPU 是 SM 12.0 及以上 | `Float8CurrentScaling` |
| SM 9.0，张量里有量级差很多的部分 | `Float8BlockScaling`（要 CUDA ≥ 12.9） |
| 激活里有突发的尖峰 | 不选 `DelayedScaling` |
| 要用 `torch.compile` 编译含 TE 模块的模型 | 不选 `DelayedScaling` |
| 量化这一步带宽是瓶颈，且能接受跨步状态的约束 | `DelayedScaling` |

<aside class="notes" markdown="1">
原文第九章第 2 节。依据：TE 的 `get_default_fp8_recipe`（SM 10.x 用 MXFP8，SM ≥ 12.0 用 current，其余用 delayed）；按块缩放要 SM ≥ 9.0 且 CUDA ≥ 12.9；delayed 与 current 只要求 SM ≥ 8.9；尖峰那一步被截断，输出误差 0.62（第七章第 4 节）；要 FP8 attention 时不选 `Float8BlockScaling`。表里没有「哪种收敛更好」一列：收敛性要在自己的模型上比。
接入（第十章）：TE 里换 recipe 就是换传给 `autocast` 的对象，模块不用改；Megatron-LM 用 `--fp8-format` 打开 FP8、`--fp8-recipe` 选 recipe（`delayed`、`tensorwise`、`blockwise`、`mxfp8`、`custom`，默认 `delayed`），四种都传 `--fp8-format` 的格式；`--fp8-amax-history-len` 等只对 delayed 有用。从 delayed 的 checkpoint 改用别的 recipe，加载时仍要设那个环境变量。
验收（第十一章第 2 节）：delayed 手算一段 amax 序列逐步比 scale 和历史；存、读、再走一步与不中断的一致，只恢复参数时应当不一致；开、关重计算同一个种子比梯度；开归约时各 rank 的 scale 相等。current、按块、MXFP8 和参考实现逐位比量化后的值，`_extra_state` 是空张量。确认被选中：打印 `fp8_meta["recipe"]`，看量化后张量的类型。
本篇常见误区：「TE 的 FP8 状态是普通 buffer」；「换了 MXFP8 还要用 TE 的 `checkpoint`、关掉 `torch.compile`」（这些只为 delayed）。
</aside>

---

## 14 · 算子的运行与排障

**先确认实际跑的是哪个实现，再按症状查**

| 症状 | 先看什么 | 修在哪一层 |
|---|---|---|
| 进程起不来 | 报错类型：导入、登记、装表、参数解析 | 交付，或实现的签名、配置 |
| 选错实现或悄悄回退 | DEBUG 日志、层对象、判断条件 | 配置，或实现的能力声明 |
| 数值对不上 | 确认实现后，用同一份输入和参考实现比 | kernel；确有理由才在契约里放宽容忍度 |
| 变慢 | 是不是回退、融合没发生、缓存键变了 | 多数在配置 |

<aside class="notes" markdown="1">
原文 /operator-runtime-and-troubleshooting.html。例子是 `self.input_layernorm(hidden_states)`：Llama 3 8B 在 H100 上一步 decode，4 个请求，`[4, 4096]` 的 bf16。落地顺序：带 `VLLM_LOGGING_LEVEL=DEBUG` 启动一次，存下启动日志 → 找到出问题的那类算子选中了谁 → 起不来的看报错类型，在运行的按数值、性能查 → 隔离实验一次只改一个开关，用 profiler 核对实际启动的 kernel。对照实验时固定输入，依次单关 CUDA Graph、切 eager。
起不来（第八章第 3 节）：`ImportError`（`.so` 和 PyTorch、CUDA 对不上，重装匹配的 wheel）；schema 不匹配的 `ValueError`（实现的签名与参考实现不是逐字相同）；名字没登记的 `AssertionError`；同一个算子的顺序写进了两个参数的 `ValueError`。低比特线性层、attention 后端候选全被拒的 `ValueError` 也发生在启动时，消息里有每个候选的理由。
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
原文第二章、第三章第 1 节。默认开编译：`-O2`，`VLLM_COMPILE`、后端 Inductor；加 `--enforce-eager` 或 `-O0` 才不开。v0.35.0 在 CUDA 上给 44 个模型架构默认不开编译。随编译开关变的五个默认值：`custom_ops`、torch wrap、`rms_norm` 的候选顺序、CUDA Graph（`FULL_AND_PIECEWISE` 对 `NONE`）、融合 pass 的开关。
一次 RMSNorm 调用上的四个选择点：① `CustomOp.dispatch_forward`（构造层时，读实例的 `_forward_method`）；② 批不变开关 `VLLM_BATCH_INVARIANT`；③ 实现的候选顺序（已弃用的 vLLM IR 优先级表：info 日志 `Final IR op priority after setting platform defaults: …`）；④ PyTorch Dispatcher。线性层、attention、MoE 在构造时选，结果存在层对象上；all-reduce 和采样每步才选，不留记录。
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
原文第八章第 1 节，日志原文出自 v0.35.0 的源码；原文的表另有 RMSNorm、LoRA、线性注意力与 SSM、通信与 GEMM 的重叠、融合优化器、FP8 训练的 recipe 六行，后两行没有日志，读优化器对象的 `fused` / `foreach`、模块的 `fp8_meta["recipe"]` 和量化后张量的类型。线性层、attention、MoE 选中了谁的日志都是 debug 级，先带 DEBUG 重启一次；日志按名字去重，同一个模型里形状不同的层可能选到不同的 kernel，逐层确认要读层对象。INFO 级别下 MoE 能看到 `Using configuration from <路径> for MoE layer.` 或告警 `Using default MoE config. Performance might be sub-optimal!`；attention 能看到 `Using <布局名> KV cache layout.`。最后的依据是 profiler：`vllm_c` 的 RMSNorm 是 `rms_norm_kernel`，Inductor 生成的是 `triton_` 开头的 kernel。
</aside>

<!-- v -->

### 不透明算子的四项代价

![配置 ③ 在 Inductor 调度器里的节点与融合判定](/img/in-post/operator-implementation-routes-scheduler-extern.svg){: style="max-height: 400px"}

- 融合断开；要写 Fake 实现；原地修改要绕函数化；选择结果固化进编译产物

<aside class="notes" markdown="1">
原文第六章。Inductor 对非 Triton 的外部节点一律不融：外部调用前后的逐元素操作各自成为独立的 kernel，中间结果完整写回 HBM。v0.35.0 里保持不透明的几类：attention、MoE 层、DeepSeek V4 的 mHC 前后处理、块量化的 FP8 激活量化。不透明是一个要算账的决定。
与编译器的接口（第四章）：编译器既要看得见原语（才能融合），又要一个能整体替换的节点（融合 pass 才能匹配）；编译时选实现只能看 Fake 张量的元数据；选择结果和实现源文件的哈希都进编译缓存键，记在 `cache_key_factors.json`。
融合 pass（第五章）：`vllm/compilation/passes/fusion/` 下 13 个文件、18 个 pass 类，对象是不透明的手写算子、通信、引擎私有状态三类；O2 默认配置下 bf16 Llama 3 8B 的 H100 单卡一个都不开。
CUDA Graph 的切口也是融合的边界（第七章）：默认 `FULL_AND_PIECEWISE` 在 attention 处切图，切分在编译之前，所以 RoPE + KV 写入、attention + 量化的融合默认做不了；H100 默认 51 个捕获档位，上限 512 个 token，50 个请求填到 56。手写 kernel 进 CUDA Graph 的三个条件：不做主机同步；启动参数在捕获时固定；JIT 编译在捕获之前完成。
变慢（第八章第 6 节）：不开编译 RMSNorm 回退到原语（1 个 kernel 变 8 个）；开编译改用手写 kernel 反而变慢（不透明）；融合 pass 没生效；每次启动重新编译（对比 `cache_key_factors.json`）；`--enforce-eager` 连 JIT 预热一起关（改用 `-cc.mode=none -cc.cudagraph_mode=none`）。
本篇常见误区：「开编译时把手写 kernel 排到前面更快」；「`--enforce-eager` 只关编译」；「切到参考实现后恢复正常，就是原 kernel 算错」。
</aside>

---

## 15 · 多实现的选择与回退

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
原文 /multiple-implementations-selection-and-fallback.html，对照表在第四章第 5 节，另有八行：已弃用的 vLLM IR 优先级表（满足得最多）、编译期的融合 pass（兜底是原图）、LoRA、线性注意力与 SSM、通信与 GEMM 的重叠，以及训练侧三行。训练侧：PyTorch 与 Megatron-LM 的优化器都有兜底（单张量循环、`torch.optim.AdamW`），都没有「选了谁」的日志；FP8 recipe 没有兜底，硬件不支持就报错，因为换 recipe 就换了 scale 的算法，TE 不替部署者做这个决定。有兜底的都是不绑布局的；绑互不兼容持久布局的三套都没有兜底。低比特线性层缺的可解释性成本很低就能补上：把 `failure_reasons` 在 debug 级别打出来。
一次选择里的五个问题（第二章）：候选在哪登记、谁判断能不能做、几个都能做时取谁、全都不能做怎么办、怎么知道选了谁。H100 上 GPTQ 4 bit `qkv_proj`：`CutlassW4A8` 因激活不是 FP8 被拒，选中 Machete。
IR 满足前三条仍被弃用（第四章第 6 节）：四个条件评的是选择层做得好不好，不评这里该不该有一层；上游改成每家硬件一份模型代码、融合写进模型之后，同一份代码里要选的东西少了（RFC #42770、PR #63371）。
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

**改写了别的数据的选择，只能做一次**

<aside class="notes" markdown="1">
原文第三章第 1、2 节。前三格里的选择都只做一次；改写数据布局的两项（线性层 kernel、MoE 专家实现）和决定 KV cache 布局的一项（attention 后端）必须落在这里；`CustomOp` 落在这里是因为早定省事。每往下走一格，前面的选择被固化得更深：重排过的权重、编译缓存、CUDA Graph 里录下的 kernel。
三张表共十七行（第三章第 2 节：构造或加载时定、编译期或每步定、训练侧）逐行回答绑什么、什么时候定、结果存在哪和改写了什么、能否在运行中换：`CustomOp`、vLLM IR、低比特线性层、LoRA（两行）、attention、线性注意力与 SSM（两行）、MoE（构造时与每步两行）、all-reduce、通信与 GEMM 的重叠、采样（并入拒绝采样）、融合 pass、PyTorch 优化器、Megatron-LM 优化器、FP8 训练的 recipe。Megatron-LM 定在导入时是因为依赖探测，不是绑了什么。`PluggableLayer` 和按硬件分开的模型目录不选 kernel，第三章第 17 节单列。
执行方式改写「每步定」（第三章第 16 节）：all-reduce 和 MoE 的查表在回放 CUDA Graph 时每个捕获尺寸定一次；token 数不超过 `max_token_num` 的编译范围里，all-reduce 与 RMSNorm 在编译时就换成融合 kernel；采样在图外，每步判断。
</aside>

<!-- v -->

### 共用一份布局，就能在运行中切换

| 类 | 持久布局 | 运行中在谁之间切换 |
|---|---|---|
| `RDNAHybridW4A16LinearKernel`（ROCm 的 W4A16） | 4 bit 权重只存一份：int8，[N, K/2] | 行数少的走 HIP 的 skinny GEMM，其余走 Triton |
| `TritonOrDeepGemmExperts`（块量化 FP8 的 MoE） | 专家权重只做一套加载后处理 | 每步按形状：DeepGEMM 或 Triton |
| `FlashInferFp8DeepGEMMDynamicBlockScaledKernel` | 按块 FP8 权重只排一份 | M < 32 走 FlashInfer，否则 DeepGEMM |

**看的是候选之间是否共用同一份持久布局，不是算子有没有持久布局**

<aside class="notes" markdown="1">
前两行是原文第三章第 1 节；第三行出自《低比特线性层》第四章第 11 节。行数少的上限是 5 行（gfx1151 上 8 行）；skinny kernel 直接读这份缓冲区，Triton kernel 用 `w_q.view(torch.int32)` 把同一块内存看成 [N, K/8]。三个类都把切换做在一个候选的内部：对选择层来说各是一个候选，构造时照常只选一次。Machete 和 Marlin 之间做不到这一点，要的是两种排法，想在运行中换就得存两份权重。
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
原文第五章第 1–5 节。例：CUDA 上指定的 attention 后端不合格抛 `ValueError`；all-reduce 的判断链和 `TritonOrDeepGemmExperts` 静默回退；NVFP4 选到模拟实现打 warning 并列出理由；`choose_mp_linear_kernel` 抛 `ValueError`。每次调用的回退不能告警：decode 每一步都在发生，告警会淹没日志，要的是能事后统计。`--linear-backend` 只做到一半：后端有 kernel 但做不了时报错，后端在这种格式里没有 kernel 时回退。
兜底的代价（第五章第 4 节）：`qkv_proj` 原生 W4A16 读 12.98 MB、3.9 µs；解量化再乘多写、多读一份 50.33 MB 的 bf16 权重，合计 113.64 MB、33.9 µs，约 8.8 倍；整个 Llama 3 8B 的线性层每个 decode 步从约 1.07 ms 变成约 9.4 ms。所以 mixed precision 的表宁可在启动时报错。另两项代价：显存或速度二选一；掩盖首选实现的失效。
算子粒度（第六章）：原语和复合算子的回退最便宜（原图就是回退）；整层算子（MoE 层）只在结构稳定且收益显著的地方做，代价是接口膨胀（`FusedMoEFactory` 56 个参数）、编译器看不见内部、每个后端要实现整层。
越层写法（第七章）：选择写进共用的模型代码、kernel 的 launch 函数或环境变量时，部署者换不掉、日志里看不到、加实现要改调用方；上游对新模型有意接受了其中一部分，换取每家硬件的模型代码能单独优化。
本篇常见误区：「权重重排过，运行中就换不了实现」；「部署者可以给候选重新排序」；「满足的条件多，这个选择层就该留着」。
</aside>

---

## 贯穿线：绑什么，决定多交什么、什么时候定

| 绑的东西 | 在 RMSNorm 的基础上多交的 | 什么时候定 | 运行中能换吗 |
|---|---|---|---|
| 不绑（RMSNorm、激活） | 无 | 构造层时，或推迟到编译时 | 原理上能 |
| 权重布局（低比特线性层、LoRA） | 重排函数与能力声明；LoRA 是槽位与每步的编号表 | 构造时选，加载后重排；LoRA 槽位启动时分配 | 不能，除非候选共用布局 |
| 跨步的显存状态（KV cache、递推状态） | 状态布局；每步的写入、读取与元数据 | 构造层时 | 不能：状态已按它分配 |
| 本步属性（all-reduce、采样、MoE 分块） | 每个实现一个「这个输入我接不接」 | 每次调用；图和编译下每种形状一次 | 每次都可能换 |
| 为反向保存的张量 | 反向；保存哪些张量；能原样重放 | 每次前向时建图 | 由框架开关定 |
| 训练的跨步状态（优化器、delayed FP8） | 存在哪、谁更新、进 checkpoint、重放时怎么办 | 优化器在构造时；FP8 recipe 在进入 `autocast` 时 | 优化器实现原理上能换；状态丢了不报错 |

<aside class="notes" markdown="1">
《无状态小算子——RMSNorm、激活与 RoPE》第十章「别的算子多交什么」、《多实现的选择与回退》第三章的三张选择机制表、《采样算子》第九章第 4 节的对比表。RMSNorm 交的六样（契约、实现、选择、与编译器的接口、测试、交付）每个算子都要交。
定得越早，结果固化得越深（重排过的权重、按后端分配的 KV cache、编译缓存、CUDA Graph）；定得越晚，代价换成每步的判断、常驻的候选和随拼批而变的结果。同时绑两样的拆成两次定：MoE 构造时选专家实现、每步查分块参数；LoRA 启动时分槽位、每步建编号表。
</aside>

---

## 常见误区（一）

- 「算子 = kernel」——kernel 只是契约、实现、选择、编译器接口、测试、交付里的一步
- 「手写 kernel 总是更快」——开编译时它挡住前后的融合
- 「权重读错布局会报错」——不报错，算出另一组权重；候选全被拒时多数表直接 `ValueError`
- 「LoRA 慢在算力」——计算量不到基座的 1%，难在每行乘的矩阵不同
- 「换 attention 后端只是换一个 kernel」——KV cache 布局、写入、元数据、CUDA Graph 级别一起换
- 「线性注意力的状态能像 KV cache 一样回退」——覆盖式更新，回到过去只能靠提前存快照
{: .fragments}

<aside class="notes" markdown="1">
各篇的单篇误区在对应那一组的最后一页 notes 里。另外两条常被问到的：「指定的 attention 后端不合格会退回默认」——抛 `ValueError`；「`VLLM_DISABLED_KERNELS` 能调候选的顺序」——只能删，不能排。
</aside>

---

## 常见误区（二）

- 「MoE 的通信方式和专家 kernel 各自独立选」——通信方式经激活格式筛掉一批专家类
- 「all-reduce 用哪个实现启动时就定了」——每次调用按消息大小选，CUDA Graph 下每个捕获尺寸一次
- 「带 seed 的请求也能走融合采样」——它所在的整批都走分步采样
- 「`gradcheck` 过了，训练算子就验收完了」——保存量和重放出错时程序不报
- 「优化器或 FP8 的状态丢了会报错」——不报错，验收要「存、读、再走一步」
- 「回退都应该告警」——每次调用的回退要的是计数，不是告警
{: .fragments}

<aside class="notes" markdown="1">
另外几条：「INFO 日志里能看到每层选了哪个 kernel」——线性层、attention、MoE 的日志都是 debug 级；「`torch.optim.AdamW` 默认就是 fused」——默认是 foreach 或 for-loop；「`--enforce-eager` 只关编译」——连 CUDA Graph 和 JIT 预热一起关；「`torch.utils.checkpoint` 会恢复全部随机状态」——只恢复默认生成器。
</aside>

---

## 各篇必记的数字（一）

| 篇 | 数字或线索 | 篇 | 数字或线索 |
|---|---|---|---|
| 01 | 87 B → 7 B；挡住融合 11 B；七种技术栈 | 05 | 54 个后端名；一块在一层里 256 KiB |
| 02 | bf16：atol 1e-3、rtol 1.6e-2；8 个 kernel 对 1 个 | 06 | 36 层 GDN 状态 37.7 MiB；一层 ≈ 536 token 的 KV |
| 03 | 九张表 110 个条目；M = 8 时 15.07 → 3.92 µs | 07 | 17 个 prepare/finalize 类；三个索引数组 |
| 04 | 计算量 0.60%；每个槽位 80 MiB（rank 16） | 08 | 369 个 JSON；14 项检查 |

<aside class="notes" markdown="1">
各篇小结里的数字，对着 vLLM v0.35.0。02：bf16 在 1.86 附近允许上下各 3 格。03：`qkv_proj` 的 `qweight` 约 12.6 MB；W4A16 在 M 小于 164 时最快。04：Llama 3 8B 一层、rank 16；32 层每个槽位 80 MiB，`max_loras` 设成 8 是 640 MiB。06：Qwen3-Next，混合模型 attention 的 `block_size` 调到 576。08：FP8 分块在 H100 只开 TP 时是 `TritonExperts`。
</aside>

---

## 各篇必记的数字（二）

| 篇 | 数字或线索 | 篇 | 数字或线索 |
|---|---|---|---|
| 09 | 每步 65 次；8 KiB 到 64 MiB | 13 | 历史 [1024, 3]，约 20 KiB / 模块；44% 舍成 0 |
| 10 | 四个排除条件；拒绝采样四个 Triton kernel | 14 | 18 个 pass 类；51 档，上限 512 |
| 11 | 672 / 448 / 224 MiB | 15 | 三张表共十七行；兜底约 8.8 倍 |
| 12 | 状态 64.2 GB；80 B 对 28 B | | |

<aside class="notes" markdown="1">
训练侧对着 PyTorch v2.14.0、TE v2.18、Megatron-LM core_v0.18.0、torchtitan v0.3.0。09：TP = 4 时 64 个请求 decode 走 FlashInfer，8192 token 的 prefill 走 pynccl。12：fused 一步 384 次（CUDA 12 构建）或 55 次（CUDA 13 构建）kernel 启动，账面数字。13：delayed 的尖峰那一步 −3.0 被截成 −2.5。14：CUDA 上 44 个模型架构默认不开编译。
</aside>

---

## 回顾：读完能做的事

> 读者读完能够实现训练和推理引擎中的任何一类算子，包括低比特线性层算子，某个 attention 后端等。而且读者能够知道有哪些实现方式，知道什么时候该选择哪一种实现方式。

- 给 vLLM 加一种新的低比特线性层 kernel，或一个平台的 LoRA kernel
- 给一块新硬件写一个 attention 后端，或一种带递推状态的层
- 给 MoE 层加一种专家计算的实现，给 all-reduce 加一个候选
- 把一个推理用的融合算子改成能训练的，写一个带跨步状态的训练算子
- 在一个算子的几种实现方式之间做选择，并说得出理由

<aside class="notes" markdown="1">
总纲「最终目标」。每一项对应的篇：03 与 04；05 与 06；07、08 与 09；11 到 13；01 与 15。各篇小结里的「落地顺序」就是这项任务的步骤，共同点是先用 PyTorch 在 CPU 上写出参考实现并对上，再写 kernel 和能力声明，最后在真实模型上确认选中的是它。出了问题按《算子的运行与排障》的顺序查：先确认实际跑的是哪个实现。
</aside>

---

## 下一步

- **往上**：《算子工程：从一个 kernel 到算子库生态》——几百个算子怎样分层、放在哪个库、怎样保持数值一致和性能不退
- **往下**：[《GPU Kernel 工程》](/gpu-kernel-engineering.html)——kernel 的内层循环：GEMM、Tensor Core、FlashAttention、量化与融合
- **前置**：[《PyTorch 深度实践》](/deep-dive-into-pytorch.html)——Dispatcher、自定义算子、autograd
- **往旁**：[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)——一个请求怎样穿过 vLLM，KV cache 与调度
- [《系列总结与通关自测》](/operator-development-series-recap-and-self-test.html)

<aside class="notes" markdown="1">
本系列在 AI-Infra 学习地图的引擎层，排在《GPU Kernel 工程》和《大模型推理系统揭秘》之后；《算子工程》以本系列为前置。配套练习在 `ai-learning-labs` 仓库的 `operator-development/` 下，各篇一个目录，只依赖 PyTorch，在笔记本的 CPU 上就能跑；03 到 06 和 11 的 `triton_*.py` 另要 Triton 3.8，没有显卡时设 `TRITON_INTERPRET=1` 用解释器在 CPU 上跑。
</aside>
