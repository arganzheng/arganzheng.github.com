---
layout: slides
title: "算子开发：从一个 kernel 到接进训练与推理引擎"
subtitle: "系列精华 · 正文每篇一组：算子绑什么、多交什么、有哪几种实现、什么时候选哪种、怎样接进引擎"
permalink: /slides/operator-development.html
series: operator-development
date: 2026-09-01 23:30:00 +0800
author: arganzheng
description: "《算子开发》系列的分享用幻灯片：实现路线、无状态小算子、算子接入、低比特线性层、LoRA、attention 后端与 KV cache、线性注意力与 SSM、MoE 层、通信算子、采样算子、带反向的算子、融合优化器、低精度训练算子、多实现的选择与回退、运行与排障。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> **算子绑了什么**，决定 kernel 之外要多交什么，也决定「用哪个实现」最早、最晚什么时候定。

| 算子 | 它的实现绑了什么 | 篇 |
|---|---|---|
| RMSNorm、激活、RoPE | 不绑任何状态 | 02 |
| 低比特线性层、LoRA | 权重布局；LoRA 再加每步的「行 → 槽位」编号表 | 04、05 |
| attention、线性注意力与 SSM | 跨步的 KV cache；定长、原地改写的递推状态 | 06–09 |
| MoE 层 | 专家权重布局、跨卡通信方式、本步的 token 数 | 10、11 |
| all-reduce、采样 | 本步的消息大小、本步各请求的采样参数 | 12、13 |
| 训练算子 | 为反向保存的张量；优化器与 FP8 的跨步状态 | 14–16 |

<aside class="notes" markdown="1">
总纲：/operator-development-from-kernel-to-engine.html，「锚点：一步 decode 里碰到的算子」与「这些算子为什么不能用同一套办法接」。
读者：要自己实现算子的工程师。读完能做三件事：拿到任何一类算子的需求，知道要写哪些东西、各写在哪里，并把它接进引擎；说得出这类算子现有的几种实现各是怎么做的；知道什么情况下选哪一种。
锚点是 Llama 3 8B 的一步 decode：RMSNorm、`qkv_proj`、RoPE、attention、`o_proj`、RMSNorm、`gate_up_proj`、SiluAndMul、`down_proj`，在模型代码里各是一行调用（残差加法融合在两个 RMSNorm 里），差别在实现绑了什么。训练时同样是这些算子，每个都要再配一个反向，另外多出优化器和带跨步状态的 FP8 线性层。
《GPU Kernel 工程》讲 kernel 的内层循环，本系列讲 kernel 之外的那些工作。基线：vLLM v0.35.0；训练侧 PyTorch v2.14.0、Megatron-LM core_v0.21.0、Transformer Engine v2.22.0、torchtitan v0.5.0。vLLM IR（`vllm/ir/`）在 v0.35.0 里仍在使用，上游已在 PR #63371 标为弃用；本系列只讲它的思想。
</aside>

---

## 主线：绑的东西从少到多

| 部分 | 篇 | 绑什么 |
|---|---|---|
| 实现路线、无状态小算子与接入 | 01 实现路线 · 02 无状态小算子 · 03 算子接入 | 不绑 |
| 绑布局或请求的线性层 | 04 低比特线性层 · 05 LoRA | 权重布局；每个请求的 adapter |
| 绑跨步状态的序列算子 | 06、07 attention 后端（上、下）· 08、09 线性注意力与 SSM（上、下） | 随序列增长的 KV cache；定长递推状态 |
| 整层算子 | 10、11 MoE 层（上、下） | 专家权重布局、通信方式、本步 token 数 |
| 每步才定的算子 | 12 通信算子 · 13 采样算子 | 本次消息大小；这一批的采样参数 |
| 训练侧 | 14 带反向 · 15 融合优化器 · 16 低精度训练 | 为反向保存的张量；优化器状态；scale |
| 选择、运行与排障 | 17 选择与回退 · 18 运行与排障 | 横向：各类都见过之后 |

本系列主线：先讲实现路线与接入，再按算子绑的东西由少到多分篇，最后讲选择与排障

<aside class="notes" markdown="1">
总纲「系列的整体主线」。01 讲三条实现路线和三种融合办法，后面各篇讲「现有几种实现」时都用这些名字；03 讲把 kernel 接进 PyTorch 和 vLLM 的完整过程，每一类算子都要做；02 起讲一类算子的各篇用同一个骨架：算什么（公式加一个能手算的小例子）→ 自己实现一个最小的（CPU 上能跑；04 到 16 再用 Triton 写一个只抓这类算子 GPU 难点的最小 kernel，和 CPU 参考对拍）→ 现有几种实现各是怎么做的 → 什么时候选哪种 → 接进引擎要实现哪些接口、怎么被选中 → 测试与验收。attention、线性注意力、MoE 分上下篇，两篇合起来走完这个骨架。拿到一类新算子，按这六块逐项回答，就是它的开发计划。
分组之间的过渡：同样的步骤，多绑一样东西（权重布局 → 槽位与编号表 → KV cache → 定长递推状态）；再到几样都绑的整层算子和每步才能定的算子；再多一个反向和跨步的状态；最后各类都有多个实现，先横向比较怎样选，再讲跑起来以后怎样确认和排障。这两篇放最后，要等读者把每一类都见过；排障要先知道各类算子的选择结果记在哪里，所以排在选择之后。
没有 NVIDIA 显卡也能做大部分练习，接进框架的四个脚本要显卡；性能数字只引用上游源码注释、PR 和基准里有出处的；真实实现通过读源码讲做法和数据布局，内层循环指向《GPU Kernel 工程》。
</aside>

---

## 01 · 算子的实现路线

**先定 kernel 从哪来，再定怎样和前后融合**

![三条实现路线与融合办法的组合：加残差、RMSNorm、量化三步的 kernel 数与读写量](/img/in-post/operator-implementation-routes-routes-grid.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /operator-implementation-routes.html，图在第四章第 1 节。
先分清两个词（第二章第 1 节）：算子说的是算什么，kernel 说的是在某种硬件上怎么算。一个算子可以有多种实现，一个 kernel 也可以做完几个算子。
两个问题（第二章第 2 节）：kernel 从哪来，三条路线（原语组合、直接手写、调外部库）；怎样和前后融合，三种办法（编译器自动融合、图上按模式替换、在模型代码里直接调融合算子）。编译器自动融合不算实现路线：交出的还是那份原语代码，开不开编译是部署时的开关。「图上按模式替换」自己不产出 kernel。
例子是「加残差、RMSNorm、静态 FP8 量化」三步（第二章第 4 节）：玩具那一行用原语（融合或不融合）和手写 kernel（两个或一个融合 kernel）各走一遍，FP8 结果都是 [88, 88, 448, 352]。CPU eager 追踪到 16 次 ATen 调用，逐步物化每元素 87 字节，融成一个 kernel 是 7 字节；约 1.1 FLOP/B，远小于 H100 的约 20 FLOP/B，这段带宽受限，融合比单点快重要（第二章第 3、5 节，第三章第 1 节）。
同一张图里 RMSNorm 由 Inductor 生成、没量化的矩阵乘由 cuBLAS 做、attention 调 FlashAttention 或 FlashInfer，三者共存。把整个模型导出给 TensorRT、ONNX Runtime 是整图级的另一类，vLLM 不走（第四章第 4 节）。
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
原文第四章第 1 节。字节数按主体张量每次读写只计一遍，是数据搬运模型，不是实测。
图上按模式替换的例子：`RMSNormQuantFusionPass` 把子图换成 `_C.fused_add_rms_norm_static_fp8_quant`。调外部库的例子：ROCm 上 AITER 的加残差与 RMSNorm；Blackwell 上 FlashInfer 的 `add_rmsnorm_fp4quant`。
直接手写交的是 kernel、Python 入口、对拍测试，每块硬件、每种组合各一份。调外部库交的是封装、版本钉和能力声明（第二章第 7 节），库里的 kernel 多半也是手写的，只是由库的维护者写；换来不用随硬件换代写 kernel，锁定的是库的布局约定、版本和功能边界。
融合的第三种办法不依赖编译：v0.35.0 的 `LlamaMLP.forward` 在模型代码里直接调「激活 + 量化」的融合 kernel。
</aside>

<!-- v -->

### 延迟展开：先让融合 pass 认节点，再展开成原语

![fused_add_rms_norm 节点从 AOTAutograd 之后到 Inductor 的变化：整节点保留、融合 pass 认领、没认领的展开](/img/in-post/operator-implementation-routes-deferred-lowering.svg){: style="max-height: 440px"}

**拆不拆看注册方式，不看函数体里写了什么**

<aside class="notes" markdown="1">
图在《算子的运行与排障》第四章，融合 pass 的做法在《算子的实现路线》第三章第 2 节。`fused_add_rms_norm` 注册在 `CompositeExplicitAutograd` 键上，AOTAutograd 只拆 `CompositeImplicitAutograd` 键上的算子，所以它留成一个整节点。融合 pass 先按整节点匹配，匹配不上的由 `VllmIRLoweringPass` 展开：选中 `native` 时变成原语，再由 Inductor 和量化一起融合；选中 `vllm_c` 时是一次外部调用。
</aside>

<!-- v -->

### 一段计算走哪条：先问热路径，再问耗时由什么决定

- 先用 PyTorch 原语写出参考实现；不在每步都跑的热路径上的，到此为止
- 分清耗时由什么决定：归一化、激活、量化看搬多少字节，矩阵乘、attention 看运算量
- 搬字节的小算子，开编译时先看 Inductor 从原语生成的够不够
- 不够、不开编译，或者是算运算量的大算子：先查现成的库，没有再选一种[技术栈](/kernel-dsl-landscape-one-gemm-nine-ways.html)手写
- kernel 前后有能并进来的小算子时，补一个融合 kernel
{: .fragments}

<aside class="notes" markdown="1">
原文第四章第 3 节的判断图与小结的落地顺序。CUDA C++、CUTLASS、CuTe DSL、Triton、Helion 等几种写法各由人决定多少、锁定什么，见《Kernel DSL 的版图》。补融合 kernel 有两种接法：开编译时用融合 pass 换进图，不开编译时在模型代码里直接调。小算子开编译时先交给编译器，即使库里有它的 kernel 也一样：AITER 和 Oink 都有 RMSNorm，但 vLLM 开编译时把 `custom_ops` 设成 `none`、候选表设成 `["native"]`。融合也在从编译器挪进模型代码（第四章第 2 节）。
本篇常见误区：「手写 kernel 总是更快」（开编译时挡住融合）；「三条路线只能选一条」；「调外部库就不用交东西」（要交封装、版本钉和能力声明）。
</aside>

---

## 02 · 无状态小算子——RMSNorm、激活与 RoPE

**什么都不绑，耗时由搬多少字节决定**

![RMSNorm 在 4 × 4096 输入上的数据：每行一个缩放系数，weight 各行共用](/img/in-post/stateless-operators-rmsnorm-activation-and-rope-row-shapes.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
原文 /stateless-operators-rmsnorm-activation-and-rope.html，图在第二章第 1 节。RMSNorm、激活、RoPE 什么都不绑，「用哪个实现」哪个时间点定都行；每个元素只做几次运算，耗时由搬多少字节决定，能不能和前后融合比单个 kernel 快不快重要。例子是 Llama 解码层的 `self.input_layernorm(hidden_states)`，decode 这一步是 4 行。
算什么（第二章第 2 节）：x = [1, 2, 3, 4]，平方均值 7.5；weight = [1, 0.5, 1.7, 1]；参考实现的四个输出是 0.365234375、0.365234375、1.859375、1.4609375。这组数《带反向的算子》沿用。
激活与 RoPE（第三章）：SwiGLU 一半当门、乘到另一半上；RoPE 按位置把 query 和 key 两两旋转，多一张构造时算好的 cos/sin 表。
最小实现（第四章）：七行原语，平方和在 fp32 里累加（bf16 只有 8 位有效位）；它就是 vLLM 里 `ir.ops.rms_norm` 的参考实现，是语义、兜底、融合的原料，也是后面每一种实现对拍的基准。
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
原文第五章。前两行是同一份原语代码，差别只在部署时开不开编译。`vllm_c` 不算外部库：kernel 在 vLLM 自己的 `csrc/` 里。`native`、`vllm_c`、`oink`、`aiter` 登记在同一个算子名 `rms_norm` 下，每个平台一份有序的名单（候选表），调用时从前往后取第一个能用的。两个外部库交的东西和 `vllm_c` 一样少：一个转调的 Python 函数，加一条能力声明。AITER 的 kernel 只收稠密的二维输入，所以先判断「摊平是不是免费的」。
同一类的激活与 RoPE（第五章第 6、7 节）：`SiluAndMul` 的 `forward_cuda` 直接调 `_C.silu_and_mul`；`SwigluStepAndMul` 直接启动 Triton kernel、不注册；`GeluAndMulSparse` 经 vLLM IR，CUDA 上候选表 `["triton", "native"]`；RoPE 多一张构造时算好的 cos/sin 表（由配置算出、不进 checkpoint，不算绑状态），融合由 `QKNormRoPEFusionPass`、`RopeKVCacheFusionPass` 换进图。换一个同类的算子：公式和 kernel 换掉，算对的定义、开不开编译的那笔账、接法都不变。
</aside>

<!-- v -->

### 开编译与不开编译，默认的不是同一个实现

![加残差、RMSNorm 与静态 FP8 量化在四种配置下的 kernel 与 buffer（主体张量单次读写模型）](/img/in-post/operator-implementation-routes-norm-quant-buffers.svg){: style="max-height: 440px"}

**开编译默认融成 1 个 kernel、7 B；手写挡住融合是 2 个、11 B**

<aside class="notes" markdown="1">
原文第六章第 1、2 节。不开编译时手写 kernel 单点快：`rms_norm` 的 `native` 是 8 个 kernel、每元素 36 字节，`vllm_c` 是 1 个、4 字节，所以默认名单是 `["vllm_c", "native"]`。
图里四种配置：① 不开编译，两个手写 kernel，11 B；② 开编译默认，`custom_ops` 为 `none`、候选表 `["native"]`，Inductor 生成一个 kernel，7 B；③ 开编译但把 `vllm_c` 排第一、又没有融合 kernel，回到 11 B、两次启动；④ 融合 pass 匹配成功，一个手写的融合 kernel，7 B。按 3.35 TB/s 估算：decode 64 个请求 0.86 µs 对 0.55 µs；prefill 8192 token 110 µs 对 70 µs，不是实测。
例外（第六章第 3 节）：块量化 FP8 模型在 H100 上自动打开 `quant_fp8`，`RMSNormQuantFusionPass` 随之把融合补回来。融合也在从编译器挪进模型代码（《算子的实现路线》第四章第 2 节）：`LlamaMLP.forward` 用 `maybe_fused_act_quant` 直接调融合 kernel，代价是每个模型、每种硬件各写一份。
本篇常见误区：「两个实现不逐位相同就有一个错了」；「融合成一个 kernel 必须手写」；「放宽容忍度让测试通过」。
</aside>

---

## 03 · 算子接入——把 kernel 接进 PyTorch 和 vLLM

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
原文 /operator-integration-pytorch-and-vllm.html，第三章第 1 节。全篇用 `SiluAndMul` 走一遍注册、接进 vLLM、测试、交付，这些步骤后面每一类算子都要做。
缺一样会在什么时候暴露（第八章第 2 节）：没有参考实现，加实现时只能和老 kernel 对拍；选择写进实现，部署者配不了也看不到；选择写进模型代码，换平台时每个模型文件都要改；绕过编译器接口，开编译或 CUDA Graph 时报错；交付绑死版本，升 PyTorch 时要重编。
</aside>

<!-- v -->

### Python 调到一个 kernel：三种入口

| 入口 | 例子 | 要不要注册 |
|---|---|---|
| 注册成 PyTorch 算子 | `torch.ops._C.silu_and_mul` | C++ / CUDA 写的必须注册 |
| 直接调 Python 函数 | Triton 的 `kernel[grid](…)` | 不用，除非要带 schema 进编译图 |
| import 外部库的包 | `from flashinfer import …` | 不用；要进编译图时登记成不透明节点 |

<aside class="notes" markdown="1">
原文第二章；三种入口在编译图里的样子在第三章第 6 节。调库的函数用 `direct_register_custom_op` 登记成不透明节点，`torch.library.triton_op` 登记的 Triton kernel 对编译器可见。
常见误区：「Python 要调 kernel 先得注册」——Triton kernel 直接启动。
</aside>

<!-- v -->

### 注册之后：Dispatcher 按设备找到函数

![一次 silu_and_mul 调用怎样在 Dispatcher 的表里查到 C++ 函数](/img/in-post/operator-integration-pytorch-and-vllm-dispatch-row.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第三章第 3 节。每个算子一行，每个 DispatchKey 一列，一格最多放一个函数。同一块 GPU 上的多个实现没处放，所以还要在上面再加一层选择。
PyTorch 算子的其余几样（第三章、第七章）：schema 写明类型，`!` 标出会被改写的参数，调用者分配输出；Fake 实现让编译器只推形状；交付是 `_C_stable_libtorch` 扩展，stable ABI 让 `.so` 不随 PyTorch 版本重编。
</aside>

<!-- v -->

### CustomOp：两张登记表，一个存在层上的方法

![op_registry、op_registry_oot 与一个 SiluAndMul 实例里的 _forward_method](/img/in-post/operator-integration-pytorch-and-vllm-customop-tables.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文第四章第 2 节。`op_registry` 是注册名到类，部署者的 `custom_ops` 按这个名字开关；`op_registry_oot` 是类名到替换类，仓库外的硬件插件用 `register_oot` 填；`_forward_method` 是每个层实例自己的字段，Llama 3 8B 有 32 份。
</aside>

<!-- v -->

### CustomOp：构造时选一个方法存起来

| H100 上的配置 | `custom_ops` | `SiluAndMul` 选中的方法 |
|---|---|---|
| 不开编译（`--enforce-eager`） | 默认 `all` | `forward_cuda`：一个手写 kernel |
| 开编译（vLLM 默认） | 默认 `none` | `forward_native`：原语，交给 Inductor 融合 |
| 开编译，写了 `+silu_and_mul` | `none,+silu_and_mul` | `forward_cuda`：图里一个不透明的调用 |

H100 上 SiluAndMul 在三种配置下选中的方法

<aside class="notes" markdown="1">
原文第四章第 2 节、第五章。构造时 `dispatch_forward` 先看 `custom_ops` 启不启用这个算子，再按平台选一个 `forward_*` 存进 `self._forward_method`，之后每次前向直接调它。开编译时打底是 `none`，把原语留给 Inductor；不开编译是 `all`。v0.35.0 的 `vllm/` 下有 46 个 `CustomOp` 子类。
vLLM IR（第四章第 4 节）：v0.35.0 里 RMSNorm 的一次调用穿过三层：`CustomOp` 选方法，IR 选实现，Dispatcher 选设备上的 kernel。上游 PR #63371 标为弃用（「Do not port new ops to vLLM IR」），新算子照 `SiluAndMul` 的写法。
</aside>

<!-- v -->

### 测试：每类检查挡一种错

- **和参考实现比数值**：挡算错
- **断言选中的是谁**：挡转发写错、能力声明写错
- **`opcheck`**：挡编译期推出的元数据和真实输出不一致

先断言选中的是谁，再比数值：否则测的可能是另一个实现

<aside class="notes" markdown="1">
原文第六章。`test_impls` 在 H100 上 180 组。`opcheck` 四项：`test_schema`、`test_autograd_registration`、`test_faketensor`、`test_aot_dispatch_dynamic`。
别的算子多交什么（第八章第 1 节）：绑权重布局的多交重排，绑 KV cache 的多交布局、写入与每步元数据，每步才选的多交「这个输入我接不接」，训练算子多交反向、保存的张量和可重放。
本篇常见误区：「算子 = kernel」；「DispatchKey 能选出最快的实现」。
</aside>

---

## 04 · 低比特线性层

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
原文第五章第 2–4 节。只量化权重的后备从 Turing（75）起就有（T4 上的 MXFP4 要指定 Humming），所以「checkpoint 能不能加载」和「能不能用上低精度的 Tensor Core」是两回事；H100 上加载 NVFP4 checkpoint，默认按只量化权重跑；L4（89）上按块 FP8 落到 Marlin 的 W8A16 并打告警。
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
原文第七章、第八章；选不到时与开关在第六章第 5、6 节。全部候选被拒时，这些理由就是部署者看到的错误信息：mixed precision、int8、FP8 的表没有兜底，构造模型时抛 `ValueError`，每个候选一条理由；NVFP4、MXFP4、MXFP8、MXFP6 退到模拟实现（NVFP4 打告警；MXFP4 的要装 amd-quark，CUDA 上默认没有）。W4A16 不兜底是有意的：解量化再乘要读 4 倍的权重字节。部署者能动的开关 `VLLM_DISABLED_KERNELS`、`--linear-backend` 只能删，不能排。
测试：重排和 Python 参考逐元素相等；矩阵乘和「激活 × 解量化后的权重」比（`test_marlin_gemm` 平均相对误差小于 0.04，`test_triton_w4a16` rtol、atol 0.01）；选择断言期望的类名。选中了谁看默认日志里的汇总表 `Backends selected for …`；跳过的候选为什么被跳过不记日志；逐层读 `quant_method.kernel`（FP8 是 `quant_method.fp8_linear`）。
落地顺序：先定布局 → PyTorch 写重排和解量化再乘的参考前向，在 CPU 上和 `F.linear` 对上 → 写 kernel 和 GPU 上的重排 → 包装类 → 登记、定位置、补选择测试 → 在真实 checkpoint 上读层对象确认。
本篇常见误区：「候选都做不了会退到一个慢实现」；「权重读错布局会报错」；「`VLLM_DISABLED_KERNELS` 能调顺序」；「运行中可以按 batch 换 kernel」。
</aside>

---

## 05 · LoRA：按请求挂不同 adapter 的线性层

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
对照 S-LoRA（arXiv 2311.03285，第五章第 1 节、第六章第 4 节）：adapter 平时在主机内存，GPU 上 adapter 与 KV cache 共用一个页池，一页是一个长 H 的向量，rank r 的 A 占 r 页，按真实 rank 分、不补 0，kernel（MBGMM、MBGMV）按页表取权重。代价是多一层间接寻址、和 KV cache 共用分配器。8 个槽位、`max_lora_rank = 64` 时槽位区 2.5 GiB，若实际多是 rank 8 只要 320 MiB：adapter 成千上万、rank 差别大时选统一分页；adapter 少、rank 相近、要 CUDA Graph 时固定槽位（vLLM v0.35.0、SGLang v1.0.1 都是）。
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
原文第六章第 1 节；实现在第四、五章。原文判断表另有两行：SGLang 的 `csgmv`（排序后按组、组再切定长段，按真实 rank 屏蔽补 0 的列，省计算不省显存）和 S-LoRA 的统一分页。SGMV（Segmented Gather Matrix-Vector Multiplication）、BGMV（Batched Gather Matrix-Vector Multiplication）来自 Punica（arXiv 2310.18547）：SGMV 一段交给一组线程、段内共享一片权重；BGMV 每行独立去取。FlashInfer v0.7.6.post1 没有 SGMV kernel，`SegmentGEMMWrapper` 用 CUTLASS 的 grouped GEMM 做严格的按连续段矩阵乘。训练侧在《带反向的算子》第七章第 6 节：一个任务只训一个 adapter，没有槽位和编号表，重点换成反向（算 dA 要存整个 x）；按基座的张量并行切法摆 A、B、用 TE 的 op fuser 融合在那篇附录第 7 节。`PunicaWrapperCPU` 是 prefill 走 `sgmv_*`、decode 走 `bgmv_*`。
CUDA、ROCm 上 vLLM 用两个 Triton kernel：稳定排序得到按槽位排好的行号表，grid 第三维遍历组，每个线程块按行号从原矩阵取行，`x` 不搬动；prefill、decode 一套 kernel，只在分块上区分（M < 128 时 `split_k` 64）。shrink 沿 `in` 做 split-K、原子加进 float32 缓冲区，expand 沿 `out` 分块加回基座输出，两步之间要等 shrink 全部加完，所以分成两次启动。XPU 用外部包的 BGMV，整批一个 adapter 且 token 数 × rank ≥ 8192 时改用两次 dense GEMM。合并进基座是部署时的选择，vLLM 的 LoRA 层不动基座权重。
MoE 层上的 LoRA（第四章第 7 节，完整的一节在《MoE 层（下）》第七章第 6 节）：槽位多一维专家，增量插在专家实现内部，专家类混入 `LoRAExpertsMixin` 才能和 LoRA 一起用。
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

## 06 · attention 后端与 KV cache（上）：怎样排、写、读

**布局、写入、读取、元数据两两有约定，要换一起换**

![同一块 KV cache 在各后端下的显存排列（2 个 KV head、每块 4 个 token 的小例子）](/img/in-post/attention-backends-and-kv-cache-operators-layouts.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /attention-backends-layout-write-and-read.html，图在第六章第 8 节。`self.attn(q, k, v)` 接到的只有本步新 token 的那几行，背后两个动作：先把本步的 K、V 写进 KV cache，再读出全部历史来算。vLLM 把「写 KV、读 KV、算 attention」这一组实现叫 attention 后端；v0.35.0 的 `AttentionBackendEnum` 里有 54 个名字。
四样东西：一块形状约定好的显存、按 `slot_mapping` 写的函数、按 `block_table` 读并计算的 kernel、每步的元数据。把 `FLASH_ATTN` 的读取 kernel 单独换成 `ROCM_ATTN` 的，它会按「K 一个平面、V 一个平面」去读一块「K、V 拼在一起」的显存，读到的全是错的。
统一约定（第四章）：所有层的 KV cache 是一块一维字节缓冲区，每层拿到逻辑形状 `[B, H, N, C]` 的视图，物理布局六种之一、全模型统一。Llama 3 8B：H = 8，N = 64，C 是 K 接 V 共 512 字节，一个块在一层里占 256 KiB。后端通过 `customize_spec`、`supported_kv_cache_layouts`、`get_supported_kernel_block_sizes` 提要求。
</aside>

<!-- v -->

### 分页 KV cache：写按 slot，读按 block_table

![5 个请求的块表，和本步 7 个 token 写到的 slot（每块 4 个）](/img/in-post/attention-backends-and-kv-cache-operators-paging.svg){: style="max-height: 440px"}

**slot 号 = 块号 × `block_size` + 块内偏移**

<aside class="notes" markdown="1">
原文第二章第 4、5 节。和 LoRA 一节是同一批：R0 prefill 3 个 token，R1 到 R4 各 decode 1 个；model runner 把 decode 的排在前面。R1 的位置 6：6 // 4 = 1，查 R1 行第 1 列得块 1，偏移 2，slot = 6；R3 的位置 4 落进新块 6，slot = 24。写的是本步的几个 token，按 token 给地址；读的是一个请求的全部历史，按块给地址。块 0 留作空块。v0.35.0 的 `block_size` 默认 64。
每步的公共元数据（`CommonAttentionMetadata`）：`query_start_loc`（前缀和）、`seq_lens`、`block_table_tensor`、`slot_mapping`、`max_query_len`、`max_seq_len`；由 model runner 每步填好，再交给各后端加工。
最小 Triton kernel（第五章）抓的难点是「读」：CPU 版先把几块拷成连续历史再算，GPU 版不拷，一个 program 负责（请求，query head），在 kernel 里查 `block_table` 得物理块号、一页一页直接读 K、V；看不到全部分数就没法算 softmax，所以边读边维护 m、l、acc 三个量（online softmax）。GQA 按 `h // GROUP` 读 KV head，不复制；最后一页里超出 `seq_len` 的位置分数设成 −∞。
滑动窗口与 prefix caching（第八章）：滑动窗口层和全注意力层分在不同的 KV cache 组，每组一张块表、一份 `slot_mapping`；窗口外的块在块表里换成 0 号块，kernel 必须按窗口算。prefix caching 按整块命中、最后一个 token 一定重算，命中的 token 不进本步的 query，块表前几列和别的请求共用。
</aside>

<!-- v -->

### 每步的元数据：几个小数组

![一步 attention 的元数据在内存里是哪几个数组](/img/in-post/attention-backends-and-kv-cache-operators-metadata.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第二章第 5 节，那里有一张图，以 R1 为例画出写到哪、从哪读。写只用 `slot_mapping`；读用另外三个：`query_start_loc` 找到自己的 q，`seq_lens` 说读几个，`block_table` 说去哪几块读。第五章还有一个动画，看 Triton kernel 怎样逐页读、边读边更新 softmax。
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

现有 attention 后端的布局、读取与元数据

- FP8 KV 的 scale：按张量的取自 checkpoint，没有就是 1.0；按 head、按 token 的只各有一个后端支持
- 读 FP8 KV 两种做法：读入时乘 scale 反量化，或把 Q 也量化、scale 并进分数；NVFP4 KV 只有 `FLASHINFER`

<aside class="notes" markdown="1">
原文第六章第 1 到 7 节。另有 `FLEX_ATTENTION`（把整个 KV cache 当一条长序列，用 `BlockMask` 表达分页，写入同 `FLASH_ATTN`）和 `CPU_ATTN`（每个 head 里 K 一段、V 一段，写入读取都是 C++）。`TRITON_ATTN` 不依赖任何 C++ 扩展，数据类型支持最全，怀疑默认后端算错时换它对照。
FP8 与 NVFP4 KV cache（第七章）：按张量的 `k_scale`、`v_scale` 是静态的，没有就取 1.0，数值小的层误差会大很多；按 KV head 的只有 `FLASH_ATTN` 支持，按 token 按 head 的只有 `TRITON_ATTN`（写入时现算）。读入时反量化：`TRITON_MLA`、Q 不是 FP8 时的 `TRITON_ATTN`；Q 也量化成 FP8、把 scale 并进分数和输出：`FLASH_ATTN`、CUDA 上的 `TRITON_ATTN`、`FLASHMLA`、`FLASHINFER_MLA`，以及 Q 是 FP8 时的 `FLASHINFER`。
</aside>

---

## 07 · attention 后端与 KV cache（下）：怎样选、怎样接

![同一个模型在几种 GPU 上选到哪个后端](/img/in-post/attention-backends-and-kv-cache-operators-selection.svg){: style="max-height: 380px"}

**每个后端都检查一遍，取合格里最靠前的**

- 一个都不合格，或指定的不合格，都是 `ValueError`，没有兜底

<aside class="notes" markdown="1">
原文 /attention-backends-selection-and-integration.html，第二章。层构造时，平台给优先级表，每个后端的 `validate_configuration` 说行不行。全部检查而不是遇到第一个合格的就停，是为了报错和日志里能列出每一个被拒的后端和原因；导入失败也算一条不合格的原因。激活是 float32、head 又只有 16 维时，前三个都出局，落到 `FLEX_ATTENTION`（测试里的 `test_fp32_fallback`）。
B200 上表的第一项是 `FLASHINFER`；MLA 模型在 9.x 上是 `FLASH_ATTN_MLA`，10.x 上是 `FLASHINFER_MLA`；AMD 上是 `ROCM_ATTN`；CPU 上是 `CPU_ATTN`。优先级的依据（第二章第 8 节）：源码里能找到的多是「某后端在某代硬件上不合格」，如 T4 上 `FLASH_ATTN` 要 8.0 起、`FLASHINFER` 因已知问题把下限提到 8.0，于是落到 `TRITON_ATTN`；「两个都合格时为什么这个在前」写明理由的只有 Blackwell 的因果 attention、`TOKENSPEED_MLA` 和稀疏 MLA 三处，H100 上 `FLASH_ATTN` 和 `FLASHINFER` 谁快只能自己测。手动指定用 `--attention-backend`。选中了谁看默认日志里的汇总表，被拒的后端和原因在 debug 日志里（第七章第 4 节）。
</aside>

<!-- v -->

### 接进 vLLM：一个后端的三个类

| 类 | 实例有几个 | 管什么 |
|---|---|---|
| `AttentionBackend` 的子类 | 没有实例，只用类方法 | 声明能力，指出另外两个类，对 KV cache 形状提要求 |
| `AttentionMetadataBuilder` 的子类 | 每组配置相同的层一个 | 每步把公共元数据加工成本后端的元数据 |
| `AttentionImpl` 的子类 | 每个 attention 层一个 | `do_kv_cache_update` 写 KV，`forward` 算 attention |

一个 attention 后端的三个类

- CUDA Graph：后端声明 `ALWAYS` 到 `NEVER` 四级，全模型取所有组里最低的一级
- 测试：分页 KV cache（块号打乱）上的输出，和连续历史上的参考实现比

<aside class="notes" markdown="1">
原文第三到七章。`AttentionBackend` 必须实现 `get_name()`（必须是 `AttentionBackendEnum` 的成员名）、`get_impl_cls()`、`get_builder_cls()`。Llama 3 8B 的 32 层是一组，共用一个 builder；`Attention` 层用两个自定义算子和一个假依赖保证先写后读。
时间线（第四章第 1 节）：构造模型时每层 `get_attn_backend` → worker 上报 spec 和接受的布局 → EngineCore 定物理布局和块数 → 建 builder、分配缓冲区并绑定视图 → 录 CUDA Graph；每步：调度、算 slot、填公共元数据、每组一次 `builder.build`、每层先写后读。后端类的类方法不能依赖实例或 KV cache 已经存在。
CUDA Graph（第五章）：每步变化的张量只能原地改写；补齐的行不能影响结果；看数据才能定的事放进 `build`。`FLASH_ATTN`（第 3、4 版）和 `TRITON_ATTN` 是 `ALWAYS`，`CPU_ATTN` 是 `NEVER`。
测试：参考结果在连续的 K、V 上用 `flex_attention` 加因果掩码算出；默认 `atol=1e-2`、`rtol=1e-2`，FP8 KV cache 放宽到 atol 不小于 6e-2、rtol 不小于 1e-1。
落地顺序：先定 KV 的排法（能沿用「K、V 拼在最后一维」就沿用）→ `do_kv_cache_update` → 读取 kernel 与 `forward`，先纯 decode 再 prefill 和混合 batch → builder，`_cudagraph_support` 先设 `NEVER` → 声明与登记，用 `--attention-backend` 指定着跑通 → 逐级提高 CUDA Graph 级别 → 最后进优先级表、加量化。
例子（第六章）：把上篇的 Triton decode kernel 接成 `LAB_ATTN`，三个类都从 `TRITON_ATTN` 继承；纯 decode 的步用自己的 kernel，有 prefill 的步交给父类；父类声明过、自己没实现的能力要逐项改回假。
本篇常见误区：「换后端只是换一个 kernel」；「指定的后端不合格会退回默认」；「遇到第一个合格的就停」；「CUDA Graph 支持各层各算」。
</aside>

---

## 08 · 线性注意力与 SSM（上）——递推式与两套 kernel

**状态定长、原地改写：每来一个 token，衰减、加新的、再读**

![线性注意力逐 token 更新状态（衰减 0.5）](/img/in-post/linear-attention-and-ssm-operators-state-steps.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /linear-attention-and-ssm-prefill-and-decode-kernels.html，图在第二章第 1 节。R0 的 3 个 token，衰减取 0.5。状态一直是 2 × 2，不随 token 数变大；输出是用 q 对状态的两行加权。GDN 再多一步：写之前先减去这个 key 上的旧值，只写差额（第二章第 2 节）。
算什么（第二章）：线性注意力 $$S_t = \gamma_t S_{t-1} + k_t v_t^\top$$，$$o_t = S_t^\top q_t$$；GDN 的衰减由当前 token 算出，写进状态的是「新值减去状态里已存的旧值」；Mamba2 的 $$C$$、$$B$$、$$\Delta x$$ 就是 q、k、v。递推前还有一个宽度 4 的短卷积，要留最近 3 个输入（conv_state）。
Mamba-1 与 Mamba-2 的分界（附录第 1 节）：Mamba-1（S6）的 $$A$$ 是 $$D \times N$$ 的矩阵，每个通道、每个状态维各有自己的衰减，块内项里 $$n$$ 同时出现在 $$C_i B_j$$ 和指数里，写不成矩阵乘，只能用并行前缀扫描，用不上 Tensor Core；Mamba-2 每个 head 一个标量衰减，块内是 $$(CB^\top) \circ \Gamma$$ 再乘 $$\Delta x$$，两次矩阵乘，这就是 SSD。代价是一个 head 共用一个衰减。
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
最小实现（第三、四章）：逐 token 递推与按块在 fp64 下对到舍入误差；GDN 块内多一个 C × C 的下三角方程组。
NaN 坑（第三章第 4 节）：块内衰减比要先掩码再取指数。先取指数时 $$j > i$$ 那一半是大于 1 的数，块长 64、每 token $$g = -2$$ 时 190 个上溢成 inf，乘掩码变 NaN；末状态是对的，输出第 0 到 18 行全成 NaN，只比末状态的测试抓不到（实验在附录第 2 节）；fp16 的上溢阈值只有 11.09。把块起点状态从方程组里拆出 u、w（第三章第 5 节）后，解方程组的一步所有块并行，串行的只剩 $$U = u - wS$$。
decode 的最小 Triton kernel（第四章第 2 节）：按 `state_indices` 找槽位、补齐行早退；一个 program 负责（请求，value head，`BV` 行），`[BV, BK]` 的状态块读进寄存器、fp32 更新、原地写回，中间不落显存；$$d_k$$、$$d_v$$ 不是 2 的幂时靠掩码。
</aside>

<!-- v -->

### 一块之内：不等前一个 token，解一个方程组

![一块两个 token：逐 token 算和解方程组得到同样的 u](/img/in-post/linear-attention-and-ssm-prefill-and-decode-kernels-two-token-solve.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文第三章第 2 节。GDN 写进状态的是「新值减去状态里的旧值」，第二个 token 的旧值里有第一个刚写的，看起来只能排队。系数 0.3 只由 k 和衰减决定，不用等 u0 算出来，所以整块的系数先用矩阵乘算好，再解下三角方程组。线性注意力和 Mamba2 没有「减旧值」，不用解。
</aside>

<!-- v -->

### prefill 的三个 Triton kernel：只有一个排队

![三个 kernel 各开哪些 program：只有中间一个沿块排队](/img/in-post/linear-attention-and-ssm-prefill-and-decode-kernels-triton-prefill-programs.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第三章第 6 节。一个 40 token 的请求、块长 16。第一个 kernel 每块各算各的，解出 u、w；第二个沿块算 U = u − wS、把状态传给下一块，末状态写回槽位；第三个每块同时算输出。GDN 真实块长 64，4096 个 token 串行 64 步。
</aside>

<!-- v -->

### 现有实现与怎么选：层类定后端，层里选 kernel

| 层与硬件 | prefill 用 | decode 用 |
|---|---|---|
| GDN，H100（$$d_k = d_v = 128$$） | FlashInfer（首次 JIT） | FLA packed decode |
| GDN，SM 10.x（B200 一类）、12.x，CUDA ≥ 13 | FlashInfer；10.x 上指定 `cutedsl` 时 CuTe DSL | 同上 |
| GDN，A100 等其他 NVIDIA | Triton/FLA | 同上 |
| GDN，MI300 一类（AITER 可用） | AITER FlyDSL | AITER 的 Triton decode |
| GDN，gfx1151（RDNA3.5） | HIP（编译时带了才有） | 同上 |
| Mamba2，NVIDIA / AMD GPU | Triton SSD | Triton `selective_state_update` |
| CPU | C++ 算子 | C++ 算子 |

**都有 Triton 写的通用实现兜底，这一点和 attention 后端不同**

<aside class="notes" markdown="1">
原文第五到七章。GDN 的 kernel 改写自 flash-linear-attention（Triton，分块六步），Mamba2 的改写自 state-spaces/mamba（Triton，SSD 五步），另有 FlashInfer、CuTe DSL、AITER、HIP、SYCL、CPU 几套；不依赖 pip 上的 `fla`、`mamba_ssm`。
两层选择（第七章第 1 节）：后端由层类型一对一定下，`MambaAttentionBackendEnum` 有 MAMBA2、SHORT_CONV、LINEAR、GDN_ATTN 四个成员（另有 CUSTOM 占位），`get_mamba_attn_backend` 没有候选、没有排序。kernel 在层的构造函数里按平台和开关选：`--gdn-prefill-backend` 不给时是 `auto`，硬件和维度满足 FlashInfer 就用它，否则 Triton；指定 `flashinfer` 或 `cutedsl` 而条件不满足时打 warning 退回 Triton；SM 11.x 默认 Triton，指定 `cutedsl` 时用 CuTe DSL。Mamba2 的 `--mamba-backend`、`--mamba-prefill-backend flashinfer` 条件更窄（SM100、SM103，head_dim 64、d_state 128、bf16），不满足时直接 `ValueError`。CPU 上在模块导入时把函数名整个替换掉。
选中谁：GDN prefill 打一行 `Using %s GDN prefill kernel (requested=%s, head_k_dim=%s).`。
</aside>

---

## 09 · 线性注意力与 SSM（下）——状态的存放、回退与接入

**状态大小和上下文长度无关，和 KV cache 共用一个块池**

| 上下文 | 12 层 attention 的 KV | 36 层 GDN 的状态 | 若 48 层全是 attention |
|---|---|---|---|
| 1024 | 24 MiB | 37.7 MiB | 96 MiB |
| 4096 | 96 MiB | 37.7 MiB | 384 MiB |
| 32768 | 768 MiB | 37.7 MiB | 3072 MiB |
| 262144 | 6144 MiB | 37.7 MiB | 24576 MiB |

Qwen3-Next 一个请求的 KV 与 GDN 状态（bf16，TP = 1）

- 一个 GDN 层的状态 ≈ 一个 attention 层 536 个 token 的 KV：短请求不省，长上下文才省

<aside class="notes" markdown="1">
原文 /linear-attention-and-ssm-state-and-integration.html，表在第二章第 1 节。Qwen3-Next-80B-A3B：48 层，每 4 层 1 层 attention、3 层 Gated DeltaNet（GDN）；GDN 16 个 key head、32 个 value head，head 维 128，卷积宽 4。一个 GDN 层一个请求：conv_state `(3, 8192)` 49,152 B，ssm_state `(32, 128, 128)` 1,048,576 B，合计约 1.05 MiB；ssm_state 占 95.5%，可用 `--mamba-ssm-cache-dtype float32` 单独改成 fp32。
</aside>

<!-- v -->

### 页要一样大：attention 的一页加到 576 个 token

![attention 的页每次加 64 个 token，加到装得下一份 GDN 状态为止](/img/in-post/linear-attention-and-ssm-state-and-integration-page-align.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文第二章第 3 节。块池里的页按归属的组解读：归 attention 组时是若干 token 的 K、V，归 GDN 组时是一个请求的 conv_state + ssm_state。GDN 状态 1,097,728 字节，不能拆；512 个 token 的页装不下，576 个的页是 1,179,648 字节，GDN 补齐 7.46%。
</aside>

<!-- v -->

### 状态被覆盖了，怎样回到过去

![要回到处理完 t1 时的状态：三种办法](/img/in-post/linear-attention-and-ssm-operators-three-ways-back.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文第三章。prefix caching 在块边界存一份快照：跨块之前把状态拷进新槽位，旧槽位就是快照，prefill 也切在块边界上。投机解码给每个草稿 token 留一个状态槽位，接受几个就从第几个槽位读。ReplaySSM 只存检查点和最近几步的输入，用时重放，Mamba2 的投机解码因此不用多留槽位。
ReplaySSM（第三章第 3 节，`--use-replayssm`，默认关、实验性）：槽位里的状态只在 flush 时写，平时把每步写进状态的 $$u_t$$、$$k_t$$、$$g_t$$ 追加进长 16 的环，用时从检查点重放。省的是每步整份状态的写回（读没有省，环还多占显存）；Mamba2 投机解码时不用给每个草稿 token 多留状态块，GDN 开投机解码则直接报错。用 KDA 的 Kimi Linear、Kimi K3 上，这个开关只能和投机解码一起开，单独开会报错。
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
原文第四章，表在第 1 节；状态布局图在第二章第 3 节。层继承 `MambaBase`（`AttentionLayerBase` 的子类），实现 `get_state_shape()`、`get_state_dtype()`、`mamba_type` 等；模型类实现 `IsHybrid`。
不开 prefix caching 时一个请求在一个 GDN 组里只占 1 块。
CUDA Graph（第四章第 4 节）只在纯 decode 的 batch 上整图重放。
测试（第五章）：和逐 token 递推比；测单步（输出和状态）、分块（对参考、切段对不切段）、prefill 接 decode、整模型开关 prefix caching 输出一致。
落地顺序：递推参考 → 按块实现在 fp64 下对上 → decode 一步按槽位读写（补齐行指向 0 号槽位时跳过）→ 层类继承 `MambaBase`、把计算包成注册过的算子并加进断点列表 → 模型类实现 `IsHybrid` → 上面四类测试。
</aside>

---

## 10 · MoE 层（上）——算什么、怎样分段、现有实现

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

专家段的两种接口

- 四段：路由、prepare、专家计算、finalize；prepare 和 finalize 由同一个类实现
- 两段必须同为 Modular 或同为 Monolithic，混搭抛 `ValueError`
- 分段之后，17 个 prepare/finalize 类和专家类各写各的：组合数从相乘变成相加

<aside class="notes" markdown="1">
原文第四章第 1、3、4 节，第五章第 4、5 节。Monolithic 接口留给把路由和专家计算做进同一个 kernel 的外部库。如果不分段，「DeepEP low-latency + FP8 + DeepGEMM」和「单卡 + FP8 + DeepGEMM」是两个不同的整层实现，通信方式数乘以专家 kernel 数都要写一遍。加权求和由谁做，通过 `TopKWeightAndReduce` 对象商定（NoOP、Contiguous、NaiveBatched、Delegate）。v0.35.0 的 `fused_moe/` 下 `router/` 18 个文件，`prepare_finalize/` 15 个，`experts/` 44 个。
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
原文第五章第 2、4、5 节。两段能不能拼，由三样决定：接口同为 Modular 或 Monolithic；激活格式满足 `is_superset`；专家实现的 `_supports_parallel_config` 接受这种通信方式。前两条在 `make_moe_kernel` 和 `FusedMoEKernel` 构造时检查，第三条在选择时检查。17 个 prepare/finalize 类里，输出 Standard 的 11 个，BatchedExperts 的 5 个，PaddedStandard 的 1 个（DeepEP v2）。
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
专家段能和哪些 prepare/finalize 拼、能做哪些量化格式，都写在专家类的能力声明里；构造模型时逐个询问这些声明来选实现，在《MoE 层（下）——选择、调参与接入》。
</aside>

---

## 11 · MoE 层（下）——选择、调参与接入

**同时绑三样，决定拆成两次：构造时选专家实现，每步查分块参数**

| | 第一次决定 | 第二次决定 |
|---|---|---|
| 绑什么 | 专家权重的布局、跨卡通信方式 | 本步的 token 数 |
| 什么时候 | 构造时选；加载后转换权重、拼装 | 每步，专家实现的 `apply` 开头 |
| 候选在哪 | `fused_moe/oracle/` 的九个文件 | `fused_moe/configs/` 下 369 个调优 JSON |
| 选不到时 | 报错 | 用默认配置，打一条 warning |
| 结果存在哪 | 层上的 `quant_method.moe_kernel` | 不存 |

<aside class="notes" markdown="1">
原文 /moe-layer-operators-selection-and-integration.html，第二、三、五章。第一次：`quant_method.__init__` 调对应量化格式的 `select_*_moe_backend`，按平台和配置排出候选，逐个问（候选的先后见第三章第 4 节）；每个专家类用 `is_supported_config` 的 14 项检查回答能不能做（第三章第 3 节）。选中之后才转换权重、拼 kernel，之后不能再换（第三章第 6 节）。手动指定用 `--moe-backend`，指定的后端不支持时报错，不退回自动选择；自动选择走完候选表没人答应也报错（第三章第 5 节）。
跨卡通信方式经激活格式筛掉候选（第二章第 3 节、附录第 7 节）：不用 all2all kernel、`allgather_reducescatter`、`deepep_high_throughput` 等是 Standard；`deepep_v2` 是 PaddedStandard；`deepep_low_latency`、`nixl_ep`、`mooncake_ep`、`alltoall_batched` 是 BatchedExperts，只剩各家的 batched 版。`_supports_parallel_config` 是第二道筛子。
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
原文第四章第 1 节、附录第 7 节的判断表（按 v0.35.0 源码推出，未运行）。H100 bf16 行：装的 FlashInfer 没有 `cute_dsl_fused_moe_bf16` 时是 `TritonExperts`。H100 FP8 分块：`ep_size` 为 1 时 Triton 提到最前，大于 1 时 FlashInfer CUTLASS 提到最前；DeepEP low-latency 时是 `BatchedDeepGemmExperts`。B200 上换并行方式会换类，不一定换 kernel 库：TRT-LLM 的几个后端都是「Monolithic 版优先，开了 all2all 就落到 Modular 版」，因为 Monolithic 版自己做路由，只看得到本卡的 token；FP8 和不量化的例外，用 `allgather_reducescatter` 时每卡收齐了全部 token，Monolithic 版仍然能用。
H100 上 NVFP4 其实按 W4A16 跑：没有一个 9.0 上的后端执行 NVFP4 的激活量化，日志有 `runs … activations as unquantized` 的警告；设 `VLLM_STRICT_QUANT_SCHEME=1` 让它落到更慢的模拟实现。没装 humming-kernels 时 W4A16、NVFP4 落到 `MarlinExperts`。AMD 上默认落到 Triton，设了 `VLLM_ROCM_USE_AITER=1` 才用 AITER。
候选顺序的依据（附录第 6 节）分三种：注释写了原因的（DeepEP v2 的补齐行、Hopper 上未量化 FlashInfer kernel 比 Triton 慢、consumer Blackwell 的共享内存限制）；只写了偏好、没附基准的（Hopper 上分块 FP8「张量并行偏好 Triton、专家并行偏好 FlashInfer CUTLASS」，Humming 只在 9.0 上排到 Marlin 前）；只写偏好、但能从接口推出原因的（TRT-LLM 的 Monolithic 版排在 Modular 版前：它只接不用 all2all 的部署（FP8 和不量化的还接 `allgather_reducescatter`），排前面不会让谁选不到 TRT-LLM，两者都答应时它连路由一起做、做的事更少）。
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
原文第五章第 3–5 节。入口是 `try_get_optimal_moe_config`；`VLLM_TUNED_CONFIG_FOLDER` 指向自己的调优文件。没有本机 GPU 的调优文件不报错，只有告警 `Using default MoE config. Performance might be sub-optimal!`。同样每步才定的还有要不要排序、行数少时要不要对调 A、B、共享专家和谁重叠。DeepGEMM 还是 Triton（`TritonOrDeepGemmExperts`，第五章第 5 节）默认不是每步选：`VLLM_USE_DEEP_GEMM_E8M0` 默认为 1，只要 DeepGEMM 能用就固定用它；设成 0 才每步看形状。
共享专家的重叠（第六章）：prepare/finalize 支持异步时，`_finalize` 发起合并之后、等它完成之前算共享专家。DeepEP high-throughput 的合并跑在通信 stream 上，和计算 stream 上的共享专家同时进行；DeepEP low-latency 把合并拆成「发」和「收」两次启动，共享专家排在中间。
</aside>

<!-- v -->

### 行数少时把两个矩阵对调：swap-AB

![手算例子的 14 行：不换时补到 256 行，换了 A、B 只补到 64 列](/img/in-post/moe-layer-operators-selection-and-integration-swap-ab.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第五章第 5 节。CUTLASS 的矩阵乘按固定大小的块算，H100 上默认一块 64 行 × 256 列。每个专家只有几行时 64 行里几乎全是空位；对调并转置之后，行变成列，列方向可以切得很细。`CutlassExpertsFp8` 在重排后的行数不超过 64 时换。它没有改权重的摆法，也没有改收到的数据的摆法，所以能每步再定。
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
`test_modular_kernel_combinations.py` 把登记的 prepare/finalize 类和专家类两两配对。树外插件用 `Platform.get_moe_backends()`（v0.35.0 只有 FP8 的 oracle 接了）、`CustomOp.register_oot` 或 `PluggableLayer.register_oot`。确认线上选中了谁，看默认日志里的汇总表（`moe` 一行），或读 `quant_method.moe_kernel`；别的类为什么被拒在 DEBUG 日志里。
不经过 oracle 的一种（第四章第 4 节）：DeepGEMM MegaMoE，用 `--kernel-config '{"moe_backend": "deep_gemm_mega_moe"}'` 打开。
MoE 两篇的常见误区：「`--moe-backend` 指定的后端不支持时会退回自动选择」；「新 GPU 没有调优文件会报错」；「每步的决定可以换权重摆法」；「通信方式和专家 kernel 各自独立选」。
</aside>

<!-- v -->

### 专家上挂 LoRA：按（槽位，专家）分组

![同样 4 个（token，专家）对，基座按专家分 3 组，LoRA 按（槽位，专家）分 4 组](/img/in-post/moe-layer-operators-selection-and-integration-lora-groups.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
原文第七章第 6 节。t0、t1 都选了 e1：基座那一半在同一组，乘同一份 W；LoRA 那一半槽位不同，各乘各的。权重比普通线性层的 LoRA 多一维专家，排序和补齐到块大小的办法与基座相同，键从专家换成（槽位，专家）。专家类要混入 `LoRAExpertsMixin` 才能和 LoRA 一起用。
</aside>

---

## 12 · 通信算子——all-reduce 及其与计算的重叠

![两张卡各算出 7 个 token 的部分和，相加得到完整结果](/img/in-post/communication-operators-all-reduce-and-overlap-partial-sums.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /communication-operators-all-reduce-and-overlap.html，第二章。张量并行时行并行线性层的输出是部分和，all-reduce 把它们逐个数相加，每张卡都拿到总和。这组权重让卡 0 的数落在个位、卡 1 的落在十位。
消息大小是 T × 隐藏维 × 每个数的字节数，和卡数无关。Llama 3 8B 一个 token 8 KiB，每步 65 次（32 层各 2 次，加嵌入层 1 次）。小消息的时间花在发起和等待上，大消息的花在搬数据上，所以没有一种实现两头都快。
</aside>

<!-- v -->

### 自己写：读之前等一次，读完再等一次

![一次 all-reduce 里的两次等待，以及去掉第二次等待的后果](/img/in-post/communication-operators-all-reduce-and-overlap-two-waits.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文第三章。两个进程加一块共享内存：各写自己那一格，等齐，互相读、相加，再等所有人读完。去掉第二次等待，卡 1 读到 [120, 160] 而不是 [21, 62]，程序不报错。vLLM 的 custom all-reduce 里叫 `barrier_at_start`、`barrier_at_end`。
一阶段每张卡读 (n−1) 份消息，两阶段读 2(n−1)/n 份但多等一次。vLLM：2 张卡只用一阶段；4 张卡以 512 KiB 为界，6、8 张卡以 256 KiB 为界。相加的部分可以写成一个 Triton kernel，收到的就是几个指针。
</aside>

<!-- v -->

### 三种走法，默认会建四个

| 实现 | 数据怎么走 | 接多大（4 张 H100） |
|---|---|---|
| FlashInfer | 交换机做加法；没有 NVSwitch 时读对方显存 | 不超过 2 MiB |
| vLLM custom | 直接读对方显存 | 小于 8 MiB |
| PyTorch 对称内存 | 交换机做加法 | 不超过 32 MiB，只接 bf16 |
| NCCL | 沿环或树一站站传 | 全接，兜底 |


<aside class="notes" markdown="1">
原文第四章。直接读对方显存要求卡之间能直接互访；交换机做加法要 NVSwitch 多播，数据要先复制进对称内存；NCCL 不挑硬件，跨机器也行。默认关着的 NCCL 对称内存、FlashInfer PCIe IPC，AMD 上的 AITER 和 QuickReduce，都在原文附录。
</aside>

<!-- v -->

### 每次调用逐个问，第一个答应的就用

![7、1000、2048、8192 个 token 各由哪个实现接下](/img/in-post/communication-operators-all-reduce-and-overlap-four-batches.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第五章。单机 4 张 H100，Llama 3 8B，不开编译，按源码上限推出。判断只看形状、类型、大小，不读数据。2 张卡、8 张卡的分界不同，见原文的范围图。
代价：没用上的候选也占显存（4 张 H100 时每张卡 custom 128 MiB、对称内存 32 MiB、FlashInfer 约 12 MiB）；结果末位可能随拼批变（`VLLM_BATCH_INVARIANT=1` 管住）；每次多几个判断；要测的组合变多。
加一个候选（第七章）：默认 `disabled = True` 逐项放开，`should_use` 上限先取小，先插在 NCCL 前面，做基准再定位置。
</aside>

<!-- v -->

### 默认部署里，选择会提前做

![三段 token 数的 all-reduce 选择各在什么时候做](/img/in-post/communication-operators-all-reduce-and-overlap-when-chosen.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第六章。4 张 H100、Llama 3 8B。256 是融合 kernel 的上限 2 MiB ÷ 每个 token 8 KiB；512 是 H100 上默认录到的最大 token 数。2 张卡时上限是 64 MiB，所有批都用融合 kernel；8 张卡是 0.5 MiB，只到 64 个 token。vLLM 按 token 数分段编译，每段一份，融合 pass 用 `is_applicable_for_range` 回答这一份换不换。录 CUDA Graph 时判断链跑一遍，重放时不再执行，所以「接不接」只能依赖形状、类型、卡数。
</aside>

<!-- v -->

### 7、300、1000 个 token 各走一遍

![7、300、1000 个 token 各用哪份编译结果、有没有录好的图、实际执行哪个 kernel](/img/in-post/communication-operators-all-reduce-and-overlap-three-token-counts.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第六章第 1 节，4 张 H100、Llama 3 8B。7 个：all-reduce 编译时就和 RMSNorm 换成一个 kernel，补到 8 个 token 重放。300 个：补到 304，重放 304 那张图，图里是录图时选的 custom all-reduce。1000 个：没有图可放，真的执行 Python，走到 all-reduce 时问一遍判断链。所以默认部署里，判断链只在录图时和超过 512 个 token 的步里执行。
</aside>

<!-- v -->

### 拆成两半：先各拿一段总和，再互相补齐

![7 个 token 补到 8 行，先 reduce-scatter 再 all-gather](/img/in-post/communication-operators-all-reduce-and-overlap-rs-ag.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第八章。7 个 token 补一行 0 凑成 8 行，每张卡 4 行。停在中间有两个好处：加残差、RMSNorm 每张卡只做自己那段（序列并行）；每一行只有一个去处，可以和前后的矩阵乘同时做。传的数据没有变多。
</aside>

<!-- v -->

### 算完一块就发一块

![行并行 GEMM 与 reduce-scatter 的三种排法](/img/in-post/communication-operators-all-reduce-and-overlap-timeline.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第九、十章。方案一（分块流水）：PyTorch `fused_matmul_reduce_scatter`，两条 stream、两块缓冲区轮流用；Transformer Engine 的 `pipeline` 也是这种。方案二（一个 kernel 里边算边加）：vLLM `GemmRsAr`，只支持 Blackwell。还有方案三：GEMM 按信号读 all-gather 的结果，PyTorch `_async_input_mm`，只能用在 all-gather 之后。长短是示意。
</aside>

<!-- v -->

### 重叠怎么选：token 够多才融合

| 场景 | 用什么 |
|---|---|
| 模型没写序列并行（包括 Llama） | all-reduce 的判断链 |
| 矩阵乘 + reduce-scatter，token 少 | 先算完，再 `sp_reduce_scatter` |
| 同上，至少 128 个 token，Blackwell，开了 `VLLM_ENABLE_GEMM_RS` | `GemmRsAr` |
| all-gather + 矩阵乘，每张卡至少 1024 个 token | `fused_all_gather_matmul` |
| 训练，Megatron-LM + Transformer Engine | `--sequence-parallel --tp-comm-overlap` |


<aside class="notes" markdown="1">
原文第十章第 4、5 节。门槛来自 Blackwell 上的测量；MiniMax-M3 把 128 提到 1024，因为低于它两种一样快。vLLM v0.35.0 不会自动拆 all-reduce，由模型代码调 `sequence_parallel.py`。
接一种新的融合 kernel：`maybe_init_xxx`（启动时一次）、`can_run(linear)`（每层一次）、`should_run(x)` 和 `apply`（每次调用）。没有公共的判断链可插，选择写在模型的 `forward` 里。
测试（第十一章）：和不融合的做法比；覆盖除不尽的 token 数；连着调用两次。
本篇常见误区：「all-reduce 用哪个实现启动时就定了」；「开了 CUDA Graph 判断链照样每步走」；「没被选中的候选不占资源」。
</aside>

---

## 13 · 采样算子——每步按请求选实现

**最快的 kernel 能不能用，要看这一批请求各自带了什么参数**

![7 个 token 里只有 5 行 logits 进采样，每行带自己的参数](/img/in-post/sampling-operators-rows.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /sampling-operators.html，图在第二章第 1 节。还是前几篇的 5 个请求、7 个 token，词表缩成 6 个「词」。R0 温度、top-k、top-p 都开；R1 只开 top-p；R2 带 seed；R3 贪心；R4 有结构化输出。
采样四步：温度、top-k、top-p、抽样（第二章第 2 节）。
</aside>

<!-- v -->

### 加噪声取最大，就等于按概率抽

![Gumbel-max：logits 加噪声后取最大，两次手算](/img/in-post/sampling-operators-gumbel.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第二章第 3 节。每个词一个闹钟，logit 越大响得越早，谁先响选谁。不用先求和，切成块就能并行；不加噪声就是贪心，所以一批里贪心和随机的行可以混着算。最小的 Triton kernel 在第三章第 4 节：每块求最大，再合并。
</aside>

<!-- v -->

### 每个请求自己的 seed：噪声算出来，不排队领

![共用随机数发生器与由 seed 计算噪声的对比](/img/in-post/sampling-operators-noise-source.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第三章第 3 节。噪声由（seed，位置，词的编号）散列得到，和谁拼批、排第几行都不影响。vLLM 的 `gumbel_sample` 用 MurmurHash3，没带 seed 的请求入队时随机分配一个。
</aside>

<!-- v -->

### 不排序的过滤：先抽一个，再看够不够格

![FlashInfer 的先抽再核对：R1 用三次抽到一个够格的词](/img/in-post/sampling-operators-sample-then-check.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第四章。两种办法：vLLM 的 Triton 过滤找一个门槛，恰好 k 个比它大（三分法，论文 Qrita）；FlashInfer 先抽再核对，不够格就把它和比它小的都排除、重抽。每次排除的都是本来就该删的词，所以分布不变。小批量时 vLLM 把只开 top-p 的行切成几段并行扫，最多 32 段。
</aside>

<!-- v -->

### 混进一个请求，整批换路

![同一批请求逐个加入时，整批走融合还是分步](/img/in-post/sampling-operators-batch-choice.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第五章。启动时查一次融合采样可不可用；每步由 `Sampler.sample` 里的 `fused_sampler_eligible` 看四个条件：没人开 top-k 或 top-p、要处理后的 logprobs、有贪心的、有带 `seed` 的。一条成立，整批走分步（Triton 过滤 + Gumbel）。判断只读 CPU 上的 NumPy 数组。
什么参数都不带，不等于不过滤：vLLM 默认读模型的 `generation_config.json`，Qwen3-8B 写着 top-k 20、top-p 0.95，所以整批走融合。
加一种融合 kernel（第六章）：改四处；分布要对；−∞ 的词一次都不能抽到。
</aside>

<!-- v -->

### 抽之前的改写：只改数，不影响选择

![一行 logits 依次经过 bitmask、logit bias、惩罚、温度、min-p、top-k 与 top-p](/img/in-post/sampling-operators-logits-chain.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第七章。bitmask 在 model runner 里最先做，一个 int32 管 32 个词；`Sampler` 里依次是 logit bias、惩罚、屏蔽词、自己加的 processor、思考预算、温度、min-p。都是一个 kernel 处理整批，每行按请求取自己的参数。必须先屏蔽再 top-k，不然名额会被不允许的词占掉。有结构化输出的请求照样能走融合采样。
</aside>

<!-- v -->

### 投机解码：从左到右验草稿

![R1 的两个草稿词逐个验证](/img/in-post/sampling-operators-verify.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第八章第 1 节。按 $$\min(1, p/q)$$ 接受；第一个被拒的位置在 p 比 q 多的部分里重抽，后面作废；全部接受多抽一个 bonus。例子里平均每轮 2.28 个词。
只要有一个请求带草稿，整批都交给 `RejectionSampler`，四个 Triton kernel 接力，里面没有融合采样（第八章第 3、4 节）。
</aside>

<!-- v -->

### 验证的四个 kernel 接力：全程不回 CPU

![验证的四个 kernel 之间传的中间数组](/img/in-post/sampling-operators-four-kernels.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第八章第 3 节。第一个扫整行，每块出一个最大值和一个指数和；第二个从左到右验，找到停下的位置；第三个只在停下的那一行算「p 比 q 多出来的部分」，加噪声取最大；第四个挑出词，写进输出。拆成四个，是为了把「扫整行」分给很多 program。
</aside>

<!-- v -->

### 分布为什么不变：接受的加上补抽的，正好是目标

![接受的部分加上重抽的部分等于目标分布](/img/in-post/sampling-operators-verify-sum.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第八章第 2 节。草稿差只会拒得多，不会改变分布。草稿模型抽词和被拒后重抽不能用同一组噪声，否则词 1 的 28% 变成 26.8%、词 4 的 15% 变成 16.1%；vLLM 给草稿的位置加 2 的 30 次方错开。
</aside>

<!-- v -->

### 每步才选，代价是什么

| 代价 | all-reduce | 采样 |
|---|---|---|
| 每步多几次判断 | 录进 CUDA Graph 后不再问 | 在图外，每步都问 |
| 候选要备着 | 每个都占缓冲区 | 几乎不占显存 |
| 拼批会改变结果 | 相加的顺序可能不同 | 随机数来源不同，带 `seed` 可固定；logits 的末位差另说 |
| 要测的组合变多 | 每个候选、每段边界 | 每个候选、混批 |

<aside class="notes" markdown="1">
原文第十章。共同的做法是分两级：能在启动时排除的先排除，留到每步的只有真正要看输入的那一点，而且不碰 GPU。能不能每步换，看它有没有留下按自己格式存的东西：线性层留下权重，attention 留下 KV cache，采样什么都不留。
测试（第九章）：过滤逐个比；抽样做卡方检验；同样的 seed 和位置结果相同；不该出现的词一次都不能出现。
本篇常见误区：「带 seed 的请求只影响自己」（整批都走分步）；「有结构化输出就不能走融合」；「开了投机解码还会用融合采样」。
</aside>

---

## 14 · 带反向的算子

**训练算子多交三样：反向、留到反向的数据、能原样再算一遍**

![RMSNorm 的前向与反向各读写什么](/img/in-post/operators-with-backward-io.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /operators-with-backward.html，图在第二章第 1 节。沿用 RMSNorm 的四个数。源码版本：PyTorch v2.14.0、Megatron-LM core_v0.21.0、Transformer Engine v2.22.0、torchtitan v0.5.0。
反向写错了 `gradcheck` 能查出来；后两样出了错程序不报，只是显存不够，或者梯度悄悄变错。
</aside>

<!-- v -->

### 对 x 的梯度有两份，漏一份不报错

![对 x 的梯度由两份相减得到](/img/in-post/operators-with-backward-two-paths.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第二章第 2 节。核对用有限差分：x 加一点减一点，看损失差多少，第 0 个数得 0.317679，和公式一致（第二章第 4 节）。
</aside>

<!-- v -->

### 靠自动求导，每个节点只管自己

![RMSNorm 两种写法为反向保存的字节数](/img/in-post/operators-with-backward-saved-bytes.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文第三章、第四章第 3 节。前向每调一次可求导的运算就建一个节点，节点留下自己反向要用的张量。第二次乘法要用它的乘数 u，就把和 x 一样大的 u 留下了，公式里并没有它。自己写 `autograd.Function` 只存 x、weight、r。
</aside>

<!-- v -->

### GPU 上的难点：weight 的梯度要跨行相加

![两步归约：3 个 program 各写一行部分和，再按列相加](/img/in-post/operators-with-backward-two-step.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第五章第 2、3 节。行分给了不同的 program，都要往同一个梯度里加。原子加先后不定，浮点的和就可能不同。分两步：每个 program 先加完固定的几行，写自己那一行；再按列加。TE 的 `rmsnorm_bwd` 也这样做。反向 kernel 自己也要登记成一个 `custom_op`，编译时才走得通（第五章第 4 节）。
</aside>

<!-- v -->

### 写反向的五种方式

| 写法 | 存什么 | 对不对由谁保证 |
|---|---|---|
| 什么都不写 | 每个运算各存各的，常有多余 | PyTorch |
| `derivatives.yaml` | 规则里写到谁就存谁 | PyTorch 的测试 |
| `autograd.Function` | 自己定，格式也能换 | 自己 |
| `custom_op` + `register_autograd` | 自己定，只能从输入输出里取 | 自己 |
| 前向反向各一个 kernel | 自己定 | 自己，kernel 还要另测 |

<aside class="notes" markdown="1">
原文第六章。`derivatives.yaml` 要进 PyTorch 主仓库；`custom_op` 的算子不能原地改输入。选的时候依次问：能不能用自带运算拼、存得多不多、编译器能不能解决、要不要让编译器认得、反向值不值得合成一个 kernel（第六章第 4 节，有三个例子）。
</aside>

<!-- v -->

### Megatron-LM 的 SwiGLU：前向、反向各一个 Triton kernel

![Megatron-LM 的 SwiGLU Triton kernel：前向和反向各读写什么](/img/in-post/operators-with-backward-swiglu-triton.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第六章。反向把 grad、gate、up 各读一次，两半梯度直接写进同一个输出，不拼接，也没有临时张量。同一个层算子在 Megatron-LM 里有几种实现，怎样选见第六章第 5 节；换实现会改变显存占用。
</aside>

<!-- v -->

### SwiGLU 三种写法，一层差 448 MiB

![SwiGLU 三种写法为反向保存的张量](/img/in-post/operators-with-backward-swiglu-saved.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文第七章。最满的时刻在前向刚结束、反向刚开始（第三章第 3 节）。存的是同一块内存，原地改了会靠版本号发现并报错，所以训练算子默认写进新张量。
存 FP8：随机输入上梯度误差 2.9%，只舍入到 bf16 是 0.17%。搬到 CPU 来回各约 7.3 ms，整段重算约 2.9 ms，都是按硬件峰值估的下限（第七章第 5 节）。
挂上 LoRA 又多一份（第七章第 6 节）：算 A 的梯度要存整个 x，Llama 3 8B 一层 2048 个 token 多存 16 MiB。
</aside>

<!-- v -->

### 重计算：两遍不一样，也不报错

![重算 dropout 时恢复与不恢复随机数状态](/img/in-post/operators-with-backward-dropout.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第八章。三条要求：随机数从默认发生器取；前向没有只该发生一次的动作；不原地改这一段的输入。`torch.utils.checkpoint` 只恢复 CPU 和当前设备的默认状态，核对时只比个数、形状、类型、设备。Megatron-LM 为有名字的随机数状态自己写了 `CheckpointFunction`，TE 为 FP8 的缩放系数在重算前换回旧值。
</aside>

<!-- v -->

### 四类检查，各查一样东西

| 检查 | 查什么 | 查不出什么 |
|---|---|---|
| `gradcheck` | 反向的公式对不对 | bf16 下的数值误差、登记 |
| `opcheck` | 登记对不对，编译后变没变 | 公式 |
| 和参考答案比数值 | kernel 算得准不准 | 前两样 |
| 开、关重计算比梯度 | 能不能原样再算一遍 | 前三样 |


<aside class="notes" markdown="1">
原文第九章。`gradcheck` 要 float64，形状要小但要多行。`opcheck` 里和反向有关的是 `test_autograd_registration` 和 `test_aot_dispatch_dynamic`。
本篇常见误区：「`gradcheck` 过了就验收完了」；「靠自动求导最省事也最省显存」；「`checkpoint` 会恢复全部随机状态」；「存 FP8 只省显存」。
</aside>

<!-- v -->

### 接进训练框架：只换 `forward`，别的都沿用

![把小模型里 5 处 RMSNorm 换成自己的实现](/img/in-post/operators-with-backward-swap-layer.svg){: style="max-height: 400px"}

- torchtitan 用 `@override` 声明、启动时点名；Megatron-LM 用 `--spec`

<aside class="notes" markdown="1">
原文第十章。换的时候五样不能动：参数的名字和形状、初始化、输出类型、参数上的标记、不支持时直接报错。Megatron-LM 的 `sequence_parallel` 标记漏了不报错，各卡的 `weight` 会慢慢变得不一样。
确认换上了：torchtitan 的启动日志写匹配到几处（Llama 3 8B 应是 65），再看 `y.grad_fn` 的名字和 profiler 里的 kernel 名。接两个框架的代码没有运行过。
</aside>

---

## 15 · 融合优化器

**一个有记忆的算子：这一步算出的 m、v，下一步还要用**

![优化器一步读写什么](/img/in-post/fused-optimizer-operators-io.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /fused-optimizer-operators.html，图在第二章第 1 节。例子接着上一篇：RMSNorm 的 weight 和它的梯度。m 是梯度的滑动平均，v 是梯度平方的滑动平均。源码版本：PyTorch v2.14.0、Transformer Engine v2.22.0、Megatron-LM core_v0.21.0、torchtitan v0.5.0。
Llama 3 8B 用 float32：参数、梯度、m、v 各 32.1 GB，状态是参数的两倍，64.2 GB。
</aside>

<!-- v -->

### 步子的量级由学习率定，方向来回变就走得慢

![AdamW 第二步的手算](/img/in-post/fused-optimizer-operators-step2.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第二章第 2、3 节。第一步比值都是正负 1；第二步第 1 个参数的梯度反了向，m 几乎抵消，只走 0.001。偏差修正要用步数，所以步数也是状态（第二章第 4 节）。
</aside>

<!-- v -->

### 三种写法差在读写几遍

![八个小运算与一个融合 kernel 各读写每个数几遍](/img/in-post/fused-optimizer-operators-passes.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第三章。for 循环和 foreach 都是 8 个运算、20 次读写、80 字节；foreach 只是把发起的次数减少，还要多占一整份参数的内存。融合 7 次、28 字节。
</aside>

<!-- v -->

### 自己写：一个 program 管一段

![融合 AdamW 的一个 program 读写什么](/img/in-post/fused-optimizer-operators-program.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第四章。Triton kernel 用解释器跑过，和 torch.optim.AdamW 走 5 步最大差 2.4e-07（float32）。登记成 custom_op 时，会被改写的张量列表都要写进 mutates_args。
</aside>

<!-- v -->

### 很多张量一次启动：查表

![把多个张量切块装进两次 kernel 启动](/img/in-post/fused-optimizer-operators-chunk-table.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第四章第 2 节、第六章第 5 节。PyTorch 每块 65536 个数，一次最多 320 块（CUDA 13 构建时 2240 块）。Llama 3 8B 一步，fused 要启动 384 次或 55 次；for 循环 2328 次；foreach 约 3072 次或 440 次。账面数字，未在 GPU 上实测。另一种办法是先把参数拼成一整块内存，一步只启动一次。
</aside>

<!-- v -->

### 默认不是 fused，要自己传

- PyTorch：什么都不传，GPU 上用 foreach，CPU 上用 for 循环
- torchtitan：默认 `fused=True`，另有 `moment_dtype` 把 m、v 存成 bf16
- Megatron-LM：TE → Apex → PyTorch，只看装没装
- 退到 PyTorch 时没传 `fused`：名字还叫 Adam，读写从 28 字节变成 80

<aside class="notes" markdown="1">
原文第六章第 3、4 节，第七章。fused 配合 GradScaler 时，把「除回缩放系数」和「有 inf 就跳过」都放进 kernel，每参数 32 字节。Megatron-LM 的回退只有一条警告，看模块变量 `USING_PYTORCH_OPTIMIZER`。
</aside>

<!-- v -->

### 参数是 bf16：小更新会被舍掉

![bf16 参数丢掉小更新与两种保存高精度副本的办法](/img/in-post/fused-optimizer-operators-remainder.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文第七章第 3 节。TE FusedAdam 的 `master_weights` 存整份 float32，`store_param_remainders` 只存差的 16 位。PyTorch 的 fused 没有这个功能。
</aside>

<!-- v -->

### 状态丢了不报错，要再走一步才知道

![从 checkpoint 恢复后第 3 步的更新量](/img/in-post/fused-optimizer-operators-resume.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第九章，验收在第十章。state_dict 按参数的序号对应，恢复时顺序不能变。验收：存、读、再走一步，和不中断的一致；只恢复参数时应当不一致。CUDA Graph 回放时 Python 不执行，步数要在 GPU 上，设 `capturable=True`。
</aside>

<!-- v -->

### 接进 torchtitan：告诉它可以各算各的

![参数切在两张卡上时各卡只更新自己的分片](/img/in-post/fused-optimizer-operators-dtensor.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文第八章。torchtitan 的参数是 DTensor。PyTorch 自带的优化器算子都有切分规则；自己写的没有，第一次调用就报错，要用 `register_sharding` 写一条。优化器类继承 `torch.optim.AdamW`、只换 `step`，状态的名字不变，框架的 checkpoint 照常用。代码没有在 torchtitan 里运行过。
</aside>

<!-- v -->

### Muon：方向不动，把强度拉平

![AdamW 与 Muon 对同一个梯度矩阵的第一步](/img/in-post/fused-optimizer-operators-muon-why.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第十一章第 1 节。AdamW 逐个数调大小，看不见「方向」。Muon 把一个权重矩阵的梯度当成整体，把各方向的奇异值都推到 1 附近。只给隐藏层的权重矩阵用；归一化的 weight、偏置、embedding、输出层仍给 AdamW；合在一起的 q、k、v 要先切开（第 4 节）。
</aside>

<!-- v -->

### Muon 的瓶颈是矩阵乘，合成一个 kernel 没有用

![Newton–Schulz 的一次迭代：三次矩阵乘](/img/in-post/fused-optimizer-operators-muon-iteration.svg){: style="max-height: 340px"}

- 5 次迭代、每次三次矩阵乘；快慢看低精度矩阵乘和成批

<aside class="notes" markdown="1">
原文第十一章第 2、3、7 节。Llama 3 8B 的隐藏层矩阵一步约 0.67 P 次运算，按 H100 bf16 峰值算 673 ms；同样这些参数，融合 AdamW 按带宽算 58 ms。都是估的下限，不是实测。运算量和 batch 无关，一步训练几十万个 token 时只占百分之几。
矩阵切在几张卡上时（第 5 节），各卡只看自己那片算不对；每次迭代把短边 × 短边的 S 加起来就行。PyTorch、torchtitan、Megatron-LM 都带了实现，动量默认值不同（第 6 节）；TE v2.22.0 没有。
常见误区：「AdamW 默认就是 fused」；「foreach 一定更快」；「checkpoint 丢了优化器状态会报错」；「Muon 写成一个融合 kernel 就快了」。
</aside>

---

## 16 · 低精度训练算子：FP8 与 NVFP4

**FP8 能表示的数少，转之前先乘一个 scale，把数挪进误差稳定的那一段**

![E4M3 在几个区间里的取值与间距](/img/in-post/fp8-training-operators-spacing.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /low-precision-training-operators.html，图在第二章第 2 节。E4M3 从 0.0156 到 448 这一段误差都差不多，差 2.9 万倍；再小就越来越粗，不到 0.001 变成 0。所以 scale 不用很准，只要把数挪进这一段。版本：Transformer Engine v2.22.0、Megatron-LM core_v0.21.0。
</aside>

<!-- v -->

### scale 的三种来源

![定 scale 的三种办法各看哪些数](/img/in-post/fp8-training-operators-three-sources.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第二章第 3 节、第五章第 4 节。TE 的四种 FP8 recipe：delayed（看前几步）；current（这一步，整个张量）；按块（这一步，1×128 或 128×128，scale 取 2 的幂）；MXFP8（这一步，每 32 个一个，scale 存成 1 字节）。只有 delayed 有跨步状态。
</aside>

<!-- v -->

### delayed：挡不住突然变大的那一步

![尖峰出现的那一步三种 scale 还原出的值](/img/in-post/fp8-training-operators-spike.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第三章第 1、2 节。前三步最大 2.0、2.5、1.6，scale = 448 ÷ 2.5 = 179.2；第 4 步来了 −3.0，被截成 −2.5。这一步结束后 3.0 进历史，下一步 scale 变成 149.33。数值用真实的 E4M3 舍入。好处是量化只读一遍。
</aside>

<!-- v -->

### 有记忆的麻烦：重计算要换回旧 scale

![重计算时换回与不换回 scale 的差别](/img/in-post/fp8-training-operators-recompute.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第四章。PyTorch 自带的 checkpoint 不知道要换，也不报错，要用 TE 的 `te.checkpoint`。另外三件：状态要进 checkpoint，丢了不报错，TE v2.22.0 默认不让读，要设 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`；多卡默认取全局最大；不能用 `torch.compile`。其余三种 recipe 没有这些事。
</aside>

<!-- v -->

### 每块一个 scale：小的数不再被大的数拖累

![一行 8 个数共用一个 scale 与每块一个 scale](/img/in-post/fp8-training-operators-block.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第五章第 2 节、第六章。只有同一个 scale 管的数差到 2.9 万倍以上时，分块才有用；平时四种做法误差都是 3.7% 左右。固定几列特别大时，每 32 个一块比每 128 个一块好。梯度：一个 scale 管整个张量只能用 E5M2，误差是 E4M3 的两倍；分块就能用 E4M3。
</aside>

<!-- v -->

### 自己写量化 kernel：读一遍还是两遍

![三种定 scale 的办法各启动几个 kernel、读几遍输入](/img/in-post/fp8-training-operators-read-passes.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第七章。三个 Triton kernel 用解释器跑过，没有在 GPU 上跑。Triton 3.9.0 的解释器转 FP8 时会丢进位，1000 个数里有 25 个因此不同，其余和参考实现完全相同。
</aside>

<!-- v -->

### 反向：只新量化梯度，再做两次矩阵乘

![一个 FP8 线性层前向和反向的五个量化点与三次矩阵乘](/img/in-post/fp8-training-operators-backward-points.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第八章第 1 节。x 和 w 前向时已经转成 FP8，存下来直接用，不留 float32 的那份。
</aside>

<!-- v -->

### 手算一次反向：乘完再除回两个 scale

![一个 1 × 3 输入、2 × 3 权重的 FP8 反向手算](/img/in-post/fp8-training-operators-backward-numbers.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第八章第 2 节。梯度 g 用 E5M2，scale = 57344 ÷ 0.5 = 114688。dx 的第一个数：57344 × 224 − 24576 × 112 = 10092544，除以 114688 × 1120，得 0.0786。验收不能用 `gradcheck`：FP8 的输出一级一级，要和 float32 的梯度、和参考实现各比一次（第十二章第 3 节）。
</aside>

<!-- v -->

### 反向按列读，要另一份布局

![按行分块、按列分块与方块包含的数](/img/in-post/fp8-training-operators-two-layouts.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第八章第 6、7 节。一起相加的数要用同一个 scale，所以块沿求和的方向切。1×128、1×32 要从高精度数据再量化一份；128×128 转置就行，这是权重默认用方块的原因。
</aside>

<!-- v -->

### 降到 4 位（NVFP4）：三次矩阵乘的输入各不相同

![NVFP4 线性层的三次矩阵乘各用什么输入](/img/in-post/low-precision-training-operators-nvfp4-matmuls.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第九章第 1 节。4 位只有 8 个绝对值：0、0.5、1、1.5、2、3、4、6；每 16 个数一个 scale。照搬 MXFP8 的做法训不稳（arXiv:2509.25149 附录 E.1：早期就发散），TE 的 `NVFP4BlockScaling` 默认多做三件事。没有跨步状态。
</aside>

<!-- v -->

### 权重按方块定 scale：前向、反向用同一份数

![4 × 4 权重按行、按列、整块定 scale 各得到什么](/img/in-post/low-precision-training-operators-nvfp4-weights.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第九章第 2 节。用 4 × 4 代替 16 × 16。按行、按列两份不一样，反向求的就是另一个函数的导数。代价：一个 scale 管 256 个数，离最大值太远的变成 0。
</aside>

<!-- v -->

### 梯度随机舍入：单次更不准，累加起来没有偏差

![就近舍入与随机舍入累加后的差别](/img/in-post/low-precision-training-operators-nvfp4-rounding.svg){: style="max-height: 450px"}

<aside class="notes" markdown="1">
原文第九章第 3 节。一个线性层的实验（CPU）：dw 的误差，就近一次 14.7%、平均 64 次还是 14.7%；随机一次 18.2%、平均 64 次 11.2%。用在激活或权重上会发散（论文附录 E.3）。
</aside>

<!-- v -->

### 随机 Hadamard 变换：不让一个大数压掉其余 15 个

![一个通道 16 个 token 直接量化与先做 Hadamard 变换再量化](/img/in-post/low-precision-training-operators-nvfp4-hadamard.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第九章第 4 节。只用在算权重梯度的两个输入上，g 和 x 乘同一个 H，矩阵乘时自己抵消，不用变换回来。总误差并没有变小（6.56 对 8.96），有没有用要看训练曲线：论文里验证 loss 变好。
</aside>

<!-- v -->

### NVFP4 值不值得换：先测一步的时间，再比 loss

| 看什么 | 已有的结果 |
|---|---|
| 精度 | 12B 模型、10 万亿 token：MMLU 76.57，FP8 是 77.36；GSM8K 92.27 对 89.08；代码两项低 2.5 到 3.2 个点 |
| 哪些层不换 | Nemotron 3 Super：最后 15% 的层、attention 投影、embedding、MTP 留在 BF16 |
| 速度 | Nemotron 3 Ultra 预训练：比 MXFP8 在 GB300 上低 2.0%，GB200 上低 8.3% |

<aside class="notes" markdown="1">
原文第九章第 5、6 节。精度出自 arXiv:2509.25149 表 2，分层出自 Nemotron 3 Super 技术报告表 3，速度出自 Megatron-Bridge issue #6352（单个报告，没有给出原因）。理论上 4 位的 Tensor Core 算力是 FP8 的 2 倍（GB200）或 3 倍（GB300）。
</aside>

<!-- v -->

### 什么时候选哪种

| 情形 | 选 |
|---|---|
| 数据中心的 Blackwell、Rubin（SM 10.x） | MXFP8，TE 的默认 |
| SM 10.0、10.3，MXFP8 已经训稳，还想更快 | 试 NVFP4，先测一步的时间 |
| SM ≥ 12.0 | current |
| H100，数据大小差很多，CUDA ≥ 12.9 | 按块 |
| 会突然出现很大的数，或要 `torch.compile` | 不选 delayed |
| 量化的读写是瓶颈，能接受有记忆的麻烦 | delayed |

<aside class="notes" markdown="1">
原文第十、十一章。H100 上不传 recipe，默认是 delayed。Megatron-LM 用 `--fp8-format` 打开、`--fp8-recipe` 选；用按块和 MXFP8 时要写 `--fp8-format e4m3`，写成 `hybrid` 梯度就成了 E5M2。只想换掉量化那一步，用 TE 的 `CustomRecipe` 给出自己的量化器（第十一章第 4 节，代码没有运行过）。哪种收敛更好要在自己的模型上比。
常见误区：「丢了 FP8 状态，加载会报错」；「换了 MXFP8 还要用 TE 的 checkpoint、关掉 torch.compile」（这些只为 delayed）。
</aside>

---

## 17 · 多实现的选择与回退

**沿一张表问下去，第一个说「能做」的就选中**

![同一个线性层在 H100 与 B200 上沿候选表的选择](/img/in-post/multiple-implementations-selection-and-fallback-same-layer-two-gpus.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /multiple-implementations-selection-and-fallback.html，第二章。Llama 3 8B 的 GPTQ 4 bit `qkv_proj`。拿五个问题去问每一套机制：候选在哪登记、谁说能不能做、取哪一个、都不行怎么办、怎样知道选了谁。
</aside>

<!-- v -->

### 绑了什么，决定什么时候选

![三类选择各在什么时候能定](/img/in-post/multiple-implementations-selection-and-fallback-when-decidable.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文第三章。选完要改写别的数据（重排权重、分配 KV cache）的只能做一次。MoE、LoRA 同时绑两样，拆成两次选。第 5 节的表列了 12 套机制。
</aside>

<!-- v -->

### 共用一份布局，就能随时换

![两个 kernel 读同一份 4 bit 权重](/img/in-post/multiple-implementations-selection-and-fallback-shared-layout.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文第三章第 1、2 节。看的是候选之间共不共用布局，不是这类算子有没有布局。同样的例子：`TritonOrDeepGemmExperts`（要把 `VLLM_USE_DEEP_GEMM_E8M0` 设成 0，默认固定用 DeepGEMM）、GDN 的 prefill 与 decode kernel。常见误区：「权重重排过，运行中就换不了实现」。
</aside>

<!-- v -->

### CUDA Graph：每步选，变成每种大小选一次

![不录与录 CUDA Graph 时各在什么时候选](/img/in-post/multiple-implementations-selection-and-fallback-capture-choice.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第三章第 4 节。所以每次调用的判断只能看形状和类型。采样在图外，照旧每步选。
</aside>

<!-- v -->

### 四个条件，没有一套全做到

![七套选择机制对照四个条件](/img/in-post/multiple-implementations-selection-and-fallback-four-conditions.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文第四章。启动时选的，结果都在默认日志的汇总表里，差在理由：attention 和 MoE 在 debug 日志里写了每个候选为什么被拒，线性层选成功时把理由丢了。做到最多的 vLLM IR 已弃用：四条只评做得好不好，不评这里该不该有一层；上游改成每家硬件一份模型代码（RFC #42770）。常见误区：「部署者可以给候选重新排序」；「满足的条件多，这个选择层就该留着」。
</aside>

<!-- v -->

### 选不到：三个问题走到底

1. 部署者点名要的？→ **报错**
2. 每次调用都可能发生？→ **悄悄换，记个数**
3. 有一定能成的兜底？→ 有就**换过去并告警**，没有就**报错并列出理由**

<aside class="notes" markdown="1">
原文第五章。例子依次是：CUDA 上的 `--attention-backend`；all-reduce，关掉 E8M0 后 MoE 的 DeepGEMM 与 Triton；NVFP4 的模拟实现；4 bit 线性层。反例：`--linear-backend` 指定的后端没有对应 kernel 时，只告警一次就换。
</aside>

<!-- v -->

### 兜底不免费

![原生 4 bit kernel 与解量化兜底的读写量](/img/in-post/multiple-implementations-selection-and-fallback-dequant-bytes.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
原文第五章第 4 节。按 H100 的 3.35 TB/s 估算。另一种代价：兜底越可靠，首选的坏了越没人发现。第六章自己写了一个选择层：候选返回「不能做的理由」，走到兜底就告警，点名的做不了就报错。
</aside>

<!-- v -->

### 算子拆多细，决定要选多少次

![原语、复合算子与整层算子](/img/in-post/multiple-implementations-selection-and-fallback-granularity.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文第七、八章。拆得细，换和退都容易；整层算子只在结构稳定、收益大时做，MoE 层的构造函数有 56 个参数。没写进选择层的选择会落在三处：模型代码、C++ 入口（`cutlass_scaled_mm` 按 GPU 版本和编译选项再选一次，日志看不到）、环境变量（`VLLM_ROCM_USE_AITER*` 有 18 个）。判断三问：不改代码能换吗、日志看得到吗、加实现要改调用方吗。
</aside>

---

## 18 · 算子的运行与排障

**先弄清实际跑的是谁，再查它算得对不对、快不快**

![两种运行方式各在什么时候选实现](/img/in-post/operator-runtime-and-troubleshooting-when-chosen.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
原文 /operator-runtime-and-troubleshooting.html，第二章。例子是 `self.input_layernorm(hidden_states)`。默认开编译，加 `--enforce-eager` 或 `-O0` 才不开；v0.35.0 在 CUDA 上有 44 个架构默认不编译。同一块 H100 上，不开编译跑手写的 CUDA kernel，开编译跑 Inductor 生成的 Triton kernel。随开关变的五个默认值：`custom_ops`、候选表、torch wrap、CUDA Graph、融合 pass。
</aside>

<!-- v -->

### 沿候选表问：不接就悄悄换下一个

![三次 RMSNorm 调用沿候选表各选到谁](/img/in-post/operator-runtime-and-troubleshooting-three-calls.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文第三章。四个选择点：`CustomOp` 构造时按平台选方法、批不变开关、候选表、PyTorch Dispatcher。候选表容易写错：写 `oink,native`，平台补上的 `vllm_c` 排在 native 后面被截掉，手写 kernel 再也用不上（第三章第 3 节）。
</aside>

<!-- v -->

### 编译器的两个相反要求

![三种登记方式在编译图里的节点](/img/in-post/operator-runtime-and-troubleshooting-node-kinds.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第四章。能看进去才能融合，能整体替换才能换成手写的融合 kernel；vLLM 用第二种，两样都行。编译时只有 Fake 张量，挑实现只能看形状和类型。选中谁、实现的源文件都算进编译缓存的目录名。融合 pass 补编译器做不到的三类：一边是手写 kernel、通信、KV cache；18 个 pass，普通单卡部署默认一个都不开（第五章）。
</aside>

<!-- v -->

### 手写 kernel 两头都融不了

![配置 ③ 在 Inductor 调度器里的节点与融合判定](/img/in-post/operator-implementation-routes-scheduler-extern.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第六章。四项代价：融合断开；要写 Fake 实现；会改写输入的算子忘了登记就多拷贝一份；换实现要重新编译。常见误区：「开编译时把手写 kernel 排到前面更快」。
</aside>

<!-- v -->

### CUDA Graph：三种用法

![三种 CUDA Graph 用法各回放哪些部分](/img/in-post/operator-runtime-and-troubleshooting-cudagraph-modes.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第七章。H100 默认 51 个档位，上限 512 个 token，50 个请求补到 56。图在编译之前就在 attention 处切开，所以 RoPE + 写 KV、attention + 量化默认融不了。手写 kernel 能被录制的三个条件：不把数读回 CPU；启动参数不变；第一次编译在录制之前做完。
</aside>

<!-- v -->

### 确认是谁：时间线最可靠

![三种情形在 profiler 时间线上的 kernel](/img/in-post/operator-runtime-and-troubleshooting-profiler-names.svg){: style="max-height: 360px"}

<aside class="notes" markdown="1">
原文第八章，第 2 节的表列了各类算子看哪条日志、读哪个对象。先看默认日志：模型加载完打一张汇总表，写着 attention、线性层、MoE 各选中了谁、是哪些层。再带 `VLLM_LOGGING_LEVEL=DEBUG` 重启一次，看没选上的理由，和不在表里的 RMSNorm。汇总表说的是构造时选了谁，这一步跑的是谁仍以时间线为准。
</aside>

<!-- v -->

### 数值不对：先看差多少，再一次改一样

![两种运行方式各自的隔离实验与每种结果指向哪里](/img/in-post/operator-runtime-and-troubleshooting-isolate.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文第九章第 3 节。允许差 = 0.001 + 0.016 × 参考值（bf16）；1.859375 与 1.8671875 只差 0.0078，不用修。从哪一步做起，看现在的运行方式。开着编译的：先只关 CUDA Graph（`-cc.cudagraph_mode=none`），再关编译；`--enforce-eager` 会同时换 `custom_ops` 和候选表，要把 `custom_ops` 写死成 `none`、`rms_norm` 与 `fused_add_rms_norm` 两张表写死成 `native`。本来不开编译的：只有实现可换，把两张表换成 `native`。常见误区：「换成参考实现就好了，说明原 kernel 算错」——换实现也会改变融合。
</aside>

<!-- v -->

### 四类症状

| 症状 | 先看什么 |
|---|---|
| 起不来 | 报错类型：安装包不匹配、签名不一样、名字没登记、写了两处 |
| 选错或悄悄回退 | 有没有开编译；候选表里有没有它；它接不接这组参数 |
| 数值不对 | 差多少；一次改一样的实验 |
| 变慢 | 回退成 8 个 kernel、融合没发生、每次启动都重编 |

<aside class="notes" markdown="1">
原文第九章。`--enforce-eager` 连预热一起关，头几个请求会特别慢，改用 `-cc.mode=none -cc.cudagraph_mode=none`。每次都重编，比较两个缓存目录里的 `cache_key_factors.json`。
完整案例（第九章第 5 节）：自己移植的模型权重留在 fp32，手写 kernel 不接，RMSNorm 每次都退到原语，每步从 65 个 kernel 变成 712 个。训练侧不报错但梯度错的几种在第 6 节。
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
《算子接入——把 kernel 接进 PyTorch 和 vLLM》第八章「别的算子多交什么」、《多实现的选择与回退》第三章的「各套机制一览」、《采样算子》第十章的对比表。RMSNorm 交的六样（契约、实现、选择、与编译器的接口、测试、交付）每个算子都要交。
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
另外几条：「要知道每层选了哪个 kernel，得先开 debug 日志」——线性层、attention、MoE 选中了谁在默认日志的汇总表里，debug 看的是没选上的理由；「数值不对，先切到 `--enforce-eager`」——它同时改了编译、CUDA Graph 和 RMSNorm 的实现，先只关 CUDA Graph；「`torch.optim.AdamW` 默认就是 fused」——默认是 foreach 或 for-loop；「`--enforce-eager` 只关编译」——连 CUDA Graph 和 JIT 预热一起关；「`torch.utils.checkpoint` 会恢复全部随机状态」——只恢复默认生成器。
</aside>

---

## 各篇必记的数字（一）

| 篇 | 数字或线索 | 篇 | 数字或线索 |
|---|---|---|---|
| 01 | 87 B → 7 B；挡住融合 11 B | 06 | 一块在一层里 256 KiB；六种物理布局 |
| 02 | bf16：atol 1e-3、rtol 1.6e-2；8 个 kernel 对 1 个 | 07 | 19 个配置字段；CUDA Graph 四个级别 |
| 03 | 六样；46 个 `CustomOp`；三种入口 | 08 | GDN 块长 64；先掩码再取指数 |
| 04 | 九张表 110 个条目；M = 8 时 15.07 → 3.92 µs | 09 | 36 层 GDN 状态 37.7 MiB；一页 576 个 token |
| 05 | 计算量 0.60%；每个槽位 80 MiB（rank 16） | | |

<aside class="notes" markdown="1">
各篇小结里的数字，对着 vLLM v0.35.0。02：bf16 在 1.86 附近允许上下各 3 格。04：`qkv_proj` 的 `qweight` 约 12.6 MB；W4A16 在 M 小于 164 时最快。05：Llama 3 8B 一层、rank 16；32 层每个槽位 80 MiB，`max_loras` 设成 8 是 640 MiB。06：`AttentionBackendEnum` 有 54 个名字。09：Qwen3-Next，一个 GDN 层的状态约等于一个 attention 层 536 个 token 的 KV。
</aside>

---

## 各篇必记的数字（二）

| 篇 | 数字或线索 | 篇 | 数字或线索 |
|---|---|---|---|
| 10 | 17 个 prepare/finalize 类；三个索引数组 | 15 | 状态 64.2 GB；80 B 对 28 B；Muon 5 × 3 次矩阵乘 |
| 11 | 369 个 JSON；14 项检查 | 16 | 0.0156 到 448，差 2.9 万倍；反向两次矩阵乘 |
| 12 | 每步 65 次；8 KiB 到 64 MiB；4 卡融合到 256 个 token | 17 | 五个问题、四个条件；兜底约 8.8 倍 |
| 13 | 不走融合的四个条件；拒绝采样四个 Triton kernel | 18 | 18 个 pass 类；51 档，上限 512；65 → 712 个 kernel |
| 14 | 672 / 448 / 224 MiB | | |

<aside class="notes" markdown="1">
训练侧对着 PyTorch v2.14.0、TE v2.22.0、Megatron-LM core_v0.21.0、torchtitan v0.5.0。11：FP8 分块在 H100 只开 TP 时是 `TritonExperts`。12：4 张卡时 64 个请求 decode，all-reduce 在编译时就并进了后面的 RMSNorm；8192 个 token 的 prefill 走 NCCL。15：fused 一步 384 次（CUDA 12 构建）或 55 次（CUDA 13 构建）kernel 启动，账面数字。16：delayed 的尖峰那一步 −3.0 被截成 −2.5。18：CUDA 上 44 个模型架构默认不开编译。
</aside>

---

## 回顾：读完能做的事

> 读者读完能够实现训练和推理引擎中的任何一类算子，包括低比特线性层算子，某个 attention 后端等。而且读者能够知道有哪些实现方式，知道什么时候该选择哪一种实现方式。

- 把一个手写 kernel 接进 PyTorch 和 vLLM，让它被选中、测得到
- 给 vLLM 加一种新的低比特线性层 kernel，或一个平台的 LoRA kernel
- 给一块新硬件写一个 attention 后端，或一种带递推状态的层
- 给 MoE 层加一种专家计算的实现，给 all-reduce 加一个候选
- 把推理用的算子改成能训练的，写一个带跨步状态的训练算子，接进训练框架
- 在一个算子的几种实现方式之间做选择，并说得出理由

<aside class="notes" markdown="1">
总纲「最终目标」。每一项对应的篇：03；04 与 05；06 到 09；10 到 12；14 到 16；01 与 17。各篇小结里的「落地顺序」就是这项任务的步骤，共同点是先用 PyTorch 在 CPU 上写出参考实现并对上，再写 kernel 和能力声明，最后在真实模型上确认选中的是它。出了问题按《算子的运行与排障》的顺序查：先确认实际跑的是哪个实现。
</aside>

---

## 下一步

- **往上**：《算子工程：从一个 kernel 到算子库生态》——几百个算子怎样分层、放在哪个库、怎样保持数值一致和性能不退
- **往下**：[《GPU Kernel 工程》](/gpu-kernel-engineering.html)——kernel 的内层循环：GEMM、Tensor Core、FlashAttention、量化与融合
- **前置**：[《PyTorch 深度实践》](/deep-dive-into-pytorch.html)——Dispatcher、自定义算子、autograd
- **往旁**：[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)——一个请求怎样穿过 vLLM，KV cache 与调度
- [《系列总结与通关自测》](/operator-development-series-recap-and-self-test.html)

<aside class="notes" markdown="1">
本系列在 AI-Infra 学习地图计算栈的「框架与算子库」，排在《GPU Kernel 工程》和《大模型推理系统揭秘》之后；《算子工程》以本系列为前置。配套练习在 `ai-learning-labs` 仓库的 `operator-development/` 下，各篇一个目录，只依赖 PyTorch，在笔记本的 CPU 上就能跑；04 到 16 的 `triton_*.py` 另要 Triton 3.8，没有显卡时设 `TRITON_INTERPRET=1` 用解释器在 CPU 上跑。例外是接进框架的四个脚本：`vllm_w4a16_kernel.py`、`vllm_lab_attention.py`、`titan_adamw.py`、`te_custom_recipe.py` 要显卡和对应的框架。
</aside>
