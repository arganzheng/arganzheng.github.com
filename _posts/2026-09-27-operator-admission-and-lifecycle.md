---
layout: post
series: operator-engineering
title: "算子工程（10）：算子的准入与生命周期"
subtitle: "Operator Admission and Lifecycle: From Proposal to Default Path to Deletion"
tags: [Operator, Kernel, PyTorch, vLLM, Architecture, AI-Infra]
catalog: true
---

> **更新 @2026-12-25**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）；讲迁移、弃用和删除的例子保留事件当时的版本，在各处标明。

算子要过的关口，前面各讲过一道：《算子开发》的[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)里注册时的 schema 比对、[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)里的候选顺序，本系列[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)里的容忍度，[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)里的基准，[《依赖、构建与交付》](/dependencies-build-and-delivery.html)里的构建。这一篇把它们按时间串起来：一个算子怎样进入一个框架，怎样成为默认，怎样被取代，最后怎样被删掉。

例子是 vLLM 里的 `fused_add_rms_norm_static_fp8_quant`：一个 CUDA kernel，把 Llama 解码层里的「加残差 → RMSNorm → 量化成 [FP8](# "tip: 8 位浮点数。这里是 float8_e4m3fn：1 位符号、4 位指数、3 位尾数，H100 的张量核心能直接用它做矩阵乘。")」三步合成一次显存读写。它的 schema 是这样的：

```text title="csrc/torch_bindings.cpp 里 _C::fused_add_rms_norm_static_fp8_quant 的 schema（vLLM v0.35.0）"
fused_add_rms_norm_static_fp8_quant(Tensor! result, Tensor input,
    Tensor! residual, Tensor weight, Tensor scale, float epsilon) -> ()
```

它 2024-11-08 随 PR #9138 进入 vLLM，同一个 PR 还带来了一个编译 pass，把模型里「`fused_add_rms_norm` 之后接一个 FP8 量化」的两步替换成这一个 kernel。到 v0.35.0，它还在仓库里，可在 H100 的默认配置下已经不会被调用：vLLM 的融合文档写着，在 NVIDIA 的卡上，Inductor 自己生成的融合 kernel 比它快。本文的核心问题是：

> **一个新模型带来一个新算子（比如把加残差、RMSNorm、FP8 量化合成一步的融合算子），从 Day-0 跑通到进入稳定集合，要依次满足哪些条件？[^q0] 一个已经不在默认路径上的实现，什么时候可以删、删的时候要动哪些东西？[^q1]**

> **一个算子在框架里的一生是一条状态链：提议、实验、默认、弃用、删除。每进一个状态都有关口，每个状态都在仓库里留下文件、测试和配置；下线就是把这些东西按引用关系倒着拆掉。**

## 一、总览

本文按**一个算子的生命周期**组织。第二章先把五个状态和各自的关口画成一张图，放上贯穿全文的例子；第三到五章讲进入：第三、四章分 vLLM 和 PyTorch 两边，因为一个是引擎内部接口、一个是几百万用户依赖的公共接口，准入的轻重完全不同，第五章讲合入时由谁批准；第六章讲从实验到默认；第七、八章讲退出：先弃用，再删除。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一个算子从进入到删除经过的状态与关口
flowchart TB
    C2["<b>五个状态与关口（第二章）</b><br/>• 提议、实验、默认、弃用、删除<br/>• 贯穿例子的时间线"]
    subgraph GI["进入（第三到五章）"]
        direction TB
        C3["<b>进入 vLLM（第三章）</b><br/>• 三种接法：CustomOp、层里的条件函数、融合 pass<br/>• 一个新 kernel 交了什么：#69135<br/>• 基准不是关口<br/>• 最常被打回的问题"]
        C4["<b>进入 PyTorch（第四章）</b><br/>• 一条 native_functions.yaml 条目牵动的文件<br/>• core 标签与稳定算子集<br/>• 只加实现：torch._native 覆盖"]
        C5["<b>评审与签字（第五章）</b><br/>• CODEOWNERS 与 merge_rules<br/>• 正确性由测试签，性能靠人<br/>• #69135 由谁批准"]
        C3 -- "合入要有人批准" --> C5
        C4 -- "合入要有人批准" --> C5
    end
    C6["<b>从实验到默认（第六章）</b><br/>• 注册了但默认不选的实现<br/>• 确认实验实现真的被用上<br/>• 默认写在哪几个地方"]
    subgraph GO["退出（第七、八章）"]
        direction TB
        C7["<b>弃用（第七章）</b><br/>• vLLM 的三段式弃用政策<br/>• gptq_marlin_24：两个版本后删除<br/>• PyTorch 的兼容性检查与 allowlist<br/>• torch.cholesky：警告里写好迁移<br/>• vLLM IR：开关先打警告，代码按引用链迁走"]
        C8["<b>删除（第八章）</b><br/>• PagedAttention：沿引用链拆<br/>• gptq_marlin_24：准入与删除的文件对照<br/>• named tensor：公共接口的删除<br/>• 贯穿例子什么时候能删"]
        C7 -- "没有调用者之后" --> C8
    end
    C2 -- "进入引擎内部接口" --> C3
    C2 -- "进入框架公共接口" --> C4
    C5 -- "合入后先是实验" --> C6
    C6 -- "被更好的实现取代" --> C7
    classDef map fill:#f5f5f5,stroke:#616161
    classDef inn fill:#fff3e0,stroke:#b45309
    classDef mid fill:#e8f5e9,stroke:#2e7d32
    classDef out fill:#fde7e9,stroke:#c62828
    class C2 map
    class C3,C4,C5 inn
    class C6 mid
    class C7,C8 out
```

**说明**：

- **五个状态与关口**：提议、实验、默认、弃用、删除，每个状态的关口和产物，以及贯穿例子的时间线；后面每章展开其中一段（[第二章](#二五个状态与关口)）。
- **进入 ① vLLM**：引擎内部接口：新 kernel 接进来的三种接法，一个真实的 PR（#69135）交了哪些文件、测试怎样写，准入时最常被打回的问题（[第三章](#三进入-vllm三种接法与一个新-kernel-要交的东西)）。
- **进入 ② PyTorch**：公共接口：一条 `native_functions.yaml` 条目牵动的文件，core 标签与稳定算子集（[第四章](#四进入-pytorch一条-native_functionsyaml-条目)）。
- **进入 ③ 评审与签字**：谁批准合入：`CODEOWNERS` 与 `merge_rules`，正确性由测试签，性能靠人；#69135 实际由谁批准（[第五章](#五评审与签字)）。
- **从实验到默认**：注册了不等于被选中，进默认要另外的证据（[第六章](#六从实验到默认)）。
- **退出 ① 弃用**：用户能看到的开关先移出默认，再按版本逐步删掉；量化方案 `gptq_marlin_24` 和 `torch.cholesky` 两次走完的弃用，以及 vLLM IR 这次还在进行的弃用（[第七章](#七弃用先移出默认再按版本删开关)）。
- **退出 ② 删除**：内部的 kernel 在没有调用者之后沿引用链倒着拆，一次删掉；`gptq_marlin_24` 准入与删除改动的文件逐项对照（[第八章](#八删除沿引用链倒着拆)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 五个状态与关口 | 状态链与每个状态的产物<br/>五个状态的真实例子<br/>两个项目的「稳定集合」<br/>贯穿例子的时间线 |
| 三 | 进入 vLLM | 三种接法<br/>一个新 kernel 交了什么（#69135）<br/>C++ kernel 的要求<br/>基准为什么不是关口<br/>#9138 交了什么<br/>最常被打回的问题 |
| 四 | 进入 PyTorch | 一个新 ATen 算子牵动的文件<br/>core 标签<br/>`torch._native` 覆盖 |
| 五 | 评审与签字 | vLLM 的 CODEOWNERS<br/>PyTorch 的 merge_rules<br/>对照三条组织边界<br/>#69135 的签字 |
| 六 | 从实验到默认 | 注册了但默认不选<br/>确认实验实现被用上<br/>默认由平台和优化级别给出<br/>贯穿例子的启用条件 |
| 七 | 弃用 | vLLM 的弃用政策与一次改名<br/>gptq_marlin_24 的弃用<br/>PyTorch 的兼容性检查与 allowlist<br/>torch.cholesky 的弃用与删除<br/>vLLM IR 的弃用 |
| 八 | 删除 | PagedAttention<br/>gptq_marlin_24 的文件对照<br/>named tensor<br/>贯穿例子什么时候能删<br/>练习 |
| 九 | 本文小结 |  |
| 十 | 自测 | 8 道题 |

Table: 本文的章节安排

## 二、五个状态与关口

### 1. 状态链

一个算子（或者一个算子的某个实现）在框架里依次经过五个状态：

![一个 vLLM 算子的五个状态：关口与产物（v0.35.0）](/img/in-post/operator-admission-and-lifecycle-states.svg)

**说明**：

- **提议**：新模型在模型代码里用 PyTorch 原语先跑通。这一版不快，但它定义了数值上什么算对，后面变成参考实现（[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)讲过为什么第一个实现应该是它）；
- **实验**：写好的 kernel 注册进来、过了测试，但默认不走它，只有部署者显式打开（`custom_ops` 里加一项、设一个环境变量）才会用上；
- **默认**：层里的条件满足就走它，或者平台分支、平台默认表选中它，或者某个优化级别把它的编译 pass 默认打开。部署者什么都不配就用它；
- **弃用**：有了更好的实现，它被移出默认条件。它对用户可见的开关（环境变量、命令行参数）按版本逐步关掉；
- **删除**：包里没有调用者之后，kernel、schema、注册、Python 包装、构建条目一起删掉，测试和基准改指向替代实现；
- 左侧的虚线：一个实现可以一直停在实验，最后没进默认就删掉；
- 实验和默认可以在同一个 PR 里一起过：第三章的 #69135 合入那天就是默认，条件满足的批次直接走新 kernel，不满足的走原来那条。

**关口越往后越少自动化**：实验这一关几乎全是自动的（kernel 测试、接线测试、`opcheck`），进默认要看基准、要人批准，弃用和删除则主要靠政策文档和人的判断。

五个状态在 vLLM v0.35.0 里都能找到真实的成员，本文后面会逐个讲到：

| 状态 | 例子 | 怎样判断它在这个状态 | 本文哪里讲 |
|---|---|---|---|
| 提议 | 新模型里用 PyTorch 原语写的归一化、激活（`CustomOp` 的 `forward_native` 就是这样来的） | 只在模型文件里，没有 schema | 第三章第 1 节 |
| 实验 | `rms_norm` 的 `oink` 实现 | 已注册；默认不选，要设 `VLLM_USE_OINK_OPS=1` | 第六章第 1 节 |
| 默认 | `gdn_prefill_conv` | 层里的条件函数为真就走它，不用配置 | 第三章第 2 节 |
| 弃用 | 量化方案 `fbgemm_fp8` | 在 `DEPRECATED_QUANTIZATION_METHODS` 里，不加 `--allow-deprecated-quantization` 就报错 | 第七章第 3 节 |
| 删除 | 量化方案 `gptq_marlin_24` 和它的 CUDA kernel | v0.16.0 起仓库里没有了 | 第七章第 3 节、第八章第 2 节 |

Table: 五个状态在 vLLM v0.35.0 里的例子

**说明**：

- 状态属于「一个实现」，不属于「一个算子」：同一个 `rms_norm`，PyTorch 原语的实现是兜底，vLLM 自己的 CUDA kernel 在不开编译时是默认，`oink` 停在实验；
- 弃用和删除的例子都是量化方案：量化方案由部署者写在命令行上（`--quantization`），或者从模型的 `config.json` 自动识别，部署者看得见、选得到，属于弃用政策要保护的东西；单个 kernel 部署者选不到，删除时不走弃用流水线（第七章第 1 节）。一个量化方案背后通常是一族专用 kernel，**方案退场，kernel 跟着退场**。

### 2. 两个项目的「稳定集合」

「进入稳定集合」在两个项目里指的东西不一样：

| | PyTorch v2.14.0 | vLLM v0.35.0 |
|---|---|---|
| 稳定集合是什么 | `native_functions.yaml` 里带 `core` 标签的算子（core ATen 算子集） | 不配置就会走到的那组 kernel：层里的条件函数、`CustomOp` 的平台分支、平台默认表、各优化级别默认打开的编译 pass |
| 多大 | 2585 个条目里 193 个带 `core`，去掉重载是 164 个算子 | 没有一份清单：`csrc/torch_bindings.cpp` 里有 137 条 schema，哪些会走到取决于模型、平台和配置 |
| 对谁承诺 | 编译器后端、`torch.export` 的使用者：这组算子的 schema 不做不兼容的改动 | 部署者：不配置就得到的那组 kernel |
| 违反时谁发现 | CI 里的兼容性检查脚本，core 算子不能豁免 | 测试与人工评审；没有专门的检查 |

Table: 两个项目里「稳定集合」的含义

**PyTorch 的稳定集合是一份接口承诺，vLLM 的是一个默认值**：前者的成员一旦进去，schema 只能做兼容的修改；后者换一个默认 kernel 只要改一个条件或一行配置。这个差别决定了后面每一章两边的轻重。

### 3. 贯穿例子：`fused_add_rms_norm_static_fp8_quant`

| 时间 | 事件 | 所处状态 |
|---|---|---|
| 2024-11-08 | PR #9138「Fuse RMSNorm with quant」合入：CUDA kernel、schema、编译 pass、测试，共 17 个文件 | 实验 |
| 2024-12-13 | PR #10906 加上动态 per-token FP8 的同类融合 | 实验，同一族多了成员 |
| 2026-03-06 | vLLM 加入 `docs/design/fusions.md`，写明「在 NVIDIA 上 Inductor 生成的融合 kernel 比我们的 CUDA kernel 快，所以这个融合只在 `rms_norm` 或 `quant_fp8` 用自定义 kernel 时打开」 | 默认路径之外，按条件启用 |
| 2026-12-08 | v0.35.0：kernel 在 `csrc/layernorm_quant_kernels.cu`，pass 在 `vllm/compilation/passes/fusion/rms_quant_fusion.py`，启用条件是 `enable_norm_fusion` | 同上，还有调用者，不能删 |

Table: fused_add_rms_norm_static_fp8_quant 的时间线

这个例子走过了进入和被取代，还没有走到删除。删除这一段用另一个真实的例子：vLLM 最早的 CUDA PagedAttention kernel，2023-03-01 进入，2026-07-02 删除（第八章）。

## 三、进入 vLLM：三种接法与一个新 kernel 要交的东西

> **一个新 kernel 合入之前，哪些检查会自动执行，哪一项要靠人？[^q2]**

### 1. 三种接法

kernel 写好、注册成 `torch.ops._C.<名字>` 之后，还要有人调用它。vLLM v0.35.0 里有三种接法，区别在于「走不走新 kernel」由谁判断：

| 接法 | 谁来判断走不走 | 不走时用什么 | 例子 |
|---|---|---|---|
| `CustomOp` 的平台分支 | 启动时按平台和 `custom_ops` 配置选一个 `forward_*` 方法 | `forward_native`：PyTorch 原语 | `quant_fp8`（`QuantFP8`） |
| 层里的条件函数 | 每次前向时看张量和批次 | 原来那条 kernel 链 | `gdn_prefill_conv`（#69135） |
| 编译 pass | 编译时在图上匹配一段算子，整段换掉 | 图保持原样，由 Inductor 融合 | `fused_add_rms_norm_static_fp8_quant`（贯穿例子） |

Table: 新 kernel 接进 vLLM 的三种接法（v0.35.0）

**`CustomOp` 的例子**：`QuantFP8` 把一个张量量化成 FP8。它按平台写了几个 `forward_*`，挑出其中的骨架：

```python title="vllm/model_executor/layers/quantization/input_quant_fp8.py：QuantFP8 的骨架（v0.35.0，节选）"
# !ref cop-reg
@CustomOp.register("quant_fp8")
class QuantFP8(CustomOp):
    # !ref cop-native
    def forward_native(self, x, scale=None, scale_ub=None, use_triton=False):
        ...
        out = (
            x.to(torch.float32)
            * group_broadcast(scale.to(torch.float32), x.shape[-2:]).reciprocal()
        )
        out = out.clamp(_FP8_MIN, _FP8_MAX).to(_FP8_DTYPE)
        ...
        return out, scale

    # !ref cop-cuda
    def forward_cuda(self, x, scale=None, scale_ub=None, use_triton=False):
        ...
        return ops.scaled_fp8_quant(x, scale, ...)

    # !ref cop-hip
    def forward_hip(self, x, scale=None, scale_ub=None, use_triton=False):
        ...
        if use_aiter_per_tensor_quant:
            return rocm_aiter_ops.per_tensor_quant(x, _FP8_DTYPE, scale)
        ...
        return QuantFP8.forward_cuda(self, x, scale, scale_ub)
```

节选省略了类型注解和各分支的其余条件。基类在构造时选定一个方法，之后每次调用都走它：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：CustomOp 构造时怎样选定 forward 方法（vLLM v0.35.0）
flowchart TB
    N["<b>构造 QuantFP8(...)</b><br/>• CustomOp.__init__ 调 dispatch_forward"]
    E{"quant_fp8 打开了吗"}
    NAT["<b>forward_native</b><br/>• PyTorch 原语<br/>• 编译时由 Inductor 融合"]
    PL{"当前平台"}
    CU["<b>forward_cuda</b><br/>• vLLM 的 CUDA kernel"]
    HI["<b>forward_hip</b><br/>• AITER 能接就用 AITER<br/>• 否则转到 forward_cuda"]
    OT["<b>forward_xpu、forward_cpu、forward_oot</b><br/>• 没有重写就是 forward_native"]
    N --> E
    E -- "没有：custom_ops 为 none 且没写 +quant_fp8" --> NAT
    E -- "打开了" --> PL
    PL -- "CUDA" --> CU
    PL -- "ROCm" --> HI
    PL -- "其他" --> OT
```

**说明**：

- [注册名](#cop-reg)就是部署者能写的开关名：`--compilation-config.custom_ops '["none", "+quant_fp8"]'` 只打开它一个；
- [`forward_native`](#cop-native) 是参考实现：它用 PyTorch 原语写出语义，也是没打开时的兜底；
- 用 Inductor 编译时 `custom_ops` 默认是 `none`，全部走 `forward_native`，交给编译器融合；不编译时默认是 `all`，按平台走手写 kernel；
- [`forward_cuda`](#cop-cuda) 和 [`forward_hip`](#cop-hip) 的签名与 `forward_native` 相同，但没有机器检查这一点：基类不比对签名，写错了要到调用时才报错；
- v0.35.0 里用 `@CustomOp.register` 注册的名字有 44 个。写法的细节见[《无状态小算子——RMSNorm、激活与 RoPE》的「为什么要有 CustomOp」一节](/stateless-operators-rmsnorm-activation-and-rope.html#1-为什么要有-customop)。

**怎样选接法**：各平台有自己的 kernel、语义又是一个完整的算子，用 `CustomOp`；新 kernel 只覆盖一部分输入（某个数据类型、某种批次），用层里的条件函数；要融合的几步分散在不同的层里，用编译 pass。

### 2. 一个新 kernel 交了什么：#69135

例子是 [PR #69135](https://github.com/vllm-project/vllm/pull/69135)「Fuse the prefill causal conv1d + post-conv prep into one CUDA kernel」，2026-11-25 合入，随 v0.35.0 发布。它服务于 [GDN](# "tip: Gated DeltaNet，门控增量网络，一种线性注意力：用固定大小的状态代替随长度增长的 KV cache。Qwen3-Next、Qwen3.5 的大部分层用它。") 层的 prefill。这一层在算注意力之前要做两步：

1. 每个通道沿 token 方向做一次宽 4 的因果卷积，再过 SiLU；
2. 把结果切成 q、k、v，对 q、k 做 L2 归一化，再算出门控用的 g、β。

原来这是两个 kernel，第一个把整份卷积输出写进显存，第二个再读回来。#69135 把它们合成一个：

![合并前后的 GDN 预填充卷积：一个通道的数值与两种数据流](/img/in-post/operator-admission-and-lifecycle-gdn-prefill-conv.svg)

**说明**：

- 上半是一个通道的手算：token 0 的输出用到卷积状态里的 1、2、0 和自己的 3，$$0.5\times1+0\times2+1\times0+1\times3=3.5$$，过 SiLU（$$x\cdot\mathrm{sigmoid}(x)$$）得 3.40；
- 新的卷积状态就是最后 3 个输入。它只拷贝、不计算，这一点后面决定了测试的写法；
- 下半的红框是省掉的那一次写加一次读。

**这个 PR 改了 8 个文件**（新增 943 行、删除 35 行）。它们正好是一条从层到 kernel 的调用链，加上测试：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：PR #69135 的 8 个文件连成的调用链（vLLM）
flowchart TB
    L["<b>① 层：gdn/qwen_gdn_linear_attn.py</b><br/>• 批次里只有 prefill、条件函数为真：走新 kernel<br/>• 否则：走原来的两个 kernel"]
    W["<b>② 条件函数与封装：ops/gdn_prefill_conv.py（新文件）</b><br/>• gdn_prefill_conv_supported：能不能接这组张量<br/>• gdn_prefill_conv：分配 q、k、v、g、β 再调用"]
    C["<b>③ Python 包装：vllm/_custom_ops.py</b><br/>• 转调 torch.ops._C.gdn_prefill_conv"]
    B["<b>④ schema 与注册：csrc/torch_bindings.cpp</b><br/>• ops.def：schema 字符串<br/>• ops.impl：CUDA 实现"]
    K["<b>⑤⑥ 声明与 kernel</b><br/>• csrc/ops.h<br/>• csrc/mamba/gdn_prefill_conv.cu（新文件，410 行）"]
    M["<b>⑦ 构建：CMakeLists.txt</b><br/>• 源文件条目，只在 CUDA 下编译<br/>• 给这个文件多加一份 sm_103a 的代码"]
    T["<b>⑧ 测试：tests/kernels/mamba/test_gdn_fused_mtp.py</b><br/>• kernel 与原来那条链比对<br/>• 层里新旧两条路比对"]
    L --> W --> C --> B --> K
    M -- "编译" --> K
    T -- "直接调用" --> W
    T -- "经层调用" --> L
    classDef prod fill:#fff3e0,stroke:#b45309
    classDef test fill:#e3f2fd,stroke:#1565c0
    class L,W,C,B,K,M prod
    class T test
```

**条件函数**把 kernel 覆盖的范围写成一串判断：

```python title="vllm/model_executor/layers/mamba/ops/gdn_prefill_conv.py：gdn_prefill_conv_supported（v0.35.0，节选）"
def gdn_prefill_conv_supported(x, weight, conv_states, head_k_dim, head_v_dim) -> bool:
    return (
        current_platform.is_cuda()
        # older precompiled extensions may lack the op
        # !ref gpc-has
        and hasattr(torch.ops._C, "gdn_prefill_conv")
        and x.is_cuda
        ...
        # !ref gpc-dtype
        and x.dtype == torch.bfloat16
        ...
        # !ref gpc-head
        and head_k_dim == head_v_dim == 128
        ...
        # !ref gpc-align
        and x.data_ptr() % 8 == 0  # vectorized 8B loads
    )
```

节选省略了类型注解和其余的形状、步长判断。

**说明**：

- [`hasattr`](#gpc-has) 应付的是开发环境：Python 代码更新了，预编译的 `.so` 还是旧的，里面没有这个算子。没有这一行，旧 `.so` 上每次 prefill 都会抛 `AttributeError`；
- [bf16](#gpc-dtype)、[头维度 128](#gpc-head)、[8 字节对齐](#gpc-align)是 kernel 的写法带来的限制。`.cu` 里用 `STD_TORCH_CHECK` 又查了一遍同样的条件：**Python 一侧判断是为了回退，C++ 一侧判断是为了不读错内存**；
- 层里还有两个条件不看张量：批次里没有 decode 行、卷积没有 bias 且激活是 SiLU；
- 算子名没有出现在任何部署者能写的开关里。条件满足就走，所以它**一合入就是默认**。

**测试分两层**：

| 测试 | 比的是什么 | 容忍度 |
|---|---|---|
| `test_gdn_prefill_conv_kernel_matches_stock` | 新 kernel 与原来的两个 kernel，4 组序列长度 | q、k：`atol=0.0125`<br/>v：`atol=0.032`<br/>g、β：`atol=1e-5, rtol=1e-4`<br/>卷积状态：0 |
| `test_fused_prefill_conv_matches_stock` | 整个层走新旧两条路的输出和状态 | 输出：`2e-2`<br/>卷积状态：0<br/>SSM 状态：`5e-3` |

Table: PR #69135 的两层测试（q、k、v 的 rtol 都是 2⁻⁷）

```python title="tests/kernels/mamba/test_gdn_fused_mtp.py：确认真的走到新 kernel（v0.35.0，节选）"
if fused:
    # The gate must really pass, or the comparison below is vacuous.
    # !ref gpc-gate +2
    assert gdn_prefill_conv_supported(
        mixed_qkv, conv_weights, kv_conv_state, K, V
    )
else:
    # A zero bias is exact and fails the fused gate: stock path.
    # !ref gpc-bias +2
    layer.conv1d.bias = torch.zeros(
        CONV_DIM, dtype=torch.bfloat16, device=device
    )
```

**说明**：

- **容忍度按每个输出是怎么算出来的定**。卷积状态只是拷贝，要求逐位相同；q、k 归一化过，数值小，误差也小；v 没有归一化，放得宽一些。每一档旁边的注释都写了实测的最大误差（q、k 是 5.9e-3，v 是 6.3e-2）；
- [先断言条件函数为真](#gpc-gate)：如果测试造的张量恰好不满足条件，两边都走原来那条链，比对必然通过，什么也没测到；
- [给卷积加一个全零的 bias](#gpc-bias)，数值不变，条件却不满足，于是同一个层能强制走旧路。

这些测试在 CI 里由「Mamba Kernels」步骤执行：

```yaml title=".buildkite/test_areas/kernels.yaml：Mamba Kernels 步骤（v0.35.0，节选）"
- label: ":nvidia: (H200 MIG 35GB) Mamba Kernels"
  device: h200_35gb
  key: kernels-mamba-test
  source_file_dependencies:
  - csrc/mamba/
  - tests/kernels/mamba
  - vllm/model_executor/layers/mamba/gdn
  - vllm/model_executor/layers/mamba/ops
  ...
  commands:
    - pytest -v -s tests/kernels/mamba
```

**说明**：

- `source_file_dependencies` 决定这个步骤在哪些文件改动时运行。#69135 的 kernel、封装和层都在列表里；如果把 kernel 直接放在 `csrc/` 下，这一步就不会因为它触发；
- 这一步跑在 H200（compute capability 9.0）上。kernel 里有一段只给 sm_103a（B300、GB300）编译的写法，这一步跑不到，靠作者在 GB300 上跑同一份测试、把「28 passed」写进 PR 描述；
- PR 的新提交不会自动启动 [CI](# "tip: Continuous Integration，持续集成：每次提交自动构建、跑测试。")：要由有写权限的人或受信任的贡献者评论 `/ci run`，PR 获批或打上 `ready` 标签后作者自己才能触发。

### 3. C++ kernel 的要求

不管用哪种接法，C++ / CUDA kernel 都要注册到 PyTorch。`docs/contributing/README.md` 的「Adding or Changing Kernels」一节对它提了五条要求，都是关于注册的：

1. 每个自定义 kernel 要有 schema 和一个或多个实现，注册到 PyTorch，按 PyTorch 的自定义算子指南写；
2. 返回张量的自定义算子要有 meta 函数（即 Fake 实现），而且要在 Python 里注册，这样动态维度能自动处理；
3. 用 `torch.library.opcheck()` 测试注册和 meta 函数，例子在 `tests/kernels`；
4. 改了已有算子的 C++ 签名，schema 要同步改；
5. 需要新的自定义类型时，按 PT2 的自定义类文档来。

对照 #69135：它的 schema 返回 `()`，五个输出都由 Python 分配好再传进去原地写，所以不需要第 2 条的 meta 函数；第 3 条它没有做，测试里没有 `opcheck`。**文档的要求不等于 CI 的强制**：没有一个元测试会列出「哪些算子还没过 `opcheck`」，要靠评审的人发现。

同一份文档还规定了两件和准入有关的事：PR 标题要带分类前缀，改 kernel 的用 `[Kernel]`，硬件相关的用 `[Hardware][厂商名]`；改动超过 500 行（不算 kernel、数据、配置和测试）的架构性修改要先开一个 [RFC](# "tip: Request for Comments，征求意见稿。vLLM 里是一个 GitHub issue，讨论技术设计和理由。") issue，否则会被打上 `rfc-required` 标签、可能不予评审。**kernel 本身的行数不算在 500 行里**：一个几千行的新 kernel 可以不开 RFC，一个改调度逻辑的 600 行 PR 要开。

### 4. 基准为什么不是关口

合入一个融合 kernel 的理由是它更快。#69135 把证据写在 PR 描述里，在 GB300 上量了两层。先是单独量这一个算子：

| token 数 | 原来两个 kernel | 新 kernel | 加速 |
|---:|---:|---:|---:|
| 64 | 9.9 µs | 8.2 µs | 1.21× |
| 1024 | 31.1 µs | 16.4 µs | 1.89× |
| 4096 | 108.2 µs | 49.0 µs | 2.21× |
| 16384 | 412.3 µs | 135.8 µs | 3.04× |
| 32768 | 823.0 µs | 257.2 µs | 3.20× |

Table: PR #69135 描述里的算子计时（GB300，节选）

再是端到端（Qwen3.8-Flash-Next-FP8，单卡）：

- 输入 16K、输出 1 个 token：输入吞吐从 48.9k 到 49.9k tok/s，**+2.0%**；
- 输入 4K、输出 512：平均 TPOT 16.23 ms 到 16.22 ms，没有变化。

**说明**：

- **算子快 3 倍，端到端快 2%**。手算核对：每层省 $$412.3-135.8=276.5$$ µs，36 个 GDN 层一共 $$36\times276.5\approx10$$ ms；描述里实测每步从 335 ms 到 328 ms，省了 6.6 ms，是估计值的三分之二；
- 第二种负载没有变化，因为大多数步里都有 decode 行，条件不满足，走的还是原来那条链。**评估一个带条件的 kernel，要先看真实负载里有多少步满足条件**；
- 计时脚本贴在 PR 描述的折叠块里，没有进仓库。以后有人改慢了这个 kernel，没有东西会报警。

仓库里也有基准脚本：`benchmarks/kernels/` 下有 96 个文件，但 `.buildkite` 里没有一个步骤引用它们。**正确性由 CI 自动签字，性能要靠作者自己在目标卡上跑、把结果贴进 PR**。这个缺口为什么危险、怎样补，是[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)的内容。

### 5. 贯穿例子：#9138 交了什么

`fused_add_rms_norm_static_fp8_quant` 用的是第三种接法：编译 pass。PR #9138 改了 17 个文件（新增 1335 行、删除 368 行），按上面的关口归类：

| 关口 | #9138 里的文件 | 今天的对应位置（v0.35.0） |
|---|---|---|
| kernel 与 schema | `csrc/layernorm_quant_kernels.cu`（新文件）、`csrc/torch_bindings.cpp`、`csrc/ops.h`、`CMakeLists.txt` | 同样的四个文件 |
| 接进图里的方式 | `vllm/compilation/fusion.py`（新文件，291 行的融合 pass） | `vllm/compilation/passes/fusion/rms_quant_fusion.py` 的 `RMSNormQuantFusionPass` |
| kernel 正确性测试 | `tests/kernels/test_layernorm.py` 加 74 行 | `tests/kernels/core/test_layernorm.py` 的 `test_fused_rms_norm_quant` |
| 融合是否发生 | `tests/compile/test_fusion.py`（新文件） | `tests/compile/passes/test_fusion.py`（CI 里随 `compile/passes` 一起跑）；端到端的「Fusion E2E Quick」步骤 |
| 开关 | `vllm/compilation/config.py` 的 `enable_fusion` | `PassConfig.fuse_norm_quant` |

Table: PR #9138 的文件按关口归类

**说明**：

- 这个 PR 一次带进了实验状态需要的全部东西：kernel、schema、接进图的 pass、两类测试和一个开关；
- 它没有带参考实现。融合 pass 匹配的「RMSNorm 后接量化」这段原语组合，就是它的语义定义：今天 `rms_quant_fusion.py` 的 `pattern` 函数里写的是 `fused_add_rms_norm` 加量化，`replacement` 里写的是这个 kernel，两者在同一个文件里并排；
- 中间搬过家：kernel 随[《依赖、构建与交付》](/dependencies-build-and-delivery.html)讲的 stable ABI 迁移搬进过 `csrc/libtorch_stable/`，迁移做完又搬回 `csrc/`；pass 搬进了 `passes/fusion/`。**一个算子在生命周期里会被搬家很多次，每次搬家都是一次没有功能变化、但所有引用都要跟着改的提交。**

表里是 #9138 当年交的东西。两年后，v0.35.0 里引用这个 kernel 的地方比当年多，它们连成这样一张图：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：fused_add_rms_norm_static_fp8_quant 在 vLLM v0.35.0 里的引用链
flowchart TB
    CFG["<b>开关 PassConfig.fuse_norm_quant</b><br/>• vllm/config/vllm.py：O1–O3 取 enable_norm_fusion<br/>• PostGradPassManager.configure 见它为真才加 pass"]
    PASS["<b>融合 pass：rms_quant_fusion.py</b><br/>• FUSED_OPS 字典按 FusedRMSQuantKey 查算子<br/>• FusedAddRMSNormStaticQuantPattern 的 replacement"]
    FIX["<b>去函数化：fix_functionalization.py</b><br/>• 按算子名认出 auto_functionalized 节点<br/>• 换回原地写 result、residual 的调用"]
    OP["<b>算子 _C::fused_add_rms_norm_static_fp8_quant</b><br/>• schema：torch_bindings.cpp 的 ops.def<br/>• CUDA 实现：同一文件的 ops.impl"]
    K["<b>kernel 与构建</b><br/>• csrc/ops.h 的声明<br/>• layernorm_quant_kernels.cu<br/>• CMakeLists.txt 的 VLLM_STABLE_EXT_SRC"]
    T["<b>按名字调用的测试与基准</b><br/>• tests/kernels/core/test_layernorm.py<br/>• tests/compile/passes/test_functionalization.py<br/>• tests/v1/determinism 下 1 个<br/>• benchmarks/kernels/benchmark_fused_collective.py"]
    T2["<b>经 FUSED_OPS 间接引用的测试</b><br/>• tests/compile/passes/test_fusion.py"]
    CFG -- "为真时加入" --> PASS
    PASS -- "replacement 调用" --> OP
    FIX -- "按名字匹配" --> OP
    OP -- "实现" --> K
    T -- "直接调用" --> OP
    T2 -- "取 FUSED_OPS" --> PASS
    classDef prod fill:#fff3e0,stroke:#b45309
    classDef test fill:#e3f2fd,stroke:#1565c0
    class CFG,PASS,FIX,OP,K prod
    class T,T2 test
```

**说明**：

- 橙色是生产代码，蓝色是测试和基准。#9138 交的五样东西都在橙色这条链上，**多出来的 `fix_functionalization.py` 是第二个生产调用者**：融合 pass 把 kernel 换进图时包了一层 `auto_functionalized`（函数式的外壳，原地修改先写进副本），这个 pass 再按算子名把它拆回原地调用，省掉 `result`、`residual` 两份拷贝；
- 在 v0.35.0 上 `git grep -l fused_add_rms_norm_static_fp8_quant` 列出 9 个文件，图里有 3 处搜不到：`CMakeLists.txt` 只写了 `.cu` 的路径，`test_fusion.py` 通过 `FUSED_OPS` 字典拿算子，开关所在的 `vllm/config/vllm.py` 只认 `enable_norm_fusion`。**删除时要顺着这张图找，不能只信按名字搜的结果**，`gptq_marlin_24` 的删除就漏过 9 个文件（第八章第 2 节）；
- 开关是唯一指向 pass 的生产入口：它为假时 pass 不加入，kernel 只剩测试和基准在调用。这正是 PagedAttention 被删前七个月的状态（第八章第 1 节）。

### 6. 准入时最常被打回的问题

一个算子 PR 从打开到合入，会被机器人、CI 和评审者拦下好几次。按出现的先后，v0.35.0 里能在仓库配置和源码里查到的拦截点有这些：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 vLLM 算子 PR 从打开到合入依次经过的拦截点
flowchart TB
    P["<b>打开 PR</b><br/>• 标题带 [Kernel] 等前缀<br/>• 描述填 Purpose、Test Plan、Test Result"]
    D["<b>① DCO 检查</b><br/>• 每个提交都有 Signed-off-by"]
    L["<b>② pre-commit</b><br/>• 格式、lint、类型检查"]
    C["<b>③ 触发 CI</b><br/>• 有人评论 /ci run<br/>• 分支不能落后 main"]
    T["<b>④ 构建与 kernel 测试</b><br/>• 与参考实现比对、接线测试、opcheck"]
    R["<b>⑤ 评审</b><br/>• 没有 action-required、rfc-required"]
    M["<b>合入</b>"]
    F["<b>修改后推新提交</b><br/>• DCO 与 pre-commit 自动重跑<br/>• CI 要再评论一次 /ci run"]
    P --> D
    D -- "通过" --> L
    L -- "通过" --> C
    C --> T
    T -- "通过" --> R
    R -- "批准" --> M
    D -- "失败" --> F
    L -- "失败" --> F
    T -- "失败" --> F
    R -- "要求修改" --> F
    F -- "从头再过一遍" --> D
```

| 症状 | 怎么定位 | 怎么修 |
|---|---|---|
| PR 的检查列表里 DCO 失败，mergify 留言「the DCO check has failed」 | 看哪个提交缺 `Signed-off-by:` 行（`git log --format='%h %(trailers:key=Signed-off-by)'`） | 新提交用 `git commit -s`；已有的提交用 `git rebase --signoff <基准>` 补上再强推 |
| pre-commit 失败，mergify 留言让你运行 `pre-commit run --all-files` | 本地执行这条命令，看哪个 hook 报错或改了文件 | 提交 hook 改出来的格式修改；CI 用的是 `--hook-stage manual`，mypy 这类手动阶段的 hook 用 `pre-commit run --hook-stage manual mypy` 在本地复现 |
| pre-commit 的前置检查失败：「each PR must have the 'verified', 'ready', or 'ready-run-all-tests' label…」 | 作者在 vLLM 合入的 PR 少于 4 个，PR 上也没有这几个标签 | 不是代码问题，等维护者打标签 |
| 推了新提交，CI 一直不动 | 贡献文档：新提交不会自动启动 CI | 请有写权限的人或受信任的贡献者评论 `/ci run`；PR 获批或有 `ready` 标签后，作者自己可以评论 `/ci run` 或 `/ci retry` |
| 评论了 `/ci run`，机器人把 `main` 合进了你的分支，或者说合不了 | 跑 CI 前分支要包含目标分支的全部提交 | 合成功的先 `git pull` 再推新提交；有冲突的自己 merge 或 rebase 后再评论一次 |
| `AttributeError`：`torch.ops._C` 里没有新算子 | 本地的 `.so` 是改 C++ 之前编的 | 重新编译（贡献文档推荐增量构建）；接线处用 `hasattr` 判断，旧 `.so` 上回退 |
| kernel 测试失败，报超出容忍度 | 失败的数据类型和形状；用同一组输入单独比较两个实现的最大误差 | 先查 kernel（累加类型、`epsilon` 的位置）；确认是舍入顺序造成的，才放宽，并在旁边写上实测的最大误差 |
| 测试通过，可新 kernel 根本没被调用 | 在测试里断言条件函数为真 | 调整测试造的张量，让它满足条件 |
| `opcheck` 报 schema 与实现不一致 | 看哪个参数被改写却没标 `!`，或者 Fake 实现的形状不对 | 改 schema 字符串，或者改 Python 里的 Fake 实现 |
| PR 被打上 `rfc-required` | 除去 kernel、数据、配置、测试后改动超过 500 行 | 先开一个 RFC issue 讨论设计，或者拆小 PR |
| PR 被打上 `action-required` | 评审者要求修改 | 改完回复每条评论，再请评审者复审 |

Table: vLLM 算子 PR 常见的拦截点（v0.35.0）

**说明**：

- 前五行和算子无关，但最常见：它们都由 `.github/mergify.yml`、`.github/workflows/pre-commit.yml` 和贡献文档定义，第一次给 vLLM 提 PR 的人几乎都会碰到；
- 中间四行是写 kernel 时会碰到的。**最常见的错误是放宽容忍度来让测试通过**：超出往往说明 kernel 的累加类型或公式有错，应该先查 kernel；
- 最后两行是人的判断，没有机器检查。`rfc-required` 不看 kernel 本身的行数，所以一个上千行的新 kernel 不需要 RFC，改调度逻辑的 600 行却需要。

## 四、进入 PyTorch：一条 native_functions.yaml 条目

> **为什么 core ATen 算子不能靠 allowlist 绕过兼容性检查？[^q3]**

PyTorch 的 [ATen](# "tip: A Tensor Library，PyTorch 的 C++ 张量算子库。torch.add、torch.mm 这类调用最终都落到 ATen 的算子上。") 算子是公共接口：`torch.*`、`Tensor.*` 的 Python 绑定、C++ 的 `at::` 函数、编译器的分解表、`torch.export` 导出的图都直接引用它。所以加一个 ATen 算子要同时改很多地方。

### 1. 一个新 ATen 算子牵动的文件

`aten/src/ATen/native/README.md` 写明：每个 native 函数都要在 `native_functions.yaml` 里有一条，最少是 `func`（schema）加 `dispatch`（各设备的实现）；如果前向实现不能自动求导（用了 `data_ptr()`，或者 CPU、CUDA 分开写），还要在 `tools/autograd/derivatives.yaml` 里写求导公式。这只是起点。看一个真实的例子：2025-07-22 合入的 PR #153666「Fused RMSNorm implementation」，它给 CUDA 加了 `_fused_rms_norm` 和对应的反向，改了 21 个文件：

| 文件 | 加了什么 | 不加会怎样 |
|---|---|---|
| `aten/src/ATen/native/native_functions.yaml` | 新 schema；`dispatch` 里加 `CUDA: _fused_rms_norm_cuda` 和 `CompositeImplicitAutograd: rms_norm_composite`；新增 `_fused_rms_norm_backward` 条目 | 代码生成里没有这个算子 |
| `aten/src/ATen/native/cuda/layer_norm_kernel.cu` 等 | CUDA 前向与反向 kernel | — |
| `tools/autograd/derivatives.yaml` | 前向的求导公式，以及前向模式自动微分（`result0`、`result1` 的 JVP） | 带 `requires_grad` 调用时反向报错 |
| `torch/csrc/autograd/FunctionsManual.cpp` | 求导公式里用到的手写函数 | 同上 |
| `torch/_decomp/decompositions.py`、`torch/_decomp/__init__.py` | 反向 `_fused_rms_norm_backward` 用 core 算子写的分解，并加进 `core_aten_decompositions` | 导出的图里留着一个非 core 算子，编译器后端不认识 |
| `test/expect/HasDecompTest.test_has_decomposition.expect` | 从「没有分解的算子」清单里删掉 `aten::_fused_rms_norm`：前向有了 `CompositeImplicitAutograd` 实现，追踪时直接展开成别的算子，不再算缺分解 | `test_has_decomposition` 失败 |
| `test/test_decomp.py` | 分解与真实实现的比对 | — |
| `test/forward_backward_compatibility/check_forward_backward_compatibility.py` | allowlist 里加一条 `aten::_fused_rms_norm`，有效期到 2025-12-30 | CI 的兼容性检查失败（下一节） |
| `torch/csrc/inductor/aoti_torch/generated/c_shim_*.h` | 四个设备的 C shim 声明（CUDA、CPU、XPU 新增，MPS 那一条随 schema 改写） | 它在 `torchgen/aoti/fallback_ops.py` 的清单里，schema 一变，生成的头文件就和仓库里的不同，构建时 torchgen 抛 `RuntimeError`，报 [AOTInductor](# "tip: Ahead-Of-Time Inductor，把 torch.export 导出的模型预先编译成 .so；生成的代码通过 C shim 调用 ATen 算子。") 的 ABI 不兼容 |
| `torch/overrides.py` | `torch._fused_rms_norm` 的测试用覆盖签名 | `test_overrides.py` 生成测试时报「not tested for `__torch_function__` support」 |
| `aten/src/ATen/functorch/BatchRulesDecompositions.cpp` | vmap 的批处理规则 | `vmap` 下不能用 |
| `torch/distributed/tensor/_ops/_math_ops.py` 与测试 | DTensor 的分片规则 | 分布式张量上不能用 |

Table: PR #153666 为一个新 ATen 算子改的主要文件（PyTorch，2025-07-22）

**说明**：

- **一个 ATen 算子要同时对接求导、分解、vmap、DTensor、AOTInductor 五套机制**，每一套都有自己的登记处，大部分有一个「清单必须与实际一致」的测试兜底（expect 文件、`test_overrides`、生成的 C shim）；
- 这个 PR 在合入前被回滚过两次（2025-07-01 合入当天回滚，07-18 再合入、07-21 再回滚），第三次才留下来。公共接口的准入成本，一部分就体现在这种来回上；
- 算子名字以下划线开头，表示它不是给用户直接调用的：用户调用的是 `torch.nn.functional.rms_norm`，它在满足条件时转到 `_fused_rms_norm`。可它仍然是一个 ATen 算子，兼容性检查照样覆盖它。

表里的文件分成两类：一类由 torchgen 从 `native_functions.yaml` 生成，一类要按算子名手写登记。漏改哪一处、由哪道检查拦下，按 #153666 画出来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：从一条 native_functions.yaml 条目出发：生成的、手写的，以及拦下漏改的检查（PR #153666）
flowchart TB
    Y["<b>native_functions.yaml 的 _fused_rms_norm 条目</b><br/>• func：新 schema，返回两个张量<br/>• dispatch：CUDA、CompositeImplicitAutograd 两个键"]
    G["<b>torchgen 生成，不手写</b><br/>• at::_fused_rms_norm 与 torch._fused_rms_norm 的绑定<br/>• 各分发键上的注册<br/>• c_shim_*.h 的声明（算子在 fallback_ops.py 里）"]
    H["<b>按算子名手写登记</b><br/>• 求导：derivatives.yaml、FunctionsManual.cpp<br/>• 分解：_decomp 里的 _fused_rms_norm_backward<br/>• vmap：BatchRulesDecompositions.cpp<br/>• DTensor：_ops/_math_ops.py<br/>• __torch_function__：overrides.py"]
    C1["<b>生成物与仓库对比</b><br/>• 生成的 c_shim 头文件和提交的不同<br/>• 构建时 torchgen 抛 RuntimeError"]
    C2["<b>清单与实际一致的测试</b><br/>• test_has_decomposition 对 expect 文件<br/>• test_overrides 查 overrides.py<br/>• test_decomp 比对分解与真实实现"]
    C3["<b>兼容性检查</b><br/>• 旧 schema 在新版本里找不到兼容的<br/>• 要在 allowlist 加一条，到 2025-12-30"]
    Y -- "构建时生成" --> G
    Y -- "同名登记" --> H
    Y -- "schema 改了" --> C3
    G -- "没重新生成头文件" --> C1
    H -- "漏登记或清单没更新" --> C2
    classDef src fill:#f5f5f5,stroke:#616161
    classDef gen fill:#e8f5e9,stroke:#2e7d32
    classDef hand fill:#fff3e0,stroke:#b45309
    classDef chk fill:#fde7e9,stroke:#c62828
    class Y src
    class G gen
    class H hand
    class C1,C2,C3 chk
```

**说明**：

- 绿色的生成物不会漏：改了 yaml 重新构建就有。唯一要手动做的是 c_shim：头文件提交在仓库里，torchgen 每次构建都重新生成一份去比，不同就失败，要运行 `python torchgen/gen.py --update-aoti-c-shim` 再提交。**这道检查把 AOTInductor 的 ABI 变化变成 diff 里看得见的一行**，#153666 的 MPS 头文件就是这样改的；
- 橙色的五处登记各属一套机制，算子名是唯一的连接。分解和 `overrides.py` 各有一个对清单的测试兜底；求导、vmap、DTensor 三处没有这种测试，漏了只在某个测试正好在那套机制下调用它时才暴露；
- 红色的兼容性检查看的是 schema 本身，与改了哪些文件无关。#153666 把一个已有算子的参数和返回值都改了，所以必须加 allowlist 条目（第七章第 4 节）。

测试方面，PyTorch 用 OpInfo 做统一的算子测试数据库：`torch/testing/_internal/common_methods_invocations.py` 里每个算子一条 `OpInfo`，写明参考实现、支持的数据类型、输入样本生成函数，`test/test_ops.py` 等测试按这个数据库对所有算子跑同一组检查（与参考实现比对、各种变体一致、梯度检查等）。`rms_norm` 的条目在 v2.14.0 里是这样：

```python title="torch/testing/_internal/common_methods_invocations.py：rms_norm 的 OpInfo（PyTorch v2.14.0）"
OpInfo('nn.functional.rms_norm',
       aten_name='rms_norm',
       aliases=('rms_norm',),
       ref=reference_rms_norm,
       dtypes=floating_and_complex_types_and(torch.half, torch.bfloat16),
       supports_out=False,
       supports_forward_ad=True,
       supports_fwgrad_bwgrad=True,
       sample_inputs_func=sample_inputs_rms_norm,
       error_inputs_func=error_inputs_rms_norm,),
```

它的角色和 #69135 的 kernel 测试相同：`ref` 是参考语义，`sample_inputs_func` 造输入，容忍度按数据类型由测试框架统一给。区别在于 OpInfo 测的是一个**公共函数**的全部契约（是否支持 `out=`、前向模式求导、二阶导），而且所有算子共用一套检查；vLLM 的 kernel 测试由每个作者自己写，只测推理要用的前向。

自定义算子（不进 `native_functions.yaml`，用 `torch.library` 或 `TORCH_LIBRARY` 在框架外注册的）用 `torch.library.opcheck` 测。它默认跑四项：`test_schema`（schema 声明的修改与实现一致）、`test_autograd_registration`（求导注册在正确的分发键上）、`test_faketensor`（Fake 实现推出的形状、步长、数据类型与真实输出一致）、`test_aot_dispatch_dynamic`（eager 与 `torch.compile` 结果一致）。vLLM 的贡献文档要求每个 kernel 都过它，就是在借 PyTorch 的这道关。

### 2. core 标签：稳定算子集

`native_functions.yaml` 里每个条目可以带 `tags`，可用的标签定义在 `tags.yaml`。`core` 的说明是：

```yaml title="aten/src/ATen/native/tags.yaml：core 标签（PyTorch v2.14.0，节选）"
# NOTE [Core ATen Ops]
- tag: core
  desc: |
          Core aten ops is a subset of aten ops that remains after
          aten-to-aten decomposition and functionalization pass. Core aten
          ops are fully functional and adhere to single static assignment
          (SSA): this implies there will be no `inplace` or `_out` variants
          in this opset. This opset is designed to serve as the functional
          IR to interface with compiler backends.
          ...
          Core aten ops is also effectively the opset produced by
          torchdynamo.export(aten_graph=True), and thus can be used as an
          opset for export purpose.
```

节选省略了中间一句与 primTorch 的比较；原文每行更长，这里为了排版重新折行（YAML 的 `|` 块里折行会改变换行位置，不改变文字）。

**说明**：

- core 算子是**分解之后剩下的那一层**：其他 ATen 算子都能分解成它们；它们是纯函数式的，满足 [SSA](# "tip: Single Static Assignment，静态单赋值：每个值只被赋值一次。对算子集来说，意味着没有原地修改（add_）和写入已有张量（add.out）的变体。")，没有原地修改和 `out=` 变体；
- 它是给编译器后端和 `torch.export` 用的接口。一个新的硬件后端只要实现这一组算子，就能跑任何能导出的模型；
- v2.14.0 的 `native_functions.yaml` 有 2585 个条目，193 个带 `core`，去掉重载后是 164 个不同的算子。归一化里带 `core` 的是 `native_layer_norm`、`native_group_norm`、`_native_batch_norm_legit` 一族；**`_fused_rms_norm` 不带 `core`**，它在 `core_aten_decompositions` 里，导出时被分解成 core 算子。

所以一个新算子进 PyTorch，默认是进入「普通 ATen 算子」，不是进入 core。进 core 意味着所有编译器后端都要实现它，这比加一个算子贵得多，`tags.yaml` 在 `CODEOWNERS` 里单独指定了一位维护人。`test/test_decomp.py` 的 `test_aten_core_operators` 还有一道检查：一个分解如果不在 core 分解表里，它分解的对象就被视为 core 算子，清单写在 `HasDecompTest.test_aten_core_operators.expect` 里，改动要更新这个文件，评审的人在 diff 里看得到。

### 3. 只加实现、不改契约：`torch._native`

上面讲的是加一个新算子。给**已有**的 ATen 算子加一个新实现，PyTorch v2.14.0 有一条轻得多的路：`torch/_native/`。它的 README 规定每个覆盖由两个函数组成，`cond` 判断这次调用能不能用，`impl` 是实现，签名都与 ATen 算子相同；`cond` 返回假时自动落回原来的 ATen kernel。`_fused_rms_norm` 在 v2.14.0 就有一个这样的覆盖，实现来自一份内置的 quack（基于 [CuTe DSL](# "tip: NVIDIA CUTLASS 的 Python 领域专用语言，用 Python 写 GPU kernel、即时编译。") 的 kernel 库）：

```python title="torch/_native/ops/norm/rmsnorm_impl.py：_fused_rms_norm 的覆盖（PyTorch v2.14.0，节选）"
def _fused_rms_norm_cond(input, normalized_shape, weight, eps) -> bool:
    # !ref native-cond +3
    if not _is_supported(input):
        return False
    if not _shape_is_valid(input, normalized_shape, weight):
        return False
    if weight is not None and (
        weight.dtype != input.dtype or weight.device != input.device
    ):
        return False
    if input.numel() == 0:
        return False
    ...
    return True


def register_rmsnorm_overrides() -> None:
    # !ref native-reg +6
    cu.register_op_override(
        "aten",
        "_fused_rms_norm",
        "CUDA",
        cond=_fused_rms_norm_cond,
        impl=_fused_rms_norm_impl,
    )
```

节选省略了类型注解、`cond` 里关于共享内存与对齐的几项检查，以及反向 `_fused_rms_norm_backward` 的同样一对函数。

**说明**：

- [`_is_supported`](#native-cond) 要求 CUDA（不是 ROCm）、fp16 / bf16 / fp32、compute capability 主版本为 9 或 10（Hopper、Blackwell）；
- [注册](#native-reg)挂在 `aten::_fused_rms_norm` 的 CUDA 分发键上，schema 不变，兼容性检查与它无关；
- 它的准入关口是测试：README 要求每个覆盖在 `common_methods_invocations.py` 的 `dsl_ops_by_dsl` 里加一条 OpInfo，再并入 `op_db`，由 `test_ops.py`、`test_torchinductor_opinfo.py` 等跑。`rms_norm` 的 cutedsl 变体就是这样一条，样本形状专门挑在覆盖能接的范围里；
- 它有一个全局开关：环境变量 `TORCH_DISABLE_NATIVE_JIT=1` 关掉所有这类覆盖。

这套机制和 vLLM 层里的条件函数是同一个思路：按参数判断能不能用，不能用就回退。区别是它挂在分发键上，调用方不用改。**PyTorch 把「加一个新算子」和「给已有算子加一个实现」分成了两条准入路径**：前者动公共契约，要过上一节的全部文件；后者只动实现，过 OpInfo 测试即可。

## 五、评审与签字

自动检查管的是「对不对」，合不合入还要有人批准。两个项目都用一个文件把仓库路径映射到负责的人。

### 1. vLLM：`.github/CODEOWNERS`

`CODEOWNERS` 是 GitHub 的约定文件：一行一个路径模式，后面跟负责人，PR 改到这个路径时，GitHub 自动请这些人评审。vLLM v0.35.0 的文件开头写着「这个列表覆盖需要仔细评审的核心组件」，和算子相关的条目（人数是这一行列出的账号数）：

| 路径 | 负责人数 | 一个算子的哪部分落在这里 |
|---|---:|---|
| `/vllm/model_executor/layers/mamba` | 3 | 一类层：GDN、Mamba 的接线与封装 |
| `/vllm/model_executor/layers/fused_moe` | 5 | 一类层：MoE 的 kernel 选择 |
| `/tests/kernels` | 6 | kernel 测试 |
| `/vllm/compilation` | 4 | 融合 pass、IR lowering |
| `/vllm/model_executor/custom_op.py` | 1 | `CustomOp` 的选择机制 |
| `/vllm/model_executor/layers/quantization` | 6 | 量化层与它们的 kernel 选择 |
| `/vllm/config` | 8 | `KernelConfig`、`PassConfig` 等全部配置 |
| `/CMakeLists.txt`、`/cmake` | 3 | 构建 |
| `/csrc/rocm` | 3 | ROCm 专用 kernel |
| `/csrc/cpu` | 1 | CPU 专用 kernel |

Table: vLLM v0.35.0 CODEOWNERS 里与算子相关的条目

**说明**：

- 文件里没有 `/csrc` 的总条目，也没有 `/vllm/platforms/cuda.py`、`/vllm/_custom_ops.py`。**CUDA kernel 的源码、schema 和 CUDA 平台的默认值都没有指定的负责人**，任何有写权限的维护者都可以批准；
- 有负责人的是「层」：谁负责这类层，谁就决定新 kernel 能不能接进来。这和[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)里的结论一致：契约由框架一方持有，实现可以来自很多人；
- 配置（`/vllm/config`）的人最多，文件里的注释是「VllmConfig 的任何改动都可能对用户有很大影响」。一个算子进默认，改的恰恰是配置或平台文件。

### 2. PyTorch：`CODEOWNERS` 加 `merge_rules.yaml`

PyTorch 的 `CODEOWNERS` 也只覆盖一部分路径。和算子准入直接相关的是：`tags.yaml` 一人、兼容性检查脚本一人、`tools/autograd/` 两人、`torch/_native/` 两人、`common_methods_invocations.py` 一人；`native_functions.yaml` 那一行在文件里是注释掉的。

真正决定能否合入的是 `.github/merge_rules.yaml`，合并机器人按它判断。v2.14.0 有 33 条规则，每条列出路径模式、有权批准的人和必须通过的 CI 检查；**一条规则要覆盖 PR 改动的全部文件**，并且有该规则名单里的人批准，PR 才能按这条规则合入。`native_functions.yaml` 只出现在 MPS 一条规则的模式里，它覆盖的其余文件都是 MPS 专用的；像 #153666 这样同时改 CUDA kernel、`derivatives.yaml`、分解表和测试的 PR，没有专门规则能覆盖全部文件，只能落到模式为 `'*'` 的三条规则上：Metamates（67 人）、Core Reviewers（14 人）、Core Maintainers（9 人）。**改公共契约的 PR 由核心维护者签字，只改某个后端文件的 PR 由那个后端的维护者签字**。

合并机器人（`.github/scripts/trymerge.py` 的 `find_matching_merge_rule`）按 `merge_rules.yaml` 里的顺序逐条试规则，第一条全部满足的就是合入依据。#153666 的提交记录写着由 ngimel、albanD 批准；用它的 21 个文件和这两个批准者，按 v2.14.0 的 `merge_rules.yaml` 重放一遍：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：合并机器人为 PR #153666 找合入规则（按 v2.14.0 的 merge_rules.yaml 重放）
flowchart TB
    S["<b>PR 的输入</b><br/>• 改动的 21 个文件<br/>• 批准者 ngimel、albanD"]
    R["<b>每条规则依次判断三项</b><br/>1. 模式覆盖全部改动文件<br/>2. 名单里有至少一个批准者<br/>3. 必需的检查都已通过<br/>• 任一项不满足，换下一条"]
    N1["<b>第 1–30 条：第 1 项不满足</b><br/>• 覆盖最多的是 PrimTorch、MPS、Distributed，各 2 个<br/>• MPS 只覆盖 native_functions.yaml 与 RMSNorm.mm"]
    N2["<b>第 31 条 Metamates：第 2 项不满足</b><br/>• 模式 '*' 覆盖全部 21 个<br/>• 67 人名单里没有这两位"]
    OK["<b>第 32 条 Core Reviewers：三项都满足</b><br/>• ngimel 在 14 人名单里<br/>• 必需检查：EasyCLA、Lint、pull"]
    S --> R
    R -- "按规则顺序试" --> N1
    N1 -- "换下一条" --> N2
    N2 -- "换下一条" --> OK
    classDef fail fill:#fde7e9,stroke:#c62828
    classDef pass fill:#e8f5e9,stroke:#2e7d32
    class N1,N2 fail
    class OK pass
```

**说明**：

- **覆盖是对每个文件逐个判断的**，所以专门规则只适合只改某个后端的 PR。MPS 规则覆盖了 `native_functions.yaml`，可 #153666 的 21 个文件里只有 2 个落在它的模式里，剩下的 CUDA kernel、`derivatives.yaml`、分解和测试只有 `'*'` 规则能接；
- 模式是 glob 写法，`*` 不跨 `/`，`**` 跨。规则串成正则后用 `re.match` 只从开头匹配、不要求匹配到结尾，所以单独一个 `'*'` 能匹配任何路径；
- 批准的人对不对，也要看覆盖：albanD 在第 30 条 Accelerator / PrivateUse1 的名单里，可这条一个文件都没覆盖，他的批准只在 `'*'` 规则里算数。全部规则都不满足时，机器人报离通过最近的那条的原因：文件没覆盖全是「Not all files match rule …」，覆盖了但没人批准是「Approvers from one of the following sets are needed」，后者的优先级更高。

### 3. 对照三条组织边界

《算子库的分层与归属》把算子相关的团队之间画了三条边界。准入流程里每条边界的签字方式是：

| 边界 | 交付物 | vLLM 里由谁签 | PyTorch 里由谁签 |
|---|---|---|---|
| 算法团队 → 框架 / 引擎团队 | 模型代码里的原语组合 | 模型文件的评审者 | — |
| 框架 / 引擎团队 ↔ kernel 团队 | 参考实现、容忍度、测试；基准 | 正确性：`tests/kernels/` 的自动测试；性能：PR 里贴的手工基准，评审者判断 | 正确性：OpInfo、分解、`opcheck`；性能：没有算子级的合入门槛 |
| 框架 ↔ 硬件厂商 | 各平台的 `forward_*`、平台默认值 | ROCm、XPU、CPU、TPU 的文件各有负责人；CUDA 平台文件没有 | `merge_rules.yaml` 里各后端（MPS、ROCm、XPU 等）的规则 |

Table: 三条组织边界在准入流程里的签字方式

**正确性的签字已经交给了机器，性能的签字还在人手里。** 这是两个项目共同的现状。

### 4. 一次合入的签字：#69135

第三章第 2 节的 PR #69135 改了 8 个文件，按合入前一刻的 `CODEOWNERS` 逐个文件对路径（GitHub 的规则是同一个文件命中多行时以最后一行为准）：

| 文件 | 命中的 `CODEOWNERS` 行 | 负责人 |
|---|---|---|
| `gdn/qwen_gdn_linear_attn.py` | 这个文件自己的一行 | tdoublep、ZJY0516、vadiklyutiy |
| `mamba/ops/gdn_prefill_conv.py` | `/vllm/model_executor/layers/mamba` | tdoublep、tomeras91、ZJY0516 |
| `CMakeLists.txt` | `/CMakeLists.txt` | tlrmchlsmth、LucasWilkinson、Harry-Chen |
| `test_gdn_fused_mtp.py` | `/tests/kernels` | mgoin 等 6 人 |
| `gdn_prefill_conv.cu`、`ops.h`、`torch_bindings.cpp`、`_custom_ops.py` | 没有命中任何一行 | — |

Table: PR #69135 的 8 个文件命中的 CODEOWNERS 条目

这个 PR 从打开到合入的过程（时间为 UTC，取自 GitHub 的记录）：

```mermaid
%% 图：PR #69135 从打开到合入的过程（2026-11，UTC）
sequenceDiagram
    participant A as 作者 gau-nernst
    participant G as GitHub 与机器人
    participant Z as ZJY0516（mamba 层负责人）
    participant C as Buildkite CI
    A->>G: 11-21 13:28 打开 PR
    G->>G: 自动请 12 位负责人评审
    G->>A: 11-24 00:33 有合并冲突，打上 needs-rebase
    A->>G: 11-24 01:07 rebase 后强推，标签自动去掉
    A->>C: 11-24 03:13 评论 /ci run
    Z->>G: 11-24 03:15 APPROVED
    A->>C: 11-24 05:41 /ci retry，重跑 6 个失败步骤
    A->>C: 11-24 06:42 再次 /ci run，07:41 /ci retry
    A->>G: 11-25 03:32 作者自己点合入
```

**说明**：

- 自动请了 12 个人，批准的只有一个：ZJY0516。他是两个 Python 文件的负责人，也就是「新 kernel 接进哪一层、什么条件下走它」的负责人；
- 410 行的 CUDA kernel 和它的 schema 没有任何指定负责人。**kernel 写得对不对，靠的是测试和 PR 描述里的数据**，评审签的主要是接线；
- 从打开到合入不到四天，中间一次冲突、两次完整 CI、两次重试。

## 六、从实验到默认

> **Inductor 生成的融合 kernel 已经比手写的快，`fused_add_rms_norm_static_fp8_quant` 为什么还没删？[^q4]**

### 1. 注册了但默认不选

`oink` 是 `rms_norm` 的一个实现，来自一个外部插件，2026-02-24 以「opt-in」的方式进入 vLLM（PR #31828，标题是「Add opt-in SM100 Oink RMSNorm custom-op path」），到 v0.35.0 一直停在实验状态：

- 它登记在 `vllm/kernels/oink_ops.py`，`supported` 要求 compute capability ≥ 10.0 且外部插件注册了 `oink::` 下的算子；
- 默认不选它。要用它，部署者设环境变量 `VLLM_USE_OINK_OPS=1`；
- 设了之后，`vllm/platforms/cuda.py` 把它放到 `rms_norm` 候选列表的最前面。这张列表属于 vLLM IR，正在弃用（第七章第 6 节），但 v0.35.0 里 `rms_norm` 还是靠它选实现。

试用一个实验状态的实现，要确认它真的被用上了。**例子**：部署者在 H100 上开编译（默认 O2）启动服务，设了 `VLLM_USE_OINK_OPS=1`。候选列表要经过两步才变成运行时真正使用的列表：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：VLLM_USE_OINK_OPS=1 在 H100 与 B200 上变成运行时的实现列表
flowchart TB
    U["<b>部署者设 VLLM_USE_OINK_OPS=1</b>"]
    P["<b>CUDA 平台给出候选列表</b><br/>• 开编译时原本是 [native]<br/>• 前面加上 oink：[oink, native]<br/>• INFO 日志打印这一张"]
    F{"oink 的 supported 为真吗"}
    H["<b>H100（compute capability 9.0）</b><br/>• 不支持的实现被跳过，不报错<br/>• 运行时列表 [native]"]
    B["<b>B200（10.0）且插件注册了 oink 算子</b><br/>• oink 的 supports_args 不是总为真<br/>• 运行时列表 [oink, native]"]
    U --> P
    P -- "worker 启动时过滤" --> F
    F -- "否" --> H
    F -- "是" --> B
```

**说明**：

- 跳过发生在 `IrOp._filter_priority_impls` 里：`supported` 为假的实现直接 `continue`，没有警告。启动日志里 INFO 级的「Final IR op priority after setting platform defaults」打印的是过滤前的 `[oink, native]`，**看这一行会以为 oink 已经用上了**；
- 过滤后的结果只在 DEBUG 级别打印：设 `VLLM_LOGGING_LEVEL=DEBUG` 再启动，找「Priority for vllm.ir.rms_norm set to」那一行，H100 上是 `['native']`；
- 在 B200 上，`oink` 也只接得住能看成二维、`weight` 连续、行步长按 256 位对齐的输入，接不住的调用由排在后面的 `native` 处理。所以评估一个实验实现的收益，要统计它实际接住了多少次调用，不能只看配置。

**实验状态的出口不是自动的**：没有任何东西规定一个实现在实验状态停多久、拿出什么证据才能进默认。这些证据由谁拿、怎样拿，回到[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)的基准与回归体系；数值上要满足什么，回到[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)。

### 2. 默认由平台和优化级别给出

第三章第 1 节的三种接法，「默认」各写在不同的地方：

| 接法 | 「默认」写在哪里 | v0.35.0 的例子 |
|---|---|---|
| `CustomOp` 的平台分支 | `VllmConfig` 或平台类里调 `enable_custom_op_by_default` | 块量化的 FP8 权重自动打开 `quant_fp8` |
| 层里的条件函数 | 条件函数自己 | `gdn_prefill_conv_supported` 为真就走新 kernel |
| 编译 pass | `vllm/config/vllm.py` 里每个优化级别的 `PassConfig` 默认值 | `fuse_norm_quant` 在 O0 为假，O1、O2、O3 为 `enable_norm_fusion(cfg)` 的结果 |

Table: 三种接法的「默认」写在哪里

优化级别是 vLLM 的 `--optimization-level` 参数（可简写为 `-O2`）：O0 不编译、不捕获 CUDA Graph，级别越高默认打开的编译 pass 越多，v0.35.0 的默认是 O2。三种写法都很短，所以**从实验到默认、从默认到弃用，在代码上都是改一行配置或一个布尔表达式**，难的是拿出改这一行的证据。

### 3. 贯穿例子的启用条件

`fuse_norm_quant` 在 O1 以上的取值由这个函数决定：

```python title="vllm/config/vllm.py：enable_norm_fusion（v0.35.0）"
def enable_norm_fusion(cfg: "VllmConfig") -> bool:
    """Enable if either RMS norm or quant FP8 custom op is active;
    otherwise Inductor handles fusion."""
    return (
        # !ref nf-custom +1
        cfg.compilation_config.is_custom_op_enabled("rms_norm")
        or cfg.compilation_config.is_custom_op_enabled("quant_fp8")
        # !ref nf-ir
        or cfg.kernel_config.ir_op_priority.rms_norm[0] != "native"
    )
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：O1 及以上开编译时，RMSNorm 加 FP8 量化由谁融合
flowchart TB
    S["<b>O1 及以上、开编译</b><br/>• custom_ops 默认为 none<br/>• rms_norm 的候选列表为 native"]
    A["<b>自动打开 quant_fp8 的情况</b><br/>• 块量化 FP8 权重<br/>• ROCm 上开了 AITER 的 FP8 线性层"]
    D1{"两个 CustomOp 之一打开了吗"}
    D2{"rms_norm 候选列表的第一项不是 native 吗"}
    F["<b>RMSNormQuantFusionPass</b><br/>• 换成手写 kernel<br/>• fused_add_rms_norm_static_fp8_quant 等"]
    I["<b>Inductor 自己融合</b><br/>• 参考实现的原语与量化原语<br/>• 生成一个 Triton kernel"]
    S --> D1
    A -- "追加 +quant_fp8" --> D1
    D1 -- "是" --> F
    D1 -- "否" --> D2
    D2 -- "是：部署者改过候选列表" --> F
    D2 -- "否" --> I
```

**说明**：

- 前两项看 [`CustomOp` 有没有打开](#nf-custom)：开编译时 `custom_ops` 默认是 `none`，这两项默认为假；第三项看 [`rms_norm` 的候选列表](#nf-ir)，开编译时默认是 `native`，也为假。所以**默认配置下这个 pass 不运行**，`fused_add_rms_norm` 与量化都以 PyTorch 原语进入 Inductor，由 Inductor 融成一个 Triton kernel；
- 例子：H100、默认 O2、一个按张量静态量化的 FP8 Llama，三项都为假，手写 kernel 不被调用。假设把模型换成块量化 FP8 权重的（权重按 128×128 的块各带一个 scale），`VllmConfig` 会自动往 `custom_ops` 里追加 `+quant_fp8`（源码注释：H100 上 CUDA 的量化 kernel 比原生实现快，issue #25094），第二项为真，pass 运行，`rms_norm` 加块量化换成 `rms_norm_per_block_quant` 这个同族 kernel；
- 函数的文档字符串和融合文档说的是一件事：**手写的融合 kernel 只在「反正已经有一个不透明的手写算子挡住 Inductor」时才值得用**。两个算子都是原语时，Inductor 能看见全部计算，生成的 kernel 更快；有一个是手写的，Inductor 融不进去，这时才轮到手写的融合 kernel。

这就是开头那个问题的答案：它已经退出默认，但仍有三类调用者。只要还有一种配置会走到它，它就不能删。

## 七、弃用：先移出默认，再按版本删开关

> **一个环境变量改名，按 vLLM 的弃用政策最少要跨几个小版本才能删掉旧名字？[^q5]**

### 1. vLLM 的弃用政策

`docs/contributing/deprecation_policy.md` 规定了一条「弃用流水线」，绑定在小版本号（v0.Y.0 里的 Y）上：

| 阶段 | 做什么 | 例子（假设在 v0.9.0 弃用） |
|---|---|---|
| 弃用，默认仍开 | 标为弃用，警告里写明在哪个版本删除；在帮助文字、日志、文档、发布说明里注明 | v0.9.0 |
| 弃用，默认关闭 | 默认关掉，用了就报错，但可以用命令行参数或环境变量重新打开 | v0.10.0 |
| 删除 | 从代码里删掉；只有走过前两个阶段的才能删 | v0.11.0 |

Table: vLLM 的三段式弃用流水线（docs/contributing/deprecation_policy.md）

政策还规定补丁版本（v0.Y.Z 里的 Z）不许删东西。它覆盖的范围列得很清楚：命令行参数、环境变量、配置文件、OpenAI 兼容服务器的 API、`vllm` 库的公共 Python API。**kernel 不在这份清单里**：它们是内部实现，删一个 kernel 不需要走三段流水线；需要走流水线的，是用户用来选中它的那个开关。

### 2. 一次环境变量改名

`VLLM_TRITON_ATTN_USE_TD` 是一个改过名的环境变量，它从改名到删除的过程已经走完。v0.28.0 的 `envs.py` 里是这样处理的：

```python title="vllm/envs.py：VLLM_TRITON_ATTN_USE_TD 的弃用处理（v0.28.0，节选）"
def _deprecated_triton_attn_use_td() -> None:
    """Warn that VLLM_TRITON_ATTN_USE_TD was renamed to VLLM_TRITON_USE_TD.

    The old name is ignored; VLLM_TRITON_USE_TD is the supported variable.
    """
    if "VLLM_TRITON_ATTN_USE_TD" in os.environ:
        logger.warning(
            # !ref td-warn +1
            "VLLM_TRITON_ATTN_USE_TD is deprecated and will be removed in "
            "v0.25. Use VLLM_TRITON_USE_TD instead."
        )
    return None

environment_variables: dict[str, Callable[[], Any]] = {
    ...
    # Deprecated: renamed to VLLM_TRITON_USE_TD.  Kept registered so it does
    # not trip the unknown-env-var check; warns on use and is otherwise
    # ignored.
    # !ref td-reg
    "VLLM_TRITON_ATTN_USE_TD": lambda: _deprecated_triton_attn_use_td(),
    ...
}
```

节选把函数和字典里相隔很远的两处放在了一起，省略了字典的其余条目。

**说明**：

- [旧名字保留在登记表里](#td-reg)，是因为 vLLM 启动时会检查环境里所有 `VLLM_` 开头的变量：不在 `environment_variables` 里的，默认打一条「Unknown vLLM environment variable detected」警告，加了 `--fail-on-environ-validation` 就直接报错。直接删掉旧名字，用户只会看到一条含糊的「未知变量」；
- 旧名字的值**被忽略**，只打警告。按政策，第一阶段的特性应该仍然生效，这里直接跳到了「不生效」；
- [警告里写的删除版本](#td-warn)是 v0.25，但这次改名的提交（PR #45781）是 2026-07-14 合入的，v0.25.0 在 07-11 已经打了 tag。改名第一次发布在 v0.26.0，到 v0.28.0 这条警告还在；
- 真正的删除在 PR #53559「Cleanup deprecated parameters」，一次清理了几个过期的参数，2026-08-24 合入，v0.29.0（09-08）起旧名字不再登记，用了只会看到「Unknown vLLM environment variable」。

**弃用信息写在字符串里，没有任何东西在到期时提醒维护者**，要等有人专门做一次清理。v0.35.0 的 `envs.py` 里还有一条同样写法的：`VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME`，注释写着 v0.36.0 删除。

### 3. 一次走完的弃用：`gptq_marlin_24`

`gptq_marlin_24` 是一个量化方案：权重按 [GPTQ](# "tip: 一种训练后权重量化方法，逐层求解，把权重压成 4 位或 8 位整数，每组（如 128 个）权重共用一个缩放系数。") 量化成 4 位或 8 位，同时做 2:4 结构化稀疏（每 4 个连续权重里只保留 2 个非零值，另存一份 2 位的位置索引），矩阵乘由一个专门的 CUDA kernel `marlin_24_cuda_kernel.cu` 完成。它的一生在 vLLM 的 git 历史里完整可查：

| 时间 | PR | 事件 | 首次进入的版本 |
|---|---|---|---|
| 2024-05-16 | #4790「Add GPTQ Marlin 2:4 sparse structured support」 | 准入：kernel、绑定、量化配置类、模型测试，18 个文件、新增 2131 行；pcmoritz 批准 | v0.4.3 |
| 2026-01-08 | #31688「[Quantization] Deprecate Long Tail of Schemes」 | 弃用：连同另外 13 个方案进入 `DEPRECATED_QUANTIZATION_METHODS`，默认报错 | v0.14.0（01-16） |
| 2026-01-28 | #32688「[Quantization][Deprecation] Remove Marlin 24」 | 删除：20 个文件、删除 3161 行 | v0.16.0（02-24） |

Table: gptq_marlin_24 的准入、弃用与删除

弃用只加了一张名单和一个检查：

```python title="vllm/config/model.py：ModelConfig._verify_quantization 末尾的弃用检查（v0.35.0）"
if self.quantization in me_quant.DEPRECATED_QUANTIZATION_METHODS:
    # !ref dq-allow
    if self.allow_deprecated_quantization:
        logger.warning(
            "The quantization method %s is deprecated "
            "and will be removed in future versions of vLLM.",
            self.quantization,
        )
    else:
        # !ref dq-raise
        raise ValueError(
            "The quantization method %s is deprecated "
            "and will be removed in future versions of vLLM. To bypass, "
            "set `--allow-deprecated-quantization`.",
            self.quantization,
        )
```

**说明**：

- 检查放在 `_verify_quantization` 的最后，此前一步是按模型的 `config.json` 自动识别量化方案。所以部署者什么都不写也会碰到它：一个 `checkpoint_format` 为 `marlin_24` 的 GPTQ 模型，在 v0.15.0 里先被 `GPTQMarlin24Config.override_quantization_method` 识别成 `gptq_marlin_24`，再在这里报错；
- [不加参数就报错](#dq-raise)，加了 `--allow-deprecated-quantization` [只打警告](#dq-allow)。这正是弃用政策的第二阶段「默认关、可重新打开」；第一阶段「仍默认开、只警告」被跳过了，#31688 的描述写的是「we will have 1 release with the ability to enable the deprecated stuff, then remove completely」；
- `ValueError` 不像 `logger.warning` 那样做 `%s` 替换。在 Python 3.12 上用同样的参数构造一个 `ValueError` 再打印（按 60 列折行）：

```python title="用同样的参数构造 ValueError（Python 3.12）"
import textwrap
try:
    raise ValueError(
        "The quantization method %s is deprecated "
        "and will be removed in future versions of vLLM. To bypass, "
        "set `--allow-deprecated-quantization`.",
        "gptq_marlin_24",
    )
except ValueError as e:
    print(textwrap.fill(f"ValueError: {e}", 60))
```

```text title="输出"
ValueError: ('The quantization method %s is deprecated and
will be removed in future versions of vLLM. To bypass, set
`--allow-deprecated-quantization`.', 'gptq_marlin_24')
```

打印出来的是一个元组，方案名在最后。部署者能看懂，但「%s」没被替换，方案名和句子分在元组的两项里，读起来像程序出了别的错。**写弃用报错时用 f-string 或先格式化好再抛**。

放到版本轴上，和政策规定的节奏对比，再和上一节的环境变量对比：

![vLLM 弃用政策与两次实际弃用的版本时间线](/img/in-post/operator-admission-and-lifecycle-deprecation-timeline.svg)

**说明**：

- `gptq_marlin_24` 从默认报错到删除跨了 v0.14、v0.15 两个小版本，删除落在 v0.16.0，和政策的「v0.Y 弃用、v0.(Y+2) 删除」一致，只是少了「只警告」那一版。#32688 的描述写的是「released 0.14 with the deprecation notice, actually deprecate in 0.15」，可它合入那天 v0.15.0 也打了 tag，这个提交不在 v0.15.0 的历史里，实际随 v0.16.0 发布；
- `VLLM_TRITON_ATTN_USE_TD` 正好相反：改名那一版就让旧名字失效，警告里写的删除版本 v0.25 比改名首次发布的 v0.26 还早，实际到 v0.29 才删；
- 同一批弃用的方案，节奏也不一样。`fp_quant` 和 `gptq_marlin_24` 一起在 #31688 里进入名单，却一直留到 PR #65230（2026-11-03）才删，随 v0.34.0 发布：默认报错的状态持续了 20 个小版本。`fbgemm_fp8` 到 v0.35.0 还在名单里；
- 怎样迁移调用方。仓库里的调用方：同一个 PR 把还在用这个 kernel 的 compressed-tensors 2:4 方案（`compressed_tensors_w4a16_24.py`）一起删了；仓库外的调用方（部署者手里的 2:4 稀疏 GPTQ 模型）没有替代 kernel。到 v0.35.0，compressed-tensors 遇到带稀疏配置的模型直接抛 `DeprecationWarning`，提示「Please use a model without sparsity configuration」：**没有替代实现的弃用，迁移就是换模型**，这正是要留出至少一个小版本的原因。

### 4. PyTorch 的兼容性检查与 allowlist

上面两个 vLLM 的例子，要么删除版本写在字符串里，要么根本没写。PyTorch 在同一件事上多做了一步：它的豁免条目带日期，过期自动失效。

PyTorch 的 CI 有一个 `backward` 配置，执行 `.ci/pytorch/test.sh` 里的 `test_forward_backward_compatibility`：先在 PR 的基准提交上构建一份 torch，用 `dump_all_function_schemas.py` 把所有算子的 schema 导出成文本；再换回 PR 的提交，运行 `check_forward_backward_compatibility.py`，拿旧 schema 逐个去新版本里找兼容的。这里有两个方向：

- **向后兼容（BC，backward compatibility）**：用旧 schema 写的调用（包括旧版本导出、序列化的模型）在新版本上还能用。不满足就让脚本退出码为 1，CI 失败；
- **向前兼容（FC，forward compatibility）**：新版本导出的东西在旧版本上还能用。脚本目前只告警，注释写着「等有了政策再说」。

一条旧 schema 怎样被判定：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：check_bc 对旧版本里一条 schema 的判定
flowchart TB
    O["<b>旧版本里的一条 schema</b><br/>• 来自基准提交导出的 schema 文本"]
    A{"命中 ALLOW_LIST 且没过期吗"}
    C{"是 core ATen 算子吗"}
    U{"有 upgrader 且不是 core 吗"}
    M{"新版本有兼容的同名 schema 吗"}
    SK["<b>跳过</b>"]
    OK["<b>通过</b>"]
    F["<b>记为 broken</b><br/>• 全部看完后退出码 1"]
    O --> A
    A -- "是" --> C
    C -- "不是，或声明非 core" --> SK
    C -- "是：豁免无效" --> U
    A -- "否" --> U
    U -- "是" --> SK
    U -- "否" --> M
    M -- "有" --> OK
    M -- "没有" --> F
```

**说明**：

- 「向后兼容」由 `FunctionSchema::isBackwardCompatibleWith` 判定：名字和重载名相同，返回值个数相同；原有参数的名字、别名标注不变、类型只能放宽、默认值不变；新参数只能加在后面（`out` 参数之前），而且必须有默认值；
- **core 算子不能被豁免**：脚本注释引用了 core ATen 算子集的兼容性政策，说这组算子保证向后兼容，allowlist 对它们不生效（或者说「日期永远足够远」）；
- 被删掉的算子在新版本里查不到标签，脚本无法判断它是不是 core，于是**保守地当作 core**。删一个非 core 算子，allowlist 条目要多写第四个元素 `True`，声明它不是 core。

allowlist 的每一条是一个元组：

| 位置 | 含义 | 例子 |
|---|---|---|
| 0 | 算子名的正则（不含重载名） | `"aten::_fused_rms_norm"` |
| 1 | 有效期 | `datetime.date(2025, 12, 30)` |
| 2 | 可选：参数的正则 | `None` |
| 3 | 可选：声明不是 core 算子 | `True` |

Table: check_forward_backward_compatibility.py 的 ALLOW_LIST 条目格式

`ALLOW_LIST_COMPILED` 只保留有效期不早于今天的条目，**过期的条目自动失效**，可以删掉。v2.14.0 里的两个例子：

1. `("aten::_fused_rms_norm", datetime.date(2025, 12, 30))`，注释是「Previously MPS_only did not support backward」。#153666 把它的 schema 从 `_fused_rms_norm(Tensor input, int normalized_shape_ndim, Tensor weight, float eps) -> Tensor` 改成了 `_fused_rms_norm(Tensor input, int[] normalized_shape, Tensor? weight, float? eps) -> (Tensor, Tensor)`：参数名变了、类型变了、返回值从一个变成两个，三条规则都不满足。它当时只在 MPS 上有实现、不支持反向，所以给了五个月的豁免。到 v2.14.0（2026-08-26）这一条已经过期；
2. `("aten::rename", datetime.date(9999, 1, 1), None, True)` 一组九条，注释是「Named tensor removal: all dimname/named overloads and ops permanently removed」。日期写到 9999 年表示永久豁免，第四个元素 `True` 声明它们不是 core。第八章讲这次删除。

### 5. PyTorch 的一次弃用到删除：`torch.cholesky`

`torch.cholesky(A)` 求对称正定矩阵 $$A$$ 的 Cholesky 分解 $$A = LL^{\mathsf{T}}$$（$$L$$ 是下三角矩阵）。2021 年 PyTorch 把线性代数函数统一到 `torch.linalg` 下，旧函数按下面的时间线退场：

| 时间 | PR | 事件 | 版本 |
|---|---|---|---|
| 2021-05-10 | #57725「Deprecate torch.cholesky」 | 调用时打一次警告，警告里写好替换方法 | v1.9.0（2021-06-11） |
| 2026-06-10 | #186817「Remove deprecated torch.cholesky」 | 删掉 ATen 算子，留一个只会报错的 Python 函数；allowlist 加两条永久豁免 | v2.14.0（2026-08-26） |

Table: torch.cholesky 的弃用与删除

弃用期间，C++ 实现的第一行是一条 `TORCH_WARN_ONCE`（同一个进程只打一次的警告），警告的正文就是迁移说明：`L = torch.cholesky(A)` 换成 `L = torch.linalg.cholesky(A)`，`U = torch.cholesky(A, upper=True)` 换成 `U = torch.linalg.cholesky(A).mH`（`.mH` 是共轭转置）。在 PyTorch 2.2.2（CPU）上用一个 2×2 矩阵把新旧写法都跑一遍：

```python title="torch.cholesky 的迁移：新旧写法对比（PyTorch 2.2.2，CPU）"
import torch, warnings, textwrap
warnings.simplefilter("always")
A = torch.tensor([[4., 2.], [2., 3.]])
with warnings.catch_warnings(record=True) as w:
    L_old = torch.cholesky(A)
    U_old = torch.cholesky(A, upper=True)
print(textwrap.fill(str(w[0].message).splitlines()[0], 60))
L_new = torch.linalg.cholesky(A)
U_new = torch.linalg.cholesky(A).mH
print("L_old =", L_old.tolist())
print("L_new =", L_new.tolist())
print("U_old =", U_old.tolist())
print("U_new =", U_new.tolist())
print("equal:", torch.equal(L_old, L_new), torch.equal(U_old, U_new))
```

```text title="输出"
torch.cholesky is deprecated in favor of
torch.linalg.cholesky and will be removed in a future
PyTorch release.
L_old = [[2.0, 0.0], [1.0, 1.4142135381698608]]
L_new = [[2.0, 0.0], [1.0, 1.4142135381698608]]
U_old = [[2.0, 1.0], [0.0, 1.4142135381698608]]
U_new = [[2.0, 1.0], [0.0, 1.4142135381698608]]
equal: True True
```

手算核对：$$L = \begin{bmatrix}2 & 0\\ 1 & \sqrt{2}\end{bmatrix}$$，$$LL^{\mathsf{T}} = \begin{bmatrix}4 & 2\\ 2 & 1+2\end{bmatrix} = A$$；$$\sqrt{2}$$ 存成 fp32 是 1.4142135381698608。

**说明**：

- **警告里给出逐字可替换的写法，迁移才是机械的**：调用方照着改，结果逐位相同（上面的 `equal: True True`）。vLLM 的 `gptq_marlin_24` 没有替代，警告里也就给不出写法；
- 删除时，`torch/_linalg_utils.py` 里留了一个同名函数，调用就抛 `RuntimeError`，消息开头是「This function was deprecated since version 1.9 and is now removed」，后面仍是那段迁移说明，`Tensor.cholesky` 方法也转到它。**删掉算子、留下一块墓碑**：升级后第一次调用的人看到的是怎么改，而不是 `AttributeError`；
- `aten::cholesky` 与 `aten::cholesky.out` 在 allowlist 里各有一条 `datetime.date(9999, 1, 1), None, True`：永久豁免，并声明不是 core（第 4 节）。这个 PR 改了 32 个文件，和第四章第 1 节那张「新 ATen 算子牵动的文件」表几乎一一对应：`native_functions.yaml`、`derivatives.yaml`、`HasDecompTest` 的 expect 文件、`overrides.py`、`common_methods_invocations.py` 里的 OpInfo、vmap 的批处理规则、DTensor 的分片规则，都各删一处；
- 从弃用到删除隔了 5 年、约 20 个小版本（v1.9 到 v2.14）。PyTorch v2.14.0 的仓库里没有 vLLM `deprecation_policy.md` 那样规定弃用期长度的文档，什么时候删由维护者判断，这次的提交记录写着由 zou3519 批准。

### 6. 一次进行中的弃用：vLLM IR

前面几次弃用的都是一个开关或一个方案，这一次弃用的是一层机制。

**vLLM IR 是什么**：它想把第三章的三种接法统一起来。一个算子登记一次，写明参考实现；每个平台的 kernel 登记成它的一个「provider」；部署者用 `--ir-op-priority.<算子>=<provider 列表>` 决定先试哪个。例如 `rms_norm` 登记在 `vllm/ir/ops/layernorm.py`，v0.35.0 里有 `native`、`vllm_c`、`aiter`、`oink` 几个 provider。它的检查比 `CustomOp` 严：provider 的 schema 必须和参考实现逐字相同，否则 `import` 时就抛 `ValueError`；每个 provider 自动进入与 `native` 的比对测试。

代价是多了一层：算子、provider、优先级表、专门的下沉 pass 都要维护。上游决定去掉它，kernel 改由平台直接选，和别的 `CustomOp` 一样；第一步是 2026-10-23（UTC）合入的 [PR #63371](https://github.com/vllm-project/vllm/pull/63371)「[vLLM IR] Deprecate ir_op_priority ahead of vLLM IR removal」。

| 时间 | 事件 | 用户看到什么 |
|---|---|---|
| 2026-03-31 | PR #33825 加入 IR 机制，第一个算子是 `rms_norm` | — |
| 2026-05-02（UTC） | PR #36823 加入第二个算子 `fused_add_rms_norm`，44 个文件 | — |
| 2026-10-23（UTC） | PR #63371 合入：4 个文件、新增 38 行、不删代码；合入时最新的发布版本是 v0.32.0 | 设了 `--ir-op-priority` 的人多看到一条警告，参数照常生效 |
| 2026-12-08 | v0.35.0：参数、警告、`vllm/ir` 都在，`vllm/ir/ops/` 下有 5 个算子 | 同上 |

Table: vLLM IR 的弃用时间线

弃用公告写在三处，文字各不相同。前两处在代码里：

```python title="vllm/engine/arg_utils.py：日志警告与触发位置（v0.35.0，节选）"
# !ref ird-msg +3
_IR_OP_PRIORITY_DEPRECATION_MESSAGE = (
    "ir_op_priority (--ir-op-priority) is deprecated because vLLM IR is being "
    "removed. It will be removed in v0.34.0."
)

class EngineArgs:
    def create_engine_config(self, ...) -> VllmConfig:
        ...
        # !ref ird-warn +1
        if any(asdict(kernel_config.ir_op_priority).values()):
            logger.warning_once(_IR_OP_PRIORITY_DEPRECATION_MESSAGE)
```

```python title="vllm/config/kernel.py：KernelConfig.ir_op_priority 的说明（v0.35.0，节选）"
class KernelConfig:
    # !ref ird-doc +7
    ir_op_priority: IrOpPriorityConfig = Field(default_factory=IrOpPriorityConfig)
    """
    vLLM IR op priority for dispatching/lowering during the forward pass.
    Platform defaults appended automatically during VllmConfig.__post_init__.

    Deprecated: vLLM IR is being removed, and this option will be removed in
    v0.34.0. Kernels will be selected by the platform, as for other custom ops.
    """
```

第三处是 `docs/design/vllm_ir.md` 顶部的警告框：「vLLM IR is deprecated and is being removed. `--ir-op-priority` (`KernelConfig.ir_op_priority`) still works but logs a warning, and it will be removed in v0.34.0. Do not port new ops to vLLM IR.」

**说明**：

- **弃用的是开关**。`--ir-op-priority` 是命令行参数，在弃用政策的覆盖范围内（第 1 节）；`vllm/ir` 下的代码是内部实现，不在。所以第一步只动开关，PR 的描述写的是「Nothing changes functionally」；
- [警告的触发位置](#ird-warn)在 `create_engine_config` 里、平台默认值填进优先级表之前：这时表里非空的项都是用户自己写的。没有设这个参数的用户看不到警告；`warning_once` 让设了的用户只看到一次。`tests/engine/test_arg_utils.py` 的 `test_ir_op_priority_deprecation_warning` 把这两种情况都测了；
- [参数说明](#ird-doc)同时是 `--help` 和配置参考的来源，它除了删除版本，还写了替代：之后 kernel 由平台选择。设计文档的警告框多一句给开发者的话：不要再往 IR 里加新算子；
- [警告里写的删除版本](#ird-msg)是 v0.34.0。v0.35.0 里参数还在、还生效，警告的文字也没有改。这和第 2 节的 `VLLM_TRITON_ATTN_USE_TD` 是同一个现象：删除版本写在字符串里，到期没有东西提醒。

开关之后是代码。PR #63371 的描述列了后续步骤：把 IR 算子迁回 `CustomOp` 分发，改写融合 pass 的模式，再删除 `vllm/ir` 和这个参数。对着 v0.35.0 里引用 `vllm/ir` 的地方看，这个顺序是先迁走调用方、最后删被调用方：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM v0.35.0 里引用 vllm/ir 的地方与 PR #63371 列出的拆除顺序
flowchart TB
    SW["<b>① 开关：已标弃用</b><br/>• --ir-op-priority 与 KernelConfig.ir_op_priority<br/>• 平台的 get_default_ir_op_priority：基类、CUDA、ROCm、XPU"]
    L["<b>② 模型层的调用：迁回 CustomOp 分发</b><br/>• layers/ 下 4 个文件调 ir.ops.*<br/>• layernorm.py、activation.py、mhc.py、rotary_embedding/base.py"]
    F["<b>③ 融合 pass 的模式：改写</b><br/>• passes/fusion/ 下 8 个文件<br/>• pattern 里写的是 vllm.ir.ops.rms_norm 等"]
    P["<b>IR 自己的 pass</b><br/>• passes/ir/ 下 3 个<br/>• VllmIRLoweringPass 等"]
    K["<b>登记在 IR 算子名下的实现</b><br/>• vllm/kernels/ 下的 register_impl<br/>• vllm_c.py、aiter_ops.py、oink_ops.py、triton/activation.py"]
    IR["<b>④ vllm/ir：最后删除</b><br/>• op.py：IrOp、注册表、分发<br/>• ops/：5 个算子的参考实现"]
    T["<b>测试、基准与 CI</b><br/>• tests/ir、tests/kernels/ir<br/>• benchmarks/kernels/ir<br/>• CI 的 vLLM IR 步骤"]
    SW -- "装进优先级表" --> IR
    L -- "调用" --> IR
    F -- "模式里引用" --> IR
    P -- "在图上处理 IR 节点" --> IR
    K -- "登记实现" --> IR
    T -- "测试与计时" --> IR
    classDef done fill:#e8f5e9,stroke:#2e7d32
    classDef todo fill:#fff3e0,stroke:#b45309
    classDef last fill:#fde7e9,stroke:#c62828
    classDef test fill:#e3f2fd,stroke:#1565c0
    class SW done
    class L,F,P,K todo
    class IR last
    class T test
```

**说明**：

- 绿色是 PR #63371 已经做的，橙色是还指着 `vllm/ir` 的生产代码，红色是最后才能删的，蓝色是测试和基准；
- v0.35.0 里橙色的几处都还没有动：`RMSNorm.forward_native` 仍然调 `ir.ops.rms_norm`，8 个融合 pass 文件的模式仍然写在 IR 算子上。从加入到弃用不到七个月，IR 算子只有 5 个（`rms_norm`、`fused_add_rms_norm`、`gelu_and_mul_sparse`、`rotary_embedding`、`rotary_embedding_query_only`）；
- 被拆掉的是「选实现」这一层，不是 kernel。`torch.ops._C.rms_norm` 这类 kernel 留下，改由 `CustomOp` 的 `forward_*` 方法调用；
- 和 PagedAttention（第八章第 1 节）比，这次要迁走的调用方多得多：一个 kernel 的调用方是一条链，一层机制的调用方是每个用到它的层和每个模式里写了它的 pass。

> [!NOTE] Java 经验参照：@Deprecated(forRemoval) 与 japicmp
>
> Java 9 的 JEP 277 给 `@Deprecated` 加了 `since` 和 `forRemoval` 两个元素，编译器对引用了 `forRemoval=true` 的代码给出单独的警告，`jdeprscan` 工具能扫出一个 jar 用了哪些已弃用的 API。对得上的是 vLLM 的三段式流水线：先标记、写明删除版本，再删除。对不上的是，Java 的弃用信息是结构化的注解，工具能读；vLLM 的删除版本写在日志字符串里，过期了没有工具发现。
>
> PyTorch 的兼容性脚本对得上的是 Maven 里的 japicmp、Revapi 一类插件：拿上一个发布版本的 jar 与当前构建比对，不兼容的改动让构建失败，确需破坏的写进排除配置。PyTorch 多了两点：豁免条目带过期日期，以及 core 算子不许豁免，相当于给一部分 API 声明了「永不破坏」。

## 八、删除：沿引用链倒着拆

### 1. PagedAttention：一个 kernel 的删除

vLLM 最早的 kernel 是 2023-03-01 加入的 `single_query_cached_kv_attention`（PR #3）。2023-10-16 的 PR #1348 加入了把长序列分块处理的 `paged_attention_v2`，原来的 kernel 同时改名为 `paged_attention_v1`。它们读的是 vLLM 的分页 KV cache。V1 引擎换用 FlashAttention、FlashInfer 等外部库读分页 KV 之后，这两个 kernel 的调用者一个个消失：

| 时间 | 事件 | 包内的调用者 |
|---|---|---|
| 2023-03-01 | 加入 kernel（PR #3） | 有 |
| 2023-10-16 | 加入 v2，原 kernel 改名为 v1（PR #1348） | 有 |
| 2025-11-28 | PR #28043「Clean up legacy paged attention helper functions」删掉 V0 遗留的 `vllm/attention/ops/paged_attn.py` 等两个文件 | 0（只剩测试和基准） |
| 2026-07-02 | PR #47361「Delete PagedAttention」删掉 CUDA 版，9 个文件、删 1472 行 | — |
| 2026-07-11 | v0.25.0 发布，第一个不含它的版本 | — |

Table: CUDA PagedAttention kernel 的时间线

从最后一个包内调用者消失到 kernel 被删，隔了七个月。这期间它还在被编译进 `_C_stable_libtorch`、在 CI 里被测试、在基准脚本里被计时：**测试和基准本身就是调用者，它们让一个没人用的 kernel 一直显得是活的**。删除的提交改动如下：

![vLLM「Delete PagedAttention」（#47361）删掉的引用链](/img/in-post/operator-admission-and-lifecycle-paged-attention.svg)

**说明**：

- 左栏自上而下就是第三章那条准入链倒过来：Python 包装 → schema 与注册 → C++ 声明 → kernel 源文件 → 构建条目。**准入时加了什么，删除时就要删什么**，一个都不能漏：漏了 `CMakeLists.txt` 里的两行，构建就会找不到源文件；
- 测试和基准没有删，而是改写：`test_attention.py` 的参数化从 `["v1", "v2"]`（ROCm 上加 `"rocm"`）改成只在 ROCm 上跑、调用 `ops.paged_attention_rocm`；基准脚本同样改成只测 ROCm 版；
- ROCm 版的 kernel 在 `csrc/rocm/attention.cu`，有自己的 schema（`_rocm_C::paged_attention`）和注册，不引用被删的三个文件，所以完整保留；
- 这次删除没有走弃用流水线：kernel 是内部实现，用户从来不能直接选中它。

### 2. `gptq_marlin_24`：准入时加的文件就是删除时删的文件

第七章第 3 节的 `gptq_marlin_24` 走完了全程，正好拿它的准入 PR 和删除 PR 对照。两次提交隔了一年八个月，路径变过（`csrc/pybind.cpp` 换成了 `csrc/torch_bindings.cpp`，模型测试搬进了 `tests/models/quantization/`），按关口归类后一一对得上：

| 关口 | #4790 加的（2024-05） | #32688 删的（2026-01） |
|---|---|---|
| kernel 源文件 | `csrc/quantization/marlin/sparse/marlin_24_cuda_kernel.cu`（1110 行）和 `common/` 下 3 个头文件 | 同一组文件：kernel 已长到 1145 行，连同 3 个头文件和 `LICENSE` 一起删 |
| 构建条目 | `CMakeLists.txt` 加源文件 | `CMakeLists.txt` 删一行 |
| schema 与注册 | `csrc/ops.h` 的声明、`csrc/pybind.cpp` 的绑定 | `csrc/torch_bindings.cpp` 里 `gptq_marlin_24_gemm(...)` 的 schema；注册写在 kernel 文件末尾，随文件删掉 |
| Python 包装 | `vllm/_custom_ops.py` 的 `gptq_marlin_24_gemm` | 同一个函数，连同它的 Fake 实现 |
| 用户能选中它的入口 | `quantization/gptq_marlin_24.py` 的 `GPTQMarlin24Config`（280 行），注册进方案表 | 这个文件（320 行）；方案表里的名字；弃用名单里的名字 |
| 后来加的调用方 | — | compressed-tensors 的 `compressed_tensors_w4a16_24.py`（176 行）与方案表 |
| 测试与基准 | `tests/models/test_gptq_marlin_24.py`（81 行） | 模型测试（87 行）、测试工具 `marlin_utils_test_24.py`（467 行）、`test_marlin_gemm.py` 里的 2:4 用例、`benchmark_marlin.py` 里的 2:4 分支 |

Table: gptq_marlin_24 的准入 PR 与删除 PR 改动的文件按关口对照

**说明**：

- **一个算子在仓库里留下的东西，准入时是 18 个文件，删除时是 20 个**：多出来的是两年里长出来的调用方（compressed-tensors 方案）、测试工具和基准分支。删除 PR 要找全它们。**只按名字搜是找不全的**：在删除前一刻的提交上 `git grep -l gptq_marlin_24`，只列出 20 个文件里的 11 个；另外 9 个不含这个字符串：kernel 同目录的 3 个头文件和 `LICENSE`、只写了 `.cu` 路径的 `CMakeLists.txt`、名字是 `marlin_utils_test_24.py` 的测试工具、只引用类名的 `compressed_tensors.py` 和 `schemes/__init__.py`、`test_compressed_tensors.py` 里的 2:4 用例。要再顺着目录、`import` 和类名各搜一轮；
- 删除 PR 删了 3161 行，却也新增了 159 行，几乎都在 `_custom_ops.py`。原因是那里有一个条件块 `if hasattr(torch.ops._C, "gptq_marlin_24_gemm"):`，块里除了 `gptq_marlin_24_gemm` 自己的 Fake 实现，还登记了另外 9 个算子的 Fake 实现（`marlin_gemm`、`awq_gemm`、`machete_mm`、`cutlass_w4a8_mm` 等）。**如果顺手把整个条件块删掉，这 9 个算子就没有了 Fake 实现**，`torch.compile` 追踪用到它们的 AWQ、Machete 等量化模型时会因为推不出输出形状而失败。删除 PR 把它们逐个挪到各自的 `if hasattr(torch.ops._C, "<自己的名字>"):` 下面，这就是那 159 行；
- 和 PagedAttention 不同，这次删除之前有两个小版本的「默认报错」，因为方案名是部署者看得见的配置。kernel 本身的删除和 PagedAttention 一样，一次删干净。

### 3. named tensor：公共接口的删除

PyTorch 删东西要过第七章那道兼容性检查。named tensor（给张量的维度起名字的特性）一直被标为实验特性，v2.12.0 的 `c10/core/TensorImpl.h` 里还在警告「Named tensors and all their associated APIs are an experimental feature and subject to change」。2026-06-04 合入的 PR #173895「Remove named tensor」把它整个删掉，随 v2.13.0 发布：

- 215 个文件，新增 239 行、删除 8587 行；
- `native_functions.yaml` 里删掉 108 个条目（所有带 `Dimname` 的重载，以及 `rename`、`refine_names`、`align_to` 等算子）；
- `HasDecompTest.test_has_decomposition.expect` 删 16 行，`docs/source/named_tensor.md` 与 `test/test_namedtensor.py` 整个删掉；
- allowlist 加了九条永久豁免，全部带「不是 core」的声明；
- 和 #153666 一样，合入前被回滚过两次（05-28 合入当天回滚，05-29 再合入、06-01 再回滚），第三次才留下来。

两次删除放在一起比：

| | vLLM PagedAttention（#47361） | PyTorch named tensor（#173895） |
|---|---|---|
| 删的是什么 | 一个内部 kernel 的两个版本 | 一个公共特性和 108 个 schema 条目 |
| 规模 | 9 个文件，删 1472 行 | 215 个文件，删 8587 行 |
| 之前的信号 | 包内调用者为 0 已七个月 | 实验特性的警告 |
| 需要的豁免 | 无 | 兼容性检查的 allowlist，九条，永久，声明不是 core |
| 合入过程 | 一次合入 | 两次回滚后第三次合入 |

Table: 一次内部 kernel 删除与一次公共接口删除的对比

**删除的成本由「有多少东西引用它」决定，不由它本身有多大决定**：PagedAttention 的 kernel 本身有一千多行，但引用它的只有一条链；named tensor 散在 215 个文件里，每一处都是一个引用。

### 4. 贯穿例子什么时候能删

回到 `fused_add_rms_norm_static_fp8_quant`。按上面两个例子，删它的条件是：

| 条件 | v0.35.0 的现状 |
|---|---|
| 默认配置不调用它 | 满足：`enable_norm_fusion` 默认为假 |
| 没有任何配置调用它 | 不满足：部署者打开 `rms_norm` 或 `quant_fp8` 的 `CustomOp`、或把 `rms_norm` 的候选列表首项改成非 `native` 时，pass 会把它换进图里 |
| 这些配置都有替代 | 不满足：它们本来就是「已经有一个手写算子」的情况，Inductor 融不进去，正是这个 kernel 存在的理由 |
| 引用它的代码都有去处 | 第三章第 5 节那张引用链图上的每一处：`FUSED_OPS` 里的一项、`fix_functionalization.py` 的一个分支要删；`tests/kernels/core/test_layernorm.py` 的 `test_fused_rms_norm_quant`、`tests/compile/passes/test_fusion.py` 等 4 个测试文件和一个基准脚本要删或改写 |

Table: 删除 fused_add_rms_norm_static_fp8_quant 的条件与现状

**一个被编译器取代的手写 kernel，删不删取决于它的剩余调用者能不能也被取代**。这里的剩余调用者是「量化用手写 kernel」这类配置：块量化 FP8 自动打开 `quant_fp8`，源码注释写着「TODO disable in follow up」，理由是 H100 上 CUDA 的量化 kernel 比原生实现快。等 Inductor 生成的量化也追上来、这个 TODO 被做掉，`quant_fp8` 默认不再打开，这一族融合 kernel 的调用者才会只剩显式配置；那时再按 PagedAttention 的做法，沿第三章第 5 节那张引用链图先删调用方、后删被调用方：先改测试和基准，再删 pass 里的一项和去函数化的分支，最后删 schema、kernel 与构建条目。

### 5. 练习：追一个算子从合入到删除的提交

这一篇没有配套脚本。下面的命令都在一份完整的 vLLM 克隆上运行（不能是浅克隆），读输出里的日期、标题和改动的文件：

```bash title="追 PagedAttention 与 RMSNorm+量化融合的提交历史"
git clone https://github.com/vllm-project/vllm.git && cd vllm
gl() { git log --format='%h %cs %s' "$@"; }

# 1. CUDA PagedAttention：最早的提交、v2 的提交、删除的提交
gl --reverse -S'single_query_cached_kv_attention' -- csrc | head -3
gl --reverse -S'paged_attention_v1' -- csrc | head -3
gl --grep='Delete PagedAttention'

# 2. 删除那一刻还有谁在调用（看父提交）
git grep -nE 'paged_attention_v[12]' d715b3aa1e^ -- vllm/ tests/ benchmarks/

# 3. 删除的提交改了哪些文件、各删多少行
git show --numstat --format='%h %cs %s' d715b3aa1e

# 4. RMSNorm+量化融合：进入、启用条件、融合文档的警告
gl --reverse -S'fused_add_rms_norm_static_fp8_quant' | head -3
gl --reverse -S'def enable_norm_fusion' | head -1
gl --reverse -S'Inductor actually generates' | head -1

# 5. gptq_marlin_24：准入、进出弃用名单、删除，以及删除前一刻引用它的文件
gl --diff-filter=A -- csrc/quantization/marlin/sparse/marlin_24_cuda_kernel.cu
gl -G'"gptq_marlin_24",' -- vllm/model_executor/layers/quantization/__init__.py
git grep -l gptq_marlin_24 af9b69f977^ -- csrc vllm tests benchmarks CMakeLists.txt
```

要看的东西：

1. 第 1 组：kernel 在仓库里活了多久；
2. 第 2 组：删除前的调用者是不是只剩 `tests/` 和 `benchmarks/`；
3. 第 3 组：删掉的文件和第三章第 5 节那张表里「准入时加的文件」能不能一一对上；
4. 第 4 组：先有 kernel 和测试，还是先有启用条件；融合文档的警告比 kernel 晚了多久。
5. 第 5 组：第一条命令给出准入提交 #4790；第二条列出改过方案表里这一行的提交，包括加进弃用名单的 #31688 和删除的 #32688；第三条只列出 11 个文件，和 `git show --stat af9b69f977` 的 20 个比一比，缺的 9 个是怎样漏掉的。

## 九、本文小结

1. **一个算子的一生是五个状态**：提议、实验、默认、弃用、删除。实验这一关几乎全是自动检查，进默认要基准和人的批准，弃用和删除主要靠政策和判断。
2. **两个项目的稳定集合不同**：PyTorch 是带 `core` 标签的 193 个条目（164 个算子），一份不许破坏的接口承诺；vLLM 是不配置就会走到的那组 kernel，由条件函数、平台分支和各优化级别默认打开的 pass 决定，改一行就换。
3. **进入 vLLM**：新 kernel 有三种接法：`CustomOp` 的平台分支、层里的条件函数、编译 pass。PR #69135 用第二种，8 个文件连成「层 → 条件函数与封装 → `_custom_ops.py` → schema 与注册 → kernel → 构建」一条链，加两层测试：kernel 与原实现比对，层里新旧两条路比对，并先断言条件函数为真。正确性由 CI 签字；性能靠 PR 描述里的数据，算子快 3 倍，端到端快 2%。最常被打回的是 DCO 签名、pre-commit、没人触发 CI、分支落后，以及为了过测试放宽容忍度。
4. **进入 PyTorch**：一个新 ATen 算子要同时对接求导、分解、vmap、DTensor、AOTInductor，PR #153666 改了 21 个文件；只给已有算子加实现时走 `torch/_native/` 的覆盖，过 OpInfo 测试即可。
5. **评审**：vLLM 的层目录有负责人，`/csrc`、`_custom_ops.py` 与 CUDA 平台文件没有；PyTorch 由 `merge_rules.yaml` 决定，改公共契约的 PR 落到核心维护者。#69135 自动请了 12 位负责人，批准的是 mamba 层的负责人 ZJY0516，410 行的 kernel 源码没有指定负责人。
6. **从实验到默认、从默认到弃用，在代码上都是改一行配置**：试用实验实现时，不支持当前硬件的实现会被悄悄跳过，要用 DEBUG 日志确认过滤后的列表。贯穿例子的融合 pass 由 `enable_norm_fusion` 决定，默认配置下不运行，因为两个算子都是原语时 Inductor 融得更快。
7. **弃用**：vLLM 的三段式流水线只覆盖用户可见的开关，不覆盖 kernel；删除版本写在字符串里，过期没人提醒。PyTorch 的兼容性检查把豁免写成带日期的条目，core 算子不许豁免，被删的算子默认当作 core。两次走完的弃用：`gptq_marlin_24` 在 v0.14 默认报错、v0.16 删除，没有替代，迁移就是换模型；`torch.cholesky` 的警告里写好了逐字可替换的写法，五年后删除时留下一个只会报错的同名函数。vLLM IR 自己的弃用（PR #63371）还在进行：先让 `--ir-op-priority` 打警告、功能不变，后续按「迁走模型层的调用 → 改写融合 pass 的模式 → 删 `vllm/ir`」的顺序拆；警告里写的删除版本 v0.34.0 已过，v0.35.0 里参数和代码都还在。
8. **删除**：准入时加了什么，删除时就沿引用链倒着删什么。测试和基准也是调用者，它们会让一个没人用的 kernel 一直显得是活的；删除的成本取决于引用它的地方有多少。`gptq_marlin_24` 准入时 18 个文件、删除时 20 个，按名字只搜得到 11 个，其余要顺着目录、`import` 和类名找；删条件块时还要看块里有没有别的算子。

**落地顺序**：

1. 提一个新 kernel：先写参考实现，再选接法；测试写两层，一层直接比 kernel，一层经过模型的层，并断言真的走到了新 kernel；提交带 `Signed-off-by`，跑 `pre-commit run --all-files`；
2. PR 描述里贴目标硬件上的算子计时和端到端结果，把分支更新到最新的 `main`，请维护者评论 `/ci run`；
3. 覆盖不全或收益不确定的，先用开关挂在实验状态；进默认是另一个 PR，带上基准；
4. 退场时先定用户可见的开关怎样走弃用流水线，再在删除 PR 里按准入时的文件清单加 `git grep` 找全引用，测试和基准改指向替代实现。

## 十、自测

1. 你给一个层加了新 kernel，用条件函数决定走不走，测试比对「加了新 kernel 的层」和「原来的层」，全部通过。为什么这还不能说明新 kernel 是对的？该怎么改测试？

   <details markdown="1"><summary>答案</summary>
   测试造的张量可能不满足条件（比如数据类型是 fp32，而条件要求 bf16），两边都走了原来那条路，比对必然通过。要在比对之前断言条件函数为真，再想办法强制另一边走旧路。#69135 就是这样做的：先 `assert gdn_prefill_conv_supported(...)`，旧路那边给卷积加一个全零的 bias，数值不变、条件不满足。
   </details>

2. #69135 的测试要求卷积状态逐位相同（容忍度为 0），q、k 却允许 `atol=0.0125`。为什么不统一成一个容忍度？

   <details markdown="1"><summary>答案</summary>
   卷积状态是最后几个输入的原样拷贝，没有浮点运算，任何差异都说明拷错了位置，应该要求逐位相同。q、k 经过卷积、SiLU 和归一化，两个实现的中间精度与 SiLU 的近似写法不同，bf16 下会有舍入差异。统一成 0，正确的 kernel 也过不了；统一成 0.0125，状态拷错的小错误会被放过。
   </details>

3. PyTorch 里一个已有的非 core 算子 schema 是 `foo(Tensor x) -> Tensor`。改成 `foo(Tensor x, int k) -> Tensor`，兼容性检查过不过？改成 `foo(Tensor x, int k=1) -> Tensor` 呢？改成 `foo(Tensor input) -> Tensor` 呢？

   <details markdown="1"><summary>答案</summary>
   第一种不过：新参数没有默认值。第二种通过：新参数加在后面且有默认值。第三种不过：原有参数的名字从 `x` 变成了 `input`。不过的两种要么改回来，要么在 allowlist 里加一条带有效期的豁免（非 core 才有效）。
   </details>

4. 要从 PyTorch 里删掉一个非 core 的 ATen 算子 `aten::bar`，allowlist 条目该怎么写？为什么不写第四个元素会失败？

   <details markdown="1"><summary>答案</summary>
   `("aten::bar", datetime.date(9999, 1, 1), None, True)`（日期按需要的豁免期写）。删掉之后新版本里查不到这个算子，脚本拿不到它的标签，`is_core_aten_op` 保守地返回真；core 算子的豁免无效，于是仍按 BC 检查、找不到同名 schema、记为 broken。第四个元素 `True` 声明它不是 core，豁免才生效。
   </details>

5. CUDA PagedAttention kernel 的最后一个包内调用者在哪天消失，kernel 在哪天被删？这段时间里是什么让它一直被编译和测试？

   <details markdown="1"><summary>答案</summary>
   2025-11-28（PR #28043 删掉 V0 遗留的 `paged_attn.py`）；2026-07-02（PR #47361），随 v0.25.0 发布，相隔约七个月。这段时间里 `CMakeLists.txt` 的 `VLLM_STABLE_EXT_SRC` 仍列着它的两个 `.cu` 文件，所以每次构建都编译它；`tests/kernels/attention/test_attention.py` 和 `benchmarks/kernels/benchmark_paged_attention.py` 仍在调用它。
   </details>

6. H100、vLLM v0.35.0 默认的 O2、开编译，服务一个按张量静态量化的 FP8 Llama，`fused_add_rms_norm_static_fp8_quant` 会被调用吗？加上 `--compilation-config.custom_ops '["none", "+rms_norm"]'` 之后呢？

   <details markdown="1"><summary>答案</summary>
   默认不会：`custom_ops` 为 `none`，`rms_norm` 与 `quant_fp8` 的 `CustomOp` 都没打开，`rms_norm` 的候选列表首项是 `native`，`enable_norm_fusion` 为假，`fuse_norm_quant` 关闭，融合由 Inductor 完成。打开 `rms_norm` 的 `CustomOp` 后，第一项条件成立，`enable_norm_fusion` 为真，`RMSNormQuantFusionPass` 运行，「`fused_add_rms_norm` 后接静态 FP8 量化」被换成这个 kernel。
   </details>

7. 在 vLLM v0.15.0 上启动一个 `config.json` 里 `checkpoint_format` 为 `marlin_24` 的 GPTQ 模型，不加任何量化参数，会发生什么？要让它跑起来该加什么？换到 v0.16.0 呢？

   <details markdown="1"><summary>答案</summary>
   `GPTQMarlin24Config.override_quantization_method` 把量化方案识别成 `gptq_marlin_24`，它在 `DEPRECATED_QUANTIZATION_METHODS` 里，`_verify_quantization` 末尾抛 `ValueError`，提示加 `--allow-deprecated-quantization`；加上之后只打一条弃用警告，照常运行。v0.16.0 里 kernel、配置类和这个方案名都已被 #32688 删掉，加参数也没用，只能留在 v0.15 或换一个不带 2:4 稀疏的模型。
   </details>

8. 要从 vLLM 里删掉一个量化 kernel `foo_gemm`。在删除前的提交上 `git grep -l foo_gemm` 列出了 6 个文件，删掉它们就够了吗？`vllm/_custom_ops.py` 里有一个 `if hasattr(torch.ops._C, "foo_gemm"):` 条件块，能直接整块删吗？

   <details markdown="1"><summary>答案</summary>
   不够。按名字搜找不到不含这个字符串的文件：kernel 同目录的头文件、只写了 `.cu` 路径的 `CMakeLists.txt`、名字不同的测试工具、只引用 Python 类名的调用方。`gptq_marlin_24` 删除时按名字只找到 20 个文件中的 11 个。条件块也不能直接整块删：要先看块里登记了哪些 Fake 实现，`gptq_marlin_24_gemm` 的块里还有另外 9 个算子的 Fake 实现，整块删掉会让 `torch.compile` 追踪 AWQ、Machete 等模型时失败，要把它们挪到各自的条件下。
   </details>

[^q0]: 以 vLLM v0.35.0 为准，依次是：一、Day-0：在模型代码里用 PyTorch 原语写出这个计算并跑通，它是语义定义和回退；二、契约：给 kernel 写 schema 并注册，返回张量的要有 Fake 实现，用 `opcheck` 核对；三、接线：在 `CustomOp` 的平台分支、层里的条件函数、编译 pass 三种接法里选一种；四、测试：kernel 按容忍度与参考实现比对，再经过模型的层比一次，并断言真的走到了新 kernel。到这里，默认不选、要显式打开的就是实验状态；五、默认：在目标硬件上量出算子和端到端的收益（贴在 PR 里，不在 CI），由维护者批准，条件函数、平台默认值或优化级别的默认值把它选上，这时才算进入稳定集合。收益清楚、回退现成的 kernel 可以一个 PR 走完，例如 #69135。贯穿例子 `fused_add_rms_norm_static_fp8_quant` 用的是编译 pass：kernel、schema、融合 pass 与测试由 PR #9138 一次带进，它的语义由 pass 里匹配的原语组合给出，启用由 `PassConfig` 的开关决定。进 PyTorch 则要改 `native_functions.yaml`、求导、分解、OpInfo 等十几处，且只有带 `core` 标签才算进入稳定算子集。详见[第二章](#二五个状态与关口)、[第三章](#三进入-vllm三种接法与一个新-kernel-要交的东西)、[第六章](#六从实验到默认)。

[^q1]: 一个内部实现可以删的条件是：默认路径不用它，任何配置都不再把它换进来，测试和基准都有替代去处。vLLM 的弃用政策不覆盖 kernel，满足条件后可以在一个提交里删掉（CUDA PagedAttention：2025-11-28 最后一个包内调用者消失，2026-07-02 删除，随 v0.25.0 发布）；它对用户可见的开关（环境变量、命令行参数）要走三段流水线：标弃用并写明删除版本、下一个小版本默认关闭、再下一个小版本删除，补丁版本不许删。例如量化方案 `gptq_marlin_24`：2024-05 随 #4790 进入，2026-01 的 #31688 让它在 v0.14.0、v0.15.0 默认报错（`--allow-deprecated-quantization` 可重新打开），#32688 删除，随 v0.16.0 发布；它没有替代 kernel，调用方的迁移就是换不带稀疏的模型。删的时候沿准入链倒着拆：Python 包装、schema 与注册、C++ 声明、kernel 源文件、`CMakeLists.txt` 里的源文件条目，测试与基准改写或删除。PyTorch 删一个 ATen 算子还要在兼容性检查的 allowlist 里加带日期的豁免，非 core 算子要声明「不是 core」，core 算子不能豁免。`torch.cholesky` 是一例：v1.9 起警告里写好替换写法，v2.14.0 删除，allowlist 加两条永久豁免，并留一个只会报错、给出迁移说明的同名函数。详见[第七章](#七弃用先移出默认再按版本删开关)、[第八章](#八删除沿引用链倒着拆)。

[^q2]: 自动执行的有三类：DCO 与 pre-commit 每次推送都跑；`tests/kernels/` 下的测试按容忍度把新 kernel 与参考实现比对，由 `.buildkite/test_areas/kernels.yaml` 里对应的步骤执行，只在它列出的路径改动时触发，而且新提交要有人评论 `/ci run` 才开始；写了 `opcheck` 的测试还会核对 schema、Fake 实现与真实实现一致。但测试写没写、写得够不够，没有机器检查。靠人的是性能：`benchmarks/kernels/` 不在任何 CI 步骤里，结果要作者自己跑、评审者判断；CI 没有的硬件（例如 #69135 里只给 sm_103a 编译的那一段）也要作者自己跑测试。详见[第三章](#三进入-vllm三种接法与一个新-kernel-要交的东西)。

[^q3]: 因为 core ATen 算子集是给编译器后端和 `torch.export` 的接口承诺：所有其他 ATen 算子都分解成它们，一个后端只实现这一组就能跑任何可导出的模型，它们的 schema 一旦不兼容，所有后端和已导出的模型都受影响。`check_forward_backward_compatibility.py` 的注释引用了 core ATen 算子集的兼容性政策，`check_bc` 对命中 allowlist 的 core 算子仍做兼容性检查；被删掉的算子查不到标签时也保守地当作 core，除非 allowlist 条目用第四个元素声明它不是。详见[第四章](#四进入-pytorch一条-native_functionsyaml-条目)、[第七章第 4 节](#4-pytorch-的兼容性检查与-allowlist)。

[^q4]: 因为它还有调用者。`fuse_norm_quant` 在 O1 以上由 `enable_norm_fusion` 决定：只有 `rms_norm` 或 `quant_fp8` 的 `CustomOp` 打开、或 `rms_norm` 候选列表首项不是 `native` 时，`RMSNormQuantFusionPass` 才运行并把它换进图里。默认配置下三项都为假，融合由 Inductor 完成；但部署者显式配置手写 kernel、块量化 FP8 权重自动打开 `quant_fp8`、ROCm 上开 AITER 的 FP8 线性层时，图里已经有一个 Inductor 看不进去的手写算子，这时手写的融合 kernel 仍然是最快的选择。等这些配置也不再需要手写的量化 kernel，它才能删。详见[第六章第 3 节](#3-贯穿例子的启用条件)、[第八章第 4 节](#4-贯穿例子什么时候能删)。

[^q5]: 两个。按 `docs/contributing/deprecation_policy.md`：在 v0.Y.0 标为弃用、警告里写明删除版本，旧名字仍然生效；v0.(Y+1).0 默认关闭、用了报错但可以重新打开；v0.(Y+2).0 才能删，补丁版本不许删。`VLLM_TRITON_ATTN_USE_TD` 没有按这个做：旧名字从改名起（v0.26.0）就被忽略，警告里写的删除版本 v0.25 比这还早，实际到 v0.29.0 才删。详见[第七章](#七弃用先移出默认再按版本删开关)。
