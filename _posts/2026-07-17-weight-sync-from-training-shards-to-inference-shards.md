---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（04）：权重同步——从训练分片到推理分片"
subtitle: "Weight Synchronization: From Training Shards to Inference Shards"
tags: [RL, verl, vLLM, Megatron, NCCL, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-07-17
---

> **更新 @2026-12-30**：源码与配置按 verl v0.10.0、vLLM v0.35.0 核对。差别最大的是跨机全量同步：新增 `sharded_nixl` 后端，每个训练 rank 直接写给需要它的推理 worker，不再先收齐到 rank 0（[第五章](#五不收齐每个训练-rank-直接写)）；NCCL 后端默认让 rank 0 同节点的训练卡一起转发。另有两项较新的公开进展：1T 级模型几秒完成同步（[第五章第 5 节](#5-公开结果1t-级模型几秒换完权重)），跨集群经对象存储发增量（[第七章第 5 节](#5-跨集群经对象存储发增量)）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

一步 RL 有两次同步：样本从推理引擎进训练器（[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)），新权重从训练器回推理引擎。这一篇讲后一次，**同步 ②**：每一步训练结束，优化器改完了参数，推理引擎里的那份权重就旧了，要换成新的。

听起来是一次拷贝：8B 模型 32 GB（verl 的 FSDP 训练侧默认按 fp32 发），NVLink 一秒以内，InfiniBand 几秒。但两边的权重**不是同一个形状的东西**：

- **训练器里**：FSDP 按第 0 维切成 64 份的 DTensor，或者 Megatron 的 TP = 4 × PP = 8 × EP = 32 分片；Q、K、V 三个矩阵融合成一个，专家可以堆成一个大张量，名字是 `decoder.layers.3.self_attention.linear_qkv.weight`。
- **推理引擎里**：vLLM 按 TP = 8 切的分片，专家按 EP = 32 分到各卡，可能是 FP8 再加一组 128 × 128 的块缩放，名字是 `model.layers.3.self_attn.qkv_proj.weight`。

所以同步是两件事：**布局**，怎样从一种切法变成另一种；**传输**，字节从哪张卡到哪张卡、走哪条链路。最直接的做法是先把每个参数收成完整张量，再从一个 rank 发出去。它在小模型上够用，在大模型上慢在「全部字节经过一个点」：

| 模型与训练侧 | 收齐，经 rank 0 广播 | 换一种做法 |
|---|---|---|
| 235B MoE，VeOmni（fp32） | 246–266 秒 | 只传变化的位置（`delta_sharded`）：11–15 秒 |
| 235B MoE，Megatron（bf16） | 21.7 秒 | 每个训练 rank 直接写自己那片（`sharded_nixl`）：6.35 秒 |

Table: 235B 模型一次同步的实测：同一行里机器和链路相同，两行之间不能互相比（verl 文档）

同一行里链路没有变，差距来自一个设计决定：**谁持有完整张量**。

本篇的核心问题：

> **训练器是 Megatron TP=4、PP=8、EP=32 的 671B MoE，推理引擎是 vLLM TP=8、DP=4、EP=32 的 FP8 副本，两边在不同机器。一次同步要做哪几步映射、传多少字节、走哪条链路、至少几秒？[^q0] 增量同步能省多少？[^q1]**

版本：verl v0.10.0（`verl/checkpoint_engine/`、`verl/workers/rollout/vllm_rollout/`、`docs/advance/delta_weight_sync.md`、`docs/advance/sharded_nixl_weight_sync.md`）、vLLM v0.35.0、Megatron Core 0.21.0 与 Megatron-Bridge v0.8.0。带宽按 H100 节点：NVLink 450 GB/s 单向、每卡一张 400 Gb/s ConnectX-7（50 GB/s）、PCIe pinned 25 GB/s。

## 一、总览

本篇跟着一个参数走：先把两边的名字和切法对上，再把它送过去。第四章是默认的路，后面三章各去掉它的一项代价：第五章去掉「全部字节经过一个点」，第六、七章去掉「每次都发全部字节」。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：名字、切法对上之后，先走默认的路，再去掉它的两项代价，最后算秒数、讲怎样安全地换
flowchart TB
    C2["<b>名字与形状（第二章）</b><br/>• Megatron、HF、vLLM 三套命名<br/>• QKV 交错怎样拆开<br/>• MoE 与 MLA 的特殊之处"]
    C3["<b>切法（第三章）</b><br/>• 同一个参数的三种样子<br/>• 专家在两边怎样分组"]
    subgraph G["完整张量在哪里出现"]
        C4["<b>默认的路：收齐、分桶、发送（第四章）</b><br/>• 一个桶里装着什么，双缓冲怎样重叠<br/>• CUDA IPC、NCCL、NIXL 环、CPU 中转<br/>• 慢在哪：全模型经过 rank 0"]
        C5["<b>不收齐：每个训练 rank 直接写（第五章）</b><br/>• 两边的切片求交集，得到写入计划<br/>• 瓶颈转到推理侧装桶<br/>• 1T 级模型几秒换完的公开结果"]
        C4 -->|"不想经过 rank 0"| C5
    end
    subgraph H["少发一些字节"]
        C6["<b>量化与 LoRA（第六章）</b><br/>• 推理侧是 FP8：训练侧量化，scale 一起传<br/>• LoRA：只传 adapter"]
        C7["<b>只传变化：增量同步（第七章）</b><br/>• bf16 下 97% 以上的参数一步不变<br/>• 每个 rank 对自己的分片做 diff<br/>• 跨集群，经对象存储发增量"]
        C6 -->|"仍发全部参数"| C7
    end
    C8["<b>一次同步多少秒，选哪种（第八章）</b><br/>• 8B 到 671B，标明实测、估算还是外推<br/>• 同步频率与空转<br/>• 选择表"]
    C9["<b>推理引擎怎样安全地换权重（第九章）</b><br/>• 暂停、原地换、失败怎么办<br/>• 权重之外的权重<br/>• 校验与版本号"]
    C2 -->|"名字对上，切法不同"| C3
    C3 -->|"怎样换一种切法"| C4
    C5 -->|"仍发全量"| C6
    C7 -->|"合起来要几秒"| C8
    C8 -->|"确认没换错"| C9
    classDef a fill:#e3f2fd,stroke:#1565c0;
    classDef b fill:#fff8e1,stroke:#f9a825;
    classDef c fill:#e8f5e9,stroke:#2e7d32;
    classDef d fill:#f5f5f5,stroke:#616161;
    class C2,C3 a;
    class C4,C5 b;
    class C6,C7 c;
    class C8,C9 d;
```

**说明**：

- **名字与形状**：训练器、HF、推理引擎三套命名，融合的 QKV、gate / up 和堆叠的专家要拆开映射（[第二章](#二名字与形状三套命名怎样对上)）。
- **切法**：训练侧按行切，推理侧按列切，推理 rank 要的一块散在所有训练 rank 手里（[第三章](#三切法同一个参数在两边怎样切)）。
- **默认的路**：逐个参数收成完整张量，装进固定大小的桶，从 rank 0 发出去；峰值显存只有几 GB，但全部字节经过一个点（[第四章](#四默认的路收齐分桶发送)）。
- **不收齐**：每个训练 rank 算出自己手里的哪几段是谁要的，直接写过去（[第五章](#五不收齐每个训练-rank-直接写)）。
- **量化与 LoRA**：推理侧是 FP8 时字节减半，但多一样必须一起传的东西：scale；LoRA 只传 adapter（[第六章](#六量化与-lora换成更小的权重发)）。
- **增量同步**：每个 rank 只对自己的分片做 diff，只传变化的位置（[第七章](#七只传变化增量同步)）。
- **秒数与选择**：各种规模下全量、直写、增量、共置各要几秒，异步下多久同步一次（[第八章](#八一次同步多少秒选哪种)）。
- **安全地换**：同步期间推理引擎上的请求怎么办，换到一半失败怎么办，权重之外还要同步什么（[第九章](#九推理引擎怎样安全地换权重)）。

### 1. 默认的路是一条流水线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：默认的一次权重同步：布局产出一个 (name, tensor) 流，传输把流送到推理引擎
flowchart TB
    SRC["<b>起点：训练器里的权重</b><br/>• Megatron 的 TP / PP / EP 分片，或 FSDP 的 DTensor<br/>• 名字形如 decoder.layers.3.self_attention.linear_qkv.weight"] --> LAY["<b>布局：换成推理侧认识的名字和形状（第二、三章）</b><br/>• 分片 all-gather 成完整参数<br/>• 拆交错的 QKV、拆 gate / up、专家逐个拆开"]
    LAY --> IFACE["<b>两半之间的接口</b><br/>一个 (name, tensor) 生成器：HF 命名、完整形状"]
    IFACE --> TRANS["<b>传输：把流送到每张推理卡（第四章）</b><br/>• 装进 2048 MB 的桶，满了就发<br/>• 同卡走 CUDA IPC，跨机走 NCCL、RDMA 或 CPU 中转"]
    TRANS --> DST["<b>终点：推理引擎里的权重</b><br/>• load_weights 按名字找到目标张量，取自己那片<br/>• 收尾：清 prefix cache、记下权重版本号"]
    classDef side fill:#f5f5f5,stroke:#616161;
    classDef half fill:#e3f2fd,stroke:#1565c0;
    classDef iface fill:#fff8e1,stroke:#f9a825;
    class SRC,DST side;
    class LAY,TRANS half;
    class IFACE iface;
```

**说明**：

- **接口是一个流**，不是一个文件或一张表。生成器是懒的：一个参数收齐、装进桶、发走、释放，再取下一个，所以峰值显存与模型大小无关。
- **两半互不相识**。checkpoint engine（verl 里管传输的模块）只管把流分桶送到对面，不知道训练侧是 FSDP 还是 Megatron；训练引擎只管产出流，不知道对面是 vLLM 还是 SGLang。同一套传输代码因此能服务 FSDP / Megatron / VeOmni 等训练后端与 vLLM / SGLang / TRT-LLM 三种推理后端。
- **代价写在接口的定义里**：流里的张量「形状完整」，走这个接口就必须先收齐。`sharded_nixl` 与 `delta_sharded` 绕开了它：这两个后端声明 `send_weights_takes_engine = True`，`send_weights` 收到的是训练引擎本身，由它们自己去取每个 rank 的本地分片。

### 2. 四种做法，671B 各要几秒

| 做法 | 瓶颈在哪 | 671B 的一次同步 |
|---|---|---|
| 收齐，rank 0 广播（`nccl`） | rank 0 一个源头，全模型都要先在它那里收齐 | 推理侧 FP8：单张网卡理论 13 秒（50 GB/s），按有效带宽估算 30–80 秒 |
| 收齐，经 CPU 中转 + P2P（checkpoint-engine） | 训练侧 offload 与节点内广播 | 20–30 秒量级（MoonshotAI 报告 1T 模型在几千张 GPU 上约 20 秒） |
| 分片直写（`sharded_nixl`） | 没有单点，所有训练卡的网卡一起发；瓶颈转到推理侧装桶 | 推理侧 bf16：外推 8–9 秒；verl v0.10.0 不支持 FP8 的推理侧 |
| 增量（`delta_sharded`） | 每个 rank 对自己那片做 diff，再稀疏 gather | 推理侧 bf16：外推 12–15 秒，几乎不随模型变大；同样不支持 FP8 |

Table: 四种做法的瓶颈与 671B 一次同步的量级（算法见第八章）

所以在 verl v0.10.0 里，推理侧选不选 FP8 不只决定显存，也决定能走哪条同步路径：FP8 副本只能走「收齐、量化、发出去」的全量路径，bf16 副本才能用分片直写和增量。这是这一版实现的限制，不是原理上做不到，已有对 FP8 推理侧直接发送的公开实现（[第五章第 5 节](#5-公开结果1t-级模型几秒换完权重)）。

训练器和推理引擎在同一张卡上（共置）时走 CUDA IPC，在不同机器上（分离）时走网络。两种本篇都讲，秒数以跨机为主；共置、分离、异步各用哪条路见[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)。

### 3. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 名字与形状 | HF、Megatron、vLLM 的融合权重怎样映射，MoE 与 MLA 特殊在哪 |
| 三 | 切法 | 同一个参数在两边怎样切，为什么不能直接共享显存 |
| 四 | 默认的路 | 怎样收齐，桶里装着什么，走哪条链路，慢在哪 |
| 五 | 不收齐 | 每个训练 rank 怎样知道该写给谁、写到哪 |
| 六 | 量化与 LoRA | FP8 的 scale 怎么算、在哪量化，adapter 有多大 |
| 七 | 增量同步 | 为什么多数字节一步不变，怎样只传变化的 |
| 八 | 秒数与选择 | 8B 到 671B 各要几秒，多久同步一次，选哪个后端 |
| 九 | 安全地换权重 | 什么时候能换、失败怎么办、漏了什么、版本怎样记 |
| 十 | 小结 | 要点、速查表、落地顺序 |
| 十一 | 自测 | 6 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、名字与形状：三套命名怎样对上

### 1. 三套命名

同一个 Llama / Qwen / DeepSeek 层，在三个地方长得不一样：

| 部件 | HF（checkpoint 的格式，也是中间语言） | Megatron Core（训练器） | vLLM 内部 |
|---|---|---|---|
| 注意力 | `model.layers.3.self_attn.q_proj.weight`<br/>`model.layers.3.self_attn.k_proj.weight`<br/>`model.layers.3.self_attn.v_proj.weight` | `decoder.layers.3.self_attention.linear_qkv.weight`：Q、K、V 交错融合成一个 [h + 2·h_kv, d] 的矩阵 | `model.layers.3.self_attn.qkv_proj.weight`：Q、K、V 顺序拼接 |
| MLP | `model.layers.3.mlp.gate_proj.weight`<br/>`model.layers.3.mlp.up_proj.weight` | `decoder.layers.3.mlp.linear_fc1.weight`：gate 与 up 拼接 | `model.layers.3.mlp.gate_up_proj.weight` |
| 专家 | `model.layers.3.mlp.experts.17.down_proj.weight` | `decoder.layers.3.mlp.experts.linear_fc2.weight17`，或 GroupedGEMM 的堆叠张量 [E_local, ...] | `model.layers.3.mlp.experts.routed_experts.w2_weight[17]`：堆叠成 [E, ...] 的一个大张量 |

Table: 同一层在 HF、Megatron Core、vLLM 里的三套命名

三点差别：

1. **融合**：Megatron 把 QKV、gate / up 各融合成一个矩阵。QKV 是按注意力组**交错**的，不是顺序拼接。
2. **专家堆叠**：Megatron 的 GroupedGEMM 与 vLLM 的 FusedMoE 都把本地专家堆成一个张量，但堆的是各自 EP 分组下的本地专家，顺序与编号不同。
3. **量化多出来的张量**：推理侧 FP8 的块缩放、MXFP4 的 `weight_scale` 是训练侧根本没有的（[第六章](#六量化与-lora换成更小的权重发)）。

所有映射都以 **HF 命名 + HF 形状**为中间语言：训练侧把自己的分片翻译成 HF 张量流；推理侧的 `load_weights()` 本来就会读 HF checkpoint，自带 HF → 内部的映射（vLLM 里 Qwen3、Llama 这些模型类的 `hf_to_vllm_mapper`，DeepSeek-V3 仍是 `load_weights` 里的 `stacked_params_mapping`）。于是训练侧只需要做 Megatron → HF 这半程。

![同一层的参数在 Megatron Core、HF、vLLM 里的名字、形状与映射](/img/in-post/weight-sync-three-naming-schemes.svg)

**说明**：

- 形状取 Qwen3-32B 的第 3 层：隐藏维 5120，64 个 q 头、8 个 query group、头宽 128，所以 `linear_qkv` 的第 0 维是 8192 + 2 × 1024 = 10240。图里都是未按 TP 切分的完整形状。
- `linear_qkv` 的行按 query group 交错：每组 8 个 q 头、1 个 k 头、1 个 v 头，共 8 组。vLLM 的 `qkv_proj` 是 Q、K、V 三整块顺序拼接。两者形状相同、行序不同。
- 左半段由 Megatron-Bridge 的映射表在训练侧做：拆 QKV 的是 `QKVMapping`，拆 gate / up 的是 `GatedMLPMapping`，改名的是 `AutoMapping`。
- 右半段由 vLLM 的 `load_weights()` 在推理侧做：`hf_to_vllm_mapper` 把 `q_proj` / `k_proj` / `v_proj` 写进 `qkv_proj` 的三段，把 `gate_proj` / `up_proj` 写进 `gate_up_proj` 的两段。

### 2. 交错的 QKV 怎样拆开

GQA（grouped-query attention）里几个 q 头共用一对 k、v 头，这样一组叫一个 query group。Megatron 把同一组的 q、k、v 放在一起，因为 TP 就按组切：一个 rank 拿到几个完整的组，本地就能算注意力。取 2 个组、每组 2 行 q 加 1 行 k 加 1 行 v，共 8 行：

![同样 8 行权重在 Megatron、HF、vLLM 里的顺序：交错、三个独立矩阵、顺序拼接](/img/in-post/weight-sync-qkv-interleave.svg)

**说明**：

- Megatron 的 8 行是 `q0 q1 k0 v0 | q2 q3 k1 v1`。按「前 4 行是 q、接着 2 行 k、2 行 v」顺序切，会把 `k0 v0` 当成 q 的后两行：形状完全对，内容是错的，而且不报错。
- 正确的拆法是先还原出「组」这一维：`[8, d] → [2 组, 4 行, d]`，每组取前 2 行、第 3 行、第 4 行，再分别拼起来。
- **为什么要先收齐再拆**：TP = 2 时虚线上下各归一个 rank，HF 的 `q_proj` 是 `q0 q1 q2 q3`，横跨两个 rank。两种切法方向不同，一个 rank 单独交不出完整的 `q_proj`。
- 换成 Qwen3-32B：8 个组，每组 8 个 q 头、1 个 k 头、1 个 v 头，头宽 128，每组 1280 行，共 10240 行。

### 3. Megatron-Bridge 的映射表

Megatron → HF 这半程在 verl 里由 **Megatron-Bridge**（NVIDIA 维护，verl 的 Megatron 后端唯一支持的转换层）完成：每个模型家族一张映射表，每条是「一个（或一组）Megatron 参数 → 一个（或一组）HF 参数」加一个转换函数。

| 映射类型 | 例子 | 转换 |
|---|---|---|
| 一对一 | layernorm.weight → input_layernorm.weight | 改名 |
| 一对多（拆） | linear_qkv → q_proj, k_proj, v_proj | 按 query group 交错 → 顺序，切成三块 |
|  | linear_fc1 → gate_proj, up_proj | 沿第 0 维切两半 |
| 多对一（合） | （反向加载时用） |  |
| 专家 | experts.linear_fc1.weightE → experts.E.gate_proj / up_proj | 先按本地专家编号 → 全局编号，再拆 |
| TP 感知 | 列并行 / 行并行的参数按 TP 维 all-gather 后再拆 | HF 的一个 `q_proj` 横跨几个 TP rank，先收齐才交得出完整的 |

Table: Megatron-Bridge 映射表的映射类型

映射表覆盖 TP 与 EP 的组合和 Mamba 混合架构这样的新层类型（`GatedMLPMapping`、`FusedExpertMapping`、`MambaInProjMapping` 等）。每种新模型都要补这张表，这是接一个新模型进 RL 训练时最常见的工作量。

### 4. MLA、共享专家与 dense 层

**MLA**：DeepSeek 的注意力把 K / V 压成一个低秩的 `kv_a_proj`（$$d_c = 512$$）加 `kv_b_proj`，Q 也有 `q_a` / `q_b` 两段。vLLM 为了 decode 效率会把 `kv_b_proj` 吸收进 Q / O 投影（weight absorption），这是加载时做的**推理侧变换**。权重同步只需送 HF 形状的 `kv_b_proj`，vLLM 自己重新吸收；代价是 `load_weights` 之后多一段推理侧的计算，每次同步都要重做，而且吸收后的张量不在 HF 命名里。

**共享专家与 dense 层**：DeepSeek-V3 前 3 层是 dense MLP（multi-layer perceptron，多层感知机），后面每层有 1 个共享专家，这些和注意力一样按 TP 切。同一个模型里两类参数并存，映射表要分别覆盖。

> [!NOTE] Java 经验参照：两边的类定义不一样
>
> 把一个对象从一个进程送到另一个进程，而两边的类定义不同、中间要一层手写的 DTO 转换——这件事 Java 工程师很熟。不成立的地方在于「写错了会不会被发现」：Java 的序列化格式是自描述的，字段带名字或 tag，少一个字段、类型对不上，反序列化当场抛异常。这里传过去的是裸字节加一份双方约定好的 meta，名字映射错了、交错的 QKV 拆错了顺序、专家编号算偏了一位，接收方照样把字节写进某个张量里——**不报错，只是下一步生成出来的是乱码**。所以权重换得对不对要靠[对账](#5-怎样确认换对了)（逐张量校验和、同一个 prompt 上贪心生成逐字节比较），而不是靠异常。

## 三、切法：同一个参数在两边怎样切

### 1. 一个参数的三种样子

名字对上之后，切法还是不同。以 Qwen3-32B 的 `o_proj.weight` 为例，训练侧 FSDP2 用 8 个 rank，推理侧 vLLM 用 TP = 8：

![同一个权重参数的三种样子：FSDP2 的行分片、完整张量、vLLM 的列分片](/img/in-post/weight-sync-one-param-three-forms.svg)

**说明**：

- 例子是 Qwen3-32B 的 `o_proj.weight`：`[5120, 8192]`。训练侧按 verl 默认的 fp32 存，5120 × 8192 × 4 字节 = 167.8 MB，8 等分后每片 21.0 MB；推理侧是 bf16，每个 TP 分片 5120 × 1024 × 2 字节 = 10.5 MB。
- FSDP2 的 `Shard(0)` 沿第 0 维切，每个训练 rank 持有连续的 640 行；vLLM 里 `o_proj` 是 `RowParallelLinear`，沿第 1 维切，每个 TP rank 要 1024 列。
- 推理 rank 6 要的 1024 列（橙色）在 8 个训练 rank 手里各有一块 `[640, 1024]`，没有哪个训练 rank 能单独给出，所以先 all-gather。
- 完整张量逐个出现：`full_tensor()` 让 8 个训练 rank 各得一份，装桶发走后释放；推理 rank 收到完整张量，`load_weights()` 用 `narrow` 只拷自己那一条，拷进 bf16 参数时转精度。
- `q_proj` 在 vLLM 里按头切，也是第 0 维，但要和 k、v 一起装进 `qkv_proj`，同样先经过完整的 HF 张量。

### 2. 为什么推理引擎不能直接用训练器的那块显存

就算两边在同一张卡上，也不能让 vLLM 直接指向训练器的参数，四处不同挡在中间：

1. **切的方向不同**：FSDP 按行，vLLM 的 `o_proj` 按列。同一张卡上的两片只有一小块重叠。
2. **精度不同**：verl 的 FSDP 训练侧默认 fp32，Megatron 训练侧 bf16，推理侧 bf16 或 FP8。
3. **融合方式不同**：一边交错，一边顺序拼接。
4. **训练侧还要用它**：优化器原地更新这份参数，推理引擎不能一边读一边被改。

最简单的解法是训练侧收成完整的 HF 张量，推理侧按自己的规则切。「完整」只是逐参数的：一次只有一个参数是完整的，发走就释放。[第四章](#四默认的路收齐分桶发送)讲这条路。

### 3. 路由专家：每个专家本来就完整，只是分组不同

MoE 的路由专家按 EP 切：切的是「谁拿哪几个专家」，单个专家的矩阵不切开（expert TP = 1 时）。取 8 个专家，训练侧 EP = 4，推理侧 EP = 2：

![8 个专家从训练侧 4 个 rank、每个 2 个，变成推理侧 2 个 rank、每个 4 个](/img/in-post/weight-sync-expert-regroup.svg)

推理 rank 0 要专家 0–3，从训练 rank 0、1 各拿两个就齐了，用不着任何人持有全部 8 个。

本篇核心问题里的 671B（DeepSeek-V3 规格：61 层，58 层 MoE，每层 256 个路由专家）是同样的事：

- **训练侧**：EP = 32，每个 rank 每层 8 个专家；PP = 8 又让它只有八分之一的层。
- **推理侧**：EP = 32，每张卡也是每层 8 个专家，但没有 PP，要**全部层**的。
- 所以一张推理卡要的专家散在 8 个 PP stage 上，每个 stage 各出自己那几层，编号从本地翻译成全局。

专家占这个模型 95% 以上的参数，**这部分天然适合点对点**：持有它的 rank 直接发给需要它的推理 rank 就行。默认的路没有利用这一点，它照样先在 EP 组内把所有专家收齐；[第五章](#五不收齐每个训练-rank-直接写)的直写才用上。

## 四、默认的路：收齐、分桶、发送

### 1. 训练侧怎样收成完整张量

#### 1.1 FSDP

verl 的 FSDP 引擎 `get_per_tensor_param()` 调用 `_get_per_tensor_param()`，不带 LoRA 时的主干：

```python title="verl/workers/engine/fsdp/transformer_impl.py：_get_per_tensor_param()（节选）"
            params = self.module.state_dict()

        params = convert_weight_keys(params, getattr(self.module, "_fsdp_wrapped_module", self.module))
        ...
            device = get_device_id()  # used when fsdp2 set cpu_offload_policy
            per_tensor_param = (
                (
                    name,
                    param.to(device, non_blocking=True).full_tensor() if isinstance(param, DTensor) else param,
                )
                for name, param in params.items()
            )
            per_tensor_param = unfuse_moe_params(per_tensor_param, self.model_config.hf_config.model_type)
```

**说明**：

1. `convert_weight_keys` 把 FSDP 包装后的名字换回 HF 名；括号里是懒生成器，取到哪个参数才 all-gather 哪个；`unfuse_moe_params` 把融合的专家拆成逐专家。推理侧要量化时，外层再套一个 `_rollout_weight_quantizer`（[第六章](#六量化与-lora换成更小的权重发)）。
2. FSDP2 的 `state_dict()` 只拿引用，`full_tensor()` 时才 all-gather，所以峰值是一个参数；FSDP1 要先 `load_fsdp_model_to_gpu` 把整个分片搬上卡再 unshard。
3. FSDP 的分片是「每个参数沿第 0 维切 $$n$$ 份」，与 HF 形状只差一次 concat，**没有 Megatron 那种融合与交错**，这是 FSDP 后端在权重同步上简单得多的原因。
4. `Shard(0)` 的一片在展平后的完整张量里是**连续的一段字节**。`sharded_nixl` 和 `delta_sharded` 都靠这一点在本地算出自己那片的位置，不用通信。

#### 1.2 Megatron

Megatron 多两层：PP 让每个 rank 只有部分层，TP 让每层的参数按列或行切。`get_per_tensor_param()` 经 Megatron-Bridge（`bridge.export_hf_weights()`）对每个 HF 参数做两次集合通信：

![Megatron 导出一个参数：跨 PP 广播，再在 TP 组内 all-gather，四个 rank 最后都有完整张量](/img/in-post/weight-sync-megatron-export.svg)

**说明**：

- **① 跨 PP 广播**（`broadcast_from_pp_rank`）：持有该层的 stage 把分片广播给其他 stage。
- **② TP 组内 all-gather**（`gather_from_tp_ranks`）：收成完整张量，再拆 QKV、拆 gate / up，产出 HF 张量。
- **路由专家**：单个专家本来就完整，第二步换成 EP 组内 all-gather（`gather_from_ep_ranks`），收来的是其他 EP rank 上的专家，再按全局编号改名；expert TP > 1 时前面多一次 TP 内 gather。
- 走这条路时，**每个 rank 都把全部层的完整张量过一遍**，不管自己持有哪几层。

### 2. 完整张量怎样分桶发出去

#### 2.1 一个桶里装着什么

模型有几百到几千个参数张量，大小从几 KB（layernorm）到几 GB（专家堆叠）。逐张量发有两个问题：小张量每次通信都有固定开销，NCCL 一次 collective 几十微秒起，几千个就是几百毫秒；大张量要一次性的完整缓冲。

分桶把张量按顺序装进一块固定大小的缓冲（bucket，verl 默认 `update_weights_bucket_megabytes: 2048`），装不下下一个了就发：

![一个 2048 MiB 的桶：Qwen3-32B 第 0 层七个矩阵加第 1 层的 q 与 k，下面是随桶发出的 bucket_meta](/img/in-post/weight-sync-bucket-layout.svg)

**说明**：

- 桶里只有裸字节，没有名字。接收侧靠 `bucket_meta` 切：从 offset 处取 shape × dtype 那么多字节，就是这个张量。
- q 是 8192 × 5120 × 4 字节 = 160 MiB，也就是上一章 `o_proj` 的 167.8 MB。橙、绿两条窄的是 k 与 v，各 20 MiB。layernorm 只有几十 KB，图里没有画。
- 装到 2040 MiB 时下一个是 20 MiB 的 v，放不下，这个桶就发走，最后 8 MiB 空着（最右的红框）。张量不跨桶，所以桶总有一点装不满，桶越小浪费的比例越高。
- 通信次数 = 模型字节 ÷ 桶大小：8B 按 fp32 的 32 GB 是 15 次，671B FP8 的 671 GB 约 313 次。

比桶还大的单个张量单独走：`_direct_send_large_weight`，或者在 `split_weight_chunks` 里切成多块，接收侧用 `merge_weight_chunks` 拼回（`TensorMeta` 里的 `chunk_offset` / `chunk_size` 就是为此）。

#### 2.2 双缓冲：填、传、装三步重叠

一个桶要经过三步：**填**（gather 张量、拷进桶）、**传**（NCCL / RDMA）、**装**（接收侧切出张量、`load_weights`）。三步用的硬件不同（NVLink 加显存拷贝、网卡、显存拷贝加可能的精度转换），可以重叠。verl 的 NCCL 引擎用**双缓冲**：`send_buf` 填满 → 发起异步广播 → 换到另一块缓冲继续填 → 填满后先等上一个广播完成，再发起这一次。

![双缓冲下的填、传、装（示意，不按比例）](/img/in-post/weight-sync-bucket-double-buffer-pipeline.svg)

两块缓冲轮流用：b0 填完开始传，b1 填进另一块。「传」比「填」慢时，b2 要等 b0 传完、那块缓冲空出来才能开始填（虚线框）。于是「传」一行首尾相接，没有空档：

$$T_{\text{sync}} \approx \text{桶数} \times \max(\text{填}, \text{传}, \text{装}) + \text{首尾各一段}$$

代入下面的动画：5 个桶，填 2 格、传 3 格、装 2 格。传最慢，总共 5 × 3 = 15 格，加上开头填第一桶的 2 格、末尾装最后一桶的 2 格，是 19 格；三步不重叠要 5 × 7 = 35 格。

{% include anim.html name="weight-sync-from-training-shards-to-inference-shards-double-buffer-steps" title="NCCL 引擎双缓冲下填、传、装与缓冲轮换的逐步演示（缩小为 5 个桶）" %}

图和动画画的是只有 rank 0 一个发送方时的次序。默认有同节点的训练卡转发时，`send_weights` 改成装进下一桶的第一个张量之后就等上一个广播**入队**：all-gather 与广播都要用这些训练卡，各 rank 上的入队次序必须一致，否则会死锁。等的只是入队，广播本身仍和后面的填充同时进行。

671B 上「填」含 NVLink 内的 TP all-gather（快），「传」走 IB（慢），「装」含加载后的重排与 MLA 吸收（中）：瓶颈在传，另外两步被它遮住。

#### 2.3 桶取多大

- **大桶**：通信次数少，但峰值显存大、流水粒度粗，第一个桶填满之前传输不能开始；
- **小桶**：峰值显存小、能更早开始传，但固定开销占比上升、填充率更低。

默认的 2048 MB 按 400 Gb/s 的 IB 线速是 2.15 GB ÷ 50 GB/s ≈ 43 毫秒，按实测的有效带宽 8.5 GB/s 约 250 毫秒，都是几十微秒固定开销的上千倍，固定开销可以忽略。两块缓冲共 4 GB，占一张 80 GB 卡的 5%。调到 1024 MB，峰值降到 2 GB、次数翻倍；调到 4096 MB，次数减半、峰值 8 GB、第一桶的等待也加倍。

> [!NOTE] Java 经验参照：分块缓冲 + 双缓冲，但预算是和别人共用的
>
> 用固定大小的缓冲把一个大对象分块送出去，并让「读 / 拷 / 写」三步重叠，这就是 NIO 里 direct buffer 分块加双缓冲的写法，桶对应 buffer。不成立的地方在于这块缓冲的钱是谁出的：Java 里调大 buffer 基本只换吞吐，和别的模块无关。这里桶占的显存是从同一张卡的 `gpu_memory_utilization` 余量里扣的，扣多了 KV 池就小、decode 并发就降。所以它不是「越大越好」，而是和 KV 池在同一个预算里争（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)把它算作共置的第二层代价）。

### 3. 同一张卡：CUDA IPC

共置时训练器与推理引擎是同一张卡上的两个进程（server 模式），新权重不走网络。verl 默认的 `naive` 后端用 CUDA IPC：一个进程分配的显存，另一个进程拿到句柄（handle）后映射进自己的地址空间。

![一块物理显存，训练器进程与 vLLM worker 进程各有自己的虚拟地址指向它](/img/in-post/weight-sync-cuda-ipc-mapping.svg)

传过去的只有 handle，几十个字节；桶本身没有动。训练器往里写，vLLM worker 从同一块显存里读，所以**接收侧不另占一份显存**。

一次同步的往返（32B 模型、8 卡、FSDP 训练、vLLM TP = 8）：

![同卡权重同步：训练器进程与 vLLM worker 进程](/img/in-post/colocated-trainer-rollout-weight-sync.svg)

1. 训练器在卡上分配一个桶，把它的 CUDA IPC handle 经 ZMQ 发给同卡的 vLLM worker，只在开始时发一次。
2. worker `rebuild_ipc(handle)` 把这块显存映射进自己的进程，回 ACK。
3. 训练器 `for name, param in get_per_tensor_param()`：`full = param.full_tensor()`（NVLink all-gather），`bucket[offset:] = full` 装桶；下一个参数装不下了，就 `synchronize()`，经 ZMQ 发 `bucket_meta`（每个张量的 name / shape / dtype / offset）。
4. worker 按 meta 从映射的桶里切出张量，逐张量 `load_weights`（取自己的 TP 分片），回 ACK。
5. 训练器收到 ACK，从 offset 0 装下一个桶；最后一桶带 `is_last=True`。

**数字**：verl 的 FSDP 引擎默认 `model_dtype: fp32`，`BucketedWeightSender` 不转精度，所以流过每张卡的是全模型 131 GB。all-gather 每卡接收其中 7/8，NVLink 450 GB/s 下约 0.3 秒；131 GB 经 2048 MB 的桶是 62 轮往返，每轮的拷贝接近显存带宽，整体约 2 秒。推理侧 `load_weights` 写进自己的 bf16 权重时才转精度。峰值显存是一个桶加一个完整参数。

这条路径也是**许多跨机方式的最后一跳**：数据传到推理节点上的接收进程之后，再经 CUDA IPC 交给同卡的 vLLM worker。

### 4. 不同机器：九个后端，四种走法

verl 的 checkpoint engine 把传输抽象成三个接口：`send_weights`（训练侧，消费张量流并发送）、`receive_weights`（推理侧，产出张量流）、`get_weights`（推理侧从本地缓存取，用于每个实例独立更新）。`rollout.checkpoint_engine.backend` 选后端，默认 `naive`：

| 后端 | 属于哪种走法 | 通信库 | 适用 | 推理实例能不能增减 |
|---|---|---|---|---|
| `naive` | 同卡 | CUDA IPC | 共置 | 不涉及 |
| `nccl` | ① 广播 | NCCL，rank 0 同节点的训练卡转发 | 分离、固定集群 | 要重建 NCCL 组 |
| `hccl` | ① 广播 | <span class="inline-tip" data-tip="Huawei Collective Communication Library，华为昇腾的集合通信库">HCCL</span> | Ascend | 同上 |
| `nixl` | ② 环 | NIXL（<span class="inline-tip" data-tip="Unified Communication X，统一的高性能通信框架">UCX</span> / UCCL / Mooncake 后端） | 分离、弹性 rollout、异构硬件 | 能，改环的成员表 |
| `mooncake` | ② 环 | Mooncake Transfer Engine | 分离、固定集群 | 能 |
| `kimi_ckpt_engine` | ③ CPU 中转 | Mooncake P2P + NCCL 节点内广播 | 分离、顺带落 checkpoint | 难 |
| `sharded_nixl` | ④ 多对多直写 | NIXL | 分离；推理侧 vLLM bf16，MoE 或 TP 较大 | 能，缓冲只注册一次 |
| `delta_sharded` | ① 广播，只发变化的 | NCCL（稀疏负载） | 分离异步；推理侧 SGLang bf16 | 难 |
| `vllm_*` | 看具体引擎 | vLLM 自带的权重传输引擎 | 训练侧直接对接 vLLM（[第五章第 4 节](#4-vllm-自带的权重传输引擎)） | 看具体引擎 |

Table: verl checkpoint engine 的后端，各属于哪种走法

跨机的四种走法，区别在「谁发、发给谁」：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：跨机权重同步的四种拓扑：NCCL 一对多广播、NIXL / Mooncake 的环形单边读、checkpoint-engine 的 CPU 中转 + 节点内广播、sharded_nixl 的多对多直写
flowchart TB
    subgraph B["① 广播（nccl）"]
        direction LR
        B0["<b>训练 rank 0</b><br/>• 收出一个桶<br/>• 唯一源头，同节点训练卡转发"]
        B1["推理 rank 1"]
        B2["推理 rank 2"]
        B3["推理 rank …"]
        B0 -- "broadcast" --> B1 & B2 & B3
    end
    subgraph R["② 环形点对点（nixl / mooncake）"]
        direction LR
        R0["<b>训练 rank 0</b><br/>收出一个桶"]
        R1["推理 rank 1"]
        R2["推理 rank 2"]
        R3["推理 rank …"]
        R0 -- "RDMA 单边读（下游拉取）" --> R1 --> R2 --> R3
    end
    subgraph K["③ CPU 中转（kimi_ckpt_engine）"]
        direction LR
        K0["<b>训练侧</b><br/>先 offload 到 CPU pinned"]
        K1["节点 1 的一个推理 worker"]
        K2["节点 2 的一个推理 worker"]
        K3["节点内其余推理 rank"]
        K4["节点内其余推理 rank"]
        K0 -- "Mooncake P2P" --> K1 & K2
        K1 -- "NCCL 广播" --> K3
        K2 -- "NCCL 广播" --> K4
    end
    subgraph S["④ 多对多直写（sharded_nixl）"]
        direction LR
        S0["<b>训练 rank 0</b><br/>自己的分片"]
        S1["<b>训练 rank 1</b><br/>自己的分片"]
        S2["<b>推理 rank 0</b><br/>只收自己那片"]
        S3["<b>推理 rank 1</b><br/>只收自己那片"]
        S0 -- "RDMA 单边写" --> S2 & S3
        S1 -- "RDMA 单边写" --> S2 & S3
    end
    B ~~~ R ~~~ K ~~~ S
```

前三种都从训练侧的一个点出发（rank 0 或 CPU 缓冲），第四种没有这个点，单独放在[第五章](#五不收齐每个训练-rank-直接写)。

#### 4.1 NCCL 广播

建一个跨训练和推理的 NCCL 进程组，由 rank 0 逐桶 `broadcast`。成员是训练 rank 0、**和它同一节点的其他训练 rank**、所有推理 rank（`build_topology`：world = num_senders + 推理总卡数）。

- **同节点的训练卡只做转发**：rank 0 仍是唯一的数据源，其余训练 rank 加入进程组（`multi_sender=True`，默认）只是给广播树多几个分叉点：桶先经 NVLink 到它们，再从各自的网卡发出去。别的节点上的训练 rank 不进组，因为它们要先跨网络收一份完整数据才能转发。引入它的 [PR #7291](https://github.com/verl-project/verl/pull/7291) 在 GH200 节点上测得（训练、推理各 1 节点 4 卡）：Qwen3.5-27B 从 5.03 秒降到 1.79 秒，Qwen3-30B-A3B 从 5.57 秒降到 1.89 秒。
- **进程组默认留着复用**：`rebuild_group` 默认 `False`，组已经存在就只核对 rank 与 world size，`finalize` 只释放两块缓冲。推理实例变了（弹性、故障），world size 就变，得重建组，NCCL 建组是秒级的固定开销。

> [!NOTE] NCCL 后端的三处实现细节
>
> - **元数据走 ZMQ**：桶里有哪些张量、各自的 offset / shape / dtype，用 ZMQ pub-sub 单独发（`MasterMetadata`），NCCL 只传字节。
> - **先同步再复用缓冲**：`wait_for_complete()` 只等到广播 kernel 入队，不等它跑完。所以接收侧每收完一桶，先 `torch.cuda.synchronize()` 再交出张量、交换双缓冲；发送侧发起下一次广播前、发完最后一桶后也各 `synchronize` 一次。缺了这一步，缓冲会在广播途中被覆盖，权重损坏，这是这条路径的典型 bug。
> - **几套通信器要错开**：训练器的 FSDP 进程组、推理引擎的 TP 进程组、同步用的广播组共存于同一批卡。同步时训练器空闲、推理侧已经暂停（[第九章](#九推理引擎怎样安全地换权重)），不会同时发 collective；如果推理引擎还在 decode 就收到广播，两套通信器争同一张卡的计算资源与网卡，轻则慢、重则死锁（[《可观测与排障》](/rl-observability-and-troubleshooting-detect-locate-recover.html)的 hang 一类）。

#### 4.2 NIXL 与 Mooncake：环形点对点

NVIDIA 的 NIXL（Dynamo 项目的传输库，底层可接 UCX、伯克利的 UCCL 或 Mooncake）与 Mooncake Transfer Engine 提供 RDMA 的**单边读写**：一方直接读写另一方注册好的显存，不需要对方参与 collective。verl 的 `nixl` 与 `mooncake` 用的是单边读：rank 0 收出桶，第一个推理 rank 从它的显存里读走，下一个推理 rank 再从上一个读，连成环。相比 NCCL 广播：

- **不需要进程组**：加减实例只是改环的成员表，适合弹性 rollout 与故障恢复（一个实例挂了，环绕过它）；
- **异构**：训练侧 H100、推理侧 H20 或别的卡，只要 RDMA 可达；
- **缓冲复用靠完成信号**：verl 的 Mooncake 引擎里每个 rank 也是两块桶缓冲轮流用；下游 rank 用完一桶后，向上游写一个 4 字节的完成信号，写进上游专设的 `magic_recv` 槽（每块缓冲一个槽），不写进数据缓冲本身，避免这次写坏了缓冲里的数据；上游等到信号才复用那块缓冲；
- **带宽相当**：基准里与 NCCL 打平，因为两者都被 rank 0 这一个出口限制。

基准（verl README，Qwen3-30B-A3B 61 GB bf16）：4 × 8 H100、IB 400 Gbps 上 NCCL 约 7 秒（8.25 GB/s），NIXL 约 7 秒；2 × 8 H100 上 Mooncake 5.9 秒（9.4 GB/s）。

#### 4.3 CPU 中转：checkpoint-engine

MoonshotAI 的 **checkpoint-engine**（Kimi K2 的权重同步组件，verl 的 `kimi_ckpt_engine` 接的就是它）先把训练侧的权重 offload 到 CPU 的 pinned 内存，用 Mooncake 点对点传到每个推理节点的一个 worker，再用 NCCL 在节点内广播。它的 README 给出的量级是 **1T 参数的模型在几千张 GPU 上约 20 秒**完成一次全量更新。

多付一次 PCIe 换来的是三段重叠：训练器一边 offload 一边发，接收侧一边收一边加载。verl README 在 Atlas A3 上测得 offload 7 秒加 update 3.5 秒；offload 完训练器就可以继续干活，传输与训练有重叠的可能。

#### 4.4 经 checkpoint 中转

耦合最松的路径：训练器存一个 checkpoint（safetensors）到共享存储，推理引擎重新加载。对象存储或并行文件系统的带宽通常几 GB/s 到几十 GB/s，8B 一两分钟、几百 B 十几分钟。它慢，但**完全解耦**：推理实例可以在任何地方、任何时间加载，没有进程组、没有 RDMA 要求，顺带就是 checkpoint。适合同步频率低的场景（几十步一次的评测实例、离线蒸馏的 teacher），不适合每步同步。slime 的 `update_weights_from_disk` 与 verl 的 `load_format: safetensors` 都支持。

经存储也可以只发变化的部分，那就快得多，见[第七章第 5 节](#5-跨集群经对象存储发增量)。

### 5. 慢在哪：全模型经过 rank 0

#### 5.1 三个代价

默认的路里所有训练 rank 都收出完整张量，**只有 rank 0** 把它装桶发出去；其余 rank 也要把生成器走一遍（取每个权重本身就是一次 collective），手里的完整张量直接丢掉。三个代价随模型线性增长：

- **rank 0 是唯一源头**：只经它那一张 400 Gb/s 网卡发时，671 GB ÷ 50 GB/s = 13 秒是下界。上面的基准是 61 GB 约 7 秒，8–9 GB/s，只有线速的六分之一左右。同节点转发能用上更多网卡，但数据仍要先在 rank 0 收齐。
- **全模型 all-gather 每个 rank 都做一遍**：671B 的 bf16 是 1.34 TB，每卡按 NVLink 450 GB/s 收要 3 秒，组跨节点时走 IB 更慢。
- **rank 0 物化**：即使逐参数流式，rank 0 上要有桶、完整张量、all-gather 的中间缓冲，大 MoE 的单个专家堆叠张量可能就是几 GB。

#### 5.2 两组测量

**第一组**（`delta_weight_sync.md`）：Qwen3-235B-A22B，VeOmni 训练侧 EP8 × FSDP8，8 + 2 节点，全量 NCCL 广播 **246–266 秒**。拆开看：

1. VeOmni 引擎默认 `mixed_precision: true`，参数按 fp32 加载、原样发出：235B × 4 字节 = 940 GB。
2. 按一张 400 Gb/s 网卡的线速：940 ÷ 50 ≈ 19 秒。
3. 按实测的有效带宽：940 ÷ 8.5 ≈ 110 秒。
4. 剩下的一多半不是线上传输，文档归到「全模型物化」这项与网络无关的固定开销上。

**第二组**（`sharded_nixl_weight_sync.md`）：同一个模型换成 Megatron 训练侧（bf16，16 卡，B300 节点），经 rank 0 的 NCCL 广播 **21.7 秒**，NIXL 环 21.1 秒。训练后端、精度、并行配置和机器都和第一组不同，不能互相比。但它自带一个对照：训练侧从 16 卡加到 32 卡，NCCL 只从 21.7 变到 21.5 秒。**单一源头的同步不随训练侧变大而变快**。

### 6. 671B 训练分片到 FP8 推理副本：七步的账

把本章的各步代入核心问题：训练器 Megatron TP = 4、PP = 8、EP = 32（普通 DP = 8，共 256 卡），推理引擎 vLLM TP = 8、DP = 4、EP = 32 的 FP8 副本（32 卡一个实例）。EP 和 TP、DP 用的是同一批卡，不相乘：训练侧每个 PP stage 有 4 × 8 = 32 卡，EP 正好铺满；推理侧 verl 要求 EP = TP × DP = 32。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：671B 一次同步里两类参数的路径：注意力 / dense 层在 TP 组内收成完整张量，路由专家在 EP 组内收齐、改编号
flowchart TB
    subgraph TR["训练器：Megatron TP = 4 × PP = 8 × EP = 32"]
        direction TB
        A["<b>注意力 / dense 层 / 共享专家</b><br/>• 每层按 TP = 4 切分<br/>• 持有该层的 PP stage 先广播给其他 stage"]
        E["<b>路由专家（95% 以上的参数）</b><br/>• 每个 EP rank 每层持有 8 个完整专家<br/>• 同样先跨 PP 广播"]
        A --> AG["<b>TP 组内 all-gather（NVLink）</b><br/>→ 完整的 mcore 张量"]
        AG --> M1["<b>Megatron-Bridge：mcore → HF</b><br/>• QKV 按 query group 去交错再切三块<br/>• linear_fc1 切成 gate / up"]
        E --> EG["<b>EP 组内 all-gather（IB）</b><br/>→ 每层 256 个专家收齐"]
        EG --> M2["<b>改编号</b><br/>• 本地编号 → 全局编号<br/>• 逐专家的 HF 张量"]
    end
    M1 & M2 --> Q["<b>在线量化 bf16 → FP8</b><br/>块 128 × 128，每块一个 scale"]
    Q --> T["<b>分桶 2048 MB → 传输</b><br/>NCCL 广播 / NIXL 环形点对点（第四章）"]
    T --> V["<b>vLLM TP = 8、DP = 4、EP = 32 的每张卡</b><br/>• load_weights 按 HF 名字找目标张量<br/>• 注意力：q / k / v 拼进 qkv_proj，取自己的 TP 切片<br/>• 专家：每层取自己那 8 个"]
```

| 步骤 | 在哪做 | 字节（全模型） | 说明 |
|---|---|---|---|
| ① 训练侧：持有该层的 PP stage 把分片广播给其他 stage | IB（跨节点） | 1.34 TB bf16 流过 | 之后每个 stage 都有这一层的分片 |
| ② 训练侧：分片 all-gather 成完整参数 | 注意力 / dense 层走 NVLink（TP 组在节点内），专家走 IB（EP 组跨 4 个节点） | 1.34 TB bf16 流过 | 注意力 / dense 层在 TP 组内收；单个专家本来就完整，在 EP 组内收的是「所有专家」 |
| ③ 名字与形状映射：mcore → HF | CPU 元数据 + 视图 | 0 | 拆 QKV、拆 gate/up、专家堆叠 → 逐专家、MLA 的低秩投影 |
| ④ 在线量化：bf16 → FP8（块 128×128 + scale） | GPU kernel | 1.34 TB → 0.67 TB | 与推理侧的量化格式对齐；scale 也是要传的权重 |
| ⑤ 分桶（2048 MB）+ 传输到推理实例 | IB / RDMA | 0.67 TB / 实例 | NCCL 广播 或 NIXL 环形点对点；多个实例共享一次广播 |
| ⑥ 推理侧：每个 rank 取自己的 TP 切片 + EP 专家子集 | GPU | 每卡写入约 23 GB（专家 20.4 GB + 其余约 2 GB） | vLLM load_weights 按名字找到目标张量 |
| ⑦ 缓存失效 + 版本号 | 推理引擎 | — | reset_prefix_cache；记下 global_steps |

Table: 一次权重同步的账

决定秒数的是第 ⑤ 步：映射和量化合起来不到几秒，671 GB 从一个源头发出去要几十秒（[第八章](#八一次同步多少秒选哪种)）。

## 五、不收齐：每个训练 rank 直接写

推理 rank 6 要的那 1024 列，本来就分散在 8 个训练 rank 手里（[第三章的图](#1-一个参数的三种样子)）：各自把手里那一块直接写过去就行，不需要先凑到一起。verl 的 `sharded_nixl` 做的就是这件事：全部训练 rank × 全部推理 worker，两两之间都可以有一条 NIXL 单边写。

### 1. 写入计划怎样算出来

把两边的切法都写成「在完整张量里占哪些字节」，求交集。这一步在训练侧本地做，不需要通信：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：sharded_nixl 的分片映射：训练 rank r 手里的字节区间与推理 worker g 要的那一块求交集，得到写入计划
flowchart TB
    A["<b>训练 rank r 手里有什么</b><br/>• FSDP 的 Shard(0)：展平后连续的一段字节<br/>• Megatron：借 Bridge 的转换函数探出每个元素的 HF 坐标"]
    B["<b>推理 worker g 要什么（RolloutLayout）</b><br/>• 层范围、本地专家编号<br/>• 每个参数里自己那块 box：每一维的起点与长度"]
    L["<b>桶的布局（每个 rank 各算一遍，结果相同）</b><br/>• 由 (name, shape, dtype) 的顺序决定<br/>• 每个张量放在第几个桶、哪个偏移"]
    P["<b>求交集 → 写入计划</b><br/>• 从本地分片的哪个字节取、步长多少<br/>• 写到第几个桶的哪个偏移、多长<br/>• 交集为空就不发"]
    W["<b>打包、NIXL WRITE</b><br/>直接写进 worker g 注册好的桶"]
    A --> P
    B --> P
    L --> P
    P -- "第一次同步算好，之后按 digest 复用" --> W
    classDef in fill:#e3f2fd,stroke:#1565c0;
    classDef calc fill:#fff8e1,stroke:#f9a825;
    classDef out fill:#e8f5e9,stroke:#2e7d32;
    class A,B,L in;
    class P calc;
    class W out;
```

代入一个小例子：参数形状 `[4, 4]`、bf16，训练侧 2 个 rank 按行切，推理侧 TP = 2 按列切（和 `o_proj` 一样的切法）。

![sharded_nixl 的分片映射：2 个训练 rank 各写两段，2 个推理 TP rank 各收两段](/img/in-post/weight-sync-sharded-nixl-slices.svg)

**说明**：

- rank 0 的分片是展平后的字节 `[0, 16)`。TP 1 要列 2–3，也就是每行从第 4 个字节起的 4 个字节；与 rank 0 的区间求交，得到 2 行、每行 4 字节、行距 8 字节，打包后是 2、3、6、7。
- 这一段写到哪里也由计算得出：TP 1 的本地形状是 `[4, 2]`，第 0–1 行占它的前 8 个字节，所以 rank 0 写 `dst 0`、rank 1 写 `dst 8`。两个训练 rank 不用商量，写的位置不会重叠。
- 换成真实尺寸算法不变：Qwen3-32B 的 `o_proj`，训练 rank 3 写给 TP rank 6 的一段是 640 行、每行 2048 字节，共 1.31 MB，写到 `dst` 3.93 MB 处。

Megatron 训练侧不调 `export_hf_weights()`，而是用 `get_per_tensor_param_hf_shard()` 从本地分片出发，借 Bridge 的转换函数探出每个元素在 HF 张量里的位置，每个 PP stage 只碰自己那几层。路由专家最省事：整个专家都归一个推理 worker，交集就是它自己。

**为什么这样就不用收齐**：先收齐是为了让推理侧能按自己的规则切。现在切法提前变成了训练侧知道的一组区间，切这一步搬到了发送之前，每个 rank 只切自己那片。训练侧省掉的是全部 all-gather。

### 2. 训练侧怎样知道每个推理 worker 要哪一块

不靠手写规则。verl 让 vLLM 空跑一遍 `load_weights`（`rank_local_bake.py`），喂进去的是不带存储的假张量，只记录加载代码对它做了哪些 `narrow()`、最后 `copy_` 到哪个参数。vLLM 自己的切法就变成了一张「名字 → 区间」的表（图里的 `RolloutLayout`）。

只有被原样切成一块、拷进一个参数的名字才走切片；遇到更复杂的加载逻辑，这个名字就退回发完整张量，仍由 `load_weights` 处理。收到的切片则直接 `copy_` 进参数，不再经过 `load_weights`。

### 3. 一次直写同步怎样握手，要几秒

每个推理 worker 给每个桶位留了 2 块缓冲轮流用，思路和[双缓冲](#22-双缓冲填传装三步重叠)一样，只是要等的对象变多了：

1. 推理 worker 向每个训练 rank 发 `hello`，带上自己的布局或它的摘要（digest）；训练 rank 0 回本次的 sync id 与桶数。
2. 每个训练 rank 逐桶打包、写入，写完附带一个通知，里面有每段的 64 位校验值。
3. 推理 worker 收齐**所有**训练 rank 对这个桶的通知，核对校验值，加载，回 ACK；训练 rank 等到上上个桶的 ACK 才复用那块缓冲。

verl 文档的测量（B300 节点、400 Gb/s RoCE、NIXL 1.4.1、vLLM 0.24.0、512 MB 的桶）：

| 场景 | `nixl`（环） | `nccl` | `sharded_nixl` |
|---|---|---|---|
| Qwen3-235B-A22B，Megatron TP4 / PP2 / CP2 / EP8（16 卡）→ vLLM TP16 / EP16（16 卡） | 21.1 s | 21.7 s | **6.35 s** |
| 同上，训练侧 TP4 / PP4 / CP2 / EP8（32 卡） | 19.8 s | 21.5 s | **6.36 s** |
| GRPO，Qwen3-30B-A3B，Megatron TP4 / PP2 / EP4 → 2 × vLLM TP4 / EP4 | 9.3 s | 9.4 s | **7.5 s** |

Table: verl 文档中 sharded_nixl 与 nixl、nccl 的同步耗时（235B 两行测量时还没有开切片校验）

235B 上快三倍多，但训练侧加到 32 卡没有再变快：16 个推理 worker 合计约 87 GB/s，网络远没有用满，大部分时间花在推理侧把每个桶装进 vLLM。**瓶颈从训练侧的出口转到了推理侧的加载**。

**使用条件**：要装 `nixl`，并配合训练与推理分开的模式（v1 trainer 的 `separate_async`）；推理侧是 vLLM bf16，FP8 等量化格式、LoRA、EPLB 在启动时就被拒绝；SGLang 没有测过。TP 切片另有条件：推理侧 TP > 1、checkpoint 在本地、不用 PP 与投机解码，不满足时照样能用，只是每个 worker 收完整张量。

```yaml title="启用 sharded_nixl"
actor_rollout_ref:
  rollout:
    checkpoint_engine:
      backend: sharded_nixl
      update_weights_bucket_megabytes: 512
      engine_kwargs:
        sharded_nixl:
          device: cuda             # staging buffers: cuda (GPUDirect RDMA) or cpu (pinned host)
          rollout_dtype: bfloat16  # wire dtype of floating-point weights; match the rollout dtype
          ownership: adapter       # send each rollout worker only what it loads; "all" sends everything
```

### 4. vLLM 自带的权重传输引擎

上面的后端在推理侧都要经过 verl 自己的接收进程，再用 CUDA IPC 交给 vLLM。vLLM 自己也有一套权重传输接口（`vllm/distributed/weight_transfer/`），训练侧可以直接对接推理 server，四步：`init_weight_transfer_engine` 建立连接，`start_weight_update`、`update_weights`、`finish_weight_update` 完成一次更新。verl 用 `vllm_` 开头的后端名接入其中五种。前三种和已经讲过的做法对应：`vllm_ipc` 是同卡 CUDA IPC，`vllm_nccl` 是一个源头的 NCCL 广播，`vllm_sparse_nccl` 只广播变化的位置（[第七章](#七只传变化增量同步)）。后两种和 `sharded_nixl` 解决同一个问题，让每个推理 worker 只收自己那片：

| verl 的后端 | 谁发起 | 训练侧收不收齐 | 走什么 |
|---|---|---|---|
| `sharded_nixl` | 训练 rank 写 | 不收齐 | NIXL |
| `vllm_sharded_rdt` | 推理 worker 按自己的切片拉取 | 逐层收齐，再供拉取 | NIXL |
| `vllm_nccl_m2n` | 两边在同一个 NCCL 通信器里直接重分片 | 不收齐 | NCCL |

Table: 三个让推理 worker 只收自己那片的后端

### 5. 公开结果：1T 级模型几秒换完权重

几家在 1T 级模型上公布了去掉单点之后的结果：

| 来源 | 模型与规模 | 原来 | 去掉单点之后 |
|---|---|---|---|
| Perplexity，[fabric-lib](https://arxiv.org/abs/2510.27656) | Kimi-K2 1T，256 张训练 GPU（bf16）→ 128 张推理 GPU（FP8） | 未给 | **1.3 秒** |
| Prime Intellect，[NIXL + ModelExpress](https://primeintellect.ai/blog/nixl-modelexpress-weight-transfer) | GLM-5.2，bf16 约 1.6 TB，训练 8 节点、推理 4 节点 | 逐层收齐到 rank 0，NCCL 广播：86.1 秒 | 推理侧拉取：9.3 秒；再改进暂停的协调：**3.9 秒** |
| [SGLang P2P](https://lmsys.org/blog/2026-04-29-p2p-update/) | Kimi-K2 1T，FP8，两边各 32 节点 | NCCL 广播：53.3 秒 | RDMA 点对点：**7.2 秒** |
| vLLM，[RDT](https://vllm.ai/blog/2026-08-22-rdt-weight-transfer) | Kimi K2，bf16，32 + 16 节点 | 未给 | 推理侧拉取：**7.53 秒** |

Table: 1T 级模型跨机全量同步的公开结果，机器与口径各不相同，不能互相比快慢

**说明**：

1. **FP8 的推理侧也能直接发**。fabric-lib 在训练侧小组内把参数收齐、融合、量化，再由各个训练 GPU 按一张事先算好的路由表用 RDMA 写给推理 GPU。它没有完全不收齐，去掉的是**全局的**单点。verl v0.10.0 不支持 FP8 直写，是还没有实现。
2. **传得够快之后，瓶颈在协调**。Prime Intellect 的 9.3 秒里，相当一部分是等推理实例对「现在暂停」达成一致；把这个共识做得更频繁，就降到 3.9 秒。它的计时含暂停、更新、恢复，和推理侧的在线 FP8 量化。
3. **谁发起都行**。推（训练 rank 写）和拉（推理 worker 读）都能去掉单点，关键是每个推理 worker 只搬自己那片。

## 六、量化与 LoRA：换成更小的权重发

直写去掉了单点，但每次仍发全部参数的 bf16 字节。这一章把每个参数变小（FP8），或者只发可训练的那一小部分（LoRA）。

### 1. 推理侧是 FP8：scale 要一起传

FP8（e4m3）每个数 1 字节，能表示的最大值是 448，所以要先把权重缩放到这个范围。DeepSeek-V3 的官方格式给每个 128 × 128 的块配一个缩放系数（scale），把块内最大的数缩放到 448。用 4 × 4 的权重、2 × 2 的块看：

![FP8 块量化：4 × 4 的权重分四块，每块除以自己的 scale 得到 FP8 权重，推理侧乘回来](/img/in-post/weight-sync-fp8-block-scale.svg)

**说明**：

- 左上块最大的数是 0.448，scale = 0.448 ÷ 448 = 0.001。0.090 ÷ 0.001 = 90，FP8 在 64 到 128 之间每隔 8 才有一个数，舍入成 88，乘回来是 0.088。
- **为什么按块**：右上块的数比左上小一个量级，用自己的 scale 0.0001，0.0448 照样占满量程。整个矩阵共用一个 scale 的话，小的数会丢掉更多精度。
- **scale 是权重的一部分**：推理侧拿到 448 却没有 0.001，还原不出 0.448。漏传 scale 或用错块大小，推理引擎不报错，只是输出全部变成噪声。
- 代价很小：每 16384 个 1 字节的数配一个 4 字节的 scale，约万分之二。

量化放在哪一边做，决定传多少字节：

| 在哪量化 | 传输字节（$$N$$ 是参数个数） | 谁付计算 | 问题 |
|---|---|---|---|
| 训练侧（发送前） | $$N$$（bf16 的一半、fp32 的四分之一） | 训练 rank | scale 的算法要与推理侧的量化格式完全一致：块大小、舍入、按张量还是按块 |
| 推理侧（接收后） | 训练侧的原样字节：bf16 $$2N$$、fp32 $$4N$$ | 推理 rank | 传输不省，但格式由推理引擎自己保证 |

Table: 推理侧是 FP8 时，在哪一边量化

verl 走前者，用一组配置同时管两边：

```yaml title="推理侧用 FP8"
rollout:
  quantization:
    linear: FP8_BLOCK  # dense linear layers (attention, dense MLP, shared experts)
    moe: FP8_BLOCK     # routed experts
    ignore: []         # extra "re:" patterns kept in BF16
```

推理引擎带着这份 compressed-tensors 格式的 `quantization_config`、用随机权重启动；训练侧每次同步都按同一份配置把流里的张量量化好再装桶（`verl/utils/qat/compressed_tensors.py` 的 `CompressedTensorsWeightQuantizer`，接在 `get_per_tensor_param()` 的出口）。预设有 `FP8_BLOCK`、`MXFP8`、`MXFP4`（后者只能用于专家），scale 算法各不相同。量化后的张量与 scale 都按推理侧的名字发出去：compressed-tensors 格式里 scale 叫 `weight_scale`，DeepSeek 原生 checkpoint 里叫 `weight_scale_inv`。router、`lm_head`、embedding 默认留在 bf16。

训练用 bf16、推理用 FP8，两边算出的 $$\log \pi$$ 就有系统差异，量化越激进差得越多；怎样修正见[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)。

### 2. LoRA：只传 adapter

LoRA 训练时 base 权重不变，每步变的只有 adapter。rank 64 加在 8B 的七个线性层上：

- 每个线性层多出 $$64 \times (d_{in} + d_{out})$$ 个参数。8B 的隐藏维 4096、FFN 14336，七个层的 $$d_{in} + d_{out}$$ 之和是 81920。
- 32 层 × 64 × 81920 ≈ 1.68 亿个参数，bf16 约 340 MB。完整权重按 fp32 是 32 GB，**少两个量级**。

verl 有两条路：

| 配置 | 每步传什么 | 推理侧 | 什么时候用 |
|---|---|---|---|
| `merge=False` | 只有 adapter，几十到几百 MB；第一步先同步一次 base（`base_sync_done`） | 当 LoRA 加载（vLLM 的 `add_lora`、SGLang 的 LoRA 路径），每次前向多算一遍 adapter | 同步频率高（异步、每一两个 mini-batch 同步一次） |
| `merge=True` | 先把 adapter 合进 base，再导出完整权重；FSDP 引擎合并后转成 bf16 发，$$2N$$ | 和普通权重一样，没有额外计算 | 推理侧要量化时只能选它 |

Table: verl 里 LoRA 权重同步的两条路

## 七、只传变化：增量同步

### 1. 为什么一步之后多数字节不变

RL 的学习率小，一步对单个权重的改动在 $$10^{-6}$$ 量级。推理侧用的是 bf16，它只有 8 位有效数字（二进制），相邻两个能表示的数之间有间隔，权重越大间隔越大：

| 权重的大小 | bf16 相邻两个数的间隔 | 改动 $$10^{-6}$$ 之后 |
|---|---|---|
| 0.5 | 0.0039 | 是间隔的四千分之一，舍入后几乎总是不变 |
| 0.01 | 0.000061 | 是间隔的六十分之一，偶尔跨过舍入的分界 |
| 0.0001 | 0.00000048 | 大于间隔，会变 |

Table: 同样的改动，在不同大小的权重上会不会改变 bf16 字节

训练侧的 fp32 主权重照样记下了每一次改动，多步累积够了，bf16 才跳到下一个数。增量引擎比较的正是 bf16：FSDP 引擎导出本地分片时先把 fp32 转成 bf16，再做 diff。

verl 的测量：dense 模型每步 1–3% 的参数字节变化，235B MoE 的早期步骤只有 0.02–0.05%（大多数专家在一步里没被路由到，梯度为零）。只传变化的位置，线上字节按这个比例缩。

**LoRA 的 adapter 是例外**：它从很小的数开始训练，学习率也大，间隔小而改动大。[一份测量](https://arxiv.org/abs/2611.13306)里 rank 64 的 adapter 每步约 61% 的 bf16 元素变化，做增量省不了多少；好在 adapter 本来就小。

### 2. 每个 rank 对自己的分片做 diff

`delta_sharded` 后端（`verl/checkpoint_engine/delta_checkpoint_engine.py` 与 `verl/workers/engine/utils.py` 的 `hf_delta_export`）把 diff 放到 **all-gather 之前**：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300, "padding": 8}}}%%
%% 图：delta_sharded 权重同步：每个训练 rank 与 CPU 快照按整数位逐元素比较，只 gather 变化对，广播给推理 worker 原地覆盖
flowchart LR
    subgraph T[每个训练 rank（FSDP Shard0）]
        A["<b>本 rank 的分片</b><br/>bf16"] --> B["与 CPU 快照按整数位逐元素比较"]
        B --> C["<b>变化的 position, value</b><br/>换算成 HF 完整坐标"]
        B --> D[刷新快照]
    end
    C -->|稀疏 gather：只传变化对| R0["<b>rank 0</b><br/>按 slot 拼接 → 分桶"]
    R0 -->|NCCL 广播 稀疏负载 + 校验和| W[推理 worker]
    W --> E["<b>应用 delta</b><br/>• 校验 → 稀疏 → NaN 掩码稠密 delta<br/>• 原地覆盖变化位置"]
```

- **每个 rank 只管自己的分片**：在 CPU 内存里存一份自己分片的快照（训练引擎的 `delta_pin_snapshots` 默认为真，放 pinned 内存；Megatron 引擎设为假，放普通内存，避免与别的 pinned 分配争抢），每步导出时按整数位比较（bit-exact，无阈值），得到变化的 `(position, value)`；位置换算成参数在 HF 完整张量里的绝对坐标（从 DTensor 的 spec 本地算出，不需要通信）。
- **稀疏 gather 到 rank 0**：只传变化对，量按稀疏比缩；rank 0 只做拼接与分桶，不知道布局；`counts[K]` 对齐保证 gather 在各 rank 间步调一致。
- **首次是全量种子**：第一次同步走普通的全量路径（values-only，仍由 rank 0 发出），发完之后再由 `prime_delta_snapshots()` 用各 rank 的当前分片建立快照；之后每步都是稀疏的。
- **推理侧原地覆盖**（`delta_sharded` 只支持 SGLang）：SGLang 的 `--custom-weight-loader` 钩子挂一个 verl 提供的 loader（`verl.workers.rollout.sglang_rollout.delta_loader.apply_delta`），校验每个 bucket 的校验和、把稀疏 delta 变成 NaN 掩码的稠密张量、只覆盖非 NaN 位置；接收侧峰值是一个 bucket，与模型大小无关。

{% include anim.html name="weight-sync-from-training-shards-to-inference-shards-delta-steps" title="delta_sharded 一次增量同步的逐步演示（缩小为 [4, 3] 参数、两个 rank）" %}

**说明**：

- 例子是一个形状 `[4, 3]` 的参数，两个 rank 各持两行；`Shard(0)` 的分片在展平后是连续的一段，所以局部下标加上 `offset` 就是完整张量里的位置。
- 比较之后 `snap` 整段刷新成 `local`，作为下一步的基准。
- `DeltaParam` 里 `pos_start` / `pos_end` 是 `positions_cpu` 的**字节**偏移，`val_start` / `val_end` 是 `values_gpu` 的**元素**偏移；一个 flush 里多个参数共用这两段，到接收侧的键名是 `__positions__` / `__values__`。
- 接收侧把 NaN 当「这个位置不变」的标记：`copy_` 被临时替换，先算 `torch.where(torch.isnan(src), self, src)` 再写入，只有 2、7、10 三个位置被改写。

**稳态下没有任何 rank 持有完整模型**：全量 all-gather 与 rank 0 物化都消失了。这就是它在 7B 上也比全量快（1.3 倍）的原因，省的不只是字节。

推理侧是 vLLM 时换成 `vllm_sparse_nccl` 后端：同样每个 rank 对自己的分片做 diff，稀疏的补丁直接广播给 vLLM 自带的 `sparse_nccl` 引擎，不经过 verl 的 loader。vLLM 侧要保留旧权重才能打补丁，所以共享显存时只能用 level 1 的 sleep（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)）。

### 3. 测量

verl 文档（H100、GSM8K GRPO、v1 `separate_async`、SGLang、稳态每步同步）：

| 模型（布局） | delta_sharded | 全量 NCCL | 提速 |
|---|---|---|---|
| Qwen2.5-7B（1 + 1 节点） | 3.9–4.9 s | 5.5–6.0 s | 1.3× |
| Qwen2.5-32B（2 + 2 节点） | 11.2–11.9 s | 17.7–18.1 s | 1.55× |
| Qwen2.5-32B（offload 关） | 6.2 s | 14.2 s | 2.3× |
| Qwen2.5-72B（4 + 4 节点，gen TP8，offload 关） | 12.0–13.0 s | 28.5–29.1 s | 2.3× |
| Qwen3-30B-A3B（VeOmni EP8，1 + 1 节点） | 7.1 s | 32.2 s | 4.5× |
| Qwen3-235B-A22B（EP8 × FSDP8，8 + 2 节点，TP16） | 11.4–14.9 s | 246–266 s | ~21× |

Table: verl 文档中 delta_sharded 与全量 NCCL 的同步耗时

**规律**：

1. **delta 的时间从 32B 到 235B 几乎持平**（稀疏 gather 摊在更大的训练 world 上），而全量随参数字节线性涨；
2. **MoE 的收益最大**：稀疏比更低，而且全量路径里的专家 all-gather 本来就是最贵的一段。

正确性：200 步 GRPO 的 reward 曲线与全量对齐、零校验失败；perturb → delta → revert → delta 的往返在每个 prompt 上贪心生成逐字节一致。

### 4. 边界

文档列出的范围：分离形态（`hybrid_engine=False`），FSDP1 / FSDP2 / TorchTitan 训练侧（需要 `Shard(0)` 的 DTensor），推理侧 bf16。文档之外，代码里 Megatron 训练侧（`MegatronEngine.get_per_tensor_param_delta_shard`，不支持 LoRA）和 VeOmni 的 FSDP2 + EP 也有实现。推理侧是 FP8 时不能用：那要对量化后的字节做 diff，还在文档的计划里。

增量与 `sharded_nixl` 省的是两件不同的事：增量减少**发什么**，但稀疏负载仍汇到 rank 0 再广播；`sharded_nixl` 改变**谁来发**，但每次发全量。两者目前不能合用。

增量同步与 decoupled PPO 都要在 CPU 上留一份旧版本的参数分片（后者见[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)），但 verl 里两者各存各的：增量引擎用 `prime_delta_snapshots` 自建快照，decoupled 用 `cpu_saved_models`，同时开启时主机内存要算两份。

### 5. 跨集群：经对象存储发增量

前面几种都要求训练和推理之间有 RDMA 或 NCCL 可达的网络。两边不在同一个机房时没有这条链路，全量又太大：1T 模型的一份 checkpoint 经对象存储跨区域搬一次要一个多小时（[NeMo-DCR](https://arxiv.org/abs/2610.08430) 在两个 AWS 区域之间测得 87.5 分钟）。增量把它缩到几十分之一，对象存储就够用了：

1. **训练侧**算出这一步变化的位置与值，压缩后写成一个对象，名字里带版本号。
2. **推理侧**各个集群自己去取，按顺序打到本地那份权重上。
3. **隔若干步放一份全量**：新加入的实例从最近的全量开始，再补后面的增量；漏了一份增量也从这里恢复。

| 系统 | 经什么发 | 公开的数字 |
|---|---|---|
| [Composer 2](https://arxiv.org/abs/2603.24477)（Cursor） | 共享的 S3，每步一份压缩的 diff | 1T 模型的 diff 是几 GB |
| [TRL](https://huggingface.co/blog/delta-weight-sync) | Hugging Face Hub 的 bucket，每 10 步一份全量 | 约 99% 的 bf16 不变；Qwen3-0.6B 从 1.2 GB 降到 20–35 MB |
| [NeMo-DCR](https://arxiv.org/abs/2610.08430) | 对象存储或中继树，发新旧字节的异或 | 每步 1–2% 的 bf16 变化 |
| [AReaL-DTE](https://arxiv.org/abs/2608.00455) | 跨集群，不留旧快照，由 AdamW 的状态反推上一步的权重 | 每步不到 2% 变化；比用 ByteCheckpoint 传 checkpoint 快至 19.9 倍 |

Table: 跨集群增量同步的四个公开实现

和 `delta_sharded` 相比，原理相同，换掉的是最后一段：不再广播给一个固定的进程组，而是**发布**一个对象，谁需要谁来取。训练侧不等推理侧，推理集群之间也互不等待；代价是各个集群的版本会差几步，样本必须带上版本号（[第九章第 6 节](#6-版本号只在同步成功后推进)）。

## 八、一次同步多少秒，选哪种

### 1. 峰值显存与主机内存花在哪

一次同步会多出一批只活几毫秒到几秒的对象，它们才是峰值显存和主机内存的来源：

| 对象 | 谁创建 | 活多久 | 占多少 | 哪些做法才有它 |
|---|---|---|---|---|
| 单个参数的完整张量 | 训练侧的 all-gather | 一个桶的时间，发走即释放 | 最大那个张量的大小（671B 的 embedding / lm_head 是几 GB） | 除 `sharded_nixl` 与稳态的增量同步外都有 |
| 写入计划 `WriteSlice` 表 | 每个训练 rank 第一次同步时算 | **整个作业**，按 digest 缓存 | 只有元数据：每段在哪个桶、偏移、长度 | 只有 `sharded_nixl` |
| 发送侧的桶 | checkpoint engine | 一次同步，循环复用 | 桶大小 × 流水深度（verl 默认 2048 MB，可调） | 所有做法 |
| 接收侧的桶 | 推理 worker | 同上 | 同上 | 跨机的做法；共置的 CUDA IPC 直接映射发送侧那块显存，不另占 |
| FP8 的块缩放（scale） | 量化 kernel | 和权重一样长 | 每 128 × 128 块一个 fp32，是 FP8 权重字节的 4 / 16384，约万分之二 | 只有量化传输；**它是训练侧没有的张量，必须一起传** |
| CUDA IPC handle | 发送侧导出，接收侧 rebuild | 一次同步 | 几十字节的句柄，权重没动 | 只有共置 |
| pinned CPU 中转缓冲 | checkpoint-engine 的 CPU 路径 | 一次同步 | 全模型大小（671B FP8 要 670 GB 主机内存） | 只有 CPU / 磁盘中转 |
| 上一版权重的 CPU 快照（默认 pinned） | `delta_sharded` 第一次同步时建 | **整个作业** | 每 rank 等于自己分片的大小 | 只有增量同步 |
| 权重版本号 `global_steps` | 推理 server | 整个作业，每步加一 | 一个整数 | 异步形态必需 |
| prefix cache 的哈希表与块引用 | 推理引擎的调度侧 | 同步后整个作废 | 很小 | 所有做法 |

Table: 一次权重同步里出现的十样中间对象：谁创建、活多久、占多少、哪些做法才有

**结论**：

1. **峰值显存不由模型大小决定，而由「最大的那个完整张量 + 两个桶」决定**。这是分桶存在的理由。
2. **增量同步是用内存换链路**：它常驻一份 CPU 快照（每 rank 等于自己分片的大小），换掉了「全模型经一个 rank」。快照摊在整个训练 world 上，单点出口却不会随 world 变大而变宽，所以划算。
3. **跨步存活的只有三样**：写入计划、CPU 快照、版本号。其余几行只活在一次同步之内，或者跟着权重走；同步结束后桶和完整张量应该一个字节都不剩，剩了就是泄漏或碎片。

### 2. 8B 到 671B 各场景的同步时间

分离形态、跨机。每格标明来源：**测**是 verl 文档的实测，**算**是字节 ÷ 有效带宽，**推**是从别的规模外推。

| 场景 | 训练后端 | 全量线上字节 | 全量广播 | 分片直写 | 增量 | 共置（CUDA IPC） |
|---|---|---|---|---|---|---|
| 8B | FSDP | 32 GB（fp32） | 4–6 s（算；7B 测） | —（`nccl` 更快） | 4–5 s（7B 测） | 0.6 s（算） |
| 32B | FSDP | 131 GB（fp32） | 14–18 s（算、测） | 未见公开测量 | 6–12 s（测） | 2 s（算） |
| 70B | FSDP | 282 GB（fp32） | 29–33 s（算；72B 测） | 未见公开测量 | 12–13 s（72B 测） | 4–6 s（算） |
| 235B-A22B | VeOmni（FSDP2 + EP） | 940 GB（fp32） | 246–266 s（测） | — | 11–15 s（测） | 几十秒（算） |
| 235B-A22B | Megatron | 470 GB（bf16） | 22 s（测） | 6.35 s（测） | 未见公开测量 | 几十秒（算） |
| 671B，推理侧 FP8（本篇核心问题） | Megatron | 671 GB（bf16 量化成 FP8） | 30–80 s（算；单网卡理论下界 13 s） | 不支持 | 不支持 | 几十秒（算，EP 重切） |
| 671B，推理侧 bf16 | Megatron | 1.34 TB（bf16） | 60–160 s（算） | 8–9 s（推） | 12–15 s（推） | 几十秒（算，EP 重切） |

Table: 各场景一次权重同步的时间，标明实测、估算还是外推（「不支持」指 verl v0.10.0）

**说明**：

- 全量一列按线上实际的字节算。verl 的 FSDP 引擎默认 `model_dtype: fp32`，`update_weights` 把 `get_per_tensor_param()` 的输出原样交给 checkpoint engine，NCCL 引擎按张量自己的 dtype 切块发送，不转精度，所以传的是 $$4N$$；VeOmni 引擎默认 `mixed_precision: true`，同样按 fp32 加载、按 fp32 发。
- Megatron 训练侧的参数是 bf16（`megatron.dtype: bfloat16`），671B 推理侧 FP8 那一行从 bf16 的 1.34 TB 量化成 FP8 再发。
- 235B 的两行来自两份不同的测量（机器、训练后端、精度都不同），只能各自和同一行里的另一列比。
- 671B 的全量取两头：有效带宽低的一头是 8.5 GB/s，高的一头是 235B Megatron 那一行的 470 GB ÷ 21.7 秒 ≈ 21.7 GB/s。推理侧 FP8 是 79 秒到 31 秒，bf16 是 158 秒到 62 秒。分片直写按每张推理卡的装载速度外推：235B 是每卡 470 / 16 ≈ 29 GB、6.35 秒，约 4.6 GB/s；671B 每卡 1.34 TB / 32 ≈ 42 GB，约 9 秒，按文档给的 16 个 worker 合计 87 GB/s 算约 8 秒。前提是瓶颈仍在推理侧装桶。
- 8B 到 70B 的全量时间是两种来源取范围：fp32 字节 ÷ 8.5 GB/s 有效带宽（8B 3.8 s、32B 15 s、70B 33 s），与 verl `delta_weight_sync.md` 在 7B / 32B / 72B 上的实测（5.5–6.0 s、14.2–18.1 s、28.5–29.1 s）。NCCL 后端默认的同节点转发能用上更多网卡，节点内网卡多时会比这一列短。
- 增量一列不受训练侧精度影响：`delta_sharded` 导出分片时先转成 bf16，只传变化的位置；8B 取 7B 的实测 3.9–4.9 s。

### 3. 同步频率与空转

**同步形态**下每步一次，占比是 $$T_{sync} / T_{step}$$。一步的墙钟在下一篇[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)里算，这里先用结果：8B 场景 810 秒，跨机同步约 4 秒，可忽略；671B 场景约 1000 秒，推理侧 FP8 时全量 30–80 秒，占 3%–8%；推理侧 bf16 时是 62–158 秒，占 6%–14%。步时间越短、同步越频繁，这个比例越高，**这是大模型要上增量或分片直写的理由**。

**异步形态**下频率是配置项：verl `separate_async` 的 `parameter_sync_step`，每 $$k$$ 个 mini-batch 更新同步一次。同步期间推理实例停止生成，rollout 池的空转比例：

$$\text{bubble} = \frac{T_{sync}}{k \cdot T_{mb} + T_{sync}}$$

$$T_{mb}$$ 是一个 mini-batch 的训练时间。$$k$$ 大同步少、staleness 大；$$k$$ 小反之。32B 场景全量同步 15 秒、mini-batch 训练 60 秒：$$k = 1$$ 时 bubble 20%、$$k = 4$$ 时 6%；换增量同步 6 秒后 $$k = 1$$ 也只有 9%。**同步时间直接决定异步能开到多细的粒度**，也就决定了样本能有多新（staleness 多小）。

共置不跨机，但每步要把显存在训练器和推理引擎之间换手两次，每步几秒、不到 3%（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)逐项算）。大模型上跨机同步比它贵，分离形态换来的是并行配置的自由和不等长尾，同步开销要靠直写、增量压回去（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)）。

### 4. 选哪个后端

| 情况 | 用哪个 | 原因 |
|---|---|---|
| 共置，训练器和推理引擎在同一张卡上 | `naive` | 字节不出卡，不需要网络后端 |
| 分离，小的 dense 模型 | `nccl` | 每次同步的固定开销占了大头，verl 文档写明这时 `nccl` 更快 |
| 分离，MoE 或推理侧 TP / EP 较大，推理侧是 vLLM bf16 | `sharded_nixl` | 每个 worker 只要一小部分字节，全发一遍最浪费 |
| 分离异步，要每一两个 mini-batch 同步一次，推理侧 bf16 | SGLang 用 `delta_sharded`，vLLM 用 `vllm_sparse_nccl` | 时间几乎不随模型变大 |
| 推理侧是 FP8 等量化格式 | `nccl` / `kimi_ckpt_engine` 等全量后端 | 直写与增量在 verl v0.10.0 里不支持 |
| LoRA | `merge=False` 配全量后端 | adapter 只有几百 MB，不需要别的手段 |
| 推理实例会增减 | `nixl` / `sharded_nixl` | 不建 NCCL 进程组 |
| 训练和推理不在同一个机房 | 经对象存储发增量 | 没有 RDMA 链路；verl 没有自带，见[第七章第 5 节](#5-跨集群经对象存储发增量) |
| 几十步才同步一次（评测、teacher） | 经 checkpoint 中转 | 完全解耦，慢也无妨 |

Table: 按情况选权重同步的后端

## 九、推理引擎怎样安全地换权重

### 1. 什么时候能换：先让在飞请求停下来

新权重写入时推理引擎不能在生成：一个 decode 步用到一半新一半旧的权重，输出是错的，而且不可复现。三种处理：

- **排空**（drain）：停止接新请求，等在飞请求完成。回答长短不一，最长的那条决定要等多久。
- **中断**（abort）：立刻中断在飞请求，保存已生成的 token，同步完成后用新权重续接，已生成的前缀要在新权重下**重新 prefill**。verl 用这一种，续接的细节见[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)。
- **双份权重**：推理引擎持有两份，写新的时用旧的生成，写完切换。显存翻倍，只在小模型上可行；vLLM / SGLang 都没有内置。

verl 的 `CheckpointEngineManager.update_weights()` 按这个顺序走：

![一次权重同步里推理引擎的状态（示意，不按比例）](/img/in-post/weight-sync-engine-states-during-update.svg)

**说明**：

1. `abort_replicas()`：每个 server 先关上自己的**提交闸门**，等已经进门、还没到引擎的请求落地，再调 vLLM 的 `pause_generation(mode="abort", clear_cache=True)`。在飞请求以 `FINISHED_ABORTED` 结束，调度器进 `PAUSED_NEW`。没有这道闸门，正好卡在路上的请求会漏过这次中断，跑到新旧混合的权重上去。
2. `release_kv_cache_replicas()` 等请求排空，然后让引擎 sleep 再只唤醒权重（`wake_up(["weights"])`）：KV 池的显存空出来，权重的显存还在、内容等着被覆盖。`build_process_group()` 建组或核对已有的组。
3. 训练侧 `send_weights` 与推理侧 `receive_weights` 并行，worker 里 `update_weights_from_ipc` 逐桶调 `load_weights`。这一段权重新旧混合，调度器暂停着，没有请求用到它。
4. 权重写完后 `clear_kv_cache()`（`reset_prefix_cache`、`reset_mm_cache`、`reset_encoder_cache`），紧接着 `set_global_steps(global_steps)`：版本号在这里翻转。
5. `finalize`、`resume_kv_cache_replicas()`（KV 池回来，调度器解除暂停）、`resume_generation_replicas()`（打开闸门）。停在门外的请求带着已生成的前缀进来，重新 prefill。被中断过的序列，前后两段的版本记在 `min_global_steps` / `max_global_steps`。

> [!NOTE] 训练侧能不能不等推理侧装完
>
> 上面的顺序里训练侧要等推理侧装完才返回。`CheckpointEngineManager` 还定义了另一种次序：训练侧把这一版权重存成一份不变的快照（publish）就返回、继续训练，推理侧在后台再 abort、拉取、安装（commit），同一时刻最多有一个版本没装完。后端声明 `support_publish_weights = True` 才走这条路，而 verl v0.10.0 自带的后端都是 `False`，要用得自己实现一个 `custom_backend_module`。

### 2. 怎样在原来的显存上换

上面第 3 步里，权重写进的是推理引擎正在用的那块显存。加载过一次的权重往往已经不是 checkpoint 的样子：为了 kernel 跑得快，加载后的处理会转置、合并、重排它们，直接再 `load_weights` 就对不上形状。vLLM 用一对调用把这段包起来（`vllm/model_executor/model_loader/reload/lifecycle.py`）：

- `start_reload(model)` 把每个参数在**同一块显存**上换回 checkpoint 的形状；
- 中间可以分很多次 `load_weights`，verl 每个桶调一次；
- `finish_reload(...)` 重跑加载后的处理，把权重换回 kernel 要的形状，MLA 的吸收也在这里重算。

显存地址自始至终没变，所以之前捕获的 CUDA graph 还能用。代价是中间没有回头路：旧权重已经被覆盖，`start_reload` 之后必须把**每一个**权重都送到，才能 `finish_reload`。

### 3. 换到一半失败怎么办

中途失败时，推理引擎里就是一份新旧混合的权重。`CheckpointEngineManager` 在写入前置起 `_weights_dirty`，全部成功才清掉；标志还在时调用 `resume_generation_replicas()` 直接抛异常。所以失败的后果是引擎停着，而不是带着坏权重继续生成；再完整同步一次就恢复。

### 4. 权重之外的权重

`state_dict` 里的参数同步了，还有几样东西**不在里面**、或不由训练器产生，漏一个就是静默错误：

| 东西 | 为什么会漏 | 后果 |
|---|---|---|
| 量化 scale | 训练侧没有；在线量化时要一起发 | 输出变噪声，不报错 |
| MTP 草稿模型 | vLLM 自己初始化、不属于 actor | level 2 sleep 后丢失；verl 带 MTP 时退回 level 1 保留它 |
| LoRA 合并状态 | merge 前后 base 不同 | merge=True 时 SGLang 要确保自己是 LoRA-free |
| named_buffers（RoPE 表等） | 不在 state_dict | level 2 sleep 后由 Worker 从 CPU 副本恢复 |
| tied embeddings | HF 里 lm_head 与 embed 共享一个张量 | 映射表要知道只传一次、两处都更新 |
| MLA 吸收后的张量 | 推理侧派生，不在 HF 名字里 | 每次同步后 vLLM 要重新吸收（`finish_reload`） |
| KV cache 与 prefix cache | 内容由旧权重算出 | 本地的必须 reset；外部存储要么也 reset，要么靠 salt 隔开 |

Table: 权重之外的权重

> [!NOTE] 外挂的 KV 存储怎样失效
>
> 本地的 prefix cache 清掉就行。如果接了 Mooncake store 这类外部 KV 存储，里面的旧 KV 有两种处理，由 `rollout.external_kv_cache_invalidation` 选：
>
> - **`reset`（默认）**：每次同步把外部存储也清空（`reset_connector=True`）。存储被多个实例共享时，一个实例清空会影响正在读写的其他实例。
> - **`salt`**：不清空，给每个请求带上 `cache_salt = <命名空间>:<global_steps>`。旧条目占着空间等淘汰；只支持把 salt 算进哈希的 connector（如 `MooncakeStoreConnector`）。
>
> `salt` 的原理：prefix cache 按内容的哈希查找，salt 是哈希的一部分。版本号从 7 变成 8，同一段 prompt 算出的哈希就不同，第 7 版权重留下的 KV 还在存储里，但**永远不会再被命中**。所以这个模式下每次更新都必须给出 `global_steps`，否则版本变了 salt 没变，旧 KV 就会被当成新的用。

### 5. 怎样确认换对了

传错权重通常不报错，只能靠对账：

| 方法 | 查出什么 | 谁在用 |
|---|---|---|
| 传输途中的校验值 | 字节在路上损坏、缓冲被提前覆盖 | `delta_sharded` 每个桶一个校验和，`sharded_nixl` 每段切片一个 64 位校验值 |
| 同步后逐张量比较 | 漏传、映射错、切片取错 | slime 的 `--check-weight-update-equal` |
| 固定 prompt 贪心生成，和训练器前向的 argmax 比 | 上面都对，但加载后的处理错了（scale、MLA 吸收、tied embeddings） | 不依赖框架，最朴素也最可靠 |

Table: 三种核对权重同步的方法

### 6. 版本号只在同步成功后推进

推理引擎要知道自己在用哪个版本的权重：异步形态下样本要带「由第几步的权重生成」的标签，部分 rollout 下一条序列的不同段来自不同版本。verl 在权重写完之后 `set_global_steps(global_steps)`，agent loop 把它记进每条轨迹。

**同步是版本号唯一的推进点**。某个实例没收到新权重、版本号却推进了，比同步慢危险得多：样本带着错的标签进训练，后面的修正全都按错的版本算。版本号怎样用（staleness 的上限、部分 rollout、重要性比、样本缓冲的淘汰）在[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)里讲。

## 十、本文小结

### 1. 要点回顾

- **同步是布局加传输**：两边的名字、融合方式、切法、精度都不同，以 HF 的名字和形状为中间语言对上。
- **QKV 是交错的**：按组还原才能拆对，顺序切不报错但内容是错的。
- **默认的路慢在单点**：全模型经过 rank 0，235B 要 22 秒（Megatron）到四分多钟（VeOmni），训练侧加卡不会变快。
- **分桶让峰值显存与模型大小无关**：一个 2048 MB 的桶加双缓冲，总时间 ≈ 桶数 × 最慢的一步。
- **直写去掉单点**：每个训练 rank 把「手里的字节 ∩ 对方要的区间」直接写过去，235B 从 21.7 秒降到 6.35 秒，瓶颈转到推理侧装桶；1T 级模型已有 1.3 秒到 7.5 秒的公开结果。
- **FP8 减半字节，但 scale 必须一起传**：漏了不报错，输出全是噪声。LoRA 只传 adapter，8B 上约 340 MB。
- **增量只传变化的位置**：bf16 的间隔比一步的改动大得多，dense 每步 1–3% 变化，235B 上比全量快 21 倍；跨集群时经对象存储发布。
- **671B 一次同步**：FP8 副本走全量 30–80 秒；bf16 副本直写外推 8–9 秒、增量外推 12–15 秒。
- **换权重时引擎要停**：先中断在飞请求，原地换，全部成功才恢复；失败就停着，版本号只在成功后推进。

### 2. 速查表

| 项 | 公式、做法与数字 |
|---|---|
| 全量字节 | fp32 $$4N$$（verl 的 FSDP / VeOmni 默认）· bf16 $$2N$$（Megatron）· FP8 $$N$$ 加万分之二的 scale |
| 增量字节 | dense 约 (1–3%) · $$2N$$，MoE 早期约 (0.02–0.05%) · $$2N$$，另加每个位置 4 字节的下标 |
| LoRA 字节 | 层数 × rank × $$\sum(d_{in} + d_{out})$$ × 2；8B、rank 64 约 340 MB |
| 链路带宽 | NVLink 450 GB/s · IB 400 Gb/s = 50 GB/s 理论、8–10 GB/s 实测有效（只有 rank 0 发送的 NCCL）· PCIe pinned 25 GB/s |
| 全量经 rank 0 | $$T \approx$$ 全量字节 ÷ 单源有效带宽 + 全模型 all-gather + rank 0 物化；235B：约 250 s（VeOmni，fp32）、22 s（Megatron，bf16） |
| CPU 中转 + P2P | offload、传输、加载三段重叠；1T、几千张 GPU 约 20 s |
| 分片直写 | $$T \approx \max$$(训练 rank 的分片 ÷ 网卡, 推理 worker 的字节 ÷ 装桶速度)；235B：6.35 s |
| 增量 | $$T \approx$$ diff + 稀疏 gather + 固定开销，几乎不随 $$N$$ 变；32B–235B：6–15 s |
| 桶 | 默认 2048 MB；峰值 2 个桶；次数 = 全量字节 ÷ 桶大小 |
| 异步空转 | $$T_{sync} / (k \cdot T_{mb} + T_{sync})$$ |
| 同步顺序 | 关闸门、abort → 释放 KV → 建组 → send 与 receive 并行（`start_reload` → 逐桶加载 → `finish_reload`）→ 清缓存 → `set_global_steps` → finalize → 恢复 KV → 开闸门 |

Table: 权重同步的速查表

**落地顺序**：

1. **先跑通对账**：固定几个 prompt 贪心生成，同步前后各和训练器的 argmax 比一次。后面每换一个后端都用它验收。
2. **用默认的路**：共置用 `naive`，分离用 `nccl`，记下一次同步的秒数和它占一步的比例。
3. **占比超过 5% 再换**：推理侧是 vLLM bf16 上 `sharded_nixl`；要更高的同步频率就上增量。
4. **推理侧要 FP8**：先用全量后端，对账重点查 scale。
5. **调桶大小**：只在共置显存紧张、或推理侧装桶成为瓶颈时动它。

想看清三步流水，可以用 100 行写一个最小的 FSDP2 → vLLM 同步：训练 2 卡、vLLM TP = 2 两卡，训练侧 `state_dict()` 逐参数 `full_tensor()`、装 512 MB 的桶、`dist.broadcast` 到 vLLM 的 rank，vLLM 侧 `collective_rpc("load_weights", ...)`；用 `torch.cuda.Event` 分别量 gather、广播、加载的时间，和[双缓冲](#22-双缓冲填传装三步重叠)的公式对一遍，再把桶改成 64 MB 与 2 GB 各跑一次。

## 十一、自测

1. Megatron 的 QKV 权重与 HF 的 `q_proj` / `k_proj` / `v_proj` 差在哪？2 个组、每组 2 行 q 时，按顺序切会切错哪几行？

   <details markdown="1"><summary>答案</summary>

   Megatron 按 query group 交错：`q0 q1 k0 v0 q2 q3 k1 v1`；HF 是三个独立矩阵。顺序切会把前 4 行 `q0 q1 k0 v0` 当成 q，`q2 q3` 当成 k，`k1 v1` 当成 v：形状全对，内容错，不报错。要先还原出组这一维再拆。

   </details>

2. “逐参数 all-gather → rank 0 广播”为什么与网络快慢无关地慢？

   <details markdown="1"><summary>答案</summary>

   全模型的每个字节都要先在 rank 0 收齐：每个参数都要 all-gather 成完整张量，再由这一个源头发出全部字节（235B 按 VeOmni 默认的 fp32 是 940 GB）。训练侧加卡不会加源头，所以不会变快——verl 的测量里训练侧从 16 卡加到 32 卡，NCCL 只从 21.7 秒变到 21.5 秒。`sharded_nixl` 让每个 rank 直接发自己那片，去掉的就是这一个点。

   </details>

3. 分桶、双缓冲各解决什么？6 个桶，填 2 格、传 4 格、装 1 格，总共几格？

   <details markdown="1"><summary>答案</summary>

   分桶让每次传输的字节数固定、次数 = 全量字节 ÷ 2048 MB，峰值显存只有两个桶，与 $$N$$ 无关；双缓冲让填、传、装在两块缓冲上重叠。总时间 = 6 × 4 + 开头填第一桶 2 + 末尾装最后一桶 1 = 27 格，不重叠要 6 × 7 = 42 格。

   </details>

4. 参数形状 `[4, 4]`、bf16，训练侧 2 个 rank 按行切，推理侧 TP = 2 按列切。训练 rank 1 要给推理 TP 0 写哪几个字节，写到它的哪里？

   <details markdown="1"><summary>答案</summary>

   每行 4 个数、8 字节，rank 1 持有第 2–3 行，即展平后的字节 `[16, 32)`。TP 0 要列 0–1，每行的前 4 个字节：第 2 行是 `[16, 20)`，第 3 行是 `[24, 28)`，共 2 段、每段 4 字节、行距 8 字节。TP 0 的本地形状是 `[4, 2]`，第 2–3 行占它的后 8 个字节，所以写到 `dst 8`。

   </details>

5. 为什么 0.5 附近的权重改动 $$10^{-6}$$，推理侧收不到变化？这些改动丢了吗？增量同步为什么在 MoE 上收益更大？

   <details markdown="1"><summary>答案</summary>

   bf16 在 0.5 附近相邻两个数差 0.0039，改动只有它的四千分之一，舍入后还是原来那个数。没有丢：训练侧的 fp32 主权重记着，累积够了 bf16 才跳一格。MoE 每步只有被路由到的专家更新，变化比例更低（早期 0.02–0.05%，dense 是 1–3%），而它的全量路径又最贵，所以省得最多。

   </details>

6. 同步形态一步 10 分钟、同步 60 秒；异步形态 $$k = 2$$、$$T_{mb} = 2$$ 分钟、同步 60 秒：各浪费多少？

   <details markdown="1"><summary>答案</summary>

   同步：60 / 600 = 10%，该换直写或增量了；异步：rollout 池空转 $$T_{sync} / (k T_{mb} + T_{sync}) = 60 / 300 = 20\%$$。同步越快，$$k$$ 能取得越小（样本越新）而不多付空转。

   </details>

[^q0]: **映射**：Megatron 的分片先跨 PP 广播、再在 TP / EP 组内收齐，换成 HF 的名字与形状（拆交错的 QKV、拆 gate / up、专家本地编号 → 全局编号），在训练侧量化到 FP8（scale 是必须一起传的权重），推理侧再按 TP8 / DP4 / EP32 取自己那份（[第二章](#二名字与形状三套命名怎样对上)、[第三章](#三切法同一个参数在两边怎样切)、[第六章](#六量化与-lora换成更小的权重发)）。**字节**：671B FP8 约 671 GB。**链路与时间**：跨机走 IB / RDMA；verl v0.10.0 里 FP8 副本只能走全量，经 rank 0 广播，单张网卡的理论下界 13 秒，估算 30–80 秒；checkpoint-engine 的 CPU 中转是二十秒量级。推理侧改用 bf16，就可以让每个训练 rank 直接写自己的分片，外推 **8–9 秒**（[第四章](#四默认的路收齐分桶发送)、[第五章](#五不收齐每个训练-rank-直接写)、[第八章](#八一次同步多少秒选哪种)）。
[^q1]: MoE 早期每步只有 0.02–0.05% 的参数字节变化，671B 的 bf16 是 1.34 TB，变化的值不到 1 GB，但在 verl v0.10.0 里要求推理侧是 bf16，FP8 副本用不了。每个 rank 对自己的分片做 diff、只发变化的位置，时间几乎不随模型变大：235B 实测 11–15 秒，比同机器上的全量快 21 倍，671B 外推 12–15 秒。省的不只是字节，还有「全模型经过一个 rank」。详见[第七章](#七只传变化增量同步)、[第八章](#八一次同步多少秒选哪种)。
