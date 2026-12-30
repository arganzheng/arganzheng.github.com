---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（03）：权重同步——从训练分片到推理分片"
subtitle: "Weight Synchronization: From Training Shards to Inference Shards"
tags: [RL, verl, vLLM, Megatron, NCCL, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：源码与配置按 verl v0.10.0、vLLM v0.35.0 核对。差别最大的是跨机全量同步：新增 `sharded_nixl` 后端，每个训练 rank 直接写给需要它的推理 worker，不再先收齐到 rank 0（[第四章第 5 节](#5-sharded_nixl每个训练-rank-直接写)）；NCCL 后端默认让 rank 0 同节点的训练卡一起转发。

一步 RL 有两次同步：样本从推理引擎进训练器（[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)），新权重从训练器回推理引擎。这一篇讲后一次。每一步训练结束，优化器改完了参数，推理引擎里的那份权重就旧了。把新权重送过去听起来是一次拷贝——8B 模型 32 GB（verl 的 FSDP 训练侧默认按 fp32 发），NVLink 一秒以内、InfiniBand 几秒。但两边的权重**不是同一个形状的东西**：训练器里它是 FSDP 按第 0 维切成 64 份的 DTensor，或者 Megatron 的 TP = 4 × PP = 8 × EP = 32 分片，QKV 三个矩阵融合成一个、专家堆叠成一个大张量、名字是 `decoder.layers.3.self_attention.linear_qkv.weight`；推理引擎里它是 vLLM 按 TP = 8 切的列、专家按 EP = 32 分到各卡、可能是 FP8 加一组 128 × 128 的块缩放、名字是 `model.layers.3.self_attn.qkv_proj.weight`。所以"同步"是两件事：**布局**（怎样从一种切法映射到另一种）和**传输**（字节从哪张卡到哪张卡、走哪条链路）。前者决定要不要在中间过一遍"完整张量"、由谁过；后者决定秒数。

秒数的量级：8B 在 NVLink 内不到一秒、跨机几秒；32B 跨机十几秒；235B 的 MoE 用最朴素的做法——每个参数 all-gather 成完整张量、rank 0 广播——要**四分多钟**（VeOmni 训练侧、fp32），而用 verl 的增量同步（每个训练 rank 只对自己那片分片做字节 diff、只传变化的位置）是 **12–15 秒**，且从 32B 到 235B 几乎不随模型变大而变长。全量也可以不经过完整张量：Megatron 训练侧的 235B，每个训练 rank 直接把自己那片写给需要它的推理 rank（`sharded_nixl`）是 **6.35 秒**，同一组机器上经 rank 0 的 NCCL 广播是 21.7 秒。这些差距不在链路带宽，在"谁持有完整张量"这个设计决定。

传输走哪条链路，先看训练器和推理引擎在不在同一张卡上：在同一张卡上（共置）走 CUDA IPC，不在同一台机器上（分离）走网络。两种本篇都讲，秒数的账以跨机为主；共置、分离、异步三种形态各用哪条路径见[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)。

这一篇把同步拆成布局与传输两半，各自把步骤、字节数、时间算清楚：

1. **布局一侧**：名字与形状的映射（Megatron-Bridge 做的事）、FSDP 与 Megatron 各自导出的形态、为什么"先 all-gather 再广播"在大模型上不可行；
2. **传输一侧**：CUDA IPC、NCCL 广播、NIXL / Mooncake 的 RDMA 点对点（一个出口的环，或每个训练 rank 直接写）、经 CPU 或磁盘中转的 checkpoint 路径，以及分桶与流水；
3. **两个把字节数压下去的手段**：量化传输与增量同步；
4. **正确性**：同步中途推理引擎能不能生成、哪些"权重之外的权重"会漏。

本篇的核心问题：

> **训练器是 Megatron TP=4、PP=8、EP=32 的 671B MoE，推理引擎是 vLLM TP=8、DP=4、EP=32 的 FP8 副本，两边在不同机器。一次同步要做哪几步映射、传多少字节、走哪条链路、至少几秒？[^q0] 增量同步能省多少？[^q1]**

版本：verl v0.10.0（`verl/checkpoint_engine/`、`verl/workers/rollout/vllm_rollout/`、`docs/advance/delta_weight_sync.md`、`docs/advance/sharded_nixl_weight_sync.md`）、vLLM v0.35.0、Megatron Core 0.21.0 与 Megatron-Bridge v0.8.0。带宽按 H100 节点：NVLink 450 GB/s 单向、每卡一张 400 Gb/s ConnectX-7（50 GB/s）、PCIe pinned 25 GB/s。

## 一、总览

本文按**权重同步的两半**组织：第二、三章是布局，训练器和推理引擎的名字、形状、切法不同，怎样对上、要不要物化完整张量；第四、五章是传输，字节走哪条链路、怎样分桶流水；第六、七章是挂在布局这一半上的两个压字节手段，量化和增量；第八章把前面的结论合成几个场景下一次同步的秒数；第九章讲怎样确认同步过去的权重是对的。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：布局两章、传输两章、压字节两章，再算秒数、查正确性
flowchart TB
    subgraph LAY["布局（第二、三章）"]
        direction TB
        C2["<b>布局之一：名字与形状（第二章）</b><br/>• 三套命名<br/>• Megatron-Bridge 的映射<br/>• MoE 与 MLA 的特殊之处"]
        C3["<b>布局之二：分片到完整再到分片（第三章）</b><br/>• FSDP 与 Megatron 的导出<br/>• 全模型经 rank 0 为什么不可行"]
        C2 -- "名字对上了，切法怎么转" --> C3
    end
    subgraph TR["传输（第四、五章）"]
        direction TB
        C4["<b>传输方式（第四章）</b><br/>• CUDA IPC、NCCL 广播<br/>• NIXL / Mooncake 环形点对点<br/>• sharded_nixl：每个训练 rank 直接写<br/>• 经 checkpoint 中转"]
        C5["<b>分桶与流水（第五章）</b><br/>• 为什么分桶<br/>• 三步流水<br/>• bucket 大小"]
        C4 -- "链路选定，怎样压峰值、叠时间" --> C5
    end
    subgraph BY["压字节（第六、七章）"]
        direction TB
        C6["<b>量化传输（第六章）</b><br/>• 推理侧是 FP8 时<br/>• LoRA 只传 adapter"]
        C7["<b>增量同步（第七章）</b><br/>• 每步变化的参数字节<br/>• delta_sharded 的机制与测量"]
        C6 -- "在流的入口压字节" --> C7
    end
    C8["<b>一次同步多少秒（第八章）</b><br/>• 8B 到 671B 的账<br/>• 同步在步时间里的比例<br/>• 与共置显存切换的对比"]
    C9["<b>正确性（第九章）</b><br/>• 同步中的推理引擎<br/>• 权重之外的权重<br/>• 版本"]
    C3 -- "(name, tensor) 流交给传输" --> C4
    C5 -- "在流的出口压字节" --> C6
    C7 -- "各种做法合起来要几秒" --> C8
    C8 -- "快了之后，确认没传错" --> C9
    classDef layout fill:#e3f2fd,stroke:#1565c0;
    classDef trans fill:#fff8e1,stroke:#f9a825;
    classDef bytes fill:#e8f5e9,stroke:#2e7d32;
    classDef sum fill:#f5f5f5,stroke:#616161;
    class C2,C3 layout;
    class C4,C5 trans;
    class C6,C7 bytes;
    class C8,C9 sum;
```

**说明**：

- **名字与形状**：训练器、HF、推理引擎三套命名，融合的 QKV、gate/up 和堆叠的专家要拆开映射（[第二章](#二布局之一名字与形状)）。
- **分片到完整再到分片**：训练侧的分片要先变成完整参数再按推理侧的切法重切；全模型经 rank 0 物化是朴素做法慢的原因（[第三章](#三布局之二从分片到完整再到分片)）。
- **传输方式**：五条链路的带宽与要求，NCCL 广播与 NIXL 环为什么在基准里打平，`sharded_nixl` 怎样去掉训练侧的单个出口（[第四章](#四传输方式)）。
- **分桶与流水**：gather、装桶、发送三步重叠，峰值显存由最大张量加两个 bucket 决定（[第五章](#五分桶与流水)）。
- **量化传输**：推理侧是 FP8 时由训练侧在流的出口量化，字节减半，scale 也要一起传（[第六章](#六量化传输)）。
- **增量同步**：每个 rank 只对自己的分片做 diff，只传变化的位置，稳态下没有任何 rank 持有完整模型（[第七章](#七增量同步delta_sharded)）。
- **一次同步多少秒**：8B 到 671B 几个场景下全量、增量、共置各要几秒，同步占步时间多少，异步下同步频率怎样取（[第八章](#八一次同步多少秒)）。
- **正确性**：同步期间推理引擎上的请求怎么办，权重之外还要同步什么，版本号怎样记（[第九章](#九正确性)）。

### 1. 671B 训练分片到 FP8 推理副本：一次同步几步、几秒

671B MoE（DeepSeek-V3 规格：61 层、每层 256 个路由专家 + 1 个共享专家、MLA 注意力），训练器 Megatron TP = 4、PP = 8、EP = 32（普通 DP = 8，共 256 卡），推理引擎 vLLM TP = 8、DP = 4、EP = 32 的 FP8 副本（32 卡一个实例），两边在不同机器。EP 和 TP、DP 用的是同一批卡，不相乘：训练侧每个 PP stage 有 4 × 8 = 32 卡，EP 正好铺满；推理侧 verl 要求 EP = TP × DP = 32。一次同步：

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

| 做法 | 瓶颈在哪 | 671B FP8 的一次同步 |
|---|---|---|
| 朴素：逐参数 all-gather → rank 0 广播 | rank 0 一个源头，全模型都要先在它那里收齐 | 单张网卡理论 13 s（50 GB/s），实测量级 30–80 s（有效 8.5–21.7 GB/s，见[第八章](#八一次同步多少秒)） |
| CPU 中转 + P2P（checkpoint-engine） | 训练侧 offload 与节点内广播 | 20–30 s 量级（MoonshotAI 的 checkpoint-engine 报告 1T 模型在几千张 GPU 上约 20 s） |
| 分片直写（`sharded_nixl`） | 没有单点，所有训练卡的网卡一起发；瓶颈转到推理侧装桶 | 当前不支持量化的推理侧；推理侧改用 bf16 时约 8–9 s（按 235B 的实测外推，见[第八章](#八一次同步多少秒)） |
| 增量（`delta_sharded`） | 每 rank 对自己那片做 diff + 稀疏 gather | 当前同样要求推理侧 bf16；12–15 s，几乎不随模型变大（verl 报告 32B–235B 持平） |

Table: 四种做法的瓶颈与 671B 一次同步的量级

所以这个例子里推理侧选不选 FP8，不只决定显存，也决定能走哪条同步路径：FP8 副本只能走"训练侧收齐、量化、发出去"的全量路径，bf16 副本才能用分片直写和增量。

增量同步能省多少：dense 模型每步只有 1–3% 的参数字节变化、MoE 早期只有 0.02–0.05%，线上传输的字节数按这个比例缩；但真正省下的是**"没有任何一个 rank 持有完整模型"**——全模型 all-gather 与 rank 0 的物化都没了，这一项与网络快慢无关，所以 verl 文档里 7B 到 235B 的跨机测量都有提速，从 1.3 倍到 21 倍。

### 2. 两半问题

|  | 布局（layout） | 传输（transport） |
|---|---|---|
| 问题 | 两边的切法、名字、dtype 不同，怎样对上 | 字节从训练卡到推理卡走哪条链路 |
| 输入 | 训练器的分片元数据（DTensor spec / Megatron 并行度） | 拓扑（共置 / 分离）、集群固定还是弹性 |
| 输出 | HF 名字 + 完整形状 + 目标 dtype 的张量流 | 每张推理卡收到自己那份 |
| 决定 | 要不要物化完整张量、由谁物化 | 带宽、峰值显存、对进程组的要求 |
| verl 里 | Megatron-Bridge、FSDP 的 get_per_tensor_param | checkpoint_engine/\*（naive / nccl / nixl / mooncake / kimi / sharded_nixl / delta_sharded / vllm_\*） |

Table: 权重同步的两半问题：布局与传输

两半之间的接口是一个**流**：`(name, tensor)` 的生成器，名字是 HF 命名、张量是完整形状（或 delta 的稀疏表示），dtype 是推理侧要的。checkpoint engine 只管把这个流分桶送到对面，不知道 FSDP 还是 Megatron；引擎后端只管产出这个流，不知道对面是 vLLM 还是 SGLang。这层分工让 verl 能用同一套传输代码服务 FSDP / Megatron / VeOmni 等训练后端与 vLLM / SGLang / TRT-LLM 三种推理后端。

有两个后端绕开了这个接口：`sharded_nixl` 与 `delta_sharded` 声明了 `send_weights_takes_engine = True`，`send_weights` 收到的是训练引擎本身，由它们自己去取**每个 rank 的本地分片**，而不是一个已经收齐的完整张量流。原因就在接口的定义里——流里的张量"形状完整"，走这个接口就必须先 all-gather。

把两半串起来，一次同步是一条流水线，两个压字节的手段都挂在布局这一半上，但目前只能二选一：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：一次权重同步的两半：布局管「对不对」，传输管「几秒」，中间是一个 (name, tensor) 流
flowchart TB
    SRC["<b>起点：训练器里的权重</b><br/>• Megatron TP=4 × PP=8 × EP=32 的分片，或 FSDP 的 DTensor<br/>• QKV 融合成一个 GEMM、本地专家堆成一个大张量<br/>• 名字形如 decoder.layers.3.self_attention.linear_qkv.weight"] --> LAY["<b>第一半：布局（第二、三章）</b><br/>• 分片跨 PP 广播，再在 TP / EP 组内 all-gather 成完整参数<br/>• 名字与形状映射：拆交错的 QKV、拆 gate/up、专家逐个拆开、MLA 的低秩投影<br/>• 它决定的是「要不要物化完整张量、由谁物化」"]
    LAY --> IFACE["<b>两半之间的接口</b><br/>一个 (name, tensor) 生成器——HF 命名、完整形状、推理侧要的 dtype"]
    IFACE --> TRANS["<b>第二半：传输（第四、五章）</b><br/>• CUDA IPC（共置）、NCCL 广播、NIXL / Mooncake 的 RDMA 环形点对点、CPU 或磁盘中转<br/>• 分桶 2048 MB，gather / 装桶 / 发送三步重叠<br/>• 它决定的是「几秒」和「峰值显存」"]
    TRANS --> DST["<b>终点：推理引擎里的权重</b><br/>• vLLM TP=8、DP=4、EP=32 的 FP8 副本，每卡写入约 23 GB<br/>• load_weights 按名字找到目标张量，取自己那片<br/>• 收尾两件事：prefix cache 失效、记下权重版本号"]
    classDef side fill:#f5f5f5,stroke:#616161;
    classDef half fill:#e3f2fd,stroke:#1565c0;
    classDef iface fill:#fff8e1,stroke:#f9a825;
    class SRC,DST side;
    class LAY,TRANS half;
    class IFACE iface;
```

**说明**：

- **图里画的是经过完整张量的那条路**，`naive`、`nccl`、`nixl`、`mooncake`、`kimi_ckpt_engine` 都走它。`sharded_nixl` 与稳态的 `delta_sharded` 跳过中间的接口，从分片直接到传输。
- **布局这一半决定快慢，传输那一半只决定秒数的系数**。朴素做法与增量同步最多差二十倍，两者走的是同一条 IB 链路。差别在布局这一半——前者要求某个 rank 持有完整模型，后者让每个 rank 只碰自己那片，详见[第三章](#三布局之二从分片到完整再到分片)。
- **接口是一个流，而不是一个文件或一张表**。`(name, tensor)` 的生成器是懒的：一个参数 all-gather 出来、装进 bucket、发走、就释放，所以峰值显存是「最大的那个张量 + 两个 bucket」而不是模型大小，见[第五章](#五分桶与流水)。
- **两个压字节的手段都挂在布局这一半**：量化（[第六章](#六量化传输)）挂在流的出口，把 bf16 的 1.34 TB 变成 FP8 的 0.67 TB；增量（[第七章](#七增量同步delta_sharded)）绕开这个流，每个 rank 从本地分片里挑出变化的位置再发，顺带把「谁持有完整模型」这个问题取消了。两者目前不能叠加：增量比较的是 bf16 字节，推理侧是 FP8 时用不了。
- **传输那一半真正在挑的是「有几个出口」**。NCCL 广播与 NIXL 环在 verl 的基准里打平，不是因为两种协议一样快，而是因为两者都被训练侧的单个出口卡住；`sharded_nixl` 同样用 NIXL，把出口换成全部训练 rank，235B 上就快到三分之一以下，见[第四章](#四传输方式)。

### 3. 一次同步里出现的中间对象

同步不是「把一块内存拷到另一块」：中间会凭空多出一批只活几毫秒到几秒的对象，而它们才是峰值显存和主机内存的来源：

| 对象 | 谁创建 | 活多久 | 占多少 | 哪些做法才有它 |
|---|---|---|---|---|
| 单个参数的完整张量 | 训练侧的 all-gather | 一个 bucket 的时间，发走即释放 | 最大那个张量的大小（671B 的 embedding / lm_head 是几 GB） | 除 `sharded_nixl` 与稳态的增量同步外都有 |
| 写入计划 `WriteSlice` 表 | 每个训练 rank 第一次同步时算 | **整个作业**，按 digest 缓存 | 只有元数据：每段的 bucket、偏移、长度 | 只有 `sharded_nixl` |
| 发送侧 bucket 缓冲 | checkpoint engine | 一次同步，循环复用 | bucket 大小 × 流水深度（verl 默认 2048 MB，可调） | 所有做法 |
| 接收侧 bucket 缓冲 | 推理 worker | 同上 | 同上 | 跨机的做法；共置的 CUDA IPC 直接映射发送侧那块显存，不另占 |
| FP8 的块缩放 `weight_scale_inv` | 量化 kernel | 和权重一样长 | 每 128 × 128 块一个 fp32，是 FP8 权重字节的 4 / 16384，约万分之二 | 只有量化传输；**它是训练侧没有的张量，必须一起传** |
| CUDA IPC handle | 发送侧导出，接收侧 rebuild | 一个 bucket | 0——只是个句柄，字节没动 | 只有共置 |
| pinned CPU 中转缓冲 | checkpoint-engine 的 CPU 路径 | 一次同步 | 全模型大小（671B FP8 要 670 GB 主机内存） | 只有 CPU / 磁盘中转 |
| 上一版权重的 CPU 快照（默认 pinned） | `delta_sharded` 第一次同步时建 | **整个作业** | 每 rank 等于自己分片的大小 | 只有增量同步 |
| 权重版本号 `global_steps` | 推理 server | 整个作业，每步加一 | 一个整数 | 异步形态必需 |
| prefix cache 的哈希表与块引用 | 推理引擎的调度侧 | 同步后整个作废 | 很小 | 所有做法 |

Table: 一次权重同步里出现的十样中间对象：谁创建、活多久、占多少、哪些做法才有

**结论**：

1. **峰值显存不由模型大小决定，而由「最大的那个完整张量 + 两个 bucket」决定**。这就是分桶存在的理由，也是为什么 bucket 大小是个真旋钮而不是实现细节。
2. **增量同步是用空间换链路**：它常驻一份 CPU 快照（每 rank 等于自己分片的大小，不是全模型），换掉了「全模型经一个 rank」这件事。这笔交换之所以划算，是因为快照摊在整个训练 world 上，而单点出口不会随 world 变大而变宽。
3. **寿命特殊的是这几行**：写入计划、CPU 快照与版本号跨步存活，prefix cache 每步作废，块缩放和权重一样长。其余几行都只活一次同步之内——同步结束后这张卡上应该一个字节都不剩，剩了就是碎片。

> [!NOTE] Java 经验参照：两边的类定义不一样
>
> 把一个对象从一个进程送到另一个进程，而两边的类定义不同、中间要一层手写的 DTO 转换——这件事 Java 工程师很熟。不成立的地方在于「写错了会不会被发现」：Java 的序列化格式是自描述的，字段带名字或 tag，少一个字段、类型对不上，反序列化当场抛异常。这里传过去的是裸字节加一份双方约定好的 meta，名字映射错了、交错的 QKV 拆错了顺序、专家编号算偏了一位，接收方照样把字节写进某个张量里——**不报错，只是下一步生成出来的是乱码**。所以[第九章](#九正确性)的正确性要靠对账（逐张量校验和、同一个 prompt 上贪心生成逐字节比较），而不是靠异常。

### 4. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 布局：名字与形状 | HF ↔ Megatron 的融合权重怎样映射，MoE 与 MLA 特殊在哪 |
| 三 | 布局：从分片到完整再到分片 | FSDP / Megatron 各怎样导出，为什么全模型经 rank 0 不可行 |
| 四 | 传输方式 | CUDA IPC、NCCL 广播、NIXL / Mooncake、`sharded_nixl` 分片直写、vLLM 自带引擎、checkpoint 中转各要什么、何时用 |
| 五 | 分桶与流水 | bucket 大小、三步重叠、峰值显存 |
| 六 | 量化传输 | FP8 / MXFP4 的 scale 怎么算、在哪量化 |
| 七 | 增量同步 | `delta_sharded` 的机制、字节数与测量 |
| 八 | 一次同步多少秒 | 8B 到 671B 各场景的账；异步下的同步频率 |
| 九 | 正确性 | 同步中的生成、权重之外的权重、版本 |
| 十 | 小结 | 要点、速查表、下一篇 |
| 十一 | 自测 | 5 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、布局之一：名字与形状

### 1. 三套命名

同一个 Llama / Qwen / DeepSeek 层，在三个地方长得不一样：

| 部件 | HF（checkpoint 与 vLLM 的"语言"） | Megatron Core（训练器） | vLLM 内部 |
|---|---|---|---|
| 注意力 | `model.layers.3.self_attn.q_proj.weight`<br/>`model.layers.3.self_attn.k_proj.weight`<br/>`model.layers.3.self_attn.v_proj.weight` | `decoder.layers.3.self_attention.linear_qkv.weight`：Q、K、V 交错融合成一个 [h + 2·h_kv, d] 的矩阵 | `model.layers.3.self_attn.qkv_proj.weight`：Q、K、V 顺序拼接 |
| MLP | `model.layers.3.mlp.gate_proj.weight`<br/>`model.layers.3.mlp.up_proj.weight` | `decoder.layers.3.mlp.linear_fc1.weight`：gate 与 up 拼接 | `model.layers.3.mlp.gate_up_proj.weight` |
| 专家 | `model.layers.3.mlp.experts.17.down_proj.weight` | `decoder.layers.3.mlp.experts.linear_fc2.weight17`，或 GroupedGEMM 的堆叠张量 [E_local, ...] | `model.layers.3.mlp.experts.routed_experts.w2_weight[17]`：堆叠成 [E, ...] 的一个大张量 |

Table: 同一层在 HF、Megatron Core、vLLM 里的三套命名

三点差别：

1. **融合**：Megatron 把 QKV、gate/up 融合成一个 GEMM，且 QKV 的融合是按注意力组**交错**的，不是顺序拼接——拆开时要按 `num_query_groups` 重排；
2. **专家堆叠**：Megatron 的 GroupedGEMM 与 vLLM 的 FusedMoE 都把本地专家堆成一个张量，但堆的是各自 EP 分组下的本地专家，顺序与编号不同；
3. **dtype 与量化布局**：推理侧 FP8 的 `weight_scale_inv`、MXFP4 的 `weight_scale` 是训练侧根本没有的张量。

所有映射都以 **HF 命名 + HF 形状**为中间语言：训练侧把自己的分片翻译成 HF 张量流，推理侧的 `load_weights()` 本来就会读 HF checkpoint、自带 HF → 内部的映射（vLLM 里 Qwen3、Llama 这些模型类的 `hf_to_vllm_mapper`，DeepSeek-V3 仍是 `load_weights` 里的 `stacked_params_mapping`）。于是训练侧只需要做"mcore → HF"这半程。

![同一层的参数在 Megatron Core、HF、vLLM 里的名字、形状与映射](/img/in-post/weight-sync-three-naming-schemes.svg)

**说明**：

- 形状取 Qwen3-32B 的第 3 层：隐藏维 5120，64 个 q 头、8 个 query group、头宽 128，所以 `linear_qkv` 的第 0 维是 8192 + 2 × 1024 = 10240。图里都是未按 TP 切分的完整形状。
- `linear_qkv` 的行按 query group 交错：每组 8 个 q 头、1 个 k 头、1 个 v 头，共 8 组。vLLM 的 `qkv_proj` 是 Q、K、V 三整块顺序拼接。两者形状相同、行序不同。
- 左半段由 Megatron-Bridge 的映射表在训练侧做：拆 QKV 的是 `QKVMapping`，拆 gate / up 的是 `GatedMLPMapping`，改名的是 `AutoMapping`。
- 右半段由 vLLM 的 `load_weights()` 在推理侧做：`hf_to_vllm_mapper` 把 `q_proj` / `k_proj` / `v_proj` 写进 `qkv_proj` 的三段，把 `gate_proj` / `up_proj` 写进 `gate_up_proj` 的两段。

### 2. Megatron-Bridge

这半程在 verl 里由 **Megatron-Bridge**（NVIDIA 维护，verl 的 Megatron 后端唯一支持的转换层）完成：每个模型家族一张映射表，每条是"一个（或一组）mcore 参数 → 一个（或一组）HF 参数"加一个转换函数：

| 映射类型 | 例子 | 转换 |
|---|---|---|
| 一对一 | layernorm.weight → input_layernorm.weight | 改名 |
| 一对多（拆） | linear_qkv → q_proj, k_proj, v_proj | 按 query group 交错 → 顺序，切成三块 |
|  | linear_fc1 → gate_proj, up_proj | 沿第 0 维切两半 |
| 多对一（合） | （反向加载时用） |  |
| 专家 | experts.linear_fc1.weightE → experts.E.gate_proj / up_proj | 先按本地专家编号 → 全局编号，再拆 |
| TP 感知 | 列并行 / 行并行的参数按 TP 维 all-gather 后再拆 | 拆分要在 gather 之后：交错的 QKV 只有完整时才能正确拆 |

Table: Megatron-Bridge 映射表的映射类型

最后一行是布局问题里最容易错的地方：Megatron 的 TP 切法与 HF 的拆法**维度不同**——QKV 融合矩阵按 TP 切的是"每个 rank 拿几个注意力组"，HF 拆的是"Q / K / V 三块"，两种切法交叉，必须先 gather 成完整再拆。所以 Megatron 一侧导出完整 HF 张量的最小单位是"一个参数在 TP 组内 all-gather 一次"。

映射表覆盖 TP 与 EP 的组合和 Mamba 混合架构这样的新层类型（`GatedMLPMapping`、`FusedExpertMapping`、`MambaInProjMapping` 等），每种新模型都要补这张表，这是接一个新模型进 RL 训练时最常见的工作量。

### 3. MoE 与 MLA 的特殊之处

**专家**：Megatron 的 EP 把每层的 256 个专家分到 32 个 EP rank 上，每个 rank 持有 8 个**完整的**专家（expert TP = 1）；PP = 8 又让它只有八分之一的层。推理侧 vLLM EP = 32，每张卡也是每层 8 个专家，但没有 PP，要**全部层**的。所以一张推理卡要的专家散在 8 个 PP stage 上，每个 stage 各出自己那几层，编号从本地翻译成全局。DeepSeek-V3 规格 671B 里专家占 95% 以上的参数，**这部分的传输是点对点的天然形态**：每个专家在训练侧本来就是完整的，持有它的 rank 直接发给需要它的推理 rank 就行，不需要经过任何"完整模型"。全量路径没有利用这一点，它照样先在 EP 组内把所有专家收齐（[第三章第 3 节](#3-megatron-的导出)）。这是多源的点对点传输（[`sharded_nixl`](#5-sharded_nixl每个训练-rank-直接写)）在 MoE 上比单源广播有优势的结构性原因。

**MLA**：DeepSeek 的注意力把 K / V 压成一个低秩的 `kv_a_proj`（$$d_c = 512$$）加 `kv_b_proj`，Q 也有 `q_a / q_b` 两段；vLLM 为了 decode 效率会把 `kv_b_proj` 吸收进 Q / O 投影（weight absorption），这是加载时做的**推理侧变换**——权重同步只需送 HF 形状的 `kv_b_proj`，vLLM 自己重新吸收。但这意味着 `load_weights` 之后有一段推理侧的计算，且吸收后的张量不在 HF 命名里、每次同步都要重算。

**共享专家与 dense 层**：DeepSeek-V3 前 3 层是 dense MLP（multi-layer perceptron，多层感知机）、每层有 1 个共享专家，这些走注意力 / dense 层的 TP 路径。同一个模型里两条路径并存，映射表要分别覆盖。

### 4. 两条路径合起来

注意力 / dense 层与路由专家在同步里走的是两条路：前者要先在 TP 组内 gather 成完整张量、再拆融合；后者每个专家本地就是完整的，只改编号，在 EP 组内收齐。以总览里的 671B 为例：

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
    M1 & M2 --> Q["<b>在线量化 bf16 → FP8</b><br/>块 128 × 128 + weight_scale_inv"]
    Q --> T["<b>分桶 2048 MB → 传输</b><br/>NCCL 广播 / NIXL 环形点对点（第四章）"]
    T --> V["<b>vLLM TP = 8、DP = 4、EP = 32 的每张卡</b><br/>• load_weights 按 HF 名字找目标张量<br/>• 注意力：q / k / v 拼进 qkv_proj，取自己的 TP 切片<br/>• 专家：每层取自己那 8 个"]
```

两条路的差别决定了传输方式的选择：注意力一侧必须有人持有完整张量；专家一侧本来就没有人需要持有完整模型，训练 EP rank 可以把自己那 8 个专家直接发给需要它们的推理 rank。图里画的是推理侧为 FP8 时的全量路径，两类参数最后都汇到 rank 0 装桶；推理侧为 bf16 时，直接发这一步由 `sharded_nixl` 实现。

## 三、布局之二：从分片到完整再到分片

### 1. 为什么中间要过一遍"完整"

这一章讲默认的路：先收成完整张量再发。`sharded_nixl` 怎样跳过这一步，放在[第四章第 5 节](#5-sharded_nixl每个训练-rank-直接写)。

训练侧的切法（FSDP 的 `Shard(0)`、Megatron 的 TP 列 / 行）与推理侧的切法（vLLM 的 TP 按头 / 列）不一致，dtype 可能不同（verl 的 FSDP 训练侧默认 fp32、Megatron 训练侧 bf16，推理侧 bf16 或 FP8），参数名也不同，且中间要拆融合、要重排——所以即使两边在同一张卡上，也不能让推理引擎直接共享训练器的那块显存；最简单的做法是训练侧 gather 成完整 HF 张量，推理侧按自己的规则切。**"完整"只是逐参数的**——一次只有一个参数是完整的，流式处理——但它决定了两件事：

- 通信量：训练侧 all-gather 每个参数一次，总量 = 全模型字节（每 rank 接收 $$(1 - 1/tp)$$ 份）。8B 按 fp32 是 32 GB，在 NVLink 内可忽略；671B 的 Megatron 训练侧 bf16 是 1.34 TB，是 3 秒以上的纯 NVLink 时间，且 TP 组跨节点时走 IB 更慢。
- 谁持有它：如果所有训练 rank 都 gather（FSDP 的 `full_tensor()` 就是这样：每个 rank 都得到完整张量），然后只有 rank 0 发送，其余 rank 的 gather 白做；如果只有 rank 0 gather，其他 rank 要把分片发给它——都是"全模型经过一个点"。

![同一个权重参数的三种样子：FSDP2 的行分片、完整张量、vLLM 的列分片](/img/in-post/weight-sync-one-param-three-forms.svg)

**说明**：

- 例子是 Qwen3-32B 的 `o_proj.weight`：`[5120, 8192]`。训练侧按 verl 默认的 fp32 存，5120 × 8192 × 4 字节 = 167.8 MB，8 等分后每片 21.0 MB；推理侧是 bf16，每个 TP 分片 5120 × 1024 × 2 字节 = 10.5 MB。
- FSDP2 的 `Shard(0)` 沿第 0 维切，每个训练 rank 持有连续的 640 行；vLLM 里 `o_proj` 是 `RowParallelLinear`，沿第 1 维切，每个 TP rank 要 1024 列。
- 推理 rank 6 要的 1024 列（橙色）在 8 个训练 rank 手里各有一块 `[640, 1024]`，没有哪个训练 rank 能单独给出，所以先 all-gather。
- 完整张量逐个出现：`full_tensor()` 让 8 个训练 rank 各得一份，装桶发走后释放；推理 rank 收到完整张量，`load_weights()` 用 `narrow` 只拷自己那一条，拷进 bf16 参数时转精度。
- `q_proj` 在 vLLM 里按头切，也是第 0 维，但要和 k、v 一起装进 `qkv_proj`，同样先经过完整的 HF 张量。

### 2. FSDP 的导出

verl 的 FSDP 引擎 `get_per_tensor_param()`（`verl/workers/engine/fsdp/transformer_impl.py`）调用 `_get_per_tensor_param()`，不带 LoRA 时的主干：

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

`convert_weight_keys` 把 FSDP 包装后的名字换回 HF 名；括号里是懒生成器，取到哪个参数才 all-gather 哪个；`unfuse_moe_params` 把融合的专家拆成逐专家。推理侧要量化时，外层再套一个 `_rollout_weight_quantizer`（第六章）。

**说明**：

1. FSDP2 的 `state_dict()` 只拿引用，`full_tensor()` 时才 all-gather，所以峰值是一个参数；
2. FSDP1 要先 `load_fsdp_model_to_gpu` 把整个分片搬上卡再 unshard（FSDP2 没有这一步）；
3. LoRA 有两条路——`merge=True` 时先把 adapter 合进 base 再导出完整权重，`merge=False` 时只导 adapter、推理侧当 LoRA 加载（每步传的字节从全量降到 adapter 的几十到几百 MB，第六章）。

FSDP 的分片是"每个参数沿第 0 维切 $$n$$ 份"，与 HF 形状只差一次 concat，**没有 Megatron 那种融合 / 交错问题**——这是 FSDP 后端在权重同步上简单得多的原因。它还带来一个好处：`Shard(0)` 的一片在展平后的完整张量里就是**连续的一段字节**，`sharded_nixl` 和 `delta_sharded` 都靠这一点在本地算出自己那片的位置，不用通信（第四、七章）。

### 3. Megatron 的导出

Megatron 一侧多两层：PP 让每个 rank 只有部分层，TP 让每层的参数按列或行切。`get_per_tensor_param()` 经 Megatron-Bridge：对每个 HF 参数，持有它的 PP stage 先把分片广播给其他 stage（`broadcast_from_pp_rank`），再在 TP 组内 all-gather，做转换（拆 QKV、重排），产出 HF 张量（`bridge.export_hf_weights()`）。所以走这条路时，**每个 rank 都把全部层的完整张量过一遍**，不管自己持有哪几层。分片直写与增量同步不走这条路：两者都不调 `export_hf_weights()`，而是从各 rank 的本地分片出发（直写用 `get_per_tensor_param_hf_shard()`，增量用 `get_per_tensor_param_shard()`），借 Bridge 的转换函数探出每个元素在 HF 张量里的位置，每个 stage 只碰自己那几层。

EP 一侧：单个专家本地完整，但导出时还要在 EP 组内 all-gather 一次（`gather_from_ep_ranks`），把其他 EP rank 上的专家也收过来，再按全局编号改名；expert TP > 1 时，前面再多一次 TP 内 gather。

### 4. 全模型经 rank 0：为什么不可行

朴素 NCCL 引擎的路径是：所有训练 rank 各自 gather 出完整张量 → **只有 rank 0** 把张量装桶广播；其余 rank 也要把生成器走一遍（取每个权重本身就是一次 collective），但手里的完整张量直接丢掉。三个代价随模型线性增长：

- **rank 0 是唯一源头**：只经它那一张 400 Gb/s 网卡发时，全模型字节 ÷ 网卡带宽 = 671 GB / 50 GB/s = 13 秒的下界，实测有效带宽只有理论的六分之一左右（verl README 的基准：Qwen3-30B-A3B 61 GB bf16 跨 4 节点 IB，NCCL 与 NIXL 各约 7 秒，即 8–9 GB/s）。NCCL 后端默认让 rank 0 同节点的训练卡一起转发，能用上更多网卡（[第四章第 3 节](#3-nccl-广播一对多)），但数据仍要先在 rank 0 收齐；
- **全模型 all-gather** 在训练侧每个 rank 都发生一遍，NVLink 内 1.34 TB 是几秒，TP 组跨节点更慢；
- **rank 0 物化**：即使逐参数流式，rank 0 上要有 bucket、完整张量、all-gather 的中间缓冲，大 MoE 的单个专家堆叠张量可能就是几 GB。

verl 的 `delta_weight_sync.md` 给了直接的测量：Qwen3-235B-A22B（VeOmni EP8 × FSDP8，8 + 2 节点）全量 NCCL 广播 **246–266 秒**。VeOmni 引擎默认 `mixed_precision: true`，参数按 fp32 加载、原样发出，线上是 $$4N$$ = 940 GB，经一张 400 Gb/s 网卡的理论下界只有 19 秒，按上面 8.5 GB/s 的有效带宽算也只要约 110 秒；剩下的一多半，文档归到"全模型物化"这项与网络无关的固定开销上。

这项开销有多大，取决于训练侧怎样导出：`sharded_nixl_weight_sync.md` 里同一个模型换成 Megatron 训练侧（16 卡、B300 节点），经 rank 0 的 NCCL 广播是 **21.7 秒**，NIXL 环是 21.1 秒。两组测量的训练后端、线上精度、并行配置和机器都不同，不能互相比快慢；但后一组还给了一个干净的对照——训练侧从 16 卡加到 32 卡，NCCL 只从 21.7 变到 21.5 秒：**单一源头的同步不随训练侧变大而变快**。这就是"谁持有完整张量"比"链路多快"更重要的原因。

## 四、传输方式

### 1. 五条链路

verl 的 checkpoint engine 把传输抽象成三个接口——`send_weights`（训练侧，消费张量流并发送）、`receive_weights`（推理侧，产出张量流）、`get_weights`（推理侧从本地缓存取，用于每个实例独立更新）——`rollout.checkpoint_engine.backend` 选后端，默认 `naive`：

| 后端 | 通信库 | 拓扑 | 适用 | 弹性 |
|---|---|---|---|---|
| naive | torch.distributed | 同卡 CUDA IPC | 共置同步（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)） | — |
| nccl | NCCL | all_gather + 广播，rank 0 同节点的训练卡转发 | 分离、固定集群 | 低：换实例要重建 NCCL 组 |
| hccl | <span class="inline-tip" data-tip="Huawei Collective Communication Library，华为昇腾的集合通信库">HCCL</span> | 同上 | Ascend | 低 |
| nixl | NIXL（<span class="inline-tip" data-tip="Unified Communication X，统一的高性能通信框架">UCX</span> / UCCL / Mooncake 后端） | all_gather + 环形点对点 | 分离、弹性 rollout、异构硬件 | 高：环拓扑可动态调 |
| mooncake | Mooncake Transfer Engine | all_gather + 环形点对点 | 分离、固定集群 | 高 |
| kimi_ckpt_engine | Mooncake P2P + NCCL 广播 | 先 offload 到 CPU，P2P 到一个推理 worker，再组内广播 | 分离、顺带落 checkpoint | 低 |
| sharded_nixl | NIXL | 每个训练 rank 直接 WRITE，按推理侧的 TP / EP 归属过滤 | 分离；推理侧 vLLM bf16，MoE 或 TP 较大 | 高：每次同步更新成员，缓冲只注册一次 |
| delta_sharded | NCCL（稀疏负载） | 分片 diff + 稀疏 gather + 广播 | 分离异步；推理侧 SGLang bf16 | 低 |
| vllm_\* | vLLM 自带的权重传输引擎 | 训练侧直接对接 vLLM，不经 verl 的推理侧 worker | 推理侧只用 vLLM（第 6 节） | 看具体引擎 |

Table: verl checkpoint engine 的后端与它们走的链路

基准（verl README，Qwen3-30B-A3B 61 GB bf16，测试脚本按 bf16 加载模型）：4 × 8 H100 IB 400 Gbps 上 NCCL 约 7 秒（8.25 GB/s）、NIXL 约 7 秒；2 × 8 H100 上 Mooncake 5.9 秒（9.4 GB/s）；Atlas A3 上 kimi_ckpt_engine 的 "offload 7 s + update 3.5 s"——先把权重放到 CPU 再传，多付一次 PCIe 换来传输与训练重叠的可能。

跨机的四种走法，区别在"谁发、发给谁"：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：跨机权重同步的四种拓扑：NCCL 一对多广播、NIXL / Mooncake 的环形单边读、checkpoint-engine 的 CPU 中转 + 节点内广播、sharded_nixl 的多对多直写
flowchart TB
    subgraph B["NCCL 广播（nccl）"]
        direction LR
        B0["<b>训练 rank 0</b><br/>• gather 出 bucket<br/>• 唯一的源头，同节点的训练卡帮着转发"]
        B1["推理 rank 1"]
        B2["推理 rank 2"]
        B3["推理 rank …"]
        B0 -- "broadcast" --> B1 & B2 & B3
    end
    subgraph R["环形点对点（nixl / mooncake）"]
        direction LR
        R0["<b>训练 rank 0</b><br/>gather 出 bucket"]
        R1["推理 rank 1"]
        R2["推理 rank 2"]
        R3["推理 rank …"]
        R0 -- "RDMA 单边读（下游拉取）" --> R1 --> R2 --> R3
    end
    subgraph K["CPU 中转（kimi_ckpt_engine）"]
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
    subgraph S["多对多直写（sharded_nixl）"]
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

前三种都从训练侧的一个点出发（rank 0 或 CPU 缓冲），第四种没有这个点：

1. **NCCL 广播**要建一个包含全部推理 rank 的进程组；
2. **环**不要进程组，加减实例只改成员表；
3. **CPU 中转**多付一次 PCIe，换来训练侧 offload 与传输可以流水；
4. **多对多直写**不收齐完整张量，每个训练 rank 直接写给需要它的推理 rank。

NCCL 与 NIXL 环在 verl 的基准里打平，原因就是都被这一个出口限制；要突破它得多源发送，第 5 节的 `sharded_nixl` 就是这条路。


### 2. CUDA IPC（同卡）

共置下训练器与推理引擎在同一台机器、（server 模式下）不同进程但同一张卡。新权重不走网络，走两步（数字按 32B 模型、8 卡、FSDP 训练、vLLM TP = 8 算）：

- **训练器侧 all-gather**：FSDP 的参数是分片的 DTensor，`get_per_tensor_param()` 返回一个生成器，逐参数 `.full_tensor()`——每个参数在 8 卡间 all-gather 成完整张量。verl 的 FSDP 引擎默认 `model_dtype: fp32`，分片和 all-gather 出来的完整张量都是 fp32，`BucketedWeightSender` 也不强转 bf16，所以全模型 131 GB 逐个流过每张卡（每卡接收其中 7/8），NVLink 450 GB/s 下约 0.3 秒的通信；生成器是懒的，同一时刻卡上只有一个参数的完整张量。
- **CUDA IPC 分桶**：完整张量拷进一个固定大小的 bucket（`update_weights_bucket_megabytes`，默认 2048 MB），bucket 的 CUDA IPC handle 经 ZMQ 发给同一张卡上的 vLLM worker 进程；worker 用 `rebuild_ipc` 打开 handle、按 `bucket_meta` 里的 offset / shape / dtype 切出每个张量、调 `model.load_weights()` 写入自己的 TP 分片；回 ACK，训练器填下一个 bucket。

![同卡权重同步：训练器进程与 vLLM worker 进程](/img/in-post/colocated-trainer-rollout-weight-sync.svg)

1. 训练器在卡上分配一块 bucket，把它的 CUDA IPC handle 经 ZMQ 发给同卡的 vLLM worker——只在开始时发一次。
2. worker `rebuild_ipc(handle)` 把这块显存映射进自己的进程，回 ACK。
3. 训练器 `for name, param in get_per_tensor_param()`：`full = param.full_tensor()`（NVLink all-gather），`bucket[offset:] = full` 装桶；下一个参数装不下了，就 `synchronize()`，经 ZMQ 发 `bucket_meta`（每个张量的 name / shape / dtype / offset）。
4. worker 按 meta 从映射的 bucket 里切出张量，逐张量 `load_weights`（取自己的 TP 分片），回 ACK。
5. 训练器收到 ACK，从 offset 0 装下一个 bucket；最后一桶带 `is_last=True`。

131 GB 经 2048 MB 的桶是 62 轮往返，每轮的 IPC 打开与拷贝在同卡内几乎是显存带宽速度，整体约 2 秒；推理侧 `load_weights` 写进自己 bf16 权重时才转精度。峰值显存是**一个 bucket** 加一个完整参数：接收侧 `rebuild_ipc` 映射的是发送侧那同一块显存，不另占一份。它与模型大小无关，这是分桶的意义。

这条路径不经网络、不经 CPU。它也是**所有跨机方式的最后一跳**：跨机传到推理节点上的某个 rank 后，同节点其他推理 rank 拿数据仍走 IPC 或 NVLink。

### 3. NCCL 广播（一对多）

建一个跨训练和推理的 NCCL 进程组，成员是训练 rank 0、**和它同一节点的其他训练 rank**、所有推理 rank（`build_topology`：world = num_senders + 推理总卡数），由 rank 0 逐 bucket `broadcast`。要点：

- **同节点的训练卡只做转发**：rank 0 仍是唯一的数据源，其余训练 rank 加入进程组（`multi_sender=True`，默认）只是给 NCCL 的广播树多几个分叉点——桶先经 NVLink 到它们，再从各自的网卡发出去。别的节点上的训练 rank 不进组，因为它们要先跨网络收一份完整数据才能转发，得不偿失。引入它的 [PR #7291](https://github.com/verl-project/verl/pull/7291) 在 GH200 节点上测得（训练、推理各 1 节点 4 卡）：Qwen3.5-27B 从 5.03 秒降到 1.79 秒，Qwen3-30B-A3B 从 5.57 秒降到 1.89 秒；
- **进程组默认留着复用**：每次同步都走 `init_process_group` → 广播 → `finalize`，但 `rebuild_group` 默认为 `False`，组已经存在就只核对 rank 与 world size，`finalize` 只释放两块缓冲。推理实例集合变了（弹性、故障）world size 就变，得重建组，NCCL 建组是秒级的固定开销；
- **与训练 / 推理各自的 NCCL 通信不能撞**：训练器的 FSDP 进程组、推理引擎的 TP 进程组、同步用的广播组，三套通信器共存于同一批卡；同步时训练器空闲（它刚更新完）、推理侧被 abort（第九章），所以不会同时发 collective——但如果异步形态下推理引擎正在 decode（TP all-reduce 在跑）又收到广播，两套通信器在同一张卡上争 SM（streaming multiprocessor，GPU 的流式多处理器） 与网卡，轻则慢、重则死锁（[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)的 hang 一类）；
- **元数据走 ZMQ**：bucket 里有哪些张量、各自的 offset / shape / dtype，用 ZMQ pub-sub 单独发（`MasterMetadata`），NCCL 只传字节；
- **先同步再复用缓冲**：`wait_for_complete()` 只等到广播 kernel 入队，不等它跑完；所以接收侧每收完一桶，先 `torch.cuda.synchronize()` 再交出张量、交换双缓冲，发送侧发起下一次广播前、发完最后一桶后也各 `synchronize` 一次，防止广播缓冲被复用导致权重损坏——bucket 复用与异步 NCCL 之间的竞争是这条路径的典型 bug。

### 4. NIXL / Mooncake（点对点 + 环）

NVIDIA 的 NIXL（Dynamo 项目的传输库，底层 UCX / UCCL（伯克利开源的 GPU 通信库） / Mooncake）与 Mooncake Transfer Engine 提供 RDMA 的**单边读写**：一方直接读写另一方注册好的显存，不需要对方参与 collective。verl 的 `nixl` 与 `mooncake` 两个引擎用的是单边读，做"all-gather + 环形点对点"：训练 rank 0 gather 出 bucket → 第一个推理 rank 从它的注册显存里读走 → 下一个推理 rank 再从上一个读 → 环。相比 NCCL 广播：

- **不需要进程组**：加减实例只是改环的成员表，适合弹性 rollout 与故障恢复（一个实例挂了，环绕过它）；
- **异构**：训练侧 H100、推理侧 H20 或别的卡，只要 RDMA 可达；
- **缓冲复用靠完成信号**：verl 的 Mooncake 引擎里每个 rank 也是两块桶缓冲轮流用；下游 rank 用完一桶后，向上游写一个 4 字节的完成信号，写进上游专设的 `magic_recv` 槽（每块缓冲一个槽），不写进数据缓冲本身，避免这次写坏了缓冲里的数据；上游等到信号才复用那块缓冲；
- **带宽相当**：基准里与 NCCL 打平（都被 rank 0 的出口限制）。NIXL 真正的优势要多源发送才体现，见下一节。

MoonshotAI 的 **checkpoint-engine**（Kimi K2 的权重同步组件，verl 的 `kimi_ckpt_engine` 后端接的就是它）是这条路上做得最彻底的公开实现：训练侧先 offload 到 CPU pinned 内存，用 Mooncake 做 P2P 传到每个推理节点的一个 worker，再用 NCCL 在节点内广播；它的 README 给出的量级是 **1T 参数的模型在几千张 GPU 上约 20 秒**完成一次全量更新。设计要点是把"训练侧 offload"与"传输"流水化——训练器一边 offload 一边发，接收侧一边收一边加载——三段重叠。

### 5. `sharded_nixl`：每个训练 rank 直接写

前面几种都是先在训练侧拼出完整张量，再从一个点发出去。但推理 rank 6 要的那 1024 列，本来就分散在 8 个训练 rank 手里（第三章的图）：8 个人各自把手里那一块直接寄过去就行，不需要先凑到一起。`sharded_nixl` 做的就是这件事。

**谁和谁直接传**：全部训练 rank × 全部推理 worker，两两之间都可以有一条 NIXL 单边写。每个训练 rank 只碰自己的本地分片，每个推理 worker 只收自己要加载的那部分。

**分片映射怎么算**：把两边的切法都写成"在完整张量里占哪些字节"，求交集。这一步在训练侧本地做，不需要通信：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：sharded_nixl 的分片映射：训练 rank r 手里的字节区间与推理 worker g 要的那一块求交集，得到写入计划
flowchart TB
    A["<b>训练 rank r 手里有什么</b><br/>• FSDP 的 Shard(0)：展平后连续的一段字节<br/>• Megatron：借 Bridge 的转换函数探出每个元素的 HF 坐标"]
    B["<b>推理 worker g 要什么（RolloutLayout）</b><br/>• 层范围、本地专家编号<br/>• 每个参数里自己那块 box：每一维的起点与长度"]
    L["<b>bucket 布局（每个 rank 各算一遍，结果相同）</b><br/>• 由 (name, shape, dtype) 的顺序决定<br/>• 每个张量放在第几个 bucket、哪个偏移"]
    P["<b>求交集 → 写入计划</b><br/>• 从本地分片的哪个字节取、步长多少<br/>• 写到第几个 bucket 的哪个偏移、多长<br/>• 交集为空就不发"]
    W["<b>打包、NIXL WRITE</b><br/>直接写进 worker g 注册好的 bucket 缓冲"]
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

**推理侧怎么知道自己要哪一块**：不靠手写规则。verl 让 vLLM 空跑一遍 `load_weights`（`rank_local_bake.py`），喂进去的是不带存储的假张量，只记录加载代码对它做了哪些 `narrow()`、最后 `copy_` 到哪个参数。这样 vLLM 自己的切法就变成了一张"名字 → box"的表。只有被原样切成一块、拷进一个参数的名字才走切片；遇到更复杂的加载逻辑，这个名字就退回发完整张量，仍由 `load_weights` 处理。收到的切片则直接 `copy_` 进参数，不再经过 `load_weights`。

**为什么不需要训练侧先收齐**：先收齐是为了让推理侧能"按自己的规则切"。现在切法已经提前变成了训练侧知道的 box，切这一步搬到了发送之前，而且每个 rank 只切自己那片；完整张量只在推理侧的缓冲里、由多个 rank 的写入拼出来，TP 切片开启时连推理侧也不会出现完整张量。训练侧省掉的是全部 all-gather。

**一次同步的握手**：每个推理 worker 给每个 bucket 位留了 2 块缓冲轮流用，流程和双缓冲（第五章）是一个思路，只是等的对象变多了——

1. 推理 worker 向每个训练 rank 发 `hello`，带上自己的布局或它的 digest；训练 rank 0 回本次的 sync id 与 bucket 数。
2. 每个训练 rank 逐 bucket 打包、写入，写完附带一个通知，里面有每段的 64 位校验值。
3. 推理 worker 收齐**所有**训练 rank 对这个 bucket 的通知，核对校验值，加载，回 ACK；训练 rank 等到上上个 bucket 的 ACK 才复用那块缓冲。

verl 文档的测量（B300 节点、400 Gb/s RoCE、NIXL 1.4.1、vLLM 0.24.0、512 MB bucket）：

| 场景 | `nixl`（环） | `nccl` | `sharded_nixl` |
|---|---|---|---|
| Qwen3-235B-A22B，Megatron TP4 / PP2 / CP2 / EP8（16 卡）→ vLLM TP16 / EP16（16 卡） | 21.1 s | 21.7 s | **6.35 s** |
| 同上，训练侧 TP4 / PP4 / CP2 / EP8（32 卡） | 19.8 s | 21.5 s | **6.36 s** |
| GRPO，Qwen3-30B-A3B，Megatron TP4 / PP2 / EP4 → 2 × vLLM TP4 / EP4 | 9.3 s | 9.4 s | **7.5 s** |

Table: verl 文档中 sharded_nixl 与 nixl、nccl 的同步耗时（235B 两行测量时还没有开切片校验）

235B 上快三倍多，但训练侧加到 32 卡没有再变快：16 个推理 worker 合计约 87 GB/s，网络远没有用满，大部分时间花在推理侧把每个 bucket 装进 vLLM。**瓶颈从训练侧的出口转到了推理侧的加载**。

**什么时候用它，什么时候用原来的路**：

| 情况 | 用哪个 | 原因 |
|---|---|---|
| 共置，训练器和推理引擎在同一张卡上 | `naive` | 字节不出卡，不需要网络后端 |
| 分离，MoE 或推理侧 TP / EP 较大，推理侧是 vLLM bf16 | `sharded_nixl` | 每个 worker 只要一小部分字节，全发一遍最浪费 |
| 分离，小的 dense 模型 | `nccl` | 每次同步的固定开销占了大头，verl 文档写明这时 `nccl` 更快 |
| 推理侧是 FP8 等量化格式，或要用 LoRA、EPLB | `nccl` / `kimi_ckpt_engine` 等全量后端 | `sharded_nixl` 在启动时就拒绝这几种配置 |
| 推理侧是 SGLang | `nccl` 或 `delta_sharded` | `sharded_nixl` 只在 vLLM 上测过 |
| 推理实例会增减 | `nixl` / `sharded_nixl` | 不建 NCCL 进程组 |

Table: sharded_nixl 与其他后端各在什么时候用

它要装 `nixl`，并配合训练与推理分开的模式（v1 trainer 的 `separate_async`）。TP 切片另有条件：推理侧 TP > 1、checkpoint 在本地、不用 PP 与投机解码，不满足时照样能用，只是每个 worker 收完整张量：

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

### 6. vLLM 自带的权重传输引擎

上面的后端在推理侧都要经过 verl 自己的接收进程，再用 CUDA IPC 交给 vLLM。vLLM 自己也有一套权重传输接口（`vllm/distributed/weight_transfer/`），训练侧可以直接对接推理 server，四步：`init_weight_transfer_engine` 建立连接，`start_weight_update`、`update_weights`、`finish_weight_update` 完成一次更新。verl 用 `vllm_` 开头的后端名接入其中五种：

| verl 的后端 | vLLM 的引擎 | 做法 |
|---|---|---|
| `vllm_ipc` | `ipc` | 同卡 CUDA IPC，共置用 |
| `vllm_nccl` | `nccl` | 训练侧一个源头，NCCL 广播 |
| `vllm_sparse_nccl` | `sparse_nccl` | 只广播变化的位置，是 vLLM 上的增量同步（第七章） |
| `vllm_sharded_rdt` | `sharded_rdt` | 推理 worker 按自己的切片从训练侧拉取，走 NIXL |
| `vllm_nccl_m2n` | `nccl_m2n` | 训练与推理在同一个 NCCL 通信器里直接重分片，不收齐完整张量 |

Table: verl 接入的五种 vLLM 自带权重传输引擎

后两种也让每个推理 worker 只收自己那片，和 `sharded_nixl` 解决同一个问题。区别在训练侧：`sharded_rdt` 仍要逐层收齐、再供推理侧拉取，`nccl_m2n` 和 `sharded_nixl` 一样全程不收齐。

### 7. 经 checkpoint 中转

耦合最松的路径：训练器存一个 checkpoint（safetensors）到共享存储，推理引擎重新加载。全模型字节写一遍、每个实例读一遍；对象存储 / 并行文件系统的带宽通常几 GB/s 到几十 GB/s，8B 一两分钟、几百 B 十几分钟。它慢，但**完全解耦**：推理实例可以在任何地方、任何时间加载；没有进程组、没有 RDMA 要求；顺带就是 checkpoint。适合同步频率低的场景（几十步一次的评测实例、离线蒸馏的 teacher），不适合每步同步。slime 的 `update_weights_from_disk` 与 verl 的 `load_format: safetensors` 都支持这条路。

## 五、分桶与流水

### 1. 为什么分桶

模型有几百到几千个参数张量，大小从几 KB（layernorm）到几 GB（专家堆叠）。逐张量发有两个问题：小张量的每次通信有固定开销（NCCL 一次 collective 几十微秒起，几千个就是几百毫秒）；大张量要一次性的完整缓冲。分桶把张量按顺序装进固定大小的缓冲（verl 默认 `update_weights_bucket_megabytes: 2048`），满了就发——每次发送的字节数恒定，通信次数 = 模型字节 / bucket 大小（8B 按 fp32 的 32 GB 是 15 次，671B FP8 的 671 GB 约 313 次），峰值显存 = bucket 大小的常数倍。

比 bucket 还大的单个张量（MoE 的专家堆叠可能几 GB）单独走：`_direct_send_large_weight`，或者在 `split_weight_chunks` 里切成多块、接收侧 `merge_weight_chunks` 拼回（`TensorMeta` 里的 `chunk_offset / chunk_size` 就是为此）。

### 2. 三步流水

一个 bucket 的生命周期有三步——**填**（gather 张量、拷进 bucket）、**传**（NCCL / RDMA）、**装**（接收侧切出张量、`load_weights`）——三步各在不同的硬件上（NVLink + 显存拷贝、网卡、显存拷贝 + 可能的 dtype 转换），可以重叠。verl 的 NCCL 引擎用**双缓冲**：`send_buf` 填满 → 发起异步广播 → 换到 `recv_buf` 继续填 → 填满后、发起这次广播前，先 `synchronize` 并等上一个广播完成。稳态下传输与填充重叠，同步时间 ≈ max(填, 传, 装)。

![双缓冲下的填、传、装（示意，不按比例）](/img/in-post/weight-sync-bucket-double-buffer-pipeline.svg)

两块缓冲轮流用：b0 填完开始传，b1 填进另一块；"传"比"填"慢时，b2 要等 b0 传完、那块缓冲空出来才能开始填（虚线框）。于是"传"一行首尾相接、没有空档——它是瓶颈，整次同步的时间约等于传的总时间；"填"与"装"都藏在它下面。

{% include anim.html name="weight-sync-from-training-shards-to-inference-shards-double-buffer-steps" title="NCCL 引擎双缓冲下填、传、装与缓冲轮换的逐步演示（缩小为 5 个桶）" %}

图和动画画的是只有 rank 0 一个发送方时的次序。默认有同节点的训练卡转发时，`send_weights` 改成装进下一桶的第一个张量之后就等上一个广播**入队**：all-gather 与广播都要用这些训练卡，各 rank 上的入队次序必须一致，否则会死锁。等的只是入队，广播本身仍和后面的填充同时进行。

重叠的前提是三步的速度接近；671B 场景下"填"含 TP all-gather（NVLink，快）、"传"是 IB（慢）、"装"含 vLLM 加载后的重排或 MLA 吸收（GPU kernel，中）——瓶颈在传，另外两步被它遮住。

### 3. bucket 大小

bucket 大小是一个两头都有代价的旋钮：

- **大 bucket**：通信次数少、每次的带宽利用率高，但峰值显存大、流水粒度粗（第一个 bucket 填满之前传输不能开始）；
- **小 bucket**：峰值显存小、能更早开始传，但固定开销占比上升、填充率更低。

verl 默认 2048 MB（`update_weights_bucket_megabytes` 可调）：按 400 Gb/s 的 IB 线速（50 GB/s），一个 bucket 传一次约 40 ms，是几十微秒固定开销的上千倍，固定开销可忽略；峰值两个 bucket 共 4 GB，占一张 80 GB 卡的 5%。调小到 1024 MB，峰值降到 2 GB，通信次数翻倍；调大到 4096 MB，次数减半，峰值升到 8 GB，第一个 bucket 填满前的等待也加倍。bucket 要与张量边界对齐：一个张量不能跨 bucket（否则接收侧要拼），所以 bucket 的实际填充率低于 100%，小 bucket 下浪费更多。

> [!NOTE] Java 经验参照：分块缓冲 + 双缓冲，但预算是和别人共用的
>
> 用固定大小的缓冲把一个大对象分块送出去，并让「读 / 拷 / 写」三步重叠——这就是 NIO 里 direct buffer 分块加双缓冲的写法，`bucket` 对应 buffer 大小。不成立的地方在于这块缓冲的钱是谁出的：Java 里调大 buffer 基本只换吞吐，上限是你自己设的一个数，和别的模块无关。这里 bucket 同时决定两件事——能不能重叠，和峰值显存占多少；而那块显存是从同一张卡的 `gpu_memory_utilization` 余量里扣的，扣多了 KV 池就小、decode 并发就降。所以它不是「越大越好」的参数，而是和 KV 池在同一个预算里争钱的一项（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)把它算作共置的第二层代价）。

## 六、量化传输

### 1. 推理侧是 FP8 时

DeepSeek-V3 的官方部署是 FP8（块 128 × 128 的 e4m3 权重 + fp32 的块缩放 `weight_scale_inv`），vLLM 的 FP8 路径按这个格式加载；训练侧是 Megatron 的 bf16（verl 的 FSDP 训练侧默认 fp32）。同步时要在某处做**在线量化**：

| 在哪量化 | 传输字节 | 谁付计算 | 问题 |
|---|---|---|---|
| 训练侧（发送前） | N（bf16 的一半、fp32 的四分之一） | 训练 rank | scale 的计算要与推理侧的量化格式完全一致（块大小、舍入、per-tensor vs per-block） |
| 推理侧（接收后） | 训练侧的原样字节：bf16 2N、fp32 4N | 推理 rank | 传输不省，但格式由推理引擎自己保证 |

Table: 推理侧是 FP8 时

verl 走前者，用一组配置同时管两边：

```yaml title="推理侧用 FP8"
rollout:
  quantization:
    linear: FP8_BLOCK  # dense linear layers (attention, dense MLP, shared experts)
    moe: FP8_BLOCK     # routed experts
    ignore: []         # extra "re:" patterns kept in BF16
```

推理引擎带着这份 compressed-tensors 格式的 `quantization_config`、用随机权重启动；训练侧每次同步都按同一份配置把流里的张量量化好再装桶（`verl/utils/qat/compressed_tensors.py` 的 `CompressedTensorsWeightQuantizer`，接在 `get_per_tensor_param()` 的出口）。预设有 `FP8_BLOCK`、`MXFP8`、`MXFP4`（后者只能用于专家），scale 算法各不相同，量化后的张量与 scale 张量都按推理侧的名字发出去；router、`lm_head`、embedding 默认留在 bf16。**scale 是权重的一部分**：漏传 scale 或用错块大小，推理引擎不报错、只是全部输出变成噪声（第九章）。

### 2. 与训练精度的交互

训练侧 bf16 → 推理侧 FP8 意味着推理引擎用的是**量化过的策略**——它生成时的 $$\log \pi$$ 与训练器 bf16 算出的 $$\log \pi$$ 有系统差异，这是训推不一致的一个来源（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)），量化越激进差异越大。MXFP4 推理 + bf16 训练的组合在 verl 里是能跑的，但要配合旧策略重算或重要性比修正。

### 3. LoRA：只传 adapter

LoRA 训练时 base 权重不变，每步变的只有 adapter（rank 64 的 LoRA 加在 8B 的七个线性层上，约 1.7 亿个参数，bf16 是 340 MB）。verl 的 `merge=False` 路径只导出 adapter 张量，推理引擎当 LoRA 加载（vLLM 的 `add_lora` / SGLang 的 LoRA 路径），第一步先同步一次 base（`base_sync_done`），之后每步几十到几百 MB——**传输字节降两个量级**，同步几乎免费；代价是推理侧带 LoRA 的 decode 比合并后的慢 10–20%。`merge=True` 则每步把 adapter 合进 base 再导出完整权重，传输全量（FSDP 引擎合并后转成 bf16 发，$$2N$$），推理侧无 LoRA 开销；推理侧要量化时只能选它。同步频率高（异步、$$k$$ 小）时前者划算。

## 七、增量同步：`delta_sharded`

### 1. 每步有多少参数的字节变化

RL 一步的学习率小（$$10^{-6}$$ 量级），一步之后**多数参数的 bf16 表示没有变**——bf16 只有 8 位尾数，更新量小于当前值的 $$2^{-8}$$ 就被舍掉。增量引擎比较的正是 bf16：FSDP 引擎的 `get_per_tensor_param_shard()` 导出本地分片时先把 fp32 转成 bf16，再做 diff。verl 的测量：dense 模型每步 1–3% 的参数字节变化，235B MoE 的早期步骤只有 0.02–0.05%（大多数专家在一步里没被路由到、梯度为零）。只传变化的位置，线上字节按这个比例缩。

### 2. 机制

`delta_sharded` 后端（`verl/checkpoint_engine/delta_checkpoint_engine.py` + `verl/workers/engine/utils.py` 的 `hf_delta_export`）把 diff 放到 **all-gather 之下**：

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

**稳态下没有任何 rank 持有完整模型**——全量 all-gather 与 rank 0 物化都消失了。这就是它在 7B 上也比全量快（1.3 倍）的原因：省的不只是字节。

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

## 八、一次同步多少秒

### 1. 8B 到 671B 各场景的同步时间

按本篇的模型算（分离形态、跨机、全量 NCCL 广播，有效带宽按 verl README 基准的 8.5 GB/s；增量与分片直写按 verl 测量外推）：

| 场景 | 训练后端 | 全量线上字节 | 全量广播（实测量级） | 分片直写 | 增量 | 共置（IPC，[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)） |
|---|---|---|---|---|---|---|
| 8B | FSDP | 32 GB（fp32） | 4–6 s | —（`nccl` 更快） | 4–5 s | 0.6 s |
| 32B | FSDP | 131 GB（fp32） | 14–18 s | 未见公开测量 | 6–12 s | 2 s |
| 70B | FSDP | 282 GB（fp32） | 29–33 s | 未见公开测量 | 12–13 s | 4–6 s |
| 235B-A22B | VeOmni（FSDP2 + EP） | 940 GB（fp32） | 4 分钟以上 | — | 11–15 s | 几十秒 |
| 235B-A22B | Megatron | 470 GB（bf16） | 22 s | 6.35 s | 未见公开测量 | 几十秒 |
| 671B，推理侧 FP8（本篇核心问题） | Megatron | 671 GB（bf16 量化成 FP8） | 30–80 s（单网卡理论下界 13 s） | 不支持 | 不支持 | 几十秒（EP 重切） |
| 671B，推理侧 bf16 | Megatron | 1.34 TB（bf16） | 60–160 s | 8–9 s（外推） | 12–15 s（外推） | 几十秒（EP 重切） |

Table: 按本篇模型估算的各场景权重同步时间

**说明**：

- 全量一列按线上实际的字节算。verl 的 FSDP 引擎默认 `model_dtype: fp32`，`update_weights` 把 `get_per_tensor_param()` 的输出原样交给 checkpoint engine，NCCL 引擎按张量自己的 dtype 切块发送，不转精度，所以传的是 $$4N$$；VeOmni 引擎默认 `mixed_precision: true`，同样按 fp32 加载、按 fp32 发。
- Megatron 训练侧的参数是 bf16（`megatron.dtype: bfloat16`），671B 推理侧 FP8 那一行从 bf16 的 1.34 TB 量化成 FP8 再发。
- 235B 的两行来自两份不同的测量（机器、训练后端、精度都不同），只能各自和同一行里的另一列比。
- 671B 的全量取两头：有效带宽低的一头是 8.5 GB/s，高的一头是 235B Megatron 那一行的 470 GB ÷ 21.7 秒 ≈ 21.7 GB/s。推理侧 FP8 是 79 秒到 31 秒，bf16 是 158 秒到 62 秒。分片直写按每张推理卡的装载速度外推：235B 是每卡 470 / 16 ≈ 29 GB、6.35 秒，约 4.6 GB/s；671B 每卡 1.34 TB / 32 ≈ 42 GB，约 9 秒，按文档给的 16 个 worker 合计 87 GB/s 算约 8 秒。前提是瓶颈仍在推理侧装桶。
- 8B 到 70B 的全量时间是两种来源取范围：fp32 字节 ÷ 8.5 GB/s 有效带宽（8B 3.8 s、32B 15 s、70B 33 s），与 verl `delta_weight_sync.md` 在 7B / 32B / 72B 上的实测（5.5–6.0 s、14.2–18.1 s、28.5–29.1 s）。NCCL 后端默认的同节点转发能用上更多网卡，节点内网卡多时会比这一列短。
- 增量一列不受训练侧精度影响：`delta_sharded` 导出分片时先转成 bf16，只传变化的位置；8B 取 7B 的实测 3.9–4.9 s。

671B 的映射里，mcore → HF 转换和 FP8 量化本身不到几秒；决定秒数的是"671 GB 经 rank 0 发出去"还是"每个训练 rank 直接发自己的分片"。前者 30–80 秒；后者在 verl 里要求推理侧用 bf16，全量直写外推 8–9 秒，增量十几秒且不随模型变大。FP8 副本要把时间压下来，可走的是 MoonshotAI checkpoint-engine 那样的 CPU 中转 + P2P（二十秒量级）。

### 2. 同步在步时间里的比例

同步形态下每步一次，比例 = $$T_{sync} / T_{step}$$：8B 场景跨机约 4 / 810，可忽略；671B 全量 30–80 秒，对 650 秒的步是 5%–12%——**这是必须上增量或分片直写的理由**。

异步形态下同步频率是配置项：verl `separate_async` 的 `parameter_sync_step`（每 $$k$$ 个 mini-batch 更新同步一次）。同步期间推理实例被 abort（第九章），rollout 池的空转比例：

$$\text{bubble} = \frac{T_{sync}}{k \cdot T_{mb} + T_{sync}}$$

$$T_{mb}$$ 是一个 mini-batch 的训练时间。$$k$$ 大同步少、staleness 大；$$k$$ 小反之。32B 场景全量同步 15 秒、mini-batch 训练 60 秒：$$k = 1$$ 时 bubble 20%、$$k = 4$$ 时 6%；换增量同步 6 秒后 $$k = 1$$ 也只有 9%。**同步时间直接决定异步能开到多细的粒度**，这是权重同步这一段"最 Infra"的机制对算法（staleness）的反向约束。

### 3. 与显存切换的对比

训练器和推理引擎在同一张卡上时，每步要把显存换手两次，这项切换是每步几秒、< 3%（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)逐项算）；本篇的跨机同步在大模型上是几十秒、10% 以上。**分离形态用跨机同步换掉了共置的显存切换，大模型上前者更贵**——[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)的决策表里有一行"MoE 要分离异步 + 分片直写或增量同步"，原因在这里：分离是为了并行配置与长尾，而它带来的同步开销必须靠分片直写、增量与重叠压回去。

## 九、正确性

### 1. 同步中的推理引擎

新权重写入时推理引擎不能在生成：一个 decode 步用到一半新一半旧的权重，输出是错的且不可复现。三种处理：

- **排空**（drain）：停止接新请求，等在飞请求完成——长尾让这段等待可能很长，同步形态下这就是"训练器等 rollout"的那道墙；
- **中断**（abort）：立刻中断在飞请求，保存已生成的 token 与状态，同步完成后用新权重续接——部分 rollout，verl 的 `abort_replicas → update_weights → resume_generation_replicas` 三步；续接时已生成的前缀要在新权重下**重新 prefill**（[《共置》第六章的「prefix cache」](/colocated-trainer-and-rollout-engine-memory-handoff.html#3-prefix-cache)）；
- **双缓冲**：推理引擎持有两份权重，写新的时用旧的生成，写完切换——显存翻倍，只在小模型上可行；vLLM / SGLang 都没有内置。

verl 的 `CheckpointEngineManager.update_weights()` 的完整顺序：abort 全部实例 → 释放 KV 池 → 建进程组 → 训练侧 `send` 与推理侧 `receive` 并行 → finalize → 恢复 KV 池 → 恢复生成。中间要清 prefix cache，因为里面的 KV 是旧权重算的。

![一次权重同步里推理引擎的状态（示意，不按比例）](/img/in-post/weight-sync-engine-states-during-update.svg)

**说明**：

1. `abort_replicas()`：每个 server 先关上自己的**提交闸门**，等已经进门、还没到引擎的请求落地，再调 vLLM 的 `pause_generation(mode="abort", clear_cache=True)`。在飞请求以 `FINISHED_ABORTED` 结束，调度器进 `PAUSED_NEW`。没有这道闸门，正好卡在路上的请求会漏过这次中断，跑到新旧混合的权重上去。
2. `release_kv_cache_replicas()` 等请求排空，然后让引擎 sleep 再只唤醒权重（`wake_up(["weights"])`）：KV 池的显存空出来，权重的显存还在、内容等着被覆盖。`build_process_group()` 建组或核对已有的组。
3. 训练侧 `send_weights` 与推理侧 `receive_weights` 并行，worker 里 `update_weights_from_ipc` 逐 bucket 调 `load_weights`。这一段权重新旧混合，调度器暂停着，没有请求用到它。
4. 权重写完后 `clear_kv_cache()`（`reset_prefix_cache`、`reset_mm_cache`、`reset_encoder_cache`），紧接着 `set_global_steps(global_steps)`：版本号在这里翻转。
5. `finalize`、`resume_kv_cache_replicas()`（KV 池回来，调度器解除暂停）、`resume_generation_replicas()`（打开闸门）。停在门外的请求带着已生成的前缀进来，重新 prefill。被中断过的序列，前后两段的版本记在 `min_global_steps` / `max_global_steps`。

**第 3 步里 vLLM 怎样原地换权重**。加载过一次的权重往往已经不是 checkpoint 的样子：为了 kernel 跑得快，加载后的处理会转置、合并、重排它们，直接再 `load_weights` 就对不上形状。vLLM 用一对调用把这段包起来（`vllm/model_executor/model_loader/reload/lifecycle.py`）：

- `start_reload(model)` 把每个参数在**同一块显存**上换回 checkpoint 的形状；
- 中间可以分很多次 `load_weights`，verl 每个 bucket 调一次；
- `finish_reload(...)` 重跑加载后的处理，把权重换回 kernel 要的形状，MLA 的吸收也在这里重算。

显存地址自始至终没变，所以之前捕获的 CUDA graph 还能用。代价是中间没有回头路：旧权重已经被覆盖，`start_reload` 之后必须把**每一个**权重都送到，才能 `finish_reload`。

**同步失败怎么办**。中途失败时，推理引擎里就是一份新旧混合的权重。`CheckpointEngineManager` 在写入前置起 `_weights_dirty`，全部成功才清掉；标志还在时调用 `resume_generation_replicas()` 直接抛异常。所以失败的后果是引擎停着，而不是带着坏权重继续生成；再完整同步一次就恢复。

**外挂的 KV 存储怎样失效**。本地的 prefix cache 清掉就行；如果接了 Mooncake store 这类外部 KV 存储，里面的旧 KV 有两种处理，由 `rollout.external_kv_cache_invalidation` 选：

| 取值 | 做法 | 代价 |
|---|---|---|
| `reset`（默认） | 每次同步把外部存储也清空（`reset_connector=True`） | 存储被多个实例共享时，一个实例清空会影响正在读写的其他实例 |
| `salt` | 不清空，给每个请求带上 `cache_salt = <命名空间>:<global_steps>` | 旧条目占着空间等淘汰；只支持把 salt 算进哈希的 connector（如 `MooncakeStoreConnector`） |

Table: 外部 KV 存储的两种失效方式

`salt` 的原理：prefix cache 按内容的哈希查找，salt 是哈希的一部分。版本号从 7 变成 8，同一段 prompt 算出的哈希就不同，第 7 版权重留下的 KV 还在存储里，但**永远不会再被命中**。所以这个模式下每次更新都必须给出 `global_steps`，否则版本变了 salt 没变，旧 KV 就会被当成新的用。

**发布与安装能不能分开**。上面的顺序里训练侧要等推理侧装完才返回。`CheckpointEngineManager` 还定义了另一种次序：训练侧把这一版权重存成一份不变的快照（publish）就返回、继续训练，推理侧在后台再 abort、拉取、安装（commit），同一时刻最多有一个版本没装完。后端声明 `support_publish_weights = True` 才走这条路，而 verl v0.10.0 自带的后端都是 `False`，要用得自己实现一个 `custom_backend_module`。

### 2. 权重之外的权重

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

**同步的正确性检查**：slime 的 `--check-weight-update-equal` 在同步后把推理引擎的权重与训练器比一遍；verl 的 `delta_sharded` 每个 bucket 带校验和，`sharded_nixl` 每段切片带 64 位校验值；最朴素也最可靠的是同步后用固定 prompt 贪心生成几条、与训练器前向的 argmax 对比。

### 3. 版本

推理引擎要知道自己在用哪个版本的权重——异步形态下样本要带"由第几步的权重生成"的标签（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的 staleness 就按它算），部分 rollout 下一条序列的不同段来自不同版本。verl 在权重写完之后 `set_global_steps(global_steps)`，agent loop 把它记进每条轨迹。**同步是版本号唯一的推进点**：同步失败一半（某个实例没收到）而版本号推进了，比同步慢得多危险。

版本号怎样用——staleness 的上限与 `drop` / `wait` 策略、部分 rollout 的代价、重要性比与 decoupled PPO 的修正、样本缓冲的淘汰规则——在[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)里讲。

## 十、本文小结

### 1. 要点回顾

- 权重同步是**布局 + 传输**两半：布局把训练分片翻译成 HF 名字与形状的张量流（Megatron-Bridge 做 mcore → HF：拆交错的 QKV、拆 gate/up、专家本地编号 → 全局；FSDP 只需 concat），传输把流送到每张推理卡。中间接口是 `(name, tensor)` 生成器，让多种训练后端与 vLLM / SGLang / TRT-LLM 共用一套传输。
- 朴素路径"逐参数 all-gather → rank 0 广播"的代价是**全模型经过一个点**：rank 0 一个源头 + 全模型物化，235B 在 VeOmni 训练侧要四分多钟；训练侧加卡也不会变快。
- 传输的五条链路：CUDA IPC（同卡，共置）、NCCL 广播（固定集群、rank 0 同节点的训练卡一起转发、与训练 / 推理的通信器要错开）、NIXL / Mooncake 的 RDMA 点对点（弹性、异构；环是单源，`sharded_nixl` 是多源）、经 CPU 的 P2P + 节点内广播（MoonshotAI checkpoint-engine：1T 模型、几千张 GPU 约 20 秒）、经 checkpoint 中转（慢但完全解耦）。
- **分片直写**（`sharded_nixl`）：每个训练 rank 在本地算出"自己手里的字节 ∩ 推理 worker 要的 box"，直接 RDMA 写过去，训练侧不做 all-gather。235B Megatron → vLLM 从 21.7 秒降到 6.35 秒，瓶颈转到推理侧装桶；推理侧要是 vLLM bf16，不支持 FP8、LoRA、EPLB。
- **分桶**（默认 2048 MB）让通信次数与峰值显存都与模型大小无关；双缓冲让填 / 传 / 装三步重叠。
- **量化传输**：训练侧按推理侧的 scheme 在线量化，字节减半，scale 是必须一起传的权重；LoRA 只传 adapter，字节降两个量级。
- **增量同步**（`delta_sharded`）：每 rank 对自己的分片做 bit-exact diff、稀疏 gather、原地覆盖；dense 每步 1–3% 变化、MoE 0.02–0.05%；32B 到 235B 同步时间持平在 12–15 秒，235B 上比全量快 21 倍——省的不只是字节，是"没有人持有完整模型"。推理侧是 SGLang 用它，是 vLLM 用 `vllm_sparse_nccl`。
- 671B 跨机一次同步：FP8 副本只能走全量，经 rank 0 30–80 秒；bf16 副本可以分片直写（外推 8–9 秒）或增量（外推 12–15 秒）。同步形态下占步时间 10% 以上是上这两种的理由；异步形态下 $$T_{sync} / (k T_{mb} + T_{sync})$$ 决定 rollout 池的空转，同步越快 $$k$$ 能越小。
- 正确性：同步时推理引擎必须 abort 或 drain（续接要重 prefill）；scale、MTP 草稿、LoRA 合并态、buffers、tied embeddings、KV / prefix cache 是"权重之外的权重"；外部 KV 存储靠清空或 `cache_salt` 隔开旧版本；版本号只在同步成功后推进，同步失败时引擎保持停止。

### 2. 速查表

| 项 | 公式 / 做法 | 本篇的数字 |
|---|---|---|
| 字节 | 全量：fp32 4N（verl 的 FSDP / VeOmni 默认）· bf16 2N（Megatron）· FP8 N · LoRA adapter ~几十–几百 MB · 增量（按 bf16 比较）(1–3%)·2N dense / (0.02–0.05%)·2N MoE |  |
| 链路带宽 | NVLink 450 GB/s · IB 400 Gb/s = 50 GB/s 理论 / 8–10 GB/s 实测有效（只有 rank 0 发送的 NCCL）· PCIe pinned 25 GB/s |  |
| 朴素全量 | T ≈ 全量字节 / (单源有效带宽) + 全模型 all-gather + rank 0 物化 | 235B: 250 s（VeOmni，fp32）/ 22 s（Megatron，bf16） |
| CPU 中转 + P2P | offload、传输、加载三段重叠 | 1T、几千张 GPU ~20 s |
| 分片直写 | T ≈ max(每个训练 rank 的分片 / 网卡, 每个推理 worker 的字节 / 装桶速度) | 235B: 6.35 s |
| 增量 | T ≈ diff + 稀疏 gather + 固定开销，几乎不随 N 变 | 32B–235B: 12–15 s |
| bucket | 默认 2048 MB<br/>峰值 2 bucket<br/>次数 = 全量字节 / bucket |  |
| 异步空转 | bubble = T_sync / (k·T_mb + T_sync) |  |
| 同步顺序 | 关闸门、abort → 释放 KV → 建组 → send ∥ receive（start_reload → 逐桶加载 → finish_reload）→ 清缓存 → set_global_steps → finalize → 恢复 KV → 开闸门 |  |

Table: 权重同步的速查表

### 3. 下一篇

到这里一步怎么跑讲完了：三个作业、谁来指挥、两次同步（样本进训练器、新权重回推理引擎），都和卡怎么分无关。本篇算秒数时反复出现的两个条件——训练器和推理引擎在不在同一张卡上、同步期间推理引擎等不等——取决于这一步怎样放到卡上。决定怎么放之前，先要把一步里每一段的量算出来：

> **一个 8B 策略模型，$$B = 512$$、$$G = 16$$、$$\bar L = 8\text{K}$$，在 64 张 H100 上做 GRPO。一步生成多少 token、多少 KV、要分几波？三段各要多少 GPU·秒？GPU 平均利用率的理论上限是多少？**

下一篇：[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)。

**实践建议**：不依赖框架，用 100 行写一个最小的 FSDP2 → vLLM 同步：两个进程组（训练 2 卡、vLLM TP=2 两卡），训练侧 `state_dict()` 逐参数 `full_tensor()`、装 512 MB bucket、`dist.broadcast` 到 vLLM 的 rank，vLLM 侧 `collective_rpc("load_weights", ...)`；用 `torch.cuda.Event` 量三段（gather / 广播 / 加载）各自的时间，与本篇第五章的流水模型对一遍；然后把 bucket 改成 64 MB 与 2 GB 各跑一次，看曲线。

## 十一、自测

1. Megatron 的 QKV 权重与 HF 的 `q_proj` / `k_proj` / `v_proj` 差在哪？Megatron-Bridge 做什么？

   <details markdown="1"><summary>答案</summary>

   Megatron 把 Q、K、V 按 head 交错拼成一个矩阵（每个 KV 组的 q 头、k、v 相邻，便于 TP 切分），HF 是三个独立矩阵；Bridge 按 head 拆开重排、gate / up 拆开、专家编号从本地转全局、PP 层号加偏移——输出 `(name, tensor)` 的 HF 张量流。

   </details>

2. “逐参数 all-gather → rank 0 广播”为什么与网络快慢无关地慢？

   <details markdown="1"><summary>答案</summary>

   全模型的每个字节都要先在 rank 0 收齐：每个参数都要 all-gather 成完整张量，再由这一个源头发出全部字节（235B 按 VeOmni 默认的 fp32 是 940 GB）。训练侧加卡不会加源头，所以不会变快——verl 的测量里训练侧从 16 卡加到 32 卡，NCCL 只从 21.7 秒变到 21.5 秒。`sharded_nixl` 让每个 rank 直接发自己那片，去掉的就是这一个点。

   </details>

3. 分桶（默认 2048 MB）、双缓冲各解决什么？为什么峰值显存与模型大小无关？

   <details markdown="1"><summary>答案</summary>

   分桶让每次传输的消息大小固定、次数 = 全量字节 / 2048 MB，NCCL / RDMA 效率稳定；双缓冲让“填桶（all-gather）/ 传桶 / 装桶（推理侧加载）”三步在两个桶上流水；任何时刻只有两个桶在飞，峰值 4 GB，与 $$N$$ 无关。

   </details>

4. 增量同步的前提是什么？dense 与 MoE 每步各变化多少？为什么 MoE 收益更大？

   <details markdown="1"><summary>答案</summary>

   每 rank 能对自己的分片做 bit-exact diff（保留上一版本的副本或哈希）、推理侧支持原地稀疏覆盖、且权重是 bf16；dense 每步 1–3% 的参数值变化，MoE 只有 0.02–0.05%（每步只有被路由到的专家更新）——MoE 参数多、变化少，增量省得最多。

   </details>

5. 同步形态一步 10 分钟、同步 60 秒；异步形态 $$k = 2$$、$$T_{mb} = 2$$ 分钟、同步 60 秒：各浪费多少？

   <details markdown="1"><summary>答案</summary>

   同步：60 / 600 = 10%，正好是“该上增量”的阈值；异步：rollout 池空转 $$T_{sync} / (kT_{mb} + T_{sync}) = 60 / 300 = 20\%$$——同步越快 $$k$$ 能越小（staleness 越低）而不多付空转。

   </details>

[^q0]: **映射**是布局 + 传输两半：布局把 Megatron TP4 / PP8 / EP32 的分片翻译成 HF 名字与形状的张量流（拆交错的 QKV、拆 gate / up、专家本地编号 → 全局编号、PP 的层号偏移），在训练侧量化到 FP8（scale 是必须一起传的权重），再由推理侧按 vLLM TP8 / DP4 / EP32 的布局取自己那份；中间接口是 `(name, tensor)` 生成器（[第二章](#二布局之一名字与形状)、[第三章](#三布局之二从分片到完整再到分片)、[第六章](#六量化传输)）。**字节**：671B FP8 是 $$N$$ 字节 ≈ 671 GB（bf16 传是 $$2N$$）。**链路与时间**：FP8 副本只能走全量：「逐参数 all-gather → rank 0 广播」让全模型在 rank 0 收齐，单张网卡的理论下界 13 秒，实测量级 30–80 秒；checkpoint-engine 经 CPU 的 P2P + 节点内广播是二十秒量级。推理侧改用 bf16，就可以让每个训练 rank 直接写自己的分片（`sharded_nixl`），外推 **8–9 秒**，瓶颈是推理侧装桶；分桶（默认 2048 MB）让通信次数与峰值显存与模型大小无关，双缓冲让填 / 传 / 装重叠（[第四章](#四传输方式)、[第五章](#五分桶与流水)、[第八章](#八一次同步多少秒)）。
[^q1]: MoE 每步只有 0.02–0.05% 的参数变化，增量只传几百 MB，但要求推理侧是 bf16，FP8 副本目前用不了；`delta_sharded` 每 rank 对自己分片做 bit-exact diff、稀疏 gather、原地覆盖，几乎不随 $$N$$ 变——32B 到 235B 持平 12–15 秒，235B 上比全量快 21 倍。省的不只是字节，是「没有人持有完整模型」。同步形态下同步占步时间 10% 以上就该上增量或分片直写；异步形态下 $$T_{sync} / (kT_{mb} + T_{sync})$$ 决定 rollout 池的空转。详见[第七章](#七增量同步delta_sharded)、[第八章](#八一次同步多少秒)。
