---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（10）：全模态服务——一个请求经过几个模型"
subtitle: "Serving Omni-modality Models: Stages, Streaming Hand-off, Placement and Full Duplex"
tags: [Diffusion, Omni, Speech, Serving, Inference, vLLM, SGLang, AI, AI-Infra]
catalog: true
date: 2026-08-21 12:00:00
updated: 2026-12-30
---

> **更新 @2026-12-30**：本文所在系列按学习地图的阅读顺序排到这个日期。文中引用的 vLLM-Omni v0.34.0（2026-11-21）、SGLang v1.0.1（2026-12-18）发布于本文日期之后。

上一篇[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)的服务里只有一个生成模型：文本编码、去噪、VAE 解码，三段都围着同一个 DiT 转。

现在很多模型不是这样。用户对着手机说一句话，模型用声音回答，中间要先由一个大语言模型想好说什么，再由另一个模型把文字变成声音编码，最后由第三个网络还原成波形。有的图像模型先逐个 token 推理出画面布局，再交给 DiT 去噪。还有的一次生成带声音的视频。这类输入输出都不止一种模态的模型，叫**全模态**（omni-modality）模型。

它们给服务带来三个新问题：

1. **一个请求要经过几个模型，算法还不一样**：有的逐个 token 生成，有的一步步去噪，有的只算一次。没有一个调度器能同时管好这三种；
2. **后一个模型不该等前一个全部做完**。语音对话里，用户等的是第一声，不是整段回答；
3. **几个模型的快慢差很多**，该给谁几张卡，要按各自的耗时来配。

语音模型本身的原理（mel、codec、残差量化、Thinker-Talker）在[《语音（上）》](/speech-and-omni-models-audio-encoders-codecs-and-duplex.html)和[《语音（下）》](/speech-understanding-generation-and-full-duplex.html)里，本篇只讲怎样部署。引擎以 vLLM-Omni v0.34.0 为主，它是专门为这类模型做的；SGLang v1.0.1 的做法在有差别的地方对照。

本篇要回答的核心问题是：

> **语音对话里，回答要 6 秒才能全部生成完，怎样让用户半秒就听到第一声，而且中间不断？[^q0] 一个图像模型先推理 25 秒、再去噪 34 秒，两段各要几张卡？[^q1] 用户打断了模型，对话历史里应该留下哪些字？[^q2]**

## 一、总览

本篇先看一个请求要经过哪几个模型，再看引擎怎样把它们连起来、中间传什么；然后讲让后一段提前开工的办法，以及各段配几张卡。这几章是通用的。后面三章各看一类模型：先推理再画图，音频和视频一起生成，可以随时打断的实时对话。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先把请求拆成几段并连起来，再让各段同时开工、配好卡，最后看三类模型各自的特殊之处
flowchart TB
    subgraph GA["拆开与连接（第二、三、四章）"]
        direction TB
        C2["<b>分成几段（第二章）</b><br/>• 四个模型的拆法<br/>• 三类 stage，三种调度<br/>• 什么时候不拆"]
        C3["<b>描述与调度（第三章）</b><br/>• 两层配置：模型结构和部署<br/>• Orchestrator 负责路由<br/>• 分进程启动"]
        C4["<b>段间传输（第四章）</b><br/>• 传 token、隐状态还是 KV<br/>• 连接器的选择"]
        C2 -->|"每段一个引擎，谁来串起来"| C3
        C3 -->|"串起来以后，中间结果怎样过去"| C4
    end
    subgraph GB["快与省（第五、六章）"]
        direction TB
        C5["<b>边产边传（第五章）</b><br/>• 第一声从 6.5 秒到 0.5 秒<br/>• 第一块攒几帧才不断<br/>• 多付的计算"]
        C6["<b>配卡与合批（第六章）</b><br/>• 先找最慢的一段<br/>• 各段的合批效果不同<br/>• 副本数按耗时配"]
        C5 -->|"几段同时跑，慢的那段拖住全部"| C6
    end
    subgraph GC["三类模型（第七、八、九章）"]
        direction TB
        CX["<b>各自的特殊之处</b><br/>• <b>先推理再画图（第七章）</b><br/>◦ 传 token 或传 KV<br/>◦ 同一份权重要不要拆<br/>• <b>音视频联合生成（第八章）</b><br/>◦ 同一条序列里一起去噪<br/>◦ 编码可以拆出去<br/>• <b>实时与全双工（第九章）</b><br/>◦ 连接、打断、播放确认<br/>◦ 历史只留听到的"]
    end
    C10["<b>引擎支持与指标（第十章）</b>"]
    C4 -->|"能传了，就不必等前一段做完"| C5
    C6 -->|"通用的办法有了，看具体模型"| CX
    CX -->|"哪个引擎能跑，上线看什么"| C10
    classDef ga fill:#e3f2fd,stroke:#1565c0;
    classDef gb fill:#e8f5e9,stroke:#2e7d32;
    classDef gc fill:#f3e5f5,stroke:#6a1b9a;
    classDef other fill:#fff3e0,stroke:#ef6c00;
    class C2,C3,C4 ga;
    class C5,C6 gb;
    class CX gc;
    class C10 other;
```

**说明**：

- **分成几段**：每段是一个模型或模型的一部分，按计算方式分成三类（[第二章](#二一个请求要经过几个模型)）。
- **描述与调度**：模型有几段写在代码里，每段放哪张卡写在 YAML 里（[第三章](#三怎样描述和调度几个-stage)）。
- **段间传输**：大多数中间结果很小，KV cache 是例外（[第四章](#四stage-之间传什么)）。
- **边产边传**：核心问题第一问的答案在这里（[第五章](#五边产边传语音对话)）。
- **配卡与合批**：核心问题第二问的答案在这里（[第六章](#六各段配几张卡)）。
- **先推理再画图**：前一段是自回归模型，后一段是 DiT（[第七章](#七先推理再画图)）。
- **音视频联合生成**：声音只占序列的约 1%，却决定了模型不能按模态拆（[第八章](#八音视频联合生成)）。
- **实时与全双工**：核心问题第三问的答案在这里（[第九章](#九实时与全双工对话)）。
- **引擎支持与指标**：图像、视频两个引擎都能跑，语音对话目前以 vLLM-Omni 为主（[第十章](#十引擎支持与指标)）。

本文的章节安排：

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一个请求要经过几个模型 | 四个例子<br/>三类 stage<br/>什么时候不拆 |
| 三 | 怎样描述和调度 | 两层配置<br/>请求走一遍<br/>部署 YAML<br/>分进程启动 |
| 四 | stage 之间传什么 | 五种中间结果的大小<br/>连接器 |
| 五 | 边产边传 | 一个 token 变成声音<br/>整段与分块交接<br/>第一块攒几帧<br/>代价 |
| 六 | 各段配几张卡 | 瓶颈<br/>合批<br/>副本 |
| 七 | 先推理再画图 | GLM-Image、BAGEL、HunyuanImage-3 |
| 八 | 音视频联合生成 | MiniMax-H3、LTX-2.5、MOVA |
| 九 | 实时与全双工对话 | 两种全双工<br/>打断<br/>历史 |
| 十 | 引擎支持与指标 | vLLM-Omni 与 SGLang<br/>六个指标 |
| 十一、十二 | 小结、自测 | |

Table: 本文的章节安排

## 二、一个请求要经过几个模型

### 1. 四个例子

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 240, "padding": 12}}}%%
%% 图：四个全模态模型各分成几段，箭头上是段间传的东西
flowchart TB
    subgraph M1["Qwen3-Omni：语音对话"]
        direction LR
        A1["<b>Thinker</b><br/>• 30B MoE<br/>• 听、看、想<br/>• 出文本"] -->|"隐状态"| A2["<b>Talker</b><br/>• 3B MoE<br/>• 出声音编码"] -->|"编码"| A3["<b>Code2Wav</b><br/>• 约 200M 卷积<br/>• 出波形"]
    end
    subgraph M2["GLM-Image：先推理再画图"]
        direction LR
        B1["<b>AR 模型</b><br/>• 40 层 LLM<br/>• 出约 1,300 个画面 token"] -->|"token id"| B2["<b>DiT + VAE</b><br/>• 50 步去噪<br/>• 出图像"]
    end
    subgraph M3["BAGEL：同一个主干又想又画"]
        direction LR
        D1["<b>Thinker</b><br/>• 28 层 LLM<br/>• 出文本"] -->|"KV cache"| D2["<b>DiT + VAE</b><br/>• 读 KV 去噪<br/>• 出图像"]
    end
    subgraph M4["MiniMax-H3：音视频联合生成"]
        direction LR
        E1["<b>编码</b><br/>• 文本编码器<br/>• 视频、音频 VAE 编码"] -->|"embedding、条件 latent"| E2["<b>DiT + VAE</b><br/>• 音视频一起去噪<br/>• 出视频和声音"]
    end
    M1 ~~~ M2
    M2 ~~~ M3
    M3 ~~~ M4
    classDef ar fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef dit fill:#fff7e0,stroke:#c98a00,color:#222
    classDef once fill:#e8f5e9,stroke:#2e7d32,color:#222
    class A1,A2,B1,D1 ar
    class B2,D2,E2 dit
    class A3,E1 once
```

图里的每个方框叫一个 **stage**：能单独加载、单独占卡、单独排队的一段。蓝色逐个 token 生成，黄色一步步去噪，绿色只算一次。

以 Qwen3-Omni 为例，用户说「今天天气怎么样」：

1. **Thinker** 是一个能听能看的大语言模型。它把声音编码成向量，和文字一起读进去，逐个 token 写出回答；
2. **Talker** 是一个小得多的语言模型。它读 Thinker 写的内容，逐帧写出**声音编码**：一帧对应 80 毫秒的声音，用 16 个整数表示；
3. **Code2Wav** 是一个卷积网络，把这些整数还原成 24 kHz 的波形。

用户只要文字的时候，走完第一步就结束。

### 2. 三类 stage，三种调度

三类 stage 的计算方式不同，合批和显存的管法也不同：

| | 自回归 | 扩散 | 一次前向 |
|---|---|---|---|
| 例子 | Thinker、Talker、GLM-Image 的 AR | DiT | Code2Wav、编码器 |
| 一个请求跑几次前向 | 每个 token 一次，事先不知道多少次 | 步数固定，事先知道 | 一次；分块时每块一次 |
| 要长期占住的显存 | KV cache，随长度增长 | latent，大小不变 | 没有 |
| 合批的办法 | 连续批处理：随时进，随时出 | 形状相同的才能合，大图几乎没有收益 | 攒几个一起算 |
| vLLM-Omni 里的类型 | `LLM_AR` | `DIFFUSION` | `LLM_GENERATION` |

Table: 三类 stage 的差别

如果把三个模型放进同一个循环，由一个调度器管，会互相拖累。Thinker 的一步约 9 毫秒，DiT 的一步可能要几百毫秒。两者排在同一条队列里，对话的每个 token 都要等去噪走完一步。

所以全模态引擎的做法是：**每个 stage 有自己的引擎、自己的队列、自己的批，互相之间只传中间结果**。自回归的 stage 直接用 vLLM 的调度器（[《Scheduler》](/scheduler-batch-and-fairness.html)），扩散的 stage 用上一篇讲的那种。

### 3. 什么时候不拆

拆开要付传输和管理的代价，下面几种情况不值得：

- **两段用同一份权重**。BAGEL、HunyuanImage-3 的「想」和「画」是同一个主干，拆成两段就要放两份权重（[第七章](#3-同一份权重要不要拆)）；
- **两段每一步都要交换数据**。Cosmos3 的推理塔和生成塔在一个 stage 里；音视频联合模型的两种 token 每一层都互相看，也不能按模态拆（[第八章](#八音视频联合生成)）；
- **流量小，一张卡放得下**。BAGEL 自带 `bagel_single_stage.yaml`，一个 stage 做完全部，少一套进程，少一次传输。

拆的理由则有三个：各段的算法不同，各段需要的卡数不同，后一段可以提前开工。三个理由一个都不占，就不要拆。

## 三、怎样描述和调度几个 stage

### 1. 两层配置：模型有几段，每段放哪里

一个模型分成几段，由模型结构决定，部署的人改不了；每段放哪张卡、开多大的批，由部署的人决定。vLLM-Omni 把这两件事分开写：

- **`PipelineConfig`**：写在代码里，随模型登记。有几个 stage、谁接谁、每段是哪一类、最终输出什么；
- **`DeployConfig`**：写在 YAML 里。每段的卡、显存比例、批大小、副本数、连接器。

Qwen3-Omni 的 `PipelineConfig`（省略了和本文无关的字段）：

```python
# vLLM-Omni v0.34.0  vllm_omni/model_executor/models/qwen3_omni/pipeline.py（节选）
QWEN3_OMNI_PIPELINE = PipelineConfig(
    model_type="qwen3_omni_moe",
    default_deploy_config_name="qwen3_omni_moe.yaml",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),                 # 直接接用户请求
            final_output=True,
            final_output_type="text",         # 文本从这里就可以返回
            custom_process_next_stage_input_func=f"{_PROC}.thinker2talker_full_payload",
            async_chunk_process_next_stage_input_func=f"{_PROC}.thinker2talker_async_chunk",
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="talker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(0,),               # 接 stage 0
            custom_process_next_stage_input_func=f"{_PROC}.talker2code2wav_full_payload",
            async_chunk_process_next_stage_input_func=f"{_PROC}.talker2code2wav_async_chunk",
            sampling_constraints={"detokenize": False, "stop_token_ids": [2150]},
        ),
        StagePipelineConfig(
            stage_id=2,
            model_stage="code2wav",
            execution_type=StageExecutionType.LLM_GENERATION,
            input_sources=(1,),
            final_output=True,
            final_output_type="audio",
        ),
    ),
)
```

**说明**：

- `input_sources` 把几个 stage 连成一张图；
- `final_output=True` 有两处：文本从 stage 0 出，声音从 stage 2 出，所以一个请求有两路输出；
- 每段有两个交接函数，一个整段交接（`full_payload`），一个分块交接（`async_chunk`）。用哪个由部署时的开关决定，[第五章](#五边产边传语音对话)会比较两者。

因为这一层在代码里，**接入一个新的多段模型，不是写一份 YAML 就行**：要登记 `PipelineConfig`，还要写段与段之间的交接函数。

### 2. 一个请求走一遍

运行时有一个总管，叫 **Orchestrator**。它不做计算，只记住每个请求走到哪一段，把请求发给对应的 stage，再把输出送回去。

```mermaid
%% 图：一次语音对话请求在 vLLM-Omni 里的流转（分块交接）
sequenceDiagram
    participant U as 用户
    participant O as Orchestrator
    participant T as stage 0<br/>Thinker
    participant K as stage 1<br/>Talker
    participant W as stage 2<br/>Code2Wav
    U->>O: 请求，modalities: text、audio
    O->>T: 提交
    O->>K: 预先提交，等数据
    O->>W: 预先提交，等数据
    loop 每个文本 token
        T-->>O: 文本增量
        O-->>U: 文本流
        T->>K: 隐状态（走连接器）
    end
    loop 每攒够一块
        K->>W: 声音编码（走连接器）
        W-->>O: 一段波形
        O-->>U: 声音流
    end
    O->>U: 结束
```

这张图里有两条路：

- **控制信息**走 Orchestrator：提交、完成、取消；
- **中间数据**走连接器，从上一段直接到下一段，不经过 Orchestrator。

分块交接时，后两段在一开始就提交好了，数据一到就能开工。整段交接时，Orchestrator 等上一段完成，再提交下一段。

取消也由 Orchestrator 负责。用户断开连接，要通知所有的 stage。只停 Thinker，Talker 会把已经收到的内容继续念完，白占一张卡。

### 3. 部署文件

官方默认的部署用两张 H100：

```yaml
# vLLM-Omni v0.34.0  vllm_omni/deploy/qwen3_omni_moe.yaml（节选）
async_chunk: true                      # 分块交接

connectors:
  connector_of_shared_memory:
    name: SharedMemoryConnector
    extra:
      initial_codec_chunk_frames: 4    # 第一块 4 帧
      codec_chunk_frames: 25           # 之后每块 25 帧
      codec_left_context_frames: 25    # 每块带上前面 25 帧

stages:
  - stage_id: 0                        # Thinker 独占卡 0
    devices: "0"
    gpu_memory_utilization: 0.9
    max_num_seqs: 64
  - stage_id: 1                        # Talker 和 Code2Wav 共用卡 1
    devices: "1"
    gpu_memory_utilization: 0.6
    max_num_seqs: 64
    input_connectors:
      from_stage_0: connector_of_shared_memory
  - stage_id: 2
    devices: "1"
    gpu_memory_utilization: 0.1
    max_num_seqs: 64
    input_connectors:
      from_stage_1: connector_of_shared_memory
```

`gpu_memory_utilization` 是这个 stage 可以用掉的整张卡的比例。同一张卡上几个 stage 的比例加起来不能超过 1，这里是 0.6 + 0.1。

启动和请求：

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091

curl http://localhost:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    "messages": [{"role": "user", "content": "今天适合出门吗？"}],
    "modalities": ["text", "audio"]
  }'
```

`modalities` 只写 `["text"]`，请求到 Thinker 就结束，不占后两段。

临时改某一段的参数，不用另写一份 YAML，用 `--stage-overrides` 传 JSON：

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
  --stage-overrides '{"0": {"max_num_seqs": 32}, "2": {"gpu_memory_utilization": 0.2}}'
```

### 4. 每段单独一个进程

上面的命令把几段都起在一台机器上。要跨机器，或者想单独重启某一段，就分开启动：

```bash
# 机器 A：API 服务、Orchestrator 和 Thinker
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
  --stage-id 0 --omni-master-address 10.0.0.1 --omni-master-port 26000

# 机器 B：Talker，只干活，不开 HTTP 端口
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --headless \
  --stage-id 1 --omni-master-address 10.0.0.1 --omni-master-port 26000

# 机器 B：Code2Wav
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --headless \
  --stage-id 2 --omni-master-address 10.0.0.1 --omni-master-port 26000
```

跨机器时，默认的共享内存连接器用不了，要换成下一章讲的网络连接器。

## 四、stage 之间传什么

### 1. 五种中间结果

传什么，决定了传输是不是问题。五种情况按大小排：

| 从 → 到 | 传的东西 | 大小怎样算 | 例子 |
|---|---|---|---|
| Talker → Code2Wav | 声音编码 | 每帧 16 个整数 | 27 秒声音 343 帧，约 5,500 个整数，按 8 字节算 44 KB |
| GLM-Image 的 AR → DiT | 画面 token id | 每个 token 一个整数 | 约 1,300 个，约 10 KB |
| Thinker → Talker | 词向量和第 24 层的隐状态 | 每个 token 2 × 2048 个数 × 2 字节 | 每 token 8 KB，100 个 token 0.8 MB |
| 编码器 → DiT | 文本 embedding、条件 latent | 随提示词和参考素材变 | MiniMax-H3 的编码 stage |
| BAGEL 的 Thinker → DiT | KV cache | 28 层 × 2 × 4 个头 × 128 × 2 字节 | 每 token 57 KB，500 个 token 约 28.7 MB |

Table: stage 之间的五种中间结果

除了 KV cache，都不到几 MB。拿最大的 28.7 MB 来算，走 25 GB/s 的 RDMA 网卡约 1.1 毫秒，和几秒到几十秒的去噪比可以忽略。

所以全模态服务里，**传输带宽一般不是瓶颈，要小心的是每次传输的固定开销和等待**。语音对话每个 token 都要交接一次，一次多 5 毫秒，100 个 token 就是 0.5 秒。这种交接应该放在后台线程里做，不让调度器停下来等。

### 2. 为什么 Talker 要读隐状态

Thinker 已经写出了文字，Talker 为什么不直接读文字，还要传 2048 维的向量？

因为文字里丢了信息。「真的吗」三个字，可以是惊喜，也可以是怀疑，怎么念取决于前文。这些信息在 Thinker 的隐状态里有，在文字里没有。Qwen3-Omni 传两份：

- **词向量**：说的是哪个字；
- **第 24 层的隐状态**（Thinker 共 48 层）：这个字在这段对话里是什么意思。中间层既读过前文，又还没有完全转去预测下一个词。

代价是两段绑死了。换掉 Thinker，Talker 就要重新训练。GLM-Image 只传 token id，两段之间松得多，所以 SGLang 可以把它的 AR 段换成另一个独立的服务（[第七章](#1-传-tokenglm-image)）。

### 3. 连接器

段间的数据由**连接器**（connector）搬运，接口只有存（`put`）和取（`get`）。vLLM-Omni 带了几种，用哪种看两段在不在同一台机器：

| 连接器 | 适合 | 说明 |
|---|---|---|
| `SharedMemoryConnector` | 同一台机器 | 默认，走主机共享内存 |
| `MooncakeTransferEngineConnector` | 跨机器，有 RDMA | 点对点直传，KV cache 用它 |
| `MooncakeStoreConnector` | 跨机器，多个接收方 | 先存进分布式缓存，再各自取 |
| NIXL、Mori、Yuanrong | 跨机器 | 对接各自的传输库，按集群已有的选 |

Table: vLLM-Omni v0.34.0 的连接器

当前的实现里，数据要先从显存拷到主机内存，送到对面，再拷进显存（device → host → device）。所以即使两段在同一台机器的两张卡上，也不走 NVLink。对几 KB 的声音编码没有影响；KV cache 大、又要求很低延迟时，才要把这次拷贝算进去。

## 五、边产边传：语音对话

### 1. 一个文本 token 怎样变成声音

![一个文本 token 变成声音的过程](/img/in-post/omni-modality-serving-stages-and-streaming-token-to-audio.svg)

Talker 每走一步写出一帧。一帧 16 个整数来自 16 个码本：第 1 个由 Talker 自己生成，决定大致的音；其余 15 个由一个小网络接着补上，决定音色和细节。

先看公式，再代数字。设每帧能播 $$T_\text{play}$$ 毫秒，生成一帧要 $$T_\text{gen}$$ 毫秒，那么

$$
\text{RTF} = \frac{\text{生成时间}}{\text{声音时长}} \approx \frac{T_\text{gen}}{T_\text{play}}
$$

RTF 叫**实时率**（real-time factor）。小于 1，生成比播放快，才可能边生成边播。

vLLM-Omni 在 H800 上测的一组数（输入 100 个 token，输出 100 个文本 token 加声音，一次一个请求）：总时间 6.58 秒，RTF 0.24。由此推出：

- 声音长度约 6.58 ÷ 0.24 ≈ 27.4 秒，也就是 27.4 ÷ 0.08 ≈ 343 帧；
- 每个文本 token 约 3.4 帧；
- Thinker 写 100 个 token 约 0.87 秒，剩下的约 5.5 秒几乎都是 Talker，每帧约 16 毫秒。

Thinker 是 30B 的大模型，却只占 13% 的时间；3B 的 Talker 占了八成以上，因为它要走 343 步，Thinker 只走 100 步。

### 2. 整段交接与分块交接

整段交接时，Talker 等 Thinker 写完全部 100 个 token，Code2Wav 等 Talker 写完全部 343 帧。用户要到第 6.46 秒才听到第一声。

**分块交接**（vLLM-Omni 里叫 async chunk）让三段同时跑：

- Thinker 每写一个 token，就把它的向量交给 Talker；
- Talker 每攒够一块（默认 25 帧），就交给 Code2Wav；
- Code2Wav 算完一块，立即发给用户。

![整段交接与分块交接的时间线](/img/in-post/omni-modality-serving-stages-and-streaming-chunk-timeline.svg)

同一组测试的结果：

| 并发 | 交接方式 | 第一声 | 总时间 | RTF |
|---|---|---|---|---|
| 1 | 整段 | 6.46 s | 6.58 s | 0.24 |
| 1 | 分块 | **0.52 s** | 6.18 s | 0.22 |
| 10 | 整段 | 13.41 s | 13.52 s | 0.49 |
| 10 | 整段，Code2Wav 一批 64 个 | 9.41 s | 9.52 s | 0.34 |
| 10 | 分块 | **1.63 s** | 11.15 s | 0.41 |

Table: Qwen3-Omni 两种交接方式的实测（H800，来自 vLLM-Omni v0.34.0 文档）

第一声早了 92%，总时间只少 6%。**分块交接省的是等待，不是计算**。这和上一篇讲的多卡并行正好互补：多卡让一段算得更快，分块让几段重叠起来。

第四行和第五行还说明一件事：并发 10 的时候，整段交接加上 Code2Wav 合批，总时间反而比分块短。没有人在等第一声的离线任务（给一批文章配音），用整段交接更好。

### 3. 第一块攒几帧

第一声的时间，约等于 Talker 攒够第一块的时间。25 帧要 25 × 16 = 400 毫秒，再加上 Thinker 的第一个 token 和 Code2Wav，约 0.5 秒；只攒 4 帧，估算约 0.17 秒。那么第一块是不是越小越好？

不是。第一块播完以前，第二块必须已经到了，否则声音会断。设第一块 $$n_1$$ 帧，第二块 $$n_2$$ 帧，不断的条件是

$$
n_1 \times T_\text{play} \ge n_2 \times T_\text{gen}
$$

左边是第一块能播多久，右边是第二块要算多久。取 $$n_2 = 25$$，$$T_\text{play} = 80$$ 毫秒：

- 一个请求，$$T_\text{gen} = 16$$：$$n_1 \ge 25 \times 16 / 80 = 5$$ 帧；
- 十个请求同时，$$T_\text{gen}$$ 约 33：$$n_1 \ge 25 \times 33 / 80 \approx 10.3$$，要 11 帧。

![第一块要攒几帧才不断](/img/in-post/omni-modality-serving-stages-and-streaming-first-chunk.svg)

这是没算网络抖动和 Code2Wav 时间的下限，实际要再留一些。默认配置的第一块是 4 帧，第一声很快，但按上面的估算，第二块会晚到 80 毫秒，得靠客户端先缓冲一点再播。

两头都要的办法是**逐块加大**，在连接器的 `extra` 里配：

```yaml
codec_chunk_ramp: [4, 4, 8, 16, 25]    # 第 1 块 4 帧，第 2 块 4 帧，……之后都是 25 帧
```

按每帧 33 毫秒算一遍：

| 块 | 帧数 | 算完的时刻 | 前面的声音播到 | 断不断 |
|---|---|---|---|---|
| 1 | 4 | 132 ms | 从 132 ms 开始播 | |
| 2 | 4 | 264 ms | 452 ms | 不断 |
| 3 | 8 | 528 ms | 772 ms | 不断 |
| 4 | 16 | 1,056 ms | 1,412 ms | 不断 |
| 5 | 25 | 1,881 ms | 2,692 ms | 不断 |

Table: 逐块加大时，每一块都赶在播完之前到（每帧生成 33 ms）

每一块都比前面攒下的声音先到，第一声仍然只等 4 帧。同样是每帧 33 毫秒，从 4 帧直接跳到 25 帧，第二块会晚 505 毫秒。

负载也会变，固定的数总有不合适的时候。Qwen3-TTS 的做法是按当前的并发选第一块：空闲时 2 帧，忙起来升到 4、8、16 帧。

### 4. 分块多付了什么

Code2Wav 是卷积网络，算一帧要看它前面的若干帧。只给它 25 帧，开头几帧就缺了前文，两块的接缝处会有杂音。所以每一块都要带上前面的 25 帧一起算，算完把这部分丢掉：

```python
# vLLM-Omni v0.34.0  stage_input_processors/qwen3_omni.py  talker2code2wav_async_chunk（节选）
left_context_size = max(0, min(length - context_length, left_context_size_config))
end_index = min(length, left_context_size + context_length)

codes = (
    torch.cat(transfer_manager.code_prompt_token_ids[request_id][-end_index:], dim=0)
    .transpose(0, 1).reshape(-1)
)
```

`context_length` 是这一块的新帧数，`left_context_size` 是带上的旧帧数，`[-end_index:]` 从末尾取出两者。25 帧新的带 25 帧旧的，**Code2Wav 的计算量是整段交接的两倍**。

Code2Wav 在 Qwen3-Omni 里很小，多算一倍不明显。单独做语音合成（TTS）时就明显了。Qwen3-TTS 在 H200 上，分块把第一声从 733 毫秒降到 64 毫秒，总时间却从 733 毫秒涨到 941 毫秒，多了约 30%。

所以分块的大小是一个取舍：

| | 块小 | 块大 |
|---|---|---|
| 第一声 | 早 | 晚 |
| Code2Wav 重复计算 | 多 | 少 |
| 交接次数 | 多 | 少 |
| 适合 | 实时对话的开头 | 后面的部分、离线任务 |

Table: 分块大小的取舍

> [!NOTE] CUDA graph 在自回归段收益很大
> [《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)里讲过，DiT 用 CUDA graph 往往看不到收益，因为一步要几十毫秒以上，CPU 发指令的时间可以忽略。Talker 正好相反，模型小、一步几毫秒，CPU 发指令的时间占了大头。vLLM-Omni 的文档里，Qwen3-Omni 在 A100 上打开 CUDA graph，总时间从 308 秒降到 62 秒。所以默认配置里三段都开着它。

## 六、各段配几张卡

### 1. 先找最慢的一段

几段连成一条流水线，每秒能做多少个请求，由最慢的一段决定。设第 $$i$$ 段有 $$c_i$$ 张卡，一批 $$b_i$$ 个要 $$t_i$$ 秒，那么

$$
\text{吞吐} = \min_i \frac{c_i \, b_i}{t_i}, \qquad \text{每个请求的卡秒} = \frac{\sum_i c_i}{\text{吞吐}}
$$

用 GLM-Image 算一遍。官方在 A800 上实测，AR 段 25 秒，DiT 段（含 VAE）34 秒，都是一次一个请求。

![GLM-Image 两段的三种配卡](/img/in-post/omni-modality-serving-stages-and-streaming-glm-placement.svg)

三种配法：

- **一张卡先后跑两段**：59 秒做完一个，59 卡秒。前提是两段的权重一张卡放得下（AR 约 38 GiB，DiT 约 20 GiB，80 GB 的卡放得下，但留给 KV 的不多）；
- **各一张卡**：吞吐由 34 秒的 DiT 决定，2 张卡 × 34 秒 = **68 卡秒，比不拆还贵**。AR 那张卡每 34 秒有 9 秒闲着；
- **AR 合批，DiT 多配几张**：假设 AR 一次收 8 个，时间涨到 30 秒，那么它每秒做 8 ÷ 30 = 0.267 个。DiT 一张卡每秒 1 ÷ 34 个，要 9 张才跟得上。一共 10 张卡，每秒 9 ÷ 34 = 0.265 个，**38 卡秒，比不拆省 36%**。

8 个一批 30 秒是假设的数，上线前要自己测。结论不依赖它的精确值：**拆开本身不省卡，拆开以后让能合批的一段合批，才省卡**。

第二种配法虽然贵，也不是没有用。流量小、要延迟稳定的时候，两段不抢同一张卡，下一个请求在 34 秒后就能开始，不用等 59 秒。

### 2. 各段的合批效果

| 段 | 合批效果 | 原因 |
|---|---|---|
| Thinker、AR | 很好 | 每步只算一个 token，时间花在读权重上，多几个请求一起读，几乎不加时间 |
| Talker | 很好 | 同上 |
| Code2Wav | 好，但要攒 | 网络小，一个请求用不满 GPU |
| DiT | 大图几乎没有 | 一个请求就把 GPU 用满了 |

Table: 各段的合批效果

Talker 合批的效果可以看 Qwen3-TTS（H200）：10 个请求同时来，不合批时 RTF 是 2.19，生成比播放还慢，声音一定会断；合批以后降到 0.29，吞吐是 8.4 倍。对语音服务，**合批不只是省钱，它决定了能不能实时**。

### 3. 副本数

某一段成了瓶颈，就只给它加副本。CosyVoice 3 的高并发配置是一个例子：

```yaml
# vLLM-Omni v0.34.0  deploy/cosyvoice3_full_response_high_concurrency.yaml（节选）
stages:
  - stage_id: 0            # 出声音编码
    devices: "0"
    num_replicas: 1
    max_num_seqs: 64
  - stage_id: 1            # 编码变波形
    devices: "0,0"         # 两个副本都在卡 0
    num_replicas: 2
    max_num_seqs: 32
```

第一段一批 32 个和 64 个，一步的时间差不多，所以加大批就行，不用加副本。后一段已经是瓶颈，就开两个副本。

配卡的步骤：

1. 每段单独压测，测出不同批大小的时间 $$t_i(b)$$；
2. 每段算出单卡每秒能做几个：$$b / t_i(b)$$，取还满足延迟要求的最大值；
3. 目标流量除以它，得到每段的卡数；
4. 很小的段（Code2Wav、编码器）不单独占卡，和别的段放在一起，用 `gpu_memory_utilization` 分显存；
5. 放在一起后再压测一次，因为它们会抢算力。

## 七、先推理再画图

这类图像模型先用自回归模型想清楚画什么，再用 DiT 画出来。画面里有很多文字、有复杂的布局时，效果比直接去噪好。前后两段怎样交接，有三种做法。

### 1. 传 token：GLM-Image

GLM-Image 的 AR 段逐个写出**画面 token**：把图像切成格子，每个格子一个编号，说明这里大致是什么。1024² 的图约 1,300 个。DiT 段拿它们当条件，走 50 步去噪，补出细节。

两段之间只有约 10 KB 的整数，权重也完全独立。所以它可以拆得很彻底：

- **vLLM-Omni**：两个 stage，默认各占一张卡，AR 段的 `max_num_seqs` 是 1，要合批得自己调大；
- **SGLang**：AR 段可以交给另一个独立的 SGLang 服务，扩散服务通过 HTTP 去要：

```bash
# 扩散服务，AR 段交给 http://ar-host:30000
sglang serve --model-path zai-org/GLM-Image \
  --srt-encoder-url http://ar-host:30000 \
  --srt-encoder-timeout 100
```

独立服务有连续批处理，多个扩散实例可以共用它，正好是上一章的第三种配法。目前只支持文生图。

AR 段还带来一个上一篇没有的麻烦：**时长不再是事先就知道的**。纯 DiT 模型的步数写在参数里；AR 段要写多少个 token，在画面 token 之前还有没有别的输出，取决于模型。GLM-Image 的画面 token 数由分辨率决定，还能估；带思考过程的模型就只能按平均值估，准入时要多留余量。

### 2. 传 KV：BAGEL

BAGEL 的 DiT 不读 token，直接读 Thinker 的 KV cache。它每一层做 attention 时，把 Thinker 在同一层留下的 K、V 当作前文。

不传 KV 也可以，让 DiT 那边拿到文字重新算一遍。但 KV 已经有了，传一次就省掉这次计算。每个 token 57 KB，500 个 token 28.7 MB；打开 CFG，每个分支的前文不同，要多传几份。

什么时候传，有两种时机：

- **读完提示词就传**（`kv_transfer_criteria: prefill_finished`）：用户的提示词就是全部前文，默认这样；
- **想完再传**：思考模式下，模型先写一段想法，这段话也是前文，要等它写完。

### 3. 同一份权重要不要拆

HunyuanImage-3 更进一步：写文字和去噪用的是同一个 MoE 主干。拆成两段，两边都要加载完整的主干，显存翻倍。vLLM-Omni 给了几种部署：

| 部署 | 权重 | 并发 | 适合 |
|---|---|---|---|
| 拆开：2 卡 AR + 2 卡 DiT（`hunyuan_image_3_moe.yaml`） | 两份 | 两段可以同时做不同的请求 | 流量大 |
| 同卡共享（`hunyuan-image-3-weight-sharing.yaml`） | 一份 | 一个请求整个做完，才轮到下一个 | 流量小，卡少 |
| 只开一段（`hunyuan_image3_ar.yaml`、`hunyuan_image3_dit.yaml`） | 一份 | | 只要文字，或提示词已经写好 |

Table: HunyuanImage-3 的三种部署

共享权重时，两段在同一组卡上，AR 和 DiT 不能同时跑，所以请求只能一个接一个。省一半显存，换来的是没有流水线。

判断的办法还是上一章的公式。拆开以后，AR 段要能通过合批提高吞吐，省下的卡秒才抵得过多放的那份权重。

## 八、音视频联合生成

### 1. 为什么不能按模态拆

生成带声音的视频，早先的做法是先生成视频，再用另一个模型配音。画面和声音对不准：杯子落地了，声音晚半拍；人的口型对不上台词。

联合生成把视频和音频放在一起去噪。以 MiniMax-H3 为例，文本、视频、音频三种 token 拼成同一条序列，每一层都互相看：

![音视频联合生成的一条序列](/img/in-post/omni-modality-serving-stages-and-streaming-joint-av.svg)

14.4 秒的一段，视频约 104,000 个 token，音频每秒 80 个、共约 1,150 个，只占约 1%。由此得到两个结论：

- **加上声音几乎不加计算**。序列只长了约 1%，去噪时间基本由视频决定，前面几篇的加速办法照用；
- **不能把音频分出去单独跑**。它每一层都要和视频交换信息，分开就要每层传一次。

不同的模型，两种 token 交换信息的方式不同，部署上的结论一样：

| 模型 | 结构 | 部署 |
|---|---|---|
| MiniMax-H3 | 一个 DiT，一条序列 | 默认一个 stage，编码可拆出 |
| LTX-2.5 | 22B DiT 联合去噪，Gemma 文本编码器，音频另有 VAE 和 vocoder（48 kHz） | 一个 stage |
| MOVA | 一大一小两个塔，每层双向 cross-attention | 两个塔放在一起 |

Table: 三个音视频联合生成模型

### 2. 能拆出去的是编码

去噪之前要做的事不少：文本编码器读提示词；有参考图、参考视频、参考声音的，还要各自过 VAE 编码。这些都只算一次，和去噪之间也只传一次。

vLLM-Omni 的 `minimax_h3_disaggregated.yaml` 就这样拆：

```yaml
# vLLM-Omni v0.34.0  deploy/minimax_h3_disaggregated.yaml（节选）
stages:
  - stage_id: 0                   # 编码：文本 + 视频 VAE + 音频 VAE
    devices: "0,1"
    tensor_parallel_size: 2
  - stage_id: 1                   # 去噪 + VAE 解码
    devices: "2,3,4,5"
    model_loaded:
      text_encoder: false         # 这两样不加载，把显存让给 DiT
      vae_encoder: false
    parallel_config:
      ulysses_degree: 4
      vae_patch_parallel_size: 4
```

DiT 那 4 张卡不再加载文本编码器和 VAE 编码器，省下的显存可以留给更长的视频。

值不值得拆，仍按[上一篇](/diffusion-serving-shapes-batching-disaggregation-and-cost.html#六三段分离)的办法算。编码的 2 张卡大部分时间闲着，只服务一组 DiT 是亏的，要几组 DiT 共用才划算。

### 3. 输出：声音和画面要一起交

最后把两路结果装进一个 MP4，有两点要注意：

- **时间戳要对齐**。视频 24 fps，一帧 41.7 毫秒；音频 32 kHz，一帧视频对应约 1,333 个采样。345 帧视频是 14.375 秒，音频要裁成同样长；
- **两路都解码完才能封装**。音频解码很快，时间由视频 VAE 决定。要边生成边播，得换成自回归视频模型（[《自回归视频》](/autoregressive-video-generation-kv-cache-and-sessions.html)），音频也按同样的块切。

## 九、实时与全双工对话

### 1. 从一问一答到随时能打断

前面的语音对话是一问一答：用户说完，发一个 HTTP 请求，模型回答。打电话不是这样，双方随时可以开口。**全双工**就是模型在说的时候也在听。

做法有两种：

- **按轮次**。用一个检测器判断用户是不是说完了、是不是插话了；每说完一句，作为一个新请求提交。模型本身不需要改。Qwen3-Omni 走这条路；
- **模型自己听**。声音按很短的片段不停送进去，模型每个片段都决定说还是不说。MiniCPM-o 4.5、Nemotron VoiceChat 属于这一类。

对服务来说，两者有三个共同点：

1. **连接是长的**。用 WebSocket，vLLM-Omni 的地址是 `/v1/realtime?duplex=1`，`/v1/duplex` 是它的别名；
2. **服务有状态**。对话历史、正在播的回答、缓存都属于这个会话，后续消息要发到同一个实例；
3. **占用按会话算，不按请求算**。用户不说话的时候，会话还占着名额。能接多少个会话，是容量规划的单位。

### 2. 打断时要做的四件事

用户插话时，模型已经生成的比用户听到的多。[第五章](#五边产边传语音对话)算过，生成比播放快四五倍，用户听到第 1.85 秒，后面几秒的声音已经在发送队列里了。

```mermaid
%% 图：用户打断一次，客户端和服务端要做的事
sequenceDiagram
    participant C as 客户端
    participant S as 会话
    participant E as 三个 stage
    E-->>S: 声音，已生成 3.4 s
    S-->>C: 声音流
    C->>S: playback.ack（播到哪里了）
    C->>S: 用户开口
    S->>E: 取消这一轮，三段都停
    C->>C: 清空本地还没播的声音
    C->>S: conversation.item.truncate<br/>audio_end_ms: 1850
    S->>S: 按 1850 ms 截断历史
    C->>S: 新的一句话
    S->>E: 用截断后的历史提交
```

四件事缺一件都会出问题：

- **停掉三段**。只停 Thinker，Talker 和 Code2Wav 还会继续；
- **清空没播的声音**。包括服务端的发送队列和客户端的缓冲。漏了后者，用户已经插话，手机还在念；
- **报告播到哪里**。只有客户端知道真正播了多少，服务端只知道发了多少；
- **截断历史**。只留用户听到的部分。

### 3. 历史里留下哪些字

![打断以后历史里留下的部分](/img/in-post/omni-modality-serving-stages-and-streaming-barge-in.svg)

如果把 Thinker 写的整句都放进历史，模型会以为自己已经说过「适合出门」。用户接着问「那我能出门吗」，它可能回答「刚才说过了」。

客户端报的是毫秒，历史里存的是 token，要换算。vLLM-Omni 支持按每个 token 的平均时长来估：

$$
n_\text{keep} = \left\lfloor \frac{\max(0,\ t_\text{played} - 160)}{383} \right\rfloor
$$

383 毫秒是官方示例里平均一个 token 念多久，换了音色、语速或语言要重新测；160 毫秒是留的余量。用户听到 1850 毫秒：(1850 − 160) ÷ 383 ≈ 4.4，向下取整，留 4 个 token。

向下取整是有意的。少留一个字，模型最多重复说一遍；多留一个字，模型会以为用户知道了其实不知道的事。

这个换算默认是关的，要给出校准值 `history_ms_per_token` 才用。不开的时候更保守：没有播完的回答，在历史里留空。

### 4. 历史越来越长

实时对话的历史比文字聊天长得快。声音 token 多，一次通话又可能有几十轮。`history_policy` 决定留多少，默认是 `full_history`，全部保留，超过上限就拒绝新的请求。

所以长时间通话的服务要自己定策略：只留最近几轮，或把前面的压缩成摘要。还要打开 Thinker 的前缀缓存，每一轮只算新增的部分（[《KV Cache：LLM Serving 的第一号内存问题》](/kv-cache-memory-core.html)）。截断会改变历史的末尾，被截断的那条回答及以后要重算，它前面的缓存还能用。

## 十、引擎支持与指标

### 1. 两个引擎覆盖的范围

| | vLLM-Omni v0.34.0 | SGLang v1.0.1 |
|---|---|---|
| 语音对话（Thinker-Talker） | 支持，Qwen3-Omni、MiniCPM-o 4.5 等 | 主仓库没有，语音在独立项目 `sglang-omni` |
| 语音合成 | 支持，Qwen3-TTS、CosyVoice 3 等 | 在 `sglang-omni`，如 FishAudio S2 Pro |
| 先推理再画图 | GLM-Image、BAGEL、HunyuanImage-3 | GLM-Image、HunyuanImage-3 |
| 音视频联合生成 | MiniMax-H3、LTX-2 系列 | MiniMax-H3、LTX-2.5、MOVA 等 |
| 多段的组织 | 每段一个引擎，Orchestrator 路由 | 一条扩散 pipeline；AR 段可以交给另一个 SGLang 服务 |
| 分块交接 | `async_chunk` | 主仓库的扩散部分没有 |
| 全双工 | `/v1/realtime?duplex=1` | 主仓库没有 |

Table: 两个引擎对全模态模型的支持

选择时先看模型：

- 有语音对话、语音合成，或者要全双工，用 vLLM-Omni；
- 只有图像、视频，两个都可以，按单段的速度和你已经在用的引擎选；
- AR 段想和已有的 LLM 服务共用一套运维，SGLang 的 `--srt-encoder-url` 更直接。

### 2. 上线看哪些指标

| 指标 | 含义 | 为什么要看 |
|---|---|---|
| TTFT | 第一个文本 token 的时间 | Thinker 是不是在排队 |
| TPOT | 之后每个文本 token 的时间 | Thinker 的批是不是太大 |
| TTFP | 第一包声音的时间 | 用户感觉到的快慢 |
| RTF | 生成时间 ÷ 声音时长 | 会不会断，要明显小于 1 |
| E2EL | 总时间 | 离线任务的吞吐、图像和视频 |
| 每段的队列长度 | 各段前面等着多少 | 瓶颈在哪一段 |

Table: 全模态服务的指标

只看平均值会漏掉断音。平均 RTF 0.41，某几块还是可能晚到。应该直接统计每一块声音到达时，前面的是不是已经播完，这个比例才对应用户听到的卡顿。

压测时，要用真实的输出长度，还要按真实比例混合只要文字和要声音的请求。只要文字的请求不占后两段，混合比例不同，瓶颈就在不同的段。

## 十一、本文小结

| 问题 | 答案 | 关键数字 |
|---|---|---|
| 一个请求经过几个模型 | 按计算方式分三类：自回归、扩散、一次前向 | Qwen3-Omni 三段：30B、3B、约 200M |
| 怎样连起来 | 模型结构写在代码里，部署写在 YAML 里，Orchestrator 路由 | 默认 2 张 H100 |
| 中间传什么 | token、声音编码、隐状态都很小，KV 最大 | 8 KB / token；BAGEL 的 KV 57 KB / token |
| 怎样早出声 | 分块交接，三段同时跑 | 第一声 6.46 → 0.52 s，总时间只少 6% |
| 怎样不断 | 第一块能播的时间不短于第二块的生成时间 | 16 ms 一帧要 5 帧，33 ms 要 11 帧；或逐块加大 |
| 配几张卡 | 按各段耗时，让能合批的合批 | GLM-Image：59 → 68（1:1）→ 38 卡秒（1:9） |
| 同一份权重拆不拆 | 流量大才拆，否则共享权重、串行 | 拆开要两份权重 |
| 音视频联合 | 一条序列一起去噪，只能拆出编码 | 音频占序列约 1% |
| 打断 | 三段都停、清缓冲、报播放位置、截断历史 | 1850 ms 留 4 个 token |

Table: 本文小结

**落地顺序**：

1. 先用官方的部署文件跑通，确认每段在哪张卡、占多少显存；
2. 分开测每段的时间，找到最慢的一段；
3. 自回归的段先把合批开大，再考虑加卡；
4. 有人在等的对话用分块交接，离线任务用整段；
5. 测出每帧的生成时间，按它定第一块的大小，或配逐块加大；
6. 某一段成了瓶颈，只给它加副本；
7. 做实时对话，先把打断的四件事做对，再优化延迟；
8. 监控每段的队列长度和声音晚到的比例。

到这里，单个请求的加速、整个服务的组织、多个模型的串联都讲过了，中间多次提到 SGLang、vLLM-Omni 和 xDiT 的不同做法。下一篇把三个引擎放在一起，看各自的代码怎样组织、各支持什么、怎样选：[《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html)。

## 十二、自测

1. 用一个调度器、一条队列同时管 Thinker 和 DiT，会出什么问题？

   <details markdown="1">
   <summary>答案</summary>
   Thinker 一步约 9 毫秒，DiT 一步可能几百毫秒。排在一条队列里，每个文本 token 都要等去噪走完一步，对话变得很慢。两者合批的规则也不同：Thinker 随时可以加入新请求，DiT 要形状相同；Thinker 要管不断增长的 KV cache，DiT 的 latent 大小不变。所以每段用自己的引擎和队列。详见[第二章](#二一个请求要经过几个模型)。
   </details>

2. Thinker 有 30B，Talker 只有 3B，为什么时间主要花在 Talker 上？

   <details markdown="1">
   <summary>答案</summary>
   步数不同。100 个文本 token，Thinker 走 100 步，约 0.87 秒。每个文本 token 约对应 3.4 帧声音，Talker 要走 343 步，每步约 16 毫秒（包括补齐其余 15 个码），约 5.5 秒。详见[第五章](#五边产边传语音对话)。
   </details>

3. 分块交接让第一声早了 92%，总时间为什么只少 6%？

   <details markdown="1">
   <summary>答案</summary>
   它没有减少计算，只是让三段重叠。总时间由最慢的 Talker 决定，它要走的 343 步一步没少。省下的主要是等 Thinker 写完的那 0.87 秒，又被重复计算和多次交接抵掉一部分。详见[第五章](#五边产边传语音对话)。
   </details>

4. 换了一张慢一倍的卡，每帧 40 毫秒，每块 25 帧。第一块至少要几帧？第一声大约多久？

   <details markdown="1">
   <summary>答案</summary>
   $$n_1 \ge 25 \times 40 / 80 = 12.5$$，至少 13 帧，攒够它要 13 × 40 = 520 毫秒，再加上 Thinker 的第一个 token 和 Code2Wav 的时间。想更早，用逐块加大：第一块 4 帧只要 160 毫秒，能播 320 毫秒；第二块 4 帧 160 毫秒就到，不会断。详见[第五章](#3-第一块攒几帧)。
   </details>

5. GLM-Image 拆成两张卡，每个请求的卡秒从 59 涨到 68。为什么拆开反而更贵？怎样才能省？

   <details markdown="1">
   <summary>答案</summary>
   两段各一张卡，吞吐由较慢的 DiT 决定，34 秒出一个；AR 那张卡每 34 秒闲 9 秒，也算在成本里。AR 段是自回归，合批效果好，一次收 8 个（假设 30 秒），配 9 张 DiT，就降到 38 卡秒。详见[第六章](#六各段配几张卡)。
   </details>

6. BAGEL 的 DiT 需要 Thinker 的 KV cache。能不能只传文字，让 DiT 那边自己算？

   <details markdown="1">
   <summary>答案</summary>
   能，但要重算一遍前文。KV 每个 token 约 57 KB，500 个 token 28.7 MB，走 25 GB/s 的网卡约 1.1 毫秒，直接传更划算。GLM-Image 则只传 token id，因为它的 DiT 是独立训练成读 token 的，不需要 AR 段的 KV。详见[第七章](#七先推理再画图)。
   </details>

7. 音频只占序列的 1%，能不能把音频拿出来，放到一张便宜的卡上单独去噪？

   <details markdown="1">
   <summary>答案</summary>
   不能。音频 token 每一层都要和视频 token 互相看，分开放就要每层传一次。它本来只加约 1% 的计算，拿出来也省不了什么。能拆出去的是只算一次的编码。详见[第八章](#八音视频联合生成)。
   </details>

8. 用户打断以后，服务端按「已经发出多少声音」来截断历史，会有什么问题？

   <details markdown="1">
   <summary>答案</summary>
   发出的比播出的多。生成比播放快四五倍，发出去的声音很多还在客户端的缓冲里，用户没有听到。按发出的算，历史里会多出用户没听过的话，模型以为自己说过了。要由客户端报告播到第几毫秒，再换算成 token，并且向下取整。详见[第九章](#九实时与全双工对话)。
   </details>

[^q0]: 三段同时跑，做一块交一块。整段交接时，Talker 等 Thinker 写完，Code2Wav 等 Talker 写完，第一声在 6.46 秒；分块交接是 0.52 秒，总时间只从 6.58 秒降到 6.18 秒。不断的条件是第一块能播的时间不短于第二块的生成时间：每帧 16 毫秒、每块 25 帧时，第一块至少 5 帧；十个请求同时、每帧 33 毫秒时，至少 11 帧。也可以逐块加大（4、4、8、16、25），第一声仍只等 4 帧。详见[第五章](#五边产边传语音对话)。

[^q1]: 不是一比一。各一张卡，吞吐由 34 秒的去噪决定，每个请求 68 卡秒，比一张卡先后跑两段的 59 卡秒还贵。推理段是自回归模型，合批效果好；假设 8 个一批要 30 秒，一张卡就能喂饱 9 张去噪的卡，每个请求 38 卡秒。具体比例要用自己测的合批时间算。详见[第六章](#六各段配几张卡)。

[^q2]: 只留用户听到的。生成比播放快得多，用户听到第 1.85 秒时，整句话已经写完，声音也生成了 3 秒多。客户端报告播到 1850 毫秒，按每个 token 383 毫秒换算，(1850 − 160) ÷ 383 向下取整，留 4 个 token。留多了，模型会以为自己说过用户没听到的话。同时要停掉三段、清空两边没播的声音。详见[第九章](#九实时与全双工对话)。
