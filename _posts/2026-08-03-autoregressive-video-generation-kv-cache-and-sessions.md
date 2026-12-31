---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（08）：自回归视频——一段一段生成，KV cache 与会话"
subtitle: "Autoregressive Video Generation: Chunks, KV Cache and Sessions"
tags: [Video Generation, Autoregressive, KV Cache, Self-Forcing, World Model, Real-time, Inference, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-08-03
---

> **更新 @2026-12-30**：本文引用的是 diffusers v0.44.0（2026-12-29 发布）、SGLang v1.0.1（2026-12-22 发布）、vLLM-Omni v0.34.0（2026-11-21 发布）、xDiT 0.8.0（2026-11-13 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

到目前为止，视频模型都是一个样子：整段视频的 token 放在一起，反复去噪几十步，最后一次交出全部画面。[《少步模型》](/few-step-diffusion-models-after-distillation.html)把几十步变成几步，但第一帧仍然要等整段算完才能看到，视频多长也要事先定好。直播、游戏、可以走动的虚拟世界都等不了：画面要边算边放，用户随时会按方向键。

**自回归视频**换了一种生成顺序：把视频切成小段，一段一段地生成，每段只看前面已经生成的内容。这样，[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)里说扩散模型没有的 **KV cache** 就回来了，服务也从「交一个任务、等一个结果」变成了一直连着的会话。

本篇要回答的核心问题是：

> **用 Self-Forcing（Wan2.1-1.3B 底座）生成 5 秒 480p 视频：算量是原来双向模型的百分之几？[^q0] KV cache 有多大，视频一直生成下去怎么办？[^q1] 一张 H100 能同时服务几个实时用户？[^q2]**

## 一、总览

本篇先看双向模型为什么做不到边算边放，再看怎样改成一段一段生成。改完之后，把一段的计算走一遍，会发现每段都要留下 K / V 给后面用，于是要管 KV cache。KV cache 跟着用户走，服务就变成了会话。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：双向模型做不到边算边放，改成一段一段生成；走一遍一段的计算，管好 KV cache，再把它放进会话服务
flowchart TB
    subgraph GM["模型怎样变（第二、三章）"]
        direction TB
        C2["<b>双向为什么不能边算边放（第二章）</b><br/>• 每帧都要看后面的帧<br/>• 首帧 103 秒，对 0.69 秒"]
        C3["<b>改成一段一段生成（第三章）</b><br/>• 块因果掩码：段内双向，段间只看前面<br/>• 误差会一段段累积，要在训练时解决<br/>• 几个代表模型"]
        C2 -->|"去掉「看未来」"| C3
    end
    subgraph GK["推理怎样算（第四、五章）"]
        direction TB
        C4["<b>一段的计算（第四章）</b><br/>• 4 次去噪 + 1 次写缓存<br/>• 总算量是双向的 3.5%"]
        C5["<b>管好 KV cache（第五章）</b><br/>• 一段 0.86 GB，窗口 6 GB<br/>• 滚动窗口、固定开头几帧、量化"]
        C4 -->|"每段都留下 K / V"| C5
    end
    C6["<b>从任务变成会话（第六章）</b><br/>• 一个会话里有哪些状态<br/>• 一张卡能带几个会话<br/>• 按键多久生效，LLM serving 的哪些做法用得上"]
    C7["<b>引擎里的支持（第七章）</b><br/>• 四个引擎的对照<br/>• 一次实时会话的消息"]
    C3 -->|"前面的段不再变，可以缓存"| C4
    C5 -->|"KV 跟着用户，跨请求保留"| C6
    C6 -->|"落到接口和参数"| C7
    classDef gm fill:#e3f2fd,stroke:#1565c0;
    classDef gk fill:#e8f5e9,stroke:#2e7d32;
    classDef other fill:#fff3e0,stroke:#ef6c00;
    class C2,C3 gm;
    class C4,C5 gk;
    class C6,C7 other;
```

**说明**：

- **双向为什么不能边算边放**：第 1 帧的计算要用到最后一帧（[第二章](#二双向模型为什么不能边算边放)）。
- **一段一段生成**：段内仍然互相看，段与段之间只看前面（[第三章](#三改成一段一段生成)）。
- **一段的计算**：每段 5 次前向，最后一次只为了写缓存；核心问题第一问的答案在这里（[第四章](#四一段的计算)）。
- **KV cache**：核心问题第二问的答案在这里（[第五章](#五管好-kv-cache)）。
- **会话**：先到顶的是算力，不是显存；核心问题第三问的答案在这里（[第六章](#六从任务变成会话)）。
- **引擎**：SGLang 有正式的实时接口，vLLM-Omni 仍是实验性质（[第七章](#七引擎里的支持)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 双向模型为什么不能边算边放 | 首帧时间、时长固定、成本随时长平方增长 |
| 三 | 改成一段一段生成 | 块因果掩码<br/>误差累积与 Self-Forcing<br/>代表模型 |
| 四 | 一段的计算 | 5 次前向<br/>逐段的 FLOPs |
| 五 | 管好 KV cache | 多大<br/>滚动窗口<br/>固定开头几帧<br/>量化 |
| 六 | 从任务变成会话 | 会话里的状态<br/>一张卡几个会话<br/>控制信号的延迟<br/>和 LLM serving 对照 |
| 七 | 引擎里的支持 | 四个引擎<br/>实时接口的消息 |
| 八 | 本文小结 | 规则、数字、落地顺序 |
| 九 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、双向模型为什么不能边算边放

Wan、HunyuanVideo 的 attention 是**双向**的：每个 token 都能看整段视频的所有 token，包括后面的帧。这样前后连贯，但有三个限制：

- **第一帧要等到最后**。第 1 帧的每一步去噪都要用到第 81 帧的当前状态，21 个 latent 帧只能一起走完全部步数。
- **时长要事先定好**。去噪开始时就要摆好全部 token，中途不能加长。
- **成本随时长平方增长**。时长翻倍，token 翻倍，attention 的计算变成 4 倍。

拿同样 1.3B 的模型比一比：

![双向与自回归的首帧时间](/img/in-post/autoregressive-video-generation-kv-cache-and-sessions-first-frame.svg)

（Self-Forcing 论文 Table 1，832×480、5 秒、单张 H100。）

双向的 Wan2.1-1.3B 要 103 秒。自回归版本 0.69 秒就能开始播放，之后每秒生成 17 帧，比播放速度 16 帧略快，画面就不会断。

这里有两项改动：**步数从 50 减到 4**，这是上一篇的蒸馏；**生成顺序从整段改成分段**，这是本篇的内容。只减步数，第一帧仍要等整段算完。

## 三、改成一段一段生成

### 1. 块因果掩码

把 21 个 latent 帧切成 7 段，每段 3 帧，叫一个 **chunk**。规定每个 chunk 只能看自己和前面的 chunk：

![双向、块因果与逐 token 因果的可见范围](/img/in-post/autoregressive-video-generation-kv-cache-and-sessions-mask.svg)

**说明**：

- **左图，双向**：全是蓝色，每个 token 都要在这次前向里现算。
- **中图，块因果**：对角线上的蓝色方块，是 chunk 自己内部，仍然互相都能看，因为同一帧左右两边的像素需要互相参照。下方的绿色是前面的 chunk，它们已经生成完，不会再变，K / V 可以存起来直接读。
- **右图，LLM**：道理相同，只是一次只生成一个 token。

所以**有没有 KV cache，取决于前面的内容会不会再变**。双向模型里所有帧每一步都在变，没有东西可存；分段之后，前面的段定下来了，就可以存。

切多大是个取舍。chunk 越小，第一帧出来越快，但每次前向能并行的 token 越少。Self-Forcing 测了两种：每段 3 帧，首帧 0.69 s、每秒 17.0 帧；每段 1 帧，首帧 0.45 s、每秒只有 8.9 帧。

### 2. 误差会一段段累积

改掩码容易，难的是质量。问题出在训练和推理时，模型看到的前文不一样：

![误差累积](/img/in-post/autoregressive-video-generation-kv-cache-and-sessions-error.svg)

**说明**：

- **训练时**，前文是真实视频。每段偏 3%，下一段又从真实画面开始，误差没有机会累积。
- **推理时**，前文是模型自己刚生成的。偏差传给下一段，7 段之后已经偏了 23%。实际看到的现象是画面越来越饱和、越来越锐利，最后变形。

这叫**暴露偏差**（exposure bias），LLM 也有，视频上严重得多。**Self-Forcing** 的办法很直接：训练时就按推理的方式来，让模型用自己生成的前文继续往下生成，再对整段视频打分。模型在训练中见过自己的误差，就学会了纠正。

它没有彻底解决。论文承认，视频比训练时见过的长很多时，质量仍会下降。几分钟长的视频怎样保持稳定，仍是研究问题。

### 3. 代表模型

| 模型 | 时间 | 底座 | 要点 |
|---|---|---|---|
| CausVid | 2024.12 | 类似 CogVideoX 的内部模型 | 第一个把双向教师蒸馏成 4 步因果学生<br/>352×640，首帧 1.3 s，9.4 fps |
| Self-Forcing | 2025.06 | Wan2.1-1.3B | 训练时用自己生成的前文<br/>480p，首帧 0.69 s，17 fps |
| Causal Forcing | 2026.02 | Wan2.1-1.3B | 先把教师也改成因果的，再蒸馏<br/>速度相同，论文报告运动幅度比 Self-Forcing 高 19.3% |
| LongLive 2.0 | 2026.05 | Wan2.2-TI2V-5B | 每段 8 帧，中途换 prompt，适合多镜头长视频 |
| LingBot World 2.0 | 2026 | 14B | 世界模型：每段接收镜头控制，SGLang 推荐用 8 张卡 |

Table: 自回归视频的代表模型

它们都用 4 步，去噪循环就是[《少步模型》](/few-step-diffusion-models-after-distillation.html)里的「猜终点、再加噪」。后面以 Self-Forcing 为例：公开的数据最全，1.3B 的数字也好算。

## 四、一段的计算

### 1. 5 次前向：4 次去噪，1 次写缓存

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200, "padding": 12}}}%%
%% 图：一个 chunk 的前向：3 个 latent 帧的 token 走 4 步，attention 看前面 chunk 的 KV cache，算完用 clean chunk 再写一遍缓存，同时解码播放
flowchart LR
    KV["<b>KV cache</b><br/>chunk 1 … k−1 的 K / V<br/>（每层、每 head）"] --> ATT
    subgraph CHUNK["第 k 个 chunk（3 个 latent 帧 = 4,680 token）× 4 步"]
        direction TB
        IN["噪声 chunk + 条件"] --> ATT["<b>attention</b><br/>• Q = 本 chunk<br/>• K/V = 本 chunk ∪ 缓存"] --> OUT["去噪 4 步 → clean chunk"]
    end
    OUT -- "clean chunk 再算一次 K/V，覆盖本 chunk 的槽位" --> KV
    OUT --> VAE["<b>3D VAE 因果解码</b><br/>→ 12 帧像素，立即输出"]
    KV -. "滑动窗口：只留最近 W 个 latent 帧，新 chunk 第 1 步时丢弃最老的" .-> KV

    classDef kv fill:#eef6ff,stroke:#5b8fd6,stroke-width:2px,color:#222
    class KV kv
```

一个 chunk 有 $$3 \times 1560 = 4680$$ 个 token（480p 一帧 $$30 \times 52 = 1560$$）。它走 4 步去噪，每步的 Q 来自自己，K / V 来自自己和前面的 chunk。

4 步走完得到干净的 latent，可以送去解码了，但还差一件事：**后面的 chunk 要读它的 K / V，而现在缓存里的是带噪的版本**。所以要拿干净的 latent 再跑一次前向，把 K / V 覆盖掉：

![一个 chunk 的 5 次前向](/img/in-post/autoregressive-video-generation-kv-cache-and-sessions-five-passes.svg)

SGLang 里就是这两步：

```python title="CausalDMDDenoisingStage._denoise_and_update_causal_block（SGLang v1.0.1，节选）"
# 4 步去噪，每步把本 chunk 的 K / V 写进同一组槽位
current_latents, attn_metadata = self._denoise_causal_dmd_chunk(
    batch, server_args, chunk_latents=chunk_latents, timesteps=timesteps,
    kv_cache=kv_cache, current_start_tokens=current_start_tokens, ...)
# 用干净的 latent、timestep = context_noise（默认 0）再跑一次，只为更新 KV
self._update_causal_context_cache(
    batch, server_args, context_input=prepare_context_input(current_latents),
    kv_cache=kv_cache, current_start_tokens=current_start_tokens, ...)
```

两次调用的 `current_start_tokens` 相同，所以写的是同一个位置。

VAE 的解码也要能分段。Wan 的 3D VAE 在时间上是因果的，解码第 k 段只需要前面几帧的特征，可以接着上一段往下解。第 1 段出 9 帧画面，因为第一个 latent 帧只对应 1 帧像素；之后每段 12 帧。

### 2. 逐段的 FLOPs

一次前向 = 线性层 $$2 P_\text{tok} N_q$$ + attention $$4 L N_q N_{kv} d$$。$$N_q$$ 固定是 4680，$$N_{kv}$$ 是能看到的 token 总数，随着段数增加（$$P_\text{tok}$$ 取 1.2B，$$L = 30$$，$$d = 1536$$）：

| 第几段 | $$N_{kv}$$ | 线性层 | attention | 一次前向 | 5 次前向 |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,680 | 11.2 T | 4.0 T | 15.3 T | 77 T |
| 2 | 9,360 | 11.2 T | 8.1 T | 19.3 T | 97 T |
| 4 | 18,720 | 11.2 T | 16.1 T | 27.4 T | 137 T |
| 7 | 32,760 | 11.2 T | 28.3 T | 39.5 T | 198 T |
| 7 段合计 | | | | | **958 T** |

Table: Self-Forcing 480p 每段的 FLOPs

双向模型一次前向有 32,760 个 token，线性层 79 T，attention 198 T，共 276 T；50 步加 CFG 是 100 次，合计 27.6 P。自回归是 0.96 P，**只有双向的 3.5%**。拆开看：

- 前向次数从 100 次降到「每个 token 5 次」，是 1/20；
- 块因果让每个 token 平均只看一半多一点的内容，attention 又省了 43%。

更重要的是后续成本。窗口满了以后，每多生成一段都是 198 T，**时长翻倍，成本也只翻倍**；双向模型的 attention 会变成 4 倍。

用 198 T 除以每段 0.706 s，再除以 H100 的 989 T，得到 MFU 约 28%，低于[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)里 45% 的水平：每次前向的 token 少了，0.706 s 里还包括 VAE 解码。

## 五、管好 KV cache

### 1. 一个会话要多少显存

一个 token 在每层留下 K 和 V 各 $$d$$ 个数，bf16 占 2 字节：

$$
2 \times 1536 \times 2\ \text{字节} \times 30\ \text{层} = 184\ \text{KB}
$$

| | token 数 | KV |
|---|---:|---:|
| 一个 latent 帧（480p） | 1,560 | 287 MB |
| 一个 chunk（3 帧） | 4,680 | **0.86 GB** |
| 窗口 21 帧（约 5 秒） | 32,760 | **6.0 GB** |
| 同样的窗口，720p | 75,600 | 14 GB |
| 同样的窗口，480p，14B 底座（$$d = 5120$$，40 层） | 32,760 | 27 GB |

Table: 自回归视频的 KV 字节数

对比 Llama-3-8B：每个 token 128 KB。1.3B 的视频模型比 8B 的 LLM 还大，因为 Llama 用 GQA 让 4 个 head 共用一份 K / V，视频模型没有。Wan 训练时是双向的，推理没有 KV cache，当初没有理由去省它。

更麻烦的是数量：LLM 的一次回答是几百到几千个 token，视频 5 秒就是三万多个。

### 2. 滚动窗口：满了就丢最老的

视频一直往下生成，KV 不能一直涨。Self-Forcing 只保留最近 21 个 latent 帧：生成第 8 段之前，把第 1 段的 K / V 丢掉。下面的动画把窗口缩小到 3 段，逐步演示写入、覆盖、丢弃：

{% include anim.html name="autoregressive-video-generation-kv-cache-and-sessions-rolling-kv-steps" title="滚动 KV cache 逐段写入、原地覆盖与丢弃的逐步演示（缩小为窗口 3 个 chunk、生成 5 个 chunk）" %}

SGLang 的实现是一块固定大小的张量。放不下时，把后面几段整体往前挪，空出末尾：

```python title="CausalSelfAttentionKVCache.update_and_get_attention_kv（SGLang v1.0.1，节选）"
if local_end_index_prev + appended_tokens > kv_cache_size:
    num_evicted_tokens = local_end_index_prev + appended_tokens - kv_cache_size
    num_rolled_tokens = max(0, local_end_index_prev - num_evicted_tokens - sink_tokens)
    # [sink | 要丢的 | 要留的] → [sink | 要留的 | 空位]
    src = sink_tokens + num_evicted_tokens          # 原代码直接写在下标里
    self.k[:, sink_tokens : sink_tokens + num_rolled_tokens] = \
        self.k[:, src : src + num_rolled_tokens].clone()
```

6 段约 5 GB，在显存内部搬动只要几毫秒，对 0.7 秒一段来说可以忽略。

**为什么不重算？** 早期做法是窗口一移动，就把窗口里的帧重新过一遍网络，重建 K / V。Self-Forcing 测过：生成 10 秒视频，重算只有 4.6 fps，滚动能到 16.1 fps。

**直接滚动会闪**。视频的第一个 latent 帧比较特殊，它只编码一张图，没有做时间压缩，数值分布和其他帧不同。模型训练时每次都看得到它，滚动之后它被丢掉，画面就开始闪烁。解决办法仍在训练里：训练最后一段时，故意不让它看第一段。所以**不是任何一个因果模型都能直接开滚动窗口**，要看它训练时有没有这样处理。

### 3. 固定开头几帧

窗口之外的内容，模型就看不到了。镜头转一圈回来，原来的房间可能变了样。一个便宜的补救是**永远保留开头几帧**，让后面的画面始终有一个参照。这几帧叫 attention sink，做法来自长文本 LLM。

上面代码里的 `sink_tokens` 就是它：滚动时只丢 sink 后面的部分。各模型的默认值不同：

| SGLang v1.0.1 的配置 | 窗口 | sink |
|---|---:|---:|
| Wan 因果模型 | 21 帧 | 0 |
| LingBot World | 45 帧 | 3 帧 |

Table: 滚动窗口与 sink 的默认值

实时请求可以用 `realtime_causal_kv_cache_num_frames` 和 `realtime_causal_sink_size` 改。窗口越大，记得越久，显存和每段的计算都跟着涨。

### 4. 量化旧的段

LingBot World 是 14B、45 帧的窗口，480p 下 KV 有 $$45 \times 1560 \times 819\ \text{KB} = 57$$ GB，比模型权重还大。8 张卡分摊后，每张仍要 7 GB。

SGLang 可以把旧的段压成 INT4 或 INT2（`--kv-cache-quant int4`），按新旧区别对待：

- **当前段**每步都要重写，保持 BF16；
- **最近完成的 1 段**对画面影响最大，也保持 BF16（`--kv-cache-quant-keep-recent`，默认 1）；
- **更早的段**不会再变，压缩一次，之后只读。

| | KV 显存 | 每段延迟 |
|---|---:|---:|
| BF16 | 100% | 基准 |
| INT4 | 约 47% | 约 +18% |
| INT2 | 约 37% | 误差更大 |

Table: LingBot World 24 帧窗口的 KV 量化实测（SGLang 文档）

没有压到 25%，因为当前段和最近一段仍是 BF16，还要存码本。延迟增加，是因为每层算 attention 之前要把旧的段解压出来。这个功能目前只支持 LingBot World，而且是有损的。

LLM 上的 KV 量化原理相同，见[《KV cache 压缩》](/kv-cache-compression-quantization-eviction-and-sparse-attention.html)。

## 六、从任务变成会话

### 1. 一个会话里有哪些状态

以前的请求互不相干，算完就可以忘掉。现在用户一直连着，下一段要用到上一段的 KV。一个会话要记住这些东西（Self-Forcing，480p）：

| 状态 | 大小 | 放在哪 | 会话换卡时 |
|---|---:|---|---|
| 已生成段的 K / V | **6.0 GB**（窗口满时） | GPU | **必须带走**，这是会话的全部记忆 |
| 当前段的 latent | 很小 | GPU | 在两段之间换卡，就不用带 |
| VAE 解码的历史特征 | 几百 MB | GPU | 带走，否则接缝处会跳一下 |
| prompt 的 embedding 与 cross-attention 的 K / V | 约 100 MB | GPU | 带走，或者重算（几十毫秒） |
| 还没处理的控制信号 | 几字节 | CPU | 带走 |
| 生成到第几帧 | 几个整数 | CPU | 带走 |
| 已经发出的画面 | — | 客户端 | 不用管 |
| 滑出窗口的 K / V | — | 已丢弃 | 找不回来 |

Table: 一个自回归视频会话的状态

模型权重（1.3B，约 2.6 GiB）由所有会话共用，不在此列。

### 2. 一张卡能带几个会话

先看显存：80 GB 的卡，去掉权重和激活，能放下 10 份 6 GB 的 KV。再看算力：每段 12 帧，按 16 fps 播放是 0.75 秒，生成要 0.706 秒。

![一张卡能服务几个实时会话](/img/in-post/autoregressive-video-generation-kv-cache-and-sessions-sessions.svg)

**一个实时用户就占掉了 94% 的算力**。这和 LLM 正好相反：LLM 的 decode 用不满算力，一张卡可以同时服务几十个用户，先到顶的是 KV 显存；实时视频先到顶的是算力。

SGLang v1.0.1 就是这样设计的：**一个服务进程同时只接受一个实时会话**，第二个用户等 1 秒等不到就被断开（WebSocket 关闭码 1008）。要服务更多用户，只能加卡，或者等模型和硬件更快。

显存富余仍有用处：用户暂停时，KV 可以留在卡上，把算力让给别人，回来时接着生成。vLLM-Omni 的实验性实现就支持多个会话的 KV 同时留在卡上，满了就丢掉最久没用的。

> [!NOTE] Java 经验参照：把会话放进 Redis
>
> 后端遇到有状态的服务，标准做法是把 session 放进 Redis：任何一台实例都能接手，扩容、发布、故障转移都不受影响。
>
> 这里做不到。session 是 6 GB 的 K / V，必须在显存里才能用。每段都搬出去再搬回来，单程约 0.24 秒，一来一回 0.48 秒，而生成一段才 0.7 秒。所以一个会话落在哪张卡上，就一直留在哪张卡上。滚动发布时没法「等老实例处理完」，因为会话可能持续几十分钟；卡坏了，这段视频的记忆就丢了，只能从头开始。

### 3. 按下方向键，多久生效

一个 chunk 开始生成之后，条件就定了。控制信号只能从下一个 chunk 起作用：

![控制信号的生效延迟](/img/in-post/autoregressive-video-generation-kv-cache-and-sessions-control.svg)

所以延迟在 0.7 到 1.4 秒之间，还没有算网络和播放缓冲。想更跟手，只有两条路：把 chunk 切小，或者算得更快（更多的卡、更少的步）。**17 fps 说明画面不卡，不说明操作跟手**，这两个指标要分开看。

### 4. LLM serving 的哪些做法用得上

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)里，LLM serving 的机制在扩散模型上大半用不上。自回归视频要重新看一遍：

| 机制 | 双向扩散 | 自回归视频 |
|---|---|---|
| KV cache | 没有 | 有，以 chunk 为单位 |
| prefill 与 decode | 不分 | 有对应：把首帧图片、已有的视频写进 KV 是 prefill，逐段生成是 decode |
| 流式输出 | 没有 | 有，每段 12 帧 |
| 连续批处理 | 没有意义 | 原理上可以把几个会话的当前段拼成一批，但一个会话就填满了卡，目前的引擎都不做 |
| 抢占 | 在步之间 | 在段之间，要保留或搬走 KV |
| 请求多久结束 | 开始前就知道 | 不知道，用户说了算 |
| 粘性路由 | 不需要 | **必须**，同一个会话只能去同一张卡 |

Table: LLM serving 的机制在两种视频生成上的对照

最后两行对调度影响最大。双向模型的时长可以提前算出来，适合排队；会话什么时候结束没人知道，只能按「同时在线多少人」来准备卡。普通请求的排队与调度见[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)。

## 七、引擎里的支持

### 1. 四个引擎

SGLang 把两种用法分得很清楚：**因果模型不等于实时会话**。有的只是用分段的方式算完一个长视频，请求结束就释放；有的才是一直连着。

| | SGLang v1.0.1 | vLLM-Omni v0.34.0 | xDiT 0.8.0 | diffusers v0.44.0 |
|---|---|---|---|---|
| 一次请求内分段生成 | LongLive 2.0、SANA-WM 流式版 | LingBot World、DreamZero | `pipeline_causal_wan.py` | AnyFlow（FAR）、Helios、SkyReels-V2 |
| 实时会话 | LingBot World、SANA-WM、HY-Nomas、Cosmos-Dreams<br/>WebSocket 接口 | `experimental/ar_diffusion`，实验性质，没有公开的网络接口 | — | — |
| KV 的管理 | 固定大小的张量，滚动 + sink | 复用 vLLM 的分页 KV | 固定窗口 + sink，默认都关 | 各 pipeline 自己实现 |
| KV 量化 | INT4 / INT2，仅 LingBot World | — | — | — |
| 每个进程的会话数 | 1 个 | KV 可留多个，一次只算一个 | — | — |

Table: 自回归视频在四个引擎里的支持

vLLM-Omni 的设计文档还写明，这类服务目前**只能有一个副本**：多副本要求按会话粘性路由，随机或轮询分发会把请求送到没有 KV 的机器上，结果就是错的。

### 2. 一次实时会话的消息

SGLang 的接口是 WebSocket，地址 `/v1/realtime_video/generate`，消息用 MessagePack 编码。连上后先发 `init`，之后随时可以发 `event`：

```python
import msgspec.msgpack, websocket

ws = websocket.create_connection("ws://127.0.0.1:30000/v1/realtime_video/generate")
ws.send_binary(msgspec.msgpack.encode({
    "type": "init",
    "prompt": "A quiet rainy London alley, stable camera motion.",
    "first_frame": open("reference.jpg", "rb").read(),   # 开场画面
    "size": "832x480", "fps": 25,
    "num_frames": 9,                                     # 每段多少帧，决定延迟
    "num_inference_steps": 4, "guidance_scale": 1,
}))
ws.send_binary(msgspec.msgpack.encode({                  # 按下 w：镜头前进
    "type": "event", "kind": "camera_actions", "event_id": 1,
    "payload": {"mode": "state", "transitions": [{"actions": ["w"], "client_ts_ms": 0}]},
}))
```

服务端持续发回 `frame_batch`（一段画面）和 `chunk_stats`（这一段的耗时）。返回的画面里带着已经生效的 `event_id`，用它就能量出上一节说的控制延迟。中途换场景，发一个 `kind` 为 `prompt` 的 event。

## 八、本文小结

| 项 | 规则 | 数字（Self-Forcing，480p，单张 H100） |
|---|---|---|
| 为什么要分段 | 双向模型的每一帧都依赖后面的帧 | 首帧 103 s → 0.69 s |
| 掩码 | 段内双向，段间只看前面 | 每段 3 个 latent 帧，4,680 token |
| 质量难点 | 用自己的输出当前文，误差累积 | 训练时就这样跑；超出训练长度仍会变差 |
| 一段的计算 | 4 次去噪 + 1 次用干净的 latent 写缓存 | 窗口满后每段 198 T |
| 总算量 | 随时长线性增长 | 5 秒 0.96 P，双向的 3.5% |
| KV cache | 每 token $$4 d L$$ 字节 | 184 KB；一段 0.86 GB，窗口 6 GB |
| 一直生成 | 滚动丢掉最老的段，可以固定开头几帧 | 滚动 16.1 fps，重算 4.6 fps |
| KV 量化 | 只压旧的段 | INT4：显存 47%，延迟 +18% |
| 一张卡几个会话 | 算力先到顶 | 1 个 |
| 控制延迟 | 从下一段生效 | 0.7–1.4 s |
| 路由 | 会话必须粘在一张卡上 | — |

Table: 自回归视频的规则与数字小结

**落地顺序**：

1. 先分清需求：只是要长视频，用「一次请求内分段生成」；要边看边控制，才用实时会话；
2. 选模型时看三件事：训练长度、是否支持滚动窗口、能接收哪些控制信号；
3. 量两个指标：每秒帧数要高于播放帧率，控制延迟要满足交互要求；
4. 按同时在线人数准备卡，一开始按一张卡（或一组卡）一个会话算；
5. 网关做会话粘性，准备好断线和故障后从头开始的处理；
6. 用真实时长的会话测质量，看画面有没有越来越饱和、主体有没有变形。

## 九、自测

1. 只把双向的 Wan 蒸馏到 4 步，不改掩码，能做到边算边放吗？

   <details markdown="1">
   <summary>答案</summary>
   不能。整段视频会算得更快，但第 1 帧仍要看到最后一帧，全部帧同时算完才有输出。边算边放需要块因果，让前面的段不依赖后面的段。详见[第二章](#二双向模型为什么不能边算边放)。
   </details>

2. 每段为什么要 5 次前向，不是 4 次？

   <details markdown="1">
   <summary>答案</summary>
   前 4 次去噪时，写进缓存的 K / V 来自带噪的输入。第 5 次用干净的 latent 再跑一遍，把它们覆盖掉，后面的段才能照着干净的画面生成。这次前向的输出不用。详见[第四章](#四一段的计算)。
   </details>

3. Self-Forcing 每个 token 的 KV 为什么比 Llama-3-8B 还大？

   <details markdown="1">
   <summary>答案</summary>
   $$2 \times 1536 \times 2 \times 30 = 184$$ KB，Llama-3-8B 是 128 KB。Llama 用 GQA，32 个 head 只存 8 份 K / V；Wan 没有用 GQA，因为它原本是双向模型，推理时没有 KV cache 要省。详见[第五章](#五管好-kv-cache)。
   </details>

4. 一个因果视频模型开了滚动窗口，前 5 秒正常，之后画面开始闪。最可能的原因是什么？

   <details markdown="1">
   <summary>答案</summary>
   第一个 latent 帧被丢出了窗口。它只编码一张图，分布和其他帧不同，模型训练时一直看得到它，没学过看不到它的情况。要用训练时处理过这种情况的模型，或者把开头几帧作为 sink 固定住。详见[第五章](#五管好-kv-cache)。
   </details>

5. 80 GB 的卡放得下 10 个会话的 KV，为什么只能服务 1 个实时用户？

   <details markdown="1">
   <summary>答案</summary>
   算力不够。每段 12 帧，播放要 0.75 s，生成要 0.706 s，一个用户就用掉 94%。显存富余只能用来保留暂停的会话。详见[第六章](#六从任务变成会话)。
   </details>

6. 监控显示 17 fps，用户却说「按了没反应」。看什么指标？

   <details markdown="1">
   <summary>答案</summary>
   看控制延迟：从收到 event 到带着这个 `event_id` 的画面发出去的时间。控制信号只能从下一段生效，要 0.7–1.4 秒，和帧率是两回事。缩短它要把 chunk 切小或算得更快。详见[第六章](#六从任务变成会话)。
   </details>

7. 把 LingBot World 的服务扩成 3 个副本，前面用轮询负载均衡，会怎样？

   <details markdown="1">
   <summary>答案</summary>
   同一个会话的下一段可能被送到没有它 KV 的副本，生成出错或者从头开始。必须按会话粘性路由。详见[第六章](#六从任务变成会话)、[第七章](#七引擎里的支持)。
   </details>

[^q0]: 约 3.5%。自回归每段 5 次前向，7 段合计 0.96 PFLOPs；双向 50 步加 CFG 共 100 次前向，27.6 PFLOPs。省的主要是步数和 CFG，块因果又让 attention 少算 43%。详见[第四章](#四一段的计算)。

[^q1]: 每个 token 184 KB，一段（4,680 token）0.86 GB，21 帧的窗口 6 GB。一直生成下去时，窗口满了就丢掉最老的一段，显存和每段的计算都不再增长；可以固定保留开头几帧作参照，也可以把旧的段压成 INT4。代价是窗口外的内容模型看不到了。详见[第五章](#五管好-kv-cache)。

[^q2]: 一个。显存放得下 10 份 KV，但生成一段 12 帧要 0.706 s，按 16 fps 播放只有 0.75 s，一个用户就占 94% 的算力。SGLang v1.0.1 也规定每个服务进程同时只接一个实时会话。详见[第六章](#六从任务变成会话)。
