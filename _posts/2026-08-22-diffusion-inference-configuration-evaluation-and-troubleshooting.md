---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（10）：配置、评测与排障——从一张卡的推导到一条伪影的排查"
subtitle: "Configuration, Evaluation and Troubleshooting for Diffusion Inference (with Series Summary)"
tags: [Diffusion, Inference, Benchmark, Evaluation, Troubleshooting, AI, AI-Infra]
catalog: true
updated: 2026-11-14
---

前面各篇给出了机制与它们在账上的位置。最后一篇把它们变成两件日常工作：**上线前**——给定模型、分辨率、步数、GPU 与 SLO，按什么顺序推出配置，怎样证明每一项优化的性能收益是真的、质量代价是可接受的；**上线后**——看什么指标，p99 抬升、图片出伪影、半夜 OOM 各先查什么。

扩散推理的评测有一个 LLM serving 没有的维度：**多数优化是有损的**（[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)的 FP8 / INT4 / 8-bit attention、[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)的跨步缓存、[《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)的稀疏 attention、[《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html)的少步），而"损了多少"没有困惑度那样的单一数字——要对基线图算 PSNR / LPIPS、要在 prompt 集上算 ImageReward / GenEval、要人看。所以配置推导的每一步都带着一个质量预算，评测方法是配置方法的一半。

本篇要回答的核心问题是：

> **一个 FLUX 服务上线后 p99 抬升 / 图片出现伪影 / 半夜 OOM，各先查什么？[^q0] 上线前该采集哪些信号才能十分钟内定位？[^q1] 给定模型、GPU 与 SLO，配置该按什么顺序推？[^q2]**

## 一、总览

本篇按上线前、上线后两段组织：第二到五章是上线前，先按顺序推出配置（第二章），再证明每一项优化的性能收益是真的（第三章）、质量代价可以接受（第四章），以及同 seed 为什么不一定同图（第五章）；第六、七章是上线后，常见故障各先查什么（第六章），为此事先要采哪些信号、放哪些面板与告警（第七章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：上线前推配置、评性能与质量、管确定性，上线后按故障表排查、靠事先采好的信号定位
flowchart TB
    subgraph GB["上线前（第二到五章）"]
        direction TB
        C2["<b>配置推导（第二章）</b><br/>• 八步：算账、无损、有损、多卡<br/>• FLUX 服务、Wan 服务、4090 三个算例"]
        C3["<b>性能评测（第三章）</b><br/>• 排除 warmup、步级计时、ABBA<br/>• GPU 利用率的陷阱<br/>• 报告的最小格式"]
        C4["<b>质量评测（第四章）</b><br/>• 对基线图、prompt 集、人工 A/B 三个层次<br/>• FID 为什么不够<br/>• 阈值扫描曲线"]
        C5["<b>确定性（第五章）</b><br/>• seed、算子、并行度、编译、缓存、批<br/>• 同一部署内确定，跨部署不保证"]
        C2 -->|"每一步都要证明收益是真的"| C3
        C3 -->|"有损的那几步还要量代价"| C4
        C4 -->|"对基线图比，基线本身要稳"| C5
    end
    subgraph GA["上线后（第六、七章）"]
        direction TB
        C6["<b>常见故障（第六章）</b><br/>• 故障表：信号、原因、排查路径"]
        C7["<b>可观测（第七章）</b><br/>• 哪些数只有当时才有<br/>• 面板、告警、故障注入"]
        C6 -->|"查不下去，往往是当时没采"| C7
    end
    C5 -->|"配置上线之后"| C6
    classDef gb fill:#e3f2fd,stroke:#1565c0;
    classDef ga fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3,C4,C5 gb;
    class C6,C7 ga;
```

**说明**：

- **配置推导**：无损在有损之前，有损按可见度排序，延迟不够先切卡再换模型；核心问题第三问的答案在这里（[第二章](#二配置推导)）。
- **性能评测**：吞吐与延迟分开报，三段分开计时（[第三章](#三性能评测)）。
- **质量评测**：多数优化是有损的，「损了多少」要对基线图算、在 prompt 集上算、再加人看（[第四章](#四质量评测)）。
- **确定性**：每次改并行度、编译或版本都要重建基线再做 A/B，否则会把配置漂移当成质量损失（[第五章](#五确定性)）。
- **常见故障**：p99 抬升、伪影、OOM 各有一条最短排查路径；核心问题第一问的答案在这里（[第六章](#六常见故障)）。
- **可观测**：有些数不当场采就永远拿不到；核心问题第二问的答案在这里（[第七章](#七可观测)）。

### 1. p99 抬升 / 伪影 / OOM：各先查什么

三类症状各有一条最短的排查路径，每个分叉都是一条日志或一块面板就能回答的问题：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340, "padding": 12}}}%%
%% 图：三类线上症状的排查路径：p99 先看重编译与队列，伪影先看有损项是否开着，OOM 先看报错栈是否在 VAE 解码
flowchart TB
    S{"线上症状"}
    S -- "p99 抬升、p50 不变" --> P1{"日志里有 recompile？"}
    P1 -- "有" --> P1Y["<b>重编译</b><br/>• 请求了未 warmup 的分辨率 / 帧数<br/>• 列全 --warmup-resolutions<br/>• 按形状分池"]
    P1 -- "没有" --> P2{"队列深度在涨？"}
    P2 -- "是" --> P2Y["<b>排队</b><br/>• 扩实例<br/>• 查分池是否失衡"]
    P2 -- "否" --> P2N["<b>执行变慢</b><br/>看各 rank 每步时间差：<br/>降频的卡、NCCL 链路"]
    S -- "图片出伪影" --> A1{"开了跨步缓存？"}
    A1 -- "是" --> A1Y["<b>缓存</b><br/>• 命中步位置直方图：末尾命中多 → 降阈值<br/>• CFG 发灰 → 两分支分状态<br/>• 蒸馏模型 → 关缓存"]
    A1 -- "否" --> A2{"开了 FP8 / INT4 / 8-bit attention？"}
    A2 -- "是" --> A2Y["<b>量化</b><br/>• 逐层开关二分<br/>• VAE 是否被一起量化"]
    A2 -- "否" --> A3["<b>视频闪烁</b><br/>逐帧 PSNR 的凹陷是否按 chunk 周期出现：<br/>周期 → VAE 分块接缝；随机 → 稀疏 attention"]
    S -- "半夜 OOM" --> O1{"报错栈在 vae.decode？"}
    O1 -- "是" --> O1Y["<b>VAE 解码峰值</b><br/>• tiling / 时间分块<br/>• 解码前先 offload DiT<br/>• Parallel VAE"]
    O1 -- "否" --> O1N["<b>DiT 激活</b><br/>• 分辨率 / 帧数的长尾请求<br/>• 限制最大形状或改走 SP 池"]

    classDef sym fill:#fff0f0,stroke:#c0504d,color:#222
    class S sym
```

详细的信号—原因—修法见第六章的故障表；能不能在十分钟内走完这几个分叉，取决于第七章的面板事先采没采这些数。

### 2. 配置按什么顺序推

上线前的配置也有固定的顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 545}}}%%
%% 图：配置的推导顺序：算账 → 无损单卡 → 有损 I → 有损 II → 延迟仍不达 SLO 则多卡
flowchart TB
    S0["输入：模型 · 分辨率 / 帧数 · 步数 · CFG · GPU 型号与数量 · 延迟 SLO · 吞吐目标 · 质量预算"] --> S1["<b>① 算账（《负载画像》）</b><br/>diffusion_ledger.py：三段 FLOPs / 显存 / 时间<br/>→ 单卡放不放得下？单卡延迟离 SLO 多远？"]
    S1 --> S2["<b>② 无损单卡（《单卡执行》）</b><br/>• offload / VAE tiling → FA3 → compile 或 BCG → 预定义分辨率 warmup<br/>• 基线：固定 seed 的 20 张图"]
    S2 --> S3["<b>③ 有损 I（《单卡执行》）</b><br/>• FP8 线性层<br/>• SageAttention<br/>• 门限 PSNR > 35 dB"]
    S3 --> S4["<b>④ 有损 II（《跨步冗余》《视频：长序列 attention》）</b><br/>• 跨步缓存阈值扫描<br/>• 稀疏 attention（视频）<br/>• 门限按产品，PSNR 30 dB 上下<br/>• 人工 A/B"]
    S4 --> S5{"延迟达到 SLO？"}
    S5 -- "否" --> S6["<b>⑤ 多卡（《多卡并行》）</b><br/>• NVLink：USP（+ CFG 并行）<br/>• PCIe / 以太网：+ PipeFusion<br/>• 装不下：TP / FSDP"]
    S5 -- "否，且可换模型" --> S7["<b>⑥ 少步（《少步与自回归》）</b><br/>• schnell / Turbo / DMD 蒸馏版<br/>• 重做 ②③（缓存与 PipeFusion 失效）"]
    S5 -- "是" --> S8["<b>⑦ serving（《serving 形态》）</b><br/>• 分池<br/>• 实例数 = QPS × GPU·秒<br/>• 三段是否分离<br/>• job API"]
    S6 --> S8
    S7 --> S8
    S8 --> S9["<b>⑧ 面板与告警（本篇）</b><br/>• 每步 ms<br/>• 三段时间<br/>• 缓存命中率<br/>• 队列<br/>• 显存峰值<br/>• 质量抽检"]

    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef warn fill:#fff7e0,stroke:#c98a00,color:#222
    classDef bad fill:#fff0f0,stroke:#c0504d,color:#222
    class S1,S2,S8,S9 ok
    class S3,S6 warn
    class S4,S7 bad
```

**原则**：

- **无损在有损之前，有损按可见度排序**：每一步对着固定 seed 的基线图测，PSNR 不达门限就停在上一步。
- **延迟不够先切卡、再换模型**：多卡不改图（SP 是无损的，除了 reduce 顺序的漂移），换少步模型改风格与多样性。
- **实例数由 GPU·秒决定**：单卡优化的每一项直接乘进卡数；多卡 SP 只降延迟，卡数反而按并行效率上涨。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 配置推导 | 八步各要什么输入、给什么输出；三个算例（FLUX 服务、Wan 服务、24 GB 卡） |
| 三 | 性能评测 | 排除 warmup<br/>步级计时<br/>三段分开<br/>ABBA<br/>吞吐与延迟分开报<br/>GPU 利用率的陷阱 |
| 四 | 质量评测 | 对基线图的度量<br/>prompt 集上的度量<br/>视频的度量<br/>人工 A/B<br/>阈值扫描曲线<br/>FID 为什么不够 |
| 五 | 确定性 | 从哪里丢：seed、算子、并行度、编译、缓存、批 |
| 六 | 常见故障 | 十二类：信号、原因、排查路径 |
| 七 | 可观测 | 面板上放什么、哪些告警 |
| 八 | 本文小结 | 规则与数字小结表<br/>落地顺序 |
| 九 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、配置推导

### 1. 配置推导的八步

| 步 | 输入 | 做什么 | 输出 |
|---|---|---|---|
| ① 算账 | 模型规格、形状、步数、CFG、GPU | `diffusion_ledger.py`；对照 xDiT / SGLang 的公开实测校准 $$\eta$$ | 三段权重与峰值是否放得下<br/>单卡每步 ms、总秒<br/>attention 占比（决定第④步的重点） |
| ② 无损单卡 | ① 的结果 | 放不下 → 三段 offload / 视频逐层 offload<br/>VAE tiling<br/>FA3<br/>`torch.compile` 或 breakable CUDA graph<br/>`--warmup-resolutions` 列出全部服务形状 | **基线**：固定 20 个 prompt × seed 的图、每步 ms、峰值显存 |
| ③ 有损 I | 基线 | FP8 线性层（Hopper）<br/>SageAttention<br/>对基线测 PSNR / SSIM / LPIPS | 门限 PSNR > 35 dB 通过则采用 |
| ④ 有损 II | ③ 的结果、质量预算 | 图像：跨步缓存阈值扫描<br/>视频：稀疏 attention 后端 + 缓存<br/>每档测 PSNR 分布 p10 与人工 A/B 通过率 | 质量预算内最大加速的档位；**蒸馏模型跳过缓存** |
| ⑤ 多卡 | 延迟 SLO、互联 | NVLink：USP $$p$$ 与 CFG 2 × USP $$p/2$$ 实测<br/>PCIe / 以太网：Ulysses × PipeFusion<br/>装不下：TP / FSDP<br/>视频加 VAE patch 并行 | 并行度与每步 ms；SP 度整除 head 数与 $$N$$ |
| ⑥ 少步 | 允许换模型 | schnell / Turbo / DMD 版；重做 ②③（缓存与 PipeFusion 失效、CUDA graph 变必需、VAE 占比升） | 新基线 |
| ⑦ serving | QPS、SLO、形状分布 | 按形状分池<br/>每池实例数 = QPS × GPU·秒 × 余量<br/>三段是否分离（视频分 VAE）<br/>同步 / job API<br/>LoRA 策略 | 部署拓扑 |
| ⑧ 面板 | — | 第七章的指标与告警；质量抽检 | 值班手册 |

Table: 扩散推理配置推导的八步

### 2. 算例一：FLUX.1-dev 1024² 图像服务，8×H100 一台，SLO p99 3 s，100 QPS

- ① 单卡放得下（31.5 GiB），eager 6.7 s。
- ② compile + FA3 → 3.9 s，基线。
- ③ FP8 → 2.9 s，PSNR 36 dB，采用。
- ④ TeaCache 扫 0.2 / 0.3 / 0.4：0.3 时 1.6×、PSNR p10 31 dB、A/B 通过 → 1.8 s。
- ⑤ 单卡 1.8 s 在 SLO 内（排队另算），不切卡——DP 8。
- ⑦ 实例数 = 100 × 1.8 × 1.3（余量）≈ 230 张卡，即 29 台；按形状分池（1024² 主池、其余形状小池）；同步 API；LoRA 按请求 unmerged。
- ⑧ 面板。

若 SLO 是 1 s：⑤ USP 4 → 0.7 s，但并行效率只有约 66%，一张图从 1.8 涨到约 2.7 GPU·秒，卡数从 230 涨到约 355；或 ⑥ 换 schnell 0.8 s、卡数降到 100 × 0.8 × 1.3 ≈ 105。

### 3. 算例二：Wan2.1-14B 720p 5 秒视频服务，8×H100 若干台，SLO 2 分钟

- ① 单卡 24 分钟、激活 14 GiB，attention 72%。
- ② 逐层 offload（免费）、FA3 → 17 分钟。
- ③ FP8 只作用 28% → 15 分钟；SageAttention → 10 分钟。
- ④ STA / SVG 稀疏 80% → 6.6 分钟；TeaCache 视频档 → 4 分钟。
- ⑤ 8 卡 CFG 2 × Ulysses 4 vs Ulysses 8 实测，取快者 → 约 40 s；VAE patch 并行 8。
- ⑦ 每台一个实例，实例数 = QPS × 320 GPU·秒 / 8；异步 `/v1/videos`；VAE 分 stage 或 patch 并行。

若允许 ⑥：FastWan（VSA + DMD 3 步）→ 单卡几十秒，改为 DP。

### 4. 算例三：一张 RTX 4090 跑 FLUX.1-dev

- ① 放不下（31.5 > 24），eager 需模型级 offload，约 42 s。
- ② 模型级 offload → 跑起来（VAE 整图解码，1024² 不触发 tiling）；compile → 27 s。
- ③ 4090 无 FP8 优势（Ada 有 FP8 Tensor Core，但 SGLang / diffusers 的 FP8 路径主要针对 Hopper），跳过。
- ④ SVDQuant INT4（Nunchaku）→ 6.5 GiB 常驻、约 12 s、PSNR 30 dB；TeaCache 0.4 → 7 s。
- ⑥ schnell + INT4 → 2 s。

## 三、性能评测

### 1. 性能评测的规则

| 规则 | 原因 | 做法 |
|---|---|---|
| **排除 warmup** | 第一次请求含编译（1–3 分钟）、CUDA graph 捕获、cuDNN 自动调优、allocator 增长 | 先跑 2–3 个同形状请求再计时；SGLang 的 `--warmup-mode request`，看日志里 "(with warmup excluded)" |
| **步级计时** | 端到端里混着文本编码、VAE、IO；优化多数作用在步上 | `torch.cuda.Event` 夹每步的 transformer forward；报"每步 ms"与"总秒"两个数 |
| **三段分开** | 少步模型上 VAE 占 15%，优化对象不同 | 分别计时 text / denoise / decode（vLLM-Omni 的 `--log-stats` 与 `--enable-diffusion-pipeline-profiler`、SGLang 的 `sglang generate --perf-dump-path`（服务端是请求体的 `perf_dump_path`）或环境变量 `SGLANG_DIFFUSION_STAGE_LOGGING=1` 都给分段） |
| **同一形状** | 不同分辨率的 $$N$$ 不同，不可比 | 固定 $$H, W, F, T, g$$、prompt 长度（T5 pad 到 512 时无关；不 pad 的模型有关） |
| **ABBA 交替** | GPU 频率、温度、其他进程的漂移 | 基线 / 候选 / 候选 / 基线交替各 ≥ 3 次，取中位数 |
| **吞吐与延迟分开报** | batch 与 SP 对两者的影响相反 | 吞吐用并发压测（张/s/卡），延迟用单请求 p50 / p99 |
| **同一后端** | SGLang 默认 `--backend auto`，原生 pipeline 不可用时回退到 diffusers，此时的数字不代表原生性能 | 确认日志没有 "Falling back to diffusers" |
| **profiler 只做诊断** | torch.profiler 有开销、扭曲时间 | 基线不开 profiler；定位瓶颈时对 1–2 个请求开，operator / shape 与 host stack 两种 trace 分开采 |

Table: 评测规则、原因与做法

### 2. GPU 利用率的陷阱

`nvidia-smi` 的 GPU-Util 是"有 kernel 在跑的时间比例"，eager 下几百个小 kernel 也能把它打到 95%——**它不度量 MFU**。看 MFU 要用账：每步 FLOPs / (每步秒 × 峰值)。FLUX eager 的 GPU-Util 接近 100%，MFU 却是 $$2.08\text{ P} / (6.71\text{ s} \times 989\text{ T}) = 0.31$$；compile 后 GPU-Util 差不多，MFU 是 $$2.08 / (4.30 \times 0.989) = 0.49$$。面板上的 MFU 就按这个式子由每步 ms 与账上的每步 FLOPs 算出来，不需要硬件计数器。同样，SP 多卡下每卡 GPU-Util 高不代表没有在等 all-to-all——NCCL kernel 也算"在跑"。诊断用 profiler 里的 kernel 分类（GEMM / attention / NCCL / 其他）与 GPU idle gap。

> [!NOTE] Java 经验参照：CPU 跑满就是在干活
>
> `top` 里 CPU 100%，至少说明处理器在执行指令——可能在做无用功（忙等、GC 风暴），但它确实在算，再加任务也排不进去了。
>
> GPU-Util 100% 不是这个意思。它只表示采样周期里至少有一个 kernel 驻留，不表示算力被用上了：eager 下一步有几十个小 kernel 依次排队，每个都只占一小部分 SM，利用率照样 100%，而 MFU 只有 0.31。更麻烦的是没有任何现成工具会直接告诉你 MFU——它要用[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的账自己除出来：理论 FLOPs 除以（实测每步时间 × 峰值算力）。所以这边的"忙不忙"不看利用率，看 MFU 与每步 ms；利用率只配用来确认进程还活着。

### 3. 报告的最小格式

```text title="报告的最小格式"
模型 · 形状 · 步数 · CFG · 引擎与版本 · 后端 · 并行度 · 精度 · 缓存参数 · GPU 型号与数量 · 驱动 / CUDA
每步 ms（中位数，n=…）· 三段 ms · 端到端 s · 峰值显存 GiB · 吞吐 张/s/卡（并发 k）
对基线：PSNR / SSIM / LPIPS（20 张，p50 / p10）· 抽检图链接
```

## 四、质量评测

### 1. 质量评测的三个层次

| 层次 | 问什么 | 度量 | 用在 |
|---|---|---|---|
| **对基线图** | 同 seed、同 prompt 下这张图变了多少 | PSNR、SSIM、LPIPS（感知距离）；视频加逐帧 PSNR 与帧间一致性 | 每一项优化的门禁；> 35 dB 不可见、30–35 细看可见、< 28 明显 |
| **prompt 集上** | 整体质量有没有掉 | ImageReward、HPSv2、PickScore（人类偏好模型）<br/>GenEval / T2I-CompBench（物体、数量、属性、位置的组合正确性）<br/>文字渲染准确率 | 少步模型、量化、大幅缓存——改变了"分布"而不只是单图 |
| **人工 A/B** | 用户会不会察觉、介意 | 成对比较的胜率与"无差别"率 | 上线前的最终门禁；每次质量预算的重新校准 |

Table: 质量评测的三个层次

### 2. FID 为什么不够

FID 比较两组图的 Inception 特征分布，对**单张图的细节变化**（缓存伪影、量化的纹理、文字笔画粘连）几乎不敏感；它反映的是整体分布，对**模式坍缩**（少步模型多样性下降）敏感，但需要几千张图才稳定。它适合评"模型 A vs 模型 B"，不适合评"同一个模型开不开某项优化"。本系列的有损优化全部用对基线图的度量 + prompt 集上的偏好模型 + 人工。

### 3. 视频的质量评测

逐帧 PSNR / LPIPS 之外要看**时间一致性**：帧间光流一致性、闪烁指标（VBench 的 temporal flickering、motion smoothness 分项），以及**运动幅度**（稀疏 attention 与缓存都倾向于让运动变小——静态帧看不出、动态片段明显）。SGLang 给 `--quality high` 加速路径的验证门限默认对视频是 SSIM 0.92 / 24 dB（图像 0.95 / 28 dB，见 `test/test_utils.py`，模型可单独覆盖），且要求报**最差帧**而不只是平均。

### 4. 阈值扫描曲线

每个有损选项都有一个连续参数（缓存阈值、稀疏度、量化位宽 / rank），评测的产出是一条"加速比—质量"曲线（[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)第五章的形状）与在质量预算处的工作点。曲线要**按模型 × 形状 × 步数**各测：同一阈值在 50 步与 20 步下命中率不同、在 512² 与 2048² 下伪影不同。工作点存进配置（SGLang 的 `--batching-config` 式的按形状规则、vLLM-Omni 的 `--cache-backend` + `--cache-config`），面板上抽检（第七章）。

## 五、确定性

同 seed 应当同图——扩散推理是确定性的，除了下面这些会让它漂移的地方：

| 来源 | 漂移程度 | 对策 |
|---|---|---|
| 采样噪声的生成器 | 若在不同设备 / 不同 batch 位置生成，噪声不同 | 用 CPU generator 或固定设备；`n > 1` 时每张独立 seed |
| 非确定性算子 | atomics 的累加顺序（某些 scatter / 反向）；推理里少见 | `torch.use_deterministic_algorithms(True)` 检查 |
| **`torch.compile` / CUDA graph** | 融合改变浮点顺序：SSIM 0.98 级，不 bit-exact | 接受；A/B 时以 compile 后为基线 |
| **并行度** | SP 的 all-to-all / reduce 顺序、TP 的 all-reduce 顺序随 $$p$$ 变 | 同 $$p$$ 内确定；换 $$p$$ 后重建基线 |
| **跨步缓存** | 阈值决策对输入敏感；SP 下若决策不一致则各卡不同 | 决策全局一致；固定阈值下同输入同决策 |
| **动态批** | batch 里的位置影响某些 kernel 的分块 | 不保证 bit-exact（batch 形状会换 kernel）；要复现就单请求跑 |
| 量化的动态 scale | per-token 的激活 scale 随 batch 内容变 | FP8 下同 batch 组成才 bit-exact |
| 硬件 / 版本 | 不同 GPU、cuBLAS / FA 版本的算法选择 | 固定镜像；升级后重建基线 |

Table: 确定性漂移的来源与对策

结论：**同一部署内确定、跨部署不保证**。基线图要与部署配置一起存；每次改配置（并行度、编译、版本）重建基线再做 A/B，否则会把配置漂移当成优化的质量损失。

> [!NOTE] Java 经验参照：同样的输入同样的输出
>
> 单测的底座是 `assertEquals`：同样的输入必然给出同样的输出，所以期望值可以写死在代码里。浮点让人稍微让步一点，但 `assertEquals(expected, actual, 1e-9)` 这样的 delta 就够了，差异在 1 ulp 级。
>
> 这里的差异不是 1 ulp 级的，而且来源是结构性的：融合改了运算顺序、并行度改了 reduce 顺序、动态量化的 scale 随 batch 组成变。几步放大下来，输出是一张"像但不等于"的图（SSIM 0.98 级）。所以回归测试的期望值不能是一个数或一张图，而是**一组固定 prompt × seed 的基线图加一条 PSNR 门限**，并且要和产生它的那套配置一起存——换句话说，这里的 `assertEquals` 带着一个必须显式声明的环境参数。上面那张表里"换 $$p$$ 后重建基线"说的就是这件事。

## 六、常见故障

| # | 信号 | 最可能的原因 | 先查 | 修 |
|---|---|---|---|---|
| 1 | **VAE 解码 OOM**：DiT 28 步跑完、最后一刻 OOM；高分辨率 / 长视频才出 | 解码器全分辨率 fp32 特征图（[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)：2048² 8 GiB、视频百 GiB）；DiT 释放前解码 | 报错栈在 `vae.decode`；峰值显存曲线的最后一个尖峰 | VAE tiling / 时间分块<br/>DiT 权重先 offload 再解码<br/>Parallel VAE<br/>限制最大分辨率 |
| 2 | **FP8 后 NaN / 全黑图 / 色偏** | 激活离群值让 per-tensor scale 饱和<br/>某些层（首末层、adaLN）不该量化<br/>VAE 被一起量化了 | 逐层开关 FP8 二分；检查 VAE 精度 | 敏感层留 bf16<br/>per-token / per-block scale<br/>VAE 保持 fp32 |
| 3 | **缓存伪影**：细节模糊、文字粘连、颜色偏移；关掉缓存正常 | 阈值过高<br/>末尾步保护不足<br/>蒸馏模型开了缓存 | 命中步的位置分布（末尾命中太多）；模型是否少步 | 降阈值<br/>`B_n` 尾块全算<br/>蒸馏模型禁用 |
| 4 | **CFG 模型开缓存后饱和 / 发灰** | 条件 / 无条件分支共用缓存状态 | 单独跑 CFG 关闭对比 | 按 CFG 上下文分状态（[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)） |
| 5 | **视频闪烁** | 稀疏 attention 的静态窗口截掉运动<br/>缓存在帧间决策不一致<br/>3D VAE 时间分块接缝 | 逐帧 PSNR 曲线的周期性凹陷（分块接缝周期 = chunk 长度）vs 随机凹陷（缓存 / 稀疏） | 换在线稀疏（SVG）或降稀疏度<br/>VAE 分块加重叠<br/>缓存整段一致决策 |
| 6 | **p99 抬升、p50 不变**：开 compile 后出现 | 重编译风暴——用户请求了未 warmup 的分辨率 / 帧数 / prompt 长度组合 | 日志里 recompile 次数；请求形状的分布 | 限制服务形状 + `--warmup-resolutions` 全列<br/>或 `dynamic=True`<br/>按形状分池 |
| 7 | **SP 启动报错或 hang** | SP 度不整除 head 数（Ulysses）或 $$N$$（padding 路径 bug）<br/>跨步缓存各卡决策不一致<br/>某 rank 走了不同分支 | `nccl` 超时的 rank；各 rank 的缓存决策日志 | 合法的度数<br/>决策 all-reduce<br/>`NCCL_DEBUG=INFO` 定位缺席的 collective |
| 8 | **LoRA 未生效 / 效果过强** | 权重名映射失败静默跳过<br/>scale 传错（0 或 2）<br/>量化路径不支持 LoRA（GGUF） | 加载日志的 "unexpected / missing keys"；请求里的 scale | 修映射<br/>SVDQuant 用 Nunchaku 的 LoRA 路径<br/>GGUF 与 LoRA 互斥（SGLang 会在启动时拒绝） |
| 9 | **长 prompt 被截断**：后半段描述不生效 | T5 / CLIP 的 token 上限（77 / 256 / 512） | tokenizer 的截断警告 | 用 T5 / LLM 编码器的模型；prompt 改写压缩 |
| 10 | **吞吐随并发不增、GPU-Util 100%** | 正常：compute-bound 下 batch 不提吞吐（[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)）——不是故障 | 单请求 MFU 已 > 0.5 | 加实例（DP）<br/>换少步模型<br/>不要调 batch |
| 11 | **回退到 diffusers 后端**（`--backend auto` 下）：性能远低于文档 | 原生 pipeline 注册失败 / 模型路径不匹配 / 读不到 `model_index.json`<br/>路径名带 `-4bit` / `-awq` / `-gptq` 的量化模型（原生引擎只支持 BF16 / FP16） | 启动日志 "Falling back to diffusers backend" | 修注册 / 路径；或接受回退性能 |
| 12 | **BCG 捕获后结果不同 / 偶发错图 / 没提速** | 未捕获形状走 eager（正常）<br/>捕获签名 miss<br/>与 compile / Cache-DiT 同时开（BCG 优先，另两项不生效）<br/>模型不在 BCG 支持列表（如 FLUX），BCG 被自动关掉 | 日志 "[Diffusion BCG] captured" / "signature MISSED" / "[Diffusion BCG] disabled for" | 列全形状；关掉互斥项 |

Table: 扩散推理的常见故障

## 七、可观测

### 1. 哪些数只有当时才有

下一节那张面板表回答"看什么"，这一节回答**哪些数不当场采就永远拿不到了**。上面十二条故障里，查不下去的那几条无一例外是因为当时没采。

| 信号 | 谁产生 | 在哪一层 | 事后补得上吗 | 不采的后果 |
|---|---|---|---|---|
| 1. 每步 ms（按形状分位） | DiT 实例 | 实例 | 补不上 | 性能回归只能看端到端，分不清是重编译、排队还是执行变慢 |
| 2. 三段各自的 ms | 实例 | 实例 | 补不上 | 分不清慢在 DiT 还是 VAE |
| 3. 重编译次数与日志行 | `torch.compile` | 实例日志 | **可以**，只要没被轮转掉 | 故障 6 查不下去 |
| 4. 缓存命中步的位置直方图 | 缓存 hook | 实例 | 补不上：一次生成之内的状态，生成结束即消失 | 故障 3「末尾命中太多」看不见 |
| 5. 请求的形状分布 | API 层 | 任务表 | **可以**，参数本来就存着 | — |
| 6. 队列深度与估算等待 | 调度器 | 调度器 | 补不上 | 扩容信号缺失 |
| 7. 每卡峰值显存与碎片 | worker | 实例 | 补不上 | OOM 之后只剩一个报错栈 |
| 8. 各 rank 每步时间差 | 每个 rank | 实例 | 补不上 | straggler 与降频的卡定位不了 |
| 9. 这次生成的配置指纹（并行度、编译开关、阈值、镜像版本） | 部署 | 任务表 | **可以**，前提是当时写进去了 | 跨部署比图时，把配置漂移当成优化的质量损失 |
| 10. seed 与完整请求参数 | API 层 | 任务表 | **可以** | 复现不了 |
| 11. 质量抽检的 PSNR | 定时任务 | 离线 | 半补得上：可以重跑，但重跑的是"现在"不是"当时" | 质量回归完全看不见 |
| 12. 基线图本身 | 上线前生成 | 对象存储 | 补不上：基线必须和当时的配置一起存 | PSNR 没有可比对象，整套质量评测失效 |

Table: 十二个信号与它们能不能事后补

**说明**：

1. **能事后补的只有四行**（第 3、5、9、10 行），而且它们之所以补得上，是因为**本来就为了别的理由被存下来了**——参数要幂等、配置要审计、日志要排错。其余八行都是一次性的：每步时间、显存峰值、命中位置、rank 间时间差，生成一结束就没了。
2. **第 11、12 行是这类服务独有的，也是最容易漏掉的。**性能面板永远不会告诉你质量掉了：一次版本升级、一次换卡、一次阈值回滚，都能改变输出而不改变任何一个延迟指标。质量抽检是唯一会在这种时候报警的东西。
3. **第 9 行是[第五章](#五确定性)"同一部署内确定、跨部署不保证"的运维形式。**基线图和配置指纹必须成对存；只存图不存配置，下次重建基线时就会把并行度或编译开关的漂移当成某项优化的质量损失。
4. **第 4、8 行是"只有当时才有"的两个典型，而它们恰好是两类最难查的故障的第一手证据**——缓存伪影和 SP hang。所以下一节那三次故障注入演练，真正要验证的不是"告警会不会响"，而是**这两行当时确实被采到了**。

### 2. 面板

| 面板 | 指标 | 为什么 |
|---|---|---|
| **每步** | 每步 ms（按形状分位）、MFU（由账算出）、三段 ms | 优化收益的直接读数；漂移即回归 |
| **缓存** | 命中率、命中步的位置直方图 | 命中率突降 = prompt 分布变了或配置回滚；末尾命中多 = 质量风险 |
| **队列** | 队列深度、估算等待、按形状分池的负载、准入拒绝率 | 扩容信号；分池失衡 |
| **显存** | 每卡峰值、VAE 解码尖峰、碎片 | OOM 前兆 |
| **并行** | 每步 NCCL 时间占比、各 rank 每步时间的差 | 通信或 straggler |
| **质量抽检** | 每小时对固定 prompt × seed 生成一张与基线比 PSNR；人工抽样 | 配置漂移、版本升级、硬件差异的质量回归——**性能面板看不出质量掉了** |
| **成本** | 每张 GPU·秒、每张成本、按形状 / 租户 | 计费与容量 |
| **API** | p50 / p99、错误率、job 积压与超时 | SLO |

Table: 监控面板与指标

### 3. 告警

- 每步 ms 相对基线 +20%（同形状）；
- 缓存命中率相对基线 ±30%；
- 队列估算等待 > SLO 的一半（扩容）；
- 任一卡峰值显存 > 90%；
- 质量抽检 PSNR < 门限 − 3 dB；
- 重编译次数 > 0（服务形状被突破）；
- rank 间每步时间差 > 10%。

### 4. 故障注入

上线前对练手服务做三次：（1）把缓存阈值调到质量门限之外，看质量抽检是否报警；（2）发一批非预定义分辨率，看重编译告警与 p99；（3）关掉 VAE tiling 发 2048²，看显存告警与 OOM 处理（请求失败而不是实例崩）。三次都能在面板上十分钟内定位，值班手册才算写完。

## 八、本文小结

| 项 | 规则 | 数字 |
|---|---|---|
| 配置顺序 | 算账 → 无损单卡 → 有损 I → 有损 II → 多卡或少步 → serving → 面板；无损在有损之前，有损按可见度排序 | FLUX.1-dev 单卡 eager 6.7 s → compile + FA3 3.9 s → FP8 2.9 s → TeaCache 0.3 档 1.8 s |
| 卡数 | 实例数 = QPS × GPU·秒 × 余量；单卡优化直接乘进卡数，多卡 SP 只降延迟，卡数按并行效率上涨 | FLUX 100 QPS、1.8 s、余量 1.3：约 230 张卡；换 schnell 0.8 s：约 105 张 |
| 性能评测 | 排除 warmup、步级计时、三段分开、同一形状、ABBA 交替、吞吐与延迟分开报、确认没回退到 diffusers | GPU-Util 不度量 MFU：FLUX eager 接近 100%，MFU 0.31；compile 后 0.49 |
| 质量评测 | 对基线图（PSNR / SSIM / LPIPS）→ prompt 集上的偏好模型与组合正确性 → 人工 A/B；FID 不评单项优化 | > 35 dB 不可见、30–35 细看可见、< 28 明显 |
| 确定性 | 同一部署内确定，跨部署不保证；改并行度、编译或版本后重建基线 | compile 后 SSIM 0.98 级，不 bit-exact |
| 排障 | p99 抬升先查重编译与队列，伪影先查有损项是否开着，OOM 先看报错栈是否在 `vae.decode` | 十二类故障各有信号、原因、先查、修 |
| 可观测 | 十二个信号里只有四个能事后补；每步 ms、命中步位置、rank 间时间差、基线图都要当场采 | 告警：每步 ms +20%、命中率 ±30%、显存 > 90%、质量抽检 PSNR 低于门限 3 dB |

Table: 配置、评测与排障的规则与数字小结

- 扩散推理的多数优化是有损的，所以配置推导的每一步都带着质量预算：没有对基线图的度量，就不知道该停在哪一步。
- 线上三类症状各有一条最短路径，能不能走完取决于事先采没采：只有当时才有的数，事后补不回来。
- 基线图与配置指纹成对存，是确定性在运维上的落点；一次升级、换卡或阈值回滚都可能改了图而不改任何延迟指标，只有质量抽检会报警。

**落地顺序**：

1. 用 `diffusion_ledger.py` 算三段的 FLOPs、显存与时间，判断单卡放不放得下、离 SLO 多远、attention 占多少。
2. 做无损单卡（offload / VAE tiling → FA3 → compile 或 BCG → 全部服务形状 warmup），生成固定 20 个 prompt × seed 的基线图，和配置指纹一起存。
3. 逐项开有损选项：先 FP8 与 SageAttention（PSNR > 35 dB 才采用），再扫缓存阈值或稀疏度，在质量预算处取工作点，过人工 A/B。
4. 延迟仍不达 SLO：有 NVLink 先切 USP（可加 CFG 并行），允许换模型再考虑少步版并重做第 2、3 步。
5. 按形状分池，实例数按 QPS × GPU·秒 × 余量算。
6. 上线前把十二个信号接进面板与告警，做三次故障注入，确认缓存命中位置与 rank 间时间差确实被采到。

## 九、自测

1. FLUX 服务的质量抽检 PSNR 从 36 dB 掉到 31 dB，性能面板一切正常，没有改过配置。列出三个可能原因与各自的第一个检查。

   <details markdown="1">
   <summary>答案</summary>
   （1）依赖 / 镜像升级改变了算子实现（cuBLAS、FA 版本）——查部署版本与基线是否同一镜像；（2）跨步缓存的命中率随 prompt 分布变化上升（自适应阈值下更多步被跳）——查缓存命中率面板；（3）某个 rank 或某个实例的 FP8 scale / 量化权重损坏、或并行度变了（自动扩缩到不同卡数的实例）——按实例分组看抽检 PSNR。性能面板看不出质量回归，所以抽检是独立的面板。详见[第五章](#五确定性)、[第七章](#七可观测)。
   </details>

2. 为什么评"开不开 TeaCache"不能用 FID？该用什么？

   <details markdown="1">
   <summary>答案</summary>
   FID 比较两组图的 Inception 特征分布，对单图细节（缓存导致的纹理模糊、文字粘连、颜色偏移）不敏感，需要几千张才稳定；它能反映的是模式坍缩一类的分布变化。应对同 seed 基线图算 PSNR / SSIM / LPIPS（p50 与 p10），在 prompt 集上算偏好模型分（ImageReward / HPSv2）与 GenEval 组合正确性，最后人工 A/B；产出一条阈值—质量曲线并取质量预算内的工作点。详见[第四章](#四质量评测)。
   </details>

3. 一个 8 卡 USP 的 Wan 服务，每步时间正常，但 rank 3 的每步时间比其他 rank 多 15%，整体每步被它拖慢。可能原因？

   <details markdown="1">
   <summary>答案</summary>
   straggler：rank 3 的卡降频 / 温度高 / 有其他进程；SP 切分不均（$$N$$ 不整除 $$p$$，rank 3 多拿了 padding 或多一块）；rank 3 的 NCCL 链路（NVLink 拓扑上离得远、或落到 PCIe）；缓存决策不一致导致 rank 3 走了全算路径而其他 rank 复用（若决策未全局同步——这会更严重地表现为 hang 或错图）。先看 `nvidia-smi` 的频率与进程、再看 profiler 里该 rank 的 NCCL 等待时间。详见[第六章](#六常见故障)、[第七章](#七可观测)。
   </details>

4. 给定：Qwen-Image（20B，CFG，50 步），4×H100，SLO p99 5 s，允许有损但 PSNR ≥ 33 dB。按推导顺序给出配置与预期。

   <details markdown="1">
   <summary>答案</summary>
   ① 账：单卡 52.5 GiB 放得下，eager 每步 352 ms × 50 = 17.6 s（$$\eta$$ 0.45）。② compile（或 BCG，Qwen-Image 60 层小算子多）+ FA3 → 约 12 s。③ FP8 → 约 9 s，PSNR ~36 通过。④ 缓存扫描：阈值到 PSNR 33 dB 处约 1.5× → 6 s。⑤ 仍超 SLO：4 卡 CFG 2 × Ulysses 2 vs Ulysses 4 实测，约 2.6× → 2.3 s，达到。⑦ 卡数 = QPS × 9.2 GPU·秒（4 卡 × 2.3 s；单卡时是 6，切 4 卡多花约一半）。若允许 ⑥ 换蒸馏版则单卡可达 SLO、改 DP。详见[第二章](#二配置推导)。
   </details>

5. 上线前的三次故障注入各验证什么？

   <details markdown="1">
   <summary>答案</summary>
   （1）缓存阈值调出门限 → 验证质量抽检面板能独立于性能面板发现质量回归；（2）发非预定义分辨率 → 验证重编译告警与 p99 面板，以及形状限制 / warmup 列表是否完整；（3）关 VAE tiling 发 2048² → 验证显存告警、OOM 时请求失败而实例不崩、VAE 解码尖峰在显存面板可见。三次都能十分钟内定位，值班手册才完整。详见[第七章](#七可观测)。
   </details>

[^q0]: p99 抬升而 p50 不变：先查重编译次数与请求形状分布（未 warmup 的分辨率触发 `torch.compile` 重编译），其次队列深度与分池负载（排队而非执行变慢）。伪影：先看是否开了跨步缓存以及命中步的位置直方图（末尾命中过多 → 细节模糊；CFG 分支共享状态 → 饱和发灰；蒸馏模型误开缓存），再看量化（FP8 色偏 / NaN、INT4 纹理）与稀疏 attention（视频闪烁），逐项关闭二分。OOM：看报错栈在不在 `vae.decode`、峰值显存曲线的最后一个尖峰——高分辨率 / 长视频的 VAE 解码峰值（2048² 8 GiB、视频百 GiB）是最常见原因，修法是 tiling / 时间分块 / Parallel VAE / 先 offload DiT。详见[第六章](#六常见故障)。

[^q1]: 每步 ms（按形状分位）与由账算出的 MFU、三段各自的 ms、缓存命中率与命中步位置直方图、队列深度与估算等待、每卡峰值显存（含 VAE 解码尖峰）、每步 NCCL 时间占比与 rank 间每步时间差、重编译次数、API 的 p50 / p99 与错误率、job 积压；以及一条性能面板看不出的：定期对固定 prompt × seed 生成并与基线比 PSNR 的质量抽检。告警线：每步 +20%、命中率 ±30%、等待 > SLO/2、显存 > 90%、抽检 PSNR 低于门限 3 dB、重编译 > 0、rank 差 > 10%。详见[第七章](#七可观测)。

[^q2]: ① 用 `diffusion_ledger.py` 算三段 FLOPs / 显存 / 时间，判断放不放得下、离 SLO 多远、attention 占比；② 无损单卡：offload / VAE tiling → FA3 → compile 或 BCG → warmup 全部服务形状，建立固定 seed 的基线；③ 有损 I：FP8、SageAttention，门限 PSNR > 35 dB；④ 有损 II：缓存阈值扫描（视频加稀疏 attention），取质量预算内最大档，蒸馏模型跳过；⑤ 延迟仍不够：多卡——NVLink 上 USP（CFG 模型比较 CFG 2 × USP $$p/2$$），PCIe / 以太网加 PipeFusion，装不下用 TP / FSDP，视频加 VAE patch 并行；⑥ 可换模型则用少步版并重做 ②③；⑦ serving：按形状分池，实例数 = QPS × GPU·秒 × 余量，视频分 VAE 与异步 job；⑧ 面板与告警。原则：无损先于有损、切卡先于换模型、卡数由 GPU·秒决定。详见[第二章](#二配置推导)。
