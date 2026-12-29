---
layout: post
series: performance-diagnosis
title: "全栈性能诊断（02）：训练变慢——从一步的时间追到根因"
subtitle: "Slow Training: From Step Time to Root Cause"
tags: [性能诊断, 分布式训练, 可观测, AI, AI-Infra]
catalog: true
date: 2027-01-12
---

> 这是大纲草稿：只有引言、核心问题、主线图和章节表，正文等大纲确认后再写。

Hugging Face 用 384 张 H100 训练 SmolLM3。小规模试跑时吞吐一直平稳，正式训练启动几小时后却反复陡降。模型、节点数、并行方式都没有变，变了的只有三样：数据从子集换成完整的 24 TB，训练步数从试跑的规模换成 11T token 对应的步数，硬件连续满负荷运行。

> **一步比预期慢，怎样分清是数据、计算、通信，还是一张慢卡拖住了所有人？怀疑硬件的时候，凭什么说不是硬件？**

案例出自 [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)。团队先后找到两个原因：共享存储把数据挤到了远端；换成本地盘以后仍然陡降，最后追到数据加载器的索引会随总步数变大。

## 一、总览

本篇先做两个不用打开 profiler 的判断：曲线是什么形状，慢的是全部卡还是少数几张卡。这两步能去掉大半的可能。剩下的再按数据、计算、通信、主机四个方向各自往下查，它们没有先后，查哪个由前两步的结果决定。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先看形状和范围，再进一个方向查到底
flowchart TB
    subgraph NARROW["缩小范围（第二、三章）"]
        direction TB
        C2["<b>一步慢了多少，是什么形状（第二章）</b><br/>• 预期的一步时间怎样算<br/>• 一开始就慢、突然变慢、周期性、越来越慢"]
        C3["<b>全体慢还是少数卡慢（第三章）</b><br/>• 同一步里比较各 rank 的计算时间<br/>• 等待最短的那个 rank 才是慢的"]
        C2 -->|"知道什么时候慢，再看谁慢"| C3
    end
    BR["<b>四个方向，按证据进入一个（第四至七章）</b><br/>• 数据（第四章）<br/>◦ 两步之间 GPU 空着，各 rank 一起等<br/>• 计算（第五章）<br/>◦ 全部 kernel 等比例变慢：频率<br/>◦ 只有一种 kernel 变慢：形状或实现<br/>• 通信（第六章）<br/>◦ 传得慢，还是有人来得晚<br/>• 主机（第七章）<br/>◦ kernel 耗时一样，提交得晚"]
    C8["<b>完整走一遍 SmolLM3（第八章）</b><br/>• 两个原因叠在一起时怎样发现<br/>• 每次只换一个变量"]
    C3 -->|"看范围，也看 GPU 忙不忙"| BR
    BR -->|"四个方向合起来用"| C8
    BR -.->|"修好一处，差距还在"| C2
    classDef n fill:#eef5ff,stroke:#5880b4;
    classDef b fill:#fff8e1,stroke:#f9a825;
    classDef c fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3 n;
    class BR b;
    class C8 c;
```

### 1. 本文的章节安排

| 章 | 主题 | 内容 | 用到的案例 |
|---|---|---|---|
| 二 | 一步慢了多少，是什么形状 | 从 token 数、卡数算出预期的一步时间<br/>六种曲线形状，各去掉哪些可能<br/>要看每一步的值，不看滑动平均 | SmolLM3：预期一步约 0.44 s<br/>Imbue 的 MFU 曲线对照 |
| 三 | 全体慢还是少数卡慢 | 各 rank 计算时间和等待时间的比较<br/>慢的总是同一个 rank，还是每步在换<br/>把机器分组重跑，怎样用两轮找到坏机器 | MegaScale：约 0.5% 的机器偏慢<br/>Imbue：48 台分组重跑 |
| 四 | 数据 | 存储、解码、加载器、拷贝到显存四段<br/>磁盘读延迟和吞吐曲线对齐<br/>加载器的开销会不会随步数、序列长度变大 | SmolLM3 的两个原因<br/>FLARE：序列从 4k 变成 64k，生成 mask 的开销按平方增长 |
| 五 | 计算 | 先单独测 GPU，再下「卡坏了」的结论<br/>频率下降和单个 kernel 变慢的区别<br/>换框架后矩阵形状不对齐 | SysOM-AI 案例 1：1410 MHz 降到 1200 MHz<br/>FLARE：FFN 宽度 33936 变成 8484 |
| 六 | 通信 | 用数据量和带宽算出应有的时间<br/>带宽没变、时间变长，就是有人晚到<br/>四台机器的重传怎样拖慢 24 台 | MegaScale：MFU 逐步下降<br/>ROCm 博客：吞吐降 23% |
| 七 | 主机 | kernel 耗时相同，提交时间不同<br/>CPU 被抢、中断、内核锁、日志、垃圾回收<br/>所有 rank 一起变慢时，只能和过去比 | SysOM-AI 案例 2、3、4<br/>Greyhound：看着像 GPU 慢，其实是 CPU 被抢 |
| 八 | 完整走一遍 SmolLM3 | 第一次：存储<br/>第二次：任选一台机器都能复现，不是个别硬件<br/>第三次：只改总步数，陡降跟着变 | SmolLM3 |
| 九、十 | 小结与自测 | 一张从形状到方向的对照表 | |

Table: 本文的章节安排

预期的一步时间是推算：全局 batch 约 2.36M token（192 × 3 × 4096），384 张卡每张每秒 14,000 token，2.36M ÷ (384 × 14,000) ≈ 0.44 s。Playbook 没有写明 14,000 是不是每张卡的数；按每张卡算出来的 MFU 约 31%，和文中给的「约 30%」一致，所以按每张卡理解。

### 2. 本篇接在哪里

- 一份 trace 怎样拆成七项损失，见[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html#六mfu-损失的七项拆解)；本篇从「哪一项变大了」接着往下追到机器和进程。
- 碎片、日志、数据队列、降频这四个嫌疑，见[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html#四性能回归的排查)；本篇第七章讲四个都排除以后怎么办。
- 慢卡的成因表和两种检测器，见[《容错与弹性》](/fault-tolerance-and-elastic-training.html#八straggler没有故障但有人拖慢所有人)；本篇第三章直接用检测结果。
- 通信本身慢，进[《NCCL 测试、调优与排查 hang》](/nccl-tests-tuning-and-debugging-hangs.html#九决策树)的「慢」那棵树；本篇第六章只负责判断该不该进。
- 样本轻重不均的判别，见[《多模态训练的配置与排障》](/multimodal-training-configuration-and-troubleshooting.html#六常见问题的信号与排查路径)。
