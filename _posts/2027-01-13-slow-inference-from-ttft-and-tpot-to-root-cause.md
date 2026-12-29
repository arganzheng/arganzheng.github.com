---
layout: post
series: performance-diagnosis
title: "全栈性能诊断（03）：推理变慢——从 TTFT 和 TPOT 追到根因"
subtitle: "Slow Inference: From TTFT and TPOT to Root Cause"
tags: [性能诊断, vLLM, Inference, 可观测, AI, AI-Infra]
catalog: true
date: 2027-01-13
---

> 这是大纲草稿：只有引言、核心问题、主线图和章节表，正文等大纲确认后再写。

一个 vLLM 服务跑在 Kubernetes 上，平时每 7 到 9 ms 出一个 token。某个时刻来了 8 到 25 个要求按 JSON schema 输出的请求，间隔涨到 68 到 93 ms，P99 从 9.9 ms 涨到 196 ms。这时没有请求在排队，KV 池只用了 32%，也没有抢占；GPU 的 SM 活跃度只有 7% 到 12%。

> **没有排队，KV 也有余量，GPU 还闲着，时间去了哪里？TTFT 或 TPOT 变差时，怎样一路追到排队、prefill、KV、主机或 kernel？**

案例是 vLLM 的公开 issue [#49460](https://github.com/vllm-project/vllm/issues/49460)。提交者给出的原因是：引擎按整台机器的 172 个核建了 86 个编译线程，而容器只允许用 6 个核。

## 一、总览

本篇沿着请求走的方向查。先确定慢在引擎外还是引擎内，再看请求是在等还是在算；如果在算，拿一步的理论时间和实际时间比；一步确实偏慢，再按 GPU 是空着还是忙着分成两个方向。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：从请求的外面往里查，到一步，再到主机或 kernel
flowchart TB
    subgraph REQ["请求的时间花在哪（第二、三章）"]
        direction TB
        C2["<b>给延迟分段（第二章）</b><br/>• 客户端、网关、引擎各占多少<br/>• 全部实例慢，还是只有一个慢"]
        C3["<b>排队与 KV（第三章）</b><br/>• 请求在等，还是已经在算<br/>• 名额、每步预算、KV 池碰到了哪个"]
        C2 -->|"时间花在引擎里"| C3
    end
    C4["<b>prefill 和 decode 的一步该多快（第四章）</b><br/>• prefill 按计算量算，decode 按读取的字节算<br/>• 分清是活变多了，还是同样的活变慢了"]
    BR["<b>同样的活变慢了：看 GPU 忙不忙（第五、六章）</b><br/>• GPU 空着：主机（第五章）<br/>◦ CPU 配额、分词、结构化输出、垃圾回收<br/>• GPU 忙着：kernel 与硬件（第六章）<br/>◦ 换了实现、没走编译、降频、同卡有别的进程"]
    C7["<b>完整走一遍 #49460（第七章）</b><br/>• 从 TPOT 查到 CPU 配额<br/>• 用哪个数能证明，改完该变成多少"]
    C3 -->|"没有在等，慢在每一步"| C4
    C4 -->|"活没有变多，一步仍然变慢"| BR
    BR -->|"把前面的判断连起来"| C7
    classDef r fill:#eef5ff,stroke:#5880b4;
    classDef s fill:#f5f5f5,stroke:#616161;
    classDef b fill:#fff8e1,stroke:#f9a825;
    classDef c fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3 r;
    class C4 s;
    class BR b;
    class C7 c;
```

### 1. 本文的章节安排

| 章 | 主题 | 内容 | #49460 走到哪一步 |
|---|---|---|---|
| 二 | 给延迟分段 | 客户端看到的 TTFT 和引擎记录的差多少<br/>TTFT 和 TPOT 各由哪几段组成<br/>同一时刻比较各个实例 | 引擎记录的 token 间隔从 7–9 ms 涨到 68–93 ms，慢在引擎里 |
| 三 | 排队与 KV | 哪几个指标能证明「没有在等」<br/>前缀命中率下降为什么表现成 prefill 变慢<br/>碰到上限时转去《线上调优》 | 等待 0、KV 32%、无抢占，排除 |
| 四 | prefill 和 decode 的一步该多快 | 用这一步的 token 数和请求数算理论时间<br/>请求变多、上下文变长，一步本来就该变慢<br/>没有理论值时，拿同样的 batch 和过去比 | 只有 7 到 8 个请求在跑，活没有变多 |
| 五 | GPU 空着：主机 | 一步里 CPU 要做的事，谁会挡住下一步<br/>容器的 CPU 配额用完会怎样<br/>分词、结构化输出、日志、垃圾回收各留下什么痕迹 | SM 活跃 7%–12%，配额几乎每个周期都用完 |
| 六 | GPU 忙着：kernel 与硬件 | 实际跑的是哪个 kernel<br/>没走编译、调优配置没找到、形状没对齐<br/>频率、功耗、同一张卡上的别的进程 | GPU 闲着，不走这个方向；用另外的公开例子讲 |
| 七 | 完整走一遍 | 每一步的证据和排除的内容<br/>86 个线程抢 6 个核的推算<br/>怎样验证，怎样临时缓解 | 从 TPOT 查到编译线程池 |
| 八、九 | 小结与自测 | 一张从指标到方向的对照表 | |

Table: 本文的章节安排

第七章的推算：Linux 默认每 100 ms 给容器发一次 CPU 配额，6 个核就是 600 ms 的 CPU 时间。86 个线程同时跑，约 7 ms 就用完，剩下约 93 ms 整个容器都停着，包括负责调度的进程。观察到的间隔 68 到 93 ms 和这个周期吻合。这是本文的解释，不是 issue 里的结论；它假设 86 个线程都在满负荷编译。

这段代码在 vLLM v0.36.0 里还没有改，线程数仍按整机核数的一半来定。

### 2. 本篇接在哪里

- 从症状找到该调的参数，见[《线上调优》](/tuning-from-symptoms-to-parameters.html#三从症状定位到限制)。那一篇查到碰上了哪道限制为止，本篇第三章引用它的结论，第四章起讲四道限制都没碰到的情况。
- 指标的定义和压测的办法，见[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html#二一个请求等了多久)。
- 一个请求经过网关和引擎的 trace，见[《可观测与成本》](/ai-platform-observability-cost-and-finops.html#四指标管线)。
- 怎样确认实际跑的是哪个 kernel，见[《算子的运行时与排障》](/operator-runtime-and-troubleshooting.html#八确认实际跑的是谁)；本篇第六章讲什么时候该去查它。
