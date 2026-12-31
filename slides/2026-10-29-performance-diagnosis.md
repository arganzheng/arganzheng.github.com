---
layout: slides
title: "全栈性能诊断：从现象追到根因"
subtitle: "系列精华 · 差多少 → 在哪一段 → 排除一层 → 落到一张卡、一个进程、一次改动"
permalink: /slides/performance-diagnosis.html
series: performance-diagnosis
date: 2026-10-29 23:30:00 +0800
author: arganzheng
description: "《全栈性能诊断：从现象追到根因》系列的分享用幻灯片：理论下界与分段、三种对照、逐 rank 比较找慢卡、推理一步该多久、CPU 配额、卡住时谁在等谁、一次只换一个部件与二分、性能基准的门槛。"
theme: white
transition: slide
---

## 系列回答的问题

> **变慢、卡住、忽快忽慢，怎样一层一层排除，落到一张卡、一个进程或一次改动上？**

![一次跨层排查的五步：症状在通信，原因在主机](/img/in-post/full-stack-performance-diagnosis-layers.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
总纲：/full-stack-performance-diagnosis.html。
图是 SysOM-AI 论文的案例 2：rank 4 每次通信晚到 0.6 ms。第 1 步什么也没排除，第 2、3 步各排除一层，第 4 步才看到异常，它在主机上，不在最初报慢的通信里。用单层工具查了两天，方向是错的；有跨层数据以后约 10 分钟。
</aside>

---

## 这个系列的一句话主张

> **工具按层分，问题不按层分。** 缺的不是工具，是先看什么、看到以后能排除什么。

| 步骤 | 要回答的 | 产出 |
|---|---|---|
| 写成一个数 | 指标、负载、和谁比 | 一条能重放的命令 |
| 算下界 | 最快能多快 | 差多少 |
| 分段 | 差在哪一段 | 各段之和 = 总时间 |
| 对照 | 是不是这一层 | 排除什么、还不能排除什么 |
| 验证 | 只改一处，和预测对得上吗 | 结论，或者下一个嫌疑 |

<aside class="notes" markdown="1">
每走一步写一行排查记录：怀疑什么、怎么查、结果、能排除、还不能排除。最后一列最重要。
</aside>

---

## 各篇怎么连起来：总览

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 170}}}%%
%% 图：一套方法，四种现象
flowchart LR
    P1["<b>01 诊断方法</b><br/>下界、分段<br/>对照、验证"]
    subgraph ON["一直慢，随时能测"]
        direction LR
        P2["<b>02 训练变慢</b><br/>从一步的时间出发"]
        P3["<b>03 推理变慢</b><br/>从 TTFT 和<br/>TPOT 出发"]
    end
    P4["<b>04 卡住与抖动</b><br/>证据要事先留好"]
    P5["<b>05 性能回归</b><br/>它以前是好的"]
    P1 --> ON
    ON -->|"去测时已经恢复"| P4
    P4 -->|"升级以后才出现"| P5
```

<aside class="notes" markdown="1">
02 和 03 并列，按负载选一篇。04 的来源和稳定变慢是同一批，差别在去测的时候它可能已经不在了。05 多一个线索：以前是好的。
</aside>

---

## 01 · 诊断方法：先算该多快

**上周 9 ms 一个 token，今天 13 ms，读权重只要 4.8 ms（示例）**

![Llama 3 8B 生成一个 token：今天 13 ms，理论下界 4.8 ms（13 ms 为示例）](/img/in-post/performance-diagnosis-bounds-and-elimination-bound.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /performance-diagnosis-bounds-and-elimination.html。
下界 = 要处理的量 ÷ 硬件的速度。8.03B 参数 × 2 字节 ÷ 3.35 TB/s ≈ 4.8 ms；计算只要 0.016 ms，所以轻负载的 decode 由显存带宽决定。9 ms 和 13 ms 是示例，后面几页接着用。能同时进行的取最大，一个等另一个的相加。
</aside>

<!-- v -->

### 分段：各段之和要等于总时间

![分段之和要等于总时间，没有量到的 200 ms 单独列出来](/img/in-post/performance-diagnosis-bounds-and-elimination-residual.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
没有量到的部分超过总时间的一成，先补测量再往下查。
</aside>

<!-- v -->

### 多出来的 4 ms，全在「排下一步」

![引擎的一步分成四段，上周和今天各多少（示例）](/img/in-post/performance-diagnosis-bounds-and-elimination-segments.svg){: style="max-height: 300px"}

| 接着做什么 | 结果（示例） | 说明 |
|---|---|---|
| 同版本的另一台机器 | 9.1 ms | 不是代码和参数 |
| 停掉同机的日志压缩任务 | 预测 9.0，实测 9.1 ms | 恢复 |
| 再启动它 | 12.9 ms | 又变慢，因果成立 |

<aside class="notes" markdown="1">
示例关掉了异步调度，四件事一件接一件，才能相加。GPU 两次都是 6.3 ms，所以先不看 kernel。真实的分段案例见原文提示块：vLLM 2024 年的 HTTP 33%、调度 29%、GPU 38%，那是 v0.6.0 之前的版本。
</aside>

<!-- v -->

### 三种对照各看得出什么

![三种对照各看得出什么](/img/in-post/performance-diagnosis-bounds-and-elimination-three-controls.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
跨机器看不出全体一起慢；跨时间要有过去的数据；只换一个变量最费事，也最强。先用前两种把嫌疑减到两三个，再逐个换。
</aside>

<!-- v -->

### 看着正常，什么也没排除

| 看着正常的数 | 被它盖住的 | 换成看什么 |
|---|---|---|
| GPU 利用率 100% | 等通信、降频 | SM 活跃度、功率、频率 |
| 一步时间的平均值 | 每 100 步停 4 s | 每一步的值 |
| 容器用 6 核，限 6 核 | 周期后半段全体停住 | `nr_throttled` |
| 网络没有丢包 | 收包中断占了通信线程的核 | 软中断在哪个核 |

**指标的粒度比问题粗时，「正常」没有意义**

<aside class="notes" markdown="1">
瞬时指标的采样间隔不能大于现象时长；累计计数器不会漏，但看不到形状。想查已经过去的那一刻，要事先开着持续剖析（例如 Parca Agent），拿两段时间相减。
</aside>

---

## 02 · 训练变慢：先看形状，再比 rank

**每一步都要等齐，通信最短的那个才是慢的**

![前向之后要等齐 8 个 rank：等得最少的那个才是慢的](/img/in-post/slow-training-from-step-time-to-root-cause-8-ranks.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /slow-training-from-step-time-to-root-cause.html。
rank 1 到 7 的通信都「变长」了 7 ms（示意的数），只看它们会以为网络有问题；真正慢的是 rank 0，它的通信反而最短。总是同一个慢查机器，每次换一个查数据和代码，全体一样慢和过去比。
</aside>

<!-- v -->

### 六种曲线形状

![每一步的吞吐，六种形状](/img/in-post/slow-training-from-step-time-to-root-cause-shapes.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
形状对照来自 Imbue 训练 70B 的公开记录。它是一个集群的经验，用来决定先查什么，不用来下结论。
</aside>

<!-- v -->

### 四个方向在时间线上的样子

![同样的 4 个 kernel 加一次通信，四种慢法在 GPU 时间线上的样子](/img/in-post/slow-training-from-step-time-to-root-cause-four-directions.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
空隙在两步之间是数据，在 kernel 之间是主机；没有空隙而 kernel 变长是计算。要抓慢的那个 rank 和一个正常的 rank，不要只抓 rank 0。启动时打开 PyTorch 2.16.0 的调试服务，就不用停任务：向这两个 rank 的服务各发一次 torch_profile 请求。
</aside>

<!-- v -->

### SmolLM3：两个原因叠在一起

![SmolLM3：每次试验的四个变量和结果](/img/in-post/slow-training-from-step-time-to-root-cause-smollm3-variables.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
384 张 H100，启动几小时后吞吐反复陡降。第一个原因是数据被挪到对象存储，换成本地盘后读延迟尖峰消失，陡降还在。单机也能复现，排除硬件和网络；只改总步数，陡降跟着变；换掉加载器，恢复。教训：修好一处要重新核对证据，不要假设剩下的还是同一个原因。
</aside>

---

## 03 · 推理变慢：先算这一步该多久

**活变多了就限流，活没变才查机器**

![同样看到一步变长，先算它该多长](/img/in-post/slow-inference-from-ttft-and-tpot-to-root-cause-expected-step.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /slow-inference-from-ttft-and-tpot-to-root-cause.html。
每步的 token 数和运行中的请求都没变，一步却变长，是同样的活变慢了，加机器没有用。接着看 SM 活跃度：低了查主机，不低查 kernel、频率和同一张卡上的别的进程。
</aside>

<!-- v -->

### 每个指标从哪里量到哪里

![一个请求经过的进程，以及每个指标从哪里量到哪里](/img/in-post/slow-inference-from-ttft-and-tpot-to-root-cause-request-lanes.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
inter_token_latency 在引擎进程里记，API 进程往外发得慢，它看不出来。所以要同时有客户端和引擎两份数。
</aside>

<!-- v -->

### 两种容易看错的情况

| 看到的 | 容易以为 | 其实 | 看哪个数 |
|---|---|---|---|
| PD 分离，D 的排队变长 | 名额不够 | 在等 KV 传过来 | `num_requests_kv_fetch_by_stage` |
| TPOT 变长，token 间隔不变 | 网关慢 | 投机解码每步产出变少 | 1 + 接受数 ÷ 草稿次数 |

<aside class="notes" markdown="1">
D 开始取 KV 时请求仍在等待队列里，KV 到齐后被调度才算排队结束。inter_token_latency 每一步记一次，不管这一步出了几个 token；一步 12 ms，每步从 3.4 个 token 降到 1.8 个，TPOT 从 3.5 ms 变成 6.7 ms（示例）。
</aside>

<!-- v -->

### #49460：配额用完，全体停住

![容器限 6 个核时，配额在一个周期里怎样用完](/img/in-post/slow-inference-from-ttft-and-tpot-to-root-cause-cfs-quota.svg){: style="max-height: 400px"}

**配额是编译线程用掉的，这一条维护者没有确认**

<aside class="notes" markdown="1">
观察到的事实：token 间隔 7–9 ms 变成 68–93 ms，没有排队，KV 32%，SM 活跃度 7%–12%，限流比例约 1.00。
提交者的判断：编译语法的线程池按整机 172 核开了 86 个线程。截至 2026 年 12 月 issue 没有关闭，也没有维护者确认；缺的是「只限制编译线程数（包括每次编译再开的线程），再测一次」。
图里的 7 ms 用完、停 93 ms 是本文的推算。修复 PR #49461 还没有合并；它的实测里，线程池从 86 降到 8，限流只少了 16%，因为每次编译内部还会开线程。
</aside>

<!-- v -->

### 本文复现：停多久和推算一致

| 占 CPU 的进程 | 推算：8 ms + 停顿 | 配额 2 核的 P99 | 不限配额的 P99 |
|---:|---:|---:|---:|
| 0 | 8 ms | 9.8 / 10.3 ms | 9.5 / 8.9 ms |
| 3 | 41.3 ms | 43.4 / 43.7 ms | 9.4 / 8.6 ms |
| 4 | 58.0 ms | 59.8 / 59.9 ms | 8.4 / 9.3 ms |
| 6 | 74.7 ms | 77.8 / 76.0 ms | 8.3 / 9.8 ms |

**P50 一直是 8.1 ms，只看它发现不了**

<aside class="notes" markdown="1">
8 核虚拟机，容器限 2 核，模拟的引擎每步 1 ms CPU 加 7 ms 等待，跑了两遍。去掉配额就恢复，说明慢在配额，不在抢核。它验证的是「配额用完，引擎跟着停」，没有验证 #49460 里用掉配额的就是编译线程。
</aside>

---

## 04 · 卡住与抖动：证据要事先存好

**最能说明问题的三样，都跟着进程一起消失**

![从卡住开始，每种证据还能取多久](/img/in-post/hangs-and-intermittent-stalls-evidence-lifetime.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /hangs-and-intermittent-stalls.html。
启动任务前：通信记录写到共享盘，打开调试服务，每个 rank 一份日志，能取调用栈，内核日志存盘。PyTorch 2.16.0 的默认后端只在超时的 rank 上写通信记录，最先停下的那个不会超时，它的那份正好缺掉。超时的次序：通信超时 < 任务级超时 < 平台重启。
</aside>

<!-- v -->

### 沿着「谁在等谁」走到头

![卡住时，8 个 rank 各自最后发起和最后完成的通信序号](/img/in-post/hangs-and-intermittent-stalls-last-seq.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
构造的例子。去同一个通信组里找序号比自己小的成员，一直走到没有在等任何通信的 rank，它最先停下。这里是 rank 6。走成一个圈，说明两个 rank 以相反的次序发起了通信，是代码问题。
</aside>

<!-- v -->

### 日志可能指错人

![19:06 到 19:21，三台机器都在训练](/img/in-post/hangs-and-intermittent-stalls-heartbeat.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
这个 192 卡的案例不是卡住：训练一直在走，是心跳机制误判它崩溃，把它停掉。用 GPU 功率核对：它不经过出问题的协调服务。另外，看到 Xid 也不等于卡坏了，13、31 多半是程序错误，79、48、95 这类才隔离节点。
</aside>

<!-- v -->

### 偶发的停顿，规模大了就是一直慢

![一步里至少有一个 rank 停住的概率](/img/in-post/hangs-and-intermittent-stalls-amplify.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
假设每个 rank 每 10 分钟停一次、一步 5 s：512 个 rank 时一步受影响的概率约 98.6%。让大家同时停，代价回到一个 rank 的水平，统一做垃圾回收就是这个道理。
</aside>

---

## 05 · 性能回归：时间吻合只是嫌疑

**同一条分界线上，变的不止 torch 一样**

![同一条分界线上变了三样东西](/img/in-post/performance-regressions-bisection-and-prevention-changed-together.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /performance-regressions-bisection-and-prevention.html。
vLLM #52630：向量模型吞吐从 3092 降到 2458，标题写「从 torch 2.11 开始」。先在同一台机器上重测旧版本，得到 3131，和 3092 相差 1.3%，说明环境没变。再一次只换回一个部件。
</aside>

<!-- v -->

### #52630 没有结论

![固定 vLLM 的提交，只换 torch](/img/in-post/performance-regressions-bisection-and-prevention-torch-only.svg){: style="max-height: 230px"}

| 嫌疑 | 状态（截至 2026 年 12 月） |
|---|---|
| torch 2.11 | 在另一台机器上排除 |
| 单线程的前后处理 | 三次结果波动 20%，分不出来 |
| 每一步的 token 上限 | 只在 RTX 3090 上测过，调大后快约 7% |
| 提交者那种机器特有的问题 | 没有测 |

<aside class="notes" markdown="1">
只换 torch 的对照在 SXM 版 H100 上做，提交者用的是 PCIe 版，所以没有排除「只在那种机器上慢」。issue 没有关闭，也没有二分过。
</aside>

<!-- v -->

### 三种结论，不是两种

![三种结论：退化、没有退化、分不出来](/img/in-post/performance-regressions-bisection-and-prevention-verdicts.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
算出变化的 90% 区间，和门槛比。整段低于门槛是退化，整段高于是没有退化，跨在上面就是分不出来，要加测或降低波动。区间由本文按 issue 公布的原始数据计算。
</aside>

<!-- v -->

### 二分：一次判错，结论就错

![二分的过程，以及一次误判的后果](/img/in-post/performance-regressions-bisection-and-prevention-bisect.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
500 个提交约 9 次；每次错 5%，9 次全对只有 63%。结束以后把找到的提交和前一个提交交替复测。
</aside>

<!-- v -->

### 每次只慢 1%，要和固定的基线比

![每个版本慢 1%，两种比法](/img/in-post/performance-regressions-bisection-and-prevention-slow-drift.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
门槛 L 由波动和次数决定：n ≈ 2 × (3.3 × CV ÷ L)²，能可靠发现的退化是门槛的 2 倍。门槛小一半，次数变成 4 倍，所以降低波动比增加次数划算。
</aside>

---

## 贯穿线：五个案例，同一条路

![五个案例的同一条排查路线](/img/in-post/performance-diagnosis-series-recap-and-self-test-cases.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
红色的两个没有走到底：#49460 只确认到配额用满，#52630 截至 2026 年 12 月没有结论。引用时分三类：观察到的事实、别人的判断、自己的推算。
</aside>

---

## 贯穿线：谁在等谁

| 哪里 | 显出慢的 | 真正慢的 |
|---|---|---|
| 训练的一步 | 通信变长的那些 rank | 通信最短的那个 rank |
| GPU 和 CPU | 空着的 GPU | 排下一步的 CPU |
| 卡住的通信 | 报超时的 rank | 没有在等、什么都不报的 rank |
| 共用一张卡 | 每个 kernel 都慢的训练 | 旁边闲置的推理进程 |

**显出慢的和真正慢的，往往不是同一个**

<aside class="notes" markdown="1">
看到一处慢，先问它在等谁。最后一行是 EROICA 论文的案例：闲置的推理进程把通信从 Gloo 换成 NCCL，和训练抢 GPU，一步从约 22 s 变成约 26 s，查了一个月。
</aside>

---

## 常见误区

- 「GPU 利用率 100%，瓶颈在 GPU」：等通信时也是 100%
- 「改完变快了，根因就找对了」：要和改之前的预测对得上
- 「限流和变慢同时出现，就是它引起的」：只说明相关
- 「卡住了，先重启」：调用栈和通信记录都会丢
- 「看到 Xid 就是卡坏了」：先按编号分类
- 「别人机器上没复现，就没问题」：只比同一台机器上的数

<aside class="notes" markdown="1">
出处见总结篇的误区表：/performance-diagnosis-series-recap-and-self-test.html。
</aside>

---

## 下一步

- **现在就能做**：算出自己任务一步该多久，存下来
- **下次启动任务之前**：过一遍 04 的采集清单
- **下次升级之前**：旧版本先测 5 次，记下波动
- **检验自己**：总结篇的三道题，只给现象，写出排查记录

<aside class="notes" markdown="1">
总结与通关自测：/performance-diagnosis-series-recap-and-self-test.html。找到坏节点以后怎样隔离、修复、放回，见《集群可靠性》：/cluster-reliability-gpu-node-lifecycle.html。
</aside>
