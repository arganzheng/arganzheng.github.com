---
layout: post
series: performance-diagnosis
title: "全栈性能诊断（03）：推理变慢——从 TTFT 和 TPOT 追到根因"
subtitle: "Slow Inference: From TTFT and TPOT to Root Cause"
tags: [性能诊断, vLLM, Inference, 可观测, AI, AI-Infra]
catalog: true
date: 2026-10-11
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文引用的是 vLLM v0.35.0。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

一个 vLLM 服务跑在 Kubernetes 上，平时每 7 到 9 ms 出一个 token。某个时刻来了 8 到 25 个要求按 JSON schema 输出的请求，间隔涨到 68 到 93 ms，P99 从 9.9 ms 涨到 196 ms。这时没有请求在排队，KV 池只用了 32%，也没有抢占；GPU 的 SM 活跃度只有 7% 到 12%。

> **没有排队，KV 也有余量，GPU 还闲着，时间去了哪里？[^q0]TTFT 或 TPOT 变差时，怎样一路追到排队、prefill、KV、主机或 kernel？[^q1]**

案例是 vLLM 的公开 issue [#49460](https://github.com/vllm-project/vllm/issues/49460)。提交者判断的原因是：引擎按整台机器的 172 个核建了 86 个编译线程，而容器只允许用 6 个核。这个判断还没有得到维护者确认，本篇会讲怎样自己验证。

## 一、总览

本篇沿着请求走的方向查。先确定慢在引擎外还是引擎内，再看请求是在等还是在算；如果在算，拿一步的理论时间和实际时间比；一步确实偏慢，再按 GPU 是空着还是忙着分成两个方向。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：从请求的外面往里查，到一步，再到主机或 kernel
flowchart TB
    subgraph REQ["请求的时间花在哪（第二、三章）"]
        direction TB
        C2["<b>给延迟分段（第二章）</b><br/>• 客户端、网关、引擎各占多少<br/>• PD 分离时多一段：等 KV 传到 decode 实例<br/>• 全部实例慢，还是只有一个慢"]
        C3["<b>排队与 KV（第三章）</b><br/>• 请求在等，还是已经在算<br/>• 名额、每步预算、KV 池碰到了哪个"]
        C2 -->|"时间花在引擎里"| C3
    end
    C4["<b>prefill 和 decode 的一步该多快（第四章）</b><br/>• prefill 按计算量算，decode 按读取的字节算<br/>• 活变多了，还是同样的活变慢了，用引擎自带的估算分清<br/>• 一步没变慢、每步产出变少：投机解码接受率下降"]
    BR["<b>同样的活变慢了：看 GPU 忙不忙（第五、六章）</b><br/>• GPU 空着：主机（第五章）<br/>◦ CPU 配额、分词、结构化输出、垃圾回收<br/>• GPU 忙着：kernel 与硬件（第六章）<br/>◦ 换了实现、没走编译、降频、同卡有别的进程"]
    C7["<b>完整走一遍 #49460（第七章）</b><br/>• 从 TPOT 查到 CPU 配额<br/>• 用哪个数能证明，改完该变成多少<br/>• 只限线程池不够：上游的实测和本文的复现"]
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
| 二 | 给延迟分段 | 客户端看到的 TTFT 和引擎记录的差多少<br/>TTFT 和 TPOT 各由哪几段组成<br/>同一时刻比较各个实例<br/>PD 分离时，等 KV 的时间记在哪里 | 引擎记录的 token 间隔从 7–9 ms 涨到 68–93 ms，慢在引擎里 |
| 三 | 排队与 KV | 哪几个指标能证明「没有在等」<br/>前缀命中率下降为什么表现成 prefill 变慢<br/>碰到上限时转去《线上调优》 | 等待 0、KV 32%、无抢占，排除 |
| 四 | prefill 和 decode 的一步该多快 | 用这一步的 token 数和请求数算理论时间<br/>请求变多、上下文变长，一步本来就该变慢<br/>用 vLLM 自带的估算看每步该读多少字节<br/>投机解码：一步没变慢，TPOT 也会变长 | 只有 7 到 8 个请求在跑，不像是活变多了 |
| 五 | GPU 空着：主机 | 一步里 CPU 要做的事，谁会挡住下一步<br/>容器的 CPU 配额用完会怎样<br/>分词、结构化输出、日志、垃圾回收各留下什么痕迹 | SM 活跃 7%–12%，配额几乎每个周期都用完 |
| 六 | GPU 忙着：kernel 与硬件 | 实际跑的是哪个 kernel<br/>没走编译、调优配置没找到、形状没对齐<br/>频率、功耗、同一张卡上的别的进程 | GPU 闲着，不走这个方向；用另外的公开例子讲 |
| 七 | 完整走一遍 | 每一步的证据和排除的内容<br/>86 个线程抢 6 个核的推算，上游的实测，本文的复现<br/>怎样验证，怎样临时缓解 | 从 TPOT 查到编译线程池 |
| 八、九 | 小结与自测 | 一张从指标到方向的对照表 | |

Table: 本文的章节安排

查询里的指标名对照过 vLLM v0.35.0 和 dcgm-exporter 4.10.0 的源码。脚本验证到下面这一步：

| 脚本 | 验证到哪一步 | 还没有验证的 |
|---|---|---|
| CPU 配额复现（第七章第 3 节） | 在 8 核的 Linux 虚拟机上，用 Docker 跑了两遍 | 真的 vLLM；8 个以上的编译进程 |
| 两组只差 schema 的请求（第七章第 4 节） | 对着假的 HTTP 服务跑通，两组的 schema 一组相同、一组各不相同 | 真的 vLLM 服务 |

Table: 本文的脚本各自验证到哪一步

这个案例里的信息分三类：指标数字是 issue 给出的；「编译线程用掉了配额」是提交者的判断；「配额周期让间隔变成 68 到 93 ms」是本文的推算。

### 2. 本篇接在哪里

- 从症状找到该调的参数，见[《线上调优》](/tuning-from-symptoms-to-parameters.html#三从症状定位到限制)。那一篇查到碰上了哪道限制为止，本篇第三章引用它的结论，第四章起讲四道限制都没碰到的情况。
- 指标的定义和压测的办法，见[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html#二一个请求等了多久)。
- 一个请求经过网关和引擎的 trace，见[《GPU 利用率》](/gpu-utilization-where-did-fifty-points-go.html#4-trace这一个请求为什么慢)。
- 怎样确认实际跑的是哪个 kernel，见[《算子的运行时与排障》](/operator-runtime-and-troubleshooting.html#八确认实际跑的是谁)；本篇第六章讲什么时候该去查它。

## 二、给延迟分段

### 1. 每个指标从哪里量到哪里

一个请求依次经过客户端、网关、vLLM 的 API 进程、引擎进程，最后才到 GPU。API 进程负责收请求、分词和把结果发出去；引擎进程负责决定每一步算哪些请求。它们是两个进程，各有各的时钟和各自的指标：

![一个请求经过的进程，以及每个指标从哪里量到哪里](/img/in-post/slow-inference-from-ttft-and-tpot-to-root-cause-request-lanes.svg)

四个指标的起止（vLLM v0.35.0）：

| 指标（省略 `vllm:` 前缀和 `_seconds` 后缀） | 从 | 到 | 谁的时钟 |
|---|---|---|---|
| `time_to_first_token` | API 进程收到请求，还没有分词 | API 进程处理第一个 token | API 进程 |
| `request_queue_time` | 进入引擎的等待队列 | 第一次被调度 | 引擎进程 |
| `request_prefill_time` | 第一次被调度 | 引擎拿到第一个 token | 引擎进程 |
| `inter_token_latency` | 引擎拿到上一个 token | 引擎拿到这一个 token | 引擎进程 |

Table: 四个延迟指标的起止

最后一行有个容易踩的地方：**token 间隔是在引擎进程里记的**。API 进程来不及往外发，用户看到的字一卡一卡，这个指标仍然正常。

### 2. 慢在引擎外还是引擎内

所以要同时有两份数：客户端量的和引擎记的。客户端用 `vllm bench serve` 从网关外面和 Pod 里面各打一次，引擎的数从 Prometheus 取。对照着看：

| 客户端 | 引擎指标 | 慢在哪里 | 接着查 |
|---|---|---|---|
| 首 token 慢 | `time_to_first_token` 正常 | 网关、网络，或者 API 进程还没有接到请求 | 从 Pod 里直接打一次，跳过网关 |
| 首 token 慢 | 总的慢，排队和 prefill 都不慢 | API 进程：分词、处理图片、套模板 | 第五章 |
| 首 token 慢 | 排队或 prefill 慢 | 引擎进程里 | 第三章、第四章 |
| TPOT 变长 | `inter_token_latency` 正常，开着投机解码 | 不是变慢，是每一步产出的 token 少了 | 第四章第 5 节 |
| 一字一字地卡 | `inter_token_latency` 正常 | API 进程往外发得慢，或者网关在攒包 | 第五章；查网关的缓冲设置 |
| 一字一字地卡 | `inter_token_latency` 也高 | 引擎的每一步都慢 | 第四章 |

Table: 客户端和引擎的数对照，慢在哪一段

首 token 时间怎样拆成三段、用什么查询，见[《诊断方法》](/performance-diagnosis-bounds-and-elimination.html#3-推理的一个请求怎样分)。

#49460 属于最后一行：引擎自己记的间隔从 7–9 ms 涨到 68–93 ms，慢在引擎里，和网关无关。

### 3. 全部实例慢，还是只有一个慢

有多个副本时，先按实例分开看，这一步只要改一下查询：

```promql title="同一时刻比较各个实例的 token 间隔"
sum by (pod) (rate(vllm:inter_token_latency_seconds_sum[1m]))
/
sum by (pod) (rate(vllm:inter_token_latency_seconds_count[1m]))
```

- **只有一个慢**：先看它分到的请求是不是更多、更长。负载一样还慢，就查那台机器：频率、同机的别的进程、CPU 配额。
- **全部一起慢**：先看请求的长度分布有没有变，再看最近发布了什么。换了版本以后全部变慢，见[《性能回归》](/performance-regressions-bisection-and-prevention.html)。
- **慢的实例一直在换**：看它们收到了什么样的请求。

### 4. PD 分离时多出来的一段：等 KV

PD 分离把 prefill 和 decode 放到两组实例上，下面叫 P 和 D。以 vLLM 的 NIXL 连接器和它的示例代理为例：P 算完 prompt，D 把 KV 取过来，再由 D 产出客户端看到的第一个 token。所以首 token 时间多了一段「等 KV」，而且要看两组实例的指标。

这一段最容易看错的地方是，它在 D 上**记成了排队**。D 为请求留好 KV 块、开始取 KV 时，请求仍然在等待队列里；KV 到齐，下一次被调度，才算排队结束。D 上的 `request_queue_time` 变长，可能根本没有人在抢名额。要这样分开看：

```promql title="在 D 上看：在等名额，还是在等 KV"
vllm:num_requests_waiting_by_reason{reason="capacity"}               # 等名额或 KV 块
vllm:num_requests_kv_fetch_by_stage{stage="waiting_to_start"}        # 要取 KV，还没有开始
vllm:num_requests_kv_fetch_by_stage{stage="in_progress"}             # 正在取
vllm:num_requests_kv_fetch_by_stage{stage="completed_waiting"}       # 取完了，等下一次调度
# 平均每次传输多久、多少字节
rate(vllm:nixl_xfer_time_seconds_sum[5m]) / rate(vllm:nixl_xfer_time_seconds_count[5m])
rate(vllm:nixl_bytes_transferred_sum[5m]) / rate(vllm:nixl_bytes_transferred_count[5m])
```

| 哪个数高 | 时间花在哪 | 接着查 |
|---|---|---|
| `capacity` | D 没有名额或 KV 块 | D 的 KV 用量、运行中的请求数，见第三章 |
| `waiting_to_start` | 还没有轮到它开始取 | KV 块或名额不够，或者设了每一步最多新开始几个的上限（`max_async_kv_loads_per_step`） |
| `in_progress` | 正在传 | 用下面的算法，看传输时间合不合理 |
| `completed_waiting` | KV 到了，D 还没有算它 | D 的一步太长，见第四章 |
| 都不高，客户端仍然慢 | P 的排队和计算，或者代理 | 在 P 上按本章前三节再查一遍 |

Table: 首 token 变慢时，在 D 上怎样分段

传输该多久也能先算。Llama 3 8B 每个 token 的 KV 是 131 KB，1,024 个 token 是 134 MB；一张单向 50 GB/s 的网卡，最少要 2.7 ms。量到 30 ms，就不是数据量的问题，去查小片段太多、拓扑和提交延迟。症状和指标的完整对照见[《线上调优》](/tuning-from-symptoms-to-parameters.html#4-pd-分离部署的症状)。

> [!NOTE] 也有让 P 先返回第一个 token 的做法
> 那样首 token 时间里看不到传输，等待会出现在第一个和第二个 token 之间。先弄清自己的代理用的是哪一种，见[《PD 分离》](/prefill-decode-disaggregation.html#2-p-算到哪里d-从哪里接首-token-由谁产生)。

## 三、排队与 KV

### 1. 请求在等，还是已经在算

一个请求进了引擎，只有两种状态：在等待队列里，或者在运行队列里。在等，时间花在排队上，GPU 快不快都没用；在算，才轮到看每一步的时间。

让请求等的限制有四道：能同时处理的请求数、每一步能处理的 token 数、KV 池的大小、请求总长度。撞上哪一道、先调哪个参数，[《线上调优》](/tuning-from-symptoms-to-parameters.html#三从症状定位到限制)已经讲完。本篇只需要一组数来判断要不要转过去：

```promql title="有没有碰到限制：五个数"
vllm:num_requests_waiting                                   # 在等的请求；长期大于 0 就转去《线上调优》
vllm:num_requests_waiting_by_reason{reason="capacity"}      # 其中因为放不下而等的
vllm:num_requests_waiting_by_reason{reason="deferred"}      # 其中因为别的条件没好而等的，例如语法还没编译完
vllm:kv_cache_usage_perc                                    # KV 池用量，0 到 1
rate(vllm:num_preemptions_total[5m])                        # 抢占：大于 0 就有请求被中途赶出去
```

看这几个数要用时间序列，不要只看当前值。突发只持续十几秒，过后再看，每一项都是 0。

### 2. 前缀命中率下降，表现成 prefill 变慢

有一种情况既不排队也没有碰上限制，首 token 时间却涨了：以前能复用的前缀，现在每次都要重算。

原因通常不在引擎，而在请求的开头变了，例如系统提示里加了当前时间。判断它只要一个比值：

```promql title="前缀缓存命中率"
rate(vllm:prefix_cache_hits_total[5m]) / rate(vllm:prefix_cache_queries_total[5m])
```

命中率从 80% 掉到 0，要计算的 prompt token 变成原来的 5 倍，prefill 也跟着变长。这是「活变多了」，不是「变慢了」，下一章的方法能把它们分开。

### 3. 例子：四道限制都没碰到

#49460 的这几个数是：等待 0，KV 用量 32%，没有抢占，运行中的请求 7 到 8 个。四道限制都很远。照《线上调优》的排查图走到这里，图上没有对应的方框：token 间隔的均值高，按图要减少名额，可一共只有 8 个请求在跑。

所以接下来不再看参数，看一步本身。

## 四、prefill 和 decode 的一步该多快

### 1. 一步的时间怎样估

引擎每一步做两种活：给一批正在生成的请求各出一个 token（decode），再读一段新 prompt（prefill）。两种活受限的地方不同：

- **decode 看要读多少字节**。每一步都要把权重读一遍，再读每个请求的 KV。请求越多、上下文越长，读的 KV 越多。
- **prefill 看要算多少**。时间基本和这一步读的 prompt token 数成正比。

合起来：

$$
t_{\text{一步}} \approx \max\left(\underbrace{\frac{\text{权重字节} + \text{KV 字节}}{\text{显存带宽}}}_{\text{decode 主要看这一项}},\ \underbrace{c_1 \times n}_{\text{prefill 主要看这一项}}\right) + c_2 \times n + \text{固定开销}
$$

$$n$$ 是这一步送进模型的全部 token，$$c_1$$、$$c_2$$ 是每个 token 的计算时间和卡间通信时间。读显存和计算同时进行，取较长的那个。有大段 prompt 时，式子就是 $$(c_1 + c_2) \times n$$ 加固定开销，压测一次就能量出来。[《线上调优》](/tuning-from-symptoms-to-parameters.html#四动手之前先算账)对 Llama 3 70B、8 张 H100 的估算是：64 个请求一起生成约 11 ms，$$c_1 + c_2$$ 约 45 µs，固定开销约 3 ms。

### 2. 分清活变多了，还是同样的活变慢了

![同样看到一步变长，先算它该多长](/img/in-post/slow-inference-from-ttft-and-tpot-to-root-cause-expected-step.svg)

第二行和第三行都比平时慢，处理办法完全相反。第二行要限制每一步读多少 prompt，或者加机器；第三行加机器没有用，要去查为什么同样的活多花了两倍时间。

「这一步做了多少活」也有指标：

```promql title="平均每一步做多少活、花多久"
# 每一步处理的 token 数（prefill 加 decode）
rate(vllm:iteration_tokens_total_sum[1m]) / rate(vllm:iteration_tokens_total_count[1m])
# 每秒走几步；忙的时候，倒数就是一步的平均时间
rate(vllm:iteration_tokens_total_count[1m])
# 同时在跑的请求
avg_over_time(vllm:num_requests_running[1m])
```

把变慢前后的三个数放在一起：每步 token 数和运行中的请求都没变，每秒步数却掉了，就是同样的活变慢了。

### 3. 让 vLLM 自己估算每步该做多少

上面的公式要自己数权重和 KV 的字节。vLLM 能替你数：启动时加 `--enable-mfu-metrics`（默认关），它在调度每一步时，按模型配置和这一步的请求，累加三个估算值：每张卡该做的浮点运算、该读和该写的显存字节。

```promql title="平均每一步该读多少、该算多少（每张卡，估算值）"
# 每一步该读的字节数；除以显存带宽，就是一步的下界
rate(vllm:estimated_read_bytes_per_gpu_total[1m]) / rate(vllm:iteration_tokens_total_count[1m])
# 每一步该做的浮点运算；除以峰值算力，是另一个下界
rate(vllm:estimated_flops_per_gpu_total[1m]) / rate(vllm:iteration_tokens_total_count[1m])
```

举一个数：Llama 3 8B（FP16）、1 张 H100，64 个请求都在生成，上下文各 2,000 个 token。

| 要读的 | 怎么算 | 字节 |
|---|---|---:|
| 权重 | 75 亿个参数 × 2 B（词表的嵌入只查几行，不算） | 15.0 GB |
| KV | 64 × 2,000 × 131 KB | 16.8 GB |
| 合计 | | 31.8 GB |

Table: 一步要读多少字节

31.8 GB ÷ 3.35 TB/s ≈ 9.5 ms，是这一步的下界。变慢以后再看同一个查询：

- 每步该读的还是 31.8 GB 左右，每秒步数却掉了一半：同样的活变慢了。
- 每步该读的涨到 60 GB：活变多了，再看是请求变多，还是上下文变长。

**它是按配置推算的，不是量出来的**。GPU 降频、kernel 换了实现，这三个值都不会变。这正是它的用处：它说「该做多少」，另外的指标说「花了多久」，两个放在一起才能分清。

### 4. 没有理论值时，和自己比

$$c$$ 和 decode 的时间都没有量过，也没有打开估算指标，仍然能判断。找一段以前的时间，每步 token 数和运行中的请求数跟现在接近，比那时候的 token 间隔。做成一张散点图更清楚：横轴是每步 token 数，纵轴是一步的时间，每分钟一个点。活变多，点沿着原来的线往右上走；变慢，点离开这条线往上抬。

#49460 只给了变慢时的请求数：7 到 8 个。这么小的批本来就该很快，间隔却是 68–93 ms，平时是 7–9 ms，所以更像同样的活变慢了。issue 没有给平时的请求数，严格说还缺这一个对照。

### 5. 一步没有变慢，TPOT 却变长：投机解码

前面都默认一步给每个请求出一个 token。打开投机解码以后不是这样：先由一个便宜的草稿模型猜几个 token，大模型一次验证，接受其中的前几个，再加上自己算的一个。所以：

$$
\text{TPOT} \approx \frac{t_{\text{一步}}}{1 + \text{平均每次接受的草稿 token 数}}
$$

分子没有变，分母变小，TPOT 一样会变长。例如每次猜 4 个，一步 12 ms（示例）：

| | 平均接受几个 | 每步产出 | 一步 | TPOT |
|---|---:|---:|---:|---:|
| 平时 | 2.4 | 3.4 | 12 ms | 3.5 ms |
| 变慢以后 | 0.8 | 1.8 | 12 ms | 6.7 ms |

Table: 接受的 token 变少，TPOT 怎样变长（示例）

这种情况有一个明显的特征：**引擎的 `inter_token_latency` 不动，客户端的 TPOT 变长**。vLLM 每一步给每个请求记一次间隔，不管这一步出了几个 token；`request_time_per_output_token` 才是按 token 数平均的。直接看接受率：

```promql title="投机解码：每步产出多少，接受率多少"
# 平均每步产出的 token 数（含大模型自己的一个）
1 + rate(vllm:spec_decode_num_accepted_tokens_total[5m]) / rate(vllm:spec_decode_num_drafts_total[5m])
# 接受率
rate(vllm:spec_decode_num_accepted_tokens_total[5m]) / rate(vllm:spec_decode_num_draft_tokens_total[5m])
# 按位置看：第 1 个草稿 token 就常被拒，还是只有后面的被拒
sum by (position) (rate(vllm:spec_decode_num_accepted_tokens_per_pos_total[5m]))
```

接受率下降，通常是这几件事之一：

- **请求变了**：从写代码变成开放聊天，或者温度调高了。草稿更难猜中。
- **大模型换了，草稿没有跟着换**：例如微调后上线了新权重，草稿还是照旧模型训练的。
- **草稿 token 数调大了**：平均接受的个数没有增加，比例自然下降；这时 TPOT 不一定变长，要看第一个查询。

验证只要一个变量：同样的负载，关掉投机解码再测一次。关掉反而更快，就先关掉或少猜几个，再去处理草稿。什么条件下投机解码划算，见[《投机解码：草稿、接受率与树》](/speculative-decoding-drafters-acceptance-and-trees.html#八何时投机反而变慢)。

### 6. 下一个岔路：GPU 忙不忙

同样的活变慢，接着看 GPU 的 SM 活跃度，它是 SM 上有活干的时间占比：

- **比平时低**：kernel 之间有空隙，GPU 在等。去第五章查主机。
- **和平时一样高，或者更高**：GPU 一直在算，但算得慢，或者在算别的东西。去第六章。

这个指标在 dcgm-exporter 4.10.0 里叫 `DCGM_FI_PROF_SM_UTIL_RATIO`（以前叫 `DCGM_FI_PROF_SM_ACTIVE`），默认的指标文件里是注释掉的，要自己打开。临时查可以直接在机器上读：

```bash title="每秒读一次 SM 活跃度和显存带宽利用率"
dcgmi dmon -e 1002,1005 -d 1000      # 1002 是 SM 活跃度，1005 是显存带宽利用率
```

`nvidia-smi` 的 GPU 利用率不能代替它：只要有一个 kernel 在跑，哪怕只用了一个 SM，它也显示 100%。

## 五、GPU 空着：主机

### 1. CPU 供不上，GPU 就空等

GPU 每一步算什么，由 CPU 上的调度器决定。vLLM 默认提前排好下一步，让 CPU 排的时间和 GPU 算的时间重叠：

![引擎一步里 CPU 和 GPU 的配合](/img/in-post/slow-inference-from-ttft-and-tpot-to-root-cause-cpu-gpu.svg)

两者重叠，所以一步取 max(CPU, GPU)。CPU 从 5 ms 涨到 15 ms，用户感觉不到；从 15 ms 再往上，每多 1 ms，每个 token 就多 1 ms。这也解释了为什么这类问题往往突然出现：之前一直有余量，用完了才看得见。

小模型更容易碰到。模型越小，GPU 一步越快，留给 CPU 的时间越少。

### 2. 容器的 CPU 配额

Kubernetes 里给容器设 `limits.cpu: 6`，内核并不是划出 6 个核，而是限制总用时：每 100 ms 为一个周期，这个容器的所有线程加起来最多用 600 ms 的 CPU 时间。这个机制叫 CFS 带宽控制（CFS Bandwidth Control）。CFS 是内核从前的调度器，完全公平调度器（Completely Fair Scheduler）；Linux 6.6 起调度算法换成了 EEVDF，配额机制和它的名字都留了下来。

关键在于用完以后：**容器里的所有线程一起停住，等下一个周期**。不管哪个线程用掉的，负责排下一步的线程也得停。

两个后果：

- 平均值看不出问题。容器用了 6 个核，限额也是 6 个核，看着刚好。
- 线程越多，用完得越早，停得越久。

用两个文件确认，在容器里直接读：

```bash title="看配额和限流次数（cgroup v2，在容器里执行）"
cat /sys/fs/cgroup/cpu.max        # 例如 600000 100000：每 100000 微秒最多用 600000 微秒
cat /sys/fs/cgroup/cpu.stat       # nr_periods、nr_throttled、throttled_usec
sleep 10; cat /sys/fs/cgroup/cpu.stat
# 10 s 里 nr_periods 约增加 100；nr_throttled 增加了多少，就有多少个周期被限流
```

```promql title="Prometheus 里的限流比例（cAdvisor 指标）"
rate(container_cpu_cfs_throttled_periods_total{container="<容器名>"}[1m])
/
rate(container_cpu_cfs_periods_total{container="<容器名>"}[1m])
```

比例长期在 0.1 以下，影响一般不大；接近 1，说明几乎每个周期都停过。

根子往往是**程序按整台机器的核数开线程**。Python 的 `os.cpu_count()`、`multiprocessing.cpu_count()` 返回的都是整机的核数，不看容器的限额。PyTorch、OpenMP、分词器的线程池也有同样的问题。

### 3. API 进程忙不过来

API 进程做分词、套对话模板、处理图片，还要把每个 token 转成文字、包成 HTTP 响应。并发高、输出快的时候，它可能先满。

- **现象**：客户端觉得慢，引擎指标正常；或者首 token 时间很长，减去排队和 prefill 还剩一大块。
- **确认**：`py-spy top --pid <API 进程>`，看时间是不是花在分词或序列化上；再看这个进程是不是占满了一个核。
- **验证**：加 `--api-server-count 4` 再测。有好转，就是它。

启动时加了 `--api-server-count` 以后，CPU 需求也跟着涨。容器限额不变的话，可能只是把问题从「一个核满了」变成「配额用完了」。

### 4. 结构化输出

要求输出符合 JSON schema 时，引擎多做两件事，都在 CPU 上：

1. **第一次见到这个 schema，先编译成语法**。编译好的会缓存，下次直接用。
2. **每一步给每个请求算一遍哪些 token 合法**，做成掩码交给采样。

第一件慢在首 token：等编译的请求记在 `deferred` 里。第二件慢在每个 token。两件都只应该影响带 schema 的请求。

如果**不带 schema 的请求也一起变慢**，就不是结构化输出本身的代价，而是它占掉的 CPU 影响了别人。#49460 的平均 token 间隔涨到 8 到 10 倍，像是这一种，但 issue 没有把两类请求分开统计。

### 5. 垃圾回收

CPython 会定期扫描所有活着的对象，找出互相引用、已经没人用的。对象越多，扫一遍越久，扫描期间引擎进程的其他 Python 代码都要停。

长上下文让这件事变严重：每个请求的 token 列表和 KV 块列表都是 Python 对象。vLLM 的 PR [#65300](https://github.com/vllm-project/vllm/pull/65300) 量过，256 个请求、每个 128K token 时，一次完整回收要 258 到 459 ms；把这些列表移出回收范围以后是 0.1 ms。v0.34.0 起已经包含这个改动。

```bash title="让 vLLM 打印每次垃圾回收用了多久"
VLLM_GC_DEBUG=1 vllm serve <模型>
# 日志形如：GC took 45.210ms to complete. Collected … objects in GC generation 2.
```

单次几十毫秒、generation 2、和 P99 尖峰的时刻对得上，就是它。偶发停顿的完整查法见[《卡住与偶发抖动》](/hangs-and-intermittent-stalls.html)。

### 6. 四种原因各留下什么痕迹

| 原因 | 谁会变慢 | 最能说明问题的一个数 | 先试什么 |
|---|---|---|---|
| CPU 配额用完 | 容器里的所有请求 | `nr_throttled` 持续增长 | 临时加大限额；减少线程 |
| API 进程满了 | 所有请求，引擎指标正常 | API 进程占满一个核 | `--api-server-count` 调大 |
| 结构化输出的编译 | 带新 schema 的请求 | `deferred` 的等待数上涨 | 复用 schema |
| 垃圾回收 | 所有请求，偶尔一次 | 日志里 generation 2 的耗时 | 升级到 v0.34.0 以上 |

Table: 主机侧四种原因的痕迹

## 六、GPU 忙着：kernel 与硬件

### 1. 先看实际跑的是哪个 kernel

GPU 一直在算，一步还是变慢，第一个问题是：算的还是原来那个 kernel 吗？常见的是配置没有变，实现却悄悄换了：

| 发生了什么 | 怎样会发生 | 去哪里确认 |
|---|---|---|
| 没有走编译 | 有人为了排障加了 `--enforce-eager`，忘了去掉 | 启动参数；kernel 之间多出空隙 |
| 手写实现不接受这组参数，退回普通实现 | 换了量化格式或数据类型 | debug 日志里选中的实现 |
| 调优配置没有找到 | 换了 GPU 型号或模型形状，MoE 层的分块参数退回默认值 | 启动日志里有 `Using default MoE config` |
| 形状没有对齐 | 改了切分份数 | 按输入形状汇总的耗时，见[《训练变慢》](/slow-training-from-step-time-to-root-cause.html#2-只有一种-kernel-变慢看形状和实现) |

Table: 实现悄悄换掉的四种情形

每一类算子该看哪条日志、读哪个对象，见[《算子的运行时与排障》](/operator-runtime-and-troubleshooting.html#八确认实际跑的是谁)。

抓几步的时间线和以前比，最直接：

```bash title="给线上实例抓几步的 profile（启动时要先打开）"
# 启动时加 --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/tmp/prof"}'
curl -X POST http://<服务地址>/start_profile
sleep 2
curl -X POST http://<服务地址>/stop_profile
```

比两点：同名 kernel 的耗时，以及 kernel 的名字和个数。名字变了是换了实现，名字没变但每个都变长，看下一节。

### 2. 频率和功耗

所有 kernel 等比例变慢，看频率。命令和读法见[《训练变慢》](/slow-training-from-step-time-to-root-cause.html#1-全部-kernel-等比例变慢看频率)，推理有一处不同：decode 主要受显存带宽限制，SM 频率降 15%，prefill 会明显变慢，decode 的变化小得多。所以**首 token 时间变长、token 间隔基本不变**，也可能是降频，不要只往 prompt 变长上想。

### 3. 同一张卡上还有别的进程

一张卡上有两个进程时，它们轮流或同时使用 SM，各自的 kernel 都会变慢。SM 活跃度反而更高，看着像是「很忙、很健康」。

[EROICA](https://arxiv.org/pdf/2506.08528) 记录了一个很隐蔽的例子：一台机器上除了训练任务，还有几个闲置的推理进程。它们没有收到请求，但彼此一直在做同步用的集合通信。有一次改动把这个通信从 CPU 上的 gloo 换成了 GPU 上的 NCCL，从那天起它们就在抢 SM，训练的一步从约 22 s 变成约 26 s。查清楚用了一个月，经过见[《性能回归》](/performance-regressions-bisection-and-prevention.html)。

```bash title="列出这张卡上的全部进程，不只是自己的"
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
nvidia-smi pmon -c 5          # 每秒一行，看每个进程各用了多少
ps -o pid,ppid,user,lstart,cmd -p <pid>
```

在容器里执行时，可能看不到别的容器的进程，要到宿主机上查。

## 七、完整走一遍 #49460

### 1. 从 TPOT 走到 CPU

把前面几章的判断连起来：

| 步骤 | 看什么 | 看到的数 | 排除了什么 |
|---|---|---|---|
| 1 | 引擎记录的 token 间隔 | 均值 7–9 ms → 68–93 ms，P99 9.9 ms → 196 ms | 网关、网络、API 进程往外发 |
| 2 | 等待、KV、抢占 | 0、32%、无 | 四道限制 |
| 3 | 运行中的请求 | 7–8 个 | 批太大（平时的请求数没有给出） |
| 4 | SM 活跃度 | 7%–12% | kernel 变慢、降频、同卡抢占 |
| 5 | 容器的 CPU 限流 | 限流比例约 1.00，持续数分钟；只有 vLLM 的容器有 | 别的容器在抢 |

Table: #49460 的证据链（数字都来自 issue）

到第 5 步，**观察到的事实**是：CPU 配额被用满、GPU 闲着、每个 token 慢了 8 到 10 倍，三件事同时发生。

### 2. 提交者的判断

谁用掉了配额？提交者读代码找到了一处：

```python title="vllm/v1/structured_output/__init__.py（v0.35.0，节选）"
# 算掩码的线程池，有上限
max_workers = max(1, min(multiprocessing.cpu_count() // 2, 8))
self.executor_for_fillmask = ThreadPoolExecutor(max_workers=max_workers)

# 编译语法的线程池，没有上限
max_workers = max(1, (multiprocessing.cpu_count() + 1) // 2)
self.executor = ThreadPoolExecutor(max_workers=max_workers)
```

`multiprocessing.cpu_count()` 在他们的 Pod 里返回 172，是整台机器的核数，所以编译线程池有 86 个线程，而容器只能用 6 个核。每个线程编译时，xgrammar 还会再开线程（`max_threads=8`）。那批请求的 schema 各不相同，缓存全部没有命中，一起涌进了编译线程池。

这是**提交者的判断**。截至 2026 年 12 月，issue 还没有关闭，也没有维护者确认。支持它的有两点：代码确实这样写，限流也确实只出现在这个容器里。缺的是对照：issue 里没有「把线程数限制住，其他不变，再测一次」的结果。

### 3. 用配额周期解释这组数

#### 3.1 配额怎样在一个周期里用完

为什么是 68 到 93 ms，不是 20 ms，也不是 500 ms？issue 没有解释。下面是**本文的推算**：

![容器限 6 个核时，配额在一个周期里怎样用完](/img/in-post/slow-inference-from-ttft-and-tpot-to-root-cause-cfs-quota.svg)

配额是每 100 ms 发 600 ms。假如有 86 个线程同时在算，600 ÷ 86 ≈ 7 ms 就用完，剩下约 93 ms 整个容器都停着。引擎平时一步要 7–9 ms，每个周期只来得及走一步左右，token 间隔就被拉到接近一个周期。

这个推算有两个前提：

1. **机器上当时有足够多的空闲核**，让这些线程真的同时跑。172 个核的机器上只有几个 Pod 在忙，这个前提大概率成立；机器很满时，配额会用得慢一些。
2. **同时在算的线程有几十个**。86 是线程池的上限，不是实际值。8 到 25 个并发请求，每次编译最多再开 8 个线程，实际在 64 到 200 之间。

限流的次数也对得上：issue 说 17 分钟里每个 Pod 有 3,068 到 4,008 个周期被限流。17 分钟一共 10,200 个周期，占 30% 到 39%，合起来是 5 到 7 分钟，和「持续数分钟」相符。

#### 3.2 同时在算的线程数不同，停多久

线程数从几十到上百，停的时间差别不大：

| 同时在算的线程 | 多久用完 600 ms | 每个周期停多久 |
|---:|---:|---:|
| 6 | 100 ms | 0 |
| 8 | 75 ms | 25 ms |
| 16 | 37.5 ms | 62.5 ms |
| 64 | 9.4 ms | 90.6 ms |
| 86 | 7.0 ms | 93.0 ms |

Table: 6 个核的配额，不同线程数下每个周期停多久（推算）

从表里还能看出：如果只把线程池限到 8，而每次编译仍然开 8 个线程，同时在算的还可能是 64 个，每个周期照样停 90 ms。

#### 3.3 上游的实测：只限线程池不够

修复 PR [#49461](https://github.com/vllm-project/vllm/pull/49461) 里有一组实测，正好只改线程池、每次编译仍开最多 8 个线程。容器限 6.8 个核，模型是 Qwen2.5-1.5B-Instruct，8 个请求正在输出时，突然加进 25 个 schema 各不相同的请求：

| 线程池上限 | 流式输出间隔的 P99 | 每轮限流累计 |
|---:|---:|---:|
| 86 | 31.3 ms | 456 ms |
| 8 | 48.9 ms | 385 ms |
| 6 | 36.1 ms | 195 ms |
| 4 | 28.8 ms | 147 ms |

Table: 只改编译线程池的上限，间隔和限流的变化（出自 #49461，间隔是 5 轮的中位数，限流是平均值）

**说明**：

- 从 86 降到 8，限流只少了 16%，间隔没有变好。降到 6 和 4，限流才明显减少，但仍然没有消失；
- 上限是 86 时，同时在编译的只有 12 到 14 个。上限不等于实际的线程数，上面的第二个前提要靠测；
- 每轮只有 0.3 到 0.4 秒，也就是三四个配额周期，碰上周期的哪一段对结果影响很大，间隔的高低不能细比。PR 的作者也写明，这不是原来那次事故的重现。

所以改完要测，不能只看代码改了没有。

#### 3.4 本文的复现：停的时间和推算一致

3.1 的推算可以单独验证，不需要 GPU，也不需要 vLLM。做法是在一个限了 CPU 的容器里放两种进程：

- **引擎**：一个进程反复走步，每步用 1 ms 的 CPU，再睡 7 ms 代表等 GPU，平时一步约 8 ms。
- **编译**：N 个进程，一直占着 CPU。

它们共用一份配额，配额和限流都由真实的内核执行。机器是 8 核的 Linux 虚拟机（内核 6.8），配额 2 个核，每组 20 秒，跑了两遍：

| 编译进程 | 推算每个周期停多久 | 一步 8 ms 加上它 | 间隔的 P99（两遍） | 不限配额时的 P99 | P50 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 8 ms | 9.8 / 10.3 ms | 9.5 / 8.9 ms | 8.1 ms |
| 2 | 0 | 8 ms | 16.3 / 11.1 ms | 8.4 / 9.6 ms | 8.1 ms |
| 3 | 33.3 ms | 41.3 ms | 43.4 / 43.7 ms | 9.4 / 8.6 ms | 8.1 ms |
| 4 | 50.0 ms | 58.0 ms | 59.8 / 59.9 ms | 8.4 / 9.3 ms | 8.1 ms |
| 6 | 66.7 ms | 74.7 ms | 77.8 / 76.0 ms | 8.3 / 9.8 ms | 8.1 ms |

Table: 配额 2 个核时，编译进程数和引擎一步的间隔（本文实测）

**说明**：

- **慢在配额，不在抢核**。同样 6 个编译进程，去掉配额，P99 就回到 10 ms 以内。
- **P50 看不出问题**。一个周期里，配额用完之前引擎还能正常走好几步，只有跨过停顿的那一步特别长。所以 P50 一直是 8.1 ms，要看 P99。
- **限流周期的比例会误导**。2 个和 6 个编译进程，被限流的周期都是 100%，P99 却差好几倍。比例只说明停过，停了多久要看 `cpu.stat` 里的 `throttled_usec`，或者间隔的 P99。

它验证的是「配额用完，引擎跟着停」这一环，没有验证 #49460 里用掉配额的就是编译线程。那一环要在真的服务上做，见下一节。#49460 连均值都涨到 68–93 ms，因为几十个线程几毫秒就用完配额，每个周期只剩走一步左右的时间；这里最多放 6 个编译进程，均值只到 25 ms，没有重现到那个程度。

### 4. 自己怎样验证

要证明这条因果链，做下面四步。前两步确认现象，后两步是对照。

#### 4.1 限流和变慢是不是同时出现

在压测期间每秒记一次，看 `nr_throttled` 增长的时刻和 token 间隔上涨的时刻是不是同一段：

```bash title="每秒记录一次限流计数（容器里执行）"
while sleep 1; do
  echo "$(date +%T) $(awk '/nr_periods|nr_throttled|throttled_usec/{printf "%s=%s ",$1,$2}' /sys/fs/cgroup/cpu.stat)"
done | tee throttle.log
```

#### 4.2 谁在用 CPU

突发期间数正在运行的线程，再看它们的栈：

```bash title="正在运行的线程数，以及它们在做什么"
ps -eLo stat,pid,tid,pcpu,comm | awk '$1 ~ /^R/' | sort -k4 -nr | head -40
py-spy dump --native --pid <引擎进程> > stacks.txt; grep -c -i grammar stacks.txt
```

#### 4.3 只换 schema 是否相同

其他都不动，发两组请求：一组共用同一个 schema，一组每个请求一个不同的 schema。前一组只编译一次，后一组次次都要编译：

```python title="两组只差 schema 是否相同"
import asyncio, sys
from openai import AsyncOpenAI
client = AsyncOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
MODEL = sys.argv[2]

def schema(tag, n=120):                       # 字段名带上 tag，缓存就不会命中
    return {"type": "object", "additionalProperties": False,
            "properties": {f"f_{tag}_{i}": {"type": "string", "maxLength": 40} for i in range(n)},
            "required": [f"f_{tag}_{i}" for i in range(n)]}

async def one(i, same):
    s = schema("same" if same else f"{sys.argv[3]}_{i}")
    await client.chat.completions.create(
        model=MODEL, max_tokens=512, messages=[{"role": "user", "content": "生成一条示例数据"}],
        response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": s}})

async def main():
    same = sys.argv[1] == "same"
    await asyncio.gather(*(one(i, same) for i in range(16)))
asyncio.run(main())
# python ab.py same <模型> r1；等指标平稳后再 python ab.py diff <模型> r1；第二轮把 r1 换成 r2
```

「不同」那组限流、「相同」那组不限流，就说明触发它的是编译。

#### 4.4 只换线程数

配额、请求都不变，让程序以为机器只有 6 个核。vLLM v0.35.0 的镜像默认是 Python 3.14，3.13 起可以用环境变量改 `cpu_count()` 的返回值：

```bash title="限制线程数，其他不变"
PYTHON_CPU_COUNT=6 vllm serve <模型>       # 编译线程池变成 (6 + 1) // 2 = 3 个线程
```

每次编译还会再开最多 8 个线程，3 个一起编译就是 24 个，配额约 25 ms 用完，每个周期仍可能停约 75 ms。所以要把 `backend_xgrammar.py` 里写死的 `max_threads=8` 也改成 1，同时在算的编译线程才降到 3 个。这时 token 间隔回到 10 ms 左右、首 token 时间因为编译变慢而增加，因果链就成立了。只设环境变量而间隔没有恢复，不能说明判断错了。

> [!NOTE] 改 CPU 数是一个粗的对照
> `PYTHON_CPU_COUNT` 会同时影响别处按核数开的线程池，不是只换了一个变量。要更准，就只改线程池大小和 `max_threads` 这两处代码。

反过来也可以测：线程数不变，把 CPU 限额从 6 临时加到 32。限流消失、间隔恢复，说明问题出在配额，但分不清是谁用掉的。

### 5. 怎样缓解

验证之后，按代价从小到大：

1. **复用 schema**。把一样的 schema 写成固定的文本，不要在字段名、描述里拼进请求编号。编译只发生一次。
2. **预热**。常用的 schema 在实例接流量之前各发一次请求。
3. **限制线程数**：线程池和每次编译的线程数都要限，或者等上游修复。
4. **加大 CPU 限额**，或者给推理 Pod 分配独占的核（CPU 管理策略 `static`）。独占以后不再有「用完配额全体停住」，但按 172 个核开的线程仍会挤在分到的核上，所以第 3 条还是要做。

#49461 的做法是读容器的 CPU 限额，给线程池封顶：172 核的机器、6 个核的限额，线程数从 86 变成 6，也可以用环境变量改。它不改每次编译内部开的线程，并写明不保证限流消失。截至 2026 年 12 月，这个 PR 没有合并，v0.35.0 里还是原来的代码。

## 八、本文小结

- 先对照客户端和引擎的数。`inter_token_latency` 在引擎进程里记，API 进程发得慢，它看不出来。
- 等待、KV、抢占三个数正常，就不要再调参数，去看一步该多久。
- 一步变长，先分清活变多了，还是同样的活变慢了。每步的 token 数和运行中的请求数能回答。
- 开着投机解码时，一步没变慢，TPOT 也会变长：看平均每步产出几个 token。
- PD 分离时，等 KV 的时间在 D 上记成排队，要按取 KV 的阶段分开看。
- 同样的活变慢，用 SM 活跃度分路：低了查主机，不低查 kernel、频率和同卡的别的进程。
- 容器的 CPU 配额用完时，里面的所有线程一起停，P50 往往看不出来，要看 P99。整机核数多、容器限额小的机器上，要先查这一项。
- 根因要有对照才算确认。限流和变慢同时出现，只说明相关。

| 看到的 | 去哪里 | 第一条命令 |
|---|---|---|
| 客户端慢，引擎指标都正常 | 网关、API 进程 | 从 Pod 里直接压测，再 `py-spy top` 看 API 进程 |
| 等待长期大于 0，或有抢占 | [《线上调优》](/tuning-from-symptoms-to-parameters.html#三从症状定位到限制) | 看 KV 用量和运行中的请求数 |
| TPOT 变长，`inter_token_latency` 没变 | 投机解码的接受率下降 | 算平均每步产出的 token 数 |
| D 实例排队变长，名额却没满 | 在等 KV 传输 | 看 `num_requests_kv_fetch_by_stage` |
| 每步 token 数变多 | prompt 变长，或命中率下降 | 查长度分布和前缀命中率 |
| 每步活没变，SM 活跃度低 | 第五章 | `cat /sys/fs/cgroup/cpu.stat` |
| 每步活没变，SM 活跃度高 | 第六章 | `nvidia-smi pmon`，再抓时间线 |

Table: 从看到的数到第一条命令

**配套代码**：CPU 配额的复现脚本、两遍的完整输出，以及第七章的 `ab.py`，在 [ai-learning-labs 的 performance-diagnosis 目录](https://github.com/arganzheng/ai-learning-labs/tree/main/performance-diagnosis)。复现脚本要 Linux 和 Docker，不需要 GPU；`ab.py` 要一个 vLLM 服务。

## 九、自测

1. 用户说输出一卡一卡，`inter_token_latency` 的 P99 却只有 12 ms。为什么？接着查什么？
   <details markdown="1"><summary>答案</summary>

   这个指标在引擎进程里记，不包括 API 进程往外发和网络。查 API 进程是不是占满了一个核，网关有没有把多个小响应攒在一起发。
   </details>

2. 首 token 时间平均 1.2 s，排队 0.1 s，prefill 0.3 s。剩下的 0.8 s 在哪里？
   <details markdown="1"><summary>答案</summary>

   在 API 进程和两个进程之间的传递：分词、套模板、处理图片。它从收到请求开始计时，这时还没有分词。
   </details>

3. 每步的 token 数从 70 涨到 2,000，token 间隔从 10 ms 涨到 100 ms。要去查 GPU 吗？
   <details markdown="1"><summary>答案</summary>

   先不用。活变多了，按每个 prompt token 45 µs 算，多出约 1,930 个就是 87 ms，和观察到的吻合。查 prompt 为什么变长，或者限制每一步读多少。
   </details>

4. 容器限额 4 个核，程序开了 32 个一直在算的线程，宿主机有很多空闲核。每个周期停多久？
   <details markdown="1"><summary>答案</summary>

   配额是每 100 ms 发 400 ms。400 ÷ 32 = 12.5 ms 用完，停 87.5 ms。
   </details>

5. 容器的平均 CPU 用量只有限额的 60%，能排除 CPU 限流吗？
   <details markdown="1"><summary>答案</summary>

   不能。限流按 100 ms 的周期算，平均值把突发抹平了。看 `nr_throttled` 有没有增长。
   </details>

6. #49460 里，为什么 SM 活跃度 7%–12% 这一个数就能排除降频和同卡抢占？
   <details markdown="1"><summary>答案</summary>

   降频时 kernel 变长，GPU 仍然一直在算；有别的进程抢卡时，活跃度会更高。两种情况活跃度都不会掉到一成左右。掉这么多，只能是大部分时间没有 kernel 可跑。
   </details>

7. 有人给编译线程池加了上限 8，重新部署后限流比例仍然接近 1。可能是为什么？
   <details markdown="1"><summary>答案</summary>

   每次编译还会再开最多 8 个线程，8 × 8 = 64 个线程同时在算，约 9 ms 就把 6 个核的配额用完。要连每次编译的线程数一起限制，或者减少编译次数。#49461 的实测也是这样：线程池从 86 降到 8，限流只少了 16%。
   </details>

8. 服务开着投机解码，每次猜 4 个 token。一步一直是 10 ms，平均接受的个数从 3 降到 1。TPOT 怎么变？`inter_token_latency` 呢？
   <details markdown="1"><summary>答案</summary>

   TPOT 从 10 ÷ (1 + 3) = 2.5 ms 变成 10 ÷ (1 + 1) = 5 ms，慢一倍。`inter_token_latency` 每一步记一次，仍然是 10 ms。
   </details>

9. PD 分离的服务里，D 的 `request_queue_time` 从 5 ms 涨到 80 ms，运行中的请求离上限还很远。先怀疑名额不够吗？
   <details markdown="1"><summary>答案</summary>

   不。等 KV 传过来的时间也记在排队里。看 `num_requests_kv_fetch_by_stage`：`in_progress` 高就查传输，`waiting_to_start` 高就查 KV 块和每步开始的上限。
   </details>

[^q0]: 花在主机上。GPU 在等 CPU 排下一步，而容器的 CPU 配额几乎每个周期都被用完，排下一步的线程跟着停住。提交者认为配额是被 86 个语法编译线程用掉的，维护者还没有确认。详见[第七章](#七完整走一遍-49460)。

[^q1]: 沿请求的方向走。先对照客户端和引擎的数，分出引擎内外；再看等待、KV、抢占，分出在等还是在算；然后算一步该多久，分出活变多还是变慢；最后看 SM 活跃度，低了查主机，不低查 kernel 和硬件。详见[第二章](#二给延迟分段)到[第六章](#六gpu-忙着kernel-与硬件)。
