---
layout: slides
title: "模型上线与运维：从 checkpoint 到线上版本和账单"
subtitle: "系列精华 · 四篇正文每篇一页，按 ↓ 看检查表、算例和数字"
permalink: /slides/model-release-and-operations.html
series: model-release-and-operations
date: 2026-10-03 23:30:00 +0800
author: arganzheng
description: "《模型上线与运维》系列的分享用幻灯片：训练 checkpoint 怎样变成查得出错误、内容不会再变的版本，占满的 GPU 上怎样灰度和回滚，分配率 85% 与有效利用率 35% 之间的 50 个点去了哪里。"
theme: white
transition: slide
---

## 系列回答的问题

> 一个 checkpoint 要经过哪些步骤，才变成**线上的一个版本**？
> 新版本变差了怎样发现，怎样**退回去**？
> GPU 每月的账单里，有多少是**真正在算**的？

| 看起来正常 | 实际可能是 |
|---|---|
| 服务启动了，返回 200 | 权重放错、模板用了旧的 |
| 错误率没有变化 | 新版本回答变差 |
| GPU 利用率接近 100% | 在等通信 |
| 账单总数对得上 | 有一笔卡时没人认领 |

<aside class="notes" markdown="1">
这是一条支线，只讲 MLOps / LLMOps 里和计算栈直接相关的部分，不讲实验跟踪和流水线工具。
四篇在做同一类事：把看起来正常、实际有问题的地方找出来，换成能查、能比、能算的数。
总纲：/model-release-and-operations.html
</aside>

---

## 主线：一个模型版本的一生

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：系列主线：一个模型版本从 checkpoint 到上线，再到账单
flowchart LR
    P1["<b>01 做出来</b><br/>导出、量化<br/>四级检查<br/>用哈希固定"]
    P2["<b>02 换上去</b><br/>逐题比较<br/>灰度<br/>回滚"]
    P3["<b>03 看利用率</b><br/>四层指标<br/>三个数字<br/>50 个点的去向"]
    P4["<b>04 算成本</b><br/>分到人<br/>改参数<br/>定预留"]
    P1 -->|"候选版本"| P2
    P2 -->|"上线的副本"| P3
    P2 -.->|"退化，重做"| P1
    P3 -->|"卡时"| P4
    P4 -.->|"改参数"| P3
    P3 -.->|"饱和点"| P2
    classDef a fill:#e3f2fd,stroke:#1565c0;
    classDef b fill:#fff3e0,stroke:#ef6c00;
    classDef c fill:#e8f5e9,stroke:#2e7d32;
    class P1 a;
    class P2 b;
    class P3,P4 c;
```

<aside class="notes" markdown="1">
实线是一个版本往前走，虚线是往回走。
评测发现退化，要能分清是训练、导出还是量化带来的，所以做版本时要留下 BF16 的基线。压测得到的饱和点和成本，决定下一个版本上线前要备几张卡。
</aside>

---

## 01 · 从 checkpoint 到可上线的模型

**引擎只核对名字和形状，内容错了照样返回 200**

![发布目录里的文件字段与 vLLM 的用途](/img/in-post/from-checkpoint-to-servable-model-directory.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /from-checkpoint-to-servable-model.html。
例子：Llama-3.3-70B-Instruct 上做 SFT，换了工具调用模板，第 3000 步的 checkpoint 量化成 FP8，用 vLLM v0.35.0 上线。
蓝色的几项写错了，多半加载时就报错；橙色的几项引擎没有第二份资料可以对照，只能照着用。训练后最容易变的恰好是橙色这几项。
</aside>

<!-- v -->

### 不匹配的三种表现

| 表现 | 哪一项不匹配 | 哪一级查出 |
|---|---|---|
| 启动报错 | 张量名不认识、形状不同 | 装载 |
| 输出乱码 | 量化模型少了 `weight_scale` | 文件 |
| 输出乱码 | QKV 拆错 | 数值 |
| 悄悄变差 | 模板是底座的旧模板 | 文件 |
| 悄悄变差 | 结束 token 少一个、解析器不配 | 输入输出 |
| 悄悄变差 | RoPE 参数不对、导错了步数 | 数值 |

**后两类都不报错**

<!-- v -->

### 融合的 QKV 怎样拆

**名字和形状都对，照样可能拆错**

![融合的 QKV 按组拆开与直接按行切的对比](/img/in-post/from-checkpoint-to-servable-model-qkv-split.svg){: style="max-height: 420px"}

<!-- v -->

### FP8 多出来的 scale

**少了 `weight_scale`，vLLM 默认不报错**

![真实仓库里一行权重的 BF16 值、FP8 值与 scale](/img/in-post/from-checkpoint-to-servable-model-fp8-scale.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
Llama-3.3-70B：BF16 目录 723 个张量，FP8 目录 723 + 7 × 80 = 1283 个，72.67 GB。
漏装检查默认只对没有量化的模型打开，要加 --model-loader-extra-config '{"enable_weights_track": true}'。
</aside>

<!-- v -->

### 合并分片

**一个张量切在哪一维，决定怎样拼回去**

![训练时的分片怎样合并成一个张量](/img/in-post/from-checkpoint-to-servable-model-shard-merge.svg){: style="max-height: 420px"}

<!-- v -->

### 新增 token：词表与 embedding 要一起变

![新增 token 时要一起改的几处](/img/in-post/from-checkpoint-to-servable-model-added-token.svg){: style="max-height: 440px"}

<!-- v -->

### 固定成一个不变的版本

| 组成 | 不能用 | 用什么引用 |
|---|---|---|
| 权重目录 | 路径、`main` 分支 | HF 提交号，或自建清单的 SHA-256 |
| 引擎镜像 | 镜像标签 | OCI 摘要 |
| 启动参数 | 「和上次一样」 | 和上面两样的哈希合成版本编号 |

**版本编号还要写进 `cache_prefix` 和 `system_fingerprint`**

<aside class="notes" markdown="1">
前缀块的哈希不包含权重。共用 KV 存储而不用版本编号隔开，新版本会读到旧权重算的 KV，不报错，回答变差。
</aside>

<!-- v -->

### 版本编号怎样算出来

![三样东西的哈希合成一个版本编号](/img/in-post/from-checkpoint-to-servable-model-release-id.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
权重清单、镜像摘要、启动参数任何一样变了，编号就变。一条坏回答可以从响应里的 system_fingerprint 查回这三样。
</aside>

---

## 02 · 评测与发布

**先测自己的噪声，再逐题比较**

![逐题配对比较：旧版两遍的噪声与新旧差异](/img/in-post/model-evaluation-and-release-paired.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /model-evaluation-and-release.html。
旧版本两遍总分只差 0.1 个点，却有 70 题翻转。新旧之间 74 题变错、58 题变对，差 0.8 个点，95% 区间 −0.3 到 +1.9，分不出来，也不能说没有退化。
2000 题只看得清 2 个点左右的差距；要测出 0.8 个点约需 8100 题。计数是示意数据。
</aside>

<!-- v -->

### 回答变长，副本数跟着变

| | 旧版本 | 新版本 |
|---|---:|---:|
| 平均输出 | 400 token | 440 token |
| 每个请求停留 | 16.5 秒 | 18.1 秒 |
| 在途请求（40 req/s） | 660 | 724 |
| 需要的副本（饱和点 48） | 14 | 16 |

**回答长 10%，2 个副本的余量就用完了**

<aside class="notes" markdown="1">
在途请求 = 到达速率 ×（TTFT + 输出长度 × TPOT）。TTFT 0.5 秒、TPOT 40 毫秒，都是假设值。
</aside>

<!-- v -->

### 卡占满时的四种灰度方案

![四种灰度方案下 16 个副本的占卡情况](/img/in-post/model-evaluation-and-release-four-schemes.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
例子把它们接起来用：先复制 1/16 的流量一天，确认延迟和报错；再换 1 个副本，接 1/16 的会话；没有问题，再到低峰成批换。
流量比例要和副本比例一致。LWS 用 partition 控制换哪些编号，回滚要改模板。
</aside>

<!-- v -->

### LWS 的 `partition`：放量与回滚

**回滚要把模板改回旧版本，只调大 `partition` 不够**

![partition 控制哪些副本按模板更新](/img/in-post/model-evaluation-and-release-partition.svg){: style="max-height: 400px"}

<!-- v -->

### 灰度时和谁比

**和同时重启的旧版本副本比，不和热着的旧副本比**

![按请求分流和按会话分流时要重新计算的 token](/img/in-post/model-evaluation-and-release-session-split.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
新副本的前缀缓存是空的，命中率从 70% 降到 0，Prefill 部分就从 0.09 秒变成 0.3 秒（假设值），和模型无关。
分流要按会话：5 轮对话按请求分流要算 6800 个 token，按会话只要 4200 个。
</aside>

<!-- v -->

### 回滚要多久

**能秒级回滚的条件：换掉的个数 ≤ 总数 − 此刻需要的旧副本**

![三种准备下的回滚时间](/img/in-post/model-evaluation-and-release-rollback-timeline.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
16 个副本，高峰要 14 个，最多换 2 个；低峰要 6 个，最多换 10 个。
换到 8 个又赶上高峰：分 3 批换回，从对象存储拉权重 15.6 分钟，权重在本机盘 12 分钟，旧版本休眠在同卡 3.3 分钟。都是推算，不是实测。
</aside>

<!-- v -->

### 把发布流程固定下来

**门槛在评测之前写好，看到分数再定会迁就结果**

| 指标 | 例子 | 超了怎样办 |
|---|---|---|
| 硬指标 | 报错率、截断、解析失败 | 自动退回旧版本 |
| 软指标 | 延迟、输出长度 | 停下来叫人 |

<aside class="notes" markdown="1">
一次发布分六步，每一步事先写明由谁触发、谁批准，过关后回写登记状态。漏到线上的问题，回头看应该在哪一步拦住，把检查加到那一步。
</aside>

---

## 03 · GPU 利用率

**`GPU_UTIL_RATIO` 只表示有 kernel 在跑，自旋也算 100%**

![50 个百分点的去向：从有效利用率 35 到 100 的瀑布](/img/in-post/gpu-utilization-where-did-fifty-points-go-fifty-points.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /gpu-utilization-where-did-fifty-points-go.html。
分配率 A = 85%，有效利用率 E = 35%，已分配卡上的 SM_UTIL_RATIO U ≈ 41%，$$E \approx A \times U$$。
前三层指标靠 pod / namespace 接起来，请求层靠 target_model_name 接到引擎层的 model_name。
</aside>

<!-- v -->

### 50 个点的去向

| 约几个点 | 去向 | 改什么 |
|---:|---|---|
| 15 | 推理低峰空转 | 扩缩容 |
| 10 | 开发环境占着不用 | 时间片、空闲回收 |
| 10 | 通信与数据等待 | 确认 RDMA 生效 |
| 5 | 排队占位（gang 只起了一部分） | gang 调度 |
| 3 | checkpoint 写入 | 异步保存 |
| 2 | 启动与冷启动 | 镜像、权重预热 |
| 5 | 测量上限 | 收不回来 |

<!-- v -->

### 几个「利用率」逐级变小

![分配率、GPU_UTIL_RATIO、SM_UTIL_RATIO、TENSOR_UTIL_RATIO 的逐级差距](/img/in-post/gpu-utilization-where-did-fifty-points-go-utilization-levels.svg){: style="max-height: 440px"}

<!-- v -->

### XID 告警要按编号分级

`DCGM_FI_DEV_XID_ERROR` 的值是**最近一次的编号**，不是次数

| 编号 | 含义 | 动作 |
|---|---|---|
| 79、48、64、95 | 掉线、无法纠正的显存错误、行重映射失败 | page 并隔离 |
| 63、94 | 登记了一次行重映射、错误限制在一个程序内 | 记录，方便时重置 |
| 13、31、43 | 多为程序错误 | 只记录 |

---

## 04 · GPU 成本与 FinOps

**按分配计费，闲置才有主**

![allocate.py 的输入记录与账单行的对应](/img/in-post/gpu-cost-and-finops-allocate-records.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /gpu-cost-and-finops.html。
64 张卡一个月 115,200 美元。成本 = 单价 × 分配时长，使用率作展示列。没分配出去的卡要么摊回各团队，要么由平台承担。
</aside>

<!-- v -->

### 每百万 token 的成本

$$C_{1M} = \frac{P_{\text{GPU}} \times N_{\text{GPU}}}{T \times 3600 \times L} \times 10^6$$

| 负载占满载的比例 | 每百万输出 token |
|---:|---:|
| 100% | 1.39 美元 |
| 40% | 3.47 美元 |

**同样的卡和引擎，负载掉到四成，贵 2.5 倍**

<aside class="notes" markdown="1">
每卡每小时 2.5 美元、4 张卡一个副本、满载 2000 token/s，都是假设值。平台能动的只有负载比例 L。
</aside>

<!-- v -->

### 再分一次，分到租户

**只按输出分，输入多的租户付得太少**

![同一笔模型成本，按两种权重分到三个租户](/img/in-post/gpu-cost-and-finops-tenant-split.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
同一笔 30,000 美元，只按输出分，输入很多的租户付 2,917；输入按 0.1 折算后付 12,482。折算比例看 prefill 和 decode 的耗时之比。
</aside>

<!-- v -->

### 账单出来之后改什么

| 看到什么 | 改什么 |
|---|---|
| 队列使用率低 | 配额 |
| 显存和 `SM_UTIL_RATIO` 都低 | 切分 |
| 负载有日夜周期 | 扩缩容 |

**每月走一圈，先改参数，再买卡**

<!-- v -->

### 预留多少张卡

**一张卡一天用满 15.4 小时，才值得预留**

![负载历时曲线：把一天 24 小时按占卡多少从高到低排](/img/in-post/gpu-cost-and-finops-load-duration.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
按需 2.5、预留 1.6 美元，1.6 ÷ 2.5 × 24 = 15.4 小时。例子的 64 张卡预留 52 张最便宜。参数没改之前曲线的谷底是虚高的，先买卡等于把浪费固定下来。
</aside>

---

## 贯穿线：先测出噪声，再比较

| 比什么 | 「什么都没变」时先测一次 |
|---|---|
| 数值 | 同一份 BF16 目录跑两遍 |
| 评测 | 旧版本跑两遍，数翻转的题 |
| 灰度 | 新副本和一个旧版本副本同时重启 |
| 成本 | 改配置前后，用同一组算式 |

<aside class="notes" markdown="1">
不知道什么都没变时会差多少，就没法说这次的差别来自新版本。
</aside>

---

## 贯穿线：当时不记，事后补不回来

| 要回答的问题 | 当时要留下 |
|---|---|
| 这条坏回答是哪个版本给的 | 响应和日志里的版本编号 |
| 回滚的是不是同一份 | 清单的哈希、登记记录 |
| 分数掉在哪些题上 | 逐题的完整输出 |
| 这些卡时是谁用的 | Pod 上的团队标签进了指标 |

---

## 贯穿线：一次发布怎样走到账单

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 240}}}%%
%% 图：回答变长 10%，怎样变成多出来的卡和钱
flowchart LR
    A["<b>回答变长</b><br/>400 → 440 token"]
    B["<b>在途变多</b><br/>660 → 724 个"]
    C["<b>副本变多</b><br/>14 → 16 个"]
    D["<b>账单不变</b><br/>32 张卡早已分配"]
    E["<b>补回冗余</b><br/>加 4 张卡<br/>每小时多 10 美元"]
    A --> B --> C
    C -->|"按分配计费"| D
    C -->|"余量用完"| E
```

**只看账单，看不出这次发布用掉了余量**

<aside class="notes" markdown="1">
每卡每小时 2.5 美元、每秒 40 个请求、饱和点 48，都是假设值。
每百万 token 的成本反而会降到约 91%，因为输出多了 10% 而卡没有增加。变便宜不等于省了钱。
</aside>

---

## 常见误区

- 「服务能聊天，说明导出没问题」：只核对了名字和形状
- 「温度为 0，两遍结果就一样」：同批的请求不同，结果会变
- 「区间包含 0，就是没有退化」：只是分不出来
- 「新副本首 token 慢，是新模型慢」：先看缓存
- 「低峰能秒级回滚，高峰也能」：剩下的副本可能接不住
- 「GPU 利用率高，就是用满了」：看 `SM_UTIL_RATIO`
{: .fragments}

---

## 下一步

- **评测本身**：《评测：基准、裁判与污染》，题目集和裁判怎样选
- **量化算法**：《训练后量化》，GPTQ、AWQ 怎样减小误差
- **引擎内部**：《大模型推理系统揭秘》，批处理、KV cache、PD 分离
- **平台机制**：《模型服务》与《集群与资源》，扩缩容、切分、调度
- 自测题在《系列总结与通关自测》

<aside class="notes" markdown="1">
通关自测：/model-release-and-operations-series-recap-and-self-test.html
</aside>
