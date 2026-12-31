---
layout: post
series: performance-diagnosis
title: "全栈性能诊断（05）：性能回归——找到变慢的那次改动，并防止再发生"
subtitle: "Performance Regressions: Finding the Change and Preventing the Next One"
tags: [性能诊断, vLLM, 性能测试, AI, AI-Infra]
catalog: true
date: 2026-10-13
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0 发布于本文日期之后。

一位用户把 vLLM 从 v0.19.0 升到 v0.27.1，向量模型的吞吐从每秒 3092 条降到 2458 条。他测了几个版本，发现变慢恰好从自带 torch 2.11 的版本开始，于是在标题里写上「从 torch 2.11 开始」。一位 vLLM 贡献者固定 vLLM 的提交、只换 torch 再测：torch 2.11 反而快了约 9%。

> **升级以后变慢，一起变的有几百个改动，怎样找到那一个？[^q0]找到以后，怎样让下一次在上线之前就被拦住？[^q1]**

案例是 vLLM 的公开 issue [#52630](https://github.com/vllm-project/vllm/issues/52630)。**截至 2026 年 12 月，它没有关闭，也没有结论**：在另一台机器上只换 torch，没有变慢；另一个猜测测不出结果；提交者的机器上仍然慢。它适合讲前半段：怎样确认变慢、怎样排除部件。第五、六章讲「找到那一次改动」，换用 [EROICA 论文](https://arxiv.org/pdf/2506.08528)附录 B 里一个有结论的案例。

## 一、总览

本篇按处理一次回归的先后来讲：先确认真的变慢，再列出一起变了什么，把大的部件一个一个换回去，剩下一个部件时再二分到提交，说清它为什么慢，最后把这次的测试留下来。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：确认、缩小、二分、解释、预防
flowchart TB
    C2["<b>确认真的变慢了（第二章）</b><br/>• 同一台机器，新旧版本交替测<br/>• 差距要明显大于测量的波动"]
    subgraph FIND["找到那次改动（第三至六章）"]
        direction TB
        C3["<b>列出一起变了什么（第三章）</b><br/>• 镜像里的每个部件、默认参数、驱动<br/>• 负载、机器、同机的别的任务<br/>• 先看清机器上所有的进程，再动手换部件"]
        C4["<b>一次只换一个部件（第四章）</b><br/>• 时间上吻合不等于原因<br/>• 分不出高低时，结论写「不确定」"]
        C5["<b>二分到一次改动（第五章）</b><br/>• 几百个提交只要测约九次<br/>• 每次判断的可靠程度比次数更重要"]
        C6["<b>从改动到原因（第六章）</b><br/>• 每个函数都慢一点，多半有人在抢<br/>• 说清它为什么会变慢<br/>• 回到最初那台机器上验证"]
        C3 -->|"嫌疑按部件分好组"| C4
        C4 -->|"只剩一个部件"| C5
        C5 -->|"只剩一个提交"| C6
    end
    C7["<b>防止再发生（第七章）</b><br/>• 每次升级都跑同一组基准<br/>• 阈值从测量的波动算出来<br/>• 能可靠发现的退化是门槛的 2 倍"]
    C2 -->|"不是噪声"| C3
    C6 -->|"把这次的测试留下来"| C7
    C7 -.->|"下一次报警"| C2
    classDef s fill:#f5f5f5,stroke:#616161;
    classDef f fill:#eef5ff,stroke:#5880b4;
    classDef g fill:#e8f5e9,stroke:#2e7d32;
    class C2 s;
    class C3,C4,C5,C6 f;
    class C7 g;
```

### 1. 本文的章节安排

| 章 | 主题 | 内容 | 用到的案例 |
|---|---|---|---|
| 二 | 确认真的变慢了 | 预热、并发、缓存、同机任务怎样干扰结果<br/>先重测旧版本，确认环境没有变<br/>不同机器上的数不能直接比 | #52630：旧版本重测 3131，和原来的 3092 相差约 1.3%<br/>v0.28.0 是 2424，慢 22.6% |
| 三 | 列出一起变了什么 | 从镜像、启动参数、启动日志里各能查到什么<br/>默认值变了，配置文件看不出来<br/>没有升级也会变慢：负载和邻居<br/>换部件之前，先列出机器上所有的进程 | #52630：torch、异步调度、索引位宽、前端线程池 |
| 四 | 一次只换一个部件 | 固定其余，只换 torch<br/>三种结论：是它、不是它、分不出来<br/>部件之间有配合时怎样换 | #52630：torch 2.10 为 3034，2.11 为 3315<br/>前端线程数从 1 改成 8，三次结果 1654 到 2429，分不出来 |
| 五 | 二分到一次改动 | 每个提交都有现成的安装包，不用编译<br/>一次判断错误会让结论指向无关的提交<br/>分不出来时怎样处理 | EROICA 附录 B：一步从约 22 s 变成约 26 s，中间几百个提交，20 名工程师用了一个月 |
| 六 | 从改动到原因 | 用第二、三篇的办法比较改动前后<br/>修复要在最初报告的机器上验证<br/>暂时修不了时怎样回退 | EROICA 附录 B：闲置的推理进程把通信从 Gloo 换成 NCCL，和训练抢同一张 GPU |
| 七 | 防止再发生 | 基准测什么、什么时候跑<br/>阈值怎样从波动算出来，能发现多小的退化<br/>和固定的基线比，不只和上一版比 | FBDetect：线上能发现 0.005% 的退化，靠的是极大的样本量 |
| 八、九 | 小结与自测 | 一份升级前后的检查清单 | |

Table: 本文的章节安排

命令和参数对照过 vLLM v0.35.0 的源码或文档。脚本验证到下面这一步：

| 脚本 | 验证到哪一步 | 还没有验证的 |
|---|---|---|
| `ab.sh`（第二章） | 用假的 `docker`、`curl`、`vllm` 走通流程，新旧交替的次序正确 | 真的启动 vLLM |
| 比较镜像的两段（第三章） | 语法检查 | 真的拉镜像 |
| `compare.py`（第四章） | 用 #52630 公布的数据运行，输出就是文中贴的；门槛和次数另外做过模拟 | |
| `bisect_vllm.sh`（第五章） | 用假的 `uv`、`vllm` 走通，快、慢、装不上三种退出码正确；`git bisect run` 在 17 个提交的小仓库上试过 | 真的启动 vLLM |
| `nightly_check.sh`、`record.sh`（第七章） | 用 #52630 的数和假的 `nvidia-smi`、`docker` 走通 | 真实的每晚任务 |

Table: 本文的脚本各自验证到哪一步

### 2. 本篇接在哪里

- 一个 kernel 的回归，包括标准误的算法、`git bisect run` 的脚本，见[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html#六性能回归体系)。那里从已知是 MoE 的 kernel 变慢讲起；本篇讲不知道是哪个部件时怎样先分清，第五章只引用它的脚本。
- 训练跑着跑着变慢，软件没有变，见[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html#5-渐渐变慢三天里从-12-秒到-135-秒)和本系列的[《训练变慢》](/slow-training-from-step-time-to-root-cause.html)。
- 每次改配置前后各跑一段基准，见[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html#1-改一个变量前后各跑基准)。
- 输出质量的评测、灰度和回滚，见[《评测与发布》](/model-evaluation-and-release.html)。本篇第七章只讲性能基准。

## 二、确认真的变慢了

### 1. 一次测量不是一个数

**性能回归**指同样的活、同样的硬件，换了软件以后变慢，而且重复测都慢。「重复测都慢」是定义的一部分：同一个版本测两遍，结果本来就不同。

这种不同叫**波动**，用**变异系数**（Coefficient of Variation，CV）衡量：标准差除以均值。标准差和标准误的算法见[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html#六性能回归体系)。

#52630 的提交者后来在同一台机器上把几个版本各重测了 3 次：

![#52630：五个版本各测三次的吞吐](/img/in-post/performance-regressions-bisection-and-prevention-runs.svg)

| 版本 | 三次结果（条/秒） | 均值 | CV |
|---|---|---:|---:|
| v0.19.0 | 3067、3178、3131 | 3,125 | 1.8% |
| v0.27.1 | 2404、2464、2425 | 2,431 | 1.3% |
| v0.28.0 | 2402、2433、2424 | 2,420 | 0.7% |
| 开发版 | 2345、2342、2314 | 2,334 | 0.7% |
| 开发版，前端 8 个线程 | 1654、2377、2429 | 2,153 | 20.1% |

Table: #52630 的重测结果（三次结果出自 issue，均值和 CV 为本文计算）

v0.19.0 最慢的一次也比 v0.27.1 最快的一次高 24%，三次就足够确认变慢。最后一行的 CV 是 20%，三次说明不了什么，第四章再处理它。

### 2. 先重测旧版本

他的旧数字是升级前测的 3092。复测时没有直接拿来用，而是把 v0.19.0 重新跑了一遍，中位数是 3131，相差 1.3%。

这一步确认了**环境没有变**：驱动、机器、同机的任务、测试脚本都还能给出原来的结果。如果旧版本重测也只有 2400，变慢的就不是软件，该去查机器，办法见[《训练变慢》](/slow-training-from-step-time-to-root-cause.html#二一步慢了多少是什么形状)。

### 3. 测的时候把别的都固定

| 会干扰结果的东西 | 表现 | 怎么固定 |
|---|---|---|
| 没有预热 | 第一批请求触发编译、建缓存，特别慢 | 先发几批不计入结果 |
| 并发不够 | 测到的是客户端发得多快 | 加大并发，直到吞吐不再上升 |
| 前缀缓存 | 第二次跑同样的请求，大部分直接命中 | 每次重启服务，或每次换随机种子 |
| 输出长度不同 | 新版本多生成几个 token，看着就更慢 | 固定输出长度，忽略结束符 |
| 同一张卡上的别的进程 | 时好时坏 | 换一台独占的机器，或每次记录占用 |
| 先后次序 | 先测的冷，后测的热，或相反 | 新旧交替：旧、新、旧、新 |

Table: 做性能对照时要固定的东西

#52630 的做法对上了前两条：每次预热 4 批，并发从 16、32 升到 64，取吞吐不再上升的那个值。第五条没有做到：那张卡上还有别的服务，占用从首次测量时的约 28 GB 长到复测时的约 67 GB，issue 里也写明了。

下面的脚本交替测两个镜像，每个版本每轮用新容器：

```bash title="ab.sh：交替测两个镜像，各 5 次"
#!/usr/bin/env bash
set -euo pipefail
OLD=vllm/vllm-openai:v0.19.0
NEW=vllm/vllm-openai:v0.27.1
MODEL=BAAI/bge-m3
mkdir -p results

run() {   # run <old|new> <镜像> <第几轮>
  docker run -d --rm --name ab --gpus '"device=0"' --ipc=host -p 8000:8000 \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    "$2" "$MODEL" --gpu-memory-utilization 0.5 >/dev/null
  until curl -sf localhost:8000/health >/dev/null; do
    docker inspect ab >/dev/null || exit 1        # 容器已经退出
    sleep 2
  done
  nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv \
    > "results/$1-$3.gpu.csv"                      # 记下同卡还有谁
  vllm bench serve --backend openai-embeddings --endpoint /v1/embeddings \
    --model "$MODEL" --dataset-name random --random-input-len 256 \
    --random-batch-size 32 --num-prompts 8192 --max-concurrency 64 \
    --num-warmups 128 --seed "$3" \
    --save-result --result-dir results --result-filename "$1-$3.json"
  docker stop ab >/dev/null
  while docker inspect ab >/dev/null 2>&1; do sleep 1; done
}

for i in 1 2 3 4 5; do
  if (( i % 2 )); then run old "$OLD" "$i"; run new "$NEW" "$i"
  else                 run new "$NEW" "$i"; run old "$OLD" "$i"; fi
done
for v in old new; do
  jq -r '.request_throughput * 32' results/$v-*.json | paste -sd, -
done
```

**说明**：

- 客户端 `vllm bench serve` 固定用一个版本，装在宿主机上。如果客户端也跟着镜像换，就同时变了两样东西；
- 两个版本用同一个种子，请求内容相同；不同轮次换种子，避免只测到一种输入；
- 奇数轮先旧后新，偶数轮先新后旧，机器慢慢变热的影响会落到两边；
- 生成类模型把后端换成 `openai`、接口换成 `/v1/completions`，再加 `--random-output-len 256 --ignore-eos`，固定输出长度。

### 4. 不同机器上的数不能直接比

这个 issue 里有一次容易看错的比较。这位贡献者在自己的机器上测开发版，得到 2969，和提交者的 3092 相比只低 4%，看起来差不多修好了。

但两台机器不同：提交者用的是 PCIe 版 H100，这位贡献者用的是 SXM 版，功率上限和内存带宽都更高。提交者指出，应该和同一台 SXM 机器上之前的 3315 比，那就是低了 10.4%。

| 开发版的 2969 和谁比 | 同一台机器吗 | 变化 |
|---|---|---:|
| 提交者的 3092（v0.19.0） | 不是 | −4.0% |
| 这位贡献者的 3315（torch 2.11 那次） | 是 | −10.4% |

Table: 同一个结果，和不同的基线比（数字出自 #52630 的讨论）

**只比同一台机器上、同一段时间里测的两个数**。非要跨机器，就两台都跑新旧两个版本，比各自的比值。

## 三、列出一起变了什么

### 1. 四类改动

升级一次镜像，变的不只是版本号。按「在哪里能查到」分成四类：

| 类 | 例子 | 在哪里查 |
|---|---|---|
| 部件的版本 | torch、CUDA、NCCL、transformers、Python | 两个镜像里的包列表 |
| 默认值 | 没有写在启动命令里的参数，新版本换了默认 | 两边展开后的完整配置 |
| 代码路径 | 同样的参数，内部换了实现或换了线程 | 启动日志、提交记录 |
| 软件以外 | 驱动、机器、负载、同机的别的任务 | 监控、调度记录 |

Table: 升级时可能一起变的四类东西

前两类用命令就能列全，先做。

### 2. 列出部件的版本

```bash title="比较两个镜像里装了什么"
OLD=vllm/vllm-openai:v0.19.0
NEW=vllm/vllm-openai:v0.27.1
for v in OLD NEW; do
  docker run --rm --entrypoint python3 "${!v}" -c '
import importlib.metadata as m, sys
print("python==" + sys.version.split()[0])
for d in sorted(m.distributions(), key=lambda d: d.metadata["Name"].lower()):
    print(d.metadata["Name"].lower() + "==" + d.version)' > "pkgs-$v.txt"
  docker run --rm --gpus all --entrypoint python3 "${!v}" -c '
import torch
print("cuda", torch.version.cuda)
print("nccl", torch.cuda.nccl.version())
print("cudnn", torch.backends.cudnn.version())' > "libs-$v.txt"
done
diff pkgs-OLD.txt pkgs-NEW.txt
diff libs-OLD.txt libs-NEW.txt
```

这里不用 `pip list`，因为镜像里不一定带 `pip`。`${!v}` 是 bash 的写法，zsh 里不能用。

### 3. 列出默认值

配置文件一个字没改，实际生效的参数也可能变了，因为没有写的那些用的是默认值。把两个版本的默认值都导出来比：

```bash title="比较两个版本的启动参数默认值"
for v in OLD NEW; do
  docker run --rm --entrypoint python3 "${!v}" -c '
import dataclasses
from vllm.engine.arg_utils import EngineArgs
for f in sorted(dataclasses.fields(EngineArgs), key=lambda f: f.name):
    d = f.default
    if d is dataclasses.MISSING:
        d = "<factory>" if f.default_factory is not dataclasses.MISSING else "<required>"
    print(f"{f.name} = {d!r}")' > "defaults-$v.txt"
done
diff defaults-OLD.txt defaults-NEW.txt
```

它有一个盲区：默认值是 `None` 的参数，真正的值在启动时才根据模型和硬件算出来，这里两边都显示 `None`。#52630 里就有一个：`async_scheduling`。

**异步调度**指 GPU 在算这一步的时候，CPU 就提前安排下一步，GPU 不用等。它没有写在启动命令里时，由 vLLM 自己决定开不开。[#39592](https://github.com/vllm-project/vllm/pull/39592) 从 v0.20.0 起让向量模型默认不开。两边的参数表都是 `None`，实际一个开、一个关。这类值要看启动日志里打印的最终配置：

```bash title="从启动日志里取最终生效的配置（两个容器分别叫 old 和 new）"
docker logs old 2>&1 | grep -E "non-default args|Initializing a V1 LLM engine|[Aa]synchronous scheduling" > cfg-old.txt
docker logs new 2>&1 | grep -E "non-default args|Initializing a V1 LLM engine|[Aa]synchronous scheduling" > cfg-new.txt
diff <(tr ',' '\n' < cfg-old.txt) <(tr ',' '\n' < cfg-new.txt)
```

### 4. 时间上吻合的不止一个

提交者最初怀疑 torch，因为 v0.19.0 还快，v0.21.0 已经慢，而 torch 正好从 2.10 换成 2.11。把另外两项也放进同一张表：

![#52630：同一条分界线上变了三样东西](/img/in-post/performance-regressions-bisection-and-prevention-changed-together.svg)

三样东西都从同一处开始变。#39592 和把前后处理放进线程池的 [#39763](https://github.com/vllm-project/vllm/pull/39763)，合并日期只差两天，都随 v0.20.0 发布。除此之外，从两个版本的分叉点到 v0.21.0，还有 1,157 个提交。

**变慢的时间和某个改动吻合，只能说明它有嫌疑**。同一条线上变了多少样东西，就有多少个嫌疑。

### 5. 软件没有升级，也会变慢

确认变慢以后，先问一句：真的只有软件变了吗？

- **负载变了**：请求变长、并发变大、前缀命中率下降。用固定的基准测一遍，基准没有变慢，就是负载的问题，见[《推理变慢》](/slow-inference-from-ttft-and-tpot-to-root-cause.html#三排队与-kv)；
- **机器变了**：调度到了另一批机器，或者驱动升级过。旧版本放到新机器上重测；
- **邻居变了**：同一台机器或同一张卡上多了别的进程。第六章的案例就是这一种，而且多出来的进程是自己的。

### 6. 先看清机器上所有的进程

前面列的都是「可能变了什么」，后两章要一样一样换回去试，一次几十分钟。动手之前先花几分钟，看机器上除了要测的任务还有谁。改动前后各存一份：

```bash title="列出占着 GPU 的全部进程，以及各自的完整命令行"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader |
while IFS=', ' read -r gpu pid mem; do
  echo "$gpu pid=$pid mem=$mem  $(ps -o etime=,args= -p "$pid" | cut -c1-150)"
done
nvidia-smi pmon -c 10 -s u        # 10 秒内每个进程各用了多少 SM
```

在容器里跑可能看不到别的容器的进程，要在宿主机上执行。

看到不认识的进程，就停掉它再测一次。如果恢复了，原因就确定在它身上，后面的换部件和二分都不用做。第六章的那个案例里，20 名工程师二分了一个月，最后发现抢 GPU 的是同一台机器上一组闲置的推理进程；论文自己的反思就是，排查之前先弄清主机上有哪些进程。

这一步只能排除「现在就在跑」的邻居。偶尔才来一次的，要看过去的记录：调度系统的日志，或者[持续剖析](/performance-diagnosis-bounds-and-elimination.html#2-持续剖析慢过以后也查得到)。

## 四、一次只换一个部件

### 1. 从大的部件开始

列出来的嫌疑很多，不要逐个试。先把整个软件栈切成几大块，每次只把**一块**换回旧版本：

| 换哪一块 | 怎么换 | 快了说明 |
|---|---|---|
| 驱动、机器 | 新旧镜像在同一台机器上跑 | 和软件无关 |
| torch 及其依赖 | vLLM 的提交不动，换 torch 重新安装 | 原因在 torch、CUDA 或 NCCL |
| 默认值 | 新版本里显式写上旧的默认值 | 原因是某个默认值 |
| vLLM 自己 | torch 不动，换 vLLM 的提交 | 原因在 vLLM 的提交里，进入第五章 |

Table: 按大块换回旧版本

次序按「换起来多便宜」排。改一个启动参数只要重启一次，换 torch 可能要重新编译，所以先试默认值。

### 2. 换默认值：三项都不是

提交者在新版本上逐项试了嫌疑参数，每次只改一项。这一组只用 1 个 API 进程，对照值是 1169：

| 只改这一项 | 吞吐（条/秒） | 如果它是原因，应该看到 | 结论 |
|---|---:|---|---|
| 什么都不改（v0.27.1） | 1,169 | | 对照 |
| 强制打开异步调度 | 1,101 | 回到约 1,590 | 不是它 |
| 强制假设 32 位索引 | 1,050 | 回到约 1,590 | 不是它 |
| 客户端每个请求改成 64 条 | 1,077 | 回到约 1,590 | 不是客户端的批太小 |

Table: 在新版本上逐项改回（数字出自 #52630；旧版本 v0.17.1 在同样条件下是 1,592）

「32 位索引」是 `torch.compile` 的一个假设：张量的元素个数不超过 32 位整数，生成的代码可以简单一些。[#33113](https://github.com/vllm-project/vllm/pull/33113) 把它关掉了。提交者还发现 v0.17.1 已经关掉了它，而 v0.17.1 是快的。**时间上对不上，不用做实验就能排除**。

第三列要在实验之前写。理由见[《诊断方法》](/performance-diagnosis-bounds-and-elimination.html#1-改之前先写下预测)。

### 3. 换 torch：结果和假设相反

提交者自己没有做只换 torch 的实验，issue 里写明了。这位贡献者做了：固定 vLLM 的同一个提交，分别装 torch 2.10 和 2.11，各测 3 次。

![固定 vLLM 的提交，只换 torch](/img/in-post/performance-regressions-bisection-and-prevention-torch-only.svg)

如果 torch 2.11 造成了 18% 的下降，这里应该看到约 2,490。实际没有下降。于是「从 torch 2.11 开始」这个标题不成立，提交者后来也请大家忽略它。

**这个结论有边界**。实验是在 SXM 版 H100、另一个驱动版本上做的，提交者用的是 PCIe 版。它排除了「torch 2.11 本身就慢」，没有排除「torch 2.11 只在提交者那种机器上慢」。要排除后一种，得在提交者的机器上做同样的实验，截至 2026 年 12 月 issue 里没有。

### 4. 三种结论，不是两种

有人猜测原因是 #39763：前后处理都放进一个线程池，而池里默认只有 1 个线程。对照实验是把线程数改成 8。三次结果是 1654、2377、2429，不改时是 2345、2342、2314。

看最高的一次，快了；看均值，慢了。这时不要硬选一个。办法是算出「变化」本身的**置信区间**：真实的变化大概落在哪个范围里。再约定一个**门槛**，表示多大的退化才值得处理，然后看区间和门槛的位置：

![三种结论：退化、没有退化、分不出来](/img/in-post/performance-regressions-bisection-and-prevention-verdicts.svg)

| 区间的位置 | 结论 | 下一步 |
|---|---|---|
| 整段低于门槛 | 退化 | 继续找原因 |
| 整段高于门槛 | 没有退化 | 排除这个部件 |
| 跨在门槛上 | 分不出来 | 增加次数，或先降低波动 |

Table: 由区间和门槛得出结论

下面的脚本把这个判断写死，不用人看图。它用的是 Welch 方法，允许两组的波动不一样大：

```python title="compare.py：退化、没有退化，还是分不出来"
import math, statistics as st, sys

def t_quantile(p, df):
    """t 分布的分位数：数值积分加二分，不依赖第三方库。"""
    c = math.gamma((df + 1) / 2) / math.sqrt(df * math.pi) / math.gamma(df / 2)
    def cdf(x, n=2000):
        h = x / n
        f = [c * (1 + (i * h) ** 2 / df) ** (-(df + 1) / 2) for i in range(n + 1)]
        return 0.5 + h / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))
    lo, hi = 0.0, 50.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return lo

def compare(old, new, limit=0.10, level=0.90):
    """old、new 是吞吐（越大越好）；limit 是能接受的退化。"""
    a, b = st.mean(old), st.mean(new)
    va, vb = st.variance(old) / len(old), st.variance(new) / len(new)
    df = (va + vb) ** 2 / (va**2 / (len(old) - 1) + vb**2 / (len(new) - 1))
    half = t_quantile((1 + level) / 2, df) * math.sqrt(va + vb)
    lo, hi = (b - a - half) / a, (b - a + half) / a
    verdict = "退化" if hi < -limit else "没有退化" if lo > -limit else "分不出来"
    return (b - a) / a, lo, hi, verdict

if __name__ == "__main__":
    old, new = ([float(x) for x in s.split(",")] for s in sys.argv[1:3])
    limit = float(sys.argv[3]) if len(sys.argv) > 3 else 0.10      # 第三个参数是门槛
    d, lo, hi, verdict = compare(old, new, limit)
    print(f"{d:+.1%}  90% 区间 [{lo:+.1%}, {hi:+.1%}]  {verdict}")
    sys.exit({"没有退化": 0, "退化": 1, "分不出来": 125}[verdict])
```

把 #52630 里公布的三组原始数据喂给它：

```console title="三组对照的结论"
$ python3 compare.py 3067,3178,3131 2402,2433,2424              # v0.19.0 → v0.28.0
-22.6%  90% 区间 [-25.4%, -19.7%]  退化
$ python3 compare.py 3119.00,3034.29,2982.14 3315.23,3320.01,3084.15   # torch 2.10 → 2.11
+6.4%  90% 区间 [-0.4%, +13.2%]  没有退化
$ python3 compare.py 2345,2342,2314 1654,2377,2429              # 前端线程 1 → 8
-7.7%  90% 区间 [-39.0%, +23.5%]  分不出来
```

**说明**：

- torch 那组写的是「没有退化超过 10%」，不是「快了 6.4%」。区间包含 0，变快这件事没有得到证实；中位数的 +9% 也一样；
- 前端线程那组的问题不在次数，而在那一次 1654。提交者的观察是，开发版的第一次测量总是偏低（另一个开发版是 1704），4 批预热对它不够，所以应该加长预热再重测。直接把它删掉，等于挑数据；
- issue 里也有人用同样的思路分析过，区间的算法不同，三组的结论一致。

### 5. 部件之间有配合时

换一个部件不总是可行。新版 vLLM 可能调用了旧版 torch 没有的接口，装上就启动不了。这时有三种办法：

1. **找一个两边都支持的中间版本**。vLLM 在升级 torch 的那个提交前后，代码几乎相同，在那里换最干净；
2. **成对地换**。把 torch 和依赖它的包一起换，结论写成「这一组里有原因」，再往下分；
3. **绕开它单独测**。写一个只调用 torch 的小脚本，测同一个算子在两个版本上的时间。

还有一种情况：单独换 A 没有恢复，单独换 B 也没有恢复，一起换才恢复。这说明两处各占一部分，或者只有同时出现才慢。所以全部排除以后仍找不到，就从旧版本出发，**一块一块换成新的**，看加到哪一块时变慢。

### 6. #52630 停在哪里

| 嫌疑 | 证据 | 状态 |
|---|---|---|
| torch 2.11 | 只换 torch，没有退化 | 在另一台机器上排除 |
| 异步调度、32 位索引、客户端批大小 | 逐项改回，没有恢复 | 在提交者机器上排除 |
| 单线程的前后处理（#39763） | 三次结果波动 20% | 分不出来 |
| PCIe 版 H100 或那个驱动特有 | 没有人在两台机器上做同样的对照 | 没有测 |
| 每一步能装的 token 太少（`--max-num-batched-tokens`） | RTX 3090 上，同一个新版本从 8,192 调到 16,384，快 6.6%–7.7% | 提交者的机器上没有测 |
| 其余的提交 | 没有二分 | 没有测 |

Table: #52630 截至 2026 年 12 月的状态

「每一步能装的 token」是 2026 年 12 月 30 日才有人提出的。他在一张 RTX 3090 上开 8 个 API 进程，每边都按 8,192 个 token 的上限跑，较新的一个 main 提交比 v0.19.0 慢约 9%；只把新版的上限调到 16,384，就补回大半。但只开 1 个 API 进程时，两个版本的差距没有重现。两边的依赖也不同，所以他写明，不能由此断定 H100 上的原因。要在提交者的机器上试，只需改这一个参数。

单线程的前后处理也值得接着测。同类的 [#43444](https://github.com/vllm-project/vllm/issues/43444) 报告了评分接口变慢。修它的 [#49019](https://github.com/vllm-project/vllm/pull/49019) 在一张 RTX 4090 上测得：平均延迟从 v0.19.1 的 3.516 s 变成 v0.20.2 的 5.176 s，把预处理挪到单独的线程池后回到 3.429 s，三次用的 torch 相同。但三者的总耗时都是约 9 s，**变的是延迟，吞吐没有变**。那个 PR 后来关闭了，没有合并；接口、显卡也都和 #52630 不同，**不能当成 #52630 的结论**。

在 vLLM v0.35.0 里，生成类模型的前端线程默认是 4，向量模型仍然是 1（`vllm/config/model.py`）。要自己测，加上 `--renderer-num-workers 4`，用第二章的脚本各跑 5 次以上。

## 五、二分到一次改动

### 1. 几百个提交为什么只要测九次

嫌疑只剩一个仓库里的提交时，用**二分**：测正中间那个提交，快就说明问题在后一半，慢就在前一半。每测一次，范围减半。N 个提交要测约 log₂N 次：

| 提交数 | 最多测几次 | 每次 30 分钟，共 |
|---:|---:|---:|
| 16 | 4 | 2 小时 |
| 500 | 9 | 4.5 小时 |
| 1,157 | 11 | 5.5 小时 |
| 4,129 | 13 | 6.5 小时 |

Table: 二分的次数（后两行是 vLLM v0.19.0 的分叉点到 v0.21.0、v0.27.1 的提交数；每次 30 分钟是假设）

所以要先尽量把部件分清，但不必花时间手工筛提交：从 4,129 个筛到 1,157 个，只省 2 次。

### 2. 一次判断错误，结论就错了

二分的次数很少，代价是**每一次都要判断对**：

![二分的过程，以及一次误判的后果](/img/in-post/performance-regressions-bisection-and-prevention-bisect.svg)

第二段的后两次都判断对了，最后还是指向无关的第 13 个提交，而且 `git bisect` 不会报错。9 次全对的概率：

| 每次判断错的可能 | 9 次全对 |
|---:|---:|
| 5% | 63.0% |
| 1% | 91.4% |
| 0.1% | 99.1% |

Table: 每次判断的可靠程度与二分结论的可靠程度（按各次独立计算）

所以时间应该花在**让每次判断更可靠**上，再多测几个提交没有用。做法有三条：

- 两端先各测 5 次以上，确认旧的确实快、新的确实慢，差距是波动的好几倍；
- 判断「分不出来」时加测，不要猜；
- 二分结束以后，把找到的提交和它的**前一个**提交再交替测 5 次。这一步能发现前面任何一次误判。

### 3. 不用编译的二分

#### 3.1 装上某一个提交

编译一次 vLLM 要很久，但它的 main 分支上**每个提交都有现成的安装包**，官方文档写明可以用来二分性能问题。地址里带提交的完整哈希：

```bash title="装上某一个提交的 vLLM"
export VLLM_COMMIT=$(git rev-parse HEAD)      # 要用完整的 40 位哈希
uv pip install vllm --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/${VLLM_COMMIT}
```

#### 3.2 让脚本判断快、慢还是测不了

把安装、测试、判断合成一个脚本，交给 `git bisect run`。它的约定是：退出码 0 表示快，1 表示慢，125 表示这个提交测不了，跳过。`compare.py` 的退出码就是按这个约定写的。

```bash title="bisect_vllm.sh：对一个提交给出快、慢或跳过"
#!/usr/bin/env bash
# 用法：git bisect run ./bisect_vllm.sh <旧版本用同一个 measure 测出的几次结果，逗号分隔>
set -o pipefail
OLD=$1; HERE=$HOME/bisect; C=$(git rev-parse HEAD)
rm -rf "$HERE/venv"; uv venv -q "$HERE/venv" || exit 125
VIRTUAL_ENV=$HERE/venv uv pip install -q vllm --torch-backend=auto \
  --extra-index-url "https://wheels.vllm.ai/$C" || exit 125      # 没有安装包：跳过

cd "$HERE"                                    # 离开仓库目录，避免导入源码里的 vllm
venv/bin/python -c 'import vllm, torch; print(vllm.__version__, torch.__version__)' \
  | tee -a versions.txt || exit 125

measure() {                                   # 启动一次服务，测一次，输出一个数
  venv/bin/vllm serve BAAI/bge-m3 --gpu-memory-utilization 0.5 > serve.log 2>&1 &
  local pid=$!
  for _ in $(seq 300); do
    curl -sf localhost:8000/health >/dev/null && break
    kill -0 $pid 2>/dev/null || return 1
    sleep 2
  done
  client/bin/vllm bench serve --backend openai-embeddings --endpoint /v1/embeddings \
    --model BAAI/bge-m3 --dataset-name random --random-input-len 256 \
    --random-batch-size 32 --num-prompts 8192 --max-concurrency 64 \
    --num-warmups 128 --seed "$1" \
    --save-result --result-filename r.json >/dev/null
  local rc=$?
  kill $pid; wait $pid
  [ $rc -eq 0 ] && jq -r '.request_throughput * 32' r.json   # 每个请求 32 条，换算成条/秒
}

vals=""
for i in 1 2 3 4 5 6 7 8 9; do
  v=$(measure "$i") || exit 125
  vals="${vals:+$vals,}$v"
  [ "$i" -lt 3 ] && continue
  out=$(python3 compare.py "$OLD" "$vals"); rc=$?; echo "$out"
  [ -z "$out" ] && exit 125                   # compare.py 自己出错时退出码也是 1，不能当成「慢」
  [ $rc -ne 125 ] && exit $rc                 # 已经分得出来，不再加测
done
exit 125
```

#### 3.3 启动二分

```bash title="启动二分"
mkdir -p ~/bisect && cp compare.py ~/bisect/
uv venv ~/bisect/client && VIRTUAL_ENV=~/bisect/client uv pip install vllm==0.27.1   # 客户端固定一个版本
GOOD=$(git merge-base v0.19.0 origin/main)
BAD=$(git merge-base v0.21.0 origin/main)
git bisect start "$BAD" "$GOOD"
git bisect run ./bisect_vllm.sh "$OLD_RUNS"   # 先在旧端用同一段 measure 测 5 次得到，不能直接用 issue 里的数
git bisect log > bisect.log && git bisect reset
```

**说明**：

- 发布分支是从 main 上分叉出去的，安装包只覆盖 main，所以两端都取分叉点。取完先手工确认：旧端快，新端慢。如果新端不慢，原因在发布分支自己的几个提交里；
- `versions.txt` 记下每一步实际装上的 torch。二分中途 torch 也会跟着变，最后找到的如果正是升级 torch 的那个提交，就回到第四章，固定 vLLM 只换 torch；
- 门槛取总退化的一半左右，这样快的和慢的离门槛一样远，两边都判得出来。退化约 20%，用默认的 10% 合适；退化只有 5%，就给 `compare.py` 加第三个参数 `0.025`，并增加次数，次数怎么算见[第七章](#2-阈值从波动算出来)；
- 测到能分出来为止会略微增加误判，所以结束以后的那次复查不能省。

#### 3.4 在小仓库上先试一遍

`compare.py` 和 `git bisect run` 的配合，用一个 17 个提交的小仓库试过：第 11 个提交起换成慢的数据，第 12 个提交故意测不了。只有吞吐是给定的数，没有真的启动 vLLM：

```console title="git bisect run 在小仓库上的输出（节选）"
-0.1%  90% 区间 [-2.8%, +2.7%]  没有退化        ← 第 8 个
                                               ← 第 12 个：跳过
-0.1%  90% 区间 [-2.8%, +2.7%]  没有退化        ← 第 10 个
-22.6%  90% 区间 [-25.4%, -19.7%]  退化         ← 第 13 个
-22.6%  90% 区间 [-25.4%, -19.7%]  退化         ← 第 11 个
f39d811509071af0df4c75a0315c96d816bbf226 is the first bad commit
```

自己的仓库没有现成安装包时，要在脚本里编译。编译怎样省时间、kernel 级别的判据怎样写，见[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html#3-一次退化怎样追到具体实现)。

### 4. 例子：一个月的二分

EROICA 论文附录 B 的案例 5 是一次强化学习训练，跑在一台 8 张 H800 的机器上。团队从版本 A 升到版本 B，两个版本相隔几百个提交，一步从约 22 秒变成约 26 秒。客户确认每一步的工作量没有变。

按上面的算法，500 个提交只要 9 次。实际上 20 名工程师用了一个月。论文没有逐条列出时间花在哪里，只说了二分的规模和最后的发现。从结果看，至少有两件事让它难查：

- 改动不在训练代码里。改的是推理进程的通信后端，而训练团队不知道推理进程也在这台机器上；
- 每个 kernel 都只慢一点，没有哪个函数特别突出，时间线上看不到目标。

二分能找到「哪一次改动」，但看着那个提交，仍然要说清它凭什么影响训练。这是下一章的事。

## 六、从改动到原因

### 1. 每个函数都变慢，先查谁在抢

比较改动前后的时间线，结果有两种形状：

| 形状 | 说明 | 往哪里查 |
|---|---|---|
| 一两个函数变长，其余不变 | 这个函数的实现、输入形状或配置变了 | 它自己：[《推理变慢》](/slow-inference-from-ttft-and-tpot-to-root-cause.html#1-先看实际跑的是哪个-kernel)、[《训练变慢》](/slow-training-from-step-time-to-root-cause.html#2-只有一种-kernel-变慢看形状和实现) |
| 所有函数都变长一点 | 它们共用的东西变少了 | 频率、同一张卡上的别的进程、CPU 配额 |

Table: 改动前后两种不同的形状

案例 5 是第二种：多数 kernel 和通信都略微变慢，各张卡之间没有差别，可以排除个别硬件。论文的反思正是这一条：活没有变，每个函数却都变重了，这本身就指向资源争抢。

真正的原因是同机的另一组进程。**强化学习训练**有两类进程：训练进程更新参数，推理进程用新参数生成数据，所以参数更新以后要同步过去。这次任务的推理本来应该在远端跑，因为疏忽，本机也启动了一组。它们不处理任何请求，却一直在反复同步。

- 版本 A 里，同步用 Gloo，走 CPU 和 TCP，不占 GPU；
- 某个提交把后端换成 NCCL。NCCL 的集合通信由 GPU 上的 kernel 执行，要占用 SM，于是和训练抢同一张卡。

![闲置的推理进程和训练抢同一张 GPU](/img/in-post/performance-regressions-bisection-and-prevention-same-gpu.svg)

换成 NCCL 这个改动本身没有错，单独测推理也会更快。**它只有和「推理进程不该在这里」同时出现，才让训练变慢**。只看提交的内容，很难想到这一层。用[第三章第 6 节](#6-先看清机器上所有的进程)的命令，在宿主机上一眼就能看到那组推理进程。

### 2. 找到原因的三个条件

找到嫌疑提交以后，满足三条才算结束：

1. **在最新版本上只撤销这一处，速度恢复**。只在旧提交上比较不够，后面可能还有第二处退化；
2. **能说清它通过什么变慢**，并且用另一种数据看到。案例 5 里，「NCCL 占用 SM」可以用 `nvidia-smi pmon` 看到推理进程的 SM 占用从 0 变成非零；
3. **恢复的量对得上**。退化 20%，撤销以后只恢复 8%，说明还有别的原因。

撤销的办法从便宜到贵：改一个参数，设一个环境变量，`git revert` 那个提交再安装。

### 3. 在最初的机器上验证

修好以后，回到**第一个报告变慢的环境**再测。#52630 说明了为什么：这位贡献者的机器上看着只差 4%，提交者在自己的机器上测同一时期的开发版，仍然慢 25% 左右（3,125 对 2,334）。

还要确认修复真的在测的那个版本里。提交者复测时也测了 v0.28.0，没有恢复，因为这个发布分支切出来的时候，两个相关的修复都还没有合并：

```bash title="确认某个提交在不在某个版本里"
git merge-base --is-ancestor <提交的哈希> v0.28.0 && echo 在 || echo 不在
git tag --contains <提交的哈希> | head       # 哪些版本包含它
```

修复如果是单独挑到发布分支上的，哈希会变，第一条会显示「不在」。这时用 `git log v0.28.0 --grep '#53464'` 按 PR 编号找。

### 4. 暂时修不了

原因没有找到，业务不能等。按影响从小到大选：

| 办法 | 适合 | 代价 |
|---|---|---|
| 把那个默认值显式写回旧值 | 原因是参数 | 要记下来，修好以后去掉 |
| 固定旧部件，其余照常升级 | 原因是 torch 或某个库 | 以后可能装不到一起 |
| 整个退回旧版本 | 原因没找到 | 拿不到新版本的修复，包括安全修复 |
| 接受退化，加机器 | 必须用新版本的功能 | 慢 20%，要多 25% 的机器 |

Table: 修好之前的四种处理

最后一行的算法：每台只剩原来的 0.8，要同样的总吞吐，机器数是 1 ÷ 0.8 = 1.25 倍。

无论选哪种，都向上游报告。#52630 的报告写得完整：硬件和驱动、完整的启动命令、每个版本的数、已经排除了什么、自己没有做什么。别人因此能直接接着做，标题里的错误判断也很快被纠正。

## 七、防止再发生

### 1. 基准要测什么

**基准**是一组固定的测试：负载、参数、机器都不变，只有被测的软件变。每次升级都跑它，变慢在上线之前就能看到。

一个基准通常不够，因为不同的负载走不同的代码。#52630 里，换一个更大的向量模型，从 v0.19.0 到 v0.27.1 的退化从 20% 变成 11%。只测生成类模型，则完全看不到它。按**自己线上有的负载**选，每类一个：

| 基准 | 固定什么 | 记录什么 | 主要能发现 |
|---|---|---|---|
| 单请求延迟 | 并发 1，输入 256，输出 256 | TTFT、TPOT | kernel、每步的固定开销 |
| 满载吞吐 | 并发加到吞吐不再上升 | 每秒 token、P99 TPOT | 调度、批处理、API 进程 |
| 长输入 | 输入 32K，输出 16 | TTFT | prefill、注意力 |
| 有特殊路径的负载 | 结构化输出、向量模型、多模态 | 吞吐 | 只有它才走的代码 |
| 训练 | 固定模型和数据，跑 200 步，去掉前 50 步 | 一步时间的中位数和 P99 | 数据、计算、通信 |

Table: 性能基准的最小组合（长度和步数是本文建议的起点）

负载分好类以后，每一类的结果单独判断，不要合成一个平均分：一类慢了 20%，在五类的平均里只剩 4%。

### 2. 阈值从波动算出来

门槛定 5% 还是 1%，不能随便选。`compare.py` 要求**整个区间**都在门槛的同一边，才给出「退化」或「没有退化」。测量波动大、次数又少，区间就很宽，会跨在门槛上，结果是「分不出来」。

要让没有变化的版本在 95% 的情况下顺利通过，每边大约要测这么多次：

$$
n \approx 2 \times \left( \frac{3.3 \times CV}{L} \right)^2
$$

L 是门槛。3.3 是两个 1.65 相加：一个是 90% 区间的半宽，另一个是给测量波动留的余量，两者都以标准误为单位。

**门槛不等于能发现的退化**。按上式的次数去测，结果取决于真实退化有多大：

| 真实的退化 | 多半得到 | 原因 |
|---|---|---|
| 0 | 没有退化（约 95%） | 离门槛有一个 L 的距离 |
| 正好等于门槛 L | 分不出来（约 90%） | 区间的中心就在门槛上，测再多次也一样 |
| 门槛的 2 倍，2L | 退化（约 95%） | 又离门槛有一个 L 的距离 |

Table: 真实退化的大小与判断结果（按 compare.py 的判据模拟）

所以**能可靠发现的退化是门槛的 2 倍**。想抓住 6% 的退化，门槛要定 3%。

| 门槛 L | 能可靠发现 | CV = 0.5% | CV = 1% | CV = 2% |
|---:|---:|---:|---:|---:|
| 10% | 20% | 3（下限） | 3（下限） | 3（下限） |
| 5% | 10% | 3（下限） | 3（下限） | 5 |
| 3% | 6% | 3（下限） | 4 | 11 |
| 1% | 2% | 7 | 23 | 87 |
| 0.1% | 0.2% | 545 | 2,178 | 8,712 |

Table: 每个版本要测的次数（至少测 3 次；前四行按 compare.py 的判据模拟得到，次数少时比公式多 1 到 2 次；最后一行按公式计算）

式子里要紧的是**平方**：门槛小一半，次数就要变成原来的 4 倍；波动减一半，次数少到四分之一。

用起来分三步：

1. 同一个版本测 10 次，算出 CV；
2. 定下想发现多大的退化，门槛取它的一半；
3. 从表里查次数。负担不起，就先降低波动，或者接受只能发现更大的退化。

例如 CV 为 2%，想发现 6% 的退化：门槛 3%，每边测 11 次。只测 7 次，没有变化的版本也有约六分之一的机会得到「分不出来」；只测 5 次，这个机会接近三分之一，每晚跑一次，大约三天就有一天白查。

```bash title="同一个版本重复测，算出 CV"
jq -r .request_throughput results/old-*.json | python3 -c '
import statistics as s, sys
v = [float(x) for x in sys.stdin]
print(f"n={len(v)}  均值={s.mean(v):.0f}  CV={s.stdev(v)/s.mean(v):.2%}")'
```

**降低波动比增加次数划算**。独占机器、固定 GPU 频率、固定 CPU 核、每次重启服务，把 CV 从 2% 降到 0.5%，门槛同样是 1%，次数从 87 降到 7。固定频率的命令是 `nvidia-smi -lgc <频率>`，测完用 `nvidia-smi -rgc` 恢复。固定频率以后测的是代码的差别，不是线上的绝对速度。

### 3. 0.005% 是怎样发现的

Meta 的 [FBDetect](https://tangchq74.github.io/FBDetect-SOSP24.pdf) 在线上能发现小到 0.005% 的退化。照上面的公式，门槛要定 0.0025%，CV 为 2% 时每边约 1,400 万次，单独的基准做不到。它靠的是另一种条件：

- **样本极多**：监控约 80 万条时间序列，来自数百个服务、数百万台服务器，随机的波动互相抵消；
- **看得更细**：不看整个服务的 CPU，而是看单个函数占多少。一个函数只占 1% 的 CPU，它自己慢 5%，整个服务只慢 0.05%，但在函数这一级，5% 很显眼；
- **过滤假的退化**：过一会儿自己恢复的、按天或按周重复的、只是把代码从一个函数挪到另一个函数的，都去掉。论文里，函数一级的报警有 34% 属于最后一种。

机器不多的团队，这三条里能用的是第二条。基准除了记总吞吐，再存一份各阶段或各 kernel 的时间。总吞吐变 1% 看不出来，某个 kernel 慢 10% 看得出来。

### 4. 和固定的基线比

每次升级只和上一版比，有一个漏洞：每次慢一点点，每次都通过。

![每个版本慢 1%，两种比法](/img/in-post/performance-regressions-bisection-and-prevention-slow-drift.svg)

所以同时做两个比较：和上一版比，知道是不是这一版引入的；和**固定的基线**比，知道总共慢了多少。基线是一个留着不删的旧版本，**每次都和新版本一起重测**，不用当年存下的数字，否则驱动和机器的变化也会算进来。

有意接受一次退化（例如为了修一个错误）时，换一个新基线，并写下原因和日期。

### 5. 什么时候跑

| 时机 | 跑什么 | 花多少 | 门槛 |
|---|---|---|---|
| 每次合入代码 | 单请求延迟，一个小模型，新旧各 3 次 | 一张卡，约半小时 | 10%，只拦明显的 |
| 每晚 | 全部基准，次数按上面的表，例如 CV 压到 1% 时各 5 次 | 一台机器，几小时 | 由 CV 和次数定，例如 3% |
| 每次升级镜像前 | 全部基准，加上固定基线 | 同上 | 对上一版 3%，对基线 5% |
| 上线以后 | 不另外跑，看线上指标 | | 只报警，再回到基准上确认 |

Table: 四个时机的性能检查（时间和门槛是示意，按自己的 CV 调整）

每晚跑一次有一个直接的好处：一天只有几十个提交，出了问题二分 5、6 次就能找到。等到升级时才发现，就是几千个提交，外加驱动、torch 一起变。

把每晚的检查写成一个命令，用 `compare.py` 的退出码决定是否报警：

```bash title="nightly_check.sh：和上一版、固定基线各比一次"
#!/usr/bin/env bash
nums() { jq -r .request_throughput "$1"/*.json | paste -sd, -; }
status=0
for pair in previous:0.03 baseline:0.05; do      # 和谁比 : 门槛
  ref=${pair%:*}
  out=$(python3 compare.py "$(nums results/$ref)" "$(nums results/today)" "${pair#*:}"); rc=$?
  echo "$ref: $out"
  if [ $rc -ne 0 ]; then status=1; fi          # 退化或分不出来，都要有人看
done
exit $status
```

两个门槛照自己的 CV 和次数改。**「分不出来」也算没有通过**：次数够的时候，没有变化的版本只有约 5% 会落到这里，所以多半是波动突然变大，或者真有一个和门槛差不多大的退化。先加测一轮，仍然分不出来再查。

### 6. 每次都要存下来的东西

下一次出事时，能不能在一小时内排除大半，取决于这一次存了什么：

- 每次测量的原始值，不只是均值；
- 第三章的三份列表：包的版本、参数默认值、启动日志里的最终配置；
- 驱动版本、GPU 型号、机器名，以及当时占着 GPU 的进程；
- 一份各 kernel 的时间线，新旧两版可以直接对比；
- 镜像的摘要（`sha256:…`），不只是标签，标签可能被重新指向别的内容。

{% raw %}
```bash title="record.sh：跑基准时顺手存下环境"
D=results/$(date +%F); mkdir -p "$D"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv > "$D/gpu.csv"
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv > "$D/procs.csv"
docker image inspect --format '{{join .RepoDigests "\n"}}' "$IMAGE" > "$D/image.txt"
docker logs "$NAME" > "$D/serve.log" 2>&1
hostname > "$D/host.txt"
```
{% endraw %}

## 八、本文小结

- 变慢要先重复测。旧版本在同一台机器上重测，数字回到原来，才说明环境没有变。
- 只比同一台机器上、交替测出来的数。跨机器只能比各自的比值。
- 升级时一起变的有四类：部件版本、默认值、代码路径、软件以外的东西。前两类用命令列全。
- 时间上吻合只是嫌疑。#52630 里，torch、异步调度、线程池从同一处开始变，只换 torch 的实验没有看到退化。
- 对照有三种结论：退化、没有退化、分不出来。分不出来就加测或降低波动，不要硬选。
- 二分几百个提交约九次，可靠程度取决于每次判断。每次错 5%，九次全对只有 63%。
- 每个函数都变慢一点，先查谁在抢资源；动手二分之前，先列出机器上所有的进程。
- 门槛由波动和次数决定，能可靠发现的退化是门槛的 2 倍。降低波动比增加次数划算。
- 既和上一版比，也和固定的基线比，才能发现一点点累积的退化。

| 看到什么 | 结论 | 做什么 |
|---|---|---|
| 旧版本重测也变慢了 | 不是这次升级 | 查机器、驱动、同机任务 |
| 基准没有变慢，线上变慢 | 负载变了 | 看请求长度、并发、命中率 |
| 换回一个默认值就恢复 | 原因是参数 | 显式写上旧值，报给上游 |
| 固定其余，换 torch 就恢复 | 原因在 torch 或它带的库 | 单独测算子，报给 PyTorch |
| 只剩一个仓库的提交 | 可以二分 | `git bisect run` |
| 三次结果相差 20% | 分不出来 | 先找波动的来源 |
| 每个 kernel 都慢一点 | 有人在抢 | `nvidia-smi pmon` |

Table: 性能回归的判断对照表

**升级前后的检查清单**：

1. 升级前，旧版本在目标机器上测 5 次以上，记下 CV；
2. 存下包列表、参数默认值、最终配置、占着 GPU 的进程；
3. 升级后，新旧交替各测 5 次，用区间和门槛判断；
4. 慢了，先重测旧版本，再看同机进程，再逐项换回默认值，再换大部件；
5. 只剩一个仓库时二分，找到以后和前一个提交交替复测；
6. 在最新版本上只撤销这一处，确认恢复的量对得上，回到最初的机器验证；
7. 把发现它的那个负载加进基准。

**配套代码**：`ab.sh`、`compare.py`、`bisect_vllm.sh`、`nightly_check.sh`、`record.sh` 在 [ai-learning-labs 的 performance-diagnosis 目录](https://github.com/arganzheng/ai-learning-labs/tree/main/performance-diagnosis)。`compare.py` 只要 Python 标准库；其余的要 Docker、vLLM 和一张 NVIDIA GPU。

## 九、自测

1. 升级后吞吐从 1,000 降到 950。把旧版本重测一遍，得到 955。下一步查什么？
   <details markdown="1"><summary>答案</summary>

   查环境，不查新版本。旧版本在今天的环境里也只有 955，说明驱动、机器、同机任务或负载变了。
   </details>

2. 三个改动都在变慢的那个版本里第一次出现。能不能说其中一个是原因？
   <details markdown="1"><summary>答案</summary>

   不能，只能说都有嫌疑，而且同一个版本里还有别的提交。要一次只改回一个，看速度是否恢复。
   </details>

3. 旧版本三次是 100、102、98，新版本三次是 97、60、99。门槛是 10%。结论是什么，下一步做什么？
   <details markdown="1"><summary>答案</summary>

   分不出来：新版本的波动太大，区间跨过门槛。先查 60 那一次发生了什么，例如同卡有没有别的进程，再重测。不能直接删掉它。
   </details>

4. 要在 2,000 个提交里二分，每次判断错的可能是 2%。全部判断对的概率大约是多少？
   <details markdown="1"><summary>答案</summary>

   最多 11 次，0.98^11 ≈ 80%。所以结束以后，要把找到的提交和前一个提交再交替测一遍。
   </details>

5. 训练每个 kernel 都慢了约 15%，各张卡一样，频率正常。先查什么？
   <details markdown="1"><summary>答案</summary>

   查同一张卡上有没有别的进程：`nvidia-smi --query-compute-apps` 和 `nvidia-smi pmon`，在宿主机上执行。所有函数一起变慢，说明它们共用的资源被分走了。
   </details>

6. 基准的 CV 是 2%，每个版本测 3 次，门槛定成 1%。会发生什么？
   <details markdown="1"><summary>答案</summary>

   结果几乎总是「分不出来」，没有变化的版本也只有约一成能通过。门槛 1% 每边要测 87 次。测 3 次只撑得起 10% 的门槛，能可靠发现的是 20% 的退化；想更灵敏，先降低波动，再增加次数。
   </details>

7. 最近 10 个版本，每次和上一版比都在 1% 以内，用户却说比半年前慢了很多。检查漏了什么？
   <details markdown="1"><summary>答案</summary>

   漏了和固定基线的比较。每版慢 1%，10 版以后只剩原来的 90.4%。保留一个旧版本，每次和新版本一起测。
   </details>

[^q0]: 先在同一台机器上交替重测，确认不是波动。再列出一起变了的部件和默认值，一次只换回一块，直到只剩一个仓库的提交，然后二分：几百个提交约九次，每次用区间判断快、慢还是分不出来。最后说清它通过什么变慢，并在最初的机器上确认撤销它就能恢复。详见[第三章](#三列出一起变了什么)、[第四章](#四一次只换一个部件)和[第五章](#五二分到一次改动)。

[^q1]: 把线上有的每类负载做成固定的基准，每晚和每次升级前都跑。门槛由测量的波动和次数算出来，能可靠发现的退化是门槛的 2 倍；既和上一版比，也和固定的基线比。每次存下原始值、部件版本、最终配置和同机进程。详见[第七章](#七防止再发生)。
