---
layout: post
series: performance-diagnosis
title: "全栈性能诊断（02）：训练变慢——从一步的时间追到根因"
subtitle: "Slow Training: From Step Time to Root Cause"
tags: [性能诊断, 分布式训练, 可观测, AI, AI-Infra]
catalog: true
date: 2026-10-10
updated: 2027-01-02
---

> **更新 @2026-12-31**：本文引用的是 PyTorch v2.16.0。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

Hugging Face 用 384 张 H100 训练 SmolLM3。小规模试跑时吞吐一直平稳，正式训练启动几小时后却反复陡降。模型、节点数、并行方式都没有变，变了的只有三样：数据从子集换成完整的 24 TB，训练步数从试跑的规模换成 11T token 对应的步数，硬件连续满负荷运行。

> **一步比预期慢，怎样分清是数据、计算、通信，还是一张慢卡拖住了所有人？[^q0]怀疑硬件的时候，凭什么说不是硬件？[^q1]**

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
        C3["<b>全体慢还是少数卡慢（第三章）</b><br/>• 同一步里比较各 rank 的计算时间<br/>• 等待最短的那个 rank 才是慢的<br/>• 任务不停，也能抓慢 rank 的时间线"]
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
| 三 | 全体慢还是少数卡慢 | 各 rank 计算时间和等待时间的比较<br/>慢的总是同一个 rank，还是每步在换<br/>把机器分组重跑，怎样用两轮找到坏机器<br/>任务不停，抓慢 rank 的时间线 | MegaScale：约 0.5% 的机器偏慢<br/>Imbue：48 台分组重跑 |
| 四 | 数据 | 存储、解码、加载器、拷贝到显存四段<br/>磁盘读延迟和吞吐曲线对齐<br/>加载器的开销会不会随步数、序列长度变大 | SmolLM3 的两个原因<br/>FLARE：序列从 4k 变成 64k，生成 mask 的开销按平方增长 |
| 五 | 计算 | 先单独测 GPU，再下「卡坏了」的结论<br/>频率下降和单个 kernel 变慢的区别<br/>换框架后矩阵形状不对齐 | SysOM-AI 案例 1：1410 MHz 降到 1200 MHz<br/>FLARE：FFN 宽度 33936 变成 8484 |
| 六 | 通信 | 用数据量和带宽算出应有的时间<br/>带宽没变、时间变长，就是有人晚到<br/>四台机器的重传怎样拖慢 24 台 | MegaScale：MFU 逐步下降<br/>ROCm 博客：吞吐降 23% |
| 七 | 主机 | kernel 耗时相同，提交时间不同<br/>CPU 被抢、中断、内核锁、日志、垃圾回收<br/>所有 rank 一起变慢时，只能和过去比 | SysOM-AI 案例 2、3、4<br/>Greyhound：看着像 GPU 慢，其实是 CPU 被抢 |
| 八 | 完整走一遍 SmolLM3 | 第一次：存储<br/>第二次：任选一台机器都能复现，不是个别硬件<br/>第三次：只改总步数，陡降跟着变 | SmolLM3 |
| 九、十 | 小结与自测 | 一张从形状到方向的对照表 | |

Table: 本文的章节安排

命令和指标名对照过各自版本的源码或文档。脚本验证到下面这一步，都还没有在真实的多机训练上运行过：

| 脚本 | 验证到哪一步 |
|---|---|
| 记录每一步的耗时（第二章） | 用空的训练函数跑通 |
| 比较各 rank（第三章） | 4 个 CPU 进程，其中一个故意慢 25%，能指出是哪个 |
| Slurm 分组重跑（第三章） | 用假的 `scontrol`、`srun` 检查过分组正确 |
| 任务不停抓时间线（第三章） | PyTorch 2.16.0、2 个 CPU 进程：抓取期间训练走了 87 步没有停，取到两个 rank 的时间线，里面各有 60 多次训练线程的 `aten::mm`；GPU 上的 kernel 没有试 |
| 看预取队列、按输入形状汇总（第四、五章） | 语法检查 |
| 只跑加载器（第四章） | 用假的加载器跑通 |
| 统一垃圾回收（第七章） | 用空的训练函数跑通 |

Table: 本文的脚本各自验证到哪一步

预期的一步时间是推算：全局 batch 约 2.36M token（192 × 3 × 4096），384 张卡每张每秒 14,000 token，2.36M ÷ (384 × 14,000) ≈ 0.44 s。Playbook 没有写明 14,000 是不是每张卡的数；按每张卡理解，训完 11T 个 token 要约 24 天，和 Playbook 计划的约 4 周相符，所以按每张卡理解。

### 2. 本篇接在哪里

- 一份 trace 怎样拆成七项损失，见[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html#二七项各在时间线上什么样)；本篇从「哪一项变大了」接着往下追到机器和进程。
- 渐渐变慢的六种常见原因（显存碎片、日志过多、数据源变慢、降频、checkpoint 变慢、主机内存泄漏），见[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html#5-渐渐变慢三天里从-12-秒到-135-秒)；本篇第七章讲这些都排除以后怎么办。
- 慢卡的成因表和两种检测器，见[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html#三慢的卡定位是谁为什么慢)；本篇第三章直接用检测结果。
- 通信本身慢，进[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#八慢的判别树)的「慢」那棵树；本篇第六章只负责判断该不该进。
- 样本轻重不均的判别，见[《多模态训练的配置与排障》](/multimodal-training-configuration-and-troubleshooting.html#六常见问题的信号与排查路径)。

## 二、一步慢了多少，是什么形状

### 1. 先算预期的一步时间

一步该多久，用三个数就能算：

$$
t_{\text{一步}} = \frac{\text{全局 batch 的 token 数}}{\text{卡数} \times \text{每张卡每秒的 token 数}}
$$

SmolLM3 的全局 batch 是 192 × 3 × 4096 ≈ 2.36M 个 token，384 张卡，每张卡每秒 14,000 个 token，一步约 0.44 s。每张卡 14,000 这个数怎样换算成 31% 的 MFU，见[《诊断方法》](/performance-diagnosis-bounds-and-elimination.html#3-训练的一步怎么算)。

这个数有两个来源可以选：硬件峰值乘一个合理的 MFU，或者自己小规模试跑的结果。后一种更好用。SmolLM3 团队在正式训练之前就用 48 台机器跑过短的试验，吞吐一直稳定，所以正式训练一掉下来，他们立刻知道不正常。

### 2. 六种曲线形状

把每一步的吞吐画出来，先看形状，不急着看数值。形状由「原因在时间上怎样出现」决定，所以能先去掉一批可能。

![每一步的吞吐，六种形状](/img/in-post/slow-training-from-step-time-to-root-cause-shapes.svg)

Imbue 在训练 70B 模型之后，公开了一份[从 MFU 曲线到原因的对照](https://imbue.com/research/70b-infrastructure/)。整理如下：

| 形状 | Imbue 看到的具体数字 | 他们找到的原因 |
|---|---|---|
| 一开始就低，一直稳定 | 不到预期的十分之一 | InfiniBand 交换机的问题，或者网卡和 GPU 之间的 PCIe 降了宽度 |
| 一开始就低，一直稳定 | 预期的 30% | 某一台机器的 GPUDirect RDMA 没有设好 |
| 一开始就低，一直稳定 | 预期的 60%–80% | InfiniBand 链路坏了一条，或者 CPU 被降频 |
| 掉一下就恢复，间隔固定 | 单个 batch 掉到十分之一 | checkpoint 或评测 |
| 掉一下就恢复，间隔不定 | 约 15 分钟一次，掉到十分之一 | 同一台机器上别的 CPU 任务 |
| 越来越低，重启后恢复 | 掉得越来越频繁 | 各机器的 Python 垃圾回收错开发生 |
| 反复掉到固定的比例 | 约 15 s 一次，掉到 70% | GPU 因温度或供电降频 |
| 围着略低的值抖动 | 90%–100% 之间 | 上层网络的链路时断时续 |

Table: Imbue 的 MFU 曲线形状和对应的原因

这张表来自一个集群，不是规律。用它决定先查什么，不要用它下结论。它能给出的可靠判断是排除：

- **一开始就慢**：和运行时间有关的原因可以往后放，例如碎片、泄漏、索引增长。
- **突然变慢，之后不变**：去对那个时刻发生了什么，例如机器事件、存储切换、别的任务启动。
- **间隔固定**：先数间隔。正好等于保存 checkpoint 的步数，就不用再查。
- **重启后恢复**：原因在进程的状态里，不在硬件上。过热是例外：重启时 GPU 凉了下来，也会先恢复一阵。

### 3. 要看每一步的值

训练框架默认往往每 10 步或 100 步打印一次，数字是这段时间的平均。一次停 4 s 的垃圾回收，平均到 100 步里每步只多 40 ms，看着像「整体慢了一点」。

所以排查时要拿到每一步的耗时。如果日志里只有平均值，临时加一行：

```python title="记录每一步的耗时，不做平均"
import time
t0 = time.perf_counter()
for step in range(start, total):
    train_step()
    t1 = time.perf_counter()
    if rank == 0:
        step_log.write(f"{step},{t1 - t0:.4f}\n")     # 写到本地盘，由文件缓冲，不逐行刷新
    t0 = t1
```

这里不需要 `synchronize`。CPU 虽然是异步提交的，但每一步总有一处要等 GPU（取 loss、梯度裁剪判断），稳定以后 CPU 走一步的时间就等于 GPU 走一步的时间。单独某一步的数会有少许错位，形状不受影响。

## 三、全体慢还是少数卡慢

### 1. 等待最短的那个才是慢的

同步训练的每一步都要等齐所有 rank。一个 rank 慢，所有 rank 的一步都一样慢，所以只看一步的总时间分不出谁慢。要把它拆成两部分：自己算了多久，等别人等了多久。

![前向之后要等齐 8 个 rank（示意）：等得最少的那个才是慢的](/img/in-post/slow-training-from-step-time-to-root-cause-8-ranks.svg)

注意 rank 1 到 rank 7 的通信都「变长」了 7 ms，只看它们会以为网络有问题。真正慢的 rank 0，通信反而最短。

阿里的 [SysOM-AI](https://arxiv.org/abs/2603.29235) 正是这样发现一张过热的卡的：8 个 rank 里，rank 0 每次进入 ReduceScatter 都比别人晚 0.4 ms。再比 GPU 上的前向时间，rank 0 是 1.77 s，正常的 rank 7 是 1.65 s，慢 7.3%。论文没有写明这两个时间是多少步累计的，所以不能拿它们的差去和 0.4 ms 对。

### 2. 怎样量每个 rank 的计算时间

只量不含通信的那一段，再把所有 rank 的数收到一起。数据并行时，前向通常不含跨副本的通信，适合用来比：

```python title="每 50 步比较一次各 rank 的前向时间和取数据时间"
import torch, torch.distributed as dist

def compare_ranks(step, t_data, t_fwd):
    mine = torch.tensor([t_data, t_fwd], device="cuda")
    all_ = [torch.empty_like(mine) for _ in range(dist.get_world_size())]
    dist.all_gather(all_, mine)
    if dist.get_rank() == 0:
        t = torch.stack(all_).cpu()
        for name, col in (("data", t[:, 0]), ("fwd", t[:, 1])):
            med = col.median(); top = col.topk(3)
            print(step, name, f"中位 {med:.4f}",
                  [(int(i), f"{v / med:.3f}x") for v, i in zip(top.values, top.indices)])
```

`t_fwd` 用 `torch.cuda.Event(enable_timing=True)` 在前向的两头各记一次，过几步再读 `elapsed_time`，这样不用同步。张量并行的前向里有通信，要改成比单个 kernel 的耗时。Megatron 自带的检测器和 torchft 的做法，见[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html#3-两个现成的检测器)。

结果有三种：

| 看到的 | 说明 | 去哪里 |
|---|---|---|
| 总是同一个 rank 最慢 | 问题跟着机器或卡走 | 第五章、第七章，只查那一台 |
| 每次换一个 rank | 问题跟着数据，或者每台机器都偶尔停一下 | 第四章查样本长短，第七章查垃圾回收 |
| 各 rank 差不多，但都比以前慢 | 全体变慢，横向比较没有用 | 和过去比，看最近改了什么 |

Table: 比较各 rank 的计算时间，三种结果

### 3. 同一台机器一直慢，最多能拿回多少

一张卡慢 7%，换掉它，整体最多快 7%。实际常常更少，因为换掉最慢的，还有第二慢的。

字节跳动的 [MegaScale](https://arxiv.org/abs/2402.15627) 给了一个实测的参照：约 0.5% 的机器明显偏慢，同样的前向计算多花约 10% 的时间；把它们隔离以后，MFU 提高了约 0.7%。原文没有给出前向占一步的比例，所以不能从 10% 推出 0.7%；但它说明，慢卡慢了多少，不能直接当成换掉它的收益。隔离和放回一台节点的流程，见[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)。

### 4. 没有逐 rank 的计时，就分组重跑

有时拿不到各 rank 的时间：代码不能改，或者任务一启动就失败。这时把机器分组，每组单独跑一个小任务。

![48 台机器里有 1 台坏的，两轮分组找到它](/img/in-post/slow-training-from-step-time-to-root-cause-grouping.svg)

48 台机器逐台测要 48 次。Imbue 的办法是分两轮：先按 8 台一组分 6 组，再换一种分法，按 6 台一组分 8 组。两轮都慢的那一组和那一组，交点就是坏机器。两轮各自可以同时跑，所以实际只花两次小任务的时间。

两个限制：

- 分组以后，问题必须还能出现。只有 48 台一起跑才出现的问题（例如上层交换机拥塞），分组会让它消失。
- 有两台坏机器时，交点最多有四个，要对这四台再单独测一次。

```bash title="Slurm 上按组跑：每组 8 台，跑同一个 50 步的小任务"
nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
for g in $(seq 0 5); do
  list=$(IFS=,; echo "${nodes[*]:$((g*8)):8}")
  srun --overlap -N8 --nodelist="$list" --ntasks-per-node=8 \
       bash run_small.sh > "row_$g.log" 2>&1 &
done; wait
```

### 5. 四个方向在 GPU 时间线上的样子

范围缩小到「全体」或「某一台」以后，抓一步的时间线，看时间多在哪里。四种慢法的样子不同：

![同样的 4 个 kernel 加一次通信，四种慢法在 GPU 时间线上的样子](/img/in-post/slow-training-from-step-time-to-root-cause-four-directions.svg)

判断的次序是：先看有没有空隙，再看空隙在哪，没有空隙才看 kernel 的长度。抓时间线的办法见[《PyTorch 性能优化与调试》](/pytorch-performance-optimization-and-debugging.html#四度量3profiler-与-nsight怎么看出瓶颈属于哪一类)。**要抓慢的那个 rank，再抓一个正常的 rank 对照**，不要只抓 rank 0。

### 6. 任务不停，抓慢 rank 的时间线

时间线要用 profiler 抓，而常见的写法是把 `torch.profiler` 写进训练代码，改完重启。任务已经慢下来的时候，这样做有两个问题：重启要花时间，而且重启以后可能就不慢了。

PyTorch 2.16.0 的调试服务可以在运行中抓。启动时让每个 rank 开一个小的 HTTP 服务，平时不做事，要抓的时候再发请求：

```python title="训练启动时打开调试服务（实验性接口）"
import os
from torch.distributed.debug import start_debug_server

start_debug_server(                                         # 每个 rank 都要调用，放在 init_process_group 之后
    port=25999,                                             # 汇总的网页，只在 rank 0 上
    worker_port=26000 + int(os.environ["LOCAL_RANK"]),      # 每个 rank 自己的服务；不写就是随机端口
)
```

前面几节已经指出是哪个 rank 慢，就只抓它，再抓一个正常的，两边同时开始：

```bash title="同时抓一个慢的 rank 和一个正常的 rank，各 3 秒"
grab() { curl -sf -X POST "http://$1/handler/torch_profile?duration=3" -o "$2"; }
grab <慢的机器>:<26000 + LOCAL_RANK> slow.json &
grab <正常的机器>:<26000 + LOCAL_RANK> normal.json &
wait       # 两份都能用 https://ui.perfetto.dev 打开
```

**说明**：

- `duration` 要盖住两三步。一步 0.44 s，抓 3 秒大约有 6 步；一步 5 s，就要抓 15 秒。
- 抓的这几秒，这两个 rank 会变慢，别的 rank 会等它们。只看两份之间的差别，不要用这几步的绝对时间。
- 它同时记了输入形状，第五章第 2 节的按形状比较可以直接用这两份。
- `http://<rank 0 的主机>:25999/profile` 会让**所有** rank 一起抓，再把每一份都放进同一个网页，只适合几十个 rank 以内的任务。
- 它没有鉴权，只能放在可信的内网里，并且依赖 `jinja2`、`aiohttp`，要提前装进镜像。

启动时没有打开它，就只剩 `py-spy` 和 `perf` 能在运行中附加上去，它们看不到 GPU 上的 kernel。另一个做法是在每台机器上常驻 Meta 的 [dynolog](https://github.com/facebookincubator/dynolog)，训练进程启动时设 `KINETO_USE_DAEMON=1`，之后用 `dyno gputrace` 触发，适合本来就统一管理监控程序的集群。

## 四、数据

### 1. 数据从存储到显存的四段

一个 batch 要经过四段才能参与计算：

1. **存储读出来**：本地盘、共享文件系统或对象存储。
2. **解码**：文本是取 token，图片和视频是解压、缩放。
3. **加载器整理**：决定读哪些样本、打乱、拼 batch、生成 mask。
4. **拷到显存**：从主机内存经 PCIe 过去。

训练时有预取：加载器提前准备好几个 batch 放在队列里。所以数据慢要到队列空了才看得出来，表现就是平时正常，偶尔停一下。队列深度比「取数据用了多久」更早发出信号：

```python title="看预取队列还剩几个 batch（PyTorch DataLoader，num_workers > 0）"
it = iter(loader)
batch = next(it)
print("已经准备好的 batch 数", it._data_queue.qsize())   # 长期是 0：加载器跟不上
```

`_data_queue` 是内部属性，只适合临时排查。`pin_memory=True` 时它是固定内存线程的输出队列，含义不变。

### 2. 存储：看延迟，不只看带宽

文本训练对存储带宽的要求很低。SmolLM3 一步读 2.36M 个 token，每个 token 编号按 4 字节算是 9.4 MB，0.44 s 一步，整个集群每秒只要约 21 MB。任何一块盘都够。

那为什么存储还会拖慢训练？因为它读得很碎。一步有 576 个样本，每个样本 16 KB，位置都是随机的。这时决定快慢的是**一次读要多久**：平时 1 ms，数据被挪到对象存储以后可能是几百 ms，一个样本没到，整个 batch 就要等它。

```bash title="看读延迟和队列"
iostat -x 1                        # r_await：一次读平均几毫秒；aqu-sz：排队的请求数
nfsiostat 1                        # 挂载的是 NFS 时用这个，看 avg RTT 和 avg exe
cat /proc/pressure/io              # some avg10：近 10 s 里有任务在等磁盘的时间占比
```

把读延迟和每步耗时画在同一条时间轴上。两者的尖峰对得上，就是强线索；想变成证据，把一小份数据拷到本地盘，只改数据路径再跑。

### 3. 加载器：开销会不会随某个量变大

#### 3.1 开销随哪个量变大

加载器的代码在小规模试验里通常没有问题。出问题是因为某个量变大了，而代码的开销跟着它涨。要问的是「开销随什么变」：

| 开销随什么变 | 案例 | 变了多少 |
|---|---|---|
| 总步数 | SmolLM3：加载器一次建好一份覆盖全部步数的索引 | 见第八章 |
| 序列长度 | [FLARE](https://www.usenix.org/system/files/nsdi26-cui.pdf)：每个样本生成一张 L × L 的 attention mask | 序列从 4k 变成 64k，这张表是原来的 256 倍，MFU 降了 41% |
| 数据集大小 | SysOM-AI 案例 5：数据集变大，存储没有跟着升级 | 吞吐降 30% |

Table: 加载器的开销随什么变大

第二行的 256 倍是推算：长度变成 16 倍，生成 L × L 的表要做 16 × 16 倍的工作。

#### 3.2 不用 GPU，单独量加载器

确认的办法是不要 GPU，单独跑加载器：

```python title="只跑加载器，看每秒能出多少个 batch"
import time
it = iter(build_loader(cfg))          # 用正式训练的配置，总步数、序列长度都不要改小
for _ in range(20): next(it)          # 先把预取队列抽空
t = time.perf_counter()
for _ in range(200): next(it)
print("每秒 batch 数", 200 / (time.perf_counter() - t))
```

结果要高于训练每秒消耗的 batch 数。注释里那一句是重点：配置改小了，问题也就跟着消失。

样本有长有短时，各 rank 的计算量也会不同，判别方法见[《多模态训练的配置与排障》](/multimodal-training-configuration-and-troubleshooting.html#六常见问题的信号与排查路径)。

## 五、计算

### 1. 全部 kernel 等比例变慢：看频率

GPU 的频率降了，所有主要由计算决定的 kernel 一起变慢，比例接近。SysOM-AI 案例 1 里，慢卡和正常卡相比，softmax 占的时间是 20.8% 对 19.1%，dropout 是 16.7% 对 15.3%，都是约 1.09 倍。没有哪个 kernel 特别突出，这就指向频率，而不是某个算子。

```bash title="查一张卡的频率和降频原因"
nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,clocks_event_reasons.active,temperature.gpu,power.draw \
           --format=csv -l 1
nvidia-smi -q -d PERFORMANCE          # 逐条列出每种降频原因是不是 Active
```

那张卡实际是 1,200 MHz，应该是 1,410 MHz，原因是环境温度过高。读这两个命令时注意：

- **降频原因是瞬时的**，要在变慢的时候读。平时读到「没有」不算数。
- **功率到顶（SW Power Cap）在满负荷时很常见**，不一定是故障。要和同型号的其他卡比，不要只看它有没有出现。
- **长期监控用累计时长**。dcgm-exporter 4.10.0 里是 `DCGM_FI_DEV_GPU_THERMAL_THROTTLE_SECONDS_TOTAL` 和 `DCGM_FI_DEV_GPU_POWER_THROTTLE_SECONDS_TOTAL`，默认的指标文件里被注释掉了，要自己打开。

### 2. 只有一种 kernel 变慢：看形状和实现

频率没有变，只有某一种 kernel 慢，问题在它的输入形状，或者换了实现。

#### 2.1 例子：权重的宽度没有对齐

FLARE 记录了一个例子。一个 Llama-80B 的任务从 FSDP 迁到 Megatron，前馈层（Feed-Forward Network，FFN）的权重原来是 8192 × 33936；张量并行度设为 4，每张卡分到 8192 × 8484。迁完以后，这个算子的实际算力掉了 65.3%。论文给的原因有两个：每次计算的 batch 变小了，8484 这个形状也没有对齐。

对齐指的是 Tensor Core 按固定大小的块读数据。论文写的要求是 128 字节：

$$
\frac{8484 \times 2\ \text{B}}{128\ \text{B}} = 132.6
\qquad
\frac{8512 \times 2\ \text{B}}{128\ \text{B}} = 133
$$

按同样的算法，原来的 33936 是 530.25 块，也不是整数；论文说它满足对齐，没有给出算法。所以掉的 65.3% 里形状占多少，从论文里分不出来。

把 8484 补到 8512，多算 0.3% 的数，换来整块对齐。配套的 kernel 改好以后，整个任务的 MFU 从 27% 提高到 36%。

#### 2.2 怎样找到变慢的形状

查的办法是把新旧两份 trace 按 kernel 名汇总，再按输入形状分组比较：

```python title="按算子和输入形状汇总耗时"
prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                          torch.profiler.ProfilerActivity.CUDA], record_shapes=True)
with prof:
    train_step()
print(prof.key_averages(group_by_input_shape=True)
          .table(sort_by="self_device_time_total", row_limit=15))
```

### 3. 说「卡坏了」之前，先单独测 GPU

GPU 忙碌程度下降，常被当成 GPU 有问题。它也可能只是没有活干。

[Greyhound](https://www.usenix.org/system/files/atc25-wu-tianyuan.pdf) 论文里有两个案例，现象相同，原因不同，都是单机 4 卡、4 张卡的 SM 利用率一起下降：

| | 案例 1 | 案例 2 |
|---|---|---|
| 看到的 | 4 张卡的利用率一起降，吞吐最多降 21.6% | 4 张卡的利用率都低 |
| 单独测 GPU | 暂停任务跑矩阵乘，4 张都正常 | 只有 GPU 0 慢 20%，其余正常 |
| 原因 | 同机启动了好几个吃 CPU 的任务，训练分到的 CPU 不够 | GPU 0 过热降频，另外 3 张在等它 |

Table: 同样的现象，单独测 GPU 才分得开

所以次序是：任务运行时看到利用率低 → 暂停任务，在每张卡上单独跑[同一个矩阵乘](/performance-diagnosis-bounds-and-elimination.html#4-每一层怎么排除) → 再决定查 GPU 还是查主机。注意 MegaScale 里约 0.5% 的慢机器用单独的矩阵乘测不出来，这时要跑一段真实的前向。

## 六、通信

### 1. 先算应该传多久

通信变长有两种可能：传得慢，或者有人来得晚。先算出应该传多久，才知道现在的数有没有问题。

一次环形的 all-reduce，每张卡要发出的数据量是 $$2(N-1)/N$$ 倍的张量大小。8 台机器、每台出一张卡、每张卡 1 GB 的梯度、单向 50 GB/s 的网卡：

$$
t = \frac{2 \times 7}{8} \times \frac{1\ \text{GB}}{50\ \text{GB/s}} = 35\ \text{ms}
$$

实测 40 ms，说明网络正常；实测 100 ms，就往下查。同一台机器里的卡之间走 NVLink，要换成 NVLink 的带宽来算。这个公式只对大张量有用。小张量的时间主要是启动延迟，要拿 `nccl-tests` 的实测值作参照，见[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)。

### 2. 传得慢，还是来得晚

![同样是通信段变长，先看各 rank 什么时候到](/img/in-post/slow-training-from-step-time-to-root-cause-late-or-slow.svg)

两种情况下，大多数 rank 的通信段都是 30 ms，只看一个 rank 分不出来。区别在各 rank 之间：

- **传得慢**：各 rank 的通信段一样长。
- **来得晚**：有一个 rank 的通信段特别短，它就是晚到的那个。

所以比的是同一次集合通信里，各 rank 通信段的最小值。最小值接近上面算出来的时间，网络就没有问题。

### 3. 一步越来越慢，带宽却没有变

MegaScale 有一段推理可以照着做。现象是 MFU 随着训练慢慢下降。他们的排除过程是：

1. 前向、反向、优化器的时间都稳定，所以多出来的时间在集合通信里。
2. 从一步的末尾往前看，最后一次集合通信是数据并行的梯度 reduce-scatter，它晚了，整步就晚。
3. 网络带宽稳定，所以不是传得慢。
4. 那只剩一种可能：有的 rank 发起得晚。
5. 缩小到每组只有 2 个 rank 再量，两个 rank 谁先谁后来回变，而且相差的时间随步数越来越大。
6. 往前找，差异出现在前向阶段的几段代码里，例如不规则的垃圾回收。

改掉这几段代码以后，MFU 不再下降。

第 5 步是关键。如果总是同一个 rank 晚，要查那台机器；来回变，就说明每个 rank 都有同样的毛病，原因在代码里。

### 4. 四台机器的重传拖慢 24 台

真的是传得慢时，下一步找哪一段链路。[AMD 的一篇博客](https://rocm.blogs.amd.com/software-tools-optimization/maxtext-slurm-agentic-diagnosis/README.html)里，一个 24 台机器、192 张 MI355X 的任务，吞吐是这样变的：

![四台机器的重传拖慢 24 台](/img/in-post/slow-training-from-step-time-to-root-cause-retransmit.svg)

吞吐一段一段地变，每段内部很平，所以不是代码越跑越慢，是外部环境在某个时刻变了。接着按机器看 RDMA 重传：20 台一直是 0，只有 4 台有。去掉这 4 台，吞吐回到 3,287，和最初的 3,293 只差 0.2%。

重传计数在每台机器上直接读（以 Mellanox / NVIDIA 网卡为例）：

```bash title="读 RDMA 的重传和丢包计数，隔 10 s 相减"
cd /sys/class/infiniband
for d in */ports/1/hw_counters; do
  for c in out_of_sequence packet_seq_err local_ack_timeout_err; do
    [ -f $d/$c ] && echo "$d/$c $(cat $d/$c)"
  done
done
```

要看的是增量，不是绝对值：这些计数从驱动加载起一直累加。正常的机器增量应该是 0 或接近 0。

确认通信本身慢以后，拓扑、算法和参数怎么查，见[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#八慢的判别树)。

## 七、主机

### 1. 什么时候该怀疑主机

GPU 上的每个 kernel 都要由 CPU 上的线程提交。CPU 这边晚了，GPU 就空着等。特征是：

- 慢的 rank 和正常的 rank，同名 kernel 的耗时差不到 1%。
- kernel 之间的空隙变多，或者每次都晚一点进入集合通信。
- 网络没有重传，磁盘延迟正常。

先排除六种常见原因：显存碎片、日志过多、数据源变慢、降频、checkpoint 变慢、主机内存泄漏，查法见[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html#5-渐渐变慢三天里从-12-秒到-135-秒)。下面讲这些都排除以后还慢的情况。

### 2. 通信线程被中断挤走

网卡收到数据时会发中断，让某个 CPU 核停下手上的事来处理。收包的后半段工作在软中断里做，名字叫 `NET_RX`。软中断会占用它所在的核，这个核上原来的线程只能等。

SysOM-AI 案例 2 里，处理 `NET_RX` 的核正好也是 NCCL 通信线程用的核：

![两个 rank 做同一次通信，rank 4 的通信线程被中断挤走](/img/in-post/slow-training-from-step-time-to-root-cause-softirq.svg)

这个案例查了两天才找到，因为每一项单独看都正常：`nvidia-smi` 显示 8 张卡都是 100%，GPU kernel 差不到 1%，网络没有丢包，延迟也没有异常。`perf` 也用了，但中断入口的函数编译时没有保留帧指针，调用栈在那里断掉，时间被记到了一个无关的函数上。

最后有用的是对照：同一段时间里，rank 4 的 CPU 有 1.74% 花在收包上，正常的 rank 6 不到 0.1%。

```bash title="查软中断落在哪个核，和谁抢"
grep -E 'CPU|NET_RX' /proc/softirqs                       # 每个核处理了多少次收包；隔几秒再看一次
ps -eLo pid,tid,psr,comm | grep -i nccl                    # psr 列：线程此刻在哪个核上
grep -iE 'mlx|virtio' /proc/interrupts                     # 网卡的中断号，以及落在哪些核上
cat /proc/irq/<中断号>/smp_affinity_list                    # 这个中断允许在哪些核上处理
echo 0-3 | sudo tee /proc/irq/<中断号>/smp_affinity_list    # 改到不跑训练线程的核
```

最后一条会改系统设置。改之前先确认 0–3 号核上没有绑训练进程，并且停掉会自动改回来的 `irqbalance`。

### 3. 内核里的锁

SysOM-AI 案例 3：一部分机器的一步长了 60%，GPU kernel 仍然差不到 1%。`py-spy` 看到的只是「在打开文件」，再往下就看不到了。

`perf` 带上内核栈以后才看清：所有样本都停在 `queued_spin_lock_slowpath`，也就是在等一把内核的自旋锁。这台机器上有个管理程序定期执行 `systemctl daemon-reload`，它让内核里缓存的文件路径大面积失效，所有打开文件的操作都回到慢路径上抢同一把锁，训练线程也在其中。

```bash title="抓内核栈，看 CPU 时间花在哪个内核函数"
sudo perf record -F 99 -a -g -- sleep 10     # 全机、带调用栈、采 10 s
sudo perf report --no-children --sort symbol | head -40
```

看到 `_raw_spin_lock` 或 `queued_spin_lock_slowpath` 排在最前面，就往上看是谁调用的。这个案例的教训是：**原因不在训练进程里**，而在同一台机器上一个毫不相关的程序里。

### 4. 垃圾回收

Python 的垃圾回收会暂停整个解释器。单个 rank 停一下不要紧，几千个 rank 各停各的，每一步都有人在停。

解决办法是让所有 rank 在同一步一起停：

```python title="关掉自动回收，每 200 步大家一起回收一次"
import gc
gc.collect(); gc.freeze()      # 启动时已有的对象不再参与扫描
gc.disable()
for step in range(start, total):
    train_step()
    if step % 200 == 0:
        gc.collect()
```

EROICA 在一个 3,072 张卡的任务里用的就是这个间隔。间隔要按内存增长定：两次回收之间，主机内存不能涨到上限。FLARE 统计的几个任务里，垃圾回收造成的 MFU 下降从 10%（2,048 卡的语言模型）到 60%（280 卡的多模态模型）不等。

### 5. 所有 rank 一起变慢

SysOM-AI 案例 4：一次例行的基础设施更新之后，吞吐降了 10%。各 rank 的耗时几乎一样，没有慢卡告警，GPU 也没有异常。

横向比不出差别，只能和过去比。他们存着更新之前的 CPU 火焰图，两张一比，多出来一条以前没有的调用路径：日志客户端在序列化数据。更新把日志级别从 INFO 改成了 DEBUG，每一步都在记张量的统计值。

这个案例能很快解决，是因为更新前的数据还在。平时就开着[持续剖析](/performance-diagnosis-bounds-and-elimination.html#2-持续剖析慢过以后也查得到)，就有这样的数据。没有基线时，只能按软件版本逐个换回去试，见[《性能回归》](/performance-regressions-bisection-and-prevention.html)。

## 八、完整走一遍 SmolLM3

### 1. 列出变了什么

正式训练启动几小时后吞吐陡降，而且反复出现。团队先列出和试验相比变了的东西，一共三样：

1. 数据集从子集变成完整的 24 TB。
2. 总步数从 100B token 对应的步数，变成 11T token 对应的步数。
3. 硬件连续满负荷运行，状态可能变差。

节点数、加载器的配置、模型结构、并行方式都没有变。按直觉，数据大小和总步数不应该影响吞吐，所以他们先怀疑硬件。下面这张表是全部七次试验，后面几节按编号来讲：

![SmolLM3：每次试验的四个变量和结果](/img/in-post/slow-training-from-step-time-to-root-cause-smollm3-variables.svg)

### 2. 第一个原因：数据被挤到了远端

正式启动（试验 ②）时，机器的监控显示，吞吐掉下去的时刻和磁盘读延迟的尖峰对得上。

他们的训练数据放在共享文件系统上。这套系统会把常用的文件留在本地，空间不够时把不常用的挪到对象存储。24 TB 的数据加上别的团队已经占用的空间，把它撑到了上限，于是训练还没读到的分片被挪走了。读到这些分片时要去远端取回来，一次读从很快变成很慢。

改法是把数据整份放到每台机器的本地 NVMe 上。代价是换机器时要重新拷 24 TB：从对象存储下载要 3 小时，从另一台机器拷要 1.5 小时。所以他们在集群里常备一台数据已经拷好的机器。

### 3. 第一个原因修好了，陡降还在

换成本地盘以后（试验 ③），硬件监控里看不到异常了，陡降仍然出现。这一步最容易走错：很容易以为存储没有修好，继续在存储上花时间。

判断的依据是第四章的方法：**把吞吐和读延迟再对一次**。对不上了，说明现在的陡降是另一个原因造成的。

### 4. 排除硬件

剩下硬件和总步数两个可能。硬件不好直接排除，因为 384 张卡全部测一遍很慢。他们换了个问法：如果是某个硬件坏了，那么只有包含它的任务才会慢。

于是缩小到一台机器单独跑。任选哪一台，都能复现完全一样的陡降（试验 ④）。不可能每一台都坏成同一个样子，硬件就排除了。

这一步同时排除了另外两样：跨机器的网络（单机不走网络），以及个别机器的慢盘。它还带来一个好处：之后的试验只要一台机器，不用再占着 384 张卡。

### 5. 只改总步数

只剩总步数。其他都不动，把总步数从约 300 万改成 3.2 万，陡降变小了（试验 ⑤）；步数越大，掉得越深、越频繁。

这个结果违反直觉：刚开始跑的前几千步，和最终要跑多少步有什么关系？除非有什么东西是按总步数准备的。顺着这个想法去看加载器的代码，找到了：它会为训练建一份巨大的索引，步数越大索引越大。

原文没有给出索引的大小。按每个样本占 8 字节推算：

![每个样本在索引里占 8 字节时，索引有多大](/img/in-post/slow-training-from-step-time-to-root-cause-index-size.svg)

147 MB 不会引起注意，13.8 GB 就会。原文的说法是，共享内存用量升高，引发了吞吐下降。

### 6. 换掉加载器验证

SmolLM3 用的是 Nanotron 自带的加载器 nanosets，它之前没有用在这么大的预训练上。上一代 SmolLM2 用的是另一个加载器 TokenizedBytes。他们先用上一代的内部框架加 TokenizedBytes，在 48 台机器上跑同样的配置和数据，没有陡降（试验 ⑥）。这一次框架和加载器一起换了。再把 TokenizedBytes 移植进 Nanotron，只换加载器，陡降消失（试验 ⑦），吞吐回到目标。

后一次只换了加载器，但换的是整个加载器，不只是索引。所以严格说，它证明的是「原因在加载器里」；加上「陡降跟着总步数变」，两条合起来才指向索引。

### 7. 这个案例说明什么

- **两个原因可以叠在一起**。修好一个以后要重新看证据，不要假设剩下的还是同一个。
- **「不可能有关系」的变量也要列进表里**。总步数正是一开始被认为无关的那个。
- **试验的规模要和要排除的东西匹配**。单机试验排除了硬件和网络，还让后面的试验便宜了 48 倍。
- **小规模试跑通过，不代表正式训练没问题**。试跑应该用正式的总步数，只是提前停下来。

## 九、本文小结

- 先算预期的一步时间，再看每一步的曲线形状。形状决定先查什么。
- 逐 rank 比较计算时间：总是同一个慢，查那台机器；每步在换，查数据和代码；全体一起慢，和过去比。
- GPU 时间线上，空隙在两步之间是数据，在 kernel 之间是主机；没有空隙而 kernel 变长是计算。
- 通信段变长时，看同一次通信里最短的那个 rank：它短，就是它来得晚，不是网络慢。
- 启动时打开调试服务，任务变慢时就能不停任务，只抓慢的 rank 和一个正常的 rank。
- 说卡坏了之前，暂停任务单独测 GPU。
- 每次试验只换一个变量；修好一处以后，重新核对证据。

| 看到的 | 先去哪一章 | 第一条命令 |
|---|---|---|
| 间隔固定地掉一下 | 第二章 | 对照 checkpoint 和评测的步数 |
| 两步之间 GPU 空着 | 第四章 | `iostat -x 1`，看预取队列 |
| 全部 kernel 一起变长 | 第五章 | `nvidia-smi -q -d PERFORMANCE` |
| 一种 kernel 变长 | 第五章 | 按输入形状汇总两份 trace |
| 各 rank 的通信段一样长 | 第六章 | 读 RDMA 重传计数 |
| 有一个 rank 的通信段特别短 | 第七章 | 对那个 rank 用 `py-spy` 和 `perf` |
| 各 rank 一样慢 | 第七章 | 找最近的变更，和旧的火焰图比 |

Table: 从看到的现象到第一条命令

**配套代码**：比较各 rank 的 `compare_ranks.py` 和不停任务抓时间线的 `grab_trace.py`，在 [ai-learning-labs 的 performance-diagnosis 目录](https://github.com/arganzheng/ai-learning-labs/tree/main/performance-diagnosis)。两个都能用几个 CPU 进程试，不需要 GPU。

## 十、自测

1. 1,024 张卡训练一个模型，全局 batch 是 8M 个 token，每张卡每秒 3,900 个 token。预期一步多久？实测 2.6 s，慢了多少？
   <details markdown="1"><summary>答案</summary>

   8,000,000 ÷ (1,024 × 3,900) ≈ 2.0 s。实测慢了约 30%。
   </details>

2. 吞吐每 500 步掉一次，每次只影响一步。第一件要核对的事是什么？
   <details markdown="1"><summary>答案</summary>

   checkpoint 或评测的间隔是不是 500 步。是的话不用再往下查，把这类步从告警里去掉。
   </details>

3. 8 个 rank 里，rank 5 在 all-reduce 里花了 3 ms，其余 7 个都花了 45 ms。网络有问题吗？谁慢？
   <details markdown="1"><summary>答案</summary>

   网络正常，真正传输的时间不超过 3 ms。rank 5 最晚到，其余 7 个在等它，约 42 ms。去查 rank 5 在进入 all-reduce 之前做了什么。
   </details>

4. 4 张卡的利用率一起从 95% 掉到 70%。为什么不能直接说是 GPU 降频？下一步做什么？
   <details markdown="1"><summary>答案</summary>

   也可能是 CPU 供不上活，或者只有一张卡慢、其余三张在等它。暂停任务，在每张卡上单独跑同一个矩阵乘：都正常就查主机，只有一张慢就查那张卡。
   </details>

5. 某台机器的 kernel 耗时和别人差不到 1%，但每次都晚 0.6 ms 进入集合通信；`py-spy` 没有看出异常。还能查什么？
   <details markdown="1"><summary>答案</summary>

   查内核这一侧：`/proc/softirqs` 里通信线程所在的核是不是在处理大量 `NET_RX`；用带内核栈的 `perf record -a -g` 和一台正常的机器对比。
   </details>

6. 用两轮分组在 64 台机器里找 1 台坏的，怎样分组？一共要跑几个小任务？
   <details markdown="1"><summary>答案</summary>

   排成 8 × 8：第一轮按行分 8 组，第二轮按列分 8 组，共 16 个小任务，每轮的 8 个可以同时跑。前提是问题在 8 台机器的小任务里也会出现。
   </details>

7. SmolLM3 把数据搬到本地盘以后陡降还在，为什么不能据此说「第一次的判断错了」？
   <details markdown="1"><summary>答案</summary>

   读延迟的尖峰确实消失了，说明存储的问题存在而且修好了。剩下的陡降和读延迟对不上，是另一个原因。两个原因叠在一起时，修好一个只会让现象减轻或改变，不会让它消失。
   </details>

[^q0]: 先看两样：每一步的曲线形状，以及各 rank 的计算时间。然后看 GPU 时间线，空隙在两步之间是数据，在 kernel 之间是主机，没有空隙但 kernel 变长是计算，通信段变长再看各 rank 到达的先后。一张慢卡的特征是它自己等待最短、其余 rank 都在等它。详见[第三章](#三全体慢还是少数卡慢)。

[^q1]: 换掉硬件，问题还在。SmolLM3 在任选的一台机器上都能复现同样的陡降，不可能每台都坏成一个样子；再加上只改总步数、陡降就跟着变，才确定原因在软件里。详见[第八章](#八完整走一遍-smollm3)。
