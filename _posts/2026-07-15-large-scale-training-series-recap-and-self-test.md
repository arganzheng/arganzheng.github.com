---
layout: post
series: large-scale-training
title: "大规模训练工程（12）：系列总结与通关自测"
subtitle: "Large-Scale Training Engineering: Series Recap and Final Self-Test"
tags: [Megatron, DeepSpeed, Distributed Training, AI, AI-Infra]
catalog: true
date: 2026-07-15 20:00:00
updated: 2026-12-29
---

> **更新 @2026-12-29**：版本换到 Megatron Core 0.21.0、DeepSpeed 0.20.4、torchtitan v0.5.0、PyTorch 2.16.0、NVRx 0.7.1。变了的结论：70B / 1024 卡的理论 step 从 2.0 s 改为 1.86 s（注意力按因果 mask 计）；NVRx 删掉了进程内重启，16K 卡的有效训练时间改为 92.6%–93.6%（随 hang 占故障的比例变）；NCCL 超时后每个 rank 自己写记录，等 15 s 后直接终止进程。数字随正文重算的还有：候选 A 每卡约 55 GB；FSDP 的通信按每个 micro-batch 计；异步保存改为有条件的必需；故障频率按 1024 卡约 48.8 小时、16K 卡约 3 小时分开算。

十一篇正文回答了一个问题：**一个千卡训练任务，怎么配、怎么跑满、怎么跑一个月不倒**。前七篇是静态与稳态——[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)算一张卡上四种状态的字节数与 FLOP，[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)把每种并行写成"切哪种状态、付哪种通信"，[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html)各追一个 bf16 参数在对应框架里的一生，[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)把三者放在一起对比，[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)从模型与集群规格推出 70B / 1024 卡的配置并拆解 MFU 损失；后四篇是长时——[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)把状态写到磁盘并允许换布局读回，[《容错与弹性》](/fault-tolerance-and-elastic-training.html)算故障之后每一秒去了哪里，[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)让数值不跑飞、数据可回放，[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)把任务当作服务来运维。十一篇合起来，是[《大规模训练工程：从并行策略到容错恢复》](/large-scale-training-from-parallelism-to-fault-tolerance.html)总纲里"训练引擎这一层"的全部。

本文不讲新内容，做三件事：把十一篇压成一张表与十一段回顾，把贯穿十一篇的四条线拎出来，然后给一套三段式的通关自测——判断与计算、跨篇综合、面试题。各篇末尾的自测检验的是"这一篇读懂了没有"，这里检验的是"十一篇能不能连起来用"：拿到一份模型规格和集群规格能不能算出配置，拿到一份故障统计能不能算出有效训练时间，凌晨三点 step 时间翻三倍能不能在十分钟内定位。

> **读完这十一篇，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是"读过"还是"掌握"了？[^q2]**

## 一、总览：系列回答的问题与主线

系列的主张是：**训练引擎围绕状态组织，先算再试**。一个训练任务的全部状态只有四样——参数、梯度、优化器状态、激活；并行策略是决定它们放在哪张卡上，checkpoint 是把其中两样（参数与优化器状态）写到持久存储，容错是在一部分卡消失后重建它们，稳定性是保证它们的数值不跑飞，可观测是让它们的字节数与位置成为指标。每一篇都先给公式、代入 Llama 3 的 8B / 70B / 405B 与 1024 或 16K 张 H100，再到 Megatron Core 0.21.0、DeepSpeed 0.20.4、PyTorch 2.16.0（toy 用较早的 CPU 版本实测）与 torchtitan v0.5.0 的源码里把同一个系数找出来。配置不是试出来的，是算出来再用少量实验校准的；checkpoint 间隔不是拍脑袋，是一个平方根；有效训练时间不是运气，是一个五项公式。

| 篇 | 回答的问题 | 一句话结论 | 必记的数字 / 公式 |
|---|---|---|---|
| [第一篇：状态解剖](/training-state-anatomy-memory-and-mfu.html) | 70B、$$s = 8192$$，一张 80 GB 的 H100 上参数与优化器状态要多少字节？一层激活多少？每 token 多少 FLOP？ | 四种状态里三种是 $$N$$ 的线性函数、一种是 token 数的线性函数；两本账（字节、FLOP）的公式很短，难在系数 | 每参数 16 字节（Megatron fp32 累加梯度 18）<br/>70B 常驻 1.13 TB、405B 6.49 TB<br/>激活每层 $$sbh(34 + 5as/h)$$，FlashAttention 后 $$34sbh$$，70B 每层 2.28 GB（Llama 式层系数 40.5，2.72 GB）<br/>每 token $$6N + 6Lsh$$（因果），70B 449 GFLOP<br/>MFU 不含重计算、HFU 含，全量重计算 HFU = 4/3 MFU<br/>千卡 dense ≥ 40% 是好成绩 |
| [第二篇：并行策略全景](/parallelism-strategies-which-state-to-shard.html) | 每个并行维度通信量多少、走哪条链路、能否与计算重叠？ | 并行是状态的放置方案：每一个"切"对应一种通信；不可重叠且量大的放最近，可重叠的放远 | DP / ZeRO-1 / ZeRO-2 通信 $$2N$$ 个元素，ZeRO-3 $$3N$$（$$m = 1$$；默认每个 micro-batch 一遍）<br/>TP 每层 2 + 2 次 all-reduce、$$N_t \le 8$$<br/>PP 气泡 $$\frac{p-1}{m}$$，交错后 $$\frac{p-1}{vm}$$<br/>组合顺序 TP → CP → PP → DP<br/>Llama 3 405B TP 8 / PP 16 / DP 128 每 step：TP 237 GB NVLink、DP 12.6 GB IB、PP 1.07 GB IB |
| [第三篇：Megatron-LM](/megatron-lm-architecture-and-source-guide.html) | 一个 bf16 参数在 Megatron 里存在哪、何时被 all-gather、何时释放、fp32 主副本在哪张卡？ | 常驻完整 bf16（`_ParamAndGradBuffer` 的 buffer 视图），梯度 fp32 `main_grad`，bucket 满 reduce-scatter；`DistributedOptimizer` 按字节区间切优化器状态与 fp32 主参数 | 每参数常驻 $$2 + 4 + 12/N_d$$<br/>RS(fp32 梯度) + AG(bf16 参数) = $$2N$$ 个元素、6 字节 / 参数，每 step 一次，都与计算重叠<br/>进程组：`RankGenerator(order="tp-cp-ep-dp-pp")` 枚举，以 `ProcessGroupCollection` 显式传递 |
| [第四篇：DeepSpeed](/deepspeed-architecture-and-source-guide.html) | 一个 bf16 参数在 DeepSpeed Stage 3 里存在哪、何时被 all-gather、何时释放、fp32 主副本在哪张卡？ | 常驻 $$1/N_d$$ 碎片（`ds_tensor`），module hook 触发参数协调器按 trace 预取 all-gather、近期不再用就释放；fp32 主参数是扁平分区 | 每参数常驻 $$(16 或 18)/N_d$$ + 临时取回的完整参数（上限约 10 亿个元素）<br/>AG + AG + RS = $$3N$$ 个元素、6 字节 / 参数，每个 micro-batch 一遍<br/>进程组：委托 mpu 或克隆 world |
| [第五篇：torchtitan](/torchtitan-architecture-and-source-guide.html) | 一个 bf16 参数在 torchtitan 里存在哪、何时被 all-gather、何时释放、fp32 主副本在哪张卡？ | bf16 不常驻——`fully_shard` 让参数成为 `Shard(0)` fp32 DTensor，unshard 出临时 bf16；fp32 分片既是模型参数也是主参数 | 每参数常驻 $$16/N_d$$ + 临时 bf16<br/>AG + AG + RS = $$3N$$ 个元素、8 字节 / 参数（梯度按 fp32 归约），默认每个 micro-batch 一遍<br/>进程组：`DeviceMesh` 切成几张视图 |
| [第六篇：三个框架对比](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) | 三种取向、三条时序、同一个动作的三种实现，各自适合什么场景？ | 每参数通信 6 / 6 / 8 字节，每 step 做 1 / m / m 遍；表示决定可组合性；选型按"追求 MFU / 零侵入放大 / 可读可组合"分 | 见上三行的常驻与通信数字<br/>`ds_tensor` / `FlatParameter` / `DTensor` 表示对比 |
| [第七篇：千卡配置实战](/thousand-gpu-configuration-and-mfu-tuning.html) | 70B、1024 张 H100、$$s = 8192$$、global batch 4M：TP / PP / DP 各多少？micro-batch？重计算？预期 MFU？只有 32% 时缺的 10 个点在哪？ | 推导顺序 TP → PP → DP → CP<br/>每卡 token 少时选 PP + ZeRO-1 不选 FSDP<br/>MFU 损失拆成七项各自标价，先修配置错误 | 候选 A TP8 / PP4（$$v = 4$$）/ DP32，$$b = 1$$、$$m = 16$$，气泡 4.7%，每卡约 55 GB 不重计算<br/>FSDP128 默认每卡每 step 282 GB 节点间通信、5.6 s；调开关可到 35–53 GB，但每卡显存 72–89 GB<br/>理论 1.86 s / step，七项预算合计约 48%，留 0.59 s 余量后目标 42% ≈ 4.43 s ≈ 95 万 token/s<br/>全量重计算 +33% FLOP 省 94% 激活<br/>FP8 step 时间降 14–19%<br/>缺的 10 个点：配置约 7、硬件约 2、结构约 0.5、管线约 0.5 |
| [第八篇：分布式 checkpoint](/distributed-checkpoint-format-async-save-and-resharding.html) | 405B、6 TB 状态的 checkpoint 同步写要停几分钟？异步写代价是什么？剩 15 个节点能不能直接加载？ | 磁盘上是"全局张量的一组分片"而不是某个 rank 的内存映像，所以能零通信重分片；异步保存让 $$\delta$$ 从写入时间变成 staging 时间；存储慢或要存得更密时才是必需 | 落盘每参数 14（Megatron）或 12（FSDP2）字节，405B 5.7 TB<br/>单文件 19–95 分钟；分片写每卡 350 MB，聚合 500 GB/s–1 TB/s 时 6–11 s，100 GB/s 时约 57 s<br/>Young 公式 $$\tau_{opt} = \sqrt{2\delta M}$$、最小浪费 $$\sqrt{2\delta/M}$$<br/>$$M \approx 3.1$$ h 时 $$\delta = 19$$ min → 约 45%、57 s → 10.1%、11 s → 4.4%、2 s → 1.9%<br/>staging 内存 = 每卡唯一字节 ×（1–2） |
| [第九篇：容错与弹性](/fault-tolerance-and-elastic-training.html) | 每次故障从发现到恢复要多久？检测、重启、加载、回退各占多少？85% → 95% 最该缩短哪一段？ | 故障是常态：$$M = M_{gpu}/N$$；先 $$\delta$$（改异步或提高存储带宽）；$$\delta$$ 到十秒量级后看 hang 占故障的比例，低于约一半先缩 $$T_r$$（热备节点省掉等替换节点），高于一半先缩 $$T_d$$（10 分钟 → 2 分钟）；$$T_l$$ 最后 | $$G = \dfrac{1 - (T_d + T_r + T_l + \tau/2)/M}{1 + \delta/\tau}$$<br/>Llama 3：16K 卡 54 天 419 次意外中断、$$M \approx 3.1$$ h、单卡约 5 万小时、78% 硬件、58.7% GPU、1.4% SDC、>90% 有效、3 次人工<br/>16K 卡：慢存储同步 71%–76% → 异步 87%–92% → 压检测与重启 92.6%–93.6%（按假设的时长算，范围对应 hang 占比 100%–0）<br/>NCCL watchdog 10 min、进程重启 2–5 min |
| [第十篇：稳定性与数据管线](/training-stability-and-data-pipeline.html) | 第 137,000 步 loss 从 2.1 跳到 4.8——数据、学习率还是精度？哪些信号要事前记、哪些状态要能回放？ | 五种成因各有信号指纹，靠事前记录的原始值归因；处理是回退 + 跳过，前提是 checkpoint 密度与数据管线确定性 | 三种形态（瞬时 / 可恢复 / 发散）× 五种成因（LR / bf16 / logit / 坏数据 / 优化器状态）<br/>max attention logit 单调升过约 100<br/>裁剪阈值 1.0<br/>PaLM 回退约 100 步 + 跳过 200–500 batch，代价约 150–250 步 / 次（均值约 200）<br/>Megatron 位置 = `consumed_train_samples` 可换 DP，torchtitan `GrainDataLoader` 不可换 |
| [第十一篇：可观测与运维](/long-running-training-observability-and-operations.html) | 凌晨三点 step 时间 12 s → 40 s、没有报错：十分钟内怎么判断是 straggler、数据、通信还是降频？信号在开训前采了吗？ | 三层指标（任务 / 进程 / 硬件）、按 rank 看、以 step 为时钟<br/>"step 是否前进"是 hang 唯一可靠的信号<br/>Flight Recorder 指出哪个 rank 缺席哪次集合通信 | 四个嫌疑各一个决定性指标：每 rank 计算时间的 minmax / `data_loading(%)` / 通信等待 + IB 计数器 / `SM_CLOCK_HERTZ`<br/>FR 2.13.0 起默认开（buffer 2000、dump on timeout；NCCL 一份缓冲，gloo 另有一份），要把 dump 路径接好、缓冲加到 2 万<br/>假设 2.5 美元 / 卡时：1 个 MFU 点 ≈ 30 天任务的 0.71 天 ≈ 4.4 万美元，1024 卡上告警 + runbook 每次事故省约 30 min ≈ 512 GPU 小时，每月最多约 1.9 万美元 |

Table: 十一篇的核心问题、结论与必记公式

把必记数字排成一条链，就是"先算再试"的全过程（labs `12_recap_toys.py ledger` 按各篇公式重算了 44 项，见 §三.2）：

![一个 70B / 1024 卡任务的一张账单：常驻状态到每卡显存到理论时间到 MFU 目标到落盘间隔到有效训练时间到成本单位，每格标出出处的篇](/img/in-post/large-scale-training-recap-ledger-chain.svg)

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：核心问题、结论、必记、常见误解 |
| 三 | 贯穿十一篇的四条线：状态线、算账线、框架线、运维线 |
| 四 | 常见误区表 |
| 五 | 通关自测：A 判断与计算 10 题、B 跨篇综合 5 题、C 面试题 7 题、D 掌握判据 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

### 1. 第一篇：训练任务的状态解剖——显存账与 MFU

**核心问题**：一个 70B 参数、序列长 8192 的模型，在一张 80 GB 的 H100 上，参数与优化器状态要多少字节？一层的激活要多少？每个 token 要多少 FLOP？

**结论**：训练的全部状态是四样。参数、梯度、优化器状态是参数量 $$N$$ 的线性函数，系数由精度与优化器决定：bf16 参数 2 + bf16 梯度 2 + fp32 主参数 4 + Adam 两个矩 8 = 每参数 16 字节；fp32 主参数不是冗余，bf16 的 0.4% 相对精度存不下 $$10^{-5}$$ 量级的更新。Megatron 默认 fp32 累加梯度是 18 字节，分布式优化器下每卡 $$6 + 12/N_d$$。激活是每次前向喂进去多少 token 的线性函数，每层 $$sbh(34 + 5as/h)$$，其中 $$5as/h$$ 是 $$s \times s$$ 的分数矩阵，FlashAttention 不物化它。算力只有一个主项 $$6N$$（前向 2、dgrad 2、wgrad 2）加注意力的 $$6Lsh$$（因果减半）。MFU 按 PaLM 的定义不含重计算，HFU 含——开全量重计算后 HFU 好看而 MFU 不会。80 GB 的卡扣掉 CUDA context、NCCL buffer、库 workspace、allocator 碎片后，能给张量的只有约 61–72 GiB。

**必记**：

- 三档模型常驻状态（16 字节）：8B 128 GB、70B 1.13 TB、405B 6.49 TB——8B 单卡也放不下，405B 的这个数就是它 checkpoint 的量级。
- 激活 $$s = 8192$$、$$b = 1$$：8B 每层 1.14 GB、70B 2.28 GB、405B 4.56 GB；不用 FlashAttention 各乘 10 倍；Llama 式层（SwiGLU + GQA）70B 的系数是 40.5，每层 2.72 GB，约 1.2 倍；logits 一条序列 6.3 GB。
- 34 = 10（TP 切不开）+ 24（TP 切得开）；TP + SP 后 $$34sbh/N_t$$。
- 70B、$$s = 8192$$：449 GFLOP / token；一条序列单卡下限 3.72 s；4M token / step、1024 卡下限 1.86 s。
- 同一个 4.5 s / step：MFU 41.3%，HFU 42.3%（选择性重计算）或 55.1%（全量）。
- 参考水平：Megatron-LM 论文 A100 上 52%（含重计算）、PaLM 46.2%、Llama 3 405B 38–43%；千卡 H100 dense 40% 以上是好成绩，做不到 30% 有明确问题。

**常见误解**："开了重计算 MFU 上去了"——上去的是 HFU；MFU 只数模型本身的 FLOP，报告数字时要说清用的是哪个口径。另一个："`nvidia-smi` 显示 78 GB 就是张量占了 78 GB"——`memory_allocated` < `memory_reserved` < 进程占用，三层数字分别对应张量、caching allocator、进程。

### 2. 第二篇：并行策略全景——每种并行切的是哪种状态

**核心问题**：每种并行都在"复制"和"切分"之间做交换。给定一个模型和一个集群的拓扑，每个维度的通信量是多少、走哪条链路、和计算能不能重叠？

**结论**：把每种并行写成同一个五元组——切哪种状态 / 每 step 通信量 / 走哪条链路 / 能否重叠 / 适用条件——它们就能放进同一张表。DP 系（DP / ZeRO / FSDP）决定同一参数的副本之间如何分工，模型并行系（TP / PP / CP / EP）决定一份模型如何切开，两者正交，真实配置是乘积。DP 什么都不切、通信 $$2N$$；ZeRO-1 切优化器状态（拿掉 74% 显存）、ZeRO-2 再切梯度，通信仍 $$2N$$，因为 all-reduce 本来就是 reduce-scatter + all-gather；ZeRO-3 切参数，前向和反向之前各 all-gather 一次，通信 $$3N$$，默认每个 micro-batch 都做一遍。TP 列切 + 行切配对，每层前向 2 次、反向 2 次 all-reduce，载荷是激活 $$sbh$$、在关键路径上不可重叠，所以锁在 NVLink 内；SP 把 all-reduce 拆成 all-gather + reduce-scatter，通信不变、层边界激活再切 $$1/N_t$$。CP 切注意力本身，传的是 K/V（Ring 逐块传，或者一次 all-gather），GQA 下量小可跨节点。PP 按层切，通信最小，代价是气泡；1F1B 不减气泡只把激活从 $$O(m)$$ 降到 $$O(p)$$，交错调度把气泡除以 $$v$$。"通信量大"和"必须快链路"是两件事：TP 锁在节点内是因为它在关键路径上，DP 量也不小但可以在反向期间慢慢发。

**必记**：

- 显存每参数：DP 16、ZeRO-1 $$4 + 12/N_d$$、ZeRO-2 $$2 + 14/N_d$$、ZeRO-3 $$16/N_d$$；ZeRO-3 前向后不 reshard，一个 micro-batch 的通信回到 $$2N$$、显存等于 ZeRO-2。
- FSDP 有 $$m$$ 个 micro-batch 时每 step 的元素数：默认 $$3N \cdot m$$，推迟归约 $$(m + 2)N$$，再加前向后不 reshard $$2N$$。
- 原语每卡通信量：all-reduce ≈ $$2S$$，all-gather / reduce-scatter / all-to-all ≈ $$S$$；ZeRO 论文口径的"$$2N$$"单位是元素。
- 气泡 $$\frac{p-1}{m}$$（相对理想时间）、$$\frac{p-1}{m+p-1}$$（占总时间）；交错 $$\frac{p-1}{vm}$$，代价是 P2P 次数乘 $$v$$。
- HSDP：组内 ZeRO-3 走 NVLink（每个 micro-batch $$3N$$），组间 all-reduce 只剩 $$2N/N_s$$，显存只省 $$N_s$$ 倍。
- 链路：NVLink 标称单向 450 GB/s，IB NDR 50 GB/s，差 5–10 倍；Megatron 默认 rank 排布 `"tp-cp-ep-dp-pp"`，PP 放最远。
- Llama 3 405B（TP 8 / PP 16 / DP 128）：每卡常驻 13 GB、在途激活可达 73 GB；$$m = 16$$、$$v = 1$$ 的气泡 48% 与论文在 16384 卡上报告的 41% MFU 很难相容，stage 必须再切；长上下文档（TP 8 / CP 16 / PP 16 / DP 8）只多 16 GB（all-gather K/V，论文的做法）到 24 GB（Ring）的 IB 通信。

**常见误解**："TP 通信量最大所以最贵"——它贵在不可重叠而不只在量；PP 通信最小又可重叠，所以放最慢的链路。另一个："长上下文把 TP 开大就行"——TP 切的是隐藏维，每卡激活仍随 $$s$$ 增长且 $$N_t \le 8$$ 已到顶，只有 CP 切序列。

### 3. 第三篇：Megatron-LM——按模型结构切

**核心问题**：一个 bf16 参数在 Megatron 里存在哪里、什么时候被 all-gather、什么时候被释放、它的 fp32 主副本在哪张卡上？

**结论**：Megatron 从模型结构出发组织代码——TP 切矩阵、PP 切层。一个 DP 副本内的全部 bf16 参数拍进 `_ParamAndGradBuffer` 的连续内存、从不释放；梯度经 DDP hook 累加进 `main_grad`（默认 fp32），bucket 满了就 reduce-scatter；`DistributedOptimizer` 按字节区间把 fp32 主参数与优化器状态切成 $$1/N_d$$，更新完分片后拷回 param_data；`overlap_param_gather` 下 all-gather 推迟到下一 step 的前向 pre-hook 里逐 bucket 发起，把更新过的 bf16 参数拼回 buffer。进程组由 `RankGenerator(order="tp-cp-ep-dp-pp")` 枚举，装进 `ProcessGroupCollection` 显式传给各模块。

**必记**：

- 每参数常驻：$$2 + 4 + 12/N_d$$（默认 fp32 梯度）；通信 RS + AG = $$2N$$ 个元素、4 + 2 = 6 字节 / 参数，每 step 一次，两处都与计算重叠。
- 1F1B：过程式三段循环 + `P2PCommunicator` 合并收发 + `deallocate_output_tensor()` 释放已发出的激活（受 `ModelParallelConfig.deallocate_pipeline_outputs` 控制，默认关闭）。
- 趋势：Megatron-FSDP 也能切梯度与参数，"只做 ZeRO-1"的立场在松动；它以 v2 为主线（尚未稳定），v1 与 PyTorch FSDP2 后端计划弃用。

**常见误解**："Megatron 的显存省在算法上"——它的 ZeRO-1 字节账与别家一致，省的是通信重叠与碎片。

### 4. 第四篇：DeepSpeed——按优化器状态切

**核心问题**：一个 bf16 参数在 DeepSpeed Stage 3 里存在哪里、什么时候被 all-gather、什么时候被释放、它的 fp32 主副本在哪张卡上？

**结论**：DeepSpeed 从优化器状态出发：ZeRO 逐级切 O → G → P。Stage 3 下 bf16 参数常驻 $$1/N_d$$ 碎片（`ds_tensor`），`param.data` 被 `free_param()` 换成 `torch.empty(0)`——`param.shape` 读出来是 `(0,)`，真实形状只留在 `ds_shape`；module 的 pre-forward hook 触发参数协调器按 trace 预取 all-gather，近期不再用就释放（同时活着的完整参数以 `stage3_max_live_parameters` 为限，默认 10 亿个元素），反向再来一次；fp32 主参数是优化器里的扁平 fp32 分区。进程组委托 `mpu` 或克隆 world。

**必记**：

- 每参数常驻：$$(16 或 18)/N_d$$ + 临时取回的完整参数；通信 AG + AG + RS = $$3N$$ 个元素、2 + 2 + 2 = 6 字节 / 参数，每个 micro-batch 一遍。
- `param.data` 在一次前反向里换四次身份——Stage 3 的一切能力与代价都在这一句里。
- `deepspeed.zero.Init` 让模型从构造起就只有分片，不用它要先放得下完整模型。

**常见误解**："ZeRO-3 参数在显存里"——它在，但只有 $$1/N_d$$；任何在 hook 之外摸参数的代码拿到的是 0 元素张量（形状在 `ds_shape` 里），要 `GatheredParameters`。

### 5. 第五篇：torchtitan——用原生原语组合

**核心问题**：一个 bf16 参数在 torchtitan 里存在哪里、什么时候被 all-gather、什么时候被释放、它的 fp32 主副本在哪张卡上？

**结论**：torchtitan 从参数的表示出发：`fully_shard` 让每个参数成为 fp32 的 DTensor（多数是 `Shard(0)`）——它既是模型参数也是主参数；前向前 unshard 进连续 buffer 并按 `MixedPrecisionPolicy` 转成临时 bf16，反向后 reduce-scatter、free。装配顺序 meta 设备构造 → `parallelize` → `to_empty` → `init_weights`，405B 也不在单卡上物化完整模型；配置是返回 `Trainer.Config` 的 Python 函数，TP 的布局由 `ShardingConfig` 声明、通信写在 `forward` 里，进程组是 `DeviceMesh` 切成的几张视图。

**必记**：

- 每参数常驻：$$16/N_d$$ + 临时 bf16；通信 AG + AG + RS = $$3N$$ 个元素、2 + 2 + 4 = 8 字节 / 参数，默认每个累积步一遍；推迟归约并且前向后不 reshard，一个 step 只有 $$2N$$。
- 1F1B：`Schedule1F1B` 把 P2P 翻译成 `_Action` 表由 `_PipelineScheduleRuntime` 解释，zero-bubble 是表变换。
- FSDP1 的 `FlatParameter` 与 FSDP2 的每参数 DTensor 通信次数相同，差别在参数身份是否保留。

**常见误解**："FSDP2 比 FSDP1 通信少"——通信量与次数相同，变的是可组合性。

### 6. 第六篇：三个框架对比

**核心问题**：三种取向、三条时序、同一个动作的三种实现——各自的取舍与适合的场景？

**结论**：三个框架的差异压缩成一句话——各自从四种状态中的哪一种出发组织代码。每参数的通信字节数相近：Megatron 6、DeepSpeed 6、torchtitan 8；差距在次数：Megatron 每 step 一遍，后两者默认每个 micro-batch 一遍。表示决定可组合性：`ds_tensor` 灵活但私有、`FlatParameter` 高效但抹掉参数身份、`DTensor` 自描述能与 TP / DCP / `torch.compile` 直接组合。选型：追求 MFU 的千卡预训练选 Megatron，已有脚本要放大选 DeepSpeed，新项目与研究选 torchtitan。趋势是同向的：Megatron-FSDP、DeepSpeed 的 DeviceMesh、torchtitan 的 `ShardingConfig`——分片正在成为数据的属性。

**必记**：进程组三种组织（`RankGenerator` 枚举后显式传递 / mpu 委托 / `DeviceMesh` 视图）；前向前 all-gather 三种实现（`ds_tensor` + coalesced / `FlatParameter` / DTensor 拷进连续 buffer）；1F1B 三种写法（过程式 / 指令流 / 动作表）。

**常见误解**："三个框架显存不一样是因为算法不一样"——同一级 ZeRO 分摊后的常驻字节三家基本一致（差在梯度用 bf16 还是 fp32），显存不同主要来自选了哪一级、临时取回多少完整参数。

### 7. 第七篇：千卡配置实战——并行搭配、micro-batch、激活重计算与 MFU 调优

**核心问题**：一个 70B dense 模型，1024 张 H100（128 节点 × 8 卡），序列长 8192，global batch 4M token。TP、PP、DP 各多少？micro-batch 多大？要不要重计算？预期 MFU 多少？跑出来只有 32%，缺的 10 个点去了哪里？

**结论**：配置不是试出来的，是算出来再用少量实验校准的。四个自由度（TP · PP · DP · CP）三类约束（显存硬约束、通信软约束、global batch 由算法给定），推导顺序 TP → PP → DP → CP：TP 锁在 NVLink 域取 8、开 SP；PP 要放下 $$N/(t \cdot p)$$ 的静态状态与在途激活——1F1B 下第一个 stage 同时持有 $$p$$ 个 micro-batch 的激活，交错调度下还更多，所以 PP 不减少每卡的在途激活；DP 用满剩余的卡，$$m = B/(d \cdot b)$$；$$s = 8192$$ 不开 CP。为什么不用 FSDP128 代替 PP：每卡每 step 只有 4096 个 token，参数切分的通信按参数算、不随 token 摊薄，FSDP 默认的 $$3N_{local} \times m$$ 远比 PP + ZeRO-1 的 $$2N_{local}$$ 贵；调累积期间的开关能把通信压下来，但显存贴近或超过 80 GB。MFU 校准靠一张七项损失账——气泡、未重叠通信、重计算、数据等待、kernel 效率、CPU 发射、straggler——一份 trace 测前六项、多 rank 测第七项；先修配置错误，再查硬件，最后才碰结构。

**必记**：

- 候选 A：TP8 / PP4（$$v = 4$$）/ DP32，$$b = 1$$、$$m = 16$$，气泡 4.7%，每卡静态 14.1 GB + 激活 32.5 GB（在途 95 层）+ 开销 8 GB ≈ 55 GB，不需要重计算；候选 B：TP8 / PP2（$$v = 4$$）/ DP64，$$m = 8$$，约 66 GB。$$b = 2$$ 时两者都放不下（87 / 97 GB）。
- 每 step 通信（候选 A）：TP 300 GB NVLink（须与 GEMM 重叠）、DP 13.2 GB → 0.26 s（fp32 梯度归约）、PP 2.1 GB。FSDP128 版默认 282 GB 节点间、5.6 s，比约 3 s 的实际计算还长；推迟归约 124 GB / 2.5 s；再加前向后不 reshard 53 GB / 1.1 s，但每卡 89 GB 放不下，改成 bf16 归约是 35 GB / 0.7 s、72 GB。
- 理论 1.86 s / step（$$6 \times 69.5\text{B} + 6Lhs = 4.49 \times 10^{11}$$ FLOP / token）；七项预算相加约 3.84 s（48%），另留 0.59 s 余量，目标 42% ≈ 4.43 s ≈ 95 万 token/s；32% ≈ 5.81 s。
- 重计算：全量 +33% FLOP 省 94% 激活；选择性在 FlashAttention 下几乎不省；按层 $$N$$ 是"差一点"时最经济；先确认放不下再开。
- 重叠失败五因：没开 / bucket 太大 / 多余同步 / SM 争抢 / CPU 发得晚；DP 重叠只在最后一个 micro-batch 发生；TP 重叠靠分块流水、前提是开 SP。
- FP8 只快 GEMM，step 时间降 14–19%；torchtitan 只编译小函数，DeepSpeed 的 DeepCompile（默认关）编译整图；CUDA Graph 只治 CPU 开销。

**常见误解**："PP 越深激活越少"——每卡的在途激活不减少，减少激活的是 micro-batch、SP、CP 和重计算。另一个："MFU 低先换调度或换并行"——构造的拆解示例里配置错误约 7 个点，读一遍启动脚本就能修；结构问题只有约 0.5 个点。

### 8. 第八篇：分布式 checkpoint——格式、异步保存与重分片恢复

**核心问题**：一个 405B 模型、6 TB 状态的 checkpoint，同步写要停训练几分钟？异步写代价是什么？故障后剩 15 个节点而不是 16 个，能不能直接加载？

**结论**：checkpoint 有两个核心指标——保存开销决定能存多频繁，恢复灵活性决定换并行配置能不能加载。落盘不需要梯度，每参数 14（Megatron：bf16 参数 + fp32 主参数 + 两个矩）或 12（FSDP2）字节，且与并行配置无关。rank-0 汇总写单文件撞三堵墙：主机内存放不下、单网卡 114 s、单写入者 19–95 分钟；分片写每卡只有 350 MB，时间由存储的聚合带宽决定（500 GB/s–1 TB/s 时 6–11 s，100 GB/s 时约 57 s）。DCP 的 `save` 是 `local_step` → `reduce_scatter` → `write_data` → `all_reduce` 四步，Planner 决定谁写什么、Storage 写文件、`.metadata` 记每个张量的全局形状与每块的全局坐标，最后原子写入作为提交标记——磁盘上没有 rank / TP / PP，只有全局坐标，所以加载时每个本地块与磁盘块逐维算交集生成 `ReadItem`，零通信完成重分片。异步保存把 $$\delta$$ 从写入时间变成 staging 时间，代价是主机内存里一份状态副本；Young 公式说最优浪费只与 $$\sqrt{\delta/M}$$ 成正比，$$\delta$$ 缩小 100 倍浪费缩小 10 倍。$$M \approx 3.1$$ h 时，同步保存写到 500 GB/s 以上的存储只浪费 3.3%–4.4%；聚合带宽低于约 100 GB/s 时怎么调间隔都要浪费 10% 以上。存储慢或与别的任务共用、计划通信慢、要存得比 $$\tau_{opt}$$ 更密、规模更大，这几种情况异步才是必需。

**必记**：

- 405B 落盘 5.7 TB；16K 卡分片写每卡 350 MB。
- $$\tau_{opt} = \sqrt{2\delta M}$$，$$f_{min} = \sqrt{2\delta/M}$$；$$M \approx 3.1$$ h：$$\delta$$ = 1140 s（单写入者）→ 84 min、约 45%；57 s（分片写，100 GB/s）→ 19 min、10.1%；11 s（分片写，500 GB/s）→ 8.2 min、4.4%；2 s（异步，假设值）→ 3.5 min、1.9%。
- 每 3.5 分钟 5.7 TB 需 27 GB/s 聚合带宽、2.3 PB / 天写入量，保留策略必须跟上（最近 $$k$$ 个 / 每 $$N$$ 小时一个 / 里程碑）。
- staging 内存 = 每卡唯一字节 ×（1–2）：8B / 8 卡每卡 12 GB，千卡反而轻；等 staging 完成的点放在 `optimizer.step` 之前。
- 重分片条件：同 FQN、同全局形状、块带全局坐标；PP 变要展平 key；Megatron 分布式优化器的默认格式能变 DP（bucket 划分要相同），变 TP / PP 需 `fully_reshardable`；DeepSpeed ZeRO 文件绑 DP 度、需先 `ds_to_universal`。
- 提交标记：DCP `.metadata`、Megatron `latest_checkpointed_iteration.txt`、DeepSpeed `latest`，都在数据文件写完之后才写；DCP、NVRx、DeepSpeed 的 Fast / Decoupled 引擎会先对数据文件 fsync，DeepSpeed 默认引擎不会。

**常见误解**："checkpoint 大小随并行配置变"——TP / PP / DP 只决定每个张量切成几块放哪张卡，去掉 DP 复制后的唯一字节不变。另一个："大任务一定要异步保存"——要看 $$\delta$$：同步分片写 11 s 就能写完时，改异步只多省 2.5 个百分点；要写一分钟以上时，同步保存才怎么调都亏 10% 以上。

### 9. 第九篇：容错与弹性——故障率数学、straggler、SDC 与弹性训练

**核心问题**：16K 张卡平均约 3 小时坏一张（1024 卡约两天一次）。每次故障从发现到恢复训练要多久？其中检测、重启、加载 checkpoint、回退重算各占多少？把有效训练时间从 85% 提到 95%，最该缩短的是哪一段？

**结论**：$$M = M_{gpu}/N$$，故障率随卡数线性增长而每次故障的代价与卡数关系不大，所以同一套容错方案在 1024 卡上有效训练时间 98% 以上、到 16K 卡只剩 87%–92%。一次故障的损失 = 检测 $$T_d$$ + 重启 $$T_r$$ + 加载 $$T_l$$ + 平均回退 $$\tau/2$$，有效训练时间 $$G = (1 - L/M)/(1 + \delta/\tau)$$，Young 公式是忽略前三项时的一阶最优。检测时间要按 hang 占故障的比例 $$h$$ 平均：只有 hang 要等满超时（NCCL watchdog 默认 10 分钟），进程崩溃这类显式故障几秒就知道，$$T_d = h \cdot T_{hang} + (1 - h) \cdot 5$$ s。代入 Llama 3 的故障率，16K 卡上：慢存储的同步保存（$$\delta = 300$$ s）光保存和回退就要付掉 20% 以上，有效时间 71%–76%；$$\delta$$ 降到十秒量级（改异步，或把存储聚合带宽提到 500 GB/s）到 87%–92%。此后 $$h$$ 低于约一半时最大的一项是重启，高于一半才是检测。把 hang 检测压到 2 分钟（NVRx 的 section 超时），重启换成作业内重启（`ft_launcher` 终止全部 worker → 健康检查 → 热备节点顶上 → 拉起新进程 → 读 checkpoint）省掉等替换节点的时间，checkpoint 放本地，按假设的时长算到 92.6%–93.6%；$$\delta$$ 再降到 2 s 是 95% 上下。弹性是另一条路：torchft 把 DP 副本当独立失败单元，Lighthouse 做 quorum，坏一组其他组继续。此外还有三件时间线之外的事：straggler 的判据是计算长、等待短，且多数不是硬件而是序列长度与 stage 不均；SDC 靠在梯度 reduce 之前校验，`RerunStateMachine` 原地重跑分瞬时、换卡重跑分持久。

**必记**：

- Llama 3：16K 卡、54 天、466 次中断、419 次意外 → $$M \approx 3.1$$ h，反推单卡约 5 万小时（5.8 年）；78% 硬件、58.7% GPU、1.4% SDC；>90% 有效、3 次人工。
- 1024 卡 $$M \approx 48.8$$ h，几个场景从 93.8% 到 98.8%，差别不大；16K 卡 A → B 提升约 16 个点全部来自 $$\delta$$，B → C 再提升 1.6–5.9 个点，来自检测、重启与加载。
- 超时默认值：NCCL watchdog 10 min（到点后写记录、等 15 s、以 SIGABRT 退出）、NVRx section 超时（要自己设，文档示例 `step` 120 s）、torchft `heartbeat_timeout_ms` 5 s（`join_timeout_ms` 60 s 只是等 straggler 的上限，心跳一超时新 quorum 立刻形成）；`TORCH_NCCL_ASYNC_ERROR_HANDLING` 代码默认 3，torchrun 没见到这个变量时会设成 1，两种取值都会把超时变成进程退出。
- NVRx 的监视进程不随 worker 重启：`ft_launcher` 在拉起 worker **之前**就为每个 local rank fork 一个 `RankMonitorServer`，worker 重启时它只收到新的 cycle 号。
- torchrun：`--max-restarts` 默认 0；rendezvous c10d / etcd、`min:max` + `last_call` 30 s、join 600 s、心跳 5 s 一次、15 s 无心跳剔除。
- what-if 论文（OSDI 2025）：42.5% 的任务因 straggler 至少慢 10%，尾部浪费 45%；先看是否每步换 rank。
- 确定性：控制流必须确定、计算可带 tolerance；全局确定性很慢，只在校准与排查时开。

**常见误解**："千卡以下感受不到容错的价值，说明它没用"——1024 卡 $$M$$ 长达两天，数学上确实不值多少；同样从场景 A 换到场景 C，1024 卡提升约 5 个点，16K 卡提升 18–22 个点。另一个："straggler 就是坏卡，隔离节点即可"——硬件型在空间上集中、时间上持续；负载型每步换 rank，隔离好节点不解决问题。

### 10. 第十篇：训练稳定性与数据管线——loss spike、梯度范数、数据混合与流式加载

**核心问题**：第 137,000 步 loss 从 2.1 跳到 4.8。是数据、学习率、还是数值精度？要回答这个问题，需要哪些信号在事前就被记录下来，需要哪些状态能被精确回放？

**结论**：spike 的排查靠事前而不是事后。先看形态：瞬时（下一步就回来：坏 batch 或 bf16 偶发）、可恢复（几百步爬回：学习率或优化器状态）、发散（一路上去：logit 增长或精度链断裂）。五种成因各有指纹：学习率——param norm 增速在事前变快；bf16——无前兆单步跳；logit 增长——max attention logit 单调升过约 100，是唯一能在事前几百步看到的；坏数据——从同一 checkpoint 按原顺序重跑，在同一步再现；优化器状态——grad norm 在低平台后放大。预防按"必开"到"按需"：全局梯度范数裁剪（范数平方可加，但必须在正确的组上归约，算错会安静地过度裁剪）、warmup、QK-LayerNorm、z-loss、weight decay 例外、精度纪律、fp16 loss scale。处理是 PaLM 的回退约 100 步 + 跳过 200–500 个 batch，Megatron 用 `--iterations-to-skip` 执行 `dummy_train_step`，consumed 与 skipped 同步加。这个动作把数据管线牵进来：离线 tokenize 的 `.bin/.idx`、`GPTDataset` 由 seed 确定的三个索引、`BlendedDataset` 的确定性贪心混合、数据位置进 checkpoint——管线必须确定性、可回放、可跳过。

**必记**：

- 信号清单：loss avg / max、clip 前的 grad norm、param norm、LR、loss scale、skipped iters、num_zeros、max attention logit、consumed samples、data_loading%——每步记原始值、随 checkpoint 留档、按 rank 可查。
- 裁剪 $$g \leftarrow g \cdot \min(1, c/(\lVert g \rVert_2 + 10^{-6}))$$，$$c$$ 通常 1.0；clip 后的 grad norm 恒等于阈值、没有信息量。
- 回退 + 跳过代价约 150–250 步 / 次（均值约 200 步），对 100 万步的任务是 0.02%，一次训练里 20 次 spike 合计不到 0.5%——便宜的是处置，贵的是信号与基础设施。
- weight decay 例外默认仅 1-D 参数与 bias；输出层 z-loss：torchtitan 有 `z_loss_weight`（默认不加），Megatron 只有 MoE 路由的；`qk_clip_threshold` 默认 100。
- 恢复语义：Megatron 位置 = `consumed_train_samples` 一个整数，可换 DP；torchtitan `GrainDataLoader` 按 dp_rank 存迭代器状态，换 DP 数直接报错，seed 与混合权重变了却不报错；DeepSpeed 仅课程学习有状态。
- 数据等待几乎总是并发问题不是带宽问题：看 profiler 空隙 ∩ `__next__`、`data_loading(%)`、队列深度。

**常见误解**："loss spike 是脏数据"——数据只是五种成因之一，两种（bf16、logit 增长）是模型内部数值问题、一种是优化器状态。另一个："换了 DP 度就不能从 checkpoint 恢复数据顺序"——取决于位置的表示：一个样本计数可换，一份迭代器状态不可换。

### 11. 第十一篇：长时训练的可观测与运维——从指标到 hang 排查

**核心问题**：凌晨三点告警：step 时间从 12 秒变成 40 秒，没有报错。十分钟内你要判断是 straggler、数据、通信、还是硬件降频。你需要的每一个信号，在开训前有没有采集？

**结论**：把训练任务当作服务：看得见、叫得醒、查得出、有章法，差别在于按 rank 看、以 step 为时钟、以 checkpoint 为恢复点。三层指标按"谁能采、谁来看"划分：任务层一份（loss、grad norm、token/s、MFU、step 时间与抖动、step 是否前进）、进程层每 rank 一份（各阶段时间、通信等待、`memory_stats`、数据队列）、硬件层每卡一份（温度、功耗、时钟、XID、ECC、链路错误，由 DCGM 采）。"step 是否前进"是 hang 唯一可靠的信号——hang 时 GPU 利用率常是 100%、日志还在滚，所有指标都停在最后一个值而不是变坏，且必须由独立于训练进程的东西读取。hang 的归因靠 Flight Recorder：每次集合通信的发起与完成记在环形缓冲里，每个 rank 自己发现超时、自己写文件（没有广播），`torchfrtrace` 对齐后指出哪个 rank 缺席哪次通信或谁发了尺寸不同的张量；报"No errors found"就转硬件路径。性能回归四个嫌疑各一个决定性指标。成本把优先级统一到 GPU 小时：检测时间是有效训练时间公式里唯一完全由监控决定的一项。

**必记**：

- 四个嫌疑：straggler——每 rank 计算时间的 minmax（Timers 的 `forward-compute` / `backward-compute`，或梯度 hook 计时），偏长且通信等待最短的那个；step 时间被集合通信拉齐，比它找不出来；数据——`data_loading(%)` 或 GPU 空隙 ∩ `__next__`；通信——等待上升而计算不变 + IB 计数器；降频——`SM_CLOCK_HERTZ` 在满载时掉到 1.5 GHz 以下、温度 / 功耗触顶。另两个：碎片（`inactive_split_bytes`、`num_alloc_retries`）与日志爆量。
- 健康形态：step 时间抖动 1–2%，按时间取的 p95 / p50 > 1.2 说明有阵发的慢步；通信等待 < 2% step 时间。
- FR 默认开着：`TORCH_FR_BUFFER_SIZE=2000`、`TORCH_FR_DUMP_ON_TIMEOUT=true`；要做的是把 `TORCH_FR_DUMP_TEMP_FILE` 指到可收集的路径、缓冲加到 2 万、显式设 `TORCH_NCCL_ASYNC_ERROR_HANDLING=3`（torchrun 否则会设成 1）。
- 分工：TensorBoard / W&B 按 step 看曲线，Prometheus 按时间与 rank 告警；训练进程写每 rank JSONL、节点 sidecar 暴露，不让 Prometheus 抓一千个目标。
- 告警：page 的是 step 停止、NaN、连续重启失败、checkpoint 失败、有效训练时间跌破、MFU 掉 15%、XID / DBE；其余 record。
- 成本（假设 2.5 美元 / 卡时）：1024 卡一天 6.1 万美元；1 个 MFU 点 ≈ 30 天任务的 0.71 天 ≈ 4.4 万美元；hang 检测 10 分钟与 90 秒之差，就算每次故障都是 hang，1024 卡（约 48.8 小时一次）也只值 0.3 个百分点有效训练时间，16K 卡（约 3 小时一次）值 4.6 个百分点；告警 + runbook 每次事故省约 30 min，1024 卡是 512 GPU 小时 ≈ 1,280 美元，每月最多约 1.9 万美元，16K 卡每月最多约 480 万美元。

**常见误解**："GPU 利用率 100% 说明在正常训练"——NCCL kernel 自旋等对端时利用率也是 100%，只有 step 计数能区分"在跑"和"卡住"。另一个："Flight Recorder 是要额外开的调试工具"——它默认就开着（gloo 有自己的一份缓冲），多数团队只是没把 dump 路径接到能拿到文件的地方。

## 三、贯穿全系列的几条线

### 1. 状态线：四样东西的字节、位置、落盘与重建

总纲的第一句话是"训练引擎围绕状态组织"，十一篇是这句话在十一个层面上的展开。[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)给出四种状态的字节数与生命周期：前三样是 $$N$$ 的线性函数（16 或 18 字节 / 参数），激活是 token 数的线性函数（$$34sbh$$），激活峰值在前向末、梯度峰值在反向末。[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)决定它们放在哪张卡：每一个"切"对应一种通信，DP 系切副本之间的分工、模型并行系切一份模型。框架四篇（[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html)与[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)）把"放在哪"落到容器上——连续 buffer 的视图、$$1/N_d$$ 的碎片、`Shard(0)` 的 DTensor——同一个 bf16 参数三种存在方式。

四种状态上各篇的分工：

![四种状态与十一篇的关系网格：参数、梯度、优化器状态、激活四行，各列是各篇对它们做的事](/img/in-post/large-scale-training-recap-state-grid.svg)

[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)把其中两样写到磁盘：梯度与激活都不存，所以落盘是 14 或 12 字节，且去掉 DP 复制后的唯一字节与并行配置无关——这是能重分片的前提。[《容错与弹性》](/fault-tolerance-and-elastic-training.html)在一部分卡消失后重建它们：重分片加载是弹性训练在存储层的前提，torchft 从活着的副本组拉参数是另一种重建。[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)保证它们的数值不跑飞：fp32 主参数与 fp32 优化器状态这条精度链上的任何一环降到 bf16 都是风险，数据加载器的位置也是必须进 checkpoint 的状态。[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)让它们的字节数与位置成为进程层指标（`memory_stats` 的 allocated / reserved / `inactive_split_bytes`），它们的变化成为告警。任何一个训练系统的问题，先问"哪种状态、多少字节、在哪张卡、什么时候动"。

### 2. 算账线：显存 → 通信 → MFU → checkpoint 间隔 → 有效训练时间 → GPU 小时

每一篇加一项，最后换成同一个单位。[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)是两本账：字节的账决定能不能跑（$$16N$$ + 激活 + 开销 ≤ 每卡显存），FLOP 的账决定最快能多快（step 下限 = tokens × FLOP/token ÷ 卡数 × 峰值），MFU 是两者之比。[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)加通信量：$$2N$$、每个 micro-batch $$3N$$、$$sbh$$ 每层四次、气泡 $$\frac{p-1}{m}$$。[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)把它们合成配置推导——候选 A 的 55 GB、300 GB NVLink、1.86 s 理论、42% 目标——并把 MFU 缺口拆成七项各自标价；"每卡 token 少选 ZeRO-1 不选 FSDP"是通信账直接推出的结论。

[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)加 $$\delta$$ 与 $$M$$：Young 公式 $$\tau_{opt} = \sqrt{2\delta M}$$，最小浪费 $$\sqrt{2\delta/M}$$。[《容错与弹性》](/fault-tolerance-and-elastic-training.html)把它嵌进五项公式 $$G = (1 - (T_d + T_r + T_l + \tau/2)/M)/(1 + \delta/\tau)$$，Young 公式是忽略前三项时的一阶最优；同样的几个场景，1024 卡是 94%–99%，16K 卡是 71%–94%，差别全在 $$M$$ 与各项的相对大小。[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)把所有项换成 GPU 小时与美元：1 个 MFU 点 4.4 万美元、1024 卡一次 hang 的告警 + runbook 省 512 GPU 小时、checkpoint 间隔按 Young 从 24 分钟拉长到 66 分钟每月净省约 9,400 GPU 小时——用它排优先级。这条线的意义不在精确（每项 ±10%），在于先算再试：不可能的配置开机前排除，"多久存一次"从拍脑袋变成一个平方根。

### 3. 框架线：三种取向，同一个对象的三个名字

Megatron-LM 按模型结构切、DeepSpeed 按优化器状态切、torchtitan 用 PyTorch 原生原语组合。取向不同，要做的事是同一套：把四种状态装进容器、把 rank 组织成进程组、把状态写到磁盘、在故障后重建、让它们可观测。所以同一个对象在三家里各有一个名字：

| 对象 / 主题 | Megatron Core 0.21.0 | DeepSpeed 0.20.4 | torchtitan v0.5.0 | 讲它的篇 |
|---|---|---|---|---|
| 进程组 | `RankGenerator(order="tp-cp-ep-dp-pp")` 枚举后以 `ProcessGroupCollection` 显式传递 | 委托 `mpu`，或克隆 world | `DeviceMesh` 切成的几张视图 | 框架四篇 |
| 常驻的 bf16 参数 | `_ParamAndGradBuffer` 里的一段视图，整个训练不释放 | $$1/N_d$$ 的 `ds_tensor` 碎片，`param.data` 是 0 元素张量 | 不常驻：`Shard(0)` 的 fp32 DTensor，用到时 unshard 出临时 bf16 | 框架四篇 |
| 梯度 | 同一个 buffer 里的 fp32 `main_grad`，bucket 满了 reduce-scatter | 反向 hook 填 `IPGBucketZ3`，满了 reduce-scatter 进 `grad_partitions_flat_buffer` | 反向后 reduce-scatter 成 fp32 分片梯度（`MixedPrecisionPolicy` 的 `reduce_dtype`） | 框架四篇 |
| fp32 主参数与优化器状态 | `DistributedOptimizer` 按 bucket 里的字节区间切成 $$1/N_d$$ | 优化器里的扁平 fp32 分区 | fp32 DTensor 分片本身就是主参数 | 框架四篇 |
| 配置面 | argparse：`--tensor-model-parallel-size`、`recompute_*` 参数族 | 一份 JSON | 返回 `Trainer.Config` 的 Python 函数；TP 布局由 `ShardingConfig` 声明，通信写在 `forward` 里 | 《千卡配置实战》 |
| checkpoint 格式 | `ShardedTensor` 手写全局坐标（torch_dist 格式）；优化器分 `dp_reshardable`（只能变 DP）/ `fully_reshardable`（都能变） | 每 rank 一份 `torch.save`，绑 DP 度，换配置先 `ds_to_universal` | `CheckpointManager` 包 `dcp.async_save` | 《分布式 checkpoint》 |
| 全局梯度范数在哪个组上归约 | `grad_stats_parallel_group`（分布式优化器时等于整个 world） | `scaled_global_norm` 按参数组算 | DTensor 的 `_NormPartial` 归约后，PP 组再 all-reduce | 《训练稳定性与数据管线》 |
| 数据位置 | `consumed_train_samples` 一个整数，可换 DP 度 | 仅课程学习有状态 | `GrainDataLoader`（v0.5.0）按 dp_rank 存迭代器状态，不可换 DP 度 | 《训练稳定性与数据管线》 |
| 容错接口 | 与 NVRx 配合，覆盖检测、作业内重启、straggler、SDC、故障注入、预检六件事 | 基本依赖 torchrun | torchft 的集成示范 | 《容错与弹性》 |
| 可观测入口 | `Timers`（`--timing-log-option max / minmax / all`）与 `StragglerDetector` | `SynchronizedWallClockTimer` 与 monitor 后端 | `MetricsProcessor` 与每 rank 的结构化 JSONL | 《长时训练的可观测与运维》 |

Table: 同一个对象在三个框架里的名字

对照着读，能分清两件事：哪些是分布式训练本身的要求——优化器状态一定以 fp32 存在某处、ZeRO 每一级切掉哪种状态三家一致、落盘字节与并行配置无关；哪些只是框架的选择——连续 buffer 还是碎片、argparse 还是 Python 函数、自己写全局坐标还是让 DTensor 自描述。共同底座是 `torch.distributed`，三家的趋势同向：Megatron-FSDP v2、DeepSpeed 的 DeviceMesh、torchtitan 的 `ShardingConfig`——分片正在成为数据的属性。

### 4. 运维线：从恢复点到有人值班的系统

后四篇是一条从"能恢复"到"自动恢复"到"知道要恢复"的线。[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)的 checkpoint 是恢复点：提交标记、fsync、保留策略、版本兼容，$$\delta$$ 压到秒级后，万卡任务的间隔可以短到几分钟。[《容错与弹性》](/fault-tolerance-and-elastic-training.html)是自动化：三类故障三种检测手段——显式秒级、隐式靠超时、静默靠校验——torchrun 的 `_invoke_run` 循环、作业内重启、坏卡隔离与 `gpu_sniff_test` 预检，让 419 次中断里 416 次不需要人。[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)是数值层的可观测：十个信号每步记原始值、随 checkpoint 留档，回退 + 跳过是有章法的处置而不是重启。

[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)把它们接成一个有人值班的系统：三层指标、"step 是否前进"的独立 watchdog、Flight Recorder 的 dump 路径、page 与 record 的边界、开训清单 13 项（FR 演练与 page 通路测试最常被跳过）、runbook 的"症状 → 五分钟检查 → 处置 → 升级"、复盘写检测时间与恢复分解。检测时间 $$T_d$$ 是有效训练时间公式里唯一完全由监控决定的一项——这条线的终点回到《容错与弹性》的五项公式。

| 概念 | 哪几篇讲它，各自做了什么 |
|---|---|
| 四种状态与每参数 16 / 18 字节 | 《训练任务的状态解剖》：定义四样状态、给出系数<br/>《并行策略全景》：决定每样切给谁<br/>框架四篇：落到连续 buffer 的视图 / $$1/N_d$$ 碎片 / DTensor 三种容器<br/>《分布式 checkpoint》：落盘去掉梯度，成 14 / 12 字节<br/>《训练稳定性与数据管线》：解释 fp32 精度链为何不能降 |
| 激活 $$34sbh$$ 与 micro-batch | 《训练任务的状态解剖》：给公式<br/>《并行策略全景》：TP + SP 后除以 $$N_t$$、PP 在途 $$O(p)$$<br/>《千卡配置实战》：按在途层数算出 32.5 GB 并断定不需要重计算 |
| 通信量 $$2N$$ / $$3N$$（元素） | 《并行策略全景》：推导，并算出梯度累积下的次数<br/>框架四篇：在源码里找到 RS + AG 与 AG + AG + RS<br/>《千卡配置实战》：按三档开关算 FSDP128，都不如 PP + ZeRO-1 |
| 气泡 $$\frac{p-1}{m}$$ | 《并行策略全景》：推导与交错调度<br/>《千卡配置实战》：用 $$v = 4$$ 把 18.8% 压到 4.7% |
| MFU 与七项损失 | 《训练任务的状态解剖》：定义（不含重计算）<br/>《千卡配置实战》：拆成七项并各自标价<br/>《容错与弹性》：给 straggler 的成因与检测器<br/>《长时训练的可观测与运维》：给性能回归的决定性指标与每个点的价格 |
| $$\delta$$、$$M$$、$$\tau_{opt}$$ | 《分布式 checkpoint》：推导 Young 公式<br/>《容错与弹性》：嵌进五项公式<br/>《长时训练的可观测与运维》：用它算每月省多少 GPU 小时 |
| 重分片 / 换 DP 恢复 | 《分布式 checkpoint》：DCP 的交集加载<br/>《容错与弹性》：把它当作弹性训练的存储前提<br/>《训练稳定性与数据管线》：数据加载器位置能否换 DP 取决于表示 |
| 检测时间 $$T_d$$ | 《容错与弹性》：$$\delta$$ 降下来之后，hang 占比超过约一半时它是最大项<br/>《长时训练的可观测与运维》：唯一完全由监控决定的一项，"step 是否前进"是唯一可靠信号 |
| 回退与跳过 | 《分布式 checkpoint》：保留策略要留每 $$N$$ 小时一个<br/>《容错与弹性》：$$\tau/2$$ 是被动回退<br/>《训练稳定性与数据管线》：把它反过来主动用 |
| 三框架对照 | 框架四篇直到《长时训练的可观测与运维》：每篇一张表；取向不变（按结构切 / 按优化器状态切 / 原生原语组合），主题随篇变 |

Table: 贯穿十一篇的概念及其关系

下图是算账线上各量的依赖关系（箭头表示"决定"）：

```mermaid
%% 图：算账线各量的依赖关系：常驻状态与激活决定并行配置，配置决定通信量与气泡进 MFU，落盘字节决定 δ、τ_opt 与有效训练时间
flowchart TB
    S["常驻状态 16N / 18N"] --> P["并行配置 TP · PP · DP"]
    A["激活 34sbh"] --> P
    P --> C["每 step 通信量"]
    P --> B["气泡 (p-1)/(vm)"]
    C --> MFU["MFU"]
    B --> MFU
    S --> K["落盘字节 14N / 12N"]
    K --> D["$$\delta$$：同步写入或异步 staging"]
    D --> T["$$\tau_{opt} = \sqrt{2\delta M}$$"]
    T --> G["有效训练时间 G"]
    TD["检测时间 $$T_d$$（监控决定）"] --> G
    MFU --> H["GPU 小时 / 美元"]
    G --> H
```

这条链上的每个数字都可以当场重算。labs `12_recap_toys.py ledger` 不带任何常量，只用各篇的公式（$$16N$$、$$34sbh$$、$$6N + 6Lsh$$、$$(p-1)/(vm)$$、在途层数、Young 公式、五项公式、成本换算），把上面两章"必记"里的 44 个数字推一遍并与文中值对表：

<details markdown="1"><summary>输出：44 项全部一致（toy 实测）</summary>

```text
必记数字的重算（公式来自对应各篇，值来自总结表）：

  [      OK] 常驻 16N，405B（TB）：重算 6.494 vs 文中 6.49
  [      OK] 常驻 18N，405B（TB）：重算 7.305 vs 文中 7.3
  [      OK] 常驻 16N，70B（TB）：重算 1.129 vs 文中 1.13
  [      OK] 落盘 14N，405B（TB）：重算 5.682 vs 文中 5.7
  [      OK] 落盘 12N，70B（GB）：重算 846.600 vs 文中 847
  [      OK] 激活 34sbh，70B 每层（GB）：重算 2.282 vs 文中 2.28
  [      OK] 每 token 6N+6Lsh，70B（GFLOP）：重算 449.212 vs 文中 449
  [      OK] 理论 step 下限（s）：重算 1.860 vs 文中 1.86
  [      OK] 42% MFU 的 step 时间（s）：重算 4.430 vs 文中 4.43
  [      OK] 候选 A 气泡 (p-1)/(vm)，p=4 v=4 m=16（%）：重算 4.688 vs 文中 4.7
  [      OK] 候选 B 气泡 (p-1)/(vm)，p=2 v=4 m=8（%）：重算 3.125 vs 文中 3.1
  [      OK] 405B 非交错气泡 (p-1)/m，p=16 m=16（%）：重算 93.750 vs 文中 94
  [      OK] 候选 A 在途层数：重算 95.000 vs 文中 95
  [      OK] 候选 A 在途激活（GB）：重算 32.514 vs 文中 32.5
  [      OK] 候选 A 每卡显存（GB）：重算 54.569 vs 文中 55
  [      OK] 候选 A DP 通信，fp32 归约（GB）：重算 13.228 vs 文中 13.2
  [      OK] 候选 B 在途层数：重算 90.000 vs 文中 90
  [      OK] 候选 B 在途激活（GB）：重算 30.803 vs 文中 30.8
  [      OK] 候选 B 每卡显存（GB）：重算 66.086 vs 文中 66
  [      OK] 候选 B DP 通信，fp32 归约（GB）：重算 26.456 vs 文中 26.5
  [      OK] FSDP128 默认档，m=4（GB）：重算 282.200 vs 文中 282
  [      OK] FSDP128 只取一次、归约一次（GB）：重算 52.913 vs 文中 53
  [      OK] τ_opt，M=3.09h δ=1140s（min）：重算 83.977 vs 文中 84
  [      OK] 最小浪费，δ=1140s（%）：重算 45.250 vs 文中 45
  [      OK] τ_opt，M=3.09h δ=57s（min）：重算 18.778 vs 文中 19
  [      OK] 最小浪费，δ=57s（%）：重算 10.118 vs 文中 10.1
  [      OK] τ_opt，M=3.09h δ=11s（min）：重算 8.249 vs 文中 8.2
  [      OK] 最小浪费，δ=11s（%）：重算 4.445 vs 文中 4.4
  [      OK] τ_opt，M=3.09h δ=2s（min）：重算 3.517 vs 文中 3.5
  [      OK] 最小浪费，δ=2s（%）：重算 1.895 vs 文中 1.9
  [      OK] G 场景 A 同步、慢存储，16K 卡，全是 hang（%）：重算 70.763 vs 文中 70.8
  [      OK] G 场景 A 同步、慢存储，16K 卡，没有 hang（%）：重算 75.612 vs 文中 75.6
  [      OK] G 场景 B 异步，16K 卡，全是 hang（%）：重算 86.732 vs 文中 86.7
  [      OK] G 场景 B 异步，16K 卡，没有 hang（%）：重算 92.035 vs 文中 92.0
  [      OK] G 场景 C 异步+快检测+热备节点，16K 卡，全是 hang（%）：重算 92.614 vs 文中 92.6
  [      OK] G 场景 C 异步+快检测+热备节点，16K 卡，没有 hang（%）：重算 93.639 vs 文中 93.6
  [      OK] 1024 卡 τ_opt，δ=10s（min）：重算 31.250 vs 文中 31
  [      OK] G 场景 C，1024 卡，全是 hang（%）：重算 98.735 vs 文中 98.7
  [      OK] 1 个 MFU 点 = 30 天 / 42（天）：重算 0.714 vs 文中 0.71
  [      OK] 1 个 MFU 点 = 0.714 天 × 1024 卡 × $2.5/h（美元）：重算 43885.714 vs 文中 43750
  [      OK] 1024 卡一天（万美元）：重算 6.144 vs 文中 6.1
  [      OK] 告警+runbook 每次省 30 min（GPU 小时）：重算 512.000 vs 文中 512
  [      OK] 告警+runbook，1024 卡每月上限（万美元）：重算 1.887 vs 文中 1.9
  [      OK] 告警+runbook，16K 卡每月上限（万美元）：重算 483.184 vs 文中 480

44/44 项一致
```

注意"必记"值都是取整：1 个 MFU 点给出 0.714 天 ≈ 43,886 美元而文中写 0.71 天 ≈ 4.4 万美元——重算值比文中值更精确，方向一致。

</details>

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| bf16 训练每参数 2 字节，70B 只要 140 GB | 忘了梯度、fp32 主参数与 Adam 两个矩 | 每参数 16（或 18）字节，70B 1.13 TB，是一张 80 GB 卡的 14 倍 | [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html) |
| 开重计算后 MFU 上去了 | 重计算多算的 FLOP 只计入 HFU | MFU 不含重计算；全量重计算 HFU = 4/3 MFU | [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html) |
| TP 通信量最大所以最贵，能少就少 | 贵在关键路径上不可重叠，不只在量 | TP 锁在 NVLink 内 $$N_t \le 8$$；PP 量最小可重叠放最远 | [《并行策略全景》](/parallelism-strategies-which-state-to-shard.html) |
| ZeRO-2 比 ZeRO-1 多通信 | all-reduce 本来就是 reduce-scatter + all-gather | 按元素数、一个 micro-batch 计，ZeRO-1 / 2 都是 $$2N$$，ZeRO-3 是 $$3N$$；有累积时 ZeRO-3 默认每个 micro-batch 一遍 | [《并行策略全景》](/parallelism-strategies-which-state-to-shard.html) |
| FSDP2 比 FSDP1 通信少所以快 | 通信次数与量相同 | 差别是表示：每参数 DTensor 能与 TP、DCP、compile 组合 | [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) |
| torchtitan 常驻一份 bf16 参数 | FSDP2 常驻的是 fp32 分片 | bf16 只在一层前向、反向的几十毫秒里存在，fp32 分片就是主参数 | [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) |
| 千卡上用 FSDP 代替 PP，没有气泡更快 | 每卡每 step 只有 4096 个 token，参数通信不随 token 摊薄 | FSDP128 默认每卡 282 GB / 5.6 s，盖不住；推迟归约并且不 reshard 能降到 35–53 GB，但每卡显存要 72–89 GB。每卡 token 少选 PP + ZeRO-1 | [《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html) |
| PP 加深激活就少 | 1F1B 第一个 stage 同时持有 $$p$$ 个 micro-batch 的激活 | PP 不减少每卡的在途激活；减少的是 micro-batch、SP、CP、重计算 | [《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html) |
| checkpoint 大小随 TP / PP / DP 变 | 去掉 DP 复制后的唯一字节不变 | 落盘 14 或 12 字节 / 参数，与并行配置无关；这正是能重分片的前提 | [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html) |
| 异步 checkpoint 总是必需，或者总是锦上添花 | 最小浪费 $$\sqrt{2\delta/M}$$ 只看 $$\delta$$ 有多大，不看是同步还是异步 | $$M \approx 3.1$$ h 时，57 s 浪费 10.1%、11 s 浪费 4.4%、2 s 浪费 1.9%；存储慢、被共用、要存得更密或规模更大时异步才是必需 | [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html) |
| 有效训练时间低先缩短 checkpoint 间隔 | 间隔由 $$\tau_{opt} = \sqrt{2\delta M}$$ 决定，$$\delta$$ 不变缩间隔只是多付保存代价 | 先 $$\delta$$，回退项随它自动变小；再按 hang 占比决定先缩 $$T_r$$ 还是 $$T_d$$ | [《容错与弹性》](/fault-tolerance-and-elastic-training.html) |
| straggler = 坏卡，隔离节点即可 | 多数 straggler 是序列长度 / stage 不均衡，每步换 rank | 先看是否每步换 rank；是则查数据 packing 与 PP 布局 | [《容错与弹性》](/fault-tolerance-and-elastic-training.html) |
| loss spike 就是脏数据 | 五种成因里两种是模型内部数值问题、一种是优化器状态 | 先看形态与信号指纹：param norm、max logit、grad norm 平台、可复现性 | [《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html) |
| GPU 利用率 100% 说明训练正常 | hang 时 NCCL kernel 自旋等对端，利用率照样 100% | "step 是否前进"是 hang 唯一可靠信号，须由独立进程读取 | [《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（10 题）

1. Llama 3 405B（$$N = 405.85$$B）用 Megatron 默认路径（fp32 累加梯度）训练，常驻状态多少字节？它的 checkpoint 落盘多少？两个数为什么不同？

   <details markdown="1"><summary>答案</summary>

   常驻 $$18N \approx 7.3$$ TB（16 字节口径是 6.49 TB）；落盘 $$14N \approx 5.7$$ TB——checkpoint 不需要梯度（每 step 重算），只存 bf16 参数 + fp32 主参数 + 两个矩。

   </details>

2. Llama 3 8B（$$h = 4096$$、$$a = 32$$）、$$s = 8192$$、$$b = 2$$，按论文的标准层（系数 34）算，用 FlashAttention 时一层激活多少？不用呢？

   <details markdown="1"><summary>答案</summary>

   $$34sbh = 34 \times 8192 \times 2 \times 4096 \approx 2.28$$ GB（$$b = 1$$ 的 1.14 GB 翻倍）；不用 FlashAttention 要加 $$5as/h = 5 \times 32 \times 8192 / 4096 = 320$$，$$(34 + 320)/34 \approx 10$$ 倍，约 24 GB 一层。

   </details>

3. FSDP2 设 `reshard_after_forward=False`，只有一个 micro-batch 时每 step 通信量与每参数显存各变成多少？

   <details markdown="1"><summary>答案</summary>

   通信从 $$3N$$ 个元素回到 $$2N$$（省掉反向前的 all-gather）；有 $$m$$ 个 micro-batch 时还要推迟归约、累积期间不重新分片，一个 step 才是 $$2N$$。显存不再是 $$16/N_d$$，参数在前向后仍完整驻留，等于 ZeRO-2 的 $$2 + 14/N_d$$ 字节 / 参数。

   </details>

4. Llama 3 405B 用 TP 8 / PP 16 / DP 128，global batch 16M token、$$s = 8192$$、$$b = 1$$：$$m$$ 多少？非交错气泡占理想时间与总时间各多少？这与论文在 16384 卡上报告的 41% MFU 相容吗？

   <details markdown="1"><summary>答案</summary>

   16M / 8192 = 2048 条序列，DP 128 每路 16 条，$$m = 16$$；气泡 $$\frac{p-1}{m} = 15/16 = 94\%$$（相对理想时间），占总时间 $$15/31 = 48\%$$——光这一项就让 MFU 上限只剩 52%，很难相容，stage 必须再切（交错 $$v$$ 个 virtual stage 或更多 micro-batch）。

   </details>

5. [《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)的候选 B（TP8 / PP2 / DP64，$$v = 4$$）如果把 micro-batch 改成 $$b = 2$$：$$m$$ 与气泡率各多少？显存还放得下吗？

   <details markdown="1"><summary>答案</summary>

   $$m = 512 / (64 \times 2) = 4$$，气泡 $$\frac{1}{4 \times 4} = 6.25\%$$（比 $$b = 1$$ 的 3.1% 高）；第一个 stage 在途仍是 9 个 chunk、90 层，激活翻倍 30.8 → 61.6 GB，加静态 27.3 GB 与开销 8 GB 约 97 GB，80 GB 放不下——$$b$$ 大既加气泡又加激活，这组规格不重计算只能取 $$b = 1$$。

   </details>

6. 同步分片写 $$\delta = 60$$ s：16K 卡（$$M \approx 3.1$$ h）与 1024 卡（$$M \approx 48.8$$ h）的 $$\tau_{opt}$$ 与最小浪费各多少？

   <details markdown="1"><summary>答案</summary>

   16K 卡：$$\sqrt{2 \times 60 \times 11160} \approx 1157$$ s ≈ 19 min，浪费 $$\sqrt{120/11160} \approx 10.4\%$$；1024 卡：$$\sqrt{2 \times 60 \times 175680} \approx 4590$$ s ≈ 77 min，浪费 $$\sqrt{120/175680} \approx 2.6\%$$——同一个 $$\delta$$ 在千卡上可接受；在万卡上要么改异步，要么把存储的聚合带宽提上去（500 GB/s 时 $$\delta$$ = 11 s、浪费 4.4%）。

   </details>

7. [《容错与弹性》](/fault-tolerance-and-elastic-training.html)的场景 A（16K 卡：同步 $$\delta = 300$$ s、故障全是 hang 所以 $$T_d = 600$$ s、$$T_r = 300$$ s、$$T_l = 120$$ s、$$\tau = 43$$ min）有效时间 70.8%。若只把 $$T_d$$ 压到 60 s、其余不动，$$G$$ 变成多少？说明了什么？

   <details markdown="1"><summary>答案</summary>

   $$M = 10986$$ s、$$\tau/2 = 1290$$ s：分子 $$1 - (60 + 300 + 120 + 1290)/10986 \approx 0.839$$，分母 $$1 + 300/2580 \approx 1.116$$，$$G \approx 75\%$$——只提升约 4 个点；而同步改异步（场景 B）一步到 87%。分母（$$\delta/\tau$$）没压下去之前，动分子的收益有限，顺序是先 $$\delta$$。

   </details>

8. 70B 模型走 FSDP2 路径、1024 卡：checkpoint 落盘多少？每卡唯一字节多少？异步保存的 staging 主机内存每卡最多多少？

   <details markdown="1"><summary>答案</summary>

   $$12 \times 70.55\text{B} \approx 847$$ GB；每卡约 0.83 GB；staging 是每卡唯一字节 ×（1–2），最多约 1.7 GB——千卡反而轻，8B / 8 卡才是每卡 12 GB。

   </details>

9. 候选 A 一步 4.43 s，其中计算约 3.0 s、GEMM 占计算的 70%，FP8 让 GEMM 时间减 30–40%，step 时间降 14–19%。若某配置 GEMM 只占计算的 50%，FP8 能让 step 时间降多少？

   <details markdown="1"><summary>答案</summary>

   $$3.0 \times 0.5 \times (0.30 \sim 0.40) / 4.43 \approx 10\% \sim 14\%$$——非 GEMM kernel、通信、气泡、CPU 开销都不变，FP8 的收益完全取决于 GEMM 占比；GEMM 占比低的配置先修的不是精度。

   </details>

10. 单卡 MTBF 5 万小时，假设每次故障都是 hang：只靠 NCCL 10 分钟超时发现与靠"step 停 100 s"告警发现，1024 卡和 16384 卡平均一天各差多少 GPU 小时？按 2.5 美元 / 卡时是多少钱？

    <details markdown="1"><summary>答案</summary>

    每次差 600 − 100 = 500 s。

    - 1024 卡：每次 $$500 \times 1024 / 3600 \approx 142$$ GPU 小时；48.8 小时坏一次，一天 0.49 次，约 70 GPU 小时 ≈ 175 美元。
    - 16384 卡：每次约 2,276 GPU 小时；3.05 小时坏一次，一天 7.9 次，约 1.8 万 GPU 小时 ≈ 4.5 万美元。

    卡数乘 16，每次停的卡和故障次数都乘 16，损失乘 256。这只是检测一项，而且是上限；[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)算上 runbook 的决策时间是每次约 30 min，每月最多约 1.9 万美元（1024 卡）和 480 万美元（16K 卡）。

    </details>

### B. 跨篇综合（5 题）

1. Llama 3 405B 用 TP 8 / PP 16 / DP 128 训练时每卡常驻状态 13 GB，而它的 checkpoint 分片写每卡只有 350 MB。两个数为什么差 37 倍？

   <details markdown="1"><summary>答案</summary>

   - [《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)：13 GB 是每卡的 bf16 参数 + bf16 梯度（TP × PP 切成 1/128 份、在 128 个 DP 副本上各有一份）+ 被 ZeRO-1 切成 1/128 的 fp32 主参数与两个矩。
   - [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)：checkpoint 去掉 DP 复制（每个参数只写一次）、去掉梯度，5.7 TB 分到 16K 卡才是 350 MB。
   - [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)：两者都从 $$N$$ 的线性函数出发，只是系数不同（常驻 16 / 18、落盘 14）。

   </details>

2. torchtitan 训练在 16 个节点上跑，一个节点坏了，用剩下 15 个节点从最近的 checkpoint 继续。模型与优化器能不能直接加载？数据顺序能不能不重不漏地接上？有什么替代方案？

   <details markdown="1"><summary>答案</summary>

   - [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)：模型与优化器能直接加载——DCP 的 `.metadata` 只有全局坐标，新的 FSDP 分片与磁盘块算交集、零通信重分片。
   - [《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)：数据顺序不能——torchtitan 的 `GrainDataLoader` 按 dp_rank 存迭代器状态，下标是本 rank 切片内的，DP 度变了切片就变，恢复时直接报错（Megatron 的 `consumed_train_samples` 是一个整数，则可以）。
   - [《容错与弹性》](/fault-tolerance-and-elastic-training.html)：替代方案是 torchft 的副本组模型——坏的 DP 副本退出 quorum、其余继续、恢复后从活着的副本拉参数——或者按《千卡配置实战》的推导用同样的卡数换一组能整除的 TP / PP / DP。

   </details>

3. 第 137,000 步出现 spike，要按 PaLM 的做法回退到 spike 前约 100 步。候选 A（1024 卡、4.43 s / step）的落盘状态约 988 GB。异步保存（按 $$\delta = 2$$ s）与 rank-0 写单文件（单写入者 5 GB/s，$$\delta \approx 200$$ s）按 Young 公式各多久存一次？够不够回退用？

   <details markdown="1"><summary>答案</summary>

   - [《容错与弹性》](/fault-tolerance-and-elastic-training.html)：1024 卡的 $$M \approx 48.8$$ h = 175,781 s，不是 16K 卡的 3.1 h。
   - [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)：异步 $$\tau_{opt} = \sqrt{2 \times 2 \times 175781} \approx 839$$ s ≈ 14 min；单文件 $$\sqrt{2 \times 200 \times 175781} \approx 8385$$ s ≈ 2.3 h。
   - [《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)：候选 A 是 4.43 s / step，两个间隔合约 189 步和 1,893 步。要退到 spike 前至少 100 步，最近的 checkpoint 落在 spike 前 100–289 步，或者 100–1,993 步。
   - [《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)：回退 + 跳过成立的前提之一是 checkpoint 密度。千卡上故障少，按 Young 算出的间隔对回退来说太稀，要按回退的需要存得更密。每 100 步（443 s）存一次，异步只占 $$2/443 \approx 0.5\%$$ 的时间，单文件要占 $$200/443 \approx 45\%$$。要存得比 $$\tau_{opt}$$ 更密，正是需要小 $$\delta$$ 的理由；另外保留策略要留"每 $$N$$ 小时一个"供回退。

   </details>

4. 候选 A 跑出 32%，七项拆解里 straggler 占了 2 个点、且每次都是同一个 rank。接下来按哪几篇的手段查，顺序是什么？

   <details markdown="1"><summary>答案</summary>

   - [《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)：多 rank trace 比同一个 stage 各 rank 的计算时长，最慢 rank 比其余多出的部分就是它们在集合通信里等的时间，确认是 straggler 而非通信。
   - [《容错与弹性》](/fault-tolerance-and-elastic-training.html)：同一 rank 持续慢 → 硬件型（空间集中、时间持续），用 Megatron `StragglerDetector` 的 `elapsed()` 同一行看温度 / 功耗 / 频率，或 NVRx `Detector` 的 relative perf score，再用 `gpu_sniff_test` 跨 rank 找 outlier。
   - [《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)：对照硬件层 DCGM 的 `SM_CLOCK_HERTZ`（满载时 < 1.5 GHz 即降频）、ECC、NVLink / PCIe 重放计数，确认后按《容错与弹性》隔离节点。
   - 若每步换 rank，则不是硬件型，转《训练稳定性与数据管线》查数据 packing 与 PP 布局。

   </details>

5. 同一个 70B / 1024 卡任务，用 torchtitan 与用 Megatron 各自"最自然"的写法配置，DP 侧的通信量、每参数字节、checkpoint 落盘字节各是多少？

   <details markdown="1"><summary>答案</summary>

   - [《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)与[《torchtitan》](/torchtitan-architecture-and-source-guide.html)：Megatron 的自然写法是 DDP + 分布式优化器（ZeRO-1），torchtitan 的是 FSDP2（ZeRO-3）。
   - 《并行策略全景》与《千卡配置实战》：FSDP128 默认每个 micro-batch $$3N_{local}$$ 个元素、8 字节 / 参数，$$8.82\text{B} \times 8 \times 4 \approx 282$$ GB 节点间通信；候选 A 的 ZeRO-1 每 step 一遍、6 字节 / 参数，$$2.2\text{B} \times 6 \approx 13.2$$ GB。torchtitan 推迟归约并且不 reshard 能降到 35–53 GB，但每卡显存 72–89 GB，所以在这个规格上也该开 PP。
   - 每参数字节：Megatron $$2 + 4 + 12/N_d$$ vs torchtitan $$16/N_d$$ + 临时 bf16。
   - [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)：落盘 torchtitan 12 字节（fp32 分片本身就是主参数）vs Megatron 14 字节（bf16 参数 + fp32 主参数 + 两个矩）。

   </details>

### C. 面试题（7 题）

1. 给你一个 70B dense 模型和 1024 张 H100，序列长 8192，global batch 4M token。说出你的配置和每个数字的理由。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先算三个与配置无关的数：静态状态 $$18N \approx 1.27$$ TB、每 step $$1.88 \times 10^{18}$$ FLOP → 理论 1.86 s、每层每 micro-batch 激活 285 MB（TP8 + SP + FlashAttention），Llama 式层再乘 1.2；(2) TP = 8 锁 NVLink 域、开 SP；(3) PP 放下 $$N/(t \cdot p)$$ 与在途激活（交错调度下第一个 stage 在途 95 层 / 90 层）：PP4 每卡 55 GB、PP2 66 GB、PP1 89 GB 放不下；(4) DP = 32，$$m = 16$$，$$v = 4$$ 交错把气泡从 18.8% 压到 4.7%；(5) 不开重计算、不开 CP；(6) DP 用 ZeRO-1 不用 FSDP——每卡 4096 token，FSDP 默认 282 GB / 5.6 s 盖不住，调开关降到 35–53 GB 时显存又到 72–89 GB；(7) 七项预算相加约 48%，留 0.59 s 余量后预期 41–43%，目标 42% ≈ 4.43 s。
   **追问方向**：$$b = 2$$ 会怎样（激活 65 GB、总计约 87 GB，放不下，要按层重计算）；$$s$$ 拉到 32K 后哪一步变（CP）；FSDP 什么时候合适（每卡 token 多、m 小）；Llama 3 405B 的 16K 卡阶段为什么是 TP8 / CP1 / PP16 / DP128，而 128K 长上下文阶段改成 TP8 / CP16 / PP16 / DP8（同样是 16384 卡）。
   **好答案与一般答案的区别**：一般答案报一组并行度；好答案先算出每卡显存、每 step 各类通信量与理论时间，再说每个维度为什么落在那条链路上。

   </details>

2. Megatron-LM、DeepSpeed、torchtitan 三选一，你的判断依据是什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 三者实现同一张并行表，差在从哪种状态出发组织代码：按结构切 / 按优化器切 / 原生原语组合，DP 侧的通信也随之不同（ZeRO-1 每 step 一遍，ZeRO-3 / FSDP2 默认每个 micro-batch 一遍）；(2) Megatron：极致性能、TE / FP8、PP 与分布式优化器成熟，代价是模型必须用它的层写、几百个 flag；(3) DeepSpeed：包裹任意 `nn.Module` 零侵入、offload，代价是调试难、checkpoint 绑 DP 度需 `ds_to_universal`、容错依赖外部；(4) torchtitan：可读、可组合（DTensor + FSDP2 + DCP + compile）、是 PyTorch 官方参考用法，但默认 FSDP2 在每卡 token 少的千卡任务上要配 PP；(5) 每个主题的对照表（配置面、checkpoint、容错、数据、可观测）决定运维成本。
   **追问方向**：一个 bf16 参数在三家里各存在哪、fp32 主参数在哪；FSDP1 与 FSDP2 差在哪；Megatron-FSDP 反映什么趋势。
   **好答案与一般答案的区别**：一般答案说"Megatron 快、DeepSpeed 易用"；好答案用"一个 bf16 参数的一生"把显存表、通信时间线、checkpoint 格式的差别推出来。

   </details>

3. checkpoint 该多久存一次？怎么存？给出公式与数字。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) Young 公式 $$\tau_{opt} = \sqrt{2\delta M}$$，最小浪费 $$\sqrt{2\delta/M}$$；(2) $$M = M_{gpu}/N$$，Llama 3 16K 卡约 3.1 h；(3) 16K 卡、405B：单写入者 19 min → 约 45%，分片写到 100 GB/s 的存储 57 s → 10.1%，写到 500 GB/s–1 TB/s 6–11 s → 3.3%–4.4%，异步按 2 s 算 → 1.9%；所以存储慢、被共用、要存得更密或规模更大时异步才是必需；(4) 怎么存：分片写（每卡 350 MB）而不是 rank-0 汇总（19–95 分钟）；DCP 的 `.metadata` 记全局坐标、最后原子写入作提交标记；(5) 多级存储：本地 NVMe + 邻居副本秒级恢复、PFS 持久；(6) 代价：staging 内存、2.3 PB / 天写入量与保留策略、后台写入时间 < 间隔（27 GB/s）。
   **追问方向**：staging 完成点为什么要在 `optimizer.step` 之前；换 TP / PP / DP 加载要满足什么；Megatron 分布式优化器的 `fully_reshardable`；Daly 修正。
   **好答案与一般答案的区别**：一般答案说"每小时存一次、用异步"；好答案把 $$\delta$$、$$M$$ 代进平方根，说出同步保存在什么带宽下还够用、什么时候"怎么调都亏"。

   </details>

4. 一个 16K 卡任务的有效训练时间是 85%，要提到 95%。你怎么分析、先动哪一段？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 写出 $$G = (1 - (T_d + T_r + T_l + \tau/2)/M)/(1 + \delta/\tau)$$，分母是保存代价、分子是故障损失；(2) 先看 $$\delta$$，它同时决定保存和回退两项：如果同步写要几分钟，改异步或提高存储带宽一步能拿十几个点（16K 卡 71%–76% → 87%–92%）；(3) $$\delta$$ 到十秒量级后，从日志里统计 hang 占故障的比例 $$h$$，因为只有 hang 才等满 NCCL watchdog 默认的 10 分钟；(4) $$h$$ 低于约一半，最大项是 $$T_r$$：重建 CUDA context 与 NCCL communicator 省不掉，能省的是等替换节点，用热备节点顶上；(5) $$h$$ 高于一半，最大项是 $$T_d$$：改成"step 停 90 s"告警 + NVRx 的 section 超时；(6) $$T_l$$ 最后（本地 NVMe + 并行读）；(7) 按假设的时长，这几步走完是 92.6%–93.6%，$$\delta$$ 再降到 2 s 才到 95% 上下；(8) 再往上靠降低故障频率，或者弹性（torchft 副本组，不用全局重启）。
   **追问方向**：为什么 1024 卡上几个场景只差 5 个点；坏卡隔离能改哪一项；SDC 不在这个公式里怎么算。
   **好答案与一般答案的区别**：一般答案说"多存 checkpoint、快点重启"；好答案按公式给顺序，并说出每一步能拿几个点。

   </details>

5. 训练 loss 突然跳升，你排查的顺序是什么？需要哪些事前准备？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先看形态：瞬时 / 可恢复 / 发散，缩小到两三种成因；(2) 对照事前记录的信号指纹：param norm 增速（LR）、无前兆单步跳（bf16）、max attention logit 单调升过 100（logit 增长）、grad norm 低平台后放大（优化器状态）、按原顺序重跑在同一步再现（坏数据）；(3) 处理：回退约 100 步 + 跳过 200–500 个 batch（`--iterations-to-skip`），代价约 150–250 步（均值约 200）；(4) 事前准备：十个信号每步记原始值（clip 前的 grad norm）、随 checkpoint 留档、按 rank 可查；(5) 数据管线确定性可回放：离线 tokenize、seed 决定的索引、位置进 checkpoint；(6) 预防开关：全局范数裁剪在正确的组上归约、warmup、QK-LayerNorm、z-loss、WD 例外、精度纪律。
   **追问方向**：为什么全局范数算错会"安静地"过度裁剪；`qk_clip` 与 QK-LayerNorm 的区别；恢复时换 DP 度数据位置对不对得上。
   **好答案与一般答案的区别**：一般答案说"降 lr、跳过坏数据"；好答案把五种成因与五个信号一一对应，并指出便宜的是处置、贵的是信号与基础设施。

   </details>

6. 千卡任务所有进程都活着、GPU 利用率 100%，但 step 计数不动了。你怎么在十分钟内找到原因？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 这是 hang：唯一可靠的信号是"step 是否前进"，告警必须由独立于训练进程的 watchdog 读取；(2) Flight Recorder 默认开着，每个 rank 自己发现超时、自己写文件（没有广播），没有文件的 rank 可能就是没发起通信的那个，用 `py-spy` 或存下的栈查；前提是开训前把 `TORCH_FR_DUMP_TEMP_FILE` 指到可收集的路径、缓冲加到 2 万；(3) `torchfrtrace` 对齐所有 rank 的记录，指出第几次集合通信上哪些 rank 缺席、或谁发了尺寸不同的张量；(4) 手动路径：`py-spy dump --native` 全部 rank，多数停在 wait、少数停在别处 → 少数是嫌疑人；(5) 常见成因：某 rank 条件分支不一致、数据加载器在某 rank 耗尽、点对点死锁；(6) FR 报 "No errors found" → 转硬件路径（dmesg XID、DCGM、IB 计数器）；(7) 定位后按 runbook 处置：隔离节点、重启、从 checkpoint 恢复，复盘时写下检测时间与恢复分解。
   **追问方向**：为什么建议显式设 `TORCH_NCCL_ASYNC_ERROR_HANDLING=3`（避免清理 communicator 时再卡住）；`TORCH_DISTRIBUTED_DEBUG=DETAIL` 为什么不上生产；hang 检测从 10 分钟到 90 秒值多少有效训练时间。
   **好答案与一般答案的区别**：一般答案说"看日志、重启"；好答案说出 hang 为什么只有 step 计数能发现，以及 Flight Recorder 的链路与边界。

   </details>

7. 任务的 MFU 比设计目标低 10 个点，你怎么找回来？按什么顺序？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先确认口径：MFU 不含重计算、按 bf16 标称峰值算，别拿 HFU 比；(2) 拿一份完整 `ProfilerStep` 的 trace 按七项拆解——气泡、未重叠通信、重计算、数据等待、kernel 效率、CPU 发射——多 rank trace 测第七项 straggler；(3) 每项对照《千卡配置实战》的正常范围预算表（气泡率 × 前后向时间、TP 未盖住 0.2–0.4 s、数据等待 ≈ 0、CPU 0.1–0.3 s、straggler < 2%）；(4) 顺序（点数取自构造的拆解示例）：配置错误（重叠没开、bucket 太大、多余同步、SM 争抢、CPU 发得晚，约 7 个点）读一遍启动脚本就能修 → 硬件（降频、坏卡，约 2 个点，用[《容错与弹性》](/fault-tolerance-and-elastic-training.html)的检测器隔离）→ 管线（数据等待，[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)）→ 结构（pipeline 布局，约 0.5 个点）；(5) 每个点的价格：42% 下一个点是吞吐的 2.4%，30 天任务约 0.71 天、4.4 万美元；(6) 纪律：改一个变量、前后各 100 step 基准 + trace、配置进 git。
   **追问方向**：FP8 能拿几个点、为什么不是 2 倍；step 时间慢慢变长（性能回归）与一开始就低有什么不同；每卡 token 少时 FSDP 与 PP 哪个通信便宜。
   **好答案与一般答案的区别**：一般答案列一堆可能原因；好答案把 10 个点分到七项各自标价，先修便宜的、最后才碰结构。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出十一篇各讲什么；知道 16 字节 / 参数、$$2N$$ 与 $$3N$$、气泡 $$\frac{p-1}{m}$$、Young 公式、Flight Recorder 这些名词 |
| 掌握 | A 组能不翻书算出 8 题以上<br/>B 组能说出每题用了哪几篇的什么<br/>拿到一份模型与集群规格能推出配置并算出显存、通信量与理论 step 时间，拿到一份故障统计能算出有效训练时间并说出先动哪一段 |
| 能教人 | C 组每题能给出全部要点并预判追问；能解释十一篇里每个反直觉结论（PP 不减少激活、每卡 token 少不选 FSDP、checkpoint 大小与并行配置无关、异步保存什么时候才是必需、多数 straggler 不是坏卡、GPU 利用率 100% 也可能是 hang）为什么成立 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 4 题、C 组每题能说出一半以上要点。没过的部分回到第二章对应篇的"必记"，再回该篇正文；算不出来的题先回[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)把符号与两本账重建一遍——十一篇里所有数字都是从那两本账推出来的。

## 六、下一步

十一篇讨论的是训练引擎这一层：状态如何被切分、放置、持久化、恢复与监控。以下方向与它紧邻，但不在范围内：

- **集合通信的实现**：NCCL 的算法（Ring、Tree）、protocol、channel、拓扑探测、RDMA 与 GPUDirect、nccl-tests 与调优参数。本系列只使用 all-reduce、all-gather、reduce-scatter、all-to-all、send/recv 的**语义和通信量**，把它们的耗时当作由链路带宽决定的黑盒。
- **kernel 内部**：GEMM、attention、融合算子的实现与优化。本系列把 kernel 效率当作 MFU 损失的一个来源，讨论如何测量它的份额，不讨论如何提高它。
- **模型的算量与显存推导**：Transformer 每一层的 FLOP 与激活字节数的逐项推导。本系列的《训练任务的状态解剖》直接使用它们的结论公式（$$6N$$、激活估算式），不从矩阵形状重新推导。
- **算法与训练配方**：学习率、batch size 的选择、数据配比的算法依据、评测。本系列的《训练稳定性与数据管线》讨论 loss spike 的**工程**处理与数据管线的**工程**实现，不讨论它们对模型质量的影响。
- **集群资源层**：Kubernetes/Slurm 的调度、gang scheduling、GPU 切分、并行文件系统与对象存储的选型与配置。本系列的《分布式 checkpoint》与《容错与弹性》给出引擎对它们的要求，不讨论它们自身。
- **推理引擎**：训练完成的模型如何被服务。
- **后训练特有的系统问题**：RLHF（reinforcement learning from human feedback，基于人类反馈的强化学习）中生成与训练的协同、多模型的调度。本系列以预训练为主线，SFT 在系统层面与预训练同构；RL 后训练的系统另有[《RL 后训练基础设施：rollout 与训练如何共享一组 GPU》](/rl-post-training-infrastructure.html)。
- 以上方向在本站各自的去处，以及本系列在整张地图上的位置，见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)。

回到总纲：[《大规模训练工程：从并行策略到容错恢复》](/large-scale-training-from-parallelism-to-fault-tolerance.html)。

[^q0]: 八个，即总纲"最终目标"的八问，答案在[第二章](#二逐篇回顾)逐条给出：

    1. 每张卡上放了哪些状态、多少字节——[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)的显存账。
    2. 每个 step 走了多少通信、走哪条链路——[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)的五元组。
    3. 这个框架把参数与优化器状态存在哪里——[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html)里"一个 bf16 参数的一生"。
    4. MFU 应该是多少、实际差在哪一项——[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)的推导与七项拆解。
    5. checkpoint 多久存一次、换卡数能不能加载——[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)的 Young 公式与重分片。
    6. 坏一张卡会损失多少时间、怎么缩短——[《容错与弹性》](/fault-tolerance-and-elastic-training.html)的五项公式。
    7. loss 跳了回退到哪一步、跳过哪些数据——[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)的信号与数据回放。
    8. 卡住了哪个 rank 没到哪次集合通信——[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)的 Flight Recorder。

[^q1]: 按六类记，详见[第一章](#一总览系列回答的问题与主线)、[第三章](#三贯穿全系列的几条线)：

    1. **字节与算力**：每参数 16 字节（Megatron fp32 累加梯度 18），70B 1.13 TB、405B 6.49 TB；激活每层 $$34sbh$$（TP + SP 后除以 $$N_t$$）；每 token $$6N + 6Lsh$$。
    2. **通信与气泡**：DP / ZeRO-1 / ZeRO-2 通信 $$2N$$ 个元素、ZeRO-3 $$3N$$（默认每个 micro-batch 一遍）；TP $$N_t \le 8$$；气泡 $$\frac{p-1}{m}$$、交错后除以 $$v$$；组合顺序 TP → CP → PP → DP。
    3. **一份配置**：70B / 1024 卡 TP8 / PP4（$$v = 4$$）/ DP32、$$m = 16$$、每卡约 55 GB、理论 1.86 s、目标 42% ≈ 4.43 s。
    4. **落盘与间隔**：落盘 14 或 12 字节、405B 5.7 TB；$$\tau_{opt} = \sqrt{2\delta M}$$、最小浪费 $$\sqrt{2\delta/M}$$，$$M \approx 3.1$$ h 时 $$\delta$$ = 19 min → 约 45%、57 s → 10.1%、11 s → 4.4%、2 s → 1.9%。
    5. **故障与恢复**：$$G = (1 - (T_d + T_r + T_l + \tau/2)/M)/(1 + \delta/\tau)$$，16K 卡 71%–76% → 87%–92% → 92.6%–93.6%（范围随 hang 占比）；Llama 3 的 419 次 / 54 天、78% 硬件、1.4% SDC、>90% 有效；NCCL watchdog 10 min。
    6. **数值与成本**：PaLM 回退约 100 步 + 跳过 200–500 batch；max attention logit 约 100；1 个 MFU 点 ≈ 4.4 万美元。

[^q2]: 用第五章的三段自测：A 组 10 题判断与计算（至少 8 题）、B 组 5 题跨篇综合（至少 4 题）、C 组 7 道面试题（每题说出一半以上要点）；D 组的表给出"读过 / 掌握 / 能教人"三级的表现。详见[第五章](#五通关自测)。
