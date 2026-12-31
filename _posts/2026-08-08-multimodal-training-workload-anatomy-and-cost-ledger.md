---
layout: post
series: multimodal-training-infra
title: "多模态与生成模型训练（01）：负载画像——一步训练的三段账：数据、冻结编码与主干"
subtitle: "Workload Anatomy: Data, Frozen Encoding and Backbone in One Training Step"
date: 2026-08-08
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-30
---

> **更新 @2026-12-30**：本文引用 torchtitan v0.5.0、Megatron-Bridge v0.8.0 与 diffusers v0.44.0。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

LLM（Large Language Model，大语言模型）训练的一个样本是一条打包好的 4096-token 序列：磁盘上 16 KiB 的整数，读进来直接进模型，前向加反向约 201 TFLOPs（Tera FLOPs，万亿次浮点运算），整个模型都在训练。本系列的另外三种样本长这样：

1. **一张 1024² 的图**，训练文生图模型 FLUX.1-dev：磁盘上是几百 KiB 的 JPEG，先在 CPU 上解码、缩放、裁剪，再过三个不训练的编码器（T5-XXL、CLIP、VAE 编码器），最后才进要训练的 DiT（Diffusion Transformer，扩散 Transformer）；
2. **一段 5 秒的 720p 视频**，训练文生视频模型 Wan2.1-14B：81 帧解码后 214 MiB，在 DiT 里是 75,600 个 token；
3. **一条带三张图的图文样本**，训练 VLM（Vision-Language Model，视觉语言模型）Qwen3-VL-8B：图先过视觉编码器，再和文本一起进语言模型；而在第一阶段，视觉编码器和语言模型都冻结，只训中间几个小的投影层。

四种样本的单样本算量从 200 T 到 20 P 不等，花在哪里也各不相同。本篇把一步训练拆成**数据、冻结编码、主干**三段，先走一遍训练步，再用 FLOP、字节、秒三本账给这四个算例记账。后面各篇的每一个机制，改的都是这张账上的某一项。本文的核心问题是：

> **FLUX.1-dev 训一张 1024² 的图，DiT 的前向反向、T5 与 VAE 的编码各多少 FLOPs？换成 Wan 的 5 秒 720p 视频，哪一项变了几个量级？[^q0] VLM 第一阶段冻结视觉编码器与语言模型、只训投影层，算量为什么还有全量训练的六成？[^q1]**

> **多模态训练的单样本算量与 LLM 同级（图像、VLM）或高两个量级（视频），差别在算量之外：数据要解码，冻结的编码器要前向，冻结的位置决定反向走多远。**

## 一、总览

本篇先走一遍训练步，再记账。先看清一步里有哪些环节、三个框架各写在哪，才知道账上每一项在算什么；再依次记 FLOP、字节、秒三本账；最后看哪些参数会放大这些账，以及它和 LLM 训练差在哪。冻结的位置单独成章，因为它对 FLOP 账的影响最大，而 LLM 训练里没有对应的东西。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：本篇主线：先走一遍训练步，再记 FLOP、字节、秒三本账，最后看放大与对照
flowchart TB
    subgraph SPLIT["先看清一步训练里做了什么（第二、三章）"]
        direction TB
        C2["<b>一个训练步的十个环节（第二章）</b><br/>• 比 LLM 多四个：冻结编码、加噪、EMA、采样验证<br/>• 归成三段：数据、冻结编码、主干<br/>• 三个框架：同一行加噪公式，写在不同的地方"]
        C3["<b>扩散训练只走一次去噪网络（第三章）</b><br/>• 推理一步步走，训练随机取一个时间步直接算<br/>• 训练一个样本是推理一次生成的 1/9 到 1/33"]
        C2 -- "主干这一段要走几次" --> C3
    end
    subgraph LEDGER["三本账：算多少、放多少、要多久（第四至七章）"]
        direction TB
        C4["<b>FLOP 账：训练是前向的 3 倍（第四章）</b><br/>• 一个线性层：前向、dgrad、wgrad 三个矩阵乘<br/>• attention 的 2 个矩阵乘，反向变 4 个<br/>• 四个算例：201 T、233 T、19.9 P、253 T"]
        C5["<b>冻结之后按几倍记（第五章）</b><br/>• 在训练的模块之前：1 倍，不存激活<br/>• 在训练的模块之后：2 倍，梯度要穿过它<br/>• 只训 1.8% 的参数，算量仍有 62%"]
        C6["<b>字节账：放得下吗（第六章）</b><br/>• 每样本 16 KiB 到 214 MiB<br/>• 参数侧：训练的 16 字节，冻结的 2 字节<br/>• 激活侧：随 token 数涨"]
        C7["<b>秒的账：数据跟得上吗（第七章）</b><br/>• 每样本 0.1 s 到 51 s<br/>• 数据段每秒要供给多少样本"]
        C4 -- "3 倍里哪一份可以不算" --> C5
        C5 -- "不算的那份，激活要不要存" --> C6
        C6 -- "FLOPs 和字节换成时间" --> C7
    end
    C8["<b>放大与对照（第八章）</b><br/>• 分辨率、帧数、图像数各把哪一项放大<br/>• 四种样本和 LLM 放在一张表上<br/>• 每一项由后面哪一篇处理"]
    C9["<b>账本脚本（第九章）</b><br/>• 换模型、换卡重算"]
    C3 -- "一个样本 = 一次前向 + 一次反向" --> C4
    C7 -- "换分辨率、换时长，账怎样变" --> C8
    C8 -- "全部公式写成脚本" --> C9
    classDef split fill:#fff3e0,stroke:#b45309;
    classDef ledger fill:#e3f2fd,stroke:#1565c0;
    classDef use fill:#e8f5e9,stroke:#2e7d32;
    classDef prac fill:#f5f5f5,stroke:#616161;
    class C2,C3 split;
    class C4,C5,C6,C7 ledger;
    class C8 use;
    class C9 prac;
```

**说明**：

- **一个训练步的十个环节**：LLM 训练只有主干一段，多模态训练多出数据和冻结编码两段；本系列用的三个框架在这里第一次出场（[第二章](#二一个训练步的十个环节)）。
- **扩散训练只走一次去噪网络**：每个样本随机取一个时间步，主干只做一次前向加一次反向（[第三章](#三扩散训练每个样本只走一次去噪网络)）。
- **FLOP 账**：先讲清 3 倍怎么来，再给四个算例逐个记账；核心问题第一问的答案在这里（[第四章](#四flop-账训练是前向的-3-倍)）。
- **冻结之后按几倍记**：取决于冻结的模块在训练的模块之前还是之后；核心问题第二问的答案在这里（[第五章](#五冻结的位置决定反向走多远)）。
- **字节账**：每样本字节数，以及显存的参数侧与激活侧（[第六章](#六字节账每样本字节数与显存)）。
- **秒的账**：每样本时间，数据段每秒要供给多少样本（[第七章](#七秒的账每样本时间与数据段的供给速率)）。
- **放大与对照**：三个放大器、与 LLM 训练的对照，以及账上每一项由哪一篇处理（[第八章](#八放大与对照)）。
- **账本脚本**：本文的公式都在脚本里（[第九章](#九账本脚本multimodal_training_ledgerpy)）。

### 1. 四个算例

| 算例 | 训练的部分 | 不训练的部分 | 一个样本 | 主干的 token 数 |
|---|---|---|---|---:|
| 8B LLM（Qwen3-8B） | 语言模型 8.19B | 无 | 4096 个 token | 4,096 |
| FLUX.1-dev | DiT 11.9B | T5-XXL 编码器 4.76B<br/>CLIP-L 文本编码器 0.12B<br/>VAE 编码器 | 一张 1024² 的图，512 个文本 token | 4,608 |
| Wan2.1-14B | DiT 14.3B | umT5-XXL 编码器 5.68B<br/>3D VAE 编码器 | 720p、81 帧（16 fps，约 5 秒），512 个文本 token | 75,600 |
| Qwen3-VL-8B | 全量：全部 8.77B<br/>第一阶段：merger 与 3 个 deepstack merger，0.16B | 第一阶段：视觉编码器 0.41B、语言模型 8.19B | 三张 1024² 的图加文本，共 4096 个 token | 视觉 3 × 4,096<br/>语言模型 4,096 |

Table: 本篇的四个算例

8B LLM 选 Qwen3-8B，因为它就是 Qwen3-VL-8B 里的语言模型：一条纯文本样本在两者上的账完全相同，VLM 多出来的部分一眼就能看出。硬件按 H100 SXM（BF16 稠密峰值 989 TFLOPS，80 GB [HBM](# "tip: High Bandwidth Memory，高带宽显存")）算，主干的 MFU（Model FLOPs Utilization，模型算力利用率）默认取 0.4。全篇的数字都按公式估算，不是实测。

> [!NOTE] 视频为什么用 Wan2.1，而推理系列用 Wan2.2
> Megatron-Bridge v0.8.0 的训练配方是 Wan2.1-14B。推理系列的 Wan2.2-A14B 是两份结构与它相同的 14B DiT，按噪声高低分工。训练时一个样本只取一个时间步，只经过其中一份，所以本文按样本记的 token 数、FLOPs 和激活换成 Wan2.2 也成立；多出来的是另一份模型的训练状态。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一个训练步的十个环节 | LLM 训练的一步<br/>多出的四个环节与三段<br/>三个框架的分工<br/>torchtitan 训练 FLUX 的一步<br/>三个框架的加噪与 loss<br/>一个样本在三段里的张量 |
| 三 | 扩散训练只走一次去噪网络 | 随机取一个时间步<br/>同一组三个数：推理与训练<br/>训练一个样本与推理一次生成的算量<br/>时间步不改变算量 |
| 四 | FLOP 账 | 前向的两项<br/>线性层的三个矩阵乘<br/>attention 的反向<br/>8B LLM、FLUX、Wan、Qwen3-VL 逐个推导 |
| 五 | 冻结的位置 | 训练、冻结在后、冻结在前<br/>Qwen3-VL 第一阶段<br/>四种冻结组合<br/>冻结与激活 |
| 六 | 字节账 | 一个样本在每一站的字节数<br/>显存的参数侧<br/>显存的激活侧 |
| 七 | 秒的账 | 每样本时间<br/>冻结编码的时间<br/>数据段的供给速率 |
| 八 | 放大与对照 | 分辨率、帧数、图像数<br/>与 LLM 训练的对照<br/>每一项由哪一篇处理 |
| 九 | 账本脚本 | 用法、核心函数、输出 |
| 十 | 本文小结 | 规则、公式 |
| 十一 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、一个训练步的十个环节

> **LLM 训练的一步只有主干一段，多模态训练的一步多出哪两段？[^q2] 三个框架把它们各写在哪？[^q3]**

### 1. LLM 训练的一步只有主干

LLM 训练的数据在训练开始前就离线分好词，存成整数数组（Megatron 的 `.bin` / `.idx`）。训练时数据加载器按下标切出一段 4096 个 token，拷到 GPU，模型做一次前向、一次反向，优化器更新全部参数。这一步里 GPU 上只有一件事：**主干的前向与反向**。它的账在[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)的[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)里已经记清：每参数每 token 6 FLOPs，加一项随序列长度平方增长的 attention；显存是每参数 16 字节的训练状态加激活。

### 2. 多出的四个环节，归成三段

取数据、前向、交叉熵 loss、反向、优化器更新，每隔一段时间存 checkpoint、算一次验证 loss，这是 LLM 训练的全部环节。文生图与文生视频多出四个：冻结编码、加噪、EMA、采样验证。

| # | 环节 | LLM 训练里 | 生成模型训练里多了什么 | 归到哪一段 |
|---:|---|---|---|---|
| 1 | 取数据 | 一串整数 | 像素或预先算好的 latent 与文本嵌入，见[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html) | ① 数据 |
| 2 | 冻结编码 | 无 | T5、CLIP、VAE 编码器，放法见[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html) | ② 冻结编码 |
| 3 | 采时间步、加噪 | 无 | 每个样本随机取 $$\sigma$$，$$x_t = (1-\sigma)\,x_0 + \sigma\,\epsilon$$ | ③ 主干 |
| 4 | 前向 | Transformer | DiT，多两个输入：时间步与文本条件 | ③ 主干 |
| 5 | loss | 交叉熵 | 对 $$\epsilon - x_0$$ 的 MSE，可按 $$\sigma$$ 加权 | ③ 主干 |
| 6 | 反向 | 相同 | 相同 | ③ 主干 |
| 7 | 优化器 | 相同 | 相同 | ③ 主干 |
| 8 | EMA | 无 | 每步对参数做一次滑动平均，见[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html) | 主干之外 |
| 9 | 验证 | 验证 loss | 验证 loss 说明不了生成质量，要真的采样出图，见[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html) | 主干之外 |
| 10 | checkpoint | 相同 | 相同，另有 Hugging Face 格式的进出 | 主干之外 |

Table: 一个训练步的十个环节：LLM 与生成模型的对照

**说明**：

1. **三段的分法看 GPU 上做什么。**数据段在 CPU 上；冻结编码段在 GPU 上，只前向；主干段在 GPU 上，前向加反向。加噪是几次逐元素乘加，算进主干段，算量可以忽略。
2. **第 6、7、10 项和 LLM 训练相同**，三个框架在这几项上沿用各自训练 LLM 的那一套。
3. **第 8、9 项不在每个样本的账上。**EMA 每步更新一次参数的滑动平均，采样验证每隔很多步做一次，各有单独一篇来算。
4. **理解类的 VLM 只多出前两段。**它没有加噪、EMA 和采样验证，loss 仍是交叉熵；多出来的是图像的解码，以及第一阶段冻结的视觉编码器。

### 3. 三个框架的分工

本系列引用三个框架的源码。它们训练的是同一个目标，差别在这一步的代码归谁管：

| | torchtitan v0.5.0 | Megatron-Bridge v0.8.0 | diffusers v0.44.0 |
|---|---|---|---|
| 是什么 | PyTorch 原生的训练框架 | Megatron-Core 之上的配方库，附带 Hugging Face 权重转换 | 扩散模型库，训练是 `examples/` 下的单文件脚本 |
| 冻结编码在哪做 | 训练卡上，每步现算 | FLUX、Wan 在训练前离线算好；VLM 用冻结开关 | 训练卡上现算，或只算一次 |
| 加噪写在哪 | 模型类的 `preprocess_inputs` | 传给训练循环的 step 函数 | 脚本的 `for` 循环里 |
| 并行 | 主要用 FSDP | 数据并行加 TP、PP、CP、EP | 交给 accelerate |
| 本系列用它的例子 | FLUX.1-dev | Wan2.1-14B、Qwen3-VL、FLUX.1-dev | FLUX.1-dev、SDXL |

Table: 本系列用到的三个训练框架

每个框架怎样配置、怎样选，在[《三个框架的对照》](/multimodal-training-frameworks-compared.html)里展开。

> [!NOTE] Megatron-Bridge 并入了 Megatron-LM
> v0.8.0（2026-12-17）是独立仓库的最后一个版本，仓库在 2026-12-21 转为只读，后续开发在 [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) 的 `megatron/bridge/` 目录。本系列仍用 v0.8.0，原因有两个：
>
> - Megatron-LM 最新的正式版 Core 0.21.0 还不带这个目录，只有 `main` 分支有；
> - 到 2026-12-31，`main` 里还没有 FLUX、Wan 的代码，Qwen3-VL 只有模型代码，没有训练配方。这三样 v0.8.0 都有。

### 4. torchtitan 训练 FLUX 的一步

拿文生图走一遍。torchtitan 把一步训练分在两处：冻结编码和加噪写在 FLUX 模型自己的 `preprocess_inputs` 里，前向和反向由各个模型共用的训练引擎（`TrainingEngine`）来做。先看 `preprocess_inputs`：

```python title="torchtitan/models/flux/model.py：FluxModel.preprocess_inputs（v0.5.0，节选）"
input_dict["image"] = input_dict.pop("labels")
# !ref encode +7
input_dict = preprocess_data(
    device=input_dict["image"].device,
    dtype=dtype,
    autoencoder=autoencoder,
    clip_encoder=clip_encoder,
    t5_encoder=t5_encoder,
    batch=input_dict,
)

image_encodings = input_dict["img_encodings"]
clip_encodings = input_dict["clip_encodings"]
t5_encodings = input_dict["t5_encodings"]
batch_size = image_encodings.shape[0]

with torch.no_grad(), torch.device(image_encodings.device):
    noise = torch.randn_like(image_encodings)
    # !ref timestep
    timesteps = torch.rand((batch_size,))
    sigmas = timesteps.view(-1, 1, 1, 1)
    # !ref mix
    latents = (1 - sigmas) * image_encodings + sigmas * noise
    ...
    latents = pack_latents(latents)
    # !ref target
    target = pack_latents(noise - image_encodings)
```

它返回带噪的 `latents`、目标 `target`，以及文本嵌入、时间步这些模型参数。训练引擎拿到之后做前向和反向：

```python title="torchtitan/training_engine.py：TrainingEngine._non_pp_forward_backward_microbatch（v0.5.0，节选）"
# !ref forward
pred = self.model_parts[0](inputs, **model_kwargs)
loss, self.loss_metrics = self.loss_fn(
    pred,
    labels,
    **loss_kwargs,
)
del pred
with spmd.no_typecheck():
    # !ref backward
    loss.backward()
```

第一段节选删掉了位置编码的构造和上下文并行的切分，变量名不变。第二段里的 `inputs` 就是 `latents`，`labels` 就是 `target`；LLM 训练走的也是这一段。

**说明**：

1. **数据段在这两个函数之前就做完了。**传进来的 `input_dict` 已经是解码、缩放、随机裁剪好的图像（数据加载器在 CPU 上做，`_process_cc12m_image` 把短边缩放到目标分辨率、随机裁成方块、归一化到 $$[-1, 1]$$ 的 fp32 张量），加上 T5 与 CLIP 的 token id。
2. **冻结编码段是[`preprocess_data`](#encode)。**它依次调用 CLIP 文本编码器、T5 编码器和 VAE 的 `encode`，得到文本嵌入与图像 latent。三个编码器都不训练，每一步现算一遍。
3. **主干段是剩下的部分。**先[随机取一个时间步](#timestep)、[把 latent 与噪声按时间步混合](#mix)、[算出目标 `noise - image_encodings`](#target)，这几行都在 `torch.no_grad()` 里，是逐元素运算；然后 DiT [前向一次](#forward)、[反向一次](#backward)。

### 5. 加噪与 loss：三个框架是同一行公式

上面 torchtitan 的[取时间步](#timestep)、[混合](#mix)、[算目标](#target)三行，在另外两个框架里是这样写的：

<div class="code-tabs" data-labels="Megatron-Bridge|diffusers" markdown="1">

```python title="megatron/bridge/diffusion/common/flow_matching/flow_matching_pipeline.py：FlowMatchingPipeline.step（v0.8.0，节选）"
sigma, timesteps, sampling_method = self.sample_timesteps(batch_size, device)
noise = torch.randn_like(latents, dtype=torch.float32)
noisy_latents = self.noise_schedule.forward(latents.float(), noise, sigma)
...
model_pred = self.model_adapter.forward(model, inputs)
target = noise - latents.float()
weighted_loss, average_weighted_loss, ... = self.compute_loss(
    model_pred, target, sigma, batch
)
```

```python title="examples/dreambooth/train_dreambooth_flux.py：训练循环（v0.44.0，节选）"
noise = torch.randn_like(model_input)
u = compute_density_for_timestep_sampling(
    weighting_scheme=args.weighting_scheme, ...
)
indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
timesteps = noise_scheduler_copy.timesteps[indices].to(device=model_input.device)
sigmas = get_sigmas(timesteps, n_dim=model_input.ndim, dtype=model_input.dtype)
noisy_model_input = (1.0 - sigmas) * model_input + sigmas * noise
...
target = noise - model_input
loss = torch.mean(
    (weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(
        target.shape[0], -1
    ),
    1,
)
```

</div>

**说明**：

1. **三家的公式一样**：$$x_t = (1-\sigma)\,x_0 + \sigma\,\epsilon$$，目标 $$\epsilon - x_0$$，逐元素平方误差。Megatron-Bridge 的 `noise_schedule` 是 `LinearInterpolationSchedule`，`forward` 里就是 `(1.0 - sigma) * x0 + sigma * x1`。代码里的 `sigma` 就是下一章公式里的 $$t$$。
2. **不同的是 $$\sigma$$ 怎样抽**：

   | 框架与配方 | 分布 | 参数 |
   |---|---|---|
   | torchtitan FLUX | 均匀 | `torch.rand` |
   | Megatron-Bridge FLUX | logit-normal | 均值 0、标准差 1，`flow_shift` 1.0；每个 micro-batch 有 10% 的概率整批改用均匀 |
   | Megatron-Bridge Wan 预训练 | logit-normal | 标准差 1.5，`flow_shift` 2.5；改用均匀的概率 20% |
   | diffusers | 由 `--weighting_scheme` 选 | 默认 `none`，就是均匀 |

   Table: 三个框架抽时间步的分布

   分布影响学到什么和 loss 的方差，不改变 FLOPs，细节在[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)。

### 6. 一个样本在三段里的张量

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：torchtitan 训练 FLUX 的一步：数据段在 CPU，冻结编码段与主干段在 GPU
flowchart TB
    D["<b>① 数据段（CPU，数据加载器）</b><br/>• 从 WebDataset 分片读 JPEG 与文本<br/>• 解码、缩放、随机裁剪成方块<br/>• 分词：T5 512 个 id、CLIP 77 个 id"]
    E["<b>② 冻结编码段（GPU，只前向）</b><br/>• CLIP-L：池化向量 [768]<br/>• T5-XXL：文本嵌入 [512, 4096]<br/>• VAE 编码器：latent [16, 128, 128]"]
    M["<b>加噪（逐元素，no_grad）</b><br/>• t 取自均匀分布，噪声取自高斯分布<br/>• 按 t 混合 latent 与噪声，目标 = 噪声 − latent"]
    B["<b>③ 主干段（GPU，前向 + 反向）</b><br/>• DiT 前向一次：4,608 个 token（图像 4,096、文本 512）<br/>• MSE loss，反向一次<br/>• 优化器更新 11.9B 参数"]
    D -- "拷到 GPU" --> E
    E -- "latent 与文本嵌入" --> M
    M -- "带噪 latent、t、文本嵌入" --> B
    classDef cpu fill:#eceff1,stroke:#607d8b
    classDef frozen fill:#e3f2fd,stroke:#1565c0
    classDef train fill:#fff3e0,stroke:#b45309
    class D cpu
    class E frozen
    class M,B train
```

同一个样本画成数据结构，看每一段读写的张量和它们的大小：

![一个 FLUX 1024² 训练样本在三段里的张量与字节数](/img/in-post/multimodal-training-workload-anatomy-and-cost-ledger-flux-sample.svg)

**说明**：

1. **数据段的输出比原始文件大几十倍。**磁盘上几百 KiB 的 JPEG，解码裁剪后在 torchtitan 里是 $$[3, 1024, 1024]$$ 的 fp32 张量，12 MiB。LLM 的数据加载器读多少就送多少，这里每个样本要在 CPU 上做一次解码与缩放。
2. **冻结编码段把图像压小，把文本放大。**图像从 12 MiB 压成 512 KiB 的 latent（VAE 在空间上各压 8 倍、通道从 3 变 16）；文本从 512 个整数（2 KiB）变成 $$[512, 4096]$$ 的 bf16 嵌入，4 MiB。**进主干之前，文本比图像大 8 倍。**
3. **主干段的输入是两条拼起来的序列。**latent 按 $$2 \times 2$$ 打成 4,096 个 64 维的 token，与 512 个文本 token 拼成 4,608 个 token；目标与网络输出都是 $$[4096, 64]$$，和输入的图像部分同形状。

### 7. 四个算例各有哪三段

| 算例 | ① 数据段 | ② 冻结编码段 | ③ 主干段 |
|---|---|---|---|
| 8B LLM | 读预先分好词的整数 | 无 | 语言模型前向 + 反向 |
| FLUX.1-dev（torchtitan） | 解码 JPEG、缩放、裁剪、分词 | T5、CLIP、VAE 编码器，每步现算 | 随机时间步加噪，DiT 前向 + 反向 |
| Wan2.1-14B（Megatron-Bridge） | 训练前离线解码视频、算好 latent 与文本嵌入；训练时只读 | 训练时没有（已离线做完） | 随机时间步加噪，DiT 前向 + 反向 |
| Qwen3-VL-8B（Megatron-Bridge） | 解码图像，处理器切成 16×16 的 patch，分词 | 第一阶段：视觉编码器（前向）<br/>全量训练：无 | 全量：视觉编码器 + merger + 语言模型<br/>第一阶段：merger 训练，语言模型冻结但要反向穿过 |

Table: 四个算例的三段

Wan 的配方把前两段挪到了训练之外：Megatron-Bridge 的 `prepare_dataset_wan.py` 先把视频的 VAE latent 与 umT5 文本嵌入算好写成 WebDataset，训练时只读——这样做的账在[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)。Qwen3-VL 的视觉编码器在全量训练时是主干的一部分，在第一阶段变成冻结编码段，**同一个模块属于哪一段，由训练阶段决定**，[第五章](#五冻结的位置决定反向走多远)专门讲这件事。

### 8. 小结

- 生成模型的一步有十个环节，比 LLM 多冻结编码、加噪、EMA、采样验证四个；三个框架的加噪与 loss 是同一行公式，差别在代码归谁管。
- 一步训练 = ① 数据段（CPU 上解码、缩放、裁剪）+ ② 冻结编码段（不训练的编码器只做前向）+ ③ 主干段（训练的部分做前向加反向）。
- LLM 训练只有第三段；前两段是多模态训练多出来的，可以每步现算（torchtitan 的 FLUX），也可以离线做完（Megatron-Bridge 的 Wan）。

## 三、扩散训练每个样本只走一次去噪网络

> **扩散模型推理一次生成要走几十次去噪网络，训练一个样本为什么只走一次？[^q4]**

### 1. 训练的一步：随机取一个时间步

推理时，扩散模型从纯噪声出发，每一步用网络预测一个方向、往干净图的方向走一小步，FLUX.1-dev 默认走 28 步（推理系列[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的[「一次生成的时间线」](/diffusion-inference-workload-anatomy-and-cost-ledger.html#二一次生成怎样从噪声走到图)一章）。训练不需要走这条路：flow matching 把带噪 latent 定义成干净 latent $$x_0$$ 与噪声 $$\epsilon$$ 的直线插值

$$
x_t = (1 - t)\, x_0 + t\, \epsilon, \qquad v = \epsilon - x_0
$$

任意一个 $$t$$ 上的 $$x_t$$ 都可以由 $$x_0$$ 和 $$\epsilon$$ 一步算出来，不需要从 $$t = 1$$ 一步步走到 $$t$$。所以训练一个样本只做三件事，正是上一章代码里的那几行：

1. 随机取一个 $$t$$（torchtitan 用 `torch.rand`，在 $$[0, 1)$$ 上均匀取）和一份噪声 $$\epsilon$$；
2. 按公式算出 $$x_t$$ 与目标 $$v$$；
3. 网络对 $$x_t$$ 做**一次**前向，预测 $$\hat v$$，与目标算 [MSE](# "tip: Mean Squared Error，均方误差：逐元素差的平方取平均")，反向一次。

每个样本只覆盖一个时间步；几十个时间步上的预测能力，靠的是不同样本、不同步数随机取到不同的 $$t$$。

### 2. 同一组三个数：推理一步步走，训练一步算出

取一个只有 3 个数的 latent，沿用推理系列《负载画像》里的那组数。左边是推理，右边是训练，这次抽到 $$t = 0.30$$：

![同一组三个数：推理一步步走，训练一步算出](/img/in-post/multimodal-training-workload-anatomy-and-cost-ledger-noising.svg)

**说明**：

- **左边**：推理时干净 latent 是未知的，只能从纯噪声出发，每走一步都要问一次网络。橙色的数从 0.80 走到 0.50，用了 28 次前向（方向取理想值）。
- **右边**：训练时干净 latent 在手里。$$0.7 \times 0.50 + 0.3 \times 0.80 = 0.59$$，一次乘加就到了 $$t = 0.30$$ 的位置，不用走前面那些步。
- **loss**：目标是 $$0.80 - 0.50 = 0.30$$，假设网络预测 0.20，平方误差 $$(0.20 - 0.30)^2 = 0.01$$。另外两个数同样是 0.01，平均得 loss 0.01。
- 整个过程只调用了一次网络。加噪和算目标是几次逐元素乘加，与一次前向相比可以忽略。

### 3. 训练一个样本与推理一次生成的算量

推理一次生成走 $$T$$ 步，每步 $$g$$ 次前向（开 [CFG](# "tip: Classifier-Free Guidance，无分类器引导：每步再跑一次空文本的前向，按强度合成两个预测") 时 $$g = 2$$）；训练一个样本走一次前向加一次反向，反向约是前向的 2 倍（第四章）。两者的比是 $$T g / 3$$：

![FLUX 与 Wan 推理一次生成和训练一个样本的算量，按同一比例画](/img/in-post/multimodal-training-workload-anatomy-and-cost-ledger-train-vs-infer.svg)

| 模型 | 一次前向 | 推理一次生成（$$T \times g$$ 次前向） | 训练一个样本（3 次前向） | 推理 / 训练 |
|---|---:|---:|---:|---:|
| FLUX.1-dev 1024² | 74.4 T | 28 × 1 → 2.08 P | 223 T | 9.3 |
| Wan2.1-14B 720p 81 帧 | 6.52 P | 50 × 2 → 652 P | 19.6 P | 33 |

Table: 推理一次生成与训练一个样本的 DiT 算量

**训练一个图像样本的算量和推理一张图同一个量级，而不是几十倍。**这也是为什么一个 1024² 的 FLUX 训练样本（223 T）与一条 4096-token 的 LLM 训练样本（201 T）算量相近：两者都是「一次前向加一次反向」，而 DiT 的 4,608 个 token 过的 $$P_\text{tok}$$（6.45B）和 LLM 的 4,096 个 token 过的（7.57B）接近。

### 4. 时间步不改变算量

$$t$$ 只改变网络的输入数值（$$x_t$$ 混了多少噪声）和一个时间步嵌入，不改变序列长度，也不改变走的层数。所以：

- **一个 batch 里各样本的时间步不同，算量仍然相同**，时间步采样不会造成各卡负载不均；
- 时间步怎么取（均匀还是 logit-normal）影响的是 loss 的方差和收敛，不在 FLOP 账上——它的系统代价在[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)；
- 训练里也没有 CFG 的两次前向：CFG 要的「无条件」能力靠训练时按概率把文本换成空文本学到（torchtitan 的 `prompt_dropout_prob=0.447`），被置空的样本照样只走一次前向。

### 5. 小结

- 扩散训练的一个样本 = 随机一个 $$t$$ + 一次加噪 + 一次前向 + 一次反向；推理的几十步在训练里不存在。
- 训练一个样本约是推理一次生成的 $$3 / (T g)$$：FLUX 1/9，Wan 1/33。

## 四、FLOP 账：训练是前向的 3 倍

> **训练一个样本为什么是一次前向的 3 倍？四个算例各是多少？[^q5]**

### 1. 一次前向的两项

三本账用到的符号，右边一列以 FLUX.1-dev 1024² 为例：

| 符号 | 含义 | FLUX.1-dev 1024² |
|---|---|---|
| $$N$$ | 主干一条序列的 token 数 | 4,608（4,096 个图像 token + 512 个文本 token） |
| $$P$$ | 参数量（决定显存） | 11.9B |
| $$P_\text{tok}$$ | 一个 token 经过的矩阵乘参数量（决定 FLOPs） | 6.45B |
| $$L, d$$ | 含 attention 的层数、attention 的宽度 | 57、3072 |
| $$f$$ | MLP 的中间维 | 12,288 |
| $$\eta$$ | MFU | 0.4（VAE 编码取 0.2） |
| 峰值 | H100 SXM BF16 稠密 | 989 TFLOPS |

Table: 记账符号与 FLUX.1-dev 1024² 的取值

一次前向的算量沿用推理系列《负载画像》[「FLOP 账」](/diffusion-inference-workload-anatomy-and-cost-ledger.html#四flop-账一步要算多少)一章的两项：

$$
\text{FLOPs}_\text{fwd} = \underbrace{2\, P_\text{tok}\, N}_{\text{线性层}} + \underbrace{4\, L\, N^2\, d}_{\text{attention 的 } QK^\top \text{ 与 } PV}
$$

- **线性层**：每个 token 乘一遍它经过的权重，每个权重一次乘、一次加，所以是 $$2 P_\text{tok}$$。
- **attention**：$$QK^\top$$ 和 $$PV$$ 两个矩阵乘，各 $$2 N^2 d$$，这里 $$P$$ 是 softmax 之后的分数矩阵。因果 attention（LLM）只算下三角，这一项减半；DiT 与 ViT 是双向的，不减半。

### 2. 一个线性层：前向一个矩阵乘，反向两个

一个线性层 $$y = xW$$。反向要算两样东西：

- **dgrad**：$$\partial x = \partial y\, W^\top$$，把梯度传给前一层；
- **wgrad**：$$\partial W = x^\top\, \partial y$$，用来更新这一层的权重。

取 2 个 token、3 维输入、2 维输出，三个矩阵乘的数都可以手算：

![一个线性层的前向与反向：三个一样大的矩阵乘](/img/in-post/multimodal-training-workload-anatomy-and-cost-ledger-three-matmuls.svg)

**说明**：

- 三个矩阵乘都用到 token、输入维、输出维三个长度，只是求和的那一维不同，所以都是 $$2 \times 2 \times 3 \times 2 = 24$$ FLOPs。
- **②和③可以分别省掉**，条件不同，写在每行右上角；[第五章](#五冻结的位置决定反向走多远)用它推出冻结的模块按几倍记。

写成循环（$$x$$ 是 $$[n_\text{tok}, n]$$，$$W$$ 是 $$[n, k]$$），三段的循环次数一样：

```python title="一个线性层的前向与两个反向矩阵乘"
for t in range(n_tok):                       # 前向：y = x W
    for i in range(n):
        for j in range(k):
            y[t][j] += x[t][i] * W[i][j]     # 2·n_tok·n·k
for t in range(n_tok):                       # dgrad：∂x = ∂y Wᵀ，给前一层
    for i in range(n):
        for j in range(k):
            dx[t][i] += dy[t][j] * W[i][j]   # 2·n_tok·n·k
for i in range(n):                           # wgrad：∂W = xᵀ ∂y，给本层权重
    for j in range(k):
        for t in range(n_tok):
            dW[i][j] += x[t][i] * dy[t][j]   # 2·n_tok·n·k
```

### 3. attention：前向两个矩阵乘，反向四个

attention 的核心没有权重，但有两个矩阵乘，每个的两个输入都要梯度。softmax 是逐行运算，算量可以忽略：

| 前向 | 反向 | 为什么要算 |
|---|---|---|
| $$S = QK^\top$$ | $$\partial Q = \partial S\, K$$ | 传给产生 $$Q$$ 的投影 |
| ^^ | $$\partial K = \partial S^\top Q$$ | 传给产生 $$K$$ 的投影 |
| $$O = PV$$，$$P = \text{softmax}(S)$$ | $$\partial P = \partial O\, V^\top$$ | 经 softmax 传回 $$\partial S$$ |
| ^^ | $$\partial V = P^\top\, \partial O$$ | 传给产生 $$V$$ 的投影 |

Table: attention 的两个前向矩阵乘与四个反向矩阵乘（省略缩放系数）

每个矩阵乘都是 $$N \times N \times d$$ 的规模，各 $$2N^2 d$$ FLOPs（$$d$$ 是各头宽度之和）。前向 2 个，反向 4 个，一共 6 个，也是前向的 3 倍。所以两项合起来：

$$
\text{FLOPs}_\text{train} = 3 \times \text{FLOPs}_\text{fwd}
$$

这就是 LLM 训练的「每参数每 token 6 FLOPs」（$$3 \times 2$$）。它只对**训练的**部件成立，冻结的部件按[第五章](#五冻结的位置决定反向走多远)的规则记。

### 4. 8B LLM：Qwen3-8B 的 4096 个 token

Qwen3-8B 有 36 层，$$d = 4096$$，32 个 query 头与 8 个 KV 头（每头 128 维），SwiGLU 的中间维 12,288，词表 151,936，输入嵌入与输出层不共享：

| 部分 | 算式 | 参数 |
|---|---|---:|
| attention 投影（Q、O 各 $$4096^2$$，K、V 各 $$4096 \times 1024$$） | $$36 \times (2 \times 4096^2 + 2 \times 4096 \times 1024)$$ | 1.51B |
| MLP（SwiGLU 三个矩阵） | $$36 \times 3 \times 4096 \times 12288$$ | 5.44B |
| 输出层 | $$4096 \times 151936$$ | 0.62B |
| $$P_\text{tok}$$ 合计 | | 7.57B |
| 输入嵌入（查表，不算 FLOPs） | $$151936 \times 4096$$ | 0.62B |

Table: Qwen3-8B 一个 token 经过的矩阵乘参数

一条 4096-token 序列：线性项 $$2 \times 7.57\text{B} \times 4096 = 62.0$$ T，因果 attention $$4 \times 36 \times 4096^2 \times 4096 / 2 = 4.95$$ T，前向 67.0 T，**训练 201 T**。attention 只占 7%。

### 5. FLUX.1-dev 1024²：主干 223 T，编码不到 5%

**token 数。**1024² 的图经 VAE 在空间上各压 8 倍得到 $$128 \times 128$$ 的 latent，再按 $$2 \times 2$$ 打包成 $$64 \times 64 = 4096$$ 个图像 token；T5 文本固定 512 个 token，与图像 token 拼成一条序列做联合 attention，$$N = 4608$$。

**主干。**19 个双流块加 38 个单流块，一个 token 每块经过 $$12 d^2$$ 参数（推导见推理系列《负载画像》的「FLOP 账」一章），$$P_\text{tok} = 57 \times 12 \times 3072^2 = 6.45\text{B}$$。线性项 $$2 \times 6.45\text{B} \times 4608 = 59.5$$ T，attention $$4 \times 57 \times 4608^2 \times 3072 = 14.9$$ T，前向 74.4 T，**训练 223 T**。

**冻结编码。**

| 编码器 | 输入 | 算式 | 前向 FLOPs |
|---|---|---|---:|
| T5-XXL 编码器 | 512 个 token | $$2 \times 4.63\text{B} \times 512$$ + attention 0.10 T | 4.84 T |
| CLIP-L 文本编码器 | 77 个 token | $$2 \times 85\text{M} \times 77$$ | 0.01 T |
| VAE 编码器 | $$[3, 1024, 1024]$$ | 逐层数卷积（下表） | 4.88 T |
| 合计 | | | 9.7 T |

Table: FLUX.1-dev 1024² 三个冻结编码器的前向 FLOPs

VAE 编码器是卷积网络，没有 $$P_\text{tok}$$ 可用，要逐层数：一个 $$3 \times 3$$ 卷积在每个输出像素上做 $$2 \times C_\text{in} \times C_\text{out} \times 9$$ 次浮点运算。FLUX 的编码器通道数 128 / 256 / 512 / 512，每一级两个残差块（各两个卷积）加一个下采样卷积，最低分辨率上有一个 attention。

拿第 1 级写全：4 个 $$128 \to 128$$ 的卷积，每个 $$2 \times 128 \times 128 \times 9 \times 1024^2 = 0.309$$ T，共 1.237 T；下采样卷积的输出是 512²，只有四分之一的像素，0.077 T。合计 1.31 T。其余各级同样算：

| 一级 | 分辨率 | 通道 | FLOPs |
|---|---|---:|---:|
| 1 | 1024² | 128 | 1.31 T |
| 2 | 512² | 256 | 1.18 T |
| 3 | 256² | 512 | 1.18 T |
| 4 | 128² | 512 | 0.31 T |
| 中间块（两个残差块 + 16,384 个位置的 attention） | 128² | 512 | 0.89 T |
| 合计（含输入、输出卷积） | | | 4.88 T |

Table: FLUX VAE 编码器 1024² 各级的 FLOPs

冻结编码合计 9.7 T，占一个训练样本总算量（233 T）的 4.2%。**FLUX 1024² 的算力几乎全在主干。**

### 6. Wan2.1-14B 720p 81 帧：attention 占七成

**token 数。**Wan 的 3D VAE 在空间上压 8 倍、时间上压 4 倍且第一帧单独编码，81 帧得到 $$1 + 80/4 = 21$$ 个 latent 帧，每帧 $$90 \times 160$$；patch 为 $$1 \times 2 \times 2$$，一帧 $$45 \times 80 = 3600$$ 个 token，$$N = 3600 \times 21 = 75{,}600$$。文本走 cross-attention，不进 $$N$$。

**主干。**40 层，$$d = 5120$$，FFN 中间维 13,824。一个视频 token 每层经过 self-attention 的 4 个投影（$$4d^2$$）、cross-attention 的 Q 与输出投影（$$2d^2$$，K、V 只处理 512 个文本 token）和 FFN（$$2 \times 5120 \times 13824$$），$$P_\text{tok} = 40 \times 299\text{M} = 11.95\text{B}$$：

- 线性项 $$2 \times 11.95\text{B} \times 75600 = 1.81$$ P；
- self-attention $$4 \times 40 \times 75600^2 \times 5120 = 4.68$$ P；
- cross-attention $$4 \times 40 \times 75600 \times 512 \times 5120 = 0.03$$ P；
- 前向 6.52 P，attention 占 72%，**训练 19.6 P**，是 LLM 样本的 97 倍。

**冻结编码。**umT5-XXL 与 T5-XXL 的编码器结构相同，512 个 token 4.84 T。3D VAE 编码器的卷积是 $$3 \times 3 \times 3$$ 的，每个输出位置做 $$2 \times C_\text{in} \times C_\text{out} \times 27$$ 次浮点运算，位置数还要乘帧数。第 1 级的 4 个 $$96 \to 96$$ 卷积就是 $$4 \times 2 \times 96^2 \times 27 \times 81 \times 720 \times 1280 = 149$$ T：

| 一级 | 帧数 × 分辨率 | 通道 | FLOPs |
|---|---|---:|---:|
| 1 | 81 × 720×1280 | 96 | 151.7 T |
| 2 | 81 × 360×640 | 192 | 134.3 T |
| 3 | 41 × 180×320 | 384 | 68.0 T |
| 4 | 21 × 90×160 | 384 | 9.6 T |
| 中间块（两个残差块 + 逐帧 attention） | 21 × 90×160 | 384 | 16.7 T |
| 合计（含输入、输出卷积） | | | 382 T |

Table: Wan 3D VAE 编码器 720p 81 帧各级的 FLOPs（含该级末尾的下采样）

前两级占 286 T，因为时间维的压缩从第 2 级末尾才开始，前两级都要处理全部 81 帧。冻结编码合计 0.39 P，占 1.9%。

**从 FLUX 到 Wan，变了两个量级的是 attention 项**：$$N$$ 涨了 16.4 倍，attention 项涨了 $$16.4^2 \times \frac{40 \times 5120}{57 \times 3072} \approx 315$$ 倍，从 14.9 T 到 4.68 P；线性项只涨 30 倍。

### 7. Qwen3-VL-8B：视觉编码器随图像数变

**结构。**先看一张图怎样进语言模型：

![Qwen3-VL-8B：一张图怎样进语言模型](/img/in-post/multimodal-training-workload-anatomy-and-cost-ledger-qwen3vl-structure.svg)

**说明**：

- **patch**：图切成 16×16 像素的小块，一张 1024² 的图是 $$64 \times 64 = 4096$$ 个。
- **ViT**（Vision Transformer，视觉 Transformer）：视觉编码器，27 层，$$d = 1152$$，MLP 中间维 4,304，每张图内部做双向全注意力。
- **merger**：连接两个模型的投影层，把相邻 $$2 \times 2$$ 个 patch 拼成一个 4,608 维的向量，投影成语言模型的 4,096 维。一张图变成 1,024 个 token，填进输入序列里图像的位置。
- **deepstack**：另外 3 个同样的 merger，把 ViT 第 8、16、24 层的输出也投影一遍，加到语言模型第 0、1、2 层的输出上。

**一张图的前向。**

| 部分 | 算式 | FLOPs |
|---|---|---:|
| ViT 线性层（含 patch embed） | $$2 \times 412.8\text{M} \times 4096$$ | 3.38 T |
| ViT attention | $$4 \times 27 \times 4096^2 \times 1152$$ | 2.09 T |
| 4 个 merger（各 $$4608 \to 4608 \to 4096$$，40.1M 参数） | $$2 \times 4 \times 40.1\text{M} \times 1024$$ | 0.33 T |
| 一张图合计 | | 5.80 T |

Table: Qwen3-VL-8B 视觉部分处理一张 1024² 图的前向 FLOPs

这与理解类推理那一篇（[《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html)）算出的 5.80 T 是同一个数。

**一条带三张图的样本。**序列 4,096 个 token，其中 3,072 个是图像 token。语言模型的账与纯文本样本相同（前向 67.0 T），视觉部分前向 $$3 \times 5.80 = 17.4$$ T。全量训练：

$$
3 \times (17.4 + 67.0) = 253 \text{ T}
$$

视觉部分占 21%。同一条序列如果是纯文本，视觉部分为零，总量 201 T。**VLM 的单样本算量随图像数在 201 T 到 253 T 之间变**，而按 token 数打包时这两种样本长度相同——这是[《变长样本》](/variable-length-samples-bucketing-and-packing.html)要处理的负载不均。

### 8. 小结

- 训练的部件按前向的 3 倍记：线性层是前向、dgrad、wgrad 三个矩阵乘，attention 是 2 个变 6 个。
- 图像与 VLM 的单样本算量和 LLM 同级，视频高两个量级，高出来的主要是 attention。

![四个算例的训练算量构成](/img/in-post/multimodal-training-workload-anatomy-and-cost-ledger-flops-breakdown.svg)

| 算例 | 主干一次前向 | 冻结编码 | 训练一个样本 | 相对 LLM | attention 占前向 |
|---|---:|---:|---:|---:|---:|
| 8B LLM，4096 token | 67.0 T | — | 201 T | 1.0 | 7% |
| FLUX.1-dev，1024² | 74.4 T | 9.7 T | 233 T | 1.16 | 20% |
| Wan2.1-14B，720p 81 帧 | 6.52 P | 0.39 P | 19.9 P | 99 | 72% |
| Qwen3-VL-8B，三张图，全量 | 84.4 T（视觉 17.4 + 语言 67.0） | — | 253 T | 1.26 | 视觉 36%、语言 7% |

Table: 四个算例的单样本 FLOPs（「attention 占前向」只算主干，图里的占比按含冻结编码的训练总量算）

## 五、冻结的位置决定反向走多远

> **冻结的模块在训练的模块之前和之后，反向的代价有什么不同？[^q6]**

### 1. 三种情形：训练、冻结在后、冻结在前

冻结一个线性层，就是不要它的 wgrad。dgrad 能不能也省掉，看它**前面还有没有要训练的东西**：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个部件在一步训练里按几倍前向记账
flowchart TB
    Q1{"自己训练吗？"}
    Q2{"前面有训练的部件吗？"}
    T["<b>训练</b><br/>• 前向 + dgrad + wgrad = 3 倍<br/>• 要为反向保存激活"]
    A["<b>冻结在后</b><br/>• 前向 + dgrad = 2 倍；attention 核心仍是 3 倍<br/>• 要为反向保存大部分激活"]
    B["<b>冻结在前</b><br/>• 只有前向 = 1 倍<br/>• 不建反向图，不存激活"]
    Q1 -- "是" --> T
    Q1 -- "否" --> Q2
    Q2 -- "有：梯度要穿过它" --> A
    Q2 -- "没有：梯度到它之前就停了" --> B
    classDef tr fill:#fff3e0,stroke:#b45309
    classDef fa fill:#e3f2fd,stroke:#1565c0
    classDef fb fill:#eceff1,stroke:#607d8b
    class T tr
    class A fa
    class B fb
```

「前面」指离输入更近的一侧：文本编码器在 DiT 前面，语言模型在 merger 后面。

**说明**：

- **attention 核心（$$QK^\top$$ 与 $$PV$$）没有权重**，第四章的四个反向矩阵乘全是 dgrad，只要梯度要穿过这一层就一分不少，所以冻结在后的部件里它仍是 3 倍；
- **冻结在前**的部件，梯度在它后面那个训练的部件那里就停了：PyTorch 的 autograd 只在某个输入需要梯度时才记录运算，部件的参数全部 `requires_grad=False`、输入又是像素这种不需要梯度的数据时，它的前向不建反向图，也不保存任何激活；
- 文生图、文生视频的文本编码器和 VAE 都是冻结在前：只做 1 倍前向，第四章的冻结编码就是这么记的。

### 2. Qwen3-VL 第一阶段只训 merger

VLM 训练的第一阶段通常冻结视觉编码器和语言模型，只训连接两者的投影层，让图像特征先对齐到语言模型的输入空间（算法上的理由见[《VLM 的训练：数据、阶段与评测》](/vlm-training-recipe-data-stages-and-evaluation.html)）。Megatron-Bridge 的 Qwen3-VL-8B 预训练配方就是这样设的：

```python title="megatron/bridge/recipes/qwen_vl/h100/qwen3_vl.py：qwen3_vl_8b_pretrain_4gpu_h100_bf16_mock_config（v0.8.0，节选）"
cfg.model.tensor_model_parallel_size = 4
cfg.model.freeze_language_model = True
cfg.model.freeze_vision_model = True
cfg.model.freeze_vision_projection = False
cfg.model.seq_length = 4096
```

三个开关把对应参数的 `requires_grad` 设成 `False`（源码在[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html#3-qwen3-vl-的-freeze)）。代码里 merger 和 deepstack merger 都挂在 `vision_model` 下面，`freeze_vision_projection = False` 会把它们重新打开。所以第一阶段训练的是 **merger 加 3 个 deepstack merger，4 × 40.1M ≈ 1.6 亿参数**，占全部 8.77B 的 1.8%。

这 1.6 亿参数夹在中间：视觉编码器在它们前面，语言模型在它们后面。

![Qwen3-VL-8B 第一阶段只训 merger 时，各部件在一步里按几倍前向记账、反向走到哪里](/img/in-post/multimodal-training-workload-anatomy-and-cost-ledger-freeze-reach.svg)

**说明**：

1. **视觉编码器冻结在前，只有前向。**三张图 $$3 \times 5.47 = 16.4$$ T（不含 merger），不建反向图。
2. **merger 训练，3 倍。**$$3 \times 0.99 = 3.0$$ T。严格说 merger 的输入来自冻结的视觉编码器，不需要 dgrad，这里按 3 倍记偏高 1 T，不影响结论。
3. **语言模型冻结在后，梯度必须穿过它。**loss 在语言模型的最后一层算出来，要传到第 0 层的输入（merger 的输出在这里加进序列），36 层的 dgrad 一层都不能少；deepstack 的特征加在语言模型前三层，也要等梯度传到那里。线性层 $$2 \times 62.0 = 124$$ T，attention $$3 \times 4.95 = 14.8$$ T，合计 139 T。
4. **合计 158 T，是全量训练 253 T 的 62%。**省掉的是语言模型的 wgrad（62 T）和视觉编码器的反向（33 T），而语言模型的前向与 dgrad 这两份大头都还在。

### 3. 四种冻结组合的账

同一条带三张图的样本，换不同的冻结组合（全部按第 1 节的规则记）：

| 训练的部件 | 视觉编码器 | merger ×4 | 语言模型 | 合计 | 相对全量 |
|---|---:|---:|---:|---:|---:|
| 全部（全量训练） | 3 倍：49.2 T | 3 倍：3.0 T | 3 倍：200.8 T | 253 T | 100% |
| merger + 语言模型（冻结视觉编码器） | 1 倍：16.4 T | 3 倍：3.0 T | 3 倍：200.8 T | 220 T | 87% |
| 只有 merger（第一阶段） | 1 倍：16.4 T | 3 倍：3.0 T | 2 倍（attention 3 倍）：138.8 T | 158 T | 62% |
| 视觉编码器 + merger（冻结语言模型） | 3 倍：49.2 T | 3 倍：3.0 T | 2 倍（attention 3 倍）：138.8 T | 191 T | 76% |

Table: Qwen3-VL-8B 一条带三张 1024² 图的样本在四种冻结组合下的训练 FLOPs

**说明**：

- **冻结在前的模块，冻结能省掉它的三分之二算力**（视觉编码器从 49.2 T 到 16.4 T）；
- **冻结在后的模块，冻结只能省掉它的三分之一**（语言模型从 200.8 T 到 138.8 T），因为前向与 dgrad 都还在；
- 第一阶段可训练的参数只有全量的 1.8%，算量却有 62%：**算量看梯度要穿过多少层，不看有多少参数在更新**。参数少省下的是显存（[第六章](#六字节账每样本字节数与显存)），不是算力。

### 4. 冻结与激活

激活是前向算出、留到反向用的中间结果。冻结的位置同样决定它要不要存：

| 位置 | 建反向图吗 | 激活 |
|---|---|---|
| 训练 | 建 | 全部要存 |
| 冻结在后 | 建 | 只省掉专给 wgrad 用的那几份 |
| 冻结在前 | 不建 | 不存 |

Table: 冻结的位置与激活

冻结在后省得不多。矩阵乘 $$y = xW$$ 的输入 $$x$$ 只在算 $$\partial W$$ 时用到，权重冻结就不用存；但 LayerNorm、激活函数、attention 的反向都要用自己的输入或输出（attention 要 Q、K、V），这些照样要存。所以第一阶段的语言模型，激活比全量训练少一些，但不会少到零。本文按全量估，是上限。autograd 怎样判断一个输入要不要存，见[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html#1-requires_grad-是唯一的开关)。

### 5. 小结

- 一个部件按几倍前向记账：训练 3 倍；冻结在后 2 倍（attention 核心 3 倍）；冻结在前 1 倍。
- VLM 第一阶段只训 1.6 亿参数的 merger，算量仍有全量的 62%，因为语言模型在 merger 之后，反向要穿过整个语言模型。
- 冻结在前的模块不建反向图、不存激活；冻结在后的模块只省 wgrad 和它专用的那几份激活。

## 六、字节账：每样本字节数与显存

> **一个样本从磁盘到主干要搬多少字节，显存又被什么占住？[^q7]**

### 1. 一个样本在每一站的字节数

| 算例 | 磁盘上 | 解码后 | 进主干之前 |
|---|---:|---:|---:|
| 8B LLM，4096 token | 16 KiB（int32 token id） | — | 16 KiB |
| FLUX.1-dev，1024² | 约 256 KiB（JPEG，按每像素 2 bit 估） | 12 MiB（torchtitan 的 fp32 张量；uint8 是 3 MiB） | latent 512 KiB + T5 嵌入 4 MiB |
| Wan2.1-14B，720p 81 帧 | 约 4.8 MiB（视频码流，按 8 Mbps 估） | 214 MiB（uint8 RGB） | latent 9.2 MiB + umT5 嵌入 4 MiB（内存中；盘上约 1.77 MiB） |
| Qwen3-VL-8B，三张 1024² | 约 768 KiB（JPEG，估） | 9 MiB（uint8 RGB）；`pixel_values` 72 MiB（fp32） | `pixel_values` 72 MiB + token id 16 KiB |

Table: 四个算例每个样本在各站的字节数

**说明**：

1. **LLM 的样本从磁盘到 GPU 一直是 16 KiB**；其余三种在解码后都涨了一到两个量级。Wan 的一段视频解码后 214 MiB，是 LLM 样本的一万三千倍。
2. **冻结编码把图像与视频压回来，把文本放大。**FLUX 的 latent 512 KiB、Wan 的 latent 9.2 MiB，而两者进主干的文本嵌入都是 $$[512, 4096]$$ 的 bf16，在内存中 4 MiB。Wan 的离线脚本写盘时只留 226 个位置（有效 token 之后补零），盘上约 1.77 MiB，训练时再补到 512。要不要把这两样预先算好存起来，是[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)的存储账：算好之后，每个图像样本要读的从几百 KiB 变成 4.5 MiB。
3. **Qwen3-VL 的 `pixel_values` 比解码后的图还大 8 倍。**处理器把每个 16×16 的 patch 摊平成 $$3 \times 2 \times 16 \times 16 = 1536$$ 个数（图像在时间维上复制一份，凑成视觉编码器要的 2 帧），以 fp32 存：一张 1024² 的图 $$4096 \times 1536 \times 4$$ 字节 = 24 MiB。

### 2. 显存的参数侧：训练的 16 字节，冻结的 2 字节

- **训练的参数**：每参数 16 字节，即 bf16 参数与梯度各 2、fp32 主参数 4、Adam 的两个矩各 4，推导在[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)的[「混合精度的字节账」](/training-state-anatomy-memory-and-mfu.html#三混合精度的字节账16-与-18)一章；
- **冻结的参数**：只有 bf16 权重，每参数 2 字节，没有梯度和优化器状态。

| 算例 | 训练参数 × 16 | 冻结参数 × 2 |
|---|---:|---:|
| 8B LLM | 122 GiB | 0 |
| FLUX.1-dev | 177 GiB | 9.3 GiB |
| Wan2.1-14B（编码器在卡上时） | 213 GiB | 10.8 GiB |
| Qwen3-VL-8B，全量 | 131 GiB | 0 |
| Qwen3-VL-8B，第一阶段 | 2.4 GiB | 16.0 GiB |

Table: 四个算例参数侧的显存（不切分）

**说明**：

1. **训练状态和 LLM 一样大，解法也一样。**几个主干的训练状态都在 120–215 GiB，一张卡放不下，用 FSDP（Fully Sharded Data Parallel，全分片数据并行）或 Megatron 的分布式优化器分到多卡，照搬 LLM 训练的做法。
2. **冻结参数是新的一项，而且不小。**FLUX 的 T5-XXL 每卡一份就是 9 GiB；8 卡 FSDP 时 DiT 的训练状态每卡约 22 GiB，T5 不分片的话占到它的四成。怎样放它是[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)的主题。
3. **第一阶段的显存账整个翻过来。**训练状态从 131 GiB 降到 2.4 GiB，冻结权重 16 GiB 成了大头；算量却只降了 38%。

> [!NOTE] 16 字节还是 18 字节
> 梯度用 bf16 存是 16 字节，用 fp32 存是 18 字节，由框架的配置决定。本文一律按 16 记；《冻结模块放在哪》算 Qwen3-VL 时按 fp32 梯度记 18 字节，所以全量训练在那里是 147 GiB。

### 3. 显存的激活侧：随 token 数线性增长

激活按每层每 token $$(18 + 4f/d) \cdot d$$ 字节估。这是 bf16、FlashAttention、不切分、不重算时，一层要为反向留下的全部张量：

- $$18d$$ 是和 MLP 中间维无关的部分：两个 LayerNorm 的输入、Q / K / V 投影的输入、Q、K、V、输出投影的输入、MLP 第一个线性层的输入，再加两个 dropout mask；
- $$4f$$ 是 MLP 中间维上的两份：激活函数的输入与输出，各 $$f$$ 个数、每个 2 字节。

逐项的推导在[「激活的字节账」](/training-state-anatomy-memory-and-mfu.html#四激活的字节账sbh34--5ash)一章。全量重算时每层只留输入 $$2 N d$$ 字节，再加反向时展开的一层。

| 算例 | 激活：不重算 | 激活：全量重算 |
|---|---:|---:|
| 8B LLM，4096 token | 20.4 GiB（含 logits 3.5 GiB） | 5.1 GiB |
| FLUX.1-dev，1024² | 25.6 GiB | 2.0 GiB |
| Wan2.1-14B，720p 81 帧 | 415 GiB | 39.2 GiB |
| Qwen3-VL-8B，三张图，全量 | 32.1 GiB | 6.2 GiB |
| Qwen3-VL-8B，三张图，第一阶段 | 不超过 20.4 GiB | 不超过 5.1 GiB |

Table: 四个算例单样本的激活（不切分）

**说明**：

1. **视频的激活一个样本就放不下。**Wan 的 75,600 个 token 不重算要 415 GiB，全量重算也要 39 GiB，加上训练状态，必须把一条序列切到多卡。Megatron-Bridge 的 Wan 14B 配方开 CP（Context Parallel，上下文并行）4，见[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)。
2. **低分辨率图像的激活小，但 batch 大。**torchtitan 默认 256²、每卡 32 个样本：一个样本不重算 4.3 GiB，32 个就是 136 GiB，所以它的默认配置开全量重算（`FullActivationRematConfig`），32 个样本降到约 10 GiB。

> [!NOTE] 这个公式用在本文的模型上是估算
> 公式按标准 Transformer 层推出。Qwen3 的 MLP 是 SwiGLU，中间维上多存两份（K、V 比 Q 窄，省回一点），逐项列出来是每 token $$37d$$ 字节，比公式的 $$30d$$ 多两成。DiT 的 block 还有 adaLN 调制和 cross-attention，也不完全一样。用它看量级和比例，不用它定显存余量。

### 4. 小结

- 每样本字节数：LLM 16 KiB；图像解码后 MiB 级；视频解码后 214 MiB；文本嵌入 4 MiB，常常比图像 latent 还大。
- 显存比 LLM 多两项：冻结参数（每参数 2 字节）和视觉 / 视频 token 带来的激活；冻结让训练状态大幅变小，算量却降得不多（第一阶段还有 62%）。

## 七、秒的账：每样本时间与数据段的供给速率

> **每个样本在 H100 上算多久？数据段每秒要供给多少样本？[^q8]**

### 1. 每样本时间

$$
t_\text{sample} = \sum_\text{部件} \frac{\text{FLOPs}_\text{部件}}{\text{峰值} \times \eta_\text{部件}}
$$

主干与文本编码器的 $$\eta$$ 取 0.4，VAE 编码器取 0.2（卷积在小通道、高分辨率的层上效率低，这是假设，不是实测）。

| 算例 | 主干 | 冻结编码 | 一个样本 | 每卡每秒的样本数 |
|---|---:|---:|---:|---:|
| 8B LLM，4096 token | 0.51 s | — | 0.51 s | 1.97 |
| FLUX.1-dev，1024² | 0.56 s | 0.037 s（T5 12 ms、VAE 25 ms） | 0.60 s | 1.66 |
| FLUX.1-dev，256²，不重算 | 0.078 s | 0.014 s（T5 12 ms、VAE 1.4 ms） | 0.092 s | 10.9 |
| FLUX.1-dev，256²，全量重算（torchtitan 默认配方） | 0.104 s | 0.014 s | 0.118 s | 8.5 |
| Wan2.1-14B，720p 81 帧 | 49.5 s | 1.9 s（几乎都是 VAE） | 51.4 s | 0.019 |
| Qwen3-VL-8B，三张图，全量 | 0.64 s | — | 0.64 s | 1.56 |
| Qwen3-VL-8B，三张图，第一阶段 | 0.36 s | 0.04 s（视觉编码器） | 0.40 s | 2.50 |

Table: 单样本时间与每卡每秒要处理的样本数（MFU 0.4，除注明的一行外不计激活重算）

### 2. 冻结编码在时间里占多少

冻结编码的算力在 FLUX 1024² 时不到 5%；到了 torchtitan 默认的 256²，按配方实际开的全量激活重算（主干 4 倍前向，每卡 32 个样本一步约 3.78 s），编码约占一步时间的 12%（0.44 s）：**分辨率降下来，主干变小，文本编码不变**。torchtitan 默认的 256² 只有 256 个图像 token，却配了 512 个文本 token；T5 每个样本都是 4.84 T，到了 256² 它是主干前向（10.3 T）的一半。Wan 的冻结编码按算力只占 1.9%，但它的 1.9 s 里几乎全是 3D VAE——要在线做的话，每卡每个样本要多花将近 2 秒，这是 Megatron-Bridge 的 Wan 配方选择离线预先算好的原因之一。

### 3. 数据段每秒要供给多少样本

数据段在 CPU 上做，和 GPU 的计算重叠，不在 GPU 的时间里；它的要求是**跟得上**：每卡每秒要供给 $$1 / t_\text{sample}$$ 个样本。需要的数据加载进程数是：

$$
\text{进程数} \ge \frac{\text{每卡每秒的样本数} \times \text{每卡数} \times t_\text{decode}}{\text{每个进程的并行度}}
$$

$$t_\text{decode}$$ 是一个样本的解码、缩放、裁剪时间，取决于原图大小、解码库与 CPU，要在自己的机器上量（[第九章](#九账本脚本multimodal_training_ledgerpy)的练习）。上表最后一列给出了要求的一半：

- **样本越便宜，数据段越紧**：FLUX 256² 按 torchtitan 的默认配方每卡每秒 8.5 个样本，一台 8 卡机每秒要解码、缩放 68 张原图；LLM 每卡每秒 2 个样本，读的是现成的整数；
- **视频反过来**：Wan 一个样本 51 秒（主干 49.5 秒加 3D VAE 编码），每卡每秒只要 0.019 个样本、4.2 MiB 解码后的帧，数据段的压力在单个样本的解码量（214 MiB）和磁盘上的大文件，而不在速率上。

数据段跟不上时，所有卡同时等数据，GPU 利用率周期性掉底——[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)与[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)从这里接着讲。

### 4. 小结

- 单样本时间：LLM、FLUX 1024²、VLM 都在 0.5–0.6 s，Wan 约 51 s（含 3D VAE 编码，主干 49.5 s）。
- 冻结编码的占比随主干变小而变大：FLUX 1024² 算力不到 5%，256² 按配方的全量激活重算约占一步时间的 12%。
- 数据段的要求是每卡每秒 $$1 / t_\text{sample}$$ 个样本：低分辨率图像最紧，视频最松。

## 八、放大与对照

> **换分辨率、换时长、换图像数，账上哪一项变得最快？[^q9]**

账上有三个随样本变的乘数。前两个在扩散模型里，第三个在 VLM 里。

### 1. 分辨率

| FLUX.1-dev | $$N$$ | 主干前向 | attention 占比 | 训练一个样本 | 单样本时间 |
|---|---:|---:|---:|---:|---:|
| 256² | 768 | 10.3 T | 4% | 31.0 T | 0.09 s |
| 512² | 1,536 | 21.5 T | 8% | 64.4 T | 0.18 s |
| 1024² | 4,608 | 74.4 T | 20% | 223 T | 0.60 s |
| 2048² | 16,896 | 418 T | 48% | 1.25 P | 3.3 s |

Table: FLUX.1-dev 训练一个样本在不同分辨率下的账（单样本时间含冻结编码，不计激活重算）

分辨率翻倍，图像 token 翻 4 倍，attention 项翻 16 倍。从 1024² 到 2048²，训练一个样本贵了 5.6 倍。256² 时序列的三分之二是文本 token。

### 2. 帧数

| Wan2.1-14B 720p | latent 帧 | $$N$$ | 主干前向 | attention 占比 | 训练一个样本 | 单样本时间 | 激活（全量重算） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17 帧 | 5 | 18,000 | 0.70 P | 39% | 2.11 P | 5.3 s | 9.3 GiB |
| 49 帧 | 13 | 46,800 | 2.93 P | 62% | 8.80 P | 22 s | 24 GiB |
| 81 帧 | 21 | 75,600 | 6.52 P | 72% | 19.6 P | 49.5 s | 39 GiB |
| 121 帧 | 31 | 111,600 | 12.9 P | 79% | 38.8 P | 98 s | 58 GiB |

Table: Wan2.1-14B 训练一个样本在不同帧数下的账（单样本时间只算主干）

帧数从 17 到 121（7 倍），训练一个样本贵了 18 倍。**视频时长是二次方的成本**；同一个 batch 里混着 17 帧和 81 帧的样本，两者的算量差 9 倍——分桶的必要性在这里（[《变长样本》](/variable-length-samples-bucketing-and-packing.html)）。

### 3. 图像数

| Qwen3-VL-8B，4096 token | 全量训练 | 视觉部分占比 | 第一阶段 |
|---|---:|---:|---:|
| 纯文本 | 201 T | 0 | — |
| 一张 1024² | 218 T | 8% | 145 T |
| 两张 1024² | 236 T | 15% | 152 T |
| 三张 1024² | 253 T | 21% | 158 T |

Table: Qwen3-VL-8B 一条 4096-token 样本在不同图像数下的训练 FLOPs

第一阶段的数据是图文对，没有纯文本样本，那一格不填。图像数对 VLM 的放大没有分辨率、帧数那么剧烈，但它不体现在 token 数上：四行的序列长度都是 4096，打包器看不出它们的区别。

### 4. 与 LLM 训练的对照

| 项 | 8B LLM，4096 token | FLUX.1-dev，1024² | Wan2.1-14B，720p 81 帧 | Qwen3-VL-8B，三张图 |
|---|---|---|---|---|
| 训练一个样本的 FLOPs | 201 T | 233 T（主干 223 T） | 19.9 P（主干 19.6 P） | 全量 253 T<br/>第一阶段 158 T |
| 相对 LLM | 1 | 1.16 | 99 | 1.26 / 0.79 |
| 不训练、只前向的部分 | 无 | T5、CLIP、VAE 编码器，占算量 4.2% | umT5、3D VAE 编码器，占 1.9%（离线做） | 第一阶段：视觉编码器 |
| 冻结在后、要反向穿过的部分 | 无 | 无 | 无 | 第一阶段：整个语言模型 |
| 每样本磁盘字节 | 16 KiB | 约 256 KiB | 约 4.8 MiB | 约 768 KiB |
| 解码后 | 16 KiB | 12 MiB（fp32） | 214 MiB | 9 MiB；`pixel_values` 72 MiB |
| attention 占前向 | 7% | 20% | 72% | 语言 7%、视觉 36% |
| 激活（单样本，不重算） | 20 GiB | 26 GiB | 415 GiB | 32 GiB |
| 单样本时间（MFU 0.4） | 0.51 s | 0.60 s | 51 s | 0.64 s / 0.40 s |
| 同一 batch 里样本算量 | 打包后相同 | 同分辨率相同 | 随帧数二次增长 | 随图像数变，0–21% |

Table: 四种样本的训练账对照

**说明**：

1. **算量与 LLM 同级的，系统上差在算量之外。**FLUX 与 VLM 的单样本 FLOPs 只比 LLM 多 16% 和 26%，差别在数据要解码（第六章）、冻结编码器占显存（第六章）、VLM 样本的算量随图像数变（本章第 3 节）。
2. **视频在每一本账上都高两个量级**：FLOPs 99 倍、解码后字节一万三千倍、激活 20 倍，attention 成了主项。
3. **冻结让参数账和算力账分开**：第一阶段的 VLM 只更新 1.8% 的参数，算量是全量的 62%。

### 5. 每一项由哪一篇处理

| 账上的哪一项 | 问题 | 在哪一篇处理 |
|---|---|---|
| 数据段：解码后的字节、供给速率 | CPU 跟不上，GPU 就空等 | [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html) |
| $$N$$ 与图像数随样本变 | 各卡算量不同，快的等慢的 | [《变长样本》](/variable-length-samples-bucketing-and-packing.html) |
| 冻结参数 × 2 字节、1 倍前向 | 占显存、占时间，却不更新 | [《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html) |
| 主干的训练状态与激活 | 编码器让流水线不均；视频一个样本就放不下 | [《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html) |
| 时间步、CFG 置空、EMA | FLOPs 不变，但多出随机量和一份权重 | [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html) |
| 采样验证 | 一次验证就是很多次推理 | [《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html) |
| 整张账 | 从模型和数据推出一份配置 | [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html) |

Table: 账上的每一项由后面哪一篇处理

### 6. 小结

- 分辨率与帧数进 $$N$$，attention 按 $$N^2$$ 涨；图像数不进语言模型的 token 数，只加在视觉编码器上。
- 图像与 VLM 的单样本算量和 LLM 同级，系统上差在数据、冻结编码器和样本不均；视频在每一本账上都高一到四个量级。

## 九、账本脚本：`multimodal_training_ledger.py`

本文的公式都写在一个脚本里，只用 Python 标准库，在 `ai-learning-labs` 的 `multimodal-training-infra/multimodal_training_ledger.py`：

```bash title="multimodal_training_ledger.py 的几种用法"
# 四个算例
python multimodal_training_ledger.py
# torchtitan 默认配方的口径：256²、全量重算
python multimodal_training_ledger.py --model flux --res 256 --recompute
# 换帧数；只训 merger；两个 VAE 编码器逐级的 FLOPs
python multimodal_training_ledger.py --model wan --frames 49
python multimodal_training_ledger.py --model vlm --images 3 --train merger
python multimodal_training_ledger.py --vae
```

核心是下面三个函数。第一个是第四章的前向公式：

```python title="Tower.fwd：一个 Transformer 部件的一次前向"
def fwd(self, n_tok, n_seq=1):
    """一次前向：线性项 2·P_tok·N + attention 项 4·L·n²·d（每条序列）。"""
    n = n_tok / n_seq
    attn = 4 * self.layers * n * n * self.d * n_seq
    if self.causal:
        attn /= 2
    return 2 * self.p_tok * n_tok, attn
```

后两个是第五章的规则：先判断一个部件按几倍记，再沿前向的顺序把整条链走一遍，记住前面有没有训练的部件：

```python title="passes 与 chain：冻结的位置决定记几倍"
def passes(trained, upstream_trained):
    """返回 (线性层倍数, attention 核心倍数)，以一次前向为 1。

    训练的部件：前向 + dgrad + wgrad = 3；attention 核心前向 1、反向 2。
    冻结、但前面有训练的部件：梯度要穿过它，前向 + dgrad = 2；attention 仍是 3。
    冻结、前面没有训练的部件：只做前向 = 1，也不必为反向保留激活。
    """
    if trained:
        return 3, 3
    if upstream_trained:
        return 2, 3
    return 1, 1


def chain(parts, recompute=False):
    """parts 按前向顺序排列；返回每个部件的训练 FLOPs。全量重算时，要反向的部件多做一次前向。"""
    out, upstream = [], False
    for p in parts:
        k_lin, k_attn = passes(p.trained, upstream)
        if recompute and (p.trained or upstream):
            k_lin, k_attn = k_lin + 1, k_attn + 1
        out.append((p, k_lin * p.lin + k_attn * p.attn, (k_lin, k_attn)))
        upstream = upstream or p.trained
    return out
```

FLUX 1024² 的输出：

```text title="python multimodal_training_ledger.py --model flux 的输出"
=== FLUX.1-dev，1024² 图，512 个文本 token
[1] 三段的 FLOPs（以一次前向为 1 的倍数：线性项, attention 项）
  T5-XXL 编码    冻结 ×(1, 1)    4.84 TFLOPs  占   2.1%
  CLIP 编码      冻结 ×(1, 1)   13.30 GFLOPs  占   0.0%
  VAE 编码       冻结 ×(1, 1)    4.88 TFLOPs  占   2.1%
  DiT          训练 ×(3, 3)  223.09 TFLOPs  占  95.8%
  合计                     232.83 TFLOPs  = LLM 样本的 1.16 倍
[2] 每样本字节数（数据段）
  原始（JPEG，估）               256.00 KiB
  解码裁剪后（fp32 张量）            12.00 MiB
  VAE latent（bf16）         512.00 KiB
  T5 文本嵌入（bf16）              4.00 MiB
[3] 显存（单样本、不切分）
  训练参数 ×16 字节    177.32 GiB  （bf16 参数与梯度、fp32 主参数与 Adam）
  冻结参数 ×2 字节       9.25 GiB
  激活，不重算          25.55 GiB
  激活，全量重算         1.95 GiB
  不切分、不重算时要 2.8 张 80 GB 卡的显存
[4] 秒（主干 MFU 0.4）
  一个样本     0.60 s，每卡每秒要供给   1.66 个样本
  数据段读入 原始（JPEG，估）               426.04 KiB/s
  数据段读入 解码裁剪后（fp32 张量）            19.97 MiB/s
  数据段读入 VAE latent（bf16）         852.08 KiB/s
  数据段读入 T5 文本嵌入（bf16）              6.66 MiB/s
```

可以试这几件事：

1. 用 `--model flux --res 256 --recompute` 与 `--res 1024` 各跑一次，比较冻结编码的占比，再把 `flux_sample` 里的 `txt=512` 改成 256，看 256² 时冻结编码的占比降到多少。
2. 用 `--model vlm --train merger`、`--train merger,llm`、默认的全量各跑一次，对照第五章的表；再试 `--train vit,merger`，看冻结语言模型能省多少。
3. 用 `--model wan --frames 17` 到 `--frames 121`，记下激活（全量重算）一行，算一下每帧数要几张卡的上下文并行才能把激活压到 20 GiB 以内。
4. 在自己的机器上量 $$t_\text{decode}$$：用 Pillow 打开一批 JPEG，缩放、裁剪成 256²，记下单张的平均耗时，代入[第七章](#七秒的账每样本时间与数据段的供给速率)的公式，算出 8 卡训练 FLUX 256² 需要几个数据加载进程。
5. 把 `PEAK` 换成你手上的卡的 BF16 稠密峰值，把 `--mfu` 换成你实测的值，重算第八章的对照表。

## 十、本文小结

### 1. 要点回顾

| 项 | 规则 | 数字 |
|---|---|---|
| 一步训练的十个环节 | 比 LLM 多冻结编码、加噪、EMA、采样验证 | 三个框架是同一行加噪公式 |
| 一步训练的三段 | 数据（CPU 解码、缩放、裁剪）+ 冻结编码（只前向）+ 主干（前向加反向） | LLM 只有第三段 |
| 扩散训练的一个样本 | 随机一个时间步、一次前向、一次反向 | FLUX 训练一个样本是推理一次生成的 1/9，Wan 1/33 |
| FLOP 账 | 训练的部件 3 倍前向；前向 = $$2 P_\text{tok} N + 4 L N^2 d$$ | LLM 201 T；FLUX 1024² 223 T；Wan 81 帧 19.6 P；Qwen3-VL 三张图 253 T |
| 冻结编码 | 冻结在前，1 倍前向 | FLUX 1024² 算力占 4.2%（不到 5%），256² 按配方的全量重算占一步时间的 12%；Wan 算力占 1.9% |
| 冻结的位置 | 训练 3 倍；冻结在后 2 倍（attention 3 倍）；冻结在前 1 倍、不存激活 | Qwen3-VL 第一阶段训 1.8% 的参数，算量 62% |
| 每样本字节数 | 解码后涨一到两个量级；文本嵌入 4 MiB | 16 KiB、12 MiB、214 MiB、72 MiB |
| 显存 | 训练参数 16 字节、冻结参数 2 字节、激活随 token 数线性 | Wan 一个样本激活 415 GiB，全量重算 39 GiB |
| 秒 | FLOPs / (峰值 × MFU) | 0.5–0.6 s；Wan 51 s |
| 数据段 | 每卡每秒供给 $$1 / t_\text{sample}$$ 个样本 | FLUX 256²（默认配方）每卡 8.5 个 |
| 放大器 | 分辨率、帧数进 $$N^2$$；图像数不进 token 数 | 2048² 是 1024² 的 5.6 倍；121 帧是 17 帧的 18 倍 |

Table: 多模态训练负载的规则与数字小结

### 2. 公式速查

$$
\begin{aligned}
\text{FLOPs}_\text{fwd} &= 2 P_\text{tok} N + 4 L N^2 d \quad (\text{因果 attention 第二项减半}) \\
\text{FLOPs}_\text{部件} &= k_\text{lin} \cdot 2 P_\text{tok} N + k_\text{attn} \cdot 4 L N^2 d, \quad (k_\text{lin}, k_\text{attn}) = \begin{cases} (3, 3) & \text{训练} \\ (2, 3) & \text{冻结在后} \\ (1, 1) & \text{冻结在前} \end{cases} \\
\text{显存} &= 16\, P_\text{训练} + 2\, P_\text{冻结} + \sum_\text{非冻结在前} (18 + 4f/d)\, N d L \\
t_\text{sample} &= \sum_\text{部件} \frac{\text{FLOPs}_\text{部件}}{\text{峰值} \cdot \eta}
\end{aligned}
$$

## 十一、自测

1. torchtitan 默认用 256² 训练 FLUX.1-dev、T5 文本 512 个 token，配方开全量激活重算。一个样本的主干训练 FLOPs 是多少？冻结编码占一步时间的几成（主干与 T5 的 MFU 取 0.4，VAE 取 0.2）？为什么比 1024² 时高得多？

   <details markdown="1">
   <summary>答案</summary>
   $$N = 256 + 512 = 768$$，主干前向 $$2 \times 6.45\text{B} \times 768 + 4 \times 57 \times 768^2 \times 3072 = 9.9 + 0.4 = 10.3$$ T，训练 31.0 T，全量重算再多一次前向，41.3 T，H100 上 104 ms。T5 仍是 512 个 token、4.84 T，12 ms；VAE 编码 0.27 T，按 MFU 0.2 约 1.4 ms；冻结编码约 14 ms，占一个样本 118 ms 的 12%（每卡 32 个样本，一步 3.78 s 里 0.44 s）。1024² 时编码的算力只占 4.2%：分辨率降下来，主干的算量跟着图像 token 数降，文本编码的算量只看文本长度，不变。详见[第八章](#八放大与对照)。
   </details>

2. FLUX.1-dev 推理一张 1024² 的图走 28 步、无 CFG。训练一个 1024² 样本的 DiT 算量是推理一次生成的几分之一？为什么训练不需要走 28 步？

   <details markdown="1">
   <summary>答案</summary>
   推理 $$28 \times 74.4 = 2.08$$ P，训练 $$3 \times 74.4 = 223$$ T，约 1/9.3。flow matching 的 $$x_t = (1-t)\, x_0 + t\, \epsilon$$ 在任意 $$t$$ 上都能由干净 latent 和噪声直接算出，训练每个样本随机取一个 $$t$$、做一次前向和一次反向即可；不同样本取到不同的 $$t$$，合起来覆盖所有时间步。详见[第三章](#三扩散训练每个样本只走一次去噪网络)。
   </details>

3. Qwen3-VL-8B 一条带两张 1024² 图的 4096-token 样本，在第一阶段（只训 merger）的训练 FLOPs 是多少？各部件按几倍前向记？

   <details markdown="1">
   <summary>答案</summary>
   视觉编码器冻结在前，1 倍：$$2 \times 5.47 = 10.9$$ T；merger 训练，3 倍：$$3 \times 2 \times 0.33 = 2.0$$ T；语言模型冻结在后，线性层 2 倍、attention 3 倍：$$2 \times 62.0 + 3 \times 4.95 = 138.8$$ T。合计约 152 T。详见[第五章](#五冻结的位置决定反向走多远)。
   </details>

4. 一个 VLM 训练任务冻结语言模型、只训视觉编码器和 merger。三张图的样本，语言模型那部分按几倍前向记？这种设置比全量训练省多少算力？

   <details markdown="1">
   <summary>答案</summary>
   语言模型在训练的部件之后，冻结在后：线性层 2 倍、attention 3 倍，138.8 T。视觉编码器 3 倍 49.2 T、merger 3 倍 3.0 T，合计 191 T，是全量 253 T 的 76%，只省约四分之一：语言模型的前向和 dgrad 都省不掉。详见[第五章](#五冻结的位置决定反向走多远)。
   </details>

5. 文本编码器在训练的 DiT 之前，冻结。它要不要为反向保存激活？如果把它换到训练的部件之后（例如一个冻结的奖励模型接在生成网络后面算 loss），又怎样？

   <details markdown="1">
   <summary>答案</summary>
   在前时不要：参数不需要梯度、输入是 token id，autograd 不记录它的运算，不建反向图，激活为零，只有 1 倍前向。接在后面时，梯度要穿过它传回生成网络，它的前向要建图，LayerNorm、激活函数、attention 的输入输出都要存，只省掉专门给 wgrad 用的线性层输入；算量是 2 倍前向，attention 3 倍。详见[第五章](#五冻结的位置决定反向走多远)。
   </details>

6. Wan2.1-14B 训一段 720p 81 帧的视频，不切分时一个样本的激活不重算、全量重算各约多少？为什么即使全量重算也必须用上下文并行？

   <details markdown="1">
   <summary>答案</summary>
   每层每 token $$(18 + 4 \times 13824 / 5120) \times 5120$$ 字节，乘 75,600 个 token、40 层，约 415 GiB；全量重算时每层只留 $$2 \times 75600 \times 5120$$ 字节的输入，40 层 29 GiB，加反向展开的一层 10 GiB，约 39 GiB。再加 213 GiB 训练状态（FSDP 分到 8 卡也要每卡 27 GiB）和 attention 的工作区，一张 80 GB 卡装不下一个样本，要把 75,600 个 token 切到多卡。详见[第六章](#六字节账每样本字节数与显存)。
   </details>

7. 8 卡训练 FLUX 256²，MFU 0.4。整机每秒要供给多少个样本？如果一个数据加载进程处理一张图要 25 ms（解码、缩放、裁剪），至少要几个进程？

   <details markdown="1">
   <summary>答案</summary>
   按 torchtitan 的默认配方（全量重算）单样本 0.118 s，每卡每秒 8.5 个，8 卡 68 个；不重算是 0.092 s、整机 87 个。每个进程每秒处理 40 张，至少 $$68 / 40 = 1.7$$，取 2 个（不重算时 $$87 / 40 \approx 2.2$$，取 3 个），再留出余量。25 ms 是题目给的假设，实际值要在自己的机器上量。详见[第七章](#七秒的账每样本时间与数据段的供给速率)。
   </details>

[^q0]: FLUX.1-dev 1024²：VAE 压 8 倍、2×2 打包，4,096 个图像 token 加 512 个文本 token，$$N = 4608$$。DiT 一次前向 $$2 \times 6.45\text{B} \times 4608 + 4 \times 57 \times 4608^2 \times 3072 = 59.5 + 14.9 = 74.4$$ T，训练是前向加反向共 3 倍，223 T。T5-XXL 编码 512 个 token 4.84 T，VAE 编码器逐层数卷积 4.88 T，CLIP 0.01 T，冻结编码合计 9.7 T，占 4.2%。与 8B LLM 一条 4096-token 序列的 201 T 同一个量级。换成 Wan2.1-14B 720p 81 帧：75,600 个 token，前向 6.52 P，其中 attention 4.68 P（72%），训练 19.6 P，是 LLM 样本的约 100 倍；变了两个量级的是 attention 项（14.9 T → 4.68 P，约 315 倍），线性项只涨 30 倍；H100 上 MFU 0.4 时一个样本的主干约 49.5 s，加上 3D VAE 编码约 51 s。以上按公式估算。详见[第四章](#四flop-账训练是前向的-3-倍)。

[^q1]: Megatron-Bridge 的 Qwen3-VL-8B 预训练配方冻结视觉编码器与语言模型，训练 merger 与 3 个 deepstack merger（约 1.6 亿参数，占 1.8%）。视觉编码器在 merger 之前，冻结在前，只做前向（三张 1024² 图 16.4 T），不建反向图；语言模型在 merger 之后，冻结在后，loss 的梯度必须穿过全部 36 层才能到达 merger，线性层要算 dgrad（2 倍前向，124 T），attention 的反向全是 dgrad（3 倍，14.8 T），只省掉 wgrad。合计约 158 T，全量训练 $$3 \times (17.4 + 67.0) = 253$$ T，前者是后者的 62%。详见[第五章](#五冻结的位置决定反向走多远)。

[^q2]: 多出数据段和冻结编码段。数据段在 CPU 上把 JPEG / 视频解码、缩放、裁剪、分词（LLM 训练读的是离线分好词的整数）；冻结编码段在 GPU 上让不训练的编码器（文本编码器、VAE 编码器、冻结的 ViT）做一次前向，得到文本嵌入与 latent。torchtitan 的 FLUX 每步现算这两段，Megatron-Bridge 的 Wan 配方把它们离线做完、训练时只读。详见[第二章](#二一个训练步的十个环节)。

[^q3]: torchtitan 写在模型类的 `FluxModel.preprocess_inputs` 里，编码也在这里每步现算；Megatron-Bridge 写在传给训练循环的 step 函数里（`FlowMatchingPipeline.step`），FLUX 与 Wan 的编码在训练前离线做完；diffusers 写在训练脚本的 `for` 循环里。三家的公式相同：$$x_t = (1-\sigma)\,x_0 + \sigma\,\epsilon$$，目标 $$\epsilon - x_0$$，MSE；不同的是 $$\sigma$$ 的分布。详见[第二章](#二一个训练步的十个环节)。

[^q4]: flow matching 的带噪 latent $$x_t = (1-t)\, x_0 + t\, \epsilon$$ 在任意时间步都能由干净 latent 和噪声直接算出，训练每个样本随机取一个 $$t$$，加噪、前向一次、与目标 $$\epsilon - x_0$$ 算 MSE、反向一次，不需要像推理那样从纯噪声一步步走。训练一个样本是 3 次前向，推理一次生成是 $$T \times g$$ 次：FLUX 1024² 223 T 对 2.08 P（1/9），Wan 19.6 P 对 652 P（1/33）。时间步只改输入数值，不改算量。详见[第三章](#三扩散训练每个样本只走一次去噪网络)。

[^q5]: 线性层前向一个矩阵乘，反向两个：dgrad $$\partial x = \partial y\, W^\top$$ 与 wgrad $$\partial W = x^\top \partial y$$，三个一样大。attention 前向两个矩阵乘（$$QK^\top$$、$$PV$$），反向对 $$Q$$、$$K$$、$$P$$、$$V$$ 各一个，共四个，合起来也是 3 倍。四个算例含冻结编码的单样本算量：8B LLM 201 T，FLUX 1024² 233 T，Wan 720p 81 帧 19.9 P，Qwen3-VL-8B 三张图 253 T。详见[第四章](#四flop-账训练是前向的-3-倍)。

[^q6]: 冻结在前（文本编码器、VAE、第一阶段的视觉编码器）：梯度在后面训练的部件那里就停了，它只做 1 倍前向，参数和输入都不需要梯度时 autograd 不建反向图、不存激活。冻结在后（第一阶段的语言模型）：梯度要穿过它，线性层要算 dgrad（共 2 倍前向），attention 的反向全是 dgrad（共 3 倍），只省掉 wgrad；大部分激活也要存，只省掉线性层专给 wgrad 用的输入。所以冻结在前能省掉三分之二，冻结在后只能省三分之一。详见[第五章](#五冻结的位置决定反向走多远)。

[^q7]: 字节：LLM 一条 4096-token 序列从磁盘到 GPU 都是 16 KiB；FLUX 1024² 的 JPEG 几百 KiB，解码裁剪后 12 MiB（fp32），进主干前是 512 KiB 的 latent 加 4 MiB 的 T5 嵌入；Wan 720p 81 帧解码后 214 MiB，latent 9.2 MiB；Qwen3-VL 三张图的 `pixel_values` 72 MiB。显存：训练的参数每个 16 字节（主干 120–215 GiB，靠 FSDP 分片，与 LLM 相同），冻结的参数每个 2 字节（FLUX 的 T5 约 9 GiB），激活随 token 数线性（Wan 一个样本不重算 415 GiB、全量重算 39 GiB）。详见[第六章](#六字节账每样本字节数与显存)。

[^q8]: MFU 0.4 时：8B LLM 0.51 s，FLUX 1024² 0.60 s（冻结编码 37 ms），Qwen3-VL 三张图全量 0.64 s、第一阶段 0.40 s，Wan 720p 81 帧 51 s（3D VAE 编码约 1.9 s）。数据段每卡每秒要供给 $$1 / t_\text{sample}$$ 个样本：LLM 约 2 个，FLUX 1024² 1.7 个，FLUX 256²（torchtitan 默认配方，全量重算）8.5 个，Wan 0.019 个；数据加载进程数 ≥ 样本速率 × 单样本解码时间。详见[第七章](#七秒的账每样本时间与数据段的供给速率)。

[^q9]: attention 项，它按 $$N^2$$ 涨。FLUX 从 1024² 到 2048²，图像 token 变 4 倍，训练一个样本贵 5.6 倍；Wan 从 17 帧到 121 帧（7 倍），贵 18 倍。图像数的影响小得多：4096-token 的 Qwen3-VL 样本从纯文本到三张图，201 T 变 253 T，但序列长度不变，按 token 数打包时看不出来。详见[第八章](#八放大与对照)。
