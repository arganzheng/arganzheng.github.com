---
layout: post
series: multimodal-training-infra
title: "多模态与生成模型训练（06）：扩散训练目标对系统的影响——时间步、CFG 置空与 EMA"
subtitle: "Diffusion Training Objectives and Their System Costs: Timesteps, Caption Dropout and EMA"
date: 2026-08-29
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：torchtitan v0.3.0 → v0.5.0，Megatron-Bridge v0.7.1 → v0.8.0，diffusers v0.40.0 → v0.44.0。结论变了两处：torchtitan 有了内置的 EMA（`optim.ema`，默认关），见第七章；torchtitan 打开 CP 时，同一个样本的各个 CP rank 会抽到不同的时间步与噪声，见第二章。

LLM（Large Language Model，大语言模型）训练的 loss 是下一个 token 的交叉熵：一个 batch 定了，loss 就定了，同一批数据算两遍得到同一个数；模型只有一份正在训练的权重，加上优化器状态。扩散模型训练的一步，前向加反向的结构与 LLM 相同（[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)第三章：一个样本只走一次去噪网络），但在这之外多了三样东西：

1. **时间步与噪声**：每个样本在 GPU 上再抽一个时间步 $$t$$ 和一份与 latent 同形状的噪声，loss 本身成了随机量；
2. **CFG 置空**：为了推理时能做 [CFG](# "tip: Classifier-Free Guidance，无分类器引导：推理每步多算一次无条件（或负向提示词）的前向，按强度把两个预测合成。")，训练时按一定概率把文本条件换掉；
3. **EMA 权重**：训练的权重之外再维护一份 [EMA](# "tip: Exponential Moving Average，指数滑动平均：每步把当前权重按小比例混进一份影子权重，评测与发布用这份影子。")（Exponential Moving Average，指数滑动平均）权重，评测和发布用它。

三样都不改 FLOP 账，却各有系统代价。贯穿全篇的例子沿用[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)：torchtitan v0.5.0 的 `flux_dev` 默认配置，8 张 H100 用 [FSDP](# "tip: Fully Sharded Data Parallel，完全分片数据并行：参数、梯度、优化器状态都按卡切开，用到某层时再 all-gather 收齐。")（分片度 8）训 FLUX.1-dev 的 11.9B [DiT](# "tip: Diffusion Transformer，用 Transformer 做去噪网络的扩散模型主干。")，图像 256²，每卡每步 32 个样本（全局 256 个），训练 30,000 步，一步约 3.78 s。本文的核心问题是：

> **时间步取均匀还是 logit-normal、要不要 shift 与 loss 加权，在系统上改变什么，一步里又有几个独立的时间步？[^q0] CFG 置空在三个框架里各在哪决定、换成什么，系统上要准备什么？[^q1] 给 12B 的 DiT 加 EMA，8 卡 FSDP 下每卡多占多少显存、每步多花多少时间？EMA 权重该放卡上、放 CPU，还是只在保存 checkpoint 时算？[^q2] 混合精度下，flow matching 一步里的时间步、加噪、目标与 loss 各是什么精度，哪里会丢精度？[^q3]**

> **扩散训练的三样附加项都不改 FLOP 账：时间步采样改的是 loss 的方差，也就改了一步该有多少个独立样本；CFG 置空改的是数据管线要准备什么；EMA 多一份 fp32 权重，代价按字节记——显存、每步一次逐元素更新的带宽、checkpoint 的大小。**

## 一、总览

本文按**这三样东西在一步训练里出现的先后**组织：先抽时间步与噪声（第二到四章），再决定文本条件是否置空（第五章），前向反向之后优化器更新，EMA 跟在优化器后面（第六、七章）；loss 的数值问题横跨整步，放在第八章；第九章把三个框架放进一张表并给出账本脚本。时间步占三章，是因为它同时牵涉分布、随机数在各卡上的安排和 batch 大小三件事；EMA 占两章，一章算账，一章讲放法与 checkpoint。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：一步训练里时间步、置空、EMA 依次出现，各记一笔系统账
flowchart TB
    subgraph TS["时间步与噪声（第二至四章）"]
        direction TB
        C2["<b>一步多出的随机量（第二章）</b><br/>• 时间步 t、噪声 ε、置空，各在哪抽、什么形状<br/>• 同一样本的卡要相同，不同样本的卡要不同"]
        C3["<b>时间步的取法（第三章）</b><br/>• 均匀、logit-normal、mode<br/>• shift：σ = s·u / (1 + (s − 1)·u)"]
        C4["<b>时间步的系统代价（第四章）</b><br/>• 一步有几个独立的 t<br/>• loss 加权与有效样本数"]
        C2 -- "t 从什么分布里抽" --> C3
        C3 -- "分布与个数决定 loss 方差" --> C4
    end
    C5["<b>CFG 置空（第五章）</b><br/>• 数据侧逐样本、训练步里整批、不置空<br/>• 空文本嵌入与全零张量"]
    subgraph EMA["EMA（第六、七章）"]
        direction TB
        C6["<b>EMA 的账（第六章）</b><br/>• 11.9B × 4 字节 = 44.3 GiB<br/>• 每卡每步 5–14 ms（分片时）"]
        C7["<b>EMA 放在哪（第七章）</b><br/>• 卡上分片、CPU、降频<br/>• torchtitan 的 optim.ema<br/>• checkpoint 多三分之一"]
        C6 -- "显存与带宽怎样摆" --> C7
    end
    C8["<b>混合精度下的数值（第八章）</b><br/>• 时间步进模型前变成 bf16<br/>• loss 一律升到 fp32"]
    C9["<b>实现对照与练习（第九章）</b><br/>• 三个框架一张表<br/>• diffusion_objective_ledger.py"]
    C4 -- "条件这一侧的随机量" --> C5
    C5 -- "前向反向、优化器之后" --> C6
    C7 -- "整步的精度" --> C8
    C8 -- "三个框架各怎样做" --> C9
    classDef rnd fill:#fff3e0,stroke:#b45309;
    classDef cond fill:#f3e5f5,stroke:#7b1fa2;
    classDef ema fill:#e3f2fd,stroke:#1565c0;
    classDef num fill:#e8f5e9,stroke:#2e7d32;
    classDef cmp fill:#f5f5f5,stroke:#616161;
    class C2,C3,C4 rnd;
    class C5 cond;
    class C6,C7 ema;
    class C8 num;
    class C9 cmp;
```

**说明**：

- **一步多出的随机量**：一步里多抽的时间步、噪声与置空，以及它们在各卡上该怎样安排（[第二章](#二一步训练多出的随机量时间步噪声与置空)）。
- **时间步的取法**：均匀、logit-normal、mode 与 shift 几种分布的比较（[第三章](#三时间步的取法均匀logit-normalmode-与-shift)）。
- **时间步的系统代价**：把分布、抽取个数和 loss 加权换算成有效样本数（[第四章](#四时间步采样的系统代价loss-方差加权与-batch)）。
- **CFG 置空**：条件这一侧，置空在哪决定、换成什么、多花什么（[第五章](#五cfg-置空在哪决定换成什么)）。
- **EMA 的账**：EMA 的显存与每步更新的带宽（[第六章](#六ema-的账显存与每步更新)）。
- **EMA 放在哪**：几种放法、torchtitan 内置的实现和 checkpoint（[第七章](#七ema-放在哪卡上cpu降频与-checkpoint)）。
- **混合精度下的数值**：逐个张量看时间步与 loss 的精度（[第八章](#八混合精度下的数值时间步与-loss-的精度)）。
- **实现对照与练习**：三个框架一张表与账本脚本（[第九章](#九实现对照与练习)）。

和 LLM 训练放在一起看，三样东西各落在账上的哪一栏：

| 附加项 | LLM 训练里 | 扩散训练里 | 改 FLOP 账吗 | 系统账记在哪 |
|---|---|---|---|---|
| 时间步与噪声 | 没有：loss 由 batch 决定 | 每样本一个 $$t$$、一份噪声 | 不改 | loss 方差 → 一步要多少独立样本；各卡随机数的安排 |
| CFG 置空 | 没有 | 按概率把文本换成空文本或全零 | 不改（被置空的样本照样一次前向） | 数据管线要准备空文本的嵌入；预先算好时多存一份 |
| EMA 权重 | 一般不用 | 评测、发布用 EMA 权重 | 不改 | 每参数多 4 字节显存、每步一次逐元素更新、checkpoint 多一份 |

Table: 扩散训练的三样附加项与 LLM 训练的对照

### 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一步多出的随机量 | LLM 的 loss 由 batch 决定<br/>时间步、噪声、置空的形状与精度<br/>随机数在各并行维度上的安排 |
| 三 | 时间步的取法 | torchtitan 的均匀采样<br/>diffusers 的 logit-normal 与 mode<br/>Megatron-Bridge 的 shift 与混入均匀<br/>六种取法的 σ 分布 |
| 四 | 时间步的系统代价 | loss 的两层随机<br/>每步有几个独立的时间步<br/>loss 加权与有效样本数<br/>batch 该多大 |
| 五 | CFG 置空 | 训练为什么要置空<br/>三个框架的四种做法<br/>各自的系统影响 |
| 六 | EMA 的账 | EMA 的公式与衰减调度<br/>`EMAModel` 的实现<br/>FSDP 下每卡的状态<br/>每步更新的带宽账 |
| 七 | EMA 放在哪 | 卡上分片、放 CPU、降频<br/>为什么不能只在保存时算<br/>torchtitan 的 `optim.ema`<br/>checkpoint 与恢复 |
| 八 | 混合精度下的数值 | 一步里每个张量的精度<br/>时间步进模型前变成 bf16<br/>loss 用 fp32 算<br/>加权与检查的开销 |
| 九 | 实现对照与练习 | 三个框架的对照表<br/>`diffusion_objective_ledger.py`<br/>实践建议 |
| 十 | 本文小结 | |
| 十一 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、一步训练多出的随机量：时间步、噪声与置空

> **扩散训练的一步在 GPU 上多抽哪些随机数？一个样本被切到几张卡上时，这几张卡该抽到相同还是不同的值？[^q4]**

### 1. LLM 的 loss 只由 batch 决定

LLM 预训练的一步：数据加载器给出一批 token，模型前向算出每个位置的 logits，与下一个 token 算交叉熵，反向，优化器更新。这里没有在训练步里抽的随机数（预训练通常关掉 dropout）。Megatron 给同一流水线段的所有 rank 设同一个 CUDA 随机种子，对 LLM 毫无影响，因为没有东西用到它。

### 2. 扩散训练一步抽三样随机量

torchtitan 训 FLUX 的一步分在两处：模型自己的 `preprocess_inputs` 编码、加噪，通用的训练引擎做前向、loss 和反向。前一处在冻结编码（[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)第二章）之后有这几行：

```python title="torchtitan/models/flux/model.py：FluxModel.preprocess_inputs 的加噪（v0.5.0，节选）"
with torch.no_grad(), torch.device(image_encodings.device):
    # !ref noise
    noise = torch.randn_like(image_encodings)
    # !ref rand
    timesteps = torch.rand((batch_size,))
    sigmas = timesteps.view(-1, 1, 1, 1)
    # !ref mixlat
    latents = (1 - sigmas) * image_encodings + sigmas * noise
    latents = pack_latents(latents)
    # !ref tgt
    target = pack_latents(noise - image_encodings)

return (
    latents,
    target,
    {
        "img_ids": latent_pos_enc,
        "txt": t5_encodings,
        "txt_ids": text_pos_enc,
        "y": clip_encodings,
        # !ref tin
        "timesteps": timesteps,
        "loss_target": target,
    },
    {},
)
```

返回的四项依次是模型输入、标签、模型的其余参数、loss 的其余参数。引擎拿到以后与训练 LLM 走同一段代码：

```python title="torchtitan/training_engine.py：_non_pp_forward_backward_microbatch（v0.5.0，节选）"
pred = self.model_parts[0](inputs, **model_kwargs)
# !ref lossfn
loss, self.loss_metrics = self.loss_fn(pred, labels, **loss_kwargs)
del pred
loss.backward()
```

两段节选删掉了位置编码的构造、上下文并行的切分与类型检查。

**说明**：

1. [噪声](#noise)与 [VAE](# "tip: Variational Autoencoder，变分自编码器：训练时用编码器把图像压成 latent。") 输出的 latent 同形状同精度：256² 时每卡 $$[32, 16, 32, 32]$$ 个 [bf16](# "tip: bfloat16：8 位指数、7 位尾数的 16 位浮点，范围与 fp32 相同，有效数字只有 8 位。")，1 MiB；
2. [时间步](#rand)每个样本一个，在 $$[0, 1)$$ 上均匀取，fp32，在默认的 CUDA 随机数生成器上抽；
3. [加噪](#mixlat)是 $$x_t = (1-t)\,x_0 + t\,\epsilon$$，目标是 $$v = \epsilon - x_0$$（[目标](#tgt)），推导与手算见《负载画像》第三章；
4. 模型[拿到的时间步](#tin)与加噪用的是同一个 $$t$$，[loss](#lossfn) 是预测与目标的均方误差（MSE，Mean Squared Error）。

第三样随机量在数据加载器的后台线程里：每个样本的 [T5](# "tip: T5-XXL 文本编码器，把 prompt 编码成 512 × 4096 的序列。")、[CLIP](# "tip: CLIP ViT-L/14 的文本编码器，输出一个 768 维的池化向量。") 两路文本各以 0.447 的概率换成空字符串的 token（第五章）。三样随机量的形状、位置与精度：

![一步训练里时间步、噪声与置空的张量流（torchtitan flux_dev，每卡）](/img/in-post/diffusion-training-objective-system-costs-step-tensors.svg)

**说明**：

1. **三样随机量加起来很小**：每卡每步 32 个 fp32 时间步、1 MiB 噪声、64 次掷硬币；生成它们的时间与一步 3.78 s 相比可以不计。它们的代价不在生成，而在第四章讲的方差。
2. **精度在这里混在一起**：$$t$$ 是 fp32，latent 与噪声是 bf16；fp32 的 $$t$$ 乘 bf16 的 latent，结果按类型提升规则是 fp32，所以加噪后的 $$x_t$$ 是 fp32，而目标 $$\epsilon - x_0$$ 是两个 bf16 相减，仍是 bf16。进模型时 FSDP 再把 $$x_t$$ 和 $$t$$ 一起转成 bf16。第八章逐个看这些转换。
3. **loss 的分母是全局的**：`mse_loss` 按 `reduction="sum"` 在 fp32 下求和，再除以 `global_loss_token_counts`——各 [DP](# "tip: Data Parallel，数据并行：各组卡处理不同的样本，反向后规约梯度；FSDP 是它的一种。") rank 的 latent 元素数之和，8 卡 × 32 × 16,384 = 4,194,304。

### 3. 随机数在各并行维度上的安排

时间步与噪声成了 loss 的一部分以后，「各卡的随机种子一样还是不一样」就成了正确性问题，规则是：

- **同一个样本被切到几张卡上**（[TP](# "tip: Tensor Parallel，张量并行：把一层的矩阵按行或列切到几张卡上。")、[CP](# "tip: Context Parallel，上下文并行：把一条序列按 token 切到几张卡上，attention 时交换 K、V。")）：这几张卡必须抽到同一个 $$t$$ 和同一份噪声，否则一个样本的几段 token 按不同的 $$t$$ 加噪；
- **不同的样本**（不同的 DP rank、同一卡上不同的 micro-batch）：应当抽到互不相关的值，否则全局 batch 里独立的 $$(t, \epsilon)$$ 比样本少。

两个框架都只做对了一半：

- **torchtitan**：各 DP rank 不同，这一条是对的；各 CP rank 也不同，打开 CP 就违反了第一条。`FluxTrainer.__init__` 调 `set_determinism(distinct_seed_mesh_axes=["cp", "dp_shard", "dp_replicate"])`，种子加上这三个维度的 rank 偏移，注释写的理由是「data-parallel ranks need distinct model RNG streams」。而 `preprocess_inputs` 先在每张卡上各自抽 $$t$$ 与噪声，再调 `shard_tensors` 取本卡的那一段 token，所以 CP = 2 时一张图的前半段与后半段按不同的 $$t$$ 加噪，两张卡的调制向量也来自不同的 $$t$$（读源码得出的结论，没有运行验证）。`flux_dev` 默认 CP = 1，不受影响；要开 CP，先从这个列表里去掉 `"cp"`；
- **Megatron-Bridge**：`_set_random_seed` 只给种子加 $$100 \times$$ [PP](# "tip: Pipeline Parallel，流水线并行：把模型按层切成几段放在不同的卡上。") rank，要打开 `rng.data_parallel_random_init` 才再加 $$10 \times$$ DP rank，而 FLUX、Wan 的配方只设 `RNGConfig(seed=1234)`；Megatron-Core 的 `model_parallel_cuda_manual_seed` 把默认 CUDA 生成器设成这个种子。训练步里的 `torch.rand`、`torch.randn_like` 都用默认生成器，所以**同一步里各 DP rank 抽到同样的 $$\sigma$$，形状相同时噪声也逐元素相同**（读源码得出的结论）。

Megatron-Bridge 的两个配方都是 DP = 1（FLUX 用 2 卡 TP2，Wan 14B 用 8 卡 TP2 × CP4），所以这一点在配方里看不出来；把 FLUX 配方扩到 4 个 DP 组、全局 batch 仍是 16 时，16 个样本只有 4 组不同的 $$(\sigma, \epsilon)$$。要让各 DP rank 抽到不同的值，就得让种子带上 DP rank：打开 `data_parallel_random_init`（它的本意是让各 DP rank 的参数初始化不同，从预训练权重加载时没有副作用），或者在训练步里用一个按 DP rank 播种的 `torch.Generator` 专门抽 $$\sigma$$ 与噪声。这个问题已报给上游（[NVIDIA-NeMo/Megatron-Bridge#7331](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/7331)）。

### 4. 小结

- 扩散训练一步多抽三样随机量：每样本一个 fp32 的 $$t$$、一份与 latent 同形状的噪声、每个文本编码器一次置空的硬币。生成它们几乎不花时间。
- 同一样本所在的 TP、CP 组要共用随机数，不同 DP rank 要各自不同；torchtitan 的各 DP rank 不同，但各 CP rank 也不同，开 CP 时要改；Megatron-Bridge 默认各 DP rank 相同，扩 DP 时要改。

## 三、时间步的取法：均匀、logit-normal、mode 与 shift

三个框架里，时间步的取法有三类：直接均匀取；先从别的分布取一个 $$u \in [0, 1]$$ 当作 $$\sigma$$；取完 $$u$$ 再做一次 shift 变换。下文用 $$\sigma$$ 指加噪公式里的那个系数（$$x_t = (1-\sigma)\,x_0 + \sigma\,\epsilon$$），torchtitan 的代码里它就叫 `timesteps`，Megatron-Bridge 与 diffusers 把 $$\sigma \times 1000$$ 叫 `timesteps`。

### 1. 均匀：torchtitan

torchtitan 只有一行 `timesteps = torch.rand((batch_size,))`，$$\sigma$$ 在 $$[0, 1)$$ 上均匀。没有配置项可以换分布，也没有 loss 加权。

### 2. logit-normal 与 mode：diffusers

diffusers 的 [SD3](# "tip: Stable Diffusion 3，Stability AI 的 MMDiT 文生图模型，提出了 logit-normal 时间步采样。")、FLUX 一类训练脚本调同一个函数取 $$u$$：

```python title="src/diffusers/training_utils.py：compute_density_for_timestep_sampling（v0.44.0）"
def compute_density_for_timestep_sampling(
    weighting_scheme: str,
    batch_size: int,
    logit_mean: float = None,
    logit_std: float = None,
    mode_scale: float = None,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
):
    if weighting_scheme == "logit_normal":
        # !ref lnorm +4
        u = torch.normal(
            mean=logit_mean, std=logit_std, size=(batch_size,),
            device=device, generator=generator,
        )
        u = torch.nn.functional.sigmoid(u)
    elif weighting_scheme == "mode":
        u = torch.rand(size=(batch_size,), device=device, generator=generator)
        # !ref mode
        u = 1 - u - mode_scale * (torch.cos(math.pi * u / 2) ** 2 - 1 + u)
    else:
        u = torch.rand(size=(batch_size,), device=device, generator=generator)
    return u
```

**说明**：

1. [logit-normal](#lnorm) 先从正态分布 $$\mathcal{N}(m, s^2)$$ 取一个数，再过 sigmoid 压到 $$(0, 1)$$。$$m = 0, s = 1$$（脚本默认）时，密度在 $$\sigma = 0.5$$ 处是 1.60，在 0.1 与 0.9 处是 0.40，在 0.05 与 0.95 处只有 0.11：两端的时间步很少被抽到。
2. [mode](#mode) 把均匀的 $$u$$ 过一个单调函数 $$f(u) = 1 - u - s\,(\cos^2(\pi u/2) - 1 + u)$$，`mode_scale` $$s$$ 默认 1.29。$$s = 0$$ 时就是均匀；$$s = 1.29$$ 时在 $$\sigma = 0.5$$ 处是一个尖峰（密度约 3.8），两端的密度约 $$1/(1+s) = 0.44$$，比 logit-normal 厚。
3. 训练脚本 `train_dreambooth_flux.py` 拿到 $$u$$ 以后还要离散化：`indices = (u * 1000).long()`，再从调度器的 1000 个 `timesteps` 里按下标取，所以 diffusers 的 $$\sigma$$ 只有 1000 档。`--weighting_scheme` 默认是 `none`，即均匀。

### 3. shift 与混入均匀：Megatron-Bridge

Megatron-Bridge 的 FLUX 与 Wan 共用 `FlowMatchingPipeline`：

```python title="src/megatron/bridge/diffusion/common/flow_matching/flow_matching_pipeline.py：FlowMatchingPipeline.sample_timesteps（v0.8.0，节选）"
# !ref coin +3
use_uniform = self.timestep_sampling == "uniform" or (
    self.mix_uniform_ratio > 0 and torch.rand(1).item() < self.mix_uniform_ratio
)

if use_uniform:
    u = torch.rand(size=(batch_size,), device=device)
else:
    u = self._sample_from_distribution(batch_size, device)

u_clamped = torch.clamp(u, min=1e-5)
# !ref shift
sigma = self.flow_shift / (self.flow_shift + (1.0 / u_clamped - 1.0))
sigma = torch.clamp(sigma, self.sigma_min, self.sigma_max)
# !ref ts
timesteps = sigma * self.num_train_timesteps
```

**说明**：

1. [混入均匀](#coin)：每次调用先掷一次硬币，以 `mix_uniform_ratio` 的概率整批改用均匀分布。硬币是**每个 micro-batch 一枚**，不是每个样本一枚；它在 CPU 的生成器上抽，各 DP rank 的种子相同，掷出的结果也相同。
2. [shift](#shift)：$$\sigma = \dfrac{s}{s + 1/u - 1} = \dfrac{s\,u}{1 + (s-1)\,u}$$。$$s = 1$$ 时不变；$$s > 1$$ 把 $$\sigma$$ 推向 1（噪声多的一端）。手算一个：$$s = 2.5$$、$$u = 0.5$$ 时 $$\sigma = 1.25 / 1.75 = 0.714$$。
3. [`timesteps`](#ts) 是 $$\sigma \times 1000$$，fp32；进模型之前会被转成 bf16（第八章）。

两个模型的默认取法：

| 配方 | 分布 | logit 标准差 | shift $$s$$ | 混入均匀 | loss 加权 |
|---|---|---:|---:|---:|---|
| FLUX（`FluxForwardStep`） | logit-normal | 1.0 | 1.0 | 0.1 | 关 |
| Wan 预训练（`mode="pretrain"`，默认） | logit-normal | 1.5 | 2.5 | 0.2 | $$1 + 2.5\,\sigma$$ |
| Wan 微调（`mode="finetune"`） | 均匀 | — | 3.0 | 0.1（取均匀时不起作用） | $$1 + 3\,\sigma$$ |

Table: Megatron-Bridge v0.8.0 里 FLUX 与 Wan 的时间步默认取法

### 4. 六种取法的 σ 分布

把这几种取法画在一起（概率密度按公式算，混合分布按比例合成）：

![六种时间步取法下 σ 的概率密度](/img/in-post/diffusion-training-objective-system-costs-sigma-density.svg)

| 取法 | $$P(\sigma < 0.1)$$ | $$P(0.1 \le \sigma \le 0.9)$$ | $$P(\sigma > 0.9)$$ | 中位数 |
|---|---:|---:|---:|---:|
| torchtitan：均匀 | 10.0% | 80.0% | 10.0% | 0.50 |
| diffusers：logit-normal(0, 1) | 1.4% | 97.2% | 1.4% | 0.50 |
| diffusers：mode 1.29 | 4.7% | 90.6% | 4.7% | 0.50 |
| Megatron-Bridge FLUX：logit-normal(0, 1)，10% 均匀 | 2.3% | 95.5% | 2.2% | 0.50 |
| Megatron-Bridge Wan 预训练：logit-normal(0, 1.5)，20% 均匀，shift 2.5 | 2.4% | 77.6% | 20.1% | 0.71 |
| Megatron-Bridge Wan 微调：均匀，shift 3 | 3.6% | 71.4% | 25.0% | 0.75 |

Table: 六种取法下 σ 落在两端与中间的概率（按 200 万次抽样统计）

**说明**：

1. **logit-normal 把两端的样本减到均匀的七分之一**：$$\sigma < 0.1$$ 或 $$> 0.9$$ 的样本从 20% 降到 2.8%。一个全局 256 样本的 batch，均匀取时两端各约 26 个，logit-normal 各约 3.6 个。
2. **shift 把重心推向噪声端**：Wan 的预训练配方有 20% 的样本落在 $$\sigma > 0.9$$（微调配方 25%），是均匀取法的两倍。shift 的理由是算法上的（SD3 的论文，Esser 等，2024：分辨率越高，同样的噪声破坏的信息越少，要更多的噪声）；系统上它改变的只是各个 $$\sigma$$ 出现的频率，不改算量。
3. 这些取法都不改 FLOP 账（《负载画像》第三章第 4 节）。它们的系统代价在下一章。

### 5. 小结

- torchtitan 均匀；diffusers 提供 logit-normal 与 mode，脚本默认均匀，且离散成 1000 档；Megatron-Bridge 默认 logit-normal，每个 micro-batch 以一定概率整批换成均匀，Wan 再做 shift。
- logit-normal(0, 1) 让 $$\sigma$$ 落在两端各 10% 区间的概率从 10% 降到 1.4%；Wan 预训练配方的 shift 让 20% 的样本落在 $$\sigma > 0.9$$。

## 四、时间步采样的系统代价：loss 方差、加权与 batch

### 1. loss 的两层随机

一个 batch 的 loss 是 $$B$$ 个样本 loss 的加权平均：

$$
L = \frac{1}{B} \sum_{i=1}^{B} w(\sigma_i)\,\ell_i, \qquad \ell_i = \lVert \hat v_\theta(x_{t,i}, \sigma_i) - (\epsilon_i - x_{0,i}) \rVert^2 / D
$$

其中 $$D$$ 是 latent 的元素数，$$w$$ 是 loss 权重（不加权时为 1）。$$B$$ 个样本相互独立时 $$\operatorname{Var}(L) = \operatorname{Var}(w\ell) / B$$，而单个样本的方差按全方差公式拆成两项：

$$
\operatorname{Var}(w\ell) = \underbrace{\mathbb{E}_\sigma\!\left[\operatorname{Var}(w\ell \mid \sigma)\right]}_{\text{同一个 } \sigma \text{ 下，数据与噪声的随机}} + \underbrace{\operatorname{Var}_\sigma\!\left(\mathbb{E}[w\ell \mid \sigma]\right)}_{\text{不同 } \sigma \text{ 的平均 loss 不同}}
$$

LLM 只有第一项（数据的随机）。第二项是扩散训练多出来的，它的大小由两件事决定：

1. **平均 loss 随 $$\sigma$$ 怎样变**。两端各有一个下限：$$\sigma = 0$$ 时网络看到的是干净的 $$x_0$$，要预测 $$\epsilon - x_0$$，其中 $$\epsilon$$ 完全看不见，每个元素的误差至少是噪声的方差 1；$$\sigma = 1$$ 时网络看到的是纯噪声，$$x_0$$ 看不见，误差至少是给定文本下 $$x_0$$ 的方差。中间两者都部分可见。这条曲线是模型与数据的性质，系统改不了。
2. **$$\sigma$$ 从什么分布里抽、一步抽几个独立的**。这两样是训练代码决定的。

### 2. 每步有几个独立的时间步

第二章第 3 节的随机数安排、Megatron-Bridge 每个 micro-batch 一枚的硬币、Wan 的序列打包，让「一步有几个独立的 $$\sigma$$」在三个框架里差别很大：

![各 DP rank 与 micro-batch 抽到的 σ：torchtitan、Megatron-Bridge 默认种子、Wan 打包（示意）](/img/in-post/diffusion-training-objective-system-costs-rng-draws.svg)

| 配方 | 全局 batch | 一步里独立的 $$\sigma$$ | 原因 |
|---|---:|---:|---|
| torchtitan `flux_dev`（8 卡 FSDP） | 256 | 256 | 每样本一个，各 DP rank 种子不同 |
| Megatron-Bridge FLUX（2 卡 TP2，DP 1） | 16 | 16 | micro-batch 1，16 次累积各抽一次 |
| 同上，扩到 8 卡（DP 4），全局 batch 仍 16 | 16 | 4 | 各 DP rank 种子相同，同一次累积抽到同一个 $$\sigma$$ |
| Megatron-Bridge Wan 14B（8 卡 TP2 × CP4，DP 1） | 1 个包 | 1 | 全局 batch 1；一个包里的几段视频共用一个 $$\sigma$$ |

Table: 一步训练里独立的时间步个数（按配方默认值与源码推出）

**说明**：

1. **Wan 的包共用一个 $$\sigma$$**。`WanTaskEncoder.batch` 把几段视频拼成一条 $$[\text{seq\_len}, 1, C]$$ 的序列，训练步把第 1 维当作 batch，于是 `sample_timesteps(batch_size=1)` 只抽一个 $$\sigma$$，包里每段视频都按它加噪；loss 权重 $$1 + 2.5\,\sigma$$ 也是同一个。一个包装几段由数据集的 `seq_length` 与每段的 token 数决定；装了几段，这几段的 $$\sigma$$ 就完全相关。
2. **一步只有一个 $$\sigma$$ 时，第二项方差原样进入每一步的梯度**。Wan 14B 配方每步一个包，一段 720p 81 帧的视频在 8 卡上约 8.2 s（按[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)的 19.6 PFLOPs 加上配方全量重算多出的一次前向、MFU 0.4 估算；不计重算约 6.2 s）；相邻两步的 $$\sigma$$ 可能一个是 0.1、一个是 0.95，loss 与梯度的大小跟着跳。这时要靠更大的全局 batch（更多 DP 组或梯度累积）把第二项平均掉，而每多一个独立的 $$\sigma$$ 就要多算一个视频样本。
3. **torchtitan 的验证 loss 去掉了这一项**：验证集用 8 个固定的分层时间步 $$\sigma = (i + 0.5)/8$$ 轮流取（数据集配置里的 `_VALIDATION_TIMESTEPS`），所以两次验证的 loss 可以直接比较；训练 loss 的曲线则带着时间步的抖动（验证本身见[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)）。

### 3. loss 加权与有效样本数

加权让第二项更大或更小。三个框架里的权重：

```python title="src/diffusers/training_utils.py：compute_loss_weighting_for_sd3（v0.44.0）"
def compute_loss_weighting_for_sd3(weighting_scheme: str, sigmas=None):
    if weighting_scheme == "sigma_sqrt":
        # !ref sqrtw
        weighting = (sigmas**-2.0).float()
    elif weighting_scheme == "cosmap":
        bot = 1 - 2 * sigmas + 2 * sigmas**2
        weighting = 2 / (math.pi * bot)
    else:
        weighting = torch.ones_like(sigmas)
    return weighting
```

Megatron-Bridge 的 `compute_loss` 在 `use_loss_weighting=True`（Wan 默认）时用 `loss_weight = 1.0 + self.flow_shift * sigma`，FLUX 关掉。

衡量一组权重把多少样本「浪费」掉，可以用加权平均的 Kish 有效样本数：

$$
B_\text{eff} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}
$$

所有权重相等时 $$B_\text{eff} = B$$；一个权重远大于其他时 $$B_\text{eff} \to 1$$。它只看权重的集中程度，假设各样本未加权的 loss 方差相近；在 $$\sigma$$ 小的一端未加权的 loss 并不小（第 1 节），这个假设偏乐观。手算三个样本，$$\sigma = 0.01, 0.5, 0.9$$，用 `sigma_sqrt`：$$w = 10{,}000,\ 4,\ 1.23$$，$$B_\text{eff} = 10{,}005.2^2 / (10^8 + 16 + 1.5) = 1.001$$，三个样本只顶一个。

```python title="Kish 有效样本数：两个求和就是两个循环"
s, s2 = 0.0, 0.0
for w_i in w:          # w：一个 batch 的权重
    s += w_i
    s2 += w_i * w_i
b_eff = s * s / s2
```

| 权重 | 取法 | 权重范围 | $$B_\text{eff} / B$$ | 全局 batch 256 时 |
|---|---|---|---:|---:|
| 不加权 | 任意 | 1 | 100% | 256 |
| `cosmap`：$$2 / (\pi(1 - 2\sigma + 2\sigma^2))$$ | 1000 档等距 $$\sigma$$ | 0.64–1.27 | 96.0% | 246 |
| Megatron-Bridge：$$1 + 2.5\,\sigma$$ | Wan 预训练的取法 | 1–3.5 | 94.5% | 242 |
| Megatron-Bridge：$$1 + 3\,\sigma$$ | Wan 微调的取法 | 1–4 | 93.5% | 239 |
| `sigma_sqrt`：$$\sigma^{-2}$$ | 1000 档等距 $$\sigma$$ | 1–$$10^6$$ | 0.25% | 0.64 |

Table: 几种 loss 权重的 Kish 有效样本比例（按公式计算）

**说明**：

1. **有界的权重几乎不损失样本**：`cosmap` 与 Megatron-Bridge 的 $$1 + s\,\sigma$$ 只让有效样本少 4%–7%。
2. **`sigma_sqrt` 在 diffusers 的离散 $$\sigma$$ 上几乎把 batch 变成一个样本**：调度器不做静态移位时，1000 档 $$\sigma$$ 是 0.001、0.002、…、1.000，最小一档的权重是 $$10^6$$，平均权重 1644；一步 256 个样本的有效个数不到 1。权重的范围由 $$\sigma$$ 的最小值决定，换成连续均匀分布还会更坏。
3. 这些比例可以直接换算成算力：要保持同样的梯度噪声，$$B$$ 要放大 $$B / B_\text{eff}$$ 倍。

### 4. batch 该多大

把前三节合起来，换一种时间步取法或加权，系统侧要重新确认三件事：

1. **独立的 $$\sigma$$ 够不够**：按上一节的表数一数，而不是看全局 batch；Megatron-Bridge 扩 DP 时先把随机种子按 DP rank 区分开，Wan 打包时记住一包只有一个 $$\sigma$$；
2. **权重有没有界**：无界的权重（`sigma_sqrt`）先按 $$B_\text{eff}$$ 折算，再决定 batch；
3. **按 $$\sigma$$ 分桶记 loss**：Megatron-Bridge 的 `metrics` 里只有一批 $$\sigma$$ 的最小、最大、均值，训练步也没有把它交给日志（只在 `DEBUG_TRAINING=1` 时打印）；把 loss 按 $$\sigma$$ 分 8 到 10 个桶各记均值与方差，才能看出第 1 节那条曲线，进而估出第二项方差有多大、logit-normal 相对均匀省了多少样本。

### 5. 小结

- 扩散训练的 loss 方差比 LLM 多一项：不同 $$\sigma$$ 的平均 loss 不同。它要靠**独立的 $$\sigma$$ 个数**来平均，而这个个数在 Megatron-Bridge 扩 DP 时、Wan 打包时都少于样本数。
- 有界的 loss 权重只损失 4%–7% 的有效样本；`sigma_sqrt` 在 1000 档离散 $$\sigma$$ 上把 256 个样本变成不到 1 个。

## 五、CFG 置空：在哪决定、换成什么

### 1. 训练为什么要置空

推理做 CFG 时，每一步要两个预测：带文本的 $$v_c$$ 和无条件的 $$v_u$$，合成 $$v = v_u + g\,(v_c - v_u)$$（推理系列[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)讲过它的算量）。训练时不跑两次前向（《负载画像》第三章第 4 节），模型「无条件」的能力靠一个办法学到：按概率 $$p$$ 把样本的文本条件换成「没有条件」，被换掉的样本照样只走一次前向。置空本身不改算量，系统上要回答的是：在哪一步决定换、换成什么、这个替代物从哪来。

先排除一种情形：FLUX.1-dev 是 guidance 蒸馏模型，引导强度作为一个标量输入（`guidance_embeds`），推理只走一次前向，不做 CFG。在它上面微调时，diffusers 传 `--guidance_scale`，Megatron-Bridge 的 FLUX 适配器传 `guidance_scale=3.5`，都不需要置空。torchtitan 的 `FluxModel` 没有 guidance 嵌入，是按 FLUX 结构从头训练、推理用真正的 CFG（验证时强度 5），所以要置空。

### 2. 三个框架的四种做法

torchtitan 在数据加载时逐样本、逐编码器决定：

```python title="torchtitan/models/flux/data.py：FluxSampleProcessor 的空文本 token 与逐样本置空（v0.5.0，节选）"
# __init__ 里：空字符串分词一次
empty_tokens = self._tokenizer.encode("")
self._t5_empty_token = empty_tokens["t5"]
self._clip_empty_token = empty_tokens["clip"]

# __call__(sample, rng) 里：每个样本、每个编码器各掷一次
dropout_prob = self.prompt_dropout_prob
if dropout_prob > 0.0:
    if rng.random() < dropout_prob:
        sample_dict["t5"] = self._t5_empty_token
    if rng.random() < dropout_prob:
        sample_dict["clip"] = self._clip_empty_token
```

`rng` 由 Grain 按样本的位置给出，与训练步里抽 $$t$$、噪声的 torch 生成器无关：从 checkpoint 恢复后，同一个样本仍掷出同样的结果。

Megatron-Bridge 在训练步的适配器里、对整个 micro-batch 决定：

```python title="src/megatron/bridge/diffusion/models/flux/flow_matching/flux_adapter.py：MegatronFluxAdapter.prepare_inputs（v0.8.0，节选）"
# !ref pycoin
if random.random() < context.cfg_dropout_prob:
    text_embeddings = torch.zeros_like(text_embeddings)
    pooled_projections = torch.zeros_like(pooled_projections)
```

而 `FluxForwardStep` 构造流水线时写的是 `cfg_dropout_prob=0.0,  # No CFG dropout in Megatron training`；Wan 的 `WanAdapter.prepare_inputs` 根本不读 `cfg_dropout_prob`。

| 做法 | 在哪决定 | 粒度 | 换成什么 | 每轮重新抽 | 默认 |
|---|---|---|---|---|---|
| torchtitan | 数据加载器（后台线程） | 每样本，T5 与 CLIP 各自独立 | 空字符串的 token，过编码器后是空文本的嵌入 | 是 | $$p = 0.447$$ |
| Megatron-Bridge FLUX | 训练步的适配器 | 每个 micro-batch，T5 与 CLIP 一起 | `torch.zeros_like`，全零张量 | 是 | 关（`cfg_dropout_prob=0.0`） |
| Megatron-Bridge Wan | 不做 | — | — | — | — |
| diffusers SDXL 脚本（预先算好） | 编码缓存时 | 每样本 | caption 换成 `""` 再编码 | 否 | `--proportion_empty_prompts` |

Table: 三个框架里 CFG 置空的四种做法

### 3. 各自的系统影响

**1、torchtitan：置空不省任何东西。**被置空的样本把 512 个空字符串 token 送进 T5-XXL，编码的算量与普通文本一样（编码器不接 attention mask，填充位也要算）；两个编码器各自独立置空，$$0.447^2 = 20\%$$ 的样本两路都空，$$2 \times 0.447 \times 0.553 = 49\%$$ 只空一路，`0.447` 就是按 20% 两路都空倒推的（$$\sqrt{0.2}$$）。换成预先算好的嵌入时，等价的做法是存一份空文本的 T5、CLIP 输出（约 4 MiB，全数据集共用），加载时按同样的概率替换（[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)第七章）。

**2、Megatron-Bridge FLUX：全零张量与整批置空。**打开 `cfg_dropout_prob` 后，替换物是全零张量，而 T5 对空字符串的输出是一个确定的非零张量，推理时 FLUX 的无条件分支喂的是后者；训练用全零，等于学了一个推理时用不上的条件。决定用的是 Python 的 `random.random()`（[此处](#pycoin)），粒度是整个 micro-batch：micro-batch 为 1 时等于逐样本，大于 1 时一批全空或全不空；各 DP rank 的 Python 随机数种子同样相同。系统上的好处是不需要存空文本的嵌入，也不需要编码器。

**3、Megatron-Bridge Wan：不置空，推理用负向提示词。**Wan 的推理流水线 `flow_inference_pipeline.py` 做 CFG 时，「无条件」分支喂的是默认负向提示词（`sample_neg_prompt`）的 [umT5](# "tip: 多语言版 T5-XXL 文本编码器，Wan 用它编码 prompt。") 嵌入，强度 5.0。负向提示词是一句普通文本，训练里的普通条件就覆盖了它，所以训练不必为它准备替代物；代价全在推理：每步两次前向，Wan 推理一次生成的 100 次前向（《负载画像》第三章）里有一半来自这里。

**4、diffusers 预先算好时：置空被固定。**SDXL 脚本在建缓存时就把选中的 caption 换成 `""` 再编码，之后每轮都是同一批样本无条件；这与「每轮重新抽」不等价（《数据管线》第七章）。

### 4. 小结

- 置空不改算量。torchtitan 逐样本、逐编码器置空，空文本照样过编码器；Megatron-Bridge 的 FLUX 默认关、打开时用全零张量整批置空；Wan 不置空，推理用负向提示词的嵌入。
- 预先算好嵌入时，存一份空文本的嵌入、加载时按概率替换，才与现算等价；全零张量不是空文本的嵌入。

## 六、EMA 的账：显存与每步更新

### 1. EMA 的公式与衰减调度

每次优化器更新之后，把当前权重按小比例混进一份影子权重：

$$
\theta_\text{ema} \leftarrow d\,\theta_\text{ema} + (1-d)\,\theta = \theta_\text{ema} - (1-d)\,(\theta_\text{ema} - \theta)
$$

手算一个数：$$d = 0.9$$，$$\theta_\text{ema} = 0.50$$，这一步的 $$\theta = 0.60$$，第一种写法 $$0.9 \times 0.50 + 0.1 \times 0.60 = 0.51$$，第二种 $$0.50 - 0.1 \times (0.50 - 0.60) = 0.51$$，相同。展开递推，$$k$$ 步以前的权重以 $$d^k$$ 的系数留在影子里，影子大致是最近 $$1/(1-d)$$ 步的平均：$$d = 0.9999$$ 时约 10,000 步。

diffusers 的 `EMAModel` 默认 `decay=0.9999`，但每一步实际用的衰减由 `get_decay` 给出：

```python title="src/diffusers/training_utils.py：EMAModel.get_decay（v0.44.0）"
def get_decay(self, optimization_step: int) -> float:
    step = max(0, optimization_step - self.update_after_step - 1)

    if step <= 0:
        return 0.0

    if self.use_ema_warmup:
        # !ref warm
        cur_decay_value = 1 - (1 + step / self.inv_gamma) ** -self.power
    else:
        # !ref dflt
        cur_decay_value = (1 + step) / (10 + step)

    cur_decay_value = min(cur_decay_value, self.decay)
    cur_decay_value = max(cur_decay_value, self.min_decay)
    return cur_decay_value
```

**说明**：

1. [默认的调度](#dflt)是 $$(1 + s)/(10 + s)$$，于是 $$1/(1-d) = (10 + s)/9$$：**影子大约平均最近九分之一的训练步**。要到 $$s = 89{,}990$$ 才碰到上限 0.9999。torchtitan 的 `flux_dev` 一共 30,000 步，最后一步的衰减是 0.99970、窗口约 3,334 步，`decay=0.9999` 这个配置值从头到尾没有起作用。
2. [warmup 的调度](#warm)（`use_ema_warmup=True`，默认 $$\gamma = 1$$、幂 2/3）上升得更慢：30,000 步时 0.99896，窗口约 966 步。
3. 两种调度都只看 `optimization_step`，也就是 `step()` 被调用的次数；它存在 EMA 的 `state_dict` 里，恢复训练后调度能接上。

### 2. EMAModel 的实现

```python title="src/diffusers/training_utils.py：EMAModel 的构造与 step（v0.44.0，节选）"
# __init__
parameters = list(parameters)
# !ref clone
self.shadow_params = [p.clone().detach() for p in parameters]

# step()
context_manager = contextlib.nullcontext()
if self.foreach:
    if is_transformers_available() and (
        transformers.integrations.deepspeed.is_deepspeed_zero3_enabled()
    ):
        # !ref zero3
        context_manager = deepspeed.zero.GatheredParameters(
            parameters, modifier_rank=None
        )

    with context_manager:
        params_grad = [param for param in parameters if param.requires_grad]
        s_params_grad = [
            s_param
            for s_param, param in zip(self.shadow_params, parameters)
            if param.requires_grad
        ]
        # !ref fe +4
        torch._foreach_sub_(
            s_params_grad,
            torch._foreach_sub(s_params_grad, params_grad),
            alpha=one_minus_decay,
        )
else:
    for s_param, param in zip(self.shadow_params, parameters):
        if is_transformers_available() and (
            transformers.integrations.deepspeed.is_deepspeed_zero3_enabled()
        ):
            context_manager = deepspeed.zero.GatheredParameters(
                param, modifier_rank=None
            )

        with context_manager:
            if param.requires_grad:
                # !ref loop
                s_param.sub_(one_minus_decay * (s_param - param))
            else:
                s_param.copy_(param)
```

节选删掉了 foreach 分支里对不训练参数的 `_foreach_copy_` 与 `step()` 开头计算 `one_minus_decay` 的几行。

**说明**：

1. **影子与传进来的参数同设备、同精度、同分片**：[`p.clone()`](#clone) 不改这三样。传进来的是一份完整的 fp32 模型，每个进程就有一份完整的 fp32 影子；传进来的是 FSDP2 分片后的参数（[`DTensor`](# "tip: PyTorch 的分布式张量：一个逻辑张量加上它在各卡上的切分方式（placement）。")，`Shard(0)`），`clone` 的结果仍是同样分片的 `DTensor`，每卡只存 1/8。
2. **[foreach 分支](#fe)一次性分配一整份临时张量**：内层 `torch._foreach_sub` 先算出全部 $$\theta_\text{ema} - \theta$$，再由外层原地减。临时张量与影子一样大。
3. **[逐张量分支](#loop)每个张量发三个 kernel**：$$\theta_\text{ema} - \theta$$、乘标量、原地减，临时张量只有当前这一个参数那么大。
4. **DeepSpeed [ZeRO-3](# "tip: DeepSpeed 的第三级 ZeRO：参数、梯度、优化器状态都按卡切开，用到时再收齐，相当于 FSDP。") 时[先收齐全部参数](#zero3)**：foreach 分支把整个参数列表放进一个 `GatheredParameters`，每步更新 EMA 前要把整个模型 all-gather 到每张卡上；逐张量分支每次只收齐一个参数。

diffusers 的 `text_to_image` 脚本用 `--use_ema` 打开 EMA，影子从另一份 `from_pretrained` 的完整模型构造，不经过 `accelerate.prepare`，所以是**每个进程一份完整副本**；`--foreach_ema` 选 foreach 分支；`--offload_ema` 把影子放在 [pinned](# "tip: 页锁定的主机内存，GPU 可以直接 DMA，异步拷贝要用它。") 主机内存（第七章）。

### 3. FSDP 下每卡的状态

8 卡 FSDP 时 rank 0 上与 DiT 有关的状态（torchtitan 的混合精度：分片参数 fp32，计算时收齐成 bf16，梯度按 fp32 reduce-scatter）：

![EMA 在 FSDP 分片下每卡持有的状态：分片的影子与完整的影子](/img/in-post/diffusion-training-objective-system-costs-ema-fsdp.svg)

**说明**：

1. **训练状态每卡 22.2 GiB**：分片参数、分片梯度、Adam 的两个矩，各 $$11.9\text{B} \times 4 / 8 = 5.54$$ GiB。
2. **分片的影子再加 5.54 GiB**，与分片参数一一对应：同样的 `DTensor` 分片、同样的下标范围，更新时只读本卡的那一片参数，不需要任何通信。
3. **完整的影子是 44.3 GiB**，比本卡全部训练状态还大一倍。[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)算过 torchtitan 默认配置一张卡在 DiT 反向开始时约 36.4 GiB，加上完整影子是 80.7 GiB，超过一张 H100 的 79.6 GiB；加上分片的影子是 41.9 GiB。
4. **foreach 的临时张量在优化器之后出现**：此时激活与梯度已经释放，分片时多出的 5.54 GiB 临时张量落在峰值以下；不分片时它是又一份 44.3 GiB。

| 影子的放法 | 每卡常驻 | foreach 临时 | 主机内存 |
|---|---:|---:|---:|
| 每卡完整副本（diffusers 脚本的做法） | 44.3 GiB | 44.3 GiB | 0 |
| 与 FSDP 参数同样分片 | 5.54 GiB | 5.54 GiB | 0 |
| 放 CPU（`--offload_ema`，完整副本） | 更新时 44.3 GiB | 44.3 GiB | 每卡 44.3 GiB pinned，8 卡 354 GiB |

Table: 11.9B DiT 的 EMA 在 8 卡上的三种放法的显存（fp32 影子）

### 4. 每步更新的带宽账

EMA 更新是逐元素运算，算量可以忽略，时间由读写显存的字节数决定。三种写法每个参数读写几次：

```python title="三种 EMA 更新写法每个参数的显存读写（逐元素展开）"
# torch._foreach_lerp_(ema, p, 1 - d)：读 ema、读 p、写 ema，3 次
for i in range(n):
    ema[i] = ema[i] + (1 - d) * (p[i] - ema[i])

# diffusers foreach：两遍，6 次
for i in range(n):
    tmp[i] = ema[i] - p[i]               # 读 2、写 1
for i in range(n):
    ema[i] = ema[i] - (1 - d) * tmp[i]   # 读 2、写 1

# diffusers 逐张量：三遍，8 次
for i in range(n):
    a[i] = ema[i] - p[i]                 # 读 2、写 1
for i in range(n):
    b[i] = (1 - d) * a[i]                # 读 1、写 1
for i in range(n):
    ema[i] = ema[i] - b[i]               # 读 2、写 1
```

第一种是 PyTorch `torch/optim/swa_utils.py` 里 `get_ema_multi_avg_fn` 与 torchtitan 的 `optim.ema` 的写法：就地更新，没有本章第 2 节里那份与影子一样大的临时张量。影子与分片参数都是 fp32，每次 4 字节，三种写法分别是每参数 12、24、32 字节。按 H100 的 [HBM](# "tip: High Bandwidth Memory，GPU 上的高带宽显存。") 峰值带宽 3.35 TB/s 算（实际带宽更低，这是下限）：

| 写法 | 每参数字节 | 分片：每卡 1.49B 参数 | 占一步 3.78 s | 不分片：每卡 11.9B 参数 | 占一步 |
|---|---:|---:|---:|---:|---:|
| `_foreach_lerp_` | 12 | 5.3 ms | 0.14% | 43 ms | 1.1% |
| diffusers foreach | 24 | 10.7 ms | 0.28% | 85 ms | 2.3% |
| diffusers 逐张量 | 32 | 14.2 ms（另加每张量 3 次 kernel 启动） | 0.38% | 114 ms | 3.0% |

Table: EMA 每步更新的时间（按 HBM 峰值带宽估算）

**说明**：

1. **分片时 EMA 每步只多花 5–14 ms**，不到一步的 0.4%；与 FSDP 一起分片的好处首先在显存，其次是每卡只更新自己的 1/8，没有重复劳动。
2. **不分片时 8 张卡各自把同一份 11.9B 更新一遍**，时间涨 8 倍，结果完全相同。
3. **ZeRO-3 下的 diffusers foreach 分支还要先 all-gather 整个模型**：每卡收 $$7/8 \times 11.9\text{B} \times 2$$ 字节约 20.8 GB，按 [NVLink](# "tip: NVIDIA 的 GPU 间高速互连；这里取 H100 上的有效带宽。") 有效 300 GB/s（单向）约 70 ms，并且在这一刻每卡多一份 22 GiB 的 bf16 完整参数。

### 5. 小结

- EMA 的影子是一份 fp32 权重：11.9B 参数 44.3 GiB；与 FSDP 同样分片时每卡 5.54 GiB，每卡完整副本时一张 80 GB 的卡放不下 torchtitan 的默认配置。
- 每步更新按带宽记账：分片时每卡 5–14 ms，不分片时 43–114 ms；`_foreach_lerp_` 的读写是 diffusers foreach 写法的一半。
- diffusers 默认的衰减调度 $$(1+s)/(10+s)$$ 让影子平均最近约九分之一的步数，30,000 步的训练碰不到 0.9999。

## 七、EMA 放在哪：卡上、CPU、降频与 checkpoint

一步训练里 EMA 出现在三处：优化器之后的更新、验证时把影子换上去、保存 checkpoint。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一步训练里 EMA 的三处出现：更新、验证、保存
flowchart TB
    O["<b>优化器更新</b><br/>• optimizer.step()，梯度清零"]
    U["<b>EMA 更新（每个优化步）</b><br/>• offload 时先把影子搬上卡<br/>• ema.step(model.parameters())<br/>• offload 时再搬回主机"]
    V{"验证步？"}
    S1["<b>换上影子</b><br/>• store：训练权重拷到主机<br/>• copy_to：影子写进模型"]
    G["<b>生成与评测</b><br/>• 用 EMA 权重采样"]
    S2["<b>换回训练权重</b><br/>• restore：主机拷回模型"]
    C{"保存步？"}
    W["<b>写 checkpoint</b><br/>• 模型、优化器、数据状态<br/>• EMA 影子与 optimization_step"]
    N["下一步"]
    O --> U
    U --> V
    V -- "是" --> S1
    S1 --> G
    G --> S2
    S2 --> C
    V -- "否" --> C
    C -- "是" --> W
    W --> N
    C -- "否" --> N
```

diffusers 的 `text_to_image` 脚本就是这样排的：EMA 只在 `accelerator.sync_gradients` 为真时更新（梯度累积的中间步不更新）；验证时 `store` 把训练权重 `.cpu().clone()` 到主机、`copy_to` 写入影子、生成完 `restore`；保存时 main process 调 `save_pretrained` 写出 `unet_ema` 目录。下面四种放法逐个看。

### 1. 方案一：卡上，与 FSDP 同样分片

用 FSDP2 分片之后的 `model.parameters()` 构造 `EMAModel`，或直接对分片参数做 `torch._foreach_lerp_`；torchtitan 的 `optim.ema` 就是后一种（第 5 节）。

- 解决的：每卡 5.54 GiB、每步 5–14 ms，没有通信；影子与参数的分片一一对应，保存时可以和模型一起进[分布式 checkpoint](/distributed-checkpoint-format-async-save-and-resharding.html)，换卡数恢复时一起重分片。
- 不解决的：验证时把影子换上去，要先 `store` 训练权重：diffusers 的 `store` 拷到主机，每卡 5.95 GB，按 [PCIe](# "tip: 主机与 GPU 之间的总线；H100 SXM 是 PCIe Gen5 ×16，理论 64 GB/s（单向）。") 有效 50 GB/s（单向）约 0.12 s，拷回再 0.12 s，每次验证一次，相对验证本身的几十次去噪可以不计；diffusers 的 `save_pretrained` 假设完整副本，要改成把影子放进模型的 `state_dict` 一起存。Megatron-Bridge 没有模型权重的 EMA（全仓搜索），要自己加这几行。

### 2. 方案二：放 CPU（diffusers 的 `--offload_ema`）

```python title="examples/text_to_image/train_text_to_image.py：--offload_ema 时的每一步（v0.44.0，节选）"
if accelerator.sync_gradients:
    if args.use_ema:
        if args.offload_ema:
            # !ref h2d
            ema_unet.to(device="cuda", non_blocking=True)
        ema_unet.step(unet.parameters())
        if args.offload_ema:
            # !ref d2h
            ema_unet.to(device="cpu", non_blocking=True)
```

- 解决的：前向反向期间卡上没有影子，激活最多的时刻省下 44.3 GiB（完整副本）。
- 不解决的：每步把整个影子[搬上卡](#h2d)、更新、再[搬回主机](#d2h)，**更新那一刻卡上仍要放下整个影子和 foreach 的临时张量**，只是这一刻激活已经释放；PCIe 每步往返 $$2 \times 47.6$$ GB，按 50 GB/s 约 1.9 s，是一步 3.78 s 的一半，8 张卡同时搬时主机内存带宽还是共享的。`to("cpu", non_blocking=True)` 的目标在 PyTorch 里分配成 pinned 内存，每卡 44.3 GiB pinned，8 卡 354 GiB。分片后再 offload，往返降到 $$2 \times 5.95$$ GB、约 0.24 s（一步的 6.3%），仍比方案一多 20 倍以上的时间，只为省 5.54 GiB。

### 3. 方案三：降频，每 $$k$$ 步更新一次

每 $$k$$ 步更新一次，衰减换成 $$d^k$$（$$d = 0.9999$$、$$k = 10$$ 时是 0.9990），影子覆盖的步数不变，更新的带宽与 offload 的 PCIe 都降到 $$1/k$$。

- 解决的：方案二的 0.24 s 降到每步平均 24 ms；方案一的 5–14 ms 降到 1 ms 以下。
- 不解决的：影子只采到每 $$k$$ 步的权重，是同一条轨迹的稀疏采样；diffusers 的 `get_decay` 按 `step()` 的调用次数算调度，降频调用时 $$(1+s)/(10+s)$$ 的 $$s$$ 变成真实步数的 $$1/k$$，衰减上升慢 $$k$$ 倍，要自己换算。

### 4. 方案四：只在保存 checkpoint 时算——做不到

EMA 是整条训练轨迹的加权和，$$\theta_\text{ema}(T) = \sum_{s \le T} (1-d)\,d^{\,T-s}\,\theta_s$$（忽略初值项），每一步的 $$\theta_s$$ 都要进去；保存 checkpoint 时手上只有当前这一步的 $$\theta_T$$，算不出来。能事后调整的办法要训练时多记东西：EDM2（Karras 等，CVPR 2024，*Analyzing and Improving the Training Dynamics of Diffusion Models*）的 post-hoc EMA 在训练时维护两份不同长度的 EMA、定期存快照，训练后再用这些快照拟合出任意长度的 EMA——每步仍要更新，只是把「衰减取多少」推迟到训练之后决定。

### 5. 现成的实现：torchtitan 的 `optim.ema`

torchtitan v0.5.0 自带方案一，默认关（`Optim.Config.ema` 是 `None`），FLUX 的几个配方也没有打开。要打开就写一个配方函数：

```python title="flux_ema_recipe.py：给 flux_dev 打开 EMA（按 v0.5.0 的配置类写，没有实跑）"
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.optim import EMA
from torchtitan_recipes.models.flux import flux_dev


def flux_dev_ema():
    config = flux_dev()
    # !ref emacfg
    config.optim.ema = EMA.Config(decays=[0.9999], half_life_fractions=[0.05])
    config.checkpointer = CheckpointManager.Config(
        interval=1000,
        # !ref lastfull
        last_save_model_only=False,
    )
    return config
```

[`EMA.Config`](#emacfg) 里每写一个数就多维护一份影子，两个列表至少填一个。上面这份配置在每张卡上的状态、怎样更新、存到哪里：

![torchtitan optim.ema 的状态：两份影子、每步的更新与 checkpoint 里的键](/img/in-post/diffusion-training-objective-system-costs-titan-ema.svg)

更新在优化器与学习率调度器之后，每份影子一条 `_foreach_lerp_`：

```python title="torchtitan/components/optim/ema.py：EMA.step 与 _update_group（v0.5.0，节选）"
def step(self, current_step: int) -> None:
    elapsed = current_step - self.start_step
    if elapsed <= 0 or elapsed % self.update_every_n_steps != 0:
        return
    # !ref numup
    num_updates = elapsed // self.update_every_n_steps + self.step_bias
    self._update(num_updates)

def _decays_at(self, num_updates: int) -> list[float]:
    return self.decays + [
        # !ref half
        2.0 ** (-1.0 / (f * num_updates)) for f in self.half_life_fractions
    ]

# _update_group：decays 与 ema_keys 一一对应
for key, decay in zip(self.ema_keys, decays):
    ema_params = [ema_opt.state[t]["ema_params"][key] for t in tensors]
    torch._foreach_lerp_(ema_params, tensors, 1.0 - decay)
```

**说明**：

1. **`decays` 是固定衰减，从第一步起就是这个值**，没有 diffusers 那样的爬升。从随机初始化开始训、取 0.9999 时，30,000 步以后影子里还有 $$0.9999^{30000} = 5.0\%$$ 是初始权重。
2. **[`half_life_fractions`](#half) 让窗口跟着步数长**：填 $$f$$，第 $$n$$ 次更新的衰减是 $$2^{-1/(f n)}$$，即最近 $$f n$$ 次更新占影子的一半左右，窗口约 $$f n / \ln 2$$。第一次更新的衰减是 $$2^{-20} \approx 10^{-6}$$（$$f = 0.05$$），初始权重立刻被冲掉。diffusers 默认的 $$(1+s)/(10+s)$$ 窗口是 $$n/9$$，相当于 $$f \approx 0.077$$。
3. **[更新次数](#numup)由当前步数算出来，不另存计数器**，所以恢复训练时不会像 diffusers 漏掉 `optimization_step` 那样从头开始。`update_every_n_steps` 就是方案三的降频，`half_life_fractions` 按更新次数自动换算；固定衰减仍要自己取 $$d^k$$。
4. **每多一份影子，每卡多 5.54 GiB、每步多约 5.3 ms**，checkpoint 多 44.3 GiB。

| 第 $$n$$ 步 | 固定 0.9999：衰减 / 初值还占 | `half_life_fractions=[0.05]`：衰减 / 窗口 | diffusers 默认调度：衰减 / 窗口 |
|---:|---|---|---|
| 1,000 | 0.9999 / 90.5% | 0.98623 / 约 73 步 | 0.99108 / 约 112 步 |
| 10,000 | 0.9999 / 36.8% | 0.99861 / 约 722 步 | 0.99910 / 约 1,112 步 |
| 30,000 | 0.9999 / 5.0% | 0.99954 / 约 2,165 步 | 0.99970 / 约 3,334 步 |

Table: 三种衰减设置在训练不同阶段的窗口（窗口取 1/(1−d)，按公式计算）

使用时有四处容易出错：

- **中途才打开 EMA**：旧 checkpoint 里没有 `ema` 的键，加载会失败。第一次恢复设 `exclude_from_loading=["ema"]`，影子从加载的权重重新开始；之后必须去掉，否则每次恢复都丢掉积累的平均。
- **最后一步**：checkpointer 默认 `last_save_model_only=True`，最后一步只写模型权重，不含 EMA。要么像上面那样设成 [`False`](#lastfull)，要么从中间的 checkpoint 导出。
- **导出**：`scripts/checkpoint_conversion/convert_ema_to_hf.py` 用 `--ema_key decay_0p9999` 选一份影子写成 Hugging Face 格式。
- **训练中的验证用的仍是训练权重**：`FluxValidator` 没有把影子换进模型的代码，要看 EMA 的效果得导出后再生成。

`offload_to_cpu=True` 把影子放进 pinned 主机内存，更新时按最多 128 MiB 一块搬上卡、混合、再搬回，卡上不必放下整份影子，比 diffusers 的 `--offload_ema` 省显存。它的文档字符串写明是给 GH200 的 [NVLink-C2C](# "tip: GH200 里 Grace CPU 与 Hopper GPU 之间的互连，双向总带宽 900 GB/s，远高于 PCIe。") 准备的：计算流要等最后一块参数读完才继续，在 PCIe 上，第 2 节算的 0.24 s 大部分仍然算进每一步（由源码推出，没有实测）。

### 6. checkpoint 与恢复

| 内容 | 每参数字节 | 11.9B DiT |
|---|---:|---:|
| 模型（fp32 分片参数） | 4 | 44.3 GiB |
| Adam 的两个矩 | 8 | 88.7 GiB |
| 合计（无 EMA） | 12 | 133 GiB |
| EMA 影子 | 4 | 44.3 GiB |
| 合计（有 EMA） | 16 | 177 GiB |

Table: 11.9B DiT 的 checkpoint 大小（按每参数字节数估算）

**说明**：

1. **EMA 让每个 checkpoint 大三分之一**，写盘时间与存储按比例涨；只保留 EMA 权重做发布时，导出的是 bf16 的 22 GiB。
2. **diffusers 恢复时要带上 `optimization_step`**：`EMAModel.state_dict()` 里有它，`save_pretrained` 把它写进模型配置，`load_model_hook` 读回来；漏了它，衰减调度从 0 重新开始：恢复后第一步影子被当前权重整个覆盖（$$s \le 0$$ 时 `get_decay` 返回 0），之前积累的平均全部丢掉，之后衰减按 $$(1+s)/(10+s)$$ 从头长起来。
3. diffusers 只在 main process 写 EMA（`save_pretrained` 先在主机上建一份完整的 fp32 模型再拷入影子）；分片的影子要像模型一样由每个 rank 写自己的那一片，torchtitan 就是这样，换卡数恢复时影子与参数一起重分片。

### 7. 小结

- EMA 放卡上并与 FSDP 同样分片：每卡 5.54 GiB、每步 5–14 ms，是 8 卡 FSDP 下唯一放得下又几乎不花时间的放法。
- 放 CPU 省的是前向反向期间的显存，更新时卡上仍要整个影子；完整副本每步往返 PCIe 约 1.9 s，不可取。降频把带宽与 PCIe 降到 $$1/k$$。
- EMA 不能只在保存 checkpoint 时算；它让 checkpoint 大三分之一；diffusers 恢复时要带上 `optimization_step`。
- torchtitan 的 `optim.ema` 是现成的分片 EMA，默认关；中途打开时第一次恢复要排除 `ema` 键，最后一步的 checkpoint 默认不含影子。

## 八、混合精度下的数值：时间步与 loss 的精度

### 1. 一步里每个张量的精度

| 张量 | torchtitan FLUX | Megatron-Bridge FLUX | Megatron-Bridge Wan | diffusers FLUX 脚本 |
|---|---|---|---|---|
| 抽 $$\sigma$$ | fp32 | fp32 | fp32 | 1000 档，按 latent 的 dtype 取（bf16） |
| 加噪计算 | fp32（fp32 的 $$\sigma$$ × bf16 的 latent，类型提升） | fp32，再转 bf16 | fp32，再转 bf16 | bf16 |
| 进模型的时间步 | bf16（FSDP 根模块转换输入） | bf16（`.to(dtype) / 1000`） | bf16（`.to(torch.bfloat16)`） | bf16（模型里 `timestep.to(hidden_states.dtype)`） |
| 目标 $$\epsilon - x_0$$ | bf16 | fp32 | fp32 | bf16 |
| loss | fp32，求和后除以全局元素数 | fp32 | fp32 | fp32 |

Table: 一步训练里各张量的精度（按源码）

### 2. 时间步进模型前都变成了 bf16

四条路径的时间步，最后都以 bf16 进入时间步嵌入：torchtitan 对整个 DiT 调了 `fully_shard(self, mp_policy=...)`，混合精度策略默认 `cast_forward_inputs=True`，根模块前向前把所有浮点输入（包括 `timesteps`）转成 `param_dtype`；diffusers 的 `FluxTransformer2DModel` 在 forward 里写了 `timestep = timestep.to(hidden_states.dtype) * 1000`；Megatron-Bridge 的两个适配器显式转换，Wan 那一处还留着注释：

```python title="src/megatron/bridge/diffusion/models/wan/flow_matching/flow_matching_pipeline_wan.py：WanAdapter.prepare_inputs（v0.8.0，节选）"
# NOTE: investigate the affect of bf16 timesteps on embedding precision
# CRITICAL: Keep timesteps in fp32 for embedding precision
# timesteps = timesteps.float()  # NOT bf16!
timesteps = timesteps.to(torch.bfloat16)
```

bf16 有 8 位有效数字（7 位尾数加隐含位），能表示多细可以直接数：

| 范围 | 相邻 bf16 值的间距 | 这一段有几个值 |
|---|---:|---:|
| $$\sigma \in [0.5, 1)$$ | $$2^{-8} = 0.0039$$ | 128 |
| $$\sigma \in [0.25, 0.5)$$ | $$2^{-9} = 0.0020$$ | 128 |
| 0–1000 刻度的时间步，$$[512, 1000]$$ | 4 | 123 |
| 0–1000 刻度的时间步，$$[256, 512)$$ | 2 | 128 |

Table: bf16 表示时间步的分辨率

**说明**：

1. **模型看到的时间步与加噪用的 $$\sigma$$ 不一致**：torchtitan 与 Megatron-Bridge 用 fp32 的 $$\sigma$$ 加噪，告诉模型的却是舍入后的值；$$\sigma \in [0.5, 1)$$ 时差最多 $$2^{-9} \approx 0.002$$。例：$$\sigma = 0.997$$ 舍入成 0.99609375。0–1000 的整数时间步转成 bf16 只剩 507 个不同的值。
2. **时间步嵌入的高频通道受影响最大**：FLUX 的嵌入先乘 1000 再取 $$\cos(1000\,t\,f_j)$$，最高频 $$f_0 = 1$$ 的通道里，两个相邻 bf16 值的相位差 $$1000 \times 2^{-8} = 3.9$$ 弧度，介于其间的 $$t$$ 无法表示。嵌入本身在 fp32 里算（`t[:, None].float()`），但输入已经舍入过了。
3. **改成 fp32 几乎不花钱**：时间步每样本一个数。torchtitan 可以在 `FluxModel._apply_fsdp` 里给根模块单独一份 `mixed_precision_policy(..., cast_forward_inputs=False)`，四个输入投影和各个 block 自己也是 `fully_shard` 过的，会各自转换输入；Megatron-Bridge 删掉那一行 `.to(torch.bfloat16)`。这对训练质量的影响源码里没有答案，需要实验；系统上能确定的只是这个不一致存在，而且三个框架都有。

### 3. loss 用 fp32 算

三个框架都在算 loss 前把预测与目标升到 fp32：

```python title="torchtitan/components/loss.py：mse_loss（v0.5.0）"
@local_compile("loss", batch_invariant=False)
def mse_loss(pred: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """MSE loss with sum reduction for Transformer models training."""
    return torch.nn.functional.mse_loss(
        pred.float(), labels.float().detach(), reduction="sum"
    )
```

Megatron-Bridge 的 `compute_loss` 是 `mse_loss(model_pred.float(), target.float(), reduction="none")`，diffusers 的脚本是 `(weighting.float() * (model_pred.float() - target.float()) ** 2)`。

**说明**：

1. **求和的项数很多**：torchtitan 每卡把 $$32 \times 16{,}384 = 524{,}288$$ 个平方误差加成一个数。不升精度时，每一项 $$(\hat v - v)^2$$ 在 bf16 里算，求和的结果也要舍入回 bf16：和在 $$10^5$$ 量级时 bf16 的间距是 1024 或 2048，loss 本身只剩 8 位有效数字（相对误差最多约 0.2%）。升到 fp32 后两处都是 24 位有效数字。
2. **升精度救不回已经舍入的目标**：torchtitan 与 diffusers 的目标是两个 bf16 相减的 bf16 结果，相对舍入误差最多 $$2^{-9} \approx 0.2\%$$，`.float()` 只是把它原样放大成 fp32；Megatron-Bridge 用 fp32 的噪声与 `latents.float()` 相减，目标是 fp32。
3. **梯度的规约也是 fp32**：torchtitan 的 `precision.reduce_dtype` 默认 `float32`（可选 `bfloat16`），Megatron-Bridge 的 Wan 配方 `grad_reduce_in_fp32=True`，这一点与 LLM 训练相同（[《浮点格式、数值稳定性与混合精度》](/floating-point-formats-and-mixed-precision.html)）。

### 4. 加权与检查的开销

**1、`sigma_sqrt` 的权重在 bf16 里算。**diffusers 的 FLUX 脚本用 latent 的 dtype 取 $$\sigma$$，`(sigmas**-2.0).float()` 先在 bf16 里求 $$\sigma^{-2}$$ 再升精度；$$10^6$$ 在 bf16 的范围内，但只有 8 位有效数字。第四章已经说明这个权重在系统上更大的问题是有效样本数。

**2、Megatron-Bridge 每个 micro-batch 有十几次 GPU 同步。**`FlowMatchingPipeline.step` 在算完 loss 后做 `if torch.isnan(average_weighted_loss) or average_weighted_loss > 100: raise ValueError(...)`，再往 `metrics` 字典里放 11 个 `.item()`。每个 `.item()` 都要 CPU 等 GPU 把前面的活做完，CPU 就不能提前把下一个 micro-batch 的 kernel 排进队列。Wan 一个 micro-batch 要几秒，这点等待看不出来；FLUX 配方 micro-batch 为 1，2 卡 TP2 上一个 1024² 样本约 0.28 s、256² 约 0.05 s（按公式估算），同步点之间的空隙就不再可以忽略。`> 100` 这个阈值对加权后的 loss 生效，Wan 的权重最大 $$1 + 2.5 = 3.5$$，相当于未加权的 MSE 至少超过 28 才报错。

### 5. 小结

- 三个框架都把时间步以 bf16 送进模型，$$\sigma \in [0.5, 1)$$ 只有 128 个可表示的值，与 fp32 加噪的 $$\sigma$$ 最多差 0.002；改成 fp32 几乎不花钱，质量影响要实验。
- loss 一律升到 fp32 再求和；目标在 torchtitan 与 diffusers 里是 bf16 相减的结果，Megatron-Bridge 是 fp32。

## 九、实现对照与练习

### 1. 实现对照

| 机制 | torchtitan v0.5.0（flux） | Megatron-Bridge v0.8.0（FLUX / Wan） | diffusers v0.44.0（训练脚本） |
|---|---|---|---|
| 时间步分布 | 均匀，`torch.rand` | logit-normal；每个 micro-batch 以 10% / 20% 概率整批改均匀；Wan 再 shift 2.5（微调：均匀、shift 3） | `--weighting_scheme`：默认均匀，可选 logit-normal、mode；离散成 1000 档 |
| loss 加权 | 无 | FLUX 关；Wan $$1 + s\,\sigma$$ | `sigma_sqrt`、`cosmap` 或无 |
| 每步独立的 $$\sigma$$ | 每样本一个 | FLUX：每样本一个，各 DP rank 相同<br/>Wan：一包一个 | 每样本一个 |
| 各 rank 的随机数 | 各 DP rank 不同；各 CP rank 也不同，开 CP 要改 | 各 DP rank 默认相同（`data_parallel_random_init=False`） | 由 accelerate 的种子设置决定 |
| CFG 置空 | 数据加载器，逐样本逐编码器，$$p = 0.447$$，空字符串 | FLUX：适配器里整批全零，默认关；Wan：无 | SDXL 等脚本 `--proportion_empty_prompts`，空字符串 |
| EMA | `optim.ema`，默认关：固定衰减或半衰期调度，与 FSDP 同样分片，可 offload | 无 | `EMAModel`：0.9999，`(1+s)/(10+s)` 调度，foreach、offload、ZeRO-3 收齐 |
| 进模型的时间步 | bf16（FSDP 转换输入） | bf16（显式转换） | bf16（模型里转换） |
| loss 精度 | fp32，sum 后除以全局元素数 | fp32 | fp32 |

Table: 扩散训练目标相关机制在三个框架里的实现对照

### 2. 练习：扩散训练目标的账本脚本

第三、四、六、七章的数字都可以用下面的脚本重算，只用 Python 标准库，在任何机器上都能跑。改 `PARAMS`、`GPUS`、`STEP_S` 与两个带宽，就能换成自己的模型和卡。

```python title="diffusion_objective_ledger.py：时间步分布、loss 加权、EMA 与 bf16 时间步的账（按公式估算）"
import math
import random
import struct

GiB = 2**30
PARAMS, GPUS, STEP_S = 11.9e9, 8, 3.78   # DiT 参数量、FSDP 卡数、一步秒数
HBM, PCIE = 3.35e12, 50e9                # H100 HBM 峰值带宽；PCIe 有效带宽，单向
rng = random.Random(0)


def shift(u, s):
    return s * u / (1 + (s - 1) * u)


def logit_normal(m, std):
    return 1 / (1 + math.exp(-rng.gauss(m, std)))


def mode(scale=1.29):
    u = rng.random()
    y = 1 - u - scale * (math.cos(math.pi * u / 2) ** 2 - 1 + u)
    return min(1.0, max(0.0, y))


def mixed(base, ratio, s):
    """Megatron-Bridge：以 ratio 的概率改用均匀，再 shift。"""
    u = rng.random() if rng.random() < ratio else base()
    return shift(u, s)


SCHEMES = {
    "均匀": lambda: rng.random(),
    "logit-normal(0, 1)": lambda: logit_normal(0, 1),
    "mode 1.29": mode,
    "MB FLUX": lambda: mixed(lambda: logit_normal(0, 1), 0.1, 1.0),
    "MB Wan 预训练": lambda: mixed(lambda: logit_normal(0, 1.5), 0.2, 2.5),
    "MB Wan 微调": lambda: shift(rng.random(), 3.0),
}


def sigma_table(n=200_000):
    print("取法                  P(σ<0.1)  P(σ>0.9)  中位数")
    for name, draw in SCHEMES.items():
        xs = sorted(draw() for _ in range(n))
        lo = sum(x < 0.1 for x in xs) / n
        hi = sum(x > 0.9 for x in xs) / n
        print(f"{name:<20} {lo:8.3f} {hi:9.3f} {xs[n // 2]:7.3f}")


def kish(ws):
    s = sum(ws)
    s2 = sum(w * w for w in ws)
    return s * s / s2


def weight_table(batch=256):
    grid = [k / 1000 for k in range(1, 1001)]           # 1000 档等距 σ
    wan = [SCHEMES["MB Wan 预训练"]() for _ in range(200_000)]
    rows = {
        "sigma_sqrt": [1 / x**2 for x in grid],
        "cosmap": [2 / (math.pi * (1 - 2 * x + 2 * x * x)) for x in grid],
        "1 + 2.5σ（Wan 预训练）": [1 + 2.5 * x for x in wan],
    }
    for name, ws in rows.items():
        r = kish(ws) / len(ws)
        print(f"{name:<24} B_eff/B = {r:.4f}，batch {batch} → {batch * r:.1f}")


def ema_table():
    full = PARAMS * 4
    shard = full / GPUS
    print(f"EMA 影子：完整 {full / GiB:.1f} GiB，分片 {shard / GiB:.2f} GiB")
    ways = (("_foreach_lerp_", 12), ("diffusers foreach", 24),
            ("diffusers 逐张量", 32))
    for name, bpp in ways:
        t1 = PARAMS / GPUS * bpp / HBM
        print(f"  {name:<18} 分片 {t1 * 1e3:5.1f} ms（{t1 / STEP_S:.2%}），"
              f"不分片 {t1 * GPUS * 1e3:5.0f} ms（{t1 * GPUS / STEP_S:.1%}）")
    for name, size in (("分片", shard), ("完整", full)):
        t = 2 * size / PCIE
        print(f"  offload 往返（{name}）{t:.3f} s，占一步 {t / STEP_S:.1%}")
    print(f"  checkpoint：{PARAMS * 12 / GiB:.0f} → {PARAMS * 16 / GiB:.0f} GiB")
    for s in (10_000, 30_000, 89_990):
        d = min((1 + s) / (10 + s), 0.9999)
        print(f"  第 {s} 步：衰减 {d:.5f}，窗口约 {1 / (1 - d):.0f} 步")


def bf16(x):
    """fp32 → bf16，就近舍入到偶数。"""
    a = struct.unpack("<I", struct.pack("<f", x))[0]
    a = ((a + 0x7FFF + ((a >> 16) & 1)) >> 16) << 16
    return struct.unpack("<f", struct.pack("<I", a))[0]


def bf16_table():
    vals = {bf16(k / 1_000_000) for k in range(500_000, 1_000_000)} - {1.0}
    print(f"[0.5, 1) 里的 bf16 值：{len(vals)} 个；0.997 → {bf16(0.997)}")
    ints = {bf16(float(k)) for k in range(1001)}
    print(f"0–1000 的整数时间步转 bf16 后：{len(ints)} 个不同的值")


if __name__ == "__main__":
    sigma_table()
    weight_table()
    ema_table()
    bf16_table()
```

可以试这几件事：

1. 把 `SCHEMES` 里 Wan 预训练的 logit 标准差从 1.5 改成 1.0、shift 从 2.5 改成 1.0，看 $$P(\sigma > 0.9)$$ 怎样变；
2. 在 `weight_table` 里把 `grid` 换成 `[rng.random() for _ in range(200_000)]`（连续的均匀 $$\sigma$$），看 `sigma_sqrt` 的有效样本比例是变好还是变坏，为什么；
3. 把 `PARAMS` 换成 Wan2.1-14B 的 14.3B、`GPUS` 换成 8、`STEP_S` 换成 8.2（一个 720p 81 帧样本、8 卡、全量重算），重算 EMA 的显存与每步时间；
4. 把 `ema_table` 里的衰减调度换成 warmup 版 $$1 - (1 + s)^{-2/3}$$，比较 30,000 步时的窗口。

### 3. 实践建议

有 GPU 的读者，可以把这几章的账量出来：

1. **diffusers 的 EMA**：在 `examples/text_to_image/train_text_to_image.py` 上分别跑不加 `--use_ema`、加 `--use_ema`、再加 `--foreach_ema`、再加 `--offload_ema`，用 `torch.cuda.max_memory_allocated()` 与每步时间对照第六、七章的表（模型换成 UNet，按它的参数量重算）；
2. **torchtitan 的分片 EMA**：用第七章第 5 节的 `flux_dev_ema` 配方跑，与 `flux_dev` 对照每卡多出的显存和每步时间，再把 `offload_to_cpu` 打开看每步多花多少；
3. **按 $$\sigma$$ 分桶的 loss**：给 torchtitan 写一个自己的模型子类，在 `preprocess_inputs` 返回的第四项（loss 的其余参数）里带上 `timesteps`，再写一个 loss 组件用 `reduction="none"` 按它分 10 个桶记均值与方差，画出第四章第 1 节的那条曲线；
4. **Megatron-Bridge 各 DP rank 的 $$\sigma$$**：在 4 个 DP 组上跑 FLUX 配方，在 `sample_timesteps` 里打印每个 rank 的 `sigma`，再打开 `rng.data_parallel_random_init` 对照。

## 十、本文小结

1. **扩散训练的三样附加项都不改 FLOP 账**：时间步与噪声、CFG 置空、EMA 各自的代价分别记在 loss 方差、数据管线和字节上。
2. **时间步取法决定 loss 方差里扩散独有的那一项**：logit-normal(0, 1) 把两端 10% 区间的样本从各 10% 降到各 1.4%，Wan 预训练配方的 shift 让 20% 的样本落在 $$\sigma > 0.9$$。**要平均这一项靠的是独立的 $$\sigma$$ 个数**：torchtitan 每样本一个（256），Megatron-Bridge 默认各 DP rank 种子相同、扩 DP 时独立个数不随 DP 增长，Wan 一包只有一个。
3. **loss 加权按 Kish 有效样本数折算**：有界权重（`cosmap`、$$1 + s\,\sigma$$）只损失 4%–7%；`sigma_sqrt` 在 1000 档离散 $$\sigma$$ 上把 256 个样本变成不到 1 个。
4. **CFG 置空不改算量，改的是替代物从哪来**：torchtitan 逐样本逐编码器、以 0.447 的概率换成空字符串（20% 两路都空），空文本照样过编码器；Megatron-Bridge 的 FLUX 默认不置空、打开时整批换成全零张量，Wan 不置空、推理用负向提示词。预先算好时存一份空文本的嵌入。
5. **EMA 多一份 fp32 权重**：11.9B 参数 44.3 GiB，与 FSDP 同样分片时每卡 5.54 GiB、每步 5–14 ms；每卡完整副本放不进 torchtitan 默认配置的 80 GB 卡。放 CPU 每步往返 PCIe（完整副本约 1.9 s），降频把带宽降到 $$1/k$$，**只在保存时算做不到**。checkpoint 大三分之一。torchtitan 的 `optim.ema` 是现成的分片实现，默认关；Megatron-Bridge 没有；diffusers 恢复时要带 `optimization_step`。
6. **混合精度下，时间步在三个框架里都以 bf16 进模型**，$$[0.5, 1)$$ 只有 128 个可表示的值，与加噪用的 fp32 $$\sigma$$ 最多差 0.002；loss 一律升到 fp32 求和。

## 十一、自测

1. torchtitan `flux_dev` 一步有几个独立的时间步？换成 Megatron-Bridge 的 FLUX 配方、扩到 8 卡（TP2、DP4）、全局 batch 16、micro-batch 1，又有几个？为什么？

   <details markdown="1">
   <summary>答案</summary>
   torchtitan：8 卡 × 每卡 32 = 256，每样本一个 `torch.rand`，各 DP rank 的种子不同。Megatron-Bridge：每个 DP rank 做 16 / 4 = 4 次累积，每次抽一个 $$\sigma$$；默认 `data_parallel_random_init=False`，各 DP rank 的默认 CUDA 生成器种子相同，同一次累积里 4 个 rank 抽到同一个 $$\sigma$$（噪声也相同），所以只有 4 个。详见[第四章](#四时间步采样的系统代价loss-方差加权与-batch)。
   </details>

2. 一个 batch 有 4 个样本，$$\sigma = 0.002, 0.3, 0.6, 0.9$$，用 `sigma_sqrt` 加权，Kish 有效样本数是多少？换成 `cosmap` 呢？

   <details markdown="1">
   <summary>答案</summary>
   `sigma_sqrt`：$$w = 250{,}000,\ 11.1,\ 2.78,\ 1.23$$，$$\sum w \approx 250{,}015$$，$$\sum w^2 \approx 6.25 \times 10^{10}$$，$$B_\text{eff} \approx 1.0001$$，四个样本只顶一个。`cosmap`：$$w = 2/(\pi(1 - 2\sigma + 2\sigma^2))$$，分别约 0.64、1.10、1.22、0.78，$$\sum w = 3.74$$，$$\sum w^2 = 3.72$$，$$B_\text{eff} \approx 3.8$$。详见[第四章](#四时间步采样的系统代价loss-方差加权与-batch)。
   </details>

3. Megatron-Bridge 的 Wan 预训练用 logit-normal(0, 1.5)、shift 2.5。$$u = 0.5$$ 和 $$u = 0.9$$ 各对应多大的 $$\sigma$$？一个包里装了 20 段低分辨率视频，这一步有几个独立的 $$\sigma$$？

   <details markdown="1">
   <summary>答案</summary>
   $$\sigma = 2.5u / (1 + 1.5u)$$：$$u = 0.5$$ 时 $$1.25 / 1.75 = 0.714$$；$$u = 0.9$$ 时 $$2.25 / 2.35 = 0.957$$。打包后的 batch 维是 1，`sample_timesteps` 只抽一个 $$\sigma$$，20 段视频共用它（权重 $$1 + 2.5\sigma$$ 也相同），独立的 $$\sigma$$ 只有 1 个。详见[第三章](#三时间步的取法均匀logit-normalmode-与-shift)与[第四章](#四时间步采样的系统代价loss-方差加权与-batch)。
   </details>

4. torchtitan 的两个文本编码器各以 0.447 的概率置空。一个全局 256 样本的 batch，期望有多少个样本两路都空、多少个只空一路？这些样本比普通样本少花算力吗？

   <details markdown="1">
   <summary>答案</summary>
   两路都空 $$0.447^2 = 0.200$$，约 51 个；只空一路 $$2 \times 0.447 \times 0.553 = 0.494$$，约 127 个。不少花：空字符串的 512 个 token 照样过 T5-XXL（编码器不接 attention mask），DiT 也照样一次前向一次反向。详见[第五章](#五cfg-置空在哪决定换成什么)。
   </details>

5. 给 Wan2.1-14B（14.3B 参数）加 EMA，在 8 卡上与 FSDP 同样分片。每卡多占多少显存？用 `_foreach_lerp_` 每步多花多少时间（按 HBM 3.35 TB/s）？每卡完整副本呢？

   <details markdown="1">
   <summary>答案</summary>
   完整影子 $$14.3\text{B} \times 4 = 57.2$$ GB = 53.3 GiB，分片每卡 6.66 GiB。每卡 1.79B 参数 × 12 字节 = 21.5 GB，约 6.4 ms；完整副本每卡 53.3 GiB，更新 171.6 GB 约 51 ms。Wan 一步约 8.2 s（含全量重算），时间都可以忽略，但完整副本的 53 GiB 显存在 80 GB 的卡上放不下训练状态与激活。详见[第六章](#六ema-的账显存与每步更新)。
   </details>

6. diffusers 的 `EMAModel` 默认 `decay=0.9999`、不开 warmup。第 9,000 步时实际用的衰减是多少？影子大约平均最近多少步？为什么恢复训练时必须带上 `optimization_step`？

   <details markdown="1">
   <summary>答案</summary>
   `get_decay` 里 $$s = 9{,}000 - 0 - 1 = 8{,}999$$，衰减 $$(1 + s)/(10 + s) = 9{,}000 / 9{,}009 = 0.99900$$，没碰到 0.9999 的上限；窗口 $$1/(1 - d) = 9{,}009/9 \approx 1{,}001$$ 步。调度只看 `optimization_step`：丢了它就从 0 开始，第一步 `get_decay` 返回 0，影子被当前权重整个覆盖，之后衰减按 $$(1+s)/(10+s)$$ 从 0.18 重新爬升。详见[第六章](#六ema-的账显存与每步更新)与[第七章](#七ema-放在哪卡上cpu降频与-checkpoint)。
   </details>

7. torchtitan 训练时 $$\sigma = 0.6$$ 的一个样本，加噪用的 $$\sigma$$ 与模型看到的时间步各是什么精度、差多少？为什么？

   <details markdown="1">
   <summary>答案</summary>
   加噪用 fp32 的 0.6（`torch.rand` 的结果，fp32 乘 bf16 的 latent 提升成 fp32）；模型看到的是 FSDP 根模块按 `cast_forward_inputs=True` 转成 bf16 的值。0.6 在 $$[0.5, 1)$$ 里，bf16 间距 $$2^{-8}$$，0.6 舍入成 0.6015625，差 0.0016。详见[第八章](#八混合精度下的数值时间步与-loss-的精度)。
   </details>

[^q0]: 时间步取法不改 FLOP 账，改的是 loss 方差里扩散独有的一项：不同 $$\sigma$$ 的平均 loss 不同（$$\sigma \to 0$$ 时看不见噪声、$$\sigma \to 1$$ 时看不见 $$x_0$$）。logit-normal(0, 1) 让 $$\sigma$$ 落在 $$[0, 0.1)$$、$$(0.9, 1]$$ 的概率从均匀的各 10% 降到各 1.4%，Megatron-Bridge 的 Wan 预训练（logit-normal(0, 1.5)、20% 均匀、shift 2.5）让 20% 的样本落在 $$\sigma > 0.9$$。平均这一项靠一步里独立的 $$\sigma$$ 个数：torchtitan `flux_dev` 每样本一个、各 DP rank 种子不同，256 个；Megatron-Bridge 每个 micro-batch 一个，默认各 DP rank 种子相同，扩 DP 时独立个数不随 DP 增长；Wan 打包后一包只有一个。loss 加权按 Kish 有效样本数 $$(\sum w)^2 / \sum w^2$$ 折算：`cosmap` 与 $$1 + s\,\sigma$$ 损失 4%–7%，`sigma_sqrt` 在 1000 档离散 $$\sigma$$ 上只剩 0.25%（256 个样本顶 0.64 个）。batch 要按独立的 $$\sigma$$ 个数与 $$B_\text{eff}$$ 来定，而不是按样本数。详见[第三章](#三时间步的取法均匀logit-normalmode-与-shift)与[第四章](#四时间步采样的系统代价loss-方差加权与-batch)。

[^q1]: torchtitan 在数据加载器里决定：每个样本的 T5、CLIP 各以 0.447 的概率换成空字符串的 token（两路都空 20%），空文本照样过编码器，不省算力；预先算好时存一份空文本的嵌入（约 4 MiB）加载时替换。Megatron-Bridge 的 FLUX 在训练步的适配器里按 micro-batch 决定，换成 `torch.zeros_like` 全零张量（与空文本的嵌入不同），但 `FluxForwardStep` 传 `cfg_dropout_prob=0.0`，默认不置空——FLUX.1-dev 是 guidance 蒸馏模型，微调用 guidance 标量；Wan 不置空，推理的 CFG 用负向提示词的 umT5 嵌入，代价在推理的两次前向。diffusers 的 SDXL 脚本在建缓存时把 caption 换成空字符串，之后每轮固定。详见[第五章](#五cfg-置空在哪决定换成什么)。

[^q2]: EMA 影子是一份 fp32 权重：11.9B × 4 字节 = 44.3 GiB。用 FSDP2 分片后的参数构造时影子同样分片，每卡 5.54 GiB；diffusers 脚本那样从完整模型构造时每卡 44.3 GiB，加上 torchtitan 默认配置约 36.4 GiB 的峰值超过 80 GB。每步更新是逐元素运算，按带宽记：分片时每卡 1.49B 参数，`_foreach_lerp_`（每参数 12 字节）5.3 ms、diffusers foreach（24 字节）10.7 ms、逐张量（32 字节）14.2 ms，不到一步 3.78 s 的 0.4%；不分片时 ×8。应当放卡上并与 FSDP 同样分片；放 CPU 只省前向反向期间的显存，更新时卡上仍要整个影子，完整副本每步 PCIe 往返约 1.9 s；可以每 $$k$$ 步更新一次、衰减取 $$d^k$$。只在保存 checkpoint 时算做不到：EMA 是整条轨迹的加权和，每步的权重都要进去。EMA 让 checkpoint 从 133 GiB 变成 177 GiB，diffusers 恢复时要带 `optimization_step`。torchtitan 有现成的分片实现 `optim.ema`（默认关），Megatron-Bridge 没有 EMA。详见[第六章](#六ema-的账显存与每步更新)与[第七章](#七ema-放在哪卡上cpu降频与-checkpoint)。

[^q3]: 抽 $$\sigma$$ 在 torchtitan 与 Megatron-Bridge 里是 fp32，diffusers 的 FLUX 脚本按 latent 的 dtype（bf16）取；加噪在 torchtitan 是 fp32（类型提升）、Megatron-Bridge 是 fp32 再转 bf16、diffusers 是 bf16；进模型的时间步三个框架都是 bf16（FSDP 的 `cast_forward_inputs`、适配器的 `.to(bf16)`、模型里的 `.to(hidden_states.dtype)`），$$[0.5, 1)$$ 只有 128 个可表示的值，与加噪用的 fp32 $$\sigma$$ 最多差 0.002，0–1000 的整数时间步转 bf16 只剩 507 个值；目标在 torchtitan 与 diffusers 是 bf16 相减（相对误差最多 0.2%），Megatron-Bridge 是 fp32；loss 一律升到 fp32 再求和（torchtitan 每卡 52 万项求和后除以全局元素数）。详见[第八章](#八混合精度下的数值时间步与-loss-的精度)。

[^q4]: 三样：每样本一个时间步（`torch.rand`，fp32）、一份与 latent 同形状的高斯噪声（256² 时每卡 1 MiB bf16）、每个文本编码器一次是否置空的硬币（数据加载器里）。生成它们几乎不花时间。同一个样本被 TP、CP 切到的几张卡必须抽到同样的 $$t$$ 与噪声，不同 DP rank 应抽到不同的值。torchtitan 的种子按 CP、DP 两类维度都加了偏移：各 DP rank 不同是对的，打开 CP 后同一样本的各段也抽到不同的 $$t$$，要自己改；Megatron-Bridge 默认只按 PP rank 区分，`data_parallel_random_init` 默认关，各 DP rank 同一步抽到同样的 $$\sigma$$ 与噪声。详见[第二章](#二一步训练多出的随机量时间步噪声与置空)。
