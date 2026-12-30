---
layout: post
series: multimodal-training-infra
title: "多模态与生成模型训练（07）：评测与训练中的采样——生成模型的评测是一次推理"
subtitle: "Evaluation and In-Training Sampling: Evaluating a Generative Model Is an Inference Job"
date: 2026-08-30
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：torchtitan v0.3.0 → v0.5.0，Megatron-Bridge v0.7.1 → v0.8.0，diffusers v0.40.0 → v0.44.0。torchtitan 这边有三处变化：`flux_dev` 不再自带 validator 与 checkpointer，要自己写进配方，命令行也不能改这些字段；验证生成的图每张一个文件名，不再互相覆盖；模型权重的 EMA 有了（默认关），但验证时不会换上去。

LLM 训练每隔几百步算一次验证集 loss：从验证集里取几十个 batch，做和训练一样的前向，不做反向，几秒到几十秒就结束，训练接着跑。这套做法搬到文生图模型上，只能完成一半：验证 loss 照样能算，但它说明不了生成的图好不好；要知道图好不好，得**真的生成图**——从纯噪声出发走 50 步去噪，开 [CFG](# "tip: Classifier-Free Guidance，无分类器引导：每步再跑一次空文本的前向，按强度合成两个预测") 时每步两次前向，再拿生成的图去算 [FID](# "tip: Fréchet Inception Distance：把生成图与真实图都过一遍 Inception-v3，比较两组 2048 维特征的均值与协方差，越小越好") 一类的指标。这就是一次推理任务，跑在训练的卡上，或者另找一组卡。

贯穿全篇的例子沿用[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)：torchtitan v0.5.0 的 `flux_dev` 配置，8 张 H100 用 [FSDP](# "tip: Fully Sharded Data Parallel，完全分片数据并行：参数、梯度、优化器状态都按卡切开，用到某层时再 all-gather 收齐。") 训 FLUX.1-dev，图像 256²，每卡每步 32 个样本，一步约 3.78 秒。`flux_dev` 不带验证，本文给它配上一组参数：每 1000 步验证一次，每次每卡读 12 个 batch、生成 50 张图（第三章）。本文的核心问题是：

> **torchtitan 训 FLUX 时每 1000 步验证一次、每卡生成 50 张图，一次验证相当于多少步训练的算力与时间？[^q0] 要算一次 FID 的话，在训练的卡上做要停多久，交给另一组卡做要多少卡？[^q1]**

> **生成模型的评测，算力几乎全花在生成上，指标本身（Inception、CLIP、检测器）不到万分之一。评测怎样放，就是一个推理任务怎样放：在训练卡上同步跑、存 checkpoint 交给另一组卡、或者只算不用生成的代理指标。**

## 一、总览

本文按**评测的代价从哪来、怎样把它挪开**来组织。第二章从 LLM 与 VLM 训练里的评测出发，说明扩散模型为什么还要生成；第三、四章拆开 torchtitan 的 validator，算出一次验证的账；第五章把账扩到 FID、CLIP score、GenEval、VBench 这些正式指标；第六章讲三种放法各把代价挪到哪；第七章回答生成时用哪份权重；第八章是练习。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：从「评测要生成」到一次验证的账、指标的账与三种放法
flowchart TB
    C2["<b>LLM、VLM 与扩散模型的评测（第二章）</b><br/>• LLM、VLM：验证 loss，几秒；VLM 另有基准题<br/>• 扩散模型：验证 loss 看不出图的好坏，要生成"]
    subgraph VAL["一次验证的账（第三、四章）"]
        direction TB
        C3["<b>torchtitan 的 validator（第三章）</b><br/>• 每 1000 步，12 个 batch，前 50 个样本生成图<br/>• Megatron-Bridge 的 FLUX、Wan 只算验证 loss"]
        C4["<b>一次验证的账（第四章）</b><br/>• 生成一张图 3.5 s，被 all-gather 卡住<br/>• 一次验证约 51 步训练，每 1000 步多 5%"]
        C3 -- "把两段换成秒" --> C4
    end
    C5["<b>指标的账（第五章）</b><br/>• FID、CLIP score、GenEval、VBench<br/>• 算力几乎全在生成，FID-10K 要 7.3 GPU 时"]
    C6["<b>三种放法（第六章）</b><br/>• 同步：训练停下等<br/>• 异步：存 checkpoint，另一组卡生成<br/>• 代理：只算验证 loss"]
    C7["<b>EMA 权重还是训练权重（第七章）</b><br/>• EMA 落后训练约 s/10 步<br/>• diffusers 的交换要搬 2 × 48 GB"]
    C8["<b>练习（第八章）</b><br/>• 评测账本脚本<br/>• 把 torchtitan 的验证改成异步"]
    C2 -- "扩散模型的验证要生成，看一个框架怎么做" --> C3
    C4 -- "从 400 张验证图到上万张的正式指标" --> C5
    C5 -- "这么贵的活放在哪" --> C6
    C6 -- "生成用哪份权重" --> C7
    C7 -- "全部公式写成代码" --> C8
    classDef why fill:#eceff1,stroke:#607d8b;
    classDef cost fill:#e3f2fd,stroke:#1565c0;
    classDef metric fill:#fff8e1,stroke:#f9a825;
    classDef place fill:#fff3e0,stroke:#b45309;
    classDef use fill:#e8f5e9,stroke:#2e7d32;
    class C2 why;
    class C3,C4 cost;
    class C5 metric;
    class C6,C7 place;
    class C8 use;
```

**说明**：

- **LLM、VLM 与扩散模型的评测**：LLM 与 VLM 的验证 loss 是一次前向，扩散模型的验证 loss 随时间步变化、看不出 CFG 与采样的问题，所以要生成（[第二章](#二llmvlm-与扩散模型的训练中评测)）。
- **torchtitan 的 validator**：读 validator 的源码，一次验证做了什么（[第三章](#三torchtitan-的-validator一次验证做了什么)）。
- **一次验证的账**：把一次验证换成训练步数（[第四章](#四一次验证相当于多少步训练)）。
- **指标的账**：FID、CLIP score、GenEval、VBench 这些正式指标要多少 GPU 时（[第五章](#五指标的算力账)）。
- **三种放法**：同步、异步、代理三种方案各把代价挪到哪（[第六章](#六三种放法)）。
- **EMA 权重还是训练权重**：生成时用哪份权重（[第七章](#七用-ema-权重还是训练权重生成)）。
- **练习**：账本脚本与异步验证的脚本（[第八章](#八练习)）。

### 1. 本篇的算例

| 算例 | 训练配置 | 训练中的评测 | 训练外的评测 |
|---|---|---|---|
| FLUX.1-dev（torchtitan v0.5.0 `flux_dev`，加上第三章的验证配置） | 8 × H100，FSDP 8，256²，每卡 32 个样本，一步约 3.78 s | 每 1000 步：验证 loss（12 个 batch）+ 每卡生成 50 张图 | `infer.py` 加载 checkpoint 生成 |
| FLUX.1-dev（Megatron-Bridge v0.8.0） | TP 2，GBS 16，1024² | 每 2000 步：验证 loss（32 个迭代） | `inference_flux.py` |
| Wan2.1-14B（Megatron-Bridge v0.8.0） | 8 × H100，TP 2、CP 4，GBS 1 | 每 2000 步：验证 loss（32 个迭代） | `inference_wan.py`，单卡 |
| Qwen3-VL-8B（Megatron-Bridge v0.8.0） | GBS 32，第一阶段只训 merger | 每 500 步：验证 loss（32 个迭代） | 基准题，用外部评测框架 |

Table: 本篇的四个算例

[GBS](# "tip: Global Batch Size，全局 batch 大小：一步优化里所有数据并行副本合计的样本数") 是全局 batch 大小。硬件与 MFU（Model FLOPs Utilization，模型算力利用率）沿用[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)：H100 SXM BF16 稠密峰值 989 TFLOPS，MFU 取 0.4；all-gather 的有效带宽沿用[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)的 NVLink 300 GB/s（单向）。全篇数字按公式估算，不是实测。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 训练中评测的三种情形 | LLM：验证 loss<br/>VLM：验证 loss 与基准题<br/>扩散模型：验证 loss 不够 |
| 三 | torchtitan 的 validator | 配置<br/>`validate()` 的两段<br/>一个 rank 的 384 个样本<br/>生成一张图<br/>容易忽略的细节<br/>Megatron-Bridge 的 FLUX 与 Wan |
| 四 | 一次验证相当于多少步训练 | 一步训练<br/>生成一张图与 all-gather<br/>验证 loss<br/>合计与对照 |
| 五 | 指标的算力账 | 四个指标要生成什么<br/>特征提取的算量<br/>FID 的样本数<br/>GPU 时 |
| 六 | 三种放法 | 同步<br/>异步<br/>代理指标<br/>时间线 |
| 七 | EMA 权重还是训练权重 | EMA 落后多少步<br/>diffusers 的交换<br/>两份权重各用在哪 |
| 八 | 练习 | `eval_ledger.py`<br/>异步验证脚本 |
| 九 | 本文小结 | |
| 十 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、LLM、VLM 与扩散模型的训练中评测

> **LLM 与 VLM 训练中的验证为什么便宜？扩散模型为什么不能只看验证 loss？[^q2]**

### 1. LLM 训练的评测：验证 loss，几秒

Megatron 系的训练循环（Megatron-Bridge 沿用）每 `eval_interval` 步调一次 `evaluate`：模型切到 `eval()`，在 `torch.no_grad()` 里跑 `eval_iters` 次 `forward_only=True` 的前向，每次一个全局 batch（`eval_global_batch_size` 不设时等于训练的 GBS），把 loss 平均后记下来。

```python title="megatron/bridge/training/eval.py：evaluate（v0.8.0，节选）"
for model_module in model:
    model_module.eval()
# ...
with torch.no_grad():
    while iteration < state.cfg.validation.eval_iters:
        # ...
        loss_dicts = forward_backward_func(
            forward_step_func=wrapped_forward_step,
            data_iterator=eval_data_iterator,
            model=model,
            num_microbatches=eval_num_microbatches,
            # ...
            forward_only=True,
        )
```

验证 loss 和训练 loss 是同一个函数，算量是训练一步的三分之一乘以迭代数。验证集上的 loss（或困惑度）随步数单调下降，就说明模型在学；验证 loss 涨、训练 loss 还在降，就是过拟合。**对 LLM，验证 loss 本身就是质量的近似**，下游基准题是另一件事，通常在保存的 checkpoint 上离线跑。

### 2. VLM 训练的评测：验证 loss 与基准题

Qwen3-VL 在 Megatron-Bridge 里走的就是上面的循环。`_pretrain_common` 给出的默认值是 GBS 32、每 500 步验证、每次 32 个迭代，Qwen3-VL-8B 的预训练配方沿用：

- 一次验证 $$32 \times 32 = 1024$$ 个样本，每个一次前向；按[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)的三张图样本，一次前向 84.4 T（视觉 17.4 T + 语言模型 67.0 T），合计 86 P；
- 全量训练一步 $$32 \times 253 = 8.1$$ P，一次验证 = 10.7 步，每 500 步多 2.1%；
- 第一阶段只训 merger，一步 $$32 \times 158 = 5.1$$ P，验证的前向不跟着变便宜，一次验证 = 17.1 步，每 500 步多 3.4%。

基准题（MMMU、MMBench、TextVQA 一类，各测什么见[《VLM 的训练：数据、阶段与评测》](/vlm-training-recipe-data-stages-and-evaluation.html#七评测)）是另一种代价。模型要读图、读题、**自回归地生成答案**，判分看答案对不对。Megatron-Bridge v0.8.0 的源码与示例里没有基准题评测，通常把 checkpoint 转成 Hugging Face 格式，交给 lmms-eval、VLMEvalKit 一类框架去跑。算量不大：MMMU 验证集 900 题，按每题一张 1024² 图、200 个文本 token 估，预填充合计约 22 P，不到第一阶段 5 步训练；时间却不按算量走，解码是逐 token 的 memory-bound 运算，要一套推理服务（[《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html)讲过一张图在推理服务里的代价），思维链类的长答案更慢。所以 VLM 训练里常见的分工是：**验证 loss 在训练卡上同步算，基准题在 checkpoint 上离线跑**。

### 3. 扩散模型的验证 loss 说明不了生成质量

扩散模型的验证 loss 同样能算：取验证集的图，按[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html#三扩散训练每个样本只走一次去噪网络)第三章的公式加噪、一次前向、与目标 $$\epsilon - x_0$$ 算 MSE。它有两个问题：

1. **它随时间步变，随机取时间步时噪声很大。**$$t$$ 接近 1 时输入几乎是纯噪声，网络只能猜一个平均的方向；$$t$$ 接近 0 时输入几乎是干净的图，噪声却猜不出来。不同 $$t$$ 上 loss 的下限不同，训练时随机取的 $$t$$ 混在一起，两次验证的差可能只是取到的 $$t$$ 不同。torchtitan 的做法是固定 8 个时间步、按样本轮转（第三章），源码注释说这是照 SD3 论文的做法；SD3 的技术报告（Esser 等，2024）报告这样算的验证 loss 与 GenEval、人工偏好评分高度相关。
2. **它测不到生成路径上的问题。**验证 loss 只检查「给一个加了噪的 $$x_t$$，预测得准不准」，而生成是 50 步的迭代，每一步的输入是上一步的输出，误差会累积；CFG 的强度、采样器的步长表、VAE 解码、多样性下降（不同噪声生成几乎一样的图）都不在 loss 里。

所以扩散模型训练里除了验证 loss，还要**定期生成一批图**：少量图给人看，大量图算 FID、CLIP score 这类指标。后者就是一次推理。

| | LLM | VLM（Qwen3-VL） | 扩散模型（FLUX） |
|---|---|---|---|
| 训练中常算的 | 验证 loss | 验证 loss | 验证 loss（固定时间步） + 生成少量图 |
| 一个样本的验证算量 | 1 次前向 | 1 次前向 | loss：1 次前向<br/>生成：$$T \times g$$ 次前向（50 × 2 = 100） |
| 正式评测 | 基准题（离线） | 基准题（离线，解码） | FID、CLIP score、GenEval（生成几千到几万张） |
| 正式评测的瓶颈 | 解码延迟 | 解码延迟 | 生成的算力 |

Table: 三类模型训练中的评测

### 4. 小结

- LLM 与 VLM 训练中的验证是 1 次前向的 loss，Megatron-Bridge 默认每 500 步一次、约占 2–3%；基准题要解码，放在 checkpoint 上离线跑。
- 扩散模型的验证 loss 要固定时间步才可比，而且测不到生成路径；看生成质量要真的生成，一张图 100 次前向。

## 三、torchtitan 的 validator：一次验证做了什么

> **torchtitan 的 validator 一次验证做了哪两件事？Megatron-Bridge 的 FLUX 与 Wan 配方在训练中怎样验证？[^q3]**

### 1. 给 flux_dev 配上验证

`flux_dev` 的配方里写的是 `checkpointer=None`、`validator=None`：照它训练，既不验证也不存 checkpoint。torchtitan v0.5.0 的命令行只能选配方和改输出目录、恢复步数等少数几项，不能改 `validator` 里的字段，所以要写一个自己的配方函数，本文后面的账都按这一份算：

```python title="flux_eval_recipes.py：带验证与 checkpoint 的 flux_dev（按 v0.5.0 的配置类写，没有实跑）"
from dataclasses import replace

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import GrainDataLoader
from torchtitan.models.flux.data import (
    DATASETS,
    FluxCollator,
    FluxValidationDatasetConfig,
)
from torchtitan.models.flux.validator import FluxValidator, SamplingConfig
from torchtitan_recipes.models.flux import flux_dev


def flux_dev_val():
    config = flux_dev()
    dataset = DATASETS["coco-validation"]
    dataset = replace(dataset, processor=replace(dataset.processor, img_size=256))
    config.checkpointer = CheckpointManager.Config(interval=1000)
    config.validator = FluxValidator.Config(
        # !ref freq
        freq=1000,
        # !ref vsteps
        steps=12,
        # !ref sampling +4
        sampling=SamplingConfig(
            enable_classifier_free_guidance=True,
            classifier_free_guidance_scale=5.0,
            denoising_steps=50,
        ),
        dataloader=GrainDataLoader.Config(
            # !ref gents
            dataset=FluxValidationDatasetConfig(dataset=dataset),
            collator=FluxCollator.Config(),
            streaming_shuffle_buffer_size=128,
        ),
        # !ref savecnt
        save_img_count=50,
        save_img_folder="img",
    )
    return config
```

文件放在 torchtitan 仓库的根目录，用 `MODULE=flux_eval_recipes CONFIG=flux_dev_val NGPU=8 ./run_train.sh` 启动。

**说明**：

1. [`freq=1000`](#freq)：训练循环在第 1 步和每第 1000 步之后调一次 `validate`（`should_validate` 是 `step == 1 or step % freq == 0`）。它在保存 checkpoint 之后、下一步训练之前，**所有 rank 同步执行**，训练停着等。
2. [`steps=12`](#vsteps)：读 12 个验证 batch。验证 batch 的大小没有单独的配置，沿用训练的 `num_tokens_per_microbatch_per_dp_rank`：24,576 个 token ÷ 每个样本 768 个 = **每卡 32 个样本**，8 卡一次验证共 $$12 \times 32 \times 8 = 3072$$ 个样本。
3. [`sampling`](#sampling)：生成图时开 CFG、强度 5.0、50 步去噪。
4. [`FluxValidationDatasetConfig`](#gents)：给每个验证样本配一个固定的时间步（下一节）。验证集是 Hugging Face 上 `howard-hou/COCO-Text` 的 validation 切分，流式读取，不做置空。
5. [`save_img_count=50`](#savecnt)：每个 rank 最多生成 50 张图。

**这几项都要写全，默认值不能直接用**：`freq` 默认 10，`save_img_count` 默认 -1（每个验证样本都生成），CFG 默认关。只填 `dataloader` 和 `steps=12`，就会每 10 步停下来、每卡生成 384 张图，按第四章的账一次约 23 分钟，而这 10 步训练只要 38 秒。

### 2. validate() 的两段：生成与验证 loss

```python title="torchtitan/models/flux/validator.py：FluxValidator.validate（v0.5.0，节选）"
@torch.no_grad()
def validate(self, model_parts, step):
    model = model_parts[0]
    model.eval()
    self.metrics_processor.reset()
    max_saved_images = self.config.save_img_count
    image_idx = 0
    # !ref rebuild +6
    validation_dataloader = self.dl_config.build(
        dp_world_size=self.dp_world_size,
        dp_rank=self.dp_rank,
        tokenizer=self.tokenizer,
        max_context_length=self.seq_len,
        num_tokens_per_microbatch=self.num_tokens_per_microbatch,
    )
    for microbatch in iterate_and_close_dataloader(validation_dataloader):
        if self.config.steps != -1 and num_steps >= self.config.steps:
            break
        input_dict = microbatch.to_input_dict(self.device)
        labels = input_dict.pop("labels")
        prompt = input_dict.pop("prompt")
        for p in prompt:
            # !ref stop +1
            if max_saved_images != -1 and image_idx >= max_saved_images:
                break
            # !ref gen +8
            image = generate_image(
                # ...
                enable_classifier_free_guidance=cfg.enable_classifier_free_guidance,
                denoising_steps=cfg.denoising_steps,
                classifier_free_guidance_scale=cfg.classifier_free_guidance_scale,
                model=model,
                prompt=p,
                # ...
            )
            save_image(
                # !ref fname +3
                name=(
                    f"image_rank{torch.distributed.get_rank()}_step{step}_"
                    f"{image_idx:06d}.png"
                ),
                # ...
            )
            image_idx += 1

        input_dict["image"] = labels
        # !ref encode
        input_dict = preprocess_data(...)
        labels = input_dict["img_encodings"].to(device_type)
        # !ref ts
        stratified_timesteps = input_dict.pop("timestep")
        noise = torch.randn_like(labels)
        timesteps = stratified_timesteps.to(labels)
        sigmas = timesteps.view(-1, 1, 1, 1)
        latents = (1 - sigmas) * labels + sigmas * noise
        latents = pack_latents(latents)
        target = pack_latents(noise - labels)
        # !ref fwd +2
        latent_noise_pred = model(img=latents, ...)
        loss, _ = self.loss_fn(latent_noise_pred, target)
        accumulated_loss.add_(loss.detach())
        num_steps += 1
    # 各 rank 的 loss 与元素数 all-reduce 后求平均，记日志
    self.metrics_processor.log_validation(loss=global_avg_loss, step=step)
    model.train()
```

节选删掉了上下文并行的切分、位置编码的构造与 `all_timesteps` 分支；`cfg` 是源码里 `self.config.sampling` 的缩写，其余变量名不变。

**说明**：

1. **每次验证重建一次数据加载器**（[第一处](#rebuild)）。流式读取时在一个 128 行的窗口里打乱，但种子固定，所以每次验证读到同一批样本、同样的裁剪、同一组时间步：两次验证的 loss 可以直接比。
2. **第一段是生成**。对 batch 里的每个 prompt [调一次 `generate_image`](#gen)，一次只生成一张图，生成满 `save_img_count` 张之后[不再生成](#stop)。[文件名](#fname)里有 rank、训练步和图的序号，每张图一个文件。
3. **第二段是验证 loss**。整个 batch [过一遍 T5、CLIP 与 VAE 编码](#encode)，用数据集给的[固定时间步](#ts)加噪，[一次前向、算 MSE](#fwd)，不反向。这一段和训练的前向完全一样，只是时间步不随机。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：FluxValidator.validate 的执行流程（每个 rank 各自执行，FSDP 的 all-gather 要所有 rank 一起）
flowchart TB
    S["<b>进入 validate</b><br/>• model.eval()，torch.no_grad()<br/>• 重建验证数据加载器，image_idx = 0"]
    B{"已读 12 个 batch？"}
    G{"这个 batch 还有 prompt，<br/>且 image_idx < 50？"}
    GEN["<b>生成一张图</b><br/>• T5、CLIP 编码 prompt 与空文本<br/>• 50 步去噪，每步一次 batch 2 的前向<br/>• VAE 解码，存成 png<br/>• image_idx 加 1"]
    L["<b>验证 loss</b><br/>• 32 个样本编码<br/>• 固定时间步加噪，一次前向，MSE"]
    E["<b>收尾</b><br/>• loss all-reduce 求平均，记日志<br/>• model.train()，回到训练"]
    S --> B
    B -- "否，读下一个 batch" --> G
    G -- "是" --> GEN
    GEN -- "下一个 prompt" --> G
    G -- "否" --> L
    L -- "num_steps 加 1" --> B
    B -- "是" --> E
```

{% include anim.html name="generative-model-evaluation-and-in-training-sampling-validator-steps" title="FluxValidator.validate 一次验证的逐步演示（缩小为 3 个 batch × 4 个样本、save_img_count = 6）" %}

### 3. 一个 rank 的 384 个样本

把一次验证里一个 rank 读到的样本按 batch 排开：

![torchtitan flux_dev 一次验证里一个 rank 处理的 384 个样本](/img/in-post/generative-model-evaluation-and-in-training-sampling-validation-batches.svg)

**说明**：

1. **384 个样本都算验证 loss，只有前 50 个生成图。**batch 0 的 32 个 prompt 全部生成，batch 1 生成前 18 个，之后的 10 个 batch 只算 loss。8 个 rank 合计生成 400 张，算 loss 的样本 3072 个。
2. **时间步按样本顺序在 8 个值之间轮转。**`FluxValidationDatasetConfig` 按样本的序号取 `_VALIDATION_TIMESTEPS[index % 8]`，依次是 $$t_k = (k + 0.5) / 8$$，即 0.0625、0.1875 … 0.9375，每个样本取下一个。32 是 8 的倍数，每一行都是同一个排列。`all_timesteps=True` 时换一种做法：每个样本复制 8 份、8 个时间步都算，验证 loss 的算量乘 8。
3. **两种记录的形状不同。**生成一张图时，条件与空文本拼成 batch 2，每次前向只有 $$2 \times 768 = 1536$$ 个 token；算验证 loss 时一次前向是整个 batch，$$32 \times 768 = 24{,}576$$ 个 token。这个差别决定了第四章的账。

### 4. 生成一张图：50 次前向，每次 batch 2

```python title="torchtitan/models/flux/inference/sampling.py：denoise（v0.5.0，节选）"
latents = generate_noise_latent(bsz, img_height, img_width, device, dtype)
if enable_classifier_free_guidance:
    # !ref cfgcat +3
    latents = torch.cat([latents, latents], dim=0)
    t5_encodings = torch.cat([empty_t5_encodings, t5_encodings], dim=0)
    clip_encodings = torch.cat([empty_clip_encodings, clip_encodings], dim=0)
    bsz *= 2
latents = pack_latents(latents)
# !ref sched
timesteps = get_schedule(denoising_steps, latents.shape[1], shift=True)
for t_curr, t_prev in zip(timesteps[:-1], timesteps[1:]):
    t_vec = torch.full((bsz,), t_curr, dtype=dtype, device=device)
    # !ref dfwd +1
    pred = model(img=latents, ..., txt=t5_encodings,
                 y=clip_encodings, timesteps=t_vec)
    if enable_classifier_free_guidance:
        pred_u, pred_c = pred.chunk(2)
        # !ref guide
        pred = pred_u + classifier_free_guidance_scale * (pred_c - pred_u)
        pred = pred.repeat(2, 1, 1)
    # !ref euler
    latents = latents + (t_prev - t_curr) * pred
```

**说明**：

1. CFG 的两次前向[拼成一个 batch 2](#cfgcat)，一步[只调一次模型](#dfwd)；空文本那一半的 T5 编码在 `generate_image` 里每张图重算一次。
2. 两个预测按 $$\hat v = \hat v_u + 5 \times (\hat v_c - \hat v_u)$$ [合成](#guide)，然后按步长 $$t_\text{prev} - t_\text{curr}$$ [走一步](#euler)（Euler 法），50 步之后取条件那一半、VAE 解码。
3. 这里的[步长表](#sched)按打包后的图像 token 数做偏移：256² 时是 256 个 token，偏移量 $$\mu = 0.5$$，相当于 $$\sigma = s\,u / (1 + (s-1)\,u)$$ 取 $$s = e^{0.5} \approx 1.65$$，多走几步在噪声大的一端；训练时的时间步是 $$[0, 1)$$ 上的均匀分布，两者不同，这也是验证 loss 测不到生成路径的一个原因。

### 5. 几处容易忽略的细节

| 细节 | 源码 | 后果 |
|---|---|---|
| 配方不带 | `flux_dev` 里 `validator=None`、`checkpointer=None` | 不自己写进配方，就没有验证也没有 checkpoint |
| 默认值很密 | `Validator.Config.freq = 10`，`save_img_count = -1` | 漏写这两项，每 10 步生成一遍全部验证样本 |
| 第 1 步也验证 | `step == 1 or step % freq == 0` | 训练一开始就先停一次 |
| 计数按 rank | `image_idx` 在每个 rank 上各自从 0 数 | 8 卡生成 400 张，不是 50 张 |
| 噪声不固定 | `generate_noise_latent` 不传 seed，用全局随机数 | 两次验证的同一个 prompt 用的噪声不同，图之间的差别混着噪声的差别 |
| 同一批样本 | 每次重建数据加载器，打乱的种子固定 | 验证 loss 可比；生成的 prompt 也每次相同 |
| 不用 EMA 权重 | `validate` 直接用传进来的模型 | 打开了 `optim.ema` 也看不到 EMA 的效果（第七章） |

Table: torchtitan v0.5.0 validator 的七处细节

400 张图的 prompt 每次都相同、逐张落盘，可以直接拿来算 CLIP score，或把同一序号在不同训练步的图排在一起看。只想看几张时把 `save_img_count` 设成 1，8 卡就是 8 张。

### 6. Megatron-Bridge 的 FLUX 与 Wan 只算验证 loss

Megatron-Bridge v0.8.0 的 FLUX 与 Wan 配方走的是第二章那个通用的 `evaluate`：

```python title="megatron/bridge/recipes/flux/h100/flux.py：flux_12b_pretrain_2gpu_h100_bf16_config（v0.8.0，节选）"
train=TrainingConfig(
    train_iters=train_iters,      # 10000
    eval_interval=2000,
    eval_iters=32,
    global_batch_size=global_batch_size,   # 16
    micro_batch_size=micro_batch_size,     # 1
    # ...
),
checkpoint=CheckpointConfig(
    save_interval=2000,
    # ...
),
```

Wan2.1-14B 的配方（`wan_14b_pretrain_8gpu_h100_bf16_config`）同样是 `eval_interval=2000`、`eval_iters=32`、`save_interval=2000`，GBS 1。验证时调用的是训练用的同一个 `FluxForwardStep` / `WanForwardStep`，在 `no_grad` 下做一次前向，时间步照训练的方式**随机采样**（两者的预训练默认都是 logit-normal），不像 torchtitan 那样固定。

`FluxForwardStep` 在验证时把当前 batch 存进 `state._last_batch`，注释说是「for validation callbacks」，但 v0.8.0 的 `src/` 与 `examples/` 里没有任何代码读它：**训练过程中不生成图**。生成在训练之外，由示例脚本读 checkpoint 完成：`examples/models/flux/inference_flux.py`（默认 1024²、10 步、guidance 0、固定 seed 42）与 `examples/models/wan/inference_wan.py`（默认 50 步、CFG 5.0，README 写明当前推理路径只支持单卡）。也就是说，Megatron-Bridge 的扩散配方默认就是第六章的「方案二 + 方案三」。

### 7. 小结

- torchtitan 的 validator 与训练同步执行。按本文的配方，每 1000 步一次，每卡读 12 个 batch（与训练同为 32 个样本），前 50 个样本各生成一张图，全部 384 个样本按 8 个固定时间步算验证 loss；`flux_dev` 本身不带验证，要自己写进配方。
- Megatron-Bridge 的 FLUX 与 Wan 每 2000 步算 32 个迭代的验证 loss（随机时间步），训练中不生成，生成由读 checkpoint 的推理脚本完成。

## 四、一次验证相当于多少步训练

### 1. 一步训练 3.78 秒

沿用[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)的账：256² 时 DiT 一个样本 $$N = 256 + 512 = 768$$ 个 token，前向 10.33 T；全量激活重算时一个样本前向加反向是 4 倍前向，每卡 32 个样本 $$32 \times 4 \times 10.33 = 1322$$ T，MFU 0.4 时 3.34 s；T5 与 VAE 编码每卡每步再加 0.44 s。**一步 3.78 s，1000 步 63 分钟。**

### 2. 生成一张图被 all-gather 卡住

生成一张 256² 的图，DiT 一次前向是 batch 2：

- 算量 $$2 \times 10.33 = 20.7$$ T，MFU 0.4 时 52 ms；
- 但模型是 FSDP 分片的，每个 block 前向前都要 all-gather 收齐、前向后再释放。11.9B 参数 bf16 共 23.8 GB，每卡要收其中的 7/8，即 20.8 GB，按 300 GB/s 要 69 ms。

预取能让通信和计算重叠，一次前向的时间取两者中较大的那个，**69 ms，通信比计算长**。条件是：

$$
\frac{2 P_\text{tok}\, T}{\eta \cdot \text{峰值}} < \frac{2 P \cdot \tfrac{7}{8}}{\text{带宽}}
\quad\Longleftrightarrow\quad
T < \frac{P}{P_\text{tok}} \cdot \frac{7}{8} \cdot \frac{\eta \cdot \text{峰值}}{\text{带宽}} = \frac{11.9}{6.45} \times 0.875 \times 1319 \approx 2{,}130
$$

$$T$$ 是一次前向的 token 数。生成时 $$T = 1536$$，低于门槛；训练和验证 loss 时 $$T = 24{,}576$$，高出十几倍，all-gather 藏得住。DiT 的 $$P$$ 比 $$P_\text{tok}$$ 大，是因为每个 block 的 adaLN 调制层（按时间步与文本池化向量算缩放与平移）每个样本只过一次，不随 token 数增长，却要一起 all-gather。

一张图走 50 步：$$50 \times 69 = 3.47$$ s，加上 prompt 与空文本的两次 T5 编码（T5 也是 FSDP 分片，每次 all-gather 27 ms），约 **3.53 s**。按算量它只值 $$50 \times 2 \times 10.33 = 1033$$ T，2.6 s。

### 3. 验证 loss 的 12 个 batch

每个 batch 与训练的前向一样：32 个样本的 T5、VAE 编码 0.44 s，DiT 前向 $$32 \times 10.33 = 331$$ T、0.84 s，合计 1.27 s。12 个 batch **15 s**，约 4 步训练。

### 4. 一次验证合计 51 步，每 1000 步多 5%

| `save_img_count` | 每卡生成 | 生成 | 验证 loss | 一次验证 | 相当于训练 | 每 1000 步多花 |
|---|---:|---:|---:|---:|---:|---:|
| 50（本文的配方） | 50 张 | 176 s | 15 s | 192 s | 51 步 | 5.1% |
| -1（不限，`Config` 的默认值） | 384 张 | 1354 s | 15 s | 1369 s | 363 步 | 36% |
| 0（只算 loss） | 0 | 0 | 15 s | 15 s | 4 步 | 0.4% |

Table: torchtitan flux_dev 加上验证后一次验证的时间（每卡，按公式估算）

**说明**：

1. **按本文的配方，一次验证约等于 51 步训练，每 1000 步多 5%。**其中 92% 的时间在生成那 50 张图。
2. **`save_img_count=-1` 时每个验证样本都生成一张图**，一次验证 23 分钟，每 1000 步多三成多。一张图的算量（1033 T）约是一个训练样本（全量重算时 4 × 10.33 + 5.1 = 46.4 T）的 22 倍，384 张就是 $$384 \times 22 / 32 \approx 270$$ 步的算量，再加上 all-gather 让生成慢了三成，到 363 步。
3. **只算 loss 几乎免费**：15 s，每 1000 步 0.4%。

### 5. 与三个配方的验证 loss 对照

| 配方 | 一次验证 | 一步训练 | 验证 / 训练 | 频率 | 占训练时间 |
|---|---|---|---:|---|---:|
| torchtitan FLUX 256²（本文的配方） | 384 × 1 次前向 + 50 张图 / 卡 | 32 × 4 次前向 / 卡 | 51 步 | 每 1000 步 | 5.1% |
| Megatron-Bridge FLUX 1024² | 32 × 16 = 512 次前向 | 16 × 3 次前向 | 10.7 步 | 每 2000 步 | 0.5% |
| Megatron-Bridge Wan 14B | 32 × 1 = 32 次前向 | 1 × 3 次前向 | 10.7 步 | 每 2000 步 | 0.5% |
| Megatron-Bridge Qwen3-VL-8B（第一阶段） | 32 × 32 = 1024 次前向 | 32 × 158 T | 17.1 步 | 每 500 步 | 3.4% |

Table: 四个配方训练中验证的代价（按算量，不重算时训练按 3 次前向记）

只算验证 loss 时，「一次验证 = eval_iters / 3 步」这条规律对 Megatron 系的配方都成立（eval_iters 32 → 10.7 步），只有冻结让训练一步变便宜时（Qwen3-VL 第一阶段）比例才变大。**torchtitan 的 5% 几乎全来自生成。**

### 6. 小结

- 一张 256² 图在 FSDP 训练卡上生成要 3.53 s：每次前向只有 1536 个 token，低于 all-gather 藏得住的门槛（约 2,130），通信比计算长。
- 按本文的配方，一次验证约 192 s = 51 步，每 1000 步多 5%；生成全部 384 个样本时多 36%；只算 loss 时 0.4%。

## 五、指标的算力账

> **FID、CLIP score、GenEval、VBench 各要生成多少张图或视频，算力花在哪？[^q4]**

### 1. 四个指标各要生成什么

| 指标 | 生成什么 | 怎样打分 | 打分用的模型 |
|---|---|---|---|
| FID | 几千到几万张图（常见 COCO 的 10K 或 30K 条描述各一张） | 生成图与真实图各自的特征分布的距离 | Inception-v3（2048 维 pool3 特征） |
| [CLIP score](# "tip: 生成图与 prompt 在 CLIP 嵌入空间里的余弦相似度（乘 100），衡量图文是否一致") | 一批图（常与 FID 共用同一批） | 每张图与自己的 prompt 的相似度，取平均 | CLIP 图像与文本编码器 |
| GenEval | 553 个 prompt × 4 张 = 2,212 张 | 检测图里的物体、数量、颜色、位置是否符合 prompt | Mask2Former 检测器 + CLIP（判颜色） |
| VBench | 946 个 prompt × 5 段 = 4,730 段视频 | 16 个维度分别打分（主体一致性、运动平滑、美学……） | 每个维度一个模型（DINO、光流、美学打分器等） |

Table: 四个生成指标要生成的内容与打分方式

GenEval 的 553 个 prompt 与每个 prompt 4 张图来自它的仓库（Ghosh 等，NeurIPS 2023 Datasets and Benchmarks）；VBench 的 946 个 prompt（`prompts/all_dimension.txt`）与每个 prompt 5 段视频来自它的仓库说明（Huang 等，CVPR 2024），其中时间闪烁一维要求每个 prompt 25 段，下面的账没有计入。

### 2. 指标本身的特征提取可以忽略

| 每张图 | 算量 | 与生成一张 256² 图（1033 T）相比 |
|---|---:|---:|
| Inception-v3（299²，torchvision 文档：5.71 G 次乘加） | 11 GFLOPs | 约 $$10^{-5}$$ |
| CLIP ViT-L/14 图像（224²，257 个 token）加文本（77 个 token） | 0.18 T | 约 $$2 \times 10^{-4}$$ |
| 生成一张 256² 图（50 步，CFG） | 1033 T | 1 |

Table: 指标的特征提取与生成的算量对照

**评测的算力几乎全在生成**，打分模型在哪张卡上跑都行。真实图那一侧的 Inception 特征（FID 的参考统计量）只算一次，存下来反复用。

### 3. FID 要几千到几万张图

FID 把两组图的 Inception 特征各自拟合成高斯分布，比较两个高斯的距离：

$$
\text{FID} = \lVert \mu_r - \mu_g \rVert^2 + \operatorname{Tr}\!\left(\Sigma_r + \Sigma_g - 2 (\Sigma_r \Sigma_g)^{1/2}\right)
$$

```python title="FID 的计算（示意实现，省略了数值稳定性处理）"
import numpy as np
from scipy import linalg


# feat_real、feat_gen：两组 [n, 2048] 的 Inception pool3 特征
def fid(feat_real, feat_gen):
    mu_r = feat_real.mean(axis=0)             # [2048]
    mu_g = feat_gen.mean(axis=0)
    sigma_r = np.cov(feat_real, rowvar=False)  # [2048, 2048]
    sigma_g = np.cov(feat_gen, rowvar=False)
    covmean = linalg.sqrtm(sigma_r @ sigma_g).real
    return ((mu_r - mu_g) ** 2).sum() + np.trace(sigma_r + sigma_g - 2 * covmean)
```

**说明**：

1. **协方差有 $$2048 \times 2049 / 2 \approx 210$$ 万个独立元素**，样本少于 2049 张时协方差矩阵连满秩都做不到。torchtitan 一次验证生成的 400 张图算不出有意义的 FID。
2. **FID 的估计值随样本数变**：同一个模型，样本越少 FID 越高（Chong 与 Forsyth，CVPR 2020 的分析），所以不同样本数的 FID 不能比，论文里写 FID-10K、FID-30K 是在说明样本数。
3. FID 看不出单张图的细节变化，但对多样性下降很敏感（推理系列[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html#3-fid-能看出什么看不出什么)一节），它适合比较两个 checkpoint 的整体分布，常和 CLIP score、GenEval 一起看。

### 4. 图像与视频指标的 GPU 时

在另一组卡上批量生成时，每张卡放一份完整的权重（12B DiT bf16 24 GB，加 T5 与 VAE，一张 80 GB 的卡放得下），不分片、不通信，batch 可以开大，按 MFU 0.4 算：

| 评测 | 生成量 | 每张（段）的算量 | GPU 时 | 8 卡墙钟 | 相当于训练（torchtitan 8 卡） |
|---|---:|---:|---:|---:|---:|
| FID-10K，256²，50 步 CFG | 10,000 张 | 1.04 P | 7.3 | 55 min | 872 步 |
| FID-30K，256²，50 步 CFG | 30,000 张 | 1.04 P | 22 | 2.8 h | 2,616 步 |
| FID-30K，1024²，50 步 CFG | 30,000 张 | 7.45 P | 157 | 20 h | 18,686 步 |
| GenEval，256²，50 步 CFG | 2,212 张 | 1.04 P | 1.6 | 12 min | 193 步 |
| GenEval，1024²，28 步（FLUX.1-dev 推理默认） | 2,212 张 | 2.09 P | 3.2 | 24 min | 386 步 |
| VBench，Wan2.1-14B 480p 81 帧 | 4,730 段 | 168 P | 557 | — | — |
| VBench，Wan2.1-14B 720p 81 帧 | 4,730 段 | 652 P | 2,166 | — | — |

Table: 各评测的生成算力（H100，MFU 0.4，按公式估算）

**说明**：

1. **一次 FID-10K 约等于 870 步训练**，在 256² 的训练配置下接近一个 checkpoint 间隔（1000 步）。分辨率升到 1024²，一张图的算量涨 7 倍，FID-30K 要 157 GPU 时。
2. **视频的评测是另一个量级。**Wan2.1-14B 生成一段 720p 81 帧的视频 652 P（推理系列[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html#5-五个模型的每步账)的每步 6.5 P 乘 100 次前向），等于 33 个训练样本；一次完整的 VBench 2,166 GPU 时，64 卡也要 34 小时，相当于训练约 15 万个样本（一个样本 51 GPU 秒）。视频模型训练中不会跑完整的 VBench，只跑少量 prompt、低分辨率的子集。
3. 表里的 MFU 0.4 是 compute-bound 的批量生成才有的；第四章那种 batch 2、FSDP 分片的生成，同样的图要慢三成以上。

### 5. 小结

- FID、CLIP score、GenEval、VBench 的算力 99.9% 以上在生成，打分模型可以忽略；FID 至少要几千张，样本数不同的 FID 不能比。
- 256² 的 FID-10K 约 7.3 GPU 时（8 卡 55 分钟，约 870 步训练），1024² 的 FID-30K 约 157 GPU 时，Wan 720p 的 VBench 约 2,166 GPU 时。

## 六、三种放法

> **三种放法各让训练付出什么代价？[^q5]**

### 1. 方案一：在训练卡上同步做

torchtitan 的 validator 就是这一种：所有 rank 在同一步停下来，各自生成、各自算 loss，做完一起回去训练。

- **解决了什么**：不需要额外的卡和存储，权重就在卡上，不用保存与加载；生成的图与训练的步数严格对应。
- **代价**：训练停多久，评测就花多久，而且生成被 FSDP 的 all-gather 卡住（第四章）。要在训练卡上算 FID-10K，8 卡约 55 分钟，每 1000 步一次就让训练的墙钟时间接近翻倍。

diffusers 的训练脚本是这一种的变体，只在主进程上生成：

```python title="diffusers/examples/text_to_image/train_text_to_image.py（v0.44.0，节选）"
if accelerator.is_main_process:
    if args.validation_prompts is not None and epoch % args.validation_epochs == 0:
        if args.use_ema:
            ema_unet.store(unet.parameters())
            ema_unet.copy_to(unet.parameters())
        log_validation(vae, text_encoder, tokenizer, unet, args,
                       accelerator, weight_dtype, global_step)
        if args.use_ema:
            ema_unet.restore(unet.parameters())
```

主进程生成时，其他进程已经进入下一个 epoch，在第一次梯度 all-reduce 处等它：**8 张卡里 1 张在生成，7 张空等**。它只生成几张图（`log_validation` 对每个验证 prompt 走 20 步；FLUX 的 DreamBooth 脚本默认每 50 个 epoch 生成 4 张，并且每次都要从磁盘重新加载训练时已经释放的两个文本编码器），适合微调时看效果，不适合算指标。

### 2. 方案二：存 checkpoint，交给另一组卡异步做

训练只负责每隔 $$K$$ 步存一次 checkpoint；另一组卡（评测卡）发现新的 checkpoint 就加载权重、批量生成、算指标。torchtitan 现成的零件：

- `CheckpointManager.Config(interval=1000, async_mode="async")`：`interval` 默认 500，这里取和验证一样的频率；`async` 让保存在后台进行（阻塞训练的只有把状态拷到主机内存的那一段，机制见[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html#七异步保存)）；
- `torchtitan/models/flux/inference/infer.py`：构造同一个 `FluxTrainer`，从配方的 `checkpointer` 加载权重，按 rank 轮流分 prompt 生成并存图（文件名带 prompt 序号）。把 `load_only=True` 和 `exclude_from_loading` 写进评测用的配方，就只加载模型（第八章）。

**解决了什么**：训练只付出存 checkpoint 的时间；评测卡上的生成可以开大 batch，不受训练的并行方式约束。**没解决的**：评测结果比训练晚一个间隔；要多一组卡、多一份存储（checkpoint 至少要保留到评测读完），以及一套发现 checkpoint、调度评测、回写结果的流程。

评测卡要多少，按「一次评测的 GPU 秒 ≤ 一个间隔的墙钟时间 × 卡数」算：

$$
\text{评测卡数} = \frac{\text{生成量} \times t_\text{每张}}{K \times t_\text{step}}
$$

| 评测 | 间隔 $$K$$ | 评测卡数 |
|---|---:|---:|
| FID-10K，256² | 1000 步（63 min） | 7.0 |
| FID-10K，256² | 5000 步（315 min） | 1.4 |
| FID-5K，256² | 5000 步 | 0.7 |
| FID-30K，256² | 5000 步 | 4.2 |

Table: 异步评测要跟上训练所需的 H100 数（torchtitan flux_dev，8 卡训练）

**每 1000 步一次 FID-10K，要和训练一样多的卡**；放宽到每 5000 步，1–2 张卡就够。频率与样本数是这一方案唯一要调的两个旋钮。

### 3. 方案三：只算便宜的代理指标

训练卡上只算不需要生成的东西：

- **固定时间步的验证 loss**：torchtitan 设 `save_img_count=0` 就只剩这一段，每次 15 s；Megatron-Bridge 的扩散配方默认只有这一段（但时间步是随机的）；
- **一小组固定 seed 的图**：几个到几十个 prompt，固定噪声，几步之间逐张比较，用来尽早发现发散、颜色偏移、CFG 失效这类肉眼一看就知道的问题；torchtitan 要做到这一点，得自己给 `generate_noise_latent` 传 seed；
- 用这一小组图算 CLIP score，打分只要 0.18 T 一张。

**解决了什么**：几乎不花时间，每几百步就能做一次。**没解决的**：它们不能代替 FID、GenEval 这类正式指标，只是告诉你「还在正常训练」。

### 4. 三种放法的时间线

![三种放法的时间线：同步、异步与只算代理指标](/img/in-post/generative-model-evaluation-and-in-training-sampling-sync-async-timeline.svg)

**说明**：

1. **方案一**每 1000 步停下 55 分钟，2000 步训练花了 236 分钟。
2. **方案二**的训练卡只在每个间隔末尾存一次 checkpoint（图里那一格画成 3 分钟是为了看得见；同步保存 12B 模型连同优化器状态约 140 GB，十几秒到几分钟取决于存储，异步保存只阻塞几秒），3000 步 198 分钟；评测卡读 step-1000、step-2000 依次评测，结果晚一个间隔出来，两次之间有空闲。
3. **方案三**每次只停 15 秒，3000 步 190 分钟，FID 交给方案二按更低的频率做。

实际的训练通常把三种组合起来：**方案三在训练卡上每几百到一千步做，方案二在 checkpoint 上每几千步算 FID、GenEval，方案一只在调试小模型时用。**Megatron-Bridge 的扩散配方默认就是方案三加「读 checkpoint 的推理脚本」。

### 5. 小结

- 方案一（同步）：不需要额外资源，训练停的时间 = 评测的时间，生成还被 all-gather 拖慢；diffusers 只在主进程上生成，其他卡空等。
- 方案二（异步）：训练只付出存 checkpoint 的时间，评测卡数 = 生成量 × 每张时间 / 间隔时间，每 1000 步一次 FID-10K 要 7 张 H100。
- 方案三（代理）：固定时间步的验证 loss 与固定 seed 的小图集，每次十几秒，只能说明「还在正常训练」。

## 七、用 EMA 权重还是训练权重生成

> **生成验证图该用 EMA 权重还是训练权重？两份都用要多花什么？[^q6]**

### 1. EMA 权重落后训练权重多少步

[EMA](# "tip: Exponential Moving Average，指数移动平均：每步按 θ_ema ← d·θ_ema + (1−d)·θ 更新一份平均权重") 权重是训练权重按衰减系数 $$d$$ 做的指数平均，它的显存、更新开销与 checkpoint 见[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)。这里只关心一件事：**它反映的是多久以前的权重**。指数平均的有效窗口约 $$1 / (1 - d)$$ 步。diffusers 的 `EMAModel` 默认不开 warmup，第 $$s$$ 步的衰减系数是：

$$
d_s = \min\!\left(\frac{1 + s}{10 + s},\ 0.9999\right), \qquad \frac{1}{1 - d_s} = \frac{10 + s}{9}
$$

| 训练步 $$s$$ | $$d_s$$ | 有效窗口 |
|---:|---:|---:|
| 1,000 | 0.99109 | 约 112 步 |
| 9,000 | 0.99900 | 约 1,000 步 |
| 30,000 | 0.99970 | 约 3,300 步 |
| 89,990 起 | 0.99990 | 约 10,000 步 |

Table: diffusers EMAModel 默认设置下 EMA 的有效窗口

**说明**：

- 在 89,990 步之前，EMA 平均的是最近约 $$s / 9$$ 步的权重，按各步权重的占比加权，这些权重的平均年龄约 $$s / 10$$ 步，EMA 就落后训练权重这么多（指数平均的平均年龄约等于整个窗口，不是一半）；
- 之后固定在约 10,000 步。学习率一变、数据一换，EMA 权重生成的图要过几千步才反映出来。

### 2. diffusers 的交换：三份权重

diffusers 的训练脚本在主进程上用 EMA 权重验证，要先把训练权重挪开：

{% include anim.html name="generative-model-evaluation-and-in-training-sampling-ema-swap-steps" title="用 EMA 权重验证时 GPU 与 CPU 上三份权重的逐步演示（缩小为 3 个标量参数）" %}

```python title="diffusers/src/diffusers/training_utils.py：EMAModel（v0.44.0，节选）"
def store(self, parameters):
    self.temp_stored_params = [param.detach().cpu().clone() for param in parameters]

def copy_to(self, parameters):
    for s_param, param in zip(self.shadow_params, parameters):
        param.data.copy_(s_param.to(param.device).data)

def restore(self, parameters):
    for c_param, param in zip(self.temp_stored_params, parameters):
        param.data.copy_(c_param.data)
    self.temp_stored_params = None
```

**说明**：

1. **`store` 把训练权重整份拷到 CPU**，`copy_to` 用 EMA 覆盖 GPU 上的参数，验证完 `restore` 再拷回来。以 11.9B 参数、fp32 计，一次验证要经 PCIe 搬 $$2 \times 48$$ GB，按 50 GB/s 约 2 s，并占 48 GB 主机内存；开了 `--offload_ema` 时 EMA 本身也在 CPU，`copy_to` 还要再上行 48 GB。
2. 和第四、五章的生成时间（分钟级）比，搬运的 2 s 不大；主机内存的 48 GB 要预留，否则验证那一刻会被系统杀掉。
3. 这套交换假设每张卡都有完整的参数。FSDP 训练时参数是分片的，EMA 也该分片：每个 rank 只交换自己那 1/8，搬运量随之除以 8。torchtitan 的 `optim.ema` 已经是分片的，但 `FluxValidator` 没有交换这一步：要在训练中看 EMA 的图，得自己在 `validate` 前后加上 store / copy_to / restore。

### 3. 两份权重各用在哪

| 目的 | 用哪份 | 理由 |
|---|---|---|
| 看训练是否正常（发散、颜色偏移、loss 尖峰之后的图） | 训练权重 | 反映当前这一步；EMA 要几千步才跟上 |
| 正式指标（FID、GenEval）、选 checkpoint、发布 | EMA 权重 | 最终发布的就是它，比训练权重平滑 |
| 两者都要 | 两份各生成一次 | 生成量翻倍 |

Table: EMA 权重与训练权重各用在哪

放到第六章的方案里：**方案三的小图集用训练权重，在训练卡上做，不需要交换；方案二的正式指标用 EMA 权重，评测卡直接从 checkpoint 里只加载 EMA 那一份（11.9B × 4 字节，约 44 GiB；转成 bf16 生成即可），训练卡上也不需要交换。**torchtitan 的 `infer.py` 只加载训练权重，要评测 EMA，先用 `convert_ema_to_hf.py` 把 checkpoint 里的那一份导出成 Hugging Face 格式再加载。交换只在「方案一 + EMA」时出现，这正是 diffusers 脚本的情形。

### 4. 小结

- diffusers 默认设置下 EMA 的有效窗口是 $$(10 + s) / 9$$ 步，约 9 万步之后固定为 1 万步；EMA 生成的图反映的是几千步之前的模型。
- 在训练卡上用 EMA 验证要 store / copy_to / restore 三次搬运，12B 模型 fp32 每次 48 GB；放到异步评测里，评测卡直接加载 EMA，训练卡上不用交换。

## 八、练习

### 1. 评测账本脚本

把本文的全部数字写成一个脚本，纯 Python，任何机器上都能跑。改 `LOCAL_BS`、`save_img_count`、分辨率、评测频率，看一次验证与评测卡数怎样变。

```python title="eval_ledger.py：训练中评测的算力账"
"""训练中评测的算力账（按公式估算，不是实测）。
H100 SXM BF16 稠密峰值 989 TFLOPS，MFU 0.4。"""
PEAK = 989e12
GPU_S = PEAK * 0.4       # 每卡每秒有效 FLOPs
VAE_S = PEAK * 0.2       # VAE 编码的 MFU 取 0.2
NVLINK = 300e9           # all-gather 有效带宽（单向）


def fwd(n, p_tok, layers, d, batch=1):
    """一次前向：2·P_tok·N + 4·L·N²·d（双向 attention）。"""
    return batch * (2 * p_tok * n + 4 * layers * n**2 * d)


# FLUX.1-dev，torchtitan flux_dev：256²，T5 512 token
P = 11.9e9               # 参数量：决定 all-gather 字节
PTOK = 57 * 12 * 3072**2  # 6.45B：决定 FLOPs
T5 = 4.845e12            # T5-XXL 编码 512 token
VAE = 0.27e12            # VAE 编码一张 256²
BS = 32                  # 每卡 batch，训练与验证相同

f256 = fwd(768, PTOK, 57, 3072)
f1024 = fwd(4608, PTOK, 57, 3072)

# 一步训练：DiT 全量重算 4 倍前向 + 编码
enc = BS * T5 / GPU_S + BS * VAE / VAE_S
t_step = BS * 4 * f256 / GPU_S + enc

# 生成一张图：每次前向 batch 2，FSDP 收齐参数
gather = P * 2 * 7 / 8 / NVLINK
f_cfg = fwd(768, PTOK, 57, 3072, batch=2)
t_fwd = max(f_cfg / GPU_S, gather)
t5_gather = 4.76e9 * 2 * 7 / 8 / NVLINK
t_img = 50 * t_fwd + 2 * max(T5 / GPU_S, t5_gather)
# 验证 loss 一个 batch：编码 + 一次前向
t_loss = BS * f256 / GPU_S + enc

print(f"前向 256² {f256/1e12:.2f} T，1024² {f1024/1e12:.1f} T")
print(f"一步训练 {t_step:.2f} s")
print(f"生成一次前向：计算 {f_cfg/GPU_S*1e3:.0f} ms，"
      f"all-gather {gather*1e3:.0f} ms")
print(f"生成一张图 {t_img:.2f} s，loss 一个 batch {t_loss:.2f} s")

for cnt in (50, -1, 0):
    n_img = 12 * BS if cnt == -1 else cnt
    t = n_img * t_img + 12 * t_loss
    print(f"save_img_count={cnt}: 生成 {n_img} 张，{t:.0f} s"
          f" = {t/t_step:.0f} 步，每 1000 步 +{t/(1000*t_step):.1%}")

# 另一组卡批量生成：每卡一份完整权重，不通信
img256 = (50 * 2 * f256 + 2 * T5) / GPU_S
img1024 = (50 * 2 * f1024 + 2 * T5) / GPU_S
img1024_28 = (28 * f1024 + T5) / GPU_S   # 28 步、无 CFG
print(f"每张图：256² {img256:.2f} s，1024² {img1024:.1f} s，"
      f"1024² 28 步 {img1024_28:.2f} s")

for name, n, t1 in (("FID-10K 256²", 10_000, img256),
                    ("FID-30K 256²", 30_000, img256),
                    ("FID-30K 1024²", 30_000, img1024),
                    ("GenEval 256²", 553 * 4, img256),
                    ("GenEval 1024² 28 步", 553 * 4, img1024_28)):
    gs = n * t1
    print(f"{name}: {gs/3600:.1f} GPU 时，8 卡 {gs/8/60:.0f} min"
          f" = {gs/8/t_step:.0f} 步训练")

# 异步：评测卡数 = 一次评测的 GPU 秒 / K 步的墙钟时间
for n, k in ((10_000, 1000), (10_000, 5000),
             (5_000, 5000), (30_000, 5000)):
    print(f"FID-{n//1000}K 每 {k} 步：{n*img256/(k*t_step):.1f} 张卡")

# 打分模型的算量（每张图）
inception = 2 * 5.71e9   # torchvision：5.71 G 次乘加
clip = 2 * 0.304e9 * 257 + 2 * 0.123e9 * 77
print(f"Inception {inception/1e9:.0f} GFLOPs，CLIP-L {clip/1e12:.2f} T")


# Wan2.1-14B：VBench 946 个 prompt × 5 段
def wan(n):
    return (2 * 11.95e9 * n + 4 * 40 * n**2 * 5120
            + 4 * 40 * n * 512 * 5120)


for tag, n in (("720p", 75_600), ("480p", 21 * 30 * 52)):
    gen = 100 * wan(n)
    gh = 946 * 5 * gen / GPU_S / 3600
    print(f"Wan {tag}：一段 {gen/1e15:.0f} P"
          f"（{gen/GPU_S/60:.1f} GPU 分钟）"
          f" = {gen/(3*wan(n)):.0f} 个训练样本，"
          f"VBench {gh:,.0f} GPU 时")

# Qwen3-VL-8B：每 500 步，32 个迭代 × GBS 32
ev = 32 * 32 * 84.4e12   # 一次前向：视觉 17.4 + 语言 67.0
for tag, tr in (("全量", 253e12), ("第一阶段", 158e12)):
    r = ev / (32 * tr)
    print(f"Qwen3-VL {tag}：一次验证 = {r:.1f} 步，+{r/500:.1%}")
# MMMU 900 题：每题一张 1024² 图 + 200 文本 token 的预填充
n = 1024 + 200
pre = 5.80e12 + 2 * 7.57e9 * n + 2 * 36 * n**2 * 4096
print(f"MMMU 预填充 {900*pre/1e15:.0f} P")

# EMA：diffusers 默认 decay = min((1+s)/(10+s), 0.9999)
print(f"EMA 交换搬 {2*P*4/1e9:.0f} GB，"
      f"PCIe 50 GB/s {2*P*4/50e9:.1f} s")
for s in (1_000, 9_000, 18_000, 30_000, 89_990):
    d = min((1 + s) / (10 + s), 0.9999)
    print(f"第 {s} 步：decay {d:.5f}，窗口 {1/(1-d):,.0f} 步")
```

可以试的改动：

1. 把 `BS` 改成 4：训练一步变短，生成一张图的时间不变，一次验证相当于多少步？
2. 把 `f_cfg` 的 `batch` 从 2 改成 32（一次生成 16 个 prompt），`t_img` 再除以 16：all-gather 还卡不卡？一次验证的 50 张图要多久？
3. 给 FID-10K 换成 1024²，异步每 5000 步一次要几张卡？

### 2. 把 torchtitan 的验证改成异步

这一项要 GPU：训练与评测各一组卡（各 8 张 H100 时数字与本文对得上；卡少时换成 `flux_debugmodel` 看趋势）。两组卡挂同一个共享存储。

**第一步：写两个配方。**在第三章的 `flux_eval_recipes.py` 后面加上训练用和评测用的各一个：

```python title="flux_eval_recipes.py（续）：异步评测的训练配方与评测配方（没有实跑）"
import os

from torchtitan.models.flux.trainer import Inference


def flux_dev_async_train():
    """训练：只算验证 loss，每 1000 步异步存 checkpoint。"""
    config = flux_dev_val()
    # !ref noimg
    config.validator.save_img_count = 0
    config.checkpointer = CheckpointManager.Config(
        interval=1000,
        async_mode="async",
        # !ref fulllast
        last_save_model_only=False,
    )
    return config


def flux_dev_async_eval():
    """评测：只加载模型，按 prompt 文件生成。"""
    config = flux_dev()
    config.checkpointer = CheckpointManager.Config(
        load_only=True,
        # !ref excl
        exclude_from_loading=["optimizer", "lr_scheduler", "dataloader"],
    )
    config.inference = Inference(
        prompts_path=os.environ["EVAL_PROMPTS"],
        save_img_folder=os.environ["EVAL_OUT"],
        local_batch_size=16,
        img_size=256,
        sampling=SamplingConfig(
            enable_classifier_free_guidance=True,
            classifier_free_guidance_scale=5.0,
            denoising_steps=50,
        ),
    )
    return config
```

**说明**：

1. [`save_img_count = 0`](#noimg) 让 validator 跳过生成、只算 12 个 batch 的验证 loss（第三章源码里 `image_idx >= 0` 立刻成立，`break`）。
2. [`last_save_model_only=False`](#fulllast)：默认的 `True` 会把最后一步写到另一个目录 `checkpoint/exports/step-N`，下面的脚本扫不到；设成 `False` 后最后一步也在 `checkpoint/step-N`。
3. [`exclude_from_loading`](#excl) 排除优化器时必须把 `lr_scheduler` 一起排除，否则配置检查会报错。
4. 每个 checkpoint 约 133 GiB（参数加 Adam 的两个矩），`keep_latest_k` 默认只留最近 10 个。评测落后训练不能超过 10 个间隔，否则还没读就被删了。

**第二步：训练节点启动训练。**

```bash title="训练节点：方案三 + 存 checkpoint"
MODULE=flux_eval_recipes CONFIG=flux_dev_async_train NGPU=8 \
  ./run_train.sh --output-dir /shared/flux_run
```

**第三步：评测节点上发现新的 checkpoint 就生成。**

```bash title="评测节点：eval_watch.sh"
#!/usr/bin/env bash
# 发现训练写完的新 checkpoint，就加载它生成一批图
set -euo pipefail
# 训练的输出目录，checkpoint 在 $RUN/checkpoint/step-N
RUN=${RUN:-/shared/flux_run}
# 每行一个 prompt，行数要不少于评测卡数
export EVAL_PROMPTS=${EVAL_PROMPTS:-./eval_prompts.txt}
done_steps=" "
while true; do
  for d in "$RUN"/checkpoint/step-*; do
    [ -f "$d/.metadata" ] || continue          # DCP 写完才有 .metadata
    step=${d##*step-}
    case "$done_steps" in *" $step "*) continue ;; esac
    EVAL_OUT="eval/step-$step" \
    ENTRYPOINT=torchtitan.models.flux.inference.infer \
    MODULE=flux_eval_recipes CONFIG=flux_dev_async_eval NGPU=8 \
      ./run_train.sh --output-dir "$RUN" --resume-step "$step"
    done_steps="$done_steps$step "
  done
  sleep 60
done
```

**说明**：

1. 命令行只剩两项：`--output-dir` 指到训练的输出目录，`--resume-step` 指定读哪一步；其余都在配方里，随步数变的输出目录用环境变量传。
2. `local_batch_size=16` 加上 CFG 每次前向是 32 条序列、24,576 个 token，高于第四章的门槛，all-gather 藏得住，每张图接近 2.6 s。
3. 生成的图在 `$RUN/eval/step-N/` 下，文件名带 prompt 序号，可以接着算 FID 与 CLIP score。

**第四步：比较三种设置的总时间**：`flux_dev`（不验证）、`flux_dev_val`（每卡生成 50 张）、`flux_dev_async_train`。用第 1000 步与第 2000 步那两行日志的时间戳相减，与第四章的 5.1% 和 0.4% 对照。不要看 `time_metrics/end_to_end(s)`：验证之后的第一步会重置计时窗口，验证花的时间不在里面。

## 九、本文小结

1. **生成模型的评测是一次推理。**扩散模型的验证 loss 要固定时间步才可比，也测不到采样路径；看生成质量要生成，一张图 50 步 × CFG 2 = 100 次前向。
2. **torchtitan 的 validator 与训练同步执行**，`flux_dev` 不带，要自己写进配方。本文的配置是每 1000 步一次，每卡 12 个 batch（与训练同为 32 个样本）算固定 8 个时间步的验证 loss，前 50 个样本各生成一张图；`freq` 与 `save_img_count` 的默认值（10、-1）不能直接用。
3. **一次验证约 51 步训练，每 1000 步多 5%**，九成多在生成；生成时每次前向只有 1536 个 token，FSDP 的 all-gather（69 ms）比计算（52 ms）长。`save_img_count=-1` 时多 36%，只算 loss 时 0.4%。
4. **Megatron-Bridge 的 FLUX、Wan、Qwen3-VL 训练中只算验证 loss**（每 2000 / 2000 / 500 步，32 个迭代），生成与基准题在 checkpoint 上离线做。
5. **指标的算力 99.9% 以上在生成。**256² 的 FID-10K 约 7.3 GPU 时（约 870 步训练），1024² 的 FID-30K 约 157 GPU 时，Wan 720p 的 VBench 约 2,166 GPU 时。
6. **三种放法**：同步让训练停下等；异步只付出存 checkpoint 的时间，评测卡数 = 生成量 × 每张时间 / 间隔时间（FID-10K 每 1000 步要 7 张 H100）；代理指标每次十几秒。常见组合是训练卡上算代理指标，checkpoint 上异步算正式指标。
7. **监控用训练权重，正式指标用 EMA 权重。**diffusers 默认的 EMA 有效窗口是 $$(10 + s) / 9$$ 步；在训练卡上用 EMA 验证要搬 2 × 48 GB，放到异步评测里直接从 checkpoint 加载 EMA 就不用交换。

## 十、自测

1. 给 torchtitan `flux_dev` 配上第三章的 validator，8 卡一次验证一共生成多少张图、算多少个样本的验证 loss？最后落盘几张图？

   <details markdown="1">
   <summary>答案</summary>
   每卡 `save_img_count=50`、各自计数，8 卡生成 400 张；验证 loss 每卡 12 × 32 = 384 个样本，8 卡 3072 个。文件名 `image_rank{rank}_step{step}_{序号}.png` 每张不同，400 张都落盘。详见[第三章](#三torchtitan-的-validator一次验证做了什么)。
   </details>

2. 在 8 卡 FSDP 上生成一张 256² 图时，DiT 一次前向的计算与 all-gather 各要多久？什么条件下通信能藏到计算后面？

   <details markdown="1">
   <summary>答案</summary>
   batch 2、1536 个 token，算量 20.7 T，MFU 0.4 时 52 ms；每卡收 11.9B × 2 字节 × 7/8 = 20.8 GB，300 GB/s 时 69 ms，通信更长。一次前向的 token 数要超过 $$\frac{P}{P_\text{tok}} \cdot \frac{7}{8} \cdot \frac{\eta \cdot \text{峰值}}{\text{带宽}} \approx 2{,}130$$ 才藏得住，例如一次生成 2 个以上 prompt（4 条序列、3072 个 token）。详见[第四章](#四一次验证相当于多少步训练)。
   </details>

3. 把 `flux_dev_val` 的 `save_img_count` 改成 -1，一次验证大约多长、每 1000 步多花几成时间？

   <details markdown="1">
   <summary>答案</summary>
   每卡生成 12 × 32 = 384 张，每张 3.53 s，共 1354 s，加验证 loss 15 s，约 1369 s（23 分钟），等于 363 步训练（一步 3.78 s），每 1000 步多约 36%。详见[第四章](#四一次验证相当于多少步训练)。
   </details>

4. Megatron-Bridge 的 Wan2.1-14B 配方 GBS 1、`eval_iters=32`、`eval_interval=2000`。一次验证相当于多少步训练？训练中会生成视频吗？

   <details markdown="1">
   <summary>答案</summary>
   32 次前向，训练一步 3 次前向（不重算时），约 10.7 步，每 2000 步多 0.5%。不会：验证只走 `WanForwardStep` 的前向算 loss，生成要在训练外用 `inference_wan.py` 读 checkpoint（默认 50 步、CFG 5.0，单卡）。详见[第三章](#6-megatron-bridge-的-flux-与-wan-只算验证-loss)。
   </details>

5. 为什么不能用 torchtitan 一次验证生成的 400 张图算 FID？

   <details markdown="1">
   <summary>答案</summary>
   FID 要估 2048 维特征的协方差，独立元素约 210 万个，样本少于 2049 张时协方差矩阵不满秩；而且 FID 的估计值随样本数变，样本少时偏高，不同样本数的 FID 不能比。正式的 FID 用 1 万到 3 万张。详见[第五章](#五指标的算力账)。
   </details>

6. 8 卡训练 torchtitan `flux_dev`（一步 3.78 s），想每 2000 步异步算一次 256²、50 步 CFG 的 FID-10K，评测节点至少要几张 H100？

   <details markdown="1">
   <summary>答案</summary>
   批量生成每张 2.64 s，1 万张 26,400 GPU 秒；2000 步是 7,560 s；$$26400 / 7560 \approx 3.5$$，至少 4 张。详见[第六章](#六三种放法)。
   </details>

7. diffusers 的训练脚本在第 18,000 步用 EMA 权重验证，EMA 大约平均了最近多少步？用 `store` / `copy_to` / `restore` 交换一个 11.9B 参数的 fp32 模型，要搬多少数据？

   <details markdown="1">
   <summary>答案</summary>
   $$d = 18001 / 18010$$，有效窗口 $$(10 + 18000) / 9 \approx 2{,}000$$ 步。`store` 把 48 GB 拷到 CPU，`restore` 再把 48 GB 拷回，经 PCIe 共 96 GB，约 2 s；EMA 在 GPU 上时 `copy_to` 是卡内拷贝。详见[第七章](#七用-ema-权重还是训练权重生成)。
   </details>

[^q0]: 一次验证按每卡算：12 个 batch，验证 batch 与训练相同（每卡 32 个样本），384 个样本各做一次前向算固定时间步的验证 loss，约 15 s；前 50 个样本（`save_img_count=50`，每个 rank 各自计数）各生成一张 256² 图，50 步、CFG 拼成 batch 2，每次前向只有 1536 个 token，FSDP 收齐 20.8 GB 参数要 69 ms、比计算的 52 ms 长，一张图约 3.53 s，50 张 176 s。合计约 192 s，一步训练（全量重算）3.78 s，相当于 51 步，每 1000 步多 5%，九成多在生成；按算量只算约 39 步，差的是 all-gather。若 `save_img_count=-1`，384 张图，约 363 步、36%；只算 loss 时 4 步、0.4%。`flux_dev` 本身不带 validator，这组参数（每 1000 步、12 个 batch、50 张）要自己写进配方。以上按公式估算。详见[第四章](#四一次验证相当于多少步训练)。

[^q1]: FID 至少要 1 万张图。256²、50 步 CFG 时一张 1.04 P，批量生成（每卡一份完整权重、不通信、MFU 0.4）约 2.64 s，1 万张 7.3 GPU 时：在 8 张训练卡上同步做要停约 55 分钟，相当于 870 步训练，每 1000 步一次就让墙钟时间接近翻倍。交给另一组卡异步做，评测卡数 = 生成量 × 每张时间 / 间隔的墙钟时间：每 1000 步（63 分钟）一次要 7 张 H100，每 5000 步一次要 1.4 张；训练只付出存 checkpoint 的时间（异步保存只阻塞几秒），评测结果晚一个间隔。Inception 特征提取每张 11 GFLOPs，可以忽略。详见[第五章](#五指标的算力账)与[第六章](#六三种放法)。

[^q2]: LLM 与 VLM 的验证是 1 次前向的 loss，和训练同一个函数：Megatron-Bridge 默认每 500 步、32 个迭代 × GBS 32，Qwen3-VL-8B 全量训练时一次验证约 10.7 步、占 2.1%，第一阶段 17.1 步、占 3.4%。VLM 的基准题要自回归解码，Megatron-Bridge v0.8.0 不带，通常把 checkpoint 交给外部评测框架离线跑；MMMU 900 题的预填充约 22 P，时间花在解码上。扩散模型的验证 loss 有两个问题：它随时间步变，随机时间步时两次验证不可比（torchtitan 固定 8 个时间步轮转来解决）；它只检查单步预测，测不到 50 步采样路径、CFG、VAE 解码与多样性的问题，所以还要真的生成图。详见[第二章](#二llmvlm-与扩散模型的训练中评测)。

[^q3]: torchtitan 的 `FluxValidator.validate` 每次重建验证数据加载器（同一批 COCO 样本），对每个 batch 先逐个 prompt 生成图（一次一张，CFG 拼成 batch 2，50 步，直到每卡 `save_img_count` 张），再对整个 batch 编码、按 $$t_k = (k + 0.5)/8$$ 轮转的固定时间步加噪、一次前向算 MSE，最后 all-reduce 求平均；它在保存 checkpoint 之后同步执行，第 1 步和每 `freq` 步一次（本文配 1000，默认是 10）。Megatron-Bridge 的 FLUX 与 Wan 配方每 2000 步调通用的 `evaluate`，用训练的 forward step 做 32 个迭代的前向，时间步随机采样，只算 loss；`_last_batch` 被存下却没有代码使用，训练中不生成图，生成用 `inference_flux.py` / `inference_wan.py` 读 checkpoint。详见[第三章](#三torchtitan-的-validator一次验证做了什么)。

[^q4]: FID 生成几千到几万张（常见 10K、30K），用 Inception-v3 的 2048 维特征比较分布；CLIP score 对每张图与 prompt 算 CLIP 相似度，常与 FID 共用一批图；GenEval 553 个 prompt × 4 张 = 2,212 张，用 Mask2Former 检测物体、数量、颜色、位置；VBench 946 个 prompt × 5 段 = 4,730 段视频，16 个维度各用一个打分模型。打分的算量可以忽略（Inception 每张 11 GFLOPs、CLIP-L 0.18 T，生成一张 256² 图 1033 T），算力 99.9% 以上在生成：256² FID-10K 7.3 GPU 时，1024² FID-30K 157 GPU 时，GenEval 1.6–3.2 GPU 时，Wan 720p 的 VBench 约 2,166 GPU 时。详见[第五章](#五指标的算力账)。

[^q5]: 方案一在训练卡上同步做：不要额外资源，但训练停的时间就是评测的时间，而且 FSDP 下小 batch 生成被 all-gather 卡住；diffusers 只在主进程生成，其他 7 张卡空等。方案二存 checkpoint 交给另一组卡：训练只付出存 checkpoint 的时间，代价是多一组卡（数量 = 生成量 × 每张时间 / 间隔时间）、存储与调度，结果晚一个间隔。方案三只算代理指标（固定时间步的验证 loss、固定 seed 的小图集与它的 CLIP score）：每次十几秒，但只能说明训练正常，不能代替正式指标。常见组合是方案三加方案二。详见[第六章](#六三种放法)。

[^q6]: 看训练是否正常用训练权重，它反映当前这一步；正式指标、选 checkpoint 与发布用 EMA 权重。diffusers 默认的 EMA 衰减系数是 $$\min((1+s)/(10+s), 0.9999)$$，有效窗口 $$(10+s)/9$$ 步，约 9 万步后固定为 1 万步，所以 EMA 生成的图反映几千步之前的模型。两份都用时生成量翻倍。在训练卡上用 EMA 验证要 `store`（训练权重拷到 CPU）、`copy_to`、`restore`，11.9B 参数 fp32 一次验证经 PCIe 搬 96 GB、约 2 s，并占 48 GB 主机内存；异步评测直接从 checkpoint 加载 EMA，训练卡上不用交换。详见[第七章](#七用-ema-权重还是训练权重生成)。
