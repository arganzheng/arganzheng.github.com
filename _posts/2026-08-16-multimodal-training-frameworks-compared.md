---
layout: post
series: multimodal-training-infra
title: "多模态与生成模型训练（09）：三个框架的对照——Megatron-Bridge、torchtitan 与 diffusers"
subtitle: "Three Frameworks Compared: One Training Step in Megatron-Bridge, torchtitan and diffusers"
date: 2026-08-16
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文引用 torchtitan v0.5.0、Megatron-Bridge v0.8.0 与 diffusers v0.44.0。Megatron-Bridge 的独立仓库在 2026-12-21 转为只读，v0.8.0 是最后一个版本，后续开发并入 [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)。带着它的 Megatron-LM 正式版还没有发布，FLUX 与 Wan 的代码也还没搬过去，所以本文仍用 v0.8.0。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

前面几篇讲机制时，各指向三个框架里的一两个文件。这一篇把这些点连成线：同一个 FLUX.1-dev 的训练步，在三个框架里各从哪里取数据、在哪里编码、在哪里加噪和算 loss、由谁调反向与优化器、在哪里验证和存 checkpoint，最后怎样变回 Hugging Face 的权重。

- **torchtitan v0.5.0** 的 `flux_dev`：8 张 H100，[FSDP](# "tip: Fully Sharded Data Parallel，完全分片数据并行：参数、梯度、优化器状态按卡切开，用到某层时再 all-gather 收齐。") 分片度 8，每卡 32 个 256² 样本，T5、CLIP、VAE 每步在训练卡上现算；
- **Megatron-Bridge v0.8.0** 的 `flux_12b_pretrain_2gpu_h100_bf16_config`：1024²，按 README 的命令在 8 卡上跑，[TP](# "tip: Tensor Parallel，张量并行：把一层的权重矩阵按行或列切到多卡，每层前向、反向各做集合通信。") 2 × 数据并行 4，global batch 16，编码离线算好；
- **diffusers v0.44.0** 的 `train_dreambooth_flux.py`：从 FLUX.1-dev 的权重全量微调，`accelerate` 驱动，编码在训练卡上现算或只算一次。


同一个模型，三份代码。Megatron-Bridge 另有 Wan 与 Qwen3-VL 的配方，torchtitan 与 diffusers 都没有，第四章顺着 FLUX 的路径再走一遍这两个。本文的核心问题是：

> **同一个「训一个带冻结编码器的模型」的需求，三个框架各把编码器放在哪、并行能做到几维？[^q0] 它们各适合什么规模的任务？[^q1]**

> **三个框架的训练目标是同一行公式：$$x_t = (1-\sigma)\,x_0 + \sigma\,\varepsilon$$，目标 $$\varepsilon - x_0$$，MSE。分歧全在这一行之外：编码在训练卡上还是离线，并行用 FSDP 还是 Megatron-Core 的多维切分，一步的代码归框架还是归用户脚本。**

> [!NOTE]
> **为什么是这三家。**它们正好占住三种做法：PyTorch 原生的切分（torchtitan）、Megatron 的多维切分（Megatron-Bridge）、一个脚本（diffusers）。机制看懂了，别的框架多半是其中两种的组合。Megatron-Bridge 的独立仓库虽已转为只读，它的代码仍是「多维切分怎样接到多模态模型上」最完整的一份，配方覆盖 FLUX、Wan 与 Qwen3-VL 235B。新开的项目可以看第七章列的 NeMo AutoModel、VeOmni 和并入后的 Megatron-LM。

## 一、总览

本文按**一个训练步的路径**来组织：先看三家共同的骨架，再各走一遍，最后汇到权重转换与选型。第三到五章互相独立，可以只读关心的那一个。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从共同骨架出发，三个框架各走一遍，再汇到权重转换、逐环节对照与选型
flowchart TB
    C2["<b>共同的骨架与三种配置对象（第二章）</b><br/>• 进 DiT 的东西三家一样<br/>• 差别是冻结编码在哪里做、一步的代码归谁"]
    subgraph FW["三个框架各走一遍（第三至五章）"]
        direction TB
        C3["<b>torchtitan（第三章）</b><br/>• 通用训练步，FLUX 只加一个 preprocess_inputs<br/>• 编码器每步现算，FSDP、HSDP、CP"]
        C4["<b>Megatron-Bridge（第四章）</b><br/>• 配方 → ConfigContainer → provider → Megatron-Core<br/>• step 函数管加噪与 loss，编码离线"]
        C5["<b>diffusers（第五章）</b><br/>• 一个脚本，accelerate 包并行<br/>• EMA（FLUX 脚本没有）、主进程采样验证"]
    end
    C6["<b>Hugging Face 权重怎样进出（第六章）</b><br/>• Megatron 按组交错 q、k、v，再按 TP 切<br/>• torchtitan 拆融合层，diffusers 不用转"]
    C7["<b>逐环节对照与选型（第七章）</b><br/>• 能整个放进一张卡做前向反向：diffusers、torchtitan<br/>• 放不进：Megatron-Bridge 的 TP、PP、CP、EP<br/>• 同类框架：NeMo AutoModel、VeOmni"]
    C2 -- "骨架落在纯 PyTorch 上" --> C3
    C2 -- "骨架落在 Megatron-Core 上" --> C4
    C2 -- "骨架写在一个脚本里" --> C5
    C3 -- "DCP 与 HF 互转" --> C6
    C4 -- "torch_dist 与 HF 互转" --> C6
    C5 -- "本身就是 HF 格式" --> C6
    C6 -- "把各环节摊开，归纳分歧" --> C7
    classDef base fill:#eceff1,stroke:#607d8b;
    classDef fw fill:#e3f2fd,stroke:#1565c0;
    classDef hf fill:#fff8e1,stroke:#f9a825;
    classDef cmp fill:#e8f5e9,stroke:#2e7d32;
    class C2 base;
    class C3,C4,C5 fw;
    class C6 hf;
    class C7 cmp;
```

## 二、共同的骨架与三种配置对象

> **同一个训练步，在三个框架里各由谁推动？[^q2]**

### 1. 骨架相同：十个环节，同一行加噪公式

生成模型的一个训练步有十个环节：取数据、冻结编码、加噪、前向、loss、反向、优化器、EMA、验证、checkpoint。逐项的说明，以及三个框架加噪与 loss 的代码，在[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)的[「一个训练步的十个环节」](/multimodal-training-workload-anatomy-and-cost-ledger.html#二一个训练步的十个环节)一章。拿一张 256² 的图和一句话，看它在三家里各走过哪些地方：

![一张 256² 的图和一句话，在三个框架里走到哪](/img/in-post/multimodal-training-frameworks-compared-same-sample.svg)

差异落在这几处：

1. **冻结编码放在哪**：训练卡上每步现算，还是离线算好；
2. **加噪与 loss 归谁管**：模型的预处理方法、step 函数，还是用户脚本；
3. **EMA 与采样验证有没有**：Megatron-Bridge 都没有，它只算验证 loss；torchtitan 两样都有，`flux_dev` 都没打开，而且验证时不会换上 EMA 权重；diffusers 的脚本都有采样验证，EMA 是 SDXL 等脚本有、FLUX 脚本没有；
4. **反向、优化器与 checkpoint**：各自沿用训练 LLM 的那一套，torchtitan 是 FSDP2 与 [DCP](# "tip: Distributed Checkpoint，PyTorch 的分布式 checkpoint：每个 rank 写自己那一片，加载时可以按新的切分重排。")，Megatron 是分布式优化器与 `torch_dist` 格式，diffusers 用 accelerate 包装的 DDP、DeepSpeed 或 FSDP。

### 2. 配置写在哪：三个配置对象

同一个 FLUX.1-dev 训练任务，在三个框架里写在三种对象上：

![同一个 FLUX.1-dev 训练任务在三个框架里的配置对象](/img/in-post/multimodal-training-frameworks-compared-config-objects.svg)

**说明**：

1. **torchtitan 的八项都在一个 dataclass 里**：`torchtitan_recipes/models/flux.py` 里的 `flux_dev()` 返回一个 `FluxTrainer.Config`。命令行只选用哪个配方（`--module`、`--config`），加上输出目录、恢复步数等少数几项；要改 batch 或并行度，就写一个自己的函数，取回 `flux_dev()` 的结果再改字段。冻结编码器有自己的字段 `encoder`，因为编码器归训练器管；
2. **Megatron-Bridge 的并行度写在模型上**：`model` 字段是一个 provider（第四章），`tensor_model_parallel_size`、`context_parallel_size` 是它的字段，和层数、宽度放在一起；没有冻结编码一项，因为编码在训练之前就做完了；加噪与 loss 不在 `ConfigContainer` 里，由命令行的 `--step_func flux_step` 选；
3. **diffusers 的并行不在脚本参数里**：脚本只认 `accelerator` 对象，DDP、DeepSpeed 还是 FSDP 由 `accelerate config` 生成的配置文件决定；五个组件（transformer、VAE、两个文本编码器、调度器）都从 `--pretrained_model_name_or_path` 指向的一个目录读。

### 3. 小结

1. **三个框架的骨架与加噪公式相同**，差别在冻结编码放在哪、这一步的代码归谁管、EMA 与采样验证有没有。
2. **配置对象的形状反映了分工**：torchtitan 一个 dataclass 管全部，Megatron-Bridge 把并行度放在模型 provider 上、把训练目标交给 step 函数，diffusers 把并行交给 accelerate。

## 三、torchtitan：通用训练器加一个预处理

### 1. FluxTrainer 的构建顺序

torchtitan 把一步训练分给两个通用的类：`Trainer`（`torchtitan/trainer.py`）管循环，取数据、记日志、触发验证；`TrainingEngine`（`torchtitan/training_engine.py`）管模型、反向、优化器与 checkpoint。LLM 与 FLUX 共用它们。FLUX 专有的只有两处：

- `FluxTrainer` 继承 `Trainer`，只重写 `__init__`：多建三个冻结编码器，按 rank 重设随机种子；
- `FluxModel.preprocess_inputs`：把一批图文变成 DiT 的输入，编码、加噪、CP 切分都在这里。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：torchtitan 的 FLUX 从构建到一步训练：引擎建 DiT，FluxTrainer 加三个冻结编码器并交给引擎，每步由引擎调 preprocess_inputs
flowchart TB
    A["<b>Trainer.__init__（通用）</b><br/>• TrainingEngine 在 meta 设备上 build 出 FluxModel<br/>• FluxModel.parallelize：重算 → CP → FSDP<br/>• to_empty 后 init_weights()，建优化器<br/>• 建数据加载器；配了就建 validator、checkpointer"]
    B["<b>FluxTrainer.__init__（FLUX 专用）</b><br/>• set_determinism：各 rank 不同的种子<br/>• load_ae，T5、CLIP 用 from_pretrained<br/>• _parallelize_encoders：T5 按 block FSDP 分片<br/>• 编码器放进 engine.preprocess_inputs_kwargs"]
    C["<b>Trainer.train（通用）</b><br/>• engine.load_checkpoint<br/>• 每步：train_step → save_checkpoint → validate"]
    D["<b>Trainer.train_step（通用）</b><br/>• 取一步要用的全部 micro batch<br/>• all-reduce 出全局的 loss 元素数<br/>• engine.forward_backward，engine.optim_step"]
    E["<b>FluxModel.preprocess_inputs（FLUX 专用）</b><br/>• preprocess_data：CLIP、T5、VAE 编码<br/>• 采 σ、加噪、pack_latents（no_grad）<br/>• CP 时 shard_tensors 取本卡那一段"]
    F["<b>engine 的前向与反向（通用）</b><br/>• pred = model(inputs, **model_kwargs)<br/>• MSELoss，del pred，backward"]
    G["<b>engine.optim_step（通用）</b><br/>• 梯度裁剪，检查 loss 与梯度范数是否有限<br/>• 优化器、学习率调度、EMA（配了才有）"]
    A --> B
    B --> C
    C -- "每一步" --> D
    D -- "每个 micro batch" --> E
    E -- "inputs、target、其余参数" --> F
    F -- "全部 micro batch 做完" --> G
    classDef generic fill:#eceff1,stroke:#607d8b
    classDef flux fill:#fff3e0,stroke:#b45309
    class A,C,D,F,G generic
    class B,E flux
```

**说明**：

- 灰色是 LLM 与 FLUX 共用的代码，橙色是 `torchtitan/models/flux/` 里的；
- DiT 先在 meta 设备上建好结构、包好 FSDP，再 `to_empty` 分配显存并初始化，`flux_dev` 是从随机初始化开始的预训练；要从 FLUX.1-dev 的权重开始，在配方的 checkpointer 里打开 `initial_load_in_hf`，第六章再讲；
- 三个冻结编码器不经过 meta 设备：`from_pretrained` 整份读到卡上，再由 `_parallelize_encoders` 分片，是[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html#六torchtitan-怎样放编码器t5-分片clip-不分片)第六章讲的那段代码。

### 2. preprocess_inputs：编码、加噪、切分，其余交给引擎

```python title="torchtitan/models/flux/model.py：FluxModel.preprocess_inputs（v0.5.0，节选）"
input_dict["image"] = input_dict.pop("labels")
# !ref tt-encode +4
input_dict = preprocess_data(device=input_dict["image"].device, dtype=dtype,
                             autoencoder=autoencoder,
                             clip_encoder=clip_encoder,
                             t5_encoder=t5_encoder, batch=input_dict)
image_encodings = input_dict["img_encodings"]
...
# !ref tt-noise +7
with torch.no_grad(), torch.device(image_encodings.device):
    noise = torch.randn_like(image_encodings)
    timesteps = torch.rand((batch_size,))
    sigmas = timesteps.view(-1, 1, 1, 1)
    latents = (1 - sigmas) * image_encodings + sigmas * noise
    ...
    target = pack_latents(noise - image_encodings)
# !ref tt-cp +3
if parallelism_context.cp_enabled:
    cp_inputs = context_parallel.shard_tensors(
        cp_inputs, input_shardings=input_sharding, permutation=permutation)
    ...
# !ref tt-ret +3
return (latents, target,
        {"img_ids": latent_pos_enc, "txt": t5_encodings, "txt_ids": text_pos_enc,
         "y": clip_encodings, "timesteps": timesteps, "loss_target": target}, {})
```

引擎拿到这四样东西之后，走的就是 LLM 的那段代码：

```python title="torchtitan/training_engine.py：_non_pp_forward_backward_microbatch（v0.5.0，节选）"
# !ref tt-fwd
pred = self.model_parts[0](inputs, **model_kwargs)
# !ref tt-loss
loss, self.loss_metrics = self.loss_fn(pred, labels, **loss_kwargs)
# !ref tt-del
del pred
loss.backward()
```

**说明**：

1. [编码](#tt-encode)每步都做，和前向用同一组卡；它不在 `no_grad` 里，靠编码器自己的 `requires_grad_(False)` 不建图，VAE 漏关了这一项，编码时会建图。这份图只活到 `preprocess_inputs` 返回，不会和 DiT 的激活叠在一起；它占多少见[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html#三冻结在源码里改了什么)第五章；
2. [加噪](#tt-noise)在 `no_grad` 里，$$\sigma$$ 均匀采样；
3. [CP 打开时](#tt-cp)把 latent、位置编码、T5 序列与目标按序列切到 CP 组的各卡上，每卡取连续的一段。$$\sigma$$ 与噪声在切分之前由各卡自己抽，而各 CP rank 的种子不同，同一个样本的几段会按不同的 $$\sigma$$ 加噪，开 CP 之前要改掉这一处，见[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html#3-随机数在各并行维度上的安排)；
4. [返回值](#tt-ret)的顺序是模型输入、标签、模型的其余参数、loss 的其余参数，任何模型实现这个方法就能接进引擎；
5. [前向](#tt-fwd)直接调 FSDP 包好的模型；[loss](#tt-loss) 是 `MSELoss`，sum 归约后除以全局的元素数；前向的输出在反向前 [`del`](#tt-del) 掉以降低峰值显存。

**梯度累积也因此可用**：训练步是通用的，在配方里设 `training.num_tokens_per_train_step`，引擎就按「全局每步 token 数 ÷ 全部数据并行 rank 一个 micro batch 的 token 数」算出累积次数。引擎默认先把一步里所有 micro batch 都预处理完再逐个前向，累积次数多时可以打开 `preprocess_microbatch_groups_lazily`，用到哪个再编码哪个，少占一些显存。

### 3. 并行：FSDP、HSDP 与 CP

`FluxModel.parallelize` 按固定顺序给 DiT 加三样东西：

1. **激活重算**：19 个 double block、38 个 single block 各包一层 `checkpoint`，全量重算，没有「只存一部分」的策略；
2. **[CP](# "tip: Context Parallel，上下文并行：把一条序列按 token 切到多卡，attention 时交换 K、V。")**：每个 block 的 attention 在 CP 组内 all-gather 图文序列的 K、V；
3. **FSDP**：对四个输入投影、每个 block、最后一层、根各 `fully_shard` 一次；数据并行再分出一维复制就是 [HSDP](# "tip: Hybrid Sharded Data Parallel：机内 FSDP 分片、机间复制，跨机只同步梯度。")。

**模型不编译**：标准训练器只能编译 loss 函数（`model.local_compile.regions = ["loss"]`，默认不开），DiT 的 block 以 eager 方式运行。

没有 TP 和 PP：`pipeline_parallel_degree` 大于 1 时配置检查直接报错，README 把 TP、PP 列在 TODO 里。torchtitan 的 LLM 模型有 TP、PP、EP，FLUX 没接。12B 的 DiT 用 FSDP 8 分片，每卡训练状态约 22 GiB（16 字节 / 参数 × 11.9B ÷ 8），一台 8 卡机放得下，TP 带来的每层通信在这个规模上不划算。

冻结编码器走另一套：`_parallelize_encoders` 只对 T5 做 FSDP，CLIP 和 VAE 每卡一份。[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)算过：T5 分片后每卡 1.35 GiB，all-gather 藏在计算后面。

### 4. 验证、checkpoint 与 EMA

`Trainer.train` 的循环每步做三件事：

```python title="torchtitan/trainer.py：Trainer.train 的循环体（v0.5.0，节选）"
self.train_step(data_iterator)
engine.save_checkpoint(
    last_step=(engine.num_completed_steps == config.training.steps)
)
if config.validator is not None and self.validator.should_validate(
    engine.num_completed_steps
):
    self.metrics_processor.flush()
    self.validator.validate(engine.model_parts, engine.num_completed_steps)
```

`flux_dev` 里 `validator`、`checkpointer`、`optim.ema` 都是 `None`，要用哪个就在自己的配方函数里填哪个：

- **验证**：`FluxValidator.validate` 在所有卡上执行（FSDP 的参数要各卡一起 all-gather），在固定的 8 个时间步上算验证 loss，并对前若干个样本真的去噪生成图。它复用训练用的 T5、CLIP、VAE，训练停下来等它。按每 1000 步一次、每卡 12 个 batch 加 50 张图配置，一次约合 51 步训练，完整的配方与账在[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html#1-给-flux_dev-配上验证)；
- **checkpoint**：`CheckpointManager` 用 DCP 存模型、优化器、学习率调度、数据加载器的状态与训练步数，每个 rank 写自己的分片，默认每 500 步一次；`async_mode` 可以设成后台写。数据加载器的状态按 DP rank 存，恢复时不能改 DP 大小，见[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html#八断点续训的数据状态)；
- **EMA**：`optim.ema` 在每个优化步之后更新一份或几份影子，与 FSDP 参数同样分片，存在 checkpoint 的 `ema` 键下。验证与 `infer.py` 用的都是训练权重，要用 EMA 权重生成得先导出，见[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html#5-现成的实现torchtitan-的-optimema)。

### 5. 小结

1. **torchtitan 的 FLUX 用的是通用训练步**：`FluxTrainer` 只重写 `__init__`（多建三个冻结编码器），编码、加噪、CP 切分在 `FluxModel.preprocess_inputs` 里，前向、loss、反向、优化器都是引擎的通用代码，梯度累积也随之可用。
2. **并行只有 FSDP、HSDP、CP**，外加逐 block 的全量重算；没有 TP、PP，模型不编译。
3. **验证、checkpoint、EMA 都有，`flux_dev` 都没开**，要在自己的配方函数里填；验证在训练卡上同步做，采样用的是训练权重。

## 四、Megatron-Bridge：配方、provider 与 step 函数

### 1. 配方是返回 ConfigContainer 的函数

Megatron-Bridge 没有「FLUX 训练脚本」。所有模型共用一个入口 `scripts/training/run_recipe.py`，它按 `--recipe` 找到一个配方函数，按 `--step_func` 找到一个 step 函数，交给通用的 `pretrain`：

```bash
torchrun --nproc_per_node=8 scripts/training/run_recipe.py \
  --recipe flux_12b_pretrain_config \
  --step_func flux_step \
  dataset.path=/data/flux_energon
```

配方函数返回一个 `ConfigContainer`，FLUX 的配方里与并行和规模有关的部分：

```python title="megatron/bridge/recipes/flux/h100/flux.py：flux_12b_pretrain_2gpu_h100_bf16_config（v0.8.0，节选）"
# !ref mb-hf +1
hf = PreTrainedFlux("black-forest-labs/FLUX.1-dev")
model_cfg = FluxBridge().provider_bridge(hf)
# !ref mb-par +3
model_cfg.tensor_model_parallel_size = 2
model_cfg.pipeline_model_parallel_size = 1
model_cfg.context_parallel_size = 1
model_cfg.sequence_parallel = False
...
# !ref mb-data +4
dataset = FluxDatasetConfig(path=data_paths, seq_length=1024, packing_buffer_size=None,
                            micro_batch_size=micro_batch_size,
                            global_batch_size=global_batch_size, num_workers=8,
                            image_H=1024, image_W=1024, prompt_seq_len=512, ...)
cfg = ConfigContainer(
    model=model_cfg,
    train=TrainingConfig(train_iters=10000, eval_interval=2000, ...),
    ddp=DistributedDataParallelConfig(use_distributed_optimizer=True, ...),
    dataset=dataset,
    checkpoint=CheckpointConfig(save_interval=2000, ckpt_format="torch_dist", ...),
    ...
)
```

**说明**：

1. [模型配置从 Hugging Face 来](#mb-hf)：`FluxBridge.provider_bridge` 读 FLUX.1-dev 的 `config.json`，填出一个 `FluxProvider`（19 个双流块、38 个单流块、宽 3072），权重这一步还没读；
2. [并行度是 provider 的字段](#mb-par)，配方直接赋值；配方名里的「2gpu」是 TP 2 的最小拓扑，README 的命令用 8 卡，多出来的一维就是数据并行 4；
3. [数据配置](#mb-data)的 `path=None` 时用合成数据，给了 Energon 目录就读真实数据。数据里只有 latent 与文本嵌入，编码在训练前由 `examples/models/flux/prepare_energon_dataset_flux.py` 离线算好。

按 8 卡、global batch 16、micro batch 1 算账（按公式估算，与[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)同口径）：

| 项 | 数 | 怎样来的 |
|---|---:|---|
| 每个数据并行 rank 每步的 micro batch 数 | 4 | 16 ÷ (1 × 4) |
| 每卡分到的 DiT 参数 | 5.95B | 11.9B ÷ TP 2 |
| 每卡训练状态 | 38.8 GiB | bf16 参数与梯度各 2 字节，fp32 主参数与 Adam 两个矩 12 字节按数据并行 4 分片，合计 7 字节 / 参数 |
| 每卡每步算量 | 446 TFLOPs | 4 × 223 TFLOPs ÷ 2，1024² 一个样本训练 223 TFLOPs |
| 每卡每步时间 | 1.13 s | MFU 0.4，不计 TP 通信 |

Table: Megatron-Bridge FLUX 配方在 8 张 H100 上的每卡账（按公式估算）

### 2. provider：模型结构与并行度在同一个 dataclass 里

**provider 是一份会造模型的配置**：字段写明模型多大、怎样切，调它的 `provide()` 就得到本 rank 该有的那一段模型。它同时继承两个类：Megatron-Core 的 `TransformerConfig`（层数、宽度、头数、TP / PP / CP 大小、重算方式等几百个字段）和 Bridge 的 `ModelProviderMixin`（`provide()` 与 `provide_distributed_model()` 两个方法）。Wan 的 provider：

```python title="megatron/bridge/diffusion/models/wan/wan_provider.py：WanModelProvider（v0.8.0，节选）"
@dataclass
class WanModelProvider(TransformerConfig, ModelProviderMixin[VisionModule]):
    crossattn_emb_size: int = 1536
    num_layers: int = 30
    hidden_size: int = 1536
    qkv_format: str = "thd"
    patch_spatial: int = 2
    text_len: int = 512
    text_dim: int = 4096

    def provide(self, pre_process=None, post_process=None, vp_stage=None):
        return WanModel(self,
                        pre_process=parallel_state.is_pipeline_first_stage(),
                        post_process=parallel_state.is_pipeline_last_stage(), ...)
```

`provide()` 只建本 rank 这一段模型：`pre_process` 与 `post_process` 告诉它自己是不是流水线的第一段、最后一段，各层的线性层按 TP 大小只建 1/TP 的权重。`provide_distributed_model()` 在外面包一圈：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Megatron-Bridge 从配方到一步训练：run_recipe 取配方与 step 函数，setup 由 provider 建出分布式模型，train 循环经 Megatron-Core 的 forward_backward_func 调 step 函数
flowchart TB
    R["<b>run_recipe.py</b><br/>• 配方函数 → ConfigContainer，命令行覆盖字段<br/>• --step_func flux_step → FluxForwardStep()"]
    S["<b>pretrain → setup</b><br/>• 初始化 TP / PP / CP / EP / DP 进程组<br/>• provider.provide_distributed_model()<br/>• 建分布式优化器、数据加载器，读 checkpoint"]
    P["<b>provide_distributed_model</b><br/>• 每个虚拟流水线段调一次 provide()，Qwen3-VL 在里面冻结<br/>• pre_wrap_hook：PEFT 等在包 DDP 前生效<br/>• Float16Module 转 bf16，DDP 包装"]
    T["<b>train → train_step</b><br/>• zero_grad_buffer，optimizer.zero_grad<br/>• forward_backward_func（Megatron-Core）<br/>• optimizer.step；到点 evaluate、save_checkpoint"]
    F["<b>forward_backward_func 的每个 micro batch</b><br/>• 调 step 函数，拿回 (output, loss_func)<br/>• loss_func(output) 得到 loss<br/>• backward；最后一个 micro batch 后同步梯度"]
    G["<b>FluxForwardStep.__call__</b><br/>• flux_data_step：把 batch 搬上卡<br/>• FlowMatchingPipeline.step：采 σ、加噪、前向、MSE<br/>• 返回每个样本的 loss 与 masked_next_token_loss"]
    R --> S
    S --> P
    P -- "模型建好" --> T
    T --> F
    F -- "每个 micro batch" --> G
    classDef core fill:#e3f2fd,stroke:#1565c0
    classDef user fill:#fff3e0,stroke:#b45309
    class S,P,T,F core
    class G user
```

**说明**：

- 蓝色是所有模型共用的 Megatron-Core 与 Bridge 的代码，橙色是 FLUX 专用的 step 函数；LLM 训练走的是同一条路，只是 step 函数换成 `gpt_step`；
- **冻结在包 DDP 之前生效**：Qwen3-VL 的 provider 在 `provide()` 里建好模型后调 `model.freeze(...)`，PEFT 走 `pre_wrap_hook`，都在 `_ddp_wrap` 之前，冻结的参数因此不进梯度 buffer（[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html#三冻结在源码里改了什么)第五章）；
- **反向与 micro batch 循环归 Megatron-Core**：step 函数只做前向，返回输出和一个 `loss_func`，什么时候调 `loss_func`、什么时候 backward、PP 时怎样在各段之间传激活，都由 `forward_backward_func` 决定。

### 3. 一步：forward_backward_func 调 step 函数

写过普通训练循环的人会期待 step 函数直接返回 loss。Megatron 的 step 函数返回的是**一个张量和一个函数**，原因在流水线：模型切成几段放在不同的卡上，只有最后一段算得出 loss，前面几段手里只有中间激活。

![step 函数为什么返回一个函数，而不是 loss](/img/in-post/multimodal-training-frameworks-compared-step-closure.svg)

**说明**：

- 每一段都调同一个 step 函数，它只做自己这一段的前向；
- 框架看这是第几段：不是最后一段，就把激活发给下一段；是最后一段，才调 loss 函数，然后开始反向；
- FLUX 的配方 PP 是 1，只有一段，它既是第一段也是最后一段，走的还是同一套接口。

`FluxForwardStep.__call__` 的主体：

```python title="megatron/bridge/diffusion/models/flux/flux_step.py：FluxForwardStep.__call__（v0.8.0，节选）"
with straggler_timer(bdata=True):
    # !ref fs-data
    batch = flux_data_step(data_iterator)
pipeline_batch = self._prepare_batch_for_pipeline(batch)
with straggler_timer:
    # !ref fs-last +3
    if parallel_state.is_pipeline_last_stage():
        output_tensor, loss, loss_mask = self._training_step_with_pipeline(
            model, pipeline_batch)
    else:
        output_tensor = self._training_step_with_pipeline(model, pipeline_batch)
# !ref fs-loss +2
loss_function = self._create_loss_function(
    loss_mask, check_for_nan_in_loss, check_for_spiky_loss)
return output_tensor, loss_function
```

**说明**：

1. [取数据](#fs-data)只是 `next(dataloader_iter)` 后把张量搬上卡，batch 里是 `latents`、`prompt_embeds`、`pooled_prompt_embeds`，没有像素也没有 token；
2. [最后一段流水线](#fs-last)才算 loss：`_training_step_with_pipeline` 在 bf16 autocast 下调 `FlowMatchingPipeline.step`，把逐元素的 loss 按样本求平均，得到形状 `[B]` 的 `output_tensor`；
3. [返回的 loss 函数](#fs-loss)是 LLM 训练也在用的 `masked_next_token_loss`：对 `output_tensor × loss_mask` 求和，再由 Megatron-Core 按样本数归一，名字里的 next token 在这里只是沿用。

`FluxForwardStep` 构造时传了 `cfg_dropout_prob=0.0`，注释是 "No CFG dropout in Megatron training"：Megatron-Bridge 的 FLUX 训练默认不做 CFG 置空（适配器里有整批换成全零张量的实现，概率设成 0），无条件分支在训练里学不到，细节在[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)。另外 `FlowMatchingPipeline.step` 每个 micro batch 都对 loss 调 `.item()` 做爆炸检查（大于 100 就抛异常），再收集十来个 `.item()` 指标，每一次都是一次 CPU 与 GPU 的同步。

### 4. 数据：离线编码、Energon 与打包

Megatron-Bridge 的三个多模态配方，数据都从 Energon（WebDataset 分片加索引）进来，区别在样本里装的是什么：

| 配方 | 样本里有什么 | 编码在哪 | 怎样组 batch |
|---|---|---|---|
| FLUX | latent、T5 序列、CLIP 池化向量 | 离线：`prepare_energon_dataset_flux.py`，fp32 | micro batch 1，不打包 |
| Wan | latent、umT5 序列 | 离线：`prepare_dataset_wan.py`，fp16 | Energon 在线打包，`packing_buffer_size` 200，THD 布局 |
| Qwen3-VL | 图像与对话文本 | 训练时：ViT 在模型里，HF processor 在数据加载进程里 | 预训练配方用合成数据；SFT 读 Hugging Face datasets 或 Energon |

Table: Megatron-Bridge 三个多模态配方的数据

**说明**：

- **扩散模型的编码一律离线**。训练进程里根本不加载 T5、VAE，训练卡上只有 DiT，代价是存储与每轮固定的裁剪，账在[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html#五编码每步现算还是预先算好能省下什么)；
- **Wan 必须打包**：一条视频几万到十几万 token、各条长度不同，`WanForwardStep` 从 batch 里的 `seq_len_q`、`seq_len_kv` 构出 self-attention 与 cross-attention 两套 `PackedSeqParams`，细节在[《变长样本》](/variable-length-samples-bucketing-and-packing.html#五序列打包把不同形状拼进一条序列)；
- **Wan 14B 的配方是 8 卡 TP 2 × CP 4**，开 SP 与全量重算，global batch 1：一步只训一条打包好的序列，整台机器都在处理它，数据并行是 1。

### 5. Qwen3-VL：同一套骨架上的冻结开关

Qwen3-VL 走的是同一条路，三处不同：

1. **provider 由 `AutoBridge` 生成**：`AutoBridge.from_hf_pretrained("Qwen/Qwen3-VL-8B-Instruct").to_megatron_provider(load_weights=False)`，按 Hugging Face 的模型类 `Qwen3VLForConditionalGeneration` 找到注册过的 `Qwen3VLBridge`，填出 `Qwen3VLModelProvider`；
2. **冻结是 provider 的三个字段**：8B 预训练配方设 `freeze_language_model = True`、`freeze_vision_model = True`、`freeze_vision_projection = False`，4 卡 TP 4，只训 merger；SFT 配方三个都是 False，2 卡 TP 2；
3. **step 函数是 `qwen3_vl_step`**，视觉编码器在模型的前向里，和语言模型在同一个 `forward_backward_func` 里跑，loss 是普通的下一个 token 交叉熵。

30B-A3B 的配方是 TP 4 × PP 2 × EP 4，235B 的是 TP 4 × PP 16 × CP 2 × EP 8、256 卡。这两个规模在另外两个框架里没有对应的配方：视觉编码器在流水线第一段上带来的气泡，是[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)的主题。

### 6. 验证与 checkpoint：只算验证 loss，没有 EMA

- **验证**：`train()` 的循环每 `eval_interval` 步调 `evaluate_and_print_results`，用同一个 step 函数在验证集上只做前向，`eval_iters` 个 micro batch 求平均 loss。不采样、不出图。`FluxForwardStep` 在评估时会把 batch 存到 `state._last_batch`，注释说是留给验证回调用的，v0.8.0 里还没有读它的回调；
- **checkpoint**：`torch_dist` 格式（Megatron 的分布式 checkpoint），`fully_parallel_save=True` 让各数据并行 rank 分担写；Energon 的数据加载状态另存在 checkpoint 目录的 `energon/` 下，每个 DP rank 一个文件；
- **没有 EMA**：Megatron-Bridge 的扩散配方里没有滑动平均。EMA 的显存账（FLUX 一份 fp32 是 44 GiB）在[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)。

### 7. 小结

1. **Megatron-Bridge 只有一个训练入口**：`run_recipe.py` 取配方函数与 step 函数，`pretrain` 建模型、跑循环，与 LLM 训练同一条路。
2. **provider 把模型结构与并行度放在同一个 dataclass 里**，`provide()` 按本 rank 的 TP、PP 位置只建自己那一段；冻结与 PEFT 在包 DDP 之前生效。
3. **step 函数只管前向与 loss**，反向、micro batch 循环、梯度同步都归 Megatron-Core；FLUX 的 step 函数默认不做 CFG 置空，每个 micro batch 有十来次 `.item()` 同步。
4. **扩散模型的编码一律离线**，Wan 用 Energon 在线打包；验证只算 loss，没有采样与 EMA。

## 五、diffusers：一个脚本加 accelerate

### 1. main(args) 的结构

diffusers 的训练代码不在库里，在 `examples/` 下，一个模型一个或几个脚本。`train_dreambooth_flux.py` 共 1,870 行，从解析参数到保存权重都在一个 `main(args)` 函数里：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：diffusers 的 train_dreambooth_flux.py：main(args) 里依次建 Accelerator、读五个组件、设冻结与精度、交给 accelerator.prepare，再跑训练循环
flowchart TB
    A["<b>Accelerator(...)</b><br/>• mixed_precision、gradient_accumulation_steps<br/>• 并行方式来自 accelerate 的配置文件"]
    B["<b>读五个组件</b><br/>• 调度器、VAE、transformer：diffusers 的 from_pretrained<br/>• CLIP、T5：transformers 的 from_pretrained"]
    C["<b>冻结与精度</b><br/>• transformer.requires_grad_(True)，其余 False<br/>• VAE、文本编码器转成 bf16，transformer 留 fp32"]
    D["<b>只有一个 prompt 时</b><br/>• 先编码一次 instance prompt<br/>• 删掉两个文本编码器，释放显存"]
    E["<b>accelerator.prepare</b><br/>• transformer、优化器、数据加载器、学习率调度<br/>• 按配置包成 DDP、DeepSpeed 或 FSDP"]
    F["<b>训练循环</b><br/>• accumulate 里：编码、加噪、前向、反向、更新<br/>• 到点 save_state；每 N 轮主进程上采样验证"]
    G["<b>结束</b><br/>• FluxPipeline.from_pretrained(..., transformer=...)<br/>• save_pretrained：直接是 diffusers 格式"]
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

**说明**：

- **所有东西都在脚本里**：组件怎样读、哪些冻结、用什么精度、一步怎样算，全是脚本的局部变量与几十个命令行参数；改训练方式就是改这个文件；
- **accelerate 只接管四样东西**：`prepare` 包过的 transformer、优化器、数据加载器、学习率调度。VAE 和文本编码器不经过 `prepare`，每个进程各放一份，不分片。

### 2. 循环体：编码、加噪、loss 都在脚本里

```python title="examples/dreambooth/train_dreambooth_flux.py：训练循环（v0.44.0，节选）"
for step, batch in enumerate(train_dataloader):
    with accelerator.accumulate(models_to_accumulate):
        pixel_values = batch["pixel_values"].to(dtype=vae.dtype)
        # !ref df-vae +3
        model_input = vae.encode(pixel_values).latent_dist.sample()
        model_input = ((model_input - vae.config.shift_factor)
                       * vae.config.scaling_factor)
        ...
        noisy_model_input = (1.0 - sigmas) * model_input + sigmas * noise
        # !ref df-guid +1
        guidance = torch.tensor([args.guidance_scale], device=accelerator.device)
        guidance = guidance.expand(model_input.shape[0])
        model_pred = transformer(hidden_states=packed_noisy_model_input,
                                 timestep=timesteps / 1000, guidance=guidance,
                                 pooled_projections=pooled_prompt_embeds,
                                 encoder_hidden_states=prompt_embeds,
                                 txt_ids=text_ids, img_ids=latent_image_ids,
                                 return_dict=False)[0]
        ...
        # !ref df-bwd +3
        accelerator.backward(loss)
        if accelerator.sync_gradients:
            accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()
```

**说明**：

1. [VAE 编码](#df-vae)每步现算，取 `latent_dist.sample()`；`--cache_latents` 一类的缓存在 LoRA 脚本里，见[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html#五编码每步现算还是预先算好能省下什么)；
2. [guidance](#df-guid)：FLUX.1-dev 是蒸馏过 guidance 的模型，transformer 多一个 guidance 输入，微调时固定传 `--guidance_scale`（默认 3.5）；torchtitan 从头预训练的 `FluxModel` 没有这个输入；
3. [反向与更新](#df-bwd)写在脚本里，`accelerator.backward` 负责混合精度的缩放与梯度累积，`accumulate` 上下文在累积未满时跳过梯度同步。

### 3. 冻结编码器与精度

脚本里的注释说得很直接："For mixed precision training we cast all non-trainable weights (vae, text_encoder and transformer) to half-precision as these weights are only used for inference"。具体做法：

- **冻结**：`vae.requires_grad_(False)`，两个文本编码器默认也是 False；`--train_text_encoder` 时只训 CLIP，T5 仍冻结；
- **精度**：`weight_dtype` 跟着 `--mixed_precision`，VAE 与文本编码器 `.to(device, dtype=weight_dtype)`；transformer 读进来是 fp32，由 accelerate 在前向时 autocast；
- **只有一个 prompt 时**：DreamBooth 常见的情形是所有图共用一个 instance prompt，脚本先把它编码一次，然后 `del text_encoder_one, text_encoder_two` 并清空缓存，T5 的 9 GiB 在训练开始前就离开了显存；
- **FLUX.2 的 LoRA 脚本更进一步**：`--offload` 让 VAE 与文本编码器不用时待在 CPU 上，`--fsdp_text_encoder` 用 `training_utils.wrap_with_fsdp` 把文本编码器分片，`--remote_text_encoder` 干脆不在本地加载文本编码器，经 Hugging Face 的推理 API 远程算嵌入。

四种做法正好对应[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)的每卡一份、FSDP 分片、CPU offload 与预先算好，diffusers 把它们做成了每个脚本的命令行开关。

### 4. EMA 与验证

FLUX 的脚本没有 EMA。`train_text_to_image_sdxl.py` 有，用法是：

```python title="examples/text_to_image/train_text_to_image_sdxl.py：EMA 的三处（v0.44.0，节选）"
# !ref ema-init +3
ema_unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path,
                                                subfolder="unet", ...)
ema_unet = EMAModel(ema_unet.parameters(), model_cls=UNet2DConditionModel,
                    model_config=ema_unet.config)
...
if accelerator.sync_gradients:
    if args.use_ema:
        # !ref ema-step
        ema_unet.step(unet.parameters())
...
if args.use_ema:
    # !ref ema-val +1
    ema_unet.store(unet.parameters())
    ema_unet.copy_to(unet.parameters())
```

**说明**：

- [EMA 是一份完整的 fp32 副本](#ema-init)，不经过 `accelerator.prepare`，每个进程各存一份，不分片；
- [每个优化器步更新一次](#ema-step)：`EMAModel.step` 对每个参数做 `s_param.sub_((1 - decay) * (s_param - param))`，DeepSpeed ZeRO-3 时先 `GatheredParameters` 把分片收齐；
- [验证前把 EMA 权重换进模型](#ema-val)，验证完 `restore` 换回来。

验证在 FLUX 脚本里是：每 `--validation_epochs` 轮，**只在主进程上**重新读两个文本编码器，用 `unwrap_model(transformer)` 拼成一个 `FluxPipeline`，生成 `--num_validation_images` 张图。其他进程不等它，直接进下一轮，在下一个梯度 all-reduce 处等主进程回来，所以整个训练仍然停着。这是参数每卡一份（DDP、ZeRO-2）时的情形；参数分片（ZeRO-3、FSDP）时，前向要所有 rank 一起 all-gather 参数，只有主进程进入的这段验证等不到其他 rank，不能原样用。

checkpoint 是 `accelerator.save_state`，脚本注册了 `save_model_hook`，把 transformer 用 `save_pretrained` 写成 diffusers 格式的子目录。FLUX 脚本只在主进程上调 `save_state`；SDXL 脚本在 DeepSpeed 下让每个进程都调，注释是 "DeepSpeed requires saving weights on every device"。

### 5. 并行由 accelerate 配置决定

脚本里没有任何并行代码，`accelerate launch` 读配置文件，`prepare` 时包成：

| `distributed_type` | transformer 的状态 | 全量微调 FLUX 每卡训练状态（8 卡） |
|---|---|---:|
| `MULTI_GPU`（DDP） | 每卡一份完整的 fp32 参数、梯度、AdamW 状态 | 177 GiB，放不下 |
| `DEEPSPEED`（ZeRO-2） | 参数每卡一份，梯度与优化器状态分片 | 44 GiB 参数 + 133 GiB ÷ 8 = 61 GiB |
| `DEEPSPEED`（ZeRO-3）或 `FSDP` | 参数、梯度、优化器状态都分片 | 22 GiB |

Table: diffusers 全量微调 FLUX.1-dev 时 accelerate 三种包装的每卡训练状态（按公式估算，fp32 参数、梯度与 AdamW，16 字节 / 参数）

**说明**：

- 全量微调 FLUX 至少要 ZeRO-2，激活还要另算；所以 diffusers 的 FLUX 训练多数是 LoRA，README 说 rank 16 的 LoRA（训练全部组件时）也可能超过 40 GB；
- 没有 TP、PP、CP：一条序列放不进一张卡的视频训练，diffusers 的脚本做不了。

### 6. 小结

1. **diffusers 的训练是单文件脚本**：读组件、冻结、精度、一步的计算都写在 `main(args)` 里，accelerate 只包 transformer、优化器、数据加载器与学习率调度。
2. **冻结编码器的几种放法都做成了命令行开关**：每卡一份、编码一次后删掉、`--offload`、`--fsdp_text_encoder`、`--remote_text_encoder`。
3. **EMA 只在 SDXL 等脚本里，FLUX 脚本没有；有 EMA 的脚本是每卡一份完整副本**；验证只在主进程上采样，其他进程在下一次 all-reduce 处等它；参数分片（ZeRO-3、FSDP）时这段验证不能原样用。
4. **并行由 accelerate 配置决定**，只有数据并行一维（加上 ZeRO / FSDP 的分片），全量微调 12B 的 DiT 要 ZeRO-2 以上。

## 六、Hugging Face 权重怎样进出

> **训练出来的权重怎样回到 Hugging Face 格式？为什么 Megatron 要把 q、k、v 交错存放？[^q3]**

### 1. 三种做法

三个框架的模型类不同，权重的进出也不同：

| | 进来 | 出去 | 要转换什么 |
|---|---|---|---|
| diffusers | `FluxTransformer2DModel.from_pretrained` | `save_pretrained` | 不转换：训练用的就是 Hugging Face 上那个类 |
| torchtitan | `CheckpointManager.Config` 的 `initial_load_in_hf`，经 `FluxStateDictAdapter.from_hf` | 同一处的 `last_save_in_hf`，经 `to_hf` 写 safetensors | 改名；拆合 q、k、v 与 mlp 的融合投影；最后一层 adaLN 的 shift 与 scale 对调 |
| Megatron-Bridge | `convert_checkpoints.py import`（FLUX、Wan）；VLM 可以把 `checkpoint.pretrained_checkpoint` 直接指向 HF 目录 | `convert_checkpoints.py export`；训练中 `also_save_hf_checkpoint` 另存一份 | 改名；q、k、v 按组交错；按 TP、PP 切到各 rank |

Table: 三个框架里 Hugging Face 权重的进出

**说明**：

- torchtitan 与 Megatron-Bridge 转换的都只是**训练的那个模型**：torchtitan 的 adapter 只管 DiT，T5、CLIP 直接用 transformers 读；Megatron-Bridge 导出的 FLUX、Wan 目录只有 transformer，README 要求复制原来的 HF 目录、替换 `transformer/` 子目录，才是一个能用 diffusers 加载的完整 pipeline；
- Megatron-Bridge 的转换是**流式**的：`export_hf_weights` 按参数逐个从各 rank 收齐、转换、写出，不需要先在一个进程里拼出整个模型。

### 2. Megatron 为什么交错 q、k、v

Qwen3-VL-8B 的语言模型每层有 32 个 q 头、8 个 KV 头，每 4 个 q 头共用一组 k、v（GQA）。Hugging Face 把 q、k、v 存成三个张量，Megatron 存成一个 `linear_qkv`：

![Hugging Face 权重与两个训练框架内部布局的换算](/img/in-post/multimodal-training-frameworks-compared-weight-layout.svg)

`QKVMapping` 调的是 `merge_qkv_weights`，核心是一个按组循环：

```python title="megatron/bridge/models/conversion/param_mapping.py：merge_qkv_weights（v0.8.0，节选）"
q_reshaped = q.view(head_num, q_head_size, hidden_size)          # [32, 128, 4096]
k_reshaped = k.view(num_query_groups, head_size, hidden_size)    # [8, 128, 4096]
v_reshaped = v.view(num_query_groups, head_size, hidden_size)    # [8, 128, 4096]
# Interleave in Megatron pattern: [q1...qn, k1, v1, q1...qn, k2, v2, ...]
qkv_weights = []
for i in range(num_query_groups):
    q_group = q_reshaped[i * heads_per_group : (i + 1) * heads_per_group]
    k_group = k_reshaped[i : i + 1]
    v_group = v_reshaped[i : i + 1]
    qkv_weights.extend([q_group, k_group, v_group])
```

**说明**：

1. **TP 沿 dim 0 等分 `linear_qkv`**：列并行的线性层把输出维切成 TP 份，rank $$r$$ 拿第 $$r$$ 段。按组交错之后，TP 4 的每一段正好是两个完整的组：8 个 q 头和它们共用的 2 组 k、v，各 rank 的 attention 不需要和别的 rank 交换任何东西；
2. **TP 大小受 KV 头数约束**：Megatron-Core 的 `TransformerConfig` 要求 KV 头数与 TP 大小一个整除另一个；TP 大于 KV 头数时每个 rank 拿一整组、k、v 在几个 rank 上重复。换 TP 大小不用重新转换：转换只做交错，按 TP 切分发生在加载时。

不交错会怎样，把 48 个头排开就能看到：

![q、k、v 直接相接再切，没有一张卡能单独算](/img/in-post/multimodal-training-frameworks-compared-qkv-cut.svg)

首尾相接成 `[q | k | v]` 再切 4 份，每份 1536 行。q 占前 4096 行，所以 rank 0、1 拿到的全是 q，rank 2 是 1024 行 q 加 512 行 k，rank 3 是 512 行 k 加 1024 行 v。

### 3. torchtitan 拆开融合的投影

torchtitan 的 FLUX 用的是 BFL 原始实现的结构：single block 把 q、k、v 与 mlp 的输入投影融合成一个 `linear1`（$$3 \times 3072 + 12288 = 21504$$ 行），double block 把 q、k、v 融合成 `qkv`。Hugging Face 上 diffusers 格式的 FLUX 是分开的 `to_q`、`to_k`、`to_v`、`proj_mlp`。`FluxStateDictAdapter.to_hf` 按 `[3072, 3072, 3072, 12288]` 用 `torch.split` 拆开，`from_hf` 反过来拼起来。

**FSDP 的分片线与这些语义边界无关**：FSDP 8 把 `linear1` 沿 dim 0 每 2688 行切一片，第一条分片线落在 q 的中间。这没有关系，FSDP 的分片只是存储，前向前 all-gather 成整块再算；而 TP 的切口决定每个 rank 算什么，必须落在头的边界上。这是两个框架权重布局要求不同的根本原因。

最后一层 `final_layer.adaLN_modulation` 的输出是 `[shift, scale]` 两段，diffusers 的 `norm_out.linear` 是 `[scale, shift]`，`_swap_scale_shift` 把两段对调。这种顺序差异不报错、形状完全对得上，加载后生成的图却是错的，是转换代码里最容易漏的一类。

### 4. 小结

1. **diffusers 不转换，torchtitan 与 Megatron-Bridge 各有一层转换**：torchtitan 是 `StateDictAdapter` 的改名与拆合，Megatron-Bridge 是 `MegatronModelBridge` 的映射表（`AutoMapping`、`QKVMapping` 等）加按 TP / PP 切分。
2. **Megatron 按 query group 交错 q、k、v**，让 TP 沿 dim 0 等分时每个 rank 拿到完整的组；FSDP 的分片只是存储，不需要对齐语义边界。
3. **转换只覆盖训练的模型**：导出后要和原来的 VAE、文本编码器、调度器拼回一个完整的 pipeline。

## 七、逐环节对照与选型

> **有一个新任务，按什么判断该用哪个框架？[^q4]**

### 1. 十个环节在三个框架里的位置

| 环节 | torchtitan v0.5.0（FLUX） | Megatron-Bridge v0.8.0（FLUX、Wan、Qwen3-VL） | diffusers v0.44.0（`train_dreambooth_flux.py`） |
|---|---|---|---|
| 入口 | `run_train.sh`，`MODULE=torchtitan_recipes.models.flux CONFIG=flux_dev` | `scripts/training/run_recipe.py --recipe … --step_func …` | `accelerate launch train_dreambooth_flux.py …` |
| 配置 | `torchtitan_recipes/models/flux.py::flux_dev` → `FluxTrainer.Config` | `recipes/{flux,wan,qwen_vl}/h100/*.py` → `ConfigContainer` | `argparse` 的 `args` + accelerate 配置文件 |
| 模型构建 | `TrainingEngine`：meta 设备 → `FluxModel.parallelize` → `init_weights` | provider 的 `provide_distributed_model`（`models/model_provider.py::get_model`） | `FluxTransformer2DModel.from_pretrained` → `accelerator.prepare` |
| 取数据 | `data.py::FluxSampleProcessor`，Grain 加载器，HF datasets 流式读 WebDataset | Energon：`diffusion/data/{flux,wan}/*_taskencoder.py`；VLM SFT 读 HF datasets | `DreamBoothDataset`（图像目录或 HF datasets） |
| 冻结编码 | 每步现算：`FluxModel.preprocess_inputs` 调 `utils.py::preprocess_data`；T5 FSDP（`_parallelize_encoders`） | FLUX、Wan 离线：`examples/models/{flux,wan}/prepare_*`；Qwen3-VL 的 ViT 在模型里，`freeze_*` 开关 | 每步现算 VAE；文本编码一次或每步 |
| 采时间步、加噪 | `FluxModel.preprocess_inputs`，`torch.rand` | `FlowMatchingPipeline.step`，logit-normal | 脚本循环，`compute_density_for_timestep_sampling` |
| 前向 | `model.py::FluxModel` | `diffusion/models/flux/flux_model.py`、`wan/wan_model.py`（Megatron-Core 层） | diffusers 的 `FluxTransformer2DModel` |
| loss | `components/loss.py::MSELoss` | `compute_loss` + `masked_next_token_loss` | 脚本里 `torch.mean(weighting × (pred − target)²)` |
| 反向与优化器 | `training_engine.py`：`loss.backward()`、`optim_step()` | Megatron-Core `forward_backward_func`；分布式优化器 | `accelerator.backward`；`optimizer.step()` |
| 并行 | `FluxModel.parallelize`：重算、CP、FSDP / HSDP | provider 的 TP、PP、CP、EP；DDP / 分布式优化器 / Megatron FSDP | accelerate：DDP、DeepSpeed、FSDP |
| EMA | `components/optim/ema.py::EMA`，默认关 | 无 | `training_utils.py::EMAModel`（SDXL 等脚本有，FLUX 脚本没有） |
| 验证 | `validator.py::FluxValidator`，默认关：采样出图 + 验证 loss，所有卡 | `training/eval.py::evaluate`：验证 loss | `log_validation`：主进程采样出图 |
| checkpoint | `components/checkpointer/dcp.py`：DCP | `training/checkpointing.py`：`torch_dist` + Energon 状态 | `accelerator.save_state` + `save_pretrained` |
| HF 权重 | `state_dict_adapter.py::FluxStateDictAdapter` | `diffusion/conversion/*/…_bridge.py`、`models/qwen_vl/qwen3_vl_bridge.py` | 原生格式 |

Table: 一个训练步的各环节在三个框架里的文件与类

### 2. 三种出发点，各自的代价

| 维度 | torchtitan v0.5.0 | Megatron-Bridge v0.8.0 | diffusers v0.44.0 |
|---|---|---|---|
| 出发点 | 用 PyTorch 原生原语（FSDP2、DTensor、DCP、compile）展示可组合的大规模训练 | 把 Megatron-Core 的大规模训练能力开放给 Hugging Face 上的模型 | 让用户在一两张卡上微调 Hugging Face 上的扩散模型 |
| 一步的代码归谁 | 通用训练引擎；模型只实现 `preprocess_inputs` | 用户传入的 step 函数，循环归 Megatron-Core | 用户脚本 |
| 多模态配方 | FLUX；Qwen3.5 有带视觉编码器的模型代码，没有给训练配方 | FLUX、Wan、Qwen3-VL、Qwen3.5-VL 等 | 多种 DreamBooth / LoRA、SDXL、FLUX.2 脚本 |
| 规模 | 单机到几台机：12B DiT FSDP 8 每卡训练状态约 22 GiB | 几卡到几百卡：Qwen3-VL 235B 配方 256 卡，Wan 14B 一条序列用满 8 卡 | 单卡到单机：多数是 LoRA；全量微调 12B 要 ZeRO-2 以上 |
| 并行维度 | FSDP、[HSDP](# "tip: Hybrid Sharded Data Parallel：机内 FSDP 分片、机间复制，跨机只同步梯度。")、[CP](# "tip: Context Parallel，上下文并行：把一条序列按 token 切到多卡，attention 时交换 K、V。")（FLUX） | DP（分布式优化器）、TP、[SP](# "tip: Sequence Parallel，序列并行：在 TP 组内把 LayerNorm、dropout 等按序列维切开，配合 TP 省激活。")、[PP](# "tip: Pipeline Parallel，流水线并行：按层把模型切成几段放在不同的卡上，用 micro-batch 填满流水线。") / VPP、CP、[EP](# "tip: Expert Parallel，专家并行：MoE 的各个专家放在不同的卡上，token 经 all-to-all 发到所在的卡。")、Megatron FSDP，可以组合 | 由 accelerate 决定：[DDP](# "tip: Distributed Data Parallel，数据并行：每卡一份完整模型，反向后对梯度做 all-reduce。")、DeepSpeed ZeRO、FSDP，只有数据并行一维 |
| 冻结编码器 | 训练卡上每步现算，T5 用 FSDP 分片 | 离线算好；VLM 的 ViT 在模型里，用冻结开关 | 训练卡上，能省就省：编码一次、offload、FSDP、远程 |
| 数据 | HF datasets 流式读 WebDataset | Energon 索引、打包；VLM 可用 HF datasets | HF datasets 或图像目录，分桶（部分脚本） |
| [EMA](# "tip: Exponential Moving Average，指数滑动平均：训练时另存一份参数的滑动平均，生成时用它。") 与采样验证 | 都有，默认都关；验证不会换上 EMA 权重 | 都没有，只有验证 loss | 采样验证都有；EMA 是 SDXL 等脚本有，FLUX 脚本没有 |
| 上手成本 | 中：纯 PyTorch，`models/flux/` 约 4,200 行 | 高：Megatron-Core、Transformer Engine、配方体系，推荐在 NVIDIA 容器里跑 | 低：一个 1,870 行的脚本，改命令行参数 |
| 付出的代价 | 编码器占训练卡的显存与时间；FLUX 没接 TP、PP；验证、checkpoint、EMA 都要自己写进配方 | 上手要懂 provider、TP 布局、step 函数、micro batch 调度；扩散配方默认不做 CFG 置空、无 EMA、无采样验证；仓库已归档 | 不能把一个模型切到多卡算；每个脚本各写一遍，同一个机制在不同脚本里实现不一 |

Table: 三个框架的出发点、能力与代价

### 3. 按任务选

| 任务 | 选择 | 理由 |
|---|---|---|
| 在自有图上微调 FLUX、做 LoRA | diffusers | 脚本现成，冻结编码器的省显存开关最全，输出直接是 diffusers 格式 |
| 从头预训练一个几 B 到十几 B 的文生图 DiT，几十张卡 | torchtitan 或 Megatron-Bridge | FSDP 足够时 torchtitan 代码短、改得动；EMA、CFG 置空、采样验证都有现成的；Megatron-Bridge 这三样要自己加 |
| 训视频 DiT，一条样本几万 token | Megatron-Bridge | 要 CP 与打包；Wan 配方离线编码、Energon 打包、TP × CP 都是现成的 |
| VLM 分阶段训练（先训 merger，再全量） | Megatron-Bridge | provider 的三个冻结开关，`AutoBridge` 从 Hugging Face 直接起步 |
| MoE 的 VLM（30B-A3B、235B） | Megatron-Bridge | 只有它有 VLM 的 EP 与 PP 组合配方；torchtitan 的 Qwen3.5 有带视觉编码器的 MoE 模型代码，README 写明没有给训练配方 |
| 把训好的模型蒸馏成少步 | FastGen 或 FastVideo | 三家都没有 DMD 一类的训练，见[《步数蒸馏训练》](/few-step-distillation-training-three-networks.html) |
| 研究一种新的并行或编译方式 | torchtitan | 每一层都是 PyTorch 原语，改一处就能看到效果 |

Table: 按任务选框架

这几个选择背后是同一个判断：**模型能不能整个放进一张卡做前向和反向**。能（加 FSDP 分片状态）就不需要 Megatron-Core 的多维切分，torchtitan 与 diffusers 的简单就是优势；不能（视频的长序列、几百 B 的 MoE），TP、PP、CP、EP 就是必需的，Megatron-Bridge 的复杂是为这个付的。

> [!NOTE] 新项目还能选 Megatron-Bridge 吗
> 表里的 Megatron-Bridge 指独立仓库的 v0.8.0，它不再更新。新项目按任务分：
>
> - **训 VLM**：可以关注 Megatron-LM 的 `megatron/bridge/`。`main` 分支里已经有 Qwen3.5-VL 等模型的训练配方，但还没有带着它的正式版；
> - **训图像、视频的 DiT**：到 2026-12-31 那边还没有 FLUX 与 Wan，先看下一节的 NeMo AutoModel 与 VeOmni。

### 4. 同类框架：NeMo AutoModel 与 VeOmni

这两个框架走的是中间路线：模型直接用 Hugging Face 上的类，不转权重；并行用 PyTorch 原生的 FSDP2，再补上序列并行与专家并行。

| | NeMo AutoModel v0.7.0 | VeOmni v0.1.15 |
|---|---|---|
| 谁在做 | NVIDIA | 字节跳动 Seed |
| 并行 | FSDP2、HSDP、Megatron-FSDP，加 TP、CP、SP、PP、EP（各模型支持的维度不同） | FSDP2（可设复制组），加 Ulysses 序列并行、EP |
| 多模态理解 | Hugging Face 上的多种 VLM | Qwen2 / 2.5 / 3-VL、Qwen3-VL MoE、Qwen Omni 等 |
| 图像、视频生成 | FLUX、Qwen-Image、Wan2.1、Wan2.2-T2V-A14B、Hunyuan 的预训练与 LoRA | Wan2.1-I2V-14B、Qwen-Image 2.1、LTX-2.3、MiniMax H3 等 |
| 与正文三家比 | 权重进出像 diffusers，并行接近 Megatron-Bridge | 权重进出像 diffusers，并行像带序列并行的 torchtitan |
| 适合 | 想直接用 HF 模型、又要多维并行的新项目 | VLM 与全模态模型；要同时支持英伟达卡与昇腾等 NPU |

Table: 两个同类框架（按各自 README 与配方目录整理，没有跑过）

以 VeOmni 的 Wan 配方为例：`ulysses_size: 4`，全局 batch 8、每卡 micro batch 1，4 张卡合训一段视频。同一件事，Megatron-Bridge 写成 TP 2 × CP 4：一个只切序列，一个连权重也切，差别在[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)里算过。

### 5. 在卡上把一步对到函数

有 8 张 H100 的读者，可以在三个框架里各采一步的时间线，把第 1 节那张表的每一行对到 profiler 里的一段：

1. **torchtitan**：在自己的配方函数里设 `config.profiler = Profiler.Config(trace=KinetoTraceProfiler.Config(freq=100))`（两个类在 `torchtitan/observability/profiler.py`），trace 写在输出目录的 `profiling/traces/` 下。在 trace 里找 T5 前向那一段的 NCCL all-gather 是否与计算重叠，`preprocess_data` 占一步的几成；
2. **Megatron-Bridge**：在 `run_recipe.py` 的命令后加 `profiling.use_pytorch_profiler=true profiling.profile_step_start=10 profiling.profile_step_end=12`，看一步里 4 个 micro batch 的前向与反向，以及 `FlowMatchingPipeline.step` 里 `.item()` 造成的同步空隙；
3. **diffusers**：脚本没有内置 profiler，在训练循环外包一层 `torch.profiler.profile(schedule=torch.profiler.schedule(wait=5, warmup=2, active=2))`，每步末尾调 `prof.step()`；看 VAE 编码、transformer 前向反向、优化器各占多少，以及验证那一轮其他进程在 all-reduce 处等了多久。

三者都用 MFU 0.4 的口径估过一步时间（第三、四章），把实测时间与估算对比，差距大的那一段就是该优化的地方。

### 6. 小结

1. **判断标准是模型能不能整个放进一张卡做前向和反向**：能，用 diffusers 或 torchtitan；不能，用 Megatron-Bridge 这类多维切分的框架。
2. **三家的代价各在一处**：torchtitan 要自己写配方，Megatron-Bridge 上手最难，diffusers 切不了一条序列。
3. **新项目可以看 NeMo AutoModel 与 VeOmni**：直接用 Hugging Face 的模型类，并行比 torchtitan 的 FLUX 多。

## 八、本文小结

1. **一个训练步比 LLM 多四个环节**：冻结编码、采时间步加噪、EMA、采样验证。三个框架的加噪与 loss 是同一行公式，分歧在这一行之外。
2. **torchtitan**：训练步是通用的，FLUX 只实现 `preprocess_inputs`（编码、加噪、CP 切分），`FluxTrainer` 多建三个冻结编码器；编码器每步在训练卡上现算，T5 FSDP 分片；并行只有 FSDP、HSDP、CP；采样验证与 EMA 都有，默认都关。
3. **Megatron-Bridge**：配方函数返回 `ConfigContainer`，provider 把模型结构与并行度放在一起，step 函数只管前向与 loss，反向与 micro batch 归 Megatron-Core；扩散模型的编码离线，Wan 打包，Qwen3-VL 用冻结开关；只算验证 loss，无 EMA，FLUX 默认不做 CFG 置空。
4. **diffusers**：一个脚本、accelerate 包并行；冻结编码器的放法都是命令行开关；有主进程采样验证，EMA 是 SDXL 等脚本有、FLUX 脚本没有；只有数据并行一维。
5. **权重进出**：diffusers 不转换；torchtitan 拆合融合投影、对调 shift 与 scale；Megatron 按 query group 交错 q、k、v，让 TP 等分时每个 rank 拿到完整的组。
6. **选型看一个模型能不能整个放进一张卡做前向反向**：能，用 diffusers（微调）或 torchtitan（预训练）；不能，用 Megatron-Bridge，或同样能多维切分的 NeMo AutoModel、VeOmni。

## 九、自测

1. 三个框架里，FLUX 一步训练的加噪公式、目标与 loss 有什么不同？时间步分布呢？

   <details markdown="1">
   <summary>答案</summary>
   加噪都是 $$x_t = (1-\sigma)x_0 + \sigma\varepsilon$$，目标都是 $$\varepsilon - x_0$$，loss 都是 MSE。不同的是 $$\sigma$$ 的分布：torchtitan 均匀（`torch.rand`）；Megatron-Bridge 的 FLUX 是 logit-normal（均值 0、标准差 1，每个 micro batch 以 10% 的概率整批改均匀），Wan 预训练是标准差 1.5、`flow_shift` 2.5、整批改均匀的概率 20%；diffusers 由 `--weighting_scheme` 选，默认均匀。详见[第二章](#二共同的骨架与三种配置对象)。
   </details>

2. 在 Megatron-Bridge 里训 FLUX，反向传播是谁调的？step 函数返回什么？

   <details markdown="1">
   <summary>答案</summary>
   Megatron-Core 的 `forward_backward_func`。它对每个 micro batch 调一次 step 函数，step 函数返回每个样本的 loss 张量与一个 `loss_func`（`masked_next_token_loss` 的 partial）；`forward_backward_func` 调 `loss_func` 得到标量，再做反向，最后一个 micro batch 后同步梯度。详见[第四章](#四megatron-bridge配方provider-与-step-函数)。
   </details>

3. Megatron-Bridge 的 FLUX 配方在 8 张 H100 上跑（TP 2，global batch 16，micro batch 1），每个数据并行 rank 每步几个 micro batch？每卡训练状态约多少？

   <details markdown="1">
   <summary>答案</summary>
   数据并行 = 8 ÷ 2 = 4，micro batch 数 = 16 ÷ (1 × 4) = 4。每卡 5.95B 参数，bf16 参数与梯度 4 字节，fp32 主参数与 Adam 12 字节按 4 分片得 3 字节，合计 7 字节 / 参数，约 41.7 GB = 38.8 GiB。详见[第四章](#四megatron-bridge配方provider-与-step-函数)。
   </details>

4. 用 diffusers 在 8 张 H100 上全量微调 FLUX.1-dev，accelerate 配成 DDP 能不能放下？至少要什么？

   <details markdown="1">
   <summary>答案</summary>
   放不下。transformer 是 fp32，参数、梯度、AdamW 两个矩合计 16 字节 / 参数，11.9B 就是 177 GiB，DDP 每卡一份。ZeRO-2 分掉梯度与优化器状态后每卡约 61 GiB，ZeRO-3 或 FSDP 约 22 GiB，再加激活。详见[第五章](#五diffusers一个脚本加-accelerate)。
   </details>

5. Qwen3-VL-8B 一层的 `linear_qkv` 是什么形状？TP 4 时每个 rank 拿到哪几部分？如果把 q、k、v 首尾相接成 `[q | k | v]` 再切 4 份，会怎样？

   <details markdown="1">
   <summary>答案</summary>
   8 个 query group × (4 个 q 头 + 1 个 k + 1 个 v) × 128 = 6144 行，形状 $$[6144, 4096]$$。TP 4 每个 rank 拿 1536 行，正好两个完整的组（8 个 q 头与 2 组 k、v），bf16 12 MiB。首尾相接时 q 占前 4096 行、k 与 v 各 1024 行，切 4 份后 rank 0、1 全是 q，rank 2 是 q 与 k 各一截，rank 3 是 k 的后半与全部 v，没有一个 rank 能独立算 attention。详见[第六章](#六hugging-face-权重怎样进出)。
   </details>

6. 要训一个 Wan2.1-14B 级别的视频 DiT，一条样本 75,600 个 token。三个框架里哪个有现成的方案？它用什么并行，为什么另外两个不行？

   <details markdown="1">
   <summary>答案</summary>
   Megatron-Bridge 的 Wan 14B 配方：8 卡 TP 2 × CP 4，开 SP 与全量重算，Energon 在线打包，编码离线。一条样本的激活全量重算也要约 39 GiB，加上训练状态一张卡放不下，必须把序列切到多卡（CP）。torchtitan 的 FLUX 有 CP，但没有视频模型与打包；diffusers 只有数据并行一维，切不了一条序列。详见[第四章](#四megatron-bridge配方provider-与-step-函数)、[第七章](#七逐环节对照与选型)。
   </details>

[^q0]: 编码器：torchtitan 放在训练卡上每步现算，T5 按 block 用 FSDP 分片、CLIP 与 VAE 每卡一份；Megatron-Bridge 的 FLUX 与 Wan 在训练前离线算好，训练进程不加载编码器，Qwen3-VL 的 ViT 在模型里、用 provider 的 `freeze_*` 开关冻结；diffusers 放在训练卡上，只有一个 prompt 时编码一次后删掉，FLUX.2 的脚本还有 `--offload`、`--fsdp_text_encoder`、`--remote_text_encoder`。数据管线：torchtitan 用 HF datasets 流式读 WebDataset，在 CPU 上解码裁剪；Megatron-Bridge 用 Energon（WebDataset 加索引），Wan 在线打包；diffusers 读图像目录或 HF datasets。并行：torchtitan 的 FLUX 有 FSDP、HSDP、CP 三种；Megatron-Bridge 有数据并行（分布式优化器）、TP、SP、PP、CP、EP，可以全部组合；diffusers 由 accelerate 决定，只有数据并行一维（DDP、DeepSpeed ZeRO、FSDP）。详见[第三章](#三torchtitan通用训练器加一个预处理)、[第四章](#四megatron-bridge配方provider-与-step-函数)、[第五章](#五diffusers一个脚本加-accelerate)。
[^q1]: Megatron-Bridge 适合模型放不进一张卡做前向反向的任务：大规模 VLM（Qwen3-VL 235B 配方 256 卡）、MoE（要 EP 与 PP）、视频 DiT（Wan 14B 一条序列 TP 2 × CP 4 用满 8 卡），代价是上手成本最高，扩散配方没有 EMA 与采样验证、默认不做 CFG 置空。torchtitan 适合单机到几台机、FSDP 能放下的文生图预训练（12B DiT FSDP 8 每卡约 22 GiB）与读懂机制、试验 PyTorch 原生并行，代码短，EMA 与采样验证现成（默认关），但 FLUX 没有 TP、PP。diffusers 适合微调、LoRA、DreamBooth，冻结编码器的省显存开关最全、输出直接可用，只有数据并行一维，全量微调 12B 要 ZeRO-2 以上。详见[第七章](#七逐环节对照与选型)。
[^q2]: 三家的分工是「框架循环 + 模型预处理」「框架循环 + step 函数」「全在一个脚本」。**torchtitan** 由通用的 `Trainer.train_step` 推动，引擎先调 `FluxModel.preprocess_inputs`（编码、采 σ 加噪、CP 切分），再前向、`MSELoss`、`backward`、`optim_step`；checkpoint、验证与 EMA 要在配方里配上才有。**Megatron-Bridge** 由 Megatron-Core 的 `forward_backward_func` 推动，它对每个 micro batch 调一次 `FluxForwardStep`（取 latent、加噪、前向，返回张量和 loss 函数），反向与梯度同步都归它。**diffusers** 由 `train_dreambooth_flux.py` 的 `main(args)` 自己推动，编码、加噪、前向、loss 都写在循环里，只有反向与梯度裁剪经过 `accelerator`。详见[第三章](#三torchtitan通用训练器加一个预处理)、[第四章](#四megatron-bridge配方provider-与-step-函数)、[第五章](#五diffusers一个脚本加-accelerate)，文件对照见[第七章](#七逐环节对照与选型)。
[^q3]: diffusers 训练的就是 Hugging Face 上那个类，`save_pretrained` 直接是原格式。torchtitan 用 `FluxStateDictAdapter`：改名，把融合的 `qkv` 与 single block 的 `linear1` 按 `[3072, 3072, 3072, 12288]` 拆成 `to_q`、`to_k`、`to_v`、`proj_mlp`，最后一层 adaLN 的 shift 与 scale 对调；`initial_load_in_hf` 与 `last_save_in_hf` 控制进出。Megatron-Bridge 用 `MegatronModelBridge` 的映射表，FLUX、Wan 用 `convert_checkpoints.py import / export`，VLM 可直接从 HF 目录加载，训练中 `also_save_hf_checkpoint` 另存一份；导出只含 DiT，要和原 pipeline 的其余组件拼回去。交错的原因：TP 沿 dim 0 等分 `linear_qkv`，按 query group 交错成 `[4 个 q 头, k, v] × 8` 之后，TP 4 的每一段正好是两个完整的组，各 rank 的 attention 互不依赖；首尾相接存放的话，rank 0、1 全是 q，rank 2 是 q 与 k 各一截，rank 3 是 k 的后半与全部 v，没法算。FSDP 的分片只是存储，前向前收齐，所以 torchtitan 不需要对齐。详见[第六章](#六hugging-face-权重怎样进出)。
[^q4]: 看模型能不能整个放进一张卡做前向和反向。能（训练状态可以用 FSDP 或 ZeRO 分片），就选简单的：在自有图上微调用 diffusers，几十张卡的文生图预训练用 torchtitan。不能，例如视频的一条序列几万 token，或几百 B 的 MoE，就要 TP、PP、CP、EP，用 Megatron-Bridge 的现成配方；它已并入 Megatron-LM，新项目可以看 NeMo AutoModel 与 VeOmni，训 VLM 还可以关注 Megatron-LM。步数蒸馏三家都没有，用 FastGen 或 FastVideo。详见[第七章](#3-按任务选)。
