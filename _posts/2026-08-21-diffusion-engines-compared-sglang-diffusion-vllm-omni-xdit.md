---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（09）：三个引擎的对照导读——同一张图的请求在 SGLang Diffusion、vLLM-Omni 与 xDiT 里各走过什么"
subtitle: "Three Engines Compared: One Request Through SGLang Diffusion, vLLM-Omni and xDiT"
tags: [Diffusion, SGLang, vLLM, xDiT, diffusers, Source Code, AI, AI-Infra]
catalog: true
updated: 2026-12-11
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 SGLang v0.5.19（2026-09-03）、vLLM-Omni v0.28.0（2026-08-31）、xDiT 07572e7（2026-09-02）发布于本文日期之后。

前七篇每篇末尾有一张对照表，指向三个引擎里实现同一机制的文件与类。这一篇把这些点连成线：一个"生成一张 FLUX 1024² 的图"的请求，在 SGLang Diffusion、vLLM-Omni 与 xDiT 里各自从哪里进来、经过哪些进程、哪些类、哪些函数，到哪里出去。三个引擎的取向不同：**SGLang Diffusion 把扩散塞进了 LLM serving 的结构**（scheduler、worker、kernel 栈、warmup、CUDA graph 都复用），**vLLM-Omni 为全模态模型设计了 stage 流水线**（一个请求可以经过 LLM → DiT → TTS，扩散是其中一种 stage），**xDiT 只做并行**（把 diffusers 的 pipeline 包一层、换掉 attention、建好并行组，没有服务层）。而 **diffusers** 是三者共同的底座——模型定义、调度器、pipeline 的接口都从它来，三个引擎要么直接复用它的 pipeline、要么按它的接口重写"原生"版本。

本文只讨论**结构**——每个组件在哪、谁调谁；每个机制的原理在前面各篇。版本：diffusers v0.40.0、SGLang v0.5.19（`sglang.multimodal_gen`）、vLLM-Omni v0.28.0（`vllm_omni.diffusion`）、xDiT 2026-09-02 的主线 commit `07572e7`（`xfuser`）。引用只到目录与类 / 函数名，不引行号。

本篇要回答的核心问题是：

> **一个 `/v1/images/generations` 请求从进 HTTP 到返回 base64，在三个引擎里各经过哪些函数？[^q0] 它们在进程模型、pipeline 抽象、并行组、调度上各做了什么不同的选择？[^q1] 为什么会这样选？[^q2]**

## 一、总览

本篇先讲三家共同的底座 diffusers（第二章），再沿同一个生图请求把三个引擎各走一遍（第三到五章），然后把前七篇的机制逐项对到三者里的位置上（第六章），最后看它们在哪里分歧、各自为什么这样选（第七章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从共同的底座 diffusers 出发，沿同一个请求走三条路，再逐机制对照，最后看分歧点
flowchart TB
    C2["<b>diffusers：共同的底座（第二章）</b><br/>• pipeline、模型、调度器、hook 四个接口<br/>• 三个引擎各拿了什么"]
    GP["<b>同一个请求的三条路（第三到五章）</b><br/>• SGLang Diffusion 的一条路（第三章）<br/>◦ HTTP 主进程 → rank 0 的 Scheduler → GPUWorker<br/>◦ pipeline 是 stage 列表<br/>• vLLM-Omni 的一条路（第四章）<br/>◦ Orchestrator → stage 0 的 DiffusionEngine<br/>◦ 扩散是全模态流水线里的一种 stage<br/>• xDiT 的一条路（第五章）<br/>◦ torchrun 起各 rank<br/>◦ 包装 diffusers pipeline 而不是重写"]
    C6["<b>逐机制对照（第六章）</b><br/>• 并行组、attention 后端、缓存 hook<br/>• offload、量化、LoRA、warmup"]
    C7["<b>分歧点（第七章）</b><br/>• 三种取向来自三种出发点<br/>• 三个共同点，该选哪个"]
    C2 -->|"在底座上，三家各走了哪条路"| GP
    GP -->|"把前七篇的机制对到三条路上"| C6
    C6 -->|"差别背后的选择"| C7
    classDef gp fill:#e3f2fd,stroke:#1565c0;
    classDef other fill:#fff3e0,stroke:#ef6c00;
    class GP gp;
    class C2,C6,C7 other;
```

**说明**：

- **diffusers**：模型定义、调度器、pipeline 的接口都从它来，三个引擎要么直接复用它的 pipeline，要么按它的接口重写（[第二章](#二diffusers共同的底座)）。
- **SGLang Diffusion**：把扩散塞进 LLM serving 的结构，scheduler、worker、CUDA graph 都复用（[第三章](#三sglang-diffusion-的一条路)）。
- **vLLM-Omni**：为全模态模型设计 stage 流水线，一个请求可以经过 LLM → DiT → TTS（[第四章](#四vllm-omni-的一条路)）。
- **xDiT**：只做并行：建好并行组、换掉 attention processor，没有服务层（[第五章](#五xdit-的一条路)）。
- **逐机制对照**：前七篇末尾各表的汇总，按请求路径的顺序排；核心问题第二问的答案在这里（[第六章](#六逐机制对照)）。
- **分歧点**：三种取向来自三种出发点；核心问题第三问的答案在这里（[第七章](#七分歧点)）。

### 1. 一个生图请求在三个引擎里各走哪条路

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：SGLang Diffusion 的路径：http_server → AsyncSchedulerClient → rank 0 的 Scheduler → 每个 worker 进程的 GPUWorker → ComposedPipelineBase
flowchart TB
    subgraph SG["SGLang Diffusion（sglang.multimodal_gen）"]
        direction TB
        SG1["<b>http_server.py</b><br/>openai/image_api.py：/v1/images/generations"] --> SG3["<b>AsyncSchedulerClient</b><br/>（scheduler_client.py，ZMQ）"] --> SG4["<b>Scheduler（rank 0 的 worker 进程）</b><br/>• managers/scheduler.py<br/>• Req<br/>• 动态批处理准入<br/>• warmup<br/>• 广播给其它 rank"] --> SG5["<b>GPUWorker × num_gpus（每个 worker 进程一个）</b><br/>（managers/gpu_worker.py）"] --> SG6["<b>ComposedPipelineBase</b><br/>• pipelines_core/composed_pipeline_base.py<br/>• stages：text_encoding → latent_preparation → denoising → decoding"] --> SG7["<b>原生 DiT 与层</b><br/>• runtime/models/ 原生 DiT<br/>• runtime/layers/：USPAttention、fused ops、cache"]
    end
    classDef sg fill:#eef6ff,stroke:#5b8fd6,color:#222
    class SG1 sg
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：vLLM-Omni 的路径：vllm serve --omni → AsyncOmni → Orchestrator → stage 0 的 DiffusionEngine → MultiprocDiffusionExecutor → DiffusionWorker
flowchart TB
    subgraph VO["vLLM-Omni（vllm_omni.diffusion）"]
        direction TB
        VO1["<b>vllm serve MODEL --omni</b><br/>entrypoints/openai/：/v1/images/generations"] --> VO2["<b>AsyncOmni（entrypoints/async_omni.py）</b><br/>API server 进程 + Orchestrator 线程"] --> VO3["<b>stage 0</b><br/>• InlineStageDiffusionClient（单 stage 单副本）<br/>• 或 StageDiffusionClient → StageDiffusionProc（stage_diffusion_client.py / stage_diffusion_proc.py）"] --> VO4["<b>DiffusionEngine</b><br/>• diffusion_engine.py<br/>• RequestScheduler / StepScheduler（sched/）"] --> VO5["<b>MultiprocDiffusionExecutor → WorkerProc → DiffusionWorker</b><br/>• executor/<br/>• worker/diffusion_worker.py"] --> VO6["<b>DiffusionModelRunner</b><br/>（worker/diffusion_model_runner.py）"] --> VO7["<b>原生 pipeline 与 transformer</b><br/>• models/flux/pipeline_flux.py + flux_transformer.py<br/>• attention/、distributed/、cache/、offloader/"]
    end
    classDef vo fill:#eefaf0,stroke:#4d9a5c,color:#222
    class VO1 vo
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：xDiT 的路径：torchrun 用户脚本 → EngineConfig → xDiTParallel 包装 diffusers pipeline → 初始化并行组 → 替换 attention processor
flowchart TB
    subgraph XD["xDiT（xfuser）"]
        direction TB
        XD1["<b>torchrun --nproc_per_node=N</b><br/>用户脚本"] --> XD2["<b>xFuserArgs.create_config() → EngineConfig</b><br/>（config/args.py，含 init_distributed_environment）"] --> XD3["<b>xDiTParallel(pipe, engine_config)</b><br/>（parallel.py）"] --> XD4["<b>xFuserPipelineWrapperRegister</b><br/>→ xFuserFluxPipeline（model_executor/pipelines/pipeline_flux.py）<br/>包装 diffusers 的 FluxPipeline"] --> XD5["<b>initialize_runtime_state → initialize_model_parallel</b><br/>（core/distributed/runtime_state.py / parallel_state.py）"] --> XD6["<b>xFuserFluxAttentionWrapper 替换 attention processor</b><br/>• model_executor/models/transformers/transformer_flux.py<br/>• USP：core/long_ctx_attention/"] --> XD7["<b>diffusers 的 transformer 原样执行</b><br/>每个 rank 一份"]
    end
    classDef xd fill:#fff7e0,stroke:#c98a00,color:#222
    class XD1 xd
```

| 维度 | SGLang Diffusion | vLLM-Omni | xDiT |
|---|---|---|---|
| **定位** | 图像 / 视频生成的 serving 框架，SGLang 的一个子包 | 全模态（LLM + 扩散 + 语音 + 动作）serving，vLLM 的扩展 | 扩散 Transformer 的**并行推理引擎**（库），无服务层 |
| **进程模型** | HTTP server 进程 → 每卡一个 worker 进程（Scheduler + GPUWorker），rank 0 收 ZMQ 再广播给其它 rank，与 SGLang LLM 同构 | API server 进程里的 orchestrator 编排各 stage<br/>单 stage 单副本时扩散引擎 inline 在 API 进程里，否则是独立的 stage 进程，可跨 GPU / 主机<br/>多卡时执行器再起 worker 进程 | `torchrun` SPMD：每个 rank 跑同一段脚本、同一个 pipeline |
| **pipeline 抽象** | 原生 `ComposedPipelineBase` = stage 列表（文本编码、latent 准备、去噪、解码…）；`--backend diffusers` 回退到 diffusers pipeline | 按模型的原生 pipeline（`models/<model>/pipeline_*.py`）+ `diffusers_adapter`；`--diffusion-load-format diffusers` 回退 | `xFuserPipelineBaseWrapper` **包装** diffusers pipeline，替换 attention 与部分层 |
| **模型定义** | `runtime/models/` 原生重写（用自己的 `layers/`） | `models/<model>/*_transformer.py` 原生重写 | 直接用 diffusers 的模型 |
| **并行** | USP（`UlyssesAttention` / `USPAttention`）、CFG 并行、TP、FSDP 推理、跨节点 SP | USP / Ring、CFG 并行、TP、HSDP、PP、VAE patch 并行 | USP、CFG 并行、PipeFusion、DP、Parallel VAE——**源头** |
| **调度 / 批处理** | `Scheduler` + `dynamic_batch_admission`（形状兼容的同构批） | `RequestScheduler`（请求级同构批）/ `StepScheduler`（`--step-execution`：step 级批，兼容请求可在步边界进出） | 无（一个进程组一个请求） |
| **缓存 / 加速** | Cache-DiT、TeaCache、Spectrum、CFG gating、breakable CUDA graph、fused ops、`--quality` | TeaCache / MagCache / StepCache / Cache-DiT 后端（hook）、prompt embedding 缓存、regional compile | TeaCache / FBCache adapter、DiTFastAttn、compile |
| **API** | OpenAI 兼容 `/v1/images`、`/v1/videos`、`/v1/meshes`、realtime | OpenAI 兼容 `/v1/images/generations`、`/v1/chat/completions` 扩展 | 无（Ray 示例） |
| **分离** | disaggregation：encoder / denoiser / decoder / server 角色 | stage-based：天然分离 | 无 |
| **自回归 / 实时** | causal DMD pipelines、KV cache、`realtime/` 会话、KV 量化 | `diffusion_kv/`（分页 KV） | `pipeline_causal_wan.py` |
| **硬件** | NVIDIA / AMD / Intel XPU / Ascend / MPS / MUSA | NVIDIA / AMD（ROCm）/ Intel XPU / Ascend（NPU）/ MUSA | NVIDIA、AMD（ROCm，含 FlyDSL kernel），另有 MUSA / Ascend / MPS 的设备分支 |

Table: 三个扩散引擎的定位对照

### 2. 同一样东西，三家各放在哪个进程

上面那张维度表是功能的对照，这张表是**状态的落点**：同一个请求用到的东西，在三家各住在哪个进程、活多久。三条路径图的差别几乎全在前两行和第 8 行上。

| 对象 | SGLang Diffusion | vLLM-Omni | xDiT | 活多久 |
|---|---|---|---|---|
| 1. HTTP 请求对象 | `http_server` 进程 | API server 进程 | 无（脚本参数） | 一次请求 |
| 2. 请求队列与准入 | **rank 0 的 worker 进程**里的 `Scheduler` | API 进程里 orchestrator 调起的 `DiffusionEngine` | 无 | 到被选中 |
| 3. 模型权重 | 每个 worker 进程一份 | 每个 `DiffusionWorker` 一份 | 每个 rank 一份 | 实例的生命周期 |
| 4. 并行组（`ProcessGroup`） | worker 启动时建 | `distributed/`，执行器建 | `runtime_state`，各 rank 自己建 | 实例的生命周期 |
| 5. pipeline 对象 | `ComposedPipelineBase`（stage 列表） | 模型自带 pipeline + adapter | **包装过的** diffusers pipeline | 实例的生命周期 |
| 6. 跨步缓存状态 | `TeaCacheMixin` 的成员 | hook 持有的 `CacheBackend` | `CacheState` | 一次生成 |
| 7. 编译产物与 CUDA graph | worker，warmup 时建 | worker | rank | 实例的生命周期，按形状 |
| 8. 三段之间传的 embedding 与 latent | 进程内 | **可跨进程、跨主机**（stage 分离） | 进程内 | 一次生成 |
| 9. 结果 | ZMQ 回 `http_server` | 回 API server | rank 0 自己拿 | 一次请求 |

Table: 同一个请求用到的九样东西在三个引擎里的落点

**说明**：

1. **分歧集中在第 1、2、8 行——控制面住在哪个进程。**SGLang 把 `Scheduler` 放进 rank 0 的 worker 进程（和它的 LLM 侧同构），vLLM-Omni 放在 API 进程的 orchestrator 里（它要编排跨模态的多个 stage），xDiT 干脆没有这两行。第 3 到 7 行三家几乎一样：**机制层已经收敛，分歧全在服务层。**
2. **第 8 行是 vLLM-Omni 唯一结构性独有的一行。**三段之间传的东西可以跨进程甚至跨主机，所以它天然能把文本编码器和 VAE 放到别的卡上；另外两家这一行在进程内，要做三段分离得另开一套机制（SGLang 的 disaggregation）。
3. **第 4 行三家同源。**`parallel_state` 与 `GroupCoordinator` 的写法都从 vLLM / Megatron 演化而来——这是"看懂一个就能看懂另一个"的原因，也是[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)里的并行组概念可以直接套用到三家的原因。
4. **第 7 行属于实例而不属于请求**，这解释了三家为什么都要 warmup：不是为了预热什么缓存，是为了在第一个真实请求到来之前把这一行按形状建好。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | diffusers：共同的底座 | pipeline / 模型 / 调度器 / hook 的接口；三个引擎各拿了什么 |
| 三 | SGLang Diffusion 的一条路 | 从 `image_api.py` 到 `GPUWorker` 到 stage 到 `USPAttention` |
| 四 | vLLM-Omni 的一条路 | 从 `--omni` 到 stage 进程到 `DiffusionEngine` 到 `DiffusionModelRunner` |
| 五 | xDiT 的一条路 | 从 `torchrun` 到 `xDiTParallel` 到 attention processor 替换 |
| 六 | 逐机制对照 | 并行组、attention 后端、缓存 hook、offload、量化、LoRA、warmup 在三者里的位置 |
| 七 | 分歧点 | 三种取向各来自什么、各付了什么代价；该选哪个 |
| 八 | 本文小结 | |
| 九 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、diffusers：共同的底座

### 1. 四个接口

diffusers 给扩散推理定义了四层可替换的接口，三个引擎都在这四层上工作：

| 层 | diffusers 里 | 内容 | 引擎怎么用 |
|---|---|---|---|
| **pipeline** | `pipelines/flux/pipeline_flux.py` 的 `FluxPipeline.__call__` | 编码 prompt → 准备 latent 与时间步 → 去噪循环 → VAE 解码 → 后处理 | xDiT 包装它；SGLang / vLLM-Omni 按同样的段落重写成 stage 或原生 pipeline，并保留 `--backend diffusers` 回退 |
| **模型** | `models/transformers/transformer_flux.py`（`FluxTransformer2DModel`）、`models/autoencoders/`、文本编码器来自 transformers | block 结构、attention、adaLN、RoPE | xDiT 原样用、只换 attention processor；SGLang / vLLM-Omni 用自己的 `layers/` 重写（为了 fused ops、USP、量化、CUDA graph） |
| **attention 分派** | `models/attention_dispatch.py` 的 `AttentionBackendName`（`flash` / `_flash_3_hub` / `sage` / `flex` / `native` / …）；模型上用 `set_attention_backend(...)` 选 | 后端枚举与分派 | 各引擎有自己的 selector，语义相同 |
| **hook** | `hooks/`：`HookRegistry`、`ModelHook`、`StateManager`；`group_offloading.py`、`layerwise_casting.py`、`first_block_cache.py`、`taylorseer_cache.py`、`mag_cache.py`、`context_parallel.py`、`tensor_parallel.py` | 不改模型代码的 forward 拦截 | "不改单个模型代码"的缓存与 offload 形态被三者沿用；vLLM-Omni 的缓存后端就是 hook，xDiT 的 TeaCache / FBCache 则是把 block 列表换成带缓存的包装模块 |

Table: diffusers 的四层接口与引擎的用法

### 2. 权重格式

Hugging Face Hub 上的 diffusers 格式 checkpoint（`transformer/`、`vae/`、`text_encoder/` 子目录 + `model_index.json`）是三个引擎的输入。SGLang 的 `runtime/loader/`（`weight_load_plan.py`、`component_loaders/`、`transformer_load_utils.py`）与 vLLM-Omni 的 `model_loader/`（`diffusers_loader.py`、`checkpoint_adapters/`、`host_weight_loader.py`）都是"读 diffusers 格式、映射到自己的模块名"——与[《RL 后训练基础设施》的《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)里"HF 名 ↔ Megatron 名"是同一类工作。原生重写模型的代价之一就是要维护这层映射（SGLang 的 add-model 指南里大半篇幅在讲它）。

## 三、SGLang Diffusion 的一条路

### 1. 进程

![sglang serve 的进程结构：HTTP 主进程经 ZMQ 发 Req 给 rank 0 worker 进程，rank 0 用 broadcast_pyobj 广播给 rank 1 … N−1，每个 worker 进程里一个 Scheduler 加一个 GPUWorker](/img/in-post/diffusion-engines-compared-sglang-processes.svg)

`sglang serve --model-path black-forest-labs/FLUX.1-dev --port 30010` 起的进程：

- HTTP server 进程（主进程跑 `launch_http_server_only`）：`runtime/entrypoints/http_server.py`（FastAPI）
  - `openai/image_api.py` 的 `@router.post("/generations")`：`build_sampling_params` → `prepare_request`（`entrypoints/utils.py`）构造 `Req`（`pipelines_core/schedule_batch.py`：prompt、size、steps、seed、cache 参数…；LoRA 不在请求里，是服务级的 `POST /v1/set_lora`）
  - `process_generation_batch` → `AsyncSchedulerClient.forward`（`scheduler_client.py`）：ZMQ 发到 rank 0 的 Scheduler，等回 `OutputBatch`
  - `server_warmup.py`：HTTP 起来后 `run_async_client_warmup` 按 `--warmup-resolutions` 发 dummy 请求（编译 / CUDA graph 捕获），Scheduler 一侧由 `SchedulerWarmupMixin` 处理
- worker 进程 × num_gpus：`launch_server`（`runtime/launch_server.py`）给每张卡起一个 `mp.Process(target=run_scheduler_process)`（`run_scheduler_process` 在 `runtime/managers/gpu_worker.py`），进程里是一个 `Scheduler`（`runtime/managers/scheduler.py`，`class Scheduler(SchedulerWarmupMixin, SchedulerPostTrainingMixin, SchedulerDisaggMixin)`）加一个 `GPUWorker`（`self.worker`）
  - rank 0 的 Scheduler 绑 ZMQ ROUTER 收 Req，`_can_dynamic_batch` 判断队列里的 Req 与当前请求的采样参数签名是否相同，`BatchAdmissionController`（`dynamic_batch_admission.py`）再按 `--batching-max-size`（默认 1，即不合批）/ `--batching-config` 的上限决定收几个
  - `recv_reqs` 用 `broadcast_pyobj` 在 SP / CFG / TP 组内把请求广播给其它 rank，每个 rank 的 Scheduler 让自己的 GPUWorker 跑同一批；rank 0 的 `return_result` 把 `OutputBatch` 经 ZMQ 回给 HTTP 进程
  - `GPUWorker`：持有一个 `ComposedPipelineBase` 实例 + 并行组的一个 rank
  - `forward_context.py`：`ForwardContext` 传每次前向的状态（`current_timestep`、`attn_metadata`、当前的 `Req`）
  - `memory_managers/`：`component_residency`（三段的 offload）、`layerwise_offload`、`memory_occupation_controller`
- `DiffGenerator`（`entrypoints/diffusion_generator.py`）是离线的 Python 入口：`launch_server(launch_http_server=False)` 只起 worker 进程，`generate()` 经 `sync_scheduler_client` 发同样的请求；HTTP 路由不经过它

与 SGLang 的 LLM 路径（tokenizer manager → scheduler → TP worker）同构：HTTP 与调度分进程，每个 rank 一个进程、各跑一份 Scheduler，rank 0 收 ZMQ 再 `broadcast_pyobj` 给同组 rank。扩散没有 tokenizer manager（文本编码在 GPU 上作为 stage），多了 warmup 与 batching 准入。

### 2. pipeline = stage 列表

`ComposedPipelineBase`（`pipelines_core/composed_pipeline_base.py`）把一次生成拆成 `pipelines_core/stages/` 里的 stage 对象顺序执行：

1. InputValidationStage → TextEncodingStage（+ 可选 ImageEncodingStage / ConditionEncodingStage）
2. LatentPreparationStage → TimestepPreparationStage（`add_standard_t2i_stages` 里就是这个顺序）
3. DenoisingStage（或 DmdDenoisingStage / CausalDMDDenoisingStage）
4. DecodingStage → 后处理

`runtime/pipelines/flux.py` 就是"FLUX 用哪些 stage、每个 stage 用哪个模块"的声明；`comfyui_*_pipeline.py` 是接 ComfyUI 格式 checkpoint 的变体；`diffusers_pipeline.py` 是 `--backend diffusers` 的回退——把整个 diffusers pipeline 当一个 stage。`pipelines_core/executors/`（`sync_executor`、`parallel_executor`、`pipeline_executor`）决定 stage 怎样在 worker 上执行；disaggregation 模式下 stage 按 `RoleType`（encoder / denoiser / decoder）落到不同的 worker 组，`disaggregation/transport/` 传中间张量。

DenoisingStage 里的循环：每步 → 取 CFG 分支（`distributed/cfg_policy.py`）→ 调 `runtime/models/` 里的原生 DiT forward（TeaCache 的跳步判断在 DiT 基类 `CachableDiT` 混入的 `TeaCacheMixin` 里，`cache/teacache.py`；Cache-DiT 走 `cache_dit_integration.py`）→ 采样器 `scheduler.step()`（调度器实现在 `runtime/models/schedulers/`）。

### 3. 模型与层

`runtime/models/` 是原生重写的 DiT（FLUX、Wan、Qwen-Image…），用 `runtime/layers/` 的部件：`attention/layer.py` 的 `UlyssesAttention` / `USPAttention` / `LocalAttention`（后端由 `attention/selector.py` 按 `--attention-backend` 选，`attention/backends/` 是 FA / SDPA / Sage / STA / VSA 的实现）、`fused_scale_shift_gate.py`（adaLN 融合）、`rotary_embedding/`、`layernorm.py`、`linear.py`（含量化）、`lora/`、`kvcache/`（因果模型）。并行组在 `distributed/parallel_state.py` / `group_coordinator.py` / `parallel_groups.py`（SP 组、CFG 组、TP 组），`usp.py` 与 `sp_shard_utils.py` 负责按 token 切分与 all-to-all 重排。`breakable_cuda_graph/runner.py` 把 DiT 前向分段捕获。

### 4. 出口

DecodingStage 调 VAE（tiling 配置来自 `--vae-config.*` 一组参数），`OutputBatch` 经 scheduler 回 HTTP 进程；`process_generation_batch` 用 `save_outputs`（`entrypoints/utils.py`）编码成 PNG / MP4 文件，`image_api.py` 再按 `response_format` 读成 b64 返回，或经 `openai/storage.py` 的 `CloudStorage` 上传后返回 URL。`postprocess/` 是可选的超分（Real-ESRGAN）与插帧（RIFE）。`/v1/videos` 的 job 状态在 `openai/stores.py`。

## 四、vLLM-Omni 的一条路

### 1. 进程：stage

![vllm serve --omni 的 stage 进程：API server 进程里的 Orchestrator 线程管 stage 0；单 stage 单副本时 DiffusionEngine inline 在这个进程里，否则经 ZMQ 发给独立的 StageDiffusionProc；多卡时执行器起 N 个 WorkerProc 进程](/img/in-post/diffusion-engines-compared-vllm-omni-processes.svg)

`vllm serve black-forest-labs/FLUX.1-dev --omni --port 8091` 起的进程：

- API server 进程：`entrypoints/openai/`（FastAPI，`/v1/images/generations`、`/v1/chat/completions` 扩展）
  - `AsyncOmni`（`entrypoints/async_omni.py`，实现 vLLM 的 `EngineClient` 接口）→ `AsyncOmniEngine` 起 Orchestrator 线程（`engine/orchestrator.py`）
  - 按 `vllm_omni/deploy/<model>.yaml` 的 stage 配置编排；FLUX 这类纯扩散模型没有 yaml，走 `_create_default_diffusion_stage_cfg`，只有一个 diffusion stage，就是 stage 0
  - 只有一个 stage、一个副本时用 `InlineStageDiffusionClient`（`diffusion/inline_stage_diffusion_client.py`）：`DiffusionEngine` 在本进程的线程池里跑，省一跳 ZMQ
  - 否则 `StageDiffusionClient`（`diffusion/stage_diffusion_client.py`）经 ZMQ PUSH / PULL 把请求发给 diffusion stage 进程
- diffusion stage 进程：`StageDiffusionProc`（`diffusion/stage_diffusion_proc.py`），多 stage、多副本，或 stage-based CLI 时才有
  - stage-based CLI：每个 stage 用 `--stage-id` 单独启动，经 `--omni-master-address` / `--omni-master-port` 汇合，所以 stage 可以放到别的主机上
  - `--stage-overrides` 按 stage 覆盖配置（JSON），stage 用哪几张卡写在它的 `runtime.devices` 里
- `DiffusionEngine`（`diffusion/diffusion_engine.py`），在上面哪个进程里都一样：
  - `RequestScheduler` / `StepScheduler`（`sched/`）：请求级或 step 级的批，兼容键分别是 `RequestBatchSamplingParamsKey` / `StepBatchSamplingParamsKey`
  - 执行器：单卡是 `UniProcDiffusionExecutor`（worker 就在本进程）；多卡是 `MultiprocDiffusionExecutor`（`executor/multiproc_executor.py`），起 `WorkerProc` × N 进程（`worker/diffusion_worker.py`），经共享内存 `MessageQueue` 派任务
- `WorkerProc` 进程：`DiffusionWorker` → `DiffusionModelRunner`（`worker/diffusion_model_runner.py`）
  - 持有原生 pipeline（`models/flux/pipeline_flux.py`）与 transformer（`flux_transformer.py`）
  - 并行组：`distributed/parallel_state.py`（USP / Ring / CFG / TP / HSDP / PP；VAE patch 并行在 `vae_patch_parallel.py`）
  - 缓存：`cache/selector.py` 的 `get_cache_backend` 选 cache_dit / tea_cache / mag_cache / step_cache 后端（`CacheBackend`），以 hook 挂到 transformer 上
  - offload：`offloader/`（sequential / layerwise / distributed layerwise）
  - 因果模型：`diffusion_kv/`（KV manager、PagedAttention 适配）

stage 是 vLLM-Omni 的核心抽象：一个全模态请求（比如 Qwen3-Omni：文本 + 图 → LLM → 语音）经过多个 stage，每个 stage 是一个独立的引擎（<span class="inline-tip" data-tip="autoregressive，自回归文本生成">AR</span> 的用 vLLM 本体，扩散的用 `DiffusionEngine`），stage 间用 OmniConnector 传张量、可以放在不同的 GPU 上独立扩缩。对纯扩散模型这套结构看起来"过重"（只有一个 stage，默认还 inline 在 API 进程里），但它让[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)的三段分离容易得多：模型侧注册一条多 stage 的 pipeline 之后，每个 stage 放到哪张卡由 yaml 决定。

### 2. 引擎

`DiffusionEngine` 与 vLLM 的 `EngineCore` 同构：一个调度循环，每轮从 `RequestScheduler`（请求级）或 `StepScheduler`（step 级——每轮把 batch 里每个请求各推进一步，`_StepProgress` 跟踪每个请求走到第几步，兼容的新请求可以在步边界加入）取一批（一批最多 `max_num_running_reqs` 个请求，取自 `max_num_seqs`，默认 1：只开 `--step-execution` 不调大它，仍是一次一个请求），交给 executor 执行一步或整个请求，收回 `RunnerOutput` / `BatchRunnerOutput`（`worker/utils.py`）。`DiffusionExecutionMode`（`REQUEST_BATCH` / `STEP_BATCH`，由 `--step-execution` 决定，默认请求级）决定用哪种调度器。`sched/sigma_schedule.py` 的 `DMD2SigmaSchedule` 是少步蒸馏模型的时间步表。

### 3. 模型

`models/<model>/` 每个模型一个目录：`pipeline_*.py`（生成流程）、`*_transformer.py`（原生 DiT，用 `diffusion/layers/` 与 `attention/`）、`*_mixin.py`（并行与缓存的模型特定钩子）。`models/diffusers_adapter/` 是通用回退（`--diffusion-load-format diffusers`）。`models/dmd2/` 是少步蒸馏模型的共享逻辑。`quantization/`、`lora/`（`manager.py`、`loader.py`、`layers/`）、`host_weight_runtime/`（权重留在主机内存、按需上卡）挂在模型加载路径上。

### 4. 出口

`DiffusionModelRunner` 的输出经 `output_formatter.py`（`format_diffusion_outputs`）整理成 `OmniRequestOutput` 回到 API server 进程，OpenAI 层（`image_api_utils.py` 的 `encode_image_base64`）按 `response_format` 返回 b64 或文件。

## 五、xDiT 的一条路

### 1. 进程：torchrun

```text title="xDiT torchrun 的 8 个 rank"
torchrun --nproc_per_node=8 my_flux.py --model FLUX.1-dev --ulysses_degree 4 --pipefusion_parallel_degree 2 --height 1024 --width 1024 --num_inference_steps 28
  │  8 个 rank 各跑一遍脚本：
  ├─ xFuserArgs.from_cli_args(args).create_config() → EngineConfig, InputConfig（config/args.py、config/config.py）
  │     · torch.distributed 还没初始化时先 init_distributed_environment()
  │     · ParallelConfig：dp / cfg / ulysses / ring / pipefusion 度数 + num_pipeline_patch；RuntimeConfig：compile、parallel_vae、cache
  ├─ pipe = FluxPipeline.from_pretrained(...)             ← diffusers 原生 pipeline
  ├─ xDiTParallel(pipe, engine_config, input_config)     （parallel.py）
  │     · xFuserPipelineWrapperRegister.get_class(pipe) → xFuserFluxPipeline（model_executor/pipelines/pipeline_flux.py）
  │     · 包装：xFuserPipelineBaseWrapper.__init__（model_executor/pipelines/base_pipeline.py）
  │           · _init_runtime_state → RuntimeState._check_distributed_env（core/distributed/runtime_state.py）
  │                 → initialize_model_parallel（core/distributed/parallel_state.py）建 dp / cfg / sp / tp / pp 组
  │           · _convert_transformer_backbone → xFuserFluxTransformer2DWrapper（model_executor/models/transformers/transformer_flux.py）
  │                 把每个 block 的 attn 包成 xFuserFluxAttentionWrapper，processor 换成 xFuserFluxAttnProcessor
  │                 （通用的 xFuserAttentionWrapper / xFuserJointAttnProcessor2_0 在 model_executor/layers/attention_processor.py）
  │           · USP 的 attention 实现在 core/long_ctx_attention/（ring / hybrid）；PipeFusion 的 patch 循环在 pipeline wrapper 里
  │           · use_parallel_vae → _convert_vae：distvae 的 parallelize_decoder
  │     · self.pipe.prepare_run(input_config)：按形状先跑 3 步 warmup（含 compile）
  ├─ xDiTParallel(prompt=...)  → 每个 rank 跑 pipeline，attention 处发生 all-to-all / P2P
  └─ save()：is_dp_last_group() 的 rank 存图
```

`my_flux.py` 指一个按 `xDiTParallel` 接口写的用户脚本：官方的 `examples/flux_example.py` 在 2026-02（#641）删掉了，仓库现在自带的入口是 `xdit` 命令（`xfuser/cli.py` → `xfuser/runner.py` 的 `xFuserModelRunner`），按 `--model` 在注册表里找到 FLUX 的模型类，里面同样是 `create_config` 建并行环境、`xFuserFluxPipeline` 包装 diffusers pipeline。

没有服务层、没有调度器：一个进程组就是一个请求（或 DP 度数个请求）。要做服务，用 `xfuser/ray/` 的 Ray 示例或自己包一层。

> [!NOTE] Java 经验参照：代理还是 fork 一份
>
> 要改一个第三方库的行为，Java 的首选是代理或装饰器（动态代理、CGLIB、字节码增强）：跟得上上游升级，维护成本低；万不得已才 fork 一份实现，那意味着往后每次上游更新都要自己跟。
>
> 这里的取舍一样，但多了一条 Java 里没有的理由：**代理改不了一个方法内部怎么算**。xDiT 替换 attention processor 就能把 USP 插进去，因为它要改的正好是一个可替换的组件；而换 kernel、改内存布局、融合算子、按自己的 `layers/` 重排执行顺序——这些只有重写模型才做得到。所以两条路分别对应两个目标：跟上 diffusers 的模型更新速度（xDiT 新模型几乎零成本），和拿到最后那 20% 的性能（两个 serving 引擎）。代价也清楚：重写的一方每加一个模型都要写一遍"diffusers 权重名到自己模块名"的映射，SGLang 的 add-model 指南里大半篇幅在讲它。

### 2. 包装而不是重写

xDiT 的核心设计是**包装 diffusers**：模型定义、pipeline 流程、调度器都原样用，只在两处介入——（1）替换 attention processor：diffusers 的 `Attention` 模块允许注入 processor，xDiT 的 processor 在调 attention 之前做 USP 的 all-to-all（或 Ring）、在 PipeFusion 模式下用 stale K / V；（2）pipeline wrapper 重写去噪循环：CFG 并行的分支分派、PipeFusion 的 patch 流水线、Parallel VAE 的切分。`model_executor/layers/` 里另有 `usp.py`、`fp8_linear.py`、`mxfp4_linear.py`、`fused_qk_rope_*` 等可选替换层，`core/cache_manager/` 是 PipeFusion 的 stale 激活缓存，`model_executor/cache/` 接 TeaCache / FBCache。

好处：新模型只要 diffusers 有 pipeline，写一个 wrapper 就能并行；代价：diffusers 的 eager 实现本身不快（[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)：MFU 0.31），xDiT 的绝对性能依赖 `torch.compile`，且 diffusers 的接口变化会打断 wrapper（`compat.py` 的存在就是为此）。

## 六、逐机制对照

前七篇末尾各表的汇总，按请求路径的顺序：

| 环节 | SGLang Diffusion | vLLM-Omni | xDiT | 备注 |
|---|---|---|---|---|
| **入口** | `openai/image_api.py`、`video_api.py`、`realtime/` | `entrypoints/openai/`；`AsyncOmni` | 用户脚本 / `xfuser/ray/` |  |
| **请求对象** | `pipelines_core/schedule_batch.py` 的 `Req` / `OutputBatch` | `diffusion/request.py`；`sched/interface.py` 的 `NewRequestData` / `CachedRequestData` | `InputConfig` |  |
| **调度与合批** | `managers/scheduler.py` + `dynamic_batch_admission.py` | `sched/request_scheduler.py` / `step_scheduler.py`；`RequestBatchSamplingParamsKey` / `StepBatchSamplingParamsKey` | — | 都按兼容键同构批；vLLM-Omni 的 step 模式允许步边界进出 |
| **进程 / 执行器** | `GPUWorker` 进程组，ZMQ | `MultiprocDiffusionExecutor` → `WorkerProc` → `DiffusionWorker` | torchrun rank |  |
| **并行组** | `distributed/parallel_state.py`、`group_coordinator.py`、`parallel_groups.py` | `distributed/parallel_state.py`、`group_coordinator.py`、`sp_plan.py` | `core/distributed/parallel_state.py`、`group_coordinator.py`、`runtime_state.py` | 三者的 `GroupCoordinator` 都从 vLLM 的 `GroupCoordinator` 演化 |
| **序列并行** | `layers/attention/layer.py`：`UlyssesAttention`、`USPAttention`；`layers/usp.py`、`distributed/sp_shard_utils.py` | `distributed/a2a_permute.py`、`sp_sharding.py`<br/>`hooks/sequence_parallel.py`<br/>`attention/parallel/` | `core/long_ctx_attention/{ring,hybrid}/`；`model_executor/layers/usp.py` |  |
| **CFG 并行** | `distributed/cfg_parallel_utils.py`、`cfg_policy.py` | `distributed/cfg_parallel.py` | pipeline wrapper 内 |  |
| **PipeFusion** | — | `distributed/pipeline_parallel.py`（PP） | `core/cache_manager/` + pipeline wrapper | xDiT 独有 |
| **TP / FSDP** | `--tp-size`；`loader/fsdp_load.py` | `--tensor-parallel-size`；`distributed/hsdp.py` | — |  |
| **attention 后端** | `layers/attention/selector.py`、`backends/` | `attention/selector.py`、`backends/`、`ops/` | `core/distributed/attention_backend.py`；`core/fast_attention/`、`sparge_attention/`、`vsa_attention.py` |  |
| **跨步缓存** | `runtime/cache/teacache.py`、`cache_dit_integration.py`、`spectrum.py` | `cache/base.py`（`CacheBackend`、`CachedTransformer`）、`teacache/`、`magcache/`、`stepcache/`、`cachedit/`、`selector.py` | `model_executor/cache/`（`utils.py` 的 `TeaCachedTransformerBlocks` / `FBCachedTransformerBlocks`，`adapters/` 按模型接入） |  |
| **offload** | `managers/memory_managers/`：`component_residency*.py`、`layerwise_offload*.py`、`host_memory_budget.py` | `offloader/`：`sequential_backend.py`、`layerwise_backend.py`、`distributed_layerwise_backend.py`、`module_residency.py` | 沿用 diffusers |  |
| **编译 / CUDA graph** | `--enable-torch-compile`；`breakable_cuda_graph/runner.py` | `compile.py`（`regionally_compile`，按重复 block 编译） | `xfuser/compile/` |  |
| **量化** | `layers/quantization/`<br/>`--enable-svdquant`<br/>ModelOpt checkpoint<br/>GGUF（`loader/gguf_weights.py`） | `quantization/`（含 `hsdp_fp8.py`）；`--quantization` | `layers/fp8_linear.py`、`mxfp4_linear.py`；`core/distributed/fp4_quantize.py` |  |
| **LoRA** | `pipelines_core/lora/`、`layers/lora/` | `lora/manager.py`、`loader.py`、`layers/` | diffusers 的 `load_lora_weights` |  |
| **VAE** | `stages/decoding.py`<br/>`--vae-config`<br/>parallel decode | `distributed/vae_patch_parallel.py`、`distributed/autoencoders/`；`--vae-use-tiling` | distvae 的 `parallelize_decoder`（Parallel VAE）；Ray 路径用 `xFuserVAEWrapper` |  |
| **warmup** | `server_warmup.py`、`warmup_request_builder.py`；`--warmup-mode`、`--warmup-resolutions` | `DiffusionEngine.run_startup_warmup`（启动时一个 512² 的 dummy 请求） | `prepare_run` |  |
| **分离** | `disaggregation/`：`roles.py`、`orchestrator.py`、`dispatch_policy.py`、`transport/` | stage 本身 | — |  |
| **因果 / KV** | `layers/kvcache/`、`stages/causal_denoising.py`、`realtime/` | `diffusion_kv/`（`manager.py`、`paged_attention_adapter.py`）；调度器的 `KVPrefetchJob` | `pipeline_causal_wan.py` |  |
| **权重加载** | `loader/`：`weight_load_plan.py`、`component_loaders/`、`weight_readers/`、`rank_local_checkpoint.py` | `model_loader/`：`diffusers_loader.py`、`checkpoint_adapters/`、`host_weight_loader.py`、`hub_prefetch.py` | diffusers `from_pretrained` |  |
| **profiling** | `profiler.py`、`benchmarks/`（`--perf-dump-path`） | `profiler/`；`--log-stats`、pipeline profiler | benchmark 脚本 |  |

Table: 三个引擎的逐机制对照

## 七、分歧点

### 1. 三种取向来自三种出发点

| | SGLang Diffusion | vLLM-Omni | xDiT |
|---|---|---|---|
| **出发点** | 把 SGLang 成熟的 serving 结构（scheduler、worker、kernel、warmup、CUDA graph、多平台）复用到扩散上 | 服务全模态模型：一个请求经过多种模型，需要 stage 流水线；扩散是必须支持的一种 stage | 研究并行方法（USP、PipeFusion）并给出参考实现 |
| **模型来源** | 原生重写（为了 fused ops、量化、CUDA graph、多平台） | 原生重写（为了与 vLLM 的 worker / KV / 量化栈一致） | 直接用 diffusers |
| **支持新模型的成本** | 高：重写模型 + 权重映射 + stage 声明（有 add-model 指南与 diffusers 回退） | 高：同上（有 add-diffusion-model 指南与 adapter 回退） | 低：写一个 pipeline wrapper |
| **单卡性能** | 高（fused ops、`--quality high`、BCG） | 高 | 依赖 diffusers + compile |
| **多卡** | USP / CFG / TP / FSDP，跨节点 | USP / Ring / CFG / TP / HSDP / PP / VAE patch | 最全：+ PipeFusion、Parallel VAE，弱互联 |
| **serving** | 完整：API、批处理、warmup、分离、job、realtime | 完整：API、stage 分离、批处理 | 无 |
| **分离** | 角色制 disaggregation | stage 制，天然 | — |
| **付出的代价** | 与 SGLang 主线耦合（版本、依赖）；模型覆盖靠社区重写 | stage 结构对纯扩散模型偏重；模型覆盖同样靠重写 | 无服务层<br/>绝对性能受 diffusers 限制<br/>接口易碎 |

Table: 三个引擎的取向与出发点

> [!NOTE] Java 经验参照：进程边界按业务划
>
> 拆服务的理由在后端是成文的：独立伸缩、故障隔离、团队边界、技术栈隔离。按这套标准看，"调度器和执行器放在同一个进程里"是明显的坏味道。
>
> 这里的第一条约束却不是业务：**一张卡只能有一个进程持有它的 CUDA context 和那份权重**，所以 worker 进程的个数是被 GPU 数量定死的，不是被业务边界定的。SGLang 把 `Scheduler` 放进 rank 0 的 worker 进程，正是因为它本来就要向其余 rank 广播，同进程最省一跳；vLLM-Omni 把编排放在 API 进程，是因为它要串起 LLM、扩散、语音好几种 stage，那个编排器和任何一张卡都没有绑定关系。换句话说，这里的进程图要先满足硬件约束，再谈业务分层——读源码时按"哪些东西必须和权重同进程"去切，比按"哪些是控制面哪些是数据面"去切更容易对上。

### 2. 三个共同点

- **并行组的写法趋同**：三者的 `parallel_state.py` / `GroupCoordinator` 几乎可以互换——都是 vLLM 那套"按维度建 NCCL 组、rank 映射、collective 封装"的写法。序列并行的实现也趋同（Ulysses 的 all-to-all + FlashAttention、Ring 的 P2P 环），xDiT 的 USP 论文与实现是共同来源。
- **缓存与 offload 都不改单个模型的代码**：vLLM-Omni 的缓存后端是 hook（`cache/teacache/hook.py`），xDiT 把 FLUX 的 block 列表换成带缓存的包装模块，SGLang 把 TeaCache 放进所有 DiT 共用的基类 `CachableDiT`——都是 diffusers `hooks/` 那种"在模型外面包一层"的思路。
- **同构批**：有调度器的两个都是"形状兼容才合批"。默认都是整批开始整批结束；只有 vLLM-Omni 打开 `--step-execution` 并把 `--max-num-seqs` 调到大于 1（默认 1）时，`StepScheduler` 让兼容键相同的请求在步边界加入、各自走完就离开（键里没有步数，步数不同也能同批）——这是受形状约束的 step 级连续批，目前只有实现了 `denoise_step` 的少数 pipeline（Qwen-Image、HunyuanImage-3 等，不含 FLUX）支持。形状必须相同是负载性质决定的（[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)）。

### 3. 该选哪个

| 场景 | 选择 |
|---|---|
| 对外的图像 / 视频生成服务，NVIDIA 单节点或多节点 | SGLang Diffusion 或 vLLM-Omni；两者的模型覆盖与性能互有胜负，按目标模型是否有原生实现选 |
| 全模态服务（LLM + 生成 + 语音在一个请求里） | vLLM-Omni（stage 流水线为此设计） |
| 已有 vLLM 基础设施、想复用运维 | vLLM-Omni |
| 已有 SGLang 基础设施；Apple（MPS）上跑 | SGLang Diffusion（AMD / Ascend / Intel XPU 两者都有平台层，按目标模型的支持情况选） |
| 新模型 diffusers 刚出、两个引擎还没原生支持 | 两者的 diffusers 回退（性能打折）或 xDiT 包装 |
| PCIe / 以太网集群上的多卡 | xDiT（PipeFusion）或等 SGLang / vLLM-Omni 的 PP |
| 研究并行方法 / 做 benchmark | xDiT |
| 只是单卡跑图 | diffusers 本身 + compile + hook 缓存 |

Table: 不同场景该选哪个引擎

## 八、本文小结

| 项 | SGLang Diffusion | vLLM-Omni | xDiT |
|---|---|---|---|
| 一句话 | 扩散进 LLM serving 的结构 | 扩散作为全模态流水线的一个 stage | diffusers 之上的并行包装 |
| 路径 | `image_api` → `AsyncSchedulerClient` → `Scheduler` → `GPUWorker` → `ComposedPipelineBase` 的 stage → `runtime/models` + `layers/attention/USPAttention` | `AsyncOmni` → Orchestrator → `InlineStageDiffusionClient`（或 `StageDiffusionClient` → `StageDiffusionProc`）→ `DiffusionEngine` + `Step/RequestScheduler` → `MultiprocDiffusionExecutor` → `DiffusionWorker` → `DiffusionModelRunner` → `models/flux` | `xFuserArgs` → `xDiTParallel` → `xFuserFluxPipeline` 包装 → `initialize_model_parallel` → attention processor 替换 → diffusers transformer |
| 进程 | HTTP 进程 + 每卡一个 worker 进程 | API 进程（+ 可选的 stage 进程）+ 执行器 | torchrun SPMD |
| 模型 | 原生重写 | 原生重写 | diffusers 原样 |
| 独有 | 动态批处理准入、breakable CUDA graph、`--quality`、realtime 会话、KV 量化、MPS 支持 | stage 分离、PP、VAE patch 并行、step 级批、分页 diffusion KV | PipeFusion、Parallel VAE、弱互联 |
| 共有 | USP / CFG 并行、模型外挂式缓存与 offload、同构批、vLLM 式并行组、diffusers 权重格式 | | |

Table: 三个引擎的一句话小结

最后一篇把前八篇变成决策与运维：给定模型、分辨率、步数、GPU 与 SLO，按什么顺序推出配置；性能与质量各怎么评；确定性从哪里丢；常见故障（VAE OOM、FP8 NaN、缓存伪影、重编译风暴、SP hang）各先查什么；以及系列总结。

## 九、自测

1. 一个新的 DiT 模型刚在 diffusers 里合入 pipeline，三个引擎里哪个能最快跑起多卡并行？为什么？代价是什么？

   <details markdown="1">
   <summary>答案</summary>
   xDiT：它包装 diffusers pipeline、只替换 attention processor 与去噪循环，写一个 `xFuserXxxPipeline` wrapper 即可获得 USP / CFG / PipeFusion；SGLang 与 vLLM-Omni 要原生重写模型（`runtime/models/` / `models/<model>/`）加权重映射，或走性能打折的 diffusers 回退。代价：xDiT 的单卡性能受 diffusers eager 实现限制、没有服务层。详见[第五章](#五xdit-的一条路)、[第七章](#七分歧点)。
   </details>

2. SGLang Diffusion 与 vLLM-Omni 都有调度器，为什么没有一个做 LLM 式的连续批处理（请求随时进出 batch）？它们的批在什么条件下形成？

   <details markdown="1">
   <summary>答案</summary>
   扩散每步是整段序列的完整前向，batch 里的请求必须每步形状与执行策略相同才能拼成一个张量；且 compute-bound 下 batch 不提吞吐，动态进出的收益为零。所以两者都是同构批：SGLang 的 `Scheduler._can_dynamic_batch` 要求采样参数签名（除 prompt、seed 等少数字段外的全部 `SamplingParams`，含 height / width / frames / steps / CFG）全同、`dynamic_batch_admission` 再管批大小与代价上限，vLLM-Omni 默认的 `RequestBatchSamplingParamsKey` 同样要求形状、步数、CFG、LoRA 等全同，整批开始整批结束；vLLM-Omni 打开 `--step-execution` 并调大 `max_num_seqs`（默认 1）后，`StepScheduler` 让兼容请求在步边界加入、走完就离开（各请求可处在不同步数，总步数也可不同），但仍要求 `StepBatchSamplingParamsKey`（形状、CFG、LoRA 等，不含步数）相同，且只有实现了 `denoise_step` 的 pipeline 支持。详见[第六章](#六逐机制对照)、[第七章](#七分歧点)。
   </details>

3. vLLM-Omni 对一个纯扩散模型也用 stage 结构（orchestrator + 一个 diffusion stage），看起来多了一层。这层在什么时候变成优势？

   <details markdown="1">
   <summary>答案</summary>
   （1）[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)的三段分离：模型侧注册了多 stage 的 pipeline 之后，文本编码器或 VAE 放到哪张卡由 `deploy/` 的 yaml 决定，stage 间用 OmniConnector 传 embedding / latent，可以放到不同 GPU / 主机独立扩缩；（2）全模态请求：LLM → DiT → TTS 串成一条流水线，每个 stage 用各自的引擎（AR 用 vLLM 本体，扩散用 DiffusionEngine）。纯单模型单卡时它确实只是开销。详见[第四章](#四vllm-omni-的一条路)、[第七章](#七分歧点)。
   </details>

4. 三个引擎的序列并行实现为什么高度相似？相似的部分具体是哪几块？

   <details markdown="1">
   <summary>答案</summary>
   共同来源：xDiT 的 USP 论文与实现（Ulysses all-to-all 换 head + Ring P2P 传 K/V 的二维组合），以及 vLLM 的 `GroupCoordinator` / `parallel_state` 写法（按维度建 NCCL 组、rank 映射、collective 封装）。相似的块：`parallel_state.py` + `group_coordinator.py`（三者几乎同名同构）、按 token 切分与 all-to-all 重排（SGLang `usp.py` / `sp_shard_utils.py`，vLLM-Omni `a2a_permute.py` / `sp_sharding.py`，xDiT `long_ctx_attention/`）、attention 层的 USP 包装。详见[第六章](#六逐机制对照)、[第七章](#七分歧点)。
   </details>

5. 你要在两台以太网互联的 8×L40 上部署 FLUX 服务。三个引擎各能提供什么、缺什么？

   <details markdown="1">
   <summary>答案</summary>
   以太网跨节点只有 PipeFusion 可行（[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)）。xDiT 有 PipeFusion + Ulysses 的混合并行，但没有服务层（要自己包 API、队列、job）。SGLang Diffusion 有完整服务层与跨节点 SP（Ring），但没有 PipeFusion——跨节点 Ring 在以太网上每步 1.6 GB 不可行，只能节点内 8 卡 USP、两节点各自独立成实例（DP）。vLLM-Omni 有 PP（`pipeline_parallel.py`）与服务层，但 v0.28.0 里只有 Wan2.2 的 pipeline 接了 PP，FLUX 用不上。实际最常见的选择：放弃跨节点切请求，两节点各 8 卡 USP 独立服务，吞吐反而更高（《多卡并行》里的结论：DP 是吞吐最优）。详见[第七章](#七分歧点)。
   </details>

[^q0]: SGLang Diffusion：`openai/image_api.py` 的 `/generations` 路由构造 `Req` → `AsyncSchedulerClient`（ZMQ）→ rank 0 的 `Scheduler`（合批准入、warmup，再广播给其它 rank）→ 各 rank 的 `GPUWorker` → `ComposedPipelineBase` 顺序执行 `TextEncodingStage` / `LatentPreparationStage` / `DenoisingStage`（每步经 CFG policy、缓存决策、`runtime/models` 的原生 DiT、`USPAttention`）/ `DecodingStage` → `OutputBatch` 回 HTTP → `save_outputs` 编码成文件 → b64 或经 `storage.py` 上传返回 URL。vLLM-Omni：OpenAI 层 → `AsyncOmni` → Orchestrator → `InlineStageDiffusionClient`（或 `StageDiffusionClient` → `StageDiffusionProc`）→ `DiffusionEngine`（`RequestScheduler` / `StepScheduler`）→ `MultiprocDiffusionExecutor` → `WorkerProc` / `DiffusionWorker` → `DiffusionModelRunner` → `models/flux/pipeline_flux.py` + `flux_transformer.py`（并行组、缓存 hook、offloader）→ `output_formatter` → OpenAI 层返回。xDiT：无 HTTP；`torchrun` 每个 rank 跑脚本 → `xFuserArgs` → `xDiTParallel` → `xFuserFluxPipeline` 包装 diffusers 的 `FluxPipeline`（`initialize_model_parallel`、把每个 `attn` 包成 `xFuserFluxAttentionWrapper`、processor 换成 `xFuserFluxAttnProcessor`、`prepare_run` warmup）→ 调用 → `save`。详见[第三章](#三sglang-diffusion-的一条路)、[第四章](#四vllm-omni-的一条路)、[第五章](#五xdit-的一条路)。

[^q1]: 进程模型：SGLang 是 HTTP 进程 + 每卡一个 worker 进程（各含 Scheduler 与 GPUWorker，与 SGLang LLM 同构），vLLM-Omni 是 API 进程里的 orchestrator 编排 stage（单 stage 单副本时扩散引擎 inline 在 API 进程，否则是独立的 `StageDiffusionProc`，可跨 GPU / 主机），引擎内再有执行器与 worker 进程，xDiT 是 torchrun 的 SPMD rank。pipeline 抽象：SGLang 的 `ComposedPipelineBase` = stage 列表 + 原生模型（diffusers 回退），vLLM-Omni 的 `models/<model>/pipeline_*.py` 原生 pipeline（diffusers adapter 回退），xDiT 包装 diffusers pipeline 只换 attention processor 与去噪循环。并行组：三者的 `parallel_state` / `GroupCoordinator` 同源，xDiT 多 PipeFusion 与 Parallel VAE，vLLM-Omni 多 PP / VAE patch，SGLang 多跨节点 SP；FSDP / HSDP 式的权重分片两者都有。调度：SGLang `Scheduler` + `dynamic_batch_admission`，vLLM-Omni `RequestScheduler` / `StepScheduler` + 兼容键，xDiT 无——两个有调度器的都是同构批，默认整批开始整批结束，只有 vLLM-Omni 的 step 模式允许兼容请求在步边界进出。详见[第一章](#一总览)、[第六章](#六逐机制对照)。

[^q2]: 出发点不同：SGLang 想把已有的 serving 结构（scheduler、kernel 栈、warmup、CUDA graph、多平台）复用到新负载上，所以原生重写模型以接入自己的 layers；vLLM-Omni 要服务全模态模型（一个请求经过 LLM、DiT、TTS 多种模型），stage 流水线是必需的抽象，扩散只是一种 stage，原生重写是为了与 vLLM 的 worker / 量化 / KV 栈一致；xDiT 的目标是研究并验证并行方法（USP、PipeFusion），包装 diffusers 让它以最低成本覆盖最多模型、专注并行本身。代价对应：SGLang / vLLM-Omni 支持新模型成本高（重写 + 权重映射），xDiT 没有服务层且性能受 diffusers 限制。详见[第七章](#七分歧点)。
