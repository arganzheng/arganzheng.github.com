---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（11）：三个引擎的对照——同一个请求在 SGLang、vLLM-Omni 与 xDiT 里怎样走"
subtitle: "Three Engines Compared: One Request Through SGLang Diffusion, vLLM-Omni and xDiT"
tags: [Diffusion, SGLang, vLLM, xDiT, diffusers, Source Code, AI, AI-Infra]
catalog: true
date: 2026-08-06
updated: 2026-12-30
---

> **更新 @2026-12-30**：本文引用的是 diffusers v0.44.0（2026-12-29 发布）、SGLang v1.0.1（2026-12-22 发布）、vLLM-Omni v0.34.0（2026-11-21 发布）、xDiT 0.8.0（2026-11-13 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

前面每一篇讲一种机制，末尾列出它在几个引擎里的参数。这一篇反过来：跟着一个请求，把每个引擎从头走到尾。请求是「用 FLUX.1-dev 生成一张 1024² 的图」。

三个引擎的出发点不同：

- **SGLang Diffusion** 从 LLM 服务来，把扩散模型放进已有的服务结构里；
- **vLLM-Omni** 从全模态模型来，一个请求可以经过几个模型，扩散是其中一段；
- **xDiT** 从并行算法来，只管把一次生成切到多张卡上，没有服务层。

三家又都站在 **diffusers** 上：模型结构、权重格式、去噪流程都从它来。出发点决定了代码怎样组织，也决定了它们各自擅长什么。

本篇要回答的核心问题是：

> **一个生图请求从进来到返回，在三个引擎里各经过哪些进程和对象？[^q0] 新模型刚发布，哪个引擎最快能用上，为什么？[^q1] 手上有一个模型和几张卡，怎样选引擎？[^q2]**

## 一、总览

本篇先讲三家共同的底座 diffusers，看清哪些零件可以替换；然后同一个请求在三个引擎里各走一遍；再把三条路并排放，看它们在哪里不同；最后落到怎样选。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先看共同的底座，再让同一个请求在三个引擎里各走一遍，然后并排比较，最后讲怎样选
flowchart TB
    C2["<b>共同的底座 diffusers（第二章）</b><br/>• 四个可以替换的地方<br/>• hook：不改模型代码就能插手"]
    GP["<b>同一个请求的三条路</b><br/>• <b>SGLang Diffusion（第三章）</b><br/>◦ 调度器和模型在同一个进程<br/>◦ 流程是一串 stage<br/>• <b>vLLM-Omni（第四章）</b><br/>◦ 总管在 API 进程里，每段一个引擎<br/>◦ 扩散引擎有两种调度器<br/>• <b>xDiT（第五章）</b><br/>◦ 每张卡跑同一份程序<br/>◦ 只换 attention 的 processor"]
    C6["<b>并排看（第六章）</b><br/>• 七步对照<br/>• 九样东西各在哪个进程<br/>• 机制上的差别"]
    C7["<b>怎样选（第七章）</b><br/>• 先查模型支持哪些功能<br/>• 再看服务和运维<br/>• 自己压测；其他引擎"]
    C2 -->|"在同一个底座上，三家各走了一条路"| GP
    GP -->|"三条路放在一起"| C6
    C6 -->|"知道差在哪里，才能选"| C7
    classDef gp fill:#e3f2fd,stroke:#1565c0;
    classDef other fill:#fff3e0,stroke:#ef6c00;
    class GP gp;
    class C2,C6,C7 other;
```

**说明**：

- **diffusers**：四个可以替换的地方，三家分别从不同的地方下手（[第二章](#二共同的底座diffusers)）。
- **SGLang Diffusion**：结构和它的 LLM 部分相同，每张卡一个进程（[第三章](#三sglang-diffusion)）。
- **vLLM-Omni**：上一篇讲了几段怎样连起来，这里看扩散这一段内部（[第四章](#四vllm-omni)）。
- **xDiT**：改动最少，所以跟进新模型的成本最低；核心问题第二问的答案在这里（[第五章](#五xdit)）。
- **并排看**：核心问题第一问的答案在这里（[第六章](#六三条路并排看)）。
- **怎样选**：同一个引擎对不同模型的支持差得很多，先查表再谈性能；核心问题第三问的答案在这里（[第七章](#七怎样选)）。

本文的章节安排：

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 共同的底座：diffusers | 四个可替换的地方<br/>hook<br/>权重格式 |
| 三 | SGLang Diffusion | 进程<br/>主循环<br/>stage 列表<br/>原生模型 |
| 四 | vLLM-Omni | 进程<br/>扩散引擎的主循环<br/>按请求与按步<br/>原生模型 |
| 五 | xDiT | 启动<br/>换 processor<br/>PipeFusion 是例外 |
| 六 | 三条路并排看 | 七步对照<br/>状态放在哪里<br/>机制差别<br/>源码入口 |
| 七 | 怎样选 | 模型 × 功能<br/>场景<br/>压测<br/>其他引擎 |
| 八、九 | 小结、自测 | |

Table: 本文的章节安排

## 二、共同的底座：diffusers

### 1. 四个可以替换的地方

diffusers 把一次生成拆成几层，每层都可以单独换掉：

| 层 | FLUX 对应的类 | 管什么 | 三家怎样用 |
|---|---|---|---|
| **pipeline** | `FluxPipeline` | 流程：编码提示词 → 准备噪声 → 去噪循环 → VAE 解码 | xDiT 直接用；另两家按同样的步骤重写 |
| **模型** | `FluxTransformer2DModel` | 一次前向：block、adaLN、RoPE | xDiT 继承它；另两家重写 |
| **attention processor** | `FluxAttnProcessor` | 一层 attention 怎样算 | xDiT 换的就是它 |
| **hook** | `ModelHook`、`HookRegistry` | 在任意模块的 forward 前后插一段 | 缓存、offload、序列并行 |

Table: diffusers 的四个可替换层

越靠上的层，换掉它能改的东西越多，要写的代码也越多。换 processor 只要几百行；重写模型，每个模型都要写一遍。

### 2. hook：不改模型代码就能插手

hook 做的事很简单：把模块的 `forward` 换成一个新函数，新函数在前后各加一段。

![hook 怎样换掉 forward](/img/in-post/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit-hook.svg)

```python
# diffusers v0.44.0  hooks/hooks.py  HookRegistry.register_hook（节选）
def create_new_forward(function_reference):
    def new_forward(module, *args, **kwargs):
        args, kwargs = function_reference.pre_forward(module, *args, **kwargs)
        output = function_reference.forward(*args, **kwargs)
        return function_reference.post_forward(module, output)
    return new_forward

forward = self._module_ref.forward          # 先记下原来的
fn_ref.forward = forward
rewritten_forward = create_new_forward(fn_ref)
self._module_ref.forward = functools.update_wrapper(
    functools.partial(rewritten_forward, self._module_ref), forward
)
```

前面几篇讲的不少机制都是这样挂上去的：

- **跨步缓存**：判断这一步和上一步差不多，就不调原来的 `forward`，直接返回缓存；
- **offload**：在 `pre_forward` 里把权重搬上卡，在 `post_forward` 里搬走；
- **序列并行**：在模型入口把 token 切开，在出口收齐。

vLLM-Omni 的序列并行 hook 就是从 diffusers 改过来的，文件开头写明了出处。

hook 也有够不着的地方。它只能管一个模块的**入口和出口**，改不了中间怎么算。把 RMSNorm 和 RoPE 合成一个 kernel，或者改变显存布局，都在 `forward` 里面，只能重写模型。

### 3. 权重格式

三家读的是同一种 checkpoint：Hugging Face 上的 diffusers 格式，`transformer/`、`vae/`、`text_encoder/` 各一个目录，`model_index.json` 说明每个目录对应哪个类。

重写了模型的两家，参数名和 diffusers 不一样，要多一层名字映射。例如 vLLM-Omni 把 Q、K、V 三个线性层合成一个，加载时就要拼起来：

```python
# vLLM-Omni v0.34.0  models/flux/flux_transformer.py  load_weights（节选）
stacked_params_mapping = [
    # (自己的名字, checkpoint 里的名字, 第几份)
    (".to_qkv", ".to_q", "q"),
    (".to_qkv", ".to_k", "k"),
    (".to_qkv", ".to_v", "v"),
    ...
]
```

这和[《RL 后训练基础设施》的《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)里两套参数名的映射是同一类工作。每支持一个新模型，都要写一遍。

## 三、SGLang Diffusion

### 1. 进程：调度器和模型在一起

```bash
sglang serve --model-path black-forest-labs/FLUX.1-dev --num-gpus 4 --ulysses-degree 4 --port 30010
```

![sglang serve 的进程结构：HTTP 进程、rank 0 worker、其他 rank](/img/in-post/diffusion-engines-compared-sglang-processes.svg)

一个 HTTP 进程，每张卡一个 worker 进程。每个 worker 里有两样东西：

- **`Scheduler`**：主循环。只有 rank 0 的从 ZMQ 收请求，收到后广播给其他 rank；
- **`GPUWorker`**：持有模型和流程，真正去算。

这和 SGLang 的 LLM 部分是同一种结构：各个 rank 跑同一个循环，处理同样的请求，在 attention 里互相交换数据。

一个请求依次经过：

1. `image_api.py` 的 `generations()` 检查参数，把 HTTP 请求变成 `Req`；
2. `AsyncSchedulerClient` 用 ZMQ 把 `Req` 发给 rank 0；
3. rank 0 的 `Scheduler` 排队，看能不能和别的请求合批，再广播；
4. 每个 rank 的 `GPUWorker` 让 `Req` 依次走过各个 stage；
5. rank 0 把 `OutputBatch` 发回 HTTP 进程，编码成 base64 返回，或者存文件、传对象存储返回地址。

### 2. 主循环

主循环去掉指标和错误处理，只有几行：

```python
# 按 SGLang v1.0.1  runtime/managers/scheduler.py  Scheduler.event_loop 简化
while self._running:
    new_reqs = self.recv_reqs()              # rank 0 从 ZMQ 收，再广播给 SP / CFG / TP / PP 组
    self.waiting_queue.extend(new_reqs)
    items = self.get_next_batch_to_run()     # 队头的请求，加上能和它合批的
    if not items:
        continue
    output = self._dispatch_items(items)     # 交给 GPUWorker，一直跑到出图
    self.return_result(output)               # 只有 rank 0 回复
```

**一批请求从开始到结束独占 GPU**，中间不接新的。合批的条件见[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html#四合批)。

### 3. 流程是一串 stage

SGLang 把生成流程拆成一个个 stage 对象，FLUX 的声明只有几行：

```python
# SGLang v1.0.1  runtime/pipelines/flux.py
class FluxPipeline(LoRAPipeline, ComposedPipelineBase):
    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_standard_t2i_stages(
            text_encoder_key=["text_encoder", "text_encoder_2"],
            tokenizer_key=["tokenizer", "tokenizer_2"],
            text_encoding_stage_name="prompt_encoding_stage_primary",
            prepare_extra_timestep_kwargs=[prepare_mu],
            progressive_denoising_stage_cls=FluxProgressiveDenoisingStage,
        )
```

`add_standard_t2i_stages` 依次加入六个 stage。它们的接口相同：收一个 `Req`，填上自己负责的字段，交给下一个。

![Req 走过六个 stage，每个填上几个字段](/img/in-post/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit-req-fields.svg)

拆成 stage 有两个好处：

- **复用**。大多数图像模型只换文本编码和时间步的参数，去噪、解码用现成的。有特殊流程的模型，只重写其中一个 stage；
- **分开部署**。每个 stage 声明自己属于编码、去噪还是解码（`role_affinity`）。启动时用 `--disagg-role denoiser`，这个进程就只创建去噪的 stage，中间结果通过网络传给下一个角色。这就是[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html#六三段分离)讲的三段分离。

### 4. 模型是重写的

DiT 在 `runtime/models/dits/` 里重写了一遍，用 SGLang 自己的零件：attention 用 `USPAttention`，线性层用能切分、能量化的版本，adaLN 和 RoPE 有融合的 kernel。重写之后，编译、CUDA graph、量化、张量并行才接得上。

去噪的每一步在 `_run_denoising_step` 里，顺序和 diffusers 一样：准备输入 → 算噪声（CFG、缓存都在这里判断）→ 调度器走一步。

没有重写过的模型，SGLang 会退回去直接跑 diffusers 的 pipeline（`--backend diffusers`）。能用，但享受不到上面这些优化。

离线生成不需要 HTTP。`sglang generate` 和 Python 的 `DiffGenerator` 只起 worker 进程，后面走的路完全相同。

## 四、vLLM-Omni

### 1. 进程：总管在 API 进程里

```bash
vllm serve black-forest-labs/FLUX.1-dev --omni --port 8091
```

![vllm serve --omni 的进程结构：API 进程、可选的 stage 进程、worker 进程](/img/in-post/diffusion-engines-compared-vllm-omni-processes.svg)

[上一篇](/omni-modality-serving-stages-and-streaming.html)讲过，vLLM-Omni 把一个模型分成几个 stage，由 Orchestrator 在中间传递。FLUX 只有一段，是最简单的情况：

- **只有一个 stage、一个副本**：扩散引擎直接在 API 进程里跑，省一次进程间传输；
- **有几个 stage 或几个副本**：每个引擎单独一个进程（`StageDiffusionProc`），可以放到别的机器上。

无论在哪个进程，扩散引擎都是同一个类 `DiffusionEngine`。单卡时它自己就能调用模型；多卡时另起几个 worker 进程，用共享内存把任务派下去。

一个请求依次经过：

1. OpenAI 接口层解析参数，交给 `AsyncOmni`；
2. Orchestrator 找到 stage 0，把请求变成 `OmniDiffusionRequest` 交过去；
3. `DiffusionEngine` 的调度器排队、合批；
4. 执行器把这一批派给各张卡的 `DiffusionWorker`；
5. worker 里的 `DiffusionModelRunner` 调用 FLUX 的 `FluxPipeline.forward()`；
6. 结果原路返回，编码成 base64。

和 SGLang 最大的不同是**谁来排队**。SGLang 的调度器在 rank 0 的 GPU 进程里，vLLM-Omni 的在 worker 之外。所以 vLLM-Omni 的 worker 只管执行，不需要各自维护一份队列。

### 2. 扩散引擎的主循环

```python
# 按 vLLM-Omni v0.34.0  diffusion/diffusion_engine.py  DiffusionEngine._busy_loop 简化
while not self.stop_event.is_set():
    self._process_aborts_queue()                      # 先处理取消
    self._wait_for_admission_if_needed_locked()       # 等一小会儿，凑一批
    sched_output = self.scheduler.schedule()          # 选出这一轮跑谁
    runner_output = self.execute_fn(sched_output)     # 派给 worker，跑一轮
    finished = self.scheduler.update_from_output(sched_output, runner_output)
    self._emit_outputs(finished, ...)                 # 完成的返回
```

结构和 vLLM 的 LLM 引擎一样：每一轮选一批，跑一轮，更新状态。**「一轮」有多长，由调度器决定**：

| | `RequestScheduler`（默认） | `StepScheduler`（`--step-execution`） |
|---|---|---|
| 一轮跑什么 | 整个请求，从编码到出图 | 批里每个请求各走一步 |
| 新请求什么时候能进来 | 这一批全部跑完 | 任何一步之间 |
| 取消什么时候生效 | 这一批跑完；少数模型能中途停 | 下一步之前 |
| 对模型的要求 | 有 `forward()` 就行 | 要把流程拆成准备、走一步、解码几个函数 |
| 一批几个 | `--max-num-seqs`，默认 1 | 同左 |

Table: vLLM-Omni 扩散引擎的两种调度器

支持按步执行的模型有 Qwen-Image、HunyuanImage-3、BAGEL、Helios 等，**没有 FLUX 和 Wan2.2**。

表里「少数模型能中途停」，说的是在 `forward()` 里自己检查取消信号的模型，例如 MiniMax-H3：引擎在共享内存里给每个请求留一个字节，取消时写成 1，模型在每步之间看一眼。FLUX 和 Wan2.2 没有写这个检查。SGLang 的取消也是在每步之间检查，写在公共的去噪 stage 里，所以用这个 stage 的模型都有。

### 3. 模型也是重写的

每个模型一个目录，例如 `models/flux/`：`pipeline_flux.py` 是流程，`flux_transformer.py` 是 DiT。和 SGLang 的区别在粒度：

- SGLang 把流程拆成 stage，模型只声明用哪些；
- vLLM-Omni 的 `forward()` 是一整个函数，写法接近 diffusers，通用的能力用 Mixin 加进来：

```python
# vLLM-Omni v0.34.0  models/flux/pipeline_flux.py（节选）
class FluxPipeline(nn.Module, FluxPipelineMixin, CFGParallelMixin,
                   DiffusionPipelineProfilerMixin, SupportsComponentDiscovery):
    supports_request_batch = True

    _dit_modules = ["transformer"]                       # offload、权重分片按这个找到各部分
    _encoder_modules = ["text_encoder", "text_encoder_2"]
    _vae_modules = ["vae"]
```

哪个 Mixin 没加、哪个计划没写，那个功能对这个模型就不可用。FLUX.1 的类里有 CFG 并行，DiT 里没有写序列并行的切分计划，所以 **vLLM-Omni v0.34.0 不能用 Ulysses 或 Ring 跑 FLUX.1-dev**，而 FLUX.2-dev、Qwen-Image 可以。选引擎时要按模型查，就是这个原因（[第七章](#1-先查目标模型支持哪些功能)）。

没有重写过的模型，也可以退回 diffusers：`--diffusion-load-format diffusers`。

> [!NOTE] Java 经验参照：进程边界先看硬件
>
> 后端拆服务，看的是独立伸缩、故障隔离、团队边界。按这个标准，SGLang 把调度器和执行器放在同一个进程，像是坏味道。
>
> 这里第一条约束是硬件：每张卡的权重和 CUDA 状态属于一个进程，所以 worker 进程的个数由卡数决定，不由业务决定。SGLang 把 `Scheduler` 放进 rank 0，因为它本来就要广播给其他 rank，放在一起少传一次。vLLM-Omni 的 Orchestrator 要串起几种引擎，不属于任何一张卡，就放在 API 进程里。读这类源码，先找出哪些东西必须和权重在一起，剩下的再按业务分。

## 五、xDiT

### 1. 每张卡跑同一份程序

```bash
xdit --model FLUX.1-dev --ulysses_degree 4 --prompt "A cat running in a garden"
```

`xdit` 命令做的事是：把各个并行度乘起来，算出要 4 个进程，然后用 `torchrun` 启动。4 个进程跑同一份程序，读同样的参数，各自加载模型，一起算同一张图，最后由持有结果的那个存成文件。

没有 HTTP，没有队列，没有调度器。跑完一个请求，程序就结束。要做成服务，得自己在 `xFuserModelRunner` 外面包一层：`initialize()` 加载一次，之后每个请求调一次 `run()`，还要自己把请求发给每个 rank。旧版自带的 Ray 示例（`xfuser/ray/`）在 0.8.0 里已经没有了。

### 2. 只换 attention 的 processor

序列并行改变的只有 attention 这一处：前后各加一次 all-to-all。adaLN、FFN 对每个 token 单独算，切开以后各算各的就行（[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)）。xDiT 利用的就是这一点：

![xDiT 只把 attention 的 processor 换掉](/img/in-post/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit-processor-swap.svg)

```python
# xDiT 0.8.0  model_executor/models/transformers/transformer_flux.py（节选）
class xFuserFlux1Transformer2DWrapper(FluxTransformer2DModel):   # 继承 diffusers 的模型
    def __init__(self, ...):
        super().__init__(...)
        for block in self.transformer_blocks + self.single_transformer_blocks:
            block.attn.processor = xFuserFluxAttnProcessor()     # 57 个 block 各换一次
```

再把这个 transformer 交给 diffusers 原来的 `FluxPipeline`，流程、调度器、VAE、LoRA 的加载全部照旧：

```python
# xDiT 0.8.0  model_executor/models/runner_models/flux.py（节选）
transformer = self.loader.load_transformer(xFuserFlux1Transformer2DWrapper)
pipe = FluxPipeline.from_pretrained(..., transformer=transformer)
```

子类没有增加新参数，权重名字和 diffusers 一样，**不需要写名字映射**。

这带来三个结果：

- **跟进新模型快**。diffusers 支持了，xDiT 只要写一个 processor 和一份说明；
- **单卡速度受限于 diffusers**。diffusers 直接跑 FLUX，GPU 只用到算力的 31%（[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)），要靠 `torch.compile` 补回来。xDiT 0.8.0 也加了一些融合 kernel，主要面向 AMD 的卡；
- **跟着 diffusers 的接口走**。diffusers 改了内部函数，xDiT 就要跟着改。

> [!NOTE] Java 经验参照：代理还是 fork
>
> 要改第三方库的行为，Java 里首选代理或装饰器：升级容易，维护成本低。实在不行才 fork 一份。
>
> 这里的取舍一样，再加一条限制：**代理改不了一个方法内部怎么算**。序列并行要改的正好是一个可以整体替换的对象，换 processor 就够了。融合算子、改显存布局、换量化后的线性层，都在方法内部，只有重写才做得到。所以 xDiT 选了代理，换来跟进新模型快；两个服务引擎选了 fork，换来单卡速度和更多的优化手段，代价是每个模型写一遍。

### 3. PipeFusion 是例外

PipeFusion 把图像切成几块，在几张卡之间流水线式地传，用的是上一步的 K / V。这改变了去噪循环本身，换 processor 不够，所以 xDiT 为它单独重写了 pipeline：参数里 `--pipefusion_parallel_degree` 大于 1，加载的就不是 diffusers 的 `FluxPipeline`，而是 `xFuserFluxPipeline`。

这也是为什么 PipeFusion 支持的模型很少：每个模型都要重写一遍去噪循环。

## 六、三条路并排看

### 1. 七步对照

![同一个请求在三个引擎里的七步](/img/in-post/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit-side-by-side.svg)

**说明**：

- **排队、合批**：SGLang 在 rank 0 的 GPU 进程里，vLLM-Omni 在 worker 之外，xDiT 没有；
- **走流程、算一步**：两个服务引擎都重写了，xDiT 用 diffusers 的；
- 图里的 vLLM-Omni 是只有一个 stage、多张卡的情况。单卡时，整条路都在 API 进程里。

### 2. 九样东西各在哪个进程

请求用到的东西放在哪个进程，决定了哪些能分开部署、进程挂了会丢什么：

| 对象 | SGLang | vLLM-Omni | xDiT | 活多久 |
|---|---|---|---|---|
| 1. HTTP 请求对象 | HTTP 进程 | API 进程 | 没有 | 一个请求 |
| 2. 等待队列 | rank 0 的 worker 进程 | 扩散引擎所在的进程 | 没有 | 到被选中 |
| 3. 模型权重 | 每个 worker 一份 | 每个 worker 一份 | 每个 rank 一份 | 进程的一生 |
| 4. 并行组 | worker 启动时建 | worker 启动时建 | 各 rank 自己建 | 进程的一生 |
| 5. 流程对象 | stage 列表 | 整个 `forward()` | diffusers 的 pipeline | 进程的一生 |
| 6. 跨步缓存 | DiT 对象里 | hook 里 | 包在 block 外的模块里 | 一次生成 |
| 7. 编译产物、CUDA graph | worker，预热时建 | worker，预热时建 | 每个 rank，预热时建 | 进程的一生，按形状 |
| 8. 三段之间的 embedding、latent | 进程内；分角色部署时走网络 | 进程内；分 stage 时走连接器 | 进程内 | 一次生成 |
| 9. 结果 | ZMQ 回 HTTP 进程 | 回 API 进程 | 写成文件 | 一个请求 |

Table: 同一个请求用到的九样东西在三个引擎里的位置

**说明**：

1. **差别集中在第 1、2、8、9 行**，都是服务层的事。第 3 到第 7 行三家几乎一样，机制本身已经趋同；
2. **第 2 行**：队列都在内存里。引擎进程重启，排队的请求就没了，需要平台在外面留一份（[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html#八同步与异步接口)）；
3. **第 4 行**：三家的 `parallel_state.py` 和 `GroupCoordinator` 几乎同名同构，因为都沿用了 vLLM 的写法：按维度建通信组，每个 rank 知道自己在组里排第几。看懂一家，另外两家就很快；
4. **第 7 行**：编译结果按形状建，属于进程，不属于请求。所以三家都要在接真实请求以前，用常用的分辨率预热一遍。

### 3. 机制上还差在哪里

前面各篇末尾有每种机制的参数，这里只列三家不同的地方：

| 机制 | SGLang | vLLM-Omni | xDiT |
|---|---|---|---|
| 合批 | 按请求，`--batching-max-size` | 按请求，或按步 | 命令行里一次给几个提示词 |
| PipeFusion | — | — | FLUX.1-dev、FLUX.2、SD3.5 |
| 流水线并行（省显存） | `--pp-size`，Wan2.1 / 2.2 | Wan2.2、Cosmos3、Kandinsky 6 | — |
| 每个请求选 LoRA | 有 | 有 | — ，启动时合并进权重 |
| 三段分离 | 按角色，`--disagg-role` | 按 stage，模型要先登记多段的 `PipelineConfig` | — |
| CUDA graph | 分段捕获 | 有 | 靠 `torch.compile` 的 `reduce-overhead` 模式 |
| 不影响画质的融合 kernel | 最多，`--quality` 选档 | 有 | 主要是 AMD 平台 |
| 实时、自回归视频 | `/v1/realtime_video` | 实验性质 | CausalWan，离线 |
| 语音、全双工 | 在 `sglang-omni` 项目 | 有 | — |
| 接口 | 图像、视频、3D 网格 | 图像、视频、语音、对话 | 没有，命令行 |
| 超分、插帧 | Real-ESRGAN、RIFE | RIFE | — |
| NVIDIA 以外的硬件 | AMD、Intel、昇腾、摩尔线程、Apple（MPS） | AMD、Intel、昇腾、摩尔线程 | AMD 有专门优化；昇腾、摩尔线程、MPS 只有设备分支 |

Table: 三个引擎不同的机制

其余的三家都有：Ulysses、CFG 并行、权重分片（vLLM-Omni 用的是 HSDP：机内分片、机间各留一份）、并行 VAE、Cache-DiT、FP8 量化、逐层 offload、预热。**有这个功能，不等于你的模型能用**，要看下一章的表。

### 4. 读源码从哪里进

| 想看 | SGLang（`multimodal_gen/runtime/`） | vLLM-Omni（`vllm_omni/`） | xDiT（`xfuser/`） |
|---|---|---|---|
| HTTP 入口 | `entrypoints/openai/image_api.py` | `entrypoints/openai/`、`entrypoints/async_omni.py` | `cli.py`、`runner.py` |
| 主循环、排队 | `managers/scheduler.py` | `diffusion/diffusion_engine.py`、`diffusion/sched/` | — |
| 合批条件 | `managers/dynamic_batch_admission.py` | `diffusion/sched/interface.py` | — |
| 生成流程 | `pipelines_core/composed_pipeline_base.py`、`stages/` | `diffusion/models/<模型>/pipeline_*.py` | `model_executor/models/runner_models/` |
| DiT | `models/dits/` | `diffusion/models/<模型>/*_transformer.py` | `model_executor/models/transformers/` |
| attention 与序列并行 | `layers/attention/` | `diffusion/attention/`、`hooks/sequence_parallel.py` | `model_executor/layers/usp.py` |
| 并行组 | `distributed/parallel_state.py` | `diffusion/distributed/parallel_state.py` | `core/distributed/parallel_state.py` |
| 跨步缓存 | `cache/` | `diffusion/cache/` | `model_executor/cache/` |
| offload | `managers/memory_managers/` | `diffusion/offloader/` | 沿用 diffusers |
| 权重加载 | `loader/` | `diffusion/model_loader/` | 沿用 diffusers |
| 三段分离 | `disaggregation/` | `engine/orchestrator.py`、`deploy/` | — |
| 实时、KV | `realtime/`、`layers/kvcache/` | `diffusion/diffusion_kv/` | `model_executor/pipelines/pipeline_causal_wan.py` |

Table: 三个引擎的源码入口

先从主循环开始，再看流程，最后进 DiT。这个顺序和请求走的顺序一样。

## 七、怎样选

### 1. 先查目标模型支持哪些功能

选引擎最容易犯的错，是看功能列表就决定。同一个引擎，换一个模型，能用的功能就变了。下面是本系列用到的三个模型：

| | 功能 | SGLang v1.0.1 | vLLM-Omni v0.34.0 | xDiT 0.8.0 |
|---|---|---|---|---|
| **FLUX.1-dev** | Ulysses / Ring | ✓ | **—** | ✓ |
| | 张量并行 | ✓ | ✓ | — |
| | PipeFusion | — | — | ✓ |
| | 跨步缓存 | Cache-DiT | Cache-DiT、TeaCache | DBCache、TeaCache |
| | 合批 | ✓ | ✓ | |
| **Wan2.2-A14B** | Ulysses / Ring | ✓ | ✓ | ✓ |
| | CFG 并行 | ✓ | ✓ | 只有图生视频 |
| | 流水线并行 | ✓ | ✓ | — |
| | 跨步缓存 | Cache-DiT；TeaCache 没有标定，开了不起作用 | Cache-DiT | DBCache、FBCache |
| | FP8 量化 | ✓ | **—** | ✓ |
| **MiniMax-H3** | Ulysses | ✓ | ✓ | ✓ |
| | 张量并行 | ✓ | ✓ | — |
| | 编码单独部署 | 按角色 | 有现成的部署文件 | — |
| | 跨步缓存 | Cache-DiT | Cache-DiT；TeaCache 限首尾帧生视频 | — |

Table: 三个模型在三个引擎里能用的功能（按各引擎的文档和源码）

几个容易踩的坑：

- vLLM-Omni 跑 FLUX.1-dev 不能用序列并行，4 张卡降不了单张图的延迟，只能一卡一个请求；
- SGLang 给 Wan2.2 开 TeaCache 不报错，也不加速；
- 三家的支持表都在快速变化，**以你要用的版本的文档为准**：SGLang 看各功能文档里的模型表，vLLM-Omni 看 `docs/user_guide/diffusion_features.md`，xDiT 看 `docs/runner/models.md`。

### 2. 再看场景

| 场景 | 选择 | 原因 |
|---|---|---|
| 对外的图像、视频服务 | SGLang 或 vLLM-Omni | 有接口、排队、合批、预热；按上一节的表和自己的压测定 |
| 语音对话、先推理再画图、几个模型串起来 | vLLM-Omni | 为多段模型设计（[《全模态服务》](/omni-modality-serving-stages-and-streaming.html)） |
| 实时、可以交互的视频 | SGLang | 有正式的会话接口（[《自回归视频》](/autoregressive-video-generation-kv-cache-and-sessions.html)） |
| 已经在用 vLLM 或 SGLang 跑 LLM | 同一家 | 镜像、监控、排障经验可以复用 |
| diffusers 刚支持的新模型 | 先用 diffusers，或两个引擎的 diffusers 回退 | 等原生实现出来再换 |
| 离线批量生成，或者研究并行算法 | xDiT | 一条命令就能多卡跑 |
| 慢互联（以太网、PCIe）上一张图用多卡 | xDiT 的 PipeFusion，仅限少数图像模型 | 每步只传几十 MB；多数情况下一卡一个请求更划算 |
| 一张卡，自己用 | diffusers 加 `torch.compile` | 不需要服务层 |
| Mac | SGLang（MPS） | 三家里只有它有完整的 MPS 平台层 |
| AMD、昇腾等其他硬件 | 按目标模型查支持情况 | 平台层两个服务引擎都有，但不是每个模型、每个 kernel 都适配过 |

Table: 不同场景选哪个引擎

### 3. 性能要自己测

本文没有给三家的速度对比，因为没有找到同一硬件、同一版本、同一组参数下三家都有的公开数据。各家公布的倍数，多数是和 diffusers 比，基线的设置也不一样，不能互相比。

自己测时注意四点：

1. **从客户端计时**，从发出请求到拿到文件。各家日志里的「去噪时间」包含的东西不一样；
2. **先预热再计时**，第一个请求含编译；
3. **精度和步数写死**。各家默认的精度、attention 后端、VAE 分块都可能不同。先关掉所有会改变画面的优化，比一次；再各自开到能接受的画质，比一次；
4. **记下版本号**。两周一个版本，结论很快会过期。

SGLang 仓库里有一个现成的脚本 `scripts/ci/utils/diffusion/run_comparison.py`，按这套方法起服务、发请求、取中位数，也留了 vLLM-Omni 和 LightX2V 的入口，可以拿来改。

### 4. 其他引擎

除了这三家，常见的还有：

| 引擎 | 是什么 | 什么时候考虑 |
|---|---|---|
| [LightX2V](https://github.com/ModelTC/LightX2V) | 图像、视频推理框架，有服务接口，支持张量、序列、CFG 并行 | 主要跑视频模型，尤其是它配套的少步蒸馏模型 |
| [FastVideo](https://github.com/hao-ai-lab/FastVideo) | 训练后处理（蒸馏、微调）和实时推理。SGLang 的扩散部分是 2025 年 9 月从它 fork 出来的 | 自己蒸馏视频模型 |
| TensorRT-LLM 的 VisualGen | NVIDIA 的实现，文档标注为实验性质 | 暂不建议用于生产 |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | 节点式的工作流工具，有本地 API | 设计师搭流程、做原型。流程定下来以后，可以把其中的 DiT 换成 SGLang 的插件 |
| [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/diffusion/overview.md) | 引擎上面的一层：路由、扩缩容、监控。后端可以是 SGLang、vLLM-Omni 或 FastVideo | 多个引擎实例需要统一调度 |

Table: 三个引擎之外的选择

## 八、本文小结

| | SGLang Diffusion | vLLM-Omni | xDiT |
|---|---|---|---|
| 一句话 | 扩散放进 LLM 服务的结构 | 扩散是多段模型里的一段 | 在 diffusers 上只做并行 |
| 进程 | HTTP 进程 + 每卡一个 worker | API 进程（可另起 stage 进程）+ 每卡一个 worker | `torchrun` 每卡一份 |
| 谁排队 | rank 0 的 `Scheduler` | `DiffusionEngine`，在 worker 之外 | 没有 |
| 流程 | 一串 stage | 一个 `forward()`；部分模型可按步 | diffusers 的 pipeline |
| 模型 | 重写 | 重写 | 继承 diffusers，换 processor |
| 跟进新模型 | 慢；可退回 diffusers | 慢；可退回 diffusers | 快 |
| 最突出的 | 单卡 kernel 优化、实时视频、平台多 | 多段模型、语音、按步合批 | 并行方式全、PipeFusion |
| 主要的不足 | 语音在另一个项目 | 功能按模型差别大，FLUX.1 没有序列并行 | 没有服务层 |

Table: 三个引擎小结

**落地顺序**：

1. 列出要上线的模型和必需的功能（几卡、量化、LoRA、合批）；
2. 按各引擎当前版本的支持表划掉不满足的；
3. 剩下的，用同一组参数从客户端压测；
4. 速度差不多时，选已经在用的那一家；
5. 版本写死，升级前重新压测、重新比画质。

引擎选定以后，还有一堆参数要定：几张卡、什么精度、缓存阈值多少。改了之后怎样判断画质有没有变差，线上出了问题先查哪里：[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)。

## 九、自测

1. 一个新的 DiT 刚合入 diffusers，三个引擎里谁最快能用多卡跑？代价是什么？

   <details markdown="1">
   <summary>答案</summary>
   xDiT。它继承 diffusers 的模型，只把 attention 的 processor 换成带 all-to-all 的版本，权重名字不变，不用写映射。SGLang 和 vLLM-Omni 要重写模型，再写权重映射；在那之前只能退回 diffusers 单独跑。代价是单卡速度受 diffusers 限制，也没有服务层。详见[第五章](#五xdit)。
   </details>

2. 序列并行用 hook 或换 processor 就能加上，把 RMSNorm 和 RoPE 合成一个 kernel 却不行，为什么？

   <details markdown="1">
   <summary>答案</summary>
   hook 只能在一个模块的 forward 前后插代码，processor 只能整体替换 attention。序列并行要改的正好在这些边界上：入口切 token，attention 前后交换数据。融合 kernel 要改的是几个算子之间怎样衔接，在函数内部。xDiT 的 processor 因为整个 attention 都归它写，倒是可以在里面融合；adaLN 这类在 block 里的，就要重写 block。详见[第二章](#二共同的底座diffusers)、[第五章](#五xdit)。
   </details>

3. SGLang 每个 rank 都有一个 `Scheduler`，会不会各自选出不同的请求？

   <details markdown="1">
   <summary>答案</summary>
   不会。只有 rank 0 从 ZMQ 收请求，收到后广播给同组的其他 rank。各 rank 拿到的请求和顺序一样，跑的代码一样，选出来的批也一样。它们必须同步，因为 attention 里要互相交换数据，有一个跑了别的请求，就会卡住。详见[第三章](#三sglang-diffusion)。
   </details>

4. 用户取消了一个正在生成的请求。vLLM-Omni 默认配置下，GPU 什么时候空出来？怎样才能更快？

   <details markdown="1">
   <summary>答案</summary>
   看模型。默认的 `RequestScheduler` 一轮跑完整个请求，主循环要等这一轮结束才处理取消，FLUX 和 Wan2.2 就是这样。更快有两条路：模型在 `forward()` 里自己检查取消信号，MiniMax-H3 已经这样做；或者打开 `--step-execution`，一轮只走一步，取消在下一步之前生效，前提是模型支持按步执行。详见[第四章](#2-扩散引擎的主循环)。
   </details>

5. 要用 4 张 H100 降低 FLUX.1-dev 单张图的延迟，三家各行不行？

   <details markdown="1">
   <summary>答案</summary>
   SGLang 可以，`--ulysses-degree 4`。xDiT 可以，但没有服务层。vLLM-Omni v0.34.0 不行：它的 FLUX.1 没有序列并行，只有张量并行（通信多，收益差）；FLUX.1-dev 的 CFG 蒸馏进了模型，CFG 并行也用不上。用 vLLM-Omni 就只能一卡一个请求，吞吐不受影响。详见[第七章](#1-先查目标模型支持哪些功能)。
   </details>

6. 两台 8×L40，机器之间是以太网，要部署 FLUX 服务，怎样安排？

   <details markdown="1">
   <summary>答案</summary>
   不要跨机器切一张图。跨机器的 Ring 每步要传 1 GB 以上，以太网受不了；PipeFusion 传得少，但只有 xDiT 有，还得自己写服务层。合理的做法是每张卡一个实例，16 个实例共用一个队列。FLUX 的权重约 31.5 GiB，L40 有 48 GB，放得下。延迟达不到要求，再在单机内用 SGLang 切 2 张或 4 张卡。详见[第七章](#七怎样选)、[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)。
   </details>

7. 某引擎的文章写着「比 diffusers 快 5 倍」，另一家写着「快 3 倍」。能不能说前一家更快？

   <details markdown="1">
   <summary>答案</summary>
   不能。先看基线：diffusers 开没开编译、用什么 attention 后端，差别就有 1.5 倍以上。再看有没有开缓存、少步这类改变画面的优化。还要看模型、分辨率、硬件。只有同一硬件、同一参数、从客户端计时的结果才能比。详见[第七章](#3-性能要自己测)。
   </details>

[^q0]: SGLang：HTTP 进程把请求变成 `Req`，用 ZMQ 发给 rank 0 的 worker；那里的 `Scheduler` 排队、合批，再广播给其他 rank；每个 rank 的 `GPUWorker` 让 `Req` 依次走过六个 stage；结果发回 HTTP 进程。vLLM-Omni：API 进程里的 Orchestrator 把请求交给 `DiffusionEngine`，它排队、合批，通过共享内存派给每张卡的 worker，worker 调用 `FluxPipeline.forward()`，结果原路返回。xDiT：没有 HTTP 和队列，`torchrun` 在每张卡上启动同一份程序，一起跑 diffusers 的 `FluxPipeline`，持有结果的 rank 存成文件。详见[第六章](#六三条路并排看)。

[^q1]: xDiT。它继承 diffusers 的模型和 pipeline，只替换 attention 的 processor，不用写权重映射。SGLang 和 vLLM-Omni 要把模型重写一遍，才能接上融合 kernel、量化、CUDA graph 这些优化；重写之前可以退回 diffusers 运行，但没有这些优化。PipeFusion 是例外，xDiT 也要为每个模型重写去噪循环。详见[第五章](#五xdit)。

[^q2]: 先查表：你的模型在这个引擎的这个版本里，能不能用你需要的功能。例如 FLUX.1-dev 要用 4 张卡降延迟，vLLM-Omni v0.34.0 没有序列并行，就排除了。再看场景：对外服务用 SGLang 或 vLLM-Omni，多段模型和语音用 vLLM-Omni，实时视频用 SGLang，离线多卡用 xDiT。剩下的自己压测，差不多就选已经在用的那一家。详见[第七章](#七怎样选)。
