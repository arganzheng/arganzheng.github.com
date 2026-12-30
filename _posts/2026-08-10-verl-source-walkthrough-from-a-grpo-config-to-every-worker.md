---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（11）：verl 源码导读——从一个 GRPO 配置追到每个 worker"
subtitle: "Reading verl: From One GRPO Config to Every Worker"
tags: [RL, verl, Ray, vLLM, FSDP, Source Code, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：本文走读的是 verl v0.10.0（2026-12-02）。这一版只剩 v1 trainer，`trainer.use_v1` 已不起作用；fully async 的参考实现移到了 verl-recipe；权重同步多了 vLLM 原生接口和 `sharded_nixl` 两类后端。

前面几篇每讲一个机制都给了 verl 里的落点：一个目录、一个类、一个函数名。这一篇把落点串成线。线的起点是一条命令——`python -m verl.trainer.main_ppo algorithm.adv_estimator=grpo actor_rollout_ref.actor.use_kl_loss=True trainer.nnodes=1 trainer.n_gpus_per_node=8 ...`——终点是 8 张卡上各自的进程在做什么、一步怎样在它们之间走完一整圈：一条样本从推理引擎进训练器经过哪些函数，一个参数从优化器更新完成到推理引擎用它生成下一个 token 又经过哪些函数。追完这条线，前面的"账"与"机制"就都有了代码的锚点；再看 slime 与 AReaL 在同一条线的哪几段做了不同的选择，就能分清哪些是这类系统的必然、哪些是 verl 的取舍。

verl v0.10.0 的代码量不小（`verl/` 下十一万多行 Python），这一篇只走一条主路：**v1 trainer + FSDP 后端 + vLLM server 模式 + 共置 `sync`**，然后在每个分叉口指一下另一条路（Megatron、SGLang、`separate_async`）在哪。读法上建议开着源码对照——文中引用的都是 v0.10.0 tag 的路径与函数名，不引行号。

本篇的核心问题：

> **一步在 verl 里走一整圈：一条样本从推理引擎进训练器，一个参数从优化器更新完成到推理引擎用它生成下一个 token，各经过哪些函数、哪些进程、哪条链路？[^q0] slime 和 AReaL 在这一圈的哪一段做了不同的选择？[^q1]**

版本：verl v0.10.0（tag `769b3e60`，2026-12-02）、vLLM v0.35.0；对照 slime v0.4.0、AReaL v2.1.2 与论文。

## 一、总览

本篇按**先把进程建起来、再走一步**组织：第二到六章从一条命令出发，看 driver 怎样建 worker 组、worker 怎样落到卡上、每张卡上的 hybrid worker 和 rollout server 里有什么；第七到九章让这些进程跑一步，依次是 `_step_once` 的控制流、权重同步、样本通路与异步；第十章在同一圈上对照 slime 与 AReaL 的选择。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一条命令建起每张卡上的进程，再让它们走完一步，最后对照 slime 与 AReaL
flowchart TB
    subgraph BUILD["从一条命令到每张卡上的进程（第二到六章）"]
        direction TB
        C2["<b>入口：从配置到 trainer（第二章）</b><br/>• 一条命令<br/>• main_ppo<br/>• PPOTrainer 的初始化"]
        C3["<b>单控制器：RayWorkerGroup 与 @register（第三章）</b><br/>• 三个类<br/>• @register 做什么<br/>• 代价与绕开它的地方"]
        C4["<b>资源池与共置（第四章）</b><br/>• ResourcePoolManager<br/>• placement group<br/>• create_colocated_worker_cls"]
        C5["<b>hybrid worker（第五章）</b><br/>• ActorRolloutRefWorker 的三层<br/>• @register 方法与前面各篇的对应<br/>• 引擎的边界"]
        C6["<b>rollout server（第六章）</b><br/>• RolloutReplica 与 LLMServerManager<br/>• 负载均衡与客户端<br/>• sleep / wake 的调用链"]
        C2 -- "trainer 初始化时建 worker 组" --> C3
        C3 -- "worker 组落到哪些卡" --> C4
        C4 -- "一张卡上的 worker 里住着什么" --> C5
        C5 -- "推理引擎那一半" --> C6
    end
    subgraph STEP["一步走一圈（第七到九章）"]
        direction TB
        C7["<b>一步的数据流（第七章）</b><br/>• _step_once 的九个阶段<br/>• old_log_prob 与 update_actor<br/>• 数据在哪"]
        C8["<b>权重同步（第八章）</b><br/>• checkpoint engine 选路<br/>• 四种引擎的形状<br/>• 版本号"]
        C9["<b>样本通路与异步（第九章）</b><br/>• TransferQueue、ReplayBuffer 的取样<br/>• agent loop 在 v1 里<br/>• 异步 checkpoint 恢复"]
        C7 -- "update_actor 之后，新权重回推理引擎" --> C8
        C8 -- "下一步的样本从哪来" --> C9
    end
    C10["<b>对照：slime 与 AReaL（第十章）</b><br/>• slime：不做抽象<br/>• AReaL：异步是主线<br/>• 哪些是必然、哪些是取舍"]
    C6 -- "进程都起来了，一步怎么走" --> C7
    C9 -- "同一圈上别的框架怎么选" --> C10
    classDef build fill:#e3f2fd,stroke:#1565c0;
    classDef step fill:#fff8e1,stroke:#f9a825;
    classDef cmp fill:#f5f5f5,stroke:#616161;
    class C2,C3,C4,C5,C6 build;
    class C7,C8,C9 step;
    class C10 cmp;
```

**说明**：

- **入口**：一条 `python -m verl.trainer.main_ppo` 命令怎样变成 driver 里的 trainer（[第二章](#二入口从配置到-trainer)）。
- **单控制器**：`@register` 只挂属性，`RayWorkerGroup` 把它变成切、发、收的组方法（[第三章](#三单控制器rayworkergroup-与-register)）。
- **资源池与共置**：资源池映射到 placement group，`create_colocated_worker_cls` 让一个进程持有多个角色（[第四章](#四资源池与共置worker-怎样落到卡上)）。
- **hybrid worker**：`ActorRolloutRefWorker` 分角色、`TrainingWorker`、引擎三层，RL 侧只调引擎的几个方法（[第五章](#五hybrid-workeractorrolloutrefworker-与-model-engine)）。
- **rollout server**：推理实例、客户端的负载均衡，以及 sleep / wake 从 worker 到 vLLM 的调用链（[第六章](#六rollout-server实例负载均衡sleep--wake)）。
- **一步的数据流**：`_step_once` 九个阶段的控制流，调用里只传 `KVBatchMeta`，张量在 TransferQueue（[第七章](#七一步的数据流_step_once-的九个阶段)）。
- **权重同步**：naive 走同卡 CUDA IPC，vLLM 原生后端由训练侧直接驱动 vLLM 的传输接口，其他后端走 checkpoint engine 的通用流程（广播、环、delta、分片直写四种形状）（[第八章](#八权重同步checkpoint-engine-的三条路)）。
- **样本通路与异步**：TransferQueue 与 `ReplayBuffer` 是同步与异步共用的解耦点，异步下在飞请求怎样恢复（[第九章](#九样本通路与异步)）。
- **对照**：slime 少一层抽象，AReaL 把异步当主线；三家趋同的是必然，不同的是取舍（[第十章](#十对照slime-与-areal-在哪里分道)）。

### 1. 一步在 verl 里走一圈：样本一程与权重一程

8 卡共置、FSDP、vLLM TP = 2（4 个实例）、`sync` 模式、GRPO。一步的一圈分两程：样本从推理引擎进训练器，新权重从训练器回推理引擎。

**样本一程**（阶段编号是[第七章](#七一步的数据流_step_once-的九个阶段) `_step_once` 的编号；第 6、8 阶段是 PPO 的 critic，GRPO 没有）：

| 阶段 | 谁在做 | 经过的进程 / 链路 | 对应函数 |
|---|---|---|---|
| 步前：提交 prompt | driver | driver → AgentLoopWorker | `_add_batch_to_generate()` → `_submit_batch_to_rollout` → `agent_loop_manager.generate_sequences` |
| 步前：生成 | AgentLoopWorker 的协程 | AgentLoopWorker → vLLM server（Ray RPC）→ EngineCore | `AgentLoopBase.run` → <code>LLMServerClient.<wbr>generate</code> → <code>vLLMHttpServer.<wbr>generate</code> |
| 步前：入库 | AgentLoopWorker（异步打分时加 RewardLoopWorker） | AgentLoopWorker → TransferQueue 存储单元：token id、推理侧 logprob、mask、reward；标签 `finished` / `failure`、`global_steps` | `tq.async_kv_batch_put`（轨迹）、`tq.async_kv_put`（状态标签） |
| 1 取样 | driver（`ReplayBuffer`） | driver ↔ TransferQueue 元数据服务：只读标签，拿回 `KVBatchMeta`（键 + 标签） | `replay_buffer.sample` |
| 2 [可选] 共置 RM 打分 | driver 发起（没有独立的 RewardLoopWorker 时） | 读 token id，写 reward | `_compute_reward_colocate` |
| 3 均衡 | driver | 通常不碰张量：按标签里的 `seq_len` 给 `KVBatchMeta` 的键重排；只有样本数不是所需倍数时，driver ↔ 存储单元：读一条样本作模板，写入补齐用的 padding 样本 | `_balance_batch` |
| 4 old_log_prob | hybrid worker | driver → hybrid worker（Ray RPC，只传 `KVBatchMeta`）；worker ↔ 存储单元：读 token id、mask，写 `log_probs`、`entropy`；随后 driver 读回这两列与 `response_mask`，写 `old_log_probs` | `_compute_old_log_prob` → `actor_rollout_wg.compute_log_prob` |
| 5 ref | hybrid worker | 同上：worker 写 `log_probs`，driver 读回后写 `ref_log_prob` | `_compute_ref_log_prob` → `compute_ref_log_prob` |
| 7 优势 | driver | driver ↔ 存储单元：读 `rm_scores`、`response_mask` 和几份 logprob，写 `advantages`、`returns` | `_compute_advantage` |
| 9 update_actor | hybrid worker | driver → hybrid worker（Ray RPC，只传 `KVBatchMeta`）；worker ← 存储单元：读 token id、mask、`log_probs`、`ref_log_prob`、`advantages` | `_update_actor` → `actor_rollout_wg.update_actor` → `train_mini_batch` |
| 步末 | driver | driver → TransferQueue：删掉这一步的全部键 | `tq.kv_clear(batch.keys)` |

Table: 一条样本的一程：从 agent loop 到 update_actor

样本一程经过五类进程（driver、AgentLoopWorker、vLLM server / EngineCore、TransferQueue 的元数据服务与存储单元、hybrid worker）、两条链路（Ray RPC 走控制命令与 `KVBatchMeta`，TransferQueue 走张量）。各阶段读写哪些列、driver 自己读回多少字节，在[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)。

**权重一程**：第 $$t$$ 步的 `update_actor` 结束后，某一层 `q_proj.weight` 的一个 fp32 分片（verl 默认 `model_dtype: fp32`）：

| # | 在哪个进程 | 函数 | 做什么 |
|---|---|---|---|
| 1 | hybrid worker（8 个 Ray actor 之一） | <code>TrainingWorker.<wbr>train_batch</code> → `engine.optimizer_step` | Adam 直接更新本 rank 持有的 fp32 分片（1/8；默认 `strategy: fsdp`，设成 `fsdp2` 时分片是 `Shard(0)` 的 DTensor；前向计算用 bf16） |
| 2 | driver（单控制器） | <code>PPOTrainerSync.<wbr>on_step_end</code> → <code>CheckpointEngineManager.<wbr>update_weights</code> | `backend == "naive"` → 直接调 `actor_wg.update_weights(mode="naive")` |
| 3 | driver → 8 个 hybrid worker | `RayWorkerGroup` 的 `update_weights`（`@register(ONE_TO_ALL)`） | 同一调用广播给全组，每个 worker 并行执行 4–9 |
| 4 | hybrid worker | <code>ActorRolloutRefWorker.<wbr>update_weights</code> | `set_expandable_segments(False)`; `empty_cache()` |
| 5 | hybrid worker → vLLM server | `rollout.resume(tags=["weights"])` → <code>vLLMHttpServer.<wbr>wake_up</code> → `engine.wake_up(["weights"])` | CuMemAllocator 把权重区域挂回（空的）；KV 池另归 `ExtensibleKVCache`，等 #9 |
| 6 | hybrid worker | <code>FSDPEngine.<wbr>get_per_tensor_param</code> → `module.state_dict()` → `convert_weight_keys` → `param.full_tensor()` | 分片名 → HF 名；8 卡 all-gather 成完整张量（Qwen3-4B 是 [4096, 2560]：32 头 × 128，隐藏维 2560；懒生成器） |
| 7 | hybrid worker → vLLM server | <code>ServerAdapter.<wbr>update_weights</code>（`vllm_rollout.py`）→ <code>BucketedWeightSender.<wbr>async_send_weights</code> → `server.clear_kv_cache` ; <code>server.<wbr>set_global_steps(t)</code> | 完整张量拷进 bucket（`update_weights_bucket_megabytes`，默认 2048 MB，上面的脚本设成 4096）；满了 → ZMQ 发 IPC handle + meta；发完清 prefix / mm / encoder cache，版本号推进到 t |
| 8 | vLLM worker（同一张卡的另一进程） | <code>vLLMColocateWorkerExtension.<wbr>update_weights_from_ipc</code> → `start_reload` → `BucketedWeightReceiver` → `rebuild_ipc` → `model.load_weights` → `finish_reload` | 和 #7 同时跑（#7 先非阻塞地发起这次 `collective_rpc`）：`start_reload` 把活的参数张量看回 checkpoint 布局；打开 handle，按 meta 切出 q_proj，Qwen3 的 `hf_to_vllm_mapper` 把它写进 qkv_proj 里 q 那一段（输出维；TP=2 取自己的一半）；最后一个桶写完，`finish_reload` 收尾 |
| 9 | hybrid worker → vLLM server | `actor.engine.to("cpu")`（只在开了 `param_offload` 时） ; `torch.distributed.barrier` ; `rollout.resume(tags=["kv_cache"])` → `wake_up` + `reset_prefix_cache` ; `set_expandable_segments(True)` | 训练器参数让出；等全部 rank 都让出（少了这一步，别的卡上可能 OOM）；KV 池挂回 |
| 10 | driver | 下一步 `step()` → `_add_batch_to_generate()`（agent loop 提交 `train_batch_size` 个 prompt）→ `_step_once` → `replay_buffer.sample` | 等这批 prompt 的组都到终态 |
| 11 | AgentLoopWorker（CPU Ray actor） | `AgentLoopBase.run` → <code>LLMServerClient.<wbr>generate</code> → Ray RPC（`server.generate.remote`）→ <code>vLLMHttpServer.<wbr>generate</code> | 请求进 vLLM |
| 12 | vLLM EngineCore | scheduler → <code>model_runner.<wbr>execute_model</code> → CUDA graph（地址没变，不重捕获） | decode 一步，qkv_proj 的 GEMM 用的就是 #8 写进去的字节 → 一个 token |

Table: 一个 fp32 分片的旅程：从 update_actor 到推理引擎

权重一程十二步、四类进程（driver、hybrid worker、vLLM server / EngineCore、AgentLoopWorker）、三条链路（Ray RPC、NVLink all-gather、CUDA IPC + ZMQ）；它的 #10–#11 就是下一步样本一程的开头，两程首尾相接成一圈。分离形态下第 2 步走 `nccl` / `nixl` / `sharded_nixl` 等后端，第 6–8 步换成 checkpoint engine 的 `send_weights` / `receive_weights`（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)），其余不变。

### 2. 进程地图

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 20, "wrappingWidth": 260}}}%%
%% 图：verl 的进程地图：driver 进程是单控制器，每张卡上 hybrid worker 与 vLLM EngineCore 共置，CPU 侧是 Ray 与奖励服务
flowchart TB
    subgraph D[driver 进程：单控制器]
        M[main_ppo → TaskRunnerV1.run] --> TR[PPOTrainerSync.fit / _step_once]
        TR --> RB[ReplayBuffer ↔ TransferQueue 元数据]
        TR --> CM[CheckpointEngineManager]
        TR --> RL[RewardLoopManager]
    end
    subgraph G[GPU 节点：8 张卡]
        direction LR
        subgraph W0[卡 0]
            H0["<b>hybrid worker</b><br/>• ActorRolloutRefWorker<br/>• FSDP actor + ref"]
            V0["<b>vLLM server、EngineCore</b><br/>• 每个实例各一个<br/>• TP rank 0 的 worker 进程"]
        end
        subgraph W1[卡 1]
            H1["<b>hybrid worker</b><br/>• ActorRolloutRefWorker<br/>• FSDP actor + ref"]
            V1["<b>vLLM worker 进程</b><br/>TP rank 1 of 实例 0"]
        end
        Wn[卡 2–7：同样 3 个实例]
    end
    subgraph C[CPU 侧 Ray actor]
        AL["<b>AgentLoopWorker × N</b><br/>协程：generate / tool"]
        RW[RewardLoopWorker × N]
        TQ[TransferQueue 存储单元]
    end
    TR -. Ray RPC · @register 分发 .-> H0
    TR -.-> H1
    CM -. sleep / wake / update .-> V0
    H0 -. CUDA IPC + ZMQ .-> V0
    H1 -. CUDA IPC + ZMQ .-> V1
    H0 <-. NVLink all-gather · FSDP 集合通信 .-> H1
    AL -. Ray RPC · generate .-> V0
    AL --> TQ
    RW --> TQ
    H0 -. 按键取样本 .-> TQ
```

### 3. verl 里的对象：住在哪个进程、谁创建、谁能看见

进程地图画的是「有哪几类进程」，下面这张表是「每类进程里住着什么」。读源码时最容易迷路的不是函数调用关系，而是**手上这个对象属于哪个进程、能看见什么**——前面几篇的每个机制都对应这张表里的一到两行：

| 对象 | 住在哪个进程 | 谁创建 | 活多久 | 谁能看见它 |
|---|---|---|---|---|
| `TaskRunnerV1` / `PPOTrainerSync` | driver | `main_ppo` 入口 | 整个作业 | 只有 driver——算法流程就这一份 |
| `RayWorkerGroup`（一组 Ray actor 的句柄） | driver 持句柄，actor 在 GPU 节点 | driver 启动时 | 整个作业 | driver 能按组调用；组内 rank 彼此通过集合通信可见 |
| `RayResourcePool`（placement group） | Ray 调度器 | driver 按配置创建 | 整个作业 | Ray 调度器与 driver；worker 自己不知道 |
| `ActorRolloutRefWorker`（hybrid worker） | 每张卡一个 GPU 进程 | worker 组创建时 | 整个作业 | 只有本进程；一个进程里同时持训练器、ref 与推理引擎的句柄 |
| model engine（`FSDPEngine` / `MegatronEngine`） | hybrid worker 进程内 | worker 初始化时 | 整个作业 | 只有本进程 |
| `RolloutReplica` / `vLLMHttpServer` | 独立的 server 进程 | worker 或 driver 按 `nnodes` 起 | 整个作业 | agent loop 通过 Ray RPC 看见（另有 OpenAI 兼容的 HTTP 接口给外部用）；driver 通过 checkpoint engine 看见 |
| vLLM `EngineCore` 与 TP worker | 每个推理实例一个 EngineCore 进程，另有每张卡一个 worker 进程，与 hybrid worker 同卡 | vLLM server 启动时 | 整个作业 | 只有 server 自己；它看不见训练侧的任何东西 |
| `AgentLoopWorker` 与它的几千个协程 | CPU 侧 Ray actor | `AgentLoopManager` | 整个作业；协程一条轨迹 | 只有本进程 |
| `RewardLoopWorker` | CPU 侧 Ray actor | `RewardLoopManager` | 整个作业 | 只有本进程 |
| TransferQueue 的元数据服务与存储单元 | CPU 侧 Ray actor | `tq.init()` | 整个作业；键在一步内 | 所有进程都能按键访问——**这是样本张量跨进程的唯一通路** |
| `KVBatchMeta`（键与状态标签） | driver 内存 | `ReplayBuffer` 查元数据服务得到 | 一步 | driver；worker 随调用收到自己那一份键——**调用的参数和返回值里只有它，没有张量** |
| `ReplayBuffer` | driver | trainer 初始化时 | 整个作业；组在里面活到被取出或淘汰 | 只有 driver |
| `CheckpointEngineManager` | driver 持有，两侧各有 engine | trainer 初始化时 | 整个作业 | driver 发起，两侧 worker 执行 |

Table: verl 里的十三类对象：住在哪个进程、谁创建、活多久、谁能看见

**说明**：

1. **「谁能看见」这一列的分界线就是进程边界**，而样本这一程真正跨进程的通路只有两条：Ray RPC（走元数据与控制命令）和 TransferQueue（走张量）。权重走的是另外的路：NVLink all-gather 与 CUDA IPC。看源码时碰到一个张量，先问它是从哪条通路来的，就不会把 driver 的代码和 worker 的代码读混。
2. **只有 hybrid worker 那一行是「一个进程里住着好几套东西」**——训练器、ref、推理引擎的句柄都在里面（引擎本身在同卡的 vLLM 进程里），也是[第五章](#五hybrid-workeractorrolloutrefworker-与-model-engine)要展开的那一行。分离形态下，推理引擎的进程换到另一组卡上，其余各行不变。
3. **寿命几乎全是「整个作业」**。只有三样东西短命：协程（一条轨迹）、TransferQueue 的键（一步）、`KVBatchMeta`（一步）。这解释了为什么 verl 的启动很慢而每步很快——绝大部分对象只建一次。

> [!NOTE] Java 经验参照：声明式远程调用，但它会改方法的语义
>
> `actor_wg.update_actor(batch)` 看起来是一次本地方法调用，`@register` 装饰器把它变成对一组远端进程的调用——这和 Java 里用注解生成远程代理（RMI stub、声明式 HTTP 客户端）是同一个套路：调用方不写传输代码。不成立的地方在于装饰器改的东西更多：那边的代理是一对一的，参数原样送过去、返回值原样带回来；这里 `dispatch_mode` 决定参数要不要**切开**、切成几份、哪个 rank 拿哪一份，以及返回值只收一个 rank 的还是全收。也就是说它改变的是方法的语义，不只是传输。写错了不会报参数类型错误：要么在组内的集合通信上静默挂住，要么让每个 rank 都拿到整份数据（本该各拿一份），训练照跑而等效 batch 已经不是你配的那个。

### 4. 本文的章节安排

| 章 | 内容 | 对应前文 |
|---|---|---|
| 二 | 入口：配置到 trainer | [《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)的编程模型 |
| 三 | 单控制器：`RayWorkerGroup` 与 `@register` | [《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html) |
| 四 | 资源池与共置：worker 怎样落到卡上 | [《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)、[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) |
| 五 | hybrid worker：`ActorRolloutRefWorker` 与 model engine | [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) |
| 六 | rollout server：实例、负载均衡、sleep / wake | [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)、[《Agentic rollout》](/agentic-rollout-multi-turn-tools-sandboxes-and-environment-services.html) |
| 七 | 一步的数据流：`_step_once` 的九个阶段 | [《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)、[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)、[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html) |
| 八 | 权重同步：checkpoint engine 的三条路 | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) |
| 九 | 样本通路与异步：TransferQueue、replay buffer、agent loop | [《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)、[《Agentic rollout》](/agentic-rollout-multi-turn-tools-sandboxes-and-environment-services.html) |
| 十 | 对照：slime 与 AReaL 在哪里分道 | — |
| 十一 | 小结 | — |
| 十二 | 自测 | — |

Table: 本文的章节安排

## 二、入口：从配置到 trainer

### 1. 一条命令

`examples/grpo_trainer/run_qwen3_4b_fsdp.sh` 是最短的完整例子，去掉环境变量后的骨架（脚本默认用 `uv run` 启动，设 `VERL_USE_UV=0` 就是下面这种直接调用）：

```bash title="run_qwen3_4b_fsdp.sh 的骨架"
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=512  data.max_response_length=1024 \
    actor_rollout_ref.model.path=Qwen/Qwen3-4B \
    actor_rollout_ref.actor.ppo_mini_batch_size=256  actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.use_dynamic_bsz=True  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=3000 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6  actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    trainer.nnodes=1  trainer.n_gpus_per_node=8
```

配置是 Hydra：`verl/trainer/config/ppo_trainer.yaml` 是根，通过 `defaults` 组合 `actor/`、`rollout/`、`engine/`、`algorithm/` 等子配置；命令行覆盖任意叶子。`use_kl_loss` 默认是 `False`，脚本里打开了它，一步里才有第七章的 ref 前向。与系统形态直接相关的默认值有两个：`trainer.v1.trainer_mode: sync` 和 `actor_rollout_ref.hybrid_engine: true`（共置）。`trainer.use_v1` 还在配置里，但只为兼容旧命令，`main_ppo` 总是用 v1。`rollout.mode` 只有 `async` 即 server 模式（`vllm_rollout.py` 的 `generate_sequences` 直接 `raise NotImplementedError`）。

### 2. `main_ppo`

```text title="main_ppo 的调用链"
main_ppo.main(config)
  └─ run_ppo(config, TaskRunnerV1)        # 设确定性相关的环境变量、Ray init；把 TaskRunner 作为一个 Ray actor 起起来
       └─ TaskRunnerV1.run(config)
            ├─ trainer_cls = get_trainer_cls(config.trainer.v1.trainer_mode)   # "sync" → PPOTrainerSync
            ├─ tq.init(config.transfer_queue)          # TransferQueue：元数据服务 + 存储单元（Ray actor）
            ├─ trainer = trainer_cls(config); trainer.init()                    # _setup：资源池、worker 组、rollout 实例、checkpoint manager
            ├─ init_agent_loop_manager()               # AgentLoopManagerTQ.create(llm_client=trainer.get_llm_client(), ...)
            ├─ trainer.fit(agent_loop_manager)         # 训练循环
            └─ finally：关 dataloader、结束日志、tq.close()
```

`get_trainer_cls` 查的是 `@register_trainer("sync")` 注册表——`trainer_sync.py` / `trainer_colocate_async.py` / `trainer_separate_async.py` 三个文件各注册一个（[《系统形态》的「verl 的三种 trainer 模式」一章](/rl-system-topologies-colocate-disaggregate-async.html#七verl-的三种-trainer-模式)）。`TaskRunner` 自己也是 Ray actor，是为了让 driver 逻辑不占用启动命令所在的机器。

### 3. `PPOTrainer.__init__` 与 `init()`

`trainer_base.py` 的 `PPOTrainer` 是 ABC，三个子类只覆盖钩子。构造时决定几个布尔量：`use_reference_policy`（有 KL 就要 ref）、`use_critic`（GRPO 为 False）、`use_teacher_policy`（蒸馏）；`_build_replay_buffer()` 按模式选 `ReplayBuffer`（sync）或 `ReplayBufferAsync`，配了 `trainer.v1.sampler.custom_sampler` 就用用户自己的类。`init()` → `_setup()` 是全部基础设施的构造点，第三、四、六章逐段读它。

## 三、单控制器：`RayWorkerGroup` 与 `@register`

### 1. 三个类

`verl/single_controller/` 只有几个文件，是 HybridFlow 编程模型（[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)）的全部实现：

| 文件 | 内容 |
|---|---|
| `base/worker.py` | Worker：每个 GPU 进程里的基类<br/>知道自己的 rank / world_size / master addr<br/>提供 get_availale_master_addr_port 等 |
| `base/worker_group.py` | WorkerGroup：一组 worker 的句柄；_bind_worker_method 把 worker 类上带 @register 的方法绑成组方法 |
| `base/decorator.py` | @register(dispatch_mode, execute_mode, blocking)；Dispatch / Execute 枚举与各 dispatch_fn / collect_fn |
| `ray/base.py` | RayResourcePool（placement group）· RayClassWithInitArgs · RayWorkerGroup（用 Ray actor 实现 WorkerGroup）· create_colocated_worker_cls |

Table: verl/single_controller/ 的四个文件

### 2. `@register` 做什么

worker 类的方法加装饰器：

```python title="@register 装饰 worker 方法"
class ActorRolloutRefWorker(Worker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self): ...

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def update_actor(self, data: TensorDict) -> TensorDict: ...

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="ref"))
    def compute_ref_log_prob(self, data: TensorDict) -> TensorDict: ...
```

装饰器只在方法上挂一个属性 `{dispatch_mode, execute_mode, blocking}`。`RayWorkerGroup` 构造时 `_bind_worker_method` 扫描 worker 类的所有方法，对带这个属性的每一个，在**组对象上生成同名方法**：

组方法 `update_actor(data)`：

1. `dispatch_fn(worker_group, data)` → 把 data 按 DP 切成 world_size 份（nd_compute：按 "actor" mesh 的 dp 维切，TP/PP 内的 rank 拿同一份）
2. `execute_fn` → 对每个 worker 调 `worker.update_actor.remote(chunk_i)`（execute_all）
3. `collect_fn(worker_group, outputs)` → 收回各 rank 的输出，按 mesh 拼回（只从每个 dp 组的一个 rank 收）

以 4 个 worker、actor mesh 为 DP = 2 × TP = 2 为例，一次 `update_actor(data)` 里数据的去向：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：组方法 update_actor 的切、发、收：按 actor mesh 的 dp 维切两份，同一 TP 组的两个 rank 拿同一份，每个 dp 组只收一个 rank 的输出
flowchart TB
    C["<b>driver</b><br/>self.actor_rollout_wg.update_actor(batch)"]
    DF["<b>dispatch_fn</b><br/>按 actor mesh 的 dp 维切成 2 份"]
    C0["chunk 0"]
    C1["chunk 1"]
    W0["<b>worker 0</b><br/>• dp 0<br/>• tp 0"]
    W1["<b>worker 1</b><br/>• dp 0<br/>• tp 1"]
    W2["<b>worker 2</b><br/>• dp 1<br/>• tp 0"]
    W3["<b>worker 3</b><br/>• dp 1<br/>• tp 1"]
    CF["<b>collect_fn</b><br/>每个 dp 组收一个 rank 的输出，按 mesh 拼回"]
    C --> DF
    DF --> C0 & C1
    C0 --> W0 & W1
    C1 --> W2 & W3
    W0 --> CF
    W2 --> CF
    W1 -. "输出不收" .-> CF
    W3 -. "输出不收" .-> CF
    CF --> R["返回 driver"]
```

同一个 TP 组里的两个 rank 必须拿到同一份数据（它们一起算同一批样本的不同切片），输出也只需要收一份；纯 FSDP、没有 TP / 序列并行时，每个 worker 自成一个 dp 组，上图退化成一份数据对一个 worker。

注册时写了 `blocking=False` 的方法（如 `update_weights`、`TrainingWorker.train_mini_batch`）不等第 3 步，直接返回 futures，调用方用 `ray.get` 或直接传给下一个组方法（`_materialize_futures` 自动等待）。

`Dispatch.ONE_TO_ALL`：同一参数发给全组，收回列表（`init_model`、`update_weights`、`to(device)`）；`DP_COMPUTE_PROTO`：按 rank 数切 `DataProto`，v0.10.0 的 worker 方法已经不用它；`make_nd_compute_dataproto_dispatch_fn(mesh_name)`：按 worker 上注册的 device mesh（"actor" 是 actor 的 FSDP mesh、"ref" 是 ref 的；`TrainingWorker` 自己的方法用 "train"）切，让 TP × PP × DP 的任意并行都能正确分发——Megatron 与 FSDP 共用同一套分发，靠的就是它。**控制器代码里一行 `self.actor_rollout_wg.update_actor(batch)`，底下就是"切、发、收"三步**，算法作者不碰 rank。

### 3. 代价与绕开它的地方

分发的代价是数据经 driver：`DataProto` 的切分与拼接在 driver 内存里做，一步几百 MB 到几 GB。v1 用 TransferQueue 绕开——组方法收发的是 `KVBatchMeta`（键 + 标签），worker 自己按键从存储单元取张量（第九章）。第二个绕开的地方是 rollout：生成不是组方法调用，是 agent loop 直接调推理服务的 Ray actor（`server.generate.remote`，不走 HTTP，第六章）。

## 四、资源池与共置：worker 怎样落到卡上

### 1. `ResourcePoolManager`

`_init_resource_pool_mgr()`（`trainer_base.py`）：

```python title="_init_resource_pool_mgr()：角色到资源池"
if not getattr(self, "_enable_hybrid_replicas", True):
    role = Role.Actor
else:
    role = Role.ActorRolloutRef if need_reference_policy(config) and not ref_in_actor else Role.ActorRollout
self.role_worker_mapping[role] = ray.remote(ActorRolloutRefWorker)
self.mapping[role] = "global_pool"
if role == Role.Actor and need_reference_policy(config) and not ref_in_actor:
    self.role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
    self.mapping[Role.RefPolicy] = "global_pool"

if need_critic(config):
    self.role_worker_mapping[Role.Critic] = ray.remote(TrainingWorker)
    self.mapping[Role.Critic] = "global_pool"

global_pool_id = "global_pool"
resource_pool_spec = {
    global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
}

if config.reward.reward_model.enable_resource_pool:
    ...                                                   # 检查 n_gpus_per_node / nnodes > 0
    reward_pool = [config.reward.reward_model.n_gpus_per_node] * config.reward.reward_model.nnodes
    resource_pool_spec["reward_pool"] = reward_pool
    self.mapping[Role.RewardModel] = "reward_pool"
...                                                       # 否则 RewardModel 也映射到 global_pool；蒸馏另加 teacher_pool
self.resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)
```

`Role` 枚举（`trainer/ppo/utils.py`）：`Actor / Rollout / ActorRollout / Critic / RefPolicy / RewardModel / ActorRolloutRef / Env / TeacherModel`。默认全部角色映射到 `global_pool`——**共置就是"所有角色一个池"**；生成式 RM 开 `enable_resource_pool` 就多一个 `reward_pool`；`separate_async` 的 standalone rollout 不走这张表，由 `LLMServerManager.create(start_rank=...)` 另起（第六章）。第一个分支 `Role.Actor` 也是给 `separate_async` 的：它默认把 `_enable_hybrid_replicas` 设成 `False`，训练卡上不放推理引擎，worker 只当训练器用。

### 2. placement group

`RayResourcePool.get_placement_groups(strategy="STRICT_PACK")`：一个节点一个 placement group，bundle 数 = 该节点的 GPU 数，每个 bundle `{"CPU": 3, "GPU": 1}`（3 是 `ResourcePoolManager.max_colocate_count` 的默认值：一张卡最多给 3 组 worker 共用，每个 worker actor 申请 1/3 张卡）。组内的 `STRICT_PACK` 约束见[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html)。`RayWorkerGroup._init_with_resource_pool` 对每个 pg 的每个 bundle 起一个 Ray actor（`_create_worker`），环境变量里塞 `RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT`（rank 0 的 actor 先起、拿到空闲端口、其余按它的地址初始化进程组）。**一个 worker = 一张卡 = 一个进程**，进程组由 worker 内的 FSDP / Megatron 自己 `init_process_group`。

### 3. `create_colocated_worker_cls`

同一个池里有多个角色（actor_rollout_ref + critic）时，不起两组进程——`_setup()` 里：

```python title="create_colocated_worker_cls：多角色合成一个 Worker"
for resource_pool, class_dict in self.resource_pool_to_cls.items():
    if not class_dict:
        continue
    worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)   # 把几个 worker 类合成一个 WorkerDict
    wg_dict = RayWorkerGroup(
        resource_pool=resource_pool,
        ray_cls_with_init=worker_dict_cls,
        **wg_kwargs,                                                       # device_name、profiler 选项
    )
    spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())                 # 按前缀拆回几个"虚拟"组
    all_wg.update(spawn_wg)
```

`WorkerDict` 在一个进程里持有 `{"actor_rollout_ref": ActorRolloutRefWorker(...), "critic": TrainingWorker(...)}`，方法名加前缀（`actor_rollout_ref_update_actor`）；`spawn` 生成的每个虚拟组把前缀去掉、重新绑定，控制器看到的仍是 `self.actor_rollout_wg.update_actor(...)` 与 `self.critic_wg.update_critic(...)`——**同一批进程、两个句柄**。这合并的是**训练侧**的几个角色。训练与推理的共置是另一回事：vLLM 的 worker 是单独的进程，和 hybrid worker 在同一张卡上轮流用显存（[第六章](#六rollout-server实例负载均衡sleep--wake)、[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)）。GRPO 没有 critic，`class_dict` 里只有 `actor_rollout_ref` 一项。PPO 的 critic 与 actor 在同一进程里，[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)算的"两套 16N"就在同一个 CUDA context 里。

## 五、hybrid worker：`ActorRolloutRefWorker` 与 model engine

### 1. hybrid worker 的三层

```text title="角色层、训练 worker 层、引擎层"
ActorRolloutRefWorker（verl/workers/engine_workers.py）        —— 角色层：知道 actor / ref / rollout 三者的关系与顺序
  ├── self.actor: TrainingWorker                                 —— 训练 worker 层：train_batch / infer_batch / to(device) / checkpoint；不知道 RL
  │     └── self.engine: BaseEngine（FSDPEngine | MegatronEngine | VeOmniEngine | TorchTitanEngine | AutomodelEngine）
  │                                                              —— 引擎层：build model / optimizer；forward_backward_batch；get_per_tensor_param；offload
  ├── self.ref: TrainingWorker（同一引擎类，无优化器；LoRA 时 ref 复用 actor 的 base）
  ├── self.rollout: ServerAdapter（vllm_rollout | sglang_rollout | trtllm_rollout 各一个）  —— 推理引擎的句柄（server 模式：指向另一个进程的 server）
  └── self.checkpoint_engine: 按 config.rollout.checkpoint_engine.backend 建（默认 naive）
```

`TrainingWorker` 是通用的：critic 用它、蒸馏的 teacher 用它、SFT 也用它。它的一次 `train_batch(data)` 调 `engine.train_batch(data, loss_function=self.loss_fn)`，引擎把它展开为：`optimizer_zero_grad` → `forward_backward_batch`（按动态 token 数切 micro-batch，默认 `use_dynamic_bsz=True`，上限 `ppo_max_token_len_per_gpu`；关掉时按 `ppo_micro_batch_size_per_gpu` 切；逐个前向、反向、累积梯度）→ `optimizer_step`。`loss_fn` 从外面给：actor 的是 `ActorRolloutRefWorker.init_model` 里按配置选的（默认 `ppo_loss`，它再调 `trainer/ppo/core_algos.py` 的 policy loss），critic 的由 trainer 在 `_setup` 里用 `critic_wg.set_loss_fn(value_loss)` 设。RL 特有的东西（哪些位置算 loss、优势怎么用）全在 loss_fn 里，worker 不知道。

### 2. `init_model`

`ActorRolloutRefWorker.init_model()`（`@register(ONE_TO_ALL)`，每个 worker 并行执行）：先建 ref（若有，配置从 actor 派生、MTP 强制关）、再建 actor（`TrainingWorker(config)` → `engine.initialize()` 建 FSDP 模型与优化器，然后设 loss）、接着建 rollout 句柄、最后建 checkpoint engine——**server 模式下这里不启动 vLLM**，只是 `ServerAdapter`（`vllm_rollout/vllm_rollout.py`）对象记下 `replica_rank / rollout_rank`，真正的 server 由 `LLMServerManager` 在 `_setup` 的后半段起（第六章），起好后 `_ensure_server_handle()` 按名字（`vllm_server_<replica>_<node>`）找到它。

### 3. `@register` 方法与前面各篇的对应

| 方法 | 分发 | 做什么 | 对应 |
|---|---|---|---|
| compute_log_prob(data) | nd_compute("actor") | actor.infer_batch → 旧策略 log π | [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)：重算 2N；[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)：bypass 时跳过 |
| compute_ref_log_prob(data) | nd_compute("ref") | ref.to(cuda) → infer → ref.to(cpu)（若 offload） | [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)：ref 的 8 GB 往返 |
| update_actor(data) | nd_compute("actor") | actor.train_mini_batch：train_mode() 里按 offload 配置把参数 / 优化器搬上 GPU → 逐 mini-batch train_batch → 退出时搬回 CPU | [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)：6N；[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)：优化器状态往返 |
| update_weights(global_steps, mode) | ONE_TO_ALL（不等结果） | 第一章权重一程表的 #4–#9 | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)、[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) |
| save_model_to_cpu / restore_model_from_cpu（DetachActorWorker） | ONE_TO_ALL | decoupled PPO 的 π_prox 快照 | [《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) |
| execute_checkpoint_engine(method) | DP_COMPUTE（不等结果） | 转发给 checkpoint engine（prepare / init_process_group / finalize） | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) |

Table: @register 方法的分发方式与前面各篇的对应

「分发」一列的 `ONE_TO_ALL`、`nd_compute` 是[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)里单控制器的分发方式；`data` 参数在 v1 里是 `KVBatchMeta`，张量由 worker 按键自取。

### 4. 引擎的边界

`verl/workers/engine/base.py` 的 `BaseEngine` 是训练后端的接口：`initialize / train_batch / infer_batch / forward_backward_batch / optimizer_step / to / get_per_tensor_param / save_checkpoint / load_checkpoint`；`sharded_nixl` 与 delta 同步另用 `get_per_tensor_param_shard`、`get_per_tensor_param_delta_shard`，只导出本 rank 的分片。FSDP 与 Megatron 的实现各在自己目录（`engine/fsdp/transformer_impl.py`、`engine/megatron/transformer_impl.py`）。**本系列把训练器当黑盒**的边界就在这里：RL 侧只调这几个方法。换 Megatron 只是 `actor.strategy=megatron` 加 `megatron_config`，worker 与 trainer 不变；`get_per_tensor_param` 里 Megatron-Bridge 的映射（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)）藏在 `MegatronEngine` 内。

## 六、rollout server：实例、负载均衡、sleep / wake

### 1. `RolloutReplica` 与 `LLMServerManager`

`_setup` 的后半段：

```python title="_setup 后半段：LLMServerManager 与 CheckpointEngineManager"
if getattr(self, "_enable_hybrid_replicas", True):
    self.llm_server_manager: LLMServerManager = LLMServerManager.create(
        config=self.config,
        worker_group=self.actor_rollout_wg,
        rollout_resource_pool=actor_rollout_resource_pool,
    )
else:                                                     # separate_async 默认：训练卡上不起推理实例
    self.llm_server_manager = LLMServerManager.create_empty(config=self.config)

checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
if checkpoint_engine_config.backend != "vllm_ipc":
    checkpoint_engine_config.backend = "naive"            # 共置：除了 vllm_ipc 一律 naive（同卡 CUDA IPC）
self.checkpoint_manager: CheckpointEngineManager = CheckpointEngineManager(
    config=checkpoint_engine_config,
    actor_wg=self.actor_rollout_wg,
    replicas=self.llm_server_manager.get_replicas(),
)
```

`LLMServerManager`（`workers/rollout/llm_server.py`）负责三件事：起 replica、起全局负载均衡器、弹性增删 replica。一个 **replica** = 一个推理实例（`workers/rollout/replica.py` 的 `RolloutReplica`），等价于一条 `vllm serve --data-parallel-size ... --tensor-parallel-size 2` 命令；8 卡 TP = 2 就是 4 个 replica。三种初始化：

| 方法 | 含义 |
|---|---|
| `init_hybrid(worker_group)`<br/>`init_hybrid_colocated(...)`（TRT-LLM 用） | 共置：replica 的 workers 就是 hybrid worker 组里对应的那 tp 个 actor（同一进程）；launch_servers 在它们旁边起 vLLM server 进程 |
| `init_colocated(resource_pool)` | 同池但独立进程，共享 GPU 但不同步权重：生成式 RM、蒸馏的 teacher 用它 |
| `init_standalone()` | 分离：独立资源池，自己的 placement group；separate_async 用 LLMServerManager.create(start_rank=hybrid_num_replicas) 起这一组，默认 rollout 全由它承担 |

Table: RolloutReplica 的三种初始化方式

`vLLMReplica.launch_servers()` 起的是 `vLLMHttpServer`（`vllm_rollout/vllm_async_server.py`）——一个 Ray actor，内部用 vLLM 的 `AsyncLLM` 引擎（EngineCore 是它的子进程，TP worker 各一个进程）。共置下 vLLM worker 进程与 hybrid worker 进程在同一张卡上：前者的 `vLLMColocateWorkerExtension`（`vllm_rollout/utils.py`，通过 vLLM 的 `worker_extension_cls` 注入）暴露 `update_weights_from_ipc`，后者通过 ZMQ 找到它——第一章表的 #7–#8。

### 2. 负载均衡与客户端

`LLMServerManager.get_client(client_cls)` 返回 `LLMServerClient`（sync）或 `FullyAsyncLLMServerClient`（async，带 abort 后的重试）。客户端自己不记 server 列表：`generate(request_id, prompt_ids, sampling_params)` 先向一个 **global load balancer**（Ray actor，默认类 `GlobalRequestLoadBalancer`，在 `workers/rollout/router.py`）要一个 server，拿到 handle 后直接调它，结束时归还。第一轮选在飞请求最少的 server，同一 `request_id` 之后的轮次粘到同一个 server（[《Agentic rollout》](/agentic-rollout-multi-turn-tools-sandboxes-and-environment-services.html)的粘性路由）；要换策略，用 `rollout.router_config_path` 指到自己的类。`separate_async` 开了 `trainer.v1.separate_async.hybrid_rollout.enable_switch`（默认关）时，训练卡上也有一组 replica，它的 `add_servers / remove_servers` 就是训练池兼职 rollout 的开关（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)）。

### 3. sleep / wake 的调用链

```text title="sleep / wake 的调用链"
PPOTrainerSync.on_sample_end → CheckpointEngineManager.sleep_replicas()
  → 每个 replica.sleep()（先等在飞请求排空）→ server_handle.sleep.remote() → vLLMHttpServer.sleep()
      → rollout_mode == HYBRID → _sleep_hybrid() → engine.sleep(level=2)（LoRA / MTP / NPU 时 level=1）→ engine.reset_encoder_cache()
          → EngineCore.sleep → pause_scheduler(mode="abort", clear_cache=True) → Worker.sleep(level)
              → ExtensibleKVCache.release_physical()    # KV 池不在 CuMem 池里：放掉物理页，保留地址
              → CuMemBackend.suspend(discardable) → CuMemAllocator.sleep(("weights", "runtime", "cudagraph"), discardable)
                # level=2 时 discardable 是全部可重写参数的地址：直接丢，不备份到 CPU；level=1 时为空

PPOTrainerSync.on_step_end → CheckpointEngineManager.update_weights(global_steps)
  → backend == "naive" → actor_wg.update_weights(global_steps, mode="naive")（ONE_TO_ALL，8 个 worker 并行）
      → ActorRolloutRefWorker.update_weights → 第一章表 #4–#9
          其中 rollout.resume(tags) → server_handle.wake_up.remote(tags) → engine.wake_up(tags) → Worker.wake_up → CuMemBackend.resume(tags) → CuMemAllocator.wake_up(tags)（含 kv_cache 时再 ExtensibleKVCache.recommit()）→ reset_prefix_cache
```

[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)讲的每个动作都在这条链上：`_sleep_hybrid` 选 level、`_get_wake_up_tags` 默认 `["kv_cache", "weights"]` 但 `update_weights` 里分两次各传一个、`clear_kv_cache` 顺带清 mm / encoder cache。

## 七、一步的数据流：`_step_once` 的九个阶段

### 1. 控制流

`PPOTrainer.fit()` 的循环体调 `self.step()`，后者按 `parameter_sync_step`（sync 模式为 1）调 `_step_once()`：

```python title="PPOTrainer._step_once()"
def _step_once(self, metrics: dict, timing_raw: dict, sample_batch_size: int) -> KVBatchMeta:
    # 1. 从缓冲取样（sync：等到 B 个组终态；这一步的 prompt 已在 step() 开头投出）
    with marked_timer("gen", timing_raw, color="red"):
        self.on_sample_begin()
        batch, off_policy_metrics = self.replay_buffer.sample(
            global_steps=self.global_steps,
            partition_id="train",
            batch_size=sample_batch_size,
        )
        metrics.update(off_policy_metrics)
        batch.extra_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        self.on_sample_end()          # sync：sleep_replicas —— 推理引擎让出显存

    # 2. [可选] 共置的 RM 打分
    if self.reward_loop_manager.reward_loop_worker_handles is None:
        with marked_timer("reward", timing_raw, color="yellow"):
            batch = self._compute_reward_colocate(batch, metrics=metrics)

    # 3. 按序列长度在 DP rank 间均衡
    batch = self._balance_batch(batch, metrics=metrics)

    # 4. 重算 log π_old（bypass_mode 时直接拷 rollout 的）
    with marked_timer("old_log_prob", timing_raw, color="blue"):
        batch = self._compute_old_log_prob(batch, metrics=metrics)

    # 5. [可选] ref 前向
    if self.use_reference_policy:
        with marked_timer("ref", timing_raw, color="olive"):
            batch = self._compute_ref_log_prob(batch, metrics=metrics)

    # 6. [PPO] 价值前向
    if self.use_critic:
        with marked_timer("values", timing_raw, color="cyan"):
            batch = self._compute_values(batch, metrics=metrics)

    # 7. 优势（GRPO 组内归一化；driver 上算，读回 reward、mask 与几份 logprob）
    with marked_timer("adv", timing_raw, color="brown"):
        batch = self._compute_advantage(batch, metrics=metrics)

    # 8. [PPO] 更新 critic
    if self.use_critic:
        with marked_timer("update_critic", timing_raw, color="pink"):
            batch = self._update_critic(batch, metrics=metrics)

    # 9. 策略更新
    if self.config.trainer.critic_warmup <= self.global_steps:
        with marked_timer("update_actor", timing_raw, color="red"):
            batch = self._update_actor(batch, metrics=metrics)

    return batch
```

然后 `fit()` 里：`_save_checkpoint`（按 `save_freq`）→ `on_step_end()`（sync：`update_weights`）→ `_validate`（按 `test_freq`）→ `_compute_metrics` → `tq.kv_clear(batch.keys)` 清掉这一步的样本。`marked_timer` 的名字就是日志里的 `timing_s/gen`、`timing_s/old_log_prob`、`timing_s/update_actor`、`timing_s/update_weights`——[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)算的三段时间在这里各有一个计时器；`perf/throughput` 是 token 数 / (步时间 × GPU 数)。

### 2. `_compute_old_log_prob` 与 `_update_actor`

两者都是"组方法 + 后处理"：

```text title="_compute_old_log_prob 与 _update_actor"
_compute_old_log_prob(batch)
  → self.actor_rollout_wg.compute_log_prob(batch)        # nd_compute("actor") 分发；worker 从 TQ 取张量、infer_batch、写回 log_probs 列
  → 若 rollout.calculate_log_probs：calculate_debug_metrics 算 training/rollout_probs_diff_* 指标   # 训推不一致的基线，见《异步与 off-policy》
_update_actor(batch)
  → self.actor_rollout_wg.update_actor(batch)            # 阻塞调用；worker：train_mini_batch → train_mode()（按 offload 配置搬上 GPU）→ 逐 mini-batch train_batch（micro-batch 循环、loss_fn = ppo policy loss）→ 退出时搬回 CPU
  → 收回 actor/* 指标（pg_loss、clip 比例、grad_norm、entropy）
```

worker 侧的 `train_batch` 在 `TrainingWorker` 里；loss 函数 `verl/trainer/ppo/core_algos.py` 的 `compute_policy_loss_*`（按 `actor.policy_loss.loss_mode` 选 vanilla / <span class="inline-tip" data-tip="Group Sequence Policy Optimization，用序列级重要性比做 clip 的 GRPO 变体">GSPO</span> / clip_cov / …）加 `rollout_correction` 的 IS 权重与 mask（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）。**RL 算法的代码集中在 `verl/trainer/ppo/` 下的几个文件**：优势与 loss 在 `core_algos.py`，IS 权重在 `rollout_corr_helper.py`，score centering 在 `score_centering.py`；系统代码不碰它们。

### 3. 数据在哪

v1 里 `batch` 是 `KVBatchMeta`（`ReplayBuffer.sample()` 返回，`verl/trainer/ppo/v1/replay_buffer.py`）：`partition_id`（"train" / "val"）、`keys`（`{uid}_{session}_{index}` 列表）、`tags`（每条的元数据），另有 `fields`（这批数据的列名）和 `extra_info`（随调用带的开关，如采样温度）。张量在 TransferQueue 的存储单元里；worker 收到 `KVBatchMeta` 后按键 `tq.kv_batch_get(...)` 取自己那份、算完 `kv_batch_put` 新列（`log_probs`、`ref_log_prob`、`advantages`）——worker 侧的取与写由 `@register` 套上的 `tqbridge` 装饰器（`verl/utils/transferqueue_utils.py`）代做。driver 自己也用 `tq.kv_batch_get` 读列，但读的是 worker 算出的结果：`_compute_old_log_prob`、`_compute_ref_log_prob` 把 `log_probs` 读回来改名写回，`_compute_advantage` 读 `rm_scores`、`response_mask` 和几份 logprob 算 GRPO 的组内归一化，`_compute_metrics` 再读一次（都在 `trainer_base.py`）。调用的参数和返回值里始终只有 `KVBatchMeta`。一步里各阶段读写哪些列的表在[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)。

## 八、权重同步：checkpoint engine 的三条路

### 1. 选路

`CheckpointEngineManager`（`verl/checkpoint_engine/base.py`）在构造时按 `config.rollout.checkpoint_engine.backend` 选引擎类（`CheckpointEngineRegistry`），`update_weights()` 分三条：

- `backend == "naive"`（共置 sync / colocate_async）
  - → `actor_wg.update_weights(mode="naive")`：第一章表 #4–#9，同卡 CUDA IPC；manager 不做别的
- vLLM 原生（`vllm_ipc` 共置；`vllm_nccl` / `vllm_sparse_nccl` / `vllm_sharded_rdt` / `vllm_nccl_m2n` 分离）
  - → `_update_weights_vllm_native()`：训练侧直接驱动 vLLM 自带的 `WeightTransferEngine`，中间没有 `CheckpointEngineWorker`；前后同样要腾出、挂回 KV（分离形态还要中断和恢复请求）
- 其他（nccl / nixl / sharded_nixl / mooncake / kimi_ckpt_engine / delta_sharded；分离）
  1. 临时组一个 `RayWorkerGroup` 包住所有 replica 的 workers
  2. `abort_replicas()`：中断在飞请求（部分 rollout）
  3. `release_kv_cache_replicas()`：释放推理侧的 KV 显存，权重留在原处（vLLM 的做法是先 `sleep` 再只 `wake_up(["weights"])`）
  4. `build_process_group(rollout)`：两侧 `prepare` 交出元数据 → 引擎类的 `build_topology` 分配 rank → 两侧 `init_process_group`
  5. `actor_wg.update_weights(mode=backend)` ∥ `rollout.update_weights()`：训练侧 `send_weights`、推理侧 `receive_weights` 同时跑
  6. `execute_checkpoint_engine("finalize")`：两侧收尾，按配置销毁临时进程组
  7. `resume_kv_cache_replicas()`; `resume_generation_replicas()`：挂回 KV、续接请求

第 5 步开始前 manager 会置上 `_weights_dirty`，两侧都完成才清掉：同步中途失败时，推理侧可能新旧权重混在一起，这时 `resume_generation_replicas()` 直接抛错，要重新同步一次才放行。

第 5 步训练侧走 `ActorRolloutRefWorker.update_weights(mode != "naive")` 的分支：`delta_sharded`、`sharded_nixl` 和 vLLM 原生后端把整个 `actor.engine` 交给引擎，由它自己决定导出全量还是本地分片；其他后端先 `get_per_tensor_param()` 拿生成器再 `checkpoint_engine.send_weights(generator)`。推理侧 `CheckpointEngineWorker.update_weights()` 在每个 rollout worker 上跑：`receive_weights()` 产出张量流 → `rollout.update_weights(流)` → IPC 进 vLLM——**最后一跳仍是第一章的 #7–#8**。

### 2. 四种引擎的形状

- **NCCLCheckpointEngine（nccl_checkpoint_engine.py）**
  - prepare()：rank 0 起 ZMQ pub 服务发元数据；build_topology：world = 发送方数 + 推理总卡数，发送方是 actor rank 0 加上与它同节点的 actor（`multi_sender`，默认开，同节点的只做中继）；init_process_group：临时 NCCL 组
  - send_weights：split_weight_chunks 切大张量 → 双缓冲 bucket → BroadcastOperation（异步线程里 broadcast）→ 换缓冲
  - receive_weights：_receive_weight_chunks 收 bucket + 元数据 → merge_weight_chunks 拼回 → yield (name, tensor)
- **NIXLCheckpointEngine / MooncakeCheckpointEngine**
  - 同样的 send / receive 接口；传输换成注册显存 + RDMA 单边读（下游从上游拉取）；拓扑是环，成员表可动态改
- **ShardedNixlCheckpointEngine（sharded_nixl_checkpoint_engine.py）**
  - send_weights(engine)：每个训练 rank 用 engine.get_per_tensor_param_shard 导出自己手里的分片，RDMA 单边写进各个 rollout worker 的缓冲，训练侧没有 all-gather
  - 谁收什么由推理侧报上来：`get_weight_ownership()` 返回每个 worker 的 TP / PP / EP rank 和常驻专家，发送方只写它要的部分；布局算一次就缓存
- **DeltaShardedCheckpointEngine（delta_checkpoint_engine.py + delta_sync/）**
  - send_weights(engine)：首次 seed 走 engine.get_per_tensor_param 的全量；之后 engine.get_per_tensor_param_delta_shard → 稀疏 gather → bucket → 广播
  - receive：稀疏负载 → SGLang custom_weight_loader（delta_loader.apply_delta）原地覆盖；只支持 SGLang，vLLM 的增量同步用 `vllm_sparse_nccl`

[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)的每个概念都在这些类里：bucket（`bucket_size`）、双缓冲（`send_buf / recv_buf`）、元数据与字节分离（ZMQ + NCCL）、`TensorMeta.chunk_offset`（大张量切块）、`magic_recv` 缓冲。

### 3. 版本号

`update_weights(global_steps)` 一路把 `global_steps` 带到最后：`ServerAdapter.update_weights` 末尾 `server_handle.set_global_steps.remote(global_steps)`，server 记下；agent loop 从 server 的响应里拿到版本、写进 `AgentLoopOutput` 的元数据 → TransferQueue 的 tag → trainer 的 `_compute_metrics` 算训练 batch 的 staleness（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）。

## 九、样本通路与异步

### 1. TransferQueue

v1 的样本存储是外部包 `transfer_queue`（Ascend 开源）：一个元数据服务加若干存储单元，都是 Ray actor；它的机制、一步里被用到的六次，以及"异步的本质是样本的生产与消费解耦"，在[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)。verl 里的调用点：

- `tq.init(config.transfer_queue)`：`verl/trainer/main_ppo.py`，建 trainer 之前；
- 写入：`trainer/ppo/v1/agent_loop_tq.py`，轨迹结束时 `tq.async_kv_batch_put` 写轨迹、`tq.async_kv_put` 写组的状态标签；
- `kv_batch_get` / `kv_batch_put`：worker 侧在 `verl/utils/transferqueue_utils.py` 的 `tqbridge` 里，driver 侧在 `trainer_base.py` 的 `_compute_*`；
- `kv_clear`：`trainer_base.py` 的 `fit()` 步末，以及 `replay_buffer.py` 淘汰组的时候。

### 2. `ReplayBuffer` 的取样

`replay_buffer.py`（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)讲过语义，这里看形状）：

```text title="ReplayBuffer.sample() 的循环"
ReplayBuffer.sample(global_steps, partition_id, batch_size)
  循环：
    _sync_metadata_from_transfer_queue()      拉最新的键与标签
    终态组 = status ∈ {finished, failure} 的 prompt uid
    _terminal_eviction_reasons() → _evict_terminal_groups()
                                              按矩阵淘汰：DAPO（reward 全同）· failure（sync 下可选）· [async] stale（跨版本 > 阈值）；淘汰的调 refill_fn 补发
    _sampleable_terminal_keys()               够 batch_size 个组 → _select_prompt_uids → _materialize_batch → 返回 KVBatchMeta + off_policy 指标
    不够 → _wait_for_next_poll（2 s）
ReplayBufferAsync 覆盖：_stale_terminal_keys（drop）· _has_enough_samples（wait 策略：有在飞组到阈值就阻塞）
```

`refill_fn` 是 trainer 注入的 `_add_prompts_to_generate(n)`：`_next_train_batch(n)` 从流式 dataloader 取够 n 个 prompt（`data.gen_batch_size` 在非 sync 模式、或 sync 下开了 DAPO 过滤 / 失败补发时，被 `resolve_gen_batch_size` 改成 1，这样才能按个数补发） → `_submit_batch_to_rollout(batch)` 在 TransferQueue 登记 `pending` 标签 → `agent_loop_manager.generate_sequences(batch)`。`_add_batch_to_generate()` 走同一条路，在每个 `step()` 开头投一整批（`train_batch_size` 个 prompt）：sync 模式下 `sample` 等它们全部终态；async 模式下 `on_train_begin` 还先投 `num_warmup_batches` 批，被淘汰的组靠 `refill_fn` 补发——**同一份 `sample()`，两种节律**。

### 3. agent loop 在 v1 里

`trainer/ppo/v1/agent_loop_tq.py` 的 `AgentLoopManagerTQ`：`create(config, llm_client, teacher_client, reward_loop_worker_handles)` 起 `AgentLoopWorker`（CPU Ray actor，数量 `rollout.agent.num_workers`）；`generate_sequences(prompts)` 把这批 prompt 按 worker 数切块（`prompts.chunk`）分给各 worker，不等生成结果就返回；worker 为每个 prompt 的每条 session 起协程跑用户的 `AgentLoopBase.run()`（`verl/experimental/agent_loop/`：`single_turn_agent_loop.py` 是单轮、`tool_agent_loop.py` 是多轮工具调用）；协程结束 → reward（`reward_loop_worker_handles` 非空时异步发给 RewardLoopWorker，否则留给 trainer 的 `_compute_reward_colocate`）→ `kv_put` 进 TransferQueue、tag 置 `finished`。**生成侧不知道 trainer 在等什么**，它只往存储里放；trainer 也不知道生成侧在跑什么，它只从存储里取。

### 4. 异步 checkpoint 恢复

`_save_checkpoint` 存训练状态（引擎的 `save_checkpoint`）、dataloader 位置、`global_steps`；异步模式再多存一份 TransferQueue 的内容（`tq.save_checkpoint` 写到 `global_step_<N>/transfer_queue`），里面有已完成但未训练的轨迹和在飞的 prompt。恢复时 `_load_checkpoint` 用 `tq.load_checkpoint` 装回来，`fit()` 开头再调 `_reissue_inflight_prompts()`：已 finished 的组原样保留，pending / running 的 prompt 清掉半截轨迹后重新提交（用恢复后的权重重新生成）；sync 模式每步都把样本用完，没有这一步——[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)里 RL 状态 checkpoint 的具体形状。

## 十、对照：slime 与 AReaL 在哪里分道

上面这条线在三个框架里都存在——都要起训练器与推理引擎、都要同步权重、都要有一个样本通路。分歧在几段。

### 1. slime：不做抽象

slime v0.4.0（智谱，GLM 系列的 RL 框架）的 `train.py` 只有 133 行，主循环直白到可以整段读（下面略去 critic、保存、评估和 `--release-train` 的分支）：

```python title="slime train.py 的主循环"
actor_model, critic_model = create_training_models(args, pgs, rollout_manager)   # Megatron；rollout_manager 管 SGLang 引擎 + router
...
actor_model.update_weights()                                                     # 首次同步
...
for rollout_id in range(args.start_rollout_id, args.num_rollout):
    ...
    rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))      # 生成（跑用户指定的 rollout 函数）

    if args.offload_rollout:
        ray.get(rollout_manager.offload.remote())                                # SGLang release_memory_occupation
    ...
    ray.get(actor_model.async_train(rollout_id, rollout_data_ref))               # Megatron 训练（含 offload_train）
    ...
    offload_train(actor_trains)
    if args.offload_rollout and not release_train:
        ray.get(rollout_manager.onload_weights.remote())                         # resume_memory_occupation(["weights"])
    was_paused = ray.get(rollout_manager.pause_rollout_admission.remote())       # 同步期间不放新请求
    actor_model.update_weights()                                                 # update_weights_from_tensor / from_distributed / from_disk
    if rollout_id + 1 < args.num_rollout:
        ray.get(rollout_manager.resume_rollout_admission.remote(was_paused))

    if args.offload_rollout:
        ray.get(rollout_manager.onload_kv.remote())
```

|  | verl | slime |
|---|---|---|
| 训练后端 | FSDP / Megatron / VeOmni / TorchTitan，BaseEngine 抽象 | 只有 Megatron；Megatron 参数原样透传（--tensor-model-parallel-size 就是 Megatron 的） |
| 推理后端 | vLLM / SGLang / TRT-LLM，RolloutReplica + AsyncServerBase 抽象 | 只有 SGLang；所有 SGLang 参数加 --sglang- 前缀透传（--sglang-mem-fraction-static） |
| 控制器 | 单控制器 + @register 分发；v1 用 TransferQueue | driver 顺序调几个 Ray actor 的方法；rollout manager 是一个 Ray actor |
| 权重同步 | checkpoint engine：naive、六种跨机后端、五种 vLLM 原生后端 | 共置：SGLang update_weights_from_tensor（CUDA IPC）<br/>分离：update_weights_from_distributed（NCCL 广播）<br/>磁盘：全量或只写变化的部分（--update-weight-mode delta） |
| 异步 | v1 三种 trainer 模式；replay buffer 的淘汰矩阵 | 同一个 train.py，把 --rollout-function-path 换成 fully_async_rollout 就是流式<br/>staleness 控制在 rollout 函数里 |
| agent | AgentLoopBase + tool schema + uni-agent 网关 | 自定义 generate 函数（--custom-generate-function-path），agent 逻辑就是一个 Python 函数；slime.agent 另带沙箱和 OpenAI / Anthropic 协议的适配器 |
| 模型接入 | 每个模型家族一张 Megatron-Bridge 映射表 + 引擎适配 | 自己写 Megatron ↔ HF 的权重转换（hf_to_megatron / megatron_to_hf），只需这一层 |

Table: verl 与 slime 的分歧

slime 的赌注是：**"少一层抽象"在这类系统里是优点**——Megatron 与 SGLang 各自的新特性（新的并行、新的 kernel、新的量化）不需要 slime 改一行就能用（参数透传），排障时调用栈短、每一步都能对到两个上游的文档。代价是绑定，三处：

1. 换 FSDP 或 vLLM 要重写；
2. 异步的形态由用户的 rollout 函数决定，框架不提供 staleness 的统一控制；
3. 多后端组合（FSDP 训练 + SGLang 推理）不存在。

对一个只用 Megatron + SGLang、模型是自家的团队，这个赌注是合理的；verl 的抽象层服务的是"任意组合"的需求，代价是每层抽象都要跟着上游演进。

### 2. AReaL：异步是主线

AReaL（蚂蚁，论文 Fu 等 2025）的分歧不在抽象多少，在**哪个形态是默认**：

|  | verl | AReaL |
|---|---|---|
| 默认形态 | sync（共置同步）；异步是 trainer_mode 的两个选项 | 异步分离；max_head_offpolicyness=0 时退化为同步（文档说"用于调试，通常慢 2 倍"） |
| staleness 控制点 | 消费端：replay buffer 取样时 drop / wait | 准入端：rollout controller 在请求开始前检查已放行的样本总数，到了由当前版本算出的上限就阻塞 |
| 生成 | agent loop 协程 → LLM server；abort / resume 是 checkpoint manager 的动作 | RolloutWorkflow.arun_episode 协程 → InferenceEngine.agenerate；interruptible generation 是引擎的一等能力 |
| 权重同步 | checkpoint engine，update_weights 是 trainer 钩子 | WeightUpdateMeta（xccl、disk 或 awex），训练引擎每步 update_weights(meta)，推理引擎按版本接收；版本对齐是 API 的一部分 |
| 算法 | PPO/GRPO 变体 + rollout_correction（IS / <span class="inline-tip" data-tip="rejection sampling，比值越界的样本直接丢掉">RS</span>）opt-in | decoupled PPO（use_decoupled_loss + recompute_logprob），三份 logprob；代码默认关，官方的 GRPO 示例配置都打开 |
| 训练后端 | 多后端 | FSDP2 / Megatron / Archon（自研 MoE 引擎） |

Table: verl 与 AReaL 的分歧

AReaL 的论点是：一旦接受异步，**系统与算法必须一起设计**——interruptible generation 决定了一条序列由几个版本生成、于是 π_behave 是分段的、于是 loss 必须把 behave 与 prox 分开、于是训练引擎必须每步能算 π_prox；准入控制让缓冲里的 staleness 有上界而不是事后淘汰、于是没有长度偏置、于是不需要 wait 策略。这条推理链在 verl 里也走得通（`separate_async` + `bypass_mode=false` + `wait` 近似它），但要用户自己把选项配对；AReaL 的示例配置直接给出配好的一组（准入上限 2–4，decoupled loss 打开），同步反而是特例。代价是 AReaL 在共置、同步、严格 on-policy 的场景上没有 verl 顺手，用户群也小得多。

### 3. OpenRLHF 的位置

OpenRLHF 也是 Ray + vLLM 的开源 RLHF 实现：actor / critic / ref / RM 各一组 Ray actor，vLLM 引擎独立、用 NCCL 广播同步权重——角色划分与"vLLM 作为独立引擎 + 广播权重"的路径和 verl 相同。它没有的是单控制器的分发抽象、共置的显存切换、异步的样本通路。

### 4. 哪些是必然、哪些是取舍

把三个框架放在一起，这条链上**三家都有、写法趋同**的段落是这类系统的必然：

- 推理引擎以服务形态存在、通过 sleep / release 让渡显存、通过 IPC / NCCL / RDMA 接收权重、按版本号标记样本；
- 训练器导出 HF 命名的张量流（verl 的 Megatron 后端经 Megatron-Bridge，slime 与 AReaL 有自己的转换层）；
- 样本经一个缓冲 / 队列解耦生产与消费，GRPO 以组为单位；
- agent 逻辑是用户的一个函数 / 协程，框架只要一条轨迹。

**三家不同**的段落是取舍：抽象层的厚度（verl 厚、slime 薄）、默认形态（verl 同步、AReaL 异步）、staleness 控制点（消费端 vs 准入端）、算法修正放在哪（可选项 vs 示例配置里默认打开）、后端组合的自由度（任意 vs 绑定）。选框架就是选这几个取舍，而不是选"哪个更快"——三家在各自的默认场景上都报告了接近的吞吐。

## 十一、本文小结

### 1. 要点回顾

- 一步走一圈。样本一程：agent loop 协程生成 → 轨迹写进 TransferQueue 存储单元 → `ReplayBuffer.sample()` 只拿回 `KVBatchMeta` → hybrid worker 按键取张量、写回 `log_probs` → driver 读回改名成 `old_log_probs` / `ref_log_prob` → driver 的 `_compute_advantage` 写回 `advantages` → `update_actor` → 步末 `kv_clear`。
- 权重一程，一个参数从优化器到下一个 token 的十二步：`train_batch` 更新分片 → `on_step_end` → `CheckpointEngineManager.update_weights`（naive）→ `ActorRolloutRefWorker.update_weights` → `wake_up(["weights"])` → `get_per_tensor_param`（all-gather）→ `BucketedWeightSender`（IPC + ZMQ）→ `update_weights_from_ipc` → `start_reload` / `load_weights` / `finish_reload` → `set_global_steps` → 全部 rank barrier → `wake_up(["kv_cache"])` + `reset_prefix_cache` → agent loop 请求 → EngineCore decode（CUDA graph 地址未变）。四类进程、三条链路。
- `@register(dispatch_mode)` 只挂属性；`RayWorkerGroup._bind_worker_method` 把它变成"切 / 发 / 收"的组方法；`nd_compute(mesh_name)` 让 FSDP 与 Megatron 共用分发。v1 用 TransferQueue 让分发只传 `KVBatchMeta`。
- `create_colocated_worker_cls` 把同一资源池的训练侧角色（如 actor 与 critic）合进一个进程、`spawn` 拆成多个句柄；训练与推理的共置是同一张卡上的两个进程，hybrid worker 里只有推理引擎的句柄；`ActorRolloutRefWorker` 三层（角色 / `TrainingWorker` / `BaseEngine`），RL 侧只调引擎的六七个方法。
- rollout 是 `RolloutReplica`（等价一条 `vllm serve`）+ `vLLMHttpServer`（Ray actor 包 `AsyncLLM`）+ `LLMServerClient`（最空实例 + 粘性）；共置下 `vLLMColocateWorkerExtension` 在同卡的 vLLM 进程里接 IPC。
- `_step_once` 九个阶段，除均衡外各有一个 `marked_timer`；RL 算法集中在 `verl/trainer/ppo/` 的几个文件里；组方法的调用里只有 `KVBatchMeta`，driver 只读回结果列（改名、优势、指标）。
- checkpoint engine：naive 走同卡 CUDA IPC；vLLM 原生后端由训练侧直接驱动 vLLM 的传输接口；其他后端七步（包 worker 组 → abort → 释放 KV → 建组 → send ∥ receive → finalize → 恢复 KV 与请求）；四种引擎形状（NCCL 双缓冲广播、NIXL / Mooncake 环、sharded_nixl 分片直写、delta 稀疏 gather）。
- 样本通路：TransferQueue（元数据 + 存储）是同步与异步统一的解耦点；`ReplayBuffer.sample` 同一份代码两种节律；`refill_fn` 补发；异步 checkpoint 连 TransferQueue 一起存，恢复后 `_reissue_inflight_prompts` 重发在飞的 prompt。
- 对照：slime 赌"少一层抽象"（只绑 Megatron + SGLang、参数透传），AReaL 赌"异步是主线"（准入控制 + 示例配置里打开的 decoupled PPO）；三家趋同的段落（服务化推理引擎、HF 张量流、缓冲、agent 函数）是必然，不同的（抽象厚度、默认形态、控制点、算法修正放在哪、组合自由度）是取舍。

### 2. 源码索引

| 模块 | 路径 |
|---|---|
| 入口 | verl/trainer/main_ppo.py（TaskRunnerV1）· verl/trainer/config/ppo_trainer.yaml |
| trainer | verl/trainer/ppo/v1/trainer_base.py（PPOTrainer）· trainer_sync.py · trainer_colocate_async.py · trainer_separate_async.py · replay_buffer.py · agent_loop_tq.py |
| 单控制器 | verl/single_controller/base/decorator.py（@register, Dispatch）· worker_group.py（_bind_worker_method）· ray/base.py（RayResourcePool, RayWorkerGroup, create_colocated_worker_cls） |
| worker | verl/workers/engine_workers.py（TrainingWorker, ActorRolloutRefWorker）· verl/workers/engine/{base,fsdp,megatron,veomni}/ |
| rollout | verl/workers/rollout/replica.py · llm_server.py · router.py · vllm_rollout/{vllm_async_server,vllm_rollout,utils,bucketed_weight_transfer}.py · sglang_rollout/ |
| 权重同步 | verl/checkpoint_engine/base.py · {nccl,nixl,sharded_nixl,mooncake,kimi,delta}_checkpoint_engine.py · vllm_weight_transfer.py · docs/advance/{delta_weight_sync,sharded_nixl_weight_sync}.md |
| 算法 | verl/trainer/ppo/{core_algos,rollout_corr_helper,score_centering}.py · verl/trainer/config/algorithm/rollout_correction.yaml · docs/algo/rollout_corr.md |
| agent | verl/experimental/agent_loop/ · verl/tools/base_tool.py · verl/utils/tokenizer/continuous_token_wiring.py |
| reward | verl/workers/reward_manager/ · docs/advance/reward_loop.rst |
| 异步与确定性 | docs/advance/{v1_async_trainer,determinism}.md · verl-recipe 仓库的 fully_async_policy/ 与 one_step_off_policy/（提交 fa64d1c），说明在 docs/advance/{fully_async,one_step_off,dynamic_schedule}.md |

Table: verl 源码索引

### 3. 下一篇

代码追完，剩下的是把前面各篇变成决策与运维，五个问题：

1. 给定模型、GPU 数与任务形态，按什么顺序推出系统形态、配比、两套并行配置、同步方式；
2. 跑起来后全步 MFU 怎么算、损失拆到哪几项；
3. RL 状态的 checkpoint 除了训练状态还有什么；
4. 两次运行怎样对齐到 bitwise；
5. 那些只有 RL 系统才有的故障——跨引擎的 NCCL hang、同步中途的 OOM、sleep 之后的静默错误、训推差异导致的 reward 崩塌、沙箱泄漏——各自的信号与排查路径。



> **凌晨两点告警：reward 曲线从上升变成平台，步时间没变，没有报错。十分钟内你要判断是 staleness 涨了、是训推不一致、是某个沙箱池挂了导致 reward 全为零、还是权重同步漏了一部分参数。你需要的每一个信号，在开训前有没有采集？**

《配置、可观测与排障》——从一张卡的比例到一条 hang 的排查。本篇之后系列的最后一篇。

**实践建议**：在 8 卡上跑 `run_qwen3_4b_fsdp.sh`（`trainer.logger` 默认就有 `console`），把一步日志里的 `timing_s/*` 逐项对到本篇第七章的九个阶段；然后开 Ray dashboard 看 actor 列表——数一数有几类进程、各在哪张卡上，与第一章的进程地图对一遍；最后在 `ActorRolloutRefWorker.update_weights` 的每个 `log_gpu_memory_usage` 处把时间戳也打出来，得到你这个配置下第一章那十二步各自的秒数。

## 十二、自测

1. `@register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))` 挂在 worker 方法上做了什么？谁把它变成“组方法”？

   <details markdown="1"><summary>答案</summary>

   只给函数挂一个属性（分发模式、是否阻塞）；`RayWorkerGroup._bind_worker_method` 在 driver 侧遍历 worker 类，对带属性的方法生成“切分参数 → 发给各 worker → 收集结果”的组方法绑到 worker group 上——driver 调一次，所有 worker 各执行一份。

   </details>

2. 共置在代码里是怎么实现的？训练器与推理引擎在一张卡上怎么共存？

   <details markdown="1"><summary>答案</summary>

   分两层。训练侧：`create_colocated_worker_cls` 把同一资源池的多个 worker 类（如 `ActorRolloutRefWorker` 与 critic）合成一个类，`spawn` 再拆成多个句柄，driver 像调用分开的组一样调用。训练与推理之间：同一张卡上有两个进程，hybrid worker 进程里是训练器、ref 和一个 `ServerAdapter` 句柄，推理权重和 KV 池在 vLLM 的 worker 进程里，两边靠 sleep / wake 与 offload 轮流用显存。`ActorRolloutRefWorker` 三层（角色 / `TrainingWorker` / `BaseEngine`）里 RL 侧只调引擎的六七个方法。

   </details>

3. verl 的 rollout 为什么做成 `RolloutReplica` + 常驻的推理服务？与直接在 worker 里调 `LLM.generate` 比多了什么、换回什么？

   <details markdown="1"><summary>答案</summary>

   一个 replica 等价一条 `vllm serve`，`vLLMHttpServer` 是包着 `AsyncLLM` 的 Ray actor，`LLMServerClient` 做最空实例 + 粘性路由；多了一层进程和一次 Ray actor 调用（主路径不走 HTTP，OpenAI 兼容接口留给外部 harness），换回 agent loop 不经过控制器直接请求、异步形态下 rollout 与训练解耦、server 模式绕开控制器的同步点。

   </details>

4. 通用 checkpoint engine（既不是 naive、也不是 vLLM 原生）的七步是什么？四种引擎形状各适合什么？

   <details markdown="1"><summary>答案</summary>

   把所有 replica 的 worker 包成一个组 → abort 在飞请求 → 释放 KV → 建临时进程组 → send ∥ receive → finalize → 挂回 KV 并恢复请求；NCCL 双缓冲广播适合固定集群；NIXL / Mooncake 环适合弹性、异构、跨机的分离形态；sharded_nixl 适合推理侧按专家切分的大 MoE（训练侧不用 all-gather）；delta 稀疏 gather 适合每步只有少量参数变化的增量同步。

   </details>

5. slime 与 AReaL 各赌了什么？三家“必然趋同”的四段是什么？

   <details markdown="1"><summary>答案</summary>

   slime：少一层抽象——只支持 Megatron + SGLang，参数直接透传，代码薄；AReaL：异步是主线——准入端控制 staleness（`max_head_offpolicyness`），示例配置里打开 decoupled PPO。趋同：推理引擎服务化、HF 张量流做训推之间的中间表示、replay buffer 作为同步 / 异步的解耦点、agent 以函数 / loop 接口接入。

   </details>

[^q0]: **样本一程**：AgentLoopWorker 的协程向 vLLM server 发 `generate`，轨迹结束后写进 TransferQueue 的存储单元 → driver 的 `ReplayBuffer.sample()` 只查元数据服务、拿回 `KVBatchMeta`（键与标签）→ 组方法把 `KVBatchMeta` 经 Ray RPC 分发给 hybrid worker，worker 经 `tqbridge` 按键取张量、写回 `log_probs`，driver 读回改名成 `old_log_probs` / `ref_log_prob` → driver 的 `_compute_advantage` 读 `rm_scores`、`response_mask` 和几份 logprob、写回 `advantages` → `update_actor` 里 worker 按键取齐各列做训练 → 步末 `kv_clear`。链路两条：Ray RPC 走控制命令与 `KVBatchMeta`，TransferQueue 走张量。**权重一程**十二步：`train_batch` 更新本 rank 的分片 → `on_step_end` → `CheckpointEngineManager.update_weights`（naive 后端）→ `ActorRolloutRefWorker.update_weights` → 推理引擎 `wake_up(["weights"])`（只挂权重区）→ `get_per_tensor_param`（FSDP / Megatron 逐参数 all-gather 成 HF 名字与形状的张量流）→ `BucketedWeightSender`（桶默认 2048 MB，CUDA IPC 句柄 + ZMQ 元数据）→ 同卡 vLLM 进程里的 `vLLMColocateWorkerExtension.update_weights_from_ipc`（`start_reload` 后打开句柄、取自己的 TP 分片、`load_weights`，最后 `finish_reload`）→ 全部 rank 过 barrier 后 `wake_up(["kv_cache"])` → `reset_prefix_cache` → 恢复调度 → 下一步 `generate` 的第一个 token。**进程**四类：driver（单控制器）、hybrid worker 进程（一个进程持有 actor / ref / rollout 多个角色对象，`create_colocated_worker_cls` 拼、`spawn` 拆句柄）、同卡的 vLLM 进程（`RolloutReplica` + `vLLMHttpServer` 包 `AsyncLLM`）、发请求的 AgentLoopWorker。**链路**三条：Ray RPC、rank 间 all-gather（NCCL，走 NVLink）、跨进程 CUDA IPC + ZMQ（共置）；分离形态的后端把最后一条换成 NCCL 双缓冲广播 / NIXL、Mooncake 环 / sharded_nixl 分片直写 / delta 稀疏 gather，或由训练侧直接驱动 vLLM 原生的传输接口。详见[第一章](#一总览)、[第三](#三单控制器rayworkergroup-与-register)至[九章](#九样本通路与异步)。
[^q1]: slime 在抽象层上不同：训练只绑 Megatron、推理只绑 SGLang，参数透传；没有 `@register` 分发，driver 顺序调几个 Ray actor 的方法，样本经 rollout manager（一个 Ray actor）；权重同步直接用 SGLang 的 `update_weights_from_tensor`（共置，CUDA IPC）/ `update_weights_from_distributed`（分离，NCCL 广播）；异步形态由用户的 rollout 函数决定。AReaL 在默认形态与控制点上不同：默认异步分离；staleness 在准入端控制（rollout controller 限制已放行的样本总数，上限随训练版本增加），verl 在消费端（replay buffer 取样时 drop / wait）；interruptible generation 是引擎的一等能力；`WeightUpdateMeta` 让版本对齐成为 API 的一部分；decoupled PPO 代码默认关、官方示例配置里打开。三家趋同的段落（服务化推理引擎、HF 命名的张量流、样本缓冲、agent 函数）是必然。详见[第十章](#十对照slime-与-areal-在哪里分道)。
