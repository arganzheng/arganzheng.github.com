---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（11）：verl 源码导读——从一个 GRPO 配置追到每个 worker"
subtitle: "Reading verl: From One GRPO Config to Every Worker"
tags: [RL, verl, Ray, vLLM, FSDP, Source Code, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-07-24
---

> **更新 @2026-12-30**：本文走读的是 verl v0.10.0（2026-12-03 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。这一版只剩 v1 trainer，`trainer.use_v1` 已不起作用；fully async 的参考实现移到了 verl-recipe；权重同步多了 vLLM 原生接口和 `sharded_nixl` 两类后端。

前面几篇每讲一个机制，都给了它在 verl 里的落点：一个目录、一个类、一个函数名。这一篇把这些落点连起来，看一条命令怎样变成 8 张卡上的一组进程，这些进程又怎样合作走完一步。

全篇跟同一个例子：用 GRPO 训练 Qwen3-4B，8 张卡，一步 512 个 prompt，每个 prompt 生成 5 条回答。样本跟其中一题 `a1` 的 5 条回答，权重跟第 0 层的 `q_proj.weight`。

本篇的核心问题：

> **一步在 verl 里走一整圈：一条样本从推理引擎进训练器，一个参数从优化器更新完成到推理引擎用它生成下一个 token，各经过哪些函数、哪些进程、哪条链路？[^q0] slime 和 AReaL 在这一圈的哪一段做了不同的选择？[^q1]**

版本：verl v0.10.0（tag `769b3e60`，2026-12-02）、vLLM v0.35.0；对照 slime v0.4.0、AReaL v2.1.2 与论文。`verl/` 下有十一万多行 Python，本篇只走一条主路：**v1 trainer + FSDP 后端 + vLLM server 模式 + 共置 `sync`**，在分叉口指一下另一条路（Megatron、SGLang、`separate_async`）在哪。文中引用的都是这个 tag 的路径与函数名，不引行号，可以开着源码对照。

## 一、总览

本篇按**先把进程建起来，再跟着例子走一步**组织：第二到四章看一条命令怎样建出 worker、worker 落在哪张卡、driver 怎样指挥它们；第五章跟一条样本从推理引擎走进训练器，第六章跟一个参数从训练器走回推理引擎，两段首尾相接就是一整圈；第七章拿同一圈去对照 slime 和 AReaL。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先建进程，再跟一条样本和一个参数各走一程，最后对照另外两个框架
flowchart TB
    subgraph BUILD["把进程建起来（第二到四章）"]
        direction TB
        C2["<b>从一条命令到 trainer（第二章）</b><br/>• 一条命令，main_ppo 的调用链<br/>• 这份配置让哪些开关打开、哪些关着"]
        C3["<b>一张卡上有哪几个进程（第三章）</b><br/>• 资源池与 1/3 张卡<br/>• hybrid worker 的三层<br/>• 推理实例：server、EngineCore、TP worker"]
        C4["<b>driver 怎样指挥一组 worker（第四章）</b><br/>• @register：切、发、收<br/>• 2560 个键切成 8 份<br/>• 只传键，不传张量"]
        C2 -- "trainer 要的进程，落在哪张卡" --> C3
        C3 -- "进程都在了，怎样发命令" --> C4
    end
    subgraph STEP["跟着例子走一圈（第五、六章）"]
        direction TB
        C5["<b>一条样本走一圈（第五章）</b><br/>• 生成与入库<br/>• _step_once 的九个阶段<br/>• a1 的 5 行逐列填满"]
        C6["<b>一个参数走一圈（第六章）</b><br/>• 三条同步的路，本文走 naive<br/>• q_proj 的十二步<br/>• 换成分离形态，哪几步不同"]
        C5 -- "参数更新了，怎样送回推理引擎" --> C6
    end
    C7["<b>slime 与 AReaL 在哪几段不同（第七章）</b><br/>• 同一圈逐段对照<br/>• 哪些是必然、哪些是取舍"]
    C4 -- "命令通了，数据怎样走" --> C5
    C6 -- "换个框架，哪几段不同" --> C7
    classDef build fill:#e3f2fd,stroke:#1565c0;
    classDef step fill:#fff8e1,stroke:#f9a825;
    classDef cmp fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3,C4 build;
    class C5,C6 step;
    class C7 cmp;
```

**说明**：

- **从一条命令到 trainer**：`python -m verl.trainer.main_ppo` 怎样变成 driver 里的 `PPOTrainerSync`，这份配置决定了哪些事（[第二章](#二从一条命令到-trainer)）。
- **一张卡上有哪几个进程**：每张卡两个进程，一个训练、一个推理；它们怎样放上去、各装着什么（[第三章](#三一张卡上有哪几个进程)）。
- **driver 怎样指挥一组 worker**：`@register` 把一次方法调用变成切、发、收三步，传的只是键（[第四章](#四driver-怎样指挥一组-worker)）。
- **一条样本走一圈**：`a1` 的 5 条回答从生成、入库，到取样、算优势、更新参数（[第五章](#五一条样本走一圈)）。
- **一个参数走一圈**：`q_proj.weight` 从 8 个训练分片，到 vLLM 每张卡上的 `qkv_proj`（[第六章](#六一个参数走一圈)）。
- **slime 与 AReaL**：哪些段落三家趋同，哪些是各自的取舍（[第七章](#七同一圈上slime-与-areal-哪几段不同)）。

### 1. 本文的章节安排

| 章 | 回答的问题 | 机制在哪篇讲过 |
|---|---|---|
| 二 | 一条命令怎样变成 trainer | [《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html) |
| 三 | 每张卡上有哪几个进程、各装着什么 | [《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)、[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) |
| 四 | driver 怎样指挥一组 worker | [《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html) |
| 五 | 一条样本经过哪些函数和进程 | [《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)、[《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html) |
| 六 | 一个参数经过哪些函数和进程 | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)、[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) |
| 七 | slime 与 AReaL 在哪几段不同 | — |
| 八 | 小结与源码索引 | — |
| 九 | 自测 | — |

Table: 本文的章节安排

## 二、从一条命令到 trainer

### 1. 一条命令

`examples/grpo_trainer/run_qwen3_4b_fsdp.sh` 是最短的完整例子，去掉环境变量后的骨架（脚本默认用 `uv run` 启动，设 `VERL_USE_UV=0` 就是下面这种直接调用）：

```bash title="run_qwen3_4b_fsdp.sh 的骨架"
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=512  data.max_response_length=1024 \
    actor_rollout_ref.model.path=Qwen/Qwen3-4B \
    actor_rollout_ref.actor.ppo_mini_batch_size=256  actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.use_dynamic_bsz=True  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=3000 \
    actor_rollout_ref.actor.use_kl_loss=True  actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6  actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    trainer.nnodes=1  trainer.n_gpus_per_node=8
```

配置是 Hydra：`verl/trainer/config/ppo_trainer.yaml` 是根，通过 `defaults` 组合 `actor/`、`rollout/`、`engine/`、`algorithm/` 等子配置；命令行覆盖任意叶子。

### 2. 这份配置决定了什么

脚本写出来的和默认的合在一起，后面每一章走哪条路就定了：

| 配置 | 取值 | 结果 |
|---|---|---|
| `algorithm.adv_estimator` | `grpo` | 没有 critic，第 6、8 阶段跳过 |
| `actor.use_kl_loss` | `True`（默认 `False`，脚本打开） | 需要参考模型，第 5 阶段多一次前向 |
| `trainer.v1.trainer_mode` | `sync`（默认） | 用 `PPOTrainerSync`；取样要等这一批全部生成完 |
| `actor_rollout_ref.hybrid_engine` | `true`（默认） | 共置：训练与推理用同一组卡 |
| `trainer.nnodes × n_gpus_per_node` | 1 × 8 | 8 个 hybrid worker，纯 FSDP，DP = 8 |
| `rollout.tensor_model_parallel_size` | 2 | 8 / 2 = 4 个推理实例 |
| `data.train_batch_size × rollout.n` | 512 × 5 | 一步 2560 条回答，每个 worker 320 条 |
| `actor.ppo_mini_batch_size × rollout.n` | 256 × 5 | 一个 mini-batch 1280 条，一步更新 2 次参数 |
| `rollout.checkpoint_engine.backend` | `naive`（默认） | 权重走同卡 CUDA IPC |

Table: 这份配置决定了什么

`ppo_mini_batch_size` 按 prompt 数写，`_update_actor` 会乘上 `rollout.n`；分到每个 worker，一个 mini-batch 是 160 条。

> [!NOTE] 两个容易误会的配置项
>
> - `trainer.use_v1` 还在配置里，但只为兼容旧命令，`main_ppo` 总是用 v1。
> - `rollout.mode` 只有 `async`，指的是 server 模式，和异步训练无关。`vllm_rollout.py` 的 `generate_sequences` 直接 `raise NotImplementedError`。

### 3. `main_ppo` 的调用链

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

`get_trainer_cls` 查的是 `@register_trainer("sync")` 注册表：`trainer_sync.py`、`trainer_colocate_async.py`、`trainer_separate_async.py` 三个文件各注册一个（[《系统形态》的「verl 的三种 trainer 模式」一章](/rl-system-topologies-colocate-disaggregate-async.html#七verl-的三种-trainer-模式)）。`TaskRunnerV1` 自己也是 Ray actor，这样 driver 的逻辑不占用敲命令的那台机器。

### 4. `PPOTrainer` 构造时定下的几件事

`trainer_base.py` 的 `PPOTrainer` 是抽象类，三个子类只覆盖钩子。

- **构造函数**把上面那张表变成几个布尔量：`use_reference_policy = True`、`use_critic = False`、`use_teacher_policy = False`（蒸馏才用）。`_build_replay_buffer()` 按模式选 `ReplayBuffer`（sync）或 `ReplayBufferAsync`；配了 `trainer.v1.sampler.custom_sampler` 就用自己写的类。
- **`init()` → `_setup()`** 建起全部基础设施：资源池、worker 组、推理实例、checkpoint manager。下一章就按这个顺序看。

## 三、一张卡上有哪几个进程

先看建好之后的样子。每张卡上两个进程：一个 hybrid worker 管训练，一个 vLLM worker 管推理；每 2 张卡再共用一个 `vLLMHttpServer` 和一个 EngineCore。

![8 张卡上的进程：每张卡一个 hybrid worker 和一个 vLLM worker，每 2 张卡一个推理实例，CPU 侧是 driver、AgentLoopWorker、RewardLoopWorker 与 TransferQueue](/img/in-post/verl-source-walkthrough-processes.svg)

下面按 `_setup()` 的顺序看它们怎样建出来：资源池 → hybrid worker → 推理实例。

### 1. 资源池：角色放到哪些卡

**资源池**是「一组卡」的名字。`_init_resource_pool_mgr()`（`trainer_base.py`）做两件事：给每个角色指定一个 worker 类和一个池，再给每个池写明每个节点几张卡。本文这份配置只走到其中几行：

```python title="_init_resource_pool_mgr()：本文配置走到的几行"
role = Role.ActorRolloutRef                               # 需要参考模型，且不和 actor 共用
self.role_worker_mapping[role] = ray.remote(ActorRolloutRefWorker)
self.mapping[role] = "global_pool"
...
resource_pool_spec = {
    "global_pool": [config.trainer.n_gpus_per_node] * config.trainer.nnodes,      # [8]
}
self.resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)
```

结果是：一个池 `global_pool`，8 张卡，里面只有 `ActorRolloutRef` 一个角色。**共置就是所有角色放在一个池里**。

> [!NOTE] 其他配置走哪几个分支
>
> `Role` 枚举（`trainer/ppo/utils.py`）有 `Actor / Rollout / ActorRollout / Critic / RefPolicy / RewardModel / ActorRolloutRef / Env / TeacherModel`。
>
> - **PPO**：`need_critic(config)` 为真，再加一个 `Role.Critic`，worker 类是 `TrainingWorker`，也映射到 `global_pool`。
> - **不需要参考模型**：角色是 `Role.ActorRollout`。
> - **生成式奖励模型**：打开 `reward_model.enable_resource_pool`，多一个 `reward_pool`；不打开就也放进 `global_pool`。蒸馏另加 `teacher_pool`。
> - **`separate_async`**：默认把 `_enable_hybrid_replicas` 设成 `False`，角色是 `Role.Actor`，worker 只当训练器用；有参考模型时，它单独占一个 `Role.RefPolicy`。推理实例不走这张表，由 `LLMServerManager.create(start_rank=...)` 另起。

### 2. placement group：一个 worker 占 1/3 张卡

池变成 Ray 的 placement group，worker 再放进去：

![一个 bundle 有 3 个 CPU 和 1 张 GPU，最多给 3 组 worker 共用；本文配置只用第一格，vLLM 进程不在 Ray 的账上](/img/in-post/verl-source-walkthrough-bundle.svg)

- **一个节点一个 placement group，一张卡一个 bundle**：`RayResourcePool.get_placement_groups(strategy="STRICT_PACK")` 建出 8 个 `{"CPU": 3, "GPU": 1}`。`STRICT_PACK` 要求整组在同一个节点上（[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html)）。
- **3 是 `ResourcePoolManager.max_colocate_count` 的默认值**：一张卡最多给 3 组 worker 共用，所以每个 worker actor 申请 1/3 张卡。这只是 Ray 的调度账，不限制显存。
- **一个 bundle 起一个 Ray actor**（`_create_worker`），环境变量里带着 `RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT`。rank 0 的 actor 先起、拿到空闲端口，其余按它的地址初始化进程组。进程组由 worker 里的 FSDP / Megatron 自己 `init_process_group`。

> [!NOTE] 有 critic 时：两个角色合进一个进程
>
> 同一个池里有多个角色时，不起两组进程。`_setup()` 用 `create_colocated_worker_cls` 把几个 worker 类合成一个：
>
> ```python title="create_colocated_worker_cls：多角色合成一个 Worker"
> for resource_pool, class_dict in self.resource_pool_to_cls.items():
>     if not class_dict:
>         continue
>     worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)   # 把几个 worker 类合成一个 WorkerDict
>     wg_dict = RayWorkerGroup(
>         resource_pool=resource_pool,
>         ray_cls_with_init=worker_dict_cls,
>         **wg_kwargs,                                                       # device_name、profiler 选项
>     )
>     spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())                 # 按前缀拆回几个"虚拟"组
>     all_wg.update(spawn_wg)
> ```
>
> 合出来的 `WorkerDict` 在一个进程里持有 `{"actor_rollout_ref": ActorRolloutRefWorker(...), "critic": TrainingWorker(...)}`，方法名加前缀（`actor_rollout_ref_update_actor`）。`spawn` 生成的每个虚拟组把前缀去掉、重新绑定，控制器看到的仍是 `self.actor_rollout_wg.update_actor(...)` 与 `self.critic_wg.update_critic(...)`：同一批进程、两个句柄。[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)里「两套 16N」就在同一个 CUDA context 里。
>
> 这合并的只是**训练侧**的角色。GRPO 没有 critic，`class_dict` 里只有 `actor_rollout_ref` 一项，这一步什么也没合。训练与推理能同卡，靠的是第 4 节的推理实例。

### 3. hybrid worker：训练侧的进程

#### 3.1 三层各知道什么

```text title="角色层、训练 worker 层、引擎层"
ActorRolloutRefWorker（verl/workers/engine_workers.py）        —— 角色层：知道 actor / ref / rollout 三者的关系与顺序
  ├── self.actor: TrainingWorker                                 —— 训练 worker 层：train_batch / infer_batch / to(device) / checkpoint；不知道 RL
  │     └── self.engine: BaseEngine（FSDPEngine | MegatronEngine | VeOmniEngine | TorchTitanEngine | AutomodelEngine）
  │                                                              —— 引擎层：build model / optimizer；forward_backward_batch；get_per_tensor_param；offload
  ├── self.ref: TrainingWorker（同一引擎类，无优化器；LoRA 时 ref 复用 actor 的 base）
  ├── self.rollout: ServerAdapter（vllm_rollout | sglang_rollout | trtllm_rollout 各一个）  —— 推理引擎的句柄（server 模式：指向另一个进程的 server）
  └── self.checkpoint_engine: 按 config.rollout.checkpoint_engine.backend 建（默认 naive）
```

- **角色层**知道 actor、ref、rollout 三者的关系和先后。
- **训练 worker 层**只会训练一个模型，不知道 RL。critic、蒸馏的 teacher、SFT 用的都是它。
- **引擎层**是训练后端。

「hybrid」指的是一个进程里同时有训练器、参考模型和推理引擎的**句柄**。`self.rollout` 只是 `ServerAdapter`，推理权重和 KV 池在同卡的另一个进程里（[《共置》里的进程图](/colocated-trainer-and-rollout-engine-memory-handoff.html#五一次切换的时间线verl-的-hybrid-worker)）。

#### 3.2 `init_model` 建出这三层

`ActorRolloutRefWorker.init_model()` 在 8 个 worker 上并行执行，依次做四件事：

1. 建 ref：配置从 actor 派生，MTP 强制关；
2. 建 actor：`TrainingWorker(config)` → `engine.initialize()` 建 FSDP 模型与优化器，然后设 loss；
3. 建 rollout 句柄：`ServerAdapter`（`vllm_rollout/vllm_rollout.py`）记下自己的 `replica_rank / rollout_rank`；
4. 建 checkpoint engine（默认 `naive`）。

**这里不启动 vLLM**。真正的 server 由下一节的 `LLMServerManager` 起，起好后 `_ensure_server_handle()` 按名字（`vllm_server_<replica>_<node>`）找到它。

#### 3.3 一次训练调用展开成什么

`TrainingWorker.train_batch(data)` 调 `engine.train_batch(data, loss_function=self.loss_fn)`，引擎把它展开成三步：

1. `optimizer_zero_grad`；
2. `forward_backward_batch`：把这个 mini-batch 切成几个 micro-batch，逐个前向、反向，累积梯度；
3. `optimizer_step`。

本文的脚本开着 `use_dynamic_bsz`，micro-batch 按 token 数切，一份不超过 `ppo_max_token_len_per_gpu=3000`；关掉时按 `ppo_micro_batch_size_per_gpu` 条数切。

`loss_fn` 从外面给，RL 特有的东西（哪些位置算 loss、优势怎么用）全在里面：actor 的在 `init_model` 里按配置选，默认 `ppo_loss`，它再调 `trainer/ppo/core_algos.py` 的 policy loss；critic 的由 trainer 在 `_setup` 里用 `critic_wg.set_loss_fn(value_loss)` 设。

#### 3.4 引擎的边界

`verl/workers/engine/base.py` 的 `BaseEngine` 是训练后端的接口，RL 侧只调这几个方法：`initialize / train_batch / infer_batch / forward_backward_batch / optimizer_step / to / get_per_tensor_param / save_checkpoint / load_checkpoint`。`sharded_nixl` 与 delta 同步另用 `get_per_tensor_param_shard`、`get_per_tensor_param_delta_shard`，只导出本 rank 的分片。

**本系列把训练器当黑盒，边界就在这里**。换成 Megatron，只是 `actor.strategy=megatron` 加 `megatron_config`，worker 与 trainer 不变；参数名的映射（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)）藏在 `MegatronEngine` 的 `get_per_tensor_param` 里。两个实现分别在 `engine/fsdp/transformer_impl.py` 和 `engine/megatron/transformer_impl.py`。

### 4. 推理实例：server、EngineCore 与 TP worker

`_setup` 的后半段起推理实例，再建 checkpoint manager：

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

`LLMServerManager`（`workers/rollout/llm_server.py`）负责三件事：起 replica、起全局负载均衡器、弹性增删 replica。一个 **replica** 就是一个推理实例（`workers/rollout/replica.py` 的 `RolloutReplica`），等价于一条 `vllm serve --tensor-parallel-size 2` 命令。

共置时它走 `init_hybrid(worker_group)`，以实例 0 为例：

1. 从 hybrid worker 组里取出 worker 0、1，查到它们在哪个节点、哪两张卡；
2. `vLLMReplica.launch_servers()` 在同一个节点上起一个 `vLLMHttpServer`（`vllm_rollout/vllm_async_server.py`），把 `CUDA_VISIBLE_DEVICES` 设成这两张卡。它是一个 Ray actor，里面是 vLLM 的 `AsyncLLM`；
3. `AsyncLLM` 起一个 EngineCore 子进程，EngineCore 再给两张卡各起一个 TP worker 进程；
4. TP worker 里注入 `vLLMColocateWorkerExtension`（`vllm_rollout/utils.py`，通过 vLLM 的 `worker_extension_cls`），它多出一个 `update_weights_from_ipc` 方法。同卡的 hybrid worker 就用它送权重（[第六章](#六一个参数走一圈)）。

最后那几行还定下了同步方式：共置时，除了 `vllm_ipc`，配置写什么都会被改成 `naive`。

> [!NOTE] 另外两种建法
>
> - `init_colocated(resource_pool)`：同一个池、独立的 worker，共享 GPU 但不同步权重。生成式奖励模型、蒸馏的 teacher 用它。
> - `init_standalone()`：分离，独立资源池，自己的 placement group。`separate_async` 用 `LLMServerManager.create(start_rank=hybrid_num_replicas)` 起这一组，默认 rollout 全由它承担。
>
> TRT-LLM 的共置用 `init_hybrid_colocated(...)`，比 `init_hybrid` 多传一个资源池。

### 5. 对象表：手上这个对象住在哪个进程

读源码最容易迷路的，是**手上这个对象属于哪个进程、能看见什么**。前面出现过的和后两章要用的对象，都在这张表里：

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

1. **「谁能看见」的分界线就是进程边界**。样本真正跨进程的路只有两条：Ray RPC（走元数据与控制命令）和 TransferQueue（走张量）。权重走另外的路：NVLink all-gather 与 CUDA IPC。碰到一个张量，先问它从哪条路来，就不会把 driver 的代码和 worker 的代码读混。
2. **只有 hybrid worker 一行是「一个进程里住着好几套东西」**。换成分离形态，推理引擎的进程换到另一组卡上，其余各行不变。
3. **寿命几乎全是「整个作业」**。只有三样短命：协程（一条轨迹）、TransferQueue 的键（一步）、`KVBatchMeta`（一步）。所以 verl 启动慢、每步快：绝大部分对象只建一次。

## 四、driver 怎样指挥一组 worker

driver 手上有一个组对象 `self.actor_rollout_wg`，它写一行 `self.actor_rollout_wg.update_actor(batch)`，8 张卡上的 worker 就各执行一份。这一章看中间发生了什么。

### 1. 三个类

`verl/single_controller/` 是 HybridFlow 编程模型（[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)）的实现，关键是三个类：

- **`Worker`**：每个 GPU 进程里的基类，知道自己的 rank 和 world_size。`ActorRolloutRefWorker` 继承它。
- **`WorkerGroup`**：driver 手上的组句柄。`RayWorkerGroup` 是用 Ray actor 实现的那一个。
- **`RayResourcePool`**：上一章的池，决定这组 worker 在哪些卡上。

### 2. `@register`：把一次调用变成切、发、收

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

装饰器只在方法上挂一个属性 `{dispatch_mode, execute_mode, blocking}`。`RayWorkerGroup` 构造时，`_bind_worker_method` 扫描 worker 类的所有方法，对带这个属性的每一个，在**组对象上生成同名方法**。组方法 `update_actor(data)` 做三步：

1. **切**：`dispatch_fn(worker_group, data)` 把 data 按 DP 切开，TP / PP 组内的 rank 拿同一份；
2. **发**：`execute_fn` 对每个 worker 调 `worker.update_actor.remote(chunk_i)`；
3. **收**：`collect_fn(worker_group, outputs)` 收回输出，按 mesh 拼回，每个 dp 组只收一个 rank 的。

先看一般情形。4 个 worker、DP = 2 × TP = 2 时，数据的去向是：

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

同一个 TP 组里的两个 rank 必须拿到同一份数据，它们一起算同一批样本的不同切片；输出也只需要收一份。

注册时写了 `blocking=False` 的方法（如 `update_weights`、`TrainingWorker.train_mini_batch`）不等第 3 步，直接返回 futures，调用方用 `ray.get`，或者直接传给下一个组方法（`_materialize_futures` 自动等待）。

### 3. 代入例子：2560 个键切成 8 份

本文是纯 FSDP，没有 TP，也没有序列并行，每个 worker 自成一个 dp 组，上图退化成一份数据对一个 worker。组方法的参数是 `KVBatchMeta`，里面是 2560 个键和它们的标签：

![2560 个键先按 seq_len 重排，再按 320 个一段切给 8 个 worker，题目 a1 的 5 条落在 5 个 worker 上](/img/in-post/verl-source-walkthrough-dispatch-2560.svg)

- 键的格式是 `{uid}_{session}_{index}`：`a1_2_0` 是题目 `a1` 的第 2 条回答（从 0 数），一条回答只产出一段轨迹时，最后一位是 0。
- 切之前，driver 先按长度重排（`_balance_batch`），让每个 worker 分到的 token 总数接近，否则长的那份会让其余 7 张卡干等。
- 重排把同一题的 5 条打散了。GRPO 的优势要在这 5 条之间算均值和标准差，所以这一步在 driver 上做，不在 worker 上做。

### 4. 三种分发方式

**device mesh** 是一张表，记着每个 rank 在 DP、TP、PP 各维上的坐标。分发方式的差别，就在按不按这张表切：

| 分发方式 | 参数怎样分 | 谁在用 |
|---|---|---|
| `Dispatch.ONE_TO_ALL` | 同一份参数发给全组，收回列表 | `init_model`、`update_weights`、`to(device)` |
| `make_nd_compute_dataproto_dispatch_fn(mesh_name)` | 按 worker 上注册的 mesh 切：`"actor"` 是 actor 的，`"ref"` 是 ref 的，`TrainingWorker` 自己的方法用 `"train"` | 所有带数据的方法：`update_actor`、`compute_log_prob`、`compute_ref_log_prob` |
| `DP_COMPUTE_PROTO` | 按 rank 数切 `DataProto` | v0.10.0 的 worker 方法已经不用它 |

Table: 三种分发方式

第二种让 TP × PP × DP 的任意并行都能正确分发，Megatron 与 FSDP 共用同一套。算法作者只写一行组方法，不碰 rank。

| 方法 | 分发 | 做什么 | 对应 |
|---|---|---|---|
| compute_log_prob(data) | nd_compute("actor") | actor.infer_batch → 旧策略 log π | [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)：重算 2N；[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)：bypass 时跳过 |
| compute_ref_log_prob(data) | nd_compute("ref") | ref.to(cuda) → infer → ref.to(cpu)（若 offload） | [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)：ref 的 8 GB 往返 |
| update_actor(data) | nd_compute("actor") | actor.train_mini_batch：train_mode() 里按 offload 配置把参数 / 优化器搬上 GPU → 逐 mini-batch train_batch → 退出时搬回 CPU | [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)：6N；[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)：优化器状态往返 |
| update_weights(global_steps, mode) | ONE_TO_ALL（不等结果） | 第一章权重一程表的 #4–#9 | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)、[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) |
| save_model_to_cpu / restore_model_from_cpu（DetachActorWorker） | ONE_TO_ALL | decoupled PPO 的 π_prox 快照 | [《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) |
| execute_checkpoint_engine(method) | DP_COMPUTE（不等结果） | 转发给 checkpoint engine（prepare / init_process_group / finalize） | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) |

Table: @register 方法的分发方式与前面各篇的对应

「2N」「6N」是一次前向、一次前向加反向的 FLOP，N 是参数量。

> [!NOTE] Java 经验参照：声明式远程调用，但它会改方法的语义
>
> `actor_wg.update_actor(batch)` 看起来是一次本地方法调用，`@register` 装饰器把它变成对一组远端进程的调用——这和 Java 里用注解生成远程代理（RMI stub、声明式 HTTP 客户端）是同一个套路：调用方不写传输代码。不成立的地方在于装饰器改的东西更多：那边的代理是一对一的，参数原样送过去、返回值原样带回来；这里 `dispatch_mode` 决定参数要不要**切开**、切成几份、哪个 rank 拿哪一份，以及返回值只收一个 rank 的还是全收。也就是说它改变的是方法的语义，不只是传输。写错了不会报参数类型错误：要么在组内的集合通信上静默挂住，要么让每个 rank 都拿到整份数据（本该各拿一份），训练照跑而等效 batch 已经不是你配的那个。

### 5. 只传键：张量不经过 driver

切和拼都在 driver 上做，如果参数里带着张量，一步几百 MB 到几 GB 都要经过它。v1 用两个办法绕开：

- **参数里没有张量**。组方法收发的是 `KVBatchMeta`（`verl/trainer/ppo/v1/replay_buffer.py`）：`partition_id`（`"train"` / `"val"`）、`keys`、`tags`，另有 `fields`（列名）和 `extra_info`（随调用带的开关，如采样温度）。worker 收到自己那 320 个键，由 `tqbridge`（`verl/utils/transferqueue_utils.py`，`@register` 套上的）替它从 TransferQueue 取张量，算完再把新列写回去。
- **生成不走组方法**。agent loop 直接调推理服务的 Ray actor（`server.generate.remote`，不走 HTTP）。

driver 自己也读张量，但只读 worker 算出的**结果列**：logprob、reward、mask。哪个阶段读写哪几列、一共多少字节，在[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)。

## 五、一条样本走一圈

现在让这些进程跑起来。跟的是题目 `a1`：5 条回答，规则奖励给它们打的分是 1、0、1、0、0。

### 1. 全程一览

阶段编号是 `_step_once` 里的编号，第 6、8 阶段是 PPO 的 critic，本文没有。

| 阶段 | 谁在做 | 经过的进程 / 链路 | 对应函数 | 例子里 |
|---|---|---|---|---|
| 步前：提交 prompt | driver | driver → AgentLoopWorker | `_add_batch_to_generate()` → `_submit_batch_to_rollout` → `agent_loop_manager.generate_sequences` | 投出 512 个 prompt，`a1` 是其中一个 |
| 步前：生成 | AgentLoopWorker 的协程 | AgentLoopWorker → vLLM server（Ray RPC）→ EngineCore | `AgentLoopBase.run` → <code>LLMServerClient.<wbr>generate</code> → <code>vLLMHttpServer.<wbr>generate</code> | `a1` 起 5 个协程，得到 5 条回答 |
| 步前：入库 | AgentLoopWorker（异步打分时加 RewardLoopWorker） | AgentLoopWorker → TransferQueue 存储单元：token id、推理侧 logprob、mask、reward；标签 `finished` / `failure`、`global_steps` | `tq.async_kv_batch_put`（轨迹）、`tq.async_kv_put`（状态标签） | 写入 `a1_0_0` … `a1_4_0` 五行；5 条都写完，`a1` 的标签才变成 `finished` |
| 1 取样 | driver（`ReplayBuffer`） | driver ↔ TransferQueue 元数据服务：只读标签，拿回 `KVBatchMeta`（键 + 标签） | `replay_buffer.sample` | 512 个组都到终态，拿回 2560 个键 |
| 2 [可选] 共置 RM 打分 | driver 发起（没有独立的 RewardLoopWorker 时） | 读 token id，写 reward | `_compute_reward_colocate` | 跳过：规则奖励，入库时已打好分 |
| 3 均衡 | driver | 通常不碰张量：按标签里的 `seq_len` 给 `KVBatchMeta` 的键重排；只有样本数不是所需倍数时，driver ↔ 存储单元：读一条样本作模板，写入补齐用的 padding 样本 | `_balance_batch` | 2560 个键重排，8 份各 320 个 |
| 4 old_log_prob | hybrid worker | driver → hybrid worker（Ray RPC，只传 `KVBatchMeta`）；worker ↔ 存储单元：读 token id、mask，写 `log_probs`、`entropy`；随后 driver 读回这两列与 `response_mask`，写 `old_log_probs` | `_compute_old_log_prob` → `actor_rollout_wg.compute_log_prob` | 五行各多一列 `old_log_probs` |
| 5 ref | hybrid worker | 同上：worker 写 `log_probs`，driver 读回后写 `ref_log_prob` | `_compute_ref_log_prob` → `compute_ref_log_prob` | 五行各多一列 `ref_log_prob` |
| 7 优势 | driver | driver ↔ 存储单元：读 `rm_scores`、`response_mask` 和几份 logprob，写 `advantages`、`returns` | `_compute_advantage` | reward 1, 0, 1, 0, 0 → 优势 1.095, −0.730, 1.095, −0.730, −0.730 |
| 9 update_actor | hybrid worker | driver → hybrid worker（Ray RPC，只传 `KVBatchMeta`）；worker ← 存储单元：读 token id、mask、`old_log_probs`、`ref_log_prob`、`advantages` | `_update_actor` → `actor_rollout_wg.update_actor` → `train_mini_batch` | 每个 worker 320 条，分 2 个 mini-batch，参数更新 2 次 |
| 步末 | driver | driver → TransferQueue：删掉这一步的全部键 | `tq.kv_clear(batch.keys)` | 这五行和其余 2555 行一起删掉 |

Table: 题目 `a1` 的 5 条回答：从提交到清掉

经过五类进程（driver、AgentLoopWorker、vLLM server / EngineCore、TransferQueue 的元数据服务与存储单元、hybrid worker）、两条链路（Ray RPC 走控制命令与 `KVBatchMeta`，TransferQueue 走张量）。

### 2. 步前：生成与入库

#### 2.1 driver 投出一批 prompt

每个 `step()` 开头，`_add_batch_to_generate()` 从 dataloader 取 512 个 prompt，`_submit_batch_to_rollout(batch)` 在 TransferQueue 给每个 uid 登记 `pending` 标签，再调 `agent_loop_manager.generate_sequences(batch)`。

`AgentLoopManagerTQ`（`trainer/ppo/v1/agent_loop_tq.py`）把这批 prompt 切成 8 块（`prompts.chunk`），分给 8 个 `AgentLoopWorker`（数量是 `rollout.agent.num_workers`），**不等生成结果就返回**。

#### 2.2 一条回答一个协程

`AgentLoopWorker` 收到 `a1`，把它的标签改成 `running`，然后按 `rollout.n` 起 5 个协程，各跑一遍 `AgentLoopBase.run()`。`verl/experimental/agent_loop/` 里，`single_turn_agent_loop.py` 是单轮，`tool_agent_loop.py` 是多轮工具调用。

协程要生成时，通过 `LLMServerClient.generate(request_id, prompt_ids, sampling_params)` 走三步：

1. 向一个 **global load balancer**（Ray actor，默认类 `GlobalRequestLoadBalancer`，在 `workers/rollout/router.py`）要一个 server，拿到的是在飞请求最少的那个；
2. 直接调这个 server 的 `generate`；
3. 结束时归还。

> [!NOTE] 客户端的几个变体
>
> - **多轮**：同一个 `request_id` 之后的轮次粘到同一个 server，好命中前缀缓存（[《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html)）。
> - **自定义路由**：用 `rollout.router_config_path` 指到自己的类。
> - **异步**：`LLMServerManager.get_client(client_cls)` 返回 `FullyAsyncLLMServerClient`，带 abort 后的重试；同步时是 `LLMServerClient`。
> - **训练池兼职 rollout**：`separate_async` 打开 `trainer.v1.separate_async.hybrid_rollout.enable_switch`（默认关）时，训练卡上也有一组 replica，用 `add_servers / remove_servers` 开关（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)）。

#### 2.3 打分、入库

一个协程结束，`_agent_loop_postprocess` 先打分：规则奖励或独立资源池的奖励模型，发给 `RewardLoopWorker` 异步算；奖励模型和训练共用卡时，留给 trainer 的 `_compute_reward_colocate`。然后写一行：

- `tq.async_kv_batch_put` 写轨迹，键是 `a1_0_0`，列有 token、mask、`rollout_log_probs`、`rm_scores` 等，标签里有 `seq_len` 和生成时的权重版本；
- 5 个协程都结束后，`tq.async_kv_put` 把 `a1` 的标签置成 `finished`，有协程报错就是 `failure`。

**生成侧不知道 trainer 在等什么**，它只往存储里放；trainer 也不知道生成侧在跑什么，它只从存储里取。

### 3. 一步的控制流：`_step_once`

`PPOTrainer.fit()` 的循环体调 `self.step()`，后者按 `parameter_sync_step`（sync 模式为 1）调 `_step_once()`。driver 的整个算法流程就是这一个函数，对着上面的表看：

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

然后 `fit()` 里依次是：`_save_checkpoint`（按 `save_freq`）→ `on_step_end()`（sync：`update_weights`）→ `_validate`（按 `test_freq`）→ `_compute_metrics` → `tq.kv_clear(batch.keys)`。

`marked_timer` 的名字就是日志里的 `timing_s/gen`、`timing_s/old_log_prob`、`timing_s/update_actor`、`timing_s/update_weights`。[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)算的三段时间在这里各有一个计时器。`perf/throughput` 是 token 数 / (步时间 × GPU 数)。

下面看其中三处：取样、算 logprob 与优势、更新。

### 4. 取样：等到一批都生成完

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

第 1 阶段的 `sample` 在 sync 模式下等 512 个组全部到终态，然后返回 2560 个键。`timing_s/gen` 量的就是这段等待。

异步用的是**同一份 `sample()`，换一种节律**：sync 模式下，每步开头投一整批，取样等它们全部完成；async 模式下，`on_train_begin` 先多投 `num_warmup_batches` 批，取样够一批就走。被淘汰的组靠 `refill_fn` 补发，它是 trainer 注入的 `_add_prompts_to_generate(n)`，从流式 dataloader 取够 n 个 prompt 再走一遍 2.1 的路。哪些组会被淘汰、阈值怎么定，在[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)。

> [!NOTE] 每次取几个 prompt：gen_batch_size 为什么会被改成 1
>
> 补发要按个数来：淘汰了 3 个组，就补 3 个 prompt。所以在非 sync 模式，或者 sync 下开了 DAPO 过滤 / 失败补发时，`resolve_gen_batch_size` 会把 `data.gen_batch_size` 改成 1。

### 5. 第 4 到 7 阶段：`a1` 的五行逐列填满

![题目 a1 的 5 行在 TransferQueue 里逐列填满：入库时有 token、logprob、reward，第 4、5、7 阶段各多一列](/img/in-post/verl-source-walkthrough-tq-rows.svg)

- **第 4 阶段 `_compute_old_log_prob`**：组方法 `compute_log_prob` 分发给 8 个 worker，每个 worker 取自己 320 条的 token 做一次前向，把 `log_probs` 写回。driver 读回来，截出回答那一段，另存成 `old_log_probs`。`rollout.calculate_log_probs` 打开时（默认），顺便和采样时的 `rollout_log_probs` 比一遍，算出 `training/rollout_probs_diff_*`，这是训推不一致的基线。
- **第 5 阶段 `_compute_ref_log_prob`**：同样的做法，换成参考模型，另存成 `ref_log_prob`。
- **第 7 阶段 `_compute_advantage`**：在 driver 上算。`a1` 的 reward 均值是 $$(1+0+1+0+0)/5 = 0.4$$，标准差（无偏）是 $$\sqrt{(2 \times 0.6^2 + 3 \times 0.4^2)/4} = 0.548$$，所以 1 分的两条优势是 $$0.6/0.548 = 1.095$$，0 分的三条是 $$-0.4/0.548 = -0.730$$。同一条回答的每个 token 用同一个优势。

### 6. 第 9 阶段：更新参数

`_update_actor(batch)` 调组方法 `update_actor`，每个 worker 里是 `train_mini_batch`：

1. 进入 `train_mode()`：开了 offload 就把参数和优化器搬上 GPU。本文的脚本 actor 两个 offload 都关着，不用搬；
2. 320 条分成 2 个 mini-batch，各 160 条，每个调一次 `train_batch`：切 micro-batch、前向反向、更新参数。loss 用到 `old_log_probs`、`advantages` 和 `ref_log_prob`；
3. 退出 `train_mode()`，开了 offload 就搬回 CPU。

返回的是 `actor/*` 指标：pg_loss、clip 比例、grad_norm、entropy。

loss 函数是 `core_algos.py` 的 `compute_policy_loss_*`，按 `actor.policy_loss.loss_mode` 选 vanilla / <span class="inline-tip" data-tip="Group Sequence Policy Optimization，用序列级重要性比做 clip 的 GRPO 变体">GSPO</span> / clip_cov 等，再加 `rollout_correction` 的 IS 权重与 mask（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）。**RL 算法的代码集中在 `verl/trainer/ppo/` 下的几个文件**：优势与 loss 在 `core_algos.py`，IS 权重在 `rollout_corr_helper.py`，score centering 在 `score_centering.py`；系统代码不碰它们。

到这里 `a1` 的 5 条回答用完了，它们改变了 8 张卡上的参数。推理引擎手里还是旧参数。

## 六、一个参数走一圈

跟的是第 0 层的 `q_proj.weight`，形状 [4096, 2560]，fp32 是 41.9 MB。全模型 4.02B 参数，fp32 共 16.1 GB。

### 1. 先选路：三条同步的路

`CheckpointEngineManager.update_weights()`（`verl/checkpoint_engine/base.py`）按 `backend` 分三条：

| 路 | 后端名 | 用在 | 字节怎样到推理引擎 |
|---|---|---|---|
| **naive** | `naive` | 共置（`sync`、`colocate_async`） | `actor_wg.update_weights(mode="naive")`：同卡 CUDA IPC，manager 不做别的 |
| vLLM 原生 | `vllm_ipc`（共置）；`vllm_nccl`、`vllm_sparse_nccl`、`vllm_sharded_rdt`、`vllm_nccl_m2n`（分离） | 两种都有 | `_update_weights_vllm_native()`：训练侧直接驱动 vLLM 自带的 `WeightTransferEngine` |
| 通用流程 | `nccl`、`nixl`、`sharded_nixl`、`mooncake`、`kimi_ckpt_engine`、`delta_sharded` | 分离 | verl 自己的 checkpoint engine，两侧各一个，七步 |

Table: 权重同步的三条路，本文走第一条

### 2. 十二步

| # | 在哪个进程 | 函数 | 做什么 |
|---|---|---|---|
| 1 | hybrid worker（8 个 Ray actor 之一） | <code>TrainingWorker.<wbr>train_batch</code> → `engine.optimizer_step` | Adam 更新本 rank 持有的 fp32 参数（默认 `model_dtype: fp32`）；前向计算用 bf16 |
| 2 | driver（单控制器） | <code>PPOTrainerSync.<wbr>on_step_end</code> → <code>CheckpointEngineManager.<wbr>update_weights</code> | `backend == "naive"` → 直接调 `actor_wg.update_weights(mode="naive")` |
| 3 | driver → 8 个 hybrid worker | `RayWorkerGroup` 的 `update_weights`（`@register(ONE_TO_ALL)`） | 同一调用广播给全组，每个 worker 并行执行 4–9 |
| 4 | hybrid worker | <code>ActorRolloutRefWorker.<wbr>update_weights</code> | `set_expandable_segments(False)`; `empty_cache()` |
| 5 | hybrid worker → vLLM server | `rollout.resume(tags=["weights"])` → <code>vLLMHttpServer.<wbr>wake_up</code> → `engine.wake_up(["weights"])` | CuMemAllocator 把权重区域挂回（空的）；KV 池另归 `ExtensibleKVCache`，等 #9 |
| 6 | hybrid worker | <code>FSDPEngine.<wbr>get_per_tensor_param</code> → `module.state_dict()` → `convert_weight_keys` → `param.full_tensor()` | 分片名 → HF 名；每 rank [512, 2560]，8 卡 all-gather 成 [4096, 2560]（32 头 × 128，隐藏维 2560）。这是个懒生成器：取一个参数，才聚合一个参数 |
| 7 | hybrid worker → vLLM server | <code>ServerAdapter.<wbr>update_weights</code>（`vllm_rollout.py`）→ <code>BucketedWeightSender.<wbr>async_send_weights</code> → `server.clear_kv_cache` ; <code>server.<wbr>set_global_steps(t)</code> | 完整张量拷进 bucket（`update_weights_bucket_megabytes`，默认 2048 MB，上面的脚本设成 4096）；满了 → ZMQ 发 IPC handle + meta；发完清 prefix / mm / encoder cache，版本号推进到 t |
| 8 | vLLM worker（同一张卡的另一进程） | <code>vLLMColocateWorkerExtension.<wbr>update_weights_from_ipc</code> → `start_reload` → `BucketedWeightReceiver` → `rebuild_ipc` → `model.load_weights` → `finish_reload` | 和 #7 同时跑（#7 先非阻塞地发起这次 `collective_rpc`）：`start_reload` 把活的参数张量看回 checkpoint 布局；打开 handle，按 meta 切出 q_proj，Qwen3 的 `hf_to_vllm_mapper` 把它写进 qkv_proj 里 q 那一段（输出维；TP=2 取自己的一半）；最后一个桶写完，`finish_reload` 收尾 |
| 9 | hybrid worker → vLLM server | `actor.engine.to("cpu")`（只在开了 `param_offload` 时） ; `torch.distributed.barrier` ; `rollout.resume(tags=["kv_cache"])` → `wake_up` + `reset_prefix_cache` ; `set_expandable_segments(True)` | 训练器参数让出；等全部 rank 都让出（少了这一步，别的卡上可能 OOM）；KV 池挂回 |
| 10 | driver | 下一步 `step()` → `_add_batch_to_generate()`（agent loop 提交 `train_batch_size` 个 prompt）→ `_step_once` → `replay_buffer.sample` | 等这批 prompt 的组都到终态 |
| 11 | AgentLoopWorker（CPU Ray actor） | `AgentLoopBase.run` → <code>LLMServerClient.<wbr>generate</code> → Ray RPC（`server.generate.remote`）→ <code>vLLMHttpServer.<wbr>generate</code> | 请求进 vLLM |
| 12 | vLLM EngineCore | scheduler → <code>model_runner.<wbr>execute_model</code> → CUDA graph（地址没变，不重捕获） | decode 一步，qkv_proj 的 GEMM 用的就是 #8 写进去的字节 → 一个 token |

Table: `q_proj.weight` 的十二步：从 update_actor 到下一个 token

经过四类进程（driver、hybrid worker、vLLM server / EngineCore、AgentLoopWorker）、三条链路（Ray RPC、NVLink all-gather、CUDA IPC + ZMQ）。#10–#11 就是下一步样本那一程的开头，两程首尾相接成一圈。

其中 #6 到 #8 是字节真正移动的地方：

![q_proj.weight 的形状怎样变：8 片 512 行聚合成完整张量，进 bucket，再由 vLLM 的两个 TP worker 各取一半写进 qkv_proj](/img/in-post/verl-source-walkthrough-qproj-journey.svg)

- **每张卡都要聚合一份完整的张量**，因为每张卡上的 vLLM 进程只能打开同卡进程的 IPC 句柄。
- **bucket 限住了峰值显存**：完整张量一个接一个拷进 4096 MB 的桶，满了就发，发完复用。全模型 16.1 GB，分 4 桶左右。
- **`q_proj` 变成了 `qkv_proj` 的一段**：vLLM 把 q、k、v 三个矩阵拼成一个，按输出维切 TP。改名和定位由 `Qwen3Model.hf_to_vllm_mapper` 做。

> [!NOTE] 训练时这 41.9 MB 存在哪几张卡上
>
> 默认的 `strategy: fsdp` 用的是 FSDP1。它把一整层的参数拉平成一个长向量，再均分给 8 个 rank。Qwen3-4B 一层约 1.009 亿个参数，每个 rank 拿 1262 万个；`q_proj` 有 1049 万个参数，排在最前面，所以训练时它**整个在 rank 0 上**。#6 的 `module.state_dict()` 先把这一层聚合、还原成一个个参数，再按第 0 维切成 8 份交出来，图里的 [512, 2560] 是这时才有的。
>
> 设成 `fsdp2`，每个参数各自按第 0 维切开存（`Shard(0)` 的 DTensor），训练时每个 rank 上就是 [512, 2560]，`state_dict()` 只收集引用，不多做一次聚合。

### 3. 两处不能省的先后

- **挂回 KV 池之前，要等全部 rank 过 `barrier`**（#9）。各 rank 先后不一，如果先到的那个把 KV 池挂回去，而别的卡上的训练器还没让出显存，那张卡就会 OOM。
- **先 `set_global_steps`，再放行请求**。版本号一路从 `update_weights(global_steps)` 带到 server；agent loop 从 server 的响应里拿到它，写进 TransferQueue 的标签，trainer 的 `_compute_metrics` 用它算 staleness（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）。

### 4. 睡与醒的调用链

第 1 阶段取样结束，推理引擎要让出显存；#5 和 #9 又分两次把它叫醒：

```text title="sleep / wake 的调用链"
PPOTrainerSync.on_sample_end → CheckpointEngineManager.sleep_replicas()
  → 每个 replica.sleep()（先等在飞请求排空）→ server_handle.sleep.remote() → vLLMHttpServer.sleep()
      → rollout_mode == HYBRID → _sleep_hybrid() → engine.sleep(level=2)（LoRA / MTP / NPU 时 level=1）→ engine.reset_encoder_cache()

PPOTrainerSync.on_step_end → CheckpointEngineManager.update_weights(global_steps)
  → backend == "naive" → actor_wg.update_weights(global_steps, mode="naive")（ONE_TO_ALL，8 个 worker 并行）
      → ActorRolloutRefWorker.update_weights → 上表 #4–#9
          其中 rollout.resume(tags) → server_handle.wake_up.remote(tags) → engine.wake_up(tags)；含 kv_cache 时最后 reset_prefix_cache
```

`_get_wake_up_tags` 默认是 `["kv_cache", "weights"]`，`update_weights` 分两次各传一个；`clear_kv_cache` 顺带清 mm / encoder cache。`engine.sleep(level=2)` 往下，权重怎样丢弃、KV 池怎样只放物理页，在[《共置》的 sleep mode 一章](/colocated-trainer-and-rollout-engine-memory-handoff.html#三推理引擎的让渡vllm-的-sleep-mode)。

### 5. 换成分离形态，哪几步不同

推理引擎在别的卡上，CUDA IPC 就用不了。#2 改走通用流程，manager 依次做七步：

1. 临时组一个 `RayWorkerGroup`，包住所有 replica 的 workers；
2. `abort_replicas()`：中断在飞请求（部分 rollout）；
3. `release_kv_cache_replicas()`：释放推理侧的 KV 显存，权重留在原处（vLLM 的做法是先 `sleep`，再只 `wake_up(["weights"])`）；
4. `build_process_group(rollout)`：两侧 `prepare` 交出元数据 → 引擎类的 `build_topology` 分配 rank → 两侧 `init_process_group`；
5. `actor_wg.update_weights(mode=backend)` ∥ `rollout.update_weights()`：训练侧 `send_weights`、推理侧 `receive_weights` 同时跑；
6. `execute_checkpoint_engine("finalize")`：两侧收尾，按配置销毁临时进程组；
7. `resume_kv_cache_replicas()`、`resume_generation_replicas()`：挂回 KV、续接请求。

- **变的只有 #6–#7**：张量不进同卡的 bucket，改由 `send_weights` 发出去。推理侧的 `CheckpointEngineWorker.update_weights()` 用 `receive_weights()` 收成张量流，再交给 `rollout.update_weights(流)`，**最后一跳仍是 #7–#8 的 IPC**。
- **中途失败不能放行**：第 5 步开始前 manager 置上 `_weights_dirty`，两侧都完成才清掉。同步断在半路，推理侧可能新旧权重混在一起，这时 `resume_generation_replicas()` 直接抛错，要重新同步一次才放行。

[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)讲过的几种做法，对应的类是：

| 做法 | verl 的类 | 发送侧拿什么 | 要点 |
|---|---|---|---|
| 广播 | `NCCLCheckpointEngine` | `get_per_tensor_param()` 的完整张量 | `split_weight_chunks` 切大张量，双缓冲 `send_buf / recv_buf`，`BroadcastOperation` 在异步线程里发；元数据走 ZMQ。发送方是 actor rank 0 加同节点的 actor（`multi_sender`，默认开，同节点的只做中继）；接收侧 `merge_weight_chunks` 按 `TensorMeta.chunk_offset` 拼回 |
| 环 | `NIXLCheckpointEngine`、`MooncakeCheckpointEngine` | 同上 | 注册显存 + RDMA 单边读，下游从上游拉取；成员表可动态改 |
| 分片直写 | `ShardedNixlCheckpointEngine` | 整个 `actor.engine`，用 `get_per_tensor_param_shard` 导出本 rank 的分片 | 训练侧没有 all-gather；推理侧用 `get_weight_ownership()` 报上 TP / PP / EP rank 和常驻专家，发送方只写它要的部分，布局算一次就缓存 |
| 稀疏增量 | `DeltaShardedCheckpointEngine`（`delta_checkpoint_engine.py` + `delta_sync/`） | 整个 `actor.engine`：首次全量，之后 `get_per_tensor_param_delta_shard` | 稀疏 gather → bucket → 广播；接收侧 `delta_loader.apply_delta` 原地覆盖，只支持 SGLang。vLLM 的增量同步用 `vllm_sparse_nccl` |

Table: 《权重同步》里的几种做法，是 verl 的哪个类

vLLM 原生的几个后端也把整个 `actor.engine` 交出去，由引擎自己决定导出全量还是分片；它们不经过 `CheckpointEngineWorker`，前后同样要腾出、挂回 KV，分离时还要中断和恢复请求。

## 七、同一圈上，slime 与 AReaL 哪几段不同

这一圈在三个框架里都有：都要起训练器与推理引擎，都要同步权重，都要有一条样本通路。下面先看 slime 的一步怎么写，再逐段对照。

### 1. slime：不做抽象

slime v0.4.0（智谱，GLM 系列的 RL 框架）的 `train.py` 只有 133 行，主循环可以整段读（略去 critic、保存、评估和 `--release-train` 的分支）：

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

和 `_step_once` 对着看，它没有 `@register` 分发，也没有按键取张量：driver 顺序调几个 Ray actor 的方法，样本以一个对象引用 `rollout_data_ref` 交给训练器。

slime 的判断是**这类系统里少一层抽象更好**：Megatron 与 SGLang 的新特性（新的并行、kernel、量化）靠参数透传直接能用，排障时调用栈短，每一步都能对到两个上游的文档。代价是绑定，三处：

1. 换 FSDP 或 vLLM 要重写；
2. 异步的形态由用户的 rollout 函数决定，框架不提供 staleness 的统一控制；
3. 多后端组合（FSDP 训练 + SGLang 推理）不存在。

只用 Megatron + SGLang、模型是自家的团队，这样取舍是合理的。verl 的抽象层服务的是「任意组合」，代价是每层抽象都要跟着上游演进。

### 2. 逐段对照

| 这一圈的哪一段 | verl | slime | AReaL |
|---|---|---|---|
| 默认形态 | `sync`（共置同步）；异步是 `trainer_mode` 的两个选项 | 共置同步；同一个 `train.py`，把 `--rollout-function-path` 换成 `fully_async_rollout` 就是流式 | 异步分离；`max_head_offpolicyness=0` 时退化为同步（文档说「用于调试，通常慢 2 倍」） |
| 控制器 | 单控制器 + `@register` 分发 | driver 顺序调几个 Ray actor 的方法；rollout manager 是一个 Ray actor | rollout controller 与训练引擎各管一头 |
| 训练后端 | FSDP / Megatron / VeOmni / TorchTitan / Automodel，`BaseEngine` 抽象 | 只有 Megatron，参数原样透传（`--tensor-model-parallel-size` 就是 Megatron 的） | FSDP2 / Megatron / Archon（自研 MoE 引擎） |
| 推理后端 | vLLM / SGLang / TRT-LLM，`RolloutReplica` + `AsyncServerBase` 抽象 | 只有 SGLang，参数加 `--sglang-` 前缀透传（`--sglang-mem-fraction-static`） | `InferenceEngine` 抽象；interruptible generation 是它的一等能力 |
| 生成与 agent | `AgentLoopBase` 协程 + tool schema + uni-agent 网关；abort / resume 由 checkpoint manager 发起 | 自定义 generate 函数（`--custom-generate-function-path`），agent 逻辑就是一个 Python 函数；`slime.agent` 另带沙箱和 OpenAI / Anthropic 协议的适配器 | `RolloutWorkflow.arun_episode` 协程 → `InferenceEngine.agenerate` |
| 样本通路与 staleness | TransferQueue；消费端控制：取样时 drop / wait，淘汰矩阵 | 经 rollout manager；staleness 控制在用户的 rollout 函数里 | 准入端控制：请求开始前检查已放行的样本总数，到了由当前版本算出的上限就阻塞 |
| 算法修正 | `rollout_correction`（IS / <span class="inline-tip" data-tip="rejection sampling，比值越界的样本直接丢掉">RS</span>），可选 | 由用户的函数决定 | decoupled PPO（`use_decoupled_loss` + `recompute_logprob`），三份 logprob；代码默认关，官方的 GRPO 示例配置都打开 |
| 权重同步 | checkpoint engine：`naive`、六种通用后端、五种 vLLM 原生后端；`update_weights` 是 trainer 钩子 | 共置：`update_weights_from_tensor`（CUDA IPC）<br/>分离：`update_weights_from_distributed`（NCCL 广播）<br/>磁盘：全量或只写变化的部分（`--update-weight-mode delta`） | `WeightUpdateMeta`（xccl、disk 或 awex），训练引擎每步 `update_weights(meta)`，推理引擎按版本接收；版本对齐是 API 的一部分 |
| 模型接入 | 每个模型家族一张 Megatron-Bridge 映射表 + 引擎适配 | 自己写 Megatron ↔ HF 的权重转换（`hf_to_megatron` / `megatron_to_hf`），只需这一层 | 有自己的转换层 |

Table: 同一圈上三个框架逐段对照

OpenRLHF 也是 Ray + vLLM：actor / critic / ref / RM 各一组 Ray actor，vLLM 引擎独立，用 NCCL 广播同步权重。角色划分和权重广播这条路与 verl 相同，没有的是单控制器的分发抽象、共置的显存切换、异步的样本通路。

### 3. AReaL：异步是主线

AReaL（蚂蚁，论文 Fu 等 2025）的分歧在**哪个形态是默认**。它认为一旦接受异步，系统与算法必须一起设计，推理链是这样的：

1. 生成可以被中断再续接，一条序列就可能由几个版本的权重生成；
2. 于是 $$\pi_{behave}$$ 是分段的，loss 必须把 behave 与 prox 分开；
3. 于是训练引擎每步都要能算 $$\pi_{prox}$$；
4. 准入控制让缓冲里的 staleness 有上界，不必事后淘汰，也就没有长度偏置，不需要 wait 策略。

这条链在 verl 里也走得通：`separate_async` + `bypass_mode=false` + `wait` 近似它，但要用户自己把选项配对。AReaL 的示例配置直接给出配好的一组（准入上限 2–4，decoupled loss 打开），同步反而是特例。代价是在共置、同步、严格 on-policy 的场景上，它没有 verl 顺手，用户群也小得多。准入控制和取样淘汰的数值对比，在[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)。

### 4. 哪些是必然、哪些是取舍

**三家都有、写法趋同**的段落，是这类系统的必然：

- 推理引擎以服务形态存在，通过 sleep / release 让渡显存，通过 IPC / NCCL / RDMA 接收权重，按版本号标记样本；
- 训练器导出 HF 命名的张量流（verl 的 Megatron 后端经 Megatron-Bridge，slime 与 AReaL 有自己的转换层）；
- 样本经一个缓冲 / 队列解耦生产与消费，GRPO 以组为单位；
- agent 逻辑是用户的一个函数 / 协程，框架只要一条轨迹。

**三家不同**的段落是取舍：

- 抽象层的厚度：verl 厚，slime 薄；
- 默认形态：verl 同步，AReaL 异步；
- staleness 的控制点：消费端，还是准入端；
- 算法修正放在哪：可选项，还是示例配置里默认打开；
- 后端组合的自由度：任意，还是绑定。

选框架就是选这几个取舍，不是选「哪个更快」。

## 八、本文小结

- **一条命令定下一切**：GRPO 没有 critic；打开 `use_kl_loss` 就要参考模型；`sync` + `hybrid_engine` 就是共置；512 × 5 = 2560 条，每个 worker 320 条，一步更新 2 次。
- **每张卡两个进程**：hybrid worker 装着训练器、参考模型和推理引擎的句柄；推理权重和 KV 池在同卡的 vLLM worker 进程里。每 2 张卡共用一个 server 和一个 EngineCore。
- **一次组方法调用 = 切、发、收**：`@register` 只挂属性，`_bind_worker_method` 生成组方法；传的是键，张量由 worker 自己从 TransferQueue 取。
- **样本那一程**：agent loop 协程生成 → 入库 → `sample()` 拿回 2560 个键 → 按长度均衡 → worker 算 logprob、driver 改名 → driver 算优势 → `update_actor` → `kv_clear`。
- **权重那一程**：8 片聚合成完整张量 → 进 bucket → 同卡 CUDA IPC → vLLM 每个 TP worker 取自己的一半，写进 `qkv_proj`。全部 rank 过 `barrier` 之后才挂回 KV 池。
- **三家的差别**：slime 少一层抽象，只绑 Megatron + SGLang；AReaL 把异步当主线，在准入端控制 staleness；服务化推理引擎、HF 命名的张量流、样本缓冲、agent 函数这四段三家趋同。

| 模块 | 路径 |
|---|---|
| 入口 | verl/trainer/main_ppo.py（TaskRunnerV1）· verl/trainer/config/ppo_trainer.yaml |
| trainer | verl/trainer/ppo/v1/trainer_base.py（PPOTrainer）· trainer_sync.py · trainer_colocate_async.py · trainer_separate_async.py · replay_buffer.py · agent_loop_tq.py |
| 单控制器 | verl/single_controller/base/decorator.py（@register, Dispatch）· worker.py（Worker）· worker_group.py（WorkerGroup, _bind_worker_method）· ray/base.py（RayResourcePool, RayWorkerGroup, create_colocated_worker_cls） |
| worker | verl/workers/engine_workers.py（TrainingWorker, ActorRolloutRefWorker）· verl/workers/engine/{base,fsdp,megatron,veomni}/ |
| rollout | verl/workers/rollout/replica.py · llm_server.py · router.py · vllm_rollout/{vllm_async_server,vllm_rollout,utils,bucketed_weight_transfer}.py · sglang_rollout/ |
| 权重同步 | verl/checkpoint_engine/base.py · {nccl,nixl,sharded_nixl,mooncake,kimi,delta}_checkpoint_engine.py · vllm_weight_transfer.py · docs/advance/{delta_weight_sync,sharded_nixl_weight_sync}.md |
| 算法 | verl/trainer/ppo/{core_algos,rollout_corr_helper,score_centering}.py · verl/trainer/config/algorithm/rollout_correction.yaml · docs/algo/rollout_corr.md |
| agent | verl/experimental/agent_loop/ · verl/tools/base_tool.py · verl/utils/tokenizer/continuous_token_wiring.py |
| reward | verl/workers/reward_manager/ · docs/advance/reward_loop.rst |
| 异步与确定性 | docs/advance/{v1_async_trainer,determinism}.md · verl-recipe 仓库的 fully_async_policy/ 与 one_step_off_policy/（提交 fa64d1c），说明在 docs/advance/{fully_async,one_step_off,dynamic_schedule}.md |

Table: verl 源码索引

**落地顺序**：

1. 在 8 卡上跑 `run_qwen3_4b_fsdp.sh`（`trainer.logger` 默认就有 `console`），把一步日志里的 `timing_s/*` 逐项对到第五章的 `_step_once`。
2. 开 Ray dashboard 看 actor 列表，数一数有几类进程、各在哪张卡上，和第三章的进程图对一遍。
3. 在 `ActorRolloutRefWorker.update_weights` 的每个 `log_gpu_memory_usage` 处把时间戳也打出来，得到你这个配置下 #4–#9 各自的秒数。
4. 换成自己的模型和配置，先填一遍第二章那张「这份配置决定了什么」的表，再启动。

## 九、自测

1. `@register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))` 挂在 worker 方法上做了什么？谁把它变成「组方法」？

   <details markdown="1"><summary>答案</summary>

   只给函数挂一个属性（分发模式、是否阻塞）；`RayWorkerGroup._bind_worker_method` 在 driver 侧遍历 worker 类，对带属性的方法生成「切分参数 → 发给各 worker → 收集结果」的组方法绑到 worker group 上——driver 调一次，所有 worker 各执行一份。

   </details>

2. 共置在代码里是怎么实现的？训练器与推理引擎在一张卡上怎么共存？

   <details markdown="1"><summary>答案</summary>

   同一张卡上有两个进程：hybrid worker 进程里是训练器、ref 和一个 `ServerAdapter` 句柄，推理权重和 KV 池在 vLLM 的 worker 进程里，两边靠 sleep / wake 与 offload 轮流用显存。`LLMServerManager` 用 `init_hybrid` 查到 hybrid worker 在哪两张卡，就在那两张卡上起 server。`create_colocated_worker_cls` 管的是另一件事：把同一资源池里训练侧的多个 worker 类（如 `ActorRolloutRefWorker` 与 critic）合成一个进程，`spawn` 再拆成多个句柄；GRPO 没有 critic，用不上。`ActorRolloutRefWorker` 三层（角色 / `TrainingWorker` / `BaseEngine`）里 RL 侧只调引擎的六七个方法。

   </details>

3. verl 的 rollout 为什么做成 `RolloutReplica` + 常驻的推理服务？与直接在 worker 里调 `LLM.generate` 比多了什么、换回什么？

   <details markdown="1"><summary>答案</summary>

   一个 replica 等价一条 `vllm serve`，`vLLMHttpServer` 是包着 `AsyncLLM` 的 Ray actor，`LLMServerClient` 做最空实例 + 粘性路由；多了一层进程和一次 Ray actor 调用（主路径不走 HTTP，OpenAI 兼容接口留给外部 harness），换回 agent loop 不经过控制器直接请求、异步形态下 rollout 与训练解耦、server 模式绕开控制器的同步点。

   </details>

4. 通用 checkpoint engine（既不是 naive、也不是 vLLM 原生）的七步是什么？四种引擎形状各适合什么？

   <details markdown="1"><summary>答案</summary>

   把所有 replica 的 worker 包成一个组 → abort 在飞请求 → 释放 KV → 建临时进程组 → send ∥ receive → finalize → 挂回 KV 并恢复请求；NCCL 双缓冲广播适合固定集群；NIXL / Mooncake 环适合弹性、异构、跨机的分离形态；sharded_nixl 适合推理侧按专家切分的大 MoE（训练侧不用 all-gather）；delta 稀疏 gather 适合每步只有少量参数变化的增量同步。

   </details>

5. slime 与 AReaL 各做了什么取舍？三家必然趋同的四段是什么？

   <details markdown="1"><summary>答案</summary>

   slime：少一层抽象——只支持 Megatron + SGLang，参数直接透传，代码薄；AReaL：异步是主线——准入端控制 staleness（`max_head_offpolicyness`），示例配置里打开 decoupled PPO。趋同：推理引擎服务化、HF 张量流做训推之间的中间表示、replay buffer 作为同步 / 异步的解耦点、agent 以函数 / loop 接口接入。

   </details>

6. 题目 `a1` 的 5 条回答 reward 是 1、1、1、1、0。优势各是多少？为什么这一步在 driver 上算，而不在 worker 上算？

   <details markdown="1"><summary>答案</summary>

   均值 0.8，无偏标准差 $$\sqrt{(4 \times 0.2^2 + 0.8^2)/4} = 0.447$$；四条 1 分的是 $$0.2/0.447 = 0.447$$，0 分的是 $$-0.8/0.447 = -1.789$$。`_balance_batch` 按长度重排之后，这 5 条多半落在不同的 worker 上，单个 worker 凑不齐一组。

   </details>

7. 换成 16 张卡、`rollout.n = 8`，其余不变。每个 worker 分到多少条？一个 mini-batch 在每个 worker 上多少条？有几个推理实例？

   <details markdown="1"><summary>答案</summary>

   512 × 8 = 4096 条，每个 worker 256 条；mini-batch 是 256 × 8 = 2048 条，每个 worker 128 条，一步仍更新 2 次；16 / 2 = 8 个实例。

   </details>

[^q0]: **样本一程**：AgentLoopWorker 的协程向 vLLM server 发 `generate`，轨迹结束后写进 TransferQueue 的存储单元 → driver 的 `ReplayBuffer.sample()` 只查元数据服务、拿回 `KVBatchMeta`（键与标签）→ 组方法把 `KVBatchMeta` 经 Ray RPC 分发给 hybrid worker，worker 经 `tqbridge` 按键取张量、写回 `log_probs`，driver 读回改名成 `old_log_probs` / `ref_log_prob` → driver 的 `_compute_advantage` 读 `rm_scores`、`response_mask` 和几份 logprob，写回 `advantages` → `update_actor` 里 worker 按键取齐各列做训练 → 步末 `kv_clear`。链路两条：Ray RPC 走控制命令与 `KVBatchMeta`，TransferQueue 走张量。**权重一程**十二步：`train_batch` 更新本 rank 的分片 → `on_step_end` → `CheckpointEngineManager.update_weights`（naive 后端）→ `ActorRolloutRefWorker.update_weights` → 推理引擎 `wake_up(["weights"])`（只挂权重区）→ `get_per_tensor_param`（FSDP / Megatron 逐参数 all-gather 成 HF 名字与形状的张量流）→ `BucketedWeightSender`（桶默认 2048 MB，CUDA IPC 句柄 + ZMQ 元数据）→ 同卡 vLLM 进程里的 `vLLMColocateWorkerExtension.update_weights_from_ipc`（`start_reload` 后打开句柄、取自己的 TP 分片、`load_weights`，最后 `finish_reload`）→ 全部 rank 过 barrier 后 `wake_up(["kv_cache"])` → `reset_prefix_cache` → 恢复调度 → 下一步 `generate` 的第一个 token。**进程**四类：driver（单控制器）、hybrid worker 进程（训练器、ref 和推理引擎的句柄）、同卡的 vLLM 进程（`RolloutReplica` + `vLLMHttpServer` 包 `AsyncLLM`）、发请求的 AgentLoopWorker。**链路**三条：Ray RPC、rank 间 all-gather（NCCL，走 NVLink）、跨进程 CUDA IPC + ZMQ（共置）；分离形态的后端把最后一条换成 NCCL 双缓冲广播 / NIXL、Mooncake 环 / sharded_nixl 分片直写 / delta 稀疏 gather，或由训练侧直接驱动 vLLM 原生的传输接口。详见[第五章](#五一条样本走一圈)、[第六章](#六一个参数走一圈)。
[^q1]: slime 在抽象层上不同：训练只绑 Megatron、推理只绑 SGLang，参数透传；没有 `@register` 分发，driver 顺序调几个 Ray actor 的方法，样本经 rollout manager（一个 Ray actor）；权重同步直接用 SGLang 的 `update_weights_from_tensor`（共置，CUDA IPC）/ `update_weights_from_distributed`（分离，NCCL 广播）；异步形态由用户的 rollout 函数决定。AReaL 在默认形态与控制点上不同：默认异步分离；staleness 在准入端控制（rollout controller 限制已放行的样本总数，上限随训练版本增加），verl 在消费端（replay buffer 取样时 drop / wait）；interruptible generation 是引擎的一等能力；`WeightUpdateMeta` 让版本对齐成为 API 的一部分；decoupled PPO 代码默认关、官方示例配置里打开。三家趋同的段落（服务化推理引擎、HF 命名的张量流、样本缓冲、agent 函数）是必然。详见[第七章](#七同一圈上slime-与-areal-哪几段不同)。
