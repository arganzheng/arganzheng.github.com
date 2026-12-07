---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（00）：Ray 的进程与资源——从 Actor 到 Placement Group"
subtitle: "Ray for AI Infrastructure: Actors, Placement Groups and KubeRay"
tags: [RL, Ray, vLLM, Kubernetes, AI-Infra]
catalog: true
date: 2026-08-25 23:00:00
---

## 一、总览

先按调度对象划分集群平台、Ray 和计算框架的职责。再从编程模型追到运行时：谁提交调用、对象放在哪、Worker 放到哪台节点、出错后能恢复什么。最后看 Core 上的库和集群部署。

一个 Python 程序要在 CPU 上准备样本，让几份常驻 GPU 模型处理样本，再按结果决定下一批工作派给谁。容器平台能把进程启动起来，但不知道哪个函数依赖哪个结果，也不会替程序把下一次调用送到已经加载好模型的进程。Ray Core 解决的是这段运行时的问题：在多台机器上提交函数和方法调用，按资源与依赖分派，把结果交给后续计算。

> **哪类程序值得引入 Ray，哪类直接用已有的训练或作业工具就够？[^q0] Ray 怎样执行函数、维护状态并传递结果？[^q1] 为什么逐个启动两个 Actor 与先预留两张卡再启动，不是同一件事？[^q2] 在 Kubernetes 上，多一个推理副本为什么有时需要多一个 Pod，甚至多一个节点？[^q3]**

Ray 源码以 [ray-2.55.0](https://github.com/ray-project/ray/tree/ray-2.55.0) 为准，KubeRay API 以 [v1.7.0](https://github.com/ray-project/kuberay/tree/v1.7.0) 为准。vLLM 与 verl 只用来对照它们怎样使用这些接口。

| 章 | 主题 | 用在哪里 |
|---|---|---|
| 二 | Ray 的定位与选型 | 分清集群平台、Ray Core、Ray 上层库与外部框架各管什么；判断需要调度的是整个作业，还是程序里的调用 |
| 三 | 编程模型 | Driver、Task、Actor 与 ObjectRef；一个示例程序的运行视图；按完成顺序处理结果 |
| 四 | 架构与对象 | 每台节点上有哪些进程；对象的字节放在哪、谁负责回收 |
| 五 | 资源调度 | Ray 与 Kubernetes 的两级调度；单个调用怎样选节点；整组预留；对照 vLLM 和 verl |
| 六 | 故障恢复 | 区分重试、重建 Actor、重建对象与恢复应用状态 |
| 七 | 生态与部署 | 启动多节点集群；KubeRay 对象；推理副本从 Serve 到节点扩容的链路 |
| 八、九 | 本文小结、自测 | — |

Table: 本文的章节安排

## 二、Ray 的定位与选型

Ray Core 是通用的分布式计算运行时。它接的是 Python 层的调用：可以把一次无须常驻状态的函数派到另一个进程，也可以把多次调用送到同一个有状态进程。上一批陆续返回后，程序可以再提交不同数量、不同资源要求的工作；不必在启动时就列出整张任务图。调用要有足够的计算量来摊掉调度和序列化成本；把每个短函数都改成远程调用，通常只会让程序更慢、更难排查。

### 1. Ray 在 AI 软件栈里的位置

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Ray 的分层架构：上层库与外部框架并列在 Ray Core 之上
flowchart TB
    subgraph TOP["Ray Core 之上：两块并列"]
        direction LR
        LIBS["<b>Ray 上层库（Ray 自带）</b><br/>• Ray Data：批数据处理<br/>• Ray Train：分布式训练编排<br/>• Ray Tune：试验与超参搜索<br/>• Ray Serve：在线服务<br/>• RLlib：强化学习算法"]
        ENGINES["<b>外部框架与引擎</b><br/>• PyTorch：模型计算与 collective<br/>• vLLM：推理与请求批处理<br/>• verl、OpenRLHF：RL 训练流程"]
        LIBS <-. "可以组合：<br/>Serve 部署 vLLM<br/>Train 启动 PyTorch" .-> ENGINES
    end
    subgraph MID["分布式运行时"]
        direction TB
        CORE["<b>Ray Core</b><br/>• Task、Actor、ObjectRef<br/>• 在 Ray 节点上放置调用、传递对象"]
    end
    subgraph BOTTOM["集群与资源"]
        direction TB
        CLUSTER["<b>Kubernetes、Slurm</b><br/>• 管节点、配额<br/>• 决定 Pod 或作业落在哪台机器"]
    end
    TOP -- "调用 Task、Actor 接口" --> MID
    MID -- "运行在集群分配的机器上" --> BOTTOM
```

**说明**：

- 最上层的两块是并列的，都直接建在 Ray Core 之上，区别只在来源：左边是 Ray 项目自带的库，右边是 Ray 之外的框架。
- 外部框架用 Ray 有两种方式：
  1. **直接用 Core**：verl 和 [OpenRLHF v0.11.0 的训练入口](https://github.com/OpenRLHF/OpenRLHF/blob/v0.11.0/openrlhf/cli/train_ppo_ray.py)用 Actor 组织训练、生成、打分等角色；vLLM 的 Ray 后端用 Ray 在多台节点上放置 rank。这条路不经过任何上层库，所以用 verl 并不需要 RLlib。
  2. **由上层库承载**：Ray Serve 用 `ray.serve.llm` 把 vLLM 部署成在线服务，Serve 管副本数和请求路由，vLLM 管推理；Ray Data 用 `ray.data.llm` 调 vLLM 做离线批量推理；Ray Train 的 `TorchTrainer` 启动一组 Worker 并建好 PyTorch 进程组。这时是上层库调用外部框架，外部框架本身不依赖上层库。
- 外部框架各自的职责不交给 Ray：PyTorch 的进程组负责 collective，vLLM 的 Scheduler 决定一轮推理处理哪些请求。图中的外部框架也不是都离不开 Ray，单机 vLLM、`torchrun` 启动的 PyTorch 训练都不需要它。
- Anyscale 是托管 Ray 的平台，不是另一套 Actor 编程接口。

### 2. 什么时候引入 Ray

| 负载 | 先考虑 | 什么时候再引入 Ray |
|---|---|---|
| 固定数量的 rank 跑同一份 PyTorch 训练代码 | `torchrun` 启动进程组；需要排队时用 Kubernetes 或 Slurm | 训练只是流程的一段，还要在线派发生成、打分等不同角色，且要复用常驻模型 |
| 一批可独立启动、结束的容器作业 | Kubernetes Job；队列和配额交给 Kueue，或在 HPC（High-Performance Computing，高性能计算）集群用 Slurm | 要在一次作业内反复派发函数、传递结果和复用 Actor。Ray 可以跑在作业里面，不替代集群队列 |
| 数据仓库的批量抽取、转换和加载 | Spark；已有 Python 数组、表或任务图，先评估 Dask | 流水线要直接衔接 CPU／GPU 模型和常驻推理进程时，比较 Ray Core 或 Ray Data |
| Web 请求之后发邮件、生成报表等后台任务 | Celery 等消息队列式任务系统 | 主要开销来自跨节点的计算依赖、数据移动和有状态 Worker，而不是消息投递 |

Table: 按调度对象选工具，不按是否用了 GPU 选

## 三、编程模型

### 1. Driver、Task、Actor 与 ObjectRef

一个 Ray 程序里有四种角色。下一节的示例程序里每种都会出现：

| 角色 | 代码里怎么出现 | 在哪个进程运行 | 什么时候结束 |
|---|---|---|---|
| Driver | 你执行 `python main.py`，脚本里调用 `ray.init()` | 你启动的这个进程本身 | 脚本退出 |
| Task | 用 `@ray.remote` 修饰一个**函数**；`f.remote(...)` 每调用一次就是一个 Task | Ray 从池里借出的一个空闲 Worker 进程 | 函数返回；Worker 回到池里，接下一个 Task |
| Actor | 用 `@ray.remote` 修饰一个**类**；`C.remote(...)` 创建一个 Actor | Ray 为它单独启动的 Worker 进程，之后它的方法都在这里执行 | 所有句柄都失效，或创建它的进程退出，或被 `ray.kill` |
| ObjectRef | `.remote(...)` 的返回值；调用立即返回，不等计算完成 | 引用在调用方手里，结果的字节在 Ray 管理的存储里 | 没有任何进程再持有这个引用 |

Table: Ray 程序里的四种角色

- **Driver** 是提交调用的入口进程，最后也是它取回结果。在笔记本上 `ray.init()` 时，Ray 在本机启动一个单节点集群，Driver 就跑在这台机器上；连到多节点集群时，Driver 所在的机器只是其中一台节点。
- **Worker 进程**是 Ray 在每台节点上启动的 Python 进程，真正执行函数和方法的是它们，不是 Driver。
- **Task** 不保留状态：同一个函数调用两次，可能落在两个不同的 Worker 上，第二次看不到第一次的局部变量。
- **Actor** 保留状态：构造函数在它的专属进程里执行一次，`self` 上的字段在之后的每次方法调用中都还在。适合放加载好的模型、计数器、连接池这类初始化很贵的东西。
- **ObjectRef** 指向一个尚未或已经算出的结果。可以把它交给下一个调用，Ray 等结果就绪再执行那个调用；也可以用 `ray.get(ref)` 阻塞等待并取回值。

> [!NOTE] 流计算经验参照：Flink、Storm
>
> 把计算拆成节点、按依赖分到集群上跑，Ray 和 Flink、Storm 确实相像；Actor 也像 Flink 里带状态的算子。区别在下面三处：
>
> | 对比项 | Flink、Storm | Ray |
> |---|---|---|
> | 计算图什么时候确定 | 提交前先声明拓扑（Flink 的 JobGraph、Storm 的 topology），运行中结构不变 | Python 程序边跑边提交调用，上一步的结果可以决定下一步派几个 Task、发给哪个 Actor |
> | 流过的是什么 | 持续到来的记录流，每个算子逐条或逐窗口处理 | 一次调用产出一个不可变对象，下一次调用拿它当参数 |
> | 状态丢了怎么办 | 框架负责：Flink 定期给算子状态做 checkpoint，失败后从最近的 checkpoint 恢复并重放之后的数据 | Ray 能重建 Actor 进程，但不替 Actor 存 `self` 上的状态，checkpoint 由应用自己做（第六章） |
>
> Table: Ray 与 Flink、Storm 的区别

### 2. 示例程序：两个 Task 与一个 Actor

下面的例子只用 CPU。两个 Task 分别统计一批样本里每条样本的 token 数，一个 Actor 把这些长度累加成总数。两批之间没有依赖，可以同时算；每次累加都要等对应批次的长度就绪。

```python title="两个 Task 把结果交给一个常驻 Actor"
import ray

ray.init(num_cpus=3)  # 本机单节点集群，3 个逻辑 CPU：Actor 占 1 个，两个 Task 各 1 个

# Task：@ray.remote 修饰函数，每次 .remote() 调用就是一个 Task
@ray.remote(num_cpus=1)
def lengths(samples):
    return [len(sample) for sample in samples]

# Actor：@ray.remote 修饰类，Counter.remote() 启动一个常驻进程
@ray.remote(num_cpus=1)
class Counter:
    def __init__(self):
        self.tokens = 0

    def add(self, batch_lengths):
        self.tokens += sum(batch_lengths)
        return self.tokens

counter = Counter.remote()               # ① 创建 Actor，返回句柄
ref1 = lengths.remote([[10, 20], [30]])  # ② Task 1：批 1 有两条样本，结果是 [2, 1]
ref2 = lengths.remote([[40, 50, 60]])    # ② Task 2：批 2 有一条样本，结果是 [3]
total1 = counter.add.remote(ref1)        # ③ 传的是引用，不是 [2, 1]
total2 = counter.add.remote(ref2)        # ③ 同一调用方提交，排在 total1 之后执行
assert ray.get(total2) == 6              # Driver 只在这一行等待
ray.shutdown()
```

前面每一行 `.remote()` 都立即返回，Driver 不等任何计算，只在 `ray.get` 那一行等待[^driver-get]。`add` 的参数写的是 `ref1`，执行时收到的却是 `[2, 1]`：Ray 先等 Task 1 算完，再把值交给方法[^top-level-ref]。同一个调用方对一个 Actor 先后提交的方法，按提交顺序执行，所以 `add(ref1)` 一定在 `add(ref2)` 之前。

![示例程序的运行视图](/img/in-post/ray-actors-placement-groups-and-kuberay-run-view.svg)

**说明**：

- ① Driver 创建 Actor。Ray 为 Counter 单独启动一个 Worker 进程并执行 `__init__`；Driver 拿到的是句柄 `counter`，不是对象本身。
- ② Driver 提交两个 Task，各拿到一个 ObjectRef。两个 Task 借两个空闲 Worker 同时执行，执行完 Worker 回到池里。
- ③ Driver 把 `ref1`、`ref2` 交给 Actor 的 `add`。交过去的只是引用，Driver 不经手 `[2, 1]` 和 `[3]`。
- ④ 两个 Task 把结果写入对象存储。
- ⑤ Actor 执行 `add` 前，从对象存储取到对应的值。`self.tokens` 先变成 3，再变成 6。
- ⑥ Actor 的返回值 3、6 也写入对象存储；Driver 最后 `ray.get(total2)` 取回 6。
- 为了看清数据流向，图里把所有结果都画进对象存储。实际上小于 100 KiB 的结果会随回复直接交给调用方，只有大结果才放进对象存储；四章 2 节讲两条路径的区别。

### 3. 按完成顺序处理结果：`ray.wait`

上面的程序有一个问题：假设 Task 1 要 10 秒、Task 2 只要 1 秒。`add(ref2)` 排在 `add(ref1)` 之后，即使 `ref2` 在第 1 秒就绪，Actor 也要等到第 10 秒以后才处理它。RL 的生成阶段正是这种情况：同一批里有的回答很短，有的很长，先算完的应该先交给下游。

`ray.wait` 解决这个问题：给它一组 ObjectRef，它返回已就绪的和仍在计算的两组引用。

```python title="谁先算完先交给 Actor"
batches = [[[10, 20], [30]], [[40, 50, 60]]]
pending = [lengths.remote(batch) for batch in batches]  # 每批一个 Task
while pending:
    # 等任意一个结果就绪；fetch_local=False：不把结果拉到 Driver 所在节点
    ready, pending = ray.wait(pending, num_returns=1, fetch_local=False)
    total_ref = counter.add.remote(ready[0])
assert ray.get(total_ref) == 6
```

**说明**：

- `num_returns=1` 表示凑够一个就绪的引用就返回。循环每转一圈，就把刚就绪的那一批交给 Actor。按上面的假设，第 1 秒交出批 2，第 10 秒交出批 1。
- `ray.wait` 默认会把就绪对象的字节拉到 Driver 所在的节点，方便接下来 `ray.get`。这里 Driver 只是把引用转交给 Actor，自己不读值，所以用 `fetch_local=False` 省掉这次传输。
- 批次源源不断时，不要一次提交全部 Task：给 `pending` 的长度设个上限，满了就先 `ray.wait` 等一个完成再补交一个，免得在途的结果占满对象存储。

### 4. 调用方、Actor 并发与生命周期

**Task 和 Actor 也能提交调用。** Driver 不是唯一的调用方。例如一个 rollout Task 内部可以再给奖励模型的 Actor 发 `score.remote(...)`。前面说的「按提交顺序执行」只对同一个调用方成立：Driver 和这个 rollout Task 各自发给同一个 Actor 的方法，互相之间不保证先后。

**一个 Actor 同时能执行几个方法。** 有三种模式：

| 模式 | 怎么声明 | 同时执行几个方法 | 修改 `self` 时要注意什么 |
|---|---|---|---|
| 普通 Actor | 方法用普通 `def` | 一个，后到的排队 | 无需加锁，所有方法串行 |
| Async Actor | 方法写成 `async def` | 多个在一个事件循环里交错，默认上限 1000，用 `max_concurrency` 调整 | 一个方法在 `await` 处让出时，另一个方法可能改了 `self` |
| Threaded Actor | 普通 `def`，创建时 `.options(max_concurrency=N)` | 最多 N 个，在线程池里真正并发 | 要自己加锁 |

Table: Actor 的三种并发模式

推理服务这类大部分时间在等 I/O 的 Actor 常写成 Async Actor，一个进程同时挂着上千个在途请求；训练 Worker 一般用普通 Actor，一次只做一件事。

**Actor 活多久、怎么被找到。** 默认情况下，所有句柄都失效（例如变量被回收），或者创建它的进程退出，Actor 就会被终止。两个选项改变这一点：

- `name="counter"`：给 Actor 起名。同一个 namespace（命名空间，`ray.init(namespace=...)` 指定；不指定时每个作业各有一个匿名的）里的其他程序可以用 `ray.get_actor("counter")` 拿到句柄。命名不延长寿命，创建它的作业退出，Actor 照样终止。
- `lifetime="detached"`：Actor 的寿命脱离创建它的作业，作业退出后它仍在运行，直到有人调用 `ray.kill`。一个作业启动常驻的服务 Actor、另一个作业按名字找它时，两个选项一起用。

### 5. Worker 的运行环境

远端 Worker 得有调用所需的软件和文件。在 Driver 的 Python 里能 import 一个包，不代表其他节点的 Worker 也装了它：例如 Driver 节点装了 `transformers`，另一台节点没装，Task 落到那台节点时才报 `ModuleNotFoundError`。

有两种办法：

1. 长期不变的依赖预装进镜像或集群环境，每台节点都一样。
2. 用 `runtime_env` 在提交时分发：`working_dir` 把本地工作目录上传给所有 Worker，`pip` 列出要装的包；可以对整个作业声明，也可以给单个 Task 或 Actor 单独声明。

```python title="为整个作业分发工作目录和 Python 包"
ray.init(runtime_env={"working_dir": ".", "pip": ["requests"]})
```

## 四、架构与对象

### 1. 节点、进程与集群元数据

一个 Ray 集群有一个 Head 节点和零个或多个 Worker 节点。在 KubeRay 中，一个 Ray 节点对应一个 Pod。Head 也能跑计算。每台节点上运行着下面这些进程和组件：

| 组件 | 在哪 | 管什么 | 在三章的示例里做什么 |
|---|---|---|---|
| Driver | 运行入口脚本的那台节点，常常是 Head | 提交调用、持有结果引用 | 提交两个 Task、创建 Counter、最后 `ray.get` |
| raylet | 每台节点一个 | 本节点的资源账、Worker 进程池；进程内还有对象存储和 Object Manager | 收到「要一个 Worker 跑 lengths」时，看本节点还有没有空闲 CPU |
| Worker 进程 | 每台节点若干个 | 执行 Task，或承载一个 Actor | 跑 `lengths`；承载 Counter |
| 对象存储（Plasma） | 每台节点一份，raylet 进程里的共享内存 | 存放大结果 | 存放一个大的 `lengths` 结果 |
| Object Manager | 每台节点一个，在 raylet 进程里 | 在节点之间传输对象 | 把节点一上的结果传到节点二 |
| GCS（Global Control Service，全局控制服务） | Head 上一个 | 节点列表、Actor 和 placement group 等集群元数据；创建 Actor 时参与选节点 | 为 Counter 选节点；之后的 `add` 调用不经过它 |

Table: Ray 节点上的进程与组件

Driver 可以运行在 Head 上，但不是 Head 的另一种叫法。GCS 也不是每次函数调用或对象传输的中转站：普通 Task 由调用方和 raylet 直接安排，Actor 的方法调用从调用方直接发到 Actor 进程。

下图把三章的示例放到两台节点上：Task 落在节点一，Counter 落在节点二。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次 Task 的结果交给另一节点上的 Actor
flowchart TB
    D["<b>Driver</b><br/>提交调用，持有结果引用"]
    G["<b>Head 上的 GCS</b><br/>Actor 创建与集群元数据"]
    subgraph N1["Ray 节点一"]
        R1["<b>raylet</b><br/>本地放置与 Worker 进程"]
        T["<b>Task Worker</b><br/>执行 lengths"]
        O1["<b>Plasma 对象存储</b><br/>生产节点中的大结果"]
    end
    subgraph N2["Ray 节点二"]
        R2["<b>raylet</b><br/>本地放置与 Worker 进程"]
        O2["<b>Plasma 对象存储</b><br/>消费节点中的副本"]
        A["<b>Counter Actor</b><br/>依赖就绪后执行 add"]
    end
    D -. "① 创建 Actor" .-> G
    G -. "② 申请 Worker" .-> R2
    D -- "③ 申请 Worker 跑 lengths" --> R1
    R1 --> T
    D -. "④ 方法调用与 ObjectRef" .-> A
    T -- "⑤ 写入结果" --> O1
    O1 == "⑥ Object Manager 传输" ==> O2
    R2 -. "管理" .-> A
    O2 -- "⑦ 取值" --> A
```

**说明**：

- ①② 创建 Actor 时，Driver 把请求交给 GCS。GCS 选一个资源够的节点（这里是节点二），让那台节点的 raylet 启动一个 Worker 进程来承载 Counter。
- ③ 普通 Task 不经过 GCS：Driver 直接向 raylet 要一个 Worker，raylet 把本节点的空闲 Worker 借给它（五章 1 节讲借不到时怎么办）。
- ④ 之后每次 `counter.add.remote(...)`，Driver 都直接发给节点二上的 Actor 进程。已经创建的 Actor 不会因为另一台节点更空就迁过去。
- ⑤⑥⑦ `lengths` 的大结果先写入节点一的对象存储；Actor 要用时，Object Manager 把它复制到节点二，Actor 从本节点的对象存储读取。

### 2. 对象的两条路径：随回复返回或放进对象存储

一次调用的结果有两种去处：

1. **小结果随回复返回。** 不超过 100 KiB（`max_direct_call_object_size` 的默认值）的结果，随执行完成的回复直接交给调用方，存在调用方进程自己的内存里。三章示例里的 `[2, 1]`、`3`、`6` 都走这条路。
2. **大结果放进对象存储。** 更大的结果写入执行节点的 Plasma 对象存储，调用方只记下「在哪台节点」。一批图像张量、一份打分结果表通常走这条路。

对象存储有几个特性：

- 每台节点一份，是共享内存。同一台节点上的多个 Worker 读同一个 NumPy 数组时可以零拷贝，直接映射同一块内存。
- 对象写入后不可变，所以可以放心地在多个节点各存一份副本。远端消费者用到时，Object Manager 才把它复制过去。跨节点不是零拷贝，也不是 GPU 之间走 NCCL 的通道：默认情况下，GPU 张量要先拷到 CPU 内存才能放进对象存储。
- 共享内存吃紧时，Ray 把对象溢写到磁盘（Object Spilling），用到时再读回。溢写只是为了腾内存，不是应用的 checkpoint。

### 3. 对象的所有权与回收

每个对象都有一个 **Owner（所有者）**：发起那次 `.remote()` 调用的进程。三章示例里，`ref1` 的 Owner 是 Driver，尽管算出结果的是 Task Worker，结果的字节也可能在另一台节点上。Owner 为它拥有的每个对象记三件事：

- 结果是否已就绪；
- 字节在哪些节点上有副本；
- 还有谁持有这个引用：Owner 自己的变量、已提交但还没执行的调用、把引用转交出去后的其他进程。

最后一项就是分布式引用计数。计数归零后，Ray 释放所有副本。按两台节点的情形，`ref1` 的一生如下：

| 时刻 | Owner（Driver）记着什么 | 字节在哪 |
|---|---|---|
| `lengths.remote()` 返回 | `ref1` 未就绪；Driver 的变量持有 1 个引用 | 还没有 |
| Task 1 在节点一完成 | `ref1` 已就绪，位置：节点一 | 节点一的对象存储 |
| `counter.add.remote(ref1)` 提交 | 引用者多了一个：等着它的 `add` 调用 | 不变 |
| `add` 在节点二执行 | 位置：节点一、节点二 | 两台节点各一份 |
| `add` 完成，Driver 执行 `del ref1` | 没有引用者了 | 两份副本都被释放 |

Table: 一个大结果从创建到回收

一个 Worker 丢掉自己的引用，不表示其他消费者也不再需要这个对象；只有 Owner 记录的所有引用者都放手，对象才会被回收。Owner 进程退出带来的后果见六章 2 节。

## 五、资源调度

### 1. Ray 与 Kubernetes 的两级调度

Kubernetes 和 Ray 都在「把东西放到机器上」，但放的东西不同，所以在 Kubernetes 上跑 Ray 时有两级调度：

| 对比项 | Kubernetes | Ray |
|---|---|---|
| 调度什么 | Pod（一组容器） | Task、Actor、placement group |
| 资源从哪来 | 节点上报的 CPU、内存、`nvidia.com/gpu` 等容量 | 每个 Ray 节点（KubeRay 下即每个 Pod）启动时申报的逻辑资源 |
| 多久做一次决定 | 创建 Pod 时；一个 Pod 通常运行几小时到几天 | 每次 `.remote()` 调用；一个作业里可以有成千上万次 |
| 看不见什么 | Pod 里在跑哪个 Task、哪个 Actor | 物理节点上没有分给 Ray Pod 的资源 |

Table: Kubernetes 与 Ray 的调度对象

例如一台 8 卡机器：Kubernetes 先把一个申请 8 张卡的 Ray Worker Pod 放到这台机器上，这个 Pod 启动后向 Ray 申报 `{"GPU": 8}`；之后 Ray 再把 8 个 vLLM rank 的 Actor 各放到其中一张卡上。不用 Kubernetes 时，第一级由 Slurm 分配节点，或者由人在每台机器上执行 `ray start`。第七章讲两级之间怎样联动扩容。

### 2. 逻辑资源与单个调用的放置

`num_cpus=1`、`num_gpus=1` 是 Ray 调度器账上的**逻辑资源请求**，不是对进程的限制。以一台申报 `{"CPU": 4, "GPU": 1}` 的节点为例：

- **CPU**：最多同时放下 4 个 `num_cpus=1` 的 Task。如果某个 Task 实际开了 8 个线程，Ray 不会绑核也不会限流，只是账上记 1。
- **GPU**：给 `num_gpus=1` 的 Actor 分到 0 号卡时，Ray 在它的进程里设置 `CUDA_VISIBLE_DEVICES=0`，PyTorch 在这个进程里看到的 `cuda:0` 就是这张卡。
- **小数 GPU**：两个 `num_gpus=0.5` 的 Actor 可以分到同一张卡，但显存并不隔离。一个进程把显存用满，另一个照样 OOM，调度器不会替它留出空间。

节点也能声明自定义资源，例如在有本地索引的节点上申报 `{"index_cache": 1}`，让需要该索引的 Task 请求它；Ray 不会替节点安装索引。判断能否放下分两步：先看节点的总资源，判断**能不能放**（feasible）；再看剩余资源，判断**现在能不能放**（available）。没有节点申报这项资源和节点上这项资源正忙，都会让调用等待，但解决的办法不同：前者要加节点或改申报，后者等占用的调用结束就行。

**普通 Task 怎样找到 Worker。** 普通 Task 的放置是分布式的，不经过 GCS：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：调用方为一个 Task 申请 Worker 租约的过程
flowchart TB
    S["<b>调用方提交 Task</b><br/>例如 lengths.remote(...)，请求 1 个 CPU"]
    L["<b>向本节点 raylet 申请 Worker 租约</b>"]
    C{"剩余资源够吗？"}
    G["<b>raylet 借出一个空闲 Worker</b><br/>• 调用方把 Task 直接推给这个 Worker<br/>• 资源要求相同的后续 Task 可沿用这份租约"]
    P["<b>raylet 回复 spillback</b><br/>按它掌握的集群资源视图，指向另一台节点"]
    R["<b>调用方改向那台节点的 raylet 申请</b><br/>那台 raylet 同样先看本节点资源"]
    S --> L --> C
    C -- "够" --> G
    C -- "不够" --> P --> R --> C
```

**说明**：

- **租约（lease）** 是 raylet 把一个 Worker 连同它占用的资源暂时借给调用方。调用方拿到租约后直接把 Task 发给这个 Worker，不必每个 Task 都问一次 raylet；租约空闲一段时间后还给 raylet。
- **spillback** 是 raylet 不能在本地放下时，告诉调用方去找哪台节点。默认策略会优先选择已经存有大参数的节点，减少数据传输。
- Actor 的创建不走这条路，由 GCS 参与选节点（见四章 1 节的图）。创建之后的方法调用直接发到那个 Actor 进程，不会为每次调用重新选节点。
- 单个调用可以选 `SPREAD` 尽量分散，或用 `NodeAffinitySchedulingStrategy` 指定节点。这两种都只管单个调用，不为一组调用预留资源。

### 3. Placement Group 与整组预留

先看逐个启动会出什么问题。集群一共两张空卡，作业甲和作业乙都要启动两个单卡 Actor 组成一组训练进程。两个作业同时开始，各自先启动一个 Actor，各占一张卡；接下来两个作业的第二个 Actor 都在等对方释放卡，谁也凑不齐两张，谁也不会退出。单个调用的调度看不到「这几个 Actor 要么一起放下，要么都别放」。

[Placement group](https://github.com/ray-project/ray/blob/ray-2.55.0/python/ray/util/placement_group.py)（资源预留组）解决的就是这个问题：一次提交若干 **bundle（资源包）**，每个 bundle 是一份资源需求，例如 `{"GPU": 1, "CPU": 1}`。规则有两条：

- 一个 bundle 内的资源必须在同一个 Ray 节点上满足；
- 组里的 bundle 全部找到位置才完成预留，否则一张卡也不占。

上面的例子换成两个作业各申请一个含两个单卡 bundle 的组，就只有一个作业能预留成功，另一个作业整组等待，不会先占一张卡。

```python title="预留两个单卡 bundle，再把两个 Actor 绑上去"
from ray.util.placement_group import placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

pg = placement_group([{"GPU": 1, "CPU": 1}] * 2, strategy="STRICT_PACK")
ray.get(pg.ready())  # 两个 bundle 都找到位置后才返回

workers = [
    TrainWorker.options(
        num_cpus=1,
        num_gpus=1,
        scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=pg, placement_group_bundle_index=i
        ),
    ).remote()
    for i in range(2)
]
```

`TrainWorker` 是任意一个 `@ray.remote` 修饰的类。预留和启动是两步：`pg.ready()` 返回只说明资源占住了，Actor 还要通过 `PlacementGroupSchedulingStrategy` 绑定到组内的某个 bundle，它的资源请求必须装得进这个 bundle。**组就绪不表示 Actor 已初始化，更不表示它们同时进入 collective。**

`strategy` 决定组里的 bundle 怎样分布到节点上。

![两张空卡分散在两个节点时的组预留结果](/img/in-post/ray-actors-placement-groups-and-kuberay-two-nodes.svg)

假设两个节点各有一张空卡且 CPU 足够，两个 bundle 各申请一张 GPU：

| 策略 | 对 bundle 的约束 | 两张空卡分居两节点 |
|---|---|---|
| `PACK` | 尽量用少的节点，可以拆开 | 可以预留 |
| `STRICT_PACK` | 必须全部同节点 | 等待某个节点空出两张卡 |
| `SPREAD` | 尽量分散，必要时可同节点 | 可以预留 |
| `STRICT_SPREAD` | 必须每个 bundle 在不同节点 | 可以预留 |

Table: 两个单卡 bundle 的组预留策略

若改成一个 `{"GPU": 2}` 的 bundle，四种策略都无法把它拆到两台机器。排障时先看组是不是还在等 bundle，而不是只看全局空卡数；组已经就绪但 Actor 仍没启动，再看它的资源请求是否装得进指定 bundle。

### 4. vLLM：Placement Group 放 rank，MessageQueue 发指令

张量并行把一个模型切到多张卡上，每张卡上一个进程，叫一个 rank；rank 之间每层都要做 collective（all-reduce 等集合通信）交换部分结果。vLLM 用 Ray 把这些 rank 进程放到多台节点上。

vLLM v0.27.1 的 [`RayExecutorV2._init_executor`](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/v1/executor/ray_executor_v2.py) 先取得 placement group，再把每个 rank 的 `RayWorkerProc` Actor 绑定到指定 bundle。分工如下：

- **启动阶段**用 Ray：建进程、查每个进程分到哪张卡、初始化 Worker。
- **执行阶段**不再走 Ray 的方法调用：每一步的执行指令通过 vLLM 自己的 [MessageQueue](# "tip: vLLM 基于共享内存（跨节点时用 ZeroMQ）的广播队列，一次把指令发给所有 rank") 下发，张量并行的 collective 在 Worker 之间直接执行。

Ray 决定的是这些进程放在哪，不替 vLLM 的 Scheduler 选本轮处理哪些请求。

### 5. verl：资源池放 Worker，Worker 组分发调用

verl v0.9.0 的 [`RayResourcePool.get_placement_groups`](https://github.com/volcengine/verl/blob/v0.9.0/verl/single_controller/ray/base.py) 用每个节点的进程数构造一组 placement group。例如配置 `[2, 2]` 时有两个组，每组两个单卡 bundle；默认对**组内**使用 `STRICT_PACK`，不是对两个组使用 `STRICT_SPREAD`。这样每组的两个进程一定在同一台机器上，组内通信可以走机内的高速互联。

RayWorkerGroup 持有一组 Actor 句柄，每个句柄对应一个 rank。控制器调用一次组方法，例如生成一批回答，RayWorkerGroup 就按这个方法声明的分发方式，把输入切开或原样分给各 rank 的 Actor，等它们都返回后合并结果，或者直接返回各 rank 结果的引用。

共置（colocate）指训练和生成等多个角色共用同一组 GPU，不是给同一个 bundle 再分配一张卡。verl 可以把多个角色放进同一个 Worker 进程，例如同一个进程既持有训练用的模型分片，也持有 vLLM 推理引擎。哪些进程能看到哪张卡，由启动与放置决定；训练状态、推理权重和 KV cache 怎样轮流使用显存，由框架的换手协议决定。placement group 不负责搬权重或腾显存。

## 六、故障恢复

资源调度解决「还有没有地方运行」。故障恢复还要看丢的是一次执行、进程里的状态、对象字节，还是集群元数据。重新拿到 Worker 不等于把这些东西一起恢复。

### 1. Task 重试与 Actor 重建

| 故障 | Ray 能做的事 | 作业还要做的事 |
|---|---|---|
| 普通 Task 的 Worker 进程异常退出 | 根据 `max_retries` 重新执行；应用抛出的异常是否重试另由 `retry_exceptions` 决定 | 有外部写入的 Task 要防止重复执行造成重复写入 |
| Actor 进程退出 | 配置 `max_restarts` 后可以重建 Actor、重跑构造函数；方法重试另看 `max_task_retries` | 从 checkpoint 恢复模型与业务状态；一次方法可能已经写了外部状态、但结果没返回 |
| 一个 GPU rank 丢失 | Ray 能报告 Actor 故障，也能重新安排资源 | 分布式训练或推理要重建进程组；重新拿到一张卡不会恢复 collective 或当前训练步 |

Table: Ray 的故障恢复与应用状态的边界

**说明**：

- **重复写入**：一个 Task 往数据库插入一行后、返回之前进程崩溃，Ray 只知道它没完成，按 `max_retries` 重跑，数据库里就多了一行。这类 Task 要写成可重复执行而结果不变的形式，例如插入前按主键去重。
- **重建 Actor 不等于恢复状态**：以三章的 Counter 为例，它的进程在 `self.tokens == 3` 时崩溃，配置了 `max_restarts` 的 Actor 会被重建，但重建只是重新执行 `__init__`，`self.tokens` 回到 0。训练 Actor 也一样，模型参数和优化器状态得在构造函数或专门的方法里从 checkpoint 读回。
- **rank 丢失**：张量并行或数据并行的一组 rank 里少了一个，其余 rank 会卡在下一次 collective 上。Ray 重建这个 Actor 后，应用还要让整组 rank 重新建立进程组，并回到最近的 checkpoint。

### 2. 对象和集群元数据的恢复

接着四章的两节点示例，看三种丢失：

- **对象字节丢了，Owner 还在。** 节点一宕机，`ref1` 在那里的唯一一份字节没了，但 Owner（Driver）还活着。Ray 先找有没有其他副本（例如节点二上已经复制过去的那份）；没有的话，Owner 记得这个对象是哪次 Task 调用、用哪些参数生成的，就重新执行 `lengths(批 1)` 把它算回来，这叫 lineage reconstruction（血缘重建）。用 `ray.put` 放进去的值不是 Task 算出来的，没有可重放的调用，字节全丢就找不回来。
- **对象的 Owner 退出。** Owner 是记账的一方：位置、引用者、血缘都在它那里。假如 `ref1` 是某个 Task 内部提交生成的，Owner 就是那个 Task 的 Worker，这个 Worker 一退出，账就没了。即使字节还在某台节点上，其他持有 `ref1` 的进程再取值也会报错。所以长期要用的大对象，最好由寿命长的进程（Driver 或常驻 Actor）发起生成。
- **GCS 退出。** GCS 默认把集群元数据存在内存里，不容错：它退出，整个 Ray 集群随之失效。启用 [GCS 容错](https://github.com/ray-project/ray/blob/ray-2.55.0/doc/source/ray-core/fault_tolerance/gcs.rst)后，GCS 把元数据写入外部高可用 Redis，重启时读回。恢复期间已有的 Task、Actor 和对象照常可用，但不能创建新的 Actor、placement group，也不能加入新节点。GCS 容错只恢复元数据，不恢复对象字节或应用状态。

## 七、生态与部署

### 1. Ray Core 与上层库

Core 提供编程原语；上层库提供具体负载的接口。二章的分层图里，上层库和外部框架并列；落到具体负载时可以这样选：

- 离线处理一批记录：交给 Ray Data，它负责把数据切块、分派给 Worker、控制在途的数据量。
- 把模型暴露成在线接口：交给 Ray Serve，它管副本数、请求路由和按负载扩缩容。已有 vLLM 引擎时，Serve 在外层接入它，vLLM 仍负责推理。
- 只需要把 vLLM 的多个 rank 放到多台节点上：用 vLLM 的 Ray 后端即可，不需要 Serve。
- verl、OpenRLHF 这类 RL 框架：直接用 Core 的 Actor 和 placement group，不经过 RLlib。

### 2. 集群启动与 KubeRay 对象

单机上 `ray.init()` 会顺手启动一个本地 Ray。多节点时要先把集群起起来，再让程序连上去。手动启动的过程如下：

1. 在一台机器上执行 `ray start --head`，它成为 Head，运行 GCS。
2. 在其他机器上执行 `ray start --address=<Head 地址>:6379`，每台机器启动自己的 raylet，向 GCS 注册并申报资源。
3. 程序里用 `ray.init(address="auto")` 或通过 Ray Jobs 提交，连到这个集群。

VM Cluster Launcher 和 KubeRay 把这几步自动化：前者在云主机上建集群，后者在 Kubernetes 上建。Ray Autoscaler 是另一回事：它看应用尚未满足的逻辑资源需求（例如有 Actor 在等 GPU），按配置增减 Worker 节点。它不是作业提交器，也不负责替程序调节并发。

KubeRay 是 Kubernetes [Operator](# "tip: 一个常驻的控制器程序，监视某类自定义对象，把集群的实际状态调和成对象里声明的样子")。它管理的是 Kubernetes 对象：根据你写的 YAML 创建 Head Pod 和 Worker Pod，Pod 里执行的正是上面的 `ray start`。Ray 的 Task、Actor 和 placement group 仍由 Ray 自己管理。

| KubeRay 对象 | 声明什么 | 控制器管理什么 |
|---|---|---|
| RayCluster | `headGroupSpec`、`workerGroupSpecs`、Pod 模板与副本数 | 调和 head／worker Pod 和相关 Service |
| RayJob | `entrypoint`；`rayClusterSpec` 或指向已有集群的 `clusterSelector` | 在目标 Ray 集群提交一次作业并跟踪状态 |
| RayService | `rayClusterConfig`、`serveConfigV2` | 管理 RayCluster、部署 Ray Serve 应用和服务入口 |

Table: KubeRay 的三种声明对象

三种对象对应三种用法：

- **RayCluster**：一个长期存在的 Ray 集群，多个作业轮流连上去用。
- **RayJob**：一次训练作业。KubeRay 按 `rayClusterSpec` 建一个集群，在里面执行 `entrypoint`（例如 `python train.py`），作业结束后可以把集群删掉；也可以用 `clusterSelector` 提交到已有集群。
- **RayService**：一个长期在线的推理服务。KubeRay 建集群并部署 `serveConfigV2` 里的 Serve 应用；`rayClusterConfig` 变了时，它先建好新集群、等 Serve 应用就绪再切换流量。

### 3. 服务副本、Worker Pod 与节点扩容

Ray Serve 用 deployment 描述服务及其副本；副本由 Ray Actor 承载，不是 Kubernetes Deployment 的 Pod 副本。若副本要两张 GPU，Ray 只能使用已经落位、已经加入 Ray 集群的 Worker Pod 报出的资源。Kubernetes 先按 Pod 的资源请求把 Pod 放到物理节点，Ray 再按自己的资源请求把 Actor 放到 Ray 节点。它们不会替对方做决定。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：推理负载如何从 Serve 副本传到 Ray Worker Pod 与 Kubernetes 节点
flowchart TB
    S["<b>Ray Serve autoscaler</b><br/>增加 Actor 副本"]
    R["<b>Ray autoscaler</b><br/>缺逻辑资源时增加 Worker"]
    K["<b>KubeRay Controller</b><br/>调和新增 Worker Pod"]
    Q["<b>kube-scheduler</b><br/>为 Worker Pod 选节点"]
    N["<b>节点扩容器（如已部署）</b><br/>为放不下的 Pod 补容量"]
    W["<b>Worker Pod 加入 Ray 集群</b><br/>上报逻辑资源"]
    S --> R --> K --> Q
    Q -- "放得下" --> W
    Q -- "放不下" --> N
    N -- "新节点可用后重试" --> Q
    W --> A["Ray 放置等待资源的 Actor"]
```

举一个例子：一个 vLLM 服务每个副本要 2 张 GPU，现在有 2 个副本，跑在一个 4 卡的 Worker Pod 上。请求量上涨后：

1. **Ray Serve autoscaler** 根据每个副本的在途请求数，把目标副本数从 2 调到 3，要再创建一个 `num_gpus=2` 的 Actor。
2. 现有 Ray 节点上已经没有空闲 GPU，这个 Actor 进入等待。**Ray autoscaler** 看到这项未满足的需求，决定给对应的 Worker Group 加一个 Pod。
3. **KubeRay Controller** 把 Worker Group 的副本数加一，创建新的 Worker Pod。
4. **kube-scheduler** 为这个 Pod 找有足够空闲 GPU 的节点。找到了，Pod 启动、加入 Ray 集群，申报它的 GPU；Ray 把等待中的 Actor 放上去，第三个副本开始服务。
5. 找不到时 Pod 处于 Pending。如果集群部署了节点扩容器（如 Cluster Autoscaler 或 Karpenter），它会新加一台 GPU 机器，kube-scheduler 再把 Pod 放上去；没有部署的话，Pod 一直 Pending，Actor 一直等待。

**说明**：

- 对训练，扩容需求可以直接来自一个放不下的 placement group，不需要 Ray Serve，从第 2 步开始。
- 启用 KubeRay 的 [`enableInTreeAutoscaling`](https://github.com/ray-project/kuberay/blob/v1.7.0/ray-operator/apis/ray/v1/raycluster_types.go) 后，第 2、3 步才会自动发生：Ray autoscaler 在 Worker Group 的最小和最大副本数之间申请容量，Operator 再调和 Pod。
- 排障时按链路定位：Worker Pod 已经 Pending，就查 Kubernetes 的调度事件和节点池；还没出现新的 Worker Pod，先查 Ray 的资源需求与 Worker Group 的副本上限。

## 八、本文小结

- 需要在一个程序内调度不同资源要求的函数与常驻状态时，再考虑 Ray。只需启动同构训练 rank 或排一批独立作业时，先用已有工具。
- Ray 上层库和外部框架并列在 Ray Core 之上；外部框架可以直接用 Core，也可以由上层库承载。
- Driver 提交调用；Task 是一次执行，借池里的 Worker；Actor 是驻留在专属 Worker 进程里的有状态对象。ObjectRef 指向结果，不要求字节先经过 Driver。
- 全局有足够 GPU，不表示每个 bundle 都能放下。placement group 整组预留资源，应用自己负责进程初始化、通信和恢复。
- Kubernetes 放 Pod，Ray 在 Pod 申报的资源里放 Task 和 Actor；Serve 的副本目标、Ray 的 Worker 目标和节点池的容量分别由不同控制循环处理。

## 九、自测

1. 任务只是在八个固定 rank 上跑同一个 PyTorch 脚本，已有办法申请八张卡。这件事本身是否需要 Ray？

   <details markdown="1"><summary>答案</summary>

   不需要。用 `torchrun` 启动进程组即可；没有要另外分派的动态 Task，也没有要在运行时单独组织的 Actor。

   </details>

2. 三章的示例程序里，Task 1 要 10 秒，Task 2 要 1 秒。按 `add(ref1)`、`add(ref2)` 的顺序提交，Actor 最早什么时候开始处理批 2？怎样让它先处理批 2？

   <details markdown="1"><summary>答案</summary>

   第 10 秒以后、`add(ref1)` 执行完之后。同一调用方对一个 Actor 提交的方法按提交顺序执行。改用 `ray.wait` 按完成顺序提交 `add`，第 1 秒就能交出批 2。

   </details>

3. 两台 Ray 节点各有一张空卡，CPU 充足。两个 bundle 各要一张卡，`STRICT_PACK` 和 `STRICT_SPREAD` 哪个能就绪？

   <details markdown="1"><summary>答案</summary>

   只有 `STRICT_SPREAD`。它要求两个 bundle 分居不同节点；`STRICT_PACK` 要求一台节点有两张空卡。

   </details>

4. 一个训练 Actor 崩溃，Ray 已把它重建。重启后上个训练步的优化器状态还在吗？

   <details markdown="1"><summary>答案</summary>

   不在重建的进程里。构造函数重新执行，优化器状态需要从 checkpoint 恢复。

   </details>

5. Ray 要增加 GPU Worker，KubeRay 已建出 Pod。Pod 的事件是 `Insufficient nvidia.com/gpu`。此时先查 Ray 的 Actor 配置还是 Kubernetes 的调度事件？

   <details markdown="1"><summary>答案</summary>

   先查 Kubernetes 节点的 GPU 容量、已分配请求和 Pod 的放置约束。Pod 尚未加入 Ray，修改 Actor 的放置策略不会给该 Pod 增加可用节点。

   </details>

[^driver-get]: 如果先在 Driver 里 `ray.get(ref1)` 取到 `[2, 1]` 再传给 `add`，Driver 要先停下来等 Task 1，大结果还要先传到 Driver、再从 Driver 传给 Actor，多走一段。直接传引用时，Actor 所在节点从结果所在节点取数据，Driver 不经手。反过来，数据本来就在 Driver 里、又要交给很多个调用时（例如一份几百 MB 的配置表交给 100 个 Task），先用 `ref = ray.put(data)` 放进对象存储一次，再把 `ref` 传给每个调用；直接传 `data` 会让每次调用都序列化一份。
[^top-level-ref]: 只有直接作为参数的 ObjectRef 会被自动换成值，这叫顶层参数。如果把引用装进列表再传，例如 `counter.add.remote([ref1])`，`add` 收到的是一个装着 ObjectRef 的列表，需要自己在方法里 `ray.get`；Ray 也不会等这个引用就绪才开始执行方法。

[^q0]: 当程序需要在运行中派发不同资源要求的 Task、复用有状态 Actor，或跨节点传递这些调用的结果时，可以用 Ray。只有固定 rank 或独立作业时，`torchrun` 或集群作业系统通常已足够。详见[第二章](#二ray-的定位与选型)。
[^q1]: Driver 提交调用。Task 把函数交给池里的某个 Worker 执行一次；Actor 把模型等状态留在一个专属 Worker 进程，方法调用都回到这个进程。提交返回 ObjectRef；把引用作为下一个调用的顶层参数，消费者就能在依赖就绪后取值，不必由 Driver 中转。详见[第三章](#三编程模型)。
[^q2]: 逐个启动时，第一个 Actor 可以先占一张卡再等另一个；两个作业各占一张时会互相等死。Placement group 把若干 bundle 作为一个预留请求，只有整组满足才完成预留，否则一张也不占；Actor 启动与通信另由应用协调。详见[第五章](#五资源调度)。
[^q3]: Serve 要加的是 Actor 副本。Ray 没有足够逻辑资源时，可由 Ray autoscaler 请求更多 Worker，由 KubeRay 生成 Pod；Pod 如果又放不下，才由配置好的节点扩容器补节点。详见[第七章](#七生态与部署)。
