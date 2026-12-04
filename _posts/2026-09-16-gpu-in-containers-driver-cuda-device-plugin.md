---
layout: post
series: ai-platform-engineering
title: "AI 平台工程（02）：容器里的 GPU——驱动、CUDA、device plugin 与镜像"
subtitle: "GPUs in Containers: Driver, CUDA, Device Plugin, DRA and Images"
tags: [Kubernetes, GPU, CUDA, DRA, AI, AI-Infra]
catalog: true
updated: 2026-12-04
---

[《引擎的需求清单与平台的整体架构》](/ai-platform-engine-requirements-and-architecture.html)结束在一个 Pending 的 Pod 上：`resources.limits` 里写了 `nvidia.com/gpu: 1`，`kubectl describe` 里是 `0/4 nodes are available: 1 node(s) had untolerated taint {node-role.kubernetes.io/control-plane: }, 3 Insufficient nvidia.com/gpu`。原因很直接——没有任何组件告诉 kubelet 这台机器上有 GPU。但把 device plugin 装上、Pod 调度成功之后，故障并没有结束，只是换了地方，变成三种：

1. Pod `Running`，但 `torch.cuda.is_available()` 返回 `False`，日志里一行 `CUDA driver version is insufficient for CUDA runtime version`；
2. 容器根本起不来，`kubectl describe` 里是 `nvidia-container-cli: requirement error: unsatisfied condition: cuda>=13.1`；
3. 一切正常，直到某个 kernel 启动时报 `the provided PTX was compiled with an unsupported toolchain`。

这些报错都不是 Kubernetes 的问题，也不是引擎的问题。它们的来源是：一个容器要用上 GPU，必须让四层软件——内核态驱动、用户态驱动库、CUDA Runtime、上层库——在版本上互相接受，而这四层分别由四个不同的角色控制：内核驱动由节点管理员（或 GPU Operator 的驱动容器）装，用户态驱动库由 Container Toolkit 从宿主机挂进容器，CUDA Runtime 随镜像（或 pip wheel）走，上层库由训练框架和推理引擎自己带。这四个角色互不知情，只靠 NVIDIA 定义的三条兼容规则维系。

再往上，K8s 要回答的问题是"这台节点有几张卡、给哪个 Pod"。device plugin 用一个 gRPC 接口回答了"几张"，但它只能计数：调度器不知道这是 A100 还是 H100、显存是 40 GB 还是 80 GB、两张卡之间有没有 NVLink。Dynamic Resource Allocation（DRA，API 是 GA 的 `resource.k8s.io/v1`）用 `ResourceSlice` 把设备的属性发布出来、用 CEL 表达式按属性选设备，是对 device plugin 局限的正面回答。最后还有一个常被低估的维度：一个带 CUDA 和 PyTorch 的镜像动辄 10 GB，拉取时间直接决定训练任务的启动时间和推理服务的扩容时间。

本篇要回答总纲提出的核心问题：

> **宿主机驱动 580（原生 CUDA 13.0）、镜像里 CUDA 13.1 编译的 PyTorch、代码里调用了 CUDA 13.1 新增的 API——这个组合能跑吗？[^q0] 如果宿主机驱动是 570（原生 CUDA 12.8）呢？[^q1] 答案取决于三条兼容规则中的哪一条适用。**

源码与 CRD 以 Kubernetes v1.37.0（device plugin API `staging/src/k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1`、DRA API `staging/src/k8s.io/api/resource/v1`）、NVIDIA k8s-device-plugin v0.20.0、NVIDIA Container Toolkit v1.20.0、NVIDIA GPU Operator v26.7.0 为准。CUDA 与驱动的版本基线、前向兼容支持的 GPU 与驱动分支，以 NVIDIA CUDA 兼容性文档为准，本文只给规则和查法，不写成实测。

## 一、总览：四层栈、一个计数器和一个属性系统

### 1. 引擎的需求

训练框架和推理引擎对"容器里的 GPU"这一层的要求可以列成五条：

- **能打开设备**：进程要能 `open("/dev/nvidia0")`、`/dev/nvidiactl`、`/dev/nvidia-uvm`，并且 cgroup 的 device 白名单放行。这是 CUDA 初始化的第一步，缺一个就是 `cudaErrorNoDevice` 或 `cudaErrorInsufficientDriver`。
- **用户态驱动库版本与内核驱动一致**：`libcuda.so.<version>` 必须和 `nvidia.ko` 是同一个版本，这两者由同一个驱动包安装，不能分别升级。容器镜像里不能带 `libcuda.so`——它带的版本几乎肯定和节点不一致。
- **CUDA Runtime 与驱动兼容**：镜像里的 `libcudart.so.12`（或静态链接进 `libtorch_cuda.so` 的 cudart）要求驱动版本不低于某个基线。PyTorch、vLLM、TensorRT-LLM 各自绑定一个 CUDA Toolkit 版本，平台管不了它们选哪个。
- **要整数张、要指定的那几张**：训练进程按 `CUDA_VISIBLE_DEVICES` 或 `LOCAL_RANK` 找卡，两个 Pod 不能拿到同一张卡；TP=2 的推理服务要两张卡在同一节点，最好在同一 NVLink 域。
- **要知道卡是什么**：70B 模型 BF16 权重 140 GB，TP=2 需要每卡显存不低于 80 GB；一个 7B 模型给它 80 GB 卡是浪费。引擎在启动时就要知道显存大小和计算能力（`torch.cuda.get_device_capability()`），平台最好在调度时就知道。

### 2. K8s 的空缺

原生 Kubernetes 对以上五条一条都不满足：

- 容器运行时默认不挂载任何 `/dev/nvidia*`，也不知道 `libcuda.so` 在宿主机的哪里；
- kubelet 的资源模型只有 `cpu`、`memory`、`ephemeral-storage`、hugepages 和"扩展资源"（extended resources）。扩展资源是一个整数计数器：节点上报 `nvidia.com/gpu: 8`，Pod 请求 `nvidia.com/gpu: 2`，调度器做减法。它不知道 8 张卡各自是什么，也不能表达"要 2 张且互连"；
- 版本契约完全在 K8s 视野之外。调度器不检查镜像里的 CUDA 版本和节点驱动是否匹配，Pod 调度成功后在容器启动或首次 CUDA 调用时才失败。

### 3. 平台的机制（全局图）

填这些空缺的组件都装在 GPU 节点上。下图是一台 8 卡节点，一个请求 `nvidia.com/gpu: 1` 的 Pod 从调度到用上 GPU 经过的七步：

![平台机制全局图：一次 nvidia.com/gpu: 1 请求在一台 GPU 节点上经过的组件](/img/in-post/gpu-in-containers-platform-four-layers.svg)

**说明**：

1. device plugin 启动后向 kubelet 注册，用 `ListAndWatch` 把 8 个设备的 ID 和健康状态推给 kubelet。
2. kubelet 把数量写进节点对象：`allocatable` 里出现 `nvidia.com/gpu: 8`。
3. 调度器按这个整数做减法，把 Pod 绑到这台节点。
4. kubelet 的 device manager 选一个设备 ID（图中是 3 号卡），调 device plugin 的 `Allocate`，拿回注入指令：环境变量 `NVIDIA_VISIBLE_DEVICES` 或一个 CDI 设备名。
5. kubelet 让 containerd 创建容器，注入指令随容器配置一起下发。
6. Container Toolkit 改写 OCI spec：把 3 号卡的设备节点和宿主机的 `libcuda.so` 挂进容器。虚线以上的两层随镜像来，虚线以下的两层从宿主机挂入，这条虚线就是第二章的注入边界。
7. 容器里的 CUDA Runtime 经 `libcuda.so` 调用宿主机内核里的 `nvidia.ko`，再到 GPU。

右上角的虚线框是 DRA 路径：上报、调度、分配、注入这几处都在，换成了带属性的对象（第五章）。镜像不在节点组件之列，但它决定虚线以上放什么：带 CUDA Runtime 和上层库，不带驱动；它的体积决定 Pod 从 `Scheduled` 到 `Running` 的时间。

### 4. 这一层在节点上留下了什么，各活多久

"让容器用上 GPU"这件事做完之后，节点上多出十来样东西。它们的寿命差别很大，而这一层几乎所有难查的故障，都是两样不同寿命的东西被当成同一样东西了。

| 对象 | 谁放的 | 在哪里 | 活多久 |
|---|---|---|---|
| NVIDIA 内核模块 | 宿主机的包，或 GPU Operator 的驱动容器 | 宿主机内核 | 到节点重启或驱动升级 |
| `libcuda.so`（驱动的用户态库） | 随驱动一起，注入容器 | 宿主机，容器里是挂进去的 | 与驱动同生共死；与容器里 Toolkit 的版本关系要满足第二章三条规则之一 |
| CUDA Runtime、cuDNN、框架 | 镜像 | 容器文件系统 | Pod 的一生；换一次要重新拉几个 GB |
| 镜像层 | 一次 pull | 节点磁盘 | 到被 kubelet GC；它在不在，决定下一次扩容是几十秒还是几分钟 |
| CDI spec（`/etc/cdi/nvidia.yaml`） | `nvidia-ctk cdi generate` | 宿主机文件 | 到下一次生成——**驱动变了它不会自己变** |
| 注入结果（设备节点、mounts、hooks） | 运行时在创建容器时并入 OCI spec | 容器 | 容器的一生，创建之后改不了 |
| device plugin 的 socket 与 `ListAndWatch` 流 | 插件自己 `Register` | `/var/lib/kubelet/device-plugins/` | 到插件重启；重启要重新注册、重新推送整个列表 |
| `allocatable` 里的 `nvidia.com/gpu: 8` | kubelet，按 `ListAndWatch` 推来的内容写 | 节点对象 | 到下一次推送；一张卡报关键 Xid 就减一，已占用它的 Pod 不驱逐 |
| 设备 ID → 容器的分配 | kubelet 的 `Allocate` | kubelet 的 checkpoint 文件 | Pod 的一生；checkpoint 让 kubelet 重启后还认得这笔分配 |
| GFD 打的节点标签 | GPU Feature Discovery | 节点对象 | 周期刷新；换卡或改 MIG 配置后由它纠正 |
| `ResourceSlice`（DRA 的设备清单） | DRA 驱动 | etcd | 驱动在就持续更新，是计数模型的属性化替代 |
| `ResourceClaim` 的分配结果 | 调度器，节点侧由 `NodePrepareResources` 落实 | etcd，加节点上准备好的 CDI 设备名 | 绑定它的 Pod 的一生 |

Table: 让容器用上 GPU 之后，节点上多出来的东西

**说明**：

**1、这张表只有三段寿命，而故障都发生在段的边界。**内核段（驱动）、节点段（CDI spec、插件进程、节点标签）、容器段（CUDA Runtime、注入结果、分配记录）。本篇的三章正好各管一条边界：第二章的三条兼容规则是内核段与容器段之间的版本契约，第三章的 Toolkit / CDI 是内核段的东西怎么进容器段，第四章的 device plugin 是节点段怎么把内核段的卡数告诉 K8s。放到[《AI 平台工程：资源层与交付层》](/ai-platform-engineering.html#一个作业跑起来时集群里多了哪些东西各活多久)全系列的寿命五档里，内核段和节点段都属于"节点"档，容器段属于"Pod"档；本篇把节点档再拆成两段，是因为驱动和 CDI spec 虽然都随节点，却不会一起更新。

**2、唯一会"过期"的是 CDI spec。**它是驱动状态的一份快照，驱动升级了它不知道，于是容器里挂进去的还是旧库的路径。v1.20.0 默认的 `jit-cdi` 正是针对这一点：不读磁盘上的文件，每次创建容器时即时算一份等价的编辑——等于把这份 spec 的寿命从"节点段"缩到"容器段"，整类"驱动升完没重新 generate"的故障就不存在了。

**3、`nvidia.com/gpu` 是推上来的，不是查出来的。**kubelet 不会去数卡，它只接收插件通过 `ListAndWatch` 推送的列表。没有插件，节点上就没有这个键，值按零处理——[《引擎的需求清单与平台的整体架构》](/ai-platform-engine-requirements-and-architecture.html)开篇那个一直 Pending 的 Pod，全部原因就是这一行不存在。推送模型也解释了健康检查的行为：卡坏了不是 kubelet 发现的，是插件重发了一次列表。

**4、DRA 换掉的是其中两行。**`ResourceSlice` 顶替"`allocatable` 里的一个整数"，`ResourceClaim` 顶替"kubelet checkpoint 里的一笔分配"。换掉之后，推上来的是属性而不是计数，分配结果有了自己的 API 对象——可以被 `kubectl get`、被调度器按 CEL 选择、被审计。第五章讲这件事。

### 5. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 四层栈与三条兼容规则 | 哪层在宿主机、哪层在容器<br/>向后 / minor version / forward 三条规则各配例子与查法<br/>PyTorch wheel 为什么带 cudart 不带 libcuda<br/>核心问题的三个组合 |
| 三 | Container Toolkit | nvidia-container-runtime 的 legacy hook 路径<br/>`NVIDIA_VISIBLE_DEVICES` / `NVIDIA_DRIVER_CAPABILITIES` / `NVIDIA_REQUIRE_CUDA`<br/>CDI 与 nvidia-ctk cdi generate<br/>jit-cdi |
| 四 | device plugin | v1beta1 gRPC：两个 service、六个方法<br/>NVIDIA 插件如何上报 `nvidia.com/gpu`、Allocate 返回什么<br/>健康检查<br/>三个局限 |
| 五 | DRA | DeviceClass / ResourceSlice / ResourceClaim / ResourceClaimTemplate<br/>CEL 选择器与 capacity<br/>调度器与 kubelet 侧<br/>完整示例<br/>`v1.37` 的特性状态与 NVIDIA DRA driver |
| 六 | GPU Operator | ClusterPolicy 的组件字段<br/>节点标签的三个来源（NFD → `gpu.present` → `gpu.deploy.*` → GFD）<br/>驱动容器与 hostPaths<br/>Helm 安装与 values |
| 七 | 镜像 | nvidia/cuda 的 base / runtime / devel<br/>PyTorch / vLLM 镜像的层<br/>多阶段构建<br/>拉取时间的算术<br/>预热与 P2P 分发 |
| 八 | 代价与边界 | 四栏表<br/>每个机制引入的新问题<br/>什么场景不该用 |
| 九 | 实践：`mini-platform/gpu/` | 装 GPU Operator<br/>复现版本不匹配<br/>DRA 初试 |
| 十 | 本文小结 | 要点、源码与 CRD 位置 |
| 十一 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、四层栈与三条兼容规则

### 1. 四层栈：哪层在宿主机、哪层在容器

![四层栈：每层的文件从哪来，相邻两层之间是什么版本关系](/img/in-post/gpu-in-containers-four-layer-stack.svg)

边界划在第 2 层和第 3 层之间，原因有三个：

- **第 1、2 层必须同版本**。`libcuda.so` 通过 ioctl 与 `nvidia.ko` 通信，接口不对外公开、随版本变化。两者由同一个驱动包安装，容器镜像不可能预知节点的驱动版本，所以 `libcuda.so` 只能来自宿主机。
- **第 3 层对第 2 层的要求是"不低于某个基线"而不是"相等"**。这就是 CUDA 兼容规则存在的意义：它让镜像可以独立于节点驱动构建和分发。
- **第 4 层对第 3 层是编译期绑定**。cuDNN 9 for CUDA 12 只能配 cudart 12；NCCL 的 `libnccl.so.2` 按 CUDA 大版本分包。这层由框架决定，平台不干预。

`nvidia-smi` 右上角显示的 `CUDA Version: 13.0` 是第 2 层的属性——这个驱动**最高**原生支持到哪个 CUDA 版本，不代表机器上装了 CUDA Toolkit。`torch.version.cuda` 是第 3 层的属性——PyTorch 编译时用的 Toolkit 版本。两者不同是常态，能不能一起工作由下面三条规则决定。

### 2. 三条兼容规则

以下规则与数字以 NVIDIA CUDA 兼容性文档（CUDA Compatibility）为准。

**规则一：向后兼容（backward compatibility）——新驱动跑旧 Toolkit，无条件成立。** 驱动 580 上跑 CUDA 11.8、12.4、13.0 编译的程序都可以。这是 NVIDIA 对驱动 ABI 的承诺，也是平台侧最省心的状态：节点驱动尽量新，镜像随便选。例子：节点驱动 570（原生支持到 CUDA 12.8），镜像是 CUDA 12.1 的 PyTorch 2.1，直接跑。

**规则二：minor version compatibility——同一 CUDA 大版本内，旧驱动跑新 Toolkit。** CUDA 11 及以上的每个大版本内，所有 Toolkit 只要求驱动不低于该大版本的**最低基线**，而不是不低于该 Toolkit 对应的驱动。基线（以 NVIDIA 文档为准）：

| CUDA 大版本 | 驱动基线 |
|---|---|
| CUDA 11.x | 驱动 >= 450.80.02 |
| CUDA 12.x | 驱动 >= 525.60.13 |
| CUDA 13.x | 驱动 >= 580.65.06 |

Table: 各 CUDA 大版本的最低驱动基线

所以驱动 580（原生对应 CUDA 13.0，正是 13.x 的基线）可以运行 CUDA 13.1 及之后 13.x 编译的程序；同理驱动 535（原生对应 CUDA 12.2）可以运行 CUDA 12.4、12.8 编译的程序。但有两个限制：

- **PTX JIT 不在此列**。新 Toolkit 生成的 PTX 用新的 PTX ISA 版本，旧驱动里的 `libnvidia-ptxjitcompiler.so` 不认识它，报 `cudaErrorUnsupportedPtxVersion`（222，"the provided PTX was compiled with an unsupported toolchain"）。程序必须带目标 GPU 的 SASS（`-gencode arch=compute_90,code=sm_90`），只带 PTX 靠 JIT 的路径在 minor version compatibility 下不工作。PyTorch 的 wheel 为每个支持的架构都编了 SASS，所以一般没问题；只有当 GPU 架构比 wheel 编译时支持的最新架构还新、只能靠 PTX 时才会撞上。
- **新 Toolkit 里依赖新驱动的 API 不可用**。CUDA Runtime 通过 `cuGetProcAddress` 向驱动查询入口点，13.1 新增而 580 驱动没有的入口，调用时返回 `cudaErrorCallRequiresNewerDriver`（36，"the API call requires a newer CUDA driver than the one currently installed"）。这是核心问题里"调用了 13.1 新增 API"那一半的答案。

例子：驱动 580 + CUDA 13.1 编译的 PyTorch——能 import、能算矩阵乘、能训练，因为 SASS 都在；如果代码直接调了 13.1 才有的驱动侧入口（例如某些 graph 或 memory pool 的新接口），那一处返回 36。

**规则三：forward compatibility——跨大版本，旧驱动跑新 Toolkit，需要 `cuda-compat` 包，仅数据中心 GPU。** 驱动 570（或更早的 535）想跑 CUDA 13.x，或驱动 470 想跑 CUDA 12.x，minor version compatibility 不覆盖。NVIDIA 提供 `cuda-compat-<major>-<minor>` 包（如 `cuda-compat-13-0`、`cuda-compat-13-1`），把一份**新版本的用户态驱动库**——`libcuda.so`、`libnvidia-ptxjitcompiler.so`、`libnvidia-nvvm.so`——装到 `/usr/local/cuda-<ver>/compat/`，让新的用户态驱动库配合旧的内核驱动工作。限制（以 NVIDIA 文档为准）：只支持数据中心 GPU（Tesla / NVIDIA 数据中心品牌，不含 GeForce、大部分 RTX 工作站卡）；旧驱动必须来自被支持的分支（通常是 LTSB 分支，如 470、535 等）；某些需要内核驱动配合的新功能不可用。

例子：驱动 570（原生 CUDA 12.8）的数据中心节点上跑 `nvidia/cuda:13.1.2-runtime` 镜像——镜像的 base 层带 `cuda-compat-13-1`，Container Toolkit 把 compat 目录加入 `ldconfig`（第三章第 1 节），`libcuda.so.590.x` 取代宿主机挂进来的 `libcuda.so.570.x`，程序按 CUDA 13.1 运行。同样的镜像在 GeForce 卡上：compat 库拒绝加载，回到 `cudaErrorInsufficientDriver`（35）。

### 3. 怎么查

| 要查什么 | 命令 | 读法 |
|---|---|---|
| 节点驱动版本、驱动原生支持的最高 CUDA | `nvidia-smi`（宿主机或容器内） | 左上 `Driver Version: 580.65.06`；右上 `CUDA Version: 13.0`。后者是第 2 层的上限，不是 Toolkit |
| 驱动版本（脚本用） | `nvidia-smi --query-gpu=driver_version --format=csv,noheader`；或 `cat /proc/driver/nvidia/version` | 第 2 层与第 1 层同版本，`/proc` 那个是内核模块报的 |
| 镜像里 PyTorch 编译用的 Toolkit | `python -c "import torch; print(torch.version.cuda)"` | 第 3 层。`13.1` 表示 cudart 13.1；与 `nvidia-smi` 的 `CUDA Version` 比较，判断落在哪条规则 |
| Runtime 实际看到的驱动能力 | `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_capability())"`；C 里是 `cudaDriverGetVersion()` vs `cudaRuntimeGetVersion()` | `is_available()` 为 `False` 且 stderr 有 `The NVIDIA driver on your system is too old (found version 12080)`，是规则二/三都没满足 |
| 容器里生效的是宿主机驱动还是 compat 库 | `ldconfig -p \| grep libcuda.so`；`ls /usr/local/cuda/compat/` | compat 生效时 `libcuda.so.1` 指向 `/usr/local/cuda/compat/libcuda.so.590.*` 而不是 `/usr/lib/x86_64-linux-gnu/libcuda.so.570.*` |
| compat 包版本 | `dpkg -l \| grep cuda-compat` 或 `rpm -qa \| grep cuda-compat` | 包名 `cuda-compat-13-1`，版本号是其中 `libcuda.so` 的驱动版本 |
| GPU 是否数据中心品牌 | `nvidia-smi --query-gpu=name --format=csv,noheader`；或看 Toolkit 的 `NVIDIA_REQUIRE_CUDA` 判定结果 | 官方 CUDA 镜像的 `NVIDIA_REQUIRE_CUDA` 里含 `brand=tesla,driver>=570,driver<571` 这类子句，就是为 forward compat 留的口子 |

Table: 驱动与 CUDA 版本的查法

### 4. 为什么 PyTorch wheel 带 CUDA Runtime 不带驱动

`pip install torch` 装下来的除了 `torch` 还有十来个 `nvidia-*-cu12` 包：`nvidia-cuda-runtime-cu12`（cudart）、`nvidia-cudnn-cu12`、`nvidia-cublas-cu12`、`nvidia-nccl-cu12`、`nvidia-nvjitlink-cu12`…… 加起来 2–3 GB。它们是第 3、4 层。wheel **不带** `libcuda.so`，因为：

- 第 2 层必须与第 1 层同版本，而 wheel 不知道你的内核驱动是什么；
- 第 2 层是 NVIDIA 驱动包的一部分，许可与分发方式和 Toolkit 不同；
- 第 2 层通过 `ldconfig` 从系统路径找。容器里这条路径由 Container Toolkit 铺好——它把宿主机的 `libcuda.so.580.x` 挂到容器的 `/usr/lib/x86_64-linux-gnu/` 并跑一次 `ldconfig`。

所以"镜像里 CUDA 13.1"和"节点驱动 580"这两个数字分别由两个不相关的过程决定，兼容规则是它们之间唯一的契约。`torch.version.cuda`、`nvidia-smi` 的 `CUDA Version`、`nvcc --version` 三个数字互不相同是正常的，分别是第 3 层、第 2 层上限、以及构建时的 Toolkit。

> [!NOTE] Java 经验参照：依赖都在包里，换台机器也一样跑
>
> fat jar 把依赖全部固化，容器镜像又把整个用户态固化，"在我机器上能跑"在 JVM 世界基本被消灭了——镜像一样，行为就一样。GPU 这一层**故意**少了一块：`libcuda.so` 不在镜像里，它属于宿主机驱动，运行时才挂进去。于是同一个镜像在两台机器上的行为可以不同，差别由一个镜像作者看不到的数字决定。所以这一层没有"打包一次到处跑"，只有一条**跨越镜像边界的版本契约**（本章三条兼容规则），以及一个负责在运行时把宿主机那一块补进来的组件（下一章的 Container Toolkit）。排障时第一步不是看镜像，是把两边的版本都打出来。

### 5. 核心问题的三个组合

把三条规则连成一棵决策树——输入是节点的驱动 D（`nvidia-smi` 的 `Driver Version` 与右上角 `CUDA Version` 上限）和镜像的 Toolkit T（`torch.version.cuda`），沿着判断走到叶子就是结果与对应的错误码：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：驱动 D 与 Toolkit T 的兼容决策树：向后兼容无条件能跑，同大版本走 minor version compatibility，否则靠 cuda-compat 包
flowchart TB
    IN["<b>输入</b><br/>• 驱动 D（nvidia-smi 的 Driver Version，CUDA Version 上限）<br/>• Toolkit T（torch.version.cuda / cudaRuntimeGetVersion）"]
    Q1{"D 原生支持的 CUDA 版本 ≥ T ?"}
    R1["<b>规则一：向后兼容</b><br/>无条件能跑"]
    Q2{"同一 CUDA 大版本，且<br/>D ≥ 该大版本基线 ?<br/>11.x 450.80.02 / 12.x 525.60.13 / 13.x 580.65.06"}
    R2["<b>规则二：minor version compatibility</b><br/>能跑，kernel 走 SASS"]
    R2a["<b>例外一：只带 PTX 靠 JIT</b><br/>cudaErrorUnsupportedPtxVersion (222)"]
    R2b["<b>例外二：调用 T 新增的驱动侧 API</b><br/>cudaErrorCallRequiresNewerDriver (36)"]
    Q3{"数据中心 GPU，且 D 在受支持分支，<br/>且镜像含 cuda-compat-T ?"}
    R3["<b>规则三：forward compatibility</b><br/>• compat 的 libcuda.so 经 ldconfig 生效<br/>• ldconfig -p 指向 /usr/local/cuda/compat/"]
    R4["<b>不能跑</b><br/>• 容器创建期：NVIDIA_REQUIRE_CUDA 拒绝（unsatisfied condition）<br/>• 绕过后：cudaErrorInsufficientDriver (35)，is_available() 为 False"]
    IN --> Q1
    Q1 -->|"是"| R1
    Q1 -->|"否"| Q2
    Q2 -->|"是"| R2
    R2 -.-> R2a
    R2 -.-> R2b
    Q2 -->|"否（跨大版本或低于基线）"| Q3
    Q3 -->|"是"| R3
    Q3 -->|"否"| R4
    classDef ok fill:#e6f4ea,stroke:#2e7d32;
    classDef warn fill:#fff8e1,stroke:#f9a825;
    classDef bad fill:#fdecea,stroke:#c62828;
    classDef q fill:#e3f2fd,stroke:#1565c0;
    class R1,R2,R3 ok;
    class R2a,R2b warn;
    class R4 bad;
    class Q1,Q2,Q3 q;
```

| 组合 | 适用规则 | 结果 |
|---|---|---|
| 驱动 580 + CUDA 13.1 的 PyTorch，常规使用 | 规则二（13.x 基线 580.65.06 ≤ 580） | **能跑**。`torch.cuda.is_available()` 为 `True`，kernel 走 SASS。`nvidia-smi` 仍显示 `CUDA Version: 13.0`，这不是错 |
| 驱动 580 + CUDA 13.1 的 PyTorch + 代码调用 13.1 新增的驱动侧 API | 规则二不覆盖新入口 | **那一处调用失败**：`cudaErrorCallRequiresNewerDriver`（36）。其余功能正常。解法是把驱动升到 13.1 对应的 ≥ 590.44.01，或在数据中心 GPU 上装 `cuda-compat-13-1` 转入规则三——compat 的 `libcuda.so` 是 13.1 对应的 590 驱动，新入口就有了 |
| 驱动 570 + CUDA 13.x 的 PyTorch | 规则二不适用（570 < 580.65.06，跨大版本）；只剩规则三 | **数据中心 GPU + 镜像含 `cuda-compat-13-x` + 570 是受支持分支**：能跑，容器内 `ldconfig -p` 看到 `libcuda.so` 来自 `/usr/local/cuda/compat/`。**其他情况**：容器启动阶段被 Toolkit 的 `NVIDIA_REQUIRE_CUDA` 检查拒绝（`unsatisfied condition: cuda>=13.1`），或绕过检查后 `cudaErrorInsufficientDriver`（35）、`torch.cuda.is_available()` 为 `False` |

Table: 核心问题三个组合的兼容结果

三个组合的差别落在一个地方：容器里最终生效的是哪一份 `libcuda.so`。第三行按有没有可用的 compat 库分成两列画：

![核心问题的四种情形：容器里生效的是哪一份 libcuda，决定能不能跑](/img/in-post/gpu-in-containers-three-combinations.svg)

**说明**：

- **前两列是同一套栈。**`libcudart` 13.1 调用的是宿主机挂入的 `libcuda.so.580.x`。580 满足 13.x 的基线，常规调用都能跑；13.1 新增的驱动侧入口在 580 的库里不存在，只有那一处返回 36。
- **第三列换掉的是中间那一格。**镜像里的 `cuda-compat-13-1` 带一份 590 的 `libcuda.so`，它取代宿主机挂入的 570 那份，再去配 570 的内核驱动。这只在数据中心 GPU、受支持的驱动分支上成立。
- **第四列的链在中间断开。**570 的 `libcuda.so` 不满足 13.x 的基线，又没有 compat 库可换：Toolkit 在创建容器时拒绝，绕过检查则运行时返回 35。

第三行不是假设的边角情况，而是 2026 年最常见的坑：PyTorch 从 2.11 起 PyPI 默认 wheel 切到 CUDA 13.0，驱动停在 5xx 且 < 580 的集群（570、550、535 都一样）只要 `pip install torch` 就直接落到规则三——不是数据中心 GPU、或镜像里没有 `cuda-compat-13-x`，就是上面那两个报错。第九章练手项目的 `mismatch/Dockerfile` 就用这个组合复现两种报错。

## 三、Container Toolkit：把驱动注入容器

Container Toolkit 是"注入边界"的执行者。它以 NVIDIA Container Toolkit v1.20.0 为准，`cmd/` 下与本篇相关的是四个可执行文件（另有 `nvidia-ctk-installer` 等）：`nvidia-container-runtime`（OCI runtime 包装器）、`nvidia-container-runtime-hook`（prestart hook）、`nvidia-cdi-hook`（CDI spec 里引用的 hook）、`nvidia-ctk`（命令行工具，含 `cdi generate`、`runtime configure`）。配置文件是 `/etc/nvidia-container-runtime/config.toml`，结构定义在 `api/config/v1/config.go` 的 `Config`。

### 1. legacy 路径：prestart hook

`nvidia-container-runtime` 不是一个完整的容器运行时，它包装 `runc`（或 `crun`）：接到 `create` 命令时读取 OCI spec，按需修改后交给真正的 runtime。`internal/runtime/runtime_factory.go` 的 `newSpecModifier` 按 `nvidia-container-runtime.mode` 决定怎么改。legacy 模式的改法在 `internal/modifier/stable.go` 的 `stableRuntimeModifier.Modify`：往 `spec.Hooks.Prestart` 追加一条 `nvidia-container-runtime-hook prestart`。

容器创建到 prestart 阶段，hook 被调用（`cmd/nvidia-container-runtime-hook/main.go` 的 `doPrestart`），它读容器的环境变量，拼出一条 `nvidia-container-cli configure` 命令：`--device=<NVIDIA_VISIBLE_DEVICES 解析结果>`、`--compute` / `--utility` 等能力开关、`--require=<NVIDIA_REQUIRE_* 的每一条>`、`--pid=<容器 init 进程 pid>`、`--ldconfig=@/sbin/ldconfig`。`nvidia-container-cli`（来自 libnvidia-container，C 实现，不在本仓库）进入容器的 mount namespace，做四件事：

1. 创建 `/dev/nvidia0`…`/dev/nvidiactl`、`/dev/nvidia-uvm`、`/dev/nvidia-uvm-tools` 设备节点并写 cgroup device 白名单；
2. 把宿主机驱动包里的用户态库按能力集挑出来 bind mount 进容器：`compute` 对应 `libcuda.so`、`libnvidia-ptxjitcompiler.so` 等，`utility` 对应 `nvidia-smi`、`libnvidia-ml.so`；
3. 检查 `--require` 条件；
4. 在容器 rootfs 内运行 `ldconfig`，让 `libcuda.so.1` 的符号链接和 ld cache 指向刚挂进来的库。

按时间看这条调用链：

1. OCI spec 只在 `create` 之前被改过一次（只加了一条 hook），真正的注入发生在 `runc` 已经建好 namespace、尚未 exec 容器进程的 prestart 窗口里。
2. `--require` 检查失败表现为"容器起不来"而不是 CUDA 报错，是因为它在 hook 里就返回了非零退出码。

```mermaid
%% 图：legacy 路径的 prestart hook 时序：nvidia-container-runtime 只往 OCI spec 加一条 hook，注入发生在 runc 建好 namespace 之后的 prestart 窗口
sequenceDiagram
    participant CD as containerd（RuntimeClass nvidia）
    participant NCR as nvidia-container-runtime
    participant RUNC as runc
    participant HOOK as nvidia-container-runtime-hook
    participant CLI as nvidia-container-cli
    CD->>NCR: create（OCI spec，含 Pod 的环境变量）
    NCR->>NCR: stableRuntimeModifier.Modify 追加 prestart hook
    NCR->>RUNC: create（改过的 spec）
    RUNC->>RUNC: 建 namespace、挂 rootfs、fork init 进程（暂停）
    RUNC->>HOOK: prestart（stdin 传容器 state，含 init pid）
    HOOK->>HOOK: doPrestart 读 NVIDIA_VISIBLE_DEVICES / DRIVER_CAPABILITIES / REQUIRE_*
    HOOK->>CLI: configure --device=… --compute --utility --require=… --pid=… --ldconfig=…
    CLI->>CLI: setns 进入容器的 mount namespace
    Note over CLI: 1 建 /dev/nvidia* 节点，写 cgroup device 白名单
    Note over CLI: 2 bind mount 宿主机 libcuda.so / libnvidia-ml.so / nvidia-smi
    Note over CLI: 3 检查 --require，不满足则报 unsatisfied condition
    Note over CLI: 4 在 rootfs 内跑 ldconfig，/usr/local/cuda/compat 加入搜索路径
    CLI-->>HOOK: 退出码
    HOOK-->>RUNC: 退出码（非 0 则 create 失败，Pod 事件 CreateContainerError）
    RUNC->>RUNC: 恢复 init 进程，exec 容器入口
    RUNC-->>CD: 容器 Running
```

第四步是 forward compatibility 在容器里生效的地方：`api/config/v1/runtime.go` 的 `legacyModeConfig.CUDACompatMode`（`cuda-compat-mode`）默认 `ldconfig`，把 `/usr/local/cuda/compat` 加进 `ldconfig` 的搜索路径；如果镜像的 compat 目录里 `libcuda.so` 比宿主机的新，ld cache 就指向它。其余取值：`mount`（由 `nvidia-container-cli` 直接挂载 compat 库）、`hook`（由 nvidia-container-runtime 加一条 `enable-cuda-compat` hook，`internal/discover/hooks.go` 的 `EnableCudaCompatHook`，CDI 路径用的也是这条 hook）与 `disabled`（关闭）；见 `cmd/nvidia-container-runtime-hook/hook_config.go` 的 `nvidiaContainerCliCUDACompatModeFlags` 与 `internal/modifier/gated.go`。

### 2. 三个环境变量

hook 路径的全部输入都是容器的环境变量，定义在 `internal/config/image/envvars.go`：

- **`NVIDIA_VISIBLE_DEVICES`**：给这个容器哪些 GPU。取值是 GPU 索引（`0,1`）、UUID（`GPU-fef8089b-…`）、`all` 或 `none`（以及 MIG 设备 `MIG-GPU-…`）。device plugin 的 `Allocate` 默认就通过这个变量传递分配结果（第四章第 3 节）。config.toml 里 `accept-nvidia-visible-devices-envvar-when-unprivileged`（`Config.AcceptEnvvarUnprivileged`）决定非特权容器设这个变量是否被接受——K8s 场景下它是一个安全阀：设为 `false` 后，用户 Pod 自己写 `NVIDIA_VISIBLE_DEVICES=all` 绕过 device plugin 分配的做法就失效了，但 device plugin 也必须改用 volume-mounts 或 CDI 策略传递设备列表。
- **`NVIDIA_DRIVER_CAPABILITIES`**：挂哪些驱动库。`internal/config/image/capabilities.go` 定义了 `compute`、`utility`、`graphics`、`video`、`display`、`ngx`、`compat32`、`all`；默认 `DefaultDriverCapabilities` 是 `utility,compute`。训练和推理只需要默认值；要用 NVENC 解码视频数据集就加 `video`。`nvidia/cuda` 官方镜像在 Dockerfile 里设了 `NVIDIA_DRIVER_CAPABILITIES=compute,utility`。
- **`NVIDIA_REQUIRE_CUDA`**（及所有 `NVIDIA_REQUIRE_*`）：容器对宿主机的要求，`internal/config/image/cuda_image.go` 的 `CUDA.GetRequirements` 收集它们传给 `--require`。`nvidia/cuda:13.1.2-*` 镜像里的值形如 `cuda>=13.1 brand=unknown,driver>=535,driver<536 brand=tesla,driver>=535,driver<536 … brand=tesla,driver>=570,driver<571 … brand=tesla,driver>=580,driver<581`——第一段要求驱动原生支持 13.1，后面每段是"品牌 X 且驱动在 forward-compat 支持的分支内"的例外（570 节点就是靠 `driver>=570,driver<571` 这一段放行的）。检查不通过时 `nvidia-container-cli` 报 `requirement error: unsatisfied condition: cuda>=13.1`（Go 侧对应实现见 `internal/requirements/constraints/binary.go` 的 `binary.Assert`），容器创建失败，`kubectl describe pod` 里是 `CreateContainerError` 或 `RunContainerError`。`NVIDIA_DISABLE_REQUIRE=1` 可以跳过这个检查——只用于把报错从"容器起不来"推后到"CUDA 初始化失败"，方便看清 Runtime 的错误码，不是修复。

### 3. CDI：把注入变成一份声明

Container Device Interface 是 CNCF 下的容器设备规范：一份 JSON/YAML 文件（放在 `/etc/cdi/` 或 `/var/run/cdi/`）描述每个设备名对应的设备节点、挂载、环境变量和 hook；容器运行时（containerd 1.7 起支持、2.0 起默认开启；CRI-O 1.28 起支持）在创建容器时按名字把这些内容并入 OCI spec，**不需要 vendor 的 runtime 包装器**。

`nvidia-ctk cdi generate`（`cmd/nvidia-ctk/cdi/generate/generate.go`）扫描宿主机驱动生成这份文件：

```bash title="nvidia-ctk cdi generate 及关键参数"
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
# 关键参数（v1.20.0 默认值）：
#   --vendor nvidia.com  --class gpu          → 设备名 nvidia.com/gpu=0、nvidia.com/gpu=GPU-<uuid>、nvidia.com/gpu=all
#   --device-name-strategy index,uuid         → 每张卡同时生成索引名和 UUID 名
#   --mode auto                               → nvml / csv（Tegra）/ wsl 自动判断
#   --nvidia-cdi-hook-path                    → 不指定时在 PATH 里找 nvidia-cdi-hook
nvidia-ctk cdi list                          # 列出可用设备名
```

生成的 spec 里每个设备包含 `/dev/nvidia<N>` 的 deviceNodes、`containerEdits` 里的库文件 mounts，以及 `nvidia-cdi-hook` 的 `update-ldcache`、`create-symlinks`、`enable-cuda-compat` 等 hook（hook 名列表在 `internal/discover/hooks.go`）。之后容器请求设备只需在 CRI 层给出 `nvidia.com/gpu=0`——device plugin 的 `cdi-cri` 策略正是这样做的（第四章第 3 节；它另行生成一份 vendor 为 `k8s.device-plugin.nvidia.com` 的 spec，设备名形如 `k8s.device-plugin.nvidia.com/gpu=GPU-<uuid>`，见插件的 `internal/cdi/cdi.go`）。

![一份 CDI spec 怎样并进容器的 OCI spec](/img/in-post/gpu-in-containers-cdi-spec.svg)

**说明**：

- spec 分两层：`devices[]` 里每个设备名有自己的 `containerEdits`，3 号卡那份只有 `/dev/nvidia3`；顶层的 `containerEdits` 是选中任何设备都会带上的控制设备、驱动库挂载和 hook。
- 运行时按 CRI 请求里的设备名 `nvidia.com/gpu=3` 找到这两份，把 `deviceNodes` 并进 `linux.devices[]`、`mounts` 并进 `mounts[]`、`hooks` 按 `hookName` 并进 `hooks.createContainer[]`。
- 驱动库的挂载路径里带着驱动版本（`libcuda.so.580.x`）。驱动升级后不重新生成 spec，挂进容器的就是一个已经不存在的文件，这就是本篇开头那张寿命表里"会过期"的那一行。

Toolkit 自身也能消费 CDI：`nvidia-container-runtime.mode = "cdi"` 时，`internal/modifier/cdi.go` 按 `modes.cdi.spec-dirs`（`cdiModeConfig.SpecDirs`）读 spec 并修改 OCI spec，注解前缀 `modes.cdi.annotation-prefixes` 默认 `cdi.k8s.io/`。v1.20.0 的 `mode = "auto"` 在有 NVML 的平台上解析为 `jit-cdi`（`internal/info/auto.go` 的 `modeResolver.ResolveRuntimeMode`，默认 `JitCDIRuntimeMode`）：不读磁盘上的 spec 文件，而是在每次容器创建时**即时生成**等价的 CDI 编辑并应用——行为与 CDI 一致，但不依赖 `nvidia-ctk cdi generate` 的产物是否过期。

### 4. hook 与 CDI 的对照

| | legacy hook | CDI（含 jit-cdi） |
|---|---|---|
| 谁改 OCI spec | `nvidia-container-cli` 在 prestart 阶段进入容器 namespace 直接操作 | 容器运行时（或 nvidia-container-runtime）在创建前按声明修改 spec |
| 输入 | 环境变量 `NVIDIA_VISIBLE_DEVICES` 等 | 设备名 `nvidia.com/gpu=<idx/uuid>`，经 CRI 字段或 `cdi.k8s.io/*` 注解 |
| 是否需要 vendor runtime | 需要 `nvidia-container-runtime` 作为 containerd 的 runtime handler | 原生 CDI 不需要；jit-cdi 仍走 nvidia-container-runtime |
| 安全性 | 环境变量可被 Pod 自己设置，需 `accept-nvidia-visible-devices-envvar-when-unprivileged=false` 配合 | 设备名由 kubelet 传，Pod 无法自设 |
| 可审计性 | 注入内容隐含在 `nvidia-container-cli` 的逻辑里 | spec 文件可读、可 diff、可版本化 |
| 与 DRA 的关系 | DRA 不用它 | DRA 的 `NodePrepareResources` 返回的就是 CDI 设备名（第五章第 3 节） |

Table: legacy hook 与 CDI 的对照

GPU Operator v26.7.0 的 `cdi.enabled` 默认 `true`（`api/nvidia/v1/clusterpolicy_types.go` 的 `CDIConfigSpec.Enabled`），它把 Toolkit 配成 CDI 模式、把 device plugin 的 `deviceListStrategy` 配成 `cdi-annotations,cdi-cri`（`controllers/object_controls.go` 的 `transformDevicePluginCtrForCDI`）。Operator 默认走 CDI，DRA 只走 CDI。

## 四、device plugin：让 kubelet 数得清 GPU

### 1. v1beta1 gRPC 接口

device plugin 是 kubelet 的一个扩展点：任何进程只要实现 `DevicePlugin` gRPC 服务并到 kubelet 注册，就能让节点上报一种扩展资源。接口定义在 `staging/src/k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1/api.proto`（Kubernetes v1.37.0 里是 `v1beta1`，`constants.go` 的 `Version = "v1beta1"`），两个 service：

- **service Registration                       kubelet 提供，socket 在 /var/lib/kubelet/device-plugins/kubelet.sock**
  - **rpc Register(RegisterRequest)**：插件启动后调用：version、endpoint（自己的 socket 名）、resource_name（如 nvidia.com/gpu）、options
- **service DevicePlugin                       插件提供，socket 在 /var/lib/kubelet/device-plugins/<endpoint>**
  - **rpc GetDevicePluginOptions**：返回 DevicePluginOptions：pre_start_required、get_preferred_allocation_available
  - rpc ListAndWatch(Empty) → stream 设备列表流：每个 Device 有 ID、health（"Healthy"/"Unhealthy"）、topology（NUMA 节点）。状态变化就重发整个列表
  - **rpc GetPreferredAllocation**：kubelet 在分配前询问："可用集合里选 N 个，你偏好哪几个？"结果只是建议
  - **rpc Allocate(AllocateRequest)**：容器创建时调用：给定 devices_ids，返回 ContainerAllocateResponse——envs、mounts、devices、annotations、cdi_devices
  - **rpc PreStartContainer**：可选，容器启动前做设备初始化（重置等）

kubelet 侧的实现在 `pkg/kubelet/cm/devicemanager/manager.go` 的 `ManagerImpl`：`PluginConnected` 处理注册，`PluginListAndWatchReceiver` → `genericDeviceUpdateCallback` 维护 `healthyDevices` / `unhealthyDevices` 两个集合并生成 `GetCapacity` 上报给节点状态；Pod 准入时 `Allocate` → `allocateContainerResources` → `devicesToAllocate` 从健康集合里挑设备，先经 Topology Manager 的 NUMA 亲和过滤（`filterByAffinity`），再调 `callGetPreferredAllocationIfAvailable` 征求插件意见，最后调插件的 `Allocate` 拿注入指令；`GetDeviceRunContainerOptions` 在创建容器时把这些指令并入 CRI 请求。分配结果写入 checkpoint 文件（`checkpointFile`）以便 kubelet 重启后恢复。

![一张卡转 Unhealthy 前后的设备集合、节点状态与 checkpoint](/img/in-post/gpu-in-containers-device-manager-state.svg)

**说明**：

- `available` 不是 `ManagerImpl` 的字段，是 `devicesToAllocate` 现算的 `healthyDevices` − `allocatedDevices`；
- `capacity` 是健康与不健康两个集合之和，保持 8；`allocatable` 只数 `healthyDevices`，从 8 变 7；
- `GPU-3` 仍在 `allocatedDevices` 里，checkpoint 的 `PodDeviceEntries` 也没动，所以 Pod P 不受影响；
- `RegisteredDevices` 只存健康设备的 ID，kubelet 重启时只用到它的资源名：两个集合先置空，等插件重新注册。

插件侧和 kubelet 侧合起来是一次完整的生命周期：

- 只有 `Register` 是插件主动调 kubelet，其余五个方法都是 kubelet 调插件；
- `ListAndWatch` 是一条常驻的流，`Allocate` 才是每个容器创建时发生一次的调用；
- 调度器在整条链上只看到一个整数。

```mermaid
%% 图：device plugin v1beta1 的一次完整生命周期：只有 Register 是插件主动调 kubelet，ListAndWatch 是常驻流，Allocate 每容器一次
sequenceDiagram
    participant P as nvidia-device-plugin
    participant K as kubelet device manager
    participant A as API server 与调度器
    participant C as containerd
    P->>P: NVML 枚举 GPU，按 migStrategy / sharing 生成 ResourceManager
    P->>K: Register(version=v1beta1, endpoint=nvidia-gpu.sock, resource=nvidia.com/gpu)
    K->>P: GetDevicePluginOptions
    P-->>K: getPreferredAllocationAvailable=true
    K->>P: ListAndWatch（长连接流）
    P-->>K: 全部设备：GPU-uuid0 Healthy … GPU-uuid7 Healthy
    K->>A: 节点状态 capacity / allocatable nvidia.com/gpu=8
    Note over A: 调度器只做整数减法（NodeResourcesFit），选定节点
    A->>K: Pod 绑定到本节点，请求 nvidia.com/gpu=2
    K->>K: devicesToAllocate 从健康集合出发，filterByAffinity 按 NUMA 过滤
    K->>P: GetPreferredAllocation(available, size=2)
    P-->>K: alignedAlloc 按 NVLink 拓扑挑 2 张（仅建议）
    K->>P: Allocate(devices_ids)
    P-->>K: envs NVIDIA_VISIBLE_DEVICES=GPU-uuid… 或 cdi_devices k8s.device-plugin.nvidia.com/gpu=GPU-uuid…
    K->>K: 写 checkpoint
    K->>C: CreateContainer（env / annotations / CDI 设备名并入 CRI 请求）
    Note over C: Container Toolkit 或原生 CDI 注入设备与驱动库（第三章）
    loop 健康状态变化
        P-->>K: 重发 ListAndWatch 列表（某卡 Unhealthy）
        K->>A: allocatable 减 1（已在用这张卡的 Pod 不驱逐）
    end
```

这个模型里 kubelet 只知道三件事：**资源名、每个设备的 ID 字符串、健康与否**。调度器知道的更少：只有 `status.allocatable` 里的一个整数。

### 2. NVIDIA 插件怎么上报 `nvidia.com/gpu`

NVIDIA k8s-device-plugin v0.20.0 的入口在 `cmd/nvidia-device-plugin/main.go`，配置结构 `api/config/v1/config.go` 的 `Config`（`version` / `flags` / `resources` / `sharing` / `imex`），可以由命令行、环境变量或 `--config-file` 指定的 ConfigMap 提供。与本篇相关的字段（`api/config/v1/flags.go`）：

| 字段 | 取值 / 默认 | 作用 |
|---|---|---|
| `flags.migStrategy` | `none` \| `single` \| `mixed` | MIG 设备怎么上报（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)展开）；默认 `none` |
| `flags.failOnInitError` | 默认 `true` | 节点没驱动时插件直接退出而不是空转 |
| `flags.nvidiaDriverRoot` | `"/"` 或 `"/run/nvidia/driver"` | 驱动在宿主机的根，GPU Operator 驱动容器用后者 |
| `flags.plugin.deviceListStrategy` | `envvar` \| `volume-mounts` \| `cdi-annotations` \| `cdi-cri`（可多选） | `Allocate` 用什么方式传设备列表；默认 `envvar` |
| `flags.plugin.deviceIDStrategy` | `uuid` \| `index` | `NVIDIA_VISIBLE_DEVICES` 里放 UUID 还是索引；默认 `uuid` |
| `flags.plugin.passDeviceSpecs` | 默认 `false` | `Allocate` 是否直接返回 `/dev/nvidia*` 的 `DeviceSpec` |
| `flags.plugin.sharedDevicesAllocationPolicy` | `distributed` \| `packed` | 共享/MIG 设备的偏好分配策略 |
| `sharing.timeSlicing` / `sharing.mps` |  | 把一张卡上报为 N 个副本（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)） |
| `resources.gpus[]` / `resources.mig[]` |  | 按型号模式改资源名（如 `nvidia.com/a100` 与 `nvidia.com/h100` 分开上报） |

Table: device plugin 的相关 flags

资源名的前缀 `nvidia.com` 定义在 `api/config/v1/consts.go` 的 `ResourceNamePrefix`，默认资源 `nvidia.com/gpu`。`internal/rm/nvml_manager.go` 的 `NewNVMLResourceManagers` 用 NVML 枚举设备，按 `migStrategy` 与 `sharing` 配置生成一个或多个 `ResourceManager`，每个对应一个资源名；`internal/plugin/server.go` 为每个资源起一个 `nvidiaDevicePlugin`，`Register` 时声明 `GetPreferredAllocationAvailable: true`，`ListAndWatch` 首次发送全部设备，之后在健康状态变化时重发。

`GetPreferredAllocation` 的实现（`internal/rm/nvml_manager.go` 的 `getPreferredAllocation`）：如果可用设备都是完整 GPU、没有副本，走 `alignedAlloc`——调用 `gpuallocator` 库按 NVLink / PCIe 拓扑挑一组互连最好的卡（`NewBestEffortPolicy`）；否则按 `sharedDevicesAllocationPolicy` 用 `internal/rm/allocate.go` 的 `greedyAlloc` 在副本之间做 distributed 或 packed 分配。这是 device plugin 模型下唯一的"拓扑感知"——**节点内**、**分配时**、**建议性**的。调度器选节点时对此一无所知。

### 3. Allocate 返回什么

`internal/plugin/server.go` 的 `getAllocateResponse` 按 `deviceListStrategy` 组装响应：

- `envvar`（默认）：`Envs["NVIDIA_VISIBLE_DEVICES"] = "GPU-uuid1,GPU-uuid2"`，交给 Container Toolkit 的 hook 路径；
- `volume-mounts`：把设备列表编码成挂载路径（`/var/run/nvidia-container-devices/<id>`），配合 Toolkit 的 `accept-nvidia-visible-devices-as-volume-mounts`，用于禁用了环境变量方式的安全加固场景；
- `cdi-annotations`：`Annotations["cdi.k8s.io/nvidia-device-plugin_<响应 uuid>"] = "k8s.device-plugin.nvidia.com/gpu=GPU-uuid1,…"`，由 nvidia-container-runtime 的 CDI 模式解析；
- `cdi-cri`：填 `CdiDevices`，即 `api.proto` 里 `ContainerAllocateResponse.cdi_devices`，kubelet 通过 CRI 直接传给支持 CDI 的 containerd / CRI-O，不再需要 nvidia-container-runtime。

![Allocate 响应的五个字段：各由哪种策略填、谁读、容器里多出什么](/img/in-post/gpu-in-containers-allocate-response.svg)

**说明**：

- **一次响应只用一种方式传设备列表**，由 `deviceListStrategy` 决定；`devices` 是另一个开关 `passDeviceSpecs`，可以和前四种叠加。
- **越往下，Toolkit 参与得越少。**`envs` 和 `mounts` 要靠 Toolkit 的 hook 去解释；`annotations` 仍要 nvidia-container-runtime；`cdi_devices` 由容器运行时自己处理。

另有 `passDeviceSpecs=true` 时填 `Devices`（`DeviceSpec` 的 host_path / container_path / permissions），让 kubelet 直接创建设备节点——这对 CPU Manager 静态策略或 `hostPID` 等场景有用。GDRCopy、GDS、MOFED 开关分别加 `NVIDIA_GDRCOPY=enabled` 等环境变量，Toolkit 据此多挂对应的库（[《RDMA 进容器》](/rdma-networking-in-containers.html)再见）。

### 4. 健康检查与 Pending 的读法

`internal/rm/health.go` 的 `checkHealth` 用 NVML 事件订阅 `XidCriticalError`、`DoubleBitEccError`、`SingleBitEccError`：一张卡报了关键 Xid（可通过 `DP_DISABLE_HEALTHCHECKS` 环境变量按 Xid 号忽略，因为有些 Xid 是应用错误而不是硬件故障），插件把它标 `Unhealthy` 并重发 `ListAndWatch`，kubelet 的 `genericDeviceUpdateCallback` 把它从 `healthyDevices` 移走，节点的 `allocatable` 减一。已经在用这张卡的 Pod 不会被驱逐——只是之后不再分给新 Pod。

于是开篇那个 Pending 事件的三种读法：

| 事件 | 原因与排查 |
|---|---|
| `0/4 nodes are available: 1 node(s) had untolerated taint …, 3 Insufficient nvidia.com/gpu` | 没有节点上报过这个资源（插件没装、没注册、`failOnInitError` 退出）<br/>或 `allocatable` 都被占满 / 被健康检查扣光。看 `kubectl describe node` 的 `Capacity` vs `Allocatable` |
| `0/4 nodes are available: 1 node(s) had untolerated taint …, 1 Insufficient nvidia.com/gpu, 2 ...` | 资源存在但数量不够；配合 `kubectl get pods -A -o wide` 看谁占着 |
| Pod `Running` 但容器内 `nvidia-smi` 报 `No devices were found` | 分配成功、注入失败：Toolkit 没装 / `RuntimeClass` 没指到 `nvidia` / `NVIDIA_VISIBLE_DEVICES` 被 Pod 自己覆盖 |

Table: Pending 事件的三种读法

### 5. 三个局限

device plugin 模型有三条边界：

- **只能计数，不能表达属性**。`nvidia.com/gpu: 2` 无法说"要 80 GB 的"或"要 H100"。变通办法是 GFD 打节点标签 + `nodeSelector`（第六章第 2 节），或按型号上报不同资源名（`resources.gpus[]` 的 pattern 重命名）。前者是节点级的，混卡节点无能为力；后者让每种卡型都成为独立配额，碎片化。
- **调度器看不见拓扑**。`GetPreferredAllocation` 只在节点内、在 kubelet 已经选定节点后生效。要 8 张卡全在一个 NVLink 域、要 GPU 与 RDMA 网卡同 PCIe switch，调度器无法保证——它甚至不知道一个节点的 8 张卡是不是"凑得齐"。
- **不能跨 Pod 共享**。一个设备 ID 一旦分给某容器就从可用集合里消失。要让两个 Pod 共用一张卡，只能由插件把一张卡上报成 N 个假设备（`sharing.timeSlicing` 的副本），kubelet 层面看到的仍是 N 个不相关的整数；没有显存或算力的账。

这三条正是 DRA 的设计目标（第五章）。在 device plugin 路径上，GFD 标签（第六章第 2 节）、Volcano / Kueue 的调度扩展（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）、HAMi 的 API 拦截（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）各绕过其中一条。

> [!NOTE] Java 经验参照：接口定好了，实现可以随便换
>
> device plugin 看着就是一个标准的 SPI：实现 gRPC 接口、注册、由宿主调用，厂商各自提供实现——和 JDBC 驱动或 `ServiceLoader` 是同一个形状。不同的地方在数据模型：这个接口能表达的全部信息是**资源名、设备 ID 字符串、健康与否**。换成 Java 的说法，相当于一个资源池接口只有 `register(String name, int count)`，没有属性、没有容量，调用方想说"要 80 GB 显存的那一种"根本无从说起。在自己的代码里遇到这种接口，加个重载或者换个库就完了；这里它是 kubelet 与所有硬件厂商之间的公共契约，改它要走 KEP、要全生态跟进。于是生态里各自绕路——GFD 打标签、调度器插件、API 拦截；DRA 的做法是把接口整个换掉。

## 五、DRA：从计数到属性

### 1. 四个对象

Dynamic Resource Allocation 的 API 是 `resource.k8s.io/v1`，在 Kubernetes v1.37.0 里是 GA（`staging/src/k8s.io/api/resource/v1/types.go`，各类型标注 `introduced=1.34`）。它用四个对象替换"扩展资源整数"：

| 对象 | 谁创建 | 关键字段 |
|---|---|---|
| `ResourceSlice` | 驱动发布 | "这个节点/池里有哪些设备，每个设备有什么属性和容量"<br/>`spec.driver`（如 `gpu.nvidia.com`）、`spec.pool`、`spec.nodeName` / `nodeSelector` / `allNodes`、<br/>`spec.devices[]`：`name`、`attributes{}`（`DeviceAttribute`：`int` / `bool` / `string` / `version` 之一）、`capacity{}`（`DeviceCapacity`：`Quantity`）<br/>可选：`sharedCounters` / `consumesCounters`（可分区设备）、`taints`、`allowMultipleAllocations`（可共享设备） |
| `DeviceClass` | 管理员定义 | "一类设备"：`spec.selectors[].cel.expression` 预筛选（如"驱动是 `gpu.nvidia.com` 且 `type` 是 `gpu`"）、<br/>`spec.config[]` 给驱动的默认参数；`spec.extendedResourceName` 让传统 `nvidia.com/gpu` 请求映射到这个类（v1.37 GA） |
| `ResourceClaim` | 用户申请 | `spec.devices.requests[]`：每个请求 `exactly`{`deviceClassName`, `selectors[]`, `allocationMode`（`ExactCount` \| `All`）, `count`, `capacity`}<br/>或 `firstAvailable[]`（按优先顺序列出多个子请求，取第一个能满足的）<br/>`spec.devices.constraints[]`：`matchAttribute`（多设备的某属性必须相同，如同一 NVLink 域）/ `distinctAttribute`<br/>`status.allocation.devices.results[]`：`driver` / `pool` / `device`，即分到了哪张卡<br/>`status.reservedFor`：哪个 Pod 在用 |
| `ResourceClaimTemplate` | Pod 模板 | `spec.spec` 是一个 `ResourceClaimSpec`；Pod 引用模板时，每个 Pod 实例自动生成一个 `ResourceClaim`，Pod 删除时随之删除 |

Table: DRA 的四个对象

Pod 侧的接法是两处：`spec.resourceClaims[]` 声明（`name` + `resourceClaimName` 或 `resourceClaimTemplateName`），`containers[].resources.claims[]` 引用其中的 `name`——kubelet 的 `pkg/kubelet/cm/dra/manager.go` 的 `Manager.GetResources` 正是遍历 `container.Resources.Claims` 找到该容器要注入的设备。

![DRA 四个对象与 Pod 的字段和互相引用](/img/in-post/gpu-in-containers-dra-objects.svg)

**说明**：

- 取值用的是第 4 节的示例，`gpu-0` 到 `gpu-2` 的 24Gi 与 `gpu-3` 的 80Gi 是假设值；
- `ResourceClaim` 不直接指向 `ResourceSlice` 对象，`results[0]` 用 `driver`、`pool`、`device` 三个值定位到 `devices[]` 里的一项；
- `status.allocation` 记分到了哪张卡，`status.reservedFor` 记哪个 Pod 在用，后者带 Pod 的 `uid`；
- 用模板时，Pod 的 `spec` 只写模板名，生成出来的 claim 名在 `status.resourceClaimStatuses` 里；
- 容器的 `claims[0].name` 引用的是本 Pod `spec.resourceClaims[0].name`，不是 claim 对象的名字。

### 2. CEL 选择器与 capacity

`CELDeviceSelector.Expression`（`types.go` 注释里有完整说明）在每个候选设备上求值，输入对象 `device` 有四个字段：`device.driver`（字符串）、`device.attributes["<域>"].<名>`、`device.capacity["<域>"].<名>`（Quantity）、`device.allowMultipleAllocations`。属性按域前缀分组，所以 NVIDIA 驱动发布的 `gpu.nvidia.com/productName` 写成 `device.attributes['gpu.nvidia.com'].productName`。Quantity 用 `compareTo(quantity('40Gi')) >= 0` 比较——`types.go` 里 `CapacityRequirements` 的注释直接给出了这个写法，并说明 `exactly.capacity.requests` 字段在语义上等价于这样一条 CEL。健壮的表达式应先用 `has()` 或 `.?` 检查属性存在，否则未知字段导致求值错误、整个分配中止。表达式长度上限 10 KiB，求值代价有上限。

`DeviceClass` 的 selectors 与 `ResourceClaim` 请求里的 selectors 是**与**的关系：类做粗筛（"是 NVIDIA 的完整 GPU"），请求做细筛（"显存 ≥ 40Gi"）。

### 3. 调度器与 kubelet 侧

DRA 的核心变化是**分配决定由调度器做**（结构化参数，structured parameters）：调度器读所有 `ResourceSlice`，在 `pkg/scheduler/framework/plugins/dynamicresources/dynamicresources.go` 的 `DynamicResources` 插件里，`PreFilter` 收集 Pod 的 claims 并检查 DeviceClass 存在（`validateDeviceClass`），`Filter` 对每个节点跑分配算法看能否满足全部请求，`Reserve` 暂定结果，`PreBind` 把 `status.allocation` 写回 `ResourceClaim`（`bindClaim`）并把 Pod 加进 `reservedFor`。驱动**不参与调度**，它只负责两件事：发布 `ResourceSlice`，以及在节点上按分配结果准备设备。

节点上，kubelet 的 DRA manager（`pkg/kubelet/cm/dra/manager.go`）在 Pod 启动前调 `PrepareResources`，通过 kubelet plugin gRPC（`staging/src/k8s.io/kubelet/pkg/apis/dra/v1/api.proto` 的 `NodePrepareResources` / `NodeUnprepareResources`）让驱动做节点侧准备，驱动返回每个设备的 `cdi_device_ids`——**DRA 的注入手段就是 CDI**，kubelet 把这些 CDI 设备名放进 CRI 请求，containerd 按驱动为该 claim 写下的 CDI spec（格式同第三章）注入。Pod 结束后 `UnprepareResources` 清理。

与第四章第 1 节的 device plugin 时序对照着看：分配决定从 kubelet 移到了调度器，驱动只在两端出现——开头发布 `ResourceSlice`，结尾把已分配的设备翻译成 CDI 设备名；调度器读的不再是一个整数而是每张卡的属性：

```mermaid
%% 图：DRA 的调度与 kubelet 侧时序：驱动发布 ResourceSlice，调度器按属性求解分配，kubelet 只把已分配设备翻译成 CDI 设备名
sequenceDiagram
    participant D as NVIDIA DRA driver（gpu.nvidia.com）
    participant A as API server
    participant S as kube-scheduler（DynamicResources 插件）
    participant K as kubelet DRA manager
    participant C as containerd
    D->>A: 发布 ResourceSlice（每张卡的 attributes / capacity）
    Note over A: 管理员创建 DeviceClass，用户提交 ResourceClaimTemplate + Pod
    A->>A: 控制器按模板为该 Pod 生成一个 ResourceClaim
    S->>A: 读 ResourceSlice、DeviceClass、ResourceClaim
    S->>S: PreFilter 校验 DeviceClass 存在
    S->>S: Filter 对每个节点跑分配算法（类选择器 AND 请求选择器，constraints）
    S->>S: Reserve 暂定分配结果
    S->>A: PreBind 写 claim.status.allocation（driver / pool / device）与 reservedFor，绑定 Pod
    A->>K: Pod 到本节点
    K->>D: NodePrepareResources(claim)
    D-->>K: cdi_device_ids（k8s.gpu.nvidia.com/claim=claimUID-gpu-3）
    K->>C: CreateContainer（CRI 请求携带 CDI 设备名）
    Note over C: 按 CDI spec 注入设备节点、驱动库与 hook（第三章第 3 节）
    Note over D,K: Pod 结束后 kubelet 调 NodeUnprepareResources 清理
```

与 device plugin 相比，kubelet 的角色从"分配者"退成"执行者"；调度器从"减法器"升为"求解器"。代价是调度器要读的对象多了一个数量级（每节点一到多个 `ResourceSlice`，每 Pod 一个 `ResourceClaim`），调度器的 DRA 插件要为每个候选节点解一次 CEL 约束，调度延迟和 informer 缓存的内存都随之上涨。

### 4. 完整示例：按显存选一张卡

以下三个对象假设集群已部署 NVIDIA DRA driver（驱动名 `gpu.nvidia.com`，GPU Operator v26.7.0 的 `manifests/state-dra-driver/0400_deviceclass-gpu.yaml` 会同时创建名为 `gpu.nvidia.com` 的 DeviceClass，选择器为 `device.driver == 'gpu.nvidia.com' && device.attributes['gpu.nvidia.com'].type == 'gpu'`）。设备的属性名与容量名由驱动定义：k8s-dra-driver-gpu v0.5.0 的 `cmd/gpu-kubelet-plugin/deviceinfo.go` 中 `GpuInfo.Attributes` 发布 `type`、`uuid`、`productName`、`architecture`、`cudaComputeCapability`、`driverVersion` 等属性，`partitions.go` 的 `fullGpuCapacity` 发布容量 `memory`（字节数的 Quantity），完整 GPU 的设备名形如 `gpu-0`。

```yaml title="gpu/dra/deviceclass.yaml"
# mini-platform/gpu/dra/deviceclass.yaml —— 一个只匹配完整 GPU（不含 MIG 实例）的类
apiVersion: resource.k8s.io/v1
kind: DeviceClass
metadata:
  name: gpu-full.mini-platform.io
spec:
  selectors:
  - cel:
      expression: "device.driver == 'gpu.nvidia.com' && device.attributes['gpu.nvidia.com'].type == 'gpu'"
```

```yaml title="gpu/dra/claim.yaml"
# mini-platform/gpu/dra/claim.yaml —— 模板：一张显存不小于 40Gi 的卡；以及使用它的 Pod
apiVersion: resource.k8s.io/v1
kind: ResourceClaimTemplate
metadata:
  name: one-gpu-40gi
  namespace: mini-platform
spec:
  spec:
    devices:
      requests:
      - name: gpu
        exactly:
          deviceClassName: gpu-full.mini-platform.io
          allocationMode: ExactCount
          count: 1
          selectors:
          - cel:
              expression: "device.capacity['gpu.nvidia.com'].memory.compareTo(quantity('40Gi')) >= 0"
---
apiVersion: v1
kind: Pod
metadata:
  name: dra-probe
  namespace: mini-platform
spec:
  restartPolicy: Never
  resourceClaims:
  - name: gpu
    resourceClaimTemplateName: one-gpu-40gi
  containers:
  - name: probe
    image: nvidia/cuda:12.8.1-base-ubuntu24.04
    command: ["nvidia-smi", "--query-gpu=name,memory.total,uuid", "--format=csv"]
    resources:
      claims:
      - name: gpu
```

```bash title="提交 DRA 探针并查看分配结果"
kubectl apply -f gpu/dra/deviceclass.yaml -f gpu/dra/claim.yaml
kubectl -n mini-platform get resourceclaim                      # 自动生成的 claim，名字以 dra-probe-gpu- 开头
kubectl -n mini-platform get resourceclaim -o jsonpath='{.items[0].status.allocation.devices.results}'
# → [{"device":"gpu-3","driver":"gpu.nvidia.com","pool":"node-a","request":"gpu"}]   （形态示意）
kubectl -n mini-platform logs dra-probe                          # nvidia-smi 只看到这一张卡
kubectl get resourceslice -o yaml | grep -A3 "memory:"          # 看驱动发布的容量，与选择器对照
```

要两张卡且在同一 NVLink 域，把 `count: 2` 并加 `constraints: [{requests: [gpu], matchAttribute: gpu.nvidia.com/<域属性名>}]`——v0.5.0 的完整 GPU 设备默认不发布 NVLink 域属性（`FabricManagerPartitioning` 特性门打开时才有 `partition<N>`），属性名以驱动文档为准。这一句在 device plugin 模型里没有任何对应物。

### 5. DRA 对三个局限的回应、v1.37 的特性状态与 NVIDIA driver 的状态

对照第四章第 5 节的三个局限：

- **属性**：`ResourceSlice.spec.devices[].attributes / capacity` + CEL 选择器。按显存、型号、计算能力、驱动版本选卡成为调度期语义，不再靠节点标签近似。
- **拓扑**：`constraints.matchAttribute` 让"多个设备的某属性相同"成为硬约束；`derivedAttributes`（`DeviceDerivedAttribute`，CEL 计算的虚拟属性，v1.37 里是 Alpha）允许跨驱动对齐——例如 GPU 与 RDMA 网卡的 NUMA 节点，changelog 里明确以此为例；`resource.kubernetes.io/numaNode` 成为标准属性名（KEP-6072）。
- **共享**：`allowMultipleAllocations` + `capacity.requestPolicy`（consumable capacity，`DRAConsumableCapacity`）让一个设备被多个 claim 各取一部分容量；`sharedCounters` / `consumesCounters`（`DRAPartitionableDevices`）让 MIG 这类"从同一块物理资源切出的分区"被正确记账——[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)会回到这里。

Kubernetes v1.37.0 里 DRA 各特性的状态（特性门定义在 `pkg/features/kube_features.go`，变更说明在 `CHANGELOG/CHANGELOG-1.37.md`）：

| 特性 | 特性门 | v1.37.0 状态 |
|---|---|---|
| 核心 API（四个对象、CEL 选择器、`matchAttribute`） | `DynamicResourceAllocation` | GA |
| DRA 接管 `nvidia.com/gpu: 1` 这类传统请求（`DeviceClass.extendedResourceName`，kubelet devicemanager 的 `isDRAExtendedResource` 据此放行） | `DRAExtendedResource` | GA |
| 设备污点与容忍 | `DRADeviceTaints` | GA |
| claim 里的设备状态 | `DRAResourceClaimDeviceStatus` | GA |
| 按优先顺序列多个子请求（`firstAvailable`） | `DRAPrioritizedList` | GA |
| 一个设备被多个 claim 各取一部分容量 | `DRAConsumableCapacity` | Beta，默认开启 |
| 分区设备的计数器记账 | `DRAPartitionableDevices` | Beta，默认开启 |
| PodGroup 级 claim（与 gang scheduling 相关） | `DRAWorkloadResourceClaims` | Beta，默认关闭 |
| 派生属性 | `DRADerivedAttributes` | Alpha |
| 兼容性组（`compatibilityGroups`） | `DRADeviceCompatibilityGroups` | Alpha |
| 资源池状态查询 | `DRAResourcePoolStatus` | Alpha |
| 跳过节点侧的准备与清理（`SkipNodeOperations` 字段） | `DRAOptionalNodeOperations` | Alpha |

Table: Kubernetes v1.37.0 的 DRA 特性状态

**说明**：

- 这张表只说 Kubernetes API。按属性选卡、`matchAttribute` 约束、DRA 接管 `nvidia.com/gpu` 请求都是 GA；共享与分区的两个特性是 Beta、默认开启。
- 驱动发布哪些属性是另一回事：k8s-dra-driver-gpu v0.5.0 的完整 GPU 设备默认不发布 NVLink 域属性（第 4 节），"按 NVLink 域约束"要等驱动侧打开对应特性门。
- DRA 设备健康的 gRPC 接口是 v1。

NVIDIA 的 DRA driver（`k8s-dra-driver-gpu`）在 GPU Operator v26.7.0（第六章）里的位置：仓库 `README.md` 的 Roadmap 写着"Integrate NVIDIA's DRA Driver for GPUs as a managed component"；`api/nvidia/v1alpha1/gpucluster_types.go` 定义了 `GPUCluster` CRD（`nvidia.com/v1alpha1`），其 `spec.draDriver`（`DRADriverSpec`）配置 DRA driver 的镜像、`featureGates`、`gpus.kubeletPlugin` 与 `computeDomains`（多节点 NVLink 的 compute domain）；`deployments/gpu-operator/values.yaml` 的 `gpuCluster.deployCR` 默认 `false`、注释标明"experimental"，且与 `clusterPolicy.deployCR` 互斥；`draDriver.version` 默认 `v0.5.0`；`manifests/state-dra-driver/` 会创建 `gpu.nvidia.com`、`mig.nvidia.com`、`vfio.gpu.nvidia.com` 与两个 compute-domain 的 DeviceClass；节点标签多了 `nvidia.com/gpu.deploy.dra-driver`。结论：**device plugin 路径是 v26.7.0 的默认与生产路径，DRA 路径是同一 Operator 内的实验性替代**，两者不能同时启用。生产集群用 device plugin + GFD 标签，DRA 用 `GPUCluster` 在测试集群上验证。

## 六、GPU Operator：ClusterPolicy 驱动的一套组件

### 1. 组件与 ClusterPolicy 字段

前面几章的组件——驱动、Toolkit、device plugin——再加上节点标签、监控和 MIG 管理，每个都是一个 DaemonSet，每个都要和节点的内核、发行版、容器运行时对上。GPU Operator 把它们收进一个 CRD：`nvidia.com/v1` 的 `ClusterPolicy`（集群单例，名字固定 `cluster-policy`），类型在 `api/nvidia/v1/clusterpolicy_types.go` 的 `ClusterPolicySpec`。与本篇相关的字段：

| 字段 | 类型 | 内容 |
|---|---|---|
| `operator` | `OperatorSpec` | `runtimeClass`（默认 `"nvidia"`）、`initContainer`；`defaultRuntime`（`docker` \| `crio` \| `containerd`）已废弃，运行时由 Operator 自动探测 |
| `daemonsets` | `DaemonsetsSpec` | 所有 operand DaemonSet 的公共 `tolerations` / `priorityClassName` / `updateStrategy` |
| `driver` | `DriverSpec` | `enabled`<br/>`repository`/`image`/`version`（默认 `nvcr.io/nvidia/driver:595.91.07`）<br/>`kernelModuleType`（`auto` \| `open` \| `proprietary`）<br/>`usePrecompiled`<br/>`useNvidiaDriverCRD`（用 NVIDIADriver CRD 按节点组管理多版本驱动）<br/>`rdma`<br/>`upgradePolicy` |
| `toolkit` | `ToolkitSpec` | `enabled`<br/>`container-toolkit` 镜像（默认 v1.20.0）<br/>`env`（如 `CONTAINERD_CONFIG`） |
| `devicePlugin` | `DevicePluginSpec` | `enabled`<br/>`k8s-device-plugin` 镜像（默认 v0.20.0）<br/>`config`（`DevicePluginConfig`：ConfigMap 名与默认项，内容即第四章的 `Config`）<br/>`mps` |
| `gfd` | `GPUFeatureDiscoverySpec` | `enabled`；GFD 与 device plugin 同一镜像 |
| `dcgmExporter` | `DCGMExporterSpec` | `enabled`<br/>`dcgm-exporter` 镜像（默认 4.6.0-4.8.3）<br/>`serviceMonitor`（[《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html)） |
| `dcgm` | `DCGMSpec` | 独立 `nv-hostengine`，默认关闭（exporter 内嵌） |
| `mig` | `MIGSpec` | `strategy`：`none` \| `single` \| `mixed`，同时喂给 GFD 与 device plugin |
| `migManager` | `MIGManagerSpec` | `enabled`<br/>`k8s-mig-manager` 镜像（默认 v0.15.0）<br/>`config`（`MIGPartedConfigSpec`）——[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| `cdi` | `CDIConfigSpec` | `enabled`（默认 `true`）：Toolkit 配成 CDI 模式、device plugin 用 `cdi-annotations,cdi-cri` |
| `validator` | `ValidatorSpec` | `operator-validator`：在每个节点上依次验证 `driver` / `toolkit` / `cuda` / `plugin` 是否就绪 |
| `hostPaths` | `HostPathsSpec` | `rootFS`（默认 `/`）、`driverInstallDir`（默认 `/run/nvidia/driver`）、`kubeletRootDir` |
| `nodeStatusExporter`, `gds`, `gdrcopy`, `sandboxWorkloads`, `vgpuManager`, `kataManager`, `ccManager` … |  | 本篇不涉及 |

Table: ClusterPolicySpec 的相关字段

Operator 的 reconcile（`controllers/`）按固定顺序推进各组件的 DaemonSet，每一步等上一步的 validator 通过：驱动容器就绪 → Toolkit 配置好 containerd 并重启它 → device plugin 注册 → GFD 打标签 → DCGM Exporter。任何一步失败，ClusterPolicy 的 `status.state` 停在 `notReady`，`kubectl get clusterpolicy` 一眼可见。

### 2. 节点标签的三个来源

`kubectl get node -o yaml` 里 GPU 节点会有三组标签，来源不同：

**第一组：NFD 的 PCI 标签。** GPU Operator 依赖 Node Feature Discovery（Helm 值 `nfd.enabled: true` 时一并安装），NFD 扫 PCI 总线，给有 NVIDIA 设备（vendor id `10de`）的节点打 `feature.node.kubernetes.io/pci-10de.present=true`。这是"这个节点有 NVIDIA 卡"的唯一硬件级来源。

**第二组：Operator 自己的部署控制标签。** `controllers/state_manager.go` 里，Operator 看到 `pci-10de.present` 后给节点打 `nvidia.com/gpu.present=true`（`commonGPULabelKey`），再打一组 `nvidia.com/gpu.deploy.*=true`：`gpu.deploy.driver`、`gpu.deploy.container-toolkit`、`gpu.deploy.device-plugin`、`gpu.deploy.gpu-feature-discovery`、`gpu.deploy.dcgm-exporter`、`gpu.deploy.mig-manager`、`gpu.deploy.operator-validator` 等（v26.7.0 还有 `gpu.deploy.dra-driver`，见第五章第 5 节）。每个 operand DaemonSet 的 `nodeSelector` 就是对应的 `gpu.deploy.<name>=true`。把某个节点的 `nvidia.com/gpu.deploy.driver` 改成 `false`，驱动容器就从它上面撤走——这是节点级排除和灰度升级的开关。

**第三组：GFD 的属性标签。** GPU Feature Discovery（k8s-device-plugin 仓库 `cmd/gpu-feature-discovery`，标签生成在 `internal/lm/`）用 NVML 读每张卡的属性写成节点标签。`internal/lm/resource.go` 的 `baseLabeler` 与 `NewGPUResourceLabeler` 生成，键名是 `<资源名>.<后缀>`：

| 标签 | 示例值 | 说明 |
|---|---|---|
| `nvidia.com/gpu.product` | `NVIDIA-H100-80GB-HBM3` | 型号，空格替换为 `-`；共享时后缀 `-SHARED` |
| `nvidia.com/gpu.count` | `8` |  |
| `nvidia.com/gpu.memory` | `81559` | MiB |
| `nvidia.com/gpu.family` | `hopper` |  |
| `nvidia.com/gpu.compute.major` / `.minor` | `9` / `0` |  |
| `nvidia.com/gpu.replicas` | `1` | 时间片副本数 |
| `nvidia.com/gpu.sharing-strategy` | `none` \| `time-slicing` \| `mps` |  |
| `nvidia.com/cuda.driver.major/.minor/.rev` | `580` / `65` / `06` | `internal/lm/nvml.go`；另有 `cuda.driver-version.*` 全称版 |
| `nvidia.com/cuda.runtime.major/.minor` | `13` / `0` | 驱动原生支持的 CUDA 上限，与 `nvidia-smi` 右上角一致 |
| `nvidia.com/mig.capable`<br/>`nvidia.com/mig.strategy`<br/>`nvidia.com/mps.capable`<br/>`nvidia.com/gpu.mode` |  |  |
| `nvidia.com/gpu.machine` |  | 机型（`internal/lm/machine-type.go`） |
| `nvidia.com/gfd.timestamp` |  | 本次标签时间 |

Table: GFD 生成的节点标签

MIG 策略为 `mixed` 时资源名变成 `nvidia.com/mig-1g.5gb` 之类，标签前缀随之变为 `nvidia.com/mig-1g.5gb.product` 等（`internal/lm/mig-strategy.go`）。

三组标签不是并列的，而是一条因果链：NFD 的硬件标签触发 Operator 打部署标签，部署标签是各 operand DaemonSet 的 `nodeSelector`，GFD 作为其中一个 operand 跑起来之后才有第三组属性标签；三组里只有第三组是给 Pod 和上层调度器消费的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 264}}}%%
%% 图：节点标签的三个来源是一条因果链：NFD 的硬件标签触发 Operator 打部署标签，operand 起来后 GFD 才给出设备属性标签
flowchart TB
    subgraph src1["来源一：NFD（硬件事实）"]
        NFD["<b>NFD</b><br/>• 扫 PCI 总线，vendor 10de"] --> L1["<b>硬件标签</b><br/>• feature.node.kubernetes.io/pci-10de.present=true"]
    end
    subgraph src2["来源二：GPU Operator（部署控制）"]
        OP["<b>GPU Operator</b><br/>• controllers/state_manager.go"] --> L2["<b>存在标签</b><br/>• nvidia.com/gpu.present=true"]
        OP --> L3["<b>nvidia.com/gpu.deploy.* = true</b><br/>• driver / container-toolkit / device-plugin<br/>• gpu-feature-discovery / dcgm-exporter / mig-manager / operator-validator"]
    end
    subgraph src3["来源三：GFD（设备属性）"]
        GFD["<b>GFD DaemonSet</b><br/>• 用 NVML 读每张卡"] --> L4["<b>设备属性标签（nvidia.com/）</b><br/>• gpu.product / gpu.memory / gpu.count / gpu.family<br/>• cuda.driver.major / cuda.runtime.major / mig.capable …"]
    end
    L1 --> OP
    L3 -->|"作为 operand DaemonSet 的 nodeSelector"| DS["<b>operand DaemonSet</b><br/>• driver → toolkit → device plugin → GFD → DCGM Exporter<br/>• 每步等 validator 通过"]
    DS --> GFD
    L3 -.->|"某项改为 false = 该组件从此节点撤走"| DS
    L4 --> USE1["<b>Pod nodeSelector / nodeAffinity</b><br/>按型号、显存、驱动大版本选节点"]
    L4 --> USE2["<b>Kueue ResourceFlavor</b><br/>• 按标签分池（《AI 任务调度》）"]
    classDef lbl fill:#fff8e1,stroke:#f9a825;
    classDef comp fill:#e3f2fd,stroke:#1565c0;
    classDef use fill:#e6f4ea,stroke:#2e7d32;
    class L1,L2,L3,L4 lbl;
    class NFD,OP,GFD,DS comp;
    class USE1,USE2 use;
```

这组标签是 device plugin 路径上"按属性选卡"的全部手段：Pod 写 `nodeSelector: {nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3}`，或用 `nodeAffinity` 的 `Gt` / `Lt` 表达"`nvidia.com/gpu.memory` 大于某值"（`nodeSelector` 只能等值匹配；`Gt` / `Lt` 把标签值当整数比较，只接受一个值）。[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) Kueue 的 `ResourceFlavor` 也靠这些标签把"H100 池"和"A100 池"分开。`nvidia.com/cuda.driver.major` 标签则可以用来把 CUDA 13 的镜像只调度到驱动 ≥ 580 的节点——把第二章的兼容规则前移到调度期，虽然粗糙，但比容器起不来好。

### 3. 驱动容器与 hostPaths

`driver.enabled: true` 时驱动不装在节点 OS 里，而是由驱动容器在每个节点上编译（或用 `usePrecompiled` 拉预编译模块）并 `insmod`，用户态库放在 `hostPaths.driverInstallDir`（默认 `/run/nvidia/driver`）下，而不是 `/usr/lib`。于是 Toolkit 和 device plugin 都要知道这个根：device plugin 的 `flags.nvidiaDriverRoot` 与 `containerDriverRoot`，Toolkit 的 `nvidia-container-cli.root`，都由 Operator 按 `hostPaths` 填好。好处是驱动版本成为集群配置的一部分、可以滚动升级；代价是节点上直接跑 `nvidia-smi` 找不到驱动（要 `chroot /run/nvidia/driver nvidia-smi`），并且驱动容器镜像必须与节点内核版本匹配——云厂商镜像更新内核后驱动容器编译失败，是 GPU Operator 最常见的故障。节点已经装好驱动的集群设 `driver.enabled: false`，Operator 只管其余组件。

### 4. Helm 安装与 values

GPU Operator 用 Helm 安装，chart 的 `values.yaml`（`deployments/gpu-operator/values.yaml`）顶层键与 `ClusterPolicySpec` 一一对应，`clusterPolicy.deployCR: true`（默认）时由 `templates/clusterpolicy.yaml` 渲染出 `ClusterPolicy`。练手项目的最小 values 与安装命令见第九章。三个节点级前提在装之前就要确认：容器运行时是 containerd 或 CRI-O（Operator 自动探测，`operator.defaultRuntime` 字段已废弃）；节点内核有对应的驱动容器镜像（或改 `driver.enabled: false` 自装驱动）；没有其他 device plugin 在同一节点上报 `nvidia.com/gpu`（HAMi、云厂商自带插件都会冲突，[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)再谈）。

## 七、镜像：分层、体积与拉取时间

### 1. `nvidia/cuda` 的三种变体

Docker Hub 上的 `nvidia/cuda:<cuda 版本>-<变体>-<发行版>` 是绝大多数 GPU 镜像的基底，三种变体是三个包含关系递增的层（体积为量级，以具体 tag 为准）：

| 变体 | 体积 | 内容 | 够跑什么 |
|---|---|---|---|
| `base` | ~100–300 MB | 最小 CUDA 环境：`libcudart` 等 runtime 核心库、`cuda-compat` 包、`NVIDIA_REQUIRE_CUDA` / `NVIDIA_DRIVER_CAPABILITIES` 环境变量 | 够跑一个静态链接了 `cudart` 的二进制；不够跑 PyTorch |
| `runtime` | ~1.5–3 GB | + 全部 CUDA 数学库（cuBLAS、cuFFT、cuSPARSE、cuRAND、cuSOLVER、NPP、nvJPEG）+ NCCL；`-cudnn` 后缀再加 cuDNN | 够跑已编译好的框架；不能编译 CUDA 代码 |
| `devel` | ~5–8 GB | + `nvcc`、头文件、静态库、Nsight 工具链 | 编译 CUDA 扩展（flash-attention、自定义 kernel、从源码装 vLLM）需要它 |

Table: nvidia/cuda 的三种变体

按第二章的结论，**三种变体都不含 `libcuda.so`**。`base` 层带的 `cuda-compat` 包是那份"新版用户态驱动"，只在 forward compat 条件下由 Toolkit 启用。

### 2. PyTorch 与 vLLM 镜像的层

| 镜像 | 层结构 | 体积 |
|---|---|---|
| `pytorch/pytorch:2.x-cuda12.x-cudnn9-runtime` | nvidia/cuda runtime 层 + conda/pip 的 torch 与 nvidia-\*-cu12 wheels | ≈ 3–4 GB 压缩 |
| `pytorch/pytorch:2.x-cuda12.x-cudnn9-devel` | 同上但 devel 基底 | ≈ 7–9 GB 压缩 |
| `nvcr.io/nvidia/pytorch:YY.MM-py3（NGC）` | devel 基底 + 预编译 apex / TransformerEngine / DALI / 多种工具 | ≈ 10 GB 以上 |
| `vllm/vllm-openai:v0.x` | nvidia/cuda 基底 + torch + vllm + flash-attn + xformers … | ≈ 8–12 GB 压缩 |

Table: 两条常见路线镜像的层结构与体积（量级）

其中真正的"应用代码"（vLLM 的 Python 包、PyTorch 的 Python 层）只有几百 MB，其余全是第 3、4 层的 CUDA 库与预编译 kernel。这带来两个平台侧的判断：

- 同一 CUDA 大版本内，不同应用镜像共享的 `nvidia/cuda` 基底层可以命中节点镜像缓存——**统一基底版本**是最便宜的拉取优化；
- 用 pip 的 `nvidia-*-cu12` wheel 而不是 `runtime` 变体的镜像，等于把同样的库换了一个层放，不省体积；但如果基底用 `base` 而库全部由 wheel 提供，就避免了 `runtime` 层里与 wheel 重复的那几 GB。

### 3. 多阶段构建

需要 `nvcc` 编译自定义 kernel 但运行时不需要它，是多阶段构建的典型场景：

```dockerfile title="多阶段构建：devel 编译、runtime 运行"
# 构建阶段：devel 基底，编译 CUDA 扩展
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip python3-venv git \
 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128   # 版本与 CUDA 索引按 PyTorch 官网的对应表选
COPY . /src
RUN /opt/venv/bin/pip install --no-cache-dir --no-build-isolation /src        # 这里会调 nvcc

# 运行阶段：base 基底 + 整个 venv；nvcc、头文件、静态库全部留在上一阶段
FROM nvidia/cuda:12.8.1-base-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
ENTRYPOINT ["python3", "-m", "myapp.serve"]
```

devel 到 base 通常能去掉 5 GB 以上；`--no-cache-dir` 与清理 apt 列表再省几百 MB。要点是**运行阶段的 CUDA 库来自 wheel（`nvidia-*-cu12`），不来自基底**，所以基底只需 `base`。反过来，如果应用依赖 `runtime` 变体里的某个库（例如用系统 `libnccl.so` 而不是 wheel 的），运行阶段就得用 `runtime`。

### 4. 拉取时间的算术

一个 10 GB（压缩）镜像拉到一台新节点的时间由三段组成：registry 到节点的网络传输、解压（gzip 解压单线程通常 100–300 MB/s，zstd 快数倍）、写入节点磁盘。以 registry 出口 500 MB/s、gzip 解压 200 MB/s 估算，传输约 20 s，解压约 50 s（层可并行解压，但 containerd 默认并发有限），加上写盘、元数据与校验，**1–2 分钟**是常见量级；registry 带宽被同时扩容的几十个 Pod 分摊时，十分钟也不罕见。对比[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html)会讲的推理扩容时间分解——调度 + 拉镜像 + 拉权重 + 加载显存 + 预热——拉镜像在冷节点上是第一或第二大项。训练侧类似：千卡任务按每节点一个 Pod 是 125 个节点同时拉 12 GB 的 NGC 镜像，registry 是瞬时约 1.5 TB 的出口压力。

四个层次的对策：

- **减体积**：多阶段构建、统一基底、不在镜像里放模型权重（权重走[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)的存储路径）。
- **预热**：GPU 节点池加入集群时用一个 DaemonSet 把常用镜像拉一遍（`initContainers` 引用目标镜像并立刻退出，主容器是 `pause`）；或用 kube-fledged 这类控制器按 CRD 维护"每个节点该有哪些镜像"。节点自动扩缩容场景下，把镜像烤进节点系统盘镜像（云厂商的自定义 OS image）是最彻底的预热。
- **P2P 分发**：Dragonfly、Kraken 这类工具让节点之间互相传层，registry 只出一份；适合几十节点同时拉同一镜像的训练任务启动。
- **按需加载**：stargz / Nydus / SOCI 让容器在层未完全下载时就启动，按访问懒加载文件。对 CUDA 镜像效果有限——`import torch` 就会触碰大部分 `.so`，但对"镜像里有 devel 层但运行时用不到"的场景有用。

还有镜像的 `imagePullPolicy`：`Always` 会在每次 Pod 创建时向 registry 校验 digest，即使本地有缓存；用 digest 引用（`image@sha256:…`）并设 `IfNotPresent`，既可复现又不多请求。

## 八、代价与边界

### 1. 引擎需求 → K8s 空缺 → 平台机制 → 代价

| 引擎需求 | K8s 空缺 | 平台机制 | 代价 |
|---|---|---|---|
| 进程能打开 `/dev/nvidia*`，找到与内核驱动同版本的 `libcuda.so` | 运行时不知道 GPU 设备与驱动库在哪 | Container Toolkit：legacy hook 或 CDI / jit-cdi 把设备节点与驱动库注入容器 | 每个 GPU 节点多一层运行时配置（RuntimeClass、containerd 配置）；hook 路径依赖环境变量，Pod 可自设 `NVIDIA_VISIBLE_DEVICES=all` 越权，需 Toolkit 配置收口 |
| 镜像里的 CUDA Runtime 能配节点驱动 | K8s 完全不检查版本契约，失败发生在容器启动或首次 CUDA 调用 | 三条兼容规则（向后 / minor version / forward）<br/>`NVIDIA_REQUIRE_CUDA` 把检查前移到容器创建<br/>GFD 的 `cuda.driver.major` 标签可用于 nodeSelector | 驱动升级成为集群级事件（驱动容器滚动重启节点上的 GPU 负载）<br/>forward compat 仅数据中心 GPU、仅受支持分支<br/>跨大版本的 PTX JIT 与新 API 不可用 |
| 整数张、互不重叠、最好互连 | 只有整数扩展资源，调度器不认拓扑 | device plugin：`ListAndWatch` 计数、`Allocate` 注入、`GetPreferredAllocation` 节点内按 NVLink 挑卡 | 调度器仍只做减法<br/>节点内拓扑只是"建议"<br/>健康检查扣减不驱逐已运行 Pod |
| 知道卡是什么：显存、型号、计算能力 | 扩展资源无属性 | GFD 节点标签 + `nodeSelector` / `nodeAffinity`；DRA 的 `ResourceSlice` 属性 + CEL 选择器 | 标签是节点级的，混卡节点失效，比大小只能用 `nodeAffinity` 的 `Gt` / `Lt`；DRA 让调度器读写的对象增加一个数量级，NVIDIA driver 在 GPU Operator v26.7.0 中是实验性、与 ClusterPolicy 路径互斥 |
| 驱动、Toolkit、插件、标签、监控在每个节点一致 | 每个组件一个 DaemonSet，各有版本与节点前提 | GPU Operator 的 `ClusterPolicy` 统一编排与校验 | 驱动容器与节点内核强耦合，内核升级即故障点<br/>Operator 单例、集群级，异构节点组要靠 `NVIDIADriver` CRD 或标签排除<br/>多一个需要升级的组件 |
| 训练任务秒级启动、推理副本分钟级扩容 | 镜像拉取时间不在任何调度决策里 | 统一基底、多阶段构建、预热、P2P、按需加载 | 预热占节点磁盘（每个版本一份 10 GB）<br/>P2P 分发是又一个要运维的系统<br/>按需加载对 CUDA 镜像收益有限 |

Table: 引擎需求、K8s 空缺、平台机制与代价

### 2. 每个机制引入的新问题

**Toolkit 的三种模式并存。** v1.20.0 同时支持 legacy、cdi、jit-cdi 三种模式，device plugin 支持四种 `deviceListStrategy`，GPU Operator 用 `cdi.enabled` 统一切换。但三者的默认值不同（Toolkit 单独安装默认 `auto` → jit-cdi；device plugin 单独安装默认 `envvar`；Operator 默认 CDI），手工混装时出现"插件给了环境变量、运行时只认 CDI 注解"的组合，症状是 Pod Running 但容器内没有设备。一个集群只选一条路径，并用 `kubectl debug node` 检查 `/etc/nvidia-container-runtime/config.toml` 的 `mode` 与插件的启动参数一致。

**驱动升级的爆炸半径。** 驱动容器是 DaemonSet，升级意味着卸载内核模块——节点上所有 GPU 进程必须先停。GPU Operator 的 `driver.upgradePolicy` 提供 drain 与 `maxParallelUpgrades`，但对一个 30 天的训练任务，任何驱动升级都是一次 checkpoint 恢复。这就是为什么很多集群把驱动固定在 LTSB 分支、靠 minor version compatibility 和 forward compat 消化应用侧的 CUDA 升级，而不是反过来。

**device plugin 与 DRA 的双轨。** v1.37 的 `DRAExtendedResource` 是 GA，只写 `nvidia.com/gpu: 1` 的 Pod spec 不改也能由 DRA 满足。但同一个节点上 device plugin 与 DRA driver 同时上报同一批 GPU 会重复计数——GPU Operator 用 `ClusterPolicy` 与 `GPUCluster` 互斥来防止这件事，自建的集群要自己保证。

**镜像预热与磁盘。** 一个节点缓存 5 个版本的 PyTorch 镜像加 3 个版本的 vLLM 镜像，轻松占掉 80 GB 系统盘。kubelet 的镜像 GC 按磁盘水位（`imageGCHighThresholdPercent`）清理，预热的镜像可能刚拉完就被回收。预热要配合更大的系统盘或单独的 containerd 数据盘。

### 3. 什么场景不该用

- **单租户、节点已装驱动、卡型单一的小集群**：不需要 GPU Operator。装 Container Toolkit 与 device plugin 两个包，配一个 `RuntimeClass`，比多维护一个 Operator 便宜。Operator 的价值在多节点组、多驱动版本、需要 MIG 与监控一起管的时候。
- **生产训练集群**：不要把 DRA 作为唯一路径。NVIDIA DRA driver 在 GPU Operator v26.7.0 中是实验性；Kueue、Volcano 对 DRA claim 的配额与 gang 语义支持程度以[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)对应版本为准。用 device plugin + GFD 标签 + 调度器扩展，DRA 在测试集群上跟进。
- **消费级 GPU（开发机、边缘）**：forward compat 不可用，跨大版本的 CUDA 镜像只能靠升驱动。选镜像时以节点驱动为上限，而不是反过来。
- **要求秒级冷启动的推理场景**：任何镜像方案都不够，问题要从镜像转到"节点常驻 + 权重预加载"（[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html)）。

## 九、实践：`mini-platform/gpu/`

[《引擎的需求清单与平台的整体架构》](/ai-platform-engine-requirements-and-architecture.html)留下的是一个 1 台控制面加 3 台单卡 GPU worker、没装任何 GPU 组件的集群和一个 Pending 的 Pod。本篇加三样东西：

```text title="mini-platform/gpu/ 目录"
mini-platform/
└── gpu/
    ├── values.yaml            GPU Operator v26.7.0 的 Helm values（最小覆盖）
    ├── clusterpolicy.yaml     Helm 渲染出的 ClusterPolicy 的关键字段（对照阅读；实际由 Helm 创建）
    ├── dra/
    │   ├── deviceclass.yaml   第五章第 4 节的 DeviceClass
    │   └── claim.yaml         ResourceClaimTemplate + 使用它的 Pod
    └── mismatch/
        ├── Dockerfile         故意用 CUDA 13.0 镜像配 570/535 驱动节点
        ├── probe.cu           打印 runtime / driver 版本并触发 CUDA 初始化
        └── pod.yaml           两种运行方式：默认（Toolkit 拒绝）与 NVIDIA_DISABLE_REQUIRE=1（看到 Runtime 错误码）
```

**（1）装 GPU Operator。** 前提：节点是 containerd，内核版本有对应的驱动容器镜像（云上 Ubuntu 22.04 / 24.04 LTS 通用内核一般都有；不确定就先在节点上装好驱动并把 `driver.enabled` 设为 `false`）。

```yaml title="gpu/values.yaml：GPU Operator 的最小覆盖"
# mini-platform/gpu/values.yaml —— 只覆盖与默认不同的键；其余取 chart v26.7.0 默认
driver:
  enabled: true                 # 节点已自装驱动时改为 false
  version: "595.91.07"          # chart 默认；改成你要的分支时确认该内核有对应镜像
toolkit:
  enabled: true
devicePlugin:
  enabled: true
gfd:
  enabled: true
dcgmExporter:
  enabled: true                 # 《可观测、成本与 FinOps》要用；现在装上不碍事
migManager:
  enabled: false                # 单卡云实例没有 MIG；《GPU 共享与切分》再开
mig:
  strategy: single
cdi:
  enabled: true                 # 默认即 true，显式写出以强调本篇选 CDI 路径
operator:
  runtimeClass: nvidia
```

```bash title="安装 GPU Operator"
helm repo add nvidia https://helm.ngc.nvidia.com/nvidia && helm repo update
helm install gpu-operator nvidia/gpu-operator \
  --namespace gpu-operator --create-namespace \
  --version v26.7.0 -f gpu/values.yaml
kubectl -n gpu-operator get pods -w                       # 顺序：nfd → gpu-operator → driver → toolkit → device-plugin → gfd → dcgm-exporter → validator
kubectl get clusterpolicy cluster-policy -o jsonpath='{.status.state}'   # ready
kubectl get node -o json | jq '.items[].status.allocatable["nvidia.com/gpu"]'
kubectl get node -L nvidia.com/gpu.product,nvidia.com/gpu.memory,nvidia.com/cuda.driver.major
kubectl apply -f probes/pending-gpu-pod.yaml && kubectl get pod -w    # 开篇那个 Pending Pod 现在应 Running
```

`gpu/clusterpolicy.yaml` 是 `kubectl get clusterpolicy cluster-policy -o yaml` 的关键字段（省略 `status`、镜像拉取策略与 `validator` / `nodeStatusExporter` / `dcgm` 等以默认值渲染的段），用来对照第六章第 1 节的字段表：

```yaml title="gpu/clusterpolicy.yaml：Helm 渲染出的关键字段"
# mini-platform/gpu/clusterpolicy.yaml —— 由 Helm 渲染；此处保留与本篇相关的字段，其余段落省略
apiVersion: nvidia.com/v1
kind: ClusterPolicy
metadata:
  name: cluster-policy
spec:
  operator:
    runtimeClass: nvidia
  hostPaths:
    rootFS: /
    driverInstallDir: /run/nvidia/driver
  daemonsets:
    priorityClassName: system-node-critical
    tolerations:
    - key: nvidia.com/gpu
      operator: Exists
      effect: NoSchedule
    updateStrategy: RollingUpdate
  cdi:
    enabled: true
  mig:
    strategy: single
  driver:
    enabled: true
    kernelModuleType: auto
    repository: nvcr.io/nvidia
    image: driver
    version: "595.91.07"
  toolkit:
    enabled: true
    repository: nvcr.io/nvidia/k8s
    image: container-toolkit
    version: v1.20.0
  devicePlugin:
    enabled: true
    repository: nvcr.io/nvidia
    image: k8s-device-plugin
    version: v0.20.0
  gfd:
    enabled: true
    repository: nvcr.io/nvidia
    image: k8s-device-plugin
    version: v0.20.0
  dcgmExporter:
    enabled: true
    repository: nvcr.io/nvidia/k8s
    image: dcgm-exporter
    version: 4.6.0-4.8.3-distroless
  dcgm:
    enabled: false
  migManager:
    enabled: false
  nodeStatusExporter:
    enabled: false
```

**（2）复现版本不匹配。** `mismatch/` 用 CUDA 13.0 的镜像去配驱动 570（或 535）的节点（13.x 基线 580，跨大版本——就是核心问题第三个组合）。如果你的节点驱动已经 ≥ 580，把 `FROM` 换成更新的 CUDA 大版本，或反过来找一台旧驱动节点——目的是让"镜像 Toolkit 大版本 > 驱动原生支持的大版本"。

```c title="gpu/mismatch/probe.cu：打印第 2 层与第 3 层版本"
// mini-platform/gpu/mismatch/probe.cu —— 打印第 2 层与第 3 层的版本，再做一次会触发 context 初始化的调用
#include <cstdio>
#include <cuda_runtime.h>

int main() {
  int rt = 0, drv = 0;
  cudaRuntimeGetVersion(&rt);                 // 第 3 层：镜像里的 cudart
  cudaDriverGetVersion(&drv);                 // 第 2 层：容器里实际加载的 libcuda.so 支持的 CUDA 版本
  printf("runtime %d.%d  driver-supports %d.%d\n", rt / 1000, (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10);
  cudaError_t e = cudaFree(0);                // 初始化 context；版本不兼容在这里暴露
  if (e != cudaSuccess) {
    printf("cudaFree(0): %s (%d)\n", cudaGetErrorString(e), (int)e);
    return 1;
  }
  int n = 0;
  cudaGetDeviceCount(&n);
  printf("devices: %d\n", n);
  return 0;
}
```

```dockerfile title="gpu/mismatch/Dockerfile"
# mini-platform/gpu/mismatch/Dockerfile —— devel 阶段编译，runtime 阶段运行；nvcc 默认静态链接 cudart
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04 AS build
COPY probe.cu /src/probe.cu
RUN nvcc -O2 -o /src/cuda-probe /src/probe.cu

FROM nvidia/cuda:13.0.0-runtime-ubuntu24.04
COPY --from=build /src/cuda-probe /usr/local/bin/cuda-probe
CMD ["cuda-probe"]
```

```yaml title="gpu/mismatch/pod.yaml：同一镜像跑两次"
# mini-platform/gpu/mismatch/pod.yaml —— 同一镜像跑两次：默认，以及绕过 Toolkit 的要求检查
apiVersion: v1
kind: Pod
metadata:
  name: mismatch-default
  namespace: mini-platform
spec:
  restartPolicy: Never
  containers:
  - name: probe
    image: registry.example.com/mini-platform/cuda-probe:13.0    # docker build -t … gpu/mismatch && push
    resources:
      limits:
        nvidia.com/gpu: 1
---
apiVersion: v1
kind: Pod
metadata:
  name: mismatch-disable-require
  namespace: mini-platform
spec:
  restartPolicy: Never
  containers:
  - name: probe
    image: registry.example.com/mini-platform/cuda-probe:13.0
    env:
    - name: NVIDIA_DISABLE_REQUIRE
      value: "1"
    resources:
      limits:
        nvidia.com/gpu: 1
```

预期看到的三种结果（文本为示意，以你的驱动与 GPU 为准）：

```text title="版本不匹配的三种预期结果（示意）"
A. 驱动 570/535 + 非数据中心 GPU（或 compat 不支持该分支），mismatch-default：
   kubectl describe pod mismatch-default → Warning Failed ... nvidia-container-cli: requirement error:
     unsatisfied condition: cuda>=13.0, please update your driver to a newer version, or use an earlier cuda container
   容器根本没起来——这是 NVIDIA_REQUIRE_CUDA 在容器创建阶段的拦截。

B. 同一节点，mismatch-disable-require：
   runtime 13.0  driver-supports 12.8        （570 节点；535 节点是 12.2）
   cudaFree(0): CUDA driver version is insufficient for CUDA runtime version (35)
   容器起来了，Runtime 在初始化时拒绝——这是 PyTorch 场景下 torch.cuda.is_available() 为 False 的底层原因。

C. 驱动 570 + 数据中心 GPU + 570 在 CUDA 13.0 forward-compat 支持的分支内（以 NVIDIA 文档为准），两个 Pod 都是：
   runtime 13.0  driver-supports 13.0
   devices: 1
   容器里 ldconfig -p | grep libcuda.so 指向 /usr/local/cuda/compat/ —— 规则三生效，镜像 base 层的 cuda-compat-13-0 被 Toolkit 启用。
```

把 A、B、C 三个结果对回第二章第 5 节的表：A 与 B 是"570 跑 13.x"那一格的两种表现，C 是唯一能跑的分支。

**（3）DRA 初试。** 需要 Kubernetes ≥ 1.34 与 NVIDIA DRA driver。在 GPU Operator v26.7.0 上这意味着换到实验性的 `GPUCluster` 路径（`helm install … --set clusterPolicy.deployCR=false --set gpuCluster.deployCR=true`，与 ClusterPolicy 互斥——**在另一个测试集群上做，不要在刚装好的主集群上切**），或者按 `k8s-dra-driver-gpu` 文档单独安装驱动。之后 `kubectl apply -f gpu/dra/deviceclass.yaml -f gpu/dra/claim.yaml`，按第五章第 4 节的命令看 `ResourceClaim.status.allocation` 里分到的设备名，再把 `quantity('40Gi')` 改成 `quantity('200Gi')` 重新提交——Pod 会 Pending，`kubectl describe pod dra-probe` 的事件里能看到 DynamicResources 插件给出的原因：没有任何设备满足选择器。这是 device plugin 模型下不可能出现的一条信息——它只会说 `Insufficient nvidia.com/gpu`。

## 十、本文小结

### 1. 要点回顾

- **四层栈**
  - 内核驱动 / 用户态驱动库（宿主机，同版本）｜CUDA Runtime / 库（容器，随镜像或 wheel）；注入边界由 Container Toolkit 执行
  - `nvidia-smi` 的 CUDA Version 是驱动上限（第 2 层）；`torch.version.cuda` 是 Toolkit 版本（第 3 层）；两者不同是常态
- **三条规则**
  - 向后兼容：新驱动跑旧 Toolkit，无条件
  - minor version：同大版本内旧驱动跑新 Toolkit；基线 11.x ≥ 450.80.02、12.x ≥ 525.60.13、13.x ≥ 580.65.06；PTX JIT 与新驱动 API 除外（222 / 36）
  - forward：跨大版本需 `cuda-compat` 包，仅数据中心 GPU 与受支持驱动分支；容器里靠 Toolkit 的 `cuda-compat-mode` 生效
- **核心问题**：580 + CUDA 13.1 常规：能跑（规则二）；调 13.1 新 API：那一处 36；570 + 13.x：只有数据中心 GPU + compat 包能跑，否则 `unsatisfied condition` 或 35
- **Toolkit**
  - legacy：prestart hook → `nvidia-container-cli configure`，读 `NVIDIA_VISIBLE_DEVICES` / `DRIVER_CAPABILITIES` / `REQUIRE_CUDA`
  - CDI：`nvidia-ctk cdi generate` 生成 `nvidia.com/gpu=<idx|uuid>` 声明，运行时原生注入；v1.20.0 默认 `auto` → `jit-cdi`
- **device plugin**
  - v1beta1：`Register` / `GetDevicePluginOptions` / `ListAndWatch` / `GetPreferredAllocation` / `Allocate` / `PreStartContainer`
  - NVIDIA 插件按 NVML 上报 `nvidia.com/gpu`，`Allocate` 按 `deviceListStrategy` 返回 `envvar` / `volume-mounts` / `cdi-annotations` / `cdi-cri`
  - 三个局限：只计数无属性、调度器看不见拓扑、不能跨 Pod 共享；节点内 NVLink 偏好只是建议
- **DRA**
  - `resource.k8s.io/v1`：ResourceSlice（驱动发布属性与容量）/ DeviceClass（预筛）/ ResourceClaim（请求 + CEL + constraints）/ ResourceClaimTemplate
  - 调度器做分配（DynamicResources 插件），kubelet 经 `NodePrepareResources` 拿 CDI 设备名
  - v1.37：核心与 ExtendedResource、DeviceTaints、DeviceStatus GA；消费容量与分区设备 Beta；NVIDIA driver 在 GPU Operator v26.7.0 为实验性 GPUCluster 路径
- **GPU Operator**
  - ClusterPolicy（`nvidia.com/v1`）：`driver` / `toolkit` / `devicePlugin` / `gfd` / `dcgmExporter` / `migManager` / `cdi` / `hostPaths`
  - 标签三来源：NFD `pci-10de.present` → Operator 的 `gpu.present` 与 `gpu.deploy.*` → GFD 的 `gpu.product` / `gpu.memory` / `cuda.driver.major` …
- **镜像**
  - `nvidia/cuda` base / runtime / devel 均不含 `libcuda.so`；PyTorch / vLLM 镜像 3–12 GB，绝大部分是 CUDA 库
  - 多阶段构建 devel → base；10 GB 冷拉 1–2 分钟起；统一基底、预热、P2P、按需加载四层对策

### 2. 本篇涉及的源码与 CRD 位置

| 位置 | 内容 |
|---|---|
| kubernetes `staging/src/k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1/api.proto` `Registration` / `DevicePlugin` | device plugin gRPC：`Register`、`GetDevicePluginOptions`、`ListAndWatch`、`GetPreferredAllocation`、`Allocate`、`PreStartContainer`；`ContainerAllocateResponse` 的 `envs` / `mounts` / `devices` / `annotations` / `cdi_devices` |
| kubernetes `staging/src/k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1/constants.go` | `Version = "v1beta1"`、`DevicePluginPath`、`KubeletSocket`、`Healthy` / `Unhealthy` |
| kubernetes `pkg/kubelet/cm/devicemanager/manager.go` `ManagerImpl` | `PluginConnected`、`genericDeviceUpdateCallback`、`GetCapacity`、`Allocate` → `devicesToAllocate` → `filterByAffinity` / `callGetPreferredAllocationIfAvailable`、`GetDeviceRunContainerOptions`、`isDRAExtendedResource` |
| kubernetes `staging/src/k8s.io/api/resource/v1/types.go` | `ResourceSlice` / `ResourceSliceSpec` / `Device`（`Attributes`、`Capacity`、`AllowMultipleAllocations`、`Taints`）、`DeviceClass` / `DeviceClassSpec`（`Selectors`、`ExtendedResourceName`）、`ResourceClaim` / `DeviceClaim` / `DeviceRequest` / `ExactDeviceRequest`（`DeviceClassName`、`Selectors`、`AllocationMode`、`Count`、`Capacity`）、`DeviceConstraint`（`MatchAttribute` / `DistinctAttribute`）、`CELDeviceSelector`、`DeviceDerivedAttribute`、`ResourceClaimTemplate`、`ResourceClaimStatus.Allocation` |
| kubernetes `staging/src/k8s.io/kubelet/pkg/apis/dra/v1/api.proto` | `NodePrepareResources` / `NodeUnprepareResources`；`Device.cdi_device_ids` |
| kubernetes `pkg/kubelet/cm/dra/manager.go` `Manager` | `PrepareResources`、`GetResources`（遍历 `container.Resources.Claims`）、`UnprepareResources` |
| kubernetes `pkg/scheduler/framework/plugins/dynamicresources/dynamicresources.go` `DynamicResources` | `PreFilter` / `validateDeviceClass` / `Filter` / `Reserve` / `PreBind` / `bindClaim` |
| kubernetes `CHANGELOG/CHANGELOG-1.37.md` | DRA 各特性门在 1.37 的状态：`DRAExtendedResource` GA、Device Taints GA、`DRAResourceClaimDeviceStatus` GA、`DRAWorkloadResourceClaims` Beta（默认关）、派生属性 / 兼容性组 / `DRAResourcePoolStatus` / `DRAOptionalNodeOperations` Alpha；特性门定义在 `pkg/features/kube_features.go` |
| k8s-device-plugin `api/config/v1/config.go` `Config`<br/>`flags.go` `Flags` / `PluginCommandLineFlags`<br/>`consts.go` | `migStrategy`、`failOnInitError`、`nvidiaDriverRoot`、`deviceListStrategy`（`envvar` / `volume-mounts` / `cdi-annotations` / `cdi-cri`）、`deviceIDStrategy`、`passDeviceSpecs`、`sharedDevicesAllocationPolicy`；`ResourceNamePrefix = "nvidia.com"` |
| k8s-device-plugin `api/config/v1/sharing.go` / `replicas.go` / `resources.go` | `sharing.timeSlicing` / `sharing.mps`（`ReplicatedResources`）、`resources.gpus[]` / `resources.mig[]` 的 pattern 重命名 |
| k8s-device-plugin `cmd/nvidia-device-plugin/main.go` | 命令行与环境变量（`MIG_STRATEGY`、`DEVICE_LIST_STRATEGY`、`NVIDIA_DRIVER_ROOT`、`PASS_DEVICE_SPECS` …）与默认值 |
| k8s-device-plugin `internal/plugin/server.go` `nvidiaDevicePlugin` | `Register`（声明 `GetPreferredAllocationAvailable`）、`ListAndWatch`、`GetPreferredAllocation`、`Allocate` → `getAllocateResponse` → `updateResponseForCDI` / `updateResponseForDeviceListEnvVar` / `updateResponseForDeviceMounts` |
| k8s-device-plugin `internal/rm/nvml_manager.go` / `allocate.go` / `health.go` | `NewNVMLResourceManagers`、`getPreferredAllocation` → `alignedAlloc`（gpuallocator 按 NVLink 拓扑）/ `greedyAlloc`（distributed / packed）；`checkHealth`（Xid / ECC 事件，`DP_DISABLE_HEALTHCHECKS`） |
| k8s-device-plugin `internal/lm/resource.go` / `nvml.go` / `mig-strategy.go` / `machine-type.go` | GFD 标签：`baseLabeler`（`product` / `count` / `replicas` / `sharing-strategy`）、`memory`、`family` / `compute.major` / `compute.minor`、`nvidia.com/cuda.driver.*` / `cuda.runtime.*`、`mig.capable` / `mig.strategy` / `mps.capable` / `gpu.mode`、`gpu.machine` |
| nvidia-container-toolkit `api/config/v1/config.go` `Config`；`runtime.go` `RuntimeConfig` / `modesConfig` / `legacyModeConfig` | `config.toml`：`accept-nvidia-visible-devices-envvar-when-unprivileged`、`nvidia-container-runtime.mode` / `modes.cdi.spec-dirs` / `modes.cdi.annotation-prefixes` / `modes.legacy.cuda-compat-mode`（`disabled` / `hook` / `ldconfig` / `mount`） |
| nvidia-container-toolkit `internal/config/image/envvars.go` / `capabilities.go` / `cuda_image.go` | `NVIDIA_VISIBLE_DEVICES`、`NVIDIA_DRIVER_CAPABILITIES`（默认 `utility,compute`）、`NVIDIA_REQUIRE_*` / `NVIDIA_DISABLE_REQUIRE`；`CUDA.GetRequirements` |
| nvidia-container-toolkit `internal/modifier/stable.go` `stableRuntimeModifier.Modify`；`cmd/nvidia-container-runtime-hook/main.go` `doPrestart` | legacy 路径：追加 prestart hook；hook 拼装 `nvidia-container-cli configure --device/--require/--ldconfig/--pid` |
| nvidia-container-toolkit `internal/info/auto.go` `modeResolver.ResolveRuntimeMode`<br/>`internal/modifier/cdi.go`<br/>`internal/discover/hooks.go` | `auto` → `jit-cdi`（NVML 平台）/ `csv`（Tegra）<br/>CDI 模式 spec 读取<br/>hook 名 `update-ldcache` / `create-symlinks` / `enable-cuda-compat` / `chmod` … |
| nvidia-container-toolkit `cmd/nvidia-ctk/cdi/generate/generate.go`；`internal/requirements/constraints/binary.go` `binary.Assert` | `nvidia-ctk cdi generate` 参数（`--vendor nvidia.com`、`--class gpu`、`--device-name-strategy index,uuid`、`--mode auto`）；`unsatisfied condition: …` 错误文本 |
| gpu-operator `api/nvidia/v1/clusterpolicy_types.go` `ClusterPolicySpec` | `operator` / `daemonsets` / `driver`（`DriverSpec`：`enabled`、`kernelModuleType`、`usePrecompiled`、`useNvidiaDriverCRD`）/ `toolkit` / `devicePlugin`（`config`、`mps`）/ `gfd` / `dcgmExporter` / `dcgm` / `mig`（`strategy`）/ `migManager` / `cdi`（`CDIConfigSpec.Enabled`）/ `validator` / `hostPaths`（`rootFS`、`driverInstallDir`、`kubeletRootDir`）；`OperatorSpec.RuntimeClass`（`DefaultRuntime` 已标注 Deprecated） |
| gpu-operator `controllers/state_manager.go` | `nvidia.com/gpu.present`、`nvidia.com/gpu.deploy.*`（`driver` / `container-toolkit` / `device-plugin` / `gpu-feature-discovery` / `dcgm-exporter` / `mig-manager` / `operator-validator` / `dra-driver` …）、`nvidia.com/mig.config`、NFD 的 `feature.node.kubernetes.io/pci-10de.present` |
| gpu-operator `deployments/gpu-operator/values.yaml`；`templates/clusterpolicy.yaml` | Helm 键与默认版本：`driver.version 595.91.07`、`toolkit.version v1.20.0`、`devicePlugin.version v0.20.0`、`gfd.version v0.20.0`、`dcgmExporter.version 4.6.0-4.8.3-distroless`、`migManager.version v0.15.0`、`cdi.enabled true`、`mig.strategy single`、`operator.runtimeClass nvidia`、`clusterPolicy.deployCR`、`gpuCluster.deployCR`（实验）、`draDriver.version v0.5.0` |
| gpu-operator `api/nvidia/v1alpha1/gpucluster_types.go` `GPUClusterSpec` / `DRADriverSpec`；`manifests/state-dra-driver/` | 实验性 DRA 路径：`draDriver`（`repository` / `image` / `version` / `featureGates` / `gpus.kubeletPlugin` / `computeDomains`）；DeviceClass `gpu.nvidia.com` / `mig.nvidia.com` 的 CEL 选择器 |

Table: 本篇涉及的源码与 CRD 位置

## 十一、自测

1. `nvidia-smi` 显示 CUDA Version 13.0，`torch.version.cuda` 显示 12.4——矛盾吗？各是什么？

   <details markdown="1"><summary>答案</summary>

   不矛盾：前者是宿主机驱动支持的 CUDA 上限（第 2 层），后者是容器里 PyTorch 编译用的 Toolkit 版本（第 3 层）；新驱动跑旧 Toolkit 是规则一，无条件成立。

   </details>

2. 驱动 535（原生 12.2）跑 CUDA 12.6 编译的 PyTorch 能跑吗？跑 CUDA 13.0 的呢？

   <details markdown="1"><summary>答案</summary>

   12.6：同大版本、535 ≥ 525.60.13，minor version compatibility 成立，能跑（用到 12.6 新驱动 API 或需要 PTX JIT 的地方除外）；13.0：跨大版本，只有数据中心 GPU、驱动分支受支持且镜像带 cuda-compat-13 包才能；其他情况在容器启动阶段就被 Toolkit 的 `NVIDIA_REQUIRE_CUDA` 检查拒绝（`unsatisfied condition`），绕过检查后是 35 错误。

   </details>

3. Container Toolkit 的 legacy 模式与 CDI 模式各怎么把 GPU 注入容器？为什么默认用 CDI？

   <details markdown="1"><summary>答案</summary>

   legacy：runc 的 prestart hook 调 `nvidia-container-cli configure`，读 `NVIDIA_VISIBLE_DEVICES` 等环境变量挂设备与驱动库；CDI：`nvidia-ctk cdi generate` 预先生成 `nvidia.com/gpu=<idx>` 的设备声明（JSON），容器运行时原生按声明注入，不需要 NVIDIA 的 runtime 包装和 prestart hook（spec 里仍有 `nvidia-cdi-hook` 的几条 hook，由运行时按 CDI 规范执行），注入内容写在声明里、可审计——v1.20.0 默认 `auto` → `jit-cdi`。

   </details>

4. device plugin `migStrategy` 之外，`Allocate` 的 `deviceListStrategy` 有哪几种？各返回什么给容器？

   <details markdown="1"><summary>答案</summary>

   `envvar`（设 `NVIDIA_VISIBLE_DEVICES`，靠 Toolkit hook 注入）、`volume-mounts`（挂 `/var/run/nvidia-container-devices/<id>` 文件）、`cdi-annotations`（Pod 注解里写 CDI 设备名）、`cdi-cri`（直接经 CRI 的 CDIDevices 字段）——后两种走 CDI 路径。

   </details>

5. 节点标签 `nvidia.com/gpu.product=NVIDIA-A100-SXM4-80GB`、`nvidia.com/cuda.driver.major=580` 是谁打的？三个来源各负责什么？

   <details markdown="1"><summary>答案</summary>

   NFD 打 `pci-10de.present=true`（发现有 NVIDIA PCI 设备）；GPU Operator 据此打 `gpu.present` 与 `gpu.deploy.*`（控制各组件在哪些节点部署）；GFD（GPU Feature Discovery）用 NVML 打 `gpu.product` / `gpu.memory` / `cuda.driver.major` 等属性标签——调度用 nodeSelector 才有属性可选。

   </details>

[^q0]: **能跑，除了那一处新 API**。四层栈：内核驱动与用户态驱动库在宿主机，CUDA Runtime 与库在容器里随 wheel——`nvidia-smi` 显示的 CUDA Version 是驱动支持的上限，`torch.version.cuda` 是 Toolkit 版本，两者不同是常态。驱动 580（原生 13.0）+ 镜像 CUDA 13.1：同大版本、驱动 ≥ 580.65.06，**minor version compatibility** 适用，常规调用能跑；代码里那一处调用 13.1 新增的驱动 API 会返回 `cudaErrorCallRequiresNewerDriver`（36）——只有那一处。详见[第二章](#二四层栈与三条兼容规则)。
[^q1]: 跨大版本，minor version compatibility 不适用；只有数据中心 GPU 且驱动分支受支持时，装 cuda-compat 包走 **forward compatibility**（容器里靠 Container Toolkit 的 cuda-compat-mode 生效）才能跑，否则容器启动就报 `unsatisfied condition: cuda>=13.1` 或运行时 `cudaErrorInsufficientDriver`（35）。Kubernetes 侧：Container Toolkit 读 `NVIDIA_VISIBLE_DEVICES` / `NVIDIA_REQUIRE_CUDA` 或 CDI 注入设备；device plugin 按 NVML 上报 `nvidia.com/gpu`；GPU Operator 用 `ClusterPolicy` 装驱动、Toolkit、plugin、GFD（打 `cuda.driver.major` 标签）。详见[第二章](#二四层栈与三条兼容规则)、[第三章](#三container-toolkit把驱动注入容器)、[第六章](#六gpu-operatorclusterpolicy-驱动的一套组件)。
