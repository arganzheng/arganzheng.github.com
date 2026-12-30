---
layout: post
series: model-serving-platform
title: "模型服务（02）：Serving 平台选型——KServe、llm-d、Dynamo 怎么选"
subtitle: "Choosing a Serving Platform: KServe, llm-d or Dynamo"
tags: [Kubernetes, GPU, KServe, llm-d, Dynamo, Triton, Ray, vLLM, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-10-12 20:00:00
---

> **更新 @2026-12-31**：本文基于 KServe v0.21.0、llm-d v1.1.0、Dynamo v1.8.0、KubeRay v1.8.0、Triton Inference Server v2.76.0 和 AIBrix v0.8.0，它们比文章日期新。

[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)把一个推理副本拆开讲了一遍：多机用 LeaderWorkerSet，扩缩容用 KEDA，缩容前先 drain。这些对象都能自己写。写一个服务，大约是一份 LWS、一个 Service、一个 `ScaledObject`；要按 KV cache 选副本，还得加上 `InferencePool`、EPP 和 `HTTPRoute`。写到第十个服务，或者要交给十几个团队自己用时，就需要一个平台替你生成它们。

做这件事的开源组件很多，管的范围各不相同：

- **KServe** 是一个完整的 Serving 平台，用 `InferenceService` 服务传统模型，用 `LLMInferenceService` 服务 LLM；
- **llm-d** 是 vLLM 社区与 K8s 社区共同推动的 LLM Serving 栈，它的组件被 KServe 嵌入；
- **Dynamo** 是 NVIDIA 开源的推理编排框架，自带入口、路由和扩缩容，worker 里可以跑 vLLM、SGLang 或 TensorRT-LLM；
- **Triton** 是一个通用推理服务器，可以把 vLLM 当作后端；
- **[Ray Serve](/ray-actors-placement-groups-and-kuberay.html)** 用 Python 代码描述服务拓扑。

本篇要回答的核心问题：

> **同样把一个 70B 模型做成能扩缩、能升级的服务，KServe、llm-d、Dynamo 各要我写什么、替我生成什么？该选哪一个？[^q0]**

文中的 CRD 与源码以 **KServe v0.21.0、llm-d v1.1.0（EPP 来自 llm-d-router v1.1.0）、Dynamo v1.8.0、KubeRay v1.8.0、Triton Inference Server v2.76.0** 为准，Gateway API Inference Extension（GIE）以 v1.6.2 为准；引擎是 vLLM v0.35.0。

## 一、总览

三套 LLM 服务栈解决同一类问题，而且互相有关系：KServe 的 LLM 部分嵌入的就是 llm-d 的组件，Dynamo 则从入口到扩缩容全用自己的。所以先把它们连着讲，每一套都看两件事：我写什么，它替我生成什么。Triton 和 Ray Serve 是通用的服务框架，放在后面；最后只在一处讲怎么选。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：三套 LLM 服务栈 → 通用服务框架 → 怎么选
flowchart TB
    subgraph GC["LLM 服务栈：我写什么，它替我生成什么（第二至四章）"]
        direction TB
        C2["<b>KServe（第二章）</b><br/>• InferenceService 与 LLMInferenceService<br/>• 控制器怎样合并配置，生成 LWS、InferencePool 和 EPP<br/>• scaling.keda：触发器写在同一份声明里<br/>• 路由组与权重：两个版本怎样分流"]
        C3["<b>llm-d（第三章）</b><br/>• Router、InferencePool、Model Server<br/>• well-lit paths：按场景挑一份验证过的配方<br/>• 与 KServe 的关系：同一套组件，自己拼还是包成一个 CRD"]
        C4["<b>Dynamo（第四章）</b><br/>• Frontend 兼做入口和路由，PD 分离的请求怎样走<br/>• DGDR：只写延迟目标，估出初始配置<br/>• Planner：按负载或延迟目标扩缩<br/>• 上线前要改的默认值"]
        C2 -->|"KServe 嵌入的那套 LLM 栈"| C3
        C3 -->|"同一类问题，一套栈管到底"| C4
    end
    C5["<b>通用服务框架：Triton 与 Ray Serve（第五章）</b><br/>• Triton：model repository、动态批处理、ensemble<br/>• Ray Serve：用代码描述多阶段拓扑，RayService<br/>• 什么时候比专用的 LLM 栈合适"]
    C6["<b>怎么选（第六章）</b><br/>• 各组件覆盖哪几层，AIBrix 适合什么场景<br/>• 按最主要的需求选：自助入口、自己调路由、按延迟扩缩<br/>• 什么时候只要 Deployment 加 KEDA"]
    C4 -->|"不只服务 LLM 时"| C5
    C5 -->|"各自管多大范围都清楚了"| C6
    classDef ctl fill:#e8f5e9,stroke:#2e7d32;
    classDef gen fill:#e3f2fd,stroke:#1565c0;
    classDef wrap fill:#fff3e0,stroke:#ef6c00;
    class C2,C3,C4 ctl;
    class C5 gen;
    class C6 wrap;
```

**说明**：

- **LLM 服务栈 ① KServe**：写一个 `LLMInferenceService`，控制器展开成 LWS 或 Deployment、`HTTPRoute`、`InferencePool` 和 EPP；扩缩容和分流也写在同一份声明里（[第二章](#二kserve一份声明展开成一组对象)）。
- **LLM 服务栈 ② llm-d**：同一套组件，自己用 Helm 和 Kustomize 拼；它的价值在一批验证过的配方（[第三章](#三llm-d自己拼装的同一套组件)）。
- **LLM 服务栈 ③ Dynamo**：自带入口和路由，能按延迟目标估出初始配置、按延迟目标扩缩（[第四章](#四dynamo从入口管到扩缩容)）。
- **通用服务框架**：Triton 在一个进程里服务很多个模型，Ray Serve 用代码描述多阶段流水线（[第五章](#五通用服务框架triton-与-ray-serve)）。
- **怎么选**：一张表看各组件覆盖哪几层，再按最主要的需求选（[第六章](#六怎么选)）。

本文的章节安排：

| 章 | 主题 |
|---|---|
| 二 | `InferenceService` 与 `LLMInferenceService`<br/>一个 PD 分离的 70B 服务怎样写<br/>控制器怎样合并配置、生成哪些对象、怎样排障<br/>权重、扩缩容、版本分流各写在哪 |
| 三 | llm-d 的三个核心概念<br/>交付物与 well-lit paths<br/>和 KServe 的关系 |
| 四 | Dynamo 的组件与三条通路<br/>PD 分离的请求怎样走，部署示例<br/>DGDR 估配置、Planner 扩缩<br/>上线前要改的默认值 |
| 五 | Triton：model repository、动态批处理、ensemble<br/>Ray Serve 与 `RayService`、三层扩缩容 |
| 六 | 各组件覆盖哪几层<br/>KServe、llm-d、Dynamo 怎么选<br/>AIBrix<br/>什么时候不需要这些 |
| 七、八 | 小结与自测 |

Table: 本文的章节安排

## 二、KServe：一份声明展开成一组对象

KServe 有两条并行的 API：`serving.kserve.io/v1beta1` 的 `InferenceService` 面向"一个模型文件 + 一个模型服务器"的传统形态，`serving.kserve.io/v1alpha2` 的 `LLMInferenceService` 面向 LLM（`v1alpha1` 仍可提交，会转换成 `v1alpha2` 存储）。两者共用 storage-initializer 与 `ClusterServingRuntime` 这些基础设施，但对象模型完全不同。

### 1. InferenceService：给传统模型的 API

#### 1.1 三段式

`pkg/apis/serving/v1beta1/inference_service.go` 的 `InferenceServiceSpec` 有四个字段：`predictor`（必填）、`transformer`（请求/响应的前后处理，调用 predictor）、`explainer`（可解释性，调用 predictor 或 transformer）、`canary`（渐进发布条目）。这就是"三段式"：每一段是一个独立的 Deployment 与 Service，请求经 transformer → predictor 串行。

`PredictorSpec`（`predictor.go`）是 "1-of" 语义：`sklearn`、`xgboost`、`tensorflow`、`pytorch`、`triton`、`onnx`、`huggingface`、`pmml`、`lightgbm`、`paddle` 各是一个内置服务器，或者用 `model`（`ModelSpec`，按 `modelFormat` 在 `ClusterServingRuntime` 里匹配运行时），或者直接给完整的 `containers`。`storageUri` 在 `PredictorExtensionSpec` 上；还有 `storageUris` 列表（多个模型挂到不同路径）与 `workerSpec`（`pipelineParallelSize`、`tensorParallelSize`，多节点 predictor，配套 `config/runtimes/kserve-huggingfaceserver-multinode.yaml`）。

`ComponentExtensionSpec`（`component.go`）是每一段共有的扩缩容与流量字段：`minReplicas` / `maxReplicas`、`scaleTarget` / `scaleMetric`（枚举 `cpu` / `memory` / `concurrency` / `rps`）、`autoScaling.metrics[]`（`type` 为 `Resource` / `External` / `PodMetric`；`External` 的 `metric.backend` 为 `prometheus` / `graphite`，带 `serverAddress` 与 `query`）、`containerConcurrency`、`timeout`、`canaryTrafficPercent`、`logger`、`batcher`。

#### 1.2 三种部署模式

部署模式由注解 `serving.kserve.io/deploymentMode` 控制。`pkg/constants/constants.go` 的 `DeploymentModeType` 有 `Knative`、`Standard`、`ModelMesh`，`ParseDeploymentMode` 把 `Serverless` 当作 `Knative`、`RawDeployment` 当作 `Standard`，默认 `Standard`。三种模式：

| 模式 | 生成的对象与扩缩 | 依赖 / 特点 |
|---|---|---|
| Knative（也接受 `Serverless`） | Knative Service + KPA<br/>按并发/rps 扩缩，能缩到零<br/>请求经 activator 排队 | 依赖 Knative Serving（默认命名空间 knative-serving）与一个 Ingress 实现 |
| Standard（也接受 `RawDeployment`） | Deployment + Service + HPA（或 KEDA，注解 `serving.kserve.io/autoscalerClass: keda`） | 不能原生缩零；对象最少、最接近手写 |
| ModelMesh | 多模型共享一组服务进程（模型按需装载卸载） | 面向大量小模型 |

Table: KServe 的三种部署模式

`AutoscalerClassType` 的枚举是 `hpa`、`kpa`、`external`、`keda`、`none`。对 LLM 有意义的只有 `Standard` + `keda`（或 `external`，把扩缩容交给自己写的 `ScaledObject`）——Knative 的 KPA 只认并发与 rps，不认引擎队列。

#### 1.3 一个 vLLM 的例子

KServe 内置了 `kserve-vllmserver` runtime（`config/runtimes/kserve-vllmserver.yaml`，`modelFormat` 名为 `vLLM`），它启动的是 vLLM 的 OpenAI 兼容服务，监听 8080，模型目录 `/mnt/models`（`constants.DefaultModelLocalMountPath`），`--served-model-name` 取 InferenceService 的名字。于是：

```yaml title="一个 vLLM 的 InferenceService"
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: qwen-7b
  namespace: serve
  annotations:
    serving.kserve.io/deploymentMode: Standard
    serving.kserve.io/autoscalerClass: keda
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 4
    autoScaling:
      metrics:
      - type: External
        external:
          metric:
            backend: prometheus
            serverAddress: http://prometheus.monitoring:9090
            query: sum(vllm:num_requests_waiting{model_name="qwen-7b"})
          target:
            type: AverageValue
            averageValue: "8"
    model:
      modelFormat:
        name: vLLM
      storageUri: hf://Qwen/Qwen2.5-7B-Instruct
      args: ["--tensor-parallel-size=1", "--max-model-len=8192"]
      resources:
        requests: {cpu: "8", memory: 32Gi}
        limits:
          cpu: "8"
          memory: 32Gi                  # 不写就沿用 runtime 自带的 cpu 1、memory 2Gi，加载 7B 权重时很可能被 OOM 杀掉
          nvidia.com/gpu: "1"
```

> [!WARNING] 这个 runtime 的启动命令和 vLLM 0.37 不兼容
>
> 它的 `command` 还是 `python -m vllm.entrypoints.openai.api_server`。vLLM 0.35 会打印弃用警告，并写明 0.37 删除这个入口，改用 `vllm serve`。用新镜像之前，先复制一份 `ClusterServingRuntime`，把 `command` 改成 `["vllm", "serve"]`，`args` 里的 `--model=/mnt/models` 改成位置参数 `/mnt/models`。

它能表达单 Pod 的两种形态和一段式的扩缩容，但没有 PD 分离、没有 InferencePool、没有 KV 感知路由——这些是下一个 CRD 的事。

### 2. LLMInferenceService：一个 PD 分离的 70B 服务

一个 PD 分离、带调度器的 70B 服务；顶层 `template` 是 decode，`prefill.template` 是 prefill；权重从 PVC 直挂（不下载）：

```yaml title="serve/llmisvc.yaml：PD 分离的 70B 服务"
# mini-platform/serve/llmisvc.yaml
apiVersion: serving.kserve.io/v1alpha2
kind: LLMInferenceService
metadata:
  name: llama-70b
  namespace: serve
spec:
  model:
    uri: pvc://llama-70b-weights
    name: llama-70b
  parallelism:
    tensor: 4
  replicas: 2                              # decode 副本数；想交给自动扩缩就换成 scaling
  router:
    gateway: {}                            # 用集群默认的 Gateway
    route: {}                              # 控制器创建 HTTPRoute
    scheduler: {}                          # 部署 EPP + InferencePool（llm-d Router）
  template:
    containers:
    - name: main                           # 名字必须是 main，才能与 well-known config 里的容器合并
      env:
      - name: VLLM_ADDITIONAL_ARGS         # 追加到 vllm serve 后面的参数
        value: "--max-model-len 16384"
      resources:
        limits:
          nvidia.com/gpu: "4"
          rdma/rdma_shared_device_a: 1
      startupProbe:                        # 只把宽限从 10 分钟放到 30 分钟，路径和端口沿用默认
        periodSeconds: 30
        failureThreshold: 60
  prefill:
    replicas: 4
    parallelism:
      tensor: 2
    template:
      containers:
      - name: main
        env:
        - name: VLLM_ADDITIONAL_ARGS
          value: "--max-model-len 16384"
        resources:
          limits:
            nvidia.com/gpu: "2"
            rdma/rdma_shared_device_a: 1
```

用户没写镜像、`vllm serve` 命令和端口，也没写 KV 传输：这些来自控制器自动合并的 well-known config。PD 形态下，启动脚本发现镜像里有 NIXL、用户又没给 `--kv-transfer-config`，就自动加上 `NixlConnector`，prefill 侧 `kv_role` 是 `kv_producer`，decode 侧是 `kv_consumer`。

### 3. LLMInferenceService 的字段

上面用到的字段，加上没用到的，按 `LLMInferenceServiceSpec` 的结构列在一起：

- `model`：LLMModelSpec——`uri`（hf:// s3:// pvc:// oci://，storage-initializer 据此下载）、`name`（请求里的 model 字段，默认 `metadata.name`）、`lora`（`adapters[]`、`maxRank` → `--max-lora-rank`、`maxAdapters` → `--max-loras`、`maxCpuAdapters` → `--max-cpu-loras`）
- `storageInitializer`：`enabled`：false 时不注入 init 容器（模型已由别的方式放好）
- （WorkloadSpec 内联）
  - `replicas`：静态副本数；与 `scaling` 互斥（类型上的 CEL 校验）
  - `scaling`：ScalingSpec——`minReplicas`、`maxReplicas`，再加 `keda` 或 `wva`，必须写一个且只能写一个
    - `keda`：自己写 `triggers[]`（就是 KEDA 的触发器），以及 `pollingInterval`、`cooldownPeriod`、`idleReplicaCount`、`fallback`、`advanced`；控制器原样写进它生成的 `ScaledObject`
    - `wva`：由 Workload Variant Autoscaler 算出期望副本数，再经 `hpa` 或 `keda` 执行。llm-d 从 v0.10.0 起把 WVA 的指南标为弃用，v1.1.0 的文档里已经没有它，新服务用 `keda`
  - `rolloutStrategy`：`maxUnavailable`、`maxSurge`，映射到生成的 Deployment 或 LWS
  - `parallelism`：ParallelismSpec——`tensor`、`pipeline`、`data`、`dataLocal`、`dataRPCPort`、`expert`
  - `template`：PodSpec——单节点时是唯一的 Pod；多节点时是 head/leader；PD 时顶层是 decode
  - `worker`：PodSpec——出现即触发多节点（LWS）部署，控制器负责 head 与 worker 的发现
- `router`：RouterSpec——`route`（`{}` 表示由控制器创建 HTTPRoute；`http.refs` 引用自建的；`group`/`weight` 做多个 llmisvc 间的按权重分流）、`gateway`（`{}` 用默认 Gateway，`refs` 引用已有）、`ingress`（与前两者互斥）、`scheduler`（`{}` 即部署 EPP：`pool.spec` 内联 InferencePool 或 `pool.ref` 引用；`template` 是 EPP 的 PodSpec；`config.inline` / `config.ref` 是 EndpointPickerConfig；`replicas`）
- `prefill`：WorkloadSpec——出现即 PD 分离，"inspired by the llm-d architecture"，prefill 与 decode 各自独立扩缩
- `tracing`：TracingSpec——`exporterEndpoint`、`sampler`、`samplerArg`
- `baseRefs`：`[]LocalObjectReference` → LLMInferenceServiceConfig，按顺序合并，后者覆盖前者，本对象 spec 优先级最高

`LLMInferenceServiceConfig` 与 `LLMInferenceService` 共用 `LLMInferenceServiceSpec`——它就是一份可以被继承的 spec 模板。

### 4. 控制器生成什么

#### 4.1 按 spec 的形状选配置

`pkg/controller/v1alpha2/llmisvc/config_merge.go` 的 `combineBaseRefsConfig` 按 spec 的形状决定合并哪些 `LLMInferenceServiceConfig`（名字前缀由环境变量 `LLM_INFERENCE_SERVICE_CONFIG_PREFIX` 决定，默认 `kserve-`）：

| spec 的形状 | 合并的 config | 内容 |
|---|---|---|
| `router.scheduler` 非空且 pool 无 ref | `kserve-config-llm-scheduler` | EPP Deployment + InferencePool 的模板 |
| `router.route` 非空且无 `http.refs` | `kserve-config-llm-router-route` | HTTPRoute 模板 |
| `prefill` 为空 且 `worker` 为空 | `kserve-config-llm-template` | 单节点：一个 Deployment |
| `prefill` 为空 且 `worker` 非空 | DP：`kserve-config-llm-worker-data-parallel`<br/>PP：`kserve-config-llm-worker-pipeline-parallel`（要自己建） | 多节点：一个 LWS |
| `prefill` 非空 | `*-prefill-template` / `*-decode-template` /<br/>`*-prefill-worker-{data,pipeline}-parallel` / `*-decode-worker-{data,pipeline}-parallel` | prefill 侧 / decode 侧各自按上面的规则选 |
| `tracing` 非空 | `kserve-config-llm-tracing` | |

Table: combineBaseRefsConfig 的合并规则

PP 那几份 config 代码会去找，但 KServe 的安装包里没有带。只写 `parallelism.pipeline` 而不自己建这份 config，服务会停在 `ConfigNotFound`；TP × PP 的跨机副本（[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html#三leaderworkerset多-pod-一副本)），直接用 LWS 更省事。

#### 4.2 逐层覆盖

选中的 config 先合并，再叠上用户的 `baseRefs`，最后叠上本对象自己的 spec。后面的覆盖前面的，没写的字段沿用前面的值：

![LLMInferenceService 的配置逐层合并](/img/in-post/choosing-a-serving-platform-kserve-llm-d-dynamo-config-layers.svg)

**说明**：

- **`baseRefs` 适合放团队的公共约定**：图里平台团队把镜像换成上游的 `vllm/vllm-openai:v0.35.0`，把宽限期放到 180 秒，每个服务引用它就行。
- **用户只写自己关心的**：GPU 数和 `startupProbe` 的宽限。
- **改了却没生效，按这张图从下往上找**：是不是下面某一层又写了同一个字段。容器按名字合并，名字不是 `main`，会变成多出来的一个容器。

#### 4.3 启动命令和默认值

well-known config 的实体在 `config/llmisvcconfig/`。`config-llm-template.yaml` 里的 `main` 容器用 `ghcr.io/llm-d/llm-d-cuda:v0.9.0` 镜像（llm-d 已弃用这个镜像、改推上游的 `vllm/vllm-openai`，KServe 0.21 的默认值还没换；要换就在 `template` 的 `main` 容器里写 `image`），入口脚本先按 `KSERVE_INFER_ROCE` 探测 RoCE 网卡并设置 `NCCL_IB_HCA` / `UCX_NET_DEVICES`，最后执行：

{% raw %}
```text title="config-llm-template.yaml 的 vllm serve 入口"
vllm serve /mnt/models
  --served-model-name "{{ .Spec.Model.Name }}" "publishers/{{ .ObjectMeta.Namespace }}/models/{{ .Spec.Model.Name }}"
  --port 8000
  ${ACCESS_LOG_ARGS} ${SHUTDOWN_TIMEOUT_ARGS} ${KV_TRANSFER_ARGS}
  {{- if and .Spec.Parallelism .Spec.Parallelism.Tensor }} --tensor-parallel-size {{ .Spec.Parallelism.Tensor }}{{- end }}
  ${VLLM_ADDITIONAL_ARGS} $@
```
{% endraw %}

中间三组参数由脚本按 vLLM 版本决定加不加。其中 `SHUTDOWN_TIMEOUT_ARGS` 就是[按组 drain](/inference-replicas-and-autoscaling.html#五按组-drain缩容与升级时排空在途请求)要用的 `--shutdown-timeout`，它的值由控制器算：

```text title="控制器给在途请求留的时间"
宽限期 60 秒 − preStop 15 秒 − 余量 5 秒 = 40 秒
```

40 秒对长的流式回答不够，更长的仍会被切断。要写完它们，在 `template` 或 `baseRefs` 里把 `terminationGracePeriodSeconds` 调大：上一小节图里的 180 秒对应 160 秒。

#### 4.4 嵌入的 llm-d 路由

`config-llm-scheduler.yaml` 里 EPP（Endpoint Picker，替网关决定请求发给哪个 Pod）的镜像是 `ghcr.io/llm-d/llm-d-router-endpoint-picker:v0.10.0`，参数 `--pool-name` / `--pool-namespace` 指向控制器创建的 InferencePool——**这就是 llm-d 被嵌入 KServe 的方式**。KServe 不自己实现调度器，它生成 llm-d Router 的 EPP Deployment、GIE 的 `InferencePool`（一组可以互换的模型服务 Pod）与 Gateway API 的 `HTTPRoute`，把 Gateway → EPP → Pod 这条链接起来。[《模型网关》](/model-gateway-replica-routing-and-canary.html)会从网关的角度再看这条链。

#### 4.5 多节点

多节点走 `workload_multi_node.go`：`expectedMainMultiNodeLWS` / `expectedPrefillMultiNodeLWS` 生成 `LeaderWorkerSet`，`reconcileMultiNodeWorkload` 用 `PreserveLWSReplicas` 选项保留外部扩缩容器改过的副本数。也就是说，`LLMInferenceService` 多节点形态的底层仍是 LWS。

#### 4.6 请求路径与排障

把第 2 节那个 PD 分离示例交给控制器，生成物与请求路径如下。上排是 spec 的三块字段，下面是 K8s 里实际出现的对象；实线是控制器的"生成 / 引用"关系，虚线是运行时的请求流——两者是两回事，排障时要分开看：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：LLMInferenceService 的生成物与请求路径：spec 的三块字段生成 HTTPRoute、InferencePool、EPP 与 prefill / decode 的 LWS，实线是生成或引用、虚线是请求流
flowchart TB
    subgraph spec["LLMInferenceService llama-70b（用户写的）"]
        Srouter["<b>router:</b><br/>• gateway #123;#125;<br/>• route #123;#125;<br/>• scheduler #123;#125;"]
        Swork["<b>model.uri pvc://…</b><br/>• template(TP=4, replicas 2)<br/>• prefill(TP=2, replicas 4)"]
        Sscaling["<b>scaling</b><br/>• 顶层 scaling：decode<br/>• prefill.scaling：prefill（可选）"]
    end
    GW["<b>Envoy（Gateway 的数据面）</b><br/>• 请求与响应都经过它"]
    HR["<b>HTTPRoute</b><br/>• parentRef → 默认 Gateway<br/>• backendRef → InferencePool"]
    IP["<b>InferencePool llama-70b</b><br/>• selector: llm-d 标签<br/>• endpointPickerRef → EPP"]
    EPP["<b>Deployment EPP</b><br/>• llm-d-router-endpoint-picker<br/>• --pool-name llama-70b"]
    PRE["<b>Deployment prefill（有 worker 时为 LWS）</b><br/>• 4 × 2 GPU<br/>• kv_producer<br/>• pvc 直挂 /mnt/models"]
    DEC["<b>Deployment decode（有 worker 时为 LWS）</b><br/>• 2 × 4 GPU<br/>• kv_consumer<br/>• PD sidecar + vLLM<br/>• pvc 直挂 /mnt/models"]
    SO["<b>HPA / KEDA ScaledObject</b><br/>• decode 与 prefill 各一个"]
    Srouter --> HR
    HR -- "backendRef" --> IP
    IP -- "endpointPickerRef" --> EPP
    Swork --> PRE
    Swork --> DEC
    Sscaling --> SO
    SO -- "/scale" --> PRE
    SO -- "/scale" --> DEC
    HR -- "parentRef" --> GW
    GW -. "1. 按 HTTPRoute 匹配，backend 是 pool 而非 Service" .-> IP
    GW -. "2. ext_proc 问 EPP 发给谁" .-> EPP
    EPP -. "3. 回 decode Pod + x-prefiller-host-port" .-> GW
    GW -. "4. 转发到 decode Pod" .-> DEC
    DEC -. "5. sidecar 先把请求转给 prefill" .-> PRE
    PRE -. "6. KV 经 NIXL / RDMA 直传" .-> DEC
    classDef user fill:#fef3c7,stroke:#b45309;
    classDef obj fill:#dbeafe,stroke:#1d4ed8;
    classDef eng fill:#dcfce7,stroke:#15803d;
    class Srouter,Swork,Sscaling user;
    class GW,HR,IP,EPP,SO obj;
    class PRE,DEC eng;
```

排障时按这张图找对象：

- `kubectl get httproute,inferencepool,deploy,lws -n serve` 能看到全部生成物；
- 图里第 3 步的头是 KServe 内置的 EPP v0.10.0 发的；llm-d-router v1.1.0 改叫 `x-llm-d-prefiller-host-port`，旧名暂时一起发，自己换 EPP 镜像后按新名找；
- 请求 5xx 先看 EPP 日志（是否选到了 Pod），再看 decode Pod 的 vLLM 日志（KV 是否收到）；
- 改了 `template` 却没生效，多半是 well-known config 与本对象 spec 的合并优先级问题。

### 5. 权重从哪来

权重到达新副本的四条路和各自的耗时，见[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html#3-权重到达新副本的四条路)。在 KServe 里，走哪条路，看 `uri` 的前缀。

`InferenceService` 由 Pod webhook `pkg/webhook/admission/pod/storage_initializer_injector.go` 注入，`LLMInferenceService` 由控制器在生成 Pod 模板时处理（`pkg/controller/v1alpha2/llmisvc/workload_storage.go` 的 `attachModelArtifacts`，只认 `pvc://`、`hf://`、`s3://`、`oci://`、`oci+native://`）；两边都按 `storageUri` 的 scheme 分三条路（scheme 常量在 `pkg/constants/constants.go`）：

- **`pvc://<claim>[/path]`**：`CommonStorageInitialization` 把 PVC URI 单独分出来，"直接作为卷挂载，不需要 init 容器"，卷名 `kserve-pvc-source`，挂到 `/mnt/models`（默认只读，注解可改）。
- **`s3://`、`gs://`、`hf://`、`https://`**：注入名为 `storage-initializer` 的 initContainer（镜像 `kserve/storage-initializer`），下载到 emptyDir 卷 `kserve-provision-location`，主容器再从 `/mnt/models` 读。下载由 `ClusterStorageContainer`（`pkg/apis/serving/v1alpha1/storage_container_types.go`）按 URI 前缀匹配容器镜像与凭据，`predictor.storageContainerName` 可指定。
- **`oci://`**：模型打成 OCI 镜像。`InjectModelcar` 有两种模式：默认的 **modelcar** 是一个 sidecar 容器，与主容器共享进程命名空间，主容器通过 `/proc/<pid>/root` 的符号链接读它的文件系统；`oci+native://` 走 K8s 的 `ImageVolumeSource`（image volume），把镜像直接作为卷挂载。

`LLMInferenceServiceSpec.storageInitializer.enabled: false` 关掉注入，用于权重已经由别的机制放好的场景。KServe 还有一组 `LocalModelCache` / `LocalModelNodeGroup` / `LocalModelNode` CRD（`pkg/apis/serving/v1alpha1/local_model_cache_types.go`，`sourceModelUri`、`modelSize`、`nodeGroups`），把模型预先拉到一组节点的本地盘上，Pod 调度到这些节点时直接用，这就是节点缓存那条路。

### 6. 把扩缩容写进同一份声明

`LLMInferenceService` 生成的副本，不要再手写 `ScaledObject`。把[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html#1-完整的-scaledobject)里的 `fallback`、`advanced` 和三个触发器写进 `scaling.keda`，并去掉 `replicas`。下面的服务不做 PD 分离，所以每个副本 56 的阈值可以照用：

```yaml title="LLMInferenceService 里的 scaling.keda"
apiVersion: serving.kserve.io/v1alpha2
kind: LLMInferenceService
metadata:
  name: llama-70b
  namespace: serve
spec:
  # model、router、template 同第 2 节，去掉 prefill
  scaling:
    minReplicas: 2
    maxReplicas: 8
    keda:
      fallback: { failureThreshold: 4, replicas: 2, behavior: currentReplicasIfHigher }
      advanced:
        horizontalPodAutoscalerConfig:
          behavior:
            scaleUp:
              stabilizationWindowSeconds: 0
              policies:
              - { type: Pods, value: 4, periodSeconds: 60 }
            scaleDown:
              stabilizationWindowSeconds: 900
              policies:
              - { type: Pods, value: 1, periodSeconds: 300 }
      triggers:                          # 和 ScaledObject 的 triggers 同一个类型，原样写进去
      - type: prometheus
        name: running
        metricType: AverageValue
        metadata:
          serverAddress: http://prometheus-k8s.monitoring.svc:9090
          query: >-
            sum(vllm:num_requests_running{namespace="serve", pod=~"llama-70b-kserve-.*"})
          threshold: "56"
      - type: prometheus
        name: waiting
        metricType: AverageValue
        metadata:
          serverAddress: http://prometheus-k8s.monitoring.svc:9090
          query: >-
            sum(vllm:num_requests_waiting{namespace="serve", pod=~"llama-70b-kserve-.*"})
          threshold: "4"
      - type: cron
        name: evening-peak
        metadata:
          timezone: Asia/Shanghai
          start: "48 19 * * *"
          end: "30 23 * * *"
          desiredReplicas: "6"
```

控制器据此生成名为 `llama-70b-kserve-keda` 的 `ScaledObject`，目标是 Deployment `llama-70b-kserve`（有 `worker` 时是 LWS）。做 PD 分离时，这里的 `scaling` 只管 decode，prefill 另写 `prefill.scaling`，生成 `llama-70b-kserve-prefill-keda`。那时要改两处：prefill 也上报 `num_requests_running`，查询要加 `pod!~"llama-70b-kserve-prefill-.*"` 把两边分开；56 来自不分离的副本，decode 副本要重新压测饱和点。

生成的 `ScaledObject` 和手写的一样工作。把创建副本和扩缩容放在一张图上：

![Serving 平台的控制面、副本形态与扩缩容回路](/img/in-post/choosing-a-serving-platform-kserve-llm-d-dynamo-control-plane-replicas-and-scaling.svg)

**说明**：

- **①②③ 创建副本**：KServe 控制器把 `LLMInferenceService` 展开成 LWS（或 Deployment）与 `InferencePool`，LWS 控制器按 group 建 Pod，Pod 起来后从存储加载权重。
- **④⑤⑥ 扩缩容回路**：Prometheus 抓 Pod 的 `/metrics`，HPA 每次同步时经 KEDA 查一次，再改 LWS 的副本数。合起来约 1 分钟。
- **副本 A 和副本 B**：A 是一个 Pod 占 4 张卡。B 的两个 Pod 是一个 group，请求只进 leader，扩缩容按 group 计数。
- **最下面一行是可以替换的部分**：控制面可以换成 llm-d 的配方、Dynamo 或 KubeRay，引擎可以换成 Triton 或 SGLang。HPA 与 KEDA 只要求对象有 `/scale` 子资源。

缩零对应的写法是 `scaling.keda.idleReplicaCount: 0`。Knative 模式的 `InferenceService` 用 KPA 缩零，由 activator 缓冲请求，同样躲不开权重加载。

### 7. 两个版本按权重分流

换模型版本时，新旧两个 `LLMInferenceService` 可以挂在同一个入口下，按比例分流。做法是给它们写同一个 `route.group`，再各写一个 `weight`：

```yaml title="两个 LLMInferenceService 组成一个路由组"
apiVersion: serving.kserve.io/v1alpha2
kind: LLMInferenceService
metadata: { name: llama-70b-v1, namespace: serve }
spec:
  model: { uri: "pvc://llama-70b-v1", name: llama-70b }   # 两边的 name 必须相同
  router:
    gateway: {}
    scheduler: {}
    route: { group: llama-70b, weight: 9 }
---
apiVersion: serving.kserve.io/v1alpha2
kind: LLMInferenceService
metadata: { name: llama-70b-v2, namespace: serve }
spec:
  model: { uri: "pvc://llama-70b-v2", name: llama-70b }
  router:
    gateway: {}
    scheduler: {}
    route: { group: llama-70b, weight: 1 }
  # 两边其余的字段（template、parallelism 等）略
```

**说明**：

- 控制器把组里所有成员的 `InferencePool` 写进 `HTTPRoute` 的 `backendRefs`，`weight` 是比例，不是百分比：上面是 9 : 1。
- 组只在一个命名空间内有效。成员的 `model.name` 或 LoRA 列表不一致，对象状态里会报出来，不一致的成员不进分流。
- 停掉的成员会从 `backendRefs` 里整个去掉，不是把权重写成 0，因为有的网关在权重为 0 时仍会漏流量过去。
- 每个成员另有自己的路径 `/<命名空间>/<名字>/…`，不参与分流，可以用来单独验证新版本。

分流之外的会话保持、按 header 定向，见[《模型网关》](/model-gateway-replica-routing-and-canary.html#2-按会话哈希与按-header-定向)；放量看哪些指标、什么时候退回，见[《模型评测与发布》](/model-evaluation-and-release.html)。

## 三、llm-d：自己拼装的同一套组件

### 1. 三个核心概念

llm-d 把一个 LLM 服务拆成三个核心概念：Router、InferencePool 和 Model Server。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：llm-d 的组件关系：Router 按 InferencePool 找到候选 Pod，EPP 用模型服务器上报的状态选一个
flowchart TB
    C["客户端"]
    subgraph R["llm-d Router（Helm 安装）"]
        direction TB
        PX["<b>Proxy</b><br/>• Envoy 等 L7 代理<br/>• 请求和响应都经过它"]
        EPP["<b>EPP</b><br/>• 过滤、打分、选一个 Pod<br/>• PD 分离时选两个"]
        PX -->|"ext_proc：发给谁？"| EPP
        EPP -->|"目标 Pod 的地址"| PX
    end
    IP["<b>InferencePool</b><br/>• 标签选择器：哪些 Pod 服务这个模型<br/>• 引用哪个 EPP"]
    subgraph M["Model Server（Kustomize 安装）"]
        direction TB
        P1["<b>vLLM Pod 1</b><br/>• /metrics：排队数、KV 使用率<br/>• 可选：KV 事件"]
        P2["<b>vLLM Pod 2</b><br/>• /metrics：排队数、KV 使用率<br/>• 可选：KV 事件"]
    end
    C --> PX
    PX -->|"转发请求"| P1
    IP -.->|"给出候选 Pod"| EPP
    P1 -.->|"状态"| EPP
    P2 -.->|"状态"| EPP
    classDef rt fill:#e3f2fd,stroke:#1565c0;
    classDef api fill:#fff3e0,stroke:#ef6c00;
    classDef eng fill:#e8f5e9,stroke:#2e7d32;
    class PX,EPP rt;
    class IP api;
    class P1,P2 eng;
```

**说明**：

- **llm-d Router**：请求的入口，做 LLM 感知的负载均衡、排队与策略执行。它由两部分组成——**Proxy**（`router/proxy.md`）是一个符合 GIE 规范的 L7 代理，接收请求后通过 `ext-proc` 协议咨询 EPP；**EPP（Endpoint Picker）**（`router/epp.md`）是路由引擎，按实时指标、KV cache 亲和与配置的策略给模型服务器 Pod 打分并选出目标。EPP 的代码在 llm-d-router 仓库的 `pkg/epp/` 目录。
- **InferencePool**：来自 GIE 的 API（`inference.networking.k8s.io/v1`，GIE 仓库只保留 InferencePool API、`apix/v1alpha1` 扩展 API、轻量参考 EPP `pkg/lwepp` 与 conformance），用标签选择器把服务同一基础模型的 Pod 归为一组，文档称之为 "LLM-optimized Service"。pool 内可以再按 Pod 标签区分角色（`llm-d.ai/role` 区分 prefill 与 decode）；不同精度或成本档位（如 BF16 与 FP8）则是两个独立的 pool，用 `HTTPRoute` 权重在池间切流（[《模型网关》](/model-gateway-replica-routing-and-canary.html#1-池间按权重httproute)）。
- **Model Server**：vLLM 或 SGLang。引擎要按 model server protocol 暴露排队数、运行数、KV 使用率等指标，EPP 才能打分；这份接口清单与各引擎的指标对应名见[《模型网关》](/model-gateway-replica-routing-and-canary.html#3-引擎给了什么model-server-protocol)。

三个概念在一条请求上怎样协作——EPP 的请求控制流水线、filter / scorer / picker 的插件链、PD 分离时一次选出 prefill 与 decode 两个 Pod 的时序——属于路由，在[《模型网关》](/model-gateway-replica-routing-and-canary.html#四epp-怎样挑副本)展开。部署这一侧只需要记住一点：**EPP 的所有评分输入都来自 Model Server 的指标约定**——引擎不导出 `vllm:kv_cache_usage_perc` 或不发 KV 事件，对应的打分器就给所有副本同分，选择只由其余打分器决定。

高级模式在此之上叠加：KV cache 管理（前缀感知路由的近似与精确两种、`KVEvents` 驱动的 KV-Cache Indexer、CPU/SSD 分层卸载、P2P 前缀共享）、PD 分离（Router 同时选 prefill 与 decode 端点，decode Pod 上的 sidecar 协调 KV 传输，见[《模型网关》](/model-gateway-replica-routing-and-canary.html#5-pd-分离一次选两个-pod)）、预测延迟路由（XGBoost 在线训练的 latency predictor sidecar）、批处理、自动扩缩容。

### 2. 交付物

`docs/api-reference/artifacts.md` 列出发布产物，按 v1.1.0 整理如下：

| 类别 | 内容 |
|---|---|
| CRD | InferencePool（GIE）；InferenceObjective、InferenceModelRewrite（llm-d-router） |
| Router Helm | `oci://ghcr.io/llm-d/charts/llm-d-router-standalone`：InferencePool + EPP + 同 Pod 的 Envoy sidecar，不需要 K8s Gateway<br/>`oci://ghcr.io/llm-d/charts/llm-d-router-gateway`：EPP + InferencePool，接已有 Gateway（Istio、AgentGateway、Envoy AI Gateway（现名 Agent Router）、GKE 等）<br/>chart 源码在 llm-d-router 仓库的 `config/charts/` |
| 镜像 | `ghcr.io/llm-d/llm-d-router-endpoint-picker`（EPP）、`llm-d-router-disagg-sidecar`（PD 的 sidecar） |
| Model Server | 用上游镜像 `vllm/vllm-openai`、`lmsysorg/sglang`；llm-d 自建的 `llm-d-cuda` / `llm-d-aws` / `llm-d-rocm` / `llm-d-cpu` 都已弃用，仍在发布的是 `llm-d-xpu`、`llm-d-xpu-sglang` |
| 部署方式 | Kustomize：`guides/recipes/modelserver/` 的 base（single-host、multi-host）+ components（镜像、模型缓存、监控、优雅退出）<br/>+ 各 guide 的 overlay（`patch-decode.yaml` / `patch-prefill.yaml`） |

Table: llm-d 的交付物

**模型服务器用 Kustomize（`guides/recipes/`）部署**，Router 用 Helm。guide 里的模型服务器就是普通的 `Deployment`（单机形态）或 `DisaggregatedSet`（PD 分离、wide-EP），加上 llm-d 需要的标签（`llm-d.ai/model`、`llm-d.ai/role`、`llm-d.ai/inference-serving`）与 vLLM 参数。

### 3. well-lit paths

`guides/README.md` 把经过测试与基准的部署配方分成几组：

| 分组 | 路径 |
|---|---|
| Intelligent Routing | Optimized Baseline（前缀缓存 + 负载感知路由）<br/>Predicted Latency-Based Routing |
| Advanced KV-Cache Management | Precise Prefix Cache Routing<br/>Tiered Prefix Cache<br/>P2P KV Cache Sharing（实验）<br/>Hyperconverged CephFS KV-Cache Offloading |
| Serving Large Models | Prefill/Decode Disaggregation（gpt-oss-120b，默认 1 × TP=1 prefill + 1 × TP=4 decode）<br/>Wide Expert-Parallelism（DeepSeek-R1 跨节点 DP/EP） |
| Multimodal / Stateful APIs | 多模态与 Omni 模型<br/>Responses API（实验） |
| Models | 按「模型 + 加速器」调好的整套配方：DeepSeek-V4、GLM-5.2、Kimi-K3.1-Pro、Nemotron 3 Ultra、Qwen3.5-397B |
| Operations | 自动扩缩容（KEDA + EPP 指标）<br/>加快启动（Fast Model Actuation、Pod Snapshots、ModelExpress P2P）<br/>滚动发布<br/>Flow Control、多池、多模型路由<br/>Batch Serving<br/>RL 等集成 |

Table: llm-d 的 well-lit paths

每条路径两件东西：Router 的 Helm values（EPP 的 `EndpointPickerConfig` 插件链）与模型服务器的 Kustomize overlay。PD 路径的 `router/pd-disaggregation.values.yaml` 用两个 `schedulingProfiles` 分别选出 prefill 与 decode 端点，插件链见[《模型网关》](/model-gateway-replica-routing-and-canary.html#5-pd-分离一次选两个-pod)。什么时候该用 PD，`docs/architecture/disaggregation/pd-disaggregation.md` 说得清楚：中大模型、长输入（10k ISL 而不是 200）、稀疏 MoE（mixture of experts，混合专家模型） 才值得分离；prefill 用少并行多副本、decode 用多并行少副本；调 xPyD 比例，例如 5k 输入、250 输出的 gpt-oss-120b 用 8 个 TP=1 的 prefill 配 2 个 TP=4 的 decode。

### 4. 与 KServe 的关系

`artifacts.md` 的提示直接说明了分工："llm-d 遵循模块化部署模式，允许逐步采用功能。寻求单一 CRD 驱动部署模式的用户应考虑 KServe 的 LLMInferenceService。" 反过来看第二章：KServe 的 `LLMInferenceService` 生成的 EPP 镜像是 `llm-d-router-endpoint-picker`，decode Pod 里的 sidecar 是 `llm-d-router-disagg-sidecar`，PD 分离的注释写 "inspired by the llm-d architecture"。两者的关系是：**llm-d 定义架构与组件（Router/EPP、InferencePool 的用法、模型服务器的标签与参数约定、well-lit paths），KServe 把这套架构包成一个 CRD 加一组可继承的 config**。用 llm-d 原生方式，你直接改 Helm values 与 Kustomize overlay，每个组件都看得见；用 KServe，你写一个 spec，控制器替你生成 Deployment / LWS、InferencePool、EPP、HTTPRoute 并维持一致。前者适合要精细控制路由插件与引擎参数的团队，后者适合要给多个团队提供自助入口的平台。

## 四、Dynamo：从入口管到扩缩容

Dynamo 是 NVIDIA 开源的推理编排框架（Apache-2.0，核心用 Rust 写），和 llm-d 解决的是同一类问题：很多个引擎副本怎样组成一个服务。它不替代引擎，worker 里跑的仍是 vLLM、SGLang 或 TensorRT-LLM。和前面几章的组件相比，它管的范围最大：请求入口、路由、PD 分离、定初始配置、扩缩容、K8s 对象，都由它自己的组件完成，也不要求集群里有 Gateway API。

### 1. Dynamo 的组件与职责

| 组件 | 做什么 | 跑在哪里 |
|---|---|---|
| Frontend | OpenAI 兼容的 HTTP 入口：套 chat template、分词、校验，最后把 token 转回文本 | 独立的 Pod，不占 GPU |
| Router | 给每个请求选 worker；手里有一份「哪个 worker 有哪些前缀块」的索引，和每个 worker 的在途负载 | Frontend 进程内 |
| Worker | 包了一层 Dynamo 运行时的引擎，如 `python3 -m dynamo.vllm`；分 `prefill`、`decode` 和两段都做的 `worker` 三种 | GPU Pod |
| NIXL（NVIDIA Inference Xfer Library） | 把 KV cache 从 prefill 的显存直接传到 decode 的显存 | worker 进程内 |
| Planner | 看负载或延迟目标，改各组 worker 的副本数 | 独立的 Pod，可以不装 |
| Profiler | 部署之前估算：给定模型、GPU 型号和延迟目标，该用什么配置 | 一次性的 Job |
| Operator | 把 `DynamoGraphDeployment` 展开成 Pod | 集群级，装一次 |

Table: Dynamo 的组件、职责与位置

它们之间有三条互相独立的通路：

![Dynamo 的组件与三条通路：发现、请求、事件](/img/in-post/choosing-a-serving-platform-kserve-llm-d-dynamo-dynamo-components.svg)

**说明**：

- **发现**：worker 起来后把自己登记到 K8s（`DynamoWorkerMetadata` 加 EndpointSlice），Frontend 从这里知道有哪些 worker、各是什么角色。在 K8s 里不需要另装 etcd。
- **请求**：Frontend 直接连 worker，默认走 TCP，可以换成 NATS。
- **事件**：worker 每写入或淘汰一块 KV 就发一个事件，默认走 ZMQ，Router 用它更新前缀索引。
- **绿线**是 KV 数据，只在两个 worker 之间走，不经过 Frontend。
- **图里省了两条线**：prefill worker 同样要登记自己；Planner 改副本数要经过 K8s，不是直接改 Pod。

和 llm-d 最大的结构差别在入口：llm-d 的请求先到 Envoy，Envoy 再问 EPP「发给谁」；Dynamo 的 Frontend 自己就是入口，选 worker 是进程内的一次函数调用。

### 2. 一个 PD 分离的请求在 Dynamo 里怎样走

PD 分离时，一个请求要选两次 worker：

```mermaid
%% 图：Dynamo 里一个 PD 分离请求的路径：先选 prefill，再选 decode，KV 由 decode 直接去拉
sequenceDiagram
    participant C as 客户端
    participant F as Frontend（含 Router）
    participant P as prefill worker
    participant D as decode worker

    C->>F: 1. POST /v1/chat/completions
    Note over F: 2. 套 chat template、分词<br/>按成本选出 prefill worker
    F->>P: 3. token 序列
    Note over P: 4. 算完整段 prompt，KV 留在显存里
    P-->>F: 5. disaggregated_params（KV 在哪里、怎样取）
    Note over F: 6. 按 decode 负载选出 decode worker
    F->>D: 7. token 序列 + disaggregated_params
    D->>P: 8. NIXL：从 prefill 的显存读 KV
    loop 每个输出 token
        D-->>F: 9. token id
        F-->>C: 10. 反分词后的文本（SSE）
    end
```

**说明**：

- 第 5 步返回的只是一份「取件单」，KV 本身还在 prefill 的显存里，第 8 步才由 decode 来取。
- 第 8 步没有 RDMA 时会退回 TCP，能跑通但延迟很差；生产环境要给两组 worker 都配上 RDMA（[《RDMA 进容器》](/rdma-networking-in-containers.html)）。
- prefill worker 全部不可用时，请求默认直接失败，不会让 decode worker 把两段都做完；想要这种回退，要给 Frontend 加 `--decode-fallback`。

### 3. 一份完整的 `DynamoGraphDeployment`

用户声明的对象是 `DynamoGraphDeployment`（下称 DGD），`spec.components` 里一项是一组同样的 Pod。下面把 70B 模型部署成 1 个 prefill 加 1 个 decode，各占 4 张卡：

```yaml title="70B 模型 PD 分离的 DynamoGraphDeployment"
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: llama-70b
  namespace: serve
spec:
  components:
  - name: Frontend
    type: frontend
    replicas: 2
    podTemplate:
      spec:
        containers:
        - name: main                       # 主容器必须叫 main，operator 按这个名字合并默认值
          image: nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.8.0
          command: ["python3", "-m", "dynamo.frontend"]
          args: ["--router-mode", "kv"]    # 不写就是 round-robin
  - name: prefill
    type: prefill
    replicas: 1
    sharedMemorySize: 16Gi                 # 挂成 /dev/shm，TP 的多个进程要用
    scalingAdapter: {}                     # 生成 llama-70b-prefill，副本数交给 Planner 或 KEDA
    podTemplate:
      spec:
        terminationGracePeriodSeconds: 960 # 默认 60，长请求排不完，见第 7 节
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0
          command: ["python3", "-m", "dynamo.vllm"]
          args:
          - --model=meta-llama/Llama-3.3-70B-Instruct
          - --tensor-parallel-size=4
          - --disaggregation-mode=prefill
          - --kv-transfer-config={"kv_connector":"NixlConnector","kv_role":"kv_producer"}
          - --enable-prefix-caching
          - --kv-events-config={"enable_kv_cache_events":true}   # 不发事件，路由器就不知道谁有缓存
          envFrom:
          - secretRef: { name: hf-token-secret }
          resources:
            limits: { nvidia.com/gpu: "4", rdma/ib: "1" }
            requests: { nvidia.com/gpu: "4", rdma/ib: "1" }
          securityContext:
            capabilities: { add: ["IPC_LOCK"] }                  # RDMA 注册内存要用
  - name: decode
    type: decode
    replicas: 1
    sharedMemorySize: 16Gi
    scalingAdapter: {}
    podTemplate:
      spec:
        terminationGracePeriodSeconds: 960
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0
          command: ["python3", "-m", "dynamo.vllm"]
          args:
          - --model=meta-llama/Llama-3.3-70B-Instruct
          - --tensor-parallel-size=4
          - --disaggregation-mode=decode
          - --kv-transfer-config={"kv_connector":"NixlConnector","kv_role":"kv_consumer"}
          envFrom:
          - secretRef: { name: hf-token-secret }
          resources:
            limits: { nvidia.com/gpu: "4", rdma/ib: "1" }
            requests: { nvidia.com/gpu: "4", rdma/ib: "1" }
          securityContext:
            capabilities: { add: ["IPC_LOCK"] }
```

**说明**：

- **`--model` 之后都是 vLLM 自己的参数**，`dynamo.vllm` 原样转给引擎，只有 `--disaggregation-mode` 是 Dynamo 加的。
- **`rdma/ib` 这个资源名**由集群的 RDMA device plugin 决定，按自己集群的改。
- **一个副本跨多台机器**时，给这一项加 `multinode: { nodeCount: 2 }`。operator 会给 vLLM 补上 `--nnodes`、`--node-rank`、`--master-addr`，和[自己写 LWS 时](/inference-replicas-and-autoscaling.html#2-两台机器怎样组成一个引擎)手写的那几个参数是同一套。

DGD 往下展开成什么，由集群里装了什么决定。operator 按下面的顺序选一次，写进 DGD 的注解，之后不再改：

| 条件 | 生成的对象 |
|---|---|
| 装了 Grove（`dynamo-platform` 这个 chart 自带），DGD 没有用注解关掉它 | 一个 `PodCliqueSet`，管住所有组的 Pod |
| 没走 Grove，注解要求用 LWS 的 `DisaggregatedSet`，且至少两组是多机的 | LWS 的 [`DisaggregatedSet`](/inference-replicas-and-autoscaling.html#6-disaggregatedsetprefill-与-decode-作为一个对象) |
| 其余情况 | 每组一个 `DynamoComponentDeployment`：单机的展开成 Deployment，多机的展开成 LeaderWorkerSet |

Table: DGD 展开成哪种工作负载

**用了 Grove 也不等于有 gang。**Grove 只描述「哪些 Pod 要一起调度」，标准调度器不认这个描述；要真正做到同起同停，还得装 KAI Scheduler（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）。

### 4. 路由器怎样选 worker

`--router-mode kv` 下，路由器给每个 worker 算一个成本，选最小的。成本是两部分之和，单位都是 KV 块：还要算多少块 prefill（排队的加上这次没命中的），以及 decode 会有多挤（在途的块加上新请求的块）。所以命中多的 worker 不一定被选中，它也可能太忙。公式、例子和怎样调系数，和 llm-d 的打分方式放在一起讲，见[《模型网关》](/model-gateway-replica-routing-and-canary.html#五dynamo-的路由器把取舍写成一个公式)。

部署时只要记住一件事：**worker 要带 `--kv-events-config` 并打开事件**。漏了它，路由器不知道谁有缓存，只按负载选；服务不报错，只是缓存命中率一直上不去。

### 5. DGDR：只写目标，估出配置

第 3 节的 DGD 要自己定三件事：TP 取几、prefill 和 decode 各几个、何时加减副本。前两件可以交给 `DynamoGraphDeploymentRequest`（下称 DGDR），第三件交给 Planner。

DGDR 只写目标，不写配置：

```yaml title="只写目标的 DynamoGraphDeploymentRequest"
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeploymentRequest
metadata:
  name: llama-70b-request
  namespace: serve
spec:
  model: meta-llama/Llama-3.3-70B-Instruct
  backend: vllm
  workload: { isl: 4000, osl: 500 }      # 平均输入、输出 token 数
  sla: { ttft: 1000, itl: 30 }           # 毫秒
  searchStrategy: rapid
  autoApply: false                       # 默认 true，算完直接部署
```

| `searchStrategy` | 怎样得出配置 | 时间 | 占 GPU |
|---|---|---|---|
| `rapid`（默认） | 用性能模型估算 | 约 30 秒 | 不占 |
| `thorough` | 在真实 GPU 上逐个配置压测，只支持 PD 分离 | 2–4 小时 | 占 |

Table: DGDR 的两种搜索方式

`rapid` 给出的是估算值，上线前仍要自己压测一次。`autoApply: false` 会让它停在 `Ready`，先看一眼生成的 DGD 再部署。

### 6. Planner：按负载或延迟目标扩缩

**Planner** 是 DGD 里 `type: planner` 的一个组件，可以手写，也可以在 DGDR 的 `features.planner` 里打开。它不直接改 Pod，而是改 `scalingAdapter: {}` 生成的 `DynamoGraphDeploymentScalingAdapter`。它有两种判断方式：

- **看负载**：`optimization_target` 取 `throughput`（默认）时，prefill 看排队，decode 看 KV 占用，超过内置阈值就加副本。
- **看延迟目标**：取 `sla` 并给出 `ttft_ms`、`itl_ms`。这时有两个回路，见下图。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Planner 的两个回路：慢回路按预测定下限，快回路在下限之上按实际延迟加减
flowchart TB
    T["<b>流量</b><br/>• 请求数<br/>• 输入、输出长度"]
    E["<b>引擎的实时状态</b><br/>• 每步耗时<br/>• 排队的 token"]
    S["<b>慢回路：每 180 秒</b><br/>• 预测下一段的流量<br/>• 算出守住 TTFT、ITL 要几个副本"]
    F["<b>快回路：每 5 秒，默认关闭</b><br/>• 估算当前的 TTFT、ITL<br/>• 每次加减 1 个"]
    B["<b>收口</b><br/>• 不低于慢回路的下限<br/>• 不超过 max_gpu_budget"]
    D["<b>DynamoGraphDeploymentScalingAdapter</b><br/>• prefill、decode 各一个副本数"]
    T --> S
    E --> F
    S -->|"副本数下限"| B
    F -->|"期望副本数"| B
    B --> D
    classDef src fill:#f1f5f9,stroke:#64748b;
    classDef lp fill:#e3f2fd,stroke:#1565c0;
    classDef out fill:#e8f5e9,stroke:#2e7d32;
    class T,E src;
    class S,F lp;
    class B,D out;
```

**说明**：

- **慢回路按预测扩**：每次预测下一个间隔的流量，算出需要几个副本。它只往前看一个间隔，默认 180 秒，比 8 分钟的冷启动短；要让新副本赶在流量前就绪，得把 `throughput_adjustment_interval_seconds` 调到长于冷启动。
- **快回路负责纠偏**：预测错了、突发来了，由它按实际延迟补。它只能在慢回路给的下限之上加减，所以流量短暂变少时，不会把刚为高峰准备的副本缩掉。
- **官方建议两个都开**。

用之前要知道三点：

1. **`max_gpu_budget` 默认是 8 张卡。**TP=4 的 70B 每个副本占 4 张，两个就到顶了，不改就永远扩不到 6 个。
2. **延迟目标不是保证。**Planner 也绕不开冷启动：新副本仍要几分钟才就绪，[提前量的推演](/inference-replicas-and-autoscaling.html#七核心问题的数值推演)照样成立。
3. **可以不用 Planner。**`DynamoGraphDeploymentScalingAdapter` 有 `/scale` 子资源，[KEDA 的 `ScaledObject`](/inference-replicas-and-autoscaling.html#1-完整的-scaledobject) 把 `scaleTargetRef` 指过来就能用，定时触发也照样可用。两者只能选一个，否则会互相改副本数。

拿不准时先设 `advisory: true`：Planner 只记录它想怎么改，不真的动副本。

### 7. 缩容与故障：哪些默认值要改

缩容时，worker 收到 SIGTERM 后先把自己从发现里摘掉，再继续服务 5 秒，然后等在途请求写完，最多等 900 秒。这个顺序和[按组 drain](/inference-replicas-and-autoscaling.html#五按组-drain缩容与升级时排空在途请求)一样，但外层的宽限期不够：

| 默认行为 | 后果 | 怎么改 |
|---|---|---|
| Pod 的 `terminationGracePeriodSeconds` 是 60 秒，小于 worker 自己的 900 秒上限 | 超过一分钟的流式请求被 SIGKILL 切断 | 调到大于 5 + 900 秒，或者把 `DYN_RUNTIME_GRACEFUL_SHUTDOWN_TIMEOUT_SECS` 调小 |
| 请求迁移关闭（`--migration-limit 0`） | worker 崩溃时，正在写的请求直接失败 | Frontend 设 `--migration-limit` 大于 0：换一个 worker，带着已生成的 token 接着写。`n > 1` 和结构化输出不支持 |
| 过载拒绝关闭 | 所有 worker 都满了仍继续收请求，排队越来越长 | 给 Frontend 设忙碌阈值，超过后返回 HTTP 529，由客户端或上游网关重试 |
| 多个 Frontend 各记各的在途负载 | 几个副本同时把请求发给同一个「最空」的 worker | 设 `DYN_ROUTER_REPLICA_SYNC=true` 互相同步，尽力而为 |

Table: Dynamo 上线前要检查的默认值

前缀索引没有最后一行的问题：每个 worker 都保留一份自己的索引，新起的 Frontend 先向每个 worker 要一份完整快照，再接着听事件，所以多个 Frontend 看到的缓存是一致的。

## 五、通用服务框架：Triton 与 Ray Serve

前三章的平台都假设服务的是一个 LLM。还有两类需求它们不擅长：一个进程里服务几十个不同框架的小模型，以及用代码把多个阶段串起来。这两类各有一个通用框架。

### 1. Triton：model repository 与 config.pbtxt

Triton Inference Server 把"服务什么"表达成一个目录树（`triton-server docs/user_guide/model_repository.md`，`tritonserver --model-repository=<path>`，可指定多个，支持本地路径、S3、GCS、Azure）：

```text title="Triton model repository 的目录树"
<model-repository-path>/
  <model-name>/
    config.pbtxt
    [<output-labels-file> ...]
    [configs/ <custom-config-file>.pbtxt ...]
    <version>/            数字目录，一个版本一个
      <model-definition-file>
```

`config.pbtxt`（`model_configuration.md`）最少要有 `platform` 和/或 `backend`、`max_batch_size`、`input` 与 `output`。一个 TensorRT 模型的例子（文档原文的最小配置，加上实例组与动态批处理）：

```text title="一个 TensorRT 模型的 config.pbtxt"
name: "resnet50"
platform: "tensorrt_plan"
max_batch_size: 8
input [
  { name: "input0", data_type: TYPE_FP32, dims: [ 3, 224, 224 ] }
]
output [
  { name: "output0", data_type: TYPE_FP32, dims: [ 1000 ] }
]
instance_group [
  { count: 2, kind: KIND_GPU }          # 每张 GPU 两个执行实例，并发处理
]
dynamic_batching {
  preferred_batch_size: [ 4, 8 ]
  max_queue_delay_microseconds: 100
}
```

字段里和性能关系最大的两个：

- **`instance_group`**：`count`、`kind`、`gpus` 控制每张卡起几个实例、放在哪几张卡。
- **`dynamic_batching`**：把独立到达的请求合成一个 batch。`preferred_batch_size` 是优先凑的尺寸，`max_queue_delay_microseconds` 是一个请求最多为凑批等多久。

以优先凑 4 个、最多等 100 微秒为例：

![Triton 动态批处理：凑满就发，等到时限也发](/img/in-post/choosing-a-serving-platform-kserve-llm-d-dynamo-triton-dynamic-batching.svg)

**说明**：

- 凑到优先的尺寸就立刻发出；凑不到，等最早的那个请求满 100 微秒，有几个发几个。时限越大，批越大，延迟也越高。
- `preferred_batch_size` 一般不用写。文档只建议 TensorRT 模型为几个固定的 batch 尺寸各编译了一份优化时才写，不写就按 `max_batch_size` 凑。
- 其余可调的有 `preserve_ordering`、`priority_levels` 与队列策略；`max_batch_size` 为 0 表示模型不支持 Triton 的批处理。

> [!NOTE] LLM 的连续批处理在 Triton 里怎样表达
>
> 动态批处理以整个请求为单位：一批一起进、一起出。LLM 逐个 token 生成，要用 `sequence_batching` 加 `iterative_sequence: true`，让一个请求被反复调度直到生成完成，文档称为 Continuous/Inflight Batching with Iterative Sequences。流式输出还要设 `model_transaction_policy { decoupled: true }`，允许一个请求返回多个响应。

### 2. ensemble

`ensemble_models.md` 的 `platform: "ensemble"` 把多个模型串成一张 DAG，`ensemble_scheduling.step[]` 每一步指定 `model_name`、`model_version`，用 `input_map` / `output_map` 把上一步的输出张量名接到下一步的输入名：

```text title="ensemble_scheduling 的 step 定义"
ensemble_scheduling {
  step [
    { model_name: "image_preprocess_model"  model_version: -1
      input_map  { key: "RAW_IMAGE"          value: "IMAGE" }
      output_map { key: "PREPROCESSED_OUTPUT" value: "preprocessed_image" } },
    { model_name: "classification_model"    model_version: -1
      input_map  { key: "FORMATTED_IMAGE"    value: "preprocessed_image" }
      output_map { key: "CLASSIFICATION_OUTPUT" value: "CLASSIFICATION" } }
  ]
}
```

这个例子的两步都在一个 Triton 进程里。对照 KServe 的 transformer → predictor，区别在中间结果怎样传：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：ensemble 与两个 Pod 串联：前者的中间张量留在进程里，后者要过一次网络
flowchart LR
    subgraph E["Triton ensemble：一个 Pod"]
        direction TB
        E1["<b>image_preprocess_model</b><br/>• 输出 preprocessed_image"]
        E2["<b>classification_model</b><br/>• 输出 CLASSIFICATION"]
        E1 -->|"进程内传张量"| E2
    end
    subgraph K["KServe transformer → predictor：两个 Pod"]
        direction TB
        K1["<b>transformer Pod</b><br/>• 预处理，可以只用 CPU"]
        K2["<b>predictor Pod</b><br/>• 分类模型，用 GPU"]
        K1 -->|"HTTP：序列化、过网络、反序列化"| K2
    end
    E ~~~ K
    classDef a fill:#e8f5e9,stroke:#2e7d32;
    classDef b fill:#e3f2fd,stroke:#1565c0;
    class E1,E2 a;
    class K1,K2 b;
```

ensemble 的中间张量不出进程、不经网络，这是 ensemble 相对 KServe transformer → predictor 两个 Pod 串联的优势；代价是所有阶段绑在同一个 Triton 进程里，不能独立扩缩。

### 3. Triton 与 vLLM 的分工

Triton 的抽象是"张量进、张量出"，调度器（dynamic / sequence / ensemble）与后端（TensorRT、ONNX Runtime、PyTorch、Python、TensorRT-LLM、vLLM）分离，一份进程可以同时服务几十个不同框架的模型，指标是 `nv_inference_request_success`、`nv_inference_queue_duration_us`、`nv_inference_pending_request_count` 这类按模型分的通用计数（`metrics.md`）。vLLM 的抽象是"一个模型的 OpenAI 兼容服务"，调度器就是连续批处理与 KV cache 管理本身，没有多模型、没有 DAG，指标全是 LLM 特有的。

两者可以叠：Triton 有 vLLM backend（文档 `docs/backend_guide/vllm.rst` 指向 `vllm_backend` 仓库；`docs/introduction/compatibility.md` 列出 `nvcr.io/nvidia/tritonserver:<yy.mm>-vllm-python-py3` 容器及其内置的 vLLM 版本）。这时 vLLM 作为一个 Python 后端在 Triton 进程内运行，模型目录里放一个 `model.json`（vLLM 引擎参数）而不是权重，Triton 负责协议、多模型与指标，vLLM 负责 LLM 调度——具体格式以 vllm_backend 文档为准。什么时候值得这样叠：已经有 Triton 的多模型平台（视觉、语音、排序模型都在上面），LLM 只是其中一种；或者需要 ensemble 把 tokenizer、LLM、后处理串在一个进程里。反之，纯 LLM 平台直接跑 vLLM 更简单，OpenAI 协议、`/metrics`、多节点都是原生的。

### 4. Ray Serve：用代码描述拓扑

Ray Serve 的单位是 **deployment**：一个 Python 类加 `@serve.deployment` 装饰器，声明副本数、每副本资源（`ray_actor_options={"num_gpus": 1}`）与自动扩缩容（`autoscaling_config` 里的 `min_replicas`、`max_replicas`、`target_ongoing_requests`）。多个 deployment 用 `.bind()` 组成一张图（一个 application），一个 deployment 的方法可以直接 `await` 另一个的 handle——多阶段流水线（tokenize → embed → LLM → rerank）是 Python 调用而不是 YAML 里的 step。Ray 自己的调度器在 Ray 集群内放置副本，K8s 只看到 Ray 的 head 与 worker Pod。

Ray 也提供 `ray.serve.llm` 模块，把 vLLM 包装成 deployment 并暴露 OpenAI 兼容路由；`kuberay ray-operator/config/samples/ray-service.llm-serve.yaml` 用 `import_path: ray.serve.llm:build_openai_app`，在 `llm_configs` 里给 `model_loading_config`、`engine_kwargs`（直接是 vLLM 的引擎参数）与 `deployment_config`（`autoscaling_config.target_ongoing_requests: 64`，以及与它平级的 `max_ongoing_requests: 128`）。这里的扩缩容信号是 Ray Serve 自己计的每副本在途请求数，与 vLLM 的队列长度接近，但不是同一个数。

### 5. RayService 与三层扩缩容

KubeRay 的 `RayService`（`ray.io/v1`，`kuberay ray-operator/apis/ray/v1/rayservice_types.go`）把一个 Ray 集群与其上的 Serve 应用作为一个对象：

- **`serveConfigV2`**：字符串，就是 Ray Serve 的 application 配置 YAML（`applications[].import_path`、`route_prefix`、`args`、`deployments[]`）。
- **`rayClusterConfig`**：一个完整的 `RayClusterSpec`——`rayVersion`、`headGroupSpec`（`rayStartParams`、Pod 模板）、`workerGroupSpecs[]`（`groupName`、`replicas` / `minReplicas` / `maxReplicas`、`numOfHosts`、`rayStartParams`、Pod 模板）、`enableInTreeAutoscaling` 与 `autoscalerOptions`（`upscalingMode`、`idleTimeoutSeconds`、`version`）。
- **`upgradeStrategy.type`**：`NewCluster`（起一个新集群，就绪后切流量）、`NewClusterWithIncrementalUpgrade`（新集群按 `clusterUpgradeOptions` 的 `stepSizePercent` / `intervalSeconds` / `maxSurgePercent` 逐步接流量，Beta、默认开启；流量经 Gateway API 切，`gatewayClassName` 新建一个 Gateway、`gatewayRef` 接已有的，二选一）、`None`。
- 其余：`rayClusterDeletionDelaySeconds`、`excludeHeadPodFromServeSvc`、`suspend`。

Ray Serve 的扩缩容有三层，一层放不下才轮到下一层：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Ray Serve 的三层扩缩容：每一层放不下，才触发下一层
flowchart TB
    A1["<b>Ray Serve autoscaler</b><br/>• 看 target_ongoing_requests<br/>• 增减 deployment 的副本（Ray actor）"]
    A2["<b>Ray autoscaler</b><br/>• 看有没有 actor 放不下<br/>• 增加 worker Pod，不超过 maxReplicas"]
    A3["<b>cluster autoscaler</b><br/>• 看有没有 Pod 处于 Pending<br/>• 增加节点"]
    R["<b>引擎启动</b><br/>• 拉权重、加载到显存、预热"]
    A1 -->|"集群里没有空闲的 GPU"| A2
    A2 -->|"节点上没有空闲的 GPU"| A3
    A3 -->|"节点就绪，Pod 和 actor 依次放上去"| R
    classDef a fill:#e3f2fd,stroke:#1565c0;
    classDef b fill:#e8f5e9,stroke:#2e7d32;
    class A1,A2,A3 a;
    class R b;
```

三层的延迟是叠加的：最坏时要先等加节点，再等拉镜像，最后才是权重加载和预热。LLM 副本本来就要几分钟，所以给 Ray 集群留一两个空闲的 worker Pod，能省掉中间两层。

RayService 适合的场景：Python 逻辑重、多阶段、需要在阶段之间传大对象（Ray 的对象存储在进程间零拷贝）、团队已经用 Ray 做数据处理与训练。不适合：只是一个 vLLM 进程加扩缩容——Ray 的 head、GCS、dashboard 是额外的运维面，升级要整集群切换。

## 六、怎么选

### 1. 各组件覆盖哪几层

一个推理服务要有五样东西：副本形态、请求入口、扩缩容、权重加载，以及批处理或多模型。没有一个组件把每一层都做到最好：

| 组件 | 用户声明什么 | 副本形态（多 Pod 副本 / PD） | 请求入口与调度 | 扩缩容 | 权重加载 | 批处理 / 多模型 |
|---|---|---|---|---|---|---|
| KServe `InferenceService` | predictor / transformer / explainer / canary | Deployment（Standard）或 Knative Service（Knative）；`workerSpec` 多节点 | Knative 路由或 Ingress；transformer → predictor 串行 | 内置：HPA / KPA / KEDA（`scaleMetric`、`autoScaling.metrics`），不能表达 PD | storage-initializer（`s3://` `hf://`）、`pvc://`、`oci://`、`LocalModelCache` | `batcher`（请求级凑批）；ModelMesh 多模型共享进程 |
| KServe `LLMInferenceService` | 一个 LLM 服务：`model` + `template`/`worker` + `prefill` + `router` + `scaling` | Deployment（单节点）/ LWS（`worker` 非空）；`prefill` 与 decode 各一组 | 生成 HTTPRoute + InferencePool + EPP（来自 llm-d） | `scaling.keda`（自己写触发器）或 `scaling.wva`（已弃用的路线），二选一；prefill / decode 独立 | 同上；`storageInitializer.enabled: false` 可关 | 无，vLLM 内部连续批处理 |
| Triton Inference Server | model repository + `config.pbtxt` | 单进程，K8s 对象自选（通常 Deployment） | 进程内按模型名分发；无跨副本路由 | 无（外部 HPA/KEDA 看 `nv_inference_*`） | repository 路径（本地 / S3 / GCS / Azure） | `dynamic_batching`、`sequence_batching`、`ensemble`；多框架多模型一个进程 |
| Ray Serve / `RayService` | Python deployment 图 + `serveConfigV2` + `rayClusterConfig` | replica 是 Ray actor，放在 Ray worker Pod 内；K8s 只见 head / worker Pod | Serve HTTP proxy 按 `route_prefix` 到 deployment；deployment 间 handle 调用 | 三层：Serve autoscaler（`target_ongoing_requests`）→ Ray autoscaler（worker Pod）→ cluster autoscaler | 引擎自理（`ray.serve.llm` 的 `model_loading_config`） | `@serve.batch`；多阶段 DAG 在进程间零拷贝传对象 |
| llm-d | Router Helm values（EPP 插件链）+ 模型服务器 Kustomize overlay | Deployment / LWS / DisaggregatedSet（recipes 提供） | Router = Proxy + EPP；InferencePool（GIE） | KEDA `ScaledObject`，读 EPP 的汇总指标 | recipes 里 PVC 或 HF 下载；Fast Model Actuation 热启动 | 引擎内部；离线批处理有单独的 Batch Serving 配方 |
| Dynamo | `DynamoGraphDeployment`（一组 `components`），或只写目标的 `DynamoGraphDeploymentRequest` | Grove `PodCliqueSet`、Deployment / LWS 或 DisaggregatedSet；`type: prefill` 与 `type: decode` 各一组 | 自带 Frontend，路由器在进程内；可改接 InferencePool | Planner（负载阈值或延迟目标），或 HPA / KEDA 经 `DynamoGraphDeploymentScalingAdapter` | 引擎自理（PVC 或 HF 下载）；ModelExpress 加速 | 引擎内部 |
| AIBrix | Deployment、`StormService` 或 `RayClusterFleet`，加上模型标签 | `StormService` 管多角色（PD）与多节点；`RayClusterFleet` 用 Ray 跨机 | 自带网关：Envoy Gateway 加路由插件；控制器为每个模型建 HTTPRoute | `PodAutoscaler`：HPA、KPA、APA 三种算法，直接抓引擎指标 | 引擎旁的 runtime sidecar 下载；`ModelWarmup` 预拉到节点（实验） | 引擎内部；一组基座 Pod 上挂多个 LoRA |

Table: Serving 平台组件按层次的定位

**说明**：

- KServe `LLMInferenceService` 与 llm-d 是同一套架构的两种包装，请求入口那一列生成的是同样的对象。
- Triton 没有跨副本的路由和扩缩容，它要放在别的平台里用。

### 2. KServe、llm-d 与 Dynamo 怎么选

三者有重叠，差别在「管多大的范围」和「让谁来改」：

| 对比项 | KServe `LLMInferenceService` | llm-d | Dynamo |
|---|---|---|---|
| 用户写什么 | 一个 CRD | Router 的 Helm values + 模型服务器的 Kustomize | DGD，或只写目标的 DGDR |
| 请求入口 | Gateway API + EPP | Gateway API（或自带 Envoy）+ EPP | 自带 Frontend；也可以接 Gateway API |
| 选副本的规则怎么改 | 改内嵌的 EPP 配置 | 增删 filter、scorer 插件，调权重 | 调成本公式的系数，或换内置策略 |
| 引擎 | vLLM 为主 | vLLM、SGLang 的上游镜像 | vLLM、SGLang、TensorRT-LLM，用 Dynamo 的运行时镜像 |
| 初始配置怎么定 | 自己定 | 从 well-lit paths 里挑最接近的 | DGDR 估算或实测 |
| 扩缩容 | 内嵌 KEDA 触发器 | KEDA + EPP 指标 | Planner（可按延迟目标），或 HPA / KEDA |
| 传统模型（分类、检测等） | 支持，用 `InferenceService` | 不支持 | 不支持 |
| 主要代价 | API 仍是 alpha，生成物要会读 | 组件要自己拼装和维护 | 多一整套组件和运行时<br/>部分能力只在 NVIDIA 硬件上有 |

Table: KServe、llm-d 与 Dynamo 的对比

按最主要的需求选：

- **给很多团队一个自助入口，还要服务传统模型**：KServe。
- **已经有 Gateway API，想自己调路由插件，希望每个组件都能单独替换**：llm-d。
- **NVIDIA GPU 为主，要一套东西从入口管到扩缩容，或要按延迟目标自动定配置**：Dynamo。
- **两三个副本、单机能放下**：都不需要，Deployment 加 KEDA 就够。

Dynamo 目前属于第一梯队，但不是唯一的标准：NVIDIA 列出的用户有字节跳动、美团、Pinterest、Baseten 等，AWS、Azure、Google Cloud、阿里云的托管 K8s 都有集成（[Dynamo 1.0 发布稿](https://nvidianews.nvidia.com/news/dynamo-1-0)）。这是厂商自己公布的名单，没有第三方的份额统计；「快几倍」一类的数字同样来自厂商，要用自己的流量测过再信。

**不要把两套路由叠在一起。**Dynamo 接到 Gateway API 后面时，选 worker 只能由一处来做，另一处要改成直接转发，做法见[《模型网关》](/model-gateway-replica-routing-and-canary.html#3-接到推理网关后面)。Dynamo 在更大的 AI Serving 版图里处在什么位置，见[《从推理引擎到 AI Serving OS》](/from-inference-engine-to-ai-serving-os.html)。

### 3. AIBrix：面向多模型、多 LoRA 的一套

[AIBrix](https://github.com/vllm-project/aibrix) 是 vLLM 项目下的 K8s 控制面，最初由字节跳动开源，v0.8.0 支持 vLLM、SGLang、TensorRT-LLM 等引擎。它和 Dynamo 一样自带网关和扩缩容，不同的是整套建在 K8s 的 CRD 和 Envoy Gateway 上，不要求换引擎的镜像。

它有三处和前面几套不同：

- **LoRA 是一等对象**：写一个 `ModelAdapter`，控制器就把它加载到匹配的基座 Pod 上，并建好路由，适合一个基座带很多个 LoRA 的场景。
- **扩缩容不经过 Prometheus**：`PodAutoscaler` 的控制器直接抓每个 Pod 的指标，信号少一段延迟；还能按每天的时间段设上下限，相当于 KEDA 的 cron。冷启动仍要几分钟，提前量照样要算。
- **能混用不同型号的 GPU**：按离线压测的数据和延迟目标，算出每种卡各要几个副本。这一项标着实验。

什么时候考虑它：模型和 LoRA 数量多，想要一套开箱可用、又不绑定 NVIDIA 的方案。已经用上 Gateway API 和 llm-d 的插件，换过来收益不大。

同在 vLLM 项目下的 production-stack 用 Helm 部署 vLLM 加一个路由器，适合快速搭一个小集群。它的仓库最近一次提交在 2026 年 11 月初，更新比上面几套慢，本篇不展开。

### 4. 什么时候不需要这些

- **Dynamo 只为了跑两三个单机副本**：Frontend、operator、Grove 都是固定成本，它的收益来自副本多、前缀重复多、要做 PD 分离。
- **Triton 只为了跑一个 vLLM**：多一层协议翻译和一个 Python backend，没有收益。
- **llm-d 的原生方式 vs KServe**：团队要调 EPP 插件链、试不同引擎参数，用 llm-d 原生的 Helm values + Kustomize；要给十几个团队一个自助的 CRD，用 KServe。两者同时上是重复的。
- **一个 7B 模型、一个团队、一台机器**：Deployment、Service 加一个 `ScaledObject` 就够。平台的每一层抽象，都是为「多模型、多团队、多形态」付的成本。

## 七、本文小结

回到核心问题：同样一个 70B 服务，三套平台各要写什么、生成什么。

| 平台 | 我写什么 | 它生成什么 | 上线前先查什么 |
|---|---|---|---|
| KServe | 一个 `LLMInferenceService`，扩缩容和分流也写在里面 | Deployment 或 LWS、`InferencePool`、EPP、`HTTPRoute`、`ScaledObject` | 默认只给在途请求 40 秒<br/>PP 的配置要自己建<br/>API 仍是 alpha |
| llm-d | Router 的 Helm values，模型服务器的 Kustomize overlay | EPP、`InferencePool`；工作负载是自己 overlay 出来的 | 引擎指标和 KV 事件有没有接上<br/>版本升级要自己跟 |
| Dynamo | 一个 `DynamoGraphDeployment`，或只写目标的 DGDR | Grove、LWS 或 Deployment，再加自己的 Frontend 和 Planner | 宽限期 60 秒、请求迁移关闭<br/>`max_gpu_budget` 默认 8 张卡<br/>worker 要发 KV 事件 |

Table: 三套平台各要写什么、生成什么

- **选型**：多团队自助、还有传统模型，选 KServe；有 Gateway API、想自己调路由，选 llm-d；NVIDIA GPU 为主、要一套管到底或按延迟目标扩缩，选 Dynamo；模型和 LoRA 很多，看 AIBrix；两三个单机副本，Deployment 加 KEDA。
- **选哪个都绕不开的**：冷启动 8 分钟、drain 要配合引擎、阈值要自己压测。平台替你生成对象，不替你定这些数。
- **Triton 与 Ray Serve**：一个进程服务很多个小模型，用 Triton；Python 逻辑重、多阶段，用 Ray Serve。只跑一个 vLLM，两者都不需要。

平台把请求送到副本，靠的是中间那层路由。它怎样选副本、怎样在新旧版本之间分流，见[《模型网关》](/model-gateway-replica-routing-and-canary.html)。

本文涉及的源码位置：

| 内容 | 位置 |
|---|---|
| `InferenceService` | `kserve pkg/apis/serving/v1beta1/`：`inference_service.go`、`predictor.go`、`component.go`<br/>`config/runtimes/kserve-vllmserver.yaml` |
| `LLMInferenceService` 的字段 | `kserve pkg/apis/serving/v1alpha2/llm_inference_service_types.go` |
| 配置合并与生成 | `kserve pkg/controller/v1alpha2/llmisvc/`：`config_merge.go`、`workload_multi_node.go`、`scaling.go`<br/>`config/llmisvcconfig/` |
| 路由组 | `kserve pkg/controller/v1alpha2/llmisvc/`：`router_group.go`、`router_group_routing.go` |
| 权重加载 | `kserve pkg/webhook/admission/pod/storage_initializer_injector.go`<br/>`pkg/controller/v1alpha2/llmisvc/workload_storage.go`<br/>`pkg/apis/serving/v1alpha1/local_model_cache_types.go` |
| llm-d | `llm-d docs/architecture/`、`docs/api-reference/artifacts.md`、`guides/`<br/>`llm-d-router pkg/epp/`、`pkg/sidecar/` |
| Dynamo | `dynamo deploy/operator/api/v1beta1/`<br/>`deploy/operator/internal/dynamo/component_common.go`（默认宽限期）<br/>`components/src/dynamo/vllm/`、`components/src/dynamo/planner/`<br/>`examples/backends/vllm/deploy/disagg.yaml`、`disagg_planner.yaml` |
| Triton | `triton-server docs/user_guide/`：`model_repository.md`、`model_configuration.md`、`batcher.md`、`ensemble_models.md`、`metrics.md` |
| KubeRay | `kuberay ray-operator/apis/ray/v1/rayservice_types.go`<br/>`config/samples/ray-service.llm-serve.yaml` |
| AIBrix | `aibrix api/`（`autoscaling`、`model`、`orchestration`）<br/>`docs/source/designs/architecture.rst` |

Table: 本文涉及的源码位置

## 八、自测

1. KServe `InferenceService` 与 `LLMInferenceService` 差在哪？后者控制器生成什么？

   <details markdown="1"><summary>答案</summary>

   前者是通用的 predictor / transformer / explainer 模型服务；后者是 LLM 专用：`model.uri`、`parallelism`、`prefill`（PD）、`router{gateway, route, scheduler}`、`scaling.keda`（直接写 KEDA 触发器），控制器按形状生成 Deployment 或 LWS + InferencePool + EPP + HTTPRoute，把网关与调度器一起拉起来。

   </details>

2. 平台团队用 `baseRefs` 把镜像设成 `vllm/vllm-openai:v0.35.0`，某个服务自己的 `template` 又写了另一个镜像。最后用哪个？这个服务没写宽限期，`baseRefs` 写了 180 秒，在途请求最多有多少秒可以写完？

   <details markdown="1"><summary>答案</summary>

   用服务自己写的镜像：本对象的 spec 最后合并。宽限期沿用 `baseRefs` 的 180 秒，减去 15 秒 `preStop` 和 5 秒余量，剩 160 秒。

   </details>

3. 两个 `LLMInferenceService` 在同一个路由组里，`weight` 分别是 9 和 1。新版本分到多少流量？只想自己先验证新版本、不放用户流量，怎样访问它？

   <details markdown="1"><summary>答案</summary>

   十分之一：`weight` 是比例。单独验证用它自己的路径 `/<命名空间>/<名字>/…`，这条路径不参与分流。

   </details>

4. 用 Dynamo 部署 TP=4 的 70B，把 Planner 设成按延迟目标扩缩。高峰时它停在 2 个副本不再扩，日志没有报错。先查什么？

   <details markdown="1"><summary>答案</summary>

   `max_gpu_budget`，默认 8 张卡，每个副本 4 张，2 个就到顶。

   </details>

5. 用 Dynamo 的 `--router-mode kv` 部署，缓存命中率一直很低，服务不报错。先查什么？

   <details markdown="1"><summary>答案</summary>

   worker 有没有带 `--kv-events-config` 并打开 `enable_kv_cache_events`。没有事件时，`kv` 模式只按负载选，不会报错。

   </details>

6. 一个团队只有一个 7B 模型，单机 2 个副本，没有 PD 分离。该用 KServe、llm-d 还是 Dynamo？

   <details markdown="1"><summary>答案</summary>

   都不需要，Deployment、Service 加一个 `ScaledObject` 就够。三套平台的收益来自模型多、团队多、副本多或要做 PD 分离，这里一样都没有。

   </details>

[^q0]: **KServe**：写一个 `LLMInferenceService`，控制器生成 Deployment 或 LWS、`InferencePool`、EPP、`HTTPRoute` 和 `ScaledObject`；适合给很多团队自助使用，也能服务传统模型。**llm-d**：写 Router 的 Helm values 和模型服务器的 Kustomize overlay，得到同一套组件，但每一样都看得见、能单独换；适合已有 Gateway API、想自己调路由插件的团队。**Dynamo**：写一个 `DynamoGraphDeployment`，或只写延迟目标的 DGDR，它自带入口、路由和 Planner；适合以 NVIDIA GPU 为主、要一套管到底或按延迟目标扩缩的场景。只有两三个单机副本时都不需要，Deployment 加 KEDA 就够。三套都不替你解决冷启动、排空时间和扩缩容阈值，这些数仍要自己压测。详见[第二章](#二kserve一份声明展开成一组对象)、[第三章](#三llm-d自己拼装的同一套组件)、[第四章](#四dynamo从入口管到扩缩容)、[第六章](#六怎么选)。
