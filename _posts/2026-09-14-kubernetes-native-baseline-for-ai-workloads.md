---
layout: post
series: ai-platform-engineering
title: "AI 平台工程（00）：读本系列需要的 Kubernetes 最小集"
subtitle: "Kubernetes for AI Workloads: Deployments, Indexed Jobs and Their Dependencies"
tags: [Kubernetes, AI-Infra]
catalog: true
date: 2026-09-14 08:00:00
---

## 一、总览

一个 HTTP 副本已经是 `Running`，却不接流量；一个需要两个进程的作业只启动了一个 Pod。看懂这两种情况，不需要 GPU，也不需要装 Operator。只用一个 Deployment、一个 Service 和一个两副本 Indexed Job，就能看到容器启动、请求转发、作业完成是三件事。

> **Pod 在跑为什么不接流量？[^q0] 两个有编号的 Pod 为什么不一定同时启动？[^q1] 换一个 Pod，原来的数据还在吗？[^q2]**

示例使用 Kubernetes v1.37.0 的稳定 API。需要一个能运行普通 Linux 容器的集群，以及创建 Namespace（命名空间）、Deployment、Service 和 Job 的权限。示例不需要集群额外安装网关、存储或扩容组件。

## 二、Deployment 与 Service：副本什么时候接流量

把下面的清单保存为 `web.yaml`。容器先启动，再等五秒才让就绪检查成功；这五秒模拟加载模型。

```yaml title="Deployment 提供副本，Service 提供稳定地址"
apiVersion: v1
kind: Namespace
metadata:
  name: ai-basics
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
  namespace: ai-basics
spec:
  replicas: 1
  selector:
    matchLabels: {app: web}
  template:
    metadata:
      labels: {app: web}
    spec:
      containers:
      - name: web
        image: busybox:1.37.0
        command: [sh, -c, 'mkdir -p /www; echo ok >/www/index.html; (sleep 5; touch /tmp/ready) & exec httpd -f -p 8080 -h /www']
        resources:
          requests: {cpu: 50m, memory: 16Mi}
          limits: {cpu: 250m, memory: 64Mi}
        startupProbe:
          httpGet: {path: /, port: 8080}
          periodSeconds: 2
          failureThreshold: 30
        readinessProbe:
          exec:
            command: [test, -f, /tmp/ready]
          periodSeconds: 2
---
apiVersion: v1
kind: Service
metadata:
  name: web
  namespace: ai-basics
spec:
  selector: {app: web}
  ports:
  - port: 80
    targetPort: 8080
```

```bash title="观察 Pod 与 Service 后端"
kubectl apply -f web.yaml
kubectl -n ai-basics get pods -l app=web -w
# 另一个终端
kubectl -n ai-basics get endpointslices -l kubernetes.io/service-name=web -o yaml
```

Deployment Controller（控制器）调和 ReplicaSet，ReplicaSet Controller 再创建 Pod。Service 不创建 Pod：它用 selector 找到 `app: web` 的 Pod，EndpointSlice 记录地址与就绪状态。集群内客户端可以用 `web.ai-basics.svc` 查到 Service 的虚拟 IP；kube-proxy 或集群的替代实现把流量转到后端的 8080 端口。Service 不知道哪台推理副本还有空 KV cache。

Startup probe 单独给慢启动留时间；成功前，readiness 和 liveness probe 都不运行。Readiness probe 失败不重启容器，却会让常规 Service 不再选这个后端。看 `Running` 只能知道 Pod 已经开始运行，要看能否接流量，用 `Ready` 和 EndpointSlice。对外 HTTP 路由可用 Ingress（需要 Ingress Controller），也可用 Gateway API：平台方管理 Gateway，应用方用 HTTPRoute 把域名和路径接到 Service。只创建路由对象不会出现数据面。

## 三、Indexed Job：编号不等于组调度

把下面的清单保存为 `ranks.yaml`。同样的容器跑两次，每次打印一个逻辑 rank。

```yaml title="两个编号的完成任务"
apiVersion: batch/v1
kind: Job
metadata:
  name: ranks
  namespace: ai-basics
spec:
  completionMode: Indexed
  completions: 2
  parallelism: 2
  backoffLimit: 2
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: rank
        image: busybox:1.37.0
        command: [sh, -c, 'echo "rank=$JOB_COMPLETION_INDEX"; sleep 5']
        resources:
          requests: {cpu: 50m, memory: 16Mi}
```

```bash title="看每个编号的日志与完成状态"
kubectl apply -f ranks.yaml
kubectl -n ai-basics wait --for=condition=Complete job/ranks --timeout=120s
kubectl -n ai-basics logs -l batch.kubernetes.io/job-name=ranks --prefix
kubectl -n ai-basics get job ranks -o jsonpath='{.status.completedIndexes}'
```

普通 Job 关心成功次数；[Indexed Job 的 `completionMode`](https://github.com/kubernetes/kubernetes/blob/v1.37.0/staging/src/k8s.io/api/batch/v1/types.go) 让 Job Controller 追踪各个 index。这里两个成功编号应为 0 和 1。Pod 重试时编号可复用，也可能短暂有两个 Pod 使用同一编号，写外部结果要防重复。设 `parallelism: 2` 不是预留两个位置，默认调度下仍可能先起一个、另一个 Pending。

要让进程互相发现，可以给 Indexed Job 的 Pod 配 `subdomain`，再用同名 Headless Service（无头 Service，`clusterIP: None`）与匹配的 selector。DNS 返回后端地址而不是虚拟 IP；Indexed Job 的 hostname 按 `<job-name>-<index>` 生成。若进程要先找到同伴才 Ready，可按需要设 `publishNotReadyAddresses`，不要把这种发现用的 Service 当成推理流量入口。StatefulSet 则维持长期副本的稳定序号、网络身份和可选的独立 PVC，例如 `worker-0`；它不追踪哪一个编号完成了任务。

## 四、Pending：配额、节点容量与选址

| 查哪一关 | 看什么 | 能解释什么 |
|---|---|---|
| 创建时 | Namespace 的 ResourceQuota | 命名空间是否还能创建对象或增加资源请求；不是为队伍预留节点 |
| 调度时 | Node 的 `status.allocatable` 减去已分配 Pod 的 requests | 单台节点能不能装下 Pod；不是实时利用率，也不是几台节点的剩余量加总 |
| 调度时 | node affinity、taints / tolerations | affinity 可要求或偏好一类节点；toleration 只允许越过匹配的污点，并不选中该节点 |
| 无节点可用时 | PriorityClass 与抢占事件 | 高优先级 Pod 可能驱逐低优先级 Pod 腾空间；不能绕过硬亲和性，也不保证可放置 |

Table: Pod 从创建到调度的四道检查

`requests` 是给调度器算空间的量，`limits` 是容器运行时的上限：CPU 到上限可能被节流，内存超限可能触发 OOM。先看 Job 的 condition 和事件：配额拒绝创建时甚至没有 Pod。已经有 Pending Pod，再看 `kubectl describe pod` 的调度事件；看到 `Insufficient cpu`，就逐节点对比请求和剩余量。

Namespace 限定对象名称与配额作用域，并不自动隔离网络。ServiceAccount 是 Pod 向 API server 发请求时可使用的身份；RBAC（Role-Based Access Control，基于角色的访问控制）用 Role／ClusterRole 定义动作范围，用绑定授予身份。不能创建 Pod 和进程读不到 API 是不同权限问题，先确认报错来自哪个身份。

`status.conditions` 读各控制环写回的状态及 `reason`；`ownerReferences` 描述归属关系，垃圾回收可以据此级联删依赖对象；finalizers 则让对象进入删除流程后先等清理完成。对象处于 `Terminating` 时先追踪负责清理的控制器，不要把删除 finalizer 当成修复。

## 五、换 Pod 与扩容量

| 存储 | 要经过什么 | 换 Pod 后 |
|---|---|---|
| `emptyDir` | kubelet 为 Pod 准备目录 | 同一 Pod 的容器重启仍可读；Pod 被删就丢 |
| `hostPath` | 直接使用节点的路径 | 数据可能留在该节点；换节点就不一定读得到，也会扩大容器接触宿主机的范围 |
| PVC（PersistentVolumeClaim，持久卷申请） | PVC 绑定 PV（PersistentVolume，持久卷）；StorageClass 定义动态供给方式，CSI（Container Storage Interface）驱动按后端能力供卷、挂卷 | 可由新 Pod 重用同一 PVC；能否跨节点、同时挂载及删 PVC 后是否保留取决于后端与配置 |

Table: 三类卷在更换 Pod 时的数据边界

一次扩容也要分开看。HPA（Horizontal Pod Autoscaler，水平 Pod 扩缩器）根据指标改副本数；KEDA（Kubernetes Event-driven Autoscaling）可以把队列等外部信号接进扩缩容，还能在配置允许时启停零副本负载。Cluster Autoscaler 解决的是另一关：副本已要求创建，但在现有节点上放不下，且扩某个节点组能满足请求。它不负责判断该加多少应用副本，也不能保证任意 Pending 都能靠扩节点解决。

默认 Pod 网络足以运行这两个例子。需要额外网卡时，Multus 可以在默认网络之外调用其他 CNI（Container Network Interface）插件；NetworkAttachmentDefinition（NAD）描述附加网络，Pod 用网络注解选择它。Pod 默认网络的 NetworkPolicy 是否管得到附加网络，要看附加网络的实现。RDMA 的设备注入是另一件事，见[《RDMA 进容器》](/rdma-networking-in-containers.html)。

实验结束，在确认没有往实验 Namespace 放入其他对象后运行 `kubectl delete namespace ai-basics`。

## 六、自测

1. 容器里的 HTTP 已能返回 200，`Ready` 仍为 `False`。哪个字段决定示例的 Service 是否使用它？
2. Job 有两个 completion index，集群只能放进一个 Pod。是不是要到容器里查 rank 配置？
3. checkpoint 存在 `emptyDir`，容器重启和 Pod 被替换有何区别？

<details markdown="1"><summary>答案</summary>

1. Readiness probe 还没通过；去看 Pod 的 Ready condition 与 EndpointSlice 的 ready 条件。
2. 先看 Pending Pod 的调度事件和节点的剩余请求容量；index 不提供成组调度。
3. 同一 Pod 的容器重启仍能读到该目录；新建 Pod 有新的 `emptyDir`。需要跨 Pod 留数据时用合适的 PVC 或外部存储。

</details>

[^q0]: Deployment Controller 创建 ReplicaSet，ReplicaSet Controller 增补 Pod；常规 Service 由 EndpointSlice 提供就绪后端。Running 不等于 readiness probe 已通过。
[^q1]: Indexed Job 负责为完成任务编号，默认调度器按 Pod 放置，不为整个 Job 同时预留容量。
[^q2]: `emptyDir` 随 Pod 消失，`hostPath` 只在特定节点上有意义。绑定同一 PVC 时可重用数据，但仍要满足卷的挂载约束。
