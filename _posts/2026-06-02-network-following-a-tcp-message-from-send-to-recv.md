---
layout: post
series: communication-and-interconnect
title: "通信与互联（00·四）：网络——一条 TCP 消息从发出到收到"
subtitle: "The Network: Following a TCP Message from send() to recv()"
tags: [TCP, Linux, Networking, AI-Infra]
catalog: true
date: 2026-06-02 20:00:00
---

前三篇讲了一台机器里面的事：[《机器：一台 GPU 服务器里的部件怎样协作》](/gpu-server-how-the-parts-work-together.html)讲网卡怎样被 CPU 找到、怎样做 DMA、怎样发 interrupt（中断）；[《操作系统：一个 rank 从启动到退出》](/os-following-a-rank-from-launch-to-exit.html)讲 system call（系统调用）、fd、线程和 namespace；[《GPU：一个通信 kernel 从发起到完成》](/gpu-following-a-communication-kernel-from-launch-to-completion.html)讲 GPU 上的执行。本系列后面的正文还默认读者熟悉机器之间的一层：[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)开篇就拿「TCP 路径上有内核协议栈、两次拷贝、每个包都要 CPU 处理」做对照，《硬件互联》讲跨 leaf 的流量按「five-tuple（五元组）哈希」分到 uplink（上行链路），排障时要会配 `NCCL_SOCKET_IFNAME`、看懂 `Connection refused` 和 `Connection timed out` 的区别。本文把这一层讲清楚。

> **rank 8 调用 `send()` 返回时，数据到对端了吗？[^q0] 一台机器有好几张网卡，一条 TCP 连接从哪张出去，NCCL 为什么会挑错？[^q1] 一条 100 Gb/s 的链路，TCP 实际能跑多少，丢一个包要付出什么？[^q2] 收发两端的 CPU 各做了哪些事，RDMA 拿掉的是哪几段？[^q3]**

全文用同一个例子：两台机器 node-0（IP 地址 10.0.0.1）和 node-1（10.0.0.2），各有一张 100 Gb/s 的以太网卡（单向 12.5 GB/s），接在同一台交换机上，[MTU](# "tip: Maximum Transmission Unit，最大传输单元：一个以太网帧能装的 IP 包的最大字节数，第四章第 2 节细讲") 1500 字节。rank 0 在 node-0 上，rank 8 在 node-1 上。没有 RDMA 网卡时 NCCL 退到 Socket 传输、PyTorch 的 [Gloo](# "tip: PyTorch 自带的 CPU 通信后端，走 TCP") 后端、PyTorch 的 TCPStore、NCCL 的 bootstrap，走的都是这样一条 TCP 连接。Linux 的行为以 [6.12 版内核文档](https://www.kernel.org/doc/html/v6.12/networking/index.html)为准，NCCL 源码以 [v2.28.9-1](https://github.com/NVIDIA/nccl/tree/v2.28.9-1) 为准，PyTorch 源码以 [v2.12.0](https://github.com/pytorch/pytorch/tree/v2.12.0) 为准。文中的命令在任何一台 Linux 服务器上都能执行；不展示命令输出，只说明字段的含义。

## 一、总览

本文跟着 rank 8 发给 rank 0 的一条 1 MB 消息走一遍，按它经过的顺序讲网络。发之前要先有一条连接：两端各有一个 socket，用 three-way handshake（三次握手）对上号（第二章）；连接往哪个地址去、从哪个 network interface（网络接口：内核里代表一个网卡端口的对象）出去，由 IP 地址和 routing table（路由表）决定（第三章）。`send()` 把数据拷进内核，TCP 把它切成段、编上 sequence number（序号），靠确认和重传保证送到，靠窗口控制一次发多少（第四章）；段经过发送队列和 descriptor ring（描述符环）交给网卡，网卡用 DMA 读走、封成以太网帧（第五章）；帧在网线和交换机里走，可能排队、可能被丢（第六章）；到了对端，网卡写进内存、通知 CPU，内核把数据交给 socket，唤醒 `recv()`，再回一个确认（第七章）。走完一遍，再算这条路的代价、看 RDMA 拿掉了哪几段（第八章），最后是出了问题怎样从外面看（第九章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一条 TCP 消息从建立连接、选路、进内核、出主机、过网络、到对端，再算代价、查问题
flowchart TB
  A["<b>建立连接（第二章）</b><br/>• socket 与 fd<br/>• five-tuple<br/>• three-way handshake 与两种连接失败<br/>• TCPStore 与 NCCL bootstrap"]
  B["<b>选路（第三章）</b><br/>• network interface：内核里的端口对象<br/>• IP 地址与 subnet<br/>• routing table 选出口<br/>• neighbor table 找 MAC 地址<br/>• 多张网卡：NIC、NET 与 NCCL_SOCKET_IFNAME"]
  C["<b>进内核（第四章）</b><br/>• send() 拷进 send buffer<br/>• MTU 与 MSS<br/>• sequence number、确认与重传<br/>• receive window 与 congestion window"]
  D["<b>出主机（第五章）</b><br/>• 发送队列<br/>• descriptor ring 与 DMA<br/>• TSO 与 checksum offload"]
  E["<b>过网络（第六章）</b><br/>• 以太网帧与有效带宽<br/>• 交换机转发与 ECMP<br/>• 排队与丢包<br/>• 一个包的延迟"]
  F["<b>到对端（第七章）</b><br/>• 收包队列与 RSS<br/>• interrupt 与 NAPI<br/>• 唤醒 recv、回 ACK"]
  G["<b>代价与 RDMA（第八章）</b><br/>• 延迟花在哪<br/>• CPU 与内存带宽花在哪<br/>• RDMA 拿掉了哪几段"]
  H["<b>出了问题（第九章）</b><br/>• 连不上：按路径一段段查<br/>• 连上了但慢：ss<br/>• 丢包和重传的计数"]
  A -->|"连接要发往一个 IP 地址"| B
  B -->|"连接建好，应用开始 send()"| C
  C -->|"切好的段交给网卡"| D
  D -->|"帧上了网线"| E
  E -->|"帧到了对端网卡"| F
  F -->|"一来一回走完，算这一路的账"| G
  G -->|"哪一段出了错"| H
  classDef host fill:#e3f2fd,stroke:#1565c0;
  classDef net fill:#fff8e1,stroke:#f9a825;
  classDef end2 fill:#e8f5e9,stroke:#2e7d32;
  class A,B,C,D,F host;
  class E net;
  class G,H end2;
```

**说明**：

- **建立连接**：socket 是内核里的一个对象，进程用 fd 指着它；一条连接由两端的 IP 地址和端口（five-tuple）标识，靠 three-way handshake 建立。连不上分两种：对方拒绝，或者没有回音（[第二章](#二建立连接socket端口与-three-way-handshake)）。
- **选路**：内核为每个网卡端口建一个 network interface；目的地址查 routing table，决定从哪个 network interface 出去、用哪个源地址；同一 subnet（子网）里还要找到对方的 MAC 地址。GPU 服务器有好几张网卡，选错了就连不通（[第三章](#三选路network-interfaceip-地址与-routing-table)）。
- **进内核**：`send()` 只是把数据拷进内核的 send buffer（发送缓冲区）；TCP 把它切成 MSS 大小的段，每段带 sequence number，对端确认了才算送到，丢了要重传；一次能发多少由两个窗口决定（[第四章](#四进内核send-buffer-与-tcp-的可靠传输)）。
- **出主机**：段经过发送队列挂到网卡的 descriptor ring 上，网卡用 DMA 读走；大段的切分和 checksum（校验和）可以交给网卡做（[第五章](#五出主机发送队列descriptor-ring-与-offload)）。
- **过网络**：每个以太网帧都带着头和间隔，line rate（线速）里只有约 94% 是数据；交换机查表转发，多条上行时按流的哈希选一条；出口忙时排队，队列满了就丢（[第六章](#六过网络以太网帧交换机与排队)）。
- **到对端**：网卡把帧写进事先挂好的缓冲区，按哈希分到某个队列、某个核；interrupt 之后改为 polling（轮询）收包，交给 socket，唤醒 `recv()`，回 ACK（[第七章](#七到对端interruptnapi-与-recv)）。
- **代价与 RDMA**：一来一回几十微秒，每个字节在两端各被 CPU 拷一次；RDMA 拿掉的是 system call、拷贝和协议处理这几段（[第八章](#八这条路的代价与-rdma-拿掉了哪几段)）。
- **出了问题**：连不上就沿路径一段段查；连上了但慢，看 `ss` 里的窗口、RTT 和重传；丢包在网卡、内核、TCP 三处各有计数（[第九章](#九出了问题从外面看一条连接)）。

| 章 | 一条消息经过的阶段 | 内容 |
|---|---|---|
| 二 | 建立连接 | socket 与 fd<br/>five-tuple<br/>three-way handshake 与连接失败<br/>TCPStore 与 NCCL bootstrap |
| 三 | 选路 | network interface<br/>IP 地址与 subnet<br/>routing table<br/>neighbor table（邻居表）<br/>多张网卡：NIC、NET 与 `NCCL_SOCKET_IFNAME` |
| 四 | 进内核 | send buffer<br/>MTU 与 MSS<br/>sequence number、确认与重传<br/>窗口 |
| 五 | 出主机 | 发送队列<br/>descriptor ring 与 DMA<br/>TSO 与 checksum offload（卸载） |
| 六 | 过网络 | 以太网帧与有效带宽<br/>交换机转发与 ECMP<br/>排队与丢包<br/>一个包的延迟 |
| 七 | 到对端 | 收包队列与 RSS<br/>interrupt 与 NAPI<br/>唤醒 recv、回 ACK |
| 八 | 代价与 RDMA | 延迟<br/>CPU 与内存带宽<br/>RDMA 拿掉的几段 |
| 九 | 出了问题 | 连不上<br/>连上了但慢<br/>丢包与重传的计数 |
| 十 | 本文小结 | — |
| 十一 | 自测 | 10 道题 |

Table: 本文的章节安排

```mermaid
%% 图：rank 8 发给 rank 0 的一条 1 MB 消息的一生：建连、拷进内核、切段、交给网卡、过交换机、对端收包、交给 rank 0、回 ACK；括号里是本文的章
sequenceDiagram
  participant R8 as rank 8
  participant K1 as node-1 内核
  participant NW as 网卡与交换机
  participant K0 as node-0 内核
  participant R0 as rank 0
  R8->>K1: ① connect：查路由、three-way handshake（二、三章）
  R8->>K1: ② send 1 MB：拷进内核就返回（四章）
  K1->>K1: ③ 切成 725 段、编 sequence number（四章）
  K1->>NW: ④ descriptor ring、doorbell、DMA 发出（五章）
  NW->>NW: ⑤ 交换机转发，忙时排队（六章）
  NW->>K0: ⑥ DMA 写入、interrupt、NAPI（七章）
  K0->>R0: ⑦ 唤醒 recv，拷给 rank 0（七章）
  K0-->>K1: ⑧ 回 ACK，窗口前移（四、七章）
  Note over R8,R0: ⑨ 慢了、断了：路上各处都有计数（九章）
```

## 二、建立连接：socket、端口与 three-way handshake

### 1. socket：内核里的一个连接对象

进程不能直接操作网卡。它调用 `socket()` 让内核建一个 **socket** 对象，内核返回一个 fd（file descriptor，文件描述符：进程的 fd 表里的一个编号，[《操作系统》第五章](/os-following-a-rank-from-launch-to-exit.html#五和同机-rank-共享共享内存与文件描述符)讲过），以后的 `connect`、`send`、`recv`、`close` 都拿这个编号指明是哪个 socket。

![socket 对象：rank 8 的 fd 表里 7 号指向内核里的一个 socket，socket 里有协议、状态、两端地址、发送队列和接收队列](/img/in-post/net-basics-socket-object.svg)

**说明**：

- **fd 只是编号**：fd 7 在 rank 8 进程里有意义，换一个进程就指别的东西。真正的状态都在内核的 socket 对象里。
- **协议与两端地址**：协议在创建时就定了，`socket(AF_INET, SOCK_STREAM, 0)` 建的是 TCP socket。本端和对端各一个 IP 地址加一个端口，`connect` 成功后才填满。协议加两端的地址和端口，就是下一节的 five-tuple。
- **两个队列**：发送队列存着已经交给内核、还没被对端确认的数据；接收队列存着已经到达、还没被应用 `recv` 走的数据。两个队列都有上限，满了会怎样，第四章和第七章讲。
- **状态**：TCP socket 有一个状态机，常见的有 `LISTEN`（等别人连进来）、`SYN-SENT`（发了连接请求在等回复）、`ESTABLISHED`（连接已建立）、`TIME-WAIT`（主动关闭的一方关完后还要等一会儿）。`ss` 命令列出的第一列就是它（第九章）。

### 2. five-tuple：一条连接的名字

**端口**是 0 到 65535 的一个数，让同一个 IP 地址上的多个程序各收各的数据。服务端先在一个固定端口上 `listen`（PyTorch 的 TCPStore 默认是 29500），客户端 `connect` 时内核从 ephemeral port（临时端口）范围（Linux 默认 32768–60999）里给它挑一个本端端口。一条 TCP 连接由五个值唯一确定：协议、本端 IP、本端端口、对端 IP、对端端口，合称**five-tuple**。

![five-tuple：node-0 上监听 29500 的 socket 收到三个连接，每个连接一个新 socket；三条连接的对端 IP 或端口不同，five-tuple 就不同](/img/in-post/net-basics-five-tuple.svg)

**说明**：

- **监听 socket 不传数据**：`listen` 的那个 socket 只负责接新连接。每来一个连接，`accept()` 返回一个新的 socket（新的 fd），数据都在新 socket 上收发。
- **同一个端口可以有很多连接**：rank 8 和 rank 9 都连 10.0.0.1:29500，本端 IP 或端口不同，five-tuple 就不同，内核据此把收到的包分给对应的 socket。
- **端口被占**：两个进程在同一个端口上 `listen`，后来的那个会失败（`Address already in use`）。同一台机器上跑两个训练任务都用默认的 29500，第二个的 TCPStore 起不来，就是这个原因。
- **five-tuple 还在别处用**：网卡按它的哈希把包分到不同的接收队列（第七章），交换机按它的哈希把流分到不同的 uplink（第六章）。一条连接的所有包哈希值相同，所以一条连接总是落在同一个队列、同一条链路上。

### 3. three-way handshake 与连接失败的两种样子

`connect()` 发起连接时，两端交换三个包，各自告诉对方自己的起始 sequence number（第四章第 3 节），这叫**three-way handshake**：

```mermaid
%% 图：three-way handshake，以及连接失败的两种样子：对方回 RST（拒绝），或者一直没有回音（超时）
sequenceDiagram
  participant C as rank 8（node-1:41522）
  participant S as node-0:29500
  Note over C,S: 正常：有进程在 29500 上 listen
  C->>S: SYN（我的起始 sequence number x）
  S->>C: SYN-ACK（我的起始 sequence number y，确认 x+1）
  C->>S: ACK（确认 y+1）
  Note over C,S: 两边都是 ESTABLISHED；服务端的 accept() 返回新 socket
  Note over C,S: 失败一：29500 上没人 listen
  C->>S: SYN
  S->>C: RST
  Note over C: connect() 立刻返回 Connection refused
  Note over C,S: 失败二：SYN 被防火墙丢掉，或者路由不通
  C->>S: SYN
  C->>S: SYN（隔一会儿重发，间隔逐渐拉长）
  Note over C: 默认重试 6 次，约 131 秒后返回 Connection timed out
```

**说明**：

- **握手之后才有连接**：三个包走完，两端的 socket 都进入 `ESTABLISHED`。服务端内核在握手完成时就把连接放进监听 socket 的队列，应用调用 `accept()` 取走；队列的上限由 `listen` 的参数和 `net.core.somaxconn`（默认 4096）决定。
- **拒绝（RST）**：对方机器在，但那个端口上没有进程在 `listen`，对方内核回一个 RST（reset，复位）包，`connect` 马上失败，报 `Connection refused`。在训练里最常见的原因是 rank 0 还没起来，或者 `MASTER_PORT` 两边写得不一样。
- **没有回音（超时）**：SYN 发出去没有任何回应，内核隔一会儿重发一次、间隔逐渐拉长，默认重发 6 次（`net.ipv4.tcp_syn_retries`），按内核文档约 131 秒后放弃，报 `Connection timed out`。原因是包根本没到对方，或者回不来：防火墙丢弃、地址写错、走错了网卡（第三章）。
- **两种失败指向不同的地方**：refused 说明网络是通的，问题在对方进程；timed out 说明网络这一段就不通，先查地址和路由。NCCL 的 socket 连接对这两种错误都会重试（`socketConnectCheck`，[`src/misc/socket.cc`](https://github.com/NVIDIA/nccl/blob/v2.28.9-1/src/misc/socket.cc)）：每次失败后睡 100 ms × 已重试次数，最多 34 次（`NCCL_SOCKET_RETRY_CNT`、`NCCL_SOCKET_RETRY_SLEEP_MSEC`）。refused 这种立即返回的错误，重试满 34 次合计约一分钟，所以 rank 0 晚起来几十秒不会出错。

### 4. 在本系列里：TCPStore 与 NCCL 的 bootstrap

多机训练启动时，各个 rank 互相不知道对方的地址，只知道一个共同的约定：`MASTER_ADDR:MASTER_PORT`。从这一个地址出发，先后建起两套 TCP 连接：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：从 MASTER_ADDR:MASTER_PORT 出发建起的两套 TCP 连接：PyTorch 的 TCPStore 交换 ncclUniqueId，NCCL 的 bootstrap 再按 uniqueId 里的地址连成一个环
flowchart TB
  M["<b>约定的地址</b><br/>MASTER_ADDR:MASTER_PORT（默认 29500）"]
  ST["<b>TCPStore（PyTorch）</b><br/>• 服务端在这个端口上 listen<br/>• 其余 rank 各连一条 TCP 连接<br/>• 一个键值存储：set、get、wait"]
  UID["<b>交换 ncclUniqueId</b><br/>• rank 0 调 ncclGetUniqueId，set 进 store<br/>• 其余 rank get 出来<br/>• uniqueId 里有 NCCL root 的 IP 地址、端口和一个随机 magic"]
  ROOT["<b>NCCL bootstrap root</b><br/>• rank 0 起一个线程，在 uniqueId 里的地址上 listen<br/>• 每个 rank 连上来，报告自己的监听地址<br/>• root 告诉每个 rank 下一个 rank 的地址"]
  RING["<b>bootstrap 环</b><br/>• 每个 rank 连向下一个 rank<br/>• 在环上 AllGather 各 rank 的信息<br/>• 之后建 RDMA 连接时用它交换 QP 号、地址"]
  M --> ST
  ST -->|"有了 store，就能交换任意小数据"| UID
  UID -->|"每个 rank 都知道 root 在哪"| ROOT
  ROOT -->|"每个 rank 都知道下一个 rank 在哪"| RING
```

![TCPStore 与 NCCL bootstrap：上半是传的数据（TCPStore 里的 uniqueId、报到用的 extInfo），下半按顺序是 set、get、报到、root 回告下一个 rank 的地址、连环并核对 magic、环上 AllGather](/img/in-post/net-basics-bootstrap.svg)

**说明**：

- **TCPStore（①②）**：PyTorch 的 `init_process_group` 用它做「集合点」，是一个键值存储，提供 `set`、`get`、`wait`。服务端监听的就是 `MASTER_ADDR:MASTER_PORT`：直接启动时在 rank 0 进程里，用 torchrun 启动时在 0 号节点的 torchrun 进程里，地址不变。`ProcessGroupNCCL::broadcastUniqueNCCLID` 用它把 `ncclUniqueId` 发给所有 rank：rank 0 `set`，其余 rank `get`，还没有值就等（[`ProcessGroupNCCL.cpp`](https://github.com/pytorch/pytorch/blob/v2.12.0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp)）。
- **传的是什么（上图上半）**：
  - TCPStore 里的那一项：键是 `"0"`（这个进程组的第 0 个 communicator），值是 128 字节的 `ncclUniqueId`。PyTorch 不解读它，原样 `set`、`get`。
  - `ncclUniqueId` 拆开是 `ncclBootstrapHandle`：一个 64 位随机数 magic，加 root 的 socket 地址，其余字节补零（[`src/include/bootstrap.h`](https://github.com/NVIDIA/nccl/blob/v2.28.9-1/src/include/bootstrap.h)）。root 是 rank 0 里 NCCL 起的一个线程。
  - 每个 rank 报到时发一个 `extInfo`：自己的 rank 号、总 rank 数，以及自己开的两个监听地址 A、B。
- **NCCL 的 bootstrap（③～⑥）**（[`src/bootstrap.cc`](https://github.com/NVIDIA/nccl/blob/v2.28.9-1/src/bootstrap.cc) 的 `bootstrapRoot`、`bootstrapInit`）：
  - ③ 每个 rank 按 uniqueId 里的地址连 root，发 `extInfo` 报到。
  - ④ root 收齐以后，连回每个 rank 的 A，告诉它下一个 rank 的 B。
  - ⑤ 每个 rank 连下一个 rank 的 B，16 个 rank 连成一个环。
  - ⑥ 在环上做一次 AllGather，每个 rank 拿到所有 rank 的 proxy 线程地址等信息，后面的初始化都用得上。
- **magic 防误连**：bootstrap 的每条连接建立时，双方先核对 magic，不一致就断开。同一台机器上另一个任务恰好连到这个端口，也不会被当成自己人。
- **都是 control plane（控制面）**：这两套连接只传几十到几千字节的小消息：地址、句柄、拓扑信息。训练的数据走 NVLink 和 RDMA，不走它们；但它们连不通，训练就起不来。[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)讲 bootstrap 之后的初始化，[《RDMA 与 GPUDirect》第五章](/rdma-and-gpudirect.html#五连接建立)讲怎样借这条 TCP 连接交换 RDMA 的连接信息。

## 三、选路：network interface、IP 地址与 routing table

### 1. network interface：内核里代表一个端口的对象

内核收发数据时不直接面对网卡。驱动为网卡（NIC，Network Interface Card）的每个端口在内核里建一个对象，叫 **network interface**（网络接口），名字就是 `ens1f0`、`ib0`、`lo` 这些。IP 地址配在 network interface 上，routing table 的出口写的是 network interface，`ip`、`ss`、`tcpdump` 和 `NCCL_SOCKET_IFNAME` 认的也都是它：

![network interface：内核为网卡的一个端口建的对象，里面有名字、编号、MAC、MTU、状态、IP 地址、收发队列和计数器；lo、docker0、veth 这类 network interface 后面没有网卡](/img/in-post/net-basics-netif.svg)

**说明**：

- **和网卡的关系**：NIC 是插在机器里的硬件，network interface 是内核里的对象。NIC 名字里的 I 也是 interface，但两者不是一回事：一块双口 NIC 有两个端口，驱动建两个 network interface（第 5 节）。
- **可以这么理解**：fd 是进程手里指向一个 socket 的编号（第二章第 1 节）；network interface 是内核里代表「一个能收发帧的口」的对象。上层协议栈只跟它打交道，不关心它后面是以太网卡、InfiniBand 卡，还是根本没有硬件。
- **后面不一定有网卡**：`lo` 是 loopback（回环），发给 127.0.0.1 的包在内核里绕一圈就回来；`docker0` 是内核里的软件 bridge（网桥）；`veth` 是一对首尾相连的虚拟接口，一端放进容器里叫 `eth0`，另一端插在 `docker0` 上。这些 network interface 收发的帧都不经过任何网卡。
- **字段在后面各章出场**：MTU 决定一段最多多大（第四章第 2 节），收发队列对应网卡的 descriptor ring（第五章、第七章），计数器是排查丢包的第一站（第九章第 3 节）。
- **看它**：`ip link` 列出所有 network interface 的名字、MAC、MTU 和状态，`ip addr` 再加上 IP 地址，`ip -s link` 看计数器，`ethtool -l ens1f0` 看队列数。

### 2. IP 地址与 subnet

IPv4 地址是 32 位，写成四个 0–255 的数。地址后面的 `/24` 是**prefix length**（前缀长度）：前 24 位是网络号，后 8 位是这个网络里的主机号。网络号相同的两个地址在同一个**subnet**里，可以经交换机直接互通，不用经过路由器。

![10.0.0.1/24 的 32 位：前 24 位是网络号 10.0.0，后 8 位是主机号 1；node-0 和 node-1 的网络号相同，在同一个 subnet](/img/in-post/net-basics-subnet.svg)

**说明**：

- **同一 subnet**：10.0.0.1/24 和 10.0.0.2/24 前 24 位相同，在同一个 subnet 里。node-1 发给 node-0 的包直接交给交换机，交换机按 MAC 地址转发（第 4 节）。
- **不同 subnet**：目的地址不在本机任何一个 subnet 里时，包要先发给**gateway**（网关：一台路由器，或者 layer-3 switch，即三层交换机），由它往下一段转发。大规模 GPU 集群的计算网络常常每台 leaf 交换机下是一个 subnet，跨 leaf 就要经过路由（[《硬件互联》第八章](/hardware-interconnect-pcie-nvlink-and-topology.html#八集群级拓扑fat-tree-与-rail-optimized)）。
- **一个 network interface 可以有多个地址，一台机器有多个 network interface**：每个地址各自带一个 prefix length。`ip addr` 列出本机所有 network interface 和它们的地址。

### 3. routing table 决定从哪个 network interface 出去

`connect(10.0.0.1)` 时，内核拿目的地址去查**routing table**：每一行是一个目的网段和去那里的走法（从哪个 network interface 出去、要不要经 gateway、用哪个源地址）。几行都匹配时，选前缀最长、也就是最具体的那一行。

![routing table 查找：目的地址 10.0.0.1 同时匹配 10.0.0.0/24 和 default route（默认路由） 0.0.0.0/0，选前缀更长的 10.0.0.0/24，从 ens1f0 出去，源地址 10.0.0.2](/img/in-post/net-basics-route-lookup.svg)

**说明**：

- **longest prefix match**（最长前缀匹配）：default route `0.0.0.0/0` 匹配一切地址，但 prefix length 是 0，最不具体；只有别的行都不匹配时才用它。
- **路由同时决定源地址**：一个连接的本端 IP 就是出口 network interface 上的地址。同一个 rank 连不同的目的地址，可能从不同的 network interface 出去、用不同的源地址。
- **查一个地址怎么走**：`ip route get 10.0.0.1` 直接给出结果：从哪个 network interface（`dev`）出去、经不经 gateway（`via`）、源地址是什么（`src`）。连不通时第一件事就是在发送端跑这条命令。

### 4. neighbor table：同一 subnet 里找到对方的 MAC 地址

IP 地址决定包往哪去，真正在网线上送一个以太网帧，用的是网卡的硬件地址：**MAC 地址**（Media Access Control address，媒体访问控制地址，48 位，出厂时写在网卡里）。同一 subnet 里，发送端要先知道 10.0.0.1 对应哪个 MAC 地址，这一步叫 **ARP**（Address Resolution Protocol，地址解析协议）：

```mermaid
%% 图：ARP：node-1 broadcast 问「谁是 10.0.0.1」，node-0 unicast 回答自己的 MAC 地址；结果记进 neighbor table，后面的帧直接用
sequenceDiagram
  participant N1 as node-1（10.0.0.2）
  participant SW as 交换机
  participant N0 as node-0（10.0.0.1）
  participant X as 同 subnet 的其他机器
  N1->>SW: ARP 请求，目的 MAC 是 broadcast 地址：谁是 10.0.0.1？
  SW->>N0: 转发给所有端口
  SW->>X: 转发给所有端口（不是问它，丢弃）
  N0->>N1: ARP 回答：10.0.0.1 在 MAC b8:3f:d2:00:00:01
  Note over N1: 记进 neighbor table；之后发往 10.0.0.1 的帧，目的 MAC 就填它
```

**说明**：

- **neighbor table**：结果缓存在内核的 neighbor table 里，`ip neigh` 能看到每个地址对应的 MAC 地址和状态。过一段时间不用会重新确认。
- **经 gateway 时**：目的地址不在同一 subnet 时，ARP 问的是 gateway 的 MAC 地址。以太网帧只送到 gateway，IP 包里的目的地址不变，由 gateway 接着往下送。
- **ARP 失败**：对方不回答（地址写错、对方的 network interface 没起来、两边其实不在一个二层网络里），`connect` 最终报 `No route to host`。
- **InfiniBand 不用 ARP 和 MAC**：IB 网络有自己的地址（LID、GID）和 subnet manager（子网管理器），见[《RDMA 与 GPUDirect》第七章](/rdma-and-gpudirect.html#七链路层infiniband-与-roce-v2)。不过 IB 网卡上也能跑 IP（叫 IPoIB，network interface 的名字通常是 `ib0`、`ib1`），TCP 照样能走。

### 5. 多张网卡：NIC、NET 与 `NCCL_SOCKET_IFNAME`

NCCL 的日志和环境变量里，网卡有好几个名字：NIC、NET、HCA、`ens1f0`、`mlx5_0`。它们常常指同一个端口，只是在不同的层。以 node-1 上一块双口网卡的端口 1 为例：

| 层 | 这个端口叫什么 | 在哪里看到 | 谁用这个名字 |
|---|---|---|---|
| 硬件 | NIC 上的端口 1 | 机箱后面板 | — |
| PCIe | function `0000:1a:00.0` | `lspci` | NCCL 算 GPU 到网卡的 PCIe 距离 |
| network interface | `ens1f0` | `ip addr` | TCP/IP；`NCCL_SOCKET_IFNAME` |
| RDMA 设备 | `mlx5_0` 的端口 1 | `ibv_devices` | verbs；`NCCL_IB_HCA` |
| NCCL 拓扑里的 NIC 节点 | 整块卡（两个端口合成一个节点） | `NCCL_TOPO_DUMP_FILE` 导出的拓扑 | 算这块卡离哪张 GPU 近 |
| NCCL 的 NET 设备 | `NET/IB/0` | NCCL 日志 | 实际收发数据 |

Table: 同一个网卡端口在各层的名字

**说明**：

- **NIC 和 NET 为什么都要**：NIC 是 PCIe 拓扑上的一个点，回答「这块卡离哪张 GPU 近、要不要过 CPU」；NET 是 net 插件交给 NCCL 的收发设备，回答「数据从哪个口发出去」。一块双口卡在拓扑里只有一个位置，却有两个能独立收发的口，所以是一个 NIC、两个 NET。
- **HCA**（Host Channel Adapter，主机通道适配器）：InfiniBand 对 RDMA 网卡的叫法，`NCCL_IB_HCA` 里的 HCA 就是 RDMA 设备，写法是 `mlx5_0` 或带端口的 `mlx5_0:1`。
- **Socket 传输时**：没有 RDMA 设备，NET 设备直接对应一个 network interface，日志里是 `NET/Socket/0`。

同一张卡从上到下的对应关系：

![一块双口网卡在各层的样子：硬件上一张卡两个端口，PCIe 上两个 function，Linux 里每个端口一个 network interface 和一个 RDMA 设备，NCCL 拓扑里合成一个 NIC 节点、下面两个 NET 设备](/img/in-post/net-basics-nic-layers.svg)

**说明**：

- **硬件与 PCIe**：每个端口在 PCIe 上一般是一个独立的 function，有自己的地址（BDF：总线、设备、功能号，[《机器》第四章](/gpu-server-how-the-parts-work-together.html#四cpu-怎样找到设备怎样给它下命令)）。
- **Linux 里，每个端口两个对象**：驱动在每个 function 上建一个 network interface（第 1 节），收发走内核的 TCP/IP；再建一个 RDMA 设备，收发走 verbs，绕过内核协议栈（[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)）。两者在 `/sys` 里都指回同一个 PCIe 设备（[《机器》第七章](/gpu-server-how-the-parts-work-together.html#七驱动sys-与-dev软件看到的机器)）。
- **NCCL 里合并**：NCCL 按 PCIe 地址建 NIC 节点时忽略功能号，同一张卡的两个 function 落到同一个 NIC 上（[`src/graph/topo.cc`](https://github.com/NVIDIA/nccl/blob/v2.28.9-1/src/graph/topo.cc)）；每个端口各报一个 NET。拓扑怎样用它们，见[《NCCL 架构》第三章](/nccl-architecture-topology-channels-algorithms-and-protocols.html#三拓扑探测从-sys-和-nvml-到-xml-树)。

一台 8 卡 GPU 服务器上通常有好几类 network interface，各在各的 subnet 里：

![一台 GPU 服务器的 network interface：lo、docker0、管理网 eno1、前端或存储网 ens1f0、计算网 8 个 ib 接口；NCCL 没有设 NCCL_SOCKET_IFNAME 时按 ib、与 NCCL_COMM_ID 同 subnet、非 docker/lo/virbr、docker、lo 的顺序挑](/img/in-post/net-basics-server-interfaces.svg)

**说明**：

- **几类 network interface**：`lo` 是本机 loopback（127.0.0.1，只通本机）；`docker0` 是 Docker 建的虚拟 bridge（只通本机上的容器）；`eno1` 之类是接管理网的以太网口；`ens1f0` 之类是接前端或存储网的高速以太网口；`ib0`～`ib7` 是计算网 InfiniBand 网卡上的 IPoIB 接口，或者 RoCE 网卡对应的以太网接口。
- **NCCL 怎么挑**：bootstrap 和 Socket 传输用哪个 network interface，由 `ncclFindInterfaces` 决定（[`src/misc/socket.cc`](https://github.com/NVIDIA/nccl/blob/v2.28.9-1/src/misc/socket.cc)）。设了 `NCCL_SOCKET_IFNAME` 就只用它指定的；没设就按顺序找：名字以 `ib` 开头的；和 `NCCL_COMM_ID` 里的地址同一 subnet 的；除 `docker`、`lo`、`virbr` 以外的任何一个；最后才是 `docker`、`lo`、`virbr`。
- **会挑错的情形**：各 rank 挑中的 network interface 不在同一个 subnet（比如有的机器 `ib0` 有 IP、有的没有），一方报出的监听地址另一方连不到，表现为 bootstrap 连接超时；或者挑中了只有 1 Gb/s 的管理网口，Socket 传输慢一个数量级。所以多机任务一般显式写 `NCCL_SOCKET_IFNAME`，值是 network interface 名字的前缀（`ens1f0`、`ib`），开头加 `=` 表示完全匹配，加 `^` 表示排除。
- **在容器里**：容器有自己的网络 namespace（[《操作系统》第九章](/os-following-a-rank-from-launch-to-exit.html#九放进容器隔离限额与权限)），默认只看到一个 veth 的 `eth0`（第 1 节），包要经主机上的 bridge 和地址转换出去，看不到物理网卡。多机训练的容器一般用 `--network=host`（Kubernetes 里是 `hostNetwork: true`），或者用 Multus 之类的插件把物理网卡交给容器。
- **PyTorch 这一侧**：TCPStore 连的是 `MASTER_ADDR`，走哪个 network interface 由 routing table 决定，不看 `NCCL_SOCKET_IFNAME`；Gloo 后端用 `GLOO_SOCKET_IFNAME` 指定。

## 四、进内核：send buffer 与 TCP 的可靠传输

### 1. `send()` 把数据拷进 send buffer

连接建好后，rank 8 调用 `send(fd, buf, 1 MB)`。这是一个 system call：CPU 切进内核，内核把 `buf` 里的数据**拷贝**到 socket 的 send buffer，然后返回。返回值是拷进去的字节数，不是对端收到的字节数。

![send 的拷贝：rank 8 用户态的 1 MB buffer 被 CPU 拷进内核里 socket 的发送队列；发送队列里分成已发未确认、未发两段，对端确认后才释放](/img/in-post/net-basics-send-buffer.svg)

**说明**：

- **返回不等于送到**：`send` 返回时，数据可能还一个字节都没上网线。真正送到，要等对端回了确认（第 3 节）；在那之前，内核一直在发送队列里留着这份数据，以备重传。
- **缓冲区满了会怎样**：send buffer 有上限（`net.ipv4.tcp_wmem` 的第三个值，内核会在上限内自动调大）。满了时，阻塞的 socket 让 `send` 睡下去，等对端确认、腾出空间再醒；非阻塞的 socket 立即返回 `EAGAIN`，由应用过一会儿再试。NCCL 的 socket 都设成非阻塞，由 proxy 线程反复推进。
- **每个字节被 CPU 拷一次**：拷贝由执行 `send` 的那个核做，1 MB 就要读 1 MB、写 1 MB 内存。对端 `recv` 时还要再拷一次（第七章）。这是 TCP 路径的主要 CPU 开销之一（第八章）。
- **小消息与 Nagle**：TCP 默认开着 Nagle 算法：前一个小段还没被确认时，后面的小数据先攒着，攒够一段或者等到确认再发。它省带宽，但给请求—应答式的小消息加了延迟。NCCL 给每个 socket 设了 `TCP_NODELAY`（关掉 Nagle），小消息立即发出。

### 2. 切成段：MTU 与 MSS

以太网一帧能装的 IP 包最大是 **MTU**（Maximum Transmission Unit，最大传输单元），默认 1500 字节，数据中心里常调成 9000（叫 jumbo frame，巨型帧）。IP 头 20 字节、TCP 头 20 字节，剩下的就是一段能装的数据，叫 **MSS**（Maximum Segment Size，最大段长）：1500 − 40 = 1460。Linux 默认还在 TCP 头里带 12 字节的时间戳选项，实际每段装 1448 字节。

![1 MB 被切成 725 段：每段 1448 字节数据，前面加 32 字节 TCP 头（含时间戳）和 20 字节 IP 头，正好 1500 字节的 MTU；MTU 9000 时每段 8948 字节，只要 118 段](/img/in-post/net-basics-segments.svg)

**说明**：

- **段数**：1 MB（1048576 字节）÷ 1448 ≈ 725 段。每一段都要有自己的头、自己的 sequence number，对端要逐段处理。
- **jumbo frame**：MTU 9000 时 MSS 是 8948，同样 1 MB 只要 118 段，头的开销和每段的处理次数都降到约六分之一。但一条路径上所有网卡和交换机的 MTU 都要调成一样，有一处是 1500，大包就过不去（第九章第 1 节讲怎样测）。
- **谁来切**：逻辑上由 TCP 切；实际上内核常常交给网卡切成一个个 MSS（第五章第 3 节），对端网卡也可能先把它们拼回大段再交给内核（第七章第 2 节）。
- **RDMA 的 MTU**：RDMA 也按 MTU 分包，但 IB 的 MTU 是 256 到 4096 字节，和以太网的 1500、9000 是两套数，见[《RDMA 与 GPUDirect》第六章](/rdma-and-gpudirect.html#1-同一套-verbs两种链路)。

### 3. sequence number、确认与重传

TCP 给发出的每个字节编一个**sequence number**（sequence number），每段带着自己第一个字节的 sequence number。接收端回 **ACK**（acknowledgment，确认），里面写「下一个我想要的 sequence number」，意思是这之前的都收到了。发送端收到 ACK 才把对应的数据从发送队列里删掉。

```mermaid
%% 图：sequence number 与确认：第 2 段丢了，接收端每收到后面的段都重复确认 2896；发送端收到三个重复确认就立即重传第 2 段，接收端补齐后一次确认到 7240
sequenceDiagram
  participant S as 发送端（rank 8 的内核）
  participant R as 接收端（rank 0 的内核）
  S->>R: 段 1：sequence number 0，1448 字节
  R->>S: ACK 1448
  S-xR: 段 2：sequence number 1448（丢了）
  S->>R: 段 3：sequence number 2896
  R->>S: ACK 1448（重复：还在等 1448）
  S->>R: 段 4：sequence number 4344
  R->>S: ACK 1448（重复）
  S->>R: 段 5：sequence number 5792
  R->>S: ACK 1448（第三个重复）
  Note over S: 三个重复 ACK：判断段 2 丢了，立即重传，不等超时
  S->>R: 重传段 2：sequence number 1448
  R->>S: ACK 7240（段 2 到 5 都齐了）
```

**说明**：

- **ACK 是累计的**：ACK 1448 的意思是「1448 之前的字节都收到了」。段 3、4、5 到了也不能确认，因为中间缺了段 2；接收端先把它们存着，等段 2 补上再一起确认。
- **fast retransmit**（快速重传）：发送端连续收到三个重复的 ACK，就知道某一段丢了，后面的段在陆续到达，于是立即重传，延迟只多一个来回。
- **timeout retransmission**（超时重传）：如果丢的是最后几段，后面没有段来触发重复 ACK，发送端只能等重传定时器（RTO，Retransmission Timeout）超时。RTO 按测得的 RTT（Round-Trip Time，往返时间）算，但 Linux 下最小 200 ms。数据中心里一个来回只有几十微秒，一次 timeout retransmission 就让这条消息慢了几千倍。
- **为什么丢包这么贵**：TCP 还把丢包当作网络拥塞的信号，丢一次就把发送速率砍掉一截（下一节）。所以 TCP 在偶尔丢包的网络上也能工作，只是吞吐和尾延迟变差；RDMA 的重传机制更粗（丢一个包，后面的全部重发），所以要求网络基本不丢包（[《RDMA 与 GPUDirect》第六章](/rdma-and-gpudirect.html#4-无损与拥塞信用流控-vs-pfc--ecn)）。

### 4. 窗口：一次能有多少数据在路上

发送端不等每一段的 ACK 回来再发下一段，而是一次发出一批，这批「已发出、未确认」的数据量叫**在途数据**。它的上限取两个窗口中较小的一个：

- **receive window**（接收窗口）：接收端在每个 ACK 里告诉发送端「我的 receive buffer（接收缓冲区）还能放多少」，防止发得比对方 `recv` 得快（流量控制）。
- **congestion window**（拥塞窗口，cwnd）：发送端自己估计「网络还能承受多少」，防止把中间的交换机挤爆（congestion control，拥塞控制）。

![发送窗口：sequence number 轴上分成已确认、已发未确认、可以发、还不能发四段；窗口大小取 receive window 和 congestion window 的较小者；下方算 BDP（Bandwidth-Delay Product，带宽时延积）：100 Gb/s 乘 30 微秒 RTT 约 375 KB](/img/in-post/net-basics-window.svg)

**说明**：

- **BDP**：要把链路跑满，在途数据至少要等于「带宽 × RTT」。100 Gb/s（12.5 GB/s）、RTT 30 µs 时是 375 KB。窗口比这小，发送端发完一窗就只能干等 ACK，链路有一部分时间空着。
- **slow start**（慢启动）：新连接的 congestion window 从 10 段（约 14 KB）开始，每收到一个 RTT 的确认就大约翻倍，直到出现丢包或者到达阈值。从 14 KB 涨到 375 KB 要五个来回左右，所以短连接、短消息往往跑不满带宽。
- **丢包后收缩**：congestion control 算法（Linux 常用 CUBIC，由内核配置决定默认值）在检测到丢包时把 congestion window 砍掉一截，再慢慢涨回来。
- **空闲后重来**：连接空闲超过一个 RTO 后，Linux 默认把 congestion window 退回初始值（`net.ipv4.tcp_slow_start_after_idle = 1`），下一次发送又要从 slow start 开始。间歇性的大消息因此每次都要「热身」。

## 五、出主机：发送队列、descriptor ring 与 offload

### 1. 从协议栈到网卡的发送队列

TCP 切好的段交给 IP 层加上 IP 头，查好 neighbor table 填上 MAC 地址，再经过一层**排队规则**（qdisc，queueing discipline：内核里决定多个包按什么顺序、什么速率交给网卡的一层），最后交给网卡驱动。现在的网卡有几十个**发送队列**，内核一般让每个 CPU 核用自己的队列，互不加锁。

![发送路径的分层：TCP 切段、IP 加头、neighbor table 填 MAC、qdisc 排队，然后按发送方所在的 CPU 核选一个发送队列，交给网卡驱动](/img/in-post/net-basics-tx-path.svg)

**说明**：

- **内核里的包**：每个包在内核里是一个 `sk_buff` 结构（常简写 skb），里面有指向数据的指针和各层头的位置。数据只拷一次（`send` 那次），之后各层只在前面加头、传指针。
- **选队列**：XPS（Transmit Packet Steering，发送包导向）按发送方所在的 CPU 选发送队列（[内核文档 scaling](https://www.kernel.org/doc/html/v6.12/networking/scaling.html)）。同一条连接的包会留在同一个队列里，保持顺序。
- **qdisc 满了**：队列满时包先在 qdisc 里等；qdisc 也满了就丢弃，内核里计一次丢包（`ip -s link` 的 `TX dropped`）。

### 2. descriptor ring 与 DMA

每个发送队列对应网卡的一个**descriptor ring**：主机内存里的一个环形数组，每一项（描述符）写着一个包的数据在哪、多长。这一套在[《机器》第五章](/gpu-server-how-the-parts-work-together.html#五dma设备自己读写内存)讲过，网卡发包就是它的一个实例：

![发送 descriptor ring：驱动把 skb 数据的总线地址和长度写进描述符，移动 tail 并写网卡的 doorbell（门铃）寄存器；网卡用 DMA 读描述符、再读数据发出，然后写回完成，驱动释放 skb](/img/in-post/net-basics-tx-ring.svg)

**说明**：

- **驱动写描述符**：驱动把 skb 数据所在的总线地址（DMA 用的地址，经 IOMMU 翻译，见[《操作系统》第四章](/os-following-a-rank-from-launch-to-exit.html#四给设备用的内存锁页注册与-iommu)）和长度写进下一个空描述符，移动尾指针 tail。
- **敲 doorbell**：驱动写网卡的 doorbell 寄存器（一次 MMIO 写），告诉网卡「tail 到这儿了」。一次可以挂好几个包再敲一次 doorbell，摊薄开销。
- **网卡 DMA 读**：网卡从 head 到 tail 依次读描述符、按地址读数据，封成帧发出。CPU 在这期间不参与。
- **完成**：网卡发完一批，写回完成标记并（可能合并几次）发 interrupt；驱动在 interrupt 处理里释放已经发出去的 skb 占的内存。注意这里释放的是这一份包的内存，TCP 发送队列里的那份数据还要等对端 ACK 才删（第四章第 3 节）。

### 3. offload：TSO 与 checksum

逐个 1448 字节地切段、算 checksum，每段都要 CPU 处理一次。现在的网卡能把这些活接过去，叫**offload**（卸载）：

![TSO：不 offload 时 CPU 把 64 KB 切成 45 个段、每段算 checksum，交给网卡 45 个包；开了 TSO 和 checksum offload，内核交给网卡一个 64 KB 的大段和一份头模板，网卡切成 45 个帧，填好每个帧的 sequence number 和 checksum](/img/in-post/net-basics-tso.svg)

**说明**：

- **TSO**（TCP Segmentation Offload，TCP 分段卸载）：内核交给网卡一个最大约 64 KB 的大段和一份头的模板，网卡按 MSS 切成小段，给每段填好 sequence number 和长度（[内核文档 segmentation offloads](https://www.kernel.org/doc/html/v6.12/networking/segmentation-offloads.html)）。协议栈处理的次数从每 1448 字节一次降到每 64 KB 一次。
- **checksum offload**：IP 头和 TCP 段都有 checksum，由网卡算、由网卡验，CPU 不用逐字节扫一遍。
- **GSO**（Generic Segmentation Offload，通用分段卸载）：网卡不支持 TSO 时，内核把切段推迟到交给驱动前的最后一刻再做，前面各层仍按大段处理一次。
- **看开没开**：`ethtool -k ens1f0` 列出每项 offload 的开关，`tcp-segmentation-offload: on` 就是 TSO 开着。offload 减少的是每个包的处理次数，不减少 `send` 那次拷贝。

## 六、过网络：以太网帧、交换机与排队

### 1. 一帧里有什么，line rate 里有多少是数据

网卡发出的是以太网帧。除了 1500 字节的 IP 包，每帧前面还有 MAC 头，后面有校验码，帧和帧之间还有规定的空闲：

![一个以太网帧在线上的字节：前导码 8、目的 MAC 6、源 MAC 6、类型 2、IP 头 20、TCP 头 32、数据 1448、校验码 4、帧间隔 12，共 1538 字节，数据占 94.1%；MTU 9000 时数据占 99.0%](/img/in-post/net-basics-frame.svg)

**说明**：

- **固定开销 38 字节**：前导码 8、MAC 头 14、校验码（FCS，Frame Check Sequence）4、帧间隔 12。再加 IP 头和 TCP 头 52 字节，一帧 1538 字节的线上时间里只有 1448 字节是应用数据，94.1%。
- **100 Gb/s 实际能跑多少**：100 Gb/s 是每个方向的 line rate（以太网全双工，收发各 100 Gb/s），合 12.5 GB/s 单向；乘以 94.1%，TCP 在 MTU 1500 下的上限约 11.8 GB/s 单向。MTU 9000 时数据占 8948 ÷ 9038 = 99.0%，上限约 12.4 GB/s 单向。
- **Gb/s 和 GB/s**：网络速率按比特计，100 Gb/s ÷ 8 = 12.5 GB/s；400 Gb/s 是 50 GB/s 单向。本系列里网卡的数字都按这个换算，并注明单向。
- **单条 TCP 连接到不了这个上限**：上面算的是线路的上限；单条连接通常先受限于一个 CPU 核的处理能力（第八章第 2 节）。

### 2. 交换机怎样转发：MAC 表、路由与 ECMP

交换机有很多端口。一个帧从某个端口进来，交换机查表决定从哪个端口出去：

![交换机转发：左边二层交换机按目的 MAC 查 MAC 表找到出口端口；右边 leaf 交换机有四条到 spine 的上行，按 five-tuple 的哈希选一条，两条大流哈希到同一条上行时那条上行拥堵](/img/in-post/net-basics-switch-forwarding.svg)

**说明**：

- **二层转发**：交换机记住每个源 MAC 地址是从哪个端口进来的（MAC 表），之后发往这个 MAC 的帧就只从那个端口出去。表里没有的目的地址（以及 broadcast（广播），比如 ARP 请求）往所有端口发一份。
- **三层转发**：跨 subnet 时，layer-3 switch（或路由器）按目的 IP 查自己的 routing table，选下一跳，换上新的 MAC 头再发出去。
- **ECMP**（Equal-Cost Multi-Path，等价多路径）：leaf 到 spine 有多条一样好的上行时，交换机对每个包的 five-tuple 算哈希，按哈希值选一条。同一条连接的包哈希值相同，总走同一条上行，不会 out-of-order（乱序）；代价是几条大流可能哈希到同一条上行上挤在一起，旁边的上行却空着。AI 训练的流少而大，这个问题很明显，[《硬件互联》第八章](/hardware-interconnect-pcie-nvlink-and-topology.html#1-fat-tree-与超额订阅)讲了缓解办法。
- **一条连接只走一条路**：这也是 NCCL 的 Socket 传输、RDMA 传输都要开多条连接（多个 socket、多个 QP）的原因之一：流多了，哈希才分得开。

### 3. 排队与丢包

交换机的一个出口端口同一时刻只能以 line rate 往外发。几个入口同时往同一个出口送数据时，多出来的帧在出口的缓冲区里排队；缓冲区满了，新来的帧就被丢弃：

![出口排队：两个入口各以 100 Gb/s 发往同一个出口，出口每秒只能发 100 Gb/s，队列以 100 Gb/s 的速度增长；超过 ECN 阈值时给包打标记，缓冲区满了丢包，开了 PFC 时向上游发暂停帧](/img/in-post/net-basics-queue-drop.svg)

**说明**：

- **多打一**：两个入口满速发往一个出口，入的速度是出的两倍，队列每微秒涨 12.5 KB。集合通信里多个 rank 同时发给一个 rank（all-to-all、多个 ring 的流汇到同一条链路上）就是这种情形。
- **排队就是延迟**：一个包到出口时前面已经排了 1 MB，它要等 1 MB ÷ 12.5 GB/s = 80 µs 才轮到。空载时一跳不到 1 µs 的交换机，忙时能多出几十到上百微秒。
- **满了就丢**：普通以太网交换机缓冲区满时直接丢弃新来的帧，由 TCP 的重传补救（第四章第 3 节）。
- **ECN**（Explicit Congestion Notification，显式拥塞通知）：队列超过一个阈值时，交换机不丢包，而是在 IP 头里打一个标记；接收端把标记带回给发送端，发送端主动降速。这样在丢包之前就能刹车。
- **PFC**（Priority Flow Control，基于优先级的流量控制）：队列快满时向上游端口发暂停帧，让上游先别发，从而一个包都不丢。RoCE 网络靠 PFC 加 ECN 做到不丢包，代价和风险见[《RDMA 与 GPUDirect》第六章](/rdma-and-gpudirect.html#4-无损与拥塞信用流控-vs-pfc--ecn)。

### 4. 一个包在网络里的延迟

一个包从发送端网卡到接收端网卡，花的时间由四段组成：

![一个 1538 字节的帧经一台交换机的延迟（示意）：两次串行化各 0.12 微秒、两段 15 米光纤各传播 0.075 微秒、交换机转发几百纳秒，空载合计 1 微秒左右；排队从 0 到几十微秒，忙时是最大的一项](/img/in-post/net-basics-wire-latency.svg)

**说明**：

- **串行化**：把一帧的比特一个个送上线所需的时间，等于帧长 ÷ line rate。1538 字节在 100 Gb/s 上是 0.12 µs，在 400 Gb/s 上是 0.03 µs，在 10 Gb/s 上是 1.2 µs。交换机先收完整帧再转发时，每一跳都要再串行化一次。
- **传播**：信号在光纤里每米约 5 ns，机房里几十米就是零点几微秒。
- **交换机转发**：查表、过交换芯片，现在的数据中心交换机一跳在几百纳秒量级（随型号和转发方式不同）。
- **排队**：上一节的那一项，空载时是 0，忙时从几微秒到几百微秒，是延迟抖动的主要来源。
- **和主机里比**：空载时网络这一段合计 1 µs 左右；TCP 一个来回 20–50 µs，大头在两端主机里（第八章第 1 节）。

## 七、到对端：interrupt、NAPI 与 recv

### 1. 收包队列与 RSS

对端网卡收包用的也是 descriptor ring，方向反过来：驱动事先在每个接收队列里挂好一批空缓冲区，网卡收到帧，用 DMA 写进下一个空缓冲区，再写回一个完成项。网卡有几十个接收队列，一个帧进哪个队列，由 **RSS**（Receive Side Scaling，接收端扩展）决定：对帧头里的 IP 地址和端口（四元组）算哈希，按哈希选队列。

![RSS：网卡对每个帧的四元组算哈希，查 indirection table（间接表）选一个接收队列；每个队列有自己的 interrupt，绑在一个 CPU 核上；同一条连接的帧总进同一个队列、同一个核](/img/in-post/net-basics-rx-rss.svg)

**说明**：

- **每个队列一个 interrupt**：每个接收队列有自己的 MSI-X interrupt（[《机器》第六章](/gpu-server-how-the-parts-work-together.html#六做完了怎么告诉-cpu中断与轮询)），通常绑在不同的核上，于是不同连接的收包分摊到多个核（[内核文档 scaling](https://www.kernel.org/doc/html/v6.12/networking/scaling.html)）。
- **一条连接只用一个核**：同一条连接的四元组不变，哈希不变，总落在同一个队列、同一个核上。单条 TCP 连接的接收速度因此受一个核的处理能力限制，这是第八章第 2 节那个「一个核驱动约 42 Gb/s」的来源，也是 NCCL Socket 传输用多条连接的另一个原因。
- **缓冲区不够**：驱动来不及补空缓冲区，网卡收到帧没地方放，只能丢掉，计在网卡的统计里（mlx5 驱动叫 `rx_out_of_buffer`，第九章第 3 节）。
- **interrupt 绑在哪个核**：`/proc/interrupts` 列出每个 interrupt 在各核上的次数；interrupt 核和接收进程不在同一个 NUMA 节点时，数据要跨 socket 搬（[《硬件互联》第六章](/hardware-interconnect-pcie-nvlink-and-topology.html#六numa-与亲和)）。

### 2. interrupt 与 NAPI polling

如果每来一个包就发一次 interrupt，100 Gb/s 下每秒几百万次 interrupt，CPU 光处理 interrupt 就饱和了。Linux 用 **NAPI**（New API，内核收包的一套接口）在 interrupt 和 polling 之间切换：

![NAPI 的时间线：第一个包到达触发 interrupt；interrupt 处理只关掉这个队列的 interrupt 并安排 polling；softirq（软中断）里 polling，一次最多收 64 个包；收不完就接着 polling，收完了才重新打开 interrupt](/img/in-post/net-basics-napi.svg)

**说明**：

- **interrupt 只做一件事**：关掉这个队列的 interrupt，安排一次 polling，然后返回（[内核文档 NAPI](https://www.kernel.org/doc/html/v6.12/networking/napi.html)）。
- **polling 收一批**：在 softirq（内核推迟到 interrupt 之后执行的那部分处理）里，驱动的 polling 函数从完成队列里一次最多取 64 个包（默认的 NAPI 权重）交给协议栈。还有包就继续 polling；队列空了才重新打开 interrupt。忙的时候几乎不 interrupt，闲的时候不白转。
- **GRO**（Generic Receive Offload，通用接收卸载）：把同一条连接里连续到达的小段在交给 TCP 之前拼成一个大段，是 TSO 在接收方向的对应物。TCP 处理一个 64 KB 的段和处理一个 1448 字节的段花的时间差不多，拼起来就少处理几十次。
- **interrupt coalescing**（中断合并）：网卡自己也会攒一会儿（几微秒到几十微秒）或者攒够几个包再发 interrupt，用 `ethtool -c` 查看。攒得越久，interrupt 越少，单个包的延迟越高。

### 3. 交给 socket：唤醒 recv、回 ACK

TCP 处理完一个段，按四元组找到对应的 socket，把数据挂到它的接收队列上，然后做两件事：唤醒在等这个 socket 的线程，回一个 ACK。

![接收端的最后一段：TCP 把数据挂进 rank 0 的 socket 接收队列并回 ACK；rank 0 的线程被唤醒，recv 把数据从内核拷进用户 buffer；receive window 随之腾出空间](/img/in-post/net-basics-recv-path.svg)

**说明**：

- **唤醒**：rank 0 的线程如果睡在 `recv`、`poll` 或 `epoll_wait` 上，内核把它标成可运行，调度器安排它上一个核（[《操作系统》第六章](/os-following-a-rank-from-launch-to-exit.html#六训练循环线程在哪个核上什么时候跑)）。唤醒加调度要几微秒；系统忙时更久。
- **第二次拷贝**：`recv` 把数据从内核的接收队列拷进 rank 0 的 buffer，又是一次 CPU 读写。和发送端的那次合起来，一条消息在两端各被 CPU 拷一次。
- **ACK 与窗口**：ACK 告诉发送端到哪儿都收到了，同时带上 receive window。应用 `recv` 得慢、接收队列攒满时，窗口降到 0，发送端就停下来等（第四章第 4 节）。`ss` 里接收端的 `Recv-Q` 一直很大，说明应用读得太慢（第九章第 2 节）。
- **延迟确认**：接收端不一定每段都立刻回 ACK，常常攒两段，或者等一个几十毫秒的定时器，能和反向的数据一起捎回去就更好。这省了包，但和发送端的 Nagle 叠在一起会让小消息多等一个定时器；`TCP_NODELAY` 就是为了避开这种情况。

## 八、这条路的代价，与 RDMA 拿掉了哪几段

### 1. 延迟花在哪

把前面几章串起来，一条小消息从 rank 8 的 `send` 到 rank 0 的 `recv` 返回，时间分布在这些地方：

![一个来回的延迟分布（示意）：发送端 system call 与协议栈、网络一跳约 1 微秒、接收端 interrupt、softirq、协议栈、唤醒线程和拷贝，再原路返回；TCP 同机房一个来回 20 到 50 微秒，网络只占一小部分；RDMA 单向 1 到 2 微秒](/img/in-post/net-basics-latency-budget.svg)

**说明**：

- **主机里的几段是大头**：system call、协议处理、interrupt 与 softirq、唤醒线程、两次拷贝，每一段都是微秒量级，两端加起来远大于网络本身的 1 µs。
- **实测量级**：数据中心里 TCP 一个来回在 20–50 µs（机架内空载时约 23 µs，忙时中位数约 47 µs）；同样条件下 RDMA WRITE 单向 1–2 µs。这些数字和出处见[《RDMA 与 GPUDirect》第二章](/rdma-and-gpudirect.html#2-算一算cpu-与内存能不能喂饱-400-gbs)。
- **对集合通信意味着什么**：[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)里的 α 是每一步的固定开销。TCP 的 α 是几十微秒，小消息的 all_reduce 每一步都要付一次，所以小消息走 TCP 尤其吃亏。

### 2. CPU 与内存带宽花在哪

带宽的账看每个字节被谁碰了几次：

![每个字节的去向：发送端 CPU 从用户 buffer 读、写进内核 buffer，网卡 DMA 读内核 buffer；接收端网卡 DMA 写内核 buffer，CPU 读出、写进用户 buffer；每端主机内存被访问三次，两次由 CPU 完成](/img/in-post/net-basics-byte-touches.svg)

**说明**：

- **CPU 拷贝**：每端一次，由跑 `send` / `recv` 的那个核做。一个核的 `memcpy` 在 10 GB/s 量级（经验值，随内存代际和是否跨 NUMA 变化）。
- **协议处理**：开了 TSO、GRO 等 offload 后，单条长连接上一个核大约能驱动 42 Gb/s（约 5 GB/s），长短流混跑时更低（《Understanding Host Network Stack Overheads》，SIGCOMM 2021）。100 Gb/s 的网卡，单条 TCP 连接跑不满；要用多条连接、多个核。
- **内存带宽**：每个字节在每端主机内存上被读写三次（拷贝的一读一写，加上网卡 DMA 的一次）。400 Gb/s 的网卡收发满速时，这就是每端几百 GB/s 的内存流量，八张网卡加起来超过两颗 CPU 的内存带宽（[《RDMA 与 GPUDirect》第二章](/rdma-and-gpudirect.html#2-算一算cpu-与内存能不能喂饱-400-gbs)）。
- **数据在显存里时更多**：上面没算 GPU。数据在显存里时，发送前还要先拷到主机内存，接收后再拷回显存，又多两次 PCIe 传输和两次主机内存访问。

### 3. RDMA 拿掉了哪几段

把本文走过的路径和 RDMA 的对一对：

![同一条路径的两种走法：TCP 经过 system call、拷贝进内核、协议栈切段与重传、qdisc 与驱动、网卡 DMA、网络、对端 interrupt 与 softirq、协议栈、唤醒、拷贝给应用；RDMA 只剩用户态写描述符和 doorbell、网卡 DMA 直接读写应用 buffer、网卡做分段确认重传、polling 完成队列](/img/in-post/net-basics-rdma-bypass.svg)

**说明**：

- **拿掉 system call 和内核协议栈**（kernel bypass）：应用在用户态直接往网卡的队列里写描述符、敲 doorbell，用 polling 完成队列代替 interrupt 和唤醒。
- **拿掉拷贝**（zero copy）：网卡直接 DMA 读写应用事先注册过的 buffer，没有内核缓冲区。代价是 buffer 要先注册、钉住（[《操作系统》第四章](/os-following-a-rank-from-launch-to-exit.html#四给设备用的内存锁页注册与-iommu)）。
- **拿掉 CPU 上的协议处理**（offload）：分段、sequence number、确认、重传都在网卡里做，CPU 每条消息只参与一次「提交」和一次「收完成」。
- **没有拿掉的**：网络这一段还在，排队、丢包照样会发生；RDMA 对丢包更敏感，所以 InfiniBand 用链路层的信用 flow control（流控）、RoCE 用 PFC 加 ECN 做到基本不丢包。连接建立和交换地址仍然借 TCP（第二章第 4 节）。
- 细节在[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)：第二章算三条路径的账，第三到六章讲 verbs 的对象、操作、连接和链路层。

## 九、出了问题：从外面看一条连接

### 1. 连不上：按路径一段段查

连接建立失败时，按第二、三章走过的路径从近到远查：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：连不上时按路径一段段查：本端选的地址、对端地址通不通、端口有没有人听、大包过不过得去
flowchart TB
  S["<b>connect 失败或 bootstrap 超时</b>"]
  A["<b>本端从哪张网卡出去</b><br/>• ip route get 10.0.0.1：看 dev 和 src<br/>• NCCL_DEBUG=INFO：看 NCCL 选了哪个接口和地址"]
  B{"ping 10.0.0.1 通吗"}
  C["<b>网络这段不通</b><br/>• 地址或 subnet 写错<br/>• ip neigh 里对方是 FAILED：二层不通<br/>• 防火墙丢包、容器没用 host 网络"]
  D{"报错是 refused 还是 timed out"}
  E["<b>refused：对方端口上没人听</b><br/>• 对方进程还没起来，或已经退出<br/>• 端口写错：ss -ltn 看对方在听哪个端口"]
  F["<b>timed out：SYN 没到或没回来</b><br/>• 防火墙只放了 ping 没放这个端口<br/>• 回程走了另一张网卡"]
  G{"小包通、大包不通吗"}
  H["<b>MTU 不一致</b><br/>• ping -M do -s 8972 10.0.0.1 测 9000 能不能过<br/>• 路径上所有接口的 MTU 调成一样"]
  S --> A
  A --> B
  B -->|"不通"| C
  B -->|"通"| D
  D -->|"refused"| E
  D -->|"timed out"| F
  D -->|"连上了，但传大数据卡住"| G
  G -->|"是"| H
```

**说明**：

- **先看本端**：`ip route get` 给出内核实际会用的出口和源地址；NCCL 在 `NCCL_DEBUG=INFO` 下会打印它选中的 bootstrap 接口和地址（`NCCL_SOCKET_IFNAME` 设了没有、选中了哪个），各 rank 的这一行应该在同一个 subnet 里。
- **ping 测的是 IP 层**：ping 用的是 ICMP 协议，不经过 TCP 端口。ping 通而 `connect` 超时，问题多半在防火墙规则或端口上。
- **端口有没有人听**：在对方机器上 `ss -ltn` 列出所有在 `LISTEN` 的 TCP 端口；在本端 `nc -zv 10.0.0.1 29500` 只做一次握手，看这个端口连不连得上。
- **大包过不去**：`ping -M do -s 8972` 发一个不许分片、总长 9000 字节（8972 + 8 字节 ICMP 头 + 20 字节 IP 头）的包。小包通、大包不通，说明路径上有一处 MTU 比两端小，表现为连接能建立、一传大数据就卡住。

### 2. 连上了但慢：`ss` 看一条连接

`ss -tinp` 列出每条 TCP 连接的内部状态，是看「这条连接为什么慢」最直接的工具：

```bash
ss -tinp dst 10.0.0.1      # 本机发往 10.0.0.1 的所有 TCP 连接：状态、队列、窗口、RTT、重传
ss -ltn                    # 本机所有在 LISTEN 的端口
```

![ss -tinp 一条连接里最常看的六个字段：State、Recv-Q 与 Send-Q、rtt 与 rto、mss 与 cwnd、retrans、delivery_rate，每个字段注明它对应本文哪一节](/img/in-post/net-basics-ss-fields.svg)

**说明**：

- **`Recv-Q` 和 `Send-Q`**：对已建立的连接，`Recv-Q` 是已到达、应用还没读走的字节；`Send-Q` 是已发出、对端还没确认的字节。接收端 `Recv-Q` 一直很大，是应用读得慢；发送端 `Send-Q` 一直很大，是网络或对端跟不上。对 `LISTEN` 的 socket，`Recv-Q` 是等着被 `accept` 的连接数。
- **`rtt` 与 `rto`**：平滑后的 round-trip time 和它的波动，以及当前的重传超时。数据中心里 `rtt` 是零点几毫秒以上，说明路上在排队，或者对端处理不过来。
- **`cwnd` 与 `mss`**：congestion window（以段为单位）和段长。`cwnd` × `mss` 远小于 BDP，这条连接就跑不满（第四章第 4 节）。
- **`retrans`**：`当前未确认的重传段数/累计重传段数`。累计值在涨，说明路上在丢包。
- **`delivery_rate`**：最近一段时间实际送达的速率，直接对比 line rate。

### 3. 丢包和重传记在哪

一个包可能在路上任何一处被丢，每一处都有自己的计数：

![丢包计数沿路径的位置：发送端 qdisc 与网卡发送丢包看 ip -s link；交换机端口丢包与 ECN、PFC 计数在交换机上看；接收端网卡缓冲区不够看 ethtool -S；softirq 处理不过来看 /proc/net/softnet_stat；TCP 层的重传与超时看 nstat](/img/in-post/net-basics-drop-counters.svg)

**说明**：

- **网卡这一层**：`ip -s link show ens1f0` 给出每张网卡收发的包数、错误数、丢弃数；`ethtool -S ens1f0` 给出驱动自己的详细计数，名字随驱动而不同（mlx5 的 `rx_out_of_buffer` 是 receive buffer 不够丢的包，`rx_prio3_pause` 之类是收到的 PFC 暂停帧）。
- **softirq 这一层**：`/proc/net/softnet_stat` 每个核一行，第二列是因为积压队列满了丢掉的包，第三列是 polling 收包时预算用完、只好下次再收的次数；后者一直涨，说明收包的核忙不过来。
- **TCP 这一层**：`nstat -az | grep -i -E 'retrans|timeout|listen'` 列出累计计数：`TcpRetransSegs`（重传的段数）、`TcpExtTCPTimeouts`（timeout retransmission 次数，每次都意味着至少 200 ms 的停顿）、`TcpExtListenOverflows`（监听 socket 的队列满了，新连接被丢）。
- **交换机这一层**：主机上看不到，要在交换机上看端口的丢包、ECN 标记和 PFC 暂停计数。主机上 TCP 重传在涨而网卡和 softirq 都没丢，问题就在网络里。
- **先清零再对比**：这些都是开机以来的累计值。排查时先记一次，跑一段负载再记一次，看差值。

## 十、本文小结

- **建立连接**
  - socket 是内核里的连接对象，fd 是进程里的编号；一条连接由 five-tuple 标识，`listen` 的 socket 只接新连接。
  - three-way handshake 建立连接；`Connection refused` 是对方端口没人听，`Connection timed out` 是包没到或没回来，默认约 131 秒才放弃。
  - TCPStore 从 `MASTER_ADDR:MASTER_PORT` 起步，交换 `ncclUniqueId`；NCCL 的 bootstrap 再由 root 把各 rank 连成一个环。NCCL 的 socket 连接失败会重试 34 次，约一分钟。
- **选路**
  - 前缀相同的地址在同一 subnet，直接经交换机互通；跨 subnet 经 gateway。
  - routing table 按 longest prefix match，决定出口网卡和源地址；`ip route get` 直接给出结果。
  - 同一 subnet 里用 ARP 找对方的 MAC 地址，结果在 neighbor table 里。
  - NCCL 没设 `NCCL_SOCKET_IFNAME` 时先挑 `ib*`，最后才是 `docker`、`lo`；多机任务应显式指定。
- **进内核**
  - `send` 返回只说明数据拷进了内核，要等对端 ACK 才算送到。
  - MTU 1500 时每段 1448 字节数据，1 MB 约 725 段；MTU 9000 时 118 段。
  - sequence number 加累计 ACK；三个重复 ACK 触发 fast retransmit，否则等 RTO，Linux 下最少 200 ms。
  - 在途数据受 receive window 和 congestion window 限制，要跑满链路需要 BDP 那么大的窗口；新连接和空闲后的连接都从 10 段起步。
- **出主机**
  - 每个包是一个 skb，经 qdisc 进按 CPU 选的发送队列。
  - 驱动写描述符、敲 doorbell，网卡 DMA 读数据发出，完成后释放。
  - TSO 让网卡切段，checksum 也由网卡算；它减少处理次数，不减少拷贝。
- **过网络**
  - 每帧固定开销 38 字节，MTU 1500 时 94.1% 是数据，100 Gb/s 上 TCP 上限约 11.8 GB/s 单向。
  - 交换机按 MAC 表或 routing table 转发；ECMP 按 five-tuple 哈希选上行，一条流只走一条路。
  - 多打一时出口排队，满了丢包；ECN 打标记让发送端降速，PFC 让上游暂停。
  - 空载时网络一跳约 1 µs，排队能多出几十到上百微秒。
- **到对端**
  - RSS 按四元组哈希分接收队列，一条连接只落在一个核上。
  - interrupt 后改为 NAPI polling，一次最多 64 个包；GRO 把小段拼成大段。
  - 数据挂进接收队列，唤醒 `recv`，第二次拷贝；ACK 带回 receive window。
- **代价与 RDMA**
  - TCP 同机房一个来回 20–50 µs，大头在两端主机；RDMA 单向 1–2 µs。
  - 每端 CPU 拷贝一次、内存被访问三次；一个核大约驱动 42 Gb/s。
  - RDMA 拿掉了 system call、内核协议栈、拷贝和 CPU 上的协议处理，没有拿掉网络里的排队和丢包。
- **出了问题**
  - 连不上：`ip route get`、`ping`、`ss -ltn`、`nc -zv`、`ping -M do -s 8972` 依次排查。
  - 连上了但慢：`ss -tinp` 看 `Send-Q`、`Recv-Q`、`rtt`、`cwnd`、`retrans`。
  - 丢包在网卡（`ip -s link`、`ethtool -S`）、softirq（`softnet_stat`）、TCP（`nstat`）、交换机四处各有计数，看差值。

## 十一、自测

1. rank 8 调用 `send(fd, buf, 1 MB)` 返回了 1048576。这时 rank 0 一定收到了这 1 MB 吗？什么时候才能确定对端收到了？

   <details markdown="1"><summary>答案</summary>

   不一定。返回值只说明 1 MB 都拷进了本机内核的 send buffer，可能还没上网线。对端的 TCP 回了确认到这些字节的 ACK，才说明对端内核收到了；对端应用读没读走，还要看它的 `recv`。

   </details>

2. 训练启动时 rank 8 连 `MASTER_ADDR:29500`，一种情况立刻报 `Connection refused`，另一种情况两分钟后报 `Connection timed out`。分别说明了什么？

   <details markdown="1"><summary>答案</summary>

   refused：包到了对方机器，对方内核回了 RST，说明网络是通的，只是 29500 上没有进程在 listen（rank 0 没起来、已退出，或端口不一致）。timed out：SYN 发出后没有任何回应，默认重试 6 次约 131 秒后放弃，说明包没到或回不来，先查地址、路由、防火墙。

   </details>

3. 一台机器上有 `lo`、`docker0`、`eno1`（管理网，1 Gb/s）、`ib0`～`ib7`（IPoIB）。没设 `NCCL_SOCKET_IFNAME` 时，NCCL 的 bootstrap 会挑哪类接口？什么情况下会挑到 `eno1`？

   <details markdown="1"><summary>答案</summary>

   先挑名字以 `ib` 开头、有 IP 地址的接口，也就是 `ib0`～`ib7`。如果 ib 接口都没配 IP 地址（又没设 `NCCL_COMM_ID`），就会挑除 docker、lo、virbr 以外的接口，这时会挑到 `eno1`。

   </details>

4. MTU 9000 时 MSS 是多少（不带 TCP 选项）？Linux 默认带时间戳时每段装多少字节数据？1 MB 要多少段？

   <details markdown="1"><summary>答案</summary>

   9000 − 20（IP 头）− 20（TCP 头）= 8960；带 12 字节时间戳选项时每段 8948 字节。1048576 ÷ 8948 ≈ 117.2，要 118 段。

   </details>

5. 一条 100 Gb/s 的链路、MTU 1500，TCP 能达到的数据速率上限是多少 GB/s（单向）？怎么算？

   <details markdown="1"><summary>答案</summary>

   约 11.8 GB/s 单向。每帧线上占 1538 字节（1500 + 前导码 8 + MAC 头 14 + 校验码 4 + 帧间隔 12），其中数据 1448 字节，占 94.1%；100 Gb/s = 12.5 GB/s，乘 94.1% 约 11.8 GB/s。

   </details>

6. 两台机器之间 RTT 是 40 µs，链路 100 Gb/s。要跑满链路，在途数据至少要多大？新连接的 congestion window 从多大开始？

   <details markdown="1"><summary>答案</summary>

   BDP = 12.5 GB/s × 40 µs = 500 KB。新连接的 congestion window 是 10 段，约 14.5 KB（10 × 1448），每个 RTT 约翻一倍，要五到六个来回才涨到 500 KB。

   </details>

7. 一条连接上最后一段丢了，后面再没有数据要发。发送端多久后重传？为什么不能 fast retransmit？

   <details markdown="1"><summary>答案</summary>

   要等 RTO 超时，Linux 下最少 200 ms。fast retransmit 靠三个重复 ACK 触发，而重复 ACK 要靠后面的段到达才会产生；最后一段丢了，后面没有段，接收端就不会发重复 ACK。

   </details>

8. NCCL 的 Socket 传输在一对 rank 之间开多条 TCP 连接，而不是一条。从本文讲的机制里找出两个理由。

   <details markdown="1"><summary>答案</summary>

   一是 RSS：一条连接的包总落在接收端同一个队列、同一个核上，单条连接受一个核的处理能力限制（约 42 Gb/s），多条连接才能用上多个核。二是 ECMP：交换机按 five-tuple 哈希选上行，一条连接只走一条路，多条连接才能分到多条上行上。

   </details>

9. 交换机一个 100 Gb/s 出口前排了 2 MB 的数据。一个新到的小包要排多久？如果缓冲区只剩 1 KB 而又来了一个 1500 字节的帧，会怎样？

   <details markdown="1"><summary>答案</summary>

   2 MB ÷ 12.5 GB/s ≈ 160 µs。缓冲区放不下时这个帧被丢弃（没开 PFC 时），由 TCP 重传补救；开了 ECN 的话在这之前队列超过阈值时就已经给包打标记，让发送端降速。

   </details>

10. 在接收端用 `ss -tinp` 看一条连接，`Recv-Q` 一直几 MB 不降，`retrans` 为 0。慢在哪？发送端会看到什么？

    <details markdown="1"><summary>答案</summary>

    慢在接收端应用：数据已经到了内核，应用没有及时 `recv` 走。接收队列满了以后 receive window 降到 0，发送端在 ACK 里看到窗口为 0 就停发，发送端的 `Send-Q` 也会很大，但没有重传。

    </details>

[^q0]: 不一定。`send` 是一次 system call，把数据从用户 buffer 拷进内核里这个 socket 的 send buffer 就返回，返回值是拷进去的字节数。之后由内核切段、交给网卡发出；对端回了覆盖这些字节的 ACK，才说明对端内核收到了，内核也到这时才把这份数据从发送队列里删掉。详见[第四章](#四进内核send-buffer-与-tcp-的可靠传输)。
[^q1]: 由 routing table 决定：内核拿目的地址按 longest prefix match 找到一行，那一行写着出口 network interface 和源地址，`ip route get <地址>` 直接给出结果。NCCL 的 bootstrap 和 Socket 传输要先挑一张网卡、把它的地址报给别的 rank；没设 `NCCL_SOCKET_IFNAME` 时按 `ib*`、与 `NCCL_COMM_ID` 同 subnet、非 docker/lo/virbr、docker、lo 的顺序挑，各机器网卡配置不一致或挑中了管理网口时，别的 rank 就连不到或很慢。详见[第三章](#三选路network-interfaceip-地址与-routing-table)。
[^q2]: 100 Gb/s 是 12.5 GB/s 单向；MTU 1500 时每帧线上 1538 字节只有 1448 字节是数据，上限约 11.8 GB/s 单向，MTU 9000 时约 12.4 GB/s。单条连接通常先受限于一个核（约 42 Gb/s）。丢一个包，有后续段时靠三个重复 ACK fast retransmit，多一个来回；没有后续段时要等 RTO，最少 200 ms；同时 congestion window 被砍，吞吐要一段时间才恢复。详见[第四章](#四进内核send-buffer-与-tcp-的可靠传输)和[第六章](#六过网络以太网帧交换机与排队)。
[^q3]: 发送端 CPU：system call、把数据拷进内核、TCP 协议处理（切段、sequence number、重传定时器）、写描述符敲 doorbell。接收端 CPU：处理 interrupt 和 NAPI polling、TCP 协议处理、唤醒应用线程、把数据拷给应用。RDMA 拿掉了 system call 和内核协议栈（应用在用户态直接写网卡队列、polling 完成）、两次拷贝（网卡直接读写注册过的应用 buffer）和 CPU 上的协议处理（网卡做分段、确认、重传）；网络里的排队和丢包没有拿掉。详见[第七章](#七到对端interruptnapi-与-recv)和[第八章](#八这条路的代价与-rdma-拿掉了哪几段)。
