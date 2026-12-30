---
layout: post
series: communication-and-interconnect
title: "通信与互联（00·二）：操作系统——一个 rank 从启动到退出"
subtitle: "The Operating System: Following a Rank from Launch to Exit"
tags: [Linux, OS, Memory, Concurrency, AI-Infra]
catalog: true
date: 2026-06-23
updated: 2026-12-29
---

[《机器：一台 GPU 服务器里的部件怎样协作》](/gpu-server-how-the-parts-work-together.html)讲的是硬件：设备怎样被找到、怎样用 DMA 读写内存、做完以后怎样通知 CPU。本系列后面的正文还默认读者熟悉另一层：操作系统。一块 buffer 为什么要先「注册」网卡才能读，为什么 Docker 里 `/dev/shm` 太小 [NCCL](# "tip: NVIDIA Collective Communications Library，NVIDIA 的集合通信库") 就退回慢路径，proxy 线程被别的进程抢走一个时间片为什么会让 all_reduce 抖一下，一个 rank 超时以后进程是怎么死的，两张卡之间靠一个 flag 同步为什么要写 fence。这些都是操作系统的事。本文把它们讲清楚。

> **一个 rank 是一个进程还是一个线程，里面跑着哪些线程，它是怎么启动、怎么死的？[^q0] 进程里的一个指针，是怎样变成内存条上的一个位置的，这个位置会不会变？[^q1] 网卡要读一块 buffer，为什么必须先把它锁住、注册？[^q2] 两个进程怎样共享同一块内存、同一个设备对象？[^q3] 一个线程在等另一个线程（或另一张卡）写一个值，有哪几种等法，为什么只写一个值也会出错？[^q4]**

GPU 的执行与显存（[CUDA](# "tip: NVIDIA 的 GPU 编程平台") stream、kernel、cuMem）在[《GPU：一个通信 kernel 从发起到完成》](/gpu-following-a-communication-kernel-from-launch-to-completion.html)，[TCP](# "tip: Transmission Control Protocol，传输控制协议：普通网络程序用的可靠传输") 的收发路径在[《网络：一条 TCP 消息从发出到收到》](/network-following-a-tcp-message-from-send-to-recv.html)。文中的命令在任何一台 Linux 服务器上都能执行；不展示命令输出，只说明每个字段的含义。

## 一、总览

本文跟着一个 rank 从启动到退出走一遍，按它经过的顺序讲操作系统。启动器把它建成一个进程，里面再起几个线程（第二章）；初始化时它分配内存，物理页要到第一次写才有（第三章）；给网卡和 GPU 用的那部分内存要钉住、注册（第四章）；和同机的其他 rank 共享内存和显存（第五章）。进入训练循环以后，线程在哪个核上、什么时候能跑由调度器决定（第六章），线程之间、CPU 与 GPU 之间靠锁、原子操作和内存序协作（第七章）。出了错，进程被信号结束（第八章）。这一生通常是在容器里过的，每一步都可能被容器挡住（第九章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一个 rank 从启动、拿内存、给设备和同机 rank 准备内存，到训练循环里的调度与协作，再到退出；整个过程在容器里
flowchart TB
  subgraph INIT["启动与初始化（第二到五章）"]
    direction TB
    A["<b>启动（第二章）</b><br/>• torchrun fork + exec，继承环境变量<br/>• 一个 rank 一个进程，里面有主线程、proxy、watchdog<br/>• 系统调用、/proc 与 ptrace"]
    B["<b>拿到内存（第三章）</b><br/>• 虚拟地址、页表与 TLB<br/>• 缺页与 first touch<br/>• 换出、迁移与大页"]
    C["<b>给设备用的内存（第四章）</b><br/>• pinned：钉住物理页<br/>• 注册与 memlock 上限<br/>• IOMMU、映射进进程的设备内存"]
    D["<b>和同机 rank 共享（第五章）</b><br/>• /dev/shm 与 mmap<br/>• 文件描述符<br/>• 经 Unix 域套接字传显存 fd"]
    A -->|"进程有了，开始分配内存"| B
    B -->|"设备不查进程的页表，物理页还会变"| C
    C -->|"同机的 rank 之间还要共享"| D
  end
  subgraph LOOP["训练循环（第六、七章）"]
    direction TB
    E["<b>训练循环：调度（第六章）</b><br/>• 时间片与抢占<br/>• 亲和与超线程<br/>• 自旋、让出、睡眠"]
    F["<b>训练循环：协作（第七章）</b><br/>• 锁、条件变量、死锁、GIL<br/>• 原子操作与内存序<br/>• 缓存一致性与伪共享"]
    E -->|"几个线程同时改一个值"| F
  end
  G["<b>结束（第八章）</b><br/>• 超时后 SIGABRT<br/>• OOM 的 SIGKILL、启动器的 SIGTERM<br/>• 退出码"]
  H["<b>放进容器（第九章）</b><br/>• namespace<br/>• 限额：cgroup、rlimit、/dev/shm 大小<br/>• 设备与权限"]
  D -->|"初始化完，进入训练循环"| E
  F -->|"出错或被杀"| G
  G -->|"回头看：上面每一步在容器里受的限制"| H
  classDef init fill:#e3f2fd,stroke:#1565c0;
  classDef loop fill:#fff8e1,stroke:#f9a825;
  classDef fin fill:#fdecea,stroke:#c62828;
  classDef box fill:#e8f5e9,stroke:#2e7d32;
  class A,B,C,D init;
  class E,F loop;
  class G fin;
  class H box;
```

**说明**：

- **启动**：一个 rank 是一个进程，由启动器 fork + exec 出来，继承环境变量；进程里有主线程、proxy 线程、watchdog 线程（[第二章](#二启动进程线程与环境变量)）。
- **拿到内存**：进程里的指针是虚拟地址，CPU 查本进程的页表把它翻成物理地址；物理页在第一次写时才分配，之后还可能被换出、被挪走（[第三章](#三拿到内存虚拟地址怎样变成物理地址)）。
- **给设备用的内存**：虚拟地址只在本进程里有意义，设备做 DMA 时不查进程的页表，所以给设备用的 buffer 要先钉住物理页、再把地址告诉设备，这件事受 memlock 上限约束（[第四章](#四给设备用的内存锁页注册与-iommu)）。
- **和同机 rank 共享**：每个进程一套地址空间，共享要靠映射同一个文件，或者把文件描述符传过去（[第五章](#五和同机-rank-共享共享内存与文件描述符)）。
- **训练循环里的调度**：线程被抢占、被调到别的核上，都会变成通信延迟的抖动（[第六章](#六训练循环线程在哪个核上什么时候跑)）。
- **训练循环里的协作**：线程之间、CPU 与 GPU 之间用锁、原子操作和内存序协作（[第七章](#七训练循环线程之间怎样协作)）。
- **结束**：超时、内存耗尽、别的 rank 先死，各自以不同的信号结束进程，留下不同的退出码（[第八章](#八结束超时信号与退出)）。
- **放进容器**：IPC（Inter-Process Communication，进程间通信）、共享内存大小、memlock、设备文件都可能被容器挡住（[第九章](#九放进容器隔离限额与权限)）。

| 章 | 一生中的阶段 | 内容 |
|---|---|---|
| 二 | 启动 | rank、进程与线程<br/>fork、exec 与环境变量<br/>系统调用<br/>/proc 与 ptrace |
| 三 | 拿到内存 | 虚拟地址与页表<br/>多级页表与 TLB<br/>缺页与 first touch<br/>换出与迁移<br/>大页 |
| 四 | 给设备用的内存 | pinned 内存<br/>注册与 memlock 上限<br/>IOMMU<br/>映射进进程的设备内存 |
| 五 | 和同机 rank 共享 | /dev/shm 与 mmap<br/>文件描述符<br/>跨进程传 fd |
| 六 | 训练循环：调度 | 时间片与抢占<br/>亲和与超线程<br/>等待的三种方式 |
| 七 | 训练循环：协作 | 锁与条件变量<br/>死锁<br/>GIL<br/>原子操作<br/>内存序<br/>缓存一致性与伪共享 |
| 八 | 结束 | 信号、几种死法与退出码 |
| 九 | 放进容器 | namespace<br/>限额<br/>设备与权限 |
| 十 | 本文小结 | — |
| 十一 | 自测 | 10 道题 |

Table: 本文的章节安排

```mermaid
%% 图：一个 rank 的一生：从启动到退出的每一步，括号里是本文讲它的章
sequenceDiagram
  participant L as torchrun
  participant P as rank 进程（主线程）
  participant X as proxy 线程
  participant K as 内核
  Note over L,K: 整个过程通常在容器里：每一步都受 namespace 与限额约束（第九章）
  L->>K: ① fork + exec，带上 RANK、NCCL_* 环境变量（第二章）
  K->>P: 新进程：地址空间、fd 表、继承的亲和与 rlimit（第二章）
  P->>K: ② NCCL 初始化：切亲和到 GPU 附近的核（第六章）
  P->>K: ③ 分配 buffer：第一次写时缺页，物理页落在本地 NUMA 节点（第三章）
  P->>K: ④ 在 /dev/shm 建共享内存文件、mmap（第五章）
  P->>X: ⑤ 建 proxy 线程，继承刚切的亲和（第二、六章）
  X->>K: ⑥ 注册 buffer：查 memlock、钉住页、写进网卡（第四章）
  X->>K: ⑦ 经 Unix 域套接字和同机 rank 互传显存 fd（第五章）
  P->>K: ⑧ 恢复原来的亲和（第六章）
  loop 每一步训练
    P->>P: ⑨ 发 NCCL kernel；proxy 线程自旋推进网卡，靠 flag 与内存序和 GPU 交接（第六、七章）
  end
  P->>P: ⑩ 某次集合通信超时，watchdog 写诊断文件后终止进程（第八章）
  P->>K: ⑪ std::abort → SIGABRT，进程结束，驱动回收资源（第八章）
  K-->>L: 子进程退出码 -6，torchrun 给其余 rank 发 SIGTERM（第八章）
```

| 步骤 | 本文哪一章 | 后面哪篇展开 |
|---|---|---|
| ① 启动、环境变量 | 第二章 | 《通信调优与排障（上）》 |
| ② ⑤ ⑧ 亲和与线程继承 | 第六章 | 《硬件互联》第九章、《NCCL 架构》 |
| ③ 缺页与 first touch | 第三章 | 《机器》第三章 |
| ④ 共享内存 | 第五、九章 | 《NCCL 架构》、《通信调优与排障（上）》 |
| ⑥ 注册与 memlock | 第四、九章 | 《RDMA 与 GPUDirect》第四章 |
| ⑦ 跨进程传显存 | 第五章 | 《NCCL 架构》、《推理侧的通信》 |
| ⑨ 自旋、不进内核、flag 与内存序 | 第二、六、七章 | 《NCCL 架构》、《推理侧的通信》、《MoE 的通信》 |
| ⑩ ⑪ 超时、信号与退出 | 第八章 | 《PyTorch 通信栈》 |

Table: 一个 rank 一生中的各步：本文哪一章讲、后面哪篇展开

## 二、启动：进程、线程与环境变量

### 1. rank、进程与线程

**进程**是资源的容器：一套地址空间（第三章）、一张 fd 表（第五章）、一组权限和限额。**线程**是执行的单位：每个线程有自己的寄存器和栈，同一进程里的线程共享地址空间和 fd 表。PyTorch 分布式训练里，**一个 rank 就是一个进程**，通常管一张 GPU；进程里有好几个线程：

![一台 8 卡机器上的进程与线程：torchrun 启动 8 个 rank 进程，每个进程里有主线程、NCCL 的 proxy 线程和 RAS 线程、PyTorch 的 watchdog 线程](/img/in-post/os-basics-rank-threads.svg)

**说明**：

- **主线程**：跑 Python 训练循环，调用 `dist.all_reduce`，把 NCCL kernel 发到 GPU 上。
- **NCCL 的 proxy 线程**：替 GPU 推进网卡，一直在轮询（[《NCCL 架构（下）》的「proxy：跨机时谁来操作网卡」一章](/nccl-architecture-execution-how-one-all-reduce-runs.html#七proxy跨机时谁来操作网卡)）；还有一个 proxy service 线程处理连接建立这类请求。
- **NCCL 的 RAS 线程**：每个进程一个，线程名 `NCCL RAS`，和其他 rank 的 RAS 线程互相连着，汇报各 communicator 的状态，`ncclras` 命令查的就是它（[《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html)）。
- **PyTorch 的 watchdog 线程**：每个进程组一个，每秒检查一次集合通信有没有超时（[《PyTorch 通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)）。
- **pid 与 tid**：进程号 pid，线程号 tid；主线程的 tid 等于 pid。NCCL 日志每行开头的 `hostname:pid:tid` 就是这两个号，靠 tid 能分出一行是主线程还是 proxy 线程打的。

```bash title='看一个 rank 进程里的线程'
ps -T -p <pid>                       # 每个线程一行：SPID 是 tid，CMD 是线程名
ls /proc/<pid>/task/                 # 每个线程一个目录
cat /proc/<pid>/task/<tid>/comm      # 线程名
```

### 2. 启动：fork、exec 与环境变量

一个 rank 是由启动器（[torchrun](# "tip: PyTorch 自带的分布式启动器")、[mpirun](# "tip: MPI 程序的启动器")、[srun](# "tip: Slurm 集群调度系统的启动命令")）建出来的。启动器自己是一个进程，它为每个 rank 做两件事：**fork**（复制出一个子进程，子进程继承父进程的 fd、环境变量等）和 **exec**（在子进程里换上 Python 解释器）。之后发生的事情依次是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 rank 从启动到读到 NCCL 环境变量：fork、exec、设环境变量、加载动态库、NCCL 初始化时读环境变量
flowchart TB
  L["<b>启动器（torchrun）</b><br/>• 为每个 rank 设环境变量：RANK、LOCAL_RANK、WORLD_SIZE、MASTER_ADDR"]
  F["<b>fork + exec</b><br/>• 子进程继承父进程的环境变量<br/>• 换上 python train.py"]
  D["<b>动态链接器加载共享库</b><br/>• import torch 时加载 libtorch、libcudart<br/>• libnccl 按 LD_LIBRARY_PATH 等路径找"]
  I["<b>NCCL 初始化</b><br/>• 第一次用到某个 NCCL_* 参数时读环境变量<br/>• 读一次就缓存，之后改环境变量不再生效"]
  L --> F
  F --> D
  D --> I
```

**说明**：

- **环境变量是继承的**：父进程的环境变量原样复制给子进程，所以在启动命令前 `export NCCL_DEBUG=INFO`，每个 rank 都能看到。mpirun 把变量带到别的机器要显式用 `-x`，这些在[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)里。
- **读取时机**：NCCL 在初始化时读参数并缓存，进程跑起来以后再改 `os.environ` 对已经初始化的 communicator 不起作用。要改，得在初始化之前改。
- **用的是哪个 libnccl**：PyTorch wheel 自带一个 libnccl，系统里可能还装着另一个。`ldd` 或 `/proc/<pid>/maps` 里能看到进程实际加载的是哪个文件，版本不对时先查这里。
- **`CUDA_VISIBLE_DEVICES`**：也是一个环境变量，CUDA 初始化时读，决定这个进程能看到哪几张 GPU、按什么顺序编号。

### 3. 系统调用：从用户态进内核

进程不能直接操作硬件，也不能改自己的页表。打开文件、发 TCP 数据、注册内存、分配共享内存，都要请内核代办，方式是**系统调用**：

![一次系统调用：用户态的线程执行 syscall 指令切到内核态，内核检查参数和权限、做事，再切回用户态；对比写映射进来的门铃页不进内核](/img/in-post/os-basics-syscall.svg)

**说明**：

- **两种态**：CPU 在用户态时不能执行特权指令、不能访问内核内存；`syscall` 指令让 CPU 切到内核态，跳到内核的入口，做完再切回来。
- **代价**：切换本身加上内核里的检查，一次空的系统调用大约百纳秒量级；真正的代价往往在后面：拷贝数据、可能让线程睡下去、再被调度回来（第六章）。
- **kernel bypass 绕开的就是它**：RDMA 和 CUDA 把门铃页 `mmap` 进进程，之后每次发送只是一条普通的写内存指令，不进内核。但建连接、注册内存、分配队列仍然是系统调用，所以这些操作慢，都放在初始化时做。
- **`strace -f -p <pid>`** 能列出一个进程正在做的系统调用，是看「它卡在内核里等什么」的直接办法。

### 4. /proc 与 ptrace：从外面看一个进程

一个 rank 卡住时，要从外面看它在干什么。Linux 把每个进程的状态做成 `/proc/<pid>/` 下的一组文件：

![/proc/&lt;pid&gt; 下的文件：status、maps、fd、limits、task/&lt;tid&gt;、stack，各自回答什么问题](/img/in-post/os-basics-proc.svg)

**说明**：

- **只读文件就能回答的**：内存占用和锁住的量（`status`），地址空间里映射了什么（`maps`），打开了哪些文件和设备（`fd/`），memlock、fd 数这些上限（`limits`），每个线程在哪个核上、处于什么状态（`task/<tid>/stat`）。
- **要看调用栈时**：[py-spy](# "tip: Python 程序的采样分析器，能不停进程打印每个线程的 Python 栈")、[gdb](# "tip: GNU 调试器，能附着到运行中的进程看 C/C++ 调用栈") 要「附着」到进程上读它的内存和寄存器，用的是 **ptrace** 系统调用。ptrace 受权限控制：一般只能附着自己的进程，`/proc/sys/kernel/yama/ptrace_scope` 可能进一步收紧；容器里还需要 `SYS_PTRACE` 权限（第九章）。py-spy 和 gdb 怎样看 hang 的栈，在[《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html)。
- **线程状态**：`R` 是在跑或在等核，`S` 是睡着等事件（可被信号打断），`D` 是在内核里等 I/O、不可打断。一个在自旋轮询的 proxy 线程总是 `R`，一个等锁的线程是 `S`。

## 三、拿到内存：虚拟地址怎样变成物理地址

### 1. 虚拟地址与页表

进程里的每个指针都是**虚拟地址**。CPU 执行一条读写指令时，由核里的 MMU（Memory Management Unit，内存管理单元）把虚拟地址翻成物理地址，再去访问内存条。翻译按**页**做：x86 服务器上一页是 4 KB，虚拟地址空间和物理内存都切成 4 KB 一块，每个进程有一张**页表**，记着「虚拟页 → 物理页」的对应关系。

![两个进程各有一张页表：同一个虚拟页在两个进程里指向不同的物理页；页表本身也放在物理内存里](/img/in-post/os-basics-vm-two-processes.svg)

**说明**：

- **每个进程一张页表**：rank 0 和 rank 1 都有一个地址 `0x7f00_0000_0000`，但它们查的是各自的页表，落到不同的物理页上。所以把一个指针的数值从一个进程传给另一个进程，对方拿到的只是一个数，指不到同一块内存（第五章讲怎样真正共享）。
- **页表自己也在内存里**：页表不是硬件里的一块存储，而是内核在物理内存里建的普通页（图中物理页 4 是 rank 0 的页表，物理页 7 是 rank 1 的）。MMU 翻译时要去内存里读它，下一节讲它的结构和缓存。
- **虚拟上连续，物理上分散**：一块 16 KB 的 buffer 在虚拟地址上连续，四页可能散落在物理内存各处。设备 DMA 时看到的就是这种分散的物理页，这也是[《机器》](/gpu-server-how-the-parts-work-together.html)里 scatter-gather 列表的由来。
- **没有对应的虚拟页**：页表里没有登记的虚拟页，访问它会触发**缺页**（第 3 节）；访问权限不对（比如写一个只读页），进程收到 `SIGSEGV`（第八章）。

```bash title='看一个进程的地址空间与内存占用'
cat /proc/<pid>/maps              # 每行一段虚拟地址：起止、权限、映射的是什么文件或设备
grep -E 'VmRSS|VmLck|VmPin' /proc/<pid>/status   # 实际占用的物理内存、被锁住和被钉住的量
```

### 2. 多级页表与 TLB

64 位地址空间太大，页表不可能是一张平铺的大数组。x86-64 把 48 位虚拟地址切成五段：前四段各 9 位，依次索引四级页表；最后 12 位是页内偏移。

![x86-64 的四级页表：CR3、MMU、TLB 在 CPU 核里，四级表各占内存里的一个 4 KB 页；TLB 不命中时 MMU 访问四次内存查表](/img/in-post/os-basics-page-walk.svg)

**说明**：

- **存在哪**：CR3 寄存器、MMU 和 TLB 在 CPU 核里；四级表都在内存条上，每张表正好是一个 4 KB 物理页（512 项 × 每项 8 字节）。换到另一个进程运行时，内核把 CR3 改成那个进程第一级表的物理地址，翻译就换成了它的页表。
- **一级一级查**：CR3 寄存器指向这个进程的第一级表。每级表有 512 项（9 位索引），每一项指向下一级表；第四级的表项（PTE，Page Table Entry）里才是物理页号，再拼上 12 位偏移，就是物理地址。
- **只建用到的部分**：没用到的地址段，上一级表项是空的，下面整棵子树都不存在。所以一个进程虽然有 128 TB 的用户地址空间（48 位地址的一半，另一半给内核），页表本身只占用到的那一点。
- **TLB**：查四次表就是四次内存访问，太慢。核里有一块小缓存 TLB（Translation Lookaside Buffer，地址翻译缓存），记着最近用过的「虚拟页 → 物理页」，一般几十到一两千项。命中时不出核就翻译完；不命中才由 MMU 去内存里走页表（核里还缓存了上几级表项，实际往往不用读满四次）。页表改了（比如物理页被挪走），内核要通知所有核把对应的 TLB 项作废。

更新的 CPU 还支持五级页表（57 位地址），原理相同。

网卡做 [RDMA](# "tip: Remote Direct Memory Access，远程直接内存访问：网卡直接读写另一台机器的内存") 时也要把进程的虚拟地址翻成物理地址，但它不查进程的页表，而是查一张自己的翻译表 MTT（Memory Translation Table）。两条路一一对应：

![CPU 与网卡各自翻译同一个虚拟地址：CPU 用核里的 TLB 和内存里本进程的页表；网卡用自己芯片上的 MTT 缓存和内存里驱动建的 MTT，MTT 只覆盖注册过的内存](/img/in-post/os-basics-cpu-vs-nic-translation.svg)

**说明**：

- **一一对应**：页表对应 MTT，TLB 对应网卡上的 MTT 缓存，「进程的地址空间」对应「注册过的一段内存」（MR，Memory Region）。网卡的发送描述符（[WQE](# "tip: Work Queue Element：RDMA 发送队列里的一项，即一条描述符")）里写的是虚拟地址加一把钥匙 lkey，网卡凭 lkey 找到这段内存的 MTT。
- **表都在主机内存里**：CPU 的页表由内核建在内存条上；MTT 也由网卡驱动建在主机内存里（Mellanox 网卡把这块叫 ICM，Interconnect Context Memory），网卡芯片上只缓存最近用过的那部分。缓存不命中时，网卡要经 PCIe 回主机内存读 MTT，这一趟比 CPU 的 TLB 不命中慢得多。
- **MTT 只覆盖注册过的内存**：没注册的地址，网卡查不到，这次访问直接报错。所以 RDMA 要先注册（第四章），注册时内核把每一页的物理地址写进 MTT。
- **IOMMU 开着时**：MTT 里记的是 IOVA 而不是物理地址，网卡发出的 DMA 再经 IOMMU 翻译一次（第四章第 3 节）。MTT 缓存的压力和注册的代价，在[《RDMA 与 GPUDirect》第四章](/rdma-and-gpudirect.html#四内存注册mr-与-mr-cache)。

### 3. 缺页：物理页什么时候才有

`malloc` 一块 1 GB 的内存，进程的内存占用并不会马上涨 1 GB。分配函数只是让内核在进程的地址空间里记下「这段虚拟地址归你」（一段 VMA，大块内存经 `mmap` 建），页表项还没有建，更不分配物理页。物理页是在某个线程第一次访问这一页时，由**缺页**处理补上的：

```mermaid
%% 图：第一次写一个还没有物理页的地址：MMU 报缺页，内核分配物理页、填页表，指令重新执行
sequenceDiagram
  participant T as 线程（某个核上）
  participant MMU as MMU
  participant K as 内核：缺页处理
  participant MEM as 物理内存
  T->>MMU: 写 buf[0]（虚拟地址）
  MMU->>MMU: 查 TLB、查页表：没有物理页
  MMU->>K: 触发缺页异常，线程暂停
  K->>MEM: 在当前核所在的 NUMA 节点分配一页，清零
  K->>MMU: 填页表项：这个虚拟页 → 这个物理页
  K-->>T: 返回，重新执行那条写指令
  T->>MMU: 写 buf[0]
  MMU->>MEM: 这次翻译成功，写进物理页
```

**说明**：

- **代价**：一次缺页要进内核、分配并清零一页，是微秒级。一块大 buffer 第一次写的时候，每 4 KB 都要来一次，这就是「第一次跑慢、之后快」的一个来源。
- **first touch**：物理页分配在**触发缺页的线程当时所在的 NUMA 节点**上。所以 buffer 落在哪个节点，取决于谁第一次写它；NCCL 为此在初始化时先把线程切到 GPU 附近的核再分配，见[《机器》第三章](/gpu-server-how-the-parts-work-together.html#三cpu内存与-numa)。
- **读也会触发**：第一次读一个从没写过的匿名页，内核把它映射到一个全零的共享页上；等第一次写时才真正分配。所以决定位置的是第一次写。

{% include anim.html name="os-following-a-rank-from-launch-to-exit-fault-steps" title="第一次写 buf[0]：TLB 不命中、走四级页表、缺页补页、重新执行的逐步演示（物理页号为示意）" %}

### 4. 换出与迁移：物理页会变

页表把虚拟页和物理页绑在一起，但这个绑定不是永久的。在进程不知情的情况下，内核会因为几种原因改掉它：

![物理页会变：内核把一页换出到磁盘，或者挪到另一个位置，再改页表；CPU 访问不受影响，但设备手里记着的还是旧物理地址](/img/in-post/os-basics-page-move.svg)

**说明**：

- **换出**（swap）：内存紧张时，内核把不常用的页写到磁盘上的交换区，页表项标记为「不在内存」，物理页拿去给别人用。进程下次访问时缺页，内核再把它读回来，放在一个新的物理页上。
- **迁移**：内核为了凑出连续的大块内存（内存规整），或者为了把页挪到访问它的核所在的 NUMA 节点（自动 NUMA 均衡），会把一页内容拷到另一个物理页，再改页表。
- **对 CPU 无感**：线程访问的还是同一个虚拟地址，查到的是新物理页，数据也还在。
- **对设备是灾难**：设备 DMA 用的是物理地址（或 IOMMU 地址），它手里记的是旧的那个。页一换出、一迁移，设备就会读到别人的数据，或者把数据写到别人的页上。所以给设备用的页必须**钉住**，不许换出、不许迁移，这是第四章的内容。

### 5. 大页

页越大，同样大小的 buffer 需要的页表项越少：

![4 KB 页与 2 MB 大页：同样 1 GB 的 buffer，页表项从 262144 个降到 512 个，查表少一级，TLB 一项覆盖的范围大 512 倍](/img/in-post/os-basics-huge-page.svg)

**说明**：

- **2 MB 大页**：第三级页表的表项直接指向一块 2 MB 的物理内存，少查一级。x86 还支持 1 GB 的页。
- **为什么和通信有关**：网卡注册一块内存时要把每一页的物理地址写进 MTT，页数除以 512，注册时间和网卡上地址翻译缓存的压力都跟着降（[《RDMA 与 GPUDirect》第四章](/rdma-and-gpudirect.html#四内存注册mr-与-mr-cache)）。
- **两种用法**：一是预留的大页（`hugetlbfs`，启动时或运行时从 `/proc/sys/vm/nr_hugepages` 预留）；二是透明大页（THP，Transparent Huge Pages），内核在合适时自动把对齐的 2 MB 区域换成大页，后台线程 `khugepaged` 还会把小页合并成大页，这本身也是一种迁移。

```bash title='看大页的配置与使用'
grep -i huge /proc/meminfo                          # 预留的大页数、空闲数、THP 占用
cat /sys/kernel/mm/transparent_hugepage/enabled     # always / madvise / never
```

## 四、给设备用的内存：锁页、注册与 IOMMU

### 1. pinned 内存：钉住物理页

**pinned 内存**（也叫锁页内存、page-locked memory）是内核承诺「这些虚拟页对应的物理页，在解除之前既不换出，也不迁移」的内存。有了这个承诺，设备才能拿着物理地址放心地 DMA。和它相对的是普通的 **pageable**（可换页）内存。

CUDA 的 `cudaMemcpy` 在两种内存上的走法不同：

![从 pageable 内存和从 pinned 内存拷到显存：前者要先由 CPU 拷进驱动的一块 pinned 中转 buffer，后者 GPU 的 copy engine 直接 DMA](/img/in-post/os-basics-pageable-vs-pinned.svg)

**说明**：

- **从 pageable 内存拷**：驱动不能让 GPU 直接 DMA 这些页，只好由 CPU 一块一块拷进自己事先准备好的 pinned 中转 buffer，GPU 再从中转 buffer DMA。多一次 CPU 拷贝，而且调用线程要等拷贝做完，异步拷贝也变成了同步。
- **从 pinned 内存拷**：GPU 的 copy engine 直接按物理地址 DMA，CPU 不搬数据，`cudaMemcpyAsync` 能真正异步、和计算重叠。
- **怎样得到 pinned 内存**：`cudaHostAlloc` / `cudaMallocHost` 直接分配一块 pinned 内存；`cudaHostRegister` 把一块已有的内存钉住；PyTorch 里是 `tensor.pin_memory()`、DataLoader 的 `pin_memory=True`。
- **代价**：钉住的内存不能被换出，用多了会挤压系统其余部分；钉住本身也要逐页处理，分配一大块 pinned 内存比 `malloc` 慢得多，所以都是初始化时分配好反复用。

内核里钉住一页的操作叫 `pin_user_pages`（较早的代码用 `get_user_pages`）：它对每一页先确保有物理页（必要时触发缺页），再给这一页加一个「被钉住」的计数，内核的换出和迁移代码看到这个计数就会跳过它。

### 2. 内存注册与 memlock 上限

RDMA 网卡要读写一块用户内存，比 GPU 拷贝更进一步：网卡自己要做虚拟地址到物理地址的翻译，所以内存要先**注册**（`ibv_reg_mr`）。注册做的事情和限制它的检查是这样的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：ibv_reg_mr 注册一块内存：进内核、查 memlock 上限、钉住每一页、把物理地址写进网卡的翻译表
flowchart TB
  A["<b>ibv_reg_mr(pd, addr, len, 权限)</b><br/>• 用户态的 verbs 库发起"]
  B["<b>系统调用进内核</b><br/>• 经 /dev/infiniband/uverbs0"]
  C["<b>检查 memlock 上限</b><br/>• 已锁住的量 + len 不能超过 RLIMIT_MEMLOCK<br/>• 有 CAP_IPC_LOCK 权限时不受这个限制"]
  X["<b>失败：返回 ENOMEM</b><br/>• 容器里最常见的注册失败原因"]
  D["<b>钉住每一页</b><br/>• pin_user_pages：补齐物理页、加钉住计数"]
  E["<b>把每页的物理地址（或 IOMMU 地址）写进 MTT</b><br/>• MTT 是网卡的翻译表：建在主机内存里，网卡上缓存一部分"]
  F["<b>返回 lkey、rkey</b><br/>• 本端、远端访问这块内存用的钥匙"]
  A --> B
  B --> C
  C -->|"超过上限"| X
  C -->|"没超过"| D
  D --> E
  E --> F
  classDef bad fill:#fbe9e7,stroke:#c0392b;
  class X bad;
```

**说明**：

- **memlock 上限**：`RLIMIT_MEMLOCK` 是每个进程能锁住多少内存的上限，用 `ulimit -l` 看（单位 KB）。很多发行版的默认值很小（常见 64 KB 或 8 MB），注册一块几 GB 的 buffer 就会失败。训练机上一般设成 `unlimited`。
- **`CAP_IPC_LOCK`**：一种进程权限（capability，第九章），有它就不受 memlock 上限约束。容器默认没有。
- **注册很慢**：要逐页钉住、逐页写进网卡，GB 级要上百毫秒，所以 NCCL 只在初始化时注册，并缓存注册结果（MR cache，MR 即 Memory Region，注册过的一段内存），细节在[《RDMA 与 GPUDirect》第四章](/rdma-and-gpudirect.html#四内存注册mr-与-mr-cache)。
- **显存也能注册**：显存不在 CPU 的页表里，网卡要通过 `nvidia_peermem` 或 [dma-buf](# "tip: Linux 内核里在驱动之间共享一块设备内存的机制，导出方给出一个 fd，导入方凭它访问") 拿到它的 BAR1 地址，见[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)第八章。

```bash title='看 memlock 上限与进程已锁住的内存'
ulimit -l                                  # 当前 shell 的上限，KB；unlimited 表示不限
grep 'Max locked memory' /proc/<pid>/limits
grep -E 'VmLck|VmPin' /proc/<pid>/status   # mlock 锁住的量、被设备钉住的量
```

### 3. IOMMU：设备也有一张页表

CPU 访问内存要经过 MMU 翻译；设备做 DMA 时，也可以经过一个翻译单元，叫 **IOMMU**（I/O Memory Management Unit，Intel 的叫 VT-d，AMD 的叫 AMD-Vi）。它在 CPU 一侧的 root complex 里，按发起 DMA 的设备查一张 **I/O 页表**：

![MMU 与 IOMMU：CPU 的访问按进程查页表，设备的 DMA 按设备查 I/O 页表；两张表都在主机内存里，TLB 和 IOTLB 各自缓存；I/O 页表里查不到，DMA 被丢弃](/img/in-post/os-basics-mmu-vs-iommu.svg)

**说明**：

- **按设备查表，不按进程**：设备 DMA 时用的地址叫 IOVA（I/O Virtual Address），IOMMU 把它翻成物理地址。I/O 页表是按设备（准确说是按 IOMMU group，一组彼此无法隔离的设备）建的，不是按进程：用同一张网卡的所有进程共用这张表，IOVA 由内核驱动统一分配。进程之间的隔离靠驱动只映射这个进程注册过的页，RDMA 还有 PD（Protection Domain）和 lkey / rkey 把关。
- **表和缓存在哪**：I/O 页表和 CPU 的页表一样，由内核建在主机内存里；IOMMU 里有一块缓存叫 IOTLB，记着最近的翻译。设备自己不存这张表。
- **查不到不会缺页**：表里没有的地址，这次 DMA 直接被丢弃，内核日志里记一条 [DMAR](# "tip: DMA Remapping，Intel 对 IOMMU 地址翻译的叫法") fault，设备那边看到的是一个错误（网卡的完成队列报错、GPU 报 Xid）。和 CPU 的缺页不同，这里没有「补上一页再重来」的机制，这也是给设备用的内存要先钉住、先映射好的原因。
- **例外**：有两种机制能让设备「缺页」。一种是 PASID / SVA（Shared Virtual Addressing），IOMMU 直接用某个进程的 CPU 页表，按进程区分，缺页时设备经 PCIe 的 PRI（Page Request Interface）请内核补页，主要用在 Intel DSA 这类加速器上。另一种是 mlx5 网卡的 ODP（On-Demand Paging），由网卡自己发现 MTT 缺项、找驱动补。本系列的 NCCL 路径两种都不用。
- **隔离**：一块设备只能访问驱动给它映射过的物理页，写错地址也写不到别人的内存。虚拟机直通设备也靠它。
- **对通信的影响**：设备之间直接 DMA 的 P2P 流量如果被强制送到 root complex 去查 IOMMU，就会变慢甚至不通。这和 [ACS](# "tip: Access Control Services：决定 PCIe switch 能不能直接转发设备之间的请求") 一起，在[《硬件互联》第六章](/hardware-interconnect-pcie-nvlink-and-topology.html#2-为什么跨-root-complex-的-p2p-可能不可用acs-与-iommu)展开。
- **关掉或直通**：`iommu=pt`（passthrough）让主机上的设备 IOVA 直接等于物理地址，省掉翻译，IOMMU 本身仍然开着，可以留给要直通进虚拟机的设备用。

实际部署时 IOMMU 的设置大致是这几种：

| 场景 | IOMMU 怎么设 | 原因 |
|---|---|---|
| 裸机训练 | BIOS 里关掉，或开着但设 `iommu=pt` | 不需要隔离，省掉翻译和 P2P 绕行 |
| 云上虚拟机 | 宿主机必须开 | GPU、网卡要经 VFIO 直通进虚拟机，靠 IOMMU 把设备的 DMA 限制在这台虚拟机的内存里 |
| 多租户、要防设备乱写 | 开，并用翻译模式 | 用隔离换性能 |

Table: 不同场景下 IOMMU 的常见设置

不管 IOMMU 开不开，给设备用的内存都要钉住。钉住解决的是「物理页会不会被换出、被挪走」，IOMMU 解决的是「设备能访问哪些物理页」，是两件事。IOMMU 关掉以后，设备直接拿物理地址访问，页一挪就写进别人的内存，钉住反而更必要。

```bash title='看 IOMMU 是否开着'
dmesg | grep -i -E 'DMAR|IOMMU' | head
cat /proc/cmdline                          # 内核启动参数里有没有 intel_iommu=on、iommu=pt
ls /sys/kernel/iommu_groups/ | wc -l       # IOMMU 分组数，0 表示没开
```

### 4. 映射进进程的设备内存

`mmap` 是把「某样东西」映射进进程地址空间的系统调用：可以是一个文件、一块共享内存，也可以是设备驱动提供的一段设备地址（比如网卡 BAR 里的门铃页）。映射完，进程用普通的读写指令访问它，不再经过系统调用。一个跑着 NCCL 的 rank，地址空间里大致有这些段：

![一个 rank 的虚拟地址空间（低地址在下）：代码、堆、mmap 区里的 pinned buffer、/dev/shm 映射、网卡门铃页、GPU BAR1 映射、线程栈，各自背后是什么](/img/in-post/os-basics-address-space.svg)

**说明**：

- **堆和 pinned buffer**：背后是内存条上的物理页，pinned 的那部分被钉住。
- **`/dev/shm` 映射**：背后是共享内存文件的页，同机的其他 rank 也映射了同一批页（第五章）。
- **门铃页**：背后是网卡 BAR 里的一页寄存器，由 RDMA 驱动在建队列时 `mmap` 给进程。往这里写一个值就是 MMIO，不进内核，这就是 kernel bypass（[《机器》第七章](/gpu-server-how-the-parts-work-together.html#七驱动sys-与-dev软件看到的机器)）。
- **GPU BAR1 映射**：[GDRCopy](# "tip: NVIDIA 的开源库：把 GPU 的 BAR1 映射进进程，CPU 直接读写显存") 把一段显存经 BAR1 映射进来，CPU 直接读写显存。这类设备内存通常映射成不可缓存或**写合并**（write-combining：几次小写在 CPU 里攒成一次大的 PCIe 写），读它很慢。
- **线程栈**：每个线程一段（第二章）。

`/proc/<pid>/maps` 里每一行就是一段：地址范围、权限、映射的文件或设备路径。

## 五、和同机 rank 共享：共享内存与文件描述符

### 1. 共享内存：/dev/shm 与 mmap

每个进程一套页表（第三章），默认谁也看不到谁的内存。要共享，就让两个进程的页表指向**同一批物理页**。Linux 上最常用的办法是 `/dev/shm`：它是一个挂在内存里的文件系统（tmpfs），里面的文件内容就放在物理内存里。一个进程在这里建一个文件，另一个进程打开同一个文件，两边都 `mmap` 它：

![两个 rank 映射同一个 /dev/shm 文件：两边的虚拟地址不同，背后是同一批物理页](/img/in-post/os-basics-shm.svg)

**说明**：

- **虚拟地址不同**：两个进程把同一个文件映射在各自地址空间的不同位置，所以共享区里不能存指针，只能存「相对共享区开头的偏移」。
- **NCCL 的用法**：同机两个 rank 之间走不了 P2P 时，[SHM transport](# "tip: NCCL 在同机 rank 之间经主机共享内存传数据的通道") 经 `/dev/shm` 里的共享 buffer 传数据；proxy 线程的操作池也放在 `/dev/shm/nccl-XXXXXX` 里。NCCL 用 `mkstemp` 在 `/dev/shm` 下建文件，`fallocate` 把它撑到需要的大小，再 `mmap`（[`src/misc/shmutils.cc`](https://github.com/NVIDIA/nccl/blob/v2.32.3-1/src/misc/shmutils.cc)）。
- **P2P 不一定是 NVLink**：NCCL 的 P2P 指一张 GPU 直接读写同机另一张 GPU 的显存。有 NVLink 就走 NVLink；没有的话，两张卡在同一个 PCIe switch 下时走 PCIe。路径要绕到 CPU 的 root complex（比如跨 CPU socket），或者容器里两个 rank 互相看不到，才退到 SHM。判定规则在[《NCCL 架构（上）》的「P2P 与 GDR 的判定」一节](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#4-p2p-与-gdr-的判定)。
- **大小受限**：`/dev/shm` 的容量是挂载时定的。Docker 默认只给 64 MB，NCCL 撑文件时就会失败，这是第九章容器限额里最常见的一条。
- **共享区里的锁**：放在共享内存里的锁和计数器，要声明成进程间共享的（`PTHREAD_PROCESS_SHARED`），或者干脆用原子操作（第七章）。

```bash title='看共享内存'
df -h /dev/shm                 # 容量与已用
ls -la /dev/shm/ | grep nccl   # NCCL 建的共享内存文件
```

### 2. 文件描述符：进程里的一张表

Linux 里打开的文件、套接字、设备、共享内存、管道，在进程看来都是一个小整数：**文件描述符**（fd，file descriptor）。它是进程内一张表的下标，表项指向内核里的一个对象：

![文件描述符：进程的 fd 表指向内核里的打开文件对象，对象再指向真正的东西（文件、套接字、设备、显存）；对象带引用计数](/img/in-post/os-basics-fd-table.svg)

**说明**：

- **三层**：进程的 fd 表（每个进程一张）→ 内核里的「打开的文件」对象（记着读写位置、打开方式，带引用计数）→ 真正的东西（磁盘文件、套接字、`/dev/infiniband/uverbs0` 这样的设备、一块 dma-buf 显存）。
- **0、1、2**：标准输入、标准输出、标准错误，进程一启动就有。
- **引用计数**：`close(fd)` 只是删掉表里的一项、把对象的计数减一；计数降到零，对象才真正释放。所以 RDMA 注册了一块 dma-buf 显存以后，即使进程 `close` 了那个 fd，网卡的注册还持有一份引用，显存不会被释放。
- **一个 fd 只在本进程有意义**：fd 5 在另一个进程里可能是别的东西，或者根本不存在。

```bash title='看一个进程打开了什么'
ls -l /proc/<pid>/fd/          # 每个 fd 指向什么：文件路径、socket:[编号]、/dev/... 、anon_inode:...
ulimit -n                      # 一个进程最多能开多少个 fd
```

### 3. 跨进程传 fd：Unix 域套接字

既然 fd 只在本进程有意义，把数字 5 发给另一个进程是没用的。要让另一个进程也拿到同一个内核对象，得请内核帮忙：在 **Unix 域套接字**（同一台机器上进程之间通信用的套接字，不走网络）上发送一条带 `SCM_RIGHTS` 附件的消息，内核会在接收进程的 fd 表里新建一项，指向同一个对象。

NCCL 在同机 rank 之间共享显存时就是这样做的。显存用 [cuMem](# "tip: CUDA 的虚拟内存管理接口：分配物理显存、映射到虚拟地址、导出成可共享的句柄，各是一步") 接口分配，可以导出成一个 fd；fd 经 Unix 域套接字传给对端，对端再把它导入成自己地址空间里的一段显存映射：

```mermaid
%% 图：NCCL 经 Unix 域套接字传显存的 fd：导出、发送、内核在对端新建 fd、对端导入并映射
sequenceDiagram
  participant A as rank 0（proxy 线程）
  participant K as 内核
  participant B as rank 1
  A->>A: cuMemExportToShareableHandle：把一块显存导出成 fd 12
  A->>K: sendmsg(UDS, SCM_RIGHTS, fd 12)
  K->>B: 在 rank 1 的 fd 表里新建 fd 7，指向同一个对象
  A->>A: close(fd 12)：对象还被 fd 7 引用着
  B->>B: cuMemImportFromShareableHandle(fd 7)
  B->>B: cuMemMap：映射到 rank 1 自己的虚拟地址上
```

**说明**：

- **编号不同、对象相同**：发送方是 fd 12，接收方拿到的是 fd 7，两个数没有关系，指向的是内核里同一个对象。
- **NCCL 的实现**：`src/proxy.cc` 里的 `proxyGetFd` 导出 fd，经 `src/os/linux_ipcsocket.cc` 的 Unix 域套接字发出，然后关掉自己那一份（[v2.32.3-1](https://github.com/NVIDIA/nccl/blob/v2.32.3-1/src/proxy.cc)）。NCCL 的套接字用的是 Linux 的「抽象命名空间」地址（不在文件系统里建文件），它按网络 namespace 隔离，第九章会再提到。
- **另一种句柄**：老的 `cudaIpcGetMemHandle` 导出的是一个 64 字节的不透明句柄，可以当普通数据随便传（PyTorch、[vLLM](# "tip: 开源的大模型推理引擎") 用 [Gloo](# "tip: PyTorch 自带的 CPU 通信后端，走 TCP") 或 TCP 把它发给别的进程），对方用 `cudaIpcOpenMemHandle` 打开。它在底层同样要求两个进程能看到彼此（同一个 IPC namespace，第九章）。
- **显存那一侧**：cuMem 的「先保留虚拟地址、再挂物理显存」的模型，在[《GPU：一个通信 kernel 从发起到完成》第五章](/gpu-following-a-communication-kernel-from-launch-to-completion.html#五访问别的卡把对方的显存映射进来)。

## 六、训练循环：线程在哪个核上、什么时候跑

### 1. 时间片与抢占

一台机器上能跑的线程往往比核多。内核的**调度器**决定每个核上此刻跑哪个线程（Linux 6.6 起是 [EEVDF](# "tip: Earliest Eligible Virtual Deadline First，按虚拟截止时间挑线程") 调度器，之前是 [CFS](# "tip: Completely Fair Scheduler，按各线程已用的 CPU 时间公平分配")）：一个线程跑一段时间（时间片，毫秒级），调度器就可能把它换下来，让别的线程上。这叫**抢占**。换线程要保存和恢复寄存器、可能还要换页表，叫**上下文切换**，直接开销是微秒级，之后缓存和 TLB 变冷还有间接开销。

对一个一直在轮询网卡的 proxy 线程来说，被抢占的后果很直接：

![proxy 线程被抢占：同一个核上来了另一个线程，proxy 线程被换下几毫秒，这期间网卡的完成没人处理，GPU 也在等](/img/in-post/os-basics-preempt.svg)

**说明**：

- **抢占的那几毫秒**：proxy 线程不在核上，网卡完成队列里的记录没人取，GPU 那边等着下一块数据的 kernel 也只能空转。对小消息，这一次停顿就是延迟里的一个尖峰；对大消息，停顿反复出现就是带宽掉一截。
- **谁来抢**：同一台机器上的数据加载 worker、日志进程、监控 agent，或者同一个进程里别的线程。线程数超过核数时尤其明显。
- **对策**：给通信线程留出专用的核（下一节的亲和），不让数据加载这类重活和它挤同一批核。

### 2. 亲和、绑核与超线程

**CPU 亲和**（affinity）是一个线程允许在哪些核上跑的集合，用一个位图（cpumask）表示，每一位对应一个逻辑核。调度器只会把线程放在这些核上：

![CPU 亲和：两颗 CPU、每个物理核两个超线程；cpumask 的每一位对应一个逻辑核，taskset、numactl、容器的 cpuset 都是在设这张位图](/img/in-post/os-basics-cpuset.svg)

**说明**：

- **逻辑核与超线程**：开了超线程（SMT，Simultaneous Multithreading，同时多线程）时，一个物理核对外是两个逻辑核，它们共用执行单元和缓存。`lscpu` 里的 CPU 编号都是逻辑核；`/sys/devices/system/cpu/cpu0/topology/thread_siblings_list` 列出和 0 号共用一个物理核的是谁。两个忙线程放在一对超线程上，各自只能拿到大约一半的算力。
- **设亲和的几种方式**：命令行用 `taskset -c 0-31 <命令>`；按 NUMA 节点绑用 `numactl --cpunodebind=0 --membind=0 <命令>`（同时把内存分配限制在节点 0）；程序里用 `sched_setaffinity`；容器的 cpuset（第九章）是外面再套一层。
- **继承**：新建的线程继承创建它的线程的亲和，子进程也继承父进程的。所以 NCCL 在初始化时临时切换亲和，这期间建出来的线程（比如 proxy 线程）就落在 GPU 附近的核上（[《机器》第三章](/gpu-server-how-the-parts-work-together.html#三cpu内存与-numa)）。
- **NCCL 怎样读亲和**：NCCL 取进程当前亲和与 GPU 所在节点的核的交集，细节在[《硬件互联》第九章](/hardware-interconnect-pcie-nvlink-and-topology.html#九numa-与亲和)。

```bash title='看和设 CPU 亲和'
taskset -cp <pid>                      # 进程当前允许的核
grep Cpus_allowed_list /proc/<pid>/status
lscpu -e                               # 每个逻辑核属于哪个物理核、哪个 NUMA 节点
```

### 3. 等待的三种方式：自旋、让出、睡眠

一个线程要等一件事（网卡写完一条完成记录、GPU 写了一个 flag、另一个线程放了一个任务），有三种等法：

![等待的三种方式：自旋一直占着核，事件一来马上看到；让出把核短暂让给别人；睡眠不占核，但事件来了要等内核唤醒和调度](/img/in-post/os-basics-wait-modes.svg)

**说明**：

- **自旋**（busy polling）：循环读那个值，直到它变。延迟最低（亚微秒），代价是这个核一直 100% 忙。反复调 RDMA 的 `ibv_poll_cq`、GPU kernel 等 flag 都是自旋。
- **让出**（`sched_yield`）：每次没等到就让调度器看看有没有别人要跑，有就让一下。核没有完全浪费，但被让出去以后什么时候轮回来，取决于别人跑多久。NCCL proxy 线程的主循环是这一种：一轮下来没有新请求、也没有进展，就 `yield` 一次再查。核上没有别的线程时它马上又被选中，`top` 里看到的仍然是 100%。
- **睡眠**：把线程挂起，由内核在事件发生时唤醒（锁、条件变量、[`epoll_wait`](# "tip: Linux 上同时等很多个 fd 的系统调用，任何一个可读可写就返回")、阻塞的 `read`、RDMA 的 `ibv_get_cq_event`）。不占核，但唤醒加调度要几微秒到几十微秒，系统忙时更久。
- **通信库怎么选**：数据面在乎每一步的固定延迟（代价模型里的 α），几乎都选不睡眠的办法（自旋，或者没进展时让出一次），并给它一个专用的核；控制面（建连接、等超时）用睡眠。

## 七、训练循环：线程之间怎样协作

### 1. 锁与条件变量

几个线程改同一个数据结构，要保证同一时刻只有一个在改，用**互斥锁**（mutex）；一个线程要等另一个线程放进一样东西，用**条件变量**（condition variable）：等的一方在锁下检查条件，不满足就睡下，放的一方改完数据后唤醒它。

```mermaid
%% 图：生产者与消费者：消费者在锁下检查队列，空就在条件变量上睡下；生产者放入任务后唤醒它
sequenceDiagram
  participant C as 消费者线程
  participant M as 锁与条件变量
  participant P as 生产者线程
  C->>M: lock
  C->>C: 队列是空的
  C->>M: wait：放开锁并睡下
  P->>M: lock
  P->>P: 往队列放一个任务
  P->>M: notify，unlock
  M-->>C: 被唤醒，重新拿到锁
  C->>C: 再检查一次：队列不空，取出任务
  C->>M: unlock
```

**说明**：

- **为什么醒来要再检查一次**：可能有别的消费者先拿走了任务，也可能是没有原因的「假唤醒」，所以等待总是写成「while 条件不满足：wait」。
- **Linux 上的实现**：pthread 的锁和条件变量都建立在 **futex**（fast userspace mutex）上：没有竞争时只是一次原子操作，不进内核；真要等时才用 `futex` 系统调用睡下。所以「锁很慢」指的是有竞争、要睡眠的情况。
- **在本系列里**：PyTorch 的 watchdog 线程和主线程之间、Gloo 的线程池、NCCL 的 MR cache 都用锁；NCCL proxy 线程的数据通路不用锁，而用下面的原子操作和环形队列。

### 2. 死锁

两个（或几个）参与者互相等对方先动，谁也动不了，就是**死锁**。分布式训练里的死锁有两种形态，一种在进程内，一种跨 rank：

![两种死锁：进程内两个线程按相反顺序拿两把锁；跨 rank 时 rank 0 和 rank 1 都先阻塞接收、后发送，互相等](/img/in-post/os-basics-deadlock.svg)

**说明**：

- **进程内**：线程 1 拿着锁 A 等锁 B，线程 2 拿着锁 B 等锁 A。常见的版本是 Python 的 GIL（下一节）和某个 C++ 库里的锁：一个线程拿着 GIL 去等那把锁，另一个线程拿着那把锁、回调 Python 时要拿 GIL。
- **跨 rank**：两个 rank 都先调用阻塞的 `recv` 等对方，再 `send`，谁也走不到 `send`；集合通信里各 rank 调用顺序不一致（rank 0 先 all_reduce A 再 B，rank 1 反过来），也是同一种「等待成环」。NCCL 的 group 语义怎样避免 send/recv 配对出错，在[《NCCL 架构（下）》的「send 和 recv 要放进同一个 group」一节](/nccl-architecture-execution-how-one-all-reduce-runs.html#3-send-和-recv-要放进同一个-group)。
- **看出来**：只在进程内互相等锁时，CPU 占用往往是 0（线程都睡着）；跨 rank 互相等通信时，GPU 上的通信 kernel 在自旋，`nvidia-smi` 的 GPU-Util 可以一直是 100%。两种都用 py-spy 或 gdb 看每个线程的栈，能看到它们各自停在哪个锁或哪个通信调用上。

### 3. GIL：Python 里同一时刻只有一个线程在跑字节码

CPython 有一把全局解释器锁 **GIL**（Global Interpreter Lock）：一个进程里同一时刻只有拿着 GIL 的线程能执行 Python 字节码。

![GIL：三个 Python 线程轮流拿 GIL；调用 C 扩展的长操作时释放 GIL，别的线程才能并行](/img/in-post/os-basics-gil.svg)

**说明**：

- **轮流**：拿着 GIL 的线程跑一段（默认 5 ms，`sys.getswitchinterval()`）或者遇到阻塞操作，就把 GIL 交出去。所以纯 Python 的多线程不会让计算变快。
- **C 扩展可以释放**：PyTorch 的算子、NCCL 调用这类 C++ 代码在长时间运行前会释放 GIL，别的线程才能同时跑。
- **和 hang 的关系**：如果主线程拿着 GIL 卡在某个 C++ 调用里不放，PyTorch 后台需要 GIL 的那部分（比如要打印 Python 栈）就跟着卡住。py-spy 的 `--native` 能同时看到 Python 栈和 C++ 栈，排查这类问题。
- Python 3.13 起有一个可选的「无 GIL」构建，本系列用到的框架默认都运行在有 GIL 的解释器上。

### 4. 原子操作

「把一个计数器加一」在 CPU 上是三步：读、加、写回。两个线程同时做，就可能丢掉一次：

![丢失更新：两个线程同时读到 5，各自加一写回 6，少加了一次；原子加把读改写做成不可分的一步，结果是 7](/img/in-post/os-basics-atomic.svg)

**说明**：

- **原子操作**：硬件保证读、改、写之间不会插进别的核对同一地址的访问。常见的有原子加（`fetch_add`）、交换、比较并交换（CAS，compare-and-swap：值等于预期才写入，否则失败重来）。x86 上是带 `lock` 前缀的指令；GPU 上有 `atomicAdd`、`atomicCAS`。
- **在本系列里**：NCCL proxy 线程和 GPU 之间的 head / tail 计数、[DeepEP](# "tip: DeepSeek 开源的 MoE 专家并行通信库") 里多个 [warp](# "tip: GPU 上一起执行的 32 个线程")抢占 [WQE](# "tip: Work Queue Element：RDMA 发送队列里的一项，即一条描述符") 槽位、vLLM custom all-reduce 的 flag，都靠原子操作或「单写者 + 原子读写」。
- **原子不等于有序**：原子操作只保证这一个值不被撕裂、不丢更新，不保证它和**别的**内存写入之间的先后。这是下一节的内容。

### 5. 内存序：写的顺序，别人看到的不一定一样

最常见的跨线程（或跨设备）协作是「先写数据，再写一个 flag；对方看到 flag 就去读数据」。问题在于：CPU 和编译器为了快，可以重新排列彼此无关的读写；对方可能先看到 flag，再看到数据，读到的就是旧数据。

![flag 与数据：生产者先写数据再写 flag，没有顺序保证时消费者可能看到 flag 却读到旧数据；用 release 写 flag、acquire 读 flag，数据一定先可见](/img/in-post/os-basics-memory-order.svg)

**说明**：

- **谁会重排**：编译器可能把两条写调换顺序；CPU 有写缓冲，一条写可能晚一点才对别的核可见；GPU 和 ARM 的内存模型比 x86 更宽松。只要两条访问在本线程看来互不依赖，就可能被重排。
- **release / acquire**：生产者用 **release** 语义写 flag，保证它之前的所有写入在 flag 之前对别人可见；消费者用 **acquire** 语义读 flag，保证读到 flag 之后的读不会被提前。两者配对，数据就一定是新的。C++ 里是 `std::atomic` 的 `memory_order_release` / `memory_order_acquire`，Java 里 `volatile` 的写和读就有这个语义。
- **fence**：一条单独的屏障指令，不附着在某个变量上，效果是「屏障前的访问不会和屏障后的访问交换顺序」。GPU 上的 `__threadfence_system()`、CPU 上的 `std::atomic_thread_fence` 都是。
- **在本系列里**：NCCL 的 [LL](# "tip: Low Latency，NCCL 给小消息用的协议") 协议把 8 字节数据拆成两个 4 字节，各配一个 4 字节 flag，凑成 16 字节用一条写指令写下，读方看到两个 flag 都对上，数据也就一定到了，避免这个问题；Simple 协议用 fence 加 flag；vLLM custom all-reduce 的 barrier、DeepEP 的 head / tail 也都是这套写法。跨 PCIe 时还有一层：网卡写进显存的数据，GPU 不一定马上看到，所以在 A100 及更早的 GPU 上，GPUDirect RDMA 接收完要再读一次做 flush，H100 起一般不需要（[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)）。

### 6. 缓存一致性与伪共享

每个核有自己的缓存，以**缓存行**为单位（x86 是 64 字节，GPU 常按 128 字节处理）。多个核缓存了同一行时，硬件的**缓存一致性**协议保证它们看到一致的值：一个核要写这一行，先让其他核的副本作废，别的核下次读时再从写的那个核那里取新值。这件事对正确性透明，对性能不透明：

![伪共享：两个核各自只改自己的计数器，但两个计数器在同一个 64 字节缓存行里，这一行在两个核之间来回作废；把它们对齐到不同的行就互不干扰](/img/in-post/os-basics-false-sharing.svg)

**说明**：

- **伪共享**（false sharing）：两个核改的是不同的变量，但变量在同一个缓存行里，硬件按行管理，这一行就在两个核之间反复作废、搬运。代码看起来没有共享，性能却像在抢同一个锁。
- **对策**：把被不同线程频繁写的变量对齐到不同的缓存行，C++ 里用 `alignas(64)`（GPU 上的共享结构常用 `alignas(128)`），或者在中间填充。vLLM custom all-reduce 的 `Signal` 结构按 128 字节对齐，就是这个原因。
- **轮询为什么不贵**：第六章说自旋的线程一直在读完成队列，这次读命中的是自己缓存里的那一行，不占内存带宽；网卡一写，这一行作废，下一次读才去取新值。

## 八、结束：超时、信号与退出

一个 rank 很少是自己正常退出的，多数是被**信号**结束的。信号是内核（或另一个进程）通知一个进程「发生了某件事」的机制，每种信号有默认动作，大部分是让进程结束。分布式训练里，一个 rank 死掉通常是下面几种之一：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 rank 的几种死法：各自是谁发的什么信号，进程能不能拦住，留下什么痕迹
flowchart TB
  W["<b>watchdog 发现超时</b><br/>• 先写 Flight Recorder 文件，等 15 秒<br/>• 再直接调 abort()"]
  T["<b>没人接住的 C++ 异常</b><br/>• std::terminate → std::abort()"]
  AB["<b>SIGABRT</b><br/>• 进程结束，可以留下 core dump<br/>• C++ 异常那条路在日志里有 terminate called…"]
  O["<b>内存耗尽</b><br/>• 内核的 OOM killer 选中这个进程"]
  K["<b>SIGKILL</b><br/>• 进程拦不住，立刻结束，不跑任何清理代码<br/>• dmesg 里有 Killed process &lt;pid&gt;"]
  R["<b>别的 rank 先死了</b><br/>• torchrun 先给其余 rank 发 SIGTERM"]
  TE["<b>SIGTERM</b><br/>• 进程可以拦住、做清理后退出<br/>• 宽限期过了还不退，启动器再发 SIGKILL"]
  SV["<b>访问非法地址</b><br/>• 页表里没有，或权限不对"]
  SG["<b>SIGSEGV</b><br/>• Segmentation fault，可以留下 core dump"]
  W --> AB
  T --> AB
  O --> K
  R --> TE
  TE -->|"不退"| K
  SV --> SG
  classDef sig fill:#fbe9e7,stroke:#c0392b;
  class AB,K,TE,SG sig;
```

**说明**：

- **OOM killer**：OOM 是 Out Of Memory。内存耗尽时内核挑一个进程杀掉腾出内存，挑的主要依据是占用多少。
- **能不能拦**：SIGTERM、SIGINT（Ctrl-C）可以被进程捕获，用来做清理；SIGKILL 和 SIGSTOP 不能被捕获，进程没有机会做任何事。
- **watchdog 的默认做法**：PyTorch 默认不调用 `ncclCommAbort`（它自己也可能卡住），写完诊断文件就直接 `abort()`，由驱动回收 GPU 和网卡资源；用 torchrun 启动时，会先中止 communicator 再 `abort()`。几种模式见[《PyTorch 通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)。
- **退出码**：被信号杀死的进程，shell 里的退出码是 128 加信号编号：134 是 SIGABRT（6），137 是 SIGKILL（9），139 是 SIGSEGV（11），143 是 SIGTERM（15）。torchrun 的报错里看到 `exitcode: -9` 就是被 SIGKILL 杀死。
- **自定义用途**：信号也能被程序拿来做别的事，比如 NCCL 的 `NCCL_PROXY_DUMP_SIGNAL` 指定一个信号，收到时把 proxy 线程的状态打出来。

```bash title='确认一个 rank 是怎么死的'
dmesg -T | grep -i -E 'killed process|out of memory'   # 被 OOM killer 杀的记录
cat /proc/sys/kernel/core_pattern                      # core dump 写到哪里
ulimit -c                                              # core 文件大小上限，0 表示不写
```

## 九、放进容器：隔离、限额与权限

### 1. namespace：看到的是一个子集

容器不是虚拟机（虚拟机有自己的内核），容器里的进程就是主机上的普通进程，只是内核给它套了几层 **namespace**，让它看到的系统是一个子集：

![namespace：同一个内核上，两个容器各有自己的 PID、网络、IPC、挂载 namespace；--ipc=host 让容器和主机共用 IPC namespace](/img/in-post/os-basics-namespaces.svg)

**说明**：

- **PID namespace**：容器里看到的 pid 从 1 开始，主机上看是另一个号。容器里 `ps` 看不到主机的进程。
- **mount namespace**：容器有自己的文件系统视图，包括自己的一份 `/dev/shm`（默认 64 MB 的 tmpfs）。
- **IPC namespace**：System V 共享内存、POSIX 消息队列按它隔离。两个 rank 在不同的 IPC namespace 里时，CUDA IPC 和一部分同机共享会判断失败，回退到更慢的路径。`docker run --ipc=host` 让容器用主机的 IPC namespace（也就用主机的 `/dev/shm`）。
- **network namespace**：容器有自己的 network interface（网络接口）、IP 和端口。这里隔离的是 network interface 那一层（`/sys/class/net` 下的 `ens1f0` 之类，[《机器》第七章](/gpu-server-how-the-parts-work-together.html#七驱动sys-与-dev软件看到的机器)），一个网络接口同一时刻只属于一个 network namespace；RDMA 设备（`mlx5_0`）默认在所有 namespace 里都看得见，容器里能不能用，看 `/dev/infiniband` 有没有交给它（第 3 节）。NCCL 用的抽象命名空间 Unix 域套接字（第五章）也按它隔离，所以同机的两个 rank 要在同一个网络 namespace 里才能互传 fd。
- **同一个 Pod 里的容器**：Kubernetes 让同一个 Pod 的容器共享网络和 IPC namespace，所以一个 Pod 多个 rank 时这些问题少一些。

### 2. 限额：cgroup、rlimit 与 tmpfs 大小

容器能用多少资源，由三种不同的机制分别管着。排查时先分清是哪一种在起作用：

![容器的三类限额：cgroup 管 CPU、内存、cpuset、进程数；rlimit 管 memlock、fd 数、core 大小；/dev/shm 的大小是 tmpfs 的挂载参数](/img/in-post/os-basics-limits.svg)

**说明**：

- **cgroup**（control group）：按一组进程算总账。内存上限（超了就被 OOM killer 杀，退出码 137）、CPU 配额（超了就被限流，线程被迫停下，和被抢占的效果一样）、cpuset（只能在哪些核上跑，NCCL 读到的亲和就是它）、最多多少个进程。
- **rlimit**：按每个进程算。`memlock`（能钉住多少内存，第四章）、`nofile`（能开多少个 fd）、`core`（core dump 多大）。Docker 用 `--ulimit memlock=-1` 放开 memlock。
- **`/dev/shm` 大小**：既不是 cgroup 也不是 rlimit，是 tmpfs 挂载时的参数。Docker 用 `--shm-size` 调，Kubernetes 一般挂一个 `medium: Memory` 的 emptyDir 到 `/dev/shm`。
- **CPU 配额与轮询的冲突**：proxy 线程一直在自旋，会很快用完 cgroup 给的 CPU 配额，然后被限流停一段时间。这种停顿在通信上看起来和被抢占一样。

### 3. 设备与权限：容器里能碰什么

容器默认看不到主机的设备，也没有大部分特权。一个 rank 在容器里从启动到跑通，依次要过这几道关：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：容器里一个 rank 要过的几道关：设备文件、memlock、共享内存与 namespace、调试权限，每道关过不去是什么症状
flowchart TB
  G["<b>① 看得到 GPU</b><br/>• /dev/nvidia* 设备文件"]
  I["<b>② 看得到 RDMA 网卡</b><br/>• /dev/infiniband/* 设备文件"]
  R["<b>③ 能注册内存</b><br/>• memlock 上限放开，或有 CAP_IPC_LOCK"]
  S["<b>④ 同机 rank 能共享</b><br/>• /dev/shm 够大<br/>• 在同一个 IPC、网络 namespace"]
  D["<b>⑤ 出了问题能看栈</b><br/>• CAP_SYS_PTRACE"]
  GX["<b>CUDA 报找不到设备</b>"]
  IX["<b>NCCL 找不到 IB 设备</b><br/>• 回退到 Socket，带宽掉一个量级"]
  RX["<b>ibv_reg_mr 返回 ENOMEM</b>"]
  SX["<b>fallocate 失败、Bus error</b><br/>• 或 P2P 检测失败，走更慢的路径"]
  DX["<b>py-spy、gdb：Operation not permitted</b>"]
  G --> I
  I --> R
  R --> S
  S --> D
  G -.->|"过不去"| GX
  I -.->|"过不去"| IX
  R -.->|"过不去"| RX
  S -.->|"过不去"| SX
  D -.->|"过不去"| DX
  classDef bad fill:#fbe9e7,stroke:#c0392b;
  class GX,IX,RX,SX,DX bad;
```

| 需要什么 | 为什么 | Docker 的写法 | 缺了的症状 |
|---|---|---|---|
| GPU 设备文件 `/dev/nvidia*` | CUDA 驱动经它们和 GPU 打交道 | `--gpus all`（NVIDIA Container Toolkit 注入） | 看不到 GPU |
| RDMA 设备文件 `/dev/infiniband/*` | verbs 库经 `uverbs` 设备下命令（[《机器》第七章](/gpu-server-how-the-parts-work-together.html#七驱动sys-与-dev软件看到的机器)） | `--device /dev/infiniband` | NCCL 找不到 InfiniBand 设备，回退到 Socket |
| memlock 不限 | 注册内存要钉住页 | `--ulimit memlock=-1` | `ibv_reg_mr` 返回 ENOMEM（内存不足的错误码） |
| `CAP_IPC_LOCK` | 同上，另一种放开方式 | `--cap-add IPC_LOCK` | 同上 |
| 足够大的 `/dev/shm` | SHM transport 与 proxy 操作池 | `--shm-size=16g` 或 `--ipc=host` | NCCL 报 `fallocate` / `Bus error`，或回退 |
| 共用 IPC namespace | 同机 rank 之间 CUDA IPC | `--ipc=host`（或同一个 Pod） | P2P 检测失败，走更慢的路径 |
| `CAP_SYS_PTRACE` | py-spy、gdb 附着进程 | `--cap-add SYS_PTRACE` | `Operation not permitted` |

Table: 容器跑 GPU + RDMA 训练要放开的设备与权限

**说明**：`--privileged` 一次放开所有设备和权限，排查时可以先用它确认是不是权限问题，生产环境再按上表逐项放开。**capability** 是把 root 的特权拆成的几十项细粒度权限，`CAP_IPC_LOCK`、`CAP_SYS_PTRACE` 都是其中之一。

## 十、本文小结

- **启动**
  - 一个 rank 一个进程；里面有主线程、proxy 线程、RAS 线程、watchdog 线程。
  - 启动器 fork + exec，环境变量继承；NCCL 初始化时读参数并缓存。
  - 系统调用要切进内核，kernel bypass 绕开的就是它；`/proc/<pid>/` 和 ptrace 是从外面看进程的两条路。
- **拿到内存**
  - 指针是虚拟地址，CPU 查本进程的页表（四级，存在内存里；TLB 在核里缓存翻译）翻成物理地址。
  - 物理页在第一次写时由缺页分配，落在当时那个核的 NUMA 节点；之后可能被换出或迁移。
  - 大页让页表项和翻译开销降到 1/512。
- **给设备用的内存**
  - 设备不查进程的页表，只认物理地址（或 IOMMU 地址），所以要钉住物理页：pinned 内存、`pin_user_pages`。IOMMU 开不开都要钉。
  - RDMA 注册把每页地址写进网卡的 MTT，受 memlock 上限约束，很慢，只在初始化时做。
  - IOMMU 按设备查 I/O 页表，查不到就丢弃这次 DMA，不会缺页；门铃页、GPU BAR1 都能 `mmap` 进进程，用普通读写访问。
- **和同机 rank 共享**
  - 共享内存是两个进程映射同一批物理页，`/dev/shm` 是最常用的载体，里面只能存偏移。
  - fd 是进程内的下标，跨进程要经 Unix 域套接字的 `SCM_RIGHTS` 由内核转交；NCCL 用它传 cuMem 显存。
- **训练循环**
  - 抢占和 CPU 配额限流都会让 proxy 线程停下，变成延迟尖峰；用亲和给它专用的核。
  - 等待有自旋、让出、睡眠三种，数据面用自旋。
  - 锁与条件变量建立在 futex 上；原子操作防丢更新；release / acquire 或 fence 保证「先写数据再写 flag」的顺序；同一缓存行上的不同变量会伪共享。
- **结束**
  - watchdog 超时多以 SIGABRT 结束，OOM 是 SIGKILL，别的 rank 先死时启动器发 SIGTERM；退出码是 128 加信号编号。
- **容器**
  - namespace 决定看到什么：IPC、网络 namespace 不同，同机共享就会失败。
  - cgroup、rlimit、tmpfs 大小分管不同的限额；GPU、RDMA 设备文件和 `IPC_LOCK`、`SYS_PTRACE` 权限要显式放开。

## 十一、自测

1. 训练机上 NCCL 日志里同一个 pid 下出现了好几个不同的 tid。它们可能是谁？

   <details markdown="1"><summary>答案</summary>

   同一个 rank 进程里的不同线程：调用 NCCL 的主线程、NCCL 的 proxy 线程和 proxy service 线程，以及异步建连接的线程等。tid 等于 pid 的是主线程。

   </details>

2. 两个 rank 进程里各有一个指针，数值都是 `0x7f12_3456_0000`。它们指向同一块物理内存吗？

   <details markdown="1"><summary>答案</summary>

   一般不是。每个进程有自己的页表，同一个虚拟地址在两个进程里可以翻译到完全不同的物理页。只有两边把同一个共享内存文件（或同一块导入的显存）映射到了这个地址上，才指向同一块内存。

   </details>

3. `malloc(1 << 30)` 返回以后，进程的物理内存占用会马上涨 1 GB 吗？什么时候才涨？

   <details markdown="1"><summary>答案</summary>

   不会。分配只登记了虚拟地址。每一页第一次被写时触发缺页，内核才分配物理页（落在写它的线程当时所在的 NUMA 节点），占用随之上涨。

   </details>

4. 进程里的一页内存被内核迁移到另一个物理位置，线程还能正确读写它吗？正在对它做 DMA 的网卡呢？

   <details markdown="1"><summary>答案</summary>

   线程能：内核改了页表，线程用同一个虚拟地址查到新物理页，数据也拷过去了。网卡不能：它手里记的是旧的物理地址，会读到别人的数据或写坏别人的页。所以给设备用的页必须钉住。

   </details>

5. 容器里 `ibv_reg_mr` 注册一块 4 GB 的 buffer 返回 ENOMEM，主机上同样的程序没问题。最可能是什么原因？怎么改？

   <details markdown="1"><summary>答案</summary>

   容器的 memlock 上限（`RLIMIT_MEMLOCK`）太小，钉住 4 GB 超过了上限。用 `--ulimit memlock=-1` 放开，或给容器加 `CAP_IPC_LOCK`。

   </details>

6. rank 0 把一块共享显存的 fd（数值 12）通过 TCP 发给同机的 rank 1，rank 1 拿着 12 调用导入函数。能成功吗？应该怎么传？

   <details markdown="1"><summary>答案</summary>

   不能。fd 是进程 fd 表的下标，12 在 rank 1 里指的是别的东西或不存在。要经 Unix 域套接字发送带 `SCM_RIGHTS` 的消息，由内核在 rank 1 的 fd 表里新建一项指向同一个对象，rank 1 用拿到的新编号导入。

   </details>

7. 一台机器上 proxy 线程和数据加载 worker 混在同一批核上，小消息 all_reduce 的延迟偶尔出现几毫秒的尖峰。为什么？怎么改？

   <details markdown="1"><summary>答案</summary>

   proxy 线程被 worker 抢占，换下去的几毫秒里没人处理网卡的完成，通信停住。给 proxy 线程（或整个 rank）留出专用的核，把数据加载 worker 绑到别的核上；容器里还要确认 CPU 配额没有让自旋的线程被限流。

   </details>

8. 两个线程，一个写 `data = 42; flag = 1;`，另一个 `while (flag == 0) {} print(data);`。为什么可能打印出旧值？要怎么写？

   <details markdown="1"><summary>答案</summary>

   编译器或 CPU 可以重排这两条互不依赖的写（或者读），消费者可能先看到 flag = 1 再看到 data 的新值。flag 要用原子变量，生产者用 release 写，消费者用 acquire 读（或在两处加 fence），保证 data 的写在 flag 之前可见。

   </details>

9. 两个线程各自只累加自己的计数器，没有任何共享变量，但放在一起跑比各自单独跑慢很多。可能是什么原因？

   <details markdown="1"><summary>答案</summary>

   伪共享：两个计数器落在同一个缓存行里，每次写都让对方核里的这一行作废，这一行在两个核之间来回搬。把两个计数器对齐到不同的缓存行（`alignas(64)` 或填充）即可。

   </details>

10. torchrun 报某个 rank `exitcode: -9`，另一个 rank 报 `exitcode: -6`。各是怎么死的，先去哪里找证据？

    <details markdown="1"><summary>答案</summary>

    -9 是被 SIGKILL 杀死，最常见的是 OOM killer（或 cgroup 内存超限），先看 `dmesg` 里的 `Killed process`。-6 是 SIGABRT，通常是 `std::abort`，比如 watchdog 超时后主动调 `abort()`，或者 C++ 异常没人接住，先看这个 rank 的日志里最后的报错。

    </details>

[^q0]: 一个 rank 是一个进程，管一张 GPU；里面有主线程、NCCL 的 proxy 线程、PyTorch 的 watchdog 线程等。它由启动器 fork + exec 建出来，继承环境变量；常见的死法是 watchdog 超时后 SIGABRT、OOM killer 的 SIGKILL，或别的 rank 先死后启动器发的 SIGTERM。详见[第二章](#二启动进程线程与环境变量)和[第八章](#八结束超时信号与退出)。
[^q1]: 指针是虚拟地址。CPU 的 MMU 按进程的页表（x86-64 四级，TLB 缓存最近的翻译）把它翻成物理地址。物理页在第一次写时由缺页处理分配，落在当时那个核的 NUMA 节点上；之后内核可能把它换出到磁盘，或迁移到别的位置再改页表，线程无感，但设备手里的旧物理地址就错了。详见[第三章](#三拿到内存虚拟地址怎样变成物理地址)。
[^q2]: 网卡做 DMA 用的是物理地址（或 IOMMU 地址），不查进程的页表，也不知道页会被换出或迁移；它靠自己的翻译表 MTT 把虚拟地址翻成物理地址。所以要先钉住物理页（`pin_user_pages`），再把每一页的地址写进 MTT，这就是注册；钉住的总量受 memlock 上限约束，很慢，所以只在初始化时做。详见[第四章](#四给设备用的内存锁页注册与-iommu)。
[^q3]: 共享内存：两个进程映射同一个 `/dev/shm` 文件，页表指向同一批物理页，虚拟地址可以不同，所以里面只存偏移。设备对象和显存：它们在进程里是一个 fd，要经 Unix 域套接字发 `SCM_RIGHTS` 消息，由内核在对方的 fd 表里新建一项指向同一个对象；NCCL 用这个办法传 cuMem 导出的显存。详见[第五章](#五和同机-rank-共享共享内存与文件描述符)。
[^q4]: 三种等法：自旋（延迟最低，占满一个核）、让出（`sched_yield`）、睡眠（锁、条件变量，不占核但要等唤醒和调度）。只写一个 flag 也会出错，因为编译器和 CPU 会重排互不依赖的读写，对方可能先看到 flag、后看到数据；要用 release 写、acquire 读或 fence 保证顺序。详见[第六章](#六训练循环线程在哪个核上什么时候跑)和[第七章](#七训练循环线程之间怎样协作)。
