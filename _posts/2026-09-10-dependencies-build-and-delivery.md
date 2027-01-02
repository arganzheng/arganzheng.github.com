---
layout: post
series: operator-engineering
title: "算子工程（09）：依赖、构建与交付"
subtitle: "Dependencies, Build and Delivery: Pinned Sources, Pinned Wheels, JIT Caches and ABI"
tags: [Operator, Kernel, vLLM, FlashInfer, SGLang, Build, AI-Infra]
catalog: true
date: 2026-09-10
---

> **更新 @2027-01-02**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布），FlashInfer 基于 0.7.6.post1，SGLang 基于 v1.0.1（2026-12-22 发布）；讲历史的例子保留当时的版本。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)讲怎样保证换了实现结果还对，[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)讲怎样保证一直快。这一篇讲交付：**一个 kernel 写好以后，怎样以二进制的形式到达用户的 GPU，并且在升级时不出事**。

例子是 vLLM v0.35.0 依赖 FlashInfer 的那一行：

```text title="requirements/cuda.txt：FlashInfer 的版本（vLLM v0.35.0，节选）"
flashinfer-python==0.7.6.post1
apache-tvm-ffi==0.1.11
```

这一行在 v0.35.0 的开发周期里改了三次：

- 2026-11-12，改到 0.7.4；
- 11-30，改到 0.7.6；
- 12-04，又改到 0.7.6.post1。这次是补救：升到 0.7.6 之后，CI 上一个 H100 测试要先花约 13.5 分钟编译一个 kernel，超时了。

看上去只是改一个版本号，为什么会多出 13.5 分钟？因为它牵动了 FlashInfer 的几类安装包、一个 Docker 镜像、几个磁盘缓存目录和 CI 的全量测试。本文从头到尾用这次真实的升级做例子：**把 vLLM 的 FlashInfer 从 0.7.4 升到 0.7.6**。核心问题是：

> **把 vLLM 依赖的 FlashInfer 从 0.7.4 升到 0.7.6，要改哪几处、重新构建什么、上线后第一次启动会多做什么，为什么四天后又要改一次？[^q0] vLLM 与 SGLang 钉了不同版本的 FlashInfer，意味着什么？[^q1]**

## 一、总览

本文按**一个外部 kernel 从源码到用户 GPU 的路径**来组织。第二章先把交付物摊开：一个 vLLM 部署里有哪些二进制、各从哪来、版本钉在哪；第三章讲外部算子怎样进来、版本由谁钉；第四章讲二进制在什么时候编出来，构建时还是首次调用时；第五章讲编出来的二进制要和什么对齐；第六章讲对不上时报什么错、怎样查；第七章把前面几章合起来，走一遍 FlashInfer 的升级。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从交付物的组成到一次升级
flowchart TB
    C2["<b>交付物的组成（第二章）</b><br/>• 一个扩展从源码到被导入的七步<br/>• wheel 里的扩展库<br/>• pip 依赖与镜像里的预编译包<br/>• 运行时写进磁盘的 JIT 缓存"]
    subgraph GT["从源码到能在用户的 GPU 上跑（第三到六章）"]
        direction TB
        C3["<b>引入外部算子的三种方式（第三章）</b><br/>• 按 commit 从源码构建<br/>• pip 钉版本<br/>• 运行时接入：vLLM 的插件、SGLang 的 kernel hub"]
        C4["<b>JIT 与 AOT（第四章）</b><br/>• FlashInfer 一个模块的加载过程<br/>• 缓存目录与缓存键<br/>• 首次启动、缓存目录、可复现性"]
        C5["<b>ABI、架构列表与包体积（第五章）</b><br/>• 和 Python、libtorch、CUDA 各怎样对齐<br/>• TORCH_CUDA_ARCH_LIST 与每个 kernel 自己的架构列表<br/>• wheel 的 500 MiB 上限"]
        C6["<b>常见的构建与加载错误（第六章）</b><br/>• 先看错误出在构建、导入还是调用<br/>• undefined symbol、no kernel image<br/>• 不报错但没用上的，最难查"]
        C3 -- "进来的是源码还是二进制" --> C4
        C4 -- "二进制要和什么对齐" --> C5
        C5 -- "没对上会怎样" --> C6
    end
    C7["<b>升级一个外部库（第七章）</b><br/>• FlashInfer 0.7.4 → 0.7.6 → 0.7.6.post1<br/>• 改钉版本、重新构建、回归测试、首次启动<br/>• 一次因为重编而超时的升级"]
    C2 -- "每个产物从哪来" --> C3
    C6 -- "合起来走一遍" --> C7
    classDef src fill:#fff3e0,stroke:#b45309
    classDef bin fill:#e3f2fd,stroke:#1565c0
    classDef up fill:#e8f5e9,stroke:#2e7d32
    class C2 src
    class C3,C4,C5,C6 bin
    class C7 up
```

**说明**：

- **交付物的组成**：一个 vLLM 部署里有哪些二进制：wheel 里的扩展库、pip 依赖与镜像里的预编译包、运行时写进磁盘的 JIT 缓存，各从哪来、版本钉在哪；先拿 `_C_stable_libtorch` 走一遍从源码到被导入的七步（[第二章](#二一个-vllm-部署由哪些产物组成)）。
- **引入方式**：外部库以什么形式进来：按 commit 从源码构建、pip 钉版本、运行时接入（[第三章](#三引入外部算子的三种方式)）。
- **JIT 与 AOT**：二进制在构建时还是首次调用时编出来，缓存目录与缓存键，对首次启动和可复现性的影响（[第四章](#四jit-与-aot二进制在什么时候编出来)）。
- **ABI、架构列表与包体积**：编出来的二进制要和 Python、libtorch、CUDA 以及 GPU 架构对齐，落在 `.so` 的符号表和 fatbin 里；架构列表决定包体积，wheel 有 500 MiB 上限（[第五章](#五abi架构列表与包体积)）。
- **常见的构建与加载错误**：没对齐时在构建、导入、调用哪一步出错，各怎样定位、怎样修（[第六章](#六常见的构建与加载错误)）。
- **升级一个外部库**：FlashInfer 0.7.4 → 0.7.6，前面几章的内容在一次真实升级里各要做什么，以及它为什么让一个 H100 测试多编了 13.5 分钟（[第七章](#七升级一个外部库flashinfer-074--076)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 交付物的组成 | 和算子有关的二进制从哪来<br/>一个扩展从源码到被导入<br/>wheel 的标签、结构与 12 个 `.so`<br/>pip 依赖与镜像里的预编译包<br/>四类 JIT 缓存 |
| 三 | 三种接入方式 | 8 个 `external_projects`<br/>FlashInfer 的三类包<br/>同一环境只能有一个版本<br/>运行时接入：vLLM 的插件、SGLang 的 kernel hub<br/>三种方式的对照与两个决策例子 |
| 四 | JIT 与 AOT | `build_and_load` 的查找顺序<br/>缓存目录与缓存键<br/>预编译包：同一模块的两份 `.so`<br/>JIT 的代价 |
| 五 | ABI、架构列表与包体积 | `.so` 要和 Python、libtorch、CUDA 对齐<br/>nvcc、fatbin 与架构列表的两次取交集<br/>包体积的账与一次瘦身 |
| 六 | 常见的构建与加载错误 | 按出错的时刻分诊<br/>导入时：`undefined symbol`<br/>调用时：`no kernel image`<br/>版本不匹配的四种情况<br/>`torch` 被换成 CPU 版 |
| 七 | 升级一个外部库 | 要改的地方<br/>CI 与回归测试<br/>上线后的第一次启动<br/>0.7.6 的超时与 0.7.6.post1<br/>换成源码构建的依赖 |
| 八 | 本文小结 |  |
| 九 | 自测 | 8 道题 |

Table: 本文的章节安排

## 二、一个 vLLM 部署由哪些产物组成

### 1. 和算子有关的二进制从哪来，版本钉在哪

在一台 H100 上用 vLLM v0.35.0 的 Docker 镜像起服务，和算子有关的二进制来自三个地方：构建 vLLM 时编进 wheel 的，安装时由 pip 装进 `site-packages` 的，第一次调用某个 kernel 时现场编译、写进磁盘缓存的。

![vLLM v0.35.0 部署里的三类产物与各自钉版本的位置](/img/in-post/dependencies-build-and-delivery-artifacts.svg)

**说明**：

- 左栏是构建时编进 vLLM [wheel](# "tip: Python 的二进制分发格式，本质是一个 zip 包，文件名里写明适用的 Python 版本、ABI 和平台，例如 cp38-abi3-manylinux_2_28_x86_64。") 的东西。vLLM 自己的两个扩展跟着 vLLM 的提交走；FlashAttention、DeepGEMM、`triton_kernels` 是别人的代码，各由 `cmake/external_projects/` 下的一个文件钉住提交；
- 右栏是 pip 装进来的东西，版本写在 `requirements/cuda.txt` 里，由 pip 在安装时解析。`flashinfer` 包本身只有源码和头文件，真正的二进制在 jit-cache 和 cubin 两类包里，由一条 `flashinfer download-kernels` 按已装的 FlashInfer 版本下载；
- 中栏是运行时编出来的缓存。三个箭头表示「谁在运行时编出它」：Triton 把 Inductor 生成的 kernel 编进 vLLM 的编译缓存，FlashInfer 和 DeepGEMM 各自调用 `nvcc` 编进自己的目录。中栏的东西不在任何一个安装包里，**升级任何一个左右两栏的依赖，中栏对应的缓存都会换目录或换键，要重新编一遍**。

左栏的东西是怎样编出来、又怎样被进程用上的，下一节拿一个具体的扩展走一遍；之后三节把三栏逐一摊开。

### 2. 一个扩展从源码到被导入：`_C_stable_libtorch`

Python 里调用的 `torch.ops._C.rms_norm`，背后是两份源码：kernel 写在 `csrc/layernorm_kernels.cu`，注册代码写在 `csrc/torch_bindings.cpp`。它们和另外几十个源文件一起，编成一个文件：`vllm/_C_stable_libtorch.abi3.so`。先认识沿途的几样工具和文件：

- [CMake](# "tip: 跨平台的构建配置工具：读 CMakeLists.txt，生成实际执行编译的构建文件（这里是 ninja 的 build.ninja），再驱动编译器。")：vLLM 的 C++ / CUDA 部分用它描述「哪些源文件、用什么选项、编成哪个库」。分三步：**配置**（`cmake <源码目录>`：找编译器、找 PyTorch、算出要为哪些 GPU 编），**构建**（`cmake --build`：真正调用编译器），**安装**（`cmake --install`：把产物复制到目标目录）；
- `nvcc`：CUDA 工具包里的编译器。一个 `.cu` 文件里既有 CPU 上跑的代码，也有 GPU 上跑的 kernel；`nvcc` 把前者交给 `g++`，把后者编成 GPU 机器码，再把两部分合进同一个 `.o`（第五章第 2 节细讲）；
- `.so`：Linux 的动态库。Python 的 C / C++ 扩展就是一个 `.so`，`import` 时由解释器用 [dlopen](# "tip: Linux 的系统调用接口：在运行时把一个 .so 映射进当前进程，并解析它引用的外部符号。Python 导入 C 扩展时就调用它。") 载入，再调用里面名为 `PyInit_<模块名>` 的函数；
- wheel：Python 的二进制安装包，本质是一个 zip。`pip install` 把它解压进 `site-packages`，不再编译任何东西。

`_C_stable_libtorch` 从源码到第一次在 H100 上跑 kernel，经过七步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：_C_stable_libtorch 从源码到第一次调用 kernel 的七步（vLLM v0.35.0，x86_64 发布构建）
flowchart TB
    S1["<b>① 配置：cmake 源码目录</b><br/>• setup.py 为每个扩展调用一次，传入 -DCMAKE_BUILD_TYPE=Release<br/>• find_package(Torch)：找到 torch 2.14.0 的头文件、库和 nvcc<br/>• 算出 CUDA_ARCHS：7.5、8.0、8.6、8.9、9.0、10.0、12.0"]
    S2["<b>② 编译：cmake --build</b><br/>• 每个 .cu 交给 nvcc，按 7 条 -gencode 各编一份 GPU 机器码<br/>• torch_bindings.cpp 交给 g++<br/>• 产物是一批 .o"]
    S3["<b>③ 链接与安装：cmake --install</b><br/>• 链接成 _C_stable_libtorch.abi3.so，92,724,464 字节<br/>• 复制到源码树的 vllm/ 下"]
    S4["<b>④ 打包：setup.py bdist_wheel</b><br/>• 得到 vllm-0.35.0-cp38-abi3-linux_x86_64.whl<br/>• 上传前改名为 manylinux_2_28_x86_64<br/>• CI 检查体积（500 MiB）与 stable ABI"]
    S5["<b>⑤ 安装：pip install</b><br/>• 下载 214,877,383 字节的 wheel<br/>• 解压 6620 个文件到 site-packages/vllm/"]
    S6["<b>⑥ 导入：启动 vLLM，载入 CUDA 平台</b><br/>• import torch：载入 libtorch.so、libcudart.so.13 等<br/>• import vllm._C_stable_libtorch：dlopen，解析 247 个外部符号<br/>• 静态初始化登记 schema，torch.ops._C.rms_norm 可用"]
    S7["<b>⑦ 第一次调用 kernel</b><br/>• CUDA 运行时在 .so 里的 fatbin 中挑一份机器码<br/>• H100 上挑 sm_90 那一份"]
    S1 --> S2
    S2 --> S3
    S3 --> S4
    S4 -- "上传 PyPI" --> S5
    S5 --> S6
    S6 --> S7
```

**说明**：

1. **编译只发生在①到④**，用户机器上从⑤开始，不需要 `nvcc`，也不需要 g++。这就是 wheel 的意义；
2. ⑥里，vLLM 的 `.so` 依赖 `libtorch.so`、`libcudart.so.13`，自己却没写去哪找。之所以找得到，是因为在它之前先执行了 `import torch`：PyTorch 已经把这些库载入进程，动态链接器遇到同名依赖就直接复用；
3. ⑦挑的是哪份机器码，由③时编进去哪些架构决定。架构列表不对，①到⑥都不报错，错误要到⑦才出现。

发布镜像里，①到④是 `docker/Dockerfile` 里的一条命令：

```bash title="docker/Dockerfile：构建 vLLM wheel（v0.35.0，节选，环境变量展开成 export）"
# !ref arch
export TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.9 9.0 10.0 12.0"
# !ref jobs
export MAX_JOBS=16 NVCC_THREADS=8
export CMAKE_BUILD_TYPE=Release
# !ref wheel
python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp38
```

**说明**：

- [架构列表](#arch)由发布流水线 `.buildkite/release-pipeline.yaml` 的 `CUDA_ARCH_X86` 以构建参数传进镜像（Dockerfile 里的默认值多一个 11.0，那是 aarch64 的 Thor 用的）；
- [`MAX_JOBS`](#jobs) 是 ninja 同时跑的编译任务数，`NVCC_THREADS` 是每个 `nvcc` 内部并行编几个架构。发布流水线传 `max_jobs=16`，`nvcc_threads` 用 Dockerfile 的默认值 8。在自己的机器上内存不够时，安装文档建议把 `MAX_JOBS` 调小；
- [`--py-limited-api=cp38`](#wheel) 让 wheel 文件名带上 `cp38-abi3`（下一节）。

在自己的检出上开发时，有两种装法：

- **改了 C++ 或 kernel**：`uv pip install -e . --torch-backend=auto`，走①到③，不打包，`.so` 直接放在源码树里；
- **只改 Python**：再加 `VLLM_USE_PRECOMPILED=1`，下载同一提交的预编译 wheel，跳过①到③。改了 C++ 却用这种装法，导入时会报「library not found」或「undefined symbol」，原因在第六章第 2 节。

### 3. wheel 里的扩展库

PyPI 上的 `vllm-0.35.0-cp38-abi3-manylinux_2_28_x86_64.whl` 有 214,877,383 字节（204.9 MiB）。文件名不是随便起的，`pip` 靠它判断这个文件能不能装在当前机器上：

| 段 | 值 | 含义 |
|---|---|---|
| 包名、版本 | `vllm`、`0.35.0` | |
| Python 标签 | `cp38` | CPython，从 3.8 起 |
| ABI 标签 | `abi3` | 只用 CPython 的稳定 ABI，3.8 之后的每个 CPython 都能加载同一份 `.so` |
| 平台标签 | `manylinux_2_28_x86_64` | x86_64 的 Linux，系统的 glibc 不低于 2.28 |

Table: vLLM 0.35.0 wheel 文件名里的四个标签

**说明**：

- `cp38-abi3` 只说明二进制能在 3.8 及以后加载；能不能装还要看 wheel 元数据里的 `Requires-Python: <3.15,>=3.11`。所以 3.10 的环境装不上，3.11 到 3.14 共用这一个文件；
- [manylinux](# "tip: PyPA 定义的 Linux 平台标签：manylinux_X_Y 表示 wheel 里的二进制只用到 glibc X.Y 及以前就有的符号，能装在 glibc 不低于 X.Y 的发行版上。") 的数字来自二进制里引用的 glibc 符号版本。算子扩展最高只要 `GLIBC_2.26`，把整个 wheel 抬到 2.28 的是与算子无关的可执行文件 `vllm-rs`（Rust 写的前端，引用了 `GLIBC_2.28` 的符号）；
- 这个数字不是手写的：上传前，脚本读出所有二进制实际引用的 glibc 符号版本，算出 `manylinux_2_28` 再改文件名。手写的话，换了构建镜像就可能标错。

把这个 zip 打开：

![vLLM 0.35.0 x86_64 wheel 的内部结构](/img/in-post/dependencies-build-and-delivery-wheel-layout.svg)

**说明**：

- 6620 个文件分两部分：`vllm/` 是装进 `site-packages` 的代码，`vllm-0.35.0.dist-info/` 是给 pip 看的元数据。`METADATA` 的 `Requires-Dist` 行就是 `pip install vllm` 会顺带安装的依赖，`torch==2.14.0`、`flashinfer-python==0.7.6.post1` 都在里面；
- `RECORD` 每个文件一行：路径、sha256、字节数。`pip uninstall` 按它删文件；
- **体积几乎都在 `.so` 上**：12 个 `.so` 解压后 253.7 MiB、压缩后 155.8 MiB，占整个 wheel 的四分之三；3993 个 `.py` 解压后 60.6 MiB。

wheel 里共 12 个 `.so`。按压缩后的大小排，和算子有关的是这 9 个：

| 文件（相对 `vllm/`） | 压缩后（MiB） | 解压后（MiB） | 代码从哪来 |
|---|---:|---:|---|
| `_C_stable_libtorch.abi3.so` | 60.9 | 88.4 | vLLM 自己的 `csrc/` |
| `vllm_flash_attn/_vllm_fa2_C.abi3.so` | 33.8 | 41.8 | `vllm-project/flash-attention`，按 commit 构建 |
| `_moe_C_stable_libtorch.abi3.so` | 25.5 | 31.7 | vLLM 自己的 `csrc/moe/` |
| `vllm_flash_attn/_vllm_fa3_C.abi3.so` | 23.7 | 53.5 | 同 FA2 |
| `third_party/deep_gemm/_C_extension.abi3.so` | 6.9 | 28.8 | `vllm-project/DeepGEMM`，按 commit 构建 |
| `_flashmla_C.abi3.so` | 2.3 | 3.9 | `vllm-project/FlashMLA`，按 commit 构建 |
| `_deepselect_C.abi3.so` | 2.2 | 4.7 | `vllm-project/DeepSelect`，按 commit 构建 |
| `_flashkda_C.abi3.so` | 0.3 | 0.7 | `vllm-project/FlashKDA`，按 commit 构建 |
| `_flashmla_extension_C.abi3.so` | 0.1 | 0.2 | 同 FlashMLA |

Table: vLLM 0.35.0 x86_64 wheel 中与算子有关的扩展库（PyPI 发布文件的 zip 目录）

其余 3 个 `.so`（`spinloop`、`fs_io_C`、`cumem_allocator`）与算子无关，都不到 30 KB。

**说明**：

1. **大头是四个扩展**：vLLM 自己的两个压缩后 86.4 MiB，FlashAttention 的两个 57.5 MiB，加起来占整个 wheel 的 70%；
2. 所有 `.so` 的文件名都带 `abi3`，一份文件给所有 Python 版本用。DeepGEMM 以前是例外，要给每个 Python 版本各编一份，[第五章](#五abi架构列表与包体积)拿它前后两版的二进制对比；
3. 不是每个外部项目都把 kernel 编成 `.so`。`third_party/deep_gemm/` 除了 `_C_extension`，还有 880 个头文件，`third_party/fmha_sm100/` 有 997 个：它们的 kernel 在运行时才编译，wheel 里带的是编译要用的源码。

### 4. pip 依赖与镜像里的预编译包

wheel 之外，`pip install vllm` 还会按 wheel 元数据装上一批依赖。和算子有关的几个：

| 包 | 版本 | 大小（x86_64） | 从哪装 | `pip install vllm` 会装吗 |
|---|---|---:|---|---|
| `torch` | 2.14.0 | 528.9 MiB（cp312） | PyPI | 会；它的元数据又要求 `triton~=3.8.0` |
| `flashinfer-python` | 0.7.6.post1 | 92.4 MiB | PyPI | 会 |
| `flashinfer-cubin` | 0.7.6.post1 | 1696.6 MiB | `flashinfer.ai/whl` | 不会 |
| `flashinfer-jit-cache` 与它的 provider 包 | 0.7.6.post1+cu130 | 外壳 4.5 KB，6 个架构各一个包，共 1531.3 MiB | `flashinfer.ai/whl/cu130` | 不会 |

Table: vLLM v0.35.0 在 CUDA 上与算子有关的 pip 依赖（大小取自 PyPI 与 FlashInfer 的 GitHub Release）

**说明**：

1. **同一个库，三类包**：
   - `flashinfer-python`：只有 Python 代码、`.cu` 源文件和头文件，没有一个 `.so`；
   - `flashinfer-jit-cache`：把这些源文件预先编好的 `.so`，按 GPU 架构拆成 6 个包（`sm80`、`sm89`、`sm90a`、`sm100a`、`sm103a`、`sm120f`）；
   - `flashinfer-cubin`：FlashInfer 自己没有源码、从 NVIDIA 的制品库下载的现成 kernel；
2. **两类预编译包都不在 PyPI 上**，而 PyPI 上的 vLLM 不能依赖一个 PyPI 上没有的包。所以 `requirements/cuda.txt` 里只写 `flashinfer-python` 一行，预编译包由使用者另外执行 `vllm download-kernels` 安装；
3. 结果是**同一个 vLLM v0.35.0 有两种交付形态**：只执行 `pip install vllm` 得到的环境里只有 FlashInfer 的源码，FlashInfer 的 kernel 要在用户机器上现编；vLLM 官方 Docker 镜像在构建时执行过 `flashinfer download-kernels`，大部分 kernel 拿来就用。

### 5. 运行时写进磁盘的 JIT 缓存

[JIT](# "tip: Just-In-Time，即时编译：程序运行到某个 kernel 时才把它编译成 GPU 机器码，与之相对的 AOT（Ahead-Of-Time）是构建时就编好。") 编出来的二进制落在磁盘上，跨进程复用。一个 vLLM 进程会碰到四类：

| 缓存 | 谁写 | 默认位置 | 由什么决定要不要重编 |
|---|---|---|---|
| vLLM 编译缓存 | `torch.compile`（Inductor 生成 Triton kernel，Triton 再编成 GPU 机器码） | `~/.cache/vllm/torch_compile_cache/<hash>/`，下面有 `inductor_cache`、`triton_cache` | 编译配置的哈希；Triton 自己的缓存键见第四章 |
| FlashInfer JIT 缓存 | FlashInfer 调用 `nvcc` 与 ninja | `~/.cache/flashinfer/<版本>/<架构>/cached_ops/` | 版本号与 GPU 架构写在路径里；源文件变了由 ninja 判断 |
| DeepGEMM JIT 缓存 | DeepGEMM 调用 `nvcc` | `~/.cache/vllm/deep_gemm/`（vLLM 设置的 `DG_JIT_CACHE_DIR` 默认值） | DeepGEMM 自己管理 |
| CUDA 驱动的 PTX 缓存 | 驱动把 PTX 编成当前 GPU 的机器码 | `CUDA_CACHE_PATH` | 驱动管理 |

Table: 一个 vLLM 进程会写的四类 JIT 缓存

**JIT 缓存是交付物的一部分**：它不在任何安装包里，但决定了第一次启动要多花多少时间。所以两个引擎都想办法把它收拢，方便拷到另一台机器或挂到持久卷上：

- vLLM 把 Inductor 和 Triton 的缓存都指到自己的编译缓存目录下；
- SGLang v1.0.1 走得更远：`import sglang` 时把上表四类，连同 TileLang、Humming 的缓存目录，全部指到 `~/.cache/sglang/` 下。

### 6. 小结

- 一个部署的算子二进制来自三处：wheel 里构建时编好的、pip 装进来的、运行时 JIT 编出来写进磁盘的；
- vLLM 0.35.0 的 wheel 204.9 MiB，70% 是 vLLM 自己的两个扩展和按 commit 构建进来的 FlashAttention；
- FlashInfer 拆成源码包和两类各约 1.5 GiB 以上的预编译包，预编译包不在 PyPI，所以 `pip install vllm` 和官方镜像是两种交付形态。

## 三、引入外部算子的三种方式

> **引入一个外部算子库时，按 commit 从源码构建、pip 钉版本、运行时接入，各适合什么情况？[^q2]**

第二章的三栏对应外部算子进来的三种方式：编进 wheel 的是**按 commit 从源码构建**，装进 `site-packages` 的是 **pip 钉版本**，还有一种在图上看不到的：**运行时接入**，引擎不钉版本，由部署者另装一个包，在运行时把 kernel 注册进来。

### 1. 按 commit 从源码构建：8 个 `external_projects`

vLLM v0.35.0 的 `cmake/external_projects/` 下有 8 个文件，每个用 CMake 的 [FetchContent](# "tip: CMake 自带的模块：配置阶段按 GIT_REPOSITORY 与 GIT_TAG 把另一个仓库拉到构建目录里，当作本项目的一部分编译。") 拉一个外部仓库：

| 文件 | 仓库 | 钉住的提交（提交日期） | 产物 | 装到 wheel 的哪里 |
|---|---|---|---|---|
| `vllm_flash_attn.cmake` | `vllm-project/flash-attention`（fork 自 Dao-AILab） | `1b32c5c`（2026-11-18） | `_vllm_fa2_C`、`_vllm_fa3_C`，FA4 的 CuTe DSL 源码 | `vllm/vllm_flash_attn/` |
| `flashmla.cmake` | `vllm-project/FlashMLA`（fork 自 deepseek-ai） | `b18ed74`（2026-11-12） | `_flashmla_C`、`_flashmla_extension_C` | `vllm/` |
| `fmha_sm100.cmake` | `vllm-project/MSA`（fork 自 MiniMax-AI） | `1443786`（2026-11-09） | Python 源码与头文件，运行时编译 | `vllm/third_party/fmha_sm100/` |
| `flashkda.cmake` | `vllm-project/FlashKDA` | `a32181e`（2026-11-25） | `_flashkda_C` | `vllm/` |
| `tml_fa4.cmake` | `vllm-project/tml-fa4` | `2133206`（2026-11-18） | CuTe DSL 的 Python 源码 | `vllm/third_party/tml_fa4/` |
| `deepgemm.cmake` | `vllm-project/DeepGEMM`（fork 自 deepseek-ai） | `44cba7d`（2026-11-17） | `_C_extension`，头文件 | `vllm/third_party/deep_gemm/` |
| `deepselect.cmake` | `vllm-project/DeepSelect`（fork 自 deepseek-ai） | `d96d33a`（2026-09-13） | `_deepselect_C` | `vllm/` |
| `triton_kernels.cmake` | `triton-lang/triton`（ROCm 构建换成 `ROCm/triton`） | tag `v3.5.1`（2025-11-11） | 40 个 Python 文件 | `vllm/third_party/triton_kernels/` |

Table: vLLM v0.35.0 按 commit 从源码构建的 8 个外部项目

**说明**：

1. **7 个钉在 vLLM 组织下的仓库，只有 `triton_kernels` 直接钉上游**。为什么宁可维护分支也不直接钉上游，是[《算子在库之间的流动》](/operators-flowing-between-libraries.html)的问题；
2. 钉的大多是一个提交哈希，不是版本号。`deepgemm.cmake` 的注释逐条列出它比上游 2.8.1 多了什么：SM120 的移植、几个 Mega MoE kernel、CUDA graph 重放的修复等，后加的几条附了 PR 编号。**钉分支时，这份清单就是下次同步上游要核对的东西**；
3. 版本可以不一致：`triton_kernels` 取自 Triton v3.5.1 的源码，运行时执行它的却是 `torch==2.14.0` 带来的 Triton 3.8 编译器。

FlashAttention 这一项最典型：

```cmake title="cmake/external_projects/vllm_flash_attn.cmake：拉取与安装（v0.35.0，节选）"
if (DEFINED ENV{VLLM_FLASH_ATTN_SRC_DIR})
  set(VLLM_FLASH_ATTN_SRC_DIR $ENV{VLLM_FLASH_ATTN_SRC_DIR})
endif()

if(VLLM_FLASH_ATTN_SRC_DIR)
  # !ref local +4
  FetchContent_Declare(
          vllm-flash-attn SOURCE_DIR
          ${VLLM_FLASH_ATTN_SRC_DIR}
          BINARY_DIR ${CMAKE_BINARY_DIR}/vllm-flash-attn
  )
else()
  FetchContent_Declare(
          vllm-flash-attn
          GIT_REPOSITORY https://github.com/vllm-project/flash-attention.git
          # !ref pin
          GIT_TAG 1b32c5caf71f5183248bdeda0855d4669b1d8744
          GIT_PROGRESS TRUE
          BINARY_DIR ${CMAKE_BINARY_DIR}/vllm-flash-attn
  )
endif()
...
# !ref rename
      string(REPLACE \"flash_attn.cute\" \"vllm.vllm_flash_attn.cute\"
             FILE_CONTENTS \"\${FILE_CONTENTS}\")
```

节选省略了注释、安装前后改 `CMAKE_INSTALL_PREFIX` 的几行，以及包住最后一行的 `install(CODE "...")`（所以最后一行的引号带了转义）；最后一行在源文件里是一行，这里折成两行。

**说明**：

- [钉版本的就是这一行](#pin)。升级 FlashAttention = 改这个哈希，然后重新构建整个 vLLM；
- 每个外部项目都留了一个[本地源码目录的开关](#local)（这里是 `VLLM_FLASH_ATTN_SRC_DIR`）：在分支上改 kernel 的人把它指向自己的检出，不用先推送、再改哈希；
- 装进 wheel 时，[安装脚本把 FA4 源码里的 `flash_attn.cute` 全部改写成 `vllm.vllm_flash_attn.cute`](#rename)。**换了包名，就和用户自己装的同名包互不干扰**。

一次构建里，这些外部项目经过的步骤：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：构建 vLLM wheel 时一个外部项目经过的步骤
flowchart TB
    A["<b>CMake 配置</b><br/>• CMakeLists.txt 末尾逐个 include<br/>• FlashAttention 放最后：它会覆盖同名的 CMake 函数"]
    B{"设了 *_SRC_DIR 吗"}
    C["<b>用本地检出</b><br/>• 开发外部 kernel 时用"]
    D["<b>FetchContent 拉取</b><br/>• 按 GIT_TAG 检出钉住的提交"]
    E["<b>按 vLLM 的设置编译</b><br/>• 同一套 CUDA_ARCHS 与编译选项<br/>• 每个 kernel 再按自己的架构列表取交集"]
    F["<b>安装进 vllm/ 命名空间</b><br/>• .so 放进 vllm/ 或 vllm/third_party/<br/>• Python 源码改写 import 路径"]
    G["<b>打进 vLLM 的 wheel</b><br/>• 随 vLLM 一起发版"]
    A --> B
    B -- "是" --> C
    B -- "否" --> D
    C --> E
    D --> E
    E --> F
    F --> G
```

**说明**：

- 源码构建进来的库**用 vLLM 的工具链和架构列表编译**：外部项目自己的 `CMakeLists.txt` 未必会被执行（`deepgemm.cmake` 的注释写着「MakeAvailable would run DeepGEMM's top-level CMakeLists.txt, which vLLM must not load」），编什么、为哪些 GPU 编，由 vLLM 决定；
- 代价有两笔：每升级一次就要重编整个 vLLM wheel；外部库的 ABI 问题也一起交给了 vLLM（[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)讲过，DeepGEMM 的绑定改成 stable ABI 之前，一直挂在 vLLM ABI 审计的白名单上）。

### 2. pip 钉版本：FlashInfer 的三类包

FlashInfer 走另一条路：vLLM 不编译它，只在 `requirements/cuda.txt` 里写 `==`，由 pip 在安装时解析。第二章说过它拆成三类包，版本靠两道检查对齐。

第一道在 vLLM 这边，检查的是**能不能用**，不是**哪个版本**：

```python title="vllm/utils/flashinfer.py：判断 FlashInfer 能不能用（v0.35.0，节选）"
@functools.cache
def has_flashinfer() -> bool:
    """Return `True` if flashinfer-python package is available."""
    if importlib.util.find_spec("flashinfer") is None:
        return False
    # !ref nvcc +5
    # FlashInfer's JIT runs nvcc and `ninja` (from PATH).
    if not has_flashinfer_cubin() and (
        _flashinfer_nvcc_path() is None or shutil.which("ninja") is None
    ):
        logger.warning_once(...)
        return False
    return True
```

节选省略了一处 `logger.debug_once`、两行注释和警告的文字。

**说明**：

- 找不到 `flashinfer` 包，返回假；
- [包在，但没有 `flashinfer-cubin`，机器上又缺 `nvcc` 或 `ninja`，同样返回假](#nvcc)。用 `pip install vllm` 装、又没有装 CUDA 工具包的机器正是这种情况：`flashinfer-python` 装上了，vLLM 却认为 FlashInfer 不可用，依赖它的后端都退到别的实现，日志里有一条警告，建议设 `CUDA_HOME` 或执行 `vllm download-kernels`；
- vLLM 里其余几十个 `has_flashinfer_*` 函数，用 `find_spec` 或 `hasattr` 探测某个子模块、某个函数在不在。**决定用不用某个 kernel 时，vLLM 绝大多数地方只探测能力，不看版本**。例外是少数依赖 FlashInfer 内部接口的地方：`FLASHINFER_TS` 后端要求 0.7.4 以上，不够就抛 `RuntimeError`；DeepSeek-V4.1 的专用 decode 要求 0.7.2 以上，不够就告警并退回通用路径。启动时另有一个 `warn_if_flashinfer_kernels_missing()`，在 Hopper 及以后的 GPU 上比较三类包的版本，不一致就打一条警告，但不改变选择。

第二道在 FlashInfer 自己的 `flashinfer/jit/env.py` 里，导入时就执行：

```python title="flashinfer/jit/env.py：预编译包的版本检查（v0.7.6.post1，节选）"
def _check_cubin_version(package_version: str) -> None:
    if (
        not os.getenv("FLASHINFER_DISABLE_VERSION_CHECK")
        and flashinfer_version != "0.0.0+unknown"
        # !ref exact
        and package_version != flashinfer_version
    ):
        raise RuntimeError(...)


def _get_cubin_dir():
    ...
    if has_flashinfer_cubin():
        import flashinfer_cubin

        try:
            _check_cubin_version(flashinfer_cubin.__version__)
        # !ref ignore +1
        except RuntimeError as error:
            logger.warning(...)
        else:
            return pathlib.Path(flashinfer_cubin.get_cubin_dir())

    # Fall back to default cache directory
    return FLASHINFER_CACHE_DIR / "cubins"


def _check_jit_cache_version(distribution: str, package_version: str) -> None:
    if (
        not os.getenv("FLASHINFER_DISABLE_VERSION_CHECK")
        and flashinfer_version != "0.0.0+unknown"
        and package_version != flashinfer_version
        # !ref prefix
        and not package_version.startswith(f"{flashinfer_version}+")
    ):
        raise RuntimeError(...)
```

节选省略了环境变量 `FLASHINFER_CUBIN_DIR` 优先的分支、几段注释，以及警告和错误信息的文字。

**说明**：

- `flashinfer-cubin` 的版本必须和 `flashinfer-python` [逐字相同](#exact)；`flashinfer-jit-cache` 的版本带 CUDA 后缀（`0.7.6.post1+cu130`），所以允许[多出一个 `+` 开头的后缀](#prefix)；每个架构的 provider 包还要和外壳的版本完全一致；
- [不一致的包会被忽略，只打一条警告](#ignore)，`import flashinfer` 照样成功：cubin 改为用到时下载，jit-cache 里的 `.so` 当作不存在，改为现场编译。注释写明了为什么不直接报错：旧包往往是升级 `flashinfer-python` 时留下的，而替换它们的命令 `flashinfer download-kernels` 自己也要先导入 FlashInfer。

三类包的版本从哪来、由谁检查：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM v0.35.0 镜像里 FlashInfer 三类包的版本从哪来、由谁检查
flowchart TB
    R["<b>requirements/cuda.txt</b><br/>• flashinfer-python==0.7.6.post1<br/>• 整个仓库里只有这一处写版本"]
    P["<b>flashinfer-python</b><br/>• 0.7.6.post1<br/>• Python 代码、kernel 源码、JIT 框架"]
    DF["<b>flashinfer download-kernels</b><br/>• docker/Dockerfile 里执行<br/>• 读已装的 FlashInfer 版本与 PyTorch 的 CUDA 版本"]
    C["<b>flashinfer-cubin</b><br/>• 0.7.6.post1<br/>• 现成的 cubin"]
    J["<b>flashinfer-jit-cache 与 6 个 provider</b><br/>• 0.7.6.post1+cu130<br/>• 预编译的 .so"]
    E["<b>import flashinfer：jit/env.py</b><br/>• 逐个核对版本<br/>• 不符：忽略这个包，打一条警告"]
    H["<b>vLLM：has_flashinfer()</b><br/>• 包在不在<br/>• 没有 cubin 包时还要有 nvcc 和 ninja<br/>• 不看版本"]
    R -- "uv pip install -r" --> P
    P --> DF
    DF --> C
    DF --> J
    P --> E
    C --> E
    J --> E
    E --> H
```

**说明**：

- 版本只写一处，另外两类包跟着它走，所以在镜像里三者不会错开；
- 会错开的是自己维护的环境：装过 0.7.4 的三类包，之后只升级了 `flashinfer-python`。pip 拦不住，因为在它看来这三类包毫无关系。

![只升级 flashinfer-python 会怎样：三类包的版本在三个时刻](/img/in-post/dependencies-build-and-delivery-pkg-mismatch.svg)

**不报错，功能也正常，只是首次启动慢很多**，线索是那两条警告。改法是再执行一次 `vllm download-kernels`。

### 3. 同一个环境只能装一个版本

#### 3.1 vLLM 与 SGLang 装不进同一个环境

PyPI 上两个引擎的元数据：

| 依赖 | vLLM 0.35.0 | SGLang 1.0.1 |
|---|---|---|
| `torch` | `==2.14.0` | `==2.15.0` |
| `apache-tvm-ffi` | `==0.1.11` | `==0.1.11` |
| `flashinfer-python` | `==0.7.6.post1` | `[cu13]==0.7.7` |
| `kernels`（Hugging Face 的 kernel hub 客户端） | 不依赖 | `>=0.14.1,<0.15` |

Table: vLLM 0.35.0 与 SGLang 1.0.1 在 PyPI 元数据里与算子有关的版本约束

TVM FFI 的版本一样，`torch` 差一个小版本，FlashInfer 差一个版本。两个 `==` 指向同一个包的两个版本，pip 无解，**两个引擎不能装进同一个 Python 环境**。后果有四个：

1. **部署要分开**：两个引擎各用一个虚拟环境或一个镜像。想在同一个进程里同时用两边的代码（比如用 SGLang 的某个工具函数处理 vLLM 的输出）就做不到，Python 一个进程里只能导入一个 `flashinfer`；
2. **修复到达的时间不同**：0.7.7 里修的问题，SGLang 1.0.1 的用户有，vLLM 0.35.0 的用户没有。融合 all-reduce 的工作区很大时会静默算错，就是这样一个修复（[《算子在库之间的流动》](/operators-flowing-between-libraries.html#3-钉不同版本的后果)）。谁拿到得早会来回换：19 天前的 SGLang 1.0.0 钉 0.7.4，比 vLLM 0.35.0 旧，没有 0.7.5 到 0.7.6.post1 的修复，也没碰到 0.7.6 新带来的问题（第七章）。同一个 FlashInfer bug 的报告，要先问清楚是哪个引擎、哪个版本；
3. **JIT 缓存不共享**：FlashInfer 的缓存路径里带版本号，同一台机器上两个环境各编各的。SGLang 还把 FlashInfer 的工作目录挪到 `~/.cache/sglang/` 下，路径变成 `~/.cache/sglang/.cache/flashinfer/0.7.7/90a/`，和 vLLM 用的 `~/.cache/flashinfer/0.7.6.post1/90a/` 连上一级目录都不同；
4. **共享库要同时兼容两个调用方的节奏**：FlashInfer 改了一个函数签名，先升级的引擎先改调用代码，另一个要等到下一次改钉版本才发现。[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)讲过这种契约在调用时才被检查。

pip 逐个包求交集，卡在两个包上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 0.35.0 与 SGLang 1.0.1 为什么装不进同一个环境，拆开后各自的 FlashInfer 与 JIT 目录
flowchart TB
    Q["<b>pip install vllm==0.35.0 sglang==1.0.1</b><br/>• 同一个 Python 环境"]
    V["<b>vllm 0.35.0 的约束</b><br/>• torch==2.14.0<br/>• apache-tvm-ffi==0.1.11<br/>• flashinfer-python==0.7.6.post1"]
    S["<b>sglang 1.0.1 的约束</b><br/>• torch==2.15.0<br/>• apache-tvm-ffi==0.1.11<br/>• flashinfer-python#91;cu13#93;==0.7.7"]
    X{"三个包逐个求交集"}
    NO["<b>torch、flashinfer-python 无解</b><br/>• 只有 tvm-ffi 能满足<br/>• 只能拆成两个环境"]
    E1["<b>环境 1：vLLM</b><br/>• FlashInfer 0.7.6.post1<br/>• ~/.cache/flashinfer/0.7.6.post1/90a/"]
    E2["<b>环境 2：SGLang</b><br/>• FlashInfer 0.7.7<br/>• ~/.cache/sglang/.cache/flashinfer/0.7.7/90a/"]
    Q --> V
    Q --> S
    V --> X
    S --> X
    X -- "两个 == 没有交集" --> NO
    NO --> E1
    NO --> E2
```

**说明**：

- `torch` 的 2.14.0 与 2.15.0 差一个小版本，把 `==` 放宽成 `~=2.14.0` 也没有交集：`~=` 只放宽补丁号，2.15.0 不在 `2.14.*` 里。要装到一起，只能等一方改钉的版本；两边都写 `==` 的理由在[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)里讲过。`[cu13]` 是 extra，只多拉几个依赖，不改变版本号的约束；
- 拆开以后，同一台 H100 上的 `sampling` 模块要在两个 JIT 目录里各编一次，两份产物互不可见；
- SGLang 的目录多出一层 `sglang/.cache`，来自它启动时把 `FLASHINFER_WORKSPACE_BASE` 设成 `~/.cache/sglang`（`sglang/srt/environ.py` 的 `third_party_cache_defaults`），FlashInfer 在这个前缀后面再接 `.cache/flashinfer`。

#### 3.2 约束写错了层：FlashInfer 为什么不写 NCCL 的下限

无解时 pip 不一定报错。它会回头换掉别的包的版本再试，结果可能把 `torch` 换掉。FlashInfer 的 `nccl_ep` 后端（MoE 的专家并行）在 Blackwell 上要 NCCL ≥ 2.30.7，而 PyTorch 2.13.0 把 NCCL 钉成 `==2.29.7`。它在 `requirements.txt` 里解释了为什么不写这个下限：

```text title="requirements.txt：FlashInfer 为什么不把 NCCL 写进基础依赖（v0.7.6.post1，节选）"
# nvidia-nccl-cu13 is deliberately NOT a base dep: torch's cu13 wheels pin it
# EXACTLY (e.g. ==2.29.7), so any floor here (>=2.30.7 for B200 EP) makes the
# resolver evict torch — on aarch64 it backtracks all the way to the CPU-only
# torch 2.10.0 wheel. torch supplies libnccl; the >=2.30.7 B200 floor is
# enforced at runtime in flashinfer/moe_ep/core/validation/common.py, and the
```

![nvidia-nccl-cu13 的版本约束求交（版本不按比例）](/img/in-post/dependencies-build-and-delivery-pip-conflict.svg)

**说明**：

- `==2.29.7` 只允许一个点，`>=2.30.7` 允许它右边的一段，没有交点。pip 于是去找另一个 `torch`，在 aarch64 上一路退到只有 CPU 的 2.10.0；
- 厂商库的版本由 `torch` 钉，领域库再在安装元数据里提要求，就可能把 `torch` 挤出去；
- PyTorch 2.14.0 改钉 `==2.30.7`，这一处冲突没有了。FlashInfer 0.7.6.post1 仍然不写下限，下次要用更新的 NCCL 时不会再碰到同样的问题。

下限改在运行时检查，只在真正用到的地方查：

```python title="flashinfer/moe_ep/core/validation/common.py：nccl_ep 的 NCCL 下限（v0.7.6.post1，节选）"
_NCCL_EP_BLACKWELL_MIN_NCCL = (2, 30, 7)
...
    # !ref ep-check +2
    if backend == "nccl_ep" and cc >= (10, 0):
        nccl_ver = _installed_nccl_version()
        if nccl_ver is not None and nccl_ver < _NCCL_EP_BLACKWELL_MIN_NCCL:
```

**说明**：

- [只在 `nccl_ep` 后端、Blackwell（10.0 及以上）时](#ep-check)比较，H100 是 9.0，不查；
- `_installed_nccl_version` 先问进程里实际加载的 `libnccl.so.2`，打不开时才读 pip 元数据里的版本。装了新 wheel 不等于加载的是它：有的镜像自带一份系统的 NCCL，会先被找到；
- 不够时报 `MoEEpConfigError`，信息里给出修法 `pip install --no-deps 'nvidia-nccl-cu13>=2.30.7'`。`--no-deps` 让 pip 只换这一个包、不动 `torch`，代价是 NCCL 和 `torch` 钉的不再一致，后果由部署者负责。

### 4. 运行时接入：vLLM 的插件与 SGLang 的 kernel hub

这种方式不出现在引擎的依赖列表里：引擎留一个入口，部署者自己决定装什么。vLLM 和 SGLang 留的入口不同。

#### 4.1 vLLM：装一个声明了入口的包

vLLM 用 Python 的 [entry point](# "tip: Python 包元数据里的一种登记：某个包在某个组名下声明一个函数，别的程序可以按组名找到并调用它。")：

```python title="vllm/plugins/__init__.py：插件组（v0.35.0，节选）"
# Default plugins group will be loaded in all processes(process0, engine core
# process and worker processes)
DEFAULT_PLUGINS_GROUP = "vllm.general_plugins"
...
# Platform plugins group will be loaded in all processes when
# `vllm.platforms.current_platform` is called and the value not initialized,
PLATFORM_PLUGINS_GROUP = "vllm.platform_plugins"
```

节选省略了 IO 处理器、统计日志、HTTP 端点三个插件组。

**说明**：

- 部署者 `pip install` 一个第三方包，它在自己的元数据里声明属于 `vllm.general_plugins` 组；vLLM 在每个进程里执行它的入口函数，入口函数可以做任何事，比如往 PyTorch 里注册算子。`rms_norm` 的可选实现 `oink` 就是这样接进来的：vLLM 不依赖它，装了才可用；
- 环境变量 `VLLM_PLUGINS` 可以限定只加载哪几个插件；
- `vllm.platform_plugins` 组用同样的方式接入整块硬件平台。插件怎样被发现、怎样写，见[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html#1-entry-point-与-current_platform-的解析)。

#### 4.2 SGLang：从 Hub 下载编好的 kernel

SGLang v1.0.1 能从 Hugging Face 的 kernel hub 按需下载编译好的 kernel：不装整个库，只取一个 FlashAttention 3。`pyproject.toml` 声明了这个依赖：

```toml title="python/pyproject.toml：kernel hub 依赖（SGLang v1.0.1，节选）"
[tool.kernels.dependencies]
"kernels-community/sgl-flash-attn3" = 1
```

**默认部署里这条路不执行**，FA3 来自 pip 包 `sgl-fa3`；启动前设 `SGLANG_USE_SGL_FA3_KERNEL=0` 才走 hub：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：SGLang v1.0.1 加载 FlashAttention 3 kernel 的路径
flowchart TB
    A["<b>第一次调用 FA3</b><br/>• _load_fa3_kernels 带 @cache_once，每个进程只解析一次<br/>• 先读环境变量 SGLANG_USE_SGL_FA3_KERNEL"] --> E{"变量为真吗"}
    E -- "是（默认）" --> SGL["<b>sgl_fa3</b><br/>• sgl-fa3==0.1.0 包里编好的 FA3"]
    E -- "设成 0" --> HUB["<b>从 kernel hub 加载</b><br/>• 有 kernels.lock：按锁文件读本地缓存<br/>• 没有：按 revision v1 下载"]
    HUB -- "抛任何异常" --> SGL
    HUB -- "加载成功" --> CALL["<b>_call_fa3_kernel</b><br/>• 带 out 参数调用<br/>• kernel 不认 out：去掉再调一次"]
    SGL --> CALL
```

对应的源码：

```python title="python/sglang/kernels/ops/attention/flash_attention_v3.py：_load_fa3_kernels（SGLang v1.0.1，节选）"
SGL_FA3_KERNEL_REPO = "kernels-community/sgl-flash-attn3"
SGL_FA3_KERNEL_REVISION = "v1"
DEFAULT_FA3_KERNEL_LOCKFILE = "kernels.lock"

@cache_once
def _load_fa3_kernels():
    # !ref default +1
    if envs.SGLANG_USE_SGL_FA3_KERNEL.get():
        return _load_fa3_kernel_from_sgl_fa3()

    lockfile_path = os.path.join(
        envs.SGLANG_CACHE_DIR.get(), DEFAULT_FA3_KERNEL_LOCKFILE
    )
    try:
        from kernels import get_kernel, load_kernel

        # !ref lock +3
        if os.path.exists(lockfile_path):
            ops = load_kernel(SGL_FA3_KERNEL_REPO, lockfile_path)
        else:
            ops = get_kernel(SGL_FA3_KERNEL_REPO, revision=SGL_FA3_KERNEL_REVISION)
        return {...}
    # !ref fallback +2
    except Exception as e:
        return _load_fa3_kernel_from_sgl_fa3()
```

节选省略了日志和返回字典的内容。

**说明**：

- `SGLANG_USE_SGL_FA3_KERNEL` 默认为真，[默认用 SGLang 自己发布的 `sgl-fa3` 包](#default)里编好的 FA3，kernel hub 是可选的。选择在进程里第一次调用时做一次，之后改环境变量不影响正在运行的进程；
- 设成 0 以后，[有锁文件就按锁文件里记录的版本加载，没有就按 revision `v1` 从 Hub 下载](#lock)。锁文件放在 `~/.cache/sglang/kernels.lock`，起的作用和 `requirements` 里的 `==` 一样：把「v1 这个分支今天指向哪个版本」固定下来；
- 下载或加载失败，[退回 `sgl-fa3` 里的实现](#fallback)，只打一条警告。没联网、锁文件对不上、hub 上没有匹配本机的构建，结果都一样。设了 0 却怀疑没生效，在日志里搜「Rollback to implementation from sgl-fa3」，后面带着锁文件路径和异常原文；
- 每个 kernel 各有一个版本，签名差异要逐个兜住：`_call_fa3_kernel` 带 `out` 调用，报「unexpected keyword argument 'out'」就去掉 `out` 再调一次。

为什么要锁文件？因为 `v1` 不是一个固定的版本，它指向谁，由上游决定：

![锁文件把 v1 固定在一个版本上](/img/in-post/dependencies-build-and-delivery-lockfile.svg)

### 5. 三种方式的对照

| 维度 | 按 commit 从源码构建 | pip 钉版本 | 运行时接入 |
|---|---|---|---|
| vLLM v0.35.0 的例子 | FlashAttention 分支、DeepGEMM 等 8 个 | FlashInfer、`torch`、TileLang、CuTe DSL | `oink` 插件、out-of-tree 平台；SGLang 的 kernel hub |
| 版本写在哪 | `cmake/external_projects/*.cmake` 的 `GIT_TAG` | `requirements/*.txt` 的 `==`，进 wheel 元数据 | 引擎不写；部署者装哪个版本就是哪个（kernel hub 用锁文件） |
| 二进制由谁编 | 引擎的构建系统，用引擎的架构列表 | 上游自己发 wheel，或在用户机器上 JIT | 插件作者、Hub 上的构建流水线 |
| ABI 由谁负责 | 引擎：编进引擎的 wheel，进引擎的 ABI 审计 | 上游：wheel 的标签与版本检查 | 插件作者与部署者 |
| 升级要做什么 | 改哈希，重编整个引擎 wheel，跑全量测试 | 改 `==`，重建镜像，跑全量测试 | 部署者换一个包；引擎无需发版 |
| 引擎能不能改它的代码 | 能：在自己的分支上改 | 不能，只能等上游发版 | 不能 |
| 出错时的表现 | 构建失败，或 ABI 审计失败 | 安装时 pip 无解，调用时签名不对，或悄悄多编译一次 | 能力探测失败，静默回退 |

Table: 引入外部算子的三种方式

**说明**：

1. **按 commit 构建**适合三类库：引擎要改它的代码（FlashAttention 分支）；它和引擎的 kernel 共用一套编译设置与架构列表才能用；需要的改动还没进上游的发布（DeepGEMM 的分支比上游 2.8.1 多了 SM120 移植等十几处）。代价是构建时间、wheel 体积和 ABI 都算在引擎头上；
2. **pip 钉版本**适合接口稳定、自己发版、自己负责预编译的库。代价是只能跟上游的节奏，而且一个环境只能有一个版本；
3. **运行时接入**适合引擎不想承担维护、只有部分部署需要的实现：特定硬件的 kernel、实验性的 provider。代价是兼容性完全交给部署者，出了问题引擎看到的只是「这个 provider 不可用」。

拿 vLLM v0.35.0 里的两个真实选择，逐条套这三条准则。

**例子一：FlashMLA 按 commit 构建。**

- 条件：vLLM 维护着自己的分支 `vllm-project/FlashMLA`；`flashmla.cmake` 给它的架构列表是 `9.0a` 加 `10.0f`，再和 vLLM 的 `CUDA_ARCHS` 取交集；编出来的两个扩展在 wheel 里压缩后共 2.4 MiB（`_flashmla_C` 2.3 MiB、`_flashmla_extension_C` 0.1 MiB）；
- 要改它的代码吗：要，所以有分支；
- 要和 vLLM 共用编译设置吗：要，架构列表跟着 vLLM 的发布列表走；
- 体积代价：2.4 MiB，对 500 MiB 的上限可以忽略；
- 结论：按 commit 构建，代价很小。

**例子二：FlashInfer 走 pip。**

- 条件：FlashInfer 的 kernel 按数据类型、head_dim 等模板参数展开，0.7.6.post1 只给 H100 用的 `sm90a` 一个 provider 包（cu130、x86_64）里就有 684 个 `.so`、329.3 MiB，六个架构合计 1531.3 MiB；上游大约一周多发一个版本（0.7.4、0.7.5、0.7.6 各隔 7 天），自己发预编译包；
- 要改它的代码吗：不需要，vLLM 只调用它的 Python API；
- 体积代价：假如把这些预编译的 `.so` 编进 vLLM 的 wheel，204.9 + 1531.3 = 1736.2 MiB，超过 CI 的 500 MiB 上限，也超过 PyPI 给 vLLM 的 800 MiB 配额；
- 结论：pip 钉版本，预编译二进制留在 FlashInfer 自己的包里。

**换一种做法会坏在哪**：反过来让 FlashInfer 按 commit 构建，除了体积超限，每次升 FlashInfer 都要重编整个 vLLM wheel，FlashInfer 每个版本的修复都要等 vLLM 发版才能到达用户；让 FlashMLA 走 pip，则 vLLM 对它的每一处修改都得先推到上游并等上游发版。

> [!NOTE] Java 经验参照：Maven 依赖、shade 与 JNI 原生库
>
> pip 的 `==` 和 Maven 的版本号是一回事，「同一环境只能有一个版本」也和一个 classpath 上只能有一个同名类对得上。vLLM 把 FlashAttention 的源码编进自己的 wheel、改写 `import` 路径，相当于 maven-shade-plugin 的 relocation：把依赖打进自己的 jar 并改掉包名，和用户 classpath 上的同名库互不冲突。
>
> 对不上的地方在二进制：
>
> - jar 里是字节码，一份文件到处能跑；kernel 是 GPU 机器码，要按 Python、PyTorch、CUDA、GPU 架构分别编，更像 JNI 的原生库按操作系统和 CPU 架构各发一个 classifier；
> - JVM 的 JIT 编译器随 JVM 一起发布；FlashInfer 的 JIT 要用户机器上另有 CUDA 工具包里的 `nvcc`，没有就编不了。

### 6. 小结

- vLLM v0.35.0 按 commit 从源码构建 8 个外部项目，7 个是自己组织下的仓库，1 个直接钉上游；构建进来的库用 vLLM 的工具链和架构列表编译，并改写包名；
- FlashInfer 走 pip：版本由 `==` 在安装时保证，三类包之间由 FlashInfer 在导入时核对，不符就忽略预编译包；vLLM 除个别后端外只探测能力；
- `==` 让两个引擎不能共存于一个环境，修复到达的时间、JIT 缓存都各自独立；
- 运行时接入让引擎不必发版就能多一个实现，兼容性交给部署者。

## 四、JIT 与 AOT：二进制在什么时候编出来

> **FlashInfer 的一个 kernel 在一台新机器上第一次被调用时，会去哪几个地方找编译好的二进制？都没有时会怎样？[^q3]**

### 1. FlashInfer 一个模块的加载过程

拿 vLLM 采样调用的 `flashinfer.sampling.top_k_top_p_sampling_from_logits` 为例。这个函数第一次执行时调用 `get_sampling_module()`，它用 `gen_sampling_module()` 构造一个描述「怎样编译 `sampling` 模块」的对象，再调用它的 `build_and_load()`：

```python title="flashinfer/jit/core.py：build_and_load 与 JitSpecNvcc.try_load（v0.7.6.post1，节选）"
def build_and_load(self) -> Any:
    # !ref fast +2
    cached = self.try_load()
    if cached is not None:
        return cached

    # !ref lock +4
    with FileLock(self.lock_path, thread_local=False):
        # Another process may have built the artifact while we waited.
        cached = self.try_load()
        if cached is not None:
            return cached

        # !ref disable +1
        if os.environ.get("FLASHINFER_DISABLE_JIT"):
            raise MissingJITCacheError(...)

        # !ref build +1
        self._timed_build()
        return self.load()


class JitSpecNvcc(JitSpec):
    def try_load(self) -> Optional[Any]:
        # Only the AOT artifact is known-valid without building.
        artifacts = self.aot_artifacts
        if artifacts:
            loaded_modules = []
            for artifact in artifacts:
                try:
                    module = self.load(artifact.path)
                except Exception as e:
                    logger.warning(...)
                    continue
                ...
            # !ref pick
            ...
        return None
```

节选省略了错误信息的文字、关于 ninja 的注释，以及 `try_load` 里按 GPU 架构挑 provider 的代码。

**说明**：

- [先不加锁地试一次](#fast)：`try_load` 只认 AOT 产物，也就是 jit-cache 的 provider 包里预编译好的 `.so`。装了几个架构的 provider，就逐个加载，再[挑出覆盖当前 GPU 架构的那一个](#pick)；只要有，就直接返回，不碰编译器；
- [没有，就拿一把文件锁再试一次](#lock)。`try_load` 不看 JIT 目录，那里的 `.so` 新不新由 ninja 判断，所以没装 jit-cache 时每个进程都会拿锁、进 `build()`。张量并行时 8 个 worker 同时走到这里，排在第一的那个真正编译，后面 7 个依次拿到锁时 ninja 发现产物已是最新、什么也不做，直接加载；
- [设了 `FLASHINFER_DISABLE_JIT`](#disable)，到这里就抛 `MissingJITCacheError`：生产环境可以用它禁止现场编译，保证跑的只是预编译好的二进制；
- [否则编译](#build)：`_timed_build()` 调用 `build()` 并记下用时。`build()` 生成 `build.ninja`，由 ninja 调用 `nvcc` 编出 `.so`，再用 TVM FFI 加载。

{% include anim.html name="dependencies-build-and-delivery-flashinfer-lock-steps" title="3 个 worker 同时加载 sampling 模块时抢文件锁、只编译一次的逐步演示（张量并行 8 卡时是 8 个 worker）" %}

`sampling` 模块的几个路径都由同一个对象算出来：

![FlashInfer 加载 sampling 模块时查找的目录，升级 0.7.4 到 0.7.6 前后](/img/in-post/dependencies-build-and-delivery-flashinfer-dirs.svg)

**说明**：

- `aot_artifacts` 指向 jit-cache 各 provider 包的 `jit_cache/` 目录，按模块名各有一个子目录；`jit_library_path`、`ninja_path`、`lock_path` 都在 JIT 目录 `~/.cache/flashinfer/<版本>/<架构>/cached_ops/` 下；
- 架构目录名来自当前 GPU：FlashInfer 的 `CompilationContext` 把 H100 的 compute capability (9, 0) 规范成 `90a`（Hopper 一律带 `a` 后缀，见第五章），JIT 只为这一个架构编译；
- **版本号在路径里**：升到 0.7.6 之后，同一个 `jit_library_path` 指向一个新的空目录（虚线），0.7.4 目录里编好的东西一个也用不上。

把 vLLM 的能力探测、`flashinfer-cubin` 一起算上，一个 FlashInfer kernel 第一次被调用时的完整路径是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 FlashInfer kernel 在新机器上第一次被调用时找二进制的顺序
flowchart TB
    V{"vLLM：has_flashinfer() 为真吗"}
    VN["<b>不用 FlashInfer</b><br/>• 后端退到别的实现，打一条警告"]
    K{"这个 kernel 是 FlashInfer 自己编的吗"}
    CU["<b>现成的 cubin</b><br/>• 先找 flashinfer-cubin 包<br/>• 没有就从 NVIDIA 制品库下载<br/>• 存到 ~/.cache/flashinfer/cubins/，校验 sha256"]
    A{"jit-cache 里有本机架构的这个模块吗"}
    AL["<b>加载预编译的 .so</b><br/>• 不碰编译器"]
    D{"设了 FLASHINFER_DISABLE_JIT 吗"}
    E["<b>抛 MissingJITCacheError</b>"]
    J["<b>拿锁，ninja + nvcc 编译</b><br/>• 产物写进 ~/.cache/flashinfer/版本/架构/cached_ops/<br/>• 下次启动由 ninja 判断不必重编"]
    V -- "否：没有包，或没有 cubin 包又缺 nvcc / ninja" --> VN
    V -- "是" --> K
    K -- "否：trtllm-gen、cuDNN 等现成 kernel" --> CU
    K -- "是：csrc 下的 .cu" --> A
    A -- "有" --> AL
    A -- "没有" --> D
    D -- "是" --> E
    D -- "否" --> J
```

**说明**：

- 两类 kernel 走两条路：FlashInfer 自己有源码的（`csrc/` 下的 `.cu`）走 jit-cache 或 JIT；它没有源码、只能用别人编好的（trtllm-gen 的 attention 与 GEMM、cuDNN 的 SDPA 等，`flashinfer/artifacts.py` 的 `ArtifactPath` 列了这些目录）走 cubin；
- 两类预编译包是对 JIT 与下载的**缓存预热**，不是替代：装了它们，大部分 kernel 跳过最慢的那一步；没装，功能不缺，第一次调用慢。

### 2. 缓存键：什么变了会重编

JIT 缓存能不能复用，看它的键。FlashInfer 和 Triton 是两种做法。

**FlashInfer 把键写进路径**：版本号和架构是目录，模块名里编进了所有模板参数。decode attention 模块的名字由 `get_batch_decode_uri` 拼出来，Llama-3-8B 用 bf16 时是：

```text title="FlashInfer 为 bf16、head_dim 128 的 decode attention 生成的模块名（按 v0.7.6.post1 的 get_batch_decode_uri 拼出）"
batch_decode_with_kv_cache_
dtype_q_bf16_dtype_kv_bf16_dtype_o_bf16_dtype_idx_i32_
head_dim_qk_128_head_dim_vo_128_
posenc_0_use_swa_False_use_logits_cap_False
```

实际是一个连续的字符串，这里按参数分组折成四行。

**说明**：

- 查询、KV、输出、索引的数据类型，两个 head_dim，位置编码方式，有没有滑动窗口，有没有 logits soft cap，九个参数各编一份 `.so`。换一个 head_dim 是 256 的模型，就是另一个模块、另一次编译；
- 同一个模块的源文件改了（升级 FlashInfer 时），不靠键，靠 ninja 比较源文件与产物的时间戳。但升级本身已经换了版本目录，ninja 面对的是一个空目录。

**Triton 把键算成哈希**：Triton 3.8.0 的 `get_cache_key` 把这几样拼起来，`compile` 再算 SHA-256、用 base32 编码成目录名，缓存目录默认是 `~/.triton/cache/`（vLLM 开编译时改到自己的编译缓存目录下）：

```python title="python/triton/runtime/cache.py：get_cache_key（Triton v3.8.0）"
def get_cache_key(src, backend, backend_options, env_vars):
    key = (f"{triton_key()}-{src.hash()}-{backend.hash()}-"
           f"{backend_options.hash()}-{str(sorted(env_vars.items()))}")
    return key
```

源文件里 `key` 的赋值是一行，这里折成两行。

**说明**：

- `triton_key()`：Triton 的版本号，加上 `cache.py` 自己、`compiler`、`backends`、`language` 三个包里每个 Python 文件和 `libtriton.so` 的哈希。**Triton 换了任何一个文件，所有缓存全部失效**；
- `src.hash()`：kernel 的源码，加上调用时的特化属性（整数参数是否被 16 整除、`constexpr` 的取值）；
- `backend.hash()`：`ptxas` 的版本和目标 GPU 架构；`backend_options.hash()`：`num_warps`、`num_stages` 这类编译选项；最后是影响编译的环境变量。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：FlashInfer 与 Triton 的 JIT 缓存键：键的哪一段变了、作废多少
flowchart LR
    subgraph FI["FlashInfer 0.7.6：键是路径"]
        direction TB
        F1["<b>~/.cache/flashinfer/</b><br/>• 前缀可用 FLASHINFER_WORKSPACE_BASE 改"]
        F2["<b>0.7.6/</b><br/>• FlashInfer 版本<br/>• 变了：整个版本目录作废"]
        F3["<b>90a/</b><br/>• 本机 GPU 架构<br/>• 换卡型：另一个目录"]
        F4["<b>cached_ops/模块名/</b><br/>• 模块名里编进 9 个模板参数<br/>• 换参数：另一个模块，另编一次"]
        F5["<b>build.ninja、目标文件、模块名.so</b><br/>• 源文件比产物新：ninja 重编这个模块"]
        F1 --> F2
        F2 --> F3
        F3 --> F4
        F4 --> F5
    end
    subgraph TR["Triton 3.8.0：键是哈希"]
        direction TB
        T1["<b>get_cache_key 拼出的字符串</b><br/>• triton_key()：版本与自身文件<br/>• src.hash()：源码与特化<br/>• backend.hash()：ptxas 版本、架构<br/>• backend_options.hash()：num_warps 等<br/>• 影响编译的环境变量"]
        T2["<b>SHA-256，再 base32</b><br/>• 得到一个目录名"]
        T3["<b>~/.triton/cache/目录名/</b><br/>• 一个 kernel 的一种特化一个目录"]
        T1 --> T2
        T2 --> T3
    end
    FI ~~~ TR
```

**说明**：

- FlashInfer 的键一段一段地写在路径上，哪一段变了就在哪一层分叉，旧目录留在磁盘上不删；
- Triton 的五样东西揉进一个哈希，从目录名看不出是哪一样变了。`triton_key()` 或 `backend.hash()` 变了，这台机器上所有 kernel 的目录名都跟着变；
- 两边都不会自动清理旧缓存，挂在持久卷上的缓存目录只增不减。FlashInfer 的 `python -m flashinfer clear-cache` 删的是 `FLASHINFER_JIT_DIR`，也就是**当前**版本、当前架构下的 `cached_ops/`，升级后留下的 `0.7.4/` 目录要自己删。

以上面的 decode 模块为例，一台 H100 上只装了 `flashinfer-python`、机器上有 `nvcc`（`pip install vllm` 装出来的就是这样），先后发生四件事：

| 事件 | 键里变的那一段 | 编译产物写到 | 重编 |
|---|---|---|---|
| 第一次服务 Llama-3-8B（bf16，head_dim 128） | 无，目录是空的 | `0.7.4/90a/cached_ops/batch_decode_…_head_dim_qk_128_…/` | 编 1 个 decode 模块 |
| 同一个环境再加一个 head_dim 256 的模型 | 模块名 | `…/90a/cached_ops/batch_decode_…_head_dim_qk_256_…/` | 只编新模块，128 的那个照用 |
| FlashInfer 升到 0.7.6 | 版本 | `0.7.6/90a/cached_ops/…` | 两个模块都重编 |
| 缓存目录挂到一台 B200 上 | 架构 | `0.7.6/100a/cached_ops/…` | 两个模块都重编 |

Table: 同一个 decode 模块在四件事之后会不会重编（FlashInfer 的缓存，路径省略前缀 `~/.cache/flashinfer/`）

B200 的 compute capability 是 (10, 0)，`_normalize_cuda_arch` 给 10.x 也加 `a` 后缀，所以目录名是 `100a`。

两种键的区别决定了失效的粒度：FlashInfer 换版本整个目录作废，同一个版本里改了一个文件只重编用到它的模块；Triton 换了编译器全部作废，同一个编译器里只有源码或参数变了的 kernel 重编。Triton 的缓存机制在[《GPU Kernel 工程（10）：Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)里讲过。

### 3. 预编译包：把 JIT 挪到构建期

`flashinfer-jit-cache` 是用 `python -m flashinfer.aot` 把一批常用的模块预先编好打成的包。「一批」是多少，由 `aot.py` 的默认配置决定：

```python title="flashinfer/aot.py：get_default_config（v0.7.6.post1）"
def get_default_config():
    """Get default AOT configuration"""
    return {
        # Note: head_dim=512 (FA2 prefill/decode, SM80+) excluded to reduce
        # space in the jit-cache wheel.
        "fa2_head_dim": [(64, 64), (128, 128), (256, 256)],
        "fa3_head_dim": [(192, 128), (128, 128), (64, 64), (256, 256)],
        "f16_dtype": [torch.float16, torch.bfloat16],
        "f8_dtype": [torch.float8_e4m3fn],
        "use_sliding_window": [False, True],
        "use_logits_soft_cap": [False, True],
        "add_comm": True,
        "add_gemma": True,
        "add_oai_oss": True,
        "add_moe": True,
        "add_act": True,
        "add_misc": True,
        "add_xqa": True,
    }
```

**说明**：

- attention 模块按 head_dim × 数据类型 × 滑动窗口 × soft cap 做笛卡儿积，每一格一个 `.so`；`add_misc` 把 `norm`、`sampling`、`rope` 等不带模板参数的模块也编进去；
- 第一行注释写了取舍：head_dim 512 的 FA2 kernel 没有预编，**为了让 jit-cache 的 wheel 小一点**。假设部署一个 head_dim 为 512、走 FlashInfer FA2 的模型，装了 jit-cache 也还是要在第一次调用时现编；设了 `FLASHINFER_DISABLE_JIT` 的话直接报错。

这些包在 FlashInfer 的 GitHub Release 里的大小，拿 0.6.18（2026-08-28）和 0.7.6.post1（2026-12-04）比：

| 包 | 0.6.18 | 0.7.6.post1 | 按什么分包 |
|---|---:|---:|---|
| `flashinfer-python` | 17.5 MiB | 92.4 MiB | 不分：`py3-none-any` |
| jit-cache（x86_64，cu130） | 一个包，969.1 MiB | 6 个 provider 包，共 1531.3 MiB | CUDA 版本 × CPU 架构，0.7.x 再按 GPU 架构拆 |
| 其中 H100 用得上的 | 969.1 MiB | `sm90a`：329.3 MiB | |
| `flashinfer-cubin` | 1492.6 MiB | 1696.6 MiB | 不分：cubin 与 CUDA 工具包版本无关 |

Table: FlashInfer 各包的大小（GitHub Release 资产，1 MiB = 2²⁰ 字节）

**按 GPU 架构拆包是为了少下载**：0.6.18 的 jit-cache 里，每个 `.so` 为 6 个架构各带一份机器码，一台 H100 的机器要把另外 5 份也下载下来。拆开以后，`flashinfer download-kernels --sm sm90a` 只装 H100 要的那一个，从 969.1 MiB 降到 329.3 MiB；vLLM 的镜像不知道会跑在什么卡上，仍然装全部 6 个。

打开 `sm90a` 包里 `sampling` 模块的 `.so`，和在 H100 上本机 JIT 编出的那一份放在一起比：

![同一个 sampling 模块的两份 .so：jit-cache 包里的预编译版与 H100 上本机 JIT 的目录](/img/in-post/dependencies-build-and-delivery-sampling-two-so.svg)

**说明**：

- **预编译版只带一个架构的机器码**：`sm90a` 包里的 fatbin 只有 sm_90，984,696 字节；`sm80` 包里同名的那一份只有 sm_80，883,960 字节。684 个这样的 `.so`，这就是 `sm90a` 一个包 329.3 MiB 的来历；
- **本机 JIT 也只为本机的 GPU 编**：`CompilationContext` 读 `torch.cuda.get_device_capability()`，H100 是 (9, 0)，规范成 `90a`，`nvcc` 的参数是 `-gencode=arch=compute_90a,code=sm_90a`。目录名里的 `90a` 就是这么来的，所以同一个缓存目录挂到 B200 的机器上用不上；
- 两份 `.so` 都不依赖 `libtorch.so` 和 `libpython`，依赖表里只有 CUDA 运行库和 C / C++ 标准库：FlashInfer 用 TVM FFI 加载它们，不经 CPython 的扩展接口，这一点第五章第 1 节还会用到；
- 右边的目录就是 `build_and_load` 读写的那些路径。三个 `.cuda.o` 是三个源文件各编出的目标文件，ninja 下次比较它们和源文件的时间戳，决定要不要重编。

### 4. JIT 的代价：启动时间、缓存与可复现性

#### 4.1 首次启动时间

JIT 的时间花在第一次调用上，而推理引擎的第一次调用通常在启动阶段的预热里。vLLM 对 DeepGEMM 专门做了一次预热，`vllm/envs.py` 里 `VLLM_DEEP_GEMM_WARMUP` 的注释写明了代价：

```python title="vllm/envs.py：VLLM_DEEP_GEMM_WARMUP 的说明（v0.35.0，节选）"
# DeepGemm JITs the kernels on-demand. The warmup attempts to make DeepGemm
# JIT all the required kernels before model execution so there is no
# JIT'ing in the hot-path. However, this warmup increases the engine
# startup time by a couple of minutes.
```

编译的时间不会消失，只能挪地方；缓存命中，或者装了预编译包，才真的省下来：

![JIT 的编译时间落在哪里：四种情况（长度是示意）](/img/in-post/dependencies-build-and-delivery-jit-when.svg)

默认值是 `relax`：挑一部分形状预热，不保证覆盖全部。

#### 4.2 缓存目录要有地方放

第二章的四类缓存默认都在 `$HOME` 下。容器每次重建都是一个空的 `$HOME`，每次都从头编。常见的做法是把缓存目录挂到持久卷上，或者像 SGLang 那样把它们收到一个目录里，整个挂载。挂载要注意两点：

- 路径里有版本号和架构（FlashInfer），换了版本或换了卡型，挂进来的旧缓存不会被误用，但也用不上；
- 多个进程同时编同一个模块时靠文件锁（FlashInfer 的 `lock_path`）互斥，挂载的存储要支持文件锁。

#### 4.3 不同机器上编出的二进制不同

预编译包里的二进制，是 FlashInfer 发布时用固定的 CUDA 版本编的；现场编出来的，取决于用户机器上的 `nvcc`。两台机器装同一个 vLLM、同一个 `flashinfer-python`，一台有预编译包，一台靠本地 `nvcc` 现编，跑的就不是逐位相同的机器码。

- 正常情况下，数值仍在容忍度内；
- 排查「只在某台机器上出现」的问题时，要问一句：这个 kernel 是从哪个目录加载的；
- 想消掉这个变量，设 `FLASHINFER_DISABLE_JIT=1`：只允许预编译的二进制，缺了就报错，而不是悄悄编一个。

### 5. 练习：看 FlashInfer 的 wheel 里带了什么

在任何一台装了 Python 的机器上（不需要 GPU）下载 `flashinfer-python` 的 wheel，按文件类型统计，看 JIT 需要的源码和头文件占了多少，有没有一个 `.so`：

```python title="练习：统计 flashinfer-python 0.7.6.post1 wheel 的内容"
import collections
import pathlib
import subprocess
import sys
import zipfile

out = pathlib.Path("fi-wheel")
subprocess.run(
    [sys.executable, "-m", "pip", "download", "flashinfer-python==0.7.6.post1",
     "--no-deps", "-d", str(out)],
    check=True,
)
whl = next(out.glob("flashinfer_python-0.7.6.post1-*.whl"))
print(whl.name, whl.stat().st_size, "bytes")

count = collections.Counter()
size = collections.Counter()
top = collections.Counter()
with zipfile.ZipFile(whl) as z:
    for info in z.infolist():
        if info.is_dir():
            continue
        suffix = pathlib.PurePosixPath(info.filename).suffix or "(none)"
        count[suffix] += 1
        size[suffix] += info.file_size
        parts = info.filename.split("/")
        if len(parts) > 3:
            top["/".join(parts[:3])] += info.file_size

for suffix, n in count.most_common(10):
    print(f"{suffix:10s} {n:6d} files {size[suffix] / 2**20:8.2f} MiB")
print("largest directories:")
for d, s in top.most_common(8):
    print(f"  {d:45s} {s / 2**20:8.2f} MiB")
```

在一台没有 GPU 的 Intel Mac 上统计的输出（`pip download` 的进度行已删去）：

```text title="统计 flashinfer-python 0.7.6.post1 wheel 的输出"
flashinfer_python-0.7.6.post1-py3-none-any.whl 96869432 bytes
.cu          5307 files   417.64 MiB
.py          3677 files   117.04 MiB
.h           2871 files    26.52 MiB
.cuh          781 files    70.95 MiB
.hpp          352 files    17.88 MiB
.inl          144 files     1.73 MiB
(none)        115 files     2.26 MiB
.json          63 files     9.59 MiB
.jinja         56 files     0.14 MiB
.md            29 files     0.36 MiB
largest directories:
  flashinfer/data/csrc                            432.89 MiB
  flashinfer/data/cutlass                          26.47 MiB
  flashinfer/moe_ep/kernel_src                     19.80 MiB
  flashinfer/data/cccl                             19.32 MiB
  flashinfer/fused_moe/backends                    17.99 MiB
  flashinfer/cake_vsa_sm90_backend/csrc            17.67 MiB
  flashinfer/cake_gdp_backend/csrc                 17.34 MiB
  flashinfer/experimental/b12x                     11.76 MiB
```

**说明**：

- 92.4 MiB 的包里没有一个 `.so`。解压后最大的是 `.cu`：5307 个文件、417.6 MiB，几乎都在 `flashinfer/data/csrc/` 下。其中 `cake_sampling/generated/` 这样的目录装的是脚本生成的 kernel，每种形状一份源码，所以又多又大，压缩率也高；
- 编译还要另一批文件：这些 `.cu` 会 `#include` CUTLASS 和 [CCCL](# "tip: CUDA Core Compute Libraries，NVIDIA 的 CUDA C++ 基础库合集（Thrust、CUB、libcudacxx），以头文件形式提供。")，两者的头文件占 45.8 MiB，也随包带上；
- 源码、头文件和本机的 `nvcc`、`ninja` 合起来才能 JIT。只装这个包、机器上没有 CUDA 工具包时，vLLM 的 `has_flashinfer()` 返回假（第三章第 2 节）。

再用同样的办法打开 `flashinfer-jit-cache-sm90a` 的 wheel（在 FlashInfer v0.7.6.post1 的 GitHub Release 里，329.3 MiB），就能找到预编译好的 `jit_cache/sampling/sampling.so`。

### 6. 小结

- FlashInfer 加载一个模块先找 jit-cache 包里覆盖本机架构的 `.so`，没有就拿文件锁、用 ninja 和 `nvcc` 编进 `~/.cache/flashinfer/<版本>/<架构>/`；它没有源码的 kernel 从 `flashinfer-cubin` 取或现场下载；
- FlashInfer 把版本号和架构写进路径、把模板参数写进模块名；Triton 把编译器自身、源码、架构、选项算成一个哈希；
- 预编译包是 JIT 的缓存预热，集合由默认配置决定，为了包体积会故意漏掉一些组合；0.7.x 按 GPU 架构拆包，一台 H100 只要下载 329.3 MiB；
- JIT 的代价：编译时间只能在启动和第一批请求之间挪动；缓存要有地方放、能共享；本地 `nvcc` 让二进制随机器而变，`FLASHINFER_DISABLE_JIT` 可以禁止它。

## 五、ABI、架构列表与包体积

> **vLLM 的 PyPI wheel 只有一个文件，为什么能装在 Python 3.11 到 3.14 上？v0.28.0 的 wheel 里为什么还要带五份 DeepGEMM 的 `_C`？[^q4]**

### 1. 一个 `.so` 要和 Python、libtorch、CUDA 对齐

[ABI](# "tip: Application Binary Interface，二进制接口：编译好的 .so 之间调用时对符号名、对象布局、调用约定的约定。ABI 变了，旧的 .so 就不能直接加载。") 是二进制之间的约定。一个装进 vLLM 环境的 `.so` 要同时和 Python、libtorch、CUDA 对上：

#### 1.1 vLLM 环境里各类 `.so` 的情况

| 产物 | Python ABI | libtorch ABI | CUDA |
|---|---|---|---|
| `_C_stable_libtorch`、`_moe_C_stable_libtorch` | `abi3`：一份给 CPython 3.8 及以后 | stable ABI：只用 PyTorch 2.11 已有的 C 接口，PyTorch ≥ 2.11 都能加载 | 用 CUDA 13.2 编；`CUDA_ARCHS` 里的每个架构一份机器码 |
| `_vllm_fa2_C`、`_vllm_fa3_C` | `abi3` | stable ABI | FA2 为 8.0 编并带 PTX；FA3 只为 9.0a 编 |
| `deep_gemm/_C_extension` | `abi3` | stable ABI | 扩展本身不含 kernel；kernel 在运行时用本机 `nvcc` 编 |
| 对照：v0.28.0 的 `deep_gemm/_C.cpython-3XX` | 每个 CPython 一份，共 5 份 | 不稳定：直接用 libtorch 的 C++ 接口 | 同上 |
| `flashinfer_jit_cache` 里的 `.so` | 包是 `cp39-abi3`；`.so` 用 TVM FFI 加载，不经 CPython 扩展接口 | 不依赖 libtorch | 按 CUDA 版本分包（`+cu130`） |
| `flashinfer` 的 JIT 产物 | 同上 | 不依赖 libtorch | 用本机 `nvcc`，只为本机 GPU 编 |

Table: vLLM v0.35.0 部署里各类 .so 与 Python、libtorch、CUDA 的对齐方式

**说明**：

1. **Python ABI**：vLLM 的扩展用 `USE_SABI` 编，只调用 CPython 的稳定子集（limited API），构建 wheel 时加 `--py-limited-api=cp38`，打成 `cp38-abi3`，一份文件给所有 Python 版本用；
2. **libtorch ABI**：vLLM 的扩展只用 PyTorch 2.11 就有的 C 接口（stable ABI），所以同一份二进制配 2.11 以后的任何版本都行，怎样写这样的扩展见[《算子接入》](/operator-integration-pytorch-and-vllm.html#2-stable-abipytorch-升级后不用重编)。vLLM 仍然钉 `torch==2.14.0`，因为 Python 层的代码没有这样的承诺（[《算子库的分层与归属》](/operator-library-layering-and-ownership.html#5-框架与引擎精确版本加-stable-abi-审计)）；
3. **CUDA**：二进制里的 GPU 机器码按架构编译，运行时要找到和当前 GPU 匹配的一份；同时它链接的 CUDA 运行库要和用 `nvcc` 编译时的大版本一致。vLLM v0.35.0 的 PyPI wheel 用 CUDA 13.2 编；0.32.0 是最后一个还提供 CUDA 12.9 版本（`+cu129` 后缀，在 vLLM 自己的 wheel 索引上）的发布。

DeepGEMM 正好走过从「处处是例外」到「Python 与 libtorch 都稳定」的路：

- v0.28.0：它的绑定用了 CPython 的私有接口，只能为 5 个 Python 版本各编一份，还要在 vLLM 的 ABI 审计里开白名单；
- 2026-10-06（[#48962](https://github.com/vllm-project/vllm/pull/48962)）：改用 CPython 的稳定子集，五份合成一份；
- 之后又换成 stable ABI，从白名单上去掉。

#### 1.2 怎样从二进制里看出它绑定了什么

看每个 `.so` 里的两张表：

- **依赖表**（ELF 的 `DT_NEEDED` 项）：这个 `.so` 要求先载入哪些库，例如 `libtorch.so`、`libcudart.so.13`；
- **未定义符号表**：这个 `.so` 调用了、但自己没有定义的函数和变量。`dlopen` 时动态链接器逐个到已载入的库里找，有一个找不到，`import` 就失败。

在 Linux 上用 binutils 的两条命令就能看这两张表：

```bash title="查看一个扩展 .so 的依赖表与未定义符号"
unzip -j vllm-0.35.0-cp38-abi3-manylinux_2_28_x86_64.whl \
    'vllm/third_party/deep_gemm/_C_extension.abi3.so'
readelf -d _C_extension.abi3.so | grep NEEDED
nm -D --undefined-only _C_extension.abi3.so | c++filt | grep -E 'at::|c10::|aoti_torch'
```

把 vLLM 0.28.0 和 0.35.0 两个 wheel 里的 DeepGEMM 扩展取出来，统计这两张表（用 Python 的 pyelftools 读，未定义符号按名字前缀归类）：

![DeepGEMM 扩展改成 stable ABI 前后的依赖与未定义符号，以及一个 C++ 修饰名的拆解](/img/in-post/dependencies-build-and-delivery-symbols.svg)

**说明**：

- **C++ 符号名里编码了参数类型**。C++ 允许同名函数重载，编译器把命名空间、函数名、每个参数的类型都编进符号名，这叫[修饰名](# "tip: name mangling：C++ 编译器把函数的命名空间、名字和参数类型编码成一个唯一的链接符号。c++filt 可以把它还原成可读的声明。")。图下方那个符号里，`2at`、`4_ops`、`7reshape`、`4call` 前面的数字是后面名字的长度，`RK` 表示 const 引用；
- 所以 PyTorch 只要改了 `at::_ops::reshape::call` 任何一个参数的类型，这个符号名就变了。按旧版编出来的扩展在 `dlopen` 时找不到它，报 `undefined symbol: _ZN2at4_ops7reshape4call…`。左边有 64 个这样的符号，每一个都把它钉在编译时的那个 PyTorch 版本上；
- 右边一个 libtorch C++ 符号都没有，取而代之的是 85 个 `aoti_torch_*` / `torch_*` 这样的 C 函数。C 函数没有修饰名，`aoti_torch_get_strides` 在 PyTorch 2.11 到 2.14 里都叫这个名字，PyTorch 承诺保留它们，**这就是 stable ABI 在二进制层面的样子**；
- CPython 这一层同理：左边用了 130 个 CPython 符号，其中 `_PyType_Lookup`、`_PyThreadState_UncheckedGet` 这类下划线开头的私有接口不在稳定 ABI 里，CPython 的小版本之间可以改，所以每个版本要各编一份；右边只剩 19 个，都在稳定子集里；
- vLLM 自己的 `_C_stable_libtorch` 更干净：10 个依赖，1 个 CPython 符号（`PyModule_Create2`），0 个 libtorch C++ 符号，88 个 C 函数。

v0.28.0 的 5 份绑定放在同一个目录里，Python 靠文件名后缀挑：3.12 先找 `.cpython-312-x86_64-linux-gnu.so`，再找 `.abi3.so`。v0.35.0 里每个扩展只有一个 `.abi3.so`，每个版本的解释器都用它。

**剩下的例外只在 CUDA 这一层**：DeepGEMM 的 kernel 仍然在运行时编译。`deepgemm.cmake` 留了一条 TODO：把 kernel 也改成 AOT，「drop the vendored CUTLASS/CCCL headers and the CUDA-toolkit-at-runtime requirement」。

#### 1.3 CI 怎样拦住不稳定的 ABI

vLLM 在三个地方写着 PyTorch 的版本，作用各不相同：

| 位置 | 写法 | 作用 |
|---|---|---|
| `requirements/cuda.txt` | `torch==2.14.0` | 安装时：pip 装这个版本 |
| `pyproject.toml` 的 `[build-system]` | `"torch == 2.14.0"` | 构建时：在这个版本上编译扩展 |
| `CMakeLists.txt` | `set(TORCH_SUPPORTED_VERSION_CUDA "2.14.0")` | 构建时：版本不等就打 `WARNING`（夜间版除外） |

Table: vLLM v0.35.0 写 PyTorch 版本的三个地方

这三处管的是版本号。编出来的 `.so` 有没有用不稳定的接口，由 `.buildkite/check-torch-abi.py` 在 CI 里逐个检查，还没迁完的列在一张白名单上：

```python title=".buildkite/check-torch-abi.py：还没迁到 stable ABI 的白名单（v0.35.0）"
# Temporary allowlist of extensions not yet on the stable ABI.
# Shrink and remove over time.
ALLOWED_UNSTABLE_LIBRARIES: tuple[str, ...] = (
    # ROCm-only legacy extensions. Most ROCm ops have moved to
    # _C_stable_libtorch, but these two modules still bind libtorch directly.
    "_C.abi3.so",
    "_rocm_C.abi3.so",
)
```

**说明**：

- 名单只剩两项，都是 ROCm 的旧扩展。DeepGEMM 迁完之后就从名单里去掉了；
- 检查失败有两种信息：`torch-unstable libraries outside ALLOWED_UNSTABLE_LIBRARIES` 是新扩展用了不稳定的接口，要改写；`stale ALLOWED_UNSTABLE_LIBRARIES entries` 是某个扩展已经迁完，要从名单里删掉。所以名单只会缩短。

### 2. 架构列表：两次取交集

#### 2.1 架构的编号

GPU 的机器码按「架构」区分。NVIDIA 给每一代 GPU 一个计算能力编号（compute capability），写成「主版本.次版本」，编译器里写成去掉点的 `sm_XY`：

| 编号 | 代表 GPU |
|---|---|
| 7.5 | T4 |
| 8.0 | A100 |
| 8.6 | A10、RTX 30 系列 |
| 8.9 | L4、L40、RTX 40 系列 |
| 9.0 | H100、H200 |
| 10.0 | B200 |
| 12.0 | RTX 50 系列 |

Table: 本文用到的计算能力编号（vLLM 0.35.0 x86_64 发布列表里的 7 项）

#### 2.2 `nvcc` 为每个架构编一份机器码

`nvcc` 编一个 `.cu` 时把它拆成两半：CPU 上执行的主机代码交给 `g++`；GPU 上执行的 kernel 先编成 [PTX](# "tip: Parallel Thread Execution，NVIDIA 的虚拟指令集，不对应任何一块具体的 GPU。驱动可以在运行时把 PTX 编成当前 GPU 的机器码。")，再由 `ptxas` 编成某一代 GPU 的机器码 [SASS](# "tip: GPU 真正执行的机器指令，按架构（sm_90 等）编译。")。为几个架构编，就重复几次；所有 SASS（和要保留的 PTX）打成一个包，叫 fatbin，链接进 `.so` 的 `.nv_fatbin` 段。每一份由一条 `-gencode` 参数决定：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：nvcc 把一个 .cu 编进 .so 的过程（以 layernorm_kernels.cu 为例）
flowchart TB
    CU["<b>layernorm_kernels.cu</b><br/>• 主机代码：检查参数、启动 kernel 的 C++<br/>• 设备代码：__global__ 的 rms_norm kernel"]
    H["<b>主机部分</b><br/>• g++ 编成 x86_64 指令<br/>• 进 .so 的 .text 段"]
    P["<b>PTX：compute_XY</b><br/>• 虚拟指令集，每个架构生成一次"]
    SS["<b>SASS：sm_XY</b><br/>• ptxas 编成这一代 GPU 的机器码<br/>• 来自 -gencode arch=compute_90,code=sm_90"]
    FB["<b>fatbin</b><br/>• 7 份 SASS，按需再加 PTX<br/>• 进 .so 的 .nv_fatbin 段"]
    CU --> H
    CU --> P
    P --> SS
    SS --> FB
    P -- "+PTX 时整份保留" --> FB
```

#### 2.3 运行时按编号挑哪一份

运行时 CUDA 按 GPU 的编号在 fatbin 里挑：

1. **SASS 只在同一主版本、次版本不低于它的 GPU 上跑**：`sm_80` 能在 8.0、8.6、8.9 上跑，不能在 9.0 上跑。`cmake/utils.cmake` 的注释写的是「SASS binary compatibility is only forward compatible within the same major version」；
2. **PTX 能在编号不低于它的任何 GPU 上跑**：驱动在第一次加载时把它现编成当前 GPU 的 SASS，结果写进第二章说的第四类缓存（CUDA 驱动的 PTX 缓存）；
3. **带后缀的是专用版本**：`9.0a` 用得上 Hopper 独有的指令，只能在 9.0 上跑；`10.0f`（CUDA 12.9 起）覆盖 10.x 这一族。

把这几条规则放到四块卡上：

![同一块 GPU 在三种编法的 kernel 里能不能找到能跑的机器码](/img/in-post/dependencies-build-and-delivery-arch-pick.svg)

挑不到就报 `no kernel image is available for execution on the device`。

#### 2.4 vLLM 为哪些架构编：两次取交集

第一次取交集得到整个 wheel 的 `CUDA_ARCHS`，第二次由每个 kernel 拿自己的列表再取一次：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：vLLM v0.35.0 的 PyPI wheel 为哪些 GPU 架构编译
flowchart TB
    R["<b>TORCH_CUDA_ARCH_LIST（发布流水线给的）</b><br/>• x86_64、CUDA 13.2：7.5 8.0 8.6 8.9 9.0 10.0 12.0<br/>• 顶层的 +PTX 被忽略"]
    S["<b>CUDA_SUPPORTED_ARCHS</b><br/>• CMakeLists.txt 按 nvcc 的版本给出<br/>• CUDA 13.0 到 13.3：7.5、8.0、8.6、8.7、8.9、9.0、10.0、11.0、12.0"]
    C["<b>CUDA_ARCHS = 两者的交集</b><br/>• 7.5、8.0、8.6、8.9、9.0、10.0、12.0<br/>• 为空就报错：Set TORCH_CUDA_ARCH_LIST for your GPU"]
    K["<b>每个 kernel 自己的架构列表，再取一次松交集</b><br/>• 通用 kernel：CUDA_ARCHS 全部<br/>• Machete、CUTLASS 的 sm90 scaled_mm：9.0a<br/>• FA2：8.0+PTX；FA3：只有 sm90 的源文件"]
    F["<b>按源文件设置 gencode</b><br/>• 每个 .cu 只为自己需要的架构编译"]
    R --> C
    S --> C
    C --> K
    K --> F
```

**说明**：

- 发布用的列表写在 `.buildkite/release-pipeline.yaml`，注释说它「following PyTorch RELEASE.md」，并解释了 8.6、8.9 为什么在里面（Ampere 覆盖、Marlin 的 FP8）；Orin（8.7）、Thor（11.0）只在 aarch64 的列表里；
- 「松交集」（`cuda_archs_loose_intersection`）对目标列表里的每个架构，取 kernel 列表里不超过它、且主版本相同的最高一项；kernel 列表里标了 `+PTX` 的项不受主版本限制，因为 PTX 可以在更新的 GPU 上现编。带 `a` / `f` 后缀的项先按基础版本精确匹配；
- 一块 H100 上实际运行的，是通用 kernel 的 sm_90 机器码，加上 Hopper 专用 kernel 的 sm_90a 机器码。

#### 2.5 手算一次：`scaled_mm_c2x` 编哪几份

`CMakeLists.txt` 给它的列表是 `7.5;8.0;8.7;8.9+PTX`，和 `CUDA_ARCHS` 的 7 项逐个对：

| `CUDA_ARCHS` 里的目标 | kernel 列表里不超过它的项 | 取哪一项 | 理由 |
|---|---|---|---|
| 7.5 | 7.5 | 7.5 | 精确匹配 |
| 8.0 | 7.5、8.0 | 8.0 | 7.5 主版本不同，排除 |
| 8.6 | 7.5、8.0 | 8.0 | 8.7、8.9 都比 8.6 大 |
| 8.9 | 7.5、8.0、8.7、8.9 | 8.9 | 最高一项 |
| 9.0 | 7.5、8.0、8.7、8.9 | 8.9 | 8.x 与 9.0 主版本不同，只有带 `+PTX` 的 8.9 可以跨过去 |
| 10.0 | 同上 | 8.9 | 同上 |
| 12.0 | 同上 | 8.9 | 同上 |

Table: scaled_mm_c2x 的架构列表与 CUDA_ARCHS 取松交集（vLLM v0.35.0 CMakeLists.txt 与 cmake/utils.cmake）

去重后是 `7.5;8.0;8.9+PTX`，再减去已经用 CUTLASS 3.x 编过的架构（9.0a 等，和这三项不重叠），最终给 `scaled_mm_c2x.cu` 的参数是 `sm_75`、`sm_80`、`sm_89` 三份 SASS 加一份 `compute_89` 的 PTX。8.7 这一项没有用上：x86_64 的目标里没有 8.7。

#### 2.6 多一个架构，wheel 大多少

发布流水线里的列表和注释：

```yaml title=".buildkite/release-pipeline.yaml：发布 wheel 的架构列表（vLLM v0.35.0，节选）"
  # for CUDA >=13, sm_100+ targets have family specifiers (see CMakeLists.txt)
  # so targets like 10.3 and 12.1 are automatically supported with this list
  CUDA_ARCH_X86: "7.5 8.0 8.6 8.9 9.0 10.0 12.0"
  # aarch64-only targets: Orin (8.7), Thor (11.0, CUDA 13+)
  CUDA_ARCH_AARCH64: "8.0 8.7 8.9 9.0 10.0 11.0 12.0"
```

**架构列表里每多一项，所有通用 kernel 就多一份机器码，编译时间和 wheel 都跟着涨**。这在 wheel 里可以直接量出来：读每个 `.so` 的 `.nv_fatbin` 段，把里面的条目按类型和架构号加起来（用 pyelftools 读 PyPI 上的 vLLM 0.35.0 x86_64 wheel）：

![架构列表与 fatbin 大小：_C_stable_libtorch 每个架构的字节数，以及三个扩展 .so 的组成](/img/in-post/dependencies-build-and-delivery-fatbin.svg)

**说明**：

- `_C_stable_libtorch` 的 88.4 MiB 里，fatbin 占 57.0 MiB（64.5%），主机代码（`.text` 段）只有 12.2 MiB。发布列表里 7 个架构的 SASS 共 45.5 MiB，**平均每个架构 6.5 MiB**：列表多加一个架构，这一个 `.so` 就大约多这么多；
- PTX 只有 `compute_80`、`compute_89`、`compute_90` 三种，正好对上带 `+PTX` 的那几个 kernel 列表：Marlin 的 `8.0+PTX`、`9.0+PTX`，以及上面手算出的 `scaled_mm_c2x` 的 `8.9+PTX`。`compute_89` 只有 1 个条目，就是 `scaled_mm_c2x.cu` 这一个文件；
- 条目数近似等于「为这个架构编了几个 `.cu`」：sm_90 有 92 个，sm_86 有 56 个，各个 kernel 自己的架构列表不同，数目就不同。字节数是 fatbin 里存放的大小，vLLM 在 CUDA 13 上给 `nvcc` 加了 `--compress-mode=size`，条目压缩存放；
- **FA2 整个扩展只为 8.0 编**：fatbin 里只有 sm_80 的 SASS（16.6 MiB）和 compute_80 的 PTX（16.1 MiB）。按上面的规则 1，sm_80 的 SASS 在 H100（9.0）、B200（10.0）上不能用，这两种卡上如果走到 FA2，只能靠规则 2 由驱动把 PTX 现编，时间花在第一次加载上，结果写进驱动的 PTX 缓存；
- FA3 只有 sm_90 的 SASS（16.3 MiB），没有 PTX，在 9.0 以外的 GPU 上没有可用的机器码。它最大的一块反而是主机代码：`.text` 段 28.6 MiB。

PTX 能兜底，为什么不给每个 kernel 都留一份？因为占体积。vLLM 只给少数 kernel 留，发布列表里写的 `+PTX` 会被忽略，真正需要的在那个 kernel 自己的架构列表里加。

### 3. 包体积的账

wheel 大小有硬上限。`.buildkite/check-wheel-size.py` 在 CI 里检查每个 wheel：

```python title=".buildkite/check-wheel-size.py：wheel 大小上限（vLLM v0.35.0，节选）"
# Read the VLLM_MAX_SIZE_MB environment variable, defaulting to 500 MiB
# Note that we have 800 MiB quota, please use it wisely.
# See https://github.com/pypi/support/issues/6326 .
# Please also sync the value with the one in Dockerfile.
VLLM_MAX_SIZE_MB = int(os.environ.get("VLLM_MAX_SIZE_MB", 500))
```

超过就失败，并打印 wheel 里最大的 10 个文件。把这一章的数字放在一起：

| 项 | 大小 | 说明 |
|---|---:|---|
| PyPI 给 vLLM 的单文件配额 | 800 MiB | 注释里的数字 |
| CI 的上限 | 500 MiB | `VLLM_MAX_SIZE_MB` 默认值 |
| vLLM 0.35.0 x86_64 wheel | 204.9 MiB | 7 个架构 |
| 其中 FA2 + FA3 | 57.5 MiB | 按 commit 构建进来 |
| FlashInfer 0.7.6.post1 的 jit-cache（cu130，x86_64） | 1531.3 MiB | 6 个 provider 包之和；不在 PyPI，放在 GitHub Release 与 `flashinfer.ai/whl` |
| FlashInfer 0.7.6.post1 的 cubin | 1696.6 MiB | 同上 |

Table: 包体积的账（vLLM v0.35.0、FlashInfer v0.7.6.post1）

**说明**：

1. **体积的大头是按架构、按模板参数展开的 kernel**。vLLM 压体积靠三件事：每个 kernel 只为需要的架构编（上一节）；`--compress-mode=size` 压缩存放；DeepGEMM、MSA 这类不编，留给运行时 JIT；
2. **FlashInfer 选了另一种分法**：PyPI 上的主包只放源码（92.4 MiB），按模板参数展开的二进制放进按 CUDA 版本、GPU 架构分开的预编译包，体积超过 PyPI 配额也没关系，因为它不在 PyPI 上；
3. 这两种分法的代价落在不同的人身上：vLLM 的做法让 `pip install vllm` 的用户拿到即用的 FlashAttention；FlashInfer 的做法让 `pip install` 的用户要么有 `nvcc` 现编、要么再执行一次 `vllm download-kernels`。

架构列表和模板参数怎样影响体积，看 vLLM 自己三个多月里（0.28.0 到 0.35.0）的变化最直观：

![vLLM 0.28.0 到 0.35.0 各版 x86_64 wheel 的大小，以及 0.33.0 之后变小的原因](/img/in-post/dependencies-build-and-delivery-wheel-size.svg)

0.33.0 之前随着新 kernel 加入总体上一路上涨，涨到 320.8 MiB；之后两版降到 204.9 MiB，少了 36%。主要是三类改动，正好各对应一个影响体积的因素：

| 改动 | 动的是什么 | 省了多少（PR 里的测量） | 代价 |
|---|---|---|---|
| FlashAttention 也加 `--compress-mode=size`（[#65518](https://github.com/vllm-project/vllm/pull/65518)） | 每份机器码的存放方式 | wheel 小约 82 MB；FA2 的 fatbin 从 297.2 MB 变成 63.3 MB | 加载时要解压：B300 上 4.4 MB 的一份从 12.7 ms 变成 14.6 ms |
| Marlin 不再单独编 sm_120（[#65540](https://github.com/vllm-project/vllm/pull/65540)） | 架构列表 | 两个扩展共小 10.6 MB（只为 8.0、9.0、12.0 编时） | 编号 12.x 的卡上由驱动把 PTX 现编，冷缓存时启动慢约 5 到 9 秒（在 GB10 上测得） |
| FA2 去掉「追加 KV」的那一半实例（[#68348](https://github.com/vllm-project/vllm/pull/68348)） | 模板参数 | 少 864 个 kernel；wheel 从 229.32 MiB 到 201.20 MiB | vLLM 没有用到这个功能，直接调用会报错 |

Table: vLLM 0.33.0 到 0.35.0 之间三处压缩 wheel 体积的改动

**说明**：

- 第一处最划算：kernel 一个没少，#65518 逐个比对了 FA2 的 2904 个和 FA3 的 1333 个 kernel，机器码与压缩前完全相同。原因只是 FlashAttention 的编译选项没有继承 vLLM 的，漏了这个参数。**按 commit 构建进来的库，编译选项也要逐项核对**；
- 第二处是上一节规则 2 的直接应用：有 PTX 兜底，就可以不为某个架构单独编，把体积换成第一次加载的时间；
- 第三处说明模板参数是乘法：FA2 的 `Append_KV` 是一个布尔参数，去掉它的一个取值，`flash_fwd_splitkv_kernel` 就少一半实例，编译时间也从 407.5 秒降到 220.2 秒。

### 4. 小结

- 一个 `.so` 要同时对上 Python ABI、libtorch ABI 和 CUDA（工具包版本与 GPU 架构）；落到二进制上是依赖表和未定义符号表：stable ABI 的扩展只引用 C 函数；DeepGEMM 的扩展从 64 个带参数类型的 libtorch C++ 符号减到 0，五份 `.so` 合成了一份；
- `nvcc` 为每个架构编一份 SASS，按需加一份 PTX，打成 fatbin；SASS 只在同一主版本内向上兼容，PTX 可由驱动现编；
- 架构列表是发布列表与 `CUDA_SUPPORTED_ARCHS` 的交集，再与每个 kernel 自己的列表取松交集；`_C_stable_libtorch` 每个架构的 SASS 平均 6.5 MiB；
- vLLM 的 wheel 有 500 MiB 的 CI 上限，靠压缩存放、少编架构、少编模板实例从 320.8 MiB 降到 204.9 MiB；FlashInfer 把预编译的二进制移出 PyPI；

## 六、常见的构建与加载错误

> **启动 vLLM 时报 `undefined symbol`、调用 kernel 报 `no kernel image is available`，各是哪一层没对上，怎么查？[^q5]**

### 1. 先看错误出在哪一步

第五章讲的 ABI 和架构列表，任何一处没对上都会出错，只是出错的时刻不同。按第二章第 2 节那七步，先看错误出在哪一步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：构建与加载错误按出错的步骤分诊（vLLM v0.35.0）
flowchart LR
    Q{"错误出在哪一步"}
    B["<b>构建：cmake 配置与编译</b><br/>• nvcc not found<br/>• No supported CUDA architectures<br/>• WARNING：Pytorch version 2.14.0 expected"]
    I["<b>导入：启动 vLLM，载入 CUDA 平台</b><br/>• undefined symbol：.so 与 libtorch 或 CPython 对不上<br/>• 找不到 libcudart.so.13：CUDA 大版本对不上"]
    C["<b>第一次调用 kernel</b><br/>• no kernel image：fatbin 里没有这块 GPU 能用的机器码<br/>• MissingJITCacheError：禁止了 JIT 又缺预编译"]
    N["<b>不报错，但没用上</b><br/>• has_flashinfer() 为假，后端换了<br/>• FlashInfer 的预编译包版本不符，被忽略<br/>• DeepGEMM 扩展导入失败，只打一行 INFO<br/>• _moe_C_stable_libtorch 导入失败被吞掉"]
    Q -- "cmake 阶段失败" --> B
    Q -- "进程启动时退出" --> I
    Q -- "启动成功，第一个请求失败" --> C
    Q -- "能跑，但慢或某功能不可用" --> N
```

### 2. 导入时报 `undefined symbol`

- **症状**：启动 vLLM 时抛 `ImportError`，信息里是 `undefined symbol: _ZN…`，进程退出。扩展由 `vllm/platforms/cuda.py` 开头的 `import vllm._C_stable_libtorch` 载入，第一次用到 `current_platform` 时才执行，所以单独一句 `import vllm` 不会报错；要自查，用 `python -c "import torch, vllm._C_stable_libtorch"`。有两处更隐蔽，不会退出：
  - MoE 的扩展导入失败时，一行日志都没有，要到调用 MoE 算子时才出错；
  - DeepGEMM 的扩展导入失败时，只在 INFO 级别打一行「Vendored deep_gemm not found either」，看上去像是没装；
- **定位**：
  1. 把符号还原成声明：`echo '_ZN2at4_ops7reshape4call…' | c++filt`。`at::`、`c10::` 开头的属于 libtorch，`_Py` 开头的属于 CPython；
  2. 对版本：`python -c "import torch; print(torch.__version__)"`，和 vLLM 钉的 `torch==2.14.0` 比；
  3. 看这个 `.so` 绑定了什么：`nm -D --undefined-only <.so> | c++filt | grep -c 'at::'`。stable ABI 的扩展是 0（第五章第 1 节的图），非零说明它绑定了 libtorch 的 C++ 接口，只能配编译时的那个 PyTorch；
- **修法**：把 `torch` 换回钉住的版本；或者用当前的 `torch` 重新构建（`uv pip install -e .`）。如果是 `VLLM_USE_PRECOMPILED=1` 装的、又改过 C++ 代码，按安装文档的提示改成完整构建。

**例子**：环境里装着 vLLM 0.28.0，有人为了别的包把 `torch` 升到了另一个版本：

- `_C_stable_libtorch` 不受影响：它只用 C 函数，PyTorch 2.11 及以后的都能加载；
- 那一版的 DeepGEMM 绑定就不行了：它用了 64 个 libtorch C++ 符号，有一个变了名字，加载就失败。vLLM 只打一行 INFO，悄悄换用别的实现。

**stable ABI 的扩展跨版本没事，不代表同一个 wheel 里的每个 `.so` 都没事。** v0.35.0 的 CUDA wheel 已经没有这种扩展，但自己写的、直接用 libtorch C++ 接口的扩展还会碰到它。

### 3. 调用时报 `no kernel image is available`

- **症状**：进程起来了，第一次走到某个 kernel 时报 `no kernel image is available for execution on the device`。如果缺的是 PyTorch 自己的 kernel，更早就会有一条警告「… with CUDA capability sm_XX is not compatible with the current PyTorch installation」；
- **定位**：
  1. 查 GPU 的编号：`nvidia-smi --query-gpu=name,compute_cap --format=csv`，或 `torch.cuda.get_device_capability()`；
  2. 查二进制带了哪些架构：PyTorch 自己的看 `torch.cuda.get_arch_list()`；扩展的 `.so` 用 CUDA 工具包里的 `cuobjdump --list-elf <.so>` 列 SASS，`cuobjdump --list-ptx <.so>` 列 PTX；
  3. 套第五章第 2 节的规则：有没有同一主版本、次版本不高于它的 SASS；有没有编号不高于它的 PTX；
- **修法**：用包含这个编号的 `TORCH_CUDA_ARCH_LIST` 重新构建，或者换一个包含它的发布版本。

**例子**：一块 B300（10.3）上装 vLLM 0.32.0 的 CUDA 12.9 版本：

- 通用 kernel 能跑：有 sm_100 的机器码，按规则 1，10.3 可以用；
- Blackwell 专用的几组 kernel（FP8、FP4 的矩阵乘等）报错：它们只编了 `10.0a`，按规则 3 只能在 10.0 上跑。发布列表里没有 10.3，是为了控制体积故意跳过的；
- 换成 CUDA 13 的 wheel 就好了：这几组改编成 `10.0f`，覆盖 10.x 一族。

### 4. 版本不匹配的四种情况

| 哪一层没对上 | 症状 | 定位 | 修法 |
|---|---|---|---|
| 构建用的 PyTorch | CMake 打 WARNING「Pytorch version 2.14.0 expected for CUDA build, saw … instead」，构建继续 | `pip show torch` | 构建前装钉住的版本；否则编出的非 stable 扩展只能配这个版本用 |
| CUDA 大版本 | 导入时找不到 `libcudart.so.13` | `readelf -d <.so> | grep NEEDED` 看要的是 `.so.13` 还是 `.so.12`；`pip list | grep nvidia-cuda-runtime` | 整套换成同一个 CUDA 大版本；只能用 CUDA 12 的机器，最后一个可用的发布是 vLLM 0.32.0 的 `+cu129` 版本 |
| FlashInfer 的三类包 | 日志里有「Ignoring incompatible flashinfer-…」，首次启动特别慢 | `pip list | grep flashinfer`，看各包的版本 | 执行 `vllm download-kernels`；`FLASHINFER_DISABLE_VERSION_CHECK=1` 只是跳过检查 |
| 构建时的 nvcc 与架构列表 | CMake 报「nvcc not found」，或「No supported CUDA architectures … Set TORCH_CUDA_ARCH_LIST for your GPU」 | `which nvcc`、`nvcc --version`、`echo $TORCH_CUDA_ARCH_LIST` | 设 `CUDA_HOME` 并把 `nvcc` 放进 `PATH`；把列表改成 `CUDA_SUPPORTED_ARCHS` 里有的架构 |

Table: 版本不匹配的四种情况（vLLM v0.35.0、FlashInfer v0.7.6.post1）

**说明**：

- 「No supported CUDA architectures」的一个例子：`TORCH_CUDA_ARCH_LIST` 只写了 V100 的 `7.0`。CUDA 13.x 对应的 `CUDA_SUPPORTED_ARCHS` 最低是 7.5，没有一项不超过 7.0，松交集为空，vLLM 的 CMake 配置停在这条错误上。不设这个变量时，PyTorch 的 CMake 会探测本机 GPU 的编号作为列表；
- 这几种错误里，**最难查的是不报错的那一类**：能力探测失败、导入失败被吞、只打 INFO 日志，结果都是「换了实现」而不是「出了错」。排查性能或功能缺失时，先在启动日志里找 FlashInfer、DeepGEMM 这些库有没有真的被导入。

### 5. 装完一个包，`torch` 变成了 CPU 版

- **症状**：`python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` 打印的版本变了，第二项是 `False`；
- **定位**：安装前先用 `pip install --dry-run <包>` 看 pip 打算换掉什么。输出里出现 `torch` 的另一个版本，就是有约束冲突（第三章第 3 节）；
- **修法**：在同一条命令里写上原来的版本（如 `torch==2.14.0`），让 pip 在无解时直接报错，而不是悄悄换掉。

## 七、升级一个外部库：FlashInfer 0.7.4 → 0.7.6

回到开头的任务。按引入方式、编译时机、对齐的顺序走一遍，每一步都对照 vLLM 仓库里真实发生的事。

### 1. 要改的地方

2026-11-30 的 [#70075](https://github.com/vllm-project/vllm/pull/70075) 把 0.7.4 升到 0.7.6，改了两个文件、三处：

| 文件 | 改什么 | 为什么 | 不改会怎样 |
|---|---|---|---|
| `requirements/cuda.txt` | `flashinfer-python==0.7.6` | 钉住的版本 | |
| `requirements/cuda.txt` | `nvidia-cudnn-frontend` 从 `>=1.31.0,<1.33` 改成 `>=1.33.0` | 1.33.0 的 `graph.kda()` 多返回了结果，0.7.4 的 cuDNN 线性注意力只按三个解包，所以之前封了上限；0.7.6 按新接口写 | 装到旧的 cuDNN 前端，两边接口对不上 |
| `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py` | 十几个 kernel 名里的 `transOut` 改成 `transO` | 这个文件绕过 FlashInfer 的 Python 接口，直接按名字取 trtllm-gen 的 cubin，而新版换了命名 | 按旧名字找不到 cubin，这个模型的 BMM 用不了 |

Table: 把 FlashInfer 从 0.7.4 升到 0.7.6 要改的地方（vLLM #70075）

**说明**：

- 第一行是「改版本号」，后两行才是升级的真正工作量：**一处是依赖的依赖，一处是越过公开接口的依赖**。第二处值得警惕：Python 函数改名，调用时会报错；一张写死 kernel 名的表，要跑到对应的模型和形状才知道错了；
- 预编译包不用改。镜像里的 `flashinfer download-kernels` 读已装的 FlashInfer 版本，自动换成 0.7.6 的 cubin 和 jit-cache。

另外两处不用改，但要核对：

- `vllm/utils/flashinfer.py` 抄了一份 FlashInfer 的 cubin 下载地址 `FLASHINFER_CUBINS_REPOSITORY`，注释指向 FlashInfer 的 `cubin_loader.py`；
- jit-cache 要有能用的 CUDA 版本。FlashInfer 0.7.x 发 `cu129`、`cu130`、`cu134` 三种，`download-kernels` 在同一个大版本里取不高于 PyTorch 的 CUDA 版本的最新一种：13.0 和 13.2 都用 `cu130`，13.4 用 `cu134`。

### 2. CI 与回归测试

平时改一个文件，CI 只跑声明了依赖它的测试。FlashInfer 的版本不能这样筛：用到它的测试步骤只把 vLLM 自己的源文件列为依赖，没有列 `requirements/cuda.txt`。所以 `.buildkite/ci_config.yaml` 把 `requirements/cuda.txt` 列在 `run_all_patterns` 里，改了它就跑全部测试（按这份配置推断，没有看过实际的 CI 运行）。

测试要覆盖的面不小：v0.35.0 的 `vllm/` 下有 97 个文件导入 `flashinfer`，`tests/` 下有 49 个；FlashInfer 这边，0.7.6 比 0.7.4 多 648 个提交。

第三章说过 vLLM 绝大多数地方只探测能力，这在升级时是一个陷阱：0.7.6 如果删掉或改名了某个子模块，`has_flashinfer_*` 返回假，vLLM 就静默换用别的后端，功能测试照样通过，只有性能变了。**能力探测把「接口不兼容」变成了「性能回归」**，要靠[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)里的基准才能发现。

### 3. 上线后的第一次启动

新镜像在一台 H100 上第一次启动时：

1. `import flashinfer` 时核对版本，三类包都是 0.7.6 才会用预编译的；
2. jit-cache 里有的模块直接加载；没有的（默认配置之外的 head_dim、数据类型组合）在 `~/.cache/flashinfer/0.7.6/90a/` 里现编。挂载的持久卷上只有 0.7.4 的目录，全部用不上；
3. vLLM 预热时会跑 FlashInfer 的 autotune（逐个试候选参数，记下最快的）。结果存在 `~/.cache/vllm/flashinfer_autotune_cache/` 下，路径里同样带版本号，所以升级后要重新调一遍，启动时间再多一笔。调出来的选择变没变，按[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)的基准确认。

### 4. 升级之后：一个多编了 13.5 分钟的 kernel

#70075 合入以后，`(H100) FusedMoE Layer Kernels` 这个测试开始超时。它在 2 块 H100 上跑，整个步骤限时 30 分钟，每个 worker 限时 15 分钟，而光是编译一个 kernel 就要约 13.5 分钟。CI 按用时自动分片，这一步从 1 片变成 6 片，每次构建要占 12 块 H100，把排队也拖慢了。

镜像里装了 0.7.6 的 jit-cache，版本完全一致，为什么还要编译？0.7.6 给 H100 SXM 新加了一个专用的 MoE 模块 `fused_moe_90_h100_prebuilt_d`，选不选它由一个函数决定：

```python title="flashinfer/jit/fused_moe.py：要不要用 H100 专用的 MoE 模块（v0.7.6.post1，节选）"
def _should_enable_sm90_moe_h100_prebuilt_d_descriptor() -> bool:
    # !ref nojit +1
    if os.environ.get("FLASHINFER_DISABLE_JIT"):
        return False
    try:
        ...
        # !ref h100 +5
        if not (
            properties.major == 9
            and properties.name == "NVIDIA H100 80GB HBM3"
            and properties.multi_processor_count == 132
        ):
            return False
        # !ref aot +1
        if jit_env.get_aot_artifacts(_SM90_MOE_H100_PREBUILT_D_MODULE):
            return True
        # !ref fix +1
        if jit_env.get_aot_artifacts(_SM90_MOE_GENERIC_MODULE):
            return False
        ...
        # !ref tool +1
        return shutil.which(nvcc) is not None and shutil.which("ninja") is not None
    except Exception:
        return False
```

节选省略了文档字符串、几段注释，以及找 C++ 编译器和 `nvcc` 路径的几行。[这两行](#fix)是 0.7.6.post1 加的，0.7.6 里没有。

拿 vLLM 的镜像在 H100 SXM 上走一遍，两个版本在哪里分开：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：同一个 vLLM 镜像在 H100 SXM 上选 MoE 模块：0.7.6 现编 13.5 分钟，0.7.6.post1 直接加载
flowchart TB
    A["<b>镜像里有什么</b><br/>• jit-cache：通用模块 fused_moe_90<br/>• nvcc、ninja：给其他 kernel 现编用"]
    B["<b>是 H100 SXM 80GB 吗</b><br/>• 名字与 132 个 SM 都对上：是"]
    C["<b>jit-cache 里有 H100 专用模块吗</b><br/>• 没有：发布时没有把它编进去"]
    D1["<b>0.7.6：看有没有编译工具</b><br/>• nvcc、ninja 都在，选专用模块"]
    E1["<b>现编 fused_moe_90_h100_prebuilt_d</b><br/>• 约 13.5 分钟<br/>• 已装的通用模块被绕过"]
    D2["<b>0.7.6.post1：先看有没有通用模块</b><br/>• 有，选它"]
    E2["<b>加载 jit-cache 里的 fused_moe_90</b><br/>• 不编译"]
    A --> B
    B --> C
    C --> D1
    D1 --> E1
    C --> D2
    D2 --> E2
    classDef bad fill:#ffebee,stroke:#c62828
    classDef good fill:#e8f5e9,stroke:#2e7d32
    class D1,E1 bad
    class D2,E2 good
```

**说明**：

- 问题出在**拿「能不能编」当作「该不该编」**。0.7.6 的[最后一步](#tool)只看有没有 `nvcc` 和 `ninja`；镜像为了别的 kernel 恰好两个都装了，于是有现成的通用模块不用，去编一个更快的；
- 没装编译工具的机器反而没事：最后一步返回假，用通用模块。**同一个版本，环境越完整，启动越慢**，所以只在精简环境里试过升级，发现不了；
- [设了 `FLASHINFER_DISABLE_JIT=1`](#nojit) 也不会碰到：函数第一行就返回假。第四章说它能让跑的二进制可复现，这里是另一个好处；
- FlashInfer 发了只含这一处修复的 0.7.6.post1（[flashinfer#10333](https://github.com/flashinfer-ai/flashinfer/pull/10333)），vLLM 12-04 的 [#71868](https://github.com/vllm-project/vllm/pull/71868) 改一行跟上，从升级到修好四天。

四步连起来，升级一个 pip 依赖的流程是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：把 vLLM 的 FlashInfer 从 0.7.4 升到 0.7.6 的流程
flowchart TB
    P["<b>改钉版本</b><br/>• requirements/cuda.txt：FlashInfer 与 cuDNN 前端<br/>• 直接引用 cubin 名字的 vLLM 代码"]
    B["<b>重建镜像</b><br/>• vLLM wheel 里的扩展不用重编<br/>• flashinfer download-kernels 换成 0.7.6 的预编译包"]
    T["<b>CI 跑全部测试</b><br/>• run_all_patterns 命中<br/>• FlashInfer 的 attention、MoE、GEMM、采样测试"]
    R["<b>核对性能与启动时间</b><br/>• 能力探测失败会静默换后端<br/>• 日志里有没有新增的 JIT 编译<br/>• autotune 结果重新确认"]
    S["<b>上线</b><br/>• 首次启动：新的 JIT 目录<br/>• 默认配置之外的模块现编"]
    P --> B
    B --> T
    T -- "功能测试通过" --> R
    R -- "没有退化" --> S
    R -- "有退化：等上游修复或暂缓升级" --> P
```

### 5. 换成源码构建的依赖会怎样

假设要升的不是 FlashInfer，而是 vLLM 的 FlashAttention 分支。步骤变成：

1. 在 `vllm-project/flash-attention` 上提交改动，开发期间用 `VLLM_FLASH_ATTN_SRC_DIR` 指向本地检出；
2. 把 `vllm_flash_attn.cmake` 的 `GIT_TAG` 改成新的哈希（`cmake/` 也在 `run_all_patterns` 里，同样跑全量测试）；
3. **重编整个 vLLM wheel**。FA2 一个扩展单独编就要 220 秒（64 个并行任务，第五章第 3 节）；本地开发可以用 ccache 或 sccache 缓存编译结果，vLLM 的 CI 用 sccache；
4. 新 wheel 要过 `check-wheel-size.py` 的 500 MiB 上限和 `check-torch-abi.py` 的 ABI 审计；
5. 随 vLLM 的下一个版本发布，用户升级 vLLM 就拿到了，不需要另装任何东西。

| 环节 | pip 钉版本（FlashInfer） | 按 commit 构建（FlashAttention 分支） |
|---|---|---|
| 改哪里 | `requirements/cuda.txt`，以及受影响的 vLLM 代码 | `cmake/external_projects/*.cmake` 的 `GIT_TAG` |
| 要重编 vLLM 吗 | 不要 | 要，整个 wheel |
| 新增的检查 | 三类包的版本一致性、有没有新增的 JIT | wheel 大小、ABI 审计 |
| 用户拿到它 | 镜像用户直接拿到；`pip` 用户还要有 `nvcc`，或执行 `vllm download-kernels` | 升级 vLLM 即可 |
| 首次启动 | FlashInfer 的 JIT 目录换新 | 不变：FA 是 AOT 编好的 |

Table: 升级一个 pip 依赖与升级一个源码构建的依赖

### 6. 小结

- FlashInfer 的版本只写一处，但升级还要改依赖的依赖（cuDNN 前端）和直接引用 cubin 名字的代码；预编译包由 `flashinfer download-kernels` 跟着换；
- 改了 `requirements/cuda.txt`，CI 会跑全量测试；但 vLLM 绝大多数地方只探测能力，接口不兼容可能表现为静默换后端，要靠性能基准发现；
- 第一次启动换新的 JIT 目录，默认 AOT 配置之外的模块现编；0.7.6 新加的 H100 专用模块不在 jit-cache 里，装了编译工具的环境因此多编 13.5 分钟，0.7.6.post1 修复；
- 升级源码构建的依赖要重编整个 wheel、过体积与 ABI 检查，换来的是用户不用另装任何东西。

## 八、本文小结

一个外部 kernel 要在用户的 GPU 上跑起来，要定三件事：版本由谁钉，二进制在什么时候编，编出来的和用户机器上的 Python、PyTorch、CUDA、GPU 架构对不对得上。代价分别是维护负担、首次启动时间和包体积。

1. **算子的二进制从三处来**：构建时编进 wheel 的（vLLM 0.35.0 的 wheel 204.9 MiB）、安装时 pip 装进来的（FlashInfer 拆成源码包、jit-cache 和 cubin 三类包）、运行时 JIT 编出来写进磁盘的。
2. **外部算子有三种接入方式**：按 commit 从源码构建，引擎能改代码，代价是构建、体积、ABI 都算在引擎头上；pip 钉版本，跟上游节奏，一个环境只能一个版本；运行时接入，引擎不发版就能多一个实现，兼容性交给部署者。
3. **vLLM 与 SGLang 钉不同的 FlashInfer**，两个引擎不能装进同一个环境，修复到达的时间不同，JIT 缓存也各编各的。
4. **JIT 与 AOT 不是二选一**：FlashInfer 先找 jit-cache 里覆盖本机架构的 `.so`，没有才拿文件锁现编，缓存路径带版本与架构；预编译包是 JIT 的缓存预热，为了体积会故意漏掉一些组合（head_dim 512）。JIT 的代价是首次启动时间、缓存的存放、以及二进制随本机 `nvcc` 而变。
5. **一个 `.so` 要和三样东西对齐**：Python（`abi3` 还是每个 CPython 一份）、libtorch（stable ABI 兼容 PyTorch ≥ 2.11，还是绑定 C++ 接口）、CUDA（工具包版本与 GPU 架构）。落到二进制上是依赖表和未定义符号表：DeepGEMM 的扩展从 64 个 libtorch C++ 符号减到 0，五份 `.so` 就合成了一份。
6. **架构列表和模板参数决定体积**：每多一个架构，每个 kernel 多一份机器码；每多一种模板参数，kernel 数量翻倍。vLLM 靠压缩存放、少编架构、少编模板实例，把 wheel 从 320.8 MiB 降到 204.9 MiB。
7. **构建与加载错误按时刻分诊**：构建时是 `nvcc` 与架构列表，导入时是 `undefined symbol`（`.so` 与 libtorch / CPython 不配），调用时是 `no kernel image`（fatbin 里没有这块 GPU 能用的机器码）；最难查的是被吞掉或只打一行日志的导入失败，和被忽略的预编译包。
8. **升级一个 pip 依赖**改钉版本、重建镜像、跑全量测试、核对性能和启动时间；能力探测会把接口不兼容变成静默的性能回归，「有编译工具就现编」会把新增的模块变成更长的启动。升级一个源码依赖要重编整个 wheel，换来的是用户不用另装。

## 九、自测

1. 在一台没有安装 CUDA 工具包的机器上 `pip install vllm==0.35.0`，`vllm.utils.flashinfer.has_flashinfer()` 返回什么？为什么？

   <details markdown="1"><summary>答案</summary>
   返回假。`flashinfer-python` 会被装上，但预编译的 `flashinfer-cubin` 不在 PyPI，不是 vLLM 的依赖；机器上又没有 `nvcc`，FlashInfer 的 kernel 既没有现成的 cubin 也没法 JIT 编译。`has_flashinfer()` 在「没有 cubin 包，且缺 `nvcc` 或 `ninja`」时返回假，并打一条警告，依赖 FlashInfer 的后端退到别的实现。执行 `vllm download-kernels` 或装上 CUDA 工具包就能用。
   </details>

2. 一个自己维护的环境装过 0.7.4 的 `flashinfer-python`、`flashinfer-cubin` 和 jit-cache，之后只执行了 `pip install flashinfer-python==0.7.6`。会报错吗？会有什么现象？

   <details markdown="1"><summary>答案</summary>
   不报错。pip 不知道三类包之间有关系，照样装上。`import flashinfer` 时，cubin 的版本与 FlashInfer 不逐字相同，jit-cache 的版本 `0.7.4+cu130` 也不以 `0.7.6+` 开头，两类包都被忽略，各打一条「Ignoring incompatible …」警告；cubin 改为用到时下载，其余 kernel 现场编译。现象是首次启动特别慢。执行 `vllm download-kernels` 换成 0.7.6 的预编译包即可。
   </details>

3. 同一台 H100 上，一个虚拟环境装 vLLM 0.35.0，另一个装 SGLang 1.0.1，都用默认设置。两边的 FlashInfer JIT 产物会写到哪里？能共用吗？

   <details markdown="1"><summary>答案</summary>
   vLLM 那边写到 `~/.cache/flashinfer/0.7.6.post1/90a/cached_ops/`；SGLang 在 `import sglang` 时把 `FLASHINFER_WORKSPACE_BASE` 设成 `~/.cache/sglang`，写到 `~/.cache/sglang/.cache/flashinfer/0.7.7/90a/cached_ops/`。不能共用：版本号不同，目录不同，即使基准目录相同，也会落在两个版本子目录里。
   </details>

4. 生产镜像装了 0.7.6.post1 的 jit-cache 并设置了 `FLASHINFER_DISABLE_JIT=1`。部署一个走 FlashInfer FA2 prefill、head_dim 为 512 的模型，会怎样？

   <details markdown="1"><summary>答案</summary>
   第一次调用这个 attention 时抛 `MissingJITCacheError`。FlashInfer 的 AOT 默认配置为了减小 jit-cache 的体积，没有预编 head_dim 512 的 FA2 kernel，provider 包里找不到这个模块；`build_and_load` 拿锁后检查到 `FLASHINFER_DISABLE_JIT`，不编译，直接报错。不设这个变量的话，会在 `~/.cache/flashinfer/0.7.6.post1/90a/` 里现编。
   </details>

5. vLLM v0.35.0 的 x86_64 发布列表是 `7.5 8.0 8.6 8.9 9.0 10.0 12.0`，用 CUDA 13.2 编译时 `CUDA_SUPPORTED_ARCHS` 里有 8.7 和 11.0。为什么 x86_64 的 wheel 不为这两个架构编？在一块列表之外的 GPU 上，Machete 这类只有 `9.0a` 的 kernel 会怎样？

   <details markdown="1"><summary>答案</summary>
   8.7（Orin）和 11.0（Thor）是 aarch64 平台的芯片，发布流水线的注释写着「aarch64-only targets」，只放进 aarch64 的列表；架构列表每多一项，所有通用 kernel 都多一份机器码，wheel 更大、编译更久。只有 `9.0a` 的 kernel 没有 PTX，在 9.0 以外的 GPU 上没有可用的机器码，真的被调用就报 no kernel image is available for execution on the device。
   </details>

6. v0.35.0 里 DeepGEMM 的扩展已经是一份 `abi3`、只用 stable ABI，它对用户机器还有什么额外要求？为什么 wheel 里要带 880 个头文件？

   <details markdown="1"><summary>答案</summary>
   要有 CUDA 工具包（`nvcc`）。Python 和 libtorch 两边已经稳定，CUDA 这一边仍是例外：它的 kernel 在运行时 JIT 编译，扩展里没有 fatbin。编译要用到 DeepGEMM 自己的和 CUTLASS、CCCL 的头文件，所以都随 wheel 带上；编译产物写进 `~/.cache/vllm/deep_gemm/`。
   </details>

7. vLLM 0.35.0 wheel 里的 `_vllm_fa2_C.abi3.so` 只含 sm_80 的 SASS 和 compute_80 的 PTX。在 A10（8.6）、H100（9.0）上加载这里的 FA2 kernel，各用的是哪一份机器码？

   <details markdown="1"><summary>答案</summary>
   A10 用 sm_80 的 SASS：SASS 在同一主版本内、次版本不低于它的 GPU 上能跑，8.6 满足。H100 不能用 sm_80 的 SASS（主版本不同），只能由驱动把 compute_80 的 PTX 现编成 sm_90 的机器码，第一次加载时多花编译时间，结果写进驱动的 PTX 缓存（`CUDA_CACHE_PATH`）。
   </details>

8. 同一个团队有两个环境，一个是 vLLM 0.28.0，一个是 0.35.0。两边都把 `torch` 换成了比钉住的版本更新的一版，之后都能启动，但 0.28.0 那边 DeepSeek 的 FP8 模型明显变慢，日志里有一行 INFO：「Vendored deep_gemm not found either」。最可能的原因是什么？怎样确认？0.35.0 为什么没事？

   <details markdown="1"><summary>答案</summary>
   0.28.0 的 wheel 里，DeepGEMM 绑定（`third_party/deep_gemm/_C.cpython-3XX…so`）直接用 libtorch 的 C++ 接口，未定义符号表里有 64 个 `at::` / `c10::` 符号，只能配编译时的 `torch==2.13.0`。换了 `torch` 后导入它报 `ImportError`（undefined symbol），`_import_deep_gemm` 只打这行 INFO，DeepGEMM 不可用，相关路径退到别的实现。确认：在同一个环境里运行 `python -c "import vllm.third_party.deep_gemm"`，看完整的错误信息，用 `c++filt` 还原报出的符号，再对 `torch.__version__`；修法是装回 `torch==2.13.0`。0.35.0 的 DeepGEMM 扩展只引用 stable ABI 的 C 函数，换成更新的 `torch` 仍能加载；两边的 `_C_stable_libtorch` 都是 stable ABI，所以 vLLM 本身都能启动。
   </details>

[^q0]: `requirements/cuda.txt` 里改 `flashinfer-python` 一行，同时改受牵连的 `nvidia-cudnn-frontend` 约束，以及 vLLM 里直接写死 trtllm-gen cubin 名字的 `trtllm_bmm.py`。vLLM 的扩展不用重编，只重建镜像；cubin 与 jit-cache 由 `flashinfer download-kernels` 按已装的版本换新。这个文件在 CI 的 `run_all_patterns` 里，改了会跑全部测试，但 vLLM 绝大多数地方只探测能力，接口不兼容可能变成静默换后端，还要跑性能基准。上线后第一次启动：JIT 目录换成 `~/.cache/flashinfer/0.7.6/90a/`，旧缓存全部用不上，jit-cache 默认配置之外的模块现编，autotune 重新跑。四天后又改一次，是因为 0.7.6 给 H100 SXM 新加了一个 jit-cache 里没有的专用 MoE 模块，机器上有 `nvcc` 和 `ninja` 就会绕过已装的通用模块去现编，约 13.5 分钟，CI 超时；0.7.6.post1 改成有通用模块就用它。详见[第七章](#七升级一个外部库flashinfer-074--076)。

[^q1]: 两个引擎的 PyPI 元数据各写了一个 `==`（vLLM 0.35.0 是 `flashinfer-python==0.7.6.post1`，SGLang 1.0.1 是 `==0.7.7`；`torch` 也差一个小版本），pip 无解，两者不能装进同一个 Python 环境，也不能在一个进程里同时使用。0.7.7 里的修复只有 SGLang 的用户拿到，vLLM 的用户要等下一次改钉版本；FlashInfer 的 JIT 缓存路径带版本号，两边各编各的（SGLang 还把缓存基准目录挪到 `~/.cache/sglang/`）；FlashInfer 改了接口，先升级的一方先改代码，另一方要到下次改钉版本才发现。详见[第三章](#三引入外部算子的三种方式)。

[^q2]: 按 commit 从源码构建（vLLM 的 8 个 `external_projects`）适合引擎要改它的代码、要用统一的编译设置与架构列表、或需要的改动还没进上游发布的库，代价是构建时间、wheel 体积和 ABI 都由引擎承担，升级要重编整个 wheel。pip 钉版本（FlashInfer）适合接口稳定、自己发版并负责预编译的库，代价是只能跟上游节奏、一个环境只能一个版本。运行时接入（vLLM 的 `vllm.general_plugins` 插件、SGLang 经 `kernels` 包从 Hugging Face Hub 下载 kernel）适合只有部分部署需要、引擎不想维护的实现，引擎不必发版，代价是兼容性交给部署者，出错时只表现为能力探测失败、静默回退。详见[第三章第 5 节](#5-三种方式的对照)。

[^q3]: vLLM 先用 `has_flashinfer()` 判断：没有 `flashinfer` 包，或没有 `flashinfer-cubin` 又缺 `nvcc` 或 `ninja`，就不用 FlashInfer。FlashInfer 没有源码的 kernel（trtllm-gen、cuDNN 等）先从 `flashinfer-cubin` 包取，没有就从 NVIDIA 制品库下载到 `~/.cache/flashinfer/cubins/` 并校验 sha256。有源码的模块由 `build_and_load` 加载：先不加锁地看 jit-cache 的 provider 包里有没有覆盖本机架构的 `.so`，有就加载；没有就拿 `lock_path` 的文件锁再查一次；设了 `FLASHINFER_DISABLE_JIT` 就抛 `MissingJITCacheError`；否则用 ninja 和 `nvcc` 编进 `~/.cache/flashinfer/<版本>/<架构>/cached_ops/<模块名>/` 再加载。详见[第四章](#四jit-与-aot二进制在什么时候编出来)。

[^q4]: wheel 是 `cp38-abi3`：扩展用 `USE_SABI` 编、只调用 CPython 的稳定接口（limited API），一份 `.so` 给所有 Python 版本用；libtorch 一侧用 stable ABI，只引用 C 函数。v0.28.0 的 DeepGEMM 是例外：它用 pybind11 的 `PYBIND11_MODULE` 绑定，引用 130 个 CPython 符号（含私有的 `_PyType_Lookup`）和 64 个 libtorch C++ 符号，做不成 `abi3`，所以按 `requires-python = ">=3.10,<3.15"` 准备 5 个解释器，各编一份 `_C.cpython-3XX`，并挂在 ABI 审计的白名单上。之后绑定换成 `TORCH_LIBRARY` 加 stable ABI，v0.35.0 里只剩一份 `_C_extension.abi3.so`，引用 19 个 CPython 符号、0 个 libtorch C++ 符号。它的 kernel 仍在运行时 JIT，要求用户机器有 CUDA 工具包。详见[第五章第 1 节](#1-一个-so-要和-pythonlibtorchcuda-对齐)。

[^q5]: `undefined symbol` 出在载入扩展时（启动 vLLM、第一次用到 `current_platform`；单独 `import vllm` 不会触发）：`.so` 的未定义符号表里有一个名字在已载入的库里找不到。`_ZN2at…`、`_ZN3c10…` 这类 C++ 修饰名把参数类型编进了名字，说明这个 `.so` 绑定了 libtorch 的 C++ 接口、只能配编译时的 PyTorch 版本；定位用 `c++filt` 还原符号、对 `torch.__version__` 与钉住的 `torch==2.14.0`、用 `nm -D --undefined-only` 看它引用了多少 `at::` 符号，修法是换回钉住的 `torch` 或重新构建。stable ABI 的 `_C_stable_libtorch` 只引用 C 函数，不受影响；DeepGEMM 扩展导入失败时 vLLM 只打 INFO 日志，`_moe_C_stable_libtorch` 的导入失败被吞掉。`no kernel image is available` 出在第一次调用 kernel 时：fatbin 里没有这块 GPU 能用的机器码（SASS 只在同一主版本、次版本不低于它的 GPU 上可用，PTX 可在编号不低于它的 GPU 上现编）；定位用 `nvidia-smi --query-gpu=compute_cap`、`torch.cuda.get_arch_list()`、`cuobjdump --list-elf`，修法是用含这个架构的 `TORCH_CUDA_ARCH_LIST` 重新构建，或换 CUDA 13 的 wheel（`10.0f` 这类族后缀覆盖 10.3 等小版本）。详见[第六章](#六常见的构建与加载错误)。
