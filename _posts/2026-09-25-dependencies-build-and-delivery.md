---
layout: post
series: operator-engineering
title: "算子工程（08）：依赖、构建与交付"
subtitle: "Dependencies, Build and Delivery: Pinned Sources, Pinned Wheels, JIT Caches and ABI"
tags: [Operator, Kernel, vLLM, FlashInfer, SGLang, Build, AI-Infra]
catalog: true
---

> **更新 @2026-12-19**：本文引用的 vLLM 源码是 v0.28.0。文中提到的 `oink` provider 属于 vLLM IR，这层 IR（参考实现、provider、优先级表）之后已被上游弃用（[PR #63371](https://github.com/vllm-project/vllm/pull/63371)），v0.35.0 里代码仍在但不再接收新算子；新写一个算子的做法见[《算子开发》](/operator-development-from-kernel-to-engine.html)。

[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)讲怎样保证换了实现结果还对，[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)讲怎样保证一直快。这一篇讲第三类持续的保证：**一个 kernel 写好以后，怎样以二进制的形式到达用户的 GPU，并且在升级时不出事**。

例子是 vLLM v0.28.0 依赖 FlashInfer 的那几行：

```text title="requirements/cuda.txt：FlashInfer 的版本（vLLM v0.28.0，节选）"
# FlashInfer should be updated together with the Dockerfile
# flashinfer-cubin is not on PyPI since 0.6.14; setup.py excludes it from
# install_requires so the published wheel does not carry an unresolvable pin
--extra-index-url https://flashinfer.ai/whl/
flashinfer-python==0.6.16.post3
flashinfer-cubin==0.6.16.post3
```

vLLM v0.28.0 在 2026-08-24 发布，钉的 0.6.16.post3 是 08-07 的补丁版本。四天后 FlashInfer 发布 0.6.18，又过六天，SGLang v0.5.19 钉上了它。本文从头到尾用一个假设的任务做例子：**把 vLLM v0.28.0 的 FlashInfer 升到 0.6.18**。这件事看上去只是改两个版本号，实际上牵动三个包、四个文件、一个 Docker 镜像、几个磁盘缓存目录和 CI 的全量测试。本文的核心问题是：

> **把 vLLM v0.28.0 依赖的 FlashInfer 从 0.6.16.post3 升到 0.6.18，要改哪几处、重新构建什么、上线后第一次启动会多做什么？[^q0] vLLM 与 SGLang 钉了不同版本的 FlashInfer，意味着什么？[^q1] 引入一个外部算子库时，按 commit 从源码构建、pip 钉版本、运行时接入三种方式各适合什么情况？[^q2]**

> **一个外部 kernel 到达用户的 GPU 要过三道关：版本钉在哪里，二进制在什么时候编出来，编出来的二进制和用户机器上的 Python、PyTorch、CUDA、GPU 架构对不对得上。每道关都有代价：维护负担、首次启动时间、包体积。**

## 一、总览

本文按**一个外部 kernel 从源码到用户 GPU 的路径**来组织。第二章先把交付物摊开：一个 vLLM 部署里有哪些二进制、各从哪来、版本钉在哪；第三到五章是开头说的三道关：第三章讲外部算子进来的三种方式，即版本钉在哪里；第四章讲二进制在什么时候编出来（构建时还是首次调用时）；第五章讲编出来的二进制要和什么对齐；第六章把三道关合起来，走一遍 FlashInfer 的升级。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从交付物的组成到一次升级
flowchart TB
    C2["<b>交付物的组成（第二章）</b><br/>• 一个扩展从源码到被导入的七步<br/>• wheel 里的扩展库<br/>• pip 依赖与镜像里的预编译包<br/>• 运行时写进磁盘的 JIT 缓存"]
    subgraph GT["三道关（第三到五章）"]
        direction TB
        C3["<b>引入外部算子的三种方式（第三章）</b><br/>• 按 commit 从源码构建<br/>• pip 钉版本<br/>• 运行时接入：vLLM 的插件、SGLang 的 kernel hub"]
        C4["<b>JIT 与 AOT（第四章）</b><br/>• FlashInfer 一个模块的加载过程<br/>• 缓存目录与缓存键<br/>• 首次启动、缓存目录、可复现性"]
        C5["<b>ABI、架构列表与包体积（第五章）</b><br/>• Python、libtorch、CUDA 三层 ABI 与符号表<br/>• TORCH_CUDA_ARCH_LIST 与每个 kernel 自己的架构列表<br/>• wheel 的 500 MiB 上限<br/>• 常见的构建与加载错误"]
        C3 -- "进来的是源码还是二进制" --> C4
        C4 -- "二进制要和什么对齐" --> C5
    end
    C6["<b>升级一个外部库（第六章）</b><br/>• FlashInfer 0.6.16.post3 → 0.6.18<br/>• 改钉版本、重新构建、回归测试、首次启动"]
    C2 -- "每个产物从哪来" --> C3
    C5 -- "三道关合起来走一遍" --> C6
    classDef src fill:#fff3e0,stroke:#b45309
    classDef bin fill:#e3f2fd,stroke:#1565c0
    classDef up fill:#e8f5e9,stroke:#2e7d32
    class C2 src
    class C3,C4,C5 bin
    class C6 up
```

**说明**：

- **交付物的组成**：一个 vLLM 部署里有哪些二进制：wheel 里的扩展库、pip 依赖与镜像里的预编译包、运行时写进磁盘的 JIT 缓存，各从哪来、版本钉在哪；先拿 `_C_stable_libtorch` 走一遍从源码到被导入的七步（[第二章](#二一个-vllm-部署由哪些产物组成)）。
- **第一道关：引入方式**：外部库以什么形式进来：按 commit 从源码构建、pip 钉版本、运行时接入（[第三章](#三引入外部算子的三种方式)）。
- **第二道关：JIT 与 AOT**：二进制在构建时还是首次调用时编出来，缓存目录与缓存键，对首次启动和可复现性的影响（[第四章](#四jit-与-aot二进制在什么时候编出来)）。
- **第三道关：ABI、架构列表与包体积**：编出来的二进制要和 Python、libtorch、CUDA 三层 ABI 以及 GPU 架构对齐，落在 `.so` 的符号表和 fatbin 里；架构列表决定包体积，wheel 有 500 MiB 上限；对不上时的典型错误怎么查（[第五章](#五abi架构列表与包体积)）。
- **升级一个外部库**：FlashInfer 0.6.16.post3 → 0.6.18，前面三道关在一次真实升级里各要做什么（[第六章](#六升级一个外部库flashinfer-0616post3--0618)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 交付物的组成 | 三类产物与钉版本的位置<br/>一个扩展从源码到被导入<br/>wheel 的标签、结构与 17 个 `.so`<br/>pip 依赖与镜像里的预编译包<br/>四类 JIT 缓存 |
| 三 | 三种接入方式 | 8 个 `external_projects`<br/>FlashInfer 的三个包<br/>同一环境只能有一个版本<br/>插件与 kernel hub<br/>三种方式的对照与两个决策例子 |
| 四 | JIT 与 AOT | `build_and_load` 的查找顺序<br/>缓存目录与缓存键<br/>预编译包：同一模块的两份 `.so`<br/>三笔代价 |
| 五 | ABI、架构列表与包体积 | 三层 ABI 与符号表<br/>nvcc、fatbin 与架构列表的三次取交集<br/>包体积的账<br/>常见的构建与加载错误 |
| 六 | 升级一个外部库 | 要改的四处<br/>CI 与回归测试<br/>上线后的第一次启动<br/>换成源码构建的依赖 |
| 七 | 本文小结 |  |
| 八 | 自测 | 8 道题 |

Table: 本文的章节安排

## 二、一个 vLLM 部署由哪些产物组成

### 1. 三类产物与钉版本的位置

在一台 H100 上用 vLLM v0.28.0 的 Docker 镜像起服务，和算子有关的二进制来自三个地方：构建 vLLM 时编进 wheel 的，安装时由 pip 装进 `site-packages` 的，第一次调用某个 kernel 时现场编译、写进磁盘缓存的。

![vLLM v0.28.0 部署里的三类产物与各自钉版本的位置](/img/in-post/dependencies-build-and-delivery-artifacts.svg)

**说明**：

- 左栏是构建时编进 vLLM [wheel](# "tip: Python 的二进制分发格式，本质是一个 zip 包，文件名里写明适用的 Python 版本、ABI 和平台，例如 cp38-abi3-manylinux_2_28_x86_64。") 的东西。vLLM 自己的两个扩展跟着 vLLM 的提交走；FlashAttention、DeepGEMM、`triton_kernels` 是别人的代码，各由 `cmake/external_projects/` 下的一个文件钉住提交；
- 右栏是 pip 装进来的东西，版本写在 `requirements/cuda.txt` 和 `docker/Dockerfile` 里，由 pip 在安装时解析。`flashinfer` 包本身只有源码和头文件，真正的二进制在另外两个包里；
- 中栏是运行时编出来的缓存。三个箭头表示「谁在运行时编出它」：Triton 把 Inductor 生成的 kernel 编进 vLLM 的编译缓存，FlashInfer 和 DeepGEMM 各自调用 `nvcc` 编进自己的目录。中栏的东西不在任何一个安装包里，**升级任何一个左右两栏的依赖，中栏对应的缓存都会换目录或换键，要重新编一遍**。

左栏的东西是怎样编出来、又怎样被进程用上的，下一节拿一个具体的扩展走一遍；之后三节把三栏逐一摊开。

### 2. 一个扩展从源码到被导入：`_C_stable_libtorch`

[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)里的 `torch.ops._C.rms_norm`，kernel 写在 `csrc/libtorch_stable/layernorm_kernels.cu`，注册代码写在 `csrc/libtorch_stable/torch_bindings.cpp`。这两个文件和另外几十个源文件（`CMakeLists.txt` 里的 `VLLM_STABLE_EXT_SRC` 列表）一起编成一个文件：`vllm/_C_stable_libtorch.abi3.so`。先认识沿途的几样工具和文件：

- [CMake](# "tip: 跨平台的构建配置工具：读 CMakeLists.txt，生成实际执行编译的构建文件（这里是 ninja 的 build.ninja），再驱动编译器。")：vLLM 的 C++ / CUDA 部分用它描述「哪些源文件、用什么选项、编成哪个库」。分三步：**配置**（`cmake <源码目录>`：找编译器、找 PyTorch、算出要为哪些 GPU 编），**构建**（`cmake --build`：真正调用编译器），**安装**（`cmake --install`：把产物复制到目标目录）；
- `nvcc`：CUDA 工具包里的编译器。一个 `.cu` 文件里既有 CPU 上跑的代码，也有 GPU 上跑的 kernel；`nvcc` 把前者交给 `g++`，把后者编成 GPU 机器码，再把两部分合进同一个 `.o`（第五章第 2 节细讲）；
- `.so`：Linux 的动态库。Python 的 C / C++ 扩展就是一个 `.so`，`import` 时由解释器用 [dlopen](# "tip: Linux 的系统调用接口：在运行时把一个 .so 映射进当前进程，并解析它引用的外部符号。Python 导入 C 扩展时就调用它。") 载入，再调用里面名为 `PyInit_<模块名>` 的函数；
- wheel：Python 的二进制安装包，本质是一个 zip。`pip install` 把它解压进 `site-packages`，不再编译任何东西。

`_C_stable_libtorch` 从源码到第一次在 H100 上跑 kernel，经过七步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：_C_stable_libtorch 从源码到第一次调用 kernel 的七步（vLLM v0.28.0，x86_64 发布构建）
flowchart TB
    S1["<b>① 配置：cmake 源码目录</b><br/>• setup.py 为每个扩展调用一次，传入 -DCMAKE_BUILD_TYPE=Release<br/>• find_package(Torch)：找到 torch 2.13.0 的头文件、库和 nvcc<br/>• 算出 CUDA_ARCHS：7.5、8.0、8.6、8.9、9.0、10.0、12.0"]
    S2["<b>② 编译：cmake --build</b><br/>• 每个 .cu 交给 nvcc，按 7 条 -gencode 各编一份 GPU 机器码<br/>• torch_bindings.cpp 交给 g++<br/>• 产物是一批 .o"]
    S3["<b>③ 链接与安装：cmake --install</b><br/>• 链接成 _C_stable_libtorch.abi3.so，80,932,640 字节<br/>• 复制到源码树的 vllm/ 下"]
    S4["<b>④ 打包：setup.py bdist_wheel</b><br/>• 得到 vllm-0.28.0-cp38-abi3-linux_x86_64.whl<br/>• 上传前改名为 manylinux_2_28_x86_64<br/>• CI 检查体积（500 MiB）与 stable ABI"]
    S5["<b>⑤ 安装：pip install</b><br/>• 下载 314,500,103 字节的 wheel<br/>• 解压 4835 个文件到 site-packages/vllm/"]
    S6["<b>⑥ 导入：import vllm</b><br/>• import torch：载入 libtorch.so、libcudart.so.13 等<br/>• import vllm._C_stable_libtorch：dlopen，解析 228 个外部符号<br/>• 静态初始化登记 schema，torch.ops._C.rms_norm 可用"]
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
2. ⑥里 vLLM 的 `.so` 没有写 [RPATH](# "tip: 写在 ELF 文件里的库搜索路径。动态链接器加载一个 .so 时，先按它找依赖库，再找系统默认目录。") 一类的库搜索路径，它依赖的 `libtorch.so`、`libcudart.so.13` 之所以找得到，是因为 `vllm/platforms/cuda.py` 先 `import torch`：PyTorch 2.13 的 `torch/__init__.py` 在导入时用 `RTLD_GLOBAL` 载入自己的库，并从 `nvidia-*` 那批 pip 包里预载 `libcudart`、`libcublas` 等 CUDA 库，动态链接器再遇到同名依赖时直接复用已载入的那份；
3. ⑦挑的是哪份机器码，由③时编进去哪些架构决定。架构列表不对，①到⑥都不报错，错误要到⑦才出现。

发布镜像里，①到④是 `docker/Dockerfile` 里的一条命令：

```bash title="docker/Dockerfile：构建 vLLM wheel（v0.28.0，节选，环境变量展开成 export）"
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

在自己的检出上开发 kernel 时，等价的命令是安装文档里的 `uv pip install -e . --torch-backend=auto`：同样走①到③，只是不打包，`.so` 直接放在源码树里。只改 Python 代码的话，`VLLM_USE_PRECOMPILED=1` 下载同一提交的预编译 wheel，跳过①到③；文档同时警告，**改了 C++ 或 kernel 代码还用这种方式，导入时会报「library not found」或「undefined symbol」**，原因在第五章第 4 节。

### 3. wheel 里的扩展库

PyPI 上的 `vllm-0.28.0-cp38-abi3-manylinux_2_28_x86_64.whl` 有 314,500,103 字节（299.9 MiB）。文件名不是随便起的，`pip` 靠它判断这个文件能不能装在当前机器上：

| 段 | 值 | 含义 |
|---|---|---|
| 包名、版本 | `vllm`、`0.28.0` | |
| Python 标签 | `cp38` | CPython，从 3.8 起 |
| ABI 标签 | `abi3` | 只用 CPython 的稳定 ABI，3.8 之后的每个 CPython 都能加载同一份 `.so` |
| 平台标签 | `manylinux_2_28_x86_64` | x86_64 的 Linux，系统的 glibc 不低于 2.28 |

Table: vLLM 0.28.0 wheel 文件名里的四个标签

**说明**：

- `cp38-abi3` 只说明二进制能在 3.8 及以后加载；能不能装还要看 wheel 元数据里的 `Requires-Python: <3.15,>=3.10`。所以 3.9 的环境装不上，3.10 到 3.14 共用这一个文件；
- [manylinux](# "tip: PyPA 定义的 Linux 平台标签：manylinux_X_Y 表示 wheel 里的二进制只用到 glibc X.Y 及以前就有的符号，能装在 glibc 不低于 X.Y 的发行版上。") 的数字来自二进制里引用的 glibc 符号版本。17 个 `.so` 里，`_C_stable_libtorch` 等算子扩展最高只要 `GLIBC_2.14`，把整个 wheel 抬到 2.28 的是与算子无关的 `_rust_tool_parser`（引用了 `GLIBC_2.28` 的符号）；
- 构建出来的 wheel 里，`WHEEL` 文件写的是 `Tag: cp38-abi3-linux_x86_64`。`linux_x86_64` 这个标签 PyPI 不收，上传脚本调用 `.buildkite/scripts/detect-manylinux-tag.py`，用 auditwheel 读出所有 `.so` 实际引用的 glibc 符号版本，算出 `manylinux_2_28`，再改文件名。脚本的注释写明了不硬编码的理由：换了构建镜像，硬编码的标签会「silently produces wheels labelled with the wrong glibc requirement」。

把这个 zip 打开：

![vLLM 0.28.0 x86_64 wheel 的内部结构](/img/in-post/dependencies-build-and-delivery-wheel-layout.svg)

**说明**：

- 4835 个文件分两部分：`vllm/` 是装进 `site-packages` 的代码，`vllm-0.28.0.dist-info/` 是给 pip 看的元数据。`METADATA` 的 `Requires-Dist` 行就是 `pip install vllm` 会顺带安装的依赖，`torch==2.13.0`、`flashinfer-python==0.6.16.post3` 都在里面；
- `RECORD` 每个文件一行：路径、sha256、字节数。`pip uninstall` 按它删文件；
- **体积几乎都在 `.so` 上**：17 个 `.so` 解压后 579.1 MiB，2438 个 `.py` 只有 35.0 MiB。

wheel 里共 17 个 `.so`。按压缩后的大小排，和算子有关的是这些：

| 文件（相对 `vllm/`） | 压缩后（MiB） | 解压后（MiB） | 代码从哪来 |
|---|---:|---:|---|
| `vllm_flash_attn/_vllm_fa2_C.abi3.so` | 124.2 | 293.7 | `vllm-project/flash-attention`，按 commit 构建 |
| `_C_stable_libtorch.abi3.so` | 56.1 | 77.2 | vLLM 自己的 `csrc/libtorch_stable/` |
| `_moe_C_stable_libtorch.abi3.so` | 41.0 | 48.1 | vLLM 自己的 `csrc/libtorch_stable/moe/` |
| `vllm_flash_attn/_vllm_fa3_C.abi3.so` | 36.6 | 146.0 | 同 FA2 |
| `_flashmla_C.abi3.so` | 0.9 | 1.7 | `vllm-project/FlashMLA`，按 commit 构建 |
| `_flashkda_C.abi3.so` | 0.7 | 2.3 | `vllm-project/FlashKDA`，按 commit 构建 |
| `third_party/deep_gemm/_C.cpython-3XX-x86_64-linux-gnu.so` | 5 × 0.6 | 5 × 1.5 | `deepseek-ai/DeepGEMM`，按 commit 构建 |
| `_qutlass_C.abi3.so` | 0.5 | 1.3 | `IST-DASLab/qutlass`，按 commit 构建 |
| `_flashmla_extension_C.abi3.so` | 0.1 | 0.2 | 同 FlashMLA |

Table: vLLM 0.28.0 x86_64 wheel 中与算子有关的扩展库（PyPI 发布文件的 zip 目录）

其余 4 个 `.so`（`_rust_tool_parser`、`spinloop`、`fs_io_C`、`cumem_allocator`）与算子无关。

**说明**：

1. **一半的 wheel 是 FlashAttention**：FA2 与 FA3 两个扩展压缩后 160.8 MiB，占整个 wheel 的 54%。vLLM 自己的两个扩展加起来 97.1 MiB；
2. 除了 DeepGEMM，所有 `.so` 的文件名都带 `abi3`，一份文件给所有 Python 版本用；DeepGEMM 按 CPython 3.10 到 3.14 各编一份，原因在[第五章](#五abi架构列表与包体积)；
3. 不是每个外部项目都编成 `.so`。`third_party/deep_gemm/` 除了 5 份 `_C`，还有 800 多个 `.h`、`.hpp`、`.cuh` 头文件，`third_party/fmha_sm100/` 有 900 多个头文件和 Python 文件：它们的 kernel 在运行时才编译，wheel 里带的是编译要用的源码。

### 4. pip 依赖与镜像里的预编译包

wheel 之外，`pip install vllm` 还会按 wheel 元数据装上一批依赖。和算子有关的几个：

| 包 | 版本 | 大小（x86_64） | 从哪装 | `pip install vllm` 会装吗 |
|---|---|---:|---|---|
| `torch` | 2.13.0 | 502.2 MiB（cp312） | PyPI | 会；它的元数据又钉了 `triton==3.7.1` |
| `flashinfer-python` | 0.6.16.post3 | 15.1 MiB | PyPI | 会 |
| `flashinfer-cubin` | 0.6.16.post3 | 1013.5 MiB | `flashinfer.ai/whl` | 不会：`setup.py` 把它从依赖里删掉 |
| `flashinfer-jit-cache` | 0.6.16.post3+cu130 | 1435.6 MiB | `flashinfer.ai/whl/cu130` | 不会：只在 `docker/Dockerfile` 里装 |

Table: vLLM v0.28.0 在 CUDA 上与算子有关的 pip 依赖（大小取自 PyPI 与 FlashInfer 的 GitHub Release）

**说明**：

1. **同一个库，三个包**：`flashinfer-python` 只有 Python 代码、`.cu` 源文件和 CUTLASS 等头文件，没有一个 `.so`；`flashinfer-jit-cache` 是把这些源文件预先编好的 `.so`；`flashinfer-cubin` 是 FlashInfer 自己不编译、从 NVIDIA 的制品库下载的现成 kernel。第四章讲三者怎样分工；
2. **两个预编译包都超过 1 GB，都不在 PyPI 上**。vLLM 的 `requirements/cuda.txt` 能用 `--extra-index-url` 装 `flashinfer-cubin`，但发布到 PyPI 的 vLLM wheel 不能依赖一个 PyPI 上没有的包，所以 `setup.py` 在生成依赖列表时把它删掉；
3. 结果是**同一个 vLLM v0.28.0 有两种交付形态**：`pip install vllm` 得到的环境里只有 FlashInfer 的源码，FlashInfer 的 kernel 要在用户机器上现编；vLLM 官方 Docker 镜像里三个包都装了，大部分 kernel 拿来就用。

### 5. 运行时写进磁盘的 JIT 缓存

[JIT](# "tip: Just-In-Time，即时编译：程序运行到某个 kernel 时才把它编译成 GPU 机器码，与之相对的 AOT（Ahead-Of-Time）是构建时就编好。") 编出来的二进制落在磁盘上，跨进程复用。一个 vLLM 进程会碰到四类：

| 缓存 | 谁写 | 默认位置 | 由什么决定要不要重编 |
|---|---|---|---|
| vLLM 编译缓存 | `torch.compile`（Inductor 生成 Triton kernel，Triton 再编成 GPU 机器码） | `~/.cache/vllm/torch_compile_cache/<hash>/`，下面有 `inductor_cache`、`triton_cache` | 编译配置的哈希；Triton 自己的缓存键见第四章 |
| FlashInfer JIT 缓存 | FlashInfer 调用 `nvcc` 与 ninja | `~/.cache/flashinfer/<版本>/<架构>/cached_ops/` | 版本号与 GPU 架构写在路径里；源文件变了由 ninja 判断 |
| DeepGEMM JIT 缓存 | DeepGEMM 调用 `nvcc` | `~/.cache/vllm/deep_gemm/`（vLLM 设置的 `DG_JIT_CACHE_DIR` 默认值） | DeepGEMM 自己管理 |
| CUDA 驱动的 PTX 缓存 | 驱动把 PTX 编成当前 GPU 的机器码 | `CUDA_CACHE_PATH` | 驱动管理 |

Table: 一个 vLLM 进程会写的四类 JIT 缓存

vLLM 把 Inductor 和 Triton 的缓存都指到编译缓存目录下面，`compiler_interface.py` 的注释写着这样做的目的：「users only need to copy the cache_dir to another machine to reuse the cache」。SGLang v0.5.19 走得更远：`import sglang` 时就把 `TRITON_CACHE_DIR`、`TORCHINDUCTOR_CACHE_DIR`、`CUDA_CACHE_PATH`、`FLASHINFER_WORKSPACE_BASE` 四个变量都指到 `~/.cache/sglang/` 下，注释写的是「so a run's compiled kernels can be cleaned, warmed or volume-mounted as one directory」。**JIT 缓存是交付物的一部分**：它不在任何安装包里，但决定了第一次启动要多花多少时间。

### 6. 小结

- 一个部署的算子二进制来自三处：wheel 里构建时编好的、pip 装进来的、运行时 JIT 编出来写进磁盘的；
- vLLM 0.28.0 的 wheel 299.9 MiB，一半是按 commit 构建进来的 FlashAttention；
- FlashInfer 拆成源码包和两个超过 1 GB 的预编译包，预编译包不在 PyPI，所以 `pip install vllm` 和官方镜像是两种交付形态。

## 三、引入外部算子的三种方式

第二章的三栏对应外部算子进来的三种方式：编进 wheel 的是**按 commit 从源码构建**，装进 `site-packages` 的是 **pip 钉版本**，还有一种在图上看不到的：**运行时接入**，引擎不钉版本，由部署者另装一个包，在运行时把 kernel 注册进来。

### 1. 按 commit 从源码构建：8 个 `external_projects`

vLLM v0.28.0 的 `cmake/external_projects/` 下有 8 个文件，每个用 CMake 的 [FetchContent](# "tip: CMake 自带的模块：配置阶段按 GIT_REPOSITORY 与 GIT_TAG 把另一个仓库拉到构建目录里，当作本项目的一部分编译。") 拉一个外部仓库：

| 文件 | 仓库 | 钉住的提交（提交日期） | 产物 | 装到 wheel 的哪里 |
|---|---|---|---|---|
| `vllm_flash_attn.cmake` | `vllm-project/flash-attention`（fork 自 Dao-AILab） | `f3e1a4f`（2026-08-06） | `_vllm_fa2_C`、`_vllm_fa3_C`，FA4 的 CuTe DSL 源码 | `vllm/vllm_flash_attn/` |
| `flashmla.cmake` | `vllm-project/FlashMLA`（fork 自 deepseek-ai） | `a8f794d`（2026-07-14） | `_flashmla_C`、`_flashmla_extension_C` | `vllm/` |
| `fmha_sm100.cmake` | `vllm-project/MSA`（fork 自 MiniMax-AI） | `087c161`（2026-07-30） | Python 源码与头文件，运行时编译 | `vllm/third_party/fmha_sm100/` |
| `flashkda.cmake` | `vllm-project/FlashKDA` | `053de1b`（2026-08-12） | `_flashkda_C` | `vllm/` |
| `tml_fa4.cmake` | `vllm-project/tml-fa4` | `b206834`（2026-07-17） | CuTe DSL 的 Python 源码 | `vllm/third_party/tml_fa4/` |
| `deepgemm.cmake` | `deepseek-ai/DeepGEMM`（`nv_dev` 分支的顶端） | `8b1392b`（2026-08-11） | 每个 CPython 一份 `_C`，头文件 | `vllm/third_party/deep_gemm/` |
| `qutlass.cmake` | `IST-DASLab/qutlass` | `e74319e`（2026-07-20） | `_qutlass_C` | `vllm/` |
| `triton_kernels.cmake` | `triton-lang/triton`（ROCm 构建换成 `ROCm/triton`） | tag `v3.5.1`（2025-11-11） | 40 个 Python 文件 | `vllm/third_party/triton_kernels/` |

Table: vLLM v0.28.0 按 commit 从源码构建的 8 个外部项目

**说明**：

1. **5 个钉在 vLLM 组织下的仓库，3 个直接钉上游**：DeepGEMM、QuTLASS、Triton。为什么对 FlashAttention 维护分支、对 DeepGEMM 直接钉上游，是[《算子在库之间的流动》](/operators-flowing-between-libraries.html)的问题；
2. 钉的大多是一个提交哈希，不是版本号。DeepGEMM 的注释写着「Pinned to the tip of the nv_dev branch (SM120 support)」：钉的是上游一个开发分支的某一刻，上游还没有为它发版；
3. 版本可以不一致：`triton_kernels` 取自 Triton v3.5.1 的源码，运行时执行它的却是 `torch==2.13.0` 带来的 Triton 3.7.1 编译器。

FlashAttention 这一项最典型：

```cmake title="cmake/external_projects/vllm_flash_attn.cmake：拉取与安装（v0.28.0，节选）"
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
          GIT_TAG f3e1a4f74c99145c0717709860bf765de1703779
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
- 装进 wheel 时，[安装脚本把 FA4 源码里的 `flash_attn.cute` 全部改写成 `vllm.vllm_flash_attn.cute`](#rename)。`tml_fa4.cmake` 做同样的事，注释写明理由：「so this implementation cannot shadow the flash_attn package used by vLLM's standard attention backends」。**源码构建进来的库换了包名，和用户自己装的同名包互不干扰**。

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
- 代价有两笔：每升级一次就要重编整个 vLLM wheel；外部库的 ABI 问题也一起交给了 vLLM（[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)讲过，DeepGEMM 的 `_C` 是 vLLM ABI 审计白名单上的一项）。

### 2. pip 钉版本：FlashInfer 的三个包

FlashInfer 走另一条路：vLLM 不编译它，只在 `requirements/cuda.txt` 里写 `==`，由 pip 在安装时解析。第二章说过它拆成三个包，三个包的版本靠两道检查对齐。

第一道在 vLLM 这边，检查的是**有没有**，不是**哪个版本**：

```python title="vllm/utils/flashinfer.py：判断 FlashInfer 能不能用（v0.28.0，节选）"
@functools.cache
def has_flashinfer() -> bool:
    """Return `True` if flashinfer-python package is available."""
    if importlib.util.find_spec("flashinfer") is None:
        return False
    # !ref nvcc +2
    # When not using flashinfer cubin,
    # Also check if nvcc is available since it's required to JIT compile flashinfer
    if not has_flashinfer_cubin() and shutil.which("nvcc") is None:
        return False
    return True
```

节选省略了两处 `logger.debug_once` 和一行注释。

**说明**：

- 找不到 `flashinfer` 包，返回假；
- [包在，但既没有 `flashinfer-cubin`、机器上也没有 `nvcc`，同样返回假](#nvcc)。用 `pip install vllm` 装、又没有装 CUDA 工具包的机器正是这种情况：`flashinfer-python` 装上了，vLLM 却认为 FlashInfer 不可用，依赖它的后端都退到别的实现，只留一条 debug 日志；
- vLLM 里其余几十个 `has_flashinfer_*` 函数也一样，用 `find_spec` 或 `hasattr` 探测某个子模块、某个函数在不在。**vLLM 在运行时只探测能力，不检查版本**，版本只由安装时的 `==` 保证。

第二道在 FlashInfer 自己的 `flashinfer/jit/env.py` 里，导入时就执行：

```python title="flashinfer/jit/env.py：两个预编译包的版本检查（v0.6.18，节选）"
def _get_cubin_dir():
    ...
    if has_flashinfer_cubin():
        import flashinfer_cubin

        flashinfer_cubin_version = flashinfer_cubin.__version__
        if (
            not os.getenv("FLASHINFER_DISABLE_VERSION_CHECK")
            and flashinfer_version != "0.0.0+unknown"
            # !ref exact
            and flashinfer_version != flashinfer_cubin_version
        ):
            raise RuntimeError(...)
        return pathlib.Path(flashinfer_cubin.get_cubin_dir())
    return FLASHINFER_CACHE_DIR / "cubins"


def _get_aot_dir():
    if has_flashinfer_jit_cache():
        import flashinfer_jit_cache

        flashinfer_jit_cache_version = flashinfer_jit_cache.__version__
        # NOTE(Zihao): we don't use exact version match here because
        # the version of flashinfer-jit-cache contains the CUDA version
        # suffix: e.g. 0.3.1+cu129.
        if (
            not os.getenv("FLASHINFER_DISABLE_VERSION_CHECK")
            and flashinfer_version != "0.0.0+unknown"
            # !ref prefix
            and not flashinfer_jit_cache_version.startswith(flashinfer_version)
        ):
            raise RuntimeError(...)
        return pathlib.Path(flashinfer_jit_cache.get_jit_cache_dir())
    return _package_root / "data" / "aot"
```

节选省略了环境变量 `FLASHINFER_CUBIN_DIR` 优先的分支、两行注释和错误信息的文字，保留的那段 `NOTE` 注释从两行折成三行。

**说明**：

- `flashinfer-cubin` 的版本必须和 `flashinfer-python` [逐字相同](#exact)；`flashinfer-jit-cache` 的版本带 CUDA 后缀（`0.6.16.post3+cu130`），所以只要求[以 FlashInfer 的版本号开头](#prefix)；
- 不一致就在 `import flashinfer` 时抛 `RuntimeError`，比到第一次调用 kernel 时才出错早得多；
- 这两道检查都管不到 vLLM 仓库里的一件事：`requirements/cuda.txt` 和 `docker/Dockerfile` 各写了一次版本号，两者之间只靠文件开头那行注释「FlashInfer should be updated together with the Dockerfile」对齐。第六章升级时会碰到它。

三个包的版本写在 vLLM 仓库的两个文件里，镜像构建时各自装进去，导入时由 FlashInfer 对一次：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM v0.28.0 镜像里 FlashInfer 三个包的版本写在哪、由谁检查
flowchart TB
    R["<b>requirements/cuda.txt</b><br/>• flashinfer-python==0.6.16.post3<br/>• flashinfer-cubin==0.6.16.post3"]
    DF["<b>docker/Dockerfile</b><br/>• ARG FLASHINFER_VERSION=0.6.16.post3<br/>• 从 flashinfer.ai/whl/cu130 装 jit-cache"]
    P["<b>flashinfer-python</b><br/>• 0.6.16.post3<br/>• Python 代码、kernel 源码、JIT 框架"]
    C["<b>flashinfer-cubin</b><br/>• 0.6.16.post3<br/>• 现成的 cubin"]
    J["<b>flashinfer-jit-cache</b><br/>• 0.6.16.post3+cu130<br/>• 预编译的 .so"]
    E["<b>import flashinfer：jit/env.py</b><br/>• cubin 的版本与 flashinfer 逐字相同<br/>• jit-cache 的版本以 flashinfer 的版本开头<br/>• 不符：抛 RuntimeError"]
    H["<b>vLLM：has_flashinfer()</b><br/>• 只看包在不在<br/>• 没有 cubin 包时还要有 nvcc<br/>• 不看版本"]
    R -. "只靠一行注释对齐" .- DF
    R -- "uv pip install -r" --> P
    R -- "uv pip install -r" --> C
    DF -- "uv pip install" --> J
    P --> E
    C --> E
    J --> E
    E --> H
```

**说明**：

- 图里只有一条虚线没有程序检查：改了 `requirements/cuda.txt`、忘了改 `Dockerfile`，镜像里就是 python 与 cubin 为 0.6.18、jit-cache 仍为 `0.6.16.post3+cu130`。`"0.6.16.post3+cu130".startswith("0.6.18")` 为假，**装包时不报错，到 `import flashinfer` 时才抛 `RuntimeError`**。pip 拦不住，是因为两个预编译包的 `pyproject.toml` 写的是 `dependencies = []`，在 pip 看来它们和 `flashinfer-python` 毫无关系；
- 反过来只改了一行 `flashinfer-python`，cubin 还是 0.6.16.post3，栽在逐字相同那道检查上，也是在导入时；
- `pip install vllm` 走的不是这张图：`setup.py` 生成依赖时跳过 `flashinfer-cubin`（0.6.14 起它不在 PyPI 上），jit-cache 又只在 Dockerfile 里装，所以这样装出来的环境只有 `flashinfer-python` 一个包，两道版本检查都不触发，kernel 靠 `nvcc` 现编或运行时下载 cubin。

### 3. 同一个环境只能装一个版本

PyPI 上两个引擎的元数据：

| 依赖 | vLLM 0.28.0 | SGLang 0.5.19 |
|---|---|---|
| `torch` | `==2.13.0` | `==2.13.0` |
| `apache-tvm-ffi` | `==0.1.11` | `==0.1.11` |
| `flashinfer-python` | `==0.6.16.post3` | `[cu13]==0.6.18` |
| `kernels`（Hugging Face 的 kernel hub 客户端） | 不依赖 | `>=0.14.1,<0.15` |

Table: vLLM 0.28.0 与 SGLang 0.5.19 在 PyPI 元数据里与算子有关的版本约束

`torch` 和 TVM FFI 的版本一样，只有 FlashInfer 不同。两个 `==` 指向同一个包的两个版本，pip 无解，**两个引擎不能装进同一个 Python 环境**。后果有四个：

1. **部署要分开**：两个引擎各用一个虚拟环境或一个镜像。想在同一个进程里同时用两边的代码（比如用 SGLang 的某个工具函数处理 vLLM 的输出）就做不到，Python 一个进程里只能导入一个 `flashinfer`；
2. **修复到达的时间不同**：0.6.16.post3 之后 FlashInfer 又发了 0.6.17 和 0.6.18，这两个版本里修的问题，SGLang v0.5.19 的用户有，vLLM v0.28.0 的用户没有。同一个 FlashInfer bug 的报告，要先问清楚是哪个引擎、哪个版本；
3. **JIT 缓存不共享**：FlashInfer 的缓存路径里带版本号，同一台机器上两个环境各编各的。SGLang 还把 FlashInfer 的工作目录挪到 `~/.cache/sglang/` 下，路径变成 `~/.cache/sglang/.cache/flashinfer/0.6.18/90a/`，和 vLLM 用的 `~/.cache/flashinfer/0.6.16.post3/90a/` 连上一级目录都不同；
4. **共享库要同时兼容两个调用方的节奏**：FlashInfer 改了一个函数签名，SGLang 可以立刻跟进，vLLM 要等到下一次改钉版本才发现。[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)讲过这种契约在调用时才被检查。

pip 能同时满足 `torch` 和 TVM FFI 的约束，卡在 FlashInfer 上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 0.28.0 与 SGLang 0.5.19 为什么装不进同一个环境，拆开后各自的 FlashInfer 与 JIT 目录
flowchart TB
    Q["<b>pip install vllm==0.28.0 sglang==0.5.19</b><br/>• 同一个 Python 环境"]
    V["<b>vllm 0.28.0 的约束</b><br/>• torch==2.13.0<br/>• apache-tvm-ffi==0.1.11<br/>• flashinfer-python==0.6.16.post3"]
    S["<b>sglang 0.5.19 的约束</b><br/>• torch==2.13.0<br/>• apache-tvm-ffi==0.1.11<br/>• flashinfer-python#91;cu13#93;==0.6.18"]
    X{"三个包逐个求交集"}
    NO["<b>flashinfer-python 无解</b><br/>• torch、tvm-ffi 能满足<br/>• 只能拆成两个环境"]
    E1["<b>环境 1：vLLM</b><br/>• FlashInfer 0.6.16.post3<br/>• ~/.cache/flashinfer/0.6.16.post3/90a/"]
    E2["<b>环境 2：SGLang</b><br/>• FlashInfer 0.6.18<br/>• ~/.cache/sglang/.cache/flashinfer/0.6.18/90a/"]
    Q --> V
    Q --> S
    V --> X
    S --> X
    X -- "两个 == 没有交集" --> NO
    NO --> E1
    NO --> E2
```

**说明**：

- 冲突只落在一个包上：`torch`、`apache-tvm-ffi` 两边写的是同一个 `==`，单看它们可以同时满足；`[cu13]` 是 extra，只多拉几个依赖，不改变版本号的约束；
- 拆开以后，同一台 H100 上的 `sampling` 模块要在两个 JIT 目录里各编一次，两份产物互不可见；
- SGLang 的目录多出一层 `sglang/.cache`，来自它启动时把 `FLASHINFER_WORKSPACE_BASE` 设成 `~/.cache/sglang`（`sglang/srt/environ.py` 的 `third_party_cache_defaults`），FlashInfer 在这个前缀后面再接 `.cache/flashinfer`。

### 4. 运行时接入：插件与 kernel hub

第三种方式不出现在引擎的依赖列表里。vLLM 的插件机制用 Python 的 entry point：

```python title="vllm/plugins/__init__.py：插件组（v0.28.0，节选）"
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

- 部署者 `pip install` 一个第三方包，它在自己的元数据里声明属于 `vllm.general_plugins` 组；vLLM 在每个进程里执行它的入口函数，入口函数可以做任何事，比如往 PyTorch 里注册算子。[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)提到的 `oink`（v0.28.0 里 `rms_norm` 的一个 provider）就靠这个：`vllm/kernels/oink_ops.py` 的说明写着「vLLM does not depend on the external Oink repository/package」，插件注册了 `oink::` 命名空间下的算子，这个 provider 才可用；
- `vllm.platform_plugins` 组用同样的方式接入整块硬件平台，是[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)的内容；
- 环境变量 `VLLM_PLUGINS` 可以限定只加载哪几个插件。

SGLang v0.5.19 多了一种：从 Hugging Face Hub 按需下载编译好的 kernel。`pyproject.toml` 声明了一个 kernel 依赖：

```toml title="python/pyproject.toml：kernel hub 依赖（SGLang v0.5.19，节选）"
[tool.kernels.dependencies]
"kernels-community/sgl-flash-attn3" = 1
```

加载时的逻辑：

```python title="python/sglang/kernels/ops/attention/flash_attention_v3.py：_load_fa3_kernels（SGLang v0.5.19，节选）"
SGL_FA3_KERNEL_REPO = "kernels-community/sgl-flash-attn3"
SGL_FA3_KERNEL_REVISION = "v1"
DEFAULT_FA3_KERNEL_LOCKFILE = "kernels.lock"

@cache_once
def _load_fa3_kernels():
    # !ref default +1
    if envs.SGLANG_USE_SGL_FA3_KERNEL.get():
        return _load_fa3_kernel_from_sgl()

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
        return _load_fa3_kernel_from_sgl()
```

节选省略了日志和返回字典的内容。

**说明**：

- `SGLANG_USE_SGL_FA3_KERNEL` 默认为真，[默认仍用 SGLang 自己的 `sglang-kernel` 包](#default)里编好的 FA3，kernel hub 是可选的；
- 打开以后，[有锁文件就按锁文件里记录的版本加载，没有就按 revision `v1` 从 Hub 下载](#lock)。锁文件放在 `~/.cache/sglang/kernels.lock`，起的作用和 `requirements` 里的 `==` 一样：把「v1 这个分支今天指向哪个版本」固定下来；
- 下载或加载失败，[退回 `sglang-kernel` 里的实现](#fallback)，只打一条警告。

### 5. 三种方式的对照

| 维度 | 按 commit 从源码构建 | pip 钉版本 | 运行时接入 |
|---|---|---|---|
| vLLM v0.28.0 的例子 | FlashAttention 分支、DeepGEMM 等 8 个 | FlashInfer、`torch`、TileLang、CuTe DSL | `oink` 插件、out-of-tree 平台；SGLang 的 kernel hub |
| 版本写在哪 | `cmake/external_projects/*.cmake` 的 `GIT_TAG` | `requirements/*.txt` 的 `==`，进 wheel 元数据 | 引擎不写；部署者装哪个版本就是哪个（kernel hub 用锁文件） |
| 二进制由谁编 | 引擎的构建系统，用引擎的架构列表 | 上游自己发 wheel，或在用户机器上 JIT | 插件作者、Hub 上的构建流水线 |
| ABI 由谁负责 | 引擎：编进引擎的 wheel，进引擎的 ABI 审计 | 上游：wheel 的标签与版本检查 | 插件作者与部署者 |
| 升级要做什么 | 改哈希，重编整个引擎 wheel，跑全量测试 | 改 `==`，重建镜像，跑全量测试 | 部署者换一个包；引擎无需发版 |
| 引擎能不能改它的代码 | 能：在自己的分支上改 | 不能，只能等上游发版 | 不能 |
| 出错时的表现 | 构建失败，或 ABI 审计失败 | 安装时 pip 无解，或调用时签名不对 | 能力探测失败，静默回退 |

Table: 引入外部算子的三种方式

**说明**：

1. **按 commit 构建**适合三类库：引擎要改它的代码（FlashAttention 分支）；它和引擎的 kernel 共用一套编译设置与架构列表才能用；上游没有可用的发布（DeepGEMM 钉在开发分支上）。代价是构建时间、wheel 体积和 ABI 都算在引擎头上；
2. **pip 钉版本**适合接口稳定、自己发版、自己负责预编译的库。代价是只能跟上游的节奏，而且一个环境只能有一个版本；
3. **运行时接入**适合引擎不想承担维护、只有部分部署需要的实现：特定硬件的 kernel、实验性的 provider。代价是兼容性完全交给部署者，出了问题引擎看到的只是「这个 provider 不可用」。

拿 vLLM v0.28.0 里的两个真实选择，逐条套这三条准则。

**例子一：FlashMLA 按 commit 构建。**

- 条件：vLLM 维护着自己的分支 `vllm-project/FlashMLA`；`flashmla.cmake` 给它的架构列表是 `9.0a` 加 `10.0f`，再和 vLLM 的 `CUDA_ARCHS` 取交集；编出来的两个扩展在 wheel 里压缩后共 1.0 MiB（`_flashmla_C` 0.9 MiB、`_flashmla_extension_C` 0.1 MiB）；
- 要改它的代码吗：要，所以有分支；
- 要和 vLLM 共用编译设置吗：要，架构列表跟着 vLLM 的发布列表走；
- 体积代价：1.0 MiB，对 500 MiB 的上限可以忽略；
- 结论：按 commit 构建，代价很小。

**例子二：FlashInfer 走 pip。**

- 条件：FlashInfer 的 kernel 按数据类型、head_dim 等模板参数展开，0.6.18 的 jit-cache 包（cu130、x86_64）里有 906 个 `.so`，压缩后 969.1 MiB；上游大约两周发一个版本（0.6.13 到 0.6.18 相邻两个 tag 相隔 8 到 18 天），自己发预编译包；
- 要改它的代码吗：不需要，vLLM 只调用它的 Python API；
- 体积代价：假如把这些预编译的 `.so` 编进 vLLM 的 wheel，299.9 + 969.1 = 1269.0 MiB，超过 CI 的 500 MiB 上限，也超过 PyPI 给 vLLM 的 800 MiB 配额；
- 结论：pip 钉版本，预编译二进制留在 FlashInfer 自己的包里。

**换一种做法会坏在哪**：反过来让 FlashInfer 按 commit 构建，除了体积超限，每次升 FlashInfer 都要重编整个 vLLM wheel，FlashInfer 每个版本的修复都要等 vLLM 发版才能到达用户；让 FlashMLA 走 pip，则 vLLM 对它的每一处修改都得先推到上游并等上游发版。

> [!NOTE] Java 经验参照：Maven 依赖、shade 与 JNI 原生库
>
> pip 的 `==` 和 Maven 的版本号是一回事，「同一环境只能有一个版本」也和一个 classpath 上只能有一个同名类对得上。vLLM 把 FlashAttention 的源码编进自己的 wheel、改写 `import` 路径，相当于 maven-shade-plugin 的 relocation：把依赖打进自己的 jar 并改掉包名，和用户 classpath 上的同名库互不冲突。
>
> 对不上的地方在二进制。jar 里是字节码，一份文件到处能跑；kernel 是 GPU 机器码，要按 Python 版本、PyTorch 版本、CUDA 版本、GPU 架构分别编，更像 JNI 的原生库按操作系统和 CPU 架构各发一个 classifier。JIT 也对不上：JVM 的 JIT 编译器随 JVM 一起发布，用户机器上什么都不用另装；FlashInfer 的 JIT 要用户机器上有 CUDA 工具包里的 `nvcc`，没有就编不了。

### 6. 小结

- vLLM v0.28.0 按 commit 从源码构建 8 个外部项目，5 个是自己组织下的仓库，3 个直接钉上游；构建进来的库用 vLLM 的工具链和架构列表编译，并改写包名；
- FlashInfer 走 pip：版本由 `==` 在安装时保证，三个包之间由 FlashInfer 在导入时检查，vLLM 只探测能力；
- `==` 让两个引擎不能共存于一个环境，修复到达的时间、JIT 缓存都各自独立；
- 运行时接入让引擎不必发版就能多一个实现，兼容性交给部署者。

## 四、JIT 与 AOT：二进制在什么时候编出来

> **FlashInfer 的一个 kernel 在一台新机器上第一次被调用时，会去哪几个地方找编译好的二进制？都没有时会怎样？[^q3]**

### 1. FlashInfer 一个模块的加载过程

拿 vLLM 采样调用的 `flashinfer.sampling.top_k_top_p_sampling_from_logits` 为例。这个函数第一次执行时调用 `get_sampling_module()`，它用 `gen_sampling_module()` 构造一个描述「怎样编译 `sampling` 模块」的对象，再调用它的 `build_and_load()`：

```python title="flashinfer/jit/core.py：build_and_load 与 JitSpecNvcc.try_load（v0.6.18，节选）"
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

        # !ref disable +2
        if os.environ.get("FLASHINFER_DISABLE_JIT"):
            raise MissingJITCacheError(...)

        # !ref build +1
        self.build()
        return self.load()


class JitSpecNvcc(JitSpec):
    def try_load(self) -> Optional[Any]:
        # Only the AOT artifact is known-valid without building.
        if self.is_aot:
            try:
                return self.load(self.aot_path)
            except Exception as e:
                logger.warning(...)
                return None
        return None
```

节选省略了类型注解、错误信息的文字，以及 `try_load` 里关于 ninja 的两行注释。

**说明**：

- [先不加锁地试一次](#fast)：`try_load` 只认 `aot_path`，也就是 `flashinfer-jit-cache` 包里预编译好的 `.so`。装了这个包、包里正好有这个模块，就直接加载返回，不碰编译器；
- [没有，就拿一把文件锁再试一次](#lock)。`try_load` 只认 AOT 产物，JIT 目录里的 `.so` 新不新由 ninja 判断，所以没装 jit-cache 时每个进程都会拿锁、进 `build()`。张量并行时 8 个 worker 同时走到这里，排在第一的那个真正编译，后面 7 个依次拿到锁时 ninja 发现产物已是最新、什么也不做，直接加载；
- [设了 `FLASHINFER_DISABLE_JIT`](#disable)，到这里就抛 `MissingJITCacheError`：生产环境可以用它禁止现场编译，保证跑的只是预编译好的二进制；
- [否则调用 `build()`](#build)：生成 `build.ninja`，由 ninja 调用 `nvcc` 编出 `.so`，再用 TVM FFI 加载。

{% include anim.html name="dependencies-build-and-delivery-flashinfer-lock-steps" title="3 个 worker 同时加载 sampling 模块时抢文件锁、只编译一次的逐步演示（张量并行 8 卡时是 8 个 worker）" %}

`sampling` 模块的三个路径都由同一个对象算出来：

![FlashInfer 加载 sampling 模块时查找的目录，升级 0.6.16.post3 到 0.6.18 前后](/img/in-post/dependencies-build-and-delivery-flashinfer-dirs.svg)

**说明**：

- `aot_path` 在 `flashinfer-jit-cache` 包的 `jit_cache/` 目录下，按模块名各有一个子目录；`jit_library_path`、`ninja_path`、`lock_path` 都在 JIT 目录 `~/.cache/flashinfer/<版本>/<架构>/cached_ops/` 下；
- 架构目录名来自当前 GPU：FlashInfer 的 `CompilationContext` 把 H100 的 compute capability (9, 0) 规范成 `90a`（Hopper 一律带 `a` 后缀，见第五章），JIT 只为这一个架构编译；
- **版本号在路径里**：升到 0.6.18 之后，同一个 `jit_library_path` 指向一个新的空目录（虚线），0.6.16.post3 目录里编好的东西一个也用不上。

把 vLLM 的能力探测、`flashinfer-cubin` 一起算上，一个 FlashInfer kernel 第一次被调用时的完整路径是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 FlashInfer kernel 在新机器上第一次被调用时找二进制的顺序
flowchart TB
    V{"vLLM：has_flashinfer() 为真吗"}
    VN["<b>不用 FlashInfer</b><br/>• 后端退到别的实现，只留 debug 日志"]
    K{"这个 kernel 是 FlashInfer 自己编的吗"}
    CU["<b>现成的 cubin</b><br/>• 先找 flashinfer-cubin 包<br/>• 没有就从 NVIDIA 制品库下载<br/>• 存到 ~/.cache/flashinfer/cubins/，校验 sha256"]
    A{"jit-cache 包里有 aot_path 吗"}
    AL["<b>加载预编译的 .so</b><br/>• 不碰编译器"]
    D{"设了 FLASHINFER_DISABLE_JIT 吗"}
    E["<b>抛 MissingJITCacheError</b>"]
    J["<b>拿锁，ninja + nvcc 编译</b><br/>• 产物写进 ~/.cache/flashinfer/版本/架构/cached_ops/<br/>• 下次启动由 ninja 判断不必重编"]
    V -- "否：没有包，或既没有 cubin 包也没有 nvcc" --> VN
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
- 两个预编译包是对 JIT 与下载的**缓存预热**，不是替代：装了它们，大部分 kernel 跳过最慢的那一步；没装，功能不缺，第一次调用慢。

### 2. 缓存键：什么变了会重编

JIT 缓存能不能复用，看它的键。FlashInfer 和 Triton 是两种做法。

**FlashInfer 把键写进路径**：版本号和架构是目录，模块名里编进了所有模板参数。decode attention 模块的名字由 `get_batch_decode_uri` 拼出来，Llama-3-8B 用 bf16 时是：

```text title="FlashInfer 为 bf16、head_dim 128 的 decode attention 生成的模块名（按 v0.6.18 的 get_batch_decode_uri 拼出）"
batch_decode_with_kv_cache_
dtype_q_bf16_dtype_kv_bf16_dtype_o_bf16_dtype_idx_i32_
head_dim_qk_128_head_dim_vo_128_
posenc_0_use_swa_False_use_logits_cap_False
```

实际是一个连续的字符串，这里按参数分组折成四行。

**说明**：

- 查询、KV、输出、索引的数据类型，两个 head_dim，位置编码方式，有没有滑动窗口，有没有 logits soft cap，九个参数各编一份 `.so`。换一个 head_dim 是 256 的模型，就是另一个模块、另一次编译；
- 同一个模块的源文件改了（升级 FlashInfer 时），不靠键，靠 ninja 比较源文件与产物的时间戳。但升级本身已经换了版本目录，ninja 面对的是一个空目录。

**Triton 把键算成哈希**：Triton 3.7.1 的 `get_cache_key` 把这几样拼起来，`compile` 再算 SHA-256、用 base32 编码成目录名，缓存目录默认是 `~/.triton/cache/`（vLLM 开编译时改到自己的编译缓存目录下）：

```python title="python/triton/runtime/cache.py：get_cache_key（Triton v3.7.1）"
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
    subgraph FI["FlashInfer 0.6.18：键是路径"]
        direction TB
        F1["<b>~/.cache/flashinfer/</b><br/>• 前缀可用 FLASHINFER_WORKSPACE_BASE 改"]
        F2["<b>0.6.18/</b><br/>• FlashInfer 版本<br/>• 变了：整个版本目录作废"]
        F3["<b>90a/</b><br/>• 本机 GPU 架构<br/>• 换卡型：另一个目录"]
        F4["<b>cached_ops/模块名/</b><br/>• 模块名里编进 9 个模板参数<br/>• 换参数：另一个模块，另编一次"]
        F5["<b>build.ninja、目标文件、模块名.so</b><br/>• 源文件比产物新：ninja 重编这个模块"]
        F1 --> F2
        F2 --> F3
        F3 --> F4
        F4 --> F5
    end
    subgraph TR["Triton 3.7.1：键是哈希"]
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
- 两边都不会自动清理旧缓存，挂在持久卷上的缓存目录只增不减。FlashInfer 的 `python -m flashinfer clear-cache` 删的是 `FLASHINFER_JIT_DIR`，也就是**当前**版本、当前架构下的 `cached_ops/`，升级后留下的 `0.6.16.post3/` 目录要自己删。

以上面的 decode 模块为例，一台 H100 上只装了 `flashinfer-python`、机器上有 `nvcc`（`pip install vllm` 装出来的就是这样），先后发生四件事：

| 事件 | 键里变的那一段 | 编译产物写到 | 重编 |
|---|---|---|---|
| 第一次服务 Llama-3-8B（bf16，head_dim 128） | 无，目录是空的 | `0.6.16.post3/90a/cached_ops/batch_decode_…_head_dim_qk_128_…/` | 编 1 个 decode 模块 |
| 同一个环境再加一个 head_dim 256 的模型 | 模块名 | `…/90a/cached_ops/batch_decode_…_head_dim_qk_256_…/` | 只编新模块，128 的那个照用 |
| FlashInfer 升到 0.6.18 | 版本 | `0.6.18/90a/cached_ops/…` | 两个模块都重编 |
| 缓存目录挂到一台 B200 上 | 架构 | `0.6.18/100a/cached_ops/…` | 两个模块都重编 |

Table: 同一个 decode 模块在四件事之后会不会重编（FlashInfer 的缓存，路径省略前缀 `~/.cache/flashinfer/`）

B200 的 compute capability 是 (10, 0)，`_normalize_cuda_arch` 把 10 及以上的主版本也加 `a` 后缀，所以目录名是 `100a`。

两种键的区别决定了失效的粒度：FlashInfer 换版本整个目录作废，同一个版本里改了一个文件只重编用到它的模块；Triton 换了编译器全部作废，同一个编译器里只有源码或参数变了的 kernel 重编。Triton 的缓存机制在[《GPU Kernel 工程（07）：Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)里讲过。

### 3. 预编译包：把 JIT 挪到构建期

`flashinfer-jit-cache` 是用 `python -m flashinfer.aot` 把一批常用的模块预先编好打成的包。「一批」是多少，由 `aot.py` 的默认配置决定：

```python title="flashinfer/aot.py：get_default_config（v0.6.18）"
def get_default_config():
    """Get default AOT configuration"""
    return {
        # Note: head_dim=512 (FA2 prefill/decode, SM100+) excluded to reduce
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

两个预编译包在 FlashInfer 的 GitHub Release 里的大小：

| 包 | 0.6.16.post3 | 0.6.18 | 按什么分包 |
|---|---:|---:|---|
| `flashinfer-python` | 15.1 MiB | 17.5 MiB | 不分：`py3-none-any` |
| `flashinfer-jit-cache`（x86_64，cu130） | 1435.6 MiB | 969.1 MiB | CUDA 版本 × CPU 架构；0.6.16.post3 有 cu128、cu129、cu130，0.6.18 有 cu129、cu130、cu134 |
| `flashinfer-cubin` | 1013.5 MiB | 1492.6 MiB | 不分：cubin 与 CUDA 工具包版本无关 |

Table: FlashInfer 三个包的大小（GitHub Release 资产，1 MiB = 2²⁰ 字节）

两个版本之间 jit-cache 小了三分之一、cubin 大了近一半：前者看预编译的模块集合，后者看从制品库打包进来多少 cubin，两者各随版本变化，**大小本身就是升级时要核对的一项**。

jit-cache 为什么这么大，打开它的一个 `.so` 就清楚了。0.6.18 的 cu130 x86_64 包里有 906 个 `.so`，解压后 1506.9 MiB；`sampling` 模块的那一份，和在 H100 上本机 JIT 编出的那一份放在一起比：

![同一个 sampling 模块的两份 .so：jit-cache 包里的预编译版与 H100 上本机 JIT 的目录](/img/in-post/dependencies-build-and-delivery-sampling-two-so.svg)

**说明**：

- **预编译版为 6 个架构各带一份机器码**（sm_80 到 sm_120，每份 0.8 到 1.0 MiB），装在 A100、L40、H100、B200 还是 RTX 50 系列上都能直接用。906 个模块 × 6 个架构，这就是 jit-cache 接近 1 GB 的原因；
- **本机 JIT 只为本机的 GPU 编**：`CompilationContext` 读 `torch.cuda.get_device_capability()`，H100 是 (9, 0)，规范成 `90a`，`nvcc` 的参数是 `-gencode=arch=compute_90a,code=sm_90a`，只出一份机器码。目录名里的 `90a` 就是这么来的，所以同一个缓存目录挂到 B200 的机器上用不上；
- 两份 `.so` 都不依赖 `libtorch.so` 和 `libpython`，依赖表里只有 CUDA 运行库：FlashInfer 用 TVM FFI 加载它们，不经 CPython 的扩展接口，这一点第五章第 1 节还会用到；
- 右边的目录就是 `build_and_load` 读写的那些路径：`build.ninja` 是 `ninja_path`，`sampling.so` 是 `jit_library_path`，`tmp/sampling.lock` 是 `lock_path`；三个 `.cuda.o` 是 `sampling.cu`、`renorm.cu`、`flashinfer_sampling_binding.cu` 各编出的目标文件，ninja 下次比较它们和源文件的时间戳，决定要不要重编。

### 4. 三笔代价

**1、首次启动时间。**

JIT 的时间花在第一次调用上，而推理引擎的第一次调用通常在启动阶段的预热里。vLLM 对 DeepGEMM 专门做了一次预热，`vllm/envs.py` 里 `VLLM_DEEP_GEMM_WARMUP` 的注释写明了代价：

```python title="vllm/envs.py：VLLM_DEEP_GEMM_WARMUP 的说明（v0.28.0，节选）"
# DeepGemm JITs the kernels on-demand. The warmup attempts to make DeepGemm
# JIT all the required kernels before model execution so there is no
# JIT'ing in the hot-path. However, this warmup increases the engine
# startup time by a couple of minutes.
```

默认值是 `relax`：按启发式挑一部分形状预热，不保证覆盖全部。**不预热，编译就落在第一批请求上；预热，就落在启动时间上**，JIT 的时间不会消失，只能挪地方。缓存命中时这笔时间才省下来，所以下一笔代价是缓存放在哪。

**2、缓存目录。**

第二章的四类缓存默认都在 `$HOME` 下。容器每次重建都是一个空的 `$HOME`，每次都从头编。常见的做法是把缓存目录挂到持久卷上，或者像 SGLang 那样把它们收到一个目录里，整个挂载。挂载要注意两点：

- 路径里有版本号和架构（FlashInfer），换了版本或换了卡型，挂进来的旧缓存不会被误用，但也用不上；
- 多个进程同时编同一个模块时靠文件锁（FlashInfer 的 `lock_path`）互斥，挂载的存储要支持文件锁。

**3、可复现性。**

AOT 包里的二进制是 FlashInfer 发布时用固定的 CUDA 版本编出来的；JIT 编出的二进制取决于用户机器上的 `nvcc`。两台机器装同一个 vLLM wheel、同一个 `flashinfer-python`，一台有 jit-cache，一台靠本地 CUDA 12.9 的 `nvcc` 现编，跑的就不是逐位相同的机器码。正常情况下数值仍在容忍度内（[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)），但排查「只在某台机器上出现」的问题时，要把「这个 kernel 是从哪个目录加载的」算进排查清单。`FLASHINFER_DISABLE_JIT=1` 把这个变量消掉：只允许预编译的二进制，缺了就报错，而不是悄悄编一个。

### 5. 练习：看 FlashInfer 的 wheel 里带了什么

在任何一台装了 Python 的机器上（不需要 GPU）下载 `flashinfer-python` 的 wheel，按文件类型统计，看 JIT 需要的源码和头文件占了多少，有没有一个 `.so`：

```python title="练习：统计 flashinfer-python 0.6.18 wheel 的内容"
import collections
import pathlib
import subprocess
import sys
import zipfile

out = pathlib.Path("fi-wheel")
subprocess.run(
    [sys.executable, "-m", "pip", "download", "flashinfer-python==0.6.18",
     "--no-deps", "-d", str(out)],
    check=True,
)
whl = next(out.glob("flashinfer_python-0.6.18-*.whl"))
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

在一台 Intel Mac（macOS 12、Python 3.12，没有 GPU）上运行的输出（`pip download` 的进度行已删去）：

```text title="统计 flashinfer-python 0.6.18 wheel 的输出"
flashinfer_python-0.6.18-py3-none-any.whl 18347767 bytes
.h           2484 files    23.48 MiB
.py          1447 files    31.95 MiB
.cuh          449 files     9.29 MiB
.hpp          356 files    17.94 MiB
.cu           256 files     4.44 MiB
.inl          135 files     1.42 MiB
(none)         99 files     1.09 MiB
.jinja         51 files     0.13 MiB
.cpp           11 files     0.10 MiB
.md             3 files     0.01 MiB
largest directories:
  flashinfer/data/cutlass                          35.46 MiB
  flashinfer/data/cccl                             16.47 MiB
  flashinfer/data/csrc                              9.86 MiB
  flashinfer/data/include                           4.56 MiB
  flashinfer/moe_ep/kernel_src                      3.85 MiB
  flashinfer/fused_moe/cute_dsl                     2.39 MiB
  flashinfer/attention/prims_ts                     2.38 MiB
  flashinfer/cute_dsl/attention                     1.81 MiB
```

**说明**：

- 17.5 MiB 的包里没有一个 `.so`。按大小数，`.py` 之后最多的是 `.h`、`.hpp`、`.cuh` 头文件，加起来 50.7 MiB（解压后），**JIT 要的不是 FlashInfer 自己的几百个 `.cu`，而是它们 `#include` 的 CUTLASS 和 [CCCL](# "tip: CUDA Core Compute Libraries，NVIDIA 的 CUDA C++ 基础库合集（Thrust、CUB、libcudacxx），以头文件形式提供。")**：`cutlass` 和 `cccl` 两个目录占了 51.9 MiB；
- 这些头文件和本机的 `nvcc` 合起来才能 JIT。只装这个包、机器上没有 CUDA 工具包时，vLLM 的 `has_flashinfer()` 返回假（第三章第 2 节）。

看的时候对照本章：`flashinfer/data/` 下的 `csrc`、`include`、`cutlass`、`cccl` 就是 `build()` 编译时用的源码与头文件；再用同样的办法打开 `flashinfer-jit-cache` 的 wheel（下载地址在 `https://flashinfer.ai/whl/cu130/flashinfer-jit-cache/`，约 1 GB），找到 `jit_cache/sampling/sampling.so`。

### 6. 小结

- FlashInfer 加载一个模块先找 jit-cache 包里的 `aot_path`，没有就拿文件锁、用 ninja 和 `nvcc` 编进 `~/.cache/flashinfer/<版本>/<架构>/`；它没有源码的 kernel 从 `flashinfer-cubin` 取或现场下载；
- FlashInfer 把版本号和架构写进路径、把模板参数写进模块名；Triton 把编译器自身、源码、架构、选项算成一个哈希；
- 预编译包是 JIT 的缓存预热，集合由默认配置决定，为了包体积会故意漏掉一些组合；
- JIT 的三笔代价：编译时间只能在启动和第一批请求之间挪动；缓存要有地方放、能共享；本地 `nvcc` 让二进制随机器而变，`FLASHINFER_DISABLE_JIT` 可以禁止它。

## 五、ABI、架构列表与包体积

> **vLLM 的 PyPI wheel 只有一个文件，却能装在 Python 3.10 到 3.14 上，里面为什么还带着五份 DeepGEMM 的 `_C`？[^q4]**

### 1. 一个 `.so` 要对齐的三层 ABI

[ABI](# "tip: Application Binary Interface，二进制接口：编译好的 .so 之间调用时对符号名、对象布局、调用约定的约定。ABI 变了，旧的 .so 就不能直接加载。") 是二进制之间的约定。一个装进 vLLM 环境的 `.so` 要同时对上三层：

| 产物 | Python ABI | libtorch ABI | CUDA |
|---|---|---|---|
| `_C_stable_libtorch`、`_moe_C_stable_libtorch` | `abi3`：一份给 CPython 3.8 及以后 | stable ABI：只用 PyTorch 2.11 已有的 C 接口，PyTorch ≥ 2.11 都能加载 | 用 CUDA 13.0 编；`CUDA_ARCHS` 里的每个架构一份机器码 |
| `_vllm_fa2_C`、`_vllm_fa3_C` | `abi3` | 通过 vLLM 的 ABI 审计（不在白名单上） | FA2 为 8.0 编并带 PTX；FA3 只为 9.0a 编 |
| `deep_gemm/_C.cpython-3XX` | 每个 CPython 一份，共 5 份 | 不稳定：直接用 libtorch 的 C++ 接口，在审计白名单上 | 绑定本身不含 kernel；kernel 在运行时用本机 `nvcc` 编 |
| `flashinfer_jit_cache` 里的 `.so` | 包是 `cp39-abi3`；`.so` 用 TVM FFI 加载，不经 CPython 扩展接口 | 不依赖 libtorch | 按 CUDA 版本分包（`+cu130`） |
| `flashinfer` 的 JIT 产物 | 同上 | 不依赖 libtorch | 用本机 `nvcc`，只为本机 GPU 编 |

Table: vLLM v0.28.0 部署里各类 .so 要对齐的三层 ABI

**说明**：

1. **Python ABI**：vLLM 的扩展用 `USE_SABI` 编，只调用 CPython 的稳定子集（limited API），构建 wheel 时加 `--py-limited-api=cp38`，打成 `cp38-abi3`，一份文件给所有 Python 版本用。DeepGEMM 是例外，`deepgemm.cmake` 的注释写明了原因：「DeepGEMM's binding uses PYBIND11_MODULE, which links private CPython symbols — a single `_C.abi3.so` is not viable today」。于是构建时用 `tools/setup_deepgemm_pythons.sh` 按 `requires-python = ">=3.10,<3.15"` 准备 5 个解释器，各编一份；
2. **libtorch ABI**：[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#6-交付sowheel-与-stable-abi)讲过 `STABLE_TORCH_LIBRARY` 和 stable ABI。`CMakeLists.txt` 给 `_C_stable_libtorch` 定义了 `TORCH_TARGET_VERSION=0x020B000000000000ULL`，注释是「This ensures we only use C-shim APIs available in PyTorch 2.11」：二进制和 PyTorch 2.11 以后的版本都兼容。vLLM 仍然钉 `torch==2.13.0`，因为 Python 层对 `torch` 的依赖没有这样的承诺（[《算子库的分层与归属》](/operator-library-layering-and-ownership.html#5-框架与引擎精确版本加-stable-abi-审计)）；
3. **CUDA**：二进制里的 GPU 机器码按架构编译，运行时要找到和当前 GPU 匹配的一份；同时它链接的 CUDA 运行库要和用 `nvcc` 编译时的大版本一致。vLLM 的 PyPI wheel 用 CUDA 13.0 编，CUDA 12.9 的版本带 `+cu129` 后缀，放在 vLLM 自己的 wheel 索引上。

三层 ABI 落到二进制上，是每个 `.so` 里的两张表：

- **依赖表**（ELF 的 `DT_NEEDED` 项）：这个 `.so` 要求先载入哪些库，例如 `libtorch.so`、`libcudart.so.13`；
- **未定义符号表**：这个 `.so` 调用了、但自己没有定义的函数和变量。`dlopen` 时动态链接器逐个到已载入的库里找，有一个找不到，`import` 就失败。

在 Linux 上用 binutils 的两条命令就能看这两张表：

```bash title="查看一个扩展 .so 的依赖表与未定义符号"
unzip -j vllm-0.28.0-cp38-abi3-manylinux_2_28_x86_64.whl \
    'vllm/third_party/deep_gemm/_C.cpython-312-x86_64-linux-gnu.so'
readelf -d _C.cpython-312-x86_64-linux-gnu.so | grep NEEDED
nm -D --undefined-only _C.cpython-312-x86_64-linux-gnu.so | c++filt | grep -E 'at::|c10::'
```

把 PyPI 上 vLLM 0.28.0 wheel 里的 DeepGEMM 绑定和 `_C_stable_libtorch` 取出来，统计这两张表（用 Python 的 pyelftools 读，未定义符号按名字前缀归类）：

![两个扩展 .so 的依赖与未定义符号，以及一个 C++ 修饰名的拆解](/img/in-post/dependencies-build-and-delivery-symbols.svg)

**说明**：

- **C++ 符号名里编码了参数类型**。C++ 允许同名函数重载，编译器把命名空间、函数名、每个参数的类型都编进符号名，这叫[修饰名](# "tip: name mangling：C++ 编译器把函数的命名空间、名字和参数类型编码成一个唯一的链接符号。c++filt 可以把它还原成可读的声明。")。图下方那个符号里，`2at`、`4_ops`、`7reshape`、`4call` 前面的数字是后面名字的长度，`RK` 表示 const 引用；
- 所以修饰名本身就是 ABI 的一部分：PyTorch 只要改了 `at::_ops::reshape::call` 任何一个参数的类型，新版 libtorch 里就不再有这个名字的符号，按旧版编出来的 DeepGEMM 绑定在 `dlopen` 时找不到它，报 `undefined symbol: _ZN2at4_ops7reshape4call…`。左边有 64 个这样的 libtorch C++ 符号，每一个都把它钉在编译时的那个 PyTorch 版本上；
- 右边一个 libtorch C++ 符号都没有，取而代之的是 88 个 `aoti_torch_*` / `torch_*` 这样的 C 函数。C 函数没有修饰名，`aoti_torch_get_strides` 在 PyTorch 2.11 到 2.13 里都叫这个名字，PyTorch 承诺保留它们，**这就是 stable ABI 在二进制层面的样子**；
- CPython 这一层同理：右边只用了 `PyModule_Create2`，它在 CPython 的稳定 ABI 里；左边用了 130 个 CPython 符号，其中 `_PyType_Lookup`、`_PyThreadState_UncheckedGet` 这类下划线开头的私有接口不在稳定 ABI 里，CPython 的小版本之间可以改。这就是 `deepgemm.cmake` 注释里的「links private CPython symbols」；
- 左边还依赖 `libtorch_python.so`：pybind11 把 `at::Tensor` 和 Python 对象互相转换的 `type_caster<at::Tensor>` 定义在那里，它的未定义符号表里能看到这两个函数。

5 份 DeepGEMM 绑定放在同一个目录里，Python 靠文件名后缀挑：解释器按 `importlib.machinery.EXTENSION_SUFFIXES` 的顺序找，Linux 上的 CPython 3.12 依次试 `.cpython-312-x86_64-linux-gnu.so`、`.abi3.so`、`.so`。所以 3.12 只会载入 `_C.cpython-312-x86_64-linux-gnu.so`，3.10 只会载入 `cpython-310` 那份；`_C_stable_libtorch` 只有一个 `.abi3.so`，每个版本的解释器都落到第二项。

DeepGEMM 的注释同时写了 vLLM 想做的两件事：把 pybind11 绑定换成 `TORCH_LIBRARY` 加 shim，合并成一份 `abi3`；把 kernel 从运行时 JIT 改成 AOT，「drop the vendored CUTLASS/CCCL headers and the CUDA-toolkit-at-runtime requirement」。**三层 ABI 里，DeepGEMM 在每一层都是例外**，这正是按 commit 构建进来的代价：上游怎么写，vLLM 就得怎么交付。

### 2. 架构列表：三次取交集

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

Table: 本文用到的计算能力编号（vLLM 0.28.0 x86_64 发布列表里的 7 项）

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

运行时 CUDA 按 GPU 的编号在 fatbin 里挑，规则有三条：

1. **SASS 只在同一主版本、次版本不低于它的 GPU 上跑**：`sm_80` 能在 8.0、8.6、8.9 上跑，不能在 9.0 上跑。`cmake/utils.cmake` 的注释写的是「SASS binary compatibility is only forward compatible within the same major version」；
2. **PTX 能在编号不低于它的任何 GPU 上跑**：驱动在第一次加载时把它现编成当前 GPU 的 SASS，结果写进第二章说的第四类缓存（CUDA 驱动的 PTX 缓存）；
3. **带后缀的是专用版本**：`9.0a` 用得上 Hopper 独有的指令，只能在 9.0 上跑；`10.0f`（CUDA 12.9 起）覆盖 10.x 这一族。

挑不到就报 `no kernel image is available for execution on the device`。

vLLM 决定「为哪些架构编」分三步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：vLLM v0.28.0 的 PyPI wheel 为哪些 GPU 架构编译
flowchart TB
    R["<b>TORCH_CUDA_ARCH_LIST（发布流水线给的）</b><br/>• x86_64、CUDA 13.0：7.5 8.0 8.6 8.9 9.0 10.0 12.0<br/>• 顶层的 +PTX 被忽略"]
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

拿 CUTLASS 2.x 的 `scaled_mm` kernel 手算一次。`CMakeLists.txt` 给它的列表是 `7.5;8.0;8.7;8.9+PTX`，和 `CUDA_ARCHS` 的 7 项逐个对：

| `CUDA_ARCHS` 里的目标 | kernel 列表里不超过它的项 | 取哪一项 | 理由 |
|---|---|---|---|
| 7.5 | 7.5 | 7.5 | 精确匹配 |
| 8.0 | 7.5、8.0 | 8.0 | 7.5 主版本不同，排除 |
| 8.6 | 7.5、8.0 | 8.0 | 8.7、8.9 都比 8.6 大 |
| 8.9 | 7.5、8.0、8.7、8.9 | 8.9 | 最高一项 |
| 9.0 | 7.5、8.0、8.7、8.9 | 8.9 | 8.x 与 9.0 主版本不同，只有带 `+PTX` 的 8.9 可以跨过去 |
| 10.0 | 同上 | 8.9 | 同上 |
| 12.0 | 同上 | 8.9 | 同上 |

Table: scaled_mm_c2x 的架构列表与 CUDA_ARCHS 取松交集（vLLM v0.28.0 CMakeLists.txt 与 cmake/utils.cmake）

去重后是 `7.5;8.0;8.9+PTX`，再减去已经用 CUTLASS 3.x 编过的架构（9.0a 等，和这三项不重叠），最终给 `scaled_mm_c2x.cu` 的参数是 `sm_75`、`sm_80`、`sm_89` 三份 SASS 加一份 `compute_89` 的 PTX。8.7 这一项没有用上：x86_64 的目标里没有 8.7。


CUDA 12.9 的发布列表还少两个架构，注释写明了原因：

```yaml title=".buildkite/release-pipeline.yaml：发布 wheel 的架构列表（vLLM v0.28.0，节选）"
  # for CUDA >=13, sm_100+ targets have family specifiers (see CMakeLists.txt)
  # so targets like 10.3 and 12.1 are automatically supported with this list
  CUDA_ARCH_X86: "7.5 8.0 8.6 8.9 9.0 10.0 12.0"
  # aarch64-only targets: Orin (8.7), Thor (11.0, CUDA 13+)
  CUDA_ARCH_AARCH64: "8.0 8.7 8.9 9.0 10.0 11.0 12.0"

  # for CUDA <13, we need to specify all needed targets
  # some targets (10.3, 12.1) are skipped to limit the wheel size (< 500MB)
  # please use CUDA 13 wheels or compile yourself on these new devices
  CUDA_ARCH_X86_CU129: "7.5 8.0 8.6 8.9 9.0 10.0 12.0"
```

**架构列表里每多一项，所有通用 kernel 就多一份机器码，编译时间和 wheel 都跟着涨**。这在 wheel 里可以直接量出来：读每个 `.so` 的 `.nv_fatbin` 段，把里面的条目按类型和架构号加起来（用 pyelftools 读 PyPI 上的 vLLM 0.28.0 x86_64 wheel）：

![架构列表与 fatbin 大小：_C_stable_libtorch 每个架构的字节数，以及三个扩展 .so 的组成](/img/in-post/dependencies-build-and-delivery-fatbin.svg)

**说明**：

- `_C_stable_libtorch` 的 77.2 MiB 里，fatbin 占 52.9 MiB（68.5%），主机代码（`.text` 段）只有 10.0 MiB。7 个架构的 SASS 共 36.4 MiB，**平均每个架构 5.2 MiB**：发布列表多加一个架构，这一个 `.so` 就大约多这么多；
- PTX 只有 `compute_80`、`compute_89`、`compute_90` 三种，正好对上带 `+PTX` 的那几个 kernel 列表：Marlin 的 `8.0+PTX`、`9.0+PTX`，以及上面手算出的 `scaled_mm_c2x` 的 `8.9+PTX`。`compute_89` 只有 1 个条目，就是 `scaled_mm_c2x.cu` 这一个文件；
- 条目数近似等于「为这个架构编了几个 `.cu`」：sm_120 有 82 个，sm_86 有 50 个，各个 kernel 自己的架构列表不同，数目就不同。字节数是 fatbin 里存放的大小，vLLM 在 CUDA 13 上给 `nvcc` 加了 `--compress-mode=size`，条目压缩存放；
- **FA2 整个扩展只为 8.0 编**：fatbin 283.4 MiB 全是 sm_80 的 SASS（221.4 MiB）和 compute_80 的 PTX（62.0 MiB）。按上面的规则 1，sm_80 的 SASS 在 H100（9.0）、B200（10.0）上不能用，这两种卡上如果走到 FA2，只能靠规则 2 由驱动把 PTX 现编，时间花在第一次加载上，结果写进驱动的 PTX 缓存；
- FA3 只有 sm_90 的 SASS（113.5 MiB），没有 PTX，在 9.0 以外的 GPU 上没有可用的机器码。

列表之外的 GPU 也是这两种结局：有 PTX 的 kernel 由驱动现编，没有的调用时报 `no kernel image is available for execution on the device`。vLLM 只给少数 kernel 留 PTX，`CMakeLists.txt` 的注释说顶层 `TORCH_CUDA_ARCH_LIST` 里的 `+PTX` 不保留，「If a kernel really needs PTX, add `+PTX` to that kernel's component-specific arch list」。

### 3. 包体积的账

wheel 大小有硬上限。`.buildkite/check-wheel-size.py` 在 CI 里检查每个 wheel：

```python title=".buildkite/check-wheel-size.py：wheel 大小上限（vLLM v0.28.0，节选）"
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
| vLLM 0.28.0 x86_64 wheel | 299.9 MiB | 7 个架构 |
| 其中 FA2 + FA3 | 160.8 MiB | 按 commit 构建进来 |
| FlashInfer 0.6.18 的 jit-cache（cu130，x86_64） | 969.1 MiB | 不在 PyPI，放在 GitHub Release 与 `flashinfer.ai/whl` |
| FlashInfer 0.6.18 的 cubin | 1492.6 MiB | 同上 |

Table: 包体积的账（vLLM v0.28.0、FlashInfer v0.6.18）

**说明**：

1. **体积的大头是按架构、按模板参数展开的 kernel**。vLLM 把它压在 500 MiB 以内靠三件事：每个 kernel 只为需要的架构编（上一节）；CUDA 12.9 的版本少编两个架构；DeepGEMM、MSA 这类不编，留给运行时 JIT；
2. **FlashInfer 选了另一种分法**：PyPI 上的主包只放源码（17.5 MiB），按模板参数展开的二进制放进按 CUDA 版本分开的预编译包，体积超过 PyPI 配额也没关系，因为它不在 PyPI 上；
3. 这两种分法的代价落在不同的人身上：vLLM 的做法让 `pip install vllm` 的用户拿到即用的 FlashAttention；FlashInfer 的做法让 `pip install` 的用户要么有 `nvcc` 现编、要么自己从另一个索引装预编译包。

### 4. 常见的构建与加载错误

> **`import vllm` 报 `undefined symbol`、调用 kernel 报 `no kernel image is available`，各是哪一层没对上，怎么查？[^q5]**

前三节的三层 ABI 和架构列表，任何一处没对上都会出错，只是出错的时刻不同。按第二章第 2 节那七步，先看错误出在哪一步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：构建与加载错误按出错的步骤分诊（vLLM v0.28.0）
flowchart LR
    Q{"错误出在哪一步"}
    B["<b>构建：cmake 配置与编译</b><br/>• nvcc not found<br/>• No supported CUDA architectures<br/>• WARNING：Pytorch version 2.13.0 expected"]
    I["<b>导入：import vllm</b><br/>• undefined symbol：.so 与 libtorch 或 CPython 对不上<br/>• 找不到 libcudart.so.13：CUDA 大版本对不上<br/>• FlashInfer 的 RuntimeError：三个包版本不一致"]
    C["<b>第一次调用 kernel</b><br/>• no kernel image：fatbin 里没有这块 GPU 能用的机器码<br/>• MissingJITCacheError：禁止了 JIT 又缺预编译"]
    N["<b>不报错，但没用上</b><br/>• has_flashinfer() 为假，后端换了<br/>• DeepGEMM 绑定导入失败，只打一行 INFO<br/>• _moe_C_stable_libtorch 导入失败被吞掉"]
    Q -- "cmake 阶段失败" --> B
    Q -- "进程启动时退出" --> I
    Q -- "启动成功，第一个请求失败" --> C
    Q -- "能跑，但慢或某功能不可用" --> N
```

**1、导入时 `undefined symbol`。**

- **症状**：`import vllm` 时抛 `ImportError`，信息里是 `undefined symbol: _ZN…`。`_C_stable_libtorch` 在 `vllm/platforms/cuda.py` 开头直接导入，它失败进程就退出；另外两处更隐蔽：`CudaPlatform.import_kernels` 用 `contextlib.suppress(ImportError)` 导入 `_moe_C_stable_libtorch` 和 `_qutlass_C`，失败时一行日志都没有，要到调用 MoE 算子时才出错；vLLM 自带的 DeepGEMM 绑定导入失败时，`vllm/utils/deep_gemm.py` 的 `_import_deep_gemm` 只在 INFO 级别打一行「Vendored deep_gemm not found either」，看上去像是没装，其实可能是 ABI 没对上；
- **定位**：
  1. 把符号还原成声明：`echo '_ZN2at4_ops7reshape4call…' | c++filt`。`at::`、`c10::` 开头的属于 libtorch，`_Py` 开头的属于 CPython；
  2. 对版本：`python -c "import torch; print(torch.__version__)"`，和 vLLM 钉的 `torch==2.13.0` 比；
  3. 看这个 `.so` 绑定了什么：`nm -D --undefined-only <.so> | c++filt | grep -c 'at::'`。stable ABI 的扩展是 0（第 1 节的图），非零说明它绑定了 libtorch 的 C++ 接口，只能配编译时的那个 PyTorch；
- **修法**：把 `torch` 换回钉住的版本；或者用当前的 `torch` 重新构建（`uv pip install -e .`）。如果是 `VLLM_USE_PRECOMPILED=1` 装的、又改过 C++ 代码，按安装文档的提示改成完整构建。

**例子**：环境里装着 vLLM 0.28.0，有人为了别的包把 `torch` 升到了另一个版本。`_C_stable_libtorch` 不受影响：它只用 C shim，PyTorch 2.11 及以后的都能加载。DeepGEMM 的绑定就不行了：它的 64 个 libtorch C++ 符号里，只要有一个在新版里改了参数类型，修饰名就变了，`dlopen` 失败；而 vLLM 只打一行 INFO，DeepGEMM 的 FP8 GEMM 不可用，相关的路径退到别的实现。**stable ABI 的扩展跨版本没事，不代表同一个 wheel 里的每个 `.so` 都没事**。

**2、调用时 `no kernel image is available for execution on the device`。**

- **症状**：进程起来了，第一次走到某个 kernel 时报这个错。PyTorch 初始化 CUDA 时还会对自己的 kernel 做一次检查，没有匹配的架构就警告「… with CUDA capability sm_XX is not compatible with the current PyTorch installation」（PyTorch 2.13 `torch/cuda/__init__.py` 的 `_check_cubins`）；
- **定位**：
  1. 查 GPU 的编号：`nvidia-smi --query-gpu=name,compute_cap --format=csv`，或 `torch.cuda.get_device_capability()`；
  2. 查二进制带了哪些架构：PyTorch 自己的看 `torch.cuda.get_arch_list()`；扩展的 `.so` 用 CUDA 工具包里的 `cuobjdump --list-elf <.so>` 列 SASS，`cuobjdump --list-ptx <.so>` 列 PTX；
  3. 套第 2 节的三条规则：有没有同一主版本、次版本不高于它的 SASS；有没有编号不高于它的 PTX；
- **修法**：用包含这个编号的 `TORCH_CUDA_ARCH_LIST` 重新构建。发布流水线对 CUDA 12.9 版本缺的 10.3、12.1 给的办法是：「please use CUDA 13 wheels or compile yourself on these new devices」。

**例子**：一块 B300（10.3）上装 vLLM 的 CUDA 12.9 版本。12.9 的 x86_64 列表是 `7.5 8.0 8.6 8.9 9.0 10.0 12.0`，按注释，10.3 是为了控制体积故意跳过的。通用 kernel 有 sm_100 的 SASS，按规则 1 在 10.3 上能跑。Blackwell 专用的几组 kernel（CUTLASS 的 sm100 FP8 `scaled_mm`、FP4、CUTLASS MLA）在 CUDA 12.x 下的列表是 `10.0a;10.1a;10.3a`，和目标列表取交集后只剩 `10.0a`，按规则 3 只能在 10.0 上跑，用到它们时就报这个错。换成 CUDA 13 的 wheel：这几组的列表改成 `10.0f;10.7f;11.0f`，`10.0f` 覆盖 10.x 一族，10.3 就有了可用的机器码。

**3、版本不匹配。**

| 哪一层没对上 | 症状 | 定位 | 修法 |
|---|---|---|---|
| 构建用的 PyTorch | CMake 打 WARNING「Pytorch version 2.13.0 expected for CUDA build, saw … instead」，构建继续 | `pip show torch` | 构建前装钉住的版本；否则编出的非 stable 扩展只能配这个版本用 |
| CUDA 大版本 | 导入时找不到 `libcudart.so.13` | `readelf -d <.so> | grep NEEDED` 看要的是 `.so.13` 还是 `.so.12`；`pip list | grep nvidia-cuda-runtime` | 整套换成同一个 CUDA 大版本：CUDA 12.9 的 vLLM wheel 带 `+cu129` 后缀，在 vLLM 自己的索引上 |
| FlashInfer 的三个包 | `import flashinfer` 抛 `RuntimeError` | `pip list | grep flashinfer`，看三个包的版本 | 装成同一个版本；`FLASHINFER_DISABLE_VERSION_CHECK=1` 只是跳过检查 |
| 构建时的 nvcc 与架构列表 | CMake 报「nvcc not found」，或「No supported CUDA architectures … Set TORCH_CUDA_ARCH_LIST for your GPU」 | `which nvcc`、`nvcc --version`、`echo $TORCH_CUDA_ARCH_LIST` | 设 `CUDA_HOME` 并把 `nvcc` 放进 `PATH`；把列表改成 `CUDA_SUPPORTED_ARCHS` 里有的架构 |

Table: 版本不匹配的四种情况（vLLM v0.28.0、FlashInfer v0.6.18）

**说明**：

- 「No supported CUDA architectures」的一个例子：`TORCH_CUDA_ARCH_LIST` 只写了 V100 的 `7.0`。CUDA 13.0 对应的 `CUDA_SUPPORTED_ARCHS` 最低是 7.5，没有一项不超过 7.0，松交集为空，vLLM 的 CMake 配置停在这条错误上。不设这个变量时，PyTorch 的 CMake 会探测本机 GPU 的编号作为列表；
- 这几种错误里，**最难查的是不报错的那一类**：能力探测失败、导入失败被吞、只打 INFO 日志，结果都是「换了实现」而不是「出了错」。排查性能或功能缺失时，先在启动日志里找 FlashInfer、DeepGEMM 这些库有没有真的被导入。

### 5. 小结

- 一个 `.so` 要同时对上 Python ABI、libtorch ABI 和 CUDA（工具包版本与 GPU 架构）；落到二进制上是依赖表和未定义符号表：stable ABI 的扩展只引用 C 函数，DeepGEMM 的绑定引用 64 个带参数类型的 libtorch C++ 符号和 130 个 CPython 符号；
- `nvcc` 为每个架构编一份 SASS，按需加一份 PTX，打成 fatbin；SASS 只在同一主版本内向上兼容，PTX 可由驱动现编；
- 架构列表是发布列表与 `CUDA_SUPPORTED_ARCHS` 的交集，再与每个 kernel 自己的列表取松交集；`_C_stable_libtorch` 每个架构的 SASS 平均 5.2 MiB；
- vLLM 的 wheel 有 500 MiB 的 CI 上限，FlashAttention 占了一半；FlashInfer 把预编译的二进制移出 PyPI；
- 构建、导入、调用三个时刻各有典型错误；最难查的是被吞掉、只留 INFO 日志的导入失败。

## 六、升级一个外部库：FlashInfer 0.6.16.post3 → 0.6.18

回到开头的任务。按前三章的三道关逐项走一遍。

### 1. 要改的四处

| 文件 | 改什么 | 谁检查它和别处一致 |
|---|---|---|
| `requirements/cuda.txt` | `flashinfer-python==0.6.18` | pip，在安装时 |
| `requirements/cuda.txt` | `flashinfer-cubin==0.6.18` | FlashInfer，在 `import` 时：和 `flashinfer-python` 不逐字相同就抛 `RuntimeError` |
| `docker/Dockerfile` | `ARG FLASHINFER_VERSION=0.6.18`（装 `flashinfer-jit-cache`） | FlashInfer，在 `import` 时：jit-cache 的版本要以 0.6.18 开头；和 `requirements/cuda.txt` 之间没有检查，只有一行注释 |
| `docker/versions.json` | 由 `tools/generate_versions_json.py` 从 Dockerfile 生成 | pre-commit 用 `--check` 比对 |

Table: 把 FlashInfer 升到 0.6.18 要改的地方（vLLM v0.28.0）

另外两处不用改，但要核对：

- `vllm/utils/flashinfer.py` 抄了一份 FlashInfer 的 cubin 下载地址 `FLASHINFER_CUBINS_REPOSITORY`，注释指向 FlashInfer 的 `cubin_loader.py`。0.6.18 里这个默认值没有变；
- jit-cache 要有对应 CUDA 版本的包。vLLM 的镜像默认 CUDA 13.0，0.6.18 有 `cu130`；0.6.18 没有发 `cu128` 的 jit-cache，用 CUDA 12.8 构建的镜像会装不上。

### 2. CI 与回归测试

`.buildkite/ci_config.yaml` 把 `requirements/cuda.txt` 和 `docker/Dockerfile` 都列在 `run_all_patterns` 里。按这份配置推断（没有看过实际的 CI 运行），改了它们，CI 不再按每个测试步骤声明的源文件依赖筛选，而是跑全部测试。这一点很要紧，因为 FlashInfer 相关的 kernel 测试步骤（如 B200 上的 `Kernels (B200)`）只把 `vllm/v1/attention/backends/flashinfer.py` 这类 vLLM 源文件列为依赖，不包括 `requirements/cuda.txt`。

测试要覆盖的面不小：v0.28.0 的 `vllm/` 下有 35 个文件导入 `flashinfer`，`tests/` 下有 17 个。GitHub 上 v0.6.16.post3 与 v0.6.18 两个 tag 的比较显示，0.6.18 比 0.6.16.post3 多 237 个提交；反过来，0.6.16.post3 有 29 个提交不在 0.6.18 的历史上，它们是打在补丁分支上的 `.post` 修复，要另外确认 0.6.18 里有等价的改动。

第三章说过 vLLM 只探测能力、不检查版本，这在升级时是一个陷阱：0.6.18 如果删掉或改名了某个子模块，`has_flashinfer_*` 返回假，vLLM 就静默换用别的后端，功能测试照样通过，只有性能变了。**能力探测把「接口不兼容」变成了「性能回归」**，要靠[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)里的基准才能发现。

### 3. 上线后的第一次启动

新镜像在一台 H100 上第一次启动时：

1. `import flashinfer` 时做两道版本检查，三个包都是 0.6.18 才能过；
2. jit-cache 里有的模块直接加载；没有的（默认配置之外的 head_dim、数据类型组合）在 `~/.cache/flashinfer/0.6.18/90a/` 里现编。挂载的持久卷上只有 0.6.16.post3 的目录，全部用不上；
3. 默认优化级别 `-O2` 下，vLLM 在 Hopper 及以上的 GPU 上预热时跑 FlashInfer 的 autotune，结果存在 `~/.cache/vllm/flashinfer_autotune_cache/<FlashInfer 版本>/<架构>/<配置哈希>/autotune_configs.json`。路径里同样带版本号，升级后第一次启动重新 autotune，启动时间再多一笔；调出来的选择变没变，按[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)的基准确认。

整个流程画在一起：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：把 vLLM v0.28.0 的 FlashInfer 升到 0.6.18 的流程
flowchart TB
    P["<b>改钉版本</b><br/>• requirements/cuda.txt 的两行<br/>• Dockerfile 的 FLASHINFER_VERSION（装 jit-cache 用）<br/>• 用 generate_versions_json.py 重新生成 versions.json"]
    B["<b>重建镜像</b><br/>• vLLM wheel 不用重编<br/>• 装 flashinfer-python、cubin、jit-cache 0.6.18"]
    T["<b>CI 跑全部测试</b><br/>• run_all_patterns 命中<br/>• FlashInfer 的 attention、MoE、GEMM、采样测试"]
    R["<b>性能回归基准</b><br/>• 能力探测失败会静默换后端<br/>• autotune 结果重新确认"]
    S["<b>上线</b><br/>• 首次启动：新的 JIT 目录<br/>• 默认配置之外的模块现编"]
    P --> B
    B --> T
    T -- "功能测试通过" --> R
    R -- "没有退化" --> S
    R -- "有退化：暂缓升级" --> P
```

### 4. 换成源码构建的依赖会怎样

假设要升的不是 FlashInfer，而是 vLLM 的 FlashAttention 分支。步骤变成：

1. 在 `vllm-project/flash-attention` 上提交改动，开发期间用 `VLLM_FLASH_ATTN_SRC_DIR` 指向本地检出；
2. 把 `vllm_flash_attn.cmake` 的 `GIT_TAG` 改成新的哈希（`cmake/` 也在 `run_all_patterns` 里，同样跑全量测试）；
3. **重编整个 vLLM wheel**。FA2 一个扩展解压后就有 293.7 MiB，编译量最大的部分正好在这里；本地开发可以用 ccache 或 sccache 缓存编译结果，vLLM 的 CI 用 sccache；
4. 新 wheel 要过 `check-wheel-size.py` 的 500 MiB 上限和 `check-torch-abi.py` 的 ABI 审计；
5. 随 vLLM 的下一个版本发布，用户升级 vLLM 就拿到了，不需要另装任何东西。

| 环节 | pip 钉版本（FlashInfer） | 按 commit 构建（FlashAttention 分支） |
|---|---|---|
| 改哪里 | `requirements/cuda.txt` 与 `Dockerfile` | `cmake/external_projects/*.cmake` 的 `GIT_TAG` |
| 要重编 vLLM 吗 | 不要 | 要，整个 wheel |
| 新增的检查 | 三个包的版本一致性 | wheel 大小、ABI 审计 |
| 用户拿到它 | 镜像用户直接拿到；`pip` 用户还要有 `nvcc` 或自装预编译包 | 升级 vLLM 即可 |
| 首次启动 | FlashInfer 的 JIT 目录换新 | 不变：FA 是 AOT 编好的 |

Table: 升级一个 pip 依赖与升级一个源码构建的依赖

### 5. 小结

- 升级 FlashInfer 改四处：`requirements/cuda.txt` 两行、`Dockerfile` 一行、生成的 `versions.json`；三个包之间由 FlashInfer 在导入时检查，requirements 与 Dockerfile 之间只有注释；
- 改了这两个文件 CI 会跑全量测试；但 vLLM 只探测能力，接口不兼容可能表现为静默换后端，要靠性能基准发现；
- 第一次启动换新的 JIT 目录，默认 AOT 配置之外的模块现编；
- 升级源码构建的依赖要重编整个 wheel、过体积与 ABI 检查，换来的是用户不用另装任何东西。

## 七、本文小结

1. **交付物有三类**：构建时编进 wheel 的（vLLM 0.28.0 的 wheel 299.9 MiB，FlashAttention 占一半；一个扩展经过 cmake 配置、nvcc 编译、链接、打包、pip 解压、`dlopen`，到第一次调用才挑机器码）、安装时 pip 装进来的（FlashInfer 拆成源码包和两个超过 1 GB 的预编译包）、运行时 JIT 编出来写进磁盘的（FlashInfer、DeepGEMM、Triton、CUDA 驱动的四类缓存）。
2. **外部算子有三种接入方式**：按 commit 从源码构建（vLLM 的 8 个 `external_projects`，5 个钉自己组织下的仓库，3 个钉上游），引擎能改代码、统一编译设置，代价是构建、体积、ABI 都算在引擎头上；pip 钉版本（FlashInfer `==0.6.16.post3`），跟上游节奏、一个环境只能一个版本；运行时接入（vLLM 插件、SGLang 的 kernel hub），引擎不发版就能多一个实现，兼容性交给部署者。
3. **vLLM 与 SGLang 钉不同的 FlashInfer**，两个引擎不能装进同一个环境，修复到达的时间不同，JIT 缓存也各编各的。
4. **JIT 与 AOT 不是二选一**：FlashInfer 先找预编译的 `aot_path`，没有才拿文件锁现编，缓存路径带版本与架构；预编译包是 JIT 的缓存预热，为了体积会故意漏掉一些组合（head_dim 512）。JIT 的代价是首次启动时间、缓存的存放、以及二进制随本机 `nvcc` 而变。
5. **一个 `.so` 要对上三层 ABI**：Python（`abi3` 还是每个 CPython 一份）、libtorch（stable ABI 兼容 PyTorch ≥ 2.11，还是绑定 C++ 接口）、CUDA（工具包版本与 GPU 架构）。落到二进制上是依赖表和未定义符号表：`_C_stable_libtorch` 引用 0 个 libtorch C++ 符号，DeepGEMM 的绑定引用 64 个，参数类型编在修饰名里。
6. **架构列表决定体积**：`nvcc` 为每个架构编一份 SASS，按需加 PTX，打成 fatbin；发布列表与 `CUDA_SUPPORTED_ARCHS` 取交集，再与每个 kernel 的列表取松交集。`_C_stable_libtorch` 的 77.2 MiB 里 fatbin 占 52.9 MiB，每个架构的 SASS 平均 5.2 MiB；CI 卡 500 MiB，CUDA 12.9 的版本为此少编两个架构。
7. **构建与加载错误按时刻分诊**：构建时是 `nvcc` 与架构列表，导入时是 `undefined symbol`（`.so` 与 libtorch / CPython 不配）和版本检查，调用时是 `no kernel image`（fatbin 里没有这块 GPU 能用的机器码）；最难查的是被吞掉或只打 INFO 的导入失败。
8. **升级一个 pip 依赖**改钉版本、重建镜像、跑全量测试、核对性能；能力探测会把接口不兼容变成静默的性能回归。升级一个源码依赖要重编整个 wheel，换来的是用户不用另装。

## 八、自测

1. 在一台没有安装 CUDA 工具包的机器上 `pip install vllm==0.28.0`，`vllm.utils.flashinfer.has_flashinfer()` 返回什么？为什么？

   <details markdown="1"><summary>答案</summary>
   返回假。`flashinfer-python` 会被装上，但 `setup.py` 把 `flashinfer-cubin` 从依赖里删掉了（它不在 PyPI），机器上又没有 `nvcc`，FlashInfer 的 kernel 既没有现成的 cubin 也没法 JIT 编译。`has_flashinfer()` 在「没有 cubin 包且找不到 nvcc」时返回假，依赖 FlashInfer 的后端退到别的实现。
   </details>

2. 升级时只把 `requirements/cuda.txt` 里的 `flashinfer-python` 改成 0.6.18，忘了改 `flashinfer-cubin` 那一行。会在什么时候、以什么方式出错？

   <details markdown="1"><summary>答案</summary>
   pip 会装上 `flashinfer-python` 0.6.18 和 `flashinfer-cubin` 0.6.16.post3。第一次 `import flashinfer`（导入 `flashinfer.jit.env`）时，`_get_cubin_dir` 发现两者版本不逐字相同，抛 `RuntimeError`，提示装同一个版本，或设 `FLASHINFER_DISABLE_VERSION_CHECK=1` 绕过。
   </details>

3. 同一台 H100 上，一个虚拟环境装 vLLM 0.28.0，另一个装 SGLang 0.5.19，都用默认设置。两边的 FlashInfer JIT 产物会写到哪里？能共用吗？

   <details markdown="1"><summary>答案</summary>
   vLLM 那边写到 `~/.cache/flashinfer/0.6.16.post3/90a/cached_ops/`；SGLang 在 `import sglang` 时把 `FLASHINFER_WORKSPACE_BASE` 设成 `~/.cache/sglang`，写到 `~/.cache/sglang/.cache/flashinfer/0.6.18/90a/cached_ops/`。不能共用：版本号不同，目录不同，即使基准目录相同，也会落在两个版本子目录里。
   </details>

4. 生产镜像装了 `flashinfer-jit-cache` 0.6.18 并设置了 `FLASHINFER_DISABLE_JIT=1`。部署一个走 FlashInfer FA2 prefill、head_dim 为 512 的模型，会怎样？

   <details markdown="1"><summary>答案</summary>
   第一次调用这个 attention 时抛 `MissingJITCacheError`。FlashInfer v0.6.18 的 AOT 默认配置为了减小 jit-cache 的体积，没有预编 head_dim 512 的 FA2 kernel，`aot_path` 不存在；`build_and_load` 拿锁后检查到 `FLASHINFER_DISABLE_JIT`，不编译，直接报错。不设这个变量的话，会在 `~/.cache/flashinfer/0.6.18/90a/` 里现编。
   </details>

5. vLLM v0.28.0 的 x86_64 发布列表是 `7.5 8.0 8.6 8.9 9.0 10.0 12.0`，用 CUDA 13.0 编译时 `CUDA_SUPPORTED_ARCHS` 里有 8.7 和 11.0。为什么 x86_64 的 wheel 不为这两个架构编？在一块列表之外的 GPU 上，Machete 这类只有 `9.0a` 的 kernel 会怎样？

   <details markdown="1"><summary>答案</summary>
   8.7（Orin）和 11.0（Thor）是 aarch64 平台的芯片，发布流水线的注释写着「aarch64-only targets」，只放进 aarch64 的列表；架构列表每多一项，所有通用 kernel 都多一份机器码，wheel 更大、编译更久。只有 `9.0a` 的 kernel 没有 PTX，在 9.0 以外的 GPU 上没有可用的机器码，真的被调用就报 no kernel image is available for execution on the device。
   </details>

6. `third_party/deep_gemm/_C` 为什么在 vLLM 的 ABI 审计白名单上？除了 Python 版本，它还对用户机器提出了什么要求？

   <details markdown="1"><summary>答案</summary>
   它用 pybind11 的 `PYBIND11_MODULE` 绑定，直接使用 libtorch 的 C++ 接口和 CPython 的私有符号，不是 stable ABI，所以在白名单上，并且要为每个 CPython 版本各编一份。它的 kernel 在运行时 JIT 编译，所以 wheel 里带了 800 多个头文件，用户机器上要有 CUDA 工具包（`nvcc`），编译产物写进 `~/.cache/vllm/deep_gemm/`。
   </details>

7. vLLM 0.28.0 wheel 里的 `_vllm_fa2_C.abi3.so` 只含 sm_80 的 SASS 和 compute_80 的 PTX。在 A10（8.6）、H100（9.0）上加载这里的 FA2 kernel，各用的是哪一份机器码？

   <details markdown="1"><summary>答案</summary>
   A10 用 sm_80 的 SASS：SASS 在同一主版本内、次版本不低于它的 GPU 上能跑，8.6 满足。H100 不能用 sm_80 的 SASS（主版本不同），只能由驱动把 compute_80 的 PTX 现编成 sm_90 的机器码，第一次加载时多花编译时间，结果写进驱动的 PTX 缓存（`CUDA_CACHE_PATH`）。
   </details>

8. 某人把环境里的 `torch` 从 2.13.0 换成了另一个版本，之后 vLLM 能启动，但 DeepSeek 的 FP8 模型明显变慢，日志里有一行 INFO：「Vendored deep_gemm not found either」。最可能的原因是什么？怎样确认？

   <details markdown="1"><summary>答案</summary>
   wheel 里的 DeepGEMM 绑定（`third_party/deep_gemm/_C.cpython-3XX…so`）直接用 libtorch 的 C++ 接口，未定义符号表里有 64 个 `at::` / `c10::` 符号，只能配编译时的 `torch==2.13.0`。换了 `torch` 后导入它报 `ImportError`（undefined symbol），`_import_deep_gemm` 只打这行 INFO，DeepGEMM 不可用，相关路径退到别的实现。确认：在同一个环境里运行 `python -c "import vllm.third_party.deep_gemm"`，看完整的错误信息，用 `c++filt` 还原报出的符号，再对 `torch.__version__`。修法是装回 `torch==2.13.0`。`_C_stable_libtorch` 只用 stable ABI，不受影响，所以 vLLM 本身能启动。
   </details>

[^q0]: 改四处：`requirements/cuda.txt` 里 `flashinfer-python` 与 `flashinfer-cubin` 两行改成 `==0.6.18`，`docker/Dockerfile` 的 `ARG FLASHINFER_VERSION`（装 `flashinfer-jit-cache`）改成 0.6.18，再用 `tools/generate_versions_json.py` 重新生成 `docker/versions.json`。另外核对 `vllm/utils/flashinfer.py` 抄的 cubin 下载地址、以及 0.6.18 是否有镜像所用 CUDA 版本的 jit-cache（有 cu129、cu130、cu134，没有 cu128）。vLLM 的 wheel 不用重编，只重建镜像；这两个文件在 CI 的 `run_all_patterns` 里，改了会跑全部测试，但 vLLM 只探测能力，接口不兼容可能变成静默换后端，还要跑性能基准。上线后第一次启动：导入时三个包要版本一致；JIT 目录换成 `~/.cache/flashinfer/0.6.18/90a/`，旧缓存全部用不上，jit-cache 默认配置之外的模块现编；autotune 结果要重新确认。详见[第六章](#六升级一个外部库flashinfer-0616post3--0618)。

[^q1]: 两个引擎的 PyPI 元数据各写了一个 `==`（vLLM 0.28.0 是 `flashinfer-python==0.6.16.post3`，SGLang 0.5.19 是 `==0.6.18`），pip 无解，两者不能装进同一个 Python 环境，也不能在一个进程里同时使用。0.6.17、0.6.18 里的修复只有 SGLang 的用户拿到；FlashInfer 的 JIT 缓存路径带版本号，两边各编各的（SGLang 还把缓存基准目录挪到 `~/.cache/sglang/`）；FlashInfer 改了接口，SGLang 能立刻跟进，vLLM 要到下次改钉版本才发现。详见[第三章](#三引入外部算子的三种方式)。

[^q2]: 按 commit 从源码构建（vLLM 的 8 个 `external_projects`）适合引擎要改它的代码、要用统一的编译设置与架构列表、或上游没有可用发布的库，代价是构建时间、wheel 体积和 ABI 都由引擎承担，升级要重编整个 wheel。pip 钉版本（FlashInfer）适合接口稳定、自己发版并负责预编译的库，代价是只能跟上游节奏、一个环境只能一个版本。运行时接入（vLLM 的 `vllm.general_plugins` 插件、SGLang 经 `kernels` 包从 Hugging Face Hub 下载 kernel）适合只有部分部署需要、引擎不想维护的实现，引擎不必发版，代价是兼容性交给部署者，出错时只表现为能力探测失败、静默回退。详见[第三章第 5 节](#5-三种方式的对照)。

[^q3]: vLLM 先用 `has_flashinfer()` 判断：没有 `flashinfer` 包，或既没有 `flashinfer-cubin` 又找不到 `nvcc`，就不用 FlashInfer。FlashInfer 没有源码的 kernel（trtllm-gen、cuDNN 等）先从 `flashinfer-cubin` 包取，没有就从 NVIDIA 制品库下载到 `~/.cache/flashinfer/cubins/` 并校验 sha256。有源码的模块由 `build_and_load` 加载：先不加锁地看 `flashinfer-jit-cache` 包里有没有 `aot_path`，有就加载；没有就拿 `lock_path` 的文件锁再查一次；设了 `FLASHINFER_DISABLE_JIT` 就抛 `MissingJITCacheError`；否则用 ninja 和 `nvcc` 编进 `~/.cache/flashinfer/<版本>/<架构>/cached_ops/<模块名>/` 再加载。详见[第四章](#四jit-与-aot二进制在什么时候编出来)。

[^q4]: wheel 是 `cp38-abi3`：vLLM 的扩展用 `USE_SABI` 编、只调用 CPython 的稳定接口（limited API），一份 `.so` 给所有 Python 版本用。DeepGEMM 的绑定用 pybind11 的 `PYBIND11_MODULE`，会链接 CPython 的私有符号，做不成 `abi3`，所以构建时按 `requires-python = ">=3.10,<3.15"` 准备 5 个解释器，各编一份 `_C.cpython-3XX`。它同时直接用 libtorch 的 C++ 接口，在 vLLM 的 ABI 审计白名单上；kernel 在运行时 JIT，要求用户机器有 CUDA 工具包。读 wheel 里两个 `.so` 的未定义符号表可以看到差别：`_C_stable_libtorch.abi3.so` 只引用 1 个 CPython 符号（`PyModule_Create2`）、0 个 libtorch C++ 符号；DeepGEMM 的 `_C.cpython-312` 引用 130 个 CPython 符号（含 `_PyType_Lookup`）和 64 个 libtorch C++ 符号。Python 按 `EXTENSION_SUFFIXES` 的顺序先找带自己版本号的 `.so`，再找 `.abi3.so`。详见[第五章第 1 节](#1-一个-so-要对齐的三层-abi)。

[^q5]: `undefined symbol` 出在导入时：`.so` 的未定义符号表里有一个名字在已载入的库里找不到。`_ZN2at…`、`_ZN3c10…` 这类 C++ 修饰名把参数类型编进了名字，说明这个 `.so` 绑定了 libtorch 的 C++ 接口、只能配编译时的 PyTorch 版本；定位用 `c++filt` 还原符号、对 `torch.__version__` 与钉住的 `torch==2.13.0`、用 `nm -D --undefined-only` 看它引用了多少 `at::` 符号，修法是换回钉住的 `torch` 或重新构建。stable ABI 的 `_C_stable_libtorch` 只引用 C 函数，不受影响；DeepGEMM 绑定导入失败时 vLLM 只打 INFO 日志，`_moe_C_stable_libtorch` 的导入失败被吞掉。`no kernel image is available` 出在第一次调用 kernel 时：fatbin 里没有这块 GPU 能用的机器码（SASS 只在同一主版本、次版本不低于它的 GPU 上可用，PTX 可在编号不低于它的 GPU 上现编）；定位用 `nvidia-smi --query-gpu=compute_cap`、`torch.cuda.get_arch_list()`、`cuobjdump --list-elf`，修法是用含这个架构的 `TORCH_CUDA_ARCH_LIST` 重新构建，或换 CUDA 13 的 wheel（`10.0f` 这类族后缀覆盖 10.3 等小版本）。详见[第五章第 4 节](#4-常见的构建与加载错误)。
