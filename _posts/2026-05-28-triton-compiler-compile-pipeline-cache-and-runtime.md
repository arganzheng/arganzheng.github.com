---
layout: post
series: ml-compilers
title: "ML 编译器内部（12）：Triton 编译器（八）——编译流程、缓存与运行时：一次 kernel 调用走过的路"
subtitle: "The Triton Compiler VIII: The Path of One Kernel Call through Compilation, Cache and Runtime"
tags: [Compiler, Triton, GPU, CUDA, ROCm, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-28
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Triton v3.8.0（2026-08-28）发布于本文日期之后。

在 Python 里写 `add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)`，第一次要等编译，第二次几乎立刻返回。把 `n` 换掉，还是立刻返回；把 `BLOCK_SIZE` 换掉，又要等一次。关掉进程重开，参数和第一次一样，却不用再编译。

这些差别都由同一条路上的几个检查点决定：先查进程里的字典，再查磁盘上的目录，都没有才逐级编译；编完把机器码交给驱动，再把 Python 参数变成一组字节，启动 kernel。本文跟着这几次调用走一遍这条路。

贯穿本文的核心问题是：

> **同一个 `@triton.jit` 函数，用不同的 `BLOCK_SIZE` 调、用 stride 为 1 与不为 1 的张量调、在 A100 与 H100 上调，各产生几个 cache 目录？[^q0] 改了 Triton 的一个 pass 之后，旧的 cache 为什么仍然会被命中，怎样让它失效？[^q1]**

## 一、总览

本文先看现象，再逐段解释。第二章把 `add_kernel` 调用四次，每次只改一样东西，看哪几步被跳过。后面各章各解释其中一段：没命中时怎样编译，凭什么判断命中，编完留下了哪些数，这些数在启动时怎样用。全流程清楚之后，最后一章讲怎样从中间插手，换掉某一级产物。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先调用四次看哪几步被跳过，再解释没命中时怎样编、凭什么判断命中，最后是编完之后的加载、启动与中途替换
flowchart TB
    C2["<b>调用四次，看留下什么（第二章）</b><br/>• 首次调用要编译，磁盘上多一个目录<br/>• 只改 n 不编译，改 BLOCK_SIZE 要编译<br/>• 新进程从磁盘取回，也不编译"]
    subgraph GC["能不编译就不编译：先查缓存，没有才编（第三、四章）"]
        direction TB
        C3["<b>compile() 的循环（第三章）</b><br/>• 先查缓存，命中直接返回<br/>• 未命中才按后端的阶段表逐级调用<br/>• 每级产物写进同一个目录，组文件最后写"]
        C4["<b>缓存 key（第四章）</b><br/>• 五个成分拼起来取哈希，就是目录名<br/>• BLOCK_SIZE、特化、架构各改不同的成分<br/>• 只改 C++ 源码不重新构建，key 不变"]
        C3 -->|"凭什么判断命中"| C4
    end
    subgraph GR["编完之后：把机器码和参数交给驱动（第五、六章）"]
        direction TB
        C5["<b>元数据（第五章）</b><br/>• 编译时算出的数写进 .json<br/>• 11 个字段启动时用，3 个加载时用"]
        C6["<b>加载与启动（第六章）</b><br/>• 第一次启动才加载到驱动<br/>• 所有 kernel 共用一个 C launcher<br/>• Python 传 5 个参数，kernel 收到 6 个"]
        C5 -->|"谁来读这些字段"| C6
    end
    C7["<b>dump 与 override（第七章）</b><br/>• dump 把每一级产物另存一份<br/>• override 换掉某一级，后面照常编<br/>• 两者都在查缓存之后，要强制重编才生效"]
    C2 -->|"没命中时做了什么"| C3
    C4 -->|"目录里除了产物还有 .json"| C5
    C6 -->|"全流程清楚了，<br/>再从中间插手"| C7
    classDef gc fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef gr fill:#e8f5e9,stroke:#2e7d32,color:#222;
    classDef other fill:#fff3e0,stroke:#ef6c00,color:#222;
    class C3,C4 gc;
    class C5,C6 gr;
    class C2,C7 other;
```

**说明**：

- **调用四次，看留下什么**：四次调用各走到哪一步、磁盘上多了哪些文件（[第二章](#二调用四次看留下什么)）。
- **compile() 的循环**：一个不认识任何后端的循环，查缓存在它的最前面（[第三章](#三compile-的循环)）。
- **缓存 key**：五个成分各管什么；核心问题的两问都在这一章回答（[第四章](#四缓存-key)）。
- **元数据**：`.json` 里的 34 个字段，按谁来用分组（[第五章](#五元数据)）。
- **加载与启动**：机器码什么时候进驱动，Python 参数怎样变成 kernel 的参数（[第六章](#六加载与启动)）。
- **dump 与 override**：怎样看每一级产物，怎样换掉一级再接着编（[第七章](#七dump-与-override)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 调用四次，看留下什么 | 四次调用的结果<br/>两级缓存<br/>一次调用的全流程<br/>缓存目录里的 8 个文件 |
| 三 | `compile()` 的循环 | 先查缓存<br/>阶段表<br/>跨阶段的 `metadata`<br/>组文件<br/>从 IR 文件开始编 |
| 四 | 缓存 key | 五个成分<br/>代入四次调用<br/>核心问题第一问：12 个目录<br/>目录名怎样算<br/>改了 pass 为什么仍命中 |
| 五 | 元数据 | 启动时用的字段<br/>加载时用的字段<br/>编译时才有的数与加载后才有的数 |
| 六 | 加载与启动 | 惰性加载<br/>`load_binary`<br/>共用的 C launcher<br/>参数的字节<br/>`cuLaunchKernelEx` 的属性<br/>tensor descriptor |
| 七 | dump 与 override | 先 dump<br/>换掉一级<br/>为什么要强制重编<br/>`ir_override` 与 `USE_IR_LOC` |
| 八 | 本文小结 |  |
| 九 | 自测 | 4 道题 |

Table: 本文的章节安排

源码：`python/triton/compiler/compiler.py`、`python/triton/runtime/{cache,jit}.py`、`python/triton/knobs.py`、`include/triton/Tools/Sys/GetEnv.h`、`third_party/nvidia/backend/{compiler.py,driver.py,driver.c}`。文中的目录名、哈希、元数据和 PTX，是在 Linux CPU 机器上用 Triton v3.8.0 编译 `add_kernel` 得到的，目标 `cuda:80`。那台机器没有 GPU，`ptxas` 用一个只产生空文件的替身，所以 `.cubin` 是空的；进程内缓存、加载和启动按源码讲。

## 二、调用四次，看留下什么

### 1. 四次调用，每次只改一样

例子是 Triton 教程里的 `add_kernel`，把两个 fp32 向量相加：

```python title="add_kernel 与四次调用"
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offset = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask)
    y = tl.load(y_ptr + offset, mask)
    tl.store(out_ptr + offset, x + y, mask)

def call(n, block):
    grid = (triton.cdiv(n, block), )
    add_kernel[grid](x, y, out, n, BLOCK_SIZE=block)

call(98432, 1024)     # 第 1 次
call(65536, 1024)     # 第 2 次：只改 n
call(98432, 512)      # 第 3 次：和第 1 次比，只改 BLOCK_SIZE
# 退出 Python，重新启动
call(98432, 1024)     # 第 4 次：参数和第 1 次完全一样
```

`BLOCK_SIZE` 标了 `tl.constexpr`，是编译期常量：每个值编出一份不同的机器码。grid 是启动多少个 block，98432 ÷ 1024 向上取整是 97，65536 ÷ 1024 是 64，98432 ÷ 512 向上取整是 193。

![四次调用各走到哪一步](/img/in-post/triton-compiler-compile-pipeline-cache-and-runtime-four-calls.svg)

- **第 1 次**：两处都没有，五级编译全跑，再加载、启动。
- **第 2 次**：`n` 只是一个运行时参数，机器码不用变，直接启动。
- **第 3 次**：`BLOCK_SIZE` 变了，机器码也要变，从头编一遍。
- **第 4 次**：新进程的内存是空的，但磁盘上有第 1 次的产物，读回来加载即可。

> [!NOTE] 第 2 次能命中，有一个前提
> 65536 和 98432 都是 16 的倍数。编译器会按整数参数「是不是 1」「是不是 16 的倍数」给它分类，不同的类别编出不同的代码，这叫特化，[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)讲过为什么。把 `n` 从 98432 改成 98433，类别变了，就要重新编译。

### 2. 两级缓存，分别省掉什么

图里前两列是两级缓存：

| | 进程内缓存 | 磁盘缓存 |
|---|---|---|
| 是什么 | `JITFunction` 里每个设备一个字典，叫 `kernel_cache` | `~/.triton/cache/` 下每个 key 一个目录 |
| key 里有什么 | 每个参数的类型与特化，加编译选项 | 再加上编译器自己、kernel 源码、架构、环境变量 |
| 命中之后省掉 | 磁盘查找、编译、加载 | 编译 |
| 什么时候没了 | 进程退出 | 一直在，直到手动删 |

Table: 两级缓存的区别

进程内的 key 可以短，因为一个进程里编译器和架构不会变，字典又挂在这个函数自己身上。磁盘上的目录要给别的进程用，凡是能影响产物的东西都得写进 key。

### 3. 一次调用的全流程

把两级缓存、编译、加载、启动连起来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次 kernel[grid](...) 调用的全流程
flowchart TB
    jrun["<b>JITFunction.run</b><br/>• 给每个参数分类：dtype、constexpr、整除性<br/>• 拼出进程内的 key"]
    hit{"kernel_cache 命中？"}
    comp["<b>compile(ASTSource)</b><br/>• 五个成分拼成 key，对应一个目录<br/>• 命中就读文件<br/>• 否则跑阶段表"]
    ck["<b>CompiledKernel</b><br/>• 只读文件，不碰 GPU"]
    init["<b>_init_handles</b>，第一次启动时才进来<br/>• 先建 CudaLauncher：按签名算参数提取表<br/>• 再 load_binary：加载 cubin，查 n_regs、n_spills"]
    scratch["<b>CudaLauncher.__call__</b><br/>• 需要时分配 scratch"]
    launch["<b>launch（C 函数）</b><br/>• 从 Python 对象取出参数的字节<br/>• 填 params 数组<br/>• cuLaunchKernelEx"]
    jrun --> hit
    hit -- "否" --> comp --> ck --> init --> scratch --> launch
    hit -- "是" --> scratch
```

逐步播放四次调用，看字典和目录里各多了什么：

{% include anim.html name="triton-compiler-compile-pipeline-cache-and-runtime-cache-steps" title="add_kernel 四次调用走过的进程内缓存与磁盘缓存的逐步演示" %}

### 4. 磁盘上多了一个目录，8 个文件

第 1 次调用在 `~/.triton/cache/` 下建了目录 `VGGLQFRF353R5A7EXHNBYCEQWUJTDY43WUZX5AOHO52G6MHMP4UQ`，里面是：

| 文件 | 内容 |
|---|---|
| `add_kernel.source` | 前端产出的 TTIR，还没跑任何 pass |
| `add_kernel.ttir` | `make_ttir` 之后 |
| `add_kernel.ttgir` | `make_ttgir` 之后 |
| `add_kernel.llir` | `make_llir` 之后，LLVM IR |
| `add_kernel.ptx` | `make_ptx` 之后 |
| `add_kernel.cubin` | `make_cubin` 之后，ELF 格式的机器码 |
| `add_kernel.json` | 元数据：编译时算出的数 |
| `__grp__add_kernel.json` | 组文件：`child_paths` 列出上面 7 个文件的绝对路径 |

Table: 缓存目录里的文件

第 3 次调用另建了 `ABJOKXEIN3ZCOO4XQU4OFSEEUP7AJVM24PAAAI5CR4L5HKO5ZDEQ`，里面同样是 8 个文件。第 4 次没有新目录。目录名取决于 Triton 的构建和 `ptxas` 版本，换一台机器多半不一样。

> [!NOTE] 几个改变缓存位置与内容的环境变量
> - `TRITON_CACHE_DIR`：换掉缓存的根目录。
> - `TRITON_STORE_BINARY_ONLY=1`：各级产物里只存 `cubin` / `hsaco` 和元数据，生产环境省磁盘。
> - `TRITON_ALWAYS_COMPILE=1`：忽略命中，每次都重编，调试用。
> - `TRITON_CACHE_MANAGER`、`TRITON_REMOTE_CACHE_BACKEND`：换成自己的缓存实现，例如放到共享存储，让多台机器不必各编一遍。

## 三、`compile()` 的循环

### 1. 三步：算 key，查目录，没有才逐级编

进程内没命中，就进 `compile()`。它做三件事：

1. 把能影响产物的东西拼成 key，取哈希，得到一个目录；
2. 目录里组文件齐全，就读回来，**直接返回**；
3. 否则按后端给的阶段表一级一级编，每级产物写进这个目录。

```python title="python/triton/compiler/compiler.py：compile() 的骨架"
def compile(src, target=None, options=None, _env_vars=None):
    backend = make_backend(target)                                   # ① 按架构选 NVIDIA 或 AMD 后端
    ...
    key = get_cache_key(src, backend, options, env_vars=env_vars)    # ② 五个成分
    hash = hashlib.sha256(key.encode("utf-8")).hexdigest()
    fn_cache_manager = get_cache_manager(hash)                       #    一个 hash 一个目录
    ...
    if not always_compile and metadata_path is not None:
        return CompiledKernel(src, metadata_group, hash)             # ③ 命中：到此为止

    metadata = {
        "hash": hash,
        "target": target,
        **options.__dict__,
        **env_vars,
    }
    stages = dict()
    backend.add_stages(stages, options, src.language)                # ④ 后端填阶段表
    first_stage = list(stages.keys()).index(src.ext)
    if ir_source:
        first_stage += 1                                             # ⑤ 源是 IR 文件：跳过它自己那一级
    ...
    module = src.make_ir(target, options, codegen_fns, module_map, context)
    ...
    for ext, compile_ir in list(stages.items())[first_stage:]:
        next_module = compile_ir(module, metadata)                   # ⑥ 每级都能往 metadata 里写
        ...                                                          # ⑦ override → 存缓存 → dump
        module = next_module
    ...
    fn_cache_manager.put_group(metadata_filename, metadata_group)    # ⑧ 组文件最后写
    return CompiledKernel(src, metadata_group, hash)
```

③ 的位置很要紧：⑦ 里的 override 和 dump 都排在它后面，所以缓存命中时这两件事根本不会发生。[第七章](#七dump-与-override)要用到这一点。

### 2. 阶段表由后端给

`compile()` 不知道任何一级在做什么，只按顺序调用。`add_stages` 往字典里填「扩展名 → 函数」：

| 后端 | 阶段 |
|---|---|
| NVIDIA | `ttir` → `ttgir` → `llir` → `ptx` → `cubin` |
| AMD | `ttir` → `ttgir` → `llir` → `amdgcn` → `hsaco` |

Table: 两个后端的阶段表

要接一种新硬件，换的就是这张表。Gluon 写的 kernel 直接从 `ttgir` 开始，表里没有 `ttir` 这一级。

### 3. `metadata`：一路带着走的字典

有些数要编到某一级才知道，后面却要用。例如 shared memory 要多少字节，到 `make_llir` 才定，启动 kernel 时必须告诉驱动。`compile()` 的办法是传一个可变字典：每一级除了返回产物，还可以往里写。

- `make_ttgir` 写 `tensordesc_meta`；
- `make_llir` 写 `shared`、`tmem_size` 和 scratch 的大小；
- `make_ptx` 写 `name`，即 kernel 的入口名。

最后整个字典序列化成 `.json`。[第五章](#五元数据)讲谁来读它。

### 4. 组文件最后写，读到它就说明整组完整

多个进程可能同时编译同一个 kernel，例如一台机器上的 8 个 rank。读的一方不能读到写了一半的目录。Triton 用两步保证：

- 每个文件先写到临时名字，再用 `os.replace` 改名，改名是原子的；
- 7 个文件都写完，最后才写 `__grp__add_kernel.json`。

读的时候反过来：先找组文件，再确认它列出的文件都在，缺一个就算没命中。两个进程撞上时各编一遍，后写的盖掉先写的，内容一样，不会出错。

### 5. 从一个 IR 文件开始编

⑤ 处的源不一定是 Python 函数，也可以是一个 IR 文件：`triton.compile("add_kernel.ttgir", target=...)`。文件被当作 `ttgir` 这一级的产物，从 `llir` 接着编。能这样用的只有 `.ttir` 和 `.ttgir`：

- `.llir` 是 LLVM IR 文本，这条路会拿 MLIR 的解析器去读，读不了；
- `.ptx` 没有对应的 module 可以交给下一级。

[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)里「改一段 TTGIR 再编回去」的做法就建立在这上面。

## 四、缓存 key

### 1. 五个成分

```python title="python/triton/runtime/cache.py：get_cache_key 的五个成分"
def get_cache_key(src, backend, backend_options, env_vars):
    key = f"{triton_key()}-{src.hash()}-{backend.hash()}-{backend_options.hash()}-{str(sorted(env_vars.items()))}"
    return key
```

| 成分 | 内容 | 什么会改变它 |
|---|---|---|
| `triton_key()` | Triton 版本号<br/>`runtime/cache.py`、`compiler/`、`backends/`、`language/` 下各 Python 模块的 SHA-256<br/>整个 `libtriton.so` 的 SHA-256 | 升级 Triton<br/>改 Python 侧的编译器代码<br/>重新构建 `libtriton.so` |
| `src.hash()` | kernel 的源码与起始行号<br/>它调用的其他 `@jit` 函数<br/>用到的全局 `constexpr`<br/>参数类型、特化、`constexpr` 实参 | 改 kernel<br/>在它上面加一行<br/>换 `BLOCK_SIZE`、dtype<br/>`n` 换了类别 |
| `backend.hash()` | NVIDIA：`ptxas` 版本与架构号<br/>AMD：整个 target，含 `gfx942` | 换架构<br/>换 `ptxas` 版本 |
| `options.hash()` | 全部编译选项：`num_warps`、`num_stages`、`num_ctas`、`maxnreg`、`arch`、`debug`……<br/>`extern_libs` 按文件**内容**算 | autotune 的每个配置<br/>换架构<br/>换 libdevice |
| `env_vars` | `GetEnv.h` 名单上的 39 个环境变量，只记当前设置了的，连同值 | 设或不设其中任何一个，如<br/>`MLIR_ENABLE_DUMP`、`DISABLE_LLVM_OPT`、`TRITON_F32_DEFAULT` |

Table: 缓存 key 的五个成分

把四次调用和另外两种改动代进去，看哪一格变：

![改一样东西，key 的哪一格变](/img/in-post/triton-compiler-compile-pipeline-cache-and-runtime-key-parts.svg)

`n` 从 98432 换成 65536，五格都没变：key 里只有「i32，16 的倍数」，没有 `n` 的值。

> [!NOTE] ir_override 只有路径进 key
> autotune 配置里可以写 `ir_override="path/to/x.ttgir"`，换掉某一级产物。它是一个编译选项，进 key 的是路径这个字符串，不是文件内容。改了文件、路径不变，仍会命中旧缓存。

### 2. 核心问题第一问：2 × 3 × 2 = 12 个目录

三种变化落在不同的成分上：

- **不同的 `BLOCK_SIZE`**：`constexpr` 实参进 `src.hash()`，每个值一个目录。
- **stride 为 1 与不为 1**：stride 是普通整数参数，按类别进 `src.hash()`，共三类。
  - 等于 1：提升成 `constexpr`，值直接写进代码；
  - 不等于 1、是 16 的倍数：带 `tt.divisibility = 16`；
  - 其余：不带属性。
- **A100 与 H100**：架构号 80 与 90 不同，`backend.hash()` 和 `options.hash()` 都变。两边从 TTGIR 起用的 Tensor Core 指令就不同，产物本来也不能共用。

三种变化互相独立，目录数相乘：2 个 `BLOCK_SIZE` × 3 类 stride × 2 种架构，最多 12 个目录。只用 stride = 1 和一种不为 1 的 stride，就是 2 × 2 × 2 = 8 个。

实际编三次可以看到同一条规则：

| 请求 | 特化里变了什么 | `src.hash()` | 目录 |
|---|---|---|---|
| n = 98432，块 1024 | — | `c81bf590…` | `VGGLQFRF…` |
| n = 98432，块 512 | `('constexpr', 512)` | `4b383937…` | `ABJOKXEI…` |
| n = 98433，块 512 | n 从 `('i32', 'D')` 变成 `('i32', '')` | `61d2a0f7…` | `NH5NDJPI…` |

Table: 三次编译的特化、源码哈希与目录

`D` 表示能被 16 整除。指针参数也这样分：地址是 16 的倍数，带 `D`；否则不带。

### 3. 目录名怎样算出来

key 是一长串文本，取 SHA-256 得到 32 字节，再用 base32 编成 52 个字符。`.json` 里的 `hash` 字段存着 SHA-256 的十六进制，可以自己对一遍：

```python title="从 hash 字段算出目录名"
import base64
h = "a98cb81625df771e83e4b9da1c0890b51331e39bb5337e81c777746f30ec7f29"
print(base64.b32encode(bytes.fromhex(h)).decode().rstrip("="))
# VGGLQFRF353R5A7EXHNBYCEQWUJTDY43WUZX5AOHO52G6MHMP4UQ
```

十六进制要 64 个字符，base32 只要 52 个。

### 4. 核心问题第二问：改了 pass，旧缓存为什么仍命中

`triton_key()` 看的是 Python 文件和 `libtriton.so`，不看 C++ 源码。改了 `lib/Dialect/TritonGPU/Transforms/Coalesce.cpp` 之后有两种情况：

- **没有重新构建**：`libtriton.so` 一个字节都没变，key 不变，命中旧缓存。这时改动本来也没有生效。
- **重新构建了**：`libtriton.so` 变了，`triton_key()` 变，所有 kernel 都会重编。

所以「改了 pass 仍命中」只有一个原因：**Python 实际加载的那份 `libtriton.so` 没有变**。或者忘了构建，或者构建产物装在另一个环境里。先看用的是哪一份：

```bash title="确认加载的是哪一份 Triton"
python -c "import triton; print(triton.__file__)"
# 再看同目录下 _C/libtriton.so 的修改时间
```

正确重新构建之后，旧缓存自然失效。不想等构建，或怀疑缓存有问题时，还有三种办法：

- 删掉 `~/.triton/cache`，或用 `TRITON_CACHE_DIR` 指到一个空目录；
- 设 `TRITON_ALWAYS_COMPILE=1`，忽略命中，产物覆盖同一个目录；
- 设一个在名单上、又不影响产物的环境变量，如 `MLIR_ENABLE_TIMING=1`，第五格变了，落到新目录。

第三种办法只对名单上的变量有效。`TRITON_PTXAS_PATH` 就不在名单上：换一个 `ptxas`，只有版本号不同时才会经 `backend.hash()` 改变 key。

反过来，自己打补丁加了一个影响产物的环境变量，却没登记进 `GetEnv.h` 的 `CACHE_INVALIDATING_ENV_VARS`，就会出现同一个 key 对应两种产物。为了防止漏登记，C++ 侧读环境变量都要经过 `GetEnv.h`，读到名单外的名字会触发断言（发布版构建若关掉了断言，就不会提醒）。

> [!NOTE] Java 经验参照：构建缓存的 key，和「改了代码没生效」的坑
> 五个成分合起来就是一个构建缓存的 key，Gradle 的增量构建用的是同一套思路：把任务的全部输入算成指纹，指纹没变就 `UP-TO-DATE`，复用上次的产物。
>
> | Triton | Gradle |
> |---|---|
> | `src.hash()` | 源文件内容 |
> | `options.hash()` | 编译参数 |
> | `backend.hash()`、`triton_key()` | 工具链版本 |
> | 名单上的环境变量 | 显式登记的输入 |
>
> Table: Triton 缓存 key 与 Gradle 构建输入的对应
>
> 坑也一样。Java 这边是「改了代码还是旧行为」，一查发现 classpath 上有个旧 jar；这里是「改了 pass 还是旧 cubin」，一查发现 `libtriton.so` 装在了另一个 venv 里。那边用 `-verbose:class` 看类从哪个 jar 加载，这边打印 `triton.__file__`。

## 五、元数据

### 1. 启动时用的 11 个字段

`add_kernel.json` 共 34 个字段。启动 kernel 时，launcher 要读其中 11 个：

| 字段 | 谁写的 | 启动时拿来做什么 | `add_kernel` 的值 |
|---|---|---|---|
| `num_warps` | 编译选项 | block 大小 = 32 × `num_warps` | 4 |
| `num_ctas` | 编译选项 | 一个集群几个 block | 1 |
| `shared` | `make_llir` | 告诉驱动要多少 shared memory | 0 |
| `global_scratch_size`、`global_scratch_align` | `make_llir` | 启动前按 grid 分配显存 | 0、1 |
| `profile_scratch_size`、`profile_scratch_align` | `make_llir` | 同上，给 profile 用 | 0、1 |
| `tensordesc_meta` | `make_ttgir` | 把 tensor descriptor 参数编码成硬件格式 | `[]` |
| `launch_pdl`、`launch_cooperative_grid` | 编译选项 | 两个启动属性 | `false` |
| `instrumentation_mode` | 编译选项 | 开了检查工具时多传一个指针 | 空 |

Table: 启动时用的元数据字段

`add_kernel` 不用 shared memory，所以 `shared` 是 0。换成 `[128, 128, 32]` 的 matmul，A、B 要先放进 shared memory，这个数就是 32768。

### 2. 加载时用的字段

加载机器码时另外用到 3 个：

- `name`：由 `make_ptx` 从 PTX 的 `.entry` 一行抓出来，用来在 cubin 里找到入口函数；
- `tmem_size`：由 `make_llir` 写，是 Blackwell 的 tensor memory 列数，超过硬件上限就报错；
- `target`：架构号决定 tensor memory 的上限取多少。

`shared` 和 `num_warps` 在加载时也会检查：shared memory 超过设备上限，或线程数超过这个 kernel 允许的最大值，都抛 `OutOfResources`。autotune 遇到这个异常就跳过该配置。

> [!NOTE] 剩下的 20 个字段，只给人看或给编译各级用
> - 身份：`hash`、`triton_version`、`backend_name`、`arch`、`warp_size`。
> - 编译选项：`num_stages`、`maxnreg`、`ptx_version`、`ptx_options`、`ir_override`、`extern_libs`、`debug`、`sanitize_overflow`、`enable_fp_fusion`、`enable_reflect_ftz`。
> - dot 与 fp8 的规则：`supported_fp8_dtypes`、`deprecated_fp8_dot_operand_dtypes`、`default_dot_input_precision`、`allowed_dot_input_precisions`、`max_num_imprecise_acc_default`。

### 3. 在 Python 里读它们

`compile()` 返回的 `CompiledKernel` 有几个入口：

- `k.metadata.shared`：`.json` 反序列化成的具名元组；
- `k.asm["ttgir"]`：各级产物的文本，按扩展名取，本系列的 IR 都是这样拿到的；
- `k.packed_metadata`：交给 launcher 的三个数 `(num_warps, num_ctas, shared)`；
- `k.n_regs`、`k.n_spills`：用了几个寄存器、溢出了多少。

最后两个**不在 `.json` 里**。NVIDIA 的寄存器分配由 `ptxas` 完成，Triton 自己不知道结果，要等 cubin 加载进驱动，再向驱动查。

## 六、加载与启动

### 1. 第一次启动才加载

构造 `CompiledKernel` 只读文件。第一次取 `kernel.run` 时，`_init_handles` 才做两件要 GPU 的事：建 launcher，加载 cubin。正因为推迟了，`compile()` 可以在没有 GPU 的机器上跑到底。

加载由 C 函数 `loadBinary` 完成：

```c title="third_party/nvidia/backend/driver.c：加载 cubin，查寄存器，必要时放开 shared memory 上限"
static PyObject *loadBinary(PyObject *self, PyObject *args) {
  ...
      cuModuleLoadData(&mod, data)
  ...
      cuModuleGetFunction(&fun, mod, name)
  ...
      cuFuncGetAttribute(&n_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fun)
  ...
      cuFuncGetAttribute(&n_spills, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fun)
  n_spills /= 4;
  ...
      &n_max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fun
  ...
  if (shared > 49152 && shared_optin > 49152) {
    if (CUDA_SUCCESS !=
        cuFuncSetAttribute(
            fun, CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE,
            CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY)) {
      ...
          cuFuncSetCacheConfig(fun, CU_FUNC_CACHE_PREFER_SHARED)
      ...
          fun, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
          shared_optin - shared_static
    }
  }
```

最后一段处理大块 shared memory。CUDA 默认每个 block 最多 48 KB（49152 字节），超过就要显式申请：

- 先试新接口 `SHARED_MEMORY_MODE`，新驱动支持；
- 失败了再走老办法，把动态 shared memory 的上限设成 `shared_optin`，即这块 GPU 允许的最大值（A100 是 163 KB，H100 是 227 KB）。

### 2. launcher：一个 C 函数服务所有 kernel

驱动的启动接口 `cuLaunchKernelEx` 要一个 `void *params[]`：第 i 项指向 kernel 第 i 个参数的字节，个数、顺序、宽度都要和 kernel 签名一致。Python 手上只有 `torch.Tensor`、`int`、`float` 对象。把后者变成前者，就是 launcher 的工作。

不同 kernel 的签名不同，但**取一个参数的动作只有固定几种**：取指针、取 4 字节整数、取 fp32……所以 Triton 不为每个 kernel 生成 C 代码，只有一个 C 函数 `launchKernel`，另外给它一张表，说明第 i 个参数用哪种动作。这张表由 `CudaLauncher` 在构造时算好，每个特化一份：

| 表 | 内容 | `add_kernel` 的值 |
|---|---|---|
| `kernel_signature` | 要传的参数各用哪个提取器，一个参数一字节 | `01 01 01 04` |
| `arg_annotations` | 每个 Python 实参是普通参数、tuple 还是 `constexpr` | 4 个普通参数，1 个 `constexpr` |

Table: CudaLauncher 交给 C 函数的两张表

编号 1 是指针，4 是 i32。每次启动，C 函数照表处理：

![launcher 怎样把 Python 参数变成 kernel 的参数](/img/in-post/triton-compiler-compile-pipeline-cache-and-runtime-param-bytes.svg)

1. 展平 tuple，跳过 `constexpr`。`BLOCK_SIZE` 已经编进机器码，kernel 的签名里没有它。
2. 对剩下的每个参数，查编号，在栈上开一块对应大小的空间，把值写进去。Tensor 调 `data_ptr()` 取地址，整数按 4 字节写。
3. 末尾追加两个 scratch 指针。本例两个大小都是 0，写空指针。
4. 调 `cuLaunchKernelEx`。

图右边是 `add_kernel.ptx` 里的声明，正好 6 个参数，和 `params[]` 逐个对应：

```text title="add_kernel.ptx 的入口签名"
.visible .entry add_kernel(
	.param .u64 .ptr .global .align 1 add_kernel_param_0,
	.param .u64 .ptr .global .align 1 add_kernel_param_1,
	.param .u64 .ptr .global .align 1 add_kernel_param_2,
	.param .u32 add_kernel_param_3,
	.param .u64 .ptr .global .align 1 add_kernel_param_4,
	.param .u64 .ptr .global .align 1 add_kernel_param_5
)
.reqntid 128
```

对应的 C 代码：

```c title="third_party/nvidia/backend/driver.c：launchKernel 的主干"
static PyObject *launchKernel(PyObject *self, PyObject *args) {
  ...
  if (!extractArgs(args_data, &list_idx, kernel_args, arg_annotations)) {
  ...
  int num_params = num_args + 2;
  void **params = (void **)alloca(num_params * sizeof(void *));
  ...
  for (Py_ssize_t i = 0; i < num_args; ++i) {
    Extractor extractor = getExtractor(extractor_data[i]);
    ...
      params[params_idx] = alloca(extractor.size);
    ...
    if (!extractor.extract(params[params_idx++], current_arg)) {
    ...
  }
  ...
  if (!extractPointer(params[params_idx++], global_scratch_obj)) {
  ...
  if (!extractPointer(params[params_idx++], profile_scratch_obj)) {
  ...
  _launch(gridX, gridY, gridZ, num_warps, num_ctas, launch_cooperative_grid,
          launch_pdl, shared_memory, (CUstream)_stream, (CUfunction)_function,
          params);
```

**说明**：

- 值为 1 的整数参数被提升成 `constexpr`，同样不传。所以 `n = 1` 那个特化的 `kernel_signature` 只有 3 个字节。
- 带 `D` 的参数照常传。「是 16 的倍数」只是编译时的假设，具体的值仍要在运行时给。
- 传进一个 CPU 上的 tensor 会在第 2 步报错：提取指针时会问驱动这个地址是不是 CUDA 认识的。
- `driver.c` 本身在第一次用到 CUDA 驱动时编成一个 Python 扩展模块并缓存，之后所有 kernel 共用。

scratch 是 kernel 运行时要用的一块临时显存，由 launcher 在启动前分配好，[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)讲过它什么时候出现。`.json` 里记的是一个 block 要多少字节，`CudaLauncher.__call__` 按「block 总数 × 每个 block 的大小」分配。

### 3. `_launch`：元数据变成启动属性

```c title="third_party/nvidia/backend/driver.c：_launch 填启动配置"
    config.gridDimX = gridX * num_ctas;
    config.gridDimY = gridY;
    config.gridDimZ = gridZ;

    config.blockDimX = 32 * num_warps;
    config.blockDimY = 1;
    config.blockDimZ = 1;
    config.sharedMemBytes = shared_memory;
```

第 1 次调用代进去：grid 是 97 × 1 × 1，block 是 32 × 4 = 128 个线程，和 PTX 里的 `.reqntid 128` 一致。block 永远是一维的，`tl.program_id(0)` 就是 block 的编号。

其余几个选项按需加成属性，最多 4 个：

| 条件 | 加的属性 | 作用 |
|---|---|---|
| `shared` 超过 228 KB | `SHARED_MEMORY_MODE` | 允许超大 shared memory |
| `launch_pdl` | `PROGRAMMATIC_STREAM_SERIALIZATION` | 允许和前一个 kernel 部分重叠 |
| `launch_cooperative_grid` | `COOPERATIVE` | 保证所有 block 同时驻留，可以互相同步 |
| `num_ctas` 不为 1 | `CLUSTER_DIMENSION`<br/>`CLUSTER_SCHEDULING_POLICY_PREFERENCE = SPREAD` | 几个 block 组成一个集群 |

Table: cuLaunchKernelEx 的可选属性

> [!NOTE] tensor descriptor 参数：一个 Python 对象展开成好几个参数
> TMA 用的 `TensorDescriptor` 描述一个多维张量的地址、shape 和 stride，[《异步硬件路径》](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html)讲它怎样被硬件使用。启动时它被展开成：
> - 一个 `CUtensorMap`：128 字节的硬件格式，由驱动的 `cuTensorMapEncodeTiled` 填，block shape 取自 `tensordesc_meta`；
> - 每个维度一个 i32 的 shape、一个 i64 的 stride。
>
> 二维的描述符就是 1 + 2 + 2 = 5 个参数，TTIR 里对应 `%arg0: !tt.tensordesc<128x32xbf16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i64`。

### 4. 第 2 次调用只剩哪几步

进程内命中之后，磁盘查找、编译、`_init_handles` 都不再发生，每次启动只剩两件事：

- Python 侧：给每个参数分类，拼 key，查字典；
- C 侧：照表取参数，调 `cuLaunchKernelEx`。

小 kernel 很多时，这部分开销会显出来。绕开 Python 侧那一步的办法，是提前调 `triton.compile` 拿到 `CompiledKernel`，以后直接启动它，PyTorch 的 Inductor 就这样做；CUDA graph 则把一串启动录下来整体重放。

## 七、dump 与 override

编译的结果不合意，想知道是不是某个 pass 的决定造成的，可以不改编译器：把某一级产物拿出来，手改，再放回流水线接着编。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：dump 与 override 在流程的哪里：查缓存在它们之前
flowchart TB
    Q{"查缓存：组文件齐全？"}
    R["<b>直接返回</b><br/>• 不 dump<br/>• 不看 override 目录"]
    subgraph L["每一级都走一遍：ttir、ttgir、llir、ptx、cubin"]
        direction TB
        A["<b>跑这一级的 pass</b>"]
        O{"override 目录里有<br/>同名文件？"}
        P["<b>用文件换掉这一级的产物</b><br/>• 打印 Overriding kernel with file"]
        S["<b>存进缓存目录，再 dump 一份</b>"]
        A --> O
        O -- "有" --> P --> S
        O -- "没有" --> S
    end
    Q -- "是，且没有强制重编" --> R
    Q -- "否，或强制重编" --> A
    classDef hot fill:#ffe0b2,stroke:#ef6c00,color:#222;
    class P hot;
```

### 1. 先 dump

假设第二章的脚本存成 `demo.py`，只留第 1 次调用：

```bash title="第一步：把每一级产物另存一份"
TRITON_KERNEL_DUMP=1 TRITON_ALWAYS_COMPILE=1 python demo.py
ls ~/.triton/dump/ZAN7LEFDAMACJKOHU2RCXJJF5VCVILBQ5KU4O4Q2HGC32SLS5WPA/
# add_kernel.ttir  add_kernel.ttgir  add_kernel.llir  add_kernel.ptx  add_kernel.cubin  add_kernel.sass
```

目录名是 `src.hash()` 的 base32，即 `c81bf590…`，不是缓存目录的 `VGGL…`。它只含源码与特化，不含编译器版本，这样改了编译器再跑，同一个 kernel 仍落在同一个目录，方便前后对比。

`add_kernel.sass` 是 `cuobjdump` 从 cubin 反汇编出来的机器指令，要有真的 `ptxas` 和 `cuobjdump` 才会生成。想看 SASS，从这里入手最方便。

### 2. 换掉一级

把 dump 出来的 `.ttgir` 复制到 override 目录下的**同名目录**，然后改它。这里把加法改成减法，结果一眼能看出来：

```bash title="第二步：改一处，放回去，强制重编"
H=ZAN7LEFDAMACJKOHU2RCXJJF5VCVILBQ5KU4O4Q2HGC32SLS5WPA
mkdir -p ~/.triton/override/$H
sed 's/arith.addf/arith.subf/' ~/.triton/dump/$H/add_kernel.ttgir > ~/.triton/override/$H/add_kernel.ttgir

TRITON_KERNEL_OVERRIDE=1 TRITON_ALWAYS_COMPILE=1 python demo.py
# Overriding kernel with file …/override/ZAN7…/add_kernel.ttgir
```

`make_ttgir` 照常跑完，它的产物被文件里的内容替换，后面的 `llir`、`ptx`、`cubin` 都从改过的 IR 编出来。原来 PTX 里的 8 条 `add.f32`，现在是 8 条 `sub.f32`。

实际用的时候，改的多半是换一个 layout，或删掉一个 `convert_layout`。

### 3. 为什么要强制重编

不加 `TRITON_ALWAYS_COMPILE=1`，同样的命令是这个结果：

| 环境变量 | 缓存 | 打印 `Overriding kernel with file` | PTX |
|---|---|---|---|
| 只有 `TRITON_KERNEL_OVERRIDE=1` | 命中 | 没有 | 和原来逐字节相同，8 条 `add.f32` |
| 再加 `TRITON_ALWAYS_COMPILE=1` | 忽略命中 | 有 | 8 条 `sub.f32` |

Table: override 时要不要强制重编

`compile()` 先查缓存。第一次运行已经把产物存进缓存，`TRITON_KERNEL_OVERRIDE` 又不在进 key 的名单上，key 没变，于是命中、返回，override 目录根本没人看。dump 也一样：命中时什么都不会写。**看到 `Overriding kernel with file` 这一行，才算生效。**

> [!WARNING] 改过的产物会留在缓存里
> 强制重编只是忽略命中，编完仍写回同一个缓存目录 `VGGL…`。之后去掉两个环境变量再跑，命中的就是改过的版本。试验时给 `TRITON_CACHE_DIR` 指一个临时目录，用完删掉，就不会混进正常的缓存。

### 4. 另外两个入口

- **`ir_override`**：写在 autotune 配置里，只对这个 kernel 的这个配置生效，适合一次试多个 kernel。它和 `TRITON_KERNEL_OVERRIDE` 二选一：设了环境变量，就不再看 `ir_override`。
- **`USE_IR_LOC=ttgir`**：后面各级的行号信息改为指向缓存里的 `.ttgir` 文件，不再指向 Python 源码。`ptxas` 带着 `-lineinfo` 编译，在 Nsight Compute 里就能把一条 SASS 对回 TTGIR 的某一行。

| 环境变量 | 作用 | 默认目录 |
|---|---|---|
| `TRITON_KERNEL_DUMP=1` | 每级产物另存一份 | `~/.triton/dump`，用 `TRITON_DUMP_DIR` 改 |
| `TRITON_KERNEL_OVERRIDE=1` | 有同名文件就换掉这一级 | `~/.triton/override`，用 `TRITON_OVERRIDE_DIR` 改 |
| `TRITON_ALWAYS_COMPILE=1` | 忽略缓存命中 | — |

Table: dump 与 override 的环境变量

## 八、本文小结

1. 一次调用先查进程内的字典，再查磁盘上的目录，都没有才编译。只改 `n` 而类别不变，直接启动；改 `BLOCK_SIZE` 要重编；换新进程，从磁盘读回来加载。
2. `compile()` 不认识任何后端：查缓存 → 按后端的阶段表逐级调用 → 每级产物写进同一个目录。组文件最后写，它在就说明整组完整。
3. 磁盘 key 有五个成分：编译器自己、kernel 源码与特化、`ptxas` 版本与架构、编译选项、名单上的环境变量。`BLOCK_SIZE`、stride 类别、架构互相独立，目录数相乘。
4. `triton_key()` 看 `libtriton.so`，不看 C++ 源码。改了 pass 仍命中，说明 Python 加载的那份 `.so` 没变。
5. `.json` 有 34 个字段，11 个启动时用，3 个加载时用。寄存器数与溢出不在里面，要加载后问驱动。
6. launcher 是所有 kernel 共用的一个 C 函数，每个特化只多一张「第 i 个参数怎样取」的表。`constexpr` 不传，末尾追加两个 scratch 指针。
7. dump 与 override 都排在查缓存之后，要配 `TRITON_ALWAYS_COMPILE=1` 才生效；改过的产物会写回缓存。

阶段表换成 AMD 的那一张，同一个 matmul 会编成什么样，见[《AMD 后端》](/triton-compiler-amd-backend-one-matmul-on-gfx942.html)。

## 九、自测

1. 一个 kernel 有参数 `(x_ptr, y_ptr, n, scale: float, BLOCK: tl.constexpr)`。用户以 `n = 1000`、`1024`、`1`，`scale = 0.5`、`1.0`，`BLOCK = 256`、`512` 的所有组合调用 12 次。产生几个缓存目录？

   <details markdown="1"><summary>答案</summary>
   6 个。

   - `n` 的三个值落在三类：1000 不是 16 的倍数（1000 = 62 × 16 + 8），1024 是，1 被提升为 constexpr。共 3 种。
   - `scale` 是 float，只有类型 `fp32` 进 key，值不进。共 1 种。
   - `BLOCK` 两个值，共 2 种。

   假设指针的对齐情况不变，3 × 1 × 2 = 6。12 次调用里每两次共用一个目录，进程内的 `kernel_cache` 也是 6 项。
   </details>

2. 团队把 `~/.triton/cache` 打包分发到训练集群，省去编译时间。哪些情况下目标机器会命中，哪些不会？

   <details markdown="1"><summary>答案</summary>
   命中要求 key 的五个成分全部相同：

   - 同一份 Triton（同版本的 wheel 即可，Python 文件和 `libtriton.so` 逐字节相同）；
   - 同样的 kernel 源码和特化；
   - 同样的 GPU 架构和 `ptxas` 版本；
   - 同样的编译选项；
   - 名单上的环境变量设得一样。

   不命中的常见原因：A100 换成 H100；有一台机器设了 `MLIR_ENABLE_DUMP`；还有**路径不同**。组文件里的 `child_paths` 是绝对路径，解压到另一个目录，列出的文件找不到，整组就算没命中。

   libdevice 的安装路径不同没有关系，NVIDIA 后端按它的内容算哈希。AMD 后端直接用选项的原样，路径不同 key 就不同。

   更稳妥的做法是用 `TRITON_REMOTE_CACHE_BACKEND` 接一个共享的远端缓存，它存的是相对名字。
   </details>

3. 为什么 `constexpr` 参数不出现在 launcher 的 `params[]` 里，带 `tt.divisibility = 16` 的参数却要传？把一个整数参数标成 `do_not_specialize`，对目录数和 launcher 有什么影响？

   <details markdown="1"><summary>答案</summary>
   `constexpr` 在前端就折叠进 IR，编出来的 kernel 签名里没有它。`tt.divisibility` 只是挂在参数上的假设，参数仍在签名里，值要在运行时给。

   标成 `do_not_specialize` 之后，这个参数不再分类，所有取值共用一份代码：

   - 目录数变少：之前三类都出现过的话，变成三分之一；
   - launcher 总是传它，值为 1 时也传；
   - 代价是编译器不知道它是 16 的倍数，相关的 load 可能合并不成宽的访存。
   </details>

4. 同事按下面的步骤做 override，跑出来的结果没有任何变化，也没有报错。为什么？怎样改？

   ```bash
   TRITON_KERNEL_DUMP=1 python demo.py          # 第一次运行，拿到 .ttgir
   # 改 .ttgir，放到 ~/.triton/override/<同名目录>/
   TRITON_KERNEL_OVERRIDE=1 python demo.py
   ```

   <details markdown="1"><summary>答案</summary>
   第一次运行已经把产物写进缓存。第二次运行时 key 的五个成分都没变，`compile()` 命中后直接返回，走不到检查 override 目录的那一步。没有打印 `Overriding kernel with file`，就是没有生效。

   第二条命令加上 `TRITON_ALWAYS_COMPILE=1`。最好同时用 `TRITON_CACHE_DIR` 指一个临时目录，免得改过的产物留在正常缓存里。
   </details>

[^q0]: 目录名是五个成分拼起来的 SHA-256。`BLOCK_SIZE` 是 constexpr，值进 `src.hash()`，每个值一个目录。stride 按类别进 `src.hash()`：等于 1、是 16 的倍数、其他，最多三个目录。A100 与 H100 的架构号不同，`backend.hash()` 和 `options.hash()` 都变，各一个目录。三种变化独立，两个 `BLOCK_SIZE` 时最多 2 × 3 × 2 = 12 个目录，每个目录一套完整产物。详见[第四章](#四缓存-key)。

[^q1]: `triton_key()` 看的是 Python 文件和整个 `libtriton.so`，不看 C++ 源码。只改 `.cpp` 没有重新构建，或构建产物装到了另一个环境，Python 加载的 `.so` 没变，key 就不变，旧缓存命中，改动也没有生效。先打印 `triton.__file__`，看同目录 `_C/libtriton.so` 的修改时间。正确重新构建后 key 自然改变；也可以删缓存目录、设 `TRITON_ALWAYS_COMPILE=1`，或设一个名单上的环境变量如 `MLIR_ENABLE_TIMING=1`。详见[第四章](#四缓存-key)。
