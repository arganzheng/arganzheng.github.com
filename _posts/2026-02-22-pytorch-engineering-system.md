---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（14）：PyTorch 的工程体系——一次改动如何安全地到达用户"
subtitle: "The Engineering System of PyTorch: How a Change Travels Safely from Commit to Production"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-02-22
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

前面十三篇讲的是 PyTorch **是什么、怎么运行**：Tensor 怎么存、Autograd 怎么记、算子怎么分发、Kernel 怎么写、编译器怎么融合、性能怎么测、多卡怎么通信。每一篇都在描述一个已经存在、并且正确运行的系统。

这一篇换一个问题：**它是怎么做到一直正确、一直可用的？[^q0]**

PyTorch 的 `native_functions.yaml` 里有两千多条算子声明（含重载），每个算子最多有十几种 dtype、两个以上后端、无数种 shape 和 stride 组合，还要在 eager、`torch.compile`、Meta、Autograd、分布式等模式下行为一致。每天有几十个 PR 合入主干，大约每两个月发一个小版本，用户的代码、C++ 扩展和已经保存的 checkpoint 都要在新版本上继续工作。

> **一个框架的工程体系，就是一次改动从写下到进入用户生产环境所经过的全部关卡，以及每个关卡守住什么。**

有两类工作会直接用到这些内容：

- **维护一个 C++ / CUDA 扩展**：怎样证明它算得对，PyTorch 换了版本它还能不能加载。
- **负责集群或镜像里 PyTorch 的升级**：哪些东西会坏，按什么顺序验证，坏了怎样退回去。

贯穿全文的例子是[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)做出的扩展包 `myops`，里面只有一个算子 `scale_shift(x, alpha, beta) = alpha * x + beta`。那一篇已经用 `opcheck` 和 `gradcheck` 验证过它，也解释了 ABI 为什么会坏；本篇讲这些工具背后的机制，最后让 `myops` 把所有关卡走一遍。

## 一、总览：一次改动的七个关卡

本篇按一次改动从源码到用户手里的先后顺序组织。第二到七章在框架维护者一侧，依次是构建、测试、性能、合入、发布和兼容承诺；第八章换到使用者一侧，是第七关；第九章的 `myops` 两侧都占：它依赖 PyTorch，又有自己的用户。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：维护者一侧的前六关，使用者一侧的第七关，再让树外扩展走一遍
flowchart TB
    subgraph MAINT["维护者一侧：前六关（第二至七章）"]
        direction TB
        C2["<b>第一关：本地构建能跑（第二章）</b><br/>• 从声明文件到 libtorch_*.so<br/>• 改实现与改 Schema 的重编范围"]
        C3["<b>第二关：结果正确（第三章）</b><br/>• 五种 oracle<br/>• OpInfo：一处声明，自动展开<br/>• 设备、容差与输入<br/>• gradcheck、确定性"]
        C4["<b>第三关：没有变慢（第四章）</b><br/>• 微基准与指令数<br/>• TorchBench 与编译器看板<br/>• 噪声、阈值与归因"]
        C5["<b>第四关：审查、CI 与合入（第五章）</b><br/>• 合入前后各跑什么<br/>• flaky 的处理流程<br/>• 审批与回滚"]
        C6["<b>第五关：发布（第六章）</b><br/>• 节奏与分支<br/>• wheel 矩阵<br/>• 平台支持窗口"]
        C7["<b>第六关：用户升级不坏（第七章）</b><br/>• 接口面的稳定程度<br/>• 算子 Schema 的 BC 与 FC<br/>• C++ API 与稳定 ABI<br/>• 序列化版本"]
        C2 -- "编得出来，再看结果对不对" --> C3
        C3 -- "对了，还要没变慢" --> C4
        C4 -- "检查交给 CI，审批后合入" --> C5
        C5 -- "主干上的提交随版本发出" --> C6
        C6 -- "wheel 带着兼容承诺到用户手里" --> C7
    end
    C8["<b>第七关：使用者如何跟随演进（第八章）</b><br/>• 固定哪些版本、跟多紧<br/>• 升级的八步<br/>• 兼容矩阵与回退"]
    C9["<b>实践终点：myops 走完七关（第九章）</b><br/>• 给 scale_shift 写 OpInfo<br/>• Benchmark、CI 矩阵与发布<br/>• Schema 快照与一次演进"]
    C7 -- "换到使用者一侧：怎样升级、回退" --> C8
    C8 -- "树外扩展两侧都占，把七关再走一遍" --> C9
    classDef maint fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef usr fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef prac fill:#fde7c8,stroke:#c98a00,color:#222
    class C2,C3,C4,C5,C6,C7 maint
    class C8 usr
    class C9 prac
```

**说明**：

- **第一关：本地构建能跑**。后面每一关验证的都是构建出来的 `libtorch_*.so`。为什么改一行 Schema 要重编大量文件，见[第二章](#二第一关本地构建能跑)。
- **第二关：结果正确**。标准答案来自五种 oracle，测试由 `op_db` 里的 `OpInfo` 与测试模板、设备、dtype 相乘生成（[第三章](#三第二关结果正确)）。
- **第三关：没有变慢**。CPU 侧开销数指令，GPU 侧与整模型看逐日曲线；难点在噪声、阈值与归因（[第四章](#四第三关没有变慢)）。
- **第四关：审查、CI 与合入**。合入前过 `pull` 和 `trunk` 两层，更慢的测试在合入后继续跑，红了就回滚（[第五章](#五第四关审查ci-与合入)）。
- **第五关：发布**。主干每天出 nightly，定期切出 release 分支，经 RC 发成正式版；每个版本是一组按 Python、加速后端、平台分格的 wheel（[第六章](#六第五关发布)）。
- **第六关：用户升级不坏**。兼容承诺按接口面分级：Python API 有弃用周期，算子 Schema 有自动检查，C++ API 没有保证但有一个稳定子集，序列化格式有版本号（[第七章](#七第六关用户升级不坏)）。
- **第七关：使用者如何跟随演进**。把驱动、CUDA、PyTorch、扩展、上层框架的版本写成一组，按顺序验证，坏了整组退回（[第八章](#八第七关使用者如何跟随演进)）。
- **实践终点**。`myops` 的测试、Benchmark、CI、发布和 Schema 检查（[第九章](#九实践终点让-myops-走完七关)）。

### 1. 关卡守住的三件事

七个关卡合起来给出三个保证：

| 要守住的 | 含义 | 谁来守 |
|---|---|---|
| 正确性 | 改了之后结果还对 | 主要由第二关守；第四关把它变成强制的 |
| 性能 | 改了之后没有变慢 | 主要由第三关守；合入之后用看板持续监测 |
| 兼容性 | 改了之后用户的东西还能用 | 主要由第六关守；第五关的 wheel 矩阵和第七关的升级流程是它的两端 |

Table: 工程体系要守住的三件事与对应的关卡

构建这一关不守任何一项，但三项都要在它的产物上验证。

### 2. 为什么框架的测试不能手写：组合爆炸

应用代码的测试是**枚举**：一个函数有几个分支，就写几个用例。框架的一个算子却要在很多个维度的每种组合下都正确。拿 `add` 算一遍，每个维度只取很少几个值：

| 维度 | 取哪些值 | 个数 |
|---|---|---:|
| dtype | float16、bfloat16、float32、int64、complex64 | 5 |
| 设备 | CPU、CUDA | 2 |
| shape | 标量、空、一维、二维、高维、需要广播 | 6 |
| 内存布局 | 连续、转置、带 offset 的切片 | 3 |
| 执行方式 | eager、`torch.compile`、反向 | 3 |

Table: 一个算子的测试维度（取值个数是为了说明而假设的）

$$5 \times 2 \times 6 \times 3 \times 3 = 540$$，这是一个算子。PyTorch 用来生成测试的算子清单大约有 700 个条目，$$540 \times 700 = 378\,000$$。

三十多万个组合，手写不可能，每个 PR 全跑一遍也不可能。后面几章的设计都是在应付这个数：第三章用数据驱动的方式**生成**测试，第五章把测试**分层**，第七章让接口面按稳定程度**分级**。

### 3. 本文的章节安排

| 章 | 主题 | 要回答的问题 |
|---|---|---|
| 二 | 第一关：本地构建能跑 | 改一个文件，要重编多少东西？ |
| 三 | 第二关：结果正确 | 凭什么说结果对？几十万个测试从哪来？ |
| 四 | 第三关：没有变慢 | 慢多少算变慢？怎样和噪声分开？ |
| 五 | 第四关：审查、CI 与合入 | 测试跑不完怎么办？主干红了怎么办？ |
| 六 | 第五关：发布 | 一个版本有多少个 wheel，我该装哪一个？ |
| 七 | 第六关：用户升级不坏 | 代码、C++ 扩展、模型文件，换了版本哪些还能用？ |
| 八 | 第七关：使用者如何跟随演进 | 什么时候升级，按什么顺序验证，坏了怎么退？ |
| 九 | 实践终点：让 `myops` 走完七关 | 一个扩展项目要有哪些文件？ |
| 十 | 本文小结 | |
| 十一 | 自测（6 道题） | |

Table: 本文的章节安排

> [!NOTE] Java 经验参照：七个关卡
> 这条链路的形状与 Java 开源项目相同：本地 `mvn verify` → PR 检查 → 合入 → 按固定节奏发版 → 用户改依赖的版本号。不同在规模和绑定：测试是几十万个实例而不是几千个；制品是按平台、Python、CUDA 分格的 wheel，而不是一个平台无关的 jar；用户升级时 C++ 扩展要重新编译，不是只改 `pom.xml` 里的版本号。

## 二、第一关：本地构建能跑

改动的第一步是在自己机器上编出来、加载、跑通一个测试。这一步多快，决定了后面所有验证的反馈周期。

### 1. 从源码到 `libtorch_*.so`

执行 `python -m pip install --no-build-isolation -v -e .` 之后依次发生四件事：

1. **配置**：pip 按 `pyproject.toml` 调用 scikit-build-core，由它执行 CMake，生成 `build.ninja`。
2. **生成代码**：torchgen 读 `native_functions.yaml`（算子的 Schema）和 `derivatives.yaml`（反向公式），生成算子注册、C++ 入口、Autograd 包装和 Python 绑定（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)讲过生成了哪些东西）。
3. **编译**：Ninja 把手写的和生成的上万个 `.cpp` / `.cu` 各编成一个目标文件。
4. **链接**：目标文件合成几个共享库。

| 产物 | 里面是什么 |
|---|---|
| `libc10.so`、`libc10_cuda.so` | 基础类型：`TensorImpl`、`Storage`、Allocator |
| `libtorch_cpu.so`、`libtorch_cuda.so` | 算子实现、Dispatcher、Autograd 引擎 |
| `libtorch_python.so` | Python 绑定 |
| `torch/_C.cpython-*.so` | 很薄的入口模块，`import torch` 加载它，它再链接到 `libtorch_python.so` |

Table: 构建得到的共享库

`myops` 编译出来的 `_C.so` 在运行时链接的就是前两行。后面讲 ABI 时会回到这张表。

### 2. 改实现和改 Schema，重编的范围不一样

同样改一行，改的是哪个文件，代价差很多：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：改一行实现与改一行 Schema 各触发哪些重编
flowchart TB
    subgraph IMPL["改实现：某个 Kernel 的 .cu 文件"]
        direction TB
        A1["改 aten/src/ATen/native/cuda/ 下的一个 .cu"]
        A2["重编这一个文件"]
        A3["重新链接 libtorch_cuda.so"]
        A1 --> A2 --> A3
    end
    subgraph SCHEMA["改 Schema：native_functions.yaml 里的一行"]
        direction TB
        B1["改 native_functions.yaml 的一行"]
        B2["<b>重新运行 torchgen</b><br/>• C++ 入口的头文件<br/>• 算子注册代码<br/>• Autograd 包装<br/>• Python 绑定"]
        B3["重编所有直接或间接包含这些头文件的 .cpp / .cu"]
        B4["重新链接各个 libtorch_*.so"]
        B1 --> B2 --> B3 --> B4
    end
    IMPL ~~~ SCHEMA
    classDef small fill:#e8f5e9,stroke:#2e7d32
    classDef big fill:#fff8e1,stroke:#f9a825
    class A1,A2,A3 small
    class B1,B2,B3,B4 big
```

**说明**：

- **改实现**只影响一个编译单元，所以调一个 Kernel 可以很快地反复试。
- **改 Schema** 会改变生成的头文件。C++ 的头文件是按文本包含进每个源文件的，头文件变一行，包含它的文件都要重编。
- 代价还不止编译：Schema 是对外的契约，改它还要过第七章的兼容检查。所以能只改实现就不动 Schema。

`myops` 同样如此：改 `csrc/scale_shift_cuda.cu` 只影响自己；改 `m.def(...)` 里的 Schema，反向、Fake 实现和用户保存的模型都受影响。

> [!NOTE] 什么时候需要自己从源码构建
> 官方 wheel 不再包含你的 GPU 架构时（第六章第 3 节）。构建前用 `TORCH_CUDA_ARCH_LIST="8.0;9.0"` 指定只为哪些架构生成代码；不设置会为所有支持的架构各编一份，构建时间和 `libtorch_cuda.so` 的体积都成倍增加。扩展也读这个变量，漏掉目标 GPU 的架构时，运行时报 `no kernel image is available`。

> [!NOTE] 扩展报错时怎样看到 C++ 那一侧
> Python 的调用栈到 `torch._C` 就断了。三个办法：
>
> - `TORCH_SHOW_CPP_STACKTRACES=1`：C++ 异常附带 C++ 调用栈。
> - `CUDA_LAUNCH_BLOCKING=1`：CUDA 错误在启动 Kernel 的那一行报出，而不是在之后某个同步点。
> - `compute-sanitizer python test.py`：检查 Kernel 里的越界访问和竞态，要同时设 `PYTORCH_NO_CUDA_MEMORY_CACHING=1`，否则越界到旁边的 Tensor 查不出来。

> [!NOTE] Java 经验参照：增量编译
> Maven / Gradle 的增量编译以类为单位：改一个方法体，通常只重编这个类，签名变了才波及依赖它的类。C++ 没有这层区分，头文件改任何一行，所有包含它的源文件都要重编。torchgen 的位置相当于 `generate-sources` 阶段的 protoc：输入是独立的声明文件，输出是参与编译的源码。

## 三、第二关：结果正确

### 1. 「对」的定义：五种 oracle

测试要有一个标准答案，测试领域把它叫 **oracle**。应用测试的 oracle 是需求：输入 X 应该输出 Y。框架算子的 oracle 没那么直接：`torch.matmul` 在随机输入上的正确输出是什么？PyTorch 用五种 oracle，每种覆盖一类错误：

| oracle | 检查什么 | 能发现什么 | 例子 |
|---|---|---|---|
| **参考实现** | 与一个更慢但更可信的实现比对 | 算法错误 | NumPy / SciPy<br/>`torch._refs` 里用基本算子写的 Python 实现<br/>float64 下的同一算子 |
| **数学恒等式** | 结果满足某个必然成立的关系 | 反向公式错误 | `gradcheck`：解析导数等于数值导数 |
| **跨后端一致** | CPU 与 CUDA 结果一致 | 某个 Kernel 的实现错误 | 同一个测试在两种设备上跑 |
| **跨模式一致** | eager 与 `torch.compile`、`out=` 变体、inplace 变体结果一致 | 编译器变换错误，变体没有同步修改 | `test_variant_consistency_eager`、Inductor 的 OpInfo 测试 |
| **元数据一致** | Meta / Fake 实现报的 shape、dtype、stride 与真实输出一致 | 编译时推断的形状与实际不符 | `test_fake`、`opcheck` |

Table: PyTorch 测试用的五种 oracle

前两种回答「算得对不对」，后三种回答「不同路径是否一致」。**一个新算子至少要有前两种之一**，否则跨后端一致只能证明两个实现错得一样。

> [!NOTE] torch._refs 的三种用途
> `torch._refs` 用基本算子（`torch._prims`）写了数百个算子的 Python 参考实现。它既是测试的标准答案，也是 `torch.compile` 分解算子的来源之一，还可以给新后端兜底。

### 2. OpInfo：声明一次，测试自动展开

总览里算过，一个算子的组合就有几百个。PyTorch 的做法是把两件事分开写：**算子是什么**写成一条数据，**要检查什么**写成一个模板，然后让框架把它们相乘。

#### 2.1 一条数据：OpInfo

`torch/testing/_internal/common_methods_invocations.py` 里有一个列表 `op_db`，约 700 个条目，每个条目是一个 `OpInfo`（或它的子类），记录一个算子和测试有关的信息。`add` 的条目节选：

```python title="op_db 里 add 的条目（节选）"
BinaryUfuncInfo('add',                               # OpInfo 的子类，专门描述二元逐元素算子
    ref=lambda input, other, *, alpha=1: (           # NumPy 参考实现：np.add 没有 alpha，这里补上
        np.add(input, other) if alpha == 1
        else np.add(input, np.multiply(alpha, other))),
    dtypes=all_types_and_complex_and(torch.bool, torch.bfloat16,
                                     torch.float16, torch.chalf),   # 支持哪些 dtype
    sample_inputs_func=sample_inputs_add_sub,        # 生成一组有代表性的输入
    supports_forward_ad=True,                        # 支持 forward-mode AD
    skips=(
        DecorateInfo(unittest.skip("Skipped!"),      # 精确到 测试类 × 测试函数 × dtype 的跳过
                     'TestCommon', 'test_numpy_refs',
                     dtypes=(torch.complex128,)),
        ...
    ),
)
```

其他常用字段有 `dtypesIfCUDA`（CUDA 上支持的 dtype 不同时用）、`supports_out`（有没有 `out=` 变体，默认有）、`error_inputs_func`（应当报错的输入和期望的错误信息）。

#### 2.2 一个模板：对清单里每个算子都成立的检查

`test/test_ops.py` 里的测试不写死算子，而是把算子当参数 `op` 收进来。`@ops(...)` 说明对哪些算子、哪些 dtype 展开：

```python title="test_ops.py 里的三个模板（函数体有简化）"
class TestCommon(TestCase):
    # !ref oi-nc
    @ops(op_db, allowed_dtypes=(torch.float32, torch.long, torch.complex64))
    def test_noncontiguous_samples(self, device, dtype, op):
        for sample in op.sample_inputs(device, dtype):
            expected = op(sample.input, *sample.args, **sample.kwargs)
            nc = sample.noncontiguous()                       # 同样的数值，换成不连续的内存
            actual = op(nc.input, *nc.args, **nc.kwargs)
            self.assertEqual(actual, expected)

    # !ref oi-ref
    @ops(_ref_test_ops, allowed_dtypes=(torch.float64, torch.long, torch.complex128))
    def test_numpy_ref(self, device, dtype, op): ...

    # !ref oi-out
    @ops(ops_and_refs, dtypes=OpDTypes.any_one)
    def test_out(self, device, dtype, op): ...
```

- [`test_noncontiguous_samples`](#oi-nc)：数值相同、内存布局不同，结果应当一样。
- [`test_numpy_ref`](#oi-ref)：与 `ref` 比对。`_ref_test_ops` 只包含填了 `ref` 的算子，并去掉一元、二元这类有专门测试文件的。
- [`test_out`](#oi-out)：`out=` 变体的行为。每个算子挑一种 dtype 就够。

#### 2.3 相乘：每个格子生成几个测试

取 `add`、`gelu`、`softmax` 三行，与上面三个模板交叉：

![op_db 的三行与三个测试模板相乘：绿格生成测试，红格被 skips 跳过，白格不展开](/img/in-post/pytorch-engineering-system-opinfo-grid.svg)

**说明**：

- 绿格里的 dtype 是**算子支持的**与**模板允许的**两个集合的交集。`gelu` 不支持整数和复数，所以 `test_noncontiguous_samples` 只剩 float32 一种。
- 白格是模板的算子清单里没有它。`softmax` 没有 `ref`；`add` 有 `ref`，但它是二元逐元素算子，由 `test/test_binary_ufuncs.py` 里的模板比对。
- 红格照样生成测试，运行时因为 `skips` 里写了 `test_out` 而跳过。
- 合计：第一列 $$3 + 1 + 1 = 5$$ 个，第二列 1 个，第三列 3 个，一种设备上共 9 个，其中 1 个跳过。CPU 和 CUDA 都有就是 18 个。

三个算子、三个模板已经是 18 个测试。换成约 700 个条目、几十个模板，就是几十万个测试的来源。**给一个算子加测试，就是往清单里加一个 `OpInfo`**，所有模板自动覆盖它。

#### 2.4 声明也会被检查

OpInfo 的每个字段都是一句声明，模板负责验证它属实：写了 `supports_forward_ad=True`，就有模板去跑 forward AD；写了支持某个 dtype，就有模板去跑那个 dtype。声明与实际不符，测试失败。所以 `op_db` 也是一份可信的算子能力清单，新硬件后端用它衡量自己支持了多少算子。

`skips` 里的装饰器有两种，用哪种有讲究：

- `unittest.skip`：不测。bug 修好了也没有人知道，这一行会一直留着。
- `unittest.expectedFailure`：照样跑，预期它失败；哪天意外通过了就报错，提醒删掉这一行。

能用后一种就不用前一种。

> [!NOTE] Java 经验参照：参数化测试与 TCK
> `@ops(op_db)` 的结构与 JUnit 5 的 `@ParameterizedTest` + `@MethodSource` 相同：数据源与测试模板分开写。不同在数据源的角色：`op_db` 是整个算子集合的能力声明，几十个模板与它相乘，得到的是一套后端一致性测试。这更接近 TCK（Technology Compatibility Kit）：Servlet、JPA 的实现要通过 TCK 才能声称兼容。OpInfo 没有认证流程，树外后端拿它衡量覆盖率，不是准入门槛。

### 3. 设备、容差和输入

模板里还有三样东西没有解释：`device` 从哪来，`assertEqual` 允许差多少，`sample_inputs` 里的 Tensor 怎样造出来。

#### 3.1 一个测试类怎样变成多个

测试类写一次，在文件末尾调用 `instantiate_device_type_tests`，它按当前机器上可用的设备各生成一个子类：

```python title="一个测试类按设备与 dtype 展开"
from torch.testing._internal.common_utils import TestCase
from torch.testing._internal.common_device_type import dtypes, instantiate_device_type_tests, onlyCUDA

class TestFoo(TestCase):
    @dtypes(torch.float32, torch.float64)
    def test_basic(self, device, dtype):                 # device 是字符串："cpu" / "cuda:0"
        x = torch.randn(3, device=device, dtype=dtype)
        self.assertEqual((x + x).dtype, dtype)

    @onlyCUDA
    @dtypes(torch.half)
    def test_cuda_only(self, device, dtype): ...

instantiate_device_type_tests(TestFoo, globals())
```

| 生成的类 | 里面的测试 |
|---|---|
| `TestFooCPU` | `test_basic_cpu_float32`<br/>`test_basic_cpu_float64`<br/>`test_cuda_only_cpu_float16`，运行时被 `@onlyCUDA` 跳过 |
| `TestFooCUDA`（有 GPU 时） | `test_basic_cuda_float32`<br/>`test_basic_cuda_float64`<br/>`test_cuda_only_cuda_float16` |

Table: 上面的 TestFoo 展开成的测试

原来的 `TestFoo` 会从 `globals()` 里删掉，免得它自己被当成测试运行。`@ops` 与 `@dtypes` 走的是同一套机制，只是多展开一维算子。新硬件后端也能把自己的设备类型登记进来，同一份测试就会在它上面实例化。

#### 3.2 两个结果差多少算相同

浮点结果很少逐位相同。`torch.testing.assert_close(actual, expected)` 判断每个元素是否满足：

$$
\lvert \text{actual} - \text{expected} \rvert \le \text{atol} + \text{rtol} \times \lvert \text{expected} \rvert
$$

默认容差按 dtype 取。以期望值 2.0 为例，算出允许的误差，再和 2.0 附近相邻两个数的间隔比：

| dtype | rtol | atol | 期望 2.0 时允许的误差 | 2.0 往上相邻两数的间隔 |
|---|---:|---:|---:|---:|
| float64 | 1e-7 | 1e-7 | 3.0e-7 | 4.4e-16 |
| float32 | 1.3e-6 | 1e-5 | 1.26e-5 | 2.4e-7 |
| float16 | 1e-3 | 1e-5 | 2.01e-3 | 1.95e-3 |
| bfloat16 | 1.6e-2 | 1e-5 | 3.2e-2 | 1.56e-2 |

Table: assert_close 的默认容差，以及它在 2.0 处相当于多大

bfloat16 只有 8 位有效二进制位，2.0 之后能表示的下一个数是 2.015625，再下一个是 2.03125。算出 2.03125 时误差 0.03125，小于 0.032，通过；同样的误差放到 float16 下就不通过。所以跨 dtype 比较时，**容差要跟着结果的 dtype 走**，不能给 bfloat16 套用 float32 的标准。

`assert_close` 还检查 dtype、device、shape 是否相同。`TestCase.assertEqual` 用的是同一套容差。

#### 3.3 怎样造出容易出错的输入

`torch.testing.make_tensor(shape, device=..., dtype=...)` 按 dtype 造数：整数类型给整数，bool 给 bool，还可以指定取值区间、排除零（测除法时用）。它最有用的开关是 `noncontiguous=True`，模板里的 `sample.noncontiguous()` 做的是同样的事：**数值不变，只把内存换成不连续的，空隙里填 `nan`**。

拿 `scale_shift(x, 2.0, 1.0)` 和 `x = [1, 2, 3]` 看它怎样抓住一个忽略 stride 的实现：

![test_noncontiguous_samples 抓住忽略 stride 的实现：空隙里的 nan 会被读进结果](/img/in-post/pytorch-engineering-system-noncontiguous-values.svg)

忽略 stride 的实现从起点开始连着读 3 个数，读到 1、nan、2，结果是 `[3, nan, 5]`，与期望的 `[3, 5, 7]` 对不上。如果只用连续的输入测，这个实现每次都通过。空隙里填 `nan` 而不是随机数，是为了让错误不会碰巧落在容差里。

### 4. `gradcheck` 的内部

[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)用 `gradcheck` 检查了 `scale_shift` 的反向公式。这一节看它内部算了什么，也就知道它能发现什么、发现不了什么。

#### 4.1 两条互不相干的路，算同一个 Jacobian

函数有多个输入和输出时，「导数」是一张表：第 $$j$$ 行第 $$i$$ 列是输出 $$y_j$$ 对输入 $$x_i$$ 的偏导，这张表叫 Jacobian。`torch.autograd.gradcheck(fn, inputs)` 用两种办法各算一遍，再逐元素比较。左边完全不碰被测的反向代码，右边完全依赖它：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：gradcheck 的内部：数值 Jacobian 与实现无关，解析 Jacobian 完全依赖被测的反向实现，逐元素比较
flowchart TB
    IN["<b>被测函数 $$y = f(x)$$</b><br/>$$x$$ 为 float64 且 requires_grad=True"]
    subgraph num["数值 Jacobian：与实现无关的真值"]
        N1["<b>对每个输入元素 $$x_i$$：</b><br/>• 把 $$x_i$$ 改成 $$x_i$$ + eps 和 $$x_i$$ − eps<br/>• 各跑一次前向（共 2 × 输入元素数 次）"]
        N2["$$J_{\text{num}}$$ 的第 $$i$$ 列 = $$\dfrac{f(x_i + \text{eps}) - f(x_i - \text{eps})}{2\,\text{eps}}$$<br/>• eps 默认 1e-6<br/>• float32 的差分淹没在舍入里，所以必须 float64"]
        N1 --> N2
    end
    subgraph ana["解析 Jacobian：被测的反向实现"]
        A1["<b>对每个输出元素 $$y_j$$：</b><br/>• grad_output = one-hot 向量 $$e_j$$<br/>• 调用一次 backward（共 输出元素数 次）"]
        A2["$$J_{\text{ana}}$$ 的第 $$j$$ 行 = $$\partial y_j / \partial x$$<br/>来自 derivatives.yaml 或自定义 backward"]
        A1 --> A2
    end
    CMP["<b>逐元素比较 $$J_{\text{num}}$$ 与 $$J_{\text{ana}}$$</b><br/>allclose，atol=1e-5、rtol=1e-3"]
    FAST["<b>快模式 fast_mode=True</b><br/>• 取随机向量 $$u$$、$$v$$<br/>• 左边只算 $$v^\top J u$$ 的数值值<br/>• 右边只算一次 $$v^\top J$$ 再点乘 $$u$$<br/>• O(1) 次前向 + O(1) 次反向"]
    IN --> N1
    IN --> A1
    N2 --> CMP
    A2 --> CMP
    CMP -.- FAST

    classDef truth fill:#e8f5e9,stroke:#2e7d32;
    classDef tested fill:#fff8e1,stroke:#f9a825;
    classDef note fill:#f4f4f4,stroke:#888;
    class N1,N2 truth;
    class A1,A2 tested;
    class FAST note;
```

#### 4.2 代入数值：f(x) = x²，x = 3

只有一个输入和一个输出，Jacobian 就是一个数。取 `eps = 1e-6`：

![gradcheck 在 f(x) = x²、x = 3 处算出的数值导数与解析导数](/img/in-post/pytorch-engineering-system-gradcheck-values.svg)

**说明**：

- **数值导数**：$$(9.000006 - 8.999994) / 0.000002 = 6$$，只用到前向。
- **解析导数**：`backward` 收到的 `grad_output` 是 1，写对时返回 $$1 \times 2 \times 3 = 6$$；漏乘 2 时返回 3，比较失败，报 `Jacobian mismatch`。
- **为什么必须用 float64**：前向结果在 9 附近，float32 在这里相邻两个数相差约 9.5e-7，而要测的差是 0.000012，只相当于十几个间隔，舍入误差占了很大比例，算出来是 5.72。反向明明写对了，`gradcheck` 也会报错。

#### 4.3 二阶导：`gradgradcheck`

`gradcheck` 只验证一阶导的**数值**。反向里如果有个中间量没有接进计算图，一阶的数值照样对，再求一次导才会错。例如平方函数的反向多写了一个 `.detach()`：

```python title="一阶正确、二阶错误的反向"
class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * x

    @staticmethod
    def backward(ctx, grad_out):
        x, = ctx.saved_tensors
        return grad_out * 2 * x.detach()          # 数值对，但结果不再依赖 x

x = torch.tensor([3.0], dtype=torch.float64, requires_grad=True)
torch.autograd.gradcheck(Square.apply, (x,))      # True
torch.autograd.gradgradcheck(Square.apply, (x,))  # GradcheckError: Jacobian mismatch
```

`gradgradcheck` 把 `backward` 当成一个从 `(x, grad_out)` 到梯度的函数，再做一遍 `gradcheck`。它对 `x` 的导数应当是 `2 * grad_out`，这里得到 0。用到二阶导的场景（梯度惩罚、Hessian 向量积）才需要这一项；`scale_shift` 是线性的，二阶导恒为 0，天然通过。

> [!NOTE] 快模式
> 上面的做法对每个输入元素跑两次前向，对每个输出元素跑一次反向，大 Tensor 上太慢。`fast_mode=True` 取随机向量 $$u$$、$$v$$，只比较 $$v^\top J u$$ 这一个数，前向和反向都只要常数次。理论上可能漏掉恰好被 $$u$$、$$v$$ 抵消的错误，概率极低。PyTorch 自己的测试默认用快模式，另有定时任务跑慢模式。

> [!NOTE] gradcheck 顺带能查的几件事
> 前两项默认开启，后三项要显式打开：
>
> - `check_undefined_grad`：某个输出没被用到、`grad_output` 是 None 时，反向不崩溃。
> - `nondet_tol`：同一输入算两次反向，结果应当一样，否则报非确定性错误。
> - `check_batched_grad`：反向能不能被 `vmap` 批量执行。
> - `check_forward_ad`：forward-mode AD 的结果与数值导数一致。
> - `check_grad_dtypes`：梯度的 dtype 与输入一致。

> [!NOTE] Java 经验参照：基于性质的测试
> `gradcheck` 断言的不是某个期望值，而是「解析导数等于数值导数」这条对任何输入都应成立的性质，这一点与 jqwik 这类 property-based testing 相同。不同的是输入由调用者给定：它不随机生成输入，也不会把失败用例缩小，覆盖哪些 shape、哪些数值区间要靠 `sample_inputs_func` 来选。

### 5. 确定性

同一份代码、同一份输入，两次结果也可能不同。最常见的原因是浮点加法的结果与顺序有关：

```python title="同样三个数，换个顺序相加，结果不同"
x = torch.tensor([1e8, 1.0, -1e8])
print((x[0] + x[1]) + x[2])      # tensor(0.)    1e8 + 1 在 float32 里还是 1e8
print((x[0] + x[2]) + x[1])      # tensor(1.)
```

在 GPU 上，相加的顺序可能由线程调度决定，每次都不一样。四个来源：

- **GPU 归约顺序**：`index_add`、`scatter_add`、embedding 的反向用原子加，先后不定。
- **cuBLAS / cuDNN**：自动选择算法和切分方式，结果在容差内不同。
- **随机数**：Dropout、`randn`，以及多进程时各 rank 的种子。
- **异步**：stream 之间的依赖没建对，偶尔读到旧数据。这一种是 bug，不是正常现象。

对应的工具：

- `torch.use_deterministic_algorithms(True)` 让非确定性算子改用确定性实现，没有的就报错；cuBLAS 还要配合环境变量 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。
- `torch.testing._internal.common_utils.TestCase` 在每个测试之前重置随机种子。

即使如此，几十万个测试里总有一些偶尔失败。怎样处理它们，见第五章第 2 节。

### 6. 编译器与分布式的测试

**编译器**的 oracle 是 eager：同一个函数编译前后结果应当一致。`test/inductor/test_torchinductor_opinfo.py` 把整个 `op_db` 在 Inductor 下跑一遍，容差放宽一些，因为融合改变了浮点运算的顺序。Dynamo 的测试关心捕获行为：`torch._dynamo.testing.CompileCounter` 统计触发了几次编译，`fullgraph=True` 断言没有 graph break（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。

**分布式**的困难是一个测试需要多个进程。三种测试工具用速度换真实程度：

| 工具 | 怎样模拟多个 rank | 能测什么 | 测不了什么 |
|---|---|---|---|
| `MultiProcessTestCase` | 每个测试启动 `world_size` 个进程 | 真实的 NCCL / Gloo 通信 | 慢，每个测试都要重新初始化进程组 |
| `MultiThreadedTestCase` | 一个进程里的多个线程 | 集合通信的语义和调用顺序 | NCCL 本身 |
| `FakeProcessGroup` | 只有一个 rank，通信直接返回 | DTensor 的 shape 推导、分片逻辑 | 任何依赖其他 rank 数据的结果 |

Table: 三种分布式测试工具

第九章会用第一种验证 `myops` 在 DDP 下的梯度。

## 四、第三关：没有变慢

正确性有明确的标准答案，性能没有。说「变慢了」之前要先回答：和什么比、慢多少算问题、噪声有多大。[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)讲了怎样把一次测量做准（同步、预热、中位数），这一章讲怎样把它变成**持续的、自动的**检查。

### 1. 微基准与指令数

`torch.utils.benchmark` 的 `Timer` 测一条语句，`Compare` 把多组结果排成表：

```python title="用 Timer 与 Compare 对比原生组合与融合算子（在自己的 GPU 上运行）"
import torch, myops
from torch.utils.benchmark import Compare, Timer

results = []
for n in [1 << 10, 1 << 16, 1 << 22]:
    x = torch.randn(n, device="cuda")
    for label, stmt in [("native", "2.0 * x + 1.0"), ("fused", "myops.scale_shift(x, 2.0, 1.0)")]:
        timer = Timer(stmt, globals={"x": x, "myops": myops},
                      label="scale_shift", sub_label=f"n={n}", description=label)
        results.append(timer.blocked_autorange(min_run_time=1))
Compare(results).print()                          # 每行一个 n，每列一个 description
```

要测三个大小，是因为瓶颈会变：`n` 很小时，时间主要花在 CPU 侧的分发和启动 Kernel 上；`n` 很大时，主要花在读写显存上。一个改动可能让一头变快、另一头变慢。

GPU 时间受时钟、温度、其他进程影响。CPU 侧的框架开销可以换一种量法：`Timer.collect_callgrind()` 用 Valgrind 统计执行了多少条**指令**。指令数不受时钟和其他进程影响，只有程序自身和 Python 解释器带来的少量抖动，很小的变化也看得出来。PyTorch 用它盯住每个算子在 CPU 上的固定开销（`benchmarks/instruction_counts/`）。

> [!NOTE] Java 经验参照：JMH 与指令数
> `Timer` 的位置相当于 JMH：自动确定迭代次数、多轮测量、报告中位数，在 GPU 上还替调用者做同步。指令数回归在 JVM 上难以照搬：同一段 Java 代码执行多少条指令取决于 JIT 编译到了哪一级、GC 何时介入，逐次运行不同，JMH 因此靠多个 fork、多轮预热后的时间分布下结论。PyTorch 的 C++ 分发路径是提前编译好的，同一输入的指令数基本固定。

### 2. 端到端：TorchBench 与编译器看板

算子怎样组合、显存怎样分配、编译器融合了哪些算子，微基准看不到，要跑整个模型。**TorchBench**（`pytorch/benchmark` 仓库）收集了一批真实模型的可运行版本，统一了接口；加上 HuggingFace 和 TIMM，构成 `torch.compile` 的三套基准：

```bash title="benchmarks/dynamo/ 下的基准脚本"
python benchmarks/dynamo/torchbench.py --performance --training --amp --backend=inductor --only=resnet50
python benchmarks/dynamo/huggingface.py --accuracy --inference --bfloat16 --backend=inductor
```

- `--performance` 报告相对 eager 的加速比、编译时间和显存压缩比。
- `--accuracy` 比对编译前后的结果。上一章的 OpInfo 测单个算子，这里测整个模型。

这些基准每晚在固定型号的机器上跑，结果汇总成 [hud.pytorch.org](https://hud.pytorch.org) 上的逐日曲线。**回归就是曲线上的拐点**：假设某天加速比从 1.8 倍掉到 1.6 倍，就在那天合入的 PR 里二分查找是哪一个造成的。

### 3. 噪声、阈值与归因

#### 3.1 噪声决定能看出多小的变化

GPU 基准重复跑几次，结果上下差几个百分点很常见。假设噪声是 ±3%，基线定为 1.00：

![噪声 ±3% 时，慢 2% 与慢 20% 的测量范围（示意）](/img/in-post/pytorch-engineering-system-noise-threshold.svg)

**说明**：

- 真的慢了 2%，测出来在 $$1.02 \times 0.97 = 0.99$$ 到 $$1.02 \times 1.03 = 1.05$$ 之间，与没变慢时的 0.97 到 1.03 大部分重叠，跑一次分不出来。
- 真的慢了 20%，范围是 1.16 到 1.24，整段都在阈值 1.15 右边，跑一次就能发现。

降低噪声的办法：用 `nvidia-smi -lgc` 锁定 GPU 时钟；固定机器；多跑几次取中位数；A、B 两个版本交替跑，而不是先跑完 A 再跑 B。

#### 3.2 阈值怎么定

基线本身也是测出来的，同样带噪声。最坏的情况是基线偏低 3%、新结果偏高 3%，什么都没改，比值也有 $$1.03 / 0.97 = 1.06$$。所以阈值必须高于 1.06，否则没有变慢也会报警，报多了大家就不再看。定在 1.15，反过来最坏要慢到 $$1.15 \times 1.03 / 0.97 = 1.22$$ 才保证被发现。

中间那些小的回归，靠自动阈值拦不住，要看多天的曲线。所以分两层：PR 上只跑少量模型、用宽阈值；主干上每晚跑全套，看趋势。

#### 3.3 归因

曲线掉了，还要找到原因。一个改动可能让编译器换了融合方式，另一个改动让某个 Kernel 占不满 GPU，表现出来都是「慢了」。二分找到 PR 之后，还要用 Profiler 定位到具体的 Kernel（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)）。这一步离不开人，所以性能检查大部分放在合入**之后**。

## 五、第四关：审查、CI 与合入

前面几关是开发者自己做的验证。合入主干意味着改动开始影响所有人，验证必须变成**强制的、自动的**。

### 1. 合入前跑什么，合入后跑什么

每个 PR 跑完全部测试不可能，PyTorch 按「多慢、要不要特殊硬件」分层：

| 层 | 什么时候跑 | 跑什么 |
|---|---|---|
| `pull` | PR 的每次提交 | Linux CPU 上构建并测试；CUDA、ROCm、XPU 只编译不测试 |
| `trunk` | PR 准备合入时；合入后在主干上再跑一遍 | CUDA 测试（含多 GPU）、macOS、Windows、ROCm |
| `periodic` | 主干上定时，工作日每天六次、周末每天两次 | 单机多卡、Debug 构建、慢模式的 `gradcheck` |
| `slow` | 主干上 | 标记为慢的测试 |
| `inductor` | 改到编译器文件的 PR；主干上的提交 | 编译器的正确性；完整的性能基准每晚跑 |

Table: PyTorch CI 的分层

把这几层与合入、回滚连起来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：合入前过 pull 和 trunk 两层，合入后更慢的层在主干上继续跑，红了就回滚
flowchart TB
    PR["PR 提交 / 更新"]
    PULL["<b>pull 层</b><br/>PR 的每次提交都跑"]
    FIX["回到 PR 修复"]
    BOT["<b>审批通过，评论 @pytorchbot merge</b><br/>机器人自动触发 trunk 层"]
    TRUNK["<b>trunk 层：合入前</b><br/>CUDA、macOS、Windows、ROCm"]
    MERGE["<b>合入主干</b><br/>由机器人执行"]
    POST["<b>合入后在主干上跑</b><br/>• trunk 再跑一遍<br/>• periodic、slow<br/>• inductor 与每晚的性能基准"]
    REVERT["<b>@pytorchbot revert</b><br/>先恢复主干，再讨论"]
    NIGHTLY["每晚构建 nightly"]

    PR --> PULL
    PULL -->|"红"| FIX --> PR
    PULL -->|"绿"| BOT --> TRUNK
    TRUNK -->|"红"| FIX
    TRUNK -->|"绿"| MERGE --> POST
    MERGE --> NIGHTLY
    POST -.->|"红"| REVERT
    REVERT -.-> FIX

    classDef pre fill:#e3f2fd,stroke:#1565c0;
    classDef post fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef bot fill:#fff8e1,stroke:#f9a825;
    class PULL,TRUNK pre;
    class POST,NIGHTLY post;
    class FIX,REVERT bad;
    class BOT,MERGE bot;
```

**说明**：

- 蓝色在合入前，绿色在合入后。越慢、越依赖特殊硬件的测试越靠后，它们发现的问题靠回滚，不靠拦截。
- `pull` 层里，测试文件还会按与这次改动的相关程度排序：PR 里改到的、上次失败过的、历史上被同样文件弄红过的排在前面，再分到多台机器并行。
- 对使用者来说，这张图说明了 **nightly 的可靠程度**：它过了 `pull` 和 `trunk`，但多卡和慢测试可能还没跑完，昨晚的 nightly 里可能有明天要回滚的改动。

### 2. 偶尔失败的测试

第三章说过，总有一些测试时好时坏，这种测试叫 **flaky**。单个测试失败的概率很低，乘上数量就很可观。假设一个 PR 要跑的测试里有 100 个 flaky 测试，每个有 0.1% 的概率失败，至少红一个的概率是：

$$
1 - 0.999^{100} \approx 9.5\%
$$

差不多每十个 PR 就有一个无缘无故变红。**真正的代价是大家开始忽略红色**，真的回归也被当成偶发重跑过去。所以处理它不能靠人记得，PyTorch 把流程交给机器人：

1. 发现某个测试在主干上时好时坏，自动开一个标题是 `DISABLED test_xxx (__main__.TestFoo)` 的 issue。
2. 测试运行器启动时读取这个列表，跳过其中的测试，其他 PR 不再受影响。
3. 定时任务重跑被禁用的测试。
4. 连续通过一段时间，自动关闭 issue，测试恢复。

禁用列表是公开的，某个模块下积了很多条，就是这个模块维护者的待办。

> [!NOTE] Java 经验参照：flaky 测试
> Java 项目多半靠人：给测试加 `@Disabled`，或在 Surefire 里配 `rerunFailingTestsCount` 重跑，何时恢复取决于有没有人记得。PyTorch 把「发现、禁用、定期重跑、恢复」整条链交给机器人，因为几十万个测试靠人跟不过来。

### 3. 审批与回滚

- **谁能批准**写在 `.github/merge_rules.yaml` 里，按路径指定：改 `aten/src/ATen/native/cuda/` 要哪些人，改 `torch/distributed/` 要哪些人。「谁对哪块代码负责」成了机器能执行的规则。
- **合入由机器人执行**，人不直接点按钮。「CI 必须绿」是默认行为，紧急跳过要写明原因，留下记录。
- **主干红了先回滚**，恢复之后再讨论怎样修。主干是所有人的起点，它保持绿色比任何一个改动都重要。

这三条对内部的扩展仓库同样适用，规模小也值得照做。

## 六、第五关：发布

### 1. 节奏与分支

2.10（2026 年 1 月）及以前，小版本大约三个月一个；2026 年起缩短到大约两个月：2.11 在 3 月，之后依次是 5 月、7 月、9 月、10 月，2.16 在 12 月。补丁版本不是每个小版本都有。

发布前 3 到 4 周，从主干切出 release 分支。此后主干照常往前走，release 分支只接受 cherry-pick 过来的修复；RC、正式版、补丁版都是它上面的 tag：

```mermaid
%% 图：节奏与分支：主干每天出 nightly，release 分支从 cut 起只靠 cherry-pick 前进，RC 与正式版是它上面的 tag
gitGraph TB:
    commit id: "PR 合入（每天出 nightly）"
    commit id: "更多 PR 合入"
    branch release/2.x
    checkout release/2.x
    commit id: "cut：距发布约 3～4 周"
    commit id: "RC1" tag: "v2.x.0-rc1"
    checkout main
    commit id: "新特性 A（进下个版本）"
    commit id: "回归修复 B"
    checkout release/2.x
    cherry-pick id: "回归修复 B"
    commit id: "RC2" tag: "v2.x.0-rc2"
    commit id: "正式发布" tag: "v2.x.0"
    checkout main
    commit id: "新特性 C"
    commit id: "关键 bug 修复 D"
    checkout release/2.x
    cherry-pick id: "关键 bug 修复 D"
    commit id: "补丁" tag: "v2.x.1"
    checkout main
    commit id: "继续合入 → 下次 cut"
```

一个改动落在哪个版本，取决于它在切分支之前还是之后合入。图里的新特性 A 晚了一步，要等下一个小版本；回归修复 B 通过 cherry-pick 赶上了这一版。

### 2. 一个版本有多少个 wheel

用户装的是预编译的 wheel。里面是机器码，只能在特定的环境里用，所以一个版本要按三个维度各编一份：

| 维度 | 2.16 的取值 | 这一维绑定了什么 |
|---|---|---|
| Python 版本 | 3.11 ~ 3.15，3.14 和 3.15 另有自由线程版（3.14t、3.15t） | CPython 的扩展 ABI：为 3.12 编的 `torch/_C.cpython-312-*.so`，别的小版本加载不了 |
| 加速后端 | CPU、CUDA 13.2（PyPI 默认）/ 13.4 / 13.5、ROCm 10.1 / 10.2、XPU | CUDA 运行时，以及 cuBLAS、cuDNN、NCCL 的版本 |
| 平台 | Linux x86_64 / aarch64、Windows、macOS arm64 | 操作系统、CPU 架构、最低 glibc 或系统版本、C++ 标准库 |

Table: 2.16 的 wheel 矩阵（不是每个组合都有）

三个维度都写在文件名里：

| 文件名的一段 | 含义 |
|---|---|
| `torch-2.16.0` | 包名和版本 |
| `+cu132` | 本地版本标识：CUDA 13.2 |
| `cp312-cp312` | 只能用 CPython 3.12 加载 |
| `manylinux_2_28_x86_64` | Linux x86_64，glibc 不低于 2.28 |

Table: 拆开 torch-2.16.0+cu132-cp312-cp312-manylinux_2_28_x86_64.whl

`pip` 会自动按 Python 版本和平台挑文件，但**不会替你选 CUDA 版本**：要用 13.4，得自己写 `--index-url https://download.pytorch.org/whl/cu134`（[《项目工程化与生产交付》](/python-engineering-and-production-delivery.html#五torch-与-cuda)讲过原因）。

C++ 扩展必须与其中一个具体的格子匹配。还有两项约束不在文件名里，历史上各坏过一次扩展：

- **C++ 标准库的 ABI**：Linux wheel 从 2.6 起分批、到 2.7 全部切换到 cxx11 ABI。之前编的扩展要重编。
- **C++ 标准**：2.12 起头文件要求 C++20，仍用 `-std=c++17` 的扩展编不过。

> [!NOTE] CUDA 库在哪里
> CUDA wheel 不把整个 CUDA Toolkit 装进去，而是依赖 NVIDIA 发布在 PyPI 上的包（`nvidia-cublas`、`nvidia-cudnn-cu13`、`nvidia-nccl-cu13` 等），加载时再去找它们。所以机器上只需要装驱动，不需要装 CUDA Toolkit；要编译 CUDA 扩展才需要。

> [!NOTE] Java 经验参照：jar 与 wheel
> Maven Central 上的一个 jar 装的是字节码，同一个文件可以在任何平台、任何不低于其目标版本的 JVM 上运行。一个 torch wheel 装的是机器码，只在矩阵的一个格子里能用。Java 里最接近的是带 JNI 本地库的 jar（例如按 `linux-x86_64` 这类 classifier 分发的 netty-tcnative），但它绑定的只有操作系统和 CPU 架构；这里还要加上 Python 版本、CUDA 版本、GPU 架构和 C++ 标准库。

### 3. 平台支持是一个滑动窗口

每个版本支持哪些 CUDA 是在切分支时定的，新的加进来，老的退出去：

| PyTorch | CUDA 12.6 | CUDA 13.0 | CUDA 13.2 | CUDA 13.4 | CUDA 13.5 |
|---|:---:|:---:|:---:|:---:|:---:|
| 2.14 | ✓ | ✓ | ✓ | | |
| 2.15 | | | ✓ | ✓ | |
| 2.16 | | | ✓ | ✓ | ✓ |

Table: 三个版本的官方 CUDA wheel

相邻两版之间，CUDA 12 整个退出了窗口。集群的驱动如果只支持 CUDA 12，就只能停在 2.14，要先升级驱动。其他几项同样在移动：

- **Python**：新版本先以实验状态加入，再转正；到生命周期末尾移除，2.15 起不再支持 3.10。
- **GPU 架构**：现在的 x86_64 wheel 从 Turing 起，Maxwell、Pascal、Volta 都已不在内，需要的话要自己从源码构建。
- **操作系统**：macOS x86_64 的 wheel 最后一个版本是 2.2，之后只有 arm64。

所以**驱动、CUDA、PyTorch 要放在一起规划**，具体做法见第八章。

## 七、第六关：用户升级不坏

正确性和性能问的是「这一版对不对」，兼容性问的是「换了下一版，原来的东西还能不能用」。

### 1. 五个接口面，稳定程度不同

用户接触 PyTorch 的地方不止一处，每一处的承诺不一样：

| 用户手里的东西 | 对应的接口面 | 升级后还能用吗 | 本章哪一节 |
|---|---|---|---|
| 训练脚本 | Python API | 稳定特性保证兼容，要删除会先警告 | 第 2 节 |
| 导出的模型（`.pt2`） | 算子 Schema | 有自动检查，旧模型能在新版加载 | 第 3 节 |
| C++ / CUDA 扩展的 `.so` | C++ API | 没有保证，默认每个小版本重新编译 | 第 4 节 |
| checkpoint | 序列化格式 | 有版本号，加载时自动补齐 | 第 5 节 |
| 驱动、操作系统、Python | 平台 | 滑动窗口，定期移除 | 第六章第 3 节 |

Table: 五个接口面的稳定程度

### 2. Python API：稳定等级与弃用周期

文档把特性分成两级：

- **API-Stable**：长期维护，预期向后兼容；确实要破坏时，提前一个版本通知。
- **API-Unstable**：仍在开发，API 和性能特征都可能变。

具体模块的文档开头常另有一行说明：DTensor（`torch.distributed.tensor`）和 `torch.distributed.pipelining` 都写着处于 alpha。上生产之前先看这一行，它决定了升级时要不要预留改代码的时间。

稳定 API 的删除分三步：先发出警告（`FutureWarning` 或 `DeprecationWarning`，写明替代方案），保留至少一个小版本，然后删除。三个例子：

| 改动 | 开始警告 | 生效 | 没改代码会怎样 |
|---|---|---|---|
| 删除 `torch.symeig` | 1.9 | 2.0 | 调用报错 |
| `torch.load` 的 `weights_only` 默认值改成 `True` | 2.4 | 2.6 | 含自定义类的 checkpoint 报 `UnpicklingError` |
| 删除 `torch.jit.script` / `trace` / `load` | 2.5 | 2.16 | 报 `AttributeError` |

Table: 三次弃用从警告到生效

**看到 `FutureWarning` 就应当改代码**，它给的是期限。第八章会把它变成 CI 里的一条规则。

> [!NOTE] Java 经验参照：弃用标记
> `FutureWarning` 的作用相当于 `@Deprecated(since = "…", forRemoval = true)`。区别在发现的时机：Java 的弃用由 `javac` 在编译期报出，没执行到的调用点也看得见；Python 的警告在运行到那一行时才发出，测试没覆盖的路径要到接口被删除的那个版本才报错。

### 3. 算子 Schema：BC 与 FC

`torch.export` 保存的 `.pt2` 文件里是一张图，每个节点记着算子名和传入的参数。加载时要按当前版本的 Schema 解释这些参数，所以改 Schema 会影响已经保存的模型。有两个方向：

- **BC（backward compatible，向后兼容）**：**新**版本能加载**旧**版本保存的模型。
- **FC（forward compatible，向前兼容）**：**旧**版本能加载**新**版本保存的模型。多台机器分批升级时会遇到：训练先升了级，推理还是旧版本。

#### 3.1 加一个参数，谁还能加载谁

给 `scale_shift` 末尾加一个带默认值的 `mask`：

```text title="加参数前后的 Schema"
旧  myops::scale_shift(Tensor x, float alpha, float beta) -> Tensor
新  myops::scale_shift(Tensor x, float alpha, float beta, Tensor? mask=None) -> Tensor
```

![末尾加一个带默认值的参数之后，新旧版本互相加载的六种情况](/img/in-post/pytorch-engineering-system-bc-fc-cells.svg)

**说明**：

- **旧模型给新版**（右上）：文件里没有 `mask`，用默认值 `None`，行为与原来相同。
- **新模型给旧版，没用 `mask`**（中间一行）：能加载。保存时，取默认值的参数不写进文件，旧版看到的和原来一样。
- **新模型给旧版，用了 `mask`**（下面一行）：旧版的 Schema 里没有这个参数，加载失败。

所以在末尾加带默认值的参数是最安全的改法：只有主动用了新功能的模型，才要求对方也升级。

#### 3.2 其他改法

PyTorch 把这两条规则写成了 `FunctionSchema` 的两个方法，可以直接调用：

```python title="让 PyTorch 判断一次 Schema 改动是否兼容"
from torch._C import parse_schema

old = parse_schema("myops::scale_shift(Tensor x, float alpha, float beta) -> Tensor")
new = parse_schema("myops::scale_shift(Tensor x, float alpha, float beta, Tensor? mask=None) -> Tensor")

print(new.is_backward_compatible_with(old))       # True
print(new.check_forward_compatible_with(old))     # (True, '')
```

把 `new` 换成别的改法，结果是：

| 对 `scale_shift` 的改动 | BC | FC | 原因 |
|---|:---:|:---:|---|
| 末尾加 `Tensor? mask=None` | ✓ | ✓ | FC 只在没有显式传 `mask` 时成立 |
| 末尾加 `Tensor? mask`，没有默认值 | ✗ | ✗ | 旧调用缺一个参数 |
| 把 `mask` 插在 `x` 后面 | ✗ | ✗ | 后面的参数位置全变了 |
| `beta` 改名为 `bias` | ✗ | ✗ | 按名字传的调用找不到参数 |
| 给 `beta` 补上默认值 `0.0` | ✓ | ✗ | 新版可以省略 `beta`，旧版不行 |
| `beta` 的类型从 `float` 改成 `int` | ✗ | ✗ | 旧模型里存的是浮点数 |

Table: 两个方法对几种改法的判断

表里没有列出另外两种情况：新增一个算子或重载，不影响旧模型，但用了它的新模型旧版不认识；只改实现、不改 Schema，加载不受影响，但数值可能变化，要靠第三章的测试把关。

后面几种改法如果确实需要，做法是新增一个重载或新算子，把旧的标为弃用，两个都保留一段时间。

#### 3.3 CI 怎样守住它

`test/forward_backward_compatibility/check_forward_backward_compatibility.py` 对全部算子做同样的判断：

1. CI 在这个 PR 的**合并基点**（从主干分出来的那个提交）上另编一份 PyTorch，导出全部 Schema 作为基线。
2. 逐条检查：基线里的每个旧 Schema，在 PR 的版本里能不能找到一个与它 BC 的新 Schema。找不到，CI 失败。
3. FC 不成立只打印警告，不拦截。
4. 确实要破坏时，把算子写进 `ALLOW_LIST`，并附上过期日期，免得列表越积越长。

> [!NOTE] 语义变了怎么办：upgrader
> Schema 一个字没改，含义也可能变：早期的 `torch.div` 对整数做截断除法，后来改成了真除法。TorchScript 模型文件里记着保存时的算子版本号，加载时由 `torch/csrc/jit/operator_upgraders/` 里的规则改写旧节点：输入有浮点就换成 `true_divide`，都是整数就换成 `divide(rounding_mode="trunc")`，结果与保存时一致。2.16 移除了 Python 侧的 `torch.jit.load`，这套规则只在 C++ 的 `torch::jit::load` 里还用得到；要在 Python 里读旧的 TorchScript 模型，得用 2.15 或更早的版本。

> [!NOTE] Java 经验参照：class 文件版本
> JVM 只保证 BC：新 JVM 能加载旧版本编译出的 class，旧 JVM 遇到更高主版本号的 class 直接抛 `UnsupportedClassVersionError`，不管里面有没有用到新特性。`.pt2` 里的算子调用按用到的参数逐个判断，没用新参数的模型，旧版本仍可能加载。

### 4. C++ API：默认每个版本重编，稳定 ABI 是例外

#### 4.1 为什么没有保证

`at::Tensor`、`c10::TensorImpl`、`TORCH_LIBRARY` 这些 C++ 接口**没有兼容承诺**，每个小版本都可能改。[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html#九打包与-abi)讲过后果：扩展编译时把函数的符号名和字段的位置写死在 `.so` 里，换了版本，运气好报 `undefined symbol`，运气不好读到错误的字段。

这是有意的选择：C++ 层是实现，承诺它不变，框架就没法改进了。代价由扩展作者承担：每个 PyTorch 小版本都要重新编译一次，按现在的节奏，一年六次左右。

#### 4.2 稳定 ABI：中间隔一层 C 接口

PyTorch 另有一套头文件 `torch/csrc/stable/`，2.10 起每个接口都标明从哪个版本开始有。用它写的扩展不直接碰 C++ 的类，只调用一组 C 函数：

![普通写法的 .so 直接引用 C++ 符号，稳定 ABI 写法的 .so 只引用 C 函数](/img/in-post/pytorch-engineering-system-stable-abi-symbols.svg)

**说明**：

- **左边**是 `myops` 现在的 `_C.so`。它引用了 `at::`、`c10::`、`torch::` 里的函数、全局变量和虚函数表，任何一个变了都会出问题。
- **右边**是同一个算子改用稳定 ABI 之后的目标文件，里面一个 `at::` 或 `c10::` 符号都没有。C 函数的符号名就是函数名，参数只有数字、指针和不透明的句柄（handle），看不到类的内部布局。
- 中间的 C 接口由 PyTorch 实现，承诺发布后至少两年不改。下面的 C++ 类怎么变，由 PyTorch 自己在 C 接口背后适配。

想看自己的扩展引用了什么：`nm -D --undefined-only _C*.so | c++filt | grep -E 'at::|c10::|torch::'`（Linux）。

#### 4.3 把 `scale_shift` 改成稳定 ABI

只支持 float32 和 float64 的 CPU 版：

```cpp title="csrc/scale_shift_stable.cpp：用稳定 ABI 写的 CPU 实现"
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/util/Exception.h>

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

template <typename T>
void scale_shift_loop(const Tensor& in, Tensor& out, double alpha, double beta) {
  const T* src = in.const_data_ptr<T>();
  T* dst = out.mutable_data_ptr<T>();
  for (int64_t i = 0; i < in.numel(); ++i) {
    dst[i] = static_cast<T>(alpha) * src[i] + static_cast<T>(beta);
  }
}

Tensor scale_shift_cpu(const Tensor& x, double alpha, double beta) {
  STD_TORCH_CHECK(x.is_cpu(), "scale_shift_cpu: expected CPU tensor");
  Tensor in = torch::stable::contiguous(x);              // 先变连续，后面就能按顺序读
  Tensor out = torch::stable::empty_like(in);
  if (x.scalar_type() == ScalarType::Float) {
    scale_shift_loop<float>(in, out, alpha, beta);
  } else if (x.scalar_type() == ScalarType::Double) {
    scale_shift_loop<double>(in, out, alpha, beta);
  } else {
    STD_TORCH_CHECK(false, "scale_shift_cpu: expected float32 or float64");
  }
  return out;
}

STABLE_TORCH_LIBRARY(myops, m) {
  m.def("scale_shift(Tensor x, float alpha, float beta) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(myops, CPU, m) {
  m.impl("scale_shift", TORCH_BOX(&scale_shift_cpu));
}
```

和原来的写法逐项对照：

| 作用 | 普通写法 | 稳定 ABI 写法 |
|---|---|---|
| 张量类型 | `at::Tensor` | `torch::stable::Tensor`，内部只有一个句柄 |
| 检查 | `TORCH_CHECK` | `STD_TORCH_CHECK` |
| 处理 stride | `TensorIterator` | 没有，用 `contiguous()` 变连续再循环 |
| 按 dtype 选模板 | `AT_DISPATCH_FLOATING_TYPES_AND2` | 自己写 `if`，或用 `torch/headeronly/` 里的分派宏 |
| 注册实现 | `m.impl("scale_shift", f)` | `m.impl("scale_shift", TORCH_BOX(&f))` |

Table: scale_shift 的两种写法对照

Schema 没有变，反向和 Fake 仍在 Python 里注册，用户的调用也不变。

#### 4.4 目标版本决定它能在哪些版本上加载

编译时用宏 `TORCH_TARGET_VERSION` 指定**最低**要兼容哪个版本。例如用 2.16 的头文件编译、最低兼容 2.14：

```python title="setup.py 里指定目标版本"
CppExtension(
    name="myops._C",
    sources=["csrc/scale_shift_stable.cpp"],
    extra_compile_args={"cxx": ["-DTORCH_TARGET_VERSION=0x020e000000000000"]},   # 0x02 = 2，0x0e = 14
)
```

同一份源码，编出来能用的范围不同：

| 怎样编译 | 2.13 | 2.14 | 2.15 | 2.16 |
|---|:---:|:---:|:---:|:---:|
| 普通写法，用 2.15 编 | ✗ | ✗ | ✓ | ✗ |
| 普通写法，用 2.16 编 | ✗ | ✗ | ✗ | ✓ |
| 稳定 ABI，用 2.16 编，目标 2.14 | ✗ | ✓ | ✓ | ✓ |
| 稳定 ABI，用 2.16 编，目标 2.16 | ✗ | ✗ | ✗ | ✓ |

Table: 同一个扩展能在哪些 PyTorch 版本上加载（✗ 表示没有保证）

**说明**：

- 目标 2.14 和目标 2.16 编出来的文件确实不一样。前者引用 `torch_library_impl`，2.10 就有；后者引用 `torch_library_impl_v2`，2.16 才加入，在 2.15 上找不到这个函数。
- 不指定目标版本时，默认等于编译用的版本，稳定 ABI 就只剩向后续版本兼容这一半好处。
- 用到比目标版本更新的接口，编译时就报错；目标版本高于头文件的版本，也在编译时报错。问题不会留到用户加载的时候。

普通写法支持三个 PyTorch 版本要编三份，稳定 ABI 编一份。Python 版本那一维也能省掉：扩展不直接用 CPython 接口时，可以按 Python 的有限 API（`py_limited_api`）打包，一个 wheel 供多个 Python 小版本使用。操作系统、CPU 架构和 CUDA 版本仍要各编各的。

#### 4.5 要不要改

- **适合**：算子只需要读写张量的数据、自己写循环或 Kernel；要同时支持好几个 PyTorch 版本；发给别人用。
- **不适合**：依赖 `TensorIterator`、ATen 内部工具或 C++ 侧的 Autograd；随镜像交付、只跑一个 PyTorch 版本，重编一次就行；算子本身很快、又在 eager 下频繁调用，因为每次调用在 CPU 侧多一点开销。
- **稳定的是二进制，不是源码**。把目标版本提高到 2.16 及以上时，Schema 里类型是 `SymInt` 的参数，C++ 侧必须从 `int64_t` 改成 `torch::stable::SymInt`。不改也能编译，但在 `torch.compile` 下可能读到错误的值。

> [!NOTE] 另一种扩展：树外硬件后端
> 新硬件用 `PrivateUse1` 接入，后端代码放在自己的包里，发布节奏与 PyTorch 分开（[《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html)）。最少只要自己注册 13 个管内存的算子，其余先靠默认实现和 CPU 回退，再按需要补。它用的仍是没有兼容承诺的 C++ 接口，要跟着每个小版本适配；第三章的 OpInfo 可以用来衡量它支持了多少算子。

### 5. 序列化：`torch.save` 与 `state_dict` 的版本

#### 5.1 文件里有什么

`torch.save` 的文件是一个 zip 包：

```text title="torch.save 产物的 zip 结构"
model.pt（zip 包，所有记录都在顶层目录 model/ 下，目录名取自文件名）
└── model/
    ├── data.pkl      pickle 序列化的对象图（不含 Tensor 数据本身）
    │                 OrderedDict（state_dict）
    │                 ├── "bn.weight" → Tensor 引用：
    │                 │     ("storage", FloatStorage, key="0", "cpu", numel=64)
    │                 ├── "bn.bias"   → ("storage", FloatStorage, key="1", ...)
    │                 ├── ...
    │                 └── _metadata["bn"]["version"] = 2   ← nn.Module._version
    ├── data/0        storage key "0" 的原始字节（bn.weight）
    ├── data/1        storage key "1" 的原始字节（bn.bias）
    ├── data/...
    ├── version       zip 容器的格式版本号
    ├── byteorder     "little" / "big"，跨字节序机器加载时用
    ├── .format_version          "1"：storage 按 key 的数值顺序写入
    ├── .storage_alignment       "64"：data/<key> 在 zip 里按 64 字节对齐
    └── .data/serialization_id   这次保存的唯一 id
```

`data.pkl` 里只有对象图和 Tensor 的「引用」，真正的字节在 `data/<key>` 里，所以 `mmap=True` 能按需读取，不必一次把大 checkpoint 载入内存。`_metadata` 挂在 `state_dict` 上，每个子模块一条，`version` 来自 5.3 节要讲的 `_version`。

#### 5.2 `weights_only`：加载文件不能执行代码

pickle 的问题是安全：反序列化时，由文件里的数据决定调用什么函数，构造一个恶意文件就能执行任意代码。`torch.load(weights_only=True)` 使用受限的 unpickler，只允许 Tensor、基本容器和显式加入白名单（`torch.serialization.add_safe_globals`）的类型。

它从 2.6 起是默认值，很多旧代码因此在 2.6 上报 `UnpicklingError`。2.16 起，这个模式还拒绝 1.6 之前的非 zip 格式；来源可信的旧文件，用 `weights_only=False` 读一次再重新保存即可。

> [!NOTE] Java 经验参照：反序列化过滤
> pickle 与 Java 原生序列化有同一个问题。`weights_only=True` 对应 Java 的 `ObjectInputFilter`（JEP 290）：用白名单限定允许出现的类型。两边的默认值不同：Java 的过滤器要应用自己配置才生效；`torch.load` 从 2.6 起默认就是受限模式，要放宽的类型由调用者显式加入白名单。

#### 5.3 `_version`：模块多了一个字段，旧 checkpoint 怎样加载

`nn.Module` 的子类有一个类属性 `_version`，保存时写进 `state_dict` 的 metadata；加载时 `_load_from_state_dict` 能拿到保存时的版本号，据此补齐：

```python title="_BatchNorm 用 _version 升级旧 state_dict"
class _BatchNorm(nn.Module):
    _version = 2
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        version = local_metadata.get("version", None)
        if (version is None or version < 2) and self.track_running_stats:
            # 版本 2 新增了 num_batches_tracked；旧 checkpoint 没有，补一个默认值
            key = prefix + "num_batches_tracked"
            if key not in state_dict:
                state_dict[key] = torch.tensor(0, dtype=torch.long)      # 有简化：源码优先用模块自己的初值
        super()._load_from_state_dict(...)
```

保存与加载两侧的版本号这样对上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 620}}}%%
%% 图：state_dict 的版本升级：保存时写入 _metadata 的 version，加载时 _load_from_state_dict 按版本补字段
flowchart TB
    SAVE["<b>保存时（旧版本代码）</b><br/>• _BatchNorm._version = 1<br/>• state_dict 只有 weight / bias / running_mean / running_var"]
    META["state_dict._metadata#91;'bn'#93;#91;'version'#93; = 1<br/>随 data.pkl 一起写进 model.pt"]
    LOAD["<b>加载时（新版本代码）</b><br/>_BatchNorm._version = 2，期望多一个 num_batches_tracked"]
    HOOK["load_state_dict 逐模块调用 _load_from_state_dict<br/>传入 local_metadata = _metadata#91;prefix#93;"]
    JUDGE{"version 缺失<br/>或低于 2？"}
    PATCH["补 state_dict#91;prefix + 'num_batches_tracked'#93; = 0<br/>再交给父类按名字装载"]
    PASS["直接按名字装载"]
    OK["加载成功，无需用户改 checkpoint"]
    SAVE --> META --> LOAD --> HOOK --> JUDGE
    JUDGE -->|"是（旧 checkpoint）"| PATCH --> OK
    JUDGE -->|"否（新 checkpoint）"| PASS --> OK

    classDef old fill:#fff8e1,stroke:#f9a825;
    classDef new fill:#e3f2fd,stroke:#1565c0;
    classDef good fill:#e8f5e9,stroke:#2e7d32;
    class SAVE,META old;
    class LOAD,HOOK,PATCH,PASS new;
    class OK good;
```

把一份 `state_dict` 里的 `num_batches_tracked` 删掉，再分别标成新、旧两种版本号，可以看到区别：

```python title="缺同一个字段，版本号不同，结果不同"
import torch.nn as nn

sd = nn.BatchNorm1d(4).state_dict()
del sd["num_batches_tracked"]

sd._metadata[""]["version"] = 1                     # 当作旧版本保存的
print(nn.BatchNorm1d(4).load_state_dict(sd))        # <All keys matched successfully>

sd._metadata[""]["version"] = 2                     # 当作新版本保存的
nn.BatchNorm1d(4).load_state_dict(sd)
# RuntimeError: Error(s) in loading state_dict for BatchNorm1d:
#     Missing key(s) in state_dict: "num_batches_tracked".
```

旧版本缺这个字段是正常的，自动补上；新版本还缺，说明文件真的不完整，应当报错。自己写的 Module 加了 buffer 或改了参数名，也应该走这条路，而不是让用户手动改 checkpoint。

多卡训练的分片 checkpoint 由 DCP 处理，见[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)；只需要存权重时，生态里常用 `safetensors`，它只有张量数据和一个 JSON 头，不涉及 pickle。

> [!NOTE] Java 经验参照：序列化版本号
> 两边都是「旧数据缺字段，由加载代码补上」：Java 在 `readObject` 里给旧流中没有的字段赋值，`_load_from_state_dict` 给旧 checkpoint 补 `num_batches_tracked`。不同在版本号的用法：`serialVersionUID` 只用来判等，不一致就抛 `InvalidClassException`，兼容演进时要保持它不变，`readObject` 也就无从知道数据是哪一版写的；`_version` 是随数据保存的递增整数，加载代码可以按「低于 2」这样的条件分支。

## 八、第七关：使用者如何跟随演进

前六关是 PyTorch 一侧的事。兼容承诺只说明框架不会随意破坏你的东西，不等于升级时什么都不用做。

### 1. 固定哪些版本，跟多紧

| 场景 | 版本策略 |
|---|---|
| 生产训练 / 推理 | 固定到具体版本（`torch==2.16.0+cu132`），连同 CUDA、扩展一起做进镜像；只在计划内升级 |
| 开发与实验 | 跟最近的稳定小版本；发布后一到两周内评估 |
| 关注中的新特性 | 用 nightly 或 RC 单独起环境，不进主开发环境 |

Table: 三种场景的版本策略

跟得太紧，每两个月都要处理弃用警告、重编扩展；跟得太松，一次跨好几个版本，所有弃用同时撞上，出了问题也分不清是哪个版本引入的。可以采用的节奏是**每个小版本评估，每两个小版本升级一次**，按现在的发布节奏大约四个月一次。补丁版本通常只出给最近的小版本，停得太久就等不到修复。

### 2. 把弃用警告变成 CI 错误

让弃用警告在自己的 CI 里直接失败，就不会攒到升级那天一起爆发：

```bash title="pytest 里把弃用警告变成错误"
python -W error::FutureWarning -W error::DeprecationWarning -m pytest tests/
```

暂时处理不了的，用 pytest 的 `filterwarnings` 按消息内容放行，并注明打算在哪个版本之前解决。这条规则只对测试执行到的代码有效，能管多宽取决于测试覆盖率。

### 3. 升级分八步，从便宜到贵

前面的步骤几分钟就有结果，后面的要占 GPU 甚至占集群，所以先跑便宜的，尽早发现问题：

| 步骤 | 做什么 | 通过的标准 | 常见的失败 |
|---|---|---|---|
| 1. 读发布说明 | 看 Backwards Incompatible Changes 和 Deprecations；核对平台窗口 | 列出受影响的代码 | 驱动或 GPU 架构不在支持范围 |
| 2. 重编扩展 | 所有 C++ / CUDA 扩展针对新版本重编 | 扩展自己的测试全过 | 头文件变了；编译器不支持 C++20 |
| 3. CPU 单元测试 | 在新镜像里跑项目的测试 | 全绿，弃用警告当错误 | 用了已删除的 API |
| 4. 单卡小模型 | 固定种子跑几十步 | loss 与旧版本在容差内一致 | 默认值变了 |
| 5. checkpoint | 加载旧版本保存的 checkpoint，继续训练 | 能加载，loss 接得上 | `weights_only` 拒绝某个类型 |
| 6. 多卡与 compile | DDP / FSDP2、`torch.compile` 各跑一轮 | 能跑完；graph break 数量没有增加 | 某个算子不再被捕获 |
| 7. 性能基线 | 同一硬件上对比旧版本 | 变慢的项都有解释 | 编译器换了融合方式 |
| 8. 灰度 | 先升一部分作业 | 观察一段时间没有异常 | 只在大规模下出现的问题 |

Table: 升级的八步

任何一步失败，都换回旧的镜像 tag。要做到这一点，**镜像里必须装好全部依赖**，不能在启动时再 `pip install`：启动时安装，拿到的版本取决于那一刻索引里有什么，旧 tag 也就退不回原来的状态。

### 4. 兼容矩阵：五个版本是一组

#### 4.1 约束的方向

一个训练环境至少有五个相互约束的版本：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：兼容矩阵的约束方向：上面限定下面能取的值，越靠上升级越慢
flowchart TB
    DRV["<b>NVIDIA 驱动</b><br/>• 装在节点上，不在镜像里<br/>• 要整个集群一起升，最慢"]
    CUDA["<b>CUDA 运行时</b><br/>由 torch wheel 的 +cuXXX 决定"]
    PT["<b>PyTorch</b><br/>一个小版本"]
    EXT["<b>C++ / CUDA 扩展</b><br/>• myops<br/>• 其他自定义算子"]
    FW["<b>上层框架与训练代码</b><br/>各自声明支持的 torch 版本范围"]

    DRV -->|"驱动不低于这个 CUDA 大版本的要求"| CUDA
    CUDA -->|"一个 wheel 只对应一个 CUDA 版本"| PT
    PT -->|"针对具体的 torch 和 CUDA 编译"| EXT
    PT -->|"声明的版本范围"| FW
    EXT -->|"依赖扩展的具体版本"| FW

    classDef slow fill:#e3f2fd,stroke:#1565c0;
    classDef mid fill:#e8f5e9,stroke:#2e7d32;
    classDef fast fill:#fff8e1,stroke:#f9a825;
    class DRV,CUDA slow;
    class PT,EXT mid;
    class FW fast;
```

箭头表示谁限定谁。升级频率正好反过来，越靠上越慢，所以规划升级要**从驱动开始倒推**。

#### 4.2 代入一次升级

假设集群的驱动是 570 系列，现在的镜像用 2.14，想升到 2.16：

| | 现在的镜像 `train:2.14-a` | 目标镜像 `train:2.16-a` | 能不能直接换 |
|---|---|---|---|
| 驱动要求 | CUDA 12.x：≥ 525 | CUDA 13.x：≥ 580 | **不能**：570 低于 580 |
| CUDA | 12.6 | 13.2 | 随 wheel 走 |
| PyTorch | `2.14.0+cu126` | `2.16.0+cu132` | 2.16 没有 cu126 的 wheel |
| `myops` | 0.1.0，针对 2.14 + cu126 编译 | 0.1.0，针对 2.16 + cu132 重编 | 要重编 |
| 训练代码 | 声明 `torch>=2.14` | 同左 | 跑完八步再定 |

Table: 一次从 2.14 到 2.16 的升级（镜像名和驱动版本是假设的例子）

驱动下限来自 [NVIDIA 的 CUDA 13.2 发布说明](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)里「minor version compatibility」一表：同一个 CUDA 大版本内，驱动只要不低于这个数就能运行。

从上往下看，第一行就卡住了，所以顺序是：

1. 先把驱动升到 580 或更高。新驱动能运行用旧 CUDA 编译的程序，旧镜像照常可用，这一步可以单独做、单独回退。
2. 构建新镜像，重编 `myops`。
3. 按上一节的八步验证，逐步切换作业。
4. 出问题时换回 `train:2.14-a`，驱动不用动。

把这张表**写进仓库并随镜像一起版本化**：一个镜像 tag 对应一列，任何一项变化都产生新的 tag。

### 5. 用 RC 提前发现问题

正式版发布之后才发现问题，要等补丁版本，或者自己打补丁。在 RC 阶段用自己的测试和一个短训练跑一遍，发现回归就到这个版本的 release tracker issue 里报告，修复还来得及 cherry-pick 进正式版。这件事一个版本做一次，成本只是一次 CI。

## 九、实践终点：让 `myops` 走完七关

[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html#九打包与-abi)给出了 `myops` 六个文件的全文，能安装、能通过测试。这一章在它的基础上补文件，变成一个能长期维护的项目。

### 1. 要补哪些文件

```text title="myops-project 的目录：＋ 是本章新增的"
  myops-project/
  ├── setup.py                       第一关：构建；第五关：声明依赖的 torch 版本（改一行）
  ├── csrc/
  │   ├── scale_shift.cpp
  │   └── scale_shift_cuda.cu
  ├── myops/
  │   ├── __init__.py
  │   └── _autograd.py
  ├── test/
  │   ├── test_ops.py                已有：数值、非法输入、opcheck、gradcheck
＋│   ├── test_opinfo.py             第二关：OpInfo + 模板，按设备和 dtype 展开
＋│   ├── test_compile.py            第二关：编译前后一致
＋│   ├── test_distributed.py        第二关：DDP 下的梯度
＋│   └── test_schema.py             第六关：Schema 快照
＋├── benchmarks/
＋│   ├── bench_scale_shift.py       第三关：测量，写出 JSON
＋│   ├── compare.py                 第三关：与基线比较
＋│   └── baseline.json              第三关：基线
＋└── .github/workflows/ci.yml       第四、五关：测试矩阵与 wheel
```

第一关已经有了：改完代码，在项目目录执行 `pip install --no-build-isolation .`。

### 2. 第二关：结果正确

#### 2.1 给 `scale_shift` 写一个 OpInfo

`test_ops.py` 里手写了几个输入。算子多起来以后，每个都重写一遍数值、布局、dtype 的测试就不划算了。照第三章的办法，把算子写成数据，把检查写成模板：

```python title="test/test_opinfo.py"
import torch
import myops
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import OpDTypes, instantiate_device_type_tests, ops
from torch.testing._internal.common_dtype import floating_types_and
from torch.testing._internal.common_utils import TestCase, run_tests
from torch.testing._internal.opinfo.core import OpInfo, SampleInput

SHAPES = [(), (0,), (7,), (3, 5), (2, 3, 4)]          # 标量、空、一维、二维、三维


def sample_inputs(op, device, dtype, requires_grad, **kwargs):
    for shape in SHAPES:
        x = make_tensor(shape, device=device, dtype=dtype, requires_grad=requires_grad)
        yield SampleInput(x, 2.0, 1.0)


# !ref op-db
op_db = [
    OpInfo(
        "scale_shift",
        op=myops.scale_shift,
        ref=lambda x, alpha, beta: x * alpha + beta,   # NumPy 参考实现
        dtypes=floating_types_and(torch.float16, torch.bfloat16),
        sample_inputs_func=sample_inputs,
        supports_out=False,
        method_variant=None,                           # 没有 x.scale_shift(...)
        inplace_variant=None,
    ),
]


class TestMyOps(TestCase):
    # !ref tpl-ref
    @ops(op_db, allowed_dtypes=(torch.float64,))
    def test_numpy_ref(self, device, dtype, op):
        for s in op.sample_inputs(device, dtype):
            self.compare_with_reference(op, op.ref, s)

    # !ref tpl-nc
    @ops(op_db)
    def test_noncontiguous(self, device, dtype, op):
        for s in op.sample_inputs(device, dtype):
            nc = s.noncontiguous()
            self.assertEqual(op(nc.input, *nc.args), op(s.input, *s.args))

    # !ref tpl-opcheck
    @ops(op_db, dtypes=OpDTypes.any_one)
    def test_opcheck(self, device, dtype, op):
        for s in op.sample_inputs(device, dtype, requires_grad=True):
            torch.library.opcheck(op.op, (s.input, *s.args))

    # !ref tpl-grad
    @ops(op_db, allowed_dtypes=(torch.float64,))
    def test_gradgrad(self, device, dtype, op):
        for s in op.sample_inputs(device, dtype, requires_grad=True):
            fn = lambda x: op(x, *s.args)
            self.assertTrue(torch.autograd.gradcheck(fn, (s.input,)))
            self.assertTrue(torch.autograd.gradgradcheck(fn, (s.input,)))


instantiate_device_type_tests(TestMyOps, globals())

if __name__ == "__main__":
    run_tests()
```

没有 GPU 时运行，`op_db` 的一条数据展开成 7 个测试：

| 模板 | 用哪种 oracle | 展开成几个 |
|---|---|---:|
| [`test_numpy_ref`](#tpl-ref) | 参考实现 | 1（float64） |
| [`test_noncontiguous`](#tpl-nc) | 跨模式一致：同样的数值，不同的内存布局 | 4（四种浮点 dtype） |
| [`test_opcheck`](#tpl-opcheck) | 元数据一致 | 1（任选一种 dtype） |
| [`test_gradgrad`](#tpl-grad) | 数学恒等式 | 1（float64） |

Table: 四个模板对 scale_shift 的展开

有 GPU 时自动多出 `cuda` 的 7 个。以后加第二个算子，只要在 [`op_db`](#op-db) 里加一条，四个模板都会覆盖它。

这些测试有没有用，把 `myops` 故意改坏就知道。两种改法，分别重装再跑：

| 故意改坏的地方 | 失败的测试 | 照样通过的 |
|---|---|---|
| CPU 实现改成从 `data_ptr` 连着读，忽略 stride | `test_noncontiguous` 的 4 个，`test_ops.py` 里的 `test_values` | `test_numpy_ref`、`test_opcheck`、`test_gradgrad` |
| `_backward` 漏乘 `alpha` | `test_gradgrad`，`test_ops.py` 里的 `test_gradient` | `test_noncontiguous`、`test_opcheck` |

Table: 每种错误只有对应的那一类测试能发现

`opcheck` 两次都没有报错：它检查注册和元数据，不检查数值，也不检查反向公式。五种 oracle 各管一类错误，少一种就漏一类。

> [!NOTE] torch.testing._internal 是内部模块
> 名字带下划线，不承诺兼容，升级 PyTorch 时可能要改几行 import。设备展开、dtype 展开、非连续输入都不用自己写，对扩展项目来说仍然划算。不想依赖它，可以像 `test_ops.py` 那样用 `pytest.mark.parametrize`。

#### 2.2 编译前后一致

```python title="test/test_compile.py"
import torch

import myops


def test_compile_matches_eager():
    fn = lambda t: myops.scale_shift(t, 2.0, 1.0).sin().sum()      # 前后都有别的算子
    compiled = torch.compile(fn, fullgraph=True)

    x = torch.randn(64, 128, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    out_eager, out_compiled = fn(x), compiled(y)
    torch.testing.assert_close(out_compiled, out_eager)

    out_eager.backward()
    out_compiled.backward()
    torch.testing.assert_close(y.grad, x.grad)
```

`fullgraph=True` 不能省。没有它，缺少 Fake 实现时 Dynamo 会在这里断开，退回 eager 执行，结果仍然正确，测试照样通过，只是编译没有起作用。

#### 2.3 DDP 下的梯度

oracle 是一条数学等价关系：两个进程各算一半数据，DDP 把梯度平均，应当等于单进程算全部数据的梯度除以 2（损失是求和）：

```python title="test/test_distributed.py"
import copy

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.testing import assert_close
from torch.testing._internal.common_distributed import MultiProcessTestCase
from torch.testing._internal.common_utils import run_tests

import myops


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([1.0, 1.0]))

    def forward(self, x):
        return myops.scale_shift(x * self.w, 2.0, 1.0)


class TestScaleShiftDDP(MultiProcessTestCase):
    @property
    def world_size(self):
        return 2

    def setUp(self):
        super().setUp()
        self._spawn_processes()

    def test_ddp_grad_matches_single(self):
        dist.init_process_group("gloo", rank=self.rank, world_size=self.world_size,
                                init_method=f"file://{self.file_name}")
        x = torch.tensor([[1., 2.], [3., 4.], [5., 6.], [7., 8.]])
        single = Net()
        ddp = DDP(copy.deepcopy(single))

        single(x).sum().backward()                        # 单进程算 4 行
        ddp(x.chunk(2)[self.rank]).sum().backward()       # 每个进程算 2 行
        assert_close(ddp.module.w.grad, single.w.grad / 2)
        dist.destroy_process_group()


if __name__ == "__main__":
    run_tests()
```

每行的输出是 $$2 (x \cdot w) + 1$$，对 `w` 的梯度是 $$2x$$，再按行相加：

| 谁算 | 用到的行 | `w` 的梯度 |
|---|---|---|
| 单进程 | 全部 4 行 | $$2 \times (1+3+5+7,\ 2+4+6+8) = (32, 40)$$ |
| rank 0 | 前 2 行 | $$2 \times (1+3,\ 2+4) = (8, 12)$$ |
| rank 1 | 后 2 行 | $$2 \times (5+7,\ 6+8) = (24, 28)$$ |
| DDP 平均之后 | | $$(8+24,\ 12+28) / 2 = (16, 20)$$，正好是 $$(32, 40) / 2$$ |

Table: 单进程与 DDP 的梯度

用 Gloo 在 CPU 上就能跑，直接执行 `python test/test_distributed.py`。要测多 GPU，把后端换成 `nccl`、张量和模型放到 `cuda:{rank}`，再加 `@skip_if_lt_x_gpu(2)`，GPU 不够时自动跳过。

### 3. 第三关：Benchmark 与基线

测量脚本把中位数写成 JSON，连同 torch 版本和 GPU 型号：

```python title="benchmarks/bench_scale_shift.py"
import json
import sys

import torch
from torch.utils.benchmark import Timer

import myops

record = {}
for n in [1 << 10, 1 << 16, 1 << 22]:
    x = torch.randn(n, device="cuda")
    timer = Timer("myops.scale_shift(x, 2.0, 1.0)", globals={"x": x, "myops": myops})
    record[f"n={n}"] = timer.blocked_autorange(min_run_time=1).median

with open(sys.argv[1], "w") as f:
    json.dump({"torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "median_s": record}, f, indent=2)
```

比较脚本用第四章算过的阈值 1.15：

```python title="benchmarks/compare.py"
import json
import sys

TOLERANCE = 1.15
base, new = (json.load(open(p)) for p in sys.argv[1:3])

if base["gpu"] != new["gpu"]:
    sys.exit(f"换了 GPU（{base['gpu']} → {new['gpu']}），基线不能比，要重新生成")

failed = False
for name, old in base["median_s"].items():
    ratio = new["median_s"][name] / old
    slow = ratio > TOLERANCE
    failed |= slow
    print(f"{name:20} {ratio:.2f} {'慢了' if slow else '通过'}")
sys.exit(failed)
```

两处设计对应第四章的两个问题：

- **GPU 型号不同就拒绝比较**。换了机器，差多少都说明不了代码变快还是变慢。
- **基线存在仓库里**。更新基线要提交一次 `baseline.json`，在代码审查里看得见，不会悄悄变慢。

### 4. 第四、五关：CI 矩阵与 wheel

{% raw %}
```yaml title=".github/workflows/ci.yml"
name: ci
on:
  pull_request:
  push:
    tags: ["v*"]

jobs:
  test:
    strategy:
      matrix:
        torch: ["2.15.0", "2.16.0"]                 # 支持的 PyTorch 版本
    runs-on: [self-hosted, gpu]
    container:
      image: pytorch/pytorch:${{ matrix.torch }}-cuda13.2-cudnn9-devel
      options: --gpus all
    steps:
      - uses: actions/checkout@v4
      - run: pip install pytest expecttest hypothesis
      - run: pip install --no-build-isolation .
      - run: cp -r test benchmarks /tmp/              # 离开源码目录再测
      - run: |
          cd /tmp/test
          python -W error::FutureWarning -m pytest \
            test_ops.py test_opinfo.py test_compile.py test_schema.py
          python test_distributed.py
      - run: |
          cd /tmp/benchmarks
          python bench_scale_shift.py out.json
          python compare.py baseline.json out.json

  wheel:
    needs: test
    if: startsWith(github.ref, 'refs/tags/v')       # 打 tag 才构建
    strategy:
      matrix:
        torch: ["2.15.0", "2.16.0"]
    runs-on: [self-hosted, gpu]
    container:
      image: pytorch/pytorch:${{ matrix.torch }}-cuda13.2-cudnn9-devel
      options: --gpus all
    steps:
      - uses: actions/checkout@v4
      - run: pip wheel --no-build-isolation --no-deps -w dist .
      - uses: actions/upload-artifact@v4
        with:
          name: myops-torch${{ matrix.torch }}
          path: dist/*.whl
```
{% endraw %}

- **矩阵的一格对应第六章 wheel 矩阵的一格**。普通写法的 `myops` 与 PyTorch 版本绑定，支持两个版本就要测两遍、编两份。
- **先复制到别的目录再测**，是为了测安装好的包，而不是源码目录里没有编译产物的 `myops/`。
- **基线与 PyTorch 版本有关**。两个版本性能差得多时，要各存一份基线。

每个 wheel 只能配它编译时的那个 PyTorch 小版本，这一点要写进包的依赖，让 `pip` 在安装时就拦住。`setup.py` 里改一行：

```python title="setup.py：依赖写成构建时的 torch 版本"
    install_requires=[f"torch=={built[0]}.{built[1]}.*"],        # 原来是 ["torch"]
```

这样有两道检查：安装时 `pip` 核对依赖；用户后来单独升级了 torch，`__init__.py` 的版本检查在 import 时报出一句明白的 `ImportError`。

两个版本的 wheel 文件名都是 `myops-0.1.0-...`，放在同一个索引里会互相覆盖。分目录存放，或者像 PyTorch 那样在版本号后面加本地标识，例如 `0.1.0+torch216cu132`。

### 5. 第六关：Schema 快照与一次演进

第七章的 CI 检查比较两份 Schema。一个小项目把当前的 Schema 写死在测试里就够了：

```python title="test/test_schema.py"
import torch

import myops

EXPECTED = "myops::scale_shift(Tensor x, float alpha, float beta) -> Tensor"


def test_schema_unchanged():
    assert str(torch.ops.myops.scale_shift.default._schema) == EXPECTED
```

改了 Schema，这个测试必然失败，作者必须同时改 `EXPECTED`。审查代码的人看到这一行变了，就知道这次改动碰了契约。

**加一个 `mask`**：第七章已经判断过，末尾加 `Tensor? mask=None` 对旧模型兼容。要同步修改的地方有六处：

1. `scale_shift.cpp` 里的 Schema 和 CPU 实现。
2. `scale_shift_cuda.cu` 里的 CUDA 实现。
3. `_setup_context` 和 `_backward`：保存 `mask`，梯度也要乘它；返回值从三个变成四个，与参数个数一致。
4. `_fake`：多接一个参数。`mask` 会广播时，输出的 shape 也要跟着变。
5. `sample_inputs`：补上 `mask` 为 None、全 True、随机、需要广播四种样例。四个模板不用改。
6. `test_schema.py` 的 `EXPECTED`，以及发布说明：用了 `mask` 的导出模型，旧版 `myops` 加载不了。

**改变含义**：如果是要把 `alpha * x + beta` 改成 `alpha * (x + beta)`，Schema 一个字不变，快照测试发现不了，旧模型却会悄悄算出不同的结果。这种改动不能动原来的算子，要新增一个（例如 `shift_scale`），旧的保留两个版本，调用时发 `FutureWarning`。

### 6. 第七关：跟随 PyTorch 升级

`myops` 也是 PyTorch 的使用者。每出一个新的小版本，要做的事是固定的：

1. RC 阶段：在 CI 矩阵里临时加一格 RC，提前看编不编得过。
2. 正式版发布：矩阵加上新版本，去掉最老的一个。
3. 测试全过之后，发一个新的 `myops` 版本，带上新的 wheel。
4. `scale_shift` 这样简单的算子，可以考虑改用第七章的稳定 ABI，以后就不必每个版本重编。

### 7. 检查清单

| 要保证的 | 靠什么 |
|---|---|
| 多种 shape，含空和标量 | `test_opinfo.py` 的 `SHAPES` |
| 多种 dtype | OpInfo 的 `dtypes` |
| CPU 与 CUDA | `instantiate_device_type_tests` |
| 不连续的输入 | `test_noncontiguous` |
| 非法输入报清楚的错误 | `test_ops.py` 的 `test_integer_input_raises` |
| 注册与元数据 | `test_opcheck` |
| 一阶、二阶导数 | `test_gradgrad` |
| 编译后一致 | `test_compile.py`，`fullgraph=True` |
| 多进程训练的梯度 | `test_distributed.py` |
| 没有变慢 | `compare.py` + `baseline.json` |
| 契约没有无意改动 | `test_schema.py` |
| 版本不匹配时报清楚的错误 | `install_requires` + `__init__.py` 的版本检查 |

Table: 一个自定义算子项目的检查清单

前七行里的 shape、dtype、布局、反向，对应[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)和[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)；注册对应[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)；后面几行分别对应编译、性能和分布式几篇。

## 十、本文小结

一次改动从写下到被用户安全地用上，要过七个关卡：

- **本地构建能跑**：改实现只重编一个文件；改 Schema 要重跑 torchgen，重编所有包含生成头文件的源文件。
- **结果正确**：五种 oracle 各管一类错误；OpInfo 把算子写成数据、把检查写成模板，相乘得到几十万个测试；`gradcheck` 用差分独立算一遍导数。
- **没有变慢**：指令数量 CPU 侧开销，逐日曲线看端到端；阈值由噪声推出来，±3% 的噪声下不能低于 1.06。
- **审查、CI 与合入**：合入前过 `pull` 和 `trunk`，更慢的在合入后跑，红了先回滚；flaky 测试由机器人禁用、重跑、恢复。
- **发布**：大约两个月一个小版本；wheel 按 Python、加速后端、平台分格，扩展必须匹配其中一格。
- **用户升级不坏**：Python API 有弃用周期；Schema 在末尾加带默认值的参数是最安全的改法；C++ API 默认每版重编，稳定 ABI 用一层 C 接口做到编一次、跨版本加载；`state_dict` 靠 `_version` 补齐旧字段。
- **使用者跟随演进**：驱动、CUDA、PyTorch、扩展、上层框架是一组，从驱动开始倒推，按八步验证，坏了整组退回。

**落地顺序**（已经有一个自定义算子，想把它变成能长期维护的项目）：

1. 加 `test_schema.py`，几行代码，先把契约固定下来。
2. 加 `test_opinfo.py`，至少包含参考实现、非连续输入、`opcheck`、`gradcheck` 四个模板。
3. 把 `install_requires` 写成构建时的 torch 版本。
4. 搭 CI，矩阵里放两个 PyTorch 版本，弃用警告当错误。
5. 加 Benchmark 和基线。
6. 要支持的 PyTorch 版本变多时，再考虑稳定 ABI。

## 十一、自测

1. 改一个算子的 Schema（比如给 `add` 加一个参数），比改它的 CPU 实现多经过哪些环节？

   <details markdown="1"><summary>答案</summary>

   要重跑 torchgen，C++ 入口的头文件、注册代码、Autograd 包装、Python 绑定重新生成，所有包含这些头文件的源文件重编；反向公式和 OpInfo 要同步更新；还要过 BC / FC 检查。改实现只重编一个文件、重新链接。

   </details>

2. 某个算子支持 float16、bfloat16、float32、float64，填了 `ref`，不是一元或二元逐元素算子，`skips` 为空。对第三章图里的三个模板，在 CPU 和 CUDA 上一共生成几个测试？

   <details markdown="1"><summary>答案</summary>

   `test_noncontiguous_samples` 允许 float32、int64、complex64，交集只有 float32，1 个；`test_numpy_ref` 允许 float64、int64、complex128，交集只有 float64，1 个；`test_out` 任选一种 dtype，1 个。一种设备 3 个，两种设备 6 个。

   </details>

3. f(x) = x²，反向误写成 `grad_out * x`。在 x = 1 和 x = 3 处，`gradcheck` 的数值导数与解析导数各是多少？`opcheck` 能发现吗？

   <details markdown="1"><summary>答案</summary>

   数值导数是 2 和 6，解析导数是 1 和 3，都报 `Jacobian mismatch`。`opcheck` 发现不了：它只比较编译前后的梯度是否相同，两边一样错。

   </details>

4. 新版 `myops` 给 `scale_shift` 末尾加了 `Tensor? mask=None`。训练集群先升级，导出的模型交给还在用旧版 `myops` 的推理服务。什么情况下能加载，什么情况下不能？

   <details markdown="1"><summary>答案</summary>

   模型里没有传 `mask`，能加载：取默认值的参数不写进文件，旧版看到的调用和原来一样。传了 `mask` 就不能，旧版的 Schema 里没有这个参数。这就是 FC 只在没用新功能时成立。

   </details>

5. 扩展用稳定 ABI 写，用 2.16 的头文件编译。不设 `TORCH_TARGET_VERSION`，能在 2.15 上加载吗？设成 2.14 呢？

   <details markdown="1"><summary>答案</summary>

   不设时，目标版本默认等于编译用的 2.16，注册实现时引用 `torch_library_impl_v2`，这个函数 2.16 才有，2.15 上找不到。设成 2.14 后引用的是 2.10 就有的 `torch_library_impl`，2.14、2.15、2.16 都能加载。

   </details>

6. 集群驱动是 570 系列，镜像里是 `torch==2.14.0+cu126`。要升到 2.16，第一步做什么？为什么不能先换镜像？

   <details markdown="1"><summary>答案</summary>

   先把驱动升到 580 或更高。2.16 的 CUDA wheel 都是 CUDA 13，要求驱动不低于 580，先换镜像，新镜像在 570 上用不了 GPU。新驱动能运行旧镜像，所以先升驱动不影响现有作业。

   </details>

[^q0]: 一次改动要过七道关，每道关守住一类问题。**本地构建能跑**：改实现只重编一个文件，改 Schema 要重跑代码生成、重编大量文件（[第二章](#二第一关本地构建能跑)）。**结果正确**：五种 oracle 定义「对」（参考实现、数学恒等式、跨后端一致、跨模式一致、元数据一致），OpInfo 把算子清单与测试模板相乘，自动生成几十万个测试（[第三章](#三第二关结果正确)）。**没有变慢**：指令数守 CPU 侧开销，逐日曲线守端到端，阈值由噪声推出（[第四章](#四第三关没有变慢)）。**审查、CI 与合入**：合入前过 `pull` 和 `trunk`，合入后再跑更慢的层，红了先回滚，偶尔失败的测试由机器人禁用和恢复（[第五章](#五第四关审查ci-与合入)）。**发布**：大约两个月一个小版本，wheel 按 Python、加速后端、平台分格（[第六章](#六第五关发布)）。**用户升级不坏**：Python API 有弃用周期，算子 Schema 有自动的 BC 检查，C++ API 没有保证但有稳定 ABI 子集，`state_dict` 有版本号（[第七章](#七第六关用户升级不坏)）。**使用者跟随演进**：把驱动、CUDA、PyTorch、扩展、上层框架写成一组，按八步验证，坏了整组退回（[第八章](#八第七关使用者如何跟随演进)）。
