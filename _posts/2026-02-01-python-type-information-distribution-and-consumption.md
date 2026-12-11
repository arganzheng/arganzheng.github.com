---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（08）：类型系统（中）——类型信息的分发与消费"
subtitle: "Type System II: Distributing and Consuming Type Information"
tags: [Python]
catalog: true
date: 2026-02-01
updated: 2026-11-18
---

[《类型表达与 typing 工具箱》](/python-type-expression-and-the-typing-toolbox.html)讲了怎么**写**类型：`typing` 工具箱里每个工具表达哪一种类型意图。但写下来的注解在 Python 里默认什么都不发生——解释器只是把它存进 `__annotations__`，不检查、不转换。类型信息要产生作用，得有人**读**它。本篇讲的就是这条链路的中间两段：

- **分发**：写下的注解怎么随包发出去？没有源码注解的库（`torch._C` 这类 C 扩展）怎么提供类型信息？——`.pyi` 存根、typeshed、`types-*`、`py.typed` / PEP 561；
- **消费**：谁在读注解、什么时候读、读到之后做什么？——静态一侧是 mypy / pyright 在开发时推理与检查；动态一侧是 `get_type_hints()`、`@dataclass` 的代码生成、Pydantic 的元类、beartype 的运行时校验。

本篇围绕的核心问题是：

> **一条 `x: Tensor | None` 从写下到起作用，经过了哪些环节？静态检查器和运行时框架读到的是同一份信息吗，各自能做什么、不能做什么？[^q0]**

理解了"框架怎么读注解"，[《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)讨论"**用**这些框架怎么设计数据结构"时，dataclass 与 Pydantic 就不再是两个黑盒，而是同一份注解的两种消费方式。

## 一、总览

本篇按**类型信息的流动**组织：先讲注解写下之后装在什么载体里、怎样随包分发（第二章），再讲谁来消费它。消费分两路，第三章是开发时的静态检查器，不执行代码；第四章是运行时，解释器把注解存进 `__annotations__`，再由 dataclass、Pydantic 这类库读取。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：类型信息先经载体分发，再分静态与运行时两路被消费
flowchart TB
    C2["<b>类型载体与分发（第二章）</b><br/>• .pyi 存根与 typeshed<br/>• py.typed 与 PEP 561<br/>• inline types 还是 stub"]
    subgraph CONS["类型信息消费层（第三、四章）"]
        direction TB
        C3["<b>静态分析与推理（第三章）</b><br/>• mypy 与 pyright<br/>• 配置与渐进式引入<br/>• 静态检查的能力边界"]
        C4["<b>运行时读取注解（第四章）</b><br/>• __annotations__ 与 get_type_hints()<br/>• dataclass 与 Pydantic 怎样读注解<br/>• beartype<br/>• 静态与运行时的分工"]
        C3 -- "静态检查管代码，进来的数据还要运行时校验" --> C4
    end
    C2 -- "检查器按查找顺序读源码或存根" --> C3
    C2 -- "import 之后，注解进了 __annotations__" --> C4
    classDef carry fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef cons fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2 carry
    class C3,C4 cons
```

**说明**：

- **类型载体与分发**：注解写在 `.py` 里，C 扩展和没写注解的库靠 `.pyi` 存根补；包里放了 `py.typed`，检查器才会读它自带的注解，否则去 typeshed 或 `types-*` 里找（[第二章](#二类型载体与分发存根typeshed-与-pytyped)）。
- **静态分析与推理**：mypy、pyright 不 import 代码，按查找顺序读源码或存根，推理类型并报错；老项目可以按模块逐步打开（[第三章](#三类型信息消费层上静态分析与推理)）。
- **运行时读取注解**：解释器执行 `class` 语句时把注解存进 `__annotations__`，dataclass 据此生成 `__init__`，Pydantic 据此校验进来的数据，beartype 在每次调用时检查（[第四章](#四类型信息消费层下动态消费运行时如何读取类型注解)）。

下图以一行 `max_tokens: int | None = None` 为例，按"谁在什么时候做什么"排开：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：一行注解从写下、发布到被静态检查器和运行时库读取的路径
flowchart TB
    W["<b>库作者写下</b><br/>• max_tokens: int | None = None<br/>• C 扩展另写 .pyi 存根"]
    W --> PUB["<b>打包发布（第二章）</b><br/>• .py / .pyi 与 py.typed 一起进 wheel<br/>• 没注解的库由 types-* 或 typeshed 补"]
    PUB --> ST["<b>开发时：mypy / pyright（第三章）</b><br/>• 不 import、不执行代码<br/>• 按查找顺序读源码或存根，推理并报错"]
    PUB --> IMP["<b>运行时：import 执行 class 语句</b><br/>• 解释器求值注解，存进 __annotations__<br/>• 3.14 起改为首次读取时才求值"]
    IMP --> RT["<b>运行时库读取（第四章）</b><br/>• dataclass：类定义时生成 __init__<br/>• Pydantic：类定义时建验证器，实例化时校验<br/>• beartype：每次调用时检查"]
```

两条读取路径互不依赖：mypy 从不执行代码，`__annotations__` 也不会因为 mypy 报错而改变。静态检查器防的是代码写错，运行时库处理的是进来的数据。


### 1. 在三篇地图上的位置

![类型信息的三层地图：提供层、消费层与数据契约](/img/in-post/python-type-information-distribution-and-consumption-type-info-map.svg)

本篇讲图里中间的两格：提供层下半的**类型载体与分发**，以及整个**消费层**——静态与动态。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 类型载体与分发 | .pyi 存根、typeshed、types-*、`py.typed/PEP` 561、inline types vs stub |
| 三 | 类型信息消费层（上）：静态分析与推理 | mypy 与 pyright、配置与渐进式引入、静态检查的能力边界 |
| 四 | 类型信息消费层（下）：动态消费 | `__annotations__` 与 `get_type_hints`、@dataclass 与 Pydantic 如何读注解、beartype、静态与运行时的分工 |
| 五 | 本文小结 |  |
| 六 | 自测 | 3 道题 |

Table: 本文的章节安排

## 二、类型载体与分发：存根、typeshed 与 py.typed

类型注解要对库的使用者生效，不仅需要写在源码中，还需要以类型检查器能够发现和读取的形式随库分发。

对于普通 Python 模块，类型信息通常直接写在 `.py` 文件中。对于 C/C++ 扩展、动态生成的 API，或者缺少源码注解的第三方库，类型信息则可以通过 `.pyi` 存根文件、独立的类型存根包、`typeshed`、`py.typed`/PEP 561，以及类型检查器插件等机制提供。

以类似 PyTorch `torch._C` 的底层扩展模块为例，类型检查器通常无法直接分析 `.so`、`.pyd` 等二进制文件内部的 C/C++ 实现。因此，库作者需要通过其他类型载体描述其对外暴露的 Python API，例如：

```python title="_native.pyi：给二进制扩展模块写签名"
# _native.pyi

def matmul(a: Tensor, b: Tensor) -> Tensor: ...
```

这里的 `.pyi` 文件不包含具体实现，只向类型检查器声明模块的接口、参数类型和返回值类型。类型检查器在分析下游代码时，可以读取这些声明，而不需要理解底层 C/C++ 实现。

因此，类型载体与分发机制解决的核心问题不是“如何给没有 Python 源码的库添加注解”，而是：

> **如何将库的公开 API 以类型检查器可发现、可读取和可传播的形式提供给下游代码。**

| 机制 | 分工 |
|---|---|
| `.py` | 类型信息与 Python 实现写在同一个文件中 |
| `.pyi` | 单独描述模块的接口和类型信息 |
| typeshed | 为标准库及部分第三方库提供外部存根 |
| `types-*` | 以独立软件包形式分发第三方库的类型存根 |
| `py.typed` | 声明包内的类型信息可以提供给下游类型检查器 |
| PEP 561 | 规定 Python 包分发类型信息的相关机制 |

Table: 类型信息载体的分工

C/C++ 扩展并不一定没有类型信息；它们通常只是无法通过二进制实现本身被类型检查器直接推导。类型信息仍然可以由 `.pyi` 文件、Python 包装层、外部存根包或类型检查器插件提供。

### 1. .pyi 存根文件与 typeshed

**.pyi 文件**

`.pyi`（Python Interface）文件只包含签名，不包含实现。它告诉类型检查器一个模块里有什么函数、什么类型：

```python title="torch/_C/__init__.pyi 里的存根写法"
# torch/_C/__init__.pyi — PyTorch 的 C++ 扩展模块的类型存根

def _get_tracing_state() -> bool: ...
def _set_grad_enabled(enabled: bool) -> None: ...

class TensorBase:
    def dim(self) -> int: ...
    def size(self, dim: int | None = None) -> Size: ...
    def to(self, device: Device, dtype: dtype | None = None) -> Tensor: ...
```

`.pyi` 文件的语法和普通 Python 完全一样，只是函数体都用 `...`（Ellipsis）代替。

**typeshed**

[typeshed](https://github.com/python/typeshed) 是 Python 官方维护的类型存根仓库，覆盖：

- **Python 标准库**的所有模块（`os`、`sys`、`json`、`asyncio` 等）
- **部分知名第三方库**（`requests`、`docutils` 等）

mypy 和 pyright 都**内置了 typeshed 的标准库部分**，所以你用标准库时不需要手动安装任何存根。

**types-* 独立存根包**

typeshed 里的第三方存根不随 mypy 内置（mypy 0.900 起拆了出去），而是由 typeshed 自动发布到 PyPI，一个库一个包，命名规则为 `types-<package>`：

```bash title="安装 types-* 独立存根包"
pip install types-requests     # requests 的类型存根
pip install types-PyYAML       # PyYAML 的类型存根
pip install types-redis        # redis 的类型存根
pip install types-Pillow       # Pillow 的类型存根
```

mypy 安装后会自动发现并使用这些存根。

**存根文件的查找优先级**

一个模块的类型信息去哪找、谁先谁后，[PEP 561](https://peps.python.org/pep-0561/#type-checker-module-resolution-order) 规定了顺序，mypy 1.19.1 基本照这个顺序实现（[`mypy/modulefinder.py`](https://github.com/python/mypy/blob/v1.19.1/mypy/modulefinder.py) 的 `FindModuleCache._find_module`）：

1. **手动指定的路径**：`MYPYPATH` 环境变量，以及配置文件（`mypy.ini` 或 `pyproject.toml` 的 `[tool.mypy]`）里的 `mypy_path`。放自己写的或修过的存根，排在最前，是为了能盖掉装好的包里有问题的存根或注解
2. **用户代码**：这次检查的源码所在目录（命令行给的文件所在目录、当前目录）
3. **独立存根包**：site-packages 里的 `<pkg>-stubs/` 目录。`pip install types-requests` 装进去的就是 `requests-stubs/`。它排在库本身前面，库自带 `py.typed` 也一样
4. **带 `py.typed` 的已安装包**：库自己发布的类型信息，inline 写在 `.py` 里的，或者随包发布的 `.pyi`（如 PyTorch 的 `torch/_C/__init__.pyi`），都在这一级。没有 `py.typed` 的包 mypy 不读，报 `module is installed, but missing library stubs or py.typed marker`
5. **typeshed**：标准库存根

这五级是"**第一个命中的胜出**"：找到一处就停，后面的不再看。以 `import requests` 为例，同时装了 `requests` 和 `types-requests` 时，mypy 读的是第 3 级的 `requests-stubs/`，`requests` 包本身的源码根本不会被打开：

```mermaid
%%{init: {"flowchart": {"rankSpacing": 30, "nodeSpacing": 30}}}%%
%% 图：mypy 为一个 import 查找类型信息的顺序：第一个命中的胜出
flowchart TB
    S["代码里写了 import requests"] --> L1["<b>1. MYPYPATH / mypy_path</b>"]
    L1 -- "没有" --> L2["<b>2. 被检查的源码目录</b>"]
    L2 -- "没有" --> L3["<b>3. site-packages/requests-stubs/</b><br/>pip install types-requests 装的"]
    L3 -- "没有" --> L4["<b>4. site-packages/requests/</b><br/>且包里有 py.typed"]
    L4 -- "没有" --> L5["<b>5. typeshed</b><br/>标准库存根"]
    L5 -- "没有" --> N["报 Cannot find implementation or library stub"]
    L1 & L2 & L3 & L4 & L5 -- "有" --> H["用这一份，停止查找"]
    L4 -. "包在，但没有 py.typed" .-> M["报 missing library stubs or py.typed marker<br/>按 Any 处理"]
```

每一级内部，同一目录下 `foo.pyi` 与 `foo.py` 都在时只读 `.pyi`。

mypy 1.19.1 里还有两处细节：

1. 同一个目录里 `foo.pyi` 和 `foo.py` 都在时，只用 `.pyi`（文档 [`running_mypy.rst`「How imports are found」](https://github.com/python/mypy/blob/v1.19.1/docs/source/running_mypy.rst)）。所以包内存根和 inline 注解不是先后两级，是同一级里 `.pyi` 盖住 `.py`
2. mypy 自带的 typeshed 只有标准库（外加 mypy-extensions 等几个）。查标准库模块时，它把 typeshed 提到已安装的包前面，免得 PyPI 上的 backport（比如 `dataclasses`）盖掉标准库存根

> [!NOTE] 与 Java 对照：存根与 .class
> Java 的类型签名由编译器写进 `.class`，下游编译只要拿到 jar（或只含签名的 API jar）就能检查调用。Python 没有这一步编译产物：检查器要么读 `.py` 源码里的注解，要么读单独的 `.pyi`。所以 `.pyi` 更像手工维护的"签名文件"，内容是否和实现一致没有编译器保证。


### 2. py.typed、PEP 561 与类型信息发布

**PEP 561：类型信息的发布标准**

[PEP 561](https://peps.python.org/pep-0561/) 定义了 Python 库如何声明"提供了类型信息"。这个标准让类型检查器知道哪些库是"类型安全"的。

核心机制非常简单——在包的根目录放一个空文件 `py.typed`：

``` title="带 py.typed 标记的包目录"
mypackage/
├── __init__.py
├── py.typed          ← 标记文件，可以是空文件
├── core.py           ← 源码中直接写类型注解
└── _internal.pyi     ← 或者提供 .pyi 存根
```

有了 `py.typed`，类型检查器就知道这个包的类型信息是**官方提供**的（不是第三方猜的），可以放心使用。

**三种类型信息发布方式**

| 方式 | 说明 | 例子 |
|---|---|---|
| **Inline types** | 源码中直接写注解 + `py.typed` | FastAPI, Pydantic, httpx |
| **包内存根** | `.pyi` 文件随包发布 + `py.typed` | PyTorch (`torch/_C/*.pyi`) |
| **独立存根包** | 单独的 `types-*` 包 | `types-requests`, `types-PyYAML` |

Table: 三种类型信息发布方式

主流 AI Infra 项目的选择：

- **FastAPI / Pydantic / httpx**：inline types——源码本身就有完整注解，加 `py.typed` 标记
- **PyTorch**：混合——Python 代码用 inline types，C++ 扩展用 `.pyi` 存根
- **NumPy**：从 1.20 开始随包发布 `.pyi` 存根 + `py.typed`（实现大量在 C 里，签名写在存根中）
- **requests**：本身无注解，依赖社区的 `types-requests` 独立存根包


### 3. inline types vs stub：如何选择

如果你在**开发一个库**，需要决定如何提供类型信息：

| 考量 | Inline types（推荐） | .pyi 存根 |
|---|---|---|
| 维护成本 | 低——类型和代码一起改 | 高——改代码后要同步改存根 |
| 适用场景 | 纯 Python 库 | C 扩展、需要对外隐藏实现 |
| 对调用方的体验 | 跳转到源码能看到完整实现 | 跳转到 `.pyi` 只能看签名 |
| 运行时开销 | 极小（3.13 及之前注解在定义时求值，除非 `from __future__ import annotations`；3.14 起 PEP 649 才默认惰性） | 零 |

Table: Inline types 与 .pyi 存根的选择考量

**推荐**：如果你的库是纯 Python，直接在源码中写类型注解 + 加 `py.typed` 标记。只有 C 扩展模块才需要 `.pyi` 存根。

```bash title="发布带类型信息的包：py.typed 与 .pyi 的摆放"
# 发布一个带类型信息的包
mypackage/
├── __init__.py
├── py.typed              # 空文件即可
├── core.py               # def process(data: list[str]) -> dict[str, int]: ...
└── _c_extension.pyi      # C 扩展的存根
```

在 `pyproject.toml` 中确保 `py.typed` 被打包：

```toml title="pyproject.toml 里把 py.typed 与 .pyi 打进包"
[tool.setuptools.package-data]
mypackage = ["py.typed", "*.pyi"]
```

这一步很容易漏——`py.typed` 在源码目录里存在，但如果没配 `package-data`，构建 wheel 时不会被打进去，下游依然看不到类型信息。

> `pyproject.toml` 的完整配置、wheel 与 sdist 的区别、带 C/CUDA 扩展的包如何构建与发布，见[《Python 项目工程化与生产交付》](/python-engineering-and-production-delivery.html)的"打包与分发"一章。

## 三、类型信息消费层（上）：静态分析与推理

类型信息写好了、分发好了，接下来就是"谁来用"。消费方分为两种：**静态分析工具**在开发时检查类型正确性，**动态工具**在运行时利用类型信息做校验和解析。两者互补，不是替代关系。

解释器会求值并保存注解，但不据此检查参数或返回值——`x: int = "hello"` 照样运行。在开发阶段让注解产生价值的是**静态类型检查器**。

### 1. mypy 与 pyright

**mypy**

mypy 是 Python 官方的类型检查器，由 Guido van Rossum 本人发起，也是历史最久、社区最广的选择。

```bash title="安装并运行 mypy"
pip install mypy

mypy src/                 # 基本检查
mypy --strict src/        # 严格模式（推荐新项目）
```

**pyright**

pyright 由 Microsoft 开发，用 TypeScript 编写，是 VS Code 插件 Pylance 的后端。速度是它的最大优势。

```bash title="安装并运行 pyright"
pip install pyright

pyright src/
```

**对比**

| 特性 | mypy | pyright |
|---|---|---|
| 语言 | Python | TypeScript (Node.js) |
| 速度 | 较慢（大项目可达分钟级） | **快很多**（通常秒级） |
| IDE 集成 | 需要插件 | VS Code Pylance **内置** |
| 严格程度 | 可配置，默认较宽松 | 默认更严格 |
| 维护方 | Python 官方 + 社区 | Microsoft |
| 增量检查 | 支持（`--incremental`，默认开启） | 支持（文件级缓存） |
| CI 常见度 | **更常见**（老牌标准） | 在增长 |

Table: mypy 与 pyright 对比

两者都广泛使用。如果用 VS Code 开发，pyright 通过 Pylance 自动工作；CI 中 mypy 更常见。很多项目**同时**配置两者——本地开发用 pyright 获得即时反馈，CI 用 mypy 做门禁。

**类型推断**

和 Java 的 `var` 一样，类型检查器也能自动推断类型，不需要处处手写注解：

```python title="类型推断：不写注解也能推出 int、list[int]、dict[str, int]"
x = 42              # mypy/pyright 推断 x: int
items = [1, 2, 3]   # 推断 items: list[int]
d = {"a": 1}        # 推断 d: dict[str, int]

def double(n: int) -> int:
    return n * 2

result = double(5)  # 推断 result: int
```

但在以下场景推断会失败，需要显式注解：

```python title="推断失败需要显式注解的三种场景"
# 空容器——无法推断元素类型
items: list[str] = []

# 复杂的工厂/注册表模式
registry: dict[str, Callable[..., Module]] = {}

# 函数参数——必须注解（mypy --strict 要求）
def process(data):    # mypy --strict: error: Function is missing a type annotation
    ...
```


### 2. 配置实践与渐进式引入

**pyproject.toml 配置**

```toml title="pyproject.toml 里的 mypy 配置"
# mypy 配置
[tool.mypy]
python_version = "3.11"
strict = true
warn_return_any = true
warn_unused_configs = true

# 对没有类型存根的第三方库禁用检查
[[tool.mypy.overrides]]
module = "torch.*"
ignore_missing_imports = true

[[tool.mypy.overrides]]
module = "transformers.*"
ignore_missing_imports = true
```

```toml title="pyproject.toml 里的 pyright 配置"
# pyright 配置
[tool.pyright]
pythonVersion = "3.11"
typeCheckingMode = "standard"  # off / basic / standard / strict
reportMissingImports = true
reportMissingTypeStubs = false
```

**渐进式引入策略**

对于已有大型项目，不可能一步到位开启 `--strict`。推荐的渐进策略：

**第一步：只检查有注解的函数，再扩到无注解函数的函数体**

mypy 默认就只检查带注解的函数，没注解的函数体直接跳过。先在默认配置下把报错清零，再打开 `check_untyped_defs`，让无注解函数的函数体也接受检查（参数仍按 `Any` 处理）：

```toml title="渐进第一步：默认配置清零后，再检查无注解函数的函数体"
[tool.mypy]
# 不开 strict；默认只检查有注解的函数，这一项把无注解函数的函数体也纳入
check_untyped_defs = true
```

**第二步：对关键模块开启严格检查**

```toml title="渐进第二步：对关键模块单独开 strict"
[[tool.mypy.overrides]]
module = "myproject.api.*"
strict = true

[[tool.mypy.overrides]]
module = "myproject.models.*"
strict = true
```

**第三步：CI 中逐步收紧**

```bash title="渐进第三步：CI 只检查本次 PR 改动的文件"
# 只检查本次 PR 修改的文件
git diff --name-only origin/main | grep '\.py$' | xargs mypy
```

**第四步：全面严格模式**

```toml title="渐进第四步：全面 strict"
[tool.mypy]
strict = true
```

vLLM、FastAPI 等项目都是逐步引入类型检查的——早期代码有大量 `Any` 和 `# type: ignore`，新代码则要求严格注解。


### 3. 静态检查的能力边界

类型检查器不是万能的。理解它做不到什么，才能在"加注解"和"写 `# type: ignore`"之间做正确选择。

**做不到的事情**

**1. 运行时动态行为**

```python title="静态检查做不到的事一：运行时动态属性"
# 动态属性——类型检查器无法追踪
class Config:
    pass

config = Config()
config.debug = True     # mypy: error: "Config" has no attribute "debug"
                        # 但运行时完全合法

# __getattr__ 让对象可以响应任意属性
class Flexible:
    def __getattr__(self, name: str) -> Any:
        return 42

f = Flexible()
f.anything   # 运行时返回 42，但 mypy 无法推断
```

**2. 复杂的元编程**

```python title="静态检查做不到的事二：dataclass 与 ORM 的元编程"
# dataclass 的 __init__ 由装饰器在运行时生成
# mypy 有专门的插件支持 dataclass，但自定义元类可能无法推断

# SQLAlchemy 的声明式 ORM：Column 定义到属性类型的映射需要 mypy 插件
class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)  # mypy 不知道 self.id 是 int
    name = Column(String)                   # 需要 sqlalchemy-stubs 或 mypy 插件
```

**3. 跨进程/跨语言边界**

```python title="静态检查做不到的事三：C 扩展与序列化返回 Any"
# C 扩展模块——需要 .pyi 存根文件提供类型信息（见"类型载体与分发"部分）
import fastops            # 假设这是一个没有 .pyi、没有 py.typed 的 C 扩展
arr = fastops.make(3)     # 检查器看不到签名：报 missing stubs，或按 Any 处理

# RPC / 序列化结果——类型信息在传输中丢失
import pickle
result = pickle.loads(data)  # result: Any
```

**什么时候用 `# type: ignore`**

合理的使用场景：

```python title="type: ignore 的三种合理用法"
# 1. 你确认代码正确，但类型检查器的能力有限
value = getattr(obj, attr_name)  # type: ignore[attr-defined]

# 2. 和没有类型存根的 C 扩展交互
import some_c_extension  # type: ignore[import-untyped]

# 3. 临时绕过，附上 TODO
result = complex_dynamic_call()  # type: ignore[no-any-return]  # TODO: add proper types
```

不合理的使用：**用 `# type: ignore` 压制所有错误来让 CI 通过**——这意味着类型注解形同虚设。

**不同检查器对同一代码的判断可能不同**

```python title="不同检查器对同一段泛型代码的判断可能不同"
from typing import TypeVar

T = TypeVar("T")

def identity(x: T) -> T:
    return x

reveal_type(identity(42))
# mypy:    Revealed type is "builtins.int"
# pyright: Type of identity(42) is "int"
# 结果一样

# 但在某些边界情况下，两者的推断会有差异
# 特别是涉及 overload 解析、TypeVar 的多重约束时
```

如果项目同时使用 mypy 和 pyright，偶尔需要同时满足两者的要求。遇到冲突时，优先修正代码而不是加 `# type: ignore`。

## 四、类型信息消费层（下）：动态消费——运行时如何读取类型注解

类型注解在运行时**默认被忽略**——Python 解释器不会因为 `x: int = "hello"` 而报错。但注解本身是保留在对象上的，任何代码都可以在运行时把它读出来加以利用：有的用来生成代码（`@dataclass`），有的用来生成校验器（Pydantic），有的用来做即时检查（beartype）。

这一节关注的是**机制**：运行时工具通过什么途径拿到注解、在什么时机拿、拿到之后做了什么。至于用这些工具**怎么设计数据结构**（建模、校验、序列化、配置），是[《数据契约设计》第二章](/python-data-contract-design-dataclass-pydantic-and-settings.html#二工程落地数据契约设计)「工程落地：数据契约设计」的主题。

### 1. isinstance、`__annotations__` 与 get_type_hints()：原生能力

**isinstance：最基本的运行时类型检查**

```python title="isinstance 做运行时类型分派"
def process(value: int | str) -> str:
    if isinstance(value, int):
        return str(value * 2)
    elif isinstance(value, str):
        return value.upper()
```

`isinstance` 是 Python 内置的运行时类型检查，不依赖 `typing` 模块。它的限制：

- **不支持泛型**：`isinstance(x, list[int])` 会报错（`list[int]` 不是运行时类型）
- **Union 要看版本**：3.10 起才能写 `isinstance(x, int | str)`，之前只能传元组 `(int, str)`
- **不支持 Protocol**：除非加了 `@runtime_checkable`

**`__annotations__`：注解存放在哪里**

在 Python 中，当你在类内部写下 `id: int` 但不赋值时，解释器并不会把它当作普通类变量，而是把这个映射关系存入类的 `__annotations__` 字典：

```python title="类属性注解落在 __annotations__ 字典里"
class RawUser:
    id: int
    name: str

print(RawUser.__annotations__)
# {'id': <class 'int'>, 'name': <class 'str'>}
```

普通的类对这个字典视而不见——它就静静躺在那里，不影响任何运行时行为。但 `@dataclass` 装饰器和 Pydantic 的元类正是通过读取它，拿到了模型所需的字段名和目标类型。**这是所有"运行时消费类型注解"的框架的共同起点。**

函数也一样：

```python title="函数注解同样落在 __annotations__ 里"
def greet(name: str, age: int = 18) -> str:
    return f"{name} is {age}"

print(greet.__annotations__)
# {'name': <class 'str'>, 'age': <class 'int'>, 'return': <class 'str'>}
```

**get_type_hints()：更可靠的注解读取**

```python title="get_type_hints() 读取类注解"
from typing import get_type_hints

class User:
    name: str
    age: int
    email: str | None = None

hints = get_type_hints(User)
# {'name': <class 'str'>, 'age': <class 'int'>, 'email': str | None}
```

`get_type_hints()` 返回一个类或函数的类型注解字典。它比直接读 `__annotations__` 更可靠，差别有四点：

| | `__annotations__` | `get_type_hints()` |
|---|---|---|
| 字符串注解 | 原样返回字符串 | 在定义所在模块的命名空间里求值为类型对象 |
| 继承来的字段 | 只有当前类自己的 | 合并整条 MRO 上的注解 |
| `Optional` 补全 | 不处理 | 3.10 及之前：带 `None` 默认值的参数补成 `Optional[X]`；3.11 起不再补 |
| `Annotated` 元数据 | 原样保留 | 默认去掉，`include_extras=True` 才保留 |

Table: __annotations__ 与 get_type_hints() 的差别

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：get_type_hints 解析类注解的路径
flowchart TB
    C["get_type_hints(Node)"] --> M["沿 Node.__mro__ 逐个取各类自己的 __annotations__"]
    M --> S{"值是字符串？"}
    S -- "是，如 'Node | None'" --> E["<b>在该类所在模块的 globals 里 eval</b><br/>名字找不到就抛 NameError"]
    S -- "否，已是类型对象" --> K["原样保留"]
    E & K --> R["<b>合并成一个 dict 返回</b><br/>默认去掉 Annotated 的元数据"]
```

第一点尤其重要。开启 `from __future__ import annotations` 后（或使用前向引用），所有注解都会以字符串形式保存：

```python title="from __future__ import annotations 后注解变成字符串"
from __future__ import annotations

class Node:
    value: int
    next: Node | None       # 此时 Node 还没定义完

print(Node.__annotations__)
# {'value': 'int', 'next': 'Node | None'}   ← 是字符串，不是类型

from typing import get_type_hints
print(get_type_hints(Node))
# {'value': <class 'int'>, 'next': Node | None}   ← 已求值
```

所以框架读注解时一般走 `get_type_hints()` 或自己的等价实现，而不是裸的 `__annotations__`——这是 Pydantic、beartype 等框架的底层基础：它们在运行时读取注解，然后根据注解生成校验逻辑。

> [!IMPORTANT] 版本差异：注解什么时候求值
> 3.13 及之前，`class` / `def` 执行时就求值注解，结果存进 `__annotations__`；`from __future__ import annotations` 让它们保存成字符串，留给 `get_type_hints()` 求值。3.14 起按 PEP 649 / 749 默认延迟求值：第一次读取 `__annotations__` 时才计算，新模块 `annotationlib.get_annotations()` 还能按 `FORWARDREF`、`STRING` 等格式读取，前向引用不再需要手写引号。`from __future__ import annotations` 在 3.14 里仍然生成字符串。

> [!NOTE] 与 Java 对照：反射读到的泛型信息
> Java 的 `Field.getGenericType()` 能读到字段声明里的 `List<String>`，擦除的是对象本身：一个 `ArrayList` 实例不记得自己的 `String`。Python 也类似：`get_type_hints()` 读的是声明处的注解，`list[int]` 能原样拿到；但 `[1, 2]` 这个列表对象本身没有元素类型，`Stack[int]()` 创建出的实例也不会被检查。两边不同的地方在于 Python 的注解可能是字符串或延迟求值的表达式，读的时候要能在原模块里解析出名字。

```python title="框架底层示意：读注解生成校验逻辑"
# 框架底层原理示意
def validate(cls, data: dict) -> object:
    hints = get_type_hints(cls)
    instance = cls.__new__(cls)
    for field_name, field_type in hints.items():
        value = data[field_name]
        if not isinstance(value, field_type):   # 简化版——实际框架处理更复杂
            raise TypeError(f"{field_name} expects {field_type}, got {type(value)}")
        setattr(instance, field_name, value)
    return instance
```


### 2. 框架如何消费注解：代码生成与元类

上一节的 `validate()` 是一个玩具示例。真实框架读到注解之后做什么？主要有两条技术路线：**装饰器 + 代码生成**（`@dataclass`）和**元类 + 验证树**（Pydantic）。

**`@dataclass`：读注解，生成代码，但不校验**

标准库的 `@dataclass` 是一个装饰器。当它包裹一个类时：

1. 读取该类的 `__annotations__` 字典，得到字段名和字段顺序；
2. 在内存中拼接一段形如 `def __init__(self, id, name): self.id = id ...` 的**源码字符串**；
3. 用内置的 `exec()` 把这段字符串编译成真正的函数对象，绑定到类上。

本质是在类定义完成之后，由外挂的装饰器往类里塞方法。可以直接把生成的结果打印出来：

```python title="用 inspect 打印 dataclass 生成的 __init__"
from dataclasses import dataclass
import inspect

@dataclass
class User:
    id: int
    name: str

print(inspect.signature(User.__init__))
# (self, id: int, name: str) -> None      ← 这个 __init__ 是 exec 生成的
```

`@dataclass` 只用注解做"字段声明"，它**完全不做类型校验**。注解在这里是触发器，不是检查依据：

```python title="dataclass 不校验类型：错误类型照样构造成功"
user = User(id="not an int", name=123)   # 不报错！
print(user.id)                            # 'not an int'
```

生成 `__init__` 时用 `exec` 拼字符串，是 CPython 标准库 `dataclasses.py` 的实现方式，不是语言规定；3.14 起它读注解时也改走 `annotationlib`，对未定义的前向引用更宽容。

`dataclasses` 基本不关心注解的内容是不是一个合法类型——写 `id: "随便什么字符串"` 它也照样生成 `__init__`。它只认几个特殊标记：`ClassVar` 不算字段，`InitVar` 只进 `__init__` 不存成属性，`KW_ONLY` 之后的字段变成仅限关键字参数。除此之外，在类型信息的消费谱系里，`@dataclass` 属于**最轻度**的消费者：它关心"有哪些字段"，不关心"字段是什么类型"。

**Pydantic：元类拦截 + 构建验证树**

Pydantic 走的是更底层的**元类**机制。当模型继承 `BaseModel` 时，Python 在**类创建阶段**（不是实例化阶段，更不是调用阶段）就会触发 Pydantic 的自定义元类。

Pydantic v2 中元类的核心流程：

1. **类创建期的拦截与组装**：元类拦截类的创建过程，遍历 `__annotations__` 的每个字段，检查是否附带 `EmailStr`、`Field()`、`Annotated[...]` 等高级定义；
2. **构建验证树**：为该模型构建一套验证树结构。v2 为了性能，把这部分核心校验逻辑编译后交给 Rust 编写的引擎 `pydantic-core` 驱动；
3. **挂上验证器**：编译好的验证器存为类属性 `__pydantic_validator__`。`BaseModel.__init__` 是所有模型共用的一个方法，不为每个类另外生成；调用 `User(id="123")` 时它把入参交给这个验证器——先清洗与转换（`"123"` → `123`），再执行复杂校验（正则、范围），通过后写入实例；失败则收集**所有**错误路径，一次性抛出结构化的 `ValidationError`。

关键在于**时机**：验证树是在类定义时一次性构建好的，实例化时只是执行它。把两条路线按"类定义时"和"实例化时"两个时刻对齐，差别就在第二行：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 290}}}%%
%% 图：@dataclass 与 Pydantic 在类定义时与实例化时各做了什么
flowchart LR
    subgraph DC["@dataclass"]
        direction TB
        D1["<b>类定义时（一次）</b><br/>• class 语句执行完，装饰器读 __annotations__<br/>• 拼出 __init__ 源码，exec 成函数挂到类上"]
        D2["<b>实例化时（每次）</b><br/>• User(id='x', name=1)<br/>• 生成的 __init__ 只做 self.id = id<br/>• 不看类型，照样构造成功"]
        D1 --> D2
    end
    subgraph PD["Pydantic BaseModel"]
        direction TB
        P1["<b>类定义时（一次）</b><br/>• 元类 ModelMetaclass 拦截类的创建<br/>• get_type_hints 解析每个字段<br/>• 构建 core schema，交给 pydantic-core 编译成验证器"]
        P2["<b>实例化时（每次）</b><br/>• User(id='123', name='a')<br/>• 入参送进验证器：先转换 '123' → 123，再校验<br/>• 失败则收集全部错误，抛 ValidationError"]
        P1 --> P2
    end
    DC ~~~ PD
```

v1 也是在类创建时就准备好各字段的校验器，v2 的提速主要来自把整套校验编成一个 core schema、交给 Rust 写的 `pydantic-core` 执行，官方给出的提速在 4–50 倍之间。

```python title="Pydantic BaseModel：类定义时构建验证树"
from pydantic import BaseModel

class User(BaseModel):
    id: int
    name: str

# 类定义完成的那一刻，验证器就已经生成好了
print(type(User))               # <class 'pydantic._internal._model_construction.ModelMetaclass'>
print(User.__pydantic_core_schema__ is not None)   # True
```

上面 `type(User)` 打印出 `ModelMetaclass` 而不是 `type`，正是[《类型表达与 typing 工具箱》第二章](/python-type-expression-and-the-typing-toolbox.html#二类型表达从基础注解到-typing-工具箱) §7 "类的类型是 `type`，自定义元类则是 `type` 的子类"那条规则的直接体现。`User` 这个**类对象**是 `ModelMetaclass` 的实例；它能传给接受 `type[BaseModel]` 的函数，则是因为 `User` 是 `BaseModel` 的子类——前者说的是类由谁创建，后者说的是类之间的继承关系。

> 元类本身的机制（`type` 的三参数形式、`__new__` 的拦截时机、与 `__init_subclass__` 的取舍）在[《Python 的动态机制及工程实践》](/python-reflection-metaprogramming-and-plugin-architecture.html)的"元类：控制类的创建过程"一节有完整展开，这里只关注它作为注解消费者的角色。

**两条路线的对比**

| | `@dataclass` | Pydantic `BaseModel` |
|---|---|---|
| 介入方式 | 装饰器，类创建**之后** | 元类，类创建**过程中** |
| 读注解的手段 | `__annotations__` | `get_type_hints()`（处理前向引用） |
| 拿注解干什么 | 只取字段名和顺序，生成 `__init__` | 解析类型语义，构建验证树 |
| 注解内容是否被理解 | **否**，只当占位符 | **是**，驱动转换与校验 |
| 运行时校验 | 无 | 有（Rust 实现的 `pydantic-core`） |
| 实现技术 | `exec()` 动态代码生成 | 元类 + Rust 扩展 |

Table: @dataclass 与 Pydantic BaseModel 消费注解的两条路线

> [!NOTE] 与 Java 对照：Lombok 与 Bean Validation
> `@dataclass` 的作用接近 Lombok：根据字段声明补出构造器等方法，不校验值。Pydantic 的位置接近 Hibernate Validator，按声明的约束在运行时校验，但它还会做类型转换和 JSON Schema 生成，不是一一对应。时机也不同：Lombok 在编译期改 AST，`@dataclass` 在 `class` 语句执行完后、运行时生成方法。

> **接下来**：这一节讲的是"框架怎么读注解"。至于**用**这些框架怎么设计数据结构——什么时候该用 `dataclass`、什么时候该上 Pydantic、如何做序列化和配置管理——见[《数据契约设计》第二章](/python-data-contract-design-dataclass-pydantic-and-settings.html#二工程落地数据契约设计)「工程落地：数据契约设计」。


### 3. beartype 与其他运行时检查工具

**beartype：零配置的运行时类型检查**

如果你不需要 Pydantic 的完整数据建模能力，只想在运行时检查函数参数类型，[beartype](https://github.com/beartype/beartype) 是一个轻量级选择：

```python title="beartype 装饰器做函数参数的运行时检查"
from beartype import beartype

@beartype
def add(a: int, b: int) -> int:
    return a + b

add(1, 2)       # OK
add(1, "2")     # beartype.roar.BeartypeCallHintParamViolation:
                # @beartyped add() parameter b="2" violates hint <class 'int'>
```

| 特性 | beartype | Pydantic | 纯 isinstance |
|---|---|---|---|
| 使用方式 | `@beartype` 装饰器 | 继承 `BaseModel` | 手动写 `if isinstance` |
| 校验时机 | 函数调用时 | 对象实例化时 | 你调用时 |
| 支持泛型 | 支持（`list[int]`） | 支持 | 不支持 |
| 性能开销 | 极低（O(1) 抽样检查） | 中等（完整校验） | 最低 |
| 数据转换 | 不做 | 自动转换 | 不做 |
| 适用场景 | 防御式编程、调试期 | API 边界、数据建模 | 简单分支判断 |

Table: beartype、Pydantic 与纯 isinstance 的对比

**typeguard：另一个运行时检查库**

```python title="typeguard 的 typechecked 装饰器"
from typeguard import typechecked

@typechecked
def process(data: list[str]) -> dict[str, int]:
    return {s: len(s) for s in data}
```

[typeguard](https://github.com/agronholm/typeguard) 功能类似 beartype，但做**完整**检查（不是抽样），性能开销更大。适合测试环境。

**何时需要运行时类型检查**

**需要的场景**：
- API 入参校验（用 Pydantic）
- 外部数据解析（JSON、配置文件、用户输入）
- 调试期防御（用 beartype，发版时可关闭）

**不需要的场景**：
- 内部函数调用——静态检查已经足够
- 性能关键路径——任何运行时检查都有开销
- 类型检查器已经保证正确的代码


### 4. 静态与运行时的协作边界

Python 类型系统的一个核心设计原则是：**静态检查和运行时检查是互补的，不是替代关系**。

**分工**

| | 静态检查（mypy / pyright） | 运行时检查（Pydantic / beartype） |
|---|---|---|
| 覆盖范围 | 你写的代码 + 有存根的库 | 所有实际运行的数据 |
| 检查时机 | 开发时 / CI | 运行时 |
| 性能开销 | 零（不影响运行） | 有（校验成本） |
| 能做到 | 推断、收窄、穷尽检查 | 精确值校验（范围、格式、正则） |
| 做不到 | 校验外部输入的具体值 | 类型推断、代码可读性提升 |

Table: 静态检查与运行时检查的分工

**推荐实践**

**1. 信任边界（Trust Boundary）模式**：在系统的**入口处**做运行时校验，内部用静态检查。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：信任边界：入口运行时校验，内部依靠静态检查
flowchart TB
    IN["<b>HTTP 请求体 JSON</b><br/>{'prompt': 'hi', 'max_tokens': '16'}"] --> V["<b>入口：FastAPI 调用 Pydantic</b><br/>• '16' 转成 16<br/>• 请求校验失败默认返回 422"]
    V --> OBJ["校验通过的 CompletionRequest 对象"]
    OBJ --> CORE["<b>内部：engine.generate(...)</b><br/>• 避免重复解析<br/>• mypy / pyright 在开发时检查调用"]
```

```python title="信任边界模式：入口用 Pydantic 校验，内部信任类型"
# 入口：运行时校验——外部数据不可信
@app.post("/v1/completions")
async def create_completion(request: CompletionRequest):  # Pydantic 校验
    # 经过 Pydantic 校验后，内部可以信任类型正确
    result = engine.generate(request.prompt, request.params)
    return result

# 内部：静态检查——数据已经可信
def generate(self, prompt: str, params: SamplingParams) -> GenerateOutput:
    tokens = self.tokenizer.encode(prompt)  # mypy 按 str 检查；不会在运行时拦截错误值
    ...
```

**2. 保持一致**：静态注解和运行时校验的类型要匹配。

```python title="好坏对照：Pydantic 字段注解与 mypy 类型是否一致"
# 好：Pydantic 模型的字段注解 == mypy 看到的类型
class Config(BaseModel):
    batch_size: int = 32

# 坏：运行时校验和类型注解不一致
class Config(BaseModel):
    batch_size: Any = 32  # 运行时不校验，mypy 也不检查——两头都放弃了
```

**3. 不要在热路径上做运行时检查**

```python title="好坏对照：运行时检查不要放在 forward 热路径"
# 坏：每次 forward 都做运行时类型检查
@beartype
def forward(self, x: torch.Tensor) -> torch.Tensor:  # GPU 推理瓶颈
    ...

# 好：只在初始化时检查
@beartype
def __init__(self, config: ModelConfig) -> None:  # 只调用一次
    ...
```

## 五、本文小结

[《类型表达与 typing 工具箱》](/python-type-expression-and-the-typing-toolbox.html)里写下的注解，经过本篇的三段才起作用：**分发**——inline 注解随源码走，C 扩展与无注解的库靠 `.pyi` 存根，`py.typed` 告诉检查器"这个包的注解可信"，typeshed 与 `types-*` 补第三方的缺口；**静态消费**——mypy / pyright 在开发时做推理、收窄与兼容性检查，但只看到"写下来的"，看不到运行时的真实数据；**动态消费**——`__annotations__` / `get_type_hints()` 是原生入口，`@dataclass` 读注解生成代码（把注解当字段清单，不理解语义），Pydantic 用元类在类创建时读注解并编成校验器（理解语义），beartype 在调用时按注解检查。

两侧的分工是：**静态检查管"写得对不对"，运行时校验管"来的数据对不对"**——前者零运行时开销但看不见外部输入，后者看得见外部输入但每次都要付钱。所以边界上用运行时校验、内部靠静态检查，这就是[《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)数据契约设计的出发点。

## 六、自测

1. Python 的类型注解在运行时默认做什么？谁在消费它？

   <details markdown="1"><summary>答案</summary>

   什么都不做——解释器只把注解存进 `__annotations__`，不检查、不转换。消费者是人（文档）、静态检查器（mypy / pyright）、以及运行时库（Pydantic、dataclasses、FastAPI）主动读取注解。

   </details>

2. 一个纯 Python 包写满了注解，为什么用户的 mypy 仍把它当成无类型（`Any`）？怎么修？

   <details markdown="1"><summary>答案</summary>

   PEP 561 要求包里放一个空的 `py.typed` 标记文件，检查器才会读取它的 inline 注解；没有这个文件，mypy 把整个包视作无类型来源，所有导入都是 `Any`。修法是在包目录加 `py.typed` 并确保它进 wheel（`package_data`）；C 扩展或不想暴露源码的部分则提供 `.pyi` 存根。

   </details>

3. 环境里同时装了 `requests`（假设它自带 `py.typed`）和 `types-requests`，mypy 用哪一份类型信息？想临时修正其中一个签名，存根应该放在哪里？

   <details markdown="1"><summary>答案</summary>

   用 `types-requests` 装进来的 `requests-stubs/`：独立存根包排在第 3 级，先于第 4 级带 `py.typed` 的已安装包，命中即停。想盖掉它，把修改过的 `.pyi` 放进 `MYPYPATH` / `mypy_path` 指向的目录——那是第 1 级，比所有已安装的包都先被查。

   </details>

[^q0]: 三个环节：（1）**写下**——解释器把注解求值（或在 `from __future__ import annotations` / PEP 649 下延迟为字符串 / 惰性求值）存进 `__annotations__`；（2）**静态检查器**（mypy / pyright）在不运行代码的情况下读源码，把 `Tensor | None` 当作类型做流敏感的窄化检查，能发现调用处传了错的类型、忘了判 `None`，但对运行时才知道的形状、设备、动态构造的属性无能为力；（3）**运行时框架**（Pydantic、dataclass、FastAPI、`torch.jit.script`）通过 `typing.get_type_hints` / `inspect` 读到同一份注解对象，用它生成校验器、序列化器或签名，能在运行时拒绝坏数据、做转换，但不做全程序推断。两边读的是同一份信息，但一个在开发期做推理检查、一个在运行期处理真实数据，谁都替代不了谁。
