---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（08）：类型系统（中）——类型信息的分发与消费"
subtitle: "Type System II: Distributing and Consuming Type Information"
tags: [Python]
catalog: true
date: 2026-01-27 12:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、Pydantic v2.14.4 发布于本文日期之后。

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
        C3["<b>静态分析与推理（第三章）</b><br/>• mypy 与 pyright<br/>• 配置与渐进式引入<br/>• 怎样认识运行时生成的方法<br/>• 静态检查的能力边界"]
        C4["<b>运行时读取注解（第四章）</b><br/>• 注解存在哪里，什么时候求值<br/>• get_type_hints() 与二十行的校验器<br/>• dataclass、Pydantic、beartype 怎样读注解<br/>• 静态与运行时的分工"]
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
- **静态分析与推理**：mypy、pyright 不 import 代码，按查找顺序读源码或存根，推理类型并报错；老项目可以按模块逐步打开；运行时才生成的方法，要靠 `dataclass_transform` 或插件告诉检查器（[第三章](#三类型信息消费层上静态分析与推理)）。
- **运行时读取注解**：注解存在 `__annotations__` 里，3.14 起到第一次读取时才求值；dataclass 据此生成 `__init__`，Pydantic 据此校验进来的数据，beartype 在每次调用时检查（[第四章](#四类型信息消费层下动态消费运行时如何读取类型注解)）。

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

文中的输出来自 Python 3.12、mypy 2.5.0、pyright 1.1.414 和 Pydantic 2.14.4，与 Python 3.14 不同的地方单独说明。

### 1. 在三篇地图上的位置

![类型信息的三层地图：提供层、消费层与数据契约](/img/in-post/python-type-information-distribution-and-consumption-type-info-map.svg)

本篇讲图里中间的两格：提供层下半的**类型载体与分发**，以及整个**消费层**——静态与动态。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 类型载体与分发 | `.pyi` 存根、typeshed 与查找顺序<br/>`py.typed` 与 PEP 561<br/>inline types 还是 stub |
| 三 | 类型信息消费层（上）：静态分析与推理 | mypy 与 pyright<br/>配置与渐进式引入<br/>检查器怎样认识运行时生成的方法<br/>静态检查的能力边界 |
| 四 | 类型信息消费层（下）：动态消费 | 注解存在哪里<br/>注解什么时候求值<br/>`get_type_hints()`<br/>二十行写一个校验器<br/>`@dataclass` 与 Pydantic<br/>beartype 与 typeguard<br/>静态与运行时的分工 |
| 五 | 本文小结 |  |
| 六 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、类型载体与分发：存根、typeshed 与 py.typed

假设有一个 C 扩展 `fastops`，里面的 `make(n)` 接收一个整数。调用时不小心传了字符串：

```python title="调用 C 扩展，参数类型传错"
import fastops

fastops.make("3")
```

mypy 打不开 `.so` 里的 C 代码，看不到 `make` 要什么，只能报找不到类型信息，把 `make` 当成 `Any`。`"3"` 传错了，它一句也没有提，要到运行时才会崩。

在旁边放一个 `fastops.pyi`，只写签名：

```python title="fastops.pyi：只有签名，没有实现"
def make(n: int) -> list[float]: ...
```

```text title="有了 .pyi，mypy 就能发现传错了类型"
error: Argument 1 to "make" has incompatible type "str"; expected "int"  [arg-type]
```

纯 Python 的库也有同样的问题：注解写在源码里，检查器还得知道「这个包的注解可以用」。这一章讲的就是类型信息写在哪里、检查器按什么顺序去找：

| 机制 | 分工 |
|---|---|
| `.py` | 类型信息与 Python 实现写在同一个文件中 |
| `.pyi` | 单独描述模块的接口和类型信息 |
| typeshed | 为标准库及部分第三方库提供外部存根 |
| `types-*` | 以独立软件包形式分发第三方库的类型存根 |
| `py.typed` | 声明包内的类型信息可以提供给下游类型检查器 |
| PEP 561 | 规定 Python 包分发类型信息的相关机制 |

Table: 类型信息载体的分工

### 1. .pyi 存根文件与 typeshed

**.pyi 文件**

`.pyi`（Python Interface）文件只包含签名，不包含实现。它告诉类型检查器一个模块里有什么函数、什么类型：

```python title="PyTorch 的 C++ 扩展模块 torch._C 的存根（简化）"
# torch/_C/__init__.pyi

def is_grad_enabled() -> bool: ...
def _set_grad_enabled(enabled: bool) -> None: ...

class TensorBase:
    requires_grad: bool
    shape: Size
    def dim(self) -> int: ...
```

`.pyi` 文件的语法和普通 Python 完全一样，只是函数体都用 `...`（Ellipsis）代替。

**typeshed**

[typeshed](https://github.com/python/typeshed) 是 Python 官方维护的类型存根仓库，覆盖：

- **Python 标准库**的所有模块（`os`、`sys`、`json`、`asyncio` 等）
- **部分第三方库**（`PyYAML`、`psutil` 等）

mypy 和 pyright 都**内置了标准库部分**，用标准库时不需要安装任何存根。第三方部分两者不同：mypy 不带，要另外安装；pyright 连第三方存根也一起内置。所以同一个项目，没装存根时 mypy 报缺少类型信息，pyright 却正常，这是两边结果不同的常见原因。

**types-* 独立存根包**

typeshed 里的第三方存根不随 mypy 内置（mypy 0.900 起拆了出去），而是由 typeshed 自动发布到 PyPI，一个库一个包，命名规则为 `types-<package>`：

```bash title="安装 types-* 独立存根包"
pip install types-PyYAML       # PyYAML 的类型存根
pip install types-psutil       # psutil 的类型存根
```

装好以后，mypy 会自动发现并使用。库自己带上了类型信息之后，对应的 `types-*` 就该卸掉，原因在下面的查找顺序里。

**存根文件的查找优先级**

一个模块的类型信息去哪找、谁先谁后，[PEP 561](https://peps.python.org/pep-0561/#type-checker-module-resolution-order) 规定了顺序，mypy 2.5.0 基本照这个顺序实现（[`mypy/modulefinder.py`](https://github.com/python/mypy/blob/v2.5.0/mypy/modulefinder.py) 的 `FindModuleCache._find_module`）：

1. **手动指定的路径**：`MYPYPATH` 环境变量，以及配置文件（`mypy.ini` 或 `pyproject.toml` 的 `[tool.mypy]`）里的 `mypy_path`。放自己写的或修过的存根，排在最前，是为了能盖掉装好的包里有问题的存根或注解
2. **用户代码**：这次检查的源码所在目录（命令行给的文件所在目录、当前目录）
3. **独立存根包**：site-packages 里的 `<pkg>-stubs/` 目录。`pip install types-requests` 装进去的就是 `requests-stubs/`。它排在库本身前面，库自带 `py.typed` 也一样
4. **带 `py.typed` 的已安装包**：库自己发布的类型信息，inline 写在 `.py` 里的，或者随包发布的 `.pyi`（如 PyTorch 的 `torch/_C/__init__.pyi`），都在这一级。没有 `py.typed` 的包 mypy 不读，报 `module is installed, but missing library stubs or py.typed marker`
5. **typeshed**：标准库存根

这五级是"**第一个命中的胜出**"：找到一处就停，后面的不再看。

**例子**：requests 从 2.34.0（2026-05-11 发布）起自带注解和 `py.typed`，它的存根包从此不再需要。但项目里以前装过的 `types-requests` 还在。这时 mypy 读的是第 3 级的 `requests-stubs/`，也就是照着旧版本写的存根，requests 自带的新注解**根本不会被打开**。用 requests 2.34.2 和 `types-requests` 2.33.0 实测就是这样，卸掉存根包才会读到第 4 级：

```mermaid
%%{init: {"flowchart": {"rankSpacing": 30, "nodeSpacing": 18, "wrappingWidth": 300}}}%%
%% 图：mypy 为一个 import 查找类型信息的顺序：第一个命中的胜出
flowchart TB
    S["代码里写了 import requests"] --> L1["<b>1. MYPYPATH / mypy_path</b>"]
    L1 -- "没有" --> L2["<b>2. 被检查的源码目录</b>"]
    L2 -- "没有" --> L3["<b>3. site-packages/requests-stubs/</b><br/>pip install types-requests 装的"]
    L3 -- "没有" --> L4["<b>4. site-packages/requests/</b><br/>且包里有 py.typed"]
    L4 -- "没有这个包" --> L5["<b>5. typeshed</b><br/>标准库存根"]
    L5 -- "没有" --> N["报 Cannot find implementation or library stub"]
    L1 & L2 & L3 & L4 & L5 -- "有" --> H["用这一份，停止查找"]
    L4 -. "包在，但没有 py.typed" .-> M["报 missing library stubs or py.typed marker<br/>按 Any 处理"]
```

同一个目录里 `foo.pyi` 和 `foo.py` 都在时，只读 `.pyi`。

> [!NOTE] mypy 对标准库和常见库的特殊处理
> - 查标准库模块时，typeshed 会提到已安装的包前面，免得 PyPI 上的同名移植包（比如 `dataclasses`）盖掉标准库存根。
> - 有些库 mypy 知道存根包叫什么。装了 requests 2.32.5、没装存根时，报的是 `Library stubs not installed for "requests"`，并提示 `pip install types-requests`，不是图里那两句。

> [!NOTE] 与 Java 对照：存根与 .class
> Java 的类型签名由编译器写进 `.class`，下游编译只要拿到 jar（或只含签名的 API jar）就能检查调用。Python 没有这一步编译产物：检查器要么读 `.py` 源码里的注解，要么读单独的 `.pyi`。所以 `.pyi` 更像手工维护的"签名文件"，内容是否和实现一致没有编译器保证。


### 2. py.typed、PEP 561 与类型信息发布

mypy 默认不相信第三方包里的注解：它们可能不完整，也可能根本没有人检查过。[PEP 561](https://peps.python.org/pep-0561/) 规定了库怎样声明「我的类型信息可以用」：在包的根目录放一个空文件 `py.typed`。

``` title="带 py.typed 标记的包目录"
mypackage/
├── __init__.py
├── py.typed          ← 标记文件，可以是空文件
├── core.py           ← 源码中直接写类型注解
└── _c_extension.pyi  ← C 扩展的存根
```

没有这个文件时，包里的注解写得再全，下游的 mypy 也只报 `missing library stubs or py.typed marker`，把整个包当作 `Any`。

**三种类型信息发布方式**

| 方式 | 说明 | 例子 |
|---|---|---|
| **Inline types** | 源码中直接写注解 + `py.typed` | FastAPI, Pydantic, httpx |
| **包内存根** | `.pyi` 文件随包发布 + `py.typed` | PyTorch (`torch/_C/*.pyi`) |
| **独立存根包** | 单独的 `types-*` 包 | `types-PyYAML` |

Table: 三种类型信息发布方式

- **PyTorch** 两种都用：Python 代码直接写注解，C++ 扩展用 `.pyi`。
- **NumPy** 的实现大量在 C 里，签名写在随包发布的 `.pyi` 里。

### 3. inline types vs stub：如何选择

如果你在**开发一个库**，需要决定如何提供类型信息：

| 考量 | Inline types（推荐） | .pyi 存根 |
|---|---|---|
| 维护成本 | 低——类型和代码一起改 | 高——改代码后要同步改存根 |
| 适用场景 | 纯 Python 库 | C 扩展、需要对外隐藏实现 |
| 对调用方的体验 | 跳转到源码能看到完整实现 | 跳转到 `.pyi` 只能看签名 |
| 运行时开销 | 极小：注解要求值一次，时机见[第四章](#2-注解什么时候求值) | 零 |

Table: Inline types 与 .pyi 存根的选择考量

**推荐**：如果你的库是纯 Python，直接在源码中写类型注解 + 加 `py.typed` 标记。只有 C 扩展模块才需要 `.pyi` 存根。

`py.typed` 和 `.pyi` 要跟着进 wheel，下游才用得上。setuptools 从 69.0.0 起默认会把它们打包进去，不用另外配置；用别的构建工具，或者版本更老，就解开 wheel 看一眼。打包的完整配置见[《工程化与生产交付》](/python-engineering-and-production-delivery.html)。

## 三、类型信息消费层（上）：静态分析与推理

类型信息写好了、分发好了，接下来就是"谁来用"。消费方分为两种：**静态分析工具**在开发时检查类型正确性，**动态工具**在运行时利用类型信息做校验和解析。两者互补，不是替代关系。

解释器会求值并保存注解，但不据此检查参数或返回值——`x: int = "hello"` 照样运行。在开发阶段让注解产生价值的是**静态类型检查器**。

### 1. mypy 与 pyright

**mypy**

mypy 是最早的 Python 类型检查器，由 Jukka Lehtosalo 从 2012 年开始开发，Guido van Rossum 后来加入，现在是 `python` 组织下的项目。

```bash title="安装并运行 mypy"
pip install mypy

mypy src/                 # 基本检查
mypy --strict src/        # 严格模式（推荐新项目）
```

**pyright**

pyright 由 Microsoft 开发，用 TypeScript 编写，是 VS Code 插件 Pylance 的后端，在编辑器里边写边报错。

```bash title="安装并运行 pyright"
pip install pyright

pyright src/
```

**两者会给出不同的结果**

最容易遇到的一处差别，是没有写注解的装饰器：

```python title="装饰器没有注解，被装饰的函数还剩什么类型"
def log(func):
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper

@log
def add(a: int, b: int) -> int:
    return a + b

add("1", 2)
```

| | `add` 是什么类型 | `add("1", 2)` |
|---|---|---|
| mypy | `Any`，装饰器没写类型，就不再追究 | 不报错 |
| pyright | `(a: int, b: int) -> int`，从装饰器的函数体推出来 | 报错：`"Literal['1']" is not assignable to "int"` |

Table: 同一段代码，mypy 与 pyright 的判断

所以本地用 VS Code（pyright）、CI 用 mypy 的项目，编辑器里的红线到了 CI 不一定出现。给装饰器写上类型，两边就一致了，写法见[《类型表达与 typing 工具箱》的「ParamSpec」一节](/python-type-expression-and-the-typing-toolbox.html#4-paramspec把参数表整个带过去)。

| 特性 | mypy | pyright |
|---|---|---|
| 实现语言 | Python（用 mypyc 编译） | TypeScript，运行在 Node.js 上 |
| 编辑器集成 | 需要插件 | VS Code 的 Pylance 内置 |
| 没有注解的函数体 | 默认不检查 | 默认检查 |
| 第三方存根 | 要安装 `types-*` | 内置 |
| 扩展方式 | 支持插件 | 不支持插件 |

Table: mypy 与 pyright 的其他差别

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
# 空容器，同一作用域里后面也没有往里放东西
# （后面有 items.append(1) 时，mypy 能推断出 list[int]）
items: list[str] = []

# 复杂的工厂/注册表模式
registry: dict[str, Callable[..., Module]] = {}

# 函数参数——必须注解（mypy --strict 要求）
def process(data):    # mypy --strict: error: Function is missing a type annotation
    ...
```


### 2. 配置实践与渐进式引入

已有的大型项目，不可能一步到位打开 `--strict`。下面用同一个文件，看检查一级一级收紧时，mypy 各报出什么：

```python title="service.py：一个标错返回类型的函数，两个没写注解的函数"
def parse_limit(raw: str) -> int:
    return raw


def load(path):
    limits: dict[str, int] = {}
    for line in open(path):
        name, value = line.split("=")
        limits[name] = value          # value 是 str
    return limits


def run(batch):
    return batch
```

| 配置 | 检查到哪里 | 报错数 |
|---|---|---:|
| 默认 | 只查写了注解的函数：`parse_limit` 返回了 `str` | 1 |
| `check_untyped_defs = true` | 没写注解的函数，函数体也查：`load` 把 `str` 存进了 `dict[str, int]` | 2 |
| 再加 `disallow_untyped_defs = true` | 要求每个函数都写注解：`load` 和 `run` 没有写 | 4 |

Table: 同一个文件，配置逐级收紧时的报错数

#### 2.1 第一步：先让默认配置通过，再检查没注解的函数体

vLLM v0.35.0 停在这一级，它的 `pyproject.toml` 是这样写的：

```toml title="vLLM v0.35.0 的 mypy 配置（摘录）"
[tool.mypy]
files = ["vllm", "tests"]
plugins = ['pydantic.mypy']
ignore_missing_imports = true
check_untyped_defs = true
follow_imports = "silent"

[[tool.mypy.overrides]]
module = "tests.*"
disable_error_code = ["arg-type", "assignment"]
enable_error_code = ["method-assign"]
```

**说明**：

- `check_untyped_defs`：没有注解的函数也检查函数体，参数按 `Any` 处理。
- `ignore_missing_imports`：第三方库找不到类型信息时不报错，按 `Any` 处理。代价是包名写错也不会报，新项目最好只对具体的包打开。
- `overrides`：对 `tests.*` 放宽两类错误，正式代码不受影响。
- `plugins`：让 mypy 认识 Pydantic 模型，[下一节](#3-检查器怎样认识运行时生成的方法)讲它的作用。

#### 2.2 第二步：对关键模块收紧

`overrides` 也可以反过来用，只对几个模块提高要求：

```toml title="只要求 api 和 models 两个包写全注解"
[[tool.mypy.overrides]]
module = ["myproject.api.*", "myproject.models.*"]
disallow_untyped_defs = true
disallow_any_generics = true
```

> [!WARNING] 不要在 overrides 里写 strict
> `strict = true` 是全局开关，写在某个模块的 `overrides` 里，**整个项目都会变严格**。用 mypy 2.5.0 实测：只给 `pkg.*` 写 `strict = true`，没有匹配的 `other` 包也报 `Function is missing a type annotation`；换成 `disallow_untyped_defs = true`，才只有 `pkg` 报错。

#### 2.3 第三步：CI 不让新代码变差

```bash title="只检查本次 PR 修改的文件"
git diff --name-only --diff-filter=d origin/main -- '*.py' | xargs mypy
```

`--diff-filter=d` 排除已经删除的文件，否则 mypy 会因为文件不存在而失败。

等所有模块都收紧之后，再把 `[tool.mypy]` 里的配置换成一行 `strict = true`。

> [!NOTE] pyright 的配置
> 写在 `[tool.pyright]` 里，用 `typeCheckingMode` 选择 `off`、`basic`、`standard`、`strict` 四级，默认是 `standard`。只对部分目录收紧，用 `strict = ["myproject/api"]`。

### 3. 检查器怎样认识运行时生成的方法

`@dataclass` 装饰的类没有写 `__init__`，它是装饰器在运行时造出来的。检查器不执行代码，怎么知道 `Config(max_tokens=16)` 合法？

#### 3.1 自己写的装饰器，检查器不认识

标准库的 `@dataclass` 在检查器里有专门的处理。自己写一个作用相同的装饰器，就没有这个待遇：

```python title="自己写的类装饰器，在运行时补上 __init__"
def build[T](cls: type[T]) -> type[T]:
    names = list(cls.__annotations__)

    def __init__(self, **kwargs):
        for name in names:
            setattr(self, name, kwargs[name])

    cls.__init__ = __init__
    return cls


@build
class Config:
    max_tokens: int


Config(max_tokens=16)        # 能运行；mypy 报 Unexpected keyword argument "max_tokens"
```

mypy 按签名理解：`build` 收到一个类，返回同一个类，而这个类没有带参数的 `__init__`。

#### 3.2 dataclass_transform：声明「我会像 dataclass 一样生成方法」

Python 3.12 的 `typing.dataclass_transform`（PEP 681，3.11 加入）用来告诉检查器这件事。只加一行，函数体不变：

```python title="加上 dataclass_transform，检查器按字段推出 __init__"
from typing import dataclass_transform


@dataclass_transform(kw_only_default=True)
def build[T](cls: type[T]) -> type[T]:
    ...                      # 函数体同上


Config(max_tokens=16)        # 通过
Config(max_tokens="16")      # error: Argument "max_tokens" to "Config" has
                             # incompatible type "str"; expected "int"
```

它在运行时几乎什么都不做，只是给检查器看的声明。vLLM v0.35.0 所有配置类用的 `@config` 装饰器就标了它：

```python title="vLLM v0.35.0 vllm/config/utils.py（摘录）"
@dataclass_transform(field_specifiers=(PydanticField,))
def config(cls=None, *, config=None, **kwargs):
    ...                      # 内部调用 pydantic.dataclasses.dataclass
```

Pydantic 的 `BaseModel` 也是这样，在它的元类上标了 `dataclass_transform`，所以 mypy 和 pyright 不装插件也认识 `User(id=1, name="a")`。

#### 3.3 插件：规则更特殊时

有些类的行为和 dataclass 不一样，`dataclass_transform` 表达不了。Pydantic 的 `BaseSettings` 从环境变量取值，必填字段不用在构造时传：

```python title="必填字段来自环境变量"
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    PORT: int = 8000
    DATABASE_URL: str


settings = Settings()
```

mypy 按 dataclass 的规则，认为少传了一个参数：

```text title="没有启用插件时"
error: Missing named argument "DATABASE_URL" for "Settings"  [call-arg]
```

在配置里加上 `plugins = ["pydantic.mypy"]` 就通过了。插件是 mypy 特有的机制，pyright 没有。`BaseSettings` 怎么用，见[《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)。

### 4. 静态检查的能力边界

#### 4.1 三类它看不到的东西

| 情况 | 例子 | 检查器的结果 | 怎么办 |
|---|---|---|---|
| 运行时才加上的属性 | `config.debug = True`，类里没有声明 `debug` | 报 `"Config" has no attribute "debug"`，尽管能运行 | 在类里声明这个属性 |
| 没有类型信息的 C 扩展 | `fastops.make("3")` | 按 `Any` 处理，传错不报 | 写 `.pyi` 存根 |
| 从外面读进来的数据 | `pickle.loads(data)`、`json.load(f)` | 返回 `Any`，之后怎么用都不报 | 用 Pydantic 校验，得到有类型的对象 |

Table: 静态检查看不到的三类内容

三类里，前两类是**代码**的信息不够，补上声明就能解决。第三类是**数据**，写代码时根本不存在，只能在运行时检查，这是[第四章](#四类型信息消费层下动态消费运行时如何读取类型注解)的内容。

> [!NOTE] SQLAlchemy 这类 ORM 不再需要插件
> 旧写法 `id = Column(Integer)`，检查器只知道它是 `Column[int]`，不知道 `user.id` 是 `int`，以前要靠 mypy 插件。SQLAlchemy 2.0 起改写成 `id: Mapped[int] = mapped_column(primary_key=True)`，类型直接写在注解里，mypy 2.5.0 能推断出 `user.id` 是 `int`。

#### 4.2 什么时候用 type: ignore

确认代码正确、而检查器理解不了时，可以让它跳过这一行。要写明错误代码，别的错误才不会一起被盖住：

```python title="type: ignore 要写明错误代码"
import some_c_extension      # type: ignore[import-untyped]
```

有些写法看上去需要，其实多余：`getattr(obj, name)` 和 `pickle.loads(data)` 本来就返回 `Any`，不会报错。`strict` 自带 `warn_unused_ignores`，会把多余的指出来：

```text title="多余的 type: ignore 会被报出来"
error: Unused "type: ignore" comment  [unused-ignore]
```

库升级之后，原来需要的 `ignore` 也会变成多余的，靠这一项可以及时清掉。为了让 CI 变绿而到处加 `# type: ignore`，等于关掉了检查。

## 四、类型信息消费层（下）：动态消费——运行时如何读取类型注解

类型注解在运行时**默认被忽略**——Python 解释器不会因为 `x: int = "hello"` 而报错。但注解本身是保留在对象上的，任何代码都可以在运行时把它读出来加以利用：有的用来生成代码（`@dataclass`），有的用来生成校验器（Pydantic），有的用来做即时检查（beartype）。

这一节关注的是**机制**：运行时工具通过什么途径拿到注解、在什么时机拿、拿到之后做了什么。至于用这些工具**怎么设计数据结构**（建模、校验、序列化、配置），是[《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)的主题。

### 1. 注解存在哪里

在类内部写下 `id: int`、但不赋值，不会产生一个叫 `id` 的类变量。解释器把「名字 → 类型」记进类的 `__annotations__` 字典：

```python title="类属性注解落在 __annotations__ 字典里"
class RawUser:
    id: int
    name: str

print(RawUser.__annotations__)
# {'id': <class 'int'>, 'name': <class 'str'>}
```

函数也一样：

```python title="函数注解同样落在 __annotations__ 里"
def greet(name: str, age: int = 18) -> str:
    return f"{name} is {age}"

print(greet.__annotations__)
# {'name': <class 'str'>, 'age': <class 'int'>, 'return': <class 'str'>}
```

解释器自己从不查看这个字典。`@dataclass` 和 Pydantic 正是通过读它，拿到字段名和目标类型，**所有在运行时使用注解的框架都从这里开始**。

### 2. 注解什么时候求值

`next: Node | None` 是一个表达式，算出它的值，才得到类型对象。什么时候算，决定了框架读到的是类型还是字符串，也决定了会不会报 `NameError`。

以一个引用自己的类为例：

```python title="Node 的字段类型是它自己"
class Node:
    next: Node | None
```

![同一个类，三种情况下注解在哪一步求值](/img/in-post/python-type-information-distribution-and-consumption-evaluation-time.svg)

**说明**：

- **3.13 及之前**：执行 `class` 语句时就求值。这时 `Node` 还没有建好，名字找不到，直接报错。
- **加上 `from __future__ import annotations`**：不求值，把源码原样存成字符串，之后谁要用，谁自己求值。
- **3.14 起**（PEP 649 / 749）：执行 `class` 时只存下一个求值函数，第一次读 `__annotations__` 才调用它。那时 `Node` 已经建好，所以不加引号也能写。

延后求值影响的是在运行时读注解的代码：

| 场景 | 3.13 及之前 | 3.14 |
|---|---|---|
| 注解里的名字不存在 | 执行 `class` 时抛 `NameError` | `class` 正常，读 `__annotations__` 时才抛 |
| `@dataclass` 的字段类型不存在 | `NameError` | 正常，字段类型是 `ForwardRef('Undefined')` |
| Pydantic 模型引用自己，不加引号 | `NameError` | 正常 |
| 字段类型只在 `TYPE_CHECKING` 下导入 | `NameError`；加 `__future__` 导入后，创建实例时报 `PydanticUserError` | 创建实例时报 `PydanticUserError` |
| 元类 `__new__` 里读 `ns["__annotations__"]` | 有这个键 | 没有，换成了 `__annotate_func__` |

Table: 延后求值对运行时读注解的影响（3.12.16 与 3.14.11 实测，Pydantic 2.14.4）

第四行说明，延后求值**解决不了**「名字根本没有导入」：框架总要读注解，读的时候照样找不到。FastAPI 遇到这种情况还不报错，会把请求体当成查询参数，见[《类型表达与 typing 工具箱》的「代价」一节](/python-type-expression-and-the-typing-toolbox.html#3-代价运行时读注解的库找不到名字)。

> [!NOTE] 3.14 里读注解的新接口
> `annotationlib.get_annotations(cls, format=...)` 可以选择要什么：`FORWARDREF` 把找不到的名字换成 `ForwardRef` 对象，不抛异常；`STRING` 返回源码字符串。`dataclasses` 和 Pydantic 在 3.14 上都用它读注解。`from __future__ import annotations` 在 3.14 里仍然有效，得到的仍是字符串。

### 3. get_type_hints()：把注解读成类型

```python title="get_type_hints() 读取类注解"
from typing import get_type_hints

class User:
    name: str
    age: int
    email: str | None = None

hints = get_type_hints(User)
# {'name': <class 'str'>, 'age': <class 'int'>, 'email': str | None}
```

`get_type_hints()` 返回一个类或函数的类型注解字典。它比直接读 `__annotations__` 更可靠：

| | `__annotations__` | `get_type_hints()` |
|---|---|---|
| 字符串注解 | 原样返回字符串 | 在定义所在的模块和类里查找名字，求值为类型对象 |
| 继承来的字段 | 只有当前类自己的 | 合并整条 MRO 上的注解 |
| `Annotated` 元数据 | 原样保留 | 默认去掉，`include_extras=True` 才保留 |

Table: `__annotations__` 与 `get_type_hints()` 的差别

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：get_type_hints 解析类注解的路径
flowchart TB
    C["get_type_hints(Node)"] --> M["沿 Node.__mro__ 逐个取各类自己的 __annotations__"]
    M --> S{"值是字符串？"}
    S -- "是，如 'Node | None'" --> E["<b>在该类所在的模块里求值</b><br/>名字找不到就抛 NameError"]
    S -- "否，已是类型对象" --> K["原样保留"]
    E & K --> R["<b>合并成一个 dict 返回</b><br/>默认去掉 Annotated 的元数据"]
```

第一行最重要。文件开头写了 `from __future__ import annotations`，注解就都是字符串，要靠它求值：

```python title="from __future__ import annotations 后注解变成字符串"
from __future__ import annotations

class Node:
    value: int
    next: Node | None       # 此时 Node 还没定义完

print(Node.__annotations__)
# {'value': 'int', 'next': 'Node | None'}   ← 是字符串，不是类型

from typing import get_type_hints
print(get_type_hints(Node))
# {'value': <class 'int'>, 'next': __main__.Node | None}   ← 已求值
```

所以框架读注解时，走的是 `get_type_hints()` 或自己的等价实现，而不是裸的 `__annotations__`。Pydantic 用的是自己的实现，暂时找不到的名字可以先放着，等模型用到时再解析。

> [!NOTE] 函数里定义的类
> 类定义在函数内部、又引用自己时，它的名字是局部变量，不在模块里。3.12 上用了 `from __future__ import annotations` 之后，`get_type_hints()` 仍然抛 `NameError`；3.14 上去掉这行导入就能正常求值。

> [!NOTE] 与 Java 对照：反射读到的泛型信息
> Java 的 `Field.getGenericType()` 能读到字段声明里的 `List<String>`，擦除的是对象本身：一个 `ArrayList` 实例不记得自己的 `String`。Python 也类似：`get_type_hints()` 读的是声明处的注解，`list[int]` 能原样拿到；但 `[1, 2]` 这个列表对象本身没有元素类型，`Stack[int]()` 创建出的实例也不会被检查。两边不同的地方在于 Python 的注解可能是字符串或延迟求值的表达式，读的时候要能在原模块里解析出名字。

### 4. 二十行写一个校验器

有了 `get_type_hints()`，就可以自己写一个最小的校验器：按注解取出每个字段，用 `isinstance` 检查。

```python title="读注解、逐个字段检查的最小校验器"
from typing import get_type_hints


def validate(cls, data: dict) -> object:
    hints = get_type_hints(cls)
    instance = cls.__new__(cls)
    for name, expected in hints.items():
        value = data[name]
        if not isinstance(value, expected):
            raise TypeError(f"{name} expects {expected}, got {type(value)}")
        setattr(instance, name, value)
    return instance


class GenerateRequest:
    prompt: str
    max_tokens: int


req = validate(GenerateRequest, {"prompt": "hi", "max_tokens": 16})
print(req.prompt, req.max_tokens)                                # hi 16

validate(GenerateRequest, {"prompt": "hi", "max_tokens": "16"})
# TypeError: max_tokens expects <class 'int'>, got <class 'str'>
```

它遇到 `list[int]` 就不行了：

```python title="isinstance 不支持 list[int]"
class StopConfig:
    stop_ids: list[int]


validate(StopConfig, {"stop_ids": [1]})
# TypeError: isinstance() argument 2 cannot be a parameterized generic
```

`isinstance` 只能检查「是不是列表」，不会去看里面的元素。它还有两个限制：不带 `@runtime_checkable` 的 `Protocol` 不能用，`int | str` 这种写法要 3.10 起才支持。

所以真正的框架不会直接用 `isinstance`，而是把注解拆开：`list[int]` 拆成「外面是 list、里面每个是 int」，再逐层检查。下一节看它们怎么做。

### 5. 框架如何消费注解：代码生成与元类

真实框架读到注解之后做什么？主要有两条技术路线：**装饰器 + 代码生成**（`@dataclass`）和**元类 + 验证树**（Pydantic）。

#### 5.1 dataclass：读注解，生成代码，但不校验

标准库的 `@dataclass` 是一个装饰器。当它包裹一个类时：

1. 读取该类的 `__annotations__` 字典，得到字段名和字段顺序；
2. 在内存中拼接一段形如 `def __init__(self, id, name): self.id = id ...` 的**源码字符串**；
3. 用内置的 `exec()` 把这段字符串编译成真正的函数对象，绑定到类上。

对下面这个类，生成的 `__init__` 相当于右边注释里的样子：

```python title="@dataclass 为 User 生成的 __init__"
from dataclasses import dataclass
import inspect

@dataclass
class User:
    id: int                    # def __init__(self, id: int, name: str) -> None:
    name: str                  #     self.id = id
                               #     self.name = name

print(inspect.signature(User.__init__))    # (self, id: int, name: str) -> None
```

函数体里只有赋值，**没有任何类型检查**，所以 `User(id="not an int", name=123)` 照样成功。注解在这里只是字段清单。这会带来什么问题，见[《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)。

> [!NOTE] dataclass 只认几个特殊的注解
> 写 `id: "随便什么字符串"`，它也照样生成 `__init__`。例外有三个：`ClassVar` 不算字段；`InitVar` 只进 `__init__`，不存成属性；`KW_ONLY` 之后的字段变成仅限关键字参数。拼字符串再 `exec` 是 CPython 标准库的实现方式，不是语言规定。

#### 5.2 Pydantic：类创建时构建验证树

Pydantic 用的是**元类**：继承 `BaseModel` 的类，由 Pydantic 自己的元类创建。所以在 `class` 语句执行时，它就有机会读注解：

1. **类创建期的拦截与组装**：元类拦截类的创建过程，读出每个字段的注解，检查是否附带 `EmailStr`、`Field()`、`Annotated[...]` 等高级定义；
2. **构建验证树**：为该模型构建一套验证树结构。v2 为了性能，把这部分核心校验逻辑编译后交给 Rust 编写的引擎 `pydantic-core` 驱动；
3. **挂上验证器**：编译好的验证器存为类属性 `__pydantic_validator__`。`BaseModel.__init__` 是所有模型共用的一个方法，不为每个类另外生成；调用 `User(id="123")` 时它把入参交给这个验证器——先转换（`"123"` → `123`），再检查范围、正则等约束，通过后写入实例；失败则收集**所有**错误，一次抛出结构化的 `ValidationError`。

对 `id: int`、`name: str` 两个字段的 `User`，这棵树和一次校验是这样的：

![User 的注解变成验证树，再用来校验一次输入](/img/in-post/python-type-information-distribution-and-consumption-validator-tree.svg)

树在类定义时建好，只建一次；实例化时，每个字段的值经过自己那个节点。遇到 `list[int]`，节点下面再挂一个 `int` 子节点，这就是上一节的二十行代码做不到的部分。

把两条路线按"类定义时"和"实例化时"两个时刻对齐，差别就在第二行：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 290}}}%%
%% 图：@dataclass 与 Pydantic 在类定义时与实例化时各做了什么
flowchart LR
    subgraph DC["@dataclass"]
        direction TB
        D1["<b>类定义时（一次）</b><br/>• 装饰器读 __annotations__<br/>• 拼出 __init__ 源码，exec 成函数"]
        D2["<b>实例化时（每次）</b><br/>• User(id='x', name=1)<br/>• 生成的 __init__ 只做 self.id = id<br/>• 不看类型，照样构造成功"]
        D1 --> D2
    end
    subgraph PD["Pydantic BaseModel"]
        direction TB
        P1["<b>类定义时（一次）</b><br/>• 元类 ModelMetaclass 拦截类的创建<br/>• 解析每个字段的注解<br/>• 构建 core schema，编译成验证器"]
        P2["<b>实例化时（每次）</b><br/>• User(id='123', name='a')<br/>• 先转换 '123' → 123，再校验<br/>• 失败则收集全部错误再抛出"]
        P1 --> P2
    end
    DC ~~~ PD
```

```python title="Pydantic BaseModel：类定义时构建验证树"
from pydantic import BaseModel

class User(BaseModel):
    id: int
    name: str

# 类定义完成的那一刻，验证器就已经生成好了
print(type(User).__name__)                         # ModelMetaclass
print(User.__pydantic_core_schema__ is not None)   # True
```

`User` 这个类由 `ModelMetaclass` 创建，所以 `type(User)` 不是 `type`。元类怎么写、它在 `class` 语句的哪一步执行，见[《动态机制（上）》的「类创建时的钩子」一章](/python-dynamic-mechanisms-reflection-and-class-creation.html#三类创建时的钩子)。

> [!NOTE] 为什么 v2 比 v1 快
> v1 也在类创建时准备好各字段的校验器，但用 Python 执行。v2 把整套校验编成一个 core schema，交给 Rust 写的 `pydantic-core` 执行，官方给出的提速在 4–50 倍之间。

#### 5.3 两条路线的对比

| | `@dataclass` | Pydantic `BaseModel` |
|---|---|---|
| 介入方式 | 装饰器，类创建**之后** | 元类，类创建**过程中** |
| 读注解的手段 | `__annotations__` | 自己的实现，相当于 `get_type_hints()`，能处理前向引用 |
| 拿注解干什么 | 只取字段名和顺序，生成 `__init__` | 解析类型语义，构建验证树 |
| 注解内容是否被理解 | **否**，只当占位符 | **是**，驱动转换与校验 |
| 运行时校验 | 无 | 有（Rust 实现的 `pydantic-core`） |
| 实现技术 | `exec()` 动态代码生成 | 元类 + Rust 扩展 |

Table: @dataclass 与 Pydantic BaseModel 消费注解的两条路线

> [!NOTE] 与 Java 对照：Lombok 与 Bean Validation
> `@dataclass` 的作用接近 Lombok：根据字段声明补出构造器等方法，不校验值。Pydantic 的位置接近 Hibernate Validator，按声明的约束在运行时校验，但它还会做类型转换和 JSON Schema 生成，不是一一对应。时机也不同：Lombok 在编译期改 AST，`@dataclass` 在 `class` 语句执行完后、运行时生成方法。

### 6. beartype 与其他运行时检查工具

#### 6.1 beartype：每次调用时检查参数

不需要 Pydantic 的数据建模，只想在运行时检查函数参数的类型，[beartype](https://github.com/beartype/beartype) 是一个轻量级选择：

```python title="beartype 装饰器做函数参数的运行时检查"
from beartype import beartype

@beartype
def add(a: int, b: int) -> int:
    return a + b

add(1, 2)       # OK
add(1, "2")
# beartype.roar.BeartypeCallHintParamViolation: Function __main__.add()
# parameter b='2' violates type hint <class 'int'>, as str '2' not instance of int.
```

它检查容器时**不会看每一个元素**，每次只随机抽查一个，所以列表再长，花的时间也一样。代价是坏数据不一定当场发现。给一个声明为 `list[int]` 的参数传 9 个整数加 1 个字符串，连续调用 1000 次，实测有 104 次报错，和 1/10 的抽中概率相符。

| 特性 | beartype | Pydantic | 纯 isinstance |
|---|---|---|---|
| 使用方式 | `@beartype` 装饰器 | 继承 `BaseModel` | 手动写 `if isinstance` |
| 校验时机 | 函数调用时 | 对象实例化时 | 你调用时 |
| 支持泛型 | 支持（`list[int]`） | 支持 | 不支持 |
| 容器里的元素 | 每次抽查一个 | 全部检查 | 不检查 |
| 数据转换 | 不做 | 自动转换 | 不做 |
| 适用场景 | 防御式编程、调试期 | API 边界、数据建模 | 简单分支判断 |

Table: beartype、Pydantic 与纯 isinstance 的对比

#### 6.2 typeguard：可以设成检查全部元素

[typeguard](https://github.com/agronholm/typeguard) 的用法类似，装饰器叫 `@typechecked`。它默认只看容器的**第一个**元素：给 `list[str]` 传 `["a", 1, 2]` 不报错。改一个配置，就会全部检查：

```python title="typeguard 检查容器的全部元素"
import typeguard
from typeguard import CollectionCheckStrategy, typechecked

typeguard.config.collection_check_strategy = CollectionCheckStrategy.ALL_ITEMS

@typechecked
def count(names: list[str]) -> int:
    return len(names)

count(["a", 1, 2])
# TypeCheckError: item 1 of argument "names" (list) is not an instance of str
```

全部检查的开销随元素个数增加，适合在测试里打开。

### 7. 静态与运行时的协作边界

两种检查互相替代不了，各管一段：

| | 静态检查（mypy / pyright） | 运行时检查（Pydantic / beartype） |
|---|---|---|
| 覆盖范围 | 你写的代码 + 有类型信息的库 | 实际运行到的数据 |
| 检查时机 | 开发时、CI | 运行时 |
| 性能开销 | 零（不影响运行） | 有 |
| 能做到 | 推断、收窄、穷尽检查 | 检查具体的值：范围、格式、正则 |
| 做不到 | 检查外部输入的值 | 检查没有运行到的代码 |

Table: 静态检查与运行时检查的分工

所以常见的安排是：**入口处做一次运行时校验，内部靠静态检查**。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：信任边界：入口运行时校验，内部依靠静态检查
flowchart TB
    IN["<b>HTTP 请求体 JSON</b><br/>{'prompt': 'hi', 'max_tokens': '16'}"] --> V["<b>入口：FastAPI 调用 Pydantic</b><br/>• '16' 转成 16<br/>• 请求校验失败默认返回 422"]
    V --> OBJ["校验通过的 CompletionRequest 对象"]
    OBJ --> CORE["<b>内部：engine.generate(...)</b><br/>• 避免重复解析<br/>• mypy / pyright 在开发时检查调用"]
```

这样安排之后，内部各层用什么类型、真实的推理引擎怎么分，见[《数据契约设计》的「选型」一章](/python-data-contract-design-dataclass-pydantic-and-settings.html#七选型边界校验一次内部自由传递)。

> [!NOTE] beartype 放在哪些函数上合适
> 它每次调用多花微秒级的时间（i7-4770HQ 上约 1.5 微秒）。一次模型 `forward` 是毫秒级，加上去影响不大；每个 token、每个元素都要调用一次的小函数，就不要加。

## 五、本文小结

[《类型表达与 typing 工具箱》](/python-type-expression-and-the-typing-toolbox.html)里写下的注解，经过本篇的三段才起作用：**分发**——inline 注解随源码走，C 扩展与无注解的库靠 `.pyi` 存根，`py.typed` 告诉检查器"这个包的注解可信"，typeshed 与 `types-*` 补第三方的缺口；**静态消费**——mypy / pyright 在开发时做推理、收窄与兼容性检查，运行时生成的方法靠 `dataclass_transform` 或插件告诉它们，运行时的真实数据则看不到；**动态消费**——`__annotations__` / `get_type_hints()` 是原生入口，3.14 起注解到第一次读取时才求值，`@dataclass` 读注解生成代码（把注解当字段清单，不理解语义），Pydantic 用元类在类创建时读注解并编成校验器（理解语义），beartype 在调用时按注解检查，容器每次只抽查一个元素。

两侧的分工是：**静态检查管"写得对不对"，运行时校验管"来的数据对不对"**——前者零运行时开销但看不见外部输入，后者看得见外部输入但每次都要付钱。所以边界上用运行时校验、内部靠静态检查，这就是[《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)数据契约设计的出发点。

## 六、自测

1. Python 的类型注解在运行时默认做什么？谁在消费它？

   <details markdown="1"><summary>答案</summary>

   什么都不做——解释器只把注解存进 `__annotations__`，不检查、不转换。消费者是人（文档）、静态检查器（mypy / pyright）、以及运行时库（Pydantic、dataclasses、FastAPI）主动读取注解。

   </details>

2. 一个纯 Python 包写满了注解，为什么用户的 mypy 仍把它当成无类型（`Any`）？怎么修？

   <details markdown="1"><summary>答案</summary>

   PEP 561 要求包里放一个空的 `py.typed` 标记文件，检查器才会读取它的 inline 注解；没有这个文件，mypy 把整个包视作无类型来源，所有导入都是 `Any`。修法是在包目录加 `py.typed`，并确认它进了 wheel（setuptools 69.0.0 起默认会打包）；C 扩展或不想暴露源码的部分则提供 `.pyi` 存根。

   </details>

3. 环境里同时装了 requests 2.34.2（自带 `py.typed`）和 `types-requests`，mypy 用哪一份类型信息？想临时修正其中一个签名，存根应该放在哪里？

   <details markdown="1"><summary>答案</summary>

   用 `types-requests` 装进来的 `requests-stubs/`：独立存根包排在第 3 级，先于第 4 级带 `py.typed` 的已安装包，命中即停，所以读到的是旧存根，应该卸掉它。想临时修正签名，把修改过的 `.pyi` 放进 `MYPYPATH` / `mypy_path` 指向的目录——那是第 1 级，比所有已安装的包都先被查。

   </details>

4. 想让 `myproject.api` 严格、其他模块照旧，在 `[[tool.mypy.overrides]]` 里写 `module = "myproject.api.*"` 和 `strict = true`，结果会怎样？

   <details markdown="1"><summary>答案</summary>

   整个项目都变严格。`strict` 是全局开关，不能按模块设置。要写具体的选项，例如 `disallow_untyped_defs = true`。

   </details>

5. 一个 Pydantic 模型的字段类型只在 `if TYPE_CHECKING:` 下导入。Python 3.14 的注解延后求值，这个模型能用吗？

   <details markdown="1"><summary>答案</summary>

   不能。定义类时不报错，创建实例时报 `PydanticUserError`，提示模型没有定义完整。延后求值只是把查找名字推迟到读取注解时，而 Pydantic 一定会读；这个名字在运行时始终没有导入，推迟也找不到。

   </details>

[^q0]: 三个环节：（1）**写下**——注解存进 `__annotations__`：3.13 及之前在执行 `class` / `def` 时求值，3.14 起到第一次读取时才求值，用了 `from __future__ import annotations` 则保存成字符串；（2）**静态检查器**（mypy / pyright）在不运行代码的情况下读源码或 `.pyi` 存根，把 `Tensor | None` 当作类型做流敏感的窄化检查，能发现调用处传了错的类型、忘了判 `None`，但对运行时才知道的形状、设备、动态构造的属性无能为力，运行时生成的 `__init__` 要靠 `dataclass_transform` 或插件告诉它；（3）**运行时框架**（Pydantic、dataclass、FastAPI、`torch.jit.script`）通过 `typing.get_type_hints` / `inspect` 读到同一份注解对象，用它生成校验器、序列化器或签名，能在运行时拒绝坏数据、做转换，但不做全程序推断。两边读的是同一份信息，但一个在开发期做推理检查、一个在运行期处理真实数据，谁都替代不了谁（[第二章](#二类型载体与分发存根typeshed-与-pytyped)、[第三章](#三类型信息消费层上静态分析与推理)、[第四章](#四类型信息消费层下动态消费运行时如何读取类型注解)）。
