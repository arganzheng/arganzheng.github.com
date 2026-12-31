---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（14）：动态机制（下）——用动态机制搭插件系统"
subtitle: "Python Dynamic Mechanisms (II): Building a Plugin System"
date: 2026-01-29 12:00:00
tags: [Python]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0 发布于本文日期之后。

[《动态机制（上）——反射与类的创建》](/python-dynamic-mechanisms-reflection-and-class-creation.html)讲了两种能力：`inspect.signature` 能读出一个函数要什么参数，类装饰器这样的钩子能在类定义的那一刻把它登记进表里。那里登记的都是自己仓库里的类。本篇接着讲：要接入的代码来自别人，可能没装，也可能写错，这张表该怎么建、怎么管。

推理服务最初只支持 PyTorch 后端，后来加了 TensorRT，于是文件开头多了一行 `import tensorrt`。发布到一台只有 CPU 的机器上，服务起不来了：那台机器没有装 TensorRT，也根本用不到它。

又过了一阵，另一个团队想接入自己的 NPU 后端。他们不想改你的仓库，只想装一个包就能用。装上之后，启动正常，第一个请求却报错：他们把 `infer` 拼成了 `inferr`。

> **不改核心代码，怎么接入一个新后端？[^q0] 接入的代码坏了，怎么不拖垮整个服务？[^q1]**

## 一、总览

插件系统的核心是一张从**名字**到**实现**的表。配置里写 `torch`，系统从表里找到 `TorchBackend`。围绕这张表，要回答六个问题，本文按启动时的顺序一个一个讲：表里存什么、谁来填、填进来的能不能用、坏了怎么办、升级了怎么办、谁有权往里填。

全文用同一个例子：三个后端，`torch` 是好的，`tensorrt` 在这台机器上没有安装，`npu` 的方法名拼错了。最后一章把前面的代码合成一个能直接运行的程序，再和 vLLM 的做法对照。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一张表开始，依次解决谁来填、能不能用、坏了怎么办、怎么升级、谁可信
flowchart TB
    subgraph A["把后端接进来（第二、三章）"]
        direction TB
        C2["<b>注册表（第二章）</b><br/>• 用一张表代替 if / elif<br/>• 重名怎么办<br/>• 存类还是存字符串"]
        C3["<b>发现（第三章）</b><br/>• 显式列出<br/>• 包扫描<br/>• 入口点"]
        C2 -->|"表有了，谁来填"| C3
    end
    subgraph B["保证它能用（第四、五章）"]
        direction TB
        C4["<b>契约（第四章）</b><br/>• 检查方法和参数<br/>• 声明要与行为一致"]
        C5["<b>加载失败（第五章）</b><br/>• 必需与可选<br/>• 降级要看得见"]
        C4 -->|"检查没有通过怎么办"| C5
    end
    subgraph D["长期运行（第六、七章）"]
        direction TB
        C6["<b>版本与热更新（第六章）</b><br/>• 三种版本<br/>• reload 为什么不够<br/>• 新旧实例怎样切换"]
        C7["<b>信任边界（第七章）</b><br/>• 谁能决定加载什么"]
        C6 -->|"加载的是别人的代码"| C7
    end
    C8["<b>完整例子与 vLLM 对照（第八章）</b>"]
    C3 -->|"找到了，不等于能用"| C4
    C5 -->|"插件自己会升级"| C6
    C7 -->|"合起来跑一遍"| C8
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef b fill:#fff3e0,stroke:#ef6c00,color:#222
    classDef d fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef e fill:#fdecea,stroke:#c62828,color:#222
    class C2,C3 a
    class C4,C5 b
    class C6,C7 d
    class C8 e
```

**说明**：

- **注册表**：一个字典，核心代码只认名字（[第二章](#二注册表用一张表代替-ifelif)）。
- **发现**：决定由谁把实现填进表里，外部团队要用入口点（[第三章](#三发现谁来把实现填进表里)）。
- **契约**：启动时就查出方法缺失、参数不对（[第四章](#四契约启动时就查出不能用的)）。
- **加载失败**：先说清哪些后端缺了也能运行（[第五章](#五加载失败怎么办)）。
- **版本与热更新**：接口会变，运行中的实例也要能换掉（[第六章](#六版本与热更新)）。
- **信任边界**：导入插件就是执行别人的代码（[第七章](#七信任边界谁能决定加载什么)）。

### 1. 本文的章节安排

| 章 | 主题 | 小节 |
|---|---|---|
| 二 | 注册表：用一张表代替 if/elif | 1 if/elif 的问题<br/>2 换成一张表<br/>3 重名时报错还是覆盖<br/>4 存类还是存字符串 |
| 三 | 发现：谁来把实现填进表里 | 1 显式列出<br/>2 包扫描<br/>3 入口点<br/>4 三种方式怎么选 |
| 四 | 契约：启动时就查出不能用的 | 1 要约定什么<br/>2 检查方法和参数<br/>3 能力声明要与行为一致 |
| 五 | 加载失败怎么办 | 1 必需与可选<br/>2 降级要看得见 |
| 六 | 版本与热更新 | 1 三种版本<br/>2 reload 为什么不够<br/>3 新旧实例怎样切换 |
| 七 | 信任边界：谁能决定加载什么 | |
| 八 | 完整例子与 vLLM 对照 | 1 完整的程序<br/>2 vLLM 怎样接入外部模型<br/>3 取舍不同的地方 |
| 九 | 本文小结 | |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、注册表：用一张表代替 if/elif

本文以 **Python 3.12** 为准，输出都在 CPython 3.12 上得到；vLLM 以 v0.35.0 源码为准。

### 1. if/elif 的问题

```python title="最初的写法"
import tensorrt                               # 没装 TensorRT 的机器，到这里就失败了
import torch


def create_backend(name: str, model_path: str):
    if name == "torch":
        return TorchBackend(model_path)
    elif name == "tensorrt":
        return TensorRTBackend(model_path)
    raise ValueError(f"不支持的后端：{name}")
```

只有两种时完全没问题。麻烦在后面：

- **每加一种都要改这个文件**，外部团队没法自己加；
- **所有后端的依赖都被拉进来**，缺一个就全都起不来。开头的事故就是这样来的。

### 2. 换成一张表

```python title="核心代码只认名字"
BACKENDS: dict[str, type] = {}


def register(name: str, cls: type) -> None:
    if name in BACKENDS:
        raise ValueError(f"后端 {name!r} 已由 {BACKENDS[name].__module__} 注册")
    BACKENDS[name] = cls


def create_backend(name: str, model_path: str):
    if name not in BACKENDS:
        raise LookupError(f"没有后端 {name!r}，可用的有：{sorted(BACKENDS)}")
    return BACKENDS[name](model_path)
```

`create_backend` 从此不用再改。找不到时列出可用的名字，拼写错误一眼就能看出来，这比裸的 `KeyError` 省很多时间。

登记动作怎么触发，有显式调用、类装饰器、`__init_subclass__` 等几种写法，取舍见[《动态机制（上）》的「四种注册写法怎么选」一章](/python-dynamic-mechanisms-reflection-and-class-creation.html#四四种注册写法怎么选)。

### 3. 重名时报错还是覆盖

两个插件都叫 `torch` 时，普通字典会让后登记的悄悄覆盖先登记的，结果取决于谁先被导入，很难查。所以默认应该**报错，并写出两边各来自哪里**。

也有理由选择覆盖：允许用户用自己的版本替换内置实现。这时至少要留一条日志。两种都可以，不能接受的是无声无息地覆盖。

### 4. 存类还是存字符串

表里存类，就得先把类所在的模块导入进来，也就回到了「缺一个依赖，全都起不来」。换成存一个字符串，用到时再导入：

```python title="先存「模块:类」，用到时再导入"
import importlib

SPECS = {
    "torch": "backends.torch_backend:TorchBackend",
    "tensorrt": "backends.tensorrt_backend:TensorRTBackend",
}


def load_object(path: str):
    module_name, _, attr = path.partition(":")
    module = importlib.import_module(module_name)     # 这一步才真正导入
    return getattr(module, attr)


TorchBackend = load_object(SPECS["torch"])            # 不会碰到 tensorrt
```

| | 存类 | 存字符串 |
|---|---|---|
| 什么时候导入 | 登记之前 | 用到时 |
| 缺依赖时 | 登记就失败 | 不用它就没事 |
| 拼写错误什么时候发现 | 立刻 | 导入时，所以最好在启动时就导入检查一遍 |
| IDE 能跳转、能改名 | 能 | 不能 |

Table: 注册表里存类与存字符串的取舍

推理引擎大多选择存字符串，除了依赖，还因为导入模型代码可能会初始化 CUDA，而这件事不该在主进程里发生（第八章会看到 vLLM 的例子）。

## 三、发现：谁来把实现填进表里

写好了插件，总要有人告诉系统「它在这里」。有三种方式，区别在于**由谁来列这份名单**。

### 1. 显式列出

核心代码里写一份名单，就是上一节的 `SPECS`。名单里有什么、按什么顺序，一眼就能看到，出错时也容易定位。每加一个都要改它，所以只适合自己维护的实现。

### 2. 包扫描

把插件都放进一个目录，让程序自己去找：

```python title="导入一个包下的所有模块"
import importlib
import pkgutil

import backends                               # 存放插件的包


def import_all() -> None:
    for info in pkgutil.iter_modules(backends.__path__):
        importlib.import_module(f"backends.{info.name}")
```

插件模块被导入时，里面的 `@register(...)` 装饰器就会执行，完成登记。

- 好处：加一个文件就行，不用改名单。
- 代价：目录里的每个文件都会被导入，任何一个出错都要单独处理。
- `iter_modules` 按**文件名排序**。插件之间如果有先后依赖，改个文件名就可能出问题，所以不要让插件依赖导入顺序。

### 3. 入口点

外部团队的包和你的代码互不相识，前两种都用不上。**入口点（entry point）** 解决的就是这个问题：插件包在自己的 `pyproject.toml` 里写明「我给 `my_ai.backends` 这个组提供了一个 `npu`」：

```toml title="插件包的 pyproject.toml"
[project.entry-points."my_ai.backends"]
npu = "npu_plugin.backend:NpuBackend"
```

安装这个包时，这几行会写进安装目录的一个文本文件。你的程序按组名去读：

```python title="读出所有已安装的后端插件"
from importlib.metadata import entry_points

for ep in entry_points(group="my_ai.backends"):
    print(ep.name, ep.value)                  # npu npu_plugin.backend:NpuBackend
    cls = ep.load()                           # 到这一步才导入
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 470}}}%%
%% 图：入口点怎样把两个互不相识的包连起来
flowchart TB
    A["<b>插件包 pyproject.toml</b><br/>npu = #quot;npu_plugin.backend:NpuBackend#quot;"] -- "pip install 插件包" --> B["<b>site-packages 里的 entry_points.txt</b><br/>• 组名、名字、模块和类<br/>• 只是一个文本文件"]
    B -- "entry_points(group=…) 只读文本，不导入" --> C["<b>EntryPoint 对象</b><br/>• name = npu<br/>• value = npu_plugin.backend:NpuBackend"]
    C -- "load()" --> D["<b>导入模块，取出 NpuBackend</b><br/>插件的代码到这时才第一次执行"]
```

两边约定的只有组名 `my_ai.backends`。你的代码从头到尾没有出现过 `npu_plugin`。

`ep.value` 正好就是「模块:类」格式的字符串，所以可以和上一章的 `SPECS` 放进同一张表。

> [!NOTE] 与 Java 对照：对应 ServiceLoader
> Java 在 `META-INF/services` 里登记接口的实现，`ServiceLoader` 扫描 classpath 找到它们，思路相同。区别是 `ServiceLoader` 保证实现了那个接口，Python 的 `load()` 返回什么都不检查，要自己验证（下一章）。

### 4. 三种方式怎么选

| | 显式列出 | 包扫描 | 入口点 |
|---|---|---|---|
| 谁能加插件 | 能改核心仓库的人 | 能改核心仓库的人 | 任何人，装一个包就行 |
| 加一个要做什么 | 改名单 | 放一个文件 | 发布并安装一个包 |
| 出错时好不好定位 | 最好 | 一般 | 较难，代码在别的仓库 |
| 适合 | 内置的几种实现 | 自己仓库里的大量小插件 | 对外开放的扩展点 |

Table: 三种发现方式的取舍

常见的组合是：内置实现用显式名单，外部扩展用入口点。

## 四、契约：启动时就查出不能用的

### 1. 要约定什么

核心代码要调用插件，双方就得说好有哪些方法、怎么传参。用 `Protocol` 写下来，插件不需要继承任何东西（见[《类型表达与 typing 工具箱》](/python-type-expression-and-the-typing-toolbox.html)）：

```python title="后端要满足的约定"
from typing import Protocol


class Backend(Protocol):
    api_version: int                          # 按哪一版约定写的

    async def start(self) -> None: ...        # 加载模型、申请显存
    async def infer(self, request: dict) -> dict: ...
    async def stop(self) -> None: ...         # 释放资源
```

类型检查器会用它检查你自己仓库里的代码。但外部插件是运行时才加载的，它的作者有没有跑过类型检查，你不知道，所以加载时还要再查一遍。

### 2. 检查方法和参数

```python title="加载后检查这个类能不能用"
import inspect

API_VERSION = 2


def check(cls: type) -> None:
    if getattr(cls, "api_version", None) != API_VERSION:            # ①
        raise TypeError(f"api_version 应为 {API_VERSION}")
    for name, args in {"start": (), "infer": ({},), "stop": ()}.items():
        method = getattr(cls, name, None)
        if not inspect.iscoroutinefunction(method):                 # ②
            raise TypeError(f"缺少 async 方法 {name}()")
        inspect.signature(method).bind(None, *args)                 # ③
```

- ① 没有声明版本，按不通过处理。给它一个默认值，忘了写的插件就会被当成兼容。
- ② 方法不存在、写成了普通函数，都在这里被查出来。开头的 `inferr` 就是这样发现的。
- ③ `bind` 只检查「这样传参行不行」，不会真的调用。`None` 占住 `self` 的位置。

**它能查到的只有形状**：名字对、参数对、是异步的。返回的内容对不对、真正推理会不会出错，要靠启动后的一次试运行，以及插件自己的测试。

下面是一个插件从名字到能接请求，要经过的几步，以及每一步读的是哪一部分：

![插件的每一部分在哪一步被读到](/img/in-post/python-dynamic-mechanisms-building-a-plugin-system-plugin-fields.svg)

### 3. 能力声明要与行为一致

后端的能力不一样，例如有的支持流式返回。让插件用一个字段声明出来，调度时直接读，不要到处用 `hasattr` 猜：

```python title="声明能力，并在启动时核对"
class TorchBackend:
    api_version = 2
    supports_streaming = True

    async def stream(self, request: dict):
        for token in ("你", "好"):
            yield token                       # 有 yield，这是异步生成器


def check_capabilities(cls: type) -> None:
    if getattr(cls, "supports_streaming", False):
        if not inspect.isasyncgenfunction(getattr(cls, "stream", None)):
            raise TypeError("声明了 supports_streaming，但 stream() 不是异步生成器")
```

声明和实现写在两个地方，时间长了容易不一致，所以要在启动时核对一次。

> [!WARNING] 异步生成器不是协程函数
> `async def` 里有 `yield`，`inspect.iscoroutinefunction` 就返回 `False`，`inspect.isasyncgenfunction` 才返回 `True`。用前者检查流式方法，会把正确的实现拒之门外。

## 五、加载失败怎么办

### 1. 必需与可选

插件加载失败很平常：依赖没装、驱动版本不对、代码有错。要紧的是事先说清楚：**缺了它，服务还能不能运行？**

- **必需的**：失败就拒绝启动。带着残缺的状态接流量，比起不来更糟。
- **可选的**：记下来，继续启动。开头的 CPU 机器缺 TensorRT，就该是这种。

```python title="按必需与可选分别处理"
from dataclasses import dataclass


@dataclass(frozen=True)
class Spec:
    path: str                                 # "模块:类"
    required: bool = False


def load_all(specs: dict[str, Spec]) -> tuple[dict[str, type], dict[str, str]]:
    usable, failed = {}, {}
    for name, spec in specs.items():
        try:
            cls = load_object(spec.path)      # 导入
            check(cls)                        # 检查契约
        except Exception as exc:              # ① 不只是 ImportError
            if spec.required:
                raise RuntimeError(f"必需的后端 {name} 加载失败") from exc    # ②
            logger.warning("后端 %s 不可用：%r", name, exc)
            failed[name] = repr(exc)
        else:
            usable[name] = cls                # ③ 通过检查才进这张表
    return usable, failed
```

- ① 驱动不匹配可能抛 `RuntimeError` 或 `OSError`，插件自己的 bug 什么都可能抛。对可选插件，都算作「不可用」。
- ② `from exc` 写明失败的直接原因，日志里就能看到到底是缺包还是驱动不对。
- ③ 「登记过的」和「能用的」是两张表。请求只能从 `usable` 里选。

三个后端依次处理时，两张表是这样填起来的：

![加载三个后端时两张表的变化](/img/in-post/python-dynamic-mechanisms-building-a-plugin-system-load-steps.svg)

> [!WARNING] 这里只隔离了加载时的错误
> 插件在处理请求时卡住、占满内存，`try/except` 都管不了。前者要靠超时，后者要把插件放进单独的进程。

### 2. 降级要看得见

可选插件失败后服务照常启动，这时最怕没有人知道：某个副本悄悄少了一个后端，请求打过去才报错。所以要做三件事：

1. **启动时打印一份清单**，写明每个后端可不可用、不可用的原因；
2. **提供一个查询接口**，线上能直接问某个副本装了什么；
3. **上报一个指标**，不可用的数量变化时告警。

```python title="查询接口返回的清单"
@app.get("/admin/backends")
async def backends() -> dict:
    return {
        "usable": {n: f"{c.__module__}:{c.__qualname__}" for n, c in usable.items()},
        "failed": failed,
    }
```

```json title="这台 CPU 机器上的返回"
{
  "usable": {"torch": "backends.torch_backend:TorchBackend"},
  "failed": {
    "tensorrt": "ModuleNotFoundError(\"No module named 'tensorrt'\")",
    "npu": "TypeError('缺少 async 方法 infer()')"
  }
}
```

## 六、版本与热更新

### 1. 三种版本

假设核心新增了一个方法 `health_check()`，并且要求每个后端都实现，原来的插件就全都不能用了。要分清三个版本号，才知道升级谁会影响谁：

| 版本 | 例子 | 什么时候变 | 影响 |
|---|---|---|---|
| 核心版本 | 3.1 | 每次发布 | 不改约定，插件就不受影响 |
| 插件版本 | 1.4.0 | 插件每次发布 | 不改约定，核心就不受影响 |
| **约定的版本**（`api_version`） | 2 | 只在 `Backend` 协议不兼容地改变时 | 两边必须对得上 |

Table: 插件系统里的三种版本

检查时只看第三个。核心从 3.1 升到 3.2、插件从 1.4 升到 1.5，只要 `api_version` 都是 2，就能一起用。

新增方法不一定要升版本。把它做成可选的能力，插件没有就跳过，旧插件仍然能用：

```python title="可选能力：没有就用默认行为"
health_check = getattr(backend, "health_check", None)
healthy = await health_check() if health_check else True
```

### 2. reload 为什么不够

想不停机换上新代码，第一个想到的常是 `importlib.reload()`。它只是把模块的代码**重新执行一遍**，创建出一个新的类，别处已经拿着的旧类并不会跟着变：

```python title="reload 之后，谁还是旧的"
import torch_backend
from torch_backend import TorchBackend

registry = {"torch": TorchBackend}
old = TorchBackend()

# …… 这时把 torch_backend.py 里的实现从 v1 改成 v2 ……
importlib.reload(torch_backend)

print("模块里的类：", torch_backend.TorchBackend().infer())
print("注册表里的类：", registry["torch"]().infer())
print("已有的实例：", old.infer())
print("isinstance：", isinstance(old, torch_backend.TorchBackend))
```

```text title="只有通过模块访问才拿到新的"
模块里的类： v2 新
注册表里的类： v1
已有的实例： v1
isinstance： False
```

最后一行最容易出问题：旧实例的类和新类同名，却是两个不同的对象，所有 `isinstance` 判断都会失效。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：reload 之后谁指向新类、谁还指向旧类
flowchart TB
    M["<b>reload(torch_backend)</b><br/>重新执行模块代码"] --> NEW["<b>新的 TorchBackend 类</b><br/>• 只有 torch_backend.TorchBackend 指向它"]
    subgraph KEEP["不会自动更新的引用"]
        direction TB
        INST["已经创建的实例 old"] ~~~ OTHER["from torch_backend import<br/>TorchBackend 得到的名字"] ~~~ REG["registry['torch']"]
    end
    KEEP --> OLD["<b>旧的 TorchBackend 类</b>"]
```

显存、后台线程、网络连接，`reload` 更是完全不管。所以线上最可靠的更新方式是**发布新的进程**：启动新副本，通过检查后切流量，再停掉旧副本。

### 3. 新旧实例怎样切换

有时必须在一个进程里换掉实例，例如切换模型权重。做法是把「当前用哪个」收在一个地方，并数清楚旧实例上还有几个请求：

```python title="Slot：换实例时不打断正在处理的请求"
class Slot:
    def __init__(self, backend) -> None:
        self.current = backend                # 带 active 计数和 idle 事件（一开始就是空闲）

    async def infer(self, *args):
        backend = self.current                # ① 开头取一次，之后一直用它
        backend.active += 1
        backend.idle.clear()
        try:
            return await backend.infer(*args)
        finally:
            backend.active -= 1
            if backend.active == 0:
                backend.idle.set()

    async def swap(self, new) -> None:
        await new.start()                     # ② 先启动新的，失败就不切换
        old, self.current = self.current, new # ③ 新请求从这里开始用新的
        await old.idle.wait()                 # ④ 等旧实例上的请求处理完
        await old.stop()                      # ⑤ 再释放
```

![请求 A 用旧实例跑完，请求 B 用新实例](/img/in-post/python-dynamic-mechanisms-building-a-plugin-system-swap.svg)

- 请求 A 在切换前开始，一直用 v1；请求 B 在切换后开始，用 v2。
- ④ 之前新旧两个实例同时占着显存。放不下两份时，只能先停旧的再启动新的，中间会有一段时间不能服务。
- 计数和切换都在同一个事件循环里，中间没有 `await`，所以不需要加锁。

## 七、信任边界：谁能决定加载什么

**导入一个模块，就是执行它的代码。** 所以「谁能决定导入哪个模块」等于「谁能在你的服务里执行代码」。按来源分开看：

| 来源 | 能决定什么 | 要做什么 |
|---|---|---|
| 用户的请求 | 从 `usable` 里选一个名字 | 查表，查不到就报错；不要用它拼模块名、属性名 |
| 配置文件 | 启用哪些插件、传什么参数 | 只有运维能改；可以加一份允许名单 |
| 已安装的包 | 自己登记入口点 | 装之前审查；锁定版本和哈希 |

Table: 不同来源能决定的事情

最危险的写法是让请求里的字符串直接到达 `import_module`、`getattr` 或 `eval`：

```python title="反例：请求决定导入什么"
path = request.json()["backend"]              # "os:system"
load_object(path)                             # 拿到了 os.system
```

入口点要特别留意：**环境里任何一个包都可以往你的组里登记**，包括间接依赖带进来的。所以生产环境最好有一份允许名单，只加载明确写出来的：

```python title="只加载允许名单里的插件"
ALLOWED = {"npu"}                             # 来自配置文件

plugins = [ep for ep in entry_points(group="my_ai.backends") if ep.name in ALLOWED]
```

第四章的检查不能代替这一步：检查之前必须先导入，而恶意代码在导入时就已经执行了。真的要运行不可信的插件，只能放进单独的进程或容器，限制它能访问的文件、网络和凭据。

## 八、完整例子与 vLLM 对照

### 1. 完整的程序

把前面几章合起来。目录里有三个后端：

```text title="目录结构"
plugins.py
backends/
├── __init__.py
├── torch_backend.py       正常
├── tensorrt_backend.py    第一行 import tensorrt，这台机器没有安装
└── npu_backend.py         infer 拼成了 inferr
```

```python title="backends/torch_backend.py"
class TorchBackend:
    api_version = 2

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path

    async def start(self) -> None:
        print("torch：加载", self.model_path)

    async def infer(self, request: dict) -> dict:
        return {"backend": "torch", "text": request["prompt"].upper()}

    async def stop(self) -> None:
        print("torch：释放显存")
```

```python title="plugins.py：发现、导入、检查、分级处理、启动"
import asyncio
import importlib
import inspect
import logging
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Protocol

logger = logging.getLogger("plugins")
API_VERSION = 2


class Backend(Protocol):
    api_version: int

    async def start(self) -> None: ...
    async def infer(self, request: dict) -> dict: ...
    async def stop(self) -> None: ...


@dataclass(frozen=True)
class Spec:
    path: str                                  # "模块:类"，先只存字符串
    required: bool = False                     # 加载失败时要不要拒绝启动


SPECS: dict[str, Spec] = {
    "torch": Spec("backends.torch_backend:TorchBackend", required=True),
    "tensorrt": Spec("backends.tensorrt_backend:TensorRTBackend"),
    "npu": Spec("backends.npu_backend:NpuBackend"),
}


def discover() -> dict[str, Spec]:             # ① 发现：内置的，加上别人安装的
    specs = dict(SPECS)
    for ep in entry_points(group="my_ai.backends"):
        if ep.name in specs:
            raise ValueError(f"后端 {ep.name} 重名：{specs[ep.name].path} 与 {ep.value}")
        specs[ep.name] = Spec(ep.value)
    return specs


def load_object(path: str) -> object:          # ② 导入
    module_name, _, attr = path.partition(":")
    return getattr(importlib.import_module(module_name), attr)


def check(cls: type) -> None:                  # ③ 检查契约
    if getattr(cls, "api_version", None) != API_VERSION:
        raise TypeError(f"api_version 应为 {API_VERSION}")
    for name, args in {"start": (), "infer": ({},), "stop": ()}.items():
        method = getattr(cls, name, None)
        if not inspect.iscoroutinefunction(method):
            raise TypeError(f"缺少 async 方法 {name}()")
        inspect.signature(method).bind(None, *args)       # 参数对不上时抛 TypeError


def load_all() -> tuple[dict[str, type[Backend]], dict[str, str]]:
    usable, failed = {}, {}
    for name, spec in discover().items():
        try:
            cls = load_object(spec.path)
            check(cls)
        except Exception as exc:
            if spec.required:                  # ④ 必需的：拒绝启动
                raise RuntimeError(f"必需的后端 {name} 加载失败") from exc
            logger.warning("后端 %s 不可用：%r", name, exc)
            failed[name] = repr(exc)           # ④ 可选的：记下来，继续
        else:
            usable[name] = cls
    return usable, failed


async def main() -> None:
    usable, failed = load_all()
    print("可用：", sorted(usable))
    print("降级：", sorted(failed))
    backend = usable["torch"]("/models/demo")  # ⑤ 创建并启动
    await backend.start()
    try:
        print(await backend.infer({"prompt": "hi"}))
    finally:
        await backend.stop()


if __name__ == "__main__":
    logging.basicConfig(format="%(levelname)s %(message)s")
    asyncio.run(main())
```

```text title="运行 python plugins.py"
WARNING 后端 tensorrt 不可用：ModuleNotFoundError("No module named 'tensorrt'")
WARNING 后端 npu 不可用：TypeError('缺少 async 方法 infer()')
可用： ['torch']
降级： ['npu', 'tensorrt']
torch：加载 /models/demo
{'backend': 'torch', 'text': 'HI'}
torch：释放显存
```

开头的两个事故都不再发生：没有装 TensorRT，服务照常启动；`inferr` 在启动时就被查出来，不用等到第一个请求。把 `tensorrt` 改成 `required=True` 再运行，程序会直接退出，最后一行是 `RuntimeError: 必需的后端 tensorrt 加载失败`，上面附着 `ModuleNotFoundError`。

### 2. vLLM 怎样接入外部模型

vLLM 支持几百种模型架构，还允许外部的包加入新模型。它的模型表存的就是字符串，键是架构名，值是模块名和类名：

```python title="vLLM 内置模型表的一项（摘自 models/registry.py）"
"Qwen3ForCausalLM": ("qwen3", "Qwen3ForCausalLM"),
```

外部的包要做两件事。先登记一个入口点，指向一个函数：

```toml title="外部模型包的 pyproject.toml"
[project.entry-points."vllm.general_plugins"]
register_my_model = "my_pkg:register"
```

再在这个函数里把模型加进表：

```python title="my_pkg/__init__.py"
def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model("MyArchForCausalLM", "my_pkg.model:MyArchForCausalLM")
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 从入口点到加载外部模型的过程
flowchart TB
    A["<b>读入口点</b><br/>• 组名 vllm.general_plugins<br/>• 环境变量 VLLM_PLUGINS 可限定只加载哪几个"] --> B["<b>load() 并调用 register()</b><br/>• 每个 vLLM 进程各执行一次"]
    B --> C["<b>模型表多一项</b><br/>MyArchForCausalLM → my_pkg.model:MyArchForCausalLM<br/>• 只是字符串，模型代码还没有导入"]
    C --> D["<b>启动的模型正好是这个架构</b><br/>• 从表里取出字符串"]
    D --> E["<b>导入 my_pkg.model</b><br/>• 创建模型"]
```

**为什么传字符串**：`register_model` 也接受类，但源码注释建议用「模块:类」的形式，这样可以避免在导入模型时初始化 CUDA，以及由此引起的 `Cannot re-initialize CUDA in forked subprocess`。

**为什么每个进程都要执行**：模型表是进程内的一个字典，vLLM 的调度进程和每个 worker 进程各有一份，在主进程登记，别的进程看不到。所以源码里特意提醒：插件函数会被执行多次，要保证重复执行不出问题。

### 3. 取舍不同的地方

| | 本文的例子 | vLLM v0.35.0 |
|---|---|---|
| 重名 | 报错 | 覆盖，留一条 debug 日志；用户可以替换内置模型 |
| 插件导入失败 | 按必需、可选分别处理 | 记录异常，继续启动 |
| 允许名单 | 需要自己加 | `VLLM_PLUGINS`；不设时加载全部，只有 endpoint 插件必须写明才加载 |
| 入口点指向 | 后端类 | 一个注册函数，里面可以登记多个模型 |

Table: 本文的插件系统与 vLLM 的不同取舍

两边的骨架是一样的：入口点发现，一张名字到字符串的表，用到时才导入。

> [!NOTE] vLLM 里也有装饰器注册
> 自定义量化方式用 `@register_quantization_config("my_quant")` 登记。它登记的是配置类，导入时不会碰 CUDA，直接存类就行。

## 九、本文小结

回到开头的两个问题：

- **怎么不改核心代码就接入新后端**：核心只按名字查表。内置的写进名单，外部的包用入口点登记，两者都存「模块:类」字符串，用到时才导入。
- **坏的插件怎么不拖垮服务**：启动时逐个导入并检查契约。必需的失败就拒绝启动，可选的记入降级清单，请求只能从通过检查的表里选。

**落地顺序**：

1. 先用一个字典代替 `if/elif`，重名就报错。
2. 有可选依赖时，改存字符串。
3. 写出 `Protocol`，启动时检查方法、参数和 `api_version`。
4. 给每个插件标明必需还是可选，把清单暴露出来。
5. 真的需要外部扩展时，再加入口点和允许名单。

### 动态机制两篇合起来

两篇共同的问题是：**框架写在前，你的函数和类写在后，它怎样认识并调用它们？** 跟着一个新后端走一遍：

1. **登记。** 核心代码只认一张从名字到实现的表。类装饰器在类定义时把它填进去；外部的包用入口点登记（上篇[第四章](/python-dynamic-mechanisms-reflection-and-class-creation.html#四四种注册写法怎么选)，本篇[第二章](#二注册表用一张表代替-ifelif)、[第三章](#三发现谁来把实现填进表里)）。
2. **取出。** 表里存的是「模块:类」字符串，启动时才导入模块，再用 `getattr` 按名字取出类（上篇[第二章](/python-dynamic-mechanisms-reflection-and-class-creation.html#二反射运行时读对象)，本篇[第二章](#二注册表用一张表代替-ifelif)）。
3. **检查。** 用 `inspect.signature` 看方法的参数对不对得上，不用等第一个请求来了才报错（上篇[第二章](/python-dynamic-mechanisms-reflection-and-class-creation.html#二反射运行时读对象)，本篇[第四章](#四契约启动时就查出不能用的)）。
4. **没有通过怎么办。** 必需的拒绝启动，可选的记入降级清单（[第五章](#五加载失败怎么办)）。
5. **上线之后。** 插件要能升级，也要管住谁有权往表里填（[第六章](#六版本与热更新)、[第七章](#七信任边界谁能决定加载什么)）。

前三步靠上篇的机制就能做到。后两步没有用到新的机制，是代码来自别人之后才有的问题，要靠约定和取舍。

两篇的做法也一致：读取、导入和检查都放在启动时，请求来了只查表。

## 十、自测

1. 注册表存类，为什么会让没装 TensorRT 的机器起不来？

   <details markdown="1"><summary>答案</summary>

   要把类放进表里，就得先导入它所在的模块，模块第一行 `import tensorrt` 就失败了。存「模块:类」字符串，用到时才导入，不用它就没有影响。

   </details>

2. `entry_points(group=…)` 会执行插件的代码吗？

   <details markdown="1"><summary>答案</summary>

   不会，它只读安装时写下的文本。`ep.load()` 才会导入模块，插件的顶层代码这时执行。

   </details>

3. 插件声明了 `supports_streaming = True`，用 `inspect.iscoroutinefunction(cls.stream)` 检查，正确的实现却没有通过，为什么？

   <details markdown="1"><summary>答案</summary>

   流式方法里有 `yield`，是异步生成器函数，不是协程函数。要用 `inspect.isasyncgenfunction`。

   </details>

4. 核心从 3.1 升到 3.2，插件没有更新，还能加载吗？

   <details markdown="1"><summary>答案</summary>

   看 `api_version`。约定没有不兼容的改变，两边仍然都是 2，就能加载；核心版本和插件版本本身不参与判断。

   </details>

5. `importlib.reload(torch_backend)` 之后，注册表里的类会变成新的吗？

   <details markdown="1"><summary>答案</summary>

   不会。`reload` 创建了一个新类，只有通过 `torch_backend.TorchBackend` 访问才拿到它；注册表和已有的实例仍指向旧类，`isinstance(旧实例, 新类)` 是 `False`。

   </details>

6. 契约检查能不能防住恶意插件？

   <details markdown="1"><summary>答案</summary>

   不能。检查之前要先导入，恶意代码在导入时就执行了。要靠允许名单、安装前的审查，或者放进单独的进程、容器。

   </details>

[^q0]: 核心代码只按名字查一张表。表里存「模块:类」字符串，用到时才导入。内置实现写在一份名单里；外部的包在自己的 `pyproject.toml` 里登记入口点，安装后就能被 `entry_points(group=…)` 找到。详见[第二章](#二注册表用一张表代替-ifelif)、[第三章](#三发现谁来把实现填进表里)。
[^q1]: 启动时逐个导入，并检查方法、参数和 `api_version`。必需的插件失败，拒绝启动；可选的记进降级清单，继续运行。通过检查的才放进可用的表，请求只能从里面选。降级要能从清单、接口和指标里看到。详见[第四章](#四契约启动时就查出不能用的)、[第五章](#五加载失败怎么办)。
