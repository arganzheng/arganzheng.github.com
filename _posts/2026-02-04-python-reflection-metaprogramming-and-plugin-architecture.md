---
layout: post
series: python-for-ai-infra
title: Python 在 AI-Infra（11）：Python 的动态机制及工程实践
subtitle: Python Dynamic Mechanisms and Practice
tags: [Python]
catalog: true
updated: 2026-11-16
---

`vllm.LLM(model="Qwen/Qwen3-8B")` 这一行背后，vLLM 要在几十种模型架构、十几种量化格式、几种 attention 后端、几种调度策略里各选一个，还要允许别人在不改 vLLM 源码的情况下接入自己的模型或量化方法。如果用 `if model_type == "qwen3": ... elif ...` 来写，核心代码会变成一张几百行的 `if-else` 表，每接一个新模型都要改它。实际的做法是：模型类用一个装饰器把自己登记进一个注册表，量化方法按名字从表里取，后端在启动时按硬件条件动态 `import`——运行时用**字符串**找到**类**、用**装饰器**改写**函数**、用**元类 / `__init_subclass__`** 在**定义时**介入。这些就是 Python 的动态机制。

在传统业务系统里，它们常被当作"少写几行代码"的语言技巧——`getattr` 取个属性、`importlib` 导个模块。在 AI-Infra 里它们是架构工具：推理引擎、模型加载器、调度器、缓存、存储后端与监控组件要在不同环境里自由组合，既要能快速接入新组件，又不能让核心逻辑长满 `if-else`。代价也是真实的：过度使用会让栈里全是 wrapper、IDE 找不到定义、一个拼错的字符串到运行时才报错——所以本文一半讲机制，一半讲边界。

本文回答两个问题：

> **Python 提供了哪些动态机制——在运行时访问、操作已有的程序结构，以及在程序定义、创建或执行过程中介入并改变它？[^q0][^q1] 这些机制怎样组合成 AI Infra 里的插件系统与路由分发系统？[^q2]**

## 一、总览

全文分两部分。**前半是 Python 的动态机制**：先说清楚 AI-Infra 为什么需要它们（第二章），再把工具箱摊开——反射、元编程、动态加载三章是同一个工具箱的三个抽屉，不是三种不同的能力（第三到第五章）——最后给出选型与边界（第六章）。**后半是应用与工程实践**：用组件注册 / 插件化和路由分发两个应用把机制组合起来，再看同一副骨架在其他场景里的样子（第七到第九章），最后从性能、可维护性和安全三方面算清代价（第十章）。Java 对照放在相关知识点旁，第十一章保留跨主题速查。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：前半从需求到工具箱的三个抽屉再到选型与边界，后半用插件化、路由分发和其他场景把机制组合起来，最后算清代价
flowchart TB
    subgraph FA["前半：Python 的动态机制（第二到六章）"]
        direction TB
        C2["<b>AI-Infra 为什么需要动态机制（第二章）</b><br/>• 组件复杂性：系统需要解耦<br/>• 连接鸿沟：静态代码与运行时之间的映射<br/>• 性能权衡：动态不能侵入热路径"]
        subgraph TOOL["工具箱的三个抽屉（第三到五章）"]
            direction TB
            C3["<b>反射（第三章）</b><br/>• getattr / setattr 动态访问属性<br/>• inspect 检查函数和调用约定<br/>• __dict__ 与类的内部结构"]
            C4["<b>元编程（第四章）</b><br/>• type：类也是对象<br/>• 装饰器：注入横切逻辑<br/>• 描述符：属性访问背后的机制<br/>• __init_subclass__：轻量的自动注册<br/>• 元类：控制类的创建过程"]
            C5["<b>动态加载（第五章）</b><br/>• importlib.import_module 运行时导入<br/>• 风险：错误延迟到运行时<br/>• 风险：任意导入"]
            C3 -->|"从读结构到改写、生成结构"| C4
            C4 -->|"实现还要在运行时进入进程"| C5
        end
        C6["<b>关键决策点（第六章）</b><br/>• 元编程机制选型：从轻到重<br/>• 初始化可以动态，热路径必须静态"]
        C2 -->|"解耦与映射靠运行时操作程序结构"| C3
        C5 -->|"能用不等于该用"| C6
    end
    subgraph FB["后半：应用与工程实践（第七到十章）"]
        direction TB
        C7["<b>应用一：组件注册与插件化管理（第七章）</b><br/>• 从 if-else 到注册表<br/>• 插件发现：显式导入、包扫描、入口点<br/>• 启动阶段验证插件接口<br/>• 正式边界、版本兼容与热加载"]
        C8["<b>应用二：路由与请求分发（第八章）</b><br/>• 基于注册表的动态路由<br/>• 用签名自动绑定请求参数<br/>• 热路径：路由解析的扁平化"]
        C9["<b>其他综合应用案例（第九章）</b><br/>• 十类场景：依赖注入、测试发现、序列化派发……<br/>• 共同骨架：启动时建好名字到实现的映射"]
        C10["<b>工程决策指南（第十章）</b><br/>• 热路径上的反射开销<br/>• 调试与静态分析的代价<br/>• 安全边界：动态能力不能突破信任边界<br/>• 故障隔离与可观测性"]
        C7 -->|"同一个名字到实现的映射，搬到热路径上"| C8
        C8 -->|"同一副骨架的其他场景"| C9
        C9 -->|"灵活性的账单"| C10
    end
    C11["<b>附：Java 与 Python 动态机制对照（第十一章）</b><br/>• 机制层与架构层的逐项速查"]
    C6 -->|"选型与边界落到第一个应用"| C7
    C10 --> C11
    classDef mech fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef app fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef ref fill:#fff3e0,stroke:#ef6c00,color:#222
    class C2,C3,C4,C5,C6 mech
    class C7,C8,C9,C10 app
    class C11 ref
```

**说明**：

- **为什么需要动态机制**：组件要解耦、配置里的字符串要映射到代码里的类，同时动态查找不能进入热路径。这三个需求是后面每种机制的来由（[第二章](#二ai-infra-为什么需要动态机制)）。
- **反射**：在运行时按名字读写属性、检查函数签名、查看类的 `__dict__`，不需要预先知道类型（[第三章](#三python-动态机制工具箱反射运行时访问与操作程序结构)）。
- **元编程**：装饰器、描述符、`__init_subclass__`、元类分别在定义完成后、属性访问时、子类创建时和类创建前介入，侵入性依次增加（[第四章](#四python-动态机制工具箱元编程以程序结构为处理对象)）。
- **动态加载**：`importlib` 让实现在运行时进入进程，代价是导入错误推迟到运行时、字符串可能导入任意模块（[第五章](#五python-动态机制工具箱动态加载运行时导入)）。
- **关键决策点**：元编程机制自上而下选，上一层做不到才下沉；初始化阶段可以动态，热路径必须静态，这是全文最核心的工程原则（[第六章](#六关键决策点如何避免滥用动态机制)）。
- **应用一：插件化**：注册表 → 发现 → 契约校验 → 正式边界 → 版本与热加载，按真实的构建顺序把三个抽屉组合起来（[第七章](#七应用一组件注册与插件化管理)）。
- **应用二：路由分发**：同样是名字到实现的映射，但每条请求都要走一遍，所以签名解析压到启动时的路由编译期，运行时只查表（[第八章](#八应用二路由与请求分发)）。
- **其他综合应用案例**：模型加载、依赖注入、测试发现、日志配置等十类场景，骨架都是「启动时建好映射，运行时查表调用」（[第九章](#九其他综合应用案例)）。
- **工程决策指南**：动态机制的账单分性能、可维护性和安全三类，每类先量化代价、再给约束（[第十章](#十工程决策指南权衡灵活性与可维护性)）。
- **附：Java 对照**：机制层与架构层的跨主题速查，就近对照在各章里（[第十一章](#十一附java-与-python-动态机制对照)）。

### 1. 动态机制的三个时刻

贯穿全文的一条工程原则是：**动态机制只负责在启动时"选择"，不负责在运行时"执行"**——初始化可以动态，热路径必须静态。落在一次模型选择上，就是定义时、启动时、运行时三个时刻：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：动态机制的三个时刻：定义时登记、启动时按字符串选择、运行时热路径静态调用
flowchart TB
    subgraph DEF["定义时（import 阶段）"]
        direction TB
        D1["<b>@register('qwen3')</b><br/>装饰器把类登记进注册表"] --> REG["<b>注册表</b><br/>• {'qwen3': Qwen3Model, 'llama': …}<br/>• dict、或 __init_subclass__ / 元类自动收集"]
    end
    subgraph RUN["启动时（选择）"]
        direction TB
        C["config: model_type = 'qwen3'"] --> L["<b>按字符串查注册表 → 得到类</b><br/>没找到就 import_module('plugins.xxx') 再查"]
        L --> I["实例化一次，拿到对象"]
    end
    subgraph HOT["运行时（热路径）"]
        direction TB
        H["<b>obj.forward(x)：普通方法调用</b><br/>不再有 getattr / 字符串 / 反射"]
    end
    DEF --> RUN --> HOT
    HOT -. "原则：动态机制只负责启动时「选择」，不负责运行时「执行」" .-> DEF

```

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | AI-Infra 为什么需要动态机制 | 组件复杂性、连接鸿沟、性能权衡三个需求来源 |
| 三 | Python 动态机制工具箱：反射 | getattr/setattr、inspect、`__dict__` |
| 四 | Python 动态机制工具箱：元编程 | type、装饰器、描述符、`__init_subclass__`、元类 |
| 五 | Python 动态机制工具箱：动态加载 | importlib 运行时导入及其两个风险 |
| 六 | 关键决策点：如何避免滥用动态机制 | 元编程机制选型从轻到重；初始化可以动态，热路径必须静态 |
| 七 | 应用一：组件注册与插件化管理 | 注册表、发现机制、契约校验、插件边界、版本与热加载、完整示例 |
| 八 | 应用二：路由与请求分发 | 注册表路由、签名自动绑定参数、getattr 与映射表、热路径扁平化 |
| 九 | 其他综合应用案例 | 同一套机制在依赖注入、测试发现、序列化、日志配置、指标埋点等领域的体现 |
| 十 | 工程决策指南：权衡灵活性与可维护性 | 热路径开销实测、调试与静态分析代价、安全边界、故障隔离、可观测性 |
| 十一 | 附：Java 与 Python 动态机制对照 | 机制层与架构层的逐项对照 |
| 十二 | 本文小结 |  |
| 十三 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、AI-Infra 为什么需要动态机制

AI-Infra 对动态能力的需求来自三个方向：组件复杂性带来的解耦压力、静态代码与运行时环境之间的连接鸿沟，以及灵活性与热路径性能之间的权衡。

### 1. 组件复杂性：系统需要解耦

一个典型的 AI 推理平台，可能包含以下组件：

- 模型格式解析器：PyTorch、ONNX、TensorRT、Safetensors 等；
- 推理后端：CUDA、CPU、ROCm、各类专用加速器；
- 调度器：批处理调度、优先级调度、流式调度；
- 缓存系统：本地缓存、Redis、对象存储；
- 监控组件：日志、Tracing、指标上报；
- 服务接口：HTTP、gRPC、消息队列。

如果所有能力都直接写在核心逻辑中，代码很快会变成：

```python title="if / elif 堆出来的后端分派"
if backend == "torch":
    ...
elif backend == "tensorrt":
    ...
elif backend == "onnx":
    ...
elif backend == "custom":
    ...
```

随着后端增加，核心模块需要不断修改。这样的系统有几个问题：

1. 核心逻辑与具体实现强耦合；
2. 新增后端需要修改已有代码；
3. 测试范围不断扩大；
4. 第三方扩展难以接入；
5. 配置中的字符串与实际实现缺少可靠关联。

每加入一种新后端，就必须修改核心逻辑。随着分支增加，核心模块会越来越难以测试、扩展和维护。

动态机制提供了另一种思路：

> 核心系统只定义接口与生命周期，具体实现通过注册、发现和加载机制接入。

核心逻辑不需要知道所有实现，只需要知道如何找到并调用它们。

### 2. 连接鸿沟：静态代码与运行时之间的映射

Python 源码里的类和函数是静态存在的，但 AI-Infra 的实际行为几乎全由运行时环境决定：

- 当前机器有没有 CUDA？驱动版本是多少？
- 配置文件指定了哪种模型格式？
- 这条请求要路由到哪个模型版本？
- 某个可选插件装了没有？
- 当前部署启用了哪种缓存后端？

这些问题的答案在写代码时都不知道。所以系统必须建立一层从**名字**到**实现**的映射：

| 名字（key） | 实现 |
|------|------|
| `"onnx"` | `ONNXModelLoader` |
| `"tensorrt"` | `TensorRTModelLoader` |
| `"redis"` | `RedisCache` |
| `"model-v2"` | `handle_model_v2` |
| `("POST", "/v1/chat/completions")` | `chat_completion` |

Table: 名字到实现的映射：字符串、路由到类与函数

这层映射就是后面两个应用场景的共同骨架——插件化和路由分发的区别，只在于 key 的空间不同：一个是插件名，一个是 `(method, path)`。

围绕这层映射有四个必须回答的问题，第七章会把它们组合成插件系统：

1. 名字从哪来？：→ 配置 / 入口点 / 类声明
2. 名字映射到什么？：→ 注册表（值是类还是工厂？重名怎么办？）
3. 实现何时进内存？：→ 动态导入（启动全量？懒加载？失败算致命吗？）
4. 映射到的可信吗？：→ 契约（静态 Protocol + 加载期校验）

这四个问题语言不会替你回答，必须由系统设计者显式决定。

### 3. 性能权衡：动态不能无限侵入热路径

动态机制都有开销：

- 属性查找比直接调用更间接；
- 签名反射需要构造 `Signature` 对象；
- 动态导入有一次性的初始化成本；
- 插件发现可能要扫描包或读取包元数据；
- 动态分发多出一次字典查找。

这些开销放在启动阶段完全可以忽略，放进每请求、每 token 的循环里就不行了（具体量级见第十章 §1 的实测数据）。

所以动态机制的合理位置是：

- 适合动态机制：服务启动、配置解析、插件加载、路由构建、依赖装配
- 不适合动态机制：每请求分发、每 token 回调、张量计算循环、高频属性访问

**动态决策尽量提前完成，并缓存为可以直接调用的对象。**

## 三、Python 动态机制工具箱：反射——运行时访问与操作程序结构

Python 的动态能力在这里按三个维度展开：

| 维度 | 含义 | 核心API | 与其他维度的关系 |
|------|---------|---------|----------------|
| 反射 | 程序在运行时访问和操作已有对象、函数或类的结构 | `getattr`、`setattr`、`type`、`inspect`、`__dict__` | 可以独立用于动态访问，也经常作为元编程的实现手段 |
| 元编程 | 编写以程序结构或程序行为本身为处理对象的代码 | 装饰器、描述符、`__init_subclass__`、元类、动态类创建 | 可以使用反射来分析结构，也可以修改、生成或控制结构 |
| 动态加载 | 在运行时导入模块，并从模块中解析出实现对象 | `importlib`、入口点 | 是模块导入系统的运行时应用，常与反射和注册机制组合使用 |

Table: Python 动态能力的三个维度

三者不是同一维度的概念：反射描述的是对运行时结构的访问与操作方式，元编程描述的是程序把程序结构作为处理对象的编程范式，动态加载描述的是实现进入当前运行环境的方式。第七、八章的插件系统和路由系统，会组合使用它们。

反射并不是某一个 API，而是程序在运行时访问和操作已有程序结构的一类能力。它既包括读取结构，也包括根据结构进行属性设置、方法调用和其他运行时操作：

> 反射的对象是运行时已经存在的对象、函数或类；它的操作可以是查询、访问、修改或调用。

Python 的反射能力主要来自：

- `type()`；
- `isinstance()` 和 `issubclass()`；
- `getattr()`、`setattr()`、`hasattr()`；
- `dir()`；
- `inspect` 模块；
- `__dict__`；
- `__annotations__`；
- `importlib`；
- `callable()`。

### 1. 动态访问属性

最简单的反射形式是根据字符串访问属性：

```python title="getattr 按字符串读取 ModelConfig 属性"
class ModelConfig:
    def __init__(self, model_name: str, device: str) -> None:
        self.model_name = model_name
        self.device = device


config = ModelConfig("llama", "cuda")

field_name = "device"
value = getattr(config, field_name)

print(value)  # cuda
```

如果属性可能不存在，可以提供默认值：

```python title="getattr 带默认值"
batch_size = getattr(config, "batch_size", 1)
```

反射也可以改变已有对象或类的结构。例如，`setattr()` 根据运行时名称写入属性：

```python title="setattr 给实例和类写入属性"
setattr(config, "batch_size", 8)
setattr(ModelConfig, "version", "v1")

assert config.batch_size == 8
assert ModelConfig.version == "v1"
```

因此，`getattr()` 和 `setattr()` 都属于反射能力；前者读取结构，后者修改结构。二者的共同点是：操作对象在调用时已经存在，调用者的主要目标是访问或操作这个对象，而不是把"程序结构本身"作为需要系统化处理的对象。

在配置系统、序列化框架和指标采集中，这种能力非常常见。

例如，自动读取对象中的可观测字段：

```python title="用 dir 收集对象的公开属性"
def collect_public_attributes(obj: object) -> dict[str, object]:
    result: dict[str, object] = {}

    for name in dir(obj):
        if name.startswith("_"):
            continue

        value = getattr(obj, name)

        if not callable(value):
            result[name] = value

    return result
```

但这段代码也暴露了反射的第一个风险：`getattr()` 可能触发自定义属性访问逻辑，甚至抛出异常或执行代价很高的操作。

因此，反射代码不能默认认为“读取属性是无副作用的”。

> [!NOTE] 与 Java 对照：getattr 与成员反射
> Java 通常先取得 `Field` / `Method`，再调用 `get()` / `invoke()`；Python 的 `getattr(obj, name)` 直接走普通属性访问协议，可能得到绑定方法，也可能执行描述符或 `__getattr__`。它不是绕过封装读取底层字段的接口，不能把不可信字符串直接当属性名。

### 2. `inspect`：检查函数和调用约定

`inspect` 适合构建调试工具、依赖注入系统和接口校验工具。

```python title="inspect.signature 读取 load_model 的参数与默认值"
import inspect


def load_model(
    model_name: str,
    device: str = "cuda",
    *,
    batch_size: int = 1,
) -> object:
    ...


signature = inspect.signature(load_model)

for name, parameter in signature.parameters.items():
    print(name, parameter.annotation, parameter.default)
```

可以利用它检查一个实现是否满足调用约定：

```python title="用 inspect 校验 loader 是否满足调用约定"
def validate_loader(loader: object) -> None:
    if not callable(loader):
        raise TypeError("loader must be callable")

    signature = inspect.signature(loader)
    parameters = signature.parameters

    if "model_name" not in parameters:
        raise TypeError("loader must accept model_name")
```

运行时反射校验不能取代静态类型检查。它们解决的是不同问题：

- 静态类型检查：在开发阶段发现接口不匹配；
- 运行时反射：在组件动态加载后确认实际对象结构。

成熟系统通常会同时使用二者。

注解本身不会强制检查实参类型。本文以 Python 3.10–3.12 为主：未启用 `from __future__ import annotations` 时，函数注解通常在定义时求值；启用后按字符串保存。Python 3.14 默认采用 PEP 649 / 749 的延迟求值语义，读取注解时可能触发求值。不要把读取注解当成无副作用的类型校验。

### 3. `__dict__` 与类的内部结构

Python 对象通常会暴露自己的属性字典：

```python title="实例 __dict__ 与类 __dict__ 的内容"
class Worker:
    max_batch_size = 16

    def __init__(self) -> None:
        self.device = "cuda"
        self.running = True


worker = Worker()

print(worker.__dict__) # {'device': 'cuda', 'running': True}
print(Worker.__dict__) # {'__module__': '__main__', 'max_batch_size': 16, '__init__': <function Worker.__init__ at 0x...>, '__dict__': <attribute '__dict__' of 'Worker' objects>, '__weakref__': <attribute '__weakref__' of 'Worker' objects>, '__doc__': None}
```

实例的 `__dict__` 通常保存实例属性，类的 `__dict__` 则包含方法、类属性和描述符。

不过，不能假设所有对象都有 `__dict__`：

- 使用 `__slots__` 的类可能没有；
- 部分 C 扩展对象不提供；
- 代理对象可能自定义属性访问行为。

更稳妥的代码应使用公开接口或 `getattr()`，而不是把 `__dict__` 当作稳定协议。

## 四、Python 动态机制工具箱：元编程——以程序结构为处理对象

元编程的关键不在于某一个具体 API，而在于**程序把程序结构或程序行为本身作为处理对象**。元编程代码可以先读取和分析结构，也可以进一步修改、生成或控制结构；因此它与反射不是互斥的分类，二者在实现上经常相互配合。

Python 提供了一组作用阶段和侵入程度不同的机制，让代码可以在函数或类的定义、类的创建、属性访问以及方法调用等过程中介入：

| 机制 | 介入的时机 | 做什么 |
|---|---|---|
| 装饰器 | 函数 / 类定义完成之后 | 包装已定义好的函数 / 类 |
| 描述符 | 每次属性访问时 | 接管某个属性的读写 |
| `__init_subclass__` | 子类创建之后 | 在子类创建后执行逻辑 |
| 元类 | 类创建的过程之中 | 控制类本身的创建过程 |

Table: 元编程机制的介入时机与作用

这四者能力递增、代价也递增。下面按从轻到重的顺序展开，选型依据留到第六章统一给出。它们能够存在的共同前提是：类本身也是对象。

### 1. 类也是对象：理解 `type`

Python 中，实例是对象，类本身也是对象。

```python title="type(model) 与 type(Model)：类也是对象"
class Model:
    pass


model = Model()

print(type(model))  # Model
print(type(Model))  # type
```

`type` 不只是用来查询类型，也可以动态创建类：

```python title="用 type() 三参数动态创建类"
Model = type(
    "Model",
    (),
    {
        "name": "demo",
        "describe": lambda self: f"model={self.name}",
    },
)

model = Model()
print(model.describe())
```

动态创建类在框架中有一定用途，例如：

- 根据协议生成适配器；
- 根据配置构造代理类型；
- 动态生成数据模型；
- 创建带有特定元数据的组件。

但它也会降低代码的可读性。除非确实需要动态生成类型，否则优先使用普通类、工厂函数或组合模式。

> [!NOTE] 与 Java 对照：动态创建类
> `type(name, bases, namespace)` 用现成对象组成一个 Python 类。Java 的 `Proxy` 主要生成实现指定接口的代理类，更一般的运行时类生成可用字节码工具；两者能解决部分相似问题，但约束和类加载过程不同，不是同一种 API 的两种拼写。

### 2. 装饰器：注入横切逻辑

> 装饰器的基础用法在[《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html)中已经覆盖，这里聚焦类型安全的装饰器写法和工程边界问题。

装饰器本质上是一个接收可调用对象并返回新可调用对象的函数。

```python title="ParamSpec 加 TypeVar 的类型安全装饰器"
from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def traced(
    func: Callable[P, R],
) -> Callable[P, R]:
    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        print(f"calling {func.__name__}")
        result = func(*args, **kwargs)
        print(f"completed {func.__name__}")
        return result

    return wrapper
```

装饰器可以用于实现横切能力：

- 日志；
- 指标；
- tracing；
- 重试；
- 限流；
- 缓存；
- 权限检查；
- 资源生命周期管理。

例如，为推理函数增加耗时统计：

```python title="为异步推理函数加耗时统计的装饰器"
import time
from collections.abc import Awaitable, Callable
from functools import wraps
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def measure_async(
    func: Callable[P, Awaitable[R]],
) -> Callable[P, Awaitable[R]]:
    @wraps(func)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.perf_counter()

        try:
            return await func(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            print(f"{func.__name__}: {elapsed:.4f}s")

    return wrapper
```

这里的 `ParamSpec` 和 `TypeVar` 能够保留装饰器的类型信息，避免把被装饰函数退化成普通的 `Callable[..., Any]`。

**装饰器的工程边界**

装饰器适合增强行为，但不适合隐藏核心业务流程。

下面是省略业务实现的装饰器叠加骨架，不推荐：

```python title="反例：五层装饰器把核心流程藏起来"
@retry
@cache
@trace
@limit
@fallback
async def infer(request: dict) -> dict:
    ...
```

当装饰器层数过多时，很难判断：

- 哪一层负责捕获异常；
- 重试发生在缓存之前还是之后；
- 指标统计是否包含排队时间；
- 取消异常是否被吞掉；
- 函数签名是否被正确保留。

更好的方式是：

- 控制装饰器数量；
- 给装饰器明确命名；
- 对异常和取消行为写测试；
- 将复杂策略显式组合为对象或中间件链。

### 3. 描述符：属性访问背后的机制

> 描述符的基本原理——它在属性查找顺序里的位置、数据描述符与非数据描述符的区别——在[《对象模型与协议》的「描述符协议」一节](/python-object-model-and-protocols.html#3-描述符协议属性查找的可编程点)中已经介绍，这里侧重它在元编程和插件系统中的应用。

描述符是 Python 属性系统的重要基础。实现了以下任意方法的对象，都可以参与属性访问控制：

- `__get__`；
- `__set__`；
- `__delete__`。

`property`、方法、类方法和静态方法，都建立在描述符机制之上。

**例子**：一个验证描述符。

```python title="PositiveInteger 验证描述符：__set_name__、__get__、__set__"
from __future__ import annotations

class PositiveInteger:
    # __set_name__ 在类创建阶段由元类自动调用，
    # 将属性名注入描述符——这本身就是一种元编程钩子。
    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(
        self,
        instance: object | None,
        owner: type | None = None,
    ) -> int | "PositiveInteger":
        if instance is None:
            return self
        return instance.__dict__.get(self.name, 0)

    def __set__(self, instance: object, value: int) -> None:
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{self.name} must be a positive integer")

        instance.__dict__[self.name] = value


class BatchConfig:
    batch_size = PositiveInteger()

    def __init__(self, batch_size: int) -> None:
        self.batch_size = batch_size
```

使用时：

```python title="描述符的使用：负数赋值抛 ValueError"
config = BatchConfig(16)
print(config.batch_size)

config.batch_size = -1
# ValueError
```

在 AI-Infra 中，描述符可以用于：

- 配置字段校验；
- 延迟初始化；
- 资源句柄管理；
- 自动生成指标；
- 将字段访问映射到远程状态；
- 实现缓存属性。

但描述符会改变普通属性访问的语义。使用时应明确其生命周期、线程安全和异常行为。

> [!NOTE] 与 Java 对照：描述符与属性拦截
> Java 的 getter/setter 可以显式封装字段校验，代理或字节码增强也能拦截部分访问。Python 描述符则直接参与 `obj.attr` 的语言级查找协议；它与方法级 AOP 的拦截边界不同。并非所有属性拦截都靠描述符，`nn.Module` 登记参数主要依赖 `__setattr__`。

### 4. `__init_subclass__`：更轻量的自动注册

`__init_subclass__` 可以在子类创建后执行逻辑，通常比元类更简单。

```python title="Backend 基类用 __init_subclass__ 自动注册子类"
class Backend:
    registry: dict[str, type["Backend"]] = {}
    backend_name: str | None = None

    def __init_subclass__(
        cls,
        *,
        name: str | None = None,
        **kwargs,
    ) -> None:
        super().__init_subclass__(**kwargs)

        if name is not None:
            if name in cls.registry:
                raise ValueError(
                    f"backend already registered: {name}"
                )

            cls.registry[name] = cls
            cls.backend_name = name
```

定义插件：

```python title="定义两个后端子类即完成注册"
class TorchBackend(Backend, name="torch"):
    pass


class TensorRTBackend(Backend, name="tensorrt"):
    pass
```

查询：

```python title="从 registry 按名字取回类"
backend_cls = Backend.registry["torch"]
```

这种方式适用于：

- 自动登记子类；
- 检查必需的类属性；
- 构建简单的策略注册系统；
- 实现声明式组件定义。

不过，它同样依赖模块导入。没有导入的子类不会自动注册。

### 5. 元类：控制类的创建过程

元类是“创建类的类”。默认情况下，Python 中类的元类是 `type`。

元类可以介入类的创建过程：

```python title="RegistryMeta 元类在 __new__ 里登记类"
class RegistryMeta(type):
    # 所有使用此元类的类共享同一个 registry——
    # 这是元类的常见模式，因为元类实例本身就是类。
    registry: dict[str, type] = {}

    def __new__(
        mcls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict,
    ):
        cls = super().__new__(mcls, name, bases, namespace)

        if name != "BaseBackend":
            backend_name = namespace.get("backend_name")
            if backend_name:
                mcls.registry[backend_name] = cls

        return cls
```

使用：

```python title="使用 RegistryMeta 的基类与两个后端"
class BaseBackend(metaclass=RegistryMeta):
    backend_name: str | None = None


class TorchBackend(BaseBackend):
    backend_name = "torch"
```

此时：

```python title="从元类的 registry 取回 TorchBackend"
print(RegistryMeta.registry["torch"])
```

**一条 `class` 语句里，四种机制按什么顺序触发**

本章开头的表只说了各机制"在什么时候介入"。把它们放进同一条 `class` 语句——基类 `BaseBackend` 用上面的 `RegistryMeta`，假设它还定义了 `__init_subclass__`，类体里有一个 `PositiveInteger` 描述符，外面再套一个类装饰器 `register`——执行顺序是固定的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：一条 class 语句的执行顺序：元类、描述符、__init_subclass__、类装饰器各在哪一步介入
flowchart TB
    S["<b>@register<br/>class TorchBackend(BaseBackend):</b>"] --> P["<b>1. 确定元类，调用 __prepare__</b><br/>• 元类取自基类（RegistryMeta）<br/>• 返回空的命名空间 dict"]
    P --> B["<b>2. 执行类体</b><br/>backend_name = 'torch'、def infer…、<br/>max_batch = PositiveInteger() 写进命名空间"]
    B --> N["<b>3. RegistryMeta.__new__ 开始</b><br/>调用 super().__new__，即 type.__new__"]
    subgraph TN["type.__new__ 内部"]
        direction TB
        T1["<b>3a. 创建类对象</b>"] --> T2["<b>3b. 对命名空间里的描述符调用 __set_name__</b><br/>PositiveInteger 得知自己叫 max_batch"]
        T2 --> T3["<b>3c. 调用父类的 __init_subclass__</b><br/>基类没定义时走 object 的空实现"]
    end
    N --> T1
    T3 --> R["<b>4. RegistryMeta.__new__ 中 super() 之后的代码</b><br/>此时登记进 registry"]
    R --> I["<b>5. RegistryMeta.__init__</b>"]
    I --> D["<b>6. 类装饰器 register(cls)</b><br/>拿到已经完整创建的类，可返回替代对象"]
    D --> X["<b>7. 名字 TorchBackend 绑定到返回值</b>"]
```

这是使用标准 `type` 创建流程、且自定义元类如例子调用 `super().__new__()` 时的顺序，不只是 CPython 的优化细节。图中省略了装饰器表达式的预先求值；`register(cls)` 的应用才发生在最后。这个顺序解释了几件容易困惑的事：

1. 元类的 `__new__` 能在第 2 步之后、类对象诞生之前修改命名空间；装饰器和 `__init_subclass__` 拿到的都已经是创建好的类。需要控制类创建前的过程时，才考虑元类，而非仅为了注册。
2. `__set_name__` 和 `__init_subclass__` 都发生在 `type.__new__` 内部，所以元类在 `super().__new__()` 之后写的登记代码，比 `__init_subclass__` 晚执行；两套注册同时存在时，以这个顺序判断谁先看到类。
3. 类装饰器最后执行，它能看到元类和 `__init_subclass__` 加上的一切，也能把类整个换掉——所以第 7 步绑定的是装饰器的返回值。

> [!NOTE] 与 Java 对照：子类钩子、元类与代码生成
> Java 的注解处理器可在编译阶段生成代码，SPI 可声明服务提供者，类加载器与字节码增强可介入加载过程；这些手段能完成部分注册或校验任务。Python 的 `__init_subclass__` 在子类创建过程中运行，元类还能控制命名空间与类对象的创建。触发阶段不同，不宜直接把其中任何一个称作 APT 或类加载器的等价物。

**元类的优点**

- 子类定义时自动完成注册；
- 可以统一检查类结构；
- 可以生成或修改类属性；
- 适合构建 ORM、序列化框架和声明式 DSL。

**元类的缺点**

- 语义隐式；
- 调试成本高；
- 多重继承时容易发生元类冲突；
- 注册时机与模块导入强相关；
- 继承层次复杂后不易维护。

在现代 Python 工程中，很多原本需要元类的场景，都可以使用以下方式替代：

- `__init_subclass__`；
- 类装饰器；
- 显式注册函数；
- 普通工厂；
- 组合而不是继承。

## 五、Python 动态机制工具箱：动态加载——运行时导入

Python 的模块导入本身就是一种运行时机制。

```python title="importlib.import_module 加 getattr 动态取类"
import importlib

module = importlib.import_module("my_package.backends.torch")
backend_class = getattr(module, "TorchBackend")
```

可以根据配置动态加载模块：

```python title="load_object 解析 module:object 路径"
def load_object(path: str) -> object:
    module_name, object_name = path.rsplit(":", 1)

    module = importlib.import_module(module_name)
    return getattr(module, object_name)
```

配置：

```text title="配置里的 module:object 字符串"
my_package.backends.torch:TorchBackend
```

加载：

```python title="按配置字符串加载 TorchBackend"
backend_cls = load_object(
    "my_package.backends.torch:TorchBackend"
)
```

这种机制很灵活，但也带来两个问题。

### 1. 错误延迟到运行时

拼写错误、模块不存在、对象名称错误，都只能在加载时发现。

### 2. 任意导入

如果模块路径直接来自不可信输入，动态导入可能带来严重安全问题。生产系统应：

- 只允许预先声明的插件；
- 对模块名建立白名单；
- 不允许用户直接提交任意 Python 路径；
- 将第三方插件放在隔离环境中；
- 对加载失败提供清晰错误信息。

动态加载是扩展机制，不应被当作任意代码执行接口。

## 六、关键决策点：如何避免滥用动态机制

"能用"和"该用"是两件事——动态机制用错位置，扩展性的收益会被可维护性的损失吃掉。

这一节给两条决策线：**横向**选哪个元编程机制，**纵向**决定动态代码该出现在系统的哪个阶段。

### 1. 元编程机制选型：从轻到重

前面几种机制的侵入性是递增的。同一个"子类自动注册"的需求，四种写法都能实现，但代价并不相同：

| 机制 | 侵入性 | 适用场景 | 主要代价 |
|------|--------|---------|---------|
| 显式注册函数 | 最低 | 插件数量少、来源可控 | 需要手工维护一份注册表 |
| 装饰器 / 类装饰器 | 低 | 注册、横切能力、能力标记 | 依赖模块被导入才生效 |
| 描述符 | 中 | 字段级校验、延迟加载、属性映射 | 改变了普通属性访问的语义 |
| `__init_subclass__` | 中 | 子类自动登记、类属性校验 | 只对子类生效，同样依赖导入 |
| 元类 | 最高 | 声明式 DSL、ORM、需要改写类命名空间 | 语义隐式、多继承冲突、调试成本高 |

Table: 元编程机制选型：侵入性、适用场景与代价

决策顺序建议**自上而下**，只有当上一层确实做不到时才下沉：

1. 能用显式注册函数就别用装饰器——显式代码永远最好读，也最好测；
2. 需要"定义即注册"的声明式体验，用**类装饰器**；
3. 需要作用于**所有子类**（包括第三方后来定义的那些），用 `__init_subclass__`；
4. 需要在**类创建之前**改写命名空间，或需要自定义类级别的 `__getattr__`、`isinstance` 行为，才用元类。

一条经验：如果写元类的目的只是"在类定义时做点什么"，那么 `__init_subclass__` 或类装饰器几乎总是更好的选择。元类真正不可替代的场景，是需要控制类**本身**的行为，而不是实例的行为。


### 2. 动态边界：初始化可以动态，热路径必须静态

第二条决策线更重要，因为它决定的是系统结构而不是写法：

> 初始化阶段可以动态，热路径必须静态；系统边界可以动态，核心算法必须显式。

**初始化阶段（允许动态）**

- 动态导入与包扫描；
- `inspect` 签名分析；
- 插件接口校验；
- 路由注册与预编译；
- 依赖装配；
- 配置到对象的转换。

**运行阶段（尽量静态）**

- 已缓存的字典映射；
- 已绑定的方法引用；
- 预先构建好的参数绑定器；
- 明确的数据结构与直接的方法调用。

这条边界会在后面以三种形式反复出现：第七章的插件启动期校验、第八章的路由预编译、第十章 §1 的热路径实测开销。它是本文最核心的一条工程原则。

## 七、应用一：组件注册与插件化管理

第一个应用场景：让系统在不修改核心代码的前提下，接入新的模型格式、推理后端、缓存实现和监控组件。

这一章按真实的构建顺序展开：先有注册表（名字到实现的映射），再有发现机制（让注册代码真正被执行），然后是契约校验（确认找到的东西能用），最后把这些收敛成一个有边界、有生命周期、能演进的插件系统。

### 1. 核心需求：不修改核心逻辑支持新后端

假设一个模型服务需要支持多种模型格式。最初的实现通常是这样：

```python title="最初的 create_loader：按格式名 if / elif"
def create_loader(format_name: str):
    if format_name == "onnx":
        return ONNXLoader()
    elif format_name == "tensorrt":
        return TensorRTLoader()
    else:
        raise ValueError(f"不支持的格式: {format_name}")
```

实现只有两三种时这样写没问题。但随着后端增加会出现五个问题：

1. 每加一种格式都要改核心模块；
2. 分支越来越长，工厂函数变成新的"上帝函数"；
3. 所有后端的依赖被迫集中在同一个模块——导入 `create_loader` 就等于导入 TensorRT；
4. 测试矩阵按后端数量线性膨胀；
5. 第三方无法在不改你代码的前提下接入新格式。

第三点在 AI-Infra 里尤其致命：`import tensorrt` 在没装 TensorRT 的机器上直接失败，于是整个模型服务在 CPU 机器上都起不来。

解决方向就是把这个 `if/elif` 换成一层间接：注册表。

### 2. 从 `if-else` 到注册表

注册表是 AI-Infra 中最常见的插件化基础设施。

**一个简单的注册表**

```python title="BackendRegistry：最简单的注册表"
from collections.abc import Callable
from typing import Any


class BackendRegistry:
    def __init__(self) -> None:
        self._factories: dict[
            str,
            Callable[..., Any],
        ] = {}

    def register(
        self,
        name: str,
        factory: Callable[..., Any],
    ) -> None:
        if name in self._factories:
            raise ValueError(f"backend already registered: {name}")

        self._factories[name] = factory

    def create(self, name: str, **kwargs: Any) -> Any:
        try:
            factory = self._factories[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._factories))
            raise ValueError(
                f"unknown backend {name!r}; "
                f"available: {available}"
            ) from exc

        return factory(**kwargs)
```

定义统一接口：

```python title="InferenceBackend 协议定义统一接口"
from typing import Protocol


class InferenceBackend(Protocol):
    async def infer(self, request: dict) -> dict:
        ...
```

注册具体实现：

```python title="TorchBackend 与 TensorRTBackend 注册进注册表"
class TorchBackend:
    def __init__(self, model_path: str) -> None:
        self.model_path = model_path

    async def infer(self, request: dict) -> dict:
        return {"backend": "torch", "result": request}


registry = BackendRegistry()
registry.register("torch", TorchBackend)

backend = registry.create(
    "torch",
    model_path="/models/demo",
)
```

核心代码只依赖注册表和协议，而不依赖具体后端。

**用装饰器完成注册**

```python title="用 register_backend 装饰器完成注册"
registry = BackendRegistry()


def register_backend(name: str):
    def decorator(factory):
        registry.register(name, factory)
        return factory

    return decorator


@register_backend("torch")
class TorchBackend:
    ...
```

这种写法简洁，但有一个前提：

> 装饰器只有在定义它的模块被导入时才会执行。

如果插件模块没有被导入，注册动作就不会发生。

这也是许多“明明写了注册装饰器，但运行时找不到组件”问题的根源。

**装饰器注册与 `__init_subclass__` 注册的取舍**

装饰器注册和 `__init_subclass__` 注册（第四章 §4）都能做到"定义即注册"，选择标准是**插件之间有没有共同基类**。

**装饰器注册**

```python title='装饰器注册：@LOADERS.register("onnx")'
@LOADERS.register("onnx")
class ONNXLoader:
    ...
```

- 可以注册类、函数和任意对象；
- 不要求插件继承任何基类，第三方实现更自由；
- 同一个类可以注册进多个注册表（既是 loader 又是 exporter）；
- 注册表与继承体系完全解耦。

**`__init_subclass__` 注册**

```python title="__init_subclass__ 注册：基类关键字参数"
class ONNXLoader(ModelLoader, format_name="onnx"):
    ...
```

- 注册逻辑集中在基类，插件侧只需一行声明；
- 可以在子类创建时顺带做结构校验（必需的类属性、必需的方法）；
- 天然表达"这一族组件"的归属关系；
- 但插件必须继承你的基类——这对第三方是一种侵入。

| | 装饰器 | `__init_subclass__` |
|---|---|---|
| 可注册对象 | 类、函数、实例 | 只能是子类 |
| 触发时机 | 执行定义后应用装饰器时 | `type.__new__` 创建子类时，早于类装饰器 |
| 谁保存并消费结果 | 注册表保存引用，工厂按名字取实现 | 基类维护注册表，工厂按名字取子类 |
| 对插件的侵入 | 无（加一行装饰） | 必须继承基类 |
| 结构校验时机 | 可在装饰器中显式实现 | 可在钩子中显式实现 |
| 注册进多个注册表 | 容易 | 困难 |
| 适合 | 开放式扩展、异构组件 | 强约束的同族组件 |

Table: 装饰器注册与 __init_subclass__ 注册的对比

经验判断：**面向第三方的扩展点用装饰器，内部同族组件用 `__init_subclass__`。**

但两者都依赖同一件事——模块必须被导入过，这就是下一节的主题。

### 3. 插件发现机制

注册表有一个前提：

> 注册代码必须被执行。而在 Python 里，"被执行"等价于"所属模块被导入过"。

装饰器在模块导入时才运行，`__init_subclass__` 在子类定义时才触发。如果插件模块从未被导入，注册表就是空的——这是"明明写了注册装饰器，运行时却找不到组件"这类问题的唯一根源。

所以插件系统必须显式回答一个问题：**谁负责导入插件模块？** 有三种答案。

**显式导入**

最简单的做法是在一个集中的位置手工导入：

```python title="显式导入：集中手工 import 插件模块"
# my_project/plugins/__init__.py
def load_builtin_plugins() -> None:
    from my_project.plugins import onnx_loader      # noqa: F401
    from my_project.plugins import tensorrt_loader  # noqa: F401
```

优点是完全可控：导入顺序确定、失败点明确、断点好打、`grep` 就能查到调用关系。缺点是每加一个插件都要改这份列表，而且第三方插件无法通过这种方式接入。

一个在 AI-Infra 里很实用的变体是让导入失败可容忍，因为不同机器的硬件依赖不同：

```python title="容忍 ImportError 的可选插件加载"
import importlib
import logging

logger = logging.getLogger(__name__)

OPTIONAL_PLUGINS = (
    "my_project.plugins.onnx_loader",
    "my_project.plugins.tensorrt_loader",
)


def load_builtin_plugins() -> None:
    for module_name in OPTIONAL_PLUGINS:
        try:
            importlib.import_module(module_name)
        except ImportError as exc:
            # 没装 TensorRT 的 CPU 机器不该因此起不来
            logger.warning("plugin %s unavailable: %s", module_name, exc)
```

注意这里只放过 `ImportError`。插件模块里真正的逻辑错误（`TypeError`、重名注册）应该继续抛出——插件加载的失败分级在第十章 §5 展开。

**包扫描：`pkgutil.iter_modules`**

如果插件都在同一个包下，可以让系统自己扫描：

```python title="pkgutil.iter_modules 扫描包下所有插件"
import importlib
import pkgutil
from types import ModuleType


def load_plugins(package: ModuleType) -> list[str]:
    loaded: list[str] = []

    for module_info in pkgutil.iter_modules(package.__path__):
        if module_info.name.startswith("_"):
            continue

        module_name = f"{package.__name__}.{module_info.name}"
        importlib.import_module(module_name)
        loaded.append(module_name)

    return loaded
```

`pkgutil.iter_modules()` 只列出包的**直接**子模块。需要递归子包时用 `pkgutil.walk_packages()`，但要注意它必须**导入中间包**才能继续往下走，副作用比前者大得多。

包扫描省掉了维护导入列表的负担，代价是引入几个新问题：

- **导入顺序不确定**：`iter_modules()` 的顺序取决于文件系统，插件之间有依赖时会踩坑；
- **失败面变大**：任何一个子模块导入出错都会中断整个扫描，需要逐个 `try`；
- **副作用不可控**：你不再清楚启动时到底执行了哪些顶层代码；
- **对打包不友好**：`__path__` 在 zip 包、PyInstaller 单文件、某些 namespace package 布局下行为不一致。

所以包扫描适合"插件数量多、都在自己仓库里、且彼此独立"的场景，不适合作为对外的扩展点。

**入口点：面向发行包的插件发现**

如果插件需要独立发布，可以使用 Python 包的入口点机制。

插件包声明入口点：

```toml title="pyproject.toml 里声明 entry-points"
[project.entry-points."my_ai.backends"]
torch = "my_package.torch_backend:TorchBackend"
tensorrt = "my_package.trt_backend:TensorRTBackend"
```

主程序发现插件：

```python title="用 importlib.metadata.entry_points 发现后端"
from importlib.metadata import entry_points


def discover_backends() -> dict[str, object]:
    discovered: dict[str, object] = {}

    for entry_point in entry_points(
        group="my_ai.backends"
    ):
        discovered[entry_point.name] = entry_point.load()

    return discovered
```

这两段代码分属两个包，中间靠安装时写下的元数据连起来——主程序从头到尾没有写过 `my_package` 这个名字：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 470}}}%%
%% 图：入口点从声明到加载：插件包的 pyproject.toml → 安装后的 entry_points.txt → 主程序按 group 读取并导入
flowchart TB
    A["<b>插件包 pyproject.toml</b><br/>#91;project.entry-points.#quot;my_ai.backends#quot;#93;<br/>torch = #quot;my_package.torch_backend:TorchBackend#quot;"] -- "pip install 插件包" --> B["<b>site-packages/my_package-1.0.dist-info/entry_points.txt</b><br/>同样的 group、名字和 module:object 字符串"]
    B -- "entry_points(group='my_ai.backends')<br/>只读元数据，不导入任何模块" --> C["<b>EntryPoint 对象</b><br/>• name='torch'<br/>• value='my_package.torch_backend:TorchBackend'"]
    C -- "entry_point.load()" --> D["<b>import my_package.torch_backend</b><br/>执行模块顶层代码，再 getattr 取出 TorchBackend"]
    D --> E["<b>discovered['torch'] = TorchBackend</b>"]
```

这里的 `entry_points(group=...)` 选择接口需要 Python 3.10+。它读取当前环境可发现的发行包元数据（常见于 `dist-info`），不导入插件模块；扫描仍有成本，宜在启动时执行。真正的导入发生在 `load()`：模块若尚未导入，会执行顶层代码；若已在 `sys.modules`，通常复用已有模块。下面的 `LazyPlugin` 把这一步推迟到第一次使用。

> [!NOTE] 与 Java 对照：注册表、入口点与服务发现
> Spring 的 `BeanDefinition` 保存组件创建所需的元数据，Python 注册表常直接保存类或工厂引用，均由后续装配代码消费，但简单字典没有 Spring 的容器生命周期。Java `ServiceLoader` 与 Python 入口点都能从已部署包发现提供者；声明格式、加载行为与接口约束不同，入口点的 `load()` 也不会自动验证返回对象符合协议。

入口点适合：

- 插件独立打包；
- 插件由不同团队维护；
- 运行时根据已安装包自动发现扩展；
- 构建可插拔的 CLI、存储后端和模型后端。

> 同一套入口点机制还用于声明命令行入口（`[project.scripts]`）。`pyproject.toml` 的完整配置与包的构建发布流程，见[《Python 项目工程化与生产交付》](/python-engineering-and-production-delivery.html)。

但使用入口点时要注意：

- 依赖包必须安装在当前环境；
- 插件加载可能执行导入级别代码；
- 插件版本需要兼容核心接口；
- 不能只验证“名称存在”，还要验证实际对象符合协议；
- 启动阶段加载过多插件会增加服务启动时间。

对于大型服务，可以采用延迟加载：

```python title="LazyPlugin：入口点延迟到首次使用才加载"
class LazyPlugin:
    def __init__(self, entry_point) -> None:
        self.entry_point = entry_point
        self._loaded = None

    def load(self):
        if self._loaded is None:
            self._loaded = self.entry_point.load()
        return self._loaded
```

**三种发现方式的对比**

三种方式并不互斥。成熟系统通常同时用两种：内置插件走显式导入（可控），第三方插件走入口点（免改代码）。

| 维度 | 显式导入 | 包扫描 | 入口点 |
|---|---|---|---|
| 谁能加插件 | 只有你 | 只有你 | 任何人，装个包即可 |
| 是否要改核心代码 | 要 | 不要 | 不要 |
| 插件是否需独立打包 | 不需要 | 不需要 | **需要** |
| 导入顺序 | 完全可控 | 不确定 | 不确定 |
| 启动成本 | 最低 | 与模块数成正比 | 读包元数据，可懒加载 |
| 失败定位 | 最容易 | 较难 | 较难（跨包） |
| 适合 | 内置组件 | 自有仓库内的大量插件 | 对外开放的扩展点 |

Table: 三种插件发现机制的对比

选择顺序建议：**默认用显式导入；插件多到列表难维护时引入包扫描；需要让别人扩展时才上入口点。** 不要一上来就用最灵活的那个。

### 4. 契约保障：启动阶段验证插件接口

契约是插件系统里最容易被跳过、却最不该跳过的一环。注册表和发现机制解决的是"能不能找到实现"，契约解决的是"找到的东西能不能用"——尤其当实现来自动态导入、核心代码从未见过它的时候。

它同时需要静态和运行时两种手段：`Protocol` 在开发阶段约束实现，`inspect` 在插件加载阶段确认实际对象结构。

> `Protocol`、类型标注和运行时校验的详细机制，参见[《Python 类型系统》上中两篇](/python-type-expression-and-the-typing-toolbox.html)。

反射提供运行时访问和操作能力，类型系统提供开发阶段约束。二者并不是互相替代，而是互相补充。

例如，插件加载后可以先进行运行时检查：

```python title="load_backend 在加载后做 hasattr 与协议检查"
from typing import cast


def load_backend(obj: object) -> InferenceBackend:
    if not hasattr(obj, "infer"):
        raise TypeError("backend must provide infer()")

    return cast(InferenceBackend, obj)
```

但仅使用 `hasattr()` 还不够。更完整的校验可以检查：

```python title="validate_backend：用 inspect 检查 infer 的签名与是否为协程"
import inspect


def validate_backend(backend_cls: type) -> None:
    infer = getattr(backend_cls, "infer", None)

    if infer is None or not callable(infer):
        raise TypeError("backend must define infer()")

    if not inspect.iscoroutinefunction(infer):
        raise TypeError("infer() must be an async function")

    signature = inspect.signature(infer)

    if "request" not in signature.parameters:
        raise TypeError(
            "infer() must accept request parameter"
        )

    try:
        signature.bind(object(), request={})
    except TypeError as exc:
        raise TypeError("infer() must support infer(self, request=...)") from exc
```

这里约定插件提供普通实例方法 `async def infer(self, request)`，由系统以关键字传入 `request`。`bind()` 只验证调用形状，不调用插件、不检查参数类型和返回值；返回 awaitable 的同步包装器也不在这个简化契约内。上面的 `cast()` 只影响静态检查，不提供额外运行时保障。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：插件启动阶段的契约检查与发布边界
flowchart TB
    A[发现入口点或模块名] --> B[导入并取得候选类]
    B --> C["<b>契约检查</b><br/>• 检查 infer 是否为异步方法<br/>• 用 Signature.bind 验证调用形状"]
    C --> D{契约是否满足}
    D -- 是 --> E["<b>写入可用注册表</b><br/>供工厂实例化"]
    D -- 否 --> F["<b>拒绝候选并记录原因</b><br/>必需插件失败则终止启动"]
```

- 装饰器可能在导入期间先登记候选；候选注册表不等于已验证的可用清单。
- 调用形状通过后，仍需初始化和集成测试确认真实行为。
- 不可信插件在导入时就能执行代码，契约检查不是沙箱。

类型检查工具则可以在开发阶段发现：

- 方法参数不匹配；
- 返回值类型不匹配；
- 异步接口被错误实现为同步接口；
- 插件没有实现协议所要求的方法。

推荐的组合方式是：

1. Protocol / 类型标注
2. 开发阶段检查
3. 反射 / 运行时校验
4. 插件加载时检查
5. 集成测试
6. 真实行为检查

### 5. 声明式收集与能力声明

声明式收集是契约的补充：契约规定"必须有哪些方法"，声明式收集则读取"这个实现声明了哪些能力和元数据"。

很多 AI-Infra 框架采用声明式写法：

```python title="ModelSpec 的声明式能力与元数据"
class ModelSpec:
    inputs = ["input_ids", "attention_mask"]
    outputs = ["logits"]
    supports_streaming = True
```

框架在启动时通过反射读取这些声明：

```python title="框架启动时用 getattr 读取 ModelSpec 声明"
def inspect_model_spec(spec_cls: type) -> dict[str, object]:
    return {
        "inputs": getattr(spec_cls, "inputs", []),
        "outputs": getattr(spec_cls, "outputs", []),
        "supports_streaming": getattr(
            spec_cls,
            "supports_streaming",
            False,
        ),
    }
```

这种方式能够减少重复代码，但要注意“声明”和“实际行为”可能不一致。

例如，插件声明支持流式输出，却在运行时返回完整结果。为避免配置漂移，应该：

- 在启动阶段验证声明；
- 在测试中验证能力；
- 在运行时对关键行为增加断言；
- 使用协议和类型标注表达接口；
- 将能力声明纳入版本兼容检查。

声明式设计的原则是：

> 静态声明用于发现和调度，运行时验证用于保证正确性。

### 6. 插件系统的正式边界

一个可靠的插件系统至少需要定义以下内容：

**插件身份**

插件使用稳定名称或唯一标识：

- backend.torch
- scheduler.priority
- storage.s3

名称应避免与内部模块路径强绑定。

**插件接口**

接口可以使用 `Protocol` 表达：

```python title="SchedulerPlugin 协议定义插件接口"
from typing import Protocol


class SchedulerPlugin(Protocol):
    def submit(self, task: dict) -> str:
        ...

    def cancel(self, task_id: str) -> None:
        ...

    def status(self, task_id: str) -> str:
        ...
```

**插件配置**

配置应该明确区分：

- 插件名称；
- 插件版本；
- 插件参数；
- 运行时资源；
- 可选能力。

例如：

```python title="插件配置：name 与 options"
config = {
    "name": "priority",
    "options": {
        "max_pending": 1000,
        "default_priority": 10,
    },
}
```

**生命周期**

插件不仅有创建，还有启动、停止和销毁：

```python title="LifecyclePlugin 协议：start、stop、close"
from typing import Protocol


class LifecyclePlugin(Protocol):
    async def start(self) -> None:
        ...

    async def stop(self) -> None:
        ...
```

**能力声明**

不同后端支持的能力可能不同：

```python title="BackendCapabilities 能力声明"
class BackendCapabilities:
    supports_streaming: bool
    supports_batching: bool
    supports_cancellation: bool
```

调度器不应该通过 `hasattr()` 到处猜测插件能力，而应使用显式能力声明。

### 7. 插件版本与兼容性

插件系统最容易被忽略的问题之一，是接口演进。

假设核心系统最初定义：

```python title="最初的 Backend 协议只有 infer"
class Backend(Protocol):
    async def infer(self, request: dict) -> dict:
        ...
```

后来增加了：

```python title="后来新增的 health_check"
async def health_check(self) -> bool:
    ...
```

如果直接把新方法变成必需接口，旧插件可能全部无法加载。

一种方式是定义接口版本：

```python title="PluginMetadata 携带 api_version"
from dataclasses import dataclass


@dataclass
class PluginMetadata:
    api_version: str = "2.0"
    plugin_version: str = "1.4.0"
```

加载时检查：

```python title="check_compatibility 校验接口主版本"
def check_compatibility(metadata: PluginMetadata) -> None:
    if metadata.api_version.split(".")[0] != "2":
        raise RuntimeError(
            f"unsupported plugin api: {metadata.api_version}"
        )
```

另一种方式是使用能力协商：

```python title="能力协商：按 supports_streaming 选路径"
if plugin.capabilities.supports_streaming:
    await plugin.stream(request)
else:
    result = await plugin.infer(request)
```

实际工程中应区分三种版本：

1. **插件版本**：插件自身发布版本；
2. **核心框架版本**：主系统版本；
3. **插件 API 版本**：双方约定的接口版本。

插件版本升级，不一定意味着 API 版本升级；核心框架升级，也不一定破坏插件 API。

### 8. 热加载与动态更新

某些系统希望在不重启主服务的情况下加载新插件或更新策略。

热加载可能包括：

- 动态加载新的模型后端；
- 更新调度规则；
- 替换路由策略；
- 加载新的监控组件。

但热加载比“重新导入模块”复杂得多，因为必须处理：

- 已有请求是否继续使用旧实例；
- 新实例是否已经完成预热；
- 模型权重如何加载；
- 旧实例何时释放显存；
- 插件线程和后台任务如何停止；
- 旧版本连接是否还在使用；
- 更新失败后如何回滚。

一个更可靠的更新流程通常是：

1. 加载新插件
2. 校验接口和配置
3. 初始化资源
4. 执行健康检查
5. 切换路由
6. 等待旧请求完成
7. 销毁旧实例

这实际上类似于蓝绿发布，而不是简单的 `importlib.reload()`。

`importlib.reload()` 只会重新执行模块代码，并不能自动处理：

- 已创建对象；
- 旧类实例；
- 后台线程；
- 网络连接；
- GPU 资源；
- 其他模块持有的引用。

对这里的普通 Python 插件模块，`reload` 会复用模块字典执行顶层代码，重新绑定执行到的名字；新源码未定义的旧名字仍可能残留。外部持有的旧类、旧函数和旧实例不会自动更新，但旧函数读取模块全局变量时可能看到新值。下面区分两条路径：没有注册冲突时，模块名可以绑定到新类；若 `@register_backend("torch")` 拒绝重名，装饰器会抛错，类名的最终绑定不会完成，整个重载也不成功。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：importlib.reload 之后谁指向新类、谁还指向旧类
flowchart TB
    M["<b>reload 模块</b><br/>• 模块字典保留<br/>• 顶层代码重新执行"] --> NEW["创建新的 TorchBackend 类"]
    NEW --> CHECK{注册装饰器是否成功}
    CHECK -- 无冲突 --> BOUND["模块名字绑定到新类"]
    CHECK -- 拒绝重名 --> ERR["<b>抛 ValueError，reload 失败</b><br/>模块类名仍指向旧类"]
    subgraph KEEP["不会自动更新的外部引用"]
        direction TB
        INST["<b>reload 之前创建的实例</b><br/>backend.__class__"] ~~~ OTHER["<b>别的模块里</b><br/>from plugins.torch_backend import TorchBackend"] ~~~ REG["<b>registry._factories['torch']</b><br/>注册表模块没有被重载"]
    end
    KEEP --> OLD["<b>旧的 TorchBackend 类</b><br/>reload 之前那一次执行创建的"]
```

成功绑定新类后，旧实例的类身份不变，`isinstance(backend, plugins.torch_backend.TorchBackend)` 可能变成 `False`；外部注册表是否更新取决于注册逻辑。拒绝重名时则先发生重载异常，之前已执行的模块赋值也不会自动回滚。两种路径都需要显式创建、校验、切换和销毁实例——这已经是生命周期管理，而不是模块重载。

因此，生产系统应优先设计显式的插件生命周期，而不是依赖模块重载。

### 9. 一个可维护的插件架构示例

```text title="插件架构示例的目录结构"
ai_infra/
├── core/
│   ├── protocol.py
│   ├── registry.py
│   └── lifecycle.py
├── backends/
│   ├── torch_backend.py
│   └── tensorrt_backend.py
├── discovery/
│   └── entrypoints.py
└── service/
    └── server.py
```

接口定义：

```python title="core/protocol.py：InferenceBackend 协议"
# core/protocol.py
from typing import Protocol


class InferenceBackend(Protocol):
    name: str

    async def start(self) -> None:
        ...

    async def infer(self, request: dict) -> dict:
        ...

    async def stop(self) -> None:
        ...
```

注册表：

```python title="core/registry.py：带生命周期的 Registry"
# core/registry.py
from collections.abc import Callable
from typing import Any


class Registry:
    def __init__(self) -> None:
        self._items: dict[str, Callable[..., Any]] = {}

    def register(
        self,
        name: str,
        factory: Callable[..., Any],
    ) -> None:
        if name in self._items:
            raise ValueError(f"duplicate plugin: {name}")

        self._items[name] = factory

    def get(self, name: str) -> Callable[..., Any]:
        try:
            return self._items[name]
        except KeyError as exc:
            raise LookupError(
                f"plugin not found: {name}"
            ) from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))
```

具体插件：

```python title="backends/torch_backend.py：一个具体插件"
# backends/torch_backend.py
class TorchBackend:
    name = "torch"

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path

    async def start(self) -> None:
        # 加载模型和初始化资源
        pass

    async def infer(self, request: dict) -> dict:
        return {
            "backend": self.name,
            "request": request,
        }

    async def stop(self) -> None:
        # 释放模型和设备资源
        pass
```

服务启动流程：

```python title="start_backend：从注册表取工厂、创建、启动"
async def start_backend(
    registry: Registry,
    name: str,
    config: dict,
) -> InferenceBackend:
    backend_factory = registry.get(name)
    backend = backend_factory(**config)

    await backend.start()
    return backend
```

这个结构将几个概念分开：

- `Protocol` 描述能力；
- `Registry` 管理发现；
- 插件实现具体功能；
- 生命周期由服务统一管理；
- 核心服务不依赖具体后端细节。

## 八、应用二：路由与请求分发

路由分发和插件化解决的是同一个问题——**名字到实现的映射**——只是 key 的空间从"插件名"换成了 `(method, path)`。但是路由分发比插件系统多了一个约束：**它在热路径上**：插件加载一辈子只发生一次，路由分发每条请求都要走一遍。刚好就是前面的边界原则在高频场景下的具体落地：**动态机制只负责在启动时"选择"，不负责在运行时"执行"。**

### 1. 场景需求

一个模型服务通常要根据请求内容分发到不同处理逻辑：

- `GET /v1/models` 查询可用模型；
- `POST /v1/chat/completions` 对话生成；
- `POST /v1/embeddings` 向量化；
- `POST /v2/generate` 新版本接口；
- 同一路径下再根据模型名选择不同后端或不同权重版本。

如果分发逻辑全写成条件分支：

```python title="条件分支写成的 dispatch"
def dispatch(path: str, request: dict) -> dict:
    if path == "/v1/chat/completions":
        return chat_completion(request)
    elif path == "/v1/embeddings":
        return embeddings(request)
    elif path == "/v1/models":
        return list_models(request)
    ...
```

问题和第七章的 `create_loader` 一模一样：接口一多，分发层就变成新的"上帝模块"。而且还多了一个坏处——每个 handler 都被迫接收一个无类型的 `dict`，参数校验散落在各个函数内部。

### 2. 基于注册表的动态路由

换成注册表，写法和第七章 §2 的插件注册表几乎一样，只是 key 变成了二元组：

```python title="ROUTES 注册表与 route 装饰器：重名时报出两处位置"
from collections.abc import Callable
from typing import Any

Handler = Callable[..., Any]

ROUTES: dict[tuple[str, str], Handler] = {}


def route(path: str, method: str = "GET") -> Callable[[Handler], Handler]:
    def decorator(handler: Handler) -> Handler:
        key = (method.upper(), path)

        if key in ROUTES:
            existing = ROUTES[key]
            raise ValueError(
                f"duplicate route {method.upper()} {path}: "
                f"{existing.__module__}.{existing.__qualname__} "
                f"vs {handler.__module__}.{handler.__qualname__}"
            )

        ROUTES[key] = handler
        return handler

    return decorator
```

注意报错信息里带上了两个冲突 handler 的完整位置。路由重名是最难查的一类问题——两个模块各注册了同一个路径，谁先被导入谁生效——报错时不给出位置，排查成本会高一个数量级。

处理函数用普通的 Python 参数声明，而不是接收 `dict`：

```python title="用普通参数声明的 handler：list_models 与 chat_completion"
@route("/v1/models", method="GET")
def list_models() -> dict:
    return {"data": ["model-a", "model-b"]}


@route("/v1/chat/completions", method="POST")
def chat_completion(
    model: str,
    messages: list[dict],
    max_tokens: int = 128,
    temperature: float = 0.7,
    stream: bool = False,
) -> dict:
    ...
```

**handler 的签名本身就是这个接口的参数契约**，下一节让框架去读取这份契约。

### 3. 利用签名自动绑定请求参数

有了签名，就可以自动把请求体绑定到参数上，不用在每个 handler 里反复 `request.get(...)`。

一个正确的绑定器必须处理**参数种类**，这是最容易写错的地方：

```python title="build_binder：按签名把请求体绑定到参数"
import inspect
from collections.abc import Callable
from typing import Any


def build_binder(handler: Callable[..., Any]):
    """启动阶段调用一次，返回一个只做字典查找的绑定函数。"""
    signature = inspect.signature(handler)

    required: list[str] = []
    optional: list[str] = []
    accepts_extra = False

    for name, parameter in signature.parameters.items():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            accepts_extra = True   # **kwargs：额外字段原样透传
            continue
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            raise TypeError("route handlers must not declare *args")
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            raise TypeError("route handlers must not use positional-only parameters")
        if parameter.default is inspect.Parameter.empty:
            required.append(name)
        else:
            optional.append(name)

    known = frozenset(required) | frozenset(optional)

    def bind(request: dict) -> dict:
        missing = [name for name in required if name not in request]
        if missing:
            raise ValueError(f"缺少必要参数: {', '.join(missing)}")

        arguments = {name: request[name] for name in required}
        arguments.update(
            (name, request[name]) for name in optional if name in request
        )

        if accepts_extra:
            arguments.update(
                (k, v) for k, v in request.items() if k not in known
            )

        return arguments

    return bind
```

三个容易踩的坑：

1. **`**kwargs` 的 `default` 也是 `empty`**。如果只用 `default is empty` 判断必填，任何带 `**kwargs` 的 handler 都会被误报"缺少参数 kwargs"。必须先看 `parameter.kind`。
2. **缺失参数要一次报全**。逐个 `raise` 会让客户端来回试错，一次返回全部缺失字段的体验完全不同。
3. **`inspect.signature()` 只能调一次**。它是微秒级操作（第十章 §1 有实测数据），放在请求路径上是纯浪费。

把绑定器和 handler 打包成一条"编译好"的路由：

```python title="CompiledRoute：签名分析只在构造时发生一次"
class CompiledRoute:
    __slots__ = ("handler", "bind")

    def __init__(self, handler: Callable[..., Any]) -> None:
        self.handler = handler
        self.bind = build_binder(handler)   # 签名分析只发生在这里

    def invoke(self, request: dict) -> Any:
        return self.handler(**self.bind(request))


# 启动阶段一次性编译
COMPILED_ROUTES: dict[tuple[str, str], CompiledRoute] = {
    key: CompiledRoute(handler) for key, handler in ROUTES.items()
}


def dispatch(method: str, path: str, request: dict) -> Any:
    route = COMPILED_ROUTES.get((method.upper(), path))

    if route is None:
        raise LookupError(f"未找到路由: {method} {path}")

    return route.invoke(request)   # 一次字典查找 + 一次字典构造
```

请求路径只查路由表、绑定当前请求参数并调用 handler，不再分析函数签名。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：路由签名到请求参数绑定器的两阶段处理
flowchart TB
    A[启动时注册 handler] --> B[inspect.signature 分析参数]
    B --> C["<b>生成 bind 闭包</b><br/>保存必填名、可选名与额外字段策略"]
    C --> D["<b>CompiledRoute</b><br/>• 保存 handler 和 bind<br/>• 写入路由表"]
    E[请求到达：method / path / body] --> F[查路由表]
    D --> F
    F --> G[bind 检查缺失字段并构造 kwargs]
    G --> H[handler 接收关键字参数]
```

- `Signature` 的分析在启动期完成；参数值的检查仍随每个请求执行。
- 缺失的可选参数不写入 kwargs，由 Python 调用时使用函数默认值。
- 这个绑定器只支持关键字调用，启动时拒绝仅限位置参数与 `*args`，也不根据注解自动转换类型。

> [!NOTE] 与 Java 对照：路由注册与参数解析
> Spring 扫描 `@RequestMapping` 等注解建立映射，再由参数解析器处理请求；这里的 `@route` 在模块执行时登记函数，`build_binder` 在启动时生成绑定闭包。两边都把元数据分析提前，但本例不具备 Spring 的请求来源解析、转换、校验与依赖注入能力。

> FastAPI 也采用类似的预分析思路：路由注册时分析 handler 签名与依赖关系，在 `APIRoute` 中保存 `Dependant` 等结构；请求到来后仍要解析输入、求解依赖并执行校验。Pydantic 通常预建校验器，也支持延迟构建等配置。可借鉴的是提前分析稳定元数据，而不是把本例当成框架的完整实现。

如果还需要类型转换和校验，不要自己写——把绑定结果交给 Pydantic：

```python title="把绑定结果交给 Pydantic 的 TypeAdapter 校验"
from pydantic import TypeAdapter

adapter = TypeAdapter(ChatRequest)   # 启动阶段构造，内部会编译校验器
payload = adapter.validate_python(request)
```

> 用类型标注驱动运行时校验的完整做法，见[《类型系统（上）》](/python-type-expression-and-the-typing-toolbox.html)。

### 4. `getattr` 与映射表的选择

另一种常见的路由写法是靠命名约定，用 `getattr` 拼出方法名：

```python title="靠命名约定用 getattr 拼方法名的 APIHandler"
class APIHandler:
    def handle_models(self, request: dict) -> dict:
        ...

    def handle_chat(self, request: dict) -> dict:
        ...


def dispatch(action: str, request: dict):
    handler = APIHandler()
    method = getattr(handler, f"handle_{action}")   # 危险
    return method(request)
```

这种写法在处理器结构稳定、命名规则严格时能用，但有一个致命问题：**`action` 来自请求，等于把方法名的一部分交给了外部输入。**

```python title="action 来自请求：chat.__globals__ 会走到哪里"
dispatch("chat", req)             # 正常
dispatch("models", req)           # 正常
dispatch("chat.__globals__", req) # 这次 getattr 会走到哪里？
```

即使 `handle_` 前缀挡住了大部分情况，这仍然是一个由用户输入拼接出来的属性名。正确做法是显式映射表：

```python title="显式映射表 HANDLERS 替代 getattr 拼名"
HANDLERS: dict[str, Handler] = {
    "models": handle_models,
    "chat": handle_chat,
}


def dispatch(action: str, request: dict):
    try:
        handler = HANDLERS[action]
    except KeyError as exc:
        raise LookupError(
            f"unknown action {action!r}; "
            f"available: {', '.join(sorted(HANDLERS))}"
        ) from exc

    return handler(request)
```

映射表相比动态属性名的优势：

- **安全**：外部输入只能命中白名单里的 key；
- **可读**：所有路由一目了然，不需要在脑子里做字符串拼接；
- **可静态分析**：类型检查器知道 `HANDLERS` 的值类型，改名重构能被追踪；
- **可审计**：能直接 dump 出全部路由（第十章 §6）；
- **报错友好**：能列出可用项。

一条通用规则，对插件系统同样适用：**用户输入可以决定"选哪个名字"，但不能决定"名字长什么样"。** 前者是查表，后者是代码注入的入口。这一点在第十章 §4 会从安全角度再讲一次。

### 5. 热路径优化：路由解析的扁平化

路由是全系统最热的一段代码，下面六条优化做的是同一件事：把动态操作往启动阶段推。

**① 启动时完成路由构建**

不要在请求阶段扫描模块、检查装饰器或构造 handler 实例。上面的 `COMPILED_ROUTES` 就是为此存在。

**② 缓存签名与绑定器**

`inspect.signature()` 一次约 3.7 微秒（第十章 §1 实测），是直接属性访问的数百倍。它只应该出现在 `CompiledRoute.__init__` 里。

**③ 启动时绑定依赖**

如果 handler 需要模型、tokenizer 或缓存客户端，用闭包在启动时装配好，而不是每次请求去容器里查：

```python title="用闭包在启动时装配好模型与 tokenizer"
def build_generate_handler(model, tokenizer):
    def handler(prompt: str, max_tokens: int = 128) -> dict:
        inputs = tokenizer(prompt)
        return model.generate(inputs, max_tokens=max_tokens)

    return handler


ROUTES[("POST", "/v1/generate")] = build_generate_handler(model, tokenizer)
```

**④ 版本路由提前展开**

不要在请求里解析版本规则，把版本变成 key 的一部分：

```python title="版本作为 key 提前展开的 VERSIONED_ROUTES"
VERSIONED_ROUTES = {
    ("v1", "chat"): chat_v1,
    ("v2", "chat"): chat_v2,
}
```

**⑤ 用 `__slots__` 压缩热路径对象**

`CompiledRoute`、请求上下文这类每请求都要创建或频繁访问的小对象，`__slots__` 能同时省内存和属性查找时间。

> 属性访问的底层代价与 `__slots__` 的收益量级，见[《Python 内存管理与优化》](/python-memory-management-and-optimization.html)。

**⑥ 动态机制只负责"选择"，不负责"执行"**

这是前五条的总纲。动态路由的目标是**尽快找到那个最终函数**，而不是让整个请求处理过程都待在动态状态里。一旦拿到 handler，后面就应该是完全普通、可被类型检查、可被 profiler 看清的 Python 代码。

## 九、其他综合应用案例

插件化和路由分发之外，同一套机制还支撑着这些场景：

| 应用领域 | 核心机制 | 作用 | 真实例子 |
|---|---|---|---|
| 模型 / 后端加载 | 注册表 + 动态导入 | 按格式名选择加载后端 | transformers 的 `CONFIG_MAPPING`、vLLM 的 `_ModelRegistry` |
| API 路由 | 路由注册 + 签名绑定 | 请求映射到处理函数 | FastAPI 的 `APIRoute` / `Dependant` |
| 依赖注入 | 签名反射 + 类型标注 | 自动分析构造参数并装配 | FastAPI 的 `Depends`、Spring 的 `@Autowired` |
| 测试发现 | 动态导入 + 命名约定 | 自动收集并执行用例 | pytest 的 collection、`pluggy` 钩子 |
| 序列化派发 | 注册表 + 类型分发 | 按类型选择编解码器 | `functools.singledispatch`、`json.JSONEncoder.default` |
| 日志配置 | 字符串路径解析 | 配置文件里直接写类名 | `logging.config.dictConfig` 的 `"class"` 字段 |
| 异步任务 | 装饰器 + 队列注册 | 注册任务处理器并跟踪状态 | Celery 的 `@app.task` |
| 指标埋点 | 装饰器 + 描述符 | 自动记录耗时和调用次数 | Prometheus client 的装饰器 |
| 配置系统 | 描述符 + 类型校验 | 字段校验与延迟加载 | Pydantic Settings |
| 事件回调 | 注册表 + 回调查找 | 按事件名触发处理逻辑 | PyTorch 的 hook 机制 |

Table: 动态机制的其他综合应用案例

这些场景表面差别很大，骨架却是同一个：

> 建立一层"名字 → 实现"的可控映射，在启动阶段把它构造好并校验完，在运行阶段只做查表和调用。

这些应用都不是玩具，而是真实的例子：`singledispatch` 和 `dictConfig` 就在标准库里，FastAPI 和 pytest 是各自领域的事实标准。动态机制不是"高级技巧"，它是 Python 生态基础设施的通用构造方式。

## 十、工程决策指南：权衡灵活性与可维护性

动态机制的账单分三类：**性能**（热路径开销）、**可维护性**（调试变难、静态分析失效）和**安全**（不受限的动态执行）。下面六节按"先量化代价、再给出约束"的顺序展开。

### 1. 边界清晰化：反射用于初始化，而非热路径

单次反射调用的开销以几十纳秒计，通常可以忽略。问题出在**它被放进了每请求、每 token 或每算子都要走一遍的路径**。

下面是一组历史量级（CPython 3.9 / Apple Silicon，`timeit` 数据；未附完整机器型号和基准脚本，不能作为可复现的性能承诺）。本文常用的 3.10–3.12 路径需在目标环境重测，尤其 3.11 引入专门化后，不同访问形式的比例也会变化：

| 操作 | 耗时 | 相对直接访问 |
|------|------|-------------|
| `obj.x`（直接属性访问） | ≈ 10 ns | 1× |
| `obj.method`（绑定方法查找） | ≈ 15 ns | 1.5× |
| `getattr(obj, "x")` | ≈ 23 ns | 2.3× |
| `hasattr(obj, "method")` | ≈ 30 ns | 3× |
| `inspect.signature(f)` | ≈ 3700 ns | 约 370× |

Table: 反射操作的耗时量级

`getattr()` 和 `hasattr()` 只是常数倍开销，真正危险的是 `inspect.signature()`——它比一次属性访问慢两个数量级以上，还会构造一批临时对象。`importlib.import_module()` 首次导入更是毫秒级。

```python title="三处典型的热路径反射"
# 1. 每次请求都重新解析路径并导入
async def handle(request):
    backend = load_object(config["backend_path"])   # importlib + getattr
    return await backend().infer(request)

# 2. 每个 token 都做一次能力探测
async for token in stream:
    if hasattr(plugin, "on_token"):                # 每 token 一次 hasattr
        plugin.on_token(token)

# 3. 每次请求都重新校验签名
def dispatch(fn, payload):
    sig = inspect.signature(fn)                    # 微秒级，且可预先计算
    return fn(**{k: payload[k] for k in sig.parameters})
```

核心原则是：**把动态查找上移到初始化阶段，让热路径只做直接调用。**

```python title="Handler 在 __init__ 里一次性固化反射结果"
class Handler:
    def __init__(self, plugin: object) -> None:
        # 启动时一次性解析，反射结果被固化成普通引用
        self._backend = load_object(config["backend_path"])()
        self._on_token = getattr(plugin, "on_token", None)
        self._param_names = tuple(
            inspect.signature(self._backend.infer).parameters
        )

    async def handle(self, request: dict) -> dict:
        # 热路径上没有任何反射
        return await self._backend.infer(request)

    def emit(self, token: str) -> None:
        if self._on_token is not None:  # 只剩一次 None 判断
            self._on_token(token)
```

配套的三条实践：

1. **缓存绑定方法**：`self._on_token = plugin.on_token` 把每次的属性查找降为一次局部变量读取；
2. **用 `functools.lru_cache` 缓存解析结果**：适用于 `load_object()` 这类纯函数式的路径解析；
3. **用 `__slots__` 替代 `__dict__`**：高频创建的小对象（如请求上下文）能同时节省内存和属性访问时间。

这一节讨论的是**热路径**。插件发现、注册和校验发生在启动阶段，那里的反射开销无论多大都不值得优化——恰恰相反，应该把尽可能多的校验挪到启动阶段去做。

> 属性访问的底层代价、`__slots__` 的收益量级，以及热路径的 profiling 方法，见[《Python 内存管理与优化》](/python-memory-management-and-optimization.html)。

### 2. 调试：栈追踪变得晦涩

静态代码里，异常栈是一条可读的调用链。动态代码里，这条链会被装饰器、代理和动态派发切碎。

**例子**：一个三层装饰器包裹的推理函数。

```python title="三层装饰器包裹的 infer 抛异常"
@traced
@retry(times=3)
@measure_async
async def infer(request: dict) -> dict:
    raise ValueError("bad input")
```

抛出的栈里会出现三个都叫 `wrapper` 的帧，来自三个不同模块，而真正的业务帧只有最后一行。如果中间某一层写了 `except Exception: pass`，业务异常会彻底消失——连这条晦涩的栈都看不到。

三个能显著改善的做法。

**① 永远使用 `functools.wraps`**

它会把 `__name__`、`__qualname__`、`__module__`、`__doc__` 和 `__wrapped__` 复制到 wrapper 上。其中 `__wrapped__` 尤其重要——`inspect.signature()` 会自动跟随它拿到原始签名：

```python title="functools.wraps 保留 __name__、签名与 __wrapped__"
import inspect
from functools import wraps


def traced(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    return wrapper


@traced
def infer(request: dict, *, timeout: float = 1.0) -> dict:
    ...


print(infer.__name__)            # infer，而不是 wrapper
print(inspect.signature(infer))  # (request: dict, *, timeout: float = 1.0) -> dict
print(infer.__wrapped__)         # <function infer at 0x...>
```

去掉 `@wraps`，这三行会分别变成 `wrapper`、`(*args, **kwargs)` 和 `AttributeError`。对于依赖签名做校验或依赖注入的框架，后两者是致命的。

**② 用 `raise ... from` 保留因果链**

动态加载失败时，原始异常往往才是有用的那个：

```python title="raise ... from 保留插件加载失败的因果链"
try:
    module = importlib.import_module(module_name)
except ImportError as exc:
    raise PluginLoadError(
        f"cannot load plugin {name!r} from {module_name!r}"
    ) from exc
```

`from exc` 会在栈里保留 "The above exception was the direct cause of..."，丢掉它等于丢掉根因——而动态导入失败的根因（依赖缺失、循环导入、C 扩展版本不匹配）几乎全在被丢掉的那一半里。

**③ 让注册表本身可查询**

动态系统最高频的故障是"组件没找到"。注册表报错时应该直接给出候选集合，而不是抛一个裸 `KeyError`——前面 `BackendRegistry.create()` 中的 `available: ...` 就是为此设计的。此外，启动阶段把已发现插件的完整清单打印一次，能省掉大量事后排查。

> 动态代码的调试手法（`pdb` 断点、`inspect` 现场取证、装饰器层的日志埋点）在[《Python 单元测试、问题定位与调试实践》](/python-unit-testing-troubleshooting-and-debugging.html)中有系统展开。

### 3. 静态分析与 IDE 失效

这是动态性最容易被低估的代价：**类型检查器看不见运行时才生成的东西**。

```python title="三种静态分析失效场景：Any、setattr、动态方法"
# 1. 注册表返回 Any，下游全部丢失类型信息
backend = registry.create("torch")   # -> Any
backend.inferr(request)              # 拼错方法名，pyright 不报错

# 2. setattr 注入的属性，检查器不认识
for name, value in config.items():
    setattr(self, name, value)
self.batch_size                      # error: 属性不存在

# 3. 元类生成的类属性，补全为空
class User(Model):                   # 元类注入了 objects / fields
    name = CharField()

User.objects.filter(...)             # 检查器不知道 objects 存在
```

四种补救手段。

**① 让注册表泛型化**

把协议作为类型参数，类型信息就能从注册表的另一端带出来：

```python title="泛型化的注册表把协议类型带出来"
from typing import Protocol


class InferenceBackend(Protocol):
    async def infer(self, request: dict) -> dict:
        ...


class Registry[T]:  # Python 3.12+ 泛型语法；3.11 及以前用 Generic[T] + TypeVar
    def __init__(self) -> None:
        self._items: dict[str, type[T]] = {}

    def register(self, name: str, factory: type[T]) -> None:
        self._items[name] = factory

    def create(self, name: str, **kwargs: object) -> T:
        return self._items[name](**kwargs)


backends: Registry[InferenceBackend] = Registry()
```

此时 `backends.create("torch")` 的静态类型是 `InferenceBackend` 而不是 `Any`，前面那个 `inferr` 拼写错误会被当场抓住。

**② 用 `Protocol` 而不是鸭子类型**

结构类型让检查器能验证插件实现，即使插件是运行时加载的。这正是第七章 §4 强调契约的原因——契约不只是运行时的护栏，也是静态分析赖以工作的锚点。

**③ 给动态属性写 `.pyi` 存根**

如果某个类的属性确实由元类或 `setattr` 注入，唯一能让检查器和 IDE 理解它的办法是手写存根：

```python title="config.pyi：给动态注入的属性写存根"
# config.pyi
class ServiceConfig:
    batch_size: int
    device: str
    max_tokens: int
```

**④ 接受 `cast()`，但收窄它的作用范围**

`cast()` 是对检查器的单方面承诺：运行时只返回原对象，不做类型校验。它应当紧跟在一次真实的运行时校验之后，而不是散落各处：

```python title="cast 紧跟在运行时校验之后"
validate_backend(type(obj))              # 本文校验器接收插件类
backend = cast(InferenceBackend, obj)    # 之后才向检查器做出承诺
```

> 泛型、`Protocol`、`.pyi` 存根与 `cast()` 的完整机制，见[《类型系统（中）》](/python-type-information-distribution-and-consumption.html)。

### 4. 安全边界：动态能力不能突破信任边界

反射和插件机制本身不是安全问题，但“不受限制的动态执行”会变成安全问题。

需要重点关注：

**任意导入**

不要允许外部用户直接提交：

```text title="不要让用户提交 module:Class 字符串"
some_package.some_module:SomeClass
```

并由服务端直接导入执行。

**任意属性访问**

不要把用户提供的字符串直接交给：

```python title="不要把用户输入直接交给 getattr"
getattr(obj, user_input)
```

如果必须支持动态字段，应建立白名单。

**任意表达式执行**

避免使用：

```python title="避免 eval 与 exec"
eval(expression)
exec(source_code)
```

即使对输入做简单过滤，也很难建立可靠的安全边界。

**插件权限**

第三方插件可能访问：

- 文件系统；
- 网络；
- 环境变量；
- GPU；
- 进程和线程；
- 敏感凭据。

插件系统应明确其信任模型。必要时，可以通过独立进程、容器或更严格的运行时隔离降低风险。

### 5. 故障隔离：插件错误不能拖垮整个服务

插件加载失败在 AI-Infra 里是常态而不是异常：

- 依赖包没装（`import tensorrt` 在纯 CPU 机器上）；
- CUDA 驱动版本不匹配；
- 插件顶层代码抛异常；
- 接口实现不完整；
- 与核心 API 版本不兼容。

关键问题是：**一个插件挂了，服务应该起不来，还是应该降级运行？**

答案取决于插件的等级，所以插件系统必须把这件事显式声明出来：

```python title="按插件等级决定起不来还是降级：PluginLevel 与加载器"
import enum
import importlib
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


class Criticality(enum.Enum):
    REQUIRED = "required"   # 加载失败 -> 拒绝启动
    OPTIONAL = "optional"   # 加载失败 -> 记录并降级


@dataclass
class PluginLoadResult:
    name: str
    criticality: Criticality
    loaded: bool
    error: str | None = None


@dataclass
class PluginLoader:
    results: list[PluginLoadResult] = field(default_factory=list)

    def load(
        self, name: str, module: str, criticality: Criticality
    ) -> None:
        try:
            importlib.import_module(module)
        except Exception as exc:
            if criticality is Criticality.REQUIRED:
                # 核心插件：立刻失败，并保留原始异常链
                raise RuntimeError(
                    f"required plugin {name!r} failed to load"
                ) from exc

            logger.warning("optional plugin %s unavailable: %r", name, exc)
            self.results.append(
                PluginLoadResult(name, criticality, False, repr(exc))
            )
            return

        self.results.append(PluginLoadResult(name, criticality, True))

    def degraded(self) -> list[str]:
        return [r.name for r in self.results if not r.loaded]
```

几个容易做错的地方：

1. **不要用裸 `except: pass`**。可选插件失败必须留下日志和结构化记录，否则"为什么这个功能没生效"会变成无从下手的问题。
2. **核心插件失败要 `raise ... from exc`**。丢掉原始异常链，等于丢掉"到底是依赖缺失还是驱动不匹配"这个唯一有用的信息。
3. **降级状态要能被外部看到**。把 `degraded()` 暴露到健康检查接口里——否则一个副本静默降级，流量照样打进来。
4. **降级不等于静默**。缓存插件加载失败可以继续跑，但应该同时上报一个指标，让告警系统知道当前处于降级状态。

一条边界：**故障隔离只处理"加载失败"，不处理"插件运行时行为异常"。** 后者需要的是超时、熔断和资源限额；如果插件来自不完全可信的第三方，隔离手段应该是独立进程或容器，而不是 `try/except`（见第十章 §4）。

### 6. 可观测性：动态系统必须能够被审计

至少记录：

- 发现了哪些插件；
- 加载了哪个版本；
- 初始化耗时；
- 初始化是否成功；
- 当前使用的实现；
- 插件切换事件；
- 插件关闭是否完成。

没有可观测性的动态系统，出了问题很难定位。

这些信息应该能被主动查询，而不是只存在于启动日志里：

```python title="dump_registry：把注册表导出成可查询的清单"
import inspect


def dump_registry(registry: dict[str, type]) -> list[dict[str, str]]:
    return [
        {
            "name": name,
            "implementation": f"{obj.__module__}.{obj.__qualname__}",
            "source": getattr(
                inspect.getmodule(obj), "__file__", "<unknown>"
            ),
        }
        for name, obj in sorted(registry.items())
    ]
```

三个建议：

1. **启动时打印一次完整清单**，包括插件名、实现类的完整路径、来源文件和版本。这一条日志能省掉的排查时间，远超它占的篇幅。
2. **暴露一个管理端点**（如 `/admin/plugins`、`/admin/routes`），返回上面的结构化结果加降级状态。线上排查"这个副本到底装了什么"时，这比翻日志快得多。
3. **把发现数量做成指标**。插件数或路由数突然变化，通常意味着某个依赖的安装状态变了——这类问题不做成指标几乎不可能被及时发现。

## 十一、附：Java 与 Python 动态机制对照

下表是跨主题速查，不表示一一等价；细节见各章就近对照。`层次`一列区分语言机制与架构决策。

| 层次 | 能力 | Java | Python |
|------|------|------|--------|
| 机制 | 运行时类型查询 | `instanceof`、`Class<?>` | `isinstance()`、`type()` |
| 机制 | 动态属性访问 | `Field.get()` / `Method.invoke()` | `getattr()` / `setattr()` |
| 机制 | 函数签名检查 | `java.lang.reflect.Parameter` | `inspect.signature()` |
| 机制 | 动态创建类 | `java.lang.reflect.Proxy`、字节码生成 | `type()` 三参数调用 |
| 机制 | 属性拦截 | getter/setter、方法代理或字节码增强（边界不同） | 描述符协议（`__get__` / `__set__`） |
| 机制 | 横切关注点 | 注解 + AOP（Spring / AspectJ） | 装饰器 |
| 机制 | 自动注册子类 | 注解处理器（APT）/ SPI | `__init_subclass__` |
| 机制 | 类创建控制 | APT、字节码生成 / 增强、类加载器（阶段不同） | 元类（`__new__` / `__init__`） |
| 机制 | 按名加载实现 | `Class.forName()` + 反射实例化 | `importlib.import_module()` + `getattr()` |
| 架构 | 注册与发现 | `ServiceLoader`（SPI） | 注册表 + `entry_points` |
| 架构 | 接口契约 | `interface`（名义类型） | `Protocol`（结构类型） |
| 架构 | 请求路由 | Servlet 映射、Spring `@RequestMapping` | 路由注册表 + 签名绑定 |
| 架构 | 依赖装配 | Spring `@Autowired` / Guice binding | 签名反射 + 闭包预绑定 |
| 架构 | 插件生命周期 | OSGi Bundle 生命周期 / Spring Bean 回调 | 自定义 `start()` / `stop()` 协议 |
| 架构 | 插件热加载 | OSGi / 自定义 ClassLoader | `importlib.reload()`（有限） |
| 代价 | 安全沙箱 | `SecurityManager` 在 Java 17 弃用、24 永久禁用；现代部署依赖进程 / 容器等隔离 | 无通用的进程内安全沙箱，依赖进程 / 容器隔离 |

Table: Java 与 Python 动态机制对照

## 十二、本文小结

- Python 的动态能力可以按三个维度理解：**反射**是运行时访问和操作已有结构（`getattr`、`inspect`、`__dict__`），**元编程**是把程序结构本身作为处理对象（装饰器、描述符、`__init_subclass__`、元类），**动态加载**是让实现在运行时进入当前环境（`importlib`、入口点）。三者在实现上经常配合使用。
- 元编程机制的侵入性递增：显式注册函数 → 装饰器 → 描述符 → `__init_subclass__` → 元类。选型自上而下，只有上一层确实做不到时才下沉；如果只是"在类定义时做点什么"，`__init_subclass__` 或类装饰器几乎总是比元类更好。
- 全文最核心的一条工程原则是**边界**：动态机制只负责在启动时"选择"，不负责在运行时"执行"——初始化阶段可以动态，热路径必须静态。插件系统的注册、发现与契约校验，路由系统的签名解析与预绑定，都应该在启动期完成。
- 插件化的构建顺序是：注册表（名字到实现的映射）→ 发现机制（显式导入、包扫描、入口点）→ 契约校验（启动阶段验证接口）→ 正式边界（身份、接口、配置、生命周期、能力声明）→ 版本兼容与热加载。
- 路由分发与插件化解决的是同一个问题——名字到实现的映射——但它在热路径上，因此要把 `inspect.signature()` 等反射操作压缩到路由编译期，运行时只做查表。
- 动态机制的账单分三类：性能（热路径开销）、可维护性（栈追踪晦涩、静态分析与 IDE 失效）和安全（任意导入、任意属性访问、任意表达式执行）。用户输入可以决定"选哪个名字"，但不能决定"名字长什么样"；插件错误要有失败分级和故障隔离，动态系统必须能被审计。
- Java 与 Python 都能实现注册、发现和预绑定；具体触发阶段、类型约束与生命周期并不等价。

## 十三、自测

1. “在类定义时自动把子类登记到注册表”，用元类、`__init_subclass__`、类装饰器三种做法哪个最合适？为什么？

   <details markdown="1"><summary>答案</summary>

   `__init_subclass__`：在基类里写一个方法即可，子类无需任何声明，不改变类的类型（元类会）、不需要每个子类都加装饰器；元类只在必须改变类的**创建方式**时才用。侵入性顺序：显式注册 → 装饰器 → 描述符 → `__init_subclass__` → 元类，只有上一层做不到才下沉。

   </details>

2. 插件系统的“发现”有哪三种机制？各在什么场景合适？

   <details markdown="1"><summary>答案</summary>

   显式导入（可控、可审计，插件少时最好）；包扫描（`pkgutil.walk_packages`，同一代码库内的插件）；入口点（`importlib.metadata.entry_points`，第三方 pip 包提供的插件，vLLM 的 platform plugin 用它）。

   </details>

3. 为什么 `inspect.signature()` 不能放在请求路由的热路径上？该放在哪？

   <details markdown="1"><summary>答案</summary>

   它每次调用都要解析函数对象、构造 `Signature` / `Parameter`，微秒到十微秒级，每请求乘上去就是可观开销且不可预测；应在启动的“路由编译期”解析一次、预绑定参数，运行时只做字典查表。原则：动态机制负责启动时“选择”，不负责运行时“执行”。

   </details>

4. 用户输入可以决定什么、不能决定什么？举一个越界的例子。

   <details markdown="1"><summary>答案</summary>

   可以决定“选哪个名字”（在已注册的白名单里查表），不能决定“名字长什么样”——不能拿用户字串去 `importlib.import_module`、`getattr(obj, name)` 或 `eval`。例：`backend = request.args["backend"]; import_module(f"backends.{backend}")` 允许导入任意模块。

   </details>

5. 描述符协议的三个方法是什么？`@property` 与 `nn.Parameter` 的登记各用到了它的哪部分？

   <details markdown="1"><summary>答案</summary>

   `__get__` / `__set__` / `__delete__`；`property` 是一个数据描述符（`__get__` + `__set__`）；`nn.Module` 登记参数不用描述符，而是 `__setattr__` 拦截——两者都是“属性访问被拦截”，一个在描述符层、一个在实例层。

   </details>

[^q0]: 这是反射：`getattr` / `setattr` / `hasattr` 按名字读写属性，`inspect.signature` / `getmembers` 读函数签名与成员，`__dict__` 与 `__class__` 看对象结构，`importlib` 按字符串加载模块。它们都在运行时工作、不需要预先知道类型。详见[第三章](#三python-动态机制工具箱反射运行时访问与操作程序结构)。
[^q1]: 这是元编程，按侵入性递增：装饰器（定义时替换函数或类）、描述符（拦截属性访问）、`__init_subclass__`（子类定义时被调用）、元类（改变类本身的创建方式）；能用上一层解决就不要下沉到下一层。详见[第四章](#四python-动态机制工具箱元编程以程序结构为处理对象)与[第六章](#六关键决策点如何避免滥用动态机制)的决策点。
[^q2]: 插件系统 = 注册表（名字 → 实现）+ 发现（显式导入 / 包扫描 / 入口点）+ 契约校验（启动时验证接口）+ 正式边界（身份、接口、配置、生命周期）；路由分发解决同一个「名字到实现」的问题但在热路径上，所以把 `inspect.signature` 一类反射压缩到启动时的「编译期」，运行时只查表。贯穿的原则：动态机制只在启动时「选择」，热路径必须静态；用户输入能决定「选哪个名字」，不能决定「名字长什么样」。详见[第七](#七应用一组件注册与插件化管理)至[十章](#十工程决策指南权衡灵活性与可维护性)。
