---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（13）：动态机制（上）——反射与类的创建"
subtitle: "Python Dynamic Mechanisms (I): Reflection and Class Creation"
tags: [Python]
catalog: true
updated: 2026-12-29
date: 2026-01-29
---

写一个 FastAPI 接口，只要把参数写在函数签名里：`def chat(model: str, max_tokens: int = 128)`。请求来了，框架自己从 JSON 里取出 `model`，没有传 `max_tokens` 就用 128，缺了 `model` 就返回错误。你没有写一行取参数的代码，框架是怎么知道这个函数要什么的？

另一个常见的写法是 `class TorchBackend(Backend, key="torch"): ...`。只是定义了一个类，没有调用任何函数，它就已经出现在后端列表里了。是谁、在什么时候把它登记进去的？

> **框架怎样读懂一个函数？[^q0] 怎样在类定义的那一刻插手？[^q1]**

## 一、总览

### 1. 两篇共同的问题与分工

动态机制这两篇一起回答一个问题：**框架写在前，你的函数和类写在后，它怎样认识并调用它们？**

FastAPI 发布的时候，还没有你的 `chat` 函数；后端列表写好的时候，也还没有 `TorchBackend`。要认识后来才写的代码，只能等程序运行起来再去读、再去登记。

两篇的分法是：上篇讲单个机制，怎样读懂一个函数、怎样登记一个类；下篇把机制用到真实的场合，后来的代码由别人写、可能有错，怎样接进来又不影响整个服务。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：两篇的全貌：上篇讲怎样认识一个函数和一个类，下篇用它们接入别人写的后端
flowchart TB
    subgraph PA["上篇（本篇）：反射与类的创建"]
        direction TB
        A1["<b>读懂一个函数</b><br/>• 按名字取属性<br/>• 读出参数名、默认值和注解"]
        A2["<b>登记一个类</b><br/>• class 语句执行时插手<br/>• 从四种写法里选最轻的"]
        A3["<b>动态的代价</b><br/>• 调用栈难读<br/>• 检查器看不出拼错的名字"]
        A1 -->|"还想在定义的那一刻插手"| A2
        A2 -->|"灵活性要付出代价"| A3
    end
    subgraph PB["下篇：搭插件系统"]
        direction TB
        B1["<b>接进来</b><br/>• 一张从名字到实现的表<br/>• 由谁来填这张表"]
        B2["<b>保证能用</b><br/>• 启动时检查方法和参数<br/>• 坏了是拒绝启动还是降级"]
        B3["<b>长期运行</b><br/>• 版本与热更新<br/>• 谁有权决定加载什么"]
        B1 -->|"找到了，不等于能用"| B2
        B2 -->|"插件自己会升级"| B3
    end
    A3 -->|"登记的代码来自别人：<br/>可能没装，也可能写错"| B1
    classDef now fill:#fff3e0,stroke:#ef6c00,color:#222
    classDef other fill:#eceff1,stroke:#90a4ae,color:#222
    class A1,A2,A3 now
    class B1,B2,B3 other
```

| 篇 | 讲什么 | 回答什么 |
|---|---|---|
| 上篇（本篇） | 单个机制 | 框架怎样读懂一个函数<br/>怎样在类定义的那一刻登记它 |
| [下篇](/python-dynamic-mechanisms-building-a-plugin-system.html) | 用机制搭插件系统 | 不改核心代码，怎么接入新后端<br/>接入的代码坏了，怎么不拖垮服务 |

Table: 动态机制两篇各回答什么

### 2. 本篇的主线

第一个问题的答案是**反射**：程序在运行时读取函数、类和对象的结构。第二个问题的答案是**类创建时的钩子**：执行 `class` 语句时，Python 会在几个固定的位置调用你写的代码。

本文先分别讲清这两种能力，再比较几种注册写法，然后用反射写一个能用的参数绑定器，最后讲这些机制带来的麻烦。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先学会读结构和在定义时插手，再用到注册和参数绑定上，最后看代价
flowchart TB
    subgraph M["两种能力（第二、三章）"]
        direction TB
        C2["<b>反射：运行时读对象（第二章）</b><br/>• 按名字取属性<br/>• 读函数的签名"]
        C3["<b>类创建时的钩子（第三章）</b><br/>• 一条 class 语句的执行顺序<br/>• __init_subclass__<br/>• 元类"]
        C2 -->|"读懂之后，还想在定义时插手"| C3
    end
    subgraph U["用起来（第四、五章）"]
        direction TB
        C4["<b>四种注册写法怎么选（第四章）</b><br/>• 显式函数、类装饰器<br/>• __init_subclass__、元类"]
        C5["<b>应用：参数绑定器（第五章）</b><br/>• 启动时读签名<br/>• 请求时只查表"]
        C4 -->|"再把反射用到请求上"| C5
    end
    C6["<b>动态机制的代价（第六章）</b><br/>• 调用栈难读<br/>• 类型信息丢失<br/>• 热路径上的反射"]
    C3 -->|"钩子最常用来做注册"| C4
    C5 -->|"灵活性要付出代价"| C6
    classDef m fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef u fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef c fill:#fdecea,stroke:#c62828,color:#222
    class C2,C3 m
    class C4,C5 u
    class C6 c
```

**说明**：

- **反射**：用字符串取属性，用 `inspect.signature` 读出参数名、默认值和注解（[第二章](#二反射运行时读对象)）。
- **类创建时的钩子**：`class` 语句分好几步执行，每一步都有地方可以插手（[第三章](#三类创建时的钩子)）。
- **注册写法**：四种写法都能做到「登记一个实现」，从最简单的开始选（[第四章](#四四种注册写法怎么选)）。
- **参数绑定器**：用几十行代码实现开头的 FastAPI 效果（[第五章](#五应用从函数签名绑定请求参数)）。
- **代价**：报错难读、拼错方法名检查不出来、放错位置会变慢（[第六章](#六动态机制的代价)）。

### 3. 本文的章节安排

| 章 | 主题 | 小节 |
|---|---|---|
| 二 | 反射：运行时读对象 | 1 按名字取属性<br/>2 读属性会执行代码<br/>3 inspect.signature 能读到什么 |
| 三 | 类创建时的钩子 | 1 类也是对象<br/>2 一条 class 语句的执行顺序<br/>3 `__init_subclass__`：定义子类时通知父类<br/>4 元类：改变类本身的行为 |
| 四 | 四种注册写法怎么选 | 1 同一个需求的四种写法<br/>2 从轻到重选 |
| 五 | 应用：从函数签名绑定请求参数 | 1 要做到什么<br/>2 启动时读签名，生成绑定函数<br/>3 请求时只查表<br/>4 为什么不用 getattr 拼方法名 |
| 六 | 动态机制的代价 | 1 调用栈会怎样变<br/>2 注册表返回 Any 怎么办<br/>3 热路径上的反射 |
| 七 | 本文小结 | |
| 八 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、反射：运行时读对象

本文以 **Python 3.12** 为准，输出都在 CPython 3.12 上得到。

### 1. 按名字取属性

写 `config.device` 时，属性名在写代码时就定了。如果属性名在运行时才知道，例如来自配置文件，就用 `getattr`：

```python title="用字符串读写属性"
class ModelConfig:
    def __init__(self, model_name: str, device: str) -> None:
        self.model_name = model_name
        self.device = device


config = ModelConfig("llama", "cuda")

getattr(config, "device")                     # 'cuda'，等于 config.device
getattr(config, "batch_size", 1)              # 没有这个属性，返回默认值 1
setattr(config, "batch_size", 8)              # 等于 config.batch_size = 8
hasattr(config, "batch_size")                 # True
```

`getattr(obj, "x")` 和 `obj.x` 走的是同一套查找规则（见[《对象模型与协议》](/python-object-model-and-protocols.html)），区别只是名字来自字符串。

### 2. 读属性会执行代码

想收集一个对象的所有公开字段，写进监控指标，很自然会写成这样：

```python title="收集公开属性，触发了一次 GPU 查询"
class Engine:
    def __init__(self) -> None:
        self.name = "torch"

    @property
    def free_memory(self) -> int:
        print("  正在查询 GPU…")              # 代表一次慢操作
        return 18


engine = Engine()
for name in dir(engine):                      # dir 列出所有属性名
    if not name.startswith("_"):
        print(name, getattr(engine, name))
```

```text title="读取 free_memory 时执行了函数体"
  正在查询 GPU…
free_memory 18
name torch
```

`free_memory` 看起来是一个字段，其实是 `property`，读它就会执行函数体。所以遍历对象属性时，**不能假设「只是读一下」没有代价**：它可能很慢，可能抛异常，还可能改变状态。

- 最稳妥的办法是只读一份明确列出的字段名。
- 只想看有哪些属性、不想触发它们时，用 `inspect.getattr_static(engine, "free_memory")`，它返回 `property` 对象本身。

> [!NOTE] 与 Java 对照：没有绕过封装的意思
> Java 的 `Field.get()` 直接读字段里的值，不经过 getter。Python 的 `getattr` 走的是普通的属性访问，`property` 会照常执行。

### 3. inspect.signature 能读到什么

`inspect.signature(fn)` 返回一个描述函数参数的对象：

```python title="读出每个参数的名字、种类、注解和默认值"
import inspect


def load_model(model_name: str, device: str = "cuda", *, batch_size: int = 1) -> object: ...


for name, p in inspect.signature(load_model).parameters.items():
    print(name, p.kind.name, p.annotation, p.default)
```

| 参数 | `kind`：可以怎么传 | `annotation` | `default` |
|---|---|---|---|
| `model_name` | `POSITIONAL_OR_KEYWORD`，按位置或名字 | `str` | `empty`，没有默认值，必填 |
| `device` | `POSITIONAL_OR_KEYWORD` | `str` | `"cuda"` |
| `batch_size` | `KEYWORD_ONLY`，只能按名字 | `int` | `1` |

Table: load_model 的签名里能读到的信息

开头的问题到这里已经有了答案：参数叫什么、哪些必填、默认值是多少，函数对象自己都带着，框架读出来就行。

`bind()` 可以检查「这样传参行不行」，但不会真的调用函数：

```python title="用 bind 检查调用形状"
inspect.signature(load_model).bind("llama", dev="cpu")
# TypeError: got an unexpected keyword argument 'dev'
```

注解只是写在函数上的信息，读出来不等于检查过类型：调用时传 `device=123`，Python 不会报错。谁来消费这些注解，见[《类型信息的分发与消费》](/python-type-information-distribution-and-consumption.html)。

## 三、类创建时的钩子

### 1. 类也是对象

`class` 是一条会执行的语句。执行完，得到一个类对象，再绑定到类名上。这个对象由 `type` 创建，所以 `type(TorchBackend)` 得到 `<class 'type'>`。

「创建类对象的那个类」叫**元类**，默认就是 `type`。既然类是在运行时一步步创建出来的，中间就有地方可以插手。

### 2. 一条 class 语句的执行顺序

下面在每个可以插手的位置都打印一行。为了看清顺序，把四种机制都放了进来：元类 `Meta`、描述符 `Field`、父类的 `__init_subclass__`，以及类装饰器 `register`。

```python title="在每个钩子里打印一行"
class Meta(type):
    @classmethod
    def __prepare__(mcls, name, bases, **kw):
        print("1 元类 __prepare__")
        return {}

    def __new__(mcls, name, bases, ns, **kw):
        print("3 元类 __new__ 开始，命名空间里有", [k for k in ns if not k.startswith("__")])
        cls = super().__new__(mcls, name, bases, ns, **kw)
        print("6 元类 __new__ 结束")
        return cls

    def __init__(cls, name, bases, ns, **kw):
        print("7 元类 __init__")
        super().__init__(name, bases, ns)


class Field:                                  # 描述符：定义在类里、管理属性读写的对象
    def __set_name__(self, owner, name):
        print("4 描述符 __set_name__：我叫", name)


class Backend(metaclass=Meta):
    def __init_subclass__(cls, *, key, **kw):
        super().__init_subclass__(**kw)
        print("5 父类 __init_subclass__：key =", key)


def register(cls):
    print("8 类装饰器")
    return cls


print("---- 下面定义 TorchBackend ----")


@register
class TorchBackend(Backend, key="torch"):
    print("2 执行类体")
    max_batch = Field()
```

```text title="定义 TorchBackend 时的输出（省略定义 Backend 的部分）"
---- 下面定义 TorchBackend ----
1 元类 __prepare__
2 执行类体
3 元类 __new__ 开始，命名空间里有 ['max_batch']
4 描述符 __set_name__：我叫 max_batch
5 父类 __init_subclass__：key = torch
6 元类 __new__ 结束
7 元类 __init__
8 类装饰器
```

把每一步能看到的东西画出来：

![定义 TorchBackend 时每一步能看到什么](/img/in-post/python-dynamic-mechanisms-reflection-and-class-creation-class-steps.svg)

**说明**：

- 类体就是一段普通代码，从上往下执行，赋值的名字都放进一个字典，叫**命名空间**。
- 第 3 步之前，类还不存在，只有名字和命名空间。要在这时候改内容，只能用元类。
- 第 4、5 步发生在 `type.__new__` 里面，类对象刚建好。
- 装饰器最后执行，拿到的是一个完整的类；它返回什么，`TorchBackend` 这个名字就指向什么。

### 3. __init_subclass__：定义子类时通知父类

父类里写了 `__init_subclass__`，每定义一个子类，Python 就会调用它一次，把新的子类传进来。`class` 语句里除了 `metaclass` 之外的关键字参数，也会一起传给它。用它做注册只要几行：

```python title="子类一定义就登记"
class Backend:
    registry: dict[str, type["Backend"]] = {}

    def __init_subclass__(cls, *, key: str, **kwargs) -> None:
        super().__init_subclass__(**kwargs)   # 让其他父类也有机会处理
        if key in Backend.registry:
            raise ValueError(f"后端 {key!r} 已经注册过")
        Backend.registry[key] = cls


class TorchBackend(Backend, key="torch"): ...


class TensorRTBackend(Backend, key="tensorrt"): ...


Backend.registry["torch"]                     # TorchBackend 这个类
```

这就是开头第二个问题的答案：登记发生在 `class` 语句执行到第 5 步的时候，执行者是父类。

> [!WARNING] 模块没有导入，就不会登记
> `class` 语句要执行，它所在的模块必须先被导入。写好了子类却在注册表里找不到，先确认有没有人 `import` 过那个文件（见[《模块与导入系统》](/python-modules-and-the-import-system.html)）。

### 4. 元类：改变类本身的行为

`"torch" in Backend` 能不能写？默认不行。`x in obj` 会去找 `type(obj).__contains__`；这里的 `obj` 是 `Backend` 这个类，它的类型是元类，所以 `__contains__` 要定义在元类上：

```python title="让类本身支持 in 和遍历"
class BackendMeta(type):
    registry: dict[str, type] = {}

    def __contains__(cls, key: str) -> bool:
        return key in cls.registry

    def __iter__(cls):
        return iter(cls.registry)


class Backend(metaclass=BackendMeta):
    def __init_subclass__(cls, *, key: str, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        cls.registry[key] = cls


class TorchBackend(Backend, key="torch"): ...


class TensorRTBackend(Backend, key="tensorrt"): ...


print("torch" in Backend, list(Backend))      # True ['torch', 'tensorrt']
```

标准库的 `Enum` 就是这样实现的，所以可以写 `for color in Color`。

元类适合的正是这类需求：**改变类本身的行为**，或者在类创建之前改写命名空间。只想在定义子类时做点事，`__init_subclass__` 就够了。

元类有一个实际的麻烦：一个类只能有一个元类。同时继承两个父类，而它们的元类没有继承关系时，会直接报 `TypeError: metaclass conflict`。插件作者的类如果已经用了别的元类，就没法再继承你的基类。

> [!NOTE] 与 Java 对照：发生的阶段不同
> Java 的注解处理器在编译时生成代码。Python 的这些钩子都在运行时、执行到 `class` 语句时才发生，所以「有没有导入这个模块」会影响结果。

## 四、四种注册写法怎么选

### 1. 同一个需求的四种写法

需求是「把 `TorchBackend` 登记为 `torch`」。前两种写法用到同一个登记函数：

```python title="显式函数与类装饰器"
REGISTRY: dict[str, type] = {}


def register(key: str, cls: type) -> None:
    if key in REGISTRY:
        raise ValueError(f"{key!r} 已由 {REGISTRY[key].__module__} 注册")
    REGISTRY[key] = cls


register("torch", TorchBackend)               # ① 显式调用函数


def backend(key: str):
    def decorator(cls: type) -> type:
        register(key, cls)
        return cls                            # 原样返回，不改变这个类
    return decorator


@backend("tensorrt")                          # ② 类装饰器
class TensorRTBackend: ...
```

另外两种就是上一章的 ③ `__init_subclass__` 和 ④ 元类。

| 写法 | 登记写在哪里 | 对插件的要求 | 适合 |
|---|---|---|---|
| ① 显式函数 | 集中在一处 | 无 | 实现不多，都在自己的代码里 |
| ② 类装饰器 | 类定义的上一行 | 加一行装饰器，不必继承 | 给别人扩展；函数、类都要登记 |
| ③ `__init_subclass__` | 写在 `class` 语句的参数里 | 必须继承你的基类 | 自己的一族组件，还要顺便检查子类 |
| ④ 元类 | 写在元类里，子类看不见 | 必须继承，且不能有别的元类 | 还需要改变类本身的行为 |

Table: 四种注册写法的取舍

### 2. 从轻到重选

从 ① 开始，不够用再往下走：

1. 实现只有几个时，用显式函数，或者干脆写一个字典。所有实现一眼能看全。
2. 希望「写在类旁边就算登记」，用类装饰器。
3. 所有实现本来就有共同的基类，而且想在定义时检查它们，用 `__init_subclass__`。
4. 需要 `for x in Backend` 这样的能力，才用元类。

> [!NOTE] 描述符不在这个列表里
> 描述符（`property`、`nn.Module` 里自定义的字段等）管的是**属性的读写**，不能用来登记子类。它的原理见[《对象模型与协议》](/python-object-model-and-protocols.html)。

## 五、应用：从函数签名绑定请求参数

### 1. 要做到什么

接口函数用普通参数声明自己要什么：

```python title="接口函数"
def chat_completion(
    model: str,
    messages: list[dict],
    max_tokens: int = 128,
    temperature: float = 0.7,
) -> dict:
    ...
```

请求体是一个字典。我们要写一个绑定器，把字典里的字段对到参数上，并且：

- 缺了必填字段，一次报全，不让客户端改一个、再报一个；
- 有不认识的字段，也要报出来。客户端把 `max_tokens` 错写成 `max_token` 时，如果悄悄忽略，它会以为已经生效，实际用的是默认值 128。

### 2. 启动时读签名，生成绑定函数

```python title="build_binder：读一次签名，返回一个绑定函数"
import inspect


def build_binder(handler):
    required, optional = [], []
    accepts_extra = False
    for name, p in inspect.signature(handler).parameters.items():
        if p.kind is p.VAR_KEYWORD:                              # ① 有 **kwargs：什么字段都收
            accepts_extra = True
        elif p.kind in (p.VAR_POSITIONAL, p.POSITIONAL_ONLY):    # ② 不能按名字传
            raise TypeError(f"{handler.__name__}: 参数 {name} 不能按名字传")
        elif p.default is p.empty:
            required.append(name)
        else:
            optional.append(name)
    known = {*required, *optional}

    def bind(body: dict) -> dict:                                # ③ 每个请求只执行这里
        missing = [n for n in required if n not in body]
        unknown = [] if accepts_extra else [k for k in body if k not in known]
        if missing or unknown:
            raise ValueError(f"缺少 {missing}，不认识 {unknown}")
        return dict(body)

    return bind
```

![签名分成必填和可选，请求里的字段逐个对上去](/img/in-post/python-dynamic-mechanisms-reflection-and-class-creation-binder.svg)

```python title="三个请求的结果"
bind = build_binder(chat_completion)

chat_completion(**bind({"model": "m", "messages": []}))
# 正常执行，max_tokens 用函数自己的默认值 128

bind({"model": "m", "messages": [], "max_token": 999})
# ValueError: 缺少 []，不认识 ['max_token']

bind({"max_token": 999})
# ValueError: 缺少 ['model', 'messages']，不认识 ['max_token']
```

- ① 必须先看 `kind`。`**kwargs` 的 `default` 也是 `empty`，只看默认值会把它误判成一个叫 `kwargs` 的必填参数。
- ② 写错的接口在启动时就报错，不会等到第一个请求。
- ③ `bind` 是一个闭包，记住了 `required`、`known` 这几个结果，不再碰签名。

### 3. 请求时只查表

把路径、接口函数和绑定函数一起放进路由表：

```python title="启动时准备好，请求时直接用"
ROUTES = {}


def route(method: str, path: str):
    def decorator(handler):
        key = (method, path)
        if key in ROUTES:
            old = ROUTES[key][0].__qualname__
            raise ValueError(f"{method} {path} 重复：{old} 与 {handler.__qualname__}")
        ROUTES[key] = (handler, build_binder(handler))    # 启动时：读签名
        return handler
    return decorator


def dispatch(method: str, path: str, body: dict) -> dict:
    handler, bind = ROUTES[method, path]                  # 请求时：查一次字典
    return handler(**bind(body))
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：读签名只在启动时做一次，每个请求只查表和绑定
flowchart TB
    subgraph B["启动时，每个接口一次"]
        direction TB
        A1["<b>@route 装饰器执行</b>"] --> A2["<b>inspect.signature</b><br/>• 必填、可选、是否收额外字段"]
        A2 --> A3["<b>写入路由表</b><br/>• handler<br/>• bind"]
    end
    subgraph R["运行时，每个请求一次"]
        direction TB
        R1["按方法和路径查表"] --> R2["bind 检查字段"]
        R2 --> R3["调用 handler"]
    end
    A3 -->|"服务开始接请求"| R1
```

FastAPI 的思路相同：注册路由时分析签名，存成内部结构，请求到来时按它取值。它多做了类型转换和校验（交给 Pydantic）、依赖注入，以及从路径、查询串、请求头取参数。上面的路由表也只能精确匹配，`/v1/models/{id}` 这种带变量的路径要靠框架。实际项目直接用 FastAPI，这里写一遍是为了看清它做了什么。

> [!NOTE] 接口需要模型、tokenizer 时，用闭包提前装好
> 启动时已经有了这些对象，就不要让每个请求再去查找：
>
> ```python
> def build_generate(model, tokenizer):
>     def generate(prompt: str, max_tokens: int = 128) -> dict:
>         return model.generate(tokenizer(prompt), max_tokens=max_tokens)
>     return generate
>
> route("POST", "/v1/generate")(build_generate(model, tokenizer))
> ```

### 4. 为什么不用 getattr 拼方法名

有一种更短的写法，按约定把方法叫作 `handle_xxx`，再用字符串拼出来：

```python title="反例：请求里的字符串决定调用哪个方法"
class Handler:
    def handle_chat(self) -> str: ...

    def handle_admin_reset(self) -> str: ...  # 只打算给内部脚本用


def dispatch(action: str):
    return getattr(Handler(), f"handle_{action}")()
```

外部请求传 `action="admin_reset"`，就调用到了内部方法。前缀只保证名字以 `handle_` 开头，不保证这个方法打算公开。换成上一节的表，能调到什么就只取决于谁登记过。

规则是：**外部输入可以从表里选一个名字，但不能用来拼出一个名字。**

## 六、动态机制的代价

### 1. 调用栈会怎样变

给 `infer` 加两层装饰器，再让它出错：

```python title="两层装饰器包住的 infer"
import asyncio
import functools
import traceback


def traced(func):                             # 写成了普通函数
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        finally:
            print("traced：调用结束")
    return wrapper


def retry(func):                              # 异步函数
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        return await func(*args, **kwargs)
    return wrapper


@traced
@retry
async def infer(request: dict) -> dict:
    print("infer：开始执行")
    raise ValueError("bad input")


async def main() -> None:
    try:
        await infer({})
    except ValueError as e:
        print([f.name for f in traceback.extract_tb(e.__traceback__)])


asyncio.run(main())
```

```text title="计时先结束，函数才开始；栈里只剩一个 wrapper"
traced：调用结束
infer：开始执行
['main', 'wrapper', 'infer']
```

![两层装饰器，traceback 里只看到一层](/img/in-post/python-dynamic-mechanisms-reflection-and-class-creation-stack.svg)

这里有两个问题：

1. **栈里的名字是 `wrapper`，看不出是哪个装饰器。** `functools.wraps` 改不了这一点：traceback 显示的是代码对象里的名字，`wraps` 改的是函数对象的 `__name__`。看 traceback 时要靠文件名和行号来区分。
2. **`traced` 量到的时间是错的。** 它是普通函数，调用 `func()` 只拿到一个协程对象就返回了，函数体还没有开始执行。装饰异步函数，`wrapper` 也要写成 `async def`。

`functools.wraps` 仍然要写：没有它，日志里的函数名、文档和 `inspect.signature` 读到的都是 `wrapper` 的，第五章的绑定器会因此拿到 `(*args, **kwargs)`。

### 2. 注册表返回 Any 怎么办

从注册表取出来的对象，类型检查器常常只知道是 `Any`，拼错方法名也不会提示：

```python title="返回 Any，拼错了没人发现"
def create(key: str) -> Any:
    return REGISTRY[key]()


create("torch").inferr(request)               # 类型检查通过，运行时才报错
```

给注册表加上类型参数，说明「里面装的都是符合 `Backend` 协议的类」：

```python title="让注册表记住元素的类型"
from typing import Protocol


class Backend(Protocol):
    async def infer(self, request: dict) -> dict: ...


class Registry[T]:                            # 3.12 语法；更早用 Generic[T]
    def __init__(self) -> None:
        self._items: dict[str, type[T]] = {}

    def register(self, key: str, cls: type[T]) -> None:
        self._items[key] = cls

    def create(self, key: str) -> T:
        return self._items[key]()


backends: Registry[Backend] = Registry()
backends.create("torch").inferr({})           # mypy：Backend 没有 inferr
```

`setattr` 写进去的属性，检查器同样看不见。在类体里写一行 `batch_size: int` 就能补上，不需要真的赋值。

### 3. 热路径上的反射

反射放在启动时，慢一点没有关系；放进每个请求、每个 token 都要走的代码里，就成了浪费。

```python title="反例：每个请求都重新分析"
def dispatch(handler, body):
    sig = inspect.signature(handler)          # ① 每次都重新构造一批参数对象
    backend = load_object(config["backend"])()    # ② 每次都新建一个后端实例
    ...
```

- ① `inspect.signature` 比普通属性访问贵得多，而结果每次都一样。第五章把它挪到了启动时。
- ② 真正贵的往往是这一种：不是反射本身，而是顺带把模型又创建了一遍。

`getattr` 与 `obj.x` 的开销在同一量级，单独一次不必担心。循环里反复用时，在循环外取一次：

```python title="可选的回调只查一次"
on_token = getattr(plugin, "on_token", None)      # 循环外查一次
async for token in stream:
    if on_token is not None:
        on_token(token)
```

原则只有一句：**启动时用反射做选择，请求来了只做普通的函数调用。**

## 七、本文小结

回到开头的两个问题：

- **框架怎样读懂一个函数**：函数对象带着自己的签名。`inspect.signature` 读出参数名、种类、默认值和注解，框架在启动时读一次，生成绑定函数，请求来了直接用。
- **怎样在类定义时插手**：`class` 语句分步执行。父类的 `__init_subclass__` 在子类建好时被调用，类装饰器在最后执行，元类能管到类创建之前。

**落地顺序**：

1. 外部输入要映射到代码时，先建一张表，不要拼名字。
2. 登记从显式函数或类装饰器开始，不够用再往下选。
3. 反射都放在启动时，把结果存进闭包或表里。
4. 装饰器写 `functools.wraps`；被装饰的是异步函数，`wrapper` 也要是异步的。
5. 注册表写上类型参数，让检查器能发现拼错的方法名。

**留给下一篇的问题**：本篇登记的类都在自己的仓库里，写错了自己改。如果后端由另一个团队提供，它可能没有安装，也可能拼错了方法名，而检查器没有机会检查它。怎么接进来又不拖垮服务，见[《动态机制（下）——用动态机制搭插件系统》](/python-dynamic-mechanisms-building-a-plugin-system.html)。

## 八、自测

1. 遍历 `dir(obj)` 并对每个名字调用 `getattr`，有什么风险？

   <details markdown="1"><summary>答案</summary>

   读到 `property` 时会执行它的函数体，可能很慢、抛异常或改变状态。应只读明确列出的字段；只想看结构时用 `inspect.getattr_static`。

   </details>

2. `class T(Backend, key="torch")` 执行时，类体、`__init_subclass__`、类装饰器谁先谁后？

   <details markdown="1"><summary>答案</summary>

   先执行类体，得到命名空间；再创建类对象，接着调用父类的 `__init_subclass__`；最后执行类装饰器。

   </details>

3. 为什么 `__contains__` 写在 `Backend` 里，`"torch" in Backend` 仍然不行？

   <details markdown="1"><summary>答案</summary>

   `x in obj` 到 `type(obj)` 上找 `__contains__`。写在 `Backend` 里，只对它的实例有效；要对类本身有效，得定义在元类上。

   </details>

4. 绑定器为什么要拒绝不认识的字段？

   <details markdown="1"><summary>答案</summary>

   客户端把 `max_tokens` 错写成 `max_token` 时，悄悄忽略会让它以为参数已生效，实际用的是默认值。报错能立刻发现。

   </details>

5. 加了 `functools.wraps`，traceback 里的 `wrapper` 会变成原函数名吗？

   <details markdown="1"><summary>答案</summary>

   不会。traceback 用的是代码对象的名字，`wraps` 只改函数对象的 `__name__` 等属性。它对日志、文档和 `inspect.signature` 有用。

   </details>

6. 用普通函数写的计时装饰器套在 `async def` 上，量到的是什么？

   <details markdown="1"><summary>答案</summary>

   只是创建协程对象的时间。函数体要等 `await` 时才执行，那时计时已经结束。`wrapper` 要写成 `async def`，在里面 `await func(...)`。

   </details>

[^q0]: 函数对象带着自己的签名。`inspect.signature` 能读出每个参数的名字、可以怎么传、注解和默认值；没有默认值的就是必填。框架在启动时读一次，生成绑定函数存进路由表，请求来了只按表检查字段、调用函数。详见[第二章](#二反射运行时读对象)、[第五章](#五应用从函数签名绑定请求参数)。
[^q1]: `class` 是分步执行的语句：准备命名空间、执行类体、创建类对象、调用描述符的 `__set_name__` 和父类的 `__init_subclass__`、执行类装饰器。父类写了 `__init_subclass__`，每定义一个子类就会被调用一次，可以在里面登记。元类能管到类创建之前，也能改变类本身的行为。详见[第三章](#三类创建时的钩子)、[第四章](#四四种注册写法怎么选)。
