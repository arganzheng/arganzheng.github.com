---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（07）：类型系统（上）——类型表达与 typing 工具箱"
subtitle: "Type System I: Type Expression and the typing Toolbox"
tags: [Python]
catalog: true
updated: 2026-12-31
date: 2026-01-27
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0 发布于本文日期之后。

下面这个函数算一个请求最多占多少个 token。平时一直正常，直到有一个请求没有填 `max_tokens`：

```python title='一个请求没填 max_tokens，运行到加法才报错'
def budget(prompt_len, max_tokens):
    return prompt_len + max_tokens

budget(100, 16)      # 116
budget(100, None)    # TypeError: unsupported operand type(s) for +: 'int' and 'NoneType'
```

函数签名上看不出 `max_tokens` 可能没有，所以没有人想到要处理。把这一点写进注解，类型检查器在代码运行之前就能指出那一行加法有问题。

`typing` 模块里有几十个工具，解决的都是这类问题：把「这个值可能是什么」写下来，让错误提前暴露。本篇讲每个工具拦住的是哪一种错误，围绕的核心问题是：

> **「可能没有」「只能取这几个值」「输出类型随输入变化」「装饰器不能丢签名」「有固定键的 dict」，这些意思各用哪个工具写下来？[^q0] 写下来的注解，在运行时又做了什么？[^q1]**

类型系统一共三篇，本篇是第一篇，讲怎么写。

## 一、总览

### 1. 三篇共同的问题与分工

类型系统三篇一起回答一个问题：**写在代码里的一个类型，怎样真的拦住错误？**

Java 的类型写在源码里，由编译器检查，再存进 `.class` 供反射读取，三件事是一体的。Python 把它们拆开了：写类型、检查类型、在运行时读类型，由不同的工具来做，可以只用其中一部分。

三篇就按这几件事来分：先写下来，再交给会读它的工具，最后用这些工具守住数据的入口。

![类型信息的三层地图：提供层、消费层与数据契约](/img/in-post/python-type-expression-and-the-typing-toolbox-type-info-map.svg)

| 篇 | 讲哪一段 | 回答什么 |
|---|---|---|
| 上篇（本篇） | 写：图里高亮的那一块 | 「可能没有」「只能取这几个值」这些意思各用哪个工具写 |
| [中篇](/python-type-information-distribution-and-consumption.html) | 分发与读取 | 类型怎样随包发布<br/>mypy 和 Pydantic 各在什么时候读它，各能查出什么 |
| [下篇](/python-data-contract-design-dataclass-pydantic-and-settings.html) | 用它设计数据 | 请求体和配置用哪种类来定义<br/>在哪里校验，字段改了怎么兼容 |

Table: 类型系统三篇各回答什么

三篇里都会遇到 `max_tokens` 这个字段：上篇写明它可能没有，中篇看这一行注解被谁读取，下篇处理从请求里进来的字符串 `"32"`。

### 2. 本篇的主线

检查器要发现错误，得先知道一个值可能是什么，再知道函数的输入和输出怎么对应，然后知道传进来的对象和数据长什么样。最后还有一类信息检查器用不上，是留给 Pydantic 这类库在运行时读的。本篇按这个顺序讲。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先说清一个值是什么，再说输入和输出怎么对应，最后把信息留给运行时的库
flowchart TB
  subgraph Sa["一个值是什么（二到四）"]
  direction TB
    N0["<b>基础注解（第二章）</b><br/>• 变量、参数、返回值<br/>• 容器：从 List 到 list#91;str#93;<br/>• type 语句：给类型起名"]
    N1["<b>一个值有几种可能（第三章）</b><br/>• Union、None、Literal<br/>• 收窄：检查器沿 if 分支改变类型<br/>• 穷尽检查、Any 与 object、cast"]
    N2["<b>自己写收窄函数（第四章）</b><br/>• TypeGuard：只对 True 作保证<br/>• TypeIs：False 也作保证"]
    N0 -->|"一个值可能不止一种类型"| N1
    N1 -->|"判断写成函数后，检查器看不懂了"| N2
  end
  subgraph Sb["输入和输出怎么对应（五到七）"]
  direction TB
    N3["<b>泛型：输入和输出保持一致（第五章）</b><br/>• TypeVar、bound、约束<br/>• type#91;T#93; 工厂与 Self"]
    N4["<b>协变与逆变（第六章）</b><br/>• 可写的容器不行，只读的可以<br/>• 回调的参数方向相反"]
    N5["<b>函数的类型（第七章）</b><br/>• Callable、overload<br/>• ParamSpec：装饰器不丢签名"]
    N3 -->|"list#91;int#93; 能不能当 list#91;float#93; 传"| N4
    N4 -->|"函数自己也要当值传"| N5
  end
  subgraph Sc["对象和数据长什么样（八、九）"]
  direction TB
    N6["<b>接口：ABC 与 Protocol（第八章）</b><br/>• ABC：没实现全就不能创建<br/>• Protocol：有这些方法就算"]
    N7["<b>TypedDict（第九章）</b><br/>• 写错键名当场报错<br/>• 必需键与可选键"]
    N6 -->|"数据不是类，而是 dict"| N7
  end
  subgraph Sd["把信息留给运行时（十、十一）"]
  direction TB
    N8["<b>Annotated（第十章）</b><br/>• 类型后面挂元数据<br/>• 检查器忽略，Pydantic / FastAPI 读取"]
    N9["<b>TYPE_CHECKING 与求值时机（第十一章）</b><br/>• 只给检查器看的导入<br/>• 代价：运行时读注解的库找不到名字"]
    N8 -->|"运行时有人读注解，求值时机就重要了"| N9
  end
  N2 -->|"一个值说清了，再说输入和输出"| N3
  N5 -->|"传进来的是对象，要约定它有哪些方法"| N6
  N7 -->|"注解里还想带上给库看的信息"| N8
  classDef a fill:#e3f2fd,stroke:#1565c0;
  class N0,N1,N2 a;
  classDef b fill:#e8f5e9,stroke:#2e7d32;
  class N3,N4,N5 b;
  classDef c fill:#fff3e0,stroke:#ef6c00;
  class N6,N7 c;
  classDef d fill:#f3e5f5,stroke:#6a1b9a;
  class N8,N9 d;
```

**说明**：

- **基础注解**：变量、参数、返回值和容器怎么写，怎样给一个复杂的类型起名（[第二章](#二基础注解变量函数与容器)）。
- **一个值有几种可能**：几种类型之一、可能没有、只能取几个值；检查器怎样沿着 `if` 分支排除可能（[第三章](#三一个值有几种可能)）。
- **自己写收窄函数**：把判断写成函数以后，怎样让检查器仍然看得懂（[第四章](#四自己写收窄函数typeguard-与-typeis)）。
- **泛型**：传进去什么类型，出来就是什么类型（[第五章](#五泛型输出类型跟着输入走)）。
- **协变与逆变**：`list[int]` 为什么不能当 `list[float]` 传，`Sequence[int]` 为什么可以（[第六章](#六协变与逆变)）。
- **函数的类型**：回调、多个调用签名，以及装饰器怎样不丢签名（[第七章](#七函数的类型)）。
- **接口**：要求显式继承的 `ABC`，和只看有没有这些方法的 `Protocol`（[第八章](#八接口abc-与-protocol)）。
- **TypedDict**：固定键的 dict，写错键名当场报错（[第九章](#九typeddict固定键的字典)）。
- **Annotated**：类型后面挂的信息，留给运行时的库读（[第十章](#十annotated给运行时库留的信息)）。
- **TYPE_CHECKING**：只给检查器看的导入，以及注解什么时候求值（[第十一章](#十一type_checking-与注解的求值时机)）。

文中的报错来自 mypy 2.5.0（太长的折了行），运行结果来自 Python 3.12，用到 3.14 的地方会注明。

### 3. 不写会漏掉什么错

下表按「想表达什么」列出本篇的主要工具。中间一列是不写注解时，错误在运行中的样子。

| 想表达的意思 | 不写时，错误在哪里出现 | 工具 | 章 |
|---|---|---|---|
| 可能没有 | 用到它的那一行抛 `TypeError` 或 `AttributeError` | `X` 与 `None` 的联合 | [三](#三一个值有几种可能) |
| 只能取这几个值 | 拼错了也不报错，走进 `else` 分支 | `Literal` | [三](#三一个值有几种可能) |
| 每种取值都要处理 | 新增一种取值后，某个分支悄悄返回 `None` | `assert_never` | [三](#三一个值有几种可能) |
| 输出类型随输入变化 | 调用方拿到基类，子类的方法没有提示也没有检查 | `TypeVar`、`type[T]` | [五](#五泛型输出类型跟着输入走) |
| 装饰器不能丢签名 | 参数写错，运行到那一行才抛 `TypeError` | `ParamSpec` | [七](#七函数的类型) |
| 对象要有这些方法 | 调用到缺的那个方法才抛 `AttributeError` | `ABC`、`Protocol` | [八](#八接口abc-与-protocol) |
| 有固定键的 dict | 键名写错，隔了几层函数才抛 `KeyError` | `TypedDict` | [九](#九typeddict固定键的字典) |

Table: 想表达的意思、不写时的错误与对应的工具

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 基础注解 | 变量、参数和返回值<br/>容器<br/>`Sequence` 与 `Mapping`<br/>`type` 语句 |
| 三 | 一个值有几种可能 | `Union`、`None`、`Literal`<br/>收窄与穷尽检查<br/>`Any` 与 `object`<br/>`cast` |
| 四 | 自己写收窄函数 | `TypeGuard`<br/>`TypeIs`<br/>怎么选 |
| 五 | 泛型 | `TypeVar`、`bound`、约束<br/>`type[T]` 工厂<br/>泛型类与 `Self` |
| 六 | 协变与逆变 | 可写的容器<br/>只读的容器<br/>回调的参数 |
| 七 | 函数的类型 | `Callable`<br/>`overload`<br/>`ParamSpec` 与 `Concatenate` |
| 八 | 接口 | `ABC`<br/>`Protocol`<br/>`Final` 与 `ClassVar` |
| 九 | TypedDict | 必需键与可选键<br/>约束关键字参数<br/>与 dataclass、Pydantic 的分工 |
| 十 | Annotated | 元数据由谁读取 |
| 十一 | TYPE_CHECKING | 只给检查器看的导入<br/>求值时机<br/>代价 |
| 十二 | 附录 | typing 速查表<br/>`collections.abc` 速查表<br/>Java 与 Python 对照 |
| 十三 | 本文小结 |  |
| 十四 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、基础注解：变量、函数与容器

### 1. 变量、参数和返回值

```python title='变量注解与函数注解'
name: str = "llama"
scores: list[float] = [95.5, 87.0]

def greet(name: str, *, excited: bool = False) -> str:
    suffix = "!" if excited else "."
    return f"Hello, {name}{suffix}"
```

注解写在冒号后面，返回值写在 `->` 后面。解释器不会拿它检查参数：`greet(3)` 照样执行，得到 `Hello, 3.`。检查是 mypy、pyright 这类**静态检查器**做的，它们读源码、不执行代码，会对 `greet(3)` 报 `expected "str"`。

没有写注解的函数，mypy 默认不检查函数体。所以一个项目「mypy 通过」，不代表每个函数都检查过；打开 `strict` 才会要求处处都写。

### 2. 容器：从 List[str] 到 list[str]

容器要写明里面装的是什么：

| 写法 | 含义 | 旧写法（3.8 及之前） |
|---|---|---|
| `list[str]` | 每个元素都是字符串 | `List[str]` |
| `dict[str, int]` | 键是字符串，值是整数 | `Dict[str, int]` |
| `set[int]` | 整数集合 | `Set[int]` |
| `tuple[int, str]` | 正好两个元素，类型各不相同 | `Tuple[int, str]` |
| `tuple[int, ...]` | 任意多个整数 | `Tuple[int, ...]` |

Table: 内置容器的注解写法

旧写法要从 `typing` 导入，因为当时的内置 `list` 还不支持方括号。3.9 起直接用小写，读旧代码时知道两者是同一个意思就够了。

> [!NOTE] typing_extensions：在旧版本上用新工具
> `typing` 的工具随 Python 版本增加，例如 `Self` 是 3.11 加入的，`TypeIs` 是 3.13。项目要支持更早的版本时，从 `typing_extensions` 导入同名工具即可，vLLM 和 Pydantic 都依赖它。
>
> 它只能补工具，不能补语法。`def first[T](...)` 这样的写法是 3.12 的新语法，旧解释器读到就报 `SyntaxError`，装什么包都没有用。

### 3. 只要读，就写 Sequence 和 Mapping

`total` 只求和，不修改传进来的数据。参数写成 `list[int]`，调用方手里是元组时就传不进来，得先转一次。写成 `Sequence[int]`，列表和元组都可以传：

```python title='参数写 Sequence：列表和元组都能传，函数里不能改'
from collections.abc import Sequence

def total(xs: Sequence[int]) -> int:
    return sum(xs)

total([1, 2])     # OK
total((1, 2))     # OK

def add_one(xs: Sequence[int]) -> None:
    xs.append(1)  # mypy: "Sequence[int]" has no attribute "append"
```

`Sequence` 这个类型里没有 `append`，所以函数一旦想改它，检查器就会报错。`Mapping` 和 `dict` 的关系相同。调用方看到 `Sequence`，也就知道自己的数据不会被改。

> [!NOTE] Java 经验参照：只读由谁保证
> Java 没有只读的集合接口，`List.copyOf(...)` 返回的仍是 `List<Integer>`，调 `add` 能通过编译，运行时才抛 `UnsupportedOperationException`。Python 反过来：类型上不允许改，但传进来的仍是一个普通 `list`，绕过检查器就能改。

### 4. type 语句：给类型起名

类型写长了不好读，可以起一个名字：

```python title='用 type 语句给类型起名'
type TokenIds = list[int]
type Batch = dict[str, TokenIds]      # 请求 id → token

def pad_batch(batch: Batch, length: int) -> Batch: ...
```

`type` 语句是 3.12 加入的，旧代码里的写法是 `TokenIds: TypeAlias = list[int]`。两者对检查器是同一个意思。`type` 语句右边的内容用到时才求值，所以可以引用自己，写出递归的类型：`type Tree = int | list[Tree]`。

别名只是换个名字，不是新类型：`TokenIds` 和 `list[int]` 可以互相传。

## 三、一个值有几种可能

### 1. Union：几种类型之一

用户 id 有时是整数，有时是从 URL 里取出来的字符串，写成 `str | int`：

```python title='参数可以是字符串，也可以是整数'
def parse_id(raw: str | int) -> int:
    if isinstance(raw, str):
        return int(raw)
    return raw
```

3.9 及之前写成 `Union[str, int]`，要从 `typing` 导入。

Java 没有这种写法，要表达「两种之一」，得先定义一个封闭的接口，再把每种情况包成一个类：

```java title='Java 对应：sealed interface 加模式匹配'
sealed interface RawId permits StringId, IntId {}
record StringId(String value) implements RawId {}
record IntId(int value) implements RawId {}

int parseId(RawId raw) {
    return switch (raw) {
        case StringId s -> Integer.parseInt(s.value());
        case IntId i -> i.value();
    };
}
```

Python 的 `str | int` 不产生包装，运行时 `raw` 就是一个普通的字符串或整数。

### 2. 可能没有：忘了判断 None 会怎样

「可能没有」是最常见的一种联合：`int | None`。给开头的 `budget` 补上注解：

```python title='写明 max_tokens 可能没有'
def budget(prompt_len: int, max_tokens: int | None) -> int:
    return prompt_len + max_tokens
```

不用运行，mypy 就指出问题：

```text title='mypy 指出 None 不能参与加法'
error: Unsupported operand types for + ("int" and "None")  [operator]
note: Right operand is of type "int | None"
```

先处理没有的情况，报错就消失了：

```python title='先处理 None，再做加法'
DEFAULT_MAX_TOKENS = 16

def budget(prompt_len: int, max_tokens: int | None) -> int:
    if max_tokens is None:
        max_tokens = DEFAULT_MAX_TOKENS
    return prompt_len + max_tokens
```

判断要写 `is None`，不要写 `if not max_tokens`：后者会把用户明确传来的 `0` 也当成没填。这两种写法 mypy 都不报错，要自己分清。

vLLM 的采样参数就是这样声明的（v0.35.0，`vllm/sampling_params.py`）：

```python title='vLLM SamplingParams 里可能没有的字段（节选）'
max_tokens: int | None = 16
"""Maximum number of tokens to generate per output sequence."""
```

默认值是 16，而不是 `None`。类型里的 `None` 说的是「允许传 `None`」，和默认值是两回事。

> [!NOTE] Optional 与 int ∣ None
> 旧代码里常见 `Optional[int]`，它和 `int | None`、`Union[int, None]` 完全等价。名字容易误会：`Optional` 不表示「参数可以不传」，可以不传是由默认值决定的。`def f(x: Optional[int])` 没有默认值，调用时必须传 `x`，只是可以传 `None`。
>
> 它和 Java 的 `Optional<T>` 也不同：Java 的是一个包装对象，要 `get()` 或 `orElse()` 取出来；Python 的值没有任何包装。

### 3. Literal：只能取这几个值

设备名写成 `str`，拼错了不会报错：

```python title='设备名拼错，程序走进了另一个分支'
def pick(device: str) -> str:
    if device == "cuda":
        return "GPU"
    return "other"

pick("cude")     # 'other'，没有任何提示
```

`Literal` 把取值限定到列出的几个。vLLM 的设备类型就是这样写的（v0.35.0，`vllm/config/device.py`）：

```python title='vLLM 的 Device 类型'
Device = Literal["auto", "cuda", "cpu", "tpu", "xpu"]
```

把参数改成 `device: Device`，拼错时 mypy 会列出可用的值：

```text title='mypy 指出拼错的设备名'
error: Argument 1 to "pick" has incompatible type "Literal['cude']";
       expected "Literal['auto', 'cuda', 'cpu', 'tpu', 'xpu']"  [arg-type]
```

`Literal` 只在检查时起作用。从命令行或 HTTP 请求里来的字符串，检查器只知道是 `str`，直接传给 `pick` 会报错，要先在运行时校验过。校验通常交给 Pydantic：字段类型写成 `Device`，它会在收到请求时检查。

> [!NOTE] Literal 还是枚举
> 只有几个固定字符串、不需要方法，用 `Literal`，调用方直接写 `"cuda"`。需要挂方法、要遍历所有取值，用 `Enum`。两者都支持本章第 5 节的穷尽检查。

### 4. 收窄：检查器沿着 if 分支改变类型

前面几个例子里，`raw` 的类型是 `str | int`，但在 `if isinstance(raw, str)` 里面调用 `int(raw)` 没有报错。原因是检查器读到这个判断后，认为**这个分支里**的 `raw` 只可能是 `str`。这叫**收窄**（narrowing）：同一个变量，在不同的分支里有不同的类型。

mypy 提供 `reveal_type`，可以打印出它在某一行推断的类型：

```python title='用 reveal_type 看每个分支里的类型'
def parse_id(raw: str | int) -> int:
    reveal_type(raw)            # str | int
    if isinstance(raw, str):
        reveal_type(raw)        # str
        return int(raw)
    reveal_type(raw)            # int
    return raw
```

第一个分支已经 `return`，能走到最后两行的只剩 `int`。

![检查器沿着分支排除可能，走完所有分支后剩下 Never](/img/in-post/python-type-expression-and-the-typing-toolbox-narrow.svg)

图里最后一格是空的：`str` 和 `int` 都处理过了，再往下没有任何值能走到。这种「不可能有值」的类型叫 **`Never`**，下一节要用到它。

检查器认得的判断有这几种：

- `isinstance(x, str)`；
- `x is None`、`x is not None`；
- `x == "cuda"`，`x` 的类型是 `Literal` 时；
- `if x:`，会排除 `None`；
- `match` 的各个 `case`。

### 5. 穷尽检查：新增一种取值，哪些分支漏了

vLLM 按用途决定从哪一边截断过长的输入：生成任务留后面，池化任务留前面。这类代码的风险是，以后新增一种用途，却忘了改这里。

`assert_never` 用来防止这种遗漏。它的参数类型是 `Never`，也就是说，检查器只在「不可能走到这里」时才放行：

```python title='vLLM 选择截断方向（节选，tokenizers/registry.py，v0.35.0）'
if runner_type == "generate" or runner_type == "draft":
    kwargs["truncation_side"] = "left"
elif runner_type == "pooling":
    kwargs["truncation_side"] = "right"
else:
    assert_never(runner_type)
```

看一个能跑的小例子，假设有人给 `Side` 加了一个 `"middle"`，没有改 `truncate`：

```python title='新增了 middle，truncate 没有跟着改'
from typing import Literal, assert_never

Side = Literal["left", "right", "middle"]

def truncate(ids: list[int], n: int, side: Side) -> list[int]:
    if side == "left":
        return ids[-n:]
    elif side == "right":
        return ids[:n]
    else:
        assert_never(side)
```

两个分支排除了 `"left"` 和 `"right"`，走到 `else` 时还剩 `"middle"`，不是 `Never`，mypy 就报错：

```text title='mypy 指出漏掉的取值'
error: Argument 1 to "assert_never" has incompatible type "Literal['middle']";
       expected "Never"  [arg-type]
```

报错里直接写着漏了哪一个。如果没有经过检查就上线，运行到这里也会抛 `AssertionError`，不会悄悄返回 `None`。

> [!NOTE] NoReturn：函数不会正常返回
> 函数一定会抛异常或退出进程时，返回类型写 `NoReturn`，例如 `sys.exit`。检查器据此知道后面的代码走不到。它和 `Never` 对检查器是同一个类型，习惯上返回值写 `NoReturn`，其他位置写 `Never`。

### 6. Any 与 object：都能接收任何值，差在哪

两者都可以接收任何值，差别在接收之后能做什么：

```python title='Any 不检查，object 什么都不让做'
from typing import Any

def f(data: Any) -> None:
    data.whatever()       # mypy 不报错

def g(data: object) -> None:
    data.whatever()       # mypy: "object" has no attribute "whatever"

f(1)                      # 运行时：AttributeError: 'int' object has no attribute 'whatever'
```

- **`Any`** 是关掉检查：对它做什么都不报错，得到的结果也还是 `Any`，会一路传下去。
- **`object`** 是「不知道是什么」：要用它，得先收窄。

参数「什么都能传」时，默认写 `object`。确实没法描述类型，或者在和没有注解的库打交道时，才写 `Any`。

### 7. cast：检查器推不出来时

有时你知道一个值的类型，检查器却推不出来。vLLM 处理输入时，前面的代码已经确认这是一个 token 形式的提示，但检查器跟不上这段逻辑，于是写了：

```python title='vLLM 用 cast 告诉检查器类型（renderers/base.py，v0.35.0）'
token_ids = cast(TokensPrompt, prompt).get("prompt_token_ids")
```

`cast` 在运行时什么都不做，原样返回第二个参数。`cast(int, "abc")` 得到的还是 `"abc"`，不会像 Java 的强制转换那样抛异常。写错了，检查器也会相信你，所以能用收窄就不要用 `cast`。

## 四、自己写收窄函数：TypeGuard 与 TypeIs

### 1. 判断写成函数，收窄就断了

判断条件长了，自然会提成一个函数。提出来之后，检查器却看不懂了：

```python title='把 isinstance 提成函数，两个分支都报错'
class Tensor:
    def __init__(self, layout: str) -> None:
        self.layout = layout

def is_tensor(x: Tensor | str) -> bool:
    return isinstance(x, Tensor)

def show(x: Tensor | str) -> str:
    if is_tensor(x):
        return x.layout      # mypy: Item "str" of "Tensor | str" has no attribute "layout"
    return x.upper()         # mypy: Item "Tensor" of "Tensor | str" has no attribute "upper"
```

检查器只看函数签名，不看函数体。`-> bool` 只说返回真或假，没有说「真」意味着什么。`TypeGuard` 和 `TypeIs` 就是用来补上这句话的。

### 2. TypeGuard：只保证返回 True 时的类型

PyTorch 有一个判断稀疏张量的函数（v2.14.0，`torch/_subclasses/meta_utils.py`）：

```python title='PyTorch 的 is_sparse_coo'
# TypeGuard (not TypeIs): False does not imply !torch.Tensor
def is_sparse_coo(t: object) -> TypeGuard[torch.Tensor]:
    return isinstance(t, torch.Tensor) and t.layout is torch.sparse_coo
```

`TypeGuard[torch.Tensor]` 的意思是：返回 `True` 时，`t` 一定是 `Tensor`。返回 `False` 时，它什么也没有说。源码的注释强调的正是这一点：返回 `False`，不代表 `t` 不是张量，也可能是一个普通的稠密张量。

### 3. TypeIs：返回 False 也作保证

`TypeIs[X]` 的保证更强：返回 `True` 时是 `X`，返回 `False` 时**一定不是** `X`。上面的 `is_tensor` 正好符合，它就是一个 `isinstance`：

```python title='is_tensor 改用 TypeIs，两个分支都收窄'
from typing_extensions import TypeIs     # 3.13 起可以从 typing 导入

def is_tensor(x: Tensor | str) -> TypeIs[Tensor]:
    return isinstance(x, Tensor)

def show(x: Tensor | str) -> str:
    if is_tensor(x):
        return x.layout      # x 是 Tensor
    return x.upper()         # x 是 str
```

### 4. 该用 TypeGuard 却写了 TypeIs，会怎样

仿照 `is_sparse_coo` 写一个判断，故意标成 `TypeIs`：

```python title='判断条件比类型更窄，却标成了 TypeIs'
def is_coo(x: Tensor | str) -> TypeIs[Tensor]:
    return isinstance(x, Tensor) and x.layout == "coo"

def show(x: Tensor | str) -> str:
    if is_coo(x):
        return x.layout
    return x.upper()

show("abc")               # 'ABC'
show(Tensor("coo"))       # 'coo'
show(Tensor("strided"))   # AttributeError: 'Tensor' object has no attribute 'upper'
```

mypy 一个错误都不报，第三次调用却在运行时出错。

![把 is_coo 标成 TypeIs，稠密张量被误当成字符串](/img/in-post/python-type-expression-and-the-typing-toolbox-typeguard.svg)

稠密张量让 `is_coo` 返回 `False`。检查器相信了 `TypeIs` 的保证，认为走到 `else` 的一定不是张量，只剩字符串。

把返回类型换成 `TypeGuard[Tensor]`，检查器在 `else` 里不再排除张量，同一行当场报错：

```text title='换成 TypeGuard 后，mypy 指出 else 里可能还有张量'
error: Item "Tensor" of "Tensor | str" has no attribute "upper"  [union-attr]
```

### 5. 怎么选

问一句：**返回 `False` 时，能不能断定它不是这个类型？** 能，用 `TypeIs`；不能，用 `TypeGuard`。

| 写法 | `if` 分支里 | `else` 分支里 | 例子 |
|---|---|---|---|
| `TypeIs[Tensor]` | `Tensor` | `str` | 只判断 `isinstance` |
| `TypeGuard[Tensor]` | `Tensor` | `Tensor` 或 `str`，不变 | 还判断了 `layout` |

Table: 参数类型为 Tensor 或 str 时，两种写法的收窄结果

另外，只用一次的判断不必写成函数，直接在 `if` 里写 `isinstance` 就能收窄。

> [!NOTE] 函数体对不对，检查器不管
> 这两个工具都是作者向检查器作的承诺，检查器不验证函数体。vLLM 的 `is_list_of` 返回 `TypeIs[list[T]]`，但默认只看第一个元素（为了省时间）：`is_list_of([1, "a"], int)` 返回 `True`，检查器会认为它是 `list[int]`。要逐个检查，得传 `check="all"`。

## 五、泛型：输出类型跟着输入走

### 1. TypeVar：同一个类型，出现在两处

`first` 返回列表的第一个元素。返回类型写成 `object`，调用方拿到之后什么都不能做；写成 `Any`，就没有检查了。想说的是「列表里装什么，就返回什么」：

```python title='first 的返回类型跟着参数走'
def first[T](items: list[T]) -> T:
    return items[0]

first([1, 2])        # 检查器推断为 int
first(["a", "b"])    # 检查器推断为 str
```

`T` 是**类型变量**，在每次调用时确定。它的作用在于出现了两次，把参数和返回值连起来。只出现一次的类型变量没有意义，直接写具体类型就可以。

这是 3.12 的写法，和 Java 的 `<T> T first(List<T> items)` 对应。要支持更早版本的项目，例如 PyTorch 和 vLLM，仍然用旧写法，读源码时会经常看到：

```python title='3.11 及之前的写法：先创建 TypeVar，再使用'
from typing import TypeVar

T = TypeVar("T")

def first(items: list[T]) -> T:
    return items[0]
```

下文都用新写法。

### 2. bound：和直接写基类差在哪

`freeze` 冻结模型的参数，再把模型原样返回。直接用基类写注解：

```python title='参数和返回值都写基类，子类的方法丢了'
class Module:
    def requires_grad_(self, flag: bool) -> None: ...

class Llama(Module):
    def generate(self, prompt: str) -> str: ...

def freeze(model: Module) -> Module:
    model.requires_grad_(False)
    return model

freeze(Llama()).generate("hi")     # mypy: Module has no attribute "generate"
```

传进去的是 `Llama`，签名却说返回 `Module`，检查器只能按签名来。改成类型变量，并限定它必须是 `Module` 的子类：

```python title='用 bound 限定上界，同时保住具体类型'
def freeze[M: Module](model: M) -> M:
    model.requires_grad_(False)      # M 至少是 Module，所以能调用
    return model

freeze(Llama()).generate("hi")       # OK，返回类型是 Llama
freeze(3)
# mypy: Value of type variable "M" of "freeze" cannot be "int"
```

`M: Module` 叫**上界**（bound），对应 Java 的 `<M extends Module>`。函数只用参数、不返回它时，直接写 `model: Module` 就够了。

### 3. 约束：和 Union 差在哪

`concat` 拼接两段文本，可以都是 `str`，也可以都是 `bytes`，但不能混用。写成联合类型，检查器会认为两个参数可以各取各的：

```python title='Union 允许两个参数类型不同，约束不允许'
def concat_u(a: str | bytes, b: str | bytes) -> str | bytes:
    return a + b        # mypy: Unsupported operand types for + ("str" and "bytes")

def concat[T: (str, bytes)](a: T, b: T) -> T:
    return a + b        # OK

concat("a", "b")        # OK，返回 str
concat("a", b"b")       # mypy: Value of type variable "T" of "concat" cannot be ...
```

`T: (str, bytes)` 要求 `T` 在一次调用里只能取其中一个，两个参数因此一定相同。日常代码很少用到它，多数时候要的是上一节的上界。

### 4. type[T]：传类进去，返回它的实例

前面传的都是实例。框架里经常要传**类本身**，由框架来创建实例。注解 `Model` 表示一个实例，`type[Model]` 表示 `Model` 这个类或它的子类：

```python title='type[Model] 接收类，返回值却只剩基类'
class Model: ...

class Llama(Model):
    def generate(self) -> str: ...

def build(cls: type[Model]) -> Model:
    return cls()

build(Llama())             # mypy: incompatible type "Llama"; expected "type[Model]"
build(Llama).generate()    # mypy: "Model" has no attribute "generate"
```

第二个错误和 `freeze` 的一样，办法也一样，加一个类型变量：

```python title='type[T] 工厂：传哪个类，就返回哪个类的实例'
def build[T: Model](cls: type[T]) -> T:
    return cls()

build(Llama).generate()    # OK，返回类型是 Llama
```

Java 里对应的参数类型是 `Class<? extends Model>`：

```java title='Java 对应：Class 参数加反射'
<T extends Model> T build(Class<T> cls) throws Exception {
    return cls.getDeclaredConstructor().newInstance();
}
```

Python 的类可以直接调用，不需要反射。

插件注册表里存的就是类，值的类型写 `type[Model]`，写法见[《动态机制（上）》](/python-dynamic-mechanisms-reflection-and-class-creation.html)。

> [!NOTE] 抽象类不能直接传给 type[T]
> 参数写成 `type[AbstractModel]`，把抽象类自己传进去，mypy 会报 `Only concrete class can be given where "type[AbstractModel]" is expected`，因为函数里可能会创建它的实例。只想登记、不想创建时，也会遇到这个报错，改返回类型没有用。确认不会实例化，就在这一行加 `# type: ignore[type-abstract]`。

> [!NOTE] type[Model] 还是 Callable[..., Model]
> 只需要「调用后得到一个 `Model`」，写 `Callable[..., Model]`，类、工厂函数、`functools.partial` 都能传。还要访问类属性、调用类方法，或者做 `issubclass` 判断，才写 `type[Model]`。

### 5. 自定义泛型类

类也可以带类型变量，常见于容器：

```python title='泛型类 Stack：创建时确定元素类型'
class Stack[T]:
    def __init__(self) -> None:
        self._items: list[T] = []

    def push(self, item: T) -> None:
        self._items.append(item)

    def pop(self) -> T:
        return self._items.pop()

s = Stack[int]()
s.push(1)
s.push("a")
# mypy: Argument 1 to "push" of "Stack" has incompatible type "str"; expected "int"
```

旧写法是 `class Stack(Generic[T])`。和 Java 一样，运行时不检查元素类型，`s.push("a")` 真的执行时会成功。

### 6. Self：返回自己这个类的实例

类方法 `load` 返回当前类的实例。返回类型写死成 `"Config"`，子类调用时就不对了：

```python title='返回类型写 Self，子类调用时推断为子类'
from typing import Self

class Config:
    @classmethod
    def load_old(cls) -> "Config":
        return cls()

    @classmethod
    def load(cls) -> Self:
        return cls()

class TrainConfig(Config):
    lr = 0.1

TrainConfig.load_old().lr      # mypy: "Config" has no attribute "lr"
TrainConfig.load().lr          # OK，返回类型是 TrainConfig
```

返回 `self` 的链式调用、上下文管理器的 `__enter__`，也用 `Self`。Pydantic 的 `model_validate` 返回的就是 `Self`，所以 `UserModel.model_validate(...)` 会推断成 `UserModel`。

## 六、协变与逆变

`int` 可以传给要 `float` 的地方，检查器允许。那么 `list[int]` 能不能传给要 `list[float]` 的地方？

### 1. list[int] 为什么不能当 list[float] 传

`pad` 在列表末尾补一个 `0.5`：

```python title='把 list[int] 传给要 list[float] 的函数'
def pad(xs: list[float]) -> None:
    xs.append(0.5)

sizes: list[int] = [1, 2]
pad(sizes)
print(sizes)        # [1, 2, 0.5]
range(sizes[2])     # TypeError: 'float' object cannot be interpreted as an integer
```

`pad` 自己没有错，它收到的声明是 `list[float]`，往里加一个小数完全合法。`sizes` 的声明也没有错。问题出在传参那一步：两个名字指向同一个列表，对里面能装什么的约定却不一样。

![两个名字指向同一个列表，pad 写进去的 0.5 出现在 sizes 里](/img/in-post/python-type-expression-and-the-typing-toolbox-list-alias.svg)

所以检查器在传参的地方就拦下来：

```text title='mypy 拦在传参这一步'
error: Argument 1 to "pad" has incompatible type "list[int]";
       expected "list[float]"  [arg-type]
note: "list" is invariant -- see https://mypy.readthedocs.io/…#variance
note: Consider using "Sequence" instead, which is covariant
```

`invariant` 就是**不变**：`list[int]` 和 `list[float]` 之间没有任何兼容关系，尽管 `int` 和 `float` 之间有。

### 2. 只读为什么就安全

出错是因为 `pad` 往里写了东西。如果函数只读，就不会有问题：每个元素都是整数，当小数用没有关系。`Sequence` 没有任何写的方法，所以检查器允许：

```python title='只读的 Sequence 允许传 list[int]'
from collections.abc import Sequence

def total(xs: Sequence[float]) -> float:
    return sum(xs)

total(sizes)     # OK
```

`Sequence[int]` 可以当作 `Sequence[float]`，方向和元素类型一致，这叫**协变**。

实际写代码时记住一条就够了：**参数只读，就写 `Sequence`、`Mapping`、`Iterable`**。它们能接收的更多，也不会触发上一节的报错。

### 3. 回调的参数为什么反过来

函数的参数类型，方向是相反的。`on_err` 会用一个 `ValueError` 去调用传进来的回调：

```python title='回调能处理的范围，可以更宽，不能更窄'
from collections.abc import Callable

def on_err(cb: Callable[[ValueError], None]) -> None:
    cb(ValueError("bad"))

def wide(e: Exception) -> None: ...        # 什么异常都能处理
def narrow(e: UnicodeError) -> None: ...   # 只会处理编码错误

on_err(wide)       # OK
on_err(narrow)     # mypy: incompatible type "Callable[[UnicodeError], None]"
```

`Exception` 是 `ValueError` 的父类，`UnicodeError` 是它的子类。能处理所有异常的函数，当然能处理 `ValueError`；只会处理编码错误的函数，收到一个普通的 `ValueError` 就可能出错。

![on_err 送出一个 ValueError：参数更宽的回调接得住，更窄的接不住](/img/in-post/python-type-expression-and-the-typing-toolbox-callback.svg)

需要「接收 `ValueError` 的回调」，可以给「接收 `Exception` 的回调」。类型变宽了反而兼容，方向和元素类型相反，这叫**逆变**。

### 4. 三种关系合起来看

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：不变、协变与逆变：元素类型的兼容关系怎样传到外层类型
flowchart TB
    subgraph CO["协变：只读，方向相同"]
        direction LR
        A1["Sequence#91;int#93;"] -->|"可以当作"| A2["Sequence#91;float#93;"]
    end
    subgraph CT["逆变：回调的参数，方向相反"]
        direction LR
        B1["Callable#91;#91;Exception#93;, None#93;"] -->|"可以当作"| B2["Callable#91;#91;ValueError#93;, None#93;"]
    end
    subgraph IV["不变：既读又写，互不兼容"]
        direction LR
        C1["list#91;int#93;"] -.-|"不能互换"| C2["list#91;float#93;"]
    end
    CO ~~~ CT ~~~ IV
```

| 关系 | 什么时候 | 例子 | Java 对应 |
|---|---|---|---|
| 协变 | 只从里面读 | `Sequence`、`Iterable`、`Mapping` 的值 | `? extends T` |
| 逆变 | 只往里面送 | `Callable` 的参数 | `? super T` |
| 不变 | 又读又写 | `list`、`dict`、`set` | 默认 |

Table: 协变、逆变与不变

Java 由使用方在传参处写通配符，Python 由定义容器的一方决定，使用方不用写。

> [!NOTE] 自己定义泛型接口时，方向怎么声明
> 3.12 的写法不用声明，检查器按 `T` 出现的位置推断。下面的 `T` 只出现在返回值上，推断为协变：
>
> ```python
> class Reader[T](Protocol):
>     def read(self) -> T: ...
> ```
>
> 旧写法要自己声明：`T_co = TypeVar("T_co", covariant=True)`，逆变是 `contravariant=True`。忘了写，mypy 会提示 `Invariant type variable "T" used in protocol where covariant one is expected`。名字以 `_co`、`_contra` 结尾只是习惯。

## 七、函数的类型

### 1. Callable：回调的签名

参数是一个函数时，用 `Callable[[参数类型], 返回类型]` 写明它的签名：

```python title='Callable 写明回调要接收什么、返回什么'
from collections.abc import Callable

def apply(fn: Callable[[int, int], int], a: int, b: int) -> int:
    return fn(a, b)

apply(max, 1, 2)    # OK
apply(len, 1, 2)    # mypy: incompatible type "Callable[[Sized], int]"
```

不关心参数时写 `Callable[..., int]`，三个点表示任意参数，传参时也就不再检查。

`Callable` 写不出关键字参数和默认值。需要时改用[第八章](#八接口abc-与-protocol)的 `Protocol`，在里面定义 `__call__`。

### 2. overload：参数不同，返回类型不同

`fetch` 按 `as_json` 返回字典或者字符串：

```python title='返回类型写成联合，调用方每次都要再判断'
def fetch(url: str, as_json: bool = False) -> dict[str, int] | str: ...

fetch("u").upper()
# mypy: Item "dict[str, int]" of "dict[str, int] | str" has no attribute "upper"
```

写代码的人知道没有传 `as_json` 时一定返回字符串，但签名没有说。`overload` 把两种对应关系分别写出来：

```python title='用 overload 写出参数和返回类型的对应关系'
from typing import Literal, overload

@overload
def fetch(url: str, as_json: Literal[True]) -> dict[str, int]: ...
@overload
def fetch(url: str, as_json: Literal[False] = False) -> str: ...

def fetch(url: str, as_json: bool = False) -> dict[str, int] | str:
    return {"n": 1} if as_json else "text"

fetch("u").upper()        # OK，返回 str
fetch("u", True)["n"]     # OK，返回 dict
```

带 `@overload` 的几个只给检查器看，运行时只有最后一个。这和 Java 的重载不同，Java 的每个重载都是一个真正的方法。

PyTorch 优化器的 `step` 也是这样写的（v2.14.0，`torch/optim/optimizer.py`）：不传 `closure` 返回 `None`，传了就返回 loss：

```python title='PyTorch 的 Optimizer.step（节选）'
@overload
def step(self, closure: None = None) -> None: ...

@overload
def step(self, closure: Callable[[], float]) -> float: ...
```

返回类型不随参数变化时，不需要 `overload`，一个签名加默认值就够了。

> [!WARNING] 传变量时可能一个都匹配不上
> 上面两个签名只接收字面量 `True` 和 `False`。调用方写 `fetch("u", flag)`，`flag` 是一个 `bool` 变量时，mypy 报 `No overload variant of "fetch" matches argument types "str", "bool"`。要支持这种调用，得再加一个 `as_json: bool`、返回联合类型的签名。

### 3. 装饰器丢了什么

给 `add` 加一个打印日志的装饰器，然后少传一个参数：

```python title='没有注解的装饰器，参数写错也查不出来'
from functools import wraps

def logged(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        print(f"calling {fn.__name__}")
        return fn(*args, **kwargs)
    return wrapper

@logged
def add(a: int, b: int) -> int:
    return a + b

add("x")     # mypy 不报错
# 运行时：TypeError: add() missing 1 required positional argument: 'b'
```

`add` 本来写了完整的注解。加上装饰器后，mypy 看到的 `add` 是 `Any`，因为 `logged` 没有说自己返回什么。

第一个想到的改法是给装饰器标上 `Callable`，用 `R` 连起返回类型：

```python title='用 Callable[..., R]：返回类型保住了，参数还是不检查'
from collections.abc import Callable
from typing import Any

def logged[R](fn: Callable[..., R]) -> Callable[..., R]:
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> R:
        print(f"calling {fn.__name__}")
        return fn(*args, **kwargs)
    return wrapper
```

现在检查器知道 `add` 返回 `int`，但参数是 `...`，`add("x")` 仍然不报错。

### 4. ParamSpec：把参数表整个带过去

缺的是一个能代表「整个参数表」的变量。`T` 只能代表一个类型，`**P` 代表一组参数，包括名字、默认值和关键字参数：

```python title='用 ParamSpec 保住完整的参数表'
def logged[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        print(f"calling {fn.__name__}")
        return fn(*args, **kwargs)
    return wrapper
```

装饰后的 `add` 仍是 `(a: int, b: int) -> int`，两个错误都查得出来：

```text title='参数少了、类型错了，mypy 都能指出'
error: Missing positional argument "b" in call to "add"  [call-arg]
error: Argument 1 to "add" has incompatible type "str"; expected "int"  [arg-type]
```

![三种装饰器写法各保住了 add 签名的哪一部分](/img/in-post/python-type-expression-and-the-typing-toolbox-paramspec.svg)

vLLM 查询 GPU 信息的函数都加了这样一个装饰器：进函数前初始化 NVML，出来时关闭（v0.35.0，`vllm/platforms/cuda.py`）。`_P` 和 `_R` 是旧写法的 `ParamSpec("_P")` 和 `TypeVar("_R")`：

```python title='vLLM 的 with_nvml_context'
def with_nvml_context(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    @wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        pynvml.nvmlInit()
        try:
            return fn(*args, **kwargs)
        finally:
            pynvml.nvmlShutdown()

    return wrapper
```

### 5. Concatenate：装饰器替调用方填掉一个参数

分布式训练里，很多函数的第一个参数是当前进程的编号 `rank`。装饰器可以自动填上，调用方就不用传：

```python title='with_rank 填掉第一个参数'
from typing import Concatenate

def with_rank[**P, R](fn: Callable[Concatenate[int, P], R]) -> Callable[P, R]:
    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        rank = torch.distributed.get_rank()
        return fn(rank, *args, **kwargs)
    return wrapper

@with_rank
def log_metrics(rank: int, loss: float, step: int) -> None:
    if rank == 0:
        print(f"step {step}: loss={loss:.4f}")

log_metrics(0.5, 100)       # OK，签名变成 (loss: float, step: int)
log_metrics(0, 0.5, 100)    # mypy: Too many arguments for "log_metrics"
```

`Concatenate[int, P]` 把参数表拆成两段：开头是一个 `int`，剩下的是 `P`。装饰器返回的函数只有 `P`，开头那个参数就从签名里去掉了。

PyTorch 用它的方式略有不同：输入和输出都写 `Concatenate[_TensorLike, _P]`，参数没有变少，只是要求第一个参数必须是张量（v2.14.0，`torch/_tensor.py`）。

## 八、接口：ABC 与 Protocol

### 1. ABC：没有实现全，就不能创建

推理引擎可以把模型放在一个进程、多个进程或者 Ray 集群上执行。vLLM 为此定义了一个抽象基类 `Executor`，每种方式写一个子类。它的骨架是这样的（v0.35.0，`vllm/v1/executor/abstract.py`）：

```python title='vLLM 的 Executor（节选）'
class Executor(ABC):
    @abstractmethod
    def _init_executor(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def check_health(self) -> None:
        """Checks if the executor is healthy. If not, it should raise an
        exception."""
        raise NotImplementedError
```

写子类时漏了一个方法，创建实例就会失败。用一个缩小的例子来试：

```python title='漏了 check_health，创建实例时报错'
from abc import ABC, abstractmethod

class Executor(ABC):
    @abstractmethod
    def execute_model(self, batch: list[int]) -> list[int]: ...

    @abstractmethod
    def check_health(self) -> None: ...

    def ping(self) -> str:          # 普通方法，子类直接继承
        return "pong"

class GpuExecutor(Executor):
    def execute_model(self, batch: list[int]) -> list[int]:
        return batch

GpuExecutor()
# TypeError: Can't instantiate abstract class GpuExecutor
# without an implementation for abstract method 'check_health'
```

mypy 也会指出同一行：`Cannot instantiate abstract class "GpuExecutor" with abstract attribute "check_health"`。即使没有人运行检查器，错误也会在启动时出现，而不是等到第一次健康检查。

> [!NOTE] nn.Module 不是 ABC
> PyTorch 的 `nn.Module` 要求子类实现 `forward`，但它没有继承 `ABC`。忘了写 `forward`，模型照样能创建，第一次调用时才抛 `NotImplementedError`。

### 2. Protocol：有这些方法就算

`ABC` 要求对方继承你的类。如果对象来自第三方库，就做不到。`Protocol` 只列出需要哪些方法，不要求继承：

```python title='Conn 没有继承 Closeable，也能传'
from typing import Protocol

class Closeable(Protocol):
    def close(self) -> None: ...

def cleanup(resource: Closeable) -> None:
    resource.close()

class Conn:
    def close(self) -> None:
        print("closed")

class Bad:
    def shutdown(self) -> None: ...

cleanup(Conn())     # OK
cleanup(Bad())
# mypy: Argument 1 to "cleanup" has incompatible type "Bad"; expected "Closeable"
```

不检查就运行，`cleanup(Bad())` 会在 `resource.close()` 那一行抛 `AttributeError`。

检查器比较的不只是方法名，还有参数和返回类型。所以 `Protocol` 也可以描述 `Callable` 写不出的签名，例如带关键字参数的回调：

```python title='用 __call__ 描述带关键字参数的回调'
class OnToken(Protocol):
    def __call__(self, token: str, *, finished: bool = False) -> None: ...

def stream(cb: OnToken) -> None:
    cb("hi", finished=True)

def on_token(token: str) -> None: ...

stream(on_token)
# mypy: incompatible type "Callable[[str], None]"; expected "OnToken"
```

### 3. 怎么选

![ABC 看继承关系，Protocol 逐个比对方法](/img/in-post/python-type-expression-and-the-typing-toolbox-abc-protocol.svg)

| 你要的是 | 选 | vLLM 里的例子 |
|---|---|---|
| 子类没实现全，启动时就失败 | `ABC` | `Executor` |
| 子类共用一部分实现 | `ABC` | `Executor` 里的公共方法 |
| 接收第三方的对象，没法让它继承 | `Protocol` | |
| 只问「有没有这个能力」 | `Protocol` | `SupportsLoRA` |

Table: 按需要选 ABC 或 Protocol

vLLM 支持几百种模型，其中一部分支持 LoRA（一种在原模型旁边加小矩阵的微调方法）。模型已经继承了 `nn.Module`，「支持 LoRA」是额外的一种能力，用 `Protocol` 来写最合适。引擎加载模型后调用 `supports_lora(model)` 判断，它的返回类型是 `TypeIs[SupportsLoRA]`，判断之后就能直接访问 LoRA 相关的属性，正好用上[第四章](#四自己写收窄函数typeguard-与-typeis)讲的收窄。

Java 的 `interface` 更接近 `ABC`：必须写 `implements` 才算。`Protocol` 在 Java 里没有对应。

> [!NOTE] Protocol 里的方法也可以有实现
> 显式继承 `Protocol` 的类能拿到里面的普通方法和默认属性。`SupportsLoRA` 就带着 `supports_lora = True` 这样的默认值，vLLM 的模型类写上继承，就不必再声明一遍。没有继承、只是方法对得上的类，拿不到这些。

### 4. isinstance 能不能判断 Protocol

默认不能。给 `Protocol` 加上 `@runtime_checkable` 之后可以，但它**只看有没有这个名字，不看参数**：

```python title='runtime_checkable 不检查参数'
from typing import Protocol, runtime_checkable

@runtime_checkable
class Sender(Protocol):
    def send(self, data: bytes) -> int: ...

class Fake:
    def send(self): ...          # 参数不对

isinstance(Fake(), Sender)       # True
```

所以加载插件时，不能只靠它确认插件写对了，怎样检查得更全见[《动态机制（下）》](/python-dynamic-mechanisms-building-a-plugin-system.html)。

### 5. Final 与 ClassVar：类里的常量和共享属性

接口和基类里常见这两个标记：

```python title='Final 不让改，ClassVar 表示属于类'
from typing import ClassVar, Final

class Engine:
    MAX_RETRIES: Final = 3              # 不允许再赋值
    supports_pp: ClassVar[bool] = False # 属于类，不属于某个实例

Engine.MAX_RETRIES = 4                  # mypy: Cannot assign to final attribute "MAX_RETRIES"
```

- **`Final`** 类似 Java 的 `final` 字段，但只有检查器管，运行时照样能改。不允许子类重写的**方法**，用装饰器 `@final`。
- **`ClassVar`** 类似 Java 的 `static` 字段。它对 dataclass 和 Pydantic 有实际作用：标了 `ClassVar` 的属性不会变成构造参数。

## 九、TypedDict：固定键的字典

### 1. 写错键名会怎样

请求经常以字典的形式在函数之间传递。把 `prompt` 误写成 `promt`，字典本身不会有意见，直到有人去取它：

```python title='键名写错，隔了几层才报错'
def preprocess(p: dict) -> dict:
    return p

def tokenize(p: dict) -> list[int]:
    return [ord(c) for c in p["prompt"]]

def generate(p: dict) -> int:
    return len(tokenize(preprocess(p)))

generate({"promt": "hi"})      # 在 tokenize 里抛 KeyError: 'prompt'
```

写错的地方在最后一行，报错的地方在 `tokenize`。`TypedDict` 把字典有哪些键、值是什么类型写下来：

```python title='用 TypedDict 写明有哪些键'
from typing import TypedDict

class TextPrompt(TypedDict):
    prompt: str

def generate(p: TextPrompt) -> int: ...

generate({"promt": "hi"})
```

mypy 报错的位置就是写错的那一行：

```text title='mypy 指出缺哪个键、多了哪个键'
error: Missing key "prompt" for TypedDict "TextPrompt"  [typeddict-item]
error: Extra key "promt" for TypedDict "TextPrompt"  [typeddict-unknown-key]
```

运行时它就是一个普通字典，`type(...)` 是 `dict`，没有任何检查。

### 2. 必需键与可选键

vLLM 接收的提示就是用 `TypedDict` 定义的（v0.35.0，`vllm/inputs/llm.py`）。多个类共用的可选键放在父类里：

```python title='vLLM 的 TextPrompt 与 TokensPrompt（节选）'
class _PromptOptions(TypedDict):
    cache_salt: NotRequired[str]

class TextPrompt(_PromptOptions):
    prompt: str

class TokensPrompt(_PromptOptions):
    prompt_token_ids: list[int]
    prompt: NotRequired[str]
```

没有标记的键必须有，标了 `NotRequired` 的可以没有。所以用户可以直接写：

```python title='直接传字典，不用先构造对象'
llm.generate({"prompt": "hi"})
llm.generate({"prompt_token_ids": [1, 2, 3], "cache_salt": "tenant-a"})
```

`NotRequired` 和[第三章](#三一个值有几种可能)的 `None` 不是一回事：前者是没有这个键，后者是有键、值为 `None`。

> [!WARNING] 直接取可选键，mypy 不会提醒
> `p["cache_salt"]` 在键不存在时抛 `KeyError`，mypy 2.5.0 默认不报错。取可选键要用 `p.get("cache_salt")`，它的类型是 `str | None`，后面就会被要求判断。

所有键都可选时，写 `class Options(TypedDict, total=False)`，不用每个都标。

### 3. 约束关键字参数

`**kwargs: Any` 接收任何关键字参数，写错名字查不出来。用 `Unpack` 把 `TypedDict` 展开，就能限定有哪些：

```python title='用 Unpack 限定关键字参数'
from typing import TypedDict, Unpack

class Options(TypedDict, total=False):
    timeout: float
    retries: int

def request(url: str, **kwargs: Unpack[Options]) -> str: ...

request("https://example.com", timeout=5.0)    # OK
request("https://example.com", timeuot=5.0)
# mypy: Unexpected keyword argument "timeuot" for "request"; did you mean "timeout"?
```

参数不多时，直接写成函数的关键字参数更清楚。这种写法适合一组参数要原样转交给另一个函数的情况。

### 4. 和 dataclass、Pydantic 的分工

三者都能描述「有哪些字段」：

| 工具 | 运行时是什么 | 会不会检查数据 | 适合 |
|---|---|---|---|
| `TypedDict` | 普通 `dict` | 不会 | 数据本来就是字典，不想转换 |
| `dataclass` | 一个新的类 | 不会 | 程序内部传递 |
| Pydantic | 一个新的类 | 创建时检查 | 来自外部的数据 |

Table: TypedDict、dataclass 与 Pydantic 的分工

怎么选、怎么组合，见[《数据契约设计》的「选型」一章](/python-data-contract-design-dataclass-pydantic-and-settings.html#七选型边界校验一次内部自由传递)。

## 十、Annotated：给运行时库留的信息

### 1. 类型后面挂的东西，谁来读

`limit` 是一个整数，而且应该在 1 到 100 之间。类型只能表达前一半，后一半可以挂在类型后面：

```python title='Annotated：第一个是类型，后面是附加信息'
from typing import Annotated, get_type_hints

def list_items(limit: Annotated[int, "1..100"] = 10) -> int:
    return limit

list_items(9999)          # 9999，没有人检查

get_type_hints(list_items)
# {'limit': <class 'int'>, 'return': <class 'int'>}
get_type_hints(list_items, include_extras=True)
# {'limit': typing.Annotated[int, '1..100'], 'return': <class 'int'>}
```

对 mypy 来说，`Annotated[int, ...]` 就是 `int`，后面的内容它不看。解释器也不看。只有主动去读的库才会用到，用 `include_extras=True` 就能取出来。

### 2. Pydantic 和 FastAPI 怎么用它

这两个库约定了自己认得的附加信息：

```python title='Pydantic 与 FastAPI 读取的附加信息'
from typing import Annotated
from fastapi import FastAPI, Header, Query
from pydantic import BaseModel, Field

class GenerateRequest(BaseModel):
    prompt: Annotated[str, Field(min_length=1)]
    max_tokens: Annotated[int, Field(ge=1, le=4096)] = 16

app = FastAPI()

@app.get("/items")
async def list_items(
    token: Annotated[str, Header()],
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
) -> list[int]: ...
```

- **`Field(ge=1)`**：Pydantic 在定义类时读到，创建实例时检查。
- **`Header()`**：FastAPI 在注册路由时读到，请求来时从请求头里取这个参数。

类似 Java 里 `@Size(max = 50)` 这样的参数注解：注解自己什么都不做，由 Hibernate Validator 或 Spring 去读。区别是 Python 把它放在类型里面，所以可以起名复用：`type Limit = Annotated[int, Query(ge=1, le=100)]`。

这些库怎样在运行时读到注解，是[《类型信息的分发与消费》](/python-type-information-distribution-and-consumption.html)的内容。

## 十一、TYPE_CHECKING 与注解的求值时机

### 1. 只给检查器看的导入

有些类只在注解里用到，为它导入一个模块却有代价：模块可能很大，也可能反过来又导入了当前模块，形成循环。`TYPE_CHECKING` 在运行时是 `False`，检查器则当它是 `True`，所以下面的导入只有检查器会看：

```python title='导入放进 if TYPE_CHECKING，运行时跳过'
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from heavy import HeavyClass

def process(obj: HeavyClass) -> None: ...
```

这种写法很常见：vLLM v0.35.0 里有 629 个文件用到它。

### 2. 导入被跳过，注解为什么不报错

上面这段代码在 Python 3.12 上其实会报错：

```text title='Python 3.12：定义函数时就报错'
    def process(obj: HeavyClass) -> None: ...
                     ^^^^^^^^^^
NameError: name 'HeavyClass' is not defined
```

因为在 3.13 及之前，解释器执行到 `def` 时，会**计算**每个注解的值，再存进函数的 `__annotations__`。`HeavyClass` 没有导入，计算时就找不到。

有两种办法让它不计算：

- 给注解加引号：`obj: "HeavyClass"`，存进去的就是一个字符串；
- 在文件开头写 `from __future__ import annotations`，整个文件的注解都按字符串保存。

vLLM 的 `platforms/cuda.py` 用的是第二种。

3.14 改了规则：注解在**第一次被读取时**才计算。同一段代码不加引号也能正常运行，直到有人去读 `process.__annotations__`，才抛出同样的 `NameError`。

| 写法 | 3.13 及之前 | 3.14 起 |
|---|---|---|
| 直接写 `HeavyClass` | 执行到 `def` 就抛 `NameError` | 正常，读取注解时才抛 |
| 加引号，或者用 `__future__` 导入 | 正常 | 正常 |

Table: 注解里的名字没有导入时，不同版本的结果

### 3. 代价：运行时读注解的库找不到名字

Pydantic 在定义类时就要读注解，才知道每个字段是什么类型。把字段用到的类放进 `TYPE_CHECKING`，它就找不到了：

```python title='Pydantic 的字段类型只在检查时导入'
from __future__ import annotations
from typing import TYPE_CHECKING
from pydantic import BaseModel

if TYPE_CHECKING:
    from heavy import HeavyClass

class Request(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    obj: HeavyClass

Request(obj=1)
```

```text title='创建实例时报错'
pydantic.errors.PydanticUserError: `Request` is not fully defined;
you should define `HeavyClass`, then call `Request.model_rebuild()`.
```

3.14 去掉第一行的 `__future__` 导入，结果也一样，因为 Pydantic 主动去读了注解。

FastAPI 更隐蔽。接口参数的类型放进 `TYPE_CHECKING` 之后，服务能正常启动，但它认不出这是请求体，把参数当成了查询参数：

```python title='请求体的类型只在检查时导入，接口变了样'
if TYPE_CHECKING:
    from models import GenerateRequest      # 一个 Pydantic 模型

@app.post("/generate")
async def generate(req: GenerateRequest) -> str:
    return req.prompt

# POST /generate，请求体 {"prompt": "hi"}
# 422 {"detail": [{"type": "missing", "loc": ["query", "req"], "msg": "Field required", ...}]}
```

所以规则是：**只有检查器会看的注解，才能把导入放进 `TYPE_CHECKING`**。Pydantic 模型的字段、FastAPI 接口函数的参数，都会在运行时被读取，它们的类型要正常导入。

## 十二、附录：速查表

### 1. typing 速查表

| 工具 | 加入版本 | 用来说什么 | Java 对应 |
|---|---|---|---|
| `list[str]` | 3.9 | 容器里装什么 | `List<String>` |
| `X ∣ Y` | 3.10 | 几种类型之一 | sealed interface |
| `X ∣ None` | 3.10 | 可能没有，旧写法 `Optional[X]` | 无直接对应 |
| `type` 语句 | 3.12 | 给类型起名，旧写法 `TypeAlias` | 无 |
| `Literal` | 3.8 | 只能取这几个值 | `enum` |
| `assert_never` | 3.11 | 所有取值都处理过了 | `switch` 的穷尽检查 |
| `Any` | 3.5 | 不检查 | 裸类型 `List` |
| `cast` | 3.5 | 让检查器相信我 | `(Type) obj`，但不抛异常 |
| `TypeGuard` | 3.10 | 返回 True 时是这个类型 | 无 |
| `TypeIs` | 3.13 | 返回 False 时也确定不是 | 无 |
| `[T]`、`TypeVar` | 3.12、3.5 | 两处是同一个类型 | `<T>` |
| `type[C]` | 3.9 | 类本身，不是实例 | `Class<? extends C>` |
| `Self` | 3.11 | 当前类的实例 | 无 |
| `Callable` | 3.5 | 回调的签名 | 函数式接口 |
| `overload` | 3.5 | 参数不同，返回类型不同 | 方法重载 |
| `ParamSpec` | 3.10 | 整个参数表 | 无 |
| `Concatenate` | 3.10 | 参数表前面的一段 | 无 |
| `ABC` | 3.4 | 必须继承，必须实现全 | `abstract class` |
| `Protocol` | 3.8 | 有这些方法就算 | 无 |
| `Final` | 3.8 | 不能再赋值 | `final` |
| `ClassVar` | 3.5.3 | 属于类，不属于实例 | `static` |
| `TypedDict` | 3.8 | 字典有哪些键 | record |
| `NotRequired` | 3.11 | 这个键可以没有 | 无 |
| `Annotated` | 3.9 | 给库读的附加信息 | 参数注解 |
| `TYPE_CHECKING` | 3.5.2 | 只给检查器看的导入 | 无 |

Table: typing 工具速查

### 2. collections.abc 速查表

| 类型 | 需要实现的方法 | 什么时候写 |
|---|---|---|
| `Iterable` | `__iter__` | 只遍历一遍 |
| `Iterator` | `__iter__`、`__next__` | 生成器的返回值 |
| `Sequence` | `__getitem__`、`__len__` | 要下标、要长度，不修改 |
| `MutableSequence` | 再加 `__setitem__`、`__delitem__`、`insert` | 要修改 |
| `Mapping` | `__getitem__`、`__iter__`、`__len__` | 只按键读取 |
| `MutableMapping` | 再加 `__setitem__`、`__delitem__` | 要修改 |
| `Hashable` | `__hash__` | 要当字典的键 |

Table: collections.abc 的常用类型

> [!NOTE] 自己写的类，算不算 Iterable 或 Sequence
> 有 `__iter__` 的类自动算 `Iterable`，`issubclass` 返回 `True`。`Sequence` 不会自动识别：只写了 `__getitem__` 和 `__len__` 的类，`issubclass(B, Sequence)` 是 `False`，要显式继承它，或者调用 `Sequence.register(B)`。`register` 不检查方法有没有写。

### 3. Java 与 Python 泛型对照

| 对比项 | Java | Python |
|---|---|---|
| 谁来检查 | 编译器，不通过就不能运行 | mypy、pyright，不通过也能运行 |
| 运行时还有没有类型实参 | 对象没有，声明处可以用反射读 | 对象没有，声明处可以用 `get_type_hints` 读 |
| 上界 | `<T extends Number>` | `[T: Number]` |
| 多个上界 | `<T extends A & B>` | 不支持，用一个 `Protocol` 合并 |
| 协变与逆变 | 使用方写通配符 | 定义方决定 |
| 接口 | 必须 `implements` | `ABC` 要继承，`Protocol` 不用 |

Table: Java 与 Python 泛型对照

## 十三、本文小结

- **先说清一个值可能是什么**：`int | None` 让人不会忘记判断，`Literal` 拦住拼错的字符串，`assert_never` 指出漏掉的分支。检查器靠收窄跟上 `if` 的判断；判断提成函数后，用 `TypeIs` 或 `TypeGuard` 说明返回值的含义。
- **再说清输入和输出怎么对应**：类型变量把两处连起来，`ParamSpec` 把整个参数表连起来，`overload` 逐条写出对应关系。只读的参数写 `Sequence`，能接收的更多。
- **对象和数据长什么样**：要子类实现全，用 `ABC`；只要求有某些方法，用 `Protocol`；数据就是字典，用 `TypedDict`。
- **最后是留给运行时的信息**：`Annotated` 挂的内容只有主动读它的库会用。注解在运行时会被读取的，它的类型就不能放进 `TYPE_CHECKING`。

**落地顺序**：给已有项目加类型时，可以按这个顺序来：

1. 先给函数的参数和返回值写注解，尤其是可能为 `None` 的。
2. 只能取几个值的字符串改成 `Literal`，分支末尾加 `assert_never`。
3. 给公用的装饰器补上 `ParamSpec`，否则被装饰的函数都查不了。
4. 跨函数传递的字典改成 `TypedDict` 或 dataclass。
5. 泛型和协变只在写公共库时用到，遇到报错再回来看。

写下来的类型怎样随包发布，mypy 和 Pydantic 各自怎样读取它，是[《类型信息的分发与消费》](/python-type-information-distribution-and-consumption.html)的内容。

## 十四、自测

1. 一个项目运行 mypy 没有报错，能说明每个函数的类型都对吗？

   <details markdown="1"><summary>答案</summary>

   不能。没有写注解的函数，mypy 默认不检查函数体；类型是 `Any` 的值，做什么都不报错；`cast` 和 `TypeIs` 的内容，检查器只能相信作者。打开 `strict` 可以要求每个函数都写注解。

   </details>

2. 下面的 `retry` 加在 `infer` 上之后，mypy 认为 `infer("x")` 有没有问题？

   ```python
   def retry[R](fn: Callable[..., R]) -> Callable[..., R]: ...

   @retry
   def infer(prompt: str, max_tokens: int) -> str: ...
   ```

   <details markdown="1"><summary>答案</summary>

   认为没有问题。`Callable[..., R]` 只保住了返回类型，参数是任意的，所以少传 `max_tokens` 查不出来。改成 `def retry[**P, R](fn: Callable[P, R]) -> Callable[P, R]` 才会报缺少参数。

   </details>

3. 有一个函数 `is_gpu_tensor(x: Tensor | None)`，在 `x` 是张量并且在 GPU 上时返回 `True`。返回类型应该写 `TypeIs[Tensor]` 还是 `TypeGuard[Tensor]`？

   <details markdown="1"><summary>答案</summary>

   `TypeGuard[Tensor]`。返回 `False` 时，`x` 可能是 `None`，也可能是 CPU 上的张量，不能断定「不是张量」。写成 `TypeIs`，检查器会认为 `else` 里只剩 `None`，把 CPU 张量漏掉。

   </details>

4. 函数写成 `def total(xs: list[float]) -> float`，传入一个声明为 `list[int]` 的变量，mypy 报错吗？参数改成 `Sequence[float]` 呢？

   <details markdown="1"><summary>答案</summary>

   第一种报错，第二种不报。`list` 可以写，如果允许，`total` 就能往里加一个 `0.5`，调用方的 `list[int]` 里就混进了小数。`Sequence` 只能读，把整数当小数读没有问题。

   </details>

5. 一个 FastAPI 接口的参数类型是 `GenerateRequest`。为了加快启动，有人把它的导入移进了 `if TYPE_CHECKING:`，并在文件开头加了 `from __future__ import annotations`。mypy 会报错吗？运行会有问题吗？

   <details markdown="1"><summary>答案</summary>

   mypy 不报错，它看得到这个导入。运行有问题，而且不容易看出来：FastAPI 注册路由时解析不出 `GenerateRequest`，也没有抛异常，而是把这个参数当成了 URL 里的查询参数。服务正常启动，之后每个请求都返回 422，提示 `query` 里缺少这个字段。

   </details>

[^q0]: 「可能没有」写 `X | None`，「只能取这几个值」写 `Literal`，两者都靠收窄在各个分支里生效（[第三章](#三一个值有几种可能)）；输出类型随输入变化，用类型变量，传类进去就写 `type[T]`（[第五章](#五泛型输出类型跟着输入走)），返回类型由参数的取值决定时用 `overload`；装饰器不丢签名用 `ParamSpec`，要填掉前面的参数再加 `Concatenate`（[第七章](#七函数的类型)）；有固定键的 dict 写 `TypedDict`，可以没有的键标 `NotRequired`（[第九章](#九typeddict固定键的字典)）。
[^q1]: 解释器自己不拿注解检查任何东西。3.13 及之前，执行到 `def` 或类体时计算注解的值，存进 `__annotations__`，名字找不到就抛 `NameError`；3.14 起第一次读取时才计算。用到它的是主动去读的库，例如 Pydantic 在定义类时读字段类型，FastAPI 在注册路由时读参数类型（[第十章](#十annotated给运行时库留的信息)、[第十一章](#十一type_checking-与注解的求值时机)）。
