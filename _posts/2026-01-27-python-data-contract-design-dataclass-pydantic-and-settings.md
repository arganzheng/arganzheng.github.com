---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（09）：类型系统（下）——数据契约设计"
subtitle: "Type System III: Data Contract Design"
tags: [Python]
catalog: true
date: 2026-01-27 18:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、Pydantic v2.14.4 发布于本文日期之后。

前两篇沿着"类型信息如何流动"展开：[《类型表达与 typing 工具箱》](/python-type-expression-and-the-typing-toolbox.html)讲怎么写（`typing` 工具箱），[《类型信息的分发与消费》](/python-type-information-distribution-and-consumption.html)讲怎么分发、谁消费（存根、mypy、运行时读注解）。本篇的组织轴切换——不再讨论类型信息本身，而是讨论**用这些能力去构建什么**：数据契约。

所谓数据契约，就是对"一组数据长什么样"的正式约定。在 AI Infra 里它无处不在：推理服务的请求体与响应体、训练任务的配置文件、模型仓库里的元数据、Worker 之间传递的消息。Java 工程师熟悉的 Bean Validation、Jackson、`@ConfigurationProperties` 在这里对应的是 `@dataclass`、Pydantic `BaseModel`、`BaseSettings`——但它们不是一一对应的翻译，而是同一份类型注解的三种消费方式，各有适用位置。

本篇围绕的核心问题是：

> **什么时候用 `@dataclass`、什么时候上 Pydantic、什么时候 `TypedDict` 就够？校验该发生在哪里，序列化与配置怎么跟着契约走？[^q0]**

答案的骨架是中篇末尾那句话——**边界要校验，内部要干净**：外部数据进门时用 Pydantic 解析和校验，内部可以用不自动校验的 `@dataclass` 传递，由 mypy 检查代码中的类型使用。内部对象若仍会被修改，业务不变量还需要由接口和测试维护，注解不会替程序兜底。

## 一、总览

本篇按「`@dataclass` 不校验 → Pydantic 补上校验 → 契约怎么进出 → 契约怎么随版本演进 → 配置是契约的特例 → 选型」组织。第二章的 `@dataclass` 消掉了模板代码，但不校验；第三章的 Pydantic 把类型和约束变成可执行的解析与校验；第四章讲契约怎么从 YAML / JSON 读进来、怎么导出、怎么生成 Schema；第五章讲字段改名、增删和多版本并存时，新旧读写方怎么都不出错；第六章讲来源是环境变量和 `.env` 的配置；第七章把前面几章收成选型原则：边界用 Pydantic 校验一次，内部用 `@dataclass` 传递。第八章是 Java 对照速查。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：dataclass 的局限引出 Pydantic，再讲契约的进出、演进与配置，最后收成选型原则
flowchart TB
    C2["<b>dataclass（第二章）</b><br/>• 由类型标注生成 __init__、__repr__、__eq__<br/>• __post_init__ 手工校验及其局限<br/>• frozen 与 slots"]
    C3["<b>Pydantic（第三章）</b><br/>• 一处声明：静态检查、运行时校验、Schema<br/>• 类型强制转换与 Field 约束<br/>• ValidationError 聚合全部错误<br/>• 哪些操作不会校验"]
    C4["<b>序列化、反序列化与 Schema（第四章）</b><br/>• model_dump / model_dump_json 导出<br/>• model_json_schema 与 OpenAPI<br/>• 解析 YAML / JSON 配置文件"]
    C5["<b>契约演进（第五章）</b><br/>• 改名分三阶段：双读、写新名、删旧名<br/>• 别名 AliasChoices 与 serialization_alias<br/>• 新增字段的默认值与 extra 策略<br/>• 废弃字段与版本号判别联合"]
    C6["<b>BaseSettings（第六章）</b><br/>• 从环境变量和 .env 读取<br/>• 先定来源与优先级，再校验<br/>• 多环境配置"]
    C7["<b>选型（第七章）</b><br/>• TypedDict、dataclass、Pydantic 对比<br/>• 选型决策树<br/>• 边界校验一次，内部自由传递"]
    C8["<b>附：Java 对照（第八章）</b><br/>• Java 技术栈与 Python 工具逐项对应"]
    C2 -->|"不校验，外部数据挡不住"| C3
    C3 -->|"契约还要能读进来、导出去"| C4
    C4 -->|"字段名和形状会随版本变"| C5
    C5 -->|"来源换成环境变量和 .env"| C6
    C6 -->|"三种载体各放在哪"| C7
    C7 -->|"对照 Java 的技术栈"| C8
```

**说明**：

- **dataclass**：`@dataclass` 由类型标注生成构造函数等样板方法，但不校验字段；`__post_init__` 能补手工校验，字段一多就难维护（[第二章](#二dataclass标准库的数据类)）。
- **Pydantic**：`BaseModel` 把类型和 `Field` 约束变成可执行的解析与校验，一次报出所有错误；赋值、`model_copy` 等几种操作默认不校验；同一个类定义同时服务静态检查、运行时校验和 Schema 生成（[第三章](#三pydantic带校验的数据模型)）。
- **序列化、反序列化与 Schema**：契约还包括怎么进来、怎么出去、怎么被外部理解：`model_dump` 导出，`model_json_schema` 生成 Schema，配置文件读成 dict 后交给 `model_validate`（[第四章](#四序列化反序列化与-schema-生成)）。
- **契约演进**：写方和读方不能同时升级，一次改名拆成双读、写新名、删旧名三次发布；新增字段要有默认值，`extra` 策略决定旧服务端怎么对待新字段；结构大改时用版本号字段 + 判别联合，在入口升级到最新版本（[第五章](#五契约演进字段改名增删与多版本并存)）。
- **BaseSettings**：配置的数据源是环境变量和 `.env`，内容全是字符串；先按优先级选定来源，再校验，失败就在启动时退出（[第六章](#六basesettings配置即契约)）。
- **选型**：外部数据用 Pydantic，内部传递用 `@dataclass`，已有且可信的 dict 用 `TypedDict` 约束形状（[第七章](#七选型边界校验一次内部自由传递)）。
- **Java 对照**：Java 里由 `record`、Bean Validation、Jackson、`@ConfigurationProperties` 拼起来的职责，在 Python 里各对应哪个工具（[第八章](#八附java-与-python-数据契约对照)）。

### 1. 在三篇地图上的位置

![类型信息的三层地图：提供层（类型表达、类型载体与分发）经“读取、解释、推理、执行”到消费层（静态消费、动态消费），再“用消费层的能力构建”工程落地的数据契约（数据建模、契约的输入输出）](/img/in-post/python-data-contract-design-type-info-layers.svg)

本篇讲图里最下面那格。它**使用**前两格的能力，但组织轴不同：前两格沿着"类型信息如何流动"，这一格沿着"程序的数据结构如何设计"。

### 2. 一份推理配置从输入到消费

一份推理配置的生命周期是：启动代码读取配置，Pydantic 解析并校验，调度器消费内部对象，API 或运维工具再把它导出。先看数据在哪一步跨过边界，再选承载它的类型。

后面的例子用 `model_name="llama-3"`、`max_tokens="32"` 这组配置：文件或 HTTP 请求带来的 `"32"` 还是字符串，调度器需要的是受范围约束的整数；服务端口则由 `Settings()` 在启动时从环境变量等来源取得。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：推理配置在启动入口、请求入口与内部调度之间的数据流
flowchart TB
    FILE["<b>配置文件 dict / HTTP JSON</b><br/>max_tokens 是字符串 32"] --> LOAD["<b>启动代码 / FastAPI</b><br/>调用 model_validate 或请求校验"]
    ENV["<b>环境变量 / .env / 默认值</b><br/>PORT 等启动参数"] --> SET["<b>启动时调用 Settings()</b><br/>先选择来源，再解析并校验"]
    LOAD --> VALID{"Pydantic 校验通过？"}
    SET --> VALID
    VALID -- "否" --> FAIL["<b>构造失败或请求校验错误</b><br/>启动代码 / API 处理异常"]
    VALID -- "是" --> MODEL["<b>内存中的配置模型</b><br/>max_tokens / PORT 为整数"]
    MODEL -- "显式构建内部数据" --> DC["<b>dataclass / 引擎参数对象</b><br/>调度器读取已检查的字段"]
    MODEL -- "model_dump / model_dump_json" --> OUTPUT["<b>dict / JSON</b><br/>交给 API、日志或配置文件写入代码"]
```

- **读取不等于校验**：JSON / YAML 解析器只负责读出数据；`BaseModel` 才按字段约束检查它。
- **模型不自动落盘**：对象存在进程内存里，`model_dump_json()` 返回字符串；写文件或发响应仍由调用方完成。
- **转换内部结构是一次设计选择**：需要方法、内部状态或大量轻量实例时用 dataclass；没有性能或职责上的收益时，也可以继续传递已经校验的模型。

本文代码在 Python 3.12、Pydantic 2.14.4 和 pydantic-settings 2.16.4 上运行；`BaseSettings` 来自独立的 `pydantic-settings` 包。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | dataclass：标准库的数据类 | 从 `__init__` 到 `@dataclass`<br/>`__post_init__` 手工校验<br/>`frozen` 与 `slots` |
| 三 | Pydantic：带校验的数据模型 | 一处声明三处受益<br/>类型强制转换<br/>`Field` 约束<br/>`ValidationError`<br/>哪些操作不会校验<br/>vLLM 请求模型 |
| 四 | 序列化、反序列化与 Schema 生成 | `model_dump`<br/>`model_json_schema` 与 OpenAPI<br/>解析 YAML / JSON 配置 |
| 五 | 契约演进：字段改名、增删与多版本并存 | 改名的三个阶段<br/>`AliasChoices` 与 `serialization_alias`<br/>新增字段与 `extra` 策略<br/>废弃字段<br/>版本号与判别联合 |
| 六 | BaseSettings：配置即契约 | `.env`<br/>优先级、前缀与 Fail-Fast<br/>`.env` 里有别的键会怎样<br/>多环境配置<br/>Spring 对比 |
| 七 | 选型：边界校验一次，内部自由传递 | 三者对比<br/>选型决策树<br/>核心原则 |
| 八 | 附：Java 与 Python 数据契约对照 |  |
| 九 | 本文小结 |  |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、dataclass：标准库的数据类

从总览里的那份推理配置开始。先只用标准库，看它能做到哪一步、差在哪里。

> **前置阅读**：`@dataclass` 和 Pydantic 怎么读到类型注解，见[《类型信息的分发与消费》的「动态消费」一章](/python-type-information-distribution-and-consumption.html#四类型信息消费层下动态消费运行时如何读取类型注解)。本篇只讲用法与取舍。

### 1. 从原生 `__init__` 到 `@dataclass`

最传统的写法是显式定义构造函数：

```python title='手写 __init__ 的 InferenceConfig：满是 self.x = x'
class InferenceConfig:
    def __init__(self, model_name: str, backend: str,
                 max_tokens: int = 2048, temperature: float = 1.0):
        self.model_name = model_name
        self.backend = backend
        self.max_tokens = max_tokens
        self.temperature = temperature
```

每个字段都要写三遍，字段一多就难以维护；而且还要手写 `__repr__`、`__eq__`，才能方便调试和比较。

`@dataclass` 让你只写字段，这些方法由它生成：

```python title='用 @dataclass 定义 InferenceConfig'
from dataclasses import dataclass

@dataclass
class InferenceConfig:
    model_name: str
    backend: str
    max_tokens: int = 2048
    temperature: float = 1.0
```

```python title='自动生成的 __init__、__repr__、__eq__'
config = InferenceConfig("llama-3", "cuda", max_tokens=32)
print(config)
# InferenceConfig(model_name='llama-3', backend='cuda', max_tokens=32, temperature=1.0)
print(config == InferenceConfig("llama-3", "cuda", 32))   # True
```

> [!NOTE] 与 Java 对照：数据载体与 record
> Lombok `@Data` 为普通类生成访问器、比较等方法；Java 16 正式引入的 `record` 则是另一种数据载体（Java 14、15 为预览）。下面是 Java 16+ 的定义：
>
> ```java title='Java record：简洁的数据载体'
> public record InferenceConfig(String modelName, String backend, int maxTokens) {}
> ```
>
> 使用 Lombok 的项目也可以保留普通类（需要 Lombok 依赖和注解处理器）：
>
> ```java title='Lombok @Data：为普通类生成模板方法'
> import lombok.Data;
>
> @Data
> public class InferenceConfig {
>     private String modelName;
>     private String backend;
>     private int maxTokens;
> }
> ```
>
> 默认的 Python dataclass 可以修改字段，不等于 record；两者也都不会仅凭字段类型声明完成外部 JSON 的解析和业务校验。

### 2. `__post_init__` 手工校验及其局限

`@dataclass` **不按注解检查类型**，它只把注解当作字段清单。从配置文件读进来的 `max_tokens` 还是字符串 `"32"`，构造时照样成功，要到真正拿它计算时才出错：

```python title='类型传错，构造时不报，用到时才报'
config = InferenceConfig("llama-3", "cuda", max_tokens="32")   # 不报错
print(config.max_tokens + 1)
# TypeError: can only concatenate str (not "int") to str
```

报错的地方可能在调度器深处，离读配置的那一行很远。

要在构造时就检查，可以写 `__post_init__`，生成的 `__init__` 赋完值会调用它：

```python title='用 __post_init__ 手工校验'
@dataclass
class InferenceConfig:
    model_name: str
    backend: str
    max_tokens: int = 2048
    temperature: float = 1.0

    def __post_init__(self):
        if not isinstance(self.max_tokens, int):
            raise TypeError("max_tokens 必须是 int")
        if not 1 <= self.max_tokens <= 32768:
            raise ValueError("max_tokens 必须在 1 到 32768 之间")
        if not 0 <= self.temperature <= 2:
            raise ValueError("temperature 必须在 0 到 2 之间")


InferenceConfig("llama-3", "cuda", max_tokens="abc", temperature=9)
# TypeError: max_tokens 必须是 int
```

这次传错了两个字段，只报出第一个；改好 `max_tokens` 再启动，才会看到 `temperature` 也错了。

这条路能走通，但代价很快显现：

- **逐字段手写**：每个字段的类型、范围、格式都要自己 `if`；
- **不做类型转换**：外部传进来的 `"32"` 不会变成 `32`，只能自己转；
- **错误不聚合**：第一个 `raise` 就中断了，用户看不到全部问题；
- **与注解脱节**：注解写 `int`，校验逻辑另写一遍，两边可能不一致。

> [!NOTE] 与 Java 对照：载体声明不自动校验
> Java record 可以在构造器里手写校验，但仅声明 record 或使用 Lombok `@Data` 不会自动校验外部输入。Bean Validation 与 Python 的 Pydantic 都是在载体之外安排约束和执行时机，触发方式有所不同。

### 3. `frozen` 与 `slots`

这两个参数互不相关，可以单独用，也可以一起用。

#### 3.1 frozen：能不能改

`frozen=True` 禁止给字段重新赋值，默认还会生成 `__hash__`，所以可以当字典的键：

```python title='frozen=True：字段不能重新赋值，可以做字典的键'
@dataclass(frozen=True)
class ModelKey:
    model_name: str
    revision: str

key = ModelKey("llama-3", "main")
cache = {key: "已加载的模型"}
key.revision = "dev"       # FrozenInstanceError: cannot assign to field 'revision'
```

它只管「字段指向哪个对象」，不管那个对象自己能不能变。字段是列表时，仍然可以 `append`：

```python title='frozen 的实例里，列表仍然能改'
@dataclass(frozen=True)
class SamplingPreset:
    name: str
    stops: list[int]

preset = SamplingPreset("greedy", [1])
preset.stops.append(2)
print(preset)              # SamplingPreset(name='greedy', stops=[1, 2])
hash(preset)               # TypeError: unhashable type: 'list'
```

![frozen 拦得住换引用，拦不住改内容](/img/in-post/python-data-contract-design-dataclass-pydantic-and-settings-frozen.svg)

想让内容也不变，就用不可变的类型，这里把 `list[int]` 换成 `tuple[int, ...]`。

#### 3.2 slots：省什么

```python title='slots=True：实例不再各带一个 __dict__'
@dataclass(slots=True)
class RequestContext:
    request_id: str
    model_name: str
    deadline: float
```

普通实例把属性存在自己的 `__dict__` 里。`slots=True`（3.10 起）改用固定的槽位，省去这个字典，也不能再随手加新属性。如果父类的实例带有 `__dict__`，就省不掉了。省多少内存取决于对象数量和字段类型，见[《内存管理与优化》](/python-memory-management-and-optimization.html)。

> [!NOTE] 与 Java 对照：浅层不可变与实例存储
> Java record 的组件引用不能重新赋值，但引用指向的列表仍然能变；这一点与 `frozen=True` 的浅层限制相近。两者都不自动保证跨线程共享安全。`slots=True` 则用于控制 Python 实例的属性存储，没有对应的 Java 声明开关。

## 三、Pydantic：带校验的数据模型

Pydantic 是 FastAPI 常用的运行时数据校验库，把数据建模、类型转换、校验和导出放在同一模型上。它覆盖了 Java record、Bean Validation、Jackson 的部分职责，具体触发条件仍需分别理解。

### 1. 一处声明，三处受益：InferenceConfig

```python title='一个 Pydantic 模型 InferenceConfig：Literal、Annotated 与 Field 约束'
from pydantic import BaseModel, Field
from typing import Annotated, Literal

class InferenceConfig(BaseModel):
    model_name: str
    backend: Literal["cuda", "rocm", "cpu"]
    max_tokens: Annotated[int, Field(ge=1, le=32768)] = 2048
    temperature: Annotated[float, Field(ge=0.0, le=2.0)] = 1.0
    top_p: float = 1.0
```

**说明**（这一个类定义同时提供）：

1. **静态类型检查**：mypy/pyright 能检查代码中对 `InferenceConfig` 字段的使用；
2. **运行时校验**：通过普通构造或 `model_validate()` 进入模型的数据，会按约束解析、转换并校验（`ge=1`、`le=32768`）；
3. **文档 / Schema 生成**：把模型用于 FastAPI 路由后，框架将其 Schema 纳入 OpenAPI 文档。

这就是"数据契约"的价值——一处声明，三处受益。而它能成立，靠的正是[《类型信息的分发与消费》第四章](/python-type-information-distribution-and-consumption.html#四类型信息消费层下动态消费运行时如何读取类型注解)讲的机制。

### 2. BaseModel 基础与类型强制转换

还是那份 `max_tokens="32"` 的输入，这次交给 Pydantic：

```python title='同一份 InferenceConfig：输入字符串变成内部整数'
config = InferenceConfig.model_validate(
    {"model_name": "llama-3", "backend": "cuda", "max_tokens": "32"}
)
print(config.max_tokens, type(config.max_tokens).__name__)  # 32 int
```

`dataclass` 版到后面计算时才出错，这里进门时就变成了整数 32。它不是什么都转，信息会丢失的就拒绝：

| 字段类型 | 传入 | 默认模式 | `strict=True` |
|---|---|---|---|
| `int` | `"32"` | `32` | 报错 |
| `int` | `32.0` | `32` | 报错 |
| `int` | `32.5` | 报错 | 报错 |
| `float` | `1` | `1.0` | `1.0` |
| `bool` | `"true"`、`"yes"`、`1` | `True` | 报错 |
| `str` | `32` | 报错 | 报错 |

Table: Pydantic 2.14.4 的类型转换

数字转字符串默认是拒绝的，因为这往往说明字段填错了位置。`strict=True` 可以在调用时传给 `model_validate`，也可以写进模型的 `ConfigDict`。

### 3. Field：默认值与约束

注解只能说「是整数」，说不了「在 1 到 32768 之间」。范围、长度、正则这些约束写在 `Field()` 里。一个字段有没有默认值、能不能为 `None`，是两件独立的事：

```python title='默认值、可以为 None、约束'
class InferenceConfig(BaseModel):
    model_name: str = Field(min_length=1)             # 没有默认值，必填；不能是空串
    top_p: float = 1.0                                # 有默认值，可以不传；不能传 None
    seed: int | None = None                           # 可以不传，也可以传 None
    max_tokens: int = Field(default=2048, ge=1, le=32768)
```

约束也可以写进 `Annotated`，第 1 节的 `InferenceConfig` 用的就是这种写法：`max_tokens: Annotated[int, Field(ge=1, le=32768)] = 2048`。两种写法效果相同，后一种把默认值留在等号右边，读起来和普通注解一样，还能起个名字给多个字段复用（见[《类型表达与 typing 工具箱》的「Annotated」一章](/python-type-expression-and-the-typing-toolbox.html#十annotated给运行时库留的信息)）。

> [!NOTE] 与 Java 对照：谁触发 Bean Validation
> 下列 Java 16+ record 需要 Jakarta Validation API；真正执行校验还需要 Hibernate Validator 等实现：
>
> ```java title='Bean Validation：声明字段约束'
> import jakarta.validation.constraints.*;
>
> public record InferenceConfig(
>     @NotBlank String modelName,
>     @Min(1) @Max(32768) Integer maxTokens,
>     @DecimalMin("0.0") @DecimalMax("2.0") Double temperature
> ) {}
> ```
>
> `new InferenceConfig(...)` 本身不触发 Bean Validation。可以显式调用 `validator.validate(config)`，也可以交给 Spring MVC 等集成在请求入口触发；`@Valid` 还用于级联校验，不是通用的“开启切面”开关。

### 4. ValidationError 与错误聚合

把第二章那份传错两个字段的输入，交给第 1 节的 `InferenceConfig`：

```python title='一次报出全部错误'
from pydantic import ValidationError

try:
    InferenceConfig(model_name="llama-3", backend="cuda",
                    max_tokens="abc", temperature=9)
except ValidationError as e:
    print(e.error_count())
    for err in e.errors():
        print(err["loc"], err["type"])
        print("   ", err["msg"])
```

```text title="两个错误都在（Python 3.12，Pydantic 2.14.4）"
2
('max_tokens',) int_parsing
    Input should be a valid integer, unable to parse string as an integer
('temperature',) less_than_equal
    Input should be less than or equal to 2
```

手写的 `__post_init__` 只报了 `max_tokens`，这里两个一起报出来，而且每一条都是结构化的，可以直接转成 API 响应。`loc` 是字段路径，嵌套模型时会是 `("items", 0, "name")` 这样的元组，能精确定位到出错位置。FastAPI 会把请求校验错误包装成响应；模型其他位置抛出的 `ValidationError` 不会都自动变成 HTTP 422。

### 5. 哪些操作不会校验

校验只发生在**构造**时：`InferenceConfig(...)`、`model_validate(...)`。已经造好的对象，后面还能变成不合法的样子。下面每一行都在一个合法的 `config` 上操作：

| 操作 | 结果 | 要校验怎么办 |
|---|---|---|
| `config.max_tokens = -1` | 成功，值是 -1 | 模型上设 `ConfigDict(validate_assignment=True)` |
| `config.model_copy(update={"max_tokens": -1})` | 得到 -1 的副本 | 把改动合进 `model_dump()` 得到的字典，再 `model_validate` |
| `InferenceConfig.model_construct(max_tokens=-1, ...)` | 成功，它就是用来跳过校验的 | 只用于已经校验过的数据 |
| `config.stop_ids.append("x")`，字段是 `list[int]` | 成功，开了 `validate_assignment` 也拦不住 | 字段改用 `tuple[int, ...]` |
| `InferenceConfig.model_validate(bad)`，`bad` 是上面改坏的实例 | 原样返回，不再检查 | 先 `model_dump()` 再校验 |

Table: 默认不校验的操作（Pydantic 2.14.4 实测）

线上最容易踩到的是第二行：用 `model_copy` 按请求覆盖几个字段，传进来的值没有经过任何检查。

### 6. AI-Infra 实例：vLLM 的请求模型

```python title='AI-Infra 实例：vLLM 的 ChatCompletionRequest'
# 结构摘录：省略 vLLM 的导入、基类定义与路由依赖，不是独立脚本
# vLLM v0.35.0: vllm/entrypoints/openai/chat_completion/protocol.py
class ChatCompletionRequest(OpenAIBaseModel):
    messages: list[ChatCompletionMessageParam]
    model: str | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None

# FastAPI 路由直接使用 Pydantic 模型
@app.post("/v1/chat/completions")
async def create_chat_completion(request: ChatCompletionRequest):
    # FastAPI 已按请求模型完成输入校验
    ...
```

`temperature`、`top_p` 的默认值都是 `None`，不是 1.0。因为真正的默认值要到服务端才能确定：用户传了就用用户的；没传，先看服务端为这个模型配置的默认值，再用 OpenAI 的默认值。如果模型里写成 `temperature: float = 1.0`，拿到 1.0 时就分不清是用户要的，还是没有传。

```python title='vLLM v0.35.0：按「用户 → 服务端 → OpenAI」取值（简化）'
sampling_params = {
    name: value if (value := getattr(self, name)) is not None
          else default_sampling_params.get(name, default)
    for name, default in self._DEFAULT_SAMPLING_PARAMS.items()
}
```

这种写法把「没有传」和「传了 `null`」当成同一件事。需要区分时，看 `model_fields_set`，它只记录输入里真正出现过的字段：

```python title='区分没有传和传了 None'
class SamplingRequest(BaseModel):
    max_tokens: int | None = None
    temperature: float | None = None

req = SamplingRequest.model_validate({"temperature": None})
print(req.model_fields_set)                    # {'temperature'}
print(req.model_dump(exclude_unset=True))      # {'temperature': None}
```

> [!NOTE] 与 Java 对照：请求体、校验与文档
> Spring MVC 常用 `@RequestBody` 解析 JSON、`@Valid` 触发校验，再由 springdoc 生成文档。FastAPI 集中读取函数签名和 Pydantic 模型来组织这些步骤，框架仍需注册路由，并维护模型未表达的业务约束。

## 四、序列化、反序列化与 Schema 生成

数据契约不只是"在内存里长什么样"，还包括**怎么进来、怎么出去、怎么被外部理解**。这是 Pydantic 相比 `@dataclass` 的另一个主要优势。

### 1. model_dump 与 model_dump_json

```python title='model_dump 与 model_dump_json'
config = InferenceConfig(model_name="llama-3", backend="cuda")

print(config.model_dump())                          # 导出成 Python 字典
print(config.model_dump_json())                     # 导出成 JSON 字符串
print(config.model_dump(exclude={"top_p"}))         # 排除字段
print(config.model_dump(exclude_defaults=True))     # 排除值等于默认值的字段
```

```text title="运行输出（Python 3.12，Pydantic 2.14.4；第一个字典太长，折成两行）"
{'model_name': 'llama-3', 'backend': 'cuda', 'max_tokens': 2048,
 'temperature': 1.0, 'top_p': 1.0}
{"model_name":"llama-3","backend":"cuda","max_tokens":2048,"temperature":1.0,"top_p":1.0}
{'model_name': 'llama-3', 'backend': 'cuda', 'max_tokens': 2048, 'temperature': 1.0}
{'model_name': 'llama-3', 'backend': 'cuda'}
```

另外两个常用选项：

1. `exclude_unset=True`：排除没有显式设置的字段。
2. `mode="json"`：把 `datetime`、`UUID` 等转成 JSON 可序列化的形式。

`@dataclass` 也能序列化，但要自己动手，且不处理嵌套的非 JSON 原生类型：

```python title='dataclass 的 asdict + json.dumps：datetime 需要额外编码'
from dataclasses import asdict, dataclass
from datetime import datetime
import json

@dataclass
class Event:
    created_at: datetime

try:
    json.dumps(asdict(Event(datetime(2026, 1, 25))))
except TypeError as exc:
    print(type(exc).__name__)     # TypeError
```

> [!NOTE] 与 Java 对照：对象转 JSON
> `model_dump_json()` 的用途接近 Jackson 的 `ObjectMapper.writeValueAsString()`；字段选择可以用模型配置或导出参数表达。`model_dump()` 默认返回 Python 对象，可能仍含 `datetime`，不等于已经得到 JSON。

### 2. model_json_schema 与 OpenAPI

```python title='model_json_schema 生成的 JSON Schema'
import pprint

pprint.pprint(InferenceConfig.model_json_schema(), width=88, sort_dicts=False)
```

```text title="运行输出（Python 3.12，Pydantic 2.14.4）"
{'properties': {'model_name': {'title': 'Model Name', 'type': 'string'},
                'backend': {'enum': ['cuda', 'rocm', 'cpu'],
                            'title': 'Backend',
                            'type': 'string'},
                'max_tokens': {'default': 2048,
                               'maximum': 32768,
                               'minimum': 1,
                               'title': 'Max Tokens',
                               'type': 'integer'},
                'temperature': {'default': 1.0,
                                'maximum': 2.0,
                                'minimum': 0.0,
                                'title': 'Temperature',
                                'type': 'number'},
                'top_p': {'default': 1.0, 'title': 'Top P', 'type': 'number'}},
 'required': ['model_name', 'backend'],
 'title': 'InferenceConfig',
 'type': 'object'}
```

注意 `Literal["cuda", "rocm", "cpu"]` 被翻译成了 JSON Schema 的 `enum`，`Field(ge=1, le=32768)` 变成了 `minimum`/`maximum`。FastAPI 把这些 Schema 组合进 OpenAPI，再提供 `/docs` 页面；自定义 Python 校验逻辑未必都能表达成 JSON Schema，不能认为文档包含了全部运行时规则。

> [!NOTE] 与 Java 对照：Schema 生成
> springdoc 可以读取 Java 类型和部分 Bean Validation 约束生成 Schema，需要额外描述时再加 Swagger 注解。两边都应检查生成结果，自定义校验规则不会自动完整翻译成跨语言契约。

### 3. 解析 YAML / JSON 配置文件

AI-Infra 项目大量使用 YAML 配置（vLLM 的引擎参数、训练任务的超参）。裸读 YAML 得到的是一个 `dict[str, Any]`，类型信息全丢——这正是数据契约要解决的问题。

`model_validate()` 尝试把读出的数据解析为模型；字段不满足约束时抛出 `ValidationError`：

```python title='用 model_validate 把 YAML 读成校验过的 ServingConfig'
import yaml
from pydantic import BaseModel, Field
from typing import Literal

class ParallelConfig(BaseModel):
    tensor_parallel_size: int = Field(default=1, ge=1)
    pipeline_parallel_size: int = Field(default=1, ge=1)

class ServingConfig(BaseModel):
    model_name: str
    dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"
    max_model_len: int = Field(default=4096, ge=1)
    parallel: ParallelConfig = Field(default_factory=ParallelConfig)

with open("serving.yaml") as f:
    raw = yaml.safe_load(f)          # dict[str, Any]，无类型保障

config = ServingConfig.model_validate(raw)   # 校验 + 转换 + 嵌套构建
```

```yaml title='对应的 serving.yaml'
model_name: meta-llama/Llama-3-8B
dtype: bfloat16
max_model_len: 8192
parallel:
  tensor_parallel_size: 4
```

这样做的收益：

- **嵌套自动构建**：`parallel` 那一段 dict 自动变成 `ParallelConfig` 实例，不用手工递归；
- **值写错立刻暴露**：YAML 里写成 `dtype: bf16` 会在启动时报错，而不是等到加载权重时才崩；
- **启动即失败**：配置错误在进程启动的一瞬间抛出，不会浪费几分钟加载模型后才失败——这对动辄几十 GB 权重的推理服务尤其重要；
- **IDE 补全**：后续代码写 `config.parallel.tensor_parallel_size` 有完整提示。

**键写错，默认不报**。把 `max_model_len` 拼成 `max_modle_len`，这个键被当作多余字段忽略，真正的字段取了默认值：

```python title='键拼错了，得到的是默认值 4096'
raw = {"model_name": "llama-3", "max_modle_len": 8192}
print(ServingConfig.model_validate(raw).max_model_len)    # 4096
```

自己控制的配置文件，应该让多余的键报错：

```python title='extra="forbid"：多余的键直接报错'
from pydantic import ConfigDict

class ServingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ...                      # 字段同上

ServingConfig.model_validate(raw)
# ValidationError: max_modle_len
#   Extra inputs are not permitted
```

这个设置只管当前模型，嵌套的 `ParallelConfig` 也要单独加上。

反过来，把模型写回 YAML：

```python title='把模型写回 YAML'
yaml.safe_dump(config.model_dump(mode="json"))
```

## 五、契约演进：字段改名、增删与多版本并存

> **一个字段要改名，客户端、服务端和磁盘上的旧配置文件不可能同时升级，怎么改才不打断其中任何一方？[^q1]**

前几章的契约都是某一时刻的形状。实际系统里契约一直在变：OpenAI 兼容 API 不断加字段，引擎参数改名，旧版本写下的配置文件还要被新版本读。写方和读方分属不同进程、不同团队、不同发布节奏，一次改动要让「旧写新读」和「新写旧读」两个方向都不出错。

本章用一次真实的改名串起来：OpenAI Chat Completions API 把 `max_tokens` 标为废弃，改用 `max_completion_tokens`（[API 参考](https://developers.openai.com/api/reference/resources/chat)：「This value is now deprecated in favor of max_completion_tokens」）。前面的 `InferenceConfig` 也跟着改。本章代码都在 Pydantic 2.14.4 上运行过。

### 1. 改名分三个阶段：先双读，再写新名，最后删旧名

读方能接受新名之前，写方不能写新名；写方都不再写旧名之前，读方不能删旧名。所以一次改名要拆成三次发布：

| 阶段 | 读方接受的键 | 写方写出的键 | 进入下一阶段的条件 |
|---|---|---|---|
| 改名前 | `max_tokens` | `max_tokens` | — |
| 1. 双读 | `max_completion_tokens`、`max_tokens` | `max_tokens` | 所有读方都已升级到阶段 1 |
| 2. 写新名 | `max_completion_tokens`、`max_tokens` | `max_completion_tokens` | 日志里再也看不到旧名，旧配置文件已迁移 |
| 3. 删旧名 | `max_completion_tokens` | `max_completion_tokens` | — |

Table: 一次字段改名的三个阶段

任何相邻两个阶段的进程同时在线，读方都认得写方写出的键。跳过阶段 1 直接写新名，还没升级的读方就读不到这个字段：默认 `extra="ignore"` 时它被静默丢弃、取回默认值 2048，没有任何报错。

### 2. 别名：一个字段，两个输入键，一个输出键

阶段 1 的 `InferenceConfig` 只有一个字段 `max_completion_tokens`，用 `validation_alias` 接受两个输入键，用 `serialization_alias` 决定导出时写哪个键：

```python title='阶段 1 的 InferenceConfig：AliasChoices 双读，serialization_alias 仍写旧名'
from typing import Annotated, Literal
from pydantic import AliasChoices, BaseModel, Field

class InferenceConfig(BaseModel):          # 省去 top_p
    model_name: str
    backend: Literal["cuda", "rocm", "cpu"]
    max_completion_tokens: Annotated[int, Field(ge=1, le=32768)] = Field(
        default=2048,
        validation_alias=AliasChoices("max_completion_tokens", "max_tokens"),
        serialization_alias="max_tokens",
    )
    temperature: Annotated[float, Field(ge=0.0, le=2.0)] = 1.0

old = InferenceConfig.model_validate(
    {"model_name": "llama-3", "backend": "cuda", "max_tokens": "32"})
new = InferenceConfig.model_validate(
    {"model_name": "llama-3", "backend": "cuda", "max_completion_tokens": 64})
print(old.max_completion_tokens, new.max_completion_tokens)
print(new.model_dump())
print(new.model_dump(by_alias=True))
both = InferenceConfig.model_validate(
    {"model_name": "llama-3", "backend": "cuda",
     "max_completion_tokens": 64, "max_tokens": 32})
print(both.max_completion_tokens)
print(InferenceConfig.model_json_schema()["properties"].keys())
print(InferenceConfig.model_json_schema(mode="serialization")["properties"].keys())
```

```text title="运行输出（Python 3.12，Pydantic 2.14.4）"
32 64
{'model_name': 'llama-3', 'backend': 'cuda', 'max_completion_tokens': 64, 'temperature': 1.0}
{'model_name': 'llama-3', 'backend': 'cuda', 'max_tokens': 64, 'temperature': 1.0}
64
dict_keys(['model_name', 'backend', 'max_completion_tokens', 'temperature'])
dict_keys(['model_name', 'backend', 'max_tokens', 'temperature'])
```

![改名过渡期：两个输入键落到同一字段，按 by_alias 导出新名或旧名](/img/in-post/python-data-contract-design-rename-aliases.svg)

**说明**：

- **双读**：`AliasChoices` 按列出的顺序找键，先找到的生效。旧请求只有 `max_tokens`，命中第 2 个键，字符串 `"32"` 照常转成 `int`；两个键都带时取第 1 个，所以 `both` 是 64。
- **内部只有一个名字**：调度器等内部代码只读 `config.max_completion_tokens`，不用关心请求里写的是哪个键。
- **导出键由调用方选**：`model_dump()` 默认 `by_alias=False`，用字段名；`by_alias=True` 才用 `serialization_alias`。阶段 1 里写给旧读方的代码（写配置文件、调用旧 Worker）要传 `by_alias=True`，或在模型上设 `ConfigDict(serialize_by_alias=True)` 让它成为默认（[Pydantic 文档：Alias](https://pydantic.dev/docs/validation/2.14/concepts/alias/)）。
- **文档里只有第一个键**：校验模式的 JSON Schema 只列出 `AliasChoices` 的第一个键 `max_completion_tokens`，旧名不会出现在 OpenAPI 文档里：新客户端照文档写，只会用新名。

进入阶段 2 时删掉 `serialization_alias="max_tokens"`，导出改用字段名；阶段 3 再把 `validation_alias` 删掉，字段只认 `max_completion_tokens`。每一步只改一行。

### 3. 新增字段：默认值与 `extra` 策略

新增字段同样有两个方向。旧客户端不知道新字段，不会发：新字段必须有默认值，否则旧请求全部校验失败。新客户端发给还没升级的旧服务端：结果取决于旧服务端模型的 `extra` 配置（第四章用过 `extra="forbid"`）。

```python title='新客户端多带一个 seed：旧服务端三种 extra 策略的结果'
from typing import Literal
from pydantic import BaseModel, ConfigDict, ValidationError

body = {"model_name": "llama-3", "backend": "cuda", "seed": 7}  # 新客户端多带 seed

for policy in ("ignore", "forbid", "allow"):
    class OldServerConfig(BaseModel):          # 旧服务端：还不认识 seed
        model_config = ConfigDict(extra=policy)
        model_name: str
        backend: Literal["cuda", "rocm", "cpu"]
    try:
        cfg = OldServerConfig.model_validate(body)
        print(policy, cfg.model_dump(), cfg.model_extra)
    except ValidationError as e:
        err = e.errors()[0]
        print(policy, err["type"], err["loc"], err["msg"])

class NewServerConfig(BaseModel):              # 新服务端：seed 有默认值
    model_name: str
    backend: Literal["cuda", "rocm", "cpu"]
    seed: int | None = None

print(NewServerConfig.model_validate({"model_name": "llama-3", "backend": "cuda"}))
```

```text title="运行输出（Python 3.12，Pydantic 2.14.4）"
ignore {'model_name': 'llama-3', 'backend': 'cuda'} None
forbid extra_forbidden ('seed',) Extra inputs are not permitted
allow {'model_name': 'llama-3', 'backend': 'cuda', 'seed': 7} {'seed': 7}
model_name='llama-3' backend='cuda' seed=None
```

| 旧服务端的 `extra` | 新客户端带 `seed=7` 的结果 | 适合的边界 |
|---|---|---|
| `"ignore"`（默认） | 校验通过，`seed` 被丢弃；客户端以为固定了随机种子，结果却不可复现 | 只读不写、多余字段确实无害的场景 |
| `"forbid"` | `extra_forbidden`，请求被拒（FastAPI 返回 422） | 自己控制的配置文件：拼错的键立刻暴露 |
| `"allow"` | 校验通过，`seed` 存进 `model_extra`，但服务端代码不会读它 | 对外 API：接受多余字段，同时记日志 |

Table: 新客户端发给旧服务端：三种 extra 策略的结果

vLLM 的对外 API 选的是第三种，再把被忽略的字段记进日志。v0.35.0 里所有 OpenAI 协议模型的基类：

```python title='vLLM v0.35.0 的 OpenAIBaseModel：extra="allow"，并记录被忽略的字段'
# vllm/entrypoints/serve/engine/protocol.py（摘录）
class OpenAIBaseModel(BaseModel):
    # OpenAI API does allow extra fields
    model_config = ConfigDict(extra="allow")

    @model_validator(mode="wrap")
    @classmethod
    def __log_extra_fields__(cls, data, handler):
        result = handler(data)
        ...
        # field_names = 所有字段名及其 alias
        extra_keys = data.keys() - field_names
        if extra_keys:
            removed = extra_keys & _REMOVED_GUIDED_FIELDS   # guided_json 等已删除的字段
            if removed:
                logger.warning_once(...)                    # 提示改用 structured_outputs
            logger.debug(
                "The following fields were present in the request but ignored: %s",
                extra_keys,
            )
        return result
```

日志分两级，按「忽略之后会不会出错」来分：

- **普通的多余字段记 debug**：vLLM 的默认日志级别是 INFO，所以平时看不到。怀疑某个参数没生效时，设 `VLLM_LOGGING_LEVEL=DEBUG` 再看。
- **已经删除的字段记 warning**：客户端还在发 `guided_json`，以为输出会按 Schema 约束，实际上没有约束。这种情况必须让人看见。

删除字段是新增的反方向：旧客户端还在发被删的字段。服务端若是 `extra="forbid"`，删字段当天这些请求就全部变成 422；所以删除前先走下一节的废弃流程。

### 4. 废弃字段：先兼容读，再告警，最后删除

改名还有另一种做法，vLLM v0.35.0 的 `ChatCompletionRequest` 就是这么做的：新旧两个字段都保留，旧字段标 `deprecated`，使用处取「新字段或旧字段」：

```python title='vLLM v0.35.0：max_tokens 标为 deprecated，使用处合并两个字段'
# vllm/entrypoints/openai/chat_completion/protocol.py（摘录）
class ChatCompletionRequest(OpenAIBaseModel):
    max_tokens: int | None = Field(
        default=None,
        deprecated="max_tokens is deprecated in favor of "
        "the max_completion_tokens field",
    )
    max_completion_tokens: int | None = None

# vllm/entrypoints/openai/chat_completion/serving.py（摘录）
max_tokens = get_max_tokens(
    max_model_len,
    request.max_completion_tokens
    if request.max_completion_tokens is not None
    else request.max_tokens,
    ...
)
```

合并时判断的是 `is not None`，不要写成 `新字段 or 旧字段`：`or` 会把 `0` 也当成没填，新字段明明传了 0，取到的却是旧字段的值。

`deprecated` 在什么时候起作用，用一个缩小的模型跑一下：

```python title='Field(deprecated=...)：校验时不告警，读属性时告警，Schema 里标 deprecated'
import warnings
from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    max_tokens: int | None = Field(
        default=None,
        deprecated="max_tokens 已废弃，请改用 max_completion_tokens",
    )
    max_completion_tokens: int | None = None

warnings.simplefilter("always")
req = ChatRequest.model_validate({"max_tokens": 32})  # 校验时不告警
print("validated")
limit = req.max_completion_tokens
if limit is None:
    limit = req.max_tokens  # 读旧字段时告警
print(limit)
print(ChatRequest.model_json_schema()["properties"]["max_tokens"]["deprecated"])
```

```text title="运行输出（Python 3.12，Pydantic 2.14.4；第 2、3 行是 stderr）"
validated
deprecate.py:16: DeprecationWarning: max_tokens 已废弃，请改用 max_completion_tokens
  limit = req.max_tokens  # 读旧字段时告警
32
True
```

**说明**：

- **告警发给服务端开发者，不发给客户端**：`DeprecationWarning` 在服务端代码读 `req.max_tokens` 时发出，提醒的是写服务端的人「这里还在用旧字段」。发旧字段的客户端收不到任何信号。
- **客户端从文档知道**：JSON Schema 里多了 `'deprecated': True`，FastAPI 生成的 OpenAPI 文档会把这个字段标成已废弃。要让调用方在运行时知道，得自己做：记一条带客户端标识的日志，或在响应里加提示。
- **删除时机看数据**：日志里旧字段的出现次数归零（或者像 vLLM 那样，等上游 API 真的删掉这个字段），才进入阶段 3 删除。

两种改名做法对比：

- **方案一：一个字段 + `AliasChoices`**（上一节）。内部只有一个名字，使用处不用合并；但模型不记得请求用的是哪个键，没法按旧名单独告警或计数，Schema 也不标废弃。
- **方案二：两个字段 + `deprecated`**（vLLM 的做法）。能知道请求用了旧名，Schema 标废弃，读旧字段时有告警；代价是每个使用处都要写「新或旧」的合并，两个字段的约束要各写一遍，漏合并的地方会只读到其中一个。

### 5. 多版本并存：版本号字段与判别联合

改名、增删字段累积多了，或者字段结构整体变了（拆成嵌套对象、单位改了），就不再适合靠别名过渡，而是让同一入口同时接受几个完整版本：每个版本一个模型，文件里写明 `version`，Pydantic 先读 `version` 再选模型。

`model_validate` 是 `BaseModel` 的方法，而「V1 或 V2」是一个联合类型，没有这个方法。`TypeAdapter` 给任意类型配上同样的能力：联合类型、`list[int]`、普通的 dataclass，包一层就能校验和生成 Schema。

```python title='版本号字段 + 判别联合：读 V1 / V2 两种配置，统一升级成 V2'
from typing import Annotated, Literal
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

class ConfigV1(BaseModel):
    version: Literal[1]
    model_name: str
    max_tokens: int = Field(default=2048, ge=1)

class ConfigV2(BaseModel):
    version: Literal[2]
    model_name: str
    max_completion_tokens: int = Field(default=2048, ge=1)
    seed: int | None = None

AnyConfig = Annotated[ConfigV1 | ConfigV2, Field(discriminator="version")]
adapter = TypeAdapter(AnyConfig)

def load(raw: dict) -> ConfigV2:
    cfg = adapter.validate_python(raw)
    if isinstance(cfg, ConfigV1):              # 旧文件：读进来后升级成 V2
        cfg = ConfigV2(version=2, model_name=cfg.model_name,
                       max_completion_tokens=cfg.max_tokens)
    return cfg

print(load({"version": 1, "model_name": "llama-3", "max_tokens": 32}))
print(load({"version": 2, "model_name": "llama-3", "max_completion_tokens": 64}))
for raw in ({"version": 3, "model_name": "llama-3"}, {"model_name": "llama-3"}):
    try:
        load(raw)
    except ValidationError as e:
        err = e.errors()[0]
        print(err["type"])
        print("   ", err["msg"])
```

```text title="运行输出（Python 3.12，Pydantic 2.14.4）"
version=2 model_name='llama-3' max_completion_tokens=32 seed=None
version=2 model_name='llama-3' max_completion_tokens=64 seed=None
union_tag_invalid
    Input tag '3' found using 'version' does not match any of the expected tags: 1, 2
union_tag_not_found
    Unable to extract tag using discriminator 'version'
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：load() 按 version 选模型、把旧版本升级成 V2 的路径
flowchart TB
    RAW["<b>配置 dict</b><br/>来自 YAML / JSON"] --> TAG{"version 是几？"}
    TAG -- "1" --> V1["<b>按 ConfigV1 校验</b><br/>• 字段 max_tokens"]
    TAG -- "2" --> V2["<b>按 ConfigV2 校验</b><br/>• 字段 max_completion_tokens、seed"]
    TAG -- "3 / 缺失" --> ERR["<b>ValidationError</b><br/>• union_tag_invalid<br/>• union_tag_not_found"]
    V1 --> UP["<b>升级函数</b><br/>max_tokens → max_completion_tokens"]
    UP --> OUT["<b>ConfigV2</b><br/>内部代码只认这一个版本"]
    V2 --> OUT
```

**说明**：

- **判别字段决定走哪个模型**：`Field(discriminator="version")` 让 Pydantic 先取 `version`，再只按对应的那个模型校验。未知版本报 `union_tag_invalid`，缺 `version` 报 `union_tag_not_found`，错误直接指出版本号的问题。不加 `discriminator` 时，Pydantic 把每个成员都试一遍，同样的 `version: 3` 会得到两条 `literal_error`，分别来自 `ConfigV1` 和 `ConfigV2`（[Pydantic 文档：Discriminated Unions](https://pydantic.dev/docs/validation/2.14/concepts/unions/)）。
- **升级在边界做一次**：`load()` 把 V1 升成 V2 再返回，调度器等内部代码只面对最新版本。这和第七章「边界校验一次」是同一个原则：版本差异只在入口处理一次。
- **旧版本模型冻结不改**：`ConfigV1` 描述的是已经写在磁盘上的旧文件，以后不再改它；新需求只进最新版本的模型。

## 六、BaseSettings：配置即契约

配置是数据契约的一个特例：数据源是环境变量和 `.env` 文件，内容全是字符串，需要解析成强类型对象。`pydantic-settings`提供的 `BaseSettings` 专门做这件事。

### 1. 基本用法与 .env

```python title='BaseSettings：从环境变量与 .env 解析成强类型 Settings'
from pydantic import PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # 1. 强类型声明
    APP_NAME: str = "Awesome App"  # 环境变量没配时用默认值
    DEBUG: bool = False            # 自动把 "True"、"true"、"1" 解析为 True
    PORT: int = 8000               # 自动把 "8000" 解析为数字 8000

    # 还可以使用 Pydantic 的高级类型，自动校验 URL 格式
    DATABASE_URL: PostgresDsn

    # 2. 配置读取行为
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

# 实例化时自动读取环境变量和 .env 文件
settings = Settings()

print(settings.APP_NAME)
print(settings.PORT)       # int，不是 str
```

```text title='对应的 .env 文件'
DEBUG=True
PORT=9000
DATABASE_URL=postgresql://user:pass@localhost:5432/dbname
```

### 2. 优先级、前缀与 Fail-Fast

- **大小写不敏感**（默认）：类里定义 `PORT`，环境变量写成 `port=1234` 也能识别。
- **优先级**（由高到低）：
  1. 实例化时显式传入的值（`Settings(PORT=5000)`）
  2. 操作系统环境变量（`export PORT=...`）
  3. `.env` 文件中的值
  4. secrets 目录中的文件值（配置 `secrets_dir` 后）
  5. 类中定义的默认值
- **前缀支持**：项目复杂时为防止环境变量冲突可加前缀，在 `SettingsConfigDict` 中设 `env_prefix="APP_"`，则 `APP_PORT` 映射到 `PORT`。
- **Fail-Fast**：在启动入口执行 `settings = Settings()`，必填配置缺失或无法解析的值（比如 `PORT="hello"`）会抛异常；不吞掉异常，就能在连接外部服务前停止启动。

最后这一条是配置契约最重要的性质：**把配置错误从运行期挪到启动期**。

**例子**：沿用上面的 `Settings` 和 `.env`，假设启动命令是 `export PORT=7000; python app.py`，代码里写的是 `Settings()`（没有显式传值）。每个字段独立地从高到低找第一个有值的来源，然后把字符串转换成声明的类型：

| 字段 | 显式传入 | 环境变量 | `.env` | 类默认值 | 最终取值 |
|---|---|---|---|---|---|
| `APP_NAME` | — | — | — | `"Awesome App"` | `"Awesome App"`（默认值） |
| `DEBUG` | — | — | `True` | `False` | `True`（`.env` 里的字符串 `"True"` 转成 `bool`） |
| `PORT` | — | `7000` | `9000` | `8000` | `7000`（环境变量盖过 `.env`，字符串转成 `int`） |
| `DATABASE_URL` | — | — | `postgresql://…` | 无（必填） | 按 `PostgresDsn` 校验通过后的 URL |

Table: 一次 Settings() 里每个字段的取值来源

本例没有配置 secrets 目录。若删掉 `.env` 里的 `DATABASE_URL`，其他来源也没有这个值，`Settings()` 就抛 `ValidationError`（`Field required`）；只要启动代码不吞掉它，就能在连接数据库前失败。以上为未启用 CLI、未自定义来源的默认顺序，来源可以通过 `settings_customise_sources()` 调整。

来源选择和类型校验是两步。把例子中的环境变量改成 `PORT=hello`，即使 `.env` 仍有合法的 `9000`，也不会退回去重试：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：Settings 的来源覆盖与校验失败路径
flowchart TB
    INIT["<b>显式传值</b><br/>本例没有 PORT"] --> PICK["<b>按优先级合并来源</b><br/>高优先级覆盖同名字段"]
    ENV["<b>环境变量</b><br/>PORT = hello"] --> PICK
    DOT["<b>.env</b><br/>PORT = 9000"] --> PICK
    DEFAULT["<b>类默认值</b><br/>PORT = 8000"] --> PICK
    PICK --> RAW["<b>合并结果</b><br/>• 选中的 PORT 是 hello<br/>• 其余候选值已被覆盖"]
    RAW --> CHECK{"能解析为 int？"}
    CHECK -- "否" --> ERROR["<b>抛 ValidationError</b><br/>不回退到 .env 或默认值"]
    CHECK -- "是" --> SETTINGS["<b>构建 Settings 对象</b><br/>交给服务启动代码"]
```

### 3. .env 里有别的键会怎样

`.env` 常常是几个程序共用的。`Settings` 只声明了 `PORT`，文件里还有一行别人用的 `HF_TOKEN`：

```text title='.env 里多了一个 Settings 不认识的键'
PORT=9000
HF_TOKEN=abc
```

```text title="Settings() 启动失败（pydantic-settings 2.16.4）"
pydantic_core.ValidationError: 1 validation error for Settings
hf_token
  Extra inputs are not permitted [type=extra_forbidden, input_value='abc', input_type=str]
```

`BaseModel` 默认忽略多余的字段，`BaseSettings` 的默认值却是 `extra="forbid"`。两种来源的表现也不同：

| 多余的 `HF_TOKEN` 在哪里 | 结果 |
|---|---|
| `.env` 文件 | 报错 |
| 操作系统的环境变量 | 不报错，只按字段名去取，不看别的 |
| 设了 `env_prefix="APP_"`，`.env` 里有不带前缀的 `DEBUG`，而 `DEBUG` 是声明过的字段 | 同样报错 |

Table: Settings 不认识的键，在不同来源里的结果

`.env` 只给自己用，保留默认值，拼错的键会立刻暴露；和别的程序共用，就设 `extra="ignore"`：

```python title='和别的程序共用 .env'
model_config = SettingsConfigDict(env_file=".env", extra="ignore")
```

> [!NOTE] mypy 报 Settings() 少传参数
> `DATABASE_URL` 没有默认值，mypy 会认为 `Settings()` 少传了它。在 mypy 配置里加 `plugins = ["pydantic.mypy"]` 就好，原因见[《类型信息的分发与消费》](/python-type-information-distribution-and-consumption.html#3-检查器怎样认识运行时生成的方法)。

### 4. 多环境配置

指定多个 `.env` 文件，右边的覆盖左边的：

```python title='多个 .env 文件：右边覆盖左边'
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    DB_HOST: str
    API_KEY: str

    model_config = SettingsConfigDict(
        env_file=(".env.base", ".env.production"),
        env_file_encoding="utf-8",
    )
```

| 字段 | `.env.base` | `.env.production` | `Settings()` 得到 |
|---|---|---|---|
| `DB_HOST` | `localhost` | `db.internal` | `db.internal`，右边的覆盖 |
| `API_KEY` | `dev-key` | 没有写 | `dev-key`，沿用左边的 |

Table: 两个 .env 文件逐个字段合并

注意第二行：生产环境忘写 `API_KEY`，会悄悄用上开发环境的值。这类不能有默认值的配置，不要写进 `.env.base`。

也可以根据环境变量选择**一个**配置文件，类似 Spring Profile：

```python title='按 ENV 环境变量动态选择配置文件'
import os
from pydantic_settings import BaseSettings, SettingsConfigDict

# 先从系统环境获取当前运行环境，默认 development
run_env = os.getenv("ENV", "development")

class Settings(BaseSettings):
    DEBUG: bool
    DATABASE_URL: str

    # 动态加载 .env.development 或 .env.production
    model_config = SettingsConfigDict(
        env_file=f".env.{run_env}",
        env_file_encoding="utf-8",
    )

settings = Settings()
```

### 5. 对比 Spring `@ConfigurationProperties`

两者目的相同——把松散的配置字符串映射为强类型对象——但实现差异明显：

| 特性 | Pydantic BaseSettings | Spring `@ConfigurationProperties` |
|---|---|---|
| 底层核心技术 | 类型注解运行时解析 | 反射、Setter 或构造器注入 |
| 配置来源 | 显式传值、环境变量、默认值；`.env` / secrets 需配置启用；JSON / YAML / TOML 用包里自带的 `YamlConfigSettingsSource` 等来源，在 `settings_customise_sources()` 里启用 | Spring Boot 常用 `.properties`、`.yml` / `.yaml` 与环境变量 |
| 框架耦合度 | 完全独立，任何脚本都能直接实例化 | 深度绑定 Spring 容器，需为 Bean |
| 前缀映射机制 | `env_prefix="APP_"` 匹配 `APP_PORT`；嵌套模型要设 `env_nested_delimiter="__"`，`DB__URL` 对应 `settings.db.url` | 天然层级嵌套，`prefix = "app"` 匹配 `app.database.url` |
| 校验触发时机 | 实例化时立即校验 | 容器启动阶段，需配合 `@Validated` |
| 宽松绑定 | 较严格，主要靠大小写不敏感 | 极宽松，`server.port`、`server_port`、`SERVER_PORT` 都能映射 |

Table: Pydantic BaseSettings 与 Spring @ConfigurationProperties 的对比

## 七、选型：边界校验一次，内部自由传递

### 1. TypedDict、dataclass 与 Pydantic 对比

| 特性 | TypedDict | dataclass | Pydantic |
|---|---|---|---|
| 运行时类型 | 普通 `dict` | 自定义类实例 | 自定义类实例 |
| 运行时校验 | 无 | 无（除非手写 `__post_init__`） | 普通构造默认校验；绕过路径见[第三章](#5-哪些操作不会校验) |
| 类型转换 | 无 | 无 | 默认允许部分转换（`"1"` → `1`），可开启严格模式 |
| 类型检查 | 静态 | 静态 | 静态 + 运行时 |
| 性能开销 | 零（就是 dict） | 极低 | 有（校验成本） |
| 序列化 | 本身是 dict；值仍须能被 JSON 编码 | 需 `asdict()`，特殊类型另处理 | 内置 `model_dump_json()` |
| Schema 生成 | 自身没有，可用 `TypeAdapter` | 自身没有，可用 `TypeAdapter` | `model_json_schema()` |
| 适用场景 | 已经是 dict 的数据 | 内部数据传递 | 系统边界、外部输入 |

Table: TypedDict、dataclass、Pydantic 三者对比

### 2. 选型决策树

```mermaid
%% 图：数据契约选型决策树：外部数据用 Pydantic，内部传递用 dataclass，只约束形状用 TypedDict
flowchart TB
    Q0{"这组数据从哪来？"}
    Q0 -->|"外部：HTTP / JSON / YAML / 环境变量"| Q1{"来自环境变量或 .env？"}
    Q1 -->|"是"| S["Pydantic BaseSettings"]
    Q1 -->|"否"| M["<b>Pydantic BaseModel</b><br/>进门时解析并校验一次"]
    Q0 -->|"内部：模块之间传递"| D["<b>@dataclass</b><br/>• 不该被改：加 frozen=True<br/>• 实例很多：加 slots=True<br/>• 两个可以一起加"]
    Q0 -->|"已有 dict：输入已可信或已校验"| Q3{"只想约束形状、不改运行时行为？"}
    Q3 -->|"是"| TD["TypedDict"]
    Q3 -->|"否，要校验值"| M
    classDef q fill:#fff7e0,stroke:#c98a00,color:#222
    classDef a fill:#eef4fb,stroke:#5b8dc9,color:#222
    class Q0,Q1,Q3 q
    class S,M,D,TD a
```

定下载体之后，单个字段的取值这样约束：

| 约束什么 | 选用 |
|---|---|
| 只能是几个固定字符串之一 | `Literal` |
| 固定的几种取值，代码里要按它分支 | `Enum` |
| 数值范围、长度、格式 | `Annotated` + Pydantic 的 `Field` |

Table: 字段取值约束的写法

### 3. 核心原则：边界校验一次，内部自由传递

**在系统边界用 Pydantic 校验一次，内部传递 `@dataclass` 对象。**

外部的数据不可信，要在入口检查；通过检查以后，内部代码由 mypy 保证不会用错类型，不必每一层再查一遍。

#### 3.1 从边界模型取出内部需要的字段

把前面的 `InferenceConfig` 转成调度器只读的参数：

```python title='从边界模型显式提取内部所需字段'
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class SamplingOptions:
    max_tokens: int
    temperature: float

config = InferenceConfig.model_validate(
    {"model_name": "llama-3", "backend": "cuda", "max_tokens": "32"}
)
options = SamplingOptions(config.max_tokens, config.temperature)
print(options.max_tokens, options.temperature)  # 32 1.0
```

「校验过」只对当时的那些值成立。后来又改了字段，或者数据来自另一个外部接口，就要重新校验。

两边的注解也要写实。Pydantic 字段写成 `batch_size: Any`，运行时不校验，mypy 也不检查，等于两头都放弃。

#### 3.2 真实的引擎怎么分：vLLM v0.35.0

一个请求带着 `{"max_tokens": "32"}` 进来，经过的类型依次是：

![vLLM 里一个请求经过的几种类型](/img/in-post/python-data-contract-design-dataclass-pydantic-and-settings-vllm-layers.svg)

| 位置 | 类型 | 例子 | 为什么用它 |
|---|---|---|---|
| HTTP 入口 | Pydantic `BaseModel` | `ChatCompletionRequest` | 外部输入，要转换、报错、生成文档 |
| 启动配置 | `pydantic.dataclasses.dataclass` | `SchedulerConfig` 等，`vllm/config/` 下几乎都是 | 启动时校验一次，之后像普通 dataclass 一样用 |
| 采样参数、进程间消息 | `msgspec.Struct` | `SamplingParams`、`EngineCoreRequest` | 每个请求都要编码，发给另一个进程 |
| 引擎内部 | `@dataclass(frozen=True)` | `KVCacheSpec` | 进程内传递，不再校验 |

Table: vLLM v0.35.0 在不同位置选用的数据类型

**说明**：

- 只有第一层会接触用户发来的数据，所以完整的校验放在这里。
- `pydantic.dataclasses.dataclass` 的写法和标准库一样，但构造时会校验和转换：`max_tokens` 声明为 `int`，传 `"32"` 得到 32。已经有一批 dataclass、想补上校验时，换一行导入就行。
- `msgspec.Struct` 是 msgspec 库的数据类，擅长快速编码和解码。它在构造时不检查类型，业务上的检查由 vLLM 自己写在 `SamplingParams` 里。

#### 3.3 两种放错位置的写法

1. **内部到处用 Pydantic**：每次构造对象都跑一遍校验，在每 token 都要构造对象的推理热路径上会成为可观的开销；
2. **边界用 dataclass**：外部脏数据长驱直入，错误在很深的调用栈里才暴露，排查成本极高。

`attrs` 同样是成熟选择，支持转换器、校验器等能力；已有项目依赖它时，不必为了统一工具而迁移。选型要看现有模型能力和热路径的实际成本。

## 八、附：Java 与 Python 数据契约对照

| 场景 | Java | Python |
|---|---|---|
| 限制字段重新赋值的载体 | `record` | `@dataclass(frozen=True)`（两者都非深度不可变） |
| 减模板代码 | Lombok `@Data` / `@Value` / `@Builder` | `@dataclass` |
| 运行时字段校验 | Bean Validation + `@Valid`（需显式触发） | Pydantic `BaseModel`（默认触发） |
| JSON 序列化 / 反序列化 | Jackson `ObjectMapper` | Pydantic `model_dump_json()` / `model_validate_json()` |
| API Schema 生成 | springdoc 读取类型与约束 | `model_json_schema()`；FastAPI 集成到 OpenAPI |
| 配置绑定 | Spring `@ConfigurationProperties` | Pydantic `BaseSettings` |
| 字典类型约束 | `Map<K,V>` + DTO | `TypedDict` |
| 轻量返回值 | `record` / 匿名类 | `NamedTuple` |

Table: Java 与 Python 数据契约对照

## 九、本文小结

本篇的结论：

1. **`@dataclass` 只生成方法，不校验**：它把注解当字段清单，`max_tokens="32"` 照样构造成功，到计算时才出错；`__post_init__` 能补手工校验，但不转换类型、不聚合错误，还要和注解各写一遍（第二章）。
2. **Pydantic 让一个类同时服务三方**：mypy 读它做静态检查，`model_validate` 按它解析、转换并一次报出全部错误，`model_json_schema` 按它生成 Schema；`model_construct`、`model_copy(update=...)`、字段赋值默认不校验（第三章）。
3. **契约包括进出**：YAML / JSON 读成 dict 后交给 `model_validate`，嵌套自动构建，配置错误在启动时暴露；自己控制的配置文件用 `extra="forbid"` 抓拼错的键（第四章）。
4. **契约要能演进**：改名分双读、写新名、删旧名三次发布，`AliasChoices` 双读、`serialization_alias` 控制导出键；新增字段带默认值，对外 API 用 `extra="allow"` 加日志接住新客户端；废弃字段先标 `deprecated` 再删；结构大改用版本号判别联合，在入口升级到最新版本（第五章）。
5. **配置也是契约**：`BaseSettings` 先按优先级选来源，再校验，选中的值非法时不回退到低优先级的来源；`.env` 里有不认识的键默认报错，和别的程序共用时设 `extra="ignore"`（第六章）。
6. **边界校验一次，内部自由传递**：外部数据进门时用 Pydantic，内部传递用 `@dataclass`，已有且可信的 dict 用 `TypedDict` 约束形状；vLLM 也是这样分的：入口用 `BaseModel`，启动配置用 Pydantic dataclass，跨进程消息用 `msgspec.Struct`，引擎内部用普通 dataclass；不要在每 token 的热路径上反复校验（第七章）。

### 类型系统三篇合起来

三篇共同的问题是：**写在代码里的一个类型，怎样真的拦住错误？** 跟着 `max_tokens` 这个字段走一遍：

1. **写下来。** 它可能没有，就写成 `int | None`。意思写清楚了，但注解本身不强制任何检查（上篇[第三章](/python-type-expression-and-the-typing-toolbox.html#三一个值有几种可能)）。
2. **让工具读得到。** 注解随源码走，C 扩展和没写注解的库靠 `.pyi` 存根，`py.typed` 告诉检查器这个包的注解可信（中篇[第二章](/python-type-information-distribution-and-consumption.html#二类型载体与分发存根typeshed-与-pytyped)）。
3. **代码写错了，由静态检查拦。** mypy 不执行代码，忘了判断 `None` 就做加法，在运行之前就会报错。它看不到运行时进来的数据（中篇[第三章](/python-type-information-distribution-and-consumption.html#三类型信息消费层上静态分析与推理)）。
4. **数据不对，由运行时的库拦。** 请求里的 `"32"` 是字符串：`@dataclass` 只把注解当字段清单，照样收下；Pydantic 按注解转换、校验（中篇[第四章](/python-type-information-distribution-and-consumption.html#四类型信息消费层下动态消费运行时如何读取类型注解)，本篇[第二章](#二dataclass标准库的数据类)、[第三章](#三pydantic带校验的数据模型)）。
5. **所以校验放在边界，做一次。** 外部数据进门时用 Pydantic，进来以后用 `@dataclass` 传递，由 mypy 管住内部的代码（[第七章](#七选型边界校验一次内部自由传递)）。

约束来自读注解的工具，不来自注解。所以注解要写（先给人和 IDE 读，将来上 mypy 不用回头补），边界要校验，热路径要干净。

## 十、自测

1. `@dataclass` 与 Pydantic `BaseModel` 各该用在什么位置？为什么？

   <details markdown="1"><summary>答案</summary>

   `dataclass` 适合内部轻量数据传递，默认不做字段类型校验，但对象构造和访问仍有成本；Pydantic 适合系统边界（配置、请求、外部输入），提供解析、校验和结构化错误。是否转换内部结构应看职责和测量结果，避免在每 token 的循环里无谓地重复校验。

   </details>

2. 为什么“注解要写，哪怕暂时不上 mypy”？

   <details markdown="1"><summary>答案</summary>

   注解首先是给人读的接口文档，其次是让 IDE 能补全与跳转，再次是让将来上 mypy 时不必回头补；而边界上的 Pydantic 校验直接依赖注解生成。不写注解的代价在读别人代码时才显现。

   </details>

3. `Settings` 里声明 `PORT: int = 8000`，`.env` 写着 `PORT=9000`，启动前又 `export PORT=hello`。`Settings()` 的结果是什么？

   <details markdown="1"><summary>答案</summary>

   抛 `ValidationError`；启动代码未捕获时进程退出。环境变量的优先级高于 `.env`，所以 `PORT` 取到的是字符串 `"hello"`；它无法转换成 `int`，校验失败。`.env` 里的 `9000` 和默认值 `8000` 不会被当作"后备"再试一次——取值和校验是两步，先定来源，再校验。

   </details>

4. 服务端把 `max_tokens` 改名为 `max_completion_tokens`，改完的新客户端已经只发新名。还没升级的旧服务端，模型里只有 `max_tokens: int = 2048`、`extra` 用默认值。新客户端发来 `{"max_completion_tokens": 64}`，旧服务端用多少作为生成上限？要让这次改名不出这个问题，发布顺序应该怎么排？

   <details markdown="1"><summary>答案</summary>

   用 2048。默认 `extra="ignore"`，旧服务端不认识 `max_completion_tokens`，把它静默丢弃，`max_tokens` 取默认值，没有任何报错。正确顺序是先让所有读方双读（`AliasChoices("max_completion_tokens", "max_tokens")`），读方全部升级后写方才改写新名，最后确认没人再发旧名时删掉旧名。

   </details>

5. `config` 是校验通过的 `InferenceConfig`，`max_tokens` 限制在 1 到 32768。`config.model_copy(update={"max_tokens": -1})` 会报错吗？再把得到的对象传给 `InferenceConfig.model_validate()` 呢？

   <details markdown="1"><summary>答案</summary>

   都不报错。`model_copy` 不校验 `update` 里的值；`model_validate` 收到的已经是这个类的实例，默认原样返回。要检查，就先 `model_dump()` 成字典再校验。

   </details>

6. `Settings` 只声明了 `PORT`，`.env` 里有 `PORT=9000` 和 `HF_TOKEN=abc`。`Settings()` 的结果是什么？把 `HF_TOKEN` 从 `.env` 挪到系统环境变量呢？

   <details markdown="1"><summary>答案</summary>

   第一种报 `Extra inputs are not permitted`，因为 `BaseSettings` 默认 `extra="forbid"`，会检查 `.env` 里的每个键；共用 `.env` 时设 `extra="ignore"`。第二种正常，环境变量只按字段名去取，不检查多余的。

   </details>

[^q0]: 原则是**边界要校验，内部要干净**：外部数据进门（HTTP 请求、配置文件、环境变量、消息）用 Pydantic 解析并校验，内部按需改用 `@dataclass`（或 `attrs`）传递，靠 mypy 检查类型使用。`TypedDict` 适合给已有且可信的 `dict` 加静态形状约束，不执行运行时校验。校验结论依赖对象之后未被非法修改；新的外部入口仍要重新建立信任。序列化由契约类的 `model_dump` / `asdict` 派生，配置由 `BaseSettings` 读取并校验（`.env` 里多余的键默认报错），避免另写一套字段清单（[第二章](#二dataclass标准库的数据类)、[第三章](#三pydantic带校验的数据模型)、[第四章](#四序列化反序列化与-schema-生成)、[第六章](#六basesettings配置即契约)、[第七章](#七选型边界校验一次内部自由传递)）。

[^q1]: 拆成三次发布：先让所有读方双读（`validation_alias=AliasChoices(新名, 旧名)`，导出仍用 `serialization_alias` 写旧名）；读方全部升级后，写方改写新名；日志里旧名归零、旧配置文件迁移完，再删掉旧名。任意相邻两个阶段的进程同时在线，读方都认得写方写的键。新增字段要带默认值，旧服务端的 `extra` 策略决定新字段是被静默丢弃、拒绝还是保留；结构大改时用 `version` 字段 + 判别联合，在入口把旧版本升级到最新版本（[第五章](#五契约演进字段改名增删与多版本并存)）。
