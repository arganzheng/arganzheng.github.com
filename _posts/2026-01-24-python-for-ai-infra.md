---
layout: post
title: Python 在 AI-Infra：从语言机制到生产交付（总纲）
subtitle: Python for AI-Infra, from Language Mechanisms to Production Delivery (Overview)
tags: [Python, AI-Infra]
catalog: true
updated: 2026-12-29
---


## 总览：Python 在系统里负责哪一段

《Python 在 AI-Infra：从语言机制到生产交付》包含**十七篇正文，另有一篇总结自测**，分成七个部分（语言机制六篇、类型系统三篇、并发三篇、动态机制两篇，其余各一篇），面向有后端工程经验（尤其是 Java 背景）、准备转向 AI-Infra 方向的工程师，系统梳理这个方向真正需要的 Python 能力：语言核心机制、类型系统与数据契约、并发与异步、反射与元编程、内存管理、测试与调试、以及工程化交付。

[《AI 算法工程师学习地图》](/ai-algorithm-engineer-learning-roadmap.html)的[《算法工程师的工具箱》](/tooling-for-ai-algorithm-engineers.html)只讲训练代码里用到的 Python 子集；想看语言机制与运行时的算法工程师，可以按需读本系列。

这个系列不是 Python 语法教程，也不是技巧集合，而是试图回答一个问题：

> **在 AI-Infra 系统里，Python 并不承担最重的计算，那它到底承担什么？为此需要掌握它的哪些机制？[^q0]**

答案是：真正吃算力的部分由 CUDA、C++、通信库和专用推理引擎完成，Python 承担的是**组织、调度、扩展、观测和交付**——它是整个系统的**控制平面和胶水层**。

这个定位决定了需要掌握的东西：不是"怎么写出更短的代码"，而是**语法背后是哪些机制在起作用、类型如何被表达和强制、任务如何协作、系统如何扩展、内存如何被占用与回收、正确性如何保障、制品如何交付**。

以一个推理请求为例，Python 并不是在 GPU 旁边“等结果”的空壳。启动时装配后端，请求到来时管住输入、队列和调用，结束后还要释放资源、留下能排错的线索：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：推理服务启动时的装配与请求到来后的执行路径
flowchart TB
    ENV["<b>安装与启动（17）</b><br/>锁定依赖、选择制品、加载配置"]
    REG["<b>导入并装配后端（03、13–14）</b><br/>模块执行、注册表、插件契约"]
    REQ["<b>请求进入边界（07–09）</b><br/>读取注解，校验并转换输入"]
    QUEUE["<b>等待与调度（10–12）</b><br/>有界队列、任务协作、取消与背压"]
    CALL["<b>调用模型</b><br/>• 05：可调用对象与协议<br/>• 重计算交给原生库和 GPU"]
    EXIT["<b>返回或失败退出（15）</b><br/>释放引用与资源"]
    OBS["<b>验证与定位</b><br/>• 16：测试重放路径<br/>• 异常链、日志记录结果"]
    ENV --> REG
    REQ --> QUEUE --> CALL --> EXIT
    REG -- "启动完成，提供可调用后端" --> CALL
    EXIT -. "保留排错线索" .-> OBS
```

测试在开发和回归时重放这些路径，日志与异常链则帮助定位实际运行中的问题。后面的十七篇，就是拆开这条链上各个看似普通的动作。

系列的逻辑链条是这样递进的：

> **代码是怎么运转的 → 代码怎么写得健壮 → 如何高效协作 → 如何扩展 → 内存如何优化 → 如何确保没有问题、出了问题如何定位 → 怎么交付**

每一步对应一个部分，分篇见文末目录：

| 部分 | 篇 | 主题 | 解决的问题 |
|---|---|---|---|
| 一 | 01–06 | 核心机制 | **代码是怎么运转的**——模块如何被加载、对象如何被调用、一行语法背后是哪些协议在起作用 |
| 二 | 07–09 | 类型系统与数据契约 | **代码怎么写得健壮**——类型如何表达、被谁消费，以及如何在系统边界上强制数据契约 |
| 三 | 10–12 | 并发与异步 | **如何高效协作**——如何组织任务，让资源既不闲着也不打架 |
| 四 | 13–14 | 动态机制 | **如何扩展**——如何让系统容纳变化，又不失控 |
| 五 | 15 | 内存管理 | **内存如何优化**——内存如何分配与回收，开销来自哪里，增长与泄漏如何定位 |
| 六 | 16 | 测试与调试 | **如何确保没有问题、出了问题如何定位**——如何验证行为真的符合预期，以及故障发生时用哪些工具排查 |
| 七 | 17 | 工程化与交付 | **怎么交付**——怎么把这些代码变成一个可以交付的东西 |

Table: Python 系列七个部分的主题与解决的问题

这条链条是有顺序依赖的：不理解 `import` 的副作用，就看不懂插件注册（一 → 四）；不理解类型注解如何被运行时消费，就说不清 Pydantic 的校验从哪来（二 → 七的配置管理）；不理解 GIL，就判断不了推理服务该起几个 worker（三 → 七的部署）。

前六个部分解决"写对"，第七部分解决"交付"。


## 缩写

{% include glossary-table.html series="python-for-ai-infra" %}

## 为什么写这个系列？

### Python 语法很容易，Python 工程不容易

一个有经验的 Java 工程师，学 Python 语法大概需要三天。真正的困难不在语法，而在两件事：

**其一，带着 Java 的心智模型写 Python。** 结果是代码能跑，但处处别扭，也无法读懂真实项目的源码：

- 以为类型注解会在运行时生效（不会，除非有 Pydantic 这类消费者）；
- 用 `interface` 的思路理解一切抽象，看不懂 `Protocol` 为什么不需要继承；
- 用线程池的思路理解并发，撞上 GIL 之后不知道为什么多线程没变快；
- 以为 `import` 只是声明依赖，没意识到它可能触发算子注册和 CUDA 初始化；
- 以为虚拟环境和 classpath 是一回事，然后在依赖冲突里挣扎。

**其二，踩不到真正的坑，直到线上出问题。** Python 的灵活性把很多问题推迟到运行时：可变默认参数、闭包的延迟绑定、循环导入、`__hash__` 被自动置 `None`、异步函数里的阻塞调用、缓慢的内存增长——这些在 code review 里很难发现，在小规模测试里也不暴露。

### 现有材料的断层

目前关于 Python 的材料，大致分布在几个彼此不衔接的层次：

- **入门教程**：讲完 list、dict、类和函数就结束，不涉及机制；
- **技巧文章**：孤立的 tips，读完不知道什么时候该用、代价是什么；
- **官方文档**：准确但缺少工程语境，不会告诉你"在什么场景下这个特性才值得用"；
- **Web 后端的工程实践**：有价值，但 AI-Infra 的约束不同——GIL 与 GPU 的关系、几个 GB 的二进制依赖、长生命周期的推理任务、动辄几十 GB 的模型加载，这些是 Web 场景里不存在的问题。

### 这个系列的取法

**以 Java 为参照系。** 每个特性都会说明：它解决什么问题、怎么用、**Java 中对应什么**、在真实 AI-Infra 项目里长什么样。这种对照不是为了比较优劣，而是因为**已有的知识是最好的脚手架**——知道 `Protocol` 对应"不需要 implements 的 interface"，比单独记住它的语法有效得多。同时也会指出**对照失效的地方**：`@dataclass` 不是 Lombok（一个运行时 `exec`，一个编译期改 AST），`X | None` 不是 `Optional<T>`（一个纯注解，一个运行时包装对象）。

**代码取自真实项目。** 例子尽量来自 PyTorch、vLLM、FastAPI、Pydantic、httpx、SQLAlchemy 的源码，而不是造出来的 `Foo`/`Bar`。目标是读完之后能读懂这些项目，而不是只能通过练习题。

**讲清代价，不只讲用法。** 每个机制都会说明它的边界和成本：元类动态生成的属性不一定能被静态检查器推断，运行时校验要评估热路径成本，`__slots__` 的省内存收益取决于对象数量。**知道什么时候不该用，比知道怎么用更重要。**


## 适合哪些读者？

### 从后端转向 AI-Infra 的工程师

这是本系列的主要读者。适合有 Java、Go、C++ 后端经验，现在需要参与模型服务、推理框架、训练平台或 AI 中间件建设的工程师。

如果你能写出可用的 Python 代码，但希望搞清楚下面这些问题，本系列会比较合适：

- 为什么 `import` 一个模块就能让后端注册生效？
- 类型注解在运行时到底存不存在，Pydantic 是怎么用它做校验的？
- GIL 到底在什么时候放开，多线程什么时候真的有用？
- 为什么推理服务的 worker 数不能随便调大？
- 一个插件系统应该用元类、装饰器还是 `__init_subclass__`？
- Python 层的内存增长怎么定位？
- 为什么本地跑得好的项目，装到别的机器上就 `ImportError`？

### 想读懂推理框架源码的开发者

适合准备阅读或贡献 vLLM、TGI、Ray Serve、PyTorch 这类项目的开发者。

这些项目大量使用 Python 的高级特性：`Protocol` 和 ABC 定义后端抽象、`ParamSpec` 保留装饰器签名、元类做模型注册、entry points 做插件发现、`TypedDict` 描述状态字典、`contextvars` 传递请求上下文。不熟悉这些机制时，源码会显得像天书——不是逻辑复杂，而是**语言特性不认识**。

### 算法与模型工程师

适合已经能训练和调用模型，但希望把代码从"能跑的脚本"提升为"可维护的服务"的工程师。

即使不做基础设施，理解这些也有直接价值：为什么 notebook 里的代码搬到服务里就出问题、为什么显存没释放、为什么依赖装不上、怎么让代码被别人可靠地复用。

### 希望系统补齐 Python 工程能力的开发者

适合已经用 Python 一段时间，但知识是零散积累的开发者——会用但不确定为什么这样用，遇到坑靠搜索解决，缺少一条串起来的主线。


## 章节结构与分章导读

### 1. 代码是怎么运转的：语言机制与运行时原理

第一部分共六篇，沿着"一段代码的生命周期"这条线组织，每篇回答一个问题：

1. [《代码如何被执行》](/python-execution-model-code-objects-functions-and-frames.html)：一段源码从文本变成正在运行的代码，中间经过哪几种对象，各在什么时候产生？
2. [《作用域与闭包》](/python-scopes-and-closures.html)：函数体里写下一个名称，Python 去哪里找它；外层函数返回后，内层函数为什么还能用它的变量？
3. [《模块与导入系统》](/python-modules-and-the-import-system.html)：`import` 一个名字时去哪里找、找到之后做了什么；为什么换一种启动方式就 `ImportError`？
4. [《异常处理与失败传播》](/python-exceptions-and-failure-propagation.html)：异常抛出后沿什么路径传播，什么样的处理方式是安全的？
5. [《对象模型与协议》](/python-object-model-and-protocols.html)：对象怎么被创建，属性和方法怎么被找到，语法怎么交给对象自己决定？
6. [《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html)：这三种写法各在什么时候执行、改变了哪一段调用或执行过程？最后用一个推理组件把六篇串起来完整追踪一遍。

这一部分的必要性在于：Python 里很多"看起来简单"的写法，背后都是可替换的机制。

| 写法 | 背后的机制 |
|---|---|
| `import mypackage.backends` | 可能触发算子注册、插件发现、CUDA 扩展加载 |
| `model(x)` | 实际调用的是 `__call__` |
| `with torch.inference_mode()` | 上下文管理协议 |
| `for batch in loader` | 迭代器与生成器协议 |
| `super().__init__()` | 并不简单等于"调用父类方法"，取决于 MRO |

Table: 五种常见写法背后的可替换机制

不理解这些机制，就只能把 AI-Infra 源码当成黑盒；理解之后，才能看出一个框架为什么这样设计。

其中[《模块与导入系统》](/python-modules-and-the-import-system.html)回答了一个高频故障："为什么本地能跑，装到别的机器上就 `ImportError`"——答案在 `sys.path` 的构成、src 布局与 editable 安装的关系里。

### 2. 代码怎么写得健壮：类型系统与数据契约

第二部分共三篇，讨论 Python 的类型系统与数据契约。核心洞察是：与 Java 的类型声明、编译检查、`.class` 元数据和反射形成的链条不同，**Python 的注解默认不触发类型检查，需要另选消费者**。

1. **提供层**：注解语法、typing、typing_extensions .pyi 存根、typeshed、types-*、py.typed / PEP 561
2. **消费层**：静态：mypy、pyright（开发时检查）动态：isinstance、get_type_hints、@dataclass、Pydantic、beartype（运行时读取）
3. **数据契约**：@dataclass、BaseModel、TypedDict 序列化、JSON Schema、BaseSettings

这个拆分解释了很多困惑：为什么写了 `x: int = "hello"` 不报错（解释器不消费注解）；为什么 `@dataclass` 读注解却不校验（它只把注解当字段清单）；为什么 Pydantic 能做到校验（它在类创建时用元类构建了验证树）。

三篇各回答一个问题：

1. [《类型表达与 typing 工具箱》](/python-type-expression-and-the-typing-toolbox.html)：类型意图怎么写下来——`typing` 工具箱里每个工具表达哪一种意图？
2. [《类型信息的分发与消费》](/python-type-information-distribution-and-consumption.html)：写下的注解怎么随包分发；静态检查器和运行时框架读到的是同一份信息吗，各自能做什么、不能做什么？
3. [《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)：什么时候用 `dataclass`、什么时候上 Pydantic，校验放在系统的哪一层？

[《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)落到工程实践：数据契约的设计。什么时候用 `dataclass`、什么时候上 Pydantic、`TypedDict` 适合什么，以及核心原则——**在系统边界做校验，内部用 `dataclass` 等结构传递，避免无必要地重复校验**。`dataclass` 不自动检查字段类型，也不是对象创建“零开销”。

### 3. 如何高效协作：并发、异步与任务协作

第三部分处理并发，分上、中、下三篇。前提是：AI-Infra 里 Python 通常不做重计算，但**吞吐、尾延迟和资源利用率很大程度上取决于 Python 是否正确组织了并发任务**。三篇都围绕同一个推理网关：每秒 200 个请求时 p99 延迟涨到 8 秒，GPU 利用率却只有 30%。

[《并发、异步与任务协作（上）——线程与进程》](/python-concurrency-threads-and-processes.html)从 GIL 讲起，它是 Java 工程师最容易误判的地方：

- 纯 Python 计算不能靠多线程加速，等待 I/O 和许多原生计算会释放 GIL；
- 线程适合等待型任务，用有界队列和锁配合；运行中的线程停不下来；
- 进程能用上多核，代价是内存各一份、数据要序列化、上下文不会跟过去。

[《并发、异步与任务协作（中）——asyncio》](/python-concurrency-asyncio.html)讲一个线程怎么同时照看几千个请求：协程、`Task`、`Future` 与事件循环怎么配合，阻塞代码放到哪里，一组任务里有一个失败或超时后怎么收场，请求上下文怎么传。

[《并发、异步与任务协作（下）——把三种模型组合成推理服务》](/python-concurrency-combining-models-into-an-inference-service.html)把前两篇的部件装成一个推理服务：攒批、流式返回、推理线程与 GPU、过载时的上限、worker 数与停机，最后回到开头的网关，查出瓶颈在哪里。

贯穿三篇的是三个工程问题：**瓶颈在 CPU、GPU、网络还是外部服务？任务之间如何协作？下游跟不上上游时，系统如何保持稳定？**

### 4. 如何扩展：动态机制

第四部分讨论 Python 的动态能力，分上、下两篇。AI-Infra 系统要不断接入新模型结构、新硬件后端、新量化方式，写死的 `if backend == "cuda"` 很快会失控。

[《动态机制（上）——反射与类的创建》](/python-dynamic-mechanisms-reflection-and-class-creation.html)讲语言本身提供了什么：

- **反射**：运行时读对象的属性和函数的签名，FastAPI 就是这样知道一个接口要哪些参数的；
- **类创建时的钩子**：一条 `class` 语句分几步执行，`__init_subclass__`、类装饰器和元类各在哪一步插手；
- **代价**：调用栈难读、类型信息丢失、反射放进热路径会浪费时间。

[《动态机制（下）——用动态机制搭插件系统》](/python-dynamic-mechanisms-building-a-plugin-system.html)把它们用到一个完整的例子上：三个后端，一个正常，一个缺依赖，一个方法名拼错了。从一张注册表开始，依次解决谁来填表、怎么在启动时查出坏插件、坏了要不要继续运行、怎么升级、谁有权决定加载什么，最后和 vLLM 的做法对照。

两篇的共同原则是：**启动时用动态机制做选择，把错误也暴露在启动时；请求来了，只做普通的函数调用。**

### 5. 内存如何优化：分配机制、对象开销与泄漏定位

第五部分讨论内存。AI-Infra 的内存问题有其特殊性：它同时涉及 Python 对象、大块张量、CPU 与 GPU 两套地址空间，而且增长往往是缓慢的，直到 OOM 才暴露。

这一篇先建立 CPython 机制层面的理解——引用计数、循环垃圾回收的分代策略、pymalloc 的分配器结构。这些机制解释了一类反直觉的现象：**为什么对象已经不可达、`gc.collect()` 也执行了，进程的 RSS 却没有下降**。答案在于内存归还是分层的：小对象占用的块可以先回到 pymalloc 的池里，底层内存未必立刻归还给操作系统；大块原生内存与 GPU 显存还有各自的分配器。

在此基础上讨论具体的开销来源：

- 对象头与 `__dict__` 的固定开销，以及 `__slots__` 能省下多少、什么条件下才值得用；
- 容器保存的是引用而非内联数据，因此 `list[float]` 与 NumPy 数组的内存特征完全不同；
- 赋值、浅拷贝、深拷贝与视图（`memoryview`）的区别——这直接决定大张量是被复制还是被共享；
- GPU 显存的度量方式：`torch.cuda.memory_allocated()` 与 `memory_reserved()` 的差别，以及为什么 `nvidia-smi` 看到的数字通常更大。

最后是定位方法：`tracemalloc` 做分配溯源，`gc.get_referrers()` 和 `objgraph` 回答"这个对象还被谁引用着"。

贯穿这一篇的判断是：**内存问题多数不是"某处泄漏了"，而是"某处被意外长期持有了"**。缓存、闭包、未回收的 Task、全局注册表都是常见的意外强引用来源，它们在语义上都是"合理的引用"，只是生命周期比预期长。

### 6. 如何确保没有问题、出了问题如何定位：测试与调试

第六部分讨论正确性保障。AI-Infra 代码的正确性往往不能靠阅读判断：逻辑正确但时序错误、类型匹配但运行时值不符、代码不报错但内存持续增长。

这一篇分两部分。测试部分覆盖 pytest、fixture、Mock、异步测试、`monkeypatch`、覆盖率；调试部分覆盖 `pdb`、日志、异常链、`inspect`、`tracemalloc`、`faulthandler`、`cProfile`。

日志一节同时覆盖**调试期**（临时开 DEBUG 看清路径）和**生产期**（Handler/Formatter 配置、库与应用的责任分工、JSON 结构化、trace ID 注入）。这两件事常被混为一谈，但关注点完全不同。

最后给出一张**调试决策树**：看到什么现象，该拿哪个工具。工具本身不难，难的是知道什么时候用哪个。

### 7. 怎么交付：工程化与生产交付

第七部分讨论工程化。前六个部分讲"代码怎么写对"，这一篇讲"代码怎么变成可交付的东西"。

Java 工程师在这里会遇到最大的落差：

| Java | Python |
|---|---|
| Maven 内建依赖解析 | 文件本身不含解析器，工具需自选 |
| classpath 是查找路径；版本隔离需另看 ClassLoader 等机制 | `sys.path` 也是查找路径；常用独立虚拟环境隔离依赖 |
| 编译器强制类型检查 | mypy 是可选外挂，需自己装进 CI |
| Maven 约定 `src/main/java` 等默认布局 | 有 `src` 等常见布局与打包标准，但需项目显式选择和配置 |
| JAR 通常不含 JVM，普通 JAR 也未必打包全部依赖；JNI 仍有平台约束 | wheel 通常不含解释器；纯 Python wheel 与含原生扩展的 wheel 平台约束不同 |

Table: 依赖与交付：Java 与 Python 的落差

这一篇覆盖 `pyproject.toml`、虚拟环境、依赖锁定与可复现构建、**AI-Infra 特有的依赖难题**（`torch==2.14.0+cu126` 的本地版本标识、`--index-url` 与 `--extra-index-url` 的区别、CUDA driver/runtime/wheel 三层兼容矩阵）、Ruff 与 pre-commit、打包分发、容器化交付，最后给出一个可直接用的项目骨架。

核心结论是：**Python 把 Java 里由框架和编译器强制的事情，交还给了你。** 这份自由度是 Python 在 AI 领域胜出的原因之一，但也意味着一个没有工程纪律的 Python 项目会腐化得更快。

### 8. 系列总结与通关自测

最后一篇不讲新内容：把十七篇正文压成一张速查表并逐篇回顾，拎出贯穿全系列的几条线与常见误区，然后给一套三段式通关自测，答案各自折叠，附「读过 / 掌握 / 能教人」的判据。各篇末尾的自测检验的是一篇读懂了没有，这一篇检验的是十七篇能不能连起来用；读完正文再做。

## 章节目录（建议按顺序阅读）

1. [代码如何被执行——code object、函数对象与执行帧](/python-execution-model-code-objects-functions-and-frames.html)
2. [名称在哪里被解析——作用域与闭包](/python-scopes-and-closures.html)
3. [代码如何被加载——模块与导入系统](/python-modules-and-the-import-system.html)
4. [出错后怎么传播——异常处理与失败传播](/python-exceptions-and-failure-propagation.html)
5. [对象如何工作——对象模型与协议](/python-object-model-and-protocols.html)
6. [改写调用与执行过程——装饰器、生成器与上下文管理器](/python-decorators-generators-and-context-managers.html)
7. [类型系统（上）——类型表达与 typing 工具箱](/python-type-expression-and-the-typing-toolbox.html)
8. [类型系统（中）——类型信息的分发与消费](/python-type-information-distribution-and-consumption.html)
9. [类型系统（下）——数据契约设计](/python-data-contract-design-dataclass-pydantic-and-settings.html)
10. [并发、异步与任务协作（上）——线程与进程](/python-concurrency-threads-and-processes.html)
11. [并发、异步与任务协作（中）——asyncio](/python-concurrency-asyncio.html)
12. [并发、异步与任务协作（下）——把三种模型组合成推理服务](/python-concurrency-combining-models-into-an-inference-service.html)
13. [动态机制（上）——反射与类的创建](/python-dynamic-mechanisms-reflection-and-class-creation.html)
14. [动态机制（下）——用动态机制搭插件系统](/python-dynamic-mechanisms-building-a-plugin-system.html)
15. [内存管理与优化](/python-memory-management-and-optimization.html)
16. [单元测试、问题定位与调试实践](/python-unit-testing-troubleshooting-and-debugging.html)
17. [项目工程化与生产交付](/python-engineering-and-production-delivery.html)
18. [系列总结与通关自测](/python-for-ai-infra-series-recap-and-self-test.html)


## 前置要求与说明

**前置要求**：需要具备一门静态类型语言（Java、C++、Go 等）的工程经验，以及基本的 Python 语法基础（能读懂函数、类、`list`/`dict` 的用法）。不要求熟悉 CUDA、分布式训练或任何具体推理框架的源码。

**版本基线**：正文以 **Python 3.11+** 为基线，涉及新特性时会标注引入版本（如 `3.10+`、`3.12+`）。`typing_extensions` 可回移部分类型工具，不能让旧解释器解析新语法，也不能回移任意标准库功能；兼容旧版本仍需选择对应语法与 API。

**关于时效性**：语言机制部分（前十六篇）相对稳定。**[《项目工程化与生产交付》](/python-engineering-and-production-delivery.html)是最容易过期的**——`uv` 仍在快速演进，PyTorch 的 CUDA 索引和版本矩阵每个大版本都在变。阅读时请以官方文档核对具体命令和版本号；但分层的思路、抽象依赖与锁定依赖的分工、把平台相关的重依赖交给基础镜像这些判断，应该会比具体工具活得更久。

**关于 AI-Infra 系统本身**：本系列讲的是 Python 这门语言在 AI-Infra 中的用法，不是训练框架或推理系统的架构。张量计算如何执行、调度器如何组 batch、KV Cache 如何管理、多卡如何协同，这些属于系统层的话题，本系列只在需要时借用它们的源码作为语言特性的例子，不展开原理。

**配套代码**：写文章时用来验证各个结论的小脚本（目前是前六篇的语言机制与《并发、异步与任务协作》[（上）](/python-concurrency-threads-and-processes.html)、[（中）](/python-concurrency-asyncio.html)、[（下）](/python-concurrency-combining-models-into-an-inference-service.html)三篇）在 [ai-learning-labs/python-for-ai-infra](https://github.com/arganzheng/ai-learning-labs/tree/main/python-for-ai-infra)，只依赖标准库，`python3 xxx.py` 直接运行。

[^q0]: Python 承担的是**组织、调度、扩展、观测和交付**——控制平面和胶水层：真正吃算力的部分由 CUDA、C++、通信库与推理引擎完成。因此要掌握的不是写更短的代码，而是七条链条上的机制：代码怎么运转（对象模型、属性查找、特殊方法、描述符、生成器）→ 怎么写得健壮（类型信息、数据契约）→ 怎么协作（并发：线程 / GIL / asyncio / 多进程）→ 怎么扩展（反射、元编程、插件发现与注册）→ 内存怎么占用与回收（引用计数、GC、Tensor 生命周期）→ 怎么确保没问题、出了问题怎么定位（测试、可观测、调试）→ 怎么交付（打包、依赖、环境）。系列的篇目就按这条链排列。
