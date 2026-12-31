---
layout: post
title: Python 在 AI-Infra：从语言机制到生产交付（总纲）
subtitle: Python for AI-Infra, from Language Mechanisms to Production Delivery (Overview)
tags: [Python, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-01-20
---

## 内容简介：Python 在系统里负责哪一段

《Python 在 AI-Infra：从语言机制到生产交付》包含**十八篇正文，另有一篇总结自测**，面向有后端工程经验（尤其是 Java 背景）、准备转向 AI-Infra 方向的工程师。它梳理这个方向真正需要的 Python 能力：语言机制、类型与数据契约、并发、动态机制、内存、测试与调试、工程化交付。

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
    ENV["<b>安装与启动（18）</b><br/>锁定依赖、选择制品、加载配置"]
    REG["<b>导入并装配后端（03、13–14）</b><br/>模块执行、注册表、插件契约"]
    REQ["<b>请求进入边界（07–09）</b><br/>读取注解，校验并转换输入"]
    QUEUE["<b>等待与调度（10–12）</b><br/>有界队列、任务协作、取消与背压"]
    CALL["<b>调用模型</b><br/>• 05：可调用对象与协议<br/>• 重计算交给原生库和 GPU"]
    EXIT["<b>返回或失败退出（15）</b><br/>释放引用与资源"]
    OBS["<b>验证与定位</b><br/>• 16：测试重放路径<br/>• 17：从现象找到原因<br/>• 异常链、日志记录结果"]
    ENV --> REG
    REQ --> QUEUE --> CALL --> EXIT
    REG -- "启动完成，提供可调用后端" --> CALL
    EXIT -. "保留排错线索" .-> OBS
```

测试在开发时重放这些路径，日志与异常链帮助定位线上的问题。后面的十八篇，就是拆开这条链上的每个动作。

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

- **以 Java 为参照**：每个特性都说明它解决什么问题、Java 里对应什么，也指出对照在哪里失效。例如 `@dataclass` 不是 Lombok，一个在运行时生成代码，一个在编译期。
- **代码取自真实项目**：例子尽量来自 PyTorch、vLLM、FastAPI、Pydantic 的源码，读完之后能读懂这些项目。
- **讲清代价**：每个机制都说明边界和成本。知道什么时候不该用，比知道怎么用更重要。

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

适合准备阅读或贡献 vLLM、SGLang、Ray Serve、PyTorch 这类项目的开发者。

这些项目大量使用 Python 的高级特性：`Protocol` 和 ABC 定义后端抽象、`ParamSpec` 保留装饰器签名、元类做模型注册、entry points 做插件发现、`TypedDict` 描述状态字典、`contextvars` 传递请求上下文。不熟悉这些机制时，读不懂源码往往不是因为逻辑复杂，而是**不认识用到的语言特性**。

### 算法与模型工程师

适合已经能训练和调用模型，但希望把代码从"能跑的脚本"提升为"可维护的服务"的工程师。

即使不做基础设施，理解这些也有直接价值：为什么 notebook 里的代码搬到服务里就出问题、为什么显存没释放、为什么依赖装不上、怎么让代码被别人可靠地复用。

### 希望系统补齐 Python 工程能力的开发者

适合已经用 Python 一段时间，但知识是零散积累的开发者——会用但不确定为什么这样用，遇到坑靠搜索解决，缺少一条串起来的主线。


## 系列的整体主线

十八篇沿着一条链递进：

> **代码是怎么运转的 → 代码怎么写得健壮 → 如何高效协作 → 如何扩展 → 内存如何优化 → 如何确保没有问题、出了问题如何定位 → 怎么交付**

每一步对应一个部分，分篇见文末目录：

| 部分 | 篇 | 主题 | 解决的问题 |
|---|---|---|---|
| 一 | 01–06 | 核心机制 | **代码是怎么运转的**——模块如何被加载、对象如何被调用、一行语法背后是哪些协议在起作用 |
| 二 | 07–09 | 类型系统与数据契约 | **代码怎么写得健壮**——类型如何表达、被谁消费，以及如何在系统边界上强制数据契约 |
| 三 | 10–12 | 并发与异步 | **如何高效协作**——如何组织任务，让资源既不闲着也不打架 |
| 四 | 13–14 | 动态机制 | **如何扩展**——如何让系统容纳变化，又不失控 |
| 五 | 15 | 内存管理 | **内存如何优化**——内存如何分配与回收，开销来自哪里，增长与泄漏如何定位 |
| 六 | 16–17 | 测试与调试 | **如何确保没有问题、出了问题如何定位**——如何验证行为真的符合预期，以及故障发生时用哪些工具排查 |
| 七 | 18 | 工程化与交付 | **怎么交付**——怎么把这些代码变成一个可以交付的东西 |

Table: Python 系列七个部分的主题与解决的问题

后面的篇会用到前面的结论，最重要的有三处：

- **不理解 `import` 会执行代码，就看不懂插件注册**：03 → 13、14。
- **不理解注解在运行时由谁读取，就说不清 Pydantic 的校验从哪来**：08 → 09。
- **不理解 GIL，就判断不了推理服务该起几个 worker**：10 → 12。

01–17 解决「写对」，18 解决「交付」。

## 章节结构与分章导读

### 1. 代码是怎么运转的：语言机制与运行时原理

第一部分共六篇，沿着"一段代码的生命周期"这条线组织，每篇回答一个问题：

1. [《代码如何被执行》](/python-execution-model-code-objects-functions-and-frames.html)：一段源码从文本变成正在运行的代码，中间经过哪几种对象，各在什么时候产生？[^q1]
2. [《作用域与闭包》](/python-scopes-and-closures.html)：函数体里写下一个名称，Python 去哪里找它；外层函数返回后，内层函数为什么还能用它的变量？[^q2]
3. [《模块与导入系统》](/python-modules-and-the-import-system.html)：`import` 一个名字时去哪里找、找到之后做了什么；为什么换一种启动方式就 `ImportError`？[^q3]
4. [《异常处理与失败传播》](/python-exceptions-and-failure-propagation.html)：异常抛出后沿什么路径传播，什么样的处理方式是安全的？[^q4]
5. [《对象模型与协议》](/python-object-model-and-protocols.html)：对象怎么被创建，属性和方法怎么被找到，语法怎么交给对象自己决定？[^q5]
6. [《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html)：这三种写法各在什么时候执行、改变了哪一段调用或执行过程？[^q6]最后用一个推理组件把六篇串起来完整追踪一遍。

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

### 2. 代码怎么写得健壮：类型系统与数据契约

第二部分共三篇。Java 里声明类型、编译检查、写进 `.class`、反射读取是一整条链；**Python 的注解默认没有人检查，要自己选谁来读它**。

1. [《类型表达与 typing 工具箱》](/python-type-expression-and-the-typing-toolbox.html)：想用类型说清一件事，该用哪个工具？写下的类型由谁检查？[^q7]
2. [《类型信息的分发与消费》](/python-type-information-distribution-and-consumption.html)：写下的注解怎么随包分发；静态检查器和运行时框架读到的是同一份信息吗？[^q8]
3. [《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)：什么时候用 `dataclass`、什么时候用 Pydantic，校验放在系统的哪一层？[^q9]

读完之后可以解释这三件事：写了 `x: int = "hello"` 为什么不报错，因为解释器不检查注解；`@dataclass` 读注解却不校验，因为它只把注解当字段清单；Pydantic 能校验，因为它在创建类时就按注解准备好了校验器。

### 3. 如何高效协作：并发、异步与任务协作

第三部分处理并发，分上、中、下三篇，围绕同一个推理网关：每秒 200 个请求时 p99 延迟涨到 8 秒，GPU 利用率却只有 30%。

1. [《并发、异步与任务协作（上）——线程与进程》](/python-concurrency-threads-and-processes.html)：多开线程为什么没有变快？换成多进程要付出什么代价？[^q10]
2. [《并发、异步与任务协作（中）——asyncio》](/python-concurrency-asyncio.html)：一个线程怎么同时照看几千个请求？为什么一个同步调用会让所有请求停住？[^q11]
3. [《并发、异步与任务协作（下）——把三种模型组合成推理服务》](/python-concurrency-combining-models-into-an-inference-service.html)：服务的每一段用哪种模型？请求多到处理不完时怎么稳住？p99 变高了，怎么找到是哪一段？[^q12]

Python 通常不做重计算，但吞吐、尾延迟和 GPU 利用率，很大程度上取决于它有没有正确地组织这些任务。

### 4. 如何扩展：动态机制

第四部分分上、下两篇。AI-Infra 系统要不断接入新模型、新硬件、新量化方式，写死的 `if backend == "cuda"` 很快会失控。

1. [《动态机制（上）——反射与类的创建》](/python-dynamic-mechanisms-reflection-and-class-creation.html)：框架怎样只看函数签名就知道要取哪些参数？一个类为什么刚定义完就已经登记好了？[^q13]
2. [《动态机制（下）——用动态机制搭插件系统》](/python-dynamic-mechanisms-building-a-plugin-system.html)：不改核心代码，怎么接入一个新后端？接入的代码坏了，怎么不拖垮整个服务？[^q14]

两篇的共同原则是：**启动时用动态机制做选择，把错误也暴露在启动时；请求来了，只做普通的函数调用。**

### 5. 内存去了哪里：分配、回收与增长定位

第五部分一篇：[《内存管理与优化》](/python-memory-management-and-optimization.html)。

- 对象多大、什么时候释放，哪些操作会多出一份副本？
- 内存一直涨，是还有人引用，还是分配器没有归还？[^q15]

它从一个真实的疑问开始：服务的 RSS 涨了 300 MB，`tracemalloc` 只看得到 20 MB，另外 280 MB 在哪里？

### 6. 如何确保没有问题、出了问题如何定位：测试与调试

第六部分分上、下两篇，按出事之前和出事之后来分，用同一个有缺陷的小服务：

1. [《测试与调试（上）——让测试跑到真实路径》](/python-testing-and-debugging-testing-the-real-code-path.html)：测试全绿，为什么还会出事？怎样写测试，才能跑到上线后真正运行的代码？[^q16]
2. [《测试与调试（下）——从现象走到一行代码》](/python-testing-and-debugging-from-symptom-to-a-line-of-code.html)：内存在涨、卡住了、变慢了，日志里看不出原因，怎样找到那一行代码？[^q17]

### 7. 怎么交付：工程化与生产交付

第七部分一篇：[《项目工程化与生产交付》](/python-engineering-and-production-delivery.html)。

- 代码和依赖声明都没变，装出来的环境为什么会变？
- 怎样让每一台机器、每一次构建都得到同一个服务？[^q18]

它用一个项目走完声明、锁定、检查、打包、构建镜像，中间单独讲 torch 与 CUDA：同一个版本有好几种构建，装错了 GPU 就用不了。

### 8. 系列总结与通关自测

最后一篇不讲新内容：把十八篇正文压成一张速查表并逐篇回顾，拎出贯穿全系列的几条线与常见误区，然后给一套三段式通关自测，答案各自折叠，附「读过 / 掌握 / 能教人」的判据。各篇末尾的自测检验的是一篇读懂了没有，这一篇检验的是十八篇能不能连起来用；读完正文再做。

## 贯穿全系列的实践线

多数篇用一个能运行的例子从头讲到尾。动手时可以按这条线走：

| 篇 | 例子 | 能亲眼看到什么 |
|---|---|---|
| 01–06 | 推理组件 `runner.py` | 导入、创建、调用、流式返回、抛异常，每一步执行了哪段代码 |
| 07–09 | 一个请求的类型与校验 | mypy 报出漏掉的情况；Pydantic 一次报出全部错误 |
| 10–12 | p99 为 8 秒的推理网关 | 换执行模型之后，瓶颈从哪一段移到哪一段 |
| 13–14 | 三个后端，两个有问题 | 坏插件进了降级清单，服务照常启动 |
| 15 | 缓存永远不命中的服务 | 280 MB 从 RSS 里找到，再降下去 |
| 16–17 | 重试队列没有上限的服务 | 同一个缺陷，先用测试抓住，再在运行的进程里找到 |
| 18 | `inference-service` 项目 | 同一份声明解析出不同版本；wheel 漏掉一个文件 |

Table: 各篇的例子，以及能从中看到什么

一部分例子有单独的脚本：01–06 与 10 在 [ai-learning-labs/python-for-ai-infra](https://github.com/arganzheng/ai-learning-labs/tree/main/python-for-ai-infra)，只依赖标准库，用 `python3 xxx.py` 直接运行。

## 章节目录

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
16. [测试与调试（上）——让测试跑到真实路径](/python-testing-and-debugging-testing-the-real-code-path.html)
17. [测试与调试（下）——从现象走到一行代码](/python-testing-and-debugging-from-symptom-to-a-line-of-code.html)
18. [项目工程化与生产交付](/python-engineering-and-production-delivery.html)
19. [系列总结与通关自测](/python-for-ai-infra-series-recap-and-self-test.html)


## 前置要求与说明

**前置要求**：需要具备一门静态类型语言（Java、C++、Go 等）的工程经验，以及基本的 Python 语法基础（能读懂函数、类、`list`/`dict` 的用法）。不要求熟悉 CUDA、分布式训练或任何具体推理框架的源码。

**版本基线**：运行输出和 CPython 源码以 **Python 3.12** 为准，3.13 到 3.15 有差异的地方就近说明；PyTorch 用 v2.14.0，vLLM 用 v0.35.0。新项目可以直接用 3.13 或 3.14。

**关于时效性**：语言机制相对稳定，**[《项目工程化与生产交付》](/python-engineering-and-production-delivery.html)最容易过期**，uv 的命令和 PyTorch 的 CUDA 索引都在变。使用时以官方文档为准；声明与锁定分开、先核对驱动、在干净环境里装一次，这些做法不会很快改变。

**关于 AI-Infra 系统本身**：本系列讲的是 Python 这门语言在 AI-Infra 中的用法，不是训练框架或推理系统的架构。张量计算如何执行、调度器如何组 batch、KV Cache 如何管理、多卡如何协同，这些属于系统层的话题，本系列只在需要时借用它们的源码作为语言特性的例子，不展开原理。

## 最终目标

读完并做过各篇的自测之后，应该能做到：

- 打开 vLLM 或 PyTorch 的源码，遇到描述符、元类、`ParamSpec`、`contextvars` 时知道它们在做什么。
- 看到 `ImportError` 或者注册表是空的，能说出是哪一步导入出了问题。
- 为一个推理服务的每一段选定线程、进程还是 asyncio，并说出每个上限设多少、为什么。
- 设计一个插件系统，坏掉的插件不影响其他后端。
- 面对内存上涨、卡住、变慢，知道第一条命令是什么，并找到那一行代码。
- 让一个依赖 torch 的项目，在任何一台机器上构建出同一个服务。

[《系列总结与通关自测》](/python-for-ai-infra-series-recap-and-self-test.html)里有对应的题目和掌握判据。

[^q0]: Python 承担**组织、调度、扩展、观测和交付**，是控制平面和胶水层；吃算力的部分由 CUDA、C++、通信库和推理引擎完成。要掌握的机制按七步展开：代码怎么运转、类型怎么表达和检查、任务怎么协作、系统怎么扩展、内存怎么分配和回收、怎么测试和排查、怎么交付。

[^q1]: 三种对象。编译整个模块时产生 code object；执行到 `def` 时产生函数对象；每次调用产生一个帧，存放局部变量和执行到的位置。详见[《代码如何被执行——code object、函数对象与执行帧》](/python-execution-model-code-objects-functions-and-frames.html)。

[^q2]: 属于局部、外层、全局还是内置，在编译函数时就定了，运行时按位置取。被内层函数用到的外层变量存在 cell 里，内层函数引用着 cell，所以外层函数返回后仍然能用。详见[《名称在哪里被解析——作用域与闭包》](/python-scopes-and-closures.html)。

[^q3]: 先查 `sys.modules`，没有再沿 `sys.path` 找文件，找到后执行它的顶层代码。`sys.path[0]` 由启动方式决定，所以 `python a/b.py` 能找到的模块，换成 `python -m a.b` 可能就找不到，反过来也一样。详见[《代码如何被加载——模块与导入系统》](/python-modules-and-the-import-system.html)。

[^q4]: 沿调用链一层层向上，每离开一层先执行那一层的 `finally` 和 `__exit__`。安全的做法是只捕获 `Exception`，能恢复才处理，处理不了就重新抛出，并用 `from exc` 保留根因。详见[《出错后怎么传播——异常处理与失败传播》](/python-exceptions-and-failure-propagation.html)。

[^q5]: 类由 `type` 创建，调用类时依次执行 `__new__` 和 `__init__`。读属性按固定顺序：数据描述符、实例字典、非数据描述符或类属性、`__getattr__`。`model(x)`、`for`、`[]` 这些语法查找类型上的特殊方法。详见[《对象如何工作——对象模型与协议》](/python-object-model-and-protocols.html)。

[^q6]: 装饰器在定义函数时执行一次，用返回的对象替换原函数。生成器的函数体在 `next()` 时才执行，到 `yield` 处暂停。`with` 在进入和退出时各执行一次，出现异常时退出动作也会执行。详见[《改写调用与执行过程——装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html)。

[^q7]: 先看想表达什么，再选工具：几种可能用联合与收窄，输出跟着输入变用泛型，要有哪些方法用 `Protocol` 或 `ABC`，要有哪些键用 `TypedDict`。解释器不检查，由 mypy、pyright 或 Pydantic 检查。详见[《类型系统（上）——类型表达与 typing 工具箱》](/python-type-expression-and-the-typing-toolbox.html)。

[^q8]: 靠 `.pyi` 存根和 `py.typed` 随包分发。来源是同一份注解，读到的不同：静态检查器不运行代码，看不到真实数据；运行时框架能拿到真实的值，但只检查交给它的那些。详见[《类型系统（中）——类型信息的分发与消费》](/python-type-information-distribution-and-consumption.html)。

[^q9]: 外部数据用 Pydantic，在系统边界校验一次；内部传递用 `@dataclass`，靠静态检查保证类型。配置用 `BaseSettings`，在启动时一次报出全部错误。详见[《类型系统（下）——数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)。

[^q10]: 同一时刻只有一个线程能执行 Python 字节码，所以纯 Python 计算不会变快。多进程能用上多核，代价是内存各一份、数据要序列化、上下文不会跟过去。详见[《并发、异步与任务协作（上）——线程与进程》](/python-concurrency-threads-and-processes.html)。

[^q11]: 协程等待时让出线程，由事件循环在数据到达后唤醒它。事件循环只有一个线程，同步调用不让出，其他协程就都得不到执行。详见[《并发、异步与任务协作（中）——asyncio》](/python-concurrency-asyncio.html)。

[^q12]: 收发请求和攒批用 asyncio，纯 Python 预处理用进程，推理用一个专用线程。队列、并发数、超时都设上限，满了立即返回 429。找瓶颈时先把延迟拆成几段，看哪一段在涨，再看对应资源的读数，最后看栈。详见[《并发、异步与任务协作（下）——把三种模型组合成推理服务》](/python-concurrency-combining-models-into-an-inference-service.html)。

[^q13]: 函数对象带着自己的签名，框架在启动时用 `inspect.signature` 读一次。`class` 语句分几步执行，父类的 `__init_subclass__` 或类装饰器就在其中一步完成登记。详见[《动态机制（上）——反射与类的创建》](/python-dynamic-mechanisms-reflection-and-class-creation.html)。

[^q14]: 核心按名字查表，表里存「模块:类」字符串，新后端只要登记一行。启动时逐个导入并检查，必需的坏了就拒绝启动，可选的进降级清单。详见[《动态机制（下）——用动态机制搭插件系统》](/python-dynamic-mechanisms-building-a-plugin-system.html)。

[^q15]: 该释放的没释放，就是还有人引用，去找引用它的对象；释放了 RSS 不降，是分配器留着。例子里的 280 MB 在缓存的 PyTorch 张量中：缓存的 key 带着 `request_id`，永远不会命中。详见[《内存管理与优化》](/python-memory-management-and-optimization.html)。

[^q16]: 假对象换掉了整个客户端，出问题的重试队列一行都没有执行。只替换网络、GPU 这样的最外沿，再测超时和取消，并打开分支覆盖。详见[《测试与调试（上）——让测试跑到真实路径》](/python-testing-and-debugging-testing-the-real-code-path.html)。

[^q17]: 按现象选工具：内存在涨，对比 `tracemalloc` 快照；卡住了，用 `py-spy dump` 看每个线程停在哪一行；变慢了，用 `py-spy record` 或 `cProfile` 看时间花在哪里。详见[《测试与调试（下）——从现象走到一行代码》](/python-testing-and-debugging-from-symptom-to-a-line-of-code.html)。

[^q18]: 声明里写的是范围，每次构建会重新解析，传递依赖也会变。用 `uv.lock` 固定全部版本，核对 torch 的构建和驱动，最后按锁装进镜像，每台机器运行同一个镜像。详见[《项目工程化与生产交付》](/python-engineering-and-production-delivery.html)。
