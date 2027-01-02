---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（19）：系列总结与通关自测"
subtitle: "Python for AI-Infra: Series Recap and Final Self-Test"
tags: [Python, AI-Infra]
catalog: true
date: 2026-02-01 20:00:00
updated: 2027-01-02
---

十八篇正文回答了一个问题：**在 AI-Infra 系统里，Python 不承担最重的计算，那它到底承担什么，为此需要掌握它的哪些机制**。答案是组织、调度、扩展、观测和交付：Python 是控制平面和胶水层。

本文不讲新内容，做三件事：把十八篇压成一张表并逐篇回顾，找出贯穿全系列的几条线，再给一套三段式的通关自测。各篇末尾的自测检验一篇有没有读懂，这里检验十八篇能不能连起来用。

> **读完全系列，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是「读过」还是「掌握」了？[^q2]**

## 一、总览：系列回答的问题与主线

系列的主张是：**Python 的语法很容易，Python 工程不容易。难的是知道语法背后有哪些机制、代价是什么、什么时候不该用。**

各篇之间的依赖如下。箭头表示后面要用到前面的结论，不是阅读顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 230}}}%%
%% 图：Python 系列全景：代码怎么运转 → 怎么写得健壮 → 怎么协作 → 怎么扩展 → 内存 → 怎么确认 → 怎么交付
flowchart TB
    P1["<b>01–06 语言机制与运行时</b><br/>• 执行模型<br/>• 作用域<br/>• import<br/>• 对象模型<br/>• 协议"] --> P2["<b>07–09 类型系统与数据契约</b><br/>• typing<br/>• 存根<br/>• 静态 / 动态消费"]
    P1 --> P3["<b>10–12 并发、异步与任务协作</b><br/>• GIL<br/>• 线程 / 进程 / asyncio"]
    P1 -- "import 的副作用" --> P4["<b>13–14 动态机制</b><br/>• 反射<br/>• 类创建时的钩子<br/>• 插件系统"]
    P1 --> P5["<b>15 内存管理与优化</b><br/>• 对象开销<br/>• 缓冲区<br/>• 三块内存的边界"]
    P3 & P4 & P5 --> P6["<b>16–17 测试与调试</b><br/>• 测到真实路径<br/>• 从现象找到一行代码"]
    P2 -- "注解被 Pydantic 消费" --> P7["<b>18 工程化与生产交付</b><br/>• 同一个环境<br/>• 同一个服务"]
    P3 -- "GIL 决定起几个 worker" --> P7
    P6 --> P7
```

| 篇 | 问题 | 一句话结论 | 必记 |
|---|---|---|---|
| [01 代码如何被执行](/python-execution-model-code-objects-functions-and-frames.html) | 源码变成正在运行的代码，经过哪几种对象？ | 模块整体编译成 code object；执行 `def` 得到函数对象；每次调用创建一个帧 | 编译单位是整个模块<br/>`is` 只用于 `None` 这类单例 |
| [02 作用域与闭包](/python-scopes-and-closures.html) | 写下一个名称，Python 去哪里找它？ | 属于哪个作用域在编译时就定了；闭包是函数对象加共享的 cell | 函数里任何位置赋值，它在整个函数里都是局部变量<br/>cell 在调用时才读 |
| [03 模块与导入系统](/python-modules-and-the-import-system.html) | `import` 去哪里找，找到之后做什么？ | `import` 是运行时动作：查 `sys.modules`，找文件，执行顶层代码 | `sys.path[0]` 由启动方式决定<br/>同一个文件用两个名字导入，会执行两次 |
| [04 异常处理与失败传播](/python-exceptions-and-failure-propagation.html) | 异常沿什么路径传播，怎样处理才安全？ | 沿调用链向上，每离开一帧先做清理；处理不了就重新抛出 | 业务代码只捕获 `Exception`<br/>`from exc` 保留根因 |
| [05 对象模型与协议](/python-object-model-and-protocols.html) | 属性和方法怎么被找到？ | `obj.attr` 是固定的查找顺序；语法查的是类型上的特殊方法 | 数据描述符 → 实例字典 → 非数据描述符 → `__getattr__`<br/>`super()` 是 MRO 里的下一个 |
| [06 装饰器、生成器与上下文管理器](/python-decorators-generators-and-context-managers.html) | 这三种写法各在什么时候执行？ | 装饰器在定义时执行一次；生成器是挂起的帧；`with` 保证退出动作 | `break` 不等于 `close()`<br/>`__exit__` 返回真值才抑制异常 |
| [07 类型表达与 typing 工具箱](/python-type-expression-and-the-typing-toolbox.html) | 想说清一件事，该用哪个类型工具？ | 先看想表达什么，再选工具；解释器只保存注解，不检查 | `TypeIs` 要求假分支也成立，否则用 `TypeGuard`<br/>`Protocol` 不要求继承，`ABC` 要求 |
| [08 类型信息的分发与消费](/python-type-information-distribution-and-consumption.html) | 注解怎么送到检查器和框架手里？ | 存根和 `py.typed` 负责分发；mypy 静态读，`@dataclass` 和 Pydantic 运行时读 | mypy 默认不检查没有标注的函数<br/>读注解用 `get_type_hints()` |
| [09 数据契约设计](/python-data-contract-design-dataclass-pydantic-and-settings.html) | 什么时候用 `dataclass`，什么时候用 Pydantic？ | 在系统边界用 Pydantic 校验一次，内部用 `@dataclass` 传递 | Pydantic 会转换类型，并一次报出全部错误<br/>字段改名分三次发布 |
| [10 并发（上）——线程与进程](/python-concurrency-threads-and-processes.html) | 多开线程为什么没变快？ | GIL 让纯 Python 计算轮流执行；线程适合等待，进程才能用上多核 | `queue.Queue` 默认无界<br/>`fork` 只复制调用它的线程 |
| [11 并发（中）——asyncio](/python-concurrency-asyncio.html) | 一个线程怎么照看几千个请求？ | 协程等待时让出线程；一个同步调用会停住整个事件循环 | 阻塞 I/O 放线程池，计算放进程池<br/>`CancelledError` 是 `BaseException` |
| [12 并发（下）——组合成推理服务](/python-concurrency-combining-models-into-an-inference-service.html) | 每一段用哪种模型，装不下时怎么办？ | asyncio 收发和攒批，进程做预处理，专用线程提交推理；处处设上限 | 队列长度 = 每秒处理量 × 允许排队的秒数<br/>自己加载模型的服务先用 1 个 worker |
| [13 动态机制（上）——反射与类的创建](/python-dynamic-mechanisms-reflection-and-class-creation.html) | 框架怎样读懂一个函数？ | 启动时读一次签名，生成绑定函数；类创建的每一步都有钩子 | 读 `property` 会执行代码<br/>注册先考虑类装饰器和 `__init_subclass__`，最后才是元类 |
| [14 动态机制（下）——搭插件系统](/python-dynamic-mechanisms-building-a-plugin-system.html) | 插件坏了，怎么不拖垮服务？ | 表里存「模块:类」字符串，启动时逐个检查，坏的隔离 | 必需的失败就拒绝启动，可选的进降级清单<br/>用户输入能选名字，不能拼名字 |
| [15 内存管理与优化](/python-memory-management-and-optimization.html) | 对象多大，谁让它活着，释放后去了哪里？ | 该释放没释放，去找谁还引用它；释放了 RSS 不降，是分配器留着 | 三个字段：`dict` 184 B，`slots` 56 B<br/>先看 `tracemalloc` 是否跟着 RSS 涨 |
| [16 测试与调试（上）——让测试跑到真实路径](/python-testing-and-debugging-testing-the-real-code-path.html) | 测试全绿，为什么还会出事？ | 假对象换掉了自己的代码；只替换网络、GPU 这样的最外沿 | 异步方法用 `AsyncMock`<br/>覆盖率加上 `--cov-branch` |
| [17 测试与调试（下）——从现象走到一行代码](/python-testing-and-debugging-from-symptom-to-a-line-of-code.html) | 服务出事了，从哪里查起？ | 先分清是内存在涨、卡住还是变慢，再选工具 | 没有预先准备也能用 `py-spy dump`<br/>分布式卡死时，没到场的 rank 才是原因 |
| [18 项目工程化与生产交付](/python-engineering-and-production-delivery.html) | 代码没变，装出来的环境为什么会变？ | 声明写范围，锁文件记结果；锁不随 wheel 走，服务用镜像交付 | CI 用 `--locked`，镜像里用 `--frozen`<br/>CUDA 12 要驱动 ≥ 525，CUDA 13 要 ≥ 580 |

Table: 十八篇的核心问题、结论与必记判据

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：核心问题、结论、必记、常见误解 |
| 三 | 贯穿全系列的五条线：import 是运行时动作、边界与热路径、GIL 决定部署形态、引用与生命周期、Java 对照哪里失效 |
| 四 | 常见误区表 |
| 五 | 通关自测：A 判断与计算 10 题、B 跨篇综合 5 题、C 面试题 7 题、D 掌握判据 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

### 1. 执行模型

原文：[《代码如何被执行》](/python-execution-model-code-objects-functions-and-frames.html)

**核心问题**：一段源码从文本变成正在运行的代码，中间经过哪几种对象，各在什么时候产生？

**结论**："解释器读一行、执行一行"只是近似。源码经 parser 生成 AST，再编译成 code object（字节码、常量表、名字表），编译以**整个模块**为单位，在脚本启动或第一次导入时发生；函数体是嵌套在其中的 code object。执行到 `def` 时用它创建函数对象（code + `__globals__` + 默认值 + cell），所以函数里的全局名称在**定义它的模块**里查找。每次调用创建一个帧，存放局部变量和指令位置，用 `f_back` 指向调用者——traceback 就是这条链，装饰器多出的那一行是 `wrapper` 的帧，生成器是一个挂在对象上、没有销毁的帧。赋值是让名称绑定到对象，不是把值放进盒子。

**必记**：

- 一个从未被调用的函数里有语法错误，`import` 这个模块照样报 `SyntaxError`：编译单位是整个模块。
- 第一次 `import mod` 把 code object 缓存到 `__pycache__/mod.cpython-312.pyc`；`python script.py` 不为脚本写 `.pyc`。
- 每执行一次 `def` 就是一个新的函数对象，多个函数对象可以共享同一个 code object。
- 默认值在执行 `def` 时只算一次，存在函数对象里：默认值写成 `[]`，几次调用用的是同一个列表；改用 `None`，在函数体里新建。
- `==` 比值，`is` 比身份；两个值相同的对象是不是同一个取决于实现细节，`is` 只用于 `None` 这类单例。

**常见误解**："Python 是逐行解释的"——执行之前整个模块已经编译成字节码，所以才有"没调用的函数里的语法错误让整个模块导不进来"。

### 2. 作用域与闭包

原文：[《作用域与闭包》](/python-scopes-and-closures.html)

**核心问题**：函数体里写下一个名称，Python 去哪里找它；外层函数返回后，内层函数为什么还能用它的变量？

**结论**：名称属于局部、外层函数、全局还是内置，是编译函数体时按"本函数里有没有对它的绑定"定下的，运行时只按归好的位置取值；只有全局和内置名称在运行时查字典。所以函数里任何位置对一个名称赋值，都会让它在整个函数里变成局部变量。被内层函数用到的外层变量存在 cell 对象里，内层函数通过 `__closure__` 引用它——外层帧销毁了，cell 还活着，这就是闭包。同一次外层调用里创建的多个内层函数共享同一个 cell，而且调用时才读，所以循环里的 `lambda: i` 读到的都是循环结束后的值。

**必记**：

- `x = x + 1` 而 `x` 是全局变量时报 `UnboundLocalError`：赋值让 `x` 在整个函数里都是局部变量；要改外层的用 `global` / `nonlocal`。
- `fns.append(lambda: i)` 的三个函数都返回 2；`lambda i=i: i` 返回 0、1、2——默认值在创建函数时求值，存进各自的 `__defaults__`。
- 每调用一次外层函数就新建一个 cell 和一个内层函数对象，两次得到的闭包互不影响。
- 类体不算外层函数：方法里直接写类属性名会报 `NameError`，要写 `self.x` 或 `类名.x`。

**常见误解**："找名字是运行时一层层往外找"——局部变量和 cell 的位置在编译期就定了，运行时按下标取；所以才会出现"前面读、后面赋值"就 `UnboundLocalError`。

### 3. 模块与导入系统

原文：[《模块与导入系统》](/python-modules-and-the-import-system.html)

**核心问题**：`import` 一个名字时去哪里找、找到之后做了什么；为什么换一种启动方式就 `ImportError`？

**结论**：`import` 不是声明而是运行时动作：查 `sys.modules` → `sys.meta_path` 上的 finder 给出 `ModuleSpec` → 创建模块对象并登记进 `sys.modules` → loader 执行顶层代码 → 绑定名称。查找分三层：`sys.meta_path` 的 finder、`PathFinder` 沿 `sys.path` 找到的目录 finder、`FileFinder` 按后缀选的 loader；`.so` 由 `ExtensionFileLoader` `dlopen` 并调 `PyInit_*`，所以 `torch._C` 与一个 `.py` 走的是同一条路。模块在顶层代码执行完之前就已在 `sys.modules` 里，这是循环导入报 `cannot import name` 的窗口期；顶层代码抛异常时模块会被删掉，下次重新执行。注册机制的前提是"同一进程、同一模块名只执行一次"。

**必记**：

- `sys.path[0]`：`python script.py` 是脚本所在目录、`__package__` 为 `None`；`python -m pkg.mod` 是当前目录、`__package__` 为 `pkg`。相对导入依赖 `__package__`，所以脚本方式跑会报 `attempted relative import with no known parent package`。
- 同一文件以 `__main__` 和模块名两个名字导入会执行两次：注册表里出现重复项、`isinstance` 莫名为 `False`；入口文件要薄。
- editable 安装不复制文件，只改查找路径：一行 `.pth` 把 `src/` 追加进 `sys.path`（复杂布局下 setuptools 64 起用 `MetaPathFinder`，PEP 660）；改 `.py` 不用重装，但要重启进程才生效；改 `[project.scripts]`、增减依赖要重装。
- 子进程的注册表取决于启动方式：`fork` 复制主进程的内存，运行期间注册的也在；`spawn` 从头导入，只有写在模块顶层的注册会重新发生。
- Python 3.15 的 `lazy import` 到第一次用到名称时才执行模块，只为注册而写的导入不能用它。
- flat 布局下测试通过与否取决于 `pytest` 还是 `python -m pytest`、`tests/` 下有没有 `__init__.py`，与包装得对不对无关；src 布局把这条路堵死。
- `importlib.util.find_spec(name)` 只查找不导入：返回 `None` 表示没装，返回 spec 时模块也没有进 `sys.modules`。

**常见误解**："`import` 只是声明依赖"——它执行模块顶层代码，算子注册、CUDA 初始化、日志配置都可能发生在这一步，时机由导入顺序决定。

### 4. 异常处理与失败传播

原文：[《异常处理与失败传播》](/python-exceptions-and-failure-propagation.html)

**核心问题**：异常抛出后沿什么路径传播，什么样的处理方式是安全的？

**结论**：异常发生时，解释器沿当前帧的 `f_back` 链向上找匹配的 `except`，每经过一帧记进 `__traceback__`；每离开一帧，先执行这一帧里活动的 `finally` 和 `__exit__`，`__exit__` 返回真值则传播到此为止。没人接住时，主线程打印 traceback 后以非零状态退出，子线程由 `threading.excepthook` 打印后结束。处理上有三个决定：在模块或服务的公共接口处把底层异常翻译成调用方能决策的类型；用 `from exc` 保留根因；能处理就恢复到一致状态，不能处理就重抛——日志不是处理。

**必记**：

- `except BaseException` 和裸 `except:` 会吞掉 `CancelledError`、`KeyboardInterrupt`、`SystemExit`、`GeneratorExit`；业务代码捕获 `Exception`。
- 裸 `raise` 不改 traceback，`raise exc` 多追加当前一行；`from exc` 设 `__cause__`，不写 `from` 记到 `__context__`；`from None` 只是让 traceback 不显示原异常，它还在 `__context__` 上。
- 异常每离开一帧，先执行这一帧里活动的 `finally` 和 `__exit__`，再到调用者那一帧找 `except`。

**常见误解**："记了日志就算处理了"——只记录不重抛，上层以为任务成功，Worker 带着不一致的状态继续跑。多卡训练里，某个 rank 跳过一步以后，all-reduce 相加的就不是同一步的梯度，中间不报错，直到最后没有出错的 rank 超时。

### 5. 对象模型与协议

原文：[《对象模型与协议》](/python-object-model-and-protocols.html)

**核心问题**：对象怎么被创建，属性和方法怎么被找到，语法怎么交给对象自己决定？

**结论**：类由 `type` 创建，`Runner(model)` 先调 `type.__call__`，依次 `__new__`、`__init__`。`obj.attr` 是一个固定算法（数据描述符 → 实例 `__dict__` → 非数据描述符或类属性 → `__getattr__`），方法、`classmethod`、`staticmethod`、`property` 只是描述符 `__get__` 返回值不同；`nn.Module` 靠 `__setattr__` 拦截写、`__getattr__` 兜底读把子模块藏进 `_modules`。语法交给对象自己决定靠特殊方法，而且在**类型**上查找、跳过实例字典，所以 `model(x)` 走 `nn.Module.__call__`（hooks 挂在这里），`model.forward(x)` 绕过全部 hook；`for` 先 `iter()` 再反复 `next()`。

**必记**：

- 属性读取优先级：数据描述符 → 实例 `__dict__` → 非数据描述符或类属性 → `__getattr__`；`property` 是数据描述符，所以赢过实例字典。
- 特殊方法在类型上查找，往实例上塞一个 `__call__` 不会让它变得可调用。
- 只定义 `__eq__` 会让 `__hash__` 被置为 `None`；`@dataclass(frozen=True)` 自动生成一致的两者，可变 dataclass 默认不可哈希。
- `super()` 调的是实例 MRO 中当前类之后的下一个；协作式多继承里任何一层漏掉 `super()`，之后的层全被跳过，而且不报错。Mixin 的 `__init__` 漏掉它，`nn.Module` 就没有初始化。

**常见误解**："`super()` 调的是父类"——它调的是实例 MRO 中当前类之后的下一个，`Logging.run` 里的 `super().run()` 可能调到 `Metrics.run`。

### 6. 装饰器、生成器与上下文管理器

原文：[《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html)

**核心问题**：装饰器、生成器、`with` 各在什么时候执行、改变了哪一段调用或执行过程？

**结论**：三种写法都是前五篇机制的组合。装饰器在定义时执行一次、返回替代对象：`@d` 等于 `f = d(f)`，带参数的装饰器是"返回装饰器的函数"，靠闭包记参数、靠描述符协议对方法透明。调用生成器函数只创建生成器对象，函数体在 `next()` 时才运行，到 `yield` 处帧被挂起而非销毁，资源随生成器存活。`with` 展开为 `__enter__` / `__exit__`，无论块内正常结束、`return` 还是抛异常，退出动作都执行；`@contextmanager` 把异常 `throw` 进 `yield`。最后一章用 `runner.py` 把导入、创建、调用、流式、异常五个阶段完整追踪了一遍。

**必记**：

- 装饰器在定义时执行一次；写了 `@register` 注册表却是空的，原因是定义所在的模块没被导入，或被以两个名字导入。
- 用类实现的装饰器（`__init__` 存函数、`__call__` 转发）用在方法上会报 `missing 1 required positional argument: 'self'`：它没有 `__get__`，绑定不会发生。
- `break` 只退出循环不关闭生成器，CPython 靠引用计数归零时析构 `close()`；需要确定性清理用 `finally` 里 `close()` 或 `contextlib.closing`。
- `__exit__` 返回假值时异常在退出动作之后继续向外传播，返回真值才被抑制。
- 切换状态的上下文管理器要恢复到**进入前的值**，写死默认值会在嵌套时出错；`torch.no_grad()` 只对当前线程生效，线程池里的线程要在自己执行的函数里进入。

**常见误解**："`for` 里 `break` 了，生成器的 `finally` 就会执行"——`break` 只退出循环；生成器被别处引用着就不会及时回收，文件、游标会一直开着。

### 7. 类型表达与 typing 工具箱

原文：[《类型表达与 typing 工具箱》](/python-type-expression-and-the-typing-toolbox.html)

**核心问题**：想用类型说清一件事，该用哪个工具？写下的类型由谁检查？

**结论**：类型工具要按想表达的意思选，一共四类。一个值有几种可能，用联合、`Literal` 和收窄；输出跟着输入变，用泛型和 `ParamSpec`；对象要有哪些方法、字典要有哪些键，用 `Protocol`、`ABC`、`TypedDict`；给运行时的库留信息，用 `Annotated`。解释器只保存注解，从不检查；检查由 mypy、pyright 或 Pydantic 完成。

**必记**：

- `TypeIs` 声明「返回 `False` 就一定不是这个类型」，做不到时要用 `TypeGuard`，否则检查器会在 `else` 里推错。
- `list[int]` 不能当 `list[float]` 传，因为对方可能往里写；只读的 `Sequence` 可以。
- `Protocol` 看有没有这些方法，不要求继承；`ABC` 要求继承，漏了方法在实例化时报错。
- 3.13 及之前，注解在定义时求值；3.14 起，第一次读取时才求值。FastAPI 的参数类型不能放进 `TYPE_CHECKING`，否则请求会返回 422。

**常见误解**：「`X | None` 就是 `Optional<T>`」。Java 的 `Optional<T>` 是运行时的包装对象，`X | None` 只是注解，运行时什么都不做。

### 8. 类型信息的分发与消费

原文：[《类型信息的分发与消费》](/python-type-information-distribution-and-consumption.html)

**核心问题**：写下的注解怎么随包分发；静态检查器和运行时框架读到的是同一份信息吗，各自能做什么、不能做什么？

**结论**：注解要起作用，得有人把它送到、再有人读。分发靠 `.pyi` 存根、typeshed、`types-*` 和 `py.typed`（PEP 561）。消费分两侧：静态一侧是 mypy、pyright 在开发时推断与报错，只看得到写下来的，看不到运行时的真实数据；动态一侧是 `isinstance`、`get_type_hints`、`@dataclass`、Pydantic、beartype 在运行时读注解。`@dataclass` 是最轻度的消费者——读 `__annotations__` 拿字段名与顺序，拼一段源码字符串再 `exec` 成 `__init__`，注解内容是不是合法类型它都不管；Pydantic 用元类在类创建阶段遍历注解、构建验证树，v2 把校验交给 Rust 写的 `pydantic-core`，实例化时只是执行——把工作从"每次实例化"挪到"仅一次的类创建"是 v2 比 v1 快一个数量级的原因之一。

**必记**：

- `get_type_hints()` 比裸 `__annotations__` 多做四件事：把字符串注解（`from __future__ import annotations` 后全是字符串）求值成类型对象、合并整条 MRO 的注解、默认去掉 `Annotated` 的元数据、3.10 及之前给带 `None` 默认值的参数补成 `Optional[X]`。框架都用它。
- mypy 默认不检查没标注的函数体（参数视为 `Any`），`check_untyped_defs` 或 `strict` 等配置才会收紧这部分检查——"过了 mypy"不等于"被检查过"。
- 包里没有 `py.typed`，注解写得再全，下游的 mypy 也把整个包当作 `Any`。setuptools 69.0 起默认把它打进 wheel；用别的构建工具或更老的版本，解开 wheel 看一眼。
- 注解什么时候求值：3.13 及之前在定义时，3.14 起在第一次读取时；写了 `from __future__ import annotations` 则存成字符串。
- 运行时才生成的 `__init__`，检查器看不到：自己写的类装饰器要标 `dataclass_transform`，`BaseSettings` 这类要启用 mypy 插件。
- `strict = true` 不能写在 `overrides` 里，写了会让整个项目都变严格；只收紧几个模块，用 `disallow_untyped_defs` 这类具体选项。

**常见误解**："类型注解会在运行时生效"——不会，除非有 Pydantic、beartype 这类消费者；写了注解不等于做了检查。

### 9. 数据契约设计

原文：[《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)

**核心问题**：什么时候用 `dataclass`、什么时候上 Pydantic，校验放在系统的哪一层？

**结论**：`@dataclass`、Pydantic `BaseModel`、`BaseSettings` 是同一份注解的三种消费方式，各有适用位置。核心原则：**在系统边界用 Pydantic 校验一次，内部传递不自动校验字段类型的 `@dataclass`**，靠静态检查保障内部——vLLM 也是这样分的：请求入口用 `BaseModel`，启动配置（`SchedulerConfig` 等）用 Pydantic dataclass，跨进程消息（`SamplingParams` 等）用 `msgspec.Struct`，引擎内部用普通 `@dataclass`。`BaseSettings` 让配置错误在 `Settings()` 那一瞬间暴露，把它从运行期挪到启动期。

**必记**：

- Pydantic 校验默认发生、是 `__init__` 的一部分且会转换（`"1"` → `1`）、错误一次性全部报出（`loc` 是字段路径，FastAPI 拿它生成 422）；Java 的 Bean Validation 要 `@Valid` 触发才发生。
- `BaseSettings` 优先级：显式传入 > 环境变量 > `.env` > 默认值；`Settings()` 那一瞬间失败。
- 字段改名分三次发布：读方先双读（`AliasChoices(新名, 旧名)`），写方再写新名，最后删旧名；跳过双读时，默认 `extra="ignore"` 的旧服务端把新名静默丢弃、取回默认值。
- `@dataclass(slots=True)`（3.10+）用于实例数量极大的内部对象；`frozen` 和 `slots` 互不相关，可以一起用。`frozen` 只禁止换引用，字段是列表时内容仍然能改。
- Pydantic 只在构造时校验：直接赋值、`model_copy(update=…)`、`model_construct` 默认都不校验；赋值也要校验就设 `validate_assignment=True`。
- `.env` 里有模型没声明的键，`BaseSettings` 默认报错；而 `BaseModel` 默认忽略多余的键，拼错的键会静默取默认值，自己控制的配置要设 `extra="forbid"`。

**常见误解**："`@dataclass` 就是 Lombok"——Lombok 在编译期改 AST，`@dataclass` 在运行时 `exec` 字符串生成方法，而且不校验字段类型。

### 10. 并发、异步与任务协作（上）——线程与进程

原文：[《并发、异步与任务协作（上）》](/python-concurrency-threads-and-processes.html)

**核心问题**：多开线程为什么没有变快？换成多进程要付出什么代价？

**结论**：执行 Python 字节码必须拿着 GIL，同一时刻只有一个线程拿得到，所以多线程对纯 Python 计算没有加速，对等待型任务有效（等待时释放 GIL）；NumPy、PyTorch 的许多原生计算也会释放 GIL。线程之间用有界队列和锁配合，运行中的线程不能取消。进程各有自己的解释器和 GIL，纯 Python 计算能用上多核，代价是内存各一份、参数和结果要序列化、一个 worker 异常退出整个 `ProcessPoolExecutor` 报废（`BrokenProcessPool`）、`ContextVar` 等上下文不会跟过去。

**必记**：

- 线程池默认 `min(32, CPU 核数 + 4)` 个线程，进程池默认等于核数。两者都不看容器的 CPU 配额，容器里要自己设。
- `future.result(timeout=…)` 超时只是不再等，线程继续跑；`Future.cancel()` 只对还没开始的任务有效。
- GIL 不保护业务代码：读和写之间隔着一次函数调用，两个线程交错就会丢更新，要用 `Lock`。
- `fork` 只复制调用它的那个线程，别的线程当时拿着的锁在子进程里永远不会释放；`spawn` 重新导入主模块，所以要写 `if __name__ == "__main__":`；3.14 起 Linux 默认 `forkserver`。
- 大数组走 `shared_memory`，只传名字和形状；谁 `create` 谁 `unlink`。容器 `/dev/shm` 默认 64 MB，不够就 `Bus error`。
- `DataLoader` 由主进程限量派任务，每个 worker 手里最多 `prefetch_factor` 个 batch。

**常见误解**：把 Java 的 `ExecutorService` 加 CPU 计算翻译成 `ThreadPoolExecutor`——纯 Python 计算用 16 个线程并不比 1 个线程快，要换 `ProcessPoolExecutor`。

### 11. 并发、异步与任务协作（中）——asyncio

原文：[《并发、异步与任务协作（中）》](/python-concurrency-asyncio.html)

**核心问题**：一个线程怎么同时照看几千个请求？为什么协程里一个同步调用会让所有请求停住？

**结论**：协程等到一个未完成的 `Future` 时暂停，把「唤醒我」登记到它的等待名单上，之后不占线程；数据到达或定时器到点时，事件循环完成这个 `Future`，下一轮从原处继续。循环只有一个线程，一轮里的回调逐个执行、不能打断，所以同步的 `requests.get()` 会占住整个循环。Java 21 的虚拟线程由 JDK 在阻塞点自动让出，Python 协程只在 `await` 处才可能让出，同样的写法结果相反。

**必记**：

- 一个接一个 `await` 是串行；要同时跑，得先用 `create_task` 或 `TaskGroup` 交给循环。
- 阻塞 I/O 用 `asyncio.to_thread()`，CPU 计算用 `run_in_executor` 加进程池。
- `TaskGroup`（3.11 起）：一个失败就取消其余，等它们清理完，以 `ExceptionGroup` 抛出（`except*`）；`gather` 默认立刻抛第一个异常，其余继续跑。
- `asyncio.timeout()` 到点取消当前 Task，在边界处换成 `TimeoutError`；取消停不下已经在线程、进程或 GPU 上跑的工作。
- `CancelledError` 自 3.8 起是 `BaseException`，清理后要重新抛出；`cancel()` 之后要 `await`，否则清理代码没机会执行。
- `asyncio.Queue` 默认无界，也没有 `timeout=` 参数；`asyncio.Lock` 不可重入；`asyncio.Semaphore` 按先来后到，Java 的默认不公平。

**常见误解**：「改成 `async` 就更快」——异步省下的是等待时占用的线程，不缩短网络延迟和模型执行时间；把 CPU 计算写进 `async def` 只会占住事件循环。

### 12. 并发、异步与任务协作（下）——把三种模型组合成推理服务

原文：[《并发、异步与任务协作（下）》](/python-concurrency-combining-models-into-an-inference-service.html)

**核心问题**：服务的每一段用哪种模型，中间怎么连？请求多到处理不完时怎么稳住？p99 变高了，怎么找到是哪一段的问题？

**结论**：asyncio 收发请求、攒批、流式返回，进程池做纯 Python 预处理，只有同步接口的库放线程池，GPU 推理由一个专用线程提交并等待；各段用有界队列和 `Future` 连接。过载时靠上限：队列、并发数、超时都要设，满了立即返回 429。自己加载模型的服务先用 1 个 worker，靠攒批提高吞吐。

**必记**：

- 攒批有两个参数：最多几个、最多等多久。请求少时等待变成延迟，请求多时很快就满。
- 队列长度 = 每秒处理量 × 允许排队的秒数。每秒处理 200 个、最多排 0.5 秒，就是 100。
- 超时能让调用方不再等，停不下已经提交的 GPU 计算；客户端断开时要通知引擎 `abort`。
- `/healthz` 只答进程是否活着，`/readyz` 答能不能接流量；停机顺序是停接新请求 → 等在途请求 → 取消并等待后台任务 → 释放资源。
- 定位瓶颈三步：拆延迟（所有段一起涨，指向事件循环被占住）→ 看资源（py-spy 的 GIL% 接近 100% 是纯 Python 瓶颈；`utilization.gpu` 是有 kernel 在跑的时间比例）→ 看栈确认。
- FastAPI 的 `async def` 端点在事件循环上跑，普通 `def` 端点进线程池（默认 40 个线程）。`non_blocking=True` 只在源张量位于 pinned memory 时才真正异步。

**常见误解**：「GPU 利用率低就是请求不够」——请求在排队而 GPU 空着，多半是前面的 CPU 预处理供不上。

### 13. 动态机制（上）——反射与类的创建

原文：[《动态机制（上）》](/python-dynamic-mechanisms-reflection-and-class-creation.html)

**核心问题**：框架怎样只看函数签名就知道要取哪些参数？一个类为什么刚定义完就已经登记好了？

**结论**：函数对象带着自己的签名，`inspect.signature` 能读出参数名、可以怎么传、注解和默认值。框架在启动时读一次，生成绑定函数存进路由表，请求来了只查表。`class` 是一条分步执行的语句：准备命名空间 → 执行类体 → 创建类对象 → 描述符的 `__set_name__` → 父类的 `__init_subclass__` → 类装饰器。登记子类就发生在其中某一步；元类能管到类创建之前，也能改变类本身的行为。

**必记**：

- 遍历 `dir(obj)` 再逐个 `getattr`，会执行 `property` 的函数体。只看结构用 `inspect.getattr_static`。
- 注册写法从轻到重：显式函数 → 类装饰器 → `__init_subclass__` → 元类。只有要让类本身支持 `in`、遍历这类操作，才需要元类；两个没有继承关系的元类放在一起会报 `metaclass conflict`。
- 绑定请求参数时先看 `kind`，否则 `**kwargs` 会被当成必填参数；不认识的字段要报错，不能悄悄忽略。
- `functools.wraps` 保住函数名、文档和签名，但 traceback 里仍然显示 `wrapper`。
- 用普通函数写的计时装饰器套在 `async def` 上，只量到创建协程对象的时间。

**常见误解**：「反射很慢，所以不能用」——放在启动时没有关系。要避免的是每个请求都重新分析签名，更要避免顺带把后端实例又创建一遍。

### 14. 动态机制（下）——用动态机制搭插件系统

原文：[《动态机制（下）》](/python-dynamic-mechanisms-building-a-plugin-system.html)

**核心问题**：不改核心代码，怎么接入一个新后端？接入的代码坏了，怎么不拖垮整个服务？

**结论**：核心是一张从名字到实现的表。表里存「模块:类」字符串，用到时才导入，缺一个依赖就不会让所有后端都起不来。内置实现写在名单里，外部的包在自己的 `pyproject.toml` 里登记入口点。启动时逐个导入并检查契约，通过的放进可用的表，请求只能从里面选。vLLM 的骨架相同，取舍不同：重名时覆盖并留日志，用 `VLLM_PLUGINS` 限定加载哪些插件。

**必记**：

- `entry_points(group=…)` 只读安装时写下的文本，`load()` 才会执行插件的代码。
- 启动检查三件事：`api_version`、方法是否存在且为异步、参数能不能对上。它只能查形状，查不出结果对不对。流式方法是异步生成器，要用 `inspect.isasyncgenfunction` 检查。
- 必需的插件失败，用 `raise … from exc` 拒绝启动；可选的记进降级清单，并从日志、查询接口和指标里都能看到。
- 核心版本、插件版本、约定的版本（`api_version`）要分开，只有最后一个决定能不能一起用。
- 进程内换实例：先启动新的，再切换，等旧实例上的请求处理完才释放。
- 用户输入可以从表里选一个名字，不能用来拼模块名或属性名。环境里任何一个包都能登记入口点，生产环境要有允许名单。

**常见误解**：「`importlib.reload()` 就是热更新」——它创建一个新类，注册表和已有实例仍指向旧类，显存和后台线程也不会处理。

### 15. 内存管理与优化

原文：[《内存管理与优化》](/python-memory-management-and-optimization.html)

**核心问题**：对象多大、什么时候释放？内存一直涨，是还有人引用，还是分配器没有归还？

**结论**：引用计数归零，对象立即释放；互相引用的一组由循环 GC 回收。内存一直涨时，有两种情况。**该释放的没释放**，是还有人引用着，例如没有上限的缓存、没有结束的 Task、保存下来的异常，要去找谁拿着它。**释放了 RSS 却不降**，是分配器留着空闲的内存，要去降低峰值或者调整分配器。

篇中的例子：RSS 涨了 304 MiB，`tracemalloc` 只看到 20 MiB。差的 284 MiB 是缓存里 PyTorch 张量的数据，它在 Python 的分配器之外；缓存的 key 里带着 `request_id`，所以永远不会命中。

**必记**：

- 同样三个字段：`dict` 184 字节，普通类的实例 88 字节，带 `slots` 的 56 字节。
- 一百万个浮点数，列表约 32 MB，NumPy 数组 4 MB（`float32`）。
- pymalloc 管 512 字节以内的对象，arena 1 MiB，pool 16 KiB。一个 arena 里只要还有一个对象，就不能归还。
- `memory_reserved` 大于 `memory_allocated` 是正常的，差值是缓存分配器留着的显存。
- CPython 3.12 的 GC 阈值是 `(700, 10, 10)`，按对象个数触发，不按字节数。

**常见误解**：「`gc.collect()` 之后 RSS 没降，所以有泄漏」。对象可能已经释放了，只是 arena 里还剩别的对象，内存还不能还给操作系统。

### 16. 测试与调试（上）——让测试跑到真实路径

原文：[《测试与调试（上）》](/python-testing-and-debugging-testing-the-real-code-path.html)

**核心问题**：测试全绿，为什么还会出事？怎样写测试，才能跑到上线后真正运行的代码？

**结论**：篇中的事故是重试队列没有上限。测试里有「后端超时」这一项，但它替换了整个 `Client`，重试队列的代码一行都没有执行。只替换网络层再测一次，就得到 `assert 100 <= 8`。所以假对象要放在自己代码的最外沿：网络、GPU、时钟。

**必记**：

- `patch` 要改被测代码查找的那个名字：`from loader import load` 之后，要改的是 `service.load`。
- 异步方法用 `AsyncMock` 替换，并用 `spec` 约束，免得测试调用了真接口里没有的方法。
- 测超时，除了看异常，还要看下游是不是真的停了；测取消，要看并发名额有没有还回去。
- 行覆盖 100% 仍会漏掉 `if` 不成立的那条路，要加 `--cov-branch`。

**常见误解**：「覆盖率高，说明测试质量高」。覆盖率只说明代码执行过，不说明结果被检查过。

### 17. 测试与调试（下）——从现象走到一行代码

原文：[《测试与调试（下）》](/python-testing-and-debugging-from-symptom-to-a-line-of-code.html)

**核心问题**：服务在线上出了问题，日志里看不出原因，怎样找到那一行代码？

**结论**：日志要在出事之前就写好，并带上请求编号。能在本地复现，就停下来看变量；不能复现，就按现象选工具：内存在涨看 `tracemalloc`，卡住了看每个线程的栈，变慢了看时间花在哪里。找到之后，先写一个能复现它的测试，再修。

**必记**：

- `py-spy dump --pid` 从进程外读栈，不用提前准备，也不用重启，但要有权限；`faulthandler` 必须提前写在代码里。
- 训练卡死时，多数 rank 都停在同一个集合通信上，它们在等。**没有出现在那里的 rank 才是原因**。
- 线程栈里看不到停在 `await` 上的 Task，Python 3.14 可以用 `python -m asyncio pstree`。
- `cProfile` 里，`tottime` 是函数自己用的时间，`cumtime` 包含它调用的函数。
- 日志有两道级别关卡：先过 logger，再过 Handler。库只创建 logger，输出方式由应用配置。

**常见误解**：「Python 层某个函数占了 60% 的时间，就优化它」。先看 GPU 是不是在等它。GPU 如果一直满着，优化这个函数不会让服务更快。

### 18. 项目工程化与生产交付

原文：[《项目工程化与生产交付》](/python-engineering-and-production-delivery.html)

**核心问题**：代码和依赖声明都没变，装出来的环境为什么会变？怎样让每一台机器得到同一个服务？

**结论**：声明里写的是范围，每次构建都会重新解析。同一行 `fastapi>=0.115`，先后解析出 Pydantic 2.10.5 和 2.14.4；只写死 FastAPI 也拦不住传递依赖。`uv.lock` 记下全部版本和哈希，但它不随 wheel 走，所以服务用镜像交付。torch 还要多核对一层：同一个版本有几种构建，各自要求不同的最低驱动。

**必记**：

- `uv sync --locked` 遇到过期的锁就报错，用在 CI；`--frozen` 不检查，会照旧锁安装，用在 CI 之后的镜像构建。
- 装 torch 不要用 `--extra-index-url`：pip 会在两个索引里选版本最高的。用 uv 的 `explicit` 索引只管 torch。
- CUDA 12.x 要求驱动不低于 525，13.x 不低于 580。驱动在宿主机上，`.venv` 和镜像都隔离不了它。
- editable 安装读的是源码目录，看不出 wheel 漏了文件。CI 里要构建 wheel，装进新环境导入一次。
- Dockerfile 先装依赖，再拷代码。Linux 上的依赖解压后约 6.6 GB，99% 是 torch、CUDA 库和 triton。

**常见误解**：「`nvidia-smi` 显示的 CUDA Version 是已经安装的版本」。它是这个驱动支持的最高版本。

## 三、贯穿全系列的几条线

### 1. import 是运行时动作

[《模块与导入系统》](/python-modules-and-the-import-system.html)说明，`import` 会执行模块的顶层代码。后面几篇里的四个现象都来自这一条：

| 现象 | 原因 | 哪一篇 |
|---|---|---|
| 写了注册装饰器，查表却找不到后端 | 定义它的模块没有被导入，装饰器没有执行 | [《动态机制（下）》](/python-dynamic-mechanisms-building-a-plugin-system.html) |
| 多进程脚本要写 `if __name__ == "__main__":` | `spawn` 会在子进程里重新导入主模块 | [《并发、异步与任务协作（上）》](/python-concurrency-threads-and-processes.html) |
| `patch("loader.load")` 没有效果 | `from loader import load` 已经在 `service` 里另建了一个名字 | [《测试与调试（上）》](/python-testing-and-debugging-testing-the-real-code-path.html) |
| 开发机正常，装 wheel 后找不到文件 | editable 安装时读的是源码目录 | [《项目工程化与生产交付》](/python-engineering-and-production-delivery.html) |

Table: 由「import 是运行时动作」引出的四个现象

### 2. 边界校验一次，内部避免重复校验，启动时失败

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个推理服务从 CI 到处理请求，各篇各自守的那道边界
flowchart TB
    CI["<b>CI 门禁（18）</b><br/>• ruff<br/>• mypy<br/>• pytest<br/>• uv sync --locked<br/>• 装一次 wheel"] -- "通过才产出镜像" --> BOOT
    BOOT["<b>启动（09、13、14）</b><br/>• Settings() 校验配置<br/>• 导入插件<br/>• 校验契约<br/>• 读签名，生成绑定函数"] -- "readiness 通过才接流量" --> IN
    IN["<b>请求入口（09）</b><br/>Pydantic 校验一次"] -- "转换成内部对象" --> HOT
    HOT["<b>热路径（13、15）</b><br/>• dataclass、已绑定的方法<br/>• 不反射<br/>• 不反复转换数据表示"]
    BOOT -. "配置 / 插件错误：拒绝启动" .-> FAIL["尽早失败"]
    IN -. "非法输入：422" .-> FAIL
```

- **CI**：类型错误、过期的锁、漏了文件的 wheel，在产出镜像之前就要拦住（[《项目工程化与生产交付》](/python-engineering-and-production-delivery.html)）。
- **启动**：`Settings()` 一次报出全部配置错误；插件逐个导入并检查，必需的坏了就拒绝启动（[《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)、[《动态机制（下）》](/python-dynamic-mechanisms-building-a-plugin-system.html)）。
- **请求入口**：外部数据用 Pydantic 校验一次，进门后用 `@dataclass` 传递。
- **热路径**：只调用已经准备好的函数，不再读签名，也不反复在列表和张量之间转换（[《动态机制（上）》](/python-dynamic-mechanisms-reflection-and-class-creation.html)、[《内存管理与优化》](/python-memory-management-and-optimization.html)）。

**越早发现的错误，影响的请求越少。**

### 3. GIL 与执行模型决定部署形态

GIL 限制了纯 Python 计算，由此一步步推出一张 GPU 该起几个进程：

1. 同一时刻只有一个线程执行字节码，纯 Python 计算要用多进程（[《并发、异步与任务协作（上）》](/python-concurrency-threads-and-processes.html)）。
2. 每个进程有自己的模块表和内存。靠 `fork` 共享的内存也会逐渐变成各自一份，因为读对象要改引用计数，页面会被复制。
3. 应用在启动时加载模型，4 个 worker 就有 4 份权重，14 GB 的模型要占 56 GB 显存。
4. 所以本地推理常见的起点是一张 GPU 一个模型进程，靠攒批提高吞吐，再按引擎的并行方式调整（[《并发、异步与任务协作（下）》](/python-concurrency-combining-models-into-an-inference-service.html)）。

释放 GIL 的原生计算不受第 1 条限制，free-threaded 构建也是另一回事。

### 4. 引用与生命周期

一个请求处理完了，它的数据为什么还在内存里？因为还有别的对象引用着它：

| 谁还引用着 | 怎么解除 | 哪一篇 |
|---|---|---|
| 闭包的 cell | 不让长期存在的回调捕获大对象 | [《作用域与闭包》](/python-scopes-and-closures.html) |
| 没有走完的生成器 | `contextlib.closing`，或者在 `finally` 里 `close()` | [《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html) |
| 没有结束的 Task、没有上限的队列 | 取消并 `await` 它；给队列设 `maxsize` | [《并发、异步与任务协作（中）》](/python-concurrency-asyncio.html) |
| 没有上限的重试列表 | 设上限，满了就丢弃或者拒绝 | [《测试与调试（上）》](/python-testing-and-debugging-testing-the-real-code-path.html) |
| 缓存，key 里带着 `request_id` | 去掉每次都变的部分，按字节限额 | [《内存管理与优化》](/python-memory-management-and-optimization.html) |
| 保存下来的异常对象 | 只保存错误摘要，不保存异常本身 | [《内存管理与优化》](/python-memory-management-and-optimization.html) |

Table: 请求结束后，谁还可能引用着它的数据

找到它的方法在[《测试与调试（下）》](/python-testing-and-debugging-from-symptom-to-a-line-of-code.html)：从 RSS 和 `tracemalloc` 的对比，到分配它的那一行，再到引用它的对象。

### 5. 以 Java 为参照系，并标出对照失效的地方

同一个词在两边的含义不同，照 Java 的经验去写，就会在这些地方出错：

| Java | Python | 差在哪里 |
|---|---|---|
| `import` 是编译期声明 | `import` | 会执行代码 |
| `super` 指向直接父类 | `super()` | 是 MRO 里的下一个，可能是兄弟类 |
| Lombok 在编译期生成代码 | `@dataclass` | 在运行时生成，不检查字段类型 |
| `Optional<T>` 是对象 | <code>X &#124; None</code> | 只是注解 |
| 线程池能加速计算 | `ThreadPoolExecutor` | 纯 Python 计算不会变快 |
| 虚拟线程里可以写阻塞调用 | 协程 | 阻塞调用会停住整个事件循环 |
| `InterruptedException` 是 `Exception` | `CancelledError` | 是 `BaseException` |
| 编译不过就无法交付 | mypy、Ruff | 不放进 CI，就没有检查 |

Table: 照 Java 经验会写错的地方

以注册为例，把「import 是运行时动作」和「GIL」两条线画在一起，它们在 `__main__` 保护处会合：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：Python 系列的两条主线：import 是运行时动作，GIL 引出多进程，两条线在 __main__ 保护处会合
flowchart TB
    A["import 是运行时动作（03）"] --> B["顶层代码的副作用：注册、CUDA 初始化（03）"]
    B --> C["注册表是空的，先查模块有没有导入（13）"]
    C --> D["发现机制：显式列出、包扫描、入口点（14）"]
    A --> H["spawn 重新导入主模块，需要 __main__ 保护（10）"]
    E["GIL：同一时刻一个线程执行字节码（10）"] --> F["纯 Python 计算常用多进程（10）"]
    F --> H
    F --> G["每个进程各有一份 sys.modules 和模型（10、15）"]
    G --> I["常见起点：一张 GPU 一个模型进程（12）"]
```

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| `import` 只是声明依赖 | 它执行模块顶层代码，注册、CUDA 初始化都在这一步发生 | `import` 是运行时动作，副作用时机由导入顺序决定；顶层只做声明式的事 | [《模块与导入系统》](/python-modules-and-the-import-system.html) |
| `model.forward(x)` 与 `model(x)` 一样 | 调用语法查类型上的 `__call__`，hooks 挂在 `nn.Module.__call__` 里 | 直接调 `forward` 会绕过注册在 Module 上的 hooks | [《对象模型与协议》](/python-object-model-and-protocols.html) |
| `super()` 调父类 | 它调的是实例 MRO 中当前类之后的下一个 | 协作式多继承每一层都要调 `super()`，漏一层之后全被跳过 | [《对象模型与协议》](/python-object-model-and-protocols.html) |
| 类型注解在运行时生效 | 解释器保存注解信息（3.14 默认延迟求值），不按注解检查值 | 只有 Pydantic、beartype 这类消费者主动读取时才生效 | [《类型表达与 typing 工具箱》](/python-type-expression-and-the-typing-toolbox.html) |
| `@dataclass` 会按注解校验 | 它按字段声明生成方法，不按字段类型校验值；`ClassVar`、`InitVar` 等有特殊处理 | `User(id="abc")` 静默通过；要校验用 Pydantic 或 `__post_init__` | [《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html) |
| 过了 mypy 就是被检查过了 | 默认不检查没标注的函数体 | `check_untyped_defs` 或 `strict` 等配置才会收紧这部分检查 | [《类型信息的分发与消费》](/python-type-information-distribution-and-consumption.html) |
| 多线程能加速 CPU 计算 | 默认（带 GIL）的 CPython 构建里，同一时刻只有一个线程执行字节码；3.13 起的 free-threaded 构建是另一回事 | 线程只对阻塞 I/O 与释放了 GIL 的 C 扩展有效，纯 Python CPU 用进程 | [《并发、异步与任务协作（上）》](/python-concurrency-threads-and-processes.html) |
| 在协程里调 `requests.get()` 没问题 | Python 不会替你把阻塞变非阻塞，事件循环整个停摆 | 用异步客户端或 `asyncio.to_thread()`；虚拟线程里这样写才是对的 | [《并发、异步与任务协作（中）》](/python-concurrency-asyncio.html) |
| `Future.cancel()` 能停掉运行中的线程 | 只对未开始的任务有效，运行中的线程无法取消 | 线程不能取消、进程只能 kill、协程在下一个 `await` 点协作式取消 | [《并发、异步与任务协作（上）》](/python-concurrency-threads-and-processes.html)、[《并发、异步与任务协作（中）》](/python-concurrency-asyncio.html) |
| 子类自动注册应该用元类 | 一个类只能有一个元类，会和插件作者自己的元类冲突 | `__init_subclass__` 或类装饰器通常就够；元类只在要控制类本身的行为时用 | [《动态机制（上）》](/python-dynamic-mechanisms-reflection-and-class-creation.html) |
| 插件系统一上来就用入口点 | 代码在别的仓库里，出错最难定位，任何已安装的包都能登记 | 内置的显式列出，多到难维护再包扫描，要让别人扩展才用入口点，并配允许名单 | [《动态机制（下）》](/python-dynamic-mechanisms-building-a-plugin-system.html) |
| RSS 不降就是泄漏 | pymalloc 的 arena 只在全部 pool 释放后才归还 OS | 先分三类：仍被引用、分配器保留、原生或设备持有 | [《内存管理与优化》](/python-memory-management-and-optimization.html) |
| 用 `__del__` 释放 GPU 句柄 | 调用时机不可控、可能在解释器关闭时才调、对象可能复活 | 用 `with` 或 `weakref.finalize` | [《内存管理与优化》](/python-memory-management-and-optimization.html) |
| 在库里 `logging.basicConfig()` | 它配置 root logger，篡改了应用的全局配置 | 库只 `getLogger(__name__)`，最多加 `NullHandler`；应用在入口配一次 | [《测试与调试（下）》](/python-testing-and-debugging-from-symptom-to-a-line-of-code.html) |
| 测试通过就说明这段代码没问题 | 假对象可能把要测的代码整个换掉了 | 只替换网络、GPU 这样的最外沿 | [《测试与调试（上）》](/python-testing-and-debugging-testing-the-real-code-path.html) |
| 开发机上能导入，wheel 就是完整的 | editable 安装读的是源码目录 | 在干净环境里安装 wheel 并导入一次 | [《项目工程化与生产交付》](/python-engineering-and-production-delivery.html) |
| `requirements.txt` 全写 `==` 就可复现 | 传递依赖仍浮动，且没有 hash 校验 | 锁文件带 hash，CI 用 `uv sync --locked`（`--frozen` 不做一致性检查） | [《项目工程化与生产交付》](/python-engineering-and-production-delivery.html) |
| 装 torch 用 `--extra-index-url` | pip 在多个索引里选版本最高的，可能装到 PyPI 的默认变体 | 用 `--index-url`，或 uv 的 `explicit = true` 按包指定索引 | [《项目工程化与生产交付》](/python-engineering-and-production-delivery.html) |
| GPU 服务多开几个 worker 提吞吐 | 每个 worker 各自加载一份模型进显存 | 每 GPU 一个模型进程可作起点，再按引擎并行方式与显存预算调整 | [《并发、异步与任务协作（下）》](/python-concurrency-combining-models-into-an-inference-service.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（10 题）

1. 项目是 src 布局，`src/myproject/cli.py` 里有一行 `from .core import register`。在仓库根目录分别执行 `python src/myproject/cli.py` 与 `python -m myproject.cli`（包已 editable 安装），各自的 `sys.path[0]`、`__package__` 是什么，相对导入能否成功？

   <details markdown="1"><summary>答案</summary>

   前者：`sys.path[0]` 是脚本所在目录 `src/myproject`，`__package__` 为 `None`，报 `attempted relative import with no known parent package`；后者：`sys.path[0]` 是当前工作目录，`__package__` 为 `myproject`，相对导入成功——`-m` 先把 `myproject.cli` 当模块找到再当 `__main__` 执行。

   </details>

2. 类 `D` 上有 `@property def value`，且 `d.__dict__["value"] = "x"`；类 `R` 上有普通方法 `run`，且 `r.__dict__["run"] = lambda: "y"`。`d.value` 与 `r.run()` 各返回什么？

   <details markdown="1"><summary>答案</summary>

   `d.value` 返回 property 的结果——`property` 有 `__set__`，是数据描述符，优先于实例字典；`r.run()` 返回 `"y"`——函数只有 `__get__`，是非数据描述符，输给实例字典。这正是 monkey patch 单个对象方法能成立、而 `property` 不能被实例字典绕过的原因。

   </details>

3. `Base.run` 返回 `["base"]`，`Logging.run` 与 `Metrics.run` 都是 `result = super().run(); result.append(名字); return result`。`class Run(Metrics, Logging, Base)` 的 `Run().run()` 返回什么？若 `Logging.run` 漏写 `super().run()` 呢？

   <details markdown="1"><summary>答案</summary>

   MRO 是 `Run → Metrics → Logging → Base → object`，返回 `["base", "logging", "metrics"]`（与[《对象模型与协议》](/python-object-model-and-protocols.html)里 `Run(Logging, Metrics, Base)` 得到的 `["base", "metrics", "logging"]` 相反）。漏写后 `Logging` 之后的 `Base` 被跳过，`Logging.run` 里 `result` 未定义直接报错——链在它那里断了。

   </details>

4. 一个类只定义了 `__eq__`；一个可变的 `@dataclass`；一个 `@dataclass(frozen=True)`。三者能否作为 `dict` 的键？

   <details markdown="1"><summary>答案</summary>

   不能 / 不能 / 能。只定义 `__eq__` 会让 `__hash__` 被置为 `None`（相等的对象必须有相同哈希，Python 用这个防止违约）；可变 dataclass 默认同样不可哈希；`frozen=True` 自动生成一致的 `__eq__` 与 `__hash__`。

   </details>

5. 一台 8 核机器上 `ThreadPoolExecutor()` 与 `ProcessPoolExecutor()` 各默认几个 worker？若为了并发 I/O 开 2000 个线程，虚拟内存栈大约要多少？

   <details markdown="1"><summary>答案</summary>

   线程池 $$\min(32, 8 + 4) = 12$$；进程池 8（3.13 起取 `os.process_cpu_count()`，不看容器的 CPU 配额）。2000 个 OS 线程按每个约 8 MB 栈是约 16 GB 虚拟内存——大规模并发 I/O 应该用 asyncio，一个协程只有几 KB。

   </details>

6. `Dataset.__init__` 里加载了一个 2 GB 的字典，`DataLoader(num_workers=8)` 在 Linux 上用 `fork` 启动。物理内存大约多出多少？为什么 copy-on-write 没帮上忙？容器里还可能撞上哪个默认值？

   <details markdown="1"><summary>答案</summary>

   约 8 × 2 GB = 16 GB：Python 读对象也要改引用计数，"只读"的页照样被复制，COW 失效。容器 `/dev/shm` 默认只有 64 MB，worker 通过共享内存回传 Tensor 时不够就 `Bus error`，要 `--shm-size` 或调小 `num_workers`。

   </details>

7. 协程里写了 `try: await work() except Exception: log`，外层 `async with asyncio.timeout(2.0)` 超时了。取消信号会被吞掉吗？换成 `except BaseException` 呢？Java 的 `orTimeout(2, SECONDS)` 会停掉上游计算吗？

   <details markdown="1"><summary>答案</summary>

   不会——`CancelledError` 自 3.8 起是 `BaseException`，`except Exception` 抓不到它；换成 `except BaseException` 就会吞掉，任务永远停不下来。`asyncio.timeout()` 是取消作用域，上游真的停；Java 的 `orTimeout()` / `get(timeout)` 只让下游不再等，上游继续跑，要显式 `cancel(true)` 或 `StructuredTaskScope`。

   </details>

8. 给一个 `async def infer` 套上用普通 `def` 写的计时装饰器，`infer` 内部要等 200 ms，装饰器报出的大约是多少？换成启动时调 `inspect.signature`、每个请求只查表，省掉的又是什么？

   <details markdown="1"><summary>答案</summary>

   接近 0：普通函数里调用 `infer()` 只创建了协程对象，函数体要等外面 `await` 时才执行。`wrapper` 也要写成 `async def`，在里面 `await`。省掉的是每个请求重新构造一批参数对象，而签名在运行期间不会变，结果每次都一样。

   </details>

9. 在 CPython 3.12 上，`gc.get_threshold()` 为 `(700, 10, 10)`。能否用 700 × 10 × 10 断言 Gen 2 必定回收？一个经对象分配器申请的 100 字节内存块由谁分配？一个 arena 里有多少个 pool？

   <details markdown="1"><summary>答案</summary>

   不能。自动收集按跟踪对象的净分配计数和代际收集计数触发，还会受长寿对象比例等条件影响；显式 `gc.collect()` 也能主动触发，因此这三个阈值不是固定周期的乘法公式。默认启用 pymalloc 时，100 字节 ≤ 512 字节，由它处理；3.10+ 64 位平台 1 MiB ÷ 16 KiB = 64 个 pool（实际可用数量还需考虑 arena 对齐与管理开销）。GC 按分配计数触发，不按内存大小。这些都是 CPython 实现细节，3.13 起阈值和分代方式变了，见《内存管理与优化》。

   </details>

10. 一张 80 GB 的 GPU、一个 20 GB 的模型，`uvicorn --workers 4` 会怎样？正确的做法是什么？另外，十个服务各自构建镜像，装的是同一个版本的 torch，节点上会不会只存一份？

    <details markdown="1"><summary>答案</summary>

    - **显存**：4 × 20 GB = 80 GB，再加上每个进程的 CUDA context，放不下。先用 1 个 worker，靠攒批提高吞吐；要扩容就多起容器，各用一张 GPU。
    - **镜像**：通常不会只存一份。节点按层的内容去重，分别构建的层里文件时间等信息不同，摘要就不同，十个服务要存十份。让它们用同一个已经装好 torch 的基础镜像，这一层才只有一份。

    </details>

### B. 跨篇综合（5 题）

1. 后端模块 `backends/trt.py` 顶层写了 `@register("tensorrt")`，服务启动后 `registry.create("tensorrt")` 抛 `KeyError`。给出三个层面的排查与修法。

   <details markdown="1"><summary>答案</summary>

   - **有没有导入**：装饰器在定义时执行，没有模块导入过 `backends.trt`，它就不会注册（《模块与导入系统》）。
   - **导入的是不是同一份**：同一个文件用两个名字导入，会注册到另一份模块里。用 `inspect.getsourcefile()` 和 `sys.modules` 核对（《模块与导入系统》）。
   - **谁负责导入**：改成一张「模块:类」名单或入口点，查不到时列出可用的名字，启动时打印可用和降级的清单（《动态机制（下）》）。

   </details>

2. 推理服务的请求体用 Pydantic 校验，引擎内部每个 token 都要构造一个 `RequestContext`。内部对象该用什么、为什么？这条决定同时用到了哪几篇的结论？

   <details markdown="1"><summary>答案</summary>

   用 `@dataclass(slots=True)`。

   - **不用 Pydantic**：数据在入口已经校验过，每个 token 再校验一次是浪费（《数据契约设计》）。
   - **加 `slots`**：对象数量很大、字段固定，省掉每个实例的 `__dict__`（《内存管理与优化》）。
   - **不在热路径上读签名**：绑定方式在启动时就准备好（《动态机制（上）》）。

   </details>

3. FastAPI 里一个 `async def predict()` 端点直接调 `model.predict(x)`（同步、几百毫秒），线上 p99 暴涨且监控端点也没响应。解释原因并给出两种修法，再说明 worker 数该怎么定。

   <details markdown="1"><summary>答案</summary>

   - **原因**：`async def` 端点在事件循环上执行，同步的 `predict` 占住了循环，其他请求和健康检查都得不到处理。
   - **修法一**：改成普通的 `def` 端点，FastAPI 会把它放进线程池（默认 40 个线程）。
   - **修法二**：用 `run_in_executor` 交给一个专用的推理线程，模型不能并发调用时用这种。
   - **worker 数**：先用 1 个，多开一个就多一份权重。

   </details>

4. 服务 RSS 每小时涨 200 MB，`gc.collect()` 无效。按什么顺序定位？每一步用哪篇的哪个工具？

   <details markdown="1"><summary>答案</summary>

   1. **看 `tracemalloc` 是否跟着涨**。跟着涨，说明是 Python 对象，对比两次快照找到分配的那一行。
   2. **再找谁引用着它**：`gc.get_referrers`，常见的是缓存、没有结束的 Task、没有上限的队列。
   3. **`tracemalloc` 不涨**，用 `memray` 看原生内存。活跃的分配在涨，就去找分配它的调用栈，例如被缓存的张量。
   4. **活跃的分配不涨、RSS 涨**，是分配器没有归还，降低峰值，或者调整分配器。
   5. **修完之后写一个测试**，防止再次出现。

   前四步的原理在《内存管理与优化》，工具的用法在《测试与调试（下）》。

   </details>

5. 本地 `pytest` 全绿，镜像里启动报 `ModuleNotFoundError: myproject.backends`。可能的原因是什么？哪些布局与构建选择能在本地就暴露它？

   <details markdown="1"><summary>答案</summary>

   - **原因**：wheel 里漏了这个子包。本地测试读的是源码目录，所以发现不了。
   - **src 布局**：避免测试时直接从项目根目录导入源码（《模块与导入系统》）。
   - **在干净环境里装 wheel**：editable 安装读的仍是源码目录，要构建 wheel，装进新环境再导入（《项目工程化与生产交付》）。
   - **同类问题**：模板文件没写进 `package-data`，也会「源码里有，wheel 里没有」。

   </details>

### C. 面试题（7 题）

1. AI-Infra 系统的重计算都在 CUDA / C++ 里，Python 到底承担什么？为此要掌握它的哪些机制？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. Python 是控制平面和胶水层——组织、调度、扩展、观测、交付。
   2. 因此要掌握的不是"写得更短"而是机制：`import` 与对象模型（读懂 PyTorch / vLLM 源码）、类型如何被消费（Pydantic 校验从哪来）、GIL 与三种执行模型（该起几个 worker）、反射与元编程（插件系统）、内存所有权边界（`del tensor` 之后发生什么）、测试与调试工具、依赖与镜像。
   3. 每个机制都有代价与边界：元类让 mypy 失效、beartype 不进热路径、Pydantic 每次实例化付费、`__slots__` 收益看对象数。
   4. Java 心智模型在哪里失效：`import`、`super()`、`@dataclass`、`X | None`、线程池、默认值。

   **追问方向**：`import torch` 做了什么；为什么 free-threaded（3.13，PEP 703）短期改变不了什么；没有编译器把关，质量靠什么保证。

   **好答案与一般答案的区别**：一般答案说"Python 好写、生态好"；好答案说出定位（控制平面）并把每个机制与一个具体的线上故障对上。

   </details>

2. 让你设计推理引擎的后端插件系统（CUDA / ROCm / CPU / 第三方），怎么做？说出构建顺序与每一步的坑。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 注册表：名字 → 「模块:类」字符串，用到时才导入，缺一个依赖不影响别的后端；重名报错，不静默覆盖。
   2. 发现：内置后端写在名单里，第三方走 `entry_points`，不一上来就用最灵活的。
   3. 契约：用 `Protocol` 写清楚，加载后再用 `inspect` 检查方法、是否异步、参数，声明的能力要与实现一致。
   4. 版本：约定的版本 `api_version` 与插件版本、核心版本分开。
   5. 失败分必需与可选，必需的 `raise ... from exc` 拒绝启动，可选的进降级清单和指标。
   6. 反射只在启动时用，请求时直接调用。
   7. 用户输入只能从可用的表里选名字，入口点配允许名单。

   **追问方向**：元类、`__init_subclass__`、类装饰器选哪个；热加载为什么不是 `importlib.reload()`；为什么 vLLM 的模型表存字符串，插件函数又为什么会执行多次。

   **好答案与一般答案的区别**：一般答案说"写个装饰器往 dict 里注册"；好答案说出什么时候导入、契约为什么要在启动时再查一遍、坏插件怎么不影响别的后端。

   </details>

3. 一个 LLM 推理服务，请求入口、GPU 推理、CPU 预处理各放在哪种执行模型里？worker 起几个？过载时怎么稳？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 入口 asyncio（少量重请求 + 长等待，单进程维持成千上万连接，流式用异步生成器）；GPU 推理放专用线程池 `run_in_executor`（C 扩展释放 GIL），模型不线程安全则 `max_workers=1`；CPU 预处理进程池，注意 pickle 成本与 `initializer`。
   2. worker 数看瓶颈：纯 I/O 2–4 个，CPU 工作约核数，本地 GPU 每 GPU 一个进程。
   3. 过载三层：有界队列背压（三种队列都默认无界）、`asyncio.timeout()` 取消作用域让超时请求真的停、动态批处理 `max_batch_size` + `batch_wait_timeout`（vLLM continuous batching）。
   4. 客户端断开要 `engine.abort()`，`CancelledError` 要重抛。
   5. 关闭流程：停接新请求 → 等关键请求 → `cancel()` 后 `await` → 释放池与 GPU。

   **追问方向**：`fork` vs `spawn` 与 CUDA；`TaskGroup` 与 `gather` 的差别；`non_blocking=True` 什么时候真异步；虚拟线程为什么在 Python 里没有对应。

   **好答案与一般答案的区别**：一般答案说"用 async"；好答案把三种模型拼在一张图上，并说出每个默认值在哪里埋着雷。

   </details>

4. 类型注解在 Python 里到底做什么？Pydantic 与 `@dataclass` 该各放在哪、为什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 解释器保存注解信息（3.14 默认延迟求值），不按注解检查值，提供层与消费层拆开。
   2. 静态消费 mypy / pyright（默认跳过完全未标注的函数体），动态消费 `get_type_hints`（求值字符串注解、合并类的 MRO、默认剥去 `Annotated` 等包装；3.11 起不再因默认值为 `None` 自动补 `Optional`）。
   3. `@dataclass` 读注解当字段清单、`exec` 生成 `__init__`、不校验；Pydantic 元类在类创建时建验证树、v2 交给 Rust 的 `pydantic-core`，校验默认发生且会转换、错误聚合。
   4. 边界用 Pydantic 校验一次（请求体、YAML、`BaseSettings` 启动即失败），内部用不做校验的 `@dataclass`，vLLM 就是这么分的。
   5. `Protocol` 与 `ABC`、`ParamSpec` 保住装饰器签名、`py.typed` 随包分发。

   **追问方向**：`from __future__ import annotations` 后框架为什么还能工作；`@runtime_checkable` 检查到什么程度；`TypedDict` 什么时候用；Lombok 与 `@dataclass` 的差别在哪。

   **好答案与一般答案的区别**：一般答案说"Pydantic 校验、dataclass 不校验"；好答案说出两者读注解的机制差异（装饰器 + `exec` vs 元类 + 验证树）与由此推出的放置位置。

   </details>

5. `del tensor` 之后 `nvidia-smi` 没变，进程 RSS 也不降，是不是泄漏？怎么查？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. `del` 只减引用计数，其他 view / storage 引用仍让数据活着。
   2. 显存：`memory_reserved − memory_allocated` 是 caching allocator 缓存的空闲块，加 CUDA context 几百 MB，不是泄漏，`empty_cache()` 可归还但变慢。
   3. CPU：pymalloc 的 arena 只有全部 pool 释放才归还 OS，对象释放不等于 RSS 下降。
   4. 分三类定位：`tracemalloc` 快照对比看 Python 分配、涨而不涨看原生（`memray`）、`memory_summary()` 看设备。
   5. 真正的长期持有多来自无界缓存、闭包、Task、`except ... as e` 的 traceback、小视图持有大缓冲区，用 `gc.get_referrers` / `objgraph` 找引用链。

   **追问方向**：`__del__` 为什么不可靠；`gc.disable()` 为什么有框架敢用；`x[::2]` / `clone()` / `contiguous()` 哪些复制；GC 阈值 `(700, 10, 10)`（3.12 及之前）的含义。

   **好答案与一般答案的区别**：一般答案说"加 `gc.collect()` 和 `empty_cache()`"；好答案先把内存分层（Python 对象 / 分配器 / 原生 / 设备），再说每层用什么工具、什么现象不是泄漏。

   </details>

6. 怎么让一个依赖 torch 的服务可复现地交付？锁文件、torch、镜像、CI 门禁各怎么处理？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. `pyproject.toml` 写范围，`uv.lock` 记下全部版本和哈希，CI 用 `uv sync --locked`，锁过期就失败。
   2. torch 指定从哪个索引装，不用 `--extra-index-url`，并核对目标机器的驱动：CUDA 12.x 要 ≥ 525，13.x 要 ≥ 580。
   3. torch 可以锁在项目里，也可以由镜像提供。用镜像时，Python 版本要符合 `requires-python`，`.venv` 要能看到系统包，镜像用 digest 固定。
   4. wheel 里只有版本范围，而且可能漏文件，要在干净环境里装一次。
   5. 镜像先装依赖后拷代码，运行阶段只留 `.venv`，权重不放进去。
   6. Ruff、mypy、pytest 都放进 CI，不通过就不产出镜像。

   **追问方向**：库项目该不该加版本上界；conda 什么时候真的需要；`nvidia-smi` 的 CUDA Version 是什么；readiness 与 liveness 为什么要分。

   **好答案与一般答案的区别**：一般答案说"用 Docker 就可复现"；好答案能说出锁文件管到哪里、哪些要靠镜像、驱动为什么两者都管不了。

   </details>

7. 线上一个推理 worker 卡住不动也没日志，另一个 worker 带着错误状态继续跑。分别怎么定位、根因通常是什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 卡住的进程还在，用 `py-spy dump --pid` 看每个线程停在哪一行，不用重启；常见原因是协程里的同步调用、线程等锁、`fork` 之后锁没人释放。
   2. 分布式训练里，多数 rank 停在同一个集合通信上，没有出现在那里的 rank 才是原因。
   3. 带着错误继续跑，多半是 `except Exception` 只记日志、没有重新抛出。能恢复到一致的状态就处理，不能就重抛。
   4. 日志要带请求编号，并用 `raise ... from exc` 保留根因。
   5. 容器里日志写到 stdout，并设 `PYTHONUNBUFFERED=1`。
   6. 找到原因后，先写能复现它的测试，再修。

   **追问方向**：`CancelledError` 为什么是 `BaseException`；`BrokenProcessPool` 之后要做什么；`cProfile` 看到的 60% 为什么可能不是瓶颈；logger 与 handler 两道级别关卡。

   **好答案与一般答案的区别**：一般答案说"加日志、重启"；好答案先分清现象再选工具，并把原因追到阻塞的事件循环，或者被吞掉的异常。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出十八篇各讲什么；知道 GIL、描述符、`Protocol`、`__init_subclass__`、pymalloc、`tracemalloc`、`uv.lock` 这些名词 |
| 掌握 | A 组能不翻书答出 8 题以上<br/>B 组能说出每题用了哪几篇的什么<br/>读 vLLM / PyTorch 源码时遇到 `__getattr__`、元类、`ParamSpec`、`contextvars` 不再当黑盒<br/>拿到一份 Dockerfile 或 `pyproject.toml` 能指出哪里会让构建不可复现 |
| 能教人 | C 组每题能给出全部要点并预判追问；能解释这些反直觉的结论为什么成立：`import` 会执行代码、`super()` 不是父类、多线程不加速计算、RSS 不降不一定是泄漏、测试全绿也会漏、锁文件不随 wheel 走 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 4 题、C 组每题能说出一半以上要点。没过的部分回到第二章对应篇的"必记"，再回该篇正文。

## 六、下一步

本系列讲的是 Python 这门语言在 AI-Infra 里的用法。下面这些相邻的主题只讲到够用为止：

- **CPython 解释器内部**：本系列讲到帧、引用计数和 pymalloc 的结构，没有讲字节码怎么执行、JIT 怎么工作。继续看 CPython 源码里的 `Python/` 和 `Objects/` 目录。
- **C 扩展与 ABI**：本系列只讲到怎么导入 `.so`、怎么从文件名看它能不能装。怎么写、怎么编译，在后面的《C++ 在 AI-Infra》系列。
- **训练与推理框架**：本系列借用 PyTorch 和 vLLM 的源码作例子，不讲张量怎么计算、请求怎么调度。这些在后面的《PyTorch 深度实践》和 vLLM 系列。
- **集群部署**：本系列讲到一个镜像、一个进程为止。多机调度和 GPU 分配，在后面讲集群与资源的系列。
- **本系列在整张地图上的位置**：它是[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)的 01。算法方向用到的 Python 子集在[《算法工程师的工具箱》](/tooling-for-ai-algorithm-engineers.html)，三张地图的关系见[《AI 全栈学习地图》](/ai-fullstack-learning-roadmap.html)。

回到总纲：[《Python 在 AI-Infra：从语言机制到生产交付》](/python-for-ai-infra.html)。

[^q0]: 每一篇对应一个问题，列在[第一章](#一总览系列回答的问题与主线)的表里。连起来是七步：代码怎么运转（01–06）、类型怎么表达和检查（07–09）、任务怎么协作（10–12）、怎么扩展（13–14）、内存去了哪里（15）、怎么测试和排查（16–17）、怎么交付（18）。

[^q1]: 最重要的八条：`import` 会执行代码；属性查找先数据描述符、再实例字典；Pydantic 在边界校验一次；队列默认无界；协程里不能有阻塞调用；内存在涨，先看 `tracemalloc` 是否跟着涨；假对象只放在最外沿；CI 用 `uv sync --locked`。其余在[第二章](#二逐篇回顾)每篇的「必记」里。

[^q2]: 用[第五章](#五通关自测)的三组题：A 组至少对 8 题，B 组至少 4 题，C 组每题说出一半以上的要点。D 组的表给出三个水平各有什么表现。
