---
layout: slides
title: "Python 在 AI-Infra：从语言机制到生产交付"
subtitle: "系列精华 · 逐篇一页，按 ↓ 看机制、数字与误区"
permalink: /slides/python-for-ai-infra.html
series: python-for-ai-infra
date: 2026-02-01 23:30:00 +0800
author: arganzheng
description: "《Python 在 AI-Infra》系列的分享用幻灯片：import 是运行时动作、属性查找算法、类型注解由谁消费、GIL 与线程 / 进程 / asyncio 的选择、插件系统怎样隔离坏插件、三块内存的边界、按症状选调试工具、锁文件与 GPU 服务的 worker 数。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> Python 的**语法**很容易，Python **工程**不容易——难的不是怎么写，而是语法背后**哪些机制在起作用、代价是什么、什么时候不该用**。

| 链 | 篇 |
|---|---|
| 代码怎么运转 | 01–06 语言机制与运行时 |
| 怎么写得健壮 | 07–09 类型系统与数据契约 |
| 怎么协作 | 10–12 并发、异步与任务协作 |
| 怎么扩展 | 13–14 动态机制 |
| 内存怎么优化 | 15 内存管理 |
| 怎么确认没问题 | 16–17 测试与调试 |
| 怎么交付 | 18 工程化与生产交付 |

参照系是 Java；例子取自 PyTorch、vLLM、FastAPI、Pydantic。

<aside class="notes" markdown="1">
总纲：/python-for-ai-infra.html。链有依赖：不理解 import 的副作用就看不懂插件注册（03 → 14）；不理解注解如何被消费就说不清 Pydantic（08 → 09）；不理解 GIL 就定不了 worker 数（10 → 12）。
</aside>

---

## 七个部分怎么连起来

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 190}}}%%
flowchart TB
    P1["01–06 语言机制"] --> P2["07–09 类型系统"]
    P1 --> P3["10–12 并发与异步"]
    P1 --> P4["13–14 动态机制"]
    P1 --> P5["15 内存管理"]
    P3 & P4 & P5 --> P6["16–17 测试与调试"]
    P2 --> P7["18 工程化交付"]
    P3 --> P7
    P6 --> P7
```

---

## 01 · 执行模型：先整模块编译，再在帧里执行

**没被调用的函数里有语法错误，整个模块也导不进来**

| 形态 | 什么时候产生 | 里面有什么 |
|---|---|---|
| code object | 编译时：脚本启动或第一次导入，整个模块一起 | 字节码、常量表、名字表 |
| 函数对象 | 执行到 `def` 时 | code + `__globals__` + 默认值 + cell |
| 帧 | 每次调用时 | 局部变量、指令位置、`f_back` |

<aside class="notes" markdown="1">
原文 /python-execution-model-code-objects-functions-and-frames.html。
结论原文：源码在脚本启动或第一次导入时，以整个模块为单位编译成 code object；执行到 `def` 时创建函数对象；每次调用创建一个帧。
补充要点：`import` 的模块写 `.pyc`，直接运行的脚本不写；函数里的全局名称在定义它的模块里查找（`__globals__`）；traceback 就是沿 `f_back` 串起来的帧链；名称是绑定到对象的标签，`is` 只用于单例。
</aside>

<!-- v -->

### add(2, 3) 的字节码在帧里逐条执行

![add(2, 3) 的字节码在帧里逐条执行：局部变量、值栈与调用者的值栈](/img/in-post/python-execution-model-code-objects-functions-and-frames-add-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-execution-model-code-objects-functions-and-frames.html 二，原文里这张图可以逐步播放。CALL 2 把调用者值栈上的 2、3 放进 add 帧的 x、y；RESUME 不改值；两条 LOAD_FAST 按下标取 x、y 压栈，值栈两格满（co_stacksize = 2）；BINARY_OP 弹出 2、3 压回 5，偏移 8 是它的内联缓存，下一条在 10；RETURN_VALUE 弹出 add 的帧，5 压到调用者的值栈。
</aside>

<!-- v -->

### 帧用 `f_back` 连起来，traceback 用 `tb_next`，方向相反

![异常抛出时的三个帧与三个 traceback 对象](/img/in-post/python-execution-model-code-objects-functions-and-frames-frames-traceback.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-execution-model-code-objects-functions-and-frames.html 四.2。帧从里往外：inner 的 `f_back` 是 outer，outer 的是 `<module>`。traceback 从外往里：`exc.__traceback__` 是 `<module>` 那一个，沿 `tb_next` 到 inner。`tb_lineno` 记的是异常经过这一帧时的行号（10、6、2），之后不变。
</aside>

---

## 02 · 作用域与闭包：名称去哪找，编译期就定了

**闭包 = 函数对象 + cell；cell 是共享的，调用时才读**

| 写法 | 结果 | 原因 |
|---|---|---|
| 函数里 `x = x + 1`，`x` 是全局变量 | `UnboundLocalError` | 赋值让 `x` 在整个函数里都是局部变量 |
| 循环里 `lambda: i` | 全返回最后一个值 | 几个函数共享同一个 cell |
| `lambda i=i: i` | 0、1、2 | 默认值在创建函数时求值 |
| `outer()` 返回后调用 `inner` | 还能读外层变量 | cell 被 `__closure__` 引用着 |

<aside class="notes" markdown="1">
原文 /python-scopes-and-closures.html。
结论原文：名称属于哪个作用域在编译期按「本函数里有没有绑定」决定，运行时只是按位置取值；闭包 = 函数对象 + cell。
补充要点：要改外层的名称用 `global` / `nonlocal`；每调用一次外层函数就新建一个 cell，两次得到的闭包互不影响。
</aside>

<!-- v -->

### 取值指令按下标取槽，只有全局名称查字典

![inner(80) 执行时五个名称各从哪里取值](/img/in-post/python-scopes-and-closures-slots.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-scopes-and-closures.html 二.4。inner(80) 的帧：槽 0 是 x = 80，槽 1 是 doubled = 160，槽 2 是 seen，存着 cell 的引用，cell 里是 [20, 160]。`LOAD_FAST` 直接取槽，`LOAD_DEREF` 取槽再进 cell，`LOAD_GLOBAL` 先查模块字典、再查内置字典。3.14 起 `LOAD_FAST` 多半显示成 `LOAD_FAST_BORROW`。
</aside>

<!-- v -->

### 闭包的三个对象：帧先销毁，cell 留在 `__closure__` 里

![outer([10, 80]) 与 inner(5) 执行时 outer 的帧、inner 的帧、cell 与 inner 函数对象的变化](/img/in-post/python-scopes-and-closures-closure-cell-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-scopes-and-closures.html 三，原文里这张图可以逐步播放。`outer` 入口的 `MAKE_CELL` 先建空 cell，`seen = []` 时 `STORE_DEREF` 才放进列表；`def inner` 把 cell 放进 `__closure__`；每次调用 `inner`，入口的 `COPY_FREE_VARS` 把 cell 拷进帧的 `seen` 槽，`LOAD_DEREF` 读的是这个槽。两轮循环后 cell 里是 [20, 160]、total = 20 + 100 = 120；`outer` 返回后只剩函数对象引用 cell，`inner(5)` 之后是 [20, 160, 10]。指令按 CPython v3.12.0 `Python/bytecodes.c`。
</aside>

<!-- v -->

### 延迟绑定：三个 lambda 共享一个 cell

![lambda: i 三轮共享一个 cell，lambda i=i: i 各存一份默认值](/img/in-post/python-scopes-and-closures-late-binding-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-scopes-and-closures.html 五，原文里这张图可以逐步播放。`for i in range(3)`：左边每轮 `STORE_DEREF` 改写同一个 cell（0 → 1 → 2），三个 lambda 的 `__closure__` 都指着它，调用时 `LOAD_DEREF` 读当前值，得到 [2, 2, 2]；右边 `i` 是普通局部变量，每轮把值存进 `__defaults__` (0,)、(1,)、(2,)，得到 [0, 1, 2]。
</aside>

---

## 03 · 模块与导入：`import` 是运行时动作

**先登记进 `sys.modules`，再执行顶层代码**

| 步骤 | 做什么 |
|---|---|
| 1. 查缓存 | `sys.modules` 里有就直接用 |
| 2. 查找 | 依次问 `sys.meta_path` 里的 finder，得到 `ModuleSpec` |
| 3. 登记 | 模块对象先放进 `sys.modules` |
| 4. 执行 | loader 跑顶层代码：注册、CUDA 初始化都在这一步 |

<aside class="notes" markdown="1">
原文 /python-modules-and-the-import-system.html。
结论原文：`import` 是**运行时动作**——执行模块顶层代码，注册与 CUDA 初始化都在这一步。
补充要点：模块在顶层代码执行完之前就已在 `sys.modules` 里（循环导入拿到半成品就在这个窗口）；顶层代码抛异常时模块会被删掉，下次 `import` 重新执行。`.py`、`.so`、zip 里的文件只是不同的 loader，`torch._C` 由 `ExtensionFileLoader` 载入。
</aside>

<!-- v -->

### `import mypackage.model` 之后，三处各指着哪个模块

![import mypackage.model 之后，三处各指着哪个模块](/img/in-post/python-modules-and-the-import-system-after-import.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-modules-and-the-import-system.html 三。`sys.modules` 里父包和子模块各登记一次；当前命名空间只绑定 `mypackage`；子模块挂成父包的 `model` 属性，所以 `mypackage.model.Model` 才找得到。Python 3.15 的 `lazy import` 到第一次用到名称时才执行模块，只为注册而写的导入不能用它（原文八.1）。
</aside>

<!-- v -->

## 导入的四条规则

| 对象 | 规则 |
|---|---|
| `sys.path[0]` | 由启动方式决定：`python script.py` 是脚本目录，`python -m` 是当前目录 |
| `sys.modules` | 每进程一份——spawn 的子进程要重新导入 |
| 同一文件两个名字 | 执行两次，注册表重复、`isinstance` 为 `False` |
| editable 安装 | 不复制文件，只改查找路径；改了 `.py` 要重启进程才生效 |

<!-- v -->

### 循环导入 a ↔ b：半成品模块从哪来

![循环导入 a ↔ b 的失败过程：sys.modules、a.__dict__ 与调用栈](/img/in-post/python-modules-and-the-import-system-circular-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-modules-and-the-import-system.html 九，原文里这张图可以逐步播放。入口是别处的 `import a`。a 先登记进 `sys.modules`（`_initializing` 为真）再执行顶层；a 第 1 行导入 b，b 同样先登记；b 第 1 行 `from a import A` 命中 `sys.modules['a']`，模块锁由本线程持有、可重入，拿到停在第 1 行的半成品 a；`a.__dict__` 里没有 A，报 `cannot import name 'A' from partially initialized module 'a'`；异常回传时先删 `sys.modules['b']`，再删 `sys.modules['a']`。
</aside>

---

## 04 · 异常：沿帧链向上，途经每个 `finally`

**日志不是处理：记录后用裸 `raise` 重抛**

| 要做的决定 | 做法 |
|---|---|
| 捕获什么 | `Exception`；`BaseException` 会吞掉 Ctrl+C 和 `sys.exit()` |
| 在哪一层翻译 | 模块或服务的公共接口处 |
| 怎么保留根因 | `raise X from exc`，记在 `__cause__` |
| 记录后怎么抛 | 裸 `raise`；`raise exc` 多一层 traceback |
| 一次失败多个 | `except*` 按类型拆组；边界上 `split` 后翻译成一个 |

<aside class="notes" markdown="1">
原文 /python-exceptions-and-failure-propagation.html。
结论原文：异常沿帧链 `f_back` 向上传播，每离开一帧先执行这一帧里活动的 `finally` 和 `__exit__`；只记录不重抛是反模式。
补充要点：`__exit__` 返回真值会抑制异常；只记录不重抛时 rank 0 跳过一步后继续跑，all-reduce 按调用先后配对，之后相加的不是同一步的梯度，前面都不报错，最后是没出错的 rank 1 超时。
一组异常（第七章）：`TaskGroup` 里几个子任务同时失败，父协程收到 `ExceptionGroup`，`except ShardError:` 接不住；`except*` 每个子句最多执行一次，没认领的部分继续往外抛，子句里再抛的异常与剩余部分合并成新组；要交给调用方单个异常，在边界用普通 `except ExceptionGroup`，`split(ShardError)` 后 `raise CheckpointLoadError(...) from eg`，不认识的裸 `raise`。
</aside>

<!-- v -->

### 异常沿栈展开：帧逐个弹出，traceback 逐帧变长

![ValueError 从 inner 向外传播：帧逐个弹出，traceback 逐帧变长](/img/in-post/python-exceptions-and-failure-propagation-unwind-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-exceptions-and-failure-propagation.html 二，原文里这张图可以逐步播放。top 调 middle，middle 在 `with Ctx()` 里调 inner，inner 在 `try/finally` 里 `raise ValueError("bad batch")`。tb 只在 ceval.c 的 `error` 标签处由 `PyTraceBack_Here` 追加（第 1、4、7 步：inner:15、middle:22、top:28，新的挂在链头），finally 和 `__exit__` 之后的 `RERAISE` 不追加。异常表：inner「4 to 24 -> 26」进 finally，middle「22 to 42 -> 84」进 with 的清理处理器（`__exit__` 收到的 tb 是 middle、inner），top「4 to 22 -> 26」进 except。没有处理器时 `exit_unwind` 弹帧。输出三行，最后是 `['top', 'middle', 'inner']`。源码 CPython v3.12.0 `Python/ceval.c`、`Python/bytecodes.c`。
</aside>

<!-- v -->

### except* 逐个子句拆组

![except* 逐个子句拆组：TaskGroup 的四个失败经两次 split 后的对象](/img/in-post/python-exceptions-and-failure-propagation-except-star-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-exceptions-and-failure-propagation.html 七.2，原文里这张图可以逐步播放。TaskGroup 的四个失败：shard-0、shard-1（ShardUnavailableError）、shard-2（ShardCorruptError）、shard-3（KeyError）。子句一 `split(ShardUnavailableError)` 拿走 shard-0、shard-1，打印 ①；子句二对剩余部分 `split(ShardCorruptError)` 拿走 shard-2，打印 ②；剩下 `KeyError('shard-3')` 在 try 结束时由 `_PyExc_PrepReraiseStar` 按原组投影后重抛，外层打印 ③。新组 message 相同，成员和 `__traceback__` 是原来的对象。源码 CPython v3.12.0 `Python/ceval.c` `exception_group_match`、`Objects/exceptions.c`。
</aside>

---

## 05 · 对象模型与协议：`obj.attr` 是一个固定算法

**直接调 `forward` 绕过全部 hook**

| 机制 | 规则 |
|---|---|
| 属性查找 | 数据描述符 → 实例字典 → 非数据描述符 → `__getattr__` |
| 特殊方法 | 在**类型**上查找，跳过实例字典 |
| `super()` | MRO 里的**下一个**，不是父类；漏一层之后全被跳过 |
| `nn.Module` | `__setattr__` 把子模块写进 `_modules`，`__getattr__` 取回 |

<aside class="notes" markdown="1">
原文 /python-object-model-and-protocols.html。
结论原文：`obj.attr` 是一个固定算法；`model(x)` 查类型上的 `__call__`——**直接调 `forward` 绕过全部 hook**。
补充要点：方法、`classmethod`、`staticmethod`、`property` 只是描述符 `__get__` 返回值不同；只定义 `__eq__` 会让 `__hash__` 变成 `None`。
</aside>

<!-- v -->

### `nn.Module` 的参数、缓冲区和子模块各在一个字典里

![net 的参数、缓冲区和子模块各存在哪个字典](/img/in-post/python-object-model-and-protocols-module-dicts.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-object-model-and-protocols.html 三.5。`scale` 在 `_parameters`，`step` 在 `_buffers`，`linear` 在 `_modules`；linear 有自己的三个字典，模块连成一棵树。`state_dict()` 的键是 scale、step、linear.weight、linear.bias；普通属性 name 不在里面。
</aside>

<!-- v -->

### C3 合并：`Run` 的 MRO 怎么排出来，`X(A, C)` 为什么排不出

![C3 合并：Run(Logging, Metrics, Base) 的 MRO 逐次选出，X(A, C) 一轮全被跳过](/img/in-post/python-object-model-and-protocols-c3-merge-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-object-model-and-protocols.html 四.1，原文里这张图可以逐步播放。合并 [Logging, object]、[Metrics, object]、[Base, object] 和声明的 (Logging, Metrics, Base)：按顺序看各列表的头，不在任何列表尾部就选中、再从第一个列表重看，否则跳过。依次选出 Logging、Metrics、Base、object（object 前两次被检查时还在别的列表尾部），得到 Run、Logging、Metrics、Base、object。`X(A, C)` 合并 [A, object]、[C, A, B, object]、[A, C]：A 在 C 的 MRO 尾部，C 在声明元组尾部，一轮全被跳过；3.12 的报错是两行 `Cannot create a consistent method resolution` / `order (MRO) for bases A, C`。源码 CPython v3.12.0 `Objects/typeobject.c` `pmerge`、`set_mro_error`。
</aside>

---

## 06 · 装饰器、生成器、`with`：前五篇机制的组合

**装饰器在定义时执行一次；生成器是挂起的帧**

| 写法 | 什么时候执行 | 容易错的地方 |
|---|---|---|
| 装饰器 | 定义时一次，等于 `f = d(f)` | 模块没被导入，注册就不发生 |
| 生成器 | `next()` 时才跑函数体 | `break` 不等于 `close()` |
| `with` | 进入、退出各一次，异常时也执行 | `__exit__` 返回真值会吞掉异常；退出时要恢复进入前的值 |

<aside class="notes" markdown="1">
原文 /python-decorators-generators-and-context-managers.html。
结论原文：装饰器在定义时执行一次、返回替代对象，靠闭包记参数、靠描述符协议对方法透明；生成器是被挂起而非销毁的帧；`with` 展开为 `__enter__` / `__exit__`。
补充要点：用类实现的装饰器用在方法上要补 `__get__`；需要确定性清理的生成器用 `finally` 里 `close()` 或 `contextlib.closing`。原文最后一章用一个推理组件把导入、创建、调用、流式、异常五个阶段完整追踪了一遍。
</aside>

<!-- v -->

### countdown(2)：同一个帧在调用栈与生成器之间来回

![countdown(2) 的帧在调用栈与生成器对象之间来回](/img/in-post/python-decorators-generators-and-context-managers-countdown-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-decorators-generators-and-context-managers.html 三.1，原文里这张图可以逐步播放。RETURN_GENERATOR 把帧拷进 g（GEN_CREATED，n = 2），之后帧的内存一直在 g 里；每次 next 把它链到调用栈上执行，YIELD_VALUE 摘下并交出值：2（n 仍是 2）、1（n = 1）；list(g) 第三次链上，n 减到 0 后函数体返回，帧被清理，gi_frame 为 None，list 得到 []。
</aside>

---

## 07 · 类型表达：先看想表达什么，再选工具

**解释器只保存注解，不检查；检查的是 mypy、pyright 或 Pydantic**

| 想说清什么 | 用什么 |
|---|---|
| 一个值有几种可能 | 联合、`Literal`、收窄 |
| 输出跟着输入变 | 泛型、`ParamSpec` |
| 对象要有哪些方法 | `Protocol`（不用继承）、`ABC`（要继承） |
| 字典要有哪些键 | `TypedDict` |
| 给运行时的库留信息 | `Annotated` |

<aside class="notes" markdown="1">
原文 /python-type-expression-and-the-typing-toolbox.html。
补充要点：3.13 及之前，注解在定义时求值；3.14 起第一次读取时才求值。FastAPI 的参数类型放进 `TYPE_CHECKING`，会被当成查询参数，每个请求返回 422。
</aside>

<!-- v -->

### 一个值有几种可能：检查器沿着分支排除

![检查器沿着分支排除可能，走完剩 Never](/img/in-post/python-type-expression-and-the-typing-toolbox-narrow.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /python-type-expression-and-the-typing-toolbox.html 第三章。每个分支排除一种可能，全部处理完就剩 `Never`；用 `assert_never` 可以让 mypy 报出漏掉的那一种。
</aside>

<!-- v -->

### 常见误区

- 「自己写的判断函数都用 `TypeIs`」：返回 `False` 时也必须一定不是那个类型，做不到就用 `TypeGuard`
- 「`list[int]` 可以当 `list[float]` 传」：对方可能往里写；只读的 `Sequence` 才可以

---

## 08 · 类型信息：同一份注解，几个消费者

**注解由谁读、什么时候读，决定了能查出什么**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 210}}}%%
flowchart LR
    A["def f(x: int) -> str<br/>class User: id: int"] --> ANN["__annotations__<br/>解释器只存、不看"]
    ANN --> S["静态消费：mypy / pyright<br/>不运行代码"]
    ANN --> D["@dataclass<br/>只读字段名与顺序，exec 生成 __init__"]
    ANN --> P["Pydantic / FastAPI / beartype<br/>get_type_hints() 读出来，运行时校验"]
    classDef hot fill:#fde68a,stroke:#b45309
    class P hot
```

<aside class="notes" markdown="1">
原文 /python-type-information-distribution-and-consumption.html。
分发：`.pyi` 存根、`py.typed`。静态检查器不运行代码，看不到真实数据；运行时框架用 `get_type_hints()` 读注解，它会解析字符串注解、合并父类的注解。
</aside>

<!-- v -->

### 常见误区

- 「过了 mypy 就是被检查过了」：默认不检查没有标注的函数体，要打开 `check_untyped_defs` 或 `strict`
- 「给关键模块在 `overrides` 里写 `strict = true`」：它是全局开关，整个项目都会变严格

---

## 09 · 数据契约：在边界校验一次

**外部数据用 Pydantic，内部传递用 `@dataclass`**

| 位置 | 用什么 | 出错时 |
|---|---|---|
| 启动时读配置 | `BaseSettings` | 服务不启动，一次报出全部错误 |
| 请求进来 | Pydantic `BaseModel` | 返回 422 |
| 引擎内部 | `@dataclass` | 不检查类型，靠 mypy |

<aside class="notes" markdown="1">
原文 /python-data-contract-design-dataclass-pydantic-and-settings.html。vLLM 也是这样分的：请求入口用 `BaseModel`，启动配置用 Pydantic dataclass，跨进程消息用 `msgspec.Struct`，引擎内部用普通 dataclass。补充要点：Pydantic 只在构造时校验，`model_copy(update=…)` 和直接赋值默认不校验。
</aside>

<!-- v -->

### 契约演进：一次改名分三次发布

**先双读，再写新名，最后删旧名；跳过双读，旧读方静默丢字段**

| 阶段 | 读方接受 | 写方写出 |
|---|---|---|
| 1. 双读 | 新名、旧名（`AliasChoices`） | 旧名 |
| 2. 写新名 | 新名、旧名 | 新名 |
| 3. 删旧名 | 新名 | 新名 |

<aside class="notes" markdown="1">
原文 /python-data-contract-design-dataclass-pydantic-and-settings.html 第五章。例子：OpenAI 把 `max_tokens` 废弃、改用 `max_completion_tokens`。
补充要点：新字段要带默认值，新客户端发给旧服务端时结果取决于旧服务端的 `extra` 策略（`ignore` 静默丢弃、`forbid` 报错、`allow` 收下）；废弃字段用 `Field(deprecated=...)`，读到它时发 `DeprecationWarning`；多版本并存用 `version` 字段做判别联合，入口处把旧版本升级成新版本。
</aside>

---

## 10 · 并发（上）：按瓶颈选模型

**线程管等待，进程用多核，asyncio 管大量连接**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
flowchart TB
    Q{"瓶颈？"} -- "等 I/O" --> IO{"并发数？"}
    IO -- "几十个" --> TH["<b>线程</b>"]
    IO -- "几千连接" --> AS["<b>asyncio</b>"]
    Q -- "纯 Python 计算" --> PR["<b>进程</b>"]
    Q -- "矩阵 / 卷积" --> NAT["不用并发<br/>原生库已多线程"]
    TH & AS & PR --> C["组合：asyncio 收 → 线程跑阻塞 → 进程预处理"]
```

<aside class="notes" markdown="1">
原文 /python-concurrency-threads-and-processes.html。GIL：同一时刻只有一个线程执行 Python 字节码，等待 I/O 和许多原生计算会释放它。进程的代价是内存各一份、数据要序列化。
</aside>

<!-- v -->

### 并发三篇：一个网关的三个故障

**算力空着，请求却在排队：每篇解决一个故障，再把问题交给下一篇**

| 篇 | 故障 | 解决办法 | 留下的问题 |
|---|---|---|---|
| 上：线程与进程 | 纯 Python 计算占住 GIL | 等待用线程，计算用进程 | 几千个请求都在等，开不起几千个线程 |
| 中：asyncio | 一个同步调用卡住所有请求 | 阻塞代码移出事件循环 | 三种模型都有了，还没拼成服务 |
| 下：组合成推理服务 | 队列一直涨，进程被杀 | 有界队列连接，超过上限就拒绝 | |

<aside class="notes" markdown="1">
原文 /python-concurrency-threads-and-processes.html 一.1；收尾见 /python-concurrency-combining-models-into-an-inference-service.html 第九章「并发三篇合起来」。
</aside>

<!-- v -->

### 并发 vs 并行

![并发与并行的时间线示意](/img/in-post/python-concurrency-threads-and-processes-concurrency-vs-parallelism.svg){: style="max-height: 380px"}

**并发是交错推进、并行是同时执行；GIL 让 Python 的并行只在多进程**

<!-- v -->

### GIL 交接：5 ms 超时请求，I/O 主动释放

![T1、T2 两个线程交接 GIL 的 11 个事件](/img/in-post/python-concurrency-threads-and-processes-gil-handoff-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-concurrency-threads-and-processes.html 二.4，原文里这张图可以逐步播放。32 个 tokenize 线程缩成 T1、T2：T2 在 `take_gil` 里限时等 5000 µs（`sys.getswitchinterval()` = 0.005），超时且 switch_number 没变就 `SET_GIL_DROP_REQUEST`（同时置 eval_breaker）；T1 在循环回跳的 `CHECK_EVAL_BREAKER` 处进 `_Py_HandlePending` → `drop_gil`，FORCE_SWITCHING 下等 T2 接手（n + 1）后才回头 `take_gil`；10 ms 角色互换（n + 2）。12 ms T1 调 `socket.recv`，`Py_BEGIN_ALLOW_THREADS` 主动放 GIL，T2 没等满 5 ms 就接手（n + 3）；20 ms recv 返回，T1 重新排队。源码 CPython v3.12.12 `Python/ceval_gil.c`。
</aside>

<!-- v -->

### 数字与陷阱

| 量 | 数 |
|---|---|
| 线程池默认大小 | $$\min(32, \text{cpu} + 4)$$ |
| OS 线程栈 vs 协程 | 约 8 MB vs 几 KB |
| `fork` | 只复制调用线程；3.14 起 Linux 默认 `forkserver` |
| `/dev/shm` | 默认 64 MB——DataLoader worker 常撞 |
| FastAPI `def` 端点 | 线程池 40 |

<aside class="notes" markdown="1">
补充要点：队列默认无界；`asyncio.Lock` 不可重入；`CancelledError` 是 `BaseException`。
</aside>

<!-- v -->

### 常见误区

- 「`Future.cancel()` 能停掉运行中的线程」：只对还没开始的任务有效

---

## 11 · 并发（中）：asyncio 用一个线程照看几千个请求

**协程等待时让出线程；一个同步调用会停住整个循环**

| 要做的事 | 怎么放 |
|---|---|
| 等网络 | 异步客户端，`await` |
| 只有同步接口的 I/O | `asyncio.to_thread()` |
| 纯 Python 计算 | `run_in_executor` + 进程池 |
| 一组任务一起收场 | `TaskGroup` |

<aside class="notes" markdown="1">
原文 /python-concurrency-asyncio.html。补充要点：`await` 一个未完成的 Future 才会让出；`CancelledError` 是 `BaseException`；`cancel()` 之后要 `await`。
</aside>

<!-- v -->

### 事件循环一轮：select → 到期定时器 → 执行 _ready

![两个 fetch Task 经过 7 轮 _run_once 的挂起与恢复](/img/in-post/python-concurrency-asyncio-run-once-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-concurrency-asyncio.html 三.3，原文里这张图可以逐步播放。fetch_all([A, B])，B 30 ms、A 31 ms 响应：第 1 轮 M.__step 建 Task A、B（call_soon 排到下一轮）；第 2 轮 A、B 读未就绪，`Future.__await__` yield，分别挂在 fA、fB 上；第 3 轮 `_ready` 空，select 阻塞到 fd B 可读，读回调完成 fB，B.__wakeup 排到下一轮；第 4 轮 select(0) 拿到 fd A，B 完成、A 的读回调完成 fA；第 5、6 轮 gather 的 `_done_callback` 数到 2，`outer.set_result`；第 7 轮 M 恢复。Future 完成不单独检查，只是 call_soon 一个回调。源码 CPython v3.12.12 `Lib/asyncio/base_events.py` `_run_once`。
</aside>

<!-- v -->

### TaskGroup：一个子任务失败之后

![TaskGroup 子任务失败：取消兄弟任务与父 Task、清理、汇合后抛 ExceptionGroup](/img/in-post/python-concurrency-asyncio-taskgroup-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-concurrency-asyncio.html 五.1，原文里这张图可以逐步播放。encode 让出一轮后抛 ValueError，load_metadata 停在 `Event().wait()`。`_on_task_done(E)` 记下错误，`_abort()` 取消 M，再 `_parent_task.cancel()` 取消父 Task（cancelling() = 1）。M 在 finally 打印 metadata cleaned、以取消结束；父 Task 在 `_on_completed_fut` 上醒来，`_aborting` 为真不传播，等 M 的完成回调把 `_tasks` 清空后抛 `ExceptionGroup([ValueError])`，`except*` 打印 failures: 1。3.12.12 的 uncancel 检查在等待之前，父 Task 退出后 cancelling() 仍为 1；3.13 移到等待之后。源码 Lib/asyncio/taskgroups.py（v3.12.12）。
</aside>

<!-- v -->

### 常见误区

- 「在协程里调 `requests.get()` 没问题」：事件循环停住，其他请求都得不到处理

---

## 12 · 并发（下）：把三种模型装成一个推理服务

**每一段都设上限，满了立刻返回 429**

| 段 | 用什么 | 上限 |
|---|---|---|
| 收发请求、攒批 | asyncio | 队列长度 = 每秒处理量 × 允许排队的秒数 |
| 纯 Python 预处理 | 进程池 | 进程数 |
| GPU 推理 | 一个专用线程 | 批大小、最多等多久 |

<aside class="notes" markdown="1">
原文 /python-concurrency-combining-models-into-an-inference-service.html。自己加载模型的服务先用 1 个 worker：4 个 worker × 14 GB = 56 GB 显存。
</aside>

<!-- v -->

### 定位瓶颈：先拆延迟，再看资源，最后看栈

**GPU 利用率 30% 不是算力瓶颈：七成时间没有 kernel 在跑**

| 情形 | 涨的段 | 读数 |
|---|---|---|
| 纯 Python 占满 GIL | 预处理、后处理 | 一个核满；py-spy GIL% 近 100% |
| 事件循环被占住 | 所有段一起涨 | loop lag 到秒级 |
| GPU 算力满 | GPU 执行 | `utilization.gpu` 近 100% |
| GPU 等 CPU | 排队 | GPU 利用率低，CPU 一个核满 |
| 网络 / 下游 | 发送、下游调用 | 本进程都闲，下游延迟高 |

<aside class="notes" markdown="1">
原文 /python-concurrency-combining-models-into-an-inference-service.html 第八章。三步：把请求延迟拆成段看负载上来时哪段在涨 → 看那一段对应资源的读数 → 用 py-spy、asyncio debug 模式看栈确认，再进决策树选模型。CPU、GPU 都闲时也可能是自己的连接池、`Semaphore`、`max_workers` 太小，请求在上限前排队。
</aside>

<!-- v -->

### 异步批处理：20 个请求攒成 8 / 8 / 4

![@batched(8, 0.1) 下 20 个 predict(i) 攒成 8 / 8 / 4 三批、Future 逐个回填](/img/in-post/python-concurrency-combining-models-into-an-inference-service-batch-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-concurrency-combining-models-into-an-inference-service.html 三.3，原文里这张图可以逐步播放。`@batched(max_batch_size=8, max_wait_seconds=0.1)`，gather 20 个 predict(i)：20 个 put 都不挂起（maxsize 1024）；worker 取 0、wait_for 连取 1–7 满 8 个，set_result 回填 0–14；再取 8–15 满 8 个，中间不让出。第三批取 16–19 后 get 挂起，调用方 0–15 这时才恢复；0.1 s 后 TimeoutError，[16..19] 回填 32–38。predict.batch 共 3 次，gather 返回 [0, 2, …, 38]。
</aside>

---

## 13 · 动态机制（上）：启动时读懂函数和类，请求来了只查表

**函数对象带着自己的签名；`class` 语句分步执行，每一步都能插手**

| 一条 `class` 语句的顺序 | 能做什么 |
|---|---|
| 元类 `__prepare__` → 执行类体 | 类还不存在，只有命名空间 |
| 创建类对象 → 描述符 `__set_name__` → 父类 `__init_subclass__` | 登记子类、检查子类 |
| 类装饰器 | 拿到完整的类，还可以换成别的对象 |

<aside class="notes" markdown="1">
原文 /python-dynamic-mechanisms-reflection-and-class-creation.html。
FastAPI 知道接口要什么参数，是因为 `inspect.signature` 能读出参数名、种类、注解和默认值。启动时读一次，生成绑定函数存进路由表。注册写法从轻到重：显式函数 → 类装饰器 → `__init_subclass__` → 元类。
</aside>

<!-- v -->

### 动态机制两篇：框架写在前，你的代码写在后

**前三步靠上篇的机制，后两步是代码来自别人才有的问题**

| 接入一个新后端 | 靠什么 |
|---|---|
| 登记 | 类装饰器；外部的包用入口点 |
| 取出 | 导入模块，`getattr` 按名字取类 |
| 检查 | `inspect.signature` 核对方法的参数 |
| 没有通过 | 必需的拒绝启动，可选的降级 |
| 上线之后 | 能升级，管住谁有权填表 |

<aside class="notes" markdown="1">
原文 /python-dynamic-mechanisms-reflection-and-class-creation.html 一.1；收尾见 /python-dynamic-mechanisms-building-a-plugin-system.html 第九章「动态机制两篇合起来」。
</aside>

<!-- v -->

### 常见误区

- 「读属性没有代价」——`property` 会执行函数体；只看结构用 `inspect.getattr_static`
- 「加了 `wraps`，traceback 就不会显示 `wrapper`」——它改的是函数对象，不是代码对象
- 「普通装饰器能给 `async def` 计时」——只量到创建协程对象的时间

---

## 14 · 动态机制（下）：插件系统是一张表，加上启动时的检查

**表里存「模块:类」字符串：缺一个依赖，不会让所有后端都起不来**

| 问题 | 做法 |
|---|---|
| 谁来填表 | 内置的显式列出；自己仓库里很多小插件用包扫描；外部的包用入口点 |
| 填进来的能不能用 | 启动时检查 `api_version`、方法、是否异步、参数 |
| 坏了怎么办 | 必需的拒绝启动；可选的进降级清单，要看得见 |
| 怎么升级 | 先启动新实例，再切换，等旧请求处理完才释放 |
| 谁有权加载 | 用户输入能**选**名字、不能**拼**名字；入口点配允许名单 |

<aside class="notes" markdown="1">
原文 /python-dynamic-mechanisms-building-a-plugin-system.html。
例子：三个后端，torch 正常，tensorrt 没安装，npu 把 infer 拼成了 inferr。启动后可用的只有 torch，另外两个进降级清单。vLLM 骨架相同：入口点 vllm.general_plugins 指向一个函数，函数里 `ModelRegistry.register_model(名字, "模块:类")`；每个进程各执行一次。
</aside>

<!-- v -->

### 加载三个后端时，两张表怎样变化

![加载三个后端时两张表的变化](/img/in-post/python-dynamic-mechanisms-building-a-plugin-system-load-steps.svg)

---

## 15 · 内存管理：多数是被意外长期引用

**该释放的没释放，找谁还拿着它；释放了 RSS 不降，是分配器留着**

| 同样三个字段 | 一个对象 |
|---|---|
| `dict` | 184 字节 |
| 普通类 | 88 字节 |
| `NamedTuple` | 72 字节 |
| 带 `slots` 的类 | 56 字节 |

<aside class="notes" markdown="1">
原文 /python-memory-management-and-optimization.html，数字是 CPython 3.12 实测。
主线：对象多大 → 何时释放 → 谁让它活着 → 哪一步多出一份 → 峰值多少 → 释放后去了哪里 → 怎么找。3.12 的 GC 阈值是 (700, 10, 10)，按对象个数触发。
</aside>

<!-- v -->

### 280 MB 在哪里

![RSS 与 tracemalloc 的差距随请求数增长](/img/in-post/python-memory-management-and-optimization-gap-timeline.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /python-memory-management-and-optimization.html 第九章。两万个请求之后 RSS 涨了 303.9 MiB，`tracemalloc` 只涨 19.8 MiB。差的部分是缓存里 PyTorch 张量的数据。缓存的 key 带着 `request_id`，永远不会命中。改法：key 去掉 `request_id`，缓存按字节限额。
</aside>

<!-- v -->

### 循环 GC：引用计数减组内引用，先判不可达再挪回

![循环 GC 判断两个互相引用的 Node：两个都 del 时整组回收，只 del a 时 A 先进 unreachable 再被挪回](/img/in-post/python-memory-management-and-optimization-gc-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-memory-management-and-optimization.html 第三章第 2 节，原文里这张图可以逐步播放。A.ref → B、B.ref → A。del a、del b 之后 ob_refcnt 都是 1：`update_refs` 复制到 gc_refs，`subtract_refs` 各减 1 到 0，`move_unreachable` 依次把 A、B 挪进 unreachable；`delete_garbage` 对 A 调 `tp_clear`，B 先归零释放，A 随后释放。只 del a 时 A = 1 − 1 = 0、B = 2 − 1 = 1：先扫 A 挪进 unreachable，扫 B 可达，遍历时把带 NEXT_MASK_UNREACHABLE 的 A 挪回 young 链尾、gc_refs 设为 1，最后 B、A 并入第 1 代。回收第 1、2 代时更年轻的代先并进来一起扫。源码 Modules/gcmodule.c（v3.12.12）。
</aside>

<!-- v -->

### pymalloc：对象释放了，arena 不一定还

![pymalloc 释放一批 48 B 小对象：block 回 freeblock 链表、空 pool 进 freepools、全空的 arena 才归还](/img/in-post/python-memory-management-and-optimization-pymalloc-free-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-memory-management-and-optimization.html 第七章，原文里这张图可以逐步播放。缩小为 2 个 arena × 4 个 pool × 4 个 48 B block（真实 arena 1 MiB、最多 64 个 16 KiB pool，48 B 档每个 pool 340 个 block）。block 挂回 pool 的 freeblock 链表、ref.count 减 1；满 pool 第一次有空位进 usedpools；pool 清空进 arena 的 freepools，nfreepools 加 1。arena 2 四个 pool 全空、后面还有 arena 1，整块 munmap，映射 2 MiB → 1 MiB；arena 1 只剩 1 个存活 block，整块不能还，RSS 不降。最后一个 block 也释放后，arena 1 是 usable_arenas 里最后一个，按 bpo-37257 仍保留。源码 Objects/obmalloc.c `pymalloc_free`、`insert_to_freepool`（v3.12.12）。
</aside>

<!-- v -->

### 常见误区

- 「用 `__del__` 释放 GPU 句柄」：什么时候调用不确定；用 `with` 或 `weakref.finalize`
- 「RSS 不降就是泄漏」：arena 里只要还有一个对象，就不能归还

---

## 16 · 测试：让测试跑到真实路径

**测试全绿仍然出事，因为假对象把要测的代码换掉了**

![同一个超时测试，替换到两个层，运行到的代码不同](/img/in-post/python-testing-and-debugging-testing-the-real-code-path-mock-layer.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /python-testing-and-debugging-testing-the-real-code-path.html。
替换整个 Client，重试队列一行都没有执行，测试通过；只替换网络层，得到 `assert 100 <= 8`，队列没有上限的问题就暴露了。假对象要放在自己代码的最外沿：网络、GPU、时钟。
</aside>

<!-- v -->

### fixture 的 scope：SetupState 栈上的 setup 与 teardown

![test_1、test_2、test_3 依次 setup / teardown 时 SetupState 栈上的节点与 fixture](/img/in-post/python-testing-and-debugging-testing-the-real-code-path-fixture-scope-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-testing-and-debugging-testing-the-real-code-path.html 第三章，原文里这张图可以逐步播放。test_a.py 里 test_1、test_2，test_b.py 里 test_3，都用 model（session）、db_connection（module）、backend（function）。setup 按 scope 从高到低：model、db(a) 跑到 yield、backend#1，各自的 `FixtureDef.finish` 挂到 Session、Module、Function 节点。`teardown_exact(nextitem=test_2)` 只弹 Function(test_1)；test_2 命中 model、db(a) 的缓存，新建 backend#2；`teardown_exact(nextitem=test_3)` 先弹 Function(test_2)，再弹 Module(test_a)，conn.close()——setup 的逆序。test_3 新建 db(b)、backend#3；nextitem 为 None 时依次弹 Function、Module(test_b)、Session，栈清空。源码 `_pytest/runner.py` `SetupState`、`_pytest/fixtures.py` `FixtureDef.execute`（pytest 9.0.2）。
</aside>

<!-- v -->

### 常见误区

- 「`patch` 定义它的模块就行」：要改被测代码查找的那个名字
- 「行覆盖 100% 就没有遗漏」：`if` 不成立的那条路要用 `--cov-branch` 才看得到

---

## 17 · 调试：先分清现象，再选工具

**内存在涨、卡住了、变慢了，第一条命令各不相同**

| 现象 | 第一步 |
|---|---|
| 内存在涨 | 比较 RSS 与 `tracemalloc` 是否一起涨 |
| 卡住了 | `py-spy dump --pid`，看每个线程停在哪一行 |
| 变慢了 | `py-spy record --pid`，看时间花在哪里 |
| 本地能复现 | `breakpoint()` 或 `pytest --pdb`，停下来看 |

<aside class="notes" markdown="1">
原文 /python-testing-and-debugging-from-symptom-to-a-line-of-code.html。
`py-spy` 从进程外读，不用提前准备，但要有权限；`faulthandler` 必须提前写在代码里。找到原因后，先写能复现它的测试，再修。
</aside>

<!-- v -->

### 训练卡死：没到场的 rank 才是原因

![四个 rank：三个停在集合通信上，一个停在别处](/img/in-post/python-testing-and-debugging-from-symptom-to-a-line-of-code-four-ranks.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /python-testing-and-debugging-from-symptom-to-a-line-of-code.html 第五章。对每个 rank 执行 `py-spy dump`，多数停在同一个集合通信上，它们在等；没有出现在那里的那个才是原因。
</aside>

<!-- v -->

### logging：DEBUG 记录沿 logger 树向上传播

![一条 DEBUG 记录沿 logger 树向上传播：两个 Handler 各输出一遍；整棵树没有 Handler 时交给 lastResort](/img/in-post/python-testing-and-debugging-from-symptom-to-a-line-of-code-logging-propagate-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /python-testing-and-debugging-from-symptom-to-a-line-of-code.html 第二章，原文里这张图可以逐步播放。inference.backends.torch 设 DEBUG，inference 设 INFO，root 默认 WARNING。只有发出日志的 torch 的有效级别（10）参与判断；`callHandlers` 向上传播时只比较 Handler 的级别：inference 的 H1、root 的 H2 都是 NOTSET，同一条 DEBUG 输出两遍，INFO、WARNING 都不检查。整棵树没有 Handler 时 found = 0，记录交给 `lastResort`（`_StderrHandler(WARNING)`），DEBUG 10 < 30 被丢弃，warning() 照常输出到 stderr。源码 `Lib/logging/__init__.py` `Logger.callHandlers`（CPython v3.12.12）。
</aside>

<!-- v -->

### 常见误区

- 「在库里 `logging.basicConfig()`」：它配置的是整个应用的 root logger；库只 `getLogger(__name__)`

---

## 18 · 工程化：声明写范围，锁文件记结果

**代码没变，环境也会变；锁文件不随 wheel 走，服务用镜像交付**

![一个依赖在五个文件里的样子](/img/in-post/python-engineering-and-production-delivery-five-files.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
原文 /python-engineering-and-production-delivery.html。
CI 用 `uv sync --locked`，锁过期就失败；CI 之后的镜像构建用 `--frozen`，不检查、照锁安装。
</aside>

<!-- v -->

### 同一份声明，三个日期，三组版本

![同一行 fastapi>=0.115 在三个日期解析出的版本](/img/in-post/python-engineering-and-production-delivery-drift.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第四章，用 `uv lock --exclude-newer` 真实解析。只写死 FastAPI，Pydantic 仍从 2.10.5 变成 2.14.4。
</aside>

<!-- v -->

### torch：装对构建，再核对驱动

![CUDA 的三层与驱动门槛](/img/in-post/python-engineering-and-production-delivery-cuda-layers.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第五章。CUDA 12.x 要求驱动不低于 525，13.x 不低于 580。`--extra-index-url` 会让 pip 在两个索引里选版本最高的，装到 CUDA 13 的构建。
</aside>

<!-- v -->

### 镜像体积：99% 是 torch 和它带来的库

![Linux 运行依赖的体积](/img/in-post/python-engineering-and-production-delivery-sizes.svg){: style="max-height: 300px"}

<aside class="notes" markdown="1">
原文第八章，按 uv.lock 里 49 个 Linux wheel 计算。所以依赖单独一层，改代码时不用重装；模型权重不放进镜像。
</aside>

<!-- v -->

### 常见误区

- 「`requirements.txt` 全写 `==` 就可复现」：只写直接依赖时，传递依赖仍然会变
- 「开发机上能导入，wheel 就没问题」：editable 安装读的是源码目录；要在新环境里装一次 wheel

---

## 一条贯穿线：import → 注册表 → GIL → worker 数

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 220}}}%%
flowchart TB
    A["import 是运行时动作（03）"] --> B["顶层副作用：注册 · CUDA 初始化（03）"]
    B --> C["注册表为空，先查模块有没有导入（13）"]
    C --> D["发现：显式导入 / 包扫描 / 入口点（14）"]
    A --> H["spawn 重导主模块 → __main__（10）"]
    E["GIL：同一刻一个线程跑字节码（10）"] --> F["纯 Python 计算常用多进程（10）"]
    F --> H
    F --> G["每进程各自 sys.modules（10、15）"]
    G --> I["常见起点：每 GPU 一个 worker（12）"]
```

---

## 常见误区

- 「`import` 只是声明依赖」——它执行顶层代码
- 「`model.forward(x)` 与 `model(x)` 一样」——直接调 forward 绕过全部 hook
- 「`super()` 调父类」——调的是 MRO 里的下一个
- 「类型注解在运行时生效」——只有消费者主动读取时才生效
- 「`@dataclass` 会按注解校验」——`User(id="abc")` 静默通过
- 「多线程能加速 CPU 计算」——GIL；纯 Python CPU 用进程
- 「子类自动注册应该用元类」——`__init_subclass__` 几乎总是更好
- 「RSS 不降就是泄漏」——先分三类
- 「装 torch 用 `--extra-index-url`」——用 `--index-url`
- 「GPU 服务多开几个 worker 提吞吐」——每个 worker 一份模型进显存
{: .fragments}

---

## 每篇记一个判据

| 篇 | 一个判据 / 一个数 |
|---|---|
| 01–06 | 属性查找四步；`super()` = MRO 下一个；`sys.modules` 每进程一份 |
| 07–09 | 解释器只存 `__annotations__`；边界校验一次，内部用 `@dataclass` |
| 10–12 | 线程池 min(32, cpu + 4)；线程 8 MB / 协程几 KB；`/dev/shm` 64 MB |
| 13–14 | 反射只放在启动时；表里存「模块:类」；能选名字不能拼名字 |
| 15 | 先看 `tracemalloc` 是否跟着 RSS 涨；pymalloc arena 1 MiB / pool 16 KiB |
| 16 | 假对象只放在网络、GPU 这样的最外沿；`--cov-branch` |
| 17 | `py-spy dump --pid`；没到场的 rank 才是原因 |
| 18 | `uv sync --locked`；CUDA 12 要驱动 ≥ 525，CUDA 13 要 ≥ 580 |

---

## 下一步

- **往下**：《C++ 在 AI-Infra》——Python 之下的那一层；《PyTorch 深度实践》——这些机制在 PyTorch 里的形态（`__setattr__` 注册、Dispatcher、DataLoader 进程）
- **往上**：《vLLM 源码》——asyncio 引擎循环、多进程 worker、插件注册表的真实案例；《集群与资源》——镜像与容器里的 GPU
- 原文总纲：`/python-for-ai-infra.html`；通关自测在系列总结
