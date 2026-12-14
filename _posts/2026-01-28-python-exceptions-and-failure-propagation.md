---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（04）：出错后怎么传播——异常处理与失败传播"
subtitle: "How Failures Propagate — Exceptions and Error Boundaries"
tags: [Python]
catalog: true
date: 2026-01-28
updated: 2026-11-18
---

"异常发生时会怎样"是每个机制都带着的一条分支：导入失败让注册表为空，`finally` 在生成器关闭时执行，`__exit__` 会收到块内的异常。本篇讨论异常本身：它如何沿帧链传播，以及在 AI-Infra 中什么样的处理方式是安全的。

本篇只回答一个问题：

> **异常抛出后沿什么路径传播、途中会执行哪些代码；在 AI-Infra 里，什么样的处理方式是安全的？[^q0]**

## 一、总览

本篇前一半讲机制，后一半讲用法：先看异常沿帧链走的路径（第二章）和异常类型的层级（第三章），再看三件处理异常时要做的决定——在哪一层翻译成调用方能决策的类型（第四章）、怎么保留根因（第五章）、记录之后要不要重抛（第六章）。最后一章把这三个决定用到并发里同时失败的一组异常上：`ExceptionGroup` 怎么拆、怎么在边界翻译成一个（第七章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：前两章讲异常怎么走、有哪些类型，中间三章是处理异常时的三个决定，最后一章把它们用到一组异常上
flowchart TB
    subgraph MECH["机制（第二、三章）"]
        direction TB
        C2["<b>try 结构与传播路径（第二章）</b><br/>• 沿 f_back 向上找 except，逐帧记进 __traceback__<br/>• 离开一帧前先跑 finally 与 __exit__"]
        C3["<b>BaseException 层级（第三章）</b><br/>• 五个直接子类<br/>• 业务代码只捕获 Exception"]
        C2 -->|"except 按类型匹配：类型怎么分层"| C3
    end
    subgraph USE["处理时的三个决定（第四到六章）"]
        direction TB
        C4["<b>自定义异常与错误边界（第四章）</b><br/>• 按「能怎么办」分类<br/>• 在公共接口处翻译成调用方能决策的类型"]
        C5["<b>异常链（第五章）</b><br/>• from exc 记在 __cause__，隐式记在 __context__<br/>• from None 只在根因无意义时用"]
        C6["<b>记录并重抛（第六章）</b><br/>• 裸 raise 不改 traceback<br/>• 只记录不重抛是反模式"]
        C4 -->|"翻译时不能丢根因"| C5
        C5 -->|"不翻译，只记录：要不要重抛"| C6
    end
    C7["<b>一组异常：ExceptionGroup 与 except*（第七章）</b><br/>• 并发里几个子任务同时失败，调用方拿到一组<br/>• except* 按类型拆组，剩余部分继续往外抛<br/>• 在错误边界把一组翻译成一个"]
    C3 -->|"在 Exception 下建自己的类型"| C4
    C6 -->|"一次失败多个：三个决定用到一组异常上"| C7
    classDef mech fill:#e3f2fd,stroke:#1565c0;
    classDef use fill:#fff3e0,stroke:#ef6c00;
    classDef grp fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3 mech;
    class C4,C5,C6 use;
    class C7 grp;
```

**说明**：

- **`try` 结构与传播路径**：异常沿帧链往上走，途中执行活动的 `finally` 与 `__exit__`，`__exit__` 返回真值就停在那一层（[第二章](#二try-结构与传播路径)）。
- **`BaseException` 层级**：`except BaseException:` 会吞掉终止信号和生成器关闭，业务代码捕获 `Exception`（[第三章](#三baseexception-层级)）。
- **自定义异常与错误边界**：异常类型回答「能怎么办」，在模块或服务的公共接口处把底层异常翻译过来（[第四章](#四自定义异常与错误边界)）。
- **异常链**：抛新异常时用 `from exc` 保留根因，排障时才看得到原因（[第五章](#五异常链from-exc-与-from-none)）。
- **记录并重抛**：记录后用裸 `raise` 重抛；只记录不重抛会让 Worker 带着错误状态继续跑（[第六章](#六记录并重抛raise-与-raise-exc-的区别)）。
- **一组异常**：`TaskGroup` 里几个子任务同时失败，调用方收到的是 `ExceptionGroup`，`except BackendError:` 接不住；`except*` 按类型拆组，每个子句最多执行一次，没被认领的部分继续往外抛；对外的公共接口再把一组翻译成一个业务异常（[第七章](#七一组异常exceptiongroup-与-except)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | `try` 结构与传播路径 | `except` / `else` / `finally` 的时机、途经 `finally` 与 `__exit__` |
| 三 | `BaseException` 层级 | 五个直接子类、业务代码捕获哪一个 |
| 四 | 自定义异常与错误边界 | 按"能怎么办"分类、在哪一层翻译 |
| 五 | 异常链 | `from exc`、`from None`、`__cause__` 与 `__context__` |
| 六 | 记录并重抛 | `raise` 与 `raise exc` 的区别、只记录不重抛 |
| 七 | 一组异常：`ExceptionGroup` 与 `except*` | 并发失败时拿到的是什么<br/>`except*` 的拆组与再抛规则<br/>在错误边界把一组翻译成一个 |
| 八 | 本文小结 |  |
| 九 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、`try` 结构与传播路径

```python title='try / except / else / finally 各自执行的时机'
try:
    result = run()
except ValueError as exc:
    handle(exc)
else:
    process(result)          # 只在 try 块没有异常时执行
finally:
    cleanup()                # 总是执行，包括 return 和未被捕获的异常
```

异常发生时，解释器沿当前帧的 `f_back` 链向上寻找匹配的 `except`；每经过一帧，就把这一帧记进 `__traceback__`。找不到时，子线程由 `threading.excepthook` 打印后结束，主线程打印 traceback 后以非零状态退出。这就是[《执行模型》的「执行帧与调用栈」一章](/python-execution-model-code-objects-functions-and-frames.html#四执行帧与调用栈)中看到的 traceback 结构。

上面是骨架。下面用一个能直接运行的三层调用，看异常往上走时依次经过谁：

```python title="异常从 inner 向外传播：先过 finally，再过 __exit__，最后被 top 接住"
import traceback


class Ctx:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        print("middle 的 __exit__ 收到", exc_type.__name__)
        return False                     # 不抑制，继续往外抛


def inner():
    try:
        raise ValueError("bad batch")
    finally:
        print("inner 的 finally")


def middle():
    with Ctx():
        inner()
    print("这一行不会执行")


def top():
    try:
        middle()
    except ValueError as exc:
        names = [f.name for f in traceback.extract_tb(exc.__traceback__)]
        print("top 接住：", exc, names)


top()
```

```text title="运行输出（Python 3.12）"
inner 的 finally
middle 的 __exit__ 收到 ValueError
top 接住： bad batch ['top', 'middle', 'inner']
```

```mermaid
%% 图：ValueError 从 inner 向外传播：途经 finally 与 __exit__，在 top 的 except 处停下
flowchart TB
    I["<b>inner 的帧</b><br/>raise ValueError"] -- "本帧没有 except：先跑 finally" --> IF["inner 的 finally"]
    IF -- "沿 f_back 到上一帧" --> M["<b>middle 的帧</b><br/>with 块里出错"]
    M -- "调用 __exit__，返回 False" --> MX["Ctx.__exit__：不抑制"]
    MX -- "沿 f_back 到上一帧" --> T["<b>top 的帧</b><br/>except ValueError 匹配"]
    T --> STOP["<b>传播停止</b><br/>__traceback__ 记着 top → middle → inner"]

    classDef pass fill:#fff7e0,stroke:#c98a00,color:#222
    classDef stop fill:#eefaf0,stroke:#4d9a5c,color:#222
    class IF,MX pass
    class T,STOP stop
```

{% include anim.html name="python-exceptions-and-failure-propagation-unwind-steps" title="ValueError 从 inner 向外传播的逐步演示：帧逐个弹出，traceback 逐帧变长" %}

- 异常每离开一帧，先执行这一帧里活动的 `finally` 和 `__exit__`，再到调用者那一帧找 `except`。
- `__exit__` 返回真值会抑制异常，传播就停在那一层；`top` 就收不到了。
- traceback 从接住它的那一帧记到抛出的那一帧，与[《代码如何被执行》](/python-execution-model-code-objects-functions-and-frames.html)里打印的顺序一致。

> [!NOTE] 与 Java 对照：else 与 finally
> 两门语言的 `finally` 都用于离开 `try` 结构时执行清理。Python 还提供 `else` 子句，只在 `try` 正常结束时运行，Java 没有对应子句。

## 三、`BaseException` 层级

所有异常都继承自 `BaseException`。3.11 起它的直接子类有五个（3.10 及之前没有 `BaseExceptionGroup`，是四个）：

| `BaseException` 的直接子类 | 什么时候出现 | 业务代码是否捕获 |
|---|---|---|
| `Exception` | 几乎所有业务异常的根：`ValueError`、`OSError`、`RuntimeError` 和自定义异常都在它下面 | 捕获它 |
| `BaseExceptionGroup` | 3.11 起，把多个异常打包一起抛出；常用的 `ExceptionGroup` 同时也是 `Exception` 的子类 | 用 `except*` 处理（[第七章](#七一组异常exceptiongroup-与-except)） |
| `GeneratorExit` | 生成器 / 协程被关闭（[《装饰器、生成器与上下文管理器》的「生成器与惰性执行」一章](/python-decorators-generators-and-context-managers.html#三生成器与惰性执行)） | 不捕获 |
| `KeyboardInterrupt` | 按下 Ctrl+C | 不捕获 |
| `SystemExit` | 调用 `sys.exit()` | 不捕获 |

Table: BaseException 的直接子类：业务代码应捕获的根是 Exception

`except BaseException:` 或裸 `except:` 会吞掉 `KeyboardInterrupt` 和 `SystemExit`——Worker 收到终止信号却继续跑；也会吞掉 `GeneratorExit`，让生成器无法关闭。业务代码捕获 `Exception` 即可。

> [!NOTE] 与 Java 对照：没有受检异常
> Python 不像 Java 那样区分受检异常与非受检异常，也不要求用 `throws` 声明。调用方必须处理哪些失败，要靠接口文档约定，编译器不会强制检查。

## 四、自定义异常与错误边界

异常类型是给**调用方**用的，它应该回答"发生了什么"以及"能怎么办"：

```python title='自定义异常层级：按"能怎么办"分类'
class BackendError(Exception): ...
class BackendUnavailableError(BackendError): ...     # 可以换后端
class BackendExecutionError(BackendError): ...       # 可以重试


try:
    run_backend()
except BackendUnavailableError:
    fallback_to_cpu()
except BackendExecutionError:
    retry()
```

按业务边界建一个异常基类，让调用方可以选择粗粒度（`except BackendError`）或细粒度处理。错误边界就是"在哪一层把底层异常翻译成调用方能决策的类型"——通常在模块或服务的公共接口处。

## 五、异常链：`from exc` 与 `from None`

在处理一个异常时抛出另一个，Python 自动记录原异常：

```python title='raise … from exc：显式记录异常链'
try:
    load_config()
except OSError as exc:
    raise RuntimeError("failed to load configuration") from exc
```

`from exc` 设置 `__cause__`，traceback 显示 "The above exception was the direct cause of the following exception"；不写 `from` 则隐式记录到 `__context__`，显示 "During handling of the above exception, another exception occurred"。两者都保留根因，区别只是措辞和意图的明确程度。`from None` 抑制链条——只在底层异常确实对调用方无意义时使用，否则排障时会丢掉关键信息。

> [!NOTE] 与 Java 对照：保留异常原因
> `raise RuntimeError(msg) from exc` 可类比 `throw new RuntimeException(msg, cause)`；Python 的 `__cause__` 类似 Java 的 `getCause()`。差别是 Python 没写 `from` 时还会自动把正在处理的异常记到 `__context__`，Java 不传 `cause` 就没有这条链。

## 六、记录并重抛：`raise` 与 `raise exc` 的区别

```python title='记录完整 traceback 后原样重抛'
try:
    worker.run()
except Exception:
    logger.exception("worker failed")    # 记录完整 traceback
    raise                                # 原样重抛
```

裸 `raise` 重新抛出当前异常，traceback 不变；`raise exc` 则会把**当前这一行**追加进 traceback，实验中同一个异常的帧列表从 `['<module>', 'w']` 变成 `['<module>', '<module>', 'w']`，多出一层噪音。

> [!NOTE] 与 Java 对照：重抛与调用栈
> Java 没有裸 `throw;` 语法，用 `throw e;` 重抛已有异常通常不会重建其栈信息（栈通常在构造异常时记录）。Python 的 traceback 随传播逐帧累加，因此 `raise` 与 `raise exc` 的这项差别不能直接套到 Java 上。

只记录不重抛是最常见的错误处理反模式：

```python title='反模式：只记录 str(exc) 不重抛'
try:
    train_step(batch)
except Exception as exc:
    logger.error(str(exc))     # 丢了 traceback，也丢了异常本身
```

上层以为任务成功，Worker 带着不一致的状态继续跑，分布式训练中表现为某个 rank 悄悄掉队、其他 rank 在集合通信上无限等待。原则是：**能处理就处理并明确恢复到一致状态，不能处理就重抛；日志不是处理**。

## 七、一组异常：`ExceptionGroup` 与 `except*`

> **几个并发子任务同时失败时，调用方拿到的是什么；怎么按类型分别处理，又怎么在边界翻译成一个异常？[^q1]**

前面几章每次只有一个异常在传播。并发时不是这样：同时探测几个后端、并发预取几个分片、一个请求扇出到几个下游，几个子任务可以在同一轮里一起失败。哪个异常都不该被丢掉，Python 3.11 起用 `ExceptionGroup` 把它们打包成一个对象往外抛（[PEP 654](https://peps.python.org/pep-0654/)）。

### 1. 并发失败时，调用方拿到的是一组异常

沿用第四章的 `BackendError` 层级，用 `asyncio.TaskGroup` 同时探测三个后端，三个都失败：

```python title="TaskGroup 里三个探测同时失败：except BackendError 接不住"
import asyncio


class BackendError(Exception): ...
class BackendUnavailableError(BackendError): ...
class BackendExecutionError(BackendError): ...


async def probe(name, exc):
    await asyncio.sleep(0)
    raise exc(name)


async def probe_all():
    async with asyncio.TaskGroup() as group:
        group.create_task(probe("cuda", BackendUnavailableError))
        group.create_task(probe("rocm", BackendUnavailableError))
        group.create_task(probe("cpu", BackendExecutionError))


try:
    asyncio.run(probe_all())
except BackendError:
    print("except BackendError 接住了")
except ExceptionGroup as eg:
    print("接住的是：", repr(eg))
    print("isinstance(eg, BackendError) =", isinstance(eg, BackendError))
```

```text title="运行输出（Python 3.12）"
接住的是： ExceptionGroup('unhandled errors in a TaskGroup', [BackendUnavailableError('cuda'), BackendUnavailableError('rocm'), BackendExecutionError('cpu')])
isinstance(eg, BackendError) = False
```

**说明**：

- 三个子任务在同一轮事件循环里都抛了异常，`TaskGroup` 等全部子任务结束后，把它们装进一个 `ExceptionGroup` 抛给父协程。
- `ExceptionGroup` 是 `Exception` 的子类，但不是 `BackendError` 的子类，所以 `except BackendError:` 接不住；按第四章写好的 `except BackendUnavailableError: fallback_to_cpu()` 在并发调用处同样失效。
- 第五章的异常链是一个异常带着它的根因（纵向一条链），异常组是几个并列的异常（横向一排）；组里的成员也可以再是组，形成一棵树。

`ExceptionGroup(message, exceptions)` 的 `exceptions` 是非空序列，成员必须都是 `Exception`；有 `KeyboardInterrupt` 这类 `BaseException` 成员时只能用 `BaseExceptionGroup`。反过来，`BaseExceptionGroup(...)` 的成员都是 `Exception` 时，构造出来的就是 `ExceptionGroup`。异常组也可以手工构造、直接 `raise`，没人接住时 traceback 按树形打印每个成员：

```python title="手工构造一组两个异常并抛出"
class BackendError(Exception): ...
class BackendUnavailableError(BackendError): ...
class BackendExecutionError(BackendError): ...

raise ExceptionGroup("probe failed", [
    BackendUnavailableError("cuda"),
    BackendExecutionError("cpu"),
])
```

```text title="没人接住时的 traceback（Python 3.12）"
  + Exception Group Traceback (most recent call last):
  |   File "group_demo.py", line 5, in <module>
  |     raise ExceptionGroup("probe failed", [
  | ExceptionGroup: probe failed (2 sub-exceptions)
  +-+---------------- 1 ----------------
    | BackendUnavailableError: cuda
    +---------------- 2 ----------------
    | BackendExecutionError: cpu
    +------------------------------------
```

`TaskGroup` 自己的规则：任一子任务抛出 `CancelledError` 以外的异常，就取消其余子任务，等它们全部结束后，把所有非取消的异常装进组里抛出；被取消的子任务不进组。`KeyboardInterrupt` 和 `SystemExit` 例外：它们照样触发取消，但最后原样抛出，不装进组。取消怎么送达子任务、清理代码的执行顺序，见[《并发、异步与任务协作》的「`TaskGroup`：结构化并发」一节](/python-concurrency-asynchrony-and-task-collaboration.html#4-taskgroup结构化并发)，这里只讲拿到组以后怎么处理。

### 2. `except*` 的匹配：按类型拆组，没认领的继续往外抛

再加一个第四种失败：探测 `npu` 时代码里有个 bug，抛了 `KeyError`。调用处用两个 `except*` 子句分别处理两类后端错误：

```python title="两个 except* 子句各认领一部分，剩下的 KeyError 往外抛"
async def probe_all():
    async with asyncio.TaskGroup() as group:
        group.create_task(probe("cuda", BackendUnavailableError))
        group.create_task(probe("rocm", BackendUnavailableError))
        group.create_task(probe("cpu", BackendExecutionError))
        group.create_task(probe("npu", KeyError))


def select_backend():
    try:
        asyncio.run(probe_all())
    # !ref star-unavail
    except* BackendUnavailableError as group:
        print("① 不可用：", [str(e) for e in group.exceptions])
    # !ref star-exec
    except* BackendExecutionError as group:
        print("② 执行失败：", [str(e) for e in group.exceptions])
    print("这一行不会执行")


try:
    select_backend()
except ExceptionGroup as rest:
    print("③ 往外抛：", repr(rest))
```

```text title="运行输出（Python 3.12，类定义与 probe 同上一个代码块）"
① 不可用： ['cuda', 'rocm']
② 执行失败： ['cpu']
③ 往外抛： ExceptionGroup('unhandled errors in a TaskGroup', [KeyError('npu')])
```

{% include anim.html name="python-exceptions-and-failure-propagation-except-star-steps" title="except* 逐个子句拆组的逐步演示：TaskGroup 的四个失败经两次 split 后的对象" %}

**说明**：

- [第一个子句](#star-unavail)对组调用 `split(BackendUnavailableError)`：匹配的 `cuda`、`rocm` 装进一个新组绑定到 `group`，其余的 `cpu`、`npu` 交给[下一个子句](#star-exec)。
- `as` 绑定的永远是组，哪怕只匹配到一个异常（② 里的 `group` 只有 `cpu` 一个成员），所以子句里读 `group.exceptions`。
- 新组只是新的外层对象：`message` 与原组相同，成员是同一批异常对象，`__traceback__`、`__cause__`、`__context__` 也指向原组的那一份；组里嵌套的组按原来的树形拆开。
- 两个子句都执行了，各执行一次。这与普通 `except` 不同：普通 `except` 只会进第一个匹配的子句。
- 所有子句都走完后还剩 `KeyError('npu')`，它不属于任何子句，`try` 语句结束时被重新抛出，`print("这一行不会执行")` 没有机会执行。整组都被认领时，`try` 语句正常结束。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：except* 的执行过程：逐个子句拆组，匹配部分进子句，最后把剩余部分与子句里新抛的异常合并往外抛
flowchart TB
    R["<b>try 块抛出异常</b><br/>• 是异常组：直接拆<br/>• 是单个异常：先包成 ExceptionGroup('', [exc]) 再拆"] --> S1{"第一个 except* T1：<br/>split(T1) 有匹配部分？"}
    S1 -- "有：匹配部分绑定到 as 名字" --> B1["子句一执行一次"]
    S1 -- "没有" --> S2{"下一个 except* T2：<br/>剩余部分 split(T2) 有匹配？"}
    B1 -- "剩余部分" --> S2
    S2 -- "有" --> B2["子句二执行一次"]
    S2 -- "没有" --> CHK{"还有剩余部分，<br/>或子句里抛了新异常？"}
    B2 -- "剩余部分" --> CHK
    CHK -- "都没有" --> OK["<b>try 语句正常结束</b>"]
    CHK -- "有" --> UP["<b>合并后往外抛</b><br/>• 子句里新抛的异常<br/>• 剩余部分（保持原组的树形）<br/>• 单个异常一个子句都没匹配：原样抛出"]
```

`except*` 还有几条语法限制，3.12 都会直接报错：

| 写法 | 结果 |
|---|---|
| 同一个 `try` 里既有 `except` 又有 `except*` | `SyntaxError: cannot have both 'except' and 'except*' on the same 'try'` |
| `except* ExceptionGroup:` | 运行到这里时 `TypeError: catching ExceptionGroup with except* is not allowed. Use except instead.` |
| `except*` 子句里写 `break`、`continue`、`return` | `SyntaxError: 'break', 'continue' and 'return' cannot appear in an except* block` |

Table: except* 的三条语法限制（Python 3.12 实测的报错）

最后一条的原因是：一个 `try` 可能连续进好几个 `except*` 子句，在其中一个里跳出去，后面子句该认领的异常就没人管了。

### 3. 在 `except*` 子句里再抛：结果仍是一组

在 `except*` 子句里抛异常，不会替换掉整组，而是和剩余部分合并成一个新组往外抛：

```python title="except* 子句里抛新异常与裸 raise 的结果"
class A(Exception): ...
class B(Exception): ...


try:
    try:
        raise ExceptionGroup("g", [A("a"), B("b")])
    except* A:
        raise RuntimeError("translated")
except ExceptionGroup as eg:
    print("新抛：", repr(eg))
    print("RuntimeError.__context__ =", repr(eg.exceptions[0].__context__))

try:
    try:
        raise ExceptionGroup("g", [A("a"), B("b")])
    except* A:
        raise
except ExceptionGroup as eg:
    print("裸 raise：", repr(eg))
```

```text title="运行输出（Python 3.12）"
新抛： ExceptionGroup('', [RuntimeError('translated'), ExceptionGroup('g', [B('b')])])
RuntimeError.__context__ = ExceptionGroup('g', [A('a')])
裸 raise： ExceptionGroup('g', [A('a'), B('b')])
```

**说明**：

- 子句里新抛的 `RuntimeError` 和没被认领的 `B` 并列，装进一个 `message` 为空的新组；`RuntimeError` 的 `__context__` 是子句认领的那部分，与第五章的隐式链一样保留了根因。
- 裸 `raise` 把认领的部分放回原处：外面看到的是原来那个组的形状 `ExceptionGroup('g', [A, B])`，与第六章「裸 `raise` 原样重抛」一致。
- 所以想在 `except*` 里把失败翻译成一个业务异常，调用方拿到的仍是组，`except NoBackendError:` 照样接不住。要交出单个异常，用下一节的写法。

### 4. 在错误边界把一组异常翻译成一个

第四章说错误边界是「把底层异常翻译成调用方能决策的类型」的那一层。调用 `select_backend()` 的人只关心一件事：有没有可用的后端。边界上用普通 `except ExceptionGroup` 接住整组，自己拆、自己决定抛什么：

```python title="错误边界：认识的失败翻译成一个 NoBackendError，不认识的原样往外抛"
class NoBackendError(Exception): ...


async def probe_all(with_bug):
    async with asyncio.TaskGroup() as group:
        group.create_task(probe("cuda", BackendUnavailableError))
        group.create_task(probe("rocm", BackendUnavailableError))
        group.create_task(probe("cpu", BackendExecutionError))
        if with_bug:
            group.create_task(probe("npu", KeyError))


def select_backend(with_bug):
    try:
        asyncio.run(probe_all(with_bug))
    except ExceptionGroup as eg:
        # !ref split-known
        known, unknown = eg.split(BackendError)
        if unknown is not None:
            # !ref reraise-unknown
            raise
        # !ref translate-from
        raise NoBackendError(f"all {len(known.exceptions)} backends failed") from eg


for with_bug in (False, True):
    try:
        select_backend(with_bug)
    except NoBackendError as exc:
        print(repr(exc))
        print("  __cause__:", repr(exc.__cause__))
    except ExceptionGroup as eg:
        print("原样往外抛：", repr(eg))
```

```text title="运行输出（Python 3.12，BackendError 层级与 probe 同第 1 节）"
NoBackendError('all 3 backends failed')
  __cause__: ExceptionGroup('unhandled errors in a TaskGroup', [BackendUnavailableError('cuda'), BackendUnavailableError('rocm'), BackendExecutionError('cpu')])
原样往外抛： ExceptionGroup('unhandled errors in a TaskGroup', [BackendUnavailableError('cuda'), BackendUnavailableError('rocm'), BackendExecutionError('cpu'), KeyError('npu')])
```

**说明**：

- 第一次没有 `npu`，三个失败都是 `BackendError`：[`split(BackendError)`](#split-known) 一次分出「认识的」和「不认识的」两部分，返回 `(匹配部分, 剩余部分)`，某一部分为空时是 `None`。
- 第二次多了 `npu` 的 `KeyError`，[有不认识的失败就裸 `raise`](#reraise-unknown)：`KeyError` 是代码 bug，不能被包装成「没有可用后端」，整组原样交给上层，traceback 不变（第六章）。
- [`raise … from eg`](#translate-from) 把整组记进 `__cause__`（第五章）：调用方只需 `except NoBackendError:`，排障时 traceback 里仍能看到每个后端各自为什么失败。
- `split` / `subgroup` 也接受一个函数作谓词，但这个函数会先作用在组本身上，组返回真就整组匹配：`eg.subgroup(lambda e: not isinstance(e, ValueError))` 对 `ExceptionGroup('g', [ValueError(1)])` 返回的是整组，而不是 `None`。按类型拆时直接传类型。

> [!NOTE] 与 Java 对照：被抑制的异常
> Java 的 try-with-resources 在关闭资源时又出错，会把后来的异常用 `addSuppressed()` 挂到主异常上，`catch` 只按主异常的类型匹配，`getSuppressed()` 里的异常要自己翻。Python 的异常组里成员是平级的，`except*` 按每个成员的类型分别认领，没认领的继续传播。并发篇里有与 `StructuredTaskScope` 的逐条对照。

## 八、本文小结

- 异常沿帧链 `f_back` 向上传播，每经过一帧记进 `__traceback__`；每离开一帧，先执行这一帧里活动的 `finally` 和 `__exit__`。若被捕获或被 `__exit__` 抑制，就不再继续向外传播。
- 业务代码捕获 `Exception`；`except BaseException:` 和裸 `except:` 会吞掉终止信号和生成器关闭。
- 在模块或服务的公共接口处把底层异常翻译成调用方能决策的类型，用 `from exc` 保留根因。
- 记录之后用裸 `raise` 重抛；只记录不重抛是反模式，Worker 会带着错误状态继续跑。
- 并发里几个子任务同时失败，`TaskGroup` 抛出的是 `ExceptionGroup`，`except BackendError:` 接不住。`except*` 按类型拆组，每个子句最多执行一次，没被认领的部分在 `try` 结束时继续往外抛；子句里再抛的异常会和剩余部分合并成新组。要交给调用方单个异常，在错误边界用普通 `except ExceptionGroup` 接住，`split` 出认识的部分翻译成一个业务异常并 `from eg`，不认识的裸 `raise`。

## 九、自测

1. `except BaseException:` 比 `except Exception:` 多接住哪三种异常？各有什么后果？

   <details markdown="1"><summary>答案</summary>

   `KeyboardInterrupt`、`SystemExit`、`GeneratorExit`。前两个被吞掉，Worker 收到终止信号却继续跑；`GeneratorExit` 被吞掉，生成器无法关闭。

   </details>

2. 在 `except` 块里记录日志后重抛，写 `raise` 和写 `raise exc` 有什么区别？

   <details markdown="1"><summary>答案</summary>

   裸 `raise` 重新抛出当前异常，traceback 不变；`raise exc` 会把当前这一行再追加进 traceback，多出一层与问题无关的帧。

   </details>

3. `raise RuntimeError(msg) from exc` 与不写 `from` 直接在 `except` 块里抛新异常，原异常分别记录在哪个属性上？

   <details markdown="1"><summary>答案</summary>

   写 `from exc` 记在 `__cause__`，traceback 显示 "The above exception was the direct cause of the following exception"；不写则隐式记在 `__context__`，显示 "During handling of the above exception, another exception occurred"。两者都保留了根因。

   </details>

4. 函数 `inner` 抛出异常，它的调用者 `middle` 里有一个包着这次调用的 `with` 块，再外层的 `top` 有匹配的 `except`。`with` 的 `__exit__` 和 `top` 的 `except` 谁先执行？`__exit__` 返回真值会怎样？

   <details markdown="1"><summary>答案</summary>

   `__exit__` 先执行：异常每离开一帧，先执行这一帧里活动的 `finally` 和 `__exit__`，再到调用者那一帧找 `except`。`__exit__` 返回真值会抑制异常，传播停在那一层，`top` 收不到。

   </details>

5. `TaskGroup` 里两个子任务分别抛出 `BackendUnavailableError` 和 `BackendExecutionError`（都继承 `BackendError`），父协程外面写的是 `except BackendError:`。能接住吗？为什么？

   <details markdown="1"><summary>答案</summary>

   接不住。父协程收到的是装着两个异常的 `ExceptionGroup`，它是 `Exception` 的子类，不是 `BackendError` 的子类。要写 `except* BackendError:`，或在边界用 `except ExceptionGroup` 接住后自己拆。

   </details>

6. 异常组里有 `BackendUnavailableError('cuda')`、`BackendUnavailableError('rocm')`、`KeyError('npu')` 三个成员，`try` 后面只有一个子句 `except* BackendUnavailableError as group:`。这个子句执行几次？`group.exceptions` 里有几个异常？`try` 语句结束后会怎样？

   <details markdown="1"><summary>答案</summary>

   执行一次，`group.exceptions` 里有 `cuda`、`rocm` 两个异常（`as` 绑定的是拆出来的组，不是逐个异常）。`KeyError('npu')` 没被认领，`try` 语句结束时以 `ExceptionGroup(原 message, [KeyError('npu')])` 的形式继续往外抛。

   </details>

[^q0]: **路径**：解释器沿当前帧的 `f_back` 链向上找匹配的 `except`，每经过一帧把它记进 `__traceback__`；每离开一帧，先执行这一帧里活动的 `finally` 和 `__exit__`，`__exit__` 返回真值则传播到此为止。一直没人接住时，主线程打印 traceback 后以非零状态退出，子线程由 `threading.excepthook` 打印后结束（[第二章](#二try-结构与传播路径)）。**安全的处理方式**：业务代码只捕获 `Exception`（[第三章](#三baseexception-层级)）；在公共接口处把底层异常翻译成调用方能决策的类型，并用 `from exc` 保留根因（[第四章](#四自定义异常与错误边界)、[第五章](#五异常链from-exc-与-from-none)）；能处理就恢复到一致状态，不能处理就用裸 `raise` 重抛，日志不是处理（[第六章](#六记录并重抛raise-与-raise-exc-的区别)）。

[^q1]: **拿到的是什么**：`TaskGroup` 等全部子任务结束后，把所有非取消的异常装进一个 `ExceptionGroup` 抛出；它是 `Exception` 的子类，但不是任何成员类型的子类，`except BackendError:` 接不住（`KeyboardInterrupt`、`SystemExit` 例外，原样抛出）。**按类型分别处理**：`except* T` 对组做 `split(T)`，匹配部分装成组绑定到 `as` 名字，每个子句最多执行一次，剩余部分交给下一个子句，全部走完还剩的在 `try` 结束时继续往外抛；子句里再抛的异常与剩余部分合并成新组。**翻译成一个**：在错误边界用普通 `except ExceptionGroup as eg` 接住，`eg.split(BackendError)` 分出认识与不认识的部分，有不认识的就裸 `raise`，否则 `raise NoBackendError(...) from eg`，整组留在 `__cause__` 里（[第七章](#七一组异常exceptiongroup-与-except)）。
