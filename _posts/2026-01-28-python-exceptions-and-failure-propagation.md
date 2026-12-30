---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（04）：出错后怎么传播——异常处理与失败传播"
subtitle: "How Failures Propagate — Exceptions and Error Boundaries"
tags: [Python]
catalog: true
date: 2026-01-28
updated: 2026-12-30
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
        C3["<b>BaseException 层级（第三章）</b><br/>• 五个内置的直接子类，加上 CancelledError<br/>• 业务代码只捕获 Exception"]
        C2 -->|"except 按类型匹配：类型怎么分层"| C3
    end
    subgraph USE["处理时的三个决定（第四到六章）"]
        direction TB
        C4["<b>自定义异常与错误边界（第四章）</b><br/>• 按「能怎么办」分类<br/>• 在公共接口处翻译成调用方能决策的类型<br/>• 例子：加载一个 checkpoint 分片"]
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
- **`BaseException` 层级**：`except BaseException:` 会连 Ctrl+C、任务取消一起吞掉，业务代码捕获 `Exception`（[第三章](#三baseexception-层级)）。
- **自定义异常与错误边界**：异常类型回答「能怎么办」，在模块或服务的公共接口处把底层异常翻译过来（[第四章](#四自定义异常与错误边界)）。
- **异常链**：抛新异常时用 `from exc` 保留根因，排障时才看得到原因（[第五章](#五异常链from-exc-与-from-none)）。
- **记录并重抛**：记录后用裸 `raise` 重抛；只记录不重抛，多卡训练会把不同 step 的梯度加在一起（[第六章](#六记录并重抛raise-与-raise-exc-的区别)）。
- **一组异常**：`TaskGroup` 里几个子任务同时失败，调用方收到的是 `ExceptionGroup`，`except ShardError:` 接不住；`except*` 按类型拆组，每个子句最多执行一次，没被认领的部分继续往外抛；对外的公共接口再把一组翻译成一个业务异常（[第七章](#七一组异常exceptiongroup-与-except)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | `try` 结构与传播路径 | `except` / `else` / `finally` 的时机、途经 `finally` 与 `__exit__` |
| 三 | `BaseException` 层级 | 六个子类各在什么时候出现、业务代码捕获哪一个 |
| 四 | 自定义异常与错误边界 | 1 按"能怎么办"分类<br/>2 在公共接口处翻译 |
| 五 | 异常链 | 三种写法的 traceback、`__cause__` 与 `__context__` |
| 六 | 记录并重抛 | 1 raise 与 raise exc<br/>2 只记录不重抛的后果 |
| 七 | 一组异常：`ExceptionGroup` 与 `except*` | 1 并发失败时拿到的是什么<br/>2 `except*` 怎样拆组<br/>3 子句里再抛<br/>4 在错误边界把一组翻译成一个 |
| 八 | 本文小结 |  |
| 九 | 自测 | 7 道题 |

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

`else` 里的代码也可以直接写在 `try` 里，区别是：`else` 里抛出的异常，不会被上面的 `except` 接住。所以 `try` 里只放预期会出这种错的那几行，成功之后的处理放进 `else`。上面的 `process(result)` 如果自己有 bug 抛了 `ValueError`，就不会被当成 `run()` 的错误处理掉。

异常发生时，解释器沿当前帧的 `f_back` 链向上寻找匹配的 `except`；每经过一帧，就把这一帧记进 `__traceback__`。找不到时，子线程由 `threading.excepthook` 打印后结束，主线程打印 traceback 后以非零状态退出。这就是[《代码如何被执行》的「执行帧与调用栈」一章](/python-execution-model-code-objects-functions-and-frames.html#四执行帧与调用栈)中看到的 traceback 结构。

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

> [!NOTE] finally 里不要 return
> `finally` 里的 `return` 会把正在传播的异常丢掉，函数当作正常返回：
>
> ```python title="finally 里的 return 丢掉了 ValueError"
> def f():
>     try:
>         raise ValueError("bad batch")
>     finally:
>         return "ok"
>
> print(f())        # ok，ValueError 没有了
> ```
>
> `break`、`continue` 也一样。Python 3.14 起，编译时会对这种写法给出 `SyntaxWarning`（PEP 765）。

> [!NOTE] 与 Java 对照：else 与 finally
> 两门语言的 `finally` 都用于离开 `try` 结构时执行清理。Python 还提供 `else` 子句，只在 `try` 正常结束时运行，Java 没有对应子句。

## 三、`BaseException` 层级

所有异常都继承自 `BaseException`。它的直接子类里，内置的有五个，导入 `asyncio` 之后还有第六个：

| `BaseException` 的直接子类 | 什么时候出现 | 业务代码是否捕获 |
|---|---|---|
| `Exception` | 几乎所有业务异常的根：`ValueError`、`OSError`、`RuntimeError` 和自定义异常都在它下面 | 捕获它 |
| `BaseExceptionGroup` | 3.11 起，把多个异常打包一起抛出；常用的 `ExceptionGroup` 同时也是 `Exception` 的子类 | 用 `except*` 处理（[第七章](#七一组异常exceptiongroup-与-except)） |
| `GeneratorExit` | 生成器 / 协程被关闭（[《装饰器、生成器与上下文管理器》的「生成器与惰性执行」一章](/python-decorators-generators-and-context-managers.html#三生成器与惰性执行)） | 不捕获 |
| `asyncio.CancelledError` | 协程任务被取消：请求超时、客户端断开（[《并发、异步与任务协作（中）》的「cancel 做了什么」一节](/python-concurrency-asyncio.html#2-cancel-做了什么)） | 不捕获；清理用 `finally` |
| `KeyboardInterrupt` | 按下 Ctrl+C | 不捕获 |
| `SystemExit` | 调用 `sys.exit()` | 不捕获 |

Table: BaseException 的直接子类：业务代码应捕获的根是 Exception

除了 `Exception` 这一行，其余都不是"出错了"，而是"请停下来"。`except BaseException:` 或裸 `except:` 会把它们也接住，不重抛的后果是：

- **`CancelledError`**：任务取消不掉。客户端早已断开，请求还在继续算。异步服务里最常见的就是这一种。
- **`KeyboardInterrupt`、`SystemExit`**：按了 Ctrl+C，或者代码调用了 `sys.exit()`，进程却继续跑。
- **`GeneratorExit`**：生成器函数如果就此结束，`close()` 照常成功；如果吞掉之后又执行到 `yield`，就报 `RuntimeError: generator ignored GeneratorExit`。`while True` 里包着 `try / except` 的生成器就会这样。

业务代码捕获 `Exception` 即可，上面这些都不会被误吞。

> [!NOTE] SIGTERM 不会变成异常
> Ctrl+C 发的是 SIGINT，Python 会把它变成 `KeyboardInterrupt`。Kubernetes 停 Pod、`kill <pid>` 发的是 SIGTERM，默认直接结束进程，不产生任何 Python 异常，`except` 和 `finally` 都不执行，退出码是 143。
>
> 想在收到 SIGTERM 时做清理，要自己把它变成异常：`signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))`。`sys.exit` 抛出 `SystemExit`，沿途的 `finally` 就会执行。

> [!NOTE] 与 Java 对照：没有受检异常
> Python 不像 Java 那样区分受检异常与非受检异常，也不要求用 `throws` 声明。调用方必须处理哪些失败，要靠接口文档约定，编译器不会强制检查。

## 四、自定义异常与错误边界

### 1. 按"能怎么办"分类

异常类型是给**调用方**用的，它应该回答"发生了什么"以及"能怎么办"。加载 checkpoint 的一个分片，失败有很多种原因，但调用方能做的只有两种：过一会儿重试，或者重新下载。所以只需要两个类：

```python title='加载分片的异常：按调用方能怎么办来分'
class ShardError(Exception): ...
class ShardUnavailableError(ShardError): ...         # 读不到：可以重试
class ShardCorruptError(ShardError): ...             # 内容不对：要重新下载
```

`ShardError` 是共同的基类。不关心细节的调用方只写 `except ShardError`，要分别处理的再写两个子类。

### 2. 在公共接口处翻译

`load_shard` 是别人会调用的函数。底层的 `OSError`、校验和不一致，都在这里换成上面的类型。换类型的这一层叫**错误边界**，一般就是模块或服务的公共接口：

```python title='load_shard 是错误边界，调用方按类型决定怎么办'
import hashlib
import tempfile
from pathlib import Path


def load_shard(path, sha256):
    try:
        data = Path(path).read_bytes()
    except OSError as exc:                           # 文件不存在、存储超时、没有权限……
        raise ShardUnavailableError(path.name) from exc
    actual = hashlib.sha256(data).hexdigest()
    if actual != sha256:
        raise ShardCorruptError(f"{path.name}: sha256 是 {actual[:8]}…，应为 {sha256[:8]}…")
    return data


folder = Path(tempfile.mkdtemp())
(folder / "shard-0").write_bytes(b"weights")         # 正常
(folder / "shard-2").write_bytes(b"weigh")           # 下载到一半；shard-1 还没有同步过来
good = hashlib.sha256(b"weights").hexdigest()

for name in ("shard-0", "shard-1", "shard-2"):
    try:
        load_shard(folder / name, good)
        print(name, "→ 加载成功")
    except ShardUnavailableError as exc:
        print(name, "→ 稍后重试。原因：", type(exc.__cause__).__name__)
    except ShardCorruptError as exc:
        print(name, "→ 重新下载。原因：", exc)
```

```text title='三个分片：成功、重试、重新下载（Python 3.12）'
shard-0 → 加载成功
shard-1 → 稍后重试。原因： FileNotFoundError
shard-2 → 重新下载。原因： shard-2: sha256 是 63b117d5…，应为 9a129038…
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：错误边界 load_shard：底层的各种失败换成两个类型，调用方据此决定重试还是重新下载
flowchart TB
    A["<b>OSError</b><br/>• 文件不存在<br/>• 存储超时<br/>• 没有权限"] --> B
    C["<b>校验和不一致</b><br/>文件只下载了一半"] --> B
    B["<b>错误边界：load_shard</b><br/>把底层的失败换成 ShardError 的子类"]
    B -- "ShardUnavailableError" --> R["稍后重试"]
    B -- "ShardCorruptError" --> D["删掉，重新下载"]
    classDef edge fill:#fff3e0,stroke:#ef6c00,color:#222
    class B edge
```

存储从本地盘换成对象存储以后，底层会抛出别的异常，只有 `load_shard` 要改，调用方的两个 `except` 不用动。

## 五、异常链：`from exc` 与 `from None`

上一章的 `raise ShardUnavailableError(...) from exc` 换了异常类型，原来的 `OSError` 没有丢，它记在新异常上，这就是**异常链**。在 `except` 里抛出另一个异常，有三种写法：

```python title='三种写法各把原异常记在哪里'
class ShardUnavailableError(Exception): ...


def read_shard():
    raise TimeoutError("storage timeout")


def load_shard(style):
    try:
        read_shard()
    except TimeoutError as exc:
        if style == "from exc":
            raise ShardUnavailableError("shard-1") from exc
        if style == "from None":
            raise ShardUnavailableError("shard-1") from None
        raise ShardUnavailableError("shard-1")


for style in ("from exc", "不写 from", "from None"):
    try:
        load_shard(style)
    except ShardUnavailableError as exc:
        print(style, repr(exc.__cause__), repr(exc.__context__), exc.__suppress_context__)
```

| 写法 | `__cause__` | `__context__` | traceback 里显示什么 |
|---|---|---|---|
| `raise New from exc` | `TimeoutError` | `TimeoutError` | 两段，中间是 The above exception was the direct cause of the following exception |
| `raise New` | `None` | `TimeoutError` | 两段，中间是 During handling of the above exception, another exception occurred |
| `raise New from None` | `None` | **仍是 `TimeoutError`** | 只有新异常 |

Table: 三种写法记录的原异常与 traceback

在最后加一行 `load_shard("from exc")`，不接住它，traceback 是这样：

```text title='from exc 的 traceback：上面是根因，下面是换过类型的异常'
Traceback (most recent call last):
  File "chain.py", line 10, in load_shard
    read_shard()
  File "chain.py", line 5, in read_shard
    raise TimeoutError("storage timeout")
TimeoutError: storage timeout

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "chain.py", line 25, in <module>
    load_shard("from exc")
  File "chain.py", line 13, in load_shard
    raise ShardUnavailableError("shard-1") from exc
ShardUnavailableError: shard-1
```

排障时先看**上面**那一段，它是最早出错的地方；下面那一段是换过类型之后抛给调用方的。

**怎么选**：

- 有意换类型时写 `from exc`，读的人一看就知道两者有因果关系。
- 不写 `from` 时，衔接句是"处理上一个异常时又出了一个"。它同样会出现在 `except` 里的代码自己有 bug 的时候，读的人分不清是哪一种。
- `from None` 只在底层异常对调用方确实没有意义时用。它只是把 `__suppress_context__` 设成 `True`，让 traceback 不显示，原异常还在 `__context__` 上，调试时可以取出来。

> [!NOTE] 与 Java 对照：保留异常原因
> `raise RuntimeError(msg) from exc` 可类比 `throw new RuntimeException(msg, cause)`；Python 的 `__cause__` 类似 Java 的 `getCause()`。差别是 Python 没写 `from` 时还会自动把正在处理的异常记到 `__context__`，Java 不传 `cause` 就没有这条链。

## 六、记录并重抛：`raise` 与 `raise exc` 的区别

### 1. raise 与 raise exc

```python title='记录完整 traceback 后原样重抛'
try:
    worker.run()
except Exception:
    logger.exception("worker failed")    # 记录完整 traceback
    raise                                # 原样重抛
```

裸 `raise` 重新抛出当前异常，traceback 不变；`raise exc` 会把**当前这一行**再追加进 traceback：

```python title='重抛前后，traceback 里各有哪些帧'
import traceback


def work():
    raise ValueError("bad batch")


def names(exc):
    return [frame.name for frame in traceback.extract_tb(exc.__traceback__)]


def reraise_bare():
    try:
        work()
    except ValueError as exc:
        print("raise     之前", names(exc))
        raise


def reraise_named():
    try:
        work()
    except ValueError as exc:
        print("raise exc 之前", names(exc))
        raise exc


for fn in (reraise_bare, reraise_named):
    try:
        fn()
    except ValueError as exc:
        print("          之后", names(exc))
```

```text title='raise exc 让 reraise_named 出现了两次（Python 3.12）'
raise     之前 ['reraise_bare', 'work']
          之后 ['<module>', 'reraise_bare', 'work']
raise exc 之前 ['reraise_named', 'work']
          之后 ['<module>', 'reraise_named', 'reraise_named', 'work']
```

两次都多了 `<module>`，那是异常往外走了一帧，正常。`raise exc` 还多出一个重复的 `reraise_named`，它指向重抛的那一行，对排障没有帮助。

> [!NOTE] 与 Java 对照：重抛与调用栈
> Java 没有裸 `throw;` 语法，用 `throw e;` 重抛已有异常通常不会重建其栈信息（栈通常在构造异常时记录）。Python 的 traceback 随传播逐帧累加，因此 `raise` 与 `raise exc` 的这项差别不能直接套到 Java 上。

### 2. 只记录不重抛的后果

只记录不重抛是最常见的错误处理反模式：

```python title='反模式：只记录 str(exc) 不重抛'
try:
    train_step(batch)
except Exception as exc:
    logger.error(str(exc))     # 丢了 traceback，也丢了异常本身
```

上层以为这一步成功了，接着处理下一个 batch。单进程训练只是少训了一步，多卡训练的后果严重得多。all-reduce 把各个 rank 的梯度相加，它按**调用的先后**配对，不检查各个 rank 是不是在同一个 step。rank 0 跳过一步，后面就全错开了。

用两个进程试一次。每个 rank 的"梯度"写成 `step * 10 + rank`，十位是 step，个位是 rank，这样一眼能看出相加的是哪两步。rank 0 在 step 1 出错，被 `except` 接住后继续：

```python title='rank 0 吞掉 step 1 的异常，继续下一步'
def grad(rank, step):
    if rank == 0 and step == 1:
        raise RuntimeError("bad batch")
    return torch.tensor([float(step * 10 + rank)])


def train(rank):                                     # 两个进程各执行一份
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=10))
    for step in range(4):
        try:
            g = grad(rank, step)
            mine = g.item()
            dist.all_reduce(g)                       # 两个 rank 的值相加
            print(f"rank {rank} step {step}: 本地 {mine:.0f}，相加后 {g.item():.0f}")
        except Exception as exc:
            print(f"rank {rank} step {step}: {type(exc).__name__} {exc}")
```

```text title='两个 CPU 进程的输出（PyTorch 2.2.2，gloo；最后一行有删节）'
rank 1 step 0: 本地 1，相加后 1
rank 0 step 0: 本地 0，相加后 1
rank 0 step 1: RuntimeError bad batch
rank 0 step 2: 本地 20，相加后 31
rank 1 step 1: 本地 11，相加后 31
rank 0 step 3: 本地 30，相加后 51
rank 1 step 2: 本地 21，相加后 51
rank 1 step 3: RuntimeError … Timed out waiting 10000ms for send operation to complete
```

![rank 0 跳过 step 1 之后，每次 all-reduce 相加的是哪两步](/img/in-post/python-exceptions-and-failure-propagation-swallowed-step.svg)

**说明**：

- **第 2、3 次 all-reduce 没有报错**，但相加的是 rank 0 的 step 2 和 rank 1 的 step 1。之后每一步的梯度都是错的，训练照常往下走。
- **到最后一步才报错**：rank 0 少调用一次，rank 1 等不到它，直到超时。这里把超时设成了 10 秒；用 NCCL 时默认是 10 分钟，超时后 PyTorch 结束的是等待的那个进程。
- **报错的是没有出错的 rank 1。** rank 0 只留下一行没有 traceback 的日志，时间还要早得多，很难把两件事联系起来。

原则是：**能处理就处理并明确恢复到一致状态，不能处理就重抛；日志不是处理**。

## 七、一组异常：`ExceptionGroup` 与 `except*`

> **几个并发子任务同时失败时，调用方拿到的是什么；怎么按类型分别处理，又怎么在边界翻译成一个异常？[^q1]**

前面几章每次只有一个异常在传播。并发时不是这样：并发加载几个 checkpoint 分片、一个请求同时发给几个下游，几个子任务可以在同一轮里一起失败。哪个异常都不该被丢掉，Python 3.11 起用 `ExceptionGroup` 把它们打包成一个对象往外抛（[PEP 654](https://peps.python.org/pep-0654/)）。

### 1. 并发失败时，调用方拿到的是一组异常

大模型的 checkpoint 通常切成很多个分片（shard），加载时几个一起读，能快很多。少一个分片模型就用不了，所以只要有一个失败，其余的也不用再读了，这正是 `asyncio.TaskGroup` 的行为。沿用第四章的 `ShardError` 层级，三个分片同时加载，都失败：

```python title="TaskGroup 里三个分片同时失败：except ShardError 接不住"
import asyncio


class ShardError(Exception): ...
class ShardUnavailableError(ShardError): ...         # 读不到：可以重试
class ShardCorruptError(ShardError): ...             # 内容不对：要重新下载


async def load(name, exc):
    await asyncio.sleep(0)                           # 代表读存储，然后失败
    raise exc(name)


async def load_all():
    async with asyncio.TaskGroup() as group:
        group.create_task(load("shard-0", ShardUnavailableError))
        group.create_task(load("shard-1", ShardUnavailableError))
        group.create_task(load("shard-2", ShardCorruptError))


try:
    asyncio.run(load_all())
except ShardError:
    print("except ShardError 接住了")
except ExceptionGroup as eg:
    print("接住的是：", type(eg).__name__, "-", eg)
    for exc in eg.exceptions:
        print("   ", repr(exc))
    print("isinstance(eg, ShardError) =", isinstance(eg, ShardError))
```

```text title="运行输出（Python 3.12）"
接住的是： ExceptionGroup - unhandled errors in a TaskGroup (3 sub-exceptions)
    ShardUnavailableError('shard-0')
    ShardUnavailableError('shard-1')
    ShardCorruptError('shard-2')
isinstance(eg, ShardError) = False
```

**说明**：

- 三个子任务在同一轮事件循环里都抛了异常，`TaskGroup` 等全部子任务结束后，把它们装进一个 `ExceptionGroup` 抛给父协程。
- `ExceptionGroup` 是 `Exception` 的子类，但不是 `ShardError` 的子类，所以 `except ShardError:` 接不住；第四章写好的 `except ShardUnavailableError:` 重试，在并发调用处同样失效。
- 这里让三个分片在同一轮失败，是为了看清一组里有多个异常的情形。实际运行时，先失败的会取消其余，组里常常只有一个成员，**但拿到的仍然是组**。
- 第五章的异常链是一个异常带着它的根因（纵向一条链），异常组是几个并列的异常（横向一排）；组里的成员也可以再是组，形成一棵树。

`ExceptionGroup(message, exceptions)` 的 `exceptions` 是非空序列，成员必须都是 `Exception`；有 `KeyboardInterrupt` 这类 `BaseException` 成员时只能用 `BaseExceptionGroup`。反过来，`BaseExceptionGroup(...)` 的成员都是 `Exception` 时，构造出来的就是 `ExceptionGroup`。异常组也可以手工构造、直接 `raise`，没人接住时 traceback 按树形打印每个成员：

```python title="手工构造一组两个异常并抛出"
class ShardError(Exception): ...
class ShardUnavailableError(ShardError): ...
class ShardCorruptError(ShardError): ...

raise ExceptionGroup("load failed", [
    ShardUnavailableError("shard-0"),
    ShardCorruptError("shard-2"),
])
```

```text title="没人接住时的 traceback（Python 3.12）"
  + Exception Group Traceback (most recent call last):
  |   File "group_demo.py", line 5, in <module>
  |     raise ExceptionGroup("load failed", [
  | ExceptionGroup: load failed (2 sub-exceptions)
  +-+---------------- 1 ----------------
    | ShardUnavailableError: shard-0
    +---------------- 2 ----------------
    | ShardCorruptError: shard-2
    +------------------------------------
```

`TaskGroup` 自己的规则：任一子任务抛出 `CancelledError` 以外的异常，就取消其余子任务，等它们全部结束后，把所有非取消的异常装进组里抛出；被取消的子任务不进组。`KeyboardInterrupt` 和 `SystemExit` 例外：它们照样触发取消，但最后原样抛出，不装进组。取消怎么送达子任务、清理代码的执行顺序，见[《并发、异步与任务协作（中）》的「TaskGroup：一个失败，其余取消」一节](/python-concurrency-asyncio.html#1-taskgroup一个失败其余取消)，这里只讲拿到组以后怎么处理。

> [!NOTE] 找一个能用的，不要用 TaskGroup
> 同时探测几个后端、哪个能用就用哪个，是另一种需求：一个失败不应该取消其余。用 `TaskGroup` 写，先失败的 CUDA 会把还没探测完的 CPU 取消掉，明明有能用的也找不到。这时用 `asyncio.gather(..., return_exceptions=True)`，等全部结束，再从结果里挑成功的。

### 2. `except*` 的匹配：按类型拆组，没认领的继续往外抛

再加一个第四种失败：加载 shard-3 时把权重名写错了，抛了 `KeyError`。调用处用两个 `except*` 子句分别处理两类分片错误：

```python title="两个 except* 子句各认领一部分，剩下的 KeyError 往外抛"
async def load_all():
    async with asyncio.TaskGroup() as group:
        group.create_task(load("shard-0", ShardUnavailableError))
        group.create_task(load("shard-1", ShardUnavailableError))
        group.create_task(load("shard-2", ShardCorruptError))
        group.create_task(load("shard-3", KeyError))


def load_checkpoint():
    try:
        asyncio.run(load_all())
    # !ref star-unavail
    except* ShardUnavailableError as group:
        print("① 读不到：", [str(e) for e in group.exceptions])
    # !ref star-exec
    except* ShardCorruptError as group:
        print("② 内容损坏：", [str(e) for e in group.exceptions])
    print("这一行不会执行")


try:
    load_checkpoint()
except ExceptionGroup as rest:
    print("③ 往外抛：", repr(rest))
```

```text title="运行输出（Python 3.12，类定义与 load 同上一个代码块）"
① 读不到： ['shard-0', 'shard-1']
② 内容损坏： ['shard-2']
③ 往外抛： ExceptionGroup('unhandled errors in a TaskGroup', [KeyError('shard-3')])
```

{% include anim.html name="python-exceptions-and-failure-propagation-except-star-steps" title="except* 逐个子句拆组的逐步演示：TaskGroup 的四个失败经两次 split 后的对象" %}

**说明**：

- [第一个子句](#star-unavail)对组调用 `split(ShardUnavailableError)`：匹配的 shard-0、shard-1 装进一个新组绑定到 `group`，其余的 shard-2、shard-3 交给[下一个子句](#star-exec)。
- `as` 绑定的永远是组，哪怕只匹配到一个异常（② 里的 `group` 只有 shard-2 一个成员），所以子句里读 `group.exceptions`。
- 新组只是新的外层对象：`message` 与原组相同，成员是同一批异常对象，`__traceback__`、`__cause__`、`__context__` 也指向原组的那一份；组里嵌套的组按原来的树形拆开。
- 两个子句都执行了，各执行一次。这与普通 `except` 不同：普通 `except` 只会进第一个匹配的子句。
- 所有子句都走完后还剩 `KeyError('shard-3')`，它不属于任何子句，`try` 语句结束时被重新抛出，`print("这一行不会执行")` 没有机会执行。整组都被认领时，`try` 语句正常结束。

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

`except*` 还有三条限制，前后两条在编译时就报错，中间一条运行到那里才报：

| 写法 | 结果 |
|---|---|
| 同一个 `try` 里既有 `except` 又有 `except*` | `SyntaxError: cannot have both 'except' and 'except*' on the same 'try'` |
| `except* ExceptionGroup:` | 运行到这里时 `TypeError: catching ExceptionGroup with except* is not allowed. Use except instead.` |
| `except*` 子句里写 `break`、`continue`、`return` | `SyntaxError: 'break', 'continue' and 'return' cannot appear in an except* block` |

Table: except* 的三条限制与报错（Python 3.12）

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
- 所以想在 `except*` 里把失败翻译成一个业务异常，调用方拿到的仍是组，`except CheckpointLoadError:` 照样接不住。要交出单个异常，用下一节的写法。

### 4. 在错误边界把一组异常翻译成一个

第四章说错误边界是「把底层异常翻译成调用方能决策的类型」的那一层。调用 `load_checkpoint()` 的人只关心一件事：checkpoint 加载成功了没有。边界上用普通 `except ExceptionGroup` 接住整组，自己拆、自己决定抛什么：

```python title="错误边界：认识的失败翻译成一个 CheckpointLoadError，不认识的原样往外抛"
class CheckpointLoadError(Exception): ...


async def load_all(with_bug):
    async with asyncio.TaskGroup() as group:
        group.create_task(load("shard-0", ShardUnavailableError))
        group.create_task(load("shard-1", ShardUnavailableError))
        group.create_task(load("shard-2", ShardCorruptError))
        if with_bug:
            group.create_task(load("shard-3", KeyError))


def load_checkpoint(with_bug):
    try:
        asyncio.run(load_all(with_bug))
    except ExceptionGroup as eg:
        # !ref split-known
        known, unknown = eg.split(ShardError)
        if unknown is not None:
            # !ref reraise-unknown
            raise
        # !ref translate-from
        raise CheckpointLoadError(f"{len(known.exceptions)} shards failed") from eg


def show(label, eg):
    print(label, eg)
    for exc in eg.exceptions:
        print("   ", repr(exc))


for with_bug in (False, True):
    try:
        load_checkpoint(with_bug)
    except CheckpointLoadError as exc:
        print(repr(exc))
        show("__cause__：", exc.__cause__)
    except ExceptionGroup as eg:
        show("原样往外抛：", eg)
```

```text title="运行输出（Python 3.12，ShardError 层级与 load 同第 1 节）"
CheckpointLoadError('3 shards failed')
__cause__： unhandled errors in a TaskGroup (3 sub-exceptions)
    ShardUnavailableError('shard-0')
    ShardUnavailableError('shard-1')
    ShardCorruptError('shard-2')
原样往外抛： unhandled errors in a TaskGroup (4 sub-exceptions)
    ShardUnavailableError('shard-0')
    ShardUnavailableError('shard-1')
    ShardCorruptError('shard-2')
    KeyError('shard-3')
```

**说明**：

- 第一次没有 shard-3，三个失败都是 `ShardError`：[`split(ShardError)`](#split-known) 一次分出「认识的」和「不认识的」两部分，返回 `(匹配部分, 剩余部分)`，某一部分为空时是 `None`。
- 第二次多了 shard-3 的 `KeyError`，[有不认识的失败就裸 `raise`](#reraise-unknown)：`KeyError` 是代码 bug，不能被包装成「checkpoint 加载失败」，整组原样交给上层，traceback 不变（第六章）。
- [`raise … from eg`](#translate-from) 把整组记进 `__cause__`（第五章）：调用方只需 `except CheckpointLoadError:`，排障时 traceback 里仍能看到每个分片各自为什么失败。

> [!NOTE] split 传函数时的陷阱
> `split` / `subgroup` 也接受一个判断函数，但这个函数会先作用在组本身上，组返回真就整组匹配：`eg.subgroup(lambda e: not isinstance(e, ValueError))` 对 `ExceptionGroup('g', [ValueError(1)])` 返回的是整组，而不是 `None`。按类型拆时直接传类型。

> [!NOTE] 与 Java 对照：被抑制的异常
> Java 的 try-with-resources 在关闭资源时又出错，会把后来的异常用 `addSuppressed()` 挂到主异常上，`catch` 只按主异常的类型匹配，`getSuppressed()` 里的异常要自己翻。Python 的异常组里成员是平级的，`except*` 按每个成员的类型分别认领，没认领的继续传播。与 `StructuredTaskScope` 的对照见[《并发、异步与任务协作（中）》](/python-concurrency-asyncio.html#1-taskgroup一个失败其余取消)。

## 八、本文小结

- 异常沿帧链 `f_back` 向上传播，每经过一帧记进 `__traceback__`；每离开一帧，先执行这一帧里活动的 `finally` 和 `__exit__`。若被捕获或被 `__exit__` 抑制，就不再继续向外传播。
- 业务代码捕获 `Exception`；`except BaseException:` 和裸 `except:` 会把任务取消、Ctrl+C 也吞掉。
- 在模块或服务的公共接口处把底层异常翻译成调用方能决策的类型，用 `from exc` 保留根因。
- 记录之后用裸 `raise` 重抛；只记录不重抛是反模式，某个 rank 跳过一步，之后各 rank 相加的就不是同一步的梯度。
- 并发里几个子任务同时失败，`TaskGroup` 抛出的是 `ExceptionGroup`，`except ShardError:` 接不住。`except*` 按类型拆组，每个子句最多执行一次，没被认领的部分在 `try` 结束时继续往外抛；子句里再抛的异常会和剩余部分合并成新组。要交给调用方单个异常，在错误边界用普通 `except ExceptionGroup` 接住，`split` 出认识的部分翻译成一个业务异常并 `from eg`，不认识的裸 `raise`。

## 九、自测

1. 异步服务里，某个请求处理函数写了 `except BaseException:`，记录日志后不重抛。和 `except Exception:` 相比，多误吞了什么，最先看到的现象是什么？

   <details markdown="1"><summary>答案</summary>

   多接住了 `asyncio.CancelledError`、`KeyboardInterrupt`、`SystemExit`、`GeneratorExit`，以及成员里有这些异常的 `BaseExceptionGroup`。最先看到的是请求取消不掉：客户端断开或者超时之后，任务仍在继续执行。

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

5. `TaskGroup` 里两个子任务分别抛出 `ShardUnavailableError` 和 `ShardCorruptError`（都继承 `ShardError`），父协程外面写的是 `except ShardError:`。能接住吗？为什么？

   <details markdown="1"><summary>答案</summary>

   接不住。父协程收到的是装着两个异常的 `ExceptionGroup`，它是 `Exception` 的子类，不是 `ShardError` 的子类。要写 `except* ShardError:`，或在边界用 `except ExceptionGroup` 接住后自己拆。

   </details>

6. 异常组里有 `ShardUnavailableError('shard-0')`、`ShardUnavailableError('shard-1')`、`KeyError('shard-3')` 三个成员，`try` 后面只有一个子句 `except* ShardUnavailableError as group:`。这个子句执行几次？`group.exceptions` 里有几个异常？`try` 语句结束后会怎样？

   <details markdown="1"><summary>答案</summary>

   执行一次，`group.exceptions` 里有 shard-0、shard-1 两个异常（`as` 绑定的是拆出来的组，不是逐个异常）。`KeyError('shard-3')` 没被认领，`try` 语句结束时以 `ExceptionGroup(原 message, [KeyError('shard-3')])` 的形式继续往外抛。

   </details>

7. 两个 rank 训练，rank 0 在 step 1 抛了异常，被 `except` 接住后只写了日志。rank 0 的下一次 all-reduce 和 rank 1 的哪一步相加？会报错吗？

   <details markdown="1"><summary>答案</summary>

   rank 0 的 step 2 和 rank 1 的 step 1 相加，不会报错，因为 all-reduce 按调用的先后配对。要等到最后 rank 0 少调用一次，rank 1 才会超时报错。

   </details>

[^q0]: **路径**：解释器沿当前帧的 `f_back` 链向上找匹配的 `except`，每经过一帧把它记进 `__traceback__`；每离开一帧，先执行这一帧里活动的 `finally` 和 `__exit__`，`__exit__` 返回真值则传播到此为止。一直没人接住时，主线程打印 traceback 后以非零状态退出，子线程由 `threading.excepthook` 打印后结束（[第二章](#二try-结构与传播路径)）。**安全的处理方式**：业务代码只捕获 `Exception`（[第三章](#三baseexception-层级)）；在公共接口处把底层异常翻译成调用方能决策的类型，并用 `from exc` 保留根因（[第四章](#四自定义异常与错误边界)、[第五章](#五异常链from-exc-与-from-none)）；能处理就恢复到一致状态，不能处理就用裸 `raise` 重抛，日志不是处理（[第六章](#六记录并重抛raise-与-raise-exc-的区别)）。

[^q1]: **拿到的是什么**：`TaskGroup` 等全部子任务结束后，把所有非取消的异常装进一个 `ExceptionGroup` 抛出；它是 `Exception` 的子类，但不是任何成员类型的子类，`except ShardError:` 接不住（`KeyboardInterrupt`、`SystemExit` 例外，原样抛出）。**按类型分别处理**：`except* T` 对组做 `split(T)`，匹配部分装成组绑定到 `as` 名字，每个子句最多执行一次，剩余部分交给下一个子句，全部走完还剩的在 `try` 结束时继续往外抛；子句里再抛的异常与剩余部分合并成新组。**翻译成一个**：在错误边界用普通 `except ExceptionGroup as eg` 接住，`eg.split(ShardError)` 分出认识与不认识的部分，有不认识的就裸 `raise`，否则 `raise CheckpointLoadError(...) from eg`，整组留在 `__cause__` 里（[第七章](#七一组异常exceptiongroup-与-except)）。
