---
layout: post
series: python-for-ai-infra
title: Python 在 AI-Infra（15）：内存管理与优化
subtitle: Python Memory Management and Optimization
tags: [Python]
catalog: true
updated: 2026-12-31
date: 2026-01-30
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.14.0 发布于本文日期之后。

一个 embedding 服务上线后，进程的常驻内存（RSS）每小时稳定上涨约 300 MB，三天后被 OOM killer 杀掉。值班的人打开 `tracemalloc`（标准库里记录 Python 内存分配的工具），它记录到的只涨了 20 MB。

> **剩下的 280 MB 在哪？[^q0] 一块内存为什么该释放却没有释放，或者释放了 RSS 却不降？[^q1]**

## 一、总览

要回答这两个问题，得先知道内存从哪来、什么时候还。本文顺着一块内存的一生来讲：一个对象有多大，它什么时候被释放，什么东西会让它一直活着，哪些操作会悄悄多出一份，释放之后内存又留在了谁手里。最后用这些知识把开头那 280 MB 一项一项找出来。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一块内存怎么来、怎么还，还不回来时怎么查
flowchart TB
    subgraph LIFE["占用与释放（第二到四章）"]
        direction TB
        C2["<b>一个对象占多少内存（第二章）</b><br/>• 名字只是引用<br/>• 一百万个数的两种存法<br/>• 三个字段的四种存法"]
        C3["<b>对象什么时候释放（第三章）</b><br/>• 引用计数归零就释放<br/>• 循环引用等循环 GC"]
        C4["<b>谁让对象一直活着（第四章）</b><br/>• 没有上限的缓存<br/>• 闭包、失败的 Task"]
        C2 -->|"占了内存，什么时候还"| C3
        C3 -->|"引用不断就不还"| C4
    end
    subgraph COPY["多出来的那一份（第五、六章）"]
        direction TB
        C5["<b>复制还是共享（第五章）</b><br/>• 浅拷贝与切片<br/>• 视图会钉住大数组<br/>• ndarray 与 Tensor"]
        C6["<b>一次请求的峰值账（第六章）</b><br/>• 逐步记账<br/>• 从账里找该改的地方"]
        C5 -->|"把每一份加起来"| C6
    end
    subgraph FIND["还不回来时怎么查（第七到九章）"]
        direction TB
        C7["<b>释放之后内存去了哪里（第七章）</b><br/>• pymalloc、glibc<br/>• 显存缓存池"]
        C8["<b>先分位置和状态（第八章）</b><br/>• 一张二维表<br/>• 每一格用什么工具"]
        C9["<b>找回那 280 MB（第九章）</b><br/>• 从症状走到一行代码<br/>• 修好，再测一次"]
        C7 -->|"位置和状态决定用哪个工具"| C8
        C8 -->|"用在开头的服务上"| C9
    end
    C4 -->|"哪些是多余的副本"| C5
    C6 -->|"用完之后回到哪里"| C7
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef b fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef c fill:#fff3e0,stroke:#ef6c00,color:#222
    class C2,C3,C4 a
    class C5,C6 b
    class C7,C8,C9 c
```

**说明**：

- **对象大小**：同样的数据，存法不同，占用可以差三倍到八倍（[第二章](#二一个对象占多少内存)）。
- **什么时候释放**：没有人引用时立刻释放；互相引用的对象要等循环 GC（[第三章](#三对象什么时候释放)）。
- **谁让它活着**：缓存、闭包、失败的 Task 都可能一直拿着一个大对象（[第四章](#四谁让对象一直活着)）。
- **复制还是共享**：哪些写法会多出一份数据，哪些写法省了复制却延长了寿命（[第五章](#五复制还是共享)）。
- **峰值账**：把一次请求里同时存活的每一份加起来，4 MB 的数据峰值能到 82 MB（[第六章](#六一次请求的峰值账)）。
- **释放之后**：内存可能还留在 pymalloc、glibc 或显存缓存池里（[第七章](#七释放之后内存去了哪里)）。
- **怎么查**：先判断内存在哪个位置、是什么状态，再选工具（[第八章](#八排查先分位置和状态)）。
- **280 MB**：用一个能运行的最小服务重现问题，找到持有者，改掉，再测一次（[第九章](#九找回那-280-mb)）。

### 1. 本文的章节安排

| 章 | 主题 | 小节 |
|---|---|---|
| 二 | 一个对象占多少内存 | 1 名字、引用和对象<br/>2 一百万个数的两种存法<br/>3 同样三个字段的四种存法 |
| 三 | 对象什么时候释放 | 1 引用计数归零就释放<br/>2 循环 GC 怎样判断不可达<br/>3 循环 GC 什么时候运行<br/>4 不要靠 `__del__` 释放资源 |
| 四 | 谁让对象一直活着 | 1 没有上限的缓存<br/>2 闭包捕获的变量<br/>3 失败的 Task<br/>4 弱引用：只看不拿 |
| 五 | 复制还是共享 | 1 赋值、浅拷贝与深拷贝<br/>2 切片：列表复制，数组共享<br/>3 小视图钉住大数组<br/>4 memoryview：不复制地读字节<br/>5 ndarray 与 Tensor 之间 |
| 六 | 一次请求的峰值账 | 1 逐步记账<br/>2 从账里找该改的地方<br/>3 输出从 GPU 回来 |
| 七 | 释放之后内存去了哪里 | 1 三块内存<br/>2 pymalloc 留着的 arena<br/>3 glibc 留着的块<br/>4 显存缓存池 |
| 八 | 排查：先分位置和状态 | 1 一张二维表<br/>2 四种读数各量哪一段<br/>3 看差值的走势<br/>4 tracemalloc：哪一行分配的<br/>5 memray：活跃的还是已释放的<br/>6 分配器留了多少<br/>7 判别流程 |
| 九 | 找回那 280 MB | 1 最小的重现<br/>2 差值在涨<br/>3 heap 跟着涨<br/>4 谁分配的，谁拿着<br/>5 加上字节限额<br/>6 清空缓存，RSS 为什么没有回去 |
| 十 | 附：Java 与 Python 内存管理对照 | |
| 十一 | 本文小结 | |
| 十二 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、一个对象占多少内存

对象布局、GC 和分配器都是 CPython 的实现细节。本文以 **64 位、带 GIL 的 CPython 3.12** 为准，输出也在这个版本上得到。

### 1. 名字、引用和对象

```python title="两个名字，一个列表"
a = [1, 2, 3]
b = a

b.append(4)
print(a)                       # [1, 2, 3, 4]
print(a is b)                  # True
```

`b = a` 没有创建第二个列表，只是让名字 `b` 也指向它。对象上记着有多少个引用指向自己，叫**引用计数**，这时是 2。所以看内存不能数变量名，要看有几个对象、谁引用着它们。

> [!NOTE] 为什么 257 is 257 有时是 True
> CPython 预先创建了 −5 到 256 的整数，反复使用；编译器也可能把同一段代码里的相同常量合并成一个对象。`int("257") is int("257")` 得到 False，写成字面量又可能得到 True。这些都是实现细节：比较数值用 `==`，`is` 只用来判断 `None` 这类单例。

### 2. 一百万个数的两种存法

Python 的一个 `float` 是完整的对象：除了 8 字节的数值，还带着引用计数和类型指针，一共 24 字节。列表里存的是指向这些对象的引用。NumPy 数组则把数值紧挨着放在一块缓冲区里：

```python title="列表与数组"
import numpy as np

values = [float(i) for i in range(1_000_000)]
array = np.arange(1_000_000, dtype=np.float32)
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一百万个数的两种存法：list 里的指针 + 独立 float 对象，对比 ndarray 的一块连续缓冲区
flowchart TB
    subgraph L["list：values = [float(i) for i in range(1_000_000)]"]
        direction TB
        LH["<b>list 对象</b><br/>对象头 + 长度 + ob_item 指针"] --> LP["<b>指针数组 ob_item</b><br/>每格 8 B × 1,000,000 ≈ 8 MB"]
        LP --> F0["<b>float 对象 0.0</b><br/>• ob_refcnt 8 B<br/>• ob_type 8 B<br/>• 数值 8 B<br/>• 共 24 B"]
        LP --> F1["<b>float 对象 1.0</b><br/>24 B"]
        LP --> FN["……共 1,000,000 个，≈ 24 MB"]
    end
    subgraph A["ndarray：np.arange(1_000_000, dtype=np.float32)"]
        direction TB
        AH["<b>ndarray 对象</b><br/>• shape<br/>• strides<br/>• dtype<br/>• data 指针"] --> AB["<b>一块连续缓冲区</b><br/>• #91;0.0#93;#91;1.0#93;#91;2.0#93;…<br/>• 每个 4 B × 1,000,000 = 4 MB"]
    end
    L ~~~ A
```

左边约 32 MB（8 MB 引用加 24 MB 对象），右边 4 MB，相差八倍。大批规则的数值应该放进数组；请求元数据、配置这类字段各不相同的数据，用 Python 容器更合适。

> [!NOTE] sys.getsizeof 只算一层
> `sys.getsizeof([[1, 2, 3], [4, 5, 6]])` 得到 72，只有外层列表自己：对象头加两个引用。它不会往里走。NumPy 数组如果拥有数据，会把数据算进去；视图只算自己的描述信息。所以它适合看单个对象，不适合统计一个复杂结构一共占多少。

> [!NOTE] 与 Java 对照：对象数组与原语数组
> Java 的 `double[]` 把数值连续存放，`Double[]` 存的是装箱对象的引用。Python 的 `list[float]` 接近后一种；类型注解不会改变它的存法。

### 3. 同样三个字段的四种存法

一个请求上下文有三个字段：`request_id`、`model_name`、`deadline`。它可以是字典、普通类、`NamedTuple`，或者带 `slots` 的数据类：

```python title="带 slots 的数据类"
from dataclasses import dataclass


@dataclass(slots=True)
class RequestContext:
    request_id: str
    model_name: str
    deadline: float
```

各创建 10 万个实例，用 `tracemalloc` 取平均，每个实例占用如下：

![同样三个字段的四种存法各占多少字节](/img/in-post/python-memory-management-and-optimization-four-layouts.svg)

**说明**：

- **字典最大**：每个字典都带一张自己的哈希表，键名的引用也要各存一份。
- **普通类**把属性名存在类上，实例只存值。但只要访问过一次 `obj.__dict__`（例如调用 `vars(obj)`），Python 就会给它建一个真正的字典，88 字节变成 152 字节。
- **`slots` 类**把字段放在固定位置，没有 `__dict__`，也就不能随便添加新属性。

省下来的量要乘以对象数：十万个实例，字典和 `slots` 类相差约 13 MB。只有几十个对象时，选哪种都一样。

> [!WARNING] slots 的两个坑
> - **父类没有 `__slots__`，子类就仍然有 `__dict__`**，反过来也一样，省不下来。整条继承链都要声明。
> - **默认不能被弱引用**：`weakref.ref(obj)` 报 `TypeError: cannot create weak reference to 'RequestContext' object`。需要时写 `@dataclass(slots=True, weakref_slot=True)`。

`__slots__` 在类上是怎样实现的，见[《对象模型与协议》](/python-object-model-and-protocols.html)；数据类和 Pydantic 怎么选，见[《数据契约设计》的选型一章](/python-data-contract-design-dataclass-pydantic-and-settings.html#七选型边界校验一次内部自由传递)。

## 三、对象什么时候释放

### 1. 引用计数归零就释放

```python title="引用计数的增减"
import sys

a = [1, 2, 3]
print(sys.getrefcount(a))      # 2：名字 a，加上传给 getrefcount 的参数

b = a
print(sys.getrefcount(a))      # 3

del b
print(sys.getrefcount(a))      # 2
```

`del b` 删掉的是名字 `b`，不是列表。最后一个引用消失时，计数归零，对象立刻销毁。这也是为什么一个大张量离开函数后马上就被释放，不用等 GC。

> [!NOTE] 这是 CPython 的行为
> 语言本身不保证立刻释放，PyPy 和不带 GIL 的 CPython 都可能延后。文件、连接这类外部资源要用 `with` 或 `close()`。

引用计数有一种情况处理不了：

```python title="两个 Node 互相引用"
class Node:
    def __init__(self):
        self.ref = None


a = Node()
b = Node()
a.ref = b
b.ref = a

del a
del b
```

两个名字都删掉了，再也没有办法访问这两个对象，但它们互相引用着，计数都是 1，永远归不了零。

### 2. 循环 GC 怎样判断不可达

处理这种情况的是**循环 GC**。它跟踪列表、字典、普通实例这些能引用别人的对象，隔一段时间检查一批。

回收一代时，GC 怎么知道上一节那两个 `Node` 已经不可达？它不从「根」出发找，而是只看这一代里的容器对象（回收第 1、2 代时，更年轻的代先并进来一起扫）：先把每个对象的 `ob_refcnt` 复制一份，再减去**来自这一组对象内部**的引用。减完还大于零，说明有组外的引用（某个变量、别的代的对象）指着它，它和从它出发能到达的对象都活着；减到零、又没有活着的对象指向它，就是不可达的垃圾（CPython 的 `gcmodule.c` 里对应 `update_refs` → `subtract_refs` → `move_unreachable`）。用上一节的例子算一遍：

| 情形 | 对象 | `ob_refcnt` | 来自组内的引用 | 相减后 | 结论 |
|---|---|---:|---:|---:|---|
| `del a`、`del b` 之后 | Node A | 1（`B.ref`） | 1 | 0 | 不可达 |
| ^^ | Node B | 1（`A.ref`） | 1 | 0 | 不可达，两个一起回收 |
| 只执行了 `del a` | Node A | 1（`B.ref`） | 1 | 0 | 从存活的 B 可达，存活 |
| ^^ | Node B | 2（名字 `b` + `A.ref`） | 1 | 1 | 有外部引用，存活 |

Table: 循环 GC 用「引用计数减组内引用」判断两个互相引用的 Node 是否可达

第二种情形里 A 在链表上排在 B 前面，相减后又是 0，`move_unreachable` 先把它挪进 unreachable；扫到 B 时顺着 `B.ref` 才把它挪回来（CPython 3.12.12，`Modules/gcmodule.c`）。

{% include anim.html name="python-memory-management-and-optimization-gc-steps" title="两个互相引用的 Node 经 update_refs、subtract_refs、move_unreachable 判定可达性的逐步演示（缩小为 young 链表里只有 A、B 两个对象）" %}

### 3. 循环 GC 什么时候运行

被跟踪的对象分三代。新对象在第 0 代；一次回收后还活着，就移到下一代。第 0 代回收得最频繁，第 2 代最少。

```python title="各代的阈值"
import gc

print(gc.get_threshold())      # (700, 10, 10)
```

- 第一个数：新增的被跟踪对象比释放的多出 700 个，就回收第 0 代。它数的是**对象个数**，不看占用多少字节。
- 后两个数：低一代回收大约 10 次，才轮到高一代。第 2 代还有额外条件，不会每次都做全量扫描。

扫描的时间和存活的对象数成正比，扫描期间不执行你的代码。一个加载好模型的服务里有几十万个配置、模块对象，每次第 2 代回收都要重新扫一遍，延迟上就会出现尖刺。

vLLM 的做法是：启动和预热完成后，先回收一次，再把现有的对象**冻结**，以后的回收都跳过它们。

```python title="vLLM v0.35.0 的 vllm/utils/gc_utils.py（省略注释）"
def freeze_gc_heap() -> None:
    gc.collect()
    gc.collect(0)
    gc.freeze()
```

`gc.freeze()` 没有关掉 GC，新对象照常回收，只是启动时创建的那些不再参与扫描。

> [!NOTE] 换版本要重新看 GC 参数
> 3.14.0 到 3.14.4 用过增量式的 GC，去掉了中间一代；从 3.14.5 起又换回分代的做法。调过阈值的服务升级 Python 时，要对照新版本的[文档](https://docs.python.org/3.14/library/gc.html)再看一遍。

> [!NOTE] 与 Java 对照：GC 只是补充
> Java 靠可达性 GC 回收所有对象。CPython 的大部分对象由引用计数当场释放，循环 GC 只处理互相引用的那一小部分。

### 4. 不要靠 `__del__` 释放资源

`__del__` 在对象销毁前调用，看起来适合用来清理资源。问题是不知道它什么时候执行：对象在循环引用里，就要等下一次 GC；如果拖到解释器退出，它用到的模块变量可能已经没有了。

资源用 `with` 管理。实在需要兜底时，用 `weakref.finalize`：

```python title="用 weakref.finalize 兜底"
import weakref


class Resource:
    def __init__(self, name):
        self.name = name
        self._finalizer = weakref.finalize(self, Resource._cleanup, name)

    @staticmethod
    def _cleanup(name):
        print(f"releasing {name}")

    def close(self):
        self._finalizer()          # 主动清理；重复调用不会执行第二次
```

传给 `finalize` 的只能是清理要用的数据（这里是 `name`）。如果传了 `self` 或绑定方法 `self._cleanup`，清理器自己就引用着对象，对象永远不会被释放。

## 四、谁让对象一直活着

引用计数和循环 GC 只处理没人要的对象。服务里更常见的情况是：你以为没人要了，其实还有人拿着。

### 1. 没有上限的缓存

```python title="只进不出的缓存"
cache: dict[str, torch.Tensor] = {}


def remember(key: str, value: torch.Tensor) -> None:
    cache[key] = value
```

只要 `key` 一直有新的，它就一直长。`functools.lru_cache(maxsize=1024)` 能限制**条数**，但张量大小不一：1024 条可能是 14 MB，也可能是 14 GB。缓存张量要按**字节数**限额：

```python title="按字节数限额的 LRU 缓存"
from collections import OrderedDict

import torch


class ByteLRU:
    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.used = 0
        self._items: OrderedDict[str, torch.Tensor] = OrderedDict()

    def get(self, key: str) -> torch.Tensor | None:
        value = self._items.get(key)
        if value is not None:
            self._items.move_to_end(key)           # 刚用过，移到末尾
        return value

    def put(self, key: str, value: torch.Tensor) -> None:
        old = self._items.pop(key, None)
        if old is not None:
            self.used -= old.nbytes
        self._items[key] = value
        self.used += value.nbytes
        while self.used > self.max_bytes:
            _, evicted = self._items.popitem(last=False)   # 淘汰最久没用的
            self.used -= evicted.nbytes
```

这个类没有加锁，多个线程一起用时要自己加。`nbytes` 是张量看起来的大小；如果放进来的是一个大张量的视图，实际占住的内存会多得多，要先 `clone()`，原因见[第五章第 3 节](#3-小视图钉住大数组)。

### 2. 闭包捕获的变量

```python title="handler 拿着 large_model"
def create_handler(large_model):
    def handler(request):
        return large_model.predict(request)

    return handler
```

只要 `handler` 还在，模型就不会释放。这里是有意的；容易出错的是顺手捕获：给一个请求注册回调，闭包里用到了 `request.id`，却把带着输入张量的整个 `request` 都留住了。先取出 `request_id = request.id`，闭包里只用它。

闭包怎样保存变量，见[《作用域与闭包》](/python-scopes-and-closures.html)。

### 3. 失败的 Task

为了事后分析，把失败的 Task 存进一个列表，也会把请求的数据一起留下。原因是异常带着 traceback，traceback 里有出错时的栈帧，栈帧里有当时的局部变量：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：失败任务沿异常与 traceback 保留请求缓冲区的路径
flowchart TB
    H["长期存活的 history 容器"] --> T["失败 Task / Future"]
    T --> E["保存的异常对象"]
    E --> B["traceback"]
    B --> F["<b>执行帧的局部变量</b><br/>• payload<br/>• array<br/>• tensor"]
    F --> S["原生 Storage / 大缓冲区"]
    C["GC 看到从 history 可达"] -. "仍然存活，不能回收" .-> T
```

用弱引用观察一下。弱引用能看到对象是否还在，但不会让它活着：

```python title="留着 Task，就留着它的局部变量"
import asyncio
import gc
import weakref

import numpy as np

history = []
probe = []


async def predict() -> None:
    array = np.ones(1_000_000, dtype=np.float32)
    probe.append(weakref.ref(array))           # 只观察，不延长寿命
    raise RuntimeError("model failed")


async def main() -> None:
    task = asyncio.create_task(predict())
    await asyncio.wait([task])
    history.append(task)


asyncio.run(main())
gc.collect()
print("留着 Task：", probe[0]() is not None)

history[0] = repr(history[0].exception())      # 只留一句错误摘要
gc.collect()
print("只留摘要：", probe[0]() is not None, history)
```

```text title="换成摘要后，4 MB 的数组才释放"
留着 Task： True
只留摘要： False ["RuntimeError('model failed')"]
```

`gc.collect()` 帮不上忙：从 `history` 出发能走到数组，它就不是垃圾。要留错误信息，就留字符串。

`except ... as error` 里的 `error` 在离开 `except` 时会自动删除，不会造成这个问题；另外存到别处才会。Task 的生命周期见[《并发、异步与任务协作（中）》](/python-concurrency-asyncio.html)。

### 4. 弱引用：只看不拿

有时需要一张表记录「现在有哪些模型」，但不希望这张表让模型一直活着。`WeakValueDictionary` 就是这样的表：

```python title="登记，但不持有"
import weakref


class Model: ...


model = Model()
registry = weakref.WeakValueDictionary()
registry["default"] = model

print(list(registry))          # ['default']
del model
print(list(registry))          # []
```

最后一个普通引用消失，条目自己就没了。它不能当缓存用：缓存需要有人拿着数据，弱引用恰好不拿。

> [!NOTE] 与 Java 对照：弱的是值还是键
> `WeakValueDictionary` 弱引用的是值，Java 的 `WeakHashMap` 弱引用的是键，不能直接对应。

## 五、复制还是共享

内存变多还有一个原因：同一份数据存了好几份。这一章逐个看哪些写法会复制。

### 1. 赋值、浅拷贝与深拷贝

```python title="浅拷贝只复制最外层"
config = {
    "limits": {"max_tokens": 1024},
    "vocab": ["<s>", "</s>", "hello"],         # 真实词表有十几万项
}

backup = config.copy()
backup["limits"]["max_tokens"] = 2048
print(config["limits"]["max_tokens"])          # 2048，原配置也变了
```

`copy()` 新建了外层字典，里面的 `limits` 还是同一个。`copy.deepcopy()` 能彻底分开，但会把 `vocab` 也整个复制一遍。只想改一个字段时，沿着要改的路径重建就行：

```python title="只重建要改的那条路径"
new_config = {
    **config,
    "limits": {**config["limits"], "max_tokens": 4096},
}
```

| 写法 | 外层字典 | `limits` | `vocab` | 改 `limits` 会影响原配置吗 |
|---|---|---|---|---|
| `backup = config` | 共享 | 共享 | 共享 | 会 |
| `config.copy()` | 新建 | 共享 | 共享 | 会 |
| `copy.deepcopy(config)` | 新建 | 新建 | 新建 | 不会 |
| 重建要改的路径 | 新建 | 新建 | 共享 | 不会 |

Table: 四种写法各复制了哪一层

> [!NOTE] deepcopy 不是每样都复制
> 字符串、整数这类不可变对象会直接共享；类也可以用 `__deepcopy__` 自己决定怎么复制。对象里有锁或文件句柄时，`deepcopy` 会直接报错。

### 2. 切片：列表复制，数组共享

```python title="同样的切片，两种结果"
items = list(range(10))
part = items[2:6]
part[0] = 100
print(items[2])                # 2：列表切片是新列表

array = np.arange(10)
view = array[2:6]
view[0] = 100
print(array[2])                # 100：数组切片是视图，共用一块数据
```

列表切片会新建一个列表，把引用复制过去（元素对象仍然共享）。只想遍历一段时，用 `itertools.islice(items, 2, 6)`，不会建新列表。

NumPy 的基本切片返回**视图**：一个新的数组对象，指向原来的数据。但不是所有下标都这样，用 `np.shares_memory` 可以直接检查：

| 写法 | 和 `a` 共用数据吗 |
|---|---|
| `a[1:]`、`a.T` | 共用 |
| `a[a > 3]`（布尔掩码）、`a[[0, 2]]`（下标列表） | 复制 |
| `a.astype(np.float32)`，类型本来就相同 | 复制 |
| `a.astype(np.float32, copy=False)`、`np.asarray(a, dtype=np.float32)` | 类型相同就共用，不同就复制 |

Table: 常见写法是否复制，a 是 3×4 的 float32 数组

转置之所以不用复制，是因为数组记着每一维前进一格要跳过多少字节，叫**步长**。`a` 的步长是 `(16, 4)`，`a.T` 只是把它换成 `(4, 16)`，数据一个字节都没动。代价是按行读 `a.T` 时，数据在内存里不再挨着；有些底层接口要求连续，会再复制一份。用 `np.ascontiguousarray` 可以自己决定在哪里复制。

### 3. 小视图钉住大数组

```python title="10 个元素，留住 400 MB"
large = np.ones(100_000_000, dtype=np.float32)
small = large[:10]
del large
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：小视图通过所有权链保留大缓冲区，复制后才能独立存活
flowchart TB
    A["名字 large"] --> O["拥有数据的 ndarray"]
    V["<b>small</b><br/>10 个元素的元数据"] -- "base / 所有权链" --> O
    O --> B["<b>大缓冲区</b><br/>100,000,000 个 float32"]
    V -- ".copy()" --> C["<b>small_copy 的独立缓冲区</b><br/>只有 10 个 float32"]
    D["del large"] -. "只断开这个名字" .-> A
```

`small.nbytes` 只有 40，但它引用着原来的数组。实测这段代码的 RSS：

| 步骤 | RSS 增量（MiB） |
|---|---:|
| 创建 `large` | 381 |
| `del large`，`small` 还在 | 381 |
| `small = small.copy()` | 0 |

Table: 小视图还在，大数组就不会释放

要长期保留一小段数据，就复制出来，再放掉视图。省一次复制，换来的可能是几百 MB 一直不放。

> [!NOTE] 用 np.zeros 试，RSS 不会涨
> `np.zeros` 向系统要的是还没有真正分配的内存页，写入时才占用物理内存。所以上面用的是 `np.ones`。

### 4. memoryview：不复制地读字节

`bytes` 切片会复制。解析大块二进制输入时，可以用 `memoryview` 建立视图：

```python title="从一块缓冲区里直接解析字段"
import struct

data = bytearray(b"\x01\x00\x00\x00\x00\x00\x80\x3f")
view = memoryview(data)

version, score = struct.unpack_from("<if", view)
print(version, score)          # 1 1.0
tail = view[4:]                # 仍然是视图，没有复制
```

视图还在的时候，不能改变 `bytearray` 的长度，否则视图会指向错误的地方。边接收边解析时最容易碰到：

```python title="视图没有释放，append 会报错"
try:
    data.append(0)
except BufferError as error:
    print(error)               # Existing exports of data: object cannot be re-sized

tail.release()
view.release()
data.append(0)                 # 现在可以了
```

### 5. ndarray 与 Tensor 之间

| 写法 | 结果 |
|---|---|
| `torch.from_numpy(array)` | 共享。步长不连续（如 `array.T`）也可以；负步长（`array[::-1]`）报 `ValueError` |
| `torch.tensor(array)` | 总是复制，类型相同也复制 |
| `tensor.numpy()` | 共享。要求在 CPU 上、不需要梯度，否则报错 |
| `tensor[::2]`、`tensor.detach()` | 共享 |
| `tensor.clone()` | 复制 |
| `tensor.contiguous()` | 已经连续就返回原对象，否则复制 |
| `tensor.cpu()` | 已经在 CPU 上就返回原对象，在 GPU 上则复制到主机内存 |
| `array.tolist()`、`tensor.tolist()` | 每个数都变成一个 Python 对象 |

Table: NumPy 与 PyTorch 之间哪些操作共享数据

共享意味着两边同时能看到修改，也意味着一边还在，数据就不会释放：张量引用着数组，数组引用着缓冲区。

> [!NOTE] 送到 GPU 时，两种写法复制次数相同
> 常有人建议把 `torch.tensor(array, device="cuda")` 改成 `torch.from_numpy(array).to("cuda")` 来少一次复制。PyTorch v2.14.0 的 `torch.tensor` 内部就是先共享这块数据，再直接复制到目标设备（`torch/csrc/utils/tensor_new.cpp`）。类型相同时，两种写法都只有一次从主机到 GPU 的复制。

## 六、一次请求的峰值账

### 1. 逐步记账

内存限制卡的是**峰值**：同一时刻还活着的所有数据加起来。看一个接收数值列表、返回数值列表的请求，输入一百万个数：

```python title="列表 → 数组 → 张量 → 列表"
def predict(body: bytes) -> str:
    payload = json.loads(body)
    array = np.array(payload["values"], dtype=np.float32)
    output = model(torch.from_numpy(array))
    return json.dumps(output.tolist())
```

![一次请求每一步同时存活的内存](/img/in-post/python-memory-management-and-optimization-peak-steps.svg)

**说明**：

- 数据本身只有 4 MB（一百万个 `float32`），峰值却有 82 MB。
- 大头是两份 Python 列表，每份约 32 MB，正是[第二章](#2-一百万个数的两种存法)算过的 8 MB 引用加 24 MB 对象。
- `from_numpy` 共享数据，这一步没有增加。
- 输入列表到函数返回才释放，因为 `payload` 这个名字还在。

输出张量的 4 MB 按大小计算（`tracemalloc` 看不到），其余是 `tracemalloc` 的实测；请求体原文的约 10 MB 没有算进来。这是一个请求的量，十个请求同时到，就要按 820 MB 准备。

### 2. 从账里找该改的地方

账算清楚了，就知道该动哪里：

```python title="改法一：转完就放掉输入列表"
def predict(body: bytes) -> str:
    array = np.array(json.loads(body)["values"], dtype=np.float32)
    output = model(torch.from_numpy(array))
    return json.dumps(output.tolist())
```

没有名字指着解析结果，`np.array` 一返回，32 MB 就释放了。

```python title="改法二：输入输出都用二进制"
def predict(body: bytes) -> bytes:
    array = np.frombuffer(body, dtype=np.float32).copy()
    output = model(torch.from_numpy(array))
    return output.numpy().tobytes()
```

`np.frombuffer` 得到的数组是只读的，`copy()` 一份让张量可以安全写入。

| 写法 | `tracemalloc` 峰值（MB） | 加上输出张量的 4 MB |
|---|---:|---:|
| 原来的写法 | 80.0 | 84.0 |
| 转完就放掉输入列表 | 47.5 | 51.5 |
| 二进制输入输出 | 4.0 | 8.0 |

Table: 三种写法的峰值，一百万个数

原来的写法比图里多出约 2 MB，是 `json.dumps` 拼接字符串时的临时内存。

改法一只删了一个变量名，峰值就少了近四成。改法二要改协议，客户端也得跟着改。输出只有几十个数时，继续用 JSON 就好。

### 3. 输出从 GPU 回来

用 GPU 推理时，输出要多走两步：

```python title="三步各做了什么"
cpu_tensor = output.cpu()      # 复制到主机内存，多 4 MB
array = cpu_tensor.numpy()     # 共享，不增加
values = array.tolist()        # 一百万个 Python 对象，多 32 MB
```

`print(output.tolist())` 这样的调试语句会把整个张量搬回来，再变成 Python 对象。只想看几个数，先在 GPU 上切片：`output.flatten()[:8].tolist()`。

> [!NOTE] 推理时别留下计算图
> 不加 `torch.inference_mode()` 时，输出会引用着反向传播要用的中间结果，这些显存要等输出释放才能释放。`model.eval()` 只切换 dropout 这类层的行为，不能代替它。

## 七、释放之后内存去了哪里

引用计数归零，对象销毁了，可是 `top` 里的 RSS 没有降。这一章讲清楚中间隔了什么。

### 1. 三块内存

Python 服务的内存分在三个地方，各有一个**分配器**负责发放和回收：

| 位置 | 存什么 | 由谁分配 | 算进 RSS 吗 |
|---|---|---|---|
| Python 小对象 | `int`、`str`、`dict` 等不超过 512 字节的分配 | pymalloc | 算 |
| CPU 原生缓冲区 | NumPy 数据、CPU 张量的数据、较大的 Python 分配 | C 库的 `malloc`，Linux 上通常是 glibc | 算 |
| 显存 | GPU 张量的数据 | PyTorch 的 CUDA 缓存分配器 | 不算 |

Table: 三块内存与各自的分配器

三个分配器有一个共同点：收回一块内存后，会先**留着**等下次用，因为向操作系统或 GPU 驱动申请内存很慢。留着的部分已经没有人用了，但 RSS 或 `nvidia-smi` 照样算它。

> [!NOTE] 与 Java 对照：回收和归还是两件事
> JVM 也一样：GC 回收对象之后，堆不一定缩小。能不能还给操作系统，要看整块空间是不是都空了，以及收集器的策略。

### 2. pymalloc 留着的 arena

pymalloc 把内存分成三层：

![pymalloc 的 Arena、Pool、Block 三层结构](/img/in-post/python-memory-management-and-optimization-pymalloc-layers.svg)

- **Arena**：1 MiB，一次向操作系统要一整块。
- **Pool**：16 KiB，一个 pool 只切一种大小的 block。
- **Block**：16、32、48……512 字节，每次分配拿一个。

这是 64 位 CPython 3.10 以后的大小，更早的版本是 256 KiB 和 4 KiB。图里橙色是 48 字节这一档，放大的是 Pool 1。

释放时一层一层往上收：block 空了可以再用，整个 pool 空了可以换一种大小，**整个 arena 都空了，才能还给操作系统**。

{% include anim.html name="python-memory-management-and-optimization-pymalloc-free-steps" title="释放一批 48 B 小对象时 block、pool、arena 逐级回收的逐步演示（缩小为 2 个 arena × 4 个 pool × 4 个 block，按 CPython 3.12.12 的 Objects/obmalloc.c）" %}

只要还剩少数几个对象，散落在各处，就能留住所有 arena。创建五百万个小对象，再只留下均匀分布的一千个：

```python title="一千个小对象能留住多少 arena"
objs = [object() for _ in range(5_000_000)]
keep = objs[::5000]            # 每 5000 个留 1 个
del objs
del keep
```

| 时刻 | arena 个数 | 正在使用的 block 合计 |
|---|---:|---:|
| 开始 | 3 | 2.0 MB |
| 创建五百万个 | 80 | 82.0 MB |
| 只剩一千个 | **80** | 2.0 MB |
| 全部释放 | 4 | 2.0 MB |

Table: sys._debugmallocstats() 在每一步的读数

第三行就是「看起来像泄漏」的样子：对象几乎都释放了，80 MiB 还占着。它们会被后面的小对象重复使用，所以不会一直涨。

> [!NOTE] 其他构建用别的分配器
> 不带 GIL 的 CPython 使用 mimalloc，没有这三层。普通构建也可以用环境变量 `PYTHONMALLOC=malloc` 关掉 pymalloc。

### 3. glibc 留着的块

NumPy 数组和 CPU 张量的数据不经过 pymalloc，直接找 C 库要。下面是 Linux 上 glibc 2.39 的行为，macOS 用的是另一套分配器。

- **多个 arena**：多线程程序里，glibc 让线程分散到多个 arena 上分配，减少锁争用。arena 个数的上限默认是 CPU 核数的 8 倍（64 位；`NARENAS_FROM_NCORES`），可以用环境变量 `MALLOC_ARENA_MAX` 设上限。主 arena 以外的每个 arena 按 64 MiB 一段向内核要地址空间（`HEAP_MAX_SIZE`），碰过的页才算进 RSS。
- **空闲块留在链表里**：`free` 之后，块回到所属 arena 的空闲链表等着复用。主堆只在堆顶有一段足够长的连续空闲时才自动缩小，夹在中间的空闲块不会自动还。这个长度默认是 128 KiB，会随下一条的阈值一起上调。
- **大块的门槛会上调**：不小于 128 KiB 的请求走 `mmap`，释放时立刻还给操作系统。但释放过一块更大的（最多 32 MiB）之后，glibc 会把门槛提高到这个大小，以后同样大小的请求改从 arena 分配，释放后就留下来了；堆顶收缩的长度也同时变成新门槛的两倍。几百 KB 到几十 MB 的张量正好落在这个区间。

注意这里的 arena 是 glibc 自己的，和 pymalloc 的 arena 只是同名。

### 4. 显存缓存池

`del tensor` 之后，显存回到 PyTorch 的缓存池，所以 `nvidia-smi` 的数字不会降。要看三个读数：

- `torch.cuda.memory_allocated()`：活着的张量占多少。
- `torch.cuda.memory_reserved()`：缓存池一共拿了多少，包括空闲的。
- `nvidia-smi`：在 reserved 之外，还有 CUDA 上下文和计算库自己的内存。

`torch.cuda.empty_cache()` 能把池里空闲的部分还给驱动，但不会释放活着的张量，通常也不会让当前进程多出可用的显存，主要在其他进程要用这块 GPU 时有意义。

如果 `memory_allocated()` 自己就一直在涨，那是有人拿着张量，回到[第四章](#四谁让对象一直活着)找。

## 八、排查：先分位置和状态

### 1. 一张二维表

内存在涨时，先回答两个问题：它在哪个位置？它是**活跃的**（有人拿着），还是**已释放未归还的**（分配器留着）？

| 位置 | 活跃：有人拿着 | 已释放未归还：分配器留着 |
|---|---|---|
| Python 小对象 | `tracemalloc` 快照、引用检查 | `sys._debugmallocstats()` 看空闲的 block 和 pool |
| CPU 原生缓冲区 | memray 的 heap 和原生调用栈 | `malloc_trim(0)` 前后的 RSS |
| 显存 | `memory_allocated()` | `memory_reserved()` 减去 `memory_allocated()` |

Table: 内存的位置与状态，以及每一格用什么看

左边一列要去代码里找是谁拿着；右边一列不是泄漏，要做的是降低峰值，或者调整分配器。弄反了，就会在代码里找一个不存在的泄漏，或者用分配器参数去掩盖一个真实的引用。

### 2. 四种读数各量哪一段

![进程 RSS 的分层与 tracemalloc、memray、RSS 各自覆盖的范围](/img/in-post/python-memory-management-and-optimization-rss-layers.svg)

**说明**：

- **`tracemalloc`**：经 Python 接口分配的、还活着的内存，加上 NumPy 主动登记的数据。它看不到 PyTorch 张量的数据，也看不到分配器留着的部分。启动它之前就存在的内存不会补记。
- **memray 的 heap**：memray 拦截的是 `malloc`、`mmap` 这一层，heap 是分配了还没释放的总量。[memray](https://bloomberg.github.io/memray/) 是 Bloomberg 开源的内存分析工具，本文用 1.21.0。
- **pymalloc 在 heap 里按整个 arena 计算**：它一次要 1 MiB，不管里面的 block 有没有在用。用 `PYTHONMALLOC=malloc` 运行，就能看到每个 Python 对象自己的分配。
- **RSS**：以上都算，再加上分配器留着的块、线程栈、共享库。
- **显存不在 RSS 里**，单独看。

在 Linux x86_64 和 macOS 上，PyTorch 的 CPU 张量由 `posix_memalign` 分配、`free` 释放（v2.14.0 `c10/core/impl/alloc_cpu.cpp`），所以进 memray 的 heap，不进 `tracemalloc`。Linux aarch64 的构建默认用 mimalloc，和 glibc 有关的手段对这些张量不起作用。

### 3. 看差值的走势

第一步是把 RSS 和 `tracemalloc` 放在一起记录：

```python title="每 1000 个请求记一行（Linux）"
import logging
import tracemalloc

log = logging.getLogger("mem")


def rss_bytes() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS not found")


tracemalloc.start()


def on_request_done(n: int) -> None:
    if n % 1000 == 0:
        traced, _peak = tracemalloc.get_traced_memory()
        rss = rss_bytes()
        log.info("requests=%d rss=%d traced=%d gap=%d", n, rss, traced, rss - traced)
```

- **`traced` 跟着涨**：Python 这一侧有人拿着，看下一节。
- **`gap` 一直涨**：在原生缓冲区或分配器里，用 memray。
- **涨一段就走平**：分配器留着的空间在重复使用，或者缓存到了上限，不用处理。

`tracemalloc` 会让分配变慢、多占内存，在压测环境里开，线上不要常开。macOS 没有 `/proc`，可以用 `psutil.Process().memory_info().rss`。

### 4. tracemalloc：哪一行分配的

```python title="前后两次快照相减"
before = tracemalloc.take_snapshot()

# 处理一批请求

after = tracemalloc.take_snapshot()
for stat in after.compare_to(before, "lineno")[:10]:
    print(stat)                # 文件、行号、增加了多少字节、多少个
```

它告诉你在哪一行**分配**，但没有说是谁**拿着**。找持有者用 `gc.get_referrers(obj)`，它返回直接引用 `obj` 的容器，[第九章第 4 节](#4-谁分配的谁拿着)有例子。引用关系复杂时，第三方库 `objgraph` 可以画成图。

### 5. memray：活跃的还是已释放的

```bash title="记录与出报告"
# 从头运行；--native 同时记录 C/C++ 调用栈
memray run --native -o serve.bin serve.py

# 附加到已经在运行的进程（需要 gdb 或 lldb，以及调试权限）
memray attach --native -o serve.bin <pid>

# 火焰图；页面顶部画出 heap 和 resident 两条线
memray flamegraph serve.bin
```

火焰图报告顶部有两条线，heap 是活跃的分配，resident 就是 RSS：

- **两条一起涨**：有人拿着。看火焰图里最宽的那条栈，是哪段代码要的内存。
- **heap 走平，resident 还在涨**：已经释放，分配器留着。

`memray` 支持 Linux 和 macOS，不支持 Windows。`--native` 的报告要在采集的那台机器上生成，因为要读取当时加载的动态库。`attach` 会往进程里注入代码，只在测试环境用。

> [!NOTE] 用 leaks 报告时要关掉 pymalloc
> `memray flamegraph --leaks` 只列出结束时还没释放的分配。pymalloc 留着的 arena 也会被列进去，所以要用 `PYTHONMALLOC=malloc` 运行程序。

### 6. 分配器留了多少

**1、pymalloc。** `sys._debugmallocstats()` 把统计打印到 stderr。对照三项：`arenas allocated current`（现在有几个 arena）、`bytes in allocated blocks`（在用的）、`bytes in available blocks` 和 `unused pools`（空闲的）。空闲的多，就是[第七章第 2 节](#2-pymalloc-留着的-arena)的情况。办法是减少峰值时的小对象，例如用数组代替列表。

**2、glibc。** 让它还一次，看 RSS 降多少：

```python title="malloc_trim 前后各读一次 RSS（仅 Linux / glibc）"
import ctypes

libc = ctypes.CDLL("libc.so.6")

before = rss_bytes()
released = libc.malloc_trim(0)     # 1 表示确实还了，0 表示没有能还的
print(f"released={released} dropped={before - rss_bytes()}")
```

降下来的量和 `gap` 的增量差不多，就说明是 glibc 留着的。处理办法有三种：

1. **限制 arena 个数**：启动前设 `MALLOC_ARENA_MAX=2`，空闲块集中起来更容易复用。代价是多个线程会争同一把锁。
2. **空闲时调用 `malloc_trim(0)`**：它要遍历所有 arena，不要放在处理请求的路径上。
3. **换分配器**：用 `LD_PRELOAD` 换成 jemalloc 或 tcmalloc。jemalloc 5.3.0 默认约 10 秒后把不用的页还给操作系统。

参数的含义见 [mallopt(3)](https://man7.org/linux/man-pages/man3/mallopt.3.html) 和 [malloc_trim(3)](https://man7.org/linux/man-pages/man3/malloc_trim.3.html)。

### 7. 判别流程

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：RSS 在涨时，怎样走到二维表里的某一格
flowchart TB
    S["<b>症状</b><br/>RSS 一直在涨"]
    T{"tracemalloc<br/>跟着涨？"}
    PO["<b>Python 对象，活跃</b><br/>• 快照对比找分配的行<br/>• 引用检查找持有者"]
    M{"memray 的 heap<br/>跟着涨？"}
    P{"增长的栈停在<br/>pymalloc 的 arena？"}
    PY["<b>Python 小对象，已释放未归还</b><br/>• sys._debugmallocstats 看空闲 block<br/>• 减少峰值时的小对象"]
    NA["<b>原生缓冲区，活跃</b><br/>• 原生调用栈找分配者<br/>• 引用检查找持有者"]
    TR{"malloc_trim(0) 后<br/>RSS 明显下降？"}
    GL["<b>原生缓冲区，已释放未归还</b><br/>• MALLOC_ARENA_MAX 或空闲时 trim<br/>• 换 jemalloc、tcmalloc"]
    MP["<b>其他映射</b><br/>• /proc/pid/smaps 看文件映射<br/>• 线程栈、共享库"]
    S --> T
    T -->|"涨的那部分"| PO
    T -->|"没涨的那部分"| M
    M -->|"一起涨"| P
    P -->|"是"| PY
    P -->|"否"| NA
    M -->|"heap 平、RSS 涨"| TR
    TR -->|"是"| GL
    TR -->|"否"| MP
```

几种情况可以同时存在。每处理一种，就回到第 3 节的记录，看斜率降了多少。

## 九、找回那 280 MB

### 1. 最小的重现

把开头的服务缩到几行。它缓存每段文本的 embedding，缓存的 key 是整段 prompt：

```python title="service.py：一个会涨内存的服务"
import torch

cache: dict[str, torch.Tensor] = {}
SYSTEM_PROMPT = "x" * 880                      # 代替一段固定的系统提示词


def encode(prompt: str) -> torch.Tensor:
    return torch.ones(3584)                    # 代替模型：3584 个 float32，约 14 KB


def embed(prompt: str) -> torch.Tensor:
    if prompt not in cache:
        cache[prompt] = encode(prompt)
    return cache[prompt]


def handle(request_id: int) -> None:
    embed(f"request_id={request_id:08d}\n{SYSTEM_PROMPT}")
```

先处理 1000 个请求热身，记下基准，再处理 20,000 个，代表线上的一小时。以下数字在 macOS（x86_64）、CPython 3.12、CPU 版 torch 2.2.2 上得到，单位是 MiB。

### 2. 差值在涨

| 新增请求 | RSS | `tracemalloc` | 差值 |
|---:|---:|---:|---:|
| 5,000 | +75.7 | +5.0 | +70.6 |
| 10,000 | +151.8 | +10.1 | +141.6 |
| 15,000 | +227.3 | +15.0 | +212.4 |
| 20,000 | +303.9 | +19.8 | **+284.1** |

Table: 修改前，每 5,000 个请求的内存增量（MiB）

和线上一样：RSS 涨约 300，`tracemalloc` 只看到 20。差值和请求数成正比，没有走平的迹象，值得往下查。

### 3. heap 跟着涨

用 `memray run --native` 再运行一次，读出 heap 和 RSS（这次没有开 `tracemalloc`）：

| 时刻 | heap | RSS |
|---|---:|---:|
| 开始处理请求前 | 95 | 179 |
| 处理完 21,000 个请求 | 405 | 491 |

Table: memray 记录的 heap 与 RSS（MiB）

heap 涨了 310，RSS 涨了 312，两条线一起涨。所以这些内存是**活跃的**，有人拿着；不是分配器留着的，调 `MALLOC_ARENA_MAX` 不会有用。

### 4. 谁分配的，谁拿着

火焰图里最宽的一条栈，从外层到内层是：

```text title="占用最多的分配（省略中间的 PyTorch 内部调用）"
handle               service.py
embed                service.py
encode               service.py
torch::autograd::THPVariable_ones
at::native::ones
at::detail::empty_cpu
c10::alloc_cpu                          21,000 次，共 287.1 MiB
```

`c10::alloc_cpu` 就是分配 CPU 张量数据的函数。21,000 次里有 1000 次是热身，所以这一小时是 20,000 × 14,336 字节，等于 273.4 MiB。**谁分配的**清楚了：`encode` 返回的张量。

再问**谁拿着**。取一个还活着的张量，看谁引用着它：

```python title="查出持有者"
import gc


def who_holds() -> None:
    tensor = next(iter(cache.values()))
    for holder in gc.get_referrers(tensor):
        print(type(holder).__name__, len(holder), holder is cache)


who_holds()                    # dict 21000 True
```

持有者是一个有 21,000 项的字典，就是 `cache`。处理了 21,000 个请求，就有 21,000 项，说明**一次都没有命中**。原因在 key 上：prompt 开头带着 `request_id`，每个请求都不一样。

现在可以把 RSS 涨的 303.9 MiB 全部对上：

| 是什么 | 大小（MiB） | `tracemalloc` 看得到吗 |
|---|---:|---|
| 缓存的 key：20,000 个 prompt 字符串 | 17.9 | 能 |
| 张量的 Python 包装、字典自身 | 1.9 | 能 |
| **张量的数据**：20,000 × 14 KB | **273.4** | 不能 |
| 张量的 C++ 对象、分配器取整等 | 10.7 | 不能 |

Table: 一小时涨的 303.9 MiB 由什么组成

后两行加起来是 284.1，就是值班的人找不到的那 280 MB。

### 5. 加上字节限额

要改两处：

1. **key 只用影响结果的内容**：去掉 `request_id`，缓存才会命中。
2. **缓存按字节数限额**：换成[第四章](#1-没有上限的缓存)的 `ByteLRU(64 * 1024 * 1024)`。就算以后又有人往 key 里加了不该加的东西，内存也不会一直涨。

只做第二处修改，用同样永不命中的请求再测，这次处理 60,000 个：

![修改前后 RSS 与 tracemalloc 的增量](/img/in-post/python-memory-management-and-optimization-gap-timeline.svg)

缓存里始终是 4,681 项、64 MiB。RSS 在 20,000 个请求以后停在 105 到 112 之间，不再上涨。它比 64 MiB 高出一截，用 memray 看，heap 稳定在 165、RSS 稳定在 300 左右：多出来的是淘汰掉的张量留下的空闲块，等着给新的张量用。

### 6. 清空缓存，RSS 为什么没有回去

回到修改前的服务，处理完 20,000 个请求后执行 `cache.clear()`：

| 时刻 | `tracemalloc` 增量 | RSS 增量 |
|---|---:|---:|
| 处理完 20,000 个请求 | +19.8 | +303.9 |
| `cache.clear()` 之后 | −1.0 | +81.1 |

Table: 清空缓存前后的内存增量（MiB）

对象全部释放了（−1.0 是因为热身的 1000 项也一起清掉了），RSS 却还多出 81 MiB。用 memray 看，heap 从 405 回到了 97，RSS 只回到 260。这就是二维表的右边一列：**已释放未归还**。它不是泄漏，下一批请求会先用这些空闲块。

留下多少由分配器决定，这里是 macOS 的数字，Linux 上会不同。

## 十、附：Java 与 Python 内存管理对照

| 维度 | Java | Python（CPython 3.12） |
|---|---|---|
| 对象回收 | 可达性 GC | 引用计数当场释放，循环 GC 补充 |
| 紧凑的数值 | 原语数组 `double[]` | NumPy 数组、`array.array` |
| 共享视图 | `ByteBuffer.slice()` | `memoryview`、数组切片、`torch.from_numpy` |
| 外部资源 | try-with-resources，`Cleaner` 兜底 | `with`，`weakref.finalize` 兜底 |
| 弱引用容器 | `WeakHashMap`，弱引用键 | `WeakValueDictionary` 弱引用值，`WeakKeyDictionary` 弱引用键 |
| 释放后归还操作系统 | 取决于收集器 | 取决于 pymalloc、glibc |
| 查谁拿着对象 | 堆转储加 MAT | `gc.get_referrers`、`objgraph` |
| 查原生内存 | Native Memory Tracking | memray |

Table: Java 与 Python 的内存管理对照

## 十一、本文小结

- **存法决定大小**：一百万个数，列表 32 MB，`float32` 数组 4 MB。三个字段，字典 184 字节，`slots` 类 56 字节。
- **引用决定寿命**：没有引用就立刻释放；缓存、闭包、失败的 Task、小视图都可能让大对象一直活着。
- **峰值由同时存活的份数决定**：先省多出来的 Python 列表；换张量构造函数省不下什么。
- **释放和归还是两件事**：分配器会留着空闲内存，RSS 不降不等于泄漏。
- **排查先分位置和状态**：活跃的去找持有者，已释放未归还的去降低峰值或调整分配器。

**落地顺序**：

1. 给每个缓存加上字节限额，记录命中率。
2. 长期保留的错误信息只存字符串，不存异常或 Task。
3. 压测时同时记录 RSS、`tracemalloc` 和 `memory_allocated()`，看走势。
4. 差值一直涨，用 memray 分清是活跃的还是已释放的。
5. 改完用同一组请求再测一次，确认曲线走平。

## 十二、自测

1. `x[::2]`、`x.numpy()`、`x.clone()`、`x.contiguous()`，`x` 是 CPU 上的普通张量，哪些会复制数据？

   <details markdown="1"><summary>答案</summary>

   `clone()` 一定复制。`contiguous()` 只在数据不连续时复制，已经连续就返回原对象。`x[::2]` 和 `numpy()` 都共享数据，所以它们还在的时候，整块数据都不会释放。

   </details>

2. 把 `RequestContext` 改成 `@dataclass(slots=True)` 之后，`WeakValueDictionary` 登记它时报 `TypeError`，为什么？怎么改？

   <details markdown="1"><summary>答案</summary>

   `slots` 类没有存弱引用的位置，默认不能被弱引用。改成 `@dataclass(slots=True, weakref_slot=True)`。

   </details>

3. 已经有引用计数了，为什么还需要循环 GC？把失败的 Task 存进列表造成的内存增长，调用 `gc.collect()` 有用吗？

   <details markdown="1"><summary>答案</summary>

   互相引用的对象计数不会归零，要靠循环 GC 发现。存进列表的 Task 从列表就能访问到，不是垃圾，`gc.collect()` 没有用。要从列表里移除，或者只存错误的字符串。

   </details>

4. `nvidia-smi` 显示用了 60 GB，`torch.cuda.memory_allocated()` 只有 30 GB，另外 30 GB 可能是什么？下一步看什么？

   <details markdown="1"><summary>答案</summary>

   先看 `memory_reserved()`。reserved 减去 allocated，是缓存池留着的空闲显存；`nvidia-smi` 再减去 reserved，是 CUDA 上下文、计算库的工作区，或者同一块 GPU 上的其他进程。只有 `memory_allocated()` 自己一直涨，才说明有人拿着张量没放。

   </details>

5. 一个请求的输入是一百万个数的 JSON 列表。把 `payload = json.loads(body)` 和下一行合成一行，峰值就从 80 MB 降到 47.5 MB，省下的是什么？

   <details markdown="1"><summary>答案</summary>

   输入的 Python 列表，约 32 MB（8 MB 引用加 24 MB 的 `float` 对象）。原来名字 `payload` 一直指着它，到函数返回才释放；合成一行后，`np.array` 返回时就没有人引用它了。

   </details>

6. Linux 上的服务 RSS 上涨，`tracemalloc` 不涨；memray 里 heap 是平的，resident 在涨。调用一次 `malloc_trim(0)` 返回 1，RSS 降下来的量和差值相当。这是泄漏吗？下一步做什么？

   <details markdown="1"><summary>答案</summary>

   不是泄漏。heap 平，说明程序已经释放了；`malloc_trim(0)` 能还掉，说明是 glibc 留在空闲链表里的。可以设 `MALLOC_ARENA_MAX`、在空闲时调用 `malloc_trim(0)`，或者换成 jemalloc、tcmalloc，然后再看差值是否走平。不用去代码里找持有者。

   </details>

[^q0]: 在缓存的张量数据里。服务用整段 prompt 当缓存的 key，而 prompt 里带着 `request_id`，每个请求都不一样，缓存一次也没有命中，只进不出。一小时 20,000 个请求，每个留下 3584 个 `float32`，合计 273.4 MiB；再加上张量的 C++ 对象和分配器取整约 11 MiB，一共 284 MiB。PyTorch 张量的数据由 `posix_memalign` 分配，`tracemalloc` 看不到；它看到的 20 MiB 是 key 字符串和张量的 Python 包装。改法是 key 去掉 `request_id`，并按字节数给缓存限额，改完 RSS 走平。详见[第九章](#九找回那-280-mb)。

[^q1]: 该释放却没有释放，是因为还有人引用着它：没有上限的缓存、捕获了大对象的闭包、存着异常和 traceback 的失败 Task、指向大数组的小视图；互相引用的对象则要等循环 GC。详见[第三章](#三对象什么时候释放)、[第四章](#四谁让对象一直活着)、[第五章](#五复制还是共享)。释放了 RSS 却不降，是因为分配器把空闲内存留着等下次用：pymalloc 要整个 1 MiB 的 arena 都空了才归还，实测一千个小对象能留住 80 个 arena；glibc 把 `free` 的块留在链表里。前一种要找持有者，后一种要降低峰值或调整分配器。详见[第七章](#七释放之后内存去了哪里)、[第八章](#八排查先分位置和状态)。
