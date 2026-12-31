---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（16）：测试与调试（上）——让测试跑到真实路径"
subtitle: "Python Testing and Debugging (I): Testing the Real Code Path"
tags: [Python]
catalog: true
updated: 2026-12-29
date: 2026-01-31
---

一次改动通过了 CI 里全部四百个测试，上线半小时后，服务因为内存耗尽（OOM）退出了。

原因是一个重试队列。后端超时后，客户端会把请求留下来，等一会儿再试，而这个队列没有上限。后端变慢，超时的请求就越积越多。测试里其实有「后端超时」这一项，但它把整个客户端换成了一个假对象，重试队列的代码一行都没有执行。

> **测试全绿，为什么还会出事？[^q0] 怎样写测试，才能跑到上线后真正运行的代码？[^q1]**

## 一、总览

测试与调试分成两篇，按**什么时候用**来分：

- **上篇（本文）讲测试**：出事之前，写代码的时候做，目标是让问题在上线前暴露。
- **[下篇](/python-testing-and-debugging-from-symptom-to-a-line-of-code.html)讲排查**：出事之后，从内存上涨、卡住、变慢这些现象，找到那一行代码。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：两篇的全貌：测试拦住一部分问题，漏掉的靠排查找到，再补成测试
flowchart TB
    A["<b>写代码</b>"] --> B["<b>上篇：测试</b><br/>• 准备对象、替换外部依赖<br/>• 测超时与取消<br/>• 检查漏了哪些分支"]
    B -->|"通过"| C["<b>上线运行</b><br/>• 日志一直开着"]
    B -->|"失败"| A
    C -->|"出现症状"| D["<b>下篇：排查</b><br/>• 内存在涨<br/>• 卡住了<br/>• 变慢了"]
    D -->|"找到原因，先写一个能复现它的测试"| B
    classDef now fill:#fff3e0,stroke:#ef6c00,color:#222
    classDef other fill:#eceff1,stroke:#90a4ae,color:#222
    class B now
    class A,C,D other
```

两篇用同一个小服务和同一个重试队列：本文让测试抓住它，下篇在运行的进程里找到它。

本文只有一段被测代码，从头用到尾。先写出最简单的测试，再解决一个个问题：测试要用的对象谁来建，网络这样的外部依赖怎么换掉，换掉之后怎么测超时和取消，最后看还漏了什么。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一段被测代码开始，准备对象，替换依赖，测时序，最后检查漏了什么
flowchart TB
    subgraph A["写出能跑的测试（第二、三章）"]
        direction TB
        C2["<b>第一个测试（第二章）</b><br/>• 被测代码<br/>• 参数化<br/>• 给测试分类"]
        C3["<b>fixture（第三章）</b><br/>• 准备与清理<br/>• 共享多久"]
        C2 -->|"每个测试都要先造一堆对象"| C3
    end
    subgraph B["把外部依赖换掉（第四、五章）"]
        direction TB
        C4["<b>替换到哪一层（第四章）</b><br/>• 两个测试，一绿一红<br/>• Mock 与 AsyncMock<br/>• 用 spec 约束假对象"]
        C5["<b>替换哪个名字（第五章）</b><br/>• 环境变量<br/>• patch 的目标"]
        C4 -->|"对象在函数里面创建，传不进去"| C5
    end
    subgraph D["检查容易漏的地方（第六、七章）"]
        direction TB
        C6["<b>异步代码（第六章）</b><br/>• 超时<br/>• 取消<br/>• 漏掉的 await"]
        C7["<b>分支覆盖（第七章）</b><br/>• 行都走过，路没有走全"]
        C6 -->|"还有哪些没测到"| C7
    end
    C3 -->|"网络不能真的调用"| C4
    C5 -->|"结果对了，再看时序"| C6
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef b fill:#fff3e0,stroke:#ef6c00,color:#222
    classDef d fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2,C3 a
    class C4,C5 b
    class C6,C7 d
```

**说明**：

- **第一个测试**：给出全文的被测代码，写参数化测试（[第二章](#二第一个测试)）。
- **fixture**：把准备和清理从测试里拿出来，按需要共享（[第三章](#三fixture准备与清理)）。
- **替换到哪一层**：开头那次事故的核心，假对象要放在自己代码的最外沿（[第四章](#四替换到哪一层mock-与-asyncmock)）。
- **替换哪个名字**：`patch` 要改被测代码查找的那个名字（[第五章](#五替换哪个名字patch-与-monkeypatch)）。
- **异步代码**：确认超时后下游停了，取消后名额还了（[第六章](#六测异步代码超时取消与漏掉的-await)）。
- **分支覆盖**：找出没有走过的路（[第七章](#七漏了什么分支覆盖)）。

### 1. 本文的章节安排

| 章 | 主题 | 小节 |
|---|---|---|
| 二 | 第一个测试 | 1 全文的被测代码<br/>2 参数化：一份逻辑，多组输入<br/>3 运行与分类 |
| 三 | fixture：准备与清理 | 1 按参数名拿到对象<br/>2 scope：对象共享多久<br/>3 yield 之后是清理<br/>4 conftest.py |
| 四 | 替换到哪一层：Mock 与 AsyncMock | 1 两个测试，一个通过一个失败<br/>2 假对象放在自己代码的最外沿<br/>3 Mock 与 AsyncMock 差在哪<br/>4 用 spec 让假对象和真接口一致 |
| 五 | 替换哪个名字：patch 与 monkeypatch | 1 环境变量<br/>2 from-import 之后有两个名字<br/>3 patch 还是 monkeypatch |
| 六 | 测异步代码：超时、取消与漏掉的 await | 1 超时：错误对了，下游也要停<br/>2 取消：名额要还回去<br/>3 漏掉的 await |
| 七 | 漏了什么：分支覆盖 | 1 行覆盖 100% 仍然漏了一条路<br/>2 覆盖率不能说明什么 |
| 八 | 附：Java 与 Python 测试工具对照 | |
| 九 | 本文小结 | |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、第一个测试

本文以 **Python 3.12** 为准，输出都用 pytest 9.2.0、pytest-asyncio 1.5.0 实际运行得到。

### 1. 全文的被测代码

一个很小的推理服务：`Service` 限制同时进行的请求数，`Client` 管超时和重试，`HttpTransport` 负责真正的网络请求。

```python title="src/inference/client.py：超时后把请求留下来"
import asyncio


class BackendTimeoutError(Exception):
    """后端没有在规定时间内返回。"""


class Client:
    def __init__(self, transport, timeout=1.0):
        self.transport = transport
        self.timeout = timeout
        # !ref retry
        self.retry = []                       # 超时的请求留在这里，等后台任务重试

    async def call(self, payload):
        try:
            async with asyncio.timeout(self.timeout):
                return await self.transport.send(payload)
        except TimeoutError as exc:
            self.retry.append(payload)
            raise BackendTimeoutError("后端超时") from exc
```

```python title="src/inference/service.py：限制并发，组装对象"
import asyncio
import os

from inference.client import Client
from inference.transport import HttpTransport


class Service:
    def __init__(self, client, max_concurrency=4):
        self.client = client
        self.slots = asyncio.Semaphore(max_concurrency)

    async def predict(self, text):
        async with self.slots:                # 最多 max_concurrency 个请求同时进行
            return await self.client.call({"text": text})


def create_service():
    transport = HttpTransport(os.environ["BACKEND_URL"])
    return Service(Client(transport))
```

```python title="src/inference/transport.py：唯一碰网络的地方"
import asyncio
import json
import urllib.request


class HttpTransport:
    def __init__(self, url):
        self.url = url

    async def send(self, payload):
        return await asyncio.to_thread(self._post, payload)

    def _post(self, payload):
        body = json.dumps(payload).encode()
        with urllib.request.urlopen(self.url, data=body) as resp:
            return json.load(resp)
```

开头的问题就在 [`self.retry`](#retry) 上：它只增不减，没有上限。先假装不知道，看看测试能不能发现。

目录这样放：

```text title="被测代码与测试分开"
project/
├── pyproject.toml
├── src/inference/      client.py  service.py  transport.py  batching.py
└── tests/              conftest.py  test_batching.py  test_service.py  …
```

```toml title="pyproject.toml 里的 pytest 配置"
[tool.pytest.ini_options]
pythonpath = ["src"]                              # 测试里能 import inference
testpaths = ["tests"]
asyncio_mode = "auto"                             # async def 的测试不用逐个标记
asyncio_default_fixture_loop_scope = "function"
```

安装：`python -m pip install pytest pytest-asyncio pytest-cov`。

### 2. 参数化：一份逻辑，多组输入

先从没有任何依赖的函数开始。攒批时要把请求切成小批：

```python title="src/inference/batching.py"
def split_batches(items, batch_size):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
```

pytest 的规则很简单：文件名以 `test_` 开头，函数名以 `test_` 开头，判断用普通的 `assert`。这种函数最容易错在边界上，用 `parametrize` 把几组输入列成表：

```python title="tests/test_batching.py"
import pytest

from inference.batching import split_batches


@pytest.mark.parametrize(
    ("items", "batch_size", "expected"),
    [
        ([], 4, []),                                    # 空输入
        ([1], 4, [[1]]),                                # 不足一批
        ([1, 2, 3, 4], 2, [[1, 2], [3, 4]]),            # 正好整除
        ([1, 2, 3, 4, 5], 2, [[1, 2], [3, 4], [5]]),    # 最后一批不满
    ],
)
def test_split_batches(items, batch_size, expected):
    assert split_batches(items, batch_size) == expected


@pytest.mark.parametrize("batch_size", [0, -1])
def test_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="positive"):
        split_batches([1, 2], batch_size)
```

每一行输入都算一个独立的测试，一行失败不影响其他行，报告里也能看到是哪一行。这里一共 6 个。`pytest.raises` 表示「里面的代码必须抛出这个异常」，没有抛，测试就失败。

### 3. 运行与分类

| 命令 | 作用 |
|---|---|
| `pytest` | 运行全部测试 |
| `pytest tests/test_batching.py::test_split_batches` | 只运行一个测试 |
| `pytest -k batch` | 只运行名字里有 batch 的 |
| `pytest -x` | 第一个失败后就停 |
| `pytest --lf` | 只重跑上次失败的 |
| `pytest -vv` | 比较大对象时显示完整差异 |
| `pytest --pdb` | 失败时停在现场，用法见下篇 |

Table: 常用的 pytest 命令

有的测试要用 GPU，有的要跑几分钟，不适合每次提交都运行。给它们贴上标记（marker）：

```python title="标记需要 GPU 的测试"
@pytest.mark.gpu
def test_inference_on_cuda(): ...
```

```toml title="在 pyproject.toml 的 pytest 配置里登记标记"
markers = ["slow: 执行时间较长", "gpu: 需要 GPU"]
```

CI 里用 `pytest -m "not gpu and not slow"` 跳过它们，再用一个有 GPU 的任务单独跑 `pytest -m gpu`。没有登记的标记会有警告，加上 `--strict-markers` 则直接报错，可以防止拼错。

## 三、fixture：准备与清理

### 1. 按参数名拿到对象

要测 `Service`，得先有 `Client`，要有 `Client`，得先有一个不碰网络的 transport。每个测试都写一遍很啰嗦。把「怎么造」写成 **fixture**，测试只要在参数里写出名字：

```python title="tests/conftest.py：假的网络层，和三个 fixture"
import asyncio

import pytest

from inference.client import Client
from inference.service import Service


class FakeTransport:
    """假的网络层：正常返回，或者一直不返回。"""

    def __init__(self):
        self.hang = False
        self.sent = []
        self.started = asyncio.Event()
        self.cancelled = False

    async def send(self, payload):
        self.sent.append(payload)
        self.started.set()
        if self.hang:
            try:
                await asyncio.Event().wait()            # 永远等不到
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return {"output": payload["text"].upper()}


@pytest.fixture
def transport():
    return FakeTransport()


@pytest.fixture
def client(transport):
    return Client(transport, timeout=0.01)


@pytest.fixture
def service(client):
    return Service(client, max_concurrency=1)
```

```python title="tests/test_service.py"
async def test_predict(service, transport):
    result = await service.predict("hello")

    assert result == {"output": "HELLO"}
    assert transport.sent == [{"text": "hello"}]
```

pytest 看到参数 `service`，发现它要 `client`，`client` 又要 `transport`，就按这个顺序造好。同一个测试里，`transport` 只造一次，所以测试拿到的 `transport` 就是 `service` 里面用的那一个，可以直接检查它收到了什么。

这里只有网络是假的，`Service` 和 `Client` 都是真的。为什么这样选，是下一章的内容。

### 2. scope：对象共享多久

默认每个测试都重新造一遍，互不影响。但有的对象很贵，例如加载一个模型要几十秒。`scope` 决定造好的对象用多久：

| scope | 什么时候造 | 谁共享 | 什么时候清理 |
| :--- | :--- | :--- | :--- |
| `function`（默认） | 每个测试一次 | 不共享 | 这个测试结束 |
| `module` | 每个测试文件一次 | 同一个文件里的测试 | 文件里最后一个测试结束 |
| `session` | 整次运行一次 | 所有测试 | 全部结束 |

Table: 三种常用的 fixture scope（另有 class 和 package）

共享省时间，代价是**一个测试改了对象，后面的测试会受影响**。所以只共享贵的、并且不会被改的东西，例如加载好的模型。

### 3. yield 之后是清理

需要关闭的资源，把 `return` 换成 `yield`：前面是准备，后面是清理。下面三个 fixture 分别用了三种 scope（`load_model` 等函数从略）：

```python title="三种 scope 的 fixture"
@pytest.fixture(scope="session")
def model():
    return load_model("test-model")


@pytest.fixture(scope="module")
def db_connection():
    conn = create_connection()
    yield conn                        # 测试在这里运行
    conn.close()                      # 测试失败也会执行


@pytest.fixture
def backend():
    return FakeBackend()
```

`test_a.py` 里有 `test_1`、`test_2`，`test_b.py` 里有 `test_3`，三个测试都用到它们。生命周期一层套一层：

```mermaid
%% 图：三种 fixture scope 的生命周期嵌套：session 包住 module，module 包住每个测试
flowchart TB
    subgraph S["session：model 首次使用前加载，会话结束时清理"]
        direction TB
        subgraph M1["module test_a.py：db_connection 建一次，模块最后一个测试结束后 close"]
            direction TB
            T1["<b>test_1</b><br/>backend 新建，测试结束即丢弃"]
            T2["<b>test_2</b><br/>backend 再新建一个"]
            T1 --> T2
        end
        subgraph M2["module test_b.py：重新建一个 db_connection"]
            direction TB
            T3["<b>test_3</b><br/>backend 新建"]
        end
        M1 --> M2
    end
```

pytest 用一个栈来实现这种嵌套。栈里是当前测试所在的会话、文件、函数，每个 fixture 的清理动作挂在对应的那一层上。一个测试结束后，下一个测试用不到的层从栈顶弹出，挂在上面的清理随之执行：

{% include anim.html name="python-testing-and-debugging-testing-the-real-code-path-fixture-scope-steps" title="test_1、test_2、test_3 依次运行时栈上的节点与 fixture（pytest 9.2.0，省略目录节点 Dir）" %}

由此有两条规则：

1. **清理按准备的相反顺序执行**：后建的先拆。
2. **活得久的不能依赖活得短的**：让 `session` 级的 `model` 依赖 `function` 级的 `backend`，pytest 会报 `ScopeMismatch`。`backend` 每个测试结束就没了，`model` 却还要继续用。

> [!NOTE] 与 Java 对照：fixture 与 @BeforeEach
> function 级的 fixture 类似 JUnit 的 `@BeforeEach` / `@AfterEach`。区别是它按参数名注入，用到才造，还可以依赖别的 fixture。

### 4. conftest.py

`conftest.py` 里的 fixture 对同一目录和子目录里的所有测试可用，不需要导入。只有一个文件用的 fixture，就写在那个文件里。

pytest 自带几个常用的：`tmp_path` 给一个临时目录，`monkeypatch` 临时修改环境（第五章），`caplog` 收集日志。

## 四、替换到哪一层：Mock 与 AsyncMock

### 1. 两个测试，一个通过一个失败

回到开头的事故。要测「后端超时」，不能真的等一个慢后端，得有东西假扮它。假扮谁？有两种选择。

**写法一：替换整个 `Client`。** `AsyncMock` 是标准库提供的假对象，`side_effect` 让它在被等待时抛出指定的异常：

```python title="写法一：假的 Client"
from unittest.mock import AsyncMock

import pytest

from inference.client import BackendTimeoutError
from inference.service import Service


async def test_timeout_with_mocked_client():
    client = AsyncMock()
    client.call.side_effect = BackendTimeoutError("后端超时")
    service = Service(client)

    for _ in range(100):
        with pytest.raises(BackendTimeoutError):
            await service.predict("hi")
```

**写法二：只替换最底下的网络。** 用上一章的 `FakeTransport`，让它一直不返回，真实的 `Client` 自己去超时：

```python title="写法二：真的 Client，假的网络"
async def test_timeout_with_fake_transport(service, client, transport):
    transport.hang = True

    for _ in range(100):
        with pytest.raises(BackendTimeoutError):
            await service.predict("hi")

    assert len(client.retry) <= 8
```

```text title="运行结果（节选）"
tests/test_mock_layer.py::test_timeout_with_mocked_client PASSED
tests/test_mock_layer.py::test_timeout_with_fake_transport FAILED

>       assert len(client.retry) <= 8
E       AssertionError: assert 100 <= 8
```

![替换到哪一层，决定重试队列有没有被测到](/img/in-post/python-testing-and-debugging-testing-the-real-code-path-mock-layer.svg)

两个测试都在「测超时」。写法一里，超时是假对象按预设抛出来的，`Client.call` 根本没有运行，它只能证明「`Client` 抛什么，`Service` 就传什么」。写法二里，100 个请求真的留在了队列里。

抓到之后，给队列加上限，满了就不再留：

```python title="修复：队列有上限"
except TimeoutError as exc:
    if len(self.retry) < self.max_retry:      # max_retry 默认 8，由构造函数传入
        self.retry.append(payload)
    raise BackendTimeoutError("后端超时") from exc
```

再运行，两个测试都通过。

### 2. 假对象放在自己代码的最外沿

规则：**自己写的代码都用真的，只在离开自己代码的那一处换成假的**。网络、GPU、时间、第三方服务是外沿；`Client` 是自己写的，不是。

这也反过来要求代码好替换。`Client` 从构造函数接收 `transport`，测试传一个假的进去就行；如果它在 `call` 里直接调用 `urllib`，就只能用下一章的办法。把碰设备、碰网络的部分集中到一个薄薄的类里，其余代码就都能在没有 GPU 的 CI 上测。

> [!NOTE] 替换整个 Client 什么时候合适
> 只关心 `Service` 自己的逻辑时可以，例如「同时只放行 4 个请求」。但至少要有另一个测试让真实的 `Client` 参与进来，否则两边各自都对，接在一起却可能不对。

### 3. Mock 与 AsyncMock 差在哪

`Mock` 替换普通函数，`AsyncMock` 替换 `async def`。`AsyncMock` 被调用时返回一个协程，它把**调用**和**等待**分开记录：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：AsyncMock 的调用记录与等待记录
flowchart TB
    A[调用 transport.send] --> B["<b>调用时</b><br/>• 记录 call_args<br/>• 返回协程对象"]
    B -- await 协程 --> C[记录 await_args / await_count]
    C --> D{side_effect 是否设置}
    D -- 否 --> E[返回 return_value]
    D -- 异常 --> F[抛出指定异常]
    D -- 异步函数 --> G[等待函数执行并返回结果]
```

分开记录是有用的。假设被测代码把 `await self.transport.send(payload)` 漏写成了 `self.transport.send(payload)`，请求其实没有发出去。四种组合的实际结果是：

| 被测代码 | 假对象 | 断言 | 结果 |
|---|---|---|---|
| 写了 `await` | `Mock` | | 报错 `object Mock can't be used in 'await' expression` |
| 漏了 `await` | `Mock` | `assert_called_once_with` | **通过，没有任何提示** |
| 漏了 `await` | `AsyncMock` | `assert_called_once_with` | **通过**，有一条「never awaited」警告 |
| 漏了 `await` | `AsyncMock` | `assert_awaited_once_with` | 失败：`Awaited 0 times` |

Table: 漏掉 await 时，哪种写法能发现

所以替换异步方法时，用 `AsyncMock`，断言用 `assert_awaited_…`。

> [!NOTE] 与 Java 对照：Mockito
> 两边都能预设返回值和异常、检查调用。不同的是 Mockito 按类型造假对象，调用不存在的方法编译不过；Python 的 `Mock` 默认什么属性都有，见下一节。

### 4. 用 spec 让假对象和真接口一致

`AsyncMock()` 上访问任何名字都不会报错，拼错了也一样：

```python title="假对象默认接受任何方法名"
transport = AsyncMock()
await transport.sned({"text": "hi"})          # 拼错了，测试照样通过
```

更常见的情况是：真实的 `HttpTransport.send` 改了参数，测试里的假对象不知道，测试仍然全绿。让假对象照着真的类来造：

| 写法 | 方法名拼错 | 参数个数不对 |
|---|---|---|
| `AsyncMock()` | 不报错 | 不报错 |
| `AsyncMock(spec=HttpTransport)` | `AttributeError` | 不报错 |
| `create_autospec(HttpTransport, instance=True)` | `AttributeError` | `TypeError: too many positional arguments` |

Table: 三种假对象能查出什么

`create_autospec` 检查名字和参数个数，不检查参数类型。自己写的 `FakeTransport` 没有这层保护，好处是行为清楚、可以带状态；它和真实接口是否一致，可以交给类型检查，见[《类型表达与 typing 工具箱》](/python-type-expression-and-the-typing-toolbox.html)里的 `Protocol`。

## 五、替换哪个名字：patch 与 monkeypatch

`create_service()` 自己读环境变量、自己创建 `HttpTransport`，没有参数可以把假对象传进去。这时只能临时改掉它要用到的东西。

### 1. 环境变量

`monkeypatch` 是 pytest 自带的 fixture，测试结束时自动还原：

```python title="临时设置 BACKEND_URL"
from inference.service import create_service


def test_backend_url_from_environment(monkeypatch):
    monkeypatch.setenv("BACKEND_URL", "http://test-backend")

    service = create_service()

    assert service.client.transport.url == "http://test-backend"
```

直接写 `os.environ["BACKEND_URL"] = ...` 也能通过，但它会留在进程里，影响后面的测试。

### 2. from-import 之后有两个名字

现在想把 `HttpTransport` 换掉。它定义在 `inference.transport` 里，于是很自然地写成这样：

```python title="换错了名字：没有生效"
from unittest.mock import patch


def test_patch_wrong(monkeypatch):
    monkeypatch.setenv("BACKEND_URL", "http://test-backend")
    with patch("inference.transport.HttpTransport") as fake:
        create_service()

    fake.assert_called_once_with("http://test-backend")
```

```text title="假对象一次也没有被调用"
E   AssertionError: Expected 'HttpTransport' to be called once. Called 0 times.
```

原因在 `service.py` 开头的 `from inference.transport import HttpTransport`。这一句在 `service` 模块里**新建了一个名字**，指向同一个类。之后两个名字各自独立，改了一个，另一个不变：

```mermaid
%% 图：from-import 之后有两个名字指向同一个类：改哪一个，被测代码才看得到
flowchart TB
    subgraph W["错误：patch inference.transport.HttpTransport"]
        direction TB
        WL["<b>transport.HttpTransport</b><br/>定义它的模块里的名字"] --> WF["假对象"]
        WS["<b>service.HttpTransport</b><br/>create_service 查的名字"] --> WO["<b>真的类</b><br/>测试仍会连接网络"]
    end
    subgraph R["正确：patch inference.service.HttpTransport"]
        direction TB
        RL["<b>transport.HttpTransport</b><br/>定义它的模块里的名字"] --> RO["真的类"]
        RS["<b>service.HttpTransport</b><br/>create_service 查的名字"] --> RF["<b>假对象</b><br/>替换生效"]
    end
    W ~~~ R
    classDef bad fill:#fdecea,stroke:#c0392b,color:#7a1f16
    classDef good fill:#e6f4ea,stroke:#4d9a5c,color:#1b4d2a
    class WO bad
    class RF good
```

`create_service` 运行时，在自己所在的 `service` 模块里查 `HttpTransport`，所以要换的是这一个：

```python title="换对了名字"
with patch("inference.service.HttpTransport") as fake:
    service = create_service()

fake.assert_called_once_with("http://test-backend")
assert service.client.transport is fake.return_value
```

规则：**替换被测代码查找的那个名字，不是定义它的地方**。如果 `service.py` 写的是 `import inference.transport`，用的时候写 `inference.transport.HttpTransport(...)`，那么每次都去 `transport` 模块里查，这时第一种写法才是对的。

名字和对象的关系见[《代码如何被执行》](/python-execution-model-code-objects-functions-and-frames.html)，模块怎样导入见[《模块与导入系统》](/python-modules-and-the-import-system.html)。

> [!NOTE] 与 Java 对照：Spring 的 @MockitoBean
> `@MockitoBean`（Spring Boot 4.0 之前叫 `@MockBean`）替换的是容器里的 bean，所有注入它的地方都会换掉。`patch` 只改一个模块里的一个名字，别的模块里的同名引用不受影响。

### 3. patch 还是 monkeypatch

| | `monkeypatch` | `unittest.mock.patch` |
|---|---|---|
| 适合 | 环境变量、工作目录、把一个函数换成自己写的函数 | 需要一个能记录调用的假对象 |
| 换成什么 | 自己提供 | 默认生成 `MagicMock`；目标是 `async def` 函数时生成 `AsyncMock` |
| 约束接口 | 没有 | `autospec=True` |
| 还原 | 测试结束时自动 | `with` 或装饰器结束时 |

Table: monkeypatch 与 patch 的选择

两者的目标名字遵循同一条规则。能从构造函数传进去的，就不要用它们：`patch` 的目标是一个字符串，模块一改名就失效。

## 六、测异步代码：超时、取消与漏掉的 await

pytest 自己不会运行 `async def` 的测试，要由 `pytest-asyncio` 给每个测试准备事件循环。第二章的配置里写了 `asyncio_mode = "auto"`，所有 `async def` 测试都由它接管。

> [!NOTE] 项目里还用了 Trio 或 AnyIO
> 这时用默认的 `strict` 模式：异步测试要写 `@pytest.mark.asyncio`，异步 fixture 用 `@pytest_asyncio.fixture`，各个插件只管自己的测试。漏写标记，测试会直接失败，提示 `async def functions are not natively supported`。

### 1. 超时：错误对了，下游也要停

不用真的等。超时时间是构造函数的参数，fixture 里传的是 0.01 秒：

```python title="tests/test_timing.py：超时"
async def test_timeout_becomes_backend_error(service, transport):
    transport.hang = True

    with pytest.raises(BackendTimeoutError) as exc_info:
        await service.predict("hi")

    assert isinstance(exc_info.value.__cause__, TimeoutError)      # 原因还在
    assert transport.cancelled                                     # 下游的等待也停了
```

除了异常类型，它还检查了两件容易漏的事：

- **原因有没有保留**：`raise … from exc` 会把原来的异常放在 `__cause__` 里，排查时要靠它。异常链的规则见[《异常处理与失败传播》](/python-exceptions-and-failure-propagation.html)。
- **下游有没有停**：调用方不等了，如果下游还在跑，它仍然占着连接和内存。

被测的是 `Service` 和 `Client`。如果写成 `asyncio.wait_for(fake(), 0.01)`，再断言抛出 `TimeoutError`，测的就只是标准库。

### 2. 取消：名额要还回去

用户关掉页面，请求会被取消。`Service` 用信号量限制并发，取消时名额必须归还，否则每取消一次，能同时处理的请求就少一个。

```python title="tests/test_timing.py：取消"
async def test_cancel_releases_slot(service, transport):
    transport.hang = True
    task = asyncio.create_task(service.predict("第一个"))
    await transport.started.wait()                # 确认请求已经走到网络层

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert transport.cancelled

    transport.hang = False
    async with asyncio.timeout(1):                # 名额没归还时，让测试失败，不要卡住
        result = await service.predict("second")
    assert result == {"output": "SECOND"}
```

```mermaid
%% 图：取消测试里名额的变化：只有一个名额，第二个请求能不能进来说明它有没有归还
sequenceDiagram
    participant T as 测试
    participant S as Service（1 个名额）
    participant N as FakeTransport
    T->>S: 第一个请求
    Note over S: 名额 1 → 0
    S->>N: send，一直不返回
    N-->>T: started 已设置
    T->>S: cancel
    S-->>N: 收到 CancelledError，cancelled = True
    Note over S: 离开 async with，名额 0 → 1
    T->>S: 第二个请求
    S-->>T: 返回 SECOND
```

`service` 只有一个名额，所以「第二个请求能完成」就证明了名额已经归还。把 `Service.predict` 改成有问题的写法，看看测试能不能发现：

```python title="有问题的写法：取消时走不到 release"
await self.slots.acquire()
result = await self.client.call({"text": text})
self.slots.release()                          # 被取消时，这一行不会执行
return result
```

```text title="测试失败"
FAILED tests/test_timing.py::test_cancel_releases_slot - TimeoutError
1 failed, 1 passed in 1.10s
```

这个测试里有两个写法值得照着用：

- **等 `started`，不要 `sleep(0.1)`**：`sleep` 是在猜对方多久能走到那里，机器慢的时候就会猜错，测试时过时不过。
- **可能卡住的地方加一个 `asyncio.timeout`**：不加的话，名额没有归还时，测试会一直等下去，CI 只能等到整个任务超时。

取消怎样传递，见[《并发、异步与任务协作（中）》的「cancel 做了什么」一节](/python-concurrency-asyncio.html#2-cancel-做了什么)。

### 3. 漏掉的 await

调用 `async def` 却没有 `await`，函数体不会执行，只在协程对象被回收时发出一条警告：

```python title="漏了 await，测试默认通过"
async def warm_up(): ...


def test_warm_up():
    warm_up()
```

想让它变成失败，需要**两条**设置：

| 命令 | 结果 |
|---|---|
| `pytest -W error::RuntimeWarning` | `1 passed, 1 warning` |
| 再加上 `-W error::pytest.PytestUnraisableExceptionWarning` | `1 failed` |

Table: 一条设置不够

第一条把警告变成异常，可它发生在对象被回收的时候，这时没有调用方能接住异常，pytest 又把它转成了另一种警告。第二条才让这种警告也算失败。写进配置更省事：

```toml title="写进 pyproject.toml 的 pytest 配置"
filterwarnings = [
    "error::RuntimeWarning",
    "error::pytest.PytestUnraisableExceptionWarning",
]
```

- 想知道协程是在哪一行创建的，运行时加上环境变量 `PYTHONTRACEMALLOC=25`。
- 协程可能过一会儿才被回收，警告就会落到后面的某个测试头上，所以报告的测试名不一定准。
- 静态检查能更早发现：同样是这段代码，写在 `async def` 里时，mypy 会报 `unused-coroutine`，并提示 `Are you missing an await?`。

## 七、漏了什么：分支覆盖

### 1. 行覆盖 100% 仍然漏了一条路

修好的 `client.py` 是这样的：

```python title="src/inference/client.py：加了上限之后"
import asyncio


class BackendTimeoutError(Exception):
    """后端没有在规定时间内返回。"""


class Client:
    def __init__(self, transport, timeout=1.0, max_retry=8):
        self.transport = transport
        self.timeout = timeout
        self.max_retry = max_retry
        self.retry = []                       # 超时的请求留在这里，等后台任务重试

    async def call(self, payload):
        try:
            async with asyncio.timeout(self.timeout):
                return await self.transport.send(payload)
        except TimeoutError as exc:
            if len(self.retry) < self.max_retry:
                self.retry.append(payload)
            raise BackendTimeoutError("后端超时") from exc
```

先拿掉第四章那个超时 100 次的测试，只留超时一次的，看覆盖率：

```text title="pytest --cov=inference --cov-report=term-missing（节选）"
Name                         Stmts   Miss  Cover   Missing
----------------------------------------------------------
src/inference/client.py         16      0   100%
```

`client.py` 显示 100%，可是「队列满了」这种情况一次也没有测过。加上 `--cov-branch` 再看：

```text title="加上 --cov-branch（节选）"
Name                         Stmts   Miss Branch BrPart  Cover   Missing
------------------------------------------------------------------------
src/inference/client.py         16      0      2      1    94%   20->22
```

![每一行都执行过，仍有一条路没有走过](/img/in-post/python-testing-and-debugging-testing-the-real-code-path-branch.svg)

`20->22` 的意思是：从第 20 行直接跳到第 22 行这条路没有走过。`if` 没有写 `else` 时，行覆盖看不出「条件不成立」有没有测到。把超时 100 次的测试放回来，这一项就消失了，分支覆盖也是 100%。

所以 **`--cov-branch` 要一直开着**，可以写进配置：

```toml title="pyproject.toml：默认统计分支"
[tool.coverage.run]
branch = true
source = ["inference"]
```

想看每个文件里具体漏了哪里，用 `--cov-report=html`，再打开 `htmlcov/index.html`。

### 2. 覆盖率不能说明什么

覆盖率只说明**这一行运行过**，不说明结果检查过。把测试里的 `assert` 全部删掉，覆盖率一点不变。

第四章的写法一也是一个例子。如果项目里只有它，`client.py` 的 `call` 会显示没有覆盖到，这是有用的提醒。所以覆盖率适合用来**找没测到的地方**，不适合用来证明测试足够好。AI-Infra 的代码里，优先看这几类有没有走到：超时和取消、重试和降级、初始化失败、关闭时的清理。

## 八、附：Java 与 Python 测试工具对照

| 用途 | Java | Python |
|------|------|--------|
| 测试框架 | JUnit | pytest |
| 参数化 | `@ParameterizedTest` + `@CsvSource` | `@pytest.mark.parametrize` |
| 准备与清理 | `@BeforeEach` / `@AfterEach` | fixture，`yield` 之后是清理 |
| 多个测试类共享 | `@ExtendWith` | `conftest.py` |
| 分类 | `@Tag("slow")` | `@pytest.mark.slow` |
| 假对象 | Mockito | `unittest.mock` 的 `Mock` / `AsyncMock` |
| 替换依赖 | Spring `@MockitoBean` | `patch` / `monkeypatch` |
| 覆盖率 | JaCoCo（默认含分支） | pytest-cov，分支要加 `--cov-branch` |

Table: Java 与 Python 测试工具对照

## 九、本文小结

回到开头的两个问题：

- **测试全绿为什么还会出事**：假对象放得太靠里，替掉了自己写的 `Client`，重试队列从来没有运行过。测试证明的是假对象按预设工作。
- **怎样跑到真实路径**：自己写的代码都用真的，只替换网络、GPU 这样的外沿；再用分支覆盖检查还有哪条路没有走。

**落地顺序**：

1. 把碰网络、碰设备的代码收进一个类，从构造函数传进来。
2. 给它写一个假的实现，能正常返回，也能一直不返回，放进 `conftest.py`。
3. 用它测成功、超时、取消三种情况，断言结果，也断言状态：队列多长、名额还没还。
4. 异步方法用 `assert_awaited_…`，并把两条警告设成错误。
5. 打开分支覆盖，先补超时、取消和清理。

漏掉的问题总会有。它们上线之后怎么找，见[《测试与调试（下）——从现象走到一行代码》](/python-testing-and-debugging-from-symptom-to-a-line-of-code.html)。

## 十、自测

1. 一个测试把 `Client` 换成 `AsyncMock`，设置它抛出超时异常，断言 `Service` 也抛出同样的异常。它测到了 `Client` 的重试逻辑吗？

   <details markdown="1"><summary>答案</summary>

   没有。`Client.call` 没有运行，异常是假对象按预设抛出的。要测到重试，应该只替换它下面的 transport，让真实的 `Client` 自己超时。

   </details>

2. 被测代码漏写了 `await`，假对象是 `AsyncMock`，断言是 `assert_called_once_with(...)`。测试会失败吗？

   <details markdown="1"><summary>答案</summary>

   不会，只有一条「never awaited」警告：方法确实被调用了，只是没有等待。换成 `assert_awaited_once_with` 就会失败，报 `Awaited 0 times`。

   </details>

3. `service.py` 里写的是 `from inference.transport import HttpTransport`，`patch` 的目标应该写什么？

   <details markdown="1"><summary>答案</summary>

   `inference.service.HttpTransport`。`from … import` 在 `service` 模块里新建了一个名字，被测代码查的是这一个。改 `inference.transport.HttpTransport` 不会生效。

   </details>

4. 要测「5 秒没有返回就超时」，测试需要跑 5 秒吗？

   <details markdown="1"><summary>答案</summary>

   不需要。把超时时间做成构造函数的参数，测试里传 0.01 秒，再让假的 transport 一直不返回。

   </details>

5. 一个 `session` 级的 fixture 能不能依赖 `function` 级的 fixture？

   <details markdown="1"><summary>答案</summary>

   不能，pytest 报 `ScopeMismatch`。`function` 级的对象在每个测试结束时就被清理，`session` 级的对象还要继续用它。反过来可以。

   </details>

6. `pytest --cov=inference` 显示某个文件 100%，能说明所有情况都测过了吗？

   <details markdown="1"><summary>答案</summary>

   不能。默认只统计行，`if` 没有 `else` 时，「条件不成立」没有测到也显示 100%，要加 `--cov-branch`。即使分支也是 100%，也只说明运行过，不说明结果检查过。

   </details>

[^q0]: 因为测试没有运行到上线后运行的代码。假对象替换了整个 `Client`，超时异常是它按预设抛出的，真实的重试队列一次也没有用到。同样的 100 次超时，只替换网络层时，队列涨到 100 项，断言立刻失败。详见[第四章](#四替换到哪一层mock-与-asyncmock)。
[^q1]: 自己写的代码都用真的，只替换网络、GPU 这样的外沿。假对象最好从构造函数传进去；传不进去时，用 `patch` 替换被测代码查找的那个名字。异步代码要测超时和取消，检查下游停了、名额还了。最后用 `--cov-branch` 找出没有走过的分支。详见[第四](#四替换到哪一层mock-与-asyncmock)至[第七章](#七漏了什么分支覆盖)。
