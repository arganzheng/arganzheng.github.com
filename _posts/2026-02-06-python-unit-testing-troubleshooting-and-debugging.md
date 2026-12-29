---
layout: post
series: python-for-ai-infra
title: Python 在 AI-Infra（16）：单元测试、问题定位与调试实践
subtitle: Python Unit Testing, Troubleshooting, and Debugging
tags: [Python]
catalog: true
updated: 2026-11-16
---

两个都发生过的场景。第一个：一次改动通过了 CI 里全部四百个测试，上线半小时后服务 OOM——测试里把模型客户端 mock 成了一个立刻返回的函数，真实客户端在超时后会把请求留在一个重试队列里，而那个队列没有上限；测试全绿，因为它测的根本不是上线跑的那条路。第二个：一个训练任务的进程"卡住"了——日志停在四十分钟前，`nvidia-smi` 里 GPU 利用率却一直是满格（通信 kernel 在卡上自旋，等一个不会来的对端），进程没有崩，`kill -9` 之前没有人知道它停在哪一行；事后发现是一个集合通信在等一个已经退出的 rank。

AI-Infra 的 Python 代码——异步调度、动态 batch、多后端切换、插件加载、资源生命周期——正确性没法靠读出来：逻辑对但时序错、类型对但运行时的值不对、不报错但内存一直涨、不崩溃但卡死。这些在 code review 里看不见，只能靠工具：测试要测到真实路径（mock 到哪一层、异步的超时与取消怎么断言），出了问题要能从一个现象走到一行代码（卡死的进程当下的栈在哪、内存涨在哪个分配点、时间花在哪个函数）。

本文要回答的核心问题是：

> **如何验证一段 AI-Infra Python 代码的行为真的符合预期，以及当异步时序、Mock、动态调用、内存增长或进程卡死出问题时，该用哪个工具从哪里下手？[^q0]**

## 一、总览

全文按测试、定位、运行时诊断三组工具的顺序展开：先用 pytest、fixture、Mock、pytest-asyncio 和 monkeypatch 把测试写对（第二到第六章），再用 pdb、logging、traceback 和 inspect 定位逻辑问题（第七到第十章），然后用 tracemalloc、faulthandler、cProfile 诊断运行时的内存、卡死与热点，事先什么都没装、进程又不能重启时用 py-spy 从进程外查看（第十一到第十四章），最后用 pytest-cov 检查修复后的回归测试覆盖到了哪些分支，并把所有工具收敛成一张按症状选工具的决策树（第十五、十六章）。第十七章是 Java 工具的跨主题速查。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先把测试写对，测试失败或线上出症状时定位逻辑问题，需要运行时证据时做诊断，最后检查覆盖并收成按症状选工具的决策树
flowchart TB
    subgraph T["测试：把测试写对（第二到六章）"]
        direction TB
        C2["<b>用 pytest 编写单元测试（第二章）</b><br/>• 基本测试结构<br/>• 测试边界输入<br/>• 自定义 marker 分类测试"]
        C3["<b>使用 fixture 管理测试对象（第三章）</b><br/>• fixture 的 scope 和 yield<br/>• conftest.py 共享 fixture"]
        C4["<b>用 Mock 隔离模型后端和外部服务（第四章）</b><br/>• Mock 与 AsyncMock 的区别<br/>• patch 替换模块中的对象"]
        C5["<b>异步代码测试（第五章）</b><br/>• 测试超时<br/>• 测试取消<br/>• 检测未等待的协程"]
        C6["<b>使用 monkeypatch 修改运行环境（第六章）</b><br/>• 临时替换环境变量与模块属性<br/>• 测试结束自动还原"]
        C2 -->|"测试要用的对象怎么建、怎么清理"| C3
        C3 -->|"模型后端和外部服务不能真调"| C4
        C4 -->|"被替换的是协程，还要测超时与取消"| C5
        C5 -->|"除了依赖对象，还有环境变量和模块属性"| C6
    end
    subgraph D["定位：找到出错的那一行（第七到十章）"]
        direction TB
        C7["<b>使用 pdb 定位 Python 逻辑问题（第七章）</b><br/>• 在失败现场检查变量与执行路径"]
        C8["<b>日志：从调试打印到生产配置（第八章）</b><br/>• logging 的四个组件<br/>• logger 树与 propagate<br/>• 结构化日志与请求上下文"]
        C9["<b>检查异常链和调用栈（第九章）</b><br/>• traceback<br/>• __cause__ 与 __context__"]
        C10["<b>使用 inspect 排查动态调用问题（第十章）</b><br/>• 确认插件、装饰器背后的真实对象"]
        C7 -->|"现场停不下来，就留下执行路径"| C8
        C8 -->|"报错时看完整的因果链"| C9
        C9 -->|"栈里是 wrapper，找真实对象"| C10
    end
    subgraph R["运行时诊断：要运行时证据（第十一到十四章）"]
        direction TB
        C11["<b>使用 tracemalloc 定位 Python 内存增长（第十一章）</b><br/>• 请求前后快照对比，找到分配行"]
        C12["<b>使用 faulthandler 排查卡死（第十二章）</b><br/>• 不崩溃、无日志时转储线程栈"]
        C13["<b>使用 cProfile 判断 Python 热点（第十三章）</b><br/>• 定位 Python 层的耗时函数"]
        C14["<b>使用 py-spy 查看运行中的进程（第十四章）</b><br/>• 不改代码、不重启，从进程外读栈<br/>• dump 看卡点，top / record 采样找热点"]
        C11 -->|"不涨内存，却卡住了"| C12
        C12 -->|"没卡住，只是慢"| C13
        C13 -->|"事先没预埋，进程也不能重启"| C14
    end
    subgraph F["收束（第十五、十六章）"]
        direction TB
        C15["<b>用 pytest-cov 检查测试覆盖范围（第十五章）</b><br/>• 分支覆盖与 term-missing"]
        C16["<b>调试决策树（第十六章）</b><br/>• 按症状选工具的速查表"]
        C15 -->|"所有工具收成一张表"| C16
    end
    C17["<b>附：Java 与 Python 测试调试工具对照（第十七章）</b><br/>• JUnit、Mockito、jstack 等的对应工具"]
    C6 -->|"测试失败，或线上报告症状"| C7
    C10 -->|"原因不在逻辑里，要运行时证据"| C11
    C14 -->|"修复后补回归测试，检查覆盖"| C15
    C16 --> C17
    classDef test fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef dbg fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef rt fill:#fdecea,stroke:#c62828,color:#222
    classDef fin fill:#fff3e0,stroke:#ef6c00,color:#222
    class C2,C3,C4,C5,C6 test
    class C7,C8,C9,C10 dbg
    class C11,C12,C13,C14 rt
    class C15,C16,C17 fin
```

**说明**：

- **pytest 单元测试**：参数化、异常与边界输入的写法，用 marker 把慢测试、GPU 测试分开（[第二章](#二用-pytest-编写单元测试)）。
- **fixture**：用 scope 控制对象建几次，用 yield 做清理，`conftest.py` 让多个测试文件共享（[第三章](#三使用-fixture-管理测试对象)）。
- **Mock**：替换模型后端和外部服务；`async def` 要用 `AsyncMock`，`patch` 要替换被测代码查找的那个名字（[第四章](#四用-mock-隔离模型后端和外部服务)）。
- **异步代码测试**：断言超时和取消的行为，把未等待的协程变成测试失败（[第五章](#五异步代码测试)）。
- **monkeypatch**：临时改环境变量和模块属性，测试结束自动还原；替换的名字要是被测代码查找的那一个（[第六章](#六使用-monkeypatch-修改运行环境)）。
- **pdb**：在失败现场停下来看变量和执行路径（[第七章](#七使用-pdb-定位-python-逻辑问题)）。
- **日志**：从调试打印走到生产配置：四个组件、logger 树、库与应用的分工、结构化日志和请求上下文（[第八章](#八日志从调试打印到生产配置)）。
- **异常链和调用栈**：`raise … from` 保留因果，traceback 读出 `__cause__` 与 `__context__`（[第九章](#九检查异常链和调用栈)）。
- **inspect**：插件、装饰器和动态调用出问题时，确认实际被调用的对象和它的来源（[第十章](#十使用-inspect-排查动态调用问题)）。
- **tracemalloc**：请求前后各拍一张快照，按分配行比较增长量（[第十一章](#十一使用-tracemalloc-定位-python-内存增长)）。
- **faulthandler**：进程卡死、不崩溃也没有日志时，转储每个线程的 Python 栈（[第十二章](#十二使用-faulthandler-排查卡死)）。
- **cProfile**：找出 Python 层耗时最多的函数（[第十三章](#十三使用-cprofile-判断-python-热点)）。
- **py-spy**：事先没预埋、进程不能重启时，从另一个进程读出目标进程每个线程的栈；`dump` 看卡在哪一行，`top` / `record` 采样找热点（[第十四章](#十四使用-py-spy-查看运行中的进程)）。
- **pytest-cov**：看分支覆盖，用 term-missing 列出没有走到的行（[第十五章](#十五用-pytest-cov-检查测试覆盖范围)）。
- **调试决策树**：按症状给出首选工具和命令（[第十六章](#十六调试决策树)）。
- **附：Java 对照**：JUnit、Mockito、JaCoCo、jstack 等在 Python 里的对应工具（[第十七章](#十七附java-与-python-测试调试工具对照)）。

### 1. 本文覆盖的工具

本文不展开完整的测试体系，也不讨论大规模监控平台，而是聚焦 Python 工程师每天会用到的工具：

- **测试**：`pytest`、`unittest.mock`、`pytest-asyncio`、`pytest-cov`；
- **调试**：`pdb`、`logging`、`traceback`、`inspect`；
- **运行时诊断**：`tracemalloc`、`faulthandler`、`cProfile`、`py-spy`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：开发验证、故障定位与运行时诊断的衔接
flowchart TB
    A[开发者提交改动] --> B[pytest 收集测试]
    B --> C["<b>准备依赖</b><br/>• fixture 提供对象<br/>• Mock / monkeypatch 替换依赖"]
    C --> D[执行测试并采集覆盖率]
    D -- 测试失败 --> F["<b>开发者定位</b><br/>• pdb<br/>• logging<br/>• traceback<br/>• inspect"]
    E[线上监控或用户报告症状] --> F
    F -- 需要运行时证据 --> G["<b>工程师采集诊断数据</b><br/>• tracemalloc 内存<br/>• faulthandler 栈<br/>• cProfile 耗时<br/>• py-spy 进程外读栈"]
    F -- 原因已明确 --> H[修复并补回归测试]
    G --> H
    H --> B
```

测试由开发者在本地或 CI 触发；线上诊断由症状触发，不必先重跑测试。两条路径最终都回到回归测试。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 用 pytest 编写单元测试 | 基本结构、边界输入、自定义 marker |
| 三 | 使用 fixture 管理测试对象 | scope 与 yield、`conftest.py` 共享 |
| 四 | 用 Mock 隔离模型后端和外部服务 | Mock 与 AsyncMock、patch 替换模块中的对象 |
| 五 | 异步代码测试 | 测试超时、测试取消、检测未等待的协程 |
| 六 | 使用 monkeypatch 修改运行环境 | 环境变量、属性与路径的临时替换 |
| 七 | 使用 pdb 定位 Python 逻辑问题 | 在失败现场检查变量与执行路径 |
| 八 | 日志：从调试打印到生产配置 | 四个组件、logger 树与 propagate、库与应用分工、结构化日志、请求上下文、与 SLF4J 对照 |
| 九 | 检查异常链和调用栈 | traceback 与 `__cause__/__context__` |
| 十 | 使用 inspect 排查动态调用问题 | 确认插件、装饰器与动态调用背后的真实对象 |
| 十一 | 使用 tracemalloc 定位 Python 内存增长 | 快照对比找到分配来源 |
| 十二 | 使用 faulthandler 排查卡死 | 转储线程栈 |
| 十三 | 使用 cProfile 判断 Python 热点 | 定位 Python 层性能热点 |
| 十四 | 使用 py-spy 查看运行中的进程 | 从进程外读栈的原理<br/>`dump` 查卡死<br/>`top` / `record` 采样<br/>与 faulthandler、cProfile 对照<br/>权限与容器 |
| 十五 | 用 pytest-cov 检查测试覆盖范围 | 分支覆盖与 term-missing |
| 十六 | 调试决策树 | 按症状选工具的速查表 |
| 十七 | 附：Java 与 Python 测试调试工具对照 |  |
| 十八 | 本文小结 |  |
| 十九 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、用 pytest 编写单元测试

### 1. 基本测试结构

项目通常采用如下结构：

```text title="src/ 与 tests/ 分开的项目结构"
project/
├── src/
│   └── inference/
│       ├── batching.py
│       ├── backend.py
│       └── errors.py
├── tests/
│   ├── test_batching.py
│   └── test_backend.py
└── pyproject.toml
```

安装依赖：

```bash title="安装 pytest、pytest-asyncio、pytest-cov"
python -m pip install pytest pytest-asyncio pytest-cov
```

运行测试：

```bash title="按目录、文件、用例、关键字运行 pytest"
pytest
pytest -q
pytest tests/test_batching.py
pytest tests/test_batching.py::test_split_batches
pytest -k "batch"
```

常用参数：

```bash title="pytest 常用参数：-x、-vv、-s、--tb"
pytest -x                 # 第一个失败后停止
pytest -vv                # 输出详细信息
pytest -s                 # 保留 print 输出
pytest --tb=short         # 简化 traceback
pytest --tb=long          # 完整 traceback
pytest --lf               # 只运行上次失败的测试
pytest --pdb              # 失败后自动进入 pdb
```

### 2. 测试边界输入

AI-Infra 中常见的边界包括空输入、最大 batch、非法 shape 和无效 dtype。

```python title="split_batches 的边界输入测试：空输入、最大 batch、非法 shape"
import pytest

from inference.batching import split_batches


@pytest.mark.parametrize(
    ("items", "batch_size", "expected"),
    [
        ([], 4, []),
        ([1], 4, [[1]]),
        ([1, 2, 3, 4], 2, [[1, 2], [3, 4]]),
        ([1, 2, 3, 4, 5], 2, [[1, 2], [3, 4], [5]]),
    ],
)
def test_split_batches(items, batch_size, expected):
    assert split_batches(items, batch_size) == expected


@pytest.mark.parametrize("batch_size", [0, -1])
def test_split_batches_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="positive"):
        split_batches([1, 2], batch_size)
```

使用 `pytest.mark.parametrize` 可以避免为相似输入重复编写测试。

### 3. 自定义 marker 分类测试

AI-Infra 项目中，部分测试需要 GPU 或执行时间较长，不适合每次提交都运行。可以通过自定义 marker 分类：

```python title="用 @pytest.mark.slow 与 @pytest.mark.gpu 分类测试"
import pytest


@pytest.mark.slow
def test_large_batch_throughput():
    ...


@pytest.mark.gpu
def test_inference_on_cuda():
    ...
```

在 `pyproject.toml` 中注册 marker，避免警告：

```toml title="pyproject.toml 里注册 marker"
[tool.pytest.ini_options]
markers = [
    "slow: 执行时间较长的测试",
    "gpu: 需要 GPU 的测试",
]
```

按 marker 筛选测试：

```bash title="按 marker 筛选：跳过 GPU、只跑慢测、冒烟"
pytest -m "not gpu"         # CI 中跳过 GPU 测试
pytest -m "slow"            # 只运行慢速测试
pytest -m "not slow and not gpu"  # 快速冒烟测试
```

## 三、使用 fixture 管理测试对象

`fixture` 适合创建测试所需的后端、配置和临时资源。

```python title="FakeBackend 与 backend fixture"
import pytest


class FakeBackend:
    def __init__(self):
        self.started = False
        self.calls = []

    async def start(self):
        self.started = True

    async def stop(self):
        self.started = False

    async def predict(self, inputs):
        self.calls.append(inputs)
        return {"output": inputs}


@pytest.fixture
def backend():
    return FakeBackend()
```

测试生命周期：

```python title="测试 backend 的 start / stop 生命周期"
@pytest.mark.asyncio
async def test_backend_lifecycle(backend):
    assert backend.started is False

    await backend.start()
    assert backend.started is True

    await backend.stop()
    assert backend.started is False
```

对于临时文件、环境变量和配置，可以使用内置 fixture：

```python title="tmp_path 与 monkeypatch 内置 fixture"
def test_load_config(tmp_path, monkeypatch):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("batch_size: 8")

    monkeypatch.setenv("CONFIG_PATH", str(config_file))

    config = load_config()

    assert config.batch_size == 8
```

### 1. fixture 的 scope 和 yield

默认情况下，fixture 在每个测试函数执行前重新创建。对于代价较高的资源（如加载模型、建立连接池），可以使用 `scope` 控制生命周期：

```python title='scope="session" 的 fixture 与 yield 清理'
@pytest.fixture(scope="session")
def model():
    """整个测试会话只加载一次。"""
    return load_model("test-model")


@pytest.fixture(scope="module")
def db_connection():
    """每个测试模块共享一个连接。"""
    conn = create_connection()
    yield conn      # yield 之前是 setup，之后是 teardown
    conn.close()
```

`yield` fixture 在 `yield` 之后的代码作为 teardown 执行；只要 setup 已到达 `yield`，即使测试失败也会清理。进程被强制终止不在此保证内。

| scope | 何时创建 | 谁共享对象 | 何时执行 teardown |
| :--- | :--- | :--- | :--- |
| function（默认） | 每个请求它的测试首次使用时 | 当前测试及其 fixture 依赖 | 当前测试结束 |
| module | 模块内首次请求时 | 同模块内请求它的测试 | 该模块测试结束 |
| session | 会话内首次请求时 | 会话内请求它的测试 | 测试会话结束 |

Table: 非参数化 fixture 的创建、共享与清理时机

参数化 fixture 在同一 scope 内也可能创建多个实例；scope 不是无条件的全局单例保证。

> [!NOTE] 与 Java 对照：fixture 与测试资源生命周期
> function 级 fixture 的 setup / teardown 可类比 JUnit 的 `@BeforeEach` / `@AfterEach`。但 fixture 通过测试参数按需注入，还能依赖其他 fixture；module / session scope 控制共享范围，不直接等同于某一个 JUnit 注解。共享可变对象时，要防止测试相互污染。

三种 scope 的生命周期是一层套一层的。假设 `test_a.py` 里有 `test_1`、`test_2`，`test_b.py` 里有 `test_3`，三个测试都用到上面的 `model`、`db_connection` 和第三章开头的 `backend`（默认 `scope="function"`）：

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

按 pytest 9.0.2 的实现，这层嵌套是 `SetupState`（`_pytest/runner.py`）里的一个栈：栈里是当前测试的节点链 Session → Module → Function，每个 fixture 的清理（`FixtureDef.finish`）挂在与它 scope 对应的节点上。一个测试结束时，`teardown_exact(nextitem)` 从栈顶弹出下一个测试用不到的节点，节点上的清理随之执行。

{% include anim.html name="python-unit-testing-troubleshooting-and-debugging-fixture-scope-steps" title="test_1、test_2、test_3 依次 setup / teardown 时 SetupState 栈上的节点与 fixture 的逐步演示（pytest 9.0.2，省略目录节点 Dir）" %}

**两条规则**：

1. **teardown 按 setup 的逆序执行**：`test_2` 结束时先结束 function 级 fixture，再关 `test_a.py` 的 `db_connection`。本例 `model` 只用了 `return`，没有显式卸载逻辑；真实模型若需释放外部资源，应改用 `yield` 并写出清理步骤。
2. **fixture 只能依赖范围不比自己窄的 fixture**：`db_connection`（module）可以用 `model`（session），反过来让 `model` 依赖一个 function 级的 fixture，pytest 会报 `ScopeMismatch`——外层对象活得比内层长，内层每个测试结束就被拆掉了。

### 2. 使用 conftest.py 共享 fixture

pytest 会自动从 `conftest.py` 文件中收集 fixture，无需显式导入。通常将多个测试模块共用的 fixture 放在 `tests/conftest.py`：

```text title="tests/conftest.py 的位置"
tests/
├── conftest.py          # 共享 fixture：fake_backend, test_config, ...
├── test_batching.py
└── test_backend.py
```

```python title="conftest.py 里的共享 fixture"
# tests/conftest.py
import pytest


@pytest.fixture
def fake_backend():
    return FakeBackend()


@pytest.fixture
def test_config(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("batch_size: 4\nmax_retries: 2")
    return config_file
```

测试文件直接在参数中引用 fixture 名称即可，pytest 按目录层级向上查找 `conftest.py`。

## 四、用 Mock 隔离模型后端和外部服务

单元测试通常不应真的访问外部服务或执行代价高昂的初始化。可以用 `AsyncMock` 模拟异步依赖。

```python title="用 AsyncMock 替代真实后端测试 predict"
from unittest.mock import AsyncMock

import pytest


@pytest.mark.asyncio
async def test_predict_passes_inputs_to_backend():
    backend = AsyncMock()
    backend.predict.return_value = {"embedding": [0.1, 0.2]}

    service = InferenceService(backend)

    result = await service.predict({"text": "hello"})

    assert result == {"embedding": [0.1, 0.2]}
    backend.predict.assert_awaited_once_with({"text": "hello"})
```

模拟异常：

```python title="side_effect 模拟后端超时"
@pytest.mark.asyncio
async def test_predict_translates_backend_timeout():
    backend = AsyncMock()
    backend.predict.side_effect = TimeoutError("backend timeout")

    service = InferenceService(backend)

    with pytest.raises(BackendTimeoutError):
        await service.predict({"text": "hello"})
```

检查调用参数：

```python title="assert_awaited_once 与 await_args 检查调用参数"
backend.predict.assert_awaited_once()
inputs = backend.predict.await_args.args[0]

assert inputs["text"] == "hello"
```

### 1. `Mock` 与 `AsyncMock` 的区别

```python title="Mock 与 AsyncMock 各造一个客户端"
from unittest.mock import Mock, AsyncMock

sync_client = Mock()
async_client = AsyncMock()
```

- 同步函数使用 `Mock`；
- 异步函数使用 `AsyncMock`；
- 不要用普通 `Mock` 模拟需要 `await` 的方法，否则测试可能无法发现协程调用错误。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：AsyncMock 的调用记录与等待记录
flowchart TB
    A[调用 backend.predict] --> B["<b>调用时</b><br/>• 记录 call_args<br/>• 返回协程对象"]
    B -- await 协程 --> C[记录 await_args / await_count]
    C --> D{side_effect 是否设置}
    D -- 否 --> E[返回 return_value]
    D -- 异常 --> F[抛出指定异常]
    D -- 异步函数 --> G[等待函数执行并返回结果]
```

- 调用了 mock，不代表已经等待它；`assert_called_once_with` 不能代替 `assert_awaited_once_with`。
- 上面的超时例子在 `await` 时抛出 `TimeoutError`，不是创建协程时就抛。
- `side_effect` 还支持同步函数和可迭代对象；图中只展开本章用到的路径。

> [!NOTE] 与 Java 对照：Mock、AsyncMock 与 Mockito
> 两边都能预设返回值、异常并验证调用。Mockito 通常围绕 Java 类型与方法工作；Python 的 `Mock` 默认可动态生成属性，需用 `spec` / `autospec` 收紧接口。`AsyncMock` 另外区分调用与等待，不等同于返回一个已完成的 `CompletableFuture`。

### 2. 使用 `patch` 替换模块中的对象

前面的例子直接创建 `AsyncMock()` 并注入，适合构造函数接收依赖的场景。对于已经在模块中绑定的对象，可以使用 `unittest.mock.patch`：

```python title="@patch 替换模块里的 GPUBackend"
from unittest.mock import patch, AsyncMock


@patch("inference.backend.GPUBackend", autospec=True)
def test_service_uses_backend(MockBackend):
    # autospec=True 约束属性与调用签名，不做参数类型检查
    instance = MockBackend.return_value
    instance.predict.return_value = {"result": 42}

    service = create_service()

    assert service.backend is instance
```

也可以作为上下文管理器使用：

```python title="patch 作为上下文管理器"
async def test_patch_as_context_manager():
    with patch("inference.client.httpx.AsyncClient") as MockClient:
        MockClient.return_value.post = AsyncMock(
            return_value={"status": "ok"}
        )
        result = await send_request({"text": "hello"})

    assert result["status"] == "ok"
```

`patch` 与 `monkeypatch` 的区别：

- `patch` 是 `unittest.mock` 提供的，支持 `autospec`（约束属性和调用签名，不检查参数类型）、嵌套替换和装饰器用法，适合替换类、模块级对象；
- `monkeypatch` 是 pytest 内置 fixture，语法更简洁，适合替换环境变量、简单属性和函数。

## 五、异步代码测试

安装并配置 `pytest-asyncio`：

```toml title='pyproject.toml 里 asyncio_mode = "auto"'
[tool.pytest.ini_options]
asyncio_mode = "auto"
```

在支持该配置的 pytest-asyncio 版本中，`auto` 模式会接管收集到的异步测试和异步 fixture，无需逐个标注 `@pytest.mark.asyncio`。如果项目同时使用 Trio 或 AnyIO，应使用 `strict` 模式：asyncio 测试显式标注，异步 fixture 使用 `@pytest_asyncio.fixture`，让各插件只接管自己的测试。事件循环 scope 的配置随插件版本演进，应固定依赖版本。

测试异步函数：

```python title="一个 asyncio 测试：start 后 predict"
@pytest.mark.asyncio
async def test_async_predict(backend):
    await backend.start()

    result = await backend.predict({"value": 1})

    assert result == {"output": {"value": 1}}
```

### 1. 测试超时

下面使用 Python 3.10–3.12 均可用的 `asyncio.wait_for`；`asyncio.timeout()` 上下文管理器需要 Python 3.11+。

```python title="测试超时：慢后端在 asyncio.wait_for 下抛 TimeoutError"
import asyncio

@pytest.mark.asyncio
async def test_request_timeout():
    backend = AsyncMock()

    async def slow_predict(_):
        await asyncio.sleep(10)

    backend.predict.side_effect = slow_predict

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(
            backend.predict({"input": 1}),
            timeout=0.01,
        )
```

### 2. 测试取消

```python title="测试取消：用两个 Event 观察任务确实停下"
@pytest.mark.asyncio
async def test_request_cancellation():
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def slow_request():
        started.set()
        try:
            await asyncio.sleep(10)
        finally:
            stopped.set()

    task = asyncio.create_task(slow_request())

    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert stopped.is_set()
```

这里不仅检查任务收到取消，还检查 `finally` 是否执行，以确认清理逻辑生效。

### 3. 检测未等待的协程

```bash title="同时提升协程警告与不可抛出异常警告"
PYTHONTRACEMALLOC=25 pytest -W error::RuntimeWarning -W error::pytest.PytestUnraisableExceptionWarning
```

也可以使用静态检查工具：

```bash title="ruff 与 mypy 静态检查"
ruff check .
mypy src/
```

未 await 的协程通常在对象回收时发出 `RuntimeWarning`，不一定归属于创建它的测试。将警告升级为异常后，若发生在析构路径，pytest 可能转报 `PytestUnraisableExceptionWarning`，因此同时检查两类警告。`PYTHONTRACEMALLOC=25` 保存分配栈以帮助定位，不负责让测试失败，也不能保证延迟回收的问题都在本次测试内暴露。静态检查依赖启用的规则和类型信息，不能代替等待行为断言。

> 关于 asyncio 事件循环、超时、取消和 `TaskGroup` 的详细机制，参见[《并发、异步与任务协作（中）》](/python-concurrency-asyncio.html)。

## 六、使用 monkeypatch 修改运行环境

`monkeypatch` 适合临时修改：

- 环境变量；
- 配置路径；
- 模块函数；
- 系统时间；
- 外部调用。

```python title="monkeypatch.setenv 注入 BACKEND_URL"
def test_backend_url_from_environment(monkeypatch):
    monkeypatch.setenv("BACKEND_URL", "http://test-backend")

    config = load_config()

    assert config.backend_url == "http://test-backend"
```

替换外部函数：

```python title="monkeypatch.setattr 替换 download_model"
def test_model_path(monkeypatch):
    monkeypatch.setattr(
        "inference.loader.download_model",
        lambda _: "/tmp/fake-model",
    )

    path = load_model("demo")

    assert path == "/tmp/fake-model"
```

注意：必须替换“被测试模块中实际使用的名称”，而不是盲目替换定义它的原始模块。原因在于 `from ... import` 的语义：它在**导入方模块**的命名空间里新建一个名字，指向同一个函数对象，之后两个名字各自独立。

例如：

```python title="service.py 里 from loader import download_model"
# service.py
from loader import download_model
```

此时应替换：

```python title="正确：替换 service.download_model"
monkeypatch.setattr("service.download_model", fake_download)
```

而不是：

```python title="错误：替换 loader.download_model"
monkeypatch.setattr("loader.download_model", fake_download)
```

```mermaid
%% 图：from-import 之后有两个名字指向同一个函数：patch 哪个名字，被测代码才看得到
flowchart TB
    subgraph W["错误：patch loader.download_model 之后"]
        direction TB
        WL["<b>loader.download_model</b><br/>loader 模块里的名字"] --> WF["fake_download"]
        WS["<b>service.download_model</b><br/>被测代码查的名字"] --> WO["<b>原函数</b><br/>测试仍去下载真实模型"]
    end
    subgraph R["正确：patch service.download_model 之后"]
        direction TB
        RL["<b>loader.download_model</b><br/>loader 模块里的名字"] --> RO["原函数"]
        RS["<b>service.download_model</b><br/>被测代码查的名字"] --> RF["<b>fake_download</b><br/>替换生效"]
    end
    classDef bad fill:#fdecea,stroke:#c0392b,color:#7a1f16
    classDef good fill:#e6f4ea,stroke:#4d9a5c,color:#1b4d2a
    class WO bad
    class RF good
```

`service` 里的函数调用 `download_model(...)` 时，在 `service` 模块的全局命名空间里查这个名字。`setattr("loader.download_model", …)` 只把 `loader` 里的名字改指向 fake，`service` 里的名字仍指向原函数，测试照样去下载真实模型。反过来，如果 `service.py` 写的是 `import loader`、调用 `loader.download_model(...)`，每次调用都现查 `loader` 模块的属性，这时替换 `loader.download_model` 才是对的。`unittest.mock.patch` 的目标字符串遵循同一条规则。

> 理解 `monkeypatch` 的替换目标，需要了解 Python 的模块导入和名称绑定机制，参见[《代码如何被执行》](/python-execution-model-code-objects-functions-and-frames.html)的「名称绑定」一章与[《模块与导入系统》](/python-modules-and-the-import-system.html)的「`sys.modules` 缓存」一章。

> [!NOTE] 与 Java 对照：名称替换与 Spring @MockBean
> Spring 的 `@MockBean` 在应用上下文中替换 bean；`patch` / `monkeypatch` 修改的是 Python 模块或对象上的名称绑定，不会自动遍历依赖注入容器。相似的是隔离依赖，差别在替换边界：必须找到被测代码实际查找的名字，并在测试结束后恢复。

## 七、使用 pdb 定位 Python 逻辑问题

最直接的方式是在代码中插入：

```python title="breakpoint()"
breakpoint()
```

或：

```python title="pdb.set_trace()"
import pdb

pdb.set_trace()
```

运行测试：

```bash title="带 -s 运行以进入 pdb"
pytest -s tests/test_scheduler.py
```

常用命令：

- **n**：执行下一行
- **s**：进入当前函数调用
- **r**：执行到当前函数返回
- **c**：继续运行
- **p variable**：打印变量
- **pp variable**：格式化打印变量
- **l**：查看当前代码
- **w**：查看调用栈
- **u**：向上移动调用栈
- **d**：向下移动调用栈
- **q**：退出调试

测试失败时自动进入调试器：

```bash title="pytest --pdb 失败时自动进调试器"
pytest --pdb
```

只调试某个测试：

```bash title="只调试一个测试用例"
pytest -s tests/test_scheduler.py::test_timeout_request
```

在 AI-Infra 代码中，断点通常应放在：

- 请求进入调度器的位置；
- batch 形成的位置；
- 后端调用前；
- 异常转换的位置；
- 任务取消的回调中；
- 生命周期状态变化的位置。

## 八、日志：从调试打印到生产配置

日志有两个不同的使用场景：**调试期**临时开 `DEBUG` 看清执行路径，和**生产期**作为常态的可观测性手段。前者关心"现在想看什么"，后者关心"出问题时能不能查到"。本章先讲前者，再讲后者的配置。

### 1. 用日志替代盲目打印

调试异步和并发代码时，`print()` 往往无法说明日志来自哪个任务。应使用结构化日志或至少带上关键上下文。

```python title="带 request_id 与任务名的结构化日志"
import logging

logger = logging.getLogger(__name__)


async def predict(self, request_id, inputs):
    logger.debug(
        "prediction started request_id=%s model=%s",
        request_id,
        self.model_name,
    )

    try:
        result = await self.backend.predict(inputs)
    except Exception:
        logger.exception(
            "prediction failed request_id=%s model=%s",
            request_id,
            self.model_name,
        )
        raise

    logger.debug(
        "prediction finished request_id=%s model=%s",
        request_id,
        self.model_name,
    )
    return result
```

启用调试日志：

```bash title="pytest 里开 log_cli 看 DEBUG 日志"
pytest -o log_cli=true --log-cli-level=DEBUG
```

或在应用中：

```python title="应用里 logging.basicConfig 到 DEBUG"
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
```

调试日志建议包含：

- request ID；
- task 名称；
- 组件或服务名；
- 关键业务参数；
- 状态变化；
- 调用耗时；
- 异常阶段。

不要直接记录密钥、敏感数据或大型数据结构。

### 2. logging 的四个组件

上面用的都是 `logger.debug()` 这类调用。要把日志配成生产可用，需要理解 `logging` 模块的四个组件——它们的职责划分和 Logback 几乎一一对应：

| 组件 | 职责 | Logback 对应 |
|---|---|---|
| `Logger` | 日志的入口，按名字组织成树 | `Logger` |
| `Handler` | 决定日志输出到哪里（stdout、文件、网络） | `Appender` |
| `Formatter` | 决定日志长什么样 | `Layout` / `Encoder` |
| `Filter` | 决定哪些记录被放过，可以改写记录 | `Filter` |

Table: logging 的四个组件与 Logback 对应

一条日志的流动路径是：`Logger` → `Filter` → 沿 logger 树向上传播 → 各级 `Handler` → `Formatter` → 输出。其中有两道级别判断：第一道是发出日志的那个 logger 的**有效级别**（自己没设级别就取最近一个设了级别的祖先的），第二道是每个 Handler 自己的级别。向上传播时**不再检查祖先 logger 的级别和 Filter**，只检查祖先身上每个 Handler 的级别：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一条日志记录从 logger 到输出：logger 级别、Handler 级别与向上传播
flowchart TB
    A["<b>logger.debug(...)</b><br/>在 inference.backends.torch 上调用"] --> B{"级别 ≥ logger 的有效级别<br/>且 Filter 放行？"}
    B -- 否 --> X["丢弃"]
    B -- 是 --> D["<b>当前 logger 上的每个 Handler</b><br/>记录级别 ≥ Handler 级别且 Handler 的 Filter 放行<br/>→ Formatter 格式化，输出一次"]
    D --> P{"propagate 为 True<br/>且还有父 logger？"}
    P -- "是：换到父 logger" --> D
    P -- 否 --> Z["结束"]
```

路径上每经过一个放行的 Handler 就输出一次，所以子 logger 和 root 各挂一个 Handler 时，同一条日志会出现两遍（下一节末尾）。

```python title="Logger、Handler、Formatter 手工装配一遍"
import logging
import sys

logger = logging.getLogger("inference")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(
    logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s [%(process)d] %(message)s"
    )
)
logger.addHandler(handler)
```

注意**级别有两道关卡**：`Logger` 的级别和 `Handler` 的级别。日志要先通过 logger 的级别，再通过 handler 的级别才会被输出。一个常见困惑是"设了 `logger.setLevel(DEBUG)` 但看不到 DEBUG 日志"——通常是整棵 logger 树上**没有任何 Handler**：记录一路传到 root 也没遇到 Handler，就交给兜底的 `logging.lastResort`，它的级别是 `WARNING`，DEBUG 被丢掉；或者路径上的 Handler 自己设了更高的级别（`Handler` 的默认级别是 `NOTSET` = 0，放行一切）。root 默认的 `WARNING` 来自模块里的 `RootLogger(WARNING)`，`logging.basicConfig` 只在传了 `level` 时才改它；它只在发出日志的 logger 自己没设级别、有效级别取自 root 时起作用，向上传播时不检查。

{% include anim.html name="python-unit-testing-troubleshooting-and-debugging-logging-propagate-steps" title="一条 DEBUG 记录沿 logger 树向上传播的逐步演示：两个 Handler 各输出一遍；整棵树没有 Handler 时交给 lastResort（CPython 3.12 Logger.callHandlers）" %}

### 3. logger 的树结构与 propagate

`logging.getLogger(__name__)` 这个写法之所以是惯例，是因为 logger 的名字用 `.` 分隔构成一棵树：

- **root**
  - inference
    - inference.engine
    - inference.backends
      - inference.backends.torch

日志记录默认会**向上传播**（propagate）到所有祖先 logger 的 handler。这带来两个实用后果：

**其一，只需在根部配一次 handler**，所有子 logger 的日志都会流到它。

**其二，可以按模块粒度调级别**，这在排查问题时非常有用：

```python title="按模块粒度调日志级别、压掉啰嗦的第三方库"
# 全局 INFO，但把某个模块单独开到 DEBUG
logging.getLogger("inference").setLevel(logging.INFO)
logging.getLogger("inference.backends.torch").setLevel(logging.DEBUG)

# 反过来，压掉过于啰嗦的第三方库
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
```

最后这一条在 AI-Infra 项目里几乎必备——`httpx`、`urllib3`、`filelock`、`transformers` 在 DEBUG 级别下会淹没你真正想看的日志。

如果同一条日志出现了两遍，通常是**同时给子 logger 和 root 加了 handler**，而 `propagate` 还是默认的 `True`。要么只在一处加 handler，要么显式关闭传播：

```python title="logger.propagate = False 关闭传播"
logger.propagate = False
```

### 4. 库与应用的责任分工

**库（library）只创建 logger，不配置输出。**

```python title="库代码里正确的做法：只 getLogger"
# 库代码里：正确
import logging

logger = logging.getLogger(__name__)


def predict(x):
    logger.debug("predicting shape=%s", x.shape)
    ...
```

```python title="库代码里错误的做法：basicConfig 与 addHandler"
# 库代码里：错误
logging.basicConfig(level=logging.DEBUG)      # 篡改了调用方的全局配置
logger.addHandler(logging.StreamHandler())    # 强加输出，可能导致重复日志
```

原因是 `basicConfig()` 配置的是 **root logger**，属于应用的决策权。库擅自调用它，会覆盖或干扰使用者自己的日志配置——而使用者往往完全不知道是哪个依赖干的。

**应用（application）在入口处配置一次输出。**

```python title="应用入口处配置一次 root logger"
# main.py / cli.py：应用入口
import logging
import sys


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
        force=True,        # 覆盖已有配置，避免被依赖抢先配置过
    )
    for noisy in ("httpx", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
```

Python 3 中，日志记录通过级别过滤后，如果 logger 及其传播路径上没有 handler，会由默认的 `logging.lastResort` 将 WARNING 及以上消息写到 stderr。`"No handlers could be found"` 是 Python 2 时代的提示。库若希望未配置时保持安静，可以在包级 logger 上添加 `NullHandler`：

```python title="库的 __init__.py 里加 NullHandler"
# 库的 __init__.py
import logging

logging.getLogger(__name__).addHandler(logging.NullHandler())
```

`NullHandler` 不输出，但也不关闭传播；应用配置了祖先 logger 的 handler 后，仍可接收库日志。判断是否使用 `lastResort` 看的是有没有找到 handler，不是有没有 handler 最终输出。

> [!NOTE] 与 Java 对照：库不配置日志与 SLF4J 门面
> Java 库依赖 SLF4J API 而不绑定具体实现，由应用选择 Logback 或 Log4j2。Python 标准库 `logging` 同时提供 API 与处理器，没有相同的门面／绑定分层；“库只取 logger，应用配置输出”解决的是相近的配置归属问题。

### 5. 结构化日志与采集

生产环境的日志要被机器消费（检索、聚合、告警），纯文本不好解析。JSON 格式更合适：

```python title="JsonFormatter：把日志记录输出成 JSON"
import json
import logging


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "pid": record.process,
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        # 把 extra= 传入的自定义字段带上
        for key, value in getattr(record, "extra_fields", {}).items():
            payload[key] = value
        return json.dumps(payload, ensure_ascii=False)
```

生产项目一般不自己写，用现成的库（`python-json-logger`、`structlog`）即可。

**输出到 stdout，不要自己写文件**。容器化部署下，日志采集是平台的职责：容器运行时会捕获 stdout/stderr 交给采集侧。应用自己写文件和做轮转会带来额外问题——文件在容器里、需要挂卷、需要自己处理轮转和清理。

```python title="日志写 stdout 而不是文件"
import logging
import sys

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
# 而不是 logging.FileHandler("/var/log/app.log")
```

配合容器环境还要注意 `PYTHONUNBUFFERED=1`，否则 stdout 会被缓冲，日志出现延迟甚至在崩溃时丢失。

> 容器化部署下的日志采集、`PYTHONUNBUFFERED` 等环境变量设置，见[《Python 项目工程化与生产交付》](/python-engineering-and-production-delivery.html)的容器化一章。

### 6. 注入请求上下文

生产日志最有价值的字段往往是 request ID / trace ID——它让你能把一次请求在各个模块产生的所有日志串起来。但手工在每个 `logger.info()` 里传 request ID 既啰嗦又容易漏。

`contextvars` 配合 `logging.Filter` 可以自动注入：

```python title="用 contextvars 加 logging.Filter 自动注入 request_id"
import contextvars
import logging

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="-"
)


class RequestContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Filter 除了过滤，也可以给记录附加字段
        record.request_id = request_id_var.get()
        return True


handler = logging.StreamHandler()
handler.addFilter(RequestContextFilter())
handler.setFormatter(
    logging.Formatter("%(asctime)s %(levelname)s [%(request_id)s] %(name)s %(message)s")
)
```

在请求入口处设置一次，之后该请求内所有日志自动带上：

```python title="中间件在请求入口设置一次 request_id"
@app.middleware("http")
async def add_request_id(request, call_next):
    token = request_id_var.set(request.headers.get("x-request-id", str(uuid.uuid4())))
    try:
        return await call_next(request)
    finally:
        request_id_var.reset(token)
```

`ContextVar` 的关键性质是它在 asyncio 任务间是隔离的——每个 Task 有自己的上下文副本，并发请求不会互相污染。这一点是它能替代 `threading.local` 用在异步代码里的原因。

> `ContextVars` 的完整机制、与 `threading.local` 的差异、以及在 `TaskGroup` 和线程池中的传播规则，见[《并发、异步与任务协作（中）》的「ContextVar：每个请求一份」一节](/python-concurrency-asyncio.html#1-contextvar每个请求一份)。

### 7. 与 SLF4J + Logback 对照

| 关注点 | Java | Python |
|---|---|---|
| 门面 / API | SLF4J | 无门面，`logging` 本身即标准 |
| 实现 | Logback / Log4j2 | `logging`（标准库） |
| 输出目标 | Appender | Handler |
| 格式 | Layout / Encoder | Formatter |
| 过滤 | Filter | Filter（且可改写记录） |
| 配置方式 | `logback.xml` | 代码配置 / `dictConfig` / `fileConfig` |
| 层级与继承 | logger 名按包名分层 | logger 名按 `__name__` 分层 |
| MDC（诊断上下文） | `MDC.put()`（ThreadLocal） | `ContextVar` + Filter |
| 异步日志 | AsyncAppender | `QueueHandler` + `QueueListener` |
| 惰性格式化 | `log.info("x={}", x)` | `logger.info("x=%s", x)` |

Table: logging 与 SLF4J + Logback 对照

表中最后一行：**Python 也要用惰性格式化**。

```python title="惰性格式化：%s 占位 vs f-string"
# 好：只有该级别真的会输出时才做字符串格式化
logger.debug("shape=%s dtype=%s", tensor.shape, tensor.dtype)

# 坏：无论级别如何，f-string 总会被求值
logger.debug(f"shape={tensor.shape} dtype={tensor.dtype}")
```

在被频繁调用的路径上，被关闭的 DEBUG 日志如果用了 f-string，格式化开销依然存在。这与 SLF4J 推荐 `{}` 占位符而非字符串拼接是同一个道理。

如果日志量本身成为瓶颈，可以像 Logback 的 `AsyncAppender` 一样把 I/O 移出主线程：

```python title="QueueHandler 加 QueueListener 把日志 I/O 移出主线程"
import logging.handlers
import queue

log_queue: queue.Queue = queue.Queue(-1)
queue_handler = logging.handlers.QueueHandler(log_queue)
listener = logging.handlers.QueueListener(log_queue, real_handler)
listener.start()
```

这在异步服务里尤其有意义——写日志是同步 I/O，直接在协程里做会阻塞事件循环。

## 九、检查异常链和调用栈

不要吞掉原始异常：

```python title="raise ... from exc 标明后端超时的因果关系"
async def predict(backend, inputs):
    try:
        return await backend.predict(inputs)
    except TimeoutError as exc:
        raise BackendTimeoutError("prediction timed out") from exc
```

查看完整异常：

```python title="traceback.print_exc 查看完整异常链"
import traceback

try:
    run_inference()
except Exception:
    traceback.print_exc()
```

测试异常链：

```python title="用 __cause__ 测试异常链"
@pytest.mark.asyncio
async def test_exception_cause(service, inputs):
    # service fixture 注入一个 predict 时抛 TimeoutError 的后端
    with pytest.raises(BackendTimeoutError) as exc_info:
        await service.predict(inputs)

    assert isinstance(exc_info.value.__cause__, TimeoutError)
```

如果只写：

```python title="没有 from 的 raise 仍保留隐式上下文"
try:
    run_inference()
except Exception:
    raise RuntimeError("prediction failed")
```

原异常仍在新异常的 `__context__` 中，默认 traceback 也会显示它。`raise ... from exc` 额外设置 `__cause__`，明确“这个错误由那个错误导致”；裸 `raise` 则重抛当前异常。`from None` 只隐藏默认展示中的上下文，`__context__` 本身仍可读取。

## 十、使用 inspect 排查动态调用问题

插件、装饰器和适配器出问题时，可以使用 `inspect` 检查实际对象。

```python title="inspect 查看插件的模块、源文件与签名"
import inspect

print(inspect.getmodule(plugin))
print(inspect.getsourcefile(plugin.__class__))
print(inspect.signature(plugin.predict))
print(plugin.__class__.__mro__)
```

检查异步函数：

```python title="iscoroutinefunction 检查插件是否真是异步实现"
if not inspect.iscoroutinefunction(plugin.predict):
    # 插件声明为异步接口但实际是同步实现，
    # 需要用 run_in_executor 包装以避免阻塞事件循环
    original = plugin.predict

    async def async_wrapper(*args, **kwargs):
        return await asyncio.to_thread(original, *args, **kwargs)

    plugin.predict = async_wrapper
```

这可以快速发现：

- 加载的不是预期插件；
- 方法被装饰器替换；
- 本应异步的方法实际是同步函数；
- 运行环境使用了旧版本代码；
- 子类继承关系不符合预期。

> 反射与 `__init_subclass__` 注册见[《动态机制（上）》](/python-dynamic-mechanisms-reflection-and-class-creation.html)，插件的发现与契约检查见[《动态机制（下）》](/python-dynamic-mechanisms-building-a-plugin-system.html)。

## 十一、使用 tracemalloc 定位 Python 内存增长

```python title="tracemalloc 快照对比定位内存增长点"
import tracemalloc

tracemalloc.start()

snapshot_before = tracemalloc.take_snapshot()

run_requests()

snapshot_after = tracemalloc.take_snapshot()

for statistic in snapshot_after.compare_to(
    snapshot_before,
    "lineno",
)[:10]:
    print(statistic)
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：请求前后快照到分配行增长量的定位路径
flowchart TB
    A[启动 tracemalloc] --> B[请求前快照 before]
    B --> C[运行同一批请求]
    C --> D[请求后快照 after]
    D --> E["<b>after.compare_to before</b><br/>按 lineno 汇总差值"]
    B --> E
    E --> F["<b>读差值</b><br/>• 检查 size_diff / count_diff<br/>• 回查增长的分配行"]
```

- 差值表示两次快照间仍被追踪的分配净增长，不是期间累计分配量。
- 分配行指出内存从哪里申请，不直接说明是谁仍持有引用。
- 应先预热，再比较相同负载的多轮快照，区分缓存增长和持续泄漏。

命令行调试：

```bash title="用 PYTHONTRACEMALLOC 环境变量开启追踪"
PYTHONTRACEMALLOC=25 python app.py
```

需要注意：

- `tracemalloc` 主要追踪 Python 分配；
- 不能完整反映 C/C++ 扩展内存；
- 不能直接反映 GPU 显存；
- RSS 增长但 `tracemalloc` 无明显变化时，应检查原生库、mmap 或框架分配器。

先查看垃圾回收统计；它不能直接判断某个对象被谁引用：

```python title="gc.collect 后看 gc.get_stats"
import gc

gc.collect()
print(gc.get_stats())
```

对于特定对象，可以使用：

```python title="weakref.ref 检查对象是否已释放"
import weakref

reference = weakref.ref(obj)
del obj
gc.collect()

assert reference() is None
```

> 关于 Python 引用计数、分代 GC、pymalloc 分配器以及 GPU 显存管理的完整讨论，参见[《Python 内存管理与优化》](/python-memory-management-and-optimization.html)。

## 十二、使用 faulthandler 排查卡死

`-X faulthandler` 或 `enable()` 默认在段错误等致命信号发生时转储 Python 栈，并不会因为进程“长时间无响应”就自动输出：

```bash title="python -X faulthandler 启用"
python -X faulthandler app.py
```

也可以在代码中启用：

```python title="代码里 faulthandler.enable()"
import faulthandler

faulthandler.enable()
```

排查卡死时，需要在可能阻塞的操作之前额外注册定时转储。下面两段接在上述 `import faulthandler` 之后执行：

```python title="每 10 秒转储所有线程调用栈"
faulthandler.dump_traceback_later(10, repeat=True)
```

取消定时转储：

```python title="取消定时转储"
faulthandler.cancel_dump_traceback_later()
```

Unix 上也可预先注册用户信号，卡死时从另一个终端执行 `kill -USR1 <pid>`；Windows 不支持 `register()`：

```python title="Unix 上按需触发线程栈转储"
import faulthandler
import signal

faulthandler.register(signal.SIGUSR1, all_threads=True)
```

这对排查以下问题很有用：

- 线程死锁；
- 事件循环被同步调用阻塞；
- 某个线程卡在锁上；
- 外部调用长时间不返回；
- 服务看似存活但没有处理请求。

> [!NOTE] 与 Java 对照：faulthandler 与线程转储
> `jstack` / `kill -3` 常用于获取 JVM 线程现场；`faulthandler` 也能提供线程栈，但通常需要预先启用定时或用户信号转储。Python 3.10–3.12 的这些接口主要给出 Python 栈，不是完整的原生栈或 asyncio Task 清单；线程卡在 C/CUDA 内部时，还需原生调试器或专用分析器。事先没有预埋时，最接近 `jstack <pid>` 的是 `py-spy dump --pid`（[第十四章](#十四使用-py-spy-查看运行中的进程)）。

## 十三、使用 cProfile 判断 Python 热点

对单个函数进行分析：

```bash title="cProfile 按累计时间排序输出"
python -m cProfile -s cumulative script.py
```

生成可视化分析文件：

```bash title="cProfile 输出到 profile.out"
python -m cProfile -o profile.out script.py
```

使用 `pstats` 查看：

```python title="pstats 读取并打印前 20 条"
import pstats

stats = pstats.Stats("profile.out")
stats.sort_stats("cumulative")
stats.print_stats(20)
```

适合定位：

- Python 层循环；
- 高频函数调用；
- 序列化耗时；
- 过多的属性访问；
- 不必要的对象转换。

如果主要时间消耗在 C/CUDA 调用中，`cProfile` 只能看到 Python 等待调用的表面，不能替代底层运行时分析工具。程序已经在线上运行、不能用 `cProfile` 重新启动时，用 `py-spy record` 采样（[第十四章](#十四使用-py-spy-查看运行中的进程)）。

## 十四、使用 py-spy 查看运行中的进程

faulthandler 要在进程启动前预埋，cProfile 要用它来启动程序。引言里的第二个场景两样都没有：训练进程已经跑了几个小时，没有注册任何信号转储，日志停在四十分钟前，重启就丢了现场。[py-spy](https://github.com/benfred/py-spy) 从另一个进程读目标进程的内存，把每个线程的 Python 栈还原出来，不改代码、不重启、不在目标进程里执行任何东西。下文以 py-spy [v0.4.1](https://github.com/benfred/py-spy/releases/tag/v0.4.1)（2025-07-31 发布，README 列出支持 CPython 3.3–3.13）为准，命令行参数对照该 tag 的 `src/config.rs`。

### 1. py-spy 怎么从进程外读栈

![py-spy 从进程外读出 Python 栈](/img/in-post/python-unit-testing-py-spy-remote-read.svg)

**说明**：

- **起点是 `_PyRuntime`**：解释器带符号表时，py-spy 按符号找到它的地址；符号被剥掉时，扫描 BSS 段里布局像 `PyInterpreterState` 的地址（py-spy README「How does py-spy work?」）。
- **线程是一条链表**：`PyInterpreterState.threads.head` 指向最新创建的线程，沿 `PyThreadState.next` 走到 `NULL`，就拿到所有线程；`native_thread_id` 是操作系统看到的线程号（CPython 3.12 `Include/internal/pycore_interp.h`、`Include/cpython/pystate.h`）。
- **帧也是一条链表**：3.12 里从 `PyThreadState.cframe->current_frame` 找到栈顶的 `_PyInterpreterFrame`，沿 `previous` 走到栈底。每一帧的 `f_code` 给出文件名和函数名，`prev_instr` 是正在执行的字节码，用代码对象的 `co_linetable` 换算成行号（`Include/internal/pycore_frame.h`）。
- **每个版本一套布局**：这些结构的字段偏移随 CPython 版本变化，py-spy 用 bindgen 为每个版本生成一套 Rust 结构定义，按目标进程的版本选用。
- **读内存的系统调用**：Linux 用 `process_vm_readv`，macOS 用 `vm_read`，Windows 用 `ReadProcessMemory`。默认每次取样前暂停目标进程、读完继续；`--nonblocking` 不暂停，代价是偶尔读到前后不一致的帧（README「How can I avoid pausing the Python program?」）。
- **faulthandler 走的是同一条链**：`Python/traceback.c` 的 `_Py_DumpTracebackThreads` 从 `PyInterpreterState_ThreadHead` 开始，逐个线程沿 `cframe->current_frame` 和 `previous` 写出栈。区别在于谁来走：faulthandler 的信号处理函数和看门狗线程在目标进程里，所以必须事先装好；py-spy 在进程外，什么时候想看就什么时候 attach。

### 2. dump：卡死的进程停在哪一行

```bash title="py-spy dump 的常用参数"
py-spy dump --pid 12345                  # 每个线程当前的 Python 栈
py-spy dump --pid 12345 --locals         # 同时打印每一帧的参数和局部变量（-ll 更详细）
py-spy dump --pid 12345 --native         # 连同 C/C++ 扩展的帧
py-spy dump --pid 12345 --subprocesses   # 连同所有子进程
py-spy dump --pid 12345 --json           # JSON 输出，便于脚本比较
```

输出的格式（按 v0.4.1 `src/dump.rs` 的打印语句整理，尖括号是占位，不是某次运行的输出）：

```text title="py-spy dump 的输出格式"
Process <pid>: <命令行>
Python v<版本> (<解释器路径>)

Thread <线程号> (<idle | active | active+gil>): "<线程名>"
    <函数名> (<文件>:<行号>)
    <调用者函数名> (<文件>:<行号>)
    ...
```

每个线程一段，栈顶在上；括号里的状态是 py-spy 向操作系统查到的线程活动（Linux 读 `/proc/<pid>/stat`），`gil` 表示该线程此刻持有 GIL。`dump` 不过滤空闲线程，所有线程都会列出来，这正是排查卡死需要的。

回到引言的训练任务，用 `torchrun` 启动的四个 rank，其中一个已经退出：

1. 找到 `torchrun` 的 pid，执行 `sudo py-spy dump --pid <torchrun 的 pid> --subprocesses`，每个 worker 进程各输出一段，段首是它的 pid 和命令行。
2. 读每个存活 rank 的 `MainThread`，看它的栈从训练代码的哪一行进入等待。gloo 这类 CPU 后端的集合通信在调用处同步等待，栈会停在 `dist.all_reduce` 那一行（再往上是 `torch/distributed/distributed_c10d.py` 里的几层函数）；NCCL 后端的集合通信只把 kernel 排进 CUDA 流就返回，CPU 要到下一个需要 GPU 结果的地方才停下来，比如 `loss.item()`。线程状态是 `idle`（在 C++ 里等待，不占 CPU）。三个存活 rank 停在同一处，输出里少了一个 rank，等的就是它。
3. 加 `--locals` 看 `train_step` 那一帧的局部变量，确认三个 rank 卡在同一个 step。
4. 要看 Python 帧下面停在哪个 C++ 函数里，加 `--native`。v0.4.1 只在 Linux（x86-64、ARM）和 Windows x86-64 上支持 `--native`，而且不能和 `--nonblocking` 同时用。

`dump` 看到的是线程的栈。asyncio 服务里，挂起在 `await` 上的 Task 不在任何线程的帧链上，`dump` 看不到它们；事件循环线程如果停在某个同步调用里（第五章说的阻塞事件循环），`dump` 能直接指出是哪一行。要列出挂起的 Task，用 asyncio 自己的 `asyncio.all_tasks()` 和 `Task.print_stack()`。

### 3. top 与 record：采样看时间花在哪

```bash title="py-spy top 与 record"
py-spy top --pid 12345                                         # 类似 Unix top，实时刷新各函数的耗时占比
py-spy record -o profile.svg --pid 12345 --duration 60         # 采样 60 秒，输出火焰图
py-spy record -o profile.json --format speedscope --pid 12345  # speedscope 格式
py-spy record -o profile.svg -- python serve.py                # 由 py-spy 启动程序（不需要 root）
```

`record` 默认每秒采样 100 次（`--rate`），`--duration` 默认不限、按 Ctrl-C 结束；`--format` 可选 `flamegraph`（默认）、`speedscope`、`chrometrace`、`raw`。每次采样取一次所有线程的栈，最后按「栈出现的次数」统计：采 60 秒、每秒 100 次，每个线程是 6000 个样本，某个函数出现在其中 1500 个样本的栈上，就说明大约 25% 的时间在它（或它调用的函数）里。采样间隔是 10 毫秒，单次调用远短于 10 毫秒的函数只在调用足够多时才会被采到，比例仍是对的。

决定样本里留下什么的几个参数：

- **`--idle`**：`record` 和 `top` 默认丢掉空闲线程的样本。对一个卡死的进程（所有线程都在等），不加 `--idle` 的火焰图几乎是空的：查卡死用 `dump`，或者 `record --idle`。
- **`--gil`**：只保留持有 GIL 的线程的样本，用来看「谁在争 GIL」；`top` 视图里另有一列 `%GIL`。C 扩展在长时间计算时会释放 GIL（PyTorch 的算子绑定在调用 C++ 前释放 GIL），加 `--gil` 后这些计算就从样本里消失了，所以它不能用来回答「时间花在哪」。
- **`--subprocesses`**：DataLoader worker、`multiprocessing` 进程池、gunicorn worker 都是子进程，加上它 py-spy 会跟踪新建的子进程，火焰图里每个子进程挂在父进程下面。
- **`--native`**：把 C/C++ 扩展的帧也采进来，能看到时间落在扩展里的哪个函数（平台限制同上）。

### 4. 与 faulthandler、cProfile 对照

| 对比项 | faulthandler | py-spy dump | py-spy top / record | cProfile |
|---|---|---|---|---|
| 在哪运行 | 目标进程内（信号处理函数、看门狗线程） | 另一个进程 | 另一个进程 | 目标进程内（每次调用、返回都进钩子） |
| 事先要做什么 | `enable()` / `register()` / `dump_traceback_later()` | 无 | 无 | 用 `python -m cProfile` 启动，或在代码里 `enable()` |
| 能否查已在运行的进程 | 只有事先装好才行 | 能 | 能 | 不能 |
| 得到什么 | 一次栈快照 | 一次栈快照（可带局部变量） | 统计：各函数在样本中的占比 | 精确的调用次数与累计时间 |
| 覆盖哪些线程 | 所有线程 | 所有线程，标出 idle / active / gil | 默认只算活跃线程 | 只算调用 `enable()` 的那个线程 |
| 原生帧 | 没有 | `--native` | `--native` | 只看到 C 函数的调用入口 |
| 对目标进程的影响 | 只在转储时 | 读栈时短暂暂停 | 每秒暂停 `--rate` 次，`--nonblocking` 可不暂停 | 每次调用都多执行钩子，调用越密集额外开销越大 |
| 权限 | 无 | 需要 ptrace 权限 | 需要 ptrace 权限（自己启动的子进程除外） | 无 |

Table: faulthandler、py-spy、cProfile 对照

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：按进程状态与事先准备选择 faulthandler、py-spy 或 cProfile
flowchart TB
    A{"进程还在跑吗？"} -- 卡住了 --> B{"事先预埋了 faulthandler？"}
    A -- 在跑，但慢 --> E{"能重启、能改启动命令？"}
    B -- 是 --> C["<b>faulthandler</b><br/>• kill -USR1 进程号<br/>• 或等定时转储"]
    B -- 否 --> D["<b>py-spy dump</b><br/>• 所有线程当前的栈<br/>• --locals、--native、--subprocesses"]
    E -- 能，要精确调用次数 --> F["<b>cProfile</b><br/>• python -m cProfile -o profile.out"]
    E -- 不能，或在线上 --> G["<b>py-spy top / record</b><br/>• 采样，不重启<br/>• 卡死时加 --idle"]
```

### 5. 权限：ptrace、容器与 macOS

py-spy 读的是另一个进程的内存，操作系统按调试器的规则检查权限（README「When do you need to run as sudo?」及 Docker、Kubernetes 两节）：

- **Linux**：默认 attach 一个不是自己子进程的进程需要 root，即 `sudo py-spy dump --pid <pid>`；由 py-spy 启动的程序（`py-spy record -- python serve.py`）是它的子进程，不需要 root。这条限制来自 Yama 的 [`kernel.yama.ptrace_scope`](https://www.kernel.org/doc/html/latest/admin-guide/LSM/Yama.html)：1 表示只能 ptrace 自己的后代进程，0 放开到同一用户的所有进程。
- **Docker**：容器默认的 seccomp 配置拦截 `process_vm_readv`，容器里的 root 也会报权限错误。启动容器时加 `--cap-add SYS_PTRACE`（改完要重启容器），或者在宿主机上对容器里的进程运行 py-spy。
- **Kubernetes**：默认不给 `SYS_PTRACE`。在容器的 `securityContext.capabilities.add` 里加上它（会重建 Pod，卡死的现场也就没了）；不想重建时，用临时容器 attach 到正在运行的 Pod：`kubectl debug --profile=general --target=<容器名> <pod 名> --image=python:3.12-slim -it -- bash`，在里面装 py-spy 再 dump。
- **macOS**：总是要 root；`/usr/bin` 下的系统 Python 受 SIP（System Integrity Protection）保护，root 也读不了，要换用其他发行版的 Python 或在 virtualenv 里运行。

线上排查依赖这条路径，所以权限要在出事前准备好：训练与推理镜像里装上 py-spy，部署配置里给调试容器留好 `SYS_PTRACE`。

### 6. 热点不在 Python 层时

py-spy 和 cProfile 都只看得到 CPU 上的执行。GPU kernel 是异步执行的：Python 线程把 kernel 放进队列就返回，等到 `.item()`、`.cpu()` 或 `torch.cuda.synchronize()` 才停下来等 GPU。火焰图里这类同步点占了大块时间，说明 CPU 在等 GPU，真正的耗时要到 GPU 时间线上看：交给 `torch.profiler` 或 NVIDIA Nsight Systems，它们记录每个 kernel 的起止时间，能看出 GPU 是在忙还是在等 CPU 喂数据。反过来，火焰图里时间集中在 tokenize、数据增强、序列化这类纯 Python 代码上，GPU 却很空闲，瓶颈就在 Python 这一侧，用本章的工具继续往下查。

## 十五、用 pytest-cov 检查测试覆盖范围

运行：

```bash title="pytest-cov 输出未覆盖行"
pytest --cov=src --cov-report=term-missing
```

生成 HTML 报告：

```bash title="生成 HTML 覆盖率报告"
pytest \
  --cov=src \
  --cov-report=html
```

查看：

```text title="报告入口文件"
htmlcov/index.html
```

覆盖率重点关注：

- 异常分支；
- 超时和取消分支；
- 生命周期清理；
- 配置失败路径；
- 重试和降级逻辑；
- 插件加载失败路径。

覆盖率高不等于测试质量高。如果测试只执行成功路径，分支覆盖率仍然可能不足。

## 十六、调试决策树

遇到问题时，根据症状选择工具：

| 症状 | 首选工具 | 命令 |
|------|----------|------|
| 测试失败，需要看现场变量 | pdb | `pytest -x --pdb` |
| 不确定执行走了哪个分支 | logging | `pytest -s -o log_cli=true --log-cli-level=DEBUG` |
| 异步代码中出现未 await 的协程 | RuntimeWarning | `pytest -W error::RuntimeWarning` |
| 怀疑 Mock 没有生效 | assert_awaited / call_args | 检查 `mock.call_args_list` |
| 插件加载了错误的实现 | inspect | `inspect.getmodule()` / `inspect.getsourcefile()` |
| 测试通过但不确定覆盖了哪些分支 | pytest-cov | `pytest --cov=src --cov-report=term-missing` |
| Python 进程 RSS 持续增长 | tracemalloc | `PYTHONTRACEMALLOC=25 python app.py` |
| 进程卡死，不崩溃也无日志 | faulthandler | 预埋 `dump_traceback_later(10, repeat=True)` 或 Unix 用户信号转储 |
| 进程卡死，事先什么都没预埋 | py-spy dump | `sudo py-spy dump --pid <pid> --subprocesses` |
| Python 层响应变慢 | cProfile | `python -m cProfile -s cumulative script.py` |
| 线上进程变慢，不能重启 | py-spy record / top | `sudo py-spy record -o profile.svg --pid <pid> --duration 60` |
| 需要快速验证单个函数 | pytest -q | `pytest -q tests/test_backend.py::test_xxx` |
| 需要静态检查类型和风格 | ruff + mypy | `ruff check . && mypy src/` |

Table: 调试决策树：症状、首选工具与命令

## 十七、附：Java 与 Python 测试调试工具对照

下表用于跨主题速查，不表示工具一一等价；使用边界见各章的就近对照。

| 维度 | Java | Python |
|------|------|--------|
| 测试框架 | JUnit 5 | pytest |
| 参数化测试 | `@ParameterizedTest` + `@CsvSource` | `@pytest.mark.parametrize` |
| Mock 框架 | Mockito | `unittest.mock`（`Mock` / `AsyncMock`） |
| 模块级替换 | Spring `@MockBean` / PowerMock | `unittest.mock.patch` / `monkeypatch` |
| 异步测试 | `CompletableFuture` + JUnit | `pytest-asyncio` |
| 测试资源管理 | `@BeforeEach` / `@AfterEach` | fixture（scope + yield） |
| 共享 fixture | `@ExtendWith` / `@TestConfiguration` | `conftest.py` |
| 覆盖率 | JaCoCo | `pytest-cov`（基于 coverage.py） |
| 调试器 | IDE debugger / jdb | pdb / `breakpoint()` |
| 性能分析 | JMH / async-profiler | cProfile / pstats；采样式对应 async-profiler 的是 py-spy record |
| 堆分析 | VisualVM / Eclipse MAT | tracemalloc / objgraph |
| 线程转储 | jstack / `kill -3` | faulthandler（预埋）/ py-spy dump（事后 attach） |
| 日志框架 | SLF4J + Logback | logging |
| 静态检查 | SpotBugs / Error Prone | ruff / mypy / pyright |
| 测试分类 | `@Tag("slow")` | `@pytest.mark.slow` / 自定义 marker |

Table: Java 与 Python 测试调试工具对照

## 十八、本文小结

本文聚焦 Python 工程中最常见的测试和调试工具：

- 使用 `pytest` 编写参数化测试、异常测试和边界测试；
- 使用 `fixture` 管理测试资源；
- 使用 `Mock`、`AsyncMock` 和 `monkeypatch` 隔离外部依赖；
- 使用 `pytest-asyncio` 测试协程、超时和取消；
- 使用 `pdb` 查看实际执行路径；
- 使用 `logging` 记录任务、请求和状态上下文；
- 使用 `traceback` 保留异常链；
- 使用 `inspect` 排查插件、装饰器和动态调用；
- 使用 `tracemalloc` 定位 Python 对象增长；
- 使用 `faulthandler` 排查卡死和线程栈；
- 使用 `cProfile` 定位 Python 层性能热点；
- 使用 `py-spy` 在不改代码、不重启的前提下查看运行中进程的栈和热点；
- 使用 `pytest-cov` 检查分支覆盖情况。

本文的核心不是建立完整的测试理论，而是让开发者在遇到问题时能够快速执行：

```mermaid
%% 图：测试失败的排查流程：从复现到修复，按症状选 pdb / logging / inspect / tracemalloc / faulthandler / py-spy / cProfile
graph TD
    A[复现问题] --> B[查看失败堆栈]
    B --> C{能定位原因?}
    C -- 是 --> H[修复并补回归测试]
    C -- 否 --> D[Mock 隔离依赖]
    D --> E[pdb 检查现场状态]
    E --> F[logging 确认执行路径]
    F --> G{仍无法定位?}
    G -- 动态调用问题 --> I[inspect 检查对象]
    G -- 内存增长 --> J[tracemalloc 分析]
    G -- 进程卡死 --> K[faulthandler 或 py-spy dump 转储线程栈]
    G -- 性能热点 --> L[cProfile 或 py-spy record 分析]
    I --> H
    J --> H
    K --> H
    L --> H
```

## 十九、自测

1. 测试一个 `async def` 的请求处理函数“5 秒内会超时并抛 `TimeoutError`”，要用哪几样东西？真等 5 秒吗？

   <details markdown="1"><summary>答案</summary>

   `pytest-asyncio` 跑协程、`AsyncMock` 替换下游调用让它挂起、`asyncio.timeout()` 或被测代码自己的超时；不真等——把超时参数注入成 0.01 秒，或用假时钟（`freezegun` / 自定义 loop 时间）。

   </details>

2. `Mock` 与 `AsyncMock` 用错会发生什么？`monkeypatch` 与 `patch` 的作用域差别是什么？

   <details markdown="1"><summary>答案</summary>

   用 `Mock` 替换 `async def`，`await mock()` 会报 `TypeError: object Mock can't be used in 'await' expression`；`AsyncMock` 返回可 await 的协程。`monkeypatch`（pytest fixture）在测试结束自动还原；`unittest.mock.patch` 要用上下文管理器或装饰器控制范围，裸 `patch().start()` 忘 `stop` 会泄漏到其他测试。

   </details>

3. 进程卡死没有任何日志，第一步用什么拿到所有线程的栈？

   <details markdown="1"><summary>答案</summary>

   `faulthandler.dump_traceback_later()` 提前注册或 `faulthandler.register(signal.SIGUSR1)`，卡死时发信号把每个线程的 Python 栈打到 stderr；没有预埋的话用 `py-spy dump --pid <pid>`，它从另一个进程读出所有线程的栈，不用重启（Linux 上 attach 非子进程要 root，容器里要 `SYS_PTRACE`）；多进程训练加 `--subprocesses`，要看 C++ 帧加 `--native`，或用 `gdb -p` + `py-bt`。见[第十二章](#十二使用-faulthandler-排查卡死)、[第十四章](#十四使用-py-spy-查看运行中的进程)。

   </details>

4. `except Exception as e: raise RuntimeError("load failed")` 丢了什么？怎么写？

   <details markdown="1"><summary>答案</summary>

   原异常仍保留在新异常的 `__context__` 中，默认 traceback 会展示它。`raise RuntimeError("load failed") from e` 通过 `__cause__` 明确因果关系；裸 `raise` 重抛当前异常。`from None` 隐藏默认展示中的上下文，不会删除 `__context__`。

   </details>

5. `cProfile` 显示热点在 Python 层某函数占 60%，但 GPU 利用率只有 30%——下一步该做什么？

   <details markdown="1"><summary>答案</summary>

   cProfile 默认统计被分析线程中函数调用的经过时间，不是单纯的 CPU 时间，也不直接呈现 GPU 时间线或自动覆盖其他线程。先用 `torch.profiler` / Nsight 看 GPU 是否在等 CPU，再将空隙与 Python 热点对应；只有比例还不足以判断端到端瓶颈。

   </details>

6. 一个推理服务卡住不响应，你执行 `sudo py-spy record -o hang.svg --pid <pid> --duration 30`，火焰图几乎是空的。为什么？该怎么看？

   <details markdown="1"><summary>答案</summary>

   `record`（和 `top`）默认丢掉空闲线程的样本，而卡死的进程里所有线程都在等锁、等 I/O 或等 GPU，状态是 idle，所以几乎没有样本留下。看卡在哪里用 `py-spy dump --pid <pid>`：它不过滤空闲线程，列出每个线程当前的栈并标出 idle / active / gil；或者给 `record` 加 `--idle`。见[第十四章](#十四使用-py-spy-查看运行中的进程)。

   </details>

[^q0]: **验证行为**：`pytest` 的参数化、异常与边界测试，`fixture` 管理资源，`Mock` / `AsyncMock` / `monkeypatch` 隔离外部依赖（模型、GPU、网络），`pytest-asyncio` 测协程、超时与取消，`pytest-cov` 看分支有没有被覆盖；测试要能在没有 GPU 的 CI 上跑，就必须把设备相关的部分隔到边界后面（[第二](#二用-pytest-编写单元测试)至[六章](#六使用-monkeypatch-修改运行环境)、[第十五章](#十五用-pytest-cov-检查测试覆盖范围)）。**出问题从哪里下手**，按现象选工具：异步时序错乱 → `pytest-asyncio` 复现、`asyncio` debug 模式看未 await 的协程与慢回调；Mock 用错 → `AsyncMock` 与 `Mock` 的差别、`patch` 的作用域与目标路径（[第四章](#四用-mock-隔离模型后端和外部服务)、[第五章](#五异步代码测试)）；动态调用找不到实现 → `inspect` 看签名、`__wrapped__`、注册表内容与模块身份（[第十章](#十使用-inspect-排查动态调用问题)）；内存增长 → `tracemalloc` 快照对比、`memray`、`memory_summary()`（[第十一章](#十一使用-tracemalloc-定位-python-内存增长)）；进程卡死 → `faulthandler` 预埋信号 dump 全部线程栈（[第十二章](#十二使用-faulthandler-排查卡死)），事先没预埋就用 `py-spy dump --pid` 从进程外读栈（[第十四章](#十四使用-py-spy-查看运行中的进程)）；慢 → `cProfile` 看 Python 热点（[第十三章](#十三使用-cprofile-判断-python-热点)），线上不能重启时用 `py-spy record` 采样（[第十四章](#十四使用-py-spy-查看运行中的进程)），`torch.profiler` 看 GPU 是否在等 CPU。贯穿的两条：`logging` 带上任务 / 请求上下文，`raise ... from e` 保留异常链——没有这两样，上面的工具拿到的都是残缺的现场（[第八章](#八日志从调试打印到生产配置)、[第九章](#九检查异常链和调用栈)）。[第十六章](#十六调试决策树)是一张决策树。
