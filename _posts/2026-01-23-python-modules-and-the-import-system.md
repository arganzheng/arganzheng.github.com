---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（03）：代码如何被加载——模块与导入系统"
subtitle: "How Code Is Loaded — Modules and the Import System"
tags: [Python]
catalog: true
date: 2026-01-23
updated: 2027-01-02
---

函数要先存在才能被调用，而让它存在的动作是 `import`：找到文件、编译、执行顶层代码、把结果放进一个模块对象。写了 `@register("cuda")` 的后端类能出现在注册表里，唯一的原因是它所在的文件被导入并执行过。AI-Infra 里一批经典故障也都出在这一步——"本地能跑、换台机器就 `ImportError`"、"明明写了注册装饰器、运行时却找不到后端"、"`python -m` 能跑、`python script.py` 不能"。

本篇只回答一个问题：

> **`import` 一个名字时，Python 去哪里找、找到之后做了什么；为什么同一份代码换一种启动方式就 `ImportError`？[^q0]**

## 一、总览

本篇顺着一条 `import` 语句往下拆：先看导入的结果是什么对象（第二章），再看这条语句的七个步骤（第三章），然后展开其中的"查找"（第四章），看 `.so` 扩展模块怎么走同一条路（第五章），再看查找所依赖的 `sys.path`（第六、七章）。接着是"每个模块只执行一次"带来的两件事：注册机制和循环导入（第八、九章）。最后是用代码控制导入，以及几种导入写法的差别（第十、十一章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先看导入的结果和七个步骤，再展开查找与 sys.path，然后是「只执行一次」的两个后果，最后是用代码控制导入和导入写法
flowchart TB
    C2["<b>模块与包（第二章）</b><br/>• 模块是对象，包是带 __path__ 的模块<br/>• __init__.py、命名空间包"]
    C3["<b>import 语句的七个步骤（第三章）</b><br/>• 查缓存、查找、创建模块<br/>• 先登记进 sys.modules，再执行，最后绑定名称"]
    subgraph FIND["查找：去哪里找（第四到七章）"]
        direction TB
        C4["<b>三层查找机制（第四章）</b><br/>• sys.meta_path、PathFinder、loader<br/>• .py、.so、zip 只是不同的 loader"]
        CE["<b>扩展模块（第五章）</b><br/>• 一个最小的 .so<br/>• 能被导入的四个条件<br/>• torch._C 走同一条路"]
        C5["<b>sys.path 与启动方式（第六章）</b><br/>• sys.path 由哪几部分拼成<br/>• python script.py 与 python -m 的 sys.path#91;0#93;"]
        C6["<b>项目布局与 editable 安装（第七章）</b><br/>• flat 与 src 布局<br/>• .pth 改的是查找路径"]
        C4 -->|"有一种 loader 专管 .so"| CE
        CE -->|"文件都沿 sys.path 找：它从哪来"| C5
        C5 -->|"同一规则决定测试导入的是哪份代码"| C6
    end
    subgraph ONCE["每个模块只执行一次（第八、九章）"]
        direction TB
        C7["<b>sys.modules 缓存与注册机制（第八章）</b><br/>• 顶层代码的副作用只发生一次<br/>• 双重导入、reload、子进程里的注册表"]
        C8["<b>循环导入与依赖方向（第九章）</b><br/>• 拿到部分初始化的模块<br/>• 按依赖方向拆"]
        C7 -->|"先登记后执行：执行中途被别人拿到"| C8
    end
    subgraph USE["导入的写法（第十、十一章）"]
        direction TB
        C9["<b>用代码控制导入（第十章）</b><br/>• 按运行时的名字导入<br/>• 只查找、插 finder、按路径加载"]
        C10["<b>导入语法与名称绑定（第十一章）</b><br/>• import、as、from ... import 绑定的名称<br/>• 工程惯例"]
        C9 -->|"静态写法绑定什么名称"| C10
    end
    C2 -->|"导入的结果是模块对象：它怎么产生"| C3
    C3 -->|"展开第 3 步「查找」"| C4
    C6 -->|"回到第 1 步：命中缓存就不再执行"| C7
    C8 -->|"模块名到运行时才确定"| C9
    classDef find fill:#e3f2fd,stroke:#1565c0;
    classDef once fill:#fff3e0,stroke:#ef6c00;
    classDef use fill:#e8f5e9,stroke:#2e7d32;
    class C4,CE,C5,C6 find;
    class C7,C8 once;
    class C9,C10 use;
```

**说明**：

- **模块与包**：`import` 的结果是一个模块对象；包是带 `__path__` 的模块，子模块沿它查找（[第二章](#二模块是对象包是带-__path__-的模块)）。
- **`import` 语句的七个步骤**：查缓存、查找、创建、登记、执行、绑定名称，后面各章都是展开其中一步（[第三章](#三import-语句的执行过程)）。
- **三层查找机制**：finder 决定从哪找，loader 决定怎么变成模块，`.py`、`.so` 只是不同的 loader（[第四章](#四三层查找机制sysmeta_pathpathfinder-与-loader)）。
- **扩展模块**：用 C / C++ 编译出的 `.so` 也能 `import`，`torch._C` 就是这样进入进程的（[第五章](#五扩展模块so-怎么被-import)）。
- **`sys.path` 与启动方式**：`sys.path[0]` 和 `__package__` 由启动方式决定，`python -m` 能跑而 `python script.py` 不能就出在这里（[第六章](#六syspath-的构成以及-python-scriptpy-与-python--m-的差别)）。
- **项目布局与 editable 安装**：flat 布局让测试导入源码树而不是安装产物；editable 安装改的是查找路径（[第七章](#七项目布局测试与-editable-安装)）。
- **`sys.modules` 缓存与注册机制**：注册装饰器靠「每个模块只执行一次」，模块没被导入、以两个名字导入、换了进程都会出问题（[第八章](#八sysmodules-缓存导入副作用与注册机制)）。
- **循环导入与依赖方向**：模块在执行顶层代码之前就已登记，循环导入拿到的是部分初始化的模块（[第九章](#九循环导入与依赖方向)）。
- **用代码控制导入**：模块名在运行时才确定、只想知道装没装、文件不在 `sys.path` 上，各有一个入口（[第十章](#十用代码控制导入)）。
- **导入语法与名称绑定**：三种写法只差在第 7 步绑定什么名称（[第十一章](#十一导入语法与名称绑定)）。

### 1. 本文的章节安排

| 章 | 主题 | 小节 |
|---|---|---|
| 二 | 模块是对象，包是带 `__path__` 的模块 | 1 模块与包<br/>2 模块对象的 `__dict__`<br/>3 `__init__.py` 里放什么 |
| 三 | `import` 语句的执行过程 | 查缓存、查找、先登记后执行、绑定名称 |
| 四 | 三层查找机制 | 1 finder、ModuleSpec、loader 的分工<br/>2 三层查找<br/>3 小结：六个模块，同一条 import |
| 五 | 扩展模块：`.so` 怎么被 import | 1 一个最小的扩展模块<br/>2 能被导入的四个条件<br/>3 `torch._C` 走同一条路 |
| 六 | `sys.path` 的构成与启动方式 | 1 `sys.path` 由什么拼成<br/>2 三种启动方式<br/>3 同一个文件被执行两次<br/>4 PyTorch 的一个真实报错 |
| 七 | 项目布局、测试与 editable 安装 | 1 flat 布局与 src 布局<br/>2 editable 安装改的是查找路径 |
| 八 | `sys.modules` 缓存、导入副作用与注册机制 | 1 导入了才会注册<br/>2 注册表不对的几种情形<br/>3 子进程里的注册表<br/>4 顶层代码该放什么 |
| 九 | 循环导入与依赖方向 | 1 为什么会失败<br/>2 推迟导入<br/>3 调整依赖方向 |
| 十 | 用代码控制导入 | 1 按名字导入<br/>2 流水线上的另外三个入口<br/>3 只查找，不导入<br/>4 插一个自己的 finder<br/>5 按路径加载一个文件 |
| 十一 | 导入语法与名称绑定 | 三种 `import` 写法绑定的名称 |
| 十二 | 本文小结 |  |
| 十三 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、模块是对象，包是带 `__path__` 的模块

### 1. 模块与包

- **模块（module）**：一个 `.py` 文件。
- **包（package）**：一个装着若干模块的目录，目录里放一个 `__init__.py`。包的用处是给模块分层起名——`mypackage.model` 读作"`mypackage` 目录下的 `model.py`"。

下面这个目录里各有一个：

```text title='一个模块 single.py 和一个包 mypackage'
project/
├── single.py            # 模块：一个文件
└── mypackage/           # 包：一个带 __init__.py 的目录
    ├── __init__.py      # 内容：print("执行 mypackage/__init__.py")
    └── model.py         # 包里的模块，全名 mypackage.model
```

在 `project/` 下把两者都导入，看得到的是什么：

```python title='分别导入模块 single 和包 mypackage'
import single, mypackage

print(type(single), type(mypackage))
print(single.__file__)
print(mypackage.__file__)
print(hasattr(single, "__path__"), mypackage.__path__)
print(hasattr(mypackage, "model"))

import mypackage.model
print(hasattr(mypackage, "model"), mypackage.model.__file__)
```

```text title='运行输出（Python 3.12）'
执行 mypackage/__init__.py
<class 'module'> <class 'module'>
.../project/single.py
.../project/mypackage/__init__.py
False ['.../project/mypackage']
False
True .../project/mypackage/model.py
```

| | 模块 `single` | 包 `mypackage` |
| :--- | :--- | :--- |
| 磁盘上是什么 | 一个文件 `single.py` | 一个目录 `mypackage/` |
| 导入时执行哪份代码 | `single.py` | `mypackage/__init__.py` |
| 导入后得到的对象 | `module` 对象 | 也是 `module` 对象 |
| `__path__` 属性 | 没有 | `['.../project/mypackage']` |

Table: 模块与包导入后的对照

- 导入一个包，执行的是它的 `__init__.py`，得到的同样是一个模块对象。所以在导入系统眼里，包就是**多了一个 `__path__` 属性**的模块。
- `__path__` 是一个目录列表，回答"这个包的子模块去哪里找"。`import mypackage.model` 就是到 `mypackage.__path__` 列出的目录里找 `model.py`。
- 导入包不会顺带导入它里面的模块：`import mypackage` 之后 `mypackage.model` 还不存在（输出第 6 行），执行过 `import mypackage.model` 才有（第 7 行）。

### 2. 模块对象的 `__dict__`

模块对象的属性字典就是那份文件的全局命名空间：

```python title='导入后的 json 是一个模块对象，__dict__ 就是它的全局命名空间'
import json, types

print(type(json), isinstance(json, types.ModuleType))   # <class 'module'> True
print(list(json.__dict__)[:6])
# ['__name__', '__doc__', '__package__', '__loader__', '__spec__', '__path__']
```

前几个名字是导入系统写入的元数据（标准库的 `json` 是一个包，所以也有 `__path__`）。`json.dumps` 这样的属性访问，就是在这个字典里查键。[《代码如何被执行》](/python-execution-model-code-objects-functions-and-frames.html)说函数对象的 `__globals__` 指向定义它的模块命名空间——指的正是这个 `__dict__`。

### 3. `__init__.py` 里放什么

`mypackage/__init__.py` 是包被导入时执行的模块体。它有两个合理用途：把内部模块的公共对象提升到包级（`from .model import Model`），以及用 `__all__` 声明 `from mypackage import *` 的导出集合。`__all__` 只影响 `import *`、文档和静态分析工具，不是访问控制。

`__init__.py` 里不应放重逻辑。导入包就会执行它，一个 `import mypackage.utils` 会先跑完 `mypackage/__init__.py`——如果那里面 `import torch`、检查 CUDA、建立连接，所有导入方都要付这个代价，并且更容易形成循环导入（第九章）。

没有 `__init__.py` 的目录也能导入，叫**命名空间包**（PEP 420）。它没有要执行的代码，`__file__` 是 `None`：

```python title='导入一个没有 __init__.py 的目录 ns'
import ns

print(ns.__file__)     # None
print(ns.__path__)     # _NamespacePath(['.../ns'])
```

导入一个目录不会报错，但里面可能什么都没有。第六章会看到，PyTorch 就是靠 `__file__` 是不是 `None` 来发现导入错了地方。

## 三、`import` 语句的执行过程

`import mypackage.model` 在解释器内部经历七步（对照 [CPython 3.12.12 的 `Lib/importlib/_bootstrap.py`](https://github.com/python/cpython/blob/v3.12.12/Lib/importlib/_bootstrap.py) 中的 `_find_and_load` → `_find_spec` → `_load_unlocked`）：

1. **查缓存**：`sys.modules["mypackage.model"]` 有值，就直接用它，跳到第 7 步。
2. **导入父包**：先确保 `mypackage` 已导入，走的是同一套流程。
3. **查找**：依次调用 `sys.meta_path` 里每个 finder 的 `find_spec(name, path)`，第一个返回 `ModuleSpec` 的胜出；全都返回 `None` 就抛 `ModuleNotFoundError`。
4. **创建模块对象**：`module_from_spec(spec)` 造一个几乎是空的模块，写入 `__name__`、`__spec__` 等元数据。
5. **登记**：`sys.modules[name] = module`，注意是在执行之前。
6. **执行**：`spec.loader.exec_module(module)`，在 `module.__dict__` 里执行顶层代码。源码模块在这一步编译，或者读 `.pyc`。如果顶层代码抛异常，就把第 5 步登记的模块从 `sys.modules` 删掉，下次 `import` 重新来过。
7. **绑定名称**：先把子模块挂到父包上，`mypackage.model` 才能当属性访问；再绑定到当前命名空间，`import a.b` 绑定 `a`，`from a.b import c` 绑定 `c`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：import mypackage.model 的执行流程：查缓存、导入父包、查找、先登记后执行
flowchart TB
    S["import mypackage.model"] --> C{"1. sys.modules 里<br/>有 mypackage.model？"}
    C -- "有（包括顶层代码还没执行完的）" --> BIND["7. 把名称绑定到当前命名空间"]
    C -- "没有" --> P["2. 先导入父包 mypackage<br/>递归走同一流程"]
    P --> F["3. 依次问 sys.meta_path 里的 finder：find_spec()"]
    F --> FS{"有 finder 返回 ModuleSpec？"}
    FS -- "全部返回 None" --> ERR["ModuleNotFoundError"]
    FS -- "第一个非 None 的胜出" --> MK["4. module_from_spec：创建模块对象<br/>写入 __name__、__spec__"]
    MK --> REG["5. sys.modules#91;name#93; = module<br/>此时模块的 __dict__ 几乎是空的"]
    REG --> EX["6. loader.exec_module：执行顶层代码"]
    EX -- "执行完毕" --> BIND
    EX -- "顶层代码抛异常" --> DEL["<b>导入失败</b><br/>• 从 sys.modules 删除该模块<br/>• 异常传给执行 import 的那一行"]
```

> [!NOTE] 七步里的例外
> - 第 1 步：`sys.modules` 里的值是 `None` 时，表示禁止导入这个名字，直接抛 `ModuleNotFoundError`（第十章会用到）。
> - 第 1 步：模块正在被另一个线程执行时，当前线程会等它的模块锁；同一个线程绕回来再导入它，不等，拿到的是半成品。
> - 第 4 步：`module_from_spec` 会先问 loader 要不要自己创建模块对象（`create_module`），它返回 `None` 就由导入系统创建。有文件位置的模块还会设置 `__file__`。

**说明**：

- **第 1 步**说明同一个模块名在一个进程里只执行一次。注册表、单例、模块级缓存都依赖这一点（第八章）。
- **第 5 步在第 6 步之前**。模块在顶层代码执行完之前就已经在 `sys.modules` 里了，此时它是一个"部分初始化"的模块。循环导入之所以表现为 `AttributeError`/`ImportError: cannot import name`，就是有人在这个窗口期拿到了它（第九章）。
- **第 3 步是可插拔的**。`sys.meta_path` 是一个普通列表，谁都可以往里插 finder。下一章展开。

七步走完之后，同一个模块对象被几处引用着：

![import mypackage.model 之后，三处各指着哪个模块](/img/in-post/python-modules-and-the-import-system-after-import.svg)

**说明**：

- **`sys.modules`** 里有两个键，父包和子模块各登记一次，键是完整的模块名。
- **当前命名空间**里只多了 `mypackage` 一个名称，指着包，不是子模块。
- 写 `mypackage.model.Model` 时，先从名称 `mypackage` 找到包，再在包的字典里找到 `model`，最后在子模块的字典里找到 `Model`。中间这一步靠的就是第 7 步挂上去的属性。

> [!NOTE] 与 Java 对照：import 会不会执行代码
> Java 的 `import` 是编译期声明，只简化名称书写；Python 的 `import` 是运行时语句，要走上面的查找、加载、执行和绑定过程。
>
> | | Python 模块导入 | Java 类加载与初始化 |
> | :--- | :--- | :--- |
> | 何时执行初始化代码 | 首次导入时执行模块顶层代码 | 与 `import` 无关，类初始化通常由 `new`、调用静态方法等主动使用触发 |
> | 缓存与身份 | `sys.modules`，按模块名 | JVM 按定义类加载器与类的全限定名区分类 |
>
> Table: Python 模块导入与 Java 类加载、初始化的对照
>
> 注册机制（第八章）与循环导入（第九章）要从模块的执行顺序理解，不能套 Java `import` 的直觉。Java 的类加载器隔离、`ClassNotFoundException` 与 `NoClassDefFoundError` 没有一一对应的 Python 机制；排查 Python 加载问题时，重点看 `sys.path`、`sys.modules` 和启动方式（第六章）。

## 四、三层查找机制：`sys.meta_path`、`PathFinder` 与 loader

### 1. finder、ModuleSpec、loader 的分工

上一章的第 3 步"查找"和第 6 步"执行"由两种对象分工完成，中间靠一张记录交接：

| 对象 | 做什么 |
| :--- | :--- |
| finder（查找器） | 回答"这个名字我找不找得到"，找到就交出一张 `ModuleSpec` |
| `ModuleSpec` | 一张记录：模块叫什么、从哪来、由哪个 loader 加载 |
| loader（加载器） | 按 `ModuleSpec` 把来源变成模块对象，并执行其中的代码 |

Table: 导入系统里的三种对象

每个导入过的模块都把自己那张 `ModuleSpec` 留在 `__spec__` 上：

```python title='打印 json 的 __spec__'
import json
print(json.__spec__)
```

```text title='json 的 ModuleSpec：name、loader、origin 等字段'
ModuleSpec(name='json',
           loader=<_frozen_importlib_external.SourceFileLoader object at 0x...>,
           origin='/.../lib/python3.12/json/__init__.py',
           submodule_search_locations=['/.../lib/python3.12/json'])
```

四个字段依次是：模块叫什么、由谁加载（`loader`）、从哪来（`origin`）、如果是包则子模块去哪找（`submodule_search_locations`，也就是 `__path__` 的来源）。

### 2. 三层查找

查找分三层，每一层都是"问一圈，谁认领归谁"：

```mermaid
%% 图：一条 import 语句经过的三层查找，以及每条路径最后由哪个 loader 加载
flowchart TB
    I["import 某个名字"] --> Q1{"第一层：依次问 sys.meta_path<br/>哪个 finder 认领这个名字？"}
    Q1 -- "BuiltinImporter<br/>例：sys" --> M1["<b>内建模块</b><br/>C 代码已在解释器里，直接初始化"]
    Q1 -- "FrozenImporter<br/>例：os" --> M2["<b>冻结模块</b><br/>字节码已在解释器里，直接执行"]
    Q1 -- "PathFinder<br/>例：json、numpy" --> Q2{"第二层：逐项看 sys.path<br/>这一项是目录还是 zip？"}
    Q2 -- "zip 文件" --> Z["<b>zipimporter</b><br/>从 zip 里读出 .py 并执行"]
    Q2 -- "目录" --> Q3{"第三层：FileFinder 在目录里<br/>找到哪种后缀的文件？"}
    Q3 -- "foo.py" --> S["<b>SourceFileLoader</b><br/>编译源码并执行"]
    Q3 -- "foo.cpython-312-darwin.so" --> E["<b>ExtensionFileLoader</b><br/>把共享库装进进程，调用 PyInit_foo"]
```

#### 2.1 第一层：哪个 finder 认领

`sys.meta_path` 是一个普通列表，排在前面的 finder 先被问到：

```python title='第一层：遍历 sys.meta_path 里的 finder'
import sys
for finder in sys.meta_path:
    print(finder)
```

在一个装了 setuptools 的 venv 里：

```text title='一个装了 setuptools 的 venv 里的四个 meta_path finder'
<_distutils_hack.DistutilsMetaFinder object at 0x...>
<class '_frozen_importlib.BuiltinImporter'>
<class '_frozen_importlib.FrozenImporter'>
<class '_frozen_importlib_external.PathFinder'>
```

后三个是 Python 自带的，各管一类来源。拿三个模块各验证一个：

```python title='sys、os、json 分别由哪个 finder 认领'
import sys, os, json

for name in ["sys", "os", "json"]:
    spec = sys.modules[name].__spec__
    print(name, spec.origin)
    print("   ", spec.loader)
```

```text title='运行输出（Python 3.12）'
sys built-in
    <class '_frozen_importlib.BuiltinImporter'>
os frozen
    <class '_frozen_importlib.FrozenImporter'>
json /.../lib/python3.12/json/__init__.py
    <_frozen_importlib_external.SourceFileLoader object at 0x...>
```

- **`BuiltinImporter` 管内建模块**：用 C 写、直接编译进 `python` 可执行文件的模块，例如 `sys`。磁盘上没有对应的文件，所以 `sys` 没有 `__file__` 属性。
- **`FrozenImporter` 管冻结模块**：用 Python 写，但字节码在构建解释器时就嵌进了可执行文件，例如 `os` 和导入系统自己（`importlib` 的核心是 Python 代码，它没法靠"从磁盘导入"把自己导入进来）。
- **`PathFinder` 管磁盘上的文件**：其余所有模块——标准库的 `json`、`pip` 装的 `numpy`、自己写的代码。它怎么找，是第二、三层的内容。

前两个 finder 找到后自己就是 loader（输出里 `spec.loader` 就是它们本身）；`PathFinder` 则把加载交给别的 loader。

> [!NOTE] 列表里的 DistutilsMetaFinder 从哪来
> 它不是 Python 自带的，是 setuptools 装进来的。Python 3.12 的标准库删掉了 `distutils`，setuptools 自带了一份副本，这个 finder 认领 `distutils` 这个名字，把它指到副本上。
>
> 它靠 `site-packages` 下的 `distutils-precedence.pth` 进入列表：解释器启动时会执行 `.pth` 文件里以 `import` 开头的行，那一行把这个 finder 插到了最前面。第三方代码都可以这样抢在自带的 finder 之前，决定一个名字导入成什么。
>
> Python 3.15 起，启动时要执行的代码改写在 `.start` 文件里，每行一个 `包.模块:函数`（PEP 829）。`.pth` 里以 `import` 开头的行已弃用，以后的版本会忽略它们；写目录的行不受影响。

#### 2.2 第二层：sys.path 的每一项交给谁

`PathFinder.find_spec` 遍历 `sys.path`（子模块则遍历父包的 `__path__`），对每个目录调用 `sys.path_hooks` 中的钩子，得到一个负责该目录的 finder，并缓存在 `sys.path_importer_cache`：

```python title='第二层：sys.path_hooks 里的钩子'
import sys

for hook in sys.path_hooks:
    print(hook)
```

```text title='两个 path hook：zipimporter 与 FileFinder'
<class 'zipimport.zipimporter'>
<function FileFinder.path_hook.<locals>.path_hook_for_FileFinder at 0x...>
```

所以 zip 文件和普通目录都能出现在 `sys.path` 上：前者由 `zipimporter` 接管，后者由 `FileFinder` 接管。

#### 2.3 第三层：按后缀选 loader

`FileFinder` 在自己负责的目录里查找 `name/__init__.py`、`name.<后缀>`，后缀与 loader 的对应表来自 `importlib.machinery`：

```python title='第三层：FileFinder 按后缀选 loader 的对应表'
import importlib.machinery as m
print(m.SOURCE_SUFFIXES)       # SourceFileLoader 管的后缀
print(m.BYTECODE_SUFFIXES)     # SourcelessFileLoader 管的后缀
print(m.EXTENSION_SUFFIXES)    # ExtensionFileLoader 管的后缀
```

```text title='macOS、Python 3.12 的三张后缀表'
['.py']
['.pyc']
['.cpython-312-darwin.so', '.abi3.so', '.so']
```

从这张表可以看出，**`import` 能导入的不只是 `.py` 文件。** 同一条 `import foo`，目录里是 `foo.py` 就编译执行它；是 `foo.cpython-312-darwin.so`（Linux 上是 `foo.cpython-312-x86_64-linux-gnu.so`）就把它当作**扩展模块**（extension module）加载——一个用 C / C++ 编译出来的共享库。

同一个目录里既有 `foo.py` 又有 `foo.cpython-312-darwin.so` 时，**`.so` 优先**。用 Cython 或 mypyc 把 `foo.py` 编译成 `.so` 之后，再改 `foo.py` 不会生效，就是这个原因：要重新编译，或者删掉 `.so`。

### 3. 小结：六个模块，同一条 import

把本章出现过的模块放在一起，再加一个放进 zip 的 `inzip.py` 和一个扩展模块 `foo`（下一章把它编译出来），逐个打印它们的 loader 和来源：

```python title='六个模块各由哪个 loader 加载、从哪来'
import sys

sys.path.insert(0, "/tmp/z/bundle.zip")     # zip 里有一个 inzip.py
sys.path.insert(0, "/tmp/ext")              # 目录里有 foo.cpython-312-darwin.so
import os, json, numpy, inzip, foo

for name in ["sys", "os", "json", "numpy._core._multiarray_umath", "inzip", "foo"]:
    spec = sys.modules[name].__spec__
    loader = spec.loader
    loader_name = getattr(loader, "__name__", type(loader).__name__)
    print(f"{name.split('.')[-1]:18} {loader_name:20} {spec.origin}")
```

```text title='运行输出（Python 3.12）'
sys                BuiltinImporter      built-in
os                 FrozenImporter       frozen
json               SourceFileLoader     /.../lib/python3.12/json/__init__.py
_multiarray_umath  ExtensionFileLoader  .../_multiarray_umath.cpython-312-darwin.so
inzip              zipimporter          /tmp/z/bundle.zip/inzip.py
foo                ExtensionFileLoader  /tmp/ext/foo.cpython-312-darwin.so
```

六个模块来自解释器内部、源码文件、共享库和 zip，写法都是 `import 名字`，对应本章开头那张图里的五条路径（numpy 的 `.so` 和 `foo` 走同一条）：

- finder 决定**从哪找**，loader 决定**怎么变成模块**，`ModuleSpec` 是两者之间交接的那张记录。
- 每一层都是一个可以增删的列表（`sys.meta_path`、`sys.path_hooks`、后缀表），新增一种来源只需要加一个 finder 或 loader，`import` 语句不用变。editable 安装、测试里被屏蔽的依赖、JIT 编译出来的 `.so` 都是这样接进来的。

## 五、扩展模块：`.so` 怎么被 import

### 1. 一个最小的扩展模块

`foo.c` 只提供一个返回 42 的函数 `bar`：

```c title='foo.c：一个最小的扩展模块'
#include <Python.h>

static PyObject *bar(PyObject *self, PyObject *args) {
    return PyLong_FromLong(42);
}

static PyMethodDef methods[] = {
    {"bar", bar, METH_NOARGS, "return 42"},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef def = {
    PyModuleDef_HEAD_INIT, "foo", NULL, -1, methods,
};

// !ref pyinit-foo
PyMODINIT_FUNC PyInit_foo(void) {
    return PyModule_Create(&def);
}
```

在 macOS、Apple clang、CPython 3.12 上编译并导入：

```bash title='把 foo.c 编译成 foo.cpython-312-darwin.so 并导入'
$ INC=$(python -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
$ cc -shared -undefined dynamic_lookup -I$INC foo.c -o foo.cpython-312-darwin.so
$ python -c 'import foo; print(foo.bar()); print(foo.__spec__.loader)'
42
<_frozen_importlib_external.ExtensionFileLoader object at 0x...>
```

`ExtensionFileLoader` 做了两件事：用 [dlopen](# "tip: 操作系统提供的函数：在程序运行中途把一个共享库装进当前进程") 把 `.so` 装进进程，然后调用其中的 [`PyInit_foo`](#pyinit-foo) 拿到模块对象。从此 `foo.bar()` 调的是 C 函数，`import` 语句本身看不出任何差别。

### 2. 能被导入的四个条件

一个共享库要能被 `import foo` 加载，四个条件缺一不可：

| 条件 | 不满足时 | 例子 |
|---|---|---|
| 文件名是 `foo` 加上 `EXTENSION_SUFFIXES` 里的某个后缀，并且在 `sys.path` 的某个目录里 | `FileFinder` 不认它，报 `ModuleNotFoundError: No module named 'qux'` | 把上面的文件改名成 `qux.cpython-311-darwin.so`，再 `import qux` |
| 导出 `PyInit_<模块名>`，和模块名一致 | `ImportError: dynamic module does not define module export function (PyInit_baz)` | 把上面的文件复制成 `baz.so`，再 `import baz`；不是为 Python 写的普通共享库也是这个报错 |
| `PyInit_foo` 返回一个模块对象，或者一份模块定义 | 导入失败 | |
| 依赖的其他共享库找得到，编译时用的 Python 头文件与当前解释器一致 | 加载时报找不到库、未定义符号，或者直接崩溃 | 用别的 Python 版本编译，文件名却是裸的 `foo.so` |

Table: 共享库能被 import 的四个条件

第四条导入系统不检查，只能靠文件名提前挡住：`cpython-312-darwin` 这个标签写明了它是给谁编译的，标签不符的文件在第一条就被挡掉。裸的 `.so` 没有标签，装错版本要到加载时才出问题。

> [!NOTE] 后缀表里的 .abi3.so
> 标着 `.abi3.so` 的扩展只使用 Python 的稳定 ABI，即承诺跨小版本不变的那部分 C 接口。它编译一次，可以给同一条线上更新的 Python 小版本使用，不需要每个版本各编一份。

### 3. torch._C 走同一条路

`import torch` 时加载的 `torch._C` 和上面的 `foo` 没有区别：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460, "rankSpacing": 30}}}%%
%% 图：import torch 怎样把 C++ 库装进进程
flowchart TB
    A["<b>import torch</b><br/>执行 torch/__init__.py"] --> B["<b>from torch._C import *</b><br/>要导入子模块 torch._C"]
    B --> C["<b>PathFinder</b><br/>在 torch.__path__，也就是 torch/ 目录里找"]
    C --> D["<b>FileFinder</b><br/>找到 _C.cpython-312-x86_64-linux-gnu.so"]
    D --> E["<b>ExtensionFileLoader：dlopen</b><br/>把 _C 和它依赖的 libtorch 等库装进进程"]
    E --> F["<b>调用 PyInit__C</b><br/>得到模块对象 torch._C"]
```

数百 MB 的 libtorch 就这样进入进程。numpy 也一样：

```python title='一个真实的 C 扩展模块：numpy 的 ExtensionFileLoader 与 .so 路径'
import numpy, sys
m = sys.modules["numpy._core._multiarray_umath"]
print(m.__spec__.loader)
print(m.__spec__.origin)
```

```text title='numpy 的 C 扩展也由 ExtensionFileLoader 加载'
<_frozen_importlib_external.ExtensionFileLoader object at 0x...>
.../site-packages/numpy/_core/_multiarray_umath.cpython-312-darwin.so
```

## 六、`sys.path` 的构成，以及 `python script.py` 与 `python -m` 的差别

### 1. sys.path 由什么拼成

`PathFinder` 沿 `sys.path` 找，那么 `sys.path` 里有什么？启动时它按顺序由这几部分拼成：

| 组成部分 | 内容 |
| :--- | :--- |
| `sys.path[0]` | 取决于启动方式（见下） |
| `PYTHONPATH` | 环境变量中的目录 |
| 标准库 | `.../lib/python3.12`、`python312.zip`、`lib-dynload` |
| `site-packages` | 当前解释器或虚拟环境的第三方包目录 |
| `.pth` 文件里的行 | `site` 模块处理 `site-packages` 下的 `*.pth`：每行一个目录追加到 `sys.path`；<br/>以 `import` 开头的行会被直接执行（第四章的 `DistutilsMetaFinder` 就是这么装进来的） |

Table: sys.path 的五个组成部分

### 2. 三种启动方式

真正制造差异的是 `sys.path[0]`：

| 启动方式 | `sys.path[0]` | `__name__` | `__package__` |
| :--- | :--- | :--- | :--- |
| `python path/to/script.py` | **脚本所在目录** | `__main__` | `None` |
| `python -m pkg.mod` | **当前工作目录** | `__main__` | `pkg` |
| `python -c` / 交互式 | `''`（当前目录） | `__main__` | `None` |

Table: 不同启动方式下的 sys.path[0]、__name__ 与 __package__

> [!NOTE] 不想要这一项时
> 3.11 起加 `-P` 或设 `PYTHONSAFEPATH=1`，三种方式都不再自动插入 `sys.path[0]`，本章后面因为启动目录而“意外可导入”的情况就不会发生。

用一个 src 布局的项目验证。`src/myproject/cli.py` 打印自己的身份，然后做一次相对导入：

```python title='src/myproject/cli.py：打印自己的身份再做相对导入'
# src/myproject/cli.py
import sys
print("__name__    =", __name__)
print("__package__ =", __package__)
print("sys.path[0] =", repr(sys.path[0]))
from .core import register
print("relative import ok")
```

第一种启动方式：

```bash title='python src/myproject/cli.py：相对导入失败'
$ python src/myproject/cli.py
__name__    = __main__
__package__ = None
sys.path[0] = '/.../proj/src/myproject'
ImportError: attempted relative import with no known parent package
```

第二种启动方式（在仓库根目录，包已 editable 安装，安装方式见第七章）：

```bash title='python -m myproject.cli：__package__ 正确、相对导入成功'
$ python -m myproject.cli
__name__    = __main__
__package__ = myproject
sys.path[0] = '/.../proj'
relative import ok
```

**说明**：

- **相对导入依赖 `__package__`**。`from .core import x` 被解析成 `__package__ + ".core"`。作为脚本运行时 `__package__` 是 `None`，解释器不知道"当前包"是谁，于是报错。`python -m` 则是先把 `myproject.cli` 当作一个**模块**找到（走第四章的全部流程，因此需要 `myproject` 可导入），再把它当作 `__main__` 执行，`__package__` 由此得到正确的值。
- **`sys.path[0]` 是脚本目录，会制造"意外可导入"**。在 `cli.py` 里写 `import core`（绝对导入一个叫 `core` 的顶层模块）用第一种方式能成功——因为 `src/myproject/` 恰好在 `sys.path[0]`。但这个模块的名字是 `core` 而不是 `myproject.core`；一旦别处以 `myproject.core` 导入同一个文件，它会被**第二次执行**，得到两个互不相认的模块。

### 3. 同一个文件被执行两次

上面的第二点，是"注册表里出现重复项"和"`isinstance` 莫名其妙为 False"的常见原因。例子有两个文件：`registry.py` 是注册表，遇到重名就打印一行；`app.py` 注册 `Runner`，它既作脚本运行，又被别的模块按模块名导入：

```python title='registry.py：重名时打印两个类各来自哪个模块'
BACKENDS = {}


def register(cls):
    old = BACKENDS.get(cls.__name__)
    if old is not None:
        print(f"{cls.__name__} 重复注册：原来的来自 {old.__module__}，新的来自 {cls.__module__}")
    BACKENDS[cls.__name__] = cls
    return cls
```


```python title='app.py 既作脚本运行又被按模块名导入'
from registry import register


@register
class Runner: ...


if __name__ == "__main__":
    import app                    # 模拟别的模块（如 worker）按模块名导入 app
    print(Runner is app.Runner, isinstance(app.Runner(), Runner))
```

```bash title='同一个文件被执行两次：重复注册与 isinstance 为 False'
$ python app.py
Runner 重复注册：原来的来自 __main__，新的来自 app
False False
```

![app.py 执行两遍后的模块、类与注册表](/img/in-post/python-modules-and-the-import-system-executed-twice.svg)

同一个文件以 `__main__` 和 `app` 两个名字各执行了一遍，`sys.modules` 里有两个条目，两个 `Runner` 类对象，注册表里第二个覆盖了第一个。规避方法是让入口文件尽量薄：`__main__` 里只 `from myproject.cli import main; main()`，业务代码不放在会被当作脚本运行的文件里。

### 4. PyTorch 的一个真实报错

PyTorch 源码里有一段报错文案，专门针对 `sys.path[0]` 带来的“意外可导入”。`torch/__init__.py` 在 `from torch._C import _initExtension` 失败后检查 `torch._C.__file__ is None`，如果成立就提示：

> It appears that PyTorch has loaded the `torch/_C` folder of the PyTorch repository rather than the C extensions ... This error can generally be solved ... by running Python from a different directory.

原因正是上面的规则：在 PyTorch 仓库根目录执行 `python -c "import torch"`，`sys.path[0]` 是 `''`（当前目录），`PathFinder` 先在这里找到源码树中的 `torch/` 目录，而不是 `site-packages` 里安装好的那个；源码树里 `torch/_C/` 只是一个放 `.pyi` 存根的目录、没有 `__init__.py`，于是被当作命名空间包导入（第二章），`__file__` 为 `None`，所有 C 函数都不存在。

## 七、项目布局、测试与 editable 安装

### 1. flat 布局与 src 布局

一个项目的包放在仓库根目录下，叫 flat 布局；多套一层 `src/`，叫 src 布局：

```text title='flat 布局与 src 布局的目录树'
flat 布局                        src 布局
myproject/                       myproject/
├── pyproject.toml               ├── pyproject.toml
├── myproject/                   ├── src/
│   ├── __init__.py              │   └── myproject/
│   └── core.py                  │       ├── __init__.py
└── tests/                       │       └── core.py
    └── test_core.py             └── tests/
                                     └── test_core.py
```

用一个只做 `import myproject.core` 的测试，在**没有安装**包的情况下分别运行：

| 布局 | 命令 | 结果 | 原因 |
| :--- | :--- | :--- | :--- |
| flat | `python -m pytest tests/` | 通过 | `-m` 把当前目录（仓库根）放进 `sys.path`，源码树直接可导入 |
| flat | `pytest tests/` | `ModuleNotFoundError` | `pytest` 可执行文件不加当前目录；pytest 默认的 prepend 模式只把 `tests/` 插入 `sys.path` |
| flat | `pytest tests/`，且 `tests/__init__.py` 存在 | 通过 | prepend 模式向上找到第一个不含 `__init__.py` 的目录（仓库根）插入 `sys.path` |
| src | 任何方式 | `ModuleNotFoundError` | `src/` 不在任何路径上 |

Table: flat 与 src 布局在未安装时的导入结果

flat 布局的三行结果说明了什么叫"测试环境可以导入、安装后不能"：测试通过与否取决于用 `pytest` 还是 `python -m pytest`、`tests/` 下有没有 `__init__.py`，而这些都与包装得对不对无关。`pyproject.toml` 里漏掉一个子包、忘了带上数据文件，flat 布局的测试照样绿——因为测的根本不是安装产物。

src 布局把这条路堵死：源码树不在任何默认路径上，测试**只能**导入安装后的包。

### 2. editable 安装改的是查找路径

每改一行就重新安装一次太慢，开发时用 editable 安装让"安装后的包"指回源码：

```bash title='editable 安装留下的 .pth 文件指回 src'
$ pip install -e .
$ ls site-packages | grep myproject
__editable__.myproject-0.1.0.pth
myproject-0.1.0.dist-info
$ cat site-packages/__editable__.myproject-0.1.0.pth
/.../proj/src
```

这个 `.pth` 文件就是第六章那份 `sys.path` 构成清单里的最后一项：`site` 模块启动时把 `src/` 追加到 `sys.path`，`PathFinder` 由此能找到 `src/myproject/`。

setuptools（64 及以后，PEP 660）按包的结构选三种做法：

| 什么时候用 | 做法 | 新建一个顶层包 `newpkg/` 之后 |
|---|---|---|
| src 布局这类能用一个目录表达的 | `.pth` 里写 `src/` 的路径 | 放在 `src/` 下，直接能导入 |
| flat 布局、多个源码根、包名与目录名不一致 | 生成 `__editable___<name>_finder.py`，把一个自定义 finder 加进 `sys.meta_path`，里面写死“包名 → 目录” | 映射里没有它，要重新安装 |
| `--config-settings editable_mode=strict` | 在 `build/` 下建一个只含包内文件的链接目录，`.pth` 指向它 | 要重新安装 |

Table: setuptools 的三种 editable 安装

三种做法都一样：**editable 安装不复制代码，只修改导入系统的查找路径**。由此可以推出它的边界：

- 改 `.py` 文件不用重装，但**要重启进程**才生效：已经在运行的进程命中 `sys.modules`，不会重读文件。
- 改 `[project.scripts]` 入口、增减依赖，要重新 `pip install -e .`，因为它们记录在 `dist-info` 里，不会自动更新。

`pyproject.toml` 的完整写法、依赖锁定与打包分发，见[《工程化与生产交付》](/python-engineering-and-production-delivery.html)。

## 八、`sys.modules` 缓存、导入副作用与注册机制

回到第三章的第 1 步：同一个模块名在同一进程里只执行一次。

```python title='同一个模块名在进程里只执行一次：sys.modules 缓存'
import sys, json
first = sys.modules["json"]
import json as j2
print(j2 is json, sys.modules["json"] is first)     # True True
```

这条规则是**所有基于导入的注册机制的前提**。

### 1. 导入了才会注册

注册表和后端各放一个文件：

<div class="code-tabs" data-labels="registry.py|cuda.py|main.py" markdown="1">

```python title='registry.py：注册表与装饰器'
BACKENDS = {}


def register(name):
    def decorator(cls):
        BACKENDS[name] = cls
        return cls
    return decorator
```

```python title='cuda.py：定义一个后端并注册'
from registry import register


@register("cuda")
class CudaBackend: ...
```

```python title='main.py：导入 cuda 前后各看一次注册表'
from registry import BACKENDS

print("导入 cuda 之前:", BACKENDS)
import cuda
print("导入 cuda 之后:", BACKENDS)
import cuda                          # 命中 sys.modules，不再执行
print("再导入一次:", len(BACKENDS), "个")
```

</div>

```text title='python main.py 的输出'
导入 cuda 之前: {}
导入 cuda 之后: {'cuda': <class 'cuda.CudaBackend'>}
再导入一次: 1 个
```

`cuda.py` 就在旁边，装饰器也写了，但没有人导入它，注册表就是空的。"写了装饰器却找不到后端"，最常见的原因就是这一条。

> [!NOTE] 3.15 的 lazy import 不会马上注册
> Python 3.15 起可以在模块顶层写 `lazy import cuda`（PEP 810）：先绑定一个占位对象，等 `cuda` 这个名称第一次被用到时才真正导入。它能缩短启动时间，但只为注册而写的导入不能这样改：
>
> ```python title='把 main.py 里的 import cuda 换成 lazy import cuda（Python 3.15.3）'
> lazy import cuda
> print(list(BACKENDS))     # []          cuda.py 还没有执行
> cuda.CudaBackend          # 第一次用到，这时才导入
> print(list(BACKENDS))     # ['cuda']
> ```
>
> 用 `python -X lazy_imports=all` 启动时，模块顶层的普通 `import` 也会变成这样，注册表同样是空的。

### 2. 注册表不对的几种情形

| 情形 | 注册表会怎样 | 怎么发现 |
|---|---|---|
| 没有人导入 `cuda` | 表里没有它 | `"cuda" in sys.modules` 是 `False` |
| 同一个文件以两个名字导入，注册表在**另一个**文件里（第六章的 `app.py`） | 登记两次。直接赋值的装饰器，后者覆盖前者；检查重名的装饰器会抛异常 | 打印 `cls.__module__`，会看到 `__main__` |
| 同一个文件以两个名字导入，注册表就在**这个**文件里 | `BACKENDS = {}` 也执行了两遍，得到两张表，查的那张可能是空的 | 打印 `id(BACKENDS)`，两处不一样 |
| `importlib.reload(cuda)` | 顶层代码重新执行，换成一个新的类对象；用旧类创建的实例，`isinstance` 新类得到 `False` | 打印 `id(BACKENDS["cuda"])`，`reload` 前后不一样 |
| `importlib.reload(registry)` | 得到一张新的空表，`from registry import BACKENDS` 的模块手里还是旧的那张 | 打印 `id(BACKENDS)`，两处不一样 |

Table: 注册表出问题的五种情形

### 3. 子进程里的注册表

每个进程有自己的 `sys.modules` 和注册表。子进程一开始有什么，取决于它是怎么启动的：

```python title='主进程运行起来之后才注册，子进程能不能看到'
import multiprocessing as mp

from registry import BACKENDS, register


def show(method):
    print(f"{method:6} 子进程里:", list(BACKENDS))


if __name__ == "__main__":
    @register("cuda")                # 主进程运行起来之后才注册
    class CudaBackend: ...

    print("主进程里:", list(BACKENDS))
    for method in ("fork", "spawn"):
        p = mp.get_context(method).Process(target=show, args=(method,))
        p.start()
        p.join()
```

```text title='fork 的子进程有，spawn 的没有'
主进程里: ['cuda']
fork   子进程里: ['cuda']
spawn  子进程里: []
```

![主进程与子进程的注册表在四个时刻的内容](/img/in-post/python-modules-and-the-import-system-worker-registry.svg)

**说明**：

- **`fork`** 复制主进程当时的全部内存，之前注册的都在。
- **`spawn`** 新开一个解释器，从头导入需要的模块。写在模块顶层、导入时就会执行的注册会重新发生；主进程运行期间才注册的（写在 `if __name__ == "__main__":` 下面，或者写在某个函数里）全都没有。
- 子进程启动之后，主进程再注册什么，两种方式都看不到。
- macOS 和 Windows 默认用 `spawn`。Linux 到 3.13 为止默认用 `fork`，3.14 起改成 `forkserver`：从一个干净的服务进程复制，它同样没有主进程运行期间注册的内容。所以在 Linux 上一直正常的代码，换到 macOS 或者升级 Python 之后可能找不到后端。

稳妥的写法是在子进程的入口函数里显式导入插件模块，不依赖启动方式。

### 4. 顶层代码该放什么

导入不是"声明依赖"，而是"执行代码"。AI-Infra 中导入触发的典型副作用有：算子/后端注册、插件发现、CUDA 扩展加载、环境变量读取、设备初始化、日志配置、全局缓存创建。这些副作用本身不是坏事——PyTorch 的算子注册就依赖它——但它们的**时机**由导入顺序决定，而导入顺序通常不是显式控制的。工程上的两条原则：

- 顶层只做"声明式"的事（定义类、注册名字），把创建连接、加载模型、初始化 CUDA 放进显式调用的函数；
- 需要保证注册发生时，显式导入插件模块，不要依赖"总会有人导入它"。

## 九、循环导入与依赖方向

### 1. 为什么会失败

```python title='循环导入失败的最小例子：a.py 与 b.py 互相 from-import'
# a.py
from b import B          # ← 执行到这里时，a 已在 sys.modules，但 A 还没定义
class A: ...

# b.py
from a import A          # ← 拿到的是部分初始化的 a，A 不存在 → ImportError
class B: ...
```

别处执行 `import a` 时，最后一行报错是：

> ImportError: cannot import name 'A' from partially initialized module 'a' (most likely due to a circular import)

按第三章的步骤：导入 `a` → `a` 进入 `sys.modules` → 执行 `a` 顶层 → 遇到 `from b import B` → 导入 `b` → 执行 `b` 顶层 → 遇到 `from a import A` → `a` 已在 `sys.modules`，直接取 → 但 `a` 的顶层代码还停在第一行，`A` 尚未定义 → 失败。

{% include anim.html name="python-modules-and-the-import-system-circular-steps" title="循环导入 a ↔ b 时 sys.modules、a.__dict__ 与调用栈的逐步演示（入口是别处的 import a）" %}

> [!NOTE] 直接运行 a.py，报错的是 B
> 执行 `python a.py` 时，`a.py` 先以 `__main__` 的名字执行，`b` 再导入 `a` 时，`sys.modules` 里没有 `a`，于是把 `a.py` 又执行一遍，这一遍里的 `from b import B` 拿到的是还没执行完的 `b`。所以报的是 `cannot import name 'B' from partially initialized module 'b'`。换了入口，报错的名字就变，原因还是同一个环。

### 2. 推迟导入

三种写法都是把导入推迟到用的时候：

- 写 `import a`，不写 `from a import A`：只绑定模块对象，到 `a.A` 执行时才去取。
- 把 `import` 写进函数里：函数被调用时才导入。
- 只在类型注解里用到时，写进 `if TYPE_CHECKING:`：运行时根本不导入。

Python 3.15 起还可以写 `lazy from a import A`，同样推迟到第一次用到时，而导入语句仍留在文件顶部（见[第八章第 1 节](#1-导入了才会注册)的说明）。

第三种最常见。`Runner` 要创建 `Backend`，`Backend` 只在注解里提到 `Runner`：

```python title='backend.py：只为注解导入 Runner'
from __future__ import annotations   # 注解不在定义时求值

from typing import TYPE_CHECKING

if TYPE_CHECKING:                    # 运行时是 False，类型检查器当作 True
    from runner import Runner


class Backend:
    def __init__(self, runner: Runner):
        self.runner = runner
```

注解造成的环，用这种写法就够了，因为运行时 `backend` 确实不需要 `runner`。

### 3. 调整依赖方向

如果两边在运行时真的互相需要，推迟导入只是改变了**导入时机**，没有消除模块之间的环。首选解法是调整依赖方向：

```mermaid
%%{init: {"flowchart": {"rankSpacing": 35, "curve": "linear"}}}%%
%% 图：消除循环依赖前后的模块结构
flowchart TB
    subgraph BEFORE["原结构"]
        direction LR
        R0["runner"] --> B0["backend"]
        B0 --> R0
    end
    subgraph AFTER["调整后"]
        direction TB
        R1["runner"] --> P["protocols"]
        B1["backend"] --> P
    end
    BEFORE ~~~ AFTER
```

箭头表示模块依赖。`protocols` 只放接口与数据结构，不依赖实现。

如果一个项目需要靠局部导入来"修"循环导入，通常说明模块边界需要重新划分。

## 十、用代码控制导入

### 1. 按名字导入：import_module

模块名在运行时才确定时用 `importlib.import_module`：

```python title='按名字动态导入后端：importlib.import_module'
import importlib


def load_backend(name):
    module = importlib.import_module(f"mypackage.backends.{name}")
    return module.create_backend()
```

它走的是第三章的同一条流程，只是名字来自字符串。代价是依赖关系对静态工具不可见、拼写错误延迟到运行时、字符串来自不可信输入时会变成任意代码执行。按配置加载后端、`pkgutil.iter_modules` 扫描插件包、`importlib.metadata.entry_points` 发现第三方插件——这三种插件发现方式的对比与选型，见[《动态机制（下）》的「发现」一章](/python-dynamic-mechanisms-building-a-plugin-system.html#三发现谁来把实现填进表里)。

### 2. 流水线上的另外三个入口

`import_module` 走完整条流水线。查找和加载是分开的两步，中间的 `ModuleSpec` 是普通对象，所以还有三处可以从外面接进去：

```mermaid
%% 图：导入流水线上的三个入口：只查找、插入自己的 finder、手工造一张 ModuleSpec
flowchart LR
    A["<b>查找</b><br/>sys.meta_path 里的 finder"] -- "ModuleSpec" --> B["<b>加载</b><br/>spec.loader"]
    B --> C["模块对象"]
    E1["<b>① find_spec()</b><br/>只做查找，到此为止"] -.-> A
    E2["<b>② 自己写的 finder</b><br/>插到列表最前面，先被问到"] -.-> A
    E3["<b>③ spec_from_file_location()</b><br/>不查找，直接造一张 spec"] -.-> B
```

| 想做的事 | 用哪个入口 | 在 AI-Infra 里的用处 |
| :--- | :--- | :--- |
| 判断一个库装没装，但不真的导入它 | ① `importlib.util.find_spec(name)` | "装了 Triton / flash-attn 就用它"的可选依赖判断 |
| 让某个名字的导入失败、改道或被记录 | ② 往 `sys.meta_path` 最前面插一个 finder | 抢先决定一个名字导入成什么；记录启动时请求了哪些模块 |
| 加载一个不在 `sys.path` 上的文件 | ③ `spec_from_file_location` + `module_from_spec` + `exec_module` | 加载刚编译到临时目录的 `.so`、按路径加载用户给的配置或插件文件 |

Table: 导入流水线的三个入口

### 3. 只查找，不导入：find_spec

没装 triton、装了 numpy 的环境里：

```python title='find_spec 只走查找：能判断装没装，但不执行模块'
import importlib.util, sys

print(importlib.util.find_spec("triton"))
print(importlib.util.find_spec("numpy").origin)
print("numpy" in sys.modules)
```

```text title='运行输出（Python 3.12）'
None
.../site-packages/numpy/__init__.py
False
```

没装返回 `None`，装了返回它的 `ModuleSpec`。最后一行的 `False` 是要点：numpy 找到了，但没有被导入，它的 `.so` 也没有被加载。`try: import numpy` 也能判断装没装，代价是真的把它加载进来。

### 4. 插一个自己的 finder

finder 只需要一个 `find_spec` 方法：返回 `None` 表示"不归我管，问下一个"，返回 spec 或抛异常则查找到此结束。下面这个 finder 不许导入 numpy：

```python title='往 sys.meta_path 最前面插一个 Blocker，不许导入 numpy'
import importlib.abc, sys


class Blocker(importlib.abc.MetaPathFinder):
    def __init__(self, names):
        self.names = names

    def find_spec(self, fullname, path, target=None):
        if fullname in self.names:
            raise ModuleNotFoundError(f"{fullname} blocked for testing", name=fullname)
        return None


sys.meta_path.insert(0, Blocker({"numpy"}))

try:
    import numpy
except ModuleNotFoundError as e:
    print("ModuleNotFoundError:", e)

import json
print("json 正常导入")
```

```text title='运行输出（Python 3.12）'
ModuleNotFoundError: numpy blocked for testing
json 正常导入
```

numpy 明明装着，却导入失败：`Blocker` 排在最前面，先被问到，直接抛了异常。`json` 不在名单里，`Blocker` 返回 `None`，后面的 finder 照常处理。

> [!NOTE] 测试里模拟依赖没装，用更简单的写法
> `Blocker` 只对还没有导入过的模块有效：numpy 已经在 `sys.modules` 里时，第三章的第 1 步就命中了，不会来问 finder。测试进程里 numpy 多半已经被别的测试导入过。
>
> 更可靠的写法是 `sys.modules["numpy"] = None`，不管之前导入过没有，再执行 `import numpy` 都会抛 `ModuleNotFoundError`。在 pytest 里用 `monkeypatch.setitem(sys.modules, "numpy", None)`，测试结束会自动还原。

把 `find_spec` 的内容换成"打印名字、返回 `None`"，它就成了一个记录器：

```python title='同一个位置插一个 Recorder：记录一条 import 实际请求了哪些模块'
import importlib.abc, sys


class Recorder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        print("请求导入:", fullname)
        return None


sys.meta_path.insert(0, Recorder())
import xml.dom.minidom
```

```text title='运行输出（Python 3.12）'
请求导入: xml
请求导入: xml.dom
请求导入: xml.dom.domreg
请求导入: xml.dom.minidom
请求导入: xml.dom.minicompat
请求导入: xml.dom.xmlbuilder
请求导入: copy
请求导入: xml.dom.NodeFilter
```

一条 `import` 带出了八次查找。它只记录查找，不知道每个模块花了多少时间。想知道服务启动慢在哪个模块，用 Python 自带的 `-X importtime`，不用改代码：

```text title="python -X importtime -c 'import xml.dom.minidom' 的最后几行"
import time: self [us] | cumulative | imported package
import time:       705 |        705 |     xml
import time:       884 |        884 |     xml.dom.domreg
import time:      1468 |       3057 |   xml.dom
import time:      1557 |       1557 |   xml.dom.minicompat
                                          …
import time:      2025 |       7412 |   xml.dom.xmlbuilder
import time:      3059 |      15083 | xml.dom.minidom
```

`self` 是这个模块自己的时间，`cumulative` 还包括它导入的其他模块，单位都是微秒。缩进表示谁导入了谁，被导入的先执行完，所以排在上面。

### 5. 按路径加载一个文件

把第五章编译出的 `foo.cpython-312-darwin.so` 挪到一个不在 `sys.path` 上的目录 `/tmp/elsewhere/`，`import foo` 找不到它，但可以按路径加载：

```python title='spec_from_file_location：按文件路径加载，不经过 sys.path'
import importlib.util

path = "/tmp/elsewhere/foo.cpython-312-darwin.so"
spec = importlib.util.spec_from_file_location("foo", path)   # 不查找，直接造 spec
print(type(spec.loader).__name__)
module = importlib.util.module_from_spec(spec)               # 第三章的第 4 步
spec.loader.exec_module(module)                              # 第三章的第 6 步
print(module.bar())
```

```text title='运行输出（Python 3.12）'
ExtensionFileLoader
42
```

`spec_from_file_location` 看后缀选出了 `ExtensionFileLoader`，剩下两行就是第三章的第 4 步和第 6 步。PyTorch 的 JIT 扩展编译（`torch.utils.cpp_extension.load`）把 `.so` 编译到临时目录之后，用的正是这三行（`torch/utils/cpp_extension.py` 的 `_import_module_from_library`）。

## 十一、导入语法与名称绑定

`import math`、`import numpy as np`、`from math import sqrt` 三种写法的区别只有一点：**第三章第 7 步绑定什么名称**。`import` 绑定模块名；`as` 只是在当前命名空间起一个别名，不会创建第二个模块对象（`import numpy as np; import numpy; np is numpy` 为 `True`）；`from ... import` 直接绑定成员，简洁但来源不明显、容易被同名覆盖。

导入的是包里的子模块时，三种写法绑定的对象差别更大：

![三种 import 写法绑定的名称各指着哪个对象](/img/in-post/python-modules-and-the-import-system-bound-names.svg)

**说明**：

- `import mypackage.model` 绑定的是最左边的 `mypackage`，要写全 `mypackage.model` 才能用到子模块。
- 加上 `as m`，绑定的就是子模块本身。
- `from mypackage.model import Model` 直接绑定类。它绑定的是导入那一刻的对象：之后再给 `mypackage.model.Model` 换一个值（例如测试里打补丁），这边的 `Model` 不会跟着变。
- 三种写法都走完整的七步，`sys.modules` 里登记的内容一样。

工程惯例：模块级依赖用 `import package.submodule`，生态约定的缩写用 `as`（`np`、`pd`），少量稳定的公共对象用 `from ... import`（`Path`、`contextmanager`），不用 `from module import *`。

> [!NOTE] 与 Java 对照：导入语法
>
> | | Python `import` | Java `import` |
> | :--- | :--- | :--- |
> | 别名 | `as` | 无 |
> | 导入成员 | `from m import f` | 静态成员用 `import static C.f` |
> | 可以放在函数里吗 | 可以，作为延迟导入 | 不可以 |
>
> Table: Python 与 Java 的导入语法对照
>
> 语法相近不代表动作相同；是否执行代码的差别见第三章。

## 十二、本文小结

- `import` 是运行时动作：`sys.modules` → `meta_path` finder → loader → 执行顶层代码 → 绑定名称。
- finder 决定从哪找，loader 决定怎么变成模块；`.py`、`.so`、zip 里的文件都只是不同的 loader。
- `sys.path[0]` 由启动方式决定；editable 安装修改的是查找路径。
- 注册机制的前提是"每个模块只执行一次"，限定同一进程、同一模块名且没有 `reload`；`spawn` 的子进程要自己重新导入一遍。
- 模块在执行顶层代码之前就已登记进 `sys.modules`，循环导入拿到的是部分初始化的模块。

| 读代码时的疑问 | 原因 |
| :--- | :--- |
| `import torch` 为什么能加载几百 MB 的 C++ 库并完成算子注册 | `PathFinder` 找到 `torch/_C.*.so`，`ExtensionFileLoader` 把它装进进程并调用 `PyInit__C`；顶层代码顺带执行注册 |
| 后端"写了注册装饰器却找不到" | 它所在的模块没被导入，或被以两个名字导入了，或查找发生在另一个进程里 |
| "`python -m` 能跑、`python script.py` 不能" | `sys.path[0]` 和 `__package__` 不同 |
| 测试"本地过、装完挂" | flat 布局让测试导入的是源码树而不是安装产物 |

Table: 四个疑问与对应的机制

配套代码：本文验证各个结论用的小脚本（import 系统、自定义 `MetaPathFinder`）在 [ai-learning-labs/python-for-ai-infra/01-language-mechanisms](https://github.com/arganzheng/ai-learning-labs/tree/main/python-for-ai-infra/01-language-mechanisms)，只依赖标准库。

## 十三、自测

1. `import torch` 为什么能把几百 MB 的 C++ 库加载进来并完成算子注册？涉及导入系统的哪两个组件？

   <details markdown="1"><summary>答案</summary>

   `PathFinder` 在 `sys.path` 上找到 `torch/_C.*.so`，`ExtensionFileLoader` 用 `dlopen` 加载它并调用 `PyInit__C`；`.so` 只是导入系统里一种普通的 loader 处理的模块。算子注册是 `torch/__init__.py` 及子模块顶层代码执行的副作用——`import` 是运行时动作。

   </details>

2. 模块对象被放进 `sys.modules`，是在执行它的顶层代码之前还是之后？这解释了哪一类报错？

   <details markdown="1"><summary>答案</summary>

   之前。所以顶层代码还没执行完时，别的模块已经能从 `sys.modules` 拿到它——一个部分初始化的模块。循环导入表现为 `AttributeError` 或 `ImportError: cannot import name`，就是有人在这个窗口期拿到了它。

   </details>

3. 模块顶层代码执行到一半抛了异常，`sys.modules` 里会留下这个半成品吗？

   <details markdown="1"><summary>答案</summary>

   不会。导入系统会把它从 `sys.modules` 删掉，异常传给执行 `import` 的那一行；下次 `import` 会重新执行一遍。

   </details>

4. `importlib.util.find_spec("numpy")` 返回了一个 `ModuleSpec`，此时 `"numpy" in sys.modules` 是什么？

   <details markdown="1"><summary>答案</summary>

   `False`。`find_spec` 只走查找，不创建也不执行模块，numpy 的 `.so` 也没有被加载。

   </details>

5. 一个共享库导出了 `PyInit_foo`，但文件名是 `foo.cpython-311-darwin.so`，在 CPython 3.12 里 `import foo` 报什么错？为什么不是"找不到 `PyInit_foo`"？

   <details markdown="1"><summary>答案</summary>

   `ModuleNotFoundError`。这个后缀不在 3.12 的 `EXTENSION_SUFFIXES` 里，`FileFinder` 在查找阶段就不认它，根本到不了加载那一步。

   </details>

6. 主进程在 `if __name__ == "__main__":` 里注册了 `"cuda"` 后端，再用 `spawn` 启动 worker。worker 里查得到吗？

   <details markdown="1"><summary>答案</summary>

   查不到。`spawn` 新开一个解释器，从头导入模块，`if __name__ == "__main__":` 里的代码不会执行。要在 worker 的入口函数里显式导入注册后端的模块。

   </details>

[^q0]: **去哪里找**：先查 `sys.modules` 缓存；没有就依次问 `sys.meta_path` 里的 finder，其中 `PathFinder` 沿 `sys.path`（子模块沿父包的 `__path__`）逐个目录找，再按文件后缀选 loader（[第三章](#三import-语句的执行过程)、[第四章](#四三层查找机制sysmeta_pathpathfinder-与-loader)）。**找到之后**：创建模块对象，先登记进 `sys.modules`，再执行顶层代码，最后把名称绑定到当前命名空间；装饰器注册、类创建这些副作用都发生在"执行顶层代码"这一步，而且同一进程同一模块名只发生一次（[第八章](#八sysmodules-缓存导入副作用与注册机制)）。**换启动方式就 `ImportError`**：`python script.py` 把脚本所在目录放在 `sys.path[0]`，且 `__package__` 为空，相对导入无从解析；`python -m pkg.mod` 放的是当前目录，并把它当作包里的模块找到（[第六章](#六syspath-的构成以及-python-scriptpy-与-python--m-的差别)）。
