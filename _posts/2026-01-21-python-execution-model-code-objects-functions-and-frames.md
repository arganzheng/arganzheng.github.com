---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（01）：代码如何被执行——code object、函数对象与执行帧"
subtitle: "How Code Runs — Code Objects, Functions and Frames"
tags: [Python]
catalog: true
date: 2026-01-21
updated: 2027-01-02
---

Python 常被认为是一门"简单易学"的语言。但在深度学习框架、推理服务和分布式训练系统里，真正需要掌握的不是语法，而是语法背后的运行时模型。下面这些写法在 AI-Infra 代码里随处可见，每一行都依赖一个可以被替换、被拦截、被扩展的机制：

| 写法 | 背后的机制 | 讲它的那一篇 |
| :--- | :--- | :--- |
| `import torch` | 触发 `.so` 扩展加载、算子注册、后端初始化 | [《模块与导入系统》](/python-modules-and-the-import-system.html) |
| `except Exception: log; raise` | 异常是否重抛，决定 Worker 是否退出 | [《异常处理与失败传播》](/python-exceptions-and-failure-propagation.html) |
| `model(x)` | 走的是 `__call__`，中间可能插入 hooks | [《对象模型与协议》](/python-object-model-and-protocols.html) |
| `self.linear = nn.Linear(4, 4)` | `__setattr__` 拦截赋值，把子模块登记到 `_modules` | [《对象模型与协议》](/python-object-model-and-protocols.html) |
| `for batch in loader` | 迭代协议：先 `iter()`，再反复 `next()` | [《对象模型与协议》](/python-object-model-and-protocols.html) |
| `with torch.inference_mode()` | 上下文管理协议：进入时改状态，退出时恢复 | [《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html) |
| `@register("cuda")` | 装饰器在模块导入时执行，注册表能否填上取决于谁导入了它 | [《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html) |

Table: 七行常见代码背后的机制

不理解这些机制，读 PyTorch 或 vLLM 的源码就只能逐行翻译语法；理解之后，才能看出一个框架"为什么这样设计"，也才能解释那些经典故障——"本地能跑、换台机器就 `ImportError`"、"明明写了注册装饰器、运行时却找不到后端"、"`python -m` 能跑、`python script.py` 不能"。

这些机制有一个共同的基础：代码在运行时以什么形态存在。[闭包](/python-scopes-and-closures.html)依赖函数对象与帧，导入以"执行模块顶层代码"收尾，异常沿帧链传播，生成器是一个挂起的帧。本篇只回答这一个问题：

> **一段 Python 源码从文本变成正在运行的代码，中间经过哪几种对象，它们各在什么时候产生？[^q0]**

## 一、总览

本篇按一段代码在运行时依次经过的形态组织：编译得到 code object，执行 `def` 把它包成函数对象，调用时为它建一个执行帧，帧里的局部变量是名称到对象的绑定。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：源码编译成 code object，执行 def 得到函数对象，调用时建执行帧，帧里存的是名称到对象的绑定
flowchart TB
    C2["<b>编译与 code object（第二章）</b><br/>• 脚本启动、首次导入时以整个模块为单位编译<br/>• 字节码、常量表、名字表，dis 可看<br/>• 导入的模块写 .pyc 缓存"]
    C3["<b>函数对象（第三章）</b><br/>• def 是语句，每执行一次造一个新函数对象<br/>• __code__、__defaults__、__globals__"]
    C4["<b>执行帧与调用栈（第四章）</b><br/>• 局部变量、执行位置、f_back 链<br/>• 装饰器多出的一帧、生成器挂起的帧"]
    C5["<b>名称绑定（第五章）</b><br/>• 名称是指向对象的标签，不是盒子<br/>• == 比值，is 比身份，别名共享同一对象"]
    C2 -->|"执行 def：把 code object 包成函数对象"| C3
    C3 -->|"每次调用：为函数建一个帧"| C4
    C4 -->|"帧里的局部变量：名称绑定到对象"| C5
```

**说明**：

- **编译与 code object**：编译在进程运行期间、第一次用到模块时发生，单位是整个模块，函数体是嵌套的 code object（[第二章](#二python-不是逐行解释)）。
- **函数对象**：执行 `def` 时把 code object 与 `__globals__`、默认值、cell 封装在一起；`__globals__` 决定全局名称在定义它的模块里查（[第三章](#三函数对象code-object-的运行时封装)）。
- **执行帧与调用栈**：每次调用建一个帧，`f_back` 连成调用栈，traceback、装饰器的 `wrapper` 帧、生成器的暂停都看得见（[第四章](#四执行帧与调用栈)）。
- **名称绑定**：帧里的名称只是指向对象的标签，几个名称可以指向同一个可变对象（[第五章](#五名称绑定名称不是变量盒子)）。

### 1. 本文的章节安排

| 章 | 主题 | 小节 |
|---|---|---|
| 二 | Python 不是"逐行解释" | 1 从源码到执行：一个 add 脚本<br/>2 什么时候编译，一次编译多少<br/>3 code object 里装着什么<br/>4 字节码怎么执行<br/>5 小结：源码、code object、函数对象、帧 |
| 三 | 函数对象 | 1 函数对象带着什么<br/>2 每执行一次 def 造一个新对象<br/>3 默认值存在函数对象里，只算一次 |
| 四 | 执行帧与调用栈 | 1 帧里有什么<br/>2 调用栈与 traceback<br/>3 装饰器多出一帧<br/>4 生成器的帧可以停住 |
| 五 | 名称绑定 | 1 赋值是让名称指向对象<br/>2 比值用 ==，比身份用 is<br/>3 多个组件共用一个可变对象 |
| 六 | 本文小结 |  |
| 七 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、Python 不是"逐行解释"

"解释器读一行、执行一行"是入门时的近似，但它解释不了为什么一个函数里的语法错误会让整个模块都无法导入，也解释不了为什么闭包能记住外层变量。解释器执行的是编译得到的字节码，不是源文件的文本。

### 1. 从源码到执行：一个 add 脚本

本章都用这个五行的脚本：

```python title='script.py'
def add(x, y):
    return x + y


print(add(2, 3))
```

执行 `python script.py` 时，CPython 先编译，再执行：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440, "rankSpacing": 30, "curve": "linear"}}}%%
%% 图：CPython 从源码编译到函数调用的执行链路
flowchart TB
    subgraph COMPILE["编译：脚本启动 / 首次导入源码模块时"]
        SRC["<b>源码 .py</b><br/>• def add(x, y): …<br/>• add(2, 3)"]
        AST["<b>抽象语法树 AST</b>"]
        CO["<b>模块 code object</b><br/>常量表里包含 add 的 code object"]
        SRC -- "parser：解析" --> AST
        AST -- "compiler：生成字节码" --> CO
    end
    subgraph EXEC["解释器：在帧中执行字节码，维护调用栈"]
        MOD["<b>模块执行帧</b><br/>开始执行顶层代码"]
        FN["<b>add 函数对象</b><br/>• __code__ 指向已编译的函数体<br/>• __globals__ 指向模块字典"]
        FR["<b>add 的执行帧</b><br/>• 局部变量 x = 2、y = 3<br/>• 执行函数体，返回 5"]
        MOD -- "执行 def：创建函数对象，绑定 add" --> FN
        FN -- "执行 add(2, 3)：每次调用创建新帧" --> FR
    end
    CO -- "交给解释器执行" --> MOD
```

**说明**：

- **编译器处理代码**：整个模块先编译，函数体也在这时编成嵌套的 code object；执行 `def` 和调用函数都不重新编译。
- **解释器运行代码**：先在模块帧里执行顶层字节码，遇到 `def` 创建函数对象，遇到普通函数调用进入新帧，返回后继续调用者。它是执行这些步骤的运行时，不是链路上的另一份代码产物。
- **缓存可以跳过编译**：导入源码模块时，若有有效的 `.pyc`，直接读回 code object，再从执行模块代码开始；同一进程已导入的模块通常连执行也跳过（[《模块与导入系统》](/python-modules-and-the-import-system.html)）。

### 2. 什么时候编译，一次编译多少

Python 没有 `javac` 那样一个单独的编译步骤，但编译确实发生，而且有明确的触发时机：

| 触发 | 编译什么 | 产物放哪 |
|---|---|---|
| `python script.py` 启动 | 整个 `script.py` | 内存里的 code object；**不**写 `.pyc` |
| 第一次 `import mod`（[《模块与导入系统》](/python-modules-and-the-import-system.html)） | 整个 `mod.py`，含其中每个函数体、类体 | 内存里的 code object，并写到 `__pycache__/mod.cpython-312.pyc` 缓存；下次导入若源文件没变，直接读 `.pyc` 跳过编译 |
| `exec(src)` / `eval(expr)` / `compile(src, ...)` | 传入的字符串 | 返回或直接执行 code object——这是"运行时编译"的显式入口 |
| 交互式解释器每输入一条语句 | 那一条语句 | 立刻执行 |

Table: Python 编译的触发时机与产物

编译的单位是**整个模块**。下面这个文件里，写错的那一行在一个从来没有被调用的函数里：

```python title='bad.py：语法错误在没人调用的函数里'
print("顶层第一行")


def never_called():
    return 1 +
```

```text title='import bad 的输出（省略前几行和目录名）'
  File "bad.py", line 5
    return 1 +
              ^
SyntaxError: invalid syntax
```

"顶层第一行"没有打印出来：整个文件要先编译成功，才会开始执行第一行。所以一个函数里的语法错误，会让整个模块都导入不了。

> [!NOTE] 与 Java 对照：编译与执行
> `javac` 通常在构建期把源码编成 `.class`，JVM 运行时加载字节码，解释执行，并可将热点代码 JIT 编译成机器码。这里讨论的 CPython 3.12 在脚本启动或源码模块导入时编译，之后解释执行字节码；`.pyc` 是编译缓存，不是必须预先构建的交付物。

### 3. code object 里装着什么

code object 是一个普通的 Python 对象，可以直接拿来看。`compile` 只编译、不执行，正好用来看 `script.py` 编译出了什么：

```python title='只编译 script.py，看得到的 code object'
source = open("script.py").read()
module_code = compile(source, "script.py", "exec")   # 只编译，不执行
add_code = module_code.co_consts[0]

print("模块:", module_code.co_names, module_code.co_consts)
print("add :", add_code.co_varnames, add_code.co_consts)
```

```text title='模块的常量表里装着 add 的 code object（地址用 0x… 代替）'
模块: ('add', 'print') (<code object add at 0x…, file "script.py", line 1>, 2, 3, None)
add : ('x', 'y') (None,)
```

![script.py 编译出的两个 code object](/img/in-post/python-execution-model-code-objects-functions-and-frames-code-objects.svg)

**说明**：

- **`co_code`** 是字节码。指令不直接带名字和常量，只带下标：`LOAD_CONST 1` 就是取 `co_consts` 的第 1 格，得到 2。
- **`co_names`** 是按名字查找时用的字符串，**`co_varnames`** 是局部变量的名字，参数也在里面。
- **`co_consts`** 是常量表。第 0 格就是 `add` 的 code object：函数体在编译模块时已经编好，放在这里等着用。
- 执行 `def add` 对应前三条指令：取出第 0 格，用它造一个函数对象，绑定到名称 `add`。这里没有再编译一次。

函数对象造好以后，用 `add.__code__` 可以拿到同一个 code object。

### 4. 字节码怎么执行

`dis` 把 `co_code` 里的字节翻译成指令名：

```python title='用 dis 看 add 的字节码'
import dis


def add(x, y):
    return x + y


dis.dis(add)
```

CPython 3.12 的输出：

```text title='add 的字节码：五条指令'
  4           0 RESUME                   0

  5           2 LOAD_FAST                0 (x)
              4 LOAD_FAST                1 (y)
              6 BINARY_OP                0 (+)
             10 RETURN_VALUE
```

共五条指令。`RESUME` 是每个函数的第一条，检查有没有信号等事件要处理，不动局部变量和值栈；后面四条把两个局部变量压栈、做二元运算、返回。指令集会随 CPython 版本变化（3.11 起大量指令被重写以支持自适应特化），但读法是稳定的：左列是源码行号，中间是字节偏移，右边是指令名和参数。

调用 `add(2, 3)` 时，这几条指令在 add 的帧里逐条执行，操作的是帧里的局部变量格子和值栈：

{% include anim.html name="python-execution-model-code-objects-functions-and-frames-add-steps" title="add(2, 3) 的字节码在帧里逐条执行的逐步演示" %}

每步对应的解释器源码行取自 CPython v3.12.12 的 [`Python/bytecodes.c`](https://github.com/python/cpython/blob/v3.12.12/Python/bytecodes.c) 和 [`Python/ceval.c`](https://github.com/python/cpython/blob/v3.12.12/Python/ceval.c)。

### 5. 小结：源码、code object、函数对象、帧

源代码文本，加上它依次变成的三种对象，后面每一章都会用到：

| 形态 | 是什么 | 什么时候产生 | 保存在哪里 | Java 对照 |
| :--- | :--- | :--- | :--- | :--- |
| 源代码 | `.py` 文本 | 开发者编写 | 磁盘上的 `.py` 文件；也可来自内存字符串 | `.java` 源文件 |
| code object | 字节码、常量表、变量名表、行号表 | 编译时产生，也可从有效 `.pyc` 读回 | 进程内存；函数通过 `__code__` 引用；嵌套代码在外层的 `co_consts` 中；导入时可缓存到磁盘 `.pyc` | 类比 `.class` 中方法的字节码与元数据；加载后由 JVM 管理 |
| 函数对象 | code object + 默认参数 + 全局命名空间 + 闭包 + 注解 | 执行到 `def` 时 | 进程内存中的对象，由模块字典、局部变量或容器等引用 | 方法本身不是函数对象；lambda 的函数式接口实例可类比，但不等同 |
| 执行帧（frame） | 一次执行的局部变量、指令位置、调用者链 | 开始执行模块或调用函数时 | 线程的活动调用栈；返回后仍可被 traceback 等保留；生成器的暂停帧由生成器持有 | JVM 栈中的方法调用帧 |

Table: 源代码文本与它变成的三种对象

字节码格式和执行循环属于 CPython 实现细节，不属于语言规范。但 code object、函数对象、帧这三个概念在所有主流实现中都存在，理解它们不会被版本差异推翻。

## 三、函数对象：code object 的运行时封装

### 1. 函数对象带着什么

执行到 `def` 语句时，解释器用编译好的 code object 创建一个函数对象，并把名称绑定到它。函数对象携带了运行这段代码所需的全部上下文：

```python title='函数对象携带的上下文：__code__、__defaults__、__globals__'
def predict(x, scale=2):
    """Scale the input."""
    return x * scale


print(type(predict))            # <class 'function'>
print(predict.__code__)         # <code object predict at 0x..., file "...", line 1>
print(predict.__defaults__)     # (2,)
print(predict.__doc__)          # Scale the input.
print(predict.__qualname__)     # predict
print(predict.__globals__ is globals())   # True
```

![函数对象 predict 的字段各指着什么](/img/in-post/python-execution-model-code-objects-functions-and-frames-function-fields.svg)

**说明**：

- **`__code__`** 指着编译时就造好的 code object，执行 `def` 不会再编译一次。
- **`__defaults__`** 指着一个元组，从右往左对应最后几个参数：这里只有一格，是 `scale` 的默认值 2。
- **`__closure__`** 是 `None`，因为 `predict` 没有用到外层函数的变量。用到时它是一个装着 cell 的元组，见[《作用域与闭包》](/python-scopes-and-closures.html)。
- **`__globals__`** 指回模块字典，而模块字典里的 `predict` 又指着这个函数对象。

`__globals__` 是函数定义所在模块的命名空间字典——这决定了函数里的全局名称在**定义它的模块**中查找，而不是在调用它的模块中。[《作用域与闭包》](/python-scopes-and-closures.html)的作用域规则、[《模块与导入系统》](/python-modules-and-the-import-system.html)里"模块的顶层代码执行后名称才存在"，都以 `__globals__` 这个字段为基础——查全局名称就是查这个字典。

### 2. 每执行一次 def 造一个新对象

`def` 是语句，每执行一次就创建一个新的函数对象。两个函数对象可以共享同一个 code object：

```python title='每执行一次 def 就是一个新函数对象，code object 可共享'
def make():
    def f():
        return 1
    return f


a, b = make(), make()
print(a is b, a.__code__ is b.__code__)   # False True
```

这就是为什么函数在 Python 里是"一等对象"：它可以被赋值、传参、返回、放进容器、动态添加属性——本质上它就是一个带有 `__call__` 的普通对象。[《装饰器、生成器与上下文管理器》的「装饰器」一章](/python-decorators-generators-and-context-managers.html#二装饰器用闭包和描述符改写调用路径)的装饰器把这件事用到极致：`@log_call` 只是把名称 `predict` 重新绑定到另一个函数对象。

> [!NOTE] 与 Java 对照：函数与方法
> Java 的方法本身不是普通对象；lambda 和方法引用通过函数式接口实例来传递行为。Python 的 `def` 则是运行时语句，执行后得到的函数对象可以直接赋值、传参和返回。

### 3. 默认值存在函数对象里，只算一次

`__defaults__` 里的默认值是在执行 `def` 时算好的，不是每次调用时再算。默认值是数字、字符串时看不出区别，是列表、字典时就会出问题：

```python title='两次调用用的是同一个列表'
def add(x, seen=[]):
    seen.append(x)
    return seen


print(add(1))                # [1]
print(add(2))                # [1, 2]    —— 上一次的 1 还在
print(add.__defaults__)      # ([1, 2],) —— 改的就是函数对象里存的那个列表
```

![两次调用的 seen 指着同一个默认列表](/img/in-post/python-execution-model-code-objects-functions-and-frames-shared-default.svg)

1. 执行 `def` 时，`[]` 求值一次，得到一个空列表，存进 `add.__defaults__`。
2. `add(1)` 没有传 `seen`，局部变量 `seen` 就指向这个列表，追加 1。
3. `add(2)` 也没有传，`seen` 指向的还是同一个列表，里面已经有 1。

修法是用 `None` 作默认值，在函数体里新建列表。函数体每次调用都会执行，所以每次都是新的：

```python title='用 None 作默认值，在函数体里新建'
def add(x, seen=None):
    if seen is None:
        seen = []
    seen.append(x)
    return seen
```

在推理服务里，这种写法会让上一个请求的数据出现在下一个请求里。[《作用域与闭包》](/python-scopes-and-closures.html#五延迟绑定cell-是共享的)里 `lambda i=i: i` 反过来利用了这一点：默认值只算一次，正好用来把当时的值存下来。

## 四、执行帧与调用栈

### 1. 帧里有什么

每次调用函数，解释器创建一个执行帧，包含局部变量、当前执行到的指令位置、指向调用者帧的引用。帧对象可以被观察：

```python title='用 inspect.currentframe 观察当前帧与调用者'
import inspect


def show_frame():
    frame = inspect.currentframe()
    print(frame.f_code.co_name, list(frame.f_locals), frame.f_back.f_code.co_name)


show_frame()    # show_frame ['frame'] <module>
```

一帧里具体有什么，决定了后面几章的行为。帧对象上能直接读到的字段：

| 字段 | 内容 | 后面哪里用到 |
|---|---|---|
| `f_code` | 正在执行的 code object | 上一章：同一个 code object 可以同时有多帧在跑（递归） |
| `f_locals` | 当前作用域的局部名称映射 | [《作用域与闭包》](/python-scopes-and-closures.html)：普通函数的局部变量每次调用一份 |
| `f_globals` / `f_builtins` | 函数定义所在模块的字典、内置名称的字典 | [《作用域与闭包》](/python-scopes-and-closures.html)：全局名称不存在帧里，帧只带着"去哪个字典找"的指针 |
| `f_lineno` | 当前执行到哪一行 | 帧记着执行到哪条指令（行号由它换算），之后从那里继续——生成器靠的就是这个执行位置 |
| `f_back` | 调用者的帧 | 调用栈就是沿 `f_back` 串起来的链；异常沿这条链往上找 `except` |

Table: 帧对象的字段，以及各自在哪里起作用

> [!NOTE] f_locals 在 3.13 的变化
> CPython 把函数的局部变量放在帧内部的一排格子里，不放在字典里。3.12 及之前，函数帧的 `f_locals` 是从这些格子复制出来的字典，改它通常不会影响局部变量；3.13 起（PEP 667）它是一个代理，写进去会改到格子里。模块和类体不用这种格子，它们的 `f_locals` 就是命名空间字典本身。

### 2. 调用栈与 traceback

traceback 显示的调用链，就是异常发生时沿 `f_back` 串起来的帧：

```python title='traceback 就是沿 f_back 串起来的帧链'
def inner():
    raise ValueError("boom")


def outer():
    inner()


try:
    outer()
except ValueError as exc:
    tb = exc.__traceback__
    while tb:
        print(tb.tb_frame.f_code.co_name, tb.tb_lineno)
        tb = tb.tb_next
```

```text title="运行输出：从最外层到出错的那一层"
<module> 10
outer 6
inner 2
```

三行各是一帧：模块顶层执行到第 10 行调用了 `outer`，`outer` 执行到第 6 行调用了 `inner`，`inner` 在第 2 行抛出异常。

![异常抛出时的三个帧与三个 traceback 对象](/img/in-post/python-execution-model-code-objects-functions-and-frames-frames-traceback.svg)

**说明**：

- **帧**用 `f_back` 连起来，方向是从里往外：被调用的指着调用它的。
- **traceback 对象**每个对应一帧，用 `tb_next` 连起来，方向相反，从外往里。上面的循环沿 `tb_next` 走，所以先打印 `<module>`，最后才是出错的 `inner`。
- **`tb_lineno`** 记的是异常经过这一帧时的行号。帧之后还会往下执行，`f_lineno` 会变，`tb_lineno` 不变。
- traceback 只包含从捕获异常的那一帧到抛出异常的那一帧；`f_back` 则一直连到最外层。

### 3. 装饰器多出一帧

`logged` 是一个最简单的装饰器：它返回 `wrapper`，`wrapper` 再调用原函数。在 `handle` 里沿 `f_back` 把整个调用栈打印出来：

```python title="沿 f_back 打印调用栈"
import functools
import inspect


def show_stack():
    """从调用者的帧出发，沿 f_back 走到最外层，逐帧打印。"""
    frame = inspect.currentframe().f_back
    while frame:
        names = list(frame.f_locals)[:3]
        print(f"{frame.f_code.co_name:10s} 局部变量 {names}  第 {frame.f_lineno} 行")
        frame = frame.f_back


def logged(fn):
    @functools.wraps(fn)
    def wrapper(*args):
        return fn(*args)
    return wrapper


@logged
def handle(request_id):
    show_stack()


handle(42)
```

```text title="handle 和模块之间多了一层 wrapper（Python 3.12）"
handle     局部变量 ['request_id']  第 23 行
wrapper    局部变量 ['args', 'fn']  第 17 行
<module>   局部变量 ['__name__', '__doc__', '__package__']  第 26 行
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：装饰器让调用栈多一层：左边不加装饰器，右边加了 @logged，handle 与模块顶层之间多出 wrapper 的帧
flowchart LR
    subgraph PLAIN["不加装饰器"]
        direction TB
        P1["<b>handle 的帧</b><br/>request_id = 42"] -- "f_back" --> P2["模块顶层的帧"]
    end
    subgraph DECO["加了 @logged"]
        direction TB
        D1["<b>handle 原函数的帧</b><br/>request_id = 42"] -- "f_back" --> D2["<b>wrapper 的帧</b><br/>• args = (42,)<br/>• fn = 原来的 handle"] -- "f_back" --> D3["模块顶层的帧"]
    end
    PLAIN ~~~ DECO

    classDef extra fill:#fff7e0,stroke:#c98a00,stroke-width:2px,color:#222
    class D2 extra
```

装饰之后，名字 `handle` 指向的其实是 `wrapper`，调用要先进 `wrapper` 的帧，再由它调原函数。报错时 traceback 里多出来的那一行 `wrapper` 就是黄色这一帧（[《装饰器、生成器与上下文管理器》的「装饰器」一章](/python-decorators-generators-and-context-managers.html#二装饰器用闭包和描述符改写调用路径)）。

### 4. 生成器的帧可以停住

函数体里有 `yield` 的函数是生成器函数。调用它不会执行函数体，只得到一个生成器对象；每次 `next()` 才往下执行一段。生成器对象的 `gi_frame` 就是它的帧：

```python title="看生成器对象带着的帧"
def countdown(n):
    while n > 0:
        yield n
        n -= 1


gen = countdown(3)
print("还没开始：第", gen.gi_frame.f_lineno, "行，局部变量", gen.gi_frame.f_locals)
next(gen)
next(gen)
print("取了两个值之后停在：第", gen.gi_frame.f_lineno, "行，局部变量", gen.gi_frame.f_locals)
```

```text title="两次 next 之间，帧里的 n 和行号都留着（Python 3.12）"
还没开始：第 1 行，局部变量 {'n': 3}
取了两个值之后停在：第 3 行，局部变量 {'n': 2}
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：生成器的帧不随返回销毁：每次 next() 让同一帧从上次的 yield 继续，跑到下一个 yield 再停住
flowchart TB
    G0["<b>gen = countdown(3)</b><br/>• 造出生成器对象和它的帧，函数体一行都没执行<br/>• 帧里：n = 3"]
    G0 -- "next(gen)" --> G1["<b>跑到 yield 停住，交出 3</b><br/>帧里：n = 3，停在 yield 那一行"]
    G1 -- "next(gen)" --> G2["<b>从 yield 接着跑，n -= 1，再到 yield 停住，交出 2</b><br/>帧里：n = 2，停在 yield 那一行"]
    G2 -- "继续 next(gen) …" --> G3["<b>循环结束，函数体跑完</b><br/>抛出 StopIteration，帧销毁"]
```

普通函数的帧在 `return` 时就销毁了；生成器的帧挂在生成器对象上（`gi_frame`），局部变量和"停在第几行"都留着，所以能一次一次接着跑。`await` 的挂起与恢复用的是同一个机制（[《装饰器、生成器与上下文管理器》的「生成器与惰性执行」一章](/python-decorators-generators-and-context-managers.html#三生成器与惰性执行)）。

生产代码不应依赖 `inspect.currentframe()` 或修改帧对象，但调试器、profiler、`logging` 的调用位置记录都建立在帧之上。

> [!NOTE] 与 Java 对照：观察调用栈
> Java 也有调用帧，但通常通过 `StackTraceElement`、`StackWalker` 等有限视图观察调用栈，不能像 CPython 的 `inspect.currentframe()` 那样拿到包含局部状态的帧对象。

## 五、名称绑定：名称不是变量盒子

### 1. 赋值是让名称指向对象

Python 的赋值不是"把值放进一个盒子"，而是"让一个名称指向一个对象"。

```python title='赋值是绑定名称：两个名称指向同一个列表'
x = []
y = x
y.append(1)
print(x, y, x is y)     # [1] [1] True
```

这里只有一个列表对象，`x` 和 `y` 是它的两个名称。因此要分开四件事：**名称**、**对象**、**对象身份**（`id()`、`is`）、**对象可变性**。

> [!NOTE] 与 Java 对照：名称与类型
> Java 的对象变量同样持有引用，但变量有静态类型，赋值要经过编译期检查。Python 名称本身不固定类型，类型属于它绑定的对象。类型注解如何提供信息、由谁检查，见[《类型表达与 typing 工具箱》](/python-type-expression-and-the-typing-toolbox.html)。

### 2. 比值用 ==，比身份用 is

`==` 比较值，`is` 比较身份。

> [!NOTE] 与 Java 对照：值相等与身份相同
> 对两个对象引用，Python 的 `==` 大致相当于 Java 的 `equals()`，Python 的 `is` 相当于 Java 的引用 `==`：
>
> | 想问的问题 | Python 写法 | Java 写法 |
> | :--- | :--- | :--- |
> | 两个对象的**值**相等吗 | `a == b`（走 `__eq__` 比较协议） | `a.equals(b)` |
> | 两个名称指向**同一个对象**吗 | `a is b` | `a == b`（两边都是引用时） |
> | 是不是空 | `x is None` | `x == null` |
>
> Table: 值相等与身份相同：Python 与 Java 的写法对照
>
> 对照只到这里：Java 的 `equals()` 永远返回 `boolean`，Python 的 `__eq__` 可以返回任意对象。Java 的 `==` 在两边是 `int` 这类基本类型时也比较值，Python 没有基本类型。

对值做 `is` 判断，结果不可预期：


```python title='== 比值、is 比身份：对值做 is 结果不可预期'
a = 1000
b = 1000
print(a == b, a is b)                         # True True   —— 同一编译单元里的常量被合并
p = int("1000")
q = int("1000")
print(p == q, p is q)                         # True False  —— 运行时各自创建
```

第一组为 `True` 只是因为 CPython 编译器把同一 code object 里相同的常量合并进了常量表——这是实现细节：同样两行在交互式解释器里逐行输入，各自编译，`a is b` 就是 `False`；第二组是运行时分别创建的两个对象。所以工程代码中 `is` 只用于单例：`is None`，或者自己定义的哨兵对象。

`==` 也有要小心的地方：它的结果不一定是 `True` / `False`。NumPy 数组和 `torch.Tensor` 的 `a == b` 逐元素比较，得到的还是数组或张量：

```python title='张量的 == 逐元素比较，不能直接放进 if'
import torch

a = torch.tensor([1, 2])
b = torch.tensor([1, 3])
print(a == b)                 # tensor([ True, False])
print(torch.equal(a, b))      # False —— 想问「整个相等吗」用它

if a == b:                    # 报错：两个元素一真一假，不知道该算真还是假
    ...
```

最后一句报 `RuntimeError: Boolean value of Tensor with more than one value is ambiguous`。

> [!NOTE] 为什么不写 is True
> 比较的结果不一定是 Python 自己的 `True` 这个对象。`np.int64(3) == 3` 得到的是 `np.bool_`，它为真，但 `(np.int64(3) == 3) is True` 是 `False`。直接写 `if ok:` 就可以，PEP 8 也这样建议。

### 3. 多个组件共用一个可变对象

把同一个配置字典传给两个组件，其中一个改了它：

```python title='Trainer 改了 batch_size，Loader 读到的也变了'
config = {"batch_size": 8}


class Loader:
    def __init__(self, config):
        self.config = config            # 没有复制，只是多了一个名称


class Trainer:
    def __init__(self, config):
        self.config = config
        self.config["batch_size"] = 4   # Trainer 把 batch 调小


loader = Loader(config)
trainer = Trainer(config)
print(loader.config["batch_size"])      # 4
print(loader.config is trainer.config)  # True
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：三个名称指向同一个字典，从哪一个改，另外两个都会看到
flowchart LR
    M["模块里的 config"] --> D["<b>同一个 dict 对象</b><br/>batch_size：8 → 4"]
    L["loader.config"] -- "读到 4" --> D
    T["trainer.config"] -- "写入 4" --> D
    classDef hot fill:#fff7e0,stroke:#c98a00,stroke-width:2px,color:#222
    class D hot
```

`Loader` 的代码一行都没有错，出问题的原因在另一个文件里，所以这种错误很难查。两种避免的办法：

- 组件要改配置时先复制一份：`self.config = {**config, "batch_size": 4}`。
- 用不可变的配置对象，谁改谁报错，见[《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)。

DataLoader、预处理器和模型共用一个 Batch 时做原地操作，或者把可变对象放进缓存之后又去改它，原因都是同一个：名称有好几个，对象只有一个。

## 六、本文小结

- **编译**：源码在脚本启动或第一次导入时，以整个模块为单位编译成 code object；函数体是其中嵌套的 code object。导入的模块会写 `.pyc` 缓存，直接运行的脚本不写。
- **函数对象**：执行到 `def` 时创建，等于 code object + `__globals__` + 默认值 + cell；每执行一次 `def` 就是一个新的函数对象。默认值在这时算好，之后每次调用共用。
- **执行帧**：每次调用创建一个，存放局部变量与指令位置，用 `f_back` 指向调用者；traceback 就是这条链。
- **名称绑定**：名称是绑定到对象的标签，不是盒子；`==` 比值，`is` 比身份。

| 读代码时的疑问 | 原因 |
| :--- | :--- |
| 一个没被调用的函数里有语法错误，为什么整个模块导入失败 | 编译以整个模块为单位 |
| 函数里的全局名称为什么不受调用方影响 | 函数对象的 `__globals__` 指向定义它的模块 |
| 默认值写成 `[]`，为什么上次调用的内容还在 | 默认值在执行 `def` 时只算一次，存在函数对象里 |
| 加了装饰器后 traceback 为什么多一行 | 调用先进入 `wrapper` 的帧 |
| 配置对象传给多个组件后为什么互相影响 | 多个名称绑定的是同一个对象 |

Table: 五个疑问与对应的机制

配套代码：本文验证各个结论用的小脚本（`dis` 与 code object）在 [ai-learning-labs/python-for-ai-infra/01-language-mechanisms](https://github.com/arganzheng/ai-learning-labs/tree/main/python-for-ai-infra/01-language-mechanisms)，只依赖标准库。

## 七、自测

1. 一个模块里有个从未被调用的函数，函数体内有语法错误。`import` 这个模块会怎样？为什么？

   <details markdown="1"><summary>答案</summary>

   `import` 直接报 `SyntaxError`。编译以**整个模块**为单位，函数体在模块编译时就被编成嵌套的 code object，与它是否被调用无关。

   </details>

2. `python script.py` 会为 `script.py` 写 `.pyc` 吗？`import mod` 呢？

   <details markdown="1"><summary>答案</summary>

   直接运行的脚本不写；第一次 `import mod` 会把 code object 缓存到 `__pycache__/mod.cpython-312.pyc`，下次导入若源文件没变就直接读它、跳过编译。

   </details>

3. 模块 `a` 里定义的函数被模块 `b` 导入后调用，函数体里的全局名称在 `a` 还是 `b` 的命名空间里查找？靠哪个字段？

   <details markdown="1"><summary>答案</summary>

   在 `a` 里。函数对象的 `__globals__` 指向**定义它的模块**的命名空间字典，与谁调用它无关。

   </details>

4. `x = [1]; y = x; y.append(2)` 之后 `x` 是什么？为什么工程代码里 `is` 只用于 `None` 这类单例？

   <details markdown="1"><summary>答案</summary>

   `[1, 2]`：只有一个列表对象，`x` 和 `y` 是它的两个名称。`is` 比较的是身份，两个值相同的对象是不是同一个取决于实现细节（例如编译器是否合并了常量），结果不可预期。

   </details>

5. `def add(x, seen=[]): seen.append(x); return seen`，连续调用 `add(1)`、`add(2)`，第二次返回什么？怎么改？

   <details markdown="1"><summary>答案</summary>

   返回 `[1, 2]`。`[]` 在执行 `def` 时求值一次，存进 `add.__defaults__`，两次调用用的是同一个列表。改成 `seen=None`，在函数体里 `if seen is None: seen = []`。

   </details>

[^q0]: 三种。**code object**：编译的产物（字节码、常量表、名字表），在脚本启动或第一次导入模块时以整个模块为单位产生，函数体是嵌套在其中的 code object（[第二章](#二python-不是逐行解释)）。**函数对象**：执行到 `def` 语句时产生，把 code object 与 `__globals__`、默认值、cell 封装在一起（[第三章](#三函数对象code-object-的运行时封装)）。**执行帧**：每次调用时产生，存放这一次执行的局部变量和指令位置，并用 `f_back` 指向调用者（[第四章](#四执行帧与调用栈)）。帧里的名称只是绑定到对象的标签（[第五章](#五名称绑定名称不是变量盒子)）。
