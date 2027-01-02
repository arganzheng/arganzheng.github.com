---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（02）：名称在哪里被解析——作用域与闭包"
subtitle: "Where Names Are Resolved — Scopes and Closures"
tags: [Python]
catalog: true
date: 2026-01-22
updated: 2027-01-02
---

[《代码如何被执行》](/python-execution-model-code-objects-functions-and-frames.html)说函数对象携带 `__globals__`，帧里存放局部变量。那么函数体里写下一个名称时，Python 在哪里找它？答案是**编译期就决定了**——这是理解闭包、`nonlocal` 和"循环里的 lambda 全都返回同一个值"的钥匙。

本篇只回答一个问题：

> **函数体里写下一个名称，Python 去哪里找它；外层函数返回之后，内层函数为什么还能用它的变量？[^q0]**

## 一、总览

本篇先讲规则，再讲实现，最后讲由实现带来的现象：名称归属哪个作用域是编译期定的（第二章）；内层函数用到的外层变量存在 cell（一个只装一个值的小对象）里，这就是闭包（第三章）；`UnboundLocalError` 和延迟绑定都是这两条的直接后果（第四、五章）；最后是闭包与类的取舍（第六章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先讲名称归属的规则和闭包的实现，再讲两条带来的两个现象，最后是闭包与类的取舍
flowchart TB
    subgraph RULE["规则与实现（第二、三章）"]
        direction TB
        C2["<b>LEGB 是编译期规则（第二章）</b><br/>• 编译时把每个名称归进局部、外层、全局、内置<br/>• 四类名称存在不同的地方，取值指令也不同"]
        C3["<b>闭包：函数对象 + cell（第三章）</b><br/>• 外层变量存在 cell 里，不在帧里<br/>• 内层函数的 __closure__ 引用 cell"]
        C2 -->|"外层变量归进 Enclosing：它存在哪"| C3
    end
    subgraph EFFECT["两个直接后果（第四、五章）"]
        direction TB
        C4["<b>nonlocal 与 UnboundLocalError（第四章）</b><br/>• 赋值让名称在整个函数里变成局部<br/>• global / nonlocal 声明"]
        C5["<b>延迟绑定（第五章）</b><br/>• 循环里的 lambda 共享同一个 cell<br/>• 默认参数的修法"]
        C4 -->|"读外层变量：调用时才去 cell 里读"| C5
    end
    C6["<b>闭包还是类（第六章）</b><br/>• 状态少、只读：闭包<br/>• 状态多、要检查或清理：类"]
    C3 -->|"归属规则与 cell 一起作用"| C4
    C5 -->|"闭包能保存状态，类也能"| C6
    classDef rule fill:#e3f2fd,stroke:#1565c0;
    classDef effect fill:#fff3e0,stroke:#ef6c00;
    classDef choice fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3 rule;
    class C4,C5 effect;
    class C6 choice;
```

**说明**：

- **LEGB 是编译期规则**：名称归哪个作用域看本函数里有没有对它的绑定，编译时就定了，运行时只按位置取值（[第二章](#二legb-是编译期规则)）。
- **闭包：函数对象 + cell**：被内层函数用到的外层变量放在 cell 里，外层帧销毁后 cell 仍被 `__closure__` 引用（[第三章](#三闭包就是函数对象--cell)）。
- **`nonlocal` 与 `UnboundLocalError`**：函数里任何位置对名称赋值，它在整个函数里都是局部变量；改外层的要声明（[第四章](#四nonlocal-与-unboundlocalerror)）。
- **延迟绑定**：多个闭包共享同一个 cell，调用时才读，读到的是最终值（[第五章](#五延迟绑定cell-是共享的)）。
- **闭包还是类**：两种保存状态的方式按状态的数量和生命周期取舍（[第六章](#六闭包还是类)）。

### 1. 本文的章节安排

| 章 | 主题 | 小节 |
|---|---|---|
| 二 | LEGB 是编译期规则 | 1 LEGB：名称的四层<br/>2 编译器怎么给名称分类<br/>3 四类名称各存在哪<br/>4 取值指令 |
| 三 | 闭包就是"函数对象 + cell" | `__closure__`、cell 的生命周期 |
| 四 | `nonlocal` 与 `UnboundLocalError` | 改外层的变量要先声明 |
| 五 | 延迟绑定：cell 是共享的 | 1 现象与原因<br/>2 修法：创建时把值存下来<br/>3 例子：循环里注册 hook |
| 六 | 闭包还是类 | 同一个重试计数的两种写法、三点区别 |
| 七 | 本文小结 |  |
| 八 | 自测 | 4 道题 |

Table: 本文的章节安排

## 二、LEGB 是编译期规则

### 1. LEGB：名称的四层

名称查找的四层通常叫 LEGB，按**由内到外**的顺序排：

- **L**ocal：当前函数。
- **E**nclosing：包着它的外层函数。
- **G**lobal：所在的模块。
- **B**uiltins：内置名称，例如 `len`、`print`。

Python 没有变量声明。**一个名称属于哪一层，由"这个函数体里有没有绑定它"决定，而且是在编译期、看整个函数体一次决定的。** "绑定"就是让名称指向一个对象，除了赋值，参数、`for x`、`import x`、`def x` 都算。

> [!NOTE] 与 Java 对照：声明与赋值
> Java 里 `int count;` 先声明局部变量，之后的 `count++` 只是使用；Python 里一句 `count = 99` 本身就让编译器把 `count` 归为本函数的局部变量，不管它写在函数的第几行（显式 `global` / `nonlocal` 除外）。

### 2. 编译器怎么给名称分类

编译器编译每个函数时，把函数体里出现的每个名字归进四类之一，记在这个函数的 code object 的四张名单上：

| code object 上的名单 | 类别 | 是什么 |
|---|---|---|
| `co_varnames` | 局部变量 | 本函数自己的变量（含参数），只有自己用 |
| `co_cellvars` | cell 变量 | 本函数自己的变量，但内层函数也要用 |
| `co_freevars` | 自由变量 | 不是本函数的，从外层函数借来的 |
| `co_names` | 全局名称 | 既不是自己的、也不是外层函数的：运行时到模块和内置里按名字找。这张名单其实是“按名字查的字符串表”，属性名、`import` 的模块名也记在这里，所以它不全是作用域意义上的全局变量 |

Table: code object 上的四张名单，对应编译器给名字分的四类

前三类的区别在于变量是谁的、有没有被内层函数用到。cell 是一个只装一个值的小对象，放在帧外面，外层函数和内层函数都通过它读写同一个变量（第 3 节有图）。

对函数体里的每个名称，编译器做的是同一串判断：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：编译器给函数里的一个名称分类，以及对应的取值指令
flowchart TB
    N["函数体里出现名称 x"] --> D{"本函数声明了<br/>global x 或 nonlocal x？"}
    D -- "global x" --> GL["<b>全局名称</b><br/>• LOAD_GLOBAL<br/>• 先查模块 __dict__，再查 builtins"]
    D -- "nonlocal x" --> FV["<b>自由变量</b><br/>• LOAD_DEREF<br/>• 从外层函数的 cell 取值"]
    D -- "都没有" --> A{"本函数里绑定了 x？<br/>（参数、=、+=、for x、import x、def x）"}
    A -- "绑定了" --> IN{"内层函数引用了 x？"}
    IN -- "没有" --> LO["<b>局部变量</b><br/>• LOAD_FAST：帧里的局部槽位<br/>• 可能还没有值时用 LOAD_FAST_CHECK"]
    IN -- "引用了" --> CV["<b>cell 变量</b><br/>• LOAD_DEREF<br/>• 放进 cell，与内层函数共享"]
    A -- "没绑定" --> E{"外层函数里绑定了 x？"}
    E -- "是" --> FV
    E -- "否" --> GL
```

第二步只问"有没有绑定"，不问绑定出现在第几行。

**例子**：模块里有一个 `count = 10`，三个函数各自读它。

```python title="只读、先读后赋值、声明后赋值：同一个 count 的三种归类"
import traceback

count = 10


def only_read():
    return count                # 整个函数没有给 count 赋值


def read_then_assign():
    first = count               # 第一行想读模块里的 count
    count = 99                  # 后面才赋值
    return first


def declare_then_assign():
    global count                # 先声明
    first = count
    count = 99
    return first


for fn in (only_read, read_then_assign, declare_then_assign):
    names = str(fn.__code__.co_varnames)
    try:
        result = fn()
    except UnboundLocalError as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        result = "UnboundLocalError，出错的行：" + frame.line.split("#")[0].strip()
    print(f"{fn.__name__:20s} 局部变量 {names:19s} → {result}")
print("模块里的 count 现在是", count)
```

```text title="运行输出（Python 3.12）"
only_read            局部变量 ()                  → 10
read_then_assign     局部变量 ('count', 'first')  → UnboundLocalError，出错的行：first = count
declare_then_assign  局部变量 ('first',)          → 10
模块里的 count 现在是 99
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：三个函数各自去哪里找 count：没有赋值的去模块字典，有赋值的只看自己的帧，声明了 global 的读写都落在模块字典
flowchart TB
    A["<b>only_read 的帧</b><br/>• 局部变量：无<br/>• 读 count：去模块字典"]
    B["<b>read_then_assign 的帧</b><br/>• 局部变量：count、first（没有值）<br/>• 读 count：本帧里是空的，报错"]
    C["<b>declare_then_assign 的帧</b><br/>• 局部变量：first<br/>• count 声明了 global"]
    MOD["<b>模块字典</b><br/>count = 10，最后被改成 99"]
    A -- "读到 10" --> MOD
    B ~~~ MOD
    C -- "读到 10，写入 99" --> MOD

    classDef bad fill:#fdecea,stroke:#c0392b,stroke-width:2px,color:#222
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    class B bad
    class A,C,MOD ok
```

中间那一帧没有连到模块字典的线：模块里明明有 `count = 10`，它不去看。由此得到三条后果，每条都能在上面的输出里找到：

1. **一个名字在一个函数里只归一类，不存在"前半段是全局、后半段是局部"。** `read_then_assign` 第一行想读的是模块里的 `count`，但函数后面有一句赋值，整个函数里的 `count` 就都是局部变量了。输出里出错的行是 `first = count`——读的那一行，而不是赋值那一行。
2. **局部变量可以"有位置、没有值"。** `count` 在 `read_then_assign` 的局部变量名单里，位置已经留好，只是执行到第一行时还没放进值。所以报的是 `UnboundLocalError`（局部变量还没绑定值），不是"找不到这个名字"的 `NameError`。
3. **要在函数里改外层的变量，必须先声明。** `declare_then_assign` 多了一句 `global count`，`count` 就从局部变量名单里消失了，读到 10、写入的 99 落在模块字典里（最后一行）。要改的是外层函数的变量时，用的是 `nonlocal`（第四章）。

> [!NOTE] 是哪条指令报的错
> 编译器看得出 `first = count` 这一行执行时 `count` 可能还没有值，所以这里生成的是 `LOAD_FAST_CHECK`，由它检查槽位是不是空的，是空的就抛 `UnboundLocalError`。能确定已经有值的地方才用 `LOAD_FAST`，它不做检查。

**类体不在这四层里。** 在类体里绑定的名称，方法里不能直接写：

```python title="方法里直接写类属性名"
class Pool:
    names = ["a"]

    def show(self):
        return names


Pool().show()        # NameError: name 'names' is not defined
```

类体不是函数，不算"外层函数"。编译 `show` 时，编译器在外层函数里找不到 `names`，就把它归为全局名称，运行时去模块字典里找，自然找不到。要写成 `self.names` 或 `Pool.names`。Java 的方法里可以直接写字段名，从 Java 转过来的人很容易在这里出错。

### 3. 四类名称各存在哪

下面的例子在四层里各放一个名字，再把四张名单打印出来：

```python title="四层各放一个名字：看 code object 上的四张名单"
import builtins

limit = 100                     # 模块里绑定


def outer(items):
    total = 0                   # 只在 outer 里用
    seen = []                   # outer 里绑定，inner 也要用

    def inner(x):
        doubled = x * 2         # 只在 inner 里用
        seen.append(doubled)    # 来自外层函数
        return min(doubled, limit)   # limit 来自模块，min 来自内置

    for item in items:
        total += inner(item)
    return total, inner


total, inner = outer([10, 80])
for fn in (outer, inner):
    code = fn.__code__
    print(fn.__name__)
    print("  局部变量 co_varnames:", code.co_varnames)
    print("  cell 变量 co_cellvars:", code.co_cellvars)
    print("  自由变量 co_freevars:", code.co_freevars)
    print("  按名字查的 co_names  :", code.co_names)
print("inner.__closure__[0].cell_contents =", inner.__closure__[0].cell_contents)
print("limit 在模块字典里:", "limit" in globals())
print("min 在 builtins 里:", hasattr(builtins, "min"))
```

```text title="运行输出（Python 3.12）"
outer
  局部变量 co_varnames: ('items', 'total', 'inner', 'item')
  cell 变量 co_cellvars: ('seen',)
  自由变量 co_freevars: ()
  按名字查的 co_names  : ()
inner
  局部变量 co_varnames: ('x', 'doubled')
  cell 变量 co_cellvars: ()
  自由变量 co_freevars: ('seen',)
  按名字查的 co_names  : ('append', 'min', 'limit')
inner.__closure__[0].cell_contents = [20, 160]
limit 在模块字典里: True
min 在 builtins 里: True
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 240}}}%%
%% 图：四层例子里每个名字存在哪：局部变量在各自的帧里，seen 在 cell 里被两边共同引用，limit 与 min 在两个字典里
flowchart TB
    subgraph IFR["inner 的帧（L，每次调用一个）"]
        IL["<b>局部变量</b><br/>• x、doubled<br/>• LOAD_FAST：就在本帧里"]
        IG["<b>全局名称</b><br/>• limit、min<br/>• LOAD_GLOBAL：按名字查字典"]
        IFV["<b>自由变量</b><br/>• seen<br/>• LOAD_DEREF：到 cell 里取"]
    end
    subgraph MOD["模块字典（G）：先查这里"]
        LIMIT["limit = 100"]
    end
    subgraph BI["内置字典（B）：模块里没有，再查这里"]
        MIN["min、len、print …"]
    end
    subgraph OF["outer 的帧（L，对 inner 来说是 E）"]
        OL["<b>局部变量</b><br/>items、total、item、inner"]
        OC["<b>cell 变量</b><br/>seen"]
    end
    subgraph FN["inner 函数对象"]
        CL["__closure__#91;0#93;"]
    end
    CELL(["<b>cell 对象</b><br/>装着列表 #91;20, 160#93;"])
    IG --> LIMIT
    LIMIT -.-> MIN
    IFV --> CL
    CL --> CELL
    OC --> CELL

    classDef cell fill:#fff7e0,stroke:#c98a00,stroke-width:2px,color:#222
    class CELL,OC,IFV,CL cell
```

**说明**：

- **局部变量**（`x`、`doubled`、`total` …）：在谁的帧里就是谁的，调用结束随帧消失。
- **`seen` 只有一份**，放在黄色的 cell 里。`outer` 的帧和 `inner` 函数对象各有一个箭头指向它：在 `outer` 的名单里它叫 cell 变量，在 `inner` 的名单里它叫自由变量，是同一个东西的两头。输出最后那个 `[20, 160]` 就是 `outer` 返回之后从 `inner` 手里的 cell 读出来的。
- **`limit`、`min`** 不在任何帧里：`inner` 运行时先查模块字典，没有再查内置字典。所以在模块里定义一个叫 `min` 的变量，会把内置的 `min` 挡住。

四类与 LEGB 四层**不是一一对应**：LEGB 说的是名字绑定在哪一层，四类说的是站在某个函数里看它存在哪、用哪条指令取。

| 名字绑定在哪一层（LEGB） | 站在使用它的函数里，编译器归为 | 值存在哪 | 取值指令 | 上例中 |
|---|---|---|---|---|
| L：本函数，没有内层函数用它 | **局部变量** | 这次调用的帧里 | `LOAD_FAST`（或 `LOAD_FAST_CHECK`） | `outer` 的 `total`<br/>`inner` 的 `x`、`doubled` |
| L：本函数，且有内层函数用它 | **cell 变量** | 一个单独的 cell 对象里，帧只留一个指向它的引用 | `LOAD_DEREF` | `outer` 的 `seen` |
| E：外层函数 | **自由变量** | 外层函数的那个 cell（同一个对象） | `LOAD_DEREF` | `inner` 的 `seen` |
| G：模块<br/>B：内置 | **全局名称**（编译器不区分 G 与 B） | 模块的字典；找不到再查内置的字典 | `LOAD_GLOBAL` | `limit`（模块）<br/>`min`（内置） |

Table: LEGB 四层与编译器的四类名称怎样对应

L 这一层被拆成了两类，G 与 B 被并成了一类。

### 4. 取值指令

接着上面的例子，把 `inner` 里每个名字用的取值指令列出来：

```python title="inner 里每个名字用哪条指令取值"
import dis

for ins in dis.get_instructions(inner):
    if ins.opname.startswith("LOAD") and isinstance(ins.argval, str):
        print(f"{ins.argval:8s} {ins.opname}")
```

```text title="运行输出（Python 3.12）"
x        LOAD_FAST
seen     LOAD_DEREF
append   LOAD_ATTR
doubled  LOAD_FAST
min      LOAD_GLOBAL
doubled  LOAD_FAST
limit    LOAD_GLOBAL
```

`x`、`doubled` 是 `LOAD_FAST`，`seen` 是 `LOAD_DEREF`，`min`、`limit` 是 `LOAD_GLOBAL`，与上面那张表逐行对得上（`append` 是属性，用 `LOAD_ATTR`）。

下图是 `outer` 第二次调用 `inner`（`x` 是 80）、执行到 `min(doubled, limit)` 那一行时的样子。一次调用的帧里有一段连续的槽，编译时就排好了谁在第几格，`LOAD_FAST`、`LOAD_DEREF` 后面的数字就是槽的下标：

![inner(80) 执行时五个名称各从哪里取值：x、doubled 直接在帧的槽 0、槽 1 里，seen 的槽 2 存着 cell 的引用，limit 在模块字典里查到，min 在模块字典里没有，再到内置字典里查到](/img/in-post/python-scopes-and-closures-slots.svg)

**说明**：

- **`LOAD_FAST`（蓝）一步到位**：槽里就是 `x`、`doubled` 的值。
- **`LOAD_DEREF`（黄）多走一步**：槽 2 里存的是 cell 的引用，要进 cell 才拿到列表。
- **`LOAD_GLOBAL`（绿）按名字查字典**：`limit` 在模块字典里查到；`min` 在模块字典里没有，再查内置字典。只有这一种在运行时才去"找"，前两种的下标在编译时已经定了。

> [!NOTE] 在 3.14 及以后的版本上跑这段代码
> 打印出来的 `LOAD_FAST` 多半会变成 `LOAD_FAST_BORROW`。它仍然按同一个下标从槽里取值，只是不增加对象的引用计数。

## 三、闭包就是"函数对象 + cell"

`outer([10, 80])` 返回之后，它的帧已经销毁，`inner` 为什么还能往 `seen` 里追加？因为 `seen` 不在 `outer` 的帧里，而在 cell 里，`inner` 函数对象通过 `__closure__` 拿着这个 cell。接着上面的例子：

```python title="闭包的实体：co_cellvars、co_freevars 与 __closure__ 里的 cell"
print(outer.__code__.co_cellvars)        # outer 里要与内层共享的变量
print(inner.__code__.co_freevars)        # inner 里从外层借来的变量
print(inner.__closure__)                 # inner 函数对象手里的 cell
print(inner.__closure__[0].cell_contents)
inner(5)                                 # outer 早已返回，inner 仍能往 seen 里追加
print(inner.__closure__[0].cell_contents)
```

```text title="运行输出（Python 3.12，地址每次运行不同，这里用 0x… 代替）"
('seen',)
('seen',)
(<cell at 0x…: list object at 0x…>,)
[20, 160]
[20, 160, 10]
```

```mermaid
%% 图：闭包里的三个对象：outer 的帧、cell、inner 函数对象，以及 outer 返回前后各自的去留
flowchart LR
    FR["<b>outer 的帧</b><br/>outer 返回后销毁"] -. "指向 cell 的引用<br/>随帧一起消失" .-> CELL(["<b>cell 对象</b><br/>装着列表 seen"])
    FN["<b>inner 函数对象</b><br/>模块里的名称 inner 指着它"] -- "__closure__#91;0#93;" --> CELL
    CALL["<b>inner(5) 的帧</b><br/>每次调用新建一个"] -- "LOAD_DEREF<br/>从 cell 取 seen" --> CELL

    classDef gone fill:#f4f4f4,stroke:#aaa,color:#777,stroke-dasharray:4 3
    classDef live fill:#fff7e0,stroke:#c98a00,color:#222
    class FR gone
    class CELL,FN,CALL live
```

| 步骤 | 发生了什么 | 这时谁指着 cell |
|---|---|---|
| ① 调用 `outer([10, 80])` | 新建 `outer` 的帧；`seen` 是 cell 变量，函数入口的 `MAKE_CELL` 先在帧里放一个空 cell，执行到 `seen = []` 时 `STORE_DEREF` 才把列表放进去 | `outer` 的帧 |
| ② 执行 `def inner` | 新建 `inner` 函数对象，把这个 cell 的引用放进它的 `__closure__` | `outer` 的帧、`inner` 函数对象 |
| ③ `outer` 返回 | 帧销毁；返回的 `inner` 函数对象绑定到模块里的名称 `inner` | 只剩 `inner` 函数对象 |
| ④ 调用 `inner(5)` | 新建 `inner` 的帧，入口的 `COPY_FREE_VARS` 把 `__closure__` 里的 cell 拷进帧的 `seen` 槽；`LOAD_DEREF` 从这个槽取到 cell、再取出列表，追加 10 | `inner` 函数对象、`inner(5)` 的帧 |

Table: 一个闭包从创建到被调用的四步

{% include anim.html name="python-scopes-and-closures-closure-cell-steps" title="outer([10, 80]) 与 inner(5) 执行时帧、cell 与 __closure__ 的逐步演示（CPython v3.12.12 的指令，含循环里的两次 inner 调用）" %}

所以 `inner` 还能用 `seen`：外层帧销毁了，但 cell 对象被内层函数对象引用着，所以还活着。再调用一次 `outer()` 会新建另一个 cell 和另一个 `inner` 函数对象，两次得到的闭包互不影响（[第四章](#四nonlocal-与-unboundlocalerror)的两个计数器就是这样各数各的）。这就是**词法作用域**：名称的解析依据函数**定义时**的代码结构，与调用位置无关。

在 AI-Infra 中闭包常用来携带少量配置进入回调：后端名、重试次数、指标标签、模型引用。

## 四、`nonlocal` 与 `UnboundLocalError`

读外层变量不需要声明，**重新绑定**外层变量需要 `nonlocal`：

```python title='用 nonlocal 重新绑定外层变量的计数器'
def make_counter(start=0):
    count = start

    def increment():
        nonlocal count
        count += 1
        return count

    return increment


c1 = make_counter()
c2 = make_counter()
print(c1(), c1(), c2())                  # 1 2 1 —— 两个计数器各数各的
print(c1.__closure__[0].cell_contents)   # 2     —— c1 两次改的是同一个 cell
```

两个计数器互不影响，因为每调用一次 `make_counter`，就新建一个 cell 和一个函数对象。下图是三次调用之后的样子：

![两个计数器：c1、c2 是两个函数对象，共用一份 increment 的字节码，各指着自己的 cell，c1 的 count 从 0 数到 2，c2 的从 0 数到 1](/img/in-post/python-scopes-and-closures-counters.svg)

- **代码只有一份**：两个函数对象的 `__code__` 是同一个 code object，里面只记着「要从外层借一个叫 `count` 的变量」，不记它的值。
- **值在各自的 cell 里**：`nonlocal count` 让 `count += 1` 改的是 `__closure__[0]` 指着的那个 cell。

去掉 `nonlocal` 会得到：

```text title='去掉 nonlocal 后的 UnboundLocalError'
UnboundLocalError: cannot access local variable 'count' where it is not associated with a value
```

原因在[第二章](#2-编译器怎么给名称分类)讲过：`count += 1` 也是赋值，`count` 就成了 `increment` 的局部变量，读的时候还没有值。这个错误经常出现在把一个模块级计数器、开关或缓存直接在函数里 `+=` 的时候——那时需要的是 `global`。

> [!NOTE] 与 Java 对照：修改捕获的状态
> Java 的 lambda 和匿名内部类捕获的外层局部变量必须是 `final` 或 effectively final，不能像 Python 的 `nonlocal count` 那样重新绑定。要累加状态，通常捕获数组、`AtomicInteger` 或其他对象的引用，再修改其内容；引用不能重新赋值，不代表对象不可变。

## 五、延迟绑定：cell 是共享的

### 1. 现象与原因

闭包最常见的陷阱：

```python title='延迟绑定陷阱：三个 lambda 都返回 2'
def make_fns():
    fns = []
    for i in range(3):
        fns.append(lambda: i)
    return fns


print([fn() for fn in make_fns()])          # [2, 2, 2]
```

> [!NOTE] lambda 的写法
> `lambda 参数列表: 表达式` 定义一个匿名函数，冒号前是参数，冒号后是返回值。`lambda: i` 的参数列表是空的，所以 `i` 不是参数，是要到外层去取的自由变量。

结果是 `[2, 2, 2]` 的原因：`i` 是 `make_fns` 的 cell 变量，三个 lambda 的 `__closure__` 指向**同一个** cell（可以打印 `id(fn.__closure__[0])` 验证，三者相同）。lambda 体里的 `i` 在**调用时**才 `LOAD_DEREF`，此时循环早已结束，cell 里是最后一个值。

### 2. 修法：创建时把值存下来

用默认参数。默认值在执行 `def` / `lambda` 时只算一次（[《代码如何被执行》的「默认值存在函数对象里，只算一次」一节](/python-execution-model-code-objects-functions-and-frames.html#3-默认值存在函数对象里只算一次)），正好把当时的值留住：

```python title='用默认参数在创建时固定 i'
fns.append(lambda i=i: i)                    # [0, 1, 2]
```

`i=i` 里等号左边是 lambda 自己的参数 `i`，右边是循环变量 `i` 此刻的值，被当作默认值存进函数对象（`fn.__defaults__`）；调用 `fn()` 时不传参，就用这个默认值，于是 lambda 体里的 `i` 变成了局部变量，不再去外层找。注意不能写成 `lambda i: i`——那是一个**必须**接收一个参数的恒等函数，`fn()` 会直接报 `TypeError: <lambda>() missing 1 required positional argument: 'i'`。

两种写法的差别在于值存在哪里：

```mermaid
%% 图：延迟绑定：三个 lambda 共享一个 cell，默认参数版各自存一份值
flowchart LR
    subgraph LATE["lambda: i"]
        direction TB
        F0["fns#91;0#93;"] -- "__closure__#91;0#93;" --> CELL["<b>make_fns 的 cell i</b><br/>循环结束后是 2"]
        F1["fns#91;1#93;"] -- "__closure__#91;0#93;" --> CELL
        F2["fns#91;2#93;"] -- "__closure__#91;0#93;" --> CELL
    end
    subgraph EARLY["lambda i=i: i"]
        direction TB
        G0["fns#91;0#93;.__defaults__ = (0,)"]
        G1["fns#91;1#93;.__defaults__ = (1,)"]
        G2["fns#91;2#93;.__defaults__ = (2,)"]
        G0 ~~~ G1 ~~~ G2
    end
    LATE ~~~ EARLY
```

左边三个函数对象指向同一个 cell，cell 只有一个"当前值"，调用时读到的都是循环结束后的 2；右边每个函数对象在创建时把 `i` 的值拷进自己的 `__defaults__`，之后循环再怎么改 `i` 都与它无关。

{% include anim.html name="python-scopes-and-closures-late-binding-steps" title="循环三轮里 cell i 被改写、默认值各存一份，以及调用时各读到什么的逐步演示" %}

### 3. 例子：循环里注册 hook

给三个模块各注册一个 hook，让它在运行时打印自己的名字。`partial(record, name)` 得到一个新的可调用对象，调用它等于调用 `record(name)`，`name` 的值在创建时就存进去了，意思比默认参数更清楚：

```python title="两种注册写法：lambda 与 partial"
from functools import partial


def record(name):
    print("forward:", name)


def register_hooks(names):
    late, fixed = [], []
    for name in names:
        late.append(lambda: record(name))       # 调用时才读 name
        fixed.append(partial(record, name))     # 现在就把 name 的值存下来
    return late, fixed


late, fixed = register_hooks(["encoder", "decoder", "head"])
for hook in late:
    hook()
print("----")
for hook in fixed:
    hook()
```

```text title="lambda 版三个 hook 都记成了最后一层"
forward: head
forward: head
forward: head
----
forward: encoder
forward: decoder
forward: head
```

程序不会报错，只是统计结果全都算到了 `head` 头上。为每个 GPU 生成一个任务函数、构造一批 Worker 回调时，也要这样把当轮的值存下来。

> [!NOTE] 与 Java 对照：捕获值与共享变量
> Java 的 lambda 捕获外层局部变量的值；如果值是引用，拷贝的也是引用。Python 闭包共享的是 cell，调用时读当前值。上面会变化的循环变量 `i` 在 Java 中不满足 effectively final，直接捕获会编译失败；通常在每轮声明一个新的局部变量保存当轮值，再交给 lambda。

## 六、闭包还是类

闭包和类都能"把状态和行为绑在一起"。同一个"最多重试 N 次"的计数，两种写法：

```python title="同一个重试计数：闭包版与类版"
def make_retry(limit):
    count = 0

    def allow():
        nonlocal count
        if count >= limit:
            return False
        count += 1
        return True

    return allow


class Retry:
    def __init__(self, limit):
        self.limit = limit
        self.count = 0

    def allow(self):
        if self.count >= self.limit:
            return False
        self.count += 1
        return True

    def reset(self):
        self.count = 0


allow = make_retry(2)
retry = Retry(2)
print([allow() for _ in range(3)])            # [True, True, False]
print([retry.allow() for _ in range(3)])      # [True, True, False]
```

计数的行为完全一样，状态存放的地方不同：

![同一个重试计数，闭包把 count 和 limit 存在两个 cell 里，由 __closure__ 元组按下标指着；类的实例把它们存在实例字典里，按名字存取，方法在所有实例共用的类字典里](/img/in-post/python-scopes-and-closures-state.svg)

`__closure__` 里只有下标，没有名字；实例字典里名字就是键，所以从外面读、改都方便。具体到三件事：

| 要做的事 | 闭包 `allow` | 类 `retry` |
|---|---|---|
| 从外面看当前计数 | `allow.__closure__[0].cell_contents`，还要知道它是第几个 cell | `retry.count` |
| 重置 | 做不到，要再返回一个函数 | `retry.reset()` |
| 用 pickle 传给别的进程 | 报错：`Can't get local object 'make_retry.<locals>.allow'` | 可以，前提是类定义在模块顶层 |

Table: 闭包与类保存状态时的三点区别

pickle 保存函数时只记"模块名 + 函数名"，到另一个进程里再按名字找回来，内层函数没有这样的名字可找。DataLoader 用 `spawn` 方式启动 worker 时，会把 `collate_fn` 用 pickle 传过去，所以它不能是内层函数或 `lambda`；需要带参数时，写成有 `__call__` 的类，或者对模块顶层的函数用 `partial`。

**怎么选**：

- 一两个只读配置、一个简单计数：闭包即可，代码短。
- 状态多于两三个、需要被外部检查或重置、有清理逻辑、要传给别的进程：用类。
- 闭包依赖了什么，从函数签名上看不出来。依赖的东西多了，也应该换成类，在 `__init__` 里写明。

[《装饰器、生成器与上下文管理器》的「装饰器」一章](/python-decorators-generators-and-context-managers.html#二装饰器用闭包和描述符改写调用路径)里，装饰器既可以用闭包写，也可以用类写，取舍标准相同。

## 七、本文小结

- 名称属于哪个作用域（Local → Enclosing → Global → Builtins）在**编译期**按"本函数里有没有绑定"决定，运行时只是按位置取值。
- 函数体内任何位置对一个名称赋值，它在整个函数里都是局部变量；要改外层的用 `global` / `nonlocal`。
- 类体不算外层函数：方法里要写 `self.x` 或 `类名.x`。
- 闭包 = 函数对象 + cell。外层帧销毁后，cell 被内层函数的 `__closure__` 引用着，所以还活着。
- cell 是共享的、调用时才读，所以循环里创建的多个闭包读到的是同一个变量的最终值。

## 八、自测

1. 一个函数里写了 `x = x + 1`，而 `x` 是全局变量，为什么读它会报 `UnboundLocalError` 而不是拿到全局值？

   <details markdown="1"><summary>答案</summary>

   名称的归属在**编译期**决定：函数体内出现对 `x` 的赋值，`x` 就是这个函数的局部变量，整个函数里都是——不存在"前半段全局、后半段局部"。读到 `x + 1` 时局部 `x` 还没有值，于是 `UnboundLocalError`。要改全局的 `x` 必须 `global x`（外层函数的变量则 `nonlocal`）。

   </details>

2. 循环里写 `fns.append(lambda: i)`，三个函数各返回什么？把 `i` 改成 `lambda i=i: i` 之后呢？

   <details markdown="1"><summary>答案</summary>

   第一种都返回 2，第二种返回 0、1、2。`lambda: i` 里的 `i` 是自由变量，三个函数的 `__closure__` 指向 `make_fns` 的**同一个** cell，调用时才读，读到的是循环结束后的值；`i=i` 在创建函数时把当时的值存进各自的 `__defaults__`，函数体里的 `i` 变成局部变量，不再读 cell。

   </details>

3. `outer()` 已经返回，它的帧销毁了，返回的 `inner` 为什么还能读到 `outer` 的局部变量？再调用一次 `outer()` 得到的闭包会和前一个共享这个变量吗？

   <details markdown="1"><summary>答案</summary>

   被 `inner` 用到的外层变量不存在帧的普通槽位里，而是存在一个 cell 对象里；`inner` 的 `__closure__` 引用着这个 cell，所以帧销毁后它还活着。不共享：每次调用 `outer()` 都新建一个 cell 和一个 `inner` 函数对象。

   </details>

4. 类体里写了 `names = ["a"]`，方法里直接写 `return names`，会得到什么？

   <details markdown="1"><summary>答案</summary>

   `NameError`。类体不是函数，它的名称不算外层函数作用域，方法里的 `names` 被归为全局名称，到模块字典和内置里找。要写 `self.names` 或 `类名.names`。

   </details>

[^q0]: 名称去哪里找是**编译期**定的：编译函数体时按"本函数里有没有对它的绑定"把每个名称归到局部、外层函数、全局或内置之一，运行时只按归好的位置取值（[第二章](#二legb-是编译期规则)）。内层函数用到的外层变量存放在 cell 对象里，内层函数通过 `__closure__` 引用它，所以外层函数返回、帧销毁之后变量仍然可用（[第三章](#三闭包就是函数对象--cell)）。两个常见现象都由此而来：函数内对名称赋值会让它在整个函数里变成局部变量（[第四章](#四nonlocal-与-unboundlocalerror)），多个闭包共享同一个 cell 导致延迟绑定（[第五章](#五延迟绑定cell-是共享的)）。
