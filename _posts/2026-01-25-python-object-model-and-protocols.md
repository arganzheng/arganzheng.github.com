---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（05）：对象如何工作——对象模型与协议"
subtitle: "How Objects Work — Object Model and Protocols"
tags: [Python]
catalog: true
date: 2026-01-25
updated: 2027-01-02
---

> **更新 @2026-12-31**：本文引用的是 PyTorch v2.14.0。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

前四篇讲的是代码怎么跑：源码编译成 code object，调用创建帧，名称在帧里按 LEGB 解析，`import` 找到并执行模块，异常沿帧链传播。本篇讲**对象怎么工作**——[《代码如何被执行》](/python-execution-model-code-objects-functions-and-frames.html)开头那七行里的三行：

- **`model(x)`**：走的是 `__call__`，中间可能插入 hooks
- **`for batch in loader`**：迭代协议
- **`self.linear = nn.Linear(4, 4)`**：`__setattr__` 拦截赋值，把子模块登记到 `_modules`

本篇只回答一个问题：

> **`Runner(model)`、`runner.model`、`runner(batch)` 这几行背后，对象是怎么被创建的、属性和方法是怎么被找到的、语法是怎么交给对象自己决定的？[^q0]**

答案分两层：类由 `type` 创建，`obj.attr` 是一个固定算法（描述符协议是它的可编程点）；`runner(batch)`、`for`、`[]` 这些语法查的是类型上的特殊方法。

## 一、总览

本篇按 `Runner(model)` → `runner.model` → `runner(batch)` 的先后组织。第二到四章是对象模型：第二章讲类和实例怎么被创建；第三章讲 `obj.attr` 的查找算法，方法绑定、`property` 依赖描述符协议，所以描述符放在这一章讲，而不是拖到对象协议之后；第四章展开查找第 ① 步所沿的 MRO，以及继承与组合怎么选。第五章是对象协议：`runner(batch)`、`for`、`[]` 不是属性访问，交给类型上的特殊方法。装饰器、生成器和上下文管理器都建立在这些机制之上，放在[《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html)。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：类与实例怎么创建、属性怎么查找、查找沿的 MRO 怎么排，最后是不走属性查找的语法
flowchart TB
    subgraph OM["对象模型（第二到四章）"]
        direction TB
        C2["<b>类与实例的创建（第二章）</b><br/>• class 语句执行类体，元类 type 造出类对象<br/>• Runner(model)：type.__call__ 先 __new__ 再 __init__"]
        C3["<b>属性查找（第三章）</b><br/>• 实例字典与类字典各存各的<br/>• object.__getattribute__ 的固定查找顺序<br/>• 描述符：方法绑定、classmethod、property<br/>• 查找失败后才调 __getattr__"]
        C4["<b>继承（第四章）</b><br/>• C3 线性化排出 MRO<br/>• super() 找实例 MRO 中的下一个类<br/>• Mixin 只放横向能力，业务依赖用组合"]
        C2 -->|"实例造好，接着读 runner.model"| C3
        C3 -->|"查找第 ① 步沿 MRO 走，多继承时怎么排"| C4
    end
    subgraph OP["对象协议（第五章）"]
        direction TB
        C5["<b>对象协议（第五章）</b><br/>• 调用、for、#91;#93;、真值、== 各对应一个特殊方法<br/>• 在类型上查找，跳过实例字典"]
    end
    C4 -->|"runner(batch)、for、#91;#93; 不走属性查找"| C5
    classDef om fill:#e3f2fd,stroke:#1565c0;
    classDef op fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3,C4 om;
    class C5 op;
```

**说明**：

- **类与实例的创建**：`class` 是运行时语句，执行类体后由元类 `type` 造出类对象；`Runner(model)` 调用类对象，`type.__call__` 先调 `__new__` 造出实例、再调 `__init__` 填充它（[第二章](#二类与实例的创建)）。
- **属性查找**：`obj.attr` 是一个固定算法：先查类型 MRO 上的数据描述符，再查实例字典，再查非数据描述符与普通类属性，失败后才调 `__getattr__`；方法、`property` 都是描述符在这个算法里的分支（[第三章](#三属性查找objattr-的算法与描述符)）。
- **继承**：查找第 ① 步沿 `__mro__` 走。多继承的顺序由 C3 线性化排出，`super()` 调的是实例 MRO 中当前类之后的下一个；横向能力用 Mixin，业务依赖用组合（[第四章](#四继承mro协作式-super-与-mixin)）。
- **对象协议**：调用、`for`、`[]`、真值、`==` 这些语法由解释器在类型上查特殊方法，跳过实例字典（[第五章](#五对象协议语法背后的特殊方法)）。

### 1. 例子：Runner 从定义到调用

例子是一个极简的推理组件 `runner.py`，用到了装饰器注册表、上下文管理器、`__call__` 与生成器。本篇用到的是其中的 `Runner` 类，全文见[《装饰器、生成器与上下文管理器》的最后一个例子](/python-decorators-generators-and-context-managers.html#五一个推理组件的完整运行时追踪)：

```python title='runner.py 里的 Runner 类：__init__、__call__ 与生成器'
@registered("runner")
class Runner:
    def __init__(self, model, inference=True):
        self.model = model
        self.inference = inference

    def __call__(self, batch):               # 可调用协议
        context = InferenceContext() if self.inference else nullcontext()
        with context:
            return self.model(batch)

    def stream(self, batch):                 # 生成器：流式输出
        yield from self.model.generate(batch)
```

[《模块与导入系统》](/python-modules-and-the-import-system.html)解释了它被 `import` 时发生了什么，[《异常处理与失败传播》](/python-exceptions-and-failure-propagation.html)解释了异常怎么传播；本篇解释对象这一侧：`Runner(model)` 创建实例、`runner.model` 读取属性、`runner(batch)` 触发 `__call__`。`with` 和 `runner.stream(batch)` 的生成器留给[《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html)。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Runner 从定义到调用：哪些发生在导入时，哪些发生在使用时
flowchart TB
    subgraph DEFINE["定义阶段：首次导入执行模块代码时"]
        BODY["<b>执行 class Runner 的类体</b><br/>def 创建函数对象，写进类命名空间"]
        CLS["<b>元类创建类对象</b><br/>默认由 type 处理方法与描述符"]
        REG["<b>应用 registered 装饰器</b><br/>登记类对象，再把结果绑定到 Runner"]
        BODY --> CLS --> REG
    end
    subgraph USE["使用阶段：每次创建或调用时"]
        OBJ["<b>Runner(model)</b><br/>__new__ 创建实例，__init__ 写入状态"]
        CALL["<b>runner(batch)</b><br/>类型上的 __call__ → with → model(batch)"]
        GEN["<b>runner.stream(batch)</b><br/>绑定方法，调用后只创建生成器"]
        NEXT["<b>next(g) / for</b><br/>恢复帧，运行到 yield，再次挂起"]
        OBJ --> CALL
        OBJ --> GEN --> NEXT
    end
    REG --> OBJ
```

图从**模块代码已经开始执行**的地方接[《模块与导入系统》](/python-modules-and-the-import-system.html)。源码和函数体的编译发生在此前；执行 `class`、应用装饰器、调用 `Runner(model)` 都不是重新编译。装饰器表达式 `registered("runner")` 在类体执行前求值，得到的装饰器在类对象创建后应用，[《装饰器、生成器与上下文管理器》的「装饰器」一章](/python-decorators-generators-and-context-managers.html#二装饰器用闭包和描述符改写调用路径)会把这两个时机分开。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 类与实例的创建 | `type` 创建类<br/>`type.__call__` 依次调 `__new__`、`__init__` |
| 三 | 属性查找：`obj.attr` 的算法与描述符 | 实例与类的 `__dict__`<br/>属性查找算法<br/>描述符<br/>方法绑定与三种内建描述符<br/>`__getattr__` |
| 四 | 继承：MRO、协作式 `super()` 与 Mixin | C3 合并怎样排出 MRO<br/>协作式 `super()`<br/>Mixin 与组合 |
| 五 | 对象协议：语法背后的特殊方法 | `__call__`<br/>迭代协议<br/>`__getitem__`<br/>真值<br/>`__eq__` / `__hash__` |
| 六 | 本文小结 |  |
| 七 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、类与实例的创建

模块被导入、顶层代码执行时，`class Runner:` 语句创建了一个类对象；接下来 `Runner(model)` 调用这个类对象，创建实例。

### 1. 类也是对象：`type` 创建类

`class` 是运行时语句。执行它时，解释器：

1. 新建一个命名空间字典，在其中执行类体（所以类体里的 `def` 创建的是普通函数对象，并被放进这个字典）；
2. 调用元类（默认是 `type`）：`type(name, bases, namespace)`，得到类对象；
3. 把名称绑定到类对象。

```python title='类也是对象：type(Runner)、__mro__ 与只读的 __dict__'
class Runner:
    def run(self, batch):
        return batch

print(type(Runner))                       # <class 'type'>
print(Runner.__mro__)                     # (<class 'Runner'>, <class 'object'>)
print(type(Runner.__dict__))              # <class 'mappingproxy'>   类属性字典的只读视图
print(type(Runner.__dict__["run"]))       # <class 'function'>       类里存的是普通函数
```

不涉及自定义元类等扩展时，可以手工完成第 2 步，得到具有相同方法的类：

```python title='手工调用 type(name, bases, namespace) 造出同样的类'
Runner = type("Runner", (object,), {"run": lambda self, batch: batch})
```

由这两段代码得到两个事实：

1. **类的 `__dict__` 里存的方法就是普通函数对象**（[第三章「方法绑定」一节](#4-方法绑定classmethodstaticmethodproperty描述符的四种形态)解释它如何变成"方法"）。
2. **类由 `type` 创建**，所以替换 `type` 为自定义元类就能干预类的创建——`nn.Module` 没有用元类，但许多 ORM、配置框架和 `abc.ABC` 用了。

元类的用法在[《动态机制（上）》的「类创建时的钩子」一章](/python-dynamic-mechanisms-reflection-and-class-creation.html#三类创建时的钩子)展开，这里只需知道它是 `class` 语句的第 2 步。

> [!NOTE] 与 Java 对照：类对象、函数对象与实例
> Java 的 `Runner.class` 得到 `Class<Runner>`，`new Runner(...)` 创建实例；Python 的 `Runner` 本身就是可调用的类对象，默认由 `type` 创建。两边都有类的运行时信息，但 Python 的类体是会执行的代码：里面的赋值、`def` 和装饰器会在执行类定义时产生对象，而不是每次创建实例时重做。`def` 产生的函数对象放在类的 `__dict__` 里，可以直接取出、替换；Java 类的方法也有字节码，但不是这种可直接取出、替换的函数对象。

### 2. 对象创建：`__new__`、`__init__` 与 `type.__call__`

`Runner(model)` 是对**类对象**的调用；这里的元类是默认的 `type`，因此由 `type.__call__` 组织创建过程。省略底层槽位调用与返回值校验后，可以概括为：

```python title='type.__call__ 的简化伪代码：__new__ 再 __init__'
def __call__(cls, *args, **kwargs):          # 说明创建顺序，不是底层实现
    obj = cls.__new__(cls, *args, **kwargs)  # 分配并返回实例
    if isinstance(obj, cls):               # __new__ 可返回 cls 的子类实例
        type(obj).__init__(obj, *args, **kwargs)  # 按返回对象的类型初始化；必须返回 None
    return obj
```

`__new__` 被特殊处理为静态方法，不需要显式写 `@staticmethod`，负责“造出对象”；`__init__` 负责“填充对象”。绝大多数类只写 `__init__`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：类调用与实例调用的两条不同路径
flowchart TB
    C["<b>Runner(model)</b><br/>调用类对象"] --> T["元类 type.__call__"]
    T --> N["<b>Runner.__new__</b><br/>分配并返回对象 obj"]
    N --> CHECK{"obj 是 Runner 的实例？"}
    CHECK -- "是" --> INIT["<b>调用 __init__</b><br/>• 按 obj 的实际类型调用<br/>• 初始化后返回 obj"]
    CHECK -- "否" --> RET["<b>直接返回 obj</b><br/>不调用 __init__"]
    O["<b>runner(batch)</b><br/>调用已有实例"] --> CALL["<b>类型上的 Runner.__call__</b><br/>执行业务逻辑，不是创建 Runner"]
```

两条路径里都有 `__call__`，但接收者不同：前者由元类负责造实例，后者由实例的类型负责执行模型调用。

![实例、类、元类各有自己的字典](/img/in-post/python-object-model-and-protocols-three-dicts.svg)

**说明**：

- 实例、类、元类是三个对象，各有自己的 `__dict__`。实例字典里只有 `__init__` 写进去的状态，方法都在类字典里。
- 调用一个对象，用的是**它的类型**里的 `__call__`：`runner(batch)` 用 `Runner` 的，`Runner(model)` 用 `type` 的。
- `type` 的类型还是 `type` 自己，不用再往右画。

必须写 `__new__` 的典型情况，是继承 `int`、`str`、`tuple` 这类不可变类型。下面的 `Positive` 要把传入的数取绝对值：

```python title='继承 int：在 __new__ 里改值有效，在 __init__ 里无效'
class Positive(int):
    def __new__(cls, value):
        return super().__new__(cls, abs(value))   # 造对象之前改值

print(Positive(-3))         # 3

class NotPositive(int):
    def __init__(self, value):
        self = abs(value)                         # 只是让局部变量 self 指向另一个数

print(NotPositive(-3))      # -3
```

`__init__` 拿到 `self` 时，值为 -3 的整数已经造好，而整数不能修改，所以第二种写法不起作用。

另外两种用到 `__new__` 的情况都是「不一定造新对象」：单例和实例缓存返回已有的对象；工厂类根据参数返回别的类的对象，这时返回值不是 `cls` 的实例，`__init__` 不会被调用。

> [!NOTE] 与 Java 对照：分配与初始化
> Java 的 `new Runner(...)` 把分配对象和执行构造器连在一起；Python 在协议上分成 `__new__` 返回对象、`__init__` 初始化对象。因此 `__init__` 不是分配内存的构造步骤，不能用 `return another_object` 换掉实例；这类替换发生在 `__new__` 或工厂函数里。

## 三、属性查找：`obj.attr` 的算法与描述符

实例创建以后，`runner.model`、`runner.stream` 读取属性。这一章回答的核心问题只有一个：**`obj.attr` 到底做了什么**。方法绑定、`property`、`classmethod`、`__getattr__`、`nn.Module` 把子模块藏在 `_modules` 里却能用 `self.linear` 访问——全部是这一个算法的不同分支。

### 1. 实例属性与类属性

实例有自己的 `__dict__`，类有类的 `__dict__`：

```python title='实例 __dict__ 与类 __dict__ 各是各的'
class Demo:
    value = 10

obj = Demo()
print(obj.__dict__)                     # {}            实例字典是空的，value 在类上
obj.value = 20
print(obj.__dict__)                     # {'value': 20}
print(Demo.__dict__["value"], Demo.value, obj.value)   # 10 10 20
```

这里的 `value` 是普通类属性，所以赋值 `obj.value = 20` 写的是实例字典，类属性不受影响；遇到 `property` 等数据描述符或自定义 `__setattr__` 时，写入会被接管。这个例子里的引用关系是：

```mermaid
%% 图：普通同名属性分别存放在实例字典和类字典
flowchart TB
    O["<b>obj 实例</b>"] -- "__dict__" --> I["<b>实例字典</b><br/>value → 20"]
    O -- "type(obj)" --> C["<b>Demo 类对象</b>"]
    C -- "__dict__ 只读视图" --> D["<b>类属性映射</b><br/>value → 10"]
    R["<b>读取 obj.value</b><br/>普通类属性没有优先权"] -- "先命中实例字典" --> I
    R -. "实例里没有 value 时才取" .-> D
```

如果类属性是一个可变对象，又没有给实例赋值，所有实例用的就是同一个：

```python title='可变的类属性被所有实例共享'
class Bad:
    items = []

a, b = Bad(), Bad()
a.items.append(1)           # 没有赋值，读到类字典里的列表，再修改它
print(b.items)              # [1]
```

每个实例要有自己的列表，就在 `__init__` 里写 `self.items = []`。

> [!NOTE] 与 Java 对照：类属性不等于 static 字段
> Java 用 `static` 区分类字段与实例字段；Python 按数据描述符、实例字典、其余类属性的优先级读取。`Demo.value` 改类属性，`obj.value = 20` 在这个例子里却会新建同名实例属性，并不修改 `Demo.value`。可变的类属性又会被实例共享，不能仅凭写法 `obj.value` 判断数据属于谁。

### 2. 属性查找算法：`object.__getattribute__`

#### 2.1 MRO 决定先查哪个类

**MRO（Method Resolution Order，方法解析顺序）就是查找类属性时依次检查哪些类**，不只用于找方法。单继承时很好理解：

```python title='先看单继承的 MRO：当前类、父类、object'
class Base:
    value = 10

class Child(Base):
    pass

print([cls.__name__ for cls in Child.__mro__])  # ['Child', 'Base', 'object']
print(Child().value)                           # 10：Child 没有，再找 Base
```

这里先按 `Child → Base → object` 的顺序逐个查类的 `__dict__` 就够了；多继承时如何排出这个顺序，以及 `super()` 怎么沿它继续找，放在[第四章](#四继承mro协作式-super-与-mixin)展开。**MRO 决定类之间的先后，下面的算法决定类属性和实例属性谁优先。**

#### 2.2 六步查找

`obj.attr` 默认调用 `type(obj).__getattribute__(obj, "attr")`。对普通对象，它按下面六步执行。**描述符**是指类上那些定义了 `__get__` 等方法、能自己决定读写结果的对象，例如 `property`；[下一节](#3-描述符协议属性查找的可编程点)再讲怎么写：

```python title='object.__getattribute__ 的等价伪代码：六步查找顺序'
MISSING = object()                              # 与合法的类属性值 None 区分

def __getattribute__(obj, name):                 # 默认查找算法的简化伪代码
    cls = type(obj)
    cls_attr = lookup_in_mro(cls, name, MISSING) # ① 沿 MRO 查各类的 __dict__，没有就是 MISSING
    descr_get = getattr(type(cls_attr), "__get__", None)

    if descr_get is not None and is_data_descriptor(cls_attr):   # ② 有读取方法的数据描述符优先
        return descr_get(cls_attr, obj, cls)

    instance_dict = get_instance_dict(obj)      # ③ 不经过 obj.__getattribute__；无字典时视为空
    if name in instance_dict:
        return instance_dict[name]

    if cls_attr is not MISSING:
        if descr_get is not None:              # ④ 非数据描述符：函数、classmethod、staticmethod
            return descr_get(cls_attr, obj, cls)
        return cls_attr                          # ⑤ 普通类属性

    raise AttributeError(name)                   # ⑥ 都没有；类定义了 __getattr__ 就接着调它
```

① 只是先在类上找一遍，真正决定结果的是后面几次判断：

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 18, "wrappingWidth": 260}}}%%
%% 图：obj.attr 的属性查找判断流程
flowchart TB
    S["obj.attr"] --> M["<b>① 查类</b><br/>• 沿 type(obj).__mro__ 查 __dict__<br/>• 得到 cls_attr（可能没有）"]
    M --> D{"有 __get__，且是数据描述符？<br/>类型上有 __set__ 或 __delete__"}
    D -- "是" --> R2["<b>② 数据描述符</b><br/>• 返回 __get__(obj, cls)<br/>• 例：property"]
    D -- "否" --> I{"name 在 obj.__dict__ 里？"}
    I -- "是" --> R3["<b>③ 实例字典</b><br/>返回里面的值"]
    I -- "否" --> F{"类上找到了 cls_attr？"}
    F -- "否" --> E["⑥ AttributeError"]
    F -- "是" --> G{"cls_attr 有 __get__？"}
    G -- "是" --> R4["<b>④ 非数据描述符</b><br/>• 返回 __get__(obj, cls)<br/>• 例：函数 → 绑定方法"]
    G -- "否" --> R5["<b>⑤ 普通类属性</b><br/>返回它本身"]
    E --> GA{"类定义了 __getattr__？"}
    GA -- "是" --> R6["调用 __getattr__(obj, name)"]
    GA -- "否" --> R7["AttributeError 抛给调用方"]
```

#### 2.3 三个同名属性，各取到哪一个

类上放三种属性，再直接往实例字典里塞进同名的值，看哪一个生效：

```python title='一个实验比较 property、函数和普通类属性的查找优先级'
class LookupDemo:
    count = 10

    @property
    def value(self):
        return "from property"

    def run(self):
        return "from class method"

obj = LookupDemo()
obj.__dict__.update(
    value="from instance dict",
    run=lambda: "from instance function",
    count=20,
)
print(obj.value)             # from property：② 数据描述符先于 ③ 实例字典
print(obj.run())             # from instance function：③ 实例字典先于 ④ 非数据描述符
print(obj.count)             # 20：③ 实例字典先于 ⑤ 普通类属性
print(LookupDemo.count)      # 10：类属性没有改变

del obj.__dict__["run"]
del obj.__dict__["count"]
print(obj.run())             # from class method：实例没有，才绑定类上的函数
print(obj.count)             # 10：实例没有，才返回普通类属性
```

![LookupDemo 的三个同名属性各取到哪一份](/img/in-post/python-object-model-and-protocols-lookup-cells.svg)

**说明**：

- `value`：`property` 即使没有写 setter，它的类型上仍有 `__set__`，所以是数据描述符，在第 ② 步就返回，实例字典里的值读不到。
- `run`：函数只有 `__get__`，是非数据描述符。实例字典里有同名的值，第 ③ 步先返回它。
- `count`：整数不是描述符，同样是第 ③ 步先返回实例里的 20。
- 删掉实例里的值以后，`run` 走到第 ④ 步，得到绑定方法；`count` 走到第 ⑤ 步，得到类上的 10。

#### 2.4 为什么这样排

`property` 要**控制读写**，不能被实例字典绕过，所以放在最前。方法只提供**默认行为**，允许单个对象换成自己的版本（给一个对象临时替换方法就靠这一点），所以放在实例字典之后。

### 3. 描述符协议：属性查找的可编程点

算法里的 ②（数据描述符）和 ④（非数据描述符）都在调用一个东西的 `__get__`。凡是定义了 `__get__`、`__set__` 或 `__delete__` 之一的对象，放在**类属性**位置上，就是描述符：

- 只有 `__get__`：**非数据描述符**，可被实例字典覆盖；
- 有 `__set__` 或 `__delete__`：**数据描述符**，优先于实例字典。

一个做类型校验的描述符：

```python title='一个做类型校验的描述符 Typed：__set_name__、__get__、__set__'
class Typed:
    def __init__(self, expected_type):
        self.expected_type = expected_type

    def __set_name__(self, owner, name):      # 类创建时被调用，拿到自己在类里的名字
        self.name = name

    def __get__(self, obj, objtype=None):
        if obj is None:                       # 通过类访问（Config.batch_size）时 obj 为 None
            return self
        return obj.__dict__.get(self.name)

    def __set__(self, obj, value):
        if not isinstance(value, self.expected_type):
            want, got = self.expected_type.__name__, type(value).__name__
            raise TypeError(f"{self.name} expects {want}, got {got}")
        obj.__dict__[self.name] = value

class Config:
    batch_size = Typed(int)                   # 定义 Config 时，__set_name__ 收到 "batch_size"
    device = Typed(str)

    def __init__(self, batch_size, device):
        self.batch_size = batch_size          # 触发 Typed.__set__
        self.device = device

config = Config(32, "cuda")
config.batch_size = "big"                    # TypeError: batch_size expects int, got str
```

描述符必须放在类上才生效：算法第 ① 步只查类，实例字典里的对象即便有 `__get__` 也不会被调用。`__set_name__` 在 `class` 语句的哪一步被调用，见[《动态机制（上）》的「一条 class 语句的执行顺序」一节](/python-dynamic-mechanisms-reflection-and-class-creation.html#2-一条-class-语句的执行顺序)。

`__slots__` 是描述符的一个内建应用：`class S: __slots__ = ("a",)` 会让 `type` 为每个槽位在类上创建一个 `member_descriptor`（数据描述符），直接读写实例的固定内存偏移。若基类没有提供实例字典，且槽位里没有 `"__dict__"`，这种实例就没有 `__dict__`；子类不声明 `__slots__` 时又会获得字典。[《内存管理与优化》](/python-memory-management-and-optimization.html)讨论内存时会回到它。

> [!NOTE] 与 Java 对照：描述符接管的是访问语法
> Java 的字段访问和 getter/setter 调用是两种写法；Python 的描述符能让 `config.batch_size`、`config.batch_size = 32` 分别执行 `__get__`、`__set__`。类上保存的是管理访问的 `Typed` 对象，本例中的整数值仍在各个实例字典里，不是所有实例共用一个值。

### 4. 方法绑定、`classmethod`、`staticmethod`、`property`：描述符的四种形态

#### 4.1 函数怎样变成方法

**函数对象实现了 `__get__`**，所以它是非数据描述符：

```python title='函数是非数据描述符：通过类访问得函数，通过实例访问得绑定方法'
class Runner3:
    def run(self, batch):
        return batch

r3 = Runner3()
# 通过类访问，__get__(None, cls) 返回函数本身
print(Runner3.run)          # <function Runner3.run at 0x...>
# 通过实例访问，__get__(r3, cls) 返回绑定方法
print(r3.run)               # <bound method Runner3.run of <Runner3 ...>>
print(r3.run.__self__ is r3, r3.run.__func__ is Runner3.run)          # True True
# 手工调用 __get__，得到同样的绑定方法
print(Runner3.__dict__["run"].__get__(r3, Runner3))
```

绑定方法是一个小对象，持有实例（`__self__`）和原函数（`__func__`），调用时把 `__self__` 塞到第一个参数位置。`self` 不是关键字，只是这个协议约定的第一个参数。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一函数通过两个实例读取时，绑定方法分别持有谁
flowchart TB
    F["<b>类字典中的 run 函数</b><br/>Runner3.__dict__#91;'run'#93;，只有一份"]
    A["<b>a = Runner3()</b><br/>读取 a.run，触发函数的 __get__"]
    B["<b>b = Runner3()</b><br/>读取 b.run，触发函数的 __get__"]
    MA["<b>绑定方法 a.run</b><br/>__self__ → a，__func__ → run"]
    MB["<b>绑定方法 b.run</b><br/>__self__ → b，__func__ → run"]
    A --> MA
    B --> MB
    MA -- "__func__" --> F
    MB -- "__func__" --> F
```

不是把函数复制进每个实例，而是在读取属性时临时配上接收者：`a.run(batch)` 相当于调用 `Runner3.run(a, batch)`；`b.run(batch)` 则传入 `b`。这也解释了为什么直接把函数写进**实例字典**不会自动绑定：它不经过类上描述符的分支。

> [!NOTE] 与 Java 对照：实例方法与绑定方法
> 两边的实例方法调用都会携带接收者；Python 把它显式写成第一个参数 `self`，并把“函数 + 接收者”暴露成可读取的绑定方法对象。Java 的 `obj::method` 也能记住接收者，但它是在函数式接口的目标类型下创建的方法引用，不是每次读取 `obj.method` 的结果。

#### 4.2 三个内建描述符各返回什么

`classmethod`、`staticmethod`、`property` 是三个内建的描述符类型，区别只在 `__get__` 返回什么，以及是否有 `__set__`：

```python title='classmethod、staticmethod、property 三个内建描述符的 __get__ 返回值'
class K:
    @classmethod
    def c(cls): return cls
    @staticmethod
    def s(): return "s"
    @property
    def p(self): return "p"

print(type(K.__dict__["c"]), type(K.__dict__["s"]), type(K.__dict__["p"]))
# <class 'classmethod'> <class 'staticmethod'> <class 'property'>
print([hasattr(t, "__set__") for t in (classmethod, staticmethod, property)])
# [False, False, True]
```

| 类属性上的对象 | `__get__(obj, cls)` 返回 | 数据描述符？ | 效果 |
| :--- | :--- | :--- | :--- |
| 函数 | `obj` 为 `None` 时返回函数；否则返回绑定 `obj` 的方法 | 否 | 实例方法 |
| `classmethod` | 无论通过类还是实例访问，都绑定到访问所用的类 | 否 | 第一个参数是类 |
| `staticmethod` | 原函数本身，不绑定任何东西 | 否 | 普通函数挂在类命名空间 |
| `property` | 实例访问返回 `fget(obj)`；类访问返回 property 本身 | **是**（有 `__set__`，未提供 setter 时抛 `AttributeError`） | 计算属性，且不可被实例字典覆盖 |

Table: 函数、`classmethod`、`staticmethod`、`property` 的 `__get__` 行为

`staticmethod` 只表示「逻辑上属于这个类」，既不需要实例也不需要类；很多时候直接写成模块级函数更简单。

#### 4.3 classmethod 当替代构造函数

从配置字典创建对象时，对象还不存在，所以不能写成实例方法；写死 `Runner(...)` 又会让子类拿到父类的实例。`classmethod` 的第一个参数是**实际被调用的那个类**，正好解决：

```python title='classmethod 作替代构造函数：cls 是实际被调用的那个类'
class Runner:
    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = device

    @classmethod
    def from_config(cls, config):
        return cls(model=config["model"], device=config.get("device", "cpu"))

class GPURunner(Runner): ...

cfg = {"model": "demo", "device": "cuda"}
print(type(GPURunner.from_config(cfg)).__name__)  # GPURunner
```

通过 `GPURunner` 调用，`cls` 就是 `GPURunner`，`cls(...)` 造出的是子类实例。

> [!NOTE] 与 Java 对照：classmethod 与静态工厂
> Java 的 `GPURunner.fromConfig(cfg)` 若继承的是 `Runner` 的静态工厂，方法体里的 `new Runner(...)` 不会自动变成 `new GPURunner(...)`。Python 的 `GPURunner.from_config(cfg)` 则自动把 `GPURunner` 绑定给 `cls`，所以 `cls(...)` 创建子类实例。Java 要实现类似工厂，可以显式传构造器 `GPURunner::new`；区别在于由调用方传入，而不是由属性查找注入。

#### 4.4 property 适合什么、不适合什么

`property` 适合「看起来像字段、实际需要计算或校验」的属性。不适合隐藏昂贵的操作：调用方看到 `runner.device`，不会想到它要去查询硬件。

### 5. `__getattr__` 与 `__getattribute__`：查找失败后的钩子

#### 5.1 `__getattr__` 只在查找失败后调用

§2 的六步都没有找到，`__getattribute__` 抛出 `AttributeError`。这时如果类定义了 `__getattr__`，解释器再调用它：

```python title='__getattr__ 只在查找失败后被调用'
class Cfg:
    def __init__(self):
        self.a = 1

    def __getattr__(self, name):
        print("  __getattr__ called for", name)
        return None

c = Cfg()
print(c.a)      # 1                                —— 正常查找命中，__getattr__ 不参与
print(c.b)      # __getattr__ called for b / None  —— 只在失败后调用
```

> [!NOTE] 重写 getattribute 要小心递归
> `__getattribute__` 拦截**所有**属性访问，包括 `self.__dict__`。重写它时必须用 `object.__getattribute__(self, name)` 去取真实值，否则会无限递归。业务代码几乎不需要它。

#### 5.2 property 里的 AttributeError 会被它掩盖

类里同时有 `property` 和 `__getattr__` 时，`property` 内部的错误可能不会报出来：

```python title='__getattr__ 掩盖 property 内部的 AttributeError'
class P:
    @property
    def v(self):
        raise AttributeError("bug inside property")   # 比如 property 里访问了一个拼错的字段

    def __getattr__(self, name):
        return f"fallback({name})"

print(P().v)    # fallback(v)
```

`property` 的 getter 抛出 `AttributeError`，`__getattribute__` 把它当作"没找到 `v`"，转而调用 `__getattr__("v")`——真正的 bug 被吞掉，换成一个看似合理的返回值。有 `__getattr__` 的类里，`property` 中的异常应转换成其他类型再抛出。

#### 5.3 nn.Module 怎样把子模块存进 `_modules`

`torch.nn.Module` 把参数、缓冲区和子模块分别存在 `_parameters`、`_buffers`、`_modules` 三个字典里，**不放在实例 `__dict__`**。这依靠两个钩子配合（PyTorch v2.14.0，`torch/nn/modules/module.py`）：

```python title='torch.nn.Module 的 __setattr__ 骨架：参数与子模块分开存放'
# Module.__setattr__ 的骨架
def __setattr__(self, name, value):
    if isinstance(value, Parameter):
        remove_from(self.__dict__, self._buffers, self._modules, ...)   # 保证同名只存在于一处
        self.register_parameter(name, value)
    elif isinstance(value, Module):
        remove_from(self.__dict__, self._parameters, self._buffers, ...)
        self._modules[name] = value
    else:
        super().__setattr__(name, value)                     # 普通属性才进 __dict__

# Module.__getattr__ 的骨架
def __getattr__(self, name):
    if name in self.__dict__["_parameters"]: return self.__dict__["_parameters"][name]
    if name in self.__dict__["_buffers"]:    return self.__dict__["_buffers"][name]
    if name in self.__dict__["_modules"]:    return self.__dict__["_modules"][name]
    raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
```

于是 `self.linear = nn.Linear(4, 4)` 被 `__setattr__` 截获，写进 `_modules`；之后 `self.linear` 走 §2 的算法在类和实例字典都找不到，落到 `__getattr__`，从 `_modules` 取回。这就是 `parameters()`、`state_dict()`、`.to(device)` 能够递归遍历所有子模块的原因——它们只需遍历三个字典，而不需要扫描 `__dict__` 猜哪些属性是模块。代价是每次访问子模块都多走一次失败查找，再加一次 Python 函数调用。

注意，`linear` 不直接在实例字典里，不等于三个注册字典也不在：`self.__dict__["_modules"]` 持有的就是子模块注册表。

```mermaid
%% 图：nn.Module 子模块属性的写入、存储与读取路径
flowchart TB
    W["<b>self.linear = nn.Linear(4, 4)</b>"] --> SET["__setattr__ 识别 Module"]
    SET -- "登记 linear" --> STORE["<b>self.__dict__['_modules']</b><br/>linear → Linear 子模块"]
    R["<b>读取 self.linear</b>"] --> LOOK["<b>默认属性查找</b><br/>类和实例字典没有 linear"]
    LOOK -- "AttributeError 后兜底" --> GET["__getattr__('linear')"]
    GET -- "查注册表" --> STORE
    STORE --> RESULT["返回同一个 Linear 子模块"]
```

再加上一个参数、一个缓冲区和一个普通属性，看它们各存在哪里：

```python title='四种属性各登记到哪个字典'
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.name = "demo"                            # 普通属性
        self.scale = nn.Parameter(torch.ones(1))      # 参数
        self.register_buffer("step", torch.zeros(1))  # 缓冲区
        self.linear = nn.Linear(4, 4)                 # 子模块

net = Net()
print(list(net.state_dict()))   # ['scale', 'step', 'linear.weight', 'linear.bias']
```

![net 的参数、缓冲区和子模块各存在哪个字典](/img/in-post/python-object-model-and-protocols-module-dicts.svg)

**说明**：

- 三个注册字典是 `net.__dict__` 里的三个键，`scale`、`step`、`linear` 各在其中一个里面；普通属性 `name` 直接在 `net.__dict__` 里（图里省略了存放 hook 的几个字典）。
- `linear` 也是 `nn.Module`，有自己的三个字典，所以模块连成一棵树。
- `state_dict()` 先取自己的参数和缓冲区，再进入 `_modules` 里的每个子模块，把键名接在前面，得到 `linear.weight`。普通属性 `name` 不在里面，不会存进 checkpoint。

这三个字典是 `Module.__init__` 创建的。忘写 `super().__init__()` 就给子模块赋值，`__setattr__` 找不到可以登记的地方，会报错：

```python title='忘写 super().__init__()，赋值子模块就报错'
class Net(nn.Module):
    def __init__(self):
        self.linear = nn.Linear(4, 4)
# AttributeError: cannot assign module before Module.__init__() call
```

> [!NOTE] 模块也有同样的钩子
> 在模块顶层定义 `__getattr__(name)`（PEP 562），访问不存在的模块属性时会被调用。`torch/__init__.py` 用它做两件事：
>
> - 处理废弃的名字：先发出警告，再调用替代函数，返回它的结果。例如读 `torch.has_cuda`，得到的是 `torch.backends.cuda.is_built()` 的值。
> - 惰性导入少数子模块：第一次访问时才 `importlib.import_module`。

## 四、继承：MRO、协作式 `super()` 与 Mixin

### 1. MRO 与协作式 `super()`

[第三章的属性查找算法](#2-属性查找算法object__getattribute__)第 ① 步沿 `cls.__mro__` 查找。单继承时它就是从子类到 `object` 的链；多继承时要先排出一个顺序。

#### 1.1 多继承时找到第一个就停

```python title='多继承的 MRO：C(A, B) 找到 A.run 就停'
class A:
    def run(self): return ["A"]
class B:
    def run(self): return ["B"]
class C(A, B): pass

print([k.__name__ for k in C.__mro__], C().run())    # ['C', 'A', 'B', 'object'] ['A']
```

MRO 里 `A` 排在 `B` 前面。`C().run()` 找到 `A.run` 就停，**不会**自动接着调 `B.run`。

#### 1.2 MRO 怎么算出来：C3 合并

排这个顺序的算法叫 **C3 线性化**，保证子类先于父类，多个父类之间保持声明的先后。以 `class Run(Logging, Metrics, Base)` 为例，三个基类都直接继承 `object`。先把每个基类自己的 MRO 和声明的基类元组排成几个列表，结果里先放 `Run` 自己，然后反复用同一条规则挑下一个类：

- 按顺序看每个列表的头（还没并入结果的第一个类）。它不出现在任何列表的尾部（头以外的部分），就选中：追加到结果，所有以它为头的列表都去掉它，再从第一个列表重新看。
- 它出现在某个列表的尾部，说明那个列表要求别的类排在它前面，跳过，看下一个列表的头。
- 列表全部用完就得到 MRO；一轮下来每个头都被跳过、列表却还没空，就排不出来。

{% include anim.html name="python-object-model-and-protocols-c3-merge-steps" title="C3 合并的逐步演示：Run(Logging, Metrics, Base) 依次选出 Logging、Metrics、Base、object，X(A, C) 一轮全被跳过" %}

`object` 在每个基类 MRO 的尾部，所以总是最后才被选中。

声明顺序不一致时，C3 会直接拒绝：`class X(A, C)` 里，`C` 的 MRO 已经要求 `A` 在 `C` 之后，声明却把 `A` 放在 `C` 前面。报错消息中间带一个换行，打印出来是两行：

```text title="class X(A, C) 报错的最后两行（Python 3.12）"
TypeError: Cannot create a consistent method resolution
order (MRO) for bases A, C
```

#### 1.3 super() 调的是 MRO 里的下一个

想让链上的每一层都执行，每一层必须自己调 `super()`：

```python title='协作式 super()：链上每一层都自己调 super().run()'
class Base:
    def run(self): return ["base"]
class Logging:
    def run(self):
        result = super().run(); result.append("logging"); return result
class Metrics:
    def run(self):
        result = super().run(); result.append("metrics"); return result
class Run(Logging, Metrics, Base): pass

print([k.__name__ for k in Run.__mro__])   # ['Run', 'Logging', 'Metrics', 'Base', 'object']
print(Run().run())                         # ['base', 'metrics', 'logging']
```

调用沿 MRO 往下走到 `Base`，返回值再沿原路往回传，每一层在**拿到下一层的结果之后**才 `append`，所以最先追加的是离 `Base` 最近的 `Metrics`：

```mermaid
%% 图：协作式 super() 的调用链：沿 MRO 向下调用，结果向上返回
flowchart TB
    U["调用方：Run().run()"] -- "Run 没有 run，按 MRO 找到" --> L["<b>Logging.run</b><br/>super().run()：MRO 里 Logging 之后是 Metrics"]
    L -- "调用" --> M["<b>Metrics.run</b><br/>super().run()：MRO 里 Metrics 之后是 Base"]
    M -- "调用" --> B["<b>Base.run</b><br/>返回 #91;'base'#93;"]
    B -. "返回 #91;'base'#93;" .-> M2["Metrics.run 追加 'metrics'"]
    M2 -. "返回 #91;'base', 'metrics'#93;" .-> L2["Logging.run 追加 'logging'"]
    L2 -. "返回 #91;'base', 'metrics', 'logging'#93;" .-> U2["调用方拿到结果"]
```

`Logging.run` 里的 `super().run()` 调到的是 `Metrics.run`，不是 `Base.run`——`super()` 的含义是"**在实例的 MRO 中，当前类之后的下一个**"，它取决于实例的类型，而不是写代码时看到的父类。`Logging` 类的作者并不知道 `Metrics` 的存在，链条却能接上，这就是协作式多继承。

> [!NOTE] 不带参数的 super 怎么知道当前类是谁
> 编译器在用到 `super()` 的方法里加了一个名为 `__class__` 的闭包变量，指向定义这个方法的类。读 `Logging.run.__code__.co_freevars` 可以看到 `('__class__',)`。闭包变量怎样保存，见[《作用域与闭包》](/python-scopes-and-closures.html)。

#### 1.4 漏掉一个 super()，后面的层都不执行

还是上面的 `Run`，只把 `Metrics.run` 里的 `super().run()` 去掉：

```python title='Metrics 不调 super()，Base.run 就没有执行'
class Metrics:
    def run(self):
        return ["metrics"]
class Run(Logging, Metrics, Base): pass

print(Run().run())                         # ['metrics', 'logging']
```

结果里少了 `'base'`，而且没有报错。所以协作式多继承有三条约定：

- 每一层都调 `super()`，包括 `__init__`；
- 同名方法的参数要兼容，通常用 `*args, **kwargs` 往下传；
- 不假设 `super()` 指向某个具体的类。

> [!NOTE] 与 Java 对照：super 不是固定的父类名称
> Java 单继承加接口；`super.method()` 从当前类的直接父类一侧查找，不会沿多个类组成的协作链继续分派。两个无继承关系接口的同名 default 方法冲突时，需要实现类显式选择。Python 的 `super()` 则按实际实例的 MRO，从当前类之后继续查找：上面的 `Logging` 没有继承 `Metrics`，却能经由 `super().run()` 调到它。

### 2. Mixin 与组合

Mixin 是协作式多继承的一种受限用法：一个只提供横向能力（日志、指标、序列化）、不代表完整实体、不持有业务依赖的类，被放在基类列表前部：

```python title='LoggingMixin 放在基类列表前部'
class LoggingMixin:
    def log(self, message):
        print(f"[LOG] {message}")

class BaseRunner:
    def __init__(self, model):
        self.model = model

class Runner(LoggingMixin, BaseRunner):
    def run(self, batch):
        self.log("start")
        return self.model(batch)

print(Runner(lambda x: x * 2).run(3))
# [LOG] start
# 6
```

`LoggingMixin` 没有写 `__init__`，创建时沿 MRO 找到 `BaseRunner.__init__`，一切正常。如果 Mixin 需要自己的状态，就必须把初始化传下去。下面这个计时用的 Mixin 漏了这一步：

```python title='Mixin 的 __init__ 不调 super()，nn.Module 就没有初始化'
class TimingMixin:
    def __init__(self):
        self.records = []                   # 漏了 super().__init__()

class Net(TimingMixin, nn.Module):
    def __init__(self):
        super().__init__()                  # MRO 里下一个是 TimingMixin，到它就停了
        self.linear = nn.Linear(4, 4)

Net()   # AttributeError: cannot assign module before Module.__init__() call
```

`Net` 明明写了 `super().__init__()`，仍然报[第三章第 5 节](#5-__getattr__-与-__getattribute__查找失败后的钩子)的那个错：链条在 `TimingMixin` 断开，`Module.__init__` 没有执行。在 `TimingMixin.__init__` 第一行加上 `super().__init__()` 就好了。

所以写 Mixin 要守住几条：职责单一；写明要求宿主类提供什么；写了 `__init__` 就要调 `super().__init__()`。

`model`、`scheduler`、`tokenizer` 这类**业务依赖**，应该用组合——持有而不是继承：

```python title='业务依赖用组合：InferenceRunner 持有 model、scheduler、tokenizer'
class InferenceRunner:
    def __init__(self, model, scheduler, tokenizer):
        self.model = model
        self.scheduler = scheduler
        self.tokenizer = tokenizer
```

组合的依赖是显式的（构造参数），可以注入替身，不依赖 MRO 和 `super()` 协议。

| 关系 | 方式 |
| :--- | :--- |
| 稳定的"是一种"关系、遵守框架协议（如 `nn.Module`） | 继承 |
| 复用独立的横向能力 | Mixin，谨慎 |
| 给单个函数加日志、重试、tracing | 装饰器（[《装饰器、生成器与上下文管理器》的「装饰器」一章](/python-decorators-generators-and-context-managers.html#二装饰器用闭包和描述符改写调用路径)） |
| 管理业务依赖 | 组合 |

Table: 继承与组合的选择规则

## 五、对象协议：语法背后的特殊方法

[第三章](#三属性查找objattr-的算法与描述符)解释了 `obj.attr`。但 `runner(batch)`、`for x in loader`、`batch[0]`、`if tensor:`、`with ctx:` 这些**不是**属性访问的语法，Python 也是交给对象自己决定的——通过一组以双下划线命名的特殊方法。这一章讨论其中最常见的几个；`with` 和 `yield` 留给[《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html)。

### 1. 语法到特殊方法的映射，且在类型上查找

| 表达式 | 特殊方法 |
| :--- | :--- |
| `x(...)` | `__call__` |
| `for item in x` | `__iter__`，然后对迭代器反复 `__next__` |
| `x[key]`、`x[key] = v`、`del x[key]` | `__getitem__`、`__setitem__`、`__delitem__` |
| `len(x)` | `__len__` |
| `if x`、`bool(x)` | `__bool__`，缺失时退化为 `__len__` |
| `x == y`、`hash(x)` | `__eq__`、`__hash__` |
| `x + y` | `__add__`，失败时尝试 `y.__radd__` |
| `with x:` | `__enter__`、`__exit__` |
| `obj.attr` | `__getattribute__`、`__getattr__`（第三章） |

Table: 语法到特殊方法的映射

与第三章的属性查找不同，**特殊方法由解释器直接在类型上查找，跳过实例字典**。

```python title='特殊方法在类型上查找：实例上的 __call__ 被跳过'
class C:
    def __call__(self):
        return "type-level"

c = C()
c.__call__ = lambda: "instance-level"
print(c())              # type-level        —— 解释器查的是 type(c).__call__
print(c.__call__())     # instance-level    —— 普通属性访问才看实例字典
```

这是性能考虑的结果：`a + b` 如果每次都走完整的属性查找算法太慢，CPython 在类型对象上为每个特殊方法维护了一个槽位（slot），运算时直接取槽位。后果是"给单个对象打补丁换掉 `__call__`"不起作用——必须换类，或者在类的 `__call__` 里做转发。

### 2. 可调用对象：`__call__`

实现 `__call__` 的实例可以像函数一样被调用。总览里 `Runner` 类的 `__call__` 就是这样让 `runner(batch)` 成立的。相比函数，可调用对象能同时携带配置、缓存、依赖和生命周期状态，因此模型、推理器、预处理器、Hook、Loss 大多是可调用对象。

`nn.Module` 是最典型的例子。`model(x)` 不直接调 `forward`，而是 `Module.__call__`——在 PyTorch v2.14.0 中它被赋值为 `_wrapped_call_impl`（`torch/nn/modules/module.py`）：先检查有没有 `torch.compile` 生成的编译版本，再进入 `_call_impl`；`_call_impl` 在没有任何 hook 注册时直接调用 `forward`，否则依次执行 forward pre-hooks、`forward`、forward hooks，并处理 backward hooks 的挂载。所以直接调 `model.forward(x)` 会绕过全部 hook——这就是文档要求"调用模块而不是 forward"的机制原因。

> [!NOTE] 与 Java 对照：可调用对象
> Java 可以用函数式接口实例表达行为，但仍通过 `.apply()`、`.call()` 等方法调用，没有让任意实例支持 `model(x)` 的运算符协议。在调用前后加 hook 也不一定要 AOP：显式包装一层方法就能做到；Python 的 `__call__` 让这层包装仍可使用函数调用语法。

### 3. 迭代协议：可迭代对象与迭代器

`for item in x` 展开为：

```python title='for 循环的展开：iter() 与 next() 直到 StopIteration'
it = iter(x)               # 调 x.__iter__()，得到迭代器
while True:
    try:
        item = next(it)    # 调 it.__next__()
    except StopIteration:
        break
    ...
```

**可迭代对象**（iterable）实现 `__iter__` 并返回一个迭代器；**迭代器**（iterator）实现 `__next__`，并且自己的 `__iter__` 返回自己。两者常被混为一谈，但差别决定了能否重复遍历：

```python title='可迭代对象与迭代器的差别：列表可反复遍历，CountDown 只能一次'
lst = [1, 2]
print(iter(lst) is lst)                 # False   列表每次 iter() 返回一个新迭代器，可反复遍历

class CountDown:                        # 既是可迭代对象又是迭代器
    def __init__(self, start): self.current = start
    def __iter__(self): return self
    def __next__(self):
        if self.current <= 0: raise StopIteration
        self.current -= 1
        return self.current + 1

c = CountDown(2)
print(list(c), list(c))                 # [2, 1] []    —— 第二次遍历是空的：迭代器耗尽后不会重置
```

![列表的迭代器各记各的位置，CountDown 只有一份进度](/img/in-post/python-object-model-and-protocols-iterators.svg)

列表自己不记录取到哪里，位置存在每个迭代器里，所以两次遍历互不影响。`CountDown` 把进度存在自己身上，两次 `iter(c)` 拿到的是同一个对象，第二次遍历就接着已经用完的进度。

`torch.utils.data.DataLoader` 是可迭代对象——每个 epoch 的 `for batch in loader` 都重新调用 `iter(loader)`，开始一轮迭代。默认情况下会创建新迭代器，多 worker 模式也会重建 worker；但 `persistent_workers=True` 且 `num_workers > 0` 时，会复用迭代器及 worker，并重置本轮迭代状态。不能因此笼统地说“每次都创建新对象”；应在每个 epoch 重新向 loader 请求迭代，而不是继续对上一轮已经耗尽的迭代器调用 `next()`。

> [!NOTE] 与 Java 对照：Iterable 与 Iterator
> Java 的 `Iterable<T>.iterator()`、`Iterator<T>.hasNext()/next()` 与这里的两层角色相近；Python 用 `iter()`、`next()` 和 `StopIteration`，没有单独的 `hasNext()`。Java 要声明实现接口，Python 的运行时协议不要求继承特定基类。能否重复遍历，取决于 `iter(x)` 如何提供或重置迭代状态，不是只看有没有 `__iter__`。上面的 `CountDown` 是 Java 式的写法：手写迭代器，把进度存进字段；Python 还可以写含 `yield` 的生成器函数，由生成器对象保留暂停时的帧状态（局部变量与指令位置），见[《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html)。Java 没有对应的生成器函数语法。

还有一条历史兼容规则：没有 `__iter__` 但有 `__getitem__` 的对象也可迭代——解释器从 0 开始调 `__getitem__` 直到 `IndexError`。`Dataset` 子类没有写 `__iter__` 也能被 `for` 遍历，靠的就是它。

这条规则**不看 `__len__`**，只认 `IndexError`。如果 `__getitem__` 写成 `return self.data[i % len(self.data)]`，永远不会越界，直接 `for x in dataset` 就停不下来。

### 4. `__getitem__` 与容器协议

```python title='只实现 __getitem__ 的 Batch：索引与切片都原样传入'
class Batch:
    def __init__(self, values): self.values = values
    def __getitem__(self, index): return self.values[index]

batch = Batch([1, 2, 3])
print(batch[0], batch[1:])     # 1 [2, 3]，切片以 slice(1, None, None) 传给 __getitem__
```

`__getitem__` 收到的 `index` 可以是整数、切片、元组（`x[i, j]` 传入 `(i, j)`）、甚至任意对象——Tensor 的高级索引 `t[mask]`、`t[..., 0]` 全部走这一个方法，由实现自己解释参数。

### 5. 真值判断

`if x:` 先找 `__bool__`，没有则看 `__len__` 是否为零，两者都没有就一律为真。放到 AI-Infra 的代码里，有三种写法容易出错：

| 写法 | 实际行为 | 该怎么写 |
|---|---|---|
| `if mask:`，`mask` 是多元素 Tensor | 抛 `RuntimeError: Boolean value of Tensor with more than one value is ambiguous` | `if mask.any():` 或 `if mask.all():` |
| `x if mask else y`，想逐元素选择 | 同样抛错 | `torch.where(mask, x, y)` |
| `if batch:`，想判断有没有数据 | `Batch` 类没有 `__len__` 也没有 `__bool__` 时，永远为真 | 给 `Batch` 实现 `__len__`，或判断 `len(batch.values) > 0` |

Table: 真值判断的三种易错写法

### 6. `__eq__` 与 `__hash__`

`==` 调 `__eq__`；作为字典键或集合元素则需要 `__hash__`。两者有一条契约：**相等的对象必须有相同的哈希值**。为了防止违反它，只定义 `__eq__` 会让 Python 把 `__hash__` 设为 `None`：

```python title='只定义 __eq__ 会让 __hash__ 变成 None'
class User:
    def __init__(self, uid): self.uid = uid
    def __eq__(self, other): return isinstance(other, User) and self.uid == other.uid

print(User.__hash__)     # None
{User(1)}                # TypeError: unhashable type: 'User'
```

需要哈希就显式实现 `__hash__`，并且只使用参与 `__eq__` 且在对象生命周期内不变的字段。`@dataclass(frozen=True)` 会自动生成一致的两者；可变的 dataclass 默认也是不可哈希的，原因相同。

> [!NOTE] 与 Java 对照：equals / hashCode 契约
> Java 的 `equals` / `hashCode` 也要求相等对象具有相同哈希值，`HashMap`、`HashSet` 都依赖它。不同的是 Python 在类只重写 `__eq__` 时会自动禁用继承来的默认哈希；Java 不会替开发者禁用 `hashCode()`，需要自己保证两者一致。Python 的 `==` 对应值比较，`is` 对应身份比较，不要把它们与 Java 引用上的 `==` 混淆。

## 六、本文小结

| 机制 | 要点 |
|---|---|
| <span style="white-space:nowrap">类与实例的创建</span> | 默认由 `type` 创建类；`Runner(model)` 经 `type.__call__` 先 `__new__` 再 `__init__` |
| 属性查找 | 属性读取优先级：有 `__get__` 的数据描述符 → 实例字典 → 非数据描述符或普通类属性；抛出 `AttributeError` 后才尝试 `__getattr__`<br/>方法、`classmethod`、`staticmethod`、`property` 通过描述符决定绑定或取值 |
| 继承 | `super()` 调的是实例 MRO 中当前类之后的下一个，不一定是写代码时看到的父类；漏掉一个 `super()`，后面的层都不执行<br/>Mixin 只放横向能力，业务依赖用组合 |
| 对象协议 | 语法交给类型上的特殊方法；特殊方法跳过实例字典 |

Table: 对象模型与对象协议的要点

| 开头的写法 | 背后的机制 | 在哪一节 |
|---|---|---|
| `model(x)` 走 `__call__`，中间插入 hooks | 调用语法查的是**类型**上的 `__call__`；`nn.Module.__call__` = `_wrapped_call_impl` → pre-hooks → `forward` → hooks，所以 `model.forward(x)` 绕过全部 hook | 五 §1、§2 |
| `for batch in loader` | `for` 先调用 `iter(loader)` 开始本轮迭代，再反复 `next()`；DataLoader 可新建迭代器，也可在 persistent worker 模式下复用并重置 | 五 §3 |
| `self.linear = nn.Linear(4, 4)` 登记到 `_modules` | `Module.__setattr__` 拦截赋值写进 `_modules`（不进 `__dict__`），读取时属性查找算法在类和实例字典都找不到，落到 `__getattr__` 从 `_modules` 取回 | 三 §2、§5 |

Table: 开头三行代码背后的机制

`runner.py` 运行起来以后，本篇讲到的对象各在什么时候产生、保存在哪里：

| 对象 | 什么时候产生 | 保存在哪里 | 详见 |
| :--- | :--- | :--- | :--- |
| 类对象 `Runner` | 执行类体后，由元类创建 | 进程内存；模块字典里的 `Runner`、注册表等引用它；类的 `__dict__` 提供属性映射的只读视图 | [第二章](#1-类也是对象type-创建类) |
| 实例 `runner` | 调用 `Runner(model)` 时 | 进程内存；普通实例的状态在 `__dict__`，使用 `__slots__` 的类也可放在槽位中 | [第二章](#2-对象创建__new____init__-与-type__call__) |
| 函数 `Runner.__dict__["stream"]` | 类体执行到 `def stream` 时 | 类属性映射引用它；`__code__` 指向此前已编译的 code object | [第二章](#1-类也是对象type-创建类) |
| 绑定方法 `runner.stream` | 通过实例读取类上的函数属性时 | 临时的方法对象，持有 `__self__` 和 `__func__`；赋给变量后可继续存活 | [第三章](#4-方法绑定classmethodstaticmethodproperty描述符的四种形态) |
| 描述符，如 `property`、`Typed(int)` | 构造该对象并放入类属性时 | 描述符对象由类引用；它管理的值可存在实例字典、槽位或其他存储中 | [第三章](#3-描述符协议属性查找的可编程点) |
| 生成器 `g` | 调用含 `yield` 的函数时 | 生成器对象保留暂停执行所需的帧状态，包括局部变量和指令位置 | [《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html) |

Table: 类、实例、函数、绑定方法、描述符与生成器的产生时机、保存位置与所在章节

配套代码：本文验证各个结论用的小脚本（描述符优先级、可调用对象）在 [ai-learning-labs/python-for-ai-infra/01-language-mechanisms](https://github.com/arganzheng/ai-learning-labs/tree/main/python-for-ai-infra/01-language-mechanisms)，只依赖标准库。

## 七、自测

1. `model(x)` 与 `model.forward(x)` 为什么不等价？

   <details markdown="1"><summary>答案</summary>

   调用语法查的是**类型**上的 `__call__`：`nn.Module.__call__` → `_wrapped_call_impl` → pre-hooks → `forward` → hooks。直接调 `forward` 绕过全部 hook（包括 `register_forward_hook` 注册的），行为可能不同。

   </details>

2. `self.linear = nn.Linear(4, 4)` 之后 `self.linear` 为什么不在 `self.__dict__` 里却能访问？

   <details markdown="1"><summary>答案</summary>

   `Module.__setattr__` 拦截赋值，把子模块写进 `_modules` 字典而不是实例 `__dict__`；读取时属性查找在类与实例字典都找不到，落到 `__getattr__`，它从 `_modules` / `_parameters` / `_buffers` 取回。

   </details>

3. `for batch in loader` 里 `for` 对 `loader` 做了什么？为什么每个 epoch 能重新迭代？

   <details markdown="1"><summary>答案</summary>

   `for` 先调用 `iter(loader)` 开始本轮迭代，再反复 `next()` 直到 `StopIteration`。默认创建新迭代器，多 worker 时也重建 worker；`persistent_workers=True` 且 `num_workers > 0` 时则复用迭代器和 worker，并重置迭代状态。下一个 epoch 要重新执行 `iter(loader)`，不是继续消费上一轮已耗尽的状态。

   </details>

4. 类上有一个 `property` 叫 `device`，实例的 `__dict__` 里也被塞进了一个 `"device"` 键。读 `obj.device` 得到哪一个？

   <details markdown="1"><summary>答案</summary>

   `property` 的。`property` 是数据描述符，属性查找算法先查类型 MRO 上的数据描述符，再查实例字典。

   </details>

5. `class Run(Logging, Metrics, Base)`，三个基类互不继承。`Logging.run` 里的 `super().run()` 调到谁？如果 `Metrics.run` 没有调 `super().run()`，谁不会执行？

   <details markdown="1"><summary>答案</summary>

   调到 `Metrics.run`。`super()` 取的是实例 MRO 里当前类之后的下一个，`Run` 的 MRO 是 `Run → Logging → Metrics → Base → object`，和 `Logging` 自己继承谁无关。`Metrics.run` 不往下调，`Base.run` 就不会执行，也不会报错。

   </details>

[^q0]: 两层。（1）对象模型：类由 `type` 创建——`Runner(model)` 先调元类 `type.__call__`，依次 `__new__` 分配、`__init__` 初始化；`obj.attr` 是一个固定算法——先查类型 MRO 上的数据描述符，再查实例 `__dict__`，再查非数据描述符与类属性，最后 `__getattr__`；方法就是函数这个非数据描述符绑定实例的结果（[第二章](#二类与实例的创建)、[第三章](#三属性查找objattr-的算法与描述符)）。（2）对象协议：语法交给对象自己决定靠**特殊方法**——`runner(batch)` 查类型上的 `__call__`，`for` 查 `__iter__` / `__next__`，`[]` 查 `__getitem__`，而且是在类型上查、跳过实例字典（[第五章](#五对象协议语法背后的特殊方法)）。
