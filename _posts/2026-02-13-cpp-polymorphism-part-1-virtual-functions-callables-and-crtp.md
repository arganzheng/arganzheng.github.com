---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（07）：多态（上）——虚函数、函数指针、可调用对象与 CRTP"
subtitle: "Polymorphism, Part 1: Virtual Functions, Function Pointers, Callables and CRTP"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-13 12:00:00
updated: 2026-12-30
---

PyTorch 创建 tensor 时，用下面这一行申请内存：

```cpp title="c10/core/StorageImpl.h（裁短）"
allocator->allocate(size_bytes)
```

在 CPU 上，它会调 `malloc` 一类的函数；在 GPU 上，它去显存缓存池里找一块。代码只有一行，跑到哪里却不一样。

同样的事在 PyTorch 源码里有好几种写法。同是「把一个函数交给别人调」，线程池的参数写 `std::function`，遍历 tensor 的 `for_each` 写 `c10::function_ref`，`cpu_kernel` 又写成模板参数：

- `allocator->allocate(…)` 怎么知道该跑哪个函数？[^q0]
- `std::function` 和 `c10::function_ref` 看着一样，为什么要有两种？[^q1]
- `class AOTInductorModel : public AOTInductorModelBase<AOTInductorModel>`，把自己传给自己的基类，是在做什么？[^q2]

本文要回答的核心问题是：

> **同一行调用，怎样跑到不同的代码？几种写法各要付出什么？[^q3]**

## 一、总览

### 1. 两篇的主线与分工

多态分上下两篇，合起来回答一个问题：**写下一行调用时，还不知道会跑哪个函数，这个函数存在哪里，又怎样取出来？**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：多态两篇的主线：先讲签名固定时怎样存函数，再讲签名各不相同时怎样存
flowchart TB
    subgraph UP["上篇：函数签名都一样，差别只在何时选定、能不能带数据"]
        direction TB
        A1["<b>运行时选定</b><br/>• 虚函数：跑哪个，记在对象里<br/>• 函数指针：记在变量里，不能带数据<br/>• std::function、function_ref：能带数据"]
        A2["<b>编译时选定</b><br/>• 模板参数、CRTP<br/>• 不用存，能内联<br/>• 代价：不能放进同一个容器"]
        A1 -- "内层循环里，每次跳转太慢" --> A2
    end
    subgraph DOWN["下篇：函数签名各不相同，要先统一成一种，才能放进一张表"]
        direction TB
        B1["<b>把函数变成同一种类型</b><br/>• KernelFunction：擦掉签名，只存地址<br/>• 调用时报出签名，再转回去"]
        B2["<b>把参数变成同一种类型</b><br/>• IValue：一个盒子，旁边记着装的是哪一种<br/>• Stack：参数都装进盒子，排成一列"]
        B3["<b>放进一张表</b><br/>• Dispatcher：从参数算出 key，查表再调用<br/>• 走完一次 at::add"]
        B1 -- "调用方也不知道签名" --> B2
        B2 -- "函数和参数都统一了" --> B3
    end
    A2 -- "几千个算子，签名不同，上面的写法装不进一张表" --> B1
    classDef up fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef down fill:#fde7c8,stroke:#c98a00,color:#222
    class A1,A2 up
    class B1,B2,B3 down
```

| 篇 | 回答的问题 | 读完能做的事 |
|---|---|---|
| 上篇（本文） | 签名固定时，有哪几种写法，各付出什么？ | 看懂 `Allocator`、`cpu_kernel` 这些接口；写回调时选对类型 |
| [下篇](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html) | 签名各不相同的算子，怎样放进一张表？ | 说清 `at::add(a, b)` 怎样走到 CUDA 的 kernel |

Table: 多态两篇的分工

### 2. 本篇主线

区别在于「跑哪个函数」是什么时候定的、记在哪里。虚函数记在对象里；函数指针记在一个变量里；`std::function` 除了函数还带着数据；模板和 CRTP 在编译时就定好了，什么都不用记。本文按这个顺序讲。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：本篇主线：先讲运行时才定的三种写法，再讲编译时就定好的两种
flowchart TB
    subgraph RT["运行时才知道跑哪个函数：先存下来，调用时再跳过去（第二至四章）"]
        direction TB
        C2["<b>虚函数（第二章）</b><br/>• 对象里有一个指针，指向所属类的函数表<br/>• 四种常见错误<br/>• Tensor 为什么没有虚函数"]
        C3["<b>函数指针（第三章）</b><br/>• 变量里存着函数的地址<br/>• PyTorch 用它存删除器<br/>• 不能带数据"]
        C4["<b>std::function 与 function_ref（第四章）</b><br/>• 函数加上它要用的数据<br/>• std::function 拥有一份，function_ref 只是借用"]
        C2 -- "不想为一个函数写一个类" --> C3
        C3 -- "想带上数据" --> C4
    end
    C5["<b>模板参数与 CRTP（第五章）</b><br/>• 编译时就知道是谁，可以内联<br/>• CRTP：基类知道子类是谁<br/>• 不能放进同一个容器"]
    C6["<b>怎么选（第六章）</b><br/>• 何时选定、带不带数据、快不快"]
    C4 -- "编译时就知道是谁" --> C5
    C5 --> C6
    classDef base fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef key fill:#fde7c8,stroke:#c98a00,color:#222
    class C2,C3,C4,C5 base
    class C6 key
```

**说明**：

- **虚函数**：最接近 Java 的方法调用，但在 C++ 里要明确写出来（[第二章](#二虚函数)）。
- **函数指针**：C 语言就有的写法，`DataPtr` 的删除器用的就是它（[第三章](#三函数指针)）。
- **`std::function` 与 `function_ref`**：lambda 捕获了变量之后，要用它们来存或者传（[第四章](#四stdfunction-与-function_ref带数据的函数)）。
- **模板参数与 CRTP**：kernel 的内层循环靠它省掉每个元素一次的跳转（[第五章](#五模板参数与-crtp编译时就知道是谁)）。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 两篇的主线与分工<br/>本篇主线与章节安排 |
| 二 | 虚函数 | 一个能跑的例子<br/>函数表<br/>四种常见错误<br/>`Tensor` 为什么没有虚函数 |
| 三 | 函数指针 | 语法<br/>一张函数表<br/>为什么装不下带捕获的 lambda |
| 四 | `std::function` 与 `function_ref` | 拥有与借用<br/>什么时候申请内存 |
| 五 | 模板参数与 CRTP | `cpu_kernel`<br/>基类怎样知道子类是谁 |
| 六 | 本文小结 | 怎么选、配套代码 |
| 七 | 自测 | 六道题 |

Table: 本文的章节安排

## 二、虚函数

### 1. 一个能跑的例子

圆和正方形都有面积，算法不同。把共同的部分写成 `Shape`：

```cpp title="ex01_shape.cpp"
#include <cstdio>
#include <memory>
#include <vector>

struct Shape {
  // !ref dtor
  virtual ~Shape() = default;
  // !ref pure
  virtual double area() const = 0;
  // !ref name
  virtual const char* name() const { return "Shape"; }
};

struct Circle : Shape {
  double r;
  explicit Circle(double r) : r(r) {}
  // !ref override
  double area() const override { return 3.14159 * r * r; }
  const char* name() const override { return "Circle"; }
};

struct Square : Shape {
  double s;
  explicit Square(double s) : s(s) {}
  double area() const override { return s * s; }           // 没有写 name
};

int main() {
  std::vector<std::unique_ptr<Shape>> shapes;
  shapes.push_back(std::make_unique<Circle>(1.0));
  shapes.push_back(std::make_unique<Square>(2.0));
  for (const auto& s : shapes) std::printf("%s area=%.2f\n", s->name(), s->area());
}
```

```text title="输出"
Circle area=3.14
Shape area=4.00
```

最后一行的 `s->area()` 写了一次，两次循环跑到两个不同的函数。四个写法：

- [`virtual`](#name)：允许子类换掉这个函数。C++ 的成员函数默认**不能**换，要能换就必须写上。
- [`= 0`](#pure)：没有实现，子类必须写。含有这种函数的类叫抽象类，不能创建对象，相当于 Java 的 `abstract` 方法。C++ 没有 `interface` 关键字，成员函数全是 `= 0`、又没有数据的类，就当接口用。
- [`override`](#override)：说明这个函数是来替换基类的，写错了编译器会报错。
- [`virtual ~Shape()`](#dtor)：析构函数也要能换，第 3 节讲为什么。

`Square` 没有写 `name()`，用的是 `Shape` 的版本，所以第二行打印 `Shape`。

写 `Shape* s` 时，`Shape` 是 `s` 的**静态类型**，编译时就知道；它实际指向的 `Circle` 是**动态类型**，运行时才知道。虚函数按动态类型选，普通成员函数按静态类型选。

> [!NOTE] Java 经验参照：默认值正好相反
> Java 的实例方法默认就能被子类重写，不想要才写 `final`。C++ 默认不能，想要才写 `virtual`。所以在 C++ 里看到一个没有 `virtual` 的成员函数，就可以确定子类换不掉它。

### 2. 函数表：运行时怎样找到函数

编译器给每个有虚函数的类做一张表，叫 **vtable**，里面是各个虚函数的地址。这个类的每个对象开头多一个指针，叫 **vptr**，指向这张表。把它打印出来看：

```cpp title="ex02_vptr.cpp（节选，vptr_of 取出对象的前 8 个字节）"
struct Plain { double r; double area() const { return 3 * r * r; } };   // 没有虚函数

std::printf("sizeof(Plain)=%zu sizeof(Circle)=%zu\n", sizeof(Plain), sizeof(Circle));
Circle a(1), b(2);
Square c(3);
std::printf("a %p\nb %p\nc %p\n", vptr_of(a), vptr_of(b), vptr_of(c));
```

```text title="输出（地址用 @1、@2 代替，相同的编号就是相同的地址）"
sizeof(Plain)=8 sizeof(Circle)=16
a @1
b @1
c @2
```

有了虚函数，对象多出 8 个字节，就是 vptr。`a` 和 `b` 的 vptr 相同，因为表是每个类一张，不是每个对象一张：

![两个 Circle 对象的 vptr 指向同一张 vtable，Square 对象指向另一张](/img/in-post/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp-vptr.svg)

所以 `s->area()` 编译成三步：读对象开头的 vptr，取表里 `area` 那一格，跳过去。各个子类的表里，同一个函数总在同一格，因此编译器不需要知道 `s` 到底是谁。

下面是第 1 节例子的完整样子。虚析构函数实际占两格，一格只析构，一格析构之后再释放内存，所以 `area` 在第 2 格：

```mermaid
%% 图：vtable 的三次跳转：对象 → vptr → 槽位 → 函数，Square 未覆盖的 name 仍指向 Shape::name
flowchart LR
    subgraph objs["堆上的对象（通过 Shape* 访问）"]
        direction TB
        C["<b>Circle 对象</b><br/>• [0] vptr<br/>• [8] double r = 1.0"]
        S["<b>Square 对象</b><br/>• [0] vptr<br/>• [8] double s = 2.0"]
    end
    subgraph vt["vtable（只读数据段，每个类一张）"]
        direction TB
        VC["<b>vtable for Circle</b><br/>• [0] ~Circle（complete）<br/>• [1] ~Circle（deleting）<br/>• [2] Circle::area<br/>• [3] Circle::name"]
        VS["<b>vtable for Square</b><br/>• [0] ~Square（complete）<br/>• [1] ~Square（deleting）<br/>• [2] Square::area<br/>• [3] Shape::name（继承，未覆盖）"]
    end
    subgraph fn["代码段"]
        direction TB
        F1["Circle::area"]
        F2["Circle::name"]
        F3["Square::area"]
        F4["Shape::name"]
    end
    C -- "① 读 vptr" --> VC
    S -- "① 读 vptr" --> VS
    VC -- "② 取第 2 槽 → ③ 跳转" --> F1
    VC --> F2
    VS -- "② 取第 2 槽 → ③ 跳转" --> F3
    VS --> F4
```

逐步看一次 `s->area()`、一次 `s->name()` 和一次 `delete`（汇编部分看不懂可以跳过，只看左边的指针怎么走）：

{% include anim.html name="cpp-polymorphism-part-1-virtual-functions-callables-and-crtp-vcall-steps" title="通过 Shape* 调 Square 的 area()、name()，再 delete 的逐步演示（Itanium C++ ABI，x86-64）" %}

代价有两项：每个对象多 8 个字节；每次调用多两次内存读取，而且编译器通常不能把函数体内联进来。偶尔调一次无所谓，放在每个元素都要跑的循环里就很明显了，第五章讲怎么避开。

> [!NOTE] Java 经验参照：为什么 Java 里不用在意这件事
> HotSpot 在运行时会观察调用点，如果一直只见到一种类型，就直接内联，猜错了再退回来。C++ 编译完就定了，只有编译器能证明实际类型时（比如类标了 `final`）才能省掉查表。

### 3. 四种常见错误

#### 3.1 少写一个 `const`

`area() const` 和 `area()` 是两个不同的函数。子类漏了 `const`，就没有替换成功：

```cpp title="ex03_missing_const_err.cpp"
struct Shape { virtual double area() const = 0; };
struct Circle : Shape {
  double r = 1;
  double area() { return 3 * r * r; }          // 少了 const
};
int main() { Circle c; }
```

```text title="clang++ 的报错"
ex03_missing_const_err.cpp:6:21: error: variable type 'Circle' is an abstract class
ex03_missing_const_err.cpp:1:31: note: unimplemented pure virtual method 'area' in 'Circle'
```

报错说 `area` 没有实现，可是明明写了。看到这种情况，就逐字比对签名。

如果写了 `override`，报错会直接指出差在哪：

```text title="给 area() 加上 override 之后的报错"
error: non-virtual member function marked 'override' hides virtual member function
note: hidden overloaded virtual function 'Shape::area' declared here: different qualifiers ('const' vs unqualified)
```

所以替换基类函数时，总是写上 `override`。

#### 3.2 析构函数没写 `virtual`

`delete p` 按 `p` 的静态类型找析构函数。析构函数不是虚的，就只会跑到基类那一个：

```cpp title="ex05_dtor.cpp"
struct Bad                 { ~Bad() { std::printf("~Bad\n"); } };
struct BadChild : Bad      { ~BadChild() { std::printf("~BadChild\n"); } };

struct Good                { virtual ~Good() { std::printf("~Good\n"); } };
struct GoodChild : Good    { ~GoodChild() override { std::printf("~GoodChild\n"); } };

int main() {
  Bad* b = new BadChild;
  delete b;                      // 未定义行为；多数时候只运行 ~Bad
  std::printf("--\n");
  Good* g = new GoodChild;
  delete g;
}
```

```text title="输出"
~Bad
--
~GoodChild
~Good
```

`BadChild` 的析构没有运行，它手里的内存、文件就都漏掉了。规则是：**会通过基类指针删除的类，析构函数写 `virtual`。**

PyTorch 的引用计数基类就是这样写的：

```cpp title="c10/util/intrusive_ptr.h（节选）"
class C10_API intrusive_ptr_target {
  // ...
 protected:
  // protected destructor. We never want to destruct intrusive_ptr_target*
  // directly.
  virtual ~intrusive_ptr_target() {
```

[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)讲过，计数归零时执行 `delete target_`。`target_` 的类型写的是 `TensorImpl*`，实际对象可能是它的子类 `SparseTensorImpl`。有这个 `virtual`，子类的析构才会运行。

#### 3.3 按值传参，子类的部分被切掉

```cpp title="ex06_slicing.cpp（节选）"
struct Shape { virtual ~Shape() = default; virtual const char* name() const { return "Shape"; } };
struct Circle : Shape { double r = 1; const char* name() const override { return "Circle"; } };

void by_value(Shape s)      { std::printf("by_value: %s\n", s.name()); }
void by_ref(const Shape& s) { std::printf("by_ref: %s\n", s.name()); }
```

```text title="对同一个 Circle 各调一次的输出"
by_value: Shape
by_ref: Circle
```

`Shape s` 是一个 `Shape` 对象，大小已经定了，只能从 `Circle` 里拷走 `Shape` 的那部分。这叫**切片**（slicing）：

![Circle 按值传给 Shape 参数时只拷走基类部分，vptr 指向 Shape 的表](/img/in-post/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp-slicing.svg)

编译器不会报错。所以虚函数总是通过指针或引用来用，容器里也放 `unique_ptr<Shape>`，不放 `Shape`。

#### 3.4 在构造函数里调虚函数

```cpp title="ex13_virtual_in_ctor.cpp"
#include <cstdio>

struct Base {
  Base() { init(); }                             // 想让子类自己初始化
  virtual ~Base() = default;
  virtual void init() { std::printf("Base::init\n"); }
};
struct Child : Base {
  void init() override { std::printf("Child::init\n"); }
};

int main() { Child c; }
```

```text title="输出"
Base::init
```

创建 `Child` 时先构造 `Base` 的部分。这时 `Child` 的成员还不存在，vptr 指向的也是 `Base` 的表，所以调到的是 `Base::init`。析构时反过来：子类的部分已经析构了，在基类的析构函数里调虚函数，同样只会调到基类的版本。

Java 正好相反，构造函数里调的是子类重写的方法，只是子类的字段还没有赋值。习惯了 Java 的写法，搬到 C++ 不会报错，但结果不对。需要子类参与初始化时，等对象构造完，再单独调一次 `init()`。

### 4. `Allocator`：开头的那一行

`allocate` 是 `c10::Allocator` 的虚函数：

```cpp title="c10/core/Allocator.h（节选）"
struct C10_API Allocator {
  virtual ~Allocator() = default;

  virtual DataPtr allocate(size_t n) = 0;
  // ...
};
```

CPU 和 CUDA 各有一个子类：

```cpp title="c10/core/CPUAllocator.cpp 与 c10/cuda/CUDACachingAllocator.cpp（各取一行）"
at::DataPtr allocate(size_t nbytes) override {     // CPU：申请普通内存
DataPtr allocate(size_t size) override {           // CUDA：从缓存池里找
```

`StorageImpl` 只拿着一个 `Allocator*`。它不知道、也不需要知道背后是哪一种，第三方设备照样可以写一个子类接进来。申请内存本身要花的时间远多于查表，所以这里用虚函数正合适。

### 5. `Tensor` 为什么没有虚函数

`sizes()` 的调用非常频繁，稀疏、嵌套等特殊 tensor 又确实需要不同的实现。PyTorch 分成两半来处理。

**`at::Tensor` 一个虚函数也没有。** 它是一个 8 字节的句柄，到处按值传递，加上 vptr 就变成 16 字节。会变的行为都放在它指向的 `TensorImpl` 里。

**`TensorImpl` 有虚函数，但普通 tensor 走不到：**

```cpp title="c10/core/TensorImpl.h（节选）"
IntArrayRef sizes() const {
  if (C10_UNLIKELY(matches_policy(SizesStridesPolicy::CustomSizes))) {
    // !ref custom
    return sizes_custom();
  }
  // !ref fast
  return sizes_and_strides_.sizes_arrayref();
}

virtual IntArrayRef sizes_custom() const;
```

`sizes()` 本身不是虚函数。它先比较对象里的一个字节，普通 tensor [直接返回](#fast)；只有形状特殊的 tensor 才去[调虚函数](#custom)，比如 `NestedTensorImpl` 就替换了 `sizes_custom`。

| | `Tensor` | `TensorImpl` |
|---|---|---|
| 是什么 | 8 字节的句柄，按值传递 | 堆上的实体 |
| 虚函数 | 没有 | 析构函数、`sizes_custom` 这一组、`shallow_copy_and_detach` |
| 常用的 `sizes()` | 转给 `TensorImpl` | 先看一个字节，多数时候不查表 |

Table: Tensor 与 TensorImpl 的分工

> [!NOTE] 构造函数不能是虚的，怎样按动态类型拷贝
> `x.detach()` 要新建一个 `TensorImpl`，而且类型要和原来一样：稀疏的还得是稀疏的。创建对象必须写明类型，基类又不知道子类是谁。于是让每个子类自己写一个虚函数 `shallow_copy_and_detach`，在里面创建自己这种类型的对象。Java 里重写 `clone()` 是同一个道理。

> [!NOTE] 进阶：自己做一张能换掉的函数表
> `TensorImpl` 记着自己属于哪个 Python 解释器，要通过它增减 Python 对象的计数。麻烦在于，`libtorch_python.so` 可能先被卸载，它里面的 vtable 就没了，再调虚函数会跳到无效的地址。`c10/core/impl/PyInterpreter.h` 的做法是多隔一层：`PyInterpreter` 里只放一个 `const PyInterpreterVTable* vtable_`，卸载前把它换成 `libc10.so` 里一套什么也不做的实现。编译器生成的 vptr 不能换，自己放的指针可以。

## 三、函数指针

### 1. 语法

如果会变的只有一个函数，不必专门写一个类。函数也有地址，可以存进变量：

```cpp title="ex07_function_pointer.cpp"
int add(int a, int b) { return a + b; }
int mul(int a, int b) { return a * b; }

// !ref alias
using BinOp = int (*)(int, int);

int main() {
  // !ref raw
  int (*p)(int, int) = &add;
  std::printf("%d\n", p(3, 4));

  BinOp table[2] = {&add, &mul};      // 签名相同，能放进一个数组
  for (BinOp f : table) std::printf("%d\n", f(3, 4));
  std::printf("sizeof(BinOp)=%zu\n", sizeof(BinOp));
}
```

```text title="输出"
7
7
12
sizeof(BinOp)=8
```

[`int (*p)(int, int)`](#raw) 从中间往外读：`*p` 说明 `p` 是指针；右边 `(int, int)` 是参数；左边 `int` 是返回值。实际代码里几乎都会先[起个别名](#alias)，之后就和普通类型一样用。

一个函数指针 8 字节，调用时跳转一次，比虚函数少读一次内存。`table` 这样的数组就是一张手工的函数表，下篇的 Dispatcher 正是从它开始的。

> [!NOTE] 少了星号的 `int(int, int)`
> `using F = int(int, int);` 也合法，它是**函数类型**，不是指针，不能拿来存东西，要写成 `F*`。它主要用在尖括号里，把一个签名当参数传，比如 `std::function<int(int, int)>`。

### 2. PyTorch 里的函数指针：删除器

每个 `DataPtr` 都带着一个删除器，类型就是函数指针：

```cpp title="c10/util/UniqueVoidPtr.h"
using DeleterFnPtr = void (*)(void*);
```

每创建一个 tensor 的内存就有一个 `DataPtr`，8 字节、不额外申请内存，正好合适。

### 3. 装不下带捕获的 lambda

```cpp title="ex08_capture_err.cpp"
int main() {
  int n = 10;
  int (*p)(int) = [n](int x) { return x + n; };
}
```

```text title="clang++ 的报错"
ex08_capture_err.cpp:3:9: error: no viable conversion from '(lambda at ex08_capture_err.cpp:3:19)' to 'int (*)(int)'
```

函数指针只存一个地址，没有地方放 `n`。不捕获任何变量的 lambda 可以转成函数指针，捕获了就不行。

C 语言的老办法是多传一个 `void*`，把数据的地址交过去，由函数自己转回原来的类型。`pthread_create` 就是这样。C++ 把这件事包装好了，就是下一章的两个类型。

## 四、`std::function` 与 `function_ref`：带数据的函数

### 1. `std::function`：拥有一份

`std::function<int(int)>` 能装任何「给一个 `int`、返回一个 `int`」的东西，连同它的数据：

```cpp title="ex09_std_function.cpp（节选；全局的 new 换成了会计数的版本，news 是次数）"
int add_ten(int x) { return x + 10; }

int n = 10;
std::function<int(int)> f = add_ten;            // 普通函数
std::printf("%d\n", f(1));
f = [n](int x) { return x + n; };               // 带捕获的 lambda，还是同一个变量
std::printf("%d, news=%d\n", f(1), news);

double big[16] = {10};                          // 捕获 128 字节
f = [big](int x) { return x + static_cast<int>(big[0]); };
std::printf("%d, news=%d\n", f(1), news);

f = nullptr;
try { f(1); } catch (const std::bad_function_call&) { std::printf("bad_function_call\n"); }
```

```text title="输出"
11
11, news=0
11, news=1
bad_function_call
```

同一个变量 `f` 先后装了三样不同类型的东西。它内部留了一小块地方，数据小就放在里面；放不下，就到堆上申请：

![小闭包放在 std::function 内部的缓冲区，128 字节的闭包放在堆上](/img/in-post/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp-std-function.svg)

这块地方有多大由标准库决定，GCC 的是 16 字节，还要求数据能按字节直接拷贝。捕获一个 `Tensor` 就放不进去：它虽然只有 8 字节，但拷贝时要加引用计数。

PyTorch 的线程池用它来存任务：

```cpp title="c10/core/thread_pool.h（节选）"
virtual void run(std::function<void()> func) = 0;
```

任务要排队，要等别的线程来取，必须把数据一起带走。和切换线程相比，一次内存申请可以忽略。

> [!NOTE] `std::function` 要求能拷贝
> 把只能移动的东西捕获进去，比如 `[p = std::move(p)]`，其中 `p` 是 `unique_ptr`，编译会报一大串错，开头是 `call to implicitly-deleted copy constructor of '(lambda at …)'`。改成捕获 `shared_ptr`，或者用 C++23 的 `std::move_only_function`。

### 2. `function_ref`：只是借用

很多函数拿到回调之后，当场调几次就返回，不需要把数据带走。这时拷贝一份是浪费。只借用的版本，二十行就能写出来：

```cpp title="ex10_function_ref.cpp"
class FnRef {
  // !ref obj
  void* obj_;
  // !ref call
  int (*call_)(void*, int);

 public:
  template <class F>
  FnRef(F& f)
      : obj_(&f),
        // !ref thunk
        call_([](void* obj, int x) { return (*static_cast<F*>(obj))(x); }) {}
  int operator()(int x) const { return call_(obj_, x); }
};

int sum(int n, FnRef f) {                         // 普通函数，不是模板
  int s = 0;
  for (int i = 0; i < n; ++i) s += f(i);
  return s;
}

int main() {
  int k = 10;
  auto scale = [k](int x) { return x * k; };
  auto shift = [k](int x) { return x + k; };
  std::printf("%d %d\n", sum(3, scale), sum(3, shift));
  std::printf("sizeof(FnRef)=%zu\n", sizeof(FnRef));
}
```

```text title="输出"
30 33
sizeof(FnRef)=16
```

它只有两个指针：

- [`obj_`](#obj)：lambda 对象的地址。类型写成 `void*`，已经看不出原来是什么。
- [`call_`](#call)：一个函数指针，签名固定。

关键在[构造函数里的那个小函数](#thunk)。构造时编译器知道 `F` 是谁，就为它生成一个「把 `void*` 转回 `F*` 再调用」的函数，存下地址。之后 `FnRef` 不知道 `F` 了，但那个小函数还记得。两个不同类型的 lambda 就这样都变成了同一种类型 `FnRef`。

这个办法叫**类型擦除**。下篇的 `KernelFunction` 用的是同一招，请记住这两个指针。

`c10::function_ref` 是它的完整版，能用于任意签名：

```cpp title="c10/util/FunctionRef.h（省去完美转发和两个编译期检查）"
template <typename Ret, typename... Params>
class function_ref<Ret(Params...)> {
  Ret (*callback)(intptr_t callable, Params... params) = nullptr;
  intptr_t callable{};

  template <typename Callable>
  static Ret callback_fn(intptr_t callable, Params... params) {
    return (*reinterpret_cast<Callable*>(callable))(params...);
  }

 public:
  template <typename Callable>
  function_ref(Callable&& callable)
      : callback(callback_fn<std::remove_reference_t<Callable>>),
        callable(reinterpret_cast<intptr_t>(&callable)) {}
```

`callable` 对应 `obj_`，`callback` 对应 `call_`，`callback_fn` 对应那个小函数。

两者放在一起看：

```mermaid
%% 图：std::function 与 function_ref 持有闭包的方式：一个拥有副本，一个借用调用方栈上的对象
flowchart TB
    subgraph OWN["std::function：拥有闭包"]
        direction LR
        SF["<b>std::function 对象</b><br/>32 或 48 字节，可以存起来、可以拷贝"]
        HC["<b>闭包的副本</b><br/>在内部小缓冲区里，放不下就在堆上"]
        SF -- "拥有，析构时一并销毁" --> HC
    end
    subgraph BORROW["c10::function_ref：借用闭包"]
        direction LR
        FR["<b>function_ref 对象</b><br/>16 字节<br/>• callback：函数指针<br/>• callable：intptr_t"]
        CB["<b>callback_fn&lt;Callable&gt;</b><br/>• 代码段里的静态函数，知道 Callable<br/>• 把 intptr_t cast 回 Callable* 再调 operator()"]
        CL["<b>调用方栈帧上的闭包</b><br/>• function_ref 不拥有它<br/>• 调用方返回后这个地址悬垂"]
        FR -- "callback" --> CB
        FR -- "callable" --> CL
        CB -. "调用" .-> CL
    end
    OWN ~~~ BORROW
```

代价也在图里：`function_ref` 指着调用方栈上的对象，调用方返回之后就悬垂了。所以它只适合做函数参数，不要存进成员变量。

PyTorch 用它来传循环体：

```cpp title="aten/src/ATen/TensorIterator.h（节选）"
using loop2d_t = c10::function_ref<
    void(char** data, const int64_t* strides, int64_t size0, int64_t size1)>;
// ...
void for_each(loop2d_t loop, int64_t grain_size = at::internal::GRAIN_SIZE);
```

`for_each` 是写在 `.cpp` 里的普通函数，所有 kernel 共用一份。每处理一整块数据才调一次 `loop`，跳转的开销摊到每个元素上可以忽略。

## 五、模板参数与 CRTP：编译时就知道是谁

### 1. 把 lambda 的类型当模板参数

前面几种写法都要跳转一次。如果循环体只是一个加法，这一跳就比加法本身还贵，编译器也没法把循环改写成 SIMD 指令。

办法是不擦除类型。每个 lambda 都有自己的类型，把它作为模板参数传进去，编译器就知道要调的是谁：

```cpp title="aten/src/ATen/native/cpu/Loops.h 的 cpu_kernel（裁短）"
template <typename func_t>
void cpu_kernel(TensorIteratorBase& iter, func_t&& op, int64_t grain_size = /* ... */) {
  // ...
  // !ref outer
  iter.for_each([&](char** data, const int64_t* strides, int64_t n) {
      // !ref inner
      basic_loop(data, strides, 0, n, op);
  }, grain_size);
}
```

两层各用一种写法：

- [外层](#outer)交给 `for_each`，走 `function_ref`，每块数据跳转一次。
- [内层](#inner)的 `basic_loop` 也是模板，`op` 的类型一直保留着，函数体会直接展开在循环里，每个元素没有跳转。

代价是每种 `op` 各编译一份代码，库会变大；而且 `op` 必须在编译时就确定。

GPU 上的算子也是这个写法，换成 `gpu_kernel`：

```cpp title="aten/src/ATen/native/cuda/UnaryOpsKernel.cu（nan_to_num，裁短）"
scalar_t nan_replacement = static_cast<scalar_t>(nan.value_or(0.));
// ... pos_inf_replacement、neg_inf_replacement 同样算出来

gpu_kernel(iter, [=] GPU_LAMBDA(scalar_t a) -> scalar_t {
    return _nan_to_num_replace(
      a, nan_replacement, pos_inf_replacement, neg_inf_replacement);
});
```

- `GPU_LAMBDA` 是一个宏，展开成 `__host__ __device__`，表示这个 lambda 在 CPU 和 GPU 上都能调。
- 捕获写 `[=]`，不能写 `[&]`。lambda 要整个复制到 GPU 上运行，`[&]` 存的是 CPU 栈上变量的地址，GPU 读不到。

### 2. CRTP：基类知道子类是谁

有时反过来，想让**基类**的代码调用子类的函数，又不想用虚函数。做法是把子类当作模板参数传给基类：

```cpp title="ex12_crtp.cpp"
template <class Derived>
struct Printer {
  void print() const {
    // !ref cast
    const Derived& self = static_cast<const Derived&>(*this);
    std::printf("%s area=%g\n", self.name(), self.area());
  }
};

// !ref self
struct Circle : Printer<Circle> {
  double r = 1;
  const char* name() const { return "Circle"; }
  double area() const { return 3 * r * r; }
};
struct Square : Printer<Square> {
  double a = 2;
  const char* name() const { return "Square"; }
  double area() const { return a * a; }
};

int main() {
  Circle{}.print();
  Square{}.print();
  std::printf("sizeof(Circle)=%zu\n", sizeof(Circle));          // 没有 vptr
}
```

```text title="输出"
Circle area=3
Square area=4
sizeof(Circle)=8
```

`Circle` 继承 [`Printer<Circle>`](#self)，于是在 `Printer` 里 `Derived` 就是 `Circle`。`*this` 本来就是一个 `Circle`，所以[转成 `const Derived&`](#cast) 是安全的，之后的 `self.area()` 是普通调用，不查表。

这个写法叫 **CRTP**（Curiously Recurring Template Pattern）。看到 `class X : public Base<X>`，就是它。

代价是 `Printer<Circle>` 和 `Printer<Square>` 是两个没有关系的类，不能放进同一个 `vector`。

> [!NOTE] Java 经验参照：`Comparable<Foo>` 长得像，但不是一回事
> `class Foo implements Comparable<Foo>` 只是为了让方法的参数类型写对，调用仍然是虚调用。C++ 会为每个子类各生成一份基类代码，调用在编译时就定好了。

### 3. PyTorch 里的两处 CRTP

**`AOTInductorModelBase`。** `torch.export` 之后用 AOTInductor 编译出的模型，公共流程在基类里，模型自己的计算在子类里：

```cpp title="torch/csrc/inductor/aoti_runtime/model_base.h（裁短）"
// Since we do not need dynamic dispatch, we rely
// on curiously recurring template pattern (CRTP) to save some runtime
// v-table overhead.
template <typename Model>
class AOTInductorModelBase {
  void run(/* 输入、输出、stream */) {
    // ... 准备 CUDA event
    auto* model = static_cast<Model*>(this);
    model->run_impl(input_handles, output_handles, stream, proxy_executor);
    // ... 记录 CUDA event
  }
```

一个编译好的 `.so` 里只有一个模型类，用不着把不同的模型放进同一个容器，所以不需要虚函数。

**`torch::nn::Cloneable`（进阶）。** 它把 CRTP 和虚函数一起用：

```cpp title="torch/csrc/api/include/torch/nn/cloneable.h（裁短）"
template <typename Derived>
class Cloneable : public Module {
  std::shared_ptr<Module> clone(/* ... */) const override {
    const auto& self = static_cast<const Derived&>(*this);
    auto copy = std::make_shared<Derived>(self);
    // ...
    return copy;
  }
```

`Module::clone()` 是虚函数，所以各种模块可以放在同一个 `vector<shared_ptr<Module>>` 里统一克隆。而每个子类的 `clone` 内容都一样，只是要创建的类型不同，就由 `Cloneable<Derived>` 统一生成，不用每个模块手写一遍。

## 六、本文小结

**同一行调用，怎样跑到不同的代码？** 先把「跑哪个函数」存在某个地方，调用时再取出来。虚函数存在对象指向的表里，函数指针存在变量里，`std::function` 和 `function_ref` 存在一个函数指针里，旁边还带着数据。模板参数和 CRTP 则在编译时就选好了，运行时没有东西要取。

各自的代价：

| | 虚函数 | 函数指针 | `std::function` | `c10::function_ref` | 模板参数、CRTP |
|---|---|---|---|---|---|
| 什么时候选定 | 运行时 | 运行时 | 运行时 | 运行时 | 编译时 |
| 占多大 | 每个对象多 8 字节 | 8 字节 | 32 或 48 字节，随标准库而定 | 16 字节 | 不占 |
| 能带数据吗 | 能，对象的成员 | 不能 | 能，拥有一份 | 能，只是借用 | 能 |
| 会申请内存吗 | 创建对象时 | 不会 | 数据大时会 | 不会 | 不会 |
| 每次调用 | 读两次内存再跳转 | 跳转一次 | 跳转一次 | 跳转一次 | 直接调用，能内联 |
| 能存起来以后用吗 | 能 | 能 | 能 | 不能，会悬垂 | 不能放进普通容器 |
| PyTorch 里的例子 | `Allocator` | `DeleterFnPtr` | 线程池的任务 | `TensorIterator::for_each` | `cpu_kernel` |

Table: 五种写法的对照

选的时候依次问自己：

1. 编译时就知道是谁，而且在内层循环里？用模板参数。
2. 只是当场调用几次？参数写 `c10::function_ref`。
3. 要存起来、以后或在别的线程里调用？用 `std::function`。
4. 不带数据、数量又很多？用函数指针。
5. 要变的是一组函数，或者希望别人能扩展？写一个带虚函数的基类，别忘了虚析构函数。

这五种写法有一个共同的限制：调用方必须知道函数的签名，同一个容器里的签名也必须一样。PyTorch 有几千个算子，签名各不相同，却要放进同一张表。[下篇](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)从这里开始，用到的就是 `function_ref` 的那两个指针。

**配套代码**：小例子在 [ai-learning-labs 的 `cpp-for-ai-infra/07-polymorphism-1/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/07-polymorphism-1)，`./run.sh` 编译、运行并核对输出。

## 七、自测

1. 创建 1000 个 `Circle` 对象，内存里有几个 vptr、几张 vtable？

   <details markdown="1"><summary>答案</summary>

   1000 个 vptr，每个对象一个；1 张 vtable，全类共用。

   </details>

2. `std::vector<Shape> v; v.push_back(Circle(1.0));`，`Shape` 有纯虚函数时会怎样？没有纯虚函数时呢？

   <details markdown="1"><summary>答案</summary>

   有纯虚函数时编译不过，抽象类不能创建对象。没有时能编译，但 `Circle` 的部分被切掉，之后调虚函数得到的都是 `Shape` 的版本。要放 `std::unique_ptr<Shape>`。

   </details>

3. 给 `at::Tensor` 加一个虚函数，会带来什么后果？

   <details markdown="1"><summary>答案</summary>

   每个 `Tensor` 从 8 字节变成 16 字节，按值传递和存放都变贵，所有依赖它大小的代码都要重新编译。会变的行为应该放在 `TensorImpl` 里。

   </details>

4. 下面的类有什么问题？

   ```cpp title="把 function_ref 存进成员"
   struct Button {
     c10::function_ref<void()> on_click;
   };
   Button make(int id) {
     auto handler = [id] { std::printf("%d\n", id); };
     return Button{handler};
   }
   ```

   <details markdown="1"><summary>答案</summary>

   `on_click` 指着局部变量 `handler`，`make` 返回后它就销毁了，再点按钮就是悬垂引用。要存起来的回调用 `std::function<void()>`。

   </details>

5. `cpu_kernel` 为什么不直接把 `op` 交给 `for_each`，让它对每个元素调一次？

   <details markdown="1"><summary>答案</summary>

   `for_each` 的参数是 `function_ref`，每次调用都要跳转，也没法内联和向量化。现在的写法是每块数据跳转一次，块内的循环里 `op` 直接展开。

   </details>

6. 把第五章的 `Circle` 误写成 `struct Circle : Printer<Square>`，能编译吗？

   <details markdown="1"><summary>答案</summary>

   能编译。但 `print()` 会把 `Circle` 当成 `Square` 来用，是未定义行为。常见的防范是把基类的构造函数设成 `private`，再写 `friend Derived;`，这样只有 `Derived` 自己能继承它，写错就编译不过。

   </details>

[^q0]: `allocate` 是虚函数。每个分配器对象开头有一个指针，指向所属类的函数表，调用时从表里取出 `allocate` 的地址再跳过去。详见[第二章](#二虚函数)。
[^q1]: `std::function` 把函数连同捕获的数据存一份，可以留着以后用，数据大时要申请内存；`function_ref` 只记两个指针，不拷贝，但只能当场用。详见[第四章](#四stdfunction-与-function_ref带数据的函数)。
[^q2]: 这叫 CRTP。基类通过模板参数知道了子类的类型，就能直接调用子类的函数，不需要虚函数表。详见[第五章](#五模板参数与-crtp编译时就知道是谁)。
[^q3]: 虚函数、函数指针、`std::function`、`function_ref` 都是把函数地址存起来，运行时取出再跳转；模板参数和 CRTP 在编译时就选好，可以内联，但不能放进同一个容器。详见[第六章](#六本文小结)。
