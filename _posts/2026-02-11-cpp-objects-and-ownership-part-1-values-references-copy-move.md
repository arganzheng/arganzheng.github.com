---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（04）：对象与所有权（上）——值、引用、拷贝与移动"
subtitle: "Objects and Ownership, Part 1: Values, References, Copy and Move"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-11 12:00:00
updated: 2026-12-29
---

先看两行 PyTorch 的 C++ 代码：

```cpp title="y 和 x 是什么关系"
at::Tensor y = x;
y.add_(1);          // 原地加 1。x 会变吗？
```

按 Java 的习惯，`y = x` 是让两个引用指向同一个对象，`x` 会变。换成标准库的类型：

```cpp title="同样的写法，换成 std::vector"
std::vector<int> y = x;
y[0] = 100;         // x[0] 不变
```

写法一样，结果相反：`Tensor` 会变，`vector` 不会。C++ 的 `=` 做什么，由类型自己定义。这带来几个问题：

- `=` 到底做了什么？什么时候会把数据整个复制一份？[^q0]
- 参数写 `T`、`const T&` 还是 `T&`，怎么选？[^q1]
- 函数按值返回一个 `Tensor`，会不会复制？`std::move` 又移动了什么？[^q2]

本文要回答的核心问题是：

> **`at::Tensor y = x;` 之后，`y` 和 `x` 是什么关系？[^q3]**

## 一、总览

### 1. 两篇的主线与分工

对象与所有权分上下两篇，合起来回答一个问题：**一份数据从创建到释放，中间什么时候被复制，最后由谁释放？**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：对象与所有权两篇的主线：先弄清手里有几份数据，再弄清共享的那一份由谁释放
flowchart TB
    subgraph UP["上篇：手里有几份数据？会用拷贝、引用、移动三种做法"]
        direction TB
        A1["<b>赋值会复制</b><br/>• 变量就是对象本身，赋值就是复制<br/>• 复制做什么，由类型定义<br/>• 类里管着内存时，默认的复制会出错"]
        A2["<b>不想复制，有两种办法</b><br/>• 引用：借用别人的对象，小心悬垂<br/>• 移动：把内容搬走，原来的变空"]
        A1 -- "数据大时，复制太贵" --> A2
    end
    subgraph DOWN["下篇：共享的那一份由谁释放？最后一个使用者"]
        direction TB
        B1["<b>离开作用域就释放</b><br/>• 释放写在析构函数里，抛异常也会执行<br/>• 只有一个所有者时，这就够了：unique_ptr"]
        B2["<b>最后一个使用者释放</b><br/>• 几个所有者共享，用引用计数：shared_ptr<br/>• PyTorch 的 intrusive_ptr 把计数放进对象"]
        B3["<b>从 Tensor 一路释放到内存</b><br/>• 四层结构，一层放手，下一层才放手<br/>• del x 之后，显存为什么没降"]
        B1 -- "所有者不止一个" --> B2
        B2 -- "用在 Tensor 上" --> B3
    end
    A2 -- "Tensor 拷贝时只复制句柄，数据成了共享的" --> B1
    classDef up fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef down fill:#fde7c8,stroke:#c98a00,color:#222
    class A1,A2 up
    class B1,B2,B3 down
```

| 篇 | 回答的问题 | 读完能做的事 |
|---|---|---|
| 上篇（本文） | `y = x` 之后有几份数据？ | 看一行代码，说出有没有拷贝；参数类型会选 |
| [下篇](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html) | 共享的数据在哪一行释放？ | 沿着持有链，查出显存为什么没有释放 |

Table: 对象与所有权两篇的分工

### 2. 本篇主线

C++ 的变量就是对象本身，不是指向对象的引用。这一条决定了后面的一切：既然是对象本身，赋值就要复制；不想复制，就用引用借来用；类里如果管着一块内存，复制就要格外小心；复制太贵时，还可以把内容搬走。本文按这个顺序讲。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：变量就是对象，所以赋值要复制；不想复制就借用；复制会出错的地方自己定义；复制太贵就搬走
flowchart TB
    subgraph USE["使用对象：什么时候会复制，不想复制怎样借用（第二、三章）"]
        direction TB
        C2["<b>栈、堆与值语义（第二章）</b><br/>• 栈和堆在内存里长什么样<br/>• 变量就是对象，赋值就是拷贝<br/>• 拷贝在哪里发生"]
        C3["<b>引用、指针与 const（第三章）</b><br/>• 三种传参方式怎么选<br/>• const 的位置<br/>• 三种悬垂"]
        C2 -- "不想每次都拷贝" --> C3
    end
    subgraph DEF["定义对象：自己写的类，怎样拷贝、怎样移动（第四、五章）"]
        direction TB
        C4["<b>六大特殊成员函数（第四章）</b><br/>• 编译器替你写的六个函数<br/>• 一次 double free<br/>• Rule of Zero 与 Rule of Five"]
        C5["<b>右值引用与移动（第五章）</b><br/>• std::move 只是类型转换<br/>• 真正搬走内容的是移动构造<br/>• 按值返回为什么不慢"]
        C4 -- "拷贝太贵，能不能移动" --> C5
    end
    C3 -- "类里管着内存，拷贝会错" --> C4
    classDef use fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef def fill:#fde7c8,stroke:#c98a00,color:#222
    class C2,C3 use
    class C4,C5 def
```

**说明**：

- **栈、堆与值语义**：对象放在内存的哪里，什么时候会多出一份（[第二章](#二栈堆与值语义)）。
- **引用、指针与 `const`**：不复制就能用别人的对象，但要保证它还活着（[第三章](#三引用指针与-const)）。
- **六大特殊成员函数**：拷贝、赋值、析构各做什么，写在类里；编译器给的默认版本什么时候是错的（[第四章](#四六大特殊成员函数)）。
- **右值引用与移动**：把资源从快要消失的对象里搬出来，不复制（[第五章](#五右值引用与移动)）。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 两篇的主线与分工<br/>本篇主线与章节安排 |
| 二 | 栈、堆与值语义 | 内存里长什么样<br/>变量就是对象<br/>拷贝在哪里发生 |
| 三 | 引用、指针与 `const` | 三种传参方式怎么选<br/>临时对象活多久<br/>`const` 的位置<br/>三种悬垂 |
| 四 | 六大特殊成员函数 | 一次 double free<br/>`= default` 与 `= delete`<br/>Rule of Zero 与 Rule of Five |
| 五 | 右值引用与移动 | 左值与右值<br/>`std::move`<br/>按值返回<br/>`noexcept`（进阶） |
| 六 | 本文小结 | 核心问题的答案、一张速查表、配套代码 |
| 七 | 自测 | 七道题 |

Table: 本文的章节安排

## 二、栈、堆与值语义

### 1. 内存里长什么样

程序运行时，对象放在两个地方：

- **栈**：放函数的参数和局部变量。每次函数调用占一段，叫**栈帧**。函数返回，整段作废。
- **堆**：用 `new` 申请，用 `delete` 归还。什么时候归还，由程序决定。

```cpp title="ex01_stack_heap.cpp（省去打印地址的一行）"
#include <cstdio>

struct Point { double x, y; };

int main() {
  Point p{1, 2};
  Point q = p;                  // 另一个对象，内容从 p 拷贝
  q.x = 3;
  Point* h = new Point{5, 6};   // 对象在堆上，h 自己在栈上
  std::printf("p.x=%g q.x=%g h->x=%g\n", p.x, q.x, h->x);
  delete h;
}
```

```text title="输出"
p.x=1 q.x=3 h->x=5
```

执行 `delete h` 之前，内存是这样的：

![栈帧里 p 和 q 是两个独立的 Point 对象，h 只存着一个地址；h 指向的 Point 在堆上](/img/in-post/cpp-objects-and-ownership-part-1-values-references-copy-move-stack-heap.svg)

- `p` 和 `q` 各有自己的 `x`、`y`。改 `q.x`，`p.x` 不变。
- `h` 是一个指针，自己在栈上，指向的对象在堆上。`delete h` 归还的是堆上的 `Point`，变量 `h` 还在，只是里面的地址已经不能用了。

> [!NOTE] Java 经验参照：变量里装的是什么
> Java 的对象都在堆上，变量里装的是引用，相当于图里的 `h`。C++ 的 `p`、`q` 没有对应物：变量自己就是那块内存。

### 2. 变量就是对象

声明一个变量，就创建了一个对象；离开它所在的花括号，对象就销毁。赋值和传参默认复制整个对象，两个变量之间没有隐藏的共享。这叫**值语义**。

字段也一样，直接嵌在外层对象里：

```cpp title="字段是对象本身，不是引用"
struct Line { Point a; Point b; };   // 一个 Line 占 32 字节：两个 Point 紧挨着
```

`Line` 里没有指针，创建它只需要一块连续的内存。Java 的 `Line` 则是三个对象，读 `line.a.x` 要多跳一次。

标准库的容器也是值：`std::vector<int> b = a;` 会把所有元素复制一份。照着 Java 的习惯随手写 `=`，可能就是一次大拷贝。

### 3. 拷贝在哪里发生

光看代码不容易看出哪里在拷贝，所以写一个会打印的类。它的第二个构造函数参数是 `const Tracer&`，叫**拷贝构造函数**：用一个已有的对象创建新对象时，就调用它。这里让它给名字加一撇，方便分辨：

```cpp title="ex02_tracer_copy.cpp"
#include <cstdio>
#include <string>

struct Tracer {
  std::string name;
  Tracer(std::string n) : name(n)              { std::printf("make    %s\n", name.c_str()); }
  Tracer(const Tracer& o) : name(o.name + "'") { std::printf("copy    %s\n", name.c_str()); }
  ~Tracer()                                    { std::printf("destroy %s\n", name.c_str()); }
};

void by_value(Tracer t)       { std::printf("  in by_value: %s\n", t.name.c_str()); }
void by_cref(const Tracer& t) { std::printf("  in by_cref: %s\n", t.name.c_str()); }

int main() {
  Tracer a("a");
  Tracer b = a;
  by_value(b);
  by_cref(b);
  std::printf("end of main\n");
}
```

输出的每一行对应 `main` 的哪一行：

| `main` 里的代码 | 输出 | 发生了什么 |
|---|---|---|
| `Tracer a("a");` | `make    a` | 创建 `a` |
| `Tracer b = a;` | `copy    a'` | 拷贝构造，多了一个对象 |
| `by_value(b);` | `copy    a''`<br/>`  in by_value: a''`<br/>`destroy a''` | 形参 `t` 是 `b` 的拷贝，函数返回时销毁 |
| `by_cref(b);` | `in by_cref: a'` | 没有拷贝，`t` 就是 `b` |
| `main` 结束 | `destroy a'`<br/>`destroy a` | 后创建的先销毁 |

Table: Tracer 例子逐行的输出

会拷贝的有四处：

```cpp title="四种会拷贝的写法"
T b = a;                            // 用 a 创建 b
void f(T t);        f(a);           // 按值传参
std::vector<T> v;   v.push_back(a); // 放进容器，容器里存的是另一份
T g();                              // 按值返回，通常被编译器省掉，第五章讲
```

不想拷贝，就要用引用。

## 三、引用、指针与 `const`

### 1. 三种传参方式怎么选

[《读 C++ 源码需要的语法》](/cpp-syntax-for-reading-source.html)讲过，`T&` 是别人的另一个名字，不产生新对象。函数要接收一个 `Tensor`，主要有三种写法：

| 参数写法 | 拷贝吗 | 能改调用方的对象吗 | 什么时候用 |
|---|---|---|---|
| `const T& t` | 不 | 不能 | **只读的输入，默认选它** |
| `T& t` | 不 | 能 | 要把结果写回调用方 |
| `T t` | 拷贝一份 | 不能，改的是副本 | `int`、`double` 这样的小类型；或者函数要自己留一份 |

Table: 三种传参方式的选择

总纲的 `scale_shift_cpu(const at::Tensor& x, double alpha, double beta)` 就是这样选的：`x` 只读，用 `const T&`；`alpha`、`beta` 只有 8 字节，直接按值传，引用也要传一个 8 字节的地址，并不更省。

还有两种写法各有专门用途：`T*` 用在「可能没有」的时候，因为引用不能为空，指针可以是 `nullptr`；`T&&` 只接收临时对象，第五章讲。

### 2. 临时对象能传给谁，活多久

#### 2.1 `T&` 不接收临时对象

没有名字的对象叫**临时对象**，比如 `f(x.contiguous())` 里 `x.contiguous()` 的返回值。它可以传给 `const T&`，不能传给 `T&`：

```cpp title="ex10_temporary_err.cpp"
void append(std::vector<int>& v) { v.push_back(1); }

int main() {
  append(std::vector<int>{});
}
```

```text title="clang++ 的报错"
ex10_temporary_err.cpp:6:3: error: no matching function for call to 'append'
ex10_temporary_err.cpp:3:6: note: candidate function not viable: expects an lvalue for 1st argument
```

`lvalue`（左值）可以先理解成「有名字的对象」。`T&` 表示要修改调用方的对象，临时对象用完就没了，改了也没人看得到，所以编译器直接拒绝。只读的话把参数改成 `const T&`，要改就先给它起个名字。

#### 2.2 临时对象活到分号

一般规则是：**临时对象活到这条语句的分号**。只有一个例外：用局部的 `const T&` 直接接住它，它就和这个引用活得一样久。

```cpp title="ex03_temporary.cpp"
struct N {
  int v = 7;
  ~N() { std::printf("destroy N\n"); }
};
struct Holder {
  const N& r;
  Holder(const N& n) : r(n) {}
};

void f(const N& n) { std::printf("in f: %d\n", n.v); }

int main() {
  f(N());                    // 临时对象活到这一行的分号
  std::printf("after f\n");
  {
    const N& r = N();        // 局部引用直接绑定：活到花括号结束
    std::printf("r.v = %d\n", r.v);
  }
  std::printf("after the scope\n");
  Holder h(N{});             // 经过构造函数的参数：只活到分号，h.r 从此悬垂
  std::printf("h is still here\n");
  (void)h;
}
```

```text title="输出"
in f: 7
destroy N
after f
r.v = 7
destroy N
after the scope
destroy N
h is still here
```

![三种写法里临时对象的寿命：传给函数时活到分号；局部引用直接接住时活到花括号结束；存进成员引用时只活到分号，之后 h.r 悬垂](/img/in-post/cpp-objects-and-ownership-part-1-values-references-copy-move-temporary.svg)

第三种最危险：`h` 还在，它的成员 `r` 引用的对象已经没了，编译器也没有提醒。**类的成员尽量不要用引用**，除非能保证被引用的对象活得更久。

### 3. `const` 的位置

`const` 写在不同的地方，限制的东西不同。读源码最常碰到四种。

#### 3.1 `const T*` 与 `T* const`

```cpp title="const 在 * 的左边和右边"
int x = 1, y = 2;

const int* p = &x;    // 不能通过 p 改 x；p 可以指向别处
p = &y;               // 可以
// *p = 5;            // 编译错误

int* const q = &x;    // q 不能再指向别处；可以通过 q 改 x
*q = 5;               // 可以
// q = &y;            // 编译错误
```

看 `const` 在 `*` 的哪一边：在左边，指向的内容不能改；在右边，指针自己不能改。源码里绝大多数是第一种，比如 `const float* in`，表示只读的输入数据。

`T const&` 和 `const T&` 完全相同，只是习惯不同，vLLM 里两种都有。

#### 3.2 成员函数后面的 `const`

写在参数列表后面，承诺这个函数不修改对象。手里只有 `const T&` 时，只能调用这样的函数：

```cpp title="TensorBase.h：只查询、不修改的函数都标了 const"
  bool defined() const {
    return impl_;
  }
```

忘了写会怎样，《读 C++ 源码需要的语法》里已经见过：`'this' argument to member function 'inc' has type 'const Counter', but function is not marked const`。看到这条报错，如果函数确实不改对象，就给它补上 `const`。

#### 3.3 `Tensor` 的 `const` 管不到数据

`const at::Tensor& x` 看起来只读，其实还是能改它的数据：

```cpp title="TensorBase.h：返回可写指针的函数也是 const"
  void* mutable_data_ptr() const {
    return this->unsafeGetTensorImpl()->mutable_data();
  }
```

`Tensor` 对象里只有一个指针。`const` 保护的是这个指针不能指向别处，指针指向的数据不归它管。这像 Java 的 `final Tensor x`：变量不能换对象，对象的内容照样能改。所以读 PyTorch 代码时，不能因为参数是 `const Tensor&` 就断定数据没被改。

`std::vector` 不同：通过 `const std::vector<int>&` 既不能加元素，也不能改元素，因为它把元素当成自己的一部分来保护。

### 4. 三种悬垂

引用和指针不会让对象活得更久。对象没了，它们就**悬垂**了，再去访问属于**未定义行为**：可能崩溃，可能读到旧值，也可能看起来正常。C++ 没有垃圾回收，这类问题要自己避免。

#### 4.1 返回局部变量的引用

```cpp title="local 在函数返回时已经销毁"
const std::string& bad() {
  std::string local = "hello";
  return local;
}
```

```text title="clang++ 的警告"
warning: reference to stack memory associated with local variable 'local' returned [-Wreturn-stack-address]
```

改法是按值返回，把 `const std::string&` 写成 `std::string`。第五章会看到，这样并不慢。

#### 4.2 成员引用了临时对象

就是第 2.2 节的 `Holder`。换成指针，或者存进容器、交给另一个线程，道理相同：存引用的人比对象活得久。

#### 4.3 `vector` 扩容之后，旧地址作废

```cpp title="ex04_vector_growth.cpp"
std::vector<int> v = {1, 2, 3};
int* first = &v[0];
v.push_back(4);                     // 放不下：换一块更大的内存，旧的那块释放
std::printf("size=%zu, moved=%d\n", v.size(), first != &v[0]);   // size=4, moved=1
```

![push_back 第 4 个元素时，vector 换到一块更大的内存，旧内存释放，first 仍然指着旧地址](/img/in-post/cpp-objects-and-ownership-part-1-values-references-copy-move-vector-growth.svg)

`v` 本身没有问题，出问题的是之前取出来的地址。所以拿到容器元素的指针或引用之后，不要再往容器里加东西；需要长期记住位置，就记下标。

> [!NOTE] 裸指针在现代 C++ 里表示什么
> 看到 `T*`，默认它只是借用，不负责释放。比如 `StorageImpl` 里有一个 `Allocator* allocator_`，分配器是全局的，谁也不拥有它。拥有关系用智能指针表示，下篇讲。
>
> 名字里带 `unsafe` 的方法，返回的也常是这样的裸指针。kernel 里常见的 `x.unsafeGetTensorImpl()` 就是：它绕过了引用计数，`x` 销毁后指针就失效。可以用它读写对象，不要 `delete`，也不要存起来。

## 四、六大特殊成员函数

### 1. 编译器替你写的六个函数

创建、拷贝、移动、销毁一个对象时，C++ 都会调用某个函数。你不写，编译器就按需生成：

```cpp title="六个特殊成员函数"
struct T {
  T();                              // 默认构造：T t;
  ~T();                             // 析构：对象销毁时
  T(const T& o);                    // 拷贝构造：T b = a;
  T& operator=(const T& o);         // 拷贝赋值：b = a;
  T(T&& o) noexcept;                // 移动构造：T b = std::move(a);
  T& operator=(T&& o) noexcept;     // 移动赋值：b = std::move(a);
};
```

`T b = a;` 和 `b = a;` 看着像，调用的函数不同：前者创建新对象，用拷贝构造；后者 `b` 已经存在，用拷贝赋值，还要先处理好 `b` 原来的内容。

编译器生成的版本很简单：对每个成员各做一遍同样的事。成员都是 `int`、`std::string`、`std::vector` 时，这样就是对的，因为 `string` 和 `vector` 知道怎样拷贝和释放自己。

> [!NOTE] Java 经验参照：为什么 Java 不需要这些
> Java 的 `=` 和传参只复制引用，不需要定义「拷贝一个对象」是什么意思，想要副本就自己调 `clone()`。C++ 的 `=` 会动到对象，每个类型都得回答拷贝和销毁时做什么。

### 2. 一次 double free

成员里有自己申请的内存时，默认的拷贝就错了：

```cpp title="ex05_double_free.cpp"
#include <cstdio>

struct Buffer {
  int* p;
  Buffer(int n) : p(new int[n]) { std::printf("new    %p\n", (void*)p); }
  ~Buffer()                     { std::printf("delete %p\n", (void*)p); std::fflush(stdout); delete[] p; }
};

int main() {
  Buffer a(4);
  Buffer b = a;
  std::printf("a.p=%p b.p=%p\n", (void*)a.p, (void*)b.p);
}
```

```text title="输出（地址每次不同）"
new    0x104c09c00
a.p=0x104c09c00 b.p=0x104c09c00
delete 0x104c09c00
delete 0x104c09c00
```

然后程序异常退出，退出码是 134。`Buffer b = a;` 把指针的值原样复制，于是两个对象指向同一块内存，析构时各释放一次：

![a.p 与 b.p 指向同一块堆内存；main 结束时 b 先释放一次，a 再释放同一个地址，程序中止](/img/in-post/cpp-objects-and-ownership-part-1-values-references-copy-move-double-free.svg)

这叫 **double free**。退出码 134 是 128 + 6，6 号信号 `SIGABRT` 表示程序主动中止：内存分配器发现同一个地址被释放了两次。

### 3. 自己定义拷贝

修法是写明拷贝 `Buffer` 是什么意思：另要一块内存，把内容复制过去。

```cpp title="ex06_buffer.cpp 的 Buffer"
struct Buffer {
  int* p;
  int n;

  explicit Buffer(int n_) : p(new int[n_]), n(n_)  { std::printf("new    %p\n", (void*)p); }
  ~Buffer()                                        { if (p) std::printf("delete %p\n", (void*)p); delete[] p; }

  // !ref buf-copy +3
  Buffer(const Buffer& o) : p(new int[o.n]), n(o.n) {     // 拷贝：另要一块内存，复制内容
    std::copy(o.p, o.p + n, p);
    std::printf("copy   %p -> %p\n", (void*)o.p, (void*)p);
  }
  // !ref buf-move +4
  Buffer(Buffer&& o) noexcept : p(o.p), n(o.n) {          // 移动：拿走内存，把对方清空
    o.p = nullptr;
    o.n = 0;
    std::printf("move   %p\n", (void*)p);
  }
  // !ref buf-assign +4
  Buffer& operator=(Buffer o) noexcept {                  // 赋值：两种都靠它
    std::swap(p, o.p);
    std::swap(n, o.n);
    return *this;
  }
};
```

[移动构造](#buf-move)第五章再讲，先看它的效果。每条语句之后，三个对象各持有哪块内存：

| 语句 | `a.p` | `b.p` | `c.p` | 打印 |
|---|---|---|---|---|
| `Buffer a(4);` | ① | | | `new ①` |
| `Buffer b = a;` | ① | ②（新的一块） | | `copy ① -> ②` |
| `Buffer c = std::move(a);` | 空 | ② | ①（从 `a` 拿来） | `move ①` |
| `b = c;` | 空 | ③（`c` 的拷贝） | ① | `copy ① -> ③`<br/>`delete ②` |
| `main` 结束 | | | | `delete ①`（`c`）<br/>`delete ③`（`b`） |

Table: 每条语句之后，三个 Buffer 各持有哪块内存（①②③ 代表三个地址）

任何时刻，每块内存都只有一个对象持有它，所以每块恰好释放一次。

[赋值](#buf-assign)的写法值得看一眼。参数 `o` 按值接收，`b = c;` 时先把 `c` 拷贝成 `o`，再把 `o` 和 `b` 的内容交换，函数返回时 `o` 销毁，顺便带走 `b` 原来的内存。这叫 **copy-and-swap**，PyTorch 的 `intrusive_ptr` 也这样写。

### 4. `= default` 与 `= delete`

除了自己写，还有两种声明：

- `= default`：就用编译器生成的那个版本。
- `= delete`：禁止。用到它的代码编译不过。

`at::Tensor` 的基类 `TensorBase` 用的是前者：

```cpp title="aten/src/ATen/core/TensorBase.h（节选）"
  TensorBase(const TensorBase&) = default;
  TensorBase(TensorBase&&) noexcept = default;
  ~TensorBase() noexcept = default;
  // ...
 protected:
  c10::intrusive_ptr<TensorImpl, UndefinedTensorImpl> impl_;
```

它只有一个成员 `impl_`，是一个会计数的指针。拷贝 `Tensor` 就是拷贝这个指针，指向的 `TensorImpl` 仍是同一个。这样的类型叫**句柄**：自己很小，真正的东西在别处。

`TensorImpl` 用的是后者：

```cpp title="c10/core/TensorImpl.h（节选）"
  TensorImpl(const TensorImpl&) = delete;
  TensorImpl& operator=(const TensorImpl&) = delete;
  TensorImpl(TensorImpl&&) = delete;
  TensorImpl& operator=(TensorImpl&&) = delete;
```

每个 `TensorImpl` 都是独一无二的，只能通过指针去用。

所以读一个陌生的类，先看它的拷贝构造：能拷贝的，是值或者句柄；`= delete` 的，要么是独占某个资源，要么是只该有一份的实体。

`std::unique_ptr` 也禁止拷贝。报错长这样：

```text title="std::unique_ptr<int> b = a; 的报错（clang++）"
error: call to implicitly-deleted copy constructor of 'std::unique_ptr<int>'
```

看到 `deleted copy constructor`，说明这个类型不许拷贝。要么借用它，要么用下一章的 `std::move` 交出去。

### 5. Rule of Zero 与 Rule of Five

- **Rule of Zero**：成员自己都会管理资源时，六个函数一个都不用写。绝大多数类应该是这样。`TensorBase` 写了 `= default`，效果和不写一样，只是表明这是有意的。
- **Rule of Five**：必须自己写析构函数时，说明这个类直接管着资源，那么拷贝构造、拷贝赋值、移动构造、移动赋值也都要考虑。只写析构，就会得到上面的 double free。

自己写了析构或拷贝之后，编译器也不再生成移动，`std::move` 会悄悄变成拷贝。这是 Rule of Five 要连移动一起考虑的另一个原因。

## 五、右值引用与移动

### 1. 左值与右值

拷贝一个 `Buffer` 要申请内存再复制内容。如果原来的对象反正要消失，直接把内存拿过来更划算。编译器用表达式的类别判断能不能拿：

- **左值**：有名字，后面还可能用到。比如变量 `a`。
- **右值**：没有名字的临时对象，或者用 `std::move` 标明不再需要的对象。

`T&&` 叫**右值引用**，只接收右值。写两个同名函数，就能看到编译器选了哪个：

```cpp title="ex07_overload.cpp（Tracer 多了一个移动构造函数，见下一节）"
void take(const Tracer&) { std::printf("  take(const Tracer&)\n"); }
void take(Tracer&&)      { std::printf("  take(Tracer&&)\n"); }

int main() {
  Tracer a("a");
  take(a);
  take(Tracer("tmp"));
  take(std::move(a));
  std::printf("a is still %s\n", a.name.c_str());
  Tracer b = std::move(a);
  std::printf("a is now %s\n", a.name.c_str());
}
```

```text title="输出（省去最后的析构）"
make    a
  take(const Tracer&)
make    tmp
  take(Tracer&&)
destroy tmp
  take(Tracer&&)
a is still a
move    a
a is now (empty)
```

### 2. `std::move` 只是类型转换

上面的输出里有一处容易看漏：`take(std::move(a))` 之后，`a` 还是原样。**`std::move` 什么都不移动**，它只是把 `a` 标成右值，相当于说「这个对象可以拿走」。`take` 没有拿，所以什么都没发生。

真正动手的是移动构造函数。`Tracer b = std::move(a);` 选中了它：

```cpp title="Tracer 的移动构造函数"
  Tracer(Tracer&& o) noexcept : name(std::move(o.name)) {
    o.name = "(empty)";
    std::printf("move    %s\n", name.c_str());
  }
```

换成第四章的 `Buffer`，拿走的就是一块内存：

![移动前内存归 a；移动构造把地址抄给 c，并把 a.p 置空；析构时 c 释放内存，a 是空的，什么都不做](/img/in-post/cpp-objects-and-ownership-part-1-values-references-copy-move-move.svg)

把 `a.p` 置空这一步不能少，否则又是 double free。

被移动过的对象仍然可以销毁、可以重新赋值，但**不要再读它的内容**。对 `Tensor` 来说，移动之后它是空的，`defined()` 返回 `false`。

`T b = 表达式;` 到底走哪条路，可以按下面的图判断：

```mermaid
%% 图：T b = 表达式 时，拷贝、移动与省略的选择
flowchart TB
    E["T b = 表达式"] --> Q1{"是哪一类"}
    Q1 -->|"有名字的变量 a"| CP["<b>拷贝构造</b><br/>a 不变"]
    Q1 -->|"std::move(a)"| Q3{"T 有移动构造吗"}
    Q3 -->|"有"| MV["<b>移动构造</b><br/>a 被清空"]
    Q3 -->|"没有"| CP
    Q1 -->|"临时对象、函数返回值"| EL["<b>什么都不调用</b><br/>直接在 b 的位置创建"]
```

### 3. 移动在 PyTorch 源码里的样子

#### 3.1 按值接收，再移进成员

```cpp title="c10/core/Storage.h"
  Storage(c10::intrusive_ptr<StorageImpl> ptr)
      : storage_impl_(std::move(ptr)) {}
```

`Storage` 要自己留一份 `ptr`，所以按值接收，再把这一份移进成员。调用方传有名字的变量，总共拷贝一次；传临时对象，一次都不拷贝。

#### 3.2 移走之后不能再用

```cpp title="c10/core/TensorImpl.cpp（节选）"
TensorImpl::TensorImpl(
    ImplType /*type*/,
    Storage&& storage,
    DispatchKeySet key_set,
    const caffe2::TypeMeta data_type)
    : storage_(std::move(storage)),
      numel_(0),
      data_type_(data_type),
      // !ref ti-dev
      device_opt_(storage_.device()),
```

[取设备的那一行](#ti-dev)用的是成员 `storage_`，带下划线。参数 `storage` 在上面已经被移走了，再读它就错了。两个名字只差一个下划线，这是真实代码里最容易犯的错。

这一行能这样写，还有一个前提：`storage_` 已经初始化好了。**成员按它们在类里声明的顺序初始化，和初始化列表里写的顺序无关。** `TensorImpl` 的类定义里，`storage_` 声明在 `device_opt_` 前面，所以没有问题。反过来就会读到没有初始化的成员：

```cpp title="end_ 先声明，所以先初始化，这时 begin_ 还没有值"
struct View {
  int end_;
  int begin_;
  View(int begin, int n) : begin_(begin), end_(begin_ + n) {}
};
```

```text title="clang++ -Wall 的警告（裁短）"
warning: field 'begin_' will be initialized after field 'end_' [-Wreorder-ctor]
warning: field 'begin_' is uninitialized when used here [-Wuninitialized]
```

打开 `-Wall` 就能看到。看到 `reorder` 这个词，把初始化列表改成和声明一样的顺序，再检查有没有用到后面的成员。

还有一点：参数写成 `Storage&& storage`，进了函数以后它有了名字，就是左值，所以移进成员时还要再写一次 `std::move`。这保证了没有写 `std::move` 的地方，对象不会被悄悄拿走。

#### 3.3 `explicit`：这里有代价，请写明

```cpp title="aten/src/ATen/templates/TensorBody.h"
  explicit Tensor(const TensorBase &base): TensorBase(base) {}
  /*implicit*/ Tensor(TensorBase &&base): TensorBase(std::move(base)) {}
```

只有一个参数的构造函数，默认可以被编译器自动用来做类型转换。`explicit` 禁止自动转换，必须写成 `Tensor(base)`。这里从 `const TensorBase&` 转换要让引用计数加一，所以要求写明；从右值转换只是搬一个指针，就允许自动进行。

### 4. 按值返回为什么不慢

```cpp title="ex08_return.cpp"
Tracer make()       { Tracer t("t1"); return t; }
Tracer make_moved() { Tracer t("t2"); return std::move(t); }

int main() {
  Tracer x = make();
  std::printf("--\n");
  Tracer y = make_moved();
  std::printf("--\n");
}
```

```text title="输出（省去最后的析构）"
make    t1
--
make    t2
move    t2
destroy (empty)
--
```

`make()` 只创建了一个对象，没有拷贝，也没有移动：编译器把 `t` 直接建在了 `x` 的位置上。这叫**返回值优化**。`make_moved()` 多写了 `std::move`，反而妨碍了它，多出一次移动和一次析构。编译器也会警告：`moving a local object in a return statement prevents copy elision`。

所以返回局部变量就写 `return t;`。各种写法的结果是：

```mermaid
%% 图：按值返回时 return 表达式的四种去向
flowchart TB
    R["return 表达式（函数按值返回 T）"] --> K1{"表达式是什么"}
    K1 -->|"临时对象：return T(...)、return f()"| RVO["<b>RVO</b><br/>标准保证，没有拷贝也没有移动"]
    K1 -->|"局部变量的名字：return t"| K2{"编译器能做 NRVO 吗"}
    K2 -->|"能"| NRVO["<b>NRVO</b><br/>t 直接建在调用方的位置，没有拷贝也没有移动"]
    K2 -->|"不能：如多个 return 返回不同的局部变量"| IM["<b>自动当作右值</b><br/>一次移动构造"]
    K1 -->|"return std::move(t)"| PM["<b>NRVO 被阻止</b><br/>一定是一次移动构造"]
    K1 -->|"不是局部变量：return *this"| CP2["<b>拷贝构造</b><br/>对 Tensor 是引用计数 +1"]
```

图里的 RVO 和 NRVO 都是返回值优化，后者多出的 N 是 named，指返回的是有名字的局部变量。

- `make()` 走的是 NRVO，`make_moved()` 走的是「NRVO 被阻止」。
- 返回局部变量，最差也只是移动一次。
- `return *this;` 不一样：`*this` 在函数返回后还要用，不能搬走，只能拷贝。

`scale_shift_cpu` 最后的 `return out;` 是返回局部变量，不碰数据，连引用计数都不用动。

`x.contiguous()` 是最后一种。已经连续时它返回 `*this`，拷贝的只是句柄，数据没有复制：

```cpp title="TensorBase.h：contiguous() 已经连续时返回 *this"
  TensorBase contiguous(MemoryFormat memory_format=MemoryFormat::Contiguous) const {
    if (is_contiguous_or_false(memory_format)) {
      return *this;
    } else {
      return __dispatch_contiguous(memory_format);
    }
  }
```

### 5. `noexcept` 与 `vector` 扩容（进阶，可先跳过）

移动构造函数后面都写着 `noexcept`，表示保证不抛异常。它影响性能：

```cpp title="ex09_noexcept.cpp（节选）"
struct Good {
  Good() {}
  Good(const Good&)     { std::printf("copy "); }
  Good(Good&&) noexcept { std::printf("move "); }
};
struct Bad {
  Bad() {}
  Bad(const Bad&) { std::printf("copy "); }
  Bad(Bad&&)      { std::printf("move "); }     // 少了 noexcept
};

template <class T>
void grow() {
  std::vector<T> v(2);
  v.reserve(4);            // 换一块更大的内存，两个旧元素要搬过去
  std::printf("\n");
}
```

```text title="grow<Good>() 与 grow<Bad>() 的输出"
move move 
copy copy 
```

`vector` 搬元素时，如果移动到一半抛出异常，旧内存里的元素已经被拿走一部分，恢复不了。所以只有保证不抛异常，它才用移动，否则退回拷贝。`push_back` 引起的扩容也一样，逐步过程如下：

{% include anim.html name="cpp-objects-and-ownership-part-1-values-references-copy-move-vector-grow-steps" title="vector 第三次 emplace_back 扩容 2 → 4 的逐步演示：Good 逐个移动并析构旧元素，Bad 先全部拷贝，拷贝抛异常时旧块原样（libstdc++ GCC 11.4.0）" %}

`std::vector<at::Tensor>` 很常见，`Tensor` 的移动标了 `noexcept`，扩容时就不用反复增减引用计数。自己写移动构造、移动赋值时，都加上 `noexcept`。

> [!NOTE] 函数后面的 & 和 &&
> `TensorBase` 里有 `TensorBase& operator=(const TensorBase&) && = delete;`。参数列表后面的 `&&` 表示只能在临时对象上调用，再加 `= delete`，意思就是禁止给临时对象赋值。所以 `x.contiguous() = y;` 编译不过，它多半是笔误。

## 六、本文小结

回到开头的问题：**`at::Tensor y = x;` 之后，`y` 和 `x` 是两个对象，但指向同一个 `TensorImpl`。**

- `=` 调用了 `Tensor` 的拷贝构造，它拷贝唯一的成员 `impl_`，也就是一个会计数的指针。
- 所以 `y.add_(1)` 改的数据，`x` 也看得到。`std::vector` 的拷贝构造复制全部元素，两边就互不影响。
- 想要一份独立的数据，要写 `x.clone()`。

读一行代码，判断有没有拷贝：

| 写法 | 发生什么 |
|---|---|
| `T b = a;`、`f(a)` 且参数是 `T` | 拷贝构造 |
| `const T& r = a;`、参数是 `const T&` | 不拷贝，借用 |
| `T b = std::move(a);` | 移动，`a` 被清空 |
| `T b = make();`、`return t;` | 通常不拷贝也不移动 |
| `b = a;`，`b` 已经存在 | 拷贝赋值，`b` 原来的内容被释放 |

Table: 各种写法有没有拷贝

还剩一个问题：`x` 和 `y` 共享一份数据，那么数据在哪一行释放？这是[下篇](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)的内容。

**配套代码**：本文的例子在 [ai-learning-labs 的 `cpp-for-ai-infra/04-objects-and-ownership-1/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/04-objects-and-ownership-1)，`./run.sh` 会逐个编译、运行并核对输出，有 C++20 编译器的笔记本就能跑。

## 七、自测

1. `std::vector<float> b = a;` 和 `at::Tensor b = a;`，之后修改 `b` 的第一个元素，`a` 会变吗？

   <details markdown="1"><summary>答案</summary>

   `vector` 不会，拷贝构造复制了全部元素。`Tensor` 会，拷贝的只是句柄，两个句柄指向同一个 `TensorImpl`。

   </details>

2. 函数要读一个很大的 `std::vector<int>`，不修改它。参数怎么写？如果要往里面加元素呢？

   <details markdown="1"><summary>答案</summary>

   只读用 `const std::vector<int>&`。要改调用方的那个对象，用 `std::vector<int>&`。写成 `std::vector<int>` 会拷贝全部元素，而且改的是副本。

   </details>

3. 第二章的例子里，把 `by_cref(const Tracer& t)` 的调用改成 `by_cref(Tracer("x"))`，会多打印哪几行？`x` 在哪里销毁？

   <details markdown="1"><summary>答案</summary>

   依次打印 `make    x`、`  in by_cref: x`、`destroy x`。没有 `copy`。临时对象活到这条语句的分号，所以函数返回之后、`end of main` 之前就销毁了。

   </details>

4. 下面的代码错在哪？

   ```cpp title="first 引用了容器里的元素"
   std::vector<std::string> names = {"a"};
   const std::string& first = names[0];
   names.push_back("b");
   std::printf("%s\n", first.c_str());
   ```

   <details markdown="1"><summary>答案</summary>

   `push_back` 可能引起扩容，元素搬到新内存，`first` 引用的旧元素已经销毁，再读就是未定义行为。把第二行改成 `std::string first = names[0];` 拷贝一份，或者在 `push_back` 之后再取。

   </details>

5. 一个类只写了构造函数和 `~File() { fclose(fp); }`，然后有人写了 `File b = a;`。会发生什么？怎样让这种代码编译不过？

   <details markdown="1"><summary>答案</summary>

   编译器生成的拷贝只复制了 `fp`，两个对象析构时各关闭一次同一个文件。声明 `File(const File&) = delete;` 和 `File& operator=(const File&) = delete;`，拷贝就会编译失败。

   </details>

6. `std::move(a);` 单独写成一行，`a` 会变空吗？

   <details markdown="1"><summary>答案</summary>

   不会。`std::move` 只做类型转换。要有移动构造或移动赋值接收它，`a` 的内容才会被拿走。

   </details>

7. `Tensor f() { Tensor out = at::ones({2}); return std::move(out); }` 能编译，结果也对。为什么还是应该写 `return out;`？

   <details markdown="1"><summary>答案</summary>

   `return out;` 让编译器把 `out` 直接建在调用方的位置，不需要移动。加了 `std::move`，就一定多一次移动和一次析构。

   </details>

[^q0]: `T b = a;` 调用 `T` 的拷贝构造函数，`b = a;` 调用拷贝赋值，做什么由类型定义。`std::vector` 会复制全部元素，`Tensor` 只复制一个指针。按值传参、放进容器也会拷贝。详见[第二章](#二栈堆与值语义)和[第四章](#四六大特殊成员函数)。
[^q1]: 只读用 `const T&`；要改调用方的对象用 `T&`；`int`、`double` 这样的小类型，或者函数要自己留一份时，用 `T`。详见[第三章](#三引用指针与-const)。
[^q2]: 返回局部变量通常既不拷贝也不移动，编译器把它直接建在接收方的位置。`std::move` 本身不移动任何东西，只是把对象标成可以拿走，真正搬走内容的是移动构造函数。详见[第五章](#五右值引用与移动)。
[^q3]: 两个 `Tensor` 对象，指向同一个 `TensorImpl`，数据共享。`Tensor` 是句柄，拷贝它只拷贝里面的计数指针。详见[第四章](#四六大特殊成员函数)和[第六章](#六本文小结)。
