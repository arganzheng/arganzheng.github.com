---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（05）：对象与所有权（下）——RAII、智能指针与引用计数"
subtitle: "Objects and Ownership, Part 2: RAII, Smart Pointers and Reference Counting"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-11 18:00:00
updated: 2026-12-29
---

[上篇](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)讲了怎样判断手里有几份数据：`std::vector` 赋值会复制全部元素；`at::Tensor y = x;` 只复制句柄，`y` 和 `x` 指向同一个 `TensorImpl`，数据只有一份。

只有一份、却有两个使用者，就留下一个问题：谁来释放它？`x` 先不用了，不能释放，`y` 还在用；两个都不用了，又必须释放。这一篇接着讲主线的后一半，从这段代码开始：

```cpp title="哪一行释放了数据"
{
  at::Tensor x = at::ones({2, 3});
  at::Tensor y = x;
  x = at::Tensor();     // x 不要了
}                       // y 离开作用域
```

代码里没有 `delete`，也没有垃圾回收。但答案很确定：数据在右花括号那一行释放，不早也不晚。

用过 PyTorch 的人还碰到过另一个现象：Python 里 `del x` 了，`nvidia-smi` 看到的显存却没有降。

- 没有写 `delete`，谁来释放？[^q0]
- 几个使用者共享一个对象时，怎样知道最后一个走了？[^q1]
- PyTorch 为什么不用标准库的 `shared_ptr`，自己写了 `intrusive_ptr`？[^q2]

本文要回答的核心问题是：

> **一个 `Tensor` 的数据，在哪一行代码被真正释放？[^q3]**

## 一、总览

回答分三步。先看 C++ 怎样保证「该释放时一定释放」：把释放写进析构函数。再看几个使用者共享时，怎样用计数找出最后一个。最后沿着 `Tensor` 往下走到内存，看这两件事怎样一层层接起来。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：析构函数负责释放，计数决定何时释放，两者沿着持有链一路接到内存
flowchart TB
    C2["<b>析构函数与 RAII（第二章）</b><br/>• 离开作用域就运行析构函数<br/>• 抛异常也一样<br/>• 几个对象按什么顺序析构"]
    C3["<b>标准智能指针（第三章）</b><br/>• unique_ptr：一个所有者<br/>• shared_ptr：多个所有者，计数<br/>• weak_ptr：只看不拥有"]
    C4["<b>c10::intrusive_ptr（第四章）</b><br/>• 二十行写一个，再与 shared_ptr 对比<br/>• 计数放进对象里，句柄只有 8 字节<br/>• 真实的 retain_() 与 reset_()"]
    C5["<b>从 Tensor 到内存的持有链（第五章）</b><br/>• 四层结构，两级计数，一层层放手<br/>• 删除器决定最后一步做什么<br/>• del x 之后，显存为什么没降"]
    C6["<b>mini-c10：第一个 Tensor（第六章）</b><br/>• 把四层自己写一遍<br/>• 逐行看计数和释放"]
    C7["<b>裸指针互转、弱引用与空 Tensor（第七章，进阶）</b><br/>• release() 与 reclaim()<br/>• 用弱引用断开 autograd 里的环<br/>• 空的 Tensor 指向一个单例"]
    C2 -- "用在堆对象上" --> C3
    C3 -- "Tensor 拷贝太频繁，要更省" --> C4
    C4 -- "一层接一层" --> C5
    C5 -- "自己写一遍" --> C6
    C6 -.-> C7
    classDef base fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef torch fill:#fde7c8,stroke:#c98a00,color:#222
    classDef adv fill:#eceff1,stroke:#90a4ae,color:#222
    class C2,C3 base
    class C4,C5,C6 torch
    class C7 adv
```

**说明**：

- **析构函数与 RAII**：对象离开作用域时自动运行析构函数，把释放写在里面，就不会漏（[第二章](#二析构函数与-raii)）。
- **标准智能指针**：用析构函数管理堆上的对象，按「有几个所有者」分成三种（[第三章](#三标准智能指针)）。
- **`c10::intrusive_ptr`**：PyTorch 自己的共享指针，`Tensor` 里就是它（[第四章](#四c10intrusive_ptr把计数放进对象里)）。
- **持有链**：`Tensor`、`TensorImpl`、`StorageImpl` 到内存，一层放手，下一层才放手（[第五章](#五从-tensor-到内存的持有链)）。
- **mini-c10**：把上面的东西写成能运行的代码，逐行打印（[第六章](#六mini-c10第一个-tensor)）。
- **进阶**：跨语言边界和断开循环引用时才用到的部分（[第七章](#七裸指针互转弱引用与空-tensor进阶可先跳过)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 主线与章节安排 |
| 二 | 析构函数与 RAII | 异常时也会释放<br/>析构的顺序 |
| 三 | 标准智能指针 | `unique_ptr`、`shared_ptr`、`weak_ptr`<br/>怎么选 |
| 四 | `c10::intrusive_ptr` | 二十行的例子<br/>与 `shared_ptr` 对比<br/>真实源码 |
| 五 | 从 `Tensor` 到内存的持有链 | 四层结构<br/>删除器<br/>view 的计数<br/>显存为什么没降 |
| 六 | mini-c10：第一个 `Tensor` | 写一遍，逐行看计数 |
| 七 | 裸指针互转、弱引用与空 `Tensor`（进阶） | `release` / `reclaim`<br/>`weak_intrusive_ptr`<br/>`UndefinedTensorImpl`<br/>完整的减计数流程<br/>`c10::MaybeOwned` |
| 八 | 本文小结 | 核心问题的答案<br/>两篇合起来的总结、配套代码 |
| 九 | 自测 | 六道题 |

Table: 本文的章节安排

## 二、析构函数与 RAII

### 1. 离开作用域就释放

对象离开作用域时，析构函数立刻运行。不管是正常走到右花括号、中途 `return`，还是抛了异常，都一样。所以资源可以这样管：**在构造函数里获取，在析构函数里释放**。

```cpp title="ex01_raii.cpp"
struct Guard {
  const char* name;
  explicit Guard(const char* n) : name(n) { std::printf("acquire %s\n", name); }
  ~Guard()                                { std::printf("release %s\n", name); }
  Guard(const Guard&) = delete;             // 一份资源只能有一个 Guard
  Guard& operator=(const Guard&) = delete;
};

void work(bool fail) {
  Guard a("a");
  Guard b("b");
  if (fail) throw std::runtime_error("boom");
  std::printf("work done\n");
}

int main() {
  work(false);
  std::printf("--\n");
  try {
    work(true);
  } catch (const std::exception& e) {
    std::printf("caught %s\n", e.what());
  }
}
```

```text title="输出"
acquire a
acquire b
work done
release b
release a
--
acquire a
acquire b
release b
release a
caught boom
```

第二次调用中途抛了异常，`work done` 没有打印，两行 `release` 照样打印，而且在 `caught boom` 之前。异常离开 `work` 时，它的局部变量逐个析构，然后才进入 `catch`。

这种写法叫 **RAII**（Resource Acquisition Is Initialization，资源获取即初始化）。名字不好懂，意思就是上面那一句。把 `Guard` 里的打印换成别的成对操作，就是源码里常见的类型：

| 构造时 | 析构时 | 类型 |
|---|---|---|
| 接管一个堆对象 | `delete` 它 | `std::unique_ptr` |
| 计数加一 | 计数减一，归零就 `delete` | `std::shared_ptr`、`c10::intrusive_ptr` |
| 加锁 | 解锁 | `std::lock_guard` |
| 关闭梯度记录 | 恢复原来的设置 | `at::NoGradGuard` |

Table: 常见的 RAII 类型

> [!NOTE] Java 经验参照：try-with-resources
> `try (var g = …)` 也保证在块结束时调用 `close()`，效果和这里的局部变量相同。差别是它只管块头声明的资源：资源一旦成了某个对象的字段，或者放进集合，就要靠别人记得调 `close()`。C++ 的成员、容器元素都会随所有者一起析构，不需要再写一遍。
>
> 垃圾回收也帮不上显存的忙。Java 堆上只有一个几十字节的包装对象，回收器不知道它背后还有几个 GB 的显存。

### 2. 析构的顺序

一个对象里有多个成员时，析构按构造的反方向进行：先运行自己的析构函数体，再逆序析构各成员，最后轮到基类。

```cpp title="ex02_dtor_order.cpp"
struct Tag {
  const char* n;
  Tag(const char* s) : n(s) {}
  ~Tag() { std::printf("  member %s\n", n); }
};
struct Base            { Tag x{"x"};             ~Base()    { std::printf("~Base\n"); } };
struct Derived : Base  { Tag y{"y"}; Tag z{"z"}; ~Derived() { std::printf("~Derived\n"); } };

int main() { Derived d; }
```

```text title="输出"
~Derived
  member z
  member y
~Base
  member x
```

重要的是第二行起：**成员的析构是自动的，析构函数体里不用写。** 如果成员本身又会释放资源，释放就能一层层传下去。`TensorImpl` 和 `StorageImpl` 的析构函数体都是空的，靠的就是这一条，第五章会看到整条链。

## 三、标准智能指针

把 RAII 用在堆对象上，就是**智能指针**：一个小对象，析构时负责释放它指向的堆对象。用哪一种，取决于这个堆对象有几个所有者。

### 1. `std::unique_ptr`：一个所有者

```cpp title="ex03_unique.cpp"
void my_free(void* p) { std::printf("my_free\n"); std::free(p); }

int main() {
  std::unique_ptr<int> a = std::make_unique<int>(7);
  std::unique_ptr<int> b = std::move(a);
  std::printf("a is empty: %d, *b = %d\n", a == nullptr, *b);

  std::unique_ptr<void, void (*)(void*)> m(std::malloc(16), &my_free);
  std::printf("end of main\n");
}
```

```text title="输出"
a is empty: 1, *b = 7
end of main
my_free
```

`unique_ptr` 禁止拷贝，只能移动：移动之后，所有者从 `a` 换成 `b`。它和裸指针一样是 8 字节，也没有计数。默认用它，只有确实需要共享时才换别的。

`TensorImpl` 用它持有 autograd 需要的信息，每个 `TensorImpl` 有自己的一份，也可以没有：

```cpp title="c10/core/TensorImpl.h"
  std::unique_ptr<c10::AutogradMetaInterface> autograd_meta_ = nullptr;
```

#### 1.1 自定义删除器

例子里的 `m` 多了第二个模板参数。内存来自 `malloc`，不能用 `delete` 释放，所以要告诉它该调哪个函数，这个函数叫**删除器**。

`void (*)(void*)` 是一种函数指针类型：指向一个函数，它接收 `void*`，没有返回值。`my_free` 正好符合，`&my_free` 是它的地址。

**怎样释放，在分配的时候就定好，之后跟着指针走。** PyTorch 用这一点让同一个类型既能管 CPU 内存，也能管显存，第五章会用到。

### 2. `std::shared_ptr`：多个所有者

```cpp title="ex04_shared_weak.cpp（前半）"
struct Node {
  ~Node() { std::printf("~Node\n"); }
};

int main() {
  auto a = std::make_shared<Node>();
  std::printf("count = %ld\n", a.use_count());
  {
    auto b = a;
    std::printf("count = %ld\n", a.use_count());
  }
```

```text title="输出"
count = 1
count = 2
```

`shared_ptr` 用**引用计数**记住有几个所有者：拷贝加一，析构减一，减到零就释放对象。

计数放在哪里？`shared_ptr` 可以管理任何类型，不能要求对象里留位置，所以另外准备了一个**控制块**。每个 `shared_ptr` 存两个指针，一个指向对象，一个指向控制块：

![make_shared 的 shared_ptr 内存图：对象指针、控制块指针与一次分配](/img/in-post/cpp-objects-and-ownership-part-2-raii-and-reference-counting-shared-ptr.svg)

图中两个 `shared_ptr` 指向同一个 `Node`，所以 `strong = 2`。`weak` 是下一节 `weak_ptr` 的个数。

代价有三项：

- 一个 `shared_ptr` 占 16 字节，是裸指针的两倍。
- 用 `shared_ptr<T>(new T)` 创建时，控制块要单独分配一次内存。`make_shared` 会把两者放进同一次分配。
- 多线程可能同时增减计数，所以要用原子操作，比普通的加减慢。

普通程序不用在意这些。但 `Tensor` 是 PyTorch 里拷贝最频繁的对象，下一章会看到它怎样省下前两项。

### 3. `std::weak_ptr`：只看，不拥有

`weak_ptr` 也指向 `shared_ptr` 管理的对象，但不加计数。用之前先调 `lock()`：对象还在，就得到一个 `shared_ptr`；已经释放，就得到空指针。

```cpp title="ex04_shared_weak.cpp（后半）"
  std::weak_ptr<Node> w = a;
  std::printf("count = %ld, expired = %d\n", a.use_count(), w.expired());
  a.reset();
  std::printf("expired = %d, lock() is empty: %d\n", w.expired(), w.lock() == nullptr);
}
```

```text title="输出"
count = 1, expired = 0
~Node
expired = 1, lock() is empty: 1
```

它最重要的用途是打破**循环引用**：

```cpp title="ex05_cycle.cpp（节选）"
struct B;
struct A { std::shared_ptr<B> b; ~A() { std::printf("~A\n"); } };
struct B { std::shared_ptr<A> a; ~B() { std::printf("~B\n"); } };

struct D;
struct C { std::shared_ptr<D> d; ~C() { std::printf("~C\n"); } };
struct D { std::weak_ptr<C> c;   ~D() { std::printf("~D\n"); } };   // 反向用 weak_ptr
```

让 `A`、`B` 互相指向对方，`C`、`D` 也一样，然后离开作用域：

```text title="输出：A 和 B 的析构函数从未运行"
-- A and B are leaked
~C
~D
-- done
```

![两个对象互相持有时计数停在 1，永远不会释放；把反向的一条改成 weak_ptr，C 先归零，随后放掉 D](/img/in-post/cpp-objects-and-ownership-part-2-raii-and-reference-counting-cycle.svg)

引用计数只看「还有没有人指着我」，看不出两个对象互相指着、外面却已经没人用。所以设计互相引用的类型时，要选定一个方向是「拥有」，另一个方向用弱引用。

> [!NOTE] Java 经验参照：双向引用
> Java 按可达性回收，互相引用但外面够不着的对象照样会被回收，父子互指可以随便写。搬到 `shared_ptr` 上就是内存泄漏。

### 4. 怎么选

| 这个对象有几个所有者 | 用什么 | PyTorch 里的例子 |
|---|---|---|
| 一个 | `unique_ptr` | `TensorImpl` 持有 autograd 信息 |
| 多个，最后一个负责释放 | `shared_ptr` 或 `intrusive_ptr` | `Tensor` 持有 `TensorImpl` |
| 我只是看，不想延长它的寿命 | `weak_ptr` 或 `weak_intrusive_ptr` | 叶子 tensor 记录累加梯度的节点 |
| 不归我管，它一定比我活得久 | 裸指针或引用 | `StorageImpl` 里的 `Allocator*` |

Table: 按所有者的个数选智能指针

## 四、`c10::intrusive_ptr`：把计数放进对象里

### 1. 一个二十行的例子

`shared_ptr` 要多存一个指针，是因为计数在对象外面。如果对象里就有计数，一个指针就够了：

```cpp title="ex06_ref.cpp"
#include <cstdio>

struct Box { int v; int n = 0; };        // 数据，加一个计数

struct Ref {
  Box* p;
  Ref(Box* b) : p(b)         { ++p->n; }
  Ref(const Ref& o) : p(o.p) { ++p->n; }
  ~Ref() {
    if (--p->n == 0) { std::printf("delete %d\n", p->v); delete p; }
  }
};

int main() {
  Ref x(new Box{7});
  std::printf("n=%d\n", x.p->n);
  {
    Ref y = x;
    std::printf("n=%d\n", x.p->n);
  }
  std::printf("n=%d\n", x.p->n);
}
```

```text title="输出"
n=1
n=2
n=1
delete 7
```

![四步里 Box 的计数依次是 1、2、1、0，归零时 delete](/img/in-post/cpp-objects-and-ownership-part-2-raii-and-reference-counting-ref-count.svg)

规则只有两条：**拷贝加一；析构减一，减到零就 `delete`。** 后面的 `intrusive_ptr`、`Tensor`、`Storage` 都是这两条。

这个例子省掉了赋值运算符，写 `x = y` 会算错；它也不能给多个线程同时用。

### 2. 与 `shared_ptr` 对比

把计数放进对象里，叫**侵入式**引用计数：被管理的类型必须配合，留出计数的位置。PyTorch 的做法是让它继承一个基类 `c10::intrusive_ptr_target`，计数就在这个基类里。

![shared_ptr 与 intrusive_ptr 的内存布局对比](/img/in-post/cpp-objects-and-ownership-part-2-raii-and-reference-counting-shared-intrusive-layout.svg)

| | `shared_ptr` | `intrusive_ptr` |
|---|---|---|
| 句柄大小 | 16 字节 | 8 字节 |
| 计数在哪 | 控制块 | 对象里 |
| 只有一个裸指针 `T*`，能找到计数吗 | 一般不能 | 能，这样才方便把对象交给 Python 再接回来 |
| 能管理任何类型吗 | 能 | 只能管理继承了 `intrusive_ptr_target` 的类型 |
| 增减计数 | 原子操作 | 原子操作 |

Table: shared_ptr 与 intrusive_ptr 的区别

`TensorImpl` 的数量可以非常大。源码注释里有一笔账：

```cpp title="c10/core/TensorImpl.h 的注释"
// Struct size matters.  In some production systems at Facebook, we have
// 400M live tensors during a training run.  Do the math: every 64-bit
// word you add to Tensor is an extra 3.2 gigabytes in RAM.
```

### 3. 真实的 `retain_()` 与 `reset_()`

先看裁短的版本，只留增减计数，省去弱引用、Python 对象和调试断言：

```cpp title="c10/util/intrusive_ptr.h（裁短）"
  void retain_() noexcept {
    if (target_ != NullType::singleton()) {
      detail::atomic_combined_refcount_increment(
          target_->combined_refcount_, detail::kReferenceCountOne);
    }
  }

  static void reset_not_null_(TTarget* target) noexcept {
    auto combined_refcount = detail::atomic_combined_refcount_decrement(
        target->combined_refcount_, detail::kReferenceCountOne);
    uint32_t new_refcount = detail::refcount(combined_refcount);
    if (new_refcount == 0) {
      delete target;
    }
  }
```

和 `Ref` 逐项对应：

| `Ref` | `intrusive_ptr` |
|---|---|
| `Box* p` | `TTarget* target_` |
| `int n` | `std::atomic<uint64_t> combined_refcount_`，在基类里 |
| `++p->n` | `atomic_combined_refcount_increment` |
| `--p->n == 0` 就 `delete p` | `atomic_combined_refcount_decrement`，得到 0 就 `delete target` |
| 没有空指针 | 先比较 `NullType::singleton()`，空的不计数 |

Table: 玩具版 Ref 与真实 intrusive_ptr 的对应

拷贝、移动、析构也和上篇的 `Buffer` 一样，只是拷贝时不复制内容：

```cpp title="c10/util/intrusive_ptr.h（节选）"
  intrusive_ptr(intrusive_ptr&& rhs) noexcept : target_(rhs.target_) {
    rhs.target_ = NullType::singleton();
  }

  intrusive_ptr(const intrusive_ptr& rhs) noexcept : target_(rhs.target_) {
    retain_();
  }

  ~intrusive_ptr() noexcept {
    reset_();
  }
```

移动只搬指针，不碰计数，所以能移动的地方就省下一次加一和一次减一。

创建对象用 `c10::make_intrusive<T>(参数…)`，它 `new` 一个 `T`，把计数设成 1。不要自己 `new` 一个 `TensorImpl` 再到处传裸指针。

> [!NOTE] 函数参数为什么常写成 const 引用
> 按值传一个有名字的 `Tensor`，进函数加一，出函数减一，是两次原子操作。写成 `const Tensor&` 就都没有。

## 五、从 `Tensor` 到内存的持有链

### 1. 四层结构

```mermaid
%% 图：Tensor 的持有链：共享对象、独占释放上下文与非拥有指针
flowchart TB
    T["<b>at::Tensor</b><br/>(值类型，8 字节)"] -->|"intrusive_ptr&lt;TensorImpl&gt; impl_<br/>强引用，可多对一"| TI["<b>TensorImpl</b><br/>(堆，引用计数)"]
    TI -->|"Storage storage_<br/>(值类型，8 字节)"| S["Storage"]
    S -->|"intrusive_ptr&lt;StorageImpl&gt; storage_impl_<br/>强引用，可多对一"| SI["<b>StorageImpl</b><br/>(堆，引用计数)"]
    SI -->|"DataPtr data_ptr_<br/>独占"| DP["<b>DataPtr</b><br/>= UniqueVoidPtr + Device"]
    DP -->|"void* data_<br/>访问数据，不负责释放"| MEM["原始内存 / 显存"]
    DP -->|"unique_ptr&lt;void, DeleterFnPtr&gt; ctx_<br/>独占释放上下文"| CTX["<b>释放上下文</b><br/>可与 data_ 指向同一地址"]
    CTX -.->|"deleter(ctx)<br/>释放 / 归还内存"| MEM
    SI -.->|"Allocator* allocator_<br/>非拥有"| A["<b>Allocator</b><br/>(全局单例)"]
    A -->|"allocate() 返回"| DP
```

从上往下，每一层持有下一层：

| 层 | 是什么 | 有几份 |
|---|---|---|
| `Tensor` | 句柄，8 字节 | 想拷贝几个就几个 |
| `TensorImpl` | 形状、步长、dtype、autograd 信息 | 每个独立的 tensor 一份；每个 view 也有自己的一份 |
| `Storage` | 又一个 8 字节的句柄，按值放在 `TensorImpl` 里 | 每个 `TensorImpl` 一个 |
| `StorageImpl` | 一段内存的所有者 | 几个 view 共用一份 |
| `DataPtr` | 内存地址，加上怎样释放它 | 每个 `StorageImpl` 一个 |

Table: 持有链的每一层

分成 `TensorImpl` 和 `StorageImpl` 两层，是为了 view：`x.view({3, 2})` 的形状和 `x` 不同，数据却是同一份，所以形状放在上层，数据放在下层。

### 2. 每一层怎样放手

层与层之间没有一行手写的释放代码。`Tensor` 的析构是 `= default`，做的事就是析构成员 `impl_`。之后每一步都是「计数归零，`delete` 对象，对象的成员自动析构」：

```text title="最后一个 Tensor 析构时，依次发生的事（缩进表示由上一步触发）"
~Tensor()                      析构成员 impl_
  TensorImpl 的计数减一，归零：delete
    ~TensorImpl()              函数体是空的，析构成员 storage_
      StorageImpl 的计数减一，归零：delete
        ~StorageImpl()         函数体是空的，析构成员 data_ptr_
          ~DataPtr()           析构里面的 unique_ptr，调用删除器
            删除器             归还内存
```

中间任何一层的计数没有归零，就停在那里，下面的都不动。

### 3. `DataPtr`：释放的方法跟着数据走

`StorageImpl` 不知道内存是从哪来的，它只管 `DataPtr`。`DataPtr` 的核心是第三章见过的带删除器的 `unique_ptr`：

```cpp title="c10/util/UniqueVoidPtr.h（节选）"
using DeleterFnPtr = void (*)(void*);

class UniqueVoidPtr {
 private:
  // Lifetime tied to ctx_
  void* data_;
  std::unique_ptr<void, DeleterFnPtr> ctx_;
```

`data_` 是数据的地址，`ctx_` 是交给删除器的地址，多数时候两者相同。分开存，是因为有些内存是向别的框架借来的，归还时要交回的不是数据地址，而是对方的管理对象。

删除器由分配器填进去。所以分配函数返回的不是 `void*`，而是 `DataPtr`：

```cpp title="c10/core/CPUAllocator.cpp（节选）"
struct C10_API DefaultCPUAllocator final : at::Allocator {
  at::DataPtr allocate(size_t nbytes) override {
    void* data = nullptr;
    // ...
      data = c10::alloc_cpu(nbytes);
    // ...
    return {data, data, &ReportAndDelete, at::Device(at::DeviceType::CPU)};
  }
```

`{data, data, &ReportAndDelete, …}` 依次是数据地址、交给删除器的地址、删除器、设备。`ReportAndDelete` 里会调 `free_cpu`。

CUDA 分配器的写法一样，只是删除器不同：

```cpp title="c10/cuda/CUDACachingAllocator.cpp（节选）"
  DataPtr allocate(size_t size) override {
    // ...
    void* devPtr = nullptr;
    void (*deleteFunc)(void*) = &local_raw_delete;
    // ...
    return {devPtr, devPtr, deleteFunc, Device(DeviceType::CUDA, device)};
  }
```

`local_raw_delete` 把显存还给 PyTorch 自己的缓存池，**不还给驱动**。这就是 `del x` 之后 `nvidia-smi` 的数字没有降的一个常见原因：数据已经释放，这块显存可以给下一个 tensor 用，但仍然算在这个进程名下。`torch.cuda.empty_cache()` 才会把空闲的部分还给驱动。

### 4. 逐行看计数

拷贝句柄和创建 view，动的是不同的计数：

![x、y、v 三个 Tensor 的两级计数：拷贝只动 TensorImpl 的计数，view 新建一个 TensorImpl 并让 StorageImpl 的计数加一](/img/in-post/cpp-objects-and-ownership-part-2-raii-and-reference-counting-two-level-count.svg)

- `y = x`：只有 `x` 的 `TensorImpl` 加一，下面的 `StorageImpl` 不知道多了一个句柄。
- `v = x.view({3, 2})`：新建一个 `TensorImpl`，所以 `StorageImpl` 有了两个所有者。
- 建 view 时 `x` 的计数也加了一。autograd 要知道 `v` 是从谁来的，`v` 的 autograd 信息里存着一个 `Variable base_`，它就是一个 `Tensor`。

于是 `x`、`y` 都没了，只要 `v` 还在，数据就还在。

> [!NOTE] 推理模式下 view 不记录来源
> 在 `c10::InferenceMode` 里，autograd 不记录 view 的来源，没有 `base_`，建 view 时 `x` 的计数不变，仍是 2。`StorageImpl` 的计数照样是 2，所以「`v` 还在，数据就还在」不变。

三种常见操作的差别：

| 操作 | `TensorImpl` | `StorageImpl` | 改一方，另一方看得到什么 |
|---|---|---|---|
| `Tensor y = x;` | 共用 | 共用 | 全部：数据、形状 |
| `x.view(…)`、`x[0]`、`x.t()` | 新建 | 共用 | 数据；形状各自独立 |
| `x.clone()` | 新建 | 新建 | 都看不到 |

Table: 拷贝句柄、view 与 clone 各共用哪一层

### 5. `del x` 了，显存为什么没降

沿着持有链从上往下查，每一层都可能是原因：

1. **还有别的句柄**：另一个 Python 变量、列表或者闭包还引用着它。
2. **autograd 保存了它**：反向传播要用的中间结果，由计算图持有，图释放了才放手。
3. **还有 view 活着**：哪怕只是 `x[0]` 这样一小片，也会留住整块内存。
4. **已经释放，在缓存池里**：`torch.cuda.memory_allocated()` 降了，`torch.cuda.memory_reserved()` 没降，就是这种情况。

先看第 4 条的两个数字：`memory_allocated()` 没有降，再去查前三条。

在 C++ 里，可以直接问还有几个所有者：

| 写法 | 查什么 |
|---|---|
| `x.use_count()` | 有几个句柄指向这个 `TensorImpl` |
| `x.storage().use_count()` | 有几个 `TensorImpl` 共用这块内存；大于 1，多半是还有 view |
| `x.is_same(y)` | `x` 和 `y` 是不是同一个 `TensorImpl` |

Table: 在 C++ 里查谁还持有数据

### 6. 一次完整的创建

反过来看 `at::empty` 怎样把这条链搭起来：

```cpp title="aten/src/ATen/EmptyTensor.cpp 的 _empty_generic（节选）"
  auto storage_impl = c10::make_intrusive<StorageImpl>(
      c10::StorageImpl::use_byte_size_t(),
      size_bytes,
      allocator,
      /*resizeable=*/true);

  auto tensor = detail::make_tensor_base<TensorImpl>(
      std::move(storage_impl), ks, dtype);
  // ...
  return tensor;
```

1. 创建 `StorageImpl`。它的构造函数调用 `allocator->allocate(…)`，内存在这里申请，删除器也在这里定下。
2. 创建 `TensorImpl`，把 `storage_impl` 移进去。因为是移动，`StorageImpl` 的计数一直是 1。
3. `return tensor;` 按值返回局部变量，上篇讲过，不拷贝。

## 六、mini-c10：第一个 `Tensor`

现在把这条链自己写一遍。mini-c10 在上一步的库里加五个文件，每个都对应一个真实的类型：

| mini-c10 文件 | 对应的真实源码 | 写了什么 | 省掉了什么 |
|---|---|---|---|
| `util/intrusive_ptr.h` | `c10/util/intrusive_ptr.h` | 计数放在基类里<br/>拷贝、移动、赋值、析构<br/>`make_intrusive` | 原子计数、弱引用、Python 对象 |
| `core/Allocator.h` / `.cpp` | `c10/core/Allocator.h`<br/>`c10/util/UniqueVoidPtr.h`<br/>`c10/core/CPUAllocator.cpp` | `DataPtr` 与删除器<br/>一个分配函数 | 设备、`data` 与 `ctx` 的区分<br/>`Allocator` 接口类 |
| `core/StorageImpl.h` | `c10/core/StorageImpl.h` | 拥有一个 `DataPtr` | 改变大小 |
| `core/TensorImpl.h` | `c10/core/TensorImpl.h` | 形状、dtype，持有 `StorageImpl` | 步长、autograd、`Storage` 这层包装 |
| `core/Tensor.h` / `.cpp` | `aten/src/ATen/core/TensorBase.h`<br/>`aten/src/ATen/EmptyTensor.cpp` | 8 字节的句柄<br/>`empty()` | 算子方法、空 tensor 的单例 |

Table: mini-c10 的文件与真实源码的对应

### 1. `intrusive_ptr`：在 `Ref` 上补齐两样

相比第四章的 `Ref`，它补上了移动和赋值，并且改成模板，能管理任何继承了 `intrusive_ptr_target` 的类型。模板下一篇讲，这里把 `T` 当成 `TensorImpl` 来读就行：

```cpp title="minic10/util/intrusive_ptr.h（节选）"
template <class T>
class intrusive_ptr {
  T* target_ = nullptr;

  void retain() {
    if (target_) ++target_->refcount_;
  }
  void drop() {
    if (target_ && --target_->refcount_ == 0) delete target_;
    target_ = nullptr;
  }

 public:
  intrusive_ptr() = default;
  ~intrusive_ptr() { drop(); }

  // 拷贝：两个指针指向同一个对象，计数 +1
  intrusive_ptr(const intrusive_ptr& rhs) : target_(rhs.target_) { retain(); }
  // 移动：把指针搬过来，计数不变
  intrusive_ptr(intrusive_ptr&& rhs) noexcept : target_(rhs.target_) { rhs.target_ = nullptr; }
  // 赋值：参数按值传进来，已经拷贝或移动好了；交换之后，旧对象由 rhs 的析构函数放掉
  intrusive_ptr& operator=(intrusive_ptr rhs) noexcept {
    std::swap(target_, rhs.target_);
    return *this;
  }
```

### 2. `DataPtr`、`StorageImpl` 与 `TensorImpl`

`DataPtr` 包着一个带删除器的 `unique_ptr`，分配函数把删除器填进去：

```cpp title="minic10/core/Allocator.h 与 Allocator.cpp（节选）"
class DataPtr {
  std::unique_ptr<void, DeleterFn> ptr_;

 public:
  DataPtr(void* data, DeleterFn deleter) : ptr_(data, deleter) {}
  void* get() const { return ptr_.get(); }
};

DataPtr cpu_allocate(size_t nbytes) {
  std::printf("  malloc %zu bytes\n", nbytes);
  return DataPtr(std::malloc(nbytes), &cpu_free);
}
```

`StorageImpl` 拥有一个 `DataPtr`，`TensorImpl` 持有一个 `StorageImpl`。两个析构函数都只打印一行，释放由成员完成：

```cpp title="minic10/core/StorageImpl.h 与 TensorImpl.h（节选）"
class StorageImpl : public intrusive_ptr_target {
  DataPtr data_;
  size_t nbytes_;

 public:
  StorageImpl(DataPtr data, size_t nbytes) : data_(std::move(data)), nbytes_(nbytes) {}
  ~StorageImpl() override { std::printf("  ~StorageImpl\n"); }
  // ...
};

class TensorImpl : public intrusive_ptr_target {
  intrusive_ptr<StorageImpl> storage_;
  std::vector<int64_t> sizes_;
  ScalarType dtype_;

 public:
  TensorImpl(intrusive_ptr<StorageImpl> storage, std::vector<int64_t> sizes, ScalarType dtype)
      : storage_(std::move(storage)), sizes_(std::move(sizes)), dtype_(dtype) {}
  ~TensorImpl() override { std::printf("  ~TensorImpl\n"); }
  // ...
};
```

### 3. `Tensor` 与 `empty()`

`Tensor` 只有一个成员，拷贝、移动、析构一个都不用写：

```cpp title="minic10/core/Tensor.h 与 Tensor.cpp（节选）"
class Tensor {
  intrusive_ptr<TensorImpl> impl_;

 public:
  Tensor() = default;                  // 空句柄，不指向任何 TensorImpl
  explicit Tensor(intrusive_ptr<TensorImpl> impl) : impl_(std::move(impl)) {}
  // ...
};

Tensor empty(std::vector<int64_t> sizes, ScalarType dtype) {
  size_t nbytes = itemsize(dtype);
  for (int64_t s : sizes) nbytes *= static_cast<size_t>(s);
  auto storage = make_intrusive<StorageImpl>(cpu_allocate(nbytes), nbytes);
  return Tensor(make_intrusive<TensorImpl>(std::move(storage), std::move(sizes), dtype));
}
```

### 4. 逐行运行

`demo.cpp` 依次做五件事：创建、拷贝、在内层作用域再拷贝、清空、移动。

```cpp title="examples/demo.cpp（省去打印）"
  Tensor x = minic10::empty({2, 3}, minic10::ScalarType::Float);   // 1
  Tensor y = x;                                                    // 2
  {
    Tensor z = y;                                                  // 3
  }
  x = Tensor();                                                    // 4
  Tensor w = std::move(y);                                         // 5
}                                                                  // 6 main 返回
```

```text title="输出"
1. x = empty({2, 3})
  malloc 24 bytes
  use_count = 1
2. y = x
  use_count = 2, same impl = 1
  x[0] = 100
3. z = y, in an inner scope
  use_count = 3
  after the scope: use_count = 2
4. x = Tensor()
  use_count = 1
5. w = std::move(y)
  use_count = 1, y.defined() = 0
6. main returns
  ~TensorImpl
  ~StorageImpl
  free
```

第 2 步的 `x[0] = 100` 是通过 `y` 写进去的，`x` 也看得到。

{% include anim.html name="cpp-objects-and-ownership-part-2-raii-and-reference-counting-release-steps" title="demo 里三个句柄、两个引用计数与持有链析构顺序的逐步演示" %}

中间五步不管怎样拷贝、移动、赋值，变的都只是一个整数，内存只在第一步申请、最后一步归还。最后三行的顺序，就是第五章那条链：`TensorImpl`、`StorageImpl`、删除器。

把 `cpu_free` 换成归还显存的函数，其他代码一行都不用改。

## 七、裸指针互转、弱引用与空 `Tensor`（进阶，可先跳过）

回答「数据什么时候释放」，前面的内容已经够了。下面五节在读 kernel、绑定代码和 autograd 源码时会用到，可以到时候再回来看。

### 1. `release()` 与 `reclaim()`：把引用交给裸指针

C 接口和 Python 的 C API 只认裸指针，`intrusive_ptr` 要能变成裸指针传出去，再变回来：

![p 持有，计数 1；release 之后由裸指针 raw 负责，计数仍为 1；reclaim 之后由 q 负责，计数仍为 1](/img/in-post/cpp-objects-and-ownership-part-2-raii-and-reference-counting-release-reclaim.svg)

- `release()` 交出指针，计数不减，自己变空。
- `reclaim(raw)` 接回来，计数不加。

两者必须一一配对。漏掉 `reclaim` 会泄漏；对同一个裸指针 `reclaim` 两次，会释放两次。

> [!NOTE] 其他几种从裸指针恢复的方法
> - `reclaim_copy(p)`：裸指针继续负责它那一份，另外再加一，得到一个新的 `intrusive_ptr`。
> - `unsafe_reclaim_from_nonowning(p)`：手里的裸指针本来就不负责计数，加一得到一个新的 `intrusive_ptr`。要求对象此刻至少还有一个所有者。

### 2. `weak_intrusive_ptr`：断开 autograd 里的环

它和 `weak_ptr` 的用法一样，弱计数也存在对象里。autograd 里就有第三章那样的环：

```cpp title="torch/csrc/autograd/variable.h 的 AutogradMeta（节选）"
  Variable grad_;
  c10::intrusive_ptr<Node> grad_fn_;
  c10::weak_intrusive_ptr<Node> grad_accumulator_;
```

`grad_accumulator_` 是给叶子 tensor 累加梯度的节点，这个节点要持有 tensor，才能把梯度写进去。如果 tensor 也用强引用持有节点，两边就互相等着，谁也释放不了。所以 tensor 这一侧用弱引用。

`grad_fn_` 则是强引用：中间结果的反向节点，就靠输出它的 tensor 留住。

### 3. 空的 `Tensor` 指向一个单例

`Tensor t;` 没有指向任何数据，但它的 `impl_` 不是空指针，而是指向一个全局唯一的 `UndefinedTensorImpl`。`intrusive_ptr<TensorImpl, UndefinedTensorImpl>` 的第二个模板参数就是指定这件事：什么算「空」。

这样调用 `t.dim()` 不会访问空指针而崩溃。但要留意，它**不一定报错**：

| 对空 `Tensor` 调用 | 得到 |
|---|---|
| `t.defined()` | `false` |
| `t.dim()` | 1 |
| `t.sizes()` | `[0]` |
| `t.strides()` | 抛异常：`strides() called on an undefined Tensor` |

Table: 空 Tensor 的几个查询结果

`dim()` 和 `sizes()` 给出的结果看起来像一个长度为 0 的正常 tensor。源码注释也承认这不理想：

```cpp title="c10/core/UndefinedTensorImpl.cpp 的注释"
  // TODO: accessing the sizes on an undefined tensor is not meaningful
  // and should error too, but empirically it does not!
```

所以参数可能为空时，先查 `defined()`，再取形状。

### 4. `reset_()` 的完整流程

第四章的 `reset_not_null_()` 是裁短的。完整版还要处理三件事：弱引用、Python 对象，以及只有一个所有者时的快速路径。

强计数和弱计数放在同一个 64 位整数里，一次原子操作就能同时看到两个：

![combined_refcount_ 的位布局与 reset_() 各分支前后的取值](/img/in-post/cpp-ownership-combined-refcount-word.svg)

- 三格一组是同一个整数在某一时刻的取值，红字是这一步改动的部分。
- 只要强计数大于 0，弱计数就比 `weak_intrusive_ptr` 的个数多 1。所以没有弱引用时，它是 1。
- 最高位表示这个对象有没有 Python 包装，加减计数都不改它。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：reset_() 放掉一个强引用时的分支
flowchart TB
    S["~intrusive_ptr() 或 reset() 调用 reset_()"] --> N{"target_ 是<br/>NullType::singleton() 吗"}
    N -->|"是"| NOP["什么都不做"]
    N -->|"否"| U{"强计数与弱计数都是 1 吗<br/>is_uniquely_owned"}
    U -->|"是：唯一持有者"| F["<b>快速路径</b><br/>• 计数直接 store 成 0，不做原子减<br/>• delete target"]
    U -->|"否"| D["原子减：强计数 −1"]
    D --> Z{"减完后强计数为 0 吗"}
    Z -->|"否"| PYQ{"只剩 1 个强引用<br/>且有 Python 包装对象吗"}
    PYQ -->|"是"| DEC["<b>decref_pyobject()</b><br/>对象继续存活"]
    PYQ -->|"否"| KEEP["对象继续存活"]
    Z -->|"是"| W{"弱计数是 1 吗<br/>只剩强引用附带的那一个"}
    W -->|"是：没有弱引用"| DEL["delete target"]
    W -->|"否：还有 weak_intrusive_ptr"| RR["<b>release_resources_and_decrement_weakrefs_()</b><br/>• release_resources() 先放掉昂贵资源<br/>• 弱计数 −1，减到 0 才 delete target"]
```

**说明**：

- **还有弱引用时**：弱引用要查对象死了没有，对象本身暂时不能删。但几个 GB 的数据不能陪着等，所以先调 `release_resources()`：`TensorImpl` 在这里清空 `storage_`，`StorageImpl` 在这里清空 `data_ptr_`。
- **有 Python 包装时**：只剩 Python 那一个引用，就放掉 C++ 这边对 Python 对象的引用。两边怎样互相持有，[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)里讲。
- **原子操作的内存序**：代码里的 `std::memory_order_acquire` 等参数，[《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)里讲。

### 5. `c10::MaybeOwned`：可能拥有，可能只是借用

kernel 的可选参数，类型是 `const std::optional<Tensor>&`。函数里想统一当成 `const Tensor&` 来用，就要处理两种情况：给了，借用调用方的就行；没给，要自己造一个空的 `Tensor`。

都拷贝一份当然可以，但给了的时候，就多了一次计数加一、一次减一。`c10::MaybeOwned<Tensor>` 记着自己属于哪一种，借用时不碰计数：

```cpp title="aten/src/ATen/templates/TensorBody.h"
inline c10::MaybeOwned<Tensor> borrow_from_optional_tensor(
    const std::optional<Tensor>& opt) {
  return opt.has_value()
    ? c10::MaybeOwned<Tensor>::borrowed(*opt)
    : c10::MaybeOwned<Tensor>::owned(std::in_place);
}
```

很多 kernel 开头都有这样两行：

```cpp title="aten/src/ATen/native/Convolution.cpp（节选）"
  c10::MaybeOwned<Tensor> bias_maybe_owned = at::borrow_from_optional_tensor(bias_opt);
  const Tensor& bias = *bias_maybe_owned;
```

`*` 取出里面的 `Tensor`，之后用 `bias.defined()` 判断调用方给了没有。

借用的规则和引用一样：被借的 `Tensor` 要活得更久。所以能返回借用的方法，禁止在临时对象上调用：

```cpp title="aten/src/ATen/templates/TensorBody.h"
  c10::MaybeOwned<Tensor> expect_contiguous(MemoryFormat memory_format=MemoryFormat::Contiguous) && = delete;
```

末尾的 `&&` 表示「对象是临时的」，`= delete` 让这种调用编译失败。

## 八、本文小结

### 1. 本篇：数据在哪一行释放

回到核心问题：**一个 `Tensor` 的数据，在最后一个能找到它的句柄析构的那一行释放。**

开头的例子里，`x = at::Tensor();` 让计数从 2 变成 1，`y` 离开作用域时变成 0。`TensorImpl` 析构，它的成员放掉 `StorageImpl`，`StorageImpl` 的成员 `DataPtr` 调用删除器，内存归还，全部发生在右花括号那一行。

三条规则合起来就能推出来：

- 对象离开作用域，析构函数一定运行，成员跟着自动析构。
- 拷贝句柄加一，析构减一，减到零就 `delete`。
- 怎样归还内存，由分配时填进去的删除器决定。CUDA 的删除器还给缓存池，所以 `nvidia-smi` 的数字可能不降。

查「显存为什么没释放」，就沿着持有链问：还有句柄吗，计算图保存了吗，还有 view 吗，是不是在缓存池里。

自己写代码时，照这几条做：

1. 先用局部变量和成员，尽量不写 `new`。
2. 必须放在堆上，默认 `unique_ptr`；确实有多个所有者，才用计数。
3. 类里直接管着资源，就写析构函数，并处理好拷贝和移动。
4. 两个类型互相引用，选一边用弱引用。
5. 函数只是用一下 `Tensor`，参数写 `const Tensor&`；要留一份，按值接收再 `std::move`。

### 2. 两篇合起来：一份数据从创建到释放

**一份数据什么时候被复制，最后由谁释放？** 用一个 `Tensor` 从头走到尾：

1. **创建**：`at::Tensor x = at::ones({2, 3});`。`x` 是栈上的句柄，数据在堆上。函数按值返回，通常不拷贝也不移动（[上篇第五章](/cpp-objects-and-ownership-part-1-values-references-copy-move.html#五右值引用与移动)）。
2. **复制**：`at::Tensor y = x;`。复制做什么由类型定义，`Tensor` 只复制句柄，计数加一；`std::vector` 则复制全部元素（[上篇第四章](/cpp-objects-and-ownership-part-1-values-references-copy-move.html#四六大特殊成员函数)）。
3. **借用**：`f(x)`，参数是 `const at::Tensor&`。没有新的句柄，计数不变，但 `x` 要活得比借用者久（[上篇第三章](/cpp-objects-and-ownership-part-1-values-references-copy-move.html#三引用指针与-const)）。
4. **移动**：`z = std::move(y);`。句柄换了所有者，计数不变，`y` 变空（[上篇第五章](/cpp-objects-and-ownership-part-1-values-references-copy-move.html#五右值引用与移动)）。
5. **放手**：句柄离开作用域，析构函数一定运行，计数减一（[第二章](#二析构函数与-raii)、[第四章](#四c10intrusive_ptr把计数放进对象里)）。
6. **释放**：计数减到零，`TensorImpl`、`StorageImpl`、`DataPtr` 依次析构，删除器归还内存（[第五章](#五从-tensor-到内存的持有链)）。

读任何一段 C++ 代码，都可以依次问三句：这里是拷贝、引用还是移动？现在有几个所有者？最后一个所有者在哪一行离开？第一句用上篇回答，后两句用本篇回答。

**配套代码**：小例子在 [ai-learning-labs 的 `cpp-for-ai-infra/05-objects-and-ownership-2/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/05-objects-and-ownership-2)，第六章的 `Tensor` 在同一仓库的 `mini-c10/05-first-tensor/`。有 C++20 编译器的笔记本就能跑。

## 九、自测

1. `work(true)` 抛异常后，`Guard` 的析构函数在 `catch` 之前还是之后运行？

   <details markdown="1"><summary>答案</summary>

   之前。异常离开 `work` 时，先逐个析构它的局部变量，再进入 `catch`。

   </details>

2. 一个类的成员有 `std::unique_ptr<Foo>` 和 `std::vector<int>`，需要写析构函数吗？能拷贝吗？

   <details markdown="1"><summary>答案</summary>

   不需要，两个成员都会自己释放。不能拷贝，因为 `unique_ptr` 不能拷贝，编译器生成的拷贝构造也就是删除的；可以移动。

   </details>

3. 执行完下面的代码，`TensorImpl` 的计数是多少？

   ```cpp title="拷贝、移动、放进容器"
   at::Tensor a = at::ones({4});
   at::Tensor b = a;
   at::Tensor c = std::move(b);
   std::vector<at::Tensor> v;
   v.push_back(a);
   ```

   <details markdown="1"><summary>答案</summary>

   3。所有者是 `a`、`c` 和 `v[0]`。移动不改计数，`b` 已经空了。

   </details>

4. `big` 有 10 GB，执行 `Tensor small = big[0]; big = Tensor();` 之后，内存释放了吗？只想留下 `small` 该怎么写？

   <details markdown="1"><summary>答案</summary>

   没有。`small` 是 view，和 `big` 共用同一个 `StorageImpl`，10 GB 都留着。写成 `Tensor small = big[0].clone();`，它就有自己的一小块内存。

   </details>

5. 为什么 `Allocator::allocate()` 返回 `DataPtr`，而不是 `void*`？

   <details markdown="1"><summary>答案</summary>

   怎样释放要和内存放在一起。返回 `void*` 的话，拿到的人还得知道该调 `free` 还是别的函数。`DataPtr` 带着删除器，无论最后由谁释放，都会调对函数。

   </details>

6. 父节点用 `shared_ptr` 持有子节点，子节点也想访问父节点。子节点里应该存什么？

   <details markdown="1"><summary>答案</summary>

   存 `weak_ptr`，用时 `lock()`。如果能保证父节点一定活得更久，也可以存裸指针。存 `shared_ptr` 会形成环，两边都不释放。

   </details>

[^q0]: 析构函数。对象离开作用域时它一定运行，抛异常也不例外，把释放写在里面就不会漏；成员的析构又是自动的，所以能一层层传下去。详见[第二章](#二析构函数与-raii)。
[^q1]: 用引用计数。拷贝加一，析构减一，减到零的那一个负责释放。互相引用时计数不会归零，要把其中一边改成弱引用。详见[第三章](#三标准智能指针)。
[^q2]: 把计数放进对象里，句柄只有 8 字节，不需要控制块，从裸指针也能找到计数。代价是被管理的类型必须继承 `intrusive_ptr_target`。详见[第四章](#四c10intrusive_ptr把计数放进对象里)。
[^q3]: 在最后一个能找到它的句柄析构的那一行，view 和计算图里保存的也算。`TensorImpl`、`StorageImpl` 的计数依次归零，`DataPtr` 调用分配时填进去的删除器。详见[第五章](#五从-tensor-到内存的持有链)和[第八章](#八本文小结)。
