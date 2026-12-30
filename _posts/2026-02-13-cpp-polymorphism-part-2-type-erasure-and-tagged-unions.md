---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（08）：多态（下）——类型擦除与带标签的联合体"
subtitle: "Polymorphism, Part 2: Type Erasure, Tagged Unions and the Dispatcher"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-13 18:00:00
updated: 2026-12-30
---

[上篇](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)讲了同一行调用怎样跑到不同的代码：把函数的地址存起来，调用时再取出来跳转；编译时就知道是谁，则交给模板。这些写法有一个共同的限制：同一个容器里，函数的签名必须一样。

这一篇接着解决留下的问题：签名不一样怎么办。PyTorch 的算子正是这样：

```cpp title="三个算子的 C++ 签名"
Tensor add(const Tensor& self, const Tensor& other, const Scalar& alpha);
Tensor relu(const Tensor& self);
Tensor sum(const Tensor& self, optional<ScalarType> dtype);
```

这样的算子有几千个，它们的实现都存在同一种类型里：

```cpp title="aten/src/ATen/core/boxing/KernelFunction.h 的数据成员（裁短）"
class TORCH_API KernelFunction final {
  // ...
  BoxedKernel boxed_kernel_func_;
  void* unboxed_kernel_func_;
  void* sym_unboxed_kernel_func_;
};
```

`KernelFunction` 不是模板，里面看不到任何签名。于是有这几个问题：

- 签名去了哪里？只剩一个 `void*`，怎么还能调用？[^q0]
- 为什么除了 unboxed，还要存一份 boxed？[^q1]
- `at::add(a, b)` 这一行，是怎样找到 CUDA 版本的？[^q2]

本文要回答的核心问题是：

> **几千个签名各不相同的算子，怎样放进同一张表，又怎样正确地调出来？[^q3]**

## 一、总览

先把函数的签名擦掉，让它们成为同一种类型，调用时再恢复。有的调用方也不知道签名，那就反过来，把参数也变成同一种类型。两件事都做到了，剩下的就是查表。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：本篇主线：先把函数装进同一种类型，再把参数装进同一种类型，最后查表
flowchart TB
    C2["<b>类型擦除：KernelFunction（第二章）</b><br/>• 签名各不相同，虚函数用不上<br/>• 存的时候擦掉签名，只留地址<br/>• 调用方报出签名，再转回去；报错了会怎样"]
    C3["<b>带标签的联合体：IValue（第三章）</b><br/>• 一个盒子，能装 Tensor、整数、浮点数……<br/>• 旁边记着现在装的是哪一种<br/>• 一共 16 字节"]
    C4["<b>boxed 调用：Stack（第四章）</b><br/>• 参数都装进盒子，排成一列<br/>• 所有 kernel 的签名变成一样<br/>• 一段代码就能处理所有算子"]
    C5["<b>分发表与 at::add 的完整链路（第五章）</b><br/>• 从参数算出 key<br/>• 每个算子两张表，用 key 查<br/>• 走完一次 at::add"]
    C6["<b>mini-c10 的 Dispatcher（第六章）</b><br/>• 盒子、KernelFunction、一张表<br/>• 注册 kernel，再从表里调用"]
    C2 -- "调用方不知道签名怎么办" --> C3
    C3 -- "盒子有了，用它传参" --> C4
    C4 -- "函数和参数都能统一，放进表里" --> C5
    C5 -- "自己写一遍" --> C6
    classDef base fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef key fill:#fde7c8,stroke:#c98a00,color:#222
    class C2,C3,C4 base
    class C5,C6 key
```

**说明**：

- **类型擦除**：和上篇的 `function_ref` 是同一个办法（[第二章](#二类型擦除kernelfunction)）。
- **带标签的联合体**：C++ 没有 `Object` 这样的公共基类，要自己做一个能装各种参数的盒子（[第三章](#三带标签的联合体ivalue)）。
- **boxed 调用**：解释器、fallback 这些通用代码用它，一段代码就能调所有算子（[第四章](#四boxed-调用stack)）。
- **分发表**：前面几样东西拼起来，走完一次 `at::add`（[第五章](#五分发表与-atadd-的完整链路)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 主线与章节安排 |
| 二 | 类型擦除 | 虚函数为什么不行<br/>二十行的例子<br/>签名写错了怎么办<br/>`KernelFunction` 的字段 |
| 三 | 带标签的联合体 | `union` 与标签<br/>`IValue` 的 16 字节<br/>`std::variant` |
| 四 | boxed 调用 | 参数压进 `Stack`<br/>自动生成包装函数<br/>两个方向的转换 |
| 五 | 分发表 | 从参数算 key<br/>两张表<br/>`at::add` 走一遍 |
| 六 | mini-c10 | 一个能用的 Dispatcher |
| 七 | 本文小结 | 核心问题的答案<br/>两篇合起来的总结、配套代码 |
| 八 | 自测 | 六道题 |

Table: 本文的章节安排

## 二、类型擦除：`KernelFunction`

### 1. 虚函数为什么不行

第一个想法是写一个基类 `Kernel`，每个算子的实现继承它。签名各不相同，那 `call` 就写成模板：

```cpp title="ex02_virtual_template_err.cpp"
struct Kernel {
  template <class R, class... A>
  virtual R call(A... args) = 0;
};
```

```text title="clang++ 的报错"
ex02_virtual_template_err.cpp:3:3: error: 'virtual' cannot be specified on member function templates
```

原因在上篇讲的函数表里：表有几格，编译这个类时就要定下来；而模板会为每种签名各生成一个函数，有多少个事先不知道。

`std::function` 也不行：`std::function<int(int,int)>` 和 `std::function<double(double)>` 是两种不同的类型，放不进同一个数组。

| 方案 | 能放进同一个数组 | 能保留各自的签名 |
|---|---|---|
| 带虚函数的基类 | 能 | 不能，虚函数的签名是固定的 |
| `std::function<R(A...)>` | 不能，每种签名是一种类型 | 能 |
| 只存地址，调用时转回去 | 能 | 能，由调用方报出签名 |

Table: 把签名不同的函数放进一张表的三个方案

### 2. 只存地址，调用时转回去

第三个方案二十行就能写完：

{% raw %}
```cpp title="ex01_slot.cpp"
#include <cstdio>

int    add(int a, int b) { return a + b; }
double half(double x)    { return x / 2; }

// !ref slot
struct Slot { void (*fn)(); };

template <class R, class... A>
R call(Slot s, A... args) {
  // !ref cast
  auto typed = reinterpret_cast<R (*)(A...)>(s.fn);
  return typed(args...);
}

int main() {
  // !ref store +1
  Slot table[2] = {{reinterpret_cast<void (*)()>(&add)},
                   {reinterpret_cast<void (*)()>(&half)}};
  // !ref use +1
  std::printf("%d\n", call<int, int, int>(table[0], 3, 4));
  std::printf("%g\n", call<double, double>(table[1], 3.0));
}
```
{% endraw %}

```text title="输出"
7
1.5
```

分三步看：

- [存](#store)：不管原来是什么签名，一律转成 `void (*)()`。这只是换一种类型来记同一个地址，函数本身没有变。所以两个函数能放进同一个 [`Slot`](#slot) 数组。
- [用](#use)：调用方写 `call<int, int, int>`，报出返回类型和参数类型。
- [转回去](#cast)：`call` 按报出的类型把地址转回 `int (*)(int, int)`，再正常调用。

![Slot 数组的两格只存地址，调用方给出签名后转回原来的类型](/img/in-post/cpp-polymorphism-part-2-type-erasure-and-tagged-unions-slot.svg)

所以签名没有消失，而是从表里挪到了调用方手里。C++ 允许函数指针这样转来转去，条件是**调用之前必须转回原来的类型**。

### 3. 报错了签名会怎样

写成 `call<double, double>(table[0], 3.0)`，照样能编译。`add` 从放整数参数的寄存器里取 `a` 和 `b`，而调用方把 `3.0` 放进了放浮点数的寄存器，结果是没有意义的数，也不会报错。

补救办法是存的时候顺手把签名记下来，调用时比一比：

```cpp title="ex03_checked_slot.cpp（节选）"
struct Slot {
  void (*fn)();
  const std::type_info* signature;               // 存进来的时候顺手记下签名
};

template <class R, class... A>
Slot make(R (*fn)(A...)) {                       // R 和 A 从参数推导出来
  return {reinterpret_cast<void (*)()>(fn), &typeid(R(A...))};
}

template <class R, class... A>
R call(Slot s, A... args) {
  if (*s.signature != typeid(R(A...))) throw std::runtime_error("wrong signature");
  return reinterpret_cast<R (*)(A...)>(s.fn)(args...);
}
```

```text title="先正确地调一次，再用 call&lt;double, double&gt; 调一次"
7
caught: wrong signature
```

`typeid(R(A...))` 得到一个代表这种类型的对象，两个类型相同就相等。

每次调用都比较有点浪费。PyTorch 把检查挪到只做一次的地方：同一个算子的各个 kernel 注册时互相比一次；调用方第一次拿到算子句柄时再比一次。之后的调用直接转换。

写自定义算子时，会遇到两种和签名有关的报错。

**各个 kernel 的签名不一致。** 同一个算子，CPU 版的参数写 `const Tensor&`，CUDA 版写 `Tensor`，在 Python 里看都一样，在 C++ 里是两种签名。加载时就会报错，两个 kernel 的签名、分发键和注册位置都列在里面：

```text title="aten/src/ATen/core/dispatch/OperatorEntry.cpp 里的报错格式"
Mismatch in kernel C++ signatures
  operator: <算子的声明>
  kernel 1: <签名>
    dispatch key: <键>
    <注册的位置>
  kernel 2: <签名>
    dispatch key: <键>
    <注册的位置>
```

**用了不支持的参数类型。** 签名里不能写 `int`、`float` 和 `const char*`，否则编译时就停在一条 `static_assert` 上：

| 算子声明里 | C++ 里要写 | 写错时的提示 |
|---|---|---|
| `int` | `int64_t` | `unsupported integral input type. Please use int64_t instead` |
| `float` | `double` | `unsupported input type: float. Please use double instead` |
| `str` | `std::string_view` 等 | `unsupported input type: const char*. Please use std::string_view instead` |

Table: 自定义算子的参数类型怎样对应

### 4. `KernelFunction` 的字段

回到开头的源码。`BoxedKernel` 里有两个指针，加上后面的，一共五个指针，40 字节：

![KernelFunction 的五个指针各占 8 字节，指向 kernel 对象和两个包装函数](/img/in-post/cpp-polymorphism-part-2-type-erasure-and-tagged-unions-kernel-function.svg)

| 字段 | 实际类型 | 做什么用 |
|---|---|---|
| `functor_` | `intrusive_ptr<OperatorKernel>` | 指向 kernel 对象。带数据的 lambda 就放在这里 |
| `boxed_kernel_func_` | `void(*)(OperatorKernel*, const OperatorHandle&, DispatchKeySet, Stack*)` | 不知道签名的调用方用，第四章讲 |
| `unboxed_kernel_func_` | `void*`，原来是 `Return(*)(OperatorKernel*, DispatchKeySet, Args...)` | 知道签名的调用方用 |

Table: KernelFunction 的三个主要字段

`OperatorKernel` 本身几乎是空的，只有一个虚析构函数。kernel 对象的真实类型各不相同，`functor_` 只知道它们都是 `OperatorKernel`；有了虚析构，计数归零时才能把真正的对象析构掉。这就是上篇第二章的规则：会通过基类指针删除的类，析构函数写 `virtual`。

剩下两个可以先不管：`sym_unboxed_kernel_func_` 给形状是符号的 kernel 用，`tokens_` 在注销 kernel 时用。

把它和上篇的 `FnRef` 对照着看：`functor_` 就是 `obj_`，`unboxed_kernel_func_` 就是 `call_`。区别是它拥有那个对象，而且函数指针的签名也擦掉了。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：KernelFunction 的类型擦除：注册时模板实例化两个适配函数并存下地址，调用时只剩三个字段
flowchart TB
    subgraph KF["KernelFunction：非模板，所有签名的 kernel 是同一种类型"]
        direction LR
        F1["<b>functor_</b><br/>intrusive_ptr&lt;OperatorKernel&gt;"]
        F2["<b>boxed_kernel_func_</b><br/>统一签名的函数指针"]
        F3["<b>unboxed_kernel_func_</b><br/>void*"]
    end
    R["<b>注册时：makeFromUnboxedFunctor<br/>&lt;KernelFunctor&gt;</b><br/>• 模板，知道 KernelFunctor 与 kernel 签名<br/>• 接管 KernelFunctor 对象，实例化两个适配函数"]
    OBJ["<b>KernelFunctor 对象</b><br/>堆上，继承 OperatorKernel"]
    W2["<b>make_boxed_from_unboxed_functor<br/>::call</b><br/>从 Stack 拆参数 → 调 KernelFunctor 对象<br/>→ 结果压回 Stack"]
    W1["<b>wrap_kernel_functor_unboxed_<br/>::call</b><br/>• 把第一个参数 static_cast 回 KernelFunctor*<br/>• 调它的 operator()"]
    F1 -->|"拥有"| OBJ
    F2 -->|"指向"| W2
    F3 -->|"调用时按 Args... cast 回原签名"| W1
    R --> W2
    R --> W1
```

调用时转回去的代码和 `ex01` 几乎一样：

```cpp title="aten/src/ATen/core/boxing/KernelFunction_impl.h"
template <class Return, class... Args>
inline Return callUnboxedKernelFunction(
    void* unboxed_kernel_func,
    OperatorKernel* functor,
    DispatchKeySet dispatchKeySet,
    Args&&... args) {
  using ActualSignature = Return(OperatorKernel*, DispatchKeySet, Args...);
  ActualSignature* func =
      reinterpret_cast<ActualSignature*>(unboxed_kernel_func);
  return (*func)(functor, dispatchKeySet, std::forward<Args>(args)...);
}
```

> [!NOTE] 少读两次内存
> 就算签名都一样，用虚函数也要慢一些：表里存对象的地址，调用时先读这个地址，再读对象里的 vptr，再读 vtable 里的那一格，然后跳转。`KernelFunction` 直接放在表里，函数地址就在格子中，读出来就能跳。两种写法最后都要跳转一次，差在前面的读取。

> [!NOTE] 进阶：编译时就知道的函数指针
> 注册时常见的 `TORCH_FN(add_cpu)`，把函数的地址放进了**类型**里，也就是当作非类型模板参数。这样生成的包装函数知道要调的是谁，可以把 `add_cpu` 直接内联进来，`functor_` 里也就没有东西要存了。如果传的是普通函数指针 `&add_cpu`，地址存在 `functor_` 指向的对象里，要多跳转一次。
>
> `m.impl` 也可以直接接一个 lambda。它捕获的变量会跟着放进 `functor_` 的对象里，一直留到这次注册撤销，所以不要按引用捕获局部变量。

## 三、带标签的联合体：`IValue`

### 1. 有的调用方不知道签名

`call<int, int, int>` 要求写代码的人知道签名。有些代码做不到：

- TorchScript 解释器：要调哪个算子，运行时读到才知道。
- Python 里的 `torch.ops.myops.foo(x, 2)`：C++ 这边只收到一串 Python 对象。
- 一段给所有算子共用的处理逻辑，比如共轭 tensor 的 fallback：先把参数里的共轭都算出来，再调原来的算子。

它们只能说「这里有一串参数，请调那个算子」。这就需要一种能装下任何参数的类型。Java 里现成的是 `Object`，C++ 要自己做。

### 2. `union` 加一个标签

`union` 的几个成员共用同一块内存，同一时刻只有一个有效：

```cpp title="ex04_union.cpp"
#include <cstdint>
#include <cstdio>

union Payload { int64_t i; double d; };          // i 和 d 用同一块 8 字节

enum class Tag { Int, Double };
struct Value {
  Tag tag;                                       // 记住现在存的是哪一种
  Payload payload;
};

void print(const Value& v) {
  switch (v.tag) {
    case Tag::Int:    std::printf("int %lld\n", static_cast<long long>(v.payload.i)); break;
    case Tag::Double: std::printf("double %g\n", v.payload.d); break;
  }
}

int main() {
  std::printf("sizeof(Payload)=%zu sizeof(Value)=%zu\n", sizeof(Payload), sizeof(Value));
  Value a{Tag::Int, {.i = 7}};
  Value b{Tag::Double, {.d = 1.5}};
  print(a);
  print(b);
}
```

```text title="输出"
sizeof(Payload)=8 sizeof(Value)=16
int 7
double 1.5
```

`union` 自己不知道哪个成员有效，所以旁边要放一个 `tag`，读之前先看它。两者合起来叫**带标签的联合体**（tagged union）。

`enum class` 是带作用域的枚举：必须写 `Tag::Int`，不会和别的 `Int` 冲突，也不会自动变成整数。名字后面还可以加冒号，指定它用哪种整数来存：`enum class ScalarType : int8_t` 只占 1 字节。

`print` 里的 `switch` 故意没有写 `default`。这样以后给 `Tag` 加了一种，却忘了在这里处理，编译器会警告少了一个分支；写了 `default` 就没有这个提醒了。

### 3. `IValue` 的 16 字节

`c10::IValue` 就是这个结构，只是种类多一些：

```cpp title="aten/src/ATen/core/ivalue.h（裁短）"
struct TORCH_API IValue final {
  enum class Tag : uint32_t { None, Tensor, Storage, Double, /* ... */ Int, /* ... */ String, /* ... */ };

  union Payload {
    union TriviallyCopyablePayload {
      int64_t as_int;
      double as_double;
      bool as_bool;
      // !ref ptr
      c10::intrusive_ptr_target* as_intrusive_ptr;
      // ...
    } u;
    // !ref tensor
    at::Tensor as_tensor;
    // ...
  };

  Payload payload;
  Tag tag{IValue::Tag::None};
};
```

- 整数、浮点数、布尔值直接放在 8 字节里，不申请内存。
- [`Tensor`](#tensor) 本来就是 8 字节，也直接放。
- 字符串、列表等放不下，就在堆上建一个带引用计数的对象，这里[存它的地址](#ptr)。

![IValue 的 16 字节布局与装入三种值时的内存](/img/in-post/cpp-polymorphism-part-2-type-erasure-and-tagged-unions-ivalue-layout.svg)

取值之前要先检查标签，这一步 `toTensor()`、`toInt()` 已经替你做了，类型不对就抛异常：

```cpp title="aten/src/ATen/core/ivalue_inl.h"
inline at::Tensor& IValue::toTensor() & {
  if (C10_UNLIKELY(!isTensor())) {
    reportToTensorTypeError();
  }
  return payload.as_tensor;
}
```

参数表后面的那个 `&`，说的是**盒子本身**要满足什么条件才调这个版本。同一个 `toTensor()` 有好几个版本，靠它区分。缩小成一个装字符串的盒子：

```cpp title="ex09_ref_qualifier.cpp"
#include <cstdio>
#include <string>
#include <utility>

struct Box {
  std::string s;
  // !ref lend
  std::string& get() &  { return s; }
  // !ref give
  std::string  get() && { return std::move(s); }
};

int main() {
  Box box{"a string that lives on the heap"};
  const std::string& r = box.get();                // 借
  // !ref copy
  std::string copy = box.get();
  std::printf("borrowed is box.s: %d, copy has %zu chars\n", &r == &box.s, copy.size());
  // !ref take
  std::string moved = std::move(box).get();
  std::printf("moved has %zu chars, box has %zu\n", moved.size(), box.s.size());
}
```

```text title="输出"
borrowed is box.s: 1, copy has 31 chars
moved has 31 chars, box has 0
```

- [`get() &`](#lend)：盒子有名字，以后还要用，就只借出里面的东西，返回引用。
- [`get() &&`](#give)：盒子是临时的，或者用 [`std::move`](#take) 说明不要了，就把里面的东西搬出来。搬完盒子就空了。
- [`std::string copy = box.get()`](#copy) 借到引用之后，又拷贝了一份。

放到 `IValue` 上，三种写法的差别是引用计数：

| 写法 | 拿到什么 | 引用计数 |
|---|---|---|
| `const at::Tensor& t = v.toTensor();` | 指着盒子里的那个 `Tensor` | 不变 |
| `at::Tensor t = v.toTensor();` | 一个新句柄 | 加一 |
| `at::Tensor t = std::move(v).toTensor();` | 从盒子里搬出来的句柄，`v` 变成 `None` | 不变 |

Table: 从 IValue 里取 Tensor 的三种写法

只在盒子还在的时候用一下，写第一种；要留下来、盒子又不再用，写第三种。

能装哪些类型，是在 `TORCH_FORALL_TAGS` 里一条条列出来的，v2.14.0 有 28 种。算子的参数类型只能从中选。

> [!NOTE] Java 经验参照：`Object` 与 `IValue`
> 两者都能装任何参数，但 `IValue` 不是基类。`Object` 靠继承，任何类都自动是它的子类，类型信息在每个对象的头里；`IValue` 靠列举，种类是固定的，类型信息在它自己的标签里。装一个整数，Java 要创建一个 `Integer` 对象，`IValue` 直接放进去。

> [!NOTE] 进阶：析构函数为什么是空的
> `union` 里放了 `at::Tensor` 这种有析构函数的成员，编译器就不知道销毁时该不该调它了，所以构造、拷贝、析构都要手写。`Payload` 的析构函数故意什么也不做，由外面的 `IValue` 看过标签再决定：是 `Tensor` 就析构它，是引用计数对象就减一，是整数就什么也不用做。
>
> 构造的时候也要自己来。`ivalue.h` 里的 `new (&payload.as_tensor) at::Tensor(std::move(t))` 看着像在申请内存，其实不是：`new` 后面括号里给了地址，就在这块**已有的内存**上构造对象，叫 placement new。

### 4. 标准库的版本：`std::variant`

自己维护标签很容易出错。标准库的 `std::variant` 把标签、构造和析构都管好了：

```cpp title="ex05_variant.cpp（节选）"
using Value = std::variant<int, double, std::string>;

void print(const Value& v) {
  if (const int* p = std::get_if<int>(&v)) std::printf("int %d\n", *p);
  if (const double* p = std::get_if<double>(&v)) std::printf("double %g\n", *p);
  if (const std::string* p = std::get_if<std::string>(&v)) std::printf("string %s\n", p->c_str());
}

int main() {
  Value v = 7;
  print(v);
  v = 1.5;                                       // 换一种类型，旧值先析构
  print(v);
  v = std::string("cpu");
  print(v);
  try {
    std::get<int>(v);
  } catch (const std::bad_variant_access&) {
    std::printf("bad_variant_access, index=%zu\n", v.index());
  }
}
```

```text title="输出"
int 7
double 1.5
string cpu
bad_variant_access, index=2
```

- `std::get_if<T>(&v)`：装的是 `T` 就返回它的地址，不是就返回空指针。
- `std::get<T>(v)`：装的不是 `T` 就抛异常。
- `v.index()`：现在是第几种，从 0 数起。这就是标签。

`print` 里一种类型写了一个 `if`。如果每种类型要做的事写出来都一样，可以用 `std::visit`，只写一遍：

```cpp title="ex10_visit.cpp"
#include <cstdio>
#include <variant>

using Number = std::variant<int, double>;

Number twice(const Number& v) {
  // !ref visit
  return std::visit([](auto x) -> Number { return x + x; }, v);
}

int main() {
  Number a = twice(3), b = twice(1.5);
  std::printf("index=%zu value=%d\n", a.index(), std::get<int>(a));
  std::printf("index=%zu value=%g\n", b.index(), std::get<double>(b));
}
```

```text title="输出"
index=0 value=6
index=1 value=3
```

- [`std::visit(f, v)`](#visit)：看一眼标签，把里面的值取出来交给 `f`。装的是 `int`，`x` 就是 `int`；装的是 `double`，`x` 就是 `double`。
- `[](auto x)`：参数写 `auto` 的 lambda，相当于一个模板。编译器为 `int` 和 `double` 各生成一份，运行时按标签选一份。
- `-> Number`：两份代码的结果类型不同，必须写明统一返回 `Number`。

vLLM 用它描述数据类型的取值范围。整数类型的最大值要用 `int64_t` 存，浮点类型的要用 `double` 存，合起来就是一个 `variant`：

```cpp title="vLLM csrc/core/scalar_type.hpp"
constexpr std::variant<int64_t, double> max() const {
  return std::visit(
      [this](auto x) -> std::variant<int64_t, double> { return {x - bias}; },
      _raw_max());
}
```

`_raw_max()` 返回的是哪一种，就按哪一种减去 `bias`，再装回去。

自己写新代码时用它就好。`IValue` 没有用，是因为它种类多、使用频繁，需要自己控制每种类型怎样拷贝和销毁。第六章的 mini-c10 用的是 `std::variant`。

## 四、boxed 调用：`Stack`

### 1. 参数都压进 `Stack`

有了盒子，参数就能排成一列。约定很简单：**调用前，参数按顺序压进去；调用后，参数没了，换成返回值。**

```cpp title="ex06_stack.cpp"
#include <cstdio>
#include <variant>
#include <vector>

using IValue = std::variant<int, double>;
using Stack = std::vector<IValue>;

int    add(int a, int b) { return a + b; }
double half(double x)    { return x / 2; }

void add_boxed(Stack& s) {
  int b = std::get<int>(s.back()); s.pop_back();   // 后压入的先弹出
  int a = std::get<int>(s.back()); s.pop_back();
  s.push_back(add(a, b));
}
void half_boxed(Stack& s) {
  double x = std::get<double>(s.back()); s.pop_back();
  s.push_back(half(x));
}

int main() {
  void (*table[2])(Stack&) = {&add_boxed, &half_boxed};   // 签名统一，不需要 cast
  Stack s{3, 4};
  table[0](s);
  std::printf("size=%zu top=%d\n", s.size(), std::get<int>(s.back()));
}
```

```text title="输出"
size=1 top=7
```

![Stack 从 3、4 变成空，再变成 7](/img/in-post/cpp-polymorphism-part-2-type-erasure-and-tagged-unions-stack.svg)

`add` 和 `half` 签名不同，`add_boxed` 和 `half_boxed` 却完全一样，都是 `void(Stack&)`。调用方只要会往 `Stack` 里压参数，就能调任何一个。

两种调用方式的名字由此而来：

- **unboxed**：按原来的签名直接传参。快，但调用方要知道签名。
- **boxed**：参数装进 `IValue` 盒子，压进 `Stack`。慢一些，但一种签名走天下。

PyTorch 里 `Stack` 的定义也只有一行：`using Stack = std::vector<IValue>;`。

### 2. 包装函数不用手写

`add_boxed` 里的代码是有规律的：按参数类型从后往前取，调用，压回结果。写成模板，每种签名就能自动生成一份：

```cpp title="ex07_auto_boxed.cpp（节选）"
using AnyFn = void (*)();

// 为每种两个参数的签名生成一份；编译时记住了 R、A、B
template <class R, class A, class B>
void boxed2(AnyFn fn, Stack& s) {
  B b = std::get<B>(s.back()); s.pop_back();
  A a = std::get<A>(s.back()); s.pop_back();
  s.push_back(reinterpret_cast<R (*)(A, B)>(fn)(a, b));
}

struct Slot {
  AnyFn fn;                                      // 知道签名的人用
  void (*boxed)(AnyFn, Stack&);                  // 不知道签名的人用
};
template <class R, class A, class B>
Slot make(R (*fn)(A, B)) {
  return {reinterpret_cast<AnyFn>(fn), &boxed2<R, A, B>};
}

int    add(int a, int b)       { return a + b; }
double scale(double x, int k)  { return x * k; }

int main() {
  Slot table[2] = {make(&add), make(&scale)};
  Stack s{3, 4};
  table[0].boxed(table[0].fn, s);
  std::printf("%d\n", std::get<int>(s.back()));
  Stack t{1.5, 2};
  table[1].boxed(table[1].fn, t);
  std::printf("%g\n", std::get<double>(t.back()));
}
```

```text title="输出"
7
3
```

`make(&add)` 执行时，编译器知道 `R`、`A`、`B` 都是 `int`，于是生成 `boxed2<int, int, int>` 并存下它的地址。之后 `Slot` 里看不到签名，但这个函数记得。

现在 `Slot` 里有两个入口，一个给知道签名的人，一个给不知道的人。`KernelFunction` 的 `unboxed_kernel_func_` 和 `boxed_kernel_func_` 就是这两个。

### 3. PyTorch 里两个方向的转换

算子的作者可能写 unboxed 的 kernel，也可能写 boxed 的；调用方也有两种。四种组合都要能用：

| 注册的 kernel ＼ 调用方式 | unboxed：`at::foo(x)` | boxed：解释器、fallback、`torch.ops.*` |
|---|---|---|
| unboxed：普通 C++ 函数 | 直接调 | 从 `Stack` 取出参数，调 kernel，压回结果 |
| boxed：Python 写的算子、通用 fallback | 先把参数装进 `Stack`，再调 | 直接调 |

Table: 注册方式与调用方式的四种组合

对角线上的两格没有额外开销，另外两格各需要一次转换。

**boxed 调用，kernel 是 unboxed。** 转换函数在注册时自动生成，就是 `boxed2` 的通用版：

```cpp title="aten/src/ATen/core/boxing/impl/make_boxed_from_unboxed_functor.h（裁短）"
template <class KernelFunctor, bool AllowDeprecatedTypes>
struct make_boxed_from_unboxed_functor final {
  static void call(OperatorKernel* functor, const OperatorHandle&,
                   DispatchKeySet dispatchKeySet, Stack* stack) {
    // ... ReturnType_、num_inputs 都从 KernelFunctor 的签名算出来
    ReturnType_ output = call_functor_with_args_from_stack<
        // !ref run
        KernelFunctor, AllowDeprecatedTypes>(functor, dispatchKeySet, stack);
    // !ref drop
    torch::jit::drop(*stack, num_inputs);
    push_outputs<ReturnType_, AllowDeprecatedTypes>::call(
        // !ref push
        std::move(output), stack);
  }
};
```

和 `boxed2` 有一处不同：它[先运行 kernel](#run)，[再弹出参数](#drop)，[最后压入结果](#push)。因为 kernel 的参数是 `const Tensor&`，直接指着 `Stack` 里的盒子，运行期间不能弹掉。

**unboxed 调用，kernel 是 boxed。** 调用时临时建一个 `Stack`：

```cpp title="aten/src/ATen/core/boxing/impl/boxing.h（裁短）"
static Result call(const BoxedKernel& boxed_kernel_func, const OperatorHandle& opHandle,
                   DispatchKeySet dispatchKeySet, Args... args) {
  torch::jit::Stack stack = boxArgs<Args...>(std::forward<Args>(args)...);
  boxed_kernel_func.callBoxed(opHandle, dispatchKeySet, &stack);
  return PopResult<Result>::call(stack);
}
```

以 `add.Tensor(self, other, alpha)` 为例，两个方向上 `Stack` 的变化：

| 方向 | 步骤 | `Stack` 的内容（栈顶在右） |
|---|---|---|
| boxed 调用 unboxed 的 kernel | 进入 | `[…, self, other, alpha]`，调用方已经压好 |
| ^^ | 运行 kernel | 不变，kernel 的参数直接引用盒子里的 `Tensor` |
| ^^ | 弹出参数 | `[…]`，返回值在局部变量 `output` 里 |
| ^^ | 压入结果 | `[…, result]` |
| unboxed 调用 boxed 的 kernel | 装箱 | `[self, other, alpha]`，新建一个 `vector`，申请一次内存 |
| ^^ | 调用 | `[result]`，kernel 自己弹参数、压结果 |
| ^^ | 取回 | 栈顶转成 `Result` 返回，`Stack` 销毁 |

Table: 两个方向的转换里 Stack 的变化

{% include anim.html name="cpp-polymorphism-part-2-type-erasure-and-tagged-unions-boxed-stack-steps" title="add.Tensor 两个方向的装箱 / 拆箱里 Stack 的逐步演示（演示值 self = [1, 2]、other = [10, 20]、alpha = 1）" %}

### 4. 一段代码处理所有算子

boxed 真正的用处在通用代码上。共轭 tensor 的 fallback 只写了一份，对所有算子生效：

```cpp title="aten/src/ATen/ConjugateFallback.cpp（裁短）"
static void conjugateFallback(const c10::OperatorHandle& op, DispatchKeySet dispatch_keys, torch::jit::Stack* stack) {
  ConjFallback object;
  object.fallback_impl(op, dispatch_keys, stack);
}

TORCH_LIBRARY_IMPL(_, Conjugate, m) {
  m.fallback(torch::CppFunction::makeFromBoxedFunction<&conjugateFallback>());
}
```

- `TORCH_LIBRARY_IMPL` 的第一个参数写成 `_`，表示不限命名空间，对所有库的算子都有效。
- `m.fallback`：凡是没有专门为 `Conjugate` 这个键注册过 kernel 的算子，都用它。

它遍历 `stack`，把其中标记了共轭的 `Tensor` 换成算好的，再调原来的算子。全程不需要知道这个算子有几个参数。

> [!NOTE] Java 经验参照：反射调用
> boxed 调用相当于 `Method.invoke(obj, Object... args)`：参数放进数组，类型运行时才检查。区别是 Java 的任何方法天生就能这样调，由 JVM 负责转换；C++ 没有反射，PyTorch 用模板在注册时为每个 kernel 生成转换代码。

## 五、分发表与 `at::add` 的完整链路

### 1. 从参数算出 key

每个 `Tensor` 都带着一组**分发键**（dispatch key），说明它在哪个后端、要不要经过自动求导等等。一组键存成一个 64 位整数，每个键占一位。简化到三个键：

```cpp title="ex08_key_set.cpp"
#include <bit>
#include <cstdint>
#include <cstdio>

enum Key { None, CPU, CUDA, Autograd };          // 值越大，优先级越高
const char* names[] = {"None", "CPU", "CUDA", "Autograd"};

uint64_t bit(Key k) { return uint64_t{1} << (k - 1); }           // 每个 key 占一位
Key highest(uint64_t set) { return static_cast<Key>(64 - std::countl_zero(set)); }

void add(uint64_t a, uint64_t b, uint64_t excluded = 0) {
  uint64_t set = (a | b) & ~excluded;            // 所有参数的 key 合在一起，再去掉排除的
  Key k = highest(set);
  std::printf("%s\n", names[k]);
  if (k == Autograd) add(a, b, bit(Autograd));   // 记录完梯度信息，再分发一次
}

int main() {
  uint64_t x = bit(CUDA) | bit(Autograd);        // 在 GPU 上、要经过自动求导
  uint64_t y = bit(CUDA);
  add(x, y);
  std::printf("--\n");
  add(y, y);
}
```

```text title="输出"
Autograd
CUDA
--
CUDA
```

`std::countl_zero` 数最高位前面有几个 0，由此得到最高的那个 1 在第几位。

![三个键各占一位，两个参数的键合并后取最高位，去掉 Autograd 再取一次](/img/in-post/cpp-polymorphism-part-2-type-erasure-and-tagged-unions-key-set.svg)

一次 `add(x, y)` 走了两趟：第一趟最高位是 `Autograd`，它的 kernel 记下反向传播要用的信息，然后把自己从集合里去掉，再分发一次；第二趟最高位是 `CUDA`，才真正计算。`add(y, y)` 没有 `Autograd` 这一位，直接到 `CUDA`。

> [!NOTE] 普通 tensor 都带 Autograd 键
> 真实的 PyTorch 里，普通方式创建的 tensor 不管 `requires_grad` 是不是 `True`，都带着 Autograd 键，所以都会先进 Autograd 的 kernel，由它检查要不要记录。上面的 `y` 相当于在 `torch.inference_mode()` 里创建的 tensor，它们才没有这个键。

真实的键有几十个，但规则相同：合并，去掉排除的，取最高位。排除哪些记在每个线程自己的变量里，[《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html)会讲。

### 2. 每个算子两张表

每个算子有一个 `OperatorEntry`，里面有两张表：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：OperatorEntry 的两张表：注册写 kernels_ 再重算 dispatchTable_，调用只读 dispatchTable_
flowchart TB
    REG["<b>注册路径</b><br/>• Dispatcher::registerImpl 调 OperatorEntry::registerKernel<br/>• 次数少，持有 Dispatcher 的全局 mutex"]
    CALLP["<b>调用路径</b><br/>• DispatchKeySet 经 getDispatchTableIndexForDispatchKeySet 得到最高优先级 key 对应的整数下标 idx<br/>• 每次算子调用都走，不加锁"]
    subgraph OE["OperatorEntry：每个算子一个"]
        direction TB
        KS["<b>kernels_</b><br/>flat_hash_map：DispatchKey → list&lt;AnnotatedKernel&gt;<br/>• CPU：新注册的, 更早注册的<br/>• CUDA：…"]
        DT["<b>dispatchTable_</b><br/>std::array&lt;KernelFunction, num_runtime_entries&gt;<br/>• CPU 的槽位 = kernels_ 里 CPU 链表的 front()<br/>• CUDA 的槽位 = …<br/>• 没有可用 kernel 的槽位：无效的 KernelFunction"]
        KS -- "updateDispatchTable_：重算受影响的槽位" --> DT
    end
    REG -- "emplace_front" --> KS
    CALLP -- "dispatchTable_#91;idx#93;" --> DT
    DT --> KF["<b>const KernelFunction&amp;</b><br/>交给 KernelFunction::call"]
```

- **`dispatchTable_`**：调用时用。一个定长数组，每格一个 `KernelFunction`，用 key 对应的下标直接取。
- **`kernels_`**：注册时用。记着每个 key 注册过的所有 kernel，新的在前面。

为什么要两张？在 Jupyter 里把同一个单元格运行两次，同一个 kernel 就注册了两次；卸载一个库，它注册的 kernel 又要撤掉，换回之前的。这些历史要记，但调用时用不着，所以分开存，让常用的那张保持小而连续。

![registerKernel 前后的 kernels_ 与 dispatchTable_](/img/in-post/cpp-polymorphism-part-2-type-erasure-and-tagged-unions-operator-entry-two-tables.svg)

再注册一次之后，新节点在链表最前面，`[CPU]` 这一格换成 v2。v1 还在链表里，v2 注销之后又会换回来。

### 3. 查表和调用

查表就是取下标：

```cpp title="aten/src/ATen/core/dispatch/OperatorEntry.h（裁短）"
const KernelFunction& lookup(DispatchKeySet ks) const {
  const auto idx = ks.getDispatchTableIndexForDispatchKeySet();
  // ...
  const auto& kernel = dispatchTable_[idx];
  if (C10_UNLIKELY(!kernel.isValidUnboxed())) {
    if (!kernel.isValid()) {
      reportError(ks.highestPriorityTypeId());
    }
  }
  return kernel;
}
```

格子是空的，`reportError` 就抛出你可能见过的 `Could not run 'xxx' with arguments from the 'CUDA' backend`。

整个 `Dispatcher::call` 去掉调试和 profiler 的分支，只有三句：

```cpp title="aten/src/ATen/core/dispatch/Dispatcher.h（裁短）"
template <class Return, class... Args>
Return Dispatcher::call(const TypedOperatorHandle<Return(Args...)>& op, Args... args) const {
  auto dispatchKeySet = op.operatorDef_->op.dispatchKeyExtractor()
          // !ref key
          .template getDispatchKeySetUnboxed<Args...>(args...);
  // !ref lookup
  const KernelFunction& kernel = op.operatorDef_->op.lookup(dispatchKeySet);
  return kernel.template call<Return, Args...>(
      // !ref invoke
      op, dispatchKeySet, std::forward<Args>(args)...);
}
```

[算 key](#key)、[查表](#lookup)、[调用](#invoke)。`kernel.template call<…>` 里的 `template` 只是告诉编译器后面的 `<` 是尖括号，不是小于号。

> [!NOTE] 这里为什么不用完美转发
> [《模板与泛型编程》](/cpp-templates-and-generic-programming.html)里讲的完美转发要写 `Args&&... args`，那是因为 `Args` 由编译器从实参推导。这里的 `Args` 来自算子的签名，已经定好了：签名里是 `const Tensor&`，参数就是引用；是 `int64_t`，就按值传。再加 `&&`，按值传的参数反而会变成只接受临时值的右值引用。源码在这几处都留了注释说明，不要顺手改成 `&&`。

最后一步 `KernelFunction::call` 先看 `unboxed_kernel_func_` 是不是空：不空就转换类型直接调；空的就装进 `Stack` 走 boxed。

### 4. 签名是谁报出来的

`call<Return, Args...>` 需要签名，而用户只写了 `at::add(a, b)`。中间有一层生成的代码：

```cpp title="add.Tensor 的入口，由 torchgen 生成（裁短）"
at::Tensor add_Tensor::call(const at::Tensor & self, const at::Tensor & other, const at::Scalar & alpha) {
    // !ref handle
    static auto op = create_add_Tensor_typed_handle();
    return op.call(self, other, alpha);
}
```

- 这个函数是按算子声明生成的，每个算子一份，所以它知道确切的签名。
- [`static auto op`](#handle)：只在第一次调用时按名字 `aten::add.Tensor` 找一次算子，之后直接用。找到时会检查签名，就是第二章第 3 节说的只做一次的检查。

`op` 的类型是 `TypedOperatorHandle<Tensor(const Tensor&, const Tensor&, const Scalar&)>`，签名写在类型里，一路传到 `callUnboxedKernelFunction`。

### 5. 走完一次 `at::add`

```mermaid
%% 图：一次 at::add 调用的全景：从生成的 Functions.h 经 Dispatcher 查表到 kernel 的快慢两条路径
flowchart TD
    A["<b>at::add(a, b)</b><br/>Functions.h（生成）"] --> B["<b>at::_ops::add_Tensor::call</b><br/>static TypedOperatorHandle op"]
    B --> C["Dispatcher::call&lt;Return, Args...&gt;"]
    C --> D["<b>DispatchKeyExtractor::getDispatchKeySetUnboxed</b><br/>从 Tensor 参数 + TLS 得到 DispatchKeySet"]
    D --> E["<b>OperatorEntry::lookup</b><br/>dispatchTable_[idx]（数组下标）"]
    E --> F{"KernelFunction::call<br/>unboxed_kernel_func_ != nullptr ?"}
    F -->|是：快路径| G["reinterpret_cast 回 Return(*)(OperatorKernel*, DispatchKeySet, Args...)<br/>一次间接调用"]
    G --> H["<b>wrap_kernel_functor_unboxed_::call</b><br/>static_cast&lt;Functor*&gt;"]
    H --> I["<b>WrapFunctionIntoFunctor_::operator()</b><br/>编译期函数指针，内联"]
    I --> J["<b>wrapper_CPU_add_Tensor</b><br/>RegisterCPU.cpp（生成）"]
    F -->|否：慢路径| K["<b>BoxedKernelWrapper::call</b><br/>boxArgs → vector&lt;IValue&gt;"]
    K --> L["<b>BoxedKernel::callBoxed</b><br/>boxed_kernel_func_(functor_, op, ks, &amp;stack)"]
    L --> M["boxed kernel（Python fallback / Conjugate fallback / ...）"]
    M --> N["PopResult&lt;Return&gt;：从栈顶 IValue 取回结果"]
```

`at::` 的日常调用走左边：算 key、查一次表、跳转一次。只有 kernel 是 boxed 的才走右边。

kernel 找到之后，里面还会用到上篇的几种写法。一次调用从上到下，每一层选实现的办法都不一样：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 380}}}%%
%% 图：一次算子调用里的几种多态：每一层用什么机制选实现
flowchart TB
    CALL["<b>at::add(a, b)</b><br/>C++ 调用方，或 Python 绑定转进来"]
    subgraph DISP["分发层：运行期选 kernel，不经过虚函数"]
        KS["<b>DispatchKeySet</b><br/>从 Tensor 参数和线程局部状态算出的位集合"]
        TBL["<b>OperatorEntry::dispatchTable_</b><br/>std::array&lt;KernelFunction, N&gt;，每个算子一张"]
        KF["<b>KernelFunction</b><br/>类型擦除的 kernel：functor_、boxed 函数指针、void* 形式的 unboxed 函数指针"]
        KS -- "最高优先级的 key 换成数组下标" --> TBL
        TBL -- "取出一项" --> KF
    end
    UNBOX["<b>unboxed 调用</b><br/>void* cast 回原签名，一次函数指针间接调用"]
    BOX["<b>boxed 调用</b><br/>参数装进 Stack，即 vector&lt;IValue&gt;，走统一签名的函数指针"]
    subgraph KERN["kernel 内部：以 CPU 上的 add 为例"]
        LOOP["<b>kernel 函数体</b><br/>cpu_kernel(iter, lambda)：lambda 的类型是模板参数，编译期内联进循环"]
        IMPL["<b>TensorImpl、Allocator</b><br/>虚函数：对象的 vptr → 类的 vtable → 实现"]
        LOOP -- "给输出分配内存、读定制的 shape" --> IMPL
    end
    ERR["<b>c10::Error</b><br/>C++ 异常，在 Python C API 边界被接住，翻译成 Python 异常"]
    CALL -- "Dispatcher::call 先算 key" --> KS
    KF -- "unboxed 指针非空：at:: 的日常调用" --> UNBOX
    KF -- "调用方不知道签名：解释器、fallback、torch.ops.*" --> BOX
    UNBOX -- "经注册时生成的包装函数" --> LOOP
    BOX -- "从栈上拆出参数" --> LOOP
    LOOP -. "TORCH_CHECK 失败时抛出" .-> ERR
```

- 分发层在运行时选 kernel，靠查表，没有用虚函数。
- kernel 内部的循环在编译时就定好了，靠模板参数。
- 申请输出内存、读特殊 tensor 的形状，才用到虚函数。

> [!NOTE] 挂了 profiler 时多走的一步
> `Dispatcher::call` 里省掉的分支是给 profiler 的。它的回调对所有算子通用，需要看参数时，就把参数临时装进 `IValue`。没有挂 profiler 时，只多一次判断。

## 六、mini-c10 的 Dispatcher

[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)里的 `add(a, b)` 直接调用 CPU 的实现。这一步让它按参数选 kernel。为了看出效果，再加一个后端 `Meta`：它的 tensor 只有形状和 dtype，没有数据，PyTorch 也有同名的后端。

新增的文件都在 `minic10/dispatch/` 下，分四步。

### 1. 能装任何参数的盒子

```cpp title="minic10/dispatch/IValue.h（节选）"
using IValue = std::variant<Tensor, int64_t, double, bool>;
using Stack = std::vector<IValue>;
```

### 2. 能装任何 kernel 的 `KernelFunction`

三个字段，正好是第二章的 `fn`、`signature` 加上第四章的 `boxed`：

```cpp title="minic10/dispatch/KernelFunction.h（节选）"
class KernelFunction {
  using AnyFn = void (*)();
  using BoxedCaller = void (*)(AnyFn, const OperatorHandle&, Stack&);

  AnyFn fn_ = nullptr;                          // kernel 的地址，签名已经擦掉
  BoxedCaller boxed_ = nullptr;                 // 知道怎样从 Stack 取参数、再调用 fn_
  const std::type_info* signature_ = nullptr;   // 注册时的签名；boxed kernel 没有，是空

 public:
  template <class R, class... Args>
  static KernelFunction make(R (*fn)(Args...)) {
    KernelFunction k;
    k.fn_ = reinterpret_cast<AnyFn>(fn);
    // !ref fromstack
    k.boxed_ = &FromStack<R, Args...>::call;
    k.signature_ = &typeid(R(Args...));
    return k;
  }

  template <class R, class... Args>
  R call(const OperatorHandle& op, Args... args) const {
    // !ref tobox
    if (signature_ == nullptr) {
      Stack stack{IValue(std::decay_t<Args>(args))...};
      callBoxed(op, stack);
      return std::get<R>(stack.back());
    }
    if (*signature_ != typeid(R(Args...))) {
      throw std::runtime_error("kernel called with a wrong signature");
    }
    return reinterpret_cast<R (*)(Args...)>(fn_)(std::forward<Args>(args)...);
  }

  void callBoxed(const OperatorHandle& op, Stack& stack) const { boxed_(fn_, op, stack); }
};
```

[`FromStack`](#fromstack) 是 `boxed2` 的任意参数个数版本，和 PyTorch 一样先运行再弹出参数。[`signature_` 为空](#tobox)说明注册的是 boxed kernel，要先装箱。

### 3. 一个算子一张表

```cpp title="minic10/dispatch/Dispatcher.h（节选）"
struct OperatorEntry {
  std::string name;
  std::array<KernelFunction, static_cast<size_t>(DispatchKey::NumKeys)> table;

  const KernelFunction& lookup(DispatchKey key) const;   // 空格子就抛异常
};

class Dispatcher {
  std::map<std::string, OperatorEntry> ops_;   // map 里的元素不会搬家，句柄里的指针一直有效
  Dispatcher() = default;

 public:
  static Dispatcher& singleton();              // 全进程只有一个

  void registerImpl(const std::string& name, DispatchKey key, KernelFunction kernel);
  OperatorHandle findOp(const std::string& name) const;   // 找不到就抛异常

  // 算 key -> 查表 -> 调用
  template <class R, class... Args>
  R call(const OperatorHandle& op, Args... args) const {
    DispatchKey key = std::max({keyOf(args)...});
    return op.lookup(key).template call<R, Args...>(op, std::forward<Args>(args)...);
  }
  // ...
};
```

这里只有后端一种 key，所以不用位集合，取所有 `Tensor` 参数里最大的就行。

### 4. 注册 kernel，改写入口

```cpp title="minic10/ops/add.cpp 与 mul.cpp 的注册（节选）"
void register_add() {
  Dispatcher& d = Dispatcher::singleton();
  d.registerImpl("add", DispatchKey::CPU, KernelFunction::make(&add_cpu));
  d.registerImpl("add", DispatchKey::Meta, KernelFunction::make(&add_meta));
}

void register_mul() {
  Dispatcher& d = Dispatcher::singleton();
  d.registerImpl("mul", DispatchKey::CPU, KernelFunction::make(&mul_cpu));
  d.registerImpl("mul", DispatchKey::Meta, KernelFunction::makeBoxed(&mul_meta));   // 故意写成 boxed 的
}
```

公开的 `add` 只剩两行，和 torchgen 生成的入口是同一个样子：

```cpp title="minic10/ops/ops.cpp（节选）"
Tensor add(const Tensor& a, const Tensor& b) {
  static const OperatorHandle op = Dispatcher::singleton().findOp("add");   // 只查一次名字
  return Dispatcher::singleton().call<Tensor, const Tensor&, const Tensor&>(op, a, b);
}
```

### 5. 运行

```cpp title="examples/demo.cpp（节选）"
Tensor a = full({2, 3}, 2), b = full({2, 3}, 5);
print("1. add, CPU", add(a, b));
print("   mul, CPU", mul(a, b));

Tensor m = empty_meta({4, 5}, ScalarType::Float);
print("2. add, Meta", add(m, m));
print("   mul, Meta (boxed kernel)", mul(m, m));

Stack stack{a, b};                              // 不知道签名的调用方：把参数压进 Stack
d.callBoxed(d.findOp("add"), stack);
std::printf("3. callBoxed: stack size = %zu\n", stack.size());
print("   result", std::get<Tensor>(stack[0]));
```

```text title="输出"
1. add, CPU: CPU, numel = 6, [0] = 7
   mul, CPU: CPU, numel = 6, [0] = 10
2. add, Meta: Meta, numel = 20
   mul, Meta (boxed kernel): Meta, numel = 20
3. callBoxed: stack size = 1
   result: CPU, numel = 6, [0] = 7
4. caught: kernel called with a wrong signature
   caught: no kernel for neg on CPU
```

四组输出把第四章的四种组合都走到了：第 1 组和 `add, Meta` 是直接调用；`mul, Meta` 是 unboxed 调用 boxed 的 kernel；第 3 组是 boxed 调用 unboxed 的 kernel。第 4 组故意写错签名、调用没有注册的后端，两次都在运行 kernel 之前就拦住了。

还有一处不方便：`main` 开头要先调 `register_add()` 和 `register_mul()`，每加一个算子都要记得加一行。PyTorch 不需要这样做，[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)讲它的办法。

## 七、本文小结

### 1. 本篇：签名不同的算子怎样共用一张表

**几千个签名各不相同的算子，怎样放进同一张表？** 存的时候擦掉签名，只留地址，于是所有 kernel 都是同一种类型 `KernelFunction`。**又怎样正确地调出来？** 有两个入口：

1. **调用方知道签名**：`at::add` 的入口是按算子声明生成的，签名写在它的类型里。它把 `void*` 转回原来的函数指针，直接调用。转换之前，签名已经检查过一次。
2. **调用方不知道签名**：参数装进 `IValue`，压进 `Stack`。注册时由模板生成的包装函数记得签名，负责取出参数、调用、压回结果。

一次 `at::add(a, b)` 的全过程：合并参数的 key，取最高位，查 `dispatchTable_`，跳转到 kernel；普通 tensor 先经过 Autograd 的 kernel，再查一次表。

### 2. 两篇合起来：算一次加法用到了哪些写法

**写下一行调用时，还不知道会跑哪个函数，这个函数存在哪里，又怎样取出来？** 两篇讲的写法，在 CPU 上算一次加法就几乎都用上了：

| 走到哪一步 | 用的写法 | 函数存在哪里 | 为什么用它 |
|---|---|---|---|
| 从 Python 的 `torch.ops` 进来 | boxed 调用（[第四章](#四boxed-调用stack)） | 表里的包装函数 | 调用方不知道签名 |
| 查表，找到 kernel | 类型擦除（[第二章](#二类型擦除kernelfunction)） | 表里的一个 `void*` | 几千种签名要放进同一张表 |
| kernel 给结果申请内存 | 虚函数 `allocate`（[上篇第二章](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html#二虚函数)） | 对象指向的函数表 | 分配器可以由别人扩展 |
| 把数据切块，逐块处理 | `c10::function_ref`（[上篇第四章](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html#四stdfunction-与-function_ref带数据的函数)） | 调用方栈上的循环对象 | 当场用完，不想申请内存 |
| 块内逐个元素相加 | 模板参数（[上篇第五章](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html#五模板参数与-crtp编译时就知道是谁)） | 不用存，编译时已经选好 | 每个元素跳转一次太慢 |
| 释放内存 | 函数指针（[上篇第三章](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html#三函数指针)） | `DataPtr` 里的删除器 | 每块内存只多带 8 字节 |

Table: 在 CPU 上算一次加法，依次用到的写法

越靠外层，调用次数越少，越需要灵活，就用存地址、再跳转的写法；越靠内层，调用次数越多，越要快，就在编译时选好。读到一处调用，先问「编译时知不知道是谁」，不知道再问「签名是不是固定的」：固定的，用上篇的几种写法；不固定的，用本篇的类型擦除。

**配套代码**：小例子在 [`cpp-for-ai-infra/08-polymorphism-2/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/08-polymorphism-2)，`./run.sh` 编译、运行并核对输出；这一步的 mini-c10 在 [`mini-c10/08-dispatcher/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/mini-c10/08-dispatcher)。

## 八、自测

1. `ex01` 里，把 `add` 存成 `void (*)()` 之后，直接写 `table[0].fn()` 会怎样？

   <details markdown="1"><summary>答案</summary>

   能编译，但行为未定义。`add` 仍会去取两个参数，得到的是寄存器里剩下的数。必须先转回 `int (*)(int, int)` 再调用。

   </details>

2. 有人想把 `KernelFunction` 改成带虚函数的基类，`call` 写成模板。为什么行不通？

   <details markdown="1"><summary>答案</summary>

   成员模板不能是虚函数，编译就过不去。虚函数的签名必须固定，所以基类里只能放 boxed 那种统一签名的接口，每次调用都要装箱。

   </details>

3. 一个 `IValue` 里装着字符串 `"cpu"`，它占多大？字符串在哪里？

   <details markdown="1"><summary>答案</summary>

   `IValue` 本身固定 16 字节，前 8 字节是一个地址，指向堆上带引用计数的字符串对象，标签是 `String`。

   </details>

4. `Stack` 里现在是 `[x, 3, 4]`，对一个两个参数的 kernel 做 boxed 调用，返回 7。之后 `Stack` 是什么？

   <details markdown="1"><summary>答案</summary>

   `[x, 7]`。kernel 只取栈顶的两个，下面的不动。

   </details>

5. `a` 在 CUDA 上、需要梯度，`b` 在 CUDA 上、不需要梯度。`at::add(a, b)` 依次命中哪两个 key？如果在 `torch.no_grad()` 里呢？

   <details markdown="1"><summary>答案</summary>

   先是 Autograd（准确地说是 `AutogradCUDA`），再是 `CUDA`。`no_grad` 并不改变 key，仍然会进 Autograd 的 kernel，只是它看到不需要记录，就直接往下分发。能跳过这一步的是 `torch.inference_mode()` 里创建的 tensor，它们不带 Autograd 的 key。

   </details>

6. 共轭 tensor 的 fallback 要处理所有算子，它该写成 unboxed 还是 boxed？

   <details markdown="1"><summary>答案</summary>

   boxed。它事先不知道算子有几个参数、是什么类型，只能遍历 `Stack`。内置算子的 Autograd kernel 则相反，是逐个算子生成的，走 unboxed。

   </details>

[^q0]: 签名在调用方手里。`at::add` 的入口按算子声明生成，知道确切的签名，调用前把 `void*` 转回原来的函数指针类型。详见[第二章](#二类型擦除kernelfunction)。
[^q1]: 解释器、`torch.ops.*`、通用的 fallback 不知道算子的签名，只能把参数装进 `IValue`、压进 `Stack`，用统一的签名来调。详见[第四章](#四boxed-调用stack)。
[^q2]: 合并所有参数的分发键，取优先级最高的一个，作为下标去查这个算子的 `dispatchTable_`，取出的就是 CUDA 的 kernel。详见[第五章](#五分发表与-atadd-的完整链路)。
[^q3]: 存的时候擦掉签名，只留地址，让所有 kernel 成为同一种类型。调用时，知道签名的一方把地址转回去；不知道签名的一方用注册时生成的包装函数，从 `Stack` 取参数。详见[第七章](#七本文小结)。
