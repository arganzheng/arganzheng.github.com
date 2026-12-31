---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（06）：模板与泛型编程"
subtitle: "Templates and Generic Programming"
tags: [C++, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-02-06
---

PyTorch 的 CPU kernel 里，到处是这样的代码：

```cpp title="aten/src/ATen/native/cpu/Activation.cpp 的 log_sigmoid_cpu_kernel（裁短）"
AT_DISPATCH_FLOATING_TYPES(input.scalar_type(), "log_sigmoid_cpu", [&] {
  scalar_t* output_data = output.data_ptr<scalar_t>();
  // ... 逐个元素计算
});
```

`scalar_t` 被当成一个类型来用，可是翻遍整个文件，也找不到它在哪里定义。

再想一步就更奇怪了。一个 tensor 是 `float` 还是 `double`，要等程序运行、看到具体的 tensor 才知道；而 `scalar_t*` 是一个类型，编译的时候就必须定下来。同一段代码怎么能既处理 `float`，又处理 `double`？

- `data_ptr<scalar_t>()` 里的尖括号是什么意思？和 Java 泛型一样吗？[^q0]
- 运行时才知道的 dtype，怎样变成编译时的类型？[^q1]
- `[&] { … }` 捕获了什么，这样用安全吗？[^q2]

本文要回答的核心问题是：

> **`scalar_t` 是哪一行定义的？这段 lambda 被编译了几次？[^q3]**

## 一、总览

答案由五样东西拼成：模板按类型生成代码；一张表把 dtype 换成类型；lambda 把一段代码当参数传；`switch` 在运行时选一份；宏把重复的 `case` 写好。前三样各用一章讲清楚，第五章把它们拼起来。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：模板、类型映射、lambda 三样合起来，就是 AT_DISPATCH_FLOATING_TYPES
flowchart TB
    C2["<b>函数模板与实例化（第二章）</b><br/>• 一份模板，每个类型一份代码<br/>• 类型怎样推导、何时要写出来<br/>• 为什么写在头文件里，报错怎么读"]
    C3["<b>枚举到类型的映射（第三章）</b><br/>• 枚举值也能当模板参数<br/>• 为每个值写一份特化，查出对应的类型<br/>• 限制：参数必须在编译时确定"]
    C4["<b>lambda（第四章）</b><br/>• lambda 是一个对象，捕获的变量装在里面<br/>• 按引用捕获，什么时候会悬垂"]
    C5["<b>AT_DISPATCH_FLOATING_TYPES（第五章）</b><br/>• 先手写 switch<br/>• 再用宏收起重复<br/>• 最后读真实的宏，选该用哪一个"]
    C6["<b>ArrayRef：不拥有数据的视图（第六章）</b><br/>• 一个指针加一个长度<br/>• 当参数用，不要存起来"]
    C7["<b>mini-c10：按 dtype 选 kernel（第七章）</b><br/>• 写出宏和 data_ptr<br/>• 用它们写 add kernel"]
    C8["<b>变参模板与编译期约束（第八章，进阶）</b><br/>• if constexpr：编译时选分支<br/>• 任意个参数；限制 T 能是什么<br/>• decltype：从表达式得到类型"]
    C2 -- "模板参数从哪来" --> C3
    C3 --> C5
    C4 -- "kernel 的函数体" --> C5
    C5 --> C6
    C6 -- "自己写一遍" --> C7
    C7 -.-> C8
    classDef base fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef key fill:#fde7c8,stroke:#c98a00,color:#222
    classDef adv fill:#eceff1,stroke:#90a4ae,color:#222
    class C2,C3,C4,C6 base
    class C5,C7 key
    class C8 adv
```

**说明**：

- **函数模板与实例化**：尖括号里的类型是编译时的参数，每个类型生成一份机器码（[第二章](#二函数模板与实例化)）。
- **枚举到类型的映射**：给出 `ScalarType::Float`，得到 `float`（[第三章](#三枚举到类型的映射)）。
- **lambda**：写在参数位置上的一段代码，能用外面的变量（[第四章](#四lambda捕获与生命周期)）。
- **`AT_DISPATCH_FLOATING_TYPES`**：把前三样拼起来，核心问题在这里回答（[第五章](#五展开-at_dispatch_floating_types)）。
- **`ArrayRef`**：`sizes()` 返回的类型，用得最多的类模板之一（[第六章](#六arrayref不拥有数据的视图)）。
- **mini-c10**：给前面写的 `Tensor` 加上 `add` 和 `mul`（[第七章](#七mini-c10按-dtype-选-kernel)）。
- **进阶**：读库源码时才会碰到的模板写法（[第八章](#八变参模板与编译期约束进阶可先跳过)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 主线与章节安排 |
| 二 | 函数模板与实例化 | 一份模板，多份代码<br/>推导与显式指定<br/>为什么要放在头文件里<br/>很长的报错怎么读 |
| 三 | 枚举到类型的映射 | 值也可以做模板参数<br/>全特化与偏特化<br/>用 `if` 选出编译好的一份 |
| 四 | lambda：捕获与生命周期 | `[=]` 与 `[&]`<br/>什么时候安全 |
| 五 | 展开 `AT_DISPATCH_FLOATING_TYPES` | 手写、用宏、读真实的宏<br/>运行期检查<br/>vLLM 的版本 |
| 六 | `ArrayRef` | 指针加长度<br/>悬垂 |
| 七 | mini-c10：按 dtype 选 kernel | `add` 与 `mul` |
| 八 | 变参模板与编译期约束（进阶） | `if constexpr`、参数包<br/>`requires` 与具名 `concept`<br/>`SmallVector`<br/>`decltype` 与 `std::declval` |
| 九 | 本文小结 | 核心问题的答案、报错速查、配套代码 |
| 十 | 自测 | 七道题 |

Table: 本文的章节安排

## 二、函数模板与实例化

### 1. 一份模板，多份代码

要写一个加法，`float` 和 `double` 的写法一模一样，只有类型不同。把类型变成参数，就是**函数模板**：

```cpp title="ex01_add.cpp"
#include <cstdio>

template <typename T>
void add(const T* a, const T* b, T* out, int n) {
  for (int i = 0; i < n; ++i) out[i] = a[i] + b[i];
  std::printf("sizeof(T)=%zu out[0]=%g\n", sizeof(T), (double)out[0]);
}

int main() {
  float  fa[2] = {1, 2}, fb[2] = {3, 4}, fo[2];
  double da[2] = {1, 2}, db[2] = {3, 4}, dout[2];
  add(fa, fb, fo, 2);      // T = float
  add(da, db, dout, 2);    // T = double
}
```

```text title="输出"
sizeof(T)=4 out[0]=4
sizeof(T)=8 out[0]=4
```

`template <typename T>` 说明下面的函数有一个类型参数 `T`。模板本身不产生机器码。编译器看到 `add(fa, fb, …)`，才把 `T` 换成 `float`，生成一份 `add<float>`；看到第二个调用，再生成一份 `add<double>`。这一步叫**实例化**。

![左边是源码里的一份模板 add，右边是目标文件里的 add&lt;float&gt; 和 add&lt;double&gt; 两份函数](/img/in-post/cpp-templates-and-generic-programming-instantiate.svg)

两份代码用的机器指令不同：一份按 4 字节取数、做单精度加法，一份按 8 字节取数、做双精度加法。循环里没有「现在是什么类型」的判断，这就是模板快的原因。

> [!NOTE] Java 经验参照：泛型是一份代码，模板是多份
> Java 的 `List<Integer>` 和 `List<String>` 编译后是同一个类，类型参数被擦除，元素统一当成 `Object`。C++ 的 `vector<int>` 和 `vector<float>` 是两个互不相干的类，各有各的机器码。
>
> 所以模板能直接处理 `float*` 这样的基本类型数组。代价是用到几个类型就编译几份，编译慢、库也大。

类也可以是模板，`std::vector<T>`、`c10::intrusive_ptr<T>` 都是。规则相同：用到哪个 `T`，就生成哪个类。

### 2. 推导与显式指定

上面的调用没有写 `add<float>`，因为编译器从实参 `fa` 的类型推出了 `T = float`。这叫**模板参数推导**。

推导只看实参。`T` 没有出现在参数里，就推不出来，必须写明：

```cpp title="ex02_deduce_err.cpp"
struct Tensor {
  void* p;
  template <typename T> T* data_ptr() const { return static_cast<T*>(p); }
};

int main() {
  float buf[2] = {1, 2};
  Tensor x{buf};
  float* p = x.data_ptr();
}
```

```text title="clang++ 的报错"
ex02_deduce_err.cpp:9:16: error: no matching member function for call to 'data_ptr'
ex02_deduce_err.cpp:3:28: note: candidate template ignored: couldn't infer template argument 'T'
```

`couldn't infer template argument 'T'` 就是推不出 `T`。左边写了 `float*` 也没用，编译器不看返回值要赋给谁。改成 `x.data_ptr<float>()` 就对了。这正是 PyTorch 里 `data_ptr<scalar_t>()` 带尖括号的原因：尖括号里是传给模板的类型。

### 3. 模板为什么写在头文件里

普通函数的定义放 `.cpp`，声明放 `.h`。模板也这样分，会在链接时失败：

```cpp title="undefined/：声明在 twice.h，定义在 twice.cpp，main.cpp 里调用 twice(1.5f)"
template <typename T> T twice(T x);                    // twice.h
template <typename T> T twice(T x) { return x + x; }   // twice.cpp
int main() { return twice(1.5f) > 2; }                 // main.cpp
```

```text title="macOS 上的报错；Linux 的字样是 undefined reference to"
Undefined symbols for architecture x86_64:
  "float twice<float>(float)", referenced from:
      _main in main-0124b1.o
```

每个 `.cpp` 单独编译。编译 `main.cpp` 时，编译器知道要 `T = float` 的那一份，但看不到函数体，生成不了。编译 `twice.cpp` 时看得到函数体，却没有人用它，也不生成。最后谁都没有产出这份代码。

所以**模板的定义通常直接放在头文件里**，谁用谁就能看到。

> [!NOTE] 每个 .cpp 都生成一份，不会重复定义吗
> 不会。模板生成的函数在目标文件里是弱符号，链接器遇到同名的弱符号只留一份。代价是每个 `.cpp` 都要重新编译一遍，这是模板代码编译慢的一个原因。

#### 3.1 例外：在 `.cpp` 里点名要生成哪几份

如果用到的类型就那么几种，可以把定义留在 `.cpp`，再写明要哪几份：`template float twice<float>(float);`。这叫**显式实例化**。

`Tensor::data_ptr<T>()` 就是这样：头文件里只有声明，定义在 `TensorMethods.cpp`，由宏 `DEFINE_CAST` 为每种 dtype 点名生成一份，编进 `libtorch_cpu.so`。

```mermaid
%% 图：模板实例在哪里生成：定义在头文件时每个翻译单元各生成一份由链接器合并，只给声明时由 libtorch_cpu.so 统一提供
flowchart TB
    subgraph HDR["定义在头文件里：intrusive_ptr&lt;TensorImpl&gt;::reset_()"]
        direction TB
        A1["<b>a.cpp</b><br/>include 头文件，实例化 reset_()"] --> O1["a.o：reset_() 是弱符号"]
        A2["<b>b.cpp</b><br/>include 头文件，实例化 reset_()"] --> O2["b.o：reset_() 是弱符号"]
        O1 --> L1["链接器：同名弱符号只保留一份"]
        O2 --> L1
    end
    subgraph EXP["头文件只有声明：data_ptr&lt;T&gt;()"]
        direction TB
        U["<b>my_ext.cpp</b><br/>调 data_ptr&lt;float&gt;() 与 data_ptr&lt;MyStruct&gt;()"] --> UO["my_ext.o：两个未定义引用（U）"]
        TM["<b>TensorMethods.cpp</b><br/>DEFINE_CAST 对每种 dtype 写一行显式实例化"] --> SO["libtorch_cpu.so：data_ptr&lt;float&gt; 等已定义并导出"]
        UO --> L2{"链接器解析 U"}
        SO --> L2
        L2 -->|"float：找到定义"| OK["链接成功"]
        L2 -->|"MyStruct：没有任何地方定义过"| ERR["undefined reference"]
    end
    HDR ~~~ EXP
```

- 上半张图是默认做法：任何 `T` 都能用，但每个 `.cpp` 都要编译一遍。
- 下半张图只编译一次，但 `T` 只能是列表里的类型。对别的类型写 `data_ptr<MyStruct>()`，编译能过，链接时才报错。

### 4. 模板的报错很长，怎么读

`std::sort` 要求能直接跳到第 n 个元素，`std::list` 是链表，做不到。写错这一行：

```cpp title="ex12_long_error_err.cpp"
#include <algorithm>
#include <list>

int main() {
  std::list<int> v{3, 1, 2};
  std::sort(v.begin(), v.end());   // std::sort needs random-access iterators
}
```

clang++ 输出了 282 行。这是第一条错误，省掉了代码片段和路径：

```text title="第一条 error 和跟在后面的 note（裁短）"
.../make_heap.h:32:34: error: invalid operands to binary expression ('std::__list_iterator<int, void *>' and 'std::__list_iterator<int, void *>')
.../partial_sort.h:35:12: note: in instantiation of function template specialization 'std::__make_heap<…>' requested here
.../sort.h:516:16: note: in instantiation of function template specialization 'std::__partial_sort<…>' requested here
.../sort.h:527:12: note: in instantiation of function template specialization 'std::sort<…>' requested here
ex12_long_error_err.cpp:6:8: note: in instantiation of function template specialization 'std::sort<…>' requested here
```

`error` 指向标准库的 `make_heap.h`，不是你写的代码。原因是模板的函数体要到实例化时才检查：编译器代入类型，一层层进到最里面，才发现两个迭代器不能相减。

读的时候分三步：

1. 只看第一条 `error:`，后面的多半是同一个错误引起的。它说明**什么操作不支持**：这里是两个 `list` 的迭代器相减。
2. 往下找 `in instantiation of … requested here`，这是一层层的调用关系，像调用栈，越往下越靠外。**找到第一个属于自己文件的位置**，`ex12_long_error_err.cpp:6:8`，要改的就是这一行。
3. 把两头连起来：第 6 行传进去的类型，不支持第 1 步的那个操作。

g++ 的字样是 `required from here`，读法相同。在 `AT_DISPATCH` 的 lambda 里用错类型，得到的也是这种报错；`with T = …` 或尖括号里的类型，会告诉你是哪种 dtype 的那一份编译失败。

## 三、枚举到类型的映射

### 1. 值也可以做模板参数

尖括号里不只能放类型，也能放编译时就确定的值：整数、`bool`、枚举。`std::array<float, 4>` 的 4 就是这样一个参数。

怎样算「编译时就确定」？字面量 `4` 是，`constexpr` 变量也是：`constexpr int N = 4;` 要求 `N` 在编译时就有值，可以写 `std::array<float, N>`。`constexpr` 写在函数前面，表示实参是编译时的值，结果也可以在编译时算出来。它和 `const` 不同：`const` 只保证之后不改，值可以到运行时才知道。

vLLM 的 CUDA kernel 常用这一点，把分支提前到编译时。RMSNorm 有的带权重、有的不带，`HasWeight` 就做成了 `bool` 参数：

```cpp title="vLLM csrc/layernorm_kernels.cu 的 rms_norm_kernel（裁短）"
template <typename scalar_t, int VEC_SIZE, int NUM_DIMS, bool HasWeight>
__global__ void rms_norm_kernel(/* ... */) {
  // ...
      if constexpr (HasWeight) {
        float w = static_cast<float>(src2.val[j]);
        dst.val[j] = static_cast<scalar_t>(x * s_variance * w);
      } else {
        dst.val[j] = static_cast<scalar_t>(x * s_variance);
      }
```

`if constexpr` 在编译时就选好一边，另一边不生成代码。所以 `HasWeight = true` 的那份 kernel 里只有带 `w` 的乘法，GPU 上每个元素都省掉一次判断。`__global__` 表示这是一个在 GPU 上启动的函数。

### 2. 用枚举值查出类型

dtype 在 PyTorch 里是枚举 `ScalarType`。把枚举值当成模板参数，就能写出一张「枚举值 → 类型」的表：

```cpp title="ex03_type_map.cpp"
enum class DType { Float, Double };

template <DType D> struct ToCpp;                                   // 主模板：只声明，不定义
template <> struct ToCpp<DType::Float>  { using type = float;  };   // D = Float 时用这一份
template <> struct ToCpp<DType::Double> { using type = double; };   // D = Double 时用这一份

static_assert(std::is_same_v<ToCpp<DType::Float>::type, float>);
static_assert(std::is_same_v<ToCpp<DType::Double>::type, double>);

int main() {
  ToCpp<DType::Double>::type x = 0.5;
  std::printf("%zu bytes, x=%g\n", sizeof(x), x);
}
```

```text title="输出"
8 bytes, x=0.5
```

- `template <DType D> struct ToCpp;` 是一般情况。这里只声明，没列出的枚举值一用就报错。
- `template <> struct ToCpp<DType::Float> { … }` 是给 `Float` 单独写的一份，叫**全特化**。
- 每一份里用 `using type = …` 存着答案，`ToCpp<DType::Float>::type` 就是 `float`。
- `static_assert` 在编译时检查条件，不成立就编译失败。这两行能编译过，说明表是对的。

PyTorch 的 `ScalarTypeToCPPType` 就是这张表，只是有四十多种 dtype，所以用宏逐行生成：

```cpp title="torch/headeronly/core/ScalarType.h（节选）"
template <c10::ScalarType N>
struct ScalarTypeToCPPType;

#define SPECIALIZE_ScalarTypeToCPPType(cpp_type, scalar_type)                \
  template <>                                                                \
  struct ScalarTypeToCPPType<c10::ScalarType::scalar_type> {                 \
    using type = cpp_type;                                                   \
    /* ... */                                                                \
  };

AT_FORALL_SCALAR_TYPES_WITH_COMPLEX_AND_QINTS(SPECIALIZE_ScalarTypeToCPPType)
// ...
template <c10::ScalarType N>
using ScalarTypeToCPPTypeT = typename ScalarTypeToCPPType<N>::type;
```

最后一行是缩写：`ScalarTypeToCPPTypeT<N>` 等于 `ScalarTypeToCPPType<N>::type`。

> [!NOTE] typename 写在这里是什么意思
> `ScalarTypeToCPPType<N>::type` 里的 `N` 还没定，编译器不知道 `::type` 是类型还是变量，默认当成变量。前面加 `typename`，就是告诉它「这是一个类型」。读代码时可以跳过它。自己漏写了，编译器会报 `missing 'typename' prior to dependent type name`，照着加上。

### 3. 偏特化：只固定一部分

全特化把所有参数都写死。还可以只限定「形状」，其余仍然是参数，叫**偏特化**：

```cpp title="ex13_partial.cpp"
#include <cstdio>
#include <vector>

template <typename T>
struct Describe {                      // 主模板：一般情况
  static void print() { std::printf("a value\n"); }
};
template <typename T>
struct Describe<T*> {                  // 偏特化：T 是什么都行，但必须是指针
  static void print() { std::printf("a pointer to "); Describe<T>::print(); }
};
template <typename T>
struct Describe<std::vector<T>> {      // 偏特化：元素类型不限的 vector
  static void print() { std::printf("a vector of "); Describe<T>::print(); }
};

int main() {
  Describe<float>::print();
  Describe<float*>::print();
  Describe<std::vector<float*>>::print();
}
```

```text title="输出"
a value
a pointer to a value
a vector of a pointer to a value
```

看两处尖括号就能分清：

| | `template` 后面 | 名字后面 |
|---|---|---|
| 主模板 | `<typename T>` | 没有 |
| 偏特化 | `<typename T>`，还有参数 | `<T*>`，写明形状 |
| 全特化 | `<>`，空的 | `<float>`，写明类型 |

Table: 主模板、偏特化与全特化的写法

几份都符合时，编译器选限定得最具体的一份。PyTorch 把 C++ 参数和 `IValue` 互相转换时大量用它：为 `std::vector<T>`、`std::optional<T>` 各写一份，元素再交给 `T` 自己的那一份，和上面的 `print` 一样一层层往里走。只有类模板能偏特化，函数模板用重载代替。

### 4. 限制：模板参数必须在编译时确定

能不能直接用 tensor 的 dtype 去查表？

```cpp title="ex04_runtime_err.cpp（节选）"
void f(DType t) {
  ToCpp<t>::type x = 0;
}
```

```text title="clang++ 的报错"
ex04_runtime_err.cpp:7:9: error: non-type template argument is not a constant expression
ex04_runtime_err.cpp:7:9: note: function parameter 't' with unknown value cannot be used in a constant expression
```

不能。`t` 要到运行时才有值，模板参数在编译时就要用。要跨过这一步，办法是把可能的取值都列出来，每个值各编译一份，运行时再选。dtype 用 `switch` 来选，见第五章；整数和 `bool` 用 `if` 就行。

### 5. 用 `if` 选出编译好的一份

```cpp title="ex14_pick_width.cpp（节选）"
template <int Width, bool HasWeight>
void kernel(const float* x, const float* w, int n) {
  float buf[Width];                    // 数组长度必须在编译时确定
  // ...
}

void launch(const float* x, const float* w, int n) {
  if (w != nullptr) {
    if (n % 4 == 0) kernel<4, true>(x, w, n);
    else            kernel<1, true>(x, w, n);
  } else {
    if (n % 4 == 0) kernel<4, false>(x, w, n);
    else            kernel<1, false>(x, w, n);
  }
}
```

`n` 和 `w` 都是运行时的值，但每个尖括号里写的都是常量。`Width` 有两种取值，`HasWeight` 有两种，一共编译 2 × 2 = 4 份，运行时的 `if` 只决定跳到哪一份。

vLLM 的 RMSNorm 就是这样启动 kernel 的：

```cpp title="vLLM csrc/layernorm_kernels.cu 的 fused_add_rms_norm（裁短）"
  if (has_weight) {
    // ...
    if (ptrs_are_aligned && offsets_are_multiple_of_vector_width &&
        !batch_invariant_launch) {
      LAUNCH_FUSED_ADD_RMS_NORM(8, true);
    } else {
      LAUNCH_FUSED_ADD_RMS_NORM(0, true);
    }
  } else {
    // ... 同样分两种，第二个参数换成 false
  }
```

宏里写着 `fused_add_rms_norm_kernel<scalar_t, width, true>` 和 `<…, false>`，两个参数就这样进了尖括号。`width` 是一次处理几个元素：地址对齐时用 8，否则用 0，代表逐个处理的那一份。再乘上 dtype 的种类，就是要编译的份数。

为什么不把它们当普通参数传？有些地方只接受编译时的值。除了上面的数组长度，CUDA 里还有两处常见：

- `__shared__` 数组的大小，如 `cache_kernels.cu` 里的 `__shared__ int batch_idx[BLOCK_Y_SIZE];`，`BLOCK_Y_SIZE` 就是那个 kernel 的模板参数。
- `#pragma unroll` 要把循环完全展开，得先知道循环几次。

## 四、lambda：捕获与生命周期

### 1. lambda 是一个对象

`[&] { … }` 是一段写在表达式里的函数，叫 **lambda**。完整的写法是：

```text title="lambda 的三部分"
[捕获列表](参数) { 函数体 }        没有参数时，圆括号可以省略
```

它可以存进变量、当参数传给别人，之后再加上圆括号调用。方括号里写的是：函数体要用到外面的变量时，怎样拿到它们。

编译器会把 lambda 变成一个对象，捕获的变量就是它的成员。`[=]` 存一份拷贝，`[&]` 存引用：

```cpp title="ex05_capture.cpp"
int n = 5;
auto by_value = [=] { return n; };
auto by_ref   = [&] { return n; };
n = 9;
std::printf("by_value: %d, by_ref: %d\n", by_value(), by_ref());
```

```text title="输出"
by_value: 5, by_ref: 9
```

![创建时 n 是 5：按值捕获的闭包存着 5，按引用捕获的闭包存着 n 的地址；n 改成 9 后，前者返回 5，后者返回 9](/img/in-post/cpp-templates-and-generic-programming-closure.svg)

这个对象叫**闭包**。每写一个 lambda，编译器就生成一个新的类型，哪怕两段代码一字不差，类型也不同。这一点第五章会用到。

> [!NOTE] Java 经验参照：能不能改外面的变量
> Java 的 lambda 只能用不再变化的局部变量，用到的对象由垃圾回收保证还活着。C++ 的 `[&]` 可以改外面的变量，但不会让它活得更久。变量先没了，lambda 再去用，就是[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)讲过的悬垂引用。

### 2. `[&]` 什么时候安全

判断方法只有一句：**lambda 最后一次被调用时，它引用的变量还在不在。**

- **当场就用完**，用 `[&]`。它省事，也不拷贝。
- **存起来以后再用，或者交给别的线程、不等它结束就返回**，不能用 `[&]`，要把需要的变量按值捕获，比如 `[x]`。拷贝 `Tensor` 只是拷贝句柄，数据不会被复制，还能保证它活着。

PyTorch 的 CPU kernel 里有两层 `[&]`，都属于第一种：

```cpp title="总纲 scale_shift_cpu 里的两层 lambda"
AT_DISPATCH_FLOATING_TYPES(x_c.scalar_type(), "scale_shift_cpu", [&] {       // 外层
  // ...
  at::parallel_for(0, x_c.numel(), 4096, [&](int64_t begin, int64_t end) {   // 内层
    // ...
  });
});
```

- 外层在这一条语句里就被调用，下一章会看到展开后的样子。
- 内层会在别的线程上运行，但 `at::parallel_for` 要等所有线程都做完才返回，所以 `x_c`、`out` 一直都在。

安不安全，不看是不是多线程，只看调用方**等不等它做完**。`at::launch` 把任务交出去就返回，传给它的 lambda 就不能用 `[&]` 引用局部变量。

> [!NOTE] 其他捕获写法
> - `[x, &y]`：`x` 拷贝，`y` 引用，逐个写明。
> - `[b = std::move(buf)]`：把 `buf` 移进闭包，闭包里叫 `b`。
> - `[this]`：捕获当前对象的指针，不会让对象活得更久。
> - `[](auto x) { … }`：参数类型写 `auto`，相当于一个小模板，传什么类型就生成什么版本。

## 五、展开 `AT_DISPATCH_FLOATING_TYPES`

dtype 是运行时的值，模板参数要编译时的类型。跨过去的办法是：**把可能的 dtype 都列出来，每个写一个分支；在每个分支里，类型就是确定的。** 先自己手写一遍，再看宏省掉了什么。

### 1. 第一步：手写 `switch`

```cpp title="ex06_handwritten.cpp"
#include <cstdio>

enum class DType { Float, Double };

template <typename T>
void scale(void* data, int n, double a) {
  T* p = static_cast<T*>(data);
  for (int i = 0; i < n; ++i) p[i] = p[i] * a;
  std::printf("sizeof(T)=%zu p[0]=%g\n", sizeof(T), (double)p[0]);
}

void scale_any(DType t, void* data, int n, double a) {
  switch (t) {
    // !ref hand-float
    case DType::Float:  { using scalar_t = float;  scale<scalar_t>(data, n, a); break; }
    // !ref hand-double
    case DType::Double: { using scalar_t = double; scale<scalar_t>(data, n, a); break; }
  }
}

int main() {
  float  f[2] = {1, 2};
  double d[2] = {3, 4};
  scale_any(DType::Float, f, 2, 10);
  scale_any(DType::Double, d, 2, 10);
}
```

```text title="输出"
sizeof(T)=4 p[0]=10
sizeof(T)=8 p[0]=30
```

两个 `case` 各写了一个 `using scalar_t = …`，它只在自己的花括号里有效。[`Float` 那一行](#hand-float)里它是 `float`，[`Double` 那一行](#hand-double)里它是 `double`。

用 `nm -C` 看编译结果，确实有两份 `scale`：

```text title="nm -C ex06_handwritten | grep 'scale<'"
0000000100003e30 T void scale<double>(void*, int, double)
0000000100003da0 T void scale<float>(void*, int, double)
```

`switch` 只在入口执行一次，选好之后，循环里不再判断类型。

### 2. 第二步：用宏收起重复

两个 `case` 除了类型都一样。几十种 dtype、几千个 kernel 都这样写太啰嗦，所以把 `switch` 收进宏里，把要做的事作为 lambda 传进去。

宏在编译之前做文本替换。这里要用到三种写法：

- `#define NAME(X, ...)`：带参数的宏，`...` 收下剩余的全部文本。
- `__VA_ARGS__`：把 `...` 收下的文本原样放回来。
- 行尾的 `\`：下一行还属于这个宏。

```cpp title="ex07_macro.cpp"
#define DISPATCH(TYPE, ...)                                                \
  switch (TYPE) {                                                          \
    case DType::Float:  { using scalar_t = float;  __VA_ARGS__(); break; } \
    case DType::Double: { using scalar_t = double; __VA_ARGS__(); break; } \
  }

void show(DType t) {
  DISPATCH(t, [&] { std::printf("%zu bytes\n", sizeof(scalar_t)); })
}
```

```text title="show(DType::Float) 和 show(DType::Double) 的输出"
4 bytes
8 bytes
```

`clang++ -E` 只做预处理，能看到宏替换后的样子（换行是后加的）：

```cpp title="clang++ -std=c++20 -E -P ex07_macro.cpp 的结果"
void show(DType t) {
  switch (t) {
    case DType::Float: { using scalar_t = float; [&] { std::printf("%zu bytes\n", sizeof(scalar_t)); }(); break; }
    case DType::Double: { using scalar_t = double; [&] { std::printf("%zu bytes\n", sizeof(scalar_t)); }(); break; }
  }
}
```

两个核心问题到这里就有答案了：

- **`scalar_t` 是宏里那个 `using` 定义的。** lambda 的文本被贴到 `using` 的后面，所以在函数体里能直接用。
- **lambda 的文本出现了两次，是两个 lambda，各编译一次。** 一个里面 `scalar_t` 是 `float`，另一个是 `double`。

### 3. 第三步：读真实的宏

真实的宏分三层，做的事和上面一样。

**第一层**列出这个宏支持哪些 dtype，lambda 的文本在这里变成两份：

```cpp title="aten/src/ATen/Dispatch.h"
#define AT_DISPATCH_CASE_FLOATING_TYPES(...)            \
  AT_DISPATCH_CASE(at::ScalarType::Double, __VA_ARGS__) \
  AT_DISPATCH_CASE(at::ScalarType::Float, __VA_ARGS__)

#define AT_DISPATCH_FLOATING_TYPES(TYPE, NAME, ...) \
  AT_DISPATCH_SWITCH(TYPE, NAME, AT_DISPATCH_CASE_FLOATING_TYPES(__VA_ARGS__))
```

**第二层**是 `switch` 的外壳：

```cpp title="torch/headeronly/core/Dispatch.h 的 THO_DISPATCH_SWITCH_TMPL（裁短）"
  [&] {                                                                     \
    const auto& the_type = TYPE;                                            \
    constexpr const char* at_dispatch_name = NAME;                          \
    /* ... */                                                               \
    switch (_st) {                                                          \
      __VA_ARGS__                                                           \
      default:                                                              \
        CHECK_NOT_IMPLEMENTED(/* ... "\" not implemented for '" ... */);    \
    }                                                                       \
  }()
```

比我们的宏多两样东西：

- **`default` 分支报错。** 传来一个没列出的 dtype，就抛异常。Python 里看到的 `"log_sigmoid_cpu" not implemented for 'Long'` 就是从这里来的，引号里是宏的第二个参数 `NAME`。
- **外面套了 `[&] { … }()`。** 定义一个 lambda 并马上调用，整个宏就成了一个表达式，可以写 `return AT_DISPATCH_…(…)`。

**第三层**是一个 `case`，`scalar_t` 就在这里定义：

```cpp title="AT_DISPATCH_CASE 与它转到的宏（裁短）"
#define AT_DISPATCH_CASE(enum_type, ...) \
  AT_PRIVATE_CASE_TYPE_USING_HINT(enum_type, scalar_t, __VA_ARGS__)

#define THO_PRIVATE_CASE_TYPE_USING_HINT_TMPL(PRELUDE, enum_type, HINT, ...) \
  case enum_type: {                                                          \
    /* ... */                                                                \
    using HINT [[maybe_unused]] =                                            \
        torch::headeronly::impl::ScalarTypeToCPPTypeT<enum_type>;            \
    return __VA_ARGS__();                                                    \
  }
```

`HINT` 是要起的名字，`AT_DISPATCH_CASE` 固定传 `scalar_t`。等号右边就是第三章的那张表：`enum_type` 是写在 `case` 上的常量，可以做模板参数，查出来的就是 `float` 或 `double`。

三层合起来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：AT_DISPATCH_FLOATING_TYPES 的三层宏展开与各层产出的代码
flowchart TB
    USER["AT_DISPATCH_FLOATING_TYPES(TYPE, NAME, lambda)"]
    USER --> SW["<b>AT_DISPATCH_SWITCH</b><br/>aten/src/ATen/Dispatch.h<br/>• 补上 profiling 与 NotImplemented 两个钩子"]
    USER --> CF["<b>AT_DISPATCH_CASE_FLOATING_TYPES</b><br/>aten/src/ATen/Dispatch.h<br/>• lambda 的文本在这里变成两份"]
    SW --> TS["<b>THO_DISPATCH_SWITCH_TMPL</b><br/>torch/headeronly/core/Dispatch.h<br/>• 立即调用的外层 lambda<br/>• TYPE 只求值一次，存进 _st<br/>• switch (_st) 的骨架与 default 报错"]
    CF -->|"Double + lambda"| CD["<b>AT_DISPATCH_CASE</b><br/>把 HINT 固定为 scalar_t"]
    CF -->|"Float + lambda"| CFL["<b>AT_DISPATCH_CASE</b><br/>把 HINT 固定为 scalar_t"]
    CD --> HINT["<b>AT_PRIVATE_CASE_TYPE_USING_HINT</b><br/>aten/src/ATen/Dispatch.h<br/>• 补上选择性构建检查这个钩子"]
    CFL --> HINT
    HINT --> TC["<b>THO_PRIVATE_CASE_TYPE_USING_HINT_TMPL</b><br/>torch/headeronly/core/Dispatch.h<br/>• case enum_type 的块<br/>• using scalar_t = ScalarTypeToCPPTypeT&lt;enum_type&gt;<br/>• return lambda()"]
    TS --> OUT["<b>预处理结果</b><br/>外层 lambda 里一个 switch，两个 case 块各带一份用户 lambda"]
    TC -->|"每个 dtype 产出一个 case 块，填进 switch 的花括号"| OUT
    classDef tho fill:#eef5ff,stroke:#5b8fd6;
    classDef result fill:#eef8ee,stroke:#4d9a5c;
    class TS,TC tho;
    class OUT result;
```

下面从宏展开开始，一步步走到运行时选中 `case`：

{% include anim.html name="cpp-templates-and-generic-programming-dispatch-expand-steps" title="AT_DISPATCH_FLOATING_TYPES 从宏展开、编译到运行期选 case 的逐步演示（log_sigmoid_cpu，dtype 取 Float 与 Long）" %}

### 4. 该用哪一个宏

`AT_DISPATCH_FLOATING_TYPES` 只有 `Double` 和 `Float` 两个分支，名字里的「浮点」**不包括** `Half` 和 `BFloat16`。同一个文件里还有很多变体，差别只在列出的 dtype：

| 宏 | 支持的 dtype |
|---|---|
| `AT_DISPATCH_FLOATING_TYPES` | `Double`、`Float` |
| `AT_DISPATCH_FLOATING_TYPES_AND_HALF` | 加上 `Half` |
| `AT_DISPATCH_FLOATING_TYPES_AND2(T1, T2, …)` | 加上自己指定的两种，常写 `kHalf, kBFloat16` |
| `AT_DISPATCH_REDUCED_FLOATING_TYPES` | `BFloat16`、`Half` |
| `AT_DISPATCH_ALL_TYPES` | `Double`、`Float` 加五种整数 |

Table: 常用的 AT_DISPATCH 宏

列得越多，编译出来的份数越多，编译越慢，库也越大，所以只列 kernel 真正支持的。

vLLM 的 kernel 也用同一套骨架，换了自己的列表：

```cpp title="vLLM csrc/dispatch_utils.h（节选）"
#define VLLM_STABLE_DISPATCH_CASE_FLOATING_TYPES(...)                  \
  THO_DISPATCH_CASE(torch::headeronly::ScalarType::Float, __VA_ARGS__) \
  THO_DISPATCH_CASE(torch::headeronly::ScalarType::Half, __VA_ARGS__)  \
  THO_DISPATCH_CASE(torch::headeronly::ScalarType::BFloat16, __VA_ARGS__)
```

推理用不到双精度，所以没有 `Double`，换成了两种半精度。

类型的名字也不一定叫 `scalar_t`。量化的 kernel 要按输入和输出的 dtype 各分派一次，两层嵌套，内层再叫 `scalar_t` 就和外层重名了。所以 vLLM 的内层宏给 `HINT` 传了别的名字：FP8 的那一层叫 `fp8_t`，整数下标的那一层叫 `idx_t`。看到 `xxx_t` 找不到定义，就去看包着它的那个分派宏。

> [!NOTE] AT_DISPATCH_V2：把 dtype 列在后面
> 新一些的 kernel 用另一种写法，不必再记住每个变体的名字，dtype 直接列在 lambda 后面：
>
> ```cpp title="aten/src/ATen/native/cpu/BinaryOpsKernel.cpp（裁短）"
> AT_DISPATCH_V2(iter.common_dtype(), "eq_cpu", AT_WRAP([&]() {
>   cpu_kernel(iter, [](scalar_t a, scalar_t b) -> bool { return a == b; });
> }), kHalf, kBool, kBFloat16, AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX));
> ```
>
> - `kHalf` 这样的单个 dtype 直接写；`AT_EXPAND(…)` 展开成一组。
> - `AT_WRAP` 把整个 lambda 包成一个宏参数，里面的逗号才不会被当成分隔符。
> - `scalar_t` 的来源不变，仍是每个 `case` 里的那一行 `using`。

### 5. `data_ptr<T>()` 在运行时再查一次

`scalar_t` 和 tensor 的 dtype 是否一致，由 `data_ptr` 检查：

```cpp title="aten/src/ATen/templates/TensorMethods.cpp（节选）"
void check_type(const TensorBase& tensor, ScalarType type) {
  TORCH_CHECK(
      tensor.scalar_type() == type
      || (isQIntType(tensor.scalar_type())
          && toUnderlying(tensor.scalar_type()) == type),
      "expected scalar type ", type, " but found ", tensor.scalar_type());
}

template <typename T>
T* TensorBase::mutable_data_ptr() const {
  check_type(*this, c10::CppTypeToScalarType<T>());
  return this->unsafeGetTensorImpl()->mutable_data_ptr_impl<T>();
}
```

`CppTypeToScalarType` 是反方向的表：给出 `float`，得到 `ScalarType::Float`。拿它和 tensor 的 dtype 比较，不同就抛异常。

在 `case` 里，两者一定一致。如果跳过分派，直接写 `x.data_ptr<float>()`，而 `x` 是 `double`，就会得到 `expected scalar type Float but found Double`。

## 六、`ArrayRef`：不拥有数据的视图

### 1. 一个指针加一个长度

`x.sizes()` 返回 `c10::IntArrayRef`，它是类模板 `c10::ArrayRef<int64_t>` 的别名。里面只有一个指针和一个长度：

```cpp title="ex08_array_ref.cpp"
struct IntView {               // c10::IntArrayRef 的最小版
  const long* data;
  size_t size;
  IntView(const std::vector<long>& v) : data(v.data()), size(v.size()) {}
};

long numel(IntView sizes) {
  long n = 1;
  for (size_t i = 0; i < sizes.size; ++i) n *= sizes.data[i];
  return n;
}

int main() {
  std::vector<long> s = {2, 3, 4};
  std::printf("numel=%ld, sizeof(IntView)=%zu\n", numel(s), sizeof(IntView));
}
```

```text title="输出"
numel=24, sizeof(IntView)=16
```

- 传给 `numel` 的只有 16 字节，元素没有拷贝，所以按值传就行。
- 构造函数没有加 `explicit`，`vector` 能自动转成 `IntView`。真实的 `ArrayRef` 还能从 `{2, 3}`、C 数组、`std::array` 转过来，所以 `at::empty({2, 3})` 可以直接写花括号。

### 2. 不要存起来

`ArrayRef` 只是借用。源码注释说得很直接：

```cpp title="c10/util/ArrayRef.h 的注释"
/// This class does not own the underlying data, it is expected to be used in
/// situations where the data resides in some other buffer, whose lifetime
/// extends past that of the ArrayRef. For this reason, it is not in general
/// safe to store an ArrayRef.
```

最容易写错的是这一行：

```cpp title="编译能过，但 r 已经悬垂"
c10::IntArrayRef r = {1, 2, 3};
```

![分号之前 r 的指针指向临时数组 1 2 3；分号之后临时数组销毁，指针悬垂](/img/in-post/cpp-templates-and-generic-programming-array-ref-dangling.svg)

花括号里的三个数放在一个临时数组里，这条语句结束就销毁。写成参数 `f({1, 2, 3})` 没有问题，因为函数返回之后才到分号。

| 要做的事 | 用什么 |
|---|---|
| 接收一组形状，只读 | 参数写 `IntArrayRef` |
| 算出一组新的形状，在函数里用 | `c10::DimVector`，不超过 5 个数时不申请堆内存 |
| 长期保存 | `std::vector<int64_t>`，用 `r.vec()` 拷贝一份 |

Table: 形状数据用什么类型

`auto s = x.sizes();` 也是借用：`x` 释放了，或者调用过 `resize_`，`s` 就不能再用。

> [!NOTE] std::optional：可能没有的值
> 函数签名里的 `std::optional<ScalarType> dtype` 表示这个参数可以不给。用 `has_value()` 判断有没有，`*dtype` 取值，`value_or(默认值)` 在没有时用默认值。不给就传 `std::nullopt`。旧代码里的 `c10::optional` 是同一个东西。
>
> 参数是 `const std::optional<Tensor>&` 时，有两种「没有」：`has_value()` 为 `false`，表示没有传；传了一个空的 `Tensor`，`has_value()` 是 `true`，但 `defined()` 是 `false`。kernel 要把两种都当成没有，写成 `opt.has_value() && opt->defined()`。

## 七、mini-c10：按 dtype 选 kernel

这一步给[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)里写的 `Tensor` 加上两个算子。新增和改动的文件：

| 文件 | 做什么 | 对应的真实源码 |
|---|---|---|
| `core/ScalarType.h` | 两张表：枚举到类型，类型到枚举 | `torch/headeronly/core/ScalarType.h` |
| `core/Dispatch.h` | `MINI_DISPATCH_FLOATING_TYPES` | `aten/src/ATen/Dispatch.h` |
| `util/ArrayRef.h` | 指针加长度的视图 | `c10/util/ArrayRef.h` |
| `core/Tensor.h` | `data_ptr<T>()`，带类型检查；`sizes()` 改为返回 `IntArrayRef` | `TensorBase.h` |
| `ops/add.cpp`、`ops/mul.cpp` | 两个 kernel | `aten/src/ATen/native/` |

Table: 这一步新增和改动的文件

### 1. 宏和 `data_ptr`

宏分成两层，和真实的写法一致，也有 `default` 报错：

```cpp title="minic10/core/Dispatch.h（节选）"
#define MINI_DISPATCH_CASE(ENUM, ...)                                        \
  case ENUM: {                                                               \
    using scalar_t [[maybe_unused]] = minic10::ScalarTypeToCPPType<ENUM>::type; \
    __VA_ARGS__();                                                           \
    break;                                                                   \
  }

#define MINI_DISPATCH_FLOATING_TYPES(TYPE, NAME, ...)                        \
  switch (TYPE) {                                                            \
    MINI_DISPATCH_CASE(minic10::ScalarType::Float, __VA_ARGS__)              \
    MINI_DISPATCH_CASE(minic10::ScalarType::Double, __VA_ARGS__)             \
    default:                                                                 \
      throw std::runtime_error(std::string(NAME) + " not implemented for " + \
                               minic10::toString(TYPE));                     \
  }
```

`data_ptr<T>()` 用反方向的表检查类型：

```cpp title="minic10/core/Tensor.h（节选）"
  template <class T>
  T* data_ptr() const {
    if (dtype() != CppTypeToScalarType<T>::value) {
      throw std::runtime_error(std::string("expected ") + toString(CppTypeToScalarType<T>::value) +
                               " but found " + toString(dtype()));
    }
    return static_cast<T*>(impl_->data());
  }
```

### 2. `add` kernel

```cpp title="minic10/ops/add.cpp（节选）"
Tensor add(const Tensor& a, const Tensor& b) {
  if (!(a.sizes() == b.sizes()) || a.dtype() != b.dtype()) {
    throw std::runtime_error("add: shape or dtype mismatch");
  }
  Tensor out = empty(a.sizes(), a.dtype());
  // 花括号里的代码会编译两份：scalar_t 是 float 的一份，是 double 的一份
  MINI_DISPATCH_FLOATING_TYPES(a.dtype(), "add", [&] {
    const scalar_t* pa = a.data_ptr<scalar_t>();
    const scalar_t* pb = b.data_ptr<scalar_t>();
    scalar_t* po = out.data_ptr<scalar_t>();
    for (int64_t i = 0; i < a.numel(); ++i) po[i] = pa[i] + pb[i];
  });
  return out;
}
```

这就是一个完整的 kernel 骨架：检查输入、分配输出、按 dtype 分派、取指针、循环。总纲里的 `scale_shift_cpu` 多了一层 `parallel_for`，其余完全一样。

`demo.cpp` 用 `0, 1, 2, …` 填满几个形状为 `{2, 3}` 的 tensor，再算加法和乘法，最后两行故意传错类型：

```text title="输出"
add Float: 0 2 4 6 8 10
add Double: 0 2 4 6 8 10
mul Float: 0 1 4 9 16 25
caught: add not implemented for Long
caught: expected Double but found Float
```

- 第四行来自宏的 `default` 分支：没有为 `Long` 编译 kernel。
- 第五行来自 `data_ptr`：对一个 `Float` 的 tensor 写了 `data_ptr<double>()`。

`add` 和 `mul` 的代码几乎重复，只差一个运算符。[《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)会接着处理：怎样按设备选择实现，以及怎样把算子当成值来传。

## 八、变参模板与编译期约束（进阶，可先跳过）

写 kernel 用不到这一章。读 `c10` 的工具代码时，会碰到下面这些写法。

### 1. `if constexpr`：编译时选分支

第三章见过它。补充一条限制：

```cpp title="ex09_if_constexpr.cpp（节选）"
template <typename T>
T half(T x) {
  if constexpr (std::is_integral_v<T>) {
    return x >> 1;           // 只对整数合法
  } else {
    return x * T(0.5);
  }
}
```

`half(7)` 得到 3，`half(7.0)` 得到 3.5。用 `double` 调用时，`x >> 1` 是非法的，但这一支没有被选中，所以不报错。

**这只在模板里成立，而且条件要依赖模板参数。** 在普通函数里，没选中的那一支照样要能编译。`AT_DISPATCH` 的 lambda 写在普通函数里时也一样：每个 `case` 里的 `scalar_t` 已经是具体类型。所以某个类型要走特殊写法，就把计算挪进一个函数模板 `template <typename T> void kernel(…)`，在里面写 `if constexpr`。

### 2. 变参模板：任意个参数

`typename... Args` 表示零个或多个类型。`make_intrusive` 就靠它把任意参数转交给构造函数：

```cpp title="minic10/util/intrusive_ptr.h 的 make_intrusive"
template <class T, class... Args>
intrusive_ptr<T> make_intrusive(Args&&... args) {
  return intrusive_ptr<T>::make(std::forward<Args>(args)...);
}
```

后面的 `...` 表示把前面的写法对每个参数重复一遍。`make_intrusive<StorageImpl>(data, nbytes)` 有两个参数，就展开成 `make(std::forward<A0>(a0), std::forward<A1>(a1))`。

`std::forward` 的作用是保持参数原来的样子：传进来的是临时对象，转交时还是右值，可以移动；传进来的是有名字的变量，转交时还是左值，只会拷贝。这叫**完美转发**。`T` 要靠推导时，`T&&` 两种实参都能收，和[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)里只收临时对象的 `Tensor&&` 不同。

`TORCH_CHECK(cond, "expected ", a, " but got ", b)` 能接任意个参数，也是用变参模板逐个拼进字符串的。

> [!NOTE] 两种三个点
> 宏里的 `...` 和 `__VA_ARGS__` 是文本，预处理器不认识类型，也不认识尖括号。所以宏的参数里写 `std::pair<int, int> p;`，逗号会被当成参数分隔符。如果宏的最后一个参数不是 `...`，就会报 `too many arguments provided to function-like macro invocation`。模板里的 `...` 由编译器处理，每个参数的类型都知道。

### 3. `requires` 与 `enable_if`：限制 `T` 能是什么

C++20 用 `requires` 写明条件，不满足就不能用：

```cpp title="ex10_requires_err.cpp（节选）"
template <typename T>
  requires std::is_floating_point_v<T>
T half(T x) { return x * T(0.5); }

int main() { half(7); }
```

```text title="clang++ 的报错"
ex10_requires_err.cpp:7:14: error: no matching function for call to 'half'
ex10_requires_err.cpp:5:3: note: candidate template ignored: constraints not satisfied [with T = int]
ex10_requires_err.cpp:4:12: note: because 'std::is_floating_point_v<int>' evaluated to false
```

PyTorch 里能找到这样的写法。`T` 是 `int64_t` 时返回普通的形状，是 `SymInt` 时返回符号形状：

```cpp title="aten/src/ATen/core/TensorBase.h"
template <typename T>
    requires std::is_same_v<T, c10::SymInt>
c10::SymIntArrayRef sizes(const TensorBase& t) { return t.sym_sizes(); }
template <typename T>
    requires std::is_same_v<T, int64_t>
IntArrayRef sizes(const TensorBase& t) { return t.sizes(); }
```

更早的代码用 `std::enable_if_t<条件, 类型>` 表达同一个意思：条件成立时它就是后面那个类型，不成立时这个函数退出候选。读到它，就当成 `requires` 来读。

同一个条件要用很多次时，可以给它起个名字，这就是 `concept`。名字能直接写在 `typename` 的位置上：

```cpp title="c10/util/safe_conv.h（节选）"
template <typename T>
concept SafeConvIntegral = std::is_integral_v<T> && !std::is_same_v<T, bool>;
// ...
template <detail::SafeConvIntegral To, detail::SafeConvIntegral From>
// ...
C10_HOST_DEVICE To safe_conv(From f, const char* name = nullptr) {
```

`detail::SafeConvIntegral To` 等于 `typename To` 加上一句 `requires detail::SafeConvIntegral<To>`：`To` 必须是整数，而且不能是 `bool`。

### 4. `SmallVector`：把前几个元素放在对象里

`c10::DimVector` 是 `SmallVector<int64_t, 5>`。5 是模板参数，决定对象里预留多大的位置：

![SmallVector 的内联缓冲区与溢出到堆](/img/in-post/cpp-templates-small-vector-layout.svg)

- 不超过 5 个元素时，数据就放在对象自己里面，不申请堆内存。绝大多数 tensor 不超过 5 维，所以算形状时几乎不碰堆。
- 放第 6 个元素时，才到堆上申请一块更大的，把前 5 个搬过去。

### 5. `decltype` 与 `std::declval`：从表达式得到类型

#### 5.1 `decltype`：表达式是什么类型

`decltype(表达式)` 写在需要类型的地方，结果是这个表达式的类型。编译器只看类型，**不执行**这个表达式：

```cpp title="ex15_decltype.cpp（节选）"
int calls = 0;
float load(int i) { ++calls; return 0.5f * i; }

int main() {
  decltype(load(3)) x = 2;      // ① load(3) 返回 float，所以 x 是 float
  decltype(&load) f = &load;    // ② f 是函数指针 float (*)(int)
  std::printf("x=%g calls=%d\n", x, calls);
  float y = f(3);
  std::printf("y=%g calls=%d\n", y, calls);
}
```

```text title="输出"
x=2 calls=0
y=1.5 calls=1
```

- ① 里写了 `load(3)`，但 `calls` 还是 0：`load` 没有被调用，编译器只查了它的返回类型。
- ② 是源码里很常见的用法：函数指针的类型写起来长，用 `decltype(&函数名)` 让编译器去查。

它和 `auto` 的区别：`auto` 从初始值推出变量的类型，必须有初始值；`decltype` 得到的是类型本身，可以放进尖括号里。

PyTorch 用 XNNPACK 时就这样写。XNNPACK 是 C 库，对象要调用 `xnn_delete_subgraph` 释放，于是交给带删除器的 `unique_ptr`（见[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)）。它的第二个模板参数是删除器的类型：

```cpp title="aten/src/ATen/native/xnnpack/Activation.cpp（节选）"
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> subgraph(
      subgraph_ptr, &xnn_delete_subgraph);
```

尖括号里要的是类型，圆括号里要的是值：前面是「指向这种函数的指针」这个类型，后面是函数的地址。

> [!NOTE] decltype 会保留引用
> 表达式的结果是引用时，`decltype` 得到的也是引用类型。对 `std::vector<float> v`，`decltype(v[0])` 是 `float&`，不是 `float`。所以源码里常在外面再套一层 `std::remove_reference_t<…>` 或 `std::decay_t<…>`，把引用去掉；后者还会去掉最外层的 `const`。

#### 5.2 `std::declval`：没有对象，也能写出表达式

在模板里想知道「`C` 的 `begin()` 返回什么类型」，得先写出一个调用 `begin()` 的表达式，可是手里没有 `C` 的对象。写 `C()` 造一个不可靠，因为 `C` 不一定有默认构造函数：

```cpp title="ex16_declval_err.cpp（节选）"
struct Buffer {
  Buffer(float* p, int n) : p_(p), n_(n) {}
  float* begin() { return p_; }
  // ...
};

template <typename C>
struct Bad  { using Iter = decltype(C().begin()); };                 // ① 要求 C 有默认构造函数
template <typename C>
struct Good { using Iter = decltype(std::declval<C>().begin()); };   // ② 不要求

Good<Buffer>::Iter a;   // float*
Bad<Buffer>::Iter b;    // 编译失败
```

```text title="clang++ 的报错（节选）"
ex16_declval_err.cpp:11:37: error: no matching constructor for initialization of 'Buffer'
ex16_declval_err.cpp:16:1: note: in instantiation of template class 'Bad<Buffer>' requested here
```

`std::declval<C>()` 的意思是「假设这里有一个 `C`」。它只有声明、没有实现，只能写在 `decltype` 这种不执行的地方。

`c10::enumerate` 就用它查出迭代器的类型。`Range` 是要遍历的容器：

```cpp title="c10/util/Enumerate.h（节选）"
template <class Range>
class RangeEnumerator {
  Range r_;
  using BeginIteratorType = decltype(std::declval<Range>().begin());
  using EndIteratorType = decltype(std::declval<Range>().end());
```

#### 5.3 合起来用：检查 `T` 支不支持某个操作

如果 `C` 没有 `begin()`，`decltype(std::declval<C>().begin())` 就写不成立。把它放在模板参数的默认值里，效果和 `requires` 一样：不满足的类型用不了这个函数。

```cpp title="ex17_detect_err.cpp（节选）"
template <typename C, typename = decltype(std::declval<C>().begin())>
void print_all(C c) {
  for (auto v : c) std::printf("%g ", v);
}

int main() {
  print_all(std::vector<float>{1, 2});   // 有 begin()，可以
  print_all(7);                          // int 没有 begin()
}
```

```text title="clang++ 的报错"
ex17_detect_err.cpp:12:3: error: no matching function for call to 'print_all'
ex17_detect_err.cpp:6:6: note: candidate template ignored: substitution failure [with C = int]: member reference base type 'int' is not a structure or union
```

第二个模板参数没有名字，因为后面用不到它，写它只为了让编译器试一次。代入失败时，编译器不会当场报错，只是把这个函数从候选里去掉（`candidate template ignored`）。这条规则叫 **SFINAE**（Substitution Failure Is Not An Error，代入失败不算错误），`enable_if` 靠的也是它。这里没有别的候选，所以最后还是报了错。

上一节的 `SmallVector` 有一个接受任意容器的构造函数，它的条件就是这样写的：

```cpp title="c10/util/SmallVector.h（裁短）"
  template <
      typename Container,
      std::enable_if_t<
          std::is_convertible_v<
              typename std::iterator_traits<
                  decltype(std::declval<Container>()
                               .begin())>::iterator_category,
              std::input_iterator_tag> &&
              // ... 对 end() 再检查一遍
          int> = 0>
  explicit SmallVector(Container&& c) : SmallVectorImpl<T>(N) {
    this->append(c.begin(), c.end());
  }
```

从最里面往外读：

1. `std::declval<Container>().begin()`：假设有一个 `Container`，调用它的 `begin()`。
2. `decltype(…)`：取返回值的类型，也就是迭代器的类型。
3. `std::iterator_traits<…>::iterator_category` 与 `std::is_convertible_v<…>`：查这种迭代器能不能用来逐个读元素。
4. `std::enable_if_t<…, int> = 0`：都满足时，这个构造函数才参加候选。

合起来是一句话：`Container` 要有 `begin()` 和 `end()`，而且能从头读到尾。

## 九、本文小结

回到开头的两个问题。

**`scalar_t` 是哪一行定义的？** 在 `AT_DISPATCH_CASE` 展开出的 `using scalar_t = ScalarTypeToCPPTypeT<enum_type>;`。每个 `case` 里各有一行，类型从「枚举到类型」的表里查出来。

**lambda 被编译了几次？** `AT_DISPATCH_FLOATING_TYPES` 是两次。宏把它的文本贴进两个 `case`，成了两个 lambda，一个的 `scalar_t` 是 `double`，一个是 `float`。换成支持更多 dtype 的宏，就编译更多次。

运行时的 dtype 由 `switch` 选中一个 `case`，之后执行的就是为这个类型专门编译的代码。

把各章连起来，一个 kernel 从源码到运行要经过这些步骤：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：模板从定义到运行期调用的全过程：填实参、实例化、链接合并与入口 switch
flowchart TB
    subgraph CT["编译期：每个翻译单元各做一遍"]
        direction TB
        DEF["<b>模板定义（头文件）</b><br/>• template &lt;typename T&gt; void kernel(...)<br/>• 本身不生成机器码"]
        ARG["<b>模板实参</b><br/>• 类型 float<br/>• 值 N = 4<br/>• lambda 的闭包类型"]
        INST["<b>实例化</b><br/>• 代入实参，选主模板或特化<br/>• if constexpr 去掉不适用的分支"]
        OBJ["<b>目标文件 a.o、b.o</b><br/>kernel&lt;float&gt;、kernel&lt;double&gt; 各是一个弱符号"]
        DEF -- "被使用时才触发（第二章）" --> INST
        ARG -- "从调用实参推导，或显式写 &lt;T&gt;（第二、三章）" --> INST
        INST -- "每组实参生成一份函数" --> OBJ
    end
    LNK["<b>链接</b><br/>各目标文件里的同名弱符号只保留一份"]
    LIB["<b>libtorch_cpu.so</b><br/>kernel&lt;float&gt; 与 kernel&lt;double&gt;：两份独立的机器码"]
    OBJ --> LNK
    LNK --> LIB
    subgraph RT["运行期：每次调用 kernel 入口执行一次"]
        direction TB
        DT["<b>dtype 的值</b><br/>input.scalar_type() 返回 ScalarType::Float"]
        SW["<b>AT_DISPATCH_FLOATING_TYPES</b><br/>展开成 switch，每个 case 里定义 scalar_t 并调用对应实例"]
        DT --> SW
    end
    SW -- "case Float：调 kernel&lt;float&gt;（第五章）" --> LIB
```

写 kernel 时照这几条做：

1. 先查 dtype 是否支持，再选列得刚刚好的分派宏；要支持半精度，就用带 `HALF` 或 `AND2` 的版本。
2. 取指针写 `data_ptr<scalar_t>()`；只读的输入用 `const_data_ptr<scalar_t>()`。
3. 传进来的 `double` 参数先转成 `scalar_t` 再参与运算，否则 `float` 的数据会被提升成 `double` 来算。
4. 当场用完的 lambda 用 `[&]`；会晚于当前函数运行的，按值捕获。
5. `IntArrayRef` 只当参数和临时变量用，要保存就 `.vec()`。

看到这些报错，对应的原因是：

| 报错 | 原因 | 怎么办 |
|---|---|---|
| `couldn't infer template argument 'T'` | `T` 不在参数里，推不出来 | 写明类型，如 `data_ptr<float>()` |
| `undefined reference to 'float twice<float>(float)'` | 模板的定义不在头文件里 | 把定义移到头文件，或者显式实例化 |
| `non-type template argument is not a constant expression` | 把运行时的值当成模板参数 | 用 `switch` 列出每种取值 |
| `"xxx" not implemented for 'Half'` | 分派宏没有列这个 dtype | 换一个列得更全的宏 |
| `expected scalar type Float but found Double` | `data_ptr<T>()` 的 `T` 与 dtype 不一致 | 在分派宏里用 `scalar_t` |
| 几百行，第一条 `error` 指向标准库或 PyTorch 的头文件 | 传给模板的类型不支持里面的某个操作 | 顺着 `requested here` 找到自己文件的那一行 |

Table: 模板与分派的常见报错

**配套代码**：小例子在 [ai-learning-labs 的 `cpp-for-ai-infra/06-templates/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/06-templates)，第七章的 `add` 和 `mul` 在同一仓库的 `mini-c10/06-kernel-by-dtype/`。有 C++20 编译器的笔记本就能跑。

## 十、自测

1. 程序里只写了 `add(fa, fb, fo, 2)` 和 `add(fb, fa, fo, 2)`，四个数组都是 `float`。编译器生成几份 `add`？

   <details markdown="1"><summary>答案</summary>

   一份。两次调用的 `T` 都是 `float`，用的是同一个 `add<float>`。

   </details>

2. `at::Tensor x;` 之后写 `auto p = x.data_ptr();`，它能编译，`p` 是什么类型？为什么第二章的例子不行？

   <details markdown="1"><summary>答案</summary>

   是 `void*`。`TensorBase` 除了模板版本，还有一个不带参数的普通成员函数 `void* data_ptr() const`。第二章的 `Tensor` 只有模板版本，没有写 `T` 就推不出来。

   </details>

3. 能不能写 `ScalarTypeToCPPTypeT<x.scalar_type()>`？

   <details markdown="1"><summary>答案</summary>

   不能。`x.scalar_type()` 是运行时的值，模板参数必须编译时确定。要先用 `switch` 分到某个 `case`，那里的枚举值是常量。

   </details>

4. 一个 kernel 用了 `AT_DISPATCH_FLOATING_TYPES`，开头还检查了 `x.is_floating_point()`。传入 `float16` 的 tensor 会怎样？

   <details markdown="1"><summary>答案</summary>

   检查能通过，因为 `Half` 也是浮点。接着走到宏的 `default` 分支，抛出 `not implemented for 'Half'`。要支持它，换成 `AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, …)`。

   </details>

5. 下面的函数错在哪？

   ```cpp title="返回一个 lambda"
   std::function<int()> make_counter() {
     int n = 0;
     return [&] { return ++n; };
   }
   ```

   <details markdown="1"><summary>答案</summary>

   lambda 引用了局部变量 `n`，函数返回后 `n` 就没了，之后再调用就是悬垂引用。改成按值捕获：`[n]() mutable { return ++n; }`，`mutable` 允许修改闭包里的那一份。

   </details>

6. `c10::IntArrayRef s = {2, 3};` 单独写成一行，和 `at::empty({2, 3})`，为什么前一个有问题、后一个没有？

   <details markdown="1"><summary>答案</summary>

   花括号的临时数组活到语句结束。后一个在同一条语句里就用完了；前一个留下了 `s`，下一行再用时数组已经销毁。

   </details>

7. `int n = 0; decltype(++n) r = n;` 执行后，`n` 是多少？`r` 是什么类型？

   <details markdown="1"><summary>答案</summary>

   `n` 还是 0，`decltype` 里的 `++n` 不执行。`++n` 的结果是引用，所以 `r` 的类型是 `int&`，它是 `n` 的别名。

   </details>

[^q0]: 尖括号里是传给模板的类型。编译器为用到的每个类型各生成一份代码；Java 泛型则擦除类型，只有一份。`data_ptr` 的 `T` 不在参数里，推导不出来，所以要写明。详见[第二章](#二函数模板与实例化)。
[^q1]: 用 `switch` 列出支持的每种 dtype。每个 `case` 上的枚举值是编译时的常量，可以拿去查「枚举到类型」的表，得到 `float` 或 `double`。详见[第三章](#三枚举到类型的映射)和[第五章](#五展开-at_dispatch_floating_types)。
[^q2]: 捕获了函数体用到的外部变量的引用。它安全，因为 `AT_DISPATCH` 的 lambda 在同一条语句里就调用完，`at::parallel_for` 也要等所有线程做完才返回。详见[第四章](#四lambda捕获与生命周期)。
[^q3]: 由宏在每个 `case` 里用 `using scalar_t = …` 定义。`AT_DISPATCH_FLOATING_TYPES` 把 lambda 的文本贴了两份，各编译一次，一份是 `double`，一份是 `float`。详见[第五章](#五展开-at_dispatch_floating_types)和[第九章](#九本文小结)。
