---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（01）：读 C++ 源码需要的语法——类、引用、尖括号与 lambda"
subtitle: "The C++ Syntax You Need to Read Source: Classes, References, Angle Brackets and Lambdas"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-02
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 PyTorch v2.14.0 发布于本文日期之后。

下面 14 行是一个 PyTorch 的 C++ 算子，对输入的每个数算 `alpha * x + beta`：

```cpp title="scale_shift_cpu：本文最后要读通的 14 行"
at::Tensor scale_shift_cpu(const at::Tensor& x, double alpha, double beta) {
  TORCH_CHECK(x.is_floating_point(), "expected floating point tensor");
  auto x_c = x.contiguous();
  auto out = at::empty_like(x_c);
  AT_DISPATCH_FLOATING_TYPES(x_c.scalar_type(), "scale_shift_cpu", [&] {
    const scalar_t* in = x_c.data_ptr<scalar_t>();
    scalar_t* o = out.data_ptr<scalar_t>();
    at::parallel_for(0, x_c.numel(), 4096, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i)
        o[i] = static_cast<scalar_t>(alpha) * in[i] + static_cast<scalar_t>(beta);
    });
  });
  return out;
}
```

在 Python 里这只是一句 `alpha * x + beta`。换成 C++，会 Java 或 Python 的人大约能猜出第 9、10 行是个循环，其余的符号基本不认识：

- `const at::Tensor& x` 里的 `const` 和 `&` 是什么意思，去掉行不行？[^q0]
- `data_ptr<scalar_t>()` 的尖括号里为什么能放东西？[^q1]
- `[&] { ... }` 是什么？它写在函数的参数里，什么时候执行？[^q2]
- `TORCH_CHECK` 和 `AT_DISPATCH_FLOATING_TYPES` 为什么全是大写？[^q3]

C++ 的语法有很多，读 PyTorch 和 vLLM 的源码常碰到的是一小部分。本文只讲这一部分，而且只要求读懂，不要求会写。要回答的核心问题是：

> **不查资料，怎样读懂 `scale_shift_cpu` 这 14 行？[^q4]**

读本文不需要学过 C++，会一门有类和函数的语言（Java、Python 都行）就够。

## 一、总览

本文每章解决这段代码里的一类写法，用一个 5 到 30 行、能直接编译运行的小程序来讲，最后一章回到这 14 行。顺序按「后面的例子要用到前面的写法」来排：先让一个程序跑起来，再看数据怎样传进函数，再看数据和函数怎样合成一个类，然后是越来越长的名字，最后是把一段代码当参数传。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一章认识一类写法，最后一章全部用上
flowchart TB
    C2["<b>第一个能跑的 C++ 程序（第二章）</b><br/>• 一条命令编译，得到一个程序<br/>• include、main、printf<br/>• 报错先看第一条"]
    C3["<b>值、引用与指针（第三章）</b><br/>• 同一个计数器，三种传法各改一次<br/>• 星号和 and 号各有两个意思<br/>• const 限制了什么"]
    C4["<b>类（第四章）</b><br/>• 构造函数与初始化列表<br/>• 析构函数什么时候运行<br/>• 点、箭头、继承、运算符重载"]
    C5["<b>命名空间与尖括号（第五章）</b><br/>• 双冒号左边是谁<br/>• 尖括号里填的是类型<br/>• auto、范围 for、结构化绑定"]
    C6["<b>lambda、宏与类型转换（第六章）</b><br/>• 方括号决定能用外面的哪些变量<br/>• 全大写的多半是宏<br/>• 两种 cast"]
    C7["<b>逐行读 scale_shift_cpu（第七章）</b><br/>• 先读不依赖 PyTorch 的骨架<br/>• 再读真实的 14 行"]
    C2 -->|"能跑程序了，看数据怎么传进函数"| C3
    C3 -->|"把数据和改它的函数放到一起"| C4
    C4 -->|"类多了，名字越来越长"| C5
    C5 -->|"函数也能当参数传"| C6
    C6 -->|"每种写法都见过了"| C7
    classDef learn fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef use fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2,C3,C4,C5,C6 learn
    class C7 use
```

**说明**：

- **第一个能跑的 C++ 程序**：C++ 要先编译再运行，报错也多半出在编译时（[第二章](#二第一个能跑的-c-程序)）。
- **值、引用与指针**：C++ 传参默认是拷贝一份，这是和 Java、Python 最大的不同（[第三章](#三值引用与指针)）。
- **类**：和 Java 的类很像，多出来的是析构函数：对象什么时候销毁是确定的（[第四章](#四类)）。
- **命名空间与尖括号**：`at::`、`<float>` 这些让名字变长的部分怎么读（[第五章](#五命名空间与尖括号)）。
- **lambda、宏与类型转换**：开头那段代码里最难认的三种写法（[第六章](#六lambda宏与类型转换)）。
- **逐行读**：把前面的写法对到每一行上，并指出哪些问题要到后面的文章才能回答（[第七章](#七逐行读-scale_shift_cpu)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 主线与章节安排 |
| 二 | 第一个能跑的 C++ 程序 | 一条命令编译、运行<br/>这五行里有什么<br/>报错先看第一条 |
| 三 | 值、引用与指针 | 同一个计数器改三次<br/>为什么输出是 0 1 2 2 3<br/>`&` 和 `*` 各有两个意思<br/>const 限制了什么 |
| 四 | 类 | 一个会打印的类<br/>构造函数与初始化列表<br/>析构函数什么时候运行<br/>`this`、`.` 与 `->`<br/>继承与运算符重载<br/>类里常见的关键字 |
| 五 | 命名空间与尖括号 | `a::b` 怎么读<br/>尖括号里填的是类型<br/>auto、范围 for、结构化绑定 |
| 六 | lambda、宏与类型转换 | lambda：写在参数里的函数<br/>宏：全大写的多半是它<br/>两种 cast |
| 七 | 逐行读 scale_shift_cpu | 不依赖 PyTorch 的骨架<br/>真实的 14 行<br/>运行结果<br/>留给后面的问题 |
| 八 | 本文小结 | 一张对照表、配套代码 |
| 九 | 自测 | 八道题 |

Table: 本文的章节安排

## 二、第一个能跑的 C++ 程序

### 1. 一条命令编译、运行

把下面五行存成 `ex01_hello.cpp`：

```cpp title="ex01_hello.cpp"
#include <cstdio>

int main() {
  std::printf("hello, %d + %d = %d\n", 1, 2, 1 + 2);
}
```

Python 可以直接运行源文件，C++ 不行，要先用编译器把它变成一个可执行文件，再运行这个文件：

```bash title="先编译，再运行"
c++ -std=c++20 ex01_hello.cpp -o hello
./hello
```

```text title="输出"
hello, 1 + 2 = 3
```

第一条命令从左到右读：

- `c++`：编译器。Linux 上通常是 g++，macOS 上是 clang++，两者的参数基本相同。
- `-std=c++20`：按 C++20 标准编译。PyTorch v2.14.0 要求 C++20，本系列都用它。
- `ex01_hello.cpp`：源文件。
- `-o hello`：产物叫 `hello`。不写的话叫 `a.out`。

编译成功时，这条命令什么都不打印。`hello` 里是 CPU 能直接执行的机器码，运行它不再需要编译器，也没有解释器或虚拟机。

这条命令内部其实分四步，每一步都可能出不同的错，见[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)。

### 2. 这五行里有什么

- **`#include <cstdio>`**：把标准库的 `cstdio` 这个头文件包含进来，里面有 `printf` 的声明。作用接近 `import`：用到哪个库，就先包含它的头文件。
- **`int main()`**：程序从这里开始执行，一个程序只能有一个。前面的 `int` 是返回值类型，C++ 的函数把返回类型写在名字前面。
- **`std::printf`**：`std` 是标准库的命名空间，`std::printf` 就是「标准库里的 `printf`」。
- **`%d`**：占位符，按顺序用后面的参数填上。

| 占位符 | 填什么 | 占位符 | 填什么 |
|---|---|---|---|
| `%d` | 整数 | `%s` | 字符串 |
| `%g` | 小数 | `%p` | 地址 |
| `%02x` | 两位十六进制数 | `%zu` | 大小（`sizeof` 的结果） |

Table: 本系列用到的 printf 占位符

`\n` 是换行。每条语句以分号结尾，用花括号分块，缩进不影响含义，这几点和 Java 一样。

### 3. 报错先看第一条

C++ 的报错以长出名，但一个错误常常引出一串。下面的程序只有一个错：用了 `std::vector`（动态数组），忘了写 `#include <vector>`：

```cpp title="ex01_err.cpp：只有一个错误"
#include <cstdio>

int main() {
  std::vector<int> v;
  v.push_back(1);
  std::printf("%d\n", v[0]);
}
```

```text title="clang 报了五条（省去每条下面的源码行）"
ex01_err.cpp:4:8: error: no member named 'vector' in namespace 'std'
ex01_err.cpp:4:18: error: expected '(' for function-style cast or type construction
ex01_err.cpp:4:20: error: use of undeclared identifier 'v'
ex01_err.cpp:5:3: error: use of undeclared identifier 'v'
ex01_err.cpp:6:23: error: use of undeclared identifier 'v'
5 errors generated.
```

一条报错的开头是「文件名:行号:列号」，后面是原因。第一条说 `std` 里没有 `vector`，这是真正的原因。编译器因此没看懂第 4 行，不知道 `v` 是什么，后面每次用到 `v` 都再报一次。

加上 `#include <vector>`，五条一起消失。g++ 报出来的条数和措辞不同，它还会在第一条下面直接提示 `this is probably fixable by adding ‘#include <vector>’`。

所以改 C++ 的编译错误可以这么做：

1. 翻到最上面，找第一条带 `error` 的。
2. 只改这一条，重新编译。
3. 还有报错，再看新的第一条。

## 三、值、引用与指针

### 1. 同一个计数器改三次

`Counter` 里有一个整数 `n` 和一个让它加一的函数 `inc`。下面三个函数都对它调用 `inc()`，只有参数的写法不同：

```cpp title="ex02_value_ref_ptr.cpp"
#include <cstdio>

struct Counter {
  int n = 0;
  void inc() { n = n + 1; }
};

void byValue(Counter c) { c.inc(); }
void byRef(Counter& c) { c.inc(); }
void byPtr(Counter* c) { c->inc(); }

int main() {
  Counter a;
  byValue(a);
  std::printf("%d ", a.n);
  byRef(a);
  std::printf("%d ", a.n);
  byPtr(&a);
  std::printf("%d ", a.n);

  Counter b = a;
  b.inc();
  std::printf("%d %d\n", a.n, b.n);
}
```

```text title="输出"
0 1 2 2 3
```

`struct Counter { … };` 定义了一个类，下一章细讲。注意 `Counter a;` 这一行就已经造好了一个对象，不需要 `new`。

### 2. 为什么输出是 0 1 2 2 3

![三种传参方式下，函数拿到的是什么：byValue 拿到一份拷贝，改的是拷贝；byRef 的 c 是 a 的另一个名字；byPtr 的 c 存着 a 的地址](/img/in-post/cpp-syntax-for-reading-source-value-ref-ptr.svg)

**说明**：

- **`byValue(Counter c)`，按值传**：进函数时把 `a` 整个拷贝一份给 `c`。加一加在拷贝上，函数结束拷贝就没了，`a.n` 还是 0。
- **`byRef(Counter& c)`，按引用传**：`Counter&` 读作「`Counter` 的引用」。`c` 不是新对象，只是 `a` 的另一个名字，改 `c` 就是改 `a`，`a.n` 变成 1。
- **`byPtr(Counter* c)`，按指针传**：`Counter*` 读作「指向 `Counter` 的指针」。`c` 是一个新变量，里面存着 `a` 的地址，沿着地址找过去改，`a.n` 变成 2。
- **`Counter b = a;`**：赋值也是拷贝。`b` 是一个独立的新对象，`b` 加到 3 时 `a` 还是 2。

前两种写法的调用处一模一样，都是 `f(a)`。会不会改到 `a`，要看函数的参数类型里有没有 `&`。

> [!NOTE] Java 经验参照：Java 的对象变量更像 C++ 的指针
> Java 里 `Counter b = a;` 之后，`a` 和 `b` 指向同一个对象，改一个另一个也变。C++ 里同样的一行会拷贝出两个对象。C++ 的变量里装的是对象本身，想共享就得写出 `&` 或 `*`。

### 3. `&` 和 `*` 各有两个意思

这两个符号出现在类型后面和变量前面时，意思不同：

| 符号 | 跟在类型后面 | 放在变量前面 |
|---|---|---|
| `&` | `int& r = x;`<br/>`r` 是 `x` 的引用 | `&x`<br/>取 `x` 的地址 |
| `*` | `int* p = &x;`<br/>`p` 是指针，存着 `x` 的地址 | `*p`<br/>`p` 指向的那个对象，也就是 `x` |

Table: & 与 * 的两种含义

所以上面的 `byPtr(&a)` 是把 `a` 的地址传进去。看下面三行，`x` 最后是 9：

```cpp title="引用和指针改的都是同一个 x"
int x = 7;
int* p = &x;   // p 存着 x 的地址
*p = 8;        // 改 p 指向的那个 int，x 变成 8
int& r = x;    // r 是 x 的另一个名字
r = 9;         // x 变成 9
```

引用和指针都能让函数改到外面的对象，区别有两点：

- **指针可以是空的**，写作 `nullptr`，相当于 Java 的 `null`。引用一定对应着某个对象。
- **指针可以改指别处**，还能当数组用：`p[i]` 是从 `p` 开始数第 `i` 个元素。开头那段代码里的 `in[i]` 和 `o[i]` 就是这么用的，`in` 是输入数据第一个数的地址。

另外还有 `&&`。跟在类型后面时（`Tensor&& t`），它是右值引用，和移动有关，在[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)里讲；在表达式里就是普通的「并且」。

### 4. const 限制了什么

拷贝一个大对象很慢，传引用又可能被函数改掉。C++ 最常见的参数写法兼顾两头：`const T&`，不拷贝，也不许改。

```cpp title="ex03_const.cpp"
#include <cstdio>

struct Counter {
  int n = 0;
  void inc() { n = n + 1; }
  int get() const { return n; }      // 承诺不改这个对象
};

int read(const Counter& c) {         // 不拷贝，也不许改
  return c.get();
}

int main() {
  Counter a;
  a.inc();
  std::printf("%d\n", read(a));      // 输出 1
}
```

`const` 出现在两个位置：

- **参数里的 `const Counter&`**：在 `read` 里，不能通过 `c` 修改这个对象。
- **函数名后面的 `const`**：`int get() const` 承诺这个成员函数不改对象。`c` 是 `const` 的，所以只能调用带这个承诺的函数。

如果在 `read` 里调用 `c.inc()`，编译就通不过。两个编译器的说法不一样：

```text title="clang"
error: 'this' argument to member function 'inc' has type 'const Counter', but function is not marked const
```

```text title="g++"
error: passing ‘const Counter’ as ‘this’ argument discards qualifiers [-fpermissive]
```

两条说的是同一件事：`c` 是只读的，`inc` 没有承诺不改它。g++ 的 `qualifiers` 指的就是 `const`。看到 `discards qualifiers`，先找少了哪个 `const`。

`const` 也可以加在指针指向的东西上：`const float* in` 表示只能通过 `in` 读那些数，不能写。`in` 自己可以改，比如 `++in` 指向下一个数。

## 四、类

### 1. 一个会打印的类

`Buffer` 假装管理一块内存：创建时打印一行，销毁时也打印一行。

```cpp title="ex04_class.cpp"
#include <cstdio>
#include <string>

class Buffer {
 public:
  Buffer(std::string name, int size) : name_(name), size_(size) {
    std::printf("make %s, %d bytes\n", name_.c_str(), size_);
  }
  ~Buffer() { std::printf("free %s\n", name_.c_str()); }

  int size() const { return size_; }

 private:
  std::string name_;
  int size_;
};

int main() {
  Buffer a("a", 16);
  {
    Buffer b("b", 32);
    std::printf("inner: %d\n", a.size() + b.size());
  }
  std::printf("end of main\n");
}
```

```text title="输出"
make a, 16 bytes
make b, 32 bytes
inner: 48
free b
end of main
free a
```

先看和 Java 差不多的部分：

- **`public:` 和 `private:`** 管从它开始、到下一个标签为止的所有成员，不用每个成员前面都写。
- **成员名后面的下划线**（`name_`）是命名习惯，表示这是私有成员，没有语法作用。
- **类定义结尾有一个分号**：`};`。漏掉它是初学者最常见的错误之一。
- **`Buffer a("a", 16);`** 创建对象，括号里是构造函数的参数。有时写成花括号 `Buffer a{"a", 16};`，读的时候当成一回事。

`struct` 和 `class` 只有一点不同：不写标签时，`struct` 的成员默认是 `public`，`class` 默认是 `private`。PyTorch 两种都用，看到 `struct` 不要以为它只装数据，`c10::TensorImpl` 就是一个有很多成员函数的 `struct`。

### 2. 构造函数与初始化列表

和类同名、没有返回类型的函数是构造函数。`Buffer` 的构造函数在参数和函数体之间，还有冒号开头的一段：

```cpp title="冒号后面是初始化列表"
Buffer(std::string name, int size) : name_(name), size_(size) { /* 函数体 */ }
```

`: name_(name), size_(size)` 叫**成员初始化列表**，读作「用参数 `name` 初始化成员 `name_`，用 `size` 初始化 `size_`」。它做的事相当于 Java 构造函数里的 `this.name = name; this.size = size;`，只是写在函数体前面。函数体开始运行时，成员都已经有值了。

> [!NOTE] 为什么不写在函数体里
> C++ 的成员是对象本身。写在函数体里，`name_` 会先被造成一个空字符串，再被赋值一次，多做一步。引用成员和 `const` 成员必须在创建时就有值，只能写在初始化列表里。

### 3. 析构函数什么时候运行

`~Buffer()` 是**析构函数**：类名前加波浪号，没有参数。它在对象销毁时自动运行，不需要手工调用。从输出能看出销毁发生在哪一行：

![Buffer 例子里两个对象各活到哪一行：b 在内层花括号结束时销毁，a 在 main 结束时销毁](/img/in-post/cpp-syntax-for-reading-source-lifetime.svg)

规则只有一条：**局部变量在它所在的那对花括号结束时销毁**；同一对花括号里有几个，后创建的先销毁。

所以 `free b` 出现在 `end of main` 之前，`free a` 出现在它之后。Java 的对象由垃圾回收器决定何时回收，C++ 的对象在哪一行销毁，看代码就能确定。

C++ 的类常在析构函数里释放内存、解锁、关文件。使用者只要让变量离开花括号，不会忘记。这种做法叫 RAII，PyTorch 释放显存、恢复 `no_grad` 状态都靠它，在[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)里展开。

### 4. `this`、`.` 与 `->`

访问成员有两种写法，看左边是什么：

```cpp title="对象用点，指针用箭头"
Counter a;
Counter* p = &a;
a.inc();       // a 是对象，用 .
p->inc();      // p 是指针，用 ->，等价于 (*p).inc()
```

引用是对象的另一个名字，所以也用 `.`。

`this` 在成员函数里表示当前对象，它是一个**指针**，所以写成 `this->n`。多数时候可以省略，直接写 `n`。源码里常见的 `return *this;` 是「返回当前对象自己」，这样可以连着调用：`a.add(10).add(5)`。

有些类不是指针，也能用 `->`，比如 PyTorch 的 `intrusive_ptr`。这种类叫智能指针，它自己规定了 `->` 做什么。下一节就讲怎样规定一个运算符的含义。

### 5. 继承与运算符重载

```cpp title="ex05_inherit_operator.cpp"
#include <cstdio>

struct Impl {
  int refcount = 1;
};
struct TensorImpl : Impl {           // TensorImpl 继承 Impl
  int numel = 0;
};

struct Vec {
  float x, y;
  Vec operator*(float k) const { return Vec{x * k, y * k}; }   // 定义 v * k 做什么
  float operator[](int i) const { return i == 0 ? x : y; }     // 定义 v[i] 做什么
};

int main() {
  TensorImpl t;
  std::printf("%d %d\n", t.refcount, t.numel);

  Vec v{1, 2};
  Vec w = v * 10;
  std::printf("%g %g\n", w[0], w[1]);
}
```

```text title="输出"
1 0
10 20
```

**继承**：类名后面的冒号相当于 Java 的 `extends`。`TensorImpl` 自己只写了 `numel`，但也有从 `Impl` 继承来的 `refcount`。在源码里常写成 `: public Impl`，`public` 表示父类的公开成员在子类里仍然公开。

**运算符重载**：`operator*` 是一个名字特殊的函数。定义了它，编译器看到 `v * 10` 就去调用 `v.operator*(10)`。Python 的 `__mul__` 和 `__getitem__` 是同一回事。所以读到两个 Tensor 相加的 `x + y`，要想到它背后是一次函数调用。

冒号到这里出现过三种用法，看位置就能分清：

| 写法 | 位置 | 含义 |
|---|---|---|
| `struct TensorImpl : Impl {` | 类名后面 | 继承 |
| `Buffer(int size) : size_(size) {` | 构造函数的参数后面 | 初始化列表 |
| `public:` | 单独一行 | 访问标签 |

Table: 冒号的三种用法

### 6. 类里常见的关键字

读源码时还会碰到下面这些词，先知道大意，用到时再回来查：

| 关键字 | 大意 | 在哪展开 |
|---|---|---|
| `virtual`、`override` | 子类可以改写这个函数、这里正在改写。Java 的方法默认就能改写，C++ 要写明 | [《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html) |
| `= default` | 让编译器生成这个函数 | [《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html) |
| `= delete` | 禁止使用这个函数，用了就编译失败 | ^^ |
| `explicit` | 不允许用这个构造函数悄悄做类型转换 | ^^ |
| `noexcept` | 承诺不抛异常 | ^^ |
| `static` | 用在类的成员上：属于类，不属于某个对象，同 Java | [《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)讲它在函数前的另一个意思 |
| `inline` | 允许这个函数的定义在多个 `.cpp` 里各出现一次 | ^^ |
| `constexpr` | 编译时就能算出来的值或函数 | [《模板与泛型编程》](/cpp-templates-and-generic-programming.html) |
| `mutable` | 写在成员变量前：即使对象是 `const`，这个成员也能改。引用计数、缓存、锁常这样写，因为改它们不影响对象表示的内容 | [《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html) |
| `friend` | 写在类里：允许指定的另一个类或函数访问自己的私有成员。Java 没有对应的写法 | [《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)里 `intrusive_ptr` 靠它改计数 |

Table: 类和函数前后常见的关键字

## 五、命名空间与尖括号

这一章的写法都在下面这个程序里：

```cpp title="ex06_names.cpp"
{% raw %}#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace mini {
template <class T>
T scale(T x, double k) { return static_cast<T>(x * k); }
}  // namespace mini

using Shape = std::vector<int>;      // 给一个长名字起别名

int main() {
  Shape shape{2, 3, 4};              // 装 int 的 vector
  int numel = 1;
  for (int s : shape) numel *= s;    // 依次取出每个元素
  std::printf("numel = %d\n", numel);

  std::printf("%g %d\n", mini::scale<float>(3, 0.5), mini::scale<int>(3, 0.5));

  std::unordered_map<std::string, int> bytes{{"float", 4}};
  auto it = bytes.find("float");     // 类型很长，让编译器推导
  std::printf("%s: %d bytes\n", it->first.c_str(), it->second);
  for (const auto& [name, size] : bytes) std::printf("%s: %d bytes\n", name.c_str(), size);
}{% endraw %}
```

```text title="输出"
numel = 24
1.5 1
float: 4 bytes
float: 4 bytes
```

### 1. `a::b` 怎么读

`a::b` 读作「`a` 里面的 `b`」。左边通常是下面两种之一：

| 左边是 | 例子 | 含义 |
|---|---|---|
| 命名空间 | `mini::scale`、`std::vector`、`at::Tensor` | 这个命名空间里的函数或类，相当于 Java 的包名 |
| 类或枚举 | `Device::str`、`ScalarType::Float` | 这个类的成员、这个枚举的一个值 |

Table: 双冒号左边的两种情况

用 `namespace mini { … }` 包起来的东西，在外面要写 `mini::`，在里面不用写。PyTorch 源码里最常见的三个是 `c10::`（最底层的公共部分）、`at::`（Tensor 和算子）和 `torch::`（autograd 等上层功能）。

`using` 也和名字有关，有两种用法：

- `using Shape = std::vector<int>;` 起别名，之后 `Shape` 就是 `std::vector<int>`。
- `typedef std::vector<int> Shape;` 是同一件事的老写法，新名字在最后。C 的头文件和较早的代码里常见。
- `using at::Tensor;` 把一个名字拿进来，之后可以直接写 `Tensor`。

### 2. 尖括号里填的是类型

`std::vector<int>` 是装 `int` 的动态数组，和 Java 的 `List<Integer>` 读法一样。`std::unordered_map<std::string, int>` 是键为字符串、值为整数的哈希表。

函数名后面也能跟尖括号。`mini::scale` 的定义前面有一行 `template <class T>`，说明 `T` 是一个**待定的类型**，调用时才填：

```cpp title="同一个函数，T 填两种类型"
mini::scale<float>(3, 0.5)   // T 是 float：3 * 0.5 = 1.5，保留小数，得 1.5
mini::scale<int>(3, 0.5)     // T 是 int：3 * 0.5 = 1.5，转成 int，得 1
```

所以 `f<float>(x)` 分三段读：函数 `f`、`T` 填 `float`、参数是 `x`。开头那段代码里的 `x_c.data_ptr<scalar_t>()` 就是「调用 `data_ptr`，类型填 `scalar_t`，没有参数」。

很多时候编译器能从参数猜出 `T`，尖括号可以不写。`data_ptr` 没有参数，猜不出来，必须写。

带 `template` 的函数和类叫**模板**。读源码时把它当成 Java 的泛型，大部分地方都能读对。两者的差别在于 C++ 会为 `float` 和 `int` 各编译出一份代码，所以才能在里面做真正的 `float` 运算。怎样写模板、什么时候会出错，在[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)里讲。

### 3. auto、范围 for、结构化绑定

这三种写法都是为了少写字：

- **`auto it = bytes.find("float");`**：让编译器从右边推出类型。`it` 的完整类型是 `std::unordered_map<std::string, int>::iterator`，写出来没有帮助。变量仍有固定的类型，只是没写在代码里，和 Python 的动态类型不同。
- **`for (int s : shape)`**：范围 `for`，依次取出每个元素，相当于 Python 的 `for s in shape`。
- **`for (const auto& [name, size] : bytes)`**：结构化绑定，把一对值拆成两个变量，相当于 Python 的 `for name, size in bytes.items()`。

`it` 像一个指向「键值对」的指针，`it->first` 是键，`it->second` 是值。

读 `auto` 时要看它后面有没有 `&`，规则和第三章一样：

| 写法 | 拿到的是什么 |
|---|---|
| `auto s` | 一份拷贝 |
| `auto& s` | 元素本身，可以改 |
| `const auto& s` | 元素本身，只读，不拷贝 |

Table: auto 后面有没有 & 的区别

## 六、lambda、宏与类型转换

### 1. lambda：写在参数里的函数

#### 1.1 怎么读

`in_two_halves` 把一段下标切成两半，每一半调用一次传进来的函数 `f`。这个 `f` 直接写在调用处：

```cpp title="ex07_lambda.cpp"
#include <cstdio>

// 把 [begin, end) 切成两半，各调用一次 f
template <class F>
void in_two_halves(int begin, int end, F f) {
  int mid = (begin + end) / 2;
  f(begin, mid);
  f(mid, end);
}

int main() {
  float in[4] = {1, 2, 3, 4};
  float out[4];
  float k = 10;

  in_two_halves(0, 4, [&](int b, int e) {
    std::printf("chunk [%d, %d)\n", b, e);
    for (int i = b; i < e; ++i) out[i] = in[i] * k;
  });

  std::printf("%g %g %g %g\n", out[0], out[1], out[2], out[3]);
}
```

```text title="输出"
chunk [0, 2)
chunk [2, 4)
10 20 30 40
```

`[&](int b, int e) { … }` 是一个 **lambda**，也就是没有名字的函数，相当于 Java 的 `(b, e) -> { … }`。它分三部分：

- **`[&]`**：捕获列表，决定函数体里能用外面的哪些变量。
- **`(int b, int e)`**：参数，和普通函数一样。没有参数时可以整个省掉，写成 `[&] { … }`。
- **`{ … }`**：函数体。

写下 lambda 时函数体不会执行，只是把它当作一个参数交给 `in_two_halves`。后者调用了两次 `f`，所以函数体跑了两次，第一次 `b = 0, e = 2`，第二次 `b = 2, e = 4`。

#### 1.2 `[&]` 收了什么

函数体用到了 `main` 里的三个变量：`in`、`out`、`k`。`[&]` 表示用到的外部变量都**按引用**捕获，函数体里的 `out` 就是 `main` 的 `out`：

![lambda 按引用捕获 in、out、k，两次调用各算一半，结果写进 main 的 out](/img/in-post/cpp-syntax-for-reading-source-lambda.svg)

捕获列表还有几种写法：

| 写法 | 含义 |
|---|---|
| `[]` | 不用外面的局部变量 |
| `[&]` | 用到的都按引用，能改外面的变量 |
| `[=]` | 用到的都拷贝一份 |
| `[k, &out]` | `k` 拷贝，`out` 按引用 |

Table: lambda 的捕获列表

> [!WARNING] 按引用捕获的变量必须还活着
> `[&]` 没有拷贝变量。如果 lambda 被存起来，等 `main` 里的变量销毁之后才执行，它访问的就是已经失效的内存。开头那段代码是安全的，因为 `parallel_for` 会等所有调用都结束才返回，那时 `x_c` 和 `out` 还在。

### 2. 宏：全大写的多半是它

`CHECK` 判断条件是否成立，不成立就打印行号和条件原文，然后退出。同一个程序的前半段演示类型转换，下一节讲：

```cpp title="ex08_macro_cast.cpp"
#include <cstdio>
#include <cstdlib>

// 条件不成立就打印原文和行号，然后退出
#define CHECK(cond)                                      \
  if (!(cond)) {                                         \
    std::printf("line %d: %s failed\n", __LINE__, #cond); \
    std::exit(1);                                        \
  }

int main() {
  double alpha = 2.7;
  std::printf("%d\n", static_cast<int>(alpha));          // 转换数值：小数部分丢掉

  float f = 1.0f;
  unsigned char* bytes = reinterpret_cast<unsigned char*>(&f);   // 把同一块内存当成 4 个字节看
  std::printf("%02x %02x %02x %02x\n", bytes[0], bytes[1], bytes[2], bytes[3]);

  int size = 3;
  CHECK(size > 0);
  CHECK(size == 4);
  std::printf("never printed\n");
}
```

```text title="输出"
2
00 00 80 3f
line 21: size == 4 failed
```

`#define` 定义的是**宏**。它不是函数，编译器真正开始编译之前，会把 `CHECK(size == 4)` 这几个字替换成下面这段代码：

```cpp title="CHECK(size == 4) 替换之后"
if (!(size == 4)) {
  std::printf("line %d: %s failed\n", 21, "size == 4");
  std::exit(1);
}
```

`__LINE__` 换成了所在的行号，`#cond` 把条件的原文变成了字符串。普通函数拿到的只是 `true` 或 `false`，看不到条件是怎么写的，这就是这里用宏的原因。

C++ 的习惯是宏名全用大写，所以看到 `TORCH_CHECK(…)`、`AT_DISPATCH_FLOATING_TYPES(…)`，先当成「这里会展开成一段代码」。宏还能定义出新的名字：`AT_DISPATCH_FLOATING_TYPES` 展开后有一句 `using scalar_t = …;`，所以 `scalar_t` 在你写的代码里找不到定义。宏怎么写、怎么看它展开的结果，在[《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)里讲。

### 3. 两种 cast

C++ 把不同性质的类型转换分成了不同的写法。`ex08` 的前两行输出来自最常见的两种：

![static_cast 换算数值，2.7 变成 2；reinterpret_cast 不动内存，把存着 1.0 的 4 个字节逐个读出来](/img/in-post/cpp-syntax-for-reading-source-casts.svg)

- **`static_cast<int>(alpha)`**：正常的数值转换，2.7 变成 2，相当于 Java 的 `(int) alpha`。尖括号里是目标类型。
- **`reinterpret_cast<unsigned char*>(&f)`**：内存里的内容一点不变，只是换一种类型去看。`unsigned char` 是一个字节，`1.0f` 是 `float` 类型的 1.0。`float` 的 1.0 在内存里是 `00 00 80 3f` 四个字节，这里把它们逐个读了出来。

看到 `static_cast` 可以放心往下读。看到 `reinterpret_cast`，说明代码在直接和内存打交道，要留意它指向的到底是什么。

## 七、逐行读 scale_shift_cpu

### 1. 不依赖 PyTorch 的骨架

先把 PyTorch 的类型换成标准库的，去掉检查、类型选择和多线程，剩下的骨架只用到前面讲过的写法：

```cpp title="ex09_scale_shift.cpp"
#include <cstdio>
#include <vector>

// !ref sk-sig
std::vector<float> scale_shift(const std::vector<float>& x, double alpha, double beta) {
  // !ref sk-out
  auto out = std::vector<float>(x.size());
  // !ref sk-lambda +3
  auto work = [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i)
      out[i] = static_cast<float>(alpha) * x[i] + static_cast<float>(beta);
  };
  // !ref sk-call
  work(0, x.size());
  // !ref sk-ret
  return out;
}

int main() {
  for (float v : scale_shift({1, 2, 3}, 2, 10)) std::printf("%g ", v);
  std::printf("\n");
}
```

```text title="输出"
12 14 16
```

`size_t` 是用来表示大小和下标的无符号整数，`int64_t` 是 64 位整数，相当于 Java 的 `long`。`auto work = …` 把 lambda 存进变量 `work`，之后像函数一样调用。

输入 `{1, 2, 3}`，`alpha = 2`，`beta = 10`，三个数依次是 2 × 1 + 10 = 12、2 × 2 + 10 = 14、2 × 3 + 10 = 16。

1. [函数签名](#sk-sig)：返回一个 `vector<float>`，输入按只读引用传，不拷贝（第三章）。
2. [准备输出](#sk-out)：`auto` 推出 `out` 是 `std::vector<float>`，长度和输入相同（第五章）。
3. [写好一段计算](#sk-lambda)：lambda 按引用捕获 `x`、`out`、`alpha`、`beta`，算下标从 `begin` 到 `end` 的那一段。这时还没有执行（第六章）。
4. [执行它](#sk-call)：一次算完全部。PyTorch 版会把这一步交给多个线程，每个线程算一段。
5. [返回](#sk-ret)：交出 `out`。

### 2. 真实的 14 行

真实代码的结构和骨架一样，多了三件事：检查输入、按数据类型选择代码、多线程。

```cpp title="scale_shift_cpu 逐行"
// !ref ss-sig
at::Tensor scale_shift_cpu(const at::Tensor& x, double alpha, double beta) {
  // !ref ss-check
  TORCH_CHECK(x.is_floating_point(), "expected floating point tensor");
  // !ref ss-contig
  auto x_c = x.contiguous();
  // !ref ss-out
  auto out = at::empty_like(x_c);
  // !ref ss-dispatch
  AT_DISPATCH_FLOATING_TYPES(x_c.scalar_type(), "scale_shift_cpu", [&] {
    // !ref ss-ptr +1
    const scalar_t* in = x_c.data_ptr<scalar_t>();
    scalar_t* o = out.data_ptr<scalar_t>();
    // !ref ss-par
    at::parallel_for(0, x_c.numel(), 4096, [&](int64_t begin, int64_t end) {
      // !ref ss-loop +1
      for (int64_t i = begin; i < end; ++i)
        o[i] = static_cast<scalar_t>(alpha) * in[i] + static_cast<scalar_t>(beta);
    });
  });
  // !ref ss-ret
  return out;
}
```

1. [函数签名](#ss-sig)：输入是只读引用，返回一个 `at` 命名空间里的 `Tensor`。
2. [检查输入](#ss-check)：`TORCH_CHECK` 是宏，和上一章的 `CHECK` 作用相同。条件不成立时它抛出异常，在 Python 里看到的是 `RuntimeError`。
3. [保证数据连续](#ss-contig)：转置、切片之后的 Tensor，相邻元素在内存里不一定挨着。`contiguous()` 返回一个挨着放的版本，后面才能用 `in[i]` 一个个往下读；本来就连续时直接返回原来的，不拷贝数据。
4. [准备输出](#ss-out)：造一个和 `x_c` 形状、类型都相同的 Tensor，里面的数还没有填。
5. [按数据类型选择代码](#ss-dispatch)：宏，后面单独讲。它的最后一个参数是一个没有参数的 lambda，花括号一直到倒数第三行。
6. [拿到数据的地址](#ss-ptr)：`in` 指向输入的第一个数，只读；`o` 指向输出的第一个数，可写。
7. [分给多个线程](#ss-par)：把 0 到 `numel()`（元素个数）切成几段，每段调用一次 lambda，和上一章的 `in_two_halves` 一样，只是段数由线程数决定。4096 表示每段至少这么多个元素，总数不够时就不分，直接在当前线程算完。
8. [循环](#ss-loop)：和骨架里的那一行相同，`float` 换成了 `scalar_t`。
9. [返回](#ss-ret)：按值返回 `out`。这里不会复制数据，原因见下一节的表。

第 5 步的宏展开以后，去掉各种检查，大致是一个 `switch`：

```cpp title="AT_DISPATCH_FLOATING_TYPES 展开后的大意（简化）"
switch (x_c.scalar_type()) {
  case at::ScalarType::Double: {
    using scalar_t = double;
    [&] { /* 你写的函数体 */ }();
    break;
  }
  case at::ScalarType::Float: {
    using scalar_t = float;
    [&] { /* 你写的函数体 */ }();
    break;
  }
  default: /* 报错：不支持这个类型 */
}
```

lambda 后面的一对括号 `()` 表示立刻调用它。函数体被抄了两份，`scalar_t` 一份是 `double`，一份是 `float`，运行时按 Tensor 的实际类型进入其中一份。需要这样写，是因为 `Tensor` 的数据类型运行时才知道，而 C++ 的 `float*` 和 `double*` 在编译时就得定下来。

> [!NOTE] 新代码里更常见的写法
> PyTorch v2.14.0 的头文件建议不要再新增 `data_ptr<T>()`：只读时用 `const_data_ptr<T>()`，要写时用 `mutable_data_ptr<T>()`，名字直接说明了会不会改数据。`data_ptr` 仍然能用，现有代码里还很多。

### 3. 运行结果

用 1、2、3 三个数调用它，先是 `float`，再是 `double`，最后故意传一个整数 Tensor：

```cpp title="调用 scale_shift_cpu 三次"
at::Tensor x = at::arange(1, 4, at::kFloat);      // 1, 2, 3
std::cout << scale_shift_cpu(x, 2, 10) << '\n';
std::cout << scale_shift_cpu(x.to(at::kDouble), 2, 10) << '\n';
try {
  scale_shift_cpu(x.to(at::kLong), 2, 10);
} catch (const c10::Error& e) {
  std::cout << e.what_without_backtrace() << '\n';
}
```

```text title="PyTorch v2.14.0 CPU 版，Ubuntu，g++"
 12
 14
 16
[ CPUFloatType{3} ]
 12
 14
 16
[ CPUDoubleType{3} ]
expected floating point tensor
```

- `std::cout << a << b` 依次打印 `a` 和 `b`。`<<` 本来是移位，这里被重载成了「输出」。
- 前两次结果一样，类型不同：一次走了 `Float` 那份代码，一次走了 `Double` 那份。
- 第三次没通过 `TORCH_CHECK`，打印的就是宏里写的那句话。

这个程序怎样编译、怎样链接到 PyTorch 的库，在[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)的最后一章里讲。

### 4. 留给后面的问题

读懂每一行在做什么，还没有回答为什么这样写。这些问题分在后面几篇：

| 哪一行 | 问题 | 在哪一篇回答 |
|---|---|---|
| `return out;` | 按值返回，为什么不会复制整块数据？ | [《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html) |
| `auto out = …` | `out` 的内存什么时候释放？ | [《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html) |
| `AT_DISPATCH_FLOATING_TYPES` | 函数体抄两份，怎样做到类型各不相同？ | [《模板与泛型编程》](/cpp-templates-and-generic-programming.html) |
| `at::empty_like(x_c)` | 怎样找到 CPU 或 GPU 的实现？ | [《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html) |
| `TORCH_CHECK` | 为什么一定要用宏？ | [《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html) |
| `at::parallel_for` | 线程从哪来？几个线程同时写 `out` 为什么不出错？ | [《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html) |

Table: scale_shift_cpu 留给后面各篇的问题

## 八、本文小结

读一段陌生的 C++，先认出每个符号属于哪一类：

| 看到 | 先想到 |
|---|---|
| `T& x` | `x` 是别人的另一个名字，改它会改到外面 |
| `const T& x` | 只读，不拷贝。最常见的参数写法 |
| `T* p`、`p->f()` | `p` 存着地址 |
| `T x` | 一个独立的对象，花括号结束时销毁 |
| `: a_(a), b_(b) {` | 构造函数在给成员赋初值 |
| `~T()` | 对象销毁时自动运行 |
| `a::b` | `a` 里面的 `b` |
| `f<T>(x)` | 类型填 `T`，参数是 `x` |
| `auto` | 类型由编译器推，注意后面有没有 `&` |
| `[&](…) { … }` | 一个函数，能用外面的变量，不一定现在执行 |
| `ALL_CAPS(…)` | 多半是宏，会展开成一段代码 |

Table: 看到一种写法时先想到什么

`scale_shift_cpu` 的每一行都能在这张表里找到对应：检查输入，准备输出，写好一段循环，按数据类型选一份代码，分给多个线程执行，返回。

**配套代码**：本文的例子在 [ai-learning-labs 的 `cpp-for-ai-infra/01-syntax/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/01-syntax)，`./run.sh` 会逐个编译、运行并核对输出，有 C++20 编译器的笔记本就能跑。

## 九、自测

1. 把 `ex02` 里的 `void byRef(Counter& c)` 改成 `void byRef(Counter c)`，输出变成什么？

   <details markdown="1"><summary>答案</summary>

   `0 0 1 1 2`。`byRef` 变成了按值传，加一加在拷贝上，所以第二个数还是 0，后面的数都少 1。

   </details>

2. `int* p = &x;` 和 `int& r = x;` 里各有一个 `&`，意思一样吗？

   <details markdown="1"><summary>答案</summary>

   不一样。第一个放在变量 `x` 前面，是取地址；第二个跟在类型 `int` 后面，声明 `r` 是引用。

   </details>

3. 去掉 `ex04` 的内层花括号（`b` 的声明和打印留在 `main` 里），六行输出的顺序是什么？

   <details markdown="1"><summary>答案</summary>

   `make a`、`make b`、`inner: 48`、`end of main`、`free b`、`free a`。两个对象都在 `main` 结束时销毁，后创建的 `b` 先销毁。

   </details>

4. `void f(const Counter& c) { c.inc(); }` 编译不过。给 `inc` 后面加上 `const` 能解决吗？

   <details markdown="1"><summary>答案</summary>

   不能。`inc` 要修改 `n`，加了 `const` 之后会改成 `inc` 自己编译不过。要么把参数改成 `Counter&`，要么在 `f` 里先拷贝一份再改。

   </details>

5. `for (int s : shape) s = 0;` 执行之后，`shape` 里的数变成 0 了吗？

   <details markdown="1"><summary>答案</summary>

   没有。`int s` 是每个元素的拷贝。写成 `int& s` 才会改到 `shape`。

   </details>

6. `ex07` 里如果把 `[&]` 改成 `[=]`，能编译吗？

   <details markdown="1"><summary>答案</summary>

   不能。`[=]` 把 `out` 拷贝了一份，而且默认不许修改拷贝，`out[i] = …` 会报错。就算允许改，改的也是拷贝，`main` 里的 `out` 不会变。

   </details>

7. `mini::scale<int>(5, 0.5)` 的结果是多少？

   <details markdown="1"><summary>答案</summary>

   2。5 × 0.5 = 2.5，`static_cast<int>` 去掉小数部分。

   </details>

8. `scale_shift_cpu` 的循环被编译了几份？传入 `float16` 的 Tensor 会怎样？

   <details markdown="1"><summary>答案</summary>

   两份，`Double` 和 `Float` 各一份。`float16` 能通过 `TORCH_CHECK`（它是浮点类型），但在 `switch` 里没有对应的 `case`，走到 `default` 报错。要支持它，得换成 `AT_DISPATCH_FLOATING_TYPES_AND_HALF`。

   </details>

[^q0]: `&` 表示按引用传，`x` 是调用者那个 Tensor 的另一个名字，不拷贝；`const` 表示函数里只能读，不能改。去掉 `&` 会多拷贝一次 Tensor 对象，去掉 `const` 则调用者无法确定自己的 Tensor 会不会被改。详见[第三章](#三值引用与指针)。
[^q1]: `data_ptr` 是模板函数，有一个待定的类型 `T`，尖括号里填的就是它。`data_ptr<float>()` 返回 `float*`，`data_ptr<double>()` 返回 `double*`。它没有参数，编译器猜不出类型，所以必须写明。详见[第五章](#五命名空间与尖括号)。
[^q2]: 它是 lambda，一个没有名字的函数。`[&]` 表示函数体里用到的外部变量都按引用使用。写下它时不执行，要等接收它的一方调用：`parallel_for` 切成几段就调用几次。详见[第六章](#六lambda宏与类型转换)。
[^q3]: 它们是宏，按习惯用大写。编译之前，宏会被替换成一段代码：`TORCH_CHECK` 变成一个 `if`，条件不成立就抛异常；`AT_DISPATCH_FLOATING_TYPES` 变成一个按数据类型选择的 `switch`，并在每个分支里定义 `scalar_t`。详见[第六章](#六lambda宏与类型转换)和[第七章](#七逐行读-scale_shift_cpu)。
[^q4]: 先认符号：`const T&` 是只读引用，`T*` 是地址，`a::b` 是 `a` 里的 `b`，`f<T>()` 是类型填 `T`，`[&]{}` 是等着被调用的函数，全大写是宏。再看结构：检查输入、准备输出、写好一段循环，由宏按数据类型选一份，由 `parallel_for` 分给多个线程，最后返回。详见[第七章](#七逐行读-scale_shift_cpu)。
