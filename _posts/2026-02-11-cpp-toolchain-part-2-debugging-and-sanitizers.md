---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（16）：工具链（中）——调试：gdb / lldb、内存错误与 sanitizer"
subtitle: "Toolchain, Part 2: Debugging with gdb / lldb, Memory Errors and Sanitizers"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-11 12:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 PyTorch v2.14.0 发布于本文日期之后。

[上篇](/cpp-toolchain-part-1-build.html)把代码编了出来。编出来之后，可能一运行就崩，也可能不崩，但结果不对。本篇讲怎样找到出错的那一行。先看 PyTorch 的 CI 脚本里一段奇怪的代码：

```bash title=".ci/pytorch/test.sh（节选）"
echo "The next four invocations are expected to crash; if they don't that means ASAN/UBSAN is misconfigured"
(cd test && ! get_exit_code python -c "import torch; torch._C._crash_if_csrc_asan(3)")
(cd test && ! get_exit_code python -c "import torch; torch._C._crash_if_vptr_ubsan()")
(cd test && ! get_exit_code python -c "import torch; torch._C._crash_if_aten_asan(3)")
```

跑测试之前，它先故意让 Python 崩溃几次，不崩反而算失败。第一次调用的 C++ 代码是这样的：

```cpp title="torch/csrc/Module.cpp（节选）"
volatile char x[3];
x[THPUtils_unpackInt(arg)] = 0;   // arg 是 3，而 x 只有 x[0] 到 x[2]
```

数组越界了，这是一个明显的错误。可是在平常安装的 PyTorch 里调用它，多半什么都不会发生。

- 越界写了一个字节，程序为什么不报错？[^q0]
- CI 里用的 ASan 怎么知道越界了，而且只差一个字节也能发现？[^q1]
- 如果程序真的崩了，只留下一句 `Segmentation fault`，怎样找到是哪一行？[^q2]

本文要回答的核心问题是：

> **程序崩了，或者结果不对，怎样找到出错的那一行 C++ 代码？[^q3]**

## 一、总览

找错的办法取决于程序处在什么状态。能重现，就让它在半路停下来，用调试器看；已经崩了，就看它留下的栈；没崩但结果不对，就换一种编译方式，让它在出错的地方立刻停下。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先学会用调试器，再分「崩了」和「没崩」两条路找到出错的那一行
flowchart TB
    subgraph G1["程序还在跑：停下来看（第二、三章）"]
        direction TB
        C2["<b>第一次用调试器（第二章）</b><br/>• 一个 15 行的程序<br/>• 断点、看栈、看变量、单步<br/>• gdb 和 lldb 的命令对照"]
        C3["<b>从 Python 断到 C++ kernel（第三章）</b><br/>• 库还没加载时怎样下断点<br/>• 断在 mul_kernel，沿途经过哪几层<br/>• 看 at::Tensor 的内容：pytorch-gdb.py<br/>• -O2 下变量为什么消失"]
        C2 -- "换成 Python 进程" --> C3
    end
    subgraph G2["程序出了错：看它崩没崩（第四至六章）"]
        direction TB
        C4["<b>崩了：拿到栈（第四章）</b><br/>• 留下 core dump<br/>• 读栈：先找第一个自己写的函数<br/>• 只有地址没有函数名时怎么办<br/>• 栈溢出"]
        C5["<b>没崩但不对：未定义行为（第五章）</b><br/>• 越界写一个字节，为什么不报错<br/>• use-after-free：读到别人的数据"]
        C6["<b>三种 sanitizer（第六章）</b><br/>• ASan 怎样知道越界，怎样读三张栈<br/>• UBSan、TSan 各查什么<br/>• PyTorch 的 CI 怎样跑 ASan 和 TSan"]
        C4 -- "没有栈可看" --> C5
        C5 -- "让它一定报错" --> C6
    end
    C7["<b>mini-c10：找到一次 use-after-free（第七章）</b><br/>• 从结果不对，到 ASan 报告，再到修复"]
    C3 -- "还没来得及下断点就崩了" --> C4
    C6 -- "走一遍" --> C7
    classDef a fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef b fill:#fde7c8,stroke:#c98a00,color:#222
    classDef m fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2,C3 a
    class C4,C5,C6 b
    class C7 m
```

**说明**：

- **第一次用调试器**：五六条命令就够用，后面都用它们（[第二章](#二第一次用调试器)）。
- **从 Python 断到 C++ kernel**：同样的命令，用在 `torch.ones(2) * 3` 上（[第三章](#三从-python-断到-c-kernel)）。
- **崩了**：从 `Segmentation fault` 到具体的一行（[第四章](#四崩了拿到栈)）。
- **没崩但不对**：错误为什么会不声不响（[第五章](#五没崩但不对未定义行为)）。
- **sanitizer**：回答开头的前两个问题（[第六章](#六三种-sanitizer)）。
- **mini-c10**：从头到尾走一遍（[第七章](#七mini-c10找到一次-use-after-free)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 第一次用调试器 | 断点、栈、变量、单步，gdb 与 lldb 对照 |
| 三 | 从 Python 断到 C++ kernel | 挂起的断点、`mul_kernel` 的栈、打印 `Tensor`、`-O2` 的影响 |
| 四 | 崩了 | core dump、读栈、`addr2line`、栈溢出 |
| 五 | 没崩但不对 | 未定义行为，两个例子 |
| 六 | 三种 sanitizer | ASan、UBSan、TSan，以及 PyTorch CI 的用法 |
| 七 | mini-c10 | 一次 use-after-free 的完整过程 |
| 八、九 | 小结与自测 | |

Table: 本文的章节安排

文中的输出除注明的以外，都来自 Ubuntu 26.04（x86-64）：GCC 15.2、clang 21.1.8、Python 3.12、PyTorch 2.14.0。

## 二、第一次用调试器

### 1. 一个算错的程序

```cpp title="total.cpp"
#include <cstdio>

float total(const float* p, int n) {
  float s = 0;
  for (int i = 0; i <= n; ++i) {
    s += p[i];
  }
  return s;
}

int main() {
  float data[4] = {1, 2, 3, 100};
  float s = total(data, 3);
  std::printf("%g\n", s);
}
```

前三个数的和应该是 6，它输出 106。你可能已经看出来了，假装没有，用调试器来找。

编译时加上 `-g`，把**调试信息**写进可执行文件：每条机器指令对应哪一行源码，每个变量存在哪里。同时用 `-O0` 关掉优化。然后用调试器启动它：

```bash title="编译并在 gdb 里启动"
g++ -g -O0 total.cpp -o total
gdb ./total
```

### 2. 断点、栈、变量、单步

**断点**让程序执行到某个位置时停下来。先停在 `total` 的入口：

```text title="gdb：断点与栈"
(gdb) break total
Breakpoint 1 at 0x1178: file total.cpp, line 4.
(gdb) run
Breakpoint 1, total (p=0x7fffffffd290, n=3) at total.cpp:4
4	  float s = 0;
(gdb) backtrace
#0  total (p=0x7fffffffd290, n=3) at total.cpp:4
#1  0x0000555555555223 in main () at total.cpp:13
```

`backtrace`（简写 `bt`）打印**调用栈**：现在停在哪个函数里，它是谁调用的，一直到 `main`。`#0` 是当前的函数，数字越大越靠外。每一行叫一个**栈帧**，带着参数的值和行号。

接着一行一行执行，看变量怎样变：

```text title="gdb：单步与打印变量"
(gdb) next
5	  for (int i = 0; i <= n; ++i) {
(gdb) next
6	    s += p[i];
(gdb) next
5	  for (int i = 0; i <= n; ++i) {
(gdb) print s
$2 = 1
(gdb) print *p@4
$3 = {1, 2, 3, 100}
```

- `next` 执行一行。gdb 显示的是**接下来**要执行的那一行，还没有执行。
- `print` 能打印变量，也能算表达式。`p` 只是一个指针，gdb 不知道它后面有几个数，`*p@4` 的意思是从 `*p` 开始打印 4 个。

循环次数多的时候，不想一次次按 `next`，可以给断点加条件。`n` 是 3，`i` 不应该等于 3：

```text title="gdb：条件断点"
(gdb) break 6 if i == 3
Breakpoint 2 at 0x55555555518a: file total.cpp, line 6.
(gdb) continue
Breakpoint 2, total (p=0x7fffffffd290, n=3) at total.cpp:6
6	    s += p[i];
(gdb) print p[i]
$4 = 100
(gdb) finish
Value returned is $5 = 106
```

条件成立了，循环多走了一次，把 100 也加了进去。`i <= n` 应该是 `i < n`。`finish` 执行到当前函数返回，顺便打印返回值。

### 3. 观察点：谁改了这个变量

有时知道哪个变量的值不对，不知道是谁改的。**观察点**在变量的值改变时停下来：

```text title="gdb：watch（裁短）"
(gdb) watch s
Hardware watchpoint 2: s
(gdb) continue
Old value = 0
New value = 1
(gdb) continue
Old value = 1
New value = 3
```

也可以观察一个地址：`watch *(float*)0x7fffffffd290`，不管哪个函数、通过哪个指针改了它，都会停下来。`Hardware` 表示由 CPU 来检查，几乎不影响速度，但能同时设的数量很少，x86-64 上是 4 个。

### 4. gdb 与 lldb 的命令对照

Linux 上常用 gdb，macOS 上自带的是 lldb。概念相同，写法略有不同：

| 要做什么 | gdb | lldb |
|---|---|---|
| 启动一个带参数的程序 | `gdb --args python a.py`，再 `run` | `lldb -- python a.py`，再 `run` |
| 接到运行中的进程 | `gdb -p <pid>` | `lldb -p <pid>` |
| 在函数上断 | `break total` | `breakpoint set --name total`，或 `b total` |
| 在某一行断 | `break total.cpp:6` | `breakpoint set --file total.cpp --line 6` |
| 条件断点 | `break 6 if i == 3` | 上面的命令加 `--condition "i == 3"` |
| 看调用栈 | `bt` | `bt` |
| 换到第 3 帧 | `frame 3` | `frame select 3` |
| 往外、往里一帧 | `up`、`down` | `up`、`down` |
| 看局部变量 | `info args`、`info locals` | `frame variable` |
| 打印表达式 | `print p[i]` | `print p[i]` |
| 执行一行、进入函数、执行到返回 | `next`、`step`、`finish` | `next`、`step`、`finish` |
| 观察变量 | `watch s` | `watchpoint set variable s` |
| 加载 Python 脚本 | `source a.py` | `command script import a.py` |

Table: gdb 与 lldb 的常用命令对照

VS Code 等编辑器的 C++ 调试界面，背后运行的也是 gdb 或 lldb。

### 5. 没有 `-g` 会怎样

同一个程序，不加 `-g` 再编一次：

```text title="没有调试信息"
(gdb) break total
Breakpoint 1 at 0x1171
(gdb) run
Breakpoint 1, 0x0000555555555171 in total(float const*, int) ()
(gdb) bt
#0  0x0000555555555171 in total(float const*, int) ()
#1  0x0000555555555223 in main ()
(gdb) info args
No symbol table info available.
```

仍然能在函数上断，能看到栈里有哪些函数，因为函数名在符号表里（[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)）。行号、参数、变量都没有了。pip 安装的 PyTorch 就是这种状态。

## 三、从 Python 断到 C++ kernel

目标是 `torch.ones(2) * 3`。它最后由 `mul_kernel` 计算，这个函数在 `aten/src/ATen/native/cpu/BinaryOpsKernel.cpp` 里。

### 1. 库还没加载，先把断点挂起来

`import torch` 是 Python 代码，所以要调试的程序是 `python`，脚本是它的参数。这时 PyTorch 的动态库还没有加载，gdb 找不到里面的函数：

```text title="gdb：断点先挂起"
$ gdb --args python -c "import torch; print(torch.ones(2) * 3)"
(gdb) break THPVariable_mul
Function "THPVariable_mul" not defined.
Make breakpoint pending on future shared library load? (y or [n]) y
Breakpoint 1 (THPVariable_mul) pending.
(gdb) run
Thread 1 "python" hit Breakpoint 1.1, 0x00007ffff5267956 in torch::autograd::THPVariable_mul(_object*, _object*, _object*) ()
```

回答 `y`，断点就先挂着，每加载一个库，gdb 都会再找一遍。`THPVariable_mul` 是 Python 的 `*` 进入 C++ 的第一站（[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)）。停在这里时，`libtorch_cpu.so` 已经加载，再设真正想要的断点：

```text title="gdb：断在 mul_kernel"
(gdb) set language c++
(gdb) break mul_kernel
Breakpoint 2 at 0x7fffe4e53d7d (2 locations)
(gdb) continue
Thread 1 "python" hit Breakpoint 2.2, 0x00007fffe7c160dd in at::native::(anonymous namespace)::mul_kernel(at::TensorIteratorBase&) ()
```

- `set language c++`：Python 解释器是用 C 写的，gdb 停在它的代码里时，会按 C 的规则理解函数名，找不到 `mul_kernel`。先切到 C++。
- `2 locations`：`BinaryOpsKernel.cpp` 被编译了不止一遍，每遍用不同的 CPU 指令集（[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)提到过），`mul_kernel` 就有两份。gdb 在两份上都设了断点，命中的 `2.2` 是用 AVX2 编的那一份。

### 2. 栈里的每一层是什么

```text title="bt 的输出（去掉了参数和库的路径）"
#0  at::native::(anonymous namespace)::mul_kernel
#1  at::(anonymous namespace)::wrapper_CPU_mul_Tensor
#2  c10::impl::wrap_kernel_functor_unboxed_<…>::call
#3  at::_ops::mul_Tensor::redispatch
#4  torch::autograd::VariableType::(anonymous namespace)::mul_Tensor
#5  c10::impl::wrap_kernel_functor_unboxed_<…>::call
#6  at::_ops::mul_Tensor::call
#7  torch::autograd::THPVariable_mul
#8  torch::autograd::TypeError_to_NotImplemented_<…>
#9  method_vectorcall_VARARGS_KEYWORDS
…
#16 _PyEval_EvalFrameDefault
```

从下往上，就是一次乘法经过的路。它也告诉你断点可以设在哪里：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次乘法经过的几层，每一层都能设断点
flowchart TB
    A["<b>Python 解释器</b><br/>第 9 帧以下，执行 torch.ones(2) * 3"]
    B["<b>THPVariable_mul</b><br/>• 解析 Python 传来的参数<br/>• 想看传进来的是什么，断这里"]
    C["<b>at::_ops::mul_Tensor::call</b><br/>查表，第一次分发"]
    D["<b>VariableType::mul_Tensor</b><br/>• 自动求导这一层，记录反向要用的信息<br/>• 然后 redispatch，第二次分发"]
    E["<b>wrapper_CPU_mul_Tensor</b><br/>• 生成的代码，分配输出<br/>• 调用 TORCH_IMPL_FUNC(mul_out)，再由它找到 mul_kernel"]
    F["<b>mul_kernel</b><br/>• 按 dtype 选循环，真正计算<br/>• 想看 kernel 拿到的数据，断这里"]
    A --> B --> C --> D --> E --> F
```

- 每一层都在前面讲过：绑定在[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)，分发和 `wrap_kernel_functor_unboxed_` 在[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)，生成的代码在[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)。
- 源码里 `wrapper_CPU_mul_Tensor` 和 `mul_kernel` 之间还有 `mul_out`，栈里没有它。编译器开了优化，会把小函数内联；一个函数的最后一步是调用别人时，还会把调用改成跳转，自己的栈帧就不留了。**栈里没有某个函数，不等于它没执行过**。

只想知道经过了哪些 key，不用设断点。在 Debug 版的 PyTorch 上设 `TORCH_SHOW_DISPATCH_TRACE=1`，每次分发都会打印一行。官方安装包没有编进这个功能，Release 版要在编译时加 `-DHAS_TORCH_SHOW_DISPATCH_TRACE`。

> [!NOTE] 栈里的 Python 部分
> 第 9 帧以下都是解释器自己的 C 函数，看不出是哪一行 Python。CPython 源码里的 `python-gdb.py` 给 gdb 增加了 `py-bt` 命令，可以打印 Python 的调用栈。

### 3. 给需要的文件补上调试信息

上面断在了 `mul_kernel`，但看不到源码和变量：

```text title="官方安装包没有调试信息"
(gdb) info args
No symbol table info available.
```

不必把整个 PyTorch 编成 Debug 版。从源码编译过一次之后，`tools/build_with_debinfo.py` 可以只给指定的文件加上 `-g` 重编：

```bash title="CONTRIBUTING.md 的例子"
./tools/build_with_debinfo.py torch/csrc/autograd/python_variable_indexing.cpp
```

`CONTRIBUTING.md` 给出了重编前后的对比，断点设在处理 `torch.rand(5)[3]` 的 `applySelect` 上（macOS、lldb，节选）：

```text title="重编之前：只有汇编"
frame #0: 0x00000001023d55a8 libtorch_python.dylib`at::indexing::impl::applySelect(at::Tensor const&, long long, …)
->  0x1023d55a8 <+0>:  sub    sp, sp, #0xd0
```

```text title="重编之后：参数和源码都有了"
frame #0: 0x00000001024e2628 libtorch_python.dylib`at::indexing::impl::applySelect(self=0x00000001004ee8a8, dim=0, index=(data_ = 3), …) at TensorIndexing.h:239:7
-> 239       if (self_sizes.has_value()) {
```

`index=(data_ = 3)` 就是 Python 里的 `[3]`。

### 4. 看 `at::Tensor` 的内容

自己写的扩展编译快，直接用 Debug 版。这个 kernel 有两个会用到的局部变量：

```cpp title="scale.cpp"
at::Tensor scale(const at::Tensor& self, double factor) {
  at::IntArrayRef sizes = self.sizes();
  c10::DispatchKeySet keys = self.key_set();
  TORCH_CHECK(self.dim() > 0, "scale: need at least one dimension, got ", sizes);
  (void)keys;
  return self * factor;
}

TORCH_LIBRARY(myops, m) { m.def("scale", &scale); }
```

```text title="gdb：默认打印的样子（裁短）"
(gdb) break scale
(gdb) run
Thread 1 "python" hit Breakpoint 1, scale (self=..., factor=10) at scale.cpp:5
(gdb) print self
$1 = (const at::Tensor &) @0x555555617f00: {… impl_ = {target_ = 0x55555a7a3ce0} …}
(gdb) print sizes
$2 = {… Data = 0x55555a7a3d20, Length = 2 …}
(gdb) print keys
$3 = {repr_ = 635655225345}
```

三个都不好读。`Tensor` 只是一个句柄，里面只有一个指针（[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)）；`IntArrayRef` 是指针加长度，可以手动写 `print *sizes.Data@2`；`DispatchKeySet` 是一个 64 位整数，每一位代表一个 key。

PyTorch 准备了一个 gdb 脚本 `tools/gdb/pytorch-gdb.py`，加载之后多出三条命令：

| 命令 | 用在什么类型上 | 打印什么 |
|---|---|---|
| `torch-tensor-repr self` | `at::Tensor` | 和 Python 里 `print(self)` 一样 |
| `torch-int-array-ref-repr sizes` | `c10::IntArrayRef` | 形状，例如 `[2, 2]` |
| `torch-dispatch-keyset-repr keys` | `c10::DispatchKeySet` | key 的名字 |

Table: pytorch-gdb.py 增加的命令

`CONTRIBUTING.md` 里的例子：

```text title="CONTRIBUTING.md：torch-tensor-repr"
(gdb) p *this
$2 = {impl_ = {target_ = 0x55629b5cd330}}
(gdb) torch-tensor-repr *this
Python-level repr of *this:
tensor([1., 2., 3., 4.], dtype=torch.float64)
```

使用时注意三点：

1. **加载**：在 gdb 里执行 `source /path/to/pytorch/tools/gdb/pytorch-gdb.py`。想自动加载，就在 `~/.gdbinit` 里写一行 `add-auto-load-safe-path /path/to/pytorch/.gdbinit`，以后在 PyTorch 目录里启动 gdb 就会加载。
2. **官方安装包不能用**，会报 `No type "gdb" within class or namespace "torch"`。这些命令要调用库里 `torch/csrc/utils.cpp` 的函数，gdb 靠调试信息才认识它们，至少要给这个文件补上。
3. **进程要活着**。命令是让被调试的进程自己去执行一段代码，对 core dump 不能用。

lldb 的版本是 `tools/lldb/pytorch_lldb.py`。加载之后不用新命令，直接 `print self` 就显示内容。

#### 4.1 `pytorch-gdb.py` 是怎样实现的（进阶，可先跳过）

主命令只有几行，去掉参数检查之后：

```python title="tools/gdb/pytorch-gdb.py（节选）"
class TensorRepr(gdb.Command):
    def __init__(self) -> None:
        gdb.Command.__init__(
            self, "torch-tensor-repr", gdb.COMMAND_USER, gdb.COMPLETE_EXPRESSION
        )

    def invoke(self, args: str, from_tty: bool) -> None:
        # ... 检查参数
        name = args[0]
        with DisableBreakpoints():
            res = gdb.parse_and_eval(f"torch::gdb::tensor_repr({name})")
            print(f"Python-level repr of {name}:")
            print(res.string())
            # torch::gdb::tensor_repr returns a malloc()ed buffer, let's free it
            gdb.parse_and_eval(f"(void)free({int(res)})")
```

- **`gdb.Command`**：gdb 里嵌了一个 Python 解释器，继承这个类就能增加一条命令。`import gdb` 只在 gdb 里有效，不能用普通的 `python` 运行。
- **`parse_and_eval`**：相当于在 gdb 里执行 `print torch::gdb::tensor_repr(self)`，由被调试的进程调用这个 C++ 函数。
- **`DisableBreakpoints`**：先关掉所有断点，结束后恢复。打印一个 `Tensor` 本身也要执行很多算子，如果断点正好设在某个算子上，打印到一半就停住了。

C++ 那一边的函数，把 `Tensor` 包成 Python 对象，再调用 Python 的 `repr`：

```cpp title="torch/csrc/utils.cpp（去掉错误处理）"
char* tensor_repr(const at::Tensor& tensor) {
  PyGILState_STATE gil = PyGILState_Ensure();
  // ... 声明变量
  pytensor = THPVariable_Wrap(tensor);
  repr = PyObject_Repr(pytensor);
  buf = PyUnicode_AsUTF8AndSize(repr, &bufsize);
  result = static_cast<char*>(malloc(bufsize + 1));
  std::strncpy(result, buf, bufsize);
  result[bufsize] = '\0';
  Py_XDECREF(pytensor);
  Py_XDECREF(repr);
  PyGILState_Release(gil);
  return result;
}
```

- **先获取 GIL**：断点可能停在一个没有持有 GIL 的线程里，而下面都是 Python C API（[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)）。
- **返回 `malloc` 的内存**：字符串属于 `repr` 对象，下一行就要释放，所以先复制一份。用 `malloc` 而不是 `new[]`，因为在 gdb 里调用 `free` 比调用 `delete[]` 容易。

一次执行的完整过程：

```mermaid
%% 图：torch-tensor-repr 的一次执行：gdb 里的脚本两次让被调试进程执行函数
sequenceDiagram
    participant U as 用户
    participant G as pytorch-gdb.py
    participant T as tensor_repr
    participant P as CPython
    Note over G: gdb 进程
    Note over T,P: 被调试进程
    U->>G: torch-tensor-repr self
    G->>G: 关掉所有断点
    G->>T: parse_and_eval 调用
    T->>P: PyGILState_Ensure
    T->>P: THPVariable_Wrap
    T->>P: PyObject_Repr
    P-->>T: repr 字符串
    T->>T: malloc 并拷入字符串
    T->>P: 释放引用与 GIL
    T-->>G: char*
    G->>G: res.string() 读出并打印
    G->>T: parse_and_eval 调用 free
    G->>G: 恢复断点
    G-->>U: Tensor 的 repr
```

从 `pytorch-gdb.py` 指向 `tensor_repr` 的两条实线，就是脚本里的两次 `parse_and_eval`。字符串在被调试进程的堆上，gdb 用 `res.string()` 跨进程读出来，再让那个进程自己 `free`。

给自己的类型写一条 gdb 命令，照这个样子做就行：C++ 里写一个返回字符串的函数，脚本里调用它。

### 5. `-O2` 下变量为什么消失

线上用的都是优化过的版本。把 `total.cpp` 用 `-O2 -g` 重新编译，再断一次：

```text title="-O2 -g：断点没有命中"
(gdb) break total
Breakpoint 1 at 0x1180: file total.cpp, line 3.
(gdb) run
106
[Inferior 1 (process 4410) exited normally]
```

程序直接跑完了。`total` 被内联进了 `main`，那一份单独的 `total` 没有人调用。加上 `-fno-inline` 不让它内联，断点命中了，变量又不全：

```text title="-O2 -g -fno-inline（裁短）"
Breakpoint 1, total (p=p@entry=0x7fffffffd290, n=n@entry=3) at total.cpp:3
(gdb) info locals
s = <optimized out>
(gdb) next
(gdb) next
(gdb) next
(gdb) info locals
i = 2
s = 3
```

`s` 显示 `<optimized out>`，而且第一次看到 `i` 时已经是 2。`-O0` 时每个变量在栈上都有一个固定的位置，任何时候都能去读。`-O2` 时变量放在寄存器里，用完就让给别人，或者根本不存在。调试信息里记着每个变量在哪一段指令里、放在什么地方：

![-O2 编译后，四个变量的值在每段指令里放在哪里](/img/in-post/cpp-toolchain-part-2-debugging-and-sanitizers-variable-locations.svg)

- **`<optimized out>`**：停在一条没有记录的指令上，对应图里的「无」。函数入口处，`s` 还没有值。往下执行几行再看，可能就有了。
- **`i` 没有自己的寄存器**：编译器直接移动指针 `rdi`，不再单独计数。gdb 用 `(rdi - p) / 4` 倒推出它的值。
- **一次加两个**：编译器把循环展开了，单步执行时 `i` 会跳着变。

所以调试时尽量用 `-O0`。折中的选择是 `-Og`，它只做不影响调试的优化，同一个程序用 `-Og` 编译，单步时能看到 `i = 0`、`s = 1`。

把范围缩小到一个文件也可以。PyTorch 的 `USE_CUSTOM_DEBINFO="文件1;文件2"` 只给列出的文件加调试信息，其他文件保持原样。

> [!NOTE] 断点停在了奇怪的行
> 优化后的代码执行顺序和源码不同，单步会来回跳，也会突然进到头文件里某个被内联的小函数。宏也有类似的问题：整个宏展开在同一行，断点只能设在调用宏的那一行，宏参数里的代码不能按它自己的行号断。设在宏那一行，gdb 可能报出好几个位置，连续 `continue` 就能走到里面那一个。

### 6. 其他进入方式：attach 与 CUDA

**attach**：vLLM 这样的服务已经在运行，或者进程卡住了，不想重启，就用 `gdb -p <pid>` 接上去。库都已加载，断点不用挂起。卡住时最有用的命令是 `thread apply all bt`，打印所有线程的栈，看各自停在哪里。

接不上通常是权限问题。Linux 默认只允许调试自己的子进程（`/proc/sys/kernel/yama/ptrace_scope` 为 1），要用 `sudo`；在容器里，启动容器时要加 `--cap-add=SYS_PTRACE`。macOS 上用 `lldb -p <pid>`，第一次会弹出授权窗口。

**CUDA kernel**：gdb 只能看到 CPU 这一侧。`f<<<grid, block>>>(…)` 这样的调用，会展开成对 `cudaLaunchKernel` 的调用，在它上面设断点，再 `bt`，就知道是谁启动的 kernel。要停在 GPU 代码里，需要 `cuda-gdb`。它和检查 GPU 内存错误的 `compute-sanitizer` 一起，放在[《GPU Kernel 工程（02）：CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html#九出错了怎么查)里讲。

### 7. 在 mini-c10 上对照一遍

mini-c10 的 `add` 走的是同样的路，层数少，适合练手。用上篇的 Debug 目录，断在 `add_cpu`：

```text title="gdb ./build-debug/demo（路径裁短）"
(gdb) break add_cpu
(gdb) run
Breakpoint 1, minic10::(anonymous namespace)::add_cpu (a=..., b=...) at minic10/ops/add.cpp:15
(gdb) bt
#0  minic10::(anonymous namespace)::add_cpu (a=..., b=...) at minic10/ops/add.cpp:15
#1  minic10::KernelFunction::call<…> (this=0x55555556c630, op=...) at minic10/dispatch/KernelFunction.h:73
#2  minic10::Dispatcher::call<…> (this=0x7ffff7fb6520 <…>, op=...) at minic10/dispatch/Dispatcher.h
#3  minic10::add (a=..., b=...) at minic10/ops/ops.cpp:9
#4  main () at examples/demo.cpp:12
(gdb) print a.sizes()
$1 = {data_ = 0x55555556cb40, size_ = 2}
(gdb) print *a.sizes().data_@2
$2 = {2, 3}
(gdb) print a.data_ptr<float>()[1]
$3 = 1
```

`print` 可以调用被调试程序里的函数，所以 `a.sizes()` 能执行。前提是这个函数在程序里真的存在一份：同样的命令，在 `RelWithDebInfo` 版上会报 `Cannot evaluate function -- may be inlined`，因为它们都内联了，没有独立的一份可以调用。数一下符号也能看出来：名字里带 `add_cpu` 的，Debug 版有 45 个，`RelWithDebInfo` 版只剩 10 个。

| mini-c10 的栈帧 | PyTorch 的栈帧 |
|---|---|
| `add_cpu` | `mul_kernel` |
| `KernelFunction::call` | `wrap_kernel_functor_unboxed_::call` |
| `Dispatcher::call` | `at::_ops::mul_Tensor::call` 和 `redispatch` |
| `minic10::add` | 从 C++ 调用时是 `at::mul`；从 Python 调用时是 `THPVariable_mul` |

Table: 两边的栈逐帧对应

## 四、崩了：拿到栈

### 1. 五种内存错误，只有两种会崩

| 错误 | 发生了什么 | 现象 |
|---|---|---|
| 访问无效地址 | 最常见的是空指针 | 立刻崩，`Segmentation fault` |
| 栈溢出 | 递归太深，或者栈上的数组太大 | 立刻崩，同上 |
| 越界 | 访问了数组以外的内存 | **多半不崩** |
| use-after-free | 访问了已经释放的内存 | **多半不崩** |
| 读未初始化的变量 | 读到之前留下的内容 | 不崩，结果不固定 |

Table: 五种内存错误的现象

操作系统按页管理内存，一页一般是 4 KB。访问没有分配给进程的页，操作系统就会发一个信号 `SIGSEGV`，进程被杀掉，这就是**段错误**。越界一个字节，通常还在自己的页里，操作系统看不出问题。

本章讲前两种，后三种在[第五章](#五没崩但不对未定义行为)。

> [!NOTE] Java 经验参照：错误不会自动变成异常
> 空引用、下标越界、递归过深，在 Java 里都是带着栈的异常，可以捕获；释放之后再用、读未赋值的局部变量，在 Java 里不可能发生。C++ 里，前面的错误最好的情况是进程被直接杀掉，没有栈，也不能 `catch`；后面的错误默认什么都不报。

### 2. 留下 core dump

```cpp title="crash.cpp"
struct Config { int rows; int cols; };

int numel(const Config* c) {
  return c->rows * c->cols;
}

void report(const Config* c) {
  std::printf("numel = %d\n", numel(c));
}

int main(int argc, char**) {
  Config ok{2, 3};
  report(&ok);
  report(argc > 1 ? &ok : nullptr);
}
```

```text title="输出"
$ ./crash
Segmentation fault         (core dumped)
```

退出码是 139，等于 128 加信号的编号 11。看到 139，就知道是段错误。

最简单的办法是在 gdb 里重跑：`gdb --args ./crash`，`run`，崩的时候它会自动停在那一行。如果很难重现，就需要 **core dump**：进程崩溃时，操作系统把它的内存保存成一个文件，事后可以用 gdb 打开。

```bash title="打开 core dump"
ulimit -c unlimited                 # 允许生成，只对当前 shell 有效；很多系统默认是 0
cat /proc/sys/kernel/core_pattern   # 文件写到哪里
```

如果第二条命令输出的是 `|/usr/lib/systemd/systemd-coredump …`，文件由 systemd 保管，用 `coredumpctl gdb` 打开最近一次。否则就在当前目录，或者它指定的路径里：

```text title="gdb 打开 core dump（裁短）"
$ gdb ./crash core.crash
Program terminated with signal SIGSEGV, Segmentation fault.
#0  0x000055eb8ffc1179 in numel (c=0x0) at crash.cpp:6
6	  return c->rows * c->cols;
(gdb) bt
#0  0x000055eb8ffc1179 in numel (c=0x0) at crash.cpp:6
#1  0x000055eb8ffc11a3 in report (c=0x0) at crash.cpp:10
#2  0x000055eb8ffc1213 in main (argc=1) at crash.cpp:16
(gdb) print numel(c)
You can't do that without a process to debug.
```

`c=0x0`，传进来的是空指针，从 `main` 的第 16 行传进来的。core dump 只是一份快照，可以看栈、切换栈帧、打印变量，不能继续执行，也不能调用函数。

> [!TIP] 崩溃之前的 printf 可能丢失
> 输出重定向到文件或管道时，`printf` 的内容先存在缓冲区里，进程被杀掉就没了。上面第一次 `report` 应该打印 `numel = 6`，在 CI 的日志里就没有出现。靠打印来定位崩溃，要写到 `stderr`，或者打印后调用 `std::fflush(stdout)`，否则会误以为没有执行到那里。

### 3. 读一个 PyTorch 的栈

PyTorch 的栈动辄三四十帧，按这个顺序看：

1. **从 `#0` 往下，找第一个自己写的函数**。崩溃的位置常常在标准库或 `c10` 里，但问题多半出在传给它的参数上。
2. 换到那一帧（`frame N`），看参数和变量。
3. 中间那些 `wrap_kernel_functor_unboxed_`、`callBoxed`、`cpp_function::dispatcher` 是分发和绑定，可以跳过。

例如上一章的 `scale`，从 `torch.ops` 调用时，下面是一长串分发和绑定的代码，自己写的只有第一帧：

```text title="scale 的栈（裁短）"
#0  scale (self=..., factor=10) at scale.cpp:8
#1  c10::impl::detail::WrapFunctionIntoRuntimeFunctor_<…>::operator()
…
#6  c10::Dispatcher::callBoxed
#7  torch::jit::invokeOperatorFromPython
…
#11 pybind11::cpp_function::dispatcher
…
#13 _PyEval_EvalFrameDefault
```

#### 3.1 不崩溃，也可以要一份 C++ 栈

`TORCH_CHECK` 失败时抛的是异常，Python 能接住，只是看不到 C++ 的部分。设 `TORCH_SHOW_CPP_STACKTRACES=1`，报错信息后面就会带上：

```text title="TORCH_SHOW_CPP_STACKTRACES=1（裁短）"
RuntimeError: scale: need at least one dimension, got []
Exception raised from scale at python/scale.cpp:8 (most recent call first):
C++ CapturedTraceback:
#5 c10::Error::Error(…) from ??:0
#6 c10::detail::torchCheckFail(…) from ??:0
#7 scale(at::Tensor const&, double) from python/scale.cpp:8
```

`#5`、`#6` 是官方安装包里的函数，没有行号，显示 `??:0`；`#7` 是自己用 `-g` 编的，有行号。把地址换成行号需要一些时间，可以用 `TORCH_SYMBOLIZE_MODE` 换一种办法：

| `TORCH_SYMBOLIZE_MODE` | 怎样把地址换成名字 | 结果 |
|---|---|---|
| `addr2line`（默认） | 调用外部的 `addr2line` 命令 | 有函数名和行号，最慢 |
| `dladdr` | 只查动态库的符号表 | 只有函数名，快 |
| `fast` | 用 PyTorch 自己实现的一套解析代码 | 有函数名和行号，不启动外部命令 |

Table: 三种符号化方式

另一个变量 `TORCH_DISABLE_ADDR2LINE=1` 等于选 `dladdr`。

### 4. 栈里只有地址

发布的程序常常用 `strip` 去掉了符号表，栈就成了这样：

```text title="没有符号的栈"
#0  0x0000562004ea1179 in ?? ()
#1  0x0000562004ea11a3 in ?? ()
#2  0x0000562004ea1213 in ?? ()
```

只要保留着去掉符号之前的那一份，就能还原。地址是运行时的，每次启动都不一样，先减去这个文件加载的起始地址，得到文件里的位置（[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)），再交给 `addr2line`：

```text title="从地址还原到行号"
(gdb) info proc mappings
0x0000562004ea0000 0x0000562004ea1000 0x1000   0x0      crash_nog      ← 起始地址
…
$ # 0x562004ea1179 - 0x562004ea0000 = 0x1179
$ addr2line -e ./crash -f -C -i 0x1179
numel(Config const*)
crash.cpp:6
```

`-f` 打印函数名，`-C` 还原成 C++ 的写法，`-i` 展开内联的函数。崩在动态库里也一样，起始地址是那个 `.so` 的。macOS 上对应的命令是 `atos`。

所以发布程序时，去掉符号之前的文件要留一份。pip 安装的 PyTorch 保留了函数名，去掉了行号，能看到崩在哪个函数里。

#### 4.1 栈断在半路：帧指针

gdb 怎样从 `#0` 找到 `#1`？有两种办法：

- **帧指针**：每个函数在栈上保存调用者的位置，像链表一样，一个接一个找上去。很快，但要占用一个寄存器，`-O2` 默认不保存。
- **展开表**：编译器另存一张表，写着在每条指令处怎样找到上一帧。不占寄存器，但要查表，很慢。

gdb 用第二种，不受影响。性能分析工具每秒要取几千次栈，sanitizer 每次 `malloc` 都要取一次，它们用第一种。`-fno-omit-frame-pointer` 就是让编译器保留帧指针，后面编译 sanitizer 版本时总会带上它。PyTorch 在 Debug 版和 aarch64 的所有版本里都打开了这个选项。

### 5. 栈溢出

第一种是递归停不下来：

```text title="无限递归的栈"
#0  0x00005588e3a4a191 in depth (n=0x7ffd273d3880) at recurse.cpp:7
#1  0x00005588e3a4a196 in depth (n=0x7ffd273d3880) at recurse.cpp:7
…
#523971 0x00005588e3a4a196 in depth (n=0x7ffd273d3880) at recurse.cpp:7
#523972 0x00005588e3a4a1d2 in main () at recurse.cpp:13
```

栈里几十万行一模一样，一看就知道。用 `bt 3` 看最里面三帧，`bt -3` 看最外面三帧，不要全部打印。PyTorch 里极深的计算图，也可能让递归的代码用完栈。

第二种是栈上放了太大的数组，一层递归都没有：

```cpp title="big_local.cpp（节选）"
float kernel(int mb) {
  volatile float buf[1 << 20];   // 4 MB
  // ...
}
```

```text title="同一个程序，栈的上限不同"
$ ulimit -s
16384
$ ./big
main thread: 4
worker thread: 4
$ ulimit -s 2048
$ ./big
Segmentation fault         (core dumped)
```

栈的大小有上限，`ulimit -s` 以 KB 为单位显示。Linux 上新线程默认也用这个值；macOS 上新线程只有 512 KB；OpenMP 的线程由 `OMP_STACKSIZE` 决定。所以同样的代码，主线程里没事，换到工作线程里就可能崩，而且一进函数就崩。大的缓冲区用 `std::vector`；大小通常很小、偶尔才大的，用 `c10::SmallVector`（[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)）。

> [!NOTE] Java 经验参照：局部数组不在堆上
> Java 的数组都在堆上，局部变量只是引用，`StackOverflowError` 几乎都来自递归。C++ 里 `float buf[1 << 20];` 整个放在栈上，不需要递归就能用完。

## 五、没崩但不对：未定义行为

### 1. 越界写一个字节

```cpp title="oob.cpp"
char* p = static_cast<char*>(std::malloc(13));
p[13] = 1;                    // 只有 p[0] 到 p[12]
std::printf("done\n");
std::free(p);
```

```text title="-O0 和 -O2 都一样"
done
```

没有任何异常，因为 `malloc` 为了对齐，实际分配的比 13 字节多一点，`p[13]` 落在多出来的部分。换成 `p[24]`，就会改到分配器自己的记录，等到之后某次 `malloc` 或 `free` 才崩，离出错的地方已经很远。

C++ 标准把这样的操作叫作**未定义行为**（Undefined Behavior，UB）：标准不规定结果，编译器可以假设它不会发生。结果可能正确，可能错误，可能崩，换一个编译器、换一个优化级别就变。

### 2. use-after-free：读到别人的数据

```cpp title="uaf.cpp"
std::vector<float> v = {1, 2, 3};
float* p = v.data();
v.push_back(4);               // 放不下，换一块内存，旧的释放
float* other = new float[3]{7, 8, 9};
std::printf("%g\n", p[0]);
```

`p[0]` 原来是 1。用 `-O0` 编译输出 7，用 `-O2` 编译输出 `1.03117e+18`，再运行一次又是另一个数。

![四行代码执行过程中，旧内存里的内容、它归谁，以及 ASan 记录的状态](/img/in-post/cpp-toolchain-part-2-debugging-and-sanitizers-use-after-free.svg)

`-O0` 的过程见图的中间一列：`push_back` 释放了旧内存；分配器喜欢把刚释放的内存再分出去，`other` 正好拿到它；`p` 还指着这里，读到的是 `other` 的 7。右边一列是 ASan 的记录，下一章讲。

这类错误最难查：**出错的地方和看到现象的地方不在一起**。错在 `push_back` 之后还留着 `p`，现象却是很久之后某个数不对，出现在一段毫无问题的代码里。同样的错误还有这些来源：

- `const float* p = t.data_ptr<float>();` 之后，`t` 被重新赋值，原来的内存释放了。
- 一个线程还在用数据，另一个线程释放了最后一个引用。
- C++ 里留着一个 `PyObject*`，没有增加引用计数，Python 那边把对象回收了（[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)）。

### 3. 有符号整数溢出

```cpp title="overflow.cpp（节选）"
int64_t numel(const int64_t* sizes, int n) {
  int64_t r = 1;
  for (int i = 0; i < n; ++i) r *= sizes[i];
  return r;
}
```

传入两个 2⁴⁰，结果应该是 2⁸⁰，超出了 `int64_t` 的范围，程序输出 0。按这个大小去分配内存，再按原来的形状去写，就成了越界。PyTorch 计算要分配多少字节时，用的是会检查溢出的 `c10::safe_multiplies_u64`。

### 4. 为什么不默认检查

每次访问数组都比较一次下标，每次加减都检查溢出，程序会慢很多。C++ 的选择是默认不检查。**sanitizer** 是另一个选择：测试时编一个带检查的版本，发布时不带。代价是，测试没有执行到的代码，就没有被检查过。

## 六、三种 sanitizer

sanitizer 由编译器和一个运行时库组成。编译时加一个选项，编译器就在每次内存访问（或者每次运算）前插入检查代码，发现问题就打印报告。gcc 和 clang 都支持。

| 名字 | 选项 | 能发现 | 发现不了 | 开销 |
|---|---|---|---|---|
| **ASan**<br/>AddressSanitizer | `-fsanitize=address` | 堆、栈、全局变量越界<br/>use-after-free、重复释放<br/>内存泄漏（Linux 上默认打开） | 读未初始化的变量<br/>越界后正好落进另一个有效的对象<br/>自定义分配器内部的越界 | 约 2 倍时间 |
| **UBSan**<br/>UndefinedBehavior-<br/>Sanitizer | `-fsanitize=undefined` | 有符号溢出、除以零<br/>移位过多、空指针、未对齐<br/>按错误的类型调用虚函数 | 堆上的越界、use-after-free<br/>无符号数的回绕（不是错误） | 小 |
| **TSan**<br/>ThreadSanitizer | `-fsanitize=thread` | 数据竞争 | 内存错误<br/>没有插桩的库里的同步 | 5–15 倍时间<br/>5–10 倍内存 |

Table: 三种 sanitizer（开销取自 clang 文档）

ASan 和 UBSan 可以一起开，ASan 和 TSan 不行：

```text title="输出"
$ clang++ -fsanitize=address,thread oob.cpp
clang++: error: invalid argument '-fsanitize=address' not allowed with '-fsanitize=thread'
```

三者有一个共同的限制：**只检查用这个选项编译过的代码**。没有重新编译的第三方库，里面的错误发现不了。

> [!NOTE] 还有一个 MSan
> `-fsanitize=memory`（MemorySanitizer）专门查读未初始化的内存，只有 clang 支持。它要求所有用到的库都重新编译，包括 C++ 标准库，否则会误报，PyTorch 这样依赖很多的项目很难用。小程序可以试。

### 1. ASan 怎样发现越界一个字节

```bash title="编译"
clang++ -g -O0 -fsanitize=address -fno-omit-frame-pointer oob.cpp -o oob
```

```text title="ASan 的报告（裁短）"
==5054==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x7bc4301e001d
WRITE of size 1 at 0x7bc4301e001d thread T0
    #0 0x5649375dc9ba in main oob.cpp:6:9

0x7bc4301e001d is located 0 bytes after 13-byte region [0x7bc4301e0010,0x7bc4301e001d)
allocated by thread T0 here:
    #0 0x564937595638 in malloc
    #1 0x5649375dc981 in main oob.cpp:5:32

Shadow bytes around the buggy address:
=>0x7bc4301e0000: fa fa 00[05]fa fa fa fa fa fa fa fa fa fa fa fa
```

报告说得很清楚：第 6 行写了 1 个字节，位置紧跟在一块 13 字节的内存后面，这块内存是第 5 行分配的。

最后一行是它判断的依据。ASan 另外划出一片**影子内存**，用 1 个字节记录 8 个字节的状态：

![ASan 的影子内存：13 字节的内存对应 00 和 05，p[13] 超出了 05 允许的范围](/img/in-post/cpp-toolchain-part-2-debugging-and-sanitizers-shadow-memory.svg)

- `00`：这 8 个字节都能用。`01` 到 `07`：只有前几个能用。13 = 8 + 5，所以是 `00 05`。
- `fa`：**红区**。ASan 接管了 `malloc`，在每块内存的前后各留一段空白，不许任何人访问。
- `fd`：已经释放的内存。

编译器在每次访问前插入的检查，大意是：

```cpp title="检查的逻辑（简化）"
int8_t k = shadow[addr >> 3];                 // 这个地址所在的 8 字节，记录的是几
if (k != 0 && (addr & 7) + size > k) report();
```

`p[13]` 是第二组的第 6 个字节，`k` 是 5，超了。开头 PyTorch 那个 `x[3]` 也是这样发现的，只是数组在栈上，编译器会在栈上的数组之间也留出红区。

> [!NOTE] 开了优化，错误可能先被编译器删掉
> 同一个 `oob.cpp` 用 `-O1 -fsanitize=address` 编译，没有任何报告。编译器发现 `p` 写了之后没人读，把写入和 `malloc` 一起删了，也就没有越界可查。真实的代码里数据总会被用到，很少遇到。但写一个小例子来验证 ASan 有没有生效时，要用 `-O0`，或者像 PyTorch 那样把数组声明成 `volatile`。

### 2. 读懂 use-after-free 的三张栈

```text title="uaf.cpp 的报告（裁短）"
==5064==ERROR: AddressSanitizer: heap-use-after-free on address 0x7b1f021e0010
READ of size 4 at 0x7b1f021e0010 thread T0
    #0 in main uaf.cpp:9:23

0x7b1f021e0010 is located 0 bytes inside of 12-byte region [0x7b1f021e0010,0x7b1f021e001c)
freed by thread T0 here:
    #0 in operator delete(void*, unsigned long)
    …
    #7 in std::vector<float, std::allocator<float>>::push_back(float&&)
    #8 in main uaf.cpp:7:5

previously allocated by thread T0 here:
    #0 in operator new(unsigned long)
    …
    #6 in main uaf.cpp:5:26
```

三张栈分别是：**谁在访问**（第 9 行）、**谁释放的**（第 7 行的 `push_back`）、**谁分配的**（第 5 行）。每张栈都从上往下找第一个自己写的函数。改哪里通常由第二张栈决定：要么释放得太早，要么 `p` 留得太久。

为什么没有像第五章那样读到 7？ASan 释放内存时，把影子字节改成 `fd`，并且暂时不把这块内存分给别人，所以 `p` 一读就会撞上。

### 3. UBSan 与 TSan 的报告

UBSan 一行一条：

```text title="overflow.cpp 的报告"
overflow.cpp:6:33: runtime error: signed integer overflow: 1099511627776 * 1099511627776 cannot be represented in type 'int64_t' (aka 'long')
0
```

最后那个 0 是程序的输出：UBSan 默认打印之后**继续执行**，退出码也是 0，CI 不会失败。加上 `-fno-sanitize-recover=all`，它才会在第一个错误处退出。

TSan 用来查数据竞争，在[《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)用过一次。它的报告给出两张栈，表示这两处访问之间没有任何同步：

```text title="race.cpp 的报告（裁短）"
WARNING: ThreadSanitizer: data race (pid=5088)
  Write of size 4 at 0x562b796c1758 by thread T2:
    #0 work() race.cpp:5:48
  Previous write of size 4 at 0x562b796c1758 by thread T1:
    #0 work() race.cpp:5:48
  Location is global 'hits' of size 4
200000
```

程序输出 200000，结果是对的，它照样报告。

### 4. 给 Python 扩展开 ASan

前面的例子都是独立的程序，ASan 的运行时库随程序一起启动。扩展模块不同，它是一个 `.so`，由一个没有重新编译过的 `python` 加载：

```text title="直接运行"
$ python demo.py
==5423==ASan runtime does not come first in initial library list; you should either link runtime to your application or manually preload it with LD_PRELOAD.
```

ASan 要从第一次 `malloc` 开始就接管内存，等到 `import` 时才加载，已经晚了。用 `LD_PRELOAD` 让它最先加载：

```bash title="gcc 的写法"
LD_PRELOAD="$(g++ -print-file-name=libasan.so) $(g++ -print-file-name=libstdc++.so)" \
ASAN_OPTIONS=detect_leaks=0 python demo.py
```

- **为什么带上 `libstdc++.so`**：`python` 是 C 程序，启动时没有加载 C++ 标准库，ASan 找不到真正的抛异常函数。不带它，扩展一抛异常就会报 `CHECK failed: … real___cxa_throw`。
- **`detect_leaks=0`**：关掉内存泄漏检查。Python 退出时有不少内存故意不释放，会产生很多和你无关的报告。

用 clang 编译时，还要多加一个 `-shared-libasan`。clang 默认把运行时库静态链接进可执行文件，加了它才会用动态库，可以预加载。

### 5. PyTorch 的 CI 怎样跑 ASan

编译时设三个变量：

```bash title=".ci/pytorch/build.sh（节选）"
if [[ "$BUILD_ENVIRONMENT" == *-clang*-asan* ]]; then
  # ...
  export USE_ASAN=1
  export REL_WITH_DEB_INFO=1
  export UBSAN_FLAGS="-fno-sanitize-recover=all"
fi
```

- `USE_ASAN=1` 同时打开 ASan 和 UBSan。
- `REL_WITH_DEB_INFO=1`：带调试信息，报告里才有行号；保留优化，否则测试太慢。
- `UBSAN_FLAGS`：让 UBSan 的错误也能使 CI 失败，原因见上一节。

运行时的设置在 `.ci/pytorch/test.sh`，每一项都有原因：

| 设置 | 作用 |
|---|---|
| `LD_PRELOAD=$(clang --print-file-name=libclang_rt.asan-x86_64.so)` | 让 ASan 最先加载，`--print-file-name` 省得把路径写死 |
| `detect_leaks=0` | 不查泄漏 |
| `detect_stack_use_after_return=true` | 查函数返回后还在用它的局部变量 |
| `check_initialization_order=true`<br/>`strict_init_order=true` | 查全局变量的初始化依赖了别的文件里的全局变量（[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)） |
| `detect_odr_violation=1` | 查同一个全局变量在两个库里各有一份定义 |
| `detect_container_overflow=0` | 不查 `std::vector` 已分配但还没用到的部分。只有一部分库重新编译时，这项会误报 |
| `UBSAN_OPTIONS=print_stacktrace=1:`<br/>`suppressions=$PWD/ubsan.supp` | 报告带上栈；忽略 `ubsan.supp` 里列出的已知问题，目前只有 pybind11 的一条 |
| `TORCH_USE_RTLD_GLOBAL=1` | 让所有库共用一份类型信息，原因见下 |

Table: PyTorch 的 ASan 测试环境

`TORCH_USE_RTLD_GLOBAL` 和 UBSan 的虚函数检查有关。它要确认对象真的是代码里写的那个类型，靠的是比较类型信息的地址。[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)讲过，`_C` 默认用 `RTLD_LOCAL` 加载，不同的扩展库各有一份类型信息，地址不同，就会误报。改用 `RTLD_GLOBAL`，大家看到的是同一份。

设置好之后，就是开头那几行：**故意触发错误，看它崩不崩**。`_crash_if_csrc_asan(3)` 检查 `libtorch_python.so`，`_crash_if_aten_asan(3)` 检查 `libtorch_cpu.so`，`_crash_if_vptr_ubsan()` 检查 UBSan。任何一个没崩，说明路径写错了，或者某个库没有重新编译，后面的测试全部通过也不能说明问题。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：PyTorch 的 ASan 测试：编译时插桩，运行时预加载，先自检再跑测试
flowchart TB
    subgraph BUILD["编译：build.sh"]
        B1["<b>USE_ASAN=1</b><br/>• 每个库都带 -fsanitize=address<br/>• 用动态的 ASan 运行时库"]
    end
    subgraph RUN["运行：test.sh"]
        direction TB
        R1["<b>LD_PRELOAD</b><br/>python 启动时先加载 ASan 运行时库"]
        R2["<b>import torch</b><br/>加载插桩过的 libtorch_python.so 和 libtorch_cpu.so"]
        R3{"三次故意的错误，都崩了吗"}
        R4["ASan 生效，开始跑测试"]
        R5["配置有误，CI 失败"]
        R1 --> R2 --> R3
        R3 -- "是" --> R4
        R3 -- "否" --> R5
    end
    BUILD --> RUN
```

自己的项目第一次接 sanitizer，也值得写一个这样的检查。

#### 5.1 TSan 单独编一份

TSan 不能和 ASan 一起开，所以是另一个任务，编译环境的名字是 `linux-jammy-py3.14t-clang21-tsan`。和 ASan 的任务有三点不同：

- **连 Python 也是插桩过的**。TSan 要看到所有的加锁和解锁，包括解释器里的，否则会把有锁保护的访问当成数据竞争。
- **用的是 3.14t**，没有 GIL 的 Python（[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)）。原来靠 GIL 挡住的竞争，在这里会暴露出来。
- **只跑 `test/test_tsan.py`**，一组专门写的多线程测试。它太慢，不适合跑全部测试。

#### 5.2 `USE_ASAN` 怎样变成编译选项（进阶，可先跳过）

PyTorch 有几百个目标，没有给每个目标都写一遍 `-fsanitize=address`。`cmake/Modules/FindSanitizer.cmake` 先试着编译并运行一个小程序，成功了就创建一个目标：

```cmake title="cmake/Modules/FindSanitizer.cmake（简化）"
add_library(Sanitizer::address INTERFACE IMPORTED GLOBAL)
target_compile_options(Sanitizer::address INTERFACE -fsanitize=address -fno-omit-frame-pointer -shared-libasan)
target_link_options(Sanitizer::address INTERFACE -fsanitize=address -fno-omit-frame-pointer -shared-libasan)
```

`Sanitizer::address` 没有源文件，只带着一组选项（[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)的 `INTERFACE`）。谁链接它，谁就得到这些选项。`cmake/Dependencies.cmake` 把它加进公共依赖的列表，`torch_cpu` 等主要的库就都带上了：

```cmake title="cmake/Dependencies.cmake（节选）"
if(USE_ASAN)
  if(TARGET Sanitizer::address)
    list(APPEND Caffe2_DEPENDENCY_LIBS Sanitizer::address)
```

这个办法有遗漏：不链接 `torch_cpu` 的程序得不到选项。ASan 可以接受，TSan 不行，所以 TSan 改用全局的写法：

```cmake title="cmake/Dependencies.cmake（节选）"
if(TARGET Sanitizer::thread)
  # Use global flags so that all targets (including executables like
  # torch_shm_manager that don't link torch_cpu) get TSan instrumentation.
  add_compile_options(-fsanitize=thread)
  add_link_options(-fsanitize=thread)
```

小工程直接用后一种就行，mini-c10 就是这样写的。

打开 `USE_ASAN` 还会少一个选项：`torch_compile_options()` 不再加 `-fvisibility=hidden`。隐藏符号之后，跨库使用的模板类在每个库里各有一份，合并不了，UBSan 会把它们当成不同的类型而误报。

### 6. 什么时候用哪一个

| 场合 | 用什么 | 说明 |
|---|---|---|
| 崩了，能重现 | gdb / lldb | 直接看到崩在哪一行 |
| 结果不对，或者偶尔崩 | ASan + UBSan | 先跑这个，大多数内存错误到这一步就找到了 |
| 改了和内存、对象生命周期有关的代码 | ASan + UBSan | 提交之前跑一遍相关的测试 |
| 改了多线程的代码，或者结果时对时错 | TSan | 单独编一份 |
| ASan 没有报告，但某块内存的值被改了 | gdb 的 `watch` | 在它被改的那一刻停下 |
| GPU 上的越界 | `compute-sanitizer` | ASan 看不到 GPU 内存，见[《GPU Kernel 工程（02）》](/cuda-programming-model-and-first-kernel.html#九出错了怎么查) |

Table: 按场合选工具

> [!NOTE] 不能重新编译时
> glibc 有两个环境变量，不用重新编译就能让一部分错误更容易暴露。`MALLOC_PERTURB_=165` 会在释放时把内存填成固定的内容，读到奇怪的数就知道读了已经释放的内存；`MALLOC_CHECK_=3` 会检查分配器的记录，发现被改坏就终止，较新的 glibc 要同时预加载 `libc_malloc_debug.so`。它们能发现的比 ASan 少得多。例如第五章的 `uaf.cpp`，那块内存已经分给了 `other` 并写入 7，设了 `MALLOC_PERTURB_` 仍然输出 7。

## 七、mini-c10：找到一次 use-after-free

### 1. 结果不对

写一个函数，准备一块缓冲区，返回数据的指针：

```cpp title="examples/use_after_free.cpp"
float* make_buffer() {
  Tensor t = empty({64}, ScalarType::Float);
  float* p = t.data_ptr<float>();
  p[0] = 1;
  return p;   // 返回的只是地址；t 在这里析构，内存已经还回去
}

int main() {
  float* p = make_buffer();
  Tensor other = empty({64}, ScalarType::Float);
  other.data_ptr<float>()[0] = 7;
  std::printf("p[0] = %g\n", p[0]);   // 应该是 1
}
```

```text title="输出"
$ ./build-debug/use_after_free
p[0] = 7
```

没有崩，没有警告，数不对。

### 2. 加一个 `USE_ASAN` 开关

在上篇的 `CMakeLists.txt` 里加几行，放在所有目标之前，这样库和程序都会带上：

```cmake title="CMakeLists.txt（新增部分）"
option(USE_ASAN "Build with AddressSanitizer and UBSan" OFF)

# 要在所有目标之前：库和程序都得带上同样的选项
if(USE_ASAN)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address,undefined)
endif()
```

插桩过的 `.o` 和普通的不能混用，所以用单独的目录：

```bash title="编译并运行"
cmake -S . -B build-asan -G Ninja -DUSE_ASAN=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-asan
./build-asan/use_after_free
```

### 3. 读报告

```text title="ASan 的报告（clang，裁短）"
ERROR: AddressSanitizer: heap-use-after-free on address 0x7c6eb8fe02c0
READ of size 4 at 0x7c6eb8fe02c0 thread T0
    #0 in main examples/use_after_free.cpp:18:30

0x7c6eb8fe02c0 is located 0 bytes inside of 256-byte region [0x7c6eb8fe02c0,0x7c6eb8fe03c0)
freed by thread T0 here:
    #0 in free
    #1 in std::unique_ptr<void, void (*)(void*)>::~unique_ptr()
    #2 in minic10::DataPtr::~DataPtr() minic10/core/Allocator.h:13:7
    #3 in minic10::StorageImpl::~StorageImpl() minic10/core/StorageImpl.h:12:16
    …
    #7 in minic10::TensorImpl::~TensorImpl() minic10/core/TensorImpl.h:16:16
    …
    #11 in minic10::Tensor::~Tensor() minic10/core/Tensor.h:14:16
    #12 in make_buffer() examples/use_after_free.cpp:12:1

previously allocated by thread T0 here:
    #0 in malloc
    #1 in minic10::cpu_allocate(unsigned long) minic10/core/Allocator.cpp:9:18
    #2 in minic10::empty(minic10::ArrayRef<long>, minic10::ScalarType) minic10/core/Tensor.cpp:9:46
    #3 in make_buffer() examples/use_after_free.cpp:8:14
```

- **谁在访问**：`main` 的第 18 行，就是 `printf` 那一行。
- **谁释放的**：`make_buffer` 的第 12 行，也就是函数末尾的 `}`。`t` 离开作用域，从 `~Tensor` 到 `~TensorImpl`、`~StorageImpl`、`~DataPtr`，最后到 `free`，正是[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)里那条释放的链。
- **谁分配的**：第 8 行的 `empty`，256 字节，等于 64 个 `float`。

结论：内存归 `t`，`t` 活到函数结束，指针却被带了出去。

### 4. 修复

返回 `Tensor` 本身，内存就跟着它活：

```cpp title="examples/keep_alive.cpp（节选）"
Tensor make_buffer() {
  Tensor t = empty({64}, ScalarType::Float);
  t.data_ptr<float>()[0] = 1;
  return t;
}
```

```text title="输出"
$ ./build-asan/keep_alive
p[0] = 1
```

ASan 也没有报告了。这个错误在 PyTorch 里的写法是 `at::empty({64}).data_ptr<float>()`：临时的 `Tensor` 在分号处析构，留下的指针一开始就是悬空的。需要把裸指针交给别人时，要保证有一个 `Tensor` 一直活着，或者像 `torch::from_blob` 那样带上一个释放函数。

## 八、本文小结

**怎样找到出错的那一行？** 先看程序处在什么状态：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：从现象到工具：崩了看栈，没崩用 sanitizer
flowchart TB
    A{"崩了吗"}
    A -- "崩了" --> B["<b>拿到栈</b><br/>• 能重现：gdb --args<br/>• 不能重现：core dump"]
    B --> C{"栈是什么样"}
    C -- "有函数名和行号" --> D["找第一个自己写的函数，看参数"]
    C -- "只有地址" --> E["用 addr2line 还原，或者补上 -g 重编那几个文件"]
    C -- "几万行重复" --> F["栈溢出，查递归的结束条件"]
    A -- "没崩，结果不对或不固定" --> G["<b>ASan + UBSan</b><br/>重编一份，跑同样的输入"]
    G -- "有报告" --> H["读三张栈：访问、释放、分配"]
    G -- "没有报告" --> I["多线程：换 TSan"]
    G -- "没有报告" --> J["单线程：gdb 的断点和 watch"]
```

记住几点：

- **调试信息和优化是两件事**。`-g` 让调试器认识源码；`-O0` 让变量都有位置。两个都要，才看得清楚。
- **没崩不等于没错**。越界、use-after-free 默认不报错，要靠 sanitizer 让它一定报错。
- **先确认工具生效了**。sanitizer 没有报告，可能是没有错误，也可能是根本没有启用。故意写一个错误试一下。
- **栈要从里往外找第一个自己的函数**。段错误的栈是一张，use-after-free 是三张，读法相同。

错误找到了，也修好了。下一次有人改这段代码，怎样保证它不会再回来？[下篇](/cpp-toolchain-part-3-tests-and-static-analysis.html)讲测试与静态检查。

**配套代码**：例子在 [`cpp-for-ai-infra/16-toolchain-2/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/16-toolchain-2)，在 Linux 上运行 `./run.sh`，需要 gdb、lldb、clang 和 `torch==2.14.0`；这一步的 mini-c10 在 [`mini-c10/16-sanitizer/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/mini-c10/16-sanitizer)。

## 九、自测

1. 一个服务偶尔退出，日志最后一行是退出码 139。这是什么错误？下一步做什么？

   <details markdown="1"><summary>答案</summary>

   段错误，139 = 128 + 11，11 是 `SIGSEGV`。打开 core dump（`ulimit -c unlimited`，并确认 `core_pattern` 写到哪里），等下一次崩溃后用 gdb 打开，看 `bt`。

   </details>

2. 在 gdb 里 `print s` 显示 `<optimized out>`，是不是调试信息没有编进去？

   <details markdown="1"><summary>答案</summary>

   不是。没有调试信息时，gdb 根本不知道有 `s`，会报 `No symbol "s" in current context`。`<optimized out>` 表示知道有这个变量，但在当前这条指令处，它没有存在任何地方。往下执行几步再看，或者用 `-O0`、`-Og` 重编。

   </details>

3. 申请 20 字节，影子内存里对应的几个字节是什么？写 `p[20]` 会不会报告？

   <details markdown="1"><summary>答案</summary>

   20 = 8 + 8 + 4，所以是 `00 00 04`，后面是红区 `fa`。`p[20]` 是第三组的第 5 个字节，5 > 4，会报告。

   </details>

4. CI 里开了 UBSan，日志里有 `runtime error: signed integer overflow`，CI 却是绿的。为什么？

   <details markdown="1"><summary>答案</summary>

   UBSan 默认打印之后继续执行，退出码不变。编译时加 `-fno-sanitize-recover=all`，第一个错误就会让程序以非零退出码结束。

   </details>

5. 用 ASan 编了自己的扩展，测试全部通过，没有任何报告。能说明没有内存错误吗？

   <details markdown="1"><summary>答案</summary>

   不能。先确认 ASan 生效了，例如故意越界一次看它报不报。生效之后，也只能说明执行到的代码、在这些输入下没有错误；没有执行到的代码、没有重新编译的库，都没有检查。

   </details>

6. 崩溃的地址是 `0x7f3a10251179`，它所在的 `libmy.so` 从 `0x7f3a10200000` 开始加载。怎样找到源码的行号？

   <details markdown="1"><summary>答案</summary>

   相减得到 `0x51179`，再运行 `addr2line -e libmy.so -f -C -i 0x51179`。`libmy.so` 要用保留了调试信息的那一份，而且必须和崩溃的是同一次编译的结果。

   </details>

7. TSan 报告了一处数据竞争，栈就在 `intrusive_ptr` 的引用计数附近。计数是原子操作，这是不是误报？

   <details markdown="1"><summary>答案</summary>

   多半是真的错误。TSan 认识原子操作，两个线程同时加减计数，用 `relaxed` 也不算数据竞争，不会报告。报告了，说明两次访问里至少有一次是普通的读写，例如一个线程已经在析构对象，另一个线程还在读它的成员。先看两张栈各自在访问什么；只有栈落在没有用 TSan 重新编译的库里，才考虑误报。

   </details>

[^q0]: 操作系统只检查访问的页是否属于这个进程，越界一个字节通常还在自己的页里；C++ 也不检查下标，把越界规定为未定义行为，结果不保证。详见[第五章](#五没崩但不对未定义行为)。
[^q1]: ASan 用一个影子字节记录每 8 个字节里有几个能用，并在每块内存前后留出不许访问的红区。编译器在每次访问前插入一次检查，超出影子字节允许的范围就报告。CI 先故意越界，是为了确认这套检查真的生效了。详见[第六章](#六三种-sanitizer)。
[^q2]: 能重现就在 gdb 里再跑一次，它会停在崩溃的那一行；不能重现就打开 core dump，事后用 gdb 加载。然后看 `bt`，从 `#0` 往下找第一个自己写的函数。只有地址时，减去加载的起始地址，用 `addr2line` 还原。详见[第四章](#四崩了拿到栈)。
[^q3]: 崩了，就用 gdb 或 core dump 拿到栈，找第一个自己写的函数。没崩但结果不对，就用 ASan 和 UBSan 重编一份，让错误在发生的那一刻报告；怀疑多线程就用 TSan。需要看清过程时，用断点和观察点停下来看。详见[第八章](#八本文小结)。
