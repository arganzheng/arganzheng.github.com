---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（13）：与 Python 之间（上）——引用计数、GIL 与 pybind11"
subtitle: "Between C++ and Python, Part 1: Reference Counts, the GIL and pybind11"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-10
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.14.0 发布于本文日期之后。

在 Python 里写 `t.contiguous()`，真正干活的是 C++。两边之间隔着一个这样的函数：

```cpp title="PyTorch v2.14.0 tools/autograd/templates/python_variable_methods.cpp（裁短）"
static Tensor dispatch_contiguous(const Tensor & self, at::MemoryFormat memory_format) {
  pybind11::gil_scoped_release no_gil;
  OptionalDeviceGuard device_guard(device_of(self));
  return self.contiguous(memory_format);
}

static PyObject * THPVariable_contiguous(PyObject* self, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  // ... 解析 args 和 kwargs，得到 memory_format
  auto& self_ = THPVariable_Unpack(self);
  // ... 本来就是连续的，直接返回 self
  return THPVariable_Wrap(dispatch_contiguous(self_, memory_format));
  END_HANDLE_TH_ERRORS
}
```

- 参数和返回值都是 `PyObject*`，这是什么？一个 `Tensor` 怎么变成它？[^q0]
- `gil_scoped_release` 释放了什么？释放之后，为什么还能用 `self`？[^q1]
- `HANDLE_TH_ERRORS` 和 `END_HANDLE_TH_ERRORS` 夹住整个函数，防的是什么？[^q2]
- `Tensor` 在 Python 和 C++ 两边都有引用计数，谁说了算？[^q3]

本文要回答的核心问题是：

> **一个 `Tensor` 从 Python 进到 C++ 再回来，经过几次转换，引用计数怎样变化，GIL 是什么状态？[^q4]**

## 一、总览

### 1. 两篇的主线与分工

C++ 与 Python 之间的内容分上下两篇，合起来回答一个问题：**一段 C++ 代码怎样才能被 Python 正确地调用？** 正确有两层意思：调用时计数不乱、不死锁、不崩溃；编译好的 `.so` 拿到另一个环境里，还能加载、还能算对。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：与 Python 之间两篇的主线：先看一次调用里发生什么，再看编译好的文件能不能在别的环境里加载
flowchart TB
    subgraph UP["上篇：一次调用里发生什么，怎样不泄漏、不死锁、不崩溃"]
        direction TB
        A1["<b>写一个能 import 的模块</b><br/>• 参数从 PyObject* 转进来，结果转回去<br/>• 先用 C API 手写，再用 pybind11 生成"]
        A2["<b>调用时的规矩</b><br/>• 引用计数：谁持有，谁负责减<br/>• GIL：计算时释放，碰 Python 对象前重新获取<br/>• 异常：C++ 的 throw 变成 Python 的 raise"]
        A3["<b>Tensor 怎样穿过边界</b><br/>• Python 对象里装着一个 at::Tensor<br/>• 两边各有一个计数，怎样联动<br/>• 一次 torch.ops 调用的完整路径"]
        A1 -- "不泄漏，不卡住" --> A2
        A2 -- "用在 Tensor 上" --> A3
    end
    subgraph DOWN["下篇：编译好的 .so 换个环境，还能不能加载、能不能算对"]
        direction TB
        B1["<b>ABI 是什么</b><br/>• 内存布局：字段的偏移写进了机器码<br/>• 符号名：参数类型编进了函数名"]
        B2["<b>不一致时怎样报错</b><br/>• 对不上 PyTorch：undefined symbol<br/>• 对不上系统库：GLIBCXX not found<br/>• 对不上 Python：cp312、abi3"]
        B3["<b>怎样减少依赖</b><br/>• TORCH_LIBRARY：不依赖 Python 的版本<br/>• libtorch stable ABI：不依赖 PyTorch 的版本"]
        B1 -- "编译选项或版本不同" --> B2
        B2 -- "不想每个版本都重编" --> B3
    end
    A3 -- "换个环境就加载失败" --> B1
    classDef up fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef down fill:#fde7c8,stroke:#c98a00,color:#222
    class A1,A2,A3 up
    class B1,B2,B3 down
```

| 篇 | 回答的问题 | 读完能做的事 |
|---|---|---|
| 上篇（本文） | 一个 `Tensor` 进到 C++ 再回来，经过几次转换，计数和 GIL 怎样变化？ | 写一个能 `import` 的扩展；判断一个 `PyObject*` 要不要减计数；知道什么时候释放 GIL |
| [下篇](/cpp-python-binding-part-2-abi.html) | 编译通过了，为什么 `import` 时才报 `undefined symbol`？ | 看懂加载时的报错，按顺序排查；知道哪种写法不用每个版本都重编 |

Table: 与 Python 之间两篇的分工

### 2. 本篇主线

不管用什么工具，从 Python 调一次 C++ 都是三步：**把参数转过去，算，把结果转回来**。转换时要数清引用计数，计算时要释放 GIL。本篇先用整数把这三步做一遍，再换成 `Tensor`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：本篇主线：先用整数把调用跑通，再学两条规矩，最后换成 Tensor
flowchart TB
    subgraph CALL["先用整数把调用跑通：转换参数、数清计数、释放 GIL（第二至五章）"]
        direction TB
        C2["<b>一个能 import 的模块（第二章）</b><br/>• 同一个 add：C API 五段，pybind11 一行<br/>• 两种常见的报错"]
        C3["<b>PyObject 与引用计数（第三章）</b><br/>• 每个 Python 对象开头都是同样的 16 字节<br/>• 三种约定：这个计数算在谁头上<br/>• 记错了，会泄漏或者崩溃"]
        C4["<b>pybind11（第四章）</b><br/>• type_caster：两个方向的类型转换<br/>• 重载：先注册的先试<br/>• 绑定类；C++ 异常变成 Python 异常"]
        C5["<b>GIL（第五章）</b><br/>• 计算前释放，释放后不能碰 Python 对象<br/>• C++ 线程回调 Python，要先重新获取<br/>• 两把锁怎样造成死锁"]
        C2 -- "PyObject* 是什么" --> C3
        C3 -- "让 C++ 自动数" --> C4
        C4 -- "算得久，别挡住别的线程" --> C5
    end
    subgraph TENSOR["再换成 Tensor：两边各有一个对象、一个计数，怎样配合（第六至八章）"]
        direction TB
        C6["<b>torch.Tensor 的内存（第六章）</b><br/>• THPVariable：Python 头部 + 一个 at::Tensor<br/>• 包装、取出、释放各做什么<br/>• 为什么不用 pybind11 绑定"]
        C7["<b>两个计数怎样联动（第七章）</b><br/>• del t 之后，C++ 还持有，对象要留住<br/>• 1 变 2 时加，2 变 1 时减<br/>• 进阶：循环引用"]
        C8["<b>一次 torch.ops 调用（第八章）</b><br/>• 持有 GIL 转参数，释放 GIL 跑算子<br/>• 重新获取 GIL，把结果包装成 Python 对象<br/>• 回答核心问题：转换、计数、GIL 逐步对上"]
        C6 -- "两边各有一个计数" --> C7
        C7 -- "合起来走一遍" --> C8
    end
    C9["<b>mini-c10（第九章）</b><br/>• 从 Python 创建 Tensor、调用算子<br/>• 实现 with no_grad()"]
    C5 -- "规矩都有了，换成真正的 Tensor" --> C6
    C8 -- "自己写一遍" --> C9
    classDef base fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef key fill:#fde7c8,stroke:#c98a00,color:#222
    class C2,C3,C4,C5,C9 base
    class C6,C7,C8 key
```

**说明**：

- **一个能 `import` 的模块**：同一个 `add`，手写五段，pybind11 写一行（[第二章](#二一个能-import-的模块)）。
- **引用计数**：三种约定，记错了会泄漏或者崩溃（[第三章](#三pyobject-与引用计数)）。
- **pybind11**：转换代码从函数的参数类型生成（[第四章](#四pybind11类型转换重载与异常)）。
- **GIL**：计算时释放，释放后不能碰 Python 对象（[第五章](#五gil什么时候释放什么时候重新获取)）。
- **`torch.Tensor` 的内存**：一个 Python 对象，里面装着一个 `at::Tensor`（[第六章](#六thpvariabletorchtensor-在内存里的样子)）。
- **两个计数的联动**：`del t` 之后对象为什么还在（[第七章](#七两个引用计数怎样联动)）。
- **一次 `torch.ops` 调用**：把前面的内容串起来（[第八章](#八一次-torchops-调用的完整路径)）。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一个能 `import` 的模块 | C API 的五段、pybind11 的一行、两种常见报错 |
| 三 | `PyObject` 与引用计数 | 对象头部、三种引用约定、泄漏与崩溃、自动管理 |
| 四 | pybind11 | `py::object`、`type_caster`、重载、默认参数、类、异常 |
| 五 | GIL | 释放与重新获取、不能碰什么、C++ 线程回调 Python、死锁、没有 GIL 的 Python |
| 六 | `THPVariable` | 内存布局、`Wrap` 与 `Unpack`、释放、为什么不用 pybind11 |
| 七 | 两个引用计数 | 1 变 2 时加、2 变 1 时减；循环引用（进阶） |
| 八 | 一次 `torch.ops` 调用 | 五次转换、计数、GIL 的完整过程 |
| 九 | mini-c10 | 把 `Tensor` 暴露给 Python |
| 十、十一 | 小结与自测 | |

Table: 本文的章节安排

## 二、一个能 `import` 的模块

### 1. 用 Python C API 手写

Python 解释器是用 C 写的，它公开了一套 C 函数，叫 **Python C API**，头文件是 `Python.h`。用它写一个模块，只有一个函数 `add`：

```cpp title="demo.cpp"
#include <Python.h>

int add(int a, int b) { return a + b; }

static PyObject* py_add(PyObject* self, PyObject* args) {
  int a, b;
  if (!PyArg_ParseTuple(args, "ii", &a, &b)) return nullptr;   // 失败：Python 异常已经设好
  return PyLong_FromLong(add(a, b));                           // 把结果装成 Python 的 int
}

static PyMethodDef methods[] = {
    {"add", py_add, METH_VARARGS, "add two ints"},
    {nullptr, nullptr, 0, nullptr},                            // 结尾标记
};

static PyModuleDef module = {PyModuleDef_HEAD_INIT, "demo", nullptr, -1, methods};

PyMODINIT_FUNC PyInit_demo() { return PyModule_Create(&module); }
```

真正的 `add` 只有一行，其余全是把它接到 Python 上的代码。`PyObject*` 是指向任意 Python 对象的指针，第三章再细看，这里只要知道 Python 传来的、要还给 Python 的都是它。

- **`py_add`**：解释器能调用的函数长这样，收 `PyObject*`，返回 `PyObject*`。`args` 是装着所有参数的元组。
- **`PyArg_ParseTuple(args, "ii", &a, &b)`**：按格式串取参数，`i` 表示一个 `int`。
- **`methods`**：名字和函数的对应表。Python 里写 `demo.add`，就在这张表里查。
- **`PyInit_demo`**：入口。`import demo` 时，解释器加载文件，然后调用名字叫 `PyInit_` 加模块名的函数。

编译成动态库，文件名要带上 Python 要求的后缀：

```bash title="编译并运行（Linux）"
c++ -std=c++20 -O1 -fPIC -shared $(python3-config --includes) demo.cpp \
    -o demo$(python3-config --extension-suffix)
python3 -c "import demo; print(demo.add(2, 3))"      # 5
```

macOS 上还要加 `-undefined dynamic_lookup`。`PyLong_FromLong` 这些函数在解释器里，链接时找不到；Linux 默认允许，macOS 要明说。

### 2. 用 pybind11 写同一个模块

**pybind11** 是一个只有头文件的 C++ 库，同样的模块用它只要几行：

```cpp title="demo2.cpp"
#include <pybind11/pybind11.h>

int add(int a, int b) { return a + b; }

PYBIND11_MODULE(demo2, m) {
  m.def("add", &add, "add two ints");
}
```

并没有哪一段消失了，只是换成由编译器生成：

![同一个 add 的两种写法，左边手写的五段，右边两行 pybind11 各自生成了哪几段](/img/in-post/cpp-python-binding-part-1-refcount-gil-and-pybind11-two-styles.svg)

`m.def` 是一个模板函数。编译器从 `&add` 的类型 `int (*)(int, int)` 知道有两个 `int` 参数、返回 `int`，就生成对应的转换代码。这正是[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)讲过的「按类型生成代码」。

`PYBIND11_MODULE(demo2, m)` 则展开出 `PyInit_demo2`。它必须是 `extern "C"` 的，原因在[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)讲过：解释器按名字找入口，名字不能被编译器改写。

> [!TIP] Java 经验参照：native 方法
> 这段代码的位置，相当于 JNI 里 `Java_com_example_Demo_add` 那个 C 函数。JNI 按函数名找到实现，Python 按 `PyInit_` 找到模块入口，再查方法表。pybind11 相当于把手写的 JNI 函数交给模板去生成。

### 3. 两种报错

传错参数类型，两种写法都给出 `TypeError`：

```text title="参数类型不对的报错：先是 demo，再是 demo2"
TypeError: 'str' object cannot be interpreted as an integer

TypeError: add(): incompatible function arguments. The following argument types are supported:
    1. (arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.SupportsInt | typing.SupportsIndex) -> int

Invoked with: 2, 'x'
```

pybind11 的报错分两部分：上面列出能接受的签名，`Invoked with` 是实际传来的值。对照着看，就知道是哪个参数不对。

另一种报错出现在 `import` 时。把编译好的文件改名成 `wrong_name`，再导入：

```text title="文件名和模块名不一致"
ImportError: dynamic module does not define module export function (PyInit_wrong_name)
```

文件找到了，也加载了，但里面没有 `PyInit_wrong_name`。检查三个名字是否一致：文件名、`import` 的名字、`PYBIND11_MODULE` 的第一个参数。

## 三、`PyObject` 与引用计数

### 1. 每个 Python 对象都从同样的 16 字节开始

在 C 的层面，任何 Python 对象，不管是整数、列表还是 `torch.Tensor`，开头都是同样的两个字段：

- **`ob_refcnt`**：引用计数，现在有几处持有它。减到 0 就释放。
- **`ob_type`**：指向它的类型，解释器靠它知道这是一个整数还是一个列表。

自己定义的类型，也是先放这两个字段，再接自己的数据。`torch.Tensor` 就是这样一个结构体：

```cpp title="torch/csrc/autograd/python_variable.h"
struct THPVariable {
  PyObject_HEAD          // 展开后就是上面两个字段
  at::Tensor cdata;      // 自己的数据
  PyObject* backward_hooks = nullptr;
  PyObject* post_accumulate_grad_hooks = nullptr;
};
```

![左边是任何 Python 对象的头部，中间是 torch.Tensor 对象，右边是它指向的 TensorImpl；前 16 字节相同，cdata 从偏移 16 开始](/img/in-post/cpp-python-binding-part-1-refcount-gil-and-pybind11-thpvariable.svg)

解释器拿到地址，只看前 16 字节，不需要知道后面是什么。C++ 代码先确认类型，再把同一个地址当作 `THPVariable*`，就能读到偏移 16 处的 `cdata`：

```cpp title="torch/csrc/autograd/python_variable.h"
inline const at::Tensor& THPVariable_Unpack(PyObject* obj) {
  return THPVariable_Unpack(reinterpret_cast<THPVariable*>(obj));   // 里面就是 return var->cdata;
}
```

`reinterpret_cast` 表示：地址不变，换一种类型来读这块内存。编译器不检查对不对，所以前面一定要先确认类型。

图中的 `pyobj_slot_` 先放一放，第六章和第七章会用到它。

> [!TIP] Java 经验参照：PyObject* 是真实地址
> JNI 给 native 代码的 `jobject` 是一个间接的句柄，看不到对象的内存，读字段要调 `GetIntField`。`PyObject*` 就是对象的真实地址，头文件公开了布局，扩展可以直接读写。好处是快，代价是对象不能搬动，而且布局一变扩展就要重新编译，[下篇](/cpp-python-binding-part-2-abi.html)讲的就是这件事。

### 2. 三种约定：这一个计数算在谁头上

计数加减由 `Py_INCREF` 和 `Py_DECREF` 完成。难的不是加减，是知道该不该减。C API 的每个函数，在文档里都写明了属于哪一种约定：

- **新引用（new reference）**：返回时已经替你加好了一个，用完由你来减。
- **借用（borrowed reference）**：没有给你加，只是让你看一眼，不许减。
- **接管（stealing）**：把你手里的那一个拿走，之后你不用再减。

写一个函数把三种都走一遍，每一步打印计数：

```cpp title="refs.cpp（节选）"
  PyObject* list = PyList_New(1);
  PyObject* obj = PyLong_FromLong(123456789);      // 新引用
  PyList_SET_ITEM(list, 0, obj);                   // 列表接管
  PyObject* item = PyList_GetItem(list, 0);        // 借用
  Py_INCREF(item);                                 // 想在列表释放之后继续用，自己加一个
  Py_DECREF(list);                                 // 列表释放，放掉它那一个
  Py_DECREF(item);                                 // 1 -> 0，对象被释放
```

```text title="输出"
PyLong_FromLong: new               refcount = 1
PyList_SET_ITEM: stolen by list    refcount = 1
PyList_GetItem: borrowed           refcount = 1
Py_INCREF: now item owns one       refcount = 2
Py_DECREF(list): list is gone      refcount = 1
```

前三行都是 1，但这个 1 的归属变了：

![同一个整数对象在每一步之后的引用计数，以及每一个计数由谁持有](/img/in-post/cpp-python-binding-part-1-refcount-gil-and-pybind11-who-owns.svg)

把三种约定列在一起：

| 约定 | 出现在 | 计数归谁 | 你该做什么 | 例子 | 记错了会怎样 |
|---|---|---|---|---|---|
| 新引用 | 返回值 | 你 | 用完 `Py_DECREF`，或者转交出去 | `PyList_New`<br/>`PyObject_Call`<br/>`THPVariable_Wrap` | 忘了减：泄漏 |
| 借用 | 返回值 | 容器或上层调用者 | 不减；要留到以后就先 `Py_INCREF` | `PyList_GetItem`<br/>`PyTuple_GetItem` | 多减一次，或者容器释放后还在用：访问已释放的内存 |
| 接管 | 参数 | 被调函数 | 传进去之后就不管了 | `PyList_SET_ITEM`<br/>`PyTuple_SET_ITEM` | 传完又减：重复释放 |

Table: C API 的三种引用约定

> [!TIP] Java 经验参照：JNI 的 local 与 global reference
> 看起来也是「临时用」和「长期持有」两类，但不能直接对应。JNI 的 local reference 由 JVM 登记，native 方法返回之前，对象一定还在，返回时自动释放。Python 的借用只是一个没有加过计数的指针，**不保证对象还在**；新引用也不会自动释放，每一个都要有人去减。

PyTorch 把一组 `Tensor` 转成 Python 列表，用的就是「新引用 + 接管」：

```cpp title="torch/csrc/autograd/python_variable.h"
inline PyObject* THPVariable_WrapList(
    const torch::autograd::variable_list& inputs) {
  PyObject* pyinput = PyList_New(static_cast<Py_ssize_t>(inputs.size()));
  for (const auto i : c10::irange(inputs.size())) {
    PyList_SET_ITEM(pyinput, i, THPVariable_Wrap(inputs[i]));
  }
  return pyinput;
}
```

`THPVariable_Wrap` 返回新引用，`PyList_SET_ITEM` 接管它，正好抵消，所以整个循环里看不到一次加减。反方向的 `THPVariable_UnpackList` 用 `PyList_GET_ITEM` 借用每个元素，因为它读一下就完。

### 3. 记错了会看到什么

**忘了减，内存一直涨。** 下面的函数多加了一次：

```cpp title="refs.cpp：leaky"
static PyObject* leaky(PyObject*, PyObject*) {
  PyObject* obj = PyList_New(0);
  Py_INCREF(obj);          // 多余：PyList_New 已经给了一个
  return obj;
}
```

用 `sys.getrefcount` 对比，正常的函数返回的对象是 2（变量一个，`getrefcount` 自己的参数一个），`leaky` 返回的是 3。多出来的那一个没有所有者，永远减不掉。程序不报错，只是内存只增不减。

**多减一次，程序崩溃。** 计数提前到 0，对象被释放，别处还持有它的地址。表现是 `Segmentation fault`，没有 Python 的错误信息，而且往往不在出错的那一行，要等下一次有人用到这块内存才崩。用 `python -X faulthandler` 运行，至少能看到崩溃时停在哪一行 Python 代码。

> [!TIP] 有些对象的计数大得离谱
> 从 Python 3.12 起，`None`、`True`、小整数这类对象永远不会释放，计数是一个固定的大数，加减对它们不起作用。所以上面的例子用 `123456789`，不用 `1`。

### 4. 交给析构函数去减

手工配对和手写 `new` / `delete` 一样容易漏，尤其是中途返回或者抛异常时。办法也一样：包进一个对象，由析构函数来减。PyTorch 用的是 `THPObjectPtr`：

```cpp title="torch/csrc/utils/object_ptr.h（裁短）"
template <class T>
class THPPointer {
 public:
  explicit THPPointer(T* ptr) noexcept : ptr(ptr) {}
  THPPointer(THPPointer&& p) noexcept : ptr(std::exchange(p.ptr, nullptr)) {}
  THPPointer(const THPPointer& p) = delete;
  ~THPPointer() { free(); }            // 对 PyObject 来说，就是 Py_XDECREF(ptr)
  T* release() {                       // 交出去，自己不再管
    T* tmp = ptr;
    ptr = nullptr;
    return tmp;
  }
 private:
  T* ptr = nullptr;
};
using THPObjectPtr = THPPointer<PyObject>;
```

它就是一个 `std::unique_ptr`（[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)），只是释放的动作换成了减计数。标准用法是进来就包上，出口处 `release()`：

```cpp title="THPObjectPtr 的用法"
  THPObjectPtr tuple(PyTuple_New(size));
  // ... 填内容，中途抛异常也会自动减掉
  return tuple.release();                 // 新引用交给调用方
```

### 5. 类型也是一个对象，里面是一张函数表

`ob_type` 指向的是一个 `PyTypeObject`，它主要是一张函数指针表。写普通扩展不用碰它，pybind11 会代劳；但 `torch.Tensor` 是手写的，表里有几项后面会用到：

```cpp title="torch/csrc/autograd/python_variable.cpp（只留四项）"
static PyTypeObject THPVariableType = {
    // ...
    "torch._C.TensorBase", /* tp_name */
    sizeof(THPVariable), /* tp_basicsize：每个实例占多少字节 */
    THPVariable_dealloc, /* tp_dealloc：计数到 0 时调用 */
    // ...
    THPVariable_properties, /* tp_getset：shape、device 这些属性 */
    THPVariable_pynew, /* tp_new：在 Python 里创建实例时调用 */
};
```

`tp_basicsize` 写的是 `sizeof(THPVariable)`，Python 创建实例时就分配这么大的内存，`cdata` 才有地方放。属性表里每一项是一个 C 函数，读 `t.shape` 就是调用 `THPVariable_get_shape`。

## 四、pybind11：类型转换、重载与异常

### 1. `py::handle` 与 `py::object`

pybind11 把「借用」和「拥有」做成了两个类型：

- **`py::handle`**：里面一个 `PyObject*`，不管计数。对应借用。
- **`py::object`**：拷贝时加一，析构时减一。对应拥有，和 `THPObjectPtr` 是一回事，只是还允许拷贝。

`py::list`、`py::tuple`、`py::dict`、`py::str` 都是 `py::object` 的子类。

从 C API 拿到一个裸的 `PyObject*`，要把它交给 `py::object`，必须说清楚它是哪种引用：

```cpp title="两种接法"
py::object a = py::reinterpret_borrow<py::object>(p);   // p 是借来的：替我加一
py::object b = py::reinterpret_steal<py::object>(p);    // p 是新引用：我直接接管
```

选错了就是上一章的两种后果：新引用当成借来的，多加一次，泄漏；借来的当成新引用，少加一次，之后就多减一次，崩溃。

拿到裸指针后马上包起来，不要让它活过一条语句，这类错误就少了一大半。

> [!NOTE] 拷贝 py::object 有代价
> 用下标取 `args[i]` 会得到一个 `py::object`，加减各一次。PyTorch 在 `pybind_utils.cpp` 里有一处特意改用了 `PyTuple_GetItem`，注释里写着，这对加减在性能分析里能看出来。只读一下的地方，用 `py::handle` 就够了。

### 2. `type_caster<T>`：两个方向的转换

`m.def("add", &add)` 里，`int` 和 Python 整数之间的转换是谁做的？是 `type_caster<int>`。pybind11 对每个 C++ 类型 `T`，都用 `type_caster<T>` 来转换，它有两个函数：

- **`load`**：Python → C++。成功就把结果放进成员 `value`，返回 `true`；不认识就返回 `false`。
- **`cast`**：C++ → Python。返回一个新引用。

常见类型的 caster 是现成的。自己的类型要写一个，比如让 `Point` 和 Python 的二元组互相转换：

```cpp title="convert.cpp（节选）"
struct Point { double x, y; };

namespace pybind11::detail {
template <>
struct type_caster<Point> {
  PYBIND11_TYPE_CASTER(Point, const_name("Point"));   // 声明成员 Point value，和报错时显示的名字

  bool load(handle src, bool) {                       // Python -> C++
    if (!isinstance<tuple>(src) || len(src) != 2) return false;
    tuple t = reinterpret_borrow<tuple>(src);
    value = Point{t[0].cast<double>(), t[1].cast<double>()};
    return true;
  }
  static handle cast(const Point& p, return_value_policy, handle) {   // C++ -> Python
    return make_tuple(p.x, p.y).release();
  }
};
}  // namespace pybind11::detail

Point twice(const Point& p) { return {p.x * 2, p.y * 2}; }
```

`template <> struct type_caster<Point>` 是全特化：遇到 `Point`，就用这一份（[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)）。之后 `m.def("twice", &twice)` 不用做别的事，参数和返回值都会自动走它：

```text title="twice((3, 4)) 和 twice([3, 4])"
(6.0, 8.0)
TypeError: twice(): incompatible function arguments. The following argument types are supported:
    1. (arg0: Point) -> Point

Invoked with: [3, 4]
```

第二次传的是列表，`load` 返回 `false`，于是得到 `TypeError`，签名里的 `Point` 就是写在宏里的那个名字。

转换出来的 `value` 是 caster 的成员，而 caster 是生成的胶水函数里的局部变量，**它只活到这次调用结束**。所以参数写成 `const Point&` 没问题，把这个引用存起来留到以后用就不行。

> [!TIP] 忘了包含 stl.h
> `std::vector`、`std::optional` 这些类型的 caster 在另一个头文件 `<pybind11/stl.h>` 里。忘了包含它，编译照样通过，调用时才报 `TypeError: … incompatible function arguments`，签名里出现的是 `std::vector<…>` 这样的 C++ 名字。在签名里看到 C++ 类型名，就是缺了 caster。

### 3. PyTorch 的两个 caster

包含 `<torch/extension.h>` 之后，绑定的函数可以直接用 `at::Tensor` 作参数，因为 PyTorch 为它写好了 caster。去掉外壳，只有两行：

```cpp title="torch/csrc/utils.cpp"
bool type_caster<at::Tensor>::load(handle src, bool /*unused*/) {
  PyObject* obj = src.ptr();
  if (THPVariable_Check(obj)) {
    value = THPVariable_Unpack(obj);
    return true;
  }
  return false;
}

handle type_caster<at::Tensor>::cast(
    const at::Tensor& src,
    return_value_policy /* policy */,
    handle /* parent */) {
  return handle(THPVariable_Wrap(src));
}
```

`value = THPVariable_Unpack(obj)` 拷贝了一个 `at::Tensor`，数据没有动，只是 `TensorImpl` 的引用计数加一；调用结束，caster 析构，再减回来。第八章数计数时，第一个 `+1` 就在这里。

`at::IntArrayRef` 的 caster 能说明另一个问题。它是视图，只有指针和长度（[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)），从 Python 列表转过来，数据总要有个地方放：

```cpp title="torch/csrc/utils/pybind.h（节选）"
template <>
struct TORCH_PYTHON_API type_caster<at::IntArrayRef> {
 public:
  PYBIND11_TYPE_CASTER(at::IntArrayRef, _("Tuple[int, ...]"));
  bool load(handle src, bool /*unused*/);
  // ...
 private:
  std::vector<int64_t> v_value;      // load 先把元素读进这里，再让 value 指向它
};
```

所以绑定的函数不能把收到的 `IntArrayRef` 存下来：调用一结束，`v_value` 就没了。

> [!NOTE] 其他几个 caster
> - **`at::Device`**：读出 `torch.device` 对象里的字段，返回时每次新建一个对象。
> - **`at::ScalarType`**：`torch.float32` 这些对象全局只有一份，返回时给它加一次计数就行。
> - **`c10::DispatchKey`**：除了枚举，也接受字符串。它继承 pybind11 默认的 caster（`type_caster_base`），`load` 里先调用基类的，不行再按名字解析。想让自己的类型多接受一种写法，可以照这个样子做。

### 4. 重载：先注册的先试

同一个名字可以绑定多个函数。来看一个意外的结果：

```cpp title="convert.cpp（节选）"
  m.def("kind", [](double) { return "double"; });
  m.def("kind", [](int) { return "int"; });
```

`convert.kind(1)` 得到的是 `double`，不是 `int`。

pybind11 不像 C++ 那样挑最合适的一个，它按注册的先后，逐个去试 `load`，第一个全部成功的就用。pybind11 3.1.0 里，浮点数的 caster 接受整数，所以 `1` 被先注册的 `double` 版本接走了。**类型更具体的要先注册**，把两行对调，`kind(1)` 就是 `int`，`kind(1.5)` 仍是 `double`。

全部失败时会再试一轮，这次允许隐式转换。一次调用的全部分支是这样的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 230}}}%%
%% 图：pybind11 胶水函数处理一次调用的分支
flowchart TB
    PYCALL["Python 调用 mc.add(a, b)，此时持有 GIL"]
    GLUE["<b>cpp_function 的胶水函数</b><br/>C API 签名：参数数组、关键字的名字"]
    PICK["按注册顺序取下一个重载"]
    LOADOK{"每个参数的 type_caster::load<br/>都返回 true？"}
    MORE{"还有重载没试？"}
    ROUND{"这一轮已经是 convert=true？"}
    TYPEERR["<b>设置 TypeError</b><br/>• 列出全部候选签名<br/>• 返回 nullptr<br/>• 运算符重载改为返回 NotImplemented"]
    RUN["<b>调用被绑定的 C++ 函数</b><br/>实参取自各个 caster 的 value"]
    THROWN{"C++ 函数抛异常？"}
    RESTORE["<b>restore()</b><br/>• 把它带着的 Python 异常放回错误指示器<br/>• 返回 nullptr"]
    TRANS["<b>交给已注册的异常翻译器</b><br/>设置对应的 Python 异常，返回 nullptr"]
    CASTRET["<b>返回值的 type_caster::cast</b><br/>得到 new reference，交还解释器"]
    PYCALL --> GLUE --> PICK --> LOADOK
    LOADOK -->|"是"| RUN
    LOADOK -->|"否"| MORE
    MORE -->|"是"| PICK
    MORE -->|"否"| ROUND
    ROUND -->|"否：改用 convert=true 从头再试"| PICK
    ROUND -->|"是"| TYPEERR
    RUN --> THROWN
    THROWN -->|"error_already_set"| RESTORE
    THROWN -->|"其他 C++ 异常"| TRANS
    THROWN -->|"否"| CASTRET
```

- 只有一个重载时，直接就是 `convert=true`，没有第一轮。
- 参数标了 `py::arg("x").noconvert()`，表示这个参数不许隐式转换。
- 函数一旦开始运行，抛出异常就不会再去试下一个重载。

### 5. 参数名与默认值

C++ 函数的类型里没有参数名，也没有默认值，所以要在绑定时重新写一遍：

```cpp title="py::arg"
m.def("empty", &empty, py::arg("sizes"), py::arg("dtype") = ScalarType::Float);
```

之后 Python 里可以写 `empty(sizes=[2, 3])`。默认值在 `import` 时就转成了 Python 对象，因此 `ScalarType` 必须在这一行之前绑定过，否则 `import` 会失败。

参数是 `const py::args&` 和 `const py::kwargs&` 时，pybind11 不做转换，原样交给你。`torch.ops` 的入口就是这样写的：算子的签名运行时才知道，编译时没法生成转换代码。

### 6. 绑定一个类

```cpp title="py::class_"
py::class_<Tensor>(m, "Tensor")
    .def("numel", &Tensor::numel)
    .def_property_readonly("shape", [](const Tensor& t) { return t.sizes().vec(); });
```

创建一个实例时，会有两块内存：一块是 Python 对象，一块是堆上的 C++ 对象。前者里面放着一个智能指针，指向后者，pybind11 叫它 **holder**，默认是 `std::unique_ptr<T>`。Python 对象释放，holder 析构，C++ 对象跟着释放。

如果 C++ 那边也要持有这个对象，就把 holder 换成有引用计数的，写在第二个模板参数里：

```cpp title="换 holder"
py::class_<Session, std::shared_ptr<Session>>(m, "Session");
```

PyTorch 自己的 `intrusive_ptr` 也能当 holder，前提是用一个宏告诉 pybind11 它是智能指针：

```cpp title="torch/csrc/utils/pybind.h"
PYBIND11_DECLARE_HOLDER_TYPE(T, c10::intrusive_ptr<T>, true)
```

最后的 `true` 表示可以随时从裸指针重新得到一个智能指针。计数就放在对象里，所以这样做是安全的；`shared_ptr` 不行，它的计数在另一块内存里。

> [!WARNING] 不要给 at::Tensor 写 py::class_
> `torch.Tensor` 已经有自己的 Python 类型和 caster。在扩展里包含 `<torch/extension.h>`，函数签名里直接写 `at::Tensor` 就行。

> [!TIP] Java 经验参照：holder 与 nativeHandle
> JNI 项目常在 Java 对象里放一个 `long nativeHandle`，再靠 `close()` 或 `Cleaner` 释放 C++ 对象。holder 是同样的结构，区别在时机：Python 的计数一到 0 就立即释放，`Cleaner` 要等垃圾回收。

### 7. 异常：C++ 的 `throw` 变成 Python 的 `raise`

Python 解释器是 C 程序，不认识 C++ 异常。异常如果飞出绑定函数，进程就直接终止。所以必须在边界上接住，换成 C API 的办法报告：先用 `PyErr_SetString` 设置一个 Python 异常，再返回 `nullptr`。

pybind11 已经替你做好了：

```cpp title="convert.cpp（节选）"
int at(int i) {
  if (i > 2) throw std::out_of_range("index out of range");
  return i * 10;
}
void fail() { throw std::runtime_error("shape mismatch"); }
```

```text title="at(9) 和 fail()"
IndexError: index out of range
RuntimeError: shape mismatch
```

| C++ 异常 | Python 异常 |
|---|---|
| `std::out_of_range` | `IndexError` |
| `std::invalid_argument`、`std::domain_error`、`std::length_error`、`std::range_error` | `ValueError` |
| `std::overflow_error` | `OverflowError` |
| `std::bad_alloc` | `MemoryError` |
| 其他 `std::exception` | `RuntimeError` |

Table: pybind11 默认的异常对应关系

PyTorch 有自己的异常类型，比如 `c10::IndexError`、`c10::OutOfMemoryError`，它们都继承 `c10::Error`。按默认规则会全部变成 `RuntimeError`，所以 PyTorch 注册了自己的翻译器，是一长串 `catch`：

```cpp title="torch/csrc/Exceptions.h（裁短）"
  _CATCH_GENERIC_ERROR(IndexError, PyExc_IndexError, retstmnt)
  _CATCH_GENERIC_ERROR(ValueError, PyExc_ValueError, retstmnt)
  // ... 十来个子类
  _CATCH_GENERIC_ERROR(Error, PyExc_RuntimeError, retstmnt)      // 基类放在最后
```

每一行展开成一个 `catch`。C++ 从上到下找第一个能接住的，所以子类要写在基类前面，否则全被 `c10::Error` 接走。

用 C API 手写的函数没有 pybind11 保护，就在首尾加上开头见过的那对宏：

```cpp title="torch/csrc/Exceptions.h（裁短）"
#define HANDLE_TH_ERRORS   try { /* ... */
#define END_HANDLE_TH_ERRORS                                        \
  } catch (const std::exception&) {                                 \
    torch::translate_exception_to_python(std::current_exception()); \
    return nullptr;                                                 \
  }
```

真实的宏里还有一层：C++ 代码用 `TORCH_WARN` 发出的警告先攒着，返回 Python 之前，再统一变成 Python 的 `warnings`。

以一次越界的索引为例，各方是这样交接的：

```mermaid
%% 图：一次 TORCH_CHECK_INDEX 失败从 kernel 到 Python IndexError 的交接
sequenceDiagram
    participant PY as Python 解释器（C 代码）
    participant TH as 绑定函数（HANDLE_TH_ERRORS 包住）
    participant KN as C++ kernel
    participant TR as translate_exception_to_python
    PY->>TH: 按 C 函数指针调用
    TH->>KN: 在 try 块里调用算子
    KN--xTH: TORCH_CHECK_INDEX 失败，throw c10::IndexError
    Note over TH,KN: 栈展开，沿途局部对象逆序析构（守卫恢复、引用计数递减）
    TH->>TR: catch 住 std::exception，转交 std::current_exception()
    TR->>TR: 重新抛出，按类型匹配到 c10::IndexError 分支
    TR-->>TH: PyErr_SetString(PyExc_IndexError, 消息)
    TH-->>PY: return nullptr
    Note over PY: 返回值是 NULL 且错误状态已设置，raise IndexError
```

C++ 异常只在右边三列之间传播，回到解释器的那条箭头是普通的返回值。

**反方向也有同样的问题**：C++ 调用 Python 函数，用的是 `PyObject_Call`，Python 那边抛了异常，C++ 只会得到一个 `nullptr`。pybind11 写 `callback(1, 2)` 时替你检查，失败就抛出 C++ 异常 `py::error_already_set`。这个异常带着原来的 Python 异常，如果没人处理，一路传回边界，会原样还给 Python。PyTorch 里手写 C API 的地方，对应的类型叫 `python_error`。它可能穿过释放了 GIL 的代码，所以拷贝和析构时会自己去获取 GIL。

同样的道理，C++ 异常也不能飞出 `extern "C"` 的回调函数，因为调用它的往往是 C 代码。析构函数和标了 `noexcept` 的函数也不行，异常一飞出来，进程就终止。

> [!TIP] Java 经验参照：ThrowNew 与 ExceptionCheck
> JNI 也不允许 C++ 异常飞出 native 方法，要用 `env->ThrowNew` 设置异常，再正常返回；调回 Java 之后要用 `ExceptionCheck` 检查。Python 这边是同一套规矩，只是两步都有人替你写好了。

## 五、GIL：什么时候释放，什么时候重新获取

### 1. 为什么要有这把锁

`Py_INCREF` 就是一次普通的加一，不是原子操作。两个线程同时加同一个对象，会丢掉一次，[《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)讲过这种数据竞争。Python 没有给每个对象配一把锁，而是整个解释器共用一把：**GIL**（Global Interpreter Lock）。拿到它的线程才能执行 Python 代码、碰 Python 对象。

它在 Python 线程之间怎样交接，[《并发：线程与进程》](/python-concurrency-threads-and-processes.html)讲过。写 C++ 扩展时要记住的是：**从 Python 调进来时，GIL 已经在你手里；你不放，别的 Python 线程就都停着。**

### 2. 释放：`gil_scoped_release`

用睡 300 毫秒代替一次耗时的计算，两个版本只差一行：

```cpp title="gil.cpp（节选）"
void hold() { compute(); }
void release() {
  py::gil_scoped_release no_gil;         // 构造时释放，析构时重新获取
  compute();
}
```

同时让另一个 Python 线程每 10 毫秒加一次数。`hold()` 运行期间它只走了 1 步，`release()` 期间走了 30 步。

`gil_scoped_release` 就是[《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)讲的守卫，构造和析构各调一个 C API 函数：

```cpp title="pybind11 3.1.0 pybind11/gil.h（裁短）"
class gil_scoped_release {
public:
    explicit gil_scoped_release(bool disassoc = false) {
        tstate = PyEval_SaveThread();        // 释放
    }
    ~gil_scoped_release() {
        PyEval_RestoreThread(tstate);        // 重新获取，获取不到就等
    }
private:
    PyThreadState *tstate;
};
```

不用 pybind11 的代码里，会看到一对宏 `Py_BEGIN_ALLOW_THREADS` / `Py_END_ALLOW_THREADS`，展开后就是这两个函数。

该释放的有三种情况：

- **算得久**。一次矩阵乘法可能几十毫秒，不释放，主进程里的其他线程（日志、监控、DataLoader 的 `pin_memory` 线程）都停着。
- **会等待**。等 GPU、等网络、等另一个线程。如果对方要先获取到 GIL 才能往下走，不释放就是死锁。
- **释放很大的内存**。PyTorch 释放一个 `torch.Tensor` 时，专门先释放 GIL 再释放数据，因为归还一大块 mmap 的内存可能要几毫秒。

> [!NOTE] 不知道会在哪个线程上释放
> 一个 C++ 对象被两边共用，最后一次释放可能发生在 Python 线程，也可能在 C++ 线程，事先不知道手里有没有 GIL。PyTorch 的 `torch::impl::destroy_without_gil<T>` 专门用作 `shared_ptr` 的删除器：先看是否持有 GIL，持有就释放，再 `delete`。

PyTorch 为每个 `Tensor` 方法生成的 `dispatch_xxx`，第一行都是它。`torch.ops` 的入口也是，前后各转换一次，中间释放：

```cpp title="torch/csrc/jit/python/pybind_utils.cpp（裁短）"
  auto [found_op, stack] = getOpWithStack(operations, args, kwargs);   // 持有 GIL：转换参数
  {
    pybind11::gil_scoped_release no_gil_guard;
    found_op->getOperation()(stack);                                   // 不持有：跑算子
  }
  return createPyObjectForStack(std::move(stack));                     // 持有：转换结果
```

放到时间轴上，中间那段正是别的 Python 线程能跑的时候：

```mermaid
%% 图：一次 torch.ops 调用里 GIL 的交接：中间算子执行的那段，其他 Python 线程获取到 GIL 继续运行
sequenceDiagram
    participant M as 调用 torch.ops 的线程
    participant G as GIL
    participant W as 另一个 Python 线程
    Note over M: 持 GIL：getOpWithStack 把 Python 参数转成 IValue 栈
    M->>G: gil_scoped_release 构造：PyEval_SaveThread 交出 GIL
    G->>W: W 获取到 GIL，继续执行 Python 字节码
    Note over M: 不持 GIL：Dispatcher 跑算子，可能几十毫秒
    M->>G: 守卫析构：PyEval_RestoreThread 请求 GIL
    G->>W: 切换间隔到期，要求 W 让出
    W->>G: W 交还 GIL
    G->>M: M 重新获取 GIL
    Note over M: 持 GIL：createPyObjectForStack 把结果转回 Python 对象
```

整个函数都不碰 Python 对象时，可以不改函数，在绑定时声明：

```cpp title="call_guard"
m.def("release", &compute, py::call_guard<py::gil_scoped_release>());
```

pybind11 会先转换好参数再释放，重新获取之后才转换返回值。

### 3. 释放之后不能碰什么

释放之后，这个线程不能再碰任何 Python 对象，连加减计数都不行。最容易踩的坑是看不见的那次减一：

```cpp title="gil.cpp：bad"
void bad(py::object arg) {
  py::gil_scoped_release no_gil;
  py::object obj = std::move(arg);
  compute();
}                                        // 先析构 obj：减计数，可这时 GIL 还没重新获取
```

局部变量按声明的逆序析构。`obj` 后声明，先析构，那时 `no_gil` 还在。pybind11 能查出来，进程直接终止：

```text title="bad([]) 的报错（节选）"
pybind11::handle::dec_ref() is being called while the GIL is either not held or invalid.
...
The failing pybind11::handle::dec_ref() call was triggered on a list object.
```

编译时定义了 `NDEBUG`（CMake 的 Release 模式就会定义），这个检查就没有了，换成偶尔出现的崩溃。改法是给释放的那一段单独加一层花括号，`py::object` 都放在外面：

```cpp title="正确的写法"
void good(py::object obj) {
  {
    py::gil_scoped_release no_gil;
    compute();
  }                                      // 先重新获取 GIL
}                                        // 再析构 obj
```

**那么开头的 `dispatch_contiguous`，释放之后为什么能用 `self`？** `self` 是 `const Tensor&`，引用的是 `THPVariable` 里的 `cdata`。这块内存虽然在 Python 对象里，但它是一个 C++ 对象，读它不需要动 `ob_refcnt`。而且调用方的 Python 代码还持有这个 `Tensor`，调用没返回，它就不会被释放。

规则可以这样记：**先把要用的东西全部转成 C++ 类型，再释放。**

### 4. 重新获取：C++ 线程调用 Python

反过来，一个 C++ 自己启动的线程想调 Python 函数，手里没有 GIL，要先拿：

```cpp title="gil.cpp：call_from_thread"
void call_from_thread(py::function callback) {
  std::thread t([&callback] {
    compute();
    py::gil_scoped_acquire gil;                 // 先获取 GIL
    callback("hello from a C++ thread");
  });
  py::gil_scoped_release no_gil;                // 等的时候释放，否则那个线程永远拿不到
  t.join();
}
```

两行都不能少。少了 `gil_scoped_acquire`，是没有锁就碰 Python 对象；少了 `gil_scoped_release`，主线程持有 GIL 等 `t`，`t` 等 GIL，两边都不动。

`gil_scoped_acquire` 可以嵌套，已经持有 GIL 时再构造一个也没有问题。不确定现在有没有 GIL，直接写上就行。

还要留意异常。`callback` 里抛出的 Python 异常，到了 C++ 这边是 `py::error_already_set`。它要是飞出线程函数，整个进程就终止了。这个例子为了短没有处理，真实的代码要在 `gil` 还在的时候就用 `try` / `catch` 接住，因为读取异常的内容也要持有 GIL。

vLLM 的 sleep 模式里有一处真实的例子。它替换了 PyTorch 的显存分配函数，分配显存时要通知 Python，而分配可能发生在任何地方，也不知道当时有没有 GIL，于是先拿再说。这个文件用的是 C API，拿和放要手工配对：

```cpp title="vLLM v0.35.0 csrc/cumem_allocator.cpp（裁短）"
  PyGILState_STATE gstate = PyGILState_Ensure();
  // ... 把参数装进元组 arg_tuple
  PyObject* py_result =
      PyObject_CallFunctionObjArgs(g_python_malloc_callback, arg_tuple, NULL);
  Py_DECREF(arg_tuple);

  if (!py_result) {
    PyErr_Print();
    PyGILState_Release(gstate);      // 提前返回，也要先释放
    return nullptr;
  }

  PyGILState_Release(gstate);
```

中间那个提前返回也要记得释放，漏掉一处就会卡死整个进程。用守卫就没有这个问题。

> [!NOTE] 进程退出时
> C++ 的全局对象可能比解释器活得更久。它们析构时如果还要减 Python 的计数，解释器已经不在了。PyTorch 的做法是先问 `Py_IsInitialized()`，已经关闭就什么都不做，宁可不减。

> [!TIP] Java 经验参照：AttachCurrentThread
> JNI 里，C++ 自己的线程要先 `AttachCurrentThread` 才能调 Java，`gil_scoped_acquire` 也会为新线程做类似的登记。不同的是，附着之后的 Java 线程互不影响；而持有 GIL 时，别的 Python 线程都停着，所以这一段要尽量短。

### 5. 两把锁的死锁

GIL 是一把锁，和别的锁一起用，就有顺序问题。最常见的情形是：

```mermaid
%% 图：GIL 与 C++ mutex 的死锁环：线程 A 持 mutex 等 GIL，线程 B 持 GIL 等 mutex
flowchart TB
    TA["<b>线程 A</b><br/>C++ 线程，要回调 Python"]
    TB["<b>线程 B</b><br/>Python 线程，要进 C++"]
    MU["std::mutex m"]
    GIL["GIL"]
    TA ==>|"已持有"| MU
    TA -.->|"等待 gil_scoped_acquire"| GIL
    TB ==>|"已持有"| GIL
    TB -.->|"等待 lock(m)"| MU
```

粗线是已经持有的，虚线是在等的，连成一圈，谁也动不了。

办法和其他多把锁的情形一样，固定顺序：**先获取 GIL，再获取 C++ 的锁**。已经持有 C++ 的锁又要回调 Python，就先释放 C++ 的锁。线程 B 在等 C++ 的锁之前先释放 GIL，也能打破这个圈。

比起普通的锁，GIL 更容易让人中招，因为它常常是隐式的：析构一个 `py::object`、写一条转发到 Python 的日志，都在要它。

程序卡住不动时，用 gdb 看各个线程停在哪里。一个停在 `PyEval_RestoreThread` 或 `take_gil`，另一个停在 `pthread_mutex_lock`，就是它。

### 6. 没有 GIL 的 Python

从 3.13 起，CPython 另有一种不带 GIL 的构建（free-threaded，可执行文件叫 `python3.14t`）。规则要说得更准确一些：

- **碰 Python 对象的条件，是这个线程已经附着（attached）到解释器**。普通构建里，附着就是持有 GIL，两者是一回事。没有 GIL 的构建里，多个线程可以同时附着，但没附着的线程仍然不能碰。
- 所以 **`gil_scoped_release` 和 `gil_scoped_acquire` 照样要写**。长时间计算不释放，垃圾回收要让所有线程停下来时，就得等你。
- 原来靠 GIL 保护的 C++ 数据，比如一个全局的 `std::vector`，现在要自己加锁。

扩展要声明自己支持，否则一导入，解释器就会重新打开 GIL，并打印一条警告：

```cpp title="声明不依赖 GIL"
PYBIND11_MODULE(demo2, m, py::mod_gil_not_used()) { /* ... */ }      // pybind11

PyUnstable_Module_SetGIL(module, Py_MOD_GIL_NOT_USED);               // C API，torch/csrc/Module.cpp
```

## 六、`THPVariable`：`torch.Tensor` 在内存里的样子

现在把整数换成 `Tensor`。第三章看过它的结构体：Python 对象的头部，后面接一个 `at::Tensor`。

### 1. 两种视角

```mermaid
%% 图：一个 torch.Tensor 实例的内存布局与两种指针视角
flowchart TB
    INTERP["解释器拿 PyObject*：只读头部"]
    CPP["THPVariable_Unpack 拿 THPVariable*：读 cdata"]
    subgraph OBJ["一个 torch.Tensor 实例：tp_alloc 分配的 sizeof(THPVariable) 字节"]
        HEAD["<b>PyObject_HEAD</b><br/>• ob_refcnt：Python 引用计数<br/>• ob_type：类型指针"]
        CDATA["<b>at::Tensor cdata</b><br/>8 字节句柄：intrusive_ptr&lt;TensorImpl&gt;"]
        HOOKS["<b>两个 PyObject* 字段</b><br/>• backward_hooks<br/>• post_accumulate_grad_hooks"]
        HEAD ~~~ CDATA ~~~ HOOKS
    end
    TYPEOBJ["<b>类型对象 PyTypeObject</b><br/>torch.Tensor 或它的子类"]
    IMPL["<b>TensorImpl</b><br/>C++ 堆上，有自己的 C++ 引用计数"]
    INTERP -->|"对象首地址"| HEAD
    CPP -->|"同一个地址，reinterpret_cast"| HEAD
    HEAD -->|"ob_type"| TYPEOBJ
    CDATA -->|"一个 C++ 强引用"| IMPL
```

`at::Tensor` 只是一个 8 字节的指针（[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)），所以一个 `torch.Tensor` 对象，对 `TensorImpl` 贡献一个 C++ 引用。图里有两个计数：头部的 `ob_refcnt`，和 `TensorImpl` 里的 C++ 计数。

### 2. `THPVariable_Wrap`：C++ → Python

把一个 `at::Tensor` 变成 Python 对象，先看有没有现成的，没有才新建：

```cpp title="torch/csrc/autograd/python_variable.cpp（裁短）"
template <typename T>
static PyObject* THPVariable_WrapWithType(
    T&& var,
    std::optional<PyTypeObject*> desired_type) {
  if (!var.defined()) {
    Py_RETURN_NONE;
  }

  c10::TensorImpl* tensor_impl = var.unsafeGetTensorImpl();
  THPObjectPtr obj(PyObjectPreservation::get_or_init(*tensor_impl, [&]() {
    PyTypeObject* type = reinterpret_cast<PyTypeObject*>(THPVariableClass);
    // ...
    PyObject* wrapper = type->tp_alloc(type, 0);
    // ...
    auto v = reinterpret_cast<THPVariable*>(wrapper);
    new (&v->cdata) Tensor(std::forward<T>(var));
    return wrapper;
  }));
  // ...
  return obj.release();
}
```

- **没有定义的 `Tensor`** 变成 `None`。
- **`get_or_init`**：`TensorImpl` 里有个字段 `pyobj_slot_`，记着它对应的 Python 对象。已经有了，就加一次计数直接返回；没有，才运行后面的 lambda 新建一个。所以同一个 `TensorImpl` 不管从 C++ 返回多少次，Python 里得到的都是同一个对象。
- **`tp_alloc`**：让 Python 分配 `sizeof(THPVariable)` 字节，填好头部，计数为 1。
- **`new (&v->cdata) Tensor(...)`**：叫 **placement new**。内存已经由 Python 分配好了，只在这个地址上运行构造函数，不再申请内存。Python 不会替你调 C++ 的构造函数，所以要自己来。
- **`std::forward<T>(var)`**：传进来的是临时对象就移动，C++ 计数不变；否则拷贝，计数加一。

### 3. 释放

有手工构造，就要有手工析构。Python 计数到 0 时，解释器调用类型表里的 `tp_dealloc`：

```cpp title="torch/csrc/autograd/python_variable.cpp"
static void THPVariable_dealloc(PyObject* self) {
  PyObject_GC_UnTrack(self);                    // 告诉垃圾回收，不用再管它了
  THPVariable_clear((THPVariable*)self);        // 放掉它持有的所有引用
  ((THPVariable*)self)->cdata.~Variable();      // 手工调析构函数，和 placement new 配对
  Py_TYPE(self)->tp_free(self);                 // 归还内存
}
```

`Variable` 是 `at::Tensor` 的别名。`THPVariable_clear` 里有一句断言很能说明问题：

```cpp title="THPVariable_clear（节选）"
      // A Tensor's Python object should only be destroyed when the Tensor has
      // no other references too.
      TORCH_INTERNAL_ASSERT(self->cdata.use_count() == 1);
```

Python 对象释放时，C++ 计数一定是 1，也就是只剩 `cdata` 自己。换句话说，只要 C++ 那边还有人持有，Python 对象就不会走到这里。这是怎么保证的，下一章讲。

### 4. 为什么不用 pybind11 绑定 `Tensor`

`torch/csrc/` 里两种写法都有。`Tensor`、`torch.device`、`torch.dtype`、`Storage` 是手写的 C API；`torch.library`、分布式的 `ProcessGroup`、JIT 的大部分是 pybind11。`Module.cpp` 用 C API 创建好模块之后，也是把它交给 pybind11 接着添加函数。

`Tensor` 要手写，有三个原因：

1. **两边要互相持有。** `py::class_` 的 holder 只有一个方向：Python 对象拥有 C++ 对象。`Tensor` 还要求反过来，C++ 那边还持有时，Python 对象不能释放，而且永远是同一个。
2. **参数解析要快。** 每次方法调用都要解析参数。PyTorch 用自己的 `PythonArgParser`，签名写成字符串，第一次调用时解析一次，之后只做匹配；遇到真正的 `torch.Tensor`，只比较一次类型指针。它还要顺便处理 `__torch_function__`。
3. **垃圾回收和子类。** 哪些引用要报告给 Python 的垃圾回收，取决于 C++ 那边的计数（第七章）；`torch.nn.Parameter` 这样的子类，也要能直接当成 `Tensor` 用。`Tensor` 还有自己的元类 `_TensorMeta`，每定义一个子类，都会检查它有没有写 `__torch_dispatch__`。

```cpp title="torch/csrc/utils/python_arg_parser.h 开头的注释（节选）"
//   static PythonArgParser parser({
//     "norm(Scalar p, int64_t dim, bool keepdim=False)",
//     "norm(Scalar p=2)",
//   });
//   ParsedArgs<3> parsed_args;
//   auto r = parser.parse(args, kwargs, parsed_args);
//   if (r.idx == 0) {
//     norm(r.scalar(0), r.int64(1), r.bool(0));
//   } else {
//     norm(r.scalar(0));
//   }
```

这些函数由[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)讲的代码生成器写出来，每个方法都是同样的三件：一个 `PythonArgParser`，一个 `dispatch_xxx`，一个 `THPVariable_Wrap`。

> [!NOTE] THP 是什么的缩写
> TorcH Python。PyTorch 的前身是 Lua 写的 Torch7，底层的 C 库叫 `TH`。最早的 Python 绑定手写在它上面，加个 `P`，就是 `THP`。`HANDLE_TH_ERRORS` 里的 `TH` 也是这么来的。那个 C 库早已删除，前缀留了下来。

## 七、两个引用计数怎样联动

### 1. 问题：`del t` 之后，对象还要不要

`cdata` 让 Python 对象持有 `TensorImpl`，这个方向很简单。难的是反方向。写一个扩展，在 C++ 里存一个 `Tensor`：

```cpp title="tensors.cpp（节选）"
static std::vector<at::Tensor> kept;

PYBIND11_MODULE(tensors, m) {
  m.def("keep", [](const at::Tensor& t) { kept.push_back(t); });
  m.def("get", [] { return kept.back(); });
  m.def("clear", [] { kept.clear(); });
  // ... counts：读出两个计数
}
```

```python title="run_tensors.py（节选）"
t = torch.ones(3)
t.my_tag = "hello"       # 挂一个自己的属性
tensors.keep(t)          # C++ 存了一份
del t                    # Python 这边没有名字了
u = tensors.get()        # 再从 C++ 拿回来
print(u.my_tag)          # 还应该是 hello
```

`my_tag` 存在 Python 对象里，不在 `TensorImpl` 里。如果 `del t` 时 Python 对象就释放了，`get()` 只能新建一个，`my_tag` 就丢了。用户会觉得，明明是同一个 `Tensor`，怎么属性没了。

所以规则是：**只要 C++ 那边还有别人持有，Python 对象就必须活着。**

### 2. 办法：1 变 2 时加，2 变 1 时减

C++ 计数是 1，说明只有 `cdata` 持有。变成 2，说明 C++ 那边有了第二个所有者，这时给 Python 对象加一次计数，相当于 C++ 也持有它。变回 1，再减掉。看实际运行的结果：

```text title="输出（torch 2.14.0）"
t = torch.ones(3)                C++ = 1  Python = 1
keep(t)                          C++ = 2  Python = 2
del t                            C++ = 2  Python = 1
u = get()                        C++ = 2  Python = 2
same object: True  my_tag: hello
clear()                          C++ = 1  Python = 1
```

![创建、keep、del t、get、clear、del u 六步里，C++ 计数和 Python 计数各是多少，以及谁持有 Python 对象](/img/in-post/cpp-python-binding-part-1-refcount-gil-and-pybind11-two-counts.svg)

- **`keep(t)`**：C++ 计数 1 → 2，顺带把 Python 计数也加一。
- **`del t`**：Python 计数减一，停在 1。这一个是 C++ 替它持有的，所以对象没有释放。
- **`get()`**：`pyobj_slot_` 里有现成的对象，加一次计数返回，还是原来那个。
- **`clear()`**：C++ 计数 2 → 1，减掉替它持有的那一个。
- **`del u`**（图中最后一步）：Python 计数到 0，对象释放，`cdata` 析构，C++ 计数到 0，`TensorImpl` 也释放。

> [!TIP] 在 C++ 里长期保存一个 Tensor
> 存 `at::Tensor`，不要存 `PyObject*`。拷贝一个 `at::Tensor`，两边的计数都会处理好。

### 3. 源码里的位置

`TensorImpl` 的计数是一个 64 位整数，低 32 位是强引用计数，最高位 `kHasPyObject` 表示有没有对应的 Python 对象（[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)）。拷贝和销毁 `intrusive_ptr` 时，各多判断一次：

```cpp title="c10/util/intrusive_ptr.h（裁短）"
        // retain_：加完之后
        if (detail::has_pyobject(combined) && detail::refcount(combined) == 2) {
          target_->incref_pyobject();
        }

      // reset_：减完之后
      if (has_pyobject && new_refcount == 1) {
        target->decref_pyobject();
      }
```

`decref_pyobject` 最后走到的函数，会自己去获取 GIL：

```cpp title="torch/csrc/PyInterpreter.cpp"
void ConcretePyInterpreterVTable::decref(PyObject* pyobj) const {
  // Leak the pyobj if not initialized.  This can happen if we are running
  // exit handlers that are destructing tensors with residual (owned)
  // PyObjects stored in them.
  if (!Py_IsInitialized())
    return;
  pybind11::gil_scoped_acquire gil;
  Py_DECREF(pyobj);
}
```

拷贝和销毁 `Tensor` 可能发生在任何线程，包括已经释放 GIL 的算子里。库替你处理好了，所以第五章的规则只管你自己的代码：释放 GIL 之后可以放心拷贝 `at::Tensor`，不能碰 `py::object`。

代价是有的。计数每次在 1 和 2 之间变化，都要争一次 GIL。如果在 kernel 的循环里反复拷贝、销毁输入的 `Tensor`，其他 Python 线程又很忙，就会变慢。kernel 的参数写成 `const at::Tensor&`，里面也不拷贝，就没有这个问题。

`TensorImpl` 在 `libc10.so` 里，这个库不依赖 Python，怎么能调 `Py_DECREF`？它只定义了一个接口 `PyInterpreterVTable`，由 `libtorch_python.so` 加载时把实现填进去。这是[《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)讲过的依赖倒置：下层定义接口，上层提供实现。

> [!NOTE] 进阶：新建对象时怎样写入 slot
> `get_or_init` 新建之后，要把地址写进 `pyobj_slot_`，并设置 `kHasPyObject`。
> - **C++ 计数是 1**：没有别的线程能看到这个 `Tensor`，直接写，不用原子操作。
> - **C++ 计数大于 1**：可能有两个线程同时在新建，用 CAS（[《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)）写，只有一个成功，输的那个丢掉自己的，用对方的。赢的那个还要先给 Python 对象加一次计数，再设置 `kHasPyObject`，补上「计数大于 1 时，C++ 替它持有一个」。读的一方也有配合：计数加一用的是 `relaxed`，所以取地址之前先放一道 acquire 栅栏，保证看到 `kHasPyObject` 时，地址已经写好了。

### 4. 进阶：循环引用

引用计数处理不了环。`t` 的 hook 是一个闭包，闭包里又用到了 `t`，两边互相持有，计数永远到不了 0。Python 另有一个垃圾回收器专门找这种环，它需要每个类型回答：**你持有哪些 Python 对象？** 这就是类型表里的 `tp_traverse`：

```cpp title="torch/csrc/autograd/python_variable.cpp（裁短）"
static int THPVariable_traverse(PyObject* self, visitproc visit, void* arg) {
  THPVariable* var = reinterpret_cast<THPVariable*>(self);
  Py_VISIT(var->backward_hooks);
  Py_VISIT(var->post_accumulate_grad_hooks);
  const auto& tensor = THPVariable_Unpack(var);
  if (tensor.defined()) {
    auto autograd_meta = torch::autograd::impl::get_autograd_meta(tensor);
    if (tensor.use_count() == 1) {
      if (autograd_meta) {
        const auto& grad_fn = autograd_meta->grad_fn_;
        if (grad_fn && grad_fn.use_count() == 2) {
          Py_VISIT(grad_fn->pyobj_slot()->load_pyobj());
          // ...
```

自己的字段直接报告。经过 C++ 对象间接持有的，要先确认是独占的才报告：`tensor` 的计数是 1，说明只有这个 Python 对象持有它；`grad_fn` 的计数是 2，一个来自 `tensor`，另一个来自 `grad_fn` 自己的 Python 对象。如果 C++ 那边还有别人在用，却报告成「归我管」，垃圾回收就可能清掉别人正在用的对象。

为了速度，PyTorch 不会遍历整张计算图，所以有些环是回收不了的，表现就是显存不释放。

自己写的类如果持有 Python 对象（比如存了一个回调），也会遇到环。pybind11 的类默认不参与垃圾回收，要用 `py::custom_type_setup` 补上 `tp_traverse` 和 `tp_clear`；更简单的办法是提供一个 `close()`，用完时主动放掉回调。

> [!TIP] Java 经验参照：跨边界的环
> JVM 能回收 Java 堆里的任何环，但看不进 C++ 堆。C++ 通过 global reference 持有一个 Java 对象，它就一直活着，只能靠人去 `DeleteGlobalRef`。Python 把这件事交给扩展：`tp_traverse` 报告对了，穿过 C++ 的环也能回收。

## 八、一次 `torch.ops` 调用的完整路径

现在可以回答核心问题了。注册一个算子：

```cpp title="tensors.cpp（节选）"
static at::Tensor scale(const at::Tensor& x, double alpha) {
  std::printf("inside the kernel: C++ count of x = %zu, GIL held = %d\n", x.use_count(), PyGILState_Check());
  return x * alpha;
}
TORCH_LIBRARY(myops, m) { m.def("scale(Tensor x, float alpha) -> Tensor", &scale); }
```

在 Python 里调用 `y = torch.ops.myops.scale(t, 2.0)`，运行时打印：

```text title="输出（torch 2.14.0）"
inside the kernel: C++ count of x = 2, GIL held = 0
after the call: input            C++ = 1  Python = 1
after the call: output           C++ = 1  Python = 1
```

kernel 里 C++ 计数是 2，不持有 GIL；调用结束，输入和输出的计数都是 1。下面看这几个数字是怎么来的。

### 1. 找到入口

`torch.ops.myops.scale` 第一次访问时，`torch/_ops.py` 按名字 `myops::scale` 去 C++ 里查，得到一个 Python 函数对象，并缓存起来。它是 pybind11 包好的，参数是 `const py::args&` 和 `const py::kwargs&`，因为算子的签名写在 schema 里，运行时才知道。

进入 C++ 后，先扫一遍参数，看有没有定义了 `__torch_function__` 的子类。没有，就进入第五章看过的 `invokeOperatorFromPython`。

### 2. 转换参数：持有 GIL

`getOpWithStack` 对照 schema，把参数一个个放进 `IValue` 的栈里（`IValue` 能装下任意类型的参数，见[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)）。schema 说第一个参数是 `Tensor`，就走这个分支：

```cpp title="torch/csrc/jit/python/pybind_utils.cpp（裁短）"
    case TypeKind::TensorType: {
      // ...
      if (THPVariable_Check(obj.ptr())) {
        auto var = py::cast<autograd::Variable>(obj);
        return var;
      }
```

- **第 1 次转换**：`PyObject*` → `at::Tensor`。`py::cast` 用的就是第四章的 caster，拷贝一个 `at::Tensor`，**C++ 计数 1 → 2**。按上一章的规则，Python 计数也加一。
- **第 2 次转换**：`at::Tensor` → `IValue`。`return var;` 时 `var` 马上就要销毁，编译器直接把它移进 `IValue`，计数不变。

`2.0` 走另一个分支，变成一个装着 `double` 的 `IValue`。类型对不上，在这一步就报错：

```text title="把字符串传给 Tensor 参数"
RuntimeError: myops::scale() Expected a value of type 'Tensor' for argument 'x' but instead found type 'str'.
```

### 3. 跑算子：释放 GIL

`gil_scoped_release` 构造之后，Dispatcher 找到 CPU 的 kernel，再把栈里的 `IValue` 拆成函数的参数：

- **第 3 次转换**：`IValue` → `const at::Tensor&`，只是一个引用，计数不变。所以 kernel 里看到的是 2：`cdata` 一个，栈上的 `IValue` 一个。
- kernel 返回一个新的 `at::Tensor`，计数 1，还没有对应的 Python 对象。
- 输入从栈里弹出，**C++ 计数 2 → 1**，触发 `decref_pyobject`。这时 GIL 是释放的，所以它临时重新获取，减一，再释放。
- **第 4 次转换**：结果 → `IValue`，压栈，靠移动，计数不变。

### 4. 转换结果：重新获取 GIL

`createPyObjectForStack` 把结果从 `IValue` 里移出来，放在局部变量 `tensor` 里，再转成 Python 对象：

- **第 5 次转换**：`at::Tensor` → `PyObject*`，调用 `THPVariable_Wrap`。没有现成的 Python 对象，新建一个，拷贝到 `cdata`，C++ 计数 1 → 2，Python 计数也是 2。
- 局部变量 `tensor` 析构，C++ 计数 2 → 1，Python 计数跟着 2 → 1。

于是 `y` 拿到一个全新的 `torch.Tensor`，两个计数都是 1。

如果传给 `THPVariable_Wrap` 的是临时对象，`cdata` 用移动构造，C++ 计数一直是 1，上面这一加一减都省了。内置算子生成的绑定就是这样写的。

### 5. 汇总

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：一次 torch.ops 调用的汇总：从 pybind11 胶水到 kernel，标出每处引用计数与 GIL 的变化
flowchart TD
    A["<b>Python: torch.ops.myops.scale(t, 2.0)</b><br/>GIL: 持有"] --> B["<b>pybind11 cpp_function 胶水</b><br/>args/kwargs → py::args/py::kwargs"]
    B --> C["<b>_maybe_handle_torch_function</b><br/>扫描 __torch_function__（borrowed 引用）"]
    C --> D["<b>createStackForSchema → toIValue</b><br/>• 转换 1：PyObject* → at::Tensor（type_caster::load / THPVariable_Unpack，C++ 计数 1→2，Py_INCREF）<br/>• 转换 2：at::Tensor → IValue"]
    D --> E["<b>gil_scoped_release</b><br/>GIL: 释放"]
    E --> F["<b>Dispatcher::callBoxed → KernelFunction boxed 路径</b><br/>• 转换 3：IValue → const Tensor&（引用，不改计数）<br/>• kernel 运行，产出新 Tensor<br/>• 输入 IValue 出栈，C++ 计数 2→1 → decref_pyobject：临时 gil_scoped_acquire，Py_DECREF(t)<br/>• 转换 4：Tensor → IValue 压栈"]
    F --> G["<b>gil_scoped_release 析构</b><br/>GIL: 重新持有"]
    G --> H["<b>createPyObjectForStack → toPyObject</b><br/>转换 5：IValue → Tensor → PyObject*（type_caster::cast / THPVariable_Wrap：tp_alloc + placement new cdata，设 kHasPyObject）"]
    H --> I["<b>返回 py::object 给解释器</b><br/>Python: y 得到新 torch.Tensor"]
```

{% include anim.html name="cpp-python-binding-part-1-refcount-gil-and-pybind11-op-trip-steps" title="一次 torch.ops.myops.scale(t, 2.0) 的逐步演示：GIL 在 M、W 两个线程间的交接，t 与 y 的 C++ 计数、kHasPyObject、Python 计数，IValue 栈的内容" %}

| 问题 | 答案 |
|---|---|
| 几次类型转换 | 输入 3 次：`PyObject*` → `at::Tensor` → `IValue` → `const at::Tensor&`<br/>输出 2 次：`at::Tensor` → `IValue` → `PyObject*`<br/>都只动指针，不拷贝数据 |
| 输入的 C++ 计数 | 1 → 2（转换参数）→ 1（出栈） |
| 输入的 Python 计数 | 跟着加一次、减一次；减的那次临时重新获取 GIL |
| 输出的 C++ 计数 | kernel 返回时 1，新建 Python 对象时短暂到 2，回到 1 |
| GIL | 转换参数时持有，跑算子时释放，转换结果时持有 |

Table: 一次算子调用穿过边界的汇总

`torch.add(t, 1)` 这样的内置算子，走的是开头 `THPVariable_contiguous` 那种生成的函数。三步完全一样，只是不经过 `IValue`，少两次转换。

> [!TIP] Java 经验参照：同一次调用换成 JNI
> `t` 以 `jobject` 进来，用 `GetLongField` 读出 `nativeHandle` 再转成指针；结果要么新建一个 Java 包装对象，要么只返回一个 `long`。步骤大体对应，差别是 JNI 每一步都要手写，也没有 GIL 要放。

## 九、mini-c10：从 Python 调用

mini-c10 到这一步加一个文件 `python/minic10_python.cpp`，把 `Tensor`、`add`、`mul`、`no_grad` 暴露给 Python。

### 1. 绑定 `Tensor`

```cpp title="python/minic10_python.cpp（节选）"
PYBIND11_MODULE(_minic10, m) {
  py::class_<Tensor>(m, "Tensor")
      .def_property_readonly("shape", [](const Tensor& t) { return t.sizes().vec(); })
      .def("tolist", &to_list)
      .def("use_count", &Tensor::use_count);

  m.def("tensor", &from_list, py::arg("values"));
```

`from_list` 的参数是 `const std::vector<float>&`，`to_list` 返回 `std::vector<float>`，和 Python 列表的转换由 `<pybind11/stl.h>` 完成。

这里用的是 `py::class_`，和 PyTorch 不同。Python 对象单向拥有 C++ 对象，没有 `pyobj_slot_`，也没有计数联动。传参时 pybind11 直接引用 holder 里的那个 `Tensor`，不拷贝，所以 C++ 计数一直是 1，不会像第八章那样变成 2。

### 2. 算子：释放 GIL

```cpp title="python/minic10_python.cpp（节选）"
// 参数已经转成 C++ 类型，计算时不再碰 Python 对象，所以可以释放 GIL
static Tensor py_add(const Tensor& a, const Tensor& b) {
  py::gil_scoped_release no_gil;
  return add(a, b);
}
```

和 PyTorch 的 `dispatch_xxx` 是同一个写法。

### 3. `with no_grad()`

`__enter__` 和 `__exit__` 是两次独立的调用，守卫不能是局部变量，否则 `enter` 一返回就析构了。把它放进 `std::optional`，进入时造一个，退出时销毁：

```cpp title="python/minic10_python.cpp（节选）"
struct PyNoGrad {
  std::optional<NoGradGuard> guard;
  void enter() { guard.emplace(); }
  void exit(const py::args&) { guard.reset(); }
};

  py::class_<PyNoGrad>(m, "no_grad")
      .def(py::init<>())
      .def("__enter__", &PyNoGrad::enter)
      .def("__exit__", &PyNoGrad::exit);
```

### 4. 编译与运行

`CMakeLists.txt` 只多三行，`pybind11_add_module` 会加好头文件目录和文件名后缀：

```cmake title="CMakeLists.txt（新增）"
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_minic10 python/minic10_python.cpp)
target_link_libraries(_minic10 PRIVATE minic10)
```

```python title="examples/demo.py（节选）"
import _minic10 as mc

a = mc.tensor([1, 2, 3])
b = mc.tensor([10, 20, 30])
c = mc.add(a, b)
d = c                       # Python 里多一个名字，C++ 的计数不变
```

```text title="输出"
1. add: [11.0, 22.0, 33.0] shape: [3]
   mul: [10.0, 40.0, 90.0]
2. use_count: 1 same object: True
3. RuntimeError: check failed: a.sizes() == b.sizes(). add: shape mismatch, numel 3 vs 2
   TypeError: add(): incompatible function arguments. The following argument types are supported:
4. inside no_grad: False
   after: True
```

第 3 行是[《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)写的 `MINI_CHECK` 抛出的 C++ 异常，它继承 `std::exception`，pybind11 把它变成了 `RuntimeError`。

## 十、本文小结

**一个 `Tensor` 从 Python 进到 C++ 再回来，发生了什么？**

- **转换**：进去 3 次，出来 2 次，每次只动一个指针，数据不拷贝。
- **引用计数**：输入的 C++ 计数 1 → 2 → 1，Python 计数跟着加一次、减一次；调用结束，和没调过一样。
- **GIL**：转换参数和结果时持有，跑算子时释放。

写扩展时记住五条：

1. 拿到 `PyObject*`，先查清是新引用还是借用，马上包成 `py::object`。
2. 先把参数全部转成 C++ 类型，再释放 GIL；`py::object` 不要声明在释放的范围里。
3. C++ 自己的线程调 Python，先 `gil_scoped_acquire`；等这个线程时，先释放 GIL。
4. 先获取 GIL，再获取 C++ 的锁。
5. 要在 C++ 里保存 `Tensor`，就存 `at::Tensor`，不存 `PyObject*`，也不存 `IntArrayRef`。

本篇的例子都是编译完就在同一个环境里运行。换一个 PyTorch 版本、换一个 Python 版本，同一个 `.so` 就可能在 `import` 时报 `undefined symbol`，甚至加载成功却算错。为什么会这样，由[下篇](/cpp-python-binding-part-2-abi.html)来讲。

**配套代码**：小例子在 [`cpp-for-ai-infra/13-python-binding-1/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/13-python-binding-1)，`./run.sh` 编译、运行并核对输出，其中 `torch/` 目录需要 `torch==2.14.0`；这一步的 mini-c10 在 [`mini-c10/13-python-module/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/mini-c10/13-python-module)。

## 十一、自测

1. `PyList_GetItem` 和 `PyObject_GetAttrString` 返回的引用有什么不同？都当成新引用会怎样？

   <details markdown="1"><summary>答案</summary>

   前者是借用，后者是新引用。把借来的也减一次，列表里那个对象的计数就少了一个，会提前释放，之后访问列表时崩溃。

   </details>

2. 一个 C++ 函数要算 2 秒，没有释放 GIL，会有什么现象？释放之后还能用传进来的 `py::list` 吗？

   <details markdown="1"><summary>答案</summary>

   这 2 秒里进程中其他 Python 线程都不动。释放后不能碰 `py::list`，包括拷贝和析构。应该先把内容转成 `std::vector`，再释放。

   </details>

3. 下面的绑定，`f(3)` 会打印什么？

   ```cpp title="两个重载"
   m.def("f", [](double) { py::print("double"); });
   m.def("f", [](int) { py::print("int"); });
   ```

   <details markdown="1"><summary>答案</summary>

   `double`。pybind11 按注册的先后去试，浮点数的 caster 接受整数，第一个就成功了。把 `int` 的版本先注册。

   </details>

4. C++ 函数抛出 `std::runtime_error`，用 pybind11 绑定的和用 C API 手写的，各会怎样？

   <details markdown="1"><summary>答案</summary>

   pybind11 会接住，变成 Python 的 `RuntimeError`。手写的函数没人接，进程终止；要自己写 `try` / `catch`，用 `PyErr_SetString` 设置异常，返回 `nullptr`。PyTorch 用 `HANDLE_TH_ERRORS` 做这件事。

   </details>

5. `keep(t)` 之后执行 `del t`，Python 对象为什么没有释放？

   <details markdown="1"><summary>答案</summary>

   `keep` 拷贝了一个 `at::Tensor`，C++ 计数从 1 变成 2，这时 C++ 给 Python 对象也加了一次计数。`del t` 之后还剩这一个，直到 `clear()` 让 C++ 计数回到 1 才减掉。

   </details>

6. 一个 C++ 对象存了一个 Python 回调，回调里又用到这个对象的 Python 包装，会有什么问题？

   <details markdown="1"><summary>答案</summary>

   形成一个环，两边的计数都到不了 0，内存泄漏。要么实现 `tp_traverse` 和 `tp_clear`，让 Python 的垃圾回收能看到这个环；要么提供 `close()`，主动放掉回调。

   </details>

[^q0]: 指向任意 Python 对象的指针。每个 Python 对象开头都是引用计数和类型指针，`torch.Tensor` 在这 16 字节后面接了一个 `at::Tensor`。`THPVariable_Wrap` 新建或找到这样一个对象，`THPVariable_Unpack` 从里面读出 `at::Tensor`。详见[第三章](#三pyobject-与引用计数)和[第六章](#六thpvariabletorchtensor-在内存里的样子)。
[^q1]: 释放了 GIL，让其他 Python 线程能继续运行。`self` 引用的是一个 C++ 对象，读它不需要改 Python 的引用计数；调用方还持有这个 `Tensor`，调用期间它不会释放。详见[第五章](#五gil什么时候释放什么时候重新获取)。
[^q2]: 防止 C++ 异常飞进 Python 解释器。解释器是 C 程序，接不住，进程会终止。这对宏把异常接住，翻译成对应的 Python 异常，再返回 `nullptr`。详见[第四章](#四pybind11类型转换重载与异常)。
[^q3]: 两个都算数，而且会联动：C++ 计数从 1 变 2 时，给 Python 对象加一；从 2 变 1 时减一。所以只要 C++ 那边还有别人持有，Python 对象就不会释放。详见[第七章](#七两个引用计数怎样联动)。
[^q4]: 进去 3 次转换，出来 2 次，都不拷贝数据；输入的 C++ 计数 1 → 2 → 1，Python 计数跟着加一次、减一次；GIL 在转换时持有，跑算子时释放。详见[第八章](#八一次-torchops-调用的完整路径)。
