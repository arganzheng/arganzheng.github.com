---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（07）：与 Python 之间——pybind11、Python C API 与 ABI"
subtitle: "pybind11, the Python C API and ABI"
tags: [C++, AI, AI-Infra]
catalog: true
updated: 2026-11-17
---

`torch.Tensor` 在 Python 里是一个再普通不过的对象：能 `isinstance`、能子类化、能 `t.foo = 1` 挂属性、能被 `gc` 收集。但它在 C++ 里的定义，在 `torch/csrc/autograd/python_variable.h` 开头：

```cpp title="THPVariable 的定义：PyObject_HEAD 加一个 at::Tensor"
// Python object that backs torch.autograd.Variable
struct THPVariable {
  PyObject_HEAD
  // Payload
  at::Tensor cdata;
  // Hooks to be run on backwards pass (corresponds to Python attr
  // '_backwards_hooks', set by 'register_hook')
  PyObject* backward_hooks = nullptr;
  // ...
};

TORCH_PYTHON_API PyObject* THPVariable_Wrap(at::TensorBase&& var);
TORCH_PYTHON_API PyObject* THPVariable_Wrap(const at::TensorBase& var);

inline const at::Tensor& THPVariable_Unpack(PyObject* obj) {
  return THPVariable_Unpack(reinterpret_cast<THPVariable*>(obj));
}
```

再看一个 `torch.Tensor` 方法的实现。`tools/autograd/templates/python_variable_methods.cpp` 里 `contiguous()` 是这样写的：

```cpp title="python_variable_methods.cpp 里 contiguous() 的实现"
static Tensor dispatch_contiguous(const Tensor & self, at::MemoryFormat memory_format) {
  pybind11::gil_scoped_release no_gil;
  OptionalDeviceGuard device_guard(device_of(self));
  return self.contiguous(memory_format);
}

static PyObject * THPVariable_contiguous(PyObject* self, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static PythonArgParser parser({
    "contiguous(*, MemoryFormat memory_format=contiguous_format)",
  });
  ParsedArgs<1> parsed_args;
  auto r = parser.parse(self, args, kwargs, parsed_args);
  // ...
  auto& self_ = THPVariable_Unpack(self);
  auto memory_format = r.memoryformat(0);
  // ...
  return THPVariable_Wrap(dispatch_contiguous(self_, memory_format));
  END_HANDLE_TH_ERRORS
}
```

对一个 Java 工程师来说，这两段代码里陌生的不是 C++ 语法，而是两个运行时之间的边界规则：

- `PyObject_HEAD` 是什么？一个 C++ 对象 `at::Tensor` 怎么"嵌"进了一个 Python 对象里？[^q0]
- `THPVariable_Wrap` 返回裸的 `PyObject*`，谁负责释放它？`THPVariable_Unpack` 返回 `const at::Tensor&`，这个引用能活多久？[^q1]
- `pybind11::gil_scoped_release` 放掉了 GIL，之后 `self.contiguous()` 还在用 `self`——那不是一个 Python 对象里的东西吗，为什么可以碰？[^q2]
- 同一个文件里，既有 `pybind11::` 又有裸的 `PyObject*`、`Py_INCREF`。PyTorch 到底用 pybind11 还是用 Python C API？为什么 `Tensor` 不像其他类型那样用 `py::class_` 绑定？[^q3]
- `HANDLE_TH_ERRORS` / `END_HANDLE_TH_ERRORS` 把函数体包起来，C++ 的异常怎么变成 Python 的异常？[^q4]
- 写了一个自定义算子的 `.so`，`import` 时报 `undefined symbol: _ZN3c105ErrorC2E...__cxx11...`——符号明明在 `libc10.so` 里，为什么找不到？[^q5]

这些问题都发生在 Python 和 C++ 两个运行时的交界处。本文的核心问题是[系列总纲](/cpp-for-ai-infra.html)里的这一句：

> **一个 `at::Tensor` 从 Python 传到 C++ 又返回 Python，经过了几次类型转换、几次引用计数变化？[^q6] 中间 GIL 状态是什么？[^q7]**

## 一、总览

开头两段代码里陌生的不是 C++ 语法，而是 Python 与 C++ 两个运行时之间的边界规则：C++ 对象怎么嵌进 Python 对象、引用计数谁负责、GIL 何时可以放、pybind11 与裸 Python C API 为什么并存、C++ 异常怎么变成 Python 异常、`import` 时的 undefined symbol 从哪里来。本文沿这条边界从内到外展开：先是 Python C API 与 pybind11 的基本机制（第二章到第四章），再是 PyTorch 绑定 `Tensor` 的具体做法与双向持有（第五章到第七章），然后沿一次 `torch.ops.myops.op(t)` 调用回答核心问题（第八章），最后是 ABI 与扩展的兼容契约（第九章到第十一章），并在 mini-c10 里复现一次 ABI 事故（第十二章），第十三章是工程实践建议。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：沿 Python 与 C++ 的边界从内到外：基本机制 → PyTorch 的绑定 → 一次调用的完整路径 → ABI 契约
flowchart TB
    subgraph BASE["基本机制：C API 与 pybind11（第二至四章）"]
        direction TB
        C2["<b>Python C API 基础（第二章）</b><br/>• PyObject 与 PyObject_HEAD<br/>• owned 与 borrowed reference<br/>• GIL<br/>• PyObject_Call 与 PyTypeObject"]
        C3["<b>pybind11 的工作方式（第三章）</b><br/>• PYBIND11_MODULE 入口<br/>• py::handle 与 py::object<br/>• type_caster&lt;T&gt;<br/>• 函数与类绑定、异常翻译"]
        C4["<b>GIL 的释放与获取（第四章）</b><br/>• 两个守卫的实现<br/>• 什么时候必须释放<br/>• 释放后不能碰什么<br/>• 死锁模式"]
        C2 -- "手写 C API 太繁琐，用模板生成" --> C3
        C3 -- "胶水持着 GIL，kernel 要放开它" --> C4
    end
    subgraph BIND["PyTorch 怎样绑定 Tensor（第五至七章）"]
        direction TB
        C5["<b>PyTorch 如何绑定 Tensor（第五章）</b><br/>• 两条绑定路线并存<br/>• 为什么 Tensor 不用 pybind11<br/>• THPVariable_Wrap 与 Unpack<br/>• c10 不知道 Python"]
        C6["<b>双向持有（第六章）</b><br/>• 两个引用计数，谁持有谁<br/>• 计数在 1 和 2 之间变化时联动<br/>• 循环引用与 tp_traverse"]
        C7["<b>pybind.h 里的 caster（第七章）</b><br/>• at::Tensor<br/>• at::Device、at::ScalarType<br/>• at::IntArrayRef<br/>• c10::DispatchKey"]
        C5 -- "两侧各有一个引用计数" --> C6
        C6 -- "其余类型怎样过边界" --> C7
    end
    C8["<b>一次 torch.ops 调用的完整路径（第八章）</b><br/>• 持 GIL 转参数<br/>• 释放 GIL 进 Dispatcher<br/>• 拿回 GIL 包装返回值"]
    subgraph ABI["ABI 与扩展的兼容契约（第九至十一章）"]
        direction TB
        C9["<b>TORCH_LIBRARY 还是 pybind11（第九章）</b><br/>• vLLM 只注册、不定义 Python 函数<br/>• 为什么 vLLM 选 TORCH_LIBRARY<br/>• libtorch stable ABI 的现状"]
        C10["<b>ABI（第十章）</b><br/>• name mangling<br/>• _GLIBCXX_USE_CXX11_ABI 与 GLIBCXX_3.4.x<br/>• manylinux<br/>• CPython 的 cp312 与 abi3"]
        C11["<b>扩展与 PyTorch 之间的 ABI 契约（第十一章）</b><br/>• cpp_extension 自动加的选项<br/>• 编译器检查与 CUDA 检查<br/>• 契约清单"]
        C9 -- ".so 能被加载的前提" --> C10
        C10 -- "PyTorch 对扩展检查了什么" --> C11
    end
    C12["<b>mini-c10：一次 ABI 事故（第十二章）</b><br/>• minic10_python.cpp<br/>• 编译与运行<br/>• 复现一次 ABI 不匹配"]
    C13["<b>工程实践建议与常见错误（第十三章）</b><br/>• 引用计数与 GIL<br/>• pybind11、C API 与 TORCH_LIBRARY<br/>• ABI<br/>• 生命周期交叉"]
    C4 -- "Tensor 走的是另一条路" --> C5
    C7 -- "机制备齐，回答核心问题" --> C8
    C8 -- "自定义算子该用哪种方式暴露" --> C9
    C11 -- "用自己的代码复现一次" --> C12
    C12 -- "归纳成写代码时的规则" --> C13
    classDef base fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef bind fill:#fde7c8,stroke:#c98a00,color:#222
    classDef core fill:#fdecea,stroke:#c62828,color:#222
    classDef abi fill:#f3e5f5,stroke:#8e24aa,color:#222
    classDef src fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef tips fill:#f4f4f4,stroke:#888,color:#222
    class C2,C3,C4 base
    class C5,C6,C7 bind
    class C8 core
    class C9,C10,C11 abi
    class C12 src
    class C13 tips
```

**说明**：

- **Python C API 基础**：每个 Python 对象开头都是 `PyObject_HEAD`；引用分 owned 和 borrowed 两种，谁负责减计数各不相同；GIL 是持有 `PyObject` 的许可证（[第二章](#二python-c-api-基础pyobject引用计数gilpyobject_call)）。
- **pybind11 的工作方式**：用模板为每种参数类型生成 `type_caster`，把函数、类绑定和异常翻译变成 C++ 代码（[第三章](#三pybind11-的工作方式模板生成胶水代码)）。
- **GIL 的释放与获取**：`gil_scoped_release` / `gil_scoped_acquire` 是两个 RAII 守卫；释放之后不能碰任何 `PyObject`，用错会死锁（[第四章](#四gil-的释放与获取gil_scoped_release--gil_scoped_acquire)）。
- **PyTorch 如何绑定 Tensor**：`torch.Tensor` 的方法直接用 C API 写，`THPVariable_Wrap` / `Unpack` 负责两个方向的转换；c10 本身不链接 Python（[第五章](#五pytorch-如何绑定-tensorthpvariable-直接用-c-api为什么)）。
- **双向持有**：Python 对象强引用 C++ 的 `TensorImpl`，`TensorImpl` 的 `pyobj_slot` 记着它的 Python 包装对象，两个计数联动，循环引用靠 `tp_traverse` 让 GC 看见（[第六章](#六python-对象与-c-对象的双向持有pyobj_slotkhaspyobject-与循环引用)）。
- **`pybind.h` 里的 caster**：`at::Tensor` 转发给 `THPVariable_Wrap` / `Unpack`，值类型直接读取，视图类型的 caster 要自带存储（[第七章](#七回到源码torchcsrcutilspybindh-里的-caster)）。
- **一次 `torch.ops` 调用的完整路径**：数清几次类型转换、几次引用计数变化，以及每一步 GIL 的状态，回答本文的核心问题（[第八章](#八回答核心问题一次-torchopsmyopsopt-的完整路径)）。
- **`TORCH_LIBRARY` 还是 pybind11**：vLLM 只向算子表注册、不定义 Python 函数，以及 libtorch stable ABI 的现状（[第九章](#九torch_library-还是-pybind11vllm-的选择以及-libtorch-stable-abi-的现状)）。
- **ABI**：扩展 `.so` 要在 CPython、C++ 标准库、PyTorch 三层二进制接口上都对得上，`import` 时的 undefined symbol 大多出在这里（[第十章](#十abiname-mangling_glibcxx_use_cxx11_abiglibcxx_34x-与-manylinux)）。
- **扩展与 PyTorch 之间的 ABI 契约**：`torch.utils.cpp_extension` 自动加了哪些编译选项、检查了编译器和 CUDA 的哪些版本，没检查什么（[第十一章](#十一扩展与-pytorch-之间的-abi-契约torchutilscpp_extension-检查了什么)）。
- **mini-c10**：给 mini-c10 写一个 Python 扩展模块；再用三个小文件复现「编译全部通过、加载时 undefined symbol」的 ABI 事故，用 `c++filt` 定位（[第十二章](#十二mini-c10pythonminic10_pythoncpp-与一次-abi-事故复现)）。
- **工程实践建议与常见错误**：引用计数、GIL、绑定方式的选择、ABI 和生命周期交叉几类规则（[第十三章](#十三工程实践建议与常见错误)）。

一次 `torch.ops.myops.op(t)` 调用从 Python 进入 C++ 再返回，要依次穿过下面这条链；链能跑起来的前提，是装着胶水和 kernel 的那个 `.so` 在 `import` 时通过了三层 ABI 的匹配。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440, "rankSpacing": 34}}}%%
%% 图：一次 Python 调用穿过 Python / C++ 边界的全链，与扩展 .so 加载时要匹配的三层 ABI
flowchart TB
    OBJ["<b>Python 对象 torch.Tensor（第二章、第五章）</b><br/>内存里是 THPVariable：PyObject_HEAD + at::Tensor cdata"]
    IN["<b>胶水入口：参数转换（第三章、第七章）</b><br/>• pybind11 的 type_caster 或 C API 的 PythonArgParser<br/>• PyObject* → at::Tensor，全程持有 GIL"]
    REL["<b>gil_scoped_release（第四章）</b><br/>进 kernel 前释放 GIL，作用域结束时重新获取"]
    K["<b>Dispatcher → C++ kernel（第八章、第九章）</b><br/>只见 at::Tensor / IValue，不碰任何 PyObject"]
    OUT["<b>胶水出口：包装返回值、翻译异常（第三章、第五章）</b><br/>• THPVariable_Wrap：at::Tensor → PyObject*<br/>• C++ 异常 → 设置 Python 异常并返回空指针"]
    RET["<b>回到 Python</b><br/>得到新的 torch.Tensor，或看到一个 Python 异常"]
    TI["<b>TensorImpl（第六章）</b><br/>• C++ 堆上的张量本体，有自己的引用计数<br/>• pyobj_slot 记着它的 Python 包装对象"]
    OBJ -- "调用进入扩展，此时已持有 GIL" --> IN
    IN --> REL
    REL --> K
    K -- "返回 at::Tensor，或 throw" --> OUT
    OUT --> RET
    OBJ <-. "双向持有：cdata 强引用 ↔ pyobj_slot" .-> TI
    TI -. "kernel 操作的是这一侧" .-> K
    subgraph ABI["前提：import 这个 .so 时要同时匹配的三层 ABI，任何一层不匹配都加载失败（第十章到第十二章）"]
        direction LR
        A1["<b>CPython ABI</b><br/>cp312 / abi3"]
        A2["<b>C++ 标准库 ABI</b><br/>• _GLIBCXX_USE_CXX11_ABI<br/>• GLIBCXX_3.4.x"]
        A3["<b>PyTorch C++ ABI</b><br/>• torch 版本<br/>• 编译器<br/>• CUDA"]
        A1 ~~~ A2 ~~~ A3
    end
    RET ~~~ ABI
```

- **Python 对象 `torch.Tensor`**：在内存里是一个 `THPVariable` 结构体，开头是所有 Python 对象共有的头部 `PyObject_HEAD`（引用计数 + 类型指针），后面嵌着一个 `at::Tensor` 句柄 `cdata`。由 `THPVariable_Wrap` 在第一次需要把某个 C++ 张量交给 Python 时创建，存在 Python 堆上。
- **`TensorImpl`**：C++ 堆上的张量本体，有独立于 Python 的引用计数。它的 `pyobj_slot` 记着自己对应的 Python 包装对象，和 `cdata` 一起构成双向持有——同一个张量无论从哪一侧拿，得到的都是同一对对象。
- **胶水入口**：解释器调用的 C 函数。pybind11 用模板为每个参数类型生成 `type_caster`，`torch.Tensor` 的方法则是直接用 C API 写的 `THPVariable_xxx` 加 `PythonArgParser`。两条路做的是同一件事：在持有 GIL 的情况下把 `PyObject*` 变成 C++ 值。
- **`gil_scoped_release`**：一个 RAII 守卫，构造时释放 GIL，析构时重新获取。它划出一段不能触碰任何 `PyObject` 的区间，kernel 就在这段区间里运行。
- **Dispatcher 与 kernel**：`libtorch` 里的纯 C++ 代码，不链接 Python。自定义算子用 `TORCH_LIBRARY` 注册到这里，调用时参数以 `IValue` 的形式压栈。
- **胶水出口**：重新持有 GIL 后，`THPVariable_Wrap` 把返回的 `at::Tensor` 包成 `PyObject*`；kernel 抛出的 C++ 异常在这里被接住，翻译成 Python 异常。
- **三层 ABI**：胶水和 kernel 都编译在扩展 `.so` 里。`import` 时动态链接器要在 CPython、C++ 标准库、PyTorch 三方的二进制接口上都对得上符号和类型布局，这条链才有机会执行第一步。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | Python C API 基础 | PyObject 与 `PyObject_HEAD`<br/>owned/borrowed reference<br/>GIL<br/>`PyObject_Call`<br/>PyTypeObject |
| 三 | pybind11 的工作方式 | `PYBIND11_MODULE`<br/>`py::handle/py::object`<br/>`type_caster<T>`<br/>函数与类绑定<br/>异常翻译 |
| 四 | GIL 的释放与获取 | `gil_scoped_release/acquire` 的实现<br/>什么时候必须释放<br/>释放后不能碰什么<br/>死锁模式 |
| 五 | PyTorch 如何绑定 Tensor | 两条绑定路线并存<br/>为什么 Tensor 不用 pybind11<br/>`THPVariable_Wrap/Unpack`<br/>c10 不知道 Python |
| 六 | 双向持有 | `pyobj_slot`、kHasPyObject<br/>计数在 1 和 2 之间变化时联动<br/>循环引用与 `tp_traverse` |
| 七 | 回到源码：`pybind.h` 里的 caster | `at::Tensor`、`at::Device/ScalarType`、IntArrayRef、DispatchKey 四个 caster |
| 八 | 回答核心问题 | 一次 `torch.ops.myops.op(t)` 的完整路径：几次类型转换、几次引用计数变化、GIL 状态 |
| 九 | `TORCH_LIBRARY` 还是 pybind11 | vLLM 的选择；libtorch stable ABI 的现状 |
| 十 | ABI | name mangling、`_GLIBCXX_USE_CXX11_ABI`、`GLIBCXX_3.4.x`、manylinux、CPython ABI、MSVC |
| 十一 | 扩展与 PyTorch 之间的 ABI 契约 | `torch.utils.cpp_extension` 自动加的选项、编译器检查、CUDA 检查、契约清单 |
| 十二 | mini-c10 | `python/minic10_python.cpp`<br/>编译与运行<br/>复现一次 ABI 不匹配 |
| 十三 | 工程实践建议与常见错误 |  |
| 十四 | 本文小结 |  |
| 十五 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、Python C API 基础：`PyObject`、引用计数、GIL、`PyObject_Call`

pybind11 是建在 Python C API 之上的一层 C++ 模板。PyTorch 的 Python 绑定两层都用，而且在最关键的 `Tensor` 上用的是底层那层。

### 1. `PyObject` 与 `PyObject_HEAD`：C 语言的"继承"

CPython 里每个 Python 对象在内存里都以同一个头部开始：引用计数 `ob_refcnt` 和类型指针 `ob_type`。`PyObject_HEAD` 宏展开成这两个字段。任何"派生"对象就是在这个头部后面追加自己的字段：

```cpp title="THPVariable：头部后追加自己的字段"
struct THPVariable {
  PyObject_HEAD          // Py_ssize_t ob_refcnt; PyTypeObject* ob_type;
  at::Tensor cdata;      // 自己的字段
  PyObject* backward_hooks = nullptr;
  PyObject* post_accumulate_grad_hooks = nullptr;
};
```

因为头部布局一致，一个 `THPVariable*` 可以 `reinterpret_cast` 成 `PyObject*` 交给解释器，解释器只看头部；反过来，拿到一个 `PyObject*`、确认它的 `ob_type` 是 `torch.Tensor` 之后，就可以 cast 回 `THPVariable*` 去读 `cdata`。这就是 `THPVariable_Unpack` 的全部内容：

```cpp title="THPVariable_Unpack：reinterpret_cast 后读 cdata"
inline const at::Tensor& THPVariable_Unpack(THPVariable* var) {
  return var->cdata;
}
inline const at::Tensor& THPVariable_Unpack(PyObject* obj) {
  return THPVariable_Unpack(reinterpret_cast<THPVariable*>(obj));
}
```

这是 C 风格的"结构体前缀继承"，没有 vtable、没有 RTTI，完全靠约定。布局公开、C 代码直接解引用，也是 CPython 扩展在解释器升级时容易失效的原因之一（第十章的 `abi3` 就是为解决这个问题）。

> [!NOTE] 与 Java 对照：jobject 是不透明句柄，PyObject* 是真实地址
> JNI 交给 native 代码的 `jobject` 是一个间接句柄：看不到 Java 对象的内存布局，读写字段只能经 `JNIEnv` 的函数（`GetIntField` 等），所以 GC 可以移动对象、JVM 可以改布局而不影响已编译的 JNI 库。`PyObject*` 则是对象的真实地址，头文件公开了结构体定义，扩展直接读 `ob_type`、把它 cast 成自己的结构体——快，代价是对象不能移动，布局一变扩展就要重编。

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

两个指针的值相同，差别只在类型：解释器按 `PyObject` 只认前两个字段，PyTorch 按 `THPVariable` 才看得到后面的 `cdata`。图里有两个互不相干的计数——头部的 `ob_refcnt` 和 `TensorImpl` 里的 C++ 计数，第六章讲它们怎么联动。

`cdata` 是一个 `at::Tensor`，[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)讲过它是一个 8 字节的句柄（`intrusive_ptr<TensorImpl>`）。所以一个 `torch.Tensor` Python 对象对 `TensorImpl` 贡献**一个**强引用。`cdata` 什么时候构造、什么时候析构，是第五章的内容。

### 2. 引用计数：owned/new reference 与 borrowed reference

Python 的内存管理是引用计数（外加一个处理环的 GC）。C API 的每个返回 `PyObject*` 的函数都在文档里标了返回的是哪一种引用：

- **new reference（owned）**：调用方拿到了一个计数，用完必须 `Py_DECREF`。`PyLong_FromLong`、`PyTuple_New`、`PyObject_GetAttrString`、`PyObject_Call` 都是。
- **borrowed reference**：调用方没拿到计数，不能 `Py_DECREF`，而且只有在"出借方"还活着的时候才能用。`PyTuple_GetItem`、`PyList_GET_ITEM`、`PyDict_GetItem` 都是。

还有第三种约定——**stealing**：某些函数接收一个 `PyObject*` 并把调用方的计数"偷"走。`PyList_SET_ITEM`、`PyTuple_SET_ITEM` 是。`python_variable.h` 里的 `THPVariable_WrapList` 把两种约定拼在一起：

```cpp title="THPVariable_WrapList：new reference 交给 PyList_SET_ITEM 偷走"
inline PyObject* THPVariable_WrapList(
    const torch::autograd::variable_list& inputs) {
  PyObject* pyinput = PyList_New(static_cast<Py_ssize_t>(inputs.size()));
  for (const auto i : c10::irange(inputs.size())) {
    PyList_SET_ITEM(pyinput, i, THPVariable_Wrap(inputs[i]));
  }
  return pyinput;
}
```

`THPVariable_Wrap` 返回 new reference，`PyList_SET_ITEM` 把它偷走存进列表，两边计数正好抵平，中间没有任何 `Py_INCREF/DECREF`。反过来 `THPVariable_UnpackList` 用 `PyList_GET_ITEM` 拿 borrowed reference，因为它只是读一下再拷贝出 `at::Tensor`（`emplace_back(THPVariable_Unpack(item))` 会拷贝句柄，C++ 计数 +1，Python 计数不变）。

三种约定的差别只有一个：这次调用之后，那一个计数算在谁头上。

| 约定 | 出现的位置 | 计数归谁 | 调用方该做什么 | 上文的例子 | 记错的后果 |
|---|---|---|---|---|---|
| new reference | 返回值 | 调用方 | 用完 `Py_DECREF`，或转交出去（返回给上层、交给会 steal 的函数） | `PyList_New`<br/>`THPVariable_Wrap`<br/>`PyObject_Call` | 忘了 `Py_DECREF`：泄漏 |
| borrowed reference | 返回值 | 出借方（容器或上层调用者） | 不 `Py_DECREF`；只在出借方存活期间使用；要留住就先 `Py_INCREF` | `PyTuple_GetItem`<br/>`PyList_GET_ITEM` | 多 `Py_DECREF` 一次，或出借方释放后还在用：use-after-free |
| stealing | 参数 | 被调函数接管 | 传进去之后不再 `Py_DECREF` | `PyList_SET_ITEM`<br/>`PyTuple_SET_ITEM` | 传完又 `Py_DECREF`：重复释放 |

Table: C API 的三种引用约定

`THPVariable_WrapList` 的每次循环是第一行接第三行：`THPVariable_Wrap` 产生的计数直接转交给列表。`THPVariable_UnpackList` 是第二行：列表活着，元素就能借用。

`torch/csrc/jit/python/pybind_utils.cpp` 里 `_maybe_handle_torch_function` 有一段注释直接点出了两种引用的性能差别：

```cpp title="pybind_utils.cpp 的注释：py::object 索引多一对 INCREF/DECREF"
    // Because pybind object indexing is implemented generically for
    // all objects, operator[] returns py::object instead of
    // py::handle, so args[i].ptr() would cause a reference count
    // round trip. This has enough overhead that I noticed it while
    // profiling and came here to fix it. In contrast,
    // PyTuple_GetItem returns a borrowed reference, so no counting
    // overhead.
    // ...
    auto* const args_i_ptr = PyTuple_GetItem(args_ptr, i);
```

在算子调用这种每秒几十万次的路径上，一对多余的 `Py_INCREF/Py_DECREF` 是能在 profile 里看出来的。

裸 `PyObject*` 加手工 `Py_DECREF` 和裸 `new/delete` 一样容易漏。PyTorch 在 C API 层的 RAII 包装是 `torch/csrc/utils/object_ptr.h` 的 `THPPointer<T>`（别名 `THPObjectPtr`）：

```cpp title="THPPointer：PyObject* 的 RAII 包装"
template <class T>
class TORCH_PYTHON_API THPPointer {
 public:
  THPPointer() : ptr(nullptr) {}
  explicit THPPointer(T* ptr) noexcept : ptr(ptr) {}
  THPPointer(THPPointer&& p) noexcept : ptr(std::exchange(p.ptr, nullptr)) {}
  THPPointer(const THPPointer& p) = delete;
  THPPointer& operator=(const THPPointer&) = delete;

  ~THPPointer() {
    free();          // 对 PyObject 的特化就是 Py_XDECREF(ptr)
  }
  // ...
  T* release() {
    T* tmp = ptr;
    ptr = nullptr;
    return tmp;
  }
  // ...
};
```

它和 `std::unique_ptr` 的形状一模一样：只能移动、析构时释放、`release()` 交出所有权。`python_variable.cpp` 里 `THPVariable_get_names` 的 `THPObjectPtr tuple(PyTuple_New(size)); ... return tuple.release();` 就是"函数内用 RAII 保证异常安全（中途 `throw python_error()` 时自动 `Py_DECREF`），出口处把 new reference 交还给 C API 调用方"的标准写法——和[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)里 `intrusive_ptr::release()` 的纪律完全一致。

> [!NOTE] 与 Java 对照：JNI 的 local / global 引用不等于 borrowed / owned
> 两边都分"短期拿来用"和"长期持有"两类，但 JNI 的 local reference 是 JVM 登记在册的引用：在 native 方法返回前它一直保证对象存活，返回时由 JVM 统一释放；要跨调用保存则显式 `NewGlobalRef` / `DeleteGlobalRef`。Python 的 borrowed reference 只是一个没有加过计数的裸指针，**不保证对象存活**——持有者一旦放手，指针立刻悬垂；new reference 也没有"函数返回时自动释放"这回事，每一个都要有人 `Py_DECREF`。JNI 这边的代价是 local reference 占用线程的引用表，循环里大量创建时要 `DeleteLocalRef` 或用 `PushLocalFrame` / `PopLocalFrame` 分批释放。

### 3. GIL：解释器的全局锁，也是"持有 PyObject 的许可证"

CPython 的 GIL（Global Interpreter Lock）保证同一时刻只有一个线程在执行字节码、操作 Python 对象。对 C++ 扩展来说它意味着两条规则：

1. **任何触碰 `PyObject` 的操作（包括 `Py_INCREF`）都必须在持有 GIL 时进行。**
2. 一个从 Python 进入 C++ 的调用，在进入时**已经持有** GIL；如果 C++ 代码要长时间计算或阻塞，应当主动释放，让其他 Python 线程运行，做完再拿回来。

C API 的原语是 `PyEval_SaveThread()`（释放，返回当前线程状态）和 `PyEval_RestoreThread(tstate)`（重新获取）。Python 自己的 `Py_BEGIN_ALLOW_THREADS / Py_END_ALLOW_THREADS` 宏就是这两个调用。对于一个"不知道自己有没有 GIL"的 C++ 线程（比如 autograd 引擎的工作线程）要回调 Python，用 `PyGILState_Ensure()/PyGILState_Release()`。第四章会看到 pybind11 为这两个方向各提供一个 RAII 守卫。

`gil_scoped_release` 之后**不能析构任何 `py::object`**，因为析构会 `Py_DECREF`。这条规则和 PyTorch 的一个设计直接相关——`TensorImpl` 析构时可能要 `Py_DECREF` 它的 Python 包装对象，而析构可能发生在任何线程、任何 GIL 状态下。第五章会看到 PyTorch 怎么处理。

> [!NOTE] 与 Java 对照：JVM 没有 GIL，native 代码默认不挡别的线程
> Java 线程进入 native 方法后，其他 Java 线程照常运行，垃圾回收一般也不必等它返回——所以 JNI 里没有"进计算前先放锁"这个动作。Python 正相反：从解释器进来的调用默认持有 GIL，C++ 不主动释放，整个进程里的其他 Python 线程就都停着。JNI 里性质相近的约束是 `GetPrimitiveArrayCritical`：从它返回到对应的 `Release` 之间不能调用其他 JNI 函数、不能阻塞，因为这段时间 JVM 可能为此推迟垃圾回收。两条规则方向相反（一个是"拿着的时候要快"，一个是"放掉以后别碰"），共同点是都划出一段禁止某类操作的区间。

### 4. `PyObject_Call`：从 C++ 调回 Python

C++ 调用 Python 可调用对象的原语是 `PyObject_Call(callable, args_tuple, kwargs_dict)`，返回 new reference，失败返回 `nullptr` 并设置 Python 的错误状态（`PyErr_Occurred()` 为真）。PyTorch 大量使用这条反向路径：`__torch_function__`/`__torch_dispatch__`、Python 端注册的 autograd hook、`torch.library` 里用 Python 写的 kernel 都要从 C++ 调回 Python。

C API 的错误约定和 C++ 异常是两套机制：C API 用"返回 `nullptr`/`-1` + 全局错误指示器"，C++ 用 `throw`。PyTorch 用 `python_error` 这个异常类型把前者转成后者（`torch/csrc/Exceptions.h`）：

```cpp title="python_error：把 C API 错误指示器转成 C++ 异常"
// Throwing this exception means that the python error flags have been already
// set and control should be immediately returned to the interpreter.
struct python_error : public std::exception {
  // ...
  python_error(const python_error& other)
      : type(other.type), value(other.value), traceback(other.traceback),
        message(other.message) {
    pybind11::gil_scoped_acquire gil;
    Py_XINCREF(type);
    Py_XINCREF(value);
    Py_XINCREF(traceback);
  }
  // ...
  ~python_error() override {
    if (type || value || traceback) {
      pybind11::gil_scoped_acquire gil;
      Py_XDECREF(type);
      Py_XDECREF(value);
      Py_XDECREF(traceback);
    }
  }
  // ...
};
```

注意拷贝构造和析构里都先 `gil_scoped_acquire`——因为一个 C++ 异常对象可能在栈展开过程中穿过一段"已释放 GIL"的区域，而它持有的三个 `PyObject*` 必须在有 GIL 时才能改计数。这是 2.3 节规则的一个具体后果。

`python_variable.h` 里 `THPVariable_Check` 展示了"C API 返回 -1 → throw python_error"的转换点：

```cpp title="THPVariable_Check：C API 返回 -1 时 throw python_error"
inline bool THPVariable_Check(PyObject* obj) {
  if (!THPVariableClass)
    return false;
  // Fast path
  if (THPVariable_CheckExact(obj)) {
    return true;
  }
  const auto result = PyObject_IsInstance(obj, THPVariableClass);
  if (result == -1)
    throw python_error();
  return result;
}
```

### 5. 类型对象：`PyTypeObject` 与函数表

Python 的一个类，在 C API 层是一个 `PyTypeObject` 结构体，里面是一张函数指针表：怎么分配（`tp_alloc`）、怎么释放（`tp_dealloc`）、怎么被 GC 遍历（`tp_traverse`/`tp_clear`）、有哪些方法（`tp_methods`）、有哪些属性（`tp_getset`）。`torch.Tensor` 的基类 `torch._C.TensorBase` 就是 `python_variable.cpp` 末尾这张表（删节）：

```cpp title="THPVariableType：torch._C.TensorBase 的 PyTypeObject 表"
static PyTypeObject THPVariableType = {
    PyVarObject_HEAD_INIT(&THPVariableMetaType, 0)
    "torch._C.TensorBase", /* tp_name */
    sizeof(THPVariable), /* tp_basicsize */
    0, /* tp_itemsize */
    THPVariable_dealloc, /* tp_dealloc */
    // ...
    &THPVariable_as_mapping, /* tp_as_mapping */
    // ...
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE |
        Py_TPFLAGS_HAVE_GC, /* tp_flags */
    nullptr, /* tp_doc */
    (traverseproc)THPVariable_traverse, /* tp_traverse */
    (inquiry)THPVariable_clear, /* tp_clear */
    // ...
    THPVariable_properties, /* tp_getset */
    // ...
    THPVariable_pynew, /* tp_new */
};
```

`tp_basicsize = sizeof(THPVariable)` 告诉解释器每个实例要分配多大内存——这就是 `at::Tensor cdata` 能"嵌"进去的原因。`Py_TPFLAGS_BASETYPE` 允许 Python 子类化，`Py_TPFLAGS_HAVE_GC` 声明这个类型参与循环 GC（第六章）。

属性表里的每一项是一个 C 函数：

```cpp title="THPVariable_is_cuda：属性表里的一个 C 函数"
static PyObject* THPVariable_is_cuda(THPVariable* self, void* unused) {
  HANDLE_TH_ERRORS
  if (check_has_torch_function((PyObject*)self)) {
    return handle_torch_function_getter(self, "is_cuda");
  }
  auto& self_ = THPVariable_Unpack(self);
  return torch::autograd::utils::wrap(self_.is_cuda());
  END_HANDLE_TH_ERRORS
}

static struct PyGetSetDef THPVariable_properties[] = {
    // ...
    {"shape", (getter)THPVariable_get_shape, nullptr, nullptr, nullptr},
    // ...
    {"device", (getter)THPVariable_device, nullptr, nullptr, nullptr},
    // ...
};
```

这是 C API 绑定一个属性的全部代价：一个 C 函数 + 表里一行。pybind11 的 `def_property_readonly` 最终生成的也是同样的东西，只是由模板代劳。

CPython 允许扩展在 C 里从零定义一个类型，这给了 PyTorch 完全控制 `torch.Tensor` 内存布局和生命周期的能力，也是第五章"为什么不用 pybind11"的前提。

> [!NOTE] 与 Java 对照：native 代码不能定义 Java 类的布局
> Java 的类只能由字节码定义，native 方法只是其中某个方法的实现；JNI 的 `DefineClass` 也只是把一段现成的 class 文件字节交给 JVM 加载。对象里放什么字段、何时回收都由 JVM 决定，native 侧想挂一个 C++ 对象，只能往 `long` 字段里存指针。CPython 则让扩展填一张 `PyTypeObject` 表就得到一个新类型：实例多大、怎么分配、怎么析构、怎么参与垃圾回收，全由扩展自己写。

## 三、pybind11 的工作方式：模板生成胶水代码

pybind11 是一个 header-only 的 C++ 库，它做的事情是：**用模板在编译期为每个被绑定的函数生成一段 C API 胶水代码**——解析 `args` 元组、把每个 `PyObject*` 转成对应的 C++ 类型、调用函数、把返回值转回 `PyObject*`、把 C++ 异常翻译成 Python 异常。[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)讲过模板是"按类型生成代码"，pybind11 是这一能力最重的应用之一。

PyTorch v2.10.0 源码树把 pybind11 作为 `third_party/pybind11` 子模块（钉在 pybind11 3.0.1）；`torch/csrc/utils/pybind.h` 里有 `#define IS_PYBIND_2_13_PLUS PYBIND11_VERSION_HEX >= 0x020D0000`，说明代码需要兼容 pybind11 2.13 之前和之后的版本。本文引用的 pybind11 头文件片段来自 venv 里 `pip install pybind11` 安装的 pybind11 3.0.1（与 PyTorch 钉的版本一致），涉及的接口（`gil_scoped_release`、`type_caster`、`py::object`）在 2.x 与 3.x 之间语义一致。

### 1. `PYBIND11_MODULE`：`PyInit_xxx` 入口

[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)讲过 `import torch._C` 最终是 `dlopen` 一个 `.so` 再 `dlsym` 一个名字精确为 `PyInit__C` 的 C 符号。`PYBIND11_MODULE(name, m)` 宏就是生成这个入口。它大致展开为：

```cpp title="PYBIND11_MODULE 的展开骨架"
// 示意：pybind11 detail/common.h 中 PYBIND11_MODULE 的骨架（省略了错误处理与多阶段初始化细节）
extern "C" PyObject* PyInit__minic10();          // extern "C"：名字不能被 mangle
static void pybind11_init__minic10(pybind11::module_&);
extern "C" PyObject* PyInit__minic10() {
  // ... 创建 module 对象，设置 PyModuleDef ...
  // ... 在合适的时机调用 pybind11_init__minic10(m) ...
}
void pybind11_init__minic10(pybind11::module_& m)   // 宏后面跟的 { ... } 就是这个函数的函数体
```

（pybind11 3.x 改用了 CPython 的多阶段初始化，`PyInit_` 返回 `PyModuleDef_Init(&def)`，真正的 `pybind11_init_` 在 `Py_mod_exec` 槽里被调用；2.x 是单阶段的。对读者来说只需记住：`PYBIND11_MODULE` 后面那对花括号里的代码，在 `import` 时运行一次。）

对照 vLLM 的 `csrc/core/registration.h`：

```cpp title="vLLM REGISTER_EXTENSION：手写的 PyInit_ 入口"
// REGISTER_EXTENSION allows the shared library to be loaded and initialized
// via python's import statement.
#define REGISTER_EXTENSION(NAME)                                               \
  PyMODINIT_FUNC CONCAT(PyInit_, NAME)() {                                     \
    static struct PyModuleDef module = {PyModuleDef_HEAD_INIT,                 \
                                        STRINGIFY(NAME), nullptr, 0, nullptr}; \
    return PyModule_Create(&module);                                           \
  }
```

它用 C API 创建了一个**空模块**——没有任何函数、任何类。vLLM 的算子并不通过这个模块暴露，而是靠 `.so` 加载时的静态初始化（[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)）把自己注册进 `torch.ops._C`。`REGISTER_EXTENSION` 存在的唯一目的是让 `import vllm._C` 这条 Python 语句合法。第九章会展开这个选择。

### 2. `py::handle` 与 `py::object`：borrowed 与 owned 的 C++ 化

pybind11 把 2.2 节的两种引用做成了两个类型：

- `py::handle`：包一个 `PyObject*`，**不管**引用计数——对应 borrowed reference。
- `py::object`：继承 `handle`，构造时（拷贝）`Py_INCREF`、析构时 `Py_DECREF`——对应 owned reference，RAII 管理。

`pybind11/pytypes.h` 里 `object` 的核心就是四个特殊成员函数：

```cpp title="py::object 的四个特殊成员函数"
class object : public handle {
public:
    object() = default;
    /// Copy constructor; always increases the reference count
    object(const object &o) : handle(o) { inc_ref(); }
    /// Move constructor; steals the object from ``other`` and preserves its reference count
    object(object &&other) noexcept : handle(other) { other.m_ptr = nullptr; }
    /// Destructor; automatically calls `handle::dec_ref()`
    ~object() { dec_ref(); }

    handle release() {
        PyObject *tmp = m_ptr;
        m_ptr = nullptr;
        return handle(tmp);
    }
    // ...
};
```

这和[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)的 `intrusive_ptr`、2.2 节的 `THPPointer` 是同一个模式。从裸 `PyObject*` 构造 `py::object` 时必须说明拿到的是哪种引用：

```cpp title="reinterpret_borrow 与 reinterpret_steal"
py::object a = py::reinterpret_borrow<py::object>(p);   // p 是 borrowed：我要 +1
py::object b = py::reinterpret_steal<py::object>(p);    // p 是 new reference：我接管，不 +1
```

`python_variable.cpp` 里 `THPVariableMetaType_init` 就是这样把 C API 的返回值接进 pybind11 世界的：

```cpp title="THPVariableMetaType_init：把 C API 返回值接进 pybind11"
  py::tuple mro =
      py::reinterpret_borrow<py::tuple>(((PyTypeObject*)cls)->tp_mro);   // tp_mro 字段：borrowed
  // ...
  py::object torch_dispatch_impl = py::reinterpret_steal<py::object>(
      PyObject_GetAttrString(cls, "__torch_dispatch__"));                // GetAttr：new reference
```

选错会导致两种后果：把 new reference 当 borrowed → 泄漏；把 borrowed 当 new → 多 `DECREF` 一次，use-after-free 或段错误。这是写 Python 绑定时最常见的 bug 类型，和 JNI 里忘记 `DeleteGlobalRef`（泄漏）或者把 local ref 存到静态变量里（悬垂）是同一类错误。

`py::tuple`、`py::dict`、`py::list`、`py::str`、`py::args`（就是 `tuple`）、`py::kwargs`（就是 `dict`）都是 `py::object` 的子类，只是多了类型检查和对应的方法。

### 3. `type_caster<T>`：每种类型一份转换代码

pybind11 的核心抽象是 `pybind11::detail::type_caster<T>`：一个模板类，对每个 C++ 类型 `T` 提供两个方向的转换：

- `bool load(handle src, bool convert)`：Python → C++，成功把结果放进成员 `value` 并返回 `true`；返回 `false` 表示"这个 Python 对象不是 `T`"，让 pybind11 去试下一个重载。
- `static handle cast(const T& src, return_value_policy, handle parent)`：C++ → Python，返回一个 **new reference**。

`pybind11/cast.h` 里 `PYBIND11_TYPE_CASTER` 宏给出了一个 caster 的样板：

```cpp title="PYBIND11_TYPE_CASTER 宏：type_caster 的样板"
#define PYBIND11_TYPE_CASTER(type, py_name)                                                       \
protected:                                                                                        \
    type value;                                                                                   \
                                                                                                  \
public:                                                                                           \
    static constexpr auto name = py_name;                                                         \
    /* ... 指针版 cast、到 type& / type&& 的转换运算符 ... */                                        \
    operator type &() { return value; }                                                           \
    operator type &&() && { return std::move(value); }                                            \
    template <typename T_>                                                                        \
    using cast_op_type = ::pybind11::detail::movable_cast_op_type<T_>
```

`value` 就是转换出来的 C++ 对象，`operator type&()` 让 pybind11 能把 caster 当作参数直接传给被绑定的函数。`name` 是出错时打印的类型名（`_("torch.Tensor")` 之类）。

内建类型的 caster 是偏特化。整数/浮点走 `type_caster<T, enable_if_t<std::is_arithmetic<T>::value ...>>`，它的 `load` 用 `PyLong_AsLong`/`PyFloat_AsDouble`，并用 `convert` 参数控制"是否允许 `1` 转成 `double`"。当一个名字有多个重载时，pybind11 解析一次调用会跑**两轮**：第一轮对所有重载用 `convert=false`（精确匹配），全部失败再来一轮 `convert=true`（允许隐式转换）。这就是为什么绑定了 `f(int)` 和 `f(double)` 两个重载时，`f(1)` 会精确命中 `int` 版本而不是"注册顺序里第一个能转的"。只有一个重载时直接用 `convert=true`。

用户类型（`py::class_<T>` 绑定的）走 `type_caster_base<T>`：`load` 检查 Python 对象是不是这个 `class_` 创建的实例，然后从实例里取出 C++ 对象的指针；`cast` 分配一个新的 Python 实例，把 C++ 对象（拷贝、移动，或按 `return_value_policy` 只存指针）放进去。

PyTorch 在 `torch/csrc/utils/pybind.h` 里为 `at::Tensor`、`at::Device`、`at::ScalarType`、`at::IntArrayRef` 等全特化了 `type_caster`，因为这些类型的 Python 侧对象**不是** pybind11 创建的，而是 C API 定义的（第七章）。

模板在这里的作用是：`m.def("add", &dispatch_add)` 一行，编译器从 `dispatch_add` 的签名 `Tensor(const Tensor&, const Tensor&)` 推导出参数类型包，为每个参数实例化一个 `type_caster<Tensor>`，为返回值实例化 `type_caster<Tensor>::cast`，再生成一个 C API 签名的 `PyObject* (*)(PyObject* self, PyObject* args, PyObject* kwargs)` 函数把它们串起来。[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)说过"模板错误信息长得离谱"——pybind11 的编译错误正是典型：一个缺少 caster 的类型会得到几百行 `type_caster<Foo>` 实例化失败的输出。

### 4. 函数绑定：`m.def`、默认参数、关键字参数、`py::arg`

```cpp title="m.def 绑定 empty：默认参数与 py::arg"
m.def("empty", &minic10::empty,
      py::arg("sizes"), py::arg("dtype") = ScalarType::Float,
      py::arg("key") = DispatchKey::CPU,
      "Allocate an uninitialized tensor");
```

`py::arg("dtype") = ScalarType::Float` 做了两件事：给参数起名（Python 端可以 `empty(sizes=[2,3], dtype=...)` 用关键字传），以及提供默认值——默认值在**绑定时**就被转成 Python 对象存起来，所以它必须是一个已有 caster 的类型（这里 `ScalarType` 已经用 `py::enum_` 绑定过）。C++ 函数签名里的默认参数 pybind11 看不到（默认参数不是函数类型的一部分），所以必须用 `py::arg` 重新声明一遍。

`py::args`/`py::kwargs` 让一个绑定接收任意参数，PyTorch 把 `torch.ops` 的调用入口就绑成这样（`torch/csrc/jit/python/init.cpp`）：

```cpp title="torch.ops 的调用入口：接 py::args 与 py::kwargs"
          auto func = py::cpp_function(
              [sortedOps, symbol, allow_numbers_as_tensors](
                  const py::args& args, const py::kwargs& kwargs) {
                ToIValueAllowNumbersAsTensors g(allow_numbers_as_tensors);
                return _get_operation_for_overload_or_packet(
                    sortedOps, symbol, args, kwargs, false);
              },
              py::name(symbol.toUnqualString()),
              py::doc(docstring.str().c_str()));
```

`py::cpp_function` 是 `m.def` 底下的东西：把一个 C++ 可调用对象包成一个 Python 函数对象。这里参数是 `py::args`（原样的元组）和 `py::kwargs`（原样的字典），因为算子的签名是运行期从 schema 读出来的，编译期不知道，所以类型转换不能交给 pybind11，要自己按 schema 做（第八章）。

重载：对同一个名字多次 `m.def`，pybind11 按注册顺序逐个尝试 caster，全部失败时抛 `TypeError`，错误信息列出所有候选签名。本文 mini-c10 一节有一个真实输出。

把 3.3 节的两轮 `load`、本节的重载尝试和 3.6 节的异常翻译连起来，胶水函数处理一次调用的全部分支如下：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 230}}}%%
%% 图：pybind11 胶水函数处理一次调用的分支
flowchart TB
    PYCALL["Python 调用 mc.add(a, b)，此时持有 GIL"]
    GLUE["<b>cpp_function 生成的胶水函数</b><br/>C API 签名：self、args 元组、kwargs 字典"]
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

四个出口里有三个返回 `nullptr`，都遵守 2.4 节的 C API 约定：先设好错误指示器再返回空指针。图对应的是 pybind11 3.0.1（PyTorch v2.10.0 的 `third_party/pybind11`）`pybind11.h` 里的 `cpp_function::dispatcher`，有四处细节图上放不下：

- 只有一个重载时没有 `convert=false` 那一轮，第一次 `load` 失败就直接走到 `TypeError`。
- 第二轮只重试那些至少有一个参数允许转换的重载；参数全部标了 `.noconvert()` 的重载不会再试。
- 被绑定的是运算符（`__add__` 这类，注册时带 `py::is_operator()`）时，全部不匹配返回的是 `NotImplemented` 而不是 `TypeError`，这样 Python 还能去试右操作数的反向方法。
- C++ 函数一旦抛出异常就走右边两个出口，不会再去试下一个重载；唯一的例外是 `reference_cast_error`，它被当作参数转换失败。

caster 对象是胶水函数的局部变量，从 `load` 活到 C++ 函数返回——第七章几个 caster 把转换结果存在自己成员里，依赖的就是这段生命期。

### 5. 类绑定：`py::class_` 与 holder

```cpp title="py::class_ 绑定 Tensor 的最小写法"
py::class_<Tensor>(m, "Tensor")
    .def(py::init<>())
    .def_property_readonly("shape", &Tensor::sizes)
    .def("numel", &Tensor::numel)
    .def("__repr__", &repr);
```

`py::class_<T>` 创建一个新的 Python 类型对象（2.5 节那种 `PyTypeObject`，只是由 pybind11 动态构造），每个实例内部持有一个 **holder**——默认是 `std::unique_ptr<T>`——指向堆上的 C++ 对象。也就是说 pybind11 绑定的类，Python 实例和 C++ 对象是**两块内存**，Python 实例通过 holder 指向 C++ 对象；对比 `THPVariable`，`at::Tensor` 是直接嵌在 Python 对象内存里的。

holder 可以换成 `std::shared_ptr<T>`，也可以换成自定义智能指针。[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)已经引过 `torch/csrc/utils/pybind.h` 的这一行：

```cpp title="PYBIND11_DECLARE_HOLDER_TYPE：让 intrusive_ptr 做 holder"
PYBIND11_DECLARE_HOLDER_TYPE(T, c10::intrusive_ptr<T>, true)
```

有了它，`py::class_<c10d::ProcessGroup, c10::intrusive_ptr<c10d::ProcessGroup>>` 这样的绑定就能让 Python 实例直接持有一个 `intrusive_ptr`。第三个参数 `true` 表示"这个智能指针总是可以从裸指针安全地重新构造"（intrusive 计数就住在对象里，所以是安全的；`shared_ptr` 就不行），这也是 `c10/util/intrusive_ptr.h` 开头把 `pybind11::class_` 声明为 `friend` 的原因——它要访问私有的裸指针构造函数。

> [!NOTE] 与 Java 对照：holder 与 long nativeHandle
> JNI 项目里常见的手工做法是 Java 对象存一个 `long nativeHandle` 字段指向 C++ 对象，再靠 `close()` 或 `Cleaner` 去释放它。pybind11 的 holder 是同一个结构，只是做进了类型系统：Python 实例里直接放着一个智能指针。差别在释放时机——Python 实例的引用计数归零时立即析构 holder，C++ 对象随之释放（或减一次计数）；Java 的 `Cleaner` 要等垃圾回收发现对象不可达才运行，时机不确定，所以持有显存这类稀缺资源的 Java 封装通常要求显式 `close()`。

### 6. 异常翻译：C++ `throw` 如何变成 Python `raise`

pybind11 生成的胶水函数用 `try/catch` 包住整个调用。默认翻译规则：`std::exception` 派生类按类型映射（`std::invalid_argument → ValueError`、`std::out_of_range → IndexError`、其他 `std::exception → RuntimeError`），`py::error_already_set`（它带着一个已经发生的 Python 异常）不经过翻译：`restore()` 把那个异常放回错误指示器，然后返回 `nullptr`。翻译的方式就是 `PyErr_SetString(PyExc_XXX, e.what())` 再返回 `nullptr`——2.4 节那套 C API 约定。

PyTorch 的异常是 `c10::Error` 及其子类（`c10::IndexError`、`c10::ValueError`、`c10::NotImplementedError`、`c10::OutOfMemoryError`……），默认规则只会把它们全变成 `RuntimeError`。所以 `torch/csrc/Module.cpp` 的 `initModule` 里注册了自己的翻译器：

```cpp title="initModule 里注册 c10::Error 的异常翻译器"
  // Automatically translate errors thrown from pybind11 functions
  py::register_exception_translator([](std::exception_ptr e) {
    try {
      if (e) {
        std::rethrow_exception(e);
      }
    }
    CATCH_TH_ERRORS()
  });
```

`CATCH_TH_ERRORS` 展开为 `torch/csrc/Exceptions.h` 里那一长串 `catch`：

```cpp title="_CATCH_GENERIC_ERROR：把 c10 异常映射到 Python 异常类型"
#define _CATCH_GENERIC_ERROR(ErrorType, PythonErrorType, retstmnt) \
  catch (const c10::ErrorType& e) {                                \
    auto msg = torch::get_cpp_stacktraces_enabled()                \
        ? e.what()                                                 \
        : e.what_without_backtrace();                              \
    PyErr_SetString(PythonErrorType, torch::processErrorMsg(msg)); \
    retstmnt;                                                      \
  }

// Only catch torch-specific exceptions
#define CATCH_CORE_ERRORS(retstmnt)                                           \
  catch (python_error & e) {                                                  \
    e.restore();                                                              \
    retstmnt;                                                                 \
  }                                                                           \
  catch (py::error_already_set & e) {                                         \
    e.restore();                                                              \
    retstmnt;                                                                 \
  }                                                                           \
  _CATCH_GENERIC_ERROR(IndexError, PyExc_IndexError, retstmnt)                \
  _CATCH_GENERIC_ERROR(ValueError, PyExc_ValueError, retstmnt)                \
  _CATCH_GENERIC_ERROR(TypeError, PyExc_TypeError, retstmnt)                  \
  _CATCH_GENERIC_ERROR(                                                       \
      NotImplementedError, PyExc_NotImplementedError, retstmnt)               \
  /* ... LinAlgError、OutOfMemoryError、DistBackendError ... */                \
  _CATCH_GENERIC_ERROR(Error, PyExc_RuntimeError, retstmnt)                   \
  catch (torch::PyTorchError & e) {                                           \
    auto msg = torch::processErrorMsg(e.what());                              \
    PyErr_SetString(e.python_type(), msg);                                    \
    retstmnt;                                                                 \
  }
```

`catch` 子句的顺序很重要：C++ 按顺序匹配第一个能接住的 `catch`，所以子类（`c10::IndexError`）必须排在基类（`c10::Error`）前面，否则全部被基类接走变成 `RuntimeError`。`python_error` 和 `py::error_already_set` 的处理是 `e.restore()`——把异常对象里暂存的 Python 错误三元组放回解释器的错误指示器。

同一套 `catch` 也被 C API 风格的函数用，就是开头看到的 `HANDLE_TH_ERRORS` / `END_HANDLE_TH_ERRORS`：

```cpp title="HANDLE_TH_ERRORS 与 END_HANDLE_TH_ERRORS 的展开"
#define HANDLE_TH_ERRORS                              \
  try {                                               \
    torch::PyWarningHandler __enforce_warning_buffer; \
    try {
// ...
#define END_HANDLE_TH_ERRORS_RET(retval)                            \
  }                                                                 \
  catch (...) {                                                     \
    __enforce_warning_buffer.set_in_exception();                    \
    throw;                                                          \
  }                                                                 \
  }                                                                 \
  catch (const std::exception&) {                                   \
    torch::translate_exception_to_python(std::current_exception()); \
    return retval;                                                  \
  }

#define END_HANDLE_TH_ERRORS END_HANDLE_TH_ERRORS_RET(nullptr)
```

双层 `try`：内层负责在异常路径上标记 warning 缓冲区（C++ 层 `TORCH_WARN` 出来的警告要在返回 Python 前统一变成 Python `warnings`），外层把任何 `std::exception` 翻译成 Python 异常并 `return nullptr`。所以每个 C API 风格的 `THPVariable_xxx` 函数第一行和最后一行都是这对宏——[《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)说的"宏用来生成重复代码"在这里非常直观。

> [!NOTE] 与 Java 对照：异常在两个方向上都要有人接
> JNI 和 Python C API 在最底层是同一个模型：native 函数不能让 C++ 异常飞出去（调用它的 JVM 或解释器不会替你 `catch`，结果是未定义行为，通常直接崩溃），只能"登记一个待抛出的异常，然后正常返回"——JNI 是 `env->ThrowNew(cls, msg)`，C API 是 `PyErr_SetString` 加 `return nullptr`。反方向也一样：调回托管代码后要自己检查有没有异常挂起，JNI 用 `ExceptionCheck`，C API 看返回值是不是空指针。不同的是 JNI 这两步都靠手写，而 pybind11 的翻译器和 `HANDLE_TH_ERRORS` 把 C++ → Python 自动化了，`error_already_set` / `python_error` 把 Python → C++ 也变成了普通的 C++ 异常。

## 四、GIL 的释放与获取：`gil_scoped_release` / `gil_scoped_acquire`

### 1. 两个守卫的实现

pybind11 为 2.3 节的两个方向各提供一个 RAII 守卫。先看释放方向，`pybind11/gil.h`（pybind11 3.0.1）：

```cpp title="gil_scoped_release 的实现（节选）"
class gil_scoped_release {
public:
    // PRECONDITION: The GIL must be held when this constructor is called.
    explicit gil_scoped_release(bool disassoc = false) : disassoc(disassoc) {
        assert(PyGILState_Check());
        // ...
        tstate = PyEval_SaveThread();
        // ...
    }
    gil_scoped_release(const gil_scoped_release &) = delete;
    gil_scoped_release &operator=(const gil_scoped_release &) = delete;
    // ...
    ~gil_scoped_release() {
        if (!tstate) {
            return;
        }
        if (active) {
            PyEval_RestoreThread(tstate);
        }
        // ...
    }
private:
    PyThreadState *tstate;
    bool disassoc;
    bool active = true;
};
```

构造 = `PyEval_SaveThread()`（释放 GIL，记住线程状态），析构 = `PyEval_RestoreThread()`（拿回 GIL）。删除拷贝。这和[《并发、内存模型、TLS 与守卫》](/cpp-concurrency-memory-model-tls-and-guards.html)里的 `NoGradGuard`、`DeviceGuard` 是同一个"守卫"模式：管理的不是资源，是一段"上下文"，靠析构保证配对，异常路径也不会漏。

`gil_scoped_acquire` 相反：构造时如果当前线程没有 GIL 就获取（必要时为这个线程创建 `PyThreadState`），析构时释放。默认实现不调用 `PyGILState_Ensure`，而是自己管理线程状态：用 `PyThreadState_New` 建状态，用 `PyEval_AcquireThread` 拿 GIL；只有定义了 `PYBIND11_SIMPLE_GIL_MANAGEMENT` 才换成对 `PyGILState_Ensure` / `PyGILState_Release` 的直接封装。它是可重入的——已经持有 GIL 的线程再构造一个 `gil_scoped_acquire` 只是计数 +1，所以 2.4 节 `python_error` 的析构里可以无条件写 `gil_scoped_acquire`。

### 2. 什么时候必须释放

从 Python 进来的调用默认持有 GIL。如果 C++ 代码要做以下任何一件事，就应当释放：

1. **耗时计算**：一个 matmul 可能跑几十毫秒，期间持有 GIL 意味着 DataLoader 的工作线程、监控线程全部停摆。开头的 `dispatch_contiguous` 就是典型：

```cpp title="dispatch_contiguous：进 ATen 前放掉 GIL"
static Tensor dispatch_contiguous(const Tensor & self, at::MemoryFormat memory_format) {
  pybind11::gil_scoped_release no_gil;
  OptionalDeviceGuard device_guard(device_of(self));
  return self.contiguous(memory_format);
}
```

代码生成器为**每个** `torch.Tensor` 方法生成一个这样的 `dispatch_xxx`：参数已经全部转成 C++ 类型，进入 ATen 前放掉 GIL。两个守卫并排放着，`no_gil` 先构造后析构，所以 `device_guard` 的整个生命周期都在无 GIL 区间内。

2. **算子调用**：`torch.ops.xxx` 的路径在 `torch/csrc/jit/python/pybind_utils.cpp`：

```cpp title="invokeOperatorFromPython：torch.ops 路径上的 GIL 释放"
py::object invokeOperatorFromPython(
    c10::ArrayRef<std::shared_ptr<Operator>> operations,
    const py::args& args,
    const py::kwargs& kwargs,
    std::optional<c10::DispatchKey> dk) {
  auto [found_op, stack] = getOpWithStack(operations, args, kwargs);
  {
    pybind11::gil_scoped_release no_gil_guard;
    if (dk) {
      found_op->getOperationForDispatchKey (*dk)(stack);
    } else {
      found_op->getOperation()(stack);
    }
  }

  return createPyObjectForStack(std::move(stack));
}
```

三段式：**持 GIL 把 Python 参数转成 C++（`getOpWithStack`）→ 放掉 GIL 跑算子 → 拿回 GIL 把结果转回 Python**。放在时间轴上，中间那段正是别的 Python 线程能跑的窗口：

```mermaid
%% 图：一次 torch.ops 调用里 GIL 的交接：中间算子执行的那段，其他 Python 线程拿到 GIL 继续运行
sequenceDiagram
    participant M as 调用 torch.ops 的线程
    participant G as GIL
    participant W as 另一个 Python 线程
    Note over M: 持 GIL：getOpWithStack 把 Python 参数转成 IValue 栈
    M->>G: gil_scoped_release 构造：PyEval_SaveThread 交出 GIL
    G->>W: W 拿到 GIL，继续执行 Python 字节码
    Note over M: 不持 GIL：Dispatcher 跑算子，可能几十毫秒
    M->>G: 守卫析构：PyEval_RestoreThread 请求 GIL
    G->>W: 切换间隔到期，要求 W 让出
    W->>G: W 交还 GIL
    G->>M: M 拿回 GIL
    Note over M: 持 GIL：createPyObjectForStack 把结果转回 Python 对象
```

如果中间那段不放 GIL，`W` 在算子跑完之前一条字节码都执行不了。第八章会沿这条路走一遍。`torch.library` 的 Python 绑定（`torch/csrc/utils/python_dispatch.cpp`）里 `ophandle_call_boxed` 和 `_DispatchOperatorHandle.redispatch_boxed` 是同一形状：`createStackForSchema` → `{ gil_scoped_release; handle.callBoxed(stack); }` → `createPyObjectForStack`。

3. **可能阻塞的操作**：等待 CUDA 事件、集合通信、文件 IO、等条件变量。持 GIL 阻塞是死锁的常见来源——如果被等的那一方需要 GIL 才能推进。

4. **释放大对象**：`python_variable.cpp` 的 `THPVariable_clear`：

```cpp title="THPVariable_clear：释放大 tensor 时放掉 GIL"
  {
    // MapAllocator can take significant time to release large tensors;
    // release the GIL here to avoid impacting main thread perf.
    pybind11::gil_scoped_release no_gil;
    self->cdata = Variable();
  }
```

`self->cdata = Variable()` 触发[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)里那条析构链（`TensorImpl → StorageImpl → DataPtr → 删除器`），对 mmap 分配的大 tensor 可能是毫秒级的 `munmap`，所以放掉 GIL 再做。

pybind11 还提供了声明式写法 `py::call_guard<py::gil_scoped_release>()`：加在 `m.def` 的参数列表里，整个函数体在无 GIL 下运行。`torch/csrc/jit/python/init.cpp` 里多处使用。注意它是在**参数转换完成之后**才释放 GIL——参数转换必须持 GIL。

### 3. 释放后不能碰什么

释放 GIL 后，这个线程**不能做任何涉及 Python 对象的操作**：

- 不能 `Py_INCREF/Py_DECREF`——所以不能拷贝、也不能**析构**任何 `py::object`。一个常见的坑是在 `gil_scoped_release` 的作用域里声明了 `py::object` 局部变量，它在作用域结束时析构，而此时 GIL 还没拿回来（守卫按声明的逆序析构：后声明的 `py::object` 先析构，此时 `gil_scoped_release` 还活着）。
- 不能读 Python 对象的字段（`PyTuple_GET_ITEM` 之类），因为另一个线程可能正在改它。
- 不能抛出 `py::error_already_set` 或调用任何 C API。

那 `dispatch_contiguous` 里 `self` 是一个 `const Tensor&`，引用的是 `THPVariable::cdata`，那块内存**在 Python 对象里面**，为什么放掉 GIL 还能用？因为 `cdata` 是一个 C++ 对象，`self.contiguous()` 只读 `intrusive_ptr` 指向的 `TensorImpl`，完全不碰 `PyObject` 头部的引用计数。而且调用方（Python 帧）持有这个 `torch.Tensor` 的引用，只要调用没返回，Python 对象就不会被释放，`cdata` 就有效。这是**借用**：C++ 借了 Python 对象里的一个 C++ 子对象，借用期间不改 Python 计数。

不过第六章会讲，`TensorImpl` 的 C++ 引用计数从 1 变 2 或从 2 变 1 时，会 `Py_INCREF/Py_DECREF` 它的 Python 包装对象。这可能发生在无 GIL 的算子执行中——kernel 拷贝了一份 `Tensor`，或者 `IValue` 栈被清空。PyTorch 的处理是让这两个操作自己去拿 GIL（`torch/csrc/PyInterpreter.cpp`）：

```cpp title="ConcretePyInterpreterVTable::decref：自己拿 GIL 再改计数"
void ConcretePyInterpreterVTable::decref(PyObject* pyobj) const {
  // Leak the pyobj if not initialized.  This can happen if we are running
  // exit handlers that are destructing tensors with residual (owned)
  // PyObjects stored in them.
  if (!Py_IsInitialized())
    return;
  pybind11::gil_scoped_acquire gil;
  Py_DECREF(pyobj);
}

void ConcretePyInterpreterVTable::incref(PyObject* pyobj) const {
  if (!Py_IsInitialized())
    return;
  pybind11::gil_scoped_acquire gil;
  Py_INCREF(pyobj);
}
```

所以规则更准确的表述是：**释放 GIL 后，你自己的代码不能碰 Python 对象；库内部需要碰的地方，它会自己临时拿 GIL。** `Py_IsInitialized()` 检查处理解释器已经关闭的情况——进程退出时 C++ 静态对象析构可能晚于解释器销毁，这时候宁可泄漏也不能 `Py_DECREF` 一个已经不存在的解释器里的对象。

`torch/csrc/utils/pybind.h` 末尾的 `destroy_without_gil` 是另一个方向的工具：一个 C++ 对象既可能从 Python 侧也可能从 C++ 侧被最后一次释放，析构又可能很慢，就把它包进 `shared_ptr<T>(new T(), destroy_without_gil<T>)`，删除器里判断"如果当前持有 GIL 就先放掉再 `delete`"。注释里说得很清楚：`shared_ptr` 的所有权是弥散的，你没法预知最后一个引用在哪个线程、哪种 GIL 状态下消失。

### 4. `gil_scoped_acquire`：C++ 线程回调 Python

反方向：一个纯 C++ 线程（autograd 引擎的工作线程、`at::parallel_for` 的 OpenMP 线程、NCCL watchdog）需要调 Python（用户注册的 hook、`__torch_dispatch__`）。它必须先 `gil_scoped_acquire`。`torch/csrc/PyInterpreter.cpp` 的 `CONCRETE_GPU_TRACE` 宏是一个完整的例子：

```cpp title="CONCRETE_GPU_TRACE：C++ 线程回调 Python 的完整样板"
#define CONCRETE_GPU_TRACE(device_type, func_name, ...)                       \
  at::impl::MaybeSetTLSOnEntryGuard guard;                                    \
  if (Py_IsInitialized()) {                                                   \
    pybind11::gil_scoped_acquire gil;                                         \
    try {                                                                     \
      /* ... */                                                               \
      std::string module_name = "torch." + DeviceTypeName(device_type, true); \
      py::module mod = py::module::import(module_name.c_str());               \
      py::object hook =                                                       \
          mod.attr("_gpu_trace").attr(func_name).attr("fire_callbacks");      \
      hook(__VA_ARGS__);                                                      \
    } catch (const std::exception& e) {                                       \
      LOG(ERROR) << device_type                                               \
                 << " trace hook execution failed: " << e.what();             \
    }                                                                         \
  }
```

先 `Py_IsInitialized()`，再 `gil_scoped_acquire`，然后所有 `py::object` 都在这个作用域内创建和销毁，异常在离开 GIL 作用域前接住。`hook(__VA_ARGS__)` 是 `py::object::operator()`，底下是 `PyObject_Call`。

> [!NOTE] 与 Java 对照：gil_scoped_acquire 与 AttachCurrentThread
> JNI 里一个不是由 JVM 创建的 C++ 线程要调 Java，得先 `AttachCurrentThread` 拿到本线程的 `JNIEnv*`，用完 `DetachCurrentThread`；`JNIEnv*` 不能跨线程传递。`gil_scoped_acquire` 也会为还没有 Python 线程状态的线程建立一个，这一半是对应的。不对应的是另一半：attach 之后 Java 线程之间互不排斥，而 `gil_scoped_acquire` 同时在抢全进程唯一的 GIL——拿到之前本线程阻塞，拿到之后其他 Python 线程都停下，所以这个作用域要尽量短。

### 5. 死锁模式

最经典的一种：线程 A 持有一个 C++ `std::mutex` 然后去 `gil_scoped_acquire`；线程 B 持有 GIL 然后去锁同一个 `mutex`。两把锁的获取顺序不一致就是死锁。两个线程各拿着对方要的那把锁（粗线是已持有，虚线是在等待）：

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

通用的解法和任何多锁问题一样：固定顺序。对 Python 扩展来说自然的顺序是把 GIL 当作最外层的锁——需要同时持有 GIL 和某个 C++ 锁时先拿 GIL；已经持有 C++ 锁却需要回 Python 时，先放锁再拿 GIL。`c10/core/impl/PyInterpreter.h` 开头的 Note 提到了正是这个风险："acquiring the GIL could lead to deadlocks if someone is blocking on you while holding the GIL"——`TensorImpl` 的析构可能在任何线程、持有任何锁的情况下发生，而它要 `Py_DECREF`，这就是为什么 4.3 节的 `decref` 要格外小心。

> [!NOTE] 与 Java 对照：同样的锁序反转，Python 里更容易碰到
> JNI 的 `MonitorEnter` / `MonitorExit` 进出的就是 `synchronized` 用的那个对象监视器：C++ 线程持有 `std::mutex` 去 `MonitorEnter` 一个监视器，而持有该监视器的 Java 线程正经 native 方法等这把 `std::mutex`，就是同一种死锁。区别在于 Java 里必须有人显式写出这把监视器才会中招；Python 的 GIL 是所有 Python 操作共用的一把锁，一次 `py::object` 的析构、一条日志回调都在隐式地要它，所以 C++ 锁与 GIL 的顺序问题在扩展里常见得多。

## 五、PyTorch 如何绑定 `Tensor`：`THPVariable` 直接用 C API，为什么

### 1. 两条绑定路线并存

`torch/csrc/` 里同时存在两种风格：

| 风格 | 代表 | 特点 |
|---|---|---|
| Python C API | `THPVariable`（`Tensor`）、`THPDevice`、`THPDtype`、`THPGenerator`、`THPStorage`、`THPSize`、`torch.autograd.Function` 的 `THPFunction` | 手写 `PyTypeObject`、`tp_*` 函数、`PyMethodDef`/`PyGetSetDef` 表；参数解析用 `PythonArgParser` |
| pybind11 | `torch._C._DispatchModule`（`torch.library`）、`c10d::ProcessGroup`、JIT 的 `Graph`/`Node`、`torch._C._jit_*`、大部分 `torch._C._xxx` 工具函数 | `py::class_`、`m.def`，类型转换靠 `type_caster` |

Table: torch/csrc/ 里并存的两条绑定路线

`torch/csrc/Module.cpp` 的 `initModule` 是两者混用的地方：它先用 C API 创建模块、调用 `THPVariable_initModule` 等一系列 `xxx_initModule` 把 C API 类型加进模块，然后：

```cpp title="initModule 里 C API 模块转成 py::module 再 def"
  auto py_module = py::reinterpret_borrow<py::module>(module);
  py_module.def("_initCrashHandler", &_initCrashHandler);
  py_module.def("_demangle", &c10::demangle);
  // ...
```

把同一个模块对象借给 pybind11，用 `m.def` 继续添加函数。两套机制操作的是同一个 `PyObject*`，只是 API 风格不同。

### 2. 为什么 `Tensor` 不用 pybind11

`torch.Tensor` 是 PyTorch 最核心、被调用最频繁、也是语义最复杂的 Python 类型。用 pybind11 绑定它会碰到几个 pybind11 的模型不支持或支持得很别扭的需求：

1. **Python 端子类化必须"透明"。** `torch.nn.Parameter`、`torch.Tensor` 的用户子类（`__torch_function__`/`__torch_dispatch__` 子类）要能被 C++ 侧无差别地当成 `Tensor` 用。pybind11 支持 Python 子类化绑定类，但 C++ 从 Python 子类实例取 C++ 对象时有 trampoline、多重继承等一系列限制。C API 下，`THPVariable_Check` 一个 `PyObject_IsInstance` 就解决了，`THPVariable_Unpack` 对子类实例同样有效（布局前缀相同）。

2. **需要自定义元类。** `torch._C._TensorMeta` 是 `torch.Tensor` 的元类（`THPVariableMetaType`，2.5 节表里 `PyVarObject_HEAD_INIT(&THPVariableMetaType, 0)` 那一行），它的 `tp_init` 在每次创建 `Tensor` 子类时运行，检查子类是否定义了 `__torch_dispatch__`，如果定义了就把 `__torch_function__` 换成禁用版本。pybind11 没有自定义元类的接口。

3. **Python 对象和 C++ 对象要双向关联，且 Python 对象必须可复活。** 同一个 `TensorImpl` 无论从 C++ 返回多少次，Python 侧都必须是**同一个** `torch.Tensor` 对象（`id(t)` 不变、`t.my_attr` 不丢）。这要求 `TensorImpl` 记住它的 `PyObject*`（`pyobj_slot_`），并且当 Python 端暂时没人引用但 C++ 端还有引用时，Python 对象不能被释放。pybind11 的 holder 模型是"Python 对象拥有 C++ 对象"的单向关系，做不到这一点。第六章展开。

4. **GC 集成。** `THPVariable` 有 `backward_hooks` 等指向其他 Python 对象的字段，还通过 `grad_fn` 间接持有 Python 对象，可能形成环。要让 CPython 的循环 GC 能收集，必须实现 `tp_traverse`/`tp_clear`，而且遍历逻辑依赖 C++ 侧的引用计数（第六章）。pybind11 的 `py::class_` 默认不参与 GC（有 `py::dynamic_attr()` 时才有一个简单的 `tp_traverse`）。

5. **性能。** 每个 `torch.Tensor` 方法调用都要经过参数解析。`PythonArgParser` 是为 PyTorch 的 schema 定制的：一次解析同时处理重载选择、`Tensor`/`Scalar` 的二义性、`__torch_function__` 检查，并且大量使用 borrowed reference 和 `THPVariable_CheckExact` 快速路径。`torch/csrc/utils/python_arg_parser.h`：

```cpp title="PythonArgs::tensor：THPVariable_CheckExact 快速路径"
inline at::Tensor PythonArgs::tensor(int i) {
  if (args[i] && THPVariable_CheckExact(args[i])) {
    return THPVariable_Unpack(args[i]);
  }
  return tensor_slow(i);
}
```

精确类型匹配时只是一次指针比较加一次 `intrusive_ptr` 拷贝。pybind11 的泛化机制（两轮 caster 尝试、`py::object` 中间对象）在这个热路径上开销明显。

`python_arg_parser.h` 文件头的注释描述了它的用法：

```cpp title="python_arg_parser.h 文件头注释：schema 定制的参数解析"
// Parse arguments to Python functions implemented in C++
// This is similar to PyArg_ParseTupleAndKeywords(), but specifically handles
// the types relevant to PyTorch and distinguishes between overloaded function
// signatures.
//
// Example:
//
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
//
// We auto-generate most uses of PythonArgParser; the generated files
// are torch/csrc/autograd/generated/python_*.cpp
```

签名字符串在第一次调用时解析一次（`static` 局部变量），之后每次调用只做匹配。这些 `python_*.cpp` 由[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)讲的 `torchgen` 从 `native_functions.yaml` 生成，所以每个 `torch.xxx` 函数的 Python 绑定都是"一个 `PythonArgParser` + 一个 `dispatch_xxx` + `THPVariable_Wrap`"这个三件套。

**6. 历史：这套绑定比 pybind11 进入 PyTorch 更早。** 前面五条解释的是"为什么不换"，这一条解释"为什么一开始就是这样"。PyTorch 的前身 Torch7 是 Lua 项目，底层张量库是纯 C 的 `TH`（TorcH）、`THC`（CUDA 版）、`THNN`；2016 年做 Python 前端时，团队在 `TH` 之上用 Python C API 手写了一层绑定，按同一命名法叫 `THP`——**TorcH Python**。本文里到处出现的 `THPVariable`、`THPVariable_Wrap`、`THPVariable_Unpack`、`THPDtype`、`THPStorage`，以及 `HANDLE_TH_ERRORS` 里的 `TH`，都是这个前缀的遗留。pybind11 是 2017 年之后随着 JIT、分布式等新模块引入的，新代码用它，但 `Tensor` 的绑定已经承载了元类、双向持有、GC、参数解析这几件事（第 1–5 条），重写的风险和收益完全不成比例，所以两条路线一直并存到今天。`TH`/`THC` 这些 C 库本身在 1.x 后期已被迁进 `aten/src/ATen/native/` 并删除，只有 `THP` 这个前缀留在了 `torch/csrc/` 里。

### 3. `THPVariable_Wrap`：C++ → Python

`python_variable.cpp` 里三个 `THPVariable_Wrap` 重载都转到一个模板：

```cpp title="THPVariable_WrapWithType：三个 Wrap 重载共用的模板"
// Generic for const Tensor& or Tensor&&
template <typename T>
static PyObject* THPVariable_WrapWithType(
    T&& var,
    std::optional<PyTypeObject*> desired_type) {
  if (!var.defined()) {
    Py_RETURN_NONE;
  }

  c10::TensorImpl* tensor_impl = var.unsafeGetTensorImpl();
  c10::impl::PyObjectSlot* pyobj_slot = tensor_impl->pyobj_slot();

  PyObject* obj = pyobj_slot->load_pyobj();
  if (obj) {
    if (desired_type) {
      check_tensor_subclass(obj, *desired_type);
    }
    return Py_NewRef(obj);
  }

  PyTypeObject* type = reinterpret_cast<PyTypeObject*>(THPVariableClass);
  if (desired_type) {
    type = *desired_type;
  } else if (C10_UNLIKELY(var.device().type() == c10::kXLA)) {
    if (auto clazz = getPythonTensorClass(var.device())) {
      type = reinterpret_cast<PyTypeObject*>(clazz);
    }
  }

  obj = type->tp_alloc(type, 0);
  TORCH_CHECK(obj, "Failed to allocate a ", type->tp_name, " object");

  // Ensure that PyUnstable_TryIncref calls don't fail spuriously in
  // free-threaded Python.
  PyUnstable_EnableTryIncRef(obj);

  auto v = reinterpret_cast<THPVariable*>(obj);
  new (&v->cdata) Tensor(std::forward<T>(var));

  if (THPVariable_Unpack(obj).is_uniquely_owned()) {
    // We can use a faster non-atomic code path if we have the only reference to
    // a fresh Tensor.
    PyObjectPreservation::init_fresh_nonatomic(tensor_impl, pyobj_slot, obj);
    return obj;
  }

  PyObject* wrapper =
      PyObjectPreservation::init_once(tensor_impl, pyobj_slot, obj);
  if (wrapper != obj) {
    // Another thread beat us to it
    Py_DECREF(obj);
    if (desired_type) {
      check_tensor_subclass(wrapper, *desired_type);
    }
    return Py_NewRef(wrapper);
  }
  return obj;
}
```

**说明**：

- `T&&` 加 `std::forward<T>`：[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)里的转发引用。传 `const Tensor&` 进来就拷贝句柄（C++ 计数 +1），传 `Tensor&&` 进来就移动（计数不变）。
- undefined tensor 变成 `None`——`Py_RETURN_NONE` 是 `Py_INCREF(Py_None); return Py_None;`。
- 先查 `pyobj_slot->load_pyobj()`：**如果这个 `TensorImpl` 已经有 Python 对象，直接 `Py_NewRef` 返回它**。`Py_NewRef(obj)` 等价于 `Py_INCREF(obj); return obj;`——把 slot 里的 borrowed 变成返给调用方的 new reference。这就是"同一个 `TensorImpl` 永远对应同一个 Python 对象"的实现点。
- 没有就创建：`type->tp_alloc(type, 0)` 让 CPython 分配 `sizeof(THPVariable)` 字节并初始化 `PyObject_HEAD`（计数 = 1），然后 **placement new** 在 `cdata` 那块未初始化的内存上构造一个 `Tensor`。CPython 分配的内存不会调用 C++ 构造函数，必须手工构造。
- 最后把新对象登记进 `TensorImpl`：如果 `cdata` 是唯一持有者（`is_uniquely_owned()`，刚从算子返回的临时 tensor 走右值重载时正是如此），别的线程不可能看到这个 `TensorImpl`，走非原子的 `init_fresh_nonatomic`；否则走 `init_once` 做 CAS，如果另一个线程抢先登记了自己的包装对象，就 `Py_DECREF` 掉刚分配的这一个、返回对方的。

两个登记函数在 `torch/csrc/utils/pyobject_preservation.cpp`：

```cpp title="PyObjectPreservation 的两个登记函数"
void PyObjectPreservation::init_fresh_nonatomic(
    intrusive_ptr_target* target,
    PyObjectSlot* slot,
    PyObject* pyobj) {
  TORCH_INTERNAL_ASSERT(slot->load_pyobj() == nullptr);
  TORCH_INTERNAL_ASSERT(
      target->combined_refcount_.load(std::memory_order_relaxed) ==
      c10::detail::kUniqueRef);

  slot->pyobj_.store(pyobj, std::memory_order_relaxed);
  slot->pyobj_interpreter_.store(
      c10::impl::getGlobalPyInterpreter(), std::memory_order_relaxed);
  target->combined_refcount_.store(
      c10::detail::kHasPyObject | c10::detail::kUniqueRef,
      std::memory_order_relaxed);
}

PyObject* PyObjectPreservation::init_once(
    intrusive_ptr_target* target,
    PyObjectSlot* slot,
    PyObject* pyobj) {
  PyObject* expected = nullptr;
  if (!slot->pyobj_.compare_exchange_strong(
          expected, pyobj, std::memory_order_acq_rel)) {
    TORCH_INTERNAL_ASSERT(expected != nullptr);
    return expected;
  }

  slot->pyobj_interpreter_.store(
      c10::impl::getGlobalPyInterpreter(), std::memory_order_release);

  bool increfed = false;
  auto combined = target->combined_refcount_.load(std::memory_order_relaxed);
  do {
    TORCH_INTERNAL_ASSERT(!c10::detail::has_pyobject(combined));
    if (c10::detail::refcount(combined) > 1 && !increfed) {
      // We need to incref the object to preserve the invariant that
      // if refcount > 1, the c10 object holds a reference to the PyObject.
      // This must happen before we set the kHasPyObject bit.
      Py_INCREF(pyobj);
      increfed = true;
    }
  } while (!target->combined_refcount_.compare_exchange_weak(
      combined,
      combined | c10::detail::kHasPyObject,
      std::memory_order_acq_rel,
      std::memory_order_relaxed));
  // ...
  return pyobj;
}
```

两者都做三件事：把 `PyObject*` 存进 slot、把全局解释器指针存进 slot、在 `combined_refcount_` 上设置 `kHasPyObject` 位。第六章讲这个位的含义；`init_once` 里"计数 > 1 时先 `Py_INCREF`"那一步，是为了在这个位生效前把第六章的不变量先做平。

### 4. `THPVariable_Unpack` 与释放：Python → C++，以及 `tp_dealloc`

Python → C++ 方向已经在 2.1 节看过：`THPVariable_Unpack` 返回 `const at::Tensor&`，指向 Python 对象内部的 `cdata`。**它不改任何计数**；调用方如果要"留住"这个 tensor，就拷贝一份句柄（C++ 计数 +1），如果只是在本次调用里用，就借用。

Python 对象释放时走 `tp_dealloc`：

```cpp title="THPVariable_dealloc：tp_dealloc 手工析构 cdata"
static void THPVariable_dealloc(PyObject* self) {
  PyObject_GC_UnTrack(self);
  THPVariable_clear((THPVariable*)self);
  ((THPVariable*)self)->cdata.~Variable();
  Py_TYPE(self)->tp_free(self);
}
```

四步：从 GC 的跟踪列表里摘掉；`THPVariable_clear` 断开所有引用（`Py_CLEAR` 两个 hook 字段、清空 `pyobj_slot`、在无 GIL 下把 `cdata` 赋成空 tensor）；**显式调用析构函数** `cdata.~Variable()`（对应 5.3 节的 placement new；`Variable` 是 `at::Tensor` 的别名）；最后 `tp_free` 归还内存。C++ 对象嵌在 C 运行时管理的内存里时，构造和析构都必须手工配对——这在 C++ 里叫"手动对象生命周期管理"，除了这种跨运行时的场景几乎不该出现。

`THPVariable_clear` 中有一个断言：

```cpp title="THPVariable_clear 里的 use_count 断言"
    if (pyobj_slot->load_pyobj() == (PyObject*)self) {
      // A Tensor's Python object should only be destroyed when the Tensor has
      // no other references too.
      TORCH_INTERNAL_ASSERT(self->cdata.use_count() == 1);
      // Clear the pyobj_slot so that a try_incref() call from
      // weak_intrusive_ptr::lock() won't see a freed pointer.
      pyobj_slot->clear();
    }
```

"Python 对象被销毁时，`TensorImpl` 的 C++ 引用计数必须恰好是 1（只剩 `cdata` 这一个）"。这是第六章双向持有机制保证的不变量：只要 C++ 侧还有别的引用，Python 对象就不可能走到 `tp_dealloc`。

### 5. 分层：c10 不知道 Python

`TensorImpl` 在 `libc10.so` 里，`libc10.so` 不链接 Python，甚至不 `#include <Python.h>`。它怎么持有一个 `PyObject*`、怎么 `Py_DECREF`？

第一步，`c10/util/python_stub.h` 只声明不定义：

```cpp title="python_stub.h：只前向声明 PyObject"
#pragma once

struct _object;
using PyObject = _object;
```

有了这个前向声明，`c10` 可以存 `PyObject*`（指针不需要完整类型），但不能对它做任何事。

第二步，`c10/core/impl/PyInterpreter.h` 定义一个纯虚接口 `PyInterpreterVTable`：

```cpp title="PyInterpreterVTable：c10 里的纯虚解释器接口"
struct C10_API PyInterpreterVTable {
  virtual ~PyInterpreterVTable() = default;

  // Report the name of this interpreter
  virtual std::string name() const = 0;

  // Run Py_INCREF on a PyObject.
  virtual void incref(PyObject* pyobj) const = 0;
  // Run Py_DECREF on a PyObject.  We DO NOT assume the GIL is held on call.
  virtual void decref(PyObject* pyobj) const = 0;
  // Run PyUnstable_TryIncRef on a PyObject if it's not NULL.
  virtual bool try_incref(const c10::impl::PyObjectSlot& pyobj_slot) const = 0;
  // Run Py_REFCNT on a PyObject.
  virtual size_t refcnt(PyObject* pyobj) const = 0;
  // ...
  // Invoke the Python boxed fallback dispatch to go back into Python
  virtual void dispatch(const c10::OperatorHandle& op, torch::jit::Stack* stack)
      const = 0;
  // ...
};
```

第三步，`libtorch_python.so` 里 `torch/csrc/PyInterpreter.cpp` 的 `ConcretePyInterpreterVTable` 实现它（4.3 节看过 `incref/decref` 的实现），并在加载时注册为全局解释器（`c10::impl::getGlobalPyInterpreter()`）。`TensorImpl` 里存指针的地方是 `c10/core/impl/PyObjectSlot.h`，它只是两个原子指针：

```cpp title="PyObjectSlot：TensorImpl 里的两个原子指针"
struct C10_API PyObjectSlot {
 public:
  PyObjectSlot() : pyobj_interpreter_(nullptr), pyobj_(nullptr) {}

  // Query the PyObject interpreter.  This may return null if there is no
  // interpreter.
  PyInterpreter* pyobj_interpreter() const {
    return pyobj_interpreter_.load(std::memory_order_acquire);
  }
  // ...
  PyObject* load_pyobj() const {
    return pyobj_.load(std::memory_order_acquire);
  }
  // ...
  void clear() {
    pyobj_.store(nullptr, std::memory_order_relaxed);
    pyobj_interpreter_.store(nullptr, std::memory_order_relaxed);
  }

 private:
  // This is now always the global interpreter if the PyObject is set.
  // Maybe we can remove this field some day...
  std::atomic<PyInterpreter*> pyobj_interpreter_;

  // The PyObject representing this Tensor or nullptr. Ownership is managed
  // by intrusive_ptr. By the time the PyObjectSlot is destroyed, this
  // reference is already dead.
  std::atomic<PyObject*> pyobj_;

  friend class torch::utils::PyObjectPreservation;
};
```

真正调 `incref/decref` 的是 `TensorImpl` 覆写的三个虚函数（`c10/core/TensorImpl.cpp`，`StorageImpl` 有一份一模一样的）：

```cpp title="TensorImpl::incref_pyobject 等三个覆写"
void TensorImpl::incref_pyobject() const noexcept {
  // Because intrusive_ptr incref uses relaxed memory order, we need to
  // do an acquire fence to ensure that the kHasPyObject bit was
  // observed before the load of the PyObject* below.
  // NB: This is a no-op on x86/x86-64
  std::atomic_thread_fence(std::memory_order_acquire);

  PyObject* obj = pyobj_slot_.load_pyobj();
  (*pyobj_slot_.pyobj_interpreter())->incref(obj);
}

void TensorImpl::decref_pyobject() const noexcept {
  PyObject* obj = pyobj_slot_.load_pyobj();
  (*pyobj_slot_.pyobj_interpreter())->decref(obj);
}

bool TensorImpl::try_incref_pyobject() const noexcept {
  c10::impl::PyInterpreter* interp = pyobj_slot_.pyobj_interpreter();
  if (C10_UNLIKELY(!interp)) {
    return false;
  }
  return (*interp)->try_incref(pyobj_slot_);
}
```

这是[《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)讲的"用虚接口做依赖倒置"：底层库定义接口，上层库提供实现，底层通过接口回调上层，编译期依赖方向不变（`libtorch_python → libc10`），运行期调用方向可以反过来。`PyInterpreter.h` 开头那段 Note [Python interpreter tag] 解释了为什么用一个 vtable 对象而不是直接函数指针：`.so` 可能被 `dlclose`，需要能把 vtable 换成一个"全部空操作"的版本（`disarm()`）来避免调用已卸载代码。

`std::atomic_thread_fence(std::memory_order_acquire)` 是[《并发、内存模型、TLS 与守卫》](/cpp-concurrency-memory-model-tls-and-guards.html)的内容：`intrusive_ptr` 加计数用 `relaxed`，要确保另一个线程设置的 `kHasPyObject` 位和 `pyobj_` 指针都被看到，需要一个 acquire 栅栏。

PyTorch 2.x 中的变化：早期 2.x 版本里 `PyObjectSlot` 的 `PyInterpreter*` 标签是为 torchdeploy 的多解释器准备的，还有一个 `owns_pyobj` 位藏在指针的最低位里；v2.10.0 的 `pyobj_interpreter_` 字段还在，但正如注释所说"now always the global interpreter"，只剩一个解释器；`owns_pyobj` 位已经没有了，"谁拥有谁"的信息移到了 `intrusive_ptr_target` 的 `combined_refcount_` 里（第六章）。

## 六、Python 对象与 C++ 对象的双向持有：`pyobj_slot`、`kHasPyObject` 与循环引用

### 1. 问题：两个引用计数，谁持有谁

一个 `torch.Tensor` 涉及两个独立的引用计数：

- Python 对象 `THPVariable` 的 `ob_refcnt`，由解释器管理；
- C++ 对象 `TensorImpl` 的 `combined_refcount_`，由 `intrusive_ptr` 管理。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 240}}}%%
%% 图：两个引用计数谁持有谁：THPVariable 经 cdata 强引用 TensorImpl，TensorImpl 经 pyobj_slot_ 回指
flowchart LR
    PY["<b>THPVariable (PyObject)</b><br/>• ob_refcnt<br/>• at::Tensor cdata"]
    IMPL["<b>TensorImpl</b><br/>• combined_refcount_ (kHasPyObject 位)<br/>• PyObjectSlot pyobj_slot_"]
    PY -- "cdata：一个强引用（intrusive_ptr）" --> IMPL
    IMPL -- "pyobj_slot_：裸 PyObject*<br/>（C++ 计数 ≥ 2 时额外持有一个 Python 强引用）" --> PY
```

`cdata` 方向简单：Python 对象活着，就贡献一个 C++ 强引用。难的是反方向。考虑这段 Python：

```python title="Python 对象与 C++ 引用的生命期问题示例"
t = torch.ones(3)
t.my_tag = "hello"
saved = some_cpp_module.keep(t)   # C++ 侧把 at::Tensor 存进了一个 std::vector
del t                             # Python 端没人引用了
u = some_cpp_module.get()         # C++ 把同一个 Tensor 还回 Python
u.my_tag                          # 期望还是 "hello"
```

如果 `del t` 时 Python 对象被释放了，`my_tag` 就丢了，`u` 会是一个全新的 Python 对象，`id(u) != id(t)`。用户对 `torch.Tensor` 的直觉是"它就是一个对象"，这种行为不可接受。所以规则必须是：**只要 C++ 侧还有其他强引用，Python 包装对象就必须活着。**

### 2. v2.10.0 的机制：计数在 1 和 2 之间变化时联动

`c10/util/intrusive_ptr.h` 里 `intrusive_ptr_target` 的成员注释写了这条规则：

```cpp title="Note [PyObject preservation for Tensor and Storages]"
  // Note [PyObject preservation for Tensor and Storages]
  // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  // intrusive_ptr has special support for preserving PyObject wrappers
  // for TensorImpl and StorageImpl. The most significant bit (kHasPyObject) of
  // the combined_refcount_ is used to indicate whether the object has a
  // PyObject wrapper.
  //
  //   - The PyObject, if it exists, holds a strong reference to the
  //     intrusive_ptr_target.
  //
  //   - When the refcount goes from 1 to 2, we incref the PyObject.
  //
  //   - When the refcount goes from 2 to 1, we decref the PyObject.
  //
  // In other words, the intrusive_ptr keeps the PyObject alive as long as there
  // are other C++ references to the intrusive_ptr_target.

  mutable std::atomic<uint64_t> combined_refcount_;
```

`combined_refcount_` 是[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)和[《并发、内存模型、TLS 与守卫》](/cpp-concurrency-memory-model-tls-and-guards.html)讲过的合并计数：低 32 位强计数，高 31 位弱计数，最高位 `kHasPyObject`：

```cpp title="kHasPyObject：combined_refcount_ 的最高位"
// Indicates whether the object has a PyObject wrapper.
constexpr uint64_t kHasPyObject = (uint64_t(1) << 63);
```

对应的钩子在 `intrusive_ptr` 的 `retain_` 和 `reset_` 里（[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)引过，这里只看和 PyObject 有关的分支）：

```cpp title="retain_ 与 reset_ 里 PyObject 联动的分支"
      // retain_ 中：
      if constexpr (detail::TargetTraits<TTarget>::can_have_pyobject) {
        // If the refcount transitioned from 1 to 2, we need to incref the
        // PyObject. In other words, we need to ensure that the PyObject stays
        // alive now that we have a C++ reference to this object in addition to
        // the PyObject itself.
        if (detail::has_pyobject(combined) && detail::refcount(combined) == 2) {
          target_->incref_pyobject();
        }
      }
      // ...
      // reset_ 中：
    } else if constexpr (detail::TargetTraits<TTarget>::can_have_pyobject) {
      // If the refcount transitioned from 2 to 1, we need to decref the
      // PyObject. In other words, we don't want to keep the PyObject alive if
      // there are no C++ references to this object other than the PyObject
      // itself.
      if (has_pyobject && new_refcount == 1) {
        target->decref_pyobject();
      }
    }
```

`incref_pyobject/decref_pyobject` 是 `intrusive_ptr_target` 上的虚函数，默认空实现，`TensorImpl` 和 `StorageImpl` 覆盖为"从 `pyobj_slot_` 读出 `PyObject*`，经 `pyobj_interpreter()` 调 `incref/decref`"（5.5 节），最终经 `PyInterpreterVTable` 落到 `Py_INCREF/Py_DECREF`（4.3 节看到它们会自己拿 GIL）。`if constexpr` 加 `TargetTraits<TTarget>::can_have_pyobject`（[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)）保证只有 `TensorImpl`/`StorageImpl` 及其基类的 `intrusive_ptr` 实例化里才编进这段代码，`intrusive_ptr<Node>` 之类零开销。

**例子**：6.1 节那段代码逐步执行时两个计数的变化。

| 步骤 | C++ 强计数 | Python 计数 | 说明 |
|---|---|---|---|
| `t = torch.ones(3)` | 1（`cdata`） | 1（变量 `t`） | `THPVariable_Wrap` 创建 Python 对象，设 `kHasPyObject` |
| `keep(t)` 拷贝进 `vector` | 2 | **2** | 1 → 2，`incref_pyobject`：C++ 侧替 Python 对象加了一个引用 |
| `del t` | 2 | 1 | Python 对象**没有**被释放，`my_tag` 保住 |
| `get()` 返回 | 2 | 2 | `THPVariable_Wrap` 发现 `pyobj_slot` 非空，`Py_NewRef` 返回同一个对象 |
| `vector` 清空 | 1 | 1 | 2 → 1，`decref_pyobject`；现在只有 `u` 持有 |
| `del u` | 0 | 0 | Python 计数归零 → `tp_dealloc` → `cdata.~Variable()` → C++ 计数归零 → `TensorImpl` 析构 |

Table: Tensor 的 C++ 强计数与 Python 计数联动过程

关键的不变量正是 5.4 节 `THPVariable_clear` 里断言的：Python 对象走到 `tp_dealloc` 时 C++ 计数一定是 1——因为计数 ≥ 2 时 C++ 侧一直替 Python 对象持着一个引用，Python 计数不可能归零。

PyTorch 2.x 中的变化：早期 2.x 版本（如 2.4）用的是另一套叫 "resurrection" 的机制——`PyObjectSlot` 里有一个 `owns_pyobj` 标志表示所有权方向，Python 计数归零进 `tp_dealloc` 时先检查 C++ 计数，如果 > 1 就把 Python 对象"复活"（`THPVariable_tryResurrect`：`Py_INCREF` 回来并翻转所有权到 C++ 侧），C++ 计数最终归零时再由 `TensorImpl` 析构去释放 Python 对象。v2.10.0 改成上面这种在 1↔2 转换点联动的方案，`THPVariable_tryResurrect` 和 `owns_pyobj` 都不存在了，`weak_intrusive_ptr::lock()` 相应地要在计数为 1 且有 PyObject 时先 `try_incref_pyobject()`（`intrusive_ptr.h` 的 `lock()` 里有对应分支）。两种方案的目标相同，读旧版源码时注意名字不同。

### 3. 循环引用：`tp_traverse` 与 C++ 侧的所有权

Python 的引用计数处理不了环。`torch.Tensor` 能形成环：`t.backward_hooks` 是一个 Python dict，dict 里的闭包可能捕获了 `t`；`t.grad_fn` 是一个 C++ `Node`，`Node` 的 Python 包装对象可能被存进 `t` 的某个属性。为了让 CPython 的循环 GC 能发现这些环，`THPVariableType` 设置了 `Py_TPFLAGS_HAVE_GC` 并实现了 `tp_traverse`：

```cpp title="THPVariable_traverse：tp_traverse 的实现"
static int THPVariable_traverse(PyObject* self, visitproc visit, void* arg) {
  THPVariable* var = reinterpret_cast<THPVariable*>(self);
  Py_VISIT(var->backward_hooks);
  Py_VISIT(var->post_accumulate_grad_hooks);
  const auto& tensor = THPVariable_Unpack(var);
  if (tensor.defined()) {
    // WARNING: The grad_fn traversal logic is very subtle, if you change
    // this, be very careful not to re-introduce this bug:
    // https://gist.github.com/zou3519/7ac92b84dd7d206dcc6eae55fee8372c

    // We ensure that we follow NOTE [ PyObject Traversal ] he by checking
    // that this python object is the sole owner of the underlying Tensor and
    // that this Tensor is the sole owner of its grad_fn. In this case, the
    // only way to get a new reference to the grad_fn is by using this python
    // object, which requires the GIL to be accessed. ...
    auto autograd_meta = torch::autograd::impl::get_autograd_meta(tensor);
    if (tensor.use_count() == 1) {
      if (autograd_meta) {
        // Do NOT call grad_fn() here as that might trigger a recompute
        const auto& grad_fn = autograd_meta->grad_fn_;
        if (grad_fn && grad_fn.use_count() == 1) {
          // All Node can have a pyobj (stored in "pyobj_")
          Py_VISIT(grad_fn->pyobj());
          // PyNode are special as they also have an "obj" field
          if (auto py_node_fn = dynamic_cast<PyNode*>(grad_fn.get())) {
            Py_VISIT(py_node_fn->obj);
          }
        }
      }
    }
    // ...（autograd_meta 里的 Python hook 字典同样 Py_VISIT）
  }
  return 0;
}
```

`tp_traverse` 的契约是"报告持有的所有 Python 强引用"。前两个 `Py_VISIT` 是直接字段，没有疑问。`grad_fn` 那段是难点：`grad_fn` 是 C++ 对象（`Node`，它自己有一个 `pyobj_` 字段指向它的 Python 包装），它的 Python 包装是否算"被这个 `THPVariable` 持有"，取决于 C++ 侧的所有权——只有当这个 Python 对象是 `TensorImpl` 的唯一持有者（`tensor.use_count() == 1`），且 `TensorImpl` 是 `grad_fn` 的唯一持有者（`grad_fn.use_count() == 1`），才能说"这条链上的 Python 对象被独占，可以报告给 GC"。报告一个并非独占的引用，GC 可能错误地清掉别人正在用的对象——注释里那个 gist 就是这样一个 bug。

函数上方的 `NOTE [ PyObject Traversal ]` 把这个规则一般化了：

```cpp title="NOTE [ PyObject Traversal ]：哪些字段该报告给 GC"
/// A more mechanical algorithm to know what to traverse/clear is as follows:
///   - Any field on this PyObject that contains a strong reference to another
///   PyObject
///     must be visited and cleared. An example of that is the "backward_hooks"
///     field of the THPVariable.
///   - Any field that contains a C++ object that is uniquely owned by this
///   PyObject (either
///     a unique_ptr or a shared_ptr with use_count==1) should have all the
///     PyObject it owns visited and cleared. An example would be here the
///     tensor hooks.
///   - If that uniquely owned C++ object also uniquely owns other C++ objects,
///   these should be
///     visited and cleared as well if they contain any PyObject.
```

注释还说明：为了性能不会遍历整个 autograd 图，所以"用户可以制造出无法回收的环"（issue 7343）。这类环的表现是显存不释放，[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)「`del x` 了，显存为什么没降」一节的四步排查里"autograd 保存"那一项的深层原因之一就在这里。

> [!NOTE] 与 Java 对照：跨边界的环，两边的垃圾回收器都看不穿
> JVM 的可达性分析能回收 Java 堆内部的任意环，不需要对象配合；但它看不进 C++ 堆。C++ 侧通过 global reference 持有一个 Java 对象时，这个引用就是 GC 根：如果那个 Java 对象又经 `nativeHandle` 持有这个 C++ 对象，这一对就一直活到有人 `DeleteGlobalRef`，JNI 没有让 native 代码"报告自己持有谁"的接口，只能改用 `NewWeakGlobalRef` 或显式释放来打破。CPython 的做法是把这件事交给扩展：`tp_traverse` 报告得对，穿过 C++ 对象的环就能被回收；多报或漏报，换来的是提前释放或泄漏。

## 七、回到源码：`torch/csrc/utils/pybind.h` 里的 caster

这个文件的作用是：**让 pybind11 绑定的函数能直接用 `at::Tensor`、`at::Device`、`at::ScalarType`、`at::IntArrayRef` 等作为参数和返回值，转换落到 C API 定义的那些 `THPxxx` 类型上。**

### 1. `at::Tensor`：转发到 `THPVariable_Wrap/Unpack`

```cpp title="type_caster<at::Tensor> 的声明"
namespace pybind11::detail {

// torch.Tensor <-> at::Tensor conversions (without unwrapping)
template <>
struct TORCH_PYTHON_API type_caster<at::Tensor> {
 public:
  PYBIND11_TYPE_CASTER(at::Tensor, _("torch.Tensor"));

  bool load(handle src, bool /*unused*/);

  static handle cast(
      const at::Tensor& src,
      return_value_policy /* policy */,
      handle /* parent */);
};
```

声明在头文件，定义在 `torch/csrc/utils.cpp`：

```cpp title="type_caster<at::Tensor>::load 与 cast 的定义"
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

**说明**：

1. `load` 里 `value = THPVariable_Unpack(obj)` 是一次 `at::Tensor` 的**拷贝赋值**——`intrusive_ptr` 拷贝，C++ 计数 +1（可能触发 6.2 节的 1 → 2 钩子，进而 `Py_INCREF`）。caster 对象活到被绑定函数返回，`value` 随之析构，计数 -1。这就是核心问题里"从 Python 传到 C++"那一步的引用计数变化。
2. `cast` 返回 `handle(THPVariable_Wrap(src))`：`THPVariable_Wrap` 返回 new reference，`handle` 不管计数，正好符合 caster `cast` "返回 new reference" 的契约。pybind11 拿到后把它作为函数返回值交给解释器。
3. `convert` 参数被忽略：`torch.Tensor` 不接受隐式转换（不会把 Python `float` 自动变成 tensor）。`toIValue` 里那个 `allow_numbers_as_tensors` 的宽松逻辑是 JIT/`torch.ops` 路径自己做的，不在这个 caster 里。
4. 为什么是"without unwrapping"：注释指的是不处理 `__torch_function__` 子类——caster 只认 `THPVariable_Check`，子类实例照样按基类取 `cdata`。

`TORCH_PYTHON_API` 是[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)里的可见性宏：这个特化的成员函数定义在 `libtorch_python.so` 里，其他 `.so`（扩展）用它时要能链接到。

### 2. `at::Device`、`at::ScalarType`：值类型的直接读取

```cpp title="type_caster<at::Device>：值类型直接读取"
template <>
struct type_caster<at::Device> {
 public:
  PYBIND11_TYPE_CASTER(at::Device, _("torch.device"));

  // PYBIND11_TYPE_CASTER defines a member field called value. Since at::Device
  // cannot be default-initialized, we provide this constructor to explicitly
  // initialize that field. The value doesn't matter as it will be overwritten
  // after a successful call to load.
  type_caster() : value(c10::kCPU) {}

  bool load(handle src, bool /*unused*/) {
    PyObject* obj = src.ptr();
    if (THPDevice_Check(obj)) {
      value = reinterpret_cast<THPDevice*>(obj)->device;
      return true;
    }
    return false;
  }

  static handle cast(
      const at::Device& src,
      return_value_policy /* policy */,
      handle /* parent */) {
    return handle(THPDevice_New(src));
  }
};
```

`torch.device` 的 C 结构 `THPDevice` 和 `THPVariable` 同一个模式——`PyObject_HEAD` 加一个 `at::Device device` 字段。`load` 就是 2.1 节的前缀 cast 加字段读取。`type_caster()` 构造函数那段注释是一个 C++ 细节：`PYBIND11_TYPE_CASTER` 展开出一个 `at::Device value;` 成员，而 `at::Device` 没有默认构造函数（[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)：`= delete` 或根本没提供），所以 caster 自己的默认构造函数必须在初始化列表里给它一个值。`at::ScalarType` 的 caster 同理，`value(at::kFloat)`。

`cast` 用 `THPDevice_New` 每次新建一个 Python 对象；`at::ScalarType` 的 `cast` 则是 `Py_NewRef(torch::getTHPDtype(src))`——`torch.float32` 这些 dtype 对象是全局单例，返回时只需加一个引用。

### 3. `at::IntArrayRef`：视图类型的 caster 要自带存储

```cpp title="type_caster<at::IntArrayRef> 的声明：多一个 vector 成员"
template <>
struct TORCH_PYTHON_API type_caster<at::IntArrayRef> {
 public:
  PYBIND11_TYPE_CASTER(at::IntArrayRef, _("Tuple[int, ...]"));

  bool load(handle src, bool /*unused*/);
  static handle cast(
      at::IntArrayRef src,
      return_value_policy /* policy */,
      handle /* parent */);

 private:
  std::vector<int64_t> v_value;
};
```

[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)讲过 `IntArrayRef` 是一个不拥有数据的视图（指针 + 长度）。从 Python 的 list/tuple 转过来时，数据必须放在**某个地方**，caster 于是多了一个 `std::vector<int64_t> v_value` 成员，`load` 把元素读进 `v_value`，再让 `value = v_value`（`IntArrayRef` 指向 vector 的存储）：

```cpp title="type_caster<at::IntArrayRef>::load：先读进 v_value"
bool type_caster<at::IntArrayRef>::load(handle src, bool /*unused*/) {
  PyObject* source = src.ptr();
  auto tuple = PyTuple_Check(source);
  if (tuple || PyList_Check(source)) {
    const auto size =
        tuple ? PyTuple_GET_SIZE(source) : PyList_GET_SIZE(source);
    v_value.resize(size);
    for (const auto idx : c10::irange(size)) {
      PyObject* obj =
          tuple ? PyTuple_GET_ITEM(source, idx) : PyList_GET_ITEM(source, idx);
      if (THPVariable_Check(obj)) {
        v_value[idx] = THPVariable_Unpack(obj).item<int64_t>();
      } else if (PyLong_Check(obj)) {
        v_value[idx] = THPUtils_unpackLong(obj);
      } else {
        return false;
      }
    }
    value = v_value;
    return true;
  }
  return false;
}
```

`PyTuple_GET_ITEM`/`PyList_GET_ITEM` 是 borrowed（2.2 节），这里不需要加计数，因为 `source` 在整个调用期间由调用方持有。视图的生命周期绑定在 caster 对象上，而 caster 活到被绑定函数返回——所以被绑定函数**不能**把这个 `IntArrayRef` 存下来，[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)讲的视图类型规则在这里同样适用。

### 4. `c10::DispatchKey`：在 `type_caster_base` 上加一个宽松路径

```cpp title="type_caster<c10::DispatchKey>：基类之上加宽松路径"
template <>
struct type_caster<c10::DispatchKey>
    : public type_caster_base<c10::DispatchKey> {
  using base = type_caster_base<c10::DispatchKey>;
  c10::DispatchKey tmp{};

 public:
  bool load(handle src, bool convert) {
    if (base::load(src, convert)) {
      return true;
    } else if (py::isinstance(
                   src, py::module_::import("builtins").attr("str"))) {
      tmp = c10::parseDispatchKey(py::cast<std::string>(src));
      value = &tmp;
      return true;
    }
    return false;
  }

  static handle cast(
      c10::DispatchKey src,
      return_value_policy policy,
      handle parent) {
    return base::cast(src, policy, parent);
  }
};
```

`c10::DispatchKey` 用 `py::enum_` 绑定过（`torch._C.DispatchKey`），所以默认的 `type_caster_base` 能处理枚举实例。这个特化在它之上加了"也接受字符串"：`base::load` 失败就把 `str` 解析成枚举值存进 `tmp`，`value = &tmp`（`type_caster_base` 的 `value` 是 `void*`，指向 C++ 对象）。这是一个"继承默认行为再扩展"的 caster 写法，本文 mini-c10 一节会照着它写一个 `Tensor` 的 caster。

| C++ 类型 | Python 侧对象 | `load`（Python → C++） | 转出的值存在哪 | `cast`（C++ → Python） |
|---|---|---|---|---|
| `at::Tensor` | `torch.Tensor`（`THPVariable`，含子类） | `THPVariable_Check` 后拷贝 `cdata` 句柄，C++ 计数 +1 | `value` 成员，一个 `at::Tensor` | `THPVariable_Wrap`：已有包装对象就返回同一个，没有才新建 |
| `at::Device` | `torch.device`（`THPDevice`） | `THPDevice_Check` 后读 `device` 字段 | `value` 成员，按值拷贝 | `THPDevice_New`：每次新建一个对象 |
| `at::ScalarType` | `torch.dtype`（`THPDtype`） | `THPDtype_Check` 后读 `scalar_type` 字段 | `value` 成员，按值拷贝 | `Py_NewRef(getTHPDtype(src))`：全局单例加一个引用 |
| `at::IntArrayRef` | `tuple` 或 `list`，元素是 `int` 或 `Tensor` | 逐元素读进 `v_value` | `value` 是视图，指向 caster 自带的 `v_value` | `THPUtils_packInt64Array`：新建一个 `tuple` |
| `c10::DispatchKey` | `torch._C.DispatchKey` 枚举实例，或 `str` | 先 `base::load`，失败再 `parseDispatchKey` | `value` 是指针，指向枚举实例里的 C++ 对象或 caster 自带的 `tmp` | `base::cast`：按 `py::enum_` 的方式包装 |

Table: pybind.h 里五个 caster 的对照

前四行的 Python 侧对象都是 C API 定义的类型，pybind11 不认识，所以 `load` 全是"类型检查 + 按结构体字段读取"。第四列是写 caster 时要先想清楚的事：转出的值只能住在 caster 对象里，视图和指针类型（后两行）还要另备一个成员当存储。

`c10::Scalar`、`c10::SymInt` 等的 caster 也在这个文件里，模式相同，只是 `load` 里要区分 Python 的 `int`/`float`/`bool`/`complex` 和 `torch.SymInt`。

## 八、回答核心问题：一次 `torch.ops.myops.op(t)` 的完整路径

这一章走的路径是：用户在 Python 里调用一个自定义算子 `torch.ops.myops.scale(t, 2.0)`，它由 `TORCH_LIBRARY(myops, m) { m.def("scale(Tensor x, float alpha) -> Tensor"); }` 定义、`TORCH_LIBRARY_IMPL(myops, CPU, m)` 注册（[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)）。

### 1. Python 侧：`torch.ops.myops.scale` 是什么

`torch/_ops.py`：`torch.ops.myops` 是一个 `_OpNamespace`，第一次访问 `.scale` 走 `__getattr__`：

```python title="_OpNamespace.__getattr__：第一次访问时构造 OpOverloadPacket"
    def __getattr__(self, op_name: str) -> OpOverloadPacket:
        # ...
        namespace_name = self.name
        qualified_op_name = f"{namespace_name}::{op_name}"
        module_name = self.__module__ + "." + namespace_name

        try:
            op, overload_names = _get_packet(qualified_op_name, module_name)
            # ...
        opoverloadpacket = OpOverloadPacket(
            qualified_op_name, op_name, op, overload_names
        )
        # cache the opoverloadpacket to ensure that each op corresponds to
        # a unique OpOverloadPacket object
        setattr(self, op_name, opoverloadpacket)
        # ...
        return opoverloadpacket


def _get_packet(qualname, op_module):
    op, overload_names = torch._C._jit_get_operation(qualname)
    # ...
    return op, overload_names
```

`torch._C._jit_get_operation` 是 3.4 节看过的那个 pybind11 绑定（`torch/csrc/jit/python/init.cpp`）：查 `"myops::scale"` 的所有重载，返回一个 `py::cpp_function` 对象——一个包着 C++ lambda 的 Python 函数。`OpOverloadPacket.__call__` 最终就是 `return self._op(*args, **kwargs)`。

### 2. 进入 C++：pybind11 胶水层（持 GIL）

调用 `self._op(t, 2.0)` 时，CPython 调用 `py::cpp_function` 生成的 C API 函数。这个函数的参数签名是 `(const py::args& args, const py::kwargs& kwargs)`，所以 pybind11 做的类型转换只是把 `args` 元组和 `kwargs` 字典包成 `py::args`/`py::kwargs`（`py::object` 子类，各 `Py_INCREF` 一次）。**此时持有 GIL**。lambda 体：

```cpp title="pybind11 胶水 lambda 的函数体"
                ToIValueAllowNumbersAsTensors g(allow_numbers_as_tensors);
                return _get_operation_for_overload_or_packet(
                    sortedOps, symbol, args, kwargs, false);
```

`_get_operation_for_overload_or_packet`（`pybind_utils.cpp`）先看要不要走 `__torch_function__`：

```cpp title="_get_operation_for_overload_or_packet：先查 __torch_function__"
  std::string ns = symbol.ns().toUnqualString();
  std::string method_name = symbol.toUnqualString();
  std::string overload_name = operations[0]->schema().overload_name();
  auto res = _maybe_handle_torch_function(
      ns, method_name, overload_name, is_overload, args, kwargs);
  auto torch_function_called = res.has_value();
  return torch_function_called
      ? *res
      : invokeOperatorFromPython(operations, args, kwargs, dk);
```

`_maybe_handle_torch_function` 用 2.2 节看过的 `PyTuple_GetItem`（borrowed）扫一遍参数，看有没有定义了 `__torch_function__` 的 Tensor 子类。`t` 是普通 tensor，没有，进入 `invokeOperatorFromPython`。

### 3. Python 对象 → `IValue`（持 GIL，第一次和第二次类型转换）

`invokeOperatorFromPython` → `getOpWithStack` → `createStackForSchema(op->schema(), args, kwargs, std::nullopt)`。这个函数（`pybind_utils.h`）按 schema 逐个参数转换：

```cpp title="createStackForSchema：按 schema 逐个参数转 IValue"
  // First push all positional args.
  for (const auto& arg : args) {
    // ...
    // Use the type information from the schema to convert the PyObject.
    push(stack, argumentToIValue(schema, stack.size(), arg));
    arg_idx++;
  }
  // Now for every remaining non-positional argument in the schema, look for it
  // in the kwargs dict and push it if found, or use its default value if it
  // has one.
  // ...
```

`argumentToIValue` → `toIValue(obj, argument.real_type(), ...)`，对 `Tensor` 类型的参数（`pybind_utils.cpp`）：

```cpp title="toIValue 对 TensorType 参数的分支"
IValue toIValue(py::handle obj, const TypePtr& type, std::optional<int32_t> N) {
  switch (type->kind()) {
    case TypeKind::TensorType: {
      if (obj.ptr() == Py_None) {
        // None gets converted to undefined Tensors
        return autograd::Variable();
      }
      if (THPVariable_Check(obj.ptr())) {
        auto var = py::cast<autograd::Variable>(obj);
        guardAgainstNamedTensor<autograd::Variable>(var);
        return var;
      } else {
        // ...（allow_numbers_as_tensors 时把 Python 数字包成 0 维 tensor）
```

`py::cast<autograd::Variable>(obj)` 走 7.1 节的 `type_caster<at::Tensor>::load` → `THPVariable_Unpack`，得到局部变量 `var`（**第一次类型转换：`PyObject*` → `at::Tensor`**，C++ 计数 +1）。`return var;` 把 `at::Tensor` 隐式转成 `IValue`（**第二次类型转换**）：`aten/src/ATen/core/ivalue.h`

```cpp title="IValue(at::TensorBase)：Tensor 到 IValue 的构造"
  IValue(at::TensorBase t) : tag(Tag::Tensor) {
    new (&payload.as_tensor) at::Tensor(std::move(t));
  }
```

按值接收再 `std::move` 进 payload（[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)的 sink 参数模式）。`return var;` 里 `var` 是局部变量：C++20 起（P1825，主流编译器也把它当作缺陷修复回溯应用）返回语句会对它做隐式移动，直接搬进 `IValue`；若按 C++17 的旧规则则是拷贝一次（+1）再析构 `var`（-1）。两种情况的净效果相同：这一步结束时 `TensorImpl` 的 C++ 计数是 2。1 → 2 发生在前面的转换 1：`py::cast` 里 caster 执行 `value = THPVariable_Unpack(obj)`，拷贝出这个 `at::Tensor`（随后移进 `var`），这一刻**触发 6.2 节的 1 → 2 钩子，`Py_INCREF(t)`**。`alpha` 那个 `2.0` 走 `toIValue` 的 `FloatType` 分支变成 `IValue(double)`。

现在 `stack` 是 `std::vector<IValue>{Tensor, 2.0}`。

### 4. 释放 GIL，进 Dispatcher（第三次类型转换）

```cpp title="invokeOperatorFromPython 里放 GIL 调 dispatcher"
  {
    pybind11::gil_scoped_release no_gil_guard;
    if (dk) {
      found_op->getOperationForDispatchKey (*dk)(stack);
    } else {
      found_op->getOperation()(stack);
    }
  }
```

`getOperation()` 返回的是 JIT `Operator` 的 boxed 调用函数，内部走 `Dispatcher::callBoxed` → 按 `t` 的 dispatch key 找到 CPU kernel → `KernelFunction` 的 boxed 路径（[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)）把 `IValue` **解包**成 `const at::Tensor&` 和 `double`（**第三次类型转换：`IValue` → `const Tensor&`**，这里是引用，不改计数），调用用户写的 `at::Tensor scale_cpu(const at::Tensor& x, double alpha)`。kernel 返回一个新 `at::Tensor`（计数 1，没有 Python 对象），boxed 路径先把输入参数从 `stack` 里弹掉，再把它包成 `IValue` 推回 `stack`（**第四次类型转换**）。

输入 `IValue` 析构时 `TensorImpl` 的 C++ 计数从 2 回到 1——**触发 2 → 1 钩子，`decref_pyobject`**。注意此刻 GIL 已经释放，所以 4.3 节 `ConcretePyInterpreterVTable::decref` 里那个 `gil_scoped_acquire` 在这里真的会执行：短暂拿回 GIL、`Py_DECREF(t)`、放掉。这就是"释放后不能碰 PyObject"和"计数钩子要碰 PyObject"之间的调和方式，也是一个真实的性能考量点——如果 kernel 内部反复拷贝/销毁输入 tensor 的句柄使计数在 1 和 2 之间来回跳，每次都要争一次 GIL。实践中 kernel 拿到的是 `const Tensor&`，通常不会这样。

### 5. 拿回 GIL，`IValue` → Python 对象（第五次类型转换）

`no_gil_guard` 析构，`PyEval_RestoreThread`。然后：

```cpp title="createPyObjectForStack：返回值转回 Python"
  return createPyObjectForStack(std::move(stack));
```

→ `toPyObject(std::move(stack[0]))`（`pybind_utils.cpp`）：

```cpp title="toPyObject：IValue 到 py::object"
py::object toPyObject(IValue ivalue) {
  if (ivalue.isNone()) {
    return py::none();
  } else if (ivalue.isTensor()) {
    auto tensor = std::move(ivalue).toTensor();
    if (tensor.unsafeGetTensorImpl()->is_wrapped_number()) {
      // ...（把"从 Python 数字包出来的 0 维 tensor"还原成 Python 数字）
    } else {
      return py::cast(std::move(tensor));
    }
  }
  // ...
```

`std::move(ivalue).toTensor()` 用右值重载把 `Tensor` 从 `IValue` 里搬出来（计数不变，仍是 1）。`py::cast(std::move(tensor))` → `type_caster<at::Tensor>::cast`——注意它的签名是 `cast(const at::Tensor& src, ...)`，所以这里的 `std::move` 并不会真的移动——→ `THPVariable_Wrap(src)` → `THPVariable_WrapWithType`。接下来的计数变化：

1. `pyobj_slot->load_pyobj()` 为空（新 tensor 没有 Python 对象），`tp_alloc` 一个 `THPVariable`（Python 计数 1），placement new **拷贝**构造 `cdata`：C++ 计数 1 → 2。此时 `pyobj_slot_` 还是空、`kHasPyObject` 还没设，所以**不**触发 1 → 2 钩子。
2. `is_uniquely_owned()` 为假（计数是 2），走 `init_once`：CAS 把新对象存进 slot；然后在设置 `kHasPyObject` 位的循环里发现 `refcount(combined) > 1`，先 `Py_INCREF(obj)`（Python 计数 1 → 2）——这一步是为了在"计数 ≥ 2 时 C++ 侧持有一个 Python 引用"这个不变量生效前把账做平。
3. `THPVariable_WrapWithType` 返回 `obj`（new reference），`py::cast` 把它包成 `py::object`。
4. `toPyObject` 返回时局部变量 `tensor` 析构：C++ 计数 2 → 1，此时 `kHasPyObject` 已设，触发 2 → 1 钩子，`Py_DECREF`（Python 计数 2 → 1）。

最终：C++ 计数 1（只有 `cdata`），Python 计数 1（只有即将交给解释器的那个 new reference），`kHasPyObject` 已设。如果调用的是 `THPVariable_Wrap(at::TensorBase&&)` 那个右值重载（`wrap_outputs.h` 里对临时 tensor 就是这样），`cdata` 由移动构造，C++ 计数保持 1，`is_uniquely_owned()` 为真，走非原子的 `init_fresh_nonatomic`，上面第 2、4 步都不会发生——结果相同，少两次原子操作和一对 `Py_INCREF/DECREF`。

最后 pybind11 从 lambda 拿到 `py::object`，`pyobject_caster::cast` 对它 `inc_ref()` 后把 `PyObject*` 交给解释器，临时的 `py::object` 随即析构、`dec_ref()`（Python 计数 1 → 2 → 1），Python 端的 `y = torch.ops.myops.scale(t, 2.0)` 得到一个全新的 `torch.Tensor`。

### 6. 汇总

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：一次 torch.ops 调用的汇总：从 pybind11 胶水到 kernel，标出每处引用计数与 GIL 的变化
flowchart TD
    A["<b>Python: torch.ops.myops.scale(t, 2.0)</b><br/>GIL: 持有"] --> B["<b>pybind11 cpp_function 胶水</b><br/>args/kwargs → py::args/py::kwargs（Py_INCREF）"]
    B --> C["<b>_maybe_handle_torch_function</b><br/>扫描 __torch_function__（borrowed 引用）"]
    C --> D["<b>createStackForSchema → toIValue</b><br/>• 转换 1：PyObject* → at::Tensor（type_caster::load / THPVariable_Unpack，C++ 计数 1→2，Py_INCREF）<br/>• 转换 2：at::Tensor → IValue"]
    D --> E["<b>gil_scoped_release</b><br/>GIL: 释放"]
    E --> F["<b>Dispatcher::callBoxed → KernelFunction boxed 路径</b><br/>• 转换 3：IValue → const Tensor&（引用，不改计数）<br/>• kernel 运行，产出新 Tensor<br/>• 输入 IValue 出栈，C++ 计数 2→1 → decref_pyobject：临时 gil_scoped_acquire，Py_DECREF(t)<br/>• 转换 4：Tensor → IValue 压栈"]
    F --> G["<b>gil_scoped_release 析构</b><br/>GIL: 重新持有"]
    G --> H["<b>createPyObjectForStack → toPyObject</b><br/>转换 5：IValue → Tensor → PyObject*（type_caster::cast / THPVariable_Wrap：tp_alloc + placement new cdata，设 kHasPyObject）"]
    H --> I["<b>返回 py::object 给解释器</b><br/>Python: y 得到新 torch.Tensor"]
```

{% include anim.html name="cpp-pybind11-python-c-api-and-abi-op-trip-steps" title="一次 torch.ops.myops.scale(t, 2.0) 的逐步演示：GIL 在 M、W 两个线程间的交接，t 与 y 的 C++ 计数、kHasPyObject、Python 计数，IValue 栈的内容" %}

回答核心问题：

| 问题 | 答案 |
|---|---|
| 几次类型转换 | 输入 `t`：3 次（`PyObject*` → `at::Tensor` → `IValue` → `const at::Tensor&`）；输出：2 次（`at::Tensor` → `IValue` → `PyObject*`）。全部是句柄级操作，没有任何数据拷贝。 |
| 输入 `t` 的 `TensorImpl` C++ 计数 | 1 → 2（进栈）→ 1（出栈）。`toIValue` 里按编译器是否隐式移动，可能多一次瞬时的 +1/-1。 |
| 输入 `t` 的 Python 计数 | 用户可见的不变；由 1 → 2 / 2 → 1 钩子引起一次 `Py_INCREF` 和一次 `Py_DECREF`（后者发生在无 GIL 区间，内部临时拿 GIL）。`py::args` 元组本身也被 `Py_INCREF/DECREF` 一次。 |
| 输出的 C++ 计数 | kernel 返回时 1<br/>进 `IValue`、出 `IValue` 靠移动不变<br/>`THPVariable_Wrap` 拷进 `cdata` 后瞬时 2，局部变量析构后回到 1。 |
| GIL 状态 | 参数解析持有<br/>kernel 执行期间释放<br/>输出转换持有。钩子需要时临时获取。 |

Table: 一次算子调用穿过边界的汇总

这条路径和 `torch.add(t, 1)` 这类原生算子的路径（`PythonArgParser` → `dispatch_add` → `THPVariable_Wrap`）在结构上完全一样，只是原生算子不经过 `IValue`，用 `PythonArgs::tensor(i)` 直接把 `PyObject*` 变成 `at::Tensor` 再走 unboxed 调用——少两次转换，这是 5.2 节说的性能理由之一。

> [!NOTE] 与 Java 对照：同一次调用换成 JNI
> 把它写成 `native long nativeScale(Tensor t, double s)`：`t` 以 `jobject` 进来，是一个 local reference，方法返回即失效，要留到返回之后得 `NewGlobalRef`；取出 C++ 张量是 `GetLongField` 读 `nativeHandle` 再 cast；结果还回 Java 要么 `NewObject` 构造一个包装对象，要么只返回一个 `long`。步骤与上面五次转换大体对应，区别有两点：JNI 的每一步都是手写的显式函数调用，pybind11 和 `IValue` 把它们收进了模板与 schema；JNI 没有 GIL 要交接，kernel 运行期间其他 Java 线程本来就不受影响。

## 九、`TORCH_LIBRARY` 还是 pybind11：vLLM 的选择，以及 libtorch stable ABI 的现状

写一个自定义算子的 `.so`，有两种方式把它暴露给 Python：

- **pybind11**：`PYBIND11_MODULE(my_ext, m) { m.def("scale", &scale_cpu); }`，Python 侧 `import my_ext; my_ext.scale(t, 2.0)`。
- **`TORCH_LIBRARY`**：`TORCH_LIBRARY(myops, m) { m.def("scale(Tensor x, float alpha) -> Tensor"); }` + `TORCH_LIBRARY_IMPL`，Python 侧 `torch.ops.myops.scale(t, 2.0)`。

前者是"写了一个 Python 函数，恰好用 C++ 实现"；后者是"向 PyTorch 的算子表登记了一个算子"。第八章走的是后者的调用路径。vLLM 全部使用后者，`csrc/torch_bindings.cpp` 是它的主注册文件（`csrc/moe/torch_bindings.cpp`、`csrc/cpu/torch_bindings.cpp` 等是同一写法的分册）。

### 1. vLLM `csrc/torch_bindings.cpp`：只注册，不定义 Python 函数

v0.15.0 的 `csrc/torch_bindings.cpp` 有八百多行，全部是 `def`/`impl` 对，没有一个 Python 类型（删节）：

```cpp title="vLLM csrc/torch_bindings.cpp：全是 def/impl 对"
#include "cache.h"
#include "cuda_utils.h"
#include "ops.h"
#include "core/registration.h"

#include <torch/library.h>
#include <torch/version.h>

// Note on op signatures:
// The X_meta signatures are for the meta functions corresponding to op X.
// They must be kept in sync with the signature for X. Generally, only
// functions that return Tensors require a meta function.
// ...

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  // vLLM custom ops
  // ...
  // Activation ops
  // Activation function used in SwiGLU.
  ops.def("silu_and_mul(Tensor! result, Tensor input) -> ()");
  ops.impl("silu_and_mul", torch::kCUDA, &silu_and_mul);
  // ...
  // Layernorm
  // Apply Root Mean Square (RMS) Normalization to the input tensor.
  ops.def(
      "rms_norm(Tensor! result, Tensor input, Tensor weight, float epsilon) -> "
      "()");
  ops.impl("rms_norm", torch::kCUDA, &rms_norm);
  // ...
}

TORCH_LIBRARY_EXPAND(CONCAT(TORCH_EXTENSION_NAME, _cache_ops), cache_ops) {
  // ...
}

TORCH_LIBRARY_EXPAND(CONCAT(TORCH_EXTENSION_NAME, _cuda_utils), cuda_utils) {
  // ...
}

TORCH_LIBRARY_EXPAND(CONCAT(TORCH_EXTENSION_NAME, _custom_ar), custom_ar) {
  // ...
#ifdef USE_ROCM
  // Quick Reduce all-reduce kernels
  custom_ar.def(
      "qr_all_reduce(int fa, Tensor inp, Tensor out, int quant_level, bool "
      "cast_bf2half) -> ()");
  custom_ar.impl("qr_all_reduce", torch::kCUDA, &qr_all_reduce);
  // ...
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
```

`TORCH_LIBRARY_EXPAND` 是 `csrc/core/registration.h` 里对 `TORCH_LIBRARY` 的一层薄包装——`#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)`——存在的唯一目的是让 `NAME` 可以是一个宏（`TORCH_EXTENSION_NAME`，由构建系统 `-D` 进来，11.1 节）而不必是字面 token：宏参数在传给下一层宏之前会先展开。`CONCAT(TORCH_EXTENSION_NAME, _cache_ops)` 同理，拼出 `_C_cache_ops` 这样的命名空间。

`csrc/ops.h` 是这些函数的 C++ 声明，全是普通签名，没有任何 Python 类型：

```cpp title="vLLM csrc/ops.h：普通 C++ 声明"
void rms_norm(torch::Tensor& out, torch::Tensor& input, torch::Tensor& weight,
              double epsilon);

void silu_and_mul(torch::Tensor& out, torch::Tensor& input);
// ...
```

Python 侧 `vllm/_custom_ops.py` 通过 `torch.ops._C` 调用：

```python title="vllm/_custom_ops.py：通过 torch.ops._C 调用"
current_platform.import_kernels()   # import vllm._C、vllm._moe_C，只为触发静态注册

# layer norm ops
def rms_norm(
    out: torch.Tensor, input: torch.Tensor, weight: torch.Tensor, epsilon: float
) -> None:
    torch.ops._C.rms_norm(out, input, weight, epsilon)
```

`import vllm._C` 这一步只做一件事：`dlopen` 那个 `.so`，让 `TORCH_LIBRARY` 宏生成的静态对象（[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)）在加载时把 schema 和 kernel 登记进 Dispatcher。`REGISTER_EXTENSION` 提供的空模块（3.1 节）从来没有被访问过任何属性。

### 2. 为什么 vLLM 选 `TORCH_LIBRARY`

| 维度 | pybind11 直接绑定 | `TORCH_LIBRARY` |
|---|---|---|
| 调用路径 | Python → 胶水 → C++ 函数 | Python → `torch.ops` → Dispatcher → kernel |
| `torch.compile` / FX 图 | 图里是一个不透明的 Python 调用，无法被 trace，会导致 graph break | 图里是一个有 schema 的算子节点，可以 trace、可以注册 `register_fake` 给 Meta/Fake 推断 |
| Autograd | 需要自己写 `torch.autograd.Function` 包一层 | 可以 `TORCH_LIBRARY_IMPL(ns, Autograd, m)` 注册反向 |
| 多后端 | 一个函数自己 `if (x.is_cuda())` | 按 DispatchKey 分别注册 CPU/CUDA/Meta，Dispatcher 选 |
| 别名/可变性 | 无声明 | schema 里 `Tensor!`、`Tensor(a!)` 告诉编译器和 autograd 谁被修改 |
| 类型转换 | pybind11 `type_caster`（`torch/csrc/utils/pybind.h`） | schema 驱动的 `toIValue`/`toPyObject`，用同一套 `THPVariable_Wrap/Unpack` |
| 无 Python 环境 | 不可用（依赖 `libtorch_python.so`） | 可用（TorchScript、AOTInductor、纯 C++ 部署都能调 `torch.ops` 里的算子） |
| 绑定代码量 | 每个函数一行 `m.def` | 每个函数一行 `def` + 一行 `impl`，外加 schema 字符串 |

Table: pybind11 直接绑定与 TORCH_LIBRARY 的对比

对 vLLM 这种要被 `torch.compile` 整图编译、要做 CUDA graph 捕获、要给融合 pass（`vllm/compilation/activation_quant_fusion.py` 里 `SILU_MUL_OP = torch.ops._C.silu_and_mul.default` 就是直接按算子匹配图节点）的推理引擎，第二列的每一项都是必需的。pybind11 直接绑定更适合"不进计算图的工具函数"——查询设备属性、初始化通信、管理句柄之类。

反过来，`TORCH_LIBRARY` 的成本是**每个算子都必须能用 schema 类型表达**（第八章看到的 `Tensor`、`int`、`float`、`Tensor?`、`int[]`……），自定义 C++ 结构体传不过去。vLLM 用 `int64_t` 的 `fptr_t` 传裸指针句柄（`ops.h` 里 `using fptr_t = int64_t;`）、把自定义的 `ScalarType`（`csrc/core/scalar_type.hpp`，能表示 4 bit 带 bias 的量化类型）编码成一个 `int64_t` 的 id 在 schema 里以 `int b_type` 传递，Python 侧 `vllm/scalar_type.py` 维护一份并行实现（注释写着 "should be kept in sync until the inductor fully supports custom C++ classes"）来绕开这个限制。

### 3. libtorch stable ABI：PyTorch `torch/csrc/stable/` 的现状（vLLM 0.15 尚未使用）

第十、十一章会讲，用 `TORCH_LIBRARY` 或 pybind11 写的扩展都直接链接 `libtorch_cpu.so`/`libc10.so` 的 C++ 符号，因此**必须和运行时的 PyTorch 是同一版本、同一编译器、同一 C++ ABI**编出来的。对 vLLM 这种每个版本要钉死一个 PyTorch 版本（v0.15.0 的 `CMakeLists.txt` 里 `set(TORCH_SUPPORTED_VERSION_CUDA "2.9.1")`，版本不等就 `message(WARNING ...)`）、还要为多个 CUDA 版本各发一个 wheel 的项目，这是一个真实的发布成本。

PyTorch 2.9 之后开始提供一层 **libtorch stable ABI**，v2.10.0 源码树里在 `torch/csrc/stable/`：

```text title="torch/csrc/stable/ 的目录结构"
torch/csrc/stable/
├── library.h                 # STABLE_TORCH_LIBRARY / _IMPL / _FRAGMENT、TORCH_BOX
├── tensor.h, tensor_struct.h, tensor_inl.h   # torch::stable::Tensor
├── device.h, device_struct.h, device_inl.h   # torch::stable::Device
├── accelerator.h             # torch::stable::accelerator::DeviceGuard、getCurrentStream
├── ops.h                     # torch::stable::empty_like、from_blob 等少量算子
├── stableivalue_conversions.h# StableIValue（uint64_t）<-> C++ 类型
├── macros.h
├── version.h                 # TORCH_TARGET_VERSION / TORCH_FEATURE_VERSION
└── c/shim.h                  # 新增的 C 接口（老的在 torch/csrc/inductor/aoti_torch/c/shim.h）
torch/headeronly/             # 完全不依赖 libtorch 的 header-only 部分：ScalarType、Half、BFloat16、STD_TORCH_CHECK……
```

它的原理写在 `torch/csrc/inductor/aoti_torch/c/shim.h` 文件头：

```cpp title="aoti_torch/c/shim.h 文件头：stable C API 的原理"
// This header defines a stable C API for certain ATen functionality in
// libtorch. The AOTInductor compiled model.so will only refer to this header
// instead of other headers from aten/c10, which means it will NOT be able to
// directly use any data structures or call functions from libtorch.
//
// What problems are we trying to solve here?  Direct use of aten/c10 APIs
// means use of C++ APIs on a library that doesn't have any ABI compatibility
// guarantees.  However, we want model.so to remain usable across updates
// to the PyTorch C++ libraries, which requires a stable ABI.  By introducing
// a C shim layer, we can minimize the surface that will cause breakage.
// ...
// The general guidelines for the C API:
//
//  - No exceptions, return an explicit error code to be checked at call site
//  - Only pointers (AtenTensorHandle counts), integers and floats in headers
```

**C++ ABI 不稳定，C ABI 稳定，所以在两者之间放一层 `extern "C"` 的函数（`aoti_torch_*`），扩展只调这层 C 函数，PyTorch 升级时只要保证这些 C 函数的签名不变就行。** `torch::stable::Tensor` 是这层 C 接口上的一个 header-only C++ 包装（`torch/csrc/stable/tensor_struct.h`）：

```cpp title="torch::stable::Tensor：shared_ptr 包 C 句柄"
class Tensor {
 private:
  std::shared_ptr<AtenTensorOpaque> ath_;

 public:
  // ...
  explicit Tensor(AtenTensorHandle ath)
      : ath_(ath, [](AtenTensorHandle ath) {
          TORCH_ERROR_CODE_CHECK(aoti_torch_delete_tensor_object(ath));
        }) {}
  // ...
};
```

它不再是 `intrusive_ptr<TensorImpl>`——因为 `TensorImpl` 的布局属于不稳定的 C++ ABI——而是一个 `shared_ptr` 包着不透明句柄 `AtenTensorHandle`，删除器调 C 函数 `aoti_torch_delete_tensor_object`。取 `sizes()`、`data_ptr()`、`device()` 都变成一次 C 函数调用。这是[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)里 RAII 的又一次应用：用 `shared_ptr` 的自定义删除器把一个 C 句柄变成值语义的 C++ 对象。

> [!NOTE] 与 Java 对照：JNI 天生就是那层稳定的 C 接口
> `AtenTensorHandle` 加一组 `aoti_torch_*` 函数，和 `jobject` 加 `JNIEnv` 函数表是同一种设计：调用方只拿不透明句柄，所有访问都经过一张签名不变的 C 函数表，表后面的实现和对象布局可以随版本更换。JVM 从一开始就只给 native 代码这一个入口，所以同一个 JNI 库通常能跨多个 JDK 版本使用；PyTorch 先有的是直接暴露 C++ 类型的 `TORCH_LIBRARY`，stable ABI 是事后在它旁边补的一层，CPython 的 limited API（第十章的 `abi3`）也是同样的补法。

注册宏 `STABLE_TORCH_LIBRARY` 的展开和[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)的 `TORCH_LIBRARY` 同构——一个静态对象的构造函数在加载时运行——只是构造函数体里调的是 C 函数 `aoti_torch_library_init_def`（`torch/csrc/stable/library.h`）：

```cpp title="StableLibrary 的构造函数：调 C 函数注册"
class StableLibrary final {
 private:
  TorchLibraryHandle lib_;
 public:
  StableLibrary(Kind kind, const char* ns, const char* k, const char* file, uint32_t line) {
    if (kind == Kind::IMPL) {
      aoti_torch_library_init_impl(ns, k, file, line, &lib_);
    } else if (kind == Kind::DEF) {
      aoti_torch_library_init_def(ns, file, line, &lib_);
    } else { // kind == FRAGMENT
      aoti_torch_library_init_fragment(ns, file, line, &lib_);
    }
  }
  // ...
  StableLibrary& impl(
      const char* name,
      void (*fn)(StableIValue*, uint64_t, uint64_t)) {
    // ...
  }
};
```

`impl` 接收的 kernel 签名是固定的 `void(StableIValue*, uint64_t, uint64_t)`——一个"boxed"函数：参数是一个 `uint64_t` 数组（`using StableIValue = uint64_t;`），每个 8 字节要么直接放 `int64_t`/`double`/`bool`，要么放一个句柄。用户写的是普通 C++ 签名的函数，`TORCH_BOX(&fn)` 宏用[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)的模板元编程（`infer_function_traits_t` 推出参数类型包，`unbox_to_tuple` 逐个转换，`std::apply` 调用）自动生成这个 boxed 包装。[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)讲的 boxed/unboxed 双路径，在 stable ABI 里只剩 boxed 一条。

PyTorch 源码树里自带一个用这套写的示例扩展 `test/cpp_extensions/libtorch_agnostic_2_9_extension/`，它的 `csrc/kernel.cpp` 是 9.1 节 vLLM 写法的 stable 版本：

```cpp title="libtorch_agnostic_2_9_extension 的 kernel.cpp"
STABLE_TORCH_LIBRARY(libtorch_agnostic_2_9, m) {
  m.def("sgd_out_of_place(Tensor param, Tensor grad, float weight_decay, float lr, bool maximize) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(libtorch_agnostic_2_9, CPU, m) {
  m.impl("sgd_out_of_place", &boxed_sgd_out_of_place);   // 手写的 boxed 函数
}

Tensor identity(Tensor t) {
  return t;
}

STABLE_TORCH_LIBRARY_FRAGMENT(libtorch_agnostic_2_9, m) {
  m.def("identity(Tensor t) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(libtorch_agnostic_2_9, CUDA, m) {
  m.impl("identity", TORCH_BOX(&identity));              // 由 TORCH_BOX 生成 boxed 包装
}
```

这里的 `Tensor` 是 `torch::stable::Tensor`，不是 `at::Tensor`；同一个文件里切设备、取 stream 用的是 `torch::stable::accelerator::DeviceGuard guard(device_index);` 和 `torch::stable::accelerator::getCurrentStream(device_index)`——[《并发、内存模型、TLS 与守卫》](/cpp-concurrency-memory-model-tls-and-guards.html)的 `c10::cuda::CUDAGuard` 在这里变成了同样 RAII 形状、底下是 C 函数 `aoti_torch_create_device_guard` 的版本。

它的 `setup.py` 说明了想达到的效果：

```python title="libtorch_agnostic 扩展的 setup.py：TORCH_STABLE_ONLY 与目标版本"
    extra_compile_args = {
        "cxx": [
            "-fdiagnostics-color=always",
            "-DTORCH_STABLE_ONLY",
            "-DTORCH_TARGET_VERSION=0x0209000000000000",
        ],
    }
    # ...
        extension(
            "libtorch_agnostic_2_9._C",
            sources=sorted(str(s) for s in sources),
            py_limited_api=True,
            extra_compile_args=extra_compile_args,
```

`TORCH_TARGET_VERSION`（`torch/csrc/stable/version.h`）让头文件在编译期只暴露"2.9 时已经存在的 C 函数"，这样编出来的 `.so` 理论上能在 PyTorch ≥ 2.9 的任何版本上加载。

**v2.10.0 时点的现状：**

1. 这一层还很年轻，主要用户还是 PyTorch 自己的测试和 AOTInductor。vLLM v0.15.0 **没有**用它：`csrc/` 下全部是 `TORCH_LIBRARY_EXPAND` + `torch::Tensor&` 的经典写法，`CMakeLists.txt` 里没有 `TORCH_TARGET_VERSION`，wheel 仍然钉死一个 PyTorch 版本（`TORCH_SUPPORTED_VERSION_CUDA "2.9.1"`）。
2. 覆盖面有限。`torch/csrc/stable/ops.h` 里只有二十几个算子（`empty`、`empty_like`、`from_blob`、`copy_`、`fill_`、`matmul`、`sum`、`transpose`、`view`、`parallel_for` 等）；`torch::stable::Tensor` 只有元数据访问（`sizes`、`strides`、`scalar_type`、`device`……）和 `data_ptr`/`mutable_data_ptr`，kernel 主要还是拿裸指针自己算。这对 vLLM 这种"全部是自己写的 CUDA kernel"的项目原则上够用，对需要在 C++ 里大量调用 ATen 算子的扩展还不够。
3. 有一个编译期开关 `TORCH_STABLE_ONLY`：定义了它之后，`include` 任何非 stable 头文件会直接报错（`aten/src/ATen/core/TensorBase.h` 开头 `#ifdef TORCH_STABLE_ONLY #error ...`；`setup.py` 的 `build_ext._wrap_headers_with_macro` 在打包时给所有非 stable 头文件包上 `#if !defined(TORCH_STABLE_ONLY) && !defined(TORCH_TARGET_VERSION)` 守卫，`torch/headeronly/`、`torch/csrc/stable/` 和 shim 头除外）。这是给扩展作者的"编译期 lint"：保证你没有偷用不稳定的东西。上面的示例扩展两个宏都定义了。
4. 它和 Python 的 stable ABI（`abi3`，10.5 节）是两个独立的东西。上面的示例扩展两者都用（`py_limited_api=True`）；vLLM 只用了后者：`define_extension_target(... USE_SABI 3 ...)` 让 `.so` 只用 CPython 的 limited API，产物叫 `vllm/_C.abi3.so`。前者解决"换 PyTorch 版本不用重编"，后者解决"换 Python 小版本不用重编"。

PyTorch 2.x 中的变化：`torch/csrc/stable/` 和 `torch/headeronly/` 是 2.9 前后才出现的目录，`STABLE_TORCH_LIBRARY`、`TORCH_BOX`、`TORCH_TARGET_VERSION` 在更早的 2.x 版本里都不存在。读 2.9 之前的扩展代码只会看到 `TORCH_LIBRARY` 这一条路。

## 十、ABI：name mangling、`_GLIBCXX_USE_CXX11_ABI`、`GLIBCXX_3.4.x` 与 manylinux

前面所有内容都建立在一个前提上：扩展 `.so` 里对 `THPVariable_Wrap`、`c10::Error::Error`、`at::empty` 的调用，在加载时能找到 `libtorch_python.so`/`libc10.so`/`libtorch_cpu.so` 里对应的符号，而且**双方对这些符号背后的类型布局、调用约定的理解一致**。这就是 ABI（Application Binary Interface）。C++ 没有统一的二进制格式标准：ABI 由编译器、标准库、编译选项三者共同决定，任何一个不一致都可能导致加载失败或更糟的静默错误。

「类型布局编进机器码」用一个玩具例子看得最清楚。假设库的头文件里有一个类，访问函数写在类定义里（这样的成员函数隐式 `inline`），库的两个版本只差一个字段：

```cpp title="玩具例子：库的 v1 与 v2 里同一个类"
// v1：编扩展时用的头文件
struct TensorImpl {
  int64_t numel_;                                 // 偏移 0
  int64_t* strides_;                              // 偏移 8
  int64_t* strides() const { return strides_; }   // 内联
};

// v2：库升级后，中间加了一个字段
struct TensorImpl {
  int64_t numel_;                                 // 偏移 0
  int64_t version_;                               // 偏移 8（新加）
  int64_t* strides_;                              // 偏移 16
  int64_t* strides() const { return strides_; }
};
```

扩展里写一个 `int64_t* ext_get(const TensorImpl* t) { return t->strides(); }`，按 v1 的头文件编译。用 Apple clang 14 在 x86-64 上 `-O2` 编出的函数体只有两条指令：

```text title="clang++ -O2 -S 的输出（节选）"
movq	8(%rdi), %rax
retq
```

`%rdi` 里是 `t` 的地址，第一条指令从「`t` + 8」读 8 个字节当作返回值。`.so` 里没有 `strides_` 这个名字，只有数字 8。扩展装到 v2 的库上：

![内联访问把字段偏移编进扩展；调库导出的函数则偏移留在库里](/img/in-post/cpp-pybind11-python-c-api-and-abi-offset-baked.svg)

**说明**：

- **上半**：扩展里的指令仍读偏移 8，在 v2 的对象里那是 `version_`。读出来的整数被当成指针用，结果是垃圾数据或段错误。这里没有一个符号变了，链接和加载都不报错；
- **下半**：访问不内联，而是调用库导出的函数 `get_strides(h)`，偏移 16 写在库自己的机器码里，库升级时跟着一起重编。扩展只记函数名，库只要保留这个函数、参数不变，旧扩展照样能用。代价是每次访问多一次函数调用；
- 下半就是 libtorch stable ABI 的做法（[第九章第 3 节](#3-libtorch-stable-abipytorch-torchcsrcstable-的现状vllm-015-尚未使用)）：`torch::stable::Tensor` 只持有不透明句柄 `AtenTensorHandle`，取步长调 C 函数 `aoti_torch_get_strides`。

除了字段偏移，`sizeof`、虚函数表里的槽位、内联函数的整个函数体也都这样编进调用方。符号名是另一半，见下面第 1 节。

> [!NOTE] 与 Java 对照：class 文件按名字链接，.so 把布局编进了机器码
> class 文件的格式由 JVM 规范统一规定，旧版本编译出的 `.class` 能在更新的 JVM 上加载（反过来不行，会报 `UnsupportedClassVersionError`）；调用方只记着"类名 + 方法名 + 描述符"，字段偏移、对象大小是 JVM 在加载时现算的，所以被依赖的类加一个私有字段，调用方不用重编。C++ 调用方的机器码里已经写死了 `sizeof`、成员偏移和内联进来的函数体，符号名里还编着参数类型的全名——被依赖的库改了其中任何一样，旧的 `.so` 轻则找不到符号，重则照常加载、按错误的偏移读写内存。

### 1. Name mangling：类型信息编进符号名

[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)的「Name mangling：符号名为什么长得像乱码」一节讲过基本规则。这里关注它和 ABI 的关系：**C++ 把参数类型编进符号名，所以同一个函数如果参数类型的"名字"变了，符号就变了，链接就对不上。** 用 macOS 上的 `c++filt` 看两个 PyTorch 里真实会出现的符号：

```bash title="c++filt 还原两个 c10::Error 构造函数符号"
$ echo _ZN3c105ErrorC1ENS_14SourceLocationESs | c++filt
c10::Error::Error(c10::SourceLocation, std::string)

$ echo _ZN3c105ErrorC1ENS_14SourceLocationENSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE | c++filt
c10::Error::Error(c10::SourceLocation, std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>)
```

这是 `c10/util/Exception.h` 里同一个构造函数 `Error(SourceLocation source_location, std::string msg);` 在 libstdc++ 两种 ABI 下的两个符号名。`Ss` 是 Itanium ABI 给 `std::string` 的缩写；`NSt7__cxx1112basic_string...E` 是完整拼出来的 `std::__cxx11::basic_string<char, ...>`。多出来的 `__cxx11` 就是下一小节的主题。

### 2. `_GLIBCXX_USE_CXX11_ABI`：libstdc++ 的双 ABI

GCC 5 为了让 `std::string` 和 `std::list` 符合 C++11 标准（`std::string` 不再允许写时复制 COW、`std::list::size()` 必须 O(1)），改变了这两个类的内存布局。为了不一夜之间破坏所有已编译的二进制，libstdc++ 引入了**双 ABI**：新布局的类放进一个 **inline namespace** `std::__cxx11` 里，旧布局的保留在 `std::`。宏 `_GLIBCXX_USE_CXX11_ABI` 控制用哪一套：

```cpp title="libstdc++ 双 ABI 的 inline namespace（示意）"
// libstdc++ 的做法（示意）
namespace std {
#if _GLIBCXX_USE_CXX11_ABI
inline namespace __cxx11 {
#endif
  template <...> class basic_string { /* SSO 布局，3 个指针大小 */ };
#if _GLIBCXX_USE_CXX11_ABI
}
#endif
}
```

`inline namespace` 是 C++11 的特性：`std::__cxx11::basic_string` 可以直接写成 `std::basic_string`，源码层面透明；但**符号名里带着 `__cxx11`**。于是：

- 用 `-D_GLIBCXX_USE_CXX11_ABI=1`（GCC 5 以后的默认值）编译的代码，所有含 `std::string` 参数的函数符号都带 `__cxx11`；
- 用 `-D_GLIBCXX_USE_CXX11_ABI=0` 编译的代码，符号里是 `Ss`。

两边各自内部一致，互相之间**任何一个跨 `.so` 边界、参数含 `std::string` 的函数都对不上**。表现就是加载时：

```text title="ABI 不匹配时的 ImportError：undefined symbol"
ImportError: .../my_ext.so: undefined symbol: _ZN3c105ErrorC2ENS_14SourceLocationENSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE
```

用 `c++filt` 一看，符号里有 `__cxx11`：扩展是新 ABI 编的，而它加载的 `libc10.so` 是旧 ABI 编的（导出的是 `Ss` 版本）。反过来 `undefined symbol: _ZN3c105ErrorC2ENS_14SourceLocationESs` 是扩展旧、库新。

**这是 PyTorch 扩展开发历史上最常见的 ABI 事故**，因为 PyTorch 的 Linux wheel 多年来一直用 `_GLIBCXX_USE_CXX11_ABI=0` 编译（为了兼容老的 manylinux 平台），而用户机器上的 g++ 默认是 `=1`。

PyTorch 2.x 中的变化（版本敏感，按官方发布说明和 v2.10.0 源码）：

- **≤ 2.5**：Linux pip wheel 全部 `_GLIBCXX_USE_CXX11_ABI=0`，libtorch 另有 pre-cxx11 和 cxx11 两个下载包。
- **2.6**：CUDA 12.6、aarch64、ROCm、XPU 的 wheel 切到 `=1`（同时切到 manylinux 2.28 构建平台），CPU 和 CUDA 11.8/12.4 wheel 仍是 `=0`；发布说明要求扩展作者"update these builds to use CXX_ABI=1 as well"。
- **2.7 起**：所有 Linux wheel 和 libtorch 都是 `=1`。
- **v2.10.0 源码树**：这个开关**已经不存在了**。`grep -rn GLIBCXX_USE_CXX11_ABI` 在排除 `third_party` 后只剩三处：`torch/csrc/Module.cpp` 里 `set_module_attr("_GLIBCXX_USE_CXX11_ABI", Py_True)`（硬编码为 `True`），`torch/__init__.py` 里 `compiled_with_cxx11_abi()` 直接 `return True`，以及 `torch/_C/__init__.pyi.in` 里的类型声明。`torch/utils/cpp_extension.py` 里也已经**没有**任何传 `-D_GLIBCXX_USE_CXX11_ABI` 的代码——2.7 及之前的 `cpp_extension.py` 会读 `torch._C._GLIBCXX_USE_CXX11_ABI` 并把 `-D_GLIBCXX_USE_CXX11_ABI=0/1` 加进每个扩展的编译命令，保证扩展和 PyTorch 一致（2.8 起连同 `TorchConfig.cmake` 里的 `TORCH_CXX_FLAGS` 一并删除）；现在 PyTorch 只有一种 ABI，就是编译器的默认值，这行代码没有存在的必要了。

所以在 v2.10.0 上，`__cxx11` 类的 `undefined symbol` 只会在一种情况下出现：你自己（或者你用的某个第三方库、某个 conda 编译器配置）显式加了 `-D_GLIBCXX_USE_CXX11_ABI=0`。在 2.6 之前的版本上则是反过来：忘了加 `=0` 就会撞上。

macOS 用的是 libc++ 而不是 libstdc++，**没有** `_GLIBCXX_USE_CXX11_ABI` 这个宏，在 macOS 上复现不出上述错误。但 libc++ 用了同样的 inline namespace 技巧——它的所有类型都在 `std::__1` 里，所以在 macOS 上编译一个接受 `std::string` 的函数：

```bash title="macOS 上 libc++ 的 std::__1 符号"
$ printf '#include <string>\nvoid f(const std::string&) {}\n' > s.cpp
$ clang++ -std=c++17 -c s.cpp -o s.o && nm s.o | grep " T "
0000000000000000 T __Z1fRKNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEE
$ nm s.o | grep " T " | c++filt
0000000000000000 T f(std::__1::basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char>> const&)
```

`__1` 之于 libc++，正如 `__cxx11` 之于 libstdc++——都是"用 inline namespace 给 ABI 版本打标签"。这也顺带说明：**libc++ 编的 `.so` 和 libstdc++ 编的 `.so` 之间不能互传任何标准库类型**，Linux 上用 clang 编扩展时要确保它用的是 libstdc++（默认如此）而不是 `-stdlib=libc++`。第十二章会在 macOS 上用一个人造的 inline namespace 复现完整的"编译通过、链接失败、`c++filt` 定位"过程。

### 3. `GLIBCXX_3.4.x`：libstdc++ 的符号版本

即使 ABI 开关一致，还有第二层：**运行时加载的 `libstdc++.so.6` 版本够不够新**。libstdc++ 用 ELF 符号版本（symbol versioning）标记每个符号是哪个版本引入的，版本号形如 `GLIBCXX_3.4.29`（GCC 11）、`GLIBCXX_3.4.30`（GCC 12）、`GLIBCXX_3.4.31`/`GLIBCXX_3.4.32`（GCC 13.1/13.2）。一个用 GCC 12 编译、用到了 GCC 12 新增符号的 `.so`，在只有 GCC 9 的 `libstdc++.so.6` 的机器上加载时：

```text title="GLIBCXX_3.4.30 not found 的 ImportError"
ImportError: /lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.30' not found (required by .../my_ext.so)
```

排查命令：

```bash title="排查 GLIBCXX 符号版本的两条命令"
strings /lib/x86_64-linux-gnu/libstdc++.so.6 | grep GLIBCXX_3.4    # 系统的 libstdc++ 支持到哪个版本
objdump -T my_ext.so | grep GLIBCXX | sort -u                       # 扩展需要哪些版本
```

典型场景是 conda 环境自带一个新 libstdc++（`$CONDA_PREFIX/lib/libstdc++.so.6`）而系统的旧，或者反过来；`LD_LIBRARY_PATH` 的顺序（[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)的「搜索路径」一节）决定加载哪一个。C++ 的标准库是系统共享的动态库，进程里实际用哪个版本由部署环境决定，不由扩展的作者决定。

### 4. manylinux：wheel 能假设的最低系统

Python 的 wheel 标签 `manylinux2014_x86_64`、`manylinux_2_28_x86_64` 是 PyPA 对"这个 `.so` 依赖的系统库最低版本"的约定（PEP 599、PEP 600）：

| 标签 | 基线 | glibc | 典型编译器 |
|---|---|---|---|
| `manylinux2014` | CentOS 7 | 2.17 | devtoolset GCC（新编译器 + 旧 glibc，静态链接 libstdc++ 的新部分） |
| `manylinux_2_28` | AlmaLinux 8 | 2.28 | GCC 11+ |

Table: manylinux 标签的基线、glibc 与编译器

wheel 里的 `.so` 只能依赖这个基线上有的系统库版本，`auditwheel` 工具负责检查并把其他依赖打包进 wheel。PyTorch 2.6/2.7 从 manylinux2014 切到 manylinux_2_28，就是 10.2 节 ABI 切换的直接原因——manylinux2014 的 CentOS 7 太老，`=1` 的 ABI 在那个平台上有兼容问题，所以之前一直用 `=0`；换到 2.28 之后没有这个顾虑了，就切到编译器默认的 `=1`。代价是 glibc 2.28 以下的系统（CentOS 7、Amazon Linux 2）从此装不了新 PyTorch。

对扩展作者的含义：你的 wheel 的 manylinux 标签不能比它链接的 PyTorch wheel 更"新"（否则用户能装 PyTorch 却装不了你的扩展），编译用的 glibc/libstdc++ 也不能比目标平台新。

### 5. CPython 的 ABI：`cp312` 与 `abi3`

还有第三层 ABI：扩展 `.so` 和 CPython 解释器之间的。2.1 节说过 CPython 把 `PyObject` 布局公开，扩展直接解引用——所以 `PyObject` 或 `PyTypeObject` 的布局一变，扩展就要重编。CPython 每个小版本（3.11 → 3.12）都可能变，因此普通扩展的文件名带解释器标签（`_C.cpython-312-x86_64-linux-gnu.so`），一个 Python 版本一个 wheel。

CPython 提供了一个受限的 **limited API**（定义 `Py_LIMITED_API` 宏后只暴露不依赖布局的函数），用它编的扩展叫 `abi3`，一个 `.so` 可以在 3.x 的多个版本上加载。vLLM 的 `.so` 全是 `abi3`（`CMakeLists.txt` 里 `USE_SABI 3`，产物 `vllm/_C.abi3.so`）——因为 vLLM 完全不用 `libtorch_python.so`（9.2 节：`TORCH_LIBRARY` 不需要 Python），它对 CPython 的依赖只剩 `REGISTER_EXTENSION` 里那个 `PyModule_Create`。`torch.utils.cpp_extension` 也支持这个选项，`CppExtension(..., py_limited_api=True)` 时 `BuildExtension` 会加 `-DPy_LIMITED_API=<最低支持的 CPython 版本>`，同时 `CppExtension` **不再把 `torch_python` 加进链接库列表**（`cpp_extension.py` 里 `if not kwargs.get('py_limited_api', False): libraries.append('torch_python')`，旁边注释 "torch_python uses more than the python limited api"），文档字符串说得很直接：

```python title="cpp_extension.py 关于 py_limited_api 的文档字符串"
        The PyTorch python API (as provided in libtorch_python) cannot be built
        with the flag ``py_limited_api=True``.  When this flag is passed, it is
        the user's responsibility in their library to not use APIs from
        libtorch_python (in particular pytorch/python bindings) and to only use
        APIs from libtorch (aten objects, operators and the dispatcher). For
        example, to give access to custom ops from python, the library should
        register the ops through the dispatcher.
```

也就是说：**用 pybind11 + `torch/csrc/utils/pybind.h` 的 caster（它们在 `libtorch_python.so` 里）就不能是 `abi3`；用 `TORCH_LIBRARY` 才可以。** 这是 9.2 节表格里"无 Python 环境"那一行的另一面。

三层 ABI 叠起来，扩展 `.so` 必须同时匹配：

| 层 | 要匹配的 | 备注 |
|---|---|---|
| CPython ABI | `cp312` / `abi3` | 由 Python 版本决定（10.5 节） |
| C++ 标准库 ABI | `_GLIBCXX_USE_CXX11_ABI`<br/>`GLIBCXX_3.4.x`<br/>libstdc++ vs libc++ | 10.2、10.3 节 |
| PyTorch C++ ABI | torch 版本<br/>编译器大版本<br/>CUDA 版本 | 第十一章 |

Table: 扩展 .so 要同时匹配的三层 ABI

> [!NOTE] 与 Java 对照：三层 ABI 在 JVM 上各对应什么
>
> | 层 | 纯 Java 库 | 说明 |
> |---|---|---|
> | 与运行时之间（CPython ABI） | class 文件版本号，如 Java 17 是 major version 61 | 一个数字，只要求 JVM 不比它旧 |
> | 标准库（libstdc++） | 无对应问题 | 标准类库随 JDK 一起发布，不存在"系统里另有一份不同版本" |
> | 库与库之间（PyTorch C++ ABI） | 只有按名字的链接错误，如 `NoSuchMethodError` | 没有布局、内联、编译器版本层面的不兼容 |
>
> 带 JNI 的 Java 库不在此列：它的 native 部分是普通的 `.so`，libstdc++、glibc、编译器这几层问题一样不少，只是 JNI 接口本身是稳定的 C 接口，不随 JDK 版本变。

### 6. MSVC 与 Windows

Windows 上 MSVC 用另一套 name mangling（`?Error@c10@@QEAA@...`），libstdc++ 的双 ABI 问题不存在，但有自己的对应物：不同 Visual Studio 大版本的 C++ 运行库（`msvcp140.dll` 系列）和 Debug/Release 运行库（`/MD` vs `/MDd`）之间不能混用。`cpp_extension.py` 里 `MINIMUM_MSVC_VERSION = (19, 0, 24215)` 就是这个约束的体现。本系列不以 Windows 为目标平台，只提到这里。

## 十一、扩展与 PyTorch 之间的 ABI 契约：`torch.utils.cpp_extension` 检查了什么

`torch.utils.cpp_extension` 是 PyTorch 官方的扩展构建工具（`CppExtension`/`CUDAExtension` + `BuildExtension`，或者 JIT 的 `load`/`load_inline`）。它承担了"让扩展和当前安装的 PyTorch 二进制兼容"这个职责的一部分——**能自动做的它做了，做不了的它检查并警告**。读一遍 `torch/utils/cpp_extension.py` 的相关函数，就是一份 ABI 契约清单。

### 1. 自动加上的编译/链接选项

头文件路径（`include_paths`）：`<torch>/include`、`<torch>/include/torch/csrc/api/include`，CUDA 扩展再加 `$CUDA_HOME/include`。链接（`_prepare_ldflags`，Linux 分支）：

```python title="_prepare_ldflags：自动加的 -l 链接库"
    else:
        extra_ldflags.append(f'-L{TORCH_LIB_PATH}')
        extra_ldflags.append('-lc10')
        if with_cuda:
            extra_ldflags.append('-lc10_hip' if IS_HIP_EXTENSION else '-lc10_cuda')
        # ...
        extra_ldflags.append('-ltorch_cpu')
        if with_cuda:
            extra_ldflags.append('-ltorch_hip' if IS_HIP_EXTENSION else '-ltorch_cuda')
        # ...
        extra_ldflags.append('-ltorch')
        if not is_standalone:
            extra_ldflags.append('-ltorch_python')
```

这就是[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)讲的 PyTorch 库分层在链接命令里的样子：`c10 → torch_cpu/torch_cuda → torch → torch_python`。`-ltorch_python` 只在非 standalone（要 `import` 进 Python）时加。

编译选项里有两个宏和一个标准版本：

```python title="cpp_extension 自动加的两个宏与 -std=c++17"
            self._add_compile_flag(extension, '-DTORCH_API_INCLUDE_EXTENSION_H')
# ...
        define = f'-DTORCH_EXTENSION_NAME={name}'
# ...
    common_cflags += ['-std=c++17', '-fPIC']
```

`TORCH_EXTENSION_NAME` 就是 vLLM `torch_bindings.cpp` 里 `TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops)` 和 `REGISTER_EXTENSION(TORCH_EXTENSION_NAME)` 用到的那个——模块名由构建系统传进来，代码里不写死。`TORCH_API_INCLUDE_EXTENSION_H` 告诉 `torch/extension.h` 它是被扩展 include 的。

**C++ 标准**：v2.10.0 的 `cpp_extension.py` 传的是 `-std=c++17`（多处：`BuildExtension` 的 `cpp_flag_prefix + 'c++17'`、nvcc 的 `-std=c++17`、`load_inline` 的 `common_cflags`），PyTorch 自身的 `CMakeLists.txt` 也是 `set(CMAKE_CXX_STANDARD 17 ...)` 并在检测到环境里有 `-std=c++` 时警告 "PyTorch requires -std=c++17"。vLLM v0.15.0 的 `CMakeLists.txt` 同样 `set(CMAKE_CXX_STANDARD 17)`。也就是说 PyTorch 2.10 与 vLLM 0.15 都以 C++17 编译，与本系列的基线一致。写扩展时可以传更高的标准（`cpp_extension.py` 的文档字符串里 `SyclExtension` 的例子就传了 `-std=c++20`），但不要传更低的（`-std=c++14`），头文件编不过。

### 2. 编译器检查：`check_compiler_ok_for_platform` 与 `get_compiler_abi_compatibility_and_version`

```python title="_accepted_compilers_for_platform：各平台允许的编译器"
def _accepted_compilers_for_platform() -> list[str]:
    # gnu-c++ and gnu-cc are the conda gcc compilers
    return ['clang++', 'clang'] if IS_MACOS else ['g++', 'gcc', 'gnu-c++', 'gnu-cc', 'clang++', 'clang']
```

```python title="get_compiler_abi_compatibility_and_version：编译器 ABI 检查"
def get_compiler_abi_compatibility_and_version(compiler) -> tuple[bool, TorchVersion]:
    if not _is_binary_build():
        return (True, TorchVersion('0.0.0'))
    if os.environ.get('TORCH_DONT_CHECK_COMPILER_ABI') in ['ON', '1', 'YES', 'TRUE', 'Y']:
        return (True, TorchVersion('0.0.0'))

    # First check if the compiler is one of the expected ones for the particular platform.
    if not check_compiler_ok_for_platform(compiler):
        logger.warning(WRONG_COMPILER_WARNING, compiler, _accepted_compilers_for_platform()[0], sys.platform, _accepted_compilers_for_platform()[0])
        return (False, TorchVersion('0.0.0'))

    if IS_MACOS:
        # There is no particular minimum version we need for clang, so we're good here.
        return (True, TorchVersion('0.0.0'))
    try:
        if IS_LINUX:
            minimum_required_version = MINIMUM_GCC_VERSION
            compiler_info = subprocess.check_output([compiler, '-dumpfullversion', '-dumpversion'])
        else:
            minimum_required_version = MINIMUM_MSVC_VERSION
            compiler_info = subprocess.check_output(compiler, stderr=subprocess.STDOUT)
        match = re.search(r'(\d+)\.(\d+)\.(\d+)', compiler_info.decode(*SUBPROCESS_DECODE_ARGS).strip())
        version = ['0', '0', '0'] if match is None else list(match.groups())
    except Exception:
        _, error, _ = sys.exc_info()
        logger.warning('Error checking compiler version for %s: %s', compiler, error)
        return (False, TorchVersion('0.0.0'))
    # ...
    if tuple(map(int, numeric_version)) >= minimum_required_version:
        return (True, TorchVersion('.'.join(numeric_version)))

    compiler = f'{compiler} {".".join(numeric_version)}'
    logger.warning(ABI_INCOMPATIBILITY_WARNING, compiler)

    return (False, TorchVersion('.'.join(numeric_version)))
```

**说明**：

1. **只对二进制安装的 PyTorch 检查**（`_is_binary_build`）。从源码编的 PyTorch，编译器就是你自己的，没什么可比。
2. **编译器种类**要在平台白名单里（Linux: gcc/clang，macOS: Apple clang），`check_compiler_ok_for_platform` 会 `realpath` 解析 `c++ → g++` 的符号链接，还会对 `ccache`/`sccache` 包装器调 `-v` 看 `COLLECT_GCC=`。
3. **GCC 最低版本** `MINIMUM_GCC_VERSION = (5, 0, 0)`——恰好是 10.2 节双 ABI 出现的版本。`ABI_INCOMPATIBILITY_WARNING` 的原文是 "Your compiler (%s) may be ABI-incompatible with PyTorch! Please use a compiler that is ABI-compatible with GCC 5.0 and above."
4. **只警告不阻止**（返回 `False` 但不抛异常），环境变量 `TORCH_DONT_CHECK_COMPILER_ABI=1` 可以关掉。

注意它**没有**检查"扩展用的 GCC 大版本 == 编译 PyTorch wheel 的 GCC 大版本"。[系列总纲](/cpp-for-ai-infra.html)里说"扩展要用编译 PyTorch 的同一编译器大版本"，准确的表述是：GCC 5 以后 libstdc++ 的 ABI 是向后兼容的（新 GCC 编的代码能链接旧 GCC 编的库，反之不保证），所以扩展用**不低于** PyTorch wheel 所用版本的 GCC 就可以；用更老的 GCC 会在 10.3 节的 `GLIBCXX_3.4.x` 上出问题。PyTorch 的 wheel 用哪个 GCC，在 manylinux_2_28 时代是 GCC 11 起（10.4 节引用的 RFC 里有 "upgrade to gcc11 for manylinux2_28 images"），这个信息 `cpp_extension.py` 拿不到，所以没法检查。

### 3. CUDA 检查：`_check_cuda_version`

```python title="_check_cuda_version：nvcc 版本与编译器版本检查"
def _check_cuda_version(compiler_name: str, compiler_version: TorchVersion) -> None:
    if not CUDA_HOME:
        raise RuntimeError(CUDA_NOT_FOUND_MESSAGE)

    nvcc = os.path.join(CUDA_HOME, 'bin', 'nvcc.exe' if IS_WINDOWS else 'nvcc')
    # ...
    cuda_version_str = subprocess.check_output([nvcc, '--version']).strip().decode(*SUBPROCESS_DECODE_ARGS)
    cuda_version = re.search(r'release (\d+[.]\d+)', cuda_version_str)
    # ...
    torch_cuda_version = Version(torch.version.cuda)
    if cuda_ver != torch_cuda_version:
        # ...
        if cuda_ver.major != torch_cuda_version.major:
            raise RuntimeError(CUDA_MISMATCH_MESSAGE, cuda_str_version, torch.version.cuda)
        logger.warning(CUDA_MISMATCH_WARN, cuda_str_version, torch.version.cuda)

    if not (sys.platform.startswith('linux') and
            os.environ.get('TORCH_DONT_CHECK_COMPILER_ABI') not in ['ON', '1', 'YES', 'TRUE', 'Y'] and
            _is_binary_build()):
        return

    cuda_compiler_bounds: VersionMap = CUDA_CLANG_VERSIONS if compiler_name.startswith('clang') else CUDA_GCC_VERSIONS

    if cuda_str_version not in cuda_compiler_bounds:
        logger.warning('There are no %s version bounds defined for CUDA version %s', compiler_name, cuda_str_version)
    else:
        min_compiler_version, max_excl_compiler_version = cuda_compiler_bounds[cuda_str_version]
        # ...
        if compiler_version < TorchVersion(min_compiler_version_str):
            raise RuntimeError(...)
        if compiler_version >= TorchVersion(max_excl_compiler_version_str):
            raise RuntimeError(...)
```

两条硬规则（`raise`）和一条软规则（`warning`）：

- `nvcc` 的 CUDA **大版本**必须等于 `torch.version.cuda` 的大版本（12.x 对 12.x），否则报错。小版本不同只警告——CUDA 运行时在大版本内向后兼容。
- 每个 CUDA 版本对 host 编译器有版本区间（文件开头的 `CUDA_GCC_VERSIONS`/`CUDA_CLANG_VERSIONS` 表，例如 `'11.7': (MINIMUM_CLANG_VERSION, (14, 0))`），超出区间报错——`nvcc` 会拒绝它不认识的 host 编译器版本，这里提前失败并给出明确信息。

`BuildExtension.build_extensions` 里只在检测到 `.cu` 源文件时调用它（`if cuda_ext and not IS_HIP_EXTENSION: _check_cuda_version(...)`）。

### 4. 契约清单

把第十、十一两章合起来，一个 PyTorch C++ 扩展要在目标机器上成功 `import`，需要满足：

| 项 | 谁保证 | 不满足时的现象 |
|---|---|---|
| 链接到正确的 `libc10/libtorch_cpu/libtorch_python` | `cpp_extension` 自动加 `-L/-l` | `undefined symbol: _ZN2at5emptyE...`（符号根本没被链接） |
| 同一个 PyTorch 版本 | 你自己；在构建脚本里钉死（vLLM 的 `TORCH_SUPPORTED_VERSION_CUDA "2.9.1"`），wheel 本地版本号里带上 CUDA 版本（`vllm-x.y.z+cu129`） | `undefined symbol`（函数签名在版本间变了），或更糟——签名没变但类型布局变了，运行时静默错误/段错误 |
| 同一个 C++ 标准库 ABI（`_GLIBCXX_USE_CXX11_ABI`） | v2.10.0 已无此开关；≤ 2.7 由 `cpp_extension` 传 `-D` | `undefined symbol: ..._cxx11...`（10.2 节） |
| libstdc++ 运行时够新 | 部署环境 | `version 'GLIBCXX_3.4.30' not found`（10.3 节） |
| GCC ≥ 5 且不低于 wheel 所用版本 | `cpp_extension` 只检查 ≥ 5 并警告 | 同上 |
| CUDA 大版本一致、host 编译器在区间内 | `_check_cuda_version` 报错 | `RuntimeError: The detected CUDA version (...) mismatches ...` |
| CPython 版本一致或 `abi3` | wheel 标签 | `ImportError: ... undefined symbol: _PyXXX` 或 pip 直接拒绝安装 |
| `-std=c++17`（或更高） | `cpp_extension` 自动加 | 头文件编译错误 |

Table: C++ 扩展成功 import 的契约清单

其中"同一个 PyTorch 版本"是最容易被忽视、后果也最隐蔽的一条。9.3 节的 stable ABI 正是为了把这一条从"必须"变成"≥ 某个最低版本即可"。

## 十二、mini-c10：`python/minic10_python.cpp` 与一次 ABI 事故复现

按系列约定，本篇给 mini-c10 加 `python/minic10_python.cpp`：用 pybind11 把[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)的 `Tensor`、[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)的 `add`/`mul`、[《并发、内存模型、TLS 与守卫》](/cpp-concurrency-memory-model-tls-and-guards.html)的 `GradMode` 暴露给 Python，并照 `torch/csrc/utils/pybind.h` 的写法给 `Tensor` 写一个自定义 caster。本篇仍是设计骨架：下面的绑定代码假设前面各篇的头文件已存在且接口一致（已知不一致处：《值、引用与所有权》的 `empty` 是三参数形式但只给了声明，《模板与泛型编程》的 `ArrayRef` 没有 pybind11 caster、需要先转 `std::vector`），编译前要先把这些接缝对齐。假设的头文件：`minic10/core/Tensor.h`（`Tensor`、`empty(sizes, dtype, key)`）、`minic10/core/GradMode.h`、`minic10/ops/ops.h`（声明 `Tensor add(const Tensor&, const Tensor&)` 和 `mul`，实现在 `ops/add.cpp`、`ops/mul.cpp`）。

以下模块在 macOS（Apple clang，venv 里 `pip install pybind11` 装的 pybind11 3.0.1）上**实际编译并运行通过**。

### 1. `python/minic10_python.cpp`

```cpp title="python/minic10_python.cpp：PYBIND11_MODULE 暴露 Tensor 与 add/mul"
// python/minic10_python.cpp
// PYBIND11_MODULE(_minic10, m): 把 minic10::Tensor 与 add/mul 暴露给 Python。
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>   // std::vector<int64_t> <-> list/tuple 的 caster

#include <string>
#include <thread>
#include <vector>

#include "minic10/core/GradMode.h"
#include "minic10/core/Tensor.h"
#include "minic10/ops/ops.h"

namespace py = pybind11;
using minic10::DispatchKey;
using minic10::ScalarType;
using minic10::Tensor;

// ---------------------------------------------------------------------------
// 1. 自定义 caster：对照 torch/csrc/utils/pybind.h 里 type_caster<c10::DispatchKey>
//    的写法——继承 type_caster_base<T>，先让 pybind11 按 py::class_<Tensor> 的方式
//    识别 _minic10.Tensor 实例；识别失败再接受 Python list[float]，就地建一个 Tensor。
//    这模仿 toIValue 里 "allow_numbers_as_tensors" 的宽松转换。
// ---------------------------------------------------------------------------
namespace pybind11::detail {
template <>
struct type_caster<Tensor> : public type_caster_base<Tensor> {
  using base = type_caster_base<Tensor>;
  Tensor tmp;   // 与 DispatchKey caster 的 `c10::DispatchKey tmp{}` 同一角色

  bool load(handle src, bool convert) {
    if (base::load(src, convert)) {
      return true;   // 已经是 _minic10.Tensor：value 指向 Python 对象里的 C++ Tensor
    }
    if (!py::isinstance<py::list>(src)) {
      return false;  // 让 pybind11 去试下一个重载，或抛 TypeError
    }
    auto lst = py::reinterpret_borrow<py::list>(src);
    tmp = minic10::empty({static_cast<int64_t>(lst.size())}, ScalarType::Float);
    float* p = tmp.data_ptr<float>();
    for (size_t i = 0; i < lst.size(); ++i) {
      p[i] = lst[i].cast<float>();   // 逐元素再走一次 type_caster<float>
    }
    value = &tmp;   // type_caster_base 的 value 是 void*
    return true;
  }

  // 返回方向不改：交给 type_caster_base（按 py::class_<Tensor> 包装成 Python 对象）
  static handle cast(const Tensor& src, return_value_policy policy, handle parent) {
    return base::cast(src, policy, parent);
  }
  static handle cast(Tensor&& src, return_value_policy policy, handle parent) {
    return base::cast(std::move(src), policy, parent);
  }
};
}  // namespace pybind11::detail

namespace {

// 与 python_variable_methods.cpp 里 dispatch_xxx 的形状一致：
// 参数都已经是 C++ 类型，进 kernel 前放掉 GIL。
Tensor dispatch_add(const Tensor& a, const Tensor& b) {
  py::gil_scoped_release no_gil;
  return minic10::add(a, b);
}
Tensor dispatch_mul(const Tensor& a, const Tensor& b) {
  py::gil_scoped_release no_gil;
  return minic10::mul(a, b);
}

std::string repr(const Tensor& t) {
  if (!t.defined()) return "Tensor(undefined)";
  std::string s = "Tensor(sizes=[";
  for (size_t i = 0; i < t.sizes().size(); ++i) {
    if (i) s += ", ";
    s += std::to_string(t.sizes()[i]);
  }
  s += "], dtype=";
  s += minic10::toString(t.dtype());
  s += t.key() == DispatchKey::Meta ? ", meta)" : ")";
  return s;
}

// 只支持 Float 的读出，够测试用
std::vector<float> tolist(const Tensor& t) {
  if (t.dtype() != ScalarType::Float || t.key() == DispatchKey::Meta) {
    throw py::value_error("tolist: only CPU float tensors");
  }
  const float* p = t.data_ptr<float>();
  return std::vector<float>(p, p + t.numel());
}

}  // namespace

PYBIND11_MODULE(_minic10, m) {
  m.doc() = "mini-c10 Python bindings";

  // 2. 枚举绑定：对应 torch.dtype / torch._C.DispatchKey
  py::enum_<ScalarType>(m, "ScalarType")
      .value("Float", ScalarType::Float)
      .value("Double", ScalarType::Double)
      .value("Long", ScalarType::Long);
  py::enum_<DispatchKey>(m, "DispatchKey")
      .value("CPU", DispatchKey::CPU)
      .value("Meta", DispatchKey::Meta);

  // 3. 类绑定：Tensor 是 8 字节的值类型句柄，pybind11 默认用 unique_ptr<Tensor> 作 holder，
  //    Python 实例经 holder 指向堆上的一个 Tensor（即一个 intrusive_ptr<TensorImpl>）。
  py::class_<Tensor>(m, "Tensor")
      .def(py::init<>())
      .def_property_readonly("shape", &Tensor::sizes)    // vector<int64_t> -> list
      .def_property_readonly("dtype", &Tensor::dtype)
      .def("numel", &Tensor::numel)
      .def("defined", &Tensor::defined)
      .def("use_count", &Tensor::use_count)
      .def("is_same", &Tensor::is_same, py::arg("other"))
      .def("tolist", &tolist)
      .def("__repr__", &repr);

  // 4. 函数绑定：默认参数、关键字参数、py::arg
  m.def("empty", &minic10::empty,
        py::arg("sizes"), py::arg("dtype") = ScalarType::Float,
        py::arg("key") = DispatchKey::CPU,
        "Allocate an uninitialized tensor");
  m.def("add", &dispatch_add, py::arg("a"), py::arg("b"));
  m.def("mul", &dispatch_mul, py::arg("a"), py::arg("b"));

  // 5. 演示 gil_scoped_release：在 C++ 里"忙"一段时间，Python 的另一个线程应当能继续跑
  m.def("busy_wait_ms", [](int ms) {
    py::gil_scoped_release no_gil;
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
  }, py::arg("ms"));

  // 6. TLS 守卫（《并发、内存模型、TLS 与守卫》）暴露成上下文管理器
  struct PyNoGrad { bool prev = true; };
  py::class_<PyNoGrad>(m, "no_grad")
      .def(py::init<>())
      .def("__enter__", [](PyNoGrad& self) {
        self.prev = minic10::GradMode::is_enabled();
        minic10::GradMode::set_enabled(false);
      })
      .def("__exit__", [](PyNoGrad& self, py::object, py::object, py::object) {
        minic10::GradMode::set_enabled(self.prev);
      });
  m.def("is_grad_enabled", &minic10::GradMode::is_enabled);
}
```

`mc.mul(c, [2.0, 2.0, 2.0, 2.0])` 一次调用里，两个参数各走了 caster 的一条路径：

```mermaid
%% 图：mc.mul 一个参数传 Tensor、一个参数传 list 时的对象关系
flowchart TB
    subgraph PYSIDE["Python 侧：调用方持有"]
        PYT["<b>c</b><br/>_minic10.Tensor 实例"]
        PYL["<b>list</b><br/>4 个 Python float"]
    end
    subgraph GLUESTACK["胶水函数栈上：两个 type_caster&lt;Tensor&gt;，活到 dispatch_mul 返回"]
        CASTA["<b>参数 a 的 caster</b><br/>• base::load 成功<br/>• tmp 没用上<br/>• value 指向实例的 Tensor"]
        CASTB["<b>参数 b 的 caster</b><br/>• base::load 失败，走 list 分支<br/>• tmp 是新建的 Tensor<br/>• value 指向 tmp"]
    end
    subgraph CPPHEAP["C++ 堆"]
        HELD["<b>实例的 Tensor</b><br/>由 holder 管理，随 Python 实例释放"]
        IMPLA["TensorImpl：c 的数据"]
        IMPLB["<b>TensorImpl</b><br/>• 从 list 拷出的 4 个 float<br/>• caster 析构时释放"]
    end
    PYT -->|"holder：unique_ptr&lt;Tensor&gt;"| HELD
    HELD -->|"intrusive_ptr"| IMPLA
    CASTA -.->|"value：借用"| HELD
    PYL -.->|"逐元素 cast&lt;float&gt; 拷贝"| CASTB
    CASTB -->|"tmp 持有 intrusive_ptr"| IMPLB
```

图是调用进行到 `dispatch_mul` 时的样子（这一行来自下一小节的测试脚本）：实线是持有，虚线是借用或拷贝。两个参数在 `dispatch_mul` 里都是 `const Tensor&`，背后一个借自 Python 实例，一个是 caster 临时造的。

**说明**（前两条对应上图）：

- **caster 里 `tmp` 的生命周期**：`type_caster<Tensor>` 对象由 pybind11 在胶水函数的栈上创建，活到被绑定函数返回。`value = &tmp` 指向它自己的成员，所以被绑定函数拿到的 `const Tensor&` 在调用期间有效——和 7.3 节 `IntArrayRef` caster 的 `v_value` 是同一个道理。被绑定函数如果想留住这个 tensor，必须拷贝句柄（计数 +1），不能存引用。
- **`dispatch_add` 释放 GIL 之后只碰 C++ 对象**：`a`、`b` 是 `const Tensor&`，指向 Python 对象内部（holder 里）的 `Tensor`，`minic10::add` 只读 `TensorImpl`，不碰任何 `PyObject`。返回值 `Tensor` 在 GIL 重新获取之后才被 `type_caster<Tensor>::cast` 包成 Python 对象。
- **`no_grad` 的实现方式**：不能直接把 C++ 的 `NoGradGuard` 绑成 Python 类——`NoGradGuard` 删除了拷贝和移动（[《并发、内存模型、TLS 与守卫》](/cpp-concurrency-memory-model-tls-and-guards.html)），pybind11 的 holder 需要能在堆上构造它，而且 Python 对象的析构时机（引用计数归零）与 `with` 块的退出时机不一定重合。所以这里用一个普通的 `PyNoGrad` 结构体，在 `__enter__`/`__exit__` 里手工做守卫构造/析构做的事。真实的 `torch.no_grad` 也是这样：Python 侧的 `__enter__` 调 `torch._C._set_grad_enabled(False)`，`__exit__` 恢复（《并发、内存模型、TLS 与守卫》开头那段 `set_grad_enabled` 就是它调到的 C++ 函数）。
- **`tolist` 抛 `py::value_error`**：pybind11 自带的异常类型，翻译成 Python `ValueError`。`minic10::add` 里的 `std::runtime_error` 则由默认翻译器变成 `RuntimeError`。

### 2. 编译与运行

```bash title="编译 _minic10 扩展的 clang++ 命令"
# 在 mini-c10 根目录；INC 由 python -m pybind11 --includes 给出，EXT 由 sysconfig 给出
clang++ -std=c++17 -Wall -Wextra -O2 -fPIC -shared -undefined dynamic_lookup \
    $(python -m pybind11 --includes) -I. \
    python/minic10_python.cpp minic10/ops/add.cpp minic10/ops/mul.cpp \
    -o python/_minic10$(python -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
```

`-undefined dynamic_lookup` 是 macOS 上 Python 扩展的标准链接选项：`.so` 里对 `Py_*`/`PyObject_*` 的引用在链接时不解析，留到被 `python` 进程 `dlopen` 时从解释器可执行文件里找（[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)的「链接期与加载期的两次解析」一节）。Linux 上 `-shared` 默认就允许未定义符号，不需要这个选项。产物名类似 `_minic10.cpython-39-darwin.so`——文件名里的 `cpython-39` 就是 10.5 节讲的 CPython ABI 标签。

测试脚本：

```python title="测试脚本：empty/add/mul、GIL 释放与 no_grad"
import threading, time
import _minic10 as mc

a = mc.empty([4])                       # 默认 dtype=Float, key=CPU
print(a, "use_count =", a.use_count())

# list -> Tensor 由自定义 caster 完成
c = mc.add([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0])
print("add:", c.tolist())
print("mul:", mc.mul(c, [2.0, 2.0, 2.0, 2.0]).tolist())

# 关键字参数与默认参数
m = mc.empty(sizes=[2, 3], key=mc.DispatchKey.Meta)
print(m, m.numel(), mc.add(m, m))

# 同一个 Python 对象再传回 C++ 时 use_count 不变：C++ 只是借用
d = c
print("is_same:", c.is_same(d), "use_count:", c.use_count())

# 类型错误：由 pybind11 生成 TypeError，列出所有重载签名
try:
    mc.add(c, "not a tensor")
except TypeError as e:
    print("TypeError:", e)

# C++ 异常 -> Python RuntimeError
try:
    mc.add(mc.empty([3]), mc.empty([4]))
except RuntimeError as e:
    print("RuntimeError:", e)

# gil_scoped_release：C++ 忙等 300ms 期间 Python 线程仍能推进
ticks, stop = [], False
def ticker():
    while not stop:
        ticks.append(time.time()); time.sleep(0.01)
t = threading.Thread(target=ticker); t.start()
mc.busy_wait_ms(300)
stop = True; t.join()
print("ticks during busy_wait_ms(300):", len(ticks))

# TLS 守卫
print("grad enabled:", mc.is_grad_enabled())
with mc.no_grad():
    print("inside no_grad:", mc.is_grad_enabled())
print("after:", mc.is_grad_enabled())
```

实际输出（macOS）：

```text title="测试脚本的实际输出（macOS）"
Tensor(sizes=[4], dtype=Float) use_count = 1
add: [11.0, 22.0, 33.0, 44.0]
mul: [22.0, 44.0, 66.0, 88.0]
Tensor(sizes=[2, 3], dtype=Float, meta) 6 Tensor(sizes=[2, 3], dtype=Float, meta)
is_same: True use_count: 1
TypeError: add(): incompatible function arguments. The following argument types are supported:
    1. (a: _minic10.Tensor, b: _minic10.Tensor) -> _minic10.Tensor

Invoked with: Tensor(sizes=[1], dtype=Float), 'not a tensor'
RuntimeError: add: shape/dtype mismatch
ticks during busy_wait_ms(300): 26
grad enabled: True
inside no_grad: False
after: True
```

**说明**：

- `use_count = 1`：Python 对象的 holder 里那一个 `Tensor` 是 `TensorImpl` 的唯一持有者。`d = c` 是 Python 层的别名，不新建 `Tensor`，计数不变——这和 `torch.Tensor` 一样：Python 侧多一个变量名，C++ 计数不变。
- `mc.add([...], [...])` 成功：两个 list 参数走了 caster 的第二条路径。`TypeError` 那条里 `'not a tensor'` 是 `str`，两条路径都失败，pybind11 报错并打印它从 `type_caster<Tensor>::name` 拿到的类型名 `_minic10.Tensor`。
- Meta tensor 的 `add` 返回 Meta tensor，不碰数据——[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)的 Meta 后端。
- `ticks ... 26`：300ms 里另一个 Python 线程跑了 26 次循环（每次 sleep 10ms），证明 `busy_wait_ms` 确实放掉了 GIL。把 `gil_scoped_release` 那行注释掉重编再跑，同一环境（macOS，Apple clang）实测 `ticks` 是 2——只有线程刚启动时和 `busy_wait_ms` 返回后各一次，300ms 的 sleep 期间 `ticker` 一次都没拿到 GIL。
- `no_grad` 三行：TLS 状态在 `with` 内外正确切换。

用 `nm` 看这个 `.so` 导出了什么（[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)里的工具）：

```bash title="nm 看 _minic10.so 导出的符号"
$ nm -g python/_minic10.cpython-39-darwin.so | grep -i "PyInit\|minic103add\|minic103mul"
00000000000007e0 T _PyInit__minic10
000000000002e0fc T __ZN7minic103addERKNS_6TensorES2_
000000000002e730 T __ZN7minic103mulERKNS_6TensorES2_
$ echo __ZN7minic103addERKNS_6TensorES2_ | c++filt
minic10::add(minic10::Tensor const&, minic10::Tensor const&)
```

`_PyInit__minic10` 没有被 mangle（`PYBIND11_MODULE` 里的 `extern "C"`），解释器靠这个名字找入口；`minic10::add` 被 mangle 了，参数类型 `RKNS_6TensorE`（`const minic10::Tensor&`）编在名字里。下一小节就利用这一点制造事故。

### 3. 复现一次 ABI 不匹配

目标：复现 10.2 节那种"编译全部通过、链接/加载时 `undefined symbol`、符号里多了一个 `__cxx11`"的事故，并演示用 `c++filt` 定位。

macOS 用 libc++，没有 `_GLIBCXX_USE_CXX11_ABI`，不能直接用 `std::string` 复现。但 libstdc++ 双 ABI 的**机制**只是一个 inline namespace，可以用三个小文件把机制本身复现出来，然后说明它在 Linux 上对应的真实现象。

`mystring.h` 模仿 libstdc++ 的 `<string>`：

```cpp title="mystring.h：用 inline namespace 模仿双 ABI"
// mystring.h —— 模仿 libstdc++ 的双 ABI：同一个类名，放在不同的 inline namespace 里
#pragma once
#include <cstddef>
namespace mylib {
#if MYLIB_NEW_ABI
inline namespace __cxx11 {
#endif
struct string {           // 两个版本布局不同：这正是 libstdc++ 引入 std::__cxx11 的原因
#if MYLIB_NEW_ABI
  const char* data; std::size_t size; char sso[16];   // SSO 版本
#else
  const char* data;                                    // COW 版本，只有一个指针
#endif
};
#if MYLIB_NEW_ABI
}  // inline namespace __cxx11
#endif
}  // namespace mylib
```

`lib.cpp` 扮演 `libc10.so`，导出一个形状像 `c10::Error` 构造函数的符号：

```cpp title="lib.cpp：扮演 libc10.so 导出 c10::Error 构造函数"
#include "mystring.h"
namespace c10 {
struct Error {
  Error(const char* file, const mylib::string& msg);   // 类似 c10::Error 构造函数的形状
};
Error::Error(const char*, const mylib::string&) {}
}  // namespace c10
```

`ext.cpp` 扮演扩展：

```cpp title="ext.cpp：扮演扩展调用 c10::Error"
#include "mystring.h"
namespace c10 {
struct Error {
  Error(const char* file, const mylib::string& msg);
};
}
int main() {
  mylib::string s{};
  c10::Error e("ext.cpp", s);   // 扩展调用 "libtorch" 里的构造函数
  return 0;
}
```

库用新 ABI 编，扩展用旧 ABI 编：

```bash title="库用新 ABI、扩展用旧 ABI 编译并链接"
$ clang++ -std=c++17 -Wall -DMYLIB_NEW_ABI=1 -fPIC -shared lib.cpp -o libfake_torch.dylib
$ nm -g libfake_torch.dylib | grep Error
000000000000032c T __ZN3c105ErrorC1EPKcRKN5mylib7__cxx116stringE
0000000000000310 T __ZN3c105ErrorC2EPKcRKN5mylib7__cxx116stringE

$ clang++ -std=c++17 -Wall -DMYLIB_NEW_ABI=0 -c ext.cpp -o ext.o     # 编译通过，没有任何警告
$ nm ext.o | grep Error
                 U __ZN3c105ErrorC1EPKcRKN5mylib6stringE

$ clang++ ext.o -L. -lfake_torch -o ext
Undefined symbols for architecture arm64:
  "c10::Error::Error(char const*, mylib::string const&)", referenced from:
      _main in ext.o
ld: symbol(s) not found for architecture arm64
```

两边各自编译都成功——编译器只看头文件，头文件在各自的宏定义下都是自洽的。到链接才发现：库导出的是 `...N5mylib7__cxx116stringE`（`mylib::__cxx11::string`），扩展要的是 `...N5mylib6stringE`（`mylib::string`）。

```mermaid
%% 图：同一个头文件在两个宏取值下生成两个对不上的符号
flowchart TB
    HDR["<b>mystring.h</b><br/>struct string 落在哪个命名空间，由 MYLIB_NEW_ABI 决定"]
    subgraph LIBSIDE["库：-DMYLIB_NEW_ABI=1"]
        LIBSRC["lib.cpp 看到的参数类型：mylib::__cxx11::string"]
        LIBSYM["<b>libfake_torch.dylib 导出（T）</b><br/>…RKN5mylib7__cxx116stringE"]
        LIBSRC --> LIBSYM
    end
    subgraph EXTSIDE["扩展：-DMYLIB_NEW_ABI=0"]
        EXTSRC["ext.cpp 看到的参数类型：mylib::string"]
        EXTSYM["<b>ext.o 引用（U）</b><br/>…RKN5mylib6stringE"]
        EXTSRC --> EXTSYM
    end
    HDR --> LIBSRC
    HDR --> EXTSRC
    SAME{"两个符号名逐字相同？"}
    LIBSYM --> SAME
    EXTSYM --> SAME
    SAME -->|"否：macOS 上链接可执行文件时"| LDERR["ld 报 Undefined symbols"]
    SAME -->|"否：Linux 上扩展 .so 被 dlopen 时"| IMPERR["ImportError：undefined symbol"]
    SAME -->|"是：两边宏取值一致"| LINKOK["链接、加载通过"]
```

编译阶段两条支路互不相见，各自通过；唯一把两边放在一起比较的是符号解析，而它只比较名字。上面的终端记录走的是「ld 报 Undefined symbols」那个出口，Linux 上的真实事故走「ImportError」那个（见本节末尾的说明）。

用 `c++filt` 对比两个符号：

```bash title="c++filt 对比两个不匹配的符号"
$ echo __ZN3c105ErrorC1EPKcRKN5mylib7__cxx116stringE | c++filt
c10::Error::Error(char const*, mylib::__cxx11::string const&)
$ echo __ZN3c105ErrorC1EPKcRKN5mylib6stringE | c++filt
c10::Error::Error(char const*, mylib::string const&)
```

两边都用 `-DMYLIB_NEW_ABI=1` 重编 `ext.cpp`，链接通过。

**在 Linux + libstdc++ 上对应的真实现象**（macOS 上无法运行，以下是按机制推断的说明，与 10.2 节引用的真实错误信息一致，不是实际运行记录）：

- 把 `mylib::string` 换成 `std::string`、把 `MYLIB_NEW_ABI` 换成 `_GLIBCXX_USE_CXX11_ABI`，就是真实情形。`libc10.so` 里导出的是 `_ZN3c105ErrorC1ENS_14SourceLocationENSt7__cxx1112basic_string...`，用 `-D_GLIBCXX_USE_CXX11_ABI=0` 编的扩展要的是 `_ZN3c105ErrorC1ENS_14SourceLocationESs`。
- 区别在于**失败发生在加载期而不是链接期**：Linux 上 `-shared` 默认允许 `.so` 有未定义符号（要留给运行时解析），所以扩展 `.so` 能链接成功，`import` 时 `dlopen` 才报 `ImportError: ... undefined symbol: _ZN3c105ErrorC1ENS_14SourceLocationESs`。如果链接时加 `-Wl,--no-undefined`，就能像上面 macOS 演示那样提前到链接期。
- 定位方法相同：`c++filt` 反修饰报错里的符号，看参数类型里有没有 `__cxx11`；再用 `nm -D libc10.so | grep <函数名> | c++filt` 看库导出的是哪一种；`python -c "import torch; print(torch._C._GLIBCXX_USE_CXX11_ABI)"` 看 PyTorch 是哪一种（v2.10.0 上恒为 `True`）。
- 更隐蔽的变种：如果不匹配的类型**不出现在任何函数签名里**（比如只是某个结构体的成员），符号完全一致，链接和加载都成功，但两边对同一块内存的布局理解不同——运行时读到垃圾或段错误。这种情况没有任何工具会报错，只能靠"三个 ABI 全部一致"这条纪律预防。上面 `mystring.h` 里两个版本的 `struct string` 大小不同，就是在模拟这一点。

## 十三、工程实践建议与常见错误

**引用计数**

1. 从 C API 拿到 `PyObject*`，先查文档确认是 new 还是 borrowed，然后**立刻**包进 `py::reinterpret_steal`/`py::reinterpret_borrow`（或 `THPObjectPtr`），不要让裸指针活过一条语句。
2. `py::object` 的拷贝是 `Py_INCREF`。热路径上用 `py::handle` 或 `PyTuple_GET_ITEM` 借用（2.2 节 `_maybe_handle_torch_function` 的注释）；但借用只在出借方活着的时候有效——`py::handle` 存进成员变量几乎总是 bug。
3. 从 `THPVariable_Unpack` 得到的 `const at::Tensor&` 是借用；要留住就拷贝一份 `at::Tensor`（C++ 计数 +1），这会正确触发 6.2 节的钩子让 Python 对象也活着。存 `PyObject*` 而不 `Py_INCREF` 是错的。

**GIL**

4. 进 kernel 前 `py::gil_scoped_release`，参数转换必须在它之前完成——照 `dispatch_xxx` 的形状写：参数全是 C++ 类型的函数，第一行释放 GIL。
5. `gil_scoped_release` 作用域内不能声明 `py::object` 局部变量（析构要 `Py_DECREF`），不能调用任何 C API，不能抛 `py::error_already_set`。
6. C++ 线程回调 Python 先 `Py_IsInitialized()` 再 `py::gil_scoped_acquire`，所有 `py::object` 在 `acquire` 的作用域内创建和销毁，异常在离开作用域前接住（4.4 节 `CONCRETE_GPU_TRACE`）。
7. 持有 C++ `mutex` 时不要 `gil_scoped_acquire`；已经持有 GIL 时不要阻塞等待一个可能需要 GIL 才能推进的事件。
8. 析构可能很慢的对象（大 tensor、mmap 存储）在 Python 侧释放时先放 GIL（4.2 节 `THPVariable_clear`）。

**pybind11 vs C API vs `TORCH_LIBRARY`**

9. 进计算图的算子用 `TORCH_LIBRARY` 注册，让它可以被 `torch.compile` trace、注册 Meta/Autograd、按 DispatchKey 分发；工具函数用 pybind11 `m.def`。不要用 pybind11 直接绑一个算子然后自己 `if (is_cuda)`。
10. 用 pybind11 时 `#include <torch/extension.h>`（它拉进 `torch/csrc/utils/pybind.h` 的所有 caster），函数签名直接用 `at::Tensor`、`c10::Device`、`at::IntArrayRef`。`IntArrayRef` 参数不能存下来（7.3 节）。
11. 不要给 `at::Tensor` 写 `py::class_`——它已经有 caster，而且 `torch.Tensor` 的 Python 类型是 C API 定义的，两者会冲突。
12. `py::arg` 的默认值在绑定时就被转成 Python 对象；默认值的类型必须先有 caster（枚举先 `py::enum_`）。
13. 需要 `abi3`（一个 wheel 支持多个 Python 版本）就不能用 `libtorch_python.so`——也就不能用 pybind11 里的 PyTorch caster——只能走 `TORCH_LIBRARY`（10.5 节）。

**ABI**

14. 报 `undefined symbol`，第一步 `c++filt`，看三件事：符号在不在目标库里（`nm -D lib.so | grep`）、参数类型里有没有 `__cxx11`（C++ ABI 不一致）、函数是不是在这个 PyTorch 版本里存在（版本不一致）。
15. 报 `version 'GLIBCXX_3.4.x' not found`，是运行时 `libstdc++.so.6` 太旧或者 `LD_LIBRARY_PATH` 里排前面的那个太旧；`strings ... | grep GLIBCXX` 对比。
16. 扩展的构建脚本里钉死 PyTorch 版本、wheel 版本号里带上 CUDA 版本（vLLM 的做法：`TORCH_SUPPORTED_VERSION_CUDA` + `+cu129`），不要假设一个 wheel 能跨 PyTorch 小版本用——除非它是 9.3 节的 stable ABI 构建。
17. 不要自己传比 `cpp_extension` 的 `-std=c++17`（v2.10.0）更低的标准去覆盖它，不要自己传 `-D_GLIBCXX_USE_CXX11_ABI`（v2.10.0 已无此开关；在 ≤ 2.7 上要传就传和 `torch._C._GLIBCXX_USE_CXX11_ABI` 一致的值）。
18. 用 clang 编 Linux 扩展时不要 `-stdlib=libc++`；PyTorch 用 libstdc++。
19. `TORCH_DONT_CHECK_COMPILER_ABI=1` 是关掉警告，不是修复问题。

**生命周期交叉**

20. 一个 C++ 对象如果同时被 Python 和 C++ 持有、且析构很慢或需要 GIL，用 `torch::impl::destroy_without_gil` 做 `shared_ptr` 删除器，或者按 `PyInterpreterVTable::decref` 的方式在析构里自己判断并获取 GIL。
21. 自定义的 `PyTypeObject`（或 `py::class_` 加 `py::dynamic_attr()`）如果持有其他 Python 对象，要实现 `tp_traverse`/`tp_clear`，并且只报告自己**独占**的引用（6.3 节 NOTE [PyObject Traversal]）。

**跨边界时容易想当然的几处**

22. `PyObject*` 是布局公开的真实地址，扩展直接解引用——所以 CPython 版本一变扩展就要重编（`abi3` 除外）。
23. 函数返回时不会有谁替你释放引用：每个 new reference 都要有人 `DECREF`，borrowed reference 则不保证对象还活着。
24. C++ 异常可以在 pybind11 边界上自动翻译，但**不能**穿过 C API 风格的函数（`THPVariable_xxx`）——那些函数要用 `HANDLE_TH_ERRORS` 包住；也不能穿过 `extern "C"` 回调、析构函数、`noexcept` 函数。
25. 一个 C++ 扩展要同时匹配三层 ABI（CPython、标准库、PyTorch），每一层都能让 `import` 失败；能加载也不代表布局一致。

## 十四、本文小结

本文围绕 Python 与 C++ 两个运行时的边界，把 PyTorch 把 `Tensor` 暴露给 Python 的机制拆开了一遍。要点：

**Python C API**：`PyObject_HEAD` 前缀继承让 C++ 对象可以嵌进 Python 对象（`THPVariable::cdata`）；引用分 new/borrowed/stolen 三种约定，`THPPointer` 和 `py::object` 是它的 RAII 化；GIL 是操作任何 `PyObject` 的前提，从 Python 进来的调用默认持有；`PyTypeObject` 是一张函数表，`tp_dealloc`/`tp_traverse`/`tp_clear` 决定生命周期和 GC 行为。

**pybind11**：`PYBIND11_MODULE` 生成 `extern "C"` 的 `PyInit_` 入口；`type_caster<T>` 用模板为每个类型生成 `load`/`cast`，`m.def` 一行触发一整套实例化；`py::handle`/`py::object` 对应 borrowed/owned；异常翻译器把 `c10::Error` 族映射到对应的 Python 异常类，C API 风格函数用 `HANDLE_TH_ERRORS` 做同样的事。

**GIL 守卫**：`gil_scoped_release` 是 `PyEval_SaveThread/RestoreThread` 的 RAII；进 kernel 前释放、参数转换必须在此之前；释放后不能碰任何 `PyObject`——包括析构 `py::object`；库内部需要碰的地方（`PyInterpreterVTable::decref`）自己临时获取。

**`THPVariable`**：`Tensor` 用 C API 而不用 pybind11，因为需要透明子类化、自定义元类、双向持有与同一性、GC 集成、`PythonArgParser` 的性能。`THPVariable_Wrap` = 查 `pyobj_slot` + `tp_alloc` + placement new + `PyObjectPreservation::init_*`；`THPVariable_Unpack` = 前缀 cast + 借用；`THPVariable_dealloc` = 显式析构 + `tp_free`。`libc10` 通过 `python_stub.h` 的前向声明和 `PyInterpreterVTable` 的虚接口，在不链接 Python 的情况下持有并操作 `PyObject*`。

**双向持有**：`kHasPyObject` 位 + "C++ 计数 1 → 2 时 `Py_INCREF`、2 → 1 时 `Py_DECREF`"保证只要 C++ 侧还有别的引用，Python 包装对象就活着且唯一；Python 对象走到 `tp_dealloc` 时 C++ 计数必为 1。环靠 `tp_traverse` 报告给 CPython GC，只能报告独占的引用。（PyTorch 2.x 中的变化：旧版 `owns_pyobj` + resurrection 方案已被替换。）

**核心问题的答案**：`torch.ops.myops.op(t)` 一次往返，输入 3 次类型转换（`PyObject*` → `Tensor` → `IValue` → `const Tensor&`），输出 2 次（`Tensor` → `IValue` → `PyObject*`）；输入的 C++ 计数 1 → 2 → 1，Python 计数经钩子 +1/-1；GIL 在参数转换和结果转换时持有、kernel 执行时释放、钩子需要时临时获取。没有一步拷贝数据。

**`TORCH_LIBRARY` vs pybind11**：进计算图的算子必须走 `TORCH_LIBRARY`——可 trace、可注册 Meta/Autograd、可按 DispatchKey 分发、不依赖 `libtorch_python`。vLLM 全部如此，`REGISTER_EXTENSION` 只造一个空模块触发静态注册。v2.10.0 的 `torch/csrc/stable/` 在此之上再加一层 C shim（`STABLE_TORCH_LIBRARY`、`TORCH_BOX`、`torch::stable::Tensor`），目标是一个 `.so` 跨 PyTorch 版本；这层还年轻，覆盖面有限，vLLM 0.15 尚未使用，仍走 `TORCH_LIBRARY` 并钉死 PyTorch 版本。

**ABI**：三层——CPython（`cp312`/`abi3`）、C++ 标准库（`_GLIBCXX_USE_CXX11_ABI` 的 `__cxx11` inline namespace、`GLIBCXX_3.4.x` 符号版本、libstdc++ vs libc++）、PyTorch 自身（版本、编译器、CUDA）。`c++filt` 是第一诊断工具。PyTorch 2.6/2.7 随 manylinux_2_28 切到 CXX11 ABI，v2.10.0 已经删掉了这个开关（`torch._C._GLIBCXX_USE_CXX11_ABI` 恒 `True`，`cpp_extension.py` 不再传 `-D`）。`cpp_extension.py` 自动处理头文件、链接库、`-std=c++17`、`TORCH_EXTENSION_NAME`，检查编译器种类、GCC ≥ 5、CUDA 大版本和 host 编译器区间；不检查也检查不了"PyTorch 版本一致"。

《构建、调试与测试工具链》是工程闭环：这些 `.so` 怎么用 CMake 可靠地编出来、`import` 崩了怎么用 gdb/lldb 从 Python 进程一路断到 C++ kernel、怎么用 sanitizer 抓本篇提到的那些 use-after-free 和引用计数错误、怎么给 mini-c10 补上 gtest。

## 十五、自测

1. borrowed reference 与 owned reference 差在哪？`PyList_GetItem` 与 `PyObject_GetAttr` 各返回哪种？忘了会怎样？

   <details markdown="1"><summary>答案</summary>

   borrowed 不属于你、不能 `DECREF`、不能存过所有者的生命期；owned 属于你、用完必须 `Py_DECREF`。`PyList_GetItem` 返回 borrowed，`PyObject_GetAttr` 返回 owned（新引用）。owned 忘 DECREF 泄漏，borrowed 多 DECREF 提前释放、随机崩溃。pybind11 的 `py::object` 用 RAII 把这件事自动化。

   </details>

2. 一个 C++ 函数要跑 2 秒的 CPU 计算，不释放 GIL 会怎样？释放后还能碰 `PyObject` 吗？

   <details markdown="1"><summary>答案</summary>

   整个解释器的其他线程（包括数据加载、日志、服务线程）全部停 2 秒；`gil_scoped_release` 期间**不能**调用任何 Python C API 或触碰 `PyObject`（包括让 `py::object` 析构），只能操作纯 C++ 数据；需要时 `gil_scoped_acquire` 再拿回来。

   </details>

3. C++ 抛出 `std::runtime_error` / `c10::Error` 穿过 pybind11 边界会怎样？手写 C API 的绑定呢？

   <details markdown="1"><summary>答案</summary>

   pybind11 在调用桩里 `catch` 并翻译成 Python 异常（`RuntimeError`，PyTorch 注册了 `c10::Error` → 对应异常的翻译器），正常传回 Python；手写 C API 必须自己 `try / catch` 并 `PyErr_SetString` 后返回 `nullptr`——PyTorch 用 `HANDLE_TH_ERRORS` / `END_HANDLE_TH_ERRORS` 宏包住。C++ 异常穿进 CPython 是未定义行为。

   </details>

4. C++ 对象持有一个 `py::object`（比如回调），Python 侧又持有这个 C++ 对象的包装——会有什么问题？怎么让 Python 的环 GC 处理它？

   <details markdown="1"><summary>答案</summary>

   形成跨语言引用环，双方计数都不到 0，泄漏；C++ 类型要实现 `tp_traverse`（报告自己持有的 `PyObject*`）与 `tp_clear`，Python 的分代 GC 才能发现并打破这个环。`THPVariable` 对 `grad_fn` 上的 Python hook 就这么做。

   </details>

5. 同一份扩展源码在 PyTorch 2.4 编译、在 2.5 上加载，可能在哪三层坏掉？哪一层有稳定接口可用？

   <details markdown="1"><summary>答案</summary>

   CPython ABI（`PyObject` 布局、限制 API 之外的函数随版本变）；libstdc++ ABI（`_GLIBCXX_USE_CXX11_ABI` 与 `std::string` 布局）；libtorch 自身 ABI（`at::Tensor` / `TensorImpl` 布局、函数签名随版本变，最常坏）。前者有 limited API，最后一层用 `torch/csrc/stable/c/shim.h` 的 C 接口才能跨版本。

   </details>

[^q0]: `PyObject_HEAD` 是每个 Python 对象开头的两个字段：引用计数 `ob_refcnt` 和类型指针 `ob_type`。`THPVariable` 是一个以 `PyObject_HEAD` 开头、后面跟一个 `at::Tensor` 成员的 C 结构体——Python 解释器只看头部，把它当普通对象计数与分发；C++ 代码则拿整个结构体，读后面的 `at::Tensor`。「嵌」就是结构体内存布局上的前缀兼容。详见[第二章](#二python-c-api-基础pyobject引用计数gilpyobject_call)、[第五章](#五pytorch-如何绑定-tensorthpvariable-直接用-c-api为什么)。
[^q1]: `THPVariable_Wrap` 返回的是一个**新引用**（计数已 +1），调用者负责在用完后 `Py_DECREF`，或立即交给 `py::object` / `THPObjectPtr` 这类 RAII 包装；忘了就泄漏。`THPVariable_Unpack` 返回的引用指向 `THPVariable` 结构体里的成员，它活到那个 Python 对象被释放为止——所以只要调用期间持有该 `PyObject` 的引用（参数通常是借用引用，调用者保证存活）就安全，跨越调用保存下来就不安全。详见[第二章](#二python-c-api-基础pyobject引用计数gilpyobject_call)、[第五章](#五pytorch-如何绑定-tensorthpvariable-直接用-c-api为什么)。
[^q2]: GIL 保护的是 Python 解释器的状态（对象计数、字典、字节码执行），不是 C++ 内存。`self` 那个 `at::Tensor` 是 C++ 对象，只要有人持有它的引用计数它就活着；`self.contiguous()` 完全在 C++ 里跑，不碰 `PyObject`。规则是：放掉 GIL 之后不能碰任何 `PyObject*`、不能 `Py_INCREF/DECREF`，但可以随便用已经取出来的 C++ 值。详见[第四章](#四gil-的释放与获取gil_scoped_release--gil_scoped_acquire)。
[^q3]: 两者都用：`torch.library`、JIT、分布式和大部分 `torch._C._xxx` 工具函数走 pybind11 省事；`Tensor`（以及 `torch.device`、`torch.dtype` 等类型）用手写 C API，对 `Tensor` 来说是因为它需要 pybind11 给不了的东西——`PyObject` 与 `TensorImpl` 的双向持有（`pyobj_slot`）、可被子类化的 Python 类型、与 GC 协作的循环引用处理，以及每次调用几十纳秒级的开销控制。详见[第三章](#三pybind11-的工作方式模板生成胶水代码)、[第五章](#五pytorch-如何绑定-tensorthpvariable-直接用-c-api为什么)、[第六章](#六python-对象与-c-对象的双向持有pyobj_slotkhaspyobject-与循环引用)。
[^q4]: 这对宏展开成一个 `try { ... } catch (...)`：捕获 `c10::Error`、`std::exception` 等 C++ 异常，按类型调用 `PyErr_SetString` 之类的 C API 设置 Python 异常对象与消息（保留 C++ 栈信息在 `TORCH_SHOW_CPP_STACKTRACES=1` 时），然后返回 `nullptr` 让解释器知道出错了。C++ 异常绝不能穿过 C API 边界——那是未定义行为。详见[第三章](#三pybind11-的工作方式模板生成胶水代码)的「异常翻译」一节。
[^q5]: 符号名里的 `__cxx11` 表示你的扩展是用新 libstdc++ ABI（`_GLIBCXX_USE_CXX11_ABI=1`）编译的，而这份 `libc10.so` 是用旧 ABI 编的（或反之）：`std::string` 在两种 ABI 下是不同类型，mangled 名不同，动态链接器按名字找当然找不到。解法是让扩展与 torch 的 ABI 标志一致：PyTorch 2.7 及之前由 `torch.utils.cpp_extension` 按 `torch._C._GLIBCXX_USE_CXX11_ABI` 自动传 `-D`；v2.10.0 只剩新 ABI 一种，不要自己加 `-D_GLIBCXX_USE_CXX11_ABI=0`。详见[第十章](#十abiname-mangling_glibcxx_use_cxx11_abiglibcxx_34x-与-manylinux)、[第十一章](#十一扩展与-pytorch-之间的-abi-契约torchutilscpp_extension-检查了什么)。
[^q6]: 以 `torch.ops.myops.op(t)` 为例：输入 `t` 经 3 次类型转换（`PyObject*` → `at::Tensor`（`THPVariable_Unpack`）→ `IValue` 压栈 → boxed kernel 里解包成 `const at::Tensor&`），输出 2 次（`at::Tensor` → `IValue` → `PyObject*`（`THPVariable_Wrap`））——全是句柄级操作，没有一步拷贝数据。输入的 `TensorImpl` C++ 计数 1 → 2（进栈）→ 1（出栈）；它的 Python 计数在用户看来不变，但 1 → 2 / 2 → 1 的钩子引起一次 `Py_INCREF` 与一次 `Py_DECREF`。原生算子 `torch.add` 不经过 `IValue`，少两次转换。详见[第六章](#六python-对象与-c-对象的双向持有pyobj_slotkhaspyobject-与循环引用)、[第八章](#八回答核心问题一次-torchopsmyopsopt-的完整路径)。
[^q7]: 参数解析与结果转换时持有 GIL（要碰 `PyObject`）；kernel 执行期间由 `gil_scoped_release` 释放，返回前重新持有。特殊的一处：出栈时 C++ 计数 2 → 1 触发的 `decref_pyobject` 发生在无 GIL 区间，它内部用 `gil_scoped_acquire` 短暂拿回 GIL 做 `Py_DECREF` 再放掉。详见[第四章](#四gil-的释放与获取gil_scoped_release--gil_scoped_acquire)、[第八章](#八回答核心问题一次-torchopsmyopsopt-的完整路径)。
