---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（14）：测试与 benchmark——证明一个 kernel 又对又快"
subtitle: "Testing and Benchmarking: Proving a Kernel Correct and Fast"
tags: [CUDA, Testing, Benchmark, PyTorch, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-15
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.14.0、Triton v3.8.0 发布于本文日期之后。

kernel 写完，跑出来的数和 PyTorch 差不多，时间也比原来短一点。这还不能算写完。

「差不多」要差到多少才算错？「短一点」会不会只是这一次运气好？这一篇拿前面写过的 RMSNorm 当例子，把这两个问题查清楚。

> **测试全部通过，kernel 仍然读越了界；比原来快 4%，也可能只是噪声。怎样证明一个 kernel 又对又快？[^q0]**

## 一、总览

### 1. 本篇的主线

第二章先把 kernel 注册成 PyTorch 的算子，给它一个固定的入口，后面的测试和计时都从这里调用。第三章让这个入口在几代 GPU 上都能用。

第四、五章证明它对。第四章和一份慢而简单的参考实现比，算出容差该取多大。第五章找比数值找不到的错。

第六、七章证明它快。第六章把一个时间测准，第七章比较两个时间，判断差距是真的还是抖动。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先给 kernel 一个统一入口，再证明它对，最后证明它快
flowchart TB
    subgraph G1["先让别人能调用它（第二、三章）"]
        direction TB
        C2["<b>注册成算子（第二章）</b><br/>• 一行 schema、一个 CUDA 实现、一个 fake<br/>• 输入不连续时在 host 侧处理<br/>• opcheck 查注册得对不对"]
        C3["<b>一份代码跑几代 GPU（第三章）</b><br/>• 编译期：每代一份 SASS<br/>• 运行期：host 按 GPU 选入口<br/>• 只有新卡能用的路径要有退路"]
        C2 -->|"换一代 GPU 也要能调用"| C3
    end
    subgraph G2["证明它对（第四、五章）"]
        direction TB
        C4["<b>和参考实现比（第四章）</b><br/>• 参考实现：慢，但一眼能看出是对的<br/>• 容差从格式的位数推出来<br/>• 边界形状和不连续的输入"]
        C5["<b>容差看不见的错（第五章）</b><br/>• 多读了一个数，结果只差 0.07%<br/>• 多读了但没用上，结果一点不差<br/>• 竞争，没初始化的显存"]
        C4 -->|"数值全对，仍可能有错"| C5
    end
    subgraph G3["证明它快（第六、七章）"]
        direction TB
        C6["<b>测准一个数（第六章）</b><br/>• 五个噪声来源<br/>• 中位数与 p90<br/>• 离硬件上限多远"]
        C7["<b>快 4% 是真的吗（第七章）</b><br/>• 和谁比<br/>• 每版测几次，阈值取多少<br/>• 扫一遍形状，接进 CI"]
        C6 -->|"一个数测准了，再比两个数"| C7
    end
    C3 -->|"入口有了，开始测试"| C4
    C5 -->|"对了，再问快不快"| C6
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 a
    class C4,C5 b
    class C6,C7 c
```

**说明**：

- **注册**：告诉 PyTorch 这个 kernel 吃什么、吐什么，`torch.compile` 才能把它放进图里（[第二章](#二注册成算子)）。
- **几代 GPU**：driver 挑机器码，host 代码挑入口，两件事要分开写（[第三章](#三一份代码跑几代-gpu)）。
- **和参考实现比**：BF16 的默认容差是 1.6%，它从 BF16 的位数来，不是拍脑袋定的（[第四章](#四和参考实现比容差取多大)）。
- **容差看不见的错**：越界、竞争、没初始化，靠哨兵和 compute-sanitizer 查（[第五章](#五容差看不见的错)）。
- **测准一个数**：先去掉不属于 kernel 的时间，再报中位数（[第六章](#六测准一个数)）。
- **比较两个数**：单次测量有 2% 的抖动时，每版只测一次，常常会判错（[第七章](#七快-4-是真的吗)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 注册成算子 | 为什么要注册<br/>C++ 侧<br/>Python 侧<br/>opcheck 与 graph break |
| 三 | 几代 GPU | 编译期<br/>运行期 |
| 四 | 和参考实现比 | 参考实现<br/>容差<br/>误差的位置<br/>边界清单<br/>测试文件 |
| 五 | 容差看不见的错 | 多读一个数<br/>多读了但没用<br/>竞争<br/>没初始化<br/>怎样跑 |
| 六 | 测准一个数 | 五个噪声来源<br/>计时范围<br/>离上限多远 |
| 七 | 比较两个数 | 和谁比<br/>测几次<br/>脚本与 CI |
| 八 | 本文小结 | 执行全貌、要点与速查表 |
| 九 | 自测 | 6 道题 |

Table: 本文的章节安排

### 2. 数字与版本

版本是 PyTorch v2.14.0、Triton v3.8.0、vLLM v0.35.0、CUDA Toolkit 13.2。硬件按 A100：显存 2.0 TB/s，L2 40 MB。

kernel 用 NVCC 13.2 编译通过，没有在 GPU 上运行。误差的数字是在 CPU 上按同样的计算步骤模拟的，时间和抖动是推算或模拟，文中都会注明。

## 二、注册成算子

### 1. 为什么要注册

前几篇用 `load_inline` 把 kernel 变成一个 Python 函数，自己测够用。给别人用就不够了，因为 PyTorch 看不懂它：

- `torch.compile` 不知道它会返回什么形状，只好把计算图从这里断开，这叫 graph break；
- `torch.export` 没法把它存进导出的模型；
- PyTorch 不知道它有没有改动输入。

注册就是把这些信息告诉 PyTorch。一共三样：

| 要给的东西 | 回答什么 | 谁会用到 |
|---|---|---|
| schema，一行字符串 | 有哪些输入和输出，会不会改动输入 | 所有调用 |
| CUDA 实现 | 真正怎样算 | 真的执行时 |
| fake 实现 | 输出的形状、类型、步长 | `torch.compile`、`torch.export` |

Table: 注册一个算子要给 PyTorch 的三样东西

fake 实现只算「输出长什么样」，不算里面的数。编译器在执行之前就要把整张图的形状推一遍，这时手上没有真的数据。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：同一个入口，真的 tensor 走 CUDA 实现，没有数据的 tensor 走 fake 实现
flowchart TB
    py["<b>调用入口</b><br/>torch.ops.my_ops.rms_norm(x, w, eps)"]
    disp["<b>Dispatcher</b><br/>看输入是什么 tensor，选一个实现"]
    schema["<b>schema</b><br/>• 输入：x、w、eps<br/>• 输出：一个新的 Tensor"]
    cuda["<b>CUDA 实现</b><br/>发射 kernel"]
    fake["<b>fake 实现</b><br/>只给出形状、类型、步长"]
    eager["<b>直接执行</b><br/>得到真的结果"]
    compile["<b>torch.compile、torch.export</b><br/>算子成为图里的一个节点"]
    check["<b>opcheck</b><br/>测试时把这几条路各走一遍"]
    py --> disp
    schema -.->|"注册"| disp
    disp -->|"CUDA tensor"| cuda --> eager
    disp -->|"没有数据的 tensor"| fake --> compile
    check -.->|"检查"| disp
    classDef c fill:#e8f5e9,stroke:#2e7d32
    classDef f fill:#e3f2fd,stroke:#1565c0
    classDef s fill:#fff3e0,stroke:#b45309
    class cuda,eager c
    class fake,compile f
    class schema,check s
```

Dispatcher 怎样选实现、schema 还有哪些写法，见[《扩展 PyTorch（上）——C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)。这里只用最少的部分。

### 2. C++ 侧：kernel、host 包装、两行注册

kernel 是[《按行归约（上）》](/row-wise-reduction-shared-memory.html#3-rmsnorm-kernel)里的 RMSNorm：一个 block 算一行，256 个线程。为了让代码短一点，这里每个线程一次只读一个数。

```cpp title="my_ops.cu：RMSNorm kernel、host 包装与注册"
// my_ops.cu
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <cuda_bf16.h>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

template <int kThreads>
__global__ void rms_norm_kernel(const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ w,
                                __nv_bfloat16* __restrict__ y,
                                int d, long long x_row_stride, float eps) {
  static_assert(kThreads % 32 == 0, "block must be whole warps");
  constexpr int kWarps = kThreads / 32;
  __shared__ float red[kWarps];

  const long long row = blockIdx.x;
  // !ref op-row-stride
  const __nv_bfloat16* xr = x + row * x_row_stride;
  __nv_bfloat16* yr = y + row * static_cast<long long>(d);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;

  float ss = 0.f;
  // !ref op-square-loop +3
  for (int i = threadIdx.x; i < d; i += kThreads) {
    const float v = __bfloat162float(xr[i]);
    ss += v * v;
  }
  ss = warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? red[lane] : 0.f;
    v = warp_sum(v);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  const float inv = rsqrtf(red[0] / static_cast<float>(d) + eps);

  for (int i = threadIdx.x; i < d; i += kThreads) {
    const float v = __bfloat162float(xr[i]) * inv * __bfloat162float(w[i]);
    yr[i] = __float2bfloat16(v);
  }
}

at::Tensor rms_norm_cuda(const at::Tensor& x, const at::Tensor& w, double eps) {
  // !ref op-checks +5
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "rms_norm: expected CUDA tensors");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16,
              "rms_norm: only bfloat16 is supported");
  TORCH_CHECK(x.dim() == 2, "rms_norm: x must be 2-D [rows, d]");
  TORCH_CHECK(w.dim() == 1 && w.size(0) == x.size(1), "rms_norm: w must be [d]");

  const c10::cuda::CUDAGuard guard(x.device());
  // !ref op-contiguous
  const at::Tensor xc = (x.size(1) == 0 || x.stride(1) == 1) ? x : x.contiguous();
  const at::Tensor wc = w.contiguous();
  at::Tensor y = at::empty({x.size(0), x.size(1)}, x.options());   // 总是连续

  const long long rows = x.size(0);
  const int d = static_cast<int>(x.size(1));
  // !ref op-empty
  if (rows == 0 || d == 0) return y;                               // grid 不能为 0

  constexpr int kThreads = 256;
  auto stream = at::cuda::getCurrentCUDAStream();
  rms_norm_kernel<kThreads><<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
      d, static_cast<long long>(xc.stride(0)), static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

}  // namespace

// !ref op-schema +2
TORCH_LIBRARY(my_ops, m) {
  m.def("rms_norm(Tensor x, Tensor w, float eps) -> Tensor");
}

// !ref op-impl +2
TORCH_LIBRARY_IMPL(my_ops, CUDA, m) {
  m.impl("rms_norm", &rms_norm_cuda);
}
```

**说明**：

- [两段注册](#op-schema)写在文件末尾，`.so` 一加载就执行。第一段声明 schema，[第二段](#op-impl)把 CUDA 实现挂上去。schema 里的 `float` 对应 C++ 的 `double`。
- **会改动的参数要写成 `Tensor!`**。vLLM 的写法是 `rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()`，输出写进 `result`。漏写感叹号，编译器会以为输入没变，可能把后面的读提到前面去。这种写法由 Python 侧先分配好输出，方便反复用同一块显存。它没有返回值，连 fake 都不用写。
- [先检查输入](#op-checks)，不支持的类型直接报错。算出一个错的结果比报错糟糕得多。
- [行数为 0 时提前返回](#op-empty)，grid 为 0 的发射是非法的。

输入不连续时要小心。`x[:, :d]` 这样切出来的 tensor，一行里的数挨着，但行与行之间有空隙。[kernel 按 `x_row_stride` 跳到下一行](#op-row-stride)，不用拷贝就能处理。转置得到的 tensor，一行里的数也不挨着，[host 侧先抄成连续的](#op-contiguous)，多一次读写，但是结果正确。

![2 行 4 列的 x 在四种布局下，每个元素落在 storage 的哪个格子](/img/in-post/testing-and-benchmarking-a-kernel-storage-layouts.svg)

### 3. Python 侧：加载与 fake 实现

```python title="my_ops.py：编译加载，注册 fake 实现"
# my_ops.py
import os
import torch
from torch.utils.cpp_extension import load

_this_dir = os.path.dirname(os.path.abspath(__file__))

load(
    name="my_ops",
    sources=[os.path.join(_this_dir, "my_ops.cu")],
    extra_cuda_cflags=["-O3", "-lineinfo", "--use_fast_math"],
    # !ref py-not-module
    is_python_module=False,
)


@torch.library.register_fake("my_ops::rms_norm")
def _rms_norm_fake(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    torch._check(x.dim() == 2, lambda: "rms_norm: x must be 2-D")
    torch._check(w.dim() == 1 and w.shape[0] == x.shape[1], lambda: "rms_norm: w must be [d]")
    # !ref py-new-empty
    return x.new_empty(x.shape)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.ops.my_ops.rms_norm(x, w, eps)
```

- [`is_python_module=False`](#py-not-module)：这个 `.so` 不是 Python 模块，只要加载它，让里面的注册代码跑起来。
- [`new_empty`](#py-new-empty)：fake 返回的步长要和真的一样。真的实现总是返回连续的 tensor。换成 `empty_like(x)`，输入是转置过的，它就会跟着返回转置的步长，和真的对不上。
- fake 里不能读数据，`.item()`、`.tolist()` 都不行，因为根本没有数据。

### 4. opcheck：注册得对不对

`torch.library.opcheck` 拿一组输入，把几条路各走一遍。v2.14.0 默认做四项检查：

| 检查 | 查什么 | 常见的错 |
|---|---|---|
| `test_schema` | 声明和实际是否一致 | 改了输入却没写 `Tensor!`；说返回新的，其实返回了输入的 view |
| `test_autograd_registration` | 支持反向时，反向公式注册的位置对不对 | 公式挂错了 dispatch key |
| `test_faketensor` | fake 给的形状、类型、步长和真的是否一致 | 没注册 fake；用了 `empty_like` |
| `test_aot_dispatch_dynamic` | `torch.compile` 下的结果和直接执行是否一样 | 只在编译后才出现的错 |

Table: opcheck 的四项检查（PyTorch v2.14.0）

一组输入不够，形状和步长要各换几种：

```python title="check_ops.py：opcheck 与 graph break"
import torch
import my_ops  # noqa: F401

x = torch.randn(83, 769, dtype=torch.bfloat16, device="cuda")
w = torch.ones(769, dtype=torch.bfloat16, device="cuda")
op = torch.ops.my_ops.rms_norm

torch.library.opcheck(op, (x, w, 1e-6))
# !ref opcheck-transposed
torch.library.opcheck(op, (x.t().contiguous().t(), w, 1e-6))   # 步长反过来的输入


def f(x, w):
    return op(x, w, 1e-6) * 2.0


# !ref fullgraph
cf = torch.compile(f, fullgraph=True)
torch.testing.assert_close(cf(x, w), f(x, w))
```

[第二次 opcheck](#opcheck-transposed) 用步长反过来的输入，`empty_like` 那种错只有它能查出来。

[`fullgraph=True`](#fullgraph) 表示图一断就报错。报错之后想看断在哪里，有两个办法：

- `torch._dynamo.explain(f)(x, w)`：返回断了几处、每处的原因；
- 环境变量 `TORCH_LOGS="graph_breaks"`：在日志里列出每处的位置。

自己写的算子断图，最常见的原因是忘了注册 fake。

> [!NOTE] opcheck 不查算得对不对
> 它查的是注册信息。kernel 把平方和漏加一半，两条路的结果一样错，opcheck 照样通过。数值要靠第四章的测试。

## 三、一份代码跑几代 GPU

入口有了，用户的卡却不止一种。A100 用 `mma.sync`，H100 有 `wgmma`，到了 Blackwell 又换一套。要在两个地方做选择。

### 1. 编译期：每代一份 SASS

[《CUDA 与第一个 kernel》](/cuda-programming-model-and-first-kernel.html#5--arch-怎么选fatbin-与前向兼容)讲过，nvcc 可以给每一代各编一份 SASS，装进同一个 fatbin，driver 加载时自己挑。源码里用 `__CUDA_ARCH__` 区分正在给哪一代编：

```cpp title="用 __CUDA_ARCH__ 在编译期选代码"
__device__ __forceinline__ void load_tile(/* ... */) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ampere_cp_async_load(/* ... */);     // Ampere 起有 cp.async
#else
  generic_load(/* ... */);             // 更老的卡：同步加载
#endif
}
```

**这个宏只在编译 device 代码时有。** host 代码只编一遍，那时还不知道会跑在哪张卡上，要在运行时去问。

架构每多一种，编译时间和文件就多一份，所以只编需要的：

- PyTorch 扩展用环境变量 `TORCH_CUDA_ARCH_LIST="8.0;9.0"`；
- vLLM 用 CMake 变量 `CUDA_ARCHS`，再给每组 kernel 单独取交集。比如 Marlin 写 `8.0+PTX`，Machete 写 `9.0a`，用户要的架构里没有它能用的，这组就不编。

### 2. 运行期：host 按 GPU 选入口

```cpp title="host 侧按 compute capability 选入口"
#include <ATen/cuda/CUDAContext.h>

at::Tensor my_gemm(const at::Tensor& a, const at::Tensor& b) {
  const auto* props = at::cuda::getCurrentDeviceProperties();
  const int cc = props->major * 10 + props->minor;
  // !ref cc-hopper
  if (cc == 90) return my_gemm_sm90a(a, b);    // wgmma，只有 Hopper 有
  // !ref cc-ampere
  if (cc >= 80) return my_gemm_sm80(a, b);     // mma.sync，Ampere 起都能用
  TORCH_CHECK(false, "my_gemm requires compute capability >= 8.0, got ", cc);
}
```

**[Hopper 这一行](#cc-hopper)是 `== 90`，不是 `>= 90`。** `wgmma` 要编成 `sm_90a`，这种 SASS 和 PTX 都[只能在 Hopper 上用](/tensor-core-gemm-hopper-and-cutlass.html#六只属于一代的指令)。写成 `>= 90`，Blackwell 的 cc 是 100 或 120，也会走进来，然后报 `no kernel image is available`。[`mma.sync` 那一行](#cc-ampere)可以写 `>=`，它编出的 PTX 能由 driver 给以后的卡现场编译。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：两级选择：host 代码挑入口，driver 在 fatbin 里给这个入口挑机器码
flowchart TB
    subgraph R["运行期，host 代码：看 cc 挑入口"]
        direction LR
        A["<b>A100</b><br/>cc = 80"]
        H["<b>H100</b><br/>cc = 90"]
        B["<b>Blackwell</b><br/>cc = 100 或 120"]
    end
    subgraph F["编译期放进 fatbin 的东西，由 driver 挑"]
        direction LR
        S80["<b>my_gemm_sm80</b><br/>SASS sm_80"]
        P80["<b>my_gemm_sm80</b><br/>PTX compute_80"]
        S90["<b>my_gemm_sm90a</b><br/>SASS sm_90a"]
    end
    A -->|"入口 sm80，直接加载"| S80
    H -->|"入口 sm90a，直接加载"| S90
    B -->|"入口 sm80，driver 现场编译"| P80
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    class A,H,B a
    class S80,P80,S90 b
```

Python 侧问同一件事用 `torch.cuda.get_device_capability()`，返回 `(major, minor)`；纯 CUDA 用 `cudaDeviceGetAttribute`。

两条原则：

- **只有新卡能用的路径要有退路**。要么退回老一代的实现，要么在 Python 侧提前换后端并说清楚原因。
- **在 host 函数里选，不在 kernel 里选**。kernel 里不同代的差别用 `__CUDA_ARCH__`，编译时就定下来，运行时不多一条判断。

## 四、和参考实现比：容差取多大

### 1. 参考实现：慢，但一眼能看出是对的

kernel 算得对不对，要有一个标准答案。标准答案用 PyTorch 的基本算子拼：

```python title="RMSNorm 的参考实现"
def ref_rms_norm(x, w, eps):
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps) * w.float()).to(x.dtype)
```

全程用 FP32 算，最后才转回 BF16。三条规矩：

- **吃同一份输入**。kernel 拿到的是 BF16 的 `x`，参考也从这份 BF16 的 `x` 转成 FP32。从更精确的原始数据开始算，比出来的差里就混进了输入的舍入，那不是 kernel 的错。
- **不拿另一个快的 kernel 当标准**。比如 BF16 的 cuBLAS，它自己最后也要舍入一次。两边各舍入一次，差距叠在一起，分不清是谁的。
- **量化的 kernel，和反量化后的权重比**。原因和做法在[《量化 GEMM》](/quantized-gemm-w4a16-fp8-and-nvfp4.html)讲过：和没量化的权重比，看到的是量化误差。

### 2. 容差从 BF16 的格子来

两边都用 FP32 累加，为什么结果还不一样？因为加的顺序不同。kernel 是 256 个线程各加一份，再合起来；PyTorch 有它自己的顺序。浮点加法换个顺序，最后几位就会变。

FP32 里这点差别很小。但是最后要舍入成 BF16，BF16 的尾数只有 7 位，1 附近相邻两个数隔 0.0078。这一格叫 1 个 **ulp**。

![两个只差 0.0002 的 FP32 结果，舍入成 BF16 后差了一格；默认容差放过参考值附近的几格](/img/in-post/testing-and-benchmarking-a-kernel-bf16-ulp.svg)

两个 FP32 结果正好落在中点两侧，一个舍到 1.0000，一个舍到 1.0078。**差 0.0002，舍入后变成差 0.0078。** 所以正确的 kernel 也可能差一格，差两格就该怀疑了。

`torch.testing.assert_close` 判断的是：

$$\lvert \text{kernel} - \text{参考} \rvert \le \text{atol} + \text{rtol} \times \lvert \text{参考} \rvert$$

它对 BF16 的默认值是 `rtol=1.6e-2`、`atol=1e-5`。1.6% 大约是 2 到 4 格，留了一点余量。

真的够用吗？在 CPU 上按 kernel 的分组顺序算 RMSNorm，和参考比，每种宽度换 100 个随机种子：最大的相对误差是 0.78%，正好一格。**默认容差已经够了。**

> [!NOTE] Java 经验参照：并行求和的结果不逐位相同
> `DoubleStream.sum()` 的 Javadoc 写明，加法顺序故意不作规定，同样的输入可能得到不同的结果。所以测试里用 `assertEquals(expected, actual, delta)`，不用 `==`。kernel 的情形一样。对不上的一点：Java 的误差来自 `double` 的加法顺序，约 $$10^{-16}$$；这里还多了一次 BF16 舍入，容差要大十几个数量级，大小由尾数位数决定。

### 3. 换一种 kernel，容差跟着输出的格式走

| kernel | 参考 | rtol | atol | 差别从哪来 |
|---|---|---:|---:|---|
| BF16 逐元素、归一化 | FP32 算完转 BF16 | 1.6e-2 | 1e-5 | 最后一次舍入 |
| BF16 GEMM | FP32 `matmul` 再转 BF16 | 1.6e-2 | 1e-3 | 同上；接近 0 的输出要靠 atol |
| INT4、FP8 权重的 GEMM，输出 BF16 | 反量化后做 FP32 `matmul` | 1.6e-2 | 1e-3 | 和 BF16 GEMM 一样 |
| 输出 FP16 | FP32 算完转 FP16 | 1e-3 | 1e-5 | 尾数 10 位，1 ulp 约 1e-3 |
| 输出 FP32 | FP32 或 FP64 | 1e-5 左右 | 1e-5 | 只有累加顺序 |
| 量化，输出 INT8 或 FP8 | Python 逐行算 scale 再转 | 不用 | 差一格 | scale 要相等，量化值允许差一格 |
| top-k 选择 | 排序后取前 k 个 | 不用 | 不用 | 比集合，不比顺序；并列的要单独处理 |

Table: 各类 kernel 和谁比、容差取多大

- **atol 什么时候要放大**：GEMM 把 4096 个有正有负的乘积相加，典型的和是 64，但总有几个恰好抵消到 0 附近。这几个数的相对误差可以很大，绝对误差仍然很小，所以给一个和典型输出相比很小的 atol。
- **atol 不能随手放大**。输出本身就很小的 kernel，容差全由 atol 说了算。[softmax 的每个输出约 $$1/d$$](/row-wise-reduction-softmax-and-layernorm.html#1-容差会放过整行偏大的错误)，atol 取 1e-2，全输出 0 也能通过。
- **FP8 的测试数据要有大数**。纯正态分布的数据，整个 tensor 共用一个 scale 也看不出问题。让少数几个数乘 100，再比每行一个 scale 和整个 tensor 一个 scale 的误差。

> [!NOTE] vLLM 的容差比默认的宽
> v0.35.0 有一张统一的表（`vllm/ir/tolerances.py`）：BF16 是 `atol=1e-3, rtol=1.6e-2`，INT8 允许差 1。`test_layernorm.py` 里一部分用例写死 `atol=1e-2, rtol=1e-2`，注释说归一化里有归约，误差更大。这些值有意放宽，要照顾很多种卡和很多种实现。自己写一个 kernel，先用默认值；过不了，先找原因，再考虑放宽。

### 4. 误差在哪里，比误差多大更有用

测试没过，第一反应常常是把容差调大一点。先看一眼错在哪些位置：

![正常的舍入误差零星散布；bug 往往集中在某几行、最后几列，或者整体偏一个比例](/img/in-post/testing-and-benchmarking-a-kernel-error-patterns.svg)

```python title="看误差落在哪些行、哪些列"
rel = ((out.float() - ref.float()).abs() / ref.float().abs().clamp_min(1e-6))
bad = rel > 8e-3                          # 超过一格
print("行：", bad.sum(dim=1).nonzero().flatten()[:10].tolist())
print("列：", bad.sum(dim=0).nonzero().flatten()[:10].tolist())
print("平均比例：", (out.float().sum() / ref.float().sum()).item())
```

- **零星散布**，每处差一格：舍入，正常。
- **集中在某几行**：行与行的边界、一个 block 管几行的逻辑。
- **集中在最后几列**：宽度不是 8 的倍数，尾巴没处理好。
- **整体偏同一个比例**：归约漏加了一部分，或者 scale 用错了。

### 5. 边界清单

kernel 最容易错在作者没想到的输入上：

| 输入 | 会错在哪里 |
|---|---|
| 0 行、0 列 | grid 为 0，发射直接报错 |
| 1 行；宽度只有 8 | 大多数线程分不到数，归约时要当 0 加 |
| 宽度 769、5125 | 一次读 16 字节的 kernel 要另外处理尾巴 |
| 宽度 1000 | 假设是 2 的幂的树形归约 |
| 元素总数超过 $$2^{31}$$ | 用 `int` 算偏移会溢出 |
| 切片、转置、隔行取 | 步长不是默认值 |
| 不支持的类型 | 要报错，不能悄悄算错 |
| 原地修改的参数 | 参考要先跑，不然吃到的是改过的输入；改完的参数也要比 |

Table: 测试要覆盖的边界输入

再加两条：随机种子要固定，不然失败了复现不出来；同一份测试要在每一代 GPU 上都跑，退回老实现的那条路也要测到。

### 6. 完整的测试文件

```python title="test_rms_norm.py：和参考实现比"
# test_rms_norm.py
import pytest
import torch

import my_ops  # noqa: F401  编译加载并注册

BF16 = torch.bfloat16
ROWS = [1, 7, 83, 4096]
DIMS = [8, 768, 769, 1000, 4096, 5125]
LAYOUTS = ["contiguous", "sliced", "transposed", "row_strided"]
op = torch.ops.my_ops.rms_norm


def ref_rms_norm(x, w, eps):
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps) * w.float()).to(x.dtype)


def make_input(rows, d, layout):
    def rnd(*s):
        return torch.randn(*s, dtype=BF16, device="cuda")
    if layout == "contiguous":
        return rnd(rows, d)
    # !ref layout-sliced +1
    if layout == "sliced":                    # 行与行之间有空隙
        return rnd(rows, 2 * d)[:, :d]
    if layout == "transposed":                # 一行里的数不挨着
        return rnd(d, rows).t()
    return rnd(2 * rows, d)[::2]              # row_strided：隔行取


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("layout", LAYOUTS)
@torch.inference_mode()
def test_matches_reference(rows, d, layout):
    torch.manual_seed(0)
    x = make_input(rows, d, layout)
    w = torch.randn(d, dtype=BF16, device="cuda") * 0.1 + 1.0
    ref = ref_rms_norm(x, w, 1e-6)
    out = op(x, w, 1e-6)
    assert out.shape == ref.shape and out.is_contiguous()
    # !ref test-close
    torch.testing.assert_close(out, ref)      # BF16 默认：rtol=1.6e-2, atol=1e-5


@pytest.mark.parametrize("rows,d", [(0, 64), (3, 0)])
def test_empty(rows, d):
    x = torch.empty(rows, d, dtype=BF16, device="cuda")
    w = torch.ones(d, dtype=BF16, device="cuda")
    assert op(x, w, 1e-6).shape == (rows, d)


def test_rejects_wrong_dtype():
    x = torch.randn(4, 64, device="cuda")
    w = torch.ones(64, device="cuda")
    with pytest.raises(RuntimeError):
        op(x, w, 1e-6)


@pytest.mark.skipif(
    torch.cuda.get_device_properties(0).total_memory < 16 * 2**30,
    reason="needs >= 16 GiB",
)
@torch.inference_mode()
def test_more_than_int32_elements():
    rows, d = 2**20 + 1, 2048                 # 2.1e9 个元素，每个 tensor 4.3 GB
    x = torch.randn(rows, d, dtype=BF16, device="cuda")
    w = torch.ones(d, dtype=BF16, device="cuda")
    out = op(x, w, 1e-6)
    # !ref test-tail-rows
    torch.testing.assert_close(out[-4:], ref_rms_norm(x[-4:], w, 1e-6))


@pytest.mark.parametrize("rows,d", [(7, 769), (83, 4096)])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_opcheck(rows, d, layout):
    torch.manual_seed(0)
    x = make_input(rows, d, layout)
    w = torch.ones(d, dtype=BF16, device="cuda")
    torch.library.opcheck(op, (x, w, 1e-6))
```

运行 `pytest -v test_rms_norm.py`。第一个测试有 4 × 6 × 4 = 96 组输入。[用默认容差](#test-close)，不另外放宽。[超大的那组](#test-tail-rows)只比最后 4 行：偏移溢出最先错的就是它们，也省得再存一份 FP32 的参考。

## 五、容差看不见的错

上面的测试全过了，kernel 还可能有错。`assert_close` 只看输出的值，下面这几种错不一定改变它。

### 1. 多读了一个数，结果只差 0.07%

把 kernel 里[求平方和的循环](#op-square-loop)写错一个字符，`i < d` 写成 `i <= d`。每一行都多加了一项，也就是下一行的第一个数。

$$d$$ 个标准正态的数，平方和约为 $$d$$。多加一个约为 1 的数，占 $$1/d$$，开方之后减半。$$d = 769$$ 时是 0.07%，离 1.6% 的容差远得很。

在 CPU 上模拟这个错误，每种宽度 100 个种子：

| 宽度 $$d$$ | 正确版的最大误差 | 写错版的最大误差 | 100 次里被查出 |
|---:|---:|---:|---:|
| 8 | 0 | 65% | 100 次 |
| 64 | 约一格 | 12% | 100 次 |
| 769 | 约一格 | 1.55% | **0 次** |
| 4096 | 约一格 | 0.78% | **0 次** |
| 5125 | 约一格 | 0.78% | **0 次** |

Table: 平方和多加一个数，不同宽度下能不能查出来（CPU 模拟，83 行，默认容差）

**只用模型真实的宽度测，一次也查不出来。** 清单里放一个很小的宽度，这种错就藏不住。

### 2. 哨兵：让多读的那个数很显眼

小宽度能帮忙，但是有的 kernel 不支持小宽度，有的错只在大宽度才走到。更直接的办法是在不该读的地方放一个很大的数，叫**哨兵**：

![空隙是随机数时，多读一个数只让平方和变一点；空隙填 10000，平方和立刻变成一亿](/img/in-post/testing-and-benchmarking-a-kernel-sentinel.svg)

切片布局的行与行之间本来就有空隙，正好用来放。把测试里 [`sliced` 那两行](#layout-sliced)换成：

```python title="空隙里填哨兵"
    if layout == "sliced":
        buf = torch.full((rows, 2 * d), 1e4, dtype=BF16, device="cuda")
        buf[:, :d] = rnd(rows, d)
        return buf[:, :d]
```

同样的 CPU 模拟，$$d = 769$$ 时从 0 次变成 100 次全部查出。只改三行，以后每次跑测试都带着它。

### 3. 多读了但没用上，结果一点不差

还有一种错，哨兵也查不到。一次读 16 字节的 kernel，每次拿到 8 个 BF16。$$d = 769$$ 时最后一次只需要 1 个，剩下 7 个读进来又丢掉。

**输出每一位都正确，但是读越了界。** 平时没事，因为后面那几个字节通常也是能读的显存。哪天 tensor 正好落在一段显存的末尾，程序就崩了。

这要靠工具查。`compute-sanitizer` 不看结果，只看每一次访问合不合法，基本用法见[《CUDA 与第一个 kernel》](/cuda-programming-model-and-first-kernel.html#4-compute-sanitizer越界的是哪个线程)。它默认的工具 memcheck 会拿每个地址和 `cudaMalloc` 分配的范围对照。

直接在 PyTorch 里用，它什么也报不出来：

![上半：缓存分配器让多读的字节落在同一段显存里；下半：shared memory 上读和写之间少了一次 barrier](/img/in-post/testing-and-benchmarking-a-kernel-sanitizer-blind-spots.svg)

**原因是 PyTorch 自己管着一池显存。** 图的上半用第 1 小节多读 2 字节的例子：

- 7 行 769 列的 `x` 是 10766 字节。分配器按 512 字节取整，给它 11264 字节，从一段 2 MiB 的显存里切出来。
- memcheck 只知道那 2 MiB 是一次 `cudaMalloc`。最后一行多读的 2 字节还在这一段里，不算越界。
- 设环境变量 [`PYTORCH_NO_CUDA_MEMORY_CACHING=1`](https://docs.pytorch.org/docs/2.14/notes/cuda.html) 关掉这个池子，每个 tensor 各自 `cudaMalloc`，最后一行的多读就报出来了。

前 6 行多读到的是下一行的数，还在 `x` 里面，任何工具都不会报。所以哨兵和 memcheck 两个都要：哨兵管 tensor 里面，memcheck 管 tensor 外面。

> [!NOTE] 两块显存首尾相接时，memcheck 也会漏
> 两次分配的地址可能正好挨着，越过第一块的末尾就进了第二块，在工具看来仍然合法。数据大小正好是分配粒度的倍数时容易这样。769、5125 这种宽度会让末尾留出余量，也就更容易报出来。

### 4. 竞争：这一次恰好没撞上

行数很多时，常让一个 block 循环处理好几行：

```cpp title="一个 block 处理多行：循环末尾少了一次同步"
for (long long row = blockIdx.x; row < rows; row += gridDim.x) {
  // ... 求平方和，归约到 red[0]，__syncthreads()，读 red[0]，写这一行 ...
  __syncthreads();   // 少了这一句，就是下面说的竞争
}
```

`red[]` 每一行都重复用。少了最后这次同步，warp 0 可能已经开始算下一行，把新的部分和写进 `red[0]`；warp 7 却还没读上一行的结果，读到的就是错的。见上图的下半。

要 warp 7 恰好很久没被调度到，错误才会出现，测试里很难碰上。**racecheck 不等它发生**：它记下每次读写，发现同一个地址的读和写之间没有同步，就报出来。

### 5. 没初始化：读到的恰好是 0

一行很长时，可以拆给几个 block，用 `atomicAdd` 往同一块显存里累加。这块显存要先清零。用 `at::empty` 分配，里面是上一个使用者留下的东西。

单独跑测试时，它常常就是 0，结果全对。到了服务里，显存反复使用，结果就错了。**initcheck** 会报出「读了从来没写过的地址」。它也要关掉 PyTorch 的池子，不然别的 tensor 写过的字节都算写过了。

### 6. 把测试放进 compute-sanitizer 里跑

| 工具 | 查什么 | 为什么比数值查不出来 | 要不要关缓存分配器 |
|---|---|---|---|
| `memcheck`（默认） | 越界、没对齐的访问；加 `--leak-check full` 还查没释放的显存 | 多读到的是相邻的数据，或者没用上 | 要 |
| `racecheck` | shared memory 上的竞争，也就是 [WAW、WAR、RAW](# "tip: 写后写、读后写、写后读：同一地址被两个线程访问，至少一次是写，中间没有同步，结果取决于谁先到")；不查全局显存 | 这一次没撞上 | 不用 |
| `initcheck` | 读了没写过的全局显存 | 里面恰好是 0 | 要 |
| `synccheck` | `__syncthreads()` 这类同步用错，比如只有一部分线程会走到 | 行为没有定义，这张卡上可能照常跑完 | 不用 |

Table: compute-sanitizer 的四个工具

```bash title="在 compute-sanitizer 下跑测试"
export SAN="compute-sanitizer --error-exitcode 1"
export T="python -m pytest -x -q test_rms_norm.py"
PYTORCH_NO_CUDA_MEMORY_CACHING=1 $SAN --tool memcheck  $T -k "not int32"
PYTORCH_NO_CUDA_MEMORY_CACHING=1 $SAN --tool initcheck $T -k "matches_reference"
$SAN --tool racecheck $T -k "matches_reference"
$SAN --tool synccheck $T -k "matches_reference"
```

- **`--error-exitcode 1`**：查到错误就返回 1，可以直接当 CI 的一步。默认是返回 0。
- 编译时带了 `-lineinfo`，报错会指到源码的那一行。
- 它让每个 kernel 慢很多，所以跳过超大的那组输入。整个 Python 进程都会被查，PyTorch 自己的 kernel 也算在内。

## 六、测准一个数

结果对了，开始计时。先解决一个版本自己怎样测准。

### 1. 五个噪声来源

| 来源 | 会让数字怎样 | 怎样处理 |
|---|---|---|
| 第一次调用 | 混进编译、建句柄、分配显存，慢很多倍 | 先空跑几十次，不计时 |
| L2 里留着上次的数据 | 读的是 L2 不是显存，快得超过显存带宽 | 每次计时前写一大块显存，把 L2 冲掉 |
| 用 CPU 的时钟 | 混进发射和等待，几微秒的 kernel 能差一倍 | 用 GPU 上的 event |
| 偶尔被打断 | 一小部分特别慢，把平均值拉高 | 报中位数，再加 p90 |
| GPU 的频率在变 | 冷的时候快，热了慢，能差 10% 到 20% | 锁频；没有权限就两版交替测 |

Table: benchmark 的五个噪声来源

前四个在[《CUDA 与第一个 kernel》](/cuda-programming-model-and-first-kernel.html#六第一次测量)写 `bench` 时已经处理过。锁频用 `nvidia-smi -lgc <MHz>`，要管理员权限，测完用 `nvidia-smi -rgc` 解开。

**L2 冲不冲，看这个 kernel 平时怎么用。** 16 MiB 的权重能整个放进 A100 的 L2，连着测 100 次，后 99 次都没碰显存。真实推理里，两次用到同一份权重之间隔着整个模型，早被冲掉了，所以要冲。反过来，输入总是上一个 kernel 刚写出来的，不冲更接近实际。报数字时写明是哪一种。

> [!NOTE] Java 经验参照：JMH 的 warmup 与死代码消除
> JMH 把迭代分成 `@Warmup` 和 `@Measurement`，只统计后者，因为前几轮混着 JIT 编译。这里的空跑是同一回事。对不上的有两处：JMH 要防编译器把没人用的计算整个删掉，kernel 的输出写进显存，不会被删；反过来，冲 L2 在 JMH 里没有对应的步骤。

### 2. 哪些动作在两个 event 之间

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次 benchmark 的顺序：只有被测 kernel 落在两个 event 之间
flowchart TB
    warm["<b>空跑几十次，不计时</b><br/>• 编译、建句柄<br/>• 分配器热起来<br/>• GPU 升频"]
    subgraph iter["每次计时，重复很多次"]
        direction TB
        flush["<b>冲 L2</b><br/>写一块比 L2 大的显存"]
        start["<b>start event</b>"]
        kern["<b>被测 kernel</b>"]
        stop["<b>end event</b>"]
        flush --> start --> kern --> stop
    end
    stat["<b>统计</b><br/>• 每次的 end − start<br/>• 取中位数和 p90"]
    warm --> flush
    stop --> stat
```

冲 L2 排在 start 之前，时间不算进去。现成的工具有三个：

| 工具 | 冲不冲 L2 | 用什么计时 | 什么时候用 |
|---|---|---|---|
| `triton.testing.do_bench` | 冲，256 MB | GPU event | 一般情况 |
| `triton.testing.do_bench_cudagraph` | 不冲 | GPU event，很多次放进一张 CUDA graph 一起跑 | 几微秒的小 kernel |
| `torch.utils.benchmark.Timer` | 不冲 | CPU 时钟加同步，每块连跑很多次 | 看包括 Python 开销在内的总时间 |

Table: 三个现成的计时工具（Triton v3.8.0、PyTorch v2.14.0）

用 `do_bench` 有两处容易弄错：

- **`warmup=25, rep=100` 的单位是毫秒，不是次数。** 100 毫秒里能跑几次，由它自己估。
- **默认返回平均值**。要中位数，写 `return_mode="median"`；中位数和 p90 一起要，写 `quantiles=[0.5, 0.9]`。

`Timer` 的用法：

```python title="torch.utils.benchmark.Timer"
from torch.utils.benchmark import Timer
m = Timer(stmt="torch.ops.my_ops.rms_norm(x, w, 1e-6)",
          globals={"x": x, "w": w}).blocked_autorange(min_run_time=1.0)
print(m.median * 1e6, "us, iqr", m.iqr * 1e6)     # iqr：中间一半结果的宽度
```

要并排看几个结果，用同一个包里的 `Compare` 排成表。

vLLM 的 `benchmarks/kernels/benchmark_layernorm.py` 也用 CPU 时钟加同步，再取平均。kernel 有几十微秒以上，这样够用。

### 3. 离硬件上限多远

量出 85 µs，算快还是慢？单看这个数说不出来。拿下界去比：

$$\text{带宽利用率} = \frac{\text{要读写的字节} \div \text{显存带宽}}{\text{量到的时间}}$$

RMSNorm 每个元素读 2 字节、写 2 字节。两个形状在 A100 上：

| 形状 | 字节 | 下界 | 估计量到 | 带宽利用率 |
|---|---:|---:|---:|---:|
| 8192 × 4096，prefill | 134 MB | 67 µs | 85 到 95 µs | 70% 到 80% |
| 1 × 4096，decode | 16 KB | 0.008 µs | 几微秒 | 不到 1% |

Table: 两个形状的带宽利用率（A100，推算）

**第二行不是 kernel 写得差。** 只有一行，也就只有一个 block 在干活。两个 event 之间还有 GPU 处理这次发射、启动 block 的固定时间，比算这一行长得多。它靠[少发射几次](/fused-and-moe-kernels.html#2-decode时间就是读权重)解决，改 kernel 内部没有用。

以算力为瓶颈的 kernel，比如 GEMM，同样算：把分子换成运算量除以峰值算力。

## 七、快 4% 是真的吗

### 1. 和谁比

- **和现有的实现比**，证明新 kernel 值得用。对手要选强的：`torch.compile` 生成的 kernel，或者 vLLM 现在用的那个。只和 eager 比，它要发射好几个 kernel，赢了说明不了什么。
- **和自己的上一版比**，防止改坏。这一项放进 CI。

两边的输入、输出类型、步长要一样，编译的时间不算。报「快 2 倍」时带上利用率：倍数随对手好坏变，利用率不会。

### 2. 测一次就下结论，经常会错

锁不了频时，同一个 kernel 这一次测和下一次测，中位数也能差 1% 到 2%。下面模拟 2% 的抖动，新版真的快 4%：

![新旧两版各测 20 次：旧版自己的前两次就差了 5%，两版的分布大片重叠](/img/in-post/testing-and-benchmarking-a-kernel-noise.svg)

只看旧版的第 1 次和第 2 次，会以为它慢了 5%，其实一个字都没改。

把判断规则定成「中位数慢了 3% 就算变慢」，看每版测几次才靠得住：

| 每版测几次，取中位数 | 其实没变，误报变慢 | 真的慢了 4%，能抓到 | 扫 20 个形状，至少一个误报 |
|---:|---:|---:|---:|
| 1 | 15% | 64% | 96% |
| 3 | 6% | 70% | 70% |
| 5 | 3% | 75% | 41% |
| 9 | 0.5% | 80% | 10% |

Table: 每版测几次与判断的可靠程度（模拟，单次抖动 2%，阈值 3%）

- **只测一次**，没变化也有 15% 的机会被判成变慢。
- **一次扫 20 个形状**，机会多了 20 倍，几乎一定有一个误报。所以报出来的形状要单独再测一遍，仍然超过才算。

> [!NOTE] 想分清更小的差距，要多测几次
> 每版的次数约为 $$n \approx 2 \left( \dfrac{2.8 \times \text{抖动}}{\text{要分清的差距}} \right)^2$$。2.8 对应 5% 的误报率和 80% 的把握，按平均值算；取中位数还要再多一些。抖动 2%，分清 4% 要 4 次，分清 2% 要 16 次。差距减半，次数变 4 倍。先把抖动压下去，比多测划算。

### 3. 两版交替着测

先把旧版测完 5 次，再测新版 5 次，还有一个问题：GPU 越跑越热，频率慢慢降，后测的那个吃亏。

**交替着测**：旧、新、旧、新。频率变慢时两边一起慢，差距不受影响。

### 4. 扫一遍形状

一个形状上快，不说明别的形状也快。至少扫三样：

- **行数**：1、16、256、4096、8192，从 decode 到 prefill；
- **宽度**：模型常用的 2048、4096、8192，加一个 5125 这样不整齐的；
- **类型**：支持几种就测几种。

### 5. 完整的脚本

```python title="bench_rmsnorm.py：交替测，扫形状，和存下的结果比"
# bench_rmsnorm.py
import argparse
import json
import statistics
import sys

import torch
import torch.nn.functional as F
import triton.testing

import my_ops  # noqa: F401

BF16 = torch.bfloat16
PEAK_TBPS = {"A100": 2.0, "H100": 3.35}
SHAPES = [(r, d) for r in (1, 16, 256, 4096, 8192) for d in (2048, 4096, 5125, 8192)]


def bench_us(fn):
    # !ref bench-quantiles
    p50, p90 = triton.testing.do_bench(fn, warmup=25, rep=100, quantiles=[0.5, 0.9])
    return p50 * 1e3, p90 * 1e3            # 毫秒转微秒


def run(rows, d, peak, rounds):
    x = torch.randn(rows, d, dtype=BF16, device="cuda")
    w = torch.randn(d, dtype=BF16, device="cuda") * 0.1 + 1.0
    # !ref bench-baseline +2
    base = torch.compile(lambda: F.rms_norm(x, (d,), w, 1e-6), fullgraph=True)
    ours = lambda: torch.ops.my_ops.rms_norm(x, w, 1e-6)  # noqa: E731
    base()                                 # 触发编译

    b, o = [], []
    # !ref bench-alternate +2
    for _ in range(rounds):
        b.append(bench_us(base))
        o.append(bench_us(ours))
    med = lambda v, i: statistics.median(t[i] for t in v)  # noqa: E731
    bound = (rows * d * 4 + d * 2) / (peak * 1e12) * 1e6
    return dict(rows=rows, d=d, base=med(b, 0), ours=med(o, 0), p90=med(o, 1),
                # !ref bench-spread
                spread=(max(t[0] for t in o) / min(t[0] for t in o) - 1) * 100,
                bw=bound / med(o, 0) * 100)


def show(r):
    print(f"{r['rows']:>5} x {r['d']:<5} base {r['base']:8.1f}  ours {r['ours']:8.1f} "
          f"p90 {r['p90']:8.1f} us  x{r['base'] / r['ours']:.2f}  "
          f"spread {r['spread']:.1f}%  BW {r['bw']:.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", choices=list(PEAK_TBPS), default="A100")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--save")
    ap.add_argument("--compare")
    ap.add_argument("--threshold", type=float, default=3.0, help="percent")
    a = ap.parse_args()
    torch.manual_seed(0)
    peak = PEAK_TBPS[a.gpu]

    results = [run(r, d, peak, a.rounds) for r, d in SHAPES]
    for r in results:
        show(r)
    if a.save:
        with open(a.save, "w") as f:
            json.dump(results, f, indent=2)
    if a.compare:
        with open(a.compare) as f:
            old = {(r["rows"], r["d"]): r["ours"] for r in json.load(f)}
        slower = lambda r: (r["ours"] / old[r["rows"], r["d"]] - 1) * 100 > a.threshold  # noqa: E731
        suspects = [r for r in results if slower(r)]
        # !ref bench-recheck
        confirmed = [q for q in (run(r["rows"], r["d"], peak, 9) for r in suspects) if slower(q)]
        for r in confirmed:
            print("REGRESSION", r["rows"], r["d"], f"{old[r['rows'], r['d']]:.1f} -> {r['ours']:.1f} us")
        sys.exit(1 if confirmed else 0)
```

- **[中位数和 p90](#bench-quantiles)** 由 `do_bench` 给出，它每次都会冲 L2，单位是毫秒。
- **[对手](#bench-baseline)**是 `torch.compile` 过的 `F.rms_norm`，不是 eager。
- **[交替](#bench-alternate)**：每轮先测对手再测自己，5 轮取中位数。
- **[`spread`](#bench-spread)**：5 轮里最慢比最快多百分之几。它比你要分清的差距还大，这组结果就不能用。
- **[再测一遍](#bench-recheck)**：超过阈值的形状加到 9 轮重测，还超过才报。

改 kernel 之前跑 `--save old.json`，改完跑 `--compare old.json`。确认变慢时返回 1，可以接进 CI。

`--compare` 比的是两次不同时间的运行，交替测保护不了它，所以两次要在同一台机器上接着跑。要分清很小的差距，就把新旧两版用不同的库名注册进同一个进程，直接交替。

### 6. 放进 CI

- **数值测试**每次都跑，compute-sanitizer 很慢，放到每天一次。
- **性能测试**只挑几个关键形状。CI 的机器常和别的任务共用，抖动更大，阈值放到 5% 到 10%。
- 阈值放宽了，慢慢变差就看不出来：每次慢 2%，十次之后慢 22%。所以隔一段时间，和一个固定的老版本比一次。

## 八、本文小结

### 1. 执行全貌回顾

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：改完一个 kernel 之后依次过哪几关，每一关拦下什么
flowchart TB
    K["<b>改完 kernel，编译</b>"]
    O["<b>opcheck</b><br/>拦下：schema 写错，fake 和真的不一致"]
    R["<b>和 FP32 参考比</b><br/>• 边界形状、四种布局<br/>• 空隙里放哨兵<br/>• 拦下：算错、尾巴、偏移溢出"]
    S["<b>compute-sanitizer</b><br/>• 关掉缓存分配器跑 memcheck、initcheck<br/>• 再跑 racecheck、synccheck<br/>• 拦下：越界、竞争、没初始化"]
    B["<b>交替测 5 轮，扫 20 个形状</b><br/>看倍数、spread、带宽利用率"]
    D{"有形状慢了 3% 以上？"}
    E["<b>只对这些形状测 9 轮</b>"]
    F["<b>还是慢：真的变慢了</b><br/>回去剖析"]
    G["<b>通过</b><br/>存下这次的结果，下次和它比"]
    K --> O --> R --> S --> B --> D
    D -->|"有"| E
    D -->|"没有"| G
    E -->|"仍然超过"| F
    E -->|"没有了，是抖动"| G
```

| 对象 | 谁产生 | 存在哪里 | 活多久 |
|---|---|---|---|
| schema 和两个实现 | `.so` 加载时、`register_fake` | Dispatcher 的表 | 整个进程 |
| 每代的 SASS、PTX | nvcc | `.so` 里的 fatbin | 随文件 |
| 参考结果 | FP32 基本算子 | 显存 | 一个测试用例 |
| 哨兵 | 测试的 `make_input` | 行与行的空隙里 | 一个测试用例 |
| 访问记录 | compute-sanitizer | 工具自己的显存 | 一次运行 |
| 基线 `old.json` | 上一版的 benchmark | 磁盘 | 到下次更新基线 |

Table: 测试与计时过程里各对象的产生者、存放位置与寿命

### 2. 要点回顾

- **注册给三样东西**：schema、CUDA 实现、fake。fake 的步长也要和真的一样。
- **`sm_90a` 的入口用 `== 90` 选**，写成 `>=` 会在 Blackwell 上报错。
- **容差由输出的格式决定**。BF16 一格 0.78%，正确的 RMSNorm 最多差一格，默认的 1.6% 够用。
- **误差集中在某几行、某几列，或者整体偏一个比例**，不要调容差，去找 bug。
- **比数值查不出越界**。空隙里放哨兵，再用 memcheck；在 PyTorch 里要先关掉缓存分配器。
- **测一次不能下结论**。交替测，至少 5 轮，报出来的形状再测一遍。
- **倍数之外要报利用率**，它说明离硬件上限还有多远。

### 3. 速查表

| 要查什么 | 怎么做 |
|---|---|
| 注册对不对 | `torch.library.opcheck`，形状和步长各换几种 |
| 图断没断 | `torch.compile(f, fullgraph=True)`；`torch._dynamo.explain`；`TORCH_LOGS="graph_breaks"` |
| 算得对不对 | 同一份输入转 FP32 算参考，`assert_close` 用默认容差 |
| 边界 | 0 行、1 行、宽 8、769、1000、5125、超过 $$2^{31}$$ 个元素、切片、转置、隔行 |
| tensor 里面多读 | 空隙填 1e4 |
| tensor 外面多读 | `PYTORCH_NO_CUDA_MEMORY_CACHING=1`，memcheck |
| 竞争、没初始化 | racecheck；关缓存分配器跑 initcheck |
| 时间 | `do_bench(quantiles=[0.5, 0.9])`，参数单位是毫秒 |
| 是不是真的变了 | 交替 5 轮取中位数，阈值 3%，可疑的 9 轮重测 |

Table: 证明一个 kernel 又对又快的速查表

| 出现什么 | 先查什么 |
|---|---|
| 误差恰好一格，零星散布 | 正常 |
| 测试都过，服务里偶尔算错 | 竞争、没初始化 |
| 换个 shape 才崩 | 尾巴越界；步长没处理 |
| 报 `no kernel image is available` | fatbin 里没有这一代能用的；入口选错 |
| `torch.compile` 后图断了 | fake 没注册 |
| 算出的带宽超过 2 TB/s | 没冲 L2 |
| 小形状利用率不到 1% | 固定的发射开销，正常 |

Table: 测试和计时时的常见问题

到这里，一个 kernel 从写出来到证明它又对又快，全走完了。这些 kernel 几乎都是用 CUDA 和 Triton 写的。同一件事还有哪些写法，各自替你做了什么，下一篇[《Kernel DSL 的版图》](/kernel-dsl-landscape-one-gemm-nine-ways.html)用同一个 GEMM 对照着看。

## 九、自测

1. BF16 的默认相对容差是 1.6e-2。正确的 RMSNorm kernel 最多差多少？为什么 FP32 里只差 0.0002，最后会差 0.0078？

   <details markdown="1"><summary>答案</summary>

   最多差一格，相对误差不超过 0.78%。BF16 尾数 7 位，1 附近相邻两个数隔 0.0078。两个 FP32 结果落在中点两侧，就会舍入到相邻的两格。

   </details>

2. 平方和的循环写成 `i <= d`，$$d = 4096$$ 时测试全部通过。为什么？举两种办法让它藏不住。

   <details markdown="1"><summary>答案</summary>

   平方和约 4096，多加一个约为 1 的数，开方后只差约 0.01%，远小于容差。

   办法一：测一个很小的宽度，$$d = 8$$ 时误差能到百分之几十。办法二：用切片布局，把行间的空隙填成 1e4，多读一个数，平方和就变成一亿。

   </details>

3. 一个 kernel 每次读 16 字节，尾巴多读的几个数丢掉不用。输出逐位正确。在 PyTorch 里跑 memcheck 也没报错，能说明没有越界吗？

   <details markdown="1"><summary>答案</summary>

   不能。PyTorch 的缓存分配器从 2 MiB 的段里切出小块，memcheck 只认识整段，多读的字节还在段里。要设 `PYTORCH_NO_CUDA_MEMORY_CACHING=1` 再跑。哨兵查不到这种错，因为多读的数没有参与计算。

   </details>

4. host 代码写 `if (cc >= 90) return my_gemm_sm90a(a, b);`，在 H100 上没问题。什么时候会出错？

   <details markdown="1"><summary>答案</summary>

   在 Blackwell 上。它的 cc 是 100 或 120，也满足条件，但是 `sm_90a` 的 SASS 和 PTX 只能在 Hopper 上用，加载时报 `no kernel image is available`。应该写 `== 90`，其余的走 `sm_80` 的入口。

   </details>

5. 单次测量抖动 2%，阈值 3%，每版测一次，扫了 20 个形状，有一个报「变慢 3.5%」。该怎么办？

   <details markdown="1"><summary>答案</summary>

   先别改代码。没有任何变化时，每个形状也有约 15% 的机会误报，20 个形状里至少一个误报的机会是 96%。把这个形状单独拿出来，新旧交替各测 9 次，取中位数再比。仍然超过 3% 才当真。

   </details>

6. RMSNorm 在 1 × 4096 上带宽利用率不到 1%，要不要去改 kernel 的读写方式？

   <details markdown="1"><summary>答案</summary>

   不用。16 KB 的数据按带宽只要 8 ns，时间几乎全花在这次发射的固定开销上。要改善就少发射几次，把它和前后的 kernel 合并。看读写写得好不好，用 8192 × 4096 这样的大形状。

   </details>

[^q0]: **对**分两步证明。先和参考比：同一份输入转成 FP32，用基本算子算，最后转回 BF16。BF16 一格 0.78%，正确的 kernel 最多差一格，默认容差 1.6% 够用；形状要覆盖 0 行、很小和不整齐的宽度、不连续的输入。再查容差看不见的错：多读一个数在 $$d = 4096$$ 时只差 0.01%，在行间空隙里填 1e4 就藏不住；多读了但没用上的，关掉 PyTorch 的缓存分配器，用 compute-sanitizer 查，竞争和没初始化也靠它。**快**也分两步。先测准一个数：空跑、冲 L2、用 GPU event、取中位数，并算出带宽利用率。再比两个数：单次抖动 2% 时，每版只测一次有 15% 的机会误报；新旧交替至少 5 轮，超过 3% 的形状再测 9 轮，仍然超过才当真。详见[第四章](#四和参考实现比容差取多大)、[第五章](#五容差看不见的错)、[第七章](#七快-4-是真的吗)。
