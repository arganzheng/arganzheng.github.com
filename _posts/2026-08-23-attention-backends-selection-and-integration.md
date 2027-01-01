---
layout: post
series: operator-development
title: "算子开发（07）：attention 后端与 KV cache（下）——怎样选、怎样接进 vLLM"
subtitle: "Attention Backends and the KV Cache, Part 2: Selecting a Backend and Adding Your Own to vLLM"
date: 2026-08-23 12:00:00
tags: [Operator, Kernel, vLLM, Attention, KV-Cache, AI-Infra]
catalog: true
updated: 2026-12-30
---

> **更新 @2026-12-30**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《attention 后端与 KV cache（上）——KV 怎样排、写、读》](/attention-backends-layout-write-and-read.html)讲了一个 attention 后端由四样东西组成：一块按约定排好的 KV cache、写进去的函数、读出来的 kernel、每步的元数据。它们两两之间有约定，要换就整个后端一起换。上篇还写了一个 Triton decode kernel，能直接在分页的 KV cache 里读一个请求的历史。

这个 kernel 现在只能由脚本调用。要让 vLLM 用它，还差两件事：启动时**选中**它，运行时每一步**调到**它。拿 Llama 3 8B 来说，启动时先要在一张优先级表里逐个问后端「这个配置你行不行」，H100 上选到 `FLASH_ATTN`，B200 上选到 `FLASHINFER`，T4 上落到 `TRITON_ATTN`；选中之后，一步里引擎要调它的 `build` 1 次、写 KV 32 次、算 attention 32 次。本文的核心问题是：

> **启动时 vLLM 怎样在几十个后端里选中一个，选不到会怎样？[^q0] 自己写一个后端，要实现哪几个类的哪些方法，它们各在什么时候被调？[^q1]**

> **一个后端交出三个类：声明自己能做什么、每步加工一次元数据、每层写一次读一次。选择只看第一个类的声明，运行只调后两个。**

读完本文，应该能把自己写的 attention kernel 接成一个能登记、能用 `--attention-backend` 选中的 vLLM 后端，并说得出启动时为什么选中的是它。

## 一、总览

### 1. 本文用到上篇的三样东西

| 上篇的结论 | 内容 | 本文哪里用到 |
|---|---|---|
| [逻辑形状](/attention-backends-layout-write-and-read.html#2-五个维度与六种布局) | 每一层的 KV cache 是一个 `[B, H, N, C]` 的视图：B 是块号，H 是 KV head，N 是块内第几个 token，C 是一个 head 的 K 接 V。物理布局有 6 种，对后端只表现为步长不同 | 第三章 `do_kv_cache_update`、`forward` 的 `kv_cache` 参数 |
| [后端在三处提要求](/attention-backends-layout-write-and-read.html#5-后端在三处提要求全模型只取一种布局) | `customize_spec` 改形状，`supported_kv_cache_layouts` 限布局，`get_supported_kernel_block_sizes` 限块大小 | 第二章的能力检查、第三章的声明 |
| [每步的元数据](/attention-backends-layout-write-and-read.html#5-每步的元数据) | 公共部分是 `query_start_loc`（每个请求的 q 从哪行开始）、`seq_lens`（总长度）、`block_table`（占了哪些块）、`slot_mapping`（本步的 K、V 写到哪）。各后端在它之上再加工：FlashAttention 第 3 版要调度表，FlashInfer 的原生 wrapper 要提前 `plan`，FlexAttention 要掩码 | 第三章的 `build`、第五章 |

表：本文用到上篇的三样东西

### 2. 本篇主线

本文按**一个后端从被选中到被调用**的顺序走，最后自己写一个。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：本篇主线：从启动时选中一个后端，到把自己的 kernel 接成后端
flowchart TB
    C2["<b>什么时候选哪种后端（第二章）</b><br/>• 各平台的优先级表与能力检查<br/>• 手动指定与报错文本<br/>• 优先级为什么这么排"]
    subgraph GB["一个后端交什么（第三到五章）"]
        direction TB
        C3["<b>一个后端的三个类（第三章）</b><br/>• AttentionBackend：声明<br/>• AttentionMetadataBuilder：每步一次 build<br/>• AttentionImpl：每层一次写、一次读"]
        C4["<b>引擎怎样调到它（第四章）</b><br/>• 启动一次、每步一轮的时间线<br/>• Attention 层：两个算子，先写后读<br/>• 元数据按层名从前向上下文里取"]
        C5["<b>CUDA Graph 的约束（第五章）</b><br/>• 地址和形状录制时定死，补齐的行不能影响结果<br/>• 四个支持级别：拿三种 batch 各走一遍"]
        C3 -- "方法有了，各在什么时候被调" --> C4
        C4 -- "整个前向录成图以后，多出哪些限制" --> C5
    end
    subgraph GC["自己写一个（第六、七章）"]
        direction TB
        C6["<b>把 Triton decode kernel 接成后端（第六章）</b><br/>• 登记，用 --attention-backend 选中<br/>• 纯 decode 的步用自己的 kernel，其余交给 TRITON_ATTN<br/>• 走三步，核对结果"]
        C7["<b>测试与验收（第七章）</b><br/>• 和参考实现比、容忍度<br/>• 选择逻辑与写入 kernel 的测试<br/>• 确认运行时选中了谁"]
        C6 -- "写完怎么验" --> C7
    end
    C2 -- "现有的都不合用，要自己写" --> C3
    C5 -- "把上面的方法逐个填上" --> C6
    classDef b fill:#e3f2fd,stroke:#1565c0
    classDef c fill:#fff3e0,stroke:#b45309
    classDef e fill:#e8f5e9,stroke:#2e7d32
    class C2 c
    class C3,C4,C5 b
    class C6,C7 e
```

**说明**：

- **选**：启动时，平台给一张有序的表，每个后端自己说行不行，取合格的里最靠前的（[第二章](#二什么时候选哪种后端)）；
- **交什么 ① 三个类**：声明、每步的元数据、每层的读写，每个方法收到什么、要做什么（[第三章](#三一个后端的三个类)）；
- **交什么 ② 调用时机**：从引擎启动到每步前向，这些方法各在哪一刻被调（[第四章](#四引擎怎样调到这三个类)）；
- **交什么 ③ CUDA Graph**：整个前向录成一张图重放时，后端要守的三条约束（[第五章](#五cuda-graph-对后端的约束)）；
- **写 ① 接入**：把上篇的 kernel 接成 `LAB_ATTN`（[第六章](#六把-triton-decode-kernel-接成一个后端)）；
- **写 ② 验收**：和谁比、比到多准、怎样确认线上用的是它（[第七章](#七测试与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 什么时候选哪种后端 | 选择的输入<br/>CUDA 的优先级表<br/>能力检查<br/>报错<br/>手动指定<br/>其他平台<br/>判断表<br/>优先级的依据 |
| 三 | 一个后端的三个类 | 三个类各管什么<br/>`AttentionBackend`<br/>`AttentionMetadataBuilder`<br/>`AttentionImpl` |
| 四 | 引擎怎样调到它 | 时间线<br/>`Attention` 层先写后读<br/>元数据按层名取<br/>有两种 attention 层的模型 |
| 五 | CUDA Graph 的约束 | 地址和形状定死<br/>batch 只有几档大小<br/>Python 不重放<br/>四个支持级别<br/>取最低一级<br/>分段图与录制用的元数据 |
| 六 | 把 kernel 接成后端 | 登记<br/>两条路<br/>代码<br/>走三步核对<br/>还缺什么<br/>从基类写起 |
| 七 | 测试与验收 | 正确性<br/>选择逻辑<br/>写入<br/>确认选中了谁 |
| 八 | 本文小结 | 本篇<br/>两篇合起来 |
| 九 | 自测 | 7 道题 |
| 十 | 附录 | 优先级依据全表 |

表：本文的章节安排

版本：vLLM v0.35.0。真实尺寸都用 Llama 3 8B：32 层，每层 32 个 query head、8 个 KV head，每个 head 128 维，激活和 KV cache 都是 bf16。

## 二、什么时候选哪种后端

选后端发生在模型构造时：每个 `Attention` 层在 `__init__` 里调一次 `get_attn_backend`，拿到一个后端**类**。

### 1. 选择的输入

```python title="vllm/model_executor/layers/attention/attention.py：Attention.__init__ 里选后端的一段（v0.35.0）"
if attn_backend is None:
    self.attn_backend = get_attn_backend(
        head_size,
        dtype,
        kv_cache_dtype,
        use_mla=False,
        has_sink=self.has_sink,
        use_mm_prefix=self.use_mm_prefix,
        use_per_head_quant_scales=use_per_head_quant_scales,
        attn_type=attn_type,
        has_sliding_window=sliding_window is not None,
    )
else:
    self.attn_backend = attn_backend
```

`get_attn_backend`（`vllm/v1/attention/selector.py`）把层传进来的参数和全局配置合成一个 `AttentionSelectorConfig`。它有 19 个字段，按来源分两组：

| 来源 | 字段 |
|---|---|
| 这一层自己 | `head_size`<br/>`dtype`（激活的数据类型）<br/>`kv_cache_dtype`<br/>`use_mla`<br/>`has_sink`<br/>`use_sparse`<br/>`use_mm_prefix`<br/>`use_per_head_quant_scales`<br/>`attn_type`<br/>`has_sliding_window` |
| 全局配置 | `block_size`（只有用户写了 `--block-size` 才有值，否则是 `None`）<br/>`use_non_causal`<br/>`use_batch_invariant`（环境变量 `VLLM_BATCH_INVARIANT`）<br/>`use_kv_connector`<br/>`use_pcp`、`use_dcp`（上下文并行）<br/>`use_adaptive_verification`<br/>`use_rswa`<br/>`use_hisparse` |

表：AttentionSelectorConfig 的 19 个字段

**说明**：

- 这 19 个字段是选择的**全部输入**：只有配置，没有权重的数值，也没有某一步的 batch 大小。所以选择可以在加载权重之前做完；
- 选择的结果被 `functools.cache` 记住：`_cached_get_attn_backend` 以（指定的后端，`AttentionSelectorConfig`，head 数，KV cache 数据类型）为键。Llama 3 8B 的 32 层配置相同，只有第一层真的走了一遍选择；
- 构造层时直接传 `attn_backend=` 可以跳过选择。枚举里登记在 `vllm/models/` 下的那些后端，注释写明是由模型自己的层选定的，不经过这里的自动选择；
- 选择器自己不知道有哪些后端可选，它把问题交给当前平台：`current_platform.get_attn_backend_cls(backend, attn_selector_config, num_heads)`，返回一个类的路径字符串。平台返回空串时，选择器抛 `ValueError: Invalid attention backend for <设备名>`。

### 2. CUDA 的优先级表

`CudaPlatformBase` 先按 GPU 的 [compute capability](# "tip: NVIDIA 给每代 GPU 架构的版本号：A100 是 8.0，H100 是 9.0，B200 是 10.0。")（下文简称 CC） 和是否 MLA 给出一张有序表：

```python title="vllm/platforms/cuda.py：_get_backend_priorities 的非 MLA 分支（v0.35.0）"
    else:
        # SM100f defaults to FlashInfer for TRTLLM causal attention, but its non-causal
        # cutlass path (used for dflash attention) is known to have problems.
        # So prefer FlashAttention when non-causal on SM100f.
        if device_capability.major == 10 and not use_non_causal:
            return [
                *([AttentionBackendEnum.TRITON_FLASHINFER] if use_mm_prefix else []),
                AttentionBackendEnum.FLASHINFER,
                AttentionBackendEnum.FLASH_ATTN,
                AttentionBackendEnum.TRITON_ATTN,
                AttentionBackendEnum.FLEX_ATTENTION,
                AttentionBackendEnum.TURBOQUANT,
            ]
        else:
            return [
                *(
                    [AttentionBackendEnum.TRITON_FLASH_ATTN]
                    if device_capability.major == 9 and use_mm_prefix
                    else []
                ),
                AttentionBackendEnum.FLASH_ATTN,
                AttentionBackendEnum.FLASHINFER,
                AttentionBackendEnum.TRITON_ATTN,
                AttentionBackendEnum.FLEX_ATTENTION,
                AttentionBackendEnum.TURBOQUANT,
            ]
```

MLA 模型另有三张表：

| compute capability 主版本 | dense MLA 的顺序 |
|---|---|
| 10（Blackwell） | `FLASHINFER_MLA`、`TOKENSPEED_MLA`、`CUTLASS_MLA`、`FLASH_ATTN_MLA`、`FLASHMLA`、`TRITON_MLA` |
| 12 | `TRITON_MLA` |
| 其他（含 Hopper） | `FLASH_ATTN_MLA`、`FLASHMLA`、`FLASHINFER_MLA`、`TRITON_MLA` |

表：CUDA 上 dense MLA 后端的优先级

每张表后面还接着几个稀疏 MLA 的后端（`use_sparse` 为真的层用），这里从略。

### 3. 能力检查：每个后端自己说行不行

表里的每个后端都要过一遍 `validate_configuration`。它是 `AttentionBackend` 基类的方法，把 `AttentionSelectorConfig` 的每个字段交给一个 `supports_*` 类方法，收集所有不合格的原因：

| 检查 | 问的方法 | 不合格时记下的原因 |
|---|---|---|
| head 维数 | `supports_head_size` | `head_size not supported` |
| 激活的数据类型 | `supports_dtype` | `dtype not supported` |
| KV cache 的数据类型 | `supports_kv_cache_dtype` | `kv_cache_dtype not supported` |
| 用户指定的块大小 | `supports_block_size` | `block_size not supported` |
| 是不是 MLA | `is_mla` | `MLA not supported` 或 `non-MLA not supported` |
| GPU 架构 | `supports_compute_capability` | `compute capability not supported` |
| attention 类型 | `supports_attn_type` | `attention type <类型> not supported` |
| 滑动窗口 | `supports_sliding_window` | `sliding window not supported` |
| 非因果 | `supports_non_causal` | `non-causal attention not supported` |
| batch 不变性 | `supports_batch_invariance` | `batch invariance not supported` |
| KV 传输 | `supports_kv_connector` | `KV connector not supported` |
| 几项之间的组合 | `supports_combination` | 后端自己写的一句话 |

表：validate_configuration 的主要检查项与原因文本

表里列了 12 项，源码里还有 attention sink、稀疏、多模态前缀、按 head 的量化 scale、上下文并行等检查，形式相同。`supports_combination` 留给单项查不出来的限制，比如 `FLASH_ATTN` 的这一条：compute capability 9.0 上 head 维数 512 加 FP8 KV cache 时，用户指定的块大小必须是 64 的倍数（`SM90 d512 FP8 KV requires a block size divisible by 64`）。

平台把表里的后端**全部检查一遍**，再取合格的里排位最靠前的：

```python title="vllm/platforms/cuda.py：CudaPlatformBase.get_valid_backends 的循环（v0.35.0，节选）"
for priority, backend in enumerate(backend_priorities):
    try:
        backend_class = _get_attn_backend_class(backend)
        invalid_reasons_i = backend_class.validate_configuration(
            device_capability=device_capability,
            **attn_selector_config._asdict(),
        )
    # !ref sel-import +4
    except (ImportError, OSError) as e:
        logger.debug(
            "Attention backend %s is unavailable", backend.name, exc_info=True
        )
        invalid_reasons_i = [f"{type(e).__name__}: {e}"]
    if invalid_reasons_i:
        invalid_reasons[backend] = (priority, invalid_reasons_i)
    else:
        valid_backends_priorities.append(
            _BackendCandidate(backend_class, backend, priority)
        )
```

**说明**：

- 后端类是按需导入的。[导入失败也算一条不合格的原因](#sel-import)：没装 FlashInfer 的环境里，`FLASHINFER` 的原因就是 `ModuleNotFoundError: No module named 'flashinfer'`，选择继续往下走；
- 全部检查而不是遇到第一个合格的就停，是为了报错和日志里能列出**每一个**被拒的后端和原因。

同一个 Llama 3 8B，在几种 GPU 上选到谁：

![同一个模型在几种 GPU 上选到哪个后端](/img/in-post/attention-backends-and-kv-cache-operators-selection.svg)

- **T4** 上前两个都不合格，轮到 `TRITON_ATTN`；**H100** 上三个都合格，取排在最前的；**B200** 的表把 `FLASHINFER` 排在最前；
- **H100 上激活换成 float32**：前两个的 `supported_dtypes` 里没有它。如果 head 维数还只有 16，`TRITON_ATTN` 也因为 `head_size not supported` 出局，落到不限 head 维数的 `FLEX_ATTENTION`，这是 v0.35.0 测试里的用例（`tests/kernels/attention/test_attention_selector.py` 的 `test_fp32_fallback`）。

### 4. 选不到与指定错时的报错

**一个合格的都没有**：

```python title="vllm/platforms/cuda.py：CudaPlatformBase.get_attn_backend_cls（v0.35.0，节选）"
if len(valid_backends_priorities) == 0:
    raise ValueError(
        f"No valid attention backend found for {cls.device_name} "
        f"with {config_str}. Reasons: {reasons_str}."
    )
```

`config_str` 是 `AttentionSelectorConfig` 的全部 19 个字段，`reasons_str` 的形式是 `{FLASH_ATTN: [原因, 原因], FLASHINFER: [原因], ...}`。没有静默的回退：attention 后端没有一个「什么配置都能跑」的参考实现垫底。

**用户指定的后端不合格**：指定了后端时，平台只检查这一个，不看优先级表：

```python title="vllm/platforms/cuda.py：CudaPlatformBase.get_attn_backend_cls 的指定分支（v0.35.0，节选）"
if selected_backend is not None:
    try:
        backend_class = _get_attn_backend_class(selected_backend)
        invalid_reasons = backend_class.validate_configuration(
            device_capability=device_capability,
            **attn_selector_config._asdict(),
        )
    except (ImportError, OSError) as e:
        raise ValueError(
            f"Selected backend {selected_backend} is not valid for "
            f"this configuration. Reason: [{type(e).__name__}: {e}]"
        ) from e
    if invalid_reasons:
        raise ValueError(
            f"Selected backend {selected_backend} is not valid for "
            f"this configuration. Reason: {invalid_reasons}"
        )
```

不会退回自动选择。部署者写明了要哪个后端，换成别的会让他以为在用 FlashInfer，而性能、数值和 KV 布局其实来自另一个后端。attention 的这套选择和 vLLM 里其他几套（`CustomOp`、低比特线性层的候选表）放在一起的比较，见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

**名字写错**：`AttentionBackendEnum["FLASHATTN"]` 抛 `ValueError: Unknown attention backend: 'FLASHATTN'. Valid options are: ...`，后面列出全部合法名字。

**`--block-size` 挡住了更好的后端**：用户指定了块大小、没指定后端，而排位更靠前的后端只因为块大小被拒时，vLLM 照常选排在后面的，但打一条 warning：`--block-size <n> precluded higher-priority backend(s) <名字>. Using <名字> instead, which may result in reduced performance. Consider removing --block-size to auto-select the optimal block size.`

### 5. 手动指定的几种写法

| 写法 | 作用 |
|---|---|
| `--attention-backend FLASH_ATTN` | 指定全局的后端。名字是 `AttentionBackendEnum` 的成员名，不分大小写；`auto` 等于不指定 |
| `--attention-config.backend FLASH_ATTN`，或 `-ac.backend` | 同上，结构化配置的写法。和上一种同时写会报 `attention_backend and attention_config.backend are mutually exclusive` |
| `AttentionConfig.backend_per_kind` | 按 KV cache 的种类分别指定，键是 `full_attention`、`sliding_window`、`mla_attention` 等。Gemma 3 这类一个模型里有两种 attention 的可以各用一个后端 |
| `--kv-cache-dtype fp8` | 不直接选后端，但会把不支持这种数据类型的后端筛掉 |
| `--block-size 32` | 同上，筛掉不支持这个块大小的 |
| `VLLM_KV_CACHE_LAYOUT=LBHNC` | 指定物理布局；必须是所有用到的后端都接受的 |

表：影响后端选择的开关

### 6. ROCm、CPU、XPU 的做法

三个平台的 `get_attn_backend_cls` 写法各不相同：

**ROCm**（`vllm/platforms/rocm.py`）：和 CUDA 一样是「优先级表 + 全部检查 + 取最靠前」。表是动态拼的：

1. `ROCM_ATTN`（开了 KV 传输时不加）；
2. `ROCM_AITER_FA`（AITER 的多头注意力开关打开时才加）；
3. `ROCM_AITER_UNIFIED_ATTN`（装了 AITER 时才加）；
4. `TRITON_ATTN`；
5. `TURBOQUANT`、`ROCM_OCTAVE`、`ULTRAQUANT`。

RDNA4 上打开了 RDNA 的 AITER 开关时，`ROCM_AITER_UNIFIED_ATTN` 改排到最前。在 gfx1201 和 gfx1100 两种架构上（KV cache 不是 `fp8_e5m2` 时），`TRITON_ATTN` 和 `ROCM_ATTN` 的位置对调。一个都不合格时，报错文本和 CUDA 相同，后面多一句提示：如果有后端是因为 KV cache 数据类型被拒的，列出它们支持的类型（`Supported kv_cache_dtype values: ...`）。

**CPU**（`vllm/platforms/cpu.py`）：没有表。MLA 模型在有 AMX 的 x86 上用 `AMX_MLA`，否则用 `CPU_MLA`；其余一律 `CPU_ATTN`。用户指定了别的后端时，它不报错，打一条 info 日志 `Cannot use <名字> backend on CPU.`，然后照样返回 CPU 的后端。KV cache 数据类型不支持时抛 `ValueError`，稀疏注意力抛 `NotImplementedError`。

**XPU**（Intel GPU，`vllm/platforms/xpu.py`）：一串 if-else。默认是 `FLASH_ATTN`（那里的 `flash_attn_varlen_func` 是 SYCL 实现）；激活是 float32、开了 batch 不变性时改用 `TRITON_ATTN`，各打一条 warning 或 info；MLA 默认 `FLASH_ATTN_MLA`，检查不过时退到 `TRITON_MLA`。

三种写法对「用户指定了一个用不了的后端」的态度不同：CUDA 和 ROCm 报错，CPU 换掉并提示。写新平台的 `get_attn_backend_cls` 时要先想清楚这一点。

### 7. 判断表

| 硬件 | 模型与配置 | 自动选到 | 依据 |
|---|---|---|---|
| NVIDIA，compute capability 8.x、9.x | 普通 attention，fp16 或 bf16 | `FLASH_ATTN`（9.x 上是 FlashAttention 第 3 版，8.x 上是第 2 版） | `cuda.py` 的优先级表；`fa_utils.get_flash_attn_version` |
| NVIDIA，10.x（Blackwell） | 同上，因果 | `FLASHINFER` | 同上；注释说明它在这一代上用 TRTLLM 的 kernel |
| NVIDIA，10.x | 同上，但开了非因果 | `FLASH_ATTN` | 表里的条件 `not use_non_causal` |
| NVIDIA | 激活是 float32 | `TRITON_ATTN` | 前两个的 `supported_dtypes` 没有 float32 |
| NVIDIA | KV cache 按 token 按 head 量化 | `TRITON_ATTN` | 表里只有它的 `supported_kv_cache_dtypes` 列了这三种 |
| NVIDIA | KV cache 是 NVFP4 | `FLASHINFER`（还要过它自己对硬件的检查） | 表里只有它列了 `nvfp4` |
| NVIDIA，9.x | MLA 模型 | `FLASH_ATTN_MLA` | MLA 的优先级表 |
| NVIDIA，10.x | MLA 模型 | `FLASHINFER_MLA` | 同上 |
| AMD | 普通 attention | `ROCM_ATTN`（gfx1201、gfx1100 上是 `TRITON_ATTN`） | `rocm.py` |
| Intel GPU | 普通 attention | `FLASH_ATTN`（float32 时 `TRITON_ATTN`） | `xpu.py` |
| CPU | 普通 attention / MLA | `CPU_ATTN` / `AMX_MLA` 或 `CPU_MLA` | `cpu.py` |

表：各硬件与配置下自动选到的后端

**什么时候手动换**：

1. 怀疑默认后端的 kernel 算错时，换成 `TRITON_ATTN` 对照。它不依赖厂商库，数据类型支持最全；
2. 要 batch 不变性（同一个请求和谁拼 batch 结果都一样）时，设 `VLLM_BATCH_INVARIANT`，不支持的后端会被自动筛掉；`FLASH_ATTN`、`TRITON_ATTN`、`FLEX_ATTENTION` 声明了支持；
3. 想比较两个后端的性能时。换后端可能连带换掉块大小和布局，比较前先看启动日志。

**什么时候要自己写一个后端**（而不是在现有后端里加分支）：

1. 一块新硬件，有自己的 attention kernel；
2. 一种新的 KV cache 存法（新的量化格式、新的排列），现有读取 kernel 读不了；
3. 一种新的 attention 结构（像 MLA 那样，存的东西和读的方式都变了）。

三种情况下「布局、写入、读取、元数据」至少要动两样，放进一个新后端比在旧后端里处处加判断清楚。

### 8. 优先级为什么这么排

「两个都合格时为什么这个在前」，源码里写明理由的只有三处：

- **Blackwell 上因果 attention 默认 `FLASHINFER`**：它在这一代上用 TRTLLM 的 kernel；它的非因果路径有已知问题，所以非因果时换回 `FLASH_ATTN`；
- **Blackwell 上 MLA 的 `TOKENSPEED_MLA` 排第二**：它只接 R1 的维度加 FP8 KV cache，batch 大于约 8 时比 `FLASHINFER_MLA` 快，不大于 2 时变慢；
- **Blackwell 上稀疏 MLA 的顺序**：注释给出了 benchmark 的出处，vLLM 的 issue 35807。

其余能找到的原因，多是「某个后端在某代硬件上不合格」。T4 就是一例：`FLASH_ATTN` 要 CC 8.0 起；`FLASHINFER` 本身支持 7.5，但在 Turing 上有一个已知问题，暂时把下限提到 8.0。

H100 上 `FLASH_ATTN` 为什么排在 `FLASHINFER` 前面，注释没有写，仓库里也没有比较它们的基准。要知道谁快，只能自己测。每一条的出处见[附录](#十附录优先级依据全表)。

## 三、一个后端的三个类

第二章只用到后端的声明。这一章看它要交出的全部三个类：每个方法收到什么、要做什么。

### 1. 三个类各管什么

一个后端由三个类加一个元数据的数据类组成，基类都在 `vllm/v1/attention/backend.py`：

| 类 | 实例有几个 | 什么时候创建 | 管什么 |
|---|---|---|---|
| `AttentionBackend` 的子类 | 没有实例，只用类方法 | | 声明能力（选择时用），指出另外两个类是谁，对 KV cache 的形状提要求 |
| `AttentionMetadataBuilder` 的子类 | 每组配置相同的层一个 | KV cache 初始化时 | 每步把公共元数据加工成本后端的元数据 |
| `AttentionImpl` 的子类 | 每个 attention 层一个 | 层构造时 | 写 KV，算 attention |
| 元数据的数据类 | 每步每组一个 | `build` 里 | builder 交给 impl 的东西 |

表：一个 attention 后端的组成

![一步里 builder 和 impl 各被调几次](/img/in-post/attention-backends-and-kv-cache-operators-one-step-calls.svg)

「每组配置相同的层」在源码里叫 `AttentionGroup`（`vllm/v1/worker/utils.py`）：后端类、KV cache spec、query head 数都相同的层归为一组，共用一个 builder 和每步的一份元数据。Llama 3 8B 的 32 层是一组。

### 2. `AttentionBackend`：声明

必须实现的只有三个静态方法：

| 方法 | 返回 | 什么时候被调 |
|---|---|---|
| `get_name()` | 后端的名字，字符串 | 日志、报错；`Attention.__init__` 里用它查枚举：`AttentionBackendEnum[self.attn_backend.get_name()]`，所以**名字必须是枚举里有的成员名** |
| `get_impl_cls()` | 实现类 | `Attention.__init__` |
| `get_builder_cls()` | builder 类 | `AttentionGroup.create_metadata_builders` |

表：AttentionBackend 必须实现的三个方法

其余都有默认值，按需要覆盖：

| 成员 | 默认 | 含义 |
|---|---|---|
| `supported_dtypes` | fp16、bf16 | 激活的数据类型 |
| `supported_kv_cache_dtypes` | `auto`、`float16`、`bfloat16` | KV cache 的数据类型 |
| `forward_includes_kv_cache_update` | `True` | `forward` 里是否自己写 KV。本文讲的后端都设成了 `False`：写入由单独的 `do_kv_cache_update` 做 |
| `get_supported_kernel_block_sizes()` | `[MultipleOf(1)]` | kernel 一块能放几个 token |
| `get_supported_head_sizes()` | 空列表，表示不限 | |
| `supports_compute_capability(cap)` | `True` | |
| `supports_attn_type(t)` | 只支持 decoder | |
| `is_mla()`、`is_sparse()` | `False` | |
| `supports_sliding_window()`、`supports_non_causal()`、`supports_sink()`、`supports_mm_prefix()`、`supports_batch_invariance()` | `False` | 各项特性 |
| `supports_kv_connector()` | `True` | |
| `supports_combination(...)` | `None` | 返回一句原因表示不支持这个组合 |
| `customize_spec(spec)` | 原样返回 | 改这一层 KV cache 的形状，见上篇的[「后端在三处提要求」](/attention-backends-layout-write-and-read.html#5-后端在三处提要求全模型只取一种布局) |
| `supported_kv_cache_layouts()` | `None`，不限 | 只接受哪几种物理布局，同上 |

表：AttentionBackend 可以覆盖的声明

默认值都偏保守（特性默认不支持），一个新后端什么都不覆盖时，只会被选来跑最普通的配置：decoder、fp16 或 bf16、没有滑动窗口。

> [!NOTE] 名字和登记名可以不一样
> `get_name()` 只要求返回枚举里**有的**名字，不要求就是自己登记的那个。ROCm 上的 `AiterFlashAttentionBackend` 登记在枚举的 `ROCM_AITER_FA` 名下，它的 `get_name()` 返回的却是 `"FLASH_ATTN"`。

### 3. `AttentionMetadataBuilder`：每步把公共元数据加工成自己的

| 成员 | 什么时候被调 | 收到什么 | 要做什么 |
|---|---|---|---|
| `__init__(kv_cache_spec, layer_names, vllm_config, device)` | 启动时，KV cache 分配之前 | 这一组层的 spec 和名字 | 记下 head 数、块大小等；**预分配每步要用的缓冲区** |
| `build(common_prefix_len, common_attn_metadata, fast_build=False)` | 每步一次，在模型前向之前 | `CommonAttentionMetadata` | 返回本后端的元数据对象。`common_prefix_len` 已废弃，恒为 0 |
| `build_for_cudagraph_capture(common_attn_metadata)` | 录 CUDA Graph 时 | 一份假的公共元数据 | 默认转调 `build`；可以改成对录制更友好的值 |
| `update_block_table(metadata, blk_table, slot_mapping)` | v0.35.0 里只对 Mamba 一类状态层调：几组只有块表不同时，复用已建好的一份 | 已建好的元数据和新的块表 | 返回换了块表的副本。普通 attention 每组都重新 `build` |
| 类属性 `_cudagraph_support` | 启动时，经 `get_cudagraph_support()` 读 | | 声明对 CUDA Graph 的支持程度，默认 `NEVER` |
| 类属性 `reorder_batch_threshold` | builder 自己用 | | 本步 token 数不超过它的请求当作 decode，用来切分 batch。排序由 model runner 统一做，不读这个值 |

表：AttentionMetadataBuilder 的成员

最简单的 `build` 就是把公共字段原样搬过去，`TRITON_ATTN` 的大致如此：

```python title="vllm/v1/attention/backends/triton_attn.py：TritonAttentionMetadataBuilder.build（v0.35.0，节选）"
num_actual_tokens = common_attn_metadata.num_actual_tokens
max_query_len = common_attn_metadata.max_query_len

max_seq_len = common_attn_metadata.max_seq_len
query_start_loc = common_attn_metadata.query_start_loc
seq_lens = common_attn_metadata.seq_lens
block_table_tensor = common_attn_metadata.block_table_tensor
slot_mapping = common_attn_metadata.slot_mapping

attn_metadata = TritonAttentionMetadata(
    num_actual_tokens=num_actual_tokens,
    max_query_len=max_query_len,
    query_start_loc=query_start_loc,
    max_seq_len=max_seq_len,
    seq_lens=seq_lens,
    block_table=block_table_tensor,
    slot_mapping=slot_mapping,
    causal=common_attn_metadata.causal,
    # !ref tri-ws +4
    seq_threshold_3D=self.seq_threshold_3D,
    num_par_softmax_segments=self.num_par_softmax_segments,
    softmax_segm_output=self.softmax_segm_output,
    softmax_segm_max=self.softmax_segm_max,
    softmax_segm_expsum=self.softmax_segm_expsum,
)
```

节选省略了之后处理多模态前缀和 R-SWA 的两段。[最后五行](#tri-ws)交出去的工作区是 `__init__` 里分配好的，每步都是同一块。

**`build` 在哪里跑很关键**：它在模型前向之外、每步只跑一次，所有层共用结果。凡是每层都一样、又不便在 kernel 里做的事都放在这里：FlashInfer 原生 wrapper 的 `plan`、FlashAttention 第 3 版的调度表、FlexAttention 的掩码。

### 4. `AttentionImpl`：写 KV 和算 attention

**`__init__`**：层构造时被调，参数是固定的十个位置参数（`num_heads`、`head_size`、`scale`、`num_kv_heads`、`alibi_slopes`、`sliding_window`、`kv_cache_dtype`、`logits_soft_cap`、`attn_type`、`kv_sharing_target_layer_name`），外加模型传的额外关键字参数。把它们存成成员即可。

**`do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)`**：每层每步一次，在 `forward` 之前。

| 参数 | 形状 | 说明 |
|---|---|---|
| `layer` | | 所在的 `Attention` 层，从它身上读量化的 scale（`layer._k_scale` 等） |
| `key` | `[token 数, KV head 数, head_size]` | 本步的 K；行数可能含补齐 |
| `value` | `[token 数, KV head 数, head_size_v]` | 本步的 V |
| `kv_cache` | 逻辑形状 `[B, H, N, C]` | 这一层的 KV cache 视图 |
| `slot_mapping` | `[补齐后的 token 数]` | 写到哪些 slot；补齐的行是 −1，写入时跳过 |

表：do_kv_cache_update 的参数

没有返回值，结果原地写进 `kv_cache`。这个方法不在基类 `AttentionImpl` 里；后端声明了 `forward_includes_kv_cache_update = False` 就必须提供它，调用处用 `hasattr` 断言。

**`forward(layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None)`**：每层每步一次。

| 参数 | 形状 | 说明 |
|---|---|---|
| `query` | `[token 数, query head 数, head_size]` | 本步的 q |
| `key`、`value` | 同上一个方法 | KV 已经写过了，多数后端在这里不再用它们 |
| `kv_cache` | `[B, H, N, C]` | 读全部历史 |
| `attn_metadata` | | 本后端的 builder 这一步 `build` 出来的对象；显存 profiling 的试跑里是 `None` |
| `output` | `[token 数, query head 数, head_size_v]` | **预分配好的输出**，结果写进去 |
| `output_scale`、`output_block_scale` | | 只有开了「attention 输出量化融合」的编译 pass 才不为空 |

表：forward 的参数

要点有三个：

1. 只处理前 `attn_metadata.num_actual_tokens` 行，后面是补齐。整图 CUDA Graph 时这个数等于补齐后的行数，补齐的行也会算，靠 `seq_lens` 为 0、`slot_mapping` 为 −1 保证无害；
2. 结果写进 `output`，不新建张量；
3. `attn_metadata is None` 时直接 `return output.fill_(0)`，`FLASH_ATTN`、`TRITON_ATTN` 都是这么写的。

> [!NOTE] 给编译期融合 pass 用的方法
> 基类里还有一组默认返回 `False` 的方法（`fused_output_quant_supported`、`fused_rope_kvcache_supported`、`fused_qk_norm_rope_kvcache_supported`）和对应的 `do_*` 方法。它们是给编译期的融合 pass 用的：后端如果有一个能把「RoPE + 写 KV」合成一步的 kernel，就在这里声明并实现，pass 才会把图里的两个算子换成一个。新后端可以先不管。

## 四、引擎怎样调到这三个类

### 1. 时间线：启动一次，每步一轮

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：一个 attention 后端从引擎启动到每步前向被调用的顺序（vLLM v0.35.0）
flowchart TB
    subgraph BOOT["引擎启动（一次）"]
        direction TB
        S1["<b>① 构造模型</b><br/>• 每个 Attention 层调 get_attn_backend，得到后端类<br/>• 用 get_impl_cls 建出这一层的 impl"]
        S2["<b>② worker 上报</b><br/>• get_kv_cache_layer_configs：每层经 customize_spec 的 spec<br/>• get_supported_kv_cache_layouts：后端接受的布局"]
        S3["<b>③ EngineCore 定全局</b><br/>• resolve_kv_cache_layout 选一种物理布局<br/>• 按可用显存算出块数，生成 KVCacheConfig"]
        S4["<b>④ model runner 的 initialize_kv_cache</b><br/>• init_attn_backend：层分组，每组建一个 builder<br/>• 汇总各组的 CUDA Graph 支持程度，定录制模式<br/>• init_kv_cache：分配缓冲区，建每层的视图并绑定"]
        S5["<b>⑤ 录 CUDA Graph</b><br/>• 每档 batch 大小跑一遍前向<br/>• 元数据来自 build_for_cudagraph_capture"]
        S1 --> S2 --> S3 --> S4 --> S5
    end
    subgraph STEP["每步（循环）"]
        direction TB
        T1["<b>⑥ 调度</b><br/>• 定下本步跑哪些请求、各几个 token<br/>• 给要变长的请求分配新块"]
        T2["<b>⑦ prepare_attn</b><br/>• gather_block_tables：取出本步请求的块表行<br/>• compute_slot_mappings：算本步每个 token 的 slot"]
        T3["<b>⑧ build_attn_metadata</b><br/>• 填 CommonAttentionMetadata<br/>• 每组调一次 builder.build<br/>• 结果按层名放进字典"]
        T4["<b>⑨ 进模型</b><br/>• set_forward_context：元数据和 slot_mapping 进前向上下文<br/>• 整图模式下直接重放"]
        T5["<b>⑩ 每层</b><br/>• unified_kv_cache_update 调 impl.do_kv_cache_update<br/>• unified_attention_with_output 调 impl.forward"]
        T1 --> T2 --> T3 --> T4 --> T5
    end
    S5 -- "开始服务" --> T1
    T5 -. "下一步" .-> T1
```

**说明**：

- ① 在 ③ 之前：层和后端要先建出来，才报得出 spec 和能接受的布局。所以后端类的那些类方法不能依赖实例，也不能依赖 KV cache 已经存在；
- ④ 里 `init_attn_backend` 在 `init_kv_cache` 之前：builder 的 `__init__` 运行时 KV cache 还没分配，不能在里面读 `kv_cache`；
- ⑦ 的两个函数在 `vllm/v1/worker/gpu/block_table.py`，各是一个 Triton kernel。`compute_slot_mappings` 里算 slot 的那一行是 `slot_ids = block_numbers * kv_block_size + block_offsets`，和上篇最小实现里的 `compute_slot_mapping` 相同；补齐的位置写 −1；
- ⑧ 在 `vllm/v1/worker/gpu/attn_utils.py` 的 `build_attn_metadata`。每个组只 `build` 一次，组里所有层在字典里指向同一个元数据对象；
- ⑩ 每层两次调用，Llama 3 8B 一步是 32 次写、32 次读，用的是同一份元数据。

### 2. `Attention` 层：先写 KV 再算

模型代码调的 `self.attn(q, k, v)` 走到 `Attention.forward`。去掉查询量化和形状整理，主干是这样：

```python title="vllm/model_executor/layers/attention/attention.py：Attention.forward 的主干（v0.35.0，节选）"
# !ref attn-out
output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
...
kv_cache_dummy_dep = None
if self.use_direct_call:
    ...
else:
    # Skip this if sharing KV cache with an earlier attention layer.
    encoded = _encode_layer_name(self.layer_name)
    if (
        not self.attn_backend.forward_includes_kv_cache_update
        and self.kv_sharing_target_layer_name is None
        and key is not None
        and value is not None
    ):
        # !ref attn-write +2
        kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            key, value, encoded
        )
    # !ref attn-read +7
    torch.ops.vllm.unified_attention_with_output(
        query,
        key,
        value,
        output,
        encoded,
        kv_cache_dummy_dep=kv_cache_dummy_dep,
    )
return output.view(-1, hidden_size)
```

**说明**：

- 层[先分配输出](#attn-out)，再把它作为参数传下去。后端的 `forward` 只管往里写；
- [`unified_kv_cache_update`](#attn-write) 和 [`unified_attention_with_output`](#attn-read) 是两个 PyTorch 自定义算子，用 `direct_register_custom_op` 注册在 `torch.ops.vllm` 下。它们的函数体很短：前者调 `impl.do_kv_cache_update`，后者调 `impl.forward`。注册成算子，是为了让 `torch.compile` 把整个 attention 当成一个不透明的调用，不去追踪里面的 Python；怎样注册一个自定义算子见[《算子接入》](/operator-integration-pytorch-and-vllm.html#三注册成-pytorch-算子)；
- `kv_cache_dummy_dep` 是一个空张量。写 KV 的算子返回它，算 attention 的算子接收它，两者之间就有了一条数据依赖，编译器重排算子时不会把读排到写前面。**先写后读的顺序是靠这个假依赖保证的**；
- 层声明了 `forward_includes_kv_cache_update = True` 的后端不走第一个算子，要在 `forward` 里自己写 KV；
- `use_direct_call` 为真时不经过 `torch.ops`，直接调同名的两个 Python 函数。v0.35.0 里 CUDA、ROCm、CPU、XPU 四个平台的 `opaque_attention_op()` 都返回 `True`，所以都走上面的算子路径。

### 3. 每步变化的元数据按层名取

上面两个算子的参数里**没有** `kv_cache`、`attn_metadata`、`slot_mapping`，只有一个层的名字。函数体里用 `get_attention_context(layer_name)` 从[前向上下文](# "tip: ForwardContext：model runner 每步进模型前设置的一个全局对象，里面有本步的 attn_metadata、slot_mapping 和所有 attention 层的引用。")里按名字取出这三样：

![第 5 层的 forward 怎样按层名取到元数据、slot_mapping 和 KV cache](/img/in-post/attention-backends-and-kv-cache-operators-context-by-layer.svg)

- 元数据和 `slot_mapping` 是整组共用的一份，32 个层名指向同一个对象；
- KV cache 每层一个视图，挂在 `Attention` 层自己身上，所以先按层名取到层，再读它的 `kv_cache`；
- 每步变化的东西因此不出现在算子的参数里，`torch.compile` 编译出来的图不用跟着变。

### 4. 有两种 attention 层的模型：每组各 `build` 一次

一个模型里既有滑动窗口层又有全注意力层时，两种层分在不同的 KV cache 组，每组一张块表（原因见上篇的[「滑动窗口」一节](/attention-backends-layout-write-and-read.html#1-滑动窗口窗口外的整块换成-0-号块)）。每一步：

- model runner 为每个组各建一份 `CommonAttentionMetadata`（`vllm/v1/worker/gpu/attn_utils.py` 的 `build_attn_metadata`）：`query_start_loc`、`seq_lens` 各组相同，`block_table_tensor` 和 `slot_mapping` 各组各一份；
- 第三章的 `AttentionGroup` 在组内再按后端类分，每个 `AttentionGroup` 一个 builder。所以一个后端的 `build` 拿到的永远是某一个组的块表，不用自己分辨。

## 五、CUDA Graph 对后端的约束

[CUDA Graph](# "tip: CUDA 的一个功能：把一串 kernel 调用连同它们的参数录下来，之后一次提交重放，省掉每个 kernel 单独从 CPU 发起的开销。录下来的参数包括每个张量的地址。") 把一次前向里的所有 kernel 调用录成一张图，之后每步重放。它为什么省时间见[《GPU 执行：如何让每个 Token 算得更快？》](/gpu-execution-kernels-and-graphs.html#四cuda-graph上千个-kernel-一次提交)。对 attention 后端来说，重放意味着三条约束：

![CUDA Graph 重放：同一块内存原地改写，不足的行补齐](/img/in-post/attention-backends-and-kv-cache-operators-cuda-graph.svg)

### 1. 张量的地址和形状录制时定死

重放时 kernel 还是去录制时的那些地址读参数。所以每步变化的东西只能**原地改写内容**，不能换一个新张量：

- `slot_mapping`、`block_table`、`query_start_loc`、`seq_lens` 都放在 model runner 预分配的缓冲区里，每步覆盖写；
- builder 自己产出的张量同样要这样。`FLASH_ATTN` 的调度表（FlashAttention 第 3 版）就是先算出来，再拷进一块固定的缓冲区：

```python title="vllm/v1/attention/backends/flash_attn.py：FlashAttentionMetadataBuilder._store_scheduler_metadata（v0.35.0）"
def _store_scheduler_metadata(
    self, scheduler_metadata: torch.Tensor | None
) -> torch.Tensor | None:
    if self.use_full_cuda_graph and scheduler_metadata is not None:
        n = scheduler_metadata.shape[0]
        assert self.scheduler_metadata is not None
        self.scheduler_metadata[:n] = scheduler_metadata
        # NOTE(woosuk): We should zero out the rest of the scheduler
        # metadata to guarantee the correctness. Otherwise, some thread
        # blocks may use the invalid scheduler metadata and overwrite the
        # output buffer.
        self.scheduler_metadata[n:] = 0
        return self.scheduler_metadata[:n]
    return scheduler_metadata
```

### 2. batch 只有录过的几档大小

真实的 token 数落在两档之间时，model runner 把 batch 补齐到上面一档。补出来的行要对结果没有影响：

- `slot_mapping` 里补的是 −1，写入 kernel 看到负数直接返回；
- `key`、`value`、`slot_mapping` 都是补齐后的长度，所以跳过补齐行靠的是上一条的 −1，不是长度；
- 补出来的请求 `seq_lens` 是 0，读取 kernel 要能处理长度为 0 的请求。

上篇的 Triton decode kernel 对长度为 0 的请求输出 0，就是为了这一条。

### 3. `forward` 里的 Python 重放时不执行

`forward` 里不能有随 GPU 上的数据变的 Python 分支，也不能把 GPU 上的值取回 CPU。录下来的只有 kernel 调用，Python 代码重放时不执行。凡是要看本步数据才能决定的事（FlashInfer 原生 wrapper 的 `plan`、选哪个 kernel 变体）都得挪到 `build` 里，而 `build` 在图外面、每步真的执行。

### 4. 四个支持级别

不是每个后端都能在任何 batch 下满足这三条。后端用 builder 的 `_cudagraph_support` 声明自己能到哪一级。拿三种 batch 各走一遍，中间一种来自[投机解码](# "tip: speculative decoding：先由一个小模型或简单规则猜出接下来几个 token（草稿），再让大模型一次验证这几个。")：每个请求本步算 1 个新 token 加 2 个草稿 token，都是 3 行：

![三种 batch 在四个级别下能不能整图重放](/img/in-post/attention-backends-and-kv-cache-operators-cg-levels.svg)

| 级别 | 含义 | v0.35.0 里谁声明了它 |
|---|---|---|
| `ALWAYS` | 任何 batch 都能整图重放，包括 prefill 和 decode 混在一起的 | `FLASH_ATTN`（FlashAttention 第 3、4 版）、`TRITON_ATTN`、`FLEX_ATTENTION`、`ROCM_ATTN`、`FLASHINFER_MLA` |
| `UNIFORM_BATCH` | 只有各请求本步 token 数相同的 batch 能重放 | `FLASH_ATTN`（第 2 版）、`FLASHINFER`（视硬件与配置）、`ROCM_AITER_FA`、`TRITON_MLA`、`FLASHMLA`、`FLASH_ATTN_MLA` |
| `UNIFORM_SINGLE_TOKEN_DECODE` | 只有纯 decode（每个请求 1 个 token）的 batch 能重放 | `FLASHINFER`（其余情况）、`CUTLASS_MLA` |
| `NEVER` | 不能整图重放 | 基类的默认值；`CPU_ATTN` |

表：AttentionCGSupport 的四个级别

### 5. 整个模型取最低的一级

model runner 取所有组里**最低**的一级（`get_attn_cg_support`），交给 `CompilationConfig.resolve_cudagraph_mode_and_sizes` 决定录制模式：

- 用户要的是整图（`FULL`），而最低级别不是 `ALWAYS`：降成 `FULL_AND_PIECEWISE` 或 `FULL_DECODE_ONLY`，纯 decode 的 batch 仍用整图，混合 batch 改用分段图或不用图，并打一条 warning：`CUDAGraphMode.FULL is not supported with <后端> backend (support: <级别>); setting cudagraph_mode=...`；
- 用户要的是 `FULL`，而最低级别是 `NEVER`：抛 `ValueError`，提示改用 `PIECEWISE`；
- 用户要的是 `FULL_AND_PIECEWISE` 这类组合模式，而最低级别是 `NEVER`：降成 `PIECEWISE` 或 `NONE`，打 warning。

### 6. 分段图与录制用的元数据

分段图（`PIECEWISE`）模式下，attention 不在图里：图在每个 attention 处断开，attention 由 Python 直接调用。这时上面三条约束对 `forward` 都不成立，但 `forward` 里的 Python 开销每层每步都要付一次，`FlashAttentionImpl.forward` 里有一段注释专门提醒这一点：「`view` and `slice` (or `[:n]`) operations are surprisingly slow even in the case they do not invoke any GPU ops」。

`build_for_cudagraph_capture` 给后端一个机会，在录制时换一份更合适的元数据。`TRITON_ATTN` 和 `ROCM_ATTN` 都在这里把 `seq_lens` 填成 1，注释写明原因：按最大长度录，录制本身会非常慢。

## 六、把 Triton decode kernel 接成一个后端

这一章把上篇的[Triton decode kernel](/attention-backends-layout-write-and-read.html#五按块表逐页读的-triton-decode-kernel)接进 vLLM，后端叫 `LAB_ATTN`。它只会算纯 decode 的步，所以要先定下别的步怎么办。

### 1. 登记：`AttentionBackendEnum` 与 `register_backend`

`vllm/v1/attention/backends/registry.py` 的 `AttentionBackendEnum` 是登记表：成员名是后端的名字，值是类的完整路径，用到时才导入（`get_class()`）。树内的后端直接在枚举里加一行。树外的包不能改这个文件，用 `register_backend`：

```python title="用 register_backend 登记一个树外后端（三种写法，依据 registry.py 的文档字符串）"
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

# 写法一：占用预留的 CUSTOM 名字
@register_backend(AttentionBackendEnum.CUSTOM)
class MyBackend(AttentionBackend): ...

# 写法二：用一个新名字，枚举里会动态多出一个成员
@register_backend("MY_ATTN")
class MyBackend(AttentionBackend): ...

# 写法三：顶替一个已有的名字
@register_backend(AttentionBackendEnum.FLASH_ATTN)
class MyFlashAttn(AttentionBackend): ...
```

**说明**：

- 登记只是让名字能解析到你的类。写法一、二登记的后端**不在任何平台的优先级表里**，自动选择选不到它，要把 `AttentionConfig.backend` 指定成这个名字；`get_name()` 要返回同一个名字；
- 写法三顶替之后，优先级表里的 `FLASH_ATTN` 解析到的就是你的类，自动选择也会用它；
- 给一块新硬件做适配时走的是另一条路：写一个平台插件，在自己的 `Platform.get_attn_backend_cls` 里返回后端类的路径。选择器只认平台的返回值，这样连优先级表都由你定；
- 登记的代码要在模型构造之前执行。vLLM 启动时会加载 `vllm.general_plugins` 这个 entry point 组里的插件，把登记放在插件的入口函数里。

### 2. 两条路：纯 decode 用自己的，其余交给 `TRITON_ATTN`

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：LAB_ATTN 每一步走哪条路
flowchart TB
    W["<b>写 KV：do_kv_cache_update</b><br/>• 沿用 TRITON_ATTN 的<br/>• K、V 拼在最后一维"]
    Q{"本步每个请求<br/>都只有 1 个 token？"}
    A["<b>paged_decode_triton</b><br/>• 上篇写的 kernel<br/>• 每个请求 1 行 q"]
    B["<b>TritonAttentionImpl.forward</b><br/>• prefill<br/>• 混合批<br/>• 显存 profiling 的试跑"]
    O["写进预分配的 output"]
    W --> Q
    Q -- "是" --> A
    Q -- "否" --> B
    A --> O
    B --> O
    classDef o fill:#e3f2fd,stroke:#1565c0
    classDef n fill:#e8f5e9,stroke:#2e7d32
    class W,B o
    class A n
```

能这么拼，是因为两个 kernel 对四样东西的约定相同：

| 四样东西 | `TRITON_ATTN` | 上篇的 decode kernel |
|---|---|---|
| KV cache 的排法 | `[B, H, N, 2D]`，一个 head 的 K 接 V | 相同，按步长寻址 |
| 写入 | `triton_reshape_and_cache_flash` | 沿用 |
| 读取 | `unified_attention`，prefill 和 decode 都行 | 自己的，只算 decode |
| 元数据 | 公共字段加三个工作区 | 只用 `block_table`、`seq_lens` |

表：两个 kernel 对四样东西的约定

所以 prefill 由 `TRITON_ATTN` 写下的历史，自己的 kernel 能直接读，中间不用转换。换成 `ROCM_ATTN` 这样把 K、V 拆成两个平面的后端，就不能这样拼。

### 3. 代码：三个类都从 `TRITON_ATTN` 继承

**实现类**只改 `forward`，写入沿用父类：

```python title="vllm_lab_attention.py：LabAttentionImpl"
class LabAttentionImpl(TritonAttentionImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # !ref lab-guard +2
        # 选择器不检查这两项，只能在这里拦
        if self.alibi_slopes is not None or self.logits_soft_cap:
            raise ValueError("LAB_ATTN does not support ALiBi or logits soft cap")

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        # !ref lab-branch +2
        if attn_metadata is None or attn_metadata.max_query_len != 1:
            return super().forward(layer, query, key, value, kv_cache, attn_metadata, output,
                                   output_scale, output_block_scale)
        # !ref lab-view +1
        # [B, H, N, 2D] -> 两个 [B, N, H, D] 的视图
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        # !ref lab-n
        num_reqs = attn_metadata.seq_lens.shape[0]       # 每个请求 1 行 query，后面是补齐
        paged_decode_triton(query[:num_reqs], key_cache, value_cache, attn_metadata.block_table,
                            attn_metadata.seq_lens, self.scale, out=output[:num_reqs])
        return output
```

- [分支](#lab-branch)只看 `max_query_len`，它是 `build` 时就在 CPU 上的一个整数，不用把 GPU 上的值取回来。试跑时元数据是 `None`，也交给父类；
- [视图](#lab-view)：上篇的 kernel 要 `[B, N, H, D]`，把 H、N 两维换位、再从最后一维切成 K 和 V，得到两个视图，没有拷贝；
- [只取前 `num_reqs` 行](#lab-n)：纯 decode 时一个请求正好 1 行 q，后面是补齐。补齐的请求 `seq_lens` 是 0，kernel 给它们输出 0；
- [构造时拦下两种配置](#lab-guard)：ALiBi（按距离给分数加偏置）和 logits soft cap（把分数压进一个范围）在分数上多一步运算，自己的 kernel 没有做。`validate_configuration` 不检查这两项，不在这里报错就会算出错的结果。

**声明类**写明哪些配置能选它：

```python title="vllm_lab_attention.py：LabAttentionBackend（节选）"
class LabAttentionBackend(TritonAttentionBackend):
    supported_kv_cache_dtypes = ["auto", "float16", "bfloat16"]

    @staticmethod
    def get_name() -> str:
        return "LAB_ATTN"

    @staticmethod
    def get_impl_cls():
        return LabAttentionImpl

    @staticmethod
    def get_builder_cls():
        return LabAttentionMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [16, 32, 64, 128, 256]                    # kernel 要求 2 的幂

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in (32, 64, 128, 256)

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    # 父类支持、自己的 kernel 没实现的，逐项改回假
    # !ref lab-off +2
    @classmethod
    def supports_sliding_window(cls) -> bool:
        return False
    # supports_non_causal、supports_rswa、supports_mm_prefix、supports_sink、supports_alibi_sqrt 同样
```

继承一个现成的后端时，**父类声明过的能力也一起继承了**。`TRITON_ATTN` 支持滑动窗口，自己的 kernel 没有窗口；不[改回假](#lab-off)的话，带滑动窗口的层会选中它，读到 0 号块里别人的数据，而且不报错。

**builder** 的 `build` 沿用父类，只改 CUDA Graph 的级别：

```python title="vllm_lab_attention.py：LabAttentionMetadataBuilder 与登记"
class LabAttentionMetadataBuilder(TritonAttentionMetadataBuilder):
    # 先只声明自己的 kernel 保证得了的：纯 decode 的 batch 才整图重放
    _cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

def register() -> None:
    register_backend("LAB_ATTN", "vllm_lab_attention.LabAttentionBackend")
```

`TRITON_ATTN` 声明的是 `ALWAYS`。`LAB_ATTN` 的 `forward` 有两条路，录下来的图只含录制那一刻走的那一条，所以先只声明最有把握的一级：纯 decode 的图用每请求 1 个 token 录、只给纯 decode 的 batch 重放，录下的一定是自己的 kernel。混合批改用分段图，每步真的执行 `forward`，分支照常起作用。在 GPU 上验证过之后，再考虑往上提。

**装成插件**：把登记函数写进自己包的 `pyproject.toml`，vLLM 启动时会先调它，再解析 `--attention-backend`：

```toml title="自己的包里的 pyproject.toml（节选）"
[project.entry-points."vllm.general_plugins"]
lab_attention = "vllm_lab_attention:register"
```

```bash
vllm serve <模型> --attention-backend LAB_ATTN
```

### 4. 走三步，核对结果

拿上篇那 5 个请求走三步：R1 到 R4 先 prefill；R0 进来，和它们的 decode 混在一批；最后 5 个请求各 decode 1 个 token，batch 补齐到 8 个。每一步都和不分页的参考实现比：

```text title="check_lab_attention.py 在 CPU 上的输出"
== 登记 ==
LAB_ATTN -> vllm_lab_attention.LabAttentionBackend
== 能力检查 ==
Llama 3 8B: 合格
滑动窗口: ['sliding window not supported']
fp8 的 KV: ['kv_cache_dtype not supported']
head 96 维: ['head_size not supported']
非因果: ['non-causal attention not supported']
CUDA Graph 级别: UNIFORM_SINGLE_TOKEN_DECODE
== 三步，和连续历史上的参考实现比 ==
prefill（R1–R4）: 走 TRITON_ATTN，最大误差=5.96e-07
混合批（R0 prefill 3 个，R1–R4 各 1 个）: 走 TRITON_ATTN，最大误差=4.77e-07
纯 decode，5 个请求补齐到 8: 走 LAB，最大误差=2.98e-07
== 选择器不查的两项，由 impl 拦下 ==
ALiBi: ValueError: LAB_ATTN does not support ALiBi or logits soft cap
logits soft cap: ValueError: LAB_ATTN does not support ALiBi or logits soft cap
```

**说明**：

- 前两步有 prefill，走 `TRITON_ATTN`；第三步是纯 decode，走自己的 kernel（输出里的 `LAB`）。第三步读到的历史是前两步写下的，误差仍在 $$10^{-7}$$ 量级，说明两条路读写的是同一种排法；
- 能力检查一段调的是 vLLM 真实的 `validate_configuration`，不支持的配置各说出了原因；
- **这里核对的是接法，不是 kernel 的速度，也没有启动引擎**。脚本用 vLLM v0.35.0 的真实源码（登记表、能力检查、`TritonAttentionImpl`），两个读取 kernel 和写入 kernel 换成 PyTorch 的 CPU 实现，其余 GPU 依赖用占位对象。kernel 本身在上篇[单独对拍过](/attention-backends-layout-write-and-read.html#4-和-pytorch-版对拍)；在 GPU 上用 `vllm serve` 跑整个模型，还没有做。

### 5. 离一个能上线的后端还缺什么

| 还缺什么 | 做法 |
|---|---|
| prefill 用自己的 kernel | 一次处理一个请求的多行 q，加上因果掩码；做完就不再需要另一条路 |
| 性能 | 上篇的[对比表](/attention-backends-layout-write-and-read.html#3-triton_attn读写都用-triton-写不依赖任何-c-扩展)列了与 `kernel_unified_attention` 的差别：一个 program 管一整组 query head、请求少时把历史切段 |
| FP8 的 KV | 把 scale 并进分数和输出，再把 `fp8` 加进 `supported_kv_cache_dtypes` |
| 滑动窗口 | kernel 从窗口起点所在的块开始读，再把 `supports_sliding_window` 改成真 |
| CUDA Graph 级别 | 录图和不录图的结果对上之后，再逐级往上提 |

表：LAB_ATTN 还缺什么

每补一样，就把对应的声明改过来。先改声明、后写 kernel，选择器就会把它选去算它算不了的配置。

### 6. 不借 `TRITON_ATTN`，从基类写起

排法和 `TRITON_ATTN` 不同，或者元数据要自己加工时，三个类要直接从基类写。一个最小的骨架如下，写入借用现成的 `reshape_and_cache_flash`，读取留空：

```python title="一个树外 attention 后端的骨架（示意，未在 vLLM 里运行）"
# 基类都从 vllm.v1.attention.backend 导入：AttentionBackend、AttentionCGSupport、
# AttentionImpl、AttentionMetadataBuilder、AttentionType
@dataclass
class MyMetadata:
    num_actual_tokens: int
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor

class MyBuilder(AttentionMetadataBuilder[MyMetadata]):
    _cudagraph_support = AttentionCGSupport.NEVER   # 先不支持，跑通再说

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        m = common_attn_metadata
        return MyMetadata(m.num_actual_tokens, m.query_start_loc, m.seq_lens,
                          m.block_table_tensor)

class MyImpl(AttentionImpl[MyMetadata]):
    def __init__(self, num_heads, head_size, scale, num_kv_heads=None,
                 alibi_slopes=None, sliding_window=None, kv_cache_dtype="auto",
                 logits_soft_cap=None, attn_type=AttentionType.DECODER,
                 kv_sharing_target_layer_name=None):
        self.num_heads, self.head_size, self.scale = num_heads, head_size, scale
        self.num_kv_heads = num_kv_heads or num_heads
        self.kv_cache_dtype = kv_cache_dtype

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        # (B, H, N, 2D) -> 两个 (B, N, H, D) 的视图，和 FLASH_ATTN 相同的排法
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            key, value, key_cache, value_cache, slot_mapping,
            self.kv_cache_dtype, layer._k_scale, layer._v_scale,
        )

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        if attn_metadata is None:          # 显存 profiling 的试跑
            return output.fill_(0)
        n = attn_metadata.num_actual_tokens
        ...  # 调自己的 kernel：按 block_table、seq_lens 读 kv_cache，结果写进 output[:n]
        return output

@register_backend("MY_ATTN")
class MyBackend(AttentionBackend):
    forward_includes_kv_cache_update = False

    @staticmethod
    def get_name() -> str:
        return "MY_ATTN"

    @staticmethod
    def get_impl_cls():
        return MyImpl

    @staticmethod
    def get_builder_cls():
        return MyBuilder
```

`forward` 里省略的那一段，逻辑就是上篇最小实现的 `paged_attention`；真实后端把它换成一个 kernel。没有父类兜底，prefill、decode、混合批都要自己的 kernel 处理。

## 七、测试与验收

### 1. 正确性：和连续历史上的参考实现比

`tests/v1/attention/test_attention_backends.py` 是普通 attention 后端的正确性测试，做法和上篇最小实现的对照是同一个思路：

1. 为每个请求随机生成完整的 Q、K、V；
2. 参考结果：在**连续**的 K、V 上，用 PyTorch 的 `flex_attention` 加一个因果掩码算出；
3. 把每个请求的历史 K、V 预先写进一块分页的 KV cache，块号打乱（`randomize_blocks=True`）；
4. 用被测后端的 builder `build` 出元数据，把本步的 q、k、v 交给 impl 的 `forward`；
5. `torch.testing.assert_close(backend_output, sdpa_output, rtol=rtol, atol=atol)`。

| 项目 | 值 |
|---|---|
| 被测后端 | `FLASH_ATTN`、`FLASHINFER`、`FLEX_ATTENTION`、`TRITON_ATTN` |
| batch 形状 | `BATCH_SPECS` 里的十几种，从 `small_decode`（两个请求，长 32 和 40，各 1 个新 token）到 `large_decode`（32 个请求，各长 2048） |
| 容忍度 | 默认 `atol=1e-2`、`rtol=1e-2`；KV cache 是 FP8 时放宽到 `atol` 不小于 6e-2、`rtol` 不小于 1e-1 |
| 其他参数 | 张量并行 1、2、4；KV cache 数据类型 `auto`、`fp8`、`fp8_e4m3` |

表：test_causal_backend_correctness 的配置

容忍度比逐元素算子的测试宽。可以这么理解：各后端内部的计算顺序不同（分块的大小、softmax 分几段再合并），低精度下累加顺序不同，结果就有可见的差别。MLA 后端有同样结构的 `test_mla_backends.py`。

### 2. 选择逻辑

`tests/kernels/attention/test_attention_selector.py` 不跑 kernel，只测选择：把 `current_platform` 换成某个平台类，调 `get_attn_backend`，断言返回的后端名字。第二章用到的 `test_fp32_fallback` 在这里；另有 `test_invalid_backend`（名字不存在时抛 `ValueError`）、`test_auto_backend_string`（`auto` 等于不指定）等。写新后端时，如果改了优先级表，要在这里加用例。

### 3. 写入 kernel

`tests/kernels/attention/test_cache.py` 单独测写入：`test_reshape_and_cache_flash` 对 CUDA 实现跑 NHD、HND 两种布局，对 Triton 实现只跑 NHD，期望值是用 Python 循环按 `slot_mapping` 逐个 token 写出来的一份拷贝，不量化时要求逐元素相等（`assert_close` 的默认容忍度），FP8 时先反量化再比（`atol=0.001`、`rtol=0.1`）。`test_concat_and_cache_mla` 对 MLA 的写入做同样的事。

同一个目录下还有各 kernel 自己的测试：`test_flash_attn.py`、`test_triton_unified_attention.py`、`test_cpu_attn.py`、`test_flashinfer.py` 等。v0.35.0 里 `tests/kernels/attention/` 有 74 个文件，`tests/v1/attention/` 有 84 个文件。

### 4. 确认运行时选中了谁

| 看什么 | 在哪里 |
|---|---|
| 选中的后端 | info 级日志：加载完模型后的汇总表 `Backends selected for …`，attention 一行写着后端名、层数和层名<br/>debug 级日志：`Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', ...].` |
| 被拒的后端与原因 | debug 级日志：`Some attention backends are not valid for cuda with AttentionSelectorConfig(...). Reasons: {...}.` |
| 物理布局 | info 级日志：`Using LBNHC KV cache layout.` |
| 某一层实际用的实现类 | 打印模型：`Attention` 层的 `extra_repr` 里有 `backend=FlashAttentionImpl` |
| CUDA Graph 模式被降级 | warning 级日志，见第五章第 5 节 |

表：确认 attention 后端选择结果的几个位置

默认日志里就能看到选了谁；要知道别的后端为什么被拒，才把日志级别调到 debug。

一个新后端的验收清单：

1. 写入：按 `slot_mapping` 写完后，逐 slot 和期望值相等；补齐的 −1 没有写任何地方；
2. 正确性：纯 decode、纯 prefill、混合 batch 三种形状下，和连续历史上的参考实现在容忍度内一致；块号打乱时仍然一致；
3. 声明：`validate_configuration` 对自己不支持的配置能说出原因；
4. 选择：指定名字时能选中；不该选中时不被选中；
5. CUDA Graph：声明的级别和实际一致。整图模式下连续跑若干步不同长度的 batch，结果和不开图时相同。

## 八、本文小结

### 1. 本篇

- **怎么选**：层构造时，平台给优先级表，每个后端的 `validate_configuration` 说行不行，全部检查后取最靠前的。H100 上默认 `FLASH_ATTN`，B200 上默认 `FLASHINFER`。一个都不合格，或者指定的不合格，都是 `ValueError`，没有兜底。
- **优先级的依据**：能在源码里找到的原因大多是「某个后端在某代硬件上不合格」：T4 上 `FLASH_ATTN` 要 8.0 起、`FLASHINFER` 因为一个已知问题把下限提到 8.0，于是落到 `TRITON_ATTN`；12.x 上 dense MLA 只有 `TRITON_MLA` 合格。H100 上两者都合格时的先后没有注释，见[第二章第 8 节](#8-优先级为什么这么排)。
- **接进引擎**：`AttentionBackend`（声明）、`AttentionMetadataBuilder`（每步一次 `build`）、`AttentionImpl`（每层每步一次 `do_kv_cache_update` 和 `forward`）。`Attention` 层用两个自定义算子和一个假依赖保证先写后读。
- **CUDA Graph**：每步变化的张量只能原地改写；补齐的行不能影响结果；看数据才能定的事放进 `build`。后端用 `_cudagraph_support` 声明能到哪一级，全模型取最低的。
- **接一个自己的后端**：排法和现有后端相同时，可以继承它的三个类，只换自己写好的那条路；父类声明过、自己没实现的能力要逐项改回假，选择器不检查的配置在构造时拦下。登记之后用 `--attention-backend` 指定，不在优先级表里的后端不会被自动选中。

**落地顺序**（自己写一个后端时）：

1. 先定 KV 的排法：能沿用「K、V 拼在最后一维」就沿用，写入可以直接用 `reshape_and_cache_flash`；
2. 写 `do_kv_cache_update` 和它的测试；
3. 写读取 kernel 和 `forward`，用连续历史上的参考实现对照，先过纯 decode，再过 prefill 和混合 batch；
4. 写 builder，先把公共字段原样搬过去，`_cudagraph_support` 先设 `NEVER`；
5. 写 `AttentionBackend` 的声明，登记，用 `--attention-backend` 指定着跑通一个小模型；
6. 再处理 CUDA Graph：把 `forward` 里的分配和分支挪进 `build`，逐级提高声明的级别；
7. 最后才考虑进优先级表、加量化、加融合。

### 2. 两篇合起来

两篇围绕的问题是：一个 attention 后端由什么组成，怎样自己写一个并用起来。

1. **算什么**：本步的 q 对这个请求全部历史的 K、V 做一次加权求和，历史存进分页的 KV cache（上篇[第二章](/attention-backends-layout-write-and-read.html#二一步-attention-算什么与分页-kv-cache)）；
2. **怎样排、写、读**：一个逻辑形状加六种物理布局；按 `slot_mapping` 写；kernel 里查 `block_table` 逐页读（上篇[第三章](/attention-backends-layout-write-and-read.html#三自己实现一个带分页-kv-cache-的-attention)到[第五章](/attention-backends-layout-write-and-read.html#五按块表逐页读的-triton-decode-kernel)）；
3. **各后端的取舍**：排法、写入、读取、元数据没有两家完全一样，所以整个后端一起换（上篇[第六章](/attention-backends-layout-write-and-read.html#六现有后端各是怎么做的)）；
4. **启动时选谁**：平台的优先级表加后端自己的能力检查（[第二章](#二什么时候选哪种后端)）；
5. **引擎怎样用它**：声明一次，`build` 每步一次，读写每层一次，整图重放时另有三条约束（[第三](#三一个后端的三个类)到[第五章](#五cuda-graph-对后端的约束)）；
6. **自己写一个**：上篇的 kernel 加本篇的三个类，登记后就能选中（[第六章](#六把-triton-decode-kernel-接成一个后端)）。

**配套代码**：`ai-learning-labs` 仓库的 `operator-development/attention-backend/`。`vllm_lab_attention.py` 是第六章的后端，要装 vLLM v0.35.0、Triton 并有 NVIDIA 显卡；`check_lab_attention.py` 在 CPU 上核对它，只要 PyTorch 和一份 vLLM v0.35.0 的源码。

## 九、自测

1. 在一台没装 FlashInfer 的 H100 机器上启动 Llama 3 8B，不指定后端，会选中哪个？如果加上 `--attention-backend FLASHINFER` 呢？

   <details markdown="1"><summary>答案</summary>
   不指定：选中 `FLASH_ATTN`。它在表里排第一而且合格；`FLASHINFER` 导入失败，只是在被拒原因里多一条 `ModuleNotFoundError`，不影响结果。指定 `FLASHINFER`：导入失败，抛 `ValueError: Selected backend AttentionBackendEnum.FLASHINFER is not valid for this configuration. Reason: [ModuleNotFoundError: No module named 'flashinfer']`，不会退回自动选择。
   </details>

2. 一个后端的 `get_supported_head_sizes` 返回 `[64, 128]`，`supported_dtypes` 是 fp16、bf16，其他都用基类默认值。它能被选来跑一个带滑动窗口的层吗？

   <details markdown="1"><summary>答案</summary>
   不能。基类的 `supports_sliding_window` 默认返回 `False`，`validate_configuration` 会记下 `sliding window not supported`。要支持就得覆盖这个方法，并在读取 kernel 里真的实现窗口。
   </details>

3. `builder.build` 和 `impl.forward` 在 Llama 3 8B 的一步里各被调几次？FlashInfer 的 `plan` 应该放在哪个里面，为什么？

   <details markdown="1"><summary>答案</summary>
   `build` 一次（32 层是同一个组），`forward` 32 次。原生 wrapper 的 `plan` 放在 `build` 里：它的结果 32 层通用，放进 `forward` 会重复做 32 次；而且它要看本步的数据、有 CPU 上的逻辑，整图 CUDA Graph 重放时 `forward` 里的 Python 不会执行。
   </details>

4. 一个模型有两组 attention 层，一组用的后端声明 `ALWAYS`，另一组声明 `UNIFORM_SINGLE_TOKEN_DECODE`。用户要求 `FULL` 模式的 CUDA Graph，结果是什么？

   <details markdown="1"><summary>答案</summary>
   全模型取最低级别 `UNIFORM_SINGLE_TOKEN_DECODE`。它不是 `ALWAYS`，也不是 `NEVER`，所以不报错：模式被降成 `FULL_AND_PIECEWISE` 或 `FULL_DECODE_ONLY`，并打一条 warning。纯 decode 的 batch 用整图，prefill 和 decode 混合的 batch 用分段图或不用图。
   </details>

5. 一个后端从 `TRITON_ATTN` 继承，换成了自己的 kernel，没有实现滑动窗口，也没有覆盖 `supports_sliding_window`。用它跑一个带滑动窗口的模型会怎样？和第 2 题的情况差在哪？

   <details markdown="1"><summary>答案</summary>
   能选中，但结果是错的。父类的 `supports_sliding_window` 返回真，能力检查通过；kernel 却照旧读整张块表，把 0 号块里不属于这个请求的数据也算了进去，没有报错。第 2 题的后端从基类继承，默认值是假，会在启动时被拒。
   </details>

6. `LAB_ATTN` 声明 `UNIFORM_SINGLE_TOKEN_DECODE`。本步有 R0 prefill 3 个 token、R1 到 R4 各 1 个，这一步用的是哪个 kernel，能不能整图重放？下一步 5 个请求都是 1 个 token 呢？

   <details markdown="1"><summary>答案</summary>
   这一步 `max_query_len` 是 3，走 `TRITON_ATTN` 的 kernel；它是混合批，不能整图重放，用分段图或逐个 kernel 启动。下一步 `max_query_len` 是 1，走自己的 kernel，能整图重放；batch 补齐到录过的档位，补出来的请求 `seq_lens` 是 0，输出 0。
   </details>

7. 把 `register_backend("LAB_ATTN", ...)` 写好、插件也装上了，启动时不加 `--attention-backend`，H100 上会选中谁？怎样确认？

   <details markdown="1"><summary>答案</summary>
   还是 `FLASH_ATTN`。登记只让名字能解析到类，`LAB_ATTN` 不在 CUDA 的优先级表里，自动选择不会问它。看启动日志里 `Backends selected for …` 那张表的 attention 一行，或者打印模型，看 `Attention` 层的 `backend=`。
   </details>

## 十、附录：优先级依据全表

原因取自源码注释、代码里的条件和 v0.35.0 文档；注释没写、但能从后端的实现推出的，标明是推断；两样都没有的，写「没有注释」。

| 现象 | 原因 | 出处 |
|---|---|---|
| 9.x（H100）上 `FLASH_ATTN` 排在 `FLASHINFER` 前面 | 非 MLA 分支只有一段注释（`cuda.py:155–157`），讲的是 10.x 上为什么默认 FlashInfer、非因果时为什么换回 FlashAttention；9.x 走的 `else` 分支（`cuda.py:167–179`）没有注释。`docs/design/attention_backends.md` 的优先级表由脚本从代码生成，也不写理由。两个后端在 9.x 上都合格，仓库里没有比较它们的基准 | `vllm/platforms/cuda.py` 的 `_get_backend_priorities` |
| 9.x 上用了多模态前缀时 `TRITON_FLASH_ATTN` 排第一 | 文档：这个组合后端在当前 query 需要对图像做双向注意力时用 Triton，其余的因果 prefill 和 decode 用 FlashAttention，两者共用 KV cache | `docs/design/attention_backends.md` 的「Triton/FlashAttention Composite」 |
| 10.x（Blackwell）上因果 attention 默认 `FLASHINFER` | 注释：10.x 上默认用 FlashInfer 做 TRTLLM 的因果 attention；它的非因果路径（cutlass 实现，dflash 用）有已知问题，所以非因果时 `FLASH_ATTN` 排在前面。TRTLLM 的 kernel 为什么更好，注释没有讲 | `cuda.py` 非 MLA 分支的注释 |
| `TRITON_ATTN` 排在 FlashAttention、FlashInfer 后面 | 排序本身没有注释。代码条件上它是兜底：`supports_compute_capability` 无条件为真，数据类型和 KV cache 类型支持得最全 | `v1/attention/backends/triton_attn.py` |
| T4（7.5）上落到 `TRITON_ATTN` | 代码条件：`FLASH_ATTN` 要 CC 8.0 起；`FLASHINFER` 本身支持 7.5，但注释写明它在 Turing 上坏了（FlashInfer 的 issue 3620，修复是 PR 3621），暂时把下限提到 8.0，修复合入后再改回 7.5 | `flash_attn.py`、`flashinfer.py` 的 `supports_compute_capability` |
| `FLEX_ATTENTION` 排在 `TRITON_ATTN` 后面 | 没有注释。从实现可以推出它适合排在 `TRITON_ATTN` 之后（推断）：<br/>每步的 `build` 要建「物理块 → 逻辑块」的反查表并构造 `BlockMask`，层的滑动窗口或多模态前缀和上一层不同时 `forward` 里还要重建；<br/>`flex_attention` 没有写到指定输出的形式，结果要再 `copy_` 一次到 `output`（注释 `Flex doesn't have an out variant today`）；<br/>KV cache 只支持 16 bit，`TRITON_ATTN` 还支持 FP8 和按 token 的 int4、int8 | `flex_attention.py:1077`、`1139–1146`、`1303–1337`、`1404–1405`；两个后端的 `supported_kv_cache_dtypes`（`flex_attention.py:97–101`、`triton_attn.py:326–334`） |
| `TURBOQUANT` 排在最后 | 代码条件：它只接四种 `turboquant_*` KV cache 类型，别的类型下 `supports_kv_cache_dtype` 不过；只有用这几种类型时前面的才都不合格、轮到它 | `turboquant_attn.py` |
| 10.x 上 MLA：`FLASHINFER_MLA` 第一，`TOKENSPEED_MLA` 第二 | `TOKENSPEED_MLA` 一行的注释：它只接 R1 的维度加 FP8 KV cache，其余配置由 `supports_combination` 拒绝；batch 大于约 8 时比 `FLASHINFER_MLA` 快，不大于 2 时变慢，所以排在后面。`FLASHINFER_MLA` 为什么排第一，注释没有讲 | `cuda.py` MLA 分支的注释 |
| 10.x 上稀疏 MLA 的顺序 | 注释给出 benchmark 的出处：vLLM 的 issue 35807。FP8 KV cache 时 FlashInfer 优先；bf16 KV cache 时 query head 不多于 16 的优先 FA4，否则优先 FlashMLA（FlashMLA 对少 head 要补齐） | `cuda.py` MLA 分支的注释；`attention_backends.md` 的脚注 |
| 12.x 上 dense MLA 只有 `TRITON_MLA` | 代码条件：别的 dense MLA 后端的 `supports_compute_capability` 都不含 12：`FLASHMLA` 是 9、10，`FLASH_ATTN_MLA` 是 9，`FLASHINFER_MLA`、`CUTLASS_MLA`、`TOKENSPEED_MLA` 是 10 | 各 MLA 后端文件 |
| 9.x 及其他 CC 上 MLA：`FLASH_ATTN_MLA` 在 `FLASHMLA` 前 | 没有注释。这张表里的 `FLASHINFER_MLA` 只认 10，在这些 GPU 上不会合格；A100（8.0）上前两个也不合格（分别只认 9 和 9、10），落到 `TRITON_MLA` | `cuda.py` 与各 MLA 后端文件 |
| ROCm 的 gfx1201、gfx1100 上 `TRITON_ATTN` 和 `ROCM_ATTN` 对调 | 对调本身的理由注释没有写，只解释了例外：KV cache 是 `fp8_e5m2` 时不对调，因为 `Attention` 层对接受 FP8 query 的后端拒绝 `fp8_e5m2`，gfx1201 上的 `TRITON_ATTN` 正是这样 | `vllm/platforms/rocm.py` |
| ROCm 上开了 KV 传输时不放 `ROCM_ATTN` | 注释：它的原生 K、V 视图不对称，KV connector 的传输语义还没验证过 | `rocm.py` |
| ROCm 上 encoder-decoder 模型去掉 `ROCM_ATTN` | 注释：它还在用 K、V 在最外一维的旧布局，和 encoder 后端的布局不兼容，而 encoder 和 decoder 的布局必须一致 | `rocm.py` |

表：attention 后端优先级的依据（vLLM v0.35.0，源码注释、代码条件与文档）

`AttentionBackendEnum` 里还有一个 `TORCH_SDPA`，值是空串，注释写明只给 ViT 用；它不在任何平台的优先级表里。

[^q0]: 选择发生在模型构造时，每个 `Attention` 层调一次 `get_attn_backend`。它把 19 个配置字段（head 维数、数据类型、有没有滑动窗口等）合成 `AttentionSelectorConfig` 交给当前平台。CUDA 和 ROCm 平台按 GPU 架构、是否 MLA 给出一张有序的后端表，逐个调它们的 `validate_configuration`，收集不合格的原因，导入失败也算一条；合格的里取排位最靠前的。H100 上默认 `FLASH_ATTN`，Blackwell 上默认 `FLASHINFER`。一个都不合格时抛 `ValueError`，列出每个后端被拒的原因；用户指定的后端不合格时也抛 `ValueError`，不退回自动选择。CPU 平台例外：换成 CPU 的后端并打一条日志。详见[第二章](#二什么时候选哪种后端)。

[^q1]: 三个类。`AttentionBackend` 的子类只有类方法：`get_name`、`get_impl_cls`、`get_builder_cls` 必须实现，其余是能力声明（数据类型、head 维数、块大小、各项特性）和对 KV cache 形状的要求（`customize_spec`、`supported_kv_cache_layouts`），在层构造时的选择和启动时的 KV cache 规划里被调。`AttentionMetadataBuilder` 的子类每组层一个实例，启动时构造并预分配缓冲区，每步在模型前向之前被调一次 `build`，把 `CommonAttentionMetadata` 加工成本后端的元数据；录 CUDA Graph 时被调 `build_for_cudagraph_capture`。`AttentionImpl` 的子类每层一个实例，层构造时创建，每步被调一次 `do_kv_cache_update`（按 `slot_mapping` 把本步的 K、V 原地写进 `kv_cache`）和一次 `forward`（读 `kv_cache`，结果写进预分配的 `output`）。详见[第三章](#三一个后端的三个类)和[第四章](#四引擎怎样调到这三个类)。
