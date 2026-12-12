---
layout: post
series: algorithm-tooling
title: "算法工程师的工具箱（05）：Hugging Face 生态——六个库与一次 LoRA SFT 的组装"
subtitle: "The Hugging Face Ecosystem: Six Libraries, a Six-Line LoRA SFT, and Why Reading the Source Is the Fastest Way to Learn"
tags: [AI, LLM, PyTorch, Python]
catalog: true
updated: 2026-11-14
---

前两篇的训练循环训的是自己写的小模型。真实工作里模型不是自己写的——是从 Hugging Face Hub 下载的 Llama、Qwen、DeepSeek；数据也不是随机切窗口——是 Hub 上的数据集经过 chat template、loss mask、packing；训练器也不是二十行——是 `trl` 的 `SFTTrainer` / `DPOTrainer` / `GRPOTrainer`。Hugging Face 的六个库把这条路铺好了，六行代码能组装一次 LoRA SFT。这一篇讲六个库各管什么、六行背后发生了什么、以及一个比任何教程都重要的习惯：**卡住的时候直接读源码**。

全篇的核心问题是：

> **能不能用 `peft` + `trl` 在一小时内跑起一个 LoRA SFT？[^q0] 卡住的时候能不能直接读源码找到原因？[^q1]**

## 一、总览

按一次微调里遇到东西的顺序：先看 Hub 上下载下来的是什么（第二章：三个文件），再看六个库各接手哪一段（第三章），然后把六行代码写出来、对照《[算法工程师的工具箱（03）：PyTorch 使用层（上）——五个对象与二十行训练循环](/pytorch-in-use-five-objects-and-a-training-loop.html#六二十行训练循环训一个小-transformer)》里的二十行训练循环，看每一行背后发生了什么（第四章），在一个 0.5B 模型上真的跑一遍、看清 chat template、loss mask、LoRA 参数量这些名词的实物（第五章），最后讲一个习惯：卡住的时候去哪读源码（第六章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先认识下载下来的文件和六个库，再组装并跑通一次 LoRA SFT，最后讲卡住时去读哪段源码
flowchart TB
    subgraph GP["认识零件（第二、三章）"]
        direction TB
        C2["<b>Hub 上的三个文件（第二章）</b><br/>• config.json：结构超参数<br/>• tokenizer.json 与 tokenizer_config.json<br/>• safetensors：权重"]
        C3["<b>六个库各管什么（第三章）</b><br/>• transformers、datasets、tokenizers<br/>• peft、trl、accelerate<br/>• generate 的采样参数"]
        C2 -->|"谁来读这些文件"| C3
    end
    subgraph GA["组装与跑通（第四、五章）"]
        direction TB
        C4["<b>六行组装一次 LoRA SFT（第四章）</b><br/>• 代码<br/>• 背后发生的事，对照二十行训练循环"]
        C5["<b>在 0.5B 模型上跑通（第五章）</b><br/>• chat template、LoRA 挂到哪<br/>• loss mask 的比例<br/>• 20 步与合并"]
        C4 -->|"换成小模型真的跑一遍"| C5
    end
    C6["<b>为什么读源码是最快的路（第六章）</b><br/>• 六个入口与它们的长度<br/>• 从 compute_loss 往下追"]
    C3 -->|"六个库拼成一次微调"| C4
    C5 -->|"卡住的时候去哪读"| C6
    classDef part fill:#e3f2fd,stroke:#1565c0;
    classDef build fill:#e8f5e9,stroke:#2e7d32;
    classDef src fill:#fff3e0,stroke:#ef6c00;
    class C2,C3 part;
    class C4,C5 build;
    class C6 src;
```

**说明**：

- **Hub 上的三个文件**：`config.json` 能算出参数量，`tokenizer.json` 带词表、特殊 token 和 chat template，`*.safetensors` 是 `state_dict` 的磁盘格式（[第二章](#二hub-上的三个文件)）。
- **六个库各管什么**：六个库各接手一段，对应《PyTorch 使用层（上）》的五个对象（[第三章](#三六个库各管什么)）。
- **六行组装一次 LoRA SFT**：chat template、loss mask、packing、LoRA 挂载这些事，在二十行训练循环里都有位置（[第四章](#四六行组装一次-lora-sft)）。
- **在 0.5B 模型上跑通**：可训练参数 1.78%，85% 的 token 被 mask，20 步 loss 5.3 → 1.7，答案学会了但没学会停（[第五章](#五在-05b-模型上跑通)）。
- **为什么读源码是最快的路**：`modeling_llama.py`、`dpo_loss`、`grpo_trainer.py` 等六个入口，从 `compute_loss` 往下追（[第六章](#六为什么读源码是最快的路)）。

### 1. 六个库

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：Hugging Face 六个库的分工：Hub 存放，datasets / tokenizers 准备数据，transformers / peft / trl 训练，accelerate 分发
flowchart LR
    HUB["<b>Hub</b><br/>• config.json<br/>• safetensors<br/>• tokenizer.json<br/>• 数据集"]
    DS["<b>datasets</b><br/>• load<br/>• map<br/>• filter<br/>• streaming<br/>• Arrow"]
    TOK["<b>tokenizers</b><br/>• BPE 训练与编码（Rust 内核）<br/>• chat template 由 transformers 的 PreTrainedTokenizer 应用"]
    TF["<b>transformers</b><br/>• AutoModel<br/>• AutoTokenizer<br/>• generate<br/>• Trainer"]
    PEFT["<b>peft</b><br/>• LoraConfig<br/>• get_peft_model<br/>• merge_and_unload"]
    TRL["<b>trl</b><br/>• SFTTrainer<br/>• DPOTrainer<br/>• GRPOTrainer<br/>• RewardTrainer"]
    ACC["<b>accelerate</b><br/>• launch<br/>• 设备放置<br/>• DDP / FSDP / DeepSpeed 配置"]

    HUB --> DS & TF
    DS --> TOK --> TRL
    TF --> PEFT --> TRL
    TRL --> ACC

    classDef lib fill:#eef4fb,stroke:#5b8dc9,stroke-width:1px,color:#222
    classDef hub fill:#fff7e0,stroke:#c98a00,stroke-width:2px,color:#222
    class DS,TOK,TF,PEFT,TRL,ACC lib
    class HUB hub
```

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | Hub 上的三个文件 | `config.json`、`tokenizer.json`、`*.safetensors`；从 config 算参数量 |
| 三 | 六个库各管什么 | `transformers`、`datasets`、`tokenizers`、`peft`、`trl`、`accelerate` |
| 四 | 六行组装一次 LoRA SFT | 代码；背后的每件事在《PyTorch 使用层（上）》二十行训练循环里的位置 |
| 五 | 在 0.5B 模型上跑通 | chat template、loss mask 比例、LoRA 参数量、20 步的 loss |
| 六 | 为什么读源码是最快的路 | 六个入口与它们的长度；从 `compute_loss` 往下追 |
| 七 | 本文小结 | |
| 八 | 自测 | 五道题 |

Table: 本文的章节安排

## 二、Hub 上的三个文件

拿到一个模型的 Hub 页面，先看三个文件：

### 1. `config.json`：结构超参数

```json title='Qwen2.5-0.5B 的 config.json 关键字段'
{"hidden_size": 896, "num_hidden_layers": 24, "num_attention_heads": 14, "num_key_value_heads": 2,
 "intermediate_size": 4864, "vocab_size": 151936, "tie_word_embeddings": true, ...}
```

这是 Qwen2.5-0.5B 的 `config.json`，各字段的含义：

| 字段 | 值 | 意思 |
|---|---:|---|
| `hidden_size` | 896 | 每个 token 在模型里是一个 896 维的向量（《[算法工程师的数学（01）：向量、矩阵与形状——一个 token 过一层要算多少](/vectors-matrices-shapes-and-flops.html)》的 $$d$$） |
| `num_hidden_layers` | 24 | 这样的 Transformer 层叠了 24 层 |
| `num_attention_heads` | 14 | attention 分 14 个头，每头 $$896 / 14 = 64$$ 维 |
| `num_key_value_heads` | 2 | K、V 只有 2 个头，14 个 Q 头分成 2 组共用（GQA，省 KV cache） |
| `intermediate_size` | 4864 | MLP 中间那一层的宽度（896 → 4864 → 896） |
| `vocab_size` | 151936 | 词表大小，也就是输出层要打多少个分 |
| `tie_word_embeddings` | true | 输出层 `lm_head` 与输入的词嵌入表共用同一份权重 |

Table: `config.json` 主要字段的含义（Qwen2.5-0.5B）

这几个数决定了模型的全部结构——一个 decoder-only Transformer 就是下面这张图，`config.json` 的每个字段对应图里一个尺寸：

```mermaid
%% 图：config.json 里的数字在 decoder-only 结构里的位置（Qwen2.5-0.5B）
flowchart TB
    E["<b>Embedding：vocab × hidden</b><br/>151936 × 896"]
    subgraph L["× num_hidden_layers = 24 层，每层结构相同"]
        N1["RMSNorm（896）"]
        subgraph A["Attention：四个线性层"]
            Q["q_proj 896 → 896"]
            K["k_proj 896 → 128"]
            V["v_proj 896 → 128"]
            O["o_proj 896 → 896"]
        end
        N2["RMSNorm（896）"]
        subgraph M["MLP：三个线性层（SwiGLU）"]
            G["gate_proj 896 → 4864"]
            U["up_proj 896 → 4864"]
            D["down_proj 4864 → 896"]
        end
        N1 --> A --> N2 --> M
    end
    E --> L --> NF["RMSNorm"] --> H["<b>lm_head：896 → 151936</b><br/>tie_word_embeddings：与 Embedding 共用同一份权重"]
    classDef box fill:#eef4fb,stroke:#5b8dc9,color:#222
    class E,N1,N2,NF,H,Q,K,V,O,G,U,D box
```

`config.json` 里的数字在结构里的位置。`num_attention_heads: 14` 与 `num_key_value_heads: 2` 决定 k/v 的宽度：每个头 $$896 / 14 = 64$$ 维，K、V 只有 2 个头，所以是 $$2 \times 64 = 128$$（GQA，见《现代 LLM 结构》的[《Attention 变体与 KV cache》](/attention-variants-and-kv-cache.html)）。

参数量就是把图里每个矩形的面积加起来（《[算法工程师的数学（01）：向量、矩阵与形状——一个 token 过一层要算多少](/vectors-matrices-shapes-and-flops.html)》"从结构算参数量"），Qwen2 的 q/k/v 带 bias：

| 部件 | 形状 | 参数 |
|---|---|---:|
| `q_proj` | 896 × 896 + 896 | 803,712 |
| `k_proj`、`v_proj` | 各 896 × 128 + 128 | 229,632 |
| `o_proj` | 896 × 896 | 802,816 |
| `gate_proj`、`up_proj`、`down_proj` | 各 896 × 4864 | 13,074,432 |
| 两个 RMSNorm | 各 896 | 1,792 |
| **一层合计** | | **14,912,384** |
| 24 层 | | 357,897,216 |
| Embedding（与 lm_head 共用） | 151936 × 896 | 136,134,656 |
| 最后的 RMSNorm | | 896 |
| **总计** | | **494,032,768** |

Table: Qwen2-0.5B 各部件的形状与参数量

`tie_word_embeddings: true` 说明输出层与词嵌入共享一份权重——小模型常这样做，否则 `lm_head` 还要再加 136M，词嵌入就占了近一半。加载后 `sum(p.numel() for p in model.parameters())` 数出 494M，与名字里的 "0.5B" 对上。《[现代 LLM 结构（01）：从 GPT-2 到 Llama——五处改动与参数量](/gpt2-to-llama-five-changes-and-parameter-count.html#四参数量从-configjson-到-803b)》「参数量：从 config.json 到 8.03B」一章专门教从 `config.json` 算参数量。

### 2. `tokenizer.json` 与 `tokenizer_config.json`

词表、合并规则、特殊 token（`<|im_start|>`、`<|im_end|>`、`<|endoftext|>`）、以及 **chat template**——一段 [Jinja](# "tip: Python 生态的模板引擎（Flask / Django 网页模板用的那个）：模板里用 for 循环遍历 messages，用双花括号占位符填入 message.content，渲染后得到一个字符串。chat template 用它把 messages 列表渲染成模型训练时见过的那种带特殊 token 的文本") 模板，规定"一轮对话怎么拼成一个字符串"。第五章会看到它的输出。tokenizer 本身在《[预训练（02）：分词与词表：BPE、词表大小与 token 效率](/tokenizer-vocabulary-and-token-efficiency.html)》里讲。

### 3. `*.safetensors`：权重

`state_dict`（《PyTorch 使用层（上）》「[参数与状态](/pytorch-in-use-five-objects-and-a-training-loop.html#3-参数与状态)」一节）的磁盘格式。一个 `.safetensors` 文件只有三段：8 个字节写 header 有多长，然后是一段 JSON header，然后是所有张量的原始字节首尾相接：

![safetensors 文件的字节布局——8 字节 header 长度、JSON header（每个张量的名字、dtype、shape 与在数据区的字节区间）、数据区（纯字节）；读某一层只需按 data_offsets 定位并 mmap 那一段；大模型按名字分成多个分片，由 index.json 记录每个张量在哪个文件](/img/in-post/hf-safetensors-layout.svg)

这个格式有三个后果（图 3 下方各一句）：

1. **能只读某一层**：读 header 就知道每个张量的字节区间，内存映射那一段即可，不必把 1 GB 全读进来——`from_pretrained(..., device_map=...)` 按层加载靠的就是它。
2. **不能执行代码**：header 是纯 JSON，数据区只是张量的原始字节（没有任何 Python 对象），加载过程不做任何反序列化——`torch.save` 的 pickle 格式则可以在加载时执行任意代码，所以 Hub 默认用 safetensors。
3. **分片**：大模型按张量名切成 `model-0000k-of-0000n.safetensors`，`model.safetensors.index.json` 是"张量名 → 在哪个文件"的索引。

模型卡（README）里的评测数字要带着 《[算法工程师的数学（08）：统计推断与拟合——评测的置信区间与 scaling law](/statistical-inference-and-fitting-scaling-laws.html)》的置信区间读。以 Qwen2.5-0.5B 技术报告里的两个数为例：GSM8K 41.6%，这个集有 1,319 题，95% 区间 $$\pm 1.96\sqrt{0.416 \times 0.584 / 1319} \approx \pm 2.7$$ 个点；HumanEval 30.5%，只有 164 题，区间 $$\pm 7.0$$ 个点。所以两个 0.5B 模型在 HumanEval 上差 5 个点，分不出谁好；差 2 个点的 GSM8K 也在噪声里。

## 三、六个库各管什么

| 库 | 负责 | 要会的 |
|---|---|---|
| `transformers` | 模型定义与加载（`modeling_llama.py` 一类）、tokenizer 封装、`generate`、`Trainer` | `AutoModelForCausalLM.from_pretrained(..., dtype=torch.bfloat16)`<br/>`tokenizer.apply_chat_template`<br/>`generate` 的采样参数<br/>读 `modeling_*.py` |
| `datasets` | 数据加载与处理，底层是 Apache Arrow（内存映射、零拷贝） | `load_dataset`<br/>`map(batched=True, num_proc=...)`、`filter`<br/>`streaming=True` 处理放不进内存的语料 |
| `tokenizers` | 分词器的训练与快速编码（Rust 实现） | 训练一个 BPE 词表<br/>理解 `tokenizer.json` 里的 normalizer / pre-tokenizer / model / post-processor 四段 |
| `peft` | 参数高效微调 | `LoraConfig(r, lora_alpha, target_modules, dropout)`<br/>`get_peft_model`<br/>训练后 `merge_and_unload` 合回基座 |
| `trl` | 后训练的各个 Trainer | `SFTTrainer`（自动处理 chat template、packing、loss mask）<br/>`DPOTrainer`、`GRPOTrainer`、`RewardTrainer` |
| `accelerate` | 把单卡脚本变多卡，统一 DDP / FSDP / DeepSpeed 的启动 | `accelerate config` 生成配置<br/>`accelerate launch train.py` |

Table: Hugging Face 六个库各自负责的事

它们的分工对应《PyTorch 使用层（上）》的「[五个对象](/pytorch-in-use-five-objects-and-a-training-loop.html#1-五个对象)」——每个库产出（或改造）训练循环里的一个东西：

| 库 | 产出的对象 | 对应《PyTorch 使用层（上）》的对象 |
|---|---|---|
| `transformers` | 模型（一个 `nn.Module`）与 tokenizer | `nn.Module`；`TinyGPT` 换成 `AutoModelForCausalLM` |
| `datasets` | `Dataset`（Arrow 格式，可直接喂 `DataLoader`） | `Dataset` / `DataLoader`；`get_batch` 换成它 |
| `tokenizers` | 把文本变成 `input_ids` 的编码器 | `Dataset.__getitem__` 里"字符 → id"那一步 |
| `peft` | 改造后的 `nn.Module`：线性层旁挂上 LoRA，基座 `requires_grad=False` | `nn.Module` + `requires_grad` |
| `trl` | 训练循环本身（`SFTTrainer` 等） | 二十行 |
| `accelerate` | 多卡启动与设备放置 | 《PyTorch 使用层（下）》「多卡启用即可」里的 DDP / FSDP |

Table: 六个库产出的对象与《PyTorch 使用层（上）》五个对象的对应

### `generate` 的采样参数

`model.generate(..., do_sample=True, temperature=0.7, top_p=0.9, max_new_tokens=256)` 里的每个参数都在改"从 logits 里怎么挑下一个 token"这一步，数学都在《[算法工程师的数学（05）：从最大似然到交叉熵——第一个要会推的 loss](/from-maximum-likelihood-to-cross-entropy.html#七softmax)》「softmax」与「[温度与采样](/from-maximum-likelihood-to-cross-entropy.html#八温度与采样)」两章里：

- `do_sample=False` 是 **greedy**：每步取分数最高的那个 token，同一个 prompt 每次输出一样。
- `temperature=0.7`：logits 先除以 0.7 再过 softmax，分布变尖，高分 token 更容易被选中；大于 1 则变平、更随机。
- `top_p=0.9`：按概率从大到小累加到 0.9 为止，只在这些 token 里采样，把长尾里的低概率 token 直接砍掉（`top_k` 是同样的思路，按个数截断）。
- `max_new_tokens=256`：最多生成多少个新 token，到了就停；另一个停止条件是生成了 `eos_token_id`。

实现上每个采样参数都是一个 `LogitsProcessor`：`generate` 每一步拿到 logits 后，把它们串起来依次做一次变换（温度是除法、top-p 是把落选 token 的 logit 置成 $$-\infty$$），再从变换后的分布里采样。本文第六章给源码入口。

## 四、六行组装一次 LoRA SFT

### 1. 代码

```python title='六行 LoRA SFT：from_pretrained → get_peft_model → SFTTrainer'
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B", dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", lora_dropout=0.05))
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
trainer = SFTTrainer(model=model, train_dataset=ds, processing_class=tok, args=SFTConfig(...))
trainer.train()
```

六行，来自四个库，每行做一件事：

1. `AutoModelForCausalLM.from_pretrained`（transformers）：按 Hub 上的 `config.json` 搭出结构，把 `*.safetensors` 里的权重装进去，得到一个普通的 `nn.Module`；`dtype=torch.bfloat16` 让 8B 权重占 16 GB 而不是 32 GB。
2. `AutoTokenizer.from_pretrained`（transformers）：读 `tokenizer.json`，得到"字符串 ↔ token 编号"的转换器，里面带着 chat template。
3. `get_peft_model(model, LoraConfig(...))`（peft）：把基座的全部参数冻结，在每个线性层旁边挂一对小矩阵 $$A$$、$$B$$（秩 `r=16`），之后只训这些小矩阵——这就是 LoRA。
4. `load_dataset(...)`（datasets）：从 Hub 下载一个对话数据集，得到一个按行取样本的 `Dataset`，每条是一个 `messages` 列表。
5. `SFTTrainer(...)`（trl）：把模型、数据、tokenizer 与训练超参数（`SFTConfig`：学习率、batch、步数、bf16……）装进一个训练器。
6. `trainer.train()`：跑《PyTorch 使用层（上）》那二十行训练循环——下一节逐行对应。

### 2. 背后发生的事

把《PyTorch 使用层（上）》的二十行训练循环拿过来（SFT 版本：用 `DataLoader` 取数、loss 带 `ignore_index`），六行背后每一件事都在里面有对应位置：

```python title="六行背后的训练循环：每一行都在表里有位置"
# !ref load
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to("cuda")
# !ref peft
model = get_peft_model(model, LoraConfig(...))
# !ref opt
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
# !ref sched
sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)
# !ref loader
for step, batch in enumerate(loader):  # Dataset.__getitem__ + collate_fn
    # !ref todevice
    batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
    # !ref autocast
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # !ref forward
        logits = model(batch["input_ids"])
        # !ref loss
        loss = F.cross_entropy(logits.view(-1, V).float(), batch["labels"].view(-1), ignore_index=-100)
    # !ref backward
    loss.backward()
    # !ref clip
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    # !ref step
    opt.step()
    # !ref schedstep
    sched.step()
    # !ref zero
    opt.zero_grad(set_to_none=True)
    # !ref log
    if step % 10 == 0:
        log(loss.item(), sched.get_last_lr()[0])
```

| 发生的事 | 谁做的 | 对应训练循环里的哪一行 |
|---|---|---|
| 数据被套上 chat template：每一轮用 `im_start` / `im_end` 一类特殊 token 包起来（第五章有实例） | `SFTTrainer` 调 `tok.apply_chat_template` | [取 batch](#loader)：`Dataset.__getitem__` 返回的 `input_ids` 就是模板渲染后再 tokenize 的结果 |
| 回复之外的 token 的 label 被置成 −100 | `SFTTrainer`——`prompt` / `completion` 格式的数据用 `completion_only_loss`；`messages` 格式要用 `assistant_only_loss=True`（且模板需支持 generation 标记），两个开关对应两种数据契约 | [算 loss](#loss)：`ignore_index=-100` 就是 **SFT 的 loss mask**；`labels` 是在[取 batch](#loader) 的 `collate_fn` 里造出来的 |
| 多条短样本被 pack 进一个序列（可选） | `SFTConfig(packing=True)` | [取 batch](#loader) 的 `collate_fn` |
| LoRA 的 $$A$$、$$B$$ 被挂到每个线性层旁边，基座冻结 | `get_peft_model` | [挂 LoRA](#peft)：改造 `nn.Module`，基座参数 `requires_grad=False` |
| AdamW 只更新 $$A$$、$$B$$ | `Trainer` 只把 `requires_grad=True` 的参数交给优化器 | [建优化器](#opt) |
| bf16、梯度裁剪、学习率调度、日志、checkpoint | `SFTConfig` 的字段：`bf16=True`、`max_grad_norm`、`lr_scheduler_type` / `warmup_steps`、`logging_steps` / `save_steps` | [autocast](#autocast)、[梯度裁剪](#clip)、[调度器](#sched) 与 [`sched.step()`](#schedstep)、[日志](#log) |
| 权重按 `dtype` 装进显存，每个 batch 搬到 GPU | `from_pretrained(dtype=...)`；batch 的搬运由 `Trainer` 的 `_prepare_inputs` 做 | [加载模型](#load)<br/>[搬到 GPU](#todevice) |
| **前向、反向、更新、清梯度这四步与普通训练循环逐字相同**——SFT 的特殊性全在数据与 `labels` 上，不在这四行里 | `Trainer.training_step` 与 `_inner_training_loop`，反向走 `accelerate` | [前向](#forward)<br/>[反向](#backward)<br/>[更新](#step)<br/>[清梯度](#zero) |

Table: SFTTrainer 一次训练背后发生的事

`LoraConfig` 的四个参数：`r` 是秩（《[算法工程师的数学（03）：正交与旋转、特征值与 SVD——从 RoPE 到 LoRA](/orthogonal-rotation-svd-and-low-rank.html)》）；`lora_alpha` 是缩放，实际加到输出上的是 $$\frac{\alpha}{r} BA x$$，常取 $$\alpha = 2r$$；`target_modules="all-linear"` 把七个线性层都挂上（也可以只挂 `q_proj, v_proj`）；`lora_dropout` 是 LoRA 分支上的 dropout。

## 五、在 0.5B 模型上跑通

用 Qwen2.5-0.5B 与 12 条写死的问答（"What is the capital of France?" → "Paris." 一类），在 CPU 上训 20 步，把六行背后的每件事打印出来。第四章那六行换成这个模型与这份数据，就是下面这段——多出来的几行只是为了把中间结果打出来：

```python title='在 Qwen2.5-0.5B 上跑通 LoRA SFT 并打印中间结果'
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32)      # CPU 上 fp32 最稳
print(tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": a}], tokenize=False))

model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", lora_dropout=0.05, task_type="CAUSAL_LM"))
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)                     # 可训练参数量

ds = Dataset.from_list([{"prompt": [{"role": "user", "content": q}], "completion": [{"role": "assistant", "content": a}]} for q, a in QA])
args = SFTConfig(max_steps=20, per_device_train_batch_size=4, learning_rate=2e-4, max_length=128, completion_only_loss=True, ...)
trainer = SFTTrainer(model=model, train_dataset=ds, processing_class=tok, args=args)
batch = next(iter(trainer.get_train_dataloader()))
masked = (batch["labels"] == -100).sum().item()                                             # loss mask 的比例
trainer.train()

ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**ids, max_new_tokens=12, do_sample=False, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
merged = model.merge_and_unload()
```

### 1. 模型与 chat template

```text title='模型结构与一条样本过 chat template 后的样子'
config.json: hidden 896, layers 24, heads 14/2 kv, intermediate 4864, vocab 151936, tie_embeddings True
参数量 494 M; tokenizer 词表 151665; chat template 有

一条样本经 chat template：
'<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\nParis.<|im_end|>\n'
```

Qwen 的模板自动加了一段默认 system prompt；每一轮用 `<|im_start|>角色\n内容<|im_end|>\n` 包起来。**模型学到的"对话格式"就是这几个特殊 token 的排列**，推理时必须用同一个模板，否则模型不知道该在哪开始回答。

### 2. LoRA 挂到哪、多少参数

> 这里只给一份能跑的配置。`r`、`target_modules`、`lora_alpha`、学习率各取多少、依据是什么，见《[LoRA 专题（02）：选参：r、target_modules、alpha、lr 与 QLoRA / DoRA / PiSSA 各让模型变成什么](/lora-hyperparameters-rank-targets-alpha-lr-and-variants.html)》的对照实验。

```text title='LoRA 挂在七个线性层上：可训练 1.78%'
可训练 8.80 M / 494 M = 1.78%
训练状态 ≈ 可训练 × 16 B = 141 MB；冻结权重 fp32 1.98 GB（bf16 时减半）
挂了 LoRA 的线性层: ['down_proj', 'gate_proj', 'k_proj', 'o_proj', 'q_proj', 'up_proj', 'v_proj']
```

七个线性层——与 《[算法工程师的数学（03）：正交与旋转、特征值与 SVD——从 RoPE 到 LoRA](/orthogonal-rotation-svd-and-low-rank.html)》表里的七个一一对应。0.5B 模型上 $$r = 16$$ 是 1.78%（比 8B 的 0.52% 高，因为小模型 $$d$$ 小、$$r(m + n) / mn$$ 更大）。按《[PyTorch 使用层（下）](/pytorch-in-use-mixed-precision-memory-ledger-and-multi-gpu.html#三显存的账)》「显存的账」算：训练状态只有 141 MB，冻结权重 2 GB（fp32）——这个模型在 CPU 上都能微调。

### 3. loss mask 的比例

```text title='一个 batch 里 85% 的 token 被 mask 成 -100'
一个 batch: input_ids (4, 36), labels 里被 mask 成 -100 的 token 122/144 (85%，prompt 与 padding 不算 loss)
```

4 条样本 padding 到 36 长，144 个位置里 122 个是 −100：system prompt、user 的问题、padding 都不算 loss，**只有 assistant 的那几个 token（`Paris.<|im_end|>`）进入交叉熵**。这就是 《[算法工程师的数学（05）：从最大似然到交叉熵——第一个要会推的 loss](/from-maximum-likelihood-to-cross-entropy.html)》「四、三步推出 loss」"SFT 只对回答部分求和"的实物。85% 被 mask 掉意味着有效 token 很少——真实 SFT 数据的回复要长得多，比例会反过来。

### 4. 20 步

```text title='20 步后的 loss 与两条生成：答对了但停不下来'
loss: 第 1 步 5.254 → 最后 1.658  (15 s, 0.8 s/步)
Q: What is the capital of France?   A: 'Paris.看查看\npositories\nThe capital of the United States'
Q: What is the capital of Italy?    A: 'Rome.看查看\nRowAtIndexPath\n Florence.看查看\nRowAtIndexPath'
```

loss 从 5.3 降到 1.7；生成时**答案学会了**（Paris、Rome——后者不在训练数据里，是基座本来就会的），但**没学会在 `<|im_end|>` 停下**，接着吐出乱码。12 条数据、20 步，模型见到 `<|im_end|>` 这个 token 的次数太少。这是一个真实的 SFT 现象：**结束符必须进 loss、且要见够多次**，否则模型不会停。《[后训练（01）：SFT：指令数据、chat template、loss mask 与参数高效微调](/sft-data-chat-template-loss-mask-and-peft.html#四目标loss-maskpacking-与归约)》「目标：loss mask、packing 与归约」一章专门讲 SFT 数据的这些细节；这里它是一个"六行跑通了，但要看懂输出"的例子。

### 5. 合并

```text title='merge_and_unload 后参数量不变'
merge_and_unload 后参数量 494 M（LoRA 已合回基座，推理零开销）
```

$$W' = W + \frac{\alpha}{r} BA$$，《[算法工程师的数学（03）：正交与旋转、特征值与 SVD——从 RoPE 到 LoRA](/orthogonal-rotation-svd-and-low-rank.html)》的"合并"用法。

## 六、为什么读源码是最快的路

Hugging Face 的库是当前算法工作的事实标准，也是**最好的教材**——比论文更准确（论文写的是想法，代码写的是实际做法），比教程更完整。

| 想学 | 读 | 大约多长 |
|---|---|---|
| Llama 的结构 | `transformers/models/llama/modeling_llama.py`：`LlamaAttention`、`LlamaMLP`、`LlamaDecoderLayer`、`apply_rotary_pos_emb` | 核心几百行；每个类都是《PyTorch 使用层（上）》讲的 `nn.Module` |
| DPO 的 loss 到底怎么算 | `trl/trainer/dpo_trainer.py` 里 `dpo_loss`：把 《[算法工程师的数学（06）：熵、交叉熵与 KL——从困惑度到 DPO](/entropy-cross-entropy-and-kl-to-dpo.html)》推出的公式变成十几行代码，还能看到 IPO、hinge 等变体各改了哪一行 | 几十行 |
| GRPO 的优势怎么算、KL 怎么加 | `trl/trainer/grpo_trainer.py`：《[算法工程师的数学（07）：导数、梯度与链式法则——softmax 的梯度与策略梯度](/derivatives-gradients-chain-rule-and-policy-gradient.html)》的 $$(R - \text{mean}) / \text{std}$$ 与裁剪 | 几百行 |
| LoRA 怎么挂上去 | `peft/tuners/lora/layer.py`：`Linear.forward` 里 `result += lora_B(lora_A(dropout(x))) * scaling` | 一行核心——《[算法工程师的数学（03）：正交与旋转、特征值与 SVD——从 RoPE 到 LoRA](/orthogonal-rotation-svd-and-low-rank.html)》的 $$BAx$$ |
| SFT 的 loss mask 与 packing | `trl/trainer/sft_trainer.py` 与它的 data collator | 几百行 |
| `generate` 的采样 | `transformers/generation/utils.py` 与 `logits_process.py`：temperature、top-k、top-p 各是一个 `LogitsProcessor` | 每个 processor 十几行——《[算法工程师的数学（05）：从最大似然到交叉熵——第一个要会推的 loss](/from-maximum-likelihood-to-cross-entropy.html)》「七、softmax」 |

Table: 值得直接读的 Hugging Face 源码入口

这六个入口后来各读成了一篇：[《读 Hugging Face 源码》](/reading-hugging-face-source-code.html)（四篇）——01 `from_pretrained` 与一次前向到 loss、02 `generate` 的循环、03 tokenizers 与 datasets、04 peft 与 trl 的三种 loss——每篇从上表的一行进入，读到与 L0 / L4 / L5 的公式对应的那几行为止。

做法是：**遇到一个后训练概念，先读它在 `trl` 里的实现，再读论文。** 库的版本变化快，函数名会变（本文写作时的接口未必与你读到时一致），但找到入口的方法不变——从 Trainer 的 `compute_loss` 往下追，或者在编辑器里对着一个 API 名按"跳转到定义"。读到一个看不懂的公式，回《算法工程师的数学》里讲它的那一篇；读到一个看不懂的形状操作，回《[数据科学三剑客](/numpy-pandas-matplotlib-for-algorithm-engineers.html#四reshapetranspose-与-einsum)》「reshape、transpose 与 einsum」一章。

## 七、本文小结

- **Hub 上的三个文件**：`config.json`（结构超参数，能算出参数量）、`tokenizer.json`（词表、特殊 token、chat template）、`*.safetensors`（`state_dict` 的磁盘格式，可部分加载、不能执行代码）。
- **六个库**各管一段：`transformers` 给模型与 tokenizer、`datasets` 给数据（Arrow）、`tokenizers` 训与编码词表、`peft` 挂 LoRA、`trl` 给后训练的 Trainer、`accelerate` 给多卡启动；对应《PyTorch 使用层（上）》的五个对象。
- **六行组装 LoRA SFT**，背后的每件事——chat template、loss mask（−100）、packing、LoRA 挂载、只更新 $$A, B$$、bf16 / 裁剪 / 调度——都在二十行训练循环里有位置。
- 0.5B 上跑通：七个线性层挂 LoRA、可训练 1.78%、训练状态 141 MB；一个 batch 85% 的 token 被 mask；20 步 loss 5.3 → 1.7，答案学会了但没学会停——**结束符要进 loss 且见够多次**。
- **读源码是最快的路**：`modeling_llama.py`、`dpo_loss`、`grpo_trainer.py`、`peft` 的 `Linear.forward`、`LogitsProcessor`；从 `compute_loss` 往下追。库的接口会变，方法不变。

配套代码：第五章那次运行的完整脚本是 [`algorithm-tooling/04_hf_lora_sft.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/algorithm-tooling/04_hf_lora_sft.py)（首次运行下载 Qwen2.5-0.5B 约 1 GB；CPU 20 步约 2–4 分钟，`--quick` 跑 5 步）。正文已给出它的全部关键行，读本文不需要它。

## 八、自测

1. 一个模型的 `config.json` 里 `hidden_size: 4096, intermediate_size: 14336, num_hidden_layers: 32, num_attention_heads: 32, num_key_value_heads: 8, vocab_size: 128256, tie_word_embeddings: false`——参数量大约多少？

   <details markdown="1"><summary>答案</summary>

   就是 Llama-3-8B，8.03B（《[算法工程师的数学（01）：向量、矩阵与形状——一个 token 过一层要算多少](/vectors-matrices-shapes-and-flops.html)》的表）。

   </details>

2. 为什么推理时必须用与训练相同的 chat template？

   <details markdown="1"><summary>答案</summary>

   模型学到的"该在哪开始回答"编码在特殊 token 的排列里，换模板它不知道边界。

   </details>

3. `LoraConfig(r=16, lora_alpha=32)` 里 `lora_alpha` 在做什么？改成 16 有什么效果？

   <details markdown="1"><summary>答案</summary>

   LoRA 输出的缩放 $$\alpha / r$$：32 / 16 = 2 倍；改成 16 就是 1 倍。它不精确等价于"学习率减半"：缩放同时作用在前向输出与反向梯度上，Adam 又会把梯度尺度归一化掉——效果上接近降低 LoRA 分支的有效学习率，但不是数值上的一半。

   </details>

4. 一个 batch 的 labels 里 85% 是 −100，说明什么？真实 SFT 数据会怎样？

   <details markdown="1"><summary>答案</summary>

   回复很短、prompt 与 padding 占大头，有效训练 token 少；真实数据回复长，比例反过来。

   </details>

5. 想知道 `SFTTrainer` 到底怎么给 prompt 部分打 −100，去读哪个文件的哪一部分？

   <details markdown="1"><summary>答案</summary>

   `trl/trainer/sft_trainer.py` 的数据处理 / collator 部分，搜 `completion_only_loss` 或 `-100`。

   </details>

《GPU 直觉与实验管理》是本系列最后一篇：GPU 的两个上限与四块显存（为什么 decode 快不起来、为什么 batch 大才快）、读 profiler、以及让三个月前的实验能复现的最小记录。

[^q0]: 能。六个库各管一段——`transformers` 模型与 tokenizer、`datasets` 数据、`peft` 挂 LoRA、`trl` 的 `SFTTrainer`、`accelerate` 多卡、`tokenizers` 词表——六行组装，0.5 B 上 20 步从 loss 5.3 到 1.7；背后的每件事（chat template、loss mask、packing、只更新 $$A, B$$）都在上一篇的二十行循环里有位置。详见[第三](#三六个库各管什么)至[五章](#五在-05b-模型上跑通)。
[^q1]: 能。从 `Trainer.compute_loss` 往下追——模型结构在 `modeling_llama.py`，LoRA 的前向在 `peft` 的 `Linear.forward`，loss 在 `trl` 各 Trainer 的 `compute_loss` / `dpo_loss`，采样在 `LogitsProcessor`。实测的一个教训：答案学会了但没学会停，是因为结束符没进 loss——这类问题只有读源码才能定位。详见[第六章](#六为什么读源码是最快的路)。
