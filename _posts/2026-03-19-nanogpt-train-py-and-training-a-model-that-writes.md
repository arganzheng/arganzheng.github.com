---
layout: post
series: transformer-and-llm
title: "Transformer 原理与实现（05）：手搓 GPT（下）——nanoGPT train.py 与训一个会续写的模型"
subtitle: "Building GPT by Hand, Part 2: train.py Line by Line, Then Train One on Shakespeare"
tags: [Transformer, LLM, AI, AI-Infra, PyTorch]
catalog: true
updated: 2026-12-30
date: 2026-03-19 12:00:00
---

> **本篇在系列中的位置。** 《Transformer 原理与实现》系列的第五篇。[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)写好了模型，本篇把它训练到会续写。下一篇[《打开训好的 GPT-2》](/inside-a-trained-gpt2-heads-layers-and-ablation.html)打开一个训好的模型，看每一层实际在做什么。完整地图见[总纲](/transformer-and-llm-structure-implementation-and-evolution.html)。

[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)读完了 `model.py`，得到两个结论：一个 GPT 的结构只要四个类、86 行；装入 GPT-2 的权重后，它和 HuggingFace 的输出对得上，说明写对了。

它留下一个问题：**自己新建的模型，参数是随机数，输出是乱码。** 本篇走手搓 GPT 的后一半：用莎士比亚剧本训练它，让它写出像台词的文字。上一篇的 `forward` 在这里每步被调用一次，`configure_optimizers` 在训练开始前调用一次，`generate` 在最后续写时用到。

先跑三条命令看结果，再写一个三十行的最小训练脚本，看清训练的五个步骤。nanoGPT 的 `train.py` 有 336 行，核心也是这五步，其余的代码都是为了解决最小脚本里的某个问题。后面几章按问题逐块读它，读完就改模型的层数再训练两次，看结果怎样变；换到 GPU、多卡才用得上的代码放在最后。

读这一篇需要知道 loss、反向传播和优化器各做什么，[《一个 token 的旅程（上）》](/transformer-token-journey-training.html)讲过。

本篇要回答的核心问题是：

> **从一个 1.1 MB 的文本文件到一个能续写它的模型，中间每一步的代码在哪、为什么那样写？把层数从 4 改到 2 或 8，loss 和速度各会怎样？[^q0]**

## 一、总览：先跑起来，再看每一块加了什么

本文先动手，后读代码。第二章跑通训练和续写；第三章把训练压缩成五步；第四至九章是单机训练要用到的代码，每一章补上最小脚本缺的一样东西；第十章改层数再训练；第十一章集中讲 GPU、多卡和续训才用得上的代码，第一遍可以跳过；第十二章看它离真实的大模型还差什么，后继者 nanochat 又补上了哪些。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先跑通，再写最小训练循环，然后逐块看 train.py 在上面加了什么，接着改层数，最后看 GPU、多卡的代码和差距
flowchart TB
    subgraph RUN["先动手（第二、三章）"]
        direction TB
        C2["<b>先跑通（第二章）</b><br/>• 准备数据、训练、续写<br/>• 三个脚本与它们读写的文件"]
        C3["<b>最小的训练循环（第三章）</b><br/>• 三十行，可以照抄运行<br/>• 取 batch → 前向 → backward → step → zero_grad"]
        C2 -->|"再看训练的核心几步"| C3
    end
    subgraph ONE["单机训练用到的代码（第四至九章）"]
        direction TB
        C4["<b>prepare.py（第四章）</b><br/>• 字符 → 编号 → uint16 数组<br/>• 词表大小由数据决定"]
        C5["<b>get_batch（第五章）</b><br/>• 随机窗口，右移一位<br/>• 随机起点与顺序切段<br/>• 微调时的 padding"]
        C6["<b>配置（第六章）</b><br/>• 33 个全局变量<br/>• configurator.py 的 exec"]
        C7["<b>get_lr 与 estimate_loss（第七章）</b><br/>• warmup + cosine<br/>• 多取几个 batch 求平均"]
        C8["<b>优化器、梯度累积与裁剪（第八章）</b><br/>• 小 batch 凑成大 batch<br/>• 限制一步能走多远"]
        C9["<b>训练循环（第九章）</b><br/>• 各块在循环里的位置<br/>• checkpoint 存哪六样"]
        C4 -->|"数组有了，每步取一小块"| C5
        C5 -->|"段长、段数要能改"| C6
        C6 -->|"学习率不该一直固定"| C7
        C7 -->|"batch 小、梯度大怎么办"| C8
        C8 -->|"各块齐了，串成循环"| C9
    end
    C10["<b>改结构（第十章）</b><br/>• 只改 n_layer：2、4、8 层<br/>• 参数量、loss、耗时"]
    C11["<b>为 GPU、多卡和续训准备的代码（第十一章）</b><br/>• 模型的三种来源、断点续训<br/>• autocast、GradScaler、compile<br/>• pinned memory、DDP"]
    C12["<b>离真实模型还差什么（第十二章）</b><br/>• 九个环节逐项对照<br/>• 后继者 nanochat 改了什么"]
    C3 -->|"缺的东西逐样补上"| C4
    C9 -->|"循环读完了，动手改一个参数"| C10
    C10 -->|"模型再大，笔记本不够用了"| C11
    C11 -->|"放大到真实规模"| C12
    classDef run fill:#fde7c8,stroke:#c98a00,color:#222
    classDef code fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef gpu fill:#f3e5f5,stroke:#7b1fa2,color:#222
    classDef gap fill:#f4f4f4,stroke:#888,color:#222
    class C2,C3,C10 run
    class C4,C5,C6,C7,C8,C9 code
    class C11 gpu
    class C12 gap
```

**说明**：

- **先跑通**：下载代码和数据，训练一个 0.80M 参数的小模型，再让它续写（[第二章](#二先跑通三条命令训出一个会续写的模型)）。
- **最小的训练循环**：同一个模型类、同一份数据，三十行代码训练一个更小的模型（[第三章](#三最小的训练循环)）。
- **`prepare.py`**：把莎士比亚剧本编成 `uint16` 数组，按 9 : 1 切成训练集和验证集（[第四章](#四数据preparepy-把文本变成整数)）。
- **`get_batch`**：每次随机切出 `batch_size` 个窗口，得到输入和右移一位的目标（[第五章](#五get_batch穷人的-dataloader)）。
- **配置**：33 个全局变量给出默认值，配置文件和命令行可以覆盖它们（[第六章](#六配置33-个全局变量与一个-exec)）。
- **`get_lr` 与 `estimate_loss`**：学习率先升后降；评估时在训练集和验证集上各取很多个 batch 求平均（[第七章](#七学习率与评估get_lr-与-estimate_loss)）。
- **优化器、梯度累积与裁剪**：一次更新由几个小 batch 的梯度合成，梯度太大时按比例缩小（[第八章](#八一次更新优化器梯度累积与裁剪)）。
- **训练循环**：前面各块放进一个 `while True`，并把训练状态存成 checkpoint（[第九章](#九训练循环逐行)）。
- **改结构**：其他不动，只把层数改成 2、4、8 各训练一次（[第十章](#十改结构2-层4-层8-层)）。
- **为 GPU、多卡和续训准备的代码**：在 CPU 上从零训练时这些代码不起作用（[第十一章](#十一为-gpu多卡和续训准备的代码)）。
- **离真实模型还差什么**：nanoGPT 各环节都有，差别在规模带来的新问题；作者的后继项目 nanochat 补上了其中一部分（[第十二章](#十二从-nanogpt-到真实模型差什么)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 先跑通 | 准备环境与数据<br/>训练、续写<br/>三个脚本与它们读写的文件 |
| 三 | 最小的训练循环 | 完整代码与输出<br/>循环里的五步<br/>`train.py` 在它上面加了什么 |
| 四 | `prepare.py` | 字符 → 编号 → 字节<br/>词表大小由数据决定 |
| 五 | `get_batch` | 随机窗口，右移一位<br/>`memmap`<br/>随机起点与顺序切段<br/>微调时的 padding |
| 六 | 配置 | 33 个全局变量<br/>覆盖的先后顺序 |
| 七 | 学习率与评估 | `get_lr` 的几个取值<br/>一个 batch 的 loss 有多抖 |
| 八 | 一次更新 | 优化器<br/>梯度累积的手算与验证<br/>梯度裁剪 |
| 九 | 训练循环 | 逐行<br/>checkpoint 的六样内容 |
| 十 | 改结构 | 2、4、8 层对比 |
| 十一 | GPU、多卡和续训 | 模型的三种来源<br/>断点续训能接上什么<br/>低精度、编译、pinned memory、DDP |
| 十二 | 离真实模型还差什么 | 九个环节逐项对照<br/>nanochat 改了什么 |
| 十三、十四 | 小结、自测 | 九道题 |

Table: 本文的章节安排

## 二、先跑通：三条命令训出一个会续写的模型

训练用的是莎士比亚剧本，一个 1.1 MB 的纯文本文件。模型每次读一段文字，预测下一个**字符**；训练好之后，从一个字符开始反复预测，就能写出一段新的文字。

### 1. 准备环境与数据

```bash title='准备环境与数据'
git clone https://github.com/karpathy/nanoGPT && cd nanoGPT
git checkout 93a43d9a
pip install torch numpy requests tiktoken
python data/shakespeare_char/prepare.py    # 生成 train.bin、val.bin、meta.pkl
```

`prepare.py` 第一次运行时下载文本（用到 `requests`），再把每个字符换成一个 0～64 的编号。它打印：

```text title='prepare.py 的输出：65 个字符、100 万个 token'
length of dataset in characters: 1,115,394
all the unique characters:
 !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz
vocab size: 65
train has 1,003,854 tokens
val has 111,540 tokens
```

数据分成两份：**训练集**（train）用来更新参数，**验证集**（val）不参与更新，只用来检查模型在没见过的文字上预测得怎样。

### 2. 训练

#### 2.1 命令怎么写

下面用 nanoGPT README 给没有 GPU 的机器准备的小配置：4 层、4 个头、每个向量 128 个数，一次最多看 64 个字符，每步取 12 段，共 2000 步。

```bash title='训练小模型的命令'
python train.py config/train_shakespeare_char.py --device=cpu --compile=False \
  --eval_iters=200 --log_interval=50 --block_size=64 --batch_size=12 \
  --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
```

**说明**：

- **第一个参数是配置文件**，它先把默认值改成适合这份数据的一套，后面的 `--name=value` 再逐个覆盖（[第六章](#六配置33-个全局变量与一个-exec)）。漏掉它，训练的就不是这份数据，而是脚本默认的另一份数据，`train.bin` 找不到，程序直接报错。
- **命令行没写、由配置文件给出的值**：`gradient_accumulation_steps = 1`、`learning_rate = 1e-3`、`warmup_iters = 100`、`beta2 = 0.99`、`eval_interval = 250`、`out_dir = out-shakespeare-char`。它们各管什么，后面用到时再讲。
- **`--device`**：没有显卡用 `cpu`，Apple 芯片可以改成 `mps`，NVIDIA 显卡改成 `cuda`。
- **`--eval_iters`**：README 用 20，这里取 200，让每次评估的 loss 更稳定。
- 开头会有一条 `GradScaler is enabled, but CUDA is not available` 的警告，不影响训练，原因见[第十一章第 3 节](#3-低精度autocast-与-gradscaler)。

#### 2.2 日志怎么看

```text title='训练日志：每 250 步评估一次（8 核 Xeon，PyTorch 2.10.0 CPU 版）'
step 0: train loss 4.1697, val loss 4.1662
step 250: train loss 2.4388, val loss 2.4442
step 500: train loss 2.3078, val loss 2.3220
step 750: train loss 2.1494, val loss 2.1700
step 1000: train loss 2.0254, val loss 2.0919
step 1250: train loss 1.9426, val loss 2.0193
step 1500: train loss 1.8771, val loss 1.9706
step 1750: train loss 1.8292, val loss 1.9374
step 2000: train loss 1.7959, val loss 1.9189
```

- **loss 是什么**：模型给正确答案的概率取负对数，再对所有位置求平均，越小越好。
- **起点**：step 0 应当接近 $$\ln 65 = 4.17$$。模型还没有训练，在 65 个字符里均匀乱猜，每个字符的概率是 $$1/65$$（[《一个 token 的旅程（上）》的「前向」一章](/transformer-token-journey-training.html#三前向batch--logits)）。
- **终点**：step 2000 的 val loss 是 1.92，换算成困惑度 PPL = $$e^{1.92} \approx 6.8$$。可以理解为模型在每个位置上，从乱猜 65 个字符缩小到在约 7 个字符之间犹豫。
- **先快后慢**：前 250 步 loss 降了 1.72，最后 250 步只降了 0.02。
- **train 与 val 的差距**：前 750 步两者几乎相等，2000 步差 0.12。模型在训练集上预测得更准一些，但 val loss 也还在降，离过拟合还远。

> [!NOTE] 这次训练花了多久
> 整个过程 75 秒。训练每步约 25 ms，2000 步约 50 秒；其余大部分是 9 次评估，每次要做 400 次前向，约 2.7 秒。每步处理 $$12 \times 64 = 768$$ 个 token；`train.py` 的默认配置是复现 GPT-2 small，每步约 49 万个，是它的 640 倍，所以这个实验能在笔记本上跑完。作为参照，nanoGPT 的 [README](https://github.com/karpathy/nanoGPT/tree/93a43d9a) 说这套小配置在 CPU 上约 3 分钟训完，loss 到 1.88（评估用 20 个 batch）。

### 3. 续写

每隔 250 步评估一次，val loss 创新低时，脚本把参数存进 `out-shakespeare-char/ckpt.pt`。这样存下来的文件叫 **checkpoint**。`sample.py` 读回它，从一个换行符开始续写：

```bash title='用 sample.py 续写'
python sample.py --out_dir=out-shakespeare-char --device=cpu --compile=False \
  --num_samples=1 --max_new_tokens=300
```

`sample.py` 默认温度 0.8、top-k 200（这里词表只有 65，相当于不截断）：

```text title='sample.py 的续写：300 个字符'
MENGALLUS:
And witth not shall apoud all thee tare and and sorbe
Hath will his thou coust a moptes, and with
Cill asing both farse down wath near up,
I would and murs's conter that martinges op.

DUKE VER OF ORK:
Ay, soodon une, so in appaiten the
Wat Peor fior nour a son's tall no pornight.

SAUME
```

**说明**：

- **学到了格式**：角色名全大写、后面跟冒号，换行再写台词，每行的长度也像诗行。
- **学到了一部分拼写**：And、shall、thou、with 是对的，apoud、sorbe、appaiten 是照着英文的样子拼出来的，字典里没有。
- **没有学到意思**：没有一句读得通。这个模型一次只看 64 个字符，也只训练了一分钟左右。

### 4. 三个脚本与它们读写的文件

刚才跑了三个脚本：`prepare.py` 运行一次，把文本编码成磁盘上的整数数组；`train.py` 反复从数组里切 batch、更新模型，并定期写出 `ckpt.pt`；`sample.py` 读回 `ckpt.pt` 生成文本。下图是它们和各自读写的文件，括号里是展开它的章：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：nanoGPT 从文本到续写的流水线：三个脚本与它们读写的文件
flowchart TB
    TXT["<b>input.txt</b><br/>莎士比亚剧本，1.1 MB 文本"] --> PREP["<b>prepare.py（第四章）</b><br/>字符 → 整数，65 个字符的词表"]
    PREP --> BIN["<b>train.bin / val.bin、meta.pkl（第四章）</b><br/>• uint16 数组，1.0M / 0.11M 个 token<br/>• 字符表"]
    CFG["<b>配置全局变量（第六章）</b><br/>默认值，再由 configurator.py 覆盖"]
    MODEL["<b>model.py</b><br/>GPTConfig / GPT 的类定义"]
    BIN --> GB["<b>train.py · get_batch（第五章）</b><br/>随机切 batch_size 个长 block_size 的窗口"]
    BIN -- "meta.pkl 里的 vocab_size" --> INIT["<b>train.py · 建模型与优化器（第四、八、十一章）</b><br/>• 从零、续训、GPT-2 权重三种来源<br/>• 优化器、GradScaler、compile、DDP"]
    MODEL --> INIT
    CFG --> INIT
    GB --> LOOP["<b>train.py · 训练循环（第七至九章）</b><br/>lr → 评估 → 梯度累积 × 前向 / 反向 → clip → step"]
    INIT --> LOOP
    LOOP --> CKPT["<b>out_dir/ckpt.pt（第九章）</b><br/>• model、optimizer、model_args、iter_num、best_val_loss、config<br/>• 续训时读回（第十一章）"]
    CKPT --> SAMPLE["<b>sample.py（第二章）</b><br/>加载 ckpt.pt，model.generate() 续写"]
```

**说明**：

- **`prepare.py` 只运行一次**，之后的训练脚本不再读 `input.txt`。
- **`train.py` 从三处取东西**：数据来自两个 `.bin`，模型类来自 `model.py`，词表大小来自 `meta.pkl`；配置决定其余的数。
- **`ckpt.pt` 是训练和续写之间唯一的交接**：`sample.py` 按里面的 `model_args` 重建模型、载入参数，再用 `meta.pkl` 把生成的编号翻回字符。

## 三、最小的训练循环

`train.py` 有 336 行，其中让模型学到东西的只有几行。这一章把它们单独写成一个脚本，用的还是上一章的 `train.bin` 和 nanoGPT 的 `model.py`。

### 1. 完整代码与输出

在 nanoGPT 目录里新建 `min_train.py`（也可以直接下载 [`min_train.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/transformer-and-llm/nanogpt/min_train.py)）。模型缩小到 2 层、2 个头、每个向量 64 个数，每步取 16 段、每段 32 个字符，训练 501 步：

```python title='min_train.py：最小的训练脚本'
import pickle
import numpy as np
import torch
from model import GPTConfig, GPT

torch.manual_seed(1337)
folder = 'data/shakespeare_char/'
data = np.fromfile(folder + 'train.bin', dtype=np.uint16)
data = torch.from_numpy(data.astype(np.int64))         # 1,003,854 个编号
itos = pickle.load(open(folder + 'meta.pkl', 'rb'))['itos']

B, T = 16, 32
model = GPT(GPTConfig(vocab_size=65, block_size=T, n_layer=2, n_head=2, n_embd=64))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

def sample(n):                                         # 从换行符（编号 0）开始续写 n 个字符
    ids = model.generate(torch.zeros((1, 1), dtype=torch.long), n)
    return ''.join(itos[i] for i in ids[0].tolist())

print("训练前：" + sample(100))
for step in range(501):
    # !ref ml-batch +2
    ix = torch.randint(len(data) - T, (B,))
    x = torch.stack([data[i : i+T] for i in ix])
    y = torch.stack([data[i+1 : i+1+T] for i in ix])
    # !ref ml-fwd
    logits, loss = model(x, y)
    # !ref ml-bwd
    loss.backward()
    # !ref ml-step
    optimizer.step()
    # !ref ml-zero
    optimizer.zero_grad()
    if step % 100 == 0:
        print(f"step {step}: loss {loss.item():.4f}")
print("训练后：" + sample(100))
```

```text title='min_train.py 的输出（PyTorch 2.2.2，CPU，约 10 秒）'
number of parameters: 0.10M
训练前：
B,zgv
RZge$VrGpwcZxh.gW&
dMBvHACE&zJi!y!QQ$FFRDuiZgF;XFnRffNk Ulc S&G?Dl zyEY3gahfAgCspcf
Exf
S!VyWL
step 0: loss 4.1594
step 100: loss 2.6241
step 200: loss 2.5387
step 300: loss 2.4033
step 400: loss 2.4235
step 500: loss 2.3995
训练后：
ARES:
Wearslis'I thow was, pritht? Venoy:
Bot; whatha thallt is!
Me the andurt std leantieae re:
Wof
```

**说明**：

- **训练前**写出来的是 65 个字符的随机组合。第一个 loss 4.16 接近 $$\ln 65 = 4.17$$，也就是均匀乱猜。
- **训练后** loss 降到 2.40，$$e^{2.40} \approx 11$$：每个位置大约还在 11 个字符之间犹豫。
- 501 步学到的是最表面的规律：空格隔出长短合适的词、角色名大写后面跟冒号、常见的字母组合。单词大多还拼不对。
- 在别的机器或别的 PyTorch 版本上，小数会略有不同，走势相同。

### 2. 循环里的五步

`for` 循环里的每一步做五件事，任何神经网络的训练都是这五步：

1. **[取 batch](#ml-batch)**：从 100 万个编号里随机挑 16 个起点，每个起点切 32 个编号当输入 `x`，右移一位再切 32 个当答案 `y`。两个张量的形状都是 `[16, 32]`。
2. **[前向](#ml-fwd)**：模型给每个位置算出 65 个字符的分数（`logits`，形状 `[16, 32, 65]`），与 `y` 对比，得到 $$16 \times 32 = 512$$ 个位置的平均 loss，一个数。
3. **[反向](#ml-bwd)**：`loss.backward()` 算出 loss 对每个参数的梯度，写进参数的 `.grad`。参数本身还没有变。
4. **[更新](#ml-step)**：`optimizer.step()` 按 `.grad` 改动每个参数，让 loss 往小的方向走。
5. **[清零](#ml-zero)**：`backward` 是往 `.grad` 里**加**，不是覆盖，所以用完要清掉，否则下一步的梯度会混进这一步的。

一个参数在第 3～5 步里具体怎样变，[《一个 token 的旅程（上）》的「更新」一章](/transformer-token-journey-training.html#六更新grad--新的参数)用真实数值走过一遍。

### 3. train.py 在它上面加了什么

这个脚本能训练，但换成大一点的数据和模型就不够用了。`train.py` 保留了同样的五步（图里蓝色），在周围加了几样东西（橙色）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：train.py 的一次迭代：蓝色是最小循环的五步，橙色是加进去的
flowchart TB
    LR["按步数设学习率（第七章）"] --> EV["到了评估点：评估 loss，存 checkpoint（第七、九章）"]
    EV --> FW
    subgraph ACC["重复 gradient_accumulation_steps 次（第八章）"]
        direction TB
        FW["前向，算 loss"] --> DIV["loss 除以累积次数"]
        DIV --> GB["取下一个 batch"]
        GB --> BW["backward，梯度加进 .grad"]
    end
    BW --> CL["梯度太大就按比例缩小（第八章）"]
    CL --> ST["optimizer.step"]
    ST --> ZG["zero_grad"]
    ZG --> LG["打印 loss 和耗时（第九章）"]
    LG -. "iter_num 加 1" .-> LR
    classDef base fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef add fill:#fff3e0,stroke:#e65100,color:#222
    class FW,GB,BW,ST,ZG base
    class LR,EV,DIV,CL,LG add
```

每一样都对应最小脚本的一个问题：

| 最小脚本的写法 | 换大之后的问题 | `train.py` 的做法 | 行号 | 章节 |
|---|---|---|---|---|
| 整份数据读进内存 | 复现 GPT-2 的数据有 17 GB，内存放不下 | `get_batch` 用 `memmap` 按需读文件 | 114–131 | [第五章](#五get_batch穷人的-dataloader) |
| 层数、步数写死在代码里 | 换一组就要改代码 | 顶层 33 个变量，命令行可以覆盖 | 32–78 | [第六章](#六配置33-个全局变量与一个-exec) |
| 学习率固定 | 开头太大不稳，末尾太大降不下去 | `get_lr` 先升后降 | 230–242 | [第七章](#七学习率与评估get_lr-与-estimate_loss) |
| 打印一个 batch 的 loss | 数字抖动，也看不出有没有过拟合 | `estimate_loss` 在训练集和验证集上各取多个 batch 求平均 | 214–228 | [第七章](#七学习率与评估get_lr-与-estimate_loss) |
| 每个 batch 更新一次 | 显存放不下想要的大 batch | 累积几个小 batch 的梯度再更新 | 292–305 | [第八章](#八一次更新优化器梯度累积与裁剪) |
| 梯度多大就用多大 | 偶尔一个很大的梯度会把参数带偏 | 更新前裁剪梯度 | 307–309 | [第八章](#八一次更新优化器梯度累积与裁剪) |
| 程序结束，参数就没了 | 不能续写，断了要从头来 | 定期存 `ckpt.pt`，可以从它续训 | 262–286 | [第九章](#九训练循环逐行) |
| 一个设备，默认精度 | 大模型要训练很久 | 低精度、编译、多卡 | 81–112、195–212 | [第十一章](#十一为-gpu多卡和续训准备的代码) |

Table: 最小脚本的写法、遇到的问题与 train.py 的做法

## 四、数据：`prepare.py` 把文本变成整数

最小脚本开头直接读了 `train.bin`。这个文件由 `prepare.py` 生成，它只需要运行一次。

### 1. 字符 → 编号 → 字节

模型读的是 token 的编号（[《Transformer 长什么样》的「token embedding」一章](/transformer-architecture-from-a-sentence-to-the-next-token.html#二token-embedding把编号变成向量)）。莎士比亚这个例子用**字符级**分词：每个不同的字符就是一个 token，词表只有 65 个（大小写字母各 26 个、10 个标点、数字 3、空格、换行）：

```python title='prepare.py 节选：字符级分词与 train.bin / val.bin'
# data/shakespeare_char/prepare.py（节选：略去下载、打印与 encode / decode 两个函数的包装）
with open(input_file_path, 'r') as f:
    data = f.read()                                      # 1,115,394 个字符

chars = sorted(list(set(data)))                          # 65 个不同字符
vocab_size = len(chars)

stoi = { ch:i for i,ch in enumerate(chars) }             # 字符 → 编号
itos = { i:ch for i,ch in enumerate(chars) }             # 编号 → 字符

n = len(data)
train_data = data[:int(n*0.9)]                           # 前 90% 训练
val_data = data[int(n*0.9):]                             # 后 10% 验证

train_ids = np.array([stoi[c] for c in train_data], dtype=np.uint16)
val_ids = np.array([stoi[c] for c in val_data], dtype=np.uint16)
train_ids.tofile(os.path.join(os.path.dirname(__file__), 'train.bin'))
val_ids.tofile(os.path.join(os.path.dirname(__file__), 'val.bin'))

meta = {
    'vocab_size': vocab_size,
    'itos': itos,
    'stoi': stoi,
}
with open(os.path.join(os.path.dirname(__file__), 'meta.pkl'), 'wb') as f:
    pickle.dump(meta, f)
```

`chars` 是排好序的 65 个字符，编号就是它在这个列表里的下标：换行是 0、空格是 1、`C` 是 15、`F` 是 18、`i` 是 47、`r` 是 56、`s` 是 57、`t` 是 58。文本开头是 `First Citizen`，前 10 个字符这样存进文件：

![文本开头 10 个字符 First Citi 怎样存进 train.bin：每个字符查 stoi 表得到编号，每个编号写成两个字节；橙色的 C 编号是 15，在文件里是 0f 00](/img/in-post/nanogpt-train-py-and-training-a-model-that-writes-text-to-bin.svg)

**说明**：

1. **`uint16`**：两个字节能表示 0～65535，词表小于 65536 就够用。文件是文本的两倍大；用 PyTorch 默认的 `int64` 存，会是 8 倍。
2. **训练 / 验证按 9 : 1 切开**：验证集要是模型没见过的数据，才能看出模型是学会了规律还是只背下了训练集（[《LLM 时代的经典机器学习（01）：什么是学习》](/what-is-learning-splits-generalization-and-bias-variance.html)）。
3. **`meta.pkl` 存字符表**：训练脚本从它读词表大小，采样脚本用它把编号翻回字符。

真实的大模型不按字符切，用 BPE（把常见的字符组合并成一个 token），词表几万到十几万，但「文本 → 整数数组 → 切窗口」这条流水线一样。nanoGPT 复现 GPT-2 时用 OpenWebText（GPT-2 训练数据的开源仿制版），词表从 65 换成 50257，训练集文件从 2 MB 变成 17 GB。

### 2. 词表大小由数据决定

最小脚本把 `vocab_size=65` 写死了。`train.py` 的配置里没有这一项，它从数据目录的 `meta.pkl` 里读：

```python title='从 meta.pkl 读词表大小，从零建模型'
# attempt to derive vocab_size from the dataset

# !ref mi-meta +6
meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

# model init
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=None, dropout=dropout) # start with model_args from command line
if init_from == 'scratch':
    # init a new model from scratch
    print("Initializing a new model from scratch")
    # determine the vocab size we'll use for from-scratch training
    if meta_vocab_size is None:
        print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
    # !ref mi-scratch +2
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
```

**说明**：

- [读到 `meta.pkl`](#mi-meta) 就用里面的 65；embedding 表 `wte` 和 `lm_head` 的行数随之确定。
- 没有 `meta.pkl` 就用 50304。OpenWebText 用 GPT-2 的分词器，数据目录里没有这个文件；50304 是 50257 向上取到 64 的倍数（[《手搓 GPT（上）》的「GPTConfig」一章](/nanogpt-model-py-line-by-line.html#三gptconfig七个超参数)）。
- [`GPT(gptconf)`](#mi-scratch) 建出一个参数全是随机数的模型。`init_from` 还有另外两个取值，见[第十一章第 1 节](#1-模型的三种来源scratchresumegpt2)。

## 五、`get_batch`：穷人的 DataLoader

最小脚本取 batch 用了三行。`get_batch` 是同样的三行，另外解决两件事：数据太大时不全部读进内存，以及同一个函数既能取训练集也能取验证集。

```python title='get_batch：memmap 上随机切窗口'
# poor man's data loader
data_dir = os.path.join('data', dataset)
def get_batch(split):
    # We recreate np.memmap every batch to avoid a memory leak, as per
    # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
    # !ref gb-memmap +3
    if split == 'train':
        data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    else:
        data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    # !ref gb-window +2
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    # !ref gb-pin +4
    if device_type == 'cuda':
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y
```

PyTorch 自带的做法是 `Dataset` + `DataLoader` 两个类（[《算法工程师的工具箱（03）：PyTorch 使用层》](/pytorch-in-use-five-objects-and-a-training-loop.html)）；作者用一个函数代替，注释里自称「穷人的 DataLoader」。

### 1. 随机窗口，右移一位

[中间三行](#gb-window)随机挑 `batch_size` 个起点，每个起点切 `block_size` 个 token 当 `x`，右移一位再切当 `y`。拿上一章那 10 个编号、`block_size = 4` 走一遍，若随机到起点 `i = 2`：

| 窗口里的位置 | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| `x = data[2:6]` | 56（r） | 57（s） | 58（t） | 1（空格） |
| `y = data[3:7]` | 57（s） | 58（t） | 1（空格） | 15（C） |

Table: 起点 i = 2、block_size = 4 时切出的 x 与 y

每一列是一道题：读到 `r` 要预测 `s`，读到 `rs` 要预测 `t`，读到 `rst` 要预测空格，读到 `rst` 加空格要预测 `C`。一个窗口里 4 个位置各有一个答案（[《一个 token 的旅程（上）》的「Teacher forcing」一章](/transformer-token-journey-training.html#四teacher-forcinglogits--t-个-loss)）。

{% include anim.html name="nanogpt-train-py-and-training-a-model-that-writes-get-batch-steps" title="get_batch 随机切窗口、右移一位造 y、stack 成 [B, T] 的逐步演示（缩小为 10 个 token、block_size = 4、batch_size = 2）" %}

**说明**：

- 起点的上限是 `len(data) - block_size`，因为 `y` 要往后多取一位。
- `torch.stack` 把 `batch_size` 个一维张量叠成 `[B, T]`，叠出来的是**连续**张量，所以[《手搓 GPT（上）》的「forward」一章](/nanogpt-model-py-line-by-line.html#八forward训练分支与推理分支)里的 `targets.view(-1)` 才不报错。

### 2. memmap：文件不用全部读进内存

最小脚本用 `np.fromfile` 把 2 MB 的 `train.bin` 整个读进来。OpenWebText 的 `train.bin` 有 17 GB，很多机器的内存放不下。[`np.memmap`](#gb-memmap) 把文件当成一个数组来用：`data[i:i+64]` 只让操作系统从磁盘读进这 64 个数所在的那一小块（一页，通常 4 KB 或 16 KB），其余部分留在磁盘上：

![memmap 的数据结构。磁盘上的 train.bin 按 4 KB 分页，一页 2048 个 token；映射出来的数组 data 与它一一对应，但只有读到的第 p 页在内存里。从这一页里切出 data[i : i+64]，是 uint16，仍指向这一页；astype(np.int64) 把它复制成普通数组 x，和文件再没有关系](/img/in-post/nanogpt-train-py-and-training-a-model-that-writes-memmap.svg)

- **数组有 90 亿个元素，内存里只有用到的几页。** 内存紧张时，操作系统可以把暂时不用的页丢掉，下次读到再从磁盘取。
- **`astype(np.int64)` 复制出一份普通数组**：文件里是 `uint16`，模型的 embedding 要 `int64` 的编号。复制之后，`x`、`y` 就和文件无关了。
- **每次调用都重新 memmap 一次**，是为了绕开一个已知的内存泄漏。

最后的 [`if device_type == 'cuda'`](#gb-pin) 把 `x`、`y` 搬到训练用的设备上；CUDA 分支多了一步 `pin_memory`，见[第十一章第 5 节](#5-pinned-memory-与预取)。

> [!NOTE] Java 经验参照：memmap 与 MappedByteBuffer
> `np.memmap` 相当于 `FileChannel.map()` 得到的 `MappedByteBuffer`：文件内容按需由操作系统换页进来，不占 Java 堆（这里是不占 Python 进程自己分配的内存）。两点不同：单个 `MappedByteBuffer` 最多映射 2 GB，17 GB 的文件要自己分段，`np.memmap` 一个数组就能盖住；切片后的 `.astype(np.int64)` 会把这一小段**复制**成普通数组，所以 `x`、`y` 不再依赖映射，下一次调用重新映射也不影响它们。

### 3. 从哪里切：随机起点与顺序切段

`get_batch` 每次随机挑起点，这是两种常见取法里的一种。下图用同一份 25 个 token 的语料，$$B = 2$$、$$T = 4$$（$$B$$ 就是 `batch_size`，$$T$$ 就是 `block_size`），两种方式各走 3 步，每个条是一段送进模型的 4 个输入位置：

![取 batch 的两种方式（B = 2、T = 4，语料 25 个 token，各走 3 步）：随机起点每步独立抽 2 个起点，各步的段互相重叠，也有位置一直没取到；顺序切段每步接着上一步往后取 8 个，每个位置恰好当一次输入，3 步走完一遍语料](/img/in-post/nanogpt-train-py-and-training-a-model-that-writes-batch-sampling-two-ways.svg)

#### 3.1 随机起点

每步独立抽 $$B$$ 个起点，从每个起点往后取一段。

- 任何一个位置都可以当起点。图里语料有 25 个 token，起点可以是 0～20，共 21 个。
- 每次抽取互相独立，所以同一步的两段、不同步的段都可能重叠，也可能有位置很久取不到。图里 3 步之后，位置 5、6、12、14、15 已经取到 2 次，位置 0～2、18、23 还没当过输入。
- 没有「走完一遍语料」这回事，训练多久按步数算，由 `max_iters` 决定。
- 不用记任何状态，三行代码。

#### 3.2 顺序切段

把语料从头到尾切成互不重叠的段，每步取接下来的 $$B$$ 段，取到末尾回到开头。Karpathy 另一个复现 GPT-2 的项目 build-nanogpt 用的是这种取法（`DataLoaderLite`），最小的写法是：

```python title="顺序切段的最小写法"
buf = data[pos : pos + B * T + 1]
x = buf[:-1].view(B, T)
y = buf[1:].view(B, T)
pos += B * T
if pos + B * T + 1 > len(data):
    pos = 0
```

- 每步读 $$B \times T + 1$$ 个连续 token，前 $$B \times T$$ 个切成 $$B$$ 行当输入，整体右移一位再切成 $$B$$ 行当目标。每行最后一个位置的答案是下一段的第一个 token。
- 每个 token 恰好当一次输入，走完一遍叫一个 **epoch**。图里 3 步走完一遍。
- 段的边界是固定的。图里位置 8 每一遍都是一段的第一个 token，位置 11 的前文每一遍都只有 8、9、10 三个。随机起点下，同一个 token 每次落在段里的不同位置，前文有长有短。
- 同一步的 $$B$$ 段在语料里相邻，往往来自同一篇文档，内容相近。所以更常见的做法是先切好段，再把段的顺序打乱后组 batch。Hugging Face 的 `run_clm.py` 就是这样：`group_texts` 切段，DataLoader 每个 epoch 打乱一次。

> [!NOTE] 同一个 batch 里的段互相看不见
> 一个 batch 里的段相邻还是不相邻，对模型的计算没有区别。$$B$$ 段各算各的：attention 只在同一段的 $$T$$ 个位置之间进行，第 0 段的任何位置都看不到第 1 段。把两段取成相邻的，第 1 段也不会把第 0 段当成前文。

#### 3.3 怎么选

| 对比项 | 随机起点 | 顺序切段 |
|---|---|---|
| 起点怎么定 | 每步随机抽 $$B$$ 个 | 接着上一步结束的位置，每段往后挪 $$T$$ |
| 段与段是否重叠 | 可能重叠 | 不重叠 |
| 能切出多少种不同的段（语料 $$N$$ 个 token） | 约 $$N$$ 种，每个位置都能当起点 | 约 $$N / T$$ 种 |
| 走完一遍语料 | 没有这个概念，按步数算 | 约 $$N / (B \times T)$$ 步一遍 |
| 同一个 token 的前文长度 | 每次取到时不同 | 每一遍都相同 |
| 同一步里的 $$B$$ 段 | 来自语料各处 | 相邻；切好后打乱则来自各处 |
| 要记的状态 | 无 | 当前位置 `pos` |
| 例子 | nanoGPT | build-nanogpt、Hugging Face `run_clm.py` |

Table: 取 batch 的两种方式对比

语料小、要反复训练很多遍时，随机起点写起来最省事，每次切出的段也不一样。第二章的训练就是这样：2000 步共取 $$2000 \times 768 \approx 154$$ 万个 token，相当于训练集的 1.5 倍。语料大到只过一遍左右时，顺序切段能保证每个 token 都用到一次、不重复。

### 4. 微调时的 padding

`get_batch` 切出的每段都一样长，从零训练（预训练）用不到这一节。**微调**（在训练好的模型上，用自己的少量数据继续训练）时，数据常常是一条一条的问答，长短不一；而一个 batch 是一个矩形的张量，每一行必须一样长，所以要把短的样本补到和这个 batch 里最长的一样长，补上去的部分叫 **padding**。

#### 4.1 补什么

下面两条样本，一条是 6 个 token `[5, 3, 8, 10, 14, 12]`，一条是 4 个 token `[7, 2, 9, 15]`，输入和目标仍然错开一位。短的那条少 2 个位置：

![padding 后哪些位置算 loss：样本 0 的 5 个位置都算；样本 1 只有 3 个输入，补 2 个 pad，目标补 −100，这两个位置不算；loss 是 8 个位置的平均](/img/in-post/transformer-04-padding-loss.svg)

- **输入补 pad**：一个专门的 token 编号。GPT-2 的词表里没有 pad token，常见做法是拿结束符当 pad 用。
- **目标补 −100**：它是 `F.cross_entropy` 的 `ignore_index` 参数的默认值，表示这个位置没有答案。
- **补在右边**：causal mask 让每个位置只读自己和左边的 token，样本 1 的位置 0～2 读不到右边的 pad，它们的输出和不补时一样。

#### 4.2 loss 怎么算

```python title='补过 padding 的 batch 怎么算 loss'
x = torch.tensor([[5, 3, 8, 10, 14],
                  [7, 2, 9,  0,  0]])        # 样本 1 只有 3 个输入，补 2 个 pad（这里用编号 0）
y = torch.tensor([[3, 8, 10, 14, 12],
                  [2, 9, 15, -100, -100]])   # 补出来的位置没有答案，目标写成 -100
# logits 是模型对 x 的前向输出，形状 [2, 5, V]
loss = F.cross_entropy(logits.view(-1, V), y.view(-1), ignore_index=-100)
```

**说明**：

- 目标等于 `ignore_index` 的位置不算 loss，取平均时也不进分母：这个 batch 的 loss 是 8 个位置的平均，不是 10 个。
- nanoGPT 的 `model.py` 传的是 `ignore_index=-1`，用它做微调时，目标里要补 −1。
- pad 的位置照样参与前向，算出的 logits 不用。一个 batch 里样本长短差得越多，白算的位置越多，所以微调时常把长度相近的样本放进同一个 batch。

## 六、配置：33 个全局变量与一个 `exec`

最小脚本的 `B, T = 16, 32` 和层数写死在代码里，换一组就要改代码。`train.py` 把这类数字全部放在文件开头，每个是一个全局变量：

```python title='train.py 的配置段：33 个全局变量（贴出 29 个）'
# -----------------------------------------------------------------------------
# default config values designed to train a gpt2 (124M) on OpenWebText
# I/O
out_dir = 'out'
eval_interval = 2000
log_interval = 1
eval_iters = 200
eval_only = False # if True, script exits right after the first eval
always_save_checkpoint = True # if True, always save a checkpoint after each eval

# !ref cfg-init
init_from = 'scratch' # 'scratch' or 'resume' or 'gpt2*'
# data
dataset = 'openwebtext'
# !ref cfg-accum
gradient_accumulation_steps = 5 * 8 # used to simulate larger batch sizes
batch_size = 12 # if gradient_accumulation_steps > 1, this is the micro-batch size
block_size = 1024
# model
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0 # for pretraining 0 is good, for finetuning try 0.1+
bias = False # do we use bias inside LayerNorm and Linear layers?
# adamw optimizer

# !ref cfg-opt +5
learning_rate = 6e-4 # max learning rate
max_iters = 600000 # total number of training iterations
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0 # clip gradients at this value, or disable if == 0.0
# learning rate decay settings
decay_lr = True # whether to decay the learning rate
warmup_iters = 2000 # how many steps to warm up for
lr_decay_iters = 600000 # should be ~= max_iters per Chinchilla
min_lr = 6e-5 # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
# system
device = 'cuda' # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks

# !ref cfg-dtype
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
compile = True # use PyTorch 2.0 to compile the model to be faster
# -----------------------------------------------------------------------------

# !ref cfg-exec +2
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read()) # overrides from command line or config file
config = {k: globals()[k] for k in config_keys} # will be useful for logging
```

（为省篇幅删去了 wandb 的三个变量和 DDP 的 `backend = 'nccl'` 一个变量，源码里共 33 个。）

### 1. 默认值：复现 GPT-2 small

默认值是复现 GPT-2 small 的配方，数据是 OpenWebText。与第二章的小模型对照：

| 变量 | 管什么 | 默认值（GPT-2 small） | 第二章的取值 | 哪章用到 |
|---|---|---:|---:|---|
| `n_layer` / `n_head` / `n_embd` | 层数、头数、向量长度 | 12 / 12 / 768 | 4 / 4 / 128 | [第四章](#2-词表大小由数据决定) |
| `block_size` | 一段多少个 token | 1024 | 64 | [第五章](#1-随机窗口右移一位) |
| `batch_size` | 一个 batch 多少段 | 12 | 12 | [第五章](#1-随机窗口右移一位) |
| [`gradient_accumulation_steps`](#cfg-accum) | 几个 batch 更新一次 | 40 | 1 | [第八章](#2-梯度累积小-batch-凑成大-batch) |
| `learning_rate` | 学习率的峰值 | 6e-4 | 1e-3 | [第七章](#1-get_lr学习率先升后降) |
| `warmup_iters` / `lr_decay_iters` | 升到峰值、降到最低各在第几步 | 2000 / 600000 | 100 / 2000 | [第七章](#1-get_lr学习率先升后降) |
| `max_iters` | 训练多少步 | 600000 | 2000 | [第九章](#九训练循环逐行) |
| `eval_interval` / `eval_iters` | 多久评估一次、每次取几个 batch | 2000 / 200 | 250 / 200 | [第七章](#2-estimate_loss多取几个-batch-求平均) |

Table: 主要配置变量：默认值与第二章小模型的取值

**说明**：

- 默认配置每次更新用 $$40 \times 12 \times 1024 = 491{,}520$$ 个 token，约 49 万。
- [优化器的几个数](#cfg-opt)里，$$\beta_1 = 0.9$$、$$\beta_2 = 0.95$$、weight decay 0.1、梯度裁剪 1.0 与 GPT-3 论文一致。Adam 默认的 $$\beta_2$$ 是 0.999，为什么改小见[《深度学习基础（06）：优化器》](/optimizers-from-sgd-to-adamw.html)。
- `dropout` 是训练时随机把一部分数置 0 的比例，用来减轻过拟合；默认 0，也就是不用。
- [`dtype`](#cfg-dtype) 和 `compile` 主要为 GPU 准备，见[第十一章](#十一为-gpu多卡和续训准备的代码)。

### 2. 怎样覆盖默认值

记住一条：**开头这些小写的全局变量，都可以在命令行上用 `--name=value` 改**。[最后三行](#cfg-exec)运行 `configurator.py`，它按顺序处理命令行的每个参数：

1. 不带 `=` 的参数当作配置文件，整个文件执行一遍。`config/train_shakespeare_char.py` 里就是一行行的 `变量 = 值`。
2. 带 `=` 的参数拆成名字和值，名字必须已经存在、类型必须一致，然后写进全局变量。

后写的盖住先写的。以第二章的命令为例，看三个变量各经过了什么：

| 变量 | ① 默认值 | ② 配置文件 | ③ 命令行 | 最后生效 |
|---|---:|---:|---:|---:|
| `block_size` | 1024 | 256 | 64 | 64 |
| `learning_rate` | 6e-4 | 1e-3 | 没写 | 1e-3 |
| `weight_decay` | 1e-1 | 没写 | 没写 | 1e-1 |

Table: 三个配置变量依次被覆盖的过程

`config_keys` 收集所有基础类型的变量名，`config` 是它们的最终取值，之后随 checkpoint 一起存盘，留作记录。

> [!NOTE] 用 exec 做配置的好处和代价
> `exec` 把一段文本当作 Python 代码在当前文件里执行（[《Python 在 AI-Infra（01）：代码如何被执行》](/python-execution-model-code-objects-functions-and-frames.html)讲 `exec` 与作用域）。好处是每个配置就是一个普通变量名，代码里不用写 `config.xxx`；代价是没有类型声明，编辑器查不到变量被谁改过，执行任意文件也不安全。作者在注释里自称这是「糟糕的主意」。更常规的写法是 `dataclass`（[《算法工程师的工具箱（01）：Python 使用层》](/python-in-use-for-algorithm-engineers.html)）。

## 七、学习率与评估：`get_lr` 与 `estimate_loss`

最小脚本的学习率一直是 1e-3，打印的 loss 只来自一个 batch。这两处各由一个小函数改进。代码里的 `with ctx:` 是低精度计算的开关，在 CPU 上什么都不做，可以当它不存在，[第十一章第 3 节](#3-低精度autocast-与-gradscaler)再讲：

```python title='estimate_loss 与 get_lr'
# helps estimate an arbitrarily accurate loss over either split using many batches
@torch.no_grad()
# !ref el-fn +12
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# learning rate decay scheduler (cosine with warmup)

# !ref lr-fn +11
def get_lr(it):
    # 1) linear warmup for warmup_iters steps
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # 2) if it > lr_decay_iters, return min learning rate
    if it > lr_decay_iters:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
    return min_lr + coeff * (learning_rate - min_lr)
```

### 1. get_lr：学习率先升后降

学习率决定每次更新改动参数的幅度。训练刚开始时参数是随机的，梯度方向变化很快，步子太大容易越走越偏；训练快结束时要做细微调整，步子太大会在低点附近来回跳。所以 [`get_lr`](#lr-fn) 分三段：

1. **warmup（预热）**：前 `warmup_iters` 步从接近 0 线性升到 `learning_rate`。
2. **cosine 衰减**：之后沿余弦曲线平滑地降到 `min_lr`。
3. **超过 `lr_decay_iters`**：保持 `min_lr`。

![第二章的训练用的学习率曲线：前 100 步从接近 0 升到峰值 1e-3，之后按 cosine 下降，第 1050 步是 5.5e-4，第 2000 步降到 1e-4](/img/in-post/nanogpt-train-py-and-training-a-model-that-writes-lr-schedule.svg)

cosine 段先算走了几成，`decay_ratio` 从 0 到 1；再算系数 `coeff = 0.5 × (1 + cos(π × decay_ratio))`，它从 1 平滑地降到 0。第 1050 步正好走了一半：$$(1050 - 100) / (2000 - 100) = 0.5$$，系数是 0.5，学习率是 $$10^{-4} + 0.5 \times (10^{-3} - 10^{-4}) = 5.5 \times 10^{-4}$$。

代入复现 GPT-2 的默认配置（`learning_rate = 6e-4`、`warmup_iters = 2000`、`lr_decay_iters = 600000`、`min_lr = 6e-5`）：

| `it` | 所在阶段 | 学习率 |
|---:|---|---:|
| 0 | warmup：$$6 \times 10^{-4} \times 1 / 2001$$ | $$3.0 \times 10^{-7}$$ |
| 999 | warmup：$$6 \times 10^{-4} \times 1000 / 2001$$ | $$3.0 \times 10^{-4}$$ |
| 2000 | cosine 起点，`decay_ratio = 0`，`coeff = 1` | $$6.0 \times 10^{-4}$$ |
| 301000 | 走到一半，`decay_ratio = 0.5`，`coeff = 0.5` | $$3.3 \times 10^{-4}$$ |
| 600000 | 终点，`coeff = 0` | $$6.0 \times 10^{-5}$$ |

Table: get_lr 在默认配置下的几个取值

**说明**：

- 它是一个纯函数：给出步数就能算出学习率，不用记任何状态。每步算一个数，写进优化器（第九章）。PyTorch 自带的 `LRScheduler` 效果一样，要多维护一个对象。
- `warmup_iters` 要小于 `lr_decay_iters`：两者相等时 `decay_ratio` 的分母是 0，走到那一步会抛 `ZeroDivisionError`。

### 2. estimate_loss：多取几个 batch 求平均

一个 batch 只有几百个字符，碰上好猜的段 loss 就低，碰上难猜的就高。拿[第三章](#三最小的训练循环)训练好的小模型，参数不动，量两种 loss：一种每次只取 1 个 batch，取 10 次；另一种每次取 200 个 batch 求平均，训练集、验证集各重复 3 次。

![单个 batch 与 200 个 batch 平均的抖动：参数不动，单个 batch 的 loss 在 2.27 到 2.42 之间跳；200 个平均，训练集三次是 2.334、2.324、2.329，验证集三次是 2.335、2.338、2.328](/img/in-post/transformer-04-eval-noise.svg)

单个 batch 的 loss 在 2.27～2.42 之间跳，这种抖动会盖过模型每 100 步的进步；200 个取平均，三次相差不超过 0.01。[`estimate_loss`](#el-fn) 做的就是这件事，在训练集和验证集上各取 `eval_iters` 个 batch 求平均。

**说明**：

- **train loss 与 val loss 的差**是过拟合的信号：train 继续降而 val 不再降，说明模型开始背训练集（[《LLM 时代的经典机器学习（01）：什么是学习》](/what-is-learning-splits-generalization-and-bias-variance.html)）。上面的小模型两边几乎相等，还没有过拟合。
- `model.eval()` / `model.train()` 关掉再打开 dropout，评估时不随机丢弃（[《一个 token 的旅程（下）》的「训练与推理对照」一章](/transformer-token-journey-inference.html#八训练与推理对照同一张结构图的三种走法)）。
- `@torch.no_grad()` 告诉 PyTorch 不用为反向传播保存中间结果，省内存。
- 评估也要花时间：第二章每次评估要做 $$2 \times 200 = 400$$ 次前向，所以每 250 步才做一次。

## 八、一次更新：优化器、梯度累积与裁剪

最小脚本每算完一个 batch 就更新一次。这一章在 `backward` 和 `step` 之间加两样东西：把几个 batch 的梯度合起来再更新，以及限制梯度的大小。先看更新由谁来做。

### 1. 优化器

```python title='创建优化器'
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
```

用的还是 AdamW，与最小脚本相同。`configure_optimizers` 是 `model.py` 里的方法，它把参数分成两组：矩阵和 embedding 表做 weight decay（每步往 0 缩一点，防止数值过大），LayerNorm 的参数和偏置不做（[《手搓 GPT（上）》的「configure_optimizers 与 estimate_mfu」一章](/nanogpt-model-py-line-by-line.html#十一configure_optimizers-与-estimate_mfu)）。

### 2. 梯度累积：小 batch 凑成大 batch

batch 越大，梯度的随机波动越小，但占的显存也越多。复现 GPT-2 small 每次更新要用 49 万个 token，一张卡放不下。办法是分成 $$k$$ 个小 batch（叫 **micro-batch**），每个都前向、反向，但先不更新。`backward` 本来就是把梯度加进 `.grad`，不清零就会自己累加；$$k$$ 个都算完再更新一次。

这里 $$k$$ 就是配置里的 `gradient_accumulation_steps`。下图取 $$k = 2$$，模型只有两个参数张量 p1、p2，上半部分是累积，下半部分是下一节的裁剪：

![两个 micro-batch 累积成一次更新：micro-batch 0 的梯度 p1 (4, 0)、p2 (0, 6) 除以 2 后写进 .grad，micro-batch 1 的梯度 (2, 0)、(0, 2) 除以 2 后加进去，得到 (3, 0)、(0, 4)；总范数 5 大于 1，全部乘 1/5 得到 (0.6, 0)、(0, 0.8)](/img/in-post/nanogpt-train-py-and-training-a-model-that-writes-accum-clip-values.svg)

**为什么 loss 要除以 $$k$$。** 一个大 batch 的 loss 是所有位置的平均，梯度也是平均。上图里 p1 的两份梯度是 (4, 0) 和 (2, 0)，平均是 (3, 0)。每份先除以 2 再相加，结果就是 (3, 0)；不除，得到的是总和 (6, 0)，大了一倍。代码把除法写在 loss 上，loss 除以 $$k$$，它的梯度也就除以 $$k$$。

用第三章训练好的小模型检查一次。取 16 段，一种算法是一次算完，另一种是分成 4 个 micro-batch、每个 4 段：

| 算法 | 全部梯度的总范数 |
|---|---:|
| 16 段一次算完 | 1.337 |
| 4 个 micro-batch，loss 除以 4 | 1.337 |
| 4 个 micro-batch，loss 不除 | 5.348 |

Table: 梯度累积与大 batch 的梯度对比

前两行的梯度逐个元素相比，最大相差 $$6 \times 10^{-8}$$，是浮点舍入。

**忘了除会怎样**，取决于优化器：

- **SGD**：改动量等于学习率乘梯度，梯度大 $$k$$ 倍，相当于学习率大 $$k$$ 倍。
- **AdamW**：改动量是梯度的平均除以梯度大小的估计，分子分母同时大 $$k$$ 倍，会抵消，改动量几乎不变。受影响的是下一步的裁剪：范数大了 $$k$$ 倍，阈值仍是 1，本来不该裁的也被裁了。

### 3. 梯度裁剪：限制一次更新的大小

偶尔有一个 batch 很反常，梯度比平时大很多倍，照着它更新，参数会被带到很差的地方，loss 突然跳高。裁剪给梯度的大小设一个上限 `grad_clip`：

```python title='梯度裁剪：unscale_ 只在 fp16 下起作用'
if grad_clip != 0.0:
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
```

大小用**总范数**衡量：把所有参数的梯度看成一个长向量，各数平方相加再开方。上图累加之后，p1 是 (3, 0)、p2 是 (0, 4)，总范数是 $$\sqrt{3^2 + 4^2} = 5$$，超过上限 1，于是所有梯度乘 $$1/5$$，变成 (0.6, 0) 和 (0, 0.8)，总范数正好是 1。

**说明**：

- 看的是所有参数合起来的范数，不是每个参数各裁各的。各梯度乘同一个系数，相互比例不变，梯度整体的方向也就不变。
- 总范数本来不到上限时，什么都不做。
- `scaler.unscale_` 只在 fp16 训练时起作用（[第十一章第 3 节](#3-低精度autocast-与-gradscaler)）。

## 九、训练循环：逐行

前面几章的零件都齐了，这一章把它们放进循环。下面的代码删去了 wandb、DDP 和 MFU 的部分（日志行末尾的 `mfu` 一项也去掉了），它们只在多卡或看硬件利用率时用到，补全的写法在[第十一章第 7 节](#7-这些代码在循环里的位置)。

### 1. 循环的代码

```python title='训练循环（删去 wandb、DDP 与 MFU 的行）'
# training loop

# !ref loop-first
X, Y = get_batch('train') # fetch the very first batch
t0 = time.time()
while True:

    # determine and set the learning rate for this iteration
    # !ref loop-lr +2
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # evaluate the loss on train/val sets and write checkpoints
    # !ref loop-eval +2
    if iter_num % eval_interval == 0 and master_process:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        # !ref loop-ckpt +12
        if losses['val'] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses['val']
            if iter_num > 0:
                checkpoint = {
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'config': config,
                }
                print(f"saving checkpoint to {out_dir}")
                torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
    if iter_num == 0 and eval_only:
        break

    # forward backward update, with optional gradient accumulation to simulate larger batch size
    # and using the GradScaler if data type is float16
    # !ref loop-accum
    for micro_step in range(gradient_accumulation_steps):
        # !ref loop-fwd +2
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps # scale the loss to account for gradient accumulation
        # immediately async prefetch next batch while model is doing the forward pass on the GPU
        # !ref loop-prefetch
        X, Y = get_batch('train')
        # backward pass, with gradient scaling if training in fp16
        # !ref loop-bwd
        scaler.scale(loss).backward()
    # clip the gradient
    # !ref loop-clip +2
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # step the optimizer and scaler if training in fp16
    # !ref loop-step +1
    scaler.step(optimizer)
    scaler.update()
    # flush the gradients as soon as we can, no need for this memory anymore
    # !ref loop-zero
    optimizer.zero_grad(set_to_none=True)

    # timing and logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    # !ref loop-log +4
    if iter_num % log_interval == 0 and master_process:
        # get loss as float. note: this is a CPU-GPU sync point
        # scale up to undo the division above, approximating the true total loss (exact would have been a sum)
        lossf = loss.item() * gradient_accumulation_steps
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms")
    # !ref loop-end +4
    iter_num += 1

    # termination conditions
    if iter_num > max_iters:
        break
```

`ctx` 和 `scaler` 是给低精度训练用的，在 CPU 上什么都不做；`master_process` 在单机训练时恒为 True，`raw_model` 就是 `model`。第一遍读可以把 `scaler.scale(loss).backward()` 当成 `loss.backward()`，把 `scaler.step(optimizer)` 当成 `optimizer.step()`。

### 2. 按执行顺序走一遍

1. **[取第一个 batch](#loop-first)**，之后在循环内部取下一个（第 5 步）。
2. **[设学习率](#loop-lr)**：每步算 `get_lr(iter_num)`，写进优化器的每个参数组。
3. **[评估](#loop-eval)**：每 `eval_interval` 步跑一次 `estimate_loss`，打印的就是第二章日志里的 `step … train loss … val loss` 行。验证 loss 创新低时[存一份 checkpoint](#loop-ckpt)；`always_save_checkpoint` 为 True 时每次评估都存。第 0 步只评估，不存。
4. **[累积循环](#loop-accum)**：重复 `gradient_accumulation_steps` 次，每次[前向，loss 除以累积次数](#loop-fwd)。第二章的配置里这个数是 1，只走一遍。
5. **[取下一个 batch](#loop-prefetch)**：写在 `backward` 之前，是为了在 GPU 上让取数据和计算同时进行（[第十一章第 5 节](#5-pinned-memory-与预取)）。
6. **[反向](#loop-bwd)**：梯度加进 `.grad`。
7. **[裁剪](#loop-clip)**、**[更新](#loop-step)**、**[清零](#loop-zero)**。`set_to_none=True` 把 `.grad` 设成 `None`，这块内存就空出来了。
8. **[日志](#loop-log)**：每 `log_interval` 步打印一行。前面除过累积次数，这里乘回来。这个 loss 只来自一个 batch，会抖，看进展要看第 3 步的评估。
9. **[计数与退出](#loop-end)**：`iter_num` 数的是参数更新了几次，不是算了几个 micro-batch。`max_iters = 2000` 时，`iter_num` 走到 2000 还会再评估、更新一次，然后退出，所以日志里有 `step 2000` 这一行。

### 3. checkpoint 里存的六样

每次存盘写出的是一个字典，六个键：

| 键 | 内容 | 用来做什么 |
|---|---|---|
| `model` | 全部参数 | 续写、续训 |
| `optimizer` | AdamW 为每个参数记的两个动量和步数 | 续训 |
| `model_args` | 层数、头数、向量长度、上下文长度等 | 重建同样结构的模型 |
| `iter_num` | 更新到第几步 | 续训时学习率接着原来的位置 |
| `best_val_loss` | 目前最低的 val loss（`always_save_checkpoint = True` 时是最近一次评估的值） | 续训后判断有没有创新低 |
| `config` | 全部配置的快照 | 留作记录；`sample.py` 从中读数据集的名字 |

Table: ckpt.pt 里的六样内容

第二章的模型有 80 万个参数，每个 4 字节，约 3.2 MB。`ckpt.pt` 约 9.7 MB，是它的三倍，因为优化器的两个动量各和参数一样大。

## 十、改结构：2 层、4 层、8 层

单机训练的代码读完了，现在动模型。其他全部不动，只把第二章命令里的 `--n_layer` 改成 2 和 8，并用 `--out_dir` 把三次的 checkpoint 分开。

### 1. 三次训练的结果

| `n_layer` | 参数量 | step 1000 val loss | step 2000 train loss | step 2000 val loss | 每步耗时 |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.40M | 2.079 | 1.794 | 1.926 | 13.6 ms（0.54×） |
| 4（基线） | 0.80M | 2.092 | 1.796 | 1.919 | 25.1 ms（1×） |
| 8 | 1.58M | 2.053 | 1.763 | 1.910 | 45.3 ms（1.80×） |

Table: 只改层数：参数量、loss 与每步耗时

每步耗时取日志里各步的中位数，三次在同一台 8 核 CPU 的机器上跑。

![只改层数，在 shakespeare_char 上训 2000 步的 loss：左边是全程，2、4、8 层的曲线几乎重合；右边放大第 1000～2000 步，step 2000 的 val loss 依次是 1.926、1.919、1.910，曲线都还在下降](/img/in-post/transformer-04-shakespeare-loss-by-depth.svg)

### 2. 参数量和耗时：大致随层数线性增长

- **参数量**：每加一层多 0.20M。attention 有 4 个 $$128 \times 128$$ 的矩阵，FFN 有两个 $$128 \times 512$$ 的矩阵，合计约 0.197M。embedding 表那 $$65 \times 128 + 64 \times 128$$ 个参数不随层数变。算法和[《Transformer 长什么样》第八章的参数表](/transformer-architecture-from-a-sentence-to-the-next-token.html#3-gpt-2-small-的-124-亿参数)相同。
- **每步耗时**：每加一层多 5～6 ms。层是串行的，第 $$l$$ 层的输入是第 $$l-1$$ 层的输出，不能同时算。embedding、lm_head 和取数据的时间与层数无关，所以层数翻倍，耗时不到两倍。

### 3. loss 为什么几乎没有变

8 层的参数是 2 层的 4 倍，每步慢 3.3 倍，step 2000 的 val loss 只低 0.016；step 1000 时 4 层还不如 2 层。

原因是**训练量不够**。2000 步一共只读了约 154 万个字符，相当于把训练集看了 1.5 遍，三条 val 曲线到最后都还在降。这时限制 loss 的不是模型大小，多出来的参数还没有练好。

要让大模型发挥作用，训练量和上下文长度得一起加。nanoGPT 的 README 用同一份数据训过一个更大的：6 层、每个向量 384 个数、上下文 256 个字符，每步 64 段，共 5000 步，每步读的字符是这里的 21 倍，val loss 降到 1.47。**模型多大、训练多久要一起定**，只加层数，换来的只是每一步更慢。

> [!NOTE] 0.016 的差距不能说明 8 层更好
> 每种层数只训了一次。换一个随机种子，这么小的差距可能就会反过来。

## 十一、为 GPU、多卡和续训准备的代码

在 CPU 上从零训练一个小模型，前面几章已经够了。这一章是 `train.py` 剩下的部分，第一遍可以跳过。它们解决四个问题：从已有的参数接着训练（第 1、2 节）、在 GPU 上算得更快（第 3～5 节）、用多张卡（第 6 节），以及这些代码放在循环的哪里（第 7 节）。

### 1. 模型的三种来源：scratch、resume、gpt2*

[第四章第 2 节](#2-词表大小由数据决定)讲了从零建模型。[`init_from`](#cfg-init) 还可以取另外两种值：

```python title='模型的另外两种来源：resume 与 gpt2*'
# !ref mi-resume +22
elif init_from == 'resume':
    print(f"Resuming training from {out_dir}")
    # resume training from a checkpoint.
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint['model_args']
    # force these config attributes to be equal otherwise we can't even resume training
    # the rest of the attributes (e.g. dropout) can stay as desired from command line
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = checkpoint_model_args[k]
    # create the model
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    # fix the keys of the state dictionary :(
    # honestly no idea how checkpoints sometimes get this prefix, have to debug more
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']
# !ref mi-gpt2 +7
elif init_from.startswith('gpt2'):
    print(f"Initializing from OpenAI GPT-2 weights: {init_from}")
    # initialize from OpenAI GPT-2 weights
    override_args = dict(dropout=dropout)
    model = GPT.from_pretrained(init_from, override_args)
    # read off the created config params, so we can store them into checkpoint correctly
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = getattr(model.config, k)
# crop down the model block size if desired, using model surgery

# !ref mi-crop +2
if block_size < model.config.block_size:
    model.crop_block_size(block_size)
    model_args['block_size'] = block_size # so that the checkpoint will have the right value
model.to(device)
```

- [`resume`](#mi-resume)：断点续训。从 `ckpt.pt` 读回参数、`iter_num`、`best_val_loss`；层数等六项**强制**用 checkpoint 里的，对不上就装不进去。
- [`gpt2*`](#mi-gpt2)：从 OpenAI 公开的权重出发**微调**，调用 `model.py` 里的 `GPT.from_pretrained`。
- [`crop_block_size`](#mi-crop)：GPT-2 的上下文是 1024，想用更短的，就把位置表多出来的行切掉（[《手搓 GPT（上）》的「from_pretrained」一章](/nanogpt-model-py-line-by-line.html#十from_pretrained把-openai-的权重搬进来)）。
- 最后 `model.to(device)` 把参数搬到训练用的设备上。

> [!NOTE] 代码里的 _orig_mod. 前缀从哪来
> `torch.compile` 包装模型之后，参数名前面会多出 `_orig_mod.`（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。没编译过的模型里没有这个前缀，名字对不上，所以读回来时先把它去掉。

> [!NOTE] Java 经验参照：checkpoint 不是对象序列化
> Java 的 `ObjectOutputStream` 把对象连同类名一起写出，读回来就是那个对象。`ckpt.pt` 里没有 `GPT` 对象，只有一个字典：参数名到张量的有序 Map（`state_dict`）加几个数字和超参。恢复时必须先用代码按 `model_args` 把模型构造出来，再按名字把张量填进去——所以层数等六项结构超参对不上就加载失败，而 `model.py` 里只改 `forward` 的实现不影响已有的 checkpoint。

### 2. 断点续训能接上什么

训练过程中，有的东西是磁盘文件，有的只在进程里。续训（`--init_from=resume`）能接上多少，取决于哪些写进了 `ckpt.pt`：

| 状态 | 训练时在哪里 | 续训时 |
|---|---|---|
| 模型参数 | 显存（或内存） | **恢复**：`checkpoint['model']` |
| 优化器的两个动量和步数 | 与参数同一设备 | **恢复**：`checkpoint['optimizer']` |
| `iter_num`、`best_val_loss` | 两个全局变量 | **恢复**，学习率随 `iter_num` 接着原来的位置算 |
| 层数、头数等六项结构超参 | `model_args` 字典 | **恢复**：强制用 `ckpt.pt` 里的值；`dropout` 用命令行的 |
| 其余配置 | 全局变量 | 不恢复：重新按默认值、配置文件、命令行得到，`ckpt.pt` 里的 `config` 只作记录 |
| GradScaler 的放大倍数 | `scaler` 对象，只在 fp16 下用（[第 3 节](#3-低精度autocast-与-gradscaler)） | 不恢复：从初值 65536 重新调整 |
| 随机数发生器 | PyTorch 内部 | 不恢复：重新从种子 1337 开始抽窗口，起点序列与第一次启动时相同 |
| 梯度 `.grad` | 与参数同一设备，用完就清 | 不需要，下一步重新算 |
| `train.bin`、`val.bin`、`meta.pkl` | 磁盘 | 原文件还在，照常读 |

Table: 断点续训时，哪些状态能恢复

**说明**：

- 优化器状态在建好优化器之后读回：`optimizer.load_state_dict(checkpoint['optimizer'])`。不读回来也能继续训练，但两个动量要从零重新估计，恢复后前几百步的更新会抖。
- 学习率不用存，它是 `iter_num` 的纯函数。

### 3. 低精度：autocast 与 GradScaler

#### 3.1 三种浮点格式

参数和中间结果默认用 fp32 存，每个数 4 字节。GPU 用 2 字节的 fp16 或 bf16 计算，速度更快，显存也省。两种 2 字节格式的区别在能表示多小的数：

| 格式 | 每个数 | 能表示的最小正数 | 训练时的问题 |
|---|---:|---:|---|
| fp32 | 4 字节 | 约 $$10^{-45}$$ | 慢，占显存 |
| fp16 | 2 字节 | 约 $$6 \times 10^{-8}$$ | 很小的梯度直接变成 0 |
| bf16 | 2 字节 | 约 $$10^{-40}$$ | 有效数字更少，但小梯度不会变成 0 |

Table: 三种浮点格式：大小、最小正数与训练时的问题

`train.py` 里相关的代码是这几行：

```python title='低精度训练的准备：dtype、autocast 上下文与 GradScaler'
# !ref prec-type +3
device_type = 'cuda' if 'cuda' in device else 'cpu' # for later use in torch.autocast
# note: float16 data type will automatically use a GradScaler
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# initialize a GradScaler. If enabled=False scaler is a no-op

# !ref wrap-scaler
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))
```

#### 3.2 autocast：矩阵乘法用低精度

- **选格式**：配置里的 [`dtype`](#cfg-dtype) 自动选，CUDA 且支持 bf16 就用 bf16，否则 fp16。
- **[`ctx`](#prec-type)**：`torch.autocast` 是一个上下文，包在 `with ctx:` 里的矩阵乘法自动用低精度算，参数本身仍存成 fp32。CPU 上是 `nullcontext()`，什么都不做。

#### 3.3 GradScaler：别让小梯度变成 0

反向传播也用低精度算。fp16 能表示的最小正数约是 $$6 \times 10^{-8}$$，比它小得多的梯度直接变成 0，对应的参数就学不到东西。[`GradScaler`](#wrap-scaler) 的办法是先放大、再缩回来：

![小梯度在 fp16 里变成 0，放大后保住：三个梯度 0.00000001、0.00003、0.002，直接用 fp16 表示第一个变成 0；loss 乘 65536 之后是 0.000655、1.97、131，都放得下；更新前除以 65536 还原](/img/in-post/transformer-04-gradscaler.svg)

1. **放大**：loss 乘 $$2^{16} = 65536$$，反向算出的每个梯度也跟着乘 65536，$$10^{-8}$$ 变成 $$6.6 \times 10^{-4}$$，fp16 放得下。
2. **还原**：更新参数之前再除以 65536，这时用 fp32 存，不会丢。

bf16 能表示的数几乎和 fp32 一样小，不需要它。`enabled=False` 时它的每个方法都是空操作，所以循环里不用写两套代码。

混合精度的完整做法见[《算法工程师的工具箱》的《训练的显存账》第二章「混合精度」](/pytorch-in-use-mixed-precision-memory-ledger-and-multi-gpu.html#二混合精度)。

> [!NOTE] 第二章开头那条 GradScaler 警告的来历
> `device_type` 只认 `cuda`，CPU 和 Apple 芯片的 `mps` 都走 CPU 分支，所以第二章的训练是 fp32。但没有 CUDA 时 `dtype` 会选成 `float16`，GradScaler 因此以为要启用，发现没有 CUDA 又自己关掉，顺便打印一条警告。

> [!NOTE] train.py 里的 allow_tf32
> `torch.backends.cuda.matmul.allow_tf32 = True` 和 `torch.backends.cudnn.allow_tf32 = True` 这两行，让 A100 这一代起的 GPU 用一种精度略低的格式（TF32）做 fp32 矩阵乘法，速度快得多。

### 4. torch.compile：把模型编译成更快的版本

```python title='torch.compile'
if compile:
    print("compiling the model... (takes a ~minute)")
    unoptimized_model = model
    model = torch.compile(model) # requires PyTorch 2.0
```

PyTorch 平时逐个执行算子；`torch.compile` 先把模型的计算过程整理成一张图，把能合并的算子合并，再执行。代价是启动时要多花约一分钟编译（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。nanoGPT 的 README 给出的数字是，每次迭代从约 250 ms 降到 135 ms。第二章的小模型训练时间短，用 `--compile=False` 关掉了。

### 5. pinned memory 与预取

GPU 训练时，数据在 CPU 这边准备，计算在 GPU 上做。如果取数据时 GPU 停着等，就浪费了。两处代码让它们同时进行：

- **[pinned memory](#gb-pin)**：普通内存可能被操作系统换到磁盘上，GPU 不能直接从里面搬数据。`pin_memory()` 把数据放进一块不会被换走的内存（页锁定内存），配合 `non_blocking=True`，搬运在后台进行，CPU 不用等（[《PyTorch 深度实践》的《训练系统（上）》的「从主机内存到 GPU」一章](/pytorch-training-system-dataloader-how-a-batch-is-made.html#五从主机内存到-gpu)）。
- **[预取](#loop-prefetch)**：GPU 的计算是异步的，`model(X, Y)` 把任务提交出去就返回，不等算完。CPU 趁这段时间取下一个 batch。所以 `get_batch` 写在前向之后、`backward` 之前。

下图用三个 batch 比较（条的长短是示意）：

![先搬再算与边算边搬的时间线。上：每一步依次取数、搬运、计算，GPU 在每批取数和搬运时都空闲。下：算第 k 批的同时，CPU 取好第 k+1 批、后台搬运，GPU 只在最开始空闲一次，三批更早算完](/img/in-post/nanogpt-train-py-and-training-a-model-that-writes-prefetch-timeline.svg)

只要「取数 + 搬运」比「计算」短，GPU 除了第一批就不用等。反过来，取数太慢时预取也救不了，GPU 仍要等数据。

### 6. DDP：多卡各算一份梯度

#### 6.1 各算各的，再求平均

DDP（DistributedDataParallel）是 PyTorch 自带的多卡训练方式：每张卡一个进程，各有一份完整的模型，各取不同的 batch 算梯度，再把所有卡的梯度求平均（这个通信操作叫 all-reduce），然后各自更新。因为用的是同一份平均梯度，各卡的参数始终相同。

![两张卡怎样平均梯度：参数都是 (1.00, −0.50)，两张卡的梯度是 (0.40, −0.20) 和 (0.20, 0.60)，all-reduce 后都是平均值 (0.30, 0.20)，学习率 0.1，更新后参数都是 (0.97, −0.52)](/img/in-post/transformer-04-ddp-allreduce.svg)

图里为了好算，更新用的是「参数 − 学习率 × 梯度」；换成 AdamW 也一样，只要梯度相同，算出的新参数就相同。

#### 6.2 `train.py` 里的分工

```python title='DDP 判断、种子与每次迭代的 token 数'
# !ref init-ddp +13
ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
    seed_offset = ddp_rank # each process gets a different seed
    # world_size number of processes will be training simultaneously, so we can scale
    # down the desired gradient accumulation iterations per process proportionally
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    # if not ddp, we are running on a single gpu, and one process
    master_process = True
    seed_offset = 0
    ddp_world_size = 1
# !ref init-tokens
tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
print(f"tokens per iteration will be: {tokens_per_iter:,}")

if master_process:
    os.makedirs(out_dir, exist_ok=True)
# !ref init-seed
torch.manual_seed(1337 + seed_offset)

# wrap model into DDP container

# !ref wrap-ddp +1
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])
```

- **[怎么知道是多卡](#init-ddp)**：用 `torchrun` 启动时，它给每个进程设三个环境变量：`RANK`（全局第几个进程）、`LOCAL_RANK`（这台机器上第几个）、`WORLD_SIZE`（一共几个）。有 `RANK` 就是多卡。
- **分工**：每个进程用自己的那张卡；只有 rank 0 打日志、存 checkpoint。
- **[随机种子](#init-seed)**：种子固定为 1337，实验可以复现（[《算法工程师的工具箱（06）：GPU 直觉与实验管理》](/gpu-intuition-and-experiment-management.html)）。每个进程再加上自己的 rank，否则 8 张卡会抽到同样的 batch。
- **累积次数按卡数分摊**：默认累积 40 次，8 张卡时每卡 5 次，合起来还是 40 个 micro-batch，[每次迭代的 token 数](#init-tokens)不变。改卡数不用改配方。
- **[包装模型](#wrap-ddp)**：`DDP(model)` 在 `backward` 时自动做 all-reduce（[《PyTorch 深度实践》的《分布式 PyTorch（上）》第三章「DDP」](/pytorch-distributed-ddp-and-fsdp2.html#三ddp复制模型切分数据同步梯度)）。

### 7. 这些代码在循环里的位置

[第九章](#九训练循环逐行)的循环删去了几行。补全之后，从累积到日志是这样：

```python title='训练循环的后半段：补全 DDP 与 MFU 的行'
    # !ref full-accum
    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            # in DDP training we only need to sync gradients at the last micro step.
            # the official way to do this is with model.no_sync() context manager, but
            # I really dislike that this bloats the code and forces us to repeat code
            # looking at the source of that context manager, it just toggles this variable
            # !ref loop-sync
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps # scale the loss to account for gradient accumulation
        # immediately async prefetch next batch while model is doing the forward pass on the GPU
        X, Y = get_batch('train')
        # backward pass, with gradient scaling if training in fp16
        # !ref full-bwd
        scaler.scale(loss).backward()
    # clip the gradient
    if grad_clip != 0.0:
        # !ref full-unscale
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # step the optimizer and scaler if training in fp16
    # !ref full-step +1
    scaler.step(optimizer)
    scaler.update()
    # flush the gradients as soon as we can, no need for this memory anymore
    optimizer.zero_grad(set_to_none=True)

    # timing and logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    # !ref full-log +7
    if iter_num % log_interval == 0 and master_process:
        # get loss as float. note: this is a CPU-GPU sync point
        # scale up to undo the division above, approximating the true total loss (exact would have been a sum)
        lossf = loss.item() * gradient_accumulation_steps
        if local_iter_num >= 5: # let the training loop settle a bit
            mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")
```

1. **[DDP 少通信几次](#loop-sync)**：默认每次 `backward` 都 all-reduce 一次。[累积](#full-accum) 5 次就通信 5 次，而前 4 次的梯度还没攒完，不需要同步。这个标志让它只在**最后一个** micro-step 通信。官方写法是 `model.no_sync()` 上下文，作者直接改了它内部的标志。
2. **[反向](#full-bwd)**：fp16 下先把 loss 放大再 `backward`。
3. **[裁剪之前先还原](#full-unscale)**：`unscale_` 把放大过的梯度除回来，否则裁剪量的是放大后的范数。
4. **[更新](#full-step)**：`scaler.step` 在 fp16 下先查梯度里有没有 inf 或 NaN（放大倍数太大时会溢出），有就跳过这一步；`scaler.update` 再调整放大倍数。
5. **[日志](#full-log)**：`loss.item()` 要等 GPU 算完才能拿到数，会打断异步执行，所以每 `log_interval` 步才做一次（[《PyTorch 深度实践》的《性能优化与调试》第七章「Sync-bound 与 Data-bound」](/pytorch-performance-optimization-and-debugging.html#七时间维度3两侧之间与输入sync-bound-与-data-bound)）。MFU（model FLOPs utilization）是实际算力占硬件峰值的比例，以 A100 的峰值为准（[《手搓 GPT（上）》的「MFU」一节](/nanogpt-model-py-line-by-line.html#2-mfu用了硬件几成算力)）；前 5 步还没稳定，不算，之后做滑动平均。在笔记本上这个数接近 0，不用管它。

把累积、预取、DDP 同步、裁剪放在一起，一次迭代的先后是这样，数字与[第八章](#八一次更新优化器梯度累积与裁剪)的图相同：

{% include anim.html name="nanogpt-train-py-and-training-a-model-that-writes-grad-accum-steps" title="一次迭代里梯度累积、预取、DDP 同步、裁剪与更新的逐步演示（缩小为 2 个 micro-batch、两个参数张量）" %}

## 十二、从 nanoGPT 到真实模型差什么

### 1. 九个环节逐项对照

nanoGPT 走通了一条完整的线：数据、模型、训练、续训、多卡、低精度、生成。真实的预训练和它的差别有两类：同一个环节，规模大了要换做法；还有几个环节，nanoGPT 里没有。规模的数字取自 [Llama 3 的论文](https://arxiv.org/abs/2407.21783)：

| 环节 | nanoGPT | 真实预训练 | 为什么要变 |
|---|---|---|---|
| 数据 | 1 MB 文本，`prepare.py` 一次编码 | 约 15 万亿个 token，主要来自网页，还有代码和多种语言的文本 | 网页里大量重复和低质内容，要去重、过滤、定各类数据的比例 |
| 分词 | 65 个字符 | BPE，词表 12.8 万 | 一个 token 覆盖好几个字符，同样的上下文长度能装下更多文字 |
| 结构 | GPT-2：LayerNorm、位置表、GELU、多头 attention | RMSNorm：简化的 LayerNorm<br/>RoPE：旋转 Q、K 来表示位置<br/>SwiGLU：带门控的 FFN<br/>GQA：几个头共用一组 K、V<br/>MoE：多个 FFN，每个 token 只走其中几个（DeepSeek-V3、Qwen3 的大模型用，Llama 3 没有用） | 算得更快、支持更长的上下文、推理时少占显存 |
| 并行 | DDP：每卡一份完整模型 | 把一个模型拆到多张卡上：按矩阵拆、按层拆 | 模型和优化器状态一张卡放不下 |
| 精度 | bf16 autocast | bf16 为主，FP8 训练开始出现 | 每个数越小，算得越快，但舍入误差要另外控制 |
| 稳定性 | 梯度裁剪 | 监控 loss 突然跳高，必要时退回之前的 checkpoint 重来 | 训练几十天，一次发散就损失很多卡时 |
| 容错 | `resume` 从单个 `ckpt.pt` | 每张卡各存一片 checkpoint，坏了自动换机器重启 | 上万张卡同时工作，中断是常态：Llama 3 用 1.6 万张 GPU 训练的 54 天里，意外中断 419 次，平均约 3 小时一次 |
| 配方 | 默认值照搬 GPT-3 | 先训练一批小模型，由它们的结果推算大模型该用多少数据、多大学习率 | 大模型只训得起一次，不能逐个试 |
| 训练之后 | 直接续写 | 后训练：用问答数据和人的偏好继续训练 | 只会续写的模型不会按要求回答问题 |

Table: nanoGPT 的各环节与真实预训练的对照

- **nanoGPT 有最小版本的**：分词、结构、并行、精度、稳定性、容错。真实系统在同一个骨架上换成能扛规模的实现，读它们的代码时，先在这张表里找到对应 nanoGPT 的哪几行。
- **nanoGPT 没有的**：数据的去重和过滤、用小模型推算大模型的配方、后训练。这三件事都不在训练循环里，发生在它之前或之后。

### 2. nanoGPT 的后继者 nanochat 改了什么

nanoGPT 停止更新后，作者用 [nanochat](https://github.com/karpathy/nanochat) 接替它。nanoGPT 只管预训练和续写，nanochat 从训练分词器开始，经过预训练、问答微调、强化学习，一直做到能聊天，同样追求代码少、好改。下面按 2026 年 7 月 3 日的提交 [`92d63d4`](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd) 对照。

先看模型。[`nanochat/gpt.py`](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py) 仍是「embedding → 若干 block → 归一化 → lm_head」，block 里仍是 attention 和 FFN 各加回残差流一次，换的是部件：

| 部件 | nanoGPT（GPT-2 的写法） | nanochat | 换掉的好处 |
|---|---|---|---|
| 位置 | 一张位置表，和 token 向量相加 | RoPE：按位置旋转 Q、K，没有表 | 打分直接反映相对距离，不占参数 |
| 归一化 | LayerNorm，有 $$\gamma$$、$$\beta$$ | RMSNorm，没有参数；embedding 之后多做一次 | 更省，效果不差 |
| attention 打分 | $$QK^\top / \sqrt{d_h}$$ | 打分前先把 Q、K 各自归一化（QK norm） | 分数不会越训越大，训练更稳 |
| 看多远 | 每层都看全部前文 | 每 4 层里 3 层只看最近约四分之一，1 层看全部 | 长上下文算得更快 |
| K、V 的头数 | 与 Q 相同 | 可以比 Q 少（GQA），默认配置没有减少 | 减少后推理时 KV cache 更小 |
| FFN 的激活 | GELU | $$\text{relu}(x)^2$$ | 计算更简单 |
| bias | 可选 | 全部去掉 | 参数少一点，效果不差 |
| 输出层 | lm_head 与 token embedding 共用一张表 | 各用一张 | 两张表可以用不同的初值和学习率 |
| 词表、上下文 | 50257（填到 50304）、1024 | 默认 32768、2048 | — |

Table: nanoGPT 与 nanochat 的模型结构对照（nanochat 提交 92d63d4）

它还加了几个实验性的小改动，例如每层残差带一个可学习的系数、每隔一层把 token 的 embedding 再送进 attention 的 V。这些还没有成为各家模型的通用做法，初学可以略过。

再看训练脚本，本篇读过的几块也都换了：

| 环节 | nanoGPT | nanochat |
|---|---|---|
| 分词 | 字符编号，或直接用 GPT-2 的分词器 | 自己训练一个 BPE 分词器 |
| 优化器 | 全部参数用 AdamW | block 里的矩阵用 Muon（把整个矩阵的更新当成一个整体来调整，不像 AdamW 逐个数调），embedding 和 lm_head 用 AdamW |
| 配置 | 33 个全局变量，各自填 | 主要只填一个 `--depth`（层数），宽度、头数、学习率、步数都由它推算 |
| 低精度 | `with ctx:` 由 autocast 决定 | 不用 autocast，自己写的 `Linear` 在前向时把权重转成输入的精度 |
| 预训练之后 | 没有 | 问答微调、强化学习、聊天界面 |
| 推理 | 每步重算整段 | 有 KV cache |

Table: nanoGPT 与 nanochat 的训练和推理对照（nanochat 提交 92d63d4）

**说明**：

- **骨架没有变。** 看懂了 `model.py` 和 `train.py`，再读 nanochat，每一处差别都能指出它替换的是哪一行。
- **成本降了很多。** nanochat 的 README 给出的数字是：2019 年训练最大的 GPT-2（约 16 亿参数）花了约 4.3 万美元，用它在 8 张 H100 上训练约 2 小时、约 48 美元，就能在同一套测试上达到 GPT-2 的水平。这里面既有结构和优化器的改进，也有更好的数据和更快的 GPU。
- **第 1 节那张表里，它仍然没有的**：把一个模型拆到多张卡上、上万卡的容错、大规模的数据清洗。它的目标是单台 8 卡机器。

## 十三、本文小结

- **训练的核心是五步**：取 batch → 前向算 loss → `backward` → `step` → `zero_grad`。`train.py` 的其余代码都是在这五步周围解决具体问题。
- **`prepare.py`**：文本 → 字符编号 → `uint16` 的 `train.bin` / `val.bin`（9 : 1）+ `meta.pkl`；模型的词表大小由数据决定。
- **`get_batch`**：`memmap` + 随机窗口，得到 `[B, T]` 的 `x` 与右移一位的 `y`。随机起点没有 epoch；顺序切段每个 token 恰好用一次。微调的样本长短不一，要补 padding，补的位置不算 loss。
- **配置**：33 个全局变量，按「默认值 → 配置文件 → 命令行」依次覆盖。
- **学习率与评估**：`get_lr` 先线性升、再 cosine 降；`estimate_loss` 取多个 batch 求平均，train 与 val 的差看过拟合。
- **一次更新**：$$k$$ 个 micro-batch 的梯度累加，loss 除以 $$k$$；所有参数的总范数超过上限就按比例缩小。
- **checkpoint** 存六样：参数、优化器状态、结构超参、步数、最低 val loss、配置。
- **实跑**：0.80M 参数、2000 步，val loss 从约 4.17（$$= \ln 65$$）降到 1.92，能写出剧本的格式和一部分单词，写不出意思。
- **改层数**：参数量与每步耗时大致随层数线性增长；训练量只有 2000 步时，2、4、8 层的 val loss 只差 0.016。模型多大、训练多久要一起定。
- **GPU、多卡和续训**：三种模型来源；autocast 与 GradScaler（仅 fp16）；`torch.compile`；pinned memory 与预取；DDP 只在最后一个 micro-step 同步。

- **离真实模型的差距**：骨架相同，差在规模带来的问题。后继者 nanochat 把位置表、归一化、激活函数、优化器逐个换掉，还补上了分词器训练、后训练和 KV cache。

### 手搓 GPT 两篇合起来

开头的问题是：从零做出一个会续写的 GPT，要写哪些东西？两篇连起来是这样一条线：

1. **写出一层**：归一化、attention、FFN 三个类，由 `Block` 拼起来，输入输出都是 $$[B, T, d]$$（[《手搓 GPT（上）》第四至六章](/nanogpt-model-py-line-by-line.html#四layernorm为什么自己写)）。
2. **堆成模型**：两张 embedding 表、若干个 `Block`、`lm_head`；`forward` 给出 loss 或分数，`generate` 反复调用它（[《手搓 GPT（上）》第七至九章](/nanogpt-model-py-line-by-line.html#七gpt__init__拼结构共享权重两种初始化)）。
3. **确认写对了**：装入 GPT-2 的权重，与 HuggingFace 对拍（[《手搓 GPT（上）》第十章](/nanogpt-model-py-line-by-line.html#十from_pretrained把-openai-的权重搬进来)）。
4. **准备数据**：文本变成编号，每步随机切一批窗口，目标是右移一位（[第四](#四数据preparepy-把文本变成整数)、[五章](#五get_batch穷人的-dataloader)）。
5. **反复更新**：前向、`backward`、`step`、`zero_grad`，外面套上学习率、累积、裁剪和 checkpoint（[第三](#三最小的训练循环)、[七](#七学习率与评估get_lr-与-estimate_loss)至[九章](#九训练循环逐行)）。
6. **看结果**：0.80M 参数训练 2000 步，从乱码到写出剧本的格式；要写出意思，得有更大的模型和更多的数据（[第二](#二先跑通三条命令训出一个会续写的模型)、[十章](#十改结构2-层4-层8-层)）。

`model.py` 和 `train.py` 合起来 666 行，加上准备数据和续写的两个小脚本，就是一个 GPT 从结构到会续写的全部代码。

配套代码：`nanogpt/`（nanoGPT 提交 `93a43d9a`（2024-12-09）原样的 `train.py`、`configurator.py`、`sample.py`、`data/shakespeare_char/prepare.py`）、`expected/train_shakespeare_char_{base,L2,L8}.txt`、`expected/sample_shakespeare_char_base.txt`（[ai-learning-labs/transformer-and-llm](https://github.com/arganzheng/ai-learning-labs/tree/main/transformer-and-llm)）。

到这里，一个 GPT-2 结构的模型从零到能续写走完了：[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)画结构，[《一个 token 的旅程（上）》](/transformer-token-journey-training.html)和[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)讲训练和推理时数据怎样流动，[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)写成代码，本篇把它训练出来。训好的部件各自在做什么，关掉一个会怎样，见[《打开训好的 GPT-2》](/inside-a-trained-gpt2-heads-layers-and-ablation.html)。今天的 Llama、Qwen、DeepSeek 和 nanochat 一样，沿用同一个骨架，把其中的部件逐个换掉。

## 十四、自测

1. 默认配置下一次更新用多少 token？8 卡 DDP 时每卡的 `gradient_accumulation_steps` 是多少，一次更新的 token 数变不变？

   <details markdown="1"><summary>答案</summary>

   $$40 \times 12 \times 1024 = 491{,}520$$。8 卡时每卡 $$40 / 8 = 5$$ 次累积，总 token 数不变，所以改卡数不用改配方。见[第十一章第 6 节](#6-ddp多卡各算一份梯度)。
   </details>

2. `get_batch` 里 `y` 为什么是 `data[i+1 : i+1+block_size]`？用 `torch.stack` 而不是切片拼接对 `model.py` 的 `forward` 有什么意义？

   <details markdown="1"><summary>答案</summary>

   每个位置要预测的是它的下一个 token，所以目标是输入右移一位。`stack` 造出的是连续张量，`forward` 里 `targets.view(-1)` 才不会因不连续报错。见[第五章第 1 节](#1-随机窗口右移一位)。
   </details>

3. 梯度累积时为什么要 `loss = loss / gradient_accumulation_steps`？用 AdamW 时忘了除，影响在哪里？

   <details markdown="1"><summary>答案</summary>

   `.grad` 在 $$k$$ 个 micro-batch 上累加；除以 $$k$$ 后，累加结果等于大 batch 的**平均**梯度。不除，梯度是 $$k$$ 倍。AdamW 的改动量对梯度的整体倍数几乎不敏感，受影响的是裁剪：总范数大了 $$k$$ 倍，更容易超过上限被裁。换成 SGD，则相当于学习率大 $$k$$ 倍。见[第八章第 2 节](#2-梯度累积小-batch-凑成大-batch)。
   </details>

4. checkpoint 里存了哪六样？少了 `optimizer` 会怎样？

   <details markdown="1"><summary>答案</summary>

   `model`（参数）、`optimizer`（AdamW 的两个动量和步数）、`model_args`（结构超参）、`iter_num`、`best_val_loss`、`config`。没有优化器状态也能续训，但动量从零重新估计，恢复后前几百步的更新会抖。见[第九章第 3 节](#3-checkpoint-里存的六样)、[第十一章第 2 节](#2-断点续训能接上什么)。
   </details>

5. 训练之前，字符级模型的 loss 为什么接近 4.17？如果换成 GPT-2 的 BPE 分词，这个数会是多少？

   <details markdown="1"><summary>答案</summary>

   $$\ln 65 = 4.17$$：没训练的模型在 65 个字符上均匀乱猜。BPE 词表 50257 时是 $$\ln 50257 = 10.8$$。见[第三章第 1 节](#1-完整代码与输出)。
   </details>

6. 只把 `n_layer` 从 4 改成 8，参数量、每步耗时、loss 各怎么变？为什么每步耗时随层数线性增长而不能并行？

   <details markdown="1"><summary>答案</summary>

   参数量约翻倍（embedding 部分不变），每步耗时是 1.8 倍，2000 步时的 val loss 几乎不变（1.919 对 1.910），因为训练量不够，多出来的参数还没有练好。层是串行的，第 $$l$$ 层的输入是第 $$l-1$$ 层的输出，不能同时算。见[第十章](#十改结构2-层4-层8-层)。
   </details>

7. 两个参数张量的梯度是 $$(6, 8)$$ 和 $$(0, 0)$$，`grad_clip = 1.0`。`clip_grad_norm_` 之后梯度是多少？如果梯度是 $$(0.3, 0.4)$$ 呢？

   <details markdown="1"><summary>答案</summary>

   总范数 $$\sqrt{36 + 64} = 10$$，全部乘 $$1/10$$：$$(0.6, 0.8)$$ 和 $$(0, 0)$$。$$(0.3, 0.4)$$ 的总范数 0.5 不到 1，原样不动。见[第八章第 3 节](#3-梯度裁剪限制一次更新的大小)。
   </details>

8. 数据开头是 `First Citi`，编号 `[18, 47, 56, 57, 58, 1, 15, 47, 58, 47]`。`block_size = 3`、随机起点 `i = 5` 时，`get_batch` 切出的 `x`、`y` 各是什么？

   <details markdown="1"><summary>答案</summary>

   `x = data[5:8] = [1, 15, 47]`（` Ci`），`y = data[6:9] = [15, 47, 58]`（`Cit`）：空格要预测 `C`、`C` 要预测 `i`、`i` 要预测 `t`。见[第五章第 1 节](#1-随机窗口右移一位)。
   </details>

9. 微调时一个 batch 有两条样本，长度分别是 6 个和 4 个 token。补成矩形之后形状是多少，loss 对几个位置取平均？

   <details markdown="1"><summary>答案</summary>

   输入和目标错开一位，长的那条有 5 个输入位置，所以形状是 `[2, 5]`。短的那条只有 3 个位置有答案，其余 2 个的目标写成 `ignore_index`，不算 loss，平均的分母是 $$5 + 3 = 8$$。见[第五章第 4.2 小节](#42-loss-怎么算)。
   </details>

[^q0]: **数据**：`prepare.py` 把字符映射成 0～64 的整数，存成 `uint16` 的 `train.bin`；`get_batch` 随机切 `batch_size` 个长 `block_size` 的窗口，目标是窗口右移一位。**模型**：按 `meta.pkl` 的词表大小建 `GPT`，也可以从 checkpoint 或 GPT-2 权重恢复。**循环**：设学习率（warmup + cosine）→ 到点评估并存 checkpoint → $$k$$ 个 micro-batch 各前向、反向，累加梯度（loss 除以 $$k$$）→ 裁剪 → step → zero_grad。核心是「取 batch → 前向 → backward → step → zero_grad」五步，其余代码是为了应付大数据、小显存、学习率、过拟合、断点和多卡。**改层数**：参数量和每步耗时随层数线性增长（层是串行的）；2000 步的训练量下，2、4、8 层的 val loss 几乎一样。详见[第三](#三最小的训练循环)、[九](#九训练循环逐行)、[十章](#十改结构2-层4-层8-层)。
