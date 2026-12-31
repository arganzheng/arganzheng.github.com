---
layout: slides
title: "Transformer 原理与实现：从 GPT-2 总览到手搓 GPT-2"
subtitle: "系列精华 · 六篇正文，按 ↓ 看推导、代码与数字"
permalink: /slides/transformer-and-llm.html
series: transformer-and-llm
date: 2026-03-20 23:30:00 +0800
updated: 2026-12-30
author: arganzheng
description: "《Transformer 原理与实现：从论文到手搓 GPT-2》系列的分享用幻灯片：六种部件、训练与推理两种形态、nanoGPT 逐行、模型训练与验证、打开训好的模型。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> 一个 decoder-only 模型只有六种部件；沿着一个 token 的旅程，再把同一套结构写成代码并训练起来。

| 篇 | 内容 |
|---|---|
| 01–06 | 静态结构 → 训练的一步 → 推理与 KV cache → nanoGPT `model.py` → `train.py` 与实际训练 → 打开训好的 GPT-2 |

<aside class="notes" markdown="1">
总纲：/transformer-and-llm-structure-implementation-and-evolution.html。现代 LLM 结构系列从这里的 GPT-2 基线继续展开。
</aside>

---

## 六篇怎么连起来：一个小模型从文本到续写

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    subgraph M["从文本到词表分数：训练与推理共用（01 结构 · 04 代码 · 06 看内部）"]
        direction LR
        TXT["<b>文本</b><br/>分词成 token 编号（05）"] --> EMB["<b>embedding</b><br/>编号 → 向量"] --> BLK["<b>N 个 block</b><br/>attention + FFN"] --> HEAD["<b>lm_head</b><br/>向量 → 词表分数"]
    end
    subgraph TR["训练（02 数据流 · 05 代码与实跑）"]
        direction LR
        LOSS["<b>loss</b><br/>T 个位置的交叉熵"] --> BACK["<b>反向与更新</b><br/>梯度 → AdamW"]
    end
    subgraph INF["推理（03）"]
        direction LR
        PRE["<b>prefill</b><br/>留下 KV cache"] --> DEC["<b>decode</b><br/>每次 1 个新 token"]
    end
    M --> TR
    M --> INF
```

<aside class="notes" markdown="1">
同一套结构和参数，训练与推理共用。01 逐个打开模型里的部件，04 把它对到 nanoGPT model.py；02 讲训练一步的数据流，03 讲推理（prefill、decode、KV cache）；05 从 prepare.py 读到 train.py 的训练循环并实际训练。训练更新后的参数回到模型，循环很多步。06 打开训好的 GPT-2 small，看每一层在做什么。
</aside>

---

## 01 · GPT-2 的 decoder-only 总览

**六种部件，只有 attention 让 token 之间交流**

![GPT-2 small 的 decoder-only 栈：embedding + 位置表 → 12 个 block（causal attention + FFN）→ lm_head](/img/in-post/transformer-01-decoder-only-stack.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /transformer-architecture-from-a-sentence-to-the-next-token.html。GPT-2 small：12 × 7.09M + embedding 38.6M + 位置表 0.79M = 124,439,808；FFN 占一层 66.6%。原始 Transformer 是 encoder-decoder，GPT 去掉 encoder 与 cross-attention。
</aside>

<!-- v -->

### 一个 attention 头的六步手算（d = 4、T = 3）

![① x 乘三个矩阵得到 Q、K、V；② S = QKᵀ；③ 除 √d；④ 加 causal mask；⑤ softmax；⑥ 乘 V](/img/in-post/transformer-01-attention-by-hand.svg){: style="max-height: 400px"}

<!-- v -->

### 按 query 行逐行算：打分、盖 −∞、softmax、加权求和

![一个 causal attention 头按 query 行逐行算的终态（d = 4、T = 3）](/img/in-post/transformer-architecture-from-a-sentence-to-the-next-token-causal-rows-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /transformer-architecture-from-a-sentence-to-the-next-token.html 第三章第 3 节，原文里这张图可以逐步播放。按循环代码一行一行走：q_i 与三个 k_j 点积除以 2，S/2 = [[2, 0, 1.5], [0, 2, 1.5], [0.5, 0.5, 1]]；j > i 的三格先算出 0、1.5、1.5 再盖成 −∞；softmax 得 (1, 0, 0)、(0.119, 0.881, 0)、(0.274, 0.274, 0.452)；out 只混入 v_0..v_i：(1, 0, 1, 0)、(0.12, 0.88, 0.12, 0.88)、(0.73, 0.73, 0.27, 0.27)。打分沿特征维求和，加权求和沿 token 维求和。真实规模 GPT-2 small 每头 d_h = 64、T 最长 1024、12 层 × 12 头。
</aside>

<!-- v -->


### 要点

- $$\text{Attention}(Q,K,V) = \text{softmax}(QK^\top/\sqrt d + M)\,V$$；t2 的权重 (0.27, 0.27, 0.45)，与 PyTorch 对拍差 $$6 \times 10^{-8}$$
- 随机 $$q \cdot k$$ 的标准差是 $$\sqrt d$$：不除，d = 128 时 softmax 一个 token 独占

<!-- v -->

### 为什么除以 √d：softmax 把差值变成倍数

![分数差 10 时权重相差 22026 倍，除以根号 128 后只差 2.4 倍](/img/in-post/transformer-01-softmax-saturation.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /transformer-architecture-from-a-sentence-to-the-next-token.html 第三章第 4 节。d = 128 时点积的标准差约 11，两个分数差 10 很平常。权重对分数的斜率是 p(1 − p)：不除是 0.00005，除过是 0.21。训练刚开始时哪个分数最高是随机的，饱和之后又改不过来。
</aside>

<!-- v -->

### GPT-2 真实的头在看什么

![GPT-2 small 处理 The cat sat on the mat because it was tired：第 4 层第 11 头看上一个词，第 3 头大多在看 cat（it 那一行 0.84）](/img/in-post/transformer-01-gpt2-attention-heads.svg){: style="max-height: 400px"}

<!-- v -->


### 多头：用 d = 4 切两个头算一遍

![Q、K、V 的前两列归头 0、后两列归头 1，各自做六步，拼接后乘 W_O](/img/in-post/transformer-01-multi-head-by-hand.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /transformer-architecture-from-a-sentence-to-the-next-token.html 第三章第 6 节。切的是投影之后的结果，每个头都读得到输入的全部维度。sat 那一行：头 0 的权重 0.25、0.25、0.50，头 1 是三个 0.33；拼接后乘 W_O，得 1.09、1.09、0.33、0.33。
</aside>

<!-- v -->

### 换序实验：attention 不知道顺序

![t0 的输出按两种顺序各算一遍，同样三行换了先后，和相同](/img/in-post/transformer-01-reorder-experiment.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /transformer-architecture-from-a-sentence-to-the-next-token.html 第四章第 1 节。去掉 mask，t0 的分数 4、0、3，除以 2 后 softmax 得 0.57、0.08、0.35。打乱顺序后加的还是同样三项。
</aside>

<!-- v -->

### 要点

- 多头不增加算量：h 个小乘法 = 一个大乘法，只多一个 $$W_O$$
- 换序实验：把输入打乱，attention 输出跟着换位——所以位置必须另给（GPT-2 查表 / Llama RoPE）

<!-- v -->

### FFN：从参数里取出知识

```mermaid
%% 图：attention 凑齐主语，FFN 加进相关信息
flowchart LR
    A["<b>前几层 attention</b><br/>• 凑齐主语<br/>• Jordan 取来 Michael"] --> F["<b>主语处的 FFN</b><br/>• 向量与 key 对上<br/>• 加进篮球、球员等信息"] --> B["<b>后几层 attention</b><br/>• 把篮球搬到最后的 token"] --> H["<b>lm_head</b><br/>• basketball 的分数高"]
```

**attention 搬运已有的信息，FFN 加进训练时学到的知识**

- Michael Jordan plays the sport of …：输入里没有**篮球**，这条信息存在 FFN 的参数里
- $$W_1$$ 的列是 key，$$W_2$$ 的行是 value；GELU 只留下对上的

<aside class="notes" markdown="1">
原文 /transformer-architecture-from-a-sentence-to-the-next-token.html 第五章第 3 节。FFN 同时提供非线性变换，占一层参数的三分之二。Geva 等 2021 观察到 key-value 结构；Meng 等 2022 在 GPT-2 XL 上只改一层 FFN 的 W_2，模型就改口说西雅图的地标 Space Needle 在 Paris。知识主要在 FFN，不是全部在 FFN。
</aside>

<!-- v -->

### FFN 的一个单元：两个条件都满足才触发

![FFN 的一个中间单元：key (1, 1, 0, 0, 0)、偏置 −1、value (0, 0, 1, 1, 0)，只有 Michael 和 Jordan 都在的向量触发，加进篮球和球员](/img/in-post/transformer-01-ffn-unit-michael-jordan.svg){: style="max-height: 400px"}

**key 提问，偏置定门槛，ReLU / GELU 关掉没过门槛的，value 写回**

<aside class="notes" markdown="1">
原文 /transformer-architecture-from-a-sentence-to-the-next-token.html 第五章第 3 节。只有 Michael 或只有 Jordan：1 − 1 = 0；都有：2 − 1 = 1。没有非线性，banana 会带着 −1 去减一份篮球和球员。真实模型里一条知识由许多单元一起写入，一个单元存一条只是为了手算。GPT-2 small 每层 3072 个单元。
</aside>

<!-- v -->

### 残差流：attention 跨列读，FFN 只读本列

![三个 token 各有一条残差流（只画 2 个 block）：子层在支路上，输出由「+」加回；attention 有从左指向右的跨列箭头，FFN 只读本列，最右一列含全部三个 token 的信息](/img/in-post/transformer-01-residual-stream-reads.svg){: style="max-height: 440px"}

**attention 加别的 token 的信息，FFN 加参数里存的信息**

<aside class="notes" markdown="1">
原文 /transformer-architecture-from-a-sentence-to-the-next-token.html 第六章第 1 节。粗线是残差流，中途只被加东西：sat 一列 (2, 2, 0, 0) 加 attention 的 (0.73, 0.73, 0.27, 1.00) 得 (2.73, 2.73, 0.27, 1.00)，再加 FFN 的输出。两种子层的参数都是训练出来的，差别在读什么：attention 读本列和左边的列，FFN 只读本列。block 2 的 attention 读到的是各列过完 block 1 之后的向量，所以左边的列也要一层一层往上算。
</aside>

<!-- v -->

### lm_head 的 T 行分数：各预测哪个 token

![输入 The cat sat 时 lm_head 输出的三行分数：三行分别给第 2、3、4 个 token 打分；训练三行都用，推理只取最后一行做 softmax](/img/in-post/transformer-01-logits-rows-train-vs-infer.svg){: style="max-height: 300px"}

**训练用全部 T 行，推理只取最后一行；前面的位置通过 attention 被读到**

<aside class="notes" markdown="1">
原文 /transformer-architecture-from-a-sentence-to-the-next-token.html 第七章第 2 节。第 i 行是读完前 i + 1 个 token 之后给下一个 token 打的分。推理时前 T − 1 行预测的 token 已经在 prompt 里；nanoGPT 推理分支只算 `self.lm_head(x[:, [-1], :])`。用了 KV cache 之后每步只送 1 个 token，前向形状是 [1, 768]。
</aside>

<!-- v -->

### The cat sat：从编号算到概率

![三个 token 从编号走到概率的每一步数值，sat 一列全程橙色，最后 on 的概率最高，是 0.47](/img/in-post/transformer-01-toy-forward-trace.svg){: style="max-height: 480px"}

**读完 The 预测 cat，读完 The cat 预测 sat，读完三个词预测 on**

<aside class="notes" markdown="1">
原文 /transformer-architecture-from-a-sentence-to-the-next-token.html 第八章第 2 节。玩具模型 V = 12、d = 4、1 个 block、1 个头，参数是手挑的。跟着 sat 走：查表 (1, 1, 0, 0)，加位置 (1, 1, 0, 0) 得 (2, 2, 0, 0)；LayerNorm 得 (1, 1, 0, 0)，attention 输出 (0.73, 0.73, 0.27, 1.00)，加回得 (2.73, 2.73, 0.27, 1.00)；FFN 输出 (0.84, −2.87, 0.98, 3.21)，加回得 (3.57, −0.15, 1.25, 4.21)；最后 LayerNorm 得 h，与 on 那一行内积 3.25，softmax 后 0.47。
</aside>

<!-- v -->

## 01 · 这个结构从哪来：encoder-decoder

encoder 双向读源句、decoder causal 生成、cross-attention 读 encoder 输出；GPT-2 走 decoder-only。

![encoder-decoder 与 decoder-only 的两条路线对比](/img/in-post/transformer-01-encoder-decoder-vs-decoder-only.svg){: style="max-height: 340px"}

<aside class="notes" markdown="1">
原文 /transformer-architecture-from-a-sentence-to-the-next-token.html。原始论文 base 配置：encoder、decoder 各 6 层，d_model = 512、8 heads、d_ff = 2048（[来源](https://arxiv.org/html/1706.03762v4)）。
</aside>

---

## 02 · 一个 token 的旅程（上）：训练线

**一段 T 个 token = T 个训练样本，成本只是一次前向**

![训练的一步：五个位置一次前向同时得到五个分布，目标是输入右移一位，五个交叉熵取平均](/img/in-post/transformer-02-training-step-teacher-forcing.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
原文 /transformer-token-journey-training.html。随机初始化 loss ≈ ln V：16 词 2.78、GPT-2 词表 10.8、65 字符 4.17。反向要用前向中间量，激活与 B × T 成正比。
取 batch：切 B 段、每段 T + 1 个连续 token，前 T 个是输入、后 T 个是目标，共 B × T 个预测，前文长度 1～T 都有。T 不超过上下文长度上限；nanoGPT 两者同为 block_size。
上下文长度：上限是硬限制（wpe 只有 block_size 行；BERT 512、GPT-2 1024、GPT-3 2048），训练用过的最大 T 是软限制。玩具实验（上限 8）：可训练位置表、T = 5 训练，位置 5 只猜对 39.6%；同样结构 T = 8 训练全对；固定正弦位置、T = 5 训练在这个任务上也全对——超过训练长度是「没有保证」，不是「一定不行」。
送进 T 个 token 就有 T 行 logits，训练和推理读 prompt 都一样：训练用全部 T 行（答案都在原文里），推理只用最后一行。causal mask 保证每一行没看到答案；teacher forcing 指的是每个位置的输入用真实文本，不用模型自己上一步的预测，所以 T 个输入能一次送进去。
算交叉熵前把 logits 拍平成 [B·T, V]、targets 拍平成 [B·T]：F.cross_entropy 按一行一个样本收输入，各位置的 loss 互不相干。玩具模型的 10 行各算一个 loss（第 0 行：正确答案 3 的概率 0.0677，−ln 得 2.693），平均是 2.7805。
训练不需要 KV cache：一段数据只前向一次，K、V 当场用完；下一步换了 batch、参数也变了，存下来也对不上。
AdamW：优化器为每个参数存 m（exp_avg）、v（exp_avg_sq）；第 1 步修正后改动 = lr × g / 绝对值 g，大小都约等于 lr = 0.01，梯度 0.14 和 0.00017 的参数都改 0.01；backward 是往 .grad 上累加，所以每步要 zero_grad。
结论原文：一次前向有 T 行预测，causal mask 让每一行都能当训练样本，所以一段 T 个 token = T 个训练样本；推理时旧 token 的 K、V 不变，**算一次存下来就是 KV cache**——训练 / prefill / decode 是三种形态。
</aside>

<!-- v -->

### 交叉熵：10 行各算一个 loss，再平均

![F.cross_entropy 把 10 行变成一个 loss：每行取正确答案的分数，经 softmax 得到概率 p，再取 −ln p，10 个 loss 平均成 2.7805](/img/in-post/transformer-02-cross-entropy-rows.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /transformer-token-journey-training.html 第五章第 1 节。B = 2、T = 5，logits 拍平成 [10, 16]，targets 拍平成 [10]。前 5 行（第 0 段）平均 2.7583，后 5 行平均 2.8028，合起来 2.7805。传进去的是 logits，softmax 在 F.cross_entropy 里面做。
</aside>

<!-- v -->

### B 取多大：每乘 4，梯度的波动约减半

![B = 1、4、16、64 各 200 个 batch 算出的同一个参数的梯度，标准差依次是 0.139、0.067、0.034、0.017](/img/in-post/transformer-02-batch-noise.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /transformer-token-journey-training.html 第七章。T 决定练得到多长的前文，通常取满位置表；B 决定梯度有多稳，波动与 1/√B 成正比。B = 1 时 28.5% 的 batch 梯度方向与整份语料相反，B = 64 时 1.5%。显存放不下时用梯度累积和多卡凑：nanoGPT 复现 GPT-2 small 是 12 段 × 5 次 × 8 卡 × 1024 = 491,520 个 token 更新一次。
</aside>

<!-- v -->

### 梯度穿过 attention：按同一组权重往回分

![前向 out2 是三个 value 按 0.27、0.27、0.45 相加，反向时三个 value 按同样的权重分到梯度；三个位置一起回传时是权重表的一列之和](/img/in-post/transformer-02-attention-gradient.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /transformer-token-journey-training.html 第五章第 4 节。v_j 的梯度 = 各位置的权重 P_ij × 那个位置输出收到的梯度，再相加。三个位置都收到 (1, 0, 0, 0) 时，第一维是 1.39、1.15、0.45。
</aside>

---

## 03 · 一个 token 的旅程（下）：推理线

**参数不变、又只看左边，旧 token 的 K、V 就只用算一次**

![prefill 把五个 token 一次算完只取最后位置，K、V 存进 cache；decode 每步只算新 token 的 Q、K、V 并追加](/img/in-post/transformer-02-prefill-decode-kv-cache.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /transformer-token-journey-inference.html。推理是一个循环：前向、从最后一行分数抽一个 token、接到末尾、再前向。prefill 一次算完整个 prompt，把每层的 K、V 写进 cache；之后每步 decode 只算 1 个新 token。训练、prefill、decode 是同一张结构图的三种走法。
</aside>

<!-- v -->

### 采样：同一组分数，五种做法

![同一组 16 个分数上的贪心、温度 1、温度 0.5、温度 2、top-k = 3：token 3 的概率依次是选中、0.244、0.548、0.131、0.545](/img/in-post/transformer-02-sampling-five-ways.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /transformer-token-journey-inference.html 第三章。温度除在 softmax 之前的分数上：小于 1 拉大差距，大于 1 缩小差距，趋近 0 就是贪心。top-k 把第 k 名之后的分数改成 −∞；top-p 从高到低累加概率，加够 p 就停，p = 0.5 时留 4 个。训练不需要采样，见下一页。
</aside>

<!-- v -->

### 训练为什么不需要采样：两边方向相反

![模型前向得到 16 个 logits，softmax 变成 16 个概率；推理从分布采样抽到 token 3，训练拿正确答案 3 查到概率 0.244，loss 是 1.41](/img/in-post/transformer-token-journey-inference-sampling-vs-loss.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第三章第 5 节。上段两边共用：前向得到 logits，softmax 变成概率。下段方向相反：推理是已知分布、求 token；训练是已知 token、求它的概率。训练若也先采样再看对错，会丢掉「概率高一点还是低一点」的信息，采样这一步也没有梯度。例外是预训练之后的强化学习。
</aside>

<!-- v -->

### 朴素做法：25 个位置里有 18 个是重算

![没有 KV cache 的生成：每一步都把整段序列重新前向一遍，旧 token 的位置反复重算](/img/in-post/transformer-token-journey-inference-naive-recompute.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /transformer-token-journey-inference.html 第二章、第四章第 1 节。生成是一个循环：整段序列过一次前向，从最后一个位置的分布里抽 1 个 token，接到末尾，再来一圈。聊天也是这个循环，模型在补全一份对话剧本。旧 token 的 K、V 重算出来一个数都不变，原因见后两页。
</aside>

<!-- v -->

### K、V 只由这个位置的 x 和参数决定

![位置 1 的 K、V 在追加 t3 前后各算一遍：x1、W_K、W_V 都没变，k1、v1 也没变](/img/in-post/transformer-token-journey-inference-kv-from-xi.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第四章第 2 节。k = x · W_K、v = x · W_V，别的 token 不出现在式子里。推理时参数不变，所以 x 不变，K、V 就不变。
</aside>

<!-- v -->

### causal mask 保证 x 也不变

![追加 t3：有 causal mask 时旧的三行输出不变，没有 mask 时全变](/img/in-post/transformer-token-journey-inference-causal-mask-keeps-x.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文第四章第 3 节。第 0 层的 x 来自 embedding，本来就不变；第 1 层起 x 来自上一层的输出，要靠 causal mask 挡住新 token。残差、LayerNorm、FFN 每个位置各算各的，所以能一层层推到所有层。双向模型没有这条性质。
</aside>

<!-- v -->

### cache 里存什么：每层一对 K、V

![KV cache 的结构：玩具模型 2 层 2 头，每层 K、V 形状都是 1 × 2 × 3 × 4，新 token 追加成新的一行](/img/in-post/transformer-token-journey-inference-cache-layout.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文第四章第 4 节。形状 [B, h, 已有 token 数, d_h]，只有第三个数会变。玩具模型 3 个 token 共 2 × 2 × 2 × 3 × 4 = 96 个数，每多一个 token 加 32 个。q 只在算自己那个位置的输出时用一次，不存。
</aside>

<!-- v -->

### 训练、prefill、decode：同一个前向，三种用法

| 形态 | 输入 | 有反向 | 存什么 | 瓶颈 |
|---|---|---|---|---|
| 训练 | [B, T] 全位置有用 | 是 | 激活值 | 算力 |
| prefill | [B, T] 只取最后 | 否 | K、V | 算力（TTFT） |
| decode | [B, 1] | 否 | 追加 K、V | **访存**（TPOT） |

<!-- v -->

### KV cache 的读写：prefill 写入，decode 追加一行

![d = 4 单头玩具：prefill 把 t0–t2 的 K、V 写进 cache（3 行），decode 只算 t3 一行并追加成第 4 行，q3 与 4 行 K 打分得到 out3](/img/in-post/transformer-token-journey-inference-kv-append-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /transformer-token-journey-inference.html 第四章第 5 节，原文里这张图可以逐步播放。d = 4 单头、W_V = I：prefill 送入 t0–t2，K 行 (1, 0, 2, 0)、(0, 1, 0, 2)、(1, 1, 1, 1)，V = x 写进 cache（3 × 4），3 × 3 打分表遮 3 格，输出 (1, 0, 1, 0)、(0.12, 0.88, 0.12, 0.88)、(0.73, 0.73, 0.27, 0.27)。decode 送入 t3 = (0, 1, 1, 0)：q3 = (1, 1, 1, 0)，k3 = (0, 1, 1, 1)，v3 = (0, 1, 1, 0)，torch.cat 追加成第 4 行（4 × 4），旧行不动；q3 · K = (3, 1, 3, 2)，除以 2 后 softmax 得 (0.336, 0.124, 0.336, 0.204)，out3 = (0.67, 0.66, 0.54, 0.12)。不用 cache 要算 4 × 4 表、遮 6 格，其中 3 行 prefill 已算过。真实形状：玩具模型每层 [1, 2, 3, 4] → [1, 2, 4, 4]；GPT-2 small 12 层 × 12 头 × 64 维。
</aside>

<!-- v -->

### 时间花在哪：prefill 算得多，decode 读得多

![GPT-2 small 在 A100 上按峰值粗算：decode 1 个请求计算 0.0008 ms、读权重 0.12 ms；32 个请求拼在一起读写 KV 0.604 ms；prefill 1,024 个 token 计算 0.82 ms](/img/in-post/transformer-02-decode-time-breakdown.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第六章第 2、3 节。权重不管算几个 token 都要全部读一遍。拼 batch 能摊薄读权重，不能摊薄 KV：每个请求读自己的 cache。按峰值粗算，不是实测延迟。
</aside>

<!-- v -->

### 同一张结构图的三种走法

![训练的前向、prefill、decode 第 1 步在每个方框上的形状：差别集中在位置 embedding 的行号和 attention 里 K、V 的读写](/img/in-post/transformer-02-three-passes-on-structure.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
玩具模型 d = 8、2 头、V = 16。三种走法经过同样的方框、同一份参数。decode 的位置 embedding 只取 1 行，行号 = cache 里已有的 token 数；Q 只有 1 行，K、V 是 cache 里的历史加新算的 1 行，打分表 1 × 4，没有要遮的格子。prefill 的前 2 行 logits 不用。
</aside>

<!-- v -->

### attention 里各算了哪些格子

**KV cache 省掉的是旧 token 的 Q、K、V 和打分表里它们的行**

![训练的前向、prefill、有 KV cache 的 decode、没有 KV cache 的 decode 在 attention 里各算了哪些格子](/img/in-post/transformer-02-attention-cells-four-passes.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
玩具模型第 0 层第 0 个头。训练 5 × 5 遮 10 格，全部留作激活值；prefill 3 × 3 遮 3 格，K、V 写进 cache；有 cache 的 decode 只算 1 行，打分表 1 × 4；没有 cache 时 4 个 token 全部重算，其中 3 行 prefill 已经算过。生成 k 个 token 累计前向的位置数：没有 cache 是 kT + k(k − 1)/2，有 cache 是 T + k；T = 256、k = 768 时是 491,136 对 1,024。
</aside>

<!-- v -->

### 显存里留着什么：训练和推理各有哪些

**训练多出留到反向的激活值、梯度和优化器状态；推理只多出 KV cache**

![显存里留着什么：训练的一步与推理的一个请求，按整个进程、一个请求、一步之内分三行，方块高度按 GiB 画（Llama-3-8B、上下文 8K）](/img/in-post/transformer-02-memory-objects-train-vs-infer.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文 /transformer-token-journey-inference.html 第四章 4.1。按活多久分三行，方块高度按 GiB 画，数字是 Llama-3-8B、上下文 8K：整个进程里，训练有参数 15 GiB 和优化器状态 90 GiB，推理只有只读的参数 15 GiB；一个请求的生成过程里，只有推理的 KV cache，一个 8K 的请求 1 GiB，它是唯一跨步留下来的中间量；一步之内，两边都有激活值，训练要留到反向，41 GiB，推理下一层用完就释放，约 0.7 GiB。
</aside>

<!-- v -->

### 显存：训练每步涨落，推理只涨不落

**训练看一步里的峰值，推理看同时在生成的 token 总数**

![显存随时间的变化（示意）：训练连续三步的锯齿，一次请求里 KV cache 一级级上涨](/img/in-post/transformer-02-memory-over-time.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
示意图，不按比例。Llama-3-8B、上下文 8K：训练的一步（B = 1）参数 15 GiB、梯度 30 GiB、优化器状态 90 GiB、激活值 41 GiB。梯度和激活值不同时占满，峰值在前向结束时，约 146 GiB；推理一个 8K 的请求 KV cache 1 GiB，48 个这样的请求 48 GiB。
</aside>

<!-- v -->

### 数字

- 有 / 无 KV cache 输出逐 token **一致**；prompt 256 生成 256 快约 **4 倍**
- 代价：Llama-3-8B **128 KiB / token** = 32 层 × 2 × 8 个 KV 头 × 128 × 2 B
- KV cache 不存 Q——旧 token 的 Q 用过即弃
- 序列到上下文上限后裁掉最左边的 token：位置全变，KV cache 整体作废
- AdamW 第 1 步：每个参数的改动 ≈ lr，与梯度大小无关
- 训练 Llama-3-8B、T = 8192：激活约 **41 GiB**（朴素 attention 表再 +128 GiB），参数才 15 GiB

<aside class="notes" markdown="1">
加速比：256 + 256 时无 cache 前向 98,176 个位置、有 cache 512 个，差 192 倍，实测 4.2 倍——模型小，每次调用的固定开销占大头。同一次运行里生成 16 / 64 / 256 / 768 个是 2.6 / 3.1 / 4.2 / 9.1 倍：生成越长越大；也跟机器和线程数有关，重跑几遍 256 + 256 在 3.8～5.9 倍之间。有 cache 的耗时接近线性：每步 decode 从 0.69 ms 涨到 0.84 ms，其中 0.06 ms 是 torch.cat 每步复制整份 cache，推理引擎预先分配显存块、不复制。
KV cache 做小：GQA 让 4 个 Q 头共用一组 K、V，每 token 从 512 KiB 降到 128 KiB；MLA 把每个 token 的 K、V 一起压成一个低维向量再存。
裁左边：玩具模型上限 8，第 9 个 token 进来时留下的 7 个 token 位置各减 1，第 0 层 K 最大相差 0.1633，和 K 本身一样大；之后每步都要重算 8 个 token。
decode 拼 batch：GPT-2 small 在 A100 上按峰值粗算，B 从 1 到 32，读权重仍约 0.12 ms，计算从 0.0008 ms 增到 0.026 ms。每个请求步末长度是 1,024 时，读历史 KV 加写新增 KV 从 0.019 ms 增到 0.604 ms：权重能摊，KV 随请求数增长。prefill 从空缓存写入 1,024 个 token 的 KV 约 0.019 ms。这些不是实测延迟。
</aside>

---

## 04 · 手搓 GPT（上）：nanoGPT model.py 逐行

**结构本身不到 90 行；对拍 HF GPT-2 相对差 9e-5**

```python
class Block(nn.Module):
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))   # pre-norm：先 norm 再子层，残差直连
        x = x + self.mlp(self.ln_2(x))
        return x

# CausalSelfAttention.forward 的骨架
q, k, v = self.c_attn(x).split(self.n_embd, dim=2)          # 一次 GEMM 算 QKV
k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # 头换到第 1 维
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # 融合 kernel
y = y.transpose(1, 2).contiguous().view(B, T, C)              # 拼回去
```

<aside class="notes" markdown="1">
原文 /nanogpt-model-py-line-by-line.html。`wte.weight` = `lm_head.weight` 共享省 31% 参数；所有权重 $$\mathcal N(0, 0.02^2)$$，写回残差流的 c_proj 再除 √(2L)（L = 12 时标准差 0.0041）；forward 传 targets 算全部位置，不传只算最后一个位置的 lm_head（省 99.9%）。
结论原文：330 行、6 个类，结构本身（LayerNorm、CausalSelfAttention、MLP、Block）**不到 90 行**；与 HF GPT-2 对拍相对差 $$9 \times 10^{-5}$$。
</aside>

<!-- v -->

### 每个类落在结构的哪个方框

| 类 | 行数 | 实现的是 |
|---|---|---|
| `LayerNorm` | 10 | 可选 bias（GPT-2 有、Llama 无） |
| `CausalSelfAttention` | 48 | `c_attn` 一次算 QKV · 拆头 · SDPA · `c_proj` |
| `MLP` | 15 | 768 → 3072 → GELU → 768 |
| `Block` | 13 | 上面两行 pre-norm |
| `GPT` | 213 | 拼结构、共享权重、初始化、`generate`、`from_pretrained`、`configure_optimizers`、`estimate_mfu` |

<!-- v -->

### 拼回去为什么要 contiguous

![transpose 之后内存为什么不连续：读的顺序变了，内存没有动；contiguous 拷贝一份之后 view 才能读成每个 token 一行](/img/in-post/transformer-03-transpose-contiguous.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nanogpt-model-py-line-by-line.html 第五章第 4 节。2 个头、2 个 token、每头 2 个数。transpose 不搬数据，token 0 要的 0 1 和 4 5 中间隔着 token 1 的 2 3，view 报错；contiguous 按新顺序拷贝成 0 1 4 5 2 3 6 7。
</aside>

<!-- v -->

### wte 和 lm_head 是同一张表

![两个名字共用一张权重表：wte 用编号取一行，lm_head 拿最后的向量和 12 行各做一次点积](/img/in-post/transformer-03-tied-weight.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nanogpt-model-py-line-by-line.html 第七章第 2 节。玩具词表 12 个词。wte 查表：编号 1 → cat 那一行；lm_head 打分：sat 位置最后的向量和每行点积，on 得 3.25 最高。两种用法的梯度加进同一个 .grad，优化器只更新一次。GPT-2 small 省 3860 万参数。
</aside>

<!-- v -->

### 写回残差流的权重，初始化时再缩小一次

![初始化缩放前后的残差流大小：不缩放时 6、12、24 层最后是 1.05、1.51、2.18，缩放后都在 0.3 附近](/img/in-post/transformer-03-residual-std.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nanogpt-model-py-line-by-line.html 第七章第 3.2 小节。宽度 768、随机初始化、不训练，量每一层之后残差流的标准差。c_proj 用 0.02 / √(2L)：两种做法里残差流都逐层变大，差别在终点——不缩放时层越多终点越高，缩放后 6、12、24 层都停在 0.3 附近。12 层时 1.51 对 0.29，约 5 倍，和 √24 ≈ 4.9 对得上。
</aside>

<!-- v -->

### forward 的两个分支：训练算全部，推理算最后一行

![训练和推理各算哪几行分数：训练时三个位置都算，平均 loss 0.70；推理时只算 sat 那一行](/img/in-post/transformer-03-lm-head-rows.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nanogpt-model-py-line-by-line.html 第八章。输入 The cat sat，用 01 的玩具权重。训练：正确答案 cat、sat、on，loss 0.58、0.78、0.75，平均 0.70。推理：前两行预测的词 prompt 里已经有了。T = 1024 时 lm_head 全算是 79 GFLOPs，只算一行省 99.9%。
</aside>

<!-- v -->

### generate 一圈：温度与 top-k 手算

![温度与 top-k 手算：分数除以 0.5，第 2 名之后改成负无穷，softmax 得 0.88 和 0.12，按概率抽一个](/img/in-post/transformer-03-generate-temperature-topk.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nanogpt-model-py-line-by-line.html 第九章第 2 节。(2, 1, 0.5, 0, −1) ÷ 0.5 = (4, 2, 1, 0, −2)；top_k = 2 的门槛是 2；softmax 只在前两个之间分配。温度 1、不截断时第一个词是 0.56。
</aside>

<!-- v -->

### generate：裁窗口、整段重算、只取最后位置采样

![nanoGPT generate 自回归循环的终态（block_size = 4、prompt 3 个 token、生成 3 个）](/img/in-post/nanogpt-model-py-line-by-line-generate-loop-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nanogpt-model-py-line-by-line.html 第九章，原文里这张图可以逐步播放。缩小为 block_size = 4（GPT-2 是 1024）、prompt 3 个 token、生成 3 个。每轮：idx_cond 超过 4 个只留最后 4 个（第 3 轮 idx 长 5，裁掉最早的一个，窗口里的位置从 pos 0 重新编号）；self(idx_cond) 对整个窗口重新前向，三轮算 3 + 4 + 4 = 11 个位置（没有 KV cache）；只取最后位置的 logits，τ = 1、top-k = 2 → (0.73, 0.27, 0, 0, 0)，multinomial 抽一个；torch.cat 接到末尾。logits 是示意值，三轮相同，抽中哪个也是示意。源码 nanoGPT 93a43d9a5c model.py 第 305–330 行。
</aside>

<!-- v -->


### 要点

- Llama 相对 GPT-2 只改五处：RMSNorm、RoPE、SwiGLU、GQA、去 bias（lm_head 不共享）
- 三个独立 Linear 与一个 `c_attn` 数学等价，合并只为一次 GEMM

---

## 05 · 手搓 GPT（下）：train.py 与训一个会续写的模型

**0.8M 参数、2000 步，val loss 从 4.17 降到 1.92；加层几乎没有用，因为训练量不够**

![只改层数在 shakespeare_char 上训 2000 步的 loss：2、4、8 层的曲线几乎重合，step 2000 的 val loss 是 1.926、1.919、1.910](/img/in-post/transformer-04-shakespeare-loss-by-depth.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /nanogpt-train-py-and-training-a-model-that-writes.html。默认配置每次迭代 40 × 12 × 1024 = 491,520 token；8 卡时每卡累积 5 次。莎士比亚实跑用 config/train_shakespeare_char.py：每次迭代 1 个 micro-batch，768 token，warmup 100 步。
结论原文：1.1 MB 莎士比亚、0.8M 参数、2000 步，val loss 从 **ln 65 = 4.17** 降到 1.92，8 核 CPU 上 75 秒。每步耗时 13.6 / 25.1 / 45.3 ms：层是串行的，耗时大致线性。2000 步只把训练集看了 1.5 遍，限制 loss 的是训练量，不是模型大小；每种层数只训了一次，0.016 的差距不能说明 8 层更好。
</aside>

<!-- v -->

### 最小的训练循环：五步

1. 取一个 batch：`x`，和右移一位的 `y`
2. 前向，算 loss
3. 反向：算出每个参数的梯度，加进 `.grad`
4. 更新：优化器按 `.grad` 改参数
5. 清零：`zero_grad`，否则下一步的梯度会混进来

<aside class="notes" markdown="1">
原文 /nanogpt-train-py-and-training-a-model-that-writes.html 第三章，完整脚本 31 行，CPU 上约 10 秒，loss 4.16 → 2.40。train.py 的其余代码都是在这五步上加东西：学习率、评估、梯度累积与裁剪、checkpoint、低精度、compile、DDP。
</aside>

<!-- v -->

### 训练循环每一步在做什么

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 170}}}%%
flowchart LR
    LR["设 lr<br/>warmup + cosine"] --> EV["到点评估<br/>存 checkpoint 六样"] --> ACC["k 个 micro-batch<br/>loss ÷ k 累积"] --> CL["unscale<br/>+ 梯度裁剪"] --> ST["optimizer.step()<br/>zero_grad()"] --> LR
```

<!-- v -->

### get_batch：随机起点、右移一位、stack 成 [B, T]

![get_batch 随机切窗口、右移一位造 y、stack 成 [B, T]（缩小为 10 个 token、block_size = 4、batch_size = 2）](/img/in-post/nanogpt-train-py-and-training-a-model-that-writes-get-batch-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nanogpt-train-py-and-training-a-model-that-writes.html 第五章，原文里这张图可以逐步播放。First Citi = [18, 47, 56, 57, 58, 1, 15, 47, 58, 47]，block_size = 4，randint 上限 10 − 4 = 6（不含）：起点 2 得 x = [56, 57, 58, 1]（rst␣）、y = [57, 58, 1, 15]（st␣C）；起点 5（示意的边界）得 x = [1, 15, 47, 58]、y = [15, 47, 58, 47]，y 正好用到最后一个元素。stack 成两个 [2, 4] 连续张量，8 个位置各有一个目标。真实规模：batch 12、block 64，train.bin 1,003,854 个 token。
取法两种：随机起点（nanoGPT，每步独立抽 B 个起点，段可重叠，没有 epoch）和顺序切段（不重叠，约 N / (B × T) 步一遍，通常切好后打乱）；段相不相邻对模型的计算没有区别。
微调的样本长短不一：右边补 pad，目标写 F.cross_entropy 的 ignore_index（默认 −100，nanoGPT 的 model.py 用 −1），不算 loss；预训练每段切满，不用补。
</aside>

<!-- v -->

### 微调时的 padding：补出来的位置不算 loss

![padding 后哪些位置算 loss：短样本补 2 个 pad，目标补 −100，loss 是 8 个位置的平均](/img/in-post/transformer-04-padding-loss.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nanogpt-train-py-and-training-a-model-that-writes.html 第五章第 4 节。补在右边，causal mask 让前面的位置读不到 pad。目标写 ignore_index：PyTorch 默认 −100，nanoGPT 的 model.py 用 −1。
</aside>

<!-- v -->

### 评估为什么要取 200 个 batch

![单个 batch 与 200 个 batch 平均的抖动：单个在 2.27 到 2.42 之间跳，200 个平均相差不超过 0.01](/img/in-post/transformer-04-eval-noise.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nanogpt-train-py-and-training-a-model-that-writes.html 第七章第 2 节。第三章训练好的小模型，参数不动。单个 batch 的抖动 0.15，会盖过每 100 步的进步；estimate_loss 在训练集和验证集上各取 eval_iters 个求平均。
</aside>

<!-- v -->

### 一次迭代：梯度累积、预取、DDP 同步、裁剪、更新

![一次迭代里梯度累积、预取、DDP 同步、裁剪与更新（缩小为 2 个 micro-batch、两个参数张量）](/img/in-post/nanogpt-train-py-and-training-a-model-that-writes-grad-accum-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nanogpt-train-py-and-training-a-model-that-writes.html 第十一章第 7 节，原文里这张图可以逐步播放。gradient_accumulation_steps 缩小为 2，iter_num 999 的 lr = 6e-4 × 1000 / 2001 = 3.0e-4。micro 0：同步标志 False，前向 X0、loss ÷ 2，预取 X1 在 backward 之前，.grad 得 (2, 0)、(0, 3)，不 all-reduce；micro 1：标志 True，预取 X2，.grad 累加成 (3, 0)、(0, 4)，DDP 只在这里 all-reduce。unscale_ 在 fp32 / bf16 下空操作，总范数 5 > 1，乘 0.2 得 (0.6, 0)、(0, 0.8)；step / update 后 zero_grad(set_to_none=True)，iter_num 变 1000。真实默认 40 个 micro-batch × 12 × 1024 ≈ 49 万 token，第二章的训练只有 1 个 micro-batch，768 token。
</aside>

<!-- v -->

### GradScaler：别让小梯度变成 0

![小梯度在 fp16 里变成 0，放大 65536 倍后保住，更新前再除回来](/img/in-post/transformer-04-gradscaler.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nanogpt-train-py-and-training-a-model-that-writes.html 第十一章第 3.3 小节。fp16 最小正数约 6e-8，1e-8 的梯度变成 0；loss 乘 65536，梯度跟着放大成 6.6e-4；更新前用 fp32 除回来。bf16 和 fp32 能表示的小数差不多小，不需要它。
</aside>

<!-- v -->

### DDP：两张卡怎样平均梯度

![两张卡怎样平均梯度：梯度不同，all-reduce 后都是平均值，更新后参数仍然相同](/img/in-post/transformer-04-ddp-allreduce.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nanogpt-train-py-and-training-a-model-that-writes.html 第十一章第 6 节。每张卡一份完整模型、不同的 batch；all-reduce 把梯度求平均；同一份梯度更新，各卡参数始终相同。图里用 SGD、学习率 0.1 方便手算。
</aside>

<!-- v -->

### 要点

- `get_batch`：`memmap` + 随机窗口 + `stack`，`y` 是 `x` 右移一位，没有 epoch
- 累积时 loss 要除以 k：不除，SGD 下等于学习率放大 k 倍，AdamW 下总范数大 k 倍、会被误裁；DDP 只在最后一个 micro-batch 同步
- checkpoint 六样：`model`、`optimizer`、`model_args`、`iter_num`、`best_val_loss`、`config`；续训若不读回优化器状态，前几百步会抖

<!-- v -->

### nanoGPT 的后继者 nanochat 换掉了什么

| 部件 | nanoGPT | nanochat |
|---|---|---|
| 位置 | 位置表 | RoPE |
| 归一化 | LayerNorm | RMSNorm，无参数；Q、K 也归一化 |
| FFN 激活 | GELU | relu² |
| 优化器 | AdamW | block 里的矩阵用 Muon |
| 训练之后 | 没有 | 问答微调、强化学习、聊天 |

**骨架没变，换的是部件**

<aside class="notes" markdown="1">
原文 /nanogpt-train-py-and-training-a-model-that-writes.html 第十二章第 2 节。nanoGPT 的 README 从 2025 年 11 月起写明已由 nanochat 接替。对照的是 nanochat 提交 92d63d4（2026-07-03）。仍以 nanoGPT 为主线：结构就是 01 讲的 GPT-2，能装入原版权重与 HuggingFace 对拍，一个文件 330 行。
</aside>

---

## 06 · 打开训好的 GPT-2：每一层在做什么

**单独关一个头几乎没有影响，关掉一整类就不能用**

| 改动 | 平均 loss |
|---|---:|
| 不改动 | 3.58 |
| 每个位置用同一个位置向量 | 7.64 |
| 关掉全部 attention / 全部 FFN | 6.76 / 7.80 |
| 去掉所有残差相加 | 12.82 |
| 去掉所有 LayerNorm | 数值溢出 |

<aside class="notes" markdown="1">
原文 /inside-a-trained-gpt2-heads-layers-and-ablation.html 第六章。GPT-2 small，WikiText-2 验证集 50 段、每段 256 个 token。在词表里乱猜是 10.82。这里测的是训好之后拿掉，不是从头就不要。关掉的做法是换成另外 50 段文本上的平均输出；144 个头各关一次，只有 24 个让 loss 增加超过 0.01，最大 0.115。
</aside>

<!-- v -->

### 144 个头各在看谁

![GPT-2 small 的 144 个头在 50 段文本上的四种平均权重](/img/in-post/inside-a-trained-gpt2-heads-layers-and-ablation-head-grids.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文 /inside-a-trained-gpt2-heads-layers-and-ablation.html 第三章。L4H11 有 0.994 的权重看前一个 token。68 个头把一半以上的权重放在第 0 个 token 上：softmax 每行必须加到 1，没有要找的内容时要有地方放（attention sink）。
</aside>

<!-- v -->

### 答案从第几层开始出现

![四句话在第 0 到 12 站各自概率最高的 token](/img/in-post/inside-a-trained-gpt2-heads-layers-and-ablation-lens-top1.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /inside-a-trained-gpt2-heads-layers-and-ablation.html 第四章。把每一层之后的残差流直接接上 ln_f 和 lm_head。先出现同类的词（London、baseball），最早第 8 站才排到最终答案。50 段文本平均，loss 从第 1 站的 11.59 逐站降到 3.58。
</aside>

<!-- v -->

### 照抄前文：两层的头怎样配合

![两个头前后配合：第 4 层的头让每个位置记下前一个 token，第 5 层的头据此找到上一次出现之后的那个 token](/img/in-post/inside-a-trained-gpt2-heads-layers-and-ablation-induction-two-heads.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /inside-a-trained-gpt2-heads-layers-and-ablation.html 第五章。50 个随机 token 重复两遍，第一遍 loss 13.18，第二遍 0.49。关掉 L4H11，五个 induction head 的得分从 0.83～0.93 降到 0.49～0.83；关掉别的头几乎不变。五个 induction head 一起关掉，第二遍 loss 升到 9.33，普通文本只增加 0.07。
</aside>

<!-- v -->

### 每次只关一层

![每次关掉一层里的一个子层，loss 增加多少](/img/in-post/inside-a-trained-gpt2-heads-layers-and-ablation-ablate-layers.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /inside-a-trained-gpt2-heads-layers-and-ablation.html 第六章第 3 节。第 0 层的 FFN 例外，+3.37：后面所有的层读到的都是经它加工过的向量。12 层 attention 每次关一层，增加量加起来 0.74，一起关是 3.18。
</aside>

<!-- v -->

### 一条知识走哪条路

![切断不同的层之后 basketball 的概率](/img/in-post/inside-a-trained-gpt2-heads-layers-and-ablation-fact-cuts.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /inside-a-trained-gpt2-heads-layers-and-ablation.html 第七章。Michael Jordan plays the sport of。左边 Michael 在第 0 个位置，切断它也拿走了存放多余权重的地方，结果不能信；右边句首加 endoftext 后：凑齐主语主要靠第 0 层，FFN 在前几层，搬运从第 9 层开始。对照：最后一个 token 看不到 plays、the、sport，切 8～10、9～11 层概率仍在 0.5 左右。只试了两句话，Eiffel Tower 那句的 FFN 一步分不清是不是第 0 层 FFN 的普遍作用。
</aside>

<!-- v -->

### 要点

- 只看权重会猜错：权重高不等于重要
- 关掉没变化不等于没用：可能有别的部件补上，也可能测的输入用不到它
- 每次改动都要配对照：做同样的改动，但不碰想研究的东西

---

## 贯穿六篇的几条线

| 线 | 出现的篇 | 一句话 |
|---|---|---|
| 形状 | 01、02、04、06 | 残差流从头到尾都是 [T, d]，所以能叠几十层，也能在任何一层接上 lm_head |
| causal mask | 01、02、03、06 | 只看左边：训练一次得到 T 个信号，推理不用重算旧 token |
| 残差流 | 01、04、06 | 子层只往上加修正量：深了也能训，单独关掉一层影响很小 |
| 参数、算量、显存 | 01–05 | 都能从形状推出来：1.24 亿参数、每 token 855M FLOPs、每 token 128 KiB cache |
| 对拍 | 01–06 | 每写一步，都和 PyTorch、HuggingFace 或一次真实训练核对 |

<aside class="notes" markdown="1">
总结篇 /transformer-principles-series-recap-and-self-test.html 第三章。1.24 亿参数和 855M FLOPs 是 GPT-2 small，128 KiB 是 Llama-3-8B。
</aside>

---

## 常见误区

- 「参数主要在 attention 里」：FFN 占一层的 2/3
- 「有了 mask 就不用位置编码」：mask 只说谁在左边，不说隔几个
- 「推理就是训练的前向」：decode 每步只送 1 个 token，慢在读权重
- 「加深总是更好」：只训 2000 步时，2、4、8 层的 loss 只差 0.016
- 「权重高的 token 就重要」：很多头把多余的权重放在第 0 个 token 上
{: .fragments}

<aside class="notes" markdown="1">
总结篇 /transformer-principles-series-recap-and-self-test.html 第四章，每条都有出处。
</aside>

---

## 下一步

- **原文**：总纲 [/transformer-and-llm-structure-implementation-and-evolution.html](/transformer-and-llm-structure-implementation-and-evolution.html) · 总结与通关自测 [/transformer-principles-series-recap-and-self-test.html](/transformer-principles-series-recap-and-self-test.html)
- **配套代码**：[ai-learning-labs/transformer-and-llm](https://github.com/arganzheng/ai-learning-labs/tree/main/transformer-and-llm)，CPU 可跑
- **动手**：训一个会续写的小 GPT，把层数改成 2 和 8 再各训一次
- **往后读**：[现代 LLM 结构](/llm-architecture-evolution-roadmap-from-gpt2.html)逐个讲 Llama 之后换了哪些部件、为什么换

<aside class="notes" markdown="1">
收尾，留时间提问。
</aside>
