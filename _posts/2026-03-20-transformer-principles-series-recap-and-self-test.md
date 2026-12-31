---
layout: post
series: transformer-and-llm
title: "Transformer 原理与实现（07）：系列总结与通关自测"
subtitle: "Transformer Principles and Implementation: Series Recap and Self-Test"
tags: [Transformer, LLM, AI, AI-Infra]
catalog: true
date: 2026-03-20 20:00:00
updated: 2026-12-30
---

六篇正文沿着一条线，从静态结构走到一个训得出来的 GPT，再打开训好的模型看里面：[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)把 GPT-2 small 的每个方框打开，用 $$d = 4$$、3 个 token 的例子手算 attention；[《一个 token 的旅程（上）》](/transformer-token-journey-training.html)让数据流过这些方框，走完训练的一步，解释一次前向怎么得到 $$T$$ 个训练信号；[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)讲推理，解释 KV cache，并对照训练、prefill 与 decode 三种形态；[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)把前三篇的图落到 nanoGPT `model.py` 的 330 行，并与 HuggingFace GPT-2 对拍；[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)先用三条命令把 0.8M 参数的模型训到能续写莎士比亚，再写一个 31 行的最小训练循环，逐块读 `train.py` 在它上面加了什么，再改层数看后果；[《打开训好的 GPT-2》](/inside-a-trained-gpt2-heads-layers-and-ablation.html)看训好的 GPT-2 small 里每一层、每个头在做什么，再逐个关掉。六篇合起来，是[《Transformer 原理与实现：从论文到手搓 GPT-2》](/transformer-and-llm-structure-implementation-and-evolution.html)总纲里那条「图 → 数据流 → 代码 → 训练 → 看内部」的路径。

本文不讲新内容，做三件事：把六篇压成一张表与六段回顾，把贯穿六篇的几条线拎出来，再给一套通关自测。各篇末尾的自测检验的是「这一篇读懂了没有」，这里检验的是「六篇能不能连起来用」：拿到一个 `config.json` 能不能数出参数、画出形状；拿到一段公式能不能指出它在 `model.py` 的哪一行；拿到一份训练日志能不能判断它正不正常。

> **读完这六篇，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是「读过」还是「掌握」了？[^q2]**

## 一、总览：系列回答的问题与主线

系列的主张是：**Transformer 的每个部件都能手算、都能在代码里找到那一行、都能训出来验证**。一个 decoder-only 模型只有六种部件，从头到尾每个方框的输入输出都是 $$[T, d]$$；只有 attention 让 token 之间交流。同一套结构在训练时一次前向算 $$T$$ 个位置、推理时先 prefill 再逐个 decode；nanoGPT 用不到 90 行写出结构本身，再用一个训练循环把它从 $$\ln V$$ 训下来。每一步都先用小例子手算，再用 PyTorch、HuggingFace 或一次真实训练核对。

| 篇 | 回答的问题 | 一句话结论 | 必记 |
|---|---|---|---|
| [01 Transformer 长什么样](/transformer-architecture-from-a-sentence-to-the-next-token.html) | 编号要经过哪些运算才变成下一个 token 的概率分布？少了其中一个部件会怎样？ | 六种部件，只有 attention 让 token 交流，知识主要从 FFN 的参数里取；GPT 去掉 encoder 与 cross-attention，参考内容拼进输入 | $$\text{softmax}(QK^\top/\sqrt d + M)V$$<br/>打分沿特征维求和、加权沿 token 维求和<br/>FFN 占一层 2/3（4.72M 对 2.36M）<br/>GPT-2 small 124,439,808 个参数 |
| [02 一个 token 的旅程（上）](/transformer-token-journey-training.html) | 为什么一次前向有 $$T$$ 个训练信号？每个参数往哪边改、改多少？ | 一次前向本来就有 $$T$$ 行预测，causal mask 让每一行都没看到答案，于是各出一个 loss；反向给方向，AdamW 定大小 | 随机初始化 loss ≈ $$\ln V$$<br/>AdamW 第 1 步改动 ≈ 学习率<br/>Llama-3-8B 8K 训练激活约 41 GiB（不含 $$[h, T, T]$$ 表） |
| [03 一个 token 的旅程（下）](/transformer-token-journey-inference.html) | 推理时为什么前面的 token 不用重算？ | 旧 token 的 K、V 不随新 token 变，算一次存进 KV cache | decode 一步读权重 0.12 ms、计算 0.0008 ms（GPT-2 small、A100，峰值粗算）<br/>步末 1,024 token 时，KV 读写：B=1 约 0.019 ms，B=32 约 0.604 ms<br/>KV cache 128 KiB / token |
| [04 手搓 GPT（上）](/nanogpt-model-py-line-by-line.html) | 能加载 GPT-2 权重、能训能生成的 Transformer 最少写哪些东西？ | 结构不到 90 行；`GPT` 类其余部分是周边；与 HF 对拍相对差 $$9 \times 10^{-5}$$ | `c_attn` 一次算 QKV<br/>`c_proj` 初始化除 $$\sqrt{2L}$$（$$L = 12$$ 时 0.0041）<br/>推理只算最后位置的 lm_head（省 99.9%）<br/>每 token 855M FLOPs（前向 + 反向） |
| [05 手搓 GPT（下）](/nanogpt-train-py-and-training-a-model-that-writes.html) | 1.1 MB 文本到会续写的模型，每一步代码在哪、为什么那样写？层数从 4 改到 2 或 8，loss 和速度怎样？ | 参数与每步耗时随层数线性增长；训练量不够时，加层几乎不降 loss | 每次迭代 491,520 token<br/>val loss 4.17 → 1.92（0.8M 参数、2000 步）<br/>2 / 4 / 8 层 val 1.926 / 1.919 / 1.910 |
| [06 打开训好的 GPT-2](/inside-a-trained-gpt2-heads-layers-and-ablation.html) | 训好的模型里每一层、每个头在做什么？关掉一个会差多少？ | 少数头分工明确；单独关一个头或一层，loss 几乎不变，关掉一整类就不能用；改动要配对照 | L4H11 看前一个 token：0.994<br/>68 / 144 个头主要看第 0 个 token<br/>关掉全部 attention / FFN：loss 3.58 → 6.76 / 7.80<br/>关掉五个 induction head：重复序列 0.49 → 9.33 |

Table: 六篇正文的问题、结论与必记

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：核心问题、结论、必记、常见误解 |
| 三 | 贯穿六篇的几条线：代码线、形状线、两种形态、算账线 |
| 四 | 常见误区表 |
| 五 | 通关自测：A 判断与计算 11 题、B 跨篇综合 6 题、C 面试题 8 题、D 掌握判据 |
| 六 | 下一步：本系列不讲什么、去哪里读 |

Table: 本文的章节安排

## 二、逐篇回顾

### 1. 第一篇：Transformer 长什么样：从一句话到下一个 token

**核心问题**：GPT-2 里，一个 token 的编号要经过哪些运算，才变成下一个 token 的概率分布？少了其中任何一个部件会怎样？

**结论**：编号经过六种部件：

1. token embedding 查表，把编号变成 768 维向量（等价于 one-hot 乘矩阵，不算矩阵乘的 FLOPs）。
2. attention：query 与所有 key 打分、除 $$\sqrt{d}$$ 防 softmax 饱和、causal mask 禁止看未来、softmax 得权重、加权求和 value；它是**唯一让 token 之间交流的地方**。多头是把投影结果切成 $$h$$ 段、每段单独做 softmax，换成了一个不同的函数，但打分与加权的 FLOPs 不变，只多一个 $$W_O$$。
3. 位置 embedding：attention 是集合运算，打乱输入顺序只会让输出跟着换位置，所以位置必须显式给——GPT-2 加一张 1024 行的位置表，Llama 用 RoPE 在打分前按位置旋转 $$q$$、$$k$$，分数只依赖位置差。
4. FFN：token 的向量取得知识的主要地方。attention 只能搬运输入里已有的信息，训练时学到的知识主要存在 FFN 的参数里，向量与 key（$$W_1$$ 的列）对上时，value（$$W_2$$ 的行）就加进向量。做法是逐 token「放大到 $$4d$$ → GELU → 压回」，同时提供非线性，占一层参数的 2/3。
5. 残差 + LayerNorm：残差流让 24 次修正训得动，LayerNorm 让每个子层看到同一尺度的输入；pre-norm 的主干只有一连串「+」，代价是末尾多一次 `ln_f`。
6. lm_head：与 embedding 表共享权重，第 $$v$$ 个词的 logit 就是最后的向量与 embedding 表第 $$v$$ 行的内积。

这个结构的来历：[原始 Transformer](https://arxiv.org/html/1706.03762v4) 是为机器翻译设计的 encoder-decoder（base 配置各 6 层、$$d_{\text{model}} = 512$$、8 头、$$d_{\text{ff}} = 2048$$）：encoder 用不加 mask 的双向 self-attention 读源句，decoder 用 causal self-attention 生成目标句，并通过 cross-attention（Q 来自 decoder，K、V 来自 encoder 输出）读源句。GPT-2 去掉 encoder，cross-attention 随之消失，要参考的内容直接拼进输入，由 causal self-attention 读取；LayerNorm 也从子层之后挪到子层之前（pre-norm）。

encoder-only（BERT）、decoder-only（GPT）、encoder-decoder（T5 / BART）是三条路线；decoder-only 成为主流有几种常见解释（训练目标与生成方式一致、所有任务共用一个输入接口），不是定论。

**必记**：

- $$\text{Attention}(Q, K, V) = \text{softmax}(QK^\top/\sqrt d + M)V$$；打分 $$S_{ij} = \sum_c Q_{ic} K_{jc}$$ 沿特征维求和，加权 $$\text{out}_{ic} = \sum_j P_{ij} V_{jc}$$ 沿 token 维求和——token 之间的信息在第二次求和里传递。
- $$d = 4$$、$$T = 3$$ 的手算：t2 的权重 $$(0.27, 0.27, 0.45)$$，输出 $$(0.73, 0.73, 0.27, 0.27)$$，与 PyTorch 对拍差 $$6 \times 10^{-8}$$。切成两个 $$d_h = 2$$ 的头时，t2 在头 0 上的权重是 $$(0.25, 0.25, 0.50)$$、在头 1 上是 $$(1/3, 1/3, 1/3)$$，拼起来 $$(0.75, 0.75, 0.33, 0.33)$$，与单头结果不同。
- 随机 $$q \cdot k$$ 的标准差 $$= \sqrt d$$（$$d = 128$$ 时 11.3）；分数差 10 时 softmax 是 $$(0.99995, 0.00005)$$、梯度约 0.00005，除以 $$\sqrt{128}$$ 后是 $$(0.71, 0.29)$$、梯度 0.21。
- LayerNorm 手算：$$(2, 4, 4, 6) \to (-1.41, 0, 0, 1.41)$$，均值与方差沿 $$d$$ 那一维算，每个 token 各算各的。
- GPT-2 small：12 层 × 7.09M + embedding 38.6M + 位置表 0.79M + `ln_f` 1,536 = 124,439,808；FFN 占一层 66.6%、embedding 占总量 31.6%；每层 attention 四个矩阵合计 2,362,368。
- GPT-2 真实的头：第 4 层第 11 头看上一个词、第 3 头大多在看 cat（it 那一行 0.84）。

**常见误解**：「参数主要在 attention 里」（FFN 是 2/3，attention 的打分、softmax、加权求和本身没有参数）；「mask 给了位置信息所以不用位置编码」（mask 只说谁在左边，不说在左边第几个）；「多头增加算量」（$$h$$ 个小乘法 = 一个大乘法，只多 $$W_O$$）；「多头是把输入的 768 维分给 12 个头」（切的是投影之后的结果，每个头都从完整的 768 维读入）。

### 2. 第二篇：一个 token 的旅程（上）：训练线

**核心问题**：训练时一段 $$T$$ 个 token 的文本进入模型，为什么一次前向就能得到 $$T$$ 个训练信号？拿到这些信号之后，每个参数怎么知道该往哪边改、改多少？

**结论**：$$T + 1$$ 个连续 token → 输入与右移一位的目标 → 一次前向 $$[B, T, V]$$ → $$B \times T$$ 个交叉熵取平均 → 反向沿原路 → AdamW。送进 $$T$$ 个 token 就得到 $$T$$ 行预测，推理读 prompt 时也一样，只是只用最后一行。**causal mask** 让位置 $$i$$ 只用前文、没有看到答案，所以每一行都能当训练样本；**teacher forcing** 让每个位置的输入用真实文本、不用模型自己上一步的预测，$$T$$ 个输入事先都有，能一次送进去。所以一段 $$T$$ 个 token = $$T$$ 个样本，成本只是一次前向；代价是模型训练时没见过自己的错误（exposure bias）。反向过 attention 时，梯度沿注意力权重回传到被关注的 token：正向被关注得多，反向拿到的梯度就多。反向要用前向的中间量，所以激活值必须保存到反向结束，大小与 $$B \times T$$ 成正比。

AdamW 为每个参数另存两个滑动平均 m、v，用它们决定改多少：第 1 步每个参数的改动大小都约等于学习率，与梯度的大小无关。`backward()` 把梯度加到 `.grad` 上，所以每步要 `zero_grad`；故意不清零、攒几个小 batch 再更新，就是梯度累积。

**必记**：

- 随机初始化 loss $$\approx \ln V$$：16 词 2.78（实测 2.7805）、GPT-2 词表 10.8、65 字符 4.17。
- Llama-3-8B、$$B = 1$$、$$T = 8192$$ 训练时，每层要为反向保存约 1.28 GiB 随 $$T$$ 线性增长的激活值（32 层 41 GiB，FFN 占 28 GiB），朴素 attention 的 $$[h, T, T]$$ 权重表每层再加 4 GiB（32 层 128 GiB，随 $$T^2$$ 增长）；参数只有 15 GiB。
- `targets` 若是 `idx[:, 1:]` 这样的切片要用 `.reshape(-1)`，`.view(-1)` 会因不连续报错。
- AdamW 第 1 步，学习率 0.01：梯度 0.14 和 −0.00017 的两个参数，改动分别是 −0.01 和 +0.01（不计权重衰减）。

**常见误解**：「一段 $$T$$ 个 token 只是一个训练样本」（是 $$T$$ 个，前文长度从 1 到 $$T$$ 各一个）；「训练显存主要是参数」（激活值与 $$B \times T$$ 成正比，8K 上下文时比参数还大）；「梯度大的参数改得多」（AdamW 会除以梯度自己的大小）。

### 3. 第三篇：一个 token 的旅程（下）：推理线

**核心问题**：推理时为什么前面的 token 不用重算——KV cache 里存的是什么、省了什么、花了什么？

**结论**：生成是一个循环，每圈抽 1 个 token、接到末尾；聊天也是这个循环，模型在补全一份对话剧本。朴素做法每圈重算整段，旧 token 的 K、V 却不变，KV cache 省的就是这一部分。prefill 同训练前向、只用最后位置（决定 TTFT），decode 每步一个 token（决定 TPOT）。decode 读一遍全部权重只算 1 个 token，所以是访存密集；prefill 读同样多的权重算 $$T$$ 个 token，是计算密集。causal 结构下旧 token 的 K、V 不随新 token 改变——追加一个 token 后，有 mask 时前三行输出一个数都不变，无 mask 时全变——所以算一次存进 KV cache，每步只算新 token 的 Q、K、V 并追加。省的是计算，花的是显存。

**必记**：

- 三种形态：训练 $$[B, T]$$ 全位置有用、有反向、存激活值；prefill $$[B, T]$$ 只用最后位置、存 K/V；decode $$[B, 1]$$ 无 mask 矩阵、追加 K/V、访存瓶颈。
- GPT-2 small 在 A100 上按峰值粗算：decode 的 batch 从 1 到 32，读权重仍约 0.12 ms，步末长度 1,024 时 KV 读写从 0.019 ms 增至 0.604 ms。prefill 1,024 个 token 的计算时间约 0.82 ms，从空缓存写 KV 约 0.019 ms。
- 有 / 无 KV cache 输出逐 token 一致；$$d = 64$$、4 层、prompt 256 生成 256，快约 4 倍；代价 Llama-3-8B 128 KiB / token（32 层 × 2 × 8 头 × 128 × 2 B），8K 上下文 1 GiB。

**常见误解**：「推理就是训练的前向」（对 prefill 大致成立，decode 是 $$[B, 1]$$ 输入、无 mask 矩阵、访存瓶颈的另一种形态）；「KV cache 也存 Q」（旧 token 的 Q 用过即弃）；「训练长上下文和推理长上下文一样难」（训练多一份与 $$B \times T$$ 成正比的激活值，8K 时 41 GiB 对 KV cache 的 1 GiB）；「双向 attention 也能用 KV cache」（新 token 会改变旧 token 的输出，缓存失效）。

### 4. 第四篇：手搓 GPT（上）：nanoGPT model.py 逐行解析

**核心问题**：一个能加载 GPT-2 权重、能训练、能生成的 Transformer，最少需要写哪些东西？nanoGPT 的每一行分别在实现《Transformer 长什么样》和《一个 token 的旅程》上、下两篇里的哪个方框、哪一步？

**结论**：330 行、6 个类，结构本身（`LayerNorm` + `CausalSelfAttention` + `MLP` + `Block`）不到 90 行。一个 332 个参数的小模型就能把两种前向和生成都跑一遍，训练 300 步后能背出 The cat sat on a mat；把[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)手算用的玩具权重装进去，算出的 on 同样是 0.47。

1. `CausalSelfAttention`：Q、K、V 合成一个 $$d \to 3d$$ 的 `c_attn` 一次算完再 `split`；`view` + `transpose` 把头换到第 1 维以便批量矩阵乘（`view` 只换读法，不动数据）；有 SDPA 走融合 kernel，否则手写五行（打分缩放、mask、softmax、dropout、加权）；拼回去要 `contiguous()`；mask 叫 `bias` 是为了和 checkpoint 键名一致。
2. `GPT.__init__`：`ModuleDict` 让键名与 HF 一致；`wte.weight = lm_head.weight` 共享省 31% 参数；所有权重 $$\mathcal N(0, 0.02^2)$$，写回残差流的 `c_proj` 再除 $$\sqrt{2L}$$，残差流走到最后的大小就不随层数变。
3. `forward`：传 `targets` 算全部位置的 lm_head 与交叉熵（训练），不传只算最后一个位置（推理）。
4. `generate`：裁到 `block_size` → 前向 → 除温度 → top-k → 按概率抽 → 接上；每步重算整段，没有 KV cache（教学取舍）。
5. `from_pretrained` 按键名拷 HF 权重，四个来自 `Conv1D` 的矩阵要转置；`configure_optimizers` 只对二维参数 decay；`estimate_mfu` 用 $$6N + 12LHQT$$。

**必记**：

- `x = x + self.attn(self.ln_1(x))`、`x = x + self.mlp(self.ln_2(x))`——pre-norm 两行。
- 与 HF GPT-2 对拍：最后位置 logits 相对差 $$9 \times 10^{-5}$$，主要来自 GELU 的精确公式与近似公式，统一后是 $$4 \times 10^{-7}$$；argmax 一致，前五名 `so / too / a / hungry / the`。
- `get_num_params()` 默认扣 `wpe`：123.65M；加回 124.44M。`vocab_size = 50304` 是 50257 向上取到 64 的倍数。
- $$L = 12$$ 时 `c_proj` 标准差 $$0.02 / \sqrt{24} = 0.0041$$；不缩放，24 份写回后残差流标准差是一份的 4.9 倍。
- lm_head 对 1024 个位置全算要 79 GFLOPs，推理只算最后一个位置省 99.9%。
- logits $$(2.0, 1.0, 0.5, 0.0, -1.0)$$：$$\tau = 1$$ 时最大者 0.56、$$\tau = 0.5$$ 时 0.83、$$\tau = 2$$ 时 0.37，top-k = 2 时 0.73。
- 每 token FLOPs：$$6N = 742$$M + attention 打分与加权 113M = 855M；默认配置一次迭代 $$4.2 \times 10^{14}$$ FLOPs，一张 A100 跑满要 1.35 s，实测 3.4 s 即 MFU 40%。
- Llama 相对 GPT-2 只改五处：RMSNorm、RoPE、SwiGLU、GQA、去 bias（lm_head 不共享）。

**常见误解**：「三个独立的 Linear 与一个 `c_attn` 数学上不同」（等价，合并只为一次 GEMM）；「推理时 lm_head 也要算全部位置」（只算最后一个）；「`c_proj` 的特殊初始化是玄学」（$$2L$$ 个子层写完，残差流最后的大小不随层数变）；「`transpose` 之后直接 `view` 就行」（不连续，要先 `contiguous()`）。

### 5. 第五篇：手搓 GPT（下）：nanoGPT train.py 与训一个会续写的模型

**核心问题**：从一个 1.1 MB 的文本文件到一个能续写它的模型，中间每一步的代码在哪、为什么那样写？把层数从 4 改到 2 或 8，loss 和速度各会怎样？

**结论**：

1. 数据：`prepare.py` 字符级分词成 `uint16` 的 `train.bin` / `val.bin`（9 : 1）+ `meta.pkl`，词表大小 65 由数据决定。
2. 配置：`train.py` 的 33 个全局变量默认是 GPT-2 small 的复现配方，`configurator.py` 用 `exec` 让每个变量都能 `--name=value` 覆盖。
3. 取数：`get_batch` 用 `memmap` + 随机窗口 + `stack`（连续）造 `x` 与右移一位的 `y`，没有 epoch；另一种取法是顺序切段，每个 token 恰好用一次。微调的样本长短不一，要补 padding，补的位置不算 loss。
4. 模型：三种来源（从零 / 续训强制结构一致 / GPT-2 权重），再包 GradScaler（仅 fp16）、优化器、`compile`、DDP 四层。
5. 循环每步：设 lr（warmup + cosine）→ 到点评估、存 checkpoint 六样 → $$k$$ 个 micro-batch 累积（loss ÷ $$k$$、预取下一批、DDP 只在最后一步同步）→ unscale + 裁剪 → step → zero_grad → 日志与 MFU。

实跑 0.8M 参数 2000 步，val loss 从 $$\ln 65 = 4.17$$ 降到 1.92，在 8 核 CPU 上用时 75 秒；输出有剧本的格式，单词对一半，意思不通。改层数：参数与每步耗时大致线性增长，val loss 几乎不变，因为 2000 步只把训练集看了 1.5 遍，限制 loss 的是训练量。

**必记**：

- 默认配置每次迭代 $$40 \times 12 \times 1024 = 491{,}520$$ token；8 卡时每卡累积 5 次，总量不变。
- `get_lr` 默认取值：`it = 0` 时 $$3.0 \times 10^{-7}$$、999 时 $$3.0 \times 10^{-4}$$、2000 时峰值 $$6.0 \times 10^{-4}$$、301000 时 $$3.3 \times 10^{-4}$$、600000 时 $$6.0 \times 10^{-5}$$。实跑加载了 `config/train_shakespeare_char.py`：`warmup_iters = 100`、峰值 $$10^{-3}$$、最低 $$10^{-4}$$，2000 步里前 100 步升、后 1900 步按 cosine 降。漏掉这个配置文件，2000 步会全部落在默认的 warmup 里。
- fp16 最小正数约 $$6 \times 10^{-8}$$；GradScaler 默认乘 $$2^{16}$$，$$10^{-8}$$ 的梯度变成 $$6.6 \times 10^{-4}$$ 才存得下。
- 2 / 4 / 8 层：参数 0.40 / 0.80 / 1.58M，每加一层多 0.20M；step 2000 的 val loss 1.926 / 1.919 / 1.910，每步耗时 0.54× / 1× / 1.80×。
- checkpoint 六样：model、optimizer、model_args、iter_num、best_val_loss、config。
- 实跑每次迭代只有 1 个 micro-batch，$$12 \times 64 = 768$$ 个 token。日志里的 MFU 以 A100 的 312 TFLOP/s 为分母，换成别的机器，这个百分比不代表那台机器的利用率。

**常见误解**：「不除累积步数等于学习率放大 $$k$$ 倍」（只对 SGD 成立；AdamW 的改动量几乎不变，但梯度总范数大了 $$k$$ 倍，会被误裁）；「续训不需要优化器状态」（动量从零重估，前几百步抖）；「更深总是更好」（训练量没跟上时加层几乎没有用：参数多 4 倍，val loss 只低 0.016，每步慢 3.3 倍）；「梯度裁剪是每个张量各自裁到 1」（裁的是全部梯度合起来的范数，方向不变）。

### 6. 第六篇：打开训好的 GPT-2：每一层在做什么

**核心问题**：训好的 GPT-2 small 里，每一层、每个头实际在做什么？关掉其中一个，模型会差多少？

**结论**：

1. 头：有的头分工很专一，L4H11（第 4 层第 11 头）几乎只看前一个 token。68 个头平时把一半以上的权重放在第 0 个 token 上，因为 softmax 的每一行必须加到 1，没有要找的内容时也得有地方放。
2. 层：把每一层之后的向量接上 `lm_head`，平均 loss 逐层下降。最后的分数由 27 个部件的分数相加得到，没有哪个部件单独给出答案。
3. 照抄前文：L4H11 先让每个位置记下前一个 token，L5H5 等五个 induction head 再据此找到上一次出现的位置，把后面的 token 抄过来。关掉 L4H11，五个头的得分一起下降。
4. 关掉部件：置零会连固定的输出一起拿走，要看它针对输入做的事，应换成平均值。缺一整类部件，模型几乎不能用；单独关一层或一个头，loss 大多只增加 0.1 以内，第 0 层的 FFN 是例外（+3.37）。
5. 一条知识：Michael Jordan plays the sport of 这句话里，第 0 层的 attention 凑齐主语，前几层的 FFN 起作用，第 9 层起的 attention 搬到最后一个 token。

**必记**：

- GPT-2 small 在 WikiText-2 上的平均 loss 3.58；所有位置用同一个位置向量是 7.64，去掉残差是 12.82，去掉 LayerNorm 数值溢出。
- 12 层 attention 每次关一层，增加量加起来是 0.74；一起关是 3.18。别的层能补上一部分。
- 关掉五个 induction head：普通文本 +0.07，重复序列第二遍 +8.84。

**常见误解**：「权重高说明那个 token 重要」（第 0 个 token 就不是）；「关掉没变化说明没用」（可能有别的部件补上，也可能测的输入用不到它）；「切断后概率降了，就说明信息走这条路」（要配对照：主语在句首时，切断它也拿走了第 0 个位置）。

## 三、贯穿全系列的几条线

### 1. 代码线：一份代码逐步长出来

六篇共用一条能运行的代码线，每一站都有一个对拍的参照物，后一站在前一站验证过的基础上加东西：

| 篇 | 代码 | 加了什么 | 用什么验证 |
|---|---|---|---|
| 01 | `attention_by_hand.py` | 一个 attention 头的六步 | `F.scaled_dot_product_attention`，差 $$6 \times 10^{-8}$$ |
| 02 | `token_journey.py` | 极小 GPT（16 词、8 维、2 层）训练一步 | 初始 loss ≈ $$\ln 16$$；手算的 AdamW 一步与优化器写回的一致 |
| 03 | 同一个 `token_journey.py` | KV cache | 有 / 无 cache 逐 token 一致 |
| 04 | nanoGPT `model.py` | 真实尺寸的结构、权重加载、生成 | HF GPT-2 logits，相对差 $$9 \times 10^{-5}$$ |
| 05 | nanoGPT `train.py` | 数据、训练循环、checkpoint、DDP | 一次真实训练：4.17 → 1.92，2 / 4 / 8 层对比 |
| 06 | `inside_gpt2.py` | 记录中间结果、关掉部件 | 与 HF 对比 logits 和权重表；各部件的分数加起来等于 logit |

Table: 六篇的代码线：每一站加了什么、用什么验证

### 2. 形状线：任何方框，先问输入输出形状

[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)说「每个方框的输入输出都是 $$[T, d]$$」，后面几篇不断回到这条线索：

| 张量 | 形状 | 在哪里出现 |
|---|---|---|
| 残差流 | $$[B, T, d]$$，从 `wte` 到 `ln_f` 不变 | 01 结构图；02 每一站的形状打印；04 `Block.forward`；06 每一站都能接上 `lm_head` |
| 临时变宽 | `c_attn` 后 $$[B, T, 3d]$$，FFN 中间 $$[B, T, 4d]$$ | 02 形状图；04 `split` 与 `MLP` |
| 多头 | $$[B, h, T, d_h]$$，分数表 $$[B, h, T, T]$$ | 01 两头手算；04 `view` + `transpose` 的形状表；06 144 个头各一张权重表 |
| logits | 训练 $$[B, T, V]$$，推理 $$[B, 1, V]$$ | 02 teacher forcing；04 `forward` 的两个分支 |
| KV cache | 每层 $$[B, h_{kv}, T, d_h]$$ 两份 | 03 prefill / decode；04 `generate` 没有它 |
| 一个 batch | `x`、`y` 各 $$[B, T]$$，`y` 是 `x` 右移一位 | 02 目标右移；05 `get_batch` 的手算 |

Table: 贯穿六篇的形状

### 3. 两种形态：同一套结构，训练与推理各走一条路

| 概念 | 01 结构 | 02、03 数据流 | 04 代码 | 05 训练 | 06 看内部 |
|---|---|---|---|---|---|
| causal mask | 禁止看未来，不给距离 | 让 $$T$$ 个信号不偷看；KV cache 成立的前提 | `is_causal=True` / `bias` buffer | 训练与评估同一个 mask | 切断一条路也是把那一格填成 $$-\infty$$ |
| 只看最后位置 | lm_head 把 $$[T, d]$$ 变成 $$[T, V]$$ | prefill 只用最后一个分布 | `x[:, [-1], :]` 省 99.9% | `sample.py` 续写 | 看每一站在最后位置猜什么 |
| 激活值与 KV cache | — | 训练存激活、推理存 K / V | `generate` 不缓存，每步重算 | 梯度累积用小 micro-batch 控制激活 | 用 hook 把激活值存下来看 |
| dropout | — | 训练开、推理关 | `attn_dropout` / `resid_dropout` | `estimate_loss` 切 `eval()` / `train()` | 全程 `eval()`，关掉 |

Table: 训练与推理两条线在六篇里的落点

### 4. 算账线：每个数字都能从形状推出来

参数、算量、显存三本账都从同一组形状出发：

1. **参数**：每层 $$12d^2 + 13d$$（attention $$4d^2 + 4d$$、FFN $$8d^2 + 5d$$、两个 LayerNorm $$4d$$），加 `wte`、`wpe`、`ln_f`；GPT-2 small 124,439,808，莎士比亚模型每层 0.20M。
2. **算量**：每 token $$6N + 12LHQT$$，GPT-2 small 855M；乘每次迭代的 token 数、除以时间与峰值，就是 MFU。
3. **显存**：训练里随数据增长的是激活值，与 $$B \times T$$ 成正比（Llama-3-8B 8K 41 GiB）；推理是 KV cache，与 token 数成正比（128 KiB / token）。

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| 大模型的参数主要在 attention 里 | attention 只有四个 $$d \times d$$ 矩阵，FFN 是 $$8d^2$$ | FFN 占一层参数的 2/3（GPT-2 small 4.72M 对 2.36M） | [《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html) |
| causal mask 已经提供位置信息 | mask 只约束可见范围 | 位置编码仍不可少：GPT-2 查表，Llama 用 RoPE | [《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html) |
| 多头比单头多算很多 | $$h \times 2T^2 d_h = 2T^2 d$$ | 只多一个 $$W_O$$ 和 $$h$$ 倍的权重表 | [《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html) |
| 推理就是训练时的前向 | decode 的输入是 $$[B, 1]$$，靠 cache 而不是重算 | 训练、prefill、decode 是三种形态，decode 瓶颈在访存 | [《一个 token 的旅程（下）》](/transformer-token-journey-inference.html) |
| KV cache 也要存 Q | 旧 token 的 Q 之后没人再用 | 只存 K、V，每层每 token 一份 | [《一个 token 的旅程（下）》](/transformer-token-journey-inference.html) |
| 训练显存主要是参数 | 优化器状态、激活值、梯度都比参数大，其中激活值随 $$B \times T$$ 增长 | Llama-3-8B、8K、$$B = 1$$：优化器状态 90 GiB、激活值 41 GiB、梯度 30 GiB，参数只有 15 GiB | [《一个 token 的旅程（下）》](/transformer-token-journey-inference.html) |
| 三个独立的 Q/K/V Linear 与 `c_attn` 不等价 | 宽矩阵横着切开就是三个矩阵 | 合并只为一次 GEMM 更快 | [《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html) |
| 推理时 lm_head 也要算全部位置 | 下一个 token 只要最后一个分布 | 只算 `x[:, [-1], :]`，1024 个位置时省 79 GFLOPs 的 99.9% | [《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html) |
| 梯度累积时 loss 不除步数，等于学习率放大 $$k$$ 倍 | 只对 SGD 成立。AdamW 会除以梯度自己的大小，改动量几乎不变 | AdamW 下受影响的是梯度裁剪：总范数大了 $$k$$ 倍，本来不用裁的梯度也被裁 | [《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html) |
| 加深模型总是更好 | 层串行，每步耗时随层数线性增长 | 模型大小和训练量要一起加：只训 2000 步时，2、4、8 层的 val loss 只差 0.016，每步耗时却差 3.3 倍 | [《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html) |
| 某个头单独关掉，loss 不变，说明它没用 | 残差流绕过了它，别的部件能补上一部分；测的文本也可能用不到它 | 换一种输入、把一组头一起关掉再看：五个 induction head 在重复序列上让 loss 从 0.49 升到 9.33 | [《打开训好的 GPT-2》](/inside-a-trained-gpt2-heads-layers-and-ablation.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（11 题）

1. 用[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)的玩具模型：某个 token 的 query 与三个 key 的内积是 $$(2, 6, 4)$$，$$d = 4$$，它是第 2 个位置（能看全部三个）。softmax 权重是多少？如果不除 $$\sqrt d$$ 呢？

   <details markdown="1"><summary>答案</summary>

   除 2 后 $$(1, 3, 2)$$：$$e^1, e^3, e^2 = 2.72, 20.1, 7.39$$，和 30.2，权重 $$(0.09, 0.67, 0.24)$$。不除：$$e^2, e^6, e^4 = 7.39, 403, 54.6$$，权重 $$(0.016, 0.867, 0.117)$$——第二个 token 更独占，$$d$$ 越大越极端。

   </details>

2. 一个 8 层、$$d = 256$$、4 头、词表 1000、上下文 512、GPT-2 结构（带 bias、位置表、权重共享）的模型有多少参数？

   <details markdown="1"><summary>答案</summary>

   每层：attention $$256 \times 768 + 768 + 256 \times 256 + 256 = 263{,}168$$，FFN $$256 \times 1024 + 1024 + 1024 \times 256 + 256 = 525{,}568$$，两个 LN 1024，合计 789,760（即 $$12d^2 + 13d$$）；8 层 6,318,080；`wte` $$1000 \times 256 = 256{,}000$$，`wpe` $$512 \times 256 = 131{,}072$$，`ln_f` 512；总计 6,705,664 ≈ 6.71M。lm_head 共享不另算，头数不影响参数量。

   </details>

3. 训练时 $$B = 4$$、$$T = 2048$$、$$V = 128256$$、bf16。logits 张量多大？为什么[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)的推理分支只算 `x[:, [-1], :]`？

   <details markdown="1"><summary>答案</summary>

   $$4 \times 2048 \times 128256 \times 2$$ B $$\approx 1.96$$ GiB——训练时必须全算（每个位置都有目标）。推理只需要最后一个位置的分布，全算是浪费 $$T - 1$$ 倍的 lm_head 计算与这约 2 GiB 显存。

   </details>

4. prompt 500 个 token、生成 500 个：nanoGPT 的 `generate`（无 KV cache）总共前向了多少个 token 位置？[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)的带 cache 版本呢？

   <details markdown="1"><summary>答案</summary>

   无 cache：第 1 步送进 500 个 token 的 prompt，之后每步多 1 个，$$\sum_{k=0}^{499}(500 + k) = 250{,}000 + 124{,}750 = 374{,}750$$ 个位置。有 cache：prefill 算 500 个位置，抽出第 1 个 token；其余 499 个 token 各 decode 一步，一共 999。差约 375 倍。[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)实测用的是 prompt 256、生成 256，位置数相差 192 倍，只快 4.2 倍：模型很小，一次前向的耗时大部分是每次调用的固定开销。

   </details>

5. GPT-2 small（12 层、12 头 × 64 维、bf16）每个 token 的 KV cache 多大？1024 个 token 呢？和 Llama-3-8B 的 128 KiB / token 比，差在哪？

   <details markdown="1"><summary>答案</summary>

   $$12 \text{ 层} \times 2 \times 768 \times 2$$ B $$= 36{,}864$$ B = 36 KiB / token，1024 个 token 36 MiB。Llama-3-8B 层数多（32 对 12），但 GQA 让 K、V 只有 $$8 \times 128 = 1024$$ 维（GPT-2 的 K、V 与 Q 同宽 768），所以每 token 是 $$32 \times 2 \times 1024 \times 2$$ B = 128 KiB。

   </details>

6. 一个 6 层的 GPT-2 结构模型，`c_proj.weight` 初始化的标准差是多少？不做这一步缩放，残差流上所有写回加完，标准差是一份的几倍？

   <details markdown="1"><summary>答案</summary>

   $$2L = 12$$ 份写回，$$0.02 / \sqrt{12} \approx 0.0058$$。不缩放时 12 份独立量相加，方差 12 倍，标准差 $$\sqrt{12} \approx 3.5$$ 倍。

   </details>

7. 三个词的 logits 是 $$(3, 1, 0)$$。$$\tau = 1$$、top-k = 2 时第一个词被抽中的概率是多少？$$\tau = 0.5$$、不做 top-k 呢？

   <details markdown="1"><summary>答案</summary>

   top-k = 2 砍掉第三个：$$e^3 / (e^3 + e^1) = 20.1 / 22.8 = 0.88$$。$$\tau = 0.5$$ 时 logits 变成 $$(6, 2, 0)$$：$$e^6 / (e^6 + e^2 + e^0) = 403 / 412 = 0.98$$。

   </details>

8. [《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)的默认学习率配置下，`it = 151500` 时学习率是多少？《手搓 GPT（下）》的莎士比亚实跑（`warmup_iters = 100`、`lr_decay_iters = 2000`、峰值 $$10^{-3}$$、最低 $$10^{-4}$$）第 1000 步的学习率又是多少？

   <details markdown="1"><summary>答案</summary>

   `decay_ratio` $$= (151500 - 2000) / (600000 - 2000) = 0.25$$，`coeff` $$= 0.5 \times (1 + \cos(\pi/4)) = 0.854$$，学习率 $$= 6 \times 10^{-5} + 0.854 \times 5.4 \times 10^{-4} \approx 5.2 \times 10^{-4}$$。实跑的第 1000 步已经过了 warmup：`decay_ratio` $$= (1000 - 100) / (2000 - 100) = 0.474$$，`coeff` $$= 0.541$$，学习率 $$= 10^{-4} + 0.541 \times 9 \times 10^{-4} \approx 5.9 \times 10^{-4}$$。

   </details>

9. GPT-2 small 的默认配置在一张 A100 上，一次迭代用了 2.7 s。MFU 是多少？

   <details markdown="1"><summary>答案</summary>

   每 token 855M FLOPs × 491,520 token ≈ $$4.2 \times 10^{14}$$ FLOPs；$$4.2 \times 10^{14} / 2.7 \approx 1.56 \times 10^{14}$$ FLOP/s，除以 312 TFLOP/s 约 50%。

   </details>

10. 判断对错并说一句理由：(a) GPT-2 small 的 lm_head 与 embedding 共享权重省下约 31% 的参数；(b) decode 每步也需要一个 $$T \times T$$ 的 mask 矩阵；(c) nanoGPT 的 `generate` 自带 KV cache；(d) Llama-3-8B 训练 8K 上下文时，FlashAttention 能把 41 GiB 的线性激活也省掉。

    <details markdown="1"><summary>答案</summary>

    (a) 对：$$50257 \times 768 = 38.6$$M，占 124.4M 的 31%。(b) 错：新 token 本来就只看历史，天然满足 causal，不需要 mask 矩阵。(c) 错：每步重算整段，是教学取舍。(d) 错：FlashAttention 省的是每层 4 GiB 的 $$[h, T, T]$$ 权重表（32 层 128 GiB），线性部分仍约 41 GiB，要靠激活重算等手段。

    </details>

11. 某个头在普通文本上有 0.90 的权重放在第 0 个 token 上。把它的输出换成平均值，普通文本的 loss 只增加 0.002。能不能说它没有用？

    <details markdown="1"><summary>答案</summary>

    不能。权重放在第 0 个 token 上，说明它在这些文本里没有找到要找的内容。这是 L7H2，一个 induction head：输入里有重复时，它有 0.83 的权重放在上一次出现之后的那个 token 上。要换成它用得上的输入，并和做同样事情的头一起关掉，才能看出作用。见[《打开训好的 GPT-2》](/inside-a-trained-gpt2-heads-layers-and-ablation.html)。

    </details>

### B. 跨篇综合（6 题）

1. [《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)的六种部件，在[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)的 `model.py` 里各是哪个属性？[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)调用的 `configure_optimizers` 会对其中哪些做 weight decay？

   <details markdown="1"><summary>答案</summary>

   [《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html) → [《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)：token embedding = `transformer.wte`；位置 = `transformer.wpe`；attention = `h[i].attn`（`c_attn` + `c_proj`）；FFN = `h[i].mlp`（`c_fc` + `c_proj`）；残差 + LayerNorm = `Block.forward` 的两个加号 + `ln_1` / `ln_2` / `ln_f`；lm_head = `lm_head`，与 `wte` 是同一个 `Parameter`。《手搓 GPT（上）》的 `configure_optimizers`：二维以上的做 decay（`wte` / `lm_head`、`wpe`、`c_attn`、`c_proj`、`c_fc` 的 weight），一维的不做（所有 bias、LayerNorm 的 $$\gamma$$、$$\beta$$）。

   </details>

2. [《一个 token 的旅程（上）》](/transformer-token-journey-training.html)的玩具模型 step 0 loss 是 2.78，[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)莎士比亚模型是 4.17。两个数各从哪来？如果把[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html) `_init_weights` 的 0.02 改成 1.0，《手搓 GPT（下）》 step 0 的 loss 还会接近 4.17 吗？

   <details markdown="1"><summary>答案</summary>

   [《一个 token 的旅程（上）》](/transformer-token-journey-training.html)：随机模型在词表上均匀乱猜，交叉熵 $$= \ln V$$，$$\ln 16 = 2.77$$、$$\ln 65 = 4.17$$。[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)：这个「均匀」靠 $$\mathcal N(0, 0.02^2)$$ 的小初始化——logits 都接近 0，softmax 接近均匀。标准差改成 1.0，logits 变得极端，分布不再均匀，正确答案常被分到很小的概率，step 0 的 loss 会明显高于 4.17。所以 step 0 ≈ $$\ln V$$ 是检查初始化与 loss 实现的第一道关。

   </details>

3. 把[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html) attention 里的 `is_causal=True` 改成 `False`（手写路径去掉 mask），用[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)的配置训练。train loss 会怎样？生成会怎样？[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)的 KV cache 还能用吗？

   <details markdown="1"><summary>答案</summary>

   [《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)：位置 $$i$$ 能看到 token $$i+1$$，而[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html) `get_batch` 的 `y` 恰是 `x` 右移一位，模型把答案抄过来就行，train / val loss 都会很快降得很低，但什么都没学到。[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)：推理时没有未来 token 可抄，生成是胡话——训练与推理的可见信息不一致了。KV cache 也失效：没有 mask 时追加一个 token 会改变所有旧 token 的输出（玩具例子 t0 从 $$(0.92, 0.43, 0.57, 0.08)$$ 变成 $$(0.82, 0.49, 0.62, 0.07)$$），上层的 K、V 随之全变。

   </details>

4. 要给[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)的 nanoGPT 加上[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)的 KV cache，至少要改哪几处？

   <details markdown="1"><summary>答案</summary>

   [《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)的 cache 读写加在[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html) `CausalSelfAttention.forward` 里：`split` / 拆头之后把 cache 里的 K、V 沿 token 维接在前面、存回，再用新 token 的 Q 去打分；decode 那一步 Q 只有 1 行，看全部历史天然满足 causal，不需要 mask 矩阵。`GPT.forward` 的位置要接着历史长度往后数（`pos` 从已缓存的 token 数开始，否则 `wpe` 给的位置是错的）。`generate` 改成先对整段 prompt 做一次 prefill，之后每步只喂新抽出的 1 个 token。改完的验证方法就是《一个 token 的旅程（下）》那条：有 / 无 cache 的生成逐 token 一致。

   </details>

5. [《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)的默认配置每次迭代 491,520 个 token，为什么写成 12 × 1024 的 micro-batch 累积 40 次，而不是一次喂 480 条序列？两种写法的梯度一样吗？

   <details markdown="1"><summary>答案</summary>

   [《一个 token 的旅程（上）》](/transformer-token-journey-training.html)：激活值与 $$B \times T$$ 成正比，480 × 1024 的激活是 12 × 1024 的 40 倍，一张卡放不下；梯度累积每次只留一个 micro-batch 的激活。[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)：每个 micro-batch 的 loss 除以 40 再 `backward`，`.grad` 累加后等于大 batch 的平均梯度，数学上一样（dropout 的随机性除外）。[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)：算量也一样，$$855\text{M} \times 491{,}520 \approx 4.2 \times 10^{14}$$ FLOPs，只是分 40 次做。8 卡 DDP 时每卡累积 5 次、只在最后一次同步梯度，总 token 数不变。

   </details>

6. [《打开训好的 GPT-2》](/inside-a-trained-gpt2-heads-layers-and-ablation.html)把 GPT-2 small 第 5 层 attention 的输出换成平均值，loss 只增加不到 0.1；去掉所有残差相加，loss 从 3.58 升到 12.82。用[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)的残差流和[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)的 `Block.forward` 解释这两个结果，并说出第一个实验相当于改了哪一行代码。

   <details markdown="1"><summary>答案</summary>

   [《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)：残差流从 embedding 直通 `ln_f`，每个子层在支路上算出一个修正量再加回来。[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)：第一个实验相当于把 `h[5]` 里的 `x = x + self.attn(self.ln_1(x))` 换成 `x = x + 平均值`，`x` 本身照样往后传，前面各层写入的内容一点没丢，后面的层还能补上一部分，所以影响很小。去掉残差是把两行都改成 `x = self.attn(...)`、`x = self.mlp(...)`，每过一个子层，原来的向量就被整个替换掉。子层训练时学的是「改多少」，不是「完整的向量是什么」，后面的层收到的输入面目全非，loss 比在词表里乱猜的 10.82 还高。

   </details>

### C. 面试题（8 题）

1. 不看资料写出一个多头 causal self-attention 的 `forward`，并说出每一行之后的形状。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) `c_attn(x)` 得 $$[B, T, 3d]$$，`split` 成三个 $$[B, T, d]$$；(2) `view(B, T, h, d_h).transpose(1, 2)` 得 $$[B, h, T, d_h]$$；(3) `q @ k.transpose(-2, -1) / sqrt(d_h)` 得 $$[B, h, T, T]$$，除的是每头维度；(4) 下三角外填 $$-\infty$$、沿最后一维 softmax；(5) `att @ v` 得 $$[B, h, T, d_h]$$；(6) `transpose(1, 2).contiguous().view(B, T, d)`；(7) `c_proj` 混合各头，输出 $$[B, T, d]$$ 加回残差流。
   **追问方向**：为什么除 $$\sqrt{d_h}$$（随机点积标准差 $$\sqrt{d_h}$$、softmax 饱和梯度消失）；为什么要 `contiguous()`；多头多了多少 FLOPs；SDPA / FlashAttention 省的是什么（不物化 $$[T, T]$$ 表）。
   **好答案与一般答案的区别**：一般答案写出公式；好答案每行都能报形状，说清 mask 的值为什么是 $$-\infty$$ 而不是 0，并能指出两次求和分别沿哪一维。

   </details>

2. 讲讲 KV cache：存什么、为什么成立、省了什么、花了什么。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 存每层每个 token 的 K、V，形状 $$[B, h_{kv}, T, d_h]$$，不存 Q；(2) 成立的前提是 causal：旧 token 的 $$x$$ 只依赖前文，新 token 不改变它们的 K、V，一层层往上都成立；(3) 省的是 decode 每步重算整段，500 + 500 的例子里前向位置从 374,750 降到 999，实测 256 + 256 快 4.2 倍；(4) 花的是显存，Llama-3-8B 128 KiB / token，8K 上下文 1 GiB；(5) 有 / 无 cache 输出必须逐 token 一致，这是验证实现的方法。
   **追问方向**：双向模型为什么不能用；GQA 怎样把 KV 头从 32 减到 8 省 4 倍；decode 为什么访存密集（读一遍权重只算一个 token）。
   **好答案与一般答案的区别**：一般答案说「缓存之前算过的结果」；好答案说清为什么只有 causal 模型能缓存、为什么不存 Q，并能按层数 × 2 × KV 头 × 维度 × 字节当场算出大小。

   </details>

3. 原始 Transformer 是 encoder-decoder，GPT 是 decoder-only。区别在哪？为什么今天的 LLM 多是 decoder-only？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) encoder 双向 self-attention 读源句，decoder causal self-attention 生成，cross-attention 的 Q 来自 decoder、K / V 来自 encoder 输出；(2) GPT 去掉 encoder 与 cross-attention，要参考的内容拼进 prompt 由 causal self-attention 读；(3) 归一化从 post-norm 改为 pre-norm；(4) 主流的常见解释：next-token prediction 既是训练目标也是生成方式，所有任务共用一个输入接口——这是解释之一，不是定论；并行训练不是 decoder-only 独有的优势。
   **追问方向**：BERT / T5 / BART 的训练目标；pre-norm 为什么更好训；decoder-only 的 KV cache 与 encoder-decoder 的 cross-attention cache 有什么不同。
   **好答案与一般答案的区别**：一般答案说「GPT 只用了 decoder」；好答案说出 decoder 少的是哪个子层、它的功能在 GPT 里由什么代替，并对「为什么是主流」给出有保留的回答。

   </details>

4. 给你一个 GPT-2 结构的 `config.json`（`n_layer`、`n_embd`、`n_head`、`vocab_size`、`n_positions`），估算参数量，并说出参数主要在哪。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 每层 $$12d^2 + 13d$$：attention $$4d^2$$、FFN $$8d^2$$，bias 与 LayerNorm 是零头；(2) 加 `wte` $$V \times d$$、`wpe` $$n_{\text{positions}} \times d$$、`ln_f` $$2d$$，lm_head 共享不另算；(3) GPT-2 small：$$12 \times 7{,}087{,}872 + 38{,}597{,}376 + 786{,}432 + 1{,}536 = 124{,}439{,}808$$；(4) FFN 占每层 2/3，embedding 在小模型里占 31.6%、模型越大占比越小；(5) 头数不影响参数量。
   **追问方向**：nanoGPT 为什么打印 123.65M（扣了 `wpe`）；Llama 的五处改动各让参数怎么变（SwiGLU 三个矩阵、GQA 让 K、V 变窄、lm_head 不共享）；`vocab_size` 为什么填成 50304。
   **好答案与一般答案的区别**：一般答案记得「124M」；好答案能从形状逐项写出来，知道每一项落在 `state_dict` 的哪个键上。

   </details>

5. 为什么 Transformer 能叠几十层而不难训？说说残差、LayerNorm、pre-norm 和 nanoGPT 的初始化各起什么作用。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 残差流：每个子层读一份、算修正量、加回主干，加法对梯度原样传递；(2) LayerNorm：每个 token 自己归一化，保证子层看到同一尺度，不跨 token 也不跨 batch；(3) pre-norm：LayerNorm 只作用在送进子层的那一份上，主干从 embedding 到 `ln_f` 只有一连串「+」，post-norm 深了要 warmup 与小学习率；(4) 初始化：权重 $$\mathcal N(0, 0.02^2)$$，写回残差流的 `c_proj` 再除 $$\sqrt{2L}$$，否则 GPT-2 small 24 份写回后残差流标准差放大 4.9 倍；(5) 代价：pre-norm 末尾要多一次 `ln_f`。
   **追问方向**：RMSNorm 与 LayerNorm 差在哪；为什么 LayerNorm 适合变长序列而 BatchNorm 不适合；$$\gamma$$、$$\beta$$ 为什么不做 weight decay。
   **好答案与一般答案的区别**：一般答案说「残差缓解梯度消失」；好答案能画出两种放法、说出 $$\sqrt{2L}$$ 这个数从方差相加推出来。

   </details>

6. 你从零训一个小 GPT，看哪些数字判断训练是否正常？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) step 0 loss ≈ $$\ln V$$（65 字符 4.17、GPT-2 词表 10.8），偏离说明初始化或 loss 实现有问题；(2) 学习率曲线符合 warmup + cosine——`warmup_iters` 比 `max_iters` 还长时整段都在 warmup；(3) train / val 的差距：val 停住不降、train 还在降，是过拟合的信号；莎士比亚实跑 2000 步时差 0.12，但 val 还在降，不算；(4) 梯度累积时 loss 除以步数、梯度裁剪到总范数 1.0；(5) 每次迭代的 token 数与 MFU：nanoGPT 的分母是 A100 的峰值，换了机器要先换分母；(6) 生成样本：格式先对，词义后来。
   **追问方向**：val loss 1.92 对应多少候选（$$e^{1.92} \approx 6.8$$）；续训时为什么要读回优化器状态；loss spike 怎么处理。
   **好答案与一般答案的区别**：一般答案说「看 loss 降不降」；好答案给出每个数字的期望值，并能说出偏离时先查哪一行代码。

   </details>

7. 训练与推理的显存各花在哪？以 Llama-3-8B、8K 上下文为例。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 训练：参数 + 梯度 + 优化器状态 + 激活值；激活值随 $$B \times T$$ 增长，$$B = 1$$、$$T = 8192$$ 时线性部分约 41 GiB（FFN 占 28 GiB），朴素 attention 的权重表再 128 GiB，参数本身只有 15 GiB；(2) FlashAttention 不存权重表，激活重算再用时间换显存；(3) 推理：参数 + KV cache，8K 上下文一条请求 1 GiB，一张 80 GB 卡除掉 15 GiB 权重只能同时服务几十条；(4) 推理没有反向，中间量用完即弃。
   **追问方向**：$$T$$ 翻倍各项怎么变（线性部分翻倍、权重表 4 倍、KV cache 翻倍）；logits 那一项多大（$$8192 \times 128256$$，fp32 3.9 GiB）；GQA 对两边各有什么影响。
   **好答案与一般答案的区别**：一般答案说「训练要存梯度」；好答案能按层、按每 token 多少个数把 41 GiB 和 128 KiB 当场算出来。

   </details>

8. 想知道一个训好的模型里某个 attention 头在做什么、重不重要，你会怎样做实验？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先看：在一批文本上统计它的权重放在哪（前一个 token、第 0 个 token、出现过的同一个 token），再把它写进残差流的输出乘上 `lm_head`，看它直接给哪些词加分；(2) 再关：把输出换成它在别的文本上的平均值，看 loss 变多少，置零会连固定的那份输出一起拿走，容易夸大；(3) 单独关和一组一起关都要做，别的头可能补上：GPT-2 small 的 144 个头各关一次，loss 最多增加 0.115；(4) 换不同的输入测：五个 induction head 一起关，普通文本只增加 0.07，重复序列增加 8.84；(5) 每次改动配一个对照，例如随机挑同样多的头关掉。
   **追问方向**：权重大多在第 0 个 token 上说明什么（softmax 每行必须加到 1，没有要找的内容时要有地方放）；两层的头怎样配合出 induction；结论能不能推到别的模型。
   **好答案与一般答案的区别**：一般答案说「看 attention 热力图」；好答案先从权重提出猜测，再用关掉和对照去验证，并说得出每种办法不能回答什么。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出六篇各讲什么<br/>知道六种部件、teacher forcing、KV cache、prefill / decode、`c_attn`、梯度累积这些名词 |
| 掌握 | A 组能不翻书算出 8 题以上<br/>B 组能说出每题用了哪几篇的什么<br/>拿到一个 `config.json` 能数出参数、报出每一站的形状；能在 `model.py` / `train.py` 里指出每个公式在哪一行 |
| 能教人 | C 组每题能给出全部要点并预判追问<br/>能解释几个反直觉结论为什么成立：参数主要在 FFN、mask 不给位置、多头不增加 FLOPs、KV cache 只对 causal 模型成立、训练时参数反而是显存里最小的一项、更深不一定更好、单独关掉一个头几乎没有影响 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 5 题、C 组每题能说出一半以上要点。没过的部分回到第二章对应篇的「必记」，再回该篇正文；形状说不清的先回[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)，把六种部件的输入输出形状重画一遍——其余五篇的形状都是从那张图推出来的。

## 六、下一步

本系列只讨论经典 GPT-2 结构的原理、数据流与最小实现。以下内容与它紧邻，但不在范围内：

- **今天的结构改动**：RMSNorm、RoPE 的推导与外推、SwiGLU、GQA / MLA、长上下文、MoE、MTP、投机解码、浮点格式。本系列只在[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)末尾列出 Llama 相对 GPT-2 的五处改动，在[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)末尾列出 nanoGPT 的后继者 nanochat 换掉了哪些部件；逐项展开与算量 / 访存 / Roofline 的账在主线的下一站[《现代 LLM 结构：从 GPT-2 到今天的演进》](/llm-architecture-evolution-roadmap-from-gpt2.html)——它把本系列的 GPT-2 看成一组可替换的槽位，逐个讲 Llama 之后改了什么、改动怎样改变算量与显存。
- **真实预训练**：BPE 分词与词表大小、数据抓取与去重、scaling law、训练配方与 loss spike。本系列用字符级分词和 1 MB 文本走通流水线；[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)那 1 MB 文本换成 15T token 时差什么，在[《预训练：从 tokenizer 到训练配方》](/pretraining-from-tokenizer-to-training-recipe.html)。
- **前置的深度学习基础**：反向传播、激活函数、初始化与归一化、优化器、RNN。本系列直接使用它们的结论，推导在[《深度学习基础：从反向传播到残差》](/deep-learning-foundations.html)。
- **kernel 内部**：FlashAttention 怎样不写出 $$[T, T]$$ 的表、Tensor Core 为什么要 64 对齐。本系列只说它省了什么，实现在[《GPU Kernel 工程：从 CUDA 执行模型到 FlashAttention》](/gpu-kernel-engineering.html)。
- **多卡训练**：DDP 之外的张量 / 流水 / 序列 / 专家并行、ZeRO、分布式 checkpoint 与容错。[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)只读到 DDP 与单文件 `ckpt.pt`；其余在[《大规模训练工程：从并行策略到容错恢复》](/large-scale-training-from-parallelism-to-fault-tolerance.html)。
- **推理服务**：KV cache 的内存管理（PagedAttention）、continuous batching、调度。[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)只讲 KV cache 为什么成立和多大；服务端的工程在[《大模型推理系统揭秘：从 vLLM 看 LLM Serving Infra 核心技术》](/deep-dive-into-vllm.html)。
- **训练之后**：SFT、RLHF / RLVR，以及采样策略、约束解码。见[《后训练：从 SFT 到可验证奖励》](/post-training-from-sft-to-verifiable-rewards.html)与[《高效推理与压缩（算法侧）：解码、投机、量化与 KV》](/efficient-inference-and-compression-for-llms.html)。
- **地图定位**：本系列在[《AI 算法工程师学习地图》](/ai-algorithm-engineer-learning-roadmap.html)的 L4，也是[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)的前置知识。

回到总纲：[《Transformer 原理与实现：从论文到手搓 GPT-2》](/transformer-and-llm-structure-implementation-and-evolution.html)。

[^q0]: 六篇各一个核心问题，即总纲分章导读里的六问：一个编号经过哪六种部件变成词表上的分布、少了哪个会怎样（[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)）；为什么一次前向有 $$T$$ 个训练信号、参数怎么改（[《一个 token 的旅程（上）》](/transformer-token-journey-training.html)：一次前向有 $$T$$ 行预测，causal mask 让每一行都能当样本，反向给梯度，AdamW 决定改多少）；为什么推理时旧 token 不用重算（[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)：KV cache）；能加载 GPT-2 权重、能训能生成的 Transformer 最少写哪些东西（[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)：四个类不到 90 行，加 `GPT` 的周边）；从 1.1 MB 文本到会续写的模型每一步代码在哪、改层数会怎样（[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)：参数与耗时线性增长，训练量不够时 loss 几乎不变）；训好的模型里每一层、每个头在做什么、关掉一个会怎样（[《打开训好的 GPT-2》](/inside-a-trained-gpt2-heads-layers-and-ablation.html)：少数头分工明确，单独关一个几乎没有影响，关掉一整类就不能用）。详见[第二章](#二逐篇回顾)。

[^q1]: $$\text{softmax}(QK^\top/\sqrt d + M)V$$，打分沿特征维、加权沿 token 维求和；$$d = 4$$ 手算 t2 权重 $$(0.27, 0.27, 0.45)$$；FFN 占一层 2/3；GPT-2 small 124,439,808（nanoGPT 报 123.65M）；随机初始化 loss ≈ $$\ln V$$（2.78 / 10.8 / 4.17）；decode 一步读权重 0.12 ms、算 0.0008 ms（B=1）；步末长度 1,024 时 KV 读写 0.019 ms（B=1）或 0.604 ms（B=32），均为峰值粗算；KV cache Llama-3-8B 128 KiB / token、快 4.2 倍；Llama-3-8B 8K 训练激活 41 GiB + 朴素权重表 128 GiB；HF 对拍 $$9 \times 10^{-5}$$；`c_proj` 除 $$\sqrt{2L}$$（0.0041）；每 token 855M FLOPs；每次迭代 491,520 token；莎士比亚实跑的 val loss 从 4.17 降到 1.92；2 / 4 / 8 层几乎一样；GPT-2 small 在 WikiText-2 上 loss 3.58，关掉全部 attention 6.76、全部 FFN 7.80。详见[第一章](#一总览系列回答的问题与主线)、[第三章](#三贯穿全系列的几条线)。

[^q2]: 用第五章的自测：A 组 11 题判断与计算（至少 8 题）、B 组 5 题跨篇综合（至少 4 题）、C 组 7 道面试题（每题说出一半以上要点）；D 组的表给出「读过 / 掌握 / 能教人」三级的表现。详见[第五章](#五通关自测)。
