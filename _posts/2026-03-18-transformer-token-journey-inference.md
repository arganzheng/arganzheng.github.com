---
layout: post
series: transformer-and-llm
title: "Transformer 原理与实现（03）：一个 token 的旅程（下）——推理线：从 prompt 到逐个 token"
subtitle: "A Token's Journey, Part 2: Inference, from Prompt to One Token at a Time"
tags: [Transformer, LLM, AI, AI-Infra]
catalog: true
date: 2026-03-18 12:00:00
updated: 2026-12-31
---

> **更新 @2026-12-30**：本文实测用的是 PyTorch 2.15（2026-10-28 发布），引用的是 vLLM v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **本篇在系列中的位置。** 《Transformer 原理与实现》系列的第三篇。[《一个 token 的旅程（上）》](/transformer-token-journey-training.html)讲参数怎样训练出来，本篇讲训练好之后怎样用它生成文字；[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)再把这两篇对应到代码。完整地图见[总纲](/transformer-and-llm-structure-implementation-and-evolution.html)。

[《一个 token 的旅程（上）》](/transformer-token-journey-training.html)讲训练，得到的结论是：一段 $$T$$ 个 token 的文本前向一次，每个位置都有一行分数、一个答案，于是有 $$T$$ 个 loss；反向把它们变成每个参数的梯度，AdamW 据此改一步，反复很多步，参数就从随机数变成有用的值。

它留下一个问题：**参数定下来之后，怎样用它写出一段话？** 一次前向只给出一个词，要写一整句，就得把给出的词接到末尾，再算一次，如此反复。这就是**推理**，也是一个 token 的旅程的后一半。

它和训练用的是同一个模型、同一种前向，做法却差得很远。训练时几千个 token 一起进去，每个位置都要预测；推理时一个 token 一个 token 地往外给，而且第一个字慢、后面的字快。

本篇要回答的核心问题是：

> **推理时为什么前面的 token 不用重算——KV cache 里存的是什么、省了什么、花了什么？[^q0]**

## 一、总览：从 prompt 到逐个 token

本文从最直接的生成办法开始，每一章解决前一章留下的问题，最后把推理和上一篇的训练放回同一张结构图对照。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先用最直接的办法生成，再用 KV cache 让它快起来，最后与训练对照
flowchart TB
    subgraph P["先生成出来（第二、三章）"]
        direction TB
        A["<b>生成是一个循环（第二章）</b><br/>• 每圈只用最后一行 logits<br/>• 聊天就是补全一份对话剧本"]
        B["<b>采样（第三章）</b><br/>• 贪心：总取概率最大的<br/>• 温度、top-k、top-p：改分布再抽<br/>• 训练为什么不需要采样"]
        A -->|"一行分数怎样定出一个 token"| B
    end
    subgraph Q["再让它快起来（第四至六章）"]
        direction TB
        C["<b>KV cache（第四章）</b><br/>• 朴素做法重算了什么<br/>• K、V 只由 x 和参数决定<br/>• causal mask 保证 x 不变<br/>• 存什么、怎样读写、代码"]
        D["<b>prefill 与 decode（第五章）</b><br/>• 两个阶段各送进什么<br/>• decode 一步读写了什么"]
        E["<b>快慢与显存（第六章）</b><br/>• 第一个字慢，后面的字快<br/>• 拼 batch、实测、显存"]
        C -->|"第一步写满，之后每步加一行"| D
        D -->|"两个阶段的时间花在哪"| E
    end
    F["<b>上下文长度（第七章）</b><br/>• 结构上限与训练用过的长度<br/>• 长到上限之后"]
    G["<b>训练与推理对照（第八章）</b><br/>• 训练的前向、prefill、decode 三种走法<br/>• 各算多少、留下什么、留多久"]
    B -->|"能生成了，但每圈重算整段"| C
    E -->|"cache 能一直加长吗"| F
    F -->|"和上一篇的训练放在一起看"| G
    classDef gen fill:#e3f2fd,stroke:#1565c0;
    classDef fast fill:#fff3e0,stroke:#ef6c00;
    classDef len fill:#f4f4f4,stroke:#888;
    classDef cmp fill:#e8f5e9,stroke:#2e7d32;
    class A,B gen;
    class C,D,E fast;
    class F len;
    class G cmp;
```

下图是一次推理请求从头到尾的过程：

![推理时参数冻结：prompt 先做一次 prefill 并把每层的 K、V 写进 cache，然后在「只取最后位置的分布采样一个 token」与「只喂这 1 个 token 做 decode、读写 KV cache」之间循环，直到 EOS](/img/in-post/transformer-token-journey-inference-loop.svg)

图里的名词现在不用都懂。第一遍只看箭头：第 ③、④ 步来回转，每转一圈，多一个 token。

| 章 | 前面留下的问题 | 这一章的内容 |
|---|---|---|
| 二 | 一次前向只给出下一个 token | 生成是一个循环 |
| 三 | 每圈得到的是一个分布，不是一个 token | 采样：贪心、温度、top-k、top-p<br/>训练为什么不需要采样 |
| 四 | 每圈都把整段序列重新前向一遍 | 朴素做法重算了什么<br/>KV cache：旧 token 的 K、V 算一次存下来 |
| 五 | 第 1 步要算整个 prompt，之后每步只算 1 个 token | prefill 与 decode 两个阶段 |
| 六 | 两个阶段各有多快，存 K、V 要花多少显存 | 快慢与显存 |
| 七 | 序列越来越长 | 最长能到多少，到了上限怎么办 |
| 八 | 同一个模型，训练和推理差在哪几个方框 | 训练的前向、prefill、decode 三种走法对照 |
| 九、十 | — | 小结、自测（八道题） |

Table: 本文的章节安排：每一章解决前一章留下的问题

**本文的玩具模型**与[上一篇的](/transformer-token-journey-training.html#一总览训练的一步)是同一个：词表 $$V = 16$$，每个向量 $$d = 8$$ 维，2 个 block，每层 2 个头，位置表 `wpe` 8 行。词表里只有编号，没有对应的词；下文的形状和数字都是实际跑出来的。

## 二、生成是一个循环

### 1. 循环的四步

一次前向给出下一个 token 的分布。要写出一句话，就把定出的 token 接到末尾，再算一次：

1. 把 prompt（用户给的那段文字）当作初始的序列；
2. 把序列送进模型，取**最后一个位置**的分布；
3. 从分布里定出一个 token，接到序列末尾；
4. 回到第 2 步，直到抽到结束符（EOS，end of sequence）或达到长度上限。

**例子**：nanoGPT 载入 GPT-2 small 的权重，prompt 是 `The meaning of life is`（5 个 token），每步取概率最大的 token，生成的前 5 步：

| 步骤 | 这一步之前的序列 | 抽出的 token | 之后的序列 |
|---|---|---|---|
| 1 | The meaning of life is | not | The meaning of life is not |
| 2 | The meaning of life is not | the | The meaning of life is not the |
| 3 | The meaning of life is not the | same | The meaning of life is not the same |
| 4 | The meaning of life is not the same | as | The meaning of life is not the same as |
| 5 | The meaning of life is not the same as | the | The meaning of life is not the same as the |

Table: GPT-2 small 续写 The meaning of life is 的前 5 步：每步抽出 1 个 token，接到序列末尾

生成 12 个 token 之后的序列是 `The meaning of life is not the same as the meaning of death.\n\nThe`（输出取自[《手搓 GPT（上）》的「用 GPT-2 的权重生成一段文字」一节](/nanogpt-model-py-line-by-line.html#4-用-gpt-2-的权重生成一段文字)）。

### 2. 每一圈只用最后一行 logits

上面的表看的是序列怎样变长，这里看一圈里面发生了什么。玩具模型走两步，prompt 是 `[3, 7, 1]`，每步取概率最大的 token：

| 步骤 | 送进模型的序列 | 得到几行 logits | 最后一行里概率最高的三个 token | 抽出 |
|---|---|---|---|---|
| 1 | 3、7、1 | 3 行，只用最后 1 行 | 14：0.0701<br/>10：0.0687<br/>7：0.0650 | 14 |
| 2 | 3、7、1、14 | 4 行，只用最后 1 行 | 0：0.0698<br/>14：0.0697<br/>7：0.0676 | 0 |

Table: 玩具模型生成的前两步：每步送进整段序列，只用最后一行

**说明**：

- 前面几行 logits 没有用到。它们预测的 token 就在序列里，是已知的。训练时每一行都有答案要对，所以每一行都用；这是推理和训练的第一个差别。
- 这个玩具模型只在一个 batch 上更新过 1 步，16 个 token 的概率都在 $$1/16 = 0.0625$$ 附近，抽出哪个没有意义，这里看的是流程。

### 3. 聊天就是补全一份对话剧本

聊天产品用的也是这个循环，区别只在 prompt 怎么排。程序把系统说明和用户的话排成一份剧本，停在「助手：」后面，让模型接着往下写：

```text title='排成剧本的 prompt'
下面是用户与 AI 助手的对话，助手的回答准确、简短。
用户：法国的首都是哪里？
助手：
```

| 步骤 | 剧本的最后一行 | 抽出的 token |
|---|---|---|
| 1 | 助手： | 巴黎 |
| 2 | 助手：巴黎 | 。 |
| 3 | 助手：巴黎。 | 结束符 |

Table: 模型一个 token 一个 token 地补完助手的那句话（示意）

**说明**：

- 抽到结束符，循环停下，程序把「巴黎。」显示给用户。用户再说一句，程序就把这句话接到剧本末尾，再写上「助手：」，从头走同一个循环。所以模型每次读到的都是到目前为止的整份对话。
- 真实的模型一般用专门的特殊 token 标出每句话是谁说的、在哪里结束，作用和这里的「用户：」「助手：」相同。

> [!NOTE] 只做过预训练的基座模型不一定会这样回答
> 它学的是续写各种文本，看到一个问题，可能接着写出更多问题。要再用对话数据训练过，它才会稳定地以助手的身份回答，并在答完时输出结束符（[《深度模型演进史》的「2017 之后：从 Transformer 到大语言模型」一节](/evolution-of-deep-models-from-perceptron-to-transformer.html#2017-之后从-transformer-到大语言模型)）。

## 三、采样：从分布里抽一个 token

上一章的例子每步都取概率最大的 token。这一章看还有哪些做法，各自把概率变成什么样，最后看训练为什么用不着它们。

### 1. 贪心与采样

- **贪心**：每次取概率最大的。同样的输入每次给出同一个 token，生成的文本容易重复。两个 token 的概率完全相同时，由实现决定取哪个，通常是编号小的那个。
- **采样**：按概率随机抽。概率 0.244 的 token，平均每 100 次抽到 24 次左右。实际用的多是这一种。

玩具模型刚更新 1 步时 16 个概率几乎一样，看不出差别。下图换一个有高有低的分布：[《一个 token 的旅程（上）》的「更新之后，概率和 loss 怎样变」一节](/transformer-token-journey-training.html#4-更新之后概率和-loss-怎样变)里更新 20 步之后位置 0 的 16 个分数。先看前两种做法，「贪心」和「温度 1」（分数原样过 softmax，按概率抽）：

![同一组分数上的五种做法。16 个分数里 token 3 最高（1.51），其次是 token 8（0.93）、token 0（0.20）。贪心直接选 token 3；温度 1 时 token 3 的概率是 0.244、token 8 是 0.138；温度 0.5 时分数变成 3.01、1.87，概率 0.548、0.174；温度 2 时分数变成 0.75、0.47，概率 0.131、0.099；top-k = 3 时第 3 名之后的分数改成 −∞，剩下三个的概率是 0.545、0.307、0.148](/img/in-post/transformer-02-sampling-five-ways.svg)

### 2. 温度：softmax 之前先除一个数

温度 $$\tau$$ 除在分数上，再过 softmax：

$$
p_i = \frac{e^{z_i / \tau}}{\sum_j e^{z_j / \tau}}
$$

看图里 token 3 和 token 8 的分数，原来是 1.51 和 0.93，差 0.57（按未舍入的分数算）：

| 温度 | 除过之后的分数 | 差多少 | token 3 的概率是 token 8 的几倍 |
|---|---|---:|---:|
| 0.5 | 3.01 和 1.87 | 1.15 | $$e^{1.15} = 3.15$$ |
| 1 | 1.51 和 0.93 | 0.57 | $$e^{0.57} = 1.77$$ |
| 2 | 0.75 和 0.47 | 0.29 | $$e^{0.29} = 1.33$$ |

Table: 温度改变分数之差，分数之差决定概率之比

温度小于 1，差距被拉大，概率向高分的 token 集中；大于 1，差距缩小，分布变平。温度趋近 0，就是贪心。

### 3. top-k：只留前 k 名

温度再低，概率很小的 token 也有机会被抽到。top-k 把第 $$k$$ 名之后的分数改成 $$-\infty$$，它们的概率就是 0，剩下的概率重新加起来等于 1。图里 $$k = 3$$ 时，留下的三个原来是 0.244、0.138、0.066，加起来是 0.448，各除以 0.448 得到 0.545、0.307、0.148。

top-p 的想法相同，按累计概率截断：从高到低加，加够 $$p$$ 就停，后面的去掉。在同一组概率上取 $$p = 0.5$$：

| 从高到低 | 概率 | 累计 | 留不留 | 重新归一之后 |
|---|---:|---:|---|---:|
| token 3 | 0.244 | 0.244 | 留 | 0.475 |
| token 8 | 0.138 | 0.382 | 留 | 0.268 |
| token 0 | 0.066 | 0.448 | 留 | 0.128 |
| token 13 | 0.066 | 0.514 | 留，加到这里够 0.5 了 | 0.128 |
| 其余 12 个 | 0.486 | 1 | 去掉 | 0 |

Table: top-p = 0.5 时留下哪几个 token

top-k 每次固定留 $$k$$ 个。top-p 留几个随分布变：模型很有把握时，第一名自己就超过 $$p$$，只留 1 个；拿不准时概率分散，留下的就多。

### 4. 实际抽 10 次

五种做法在同一组分数上各抽 10 次：

| 做法 | token 3 的概率 | 抽 10 次的结果 | 抽到几种 token |
|---|---:|---|---:|
| 贪心 | — | 每次都是 3 | 1 |
| 温度 1 | 0.244 | 15、8、5、13、8、10、3、3、8、3 | 6 |
| 温度 0.5 | 0.548 | 3、3、3、5、3、3、3、3、6、8 | 4 |
| 温度 2 | 0.131 | 3、9、1、7、3、8、8、10、11、3 | 7 |
| top-k = 3 | 0.545 | 8、3、3、3、3、8、3、3、8、3 | 2 |

Table: 同一组分数上五种定出 token 的做法（`token_journey.py` 的输出）

换到 GPT-2 small，同一个 prompt `The meaning of life is` 用三种设置各生成 12 个 token（输出取自[《手搓 GPT（上）》的「用 GPT-2 的权重生成一段文字」一节](/nanogpt-model-py-line-by-line.html#4-用-gpt-2-的权重生成一段文字)，代码在同一篇的[「generate」一章](/nanogpt-model-py-line-by-line.html#九generate温度top-k采样)逐行讲）：

| 设置 | 生成的序列 |
|---|---|
| 温度 0.0001（相当于贪心） | The meaning of life is not the same as the meaning of death. |
| 温度 1.0，top-k = 50 | The meaning of life is as much in the beginning as it is in the end, |
| 温度 1.5，top-k = 50 | The meaning of life is far different of late times: A person who is going through |

Table: GPT-2 small 上同一个 prompt 在三种采样设置下的续写

采样时同一个 prompt 每次生成的结果不同。评测要能复现，就固定随机种子，或者用贪心。

### 5. 训练为什么不需要采样

训练和推理都要先算出同一种东西：下一个 token 的概率分布。算法也一样：模型前向给出一行 logits，词表里每个 token 一个分数；[softmax](/transformer-token-journey-training.html#2-一个位置的-loss-怎么算) 再把这行分数变成概率。

拿到分布之后，两边的方向正好相反：

- **推理：已知分布，求 token。** 下一个 token 还没有写出来，要按 16 个概率抽出一个。概率最大的 token 3 只是更容易抽到，不是每次都抽到。
- **训练：已知 token，求它的概率。** 下一个 token 就在原文里，拿它的编号当下标去分布里查，看模型给了它多大的概率，再算成 loss。

![推理和训练先算出同一种概率分布，再往相反的方向用。上段两边共用：模型前向得到 16 个 logits，token 3 的分数 1.51 最高，softmax 把它们变成 16 个概率，token 3 是 0.244。左下是推理：从分布按概率采样，这一次抽到 token 3，接到末尾当下一个输入；换一次也可能抽到别的。右下是训练：拿正确答案 3 当下标查第 3 格，得到 probs\[3\] = 0.244，取负对数得到 loss 1.41](/img/in-post/transformer-token-journey-inference-sampling-vs-loss.svg)

采样回答的是「下一个 token 是谁」，训练时这个问题早有答案，所以用不着采样：

| | 推理 | 训练 |
|---|---|---|
| 已知什么 | 概率分布 | 概率分布，以及原文里的下一个 token |
| 求什么 | 下一个 token | 这个 token 的概率 $$p$$，再算 $$-\ln p$$ |
| 下一个输入从哪来 | 刚抽出的 token | 原文里的 token（[teacher forcing](/transformer-token-journey-training.html#四teacher-forcinglogits--t-个-loss)），$$T$$ 个输入一次送进去 |

Table: 同一个分布，推理和训练各怎样用

如果训练时也先采样，再看抽得对不对，会有两个问题：

1. **丢掉信息。** 图里的正确答案是 token 3，[loss 是](/transformer-token-journey-training.html#2-一个位置的-loss-怎么算) $$-\ln 0.244 = 1.41$$，概率高一点或低一点，loss 都跟着变：越接近 1，loss 越接近 0；越小，loss 越大。反向传播据此把参数往「增大 token 3 的分数」的方向推。改成采样，结果只剩「对」或「错」，而且每次不一样：上面温度 1 的 10 次里，第一次抽到 15 是错，第七次抽到 3 是对，可模型的参数一个都没有变。
2. **没有梯度。** 采样得到的是一个编号。把某个分数改动一点点，编号要么不变，要么突然跳到另一个，反向传播走不过去。

例外是预训练之后的强化学习。那时没有现成的答案，要让模型自己写出完整的回答，再按得分调整参数，所以训练过程里也要采样，梯度也换一种办法算。

## 四、KV cache：为什么旧 token 不用重算

能生成了，但每圈都把整段序列重新前向一遍。这一章先看重算了多少、重算出来的数变没变，再看怎样只算一次。

### 1. 朴素做法在浪费什么

[第二章](#二生成是一个循环)的循环每一步都把**整段序列**送进模型。nanoGPT 的 `generate` 就是这样写的。下图是玩具模型从 `[3, 7, 1]` 开始生成 5 个 token，上半边是每步送进去的 token，下半边是前两步在 attention 里算出的 K：

![朴素做法的生成。上：玩具模型从 3、7、1 开始贪心生成 5 步，每步送进整段序列，依次是 3、4、5、6、7 个 token，一共算 25 个位置，其中 18 个上一步已经算过。下：第 1 步和第 2 步在第 0 层、第 1 层算出的 K，token 3、7、1 的三行完全相同，第 2 步只多出 token 14 的一行](/img/in-post/transformer-token-journey-inference-naive-recompute.svg)

**说明**：

- 蓝色是这一步新送进来的 token，红色是上一步已经算过、这一步又算一遍的。5 步一共算 25 个位置，真正新的只有 7 个。
- 看下半边第 0 层的 K：token 3 那一行，第 1 步是 (−0.018, −0.095, −0.008, −0.030)，第 2 步还是这 4 个数。token 7、token 1 也一样，第 1 层同样如此。第 2 步花力气重算出来的，和上一步扔掉的一个数都不差。

序列越长，浪费越多。prompt 有 $$T$$ 个 token，第 $$i$$ 步要算 $$T + i - 1$$ 个位置：

```python title='朴素做法生成 k 个 token，累计前向多少个位置'
def positions_without_cache(T, k):
    total = 0
    for i in range(1, k + 1):       # 第 i 步
        total += T + i - 1          # 把当前整段序列重新前向一遍
    return total                    # = k·T + k(k-1)/2
```

$$T = 3$$、$$k = 5$$ 时是 25；$$T = 256$$、$$k = 256$$ 时是 98,176。式子里有 $$k^2$$，生成的长度翻倍，后一项变成约 4 倍。

### 2. K、V 只由这个位置的 x 和参数决定

上图里旧的 K 没有变，不是巧合。位置 $$i$$ 的 K、V 是这样算的：

$$k_i = x_i W_K, \qquad v_i = x_i W_V$$

式子里只有两样东西：这个位置自己的向量 $$x_i$$（attention 的输入），和参数 $$W_K$$、$$W_V$$。别的 token 不出现在式子里。

用[《Transformer 长什么样》的 attention 六步手算](/transformer-architecture-from-a-sentence-to-the-next-token.html#3-六步手算d--4t--3)里 $$d = 4$$、3 个 token 的例子，看位置 1：在末尾追加第 4 个 token $$t_3 = (0, 1, 1, 0)$$，前后各算一遍 $$k_1$$、$$v_1$$。

![位置 1 的 K、V，追加新 token 前后各算一遍。左边序列是 t0、t1、t2，右边末尾多了 t3。两边都只拿 x1 = (0, 1, 0, 1) 乘 W_K 得到 k1 = (0, 1, 0, 2)，乘 W_V 得到 v1 = (0, 1, 0, 1)，结果相同；t0、t2、t3 没有参与](/img/in-post/transformer-token-journey-inference-kv-from-xi.svg)

推理时参数不变，所以 **$$x_i$$ 不变，$$k_i$$、$$v_i$$ 就不变**。剩下的问题是：来了新 token，$$x_i$$ 会不会变？

### 3. causal mask 保证 x 也不变

$$x_i$$ 从哪来，要分两种情况：

- **第 0 层**：$$x_i$$ 来自 token $$i$$ 自己的 embedding 和位置 embedding，和别的 token 无关，本来就不会变。
- **第 1 层起**：$$x_i$$ 来自上一层位置 $$i$$ 的输出。上一层的 attention 混进了别的 token 的信息，如果其中包括新 token，$$x_i$$ 就变了。

causal mask 挡住的正是第二种情况：位置 $$i$$ 只能看自己和左边，新 token 总是接在右边（[《算法工程师的数学（04）：概率入门》](/probability-basics-language-model-as-conditional-distribution.html)用图讲过这条因果性）。还是上面的例子，追加 $$t_3$$ 之后把 attention 再算一遍，有 mask 和没有 mask 各算一次：

![末尾追加 t3，旧的三行输出变不变。有 causal mask：t0、t1、t2 看 t3 的格子都被遮住，三行输出追加前后完全相同，下一层的 K、V 也不变，可以存。没有 mask：t0、t1、t2 对 t3 的权重是 0.114、0.258、0.215，三行输出全变，下一层的 K、V 全要重算](/img/in-post/transformer-token-journey-inference-causal-mask-keeps-x.svg)

四次计算的输出放在一起：

| | t0 的输出 | t1 的输出 | t2 的输出 | t3 的输出 |
|---|---|---|---|---|
| 有 mask，3 个 token | (1, 0, 1, 0) | (0.12, 0.88, 0.12, 0.88) | (0.73, 0.73, 0.27, 0.27) | — |
| 有 mask，追加 t3 后 | (1, 0, 1, 0) | (0.12, 0.88, 0.12, 0.88) | (0.73, 0.73, 0.27, 0.27) | (0.67, 0.66, 0.54, 0.12) |
| 无 mask，3 个 token | (0.92, 0.43, 0.57, 0.08) | (0.43, 0.92, 0.08, 0.57) | (0.73, 0.73, 0.27, 0.27) | — |
| 无 mask，追加 t3 后 | (0.82, 0.49, 0.62, 0.07) | (0.32, 0.94, 0.32, 0.43) | (0.57, 0.78, 0.43, 0.22) | (0.67, 0.66, 0.54, 0.12) |

Table: 追加一个 token：有 causal mask 时前三行输出一个数都不变，没有 mask 时全变了

**说明**：

- **有 mask**：t0、t1、t2 不看 t3，前三行一个数都没有变。
- **没有 mask**（encoder 那种双向 attention）：每个旧 token 都去看新来的 t3，三行全变。
- **从一层推到所有层**：attention 之后的残差相加、LayerNorm、FFN 都是每个位置各算各的，不会把新 token 的信息带给旧位置。所以这一层旧位置的输出不变，下一层旧位置的 $$x$$ 就不变，它们的 K、V 也不变；一层一层推上去，**所有层**的旧 K、V 都不变。

这条性质只对 causal 模型成立。双向模型每来一个新 token 都得把整段重算，没法这样缓存。

### 4. cache 里存什么：每层一对 K、V

既然不变，就算一次，存下来。存的地方叫 **KV cache**。下图是玩具模型（2 层、每层 2 个头）读完 prompt `[3, 7, 1]` 之后的 cache：

![KV cache 的结构。玩具模型 2 层，每层一个 K、一个 V，形状都是 [1, 2, 3, 4]，每个头一片。放大第 0 层第 0 个头：K、V 各 3 行，对应 token 3、7、1，每行 4 个数，下一个 token 追加成第 4 行。形状依次是 1 个请求、2 个头、已有 token 数 3、每个头 4 维。q 只在算自己的输出时用一次，不在 cache 里](/img/in-post/transformer-token-journey-inference-cache-layout.svg)

**说明**：

- **每层一对**：每一层的 $$W_K$$、$$W_V$$ 不同，$$x$$ 也不同，算出的 K、V 就不同，所以每层各存一份。
- **形状**是 $$[B, h, \text{已有 token 数}, d_h]$$，$$d_h = d / h$$ 是每个头的维度。四个数里只有「已有 token 数」会变，每生成一步加 1。
- **一共多少个数**：2 层 × 2（K 和 V）× 2 个头 × 3 个 token × 4 维 = 96 个。每多一个 token，再加 32 个。换成真实模型是多少显存，见[第六章第 6 节](#6-代价每个-token-都要占一份显存)。
- **什么时候有、什么时候没有**：请求开始时是空的，请求结束时释放。

**Q 为什么不用存**，看一个 token 的 q、k、v 各被谁用到：

| | 谁来用 | 用几次 | 存不存 |
|---|---|---|---|
| $$q_i$$ | 只有位置 $$i$$ 自己：拿它去和各行 K 打分 | 1 次，算完位置 $$i$$ 的输出就没用了 | 不存 |
| $$k_i$$ | 位置 $$i$$ 和它右边的每个位置：和它们的 q 打分 | 之后每一步都要 | 存 |
| $$v_i$$ | 位置 $$i$$ 和它右边的每个位置：按权重加进它们的输出 | 之后每一步都要 | 存 |

Table: 同一个 token 的 q、k、v 各被谁用到

### 5. 怎样读写：第 1 步写满，之后每步追加一行

有了 cache，生成分成两种步：

- **第 1 步**：cache 是空的，整个 prompt 一起送进去，和原来一样算，顺便把每层每个 token 的 K、V 写进 cache。这一步叫 **prefill**（预填充）。
- **之后每一步**：只送进上一步抽出的 **1 个** token，算它自己的 q、k、v；k、v 追加到 cache 末尾，q 去和 cache 里全部 K 打分，再对全部 V 加权求和。这一步叫 **decode**（解码）。

下面的动画沿用[第 2 节](#2-kv-只由这个位置的-x-和参数决定)的 $$d = 4$$ 例子：prefill 写入 3 行 K、V；decode 只送入 $$t_3$$、只算它这一行，k、v 追加成 cache 的第 4 行，前 3 行原样不动。

{% include anim.html name="transformer-token-journey-inference-kv-append-steps" title="prefill 写入 cache、decode 只算新 token 一行并追加的逐步演示（缩小为 d = 4 单头，prefill 3 个 token、decode 1 个）" %}

### 6. 代码：attention 里接上旧的 K、V

读写 cache 发生在 attention 里，算出 q、k、v 之后、打分之前。mask 也要跟着取对应的几行：

```python title='attention 里：接上旧的 K、V，mask 取最后 T 行'
if cache["k"] is not None:                               # decode：把旧 K、V 接在前面
    k = torch.cat([cache["k"], k], dim=2)                # [B, h, 旧长度 + 1, d_h]
    v = torch.cat([cache["v"], v], dim=2)
cache["k"], cache["v"] = k, v                            # 存回去，下一步接着用
S = k.size(2)                                            # K 的行数：已有的 token 加上这次送进的 T 个
att = (q @ k.transpose(-2, -1)) / math.sqrt(d_h)         # [B, h, T, S]：decode 时 T = 1
att = att.masked_fill(mask[:, :, S - T:S, :S] == 0, float("-inf"))   # 下三角 mask 的最后 T 行、前 S 列
```

还有一处在 attention 之外：新 token 查位置表时，行号要从 cache 里已有的 token 数算起。

```python title='模型的 forward 里：位置编号从已有的 token 数算起'
pos = torch.arange(pos_offset, pos_offset + T)           # prefill：pos_offset = 0；decode：已有的 token 数
x = wte(idx) + wpe(pos)
```

**说明**：

- **位置编号漏改，程序不报错，结果却是错的。** decode 每步只送进 1 个 token，仍写 `torch.arange(T)` 的话，编号永远是 0，每个新 token 都被当成序列的第一个。
- **mask 取哪几行**：prefill 时 $$S = T$$，取到的就是整张下三角。decode 时 $$T = 1$$，取到的是第 $$S - 1$$ 行，这一行全是 1，一个格子都不遮：历史 token 都在新 token 的左边。

用不用 cache，生成的序列必须完全相同，不同就是实现错了：

```text title='有无 cache 的生成结果完全一致'
  无 cache 生成: [3, 7, 1, 14, 0, 0, 0, 0]
  有 cache 生成: [3, 7, 1, 14, 0, 0, 0, 0]
  两者一致: True
```

### 7. 用与不用，差别在每步送进什么

| 做法 | 每一步送进模型的 | 前面的 token 怎样起作用 |
|---|---|---|
| 不用 KV cache（nanoGPT 的 `generate`） | 整段序列：prompt 加上已生成的全部 token | 每一步都重新算一遍 |
| 用 KV cache（本文的玩具模型、推理引擎） | 第 1 步是整个 prompt，之后每步只有刚抽出的 1 个 token | 它们的 K、V 已经存在 cache 里，新 token 做 attention 时去读 |

Table: 每一步送进模型的是整段还是 1 个 token，取决于用不用 KV cache

> [!NOTE] Java 经验参照：KV cache 是 memoization，不是可淘汰的缓存
> KV cache 的做法与 memoization 相同：结果只由输入决定，算一次存下来，以空间换时间。它与 Caffeine、Redis 这类缓存的差别在于条目不能随意淘汰：之后每一步 decode 都要读**全部**历史 token 的 K、V，缺一个 token 的份，新 token 的输出就是错的。显存不够时只能把整条请求的 cache 释放掉，之后从 prompt 重新 prefill。

### 8. 训练为什么不需要 KV cache

KV cache 省掉的是「同一段前文在相邻两次前向里重复算」的那部分，训练里没有这种重复：

1. 训练的一段数据只前向一次。$$T$$ 个位置的 K、V 在这一次前向里各算一次，同一次前向里就被右边的位置读过了：打分表有 $$T$$ 行，每一行读的都是这一份 K。没有第二次前向来重用它们。
2. 存到下一步也用不上。下一步换了一个 batch，token 不同；参数也刚被优化器改过，$$k_i = x_i W_K$$ 里的 $$W_K$$ 变了，旧的 K、V 和新的参数对不上。
3. 训练的前向也留着 K、V，但那是激活值：留给这一步的反向算梯度，反向结束就释放（[《一个 token 的旅程（上）》的「为反向保存的东西」一节](/transformer-token-journey-training.html#3-为反向保存的东西激活值)）。

## 五、prefill 与 decode：生成分成两个阶段

有了 KV cache，第 1 步要算整个 prompt，之后每步只算 1 个 token。这一章看两个阶段各做什么。

### 1. 两个阶段各送进什么、抽出什么

用 The cat sat on the 当 prompt，看两个阶段怎样接起来：

![推理的 prefill 与 decode：prefill 把 The cat sat on the 五个 token 一次算完并把每层的 K、V 存进 cache，取最后一个位置的分布抽出 mat；之后每步 decode 只算新 token 的 Q、K、V，Q 去看 cache 里全部 K，新的 K、V 追加进 cache，cache 从 5 个长到 6、7、8 个](/img/in-post/transformer-02-prefill-decode-kv-cache.svg)

**说明**：

- prefill 一次算 5 个位置，抽出第一个新 token mat。第一个新 token 是 prefill 给的，不是 decode 给的。
- decode 1 送进去的是 mat，抽出的是 because。每一步送进去的，都是上一步抽出来的那个。
- 橙色的格子加起来，每个 token 只过了一次模型。

玩具模型走同样的流程，prompt 是 `[3, 7, 1]`，生成 5 个新 token。它们只需要 1 次 prefill 加 4 次 decode；配套脚本多做了 1 次 decode，把最后抽出的那个 token 也送了进去，所以 cache 最后有 8 行。形状是这样变的：

```text title='玩具模型贪心生成 5 步：prefill 与 decode 的形状'
  prefill：输入 (1, 3)，每层 cache 里 K 的形状 (1, 2, 3, 4)  [B, h, 已有 token 数, d_h]
  decode 第 1 步：输入形状 (1, 1)，cache 里 K 变成 (1, 2, 4, 4)，送入的 token 14
  decode 第 2 步：输入形状 (1, 1)，cache 里 K 变成 (1, 2, 5, 4)，送入的 token 0
  decode 第 3 步：输入形状 (1, 1)，cache 里 K 变成 (1, 2, 6, 4)，送入的 token 0
  ……
  生成: [3, 7, 1, 14, 0, 0, 0, 0]
```

**说明**：

- 最后一行的「生成」是序列：prompt 的 3 个 token 加上 5 个新 token。
- 每行末尾是这一步**送入**的 token，也就是上一步抽出来的那个：14 由 prefill 抽出，在 decode 第 1 步送入。
- 每次 decode 的输入形状都是 (1, 1)，送进模型的只有 1 个 token；cache 里 K 的第三维从 3 长到 8，就是序列的长度。
- `[3, 7, 1]` 之后的第一个 token 14 来自 prefill 的 3 行 logits 里的最后一行，和[第二章第 2 节](#2-每一圈只用最后一行-logits)那张表的第 1 步相同。decode 第 1 步只有 1 行 logits，抽出 0，和那张表的第 2 步相同。

### 2. decode 一步在 attention 里读写了什么

把 decode 第 1 步放大，看第 0 层第 0 个头。灰色的 3 行 K 就是[第四章第 1 节](#1-朴素做法在浪费什么)那张图里 token 3、7、1 的 K：

![decode 第 1 步在 attention 里读写了什么（第 0 层第 0 个头）：cache 里已有 prefill 写入的 3 行 K、3 行 V；新 token 14 只算自己的 q、k、v，k、v 追加成第 4 行，q 与 4 行 K 打分得到 4 个权重，权重乘 V 的 4 行相加得到这个头的输出](/img/in-post/transformer-02-decode-step-attention.svg)

**说明**：

- 进来时 cache 里的 K、V 各有 3 行，是 prefill 写入的。这一步没有重算它们，也没有把 3、7、1 再送进模型。
- `c_attn` 只算了 token 14 这 1 行，得到 q、k、v 各 4 维（$$d_h = d / h = 8 / 2 = 4$$）。k、v 追加到 cache 末尾，K 从 $$[1, 2, 3, 4]$$ 变成 $$[1, 2, 4, 4]$$。
- 打分表只有 1 行 4 格：q 分别与 4 行 K 点积。训练时 $$T = 5$$，打分表是 $$5 \times 5$$，每一行是一个位置的预测；decode 只有最后一个位置要预测，所以只剩一行。
- 这一行的 4 格对应位置 0～3，都在新 token 的左边或者是它自己，没有要遮掉的格子。脚本数出的被 mask 遮掉的格子数：训练 $$T = 5$$ 时每个头 10 个，prefill 3 个，decode 0 个。
- 4 个权重是 0.250、0.250、0.251、0.249，接近平均，因为模型几乎没有训练过。乘 V 的 4 行再相加，输出的第 1 个数是 $$0.250 \times (-0.021) + 0.250 \times (-0.065) + 0.251 \times 0.110 + 0.249 \times (-0.017) = 0.002$$。
- q 用完就丢，后面没有哪一步会再以 token 14 为 query。

## 六、快慢与显存

两个阶段各有多快，时间花在哪里，存 K、V 要付出多少显存。

### 1. 第一个字慢，后面的字快

用聊天产品时，第一个字要等一会儿，后面的字一个接一个很快地出来。这就是两个阶段在时间上的样子：

![一次请求的时间线（示意，不按比例）：先是一大段 prefill，把 T 个 prompt token 一次前向算完，结束时吐出第一个 token mat，这一段就是 TTFT；之后是一串很短的 decode，每段只算 1 个 token、吐出 because、it、was、tired……，相邻两个字的间隔就是 TPOT，每步都要把全部权重从显存读一遍](/img/in-post/transformer-02-prefill-decode-timeline.svg)

**说明**：

- **TTFT**（time to first token，首 token 延迟）：用户等第一个 token 的时间，主要由 prefill 决定。prompt 越长，等得越久。
- **TPOT**（time per output token）：相邻两个 token 之间的间隔，由一次 decode 的耗时决定。也叫 **ITL**（inter-token latency）。

### 2. prefill 计算密集，decode 访存密集

[第五章第 1 节](#1-两个阶段各送进什么抽出什么)的例子里，prefill 一次算 5 个 token，decode 只算 1 个。prompt 长到 1,024 个 token 时，一次 decode 会不会比 prefill 快上千倍？不会，因为 GPU 做一次前向要花两种时间：

- **计算**：做乘法和加法。算几个 token，就花几份。
- **访存**：把权重和 K、V 从显存搬到计算单元。权重不管算 1 个 token 还是 1,024 个，都要全部读一遍。

用 GPT-2 small 在一张 A100（80 GB）上粗算。decode 时 cache 里已有 1,023 个 token；prefill 是 1,024 个 token 的 prompt：

![GPT-2 small 在 A100 上一次前向的时间，按峰值粗算。decode 1 个请求：计算 0.0008 ms，读权重 0.12 ms，读写 KV 0.019 ms，访存是大头。decode 32 个请求拼在一起：计算 0.026 ms，读权重仍是 0.12 ms，读写 KV 0.604 ms，访存是大头。prefill 1,024 个 token：计算 0.82 ms，读权重 0.12 ms，写 KV 0.019 ms，计算是大头。摊到每个 token 的访存时间依次是 0.143、0.023、0.00014 ms](/img/in-post/transformer-02-decode-time-breakdown.svg)

**说明**：

- **decode 是访存密集**：看最上面一组，读权重的时间是计算时间的 150 倍，GPU 的算力几乎都在等数据。
- **prefill 是计算密集**：看最下面一组，权重同样只读一遍，但要算 1,024 个 token，计算时间比读权重和写 KV 都长。
- 两者算的 token 数差 1,024 倍，时间只差 6 倍左右：0.82 ms 对 0.14 ms。

> [!NOTE] 图里的时间怎样算出来
> 时间 = 数量 ÷ 硬件每秒能处理的数量，都按峰值算，不是实测延迟：
>
> - A100 每秒最多做 312 万亿次 bf16 浮点运算，显存每秒最多读写约 2.0 TB（读和写共用）。
> - **读权重**：1.24 亿个参数，每个 2 字节，共 249 MB。$$249\,\text{MB} / 2.0\,\text{TB/s} = 0.12\,\text{ms}$$。
> - **计算**：一个 token 过一遍模型，每个参数做一次乘法、一次加法，约 2.49 亿次运算（先不计 attention 打分）。$$2.49 \times 10^8 / 3.12 \times 10^{14} = 0.0008\,\text{ms}$$。
> - **读写 KV**：每个 token 的 K、V 占 12 层 × 2 × 768 维 × 2 字节 = 36 KiB。读 1,023 个旧的、写 1 个新的，共 37.75 MB，0.019 ms。

### 3. 拼 batch：权重能摊薄，KV 不能

既然 decode 的时间主要花在读权重上，就让一次读取多算几个 token：把多个请求的 decode 拼成一个 batch，每个请求各送 1 个 token。对比图里上面两组：

| 每个 token 摊到的时间 | 1 个请求 | 32 个请求拼在一起 | 变化 |
|---|---:|---:|---|
| 读权重 | 0.12 ms | 0.004 ms | 32 个请求共用一次读取，变成 1/32 |
| 读写 KV | 0.019 ms | 0.019 ms | 每个请求读自己的 cache，不变 |
| 访存合计 | 0.143 ms | 0.023 ms | 约为原来的 1/6 |

Table: decode 拼 batch 前后，每个 token 摊到的访存时间

拼了 32 个之后，KV 的读写（0.604 ms）反过来超过读权重（0.12 ms），成了访存的大头。decode 在这个长度下仍然是访存密集。

推理引擎因此总是把多个请求的 decode 拼在一起。请求随时到达、随时结束，每一步都要重新决定哪些请求进这个 batch，这种做法叫 continuous batching。

### 4. 实测：生成越长，KV cache 省得越多

有 cache 时，prefill 算 $$T$$ 个位置，之后每步 1 个，累计 $$T + k$$ 个，随 $$k$$ 线性增长。和[第四章第 1 节](#1-朴素做法在浪费什么)的朴素做法画在一起：

![生成 k 个 token 累计前向的位置数（prompt 256 个 token）：没有 KV cache 时每步重算整段，生成 256 个 token 累计 98,176 个位置、768 个 token 累计 491,136 个，随 k 按平方增长；有 KV cache 时累计 512 个和 1,024 个，随 k 线性增长，在同一个坐标里几乎贴着横轴](/img/in-post/transformer-02-cumulative-positions.svg)

位置数差这么多，实际能快多少？把玩具模型放大到 $$d = 64$$、4 层，prompt 256 个 token、生成 256 个：

```text title='d=64、4 层、256+256 token：有 cache 快 4.2 倍'
  无 cache（每步重算整段，长度 256→512）: 0.86 s
  有 cache（每步只算 1 个 token）       : 0.21 s   快 4.2 倍
  代价：cache 里存着 4 层 × K、V × 512 token × 64 维 × 4 B = 1024 KiB
```

改变生成长度：

| 生成个数 | 无 cache 前向的位置数 | 有 cache 前向的位置数 | 位置数之比 | 无 cache 耗时 | 有 cache 耗时 | 实测加速比 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4,216 | 272 | 15.5 | 0.034 s | 0.013 s | 2.6 |
| 64 | 18,400 | 320 | 57.5 | 0.144 s | 0.047 s | 3.1 |
| 256 | 98,176 | 512 | 191.8 | 0.860 s | 0.206 s | 4.2 |
| 768 | 491,136 | 1,024 | 479.6 | 5.930 s | 0.652 s | 9.1 |

Table: 生成长度与 KV cache 的加速比（prompt 256 个 token，同一次运行，每格取 5 次里最快的一次）

**说明**：

- 生成越长，加速比越大：16 个 token 时 2.6 倍，768 个时 9.1 倍。
- 加速比远小于位置数之比，因为这个模型很小，一次前向的耗时大部分是固定开销（Python 逐层调用、每个算子的启动）：1 个 token 要 0.515 ms，384 个 token 也只要 3.049 ms，位置数差 384 倍，耗时只差 5.9 倍。模型越大，真正花在计算上的比例越高，加速比越接近位置数之比，所以推理引擎的 decode 都用 KV cache。

> [!NOTE] 测速环境与波动
> 耗时都来自同一次运行：8 核 Intel Xeon 云主机，PyTorch 2.15 CPU 版，8 个线程。加速比跟机器和线程数有关：这台机器上重跑几遍，256 + 256 的加速比在 3.8～5.9 倍之间；只用 1 个线程时是 16.5 倍，因为 384 个 token 的前向没有多核分担，变慢到 10 ms。

### 5. cache 越长，每一步 decode 越慢一点

有 cache 的耗时只是**接近**线性，每一步 decode 会随 cache 变长而变慢一点：

```text title='有 cache 时每一步 decode 的耗时，以及其中追加 K、V 的耗时'
  cache 里已有  256~ 320 个 token：每步 0.691 ms
  cache 里已有  512~ 576 个 token：每步 0.765 ms
  cache 里已有  960~1024 个 token：每步 0.840 ms
  其中把新 token 的 K、V 接到 cache 上（4 层合计）：
    cache 里已有  256 个 token：torch.cat（复制整份 cache）0.022 ms；写进预先分配好的张量 0.019 ms
    cache 里已有 1024 个 token：torch.cat（复制整份 cache）0.084 ms；写进预先分配好的张量 0.019 ms
```

**说明**：

- 每步从 0.691 ms 涨到 0.840 ms，多了 0.15 ms。新 token 的 q 要和 cache 里全部 K 打分，cache 越长打分越多。
- 其中约 0.06 ms 来自 `torch.cat`：[第四章第 6 节](#6-代码attention-里接上旧的-kv)的 `torch.cat` 每步都新建一个张量，把整份旧 cache 复制过去。推理引擎预先分配好显存，新 token 的 K、V 直接写进去，这一项就固定在 0.019 ms。

### 6. 代价：每个 token 都要占一份显存

省下的是计算，花掉的是显存：每层、每个 token 都要存一份 K 和一份 V。按[《一个 token 的旅程（上）》的「为反向保存的东西」一节](/transformer-token-journey-training.html#3-为反向保存的东西激活值)列的 Llama-3-8B 尺寸算：

$$
\underbrace{32}_{\text{层}} \times \underbrace{2}_{\text{K、V}} \times \underbrace{8}_{\text{KV 头}} \times \underbrace{128}_{d_h} \times \underbrace{2}_{\text{字节（bf16）}} = 131{,}072 \text{ 字节} = 128 \text{ KiB / token}
$$

- 一个 8K 上下文的请求是 $$8192 \times 128$$ KiB = 1 GiB。
- 一张 80 GB 的卡（约 80 GiB）放下 15 GiB 权重之后，剩下的显存只够同时服务几十个这样的请求。
- 如果 K、V 也像 Q 那样有 32 个头，每个 token 要 512 KiB。让 4 个 Q 头共用一组 K、V（GQA，grouped-query attention），就是为了省这块显存：从 512 KiB 降到 128 KiB，是原来的 1/4。
- 还可以压得更小：DeepSeek-V2 提出的 MLA（multi-head latent attention）不再按头存 K、V，而是把每个 token 的 K、V 一起压成一个低维向量再存。

## 七、上下文长度：推理时序列能有多长

每生成一个 token，序列就长一个。它不能一直长下去。

### 1. 两个限制：结构上的上限与训练用过的 T

模型的上下文长度是写在配置里的一个上限，nanoGPT 叫 `block_size`。训练时每段的输入长度 $$T$$ 不能超过它，推理时 prompt 加上已生成的 token 也不能超过它：

| 对比项 | 本文的玩具模型 | nanoGPT 训练 GPT-2 small |
|---|---|---|
| 上下文长度上限 | 8，`wpe` 有 8 行 | 1024，`wpe` 有 1024 行 |
| 训练时每段的输入长度 $$T$$ | 本文取 5 | 1024，`get_batch` 每段都切满 |
| 一段提供的训练样本的前文长度 | 1～5 | 1～1024 |
| 推理时能处理的序列长度 | 1～8 | 1～1024 |

Table: 训练时每段的长度 T 与模型的上下文长度上限

推理时的序列长度受两个限制：

1. **不能超过上下文长度上限**。这是硬限制：GPT-2 的位置表 `wpe` 只有 `block_size` 行，超过就查不到。生成到上限之后还要继续时怎么办，见[第 3 节](#3-长到上限之后裁掉左边cache-作废)。
2. **不超过训练时用过的最大 $$T$$，效果才有保证**。这是软限制：超过了也能算，不报错，但模型没在这么长的序列上训练过。

$$T$$ 不会超过上限，所以有保证的长度是 1 到训练用过的最大 $$T$$。nanoGPT 把 $$T$$ 取满，训练的 $$T$$ 和上限是同一个数 `block_size`，两个限制合成一个。

**$$T$$ 比上限小的例子。** 玩具模型的上限是 8，`wpe` 有 8 行。每段取 $$T = 5$$ 时，前向里的位置编号是 `pos = torch.arange(5)`，只查 `wpe` 的第 0～4 行。配套脚本在一次反向之后打印 `wpe.weight.grad` 每一行的范数：

```text title='T = 5 时 wpe.weight.grad 各行的范数（token_journey.py 的输出）'
wpe.weight.grad 各行的范数（T = 5，前向只查了第 0～4 行）:
  第 0 行 0.3102  第 1 行 0.3684  第 2 行 0.3969  第 3 行 0.1387
  第 4 行 0.1863  第 5 行 0.0000  第 6 行 0.0000  第 7 行 0.0000
```

![T = 5 训练时的位置表 wpe：wpe.weight 有 8 行，训练的前向只查第 0～4 行，这 5 行的梯度范数非零；第 5～7 行没有被查到，梯度范数是 0。推理时序列长到 8 个 token，第 6～8 个 token 查到的是梯度一直是 0 的第 5～7 行](/img/in-post/transformer-02-wpe-rows-trained.svg)

**说明**：

- 梯度说的是「这个数变一点，loss 变多少」。第 5～7 行没有进入这次前向的计算，改它们不影响 loss，所以梯度是 0（反向见[《一个 token 的旅程（上）》的「loss 与反向」一章](/transformer-token-journey-training.html#五loss-与反向loss--每个参数的-grad)）。
- 每一步都取 $$T = 5$$，这三行每一步的梯度都是 0。优化器不会把它们往有用的方向改，它们一直是随机初始化的值，权重衰减只会把它们按比例缩小。
- 推理时序列长到 6 个 token，第 6 个 token 的位置编号是 5，加到它的词向量上的是 `wpe` 的第 5 行，一个没训练过的随机向量。程序不报错，但这个位置的输出没有保证；它后面的 token 做 attention 时会读到它，也跟着受影响。
- 反过来，比 $$T$$ 短的长度都有保证：一段长 $$T$$ 的训练数据包含前文长度 1～$$T$$ 的全部情形（[《一个 token 的旅程（上）》的「Teacher forcing」一章](/transformer-token-journey-training.html#四teacher-forcinglogits--t-个-loss)），所以推理时 prompt 不必凑满上下文长度。
- GPT-2 标称的上下文长度 1024，既是位置表的行数，也是训练覆盖到的最大长度。Llama-3-8B 用 RoPE，没有位置表这道上限，标称的 8K 指的是训练覆盖到的长度。

### 2. 没训练过的长度为什么没有保证

参数是训练一步一步改出来的，每一步改的依据只有这一步的 loss，loss 又只由训练时出现过的输入算出。没出现过的输入，没有任何一步为它改过参数，模型在它上面算出什么，都没有被纠正过。超过训练长度时有两种这样的输入：

1. **没训练过的位置向量。** `wpe` 第 5～7 行是随机初始值。后面各层学会的是怎样使用第 0～4 行训练出来的向量，一个随机向量会被它们当成什么，取决于它碰巧像哪一行。
2. **没出现过的前文长度。** 位置向量也可以不靠训练，固定的正弦编码、Llama 的 RoPE 都没有要训练的位置表（[《Transformer 长什么样》的「两种给位置的方法」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-两种给位置的方法)）。这时每个位置的向量都有确定的值，但各层参数仍然只在前文 1～5 个 token 时被 loss 约束过，它们学到的规律能不能用到更长的前文上，训练没有检查过。

**例子**：配套脚本 `token_journey_train_length.py` 用一个能学会的小任务把这两种情况分开量。每条序列由两个随机 token 交替组成：

| 位置 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 输入 | 7 | 2 | 7 | 2 | 7 | 2 | 7 | 2 |
| 目标 | 2 | 7 | 2 | 7 | 2 | 7 | 2 | 7 |

Table: 实验用的序列：两个随机 token 交替，从位置 1 起答案就是前一个位置的 token

位置 0 的答案猜不到，loss 应该在 $$\ln 16 = 2.77$$ 附近；从位置 1 起，模型只要学会「看前一个位置」就能全对。词表 16、上下文长度上限 8、$$d = 32$$、2 层 2 头，训练 3000 步，每步 64 条序列。训练三个模型，都用长度 8 的新序列逐位置量 loss：

| 模型 | 位置向量 | 训练时每段的 $$T$$ |
|---|---|---:|
| A | 可训练的位置表 `wpe` | 5 |
| B | 固定的正弦编码，不训练，8 个位置都有确定的值 | 5 |
| C | 可训练的位置表 `wpe` | 8 |

Table: 三个模型：位置向量的来源与训练长度

```text title='三个模型在长度 8 的序列上逐位置的 loss（token_journey_train_length.py 的输出）'
A. 位置表可训练，训练 T = 5
  位置           0       1       2       3       4       5       6       7
  loss       2.786   0.000   0.000   0.000   0.000   5.031   0.001   2.537
  猜对的比例  0.064   1.000   1.000   1.000   1.000   0.396   1.000   0.604
  wpe 各行的范数 0.624  0.527  0.457  0.353  0.442  0.095  0.112  0.110

B. 固定正弦位置，训练 T = 5
  位置           0       1       2       3       4       5       6       7
  loss       2.793   0.001   0.000   0.000   0.000   0.000   0.003   0.000
  猜对的比例  0.060   1.000   1.000   1.000   1.000   1.000   1.000   1.000

C. 位置表可训练，训练 T = 8
  位置           0       1       2       3       4       5       6       7
  loss       2.788   0.000   0.000   0.000   0.000   0.000   0.000   0.000
  猜对的比例  0.060   1.000   1.000   1.000   1.000   1.000   1.000   1.000
```

**说明**：

- **模型 A 是第 1 种情况。** 训练过的位置 1～4 全对。位置 5 的 loss 是 5.031，比乱猜的 2.77 还高，只猜对 39.6%；位置 7 猜对 60.4%；位置 6 碰巧全对。`wpe` 第 5～7 行的范数约 0.1，还是初始值的大小，训练过的 5 行是 0.35～0.62。「没有保证」就是这个样子：有的位置能用，有的不能，事先不知道是哪些。
- **模型 C 和 A 只差训练长度。** 结构相同、上限相同，训练时每段取满 8，8 个位置全对。
- **模型 B 是第 2 种情况，这个任务上没有出问题。** 位置向量有确定的值，$$T = 5$$ 训练，位置 5～7 也全对。这个任务的规律「答案是前一个位置的 token」在每个位置都一样，模型学到的东西正好能用到更长的前文上。所以第 2 种情况是「没有保证」，不是「一定不行」。
- **真实的 LLM 上，第 2 种情况通常不行。** 自然语言里要学的规律比「看前一个位置」复杂得多。

> [!NOTE] LLaMA 7B 超过训练长度之后的困惑度
> 论文[《Extending Context Window of Large Language Models via Positional Interpolation》](https://arxiv.org/abs/2306.15595)（Chen 等，2023）量过用 RoPE、训练长度 2048 的 LLaMA 7B。指标是**困惑度**：loss 取指数，困惑度 16 相当于每个位置在 16 个 token 里均匀地猜。
>
> - 窗口 2048 时是 7.20，直接用到 4096 及更长时超过 1000，与没训练过的模型相当（论文表 1）。
> - 把位置编号按比例缩回训练过的范围，再微调 1000 步，窗口 8192 时困惑度是 6.95（论文表 3）。

### 3. 长到上限之后：裁掉左边，cache 作废

序列长到上下文长度上限之后还要继续生成，nanoGPT 的 `generate` 每步先裁掉最左边的 token，只把最后 `block_size` 个送进模型：

```python title='nanoGPT 的 generate：超过 block_size 就只留最后 block_size 个 token'
idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
```

玩具模型的上限是 8。[第五章第 1 节](#1-两个阶段各送进什么抽出什么)生成的 `[3, 7, 1, 14, 0, 0, 0, 0]` 正好 8 个 token，接着生成第 9 个：

```text title='序列长到上限 8 之后裁掉最左边的 token（token_journey.py 的输出）'
直接送进 9 个 token：IndexError（wpe 只有 8 行，位置 8 查不到）
第 9 个 token 是 0；裁掉最左边 1 个之后送进模型的是 [7, 1, 14, 0, 0, 0, 0, 0]
留下的 7 个旧 token，位置编号各减 1：7:1→0  1:2→1  14:3→2  0:4→3  0:5→4  0:6→5  0:7→6
第 0 层：这 7 个 token 裁之前与裁之后的 K，最大相差 0.1633（K 的数值范围 ±0.1404）
第 1 层：这 7 个 token 裁之前与裁之后的 K，最大相差 0.2178（K 的数值范围 ±0.1790）
所以 cache 里的 K、V 全部作废：这一步要把 8 个 token 重新前向一遍，之后每生成一个 token 都是如此
```

| 序列里的第几个 token | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| token | 3 | 7 | 1 | 14 | 0 | 0 | 0 | 0 | 0 |
| 裁之前的位置编号 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 放不下 |
| 裁之后的位置编号 | 裁掉 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |

Table: 裁掉最左边 1 个 token 之后，留下的每个 token 的位置编号都减 1

**说明**：

- 留下的 7 个 token 还是原来那些，但位置编号各减了 1，加到词向量上的换成了 `wpe` 的上一行，进第 0 层的向量就变了。第 0 层的 K 最大相差 0.1633，和 K 本身的数值一样大。
- cache 里存的是按旧位置算出的 K、V，一个都不能再用。到上限之后，每生成一个 token 都要把 8 个 token 重新前向一遍，相当于每步做一次 prefill。
- 不用绝对位置编号也躲不开重算。被裁掉的 token 3 之前被它右边的每个 token 看过，从第 1 层起，留下的每个 token 的输入里都有它的信息；把它拿掉，这些层的 K、V 也要变。
- nanoGPT 的 `generate` 本来就不用 cache，每步都重算整段，所以裁左边对它没有额外的代价。

> [!NOTE] 推理服务不在生成中途这样滑动
> 以 vLLM v0.35.0 的 OpenAI 兼容接口为例：prompt 至少要给输出留下 1 个 token 的位置，否则返回错误。prompt 放得下，但加上请求的 `max_tokens` 超过上限时不报错，输出长度截到剩下的位置数；生成到那里，这个请求就结束，返回已经生成的部分。

## 八、训练与推理对照：同一张结构图的三种走法

上一篇和本篇一共出现了三种前向：训练的前向、prefill、decode。它们用的是同一张结构图、同一份参数。这一章把三种走法并排，看差别落在哪几个方框里。

### 1. 逐个方框对照

[《Transformer 长什么样》的整体结构图](/transformer-architecture-from-a-sentence-to-the-next-token.html#1-整个模型长什么样)里的每个方框，三种走法都要经过。下图把它们并排放在结构旁边，每一格是玩具模型在这个方框上实际跑出的形状：

![同一张结构图的三种走法（玩具模型，d = 8、2 个头、V = 16）：左列是自下而上的结构，右边三列是训练的前向（B = 2、T = 5）、prefill（prompt 3 个 token）、decode 第 1 步（1 个新 token）在每个方框上的形状和做法；黄底红框标出与训练的前向不同的格子：位置 embedding 的行号、K 和 V 写进或接到 cache、打分表只有 1 行、输出的用法、留下的东西](/img/in-post/transformer-02-three-passes-on-structure.svg)

**说明**（自下而上）：

- **输入**：训练送进 $$B$$ 段已知的文本；prefill 送进整个 prompt；decode 只送进上一步抽出的 1 个 token。
- **token embedding**：三种走法查的是同一张 `wte` 表，查几行取决于送进几个 token。
- **位置 embedding**：训练和 prefill 从第 0 行取起。decode 只取 1 行，行号是这个 token 在整段序列里的位置，也就是 cache 里已有的 token 数。取成第 0 行的话，模型会把新 token 当成序列的第一个。
- **LayerNorm、FFN、残差相加**：都是每个 token 各算各的，三种走法只差 token 的个数：10 个、3 个、1 个。
- **attention**：token 之间唯一交流的方框，三种走法的差别集中在这里。训练时 Q、K、V 行数相同，打分表是方的，mask 遮掉右上三角。prefill 的计算与训练相同，多做一件事：把 K、V 存进 cache。decode 时 Q 只有 1 行，K、V 是 cache 里的全部历史加上新算的 1 行，打分表是 $$1 \times 4$$ 的一行。
- **`lm_head`**：送进几个位置就得到几行 logits。训练用全部 $$B \times T$$ 行算 loss，prefill 只用最后一行，decode 只有一行。
- **留下的东西**：训练把激活值留到反向结束；prefill 和 decode 把 K、V 留到请求结束。

### 2. attention 里的矩阵：各算了哪些格子

三种走法的差别集中在 attention。第 0 层第 0 个头里的 Q、K、V 和打分表，按真实的行列数画，每一格是一个数；第四行是不用 KV cache 的 decode，用来和第三行对比。

![attention 里的矩阵，四种走法各算了哪些格子（玩具模型第 0 层第 0 个头）：训练的前向新算 Q、K、V 各 5 行，打分表 5 × 5 遮掉 10 格，全部留作激活值；prefill 新算各 3 行，打分表 3 × 3 遮掉 3 格，K、V 写进 cache；有 KV cache 的 decode 第 1 步只新算 1 行，K、V 另从 cache 读出 3 行，打分表只有 1 × 4；没有 KV cache 的 decode 第 1 步把 4 个 token 全部重算，打分表 4 × 4 遮掉 6 格，其中 3 行 prefill 已经算过](/img/in-post/transformer-02-attention-cells-four-passes.svg)

**说明**：

- 列数四行都一样：Q、K、V 每行 $$d_h = 4$$ 个数，由模型结构决定。变的只有行数，也就是这一次前向送进了几个 token。
- 训练和 prefill 的 Q、K 行数相同，打分表是方的。第 $$i$$ 行是位置 $$i$$ 的 q 给每个位置的 k 打的分，右上三角是它右边的位置，被 mask 遮掉。
- 有 cache 的 decode 是唯一 Q 和 K 行数不同的走法：Q 只有新 token 的 1 行，K、V 是 cache 里的 3 行加新算的 1 行。打分表的 4 格都在新 token 的左边或者是它自己，没有要遮的。
- 第三行和第四行算出的最后一行完全相同（[第四章第 6 节](#6-代码attention-里接上旧的-kv)验证过）。KV cache 省掉的就是第四行里红色的格子：Q、K、V 各 3 行，打分表的前 3 行。
- 没有 cache 时红色的部分每一步都要重算，而且每步多一行：下一步是 5 个 token、打分表 $$5 \times 5$$。
- 两种框是两种「留下」。橙色虚线框里的都是激活值，为这一步的反向留着，反向结束就释放；绿色框里的 K、V 为后面每一步 decode 留着，请求结束才释放。
- 图里画的是一段、一个头的那一份。训练时这样的有 $$2 \times 2 = 4$$ 份（2 段、2 个头），推理时 2 份；两层各有一套。

### 3. 计算量：一次前向算几个 token

| 一次前向 | 训练的前向<br/>$$B = 2$$、$$T = 5$$ | prefill<br/>prompt 3 个 token | decode 第 1 步<br/>有 KV cache | decode 第 1 步<br/>没有 KV cache |
|---|---:|---:|---:|---:|
| 送进的 token 数 | 10 | 3 | 1 | 4 |
| 每层打分表的格数（所有头） | 100 | 18 | 8 | 32 |
| 其中被 mask 遮掉 | 40 | 6 | 0 | 12 |
| 读的参数 | 1,928 | 1,912 | 1,896 | 1,920 |
| 从 KV cache 读的数 | 0 | 0 | 96 | 0 |
| 用到的 logits 行数 | 10 | 1 | 1 | 1 |
| 前向之后 | 反向、更新 | 采样 | 采样 | 采样 |

Table: 玩具模型上四种走法一次前向的计算量

**说明**：

- attention 之外的方框都是每个 token 各算各的，计算量与送进的 token 数成正比：10、3、1、4。
- 打分表的格数是「Q 的行数 × K 的行数」再乘头数和段数。训练和 prefill 的打分表随序列长度按平方增长；有 cache 的 decode 一步只有 1 行，随 cache 里的 token 数线性增长。
- 不管送进几个 token，一次前向都要把 1,952 个参数几乎全部读一遍，只有位置表里没用到的行不读（每行 8 个数）。训练读一遍算 10 个 token，decode 读一遍只算 1 个，[第六章第 2 节](#2-prefill-计算密集decode-访存密集)的「访存密集」就是这样来的。
- 有 cache 的 decode 还要把 cache 里的 K、V 全部读一遍：这里是 2 层 × K、V 两份 × 3 个 token × 8 维 = 96 个数，每生成一个 token 多 32 个。
- prefill 算出 3 行 logits，只用最后 1 行。前两个位置没有白算：它们的 K、V 进了 cache，后面每一步 decode 都要读。
- 训练的一步在前向之后还有反向和更新，反向的计算量约是前向的两倍。推理没有这两步。

单看一步，没有 cache 的 decode 只是多算了 3 个 token；差别在累计，见[第六章第 4 节](#4-实测生成越长kv-cache-省得越多)。

### 4. 显存：留下什么、留多久

#### 4.1 六种中间量与状态

两篇一共出现了六种要占显存的东西。它们什么时候产生、活多久各不相同，显存账和「什么能丢、什么不能丢」都由这两点决定。下图按活多久分行，左边是训练的一步，右边是推理的一个请求；用的是 4.2 的 Llama-3-8B、上下文 8K，方块高度按 GiB 画：

![显存里留着什么：训练的一步与推理的一个请求（Llama-3-8B、上下文 8K，方块高度按 GiB 画），按活多久分三行。整个进程：训练有参数 15 GiB 和优化器状态 90 GiB，推理只有只读的参数 15 GiB；一个请求：训练没有，推理有 KV cache 1 GiB；一步之内：训练有激活值 41 GiB、梯度 30 GiB、logits 3.9 GiB，推理只有下一层用完就释放的激活值约 0.7 GiB 和 logits 约 0.5 MiB](/img/in-post/transformer-02-memory-objects-train-vs-infer.svg)

**说明**：

- **整个进程**：参数两边都有。优化器状态只有训练有，续训要用，所以随 checkpoint 保存。
- **一个请求**：只有推理有这一行。KV cache 是推理唯一跨步留下来的中间量，所以推理的显存随并发数和上下文长度增长。
- **一步之内**：两边都有激活值，是同一种东西，即前向每一站算出的输出。训练要留到反向用它算梯度，41 GiB；推理不建计算图，下一站用完就释放，同一时刻只剩一层的量，约 0.7 GiB。这是两边显存差距的主要来源，见 4.2。

| 中间量 / 状态 | 什么时候产生 | 存在哪里 | 活多久 | 哪条线上有 | 大小跟什么成正比 |
|---|---|---|---|---|---|
| 参数 | 构造模型时创建并初始化，或从 checkpoint 载入 | 模型各层的 `nn.Parameter`（玩具模型里如 `wte.weight`、`blocks.0.attn.c_attn.weight`），在模型所在设备的内存里，用 GPU 时就是显存 | 整个训练 / 服务进程；训练时每步被原地改写，推理时只读 | 训练、推理 | 参数量，与 $$B$$、$$T$$ 无关（玩具模型 1,952 个数；Llama-3-8B bf16 15 GiB） |
| 激活值 | 前向每一站算出输出时 | Autograd 计算图的节点引用着它们，不挂在模型的属性上 | 训练：到反向走过这一站为止<br/>推理：`torch.no_grad()` 下不建计算图，下一站用完就释放 | 训练、推理 | $$B \times T$$；朴素实现的 attention 权重表是 $$T^2$$ |
| logits | `lm_head` 输出时 | 前向返回的一个 $$[B, T, V]$$ 张量 | 训练：到本步反向结束<br/>推理：取出最后位置采样后丢弃 | 训练、推理 | $$B \times T \times V$$ |
| 梯度 | `loss.backward()` 时 | 每个参数的 `.grad` 属性，与参数同形状、同设备 | 到 `optimizer.zero_grad()` 为止，下一步重新算 | 训练 | 参数量 |
| 优化器状态（m、v） | 第一次 `optimizer.step()` 时为每个参数创建 | 优化器对象的 `state` 字典：每个参数两个同形状张量 `exp_avg`、`exp_avg_sq` | 整个训练过程，每步更新；续训要用，所以随 checkpoint 保存 | 训练 | 2 × 参数量；混合精度训练时再加一份 fp32 参数 |
| KV cache | prefill 写入 $$T$$ 个 token 的份，decode 每步追加 1 个 | 每层一对张量，形状 $$[B, h, \text{已有 token 数}, d_h]$$；推理引擎里是专门管理的显存块 | 一次请求的生成过程；请求结束释放 | 推理 | 层数 × 已有 token 数（Llama-3-8B 128 KiB / token） |

Table: 训练和推理中的六种中间量与状态：何时产生、存在哪里、活多久

#### 4.2 各占多少：Llama-3-8B、上下文 8K

玩具模型的 KV cache 只有 96 个数，看不出量级。换成 Llama-3-8B、上下文 8K，条长按 GiB 画：

![Llama-3-8B、上下文 8K 时显存里放了什么（条长按 GiB 画）：训练的一步（B = 1、T = 8192）画了两个时刻，前向结束时是参数 15 GiB、优化器状态 90 GiB、激活值 41 GiB，合计约 146 GiB，这是峰值；反向结束时激活值已经释放，换成梯度 30 GiB，合计约 135 GiB；prefill 一个 8K 的请求是参数 15 GiB 加 KV cache 1 GiB；decode 每生成 1 个 token，KV cache 再加 128 KiB；同时服务 48 个这样的请求，KV cache 是 48 GiB，合计约 63 GiB](/img/in-post/transformer-02-memory-bars-llama3.svg)

**说明**：

- 训练那一条按常见配置算，叫混合精度：前向和反向用的参数是 bf16，每个 2 字节；梯度按 fp32 累加，每个 4 字节；优化器状态每个参数 12 字节，是一份 fp32 的参数加 m、v。Llama-3-8B 有 80.3 亿个参数，三项是 15 GiB、30 GiB、90 GiB（按 10 亿字节算是 16、32、96 GB；显存的容量按 2 的幂算，nvidia-smi、PyTorch 和 vLLM 的日志都按 GiB 报，所以本文统一用 GiB）。
- **梯度和激活值不在同一时刻占满。** 前向结束时激活值最多，梯度还没有开始算；反向每走完一层，释放这一层的激活值、写下这一层的梯度。每层的激活值约 1.3 GiB，梯度约 0.9 GiB，所以反向途中合计一直在下降，峰值就在前向结束时，约 146 GiB。
- 激活值 41 GiB 是[《一个 token 的旅程（上）》的「为反向保存的东西」一节](/transformer-token-journey-training.html#3-为反向保存的东西激活值)算出的随 $$T$$ 线性增长的部分。朴素实现的 attention 权重表另有 128 GiB，fp32 的 logits 另有 3.9 GiB，都没有画进去。
- 训练的四项里只有激活值与 $$B \times T$$ 有关，其余三项只跟参数量有关。$$B = 1$$ 时峰值已经接近两张 80 GB 的卡。
- 推理在参数之外只有 KV cache。每个 token 128 KiB，一个 8K 的请求 1 GiB（[第六章第 6 节](#6-代价每个-token-都要占一份显存)），在图里是参数右边的一条细线。
- 同样 8K 个 token，训练为反向留着的激活值（41 GiB）是推理时 KV cache（1 GiB）的 41 倍。把参数、梯度、优化器状态也算上，训练的峰值约 146 GiB，推理约 16 GiB，相差约 9 倍。
- 推理的显存是被并发的请求数撑大的：48 个 8K 的请求，KV cache 是 48 GiB，超过了参数本身。

#### 4.3 什么时候涨、什么时候放

激活值和 KV cache 的另一个差别是活多久：

![显存随时间的变化（示意，不按比例）：训练连续三步里参数和优化器状态一直在，激活值在每一步的前向里涨到峰值、反向时释放，梯度在反向时算出、更新后清掉，三步是三个相同的锯齿；一次推理请求里参数只读，prefill 写入整个 prompt 的 K、V，decode 每步追加 1 个 token 的份，KV cache 一级级上涨，请求结束才释放](/img/in-post/transformer-02-memory-over-time.svg)

**说明**：

- 训练的显存每一步涨落一次。前向每过一站多留一份激活值，前向结束时到峰值；反向每走完一站释放这一站的激活值，同时写下这一站参数的梯度；更新之后 `zero_grad` 清掉梯度，回到起点。
- 训练没有跨步累积的东西：下一步换一个 batch，锯齿的形状不变。显存够不够，看的是一步里的峰值。
- 推理的前向也有激活值，但 `torch.no_grad()` 下没有计算图持有它们，每一站的输出传给下一站之后就释放。图里只画了 prefill 那一次；decode 每步只算 1 个 token，激活值很小，没有画。
- KV cache 只涨不落。prefill 一次写入整个 prompt 的份，之后每步多一个 token 的份，中途不能丢掉任何一段，请求结束时一次释放。显存够不够，看的是同时在生成的请求一共有多少个 token。
- 图的高度是示意。真实比例见上一张图：训练的峰值约是参数的 10 倍，一个请求的 KV cache 只有参数的十六分之一。

### 5. 三种走法的对照表

| | 训练 | 推理 prefill | 推理 decode |
|---|---|---|---|
| 前向次数 | 每个训练步 1 次 | 每个请求 1 次 | 每生成一个 token 1 次 |
| 一次前向的输入形状 | $$[B, T]$$，$$T$$ 几千 | $$[B, T]$$，$$T$$ = prompt 长度 | $$[B, 1]$$ |
| causal mask | $$T \times T$$ 下三角 | 同左 | 新 token 看全部历史，天然满足，不需要 mask 矩阵 |
| dropout（训练时随机把一部分数置 0，防止过拟合） | 配置了才开（`model.train()`）；nanoGPT 预训练默认 dropout = 0 | 关（`model.eval()`） | 关 |
| 有用的输出位置 | 全部 $$T$$ 个 | 只有最后 1 个 | 那 1 个 |
| 保存的中间量 | 激活值（为反向，用完释放） | 每层的 K、V（存进 cache） | 追加 K、V |
| 反向 / 更新 | 有 | 无 | 无 |
| 显存大头 | 参数 + 梯度 + 优化器状态 + 激活值 | 参数 + KV cache | 参数 + KV cache |
| 瓶颈 | 计算 + 激活值显存 | 计算（TTFT） | 访存：每步读全部权重 + cache（TPOT） |
| 采样 | 无：目标是真实 token | 从最后位置的分布抽 1 个 | 同左 |

Table: 训练、prefill、decode 三种运转方式的差别

一个常见的误解是「推理就是训练的前向」。对 prefill 大致成立；decode 完全是另一种形态：输入是 $$[B, 1]$$，没有 mask 矩阵，靠 cache 而不是靠重算，瓶颈在访存而不在计算。

## 九、本文小结

- **推理线**：生成是一个循环，每圈取最后一个位置的分布、抽 1 个 token、接到末尾。聊天也是这个循环，只是 prompt 排成了对话剧本。朴素做法每圈把整段重新前向一遍，累计算量随生成长度按平方增长。
- **采样**：贪心取概率最大的；温度改分数的差距，top-k、top-p 去掉概率低的，再按概率抽。推理是已知分布求 token，训练是已知 token 求它的概率，所以训练不需要采样。
- **KV cache**：K、V 只由这个位置的 $$x$$ 和参数算出，causal mask 又保证 $$x$$ 不受新 token 影响，所以旧 token 的 K、V 算一次就能存下来；实测有 / 无 cache 输出完全一致、生成 256 个 token 快约 4 倍，生成越长加速比越大；代价是每层每 token 一份 K、V（Llama-3-8B 128 KiB / token）。
- **prefill 与 decode**：prefill 一次算完 prompt（同训练的前向，只取最后位置），写满 cache，决定第一个字要等多久；之后每步 decode 只算 1 个 token。decode 一步读全部权重只算 1 个 token（GPT-2 small 在 A100 上读 0.12 ms、算 0.0008 ms），所以是访存密集。
- **上下文长度**：推理时的序列不能超过上下文长度上限，不超过训练用过的最大 $$T$$ 效果才有保证（玩具模型 $$T = 5$$ 训练，位置 5 的 loss 是 5.031，比乱猜的 2.77 还高）。序列长到上限后裁掉最左边的 token，留下的 token 位置全变，cache 整体作废。
- **训练与推理对照**：训练、prefill、decode 是三种不同的运转形态，走的是同一张结构图、同一份参数。逐个方框看，差别集中在两处：位置 embedding 取第几行，attention 里 K、V 从哪里来、存到哪里去。此外还有 dropout、保存什么、瓶颈在哪的不同。KV cache 省掉的是旧 token 的 Q、K、V 和打分表里它们的那几行；训练的显存每一步涨落一次，峰值在前向结束时，推理的 KV cache 在一次请求里只涨不落（Llama-3-8B、8K：训练的一步峰值约 146 GiB，一个请求的 KV cache 1 GiB）。

### 一个 token 的旅程两篇合起来

开头的问题是：同一张结构图，训练时和推理时，数据各自怎样流过去？两篇连起来是这样一条线：

1. **前向是共用的**：$$T$$ 个 token 进去，每个位置得到一行分数，causal mask 让每个位置只看左边（[《一个 token 的旅程（上）》第三章](/transformer-token-journey-training.html#三前向batch--logits)）。
2. **训练用上全部 $$T$$ 行**：答案就在原文里，一次前向得到 $$T$$ 个 loss（[《一个 token 的旅程（上）》第四章](/transformer-token-journey-training.html#四teacher-forcinglogits--t-个-loss)）。
3. **loss 变成参数的改动**：反向给每个参数一份梯度，AdamW 改一步；为此要保存激活值（[《一个 token 的旅程（上）》第五](/transformer-token-journey-training.html#五loss-与反向loss--每个参数的-grad)、[六章](/transformer-token-journey-training.html#六更新grad--新的参数)）。
4. **参数定下来之后，推理只用最后一行**：抽一个 token、接到末尾、再前向，循环下去（[第二](#二生成是一个循环)、[三章](#三采样从分布里抽一个-token)）。
5. **参数不变又只看左边，旧 token 的 K、V 就不会变**：存进 KV cache，之后每步只算 1 个 token（[第四](#四kv-cache为什么旧-token-不用重算)、[五章](#五prefill-与-decode生成分成两个阶段)）。
6. **两边的花费因此不同**：训练的显存大头是参数的附带状态和激活值，每步涨落一次；推理是参数加 KV cache，一次请求里只涨不落（[第八章](#八训练与推理对照同一张结构图的三种走法)）。

「causal mask 只让看左边」这一条贯穿两篇：训练靠它一次得到 $$T$$ 个不作弊的训练信号，推理靠它不用重算旧 token。

配套脚本都在 [ai-learning-labs/transformer-and-llm](https://github.com/arganzheng/ai-learning-labs/tree/main/transformer-and-llm)，只用 CPU：

- `token_journey.py`：带 KV cache 的极小 GPT，打印采样、有 / 无 cache 的一致性与计时、裁掉左边 token 前后的 K。
- `token_journey_decode_step.py`：复用同一个模型，打印 prefill 与 decode 第 1 步在 attention 里的形状、权重和抽出的 token。
- `token_journey_train_length.py`：第七章第 2 节三个模型的实验。

结构和数据流都讲完了。[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)把它们变成代码：330 行、6 个类，每一行对应到前三篇的哪个方框、哪一步。

「聊天就是补全一份对话剧本」的讲法参考了 3Blue1Brown 的 [Large Language Models explained briefly](https://www.3blue1brown.com/lessons/mini-llm)。

## 十、自测

1. KV cache 为什么只存 K 和 V、不存 Q？

   <details markdown="1"><summary>答案</summary>

   Q 只在"做预测的那个位置"用一次：新 token 的 Q 去看所有 K。旧 token 的 Q 在它自己那一步用完就没用了——之后没有人再以它为 query。而旧 token 的 K、V 每一步都被新 token 看，所以要存。见[第四章第 4 节](#4-cache-里存什么每层一对-kv)。
   </details>

2. 一个请求 prompt 256 个 token、生成 256 个 token。无 KV cache 时一共前向了多少个 token 位置？有 cache 时呢？实测的加速比为什么远小于两者之比？

   <details markdown="1"><summary>答案</summary>

   无 cache：生成第 $$k$$ 个 token 时前向 $$256 + k - 1$$ 个位置，$$\sum_{k=1}^{256}(255 + k) = 98{,}176$$ 个。有 cache：prefill 256 个，之后每次 decode 1 个；配套脚本做了 256 次 decode，共 512 个（第一个新 token 由 prefill 给出，严格说只需要 255 次）。两者相差 192 倍，实测是 4.2 倍：模型很小，一次前向的耗时大部分是每次调用的固定开销，算 1 个位置和算几百个位置差不了多少。见[第六章第 4 节](#4-实测生成越长kv-cache-省得越多)。
   </details>

3. decode 每步的输入形状是 $$[B, 1]$$，为什么说它是"访存密集"而 prefill 是"计算密集"？

   <details markdown="1"><summary>答案</summary>

   每步不管算几个 token，全部参数都要从显存读一遍；prefill 一次读参数算 $$T$$ 个 token，平均每个 token 摊到的读取量小、计算多；decode 一次读参数只算 1 个 token，读的时间远大于算的时间：GPT-2 small 在 A100 上 decode 一步读 249 MB 要 0.12 ms，算 249 MFLOPs 只要 0.0008 ms。见[第六章第 2 节](#2-prefill-计算密集decode-访存密集)、[第八章](#八训练与推理对照同一张结构图的三种走法)。
   </details>

4. 玩具模型的 prompt 有 3 个 token，prefill 之后做 decode 第 1 步。这一步位置 embedding 取 `wpe` 的第几行？第 0 层 attention 的打分表是什么形状？

   <details markdown="1"><summary>答案</summary>

   取第 3 行：新 token 是整段序列的第 4 个，前面已有 3 个 token 在 cache 里。打分表是 $$[1, 2, 1, 4]$$：1 个请求、2 个头、Q 只有新 token 这 1 行、K 有 cache 里的 3 行加新追加的 1 行。见[第八章](#八训练与推理对照同一张结构图的三种走法)、[第五章第 2 节](#2-decode-一步在-attention-里读写了什么)。
   </details>

5. 一组 logits 过 softmax 之后，分数最高的三个 token 是 token 3、token 8、token 0，概率分别是 0.244、0.138、0.066（token 13 的概率四舍五入后也是 0.066，分数比 token 0 略低，排第四）。top-k = 3 之后这三个 token 的概率各是多少？温度从 1 调到 0.5，最大的那个概率变大还是变小？

   <details markdown="1"><summary>答案</summary>

   约 0.545、0.31、0.15：其余 token 的概率置 0，留下的三个除以它们的和 0.448。变大（文中的例子从 0.244 到 0.548）：logits 除以 0.5 相当于把分数之间的差距放大一倍，概率向高分的 token 集中。见[第三章](#三采样从分布里抽一个-token)。
   </details>

6. 玩具模型的上下文长度上限是 8，训练时每段取 $$T = 5$$。一次反向之后 `wpe.weight.grad` 第 6 行（行号 5）的范数是多少？推理时序列长到第 6 个 token 会不会报错？

   <details markdown="1"><summary>答案</summary>

   范数是 0：前向的位置编号是 0～4，行号 5 没有被查到，改它不影响 loss。不会报错，上限是 8；但第 6 个 token 查到的是一行没训练过的随机向量，这个位置的输出没有保证。见[第七章第 1 节](#1-两个限制结构上的上限与训练用过的-t)。
   </details>

7. 一个双向 attention 的 encoder（不加 causal mask）能不能像 GPT 那样用 KV cache 逐 token 处理输入？

   <details markdown="1"><summary>答案</summary>

   不能。没有 mask 时每个旧 token 都会看新来的 token，追加一个 token 后旧 token 这一层的输出全变（玩具例子里 t0 从 $$(0.92, 0.43, 0.57, 0.08)$$ 变成 $$(0.82, 0.49, 0.62, 0.07)$$），下一层的 K、V 随之全变，缓存失效。见[第四章第 3 节](#3-causal-mask-保证-x-也不变)。
   </details>

8. 训练 Llama-3-8B、$$T = 8192$$ 时，为什么显存里"激活值"比 15 GiB 的参数还大？推理同样的上下文为什么没有这个问题？

   <details markdown="1"><summary>答案</summary>

   反向传播要用前向的中间量（每层的输入、Q/K/V、attention 权重、FFN 中间量），它们必须保存到反向结束，大小与 $$B \times T$$ 成正比。推理没有反向，中间量用完即弃，只需要留每层的 K、V（KV cache）。见[《一个 token 的旅程（上）》的「为反向保存的东西」一节](/transformer-token-journey-training.html#3-为反向保存的东西激活值)、[第六章第 6 节](#6-代价每个-token-都要占一份显存)。
   </details>

[^q0]: causal 结构下旧 token 的 K、V 不随新 token 改变，prefill 算一次存进 KV cache，decode 每步只算新 token 的 Q、K、V 并追加。存的是每层每个 token 的 K 和 V；省的是每步重算整段的计算（256 + 256 实测约 4 倍）；花的是每层每 token 一份 K、V 的显存（Llama-3-8B 128 KiB / token）。详见[第四章](#四kv-cache为什么旧-token-不用重算)、[第六章](#六快慢与显存)。
