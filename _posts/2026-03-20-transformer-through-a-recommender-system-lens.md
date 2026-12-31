---
layout: post
title: "从推荐系统看 Transformer：特征工程是怎样被搬进模型的"
subtitle: "Reading the Transformer Through a Recommender-System Lens"
tags: [Transformer, LLM, AI, Machine Learning]
catalog: true
date: 2026-03-20 21:00:00
---

做过广告、推荐的人第一次读 Transformer，会觉得很多地方眼熟：按 ID 查 embedding、对行为序列做加权池化、拿 ID 去特征系统拉属性、多个专家网络加门控。这些东西在推荐系统里是一条人工搭起来的特征链路，在 Transformer 里变成了模型内部学出来的运算。

本文沿着这条线索，把 Transformer 的部件逐个和推荐系统里做过的东西对上，同时写清楚每个对应在哪里不成立。对不上的地方不是类比的瑕疵，叠加、逐层读写、因果掩码这些 Transformer 自己的东西正好都在那里。各部件的机制本身（公式、手算、参数量）在[《Transformer 原理与实现（01）：Transformer 长什么样——从一句话到下一个 token》](/transformer-architecture-from-a-sentence-to-the-next-token.html)里已经讲过，本文只在需要时重复最少的一部分，数字沿用那一篇的 GPT-2 small：向量 768 维，12 层，每层 12 个头，词表 50257。

本篇要回答的核心问题是：

> **Transformer 的每个部件在推荐系统的特征链路里对应什么？这些对应各自在哪里不成立？[^q0]**

## 一、总览

全文按数据流过模型的顺序组织：先看承载一切的那条向量（残差流），再看数据怎样进出（embedding、输出层、位置），然后是每层里的两种子层（attention、FFN）以及它们怎样配合取出一个事实，最后是表示空间的性质（叠加）、FFN 的扩展（MoE）和类比的边界。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：按数据流过模型的顺序，把 Transformer 的部件逐个对到推荐系统的特征链路上
flowchart TB
    subgraph IO["数据怎样进出（第二至四章）"]
        direction TB
        C2["<b>残差流（第二章）</b><br/>• 每个位置一个向量，逐层读出、加回<br/>• 对应一条被逐站加工的样本"]
        C3["<b>embedding 与输出层（第三章）</b><br/>• 输入端按编号查表<br/>• 输出端对全词表做内积打分"]
        C4["<b>位置（第四章）</b><br/>• slot 说明一个值扮演什么角色<br/>• 位置只给出次序，角色要算出来"]
        C2 -->|"这条向量从哪来、到哪去"| C3
        C3 -->|"查表不带次序"| C4
    end
    subgraph SUB["每层的两种子层（第五至七章）"]
        direction TB
        C5["<b>attention（第五章）</b><br/>• 平均池化、候选商品打分、Q K V 分开<br/>• 自注意力比 DIN 多出的三件事"]
        C6["<b>FFN（第六章）</b><br/>• 按 key 匹配，按 value 写回<br/>• 对应拿 ID 去特征系统拉属性"]
        C7["<b>两者配合（第七章）</b><br/>• FFN 把属性写到主语上<br/>• attention 按问题取走其中一个"]
        C5 -->|"搬来的信息交给每个位置自己加工"| C6
        C6 -->|"一个事实要两种子层接力"| C7
    end
    subgraph EXT["表示空间与扩展（第八、九章）"]
        direction TB
        C8["<b>叠加（第八章）</b><br/>• 特征是方向，数量多于维数<br/>• 没有人工定义的 schema"]
        C9["<b>MoE（第九章）</b><br/>• MMoE 按任务门控，PLE 加共享专家<br/>• LLM 按 token 选 top-k 个专家"]
        C8 -->|"FFN 装不下时怎样扩"| C9
    end
    C10["<b>类比的边界（第十章）</b><br/>• 五处对不上的地方<br/>• 最后一个位置的向量不是整句话的压缩"]
    C4 -->|"向量备好，进入各层"| C5
    C7 -->|"写进去的属性以什么形式存在"| C8
    C9 -->|"把对不上的地方收在一起"| C10
    classDef io fill:#e3f2fd,stroke:#1565c0;
    classDef sub fill:#fdecea,stroke:#c62828;
    classDef ext fill:#fff8e1,stroke:#f9a825;
    classDef all fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3,C4 io;
    class C5,C6,C7 sub;
    class C8,C9 ext;
    class C10 all;
```

**说明**：

- **残差流**：贯穿所有层的那条向量，每层往上加一个增量，相当于一条样本在特征链路上逐站被加工（[第二章](#二残差流一条被反复加工的样本)）。
- **embedding 与输出层**：输入端是稀疏 ID 查 embedding，输出端是双塔召回式的全库内积打分（[第三章](#三embedding-与输出层两头都是查表和内积)）。
- **位置**：推荐样本是一组（slot，值），语言模型的输入是一串（位置，token）（[第四章](#四位置语言模型里的-slot)）。
- **attention**：行为序列建模从平均池化到 DIN 再到自注意力的同一条演进线（[第五章](#五attention从行为序列池化到自注意力)）。
- **FFN**：存在权重里的特征查询，key 在第一个矩阵，value 在第二个矩阵（[第六章](#六ffn存在权重里的特征查询)）。
- **两者配合**：FFN 负责把一整行属性拉回来，attention 负责按问题选列（[第七章](#七attention-与-ffn-配合一个事实怎样被取出来)）。
- **叠加**：768 维里放的特征远多于 768 个，靠的是稀疏和近似正交（[第八章](#八叠加没有-schema-的特征空间)）。
- **MoE**：LLM 的 MoE 和推荐里的 MMoE、PLE 是同一个想法的两种用法（[第九章](#九moe从-mmoeple-到按-token-路由)）。
- **类比的边界**：把前面各章对不上的地方收在一起（[第十章](#十类比的边界)）。

### 1. 两条链路的对照

| 推荐系统的特征链路 | Transformer 里的对应 | 相同的地方 | 不同的地方 |
|---|---|---|---|
| 一条样本逐站加特征 | 残差流 | 每一站读已有内容、追加新内容 | 推荐是拼接，各特征各占几列<br/>Transformer 是相加，共用 768 维 |
| 稀疏特征 ID 查 embedding | token embedding | 按整数编号取表里的一行 | 词表 5 万行，不需要哈希 |
| 双塔召回对全库打分 | 输出层（lm_head） | 一个向量与每个候选的向量做内积 | 候选就是输入用的那张词表 |
| slot（特征域） | 位置 | 说明这个值在样本里的身份 | slot 的含义固定<br/>位置的含义随句子变 |
| 行为序列加权池化（DIN） | attention | 用一个向量给一串向量打分再加权求和 | 每个位置都发起查询<br/>匹配用的和搬运的分开<br/>叠很多层 |
| 拿 ID 去特征系统拉属性 | FFN | 按 key 找到条目，把 value 写回样本 | key 是上下文向量，匹配是模糊的<br/>一条知识分散在很多单元里 |
| 人工定义的特征 schema | 向量空间里的方向 | 每个特征有自己的位置 | 方向是学出来的<br/>数量多于维数，互相不正交 |
| MMoE、PLE | MoE 层 | 多个专家网络加门控 | 推荐按任务门控、全部专家都算<br/>LLM 按 token 门控、只算 top-k 个 |

Table: 推荐系统的特征链路与 Transformer 部件的对照

### 2. 本文的章节安排

第二至四章讲数据的载体和进出，第五至七章讲每层里的两种子层，第八、九章讲表示空间和 FFN 的扩展，第十章收拢类比的边界。

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 主线图<br/>两条链路的对照表 |
| 二 | 残差流 | 推荐样本的加工链路<br/>每层读出、加回<br/>拼接与相加的区别 |
| 三 | embedding 与输出层 | 输入端查表<br/>输出端对全词表做内积<br/>预测下一个 token 与预测下一个商品 |
| 四 | 位置 | slot 与 feasign<br/>（slot，值）与（位置，token）<br/>位置的含义不固定 |
| 五 | attention | 三种池化的手算<br/>YouTube DNN、DIN、自注意力<br/>自注意力多出的三件事<br/>打分是特征交叉，用途是路由 |
| 六 | FFN | 推荐里的特征拼接<br/>匹配、过滤、写回三步的手算<br/>与特征系统的四处不同 |
| 七 | 两者配合 | 「埃菲尔铁塔位于」到「巴黎」的三步<br/>拉整行与选列 |
| 八 | 叠加 | 方向就是特征<br/>二维里放三个特征的手算<br/>与特征哈希的相似处 |
| 九 | MoE | MMoE、PLE、LLM 的 MoE<br/>为什么不是分库分表 |
| 十 | 类比的边界 | 五处对不上的地方<br/>最后一个位置的向量 |
| 十一 | 本文小结 |  |
| 十二 | 自测 | 五道题 |

Table: 本文的章节安排

## 二、残差流：一条被反复加工的样本

### 1. 推荐系统里一条样本的加工链路

广告、推荐的训练样本，从日志到进入网络大致经过五站（各家系统的叫法和切分不完全一样）：

1. **原始样本**：日志里只有 ID 和标签，例如 `userId`、`itemId`、是否点击。
2. **特征拼接**：拿 `userId`、`itemId` 去特征系统查出属性（年龄段、性别、商品类目、价格档），挂到样本上。
3. **特征抽取**：把每个属性值变成一个整数编号，样本变成一串编号。
4. **embedding 查表**：每个编号去参数服务器取一个稠密向量。
5. **网络**：各向量拼接成一个长向量，送进全连接网络打分。

每一站都读样本上已有的内容，再往样本上追加新的内容。追加什么、从哪里查、怎样组合，是人事先定好的。

### 2. Transformer 里的同一件事

Transformer 给每个 token 位置维护一个 768 维向量。每一层从这个向量里读出一些信息，算出一个增量，再加回去。贯穿所有层的这个向量叫残差流（residual stream）[^framework]：

$$x_{l+1} = x_l + \text{Attn}_l(x_l) + \text{FFN}_l\big(x_l + \text{Attn}_l(x_l)\big)$$

写成循环（省略了每个子层前的 LayerNorm）：

```python title="残差流：每层往同一个向量上加两个增量"
x = token_embedding[token_id] + position_embedding[pos]   # 查表
for layer in layers:                                      # GPT-2 small 是 12 层
    x = x + layer.attention(x, 左边所有位置的 x)             # 从别的位置搬信息
    x = x + layer.ffn(x)                                  # 从权重里取信息
logits = x @ token_embedding.T                            # 与词表每一行做内积
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：推荐样本的加工链路与 Transformer 残差流的逐站对照
flowchart LR
    subgraph REC["推荐系统：一条样本"]
        direction TB
        R1["<b>原始样本</b><br/>userId、itemId、标签"]
        R2["<b>特征拼接</b><br/>按 ID 查属性，挂到样本上"]
        R3["<b>特征抽取与 embedding 查表</b><br/>属性值变编号，编号变向量"]
        R4["<b>网络</b><br/>向量拼接后打分"]
        R1 --> R2 --> R3 --> R4
    end
    subgraph TF["Transformer：一个位置的向量"]
        direction TB
        T1["<b>token 编号</b><br/>查 embedding 表，加位置"]
        T2["<b>attention</b><br/>从别的位置搬信息，加回"]
        T3["<b>FFN</b><br/>从权重里取信息，加回"]
        T4["<b>输出层</b><br/>与词表每一行做内积"]
        T1 --> T2 --> T3 --> T4
        T3 -->|"重复 12 层"| T2
    end
    REC ~~~ TF
```

**说明**：

- 残差流就是那条样本，每层的增量就是新追加的特征。
- FFN 这一站对应特征拼接：按当前内容去查，把查到的属性加到样本上（[第六章](#六ffn存在权重里的特征查询)）。
- attention 这一站在推荐里对应行为序列建模：从一串别的向量里挑相关的搬过来（[第五章](#五attention从行为序列池化到自注意力)）。

### 3. 三处不同

1. **相加，不是拼接。** 推荐里每个特征的 embedding 各占长向量的一段，互不干扰。Transformer 里所有增量加在同一个 768 维向量上，新旧信息共用这 768 维（[第八章](#八叠加没有-schema-的特征空间)讲它为什么可行）。
2. **一句话是很多条样本并行加工。** 序列有 $$T$$ 个 token，就有 $$T$$ 条残差流。attention 是它们之间唯一的通道，FFN 只看自己这一条。
3. **链路走很多遍。** 推荐的特征链路走一遍就进网络。Transformer 的「查、加回」重复 12 层，后面的层读到的是前面的层写进去的内容，所以后面的层可以在前面查到的属性上继续查。

## 三、embedding 与输出层：两头都是查表和内积

### 1. 输入端：按编号查表

token embedding 和推荐里稀疏特征的 embedding 是同一个运算：用一个整数编号，从一张矩阵里取出一行。

| 对比项 | 推荐系统的稀疏特征 | GPT-2 small 的 token |
|---|---|---|
| 编号从哪来 | 特征值哈希成整数 | 分词器把文本切成 token，每个 token 一个编号 |
| 表的行数 | 常见为亿级以上，随新 ID 增长 | 50257，固定 |
| 每行的维数 | 常见为 8 到 64 | 768 |
| 表放在哪 | 参数服务器，按需拉取 | 模型权重里的一个矩阵 |
| 编号冲突 | 哈希会冲突 | 没有 |

Table: 稀疏特征 embedding 与 token embedding 的对比

参数服务器按 key 存取参数的做法见[《参数服务器》](/parameter-server.html)。

### 2. 输出端：对全词表做内积

模型最后要给出「下一个 token 是词表里每个词」的分数。做法是拿最后一个位置的向量，与词表里每个 token 的向量做内积，50257 个内积就是 50257 个分数，再过 softmax 变成概率。GPT-2 输出端用的就是输入端那张 embedding 表（[「lm_head：把向量变成词表上的分数」](/transformer-architecture-from-a-sentence-to-the-next-token.html#七lm_head把向量变成词表上的分数)）。

这和双塔召回是同一个形状：

| 对比项 | 双塔召回 | 语言模型的输出层 |
|---|---|---|
| 查询向量 | 用户塔的输出 | 最后一个位置的残差流向量 |
| 候选向量 | 物品塔给每个物品算出的向量 | 词表里每个 token 的向量 |
| 打分 | 内积 | 内积 |
| 取结果 | 近邻检索取 top-k | softmax 后按概率采样一个 |

Table: 双塔召回与语言模型输出层的对比

训练目标也是同一个。YouTube 2016 年的召回模型[^youtube]把「用户下一个会看哪个视频」当成一个在全部视频上的多分类问题，用 softmax 训练。语言模型把「下一个 token 是哪个」当成在全词表上的多分类问题。整个 Transformer 主干可以看成一座很深的用户塔：输入是已经出现的 token 序列，输出是一个用来和所有候选做内积的向量。

## 四、位置：语言模型里的 slot

### 1. slot 与 feasign

推荐系统的特征抽取这一站，通常给每个特征域分配一个编号，叫 slot（也有系统叫 field 或特征域 ID）。属性值和它所在的 slot 一起哈希成一个 64 位整数，常叫 feasign（也有系统叫 fid 或 feature ID），再用 feasign 去查 embedding。一条样本抽取之后是这样一组（slot，feasign）：

| slot | 这个 slot 的含义 | 原始属性值 | feasign（示意） |
|---:|---|---|---|
| 101 | 用户年龄段 | 25 到 30 岁 | hash(101, "25-30") |
| 102 | 用户性别 | 男 | hash(102, "M") |
| 205 | 商品类目 | 户外 | hash(205, "户外") |
| 206 | 商品价格档 | 高 | hash(206, "高") |

Table: 一条推荐样本抽取后的 slot 与 feasign（示意）

slot 的作用是说明一个值在样本里的身份。同样是字符串「高」，在价格档 slot 里和在用户消费力 slot 里是两个不同的特征，得到两个不同的 embedding。模型里按 slot 做的事（哪两个 slot 做交叉、每个 slot 的 embedding 占拼接向量的哪一段）也都依赖它。

### 2. （slot，值）与（位置，token）

attention 本身分不出次序：把输入的 token 换个顺序，每个 token 得到的结果只是跟着换位置（[「位置 embedding：告诉模型这是第几个 token」](/transformer-architecture-from-a-sentence-to-the-next-token.html#四位置-embedding告诉模型这是第几个-token)里有换序实验）。所以要另外告诉模型每个 token 在第几位。GPT-2 的做法是再查一张位置表，把位置向量加到 token 向量上。

两边的输入因此是同一种结构：

| 对比项 | 推荐样本 | 语言模型的输入 |
|---|---|---|
| 输入是什么 | 一组（slot，值） | 一串（位置，token） |
| 值怎样变成向量 | 按 feasign 查表 | 按 token 编号查表 |
| 身份怎样进入模型 | 哈希时带上 slot<br/>拼接时每个 slot 占固定的一段 | 位置向量加到 token 向量上 |

Table: 推荐样本与语言模型输入的结构对比

### 3. 位置的含义不固定

两者的差别在于「身份」是不是事先定好的。

- slot 101 永远是年龄段。人在定义 schema 时就规定了每个 slot 的含义，模型不需要去猜。
- 第 5 个位置上的 token 在这句话里可能是主语，在下一句话里可能是介词。位置只给出次序，一个 token 在句子里扮演什么角色，要靠 attention 看了上下文之后算出来，算出的结果写在残差流里。

语言没有现成的 schema，模型要在处理每句话时自己把它建出来。这是 Transformer 需要很多层 attention 的原因之一。

## 五、attention：从行为序列池化到自注意力

### 1. 三种池化的手算

推荐里的一个经典问题：用户点过一串商品，现在来了一个候选商品，怎样把这串历史变成一个向量送进网络。下面用一个小例子把三种做法各算一遍。用户历史是登山鞋、机械键盘、奶茶，候选商品是冲锋衣；每个商品的向量有三维，含义是（户外，数码，价格档）。

```python title="行为序列的三种池化：平均、候选商品打分、Q K V 分开"
import math

# 每个商品的向量：(户外, 数码, 价格档)
history = {"登山鞋": (1, 0, 1), "机械键盘": (0, 1, 1), "奶茶": (0, 0, -1)}
target = (1, 0, 1)                      # 候选商品：冲锋衣

def dot(a, b): return sum(x * y for x, y in zip(a, b))
def softmax(s):
    e = [math.exp(v) for v in s]
    return [v / sum(e) for v in e]
def pool(weights, values):              # 按权重对 values 加权求和
    return [sum(w * v[i] for w, v in zip(weights, values)) for i in range(len(values[0]))]
def fmt(v): return "(" + ", ".join(f"{x:.3f}" for x in v) + ")"

items = list(history.values())

# ① 平均池化：没有 Q，没有 K，权重都是 1/3
print("① 平均池化      权重", fmt([1 / 3] * 3), "输出", fmt(pool([1 / 3] * 3, items)))

# ② 用候选商品打分：Q = 候选向量，K = V = 历史商品向量
w = softmax([dot(target, e) for e in items])
print("② 候选商品打分  权重", fmt(w), "输出", fmt(pool(w, items)))

# ③ Q、K、V 各自投影：只按品类（前两维）匹配，只搬价格档（第三维）
q = target[:2]                          # W_Q：取前两维
ks = [e[:2] for e in items]             # W_K：取前两维
vs = [e[2:] for e in items]             # W_V：取第三维
w = softmax([dot(q, k) for k in ks])
print("③ Q、K、V 分开  权重", fmt(w), "输出", fmt(pool(w, vs)))
```

在 Python 3.9 上运行的输出（权重的三个数依次对应登山鞋、机械键盘、奶茶）：

```text title="三种池化的权重与输出"
① 平均池化      权重 (0.333, 0.333, 0.333) 输出 (0.333, 0.333, 0.333)
② 候选商品打分  权重 (0.705, 0.259, 0.035) 输出 (0.705, 0.259, 0.930)
③ Q、K、V 分开  权重 (0.576, 0.212, 0.212) 输出 (0.576)
```

**说明**：

- ① 不管候选商品是什么，输出都一样。奶茶和登山鞋对「要不要推冲锋衣」的贡献相同。
- ② 用候选商品的向量和每个历史商品的向量做内积当分数：登山鞋 2 分，机械键盘 1 分，奶茶 −1 分，softmax 之后登山鞋占 0.705。机械键盘拿到 1 分是因为它和冲锋衣一样贵，价格档这一维也参与了匹配。
- ③ 把「拿什么匹配」和「搬什么过来」分开：只用品类两维打分，机械键盘和奶茶都是 0 分，登山鞋 1 分；搬过来的只有价格档，输出 0.576 的意思是「和冲锋衣同品类的历史商品偏贵」。

### 2. 三种做法各自对应的模型

| 做法 | 推荐里的代表 | 谁发起查询 | 分数怎么算 | 加权求和的对象 |
|---|---|---|---|---|
| ① 平均池化 | YouTube 2016 年的召回模型 | 没有查询 | 不算，权重都是 $$1/N$$ | 历史商品的 embedding |
| ② 候选商品打分 | DIN | 候选商品 | 候选与历史商品的 embedding 一起送进一个小网络 | 历史商品的 embedding |
| ③ Q、K、V 分开 | Transformer 的自注意力 | 序列里的每个位置 | $$W_Q x$$ 与 $$W_K x$$ 的内积，再 softmax | $$W_V x$$ |

Table: 行为序列池化的三种做法与对应的模型

**说明**：

- DIN（Deep Interest Network，深度兴趣网络）[^din]是阿里 2018 年的点击率模型。它的打分不是内积，而是把候选商品和历史商品的 embedding 送进一个小的全连接网络；权重也不做 softmax 归一化，为的是保留兴趣的强度。上面的 ② 为了能和 ③ 对比，用了内积加 softmax。
- $$W_Q$$ 和 $$W_K$$ 是两个不同的矩阵，这一点可以对照双塔：用户塔和物品塔是两座不同的塔，因为「查询方」和「被查方」的身份不对称。
- 自注意力后来也直接用进了推荐，SASRec[^sasrec] 和阿里的 BST[^bst] 都是用 Transformer 层对行为序列建模。

attention 一层的完整计算是 $$\text{softmax}(QK^\top/\sqrt{d_k})\,V$$，六步手算见[「Attention 子层：让 token 互相看」](/transformer-architecture-from-a-sentence-to-the-next-token.html#三attention-子层让-token-互相看)。

### 3. 自注意力比 DIN 多出的三件事

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：DIN 与自注意力里谁向谁发起查询（箭头从查询方指向被查方）
flowchart LR
    subgraph DINP["DIN：只有候选商品发起查询"]
        direction TB
        DQ["<b>冲锋衣</b><br/>候选商品"]
        D1["登山鞋"]
        D2["机械键盘"]
        D3["奶茶"]
        DQ -->|"0.705"| D1
        DQ -->|"0.259"| D2
        DQ -->|"0.035"| D3
    end
    subgraph SAP["自注意力：每个位置都向左边的位置发起查询"]
        direction TB
        S1["埃菲尔"]
        S2["铁塔"]
        S3["位于"]
        S2 --> S1
        S3 --> S1
        S3 --> S2
    end
    DINP ~~~ SAP
```

1. **每个位置都发起查询。** DIN 里只有候选商品向历史发问，历史商品之间不交流，得到的是一个池化向量。自注意力里序列的每个位置都当一次查询方，同时也当别人的被查方；$$T$$ 个位置进去，$$T$$ 个更新过的向量出来。图里省略了每个位置对自己的查询；只能查左边是因果掩码的要求（[第十章](#十类比的边界)）。
2. **搬运的内容和匹配的内容分开。** DIN 匹配上登山鞋，搬过来的就是登山鞋的整个 embedding。自注意力多一个 $$W_V$$：匹配用的是一组特征，搬过来的可以是另一组。例如「毛茸茸的 蓝色 生物」里，「生物」找「毛茸茸的」靠的是「你是不是我前面的形容词」，匹配上之后要搬过来的是「毛茸茸」这个含义，不是「形容词」这个身份。
3. **很多个头，很多层。** GPT-2 small 每层 12 个头，每个头有自己的 $$W_Q$$、$$W_K$$、$$W_V$$，在 64 维的子空间里各问各的问题，各头的输出都加回残差流；这样的层叠 12 层。DIN 相当于 1 层 1 个头，而且只有 1 个查询方。

### 4. 打分是特征交叉，用途是路由

$$q^\top k = x_i^\top W_Q^\top W_K\, x_j$$ 是两个向量之间的二阶交叉，形式上和 FM（Factorization Machine，因子分解机）里两个特征隐向量的内积是一类东西。区别在于交叉结果的用途：

- FM 里，交叉值直接加进预测分数，它本身就是一个特征。
- attention 里，交叉值只是权重，决定从哪个位置搬多少；真正进入残差流的是被搬过来的 $$W_V x_j$$。

所以 attention 的主要职责是在位置之间搬运信息。「A 和 B 同时出现」这样的组合特征，更多是搬运之后由 FFN 的非线性做出来的，下一章的例子里就有一个。

## 六、FFN：存在权重里的特征查询

### 1. 推荐里的特征拼接

原始样本里只有 `itemId`。要知道这个商品的类目、价格档、品牌，得拿 `itemId` 去特征系统查，把查到的属性挂到样本上。这一步有三个要素：

1. **key**：`itemId`，精确匹配。
2. **value**：这个商品的一行属性。
3. **拉哪些字段**：由人在特征配置里写明。

特征系统的元数据管理（特征视图、特征集、存储引擎）见[《机器学习中的特征工程》](/feature-engineering-in-machine-learning.html)。

### 2. FFN 的三步：匹配、过滤、写回

FFN（feed-forward network，前馈网络，也叫 MLP）是每层里的第二个子层，只看当前位置自己的向量：

$$\text{FFN}(x) = W_2\,\sigma(W_1 x + b_1)$$

GPT-2 small 里 $$W_1$$ 把 768 维升到 3072 维，$$\sigma$$ 是激活函数 [GELU](# "tip: Gaussian Error Linear Unit，形状接近 ReLU，在 0 附近是平滑的")，$$W_2$$ 再降回 768 维。可以把 3072 个中间单元看成 3072 条记录，每条记录有一个 key 和一个 value[^geva2021]：

1. **匹配**：单元的分数是输入 $$x$$ 与这个单元的 key 的内积，加一个偏置。
2. **过滤**：激活函数把分数低的单元压到 0。
3. **写回**：每个单元按自己的激活值，把自己的 value 加进输出；输出再加回残差流。

下面是一个 6 维、3 个单元的小例子。残差流的 6 个方向分别表示「埃菲尔」「东京」「铁塔」「在巴黎」「在东京」「是建筑」；为了手算方便，激活函数用 ReLU（负数归零，正数不变）。

```python title="FFN 当作一张按内容查的表：三个单元，三种输入"
# 残差流的 6 个方向：埃菲尔, 东京, 铁塔, 在巴黎, 在东京, 是建筑
keys   = [(1, 0, 1, 0, 0, 0),   # 单元 1 的 key：埃菲尔 且 铁塔
          (0, 1, 1, 0, 0, 0),   # 单元 2 的 key：东京 且 铁塔
          (0, 0, 1, 0, 0, 0)]   # 单元 3 的 key：铁塔
bias   = [-1, -1, 0]
values = [(0, 0, 0, 1, 0, 0),   # 单元 1 的 value：写入「在巴黎」
          (0, 0, 0, 0, 1, 0),   # 单元 2 的 value：写入「在东京」
          (0, 0, 0, 0, 0, 1)]   # 单元 3 的 value：写入「是建筑」

def ffn(x):
    out = [0] * len(x)
    acts = []
    for key, b, value in zip(keys, bias, values):          # 对每个中间单元
        score = sum(k * xi for k, xi in zip(key, x)) + b   # ① 与 key 做内积
        act = max(score, 0)                                # ② ReLU：没对上的归零
        acts.append(act)
        for i, v in enumerate(value):                      # ③ 按激活值把 value 加进输出
            out[i] += act * v
    return acts, out

for name, x in [("埃菲尔 + 铁塔", (1, 0, 1, 0, 0, 0)),
                ("东京 + 铁塔",   (0, 1, 1, 0, 0, 0)),
                ("只有 埃菲尔",   (1, 0, 0, 0, 0, 0))]:
    acts, out = ffn(x)
    after = [a + b for a, b in zip(x, out)]                # 残差相加
    print(f"{name}  激活 {acts}  FFN 输出 {out}  相加后 {after}")
```

在 Python 3.9 上运行的输出：

```text title="三种输入下各单元的激活值、FFN 输出与相加后的残差流"
埃菲尔 + 铁塔  激活 [1, 0, 1]  FFN 输出 [0, 0, 0, 1, 0, 1]  相加后 [1, 0, 1, 1, 0, 1]
东京 + 铁塔  激活 [0, 1, 1]  FFN 输出 [0, 0, 0, 0, 1, 1]  相加后 [0, 1, 1, 0, 1, 1]
只有 埃菲尔  激活 [0, 0, 0]  FFN 输出 [0, 0, 0, 0, 0, 0]  相加后 [1, 0, 0, 0, 0, 0]
```

第一种输入的计算过程画出来是这样：

![输入为「埃菲尔 + 铁塔」时 FFN 的匹配、过滤、写回三步（6 维、3 个单元的手算例子）](/img/in-post/transformer-through-a-recommender-system-lens-ffn-lookup.svg)

**说明**：

- 橙色从头跟到尾：输入里「埃菲尔」「铁塔」两格是 1，对上单元 1 的 key，分数 1 + 1 − 1 = 1，单元 1 把它的 value「在巴黎」写进输出，相加后残差流的「在巴黎」一格变成 1。
- 单元 2 的 key 是「东京 且 铁塔」，输入只对上「铁塔」，分数 0 + 1 − 1 = 0，没有写入。
- 单元 3 只看「铁塔」，对任何铁塔都写入「是建筑」。
- 「只有 埃菲尔」时三个单元都不触发。单元 1 的偏置 −1 让它成为一个「且」门：两个条件都满足才过线。这就是上一章末尾说的组合特征，它出在 FFN 的非线性上。
- 输入里的「埃菲尔」和「铁塔」原本是两个 token，要先由 attention 把「埃菲尔」的信息搬到「铁塔」的位置，这个位置的 FFN 才能看到「埃菲尔 且 铁塔」。

### 3. 与特征系统的对应和四处不同

| 特征系统 | FFN |
|---|---|
| 特征表 | $$W_1$$ 与 $$W_2$$ 两个矩阵，训练时写入 |
| 用 `itemId` 精确匹配一行 | 输入向量与每个单元的 key 做内积 |
| 配置里写明拉哪些字段 | key 决定匹配什么，激活函数决定过不过线 |
| 把属性挂到样本上 | 把 value 加回残差流 |

Table: 特征系统的查询与 FFN 的三步

1. **key 是上下文向量，不是 ID。** 特征系统的 key 是样本自带的 `itemId`。FFN 的输入是 attention 已经加工过的向量，同一个 token 在不同上下文里会对上不同的 key。
2. **匹配是模糊的。** 内积没有「等于」和「不等于」，只有分数高低；相近的输入会不同程度地触发同一个单元。
3. **一条知识不住在一个单元里。** 例子里一个单元存一条事实，是为了手算。真实模型里一个事实由很多单元、很多层共同写入，一个单元也会参与很多互不相干的事实（[第八章](#八叠加没有-schema-的特征空间)）。
4. **「拉哪些字段」是学出来的，而且偏向多拉。** 决定匹配什么的是 $$W_1$$ 里的 key，激活函数只是一道阈值。下一章会看到，FFN 倾向于把一个实体的很多属性一起写进残差流，挑哪一个用是后面 attention 的事。

FFN 占 GPT-2 small 一层参数的三分之二，知识主要存在这里，推导见[「FFN 子层：让每个 token 自己想一想」](/transformer-architecture-from-a-sentence-to-the-next-token.html#五ffn-子层让每个-token-自己想一想)。

## 七、attention 与 FFN 配合：一个事实怎样被取出来

模型读到「埃菲尔铁塔位于」，要输出「巴黎」。这里把「埃菲尔」「铁塔」「位于」各当作一个 token（示意，真实分词更碎）。Geva 等 2023 年在 GPT-2 XL 和 GPT-J 上追踪了这类事实的取出过程[^geva2023]，Meng 等 2022 年的 ROME（Rank-One Model Editing，秩一模型编辑）[^rome]则通过改中间层 FFN 的权重直接改写了模型记住的事实。两项工作给出的图景可以归成三步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：「埃菲尔铁塔位于」取出「巴黎」的三步：FFN 往主语位置写属性，attention 从最后一个位置取走其中一个
flowchart TB
    A["<b>① 浅层 attention：认出实体</b><br/>• 发生在「铁塔」的位置<br/>• 把「埃菲尔」的信息搬过来"]
    B["<b>② 浅层到中层的 FFN：给主语补属性</b><br/>• 仍在「铁塔」的位置<br/>• 写入在巴黎、在法国、是建筑、铁制等很多属性"]
    C["<b>③ 深层 attention：按问题取属性</b><br/>• 发生在最后一个位置「位于」<br/>• 查询的是「所在城市」，从「铁塔」的位置取走「在巴黎」"]
    D["<b>输出层</b><br/>最后一个位置的向量与词表做内积，「巴黎」分数最高"]
    A -->|"这个位置现在表示「埃菲尔铁塔」"| B
    B -->|"属性都在主语位置的残差流里"| C
    C -->|"「在巴黎」到了最后一个位置"| D
```

**说明**：

- ② 就是上一章的例子：「铁塔」位置的 FFN 看到「埃菲尔 且 铁塔」，写入「在巴黎」和「是建筑」。
- ② 写入的属性比这个问题需要的多。问题如果换成「埃菲尔铁塔的材料是」，② 不变，③ 取走的变成「铁制」。
- ③ 用的是[第五章](#五attention从行为序列池化到自注意力)的第三种做法：匹配用的（「你是不是我要问的那个主语」）和搬运的（主语的某一个属性）不是同一组特征。

用特征系统的话说：**FFN 按主键把一整行属性拉回来，attention 再按当前的问题选列。**推荐系统里这两步的顺序相反，先由人在配置里选好列，再去拉。

这个图景来自对 GPT-2 量级模型的分析，是简化过的：真实模型里三步在层上有重叠，每一步都由很多个头和很多个单元共同完成。

## 八、叠加：没有 schema 的特征空间

### 1. 方向就是特征

推荐模型里，一个特征在长向量里的位置是 schema 定的：slot 101 的 embedding 占第 0 到 15 维，slot 102 占第 16 到 31 维。想知道模型看到的年龄段是什么，去读那 16 维。

残差流里没有这样的分段。上一章说 FFN 往残差流里「写入在巴黎」，写入的是一个 768 维的向量，也就是 768 维空间里的一个方向；后面的 attention 或 FFN 读这个属性，就是拿残差流和这个方向做内积。第六章的例子为了手算，让每个特征独占一维，真实模型不是这样。

### 2. 二维里放三个特征

768 维只能放 768 个互相正交的方向，模型要表示的特征远多于这个数。它的做法是让方向只是近似正交，叫叠加（superposition）[^toy]。最小的例子是在二维平面上放三个特征，方向两两夹 120°：

$$f_1 = (1,\ 0),\quad f_2 = (-0.5,\ 0.866),\quad f_3 = (-0.5,\ -0.866)$$

读一个特征就是拿向量与它的方向做内积。三个方向两两的内积是 $$\cos 120° = -0.5$$，所以一个特征出现时，另外两个特征会读到 −0.5 的串扰：

| 实际出现的特征 | 向量 $$x$$ | 读 $$f_1$$ | 读 $$f_2$$ | 读 $$f_3$$ | 过 ReLU 之后 |
|---|---|---:|---:|---:|---|
| 只有 $$f_2$$ | (−0.5, 0.866) | −0.5 | 1 | −0.5 | (0, 1, 0)，读对了 |
| $$f_1$$ 和 $$f_2$$ 同时出现 | (0.5, 0.866) | 0.5 | 0.5 | −1 | (0.5, 0.5, 0)，两个都只读到一半 |

Table: 二维平面上三个特征的读出：只出现一个时能读对，同时出现两个时互相干扰

**说明**：

- 只出现一个特征时，串扰是负的，ReLU 把它清掉，三个特征都能读对。两维放下了三个特征。
- 两个特征同时出现时就读不准了。叠加能成立的前提是特征稀疏：任何一个位置上，同时出现的特征只占全部特征的很小一部分。
- 维数越高，能放下的近似正交方向越多，增长速度远快于维数本身。

### 3. 与特征哈希的相似处

推荐里有一个做法和它很像：特征哈希。几十亿个 feasign 哈希进一张行数少得多的 embedding 表，不同的特征会撞到同一行，模型照样能用，原因同样是稀疏，一条样本里同时出现的特征很少，撞在一起的两个特征很少同时出现。

叠加带来的后果是模型内部不好读：

- 一个 FFN 单元、残差流的一个维度，通常同时参与很多互不相干的特征，单看它的取值说不出含义。
- 特征没有登记表。要知道模型里有哪些特征，得事后从激活值里把它们分解出来，常用的工具是稀疏自编码器[^mono]。

推荐系统的 schema 是人写的，查得到；Transformer 的 schema 是训练出来的，要反过来挖。

## 九、MoE：从 MMoE、PLE 到按 token 路由

### 1. 推荐里的多专家网络

MoE（Mixture of Experts，混合专家）在推荐里比在 LLM 里用得早。

- **MMoE**（Multi-gate Mixture-of-Experts）[^mmoe]：Google 2018 年为多任务学习提出。底层放几个专家网络，每个任务（点击、转化、时长）有自己的门控，门控按输入算出一组权重，把所有专家的输出加权求和后交给这个任务的塔。
- **PLE**（Progressive Layered Extraction）[^ple]：腾讯 2020 年提出。把专家分成所有任务共享的和每个任务专属的，减少任务之间互相拖累。

### 2. LLM 里的 MoE 层

LLM 的 MoE 把每层的 FFN 换成多个并列的 FFN（专家），前面加一个路由器；attention 不动。路由器是一个线性层，对每个 token 的向量给每个专家打分，只让分数最高的 $$k$$ 个专家参与计算。[Mixtral 8x7B](https://arxiv.org/abs/2401.04088) 每层 8 个专家选 2 个；DeepSeek-V3 每层 256 个路由专家选 8 个，另有 1 个每个 token 都经过的共享专家。参数量、算量和通信的推导见[《现代 LLM 结构（06）：MoE 的路由、激活参数量与通信形态》](/moe-compute-and-communication.html)。

| 对比项 | MMoE | PLE | LLM 的 MoE 层 |
|---|---|---|---|
| 门控按什么选 | 按任务，每个任务一个门控 | 按任务 | 按 token，每层每个 token 选一次 |
| 每次用到几个专家 | 全部，软加权 | 全部，软加权 | 只算 top-k 个，其余不算 |
| 共享专家 | 所有专家都共享 | 共享专家加任务专属专家 | DeepSeek 系列有共享专家，Mixtral 没有 |
| 要解决的问题 | 任务之间既要共享又有冲突 | 任务之间互相拖累 | 参数量增加而每个 token 的计算量不跟着增加 |

Table: MMoE、PLE 与 LLM 的 MoE 层的对比

PLE 的「共享专家加专属专家」和 DeepSeekMoE[^deepseekmoe] 的「共享专家加路由专家」是同一个结构，动机也接近：把大家都要用的东西单独放，专属部分才能各管各的。

按第六章的说法，FFN 是一张存在权重里的特征表，MoE 就是把这张表拆成很多张小表，每个 token 只查其中几张。

### 3. MoE 不是分库分表

顺着「拆表」很容易把 MoE 想成特征存储的分库分表加路由，这个类比有四处对不上：

1. **数据没有唯一的归属。** 分库分表里一条数据只在一个分片上，路由错了就查不到。MoE 的专家是一起训练出来的，一条知识可以分散在多个专家里；路由是学出来的打分，没有对错，只有好坏。
2. **专家不按主题分工。** Mixtral 的论文专门看过路由结果，没有发现专家按主题（数学、生物、哲学）分工，路由更多跟句法和 token 在句子里的位置有关。
3. **省的是算量，不是存储。** 分库分表是因为一台机器存不下。MoE 的全部专家都要放在显存里，省下的是每个 token 的计算量。
4. **负载均衡防的是训练塌缩。** 分片要均衡是怕热点打爆一台机器。MoE 训练时要均衡，首先是怕路由器把 token 都送给少数几个专家，其余专家得不到训练，等于白占参数；部署时负载不均才进一步变成算力和通信的问题。

## 十、类比的边界

### 1. 五处对不上的地方

| 推荐系统的特征链路 | Transformer | 出处 |
|---|---|---|
| 特征由人定义，有 schema，可以逐个查看 | 特征是训练出来的方向，数量多于维数，要事后分解才能看到 | [第八章](#八叠加没有-schema-的特征空间) |
| 按 ID 精确查，一条记录在一个地方 | 按内积模糊匹配，一条知识分散在很多单元和很多层 | [第六章](#六ffn存在权重里的特征查询) |
| 新特征拼接在后面 | 新特征加在同一个向量上 | [第二章](#二残差流一条被反复加工的样本) |
| 链路走一遍 | 「查、加回」重复很多层，后面的层在前面查到的内容上继续查 | [第二章](#二残差流一条被反复加工的样本) |
| 一条样本一个标签 | 一句话的每个位置都预测自己的下一个 token，每个位置只能看左边 | 本章第 2 节 |

Table: 推荐系统的特征链路与 Transformer 对不上的五处

### 2. 最后一个位置的向量不是整句话的压缩

GPT 这类模型的 attention 带因果掩码：每个位置只能查询自己左边的位置。原因是训练方式，一句话的 $$T$$ 个位置同时各预测自己的下一个 token，相当于一条序列产出 $$T$$ 条训练样本，要是能看到右边，答案就漏了。

生成时只用最后一个位置的向量去预测下一个 token，容易让人以为整句话被压缩进了这一个向量。电影《降临》里七肢桶的文字是这个印象的一个好图像：一个环形符号就是一整句话，句子的各部分同时成形，没有先后。Transformer 在两点上和它相反：

1. **不需要压缩。** 最后一个位置在每一层都能通过 attention 回头读前面所有位置的残差流，它只需要取回预测下一个 token 用得上的那部分。把整句话压进一个定长向量是早期 RNN 编码器-解码器的做法，句子一长就装不下，attention 正是为了去掉这个瓶颈提出的[^bahdanau]（[《深度学习基础（10）：RNN——从 LSTM 到 attention 的诞生》](/rnn-lstm-and-the-birth-of-attention.html)）。
2. **有严格的先后。** GPT 逐个 token 从左到右生成，写前面的词时后面的词还不存在。

## 十一、本文小结

- **残差流**对应一条被逐站加工的样本：每层读出一些内容，把增量加回去。不同的是新内容与旧内容相加而不是拼接，并且这个过程重复很多层。
- **embedding 和输出层**两头都是推荐里的老做法：输入端按编号查表，输出端像双塔召回一样对全词表做内积；预测下一个 token 和预测下一个商品是同一种多分类。
- **位置**和 slot 都在说明一个值的身份，但 slot 的含义是人定的，位置只给出次序，角色要由 attention 算出来。
- **attention** 是行为序列池化的延续：平均池化没有查询，DIN 用候选商品查询，自注意力让每个位置都查询，并把匹配用的（Q、K）和搬运的（V）分开。它的打分是特征交叉，用途是决定从哪里搬。
- **FFN** 是存在权重里的特征查询：$$W_1$$ 里是 key，激活函数是阈值，$$W_2$$ 里是 value。它的匹配是模糊的，一条知识分散在很多单元里。
- **一个事实的取出**要两种子层接力：FFN 把主语的很多属性写到主语的位置上，深层的 attention 按问题取走其中一个。
- **叠加**让 768 维放下远多于 768 个特征，代价是没有可查的 schema。
- **MoE** 和推荐里的 MMoE、PLE 同源；它按 token 稀疏地选专家，省的是算量。

配套代码：本文两个手算例子的完整代码都已贴在正文里，只用 Python 标准库，在 CPU 上直接运行。

## 十二、自测

1. 残差流更新新内容的方式，与推荐模型里追加特征的方式有什么不同？

   <details markdown="1"><summary>答案</summary>

   推荐模型把各特征的 embedding 拼接，每个特征占长向量里固定的一段；残差流把每层的增量加在同一个 768 维向量上，所有特征共用这些维度。见[第二章](#二残差流一条被反复加工的样本)。
   </details>

2. 第五章的例子里，做法 ② 给机械键盘的权重是 0.259，做法 ③ 给它的权重是 0.212，和奶茶相同。为什么 ③ 里机械键盘和奶茶权重相同？

   <details markdown="1"><summary>答案</summary>

   ③ 只用品类两维（户外、数码）匹配。冲锋衣的查询向量是 (1, 0)，机械键盘的 key 是 (0, 1)，奶茶的 key 是 (0, 0)，两者与查询的内积都是 0，所以 softmax 之后权重相同。② 里价格档也参与匹配，机械键盘因为同样贵多得了 1 分。见[第五章](#五attention从行为序列池化到自注意力)。
   </details>

3. 第六章的例子里，输入只有「埃菲尔」时单元 1 的激活值是多少？把单元 1 的偏置从 −1 改成 0，激活值变成多少，会带来什么问题？

   <details markdown="1"><summary>答案</summary>

   偏置 −1 时分数是 1 + 0 − 1 = 0，激活值 0。偏置改成 0 后分数是 1，激活值 1，「在巴黎」会被写进任何含「埃菲尔」的位置，不管后面是不是「铁塔」；单元 1 不再是「且」门。见[第六章](#六ffn存在权重里的特征查询)。
   </details>

4. 「埃菲尔铁塔位于」换成「埃菲尔铁塔的材料是」，第七章的三步里哪一步的结果不变，哪一步变了？

   <details markdown="1"><summary>答案</summary>

   ① 认出实体和 ② FFN 给主语写入属性都不变，因为它们发生在「铁塔」的位置，只看得到左边，看不到后面问的是什么。③ 变了：最后一个位置的 attention 查询的属性从「所在城市」变成「材料」，取走的是「铁制」。见[第七章](#七attention-与-ffn-配合一个事实怎样被取出来)。
   </details>

5. LLM 的 MoE 层把总参数量变大了，每个 token 的计算量和需要的显存分别怎样变化？

   <details markdown="1"><summary>答案</summary>

   每个 token 只经过 top-k 个专家（加上共享专家），计算量按激活的参数量算，不随专家总数增加。全部专家都要放在显存里，显存按总参数量算。所以 MoE 省的是算量，不是存储。见[第九章](#九moe从-mmoeple-到按-token-路由)。
   </details>

[^q0]: 残差流对应一条逐站加特征的样本，但新内容是相加而不是拼接，并且重复很多层；token embedding 对应稀疏 ID 查表，输出层对应双塔召回的全库内积打分；位置对应 slot，但含义不固定；attention 对应 DIN 式的行为序列加权池化，但每个位置都发起查询、匹配用的和搬运的分开；FFN 对应拿 ID 去特征系统拉属性，但匹配是模糊的、一条知识分散在很多单元里；MoE 对应 MMoE 和 PLE，但按 token 稀疏选专家。总的差别是特征和 schema 由训练得到，以叠加的方式共用同一个向量空间。详见[第一章的对照表](#1-两条链路的对照)和[第十章](#十类比的边界)。

[^framework]: 「残差流」这个说法来自 Elhage 等 2021，[*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html)。

[^youtube]: Covington, Adams & Sargin, *Deep Neural Networks for YouTube Recommendations* (RecSys 2016)：召回模型把观看历史的视频 embedding 取平均，训练目标是在全部视频上的 softmax 分类，线上用内积近邻检索。

[^din]: Zhou 等，[*Deep Interest Network for Click-Through Rate Prediction*](https://arxiv.org/abs/1706.06978) (KDD 2018)。

[^sasrec]: Kang & McAuley，[*Self-Attentive Sequential Recommendation*](https://arxiv.org/abs/1808.09781) (ICDM 2018)。

[^bst]: Chen 等，[*Behavior Sequence Transformer for E-commerce Recommendation in Alibaba*](https://arxiv.org/abs/1905.06874) (2019)。

[^geva2021]: Geva 等，[*Transformer Feed-Forward Layers Are Key-Value Memories*](https://arxiv.org/abs/2012.14913) (EMNLP 2021)。

[^geva2023]: Geva 等，[*Dissecting Recall of Factual Associations in Auto-Regressive Language Models*](https://arxiv.org/abs/2304.14767) (EMNLP 2023)。

[^rome]: Meng 等，[*Locating and Editing Factual Associations in GPT*](https://arxiv.org/abs/2202.05262) (NeurIPS 2022)。

[^toy]: Elhage 等 2022，[*Toy Models of Superposition*](https://transformer-circuits.pub/2022/toy_model/index.html)。

[^mono]: Bricken 等 2023，[*Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*](https://transformer-circuits.pub/2023/monosemantic-features/index.html)。

[^mmoe]: Ma 等，*Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts* (KDD 2018)。

[^ple]: Tang 等，*Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations* (RecSys 2020)。

[^deepseekmoe]: Dai 等，[*DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*](https://arxiv.org/abs/2401.06066) (2024)。

[^bahdanau]: Bahdanau, Cho & Bengio，[*Neural Machine Translation by Jointly Learning to Align and Translate*](https://arxiv.org/abs/1409.0473) (2014)。
