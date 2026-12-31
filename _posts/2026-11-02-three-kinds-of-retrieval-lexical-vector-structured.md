---
layout: post
series: retrieval-and-knowledge
title: "检索与知识接入（02）：三类检索——词法、向量、结构化，coding agent 为什么只用 grep"
subtitle: "Three Kinds of Retrieval: Lexical, Vector, Structured — and Why Coding Agents Grep"
tags: [AI, LLM, AI-Application, RAG, Retrieval, Coding Agent]
catalog: true
date: 2026-11-02
---

"RAG"这个词让很多人以为检索只有一种做法：切块、embedding、向量库、top-k。实际上检索有三类，各有前提条件，生产系统几乎总是混用：**词法 / 精确**（grep、glob、BM25、全文索引），**向量 / 语义**（embedding + 近似最近邻），**结构化**（SQL、API、图谱、本体）。三类不是新旧之分，是**适用条件**之分——同一份语料满足哪类的前提，就用哪类。

2025–2026 年最好的教材是 coding agent 的架构分歧。Claude Code 的团队公开说他们从 RAG 加本地向量库起步，然后放弃了它，因为 agent 拿着 grep 自己搜"通常效果更好"，还避开了索引带来的安全、隐私、过期与可靠性问题；Cline 从设计上不索引；Sourcegraph 在 Cody 5.3 里移除了 embedding。同时 Cursor 与 Windsurf 继续索引，并为保持索引新鲜建了一整套机器：Merkle 树同步文件哈希、按块哈希缓存 embedding、内容证明。两个最好的 coding agent 在架构层面不同意——分歧点不是语义与词法谁更准，是**谁付过期税**。理解这个分歧，就理解了三类检索的分工。

本篇要回答的核心问题是：

> **三类检索各适合什么、不适合什么？[^q0] Claude Code 为什么放弃向量库而 Cursor 没有，分歧的真正轴是什么？[^q1] 为什么把 coding agent 的 grep 经验搬到企业文档上会失败？[^q2]**

## 一、总览

本篇先把三类检索并列讲完：第二到四章各讲一类的前提、买到的与付出的，三章之间不是先后关系，哪类的前提成立就用哪类。第五章用 coding agent 的两个阵营检验这三类在代码上的取舍，此时向量索引的过期代价已经讲过，可以直接算过期税由谁付。第六章把代码上的结论推广到各种语料。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：三类检索并列讲完各自的前提与代价，再用 coding agent 的分歧检验它们在代码上的取舍，最后推广成按语料混用的原则
flowchart TB
    K["<b>三类检索（第二至四章）</b><br/>• 词法检索（第二章）<br/>◦ 前提：精确标识符、范围可枚举、能多轮迭代<br/>◦ 买到零过期、不出机器，付多轮与 token<br/>• 向量检索（第三章）<br/>◦ 解决词汇不匹配<br/>◦ 代价：过期、精确匹配差、不透明<br/>• 结构化检索（第四章）<br/>◦ 词法与向量都不编码关系<br/>◦ LSP、SQL、本体、图谱补上关系"]
    C5["<b>coding agent 的分歧（第五章）</b><br/>• 索引阵营：Cursor、Windsurf<br/>• agentic 阵营：Claude Code、Codex CLI、Cline<br/>• 真正的轴：过期税付在写路径还是读路径"]
    C6["<b>混用的原则（第六章）</b><br/>• 按语料的性质选主力<br/>• 三类做成工具，让 agent 选<br/>• 不照搬 coding agent 或企业知识库的经验"]
    K -->|"三类在代码上怎么取舍"| C5
    C5 -->|"从代码推广到各种语料"| C6
    classDef kinds fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef code fill:#fff7e0,stroke:#c98a00,color:#222
    classDef mix fill:#eefaf0,stroke:#4d9a5c,color:#222
    class K kinds
    class C5 code
    class C6 mix
```

**说明**：

- **三类检索**：词法在精确标识符、范围可枚举、能多轮迭代三个前提下最好，附一段手写 BM25（[第二章](#二词法检索前提满足时它更好)）；向量补上词汇不匹配，代价是过期与精确匹配差（[第三章](#三向量检索解决词汇不匹配)）；关系只有结构化检索能答（[第四章](#四结构化检索补上关系)）。
- **coding agent 的分歧**：Claude Code 放弃向量库、Cursor 继续索引，两边换到与付出的东西不同，轴是过期税由写路径还是读路径付，哪个划算看读写比（[第五章](#五coding-agent-的分歧三类检索在代码上的取舍)）。
- **混用的原则**：按语料性质选主力与辅助，三类做成工具让 agent 选，代码与企业文档的经验不互相照搬（[第六章](#六混用的原则)）。

### 1. 三类检索

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 180}}}%%
%% 图：三类检索各自的前提、买到的与付出的
flowchart TB
    Q["一条查询"] --> L & V & S
    subgraph L["词法 / 精确：grep、BM25"]
        direction TB
        L1["<b>前提：语料里有精确标识符</b><br/>• 函数名<br/>• 错误码<br/>• 条款编号"] --> L2["买到：零过期、不出机器、可解释"] --> L3["<b>付出：词汇不匹配</b><br/>问「支付失败」找不到 handleDeclined"]
    end
    subgraph V["向量 / 语义：embedding + ANN"]
        direction TB
        V1["<b>前提：问法与写法不同</b><br/>• 同义<br/>• 改述<br/>• 跨语言"] --> V2["买到：语义相近也能召回"] --> V3["<b>付出：索引会过期、要维护</b><br/>X-200 与 X-2000 分不清"]
    end
    subgraph S["结构化：SQL、API、图谱"]
        direction TB
        S1["<b>前提：数据有 schema、问的是关系</b><br/>「这个客户的未完成订单」"] --> S2["买到：精确的关系查询与动作"] --> S3["<b>付出：要有 schema / 语义层</b><br/>非结构化文档用不上"]
    end
    L & V & S --> H["<b>生产系统几乎总是混用：</b><br/>各自的前提成立时用哪类，《索引、混合检索与 rerank》讲怎么合"]

```


| | 词法 / 精确 | 向量 / 语义 | 结构化 |
|---|---|---|---|
| 做法 | grep、glob、BM25、全文索引（Elasticsearch / Lucene） | embedding 模型把文本变向量，ANN 索引找最近邻；混合检索 + rerank | SQL、业务 API、知识图谱、本体（[《结构化知识》](/structured-knowledge-sql-ontology-and-graphrag.html)） |
| 匹配的是 | 字面（词、标识符、正则） | 语义相近（同义、改述、跨语言） | schema 定义的关系与属性 |
| 适合 | 有精确标识符的语料（代码、日志、配置、带编号的制度）<br/>范围可枚举（一个仓库）<br/>agent 能多轮迭代（没找到换词再搜） | 非结构化文档<br/>用户问法与文档措辞不一致<br/>大规模语料（百万到千万文档） | 有 schema 的业务数据<br/>实体关系<br/>"agent 该对什么对象做什么动作"<br/>权限随对象走 |
| 不适合 | 词汇不匹配（"报销标准" vs "差旅费用规定"）<br/>语义相近表述不同<br/>千万级文档的单次查询 | 精确匹配（型号、编号、函数名）<br/>关系推理（谁调用谁）<br/>数据频繁变化（索引过期） | 自由文本 |
| 索引 | 无（grep）或倒排索引（BM25，构建便宜、增量容易） | 向量索引（构建要过一遍 embedding 模型，**内容变了要重算**） | 数据库 / 图本身 |
| 过期 | 无（grep 读当前文件）；倒排索引增量更新快 | **有**：文档变了 embedding 就旧了，要重算 | 无（查的是当前数据） |
| 透明度 | 高：为什么命中一眼可见 | 低：相似度分数不可解释 | 高：查询语句可读 |
| 代表 | Claude Code、Codex CLI、Cline 的代码搜索；ripgrep | Cursor / Windsurf 的代码索引<br/>企业知识库<br/>客服 FAQ | Palantir Ontology<br/>text-to-SQL<br/>LSP 的定义 / 引用 |

Table: 三类检索的对照

### 2. 本文的章节安排

| 章 | 内容 |
|---|---|
| [二、词法检索：前提满足时它更好](#二词法检索前提满足时它更好) | 词法检索的前提，以及为什么在这些前提下它更好；二十行 BM25 |
| [三、向量检索：解决词汇不匹配](#三向量检索解决词汇不匹配) | 它解决词法解决不了的什么、代价是什么 |
| [四、结构化检索：补上关系](#四结构化检索补上关系) | 词法与向量都不编码的关系，以及结构化检索的位置 |
| [五、coding agent 的分歧：三类检索在代码上的取舍](#五coding-agent-的分歧三类检索在代码上的取舍) | 两个阵营各换了什么，过期税由谁付 |
| [六、混用的原则](#六混用的原则) | 按语料的性质选主力、让 agent 选、不要照搬 |
| [七、本文小结](#七本文小结) | 全篇要点与落地顺序 |
| [八、自测](#八自测) | 5 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、词法检索：前提满足时它更好

### 1. 三个前提

词法检索在三个前提同时成立时是最优选择：

- **语料有精确标识符**。代码里的函数名、变量名、错误码；日志里的请求 id；配置里的键名；制度里的条款编号。用户（或 agent）问的就是这些标识符，字面匹配就是正确匹配，语义相似反而是噪声（问 `chargeCard` 不想要 `billCustomer`）。
- **范围可枚举**。一个仓库、一个目录、一批日志文件——grep 能在秒级扫完；千万级文档不行。
- **能多轮迭代**。agent 第一次搜没找到，看到结果里的线索，换个词再搜——这是人查代码的方式。单次问答（用户问一次就要答案）没有这个机会。

代码同时满足三个前提，所以 coding agent 天然倾向词法。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：词法检索的三个前提——语料有精确标识符、范围可枚举、能多轮迭代；代码三个都满足（函数名 · 一个仓库 · agent 换词再搜），企业文档三个都不满足（没有编号 · 千万级 · 用户只问一次）
flowchart TB
    Q["这份语料适合词法检索吗？"] --> P1{"① 有精确标识符？<br/>函数名 · 错误码 · 条款编号"}
    P1 -->|"否：「报销标准」vs「出差费用规定」"| V["→ 向量（第三章）"]
    P1 -->|"是"| P2{"② 范围可枚举？<br/>一个仓库 · 一批日志"}
    P2 -->|"否：千万级文档"| V
    P2 -->|"是"| P3{"③ 能多轮迭代？<br/>没找到换词再搜"}
    P3 -->|"否：用户只问一次就要答案"| V
    P3 -->|"是"| L["<b>词法：grep / BM25</b><br/>• 零过期<br/>• 不出机器<br/>• 透明<br/>• 无基础设施"]
    C["代码：函数名 ✓ 一个仓库 ✓ agent 迭代 ✓"] -.-> L
    D["企业 FAQ：无编号 ✗ 量大 ✗ 单次问答 ✗"] -.-> V
    classDef dec fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef alt fill:#fff7e0,stroke:#c98a00,color:#222
    class P1,P2,P3 dec
    class L,C ok
    class V,D alt
```

### 2. 它买到的东西

- **零过期**。grep 读的是磁盘上当前的文件；你刚改的一行立刻可搜。向量索引在你重命名一个符号的瞬间就旧了。
- **不出机器**。没有内容被发到 embedding 服务；对代码这类敏感资产是硬需求。Anthropic 把安全与隐私列为放弃向量库的理由之一。
- **透明**。搜索结果为什么命中一眼可见，调试 agent 的行为时能复现它看到了什么。
- **无基础设施**。没有索引要建、要同步、要运维。

### 3. 它付的代价

- **每次查询的延迟与 token**。agent 要多轮搜索、读文件，每一轮是一次模型调用加工具返回进上下文——《Prompt 与上下文工程》的[《上下文的解剖》](/anatomy-of-the-context-window.html)的增长问题、[《上下文预算与压缩》](/context-budgeting-offloading-and-compaction.html)的卸载与清理在这里最尖锐。
- **词汇不匹配**。问"处理支付失败的地方"，grep 不知道该搜 `payment`、`charge`、`billing` 还是 `transaction`；agent 会猜几次，通常能猜到，但这是多轮的代价。
- **大仓库的冷启动**。五万个文件的 monorepo 上，"找到所有实现了某接口的类"靠 grep 要很多轮；这是 Cursor 一类索引方案的强项。
### 4. 二十行 BM25：词法检索怎么打分

词法检索的打分只有两个因素：一个词在多少文档里出现过（越少越值钱），以及它在这篇文档里出现了几次（越多越高，但会饱和、并按文档长度折算）。三篇已经分好词的短文档：

```python title="二十行 BM25：三篇文档、两个查询"
import math

docs = {
    "D1": "退货 需要 在 签收 后 七 天 内 申请".split(),
    "D2": "型号 X-200 的 电池 续航 是 十二 小时".split(),
    "D3": "X-200 与 X-300 的 区别 在 屏幕 与 电池".split(),
}
N = len(docs)
avg_len = sum(len(words) for words in docs.values()) / N


def idf(term: str) -> float:
    n = sum(term in words for words in docs.values())          # 含这个词的文档数：越少越值钱
    return math.log((N - n + 0.5) / (n + 0.5) + 1)


def bm25(query: list[str], words: list[str], k1: float = 1.5, b: float = 0.75) -> float:
    total = 0.0
    for term in query:
        tf = words.count(term)                                  # 词频：出现越多分越高，但会饱和
        total += idf(term) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(words) / avg_len))
    return total


for query in (["X-200", "电池"], ["退货"]):
    scores = {name: round(bm25(query, words), 3) for name, words in docs.items()}
    print(query, scores)
```

```text title="运行输出（Python 3.12，只用标准库）"
['X-200', '电池'] {'D1': 0.0, 'D2': 0.974, 'D3': 0.924}
['退货'] {'D1': 0.964, 'D2': 0.0, 'D3': 0.0}
```

查型号 `X-200` 时 D2、D3 有分、D1 是 0；查「退货」时只有 D1 有分。它与 Elasticsearch 的 `_score` 是同一个公式（Lucene 的默认相似度就是 BM25）。向量检索能把「退款」与「退货」拉近，但对 `X-200` 这种必须一字不差的型号，词法检索更可靠——这是两路都要的原因。

## 三、向量检索：解决词汇不匹配

### 1. 它解决的问题

用户问"差旅报销上限是多少"，制度里写的是"出差费用标准"；用户问"怎么退货"，FAQ 写的是"逆向流程"；用户用中文问，文档是英文。词法检索在这些情形下召回为零，向量检索把语义相近的文本映射到相近的向量——这是它存在的理由。企业文档恰好不满足词法的三个前提：没有精确标识符、用户问法与文档措辞不一致、量大、且用户是一次问答不会迭代。

### 2. 它的代价

- **过期**：文档变了 embedding 要重算；embedding 模型换了**全量**重算（《模型作为组件》的[《选型》](/model-selection-beyond-leaderboards.html)的隐藏成本）。
- **精确匹配差**：型号 "X-200" 与 "X-2000" 在向量空间里很近；函数名、编号、日期这类精确信息向量抓不住——所以要配 BM25 做混合（[《索引、混合检索与 rerank》](/indexing-hybrid-search-and-reranking.html)）。
- **不透明**：相似度 0.83 不能解释为什么命中；调试靠看具体返回的块。
- **基础设施**：embedding 服务、向量库、增量更新、监控。
- **有效性依赖分块与解析**（[《文档解析与分块》](/document-parsing-and-chunking-for-retrieval.html)）：切坏了的块 embedding 再准也没用。

### 3. 它的正确位置

非结构化文档的语义定位——找到"最可能包含答案的几段"。然后要么直接生成，要么作为 agentic 检索的一个工具（[《从流水线到 agentic retrieval》](/from-rag-pipelines-to-agentic-retrieval.html)）。它不是检索的全部，是三类之一。

## 四、结构化检索：补上关系

### 1. embedding 是点，不是边

一个 embedding 是向量空间里的一个点，"近"的含义是"语义相似"。它**不编码关系**：函数 A 调用 B、类 C 实现接口 I、字段 f 在这里写在那里读、客户 X 有订单 Y。问"谁调用了 `chargeCard`"，向量索引返回**长得像 `chargeCard` 的东西**，不是它的调用者；问"改这个签名会影响什么"，没有边可以遍历。grep 稍好——能搜到字面出现 `chargeCard(` 的地方——但分不清定义、调用、注释、字符串。

### 2. 关系从哪来：LSP 与 schema

代码里的关系由 LSP（语言服务器）提供：定义、引用、实现——Claude Code 的工具列表里有 LSP，正是为了这一类查询。业务数据里的关系由 schema 提供：SQL 的 join、本体的对象—关系、图谱的边（[《结构化知识》](/structured-knowledge-sql-ontology-and-graphrag.html)）。**关系查询是结构化检索的专属领地**，词法与向量都做不了。一个成熟的 coding agent 三类齐备：grep 找字面、LSP 找关系、（可选）向量找词汇不匹配的语义。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：embedding 是点不是边——问「谁调用了 chargeCard」，向量索引返回向量空间里离它近的点（billCustomer、chargeCardV2、一段注释），grep 返回字面出现 chargeCard( 的行但分不清定义、调用、注释，只有 LSP 顺着「引用」这条边给出真正的调用者
flowchart LR
    Q["谁调用了 chargeCard？"] --> V["<b>向量索引</b><br/>返回「长得像」的点"]
    Q --> G["<b>grep chargeCard(</b><br/>返回字面出现的行"]
    Q --> L["<b>LSP：find references</b><br/>顺着「引用」边走"]
    V --> VO["<b>没有一个是调用者</b><br/>• billCustomer<br/>• chargeCardV2<br/>• 一段讲扣款的注释"]
    G --> GO["<b>混在一起，要自己分</b><br/>• 定义<br/>• 3 处调用<br/>• 2 处注释<br/>• 1 个字符串"]
    L --> LO["<b>3 个调用者，精确</b><br/>还能继续问：改签名影响谁"]
    classDef q fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    classDef mid fill:#fff7e0,stroke:#c98a00,color:#222
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    class Q q
    class V,VO bad
    class G,GO mid
    class L,LO ok
```

### 3. 对企业知识的含义

"这个客户去年的所有投诉涉及哪些产品"是关系查询，把工单文档切块 embedding 后问它，得到的是"提到这个客户与投诉的段落"，不是关系的答案。正确做法是先用结构化查询（客户 → 工单 → 产品）拿到对象集合，再对每个对象的非结构化内容做向量检索。本体与图谱怎样把这个模式做成系统，见[《结构化知识》](/structured-knowledge-sql-ontology-and-graphrag.html)。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：混合语料上的两段式检索——「这个客户去年的所有投诉涉及哪些产品」先用结构化查询顺着客户 → 工单 → 产品拿到对象集合，再对每个对象的非结构化内容（工单正文、附件）做向量 / 词法检索；直接对工单文档切块 embedding 只会得到「提到这个客户与投诉的段落」
flowchart TB
    Q["<b>这个客户去年的所有投诉</b><br/>涉及哪些产品？"] --> S["<b>① 结构化：SQL / 本体</b><br/>客户 → 工单（type = 投诉，year = 去年）→ 产品"]
    S --> O["对象集合：17 张工单 · 4 个产品"]
    O --> R["<b>② 在对象内做向量 / 词法检索</b><br/>每张工单的正文与附件里找「问题描述」"]
    R --> A["答案：4 个产品 + 每个的典型投诉（带工单号）"]
    X["<b>✗ 直接把工单文档切块 embedding 后问</b><br/>→ 「提到这个客户与投诉的段落」，不是关系的答案"] -.-> Q
    classDef q fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef st fill:#fff7e0,stroke:#c98a00,color:#222
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    class Q q
    class S,O,R st
    class A ok
    class X bad
```

## 五、coding agent 的分歧：三类检索在代码上的取舍

### 1. 两个阵营

| | 阵营一：索引（Cursor、Windsurf、Devin Desktop） | 阵营二：agentic 搜索（Claude Code、Codex CLI、Cline、Cody 5.3+） |
|---|---|---|
| 做法 | 把仓库切成语法块、embedding、存向量库，查询时语义搜索 | 模型拿 grep / glob / read / LSP 实时导航，像开发者一样 |
| 保持新鲜的机器 | Merkle 树跟踪文件哈希，只重算变了的块<br/>embedding 按块哈希缓存<br/>"内容证明"保证不搜到自己没有的代码 | 无——读的就是当前文件 |
| 什么离开机器 | 代码块发去 embedding；向量与元数据（行号范围、混淆后的路径）存在远端（Cursor 用 turbopuffer） | 无 |
| 强项 | 超大仓库的快速冷搜索；词汇不匹配的查询（"处理重试逻辑的地方"） | 精确标识符<br/>永远新鲜<br/>无索引基础设施<br/>透明 |
| 弱项 | 过期税<br/>跨文件类型关系与间接依赖的召回下降<br/>用户反映"不指定文件时 agent 很浅" | 每次查询多轮、多 token；大仓库冷启动慢 |
| 公开表态 | Cursor 文档详述索引机制 | Anthropic：从 RAG + 本地向量库起步后放弃，agentic 搜索"通常效果更好"<br/>Cline 2025-05 声明不做 RAG<br/>Sourcegraph Cody 5.3 移除 embedding 改用自家搜索 |

Table: 代码检索的两个阵营

Anthropic 在 2025 年 9 月的 Agent SDK 文章里给了一句可以直接引用的判断："语义搜索通常比 agentic 搜索快，但更不准确、更难维护、更不透明。"以及建议："从 agentic 搜索开始，只在需要更快的结果或更多变化时再加语义搜索。"

### 2. 分歧的真正轴：过期税

两个阵营都能做到高准确率——这不是准确率之争。真正的轴是**新鲜度的成本由谁付**，也就是[第三章「它的代价」](#2-它的代价)里的过期由谁承担：

- 索引方案把成本付在**写路径**：每次文件变化触发重算，为此要 Merkle 树、块哈希缓存、增量同步、远端存储、一致性保证——Cursor 公开的机制说明这有多重。换来读路径的快：一次查询、毫秒级、覆盖全仓库。
- agentic 方案把成本付在**读路径**：每次查询多轮、多 token、秒级。换来写路径为零：没有任何东西要同步。

哪个便宜取决于**读写比**：一个代码库每天改几百次、agent 每天查几千次，索引方案的写成本被读次数摊薄；一个 agent 在一个任务里连续读写同一批文件几十次，索引每次都在过期与重算之间，agentic 更划算。这也是为什么两个阵营都在**混合**：Cursor 有自己的即时 grep 引擎加语义搜索，Claude Code 有 LSP（结构化）加 grep。

> [!NOTE] 后端经验参照：代码向量索引之于物化视图
> 向量索引是从源文件派生出来的一份副本，和物化视图一样：读得快，代价是源一变就要刷新，Merkle 树找出变了的块，相当于只刷新受影响的行；agentic grep 则是每次直接查源表。建不建索引看读写比，和决定建不建物化视图是同一笔账。对不上的是：物化视图刷新后与源表一致，embedding 是有损的相似度表示，刷新了也只能回答"像不像"，回答不了"是不是同一个"。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：过期税由谁付——索引阵营付在写路径：每次文件变化触发 Merkle 树比对、重算变了的块、同步远端，换来读路径一次查询毫秒级；agentic 阵营付在读路径：每次查询多轮 grep / read、多 token、秒级，换来写路径为零；哪个便宜看读写比
flowchart TB
    subgraph IDX["索引阵营：Cursor · Windsurf"]
        direction LR
        W1["文件变化"] --> W2["Merkle 树找出变了的块"] --> W3["重算 embedding · 同步远端向量库"] --> W4["读：一次查询，毫秒级，覆盖全仓库"]
    end
    subgraph AGT["agentic 阵营：Claude Code · Codex · Cline"]
        direction LR
        R1["文件变化：什么都不用做"] --> R2["<b>读</b><br/>• grep → 看线索 → 换词 grep → read<br/>• 多轮、多 token、秒级"]
    end
    IDX ~~~ AGT
    IDX -.- N1["<b>写路径贵、读路径便宜</b><br/>适合：每天改几百次、查几千次"]
    AGT -.- N2["<b>写路径零、读路径贵</b><br/>适合：一个任务里连续读写同一批文件几十次"]
    classDef w fill:#fdecea,stroke:#c0392b,color:#222
    classDef r fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef n fill:#eef6ff,stroke:#5b8fd6,color:#222
    class W1,W2,W3 w
    class W4,R1 r
    class R2 w
    class N1,N2 n
```

### 3. 索引不等于省 token：一份 5.5 倍的对比

一份公开的对比称 Claude Code 在同等自主任务上比 Cursor 少用约 5.5 倍 token——这与"agentic 搜索每次查询更多 token"看似矛盾，其实不矛盾：索引方案的检索结果（一批语义相近的块）作为上下文进入每一轮请求，占的是《Prompt 与上下文工程》的[《上下文的解剖》](/anatomy-of-the-context-window.html)里 ⑤ 检索结果那一层，且相关性不精确时噪声多；agentic 搜索读的是精确定位到的文件。谁更省 token 取决于检索的精确度，不取决于检索的形式。这个数字来自第三方对比，不同任务上会不同，但它提醒：**索引不等于省 token**。

## 六、混用的原则

### 1. 按语料的性质选主力

| 语料 | 主力 | 辅助 |
|---|---|---|
| 代码库 | 词法（grep）+ 结构化（LSP） | 向量（超大仓库的词汇不匹配查询；索引的过期税要付得起） |
| 日志 / 配置 / 带编号的制度 | 词法（BM25 / 全文索引） | 向量（用户用自然语言描述现象时） |
| 企业文档 / FAQ / 合同 | 向量 + BM25 混合 + rerank | 结构化（按部门、时间、权限的元数据过滤） |
| 业务数据库 | 结构化（SQL / API / 本体） | 向量（找到该查哪个对象、哪张表） |
| 混合语料（文档里引用工单号、工单里附文档） | 结构化定位对象 → 向量 / 词法在对象内检索 | — |

Table: 按语料性质选检索主力

### 2. 让 agent 选

agentic retrieval（[《从流水线到 agentic retrieval》](/from-rag-pipelines-to-agentic-retrieval.html)）的一个好处是三类检索可以都做成工具，让模型按问题选：精确标识符用 grep，自然语言描述用向量，关系用 SQL / LSP。工具描述（《模型作为组件》的[《API 契约》](/llm-api-contract-messages-tools-structured-output-and-streaming.html)）要写清各自适合什么，否则模型会用向量搜函数名。

### 3. 不要照搬

coding agent 的经验（只用 grep）不能照搬到企业文档——三个前提都不满足；企业知识库的经验（向量为主）也不能照搬到代码——过期税与精确匹配的需求让它成为次选。每次都回到[第二章](#1-三个前提)的三个前提。

## 七、本文小结

- 检索有三类：词法 / 精确、向量 / 语义、结构化；三类并列，分工由适用条件决定，不是新旧。
- 词法的三个前提：精确标识符、可枚举范围、能多轮迭代；满足时它买到零过期、不出机器、透明、无基础设施，付的是每次查询的多轮与 token。
- 向量解决词汇不匹配与大规模语料，代价是过期、精确匹配差、不透明、基础设施、依赖分块；它的位置是非结构化文档的语义定位。
- 词法与向量都不编码关系——embedding 是点不是边；关系查询是结构化（LSP、SQL、本体、图谱）的专属领地。
- coding agent 的分歧：Claude Code / Codex / Cline / Cody 5.3 走 agentic grep，Cursor / Windsurf 索引（Merkle 树、块哈希缓存、远端向量库）；真正的轴是过期税由写路径还是读路径付，取决于读写比；两个阵营都在混合；索引不等于省 token。
- 混用按语料选主力、让 agent 选工具、不照搬。

**落地顺序**：

1. 对每个语料回答三个前提（精确标识符？可枚举？能迭代？）：三个都满足先用词法，一个不满足考虑向量，有 schema 走结构化（[第二章](#二词法检索前提满足时它更好)）。
2. 找出场景里「谁—什么—关系」类的问题，单列出来走结构化，不指望向量库（[第四章](#四结构化检索补上关系)）。
3. coding 场景从 agentic grep 开始，只在超大仓库或明确的词汇不匹配问题上加索引，并算清过期税（[第五章](#五coding-agent-的分歧三类检索在代码上的取舍)）。
4. 企业文档默认向量 + BM25 + rerank 混合，不要只上向量（[「按语料的性质选主力」一节](#1-按语料的性质选主力)）。
5. 把三类做成工具给 agent，工具描述里写明各自适合什么（[「让 agent 选」一节](#2-让-agent-选)）。

## 八、自测

1. 一个团队为 20 万行的单体代码库建了向量索引，agent 问"`processRefund` 在哪里被调用"，返回了六个包含类似函数名的块，没有一个是调用点。用本文解释原因，并给出正确的工具组合。

   <details markdown="1">
   <summary>答案</summary>
   embedding 编码的是语义相似不是关系，"调用"是一条边，向量空间里没有；返回的是"长得像 `processRefund` 的东西"。正确组合：grep 搜字面 `processRefund(` 找到出现位置（词法），LSP 的 find-references 给出精确的调用点（结构化）；向量索引在这个问题上是错误的工具。详见[第四章](#四结构化检索补上关系)。
   </details>

2. Cursor 为什么需要 Merkle 树与按块哈希的 embedding 缓存？Claude Code 为什么不需要？

   <details markdown="1">
   <summary>答案</summary>
   Cursor 维护向量索引，代码一变 embedding 就旧，要知道哪些文件变了（Merkle 树比较哈希）、只重算变了的块（块哈希缓存）——这是索引方案在写路径付的过期税。Claude Code 用 grep 读当前文件，没有索引就没有过期，写路径成本为零，代价付在读路径（每次查询多轮）。详见[第五章](#五coding-agent-的分歧三类检索在代码上的取舍)。
   </details>

3. 一个客服知识库团队看了 Claude Code 的做法，决定去掉向量库、让 agent 用全文搜索多轮查制度文档。预期会遇到什么问题？

   <details markdown="1">
   <summary>答案</summary>
   三个前提都不满足：

   1. 制度文档没有精确标识符（用户问"差旅报销上限"文档写"出差费用标准"，全文搜索召回为零）；
   2. 语料大且用户是单次问答不迭代（客服场景要求一次给答案，多轮搜索的延迟不可接受）；
   3. agent 猜词的多轮会让成本与延迟上升。

   企业文档应走向量 + BM25 混合 + rerank。详见[第二章](#二词法检索前提满足时它更好)、[第三章](#三向量检索解决词汇不匹配)、[第六章](#六混用的原则)。
   </details>

4. 用"读写比"解释什么情况下代码索引方案比 agentic grep 更划算，什么情况下相反。

   <details markdown="1">
   <summary>答案</summary>
   索引把成本付在写路径（每次改动重算），读路径快；agentic 把成本付在读路径（每次查询多轮），写路径为零。代码改动少、查询多（大团队的共享 monorepo、大量只读的搜索）时索引的写成本被读次数摊薄，更划算；一个 agent 在一个任务里对同一批文件高频读写（每改一次索引就过期）时 agentic 更划算。两个阵营都在混合就是因为读写比因场景而异。详见[第五章](#五coding-agent-的分歧三类检索在代码上的取舍)。
   </details>

5. "客户 X 去年所有投诉涉及的产品"这个问题该怎么检索？为什么直接对工单文档做向量检索不对？

   <details markdown="1">
   <summary>答案</summary>
   这是关系查询：客户 → 工单（去年、投诉类）→ 产品，要走结构化（SQL / 本体）先拿到对象集合；如果之后要看每个工单的具体内容，再在这些对象的文本上做向量或词法检索。直接向量检索返回的是"提到客户 X 与投诉的段落"，不保证覆盖全部工单、也不能沿关系聚合到产品——embedding 是点不是边。详见[第四章](#四结构化检索补上关系)、[第六章](#六混用的原则)。
   </details>

[^q0]: 词法 / 精确（grep、BM25、全文索引）：适合有精确标识符、范围可枚举、能多轮迭代的语料（代码、日志、配置、带编号的制度），零过期、不出机器、透明、无基础设施；不适合词汇不匹配、语义相近表述不同、千万级文档的单次查询。向量 / 语义（embedding + ANN，配混合与 rerank）：适合非结构化文档、用户问法与文档措辞不一致、大规模语料；不适合精确匹配（型号、函数名）、关系推理、频繁变化的数据（索引过期、换 embedding 模型要全量重算）、不透明。结构化（SQL、API、图谱、本体、LSP）：适合有 schema 的数据、实体关系、"对什么对象做什么动作"、权限随对象走；不适合自由文本。词法与向量都不编码的东西只有结构化能答：关系。详见[第二章](#二词法检索前提满足时它更好)、[第三章](#三向量检索解决词汇不匹配)、[第四章](#四结构化检索补上关系)。

[^q1]: Claude Code 团队从 RAG + 本地向量库起步后放弃，因为对代码这类满足词法三前提的语料，agent 拿 grep 多轮搜"通常效果更好"，且避开索引的安全、隐私、过期、可靠性问题；Anthropic 的判断是"语义搜索通常更快但更不准确、更难维护、更不透明"，建议从 agentic 搜索开始；Cline、Cody 5.3 同向。Cursor 继续索引并为新鲜度建了 Merkle 树同步、块哈希缓存、远端向量库（turbopuffer）、内容证明。真正的轴是过期税由谁付：索引付在写路径（每次改动重算）换读路径快，agentic 付在读路径（多轮、多 token）换写路径为零；哪个划算取决于读写比，所以两个阵营都在混合（Cursor 加即时 grep，Claude Code 加 LSP）。索引不等于省 token——检索结果作为上下文进入每轮，相关性不精确时噪声更多。详见[第五章](#五coding-agent-的分歧三类检索在代码上的取舍)。

[^q2]: 因为企业文档不满足词法的三个前提：

    1. 没有精确标识符（用户问"差旅报销上限"，文档写"出差费用标准"，字面匹配召回为零——词汇不匹配正是向量检索存在的理由）；
    2. 语料大、范围不可枚举；
    3. 用户是单次问答不会像 agent 那样多轮换词迭代，且客服场景要求一次给答案，多轮搜索的延迟与 token 不可接受。

    反过来，企业知识库的"向量为主"经验也不能照搬到代码——过期税与精确匹配需求让它成为次选。每次都回到三个前提判断，企业文档默认向量 + BM25 混合 + rerank，关系查询单走结构化。详见[第二章](#二词法检索前提满足时它更好)、[第三章](#三向量检索解决词汇不匹配)、[第六章](#六混用的原则)。
