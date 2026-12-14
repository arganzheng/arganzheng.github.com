---
layout: slides
title: "面试手撕代码：从 LeetCode 中等题到 Transformer 组件"
subtitle: "系列精华 · 十九篇的骨架、边界与追问，按 ↓ 看每个模式的一句话"
permalink: /slides/coding-interview.html
series: coding-interview
date: 2025-12-20 23:30:00 +0800
author: arganzheng
description: "《面试手撕代码》系列的分享用幻灯片：十三种算法模式各一个骨架、两三处必错边界；AI 岗手撕的六篇——attention、Transformer block 与反向、tokenizer 与解码、损失与训练算法、经典 ML 与指标、Infra 并发与系统——从零实现并与 torch 对拍。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> 中等难度的面试题背后只有**十来种模式**，每种模式有一个**可以背下来的骨架**、**两三处必错的边界**、一组**典型的追问**；AI 岗的手撕题不考识别，考对组件的理解**是否精确到能写出来、并且知道怎么验证**。

| | 算法篇 01–13 | AI 手撕篇 14–19 |
|---|---|---|
| 主线 | 识别信号 → 模板 → 主讲题推演 → 变式与追问 → 两种语言的坑 | 面试怎么出题 → 形状推演 → 从零实现 → 与 torch 对拍 → 数值与形状陷阱 → 追问 |
| 共用方法 | 先说清骨架与不变量，再写代码，写完用最小的边界输入走查 | |

<aside class="notes" markdown="1">
总纲：/coding-interview.html。本系列不在任何路线图上。
</aside>

---

## 识别信号 → 模式

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：题面信号到解题模式的判断
flowchart TB
    Q{"题面里出现什么？"}
    Q -- "子数组 / 配对" --> A["滑动窗口（02）· 前缀和（01）<br/>单调栈（03）"]
    Q -- "链式 / 树 / 图" --> B["链表（04）· 树（05）<br/>图遍历 / 拓扑（06）"]
    Q -- "最值 / 方案数" --> C["二分（07）· 堆（08）<br/>回溯（09）· DP（11、12）"]
    Q -- "多操作结构" --> D["两结构互索引（13）"]
```

---

## 01–03 · 数组、双指针、单调栈

| 篇 | 一句话骨架 | 必错边界 |
|---|---|---|
| 01 哈希与前缀和 | 「把见过的记下来」：$$\text{sum}(i, j] = \text{pre}[j] - \text{pre}[i]$$ | `count[0] = 1`；原地哈希值 v 放下标 v − 1 |
| 02 双指针与滑动窗口 | 单调性：右扩不会让违规变合法、左收不会让合法变违规 | **含负数的「和 = k」不满足**——用前缀和 |
| 03 单调栈与单调队列 | 弹出时结算：被弹出者的右侧第一个更大 = 当前元素、左侧 = 新栈顶 | 两端哨兵 0；窗口最值用单调队列 \(O(n)\) 不用堆 \(O(n\log k)\) |

<aside class="notes" markdown="1">
识别信号图细节：全正数子数组 → 滑动窗口（02）；含负数 → 前缀和 + 哈希（01）；下一个更大 → 单调栈（03）；链表用哑节点与快慢指针（04）；树看返回什么 vs 更新什么（05）；图 BFS / DFS / 拓扑 / 并查集 / Dijkstra（06）；单调谓词 → 二分（07）、第 K → 堆（08）、枚举 → 回溯（09）、末步可分解 → DP（11、12）。
原文 /coding-interview-arrays-hashing-prefix-sum.html、/coding-interview-two-pointers-and-sliding-window.html、/coding-interview-stack-monotonic-stack-and-queue.html。
</aside>

<!-- v -->


### 要点

- LC 76 用 `missing` 计数使每步 \(O(1)\)；接雨水水位 = \(\min(\text{leftMax},\text{rightMax})\)

<!-- v -->

### LC 41：值 v 换回下标 v − 1，i 不动连换

![[3, 4, -1, 1] 原地交换三次后变成 [1, -1, 3, 4]，扫描到下标 1 返回 2](/img/in-post/coding-interview-arrays-hashing-prefix-sum-first-missing-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-arrays-hashing-prefix-sum.html 三.3 LC 41，原文里这张图可以逐步播放。[3, 4, -1, 1] 共交换 3 次，i = 1 时 i 不动、连换两次，最后是 [1, -1, 3, 4]；扫描时下标 1 的值 −1 ≠ 2，答案 2。
</aside>

<!-- v -->

### LC 76：need 可以为负，missing 归零才收左端

![ADOBECODEBANC 找 ABC：need 计数、missing、窗口收缩与主动破坏，只在 right = 5 和 right = 12 记录](/img/in-post/coding-interview-two-pointers-and-sliding-window-min-window-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-two-pointers-and-sliding-window.html 三.2 LC 76，原文里这张图可以逐步播放。s = ADOBECODEBANC、t = ABC。只在 right = 5（ADOBEC，长 6）和 right = 12（BANC，长 4）记录；right = 10 收完左边是 CODEBA，同样长 6，比较是严格 <，不记录。
</aside>

<!-- v -->

### LC 84：弹出时结算，宽 = i − 新栈顶 − 1

![hs = [0, 2, 1, 5, 6, 2, 3, 0] 的单调栈压入弹出，每次弹出算一块面积，最大 10](/img/in-post/coding-interview-stack-monotonic-stack-and-queue-largest-rect-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-stack-monotonic-stack-and-queue.html 三.5 LC 84，原文里这张图可以逐步播放。hs = [0, 2, 1, 5, 6, 2, 3, 0]（两端哨兵）。6 次弹出的面积依次是 2、6、10、3、8、6；最大 10 是 i = 5 时弹出下标 3（高 5，宽 5 − 2 − 1 = 2）。
</aside>

---

## 04–06 · 链表、二叉树、图

| 篇 | 一句话骨架 | 必错边界 |
|---|---|---|
| 04 链表 | 哑节点统一头特判；三指针反转先存 `nxt`；快慢指针找中点 / 判环 | Floyd $$a = (k-1)c + (c-b)$$；归并切分 `fast = head.next` |
| 05 二叉树 | **返回给父节点的是能继续向上延伸的链，答案在拐点处用全局变量更新** | 层序先记 `len(q)`；BST 验证带上下界 `(lo, hi)` 不是比父子 |
| 06 图 | 五个算法：BFS、DFS、Kahn、并查集、Dijkstra；**BFS 入队时标记** | Kahn 出队数 < n 即有环；Dijkstra 堆 + 懒删除 \(O(E\log E)\) |

<aside class="notes" markdown="1">
原文 /coding-interview-linked-list.html、/coding-interview-binary-tree.html、/coding-interview-graph-bfs-dfs-topological-union-find.html。
</aside>

<!-- v -->


### 要点

- 并查集路径压缩 + 按大小合并 \(O(\alpha(n))\)；双向 BFS $$O(b^{d/2})$$

<!-- v -->

### LC 25：组内三指针反转，prev 初值是 group_next

![1→2→3→4→5、k = 2：每改一根 next 画一行，最后是 dummy→2→1→4→3→5](/img/in-post/coding-interview-linked-list-reverse-k-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-linked-list.html 三.3 LC 25，原文里这张图可以逐步播放。k = 2 共改 6 根 next（1→3、2→1、dummy→2、3→5、4→3、1→4）；第三组只剩 5，不足 k 个，原样返回 2→1→4→3→5。
</aside>

<!-- v -->

### Kahn：出队一个点，后继入度减一

![边 [1,0] [2,0] [3,1] [3,2] 的 Kahn 拓扑排序：indeg、队列与 order 逐行变化](/img/in-post/coding-interview-graph-bfs-dfs-topological-union-find-kahn-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-graph-bfs-dfs-topological-union-find.html 三.3 LC 207 / 210，原文里这张图可以逐步播放。indeg = [0, 1, 1, 2]；3 的入度 2 → 1 → 0；order = [0, 1, 2, 3]，长度 4 = n，无环。
</aside>

<!-- v -->

### Dijkstra 懒删除：过期条目弹出时 continue

![4 个点的 LC 743：堆里的 (4, 2)、(6, 4) 两个过期条目各被跳过一次，答案 4](/img/in-post/coding-interview-graph-bfs-dfs-topological-union-find-dijkstra-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-graph-bfs-dfs-topological-union-find.html 三.6 LC 743，原文里这张图可以逐步播放。边 1→2(4)、1→3(1)、3→2(2)、2→4(1)、3→4(5)，从 1 出发。dist[2] 4 → 3，dist[4] 6 → 4；(4, 2)、(6, 4) 两个过期条目各多弹一次；dist = {1: 0, 2: 3, 3: 1, 4: 4}，答案 4。
</aside>

---

## 07–09 · 二分、堆与贪心、回溯

| 篇 | 一句话骨架 | 必错边界 |
|---|---|---|
| 07 二分 | **只有一个模板**：在「假假假真真真」的单调谓词上找第一个真；`[lo, hi)`、真收 `hi = mid`、假收 `lo = mid + 1` | 「有序数组找值」只是谓词 `a[i] >= t` 的特例；答案二分 \(O(n\log V)\) |
| 08 堆、Top-K、区间、贪心 | **第 K 大用大小为 K 的最小堆**；区间按起点排一趟扫、选最多不重叠按终点；贪心靠交换论证 | 双堆先进 `small` 再倒；会议室 = 起点排序 + 结束时间最小堆 |
| 09 回溯 | 做选择 → 递归 → 撤销；排列用 `used[]`、组合用 `start` | `out.append(path[:])` 必须拷贝；**剪枝不改量级**：排列仍 \(O(n\cdot n!)\) |

<aside class="notes" markdown="1">
原文 /coding-interview-binary-search.html、/coding-interview-heap-topk-intervals-greedy.html、/coding-interview-backtracking.html。
</aside>

<!-- v -->


### 要点

- 子集 $$O(n \cdot 2^n)$$、括号 $$O(4^n/\sqrt n)$$、单词搜索 $$O(mn \cdot 3^L)$$

<!-- v -->

### LC 215：三路分区，lt / i / gt 三个指针

![[3, 2, 1, 5, 6, 4]、k = 2 的三路分区快速选择：pivot 4 后右段 [6, 5]，pivot 5 返回 5](/img/in-post/coding-interview-heap-topk-intervals-greedy-quickselect-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-heap-topk-intervals-greedy.html 三.1 LC 215，原文里这张图可以逐步播放。pivot 本来随机，图里固定为 4、5。pivot 4 → [3, 2, 1, 4, 6, 5]，lt = gt = 3，target 在右段 [6, 5]；pivot 5 → lt = gt = 4，返回 5；两轮共比较 8 次。
</aside>

<!-- v -->

### LC 295：先进 small，再倒进 large，多了倒回

![依次 add 1、2、3、4 时 small、large 两个堆的每次操作，中位数 1、1.5、2、2.5](/img/in-post/coding-interview-heap-topk-intervals-greedy-median-heaps-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-heap-topk-intervals-greedy.html 三.3 LC 295，原文里这张图可以逐步播放。每次 add 最多 3 次堆操作；中位数 1 → 1.5 → 2 → 2.5；最终 small = [2, 1]、large = [3, 4]（heapq 数组顺序）。
</aside>

<!-- v -->

### LC 47：同层相同值，前一个没用就剪

![[1, 1, 2] 的决策树：path 与 used[] 逐层变化，两个分支因 not used[i-1] 被剪，得 3 个排列](/img/in-post/coding-interview-backtracking-permute-unique-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-backtracking.html 三.1 LC 46 / 47，原文里这张图可以逐步播放。剪掉 2 个分支（第一层的下标 1、[2] 下面的下标 1，都是 nums[1] == nums[0] 且 used[0] 为 False）；得 3 个排列。不去重时 3! = 6 个叶子，每个排列出现两次。
</aside>

---

## 10–13 · 字符串、DP、设计题

| 篇 | 一句话骨架 | 必错边界 |
|---|---|---|
| 10 字符串 | 中心扩展（2n − 1 个中心）、KMP `lps`、状态机解析、竖式 `res[i + j + 1]`、`a + b` vs `b + a` | atoi 溢出在乘 10 之前判 |
| 11 DP（一） | 五步法：定义状态（「前 i 个」还是「以 i 结尾」）→ 枚举最后一步 → 初始 → 顺序 → 答案 | LIS `tails` 只有长度是对的、不是子序列；`INF = amount + 1` |
| 12 DP（二） | **倒序 = 一次、正序 = 无限**；区间枚举最后被处理的元素；状态机画图再写 | 组合数外层物品、排列数外层容量（LC 377）；`hold` 初值 −∞ |
| 13 设计题 | 单一结构做不到的复杂度用**两个结构互相索引**：哈希 → 双向链表（LRU）、频次桶 + `min_freq`（LFU）、数组 + 值到下标（\(O(1)\) 随机集） | LFU `min_freq` 最多 +1 或重置为 1；树状数组 `lowbit` |

<aside class="notes" markdown="1">
原文 /coding-interview-strings.html、/coding-interview-dynamic-programming-linear-and-grid.html、/coding-interview-dynamic-programming-knapsack-interval-state-machine.html、/coding-interview-design-problems-lru-lfu-trie.html。
</aside>

<!-- v -->

### KMP build_lps：失配时 k 退到 lps[k − 1]

![aabaaab 逐次比较填出 lps = [0, 1, 0, 1, 2, 2, 3]，i = 2、i = 5 两次回退](/img/in-post/coding-interview-strings-lps-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-strings.html 三.2 LC 28，原文里这张图可以逐步播放。aabaaab 共比较 8 次；i = 2 时 k 1 → lps[0] = 0，i = 5 时 k 2 → lps[1] = 1；lps = [0, 1, 0, 1, 2, 2, 3]。
</aside>

<!-- v -->

### LC 72：每格来自上、左、左上

![horse → ros 的编辑距离表逐格填写，字符相等时只取左上，答案 3](/img/in-post/coding-interview-dynamic-programming-linear-and-grid-edit-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-dynamic-programming-linear-and-grid.html 三.5 LC 72，原文里这张图可以逐步播放。horse → ros，6 × 4 表按行填；o、r、s 三格字符相等，直接取左上；最后一格 1 + min(2, 4, 3) = 3（删 e）。
</aside>

<!-- v -->

### LC 416：倒序读上一轮，正序会重复用

![[1, 5, 11, 5]、target 11 的一维 0/1 背包逐物品填表，以及第一个 5 改正序时被用两次的对照](/img/in-post/coding-interview-dynamic-programming-knapsack-interval-state-machine-partition-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-dynamic-programming-knapsack-interval-state-machine.html 三.1 LC 416，原文里这张图可以逐步播放。倒序时可达容量依次是 {0} → {0, 1} → {0, 1, 5, 6} → {0, 1, 5, 6, 11} → {0, 1, 5, 6, 10, 11}，返回 True；第一个 5 改成正序会由本轮的 f[5]、f[6] 多置真 f[10]、f[11]（5 用了两次）。
</aside>

<!-- v -->

### LC 312：区间表按长度填，枚举最后戳的 k

![a = [1, 3, 1, 5, 8, 1] 的区间表按长度逐层填写，f[0][5] 取 k = 4 得 167](/img/in-post/coding-interview-dynamic-programming-knapsack-interval-state-machine-balloons-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-dynamic-programming-knapsack-interval-state-machine.html 三.3 LC 312，原文里这张图可以逐步播放。长度 2 → 3、15、40、40；长度 3 → 30、135、48；长度 4 → 159、159；f[0][5] 的候选 k = 1..4 依次为 162 / 52 / 75 / 167，取 167（最后戳 8）。
</aside>

<!-- v -->

### LRU：哈希表指向链表节点，淘汰摘 tail.prev

![容量 2 的 LC 146 官方用例：每个操作后 map 与双向链表的状态和改写的指针](/img/in-post/coding-interview-design-problems-lru-lfu-trie-lru-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-design-problems-lru-lfu-trie.html 二.1 LC 146，原文里这张图可以逐步播放。容量 2：put(3, 3) 淘汰 tail.prev = n2 并删 map[2]，put(4, 4) 淘汰 n1；get(1) = 1，get(2) = −1；终态 head⇄n4⇄n3⇄tail。
</aside>

<!-- v -->

### LFU：频次桶与 min_freq

![容量 2 的六个操作下 kv、kf、buckets 与 min_freq 的变化](/img/in-post/coding-interview-design-problems-lru-lfu-trie-lfu-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-design-problems-lru-lfu-trie.html 二.2 LC 460，原文里这张图可以逐步播放。容量 2：put(3) 淘汰 2；get(3) 让桶 1 变空，min_freq 1 → 2；put(4) 淘汰同频里更久未用的 1；终态 buckets = {1: [4], 2: [3]}，min_freq = 1。
</aside>

---

## 14 · 手撕 attention 家族

**mask 用 −∞ 或 `finfo.min`；KV 只缓存 K、V**

```python
q = self.wq(x).view(B, T, H, d).transpose(1, 2)          # [B, H, T, d]
att = (q @ k.transpose(-2, -1)) / math.sqrt(d)            # [B, H, T, T]
att = att.masked_fill(mask == 0, float('-inf')).softmax(-1)
y = (att @ v).transpose(1, 2).contiguous().view(B, T, D)  # 拼回去要 contiguous
```

| 账 | 数 |
|---|---|
| 参数 | $$4D^2$$；FLOPs $$8TD^2 + 4T^2D$$ |
| 每 token KV | $$2LH_{kv}d \cdot$$ bytes：Llama-3-8B 128 KB；GQA 缩 $$H/H_{kv}$$ 倍 |

<aside class="notes" markdown="1">
原文 /coding-interview-attention-from-scratch.html。
结论原文：四次形状变换 + softmax 减最大值；**mask 用 −∞ 或 `finfo.min`**；KV 只缓存 K、V。
</aside>

---

## 15 · 手撕 Transformer block 与反向传播

**一层参数 \(12D^2\)；CE 的梯度就是 \(p-y\)**

| 量 | 数 / 公式 |
|---|---|
| GPT-2 small | 124,439,808 |
| LayerNorm 反向 | $$\frac{1}{\sigma}\big(d\hat x - \overline{d\hat x} - \hat x\,\overline{d\hat x \odot \hat x}\big)$$ |
| softmax + CE 反向 | $$p - y$$ |
| 残差 | 梯度直接相加——所以深了能训 |

<aside class="notes" markdown="1">
原文 /coding-interview-transformer-block-and-backprop.html。
结论原文：一层参数约 \(12D^2\)、训练 \(6N\)；**CE 的梯度就是 \(p-y\)**；micrograd 累加要 `+=`。
</aside>

<!-- v -->

### micrograd：按拓扑逆序调 _backward，梯度 +=

![f = relu(ab + a²) / b 在 a = 2、b = 3 时的拓扑序与逐节点反向，a、b 的两路梯度相加](/img/in-post/coding-interview-transformer-block-and-backprop-micrograd-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-transformer-block-and-backprop.html 四.6 micrograd，原文里这张图可以逐步播放。a = 2、b = 3，f = 10/3；topo 共 8 个节点（除法按 relu · b**−1 画）；a.grad = 4/3 + 1 = 7/3，b.grad = −10/9 + 2/3 = −4/9，两路梯度相加。
</aside>

---

## 16 · 手撕 tokenizer 与解码

**BPE 按 merge 顺序不贪心；采样是 penalty → T → top-k/p → min-p**

| 边界 | |
|---|---|
| top-p | 保留首个越界项 |
| 蓄水池采样 | 第 i 个以 k / i 替换 |
| 投机接受率 | $$1 - \text{TV}(p, q)$$ |

<aside class="notes" markdown="1">
原文 /coding-interview-tokenizer-and-decoding.html。
结论原文：BPE 按 merge 顺序不贪心；采样流水线 penalty → T → top-k → top-p → min-p。
</aside>

---

## 17 · 手撕损失函数与训练算法

**GAE 从末尾递推；AdamW 衰减解耦，L2 会被 \(\sqrt{\hat v}\) 归一化**

```python
# AdamW：衰减不进 m、v
m = b1*m + (1-b1)*g;  v = b2*v + (1-b2)*g*g
p -= lr * (m/(1-b1**t)) / ((v/(1-b2**t)).sqrt() + eps)
p -= lr * wd * p                      # 解耦：直接加在更新里
```

<aside class="notes" markdown="1">
原文 /coding-interview-losses-and-training-algorithms.html。
</aside>

<!-- v -->


### 要点

- Adam 第一步移动约 η · sign(g)；每参数 16 字节训练状态；LoRA 参数 $$r(\text{in} + \text{out})$$

<!-- v -->

### GAE：从末尾往前，last = δ + γλ · last

![r = [0, 0, 1]、V = [0.5, 0.5, 0.5, 0]、γ = 1、λ = 0.5 时从后往前递推 A，再加 V 得 returns](/img/in-post/coding-interview-losses-and-training-algorithms-gae-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-losses-and-training-algorithms.html 四.2 GAE，原文里这张图可以逐步播放。δ = [0, 0, 0.5]；λ = 0.5 时 A = [0.125, 0.25, 0.5]，returns = A + V = [0.625, 0.75, 1]。
</aside>

---

## 18 · 手撕经典 ML 与评测指标

**模型 = 目标 + 优化——k-means 单调不增所以收敛**

| 量 | 公式 |
|---|---|
| NDCG 折扣 | $$1/\log_2(i + 1)$$ |
| 卷积输出 | $$H_{out} = \lfloor (H + 2p - k)/s \rfloor + 1$$ |
| im2col | 大 $$k_h k_w$$ 倍 |

<aside class="notes" markdown="1">
原文 /coding-interview-classical-ml-and-metrics.html。
</aside>

<!-- v -->

### k-means：E 步分配、M 步取均值，三轮收敛

![6 个点、k = 2 的 k-means 三轮：按 d² 分配，簇内点合成新中心，第 3 轮不变后 break](/img/in-post/coding-interview-classical-ml-and-metrics-kmeans-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-classical-ml-and-metrics.html 二.1 k-means，原文里这张图可以逐步播放。6 个点、k = 2，略去 k-means++，直接给定初始中心 (0, 0)、(1, 0)；第 2 轮 (1, 0) 换簇（d² 1.25 对 26.56）；3 轮收敛到 (1/3, 1/3)、(16/3, 16/3)。
</aside>

<!-- v -->

### NMS：留最高分，压掉 IoU 超阈值的

![5 个框、阈值 0.5 的 NMS：IoU 0.681 压掉 B、0.818 压掉 D，保留 A、C、E](/img/in-post/coding-interview-classical-ml-and-metrics-nms-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-classical-ml-and-metrics.html 四.2 IoU 与 NMS，原文里这张图可以逐步播放。阈值 0.5；IoU(A, B) = 81/119 = 0.681 压掉 B，IoU(A, E) = 0.333 保留 E，IoU(C, D) = 90/110 = 0.818 压掉 D；keep = [A, C, E]。
</aside>

---

## 19 · Infra 岗手撕：并发与系统

**一把锁保护什么、条件变量为什么 `while`**

| 题 | 一句话 |
|---|---|
| 线程安全 LRU | `get` 也要锁——它改链表顺序 |
| 有界阻塞队列 | `not_empty` / `not_full` 两个条件变量，`while` 防虚假唤醒 |
| 线程池 | 异常进 Future 不吞掉 |
| ring allreduce | 每 rank $$2\frac{N-1}{N}V$$，与 N 无关 |
| 矩阵乘法 | ikj 比 ijk 快 11 倍；n = 512 时分块只加循环开销 |
| paged KV | fork 只加引用、写时复制一块 |

<aside class="notes" markdown="1">
原文 /coding-interview-infra-concurrency-and-systems.html。
</aside>

<!-- v -->

### paged KV：fork 只加引用，写时复制末块

![10 个 token、block_size 4 的序列 fork 两次后三次追加：两次写时复制、一次原地写，共 5 块](/img/in-post/coding-interview-infra-concurrency-and-systems-cow-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /coding-interview-infra-concurrency-and-systems.html 四.2 paged KV cache，原文里这张图可以逐步播放。block_size = 4，块池 6 块，free.pop() 从表尾取块。fork 只加引用，三块 ref 到 3；s、c1 追加各写时复制一块，c2 原地写；合计 5 块，前 8 个 token 的 KV 只存一份。
</aside>

---

## 四条贯穿线

| 线 | 落点 |
|---|---|
| **识别信号 → 模式** | 一道题落在两个分支是常态（接雨水：双指针 / 单调栈；第 K 大：堆 / 快速选择；LC 287：原地哈希 / Floyd / 值域二分）——这正是追问的来源 |
| **不变量思维** | 窗口「每个 right 处合法」、对撞「被排除的一侧不可能更优」、`tails`「严格递增、tails[k] 是长度 k+1 的最小末尾」、双堆「small ≤ large 且大小差 ≤ 1」 |
| **Python 与 Java 的差异** | 溢出（`long`、`lo + (hi − lo)/2`、乘 10 之前判）；容器（不用 `java.util.Stack`、`int[]` 不能做 key、`[[0]*n]*m` 是同一行） |
| **AI 手撕的方法论** | 形状推演 → 从零实现 → 与 torch 对拍（`allclose` 的 atol / rtol）→ 数值陷阱（−∞、减最大值、fp16）→ 追问（账：参数、FLOPs、KV） |

---

## 常见误区（一）

- 「子数组和等于 k 用滑动窗口」——含负数不单调；前缀和 + 哈希
- 「滑动窗口最大值用堆」——单调队列 \(O(n)\)
- 「验证 BST 比较父子即可」——带上下界
- 「BFS 出队时标记」——入队时标记
- 「二分是在有序数组里找值」——单调谓词找第一个真
- 「第 K 大用最大堆」——大小 K 的最小堆
{: .fragments}

---

## 常见误区（二）

- 「剪枝改变回溯量级」——只减实际访问
- 「`tails` 就是一个 LIS」——只有长度对
- 「完全背包计数内外层可换」——组合 vs 排列
- 「mask 填 0 或 −1e4 就够」——−∞ 或 `finfo.min`
- 「weight decay 加进梯度就是 AdamW」——那是 L2
- 「矩阵乘法分块一定更快」——先测；ikj 快 11 倍
{: .fragments}

---

## 下一步

- 算法篇的每一篇末尾有「两种语言的坑」表；AI 手撕篇的每一份实现都在 labs 里有 torch 对拍脚本
- **往深**：《Transformer 原理与实现》——attention 手算与 nanoGPT；《后训练》的《在线 RL》《离线 RL》——PPO / DPO 的完整推导；《数学》的《导数、梯度与链式法则》——反向传播与策略梯度
- 原文总纲：`/coding-interview.html`；通关自测 23 题在系列总结
