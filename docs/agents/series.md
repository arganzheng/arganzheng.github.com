# Series: registry and mechanics

Read when: adding, moving, splitting, renumbering or re-dating a series post; creating a series;
writing a recap (「系列总结与通关自测」); touching a roadmap post's 系列总览 table; or needing a
per-series convention (labs, pins, numbering) that the front matter does not show.

Facts that live in the repo are not repeated here. Read them there:

- Key, name, overview URL, `roadmap`, `number`, `shared_with`, `slides`, `level`:
  `_data/series.yml` (field meanings in its header). Maps: `_data/roadmaps.yml`.
- Members, order, dates, counts: `series:` / `date:` front matter of `_posts/*.md`.
- Derived data (`count`, `planned`, `body_planned`, `hours`, `status`, `posts`, `maps`,
  `site.data.series_index`, `/series.html`, `/series-map.json`): header of
  `_plugins/series_pages.rb`.

## Membership and titles

- Membership is front matter, never prose: `series: <key>`, `<key>` an entry of
  `_data/series.yml`. New series: add the key to `_data/series.yml` first.
- Members are ordered by date. The overview post is not a member: no `series:` key.
- Title form: `系列名（NN）：副标题`. Nav / TOC show the part after `）：`.
- Do not hand-write a series nav quote or a 「系列目录」 (also not in the recap / 收尾篇): the
  layouts generate them from `series:` (`series-nav.html` top box, `series-toc.html` bottom
  box, `series-side.html` 「本系列」 list, `post-pager.html`).
- The top box keeps class `.series-nav`: the WeChat export and annotations exclude by it.
- The bottom box keeps its 上一篇 / 下一篇 line although the pager repeats it: the two boxes
  must look alike.

## Roadmaps and `/series.html`

- `/series.html` is one plain tree (learning map → series → posts, native `<details>`). Keep it
  plain: no cards, no per-series pages, no badges on list pages.
- `number:` in `series.yml` is pure metadata (ordinal inside the map). The L0–L7 layers stay in
  the roadmap posts as content.
- The three roadmap posts' 系列总览 tables are rendered from data: each row is
  `{% include series-row.html key=… layer=… [note=…] [cols=…] %}`. Never hand-write 篇数 / 时长
  (or the Infra map's 「合计约 N 小时」 sentence, which is Liquid too).
- 篇数 / 时长 count body posts only (recap excluded; 450 字/min over CJK chars + ASCII words,
  code included). The maps say so.
- A map's reading order = the order of the `series-row.html key="…"` rows in its roadmap post
  (fallback: own `number`, then shared). To reorder series, reorder the rows.
- `status` 完结 = the last post by date is the `-series-recap-and-self-test` one. Only then does
  the last post's 下一篇 become 下一个系列.
- A series whose overview is unpublished renders as grey 即将发布 text; never link a future
  post by hand. Roadmaps do link forward to series published later (established convention).
- The Infra map follows its 架构视图 figure: series are placed on 计算栈 / 底座 / 两条支线 (数据平台, MLOps) /
  横切, not on L-layers. The two branches cover only what touches the 计算栈: no Kafka / Flink / 湖仓 /
  实验跟踪 / 流水线 posts.
- Transformer / 现代 LLM 结构 belong to the algorithm map only (L4, numbers 5 and 6); the Infra map lists
  them as 前置知识 between 03 and 04, without a number and not in its 系列总览 table. Python / PyTorch are
  Infra-only: the algorithm map's subset is
  `algorithm-tooling`; the algorithm map and its posts carry a one-line pointer to Infra 01 / 03
  and never count them (篇数 / 时长) or call them its 深入篇.
- `coding-interview` is on no map on purpose; only its overview's last paragraph points to the
  maps. 开源贡献 is 横切 (贡献者路径), not 选修; the only 选修 is `ml-compilers`.

## Dates

- Post dates encode the reading order of the three maps. Permalinks are `/:title.html`, so
  dates are free to move. Publication order = reading order.
- Order: the four maps (01-01 全栈 … 01-04 应用) → algorithm L0 → L1 → Infra Python → C++ →
  PyTorch → algorithm L2 → L3 → Transformer → 现代 LLM 结构 → 预训练 → 后训练 → 实验方法论 (one
  导读) → HF 源码 → LoRA → L6 → L7 → GPU Kernel → `ml-compilers` (Infra 05, 选修) → 通信 →
  大规模训练 → vLLM → RL → 多模态推理 → 多模态训练 → 算子开发 → 算子工程 → 集群与资源 → 模型服务 → 模型上线与运维 → 训练数据工程 → 全栈性能诊断 → 开源贡献 → the seven
  application series (L1 → L7). One body post per day, from 01-05 on; the parts of one topic
  (上 / 中 / 下) share a day (00:00 / 12:00 / 18:00). The recap shares the last body day (20:00) and
  the next series' overview shares it too (22:00), except after 算法 L1, PyTorch, 算法 L3, 预训练,
  算法 L7 and 开源贡献: there the overview takes the next day, as a spare. `coding-interview` sits in 2025-12, before the maps.
- Infra numbers follow this order: 01 Python, 02 C++, 03 PyTorch, 04 GPU Kernel, 05 ML 编译器 (选修), 06 通信,
  07 大规模训练, 08 vLLM, 09 RL, 10 多模态推理, 11 多模态训练, 12 算子开发, 13 算子工程, 14 集群与资源, 15 模型服务,
  16 模型上线与运维 (支线), 17 训练数据工程 (支线), 18 全栈性能诊断 (横切), 19 开源贡献 (横切).
  These numbers belong to the
  roadmap posts; body prose names the series (《大模型推理系统揭秘》, linked when it is earlier), never
  「Infra 地图 NN」.
- Keep a series contiguous (daily posts are fine): overview, then body posts, then the recap on
  the last body day. Do not interleave two series.
- Inserting a series means re-dating (and renumbering in `series.yml`) every later series so
  the order holds; already-live posts then go offline until their new date (the author
  accepted up to 12 days for 平台 / 开源贡献).
- Reading order decides the date, not the pinned versions: a post whose pins were released after its
  date keeps them and carries the note (`writing.md`「Version rule: update-note exception」).
- Several posts on one day: order them with `date: YYYY-MM-DD HH:MM:SS` (no offset needed:
  `_plugins/local_dates.rb` reads a zero-offset `date:` / `updated:` as `site.timezone` wall
  clock). A filename-only date is 00:00 local.
- The rest of December is free, so a new post moves every later one by a day and still ends before
  the end of the year. No date may be later than today: the post would go offline.
- 《从推荐系统看 Transformer》 is outside the series: same day as the Transformer recap, 21:00.
- A post that links forward to later-dated series carries `updated:` (coding-interview overview
  and posts 14–19).

## Adding, moving, splitting, renaming posts

- Adding a body post to a series: renumber later titles, the recap's NN, add a row to the
  recap's tables, and fix in-text 「第 X 篇」 references, the overview (主线 figure, tables,
  reading guide, 分章导读), the deck and pointers from other series.
- Title / URL / content must agree. A slug follows its title; no slug is untouchable. Changing a
  post's title changes its slug and English `subtitle` in the same commit, and every link to the
  old URL. Splitting a post or narrowing / widening its content is a title change too: each part
  gets a slug from its own title (a 上 part does not keep the parent's slug); figure files take
  the new slug as prefix. Compatibility never keeps a slug.
- Renamed, split or merged posts get no `redirect_from` and no `comments_path`: the site has a
  single reader (the author), whose own comments and likes may stay behind on the old URL.
  Rewrite every link to the old URL instead. (`comments_path` is the data key for the
  Discussion, D1 views / 点赞 / 分享 / reactions and the dashboard, read as
  `page.comments_path | default: page.url`; no post carries either any more.)
- Deleted / merged posts: rewrite every link to the old URL to the new location.
- Splitting a post is a pure move: body text untouched, chapters renumbered, each part gets
  its own 总览 / 小结 / 自测, 「第X章」 references across parts become
  `[上篇第N章](/slug.html#anchor)`. kramdown ids: strip backticks and punctuation, spaces →
  `-`, lowercase. The 下 / 中 part is a new file on the same date with a later time (12:00 /
  20:00); each part takes a slug from its own title, no `redirect_from`.
- Multi-part posts (上 / 下, 上 / 中 / 下): the parts are one topic, and the reader must always know
  where they are on its mainline. Same title stem for all parts: 「主题（上）——本篇的问题」.
  - Title test: parts of one topic, split only because one post would be too long, carry the
    stem and 上 / 下. Posts that each stand as a topic of their own get their own titles, with no
    上 / 下 and no cross-post mainline.
  - First part: 「一、总览」 opens with a subsection on the whole topic: the question all parts
    answer together, the criterion the split follows (why this goes in 上 and that in 下) in plain
    words, a mainline Mermaid across all parts (one `subgraph` per part, edges saying
    what leads from one to the next), and a table of what each part answers. This part's own
    主线 figure and 章节安排 come after it.
  - Every later part: the intro opens with a 承接 paragraph before the new question: what the
    previous part concluded (with its link), what it left open, which step of the mainline this
    part takes; a middle part's 小结 also ends with what it leaves to the next.
  - Last part: 本文小结 answers this part's question, then closes the whole topic in its own
    subsection: the overall question answered in one line of reasoning that runs through all
    parts, each step linked to the part that covers it.
  - Changing one part's scope or conclusion updates the figure, the table, the 承接 paragraphs
    and the closing summary in the same commit.
- Split rule: one post answers one question a reader arrives with; mechanisms that cannot be
  explained apart stay together; dependencies point only to earlier posts; length is a
  result, not a criterion. A long post is split only at a sound cut point: the first part ends
  on something complete, the later part has its own goal and rarely sends the reader back. No
  such point: keep one post, however long.
- Companion script names / numbers in the labs repo do not change when posts are split or
  renumbered.
- Several agents push to master in parallel; after a renumbering, check a post's 「第 N 篇」
  set against origin/master before pushing.

## Recap post: 「系列总结与通关自测」

- Every series ends with one. File
  `_posts/<last-post-date>-<series-key>-series-recap-and-self-test.md`, `date: <same day>
  20:00:00`. The file-name suffix is what marks a series 完结 and excludes the post from 篇数 /
  时长.
- Title `系列名（NN）：系列总结与通关自测`, NN = body posts + 1. Tags copied from the overview.
- Fixed structure:
  1. intro with three `[^q0–2]` questions;
  2. `## 一、总览`: one table 篇 | 问题 | 一句话结论 | 必记, + 章节安排;
  3. `## 二、逐篇回顾`: per post 核心问题 / 结论 / 必记 / 常见误解;
  4. `## 三、贯穿全系列的几条线` + concept table;
  5. `## 四、常见误区` table;
  6. `## 五、通关自测`: A 判断与计算 10 · B 跨篇综合 5 · C 面试题 6–8 (答案要点 / 追问方向 /
     好答案与一般答案的区别) · D 掌握判据;
  7. `## 六、下一步`;
  8. footnotes.
- 「二、逐篇回顾」 must answer, per post, the questions the overview's 分章导读 raises for that
  post: copy the questions into the 核心问题 cell and give the checkable answer.
- 「六、下一步」 is one section (no separate 七、延伸阅读): an opening paragraph naming the layer
  the series covers; one bullet per adjacent topic deliberately left out (what it is, what this
  series does with it instead, a link to the series that owns it, or no link when none does);
  the 「本系列在整张地图上的位置（Lx）」 bullet last; closing line `回到总纲：[《…》](…)。`.
- No 本文小结, no 下一篇, no lab. Every number comes from the series' own posts.
- The last body post has no 「系列总结」 section (its 本文小结 stays).
- Every overview has a 分章导读 subsection and a 章节目录 row for the recap.

## Drafting and previewing a series

- Whole series drafted in `_drafts/`: give each draft a provisional `date:` (drafts have no
  filename date; the nav would order by mtime). Preview with
  `jekyll build --drafts --future -d /tmp/_site_drafts` + a static server +
  `SITE=… node tools/check-render.cjs`. Remove `date:` on publish.
- Future-dated posts: `jekyll serve --future --port 4001 -d /tmp/_site4001`, then
  `SITE=http://localhost:4001 node tools/check-render.cjs <slug>`.
- Render check of one series without a full-site build: `tools/series-build.sh <checkout> <key>
  <port>` (builds only that series + overview to `/tmp/sb-<key>`, serves it on `<port>`).
- An overview that links future-dated posts fails lychee until those dates; check with a local
  `--future` build.

## Companion code: `../ai-learning-labs`

- Git repo next to this one, pushed by the user. Directory per series key. Posts refer to it as
  `ai-learning-labs/<series>/…`.
- `.venv/` is gitignored (Python 3.12 via `~/.local/bin/python3.12`, torch CPU, numpy,
  tiktoken, tokenizers). Recreate:
  `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
- Every script writes its full run to `<series>/expected/<script>.txt`; posts quote those
  numbers. When a script changes, re-run and refresh `expected/` and the post.
- Python stdout is block-buffered when redirected: `expected/*.txt` appears only at exit.
- Hugging Face models: run with `HF_HUB_OFFLINE=1` after the first download (anonymous Hub
  requests have hung for minutes).
- Never cite a number that was not run. A post without a run lab has a 「动手（建议）」 section
  (skeleton + the curves to watch) and takes numbers from papers / tech reports only.
- The author asked to stop writing companion experiments (RL posts 2–9, application series):
  application-map posts follow the 实践建议 rule in their section below.
- Honest toy results are kept as teaching points (flow-matching trajectories curvier than DDIM
  before reflow; a count-based next-token model giving half-recognizable digits).
- Communication / parallelism toys without a GPU: `torch.distributed` with the `gloo` backend
  + `mp.spawn(…, nprocs=4)` (real all-reduce / reduce-scatter / all-gather / all-to-all /
  isend-recv between 4 CPU processes, ~1–2 s a spawn), each checked against a single-process
  reference; the post's 「亲手验证」 blocks quote `expected/`. Pattern:
  `large-scale-training/02_parallelism_toys.py`. Use it instead of pseudo-code.
- Plots: matplotlib SVG via the series' `_plot.py` (Heiti SC, `svg.fonttype none`, 7.6 in
  wide, constrained layout), copied to `img/in-post/<series>-NN-*.svg`. Subsample or rasterize
  scatter / quiver so an SVG stays under ~150 KB.

## Source locations in a post

No 「源码导航」 / 「本篇涉及的源码位置」 table in a body post of any series, and none in the 小结: name the file and function
where the text explains them, and only when the name helps the reader. A reading-path table belongs in the overview.

## References between series

- A post may link to earlier-dated posts of any series, never to later-dated ones (roadmaps
  excepted). Algorithm-map series cite each other through the map's layer structure.
- Cite the L0–L2 layers as 「L0 数学系列第 N 篇」 etc., never 「L0 导读第 N 章」 (those chapters
  no longer exist). Naming rule for pointers: `docs/agents/writing.md`.
- 现代 LLM 结构 by its current numbers: 02 = Roofline (算量 / 访存, the cost toolbox the later
  posts share), 04 = Attention / KV, 08 = 投机解码, 09 = 多模态, 10 = 浮点格式. 「04-07」 for
  量化 is stale: point at 高效推理 03.
- Quantization lives in `efficient-inference` 03 (and KV 量化 numbers in 05); LoRA lives in the
  `lora` series. Older LoRA passages elsewhere (L0 03, 工具箱 05, 现代 LLM 结构 投机解码篇,
  后训练 01, HF 源码 04, vLLM 输入篇) open with a one-line pointer to it: keep them as
  summaries, do not grow them.
- L6 `efficient-inference` builds on 现代 LLM 结构 Roofline / 投机解码 / KV and must not
  re-derive them; L7 `multimodal` builds on its 多模态 post and L3-05 (ViT).
- vLLM: speculative decoding → 07 §七
  (`/gpu-execution-kernels-and-graphs.html#六能不能少跑几轮模型-投机解码`); multi-LoRA / 多模态
  input → 12; sampling / structured output → 13; chat template → 04; output parsing → 08; Multi-GPU → 09;
  PD 分离 → 10; KV offloading / sharing → 11.
- Coordinate tools (run in the checkout; `BLOG_ROOT` overrides): `tools/series-index.py [<key>…]`
  prints 序号 → title / URL per series; `tools/series-coords.py --series <key> --dry-run|--apply
  <post>` rewrites in-series 「第 N 篇」 to links; `tools/coord-fix.py <key> [--apply|--manual]`
  does it for the overview and recap; `tools/inseries-coords.py <key>` and
  `tools/xseries-coords.py` list remaining in-series / cross-series coordinates.

## Per-series notes

Only what the repo does not show. Series are named by key.

### `transformer-and-llm`, `modern-llm-architecture`, `pretraining`

- One former series, split in three. Overviews are not members and keep their overview URLs.
- Recap file names do not match the keys: `…-transformer-principles-series-recap-and-self-test`
  belongs to `transformer-and-llm`, `…-transformer-and-llm-series-recap-and-self-test` to
  `modern-llm-architecture`.
- Every numbered member opens with 「本篇在系列中的位置」.
- `pretraining` is on the algorithm map only (not shared with Infra). Its cross-references to
  the cost table name 《现代 LLM 结构》 with the 01–10 numbering.
- Scripts for all three stay in `ai-learning-labs/transformer-and-llm` (`llm_cost_NN_*.py`,
  old numbering, e.g. `llm_cost_07_quant_specdec_lora.py`, `llm_cost_09` … `_12` for
  pretraining).

### Algorithm map: `math-for-ai`, `algorithm-tooling`, `classical-ml`

- Audience: can program, has forgotten university maths. Every concept defined, every claim
  gets a number from a real model, each post ends with 自测. Depth standard:
  `docs/agents/writing.md`.
- L1 does not teach Python itself; for mechanisms it points to Infra 01 Python / 03 PyTorch.
- L1 / L2: one CPU script per post in `algorithm-tooling/`, `classical-ml/`; every number and
  figure comes from them. `classical-ml` 07 / 08 / 09 use a 78-sentence corpus embedded with
  the locally cached Qwen2.5-0.5B (`_sentences.py`).
- Slugs with giscus discussions were not renamed when L2 was expanded.

### `post-training`, `efficient-inference`, `multimodal`

- Depth baseline for all L4 / L5 posts (~35K+ chars): every section has a derivation with
  intermediate steps, a real-model account, the common misconception and the public-recipe form.
- `post-training`: organised around the RLHF 三件套 (策略 / 奖励 / 参考). Only post 1 has a run
  lab; posts 2–8 are 推导 → 算账 → 公开配方 with 「动手（建议）」 (a `trl` skeleton). Keep it
  that way unless a lab is actually run. Labs use `trl` on Qwen2.5-0.5B / 1.5B on MPS
  (`ptlab.device()`), ~5 s per 4×512 step for a 0.5B full fine-tune.
- `efficient-inference`: no labs. Time anchors for L6 / L7: nothing later than 2025; model
  refs up to Qwen2.5-VL / Gemma 3 / BAGEL / gpt-oss.
- `multimodal`: every body post has a CPU toy `multimodal/NN_*.py`; numbers / figures come
  from `expected/` and `out/`. The 「动手（建议）」 sections stay for real-model reproduction on
  a GPU. 06 / 07 / 08 share `_diffusion_toy.py`; 07 / 08 load `out/06_ddpm_model.pt` saved by
  06 (run 06 first).

### `hf-source-reading`, `lora`

- Their library versions post-date the post dates, so the overview and every body post open
  with `> **更新 @2026-09-30**：本文对着 …` instead of a 版本说明. Keep that form when
  refreshing.
- `lora`: every number comes from `ai-learning-labs/lora/{01_low_rank,02_knobs,03_deploy}.py`
  (8-thread CPU, Qwen2.5-0.5B + no_robots, the 80-step recipe of `post-training/01_sft.py`).
  `02_knobs` writes `out/knobs.json`; `img/in-post/lora-*.svg` are plotted from it.

### `python-for-ai-infra`, `cpp-for-ai-infra`

- Python: numbered continuously (no 上 / 下 in titles for 01–06, no 「讲」); overview / recap /
  deck group the posts into seven 部分. A practice post is never a stand-alone topic between two
  feature posts: it is the last part (下) of the feature it applies.
- Python 10–12 share one example (a gateway at 200 requests/s, p99 8 s, GPU 30%). 10 owns threads and
  processes, 11 owns asyncio, 12 owns batching, limits, worker count, probes and shutdown; 18
  (engineering) keeps one paragraph + link for the last three.
- Python 13 owns reflection, class-creation hooks and the four registration styles; 14 owns the plugin system
  (registry, discovery, contract, failure, versions, trust) with one example: torch works, tensorrt is not
  installed, npu misspells `infer`.
- Python 16–17 share one small service with an unbounded retry queue: 16 (上) catches it with a test, 17 (下)
  finds it in the running process. 18 uses one project, `inference-service`, from declaration to image.
- C++: seventeen body posts numbered continuously, recap is 18. Six parts in the overview / recap / deck,
  named after language topics: 语法与编译模型 (01–03), 对象与所有权 (04–05), 泛型、多态与静态注册 (06–10), 并发 (11–12),
  与 Python 互操作 (13–14), 工具链 (15–17).
  Every post goes small runnable example → real source → how to read the errors.
- C++ ownership of topics: 02 owns symbols, linking and loading; 03 libraries and CMake targets; 05 reference counts;
  06 dtype dispatch; 08 the Dispatcher table; 10 static registration; 11 locks and atomics; 12 TLS, guards,
  `parallel_for`, streams; 13 GIL and conversions; 14 ABI; 15 build; 16 debuggers and sanitizers; 17 tests and lint.
  Debugging a CUDA kernel is in GPU Kernel 02. Example steps live in labs `cpp-for-ai-infra/NN-*/` and `mini-c10/NN-*/`,
  NN = post number.

### `deep-dive-into-vllm`

- Seven segments, 18 posts: 问题与全景 01–03; 一个实例之内 04 从 messages 到 token, 05 Scheduler, 06 KV Cache, 07 GPU 执行,
  08 从 token 到响应; 往外扩 09 Multi-GPU, 10 PD 分离, 11 KV 分层与共享; 四种变化 12 LoRA 与多模态, 13 采样与结构化输出,
  14 模型形态, 15 硬件形态; 用到线上 16 线上调优 (after every mechanism post, never between the four changes); 对照另一个引擎 17 SGLang;
  下一站 18. 19 is the recap. A segment may hold one post: never group unrelated posts to fill a segment.
- 02 owns what a metric means and how to benchmark; 16 owns symptom → parameter, parameter defaults, trade-off accounts,
  `/metrics`, dashboards and alerts. Mechanism posts link to 16 for tuning advice instead of repeating it.
- A post sits where its topic falls on the request path, not next to the post its text came from. 04 and 08 are the two
  ends of the API Server; every request passes them, so they are not 四种变化.
- Segment rule: does it change the output? Speculative decoding does not, so it stays a chapter of 07. MoE / EP is one
  way to split a model, so it stays a chapter of 09. Async scheduling is a chapter of 07, before CUDA Graph; 05 keeps
  only the placeholder bookkeeping and links there.
- 04 owns chat template and request rendering; 08 owns detokenize, reasoning / tool parsing and `tool_choice`. Both use
  one example (Qwen2.5-7B-Instruct + `get_weather`: 232 tokens in, 20 out). 08 owns 「模板教的格式 = 解析器认的格式」 and
  explains structured output in one paragraph + link to 13; 12 and 13 do not repeat either.
  11 owns KV offloading, transfer-vs-recompute accounts and cache-aware routing; 06 and 18 keep one conclusion + link.
- 12 uses `SupportsLoRA` / `SupportsMultiModal`, explained in place with a forward pointer to 14.
- Two running examples: mechanisms use the 5-request, 7-token batch of 《算子开发》 (block_size 4, see "Running
  examples" below); accounts use Llama-3-70B, 8×H100, TP=8, 2050 + 300 tokens (2000 of them the shared system prompt).
- Content cut from a post but worth keeping moves, with its figure, to the post that owns the topic, and the old place
  keeps one conclusion + link. It moves only to a post of the same series or an
  earlier series.
- If posts move again, sync the overview (主线 Mermaid, 分章导读, 源码阅读线, q-footnotes), 01's 横切约束 table, the
  recap, the deck and other series' pointers.
- 03 (`vllm-architecture-overview`) is the L0 概要设计: goals and five design principles first
  (chapter 3), then the 4+1 views they lead to (modules, processes, control / data plane). Internals of a module (L1: data structures, function-level flow)
  go in the post that opens it. There is no
  standalone source walkthrough.
- Never link `/source-code-request-walkthrough.html`: the post was dissolved and deliberately
  has no redirect.
- Anchors into 03 (used by 05–07, 17, the deck): `#2-控制面与数据面过界的只有整数`, `#3-核心数据对象四个域两个-id`,
  `#六进程视图模块跑在哪怎样通信`, `#3-编译和打包一个-wheel-里有什么`.
- Version pins: the whole series (overview, body, recap, deck) is on one set: vLLM v0.35.0, vllm-ascend v0.35.0rc1,
  the rest in the overview's 版本与硬件基线. Never upgrade a single post; move to a newer vLLM only when vllm-ascend has a
  matching release, all posts together. v0.35.0 has no `gpu_model_runner.py`: executor-side material is written on
  `vllm/v1/worker/gpu/`.

### `rl-post-training-infra`, `diffusion-inference-infra`

- RL: verl is the single deep-dive framework (源码线 + 8 卡实践); slime / AReaL appear only as
  对照 in post 11 (and, with SkyRL / prime-rl / Miles, in the framework table of 02). Only post 05 (《负载画像》) has a companion script (`rl_ledger.py`); the other posts
  deliberately have none and end with a prose 实践建议.
- RL order: 一步怎么跑 (01 一步 RL 的结构 = 一道题手算, 三个作业、两次同步、两道墙; 02 RL 框架的编程模型 =
  单控制器 / worker 组 / 资源池 and its two costs, 框架对照; 03 样本通路 = 同步 ① (TransferQueue,
  ReplayBuffer, server 模式); 04 权重同步 = 同步 ②) → 放到卡上 (05 负载画像 = FLOP / 字节 / 秒三本账 and
  `rl_ledger.py`, 06 系统形态 = two independent choices (同步 / 异步 × 共置 / 分离, 五种排法; never write「异步 = 分离再去掉同步墙」),
  07 共置, 08 异步) → 负载升级 (09 Agentic rollout = GPU 侧:
  token 连续性, 前缀缓存 / KV 逐出, PD 分离, GPU 账; 10 沙箱与环境服务 = 环境侧: 沙箱的一生, 判分, 网关, 失败分类,
  三个池的配比, 选型) → 11 verl 源码, 12 配置推导 (六步, 32B / 671B 两个算例, 平台要求, 全步 MFU),
  13 可观测与排障 (信号, 十四类故障, 十分钟排查, checkpoint, 确定性, 开训前检查), 14 总结. 分离 has no
  post of its own. Links about numbers go to 05; links about the step's structure to 01; links about the
  programming model / single controller to 02; links about samples / TransferQueue / ReplayBuffer to 03.
  Links about buckets / NCCL / CUDA IPC go to 04 chapter 四, `sharded_nixl` to 五, FP8 scale / LoRA to 六, delta to 七,
  seconds and backend choice to 八, pausing / `_weights_dirty` / version to 九.
  Basic symbols (B, G, S, P, L̄) and logprob / π_old / π_ref are defined in 01; the full symbol table is
  in 05. Eviction lives in 08, code in 11.
  Links about 沙箱 / 判分 / 环境耗时 / 环境账 go to 10; links about KV 驻留 / 粘性路由 / agent loop / GPU 账 to 09.
- RL: in verl v0.10.0 the driver passes only `KVBatchMeta` in calls but reads result columns back
  itself (`_compute_old_log_prob`, `_compute_ref_log_prob`, `_compute_advantage`,
  `_compute_metrics`): never write 「控制器只拿元数据 / 只取两小列」.
- Diffusion: no single deep-dive framework. Mechanisms first; posts end with an 「实现对照」 table where the
  engines differ. The whole series is on one version set (table in the overview): vLLM v0.35.0, SGLang v1.0.1,
  diffusers v0.44.0, xDiT 0.8.0, vLLM-Omni v0.34.0; checkouts are `../<name>-<version>`. Never upgrade a single post.
- Diffusion worked examples: FLUX.1-dev 1024² 28 steps; Wan2.2-A14B 5 s 720p, 40 steps with CFG, two experts;
  Qwen3-VL-8B for the VLM post. Only 《负载画像》 has a lab (`diffusion_ledger.py`, stdlib). FLOPs use `P_tok`
  (parameters a token actually passes); MFU default 0.45.
- Diffusion order: 先算账 (01 理解类, 02 负载画像) → 一张卡上变快 (03 单卡执行, 04 跨步冗余, 05 少步模型) → 一次前向太大
  (06 多卡并行, 07 视频的稀疏 attention, 08 自回归视频) → 组织成服务 (09 serving 形态, 10 全模态服务) → 上线 (11 三个引擎的对照,
  12 配置、评测与排障) → 13 recap. 09–11 share one day: their order is the time in `date:`.
- Diffusion: PSNR only says how close two images are; never write a PSNR threshold as a quality grade.

### `gpu-cluster-and-resources`, `model-serving-platform`, `model-release-and-operations`

- 14 `gpu-cluster-and-resources`: 00-1 / 00-2 / 00-3 Kubernetes primers (no lab) → 01 需求 → 一张卡 (02 容器里的 GPU,
  03 GPU 共享与切分) → 一组卡 (04 AI 任务调度, 05 RDMA 进容器, 06 DRA, 07 存储与 checkpoint I/O) → 整个集群 (08 集群可靠性) → 09 recap.
  05 and 06 share one day: their order is the time in `date:`. Everything about DRA (objects, claims, driver maturity,
  pairing, ComputeDomain) lives in 06; 02 / 03 / 05 keep one sentence and a link.
- 15 `model-serving-platform`: 管副本 (01 推理副本与扩缩容, 02 Serving 平台选型) → 管请求 (03 模型网关, 04 多租户与配额) → 05 MaaS.
  The 10-row requirements table and the component gap table live in its overview.
- 16 `model-release-and-operations`: 01 从 checkpoint 到可上线的模型 → 02 评测与发布 → 03 GPU 利用率 → 04 GPU 成本与 FinOps.
  The table of hands-on directories (`serve/`, `gateway/`, `obs/`, `cost/`) lives in its overview.
- 14's overview 主线 is two paths (训练作业 / 推理请求) drawn on `img/in-post/gpu-cluster-and-resources-two-paths.svg`
  (generator `~/Desktop/blog-compare/_tools/svg-gen/gpu-cluster-and-resources-two-paths.py`); never describe
  it as 「训练作业自下而上穿过四层」: a training job does not use GPU sharing.
- 14's posts name later posts (《推理副本与扩缩容》…) as plain text, without a link.
- Ownership: the PD request sequence and the EPP plugin chain live in 模型网关, 推理副本 keeps deployment
  shapes, 平台选型 a one-line definition of InferencePool / EPP; 灰度的分流机制 (会话哈希, LoRA 路由) lives in 模型网关,
  灰度的指标、噪声与回滚 in 评测与发布; the saturation point is defined in 推理副本; 推理侧的权重分发 lives in 存储 and 推理副本 links to
  it. Node health (Xid 分类, 隔离, 复验, 备机) lives in 集群可靠性; 任务侧的恢复 in 《容错与弹性（上）》.
- 需求 is the requirements inventory (what training and inference engines need → which needs
  native Kubernetes cannot meet → which layer and component fills each); it does not explain
  mechanisms or give 怎么查、怎么修.
- No fixed chapter template: each post keeps the narrative that suits it. Do not restructure a post to
  match another.
- If posts move again, sync each overview (figure, tables, 分章导读, q-footnotes), recap and deck.

### `coding-interview`

- 01–13 LeetCode-medium pattern posts, structure 识别信号 → 模板 → 3–5 主讲题逐题推演 →
  变式追问 → 两种语言的坑 → 题单 → 自测 (DP 11 / 12 marked 可选); 14–19 AI-role 手撕.
- Problem statements are paraphrased, never copied. Selection scores are in
  `ai-learning-labs/coding-interview/README.md`.
- Every algorithm snippet is Python and Java in one `<div class="code-tabs" markdown="1">`
  (Infra post: Python + C++). Code is copied verbatim from the labs, which all have tests
  (`python/` unittest, `java/` `make test` with `-ea`, `ai/*.py --check` against torch,
  `infra/` `make run`).
- Java, in labs files and every `java` fence: google-java-format `--aosp` (4-space indent,
  one statement per line, blank line between members). For a fence: wrap in
  `class __W { … }`, format, unwrap, dedent 4; a fence with `...` pseudo-code is hand-formatted
  the same way. Never write `{ a; b; }` one-liners.
- Version rule for the 2025-12 date: Python 3.12 / Java 21 syntax / NumPy 2 / PyTorch 2.5 only.

### Application-map series (`model-as-component` … `product-and-experience`)

- One series per layer L1 → L7. Rules that differ from the Infra series:
  - No labs and no `## 实践建议` chapter. A runnable snippet goes into the chapter whose mechanism it
    implements (as a `### N.` section named for what it does); the take-away steps go at the end of
    本文小结 as `**落地顺序**：` + a numbered list, one sentence per item linked to its chapter; a
    step with detail the body lacks puts that detail into the body. Only a snippet that is a
    complete task spanning several chapters gets its own chapter, titled 「动手：…」.
  - Numbers come from vendor docs / pricing pages, papers, court records and news reports,
    each dated.
  - The version rule covers API fields, model names and prices: cite only what was public
    before the post's date; label prices 「2026 年 9 月价目页」.
  - Body posts run 10–16k chars (tables and worked examples, no padding).
- `model-as-component` is the template: intro with `[^q0–3]` → `## 一、总览` (table + one
  Mermaid where the structure is real) → body chapters, each with 机制 / 证据 / 检测 /
  应对所在的层 → 本文小结 (ending with 落地顺序) → 自测 (5) → footnotes.
- `agent-and-harness` 06 compares Codex `codex-rs` / DeepSeek Harness `dsh` / Claude Code /
  OpenHarness at source level. Clones: `/Users/argan/Code/codex`,
  `/Users/argan/Code/deepseek-harness`. Cite crate / package / module names, never line
  numbers. Do not `cd` into them from a blog shell: they ship their own AGENTS.md and its
  rules leak in.
- The 应用地图 has a 「这一层已写成系列…」 pointer under each L1–L7 heading plus the
  已有的文章与系列 table; keep both in step with the series.

## Pinned source checkouts

- Pinned checkouts live next to the blog repo (git worktrees of `../pytorch` / `../vllm`):
  `communication-and-interconnect`: `../nccl-v2.32.3`, `../nccl-tests-v2.22.0`, `../pytorch-v2.16.0`, `../vllm-v0.35.0`,
  `../megatron-core-v0.21.0`, `../DeepEP` (v1.2.1).
- `deep-dive-into-pytorch`: `../pytorch-v2.16.0` for the whole series (overview, posts, recap, deck). The overview says why
  it differs from the inference series.
- `large-scale-training`: `../pytorch-v2.16.0`, `../megatron-core-v0.21.0`, `../deepspeed-v0.20.4`,
  `../torchtitan-v0.5.0`, `../torchft-v0.3.1`, nvidia-resiliency-ext v0.7.1.
- `multimodal-training-infra`: `../torchtitan-v0.5.0`, `../Megatron-Bridge-v0.8.0` (Megatron Core 0.21.0), `../diffusers-v0.44.0`,
  Megatron Energon 7.4.1; step distillation (post 08): `../FastGen-v0.2.0`, `../FastVideo-v0.2.5`.
  Megatron-Bridge moved into Megatron-LM (`megatron/bridge/`). Switch the whole series once a Megatron-LM release ships it;
  check first that FLUX, Wan and Qwen3-VL recipes are there.
- PyTorch: training series and the contributing series use v2.16.0, inference / operator series v2.14.0 (pinned by vLLM v0.35.0).
- `deep-dive-into-vllm`: `../vllm-v0.27.1`, `../vllm-v0.35.0`.
- The platform-side series (`gpu-cluster-and-resources`, `model-serving-platform`, `model-release-and-operations`, `performance-diagnosis`,
  `training-data-engineering`): `../vllm-v0.35.0`, mostly CLI flags / metric names / OpenAI protocol fields. `gpu-cluster-and-resources` also uses
  PyTorch v2.16.0 (torchrun, DCP) and NCCL 2.32.3 (log lines); `performance-diagnosis` uses
  PyTorch v2.16.0 for training and v2.14.0 (pinned by vLLM v0.35.0) for inference.
- `contributing-to-ai-infra-open-source`: `../pytorch-v2.16.0`, `../vllm-v0.35.0`, `../sglang-v1.0.1`. GitHub facts (labels, issues, PRs) carry their query date in the text.
- Platform-series components (stated once in the 14 overview's 组件与版本基线; newer posts state their own): Kubernetes v1.38.0, GPU Operator v26.7.3, k8s-device-plugin
  v0.20.2, Container Toolkit v1.20.3, DCGM Exporter 4.10.0, dra-driver-nvidia-gpu v0.5.1, DRANET v1.6.0,
  mig-parted v0.15.2, Network Operator v26.10.1, k8s-rdma-shared-dev-plugin v1.5.4, Multus
  v4.3.2, Kueue v0.21.2, Volcano v1.16.1, Kubeflow Trainer v2.4.0, KubeRay v1.8.0, Slinky
  slurm-operator v1.3.0, JobSet v0.13.0, HAMi v2.11.1, KServe v0.21.0, LWS v1.1.0, GIE v1.6.2,
  llm-d v1.1.0, llm-d-router v1.1.0, Triton v2.76.0, KEDA v2.21.2, Dynamo v1.8.0, OpenCost v1.122.0,
  containerd v2.3.5, CNI spec v1.3.1, CNI plugins v1.9.1, flannel v0.28.9 (+ its CNI plugin
  v1.9.1-flannel3). Shallow
  clones at `~/Code/<repo>-<tag>` (e.g. `~/Code/kueue-v0.21.2`, `~/Code/triton-server-v2.72.0`).
- `rl-post-training-infra`: `../verl-v0.10.0`, `../verl-recipe` (commit `fa64d1c`; fully async and one-step-off live there, pinned to verl v0.9.1),
  `../vllm-v0.35.0`, `../pytorch-v2.14.0`, `../ray-v2.61.0`, `../kuberay-v1.8.0`, `../megatron-core-v0.21.0`; compared with slime v0.4.0,
  AReaL v2.1.2, OpenRLHF v0.12.0, NeMo RL v0.8.0, TRL v1.21.0, SkyRL v0.5.0 (tag `skyrl-v0.5.0`), prime-rl v0.13.0, Miles v0.2.1 (the last three: 02 only). verl ships vLLM 0.34.0 by default; the overview says so once.
- `cpp-for-ai-infra`: `../pytorch-v2.14.0`, `../vllm-v0.35.0`, C++20, pybind11 3.1.0.
- `gpu-kernel-engineering` (16 body posts + recap) pins PyTorch v2.14.0,
  Triton v3.8.0, CUTLASS v4.7.1, CUDA Toolkit 13.2.1, vLLM v0.35.0, FlashAttention v2.8.3.post2;
  worktrees `../pytorch-v2.14.0`, `../triton-v3.8.0`, `../cutlass-v4.7.1`, `../vllm-v0.35.0`.
  Documented exceptions, each stated where it is used: the `paged_attention` source in
  《Attention Kernel》 is vLLM v0.24.0 (v0.35.0 deleted it); 《Kernel DSL 的版图》 pins one version per
  writing style (CuTe DSL 4.8.0, TileLang 0.1.12, Helion 1.4.0, ThunderKittens 2.0 commit `41f4c2a`,
  cuTile with CUDA Toolkit 13.2) in its own table; 《从 CUDA 到昇腾》 cites CANN 9.2.X docs but reads the
  CANN 8.0.0 Add / Matmul samples (`gitee.com/ascend/samples`, tag `v0.2-8.0.0.beta1`, kept in the lab
  repo) and `vllm-ascend` v0.35.0rc1 (`../vllm-ascend-v0.35.0rc1`). No GPU: every time is a derived
  lower bound or marked as an estimate.
- `ml-compilers` (选修《ML 编译器内部》):
  - Triton v3.8.0: `../triton-v3.8.0`, detached at the tag; `.venv` = python3.12 with
    `pip install -e .` built on macOS. `triton-opt`, `triton-tensor-layout` and the gtest
    binaries are under `build/cmake.macosx-11.0-arm64-cpython-3.12/`; the LLVM pin is
    auto-downloaded to `~/.triton/llvm/`. `lit` must be `< 20` in the Triton venv (Homebrew's
    lit 23 rejects Triton's `lit.cfg.py`).
  - LLVM/MLIR 23.1.1: Homebrew `llvm` (`mlir-opt`, `mlir-tblgen`, `mlir-runner`, `opt`, `llc`
    with `nvptx64` / `amdgcn` targets).
  - TVM v0.26.0: `../tvm-v0.26.0`, built in `build/` with Apple clang + Homebrew LLVM; use
    `PYTHONPATH=python`, never `pip install -e`.
  - All IR in the posts was generated locally without a GPU. NVIDIA compiles run with
    `TRITON_PTXAS_PATH=/tmp/mlc/fakebin/ptxas` (a script answering `--version` with
    `release 12.9, V12.9.86` and touching the `-o` file): real ttir / ttgir / llir / ptx, 0-byte
    cubin. The AMD path (`GPUTarget("hip", "gfx942", 64)`) needs nothing.
  - Scratch scripts and dumps: `/tmp/mlc/` (`triton/compile_matmul.py`, `compile_tma.py`,
    `compile_amd.py`, `compile_small.py`, `plugin/MulToShift.cpp`). Rebuild the fake ptxas if
    `/tmp` was wiped.
- Do not `cd` into `../tvm-v0.26.0`, `../pytorch-*` or `/opt/homebrew` from the blog shell: they
  ship their own AGENTS.md whose rules leak into the session. Run their commands with `workdir`
  or absolute paths.

## Running examples of 《算子开发》

- Per-request / per-token operators (LoRA, attention, SSM, MoE, sampling) share one batch: 5 requests,
  7 tokens. R0 is in prefill with 3 tokens (t0–t2); R1–R4 are in decode with 1 token each (t3–t6).
  LoRA slots `[0, 0, 0, −1, 1, 0, 0]`; rows and matrices as in `lora_min.py` (`hand_example`).
- Attention adds history and blocks to that batch (block_size 4): R1 6 + 1 tokens in blocks 3, 1; R2 3 + 1 in 4;
  R3 4 + 1 in 5, 6; R4 1 + 1 in 7; R0 0 + 3 in 2. vLLM orders decode rows first: R1, R2, R3, R4, R0,
  `slot_mapping` `[6, 19, 24, 29, 8, 9, 10]`. Values: `paged_attention.py` (`batch_example`).
- Linear attention / SSM: state slots R1 3, R2 4, R3 5, R4 7, R0 2 (0 is the empty slot); hand numbers are R0's
  three tokens, K [[1,0],[0,2],[1,1]], V [[1,0],[0,1],[3,1]], decay 0.5, states [[1,0],[0,0]], [[0.5,0],[0,2]],
  [[3.25,1],[3,2]]. Values: `linear_attn_hand.py`.
- MoE: the same 7 tokens (R0 t0–t2, R1–R4 t3–t6), 4 experts, top-2; experts get 5, 2, 4, 3 rows. Values: `moe_min.py`
  (`toy`). Real size: Qwen3-Next-80B-A3B (512 experts, top-10); part 2 deploys its FP8 checkpoint on two
  H100s with TP only (`moe_select.py`, `moe_modular.py`), Mixtral-8x7B only as the few-experts contrast.
- All-reduce: the same 7 tokens on two cards, 2 numbers per token, W [[1,10],[2,30]]: card 0's partial sums land in the ones
  digit, card 1's in the tens (t0: [1,2] + [20,60] = [21,62]); reduce-scatter pads 7 to 8. Values: `shm_all_reduce.py`,
  `rs_ag_overlap.py`. Real size: Llama 3 8B on four H100s, batches of 7 / 1000 / 2048 / 8192 tokens (four implementations).
- Sampling: the same 5 requests give 5 rows of logits over 6 "词" (0–5). R0 [2,1,.5,0,−1,−2] τ .5, top-k 3, top-p .9; R1 about
  8/28/4/40/15/5 %, top-p .8; R2 [1,2,0,1.5,−1,.5] top-p .9, seed 42; R3 [.5,0,3,1,−1,2] greedy; R4 [3,1,2.5,2,0,−1] top-k 3,
  grammar allows 1, 3, 4 (bitmask 26). Speculative: R1 with drafts [3, 2]. Values: `sampling.py`, `logits_pipeline.py`,
  `spec_decode_rejection.py`.
- Stateless operators: RMSNorm on x [1,2,3,4], weight [1,.5,1.7,1] (2 threads: t0 takes indices 0, 2 → 10, t1 takes 1, 3 → 20);
  SwiGLU activation on gate [1,0,−1,2], up [2,3,4,.5] → [1.4621, 0, −1.0758, .8808]; RoPE on q [1,2,3,4], d 4, base 10000,
  NeoX pairs, positions 0–2. Real size: Llama 3 8B, decode of 4 tokens. Values: `small_ops_min.py`.
- Backward operators: RMSNorm on x [1,2,3,4], weight [1,.5,1.7,1], g [1,0,−1,2]; the 7 tokens split 3/3/1 over 3 programs give
  weight gradient [4.58, 2.76, −1.76, 5.52]. Recomputed dropout: input 1–6. Values: `backward_steps.py`.
- Optimizer: continues with that weight and gradient; step 2 gradient [4,−2,−2,1], lr .01, β .9 / .95, decay .1. Values: `adamw_steps.py`.
- FP8 training: amax history 2.0, 2.5, 1.6, 3.0; step-4 input [0.5, 1.9, −3.0]; real E4M3 rounding only (never simulate with integer rounding). Values: `fp8_steps.py`.
- Runtime: `self.input_layernorm(x)` of Llama 3 8B on an H100; three calls differ only in dtype / `variance_size`. Values: `runtime_steps.py`.
- Selection: the GPTQ 4-bit `qkv_proj` of Llama 3 8B on H100 (90) and B200 (100). Values: `selection_layer.py`.
- Weight-side operators (low-bit linear) use the 8 weights 0.13, −0.40, 0.33, 0.05, −0.21, 0.56, −0.07, 0.30.
- Real sizes: Llama 3 8B `qkv_proj` (4096 × 6144).
- One post uses one example throughout; a second one only for what the first cannot show, and say why.
- Slot 0 blue, slot 1 orange, no-adapter grey in every figure.

## 《算子工程》

- One baseline for the whole series: vLLM v0.35.0, SGLang v1.0.1, FlashInfer 0.7.6.post1, PyTorch v2.14.0, torchtitan
  v0.5.0, Megatron-LM core_v0.21.0, TE v2.22.0, Megatron-Bridge v0.8.0 (《算子开发》 uses the same set). Examples about a migration, deprecation or upgrade keep the versions of the event.
- vLLM IR is being deprecated: use it only as a deprecation example, never as "how to add an operator".
- 01 (inference) and 02 (training) stay separate posts, 03 compares them. Some redundancy is fine; each post must read on its
  own, so avoid forward links.
- 02 follows PyTorch-native training (torchtitan, Llama 3 8B, bf16); Megatron-LM + TE is one chapter at the end.
- Long inventories go to an appendix; the body gets a figure.
- Changing a conclusion or number also updates the overview (guide text + `[^qN]` footnotes), the recap (tables, conclusions,
  self-test) and the deck.
