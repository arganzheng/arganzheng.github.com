#!/usr/bin/env python3
"""扫出全站**跨系列**的「第 N 篇」坐标式引用（AGENTS.md：跨文章指代要写标题，不写坐标）。

与 series-coords.py 的分工：
  * series-coords.py 改**系列内**的坐标（它会主动跳过跨系列的，报告出来）；
  * 本脚本只找**跨系列**的——左侧 40 字内点到了别的系列名 / 别的层（L0 第…）／
    链接指向别的系列的文章。系列内的叙述（「前三篇是线性代数」）不算，不报。

用法（在博客仓库根目录）：
  xseries-coords.py            # 打印清单：文件 → 行号 → 疑似目标系列 → 上下文
目标系列只是提示，改写时要逐条核对正文说的是哪一篇。
"""
import re,glob,os,collections,sys


def blog_root():
    """BLOG_ROOT env, else the current dir if it is a blog checkout, else the repo holding this script."""
    if os.environ.get("BLOG_ROOT"):
        return os.environ["BLOG_ROOT"]
    if os.path.exists(os.path.join(os.getcwd(), "_data/series.yml")):
        return os.getcwd()
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


if sys.argv[1:2] in (["-h"],["--help"]):
    sys.exit(__doc__)
os.chdir(blog_root())
def fm_of(s):
    m=re.match(r'^---\n(.*?)\n---\n', s, re.S); d={}
    if m:
        for l in m.group(1).split('\n'):
            mm=re.match(r'^([a-z_]+):\s*(.*)$', l)
            if mm: d[mm.group(1)]=mm.group(2).strip().strip('"\'')
    return d
key=None; names={}; overview={}
for line in open('_data/series.yml'):
    m=re.match(r'^([a-z0-9-]+):\s*$',line)
    if m: key=m.group(1); continue
    m=re.match(r'^\s+name:\s*(.*)$',line)
    if m and key: names[key]=m.group(1).strip().strip('"\'')
    m=re.match(r'^\s+overview:\s*(.*)$',line)
    if m and key: overview[m.group(1).strip().strip('"\'')]=key
slug2series={}
for f in glob.glob('_posts/*.md'):
    fm=fm_of(open(f).read()); k=fm.get('series')
    slug=re.sub(r'^\d{4}-\d{2}-\d{2}-','',os.path.basename(f))[:-3]
    if k: slug2series[slug]=k
    if '/'+slug+'.html' in overview: slug2series.setdefault(slug, overview['/'+slug+'.html'])
KW={
 'math-for-ai':['算法工程师的数学','数学系列','L0 数学','L0 第'],
 'algorithm-tooling':['工具箱','L1 第'],
 'classical-ml':['经典机器学习','经典 ML','L2 第'],
 'deep-learning-foundations':['深度学习基础','L3 第'],
 'transformer-and-llm':['Transformer 原理与实现'],
 'modern-llm-architecture':['现代 LLM 结构'],
 'pretraining':['预训练系列'],
 'post-training':['后训练系列','后训练第','后训练的'],
 'efficient-inference':['高效推理','L6 第'],
 'multimodal':['多模态系列','L7 第','多模态第'],
 'hf-source-reading':['HF 源码','Hugging Face 源码'],
 'lora':['LoRA 专题','LoRA 系列'],
 'python-for-ai-infra':['Python 在 AI-Infra'],
 'cpp-for-ai-infra':['C++ 在 AI-Infra'],
 'deep-dive-into-pytorch':['PyTorch 深度实践'],
 'gpu-kernel-engineering':['GPU Kernel'],
 'communication-and-interconnect':['通信系列','通信与互联'],
 'large-scale-training':['大规模训练'],
 'deep-dive-into-vllm':['vLLM 系列','推理系统揭秘'],
 'rl-post-training-infra':['RL 后训练'],
 'diffusion-inference-infra':['扩散模型推理','扩散推理'],
 'gpu-cluster-and-resources':['集群与资源'],
 'model-serving-platform':['模型服务'],
 'model-release-and-operations':['模型上线与运维'],
 'contributing-to-ai-infra-open-source':['开源贡献'],
 'ml-compilers':['ML 编译器','编译器系列'],
 'model-as-component':['模型作为组件'],
 'context-engineering':['上下文工程'],
 'retrieval-and-knowledge':['检索与知识'],
 'agent-and-harness':['Agent 与 harness','工具、Agent'],
 'evals-and-observability':['评测与可观测'],
 'production-and-operations':['生产化与运营'],
 'product-and-experience':['产品与体验'],
 'coding-interview':['面试手撕'],
}
CN="一二三四五六七八九十"
pat=re.compile(r'第\s?(?:['+CN+r']+|\d+)(?:、['+CN+r'\d]+)*\s?篇')
hits=[]
for f in sorted(glob.glob('_posts/*.md')+glob.glob('slides/*.md')):
    s=open(f).read(); fm=fm_of(s)
    slug=re.sub(r'^\d{4}-\d{2}-\d{2}-','',os.path.basename(f))[:-3]
    own=fm.get('series') or slug2series.get(slug)
    infence=False
    for i,l in enumerate(s.split('\n'),1):
        if l.strip().startswith('```'): infence=not infence; continue
        if infence: continue
        for m in pat.finditer(l):
            left=l[max(0,m.start()-40):m.start()]
            tgt=set()
            for k,kws in KW.items():
                if k==own: continue
                for kw in kws:
                    if kw in left: tgt.add(k)
            lm=re.search(r'\]\(/([a-z0-9-]+)\.html\)[^（(]{0,8}$', left)
            if lm and slug2series.get(lm.group(1)) and slug2series[lm.group(1)]!=own: tgt.add(slug2series[lm.group(1)])
            rm=re.match(r'\]\(/([a-z0-9-]+)\.html', l[m.end():])
            if rm and left.endswith('[') and slug2series.get(rm.group(1)) and slug2series[rm.group(1)]!=own:
                tgt.add(slug2series[rm.group(1)])
            if tgt: hits.append((f,i,own,','.join(sorted(tgt)),(left+m.group(0)).strip()))
print(f"跨系列坐标 {len(hits)} 处，{len(set(h[0] for h in hits))} 个文件\n")
for f,c in collections.Counter(h[0] for h in hits).most_common():
    print(f"### {f}  ({c})  own={[h[2] for h in hits if h[0]==f][0]}")
    for h in hits:
        if h[0]==f: print(f"  {h[1]:>5} →{h[3]}  …{h[4]}")
    print()
