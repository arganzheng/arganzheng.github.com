#!/usr/bin/env python3
# 扫某个系列「系列内坐标」（第 N 篇 / 第 N、N 篇）的所有出现，按位置分类：
#   正文行文 / 正文表内 / 总纲 / 总结 / 链接文字
# 用法: inseries-coords.py <series-key> [--where 正文行文] [--count]
# 跨系列坐标用 xseries-coords.py；这个脚本只管本系列内部的指代。
import re,sys,glob,os,json,collections


def blog_root():
    """BLOG_ROOT env, else the current dir if it is a blog checkout, else the repo holding this script."""
    if os.environ.get("BLOG_ROOT"):
        return os.environ["BLOG_ROOT"]
    if os.path.exists(os.path.join(os.getcwd(), "_data/series.yml")):
        return os.getcwd()
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


if len(sys.argv)<2 or sys.argv[1] in ("-h","--help"):
    sys.exit("usage: inseries-coords.py <series-key> [--where 正文行文] [--count]")
os.chdir(blog_root())

key=sys.argv[1]
only=None
for i,a in enumerate(sys.argv):
    if a=='--where': only=sys.argv[i+1]
countonly='--count' in sys.argv

src=open('_data/series.yml',encoding='utf-8').read()
ov=None
for b in re.split(r'\n(?=\S)',src):
    m=re.match(r'^([\w-]+):',b)
    if m and m.group(1)==key:
        o=re.search(r'overview:\s*(\S+)',b)
        if o: ov=o.group(1).strip()
posts=[]; ovf=None
for f in sorted(glob.glob('_posts/*.md')):
    t=open(f,encoding='utf-8').read()
    fm=t.split('---',2)[1] if t.startswith('---') else ''
    s=re.search(r'^series:\s*(\S+)',fm,re.M)
    if s and s.group(1)==key: posts.append(f)
    if ov and '/'+os.path.basename(f)[11:-3]+'.html'==ov: ovf=f

def nocode(t):
    out=[];inf=False
    for ln in t.split('\n'):
        if ln.strip().startswith('```'): inf=not inf; out.append(''); continue
        out.append('' if inf else ln)
    return '\n'.join(out)

PAT=re.compile(r'第\s*[0-9一二三四五六七八九十]+(\s*[、及和至到]\s*[0-9一二三四五六七八九十]+)*\s*篇')
cnt=collections.Counter()
for f in ([ovf] if ovf else [])+posts:
    isov=(f==ovf); isrec='series-recap' in f
    where0='总纲' if isov else ('总结' if isrec else '正文')
    t=nocode(open(f,encoding='utf-8').read())
    for i,ln in enumerate(t.split('\n'),1):
        for m in PAT.finditer(ln):
            s,e=m.span()
            lab=re.search(r'\[[^\]]*'+re.escape(m.group(0))+r'[^\]]*\]\(',ln[max(0,s-60):e+90])
            where=('链接文字' if lab else (where0+('表内' if ln.startswith('|') else '行文')))
            cnt[where]+=1
            if only and where!=only: continue
            if countonly: continue
            print(f"{os.path.basename(f)[11:-3]}:{i}  [{where}]")
            print(f"    …{ln[max(0,s-60):e+70]}…")
print('--- 分类计数 ---', dict(cnt), '合计', sum(cnt.values()), file=sys.stderr)
