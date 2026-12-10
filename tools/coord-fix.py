#!/usr/bin/env python3
"""把系列总纲 / 系列总结里的「第 N 篇」**指代**改写成带链接的文章标题。

口径（与 2026-11 的 Infra 地图各系列保持一致）：
  指代    —— 句中引用另一篇：「所以第三篇的 D」「见第四篇」「（第一篇）」 → 改
  枚举标签 —— 行首/列首的枚举轴：「### 3. 第三篇：模板」「0. 第一篇：…」 → 留
             （序号在这里承载「阅读顺序第几个」这个信息，换标题反而丢信息）
  表内    —— 第一列是行的身份 → 留；中间列 / 末列是出处指代列 → 改

用法：
  coord-fix.py <series-key>            # 只打印建议，不写文件
  coord-fix.py <series-key> --apply    # 写回
  coord-fix.py <series-key> --manual   # 只列需要人工处理的（区间、跨系列等）
"""
import glob, os, re, sys

def blog_root():
    """BLOG_ROOT env, else the current dir if it is a blog checkout, else the repo holding this script."""
    if os.environ.get("BLOG_ROOT"):
        return os.environ["BLOG_ROOT"]
    if os.path.exists(os.path.join(os.getcwd(), "_data/series.yml")):
        return os.getcwd()
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


ROOT = blog_root()

CN = "零一二三四五六七八九十"

def cn2int(s):
    s = s.strip()
    if re.fullmatch(r"\d+", s):
        return int(s)
    if s == "十":
        return 10
    if s.startswith("十"):
        return 10 + CN.index(s[1])
    if "十" in s:
        a, b = s.split("十")
        return CN.index(a) * 10 + (CN.index(b) if b else 0)
    return CN.index(s) if s in CN else None

def front_matter(text):
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    d = {}
    if m:
        for line in m.group(1).split("\n"):
            mm = re.match(r"^([a-z_]+):\s*(.*)$", line)
            if mm:
                d[mm.group(1)] = mm.group(2).strip().strip("\"'")
    return d

def short_title(title):
    t = title.split("）：", 1)[-1] if "）：" in title else title
    t = t.split("——", 1)[0].strip()
    if "：" in t:
        t = t.split("：", 1)[0].strip()
    return t

def all_overviews():
    out = {}
    k = None
    for line in open(os.path.join(ROOT, "_data/series.yml")):
        m = re.match(r"^([a-z0-9-]+):\s*$", line)
        if m:
            k = m.group(1)
            continue
        m = re.match(r"^\s+overview:\s*(.*)$", line)
        if m and k:
            out[k] = m.group(1).strip().strip("\"'")
    return out


def load(key):
    overview = None
    k = None
    for line in open(os.path.join(ROOT, "_data/series.yml")):
        m = re.match(r"^([a-z0-9-]+):\s*$", line)
        if m:
            k = m.group(1)
            continue
        m = re.match(r"^\s+overview:\s*(.*)$", line)
        if m and k == key:
            overview = m.group(1).strip().strip("\"'")
    body, recap, ovfile = [], None, None
    for f in sorted(glob.glob(os.path.join(ROOT, "_posts/*.md"))):
        fm = front_matter(open(f).read())
        slug = re.sub(r"^\d{4}-\d{2}-\d{2}-", "", os.path.basename(f))[:-3]
        url = "/" + slug + ".html"
        if url == overview:
            ovfile = f
        if fm.get("series") != key:
            continue
        rec = "series-recap" in f
        row = (os.path.basename(f)[:10], fm.get("date", ""), fm.get("title", ""), url, f)
        if rec:
            recap = row
        else:
            body.append(row)
    body.sort(key=lambda r: (r[0], r[1]))
    idx = {i: (short_title(t), u) for i, (_, _, t, u, _) in enumerate(body, 1)}
    return ovfile, (recap[4] if recap else None), idx

# 「第三篇」「第 01 篇」「第三、四篇」「第二到五篇」
PAT = re.compile(r"第\s*([0-9一二三四五六七八九十]+(?:\s*[、及和]\s*[0-9一二三四五六七八九十]+)*)\s*篇")
RANGE = re.compile(r"第\s*[0-9一二三四五六七八九十]+\s*[至到\-–~]\s*[0-9一二三四五六七八九十]+\s*篇")
LEAD = re.compile(r"^(?:#{2,4}\s*)?(?:[-*]\s*)?(?:\d+[.、]\s*)?(?:\*\*)?(?:[-*]\s*)?$")

def link(i, idx):
    t, u = idx[i]
    return f"[《{t}》]({u})"

def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    key = sys.argv[1]
    apply_ = "--apply" in sys.argv
    manual_only = "--manual" in sys.argv
    ovfile, recfile, idx = load(key)
    others = [u for k2, u in all_overviews().items() if k2 != key]
    if not idx:
        sys.exit(f"系列 {key} 没有正文篇目")
    n_conv = n_keep = n_manual = 0
    for f, kind in [(ovfile, "总纲"), (recfile, "总结")]:
        if not f:
            continue
        lines = open(f).read().split("\n")
        inf = False
        changed = False
        for li, ln in enumerate(lines):
            if ln.strip().startswith("```"):
                inf = not inf
                continue
            if inf:
                continue
            if any(u in ln for u in others):
                c = len(PAT.findall(ln))
                if c:
                    n_manual += c
                    if manual_only:
                        print(f"MANUAL {os.path.basename(f)}:{li+1} 行内提到别的系列  {ln.strip()[:100]}")
                continue
            tbl = ln.lstrip().startswith("|")
            col0 = False
            if tbl:
                cells = ln.strip().strip("|").split("|")
            out = ln
            # 从右往左替换，位置才不串
            for m in reversed(list(PAT.finditer(ln))):
                s0, e0 = m.span()
                ctx = ln[max(0, s0 - 70):e0 + 100]
                if re.search(r"\[[^\]]*" + re.escape(m.group(0)) + r"[^\]]*\]\(", ctx):
                    continue  # 已经是链接文字
                if RANGE.search(ln[max(0, s0 - 4):e0 + 4]) or re.search(r"第\s*[0-9一二三四五六七八九十]+\s*(?:[至到]|[-–~])\s*$", ln[max(0, s0 - 10):s0]):
                    n_manual += 1
                    if manual_only:
                        print(f"MANUAL {os.path.basename(f)}:{li+1}  {ln.strip()[:120]}")
                    continue
                if tbl:
                    which = next((j for j, c in enumerate(cells) if m.group(0) in c), -1)
                    if which == 0:
                        n_keep += 1
                        continue
                elif LEAD.match(ln[:s0]):
                    n_keep += 1
                    continue
                # 守卫：紧跟在别的系列名 / 链接后面的「第 N 篇」指的是那个系列
                pre40 = ln[max(0, s0 - 40):s0]
                if (re.search(r"\)\s*$", pre40) or re.search(r"》\s*$", pre40)
                        or re.search(r"(?<!本)系列(?:的)?\s*$", pre40)):
                    n_manual += 1
                    if manual_only:
                        print(f"MANUAL {os.path.basename(f)}:{li+1} 疑似跨系列 {m.group(0)}  {ln.strip()[:100]}")
                    continue
                nums = [cn2int(x) for x in re.split(r"[、及和]", m.group(1))]
                if any(x is None or x not in idx for x in nums):
                    n_manual += 1
                    if manual_only:
                        print(f"MANUAL {os.path.basename(f)}:{li+1} 序号越界 {m.group(0)}  {ln.strip()[:90]}")
                    continue
                parts = [link(x, idx) for x in nums]
                rep = parts[0] if len(parts) == 1 else "、".join(parts[:-1]) + "与" + parts[-1]
                if re.search(r"系列$", ln[:s0]):
                    rep = "的" + rep
                out = out[:s0] + rep + out[e0:]
                n_conv += 1
                if not manual_only:
                    print(f"{os.path.basename(f)}:{li+1}")
                    print(f"  - {ln.strip()[:150]}")
                    print(f"  + {out.strip()[:200]}")
            if out != ln:
                lines[li] = out
                changed = True
        if apply_ and changed:
            open(f, "w").write("\n".join(lines))
    print(f"--- {key}: 改 {n_conv} / 留 {n_keep} / 人工 {n_manual}", file=sys.stderr)

if __name__ == "__main__":
    main()
