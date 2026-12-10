#!/usr/bin/env python3
"""打印全站系列的「序号 → 标题 / 短标题 / URL」索引，供跨系列坐标改写时查表。

用法：
  series-index.py                 # 全部系列
  series-index.py <key> [<key>…]  # 指定系列
  series-index.py --name 预训练    # 按 series.yml 的 name 模糊找 key
短标题 = 标题里「）：」之后的那一段（去掉「——」后的副标题）。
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
    return t.split("——", 1)[0].strip()


def load():
    names, overviews = {}, {}
    key = None
    for line in open(os.path.join(ROOT, "_data/series.yml")):
        m = re.match(r"^([a-z0-9-]+):\s*$", line)
        if m:
            key = m.group(1)
            continue
        m = re.match(r"^\s+name:\s*(.*)$", line)
        if m and key:
            names[key] = m.group(1).strip().strip("\"'")
        m = re.match(r"^\s+overview:\s*(.*)$", line)
        if m and key:
            overviews[key] = m.group(1).strip().strip("\"'")

    members = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "_posts/*.md"))):
        s = open(f).read()
        fm = front_matter(s)
        k = fm.get("series")
        if not k:
            continue
        slug = re.sub(r"^\d{4}-\d{2}-\d{2}-", "", os.path.basename(f))[:-3]
        members.setdefault(k, []).append(
            (os.path.basename(f)[:10], fm.get("date", ""), fm.get("title", ""), "/" + slug + ".html")
        )
    for k in members:
        members[k].sort(key=lambda r: (r[0], r[1]))
    return names, overviews, members


def main():
    names, overviews, members = load()
    args = sys.argv[1:]
    if args and args[0] == "--name":
        q = args[1]
        for k, n in names.items():
            if q in n:
                print(f"{k}\t{n}")
        return
    keys = args or sorted(members)
    for k in keys:
        print(f"\n## {k} — {names.get(k, '?')}   总纲 {overviews.get(k, '-')}")
        for i, (_, _, title, url) in enumerate(members.get(k, []), 1):
            print(f"  {i:>2}  {short_title(title)!r:<52} {url}")
            print(f"      {title}")


if __name__ == "__main__":
    main()
