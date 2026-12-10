#!/usr/bin/env python3
"""把博客系列文章里「第 N 篇」这类坐标式引用改写成带链接的文章标题。

AGENTS.md 的规则：系列内互指要写文章标题 + 链接，不写「第四篇」/「（04）」。
这个脚本按 series key 收集成员文章，建立「序号 → (短标题, URL)」映射，然后在
指定文件里替换。

用法：
  series-coords.py --series diffusion-inference-infra --list
  series-coords.py --series <key> --dry-run _posts/xxx.md
  series-coords.py --series <key> --apply [--once-per-section] _posts/xxx.md ...

规则与保护：
  * 跳过 front matter 与所有围栏代码块（Mermaid 标签里放不了链接，手工处理）；
  * 「第三到第六篇」「第一、二、八篇」这类复合序号不动，只报告出来；
  * 前文 30 字内出现别的系列名 / 「地图」/ 书名号的，当成跨系列引用不动，报告出来
    （「《RL 后训练基础设施》第一篇」不能改写成本系列的标题）；
  * 已经是链接的（本行含 `[第`）不动；
  * --once-per-section：每个 ### 小节只链接首次出现，其后写成纯《短标题》。
短标题 = 标题里「）：」之后、「——」之前的那一段，可用 --short N=标题 覆盖。
"""
import argparse, os, re, sys

CN = "一二三四五六七八九十"
CN2NUM = {c: i + 1 for i, c in enumerate(CN)}
def blog_root():
    """BLOG_ROOT env, else the current dir if it is a blog checkout, else the repo holding this script."""
    if os.environ.get("BLOG_ROOT"):
        return os.environ["BLOG_ROOT"]
    if os.path.exists(os.path.join(os.getcwd(), "_data/series.yml")):
        return os.getcwd()
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


ROOT = blog_root()


def cn_to_int(s):
    s = s.strip()
    if s.isdigit():
        return int(s)
    if s == "十":
        return 10
    if s.startswith("十"):
        return 10 + CN2NUM[s[1]]
    if len(s) == 2 and s[1] == "十":
        return CN2NUM[s[0]] * 10
    if len(s) == 3 and s[1] == "十":
        return CN2NUM[s[0]] * 10 + CN2NUM[s[2]]
    return CN2NUM.get(s)


def members(series):
    """返回 [(序号, 短标题, url, 文件名)]，按日期排序。"""
    out = []
    posts = os.path.join(ROOT, "_posts")
    for name in sorted(os.listdir(posts)):
        if not name.endswith(".md"):
            continue
        path = os.path.join(posts, name)
        with open(path, encoding="utf-8") as f:
            head = f.read(2000)
        if not re.search(r"^series:\s*%s\s*$" % re.escape(series), head, re.M):
            continue
        m = re.search(r'^title:\s*"?(.+?)"?\s*$', head, re.M)
        title = m.group(1) if m else name
        short = title.split("）：", 1)[-1]
        short = re.split(r"——|，", short, 1)[0].strip()
        slug = re.sub(r"^\d{4}-\d{2}-\d{2}-", "", name)[:-3]
        out.append([title, short, "/%s.html" % slug, name])
    res = []
    for i, (title, short, url, name) in enumerate(out, 1):
        m = re.search(r"（(\d+)）", title)
        n = int(m.group(1)) if m else i
        res.append((n, short, url, name))
    return res


# 复合序号：含、或到/至
COMPOSITE = re.compile(
    r"第\s*[一二三四五六七八九十0-9]+\s*(?:[、,]\s*[一二三四五六七八九十0-9]+\s*)*"
    r"(?:[到至~-]\s*第?\s*[一二三四五六七八九十0-9]+\s*)\篇"
    r"|第\s*[一二三四五六七八九十0-9]+\s*(?:[、,]\s*[一二三四五六七八九十0-9]+\s*)+篇"
)
SINGLE = re.compile(r"(本系列)?第\s*([一二三四五六七八九十]+|[0-9]+)\s*篇")
FENCE = re.compile(r"^\s*```")
# 前文出现别的系列名 / 地图 / 书名号 → 可能是跨系列坐标，交给人工
CROSS = re.compile(r"(?<!本)系列|地图|》")


def convert(text, mapping, once_per_section=False, self_url=None):
    lines = text.split("\n")
    out = []
    in_fm = False
    in_fence = False
    seen = set()
    stats = {"linked": 0, "plain": 0, "composite": 0, "skipped": 0,
             "unknown": 0, "cross": 0}
    composites = []
    crosses = []
    for idx, line in enumerate(lines):
        if idx == 0 and line.strip() == "---":
            in_fm = True
            out.append(line)
            continue
        if in_fm:
            if line.strip() == "---":
                in_fm = False
            out.append(line)
            continue
        if FENCE.match(line):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        if line.startswith("#"):
            if once_per_section and line.startswith("###"):
                seen = set()
            out.append(line)
            continue
        if "[第" in line:
            stats["skipped"] += SINGLE.subn("", line)[1]
            out.append(line)
            continue
        for m in COMPOSITE.finditer(line):
            composites.append((idx + 1, m.group(0)))
            stats["composite"] += 1
        # 先把复合序号整体保护起来
        holes = {}
        def hide(m):
            key = "\x00%d\x00" % len(holes)
            holes[key] = m.group(0)
            return key
        line2 = COMPOSITE.sub(hide, line)

        def repl(m):
            before = line2[max(0, m.start() - 30):m.start()]
            if CROSS.search(before):
                stats["cross"] += 1
                crosses.append((idx + 1, before[-20:] + m.group(0)))
                return m.group(0)
            n = cn_to_int(m.group(2))
            if n not in mapping:
                stats["unknown"] += 1
                return m.group(0)
            short, url = mapping[n]
            if url == self_url:
                stats["skipped"] += 1
                return m.group(0)
            if once_per_section and n in seen:
                stats["plain"] += 1
                return "《%s》" % short
            seen.add(n)
            stats["linked"] += 1
            return "[《%s》](%s)" % (short, url)

        line2 = SINGLE.sub(repl, line2)
        for k, v in holes.items():
            line2 = line2.replace(k, v)
        out.append(line2)
    return "\n".join(out), stats, composites, crosses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--once-per-section", action="store_true")
    ap.add_argument("--short", action="append", default=[],
                    metavar="N=短标题", help="覆盖某一篇的短标题，可重复")
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()

    mem = members(a.series)
    mapping = {n: (short, url) for n, short, url, _ in mem}
    for ov in a.short:
        k, _, v = ov.partition("=")
        k = int(k)
        if k in mapping:
            mapping[k] = (v, mapping[k][1])
    if a.list or not a.files:
        for n in sorted(mapping):
            print("%2d  《%s》  %s" % (n, mapping[n][0], mapping[n][1]))
        return

    for f in a.files:
        path = f if os.path.isabs(f) else os.path.join(ROOT, f)
        src = open(path, encoding="utf-8").read()
        self_url = "/%s.html" % re.sub(r"^\d{4}-\d{2}-\d{2}-", "", os.path.basename(path))[:-3]
        new, stats, comps, crosses = convert(src, mapping, a.once_per_section, self_url)
        print("%-60s linked=%d plain=%d composite=%d cross=%d skipped=%d unknown=%d" % (
            os.path.basename(path), stats["linked"], stats["plain"],
            stats["composite"], stats["cross"], stats["skipped"], stats["unknown"]))
        for ln, txt in comps:
            print("    复合序号（需手工）第 %d 行：%s" % (ln, txt))
        for ln, txt in crosses:
            print("    疑似跨系列（需手工）第 %d 行：…%s" % (ln, txt))
        if a.apply and new != src:
            open(path, "w", encoding="utf-8").write(new)


if __name__ == "__main__":
    main()
