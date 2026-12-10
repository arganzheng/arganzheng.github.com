#!/usr/bin/env python3
# usage: python3 tools/code-width-estimate.py [--limit PX] <file> [<file> ...]
# 离线估算代码行宽度：ASCII 按 8.19 px、中文按 13.6 px 计；桌面下代码块可用宽度约 847 px。
# 不带 --limit：每个文件打印最宽一行的宽度与行号；带 --limit：列出超过 PX 的行（宽度, 行号）。
# 量页面里的真实宽度用 tools/code-width.cjs。
import argparse, unicodedata


def px(s):
    return sum(13.6 if unicodedata.east_asian_width(c) in 'WF' else 8.19 for c in s)


def report(files, limit=None):
    for f in files:
        L = [(px(l.rstrip('\n')), i + 1) for i, l in enumerate(open(f, encoding='utf-8'))]
        if not L:
            continue
        m = max(L)
        if limit is None:
            print(f.split('/')[-1], round(m[0]), 'line', m[1])
        else:
            big = [(round(x), i) for x, i in L if x > limit]
            if big:
                print(f.split('/')[-1], big)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='估算代码行像素宽度')
    ap.add_argument('--limit', type=float)
    ap.add_argument('files', nargs='+')
    a = ap.parse_args()
    report(a.files, a.limit)
