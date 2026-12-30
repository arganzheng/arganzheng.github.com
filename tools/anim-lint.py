#!/usr/bin/env python3
"""Static check of step-through animations (js/anim.js).

    tools/anim-lint.py            # every img/in-post/*.steps.json
    tools/anim-lint.py <file>…    # only these step tables

For each <name>.steps.json: <name>.svg exists next to it; every id a step shows / moves from
exists in the svg; no id is shown by two steps; `move` / `merge` / `fx` ids are among that step's
`show`;
every step has a caption; a post or deck uses it via `{% include anim.html name="<name>" %}`.
The headless pass (each step really draws) is `node tools/check-render.cjs <slug>`.
"""
import glob, json, os, re, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def used_names():
    """Every animation a post or deck includes (one pass over the files, shared by all step tables)."""
    names = set()
    for f in glob.glob(os.path.join(ROOT, '_posts', '*.md')) + glob.glob(os.path.join(ROOT, 'slides', '*.md')):
        with open(f, encoding='utf-8') as fh:
            t = fh.read()
        if 'anim.html' in t:
            names.update(re.findall(r'include anim\.html[^%]*name="([^"]+)"', t))
    return names


def lint(path, used):
    errs = []
    svg = path[:-len('.steps.json')] + '.svg'
    name = os.path.basename(svg)[:-4]
    if not os.path.exists(svg):
        return [f'{svg} is missing']
    ids = set(re.findall(r'\bid="([^"]+)"', open(svg, encoding='utf-8').read()))
    try:
        steps = json.load(open(path, encoding='utf-8')).get('steps') or []
    except ValueError as e:
        return [f'not valid JSON: {e}']
    if not steps:
        errs.append('no steps')
    seen = {}
    for n, s in enumerate(steps, 1):
        if not (s.get('caption') or '').strip():
            errs.append(f'step {n}: no caption')
        show = s.get('show') or []
        if not show:
            errs.append(f'step {n}: shows nothing')
        for i in show:
            if i not in ids:
                errs.append(f'step {n}: id "{i}" is not in {os.path.basename(svg)}')
            if i in seen:
                errs.append(f'step {n}: id "{i}" is already shown by step {seen[i]}')
            seen[i] = n
        for i, src in (s.get('move') or {}).items():
            if i not in show:
                errs.append(f'step {n}: move "{i}" is not in this step\'s show')
            if src not in ids:
                errs.append(f'step {n}: move source "{src}" is not in {os.path.basename(svg)}')
            elif seen.get(src, 0) >= n:
                errs.append(f'step {n}: move source "{src}" is not visible before this step')
        for i, srcs in (s.get('merge') or {}).items():
            if i not in show:
                errs.append(f'step {n}: merge "{i}" is not in this step\'s show')
            for src in srcs:
                if src not in ids:
                    errs.append(f'step {n}: merge source "{src}" is not in {os.path.basename(svg)}')
                elif seen.get(src, 0) >= n:
                    errs.append(f'step {n}: merge source "{src}" is not visible before this step')
        for i in s.get('fx') or []:
            if i not in show:
                errs.append(f'step {n}: fx "{i}" is not in this step\'s show')
    if name not in used:
        errs.append(f'no post or deck includes anim.html name="{name}"')
    return errs


def main():
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, 'img', 'in-post', '*.steps.json')))
    bad = 0
    used = used_names()
    for f in files:
        for e in lint(f, used):
            bad += 1
            print(f'{os.path.relpath(f, ROOT)}: {e}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
