#!/usr/bin/env python3
"""Conclusion-style lint for series slide decks.

FAILs on:
  concl-prefix  a paragraph starting with 「结论」 / 「**结论**」 — the rule is
                one bare bold takeaway, no 「结论」 header.
  concl-long    a bold conclusion line longer than 40 CJK-equivalent chars
                (CJK char = 1, ASCII word ≈ 0.5, formula/code span = 1 token).
                Framing slides (主张 / 贯穿线 / 误区 / 下一步 / 误区) are exempt
                from the length rule.
  notes-unclosed  an `<aside>` (speaker notes) still open at the next `---` /
                `<!-- v -->` or at the end of the file. kramdown then closes it at
                the end of the document, and that stray `</aside>` lands in the
                last thumbnail of the landing page, closes `.deck-rail` early and
                pushes the player out of `.deck-studio` (blank player, no paging).
  notes-stray     an `</aside>` with no open `<aside>` on the same slide.

`--notes-only` runs just the two notes checks (what `tools/check.sh` runs on
every deck).

Per-post slides are `##`-headed body sections plus their `<!-- v -->` subs.
"""
import re
import sys

FRAMING = re.compile(r'主张|贯穿线|误区|下一步|回顾|自测|总览|导言|预告|蓝图')
MAXLEN = 40.0


def cjk_len(t):
    t = re.sub(r'\$\$[^$]*\$\$|\$[^$]*\$|\\\(.+?\\\)|`[^`]*`', 'F', t)
    t = re.sub(r'[*_#\[\]()!>|\\「」、，。：；？—…· ×→−≈≤≥±/]', ' ', t)
    cjk = len(re.findall(r'[一-鿿]', t))
    words = len(re.findall(r'[A-Za-z0-9][A-Za-z0-9.\-%]*', t))
    return cjk + words * 0.5


def lint_notes(lines):
    """Speaker-note `<aside>` blocks must open and close within one slide."""
    out = []
    in_code = False
    start = 0
    if lines and lines[0].strip() == '---':  # skip front matter
        start = next((k for k in range(1, len(lines)) if lines[k].strip() == '---'), 0) + 1
    open_at = None
    for i in range(start, len(lines)):
        line = lines[i]
        if line.strip().startswith('```'):
            in_code = not in_code
            continue
        if in_code:
            continue
        if line.strip() == '---' or '<!-- v -->' in line:
            if open_at is not None:
                out.append((open_at, 'notes-unclosed', 'no </aside> before the next slide (line %d)' % (i + 1)))
                open_at = None
            continue
        for m in re.finditer(r'<aside\b|</aside>', line):
            if m.group(0) == '</aside>':
                if open_at is None:
                    out.append((i + 1, 'notes-stray', '</aside> without an open <aside> on this slide'))
                open_at = None
            else:
                if open_at is not None:
                    out.append((open_at, 'notes-unclosed', 'another <aside> opens at line %d' % (i + 1)))
                open_at = i + 1
    if open_at is not None:
        out.append((open_at, 'notes-unclosed', 'no </aside> before the end of the file'))
    return out


def lint_file(path, notes_only=False):
    s = open(path, encoding='utf-8').read()
    out = lint_notes(s.split('\n'))
    if notes_only:
        return out
    heading = ''
    in_code = False
    in_notes = False
    for i, line in enumerate(s.split('\n'), 1):
        if line.strip().startswith('```'):
            in_code = not in_code
            continue
        if in_code:
            continue
        if '<aside' in line:
            in_notes = True
        if '</aside>' in line:
            in_notes = False
            continue
        if in_notes:
            continue
        m = re.match(r'^#{2,3}\s+(.*)', line)
        if m:
            heading = m.group(1)
        t = line.strip()
        bare = t.strip('*').strip()
        # 「结论」 prefix on a paragraph
        if bare.startswith('结论') and not FRAMING.search(heading):
            out.append((i, 'concl-prefix', bare[:60]))
            continue
        # fully-bold standalone line longer than the cap
        if (re.match(r'^\*\*[^*]+\*\*\s*$', t) and cjk_len(bare) > MAXLEN
                and not FRAMING.search(heading)):
            out.append((i, 'concl-long %.0f' % cjk_len(bare), bare[:60]))
    return sorted(out)


def main():
    args = sys.argv[1:]
    notes_only = '--notes-only' in args
    files = [a for a in args if a != '--notes-only']
    total = []
    for f in files:
        for i, kind, txt in lint_file(f, notes_only):
            total.append((f, i, kind, txt))
    for f, i, kind, txt in total:
        print(f"{f}:{i}: {kind}: {txt}")
    print(f"{len(total)} problem(s) in {len(files)} file(s)")
    sys.exit(1 if total else 0)


if __name__ == '__main__':
    main()
