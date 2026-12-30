#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Old versions of posts: save one before a large rewrite, bring one back, take a post offline.
Rendering: _plugins/versions.rb (/versions/, /versions/<slug>/<date>/compare.html).

    tools/versions.py save <slug> --note "为什么换掉" [--ref REF] [--of slug,slug]
    tools/versions.py retire <slug> --note "…"     # save, then remove the post
    tools/versions.py restore <slug>/<date>         # today's text is saved first
    tools/versions.py list
    tools/versions.py check                         # what check.sh / CI run
    tools/versions.py sync                          # fix what check reports

save     reads the post from a commit (default HEAD), so uncommitted edits are not in it.
         The date is the day (Beijing) of the last commit that changed the post. --of names
         today's posts that replaced it, when it was split, merged or renamed.
Figures  a snapshot refers to /img/... as the post did. Once such a file is edited or
         deleted, `sync` puts the old one in img/versions/<slug>/<date>/ (from git), and the
         site serves that copy. Run it after changing figures, in the same commit.
"""
import argparse
import datetime
import json
import os
import hashlib
import re
import subprocess
import sys

ROOT = os.environ.get('BLOG_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = re.compile(r'/img/(?!versions/)([^\s()"\'<>?#]+\.\w+)')
ANIM = re.compile(r'include\s+anim\.html\s+name="([^"]+)"')
KEYS = ('version_of', 'version_slug', 'version_date', 'version_commit', 'version_source', 'version_note')


def git(*args, text=True, check=True):
    r = subprocess.run(['git', '-c', 'core.quotepath=off'] + list(args), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode:
        if not check:
            return None
        sys.exit('git %s: %s' % (' '.join(args), r.stderr.decode('utf-8', 'replace').strip()))
    return r.stdout.decode('utf-8') if text else r.stdout


def path(*parts):
    return os.path.join(ROOT, *parts)


def read(rel):
    with open(path(rel), encoding='utf-8') as f:
        return f.read()


def write(rel, data):
    os.makedirs(os.path.dirname(path(rel)), exist_ok=True)
    with open(path(rel), 'wb') as f:
        f.write(data if isinstance(data, bytes) else data.encode('utf-8'))


def slug_of(rel):
    return re.sub(r'^\d{4}-\d{2}-\d{2}-|\.(?:md|markdown)$', '', os.path.basename(rel))


def current_post(slug):
    for name in sorted(os.listdir(path('_posts'))):
        if name.endswith(('.md', '.markdown')) and slug_of(name) == slug:
            return '_posts/' + name
    return None


def post_at(ref, slug):
    hits = [p for p in git('ls-tree', '-r', '--name-only', ref, '--', '_posts').splitlines() if slug_of(p) == slug]
    if len(hits) != 1:
        sys.exit('%s: %d posts named %s' % (ref, len(hits), slug))
    return hits[0]


def snapshots():
    base = path('_versions')
    out = []
    for d in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        if os.path.isdir(os.path.join(base, d)):
            out += ['_versions/%s/%s' % (d, n) for n in sorted(os.listdir(os.path.join(base, d))) if n.endswith('.md')]
    return out


def meta(text):
    """The version_* keys of a snapshot (written by save, one JSON value per line)."""
    return {k: json.loads(v) for k, v in re.findall(r'^(version_\w+): (.*)$', text.split('\n---', 1)[0], re.M)}


def strip_meta(text):
    head, sep, body = text.partition('\n---')
    return '\n'.join(l for l in head.split('\n') if not l.startswith(KEYS)) + sep + body


def figures(text):
    """Paths under img/ used by a post, step tables of animations included."""
    refs = {m.rstrip('.') for m in IMG.findall(text)}
    for name in ANIM.findall(text):
        refs |= {'in-post/%s.svg' % name, 'in-post/%s.steps.json' % name}
    return sorted(refs)


def blob(ref, rel):
    return git('show', '%s:%s' % (ref, rel), text=False, check=False)


def object_ids(specs):
    """{spec: object id, None when missing} for `<commit>` / `<commit>:<path>` specs, in one git call."""
    specs = sorted(set(specs))
    r = subprocess.run(['git', 'cat-file', '--batch-check=%(objectname)'], cwd=ROOT, stdout=subprocess.PIPE, check=True,
                       input=''.join(s + '\n' for s in specs).encode('utf-8'))
    lines = r.stdout.decode('utf-8').splitlines()
    assert len(lines) == len(specs)
    return {s: None if l.endswith(' missing') else l for s, l in zip(specs, lines)}


def figure_ids(items):
    """object_ids of every figure the snapshots use, and of their commits."""
    specs = []
    for s in items:
        text = read(s)
        ref = meta(text)['version_commit']
        specs += [ref] + ['%s:img/%s' % (ref, rel) for rel in figures(text)]
    return object_ids(specs)


def stale_figures(snapshot, ids):
    """[(path under img/, copy to write, old bytes)]: changed or gone since, and not saved yet."""
    text = read(snapshot)
    m = meta(text)
    folder = 'img/versions/' + snapshot[len('_versions/'):-len('.md')]
    out = []
    for rel in figures(text):
        copy = '%s/%s' % (folder, rel)
        if os.path.exists(path(copy)):
            continue
        old = ids['%s:img/%s' % (m['version_commit'], rel)]
        if old is None:
            continue  # an example path in the text, or already broken then
        now = path('img', rel)
        if os.path.isfile(now):
            with open(now, 'rb') as f:
                data = f.read()
            if hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest() == old:
                continue
        out.append((rel, copy, blob(m['version_commit'], 'img/' + rel)))
    return out


def sync(items):
    n = 0
    ids = figure_ids(items)
    for s in items:
        for _, copy, old in stale_figures(s, ids):
            write(copy, old)
            print('  +', copy)
            n += 1
    return n


def save(slug, ref='HEAD', note='', of=None):
    src = post_at(ref, slug)
    text = git('show', '%s:%s' % (ref, src))
    if not text.startswith('---\n'):
        sys.exit('%s has no front matter' % src)
    last = git('log', '-1', '--format=%H %ct', ref, '--', src).split()
    tz = datetime.timezone(datetime.timedelta(hours=8))
    day = datetime.datetime.fromtimestamp(int(last[1]), tz).strftime('%Y-%m-%d')
    commit = git('rev-parse', ref + '^{commit}').strip()
    name, n = day, 2
    while os.path.exists(path('_versions', slug, name + '.md')):
        rel = '_versions/%s/%s.md' % (slug, name)
        if strip_meta(read(rel)) == text:
            print('already saved:', rel)
            return rel
        name, n = '%s-%d' % (day, n), n + 1
    values = ([slug] if of is None else of, slug, name, commit, src, note)
    head = ''.join('%s: %s\n' % (k, json.dumps(v, ensure_ascii=False)) for k, v in zip(KEYS, values))
    rel = '_versions/%s/%s.md' % (slug, name)
    write(rel, '---\n' + head + text[4:])
    print('saved', rel)
    sync([rel])
    return rel


def unsaved(rel):
    return bool(git('status', '--porcelain', '--', rel).strip())


def restore(name):
    snap = '_versions/%s.md' % re.sub(r'\.(?:md|html)$', '', name)
    if not os.path.exists(path(snap)):
        sys.exit('no such version: %s (tools/versions.py list)' % name)
    text = read(snap)
    m = meta(text)
    target = current_post(m['version_slug'])
    if target:
        if unsaved(target):
            sys.exit('%s has uncommitted changes: commit them first, so they can be saved' % target)
        save(m['version_slug'], note='恢复 %s 的旧版前的版本' % m['version_date'])
    else:
        target = m['version_source']
    out = strip_meta(text)
    folder = 'img/versions/' + snap[len('_versions/'):-len('.md')]
    for rel in figures(out):
        copy = '%s/%s' % (folder, rel)
        if not os.path.exists(path(copy)):
            continue
        with open(path(copy), 'rb') as f:
            old = f.read()
        if not os.path.exists(path('img', rel)):
            write('img/' + rel, old)
            continue
        with open(path('img', rel), 'rb') as f:
            if f.read() != old:  # edited since: other posts may use the new one
                out = out.replace('/img/' + rel, '/' + copy)
    write(target, out)
    print('restored', target)
    if m['version_of'] != [m['version_slug']]:
        print('note: it had been replaced by %s; those posts are unchanged' % (', '.join(m['version_of']) or 'nothing'))


def retire(slug, note):
    src = current_post(slug)
    if not src:
        sys.exit('no such post: ' + slug)
    if unsaved(src):
        sys.exit('%s has uncommitted changes: commit them first' % src)
    save(slug, note=note, of=[])
    os.remove(path(src))
    print('removed', src)
    links = git('grep', '-lF', '/%s.html' % slug, '--', '_posts', 'slides', '_data', 'moments', check=False)
    if links:
        print('still linked from:\n  ' + links.strip().replace('\n', '\n  '))


def check():
    bad = 0
    ids = figure_ids(snapshots())
    for s in snapshots():
        m = meta(read(s))
        if ids[m['version_commit']] is None:
            print('%s: commit %s is not in this clone' % (s, m['version_commit'][:8]))
            bad += 1
            continue
        for slug in m['version_of']:
            if not current_post(slug):
                print('%s: version_of names %s, which is not a post any more' % (s, slug))
                bad += 1
        for rel, _, _ in stale_figures(s, ids):
            print('%s: img/%s was changed or removed since' % (s, rel))
            bad += 1
    print('%d snapshots, %d problems%s' % (len(snapshots()), bad, ' (figures: tools/versions.py sync)' if bad else ''))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd')
    sp.required = True
    p = sp.add_parser('save')
    p.add_argument('slug')
    p.add_argument('--note', required=True)
    p.add_argument('--ref', default='HEAD')
    p.add_argument('--of')
    p = sp.add_parser('retire')
    p.add_argument('slug')
    p.add_argument('--note', required=True)
    p = sp.add_parser('restore')
    p.add_argument('version')
    for c in ('list', 'check', 'sync'):
        sp.add_parser(c)
    a = ap.parse_args()
    if a.cmd == 'save':
        save(a.slug, a.ref, a.note, a.of.split(',') if a.of else None)
    elif a.cmd == 'retire':
        retire(a.slug, a.note)
    elif a.cmd == 'restore':
        restore(a.version)
    elif a.cmd == 'list':
        for s in snapshots():
            m = meta(read(s))
            print('%-70s → %s  %s' % (s[len('_versions/'):-3], ','.join(m['version_of']) or '(下线)', m['version_note']))
    elif a.cmd == 'sync':
        print('%d figures saved' % sync(snapshots()))
    else:
        sys.exit(1 if check() else 0)


if __name__ == '__main__':
    main()
