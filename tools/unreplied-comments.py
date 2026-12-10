#!/usr/bin/env python3
"""List top-level Discussion comments with no replies (recently updated discussions).
usage: unreplied-comments.py [N discussions=30]  -> JSON on stdout"""
import json, subprocess, sys
n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
q = '''query($n:Int!){repository(owner:"arganzheng",name:"arganzheng.github.com"){
 discussions(first:$n,orderBy:{field:UPDATED_AT,direction:DESC}){nodes{number title
  comments(last:100){nodes{id url createdAt body author{login} replies(first:1){totalCount}}}}}}}'''
r = subprocess.run(['gh','api','graphql','-f','query='+q,'-F','n=%d'%n],capture_output=True,text=True)
if r.returncode: sys.exit(r.stderr)
out=[]
for d in json.loads(r.stdout)['data']['repository']['discussions']['nodes']:
    for c in d['comments']['nodes']:
        if c['replies']['totalCount']==0:
            out.append(dict(disc=d['number'],title=d['title'],id=c['id'],url=c['url'],at=c['createdAt'],body=c['body']))
out.sort(key=lambda x:x['at'])
print(json.dumps(out,ensure_ascii=False,indent=1))
