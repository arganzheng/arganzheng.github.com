// usage: node tools/mermaid-list-lint.cjs <file.md> [...]  — 用 rich-content.html 的 TITLE_RE / LABEL_RE / ITEM_RE 找出写了「• 」却不会被排成列表的方框
const fs=require('fs');const src=fs.readFileSync(require('path').join(__dirname,'..','_includes','rich-content.html'),'utf8');
const g=n=>eval(src.match(new RegExp('var '+n+' = (/.*/[a-z]*);'))[1]);
const T=g('TITLE_RE'),L=g('LABEL_RE'),I=g('ITEM_RE');let bad=0,n=0;
for(const f of process.argv.slice(2)){const s=fs.readFileSync(f,'utf8');let k=0;
 for(const m of s.matchAll(/```mermaid\n([\s\S]*?)```/g)){k++;const b=m[1];if(!/^\s*(flowchart|graph)\b/m.test(b))continue;
  let o=b.replace(T,(x,a,t)=>a+"<span class='mmd-title'>"+t+"</span>");
  o=o.replace(L,(x,open,body,close)=>{let head='',rest=body;const t=body.match(/^<span class='mmd-title'>[\s\S]*?<\/span>/);if(t){head=t[0];rest=body.slice(head.length)}
   const ls=rest.split(/<br\s*\/?>/);let i=0;while(i<ls.length&&!I.test(ls[i]))i++;if(i===ls.length)return x;const it=ls.slice(i);if(!it.every(l=>I.test(l)))return x;n+=it.length;
   return open+head+ls.slice(0,i).join('<br/>')+"<span class='mmd-list'>"+it.map(l=>"<span class='mmd-li'>"+l.trim().replace('•','@')+"</span>").join('')+'</span>'+close});
  for(const l of o.split('\n')) if(/(^|[^@])•\s/.test(l)&&!/^\s*%%/.test(l)){bad++;console.log(f.split('/').pop().slice(0,60),'图块'+k,l.trim().slice(0,150))}
 }}
console.log('lists ok items:',n,'bad lines:',bad);
