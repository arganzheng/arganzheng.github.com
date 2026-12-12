// 统计每个页面里「边标签挨着或压着分组（subgraph）标题」的处数：两者上下间距小于 4 px 且左右重叠即算一处。
// 用来验证 _includes/rich-content.html 的 clearClusterTitles()：改 Mermaid 渲染前后各跑一次比总数。
// usage: SITE=http://localhost:4000 node tools/mermaid-title-overlap.cjs <post-slug | slides/<key>> [...]
// 每页一行「<slug> <处数> [图注] 标题 ⟂ 标签; …」，最后一行 TOTAL；-1 表示 40 秒内 Mermaid 没渲染完。
// Env: SITE (default http://localhost:4000), CDP (default http://localhost:9222). Needs `ws` (repo devDependency).
let WebSocket; try { WebSocket = require('ws'); } catch { WebSocket = require(require('os').homedir() + '/.claude/skills/browser/node_modules/ws'); }
const http = require('http');
const SITE = (process.env.SITE || 'http://localhost:4000').replace(/\/$/, '');
const CDP = new URL(process.env.CDP || 'http://localhost:9222');
const j = (m, p) => new Promise((res, rej) => { const r = http.request({ host: CDP.hostname, port: CDP.port, path: p, method: m }, s => { let d = ''; s.on('data', c => d += c); s.on('end', () => { try { res(JSON.parse(d)); } catch { res(d); } }); }); r.on('error', rej); r.end(); });
const EXPR = `(() => {
  const secs=[...document.querySelectorAll(".reveal .slides section")]; secs.forEach(s=>{ s.style.display="block"; });
  if (document.querySelector('pre code.language-mermaid, div.language-mermaid pre')) return null;
  const out=[];
  document.querySelectorAll('.mermaid svg').forEach(svg=>{ const m=svg.closest('.mermaid'); const nx=m&&m.nextElementSibling; const cap=(m&&m.querySelector('.post-figcaption .fig-title'))||(nx&&nx.classList.contains('post-figcaption')&&nx.querySelector('.fig-title'))||(m&&m.parentElement&&m.parentElement.parentElement&&m.parentElement.parentElement.querySelector('.post-figcaption .fig-title')); const capt=cap?cap.textContent.trim().slice(0,30):'';
    const labs=[...svg.querySelectorAll('g.edgeLabel')].map(g=>[g,g.getBoundingClientRect()]).filter(([g,r])=>r.width>1&&r.height>1);
    svg.querySelectorAll('.cluster-label').forEach(t=>{ const a=t.getBoundingClientRect(); if(a.width<1) return;
      labs.forEach(([g,b])=>{ if(a.left<b.right-1&&b.left<a.right-1&&a.top<b.bottom+4&&b.top<a.bottom+4) out.push('['+capt+'] '+t.textContent.trim().slice(0,14)+' ⟂ '+g.textContent.trim().slice(0,14)); }); });
  });
  return out;
})()`;
(async () => {
  let total = 0;
  for (const slug of process.argv.slice(2)) {
    const url = SITE + '/' + (slug.startsWith('slides/') ? slug + '/' : slug + '.html');
    const t = await j('PUT', '/json/new?' + encodeURIComponent(url));
    const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise(r => ws.on('open', r));
    let id = 0; const call = (method, params) => new Promise(r => { const i = ++id; const h = m => { const d = JSON.parse(m); if (d.id === i) { ws.off('message', h); r(d.result); } }; ws.on('message', h); ws.send(JSON.stringify({ id: i, method, params })); });
    let res = null;
    for (let k = 0; k < 40 && res === null; k++) {
      await new Promise(r => setTimeout(r, 1000));
      const v = await call('Runtime.evaluate', { expression: EXPR, returnByValue: true });
      res = v && v.result ? v.result.value : null;
      if (res && k < 4) res = (k >= 3) ? res : null; // give the fonts / re-render pass a few seconds
    }
    ws.close(); await j('GET', '/json/close/' + t.id);
    const n = res ? res.length : -1; if (n > 0) total += n;
    console.log(slug, n, n > 0 ? res.join('; ') : '');
  }
  console.log('TOTAL', total);
})();
