// usage: node tools/svg-measure.cjs <file.svg> <out.json> → {"<class>|<text>": width} via CDP Chrome (env CDP, default http://localhost:9222)（先嵌字体再量）
let WebSocket; try { WebSocket = require('ws'); } catch { WebSocket = require(require('os').homedir() + '/.claude/skills/browser/node_modules/ws'); }
const CDP = new URL(process.env.CDP || 'http://localhost:9222');
const http = require('http'); const fs = require('fs'); const path = require('path');
function j(method, p) { return new Promise((res, rej) => { const r = http.request({ host: CDP.hostname, port: CDP.port, path: p, method }, (s) => { let d = ''; s.on('data', (c) => (d += c)); s.on('end', () => res(JSON.parse(d))); }); r.on('error', rej); r.end(); }); }
(async () => {
  const [f, out] = process.argv.slice(2);
  const tab = await j('PUT', '/json/new?about:blank');
  const ws = new WebSocket(tab.webSocketDebuggerUrl, { perMessageDeflate: false });
  await new Promise((r) => ws.on('open', r));
  let id = 0; const pend = {};
  ws.on('message', (m) => { const x = JSON.parse(m); if (x.id && pend[x.id]) { pend[x.id](x); delete pend[x.id]; } });
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; pend[i] = r; ws.send(JSON.stringify({ id: i, method, params })); });
  await send('Page.enable');
  await send('Page.navigate', { url: 'file://' + path.resolve(f) });
  await new Promise((r) => setTimeout(r, 1500));
  const r = await send('Runtime.evaluate', { expression: `JSON.stringify(Object.fromEntries([...document.querySelectorAll('text')].map(t=>[t.getAttribute('class')+'|'+t.textContent, +t.getBBox().width.toFixed(1)])))`, returnByValue: true });
  fs.writeFileSync(out, r.result.result.value);
  ws.close(); await new Promise((r) => { http.get({ host: CDP.hostname, port: CDP.port, path: '/json/close/' + tab.id }, (s) => { s.resume(); s.on('end', r); }).on('error', r); });
  console.log('wrote', out); process.exit(0);
})();
