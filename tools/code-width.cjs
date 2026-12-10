// usage: node tools/code-width.cjs <url>  — 列出页面里每个代码块的可视宽度(client)与内容宽度(scroll)，scroll > client 即出现横向滚动条
// Env: CDP (default http://localhost:9222). Needs `ws` (repo devDependency) and a CDP Chrome.
let WebSocket; try { WebSocket = require('ws'); } catch { WebSocket = require(require('os').homedir() + '/.claude/skills/browser/node_modules/ws'); }
const CDP = new URL(process.env.CDP || 'http://localhost:9222');
const http = require('http');
const url = process.argv[2];
function j(m, p) { return new Promise((res, rej) => { const r = http.request({ host: CDP.hostname, port: CDP.port, path: p, method: m }, s => { let d = ''; s.on('data', c => d += c); s.on('end', () => { try { res(JSON.parse(d)); } catch (e) { res(null); } }); }); r.on('error', rej); r.end(); }); }
(async () => {
  const tab = await j('PUT', '/json/new?about:blank');
  const ws = new WebSocket(tab.webSocketDebuggerUrl, { perMessageDeflate: false });
  await new Promise(r => ws.on('open', r));
  let id = 0; const pend = {};
  ws.on('message', m => { const x = JSON.parse(m); if (x.id && pend[x.id]) { pend[x.id](x); delete pend[x.id]; } });
  const send = (method, params = {}) => new Promise(r => { const i = ++id; pend[i] = r; ws.send(JSON.stringify({ id: i, method, params })); });
  await send('Network.enable'); await send('Network.setBypassServiceWorker', { bypass: true }); await send('Network.setCacheDisabled', { cacheDisabled: true });
  await send('Emulation.setDeviceMetricsOverride', { width: 1360, height: 1000, deviceScaleFactor: 1, mobile: false });
  await send('Page.enable'); await send('Page.navigate', { url });
  await new Promise(r => setTimeout(r, 6000));
  const expr = `(() => [...document.querySelectorAll('.post-container pre')].filter(p => !p.closest('.mermaid')).map(pre => {
    const code = pre.querySelector('code') || pre; const cs = getComputedStyle(code);
    const c = document.createElement('canvas').getContext('2d'); c.font = cs.fontSize + ' ' + cs.fontFamily;
    const ascii = c.measureText('x'.repeat(100)).width / 100, cjk = c.measureText('汉'.repeat(100)).width / 100;
    const line = pre.querySelector('.line'); const pad = line ? line.getBoundingClientRect().left - pre.getBoundingClientRect().left : 0;
    return { title: (pre.closest('.code-block')?.querySelector('.fig-title')?.textContent || '').slice(0, 14), client: pre.clientWidth, scroll: pre.scrollWidth, ascii: +ascii.toFixed(2), cjk: +cjk.toFixed(2), gutter: Math.round(parseFloat(getComputedStyle(pre).paddingLeft)) };
  }))()`;
  const res = await send('Runtime.evaluate', { expression: expr, returnByValue: true });
  for (const r of res.result.result.value) console.log(JSON.stringify(r));
  ws.close(); await j('PUT', '/json/close/' + tab.id);
})();
