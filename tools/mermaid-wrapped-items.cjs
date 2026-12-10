// usage: node tools/mermaid-wrapped-items.cjs <url> [...]
// 列出页面里 Mermaid 方框中换了行的列表项（.mmd-li 高度超过一行）和标题（.mmd-title）。
// Env: CDP (default http://localhost:9222). Needs `ws` (repo devDependency) and a CDP Chrome.
let WebSocket; try { WebSocket = require('ws'); } catch { WebSocket = require(require('os').homedir() + '/.claude/skills/browser/node_modules/ws'); }
const CDP = new URL(process.env.CDP || 'http://localhost:9222');
const http = require('http');
function j(method, path) { return new Promise((res, rej) => { const r = http.request({ host: CDP.hostname, port: CDP.port, path, method }, (s) => { let d = ''; s.on('data', (c) => (d += c)); s.on('end', () => { try { res(JSON.parse(d)); } catch (e) { res(null); } }); }); r.on('error', rej); r.end(); }); }
(async () => {
  for (const url of process.argv.slice(2)) {
    const tab = await j('PUT', '/json/new?' + encodeURIComponent(url));
    const ws = new WebSocket(tab.webSocketDebuggerUrl, { perMessageDeflate: false });
    await new Promise((r) => ws.on('open', r));
    let id = 0; const pend = {};
    ws.on('message', (m) => { const x = JSON.parse(m); if (x.id && pend[x.id]) { pend[x.id](x); delete pend[x.id]; } });
    const send = (method, params = {}) => new Promise((r) => { const i = ++id; pend[i] = r; ws.send(JSON.stringify({ id: i, method, params })); });
    await send('Network.enable'); await send('Network.setBypassServiceWorker', { bypass: true });
    await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
    await send('Network.setCacheDisabled', { cacheDisabled: true }); await send('Page.reload', { ignoreCache: true });
    for (let k = 0; k < 45; k++) {
      await new Promise((r) => setTimeout(r, 2000));
      const p = await send('Runtime.evaluate', { expression: `(() => { const m = [...document.querySelectorAll('.mermaid')]; return document.readyState === 'complete' && document.querySelectorAll('div.language-mermaid pre code').length === 0 && m.length > 0 && m.every(e => e.querySelector('svg')) })()`, returnByValue: true });
      if (p.result.result.value) break;
    }
    await new Promise((r) => setTimeout(r, 1500));
    const expr = `(() => { const out = []; let n = 0; document.querySelectorAll('.mermaid svg').forEach((svg, i) => { svg.querySelectorAll('.mmd-li, .mmd-title').forEach((el) => { n++; const lh = parseFloat(getComputedStyle(el).lineHeight) || 20; if (el.offsetHeight > lh * 1.6) out.push('fig#' + (i + 1) + ' ' + el.textContent.trim().slice(0, 60)); }); }); return JSON.stringify({ n, svgs: document.querySelectorAll('.mermaid svg').length, out }); })()`;
    const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true });
    console.log(url.split('/').pop(), r.result.result.value);
    ws.close(); await j('PUT', '/json/close/' + tab.id);
  }
})();
