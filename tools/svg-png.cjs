// usage: node tools/svg-png.cjs <file.svg>... → writes <file.svg>.png (2x) via CDP Chrome (env CDP, default http://localhost:9222)
let WebSocket; try { WebSocket = require('ws'); } catch { WebSocket = require(require('os').homedir() + '/.claude/skills/browser/node_modules/ws'); }
const CDP = new URL(process.env.CDP || 'http://localhost:9222');
const http = require('http'); const fs = require('fs'); const path = require('path');
function j(method, p) { return new Promise((res, rej) => { const r = http.request({ host: CDP.hostname, port: CDP.port, path: p, method }, (s) => { let d = ''; s.on('data', (c) => (d += c)); s.on('end', () => res(JSON.parse(d))); }); r.on('error', rej); r.end(); }); }
(async () => {
  for (const f of process.argv.slice(2)) {
    const svg = fs.readFileSync(f, 'utf8');
    const m = svg.match(/viewBox="0 0 ([\d.]+) ([\d.]+)"/); const W = Math.ceil(+m[1]), H = Math.ceil(+m[2]);
    const tab = await j('PUT', '/json/new?about:blank');
    const ws = new WebSocket(tab.webSocketDebuggerUrl, { perMessageDeflate: false });
    await new Promise((r) => ws.on('open', r));
    let id = 0; const pend = {};
    ws.on('message', (m) => { const x = JSON.parse(m); if (x.id && pend[x.id]) { pend[x.id](x); delete pend[x.id]; } });
    const send = (method, params = {}) => new Promise((r) => { const i = ++id; pend[i] = r; ws.send(JSON.stringify({ id: i, method, params })); });
    await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 2, mobile: false });
    await send('Page.enable');
    await send('Page.navigate', { url: 'file://' + path.resolve(f) });
    await new Promise((r) => setTimeout(r, 1500));
    const shot = await send('Page.captureScreenshot', { format: 'png', clip: { x: 0, y: 0, width: W, height: H, scale: 1 } });
    fs.writeFileSync(f + '.png', Buffer.from(shot.result.data, 'base64'));
    ws.close(); await new Promise((r) => { http.get({ host: CDP.hostname, port: CDP.port, path: '/json/close/' + tab.id }, (s) => { s.resume(); s.on('end', r); }).on('error', r); });
    console.log('wrote', f + '.png');
  }
  process.exit(0);
})();
