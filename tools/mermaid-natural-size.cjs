// 打印一个页面里每张 Mermaid 图的「自然尺寸」（viewBox）与图注。
// 正文列宽 835 px：自然宽度超过它的图会被 CSS 缩小，文字跟着变小。
// usage: node tools/mermaid-natural-size.cjs <url> [<url> ...]
// Env: CDP (default http://localhost:9222). Needs `ws` (repo devDependency) and a CDP Chrome.
const http=require('http');const CDP=(process.env.CDP||'http://localhost:9222').replace(/\/$/,'');let WebSocket;try{WebSocket=require('ws')}catch{WebSocket=require(require('os').homedir()+'/.claude/skills/browser/node_modules/ws')}
const getJSON=(url,method='GET')=>new Promise((res,rej)=>{const req=http.request(url,{method},r=>{let d='';r.on('data',c=>d+=c);r.on('end',()=>{try{res(JSON.parse(d))}catch(e){res(d)}})});req.on('error',rej);req.end();});
(async()=>{for(const url of process.argv.slice(2)){
 const t=await getJSON(CDP+'/json/new?'+encodeURIComponent(url),'PUT');
 const ws=new WebSocket(t.webSocketDebuggerUrl);let id=0;const p={};
 const send=(m,pa={})=>new Promise(r=>{p[++id]=r;ws.send(JSON.stringify({id,method:m,params:pa}))});
 await new Promise(r=>ws.on('open',r));ws.on('message',d=>{const m=JSON.parse(d);if(m.id&&p[m.id]){p[m.id](m.result);delete p[m.id]}});
 await send('Network.enable');await send('Network.setBypassServiceWorker',{bypass:true});await send('Network.setCacheDisabled',{cacheDisabled:true});
 let out;for(let i=0;i<60;i++){await new Promise(r=>setTimeout(r,1500));
  const r=await send('Runtime.evaluate',{expression:`JSON.stringify((()=>{const pend=document.querySelectorAll("div.language-mermaid pre code, pre code.language-mermaid").length+[...document.querySelectorAll(".mermaid")].filter(e=>!e.querySelector("svg")&&!e.classList.contains("mermaid-error")).length;const m=[...document.querySelectorAll(".mermaid svg")].filter(s=>!s.closest(".katex,.fig-tools")).map(s=>{const vb=(s.getAttribute("viewBox")||"0 0 0 0").split(/\\s+/).map(Number);const fig=s.closest(".mermaid");const cap=fig&&fig.nextElementSibling&&fig.nextElementSibling.classList.contains("post-figcaption")?fig.nextElementSibling.textContent.trim().slice(0,46):"";return {w:Math.round(vb[2]),h:Math.round(vb[3]),rw:Math.round(s.getBoundingClientRect().width),cap}});return {pend,ready:document.readyState,m}})())`,returnByValue:true});
  out=JSON.parse(r.result.value); if(out.pend===0&&out.ready==='complete'&&out.m.length) break;}
 console.log('== '+url);
 for(const m of out.m) console.log(String(m.w).padStart(5)+' x '+String(m.h).padStart(5)+(m.w>836?'  [缩到 '+m.rw+']':'  [原尺寸]')+'  '+m.cap);
 ws.close();await getJSON(CDP+'/json/close/'+t.id);}})();
