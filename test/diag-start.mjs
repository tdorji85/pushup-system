/* Quick diagnostic: why does "Start camera" fail in headless Chrome? */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const PAGE = path.join(ROOT, 'index.html');
const CDP_PORT = 9351, HTTP_PORT = 8141;
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

const server = http.createServer((req, res) => {
  const file = req.url === '/app.js' ? path.join(ROOT, 'app.js')
             : req.url === '/styles.css' ? path.join(ROOT, 'styles.css')
             : PAGE;
  res.writeHead(200, { 'Content-Type': file.endsWith('.js') ? 'text/javascript' : file.endsWith('.css') ? 'text/css' : 'text/html; charset=utf-8' });
  res.end(fs.readFileSync(file));
});
await new Promise(r => server.listen(HTTP_PORT, '127.0.0.1', r));

const profile = path.join(process.env.TEMP || '.', 'cdp-profile-diag');
fs.rmSync(profile, { recursive: true, force: true });
const chrome = spawn('C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe', [
  '--headless=new', `--remote-debugging-port=${CDP_PORT}`, `--user-data-dir=${profile}`,
  '--no-first-run', '--disable-gpu', '--use-fake-ui-for-media-stream',
  '--use-fake-device-for-media-stream', '--autoplay-policy=no-user-gesture-required',
  'about:blank'
], { stdio: 'ignore' });
process.on('exit', () => { try { chrome.kill(); } catch {} server.close(); });

let targets = null;
for (let i = 0; i < 80 && !targets; i++) {
  await sleep(250);
  try {
    const list = await (await fetch(`http://127.0.0.1:${CDP_PORT}/json/list`)).json();
    targets = list.filter(t => t.type === 'page');
    if (!targets.length) targets = null;
  } catch {}
}
const ws = new WebSocket(targets[0].webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r));
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.method === 'Runtime.consoleAPICalled') logs.push('CONSOLE ' + m.params.args.map(a => a.value ?? a.description ?? '').join(' '));
  if (m.method === 'Log.entryAdded') logs.push('LOG ' + JSON.stringify(m.params.entry));
  if (m.method === 'Runtime.exceptionThrown') logs.push('EXC ' + JSON.stringify(m.params.exceptionDetails));
  if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.reject(new Error(JSON.stringify(m.error))) : p.resolve(m.result); }
});
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pending.set(i, { resolve: res, reject: rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const evaluate = async (e) => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true, userGesture: true });
  if (r.exceptionDetails) return 'EXCEPTION: ' + (r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};
await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
await send('Page.navigate', { url: `http://127.0.0.1:${HTTP_PORT}/` });
await sleep(1500);

console.log('secure context:', await evaluate(`window.isSecureContext`));
console.log('mediaDevices:', await evaluate(`!!navigator.mediaDevices`));
console.log('clicking start…');
await evaluate(`document.querySelector('#btn-start').click()`);
for (let i = 0; i < 25; i++) {
  await sleep(1000);
  const status = await evaluate(`document.querySelector('#setup-status').textContent`);
  const err = await evaluate(`document.querySelector('#setup-error').textContent`);
  const stageOpen = await evaluate(`!document.querySelector('#stage').classList.contains('hidden')`);
  console.log(`${i}s  status="${status}"  err="${err}"  stageOpen=${stageOpen}`);
  if (stageOpen) break;
  if (err) break;
}
console.log('\n--- browser log ---');
console.log(logs.slice(-40).join('\n'));
ws.close(); chrome.kill(); server.close(); process.exit(0);
