/* Dump every id that actually parsed, to see which markup survived. */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CDP_PORT = 9355, HTTP_PORT = 8145;
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

const server = http.createServer((req, res) => {
  const file = req.url === '/app.js' ? path.join(ROOT, 'app.js')
             : req.url === '/styles.css' ? path.join(ROOT, 'styles.css')
             : path.join(ROOT, 'index.html');
  res.writeHead(200, { 'Content-Type': file.endsWith('.js') ? 'text/javascript' : file.endsWith('.css') ? 'text/css' : 'text/html; charset=utf-8' });
  res.end(fs.readFileSync(file));
});
await new Promise(r => server.listen(HTTP_PORT, '127.0.0.1', r));

const profile = path.join(process.env.TEMP || '.', 'cdp-profile-dom');
fs.rmSync(profile, { recursive: true, force: true });
const chrome = spawn('C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe', [
  '--headless=new', `--remote-debugging-port=${CDP_PORT}`, `--user-data-dir=${profile}`,
  '--no-first-run', '--disable-gpu', 'about:blank'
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
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.reject(new Error(JSON.stringify(m.error))) : p.resolve(m.result); }
});
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pending.set(i, { resolve: res, reject: rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const evaluate = async (e) => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) return 'EXC ' + (r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};
await send('Runtime.enable'); await send('Page.enable');
await send('Page.navigate', { url: `http://127.0.0.1:${HTTP_PORT}/` });
await sleep(1500);

const expected = ['setup', 'setup-inner', 'challenge-banner', 'setup-normal', 'btn-start', 'btn-start-challenge',
  'btn-decline-challenge', 'setup-error', 'setup-status', 'stage', 'btn-exit', 'mode-badge', 'btn-mirror', 'btn-sound',
  'video', 'overlay', 'flash', 'banner', 'countdown', 'ready-overlay', 'btn-go', 'results', 'duel', 'res-score',
  'res-time', 'res-rpm', 'res-pb', 'res-pb-badge', 'btn-again', 'btn-challenge', 'btn-menu', 'timer', 'reps',
  'angle-l', 'angle-r', 'state-chip', 'btn-reset', 'btn-finish', 'modal', 'modal-name', 'modal-preview',
  'btn-modal-create', 'btn-modal-share', 'btn-modal-copy', 'btn-modal-close', 'modal-link', 'mode-seg', 'dur-seg',
  'pb-line', 'ready-angle-l', 'ready-angle-r', 'ready-state', 'ready-reps', 'ready-title', 'ready-sub',
  'res-title', 'res-sub', 'timer-label', 'challenger-name', 'cb-quote', 'cb-sub', 'duel-you', 'duel-them'];
const present = JSON.parse(await evaluate(`JSON.stringify(Array.from(document.querySelectorAll('[id]')).map(e => e.id))`));
console.log('title:', await evaluate(`document.title`));
console.log('stylesheet applied:', await evaluate(`!!document.querySelector('link[rel=stylesheet]')`));
console.log('\n--- MISSING ids (parsed DOM) ---');
console.log(expected.filter(e => !present.includes(e)).join('\n') || '(none)');
console.log('\n--- UNEXPECTED ids ---');
console.log([...present].filter(e => !expected.includes(e)).join('\n') || '(none)');
console.log('\nbody child count:', await evaluate(`document.body.children.length`));
ws.close(); chrome.kill(); server.close(); process.exit(0);

