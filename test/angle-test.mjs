/* ==========================================================================
   BILATERAL ANGLE TEST
   --------------------------------------------------------------------------
   Injects synthetic poses into the REAL MediaPipe class (the very instance
   the app uses) where the left and the right arm sit at INDEPENDENT elbow
   angles, then asserts that:

     - both HUD elbow cells report the correct angle for their own arm,
     - the ready-panel twin cells agree with the HUD,
     - the L / R labels always describe the arm that is actually in that cell,
     - both arms are drawn on the overlay canvas,
     - the overlay arcs/labels land on the correct (mirrored) positions.

   Run:  node test/angle-test.mjs        (needs Chrome, network for the CDN)
   ========================================================================== */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const PAGE = path.join(ROOT, 'index.html');
const CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const CDP_PORT = 9341, HTTP_PORT = 8131;
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

/* ---------------------------------------------------------------- server -- */
const server = http.createServer((req, res) => {
  const file = req.url === '/app.js' ? path.join(ROOT, 'app.js')
             : req.url === '/styles.css' ? path.join(ROOT, 'styles.css')
             : PAGE;
  const type = file.endsWith('.js') ? 'text/javascript'
             : file.endsWith('.css') ? 'text/css'
             : 'text/html; charset=utf-8';
  res.writeHead(200, { 'Content-Type': type });
  res.end(fs.readFileSync(file));
});
await new Promise(r => server.listen(HTTP_PORT, '127.0.0.1', r));

/* ---------------------------------------------------------------- chrome -- */
const profile = path.join(process.env.TEMP || '.', `cdp-profile-angle`);
fs.rmSync(profile, { recursive: true, force: true });
const chrome = spawn(CHROME, [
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
  } catch { /* chrome not up yet */ }
}
if (!targets) { console.error('FAIL: could not attach to Chrome'); process.exit(1); }

const ws = new WebSocket(targets[0].webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r));
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) {
    const p = pending.get(m.id); pending.delete(m.id);
    m.error ? p.reject(new Error(JSON.stringify(m.error))) : p.resolve(m.result);
  }
});
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { resolve: res, reject: rej });
  ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
const evaluate = async (e) => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true, userGesture: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description);
  return r.result.value;
};
await send('Runtime.enable');
await send('Page.enable');

let pass = 0, fail = 0;
const t = (n, c, x = '') => {
  if (c) { pass++; console.log('  PASS  ' + n); }
  else   { fail++; console.log('  FAIL  ' + n + (x !== '' ? '  -> ' + x : '')); }
};
const deg = (s) => parseFloat(String(s).replace('~', ''));

/* ------------------------------------------------- synthetic pose injector -- */
/* Installed BEFORE any app code runs, so the app talks to the patched class. */
await send('Page.addScriptToEvaluateOnNewDocument', {
  source: `
  window.__pose = { active: false, leftAngle: 168, rightAngle: 168, leftVis: 0.95, rightVis: 0.95, leftSag: 0, rightSag: 0 };
  window.__patch = import('${CDN}/vision_bundle.mjs').then(mod => {
    const orig = mod.PoseLandmarker.prototype.detectForVideo;
    mod.PoseLandmarker.prototype.detectForVideo = function (video, ts) {
      if (!window.__pose.active) return orig.call(this, video, ts);
      const s = buildSkeleton();
      return { landmarks: [s.image], worldLandmarks: [s.world], segmentationMasks: [] };
    };

    /**
     * A push-up body in METRIC world space (MediaPipe world landmarks):
     * x = right, y = down, z = towards the camera.
     *
     * The person lies side-on to the camera: the body runs along x, the hands
     * rest on the floor, and the left/right width of the body is the depth
     * axis z. That width is what makes the raw shoulder-hip-ankle angle
     * wrong (the shoulder sits wider than the hip) — the app removes it by
     * projecting the chain onto the sagittal plane.
     *
     * Each arm is built independently, so the two sides can carry completely
     * different elbow angles. \`leftSag\` / \`rightSag\` drop the hip of one
     * side in metres, which is what a sagging back looks like.
     */
    const BODY = {
      shoulder: { x: -0.45, y: -0.02 },
      hip:      { x:  0.00, y: -0.01 },
      ankle:    { x:  0.85, y:  0.00 },
      floorY:    0.25,
      halfWidth: { shoulder: 0.20, hip: 0.09, ankle: 0.04 }
    };
    const IMG_X = 0.45, IMG_Y = 0.90;   // metres -> normalised image units

    function buildSkeleton() {
      const P = window.__pose;
      const image = [], world = [];
      for (let i = 0; i < 33; i++) {
        image.push({ x: 0.5, y: 0.5, z: 0, visibility: 0.2 });
        world.push({ x: 0, y: 0, z: 0, visibility: 0.2 });
      }

      for (const side of ['left', 'right']) {
        const near = side === 'right' ? 1 : -1;   // right = near the camera
        const alpha = side === 'left' ? P.leftAngle : P.rightAngle;
        const vis = side === 'left' ? P.leftVis : P.rightVis;
        const sag = side === 'left' ? P.leftSag : P.rightSag;
        const shift = side === 'left' ? -0.08 : 0.08;   // the far side sits apart in the picture

        const sh = { x: BODY.shoulder.x, y: BODY.shoulder.y, z: near * BODY.halfWidth.shoulder };
        const hp = { x: BODY.hip.x, y: BODY.hip.y + sag, z: near * BODY.halfWidth.hip };
        const ak = { x: BODY.ankle.x, y: BODY.ankle.y, z: near * BODY.halfWidth.ankle };
        const kn = { x: (hp.x + ak.x) / 2, y: (hp.y + ak.y) / 2, z: near * BODY.halfWidth.ankle };

        /* the arm hangs straight down and the elbow sits on the apex of an
           isoceles triangle over the shoulder-wrist chord, which makes the
           interior angle at the elbow exactly the requested value */
        const wr = { x: sh.x, y: BODY.floorY, z: sh.z };
        const d = wr.y - sh.y;
        const h = (d / 2) / Math.tan(alpha / 2 * Math.PI / 180);
        const el = { x: sh.x + h, y: (sh.y + wr.y) / 2, z: sh.z };

        const J = side === 'left'
          ? { sh: 11, el: 13, wr: 15, hp: 23, kn: 25, ak: 27 }
          : { sh: 12, el: 14, wr: 16, hp: 24, kn: 26, ak: 28 };

        const put = (idx, w, v) => {
          world[idx] = { x: w.x, y: w.y, z: w.z, visibility: v };
          image[idx] = { x: 0.5 + (w.x + shift) * IMG_X, y: 0.5 + w.y * IMG_Y, z: 0, visibility: v };
        };
        put(J.sh, sh, vis); put(J.el, el, vis); put(J.wr, wr, vis);
        put(J.hp, hp, 0.95); put(J.kn, kn, 0.9); put(J.ak, ak, 0.9);
      }

      /* design-space joints, published so the canvas probe uses the exact
         same geometry the skeleton was built from */
      window.__points = {
        left:  { shoulder: image[11], elbow: image[13], wrist: image[15] },
        right: { shoulder: image[12], elbow: image[14], wrist: image[16] }
      };

      return { image, world };
    }

    /* pixel position of a landmark, as the app would compute it, including the
       canvas mirror transform the overlay applies when state.mirror is on. */
    window.__elbowPx = function (side) {
      const v = document.querySelector('#video');
      const c = document.querySelector('#overlay');
      const el = (window.__points && window.__points[side]) ? window.__points[side].elbow : { x: 0, y: 0 };
      const W = v.videoWidth || 1280, H = v.videoHeight || 720;
      let x = el.x * W, y = el.y * H;
      const mirrored = document.querySelector('#video').classList.contains('mirrored');
      if (mirrored) x = W - x;
      return { x, y, canvasW: c.width, canvasH: c.height };
    };
  });
  `
});

/* ------------------------------------------------------------------ setup -- */
await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
await send('Page.navigate', { url: `http://127.0.0.1:${HTTP_PORT}/` });
await sleep(1500);

console.log('\nStart camera -> stage');
await evaluate(`document.querySelector('#btn-start').click()`);
for (let i = 0; i < 100; i++) {
  await sleep(1000);
  if (await evaluate(`!document.querySelector('#stage').classList.contains('hidden')`)) break;
}
t('stage is open', await evaluate(`!document.querySelector('#stage').classList.contains('hidden')`));
await sleep(500);

/* ------------------------------------------------------------------ tests -- */
console.log('\nBoth arms measured independently (mirror on, the default)');
await evaluate(`window.__pose.active = true;
                window.__pose.leftAngle = 168; window.__pose.rightAngle = 92;
                window.__pose.leftVis = 0.95;  window.__pose.rightVis = 0.95;`);
await sleep(2000);

const hudL = await evaluate(`document.querySelector('#angle-l').textContent`);
const hudR = await evaluate(`document.querySelector('#angle-r').textContent`);
t('HUD left cell reads the LEFT arm angle (~168)', Math.abs(deg(hudL) - 168) <= 5, hudL);
t('HUD right cell reads the RIGHT arm angle (~92)', Math.abs(deg(hudR) - 92) <= 5, hudR);
t('the two arms are not sharing one value', hudL !== hudR, hudL + ' / ' + hudR);

const readyL = await evaluate(`document.querySelector('#ready-angle-l').textContent`);
const readyR = await evaluate(`document.querySelector('#ready-angle-r').textContent`);
t('ready panel left cell matches the HUD', Math.abs(deg(readyL) - deg(hudL)) <= 2, readyL + ' / ' + hudL);
t('ready panel right cell matches the HUD', Math.abs(deg(readyR) - deg(hudR)) <= 2, readyR + ' / ' + hudR);

const labL = await evaluate(`document.querySelector('#angle-l-label').textContent`);
const labR = await evaluate(`document.querySelector('#angle-r-label').textContent`);
const readyLabL = await evaluate(`document.querySelector('#ready-angle-l-label').textContent`);
const readyLabR = await evaluate(`document.querySelector('#ready-angle-r-label').textContent`);
t('left cell is labelled L (mirror on)', labL === 'L ELBOW', labL);
t('right cell is labelled R (mirror on)', labR === 'R ELBOW', labR);
t('ready panel labels match the HUD', readyLabL === labL && readyLabR === labR, readyLabL + ' / ' + readyLabR);

console.log('\nSwap the arms in the pose -> both cells follow');
await evaluate(`window.__pose.leftAngle = 88; window.__pose.rightAngle = 171;`);
await sleep(2200);
const hudL2 = await evaluate(`document.querySelector('#angle-l').textContent`);
const hudR2 = await evaluate(`document.querySelector('#angle-r').textContent`);
t('left cell now reads the LEFT arm (~88)', Math.abs(deg(hudL2) - 88) <= 5, hudL2);
t('right cell now reads the RIGHT arm (~171)', Math.abs(deg(hudR2) - 171) <= 5, hudR2);

console.log('\nBoth arms drawn on the overlay canvas');
await evaluate(`window.__pose.leftAngle = 165; window.__pose.rightAngle = 75;`);
await sleep(2000);
const pixels = await evaluate(`(() => {
  const c = document.querySelector('#overlay');
  const g = c.getContext('2d');
  const out = {};
  for (const side of ['left', 'right']) {
    const p = window.__elbowPx(side);
    const d = g.getImageData(Math.round(p.x), Math.round(p.y), 1, 1).data;
    out[side] = { a: d[3], r: d[0], g: d[1], b: d[2], x: Math.round(p.x), y: Math.round(p.y) };
  }
  /* total number of non-transparent pixels, so we can compare one arm vs two */
  const all = g.getImageData(0, 0, c.width, c.height).data;
  let n = 0;
  for (let i = 3; i < all.length; i += 4) if (all[i] > 8) n++;
  out.coverage = n;
  return out;
})()`);
t('LEFT arm elbow joint is painted on the canvas', pixels.left.a > 40, JSON.stringify(pixels.left));
t('RIGHT arm elbow joint is painted on the canvas', pixels.right.a > 40, JSON.stringify(pixels.right));

console.log('\nOccluded arm: the visible arm keeps reporting');
await evaluate(`window.__pose.rightVis = 0.05;`);          // far arm nearly invisible
await sleep(2200);
const occl = await evaluate(`({
  l: document.querySelector('#angle-l').textContent,
  r: document.querySelector('#angle-r').textContent,
  rdim: document.querySelector('#angle-r').parentElement.classList.contains('dim')
})`);
t('visible (left) arm still reports its angle', Math.abs(deg(occl.l) - 165) <= 5, occl.l);
t('occluded (right) arm shows --', occl.r.replace('~', '') === '--°', occl.r);
t('occluded cell is dimmed', occl.rdim === true, JSON.stringify(occl));

console.log('\nRe-arm the second arm -> it comes back without restarting');
await evaluate(`window.__pose.rightVis = 0.95; window.__pose.rightAngle = 92;`);
await sleep(2400);
const back = await evaluate(`document.querySelector('#angle-r').textContent`);
t('right arm reports again once it is back', Math.abs(deg(back) - 92) <= 5, back);

console.log('\nMirror toggle: the cells follow the screen, the labels follow the arms');
await evaluate(`document.querySelector('#btn-mirror').click()`);
await sleep(600);
const mOff = await evaluate(`(() => ({
  l: document.querySelector('#angle-l').textContent,
  r: document.querySelector('#angle-r').textContent,
  labL: document.querySelector('#angle-l-label').textContent,
  labR: document.querySelector('#angle-r-label').textContent
}))()`);
t('unmirrored: left cell shows the RIGHT arm (~92)', Math.abs(deg(mOff.l) - 92) <= 5, mOff.l);
t('unmirrored: right cell shows the LEFT arm (~165)', Math.abs(deg(mOff.r) - 165) <= 5, mOff.r);
t('unmirrored: left cell is labelled R', mOff.labL === 'R ELBOW', mOff.labL);
t('unmirrored: right cell is labelled L', mOff.labR === 'L ELBOW', mOff.labR);
await evaluate(`document.querySelector('#btn-mirror').click()`);
await sleep(600);

console.log('\nAsymmetric rep: only the bent arm drives the count');
await evaluate(`document.querySelector('#btn-go').click()`);
await sleep(800);
t('round is running', await evaluate(`document.querySelector('#ready-overlay').classList.contains('hidden')`));
const before = await evaluate(`parseInt(document.querySelector('#reps').textContent, 10)`);
await evaluate(`
  window.__pose.sag = 0;
  window.__stop = false;
  (() => {
    const cycle = 60, total = 2 * cycle;
    let i = 0;
    const step = () => {
      if (window.__stop || i >= total) { window.__stop = true; return; }
      i++;
      const p = (i % cycle) / cycle;
      const dip = 0.5 - 0.5 * Math.cos(2 * Math.PI * p);
      window.__pose.leftAngle  = 168 - 80 * dip;     // a full push-up
      window.__pose.rightAngle = 92;                  // this arm never moves
      setTimeout(step, 40);
    };
    step();
  })();
`);
await sleep(5600);
await evaluate(`window.__stop = true;`);
await sleep(700);
const after = await evaluate(`parseInt(document.querySelector('#reps').textContent, 10)`);
t('one working arm still counts reps', after - before >= 1, `before=${before} after=${after}`);

console.log(`\n${pass} passed, ${fail} failed`);
ws.close(); chrome.kill(); server.close();
process.exit(fail ? 1 : 0);
