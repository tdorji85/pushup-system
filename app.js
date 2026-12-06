/* ==========================================================================
   PUSH-UP COUNTER
   index.html + styles.css + app.js — no build step.
   Sections:
     1.  Config
     2.  Tiny utilities (DOM, math, storage, encoding)
     3.  Sensing: angle maths, smoothing, bilateral rep state machine
     4.  Pose tracking (MediaPipe Pose Landmarker)
     5.  Overlay rendering
     6.  Feedback (beep, flash, haptics)
     7.  Round controller (modes, countdown, timer, results)
     8.  UI wiring / screens
     9.  Challenge links & sharing
    10.  Boot
   ========================================================================== */

/* --------------------------------------------------------------------------
   1. CONFIG
   -------------------------------------------------------------------------- */
const CONFIG = {
  /* Rep detection thresholds (degrees) */
  UP_ANGLE:      160,   // elbow straight enough => top of the rep
  DOWN_ANGLE:     90,   // elbow bent enough   => bottom of the rep
  MIN_BODY_ANGLE:160,   // shoulder-hip-ankle must exceed this to count

  /* Smoothing */
  SMOOTH_WINDOW:  5,    // moving-average window size (elbow)
  BODY_WINDOW:    9,    // body angle changes slowly -> longer window
  ELBOW_OUTLIER:  45,   // ignore elbow jumps larger than this (degrees)
  BODY_OUTLIER:   30,   // ignore body-angle jumps larger than this (degrees)

  /* Bilateral tracking — both arms are measured all the time */
  TRACK_MIN_CONF:  0.45,   // arm confidence needed to drive the rep machine
  TRACK_EXIT_CONF: 0.28,   // below this an arm stops driving it (hysteresis)
  DRAW_MIN_CONF:   0.16,   // below this an arm is not drawn at all
  UP_RELEASE_ANGLE:140,    // a lagging arm is released above this angle ...
  DOWN_HOLD_MS:   250,     // ... but only once it has been down this long
  STALL_MS:      5000,     // an arm bent this long is broken and is ignored
  ELBOW_MIN_ANGLE: 15,     // below this the elbow is considered collapsed (noise)

  /* Timing */
  DURATION_CHOICES: [30, 60, 120],
  COUNTDOWN_SECS:  3,

  /* Model + assets */
  CDN: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14',
  MODEL: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',

  /* Storage */
  PB_KEY: 'pushup.pb.v1',
  NAME_KEY: 'pushup.name.v1'
};

/* MediaPipe pose landmark indices */
const LM = {
  L_SHOULDER:11, R_SHOULDER:12,
  L_ELBOW:13,   R_ELBOW:14,
  L_WRIST:15,   R_WRIST:16,
  L_HIP:23,     R_HIP:24,
  L_KNEE:25,    R_KNEE:26,
  L_ANKLE:27,   R_ANKLE:28
};

/* Joints we track, per side */
const SIDE_JOINTS = {
  left:  { shoulder:LM.L_SHOULDER, elbow:LM.L_ELBOW, wrist:LM.L_WRIST, hip:LM.L_HIP, knee:LM.L_KNEE, ankle:LM.L_ANKLE },
  right: { shoulder:LM.R_SHOULDER, elbow:LM.R_ELBOW, wrist:LM.R_WRIST, hip:LM.R_HIP, knee:LM.R_KNEE, ankle:LM.R_ANKLE }
};

/* Both arms are always tracked — in this order for every iteration. */
const SIDES = ['left', 'right'];

/* --------------------------------------------------------------------------
   2. UTILITIES
   -------------------------------------------------------------------------- */
const $  = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const wait  = (ms) => new Promise(r => setTimeout(r, ms));

function showToast(msg) {
  const t = document.createElement('div');
  t.className = 'toast';
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 2200);
}

/* localStorage helpers — wrapped so private mode never breaks the app */
const store = {
  get(key, fallback) {
    try { const v = localStorage.getItem(key); return v === null ? fallback : JSON.parse(v); }
    catch { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* ignore */ }
  }
};

/* UTF-8 safe base64url encoding used for challenge links */
function encodeChallenge(obj) {
  const bytes = new TextEncoder().encode(JSON.stringify(obj));
  let bin = '';
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}
function decodeChallenge(token) {
  try {
    const pad = token.replace(/-/g, '+').replace(/_/g, '/');
    const bin = atob(pad + '='.repeat((4 - pad.length % 4) % 4));
    const bytes = Uint8Array.from(bin, c => c.charCodeAt(0));
    const obj = JSON.parse(new TextDecoder().decode(bytes));
    if (!obj || typeof obj.name !== 'string' || typeof obj.reps !== 'number') return null;
    if (typeof obj.duration !== 'number' || obj.duration <= 0) return null;
    if (!Number.isFinite(obj.reps) || !Number.isFinite(obj.duration)) return null;
    return { name: obj.name.slice(0, 24), reps: Math.max(0, Math.round(obj.reps)), duration: Math.round(obj.duration) };
  } catch {
    return null;   // malformed link — never throw on untrusted input
  }
}

/* --------------------------------------------------------------------------
   3. SENSING — angle maths, smoothing, rep state machine
   -------------------------------------------------------------------------- */

/**
 * Interior angle at point b, in degrees, for points a-b-c.
 *
 * Points are {x, y} in pixel space or {x, y, z} in MediaPipe world space
 * (metric, camera independent). A missing z is treated as 0, so the very
 * same function measures the 2D image angle and the true 3D joint angle.
 */
function angleAt(a, b, c) {
  const v1x = a.x - b.x, v1y = a.y - b.y, v1z = (a.z || 0) - (b.z || 0);
  const v2x = c.x - b.x, v2y = c.y - b.y, v2z = (c.z || 0) - (b.z || 0);
  const n1 = Math.hypot(v1x, v1y, v1z), n2 = Math.hypot(v2x, v2y, v2z);
  if (n1 < 1e-6 || n2 < 1e-6) return null;
  const cos = (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2);
  return (Math.acos(clamp(cos, -1, 1)) * 180) / Math.PI;
}

/**
 * Moving average with outlier rejection.
 * A sample that jumps far away from the last accepted value is treated as a
 * tracking glitch and held back. If the disagreement persists the filter
 * resyncs onto the new value, so it can never freeze on stale data.
 */
class MovingAverage {
  constructor(size, maxJump) {
    this.size = size;
    this.maxJump = maxJump;
    this.buf = [];
    this.last = null;   // last accepted sample
    this.held = 0;      // consecutive samples held back
  }
  push(value) {
    if (value == null || Number.isNaN(value)) return this.value;

    if (this.last !== null && Math.abs(value - this.last) > this.maxJump) {
      this.held++;
      if (this.held < 5) return this.value;   // hold: most likely a one-off glitch
      this.buf = [];                          // persistent disagreement: resync
    } else {
      this.held = 0;
    }

    this.last = value;
    this.buf.push(value);
    if (this.buf.length > this.size) this.buf.shift();
    return this.value;
  }
  get value() { return this.buf.length ? this.buf.reduce((a, b) => a + b, 0) / this.buf.length : null; }
  reset() { this.buf = []; this.last = null; this.held = 0; }
}

/**
 * Bilateral rep machine.
 *
 * Every arm runs its own small hysteresis machine:
 *   DOWN -> elbow angle falls below DOWN_ANGLE (bottom of the rep)
 *   UP   -> elbow angle rises above UP_ANGLE (top of the rep)
 *
 * A full down -> up cycle on EITHER arm is a rep on its own. The other arm
 * may still be on its way up, and it never holds the count back any more.
 * A lagging arm that completes *after* the rep was already credited belongs
 * to that same rep, so it is swallowed instead of counting it twice (see
 * update).
 *
 * Form (straight body) must hold at the bottom of the rep and it is judged on
 * the side that drove the rep — every side is measured on its own.
 */
class RepCounter {
  constructor() { this.reset(); }
  reset() {
    this.reps = 0;
    this.phase = 'up';        // 'up' | 'down'  (the merged body phase)
    this.rejected = 0;        // reps discarded because the body was not straight
    this.lastRepAt = -Infinity;  // when the last rep was credited
    this.sides = {
      left:  this.newSide(),
      right: this.newSide()
    };
  }
  newSide() {
    return {
      phase: 'up',            // this arm's own hysteresis state
      formOkAtDown: true,     // was this side's body straight at the bottom?
      completed: false,       // finished a down -> up cycle since the last rep
      downSince: null,        // when this arm went down
      stalled: false          // broken — ignored by the merge
    };
  }
  /** Forget one arm (it left the frame) so it cannot hold a rep hostage. */
  resetSide(side) {
    const s = this.sides[side];
    if (!s) return;
    Object.assign(s, this.newSide());
  }
  /**
   * Advance one arm's own phase machine.
   * @param {string} side        'left' | 'right'
   * @param {number} elbowAngle  smoothed elbow angle in degrees
   * @param {boolean} formOk     true when this side's body is straight enough
   * @param {number} now         timestamp in ms
   */
  updateSide(side, elbowAngle, formOk, now = 0) {
    const s = this.sides[side];
    if (!s || elbowAngle == null) return;

    if (s.phase === 'up') {
      if (elbowAngle < CONFIG.DOWN_ANGLE) {
        s.phase = 'down';
        s.formOkAtDown = !!formOk;
        s.downSince = now;
        s.completed = false;
        s.stalled = false;
      }
      return;
    }


    if (s.stalled) {
      if (elbowAngle > CONFIG.UP_ANGLE) {
        s.stalled = false;
        s.phase = 'up';
        s.completed = false;
        s.downSince = null;
      }
      return;
    }

    if (elbowAngle > CONFIG.UP_ANGLE) {
      s.phase = 'up';
      s.completed = s.downSince == null || s.downSince >= this.lastRepAt;
      s.downSince = null;
      return;
    }

=
    if (elbowAngle >= CONFIG.UP_RELEASE_ANGLE &&
        s.downSince != null && (now - s.downSince) >= CONFIG.DOWN_HOLD_MS) {
      s.phase = 'up';
      s.completed = s.downSince >= this.lastRepAt;
      s.downSince = null;
    }
  }
  
  update(trackedSides, allowCount = true, now = 0) {
    if (!trackedSides.length) return false;

    const active = trackedSides.filter(side => !this.sides[side].stalled);
    if (!active.length) return false;

    let anyDown = false, anyCompleted = false, formOk = true;
    for (const side of active) {
      const s = this.sides[side];
      if (s.phase === 'down') anyDown = true;
      if (s.completed) {
        anyCompleted = true;
        if (!s.formOkAtDown) formOk = false;
      }
    }

    /* the body rests at the bottom while any arm is still down */
    this.phase = anyDown ? 'down' : 'up';

    if (!anyCompleted) return false;

    /* One arm finished a full down -> up cycle — that is the rep. The other
       arm may still be on its way up; it no longer holds the count back. */
    for (const side of active) this.sides[side].completed = false;

    /* An arm that has been bent for a long time is broken: it stops pinning
       the phase down and stops being drawn as a working arm. */
    for (const side of active) {
      const s = this.sides[side];
      if (s.phase === 'down' && s.downSince != null && (now - s.downSince) >= CONFIG.STALL_MS) {
        s.stalled = true;
      }
    }

    if (!allowCount) return false;
    this.lastRepAt = now;
    if (formOk) { this.reps++; return true; }
    this.rejected++;
    return false;
  }
}

/* --------------------------------------------------------------------------
   4. POSE TRACKING
   -------------------------------------------------------------------------- */
let poseLandmarker = null;      // MediaPipe PoseLandmarker instance
let videoStream = null;         // MediaStream from getUserMedia
let rafId = 0;                  // requestAnimationFrame handle
let lastVideoTime = -1;         // guards duplicate detectForVideo timestamps

const video      = $('#video');
const overlay    = $('#overlay');
const ctx        = overlay.getContext('2d');
const videoWrap  = $('#video-wrap');

/* Latest tracking data, shared with the renderer */
function newSideState() {
  return {
    tracked: false,        // this arm currently drives the rep machine
    visible: false,        // this arm is drawn and its angle is reported
    approx: false,         // visible, but too weak to drive the rep machine
    conf: 0,               // landmark confidence of the arm (0..1)
    elbowAngle: null,      // smoothed elbow angle in degrees
    bodyAngle: null,       // smoothed shoulder-hip-ankle angle
    formOk: true,          // body is straight enough on this side
    formKnown: false,      // body angle could actually be measured
    bodyUnknownFrames: 0   // consecutive frames without a usable body angle
  };
}

const track = {
  landmarks: null,     // raw landmark array (normalized)
  pixels: null,        // landmarks converted to video-pixel space
  sides: {             // one entry per arm — both are always measured
    left:  newSideState(),
    right: newSideState()
  },
  formOk: true,        // combined body-straightness verdict
  seen: false,         // at least one arm is currently tracked
  lastSeenAt: 0
};

/* One smoothing filter pair per arm so the two angles never mix. */
const filters = {
  left: {
    elbow: new MovingAverage(CONFIG.SMOOTH_WINDOW, CONFIG.ELBOW_OUTLIER),
    body:  new MovingAverage(CONFIG.BODY_WINDOW, CONFIG.BODY_OUTLIER)
  },
  right: {
    elbow: new MovingAverage(CONFIG.SMOOTH_WINDOW, CONFIG.ELBOW_OUTLIER),
    body:  new MovingAverage(CONFIG.BODY_WINDOW, CONFIG.BODY_OUTLIER)
  }
};

function resetFilters() {
  for (const side of SIDES) {
    filters[side].elbow.reset();
    filters[side].body.reset();
  }
}

/**
 * Confidence of a single landmark (0..1). Points that sit outside the frame
 * are heavily penalised because MediaPipe still reports a position for them.
 */
function landmarkScore(lm) {
  if (!lm) return 0;
  let v = typeof lm.visibility === 'number' ? lm.visibility : 0.5;
  if (lm.x < -0.05 || lm.x > 1.05 || lm.y < -0.05 || lm.y > 1.05) v -= 0.6;
  return clamp(v, 0, 1);
}

/** Mean confidence of one arm (shoulder + elbow + wrist). */
function armConfidence(lms, side) {
  const j = SIDE_JOINTS[side];
  const lms3 = [lms[j.shoulder], lms[j.elbow], lms[j.wrist]];
  if (lms3.some(lm => !lm)) return 0;
  return (landmarkScore(lms3[0]) + landmarkScore(lms3[1]) + landmarkScore(lms3[2])) / 3;
}

/**
 * Hysteresis on the per-arm tracking flag: an arm has to be clearly visible
 * to join in, and it only drops out when it becomes clearly invisible.
 *
 * Two levels are kept apart on purpose:
 *   visible  -> the arm is drawn and its angle is reported (even when weak)
 *   tracked  -> the arm is confident enough to drive the rep machine
 * A half-visible arm is still measured and shown, it just never blocks the
 * other arm.
 */
function updateSideTracking(side, conf) {
  const st = track.sides[side];
  st.conf = conf;
  st.visible = conf >= CONFIG.DRAW_MIN_CONF;

  if (!st.tracked) {
    if (conf >= CONFIG.TRACK_MIN_CONF) {
      st.tracked = true;
      st.approx = false;
      state.counter.resetSide(side);
    } else {
      st.approx = st.visible;
    }
    return;
  }
  if (conf < CONFIG.TRACK_EXIT_CONF) {
    st.tracked = false;
    st.approx = st.visible;
    st.elbowAngle = null;
    st.bodyAngle = null;
    st.formKnown = false;
    st.formOk = true;
    st.bodyUnknownFrames = 0;
    filters[side].elbow.reset();
    filters[side].body.reset();
    state.counter.resetSide(side);
  }
}

/** Load the MediaPipe vision runtime + pose model (cached after first load). */
async function loadPoseModel(onStatus) {
  if (poseLandmarker) return poseLandmarker;
  onStatus('Loading pose model…');
  const { FilesetResolver, PoseLandmarker } = await import(`${CONFIG.CDN}/vision_bundle.mjs`);
  const fileset = await FilesetResolver.forVisionTasks(`${CONFIG.CDN}/wasm`);
  const options = {
    baseOptions: { modelAssetPath: CONFIG.MODEL, delegate: 'GPU' },
    runningMode: 'VIDEO',
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5
  };
  try {
    poseLandmarker = await PoseLandmarker.createFromOptions(fileset, options);
  } catch (err) {
    // Some devices/drivers do not support the GPU delegate — fall back to CPU.
    console.warn('GPU delegate failed, retrying on CPU', err);
    options.baseOptions.delegate = 'CPU';
    poseLandmarker = await PoseLandmarker.createFromOptions(fileset, options);
  }
  return poseLandmarker;
}

/** Request the camera and attach it to the <video> element. */
async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error('This browser cannot access a camera. Try Chrome, Safari or Edge over HTTPS.');
  }
  videoStream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: 'user',
      width:  { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30 }
    }
  });
  video.srcObject = videoStream;
  await video.play();
  await new Promise(res => {
    if (video.videoWidth) return res();
    video.addEventListener('loadedmetadata', res, { once: true });
  });
  syncOverlayRect();
}

/** Human-readable camera error. */
function cameraError(err) {
  switch (err && err.name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
      return 'Camera permission was denied. Allow camera access for this site in your browser settings, then tap "Start camera" again.';
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return 'No camera was found on this device.';
    case 'NotReadableError':
    case 'TrackStartError':
      return 'The camera is busy in another app. Close it (e.g. another browser tab or video call) and try again.';
    case 'OverconstrainedError':
      return 'Your camera does not support the requested video settings. Try a different camera.';
    case 'SecurityError':
      return 'Camera access is blocked. The page must be served over HTTPS (or opened from localhost).';
    default:
      return 'Could not start the camera: ' + (err && err.message ? err.message : 'unknown error');
  }
}

/* --------------------------------------------------------------------------
   5. OVERLAY RENDERING
   -------------------------------------------------------------------------- */

/** Match the canvas to the letterboxed video rectangle so the skeleton lines up. */
function syncOverlayRect() {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) return;
  const rect = videoWrap.getBoundingClientRect();
  const scale = Math.min(rect.width / vw, rect.height / vh);
  const w = vw * scale, h = vh * scale;
  overlay.style.width = w + 'px';
  overlay.style.height = h + 'px';
  overlay.style.left = ((rect.width - w) / 2) + 'px';
  overlay.style.top = ((rect.height - h) / 2) + 'px';
  overlay.width = vw;
  overlay.height = vh;
}

function drawOverlay() {
  const vw = overlay.width, vh = overlay.height;
  ctx.clearRect(0, 0, vw, vh);
  if (!track.pixels) return;

  ctx.save();
  if (state.mirror) { ctx.translate(vw, 0); ctx.scale(-1, 1); }

  const px = track.pixels;
  const formOk = track.formOk;

  const legColor   = formOk ? 'rgba(46,230,168,0.85)' : 'rgba(255,95,109,0.9)';
  const torsoColor = formOk ? 'rgba(255,255,255,0.55)' : 'rgba(255,95,109,0.75)';

  /* torso: a quad through both shoulders and both hips */
  const ls = px[LM.L_SHOULDER], rs = px[LM.R_SHOULDER];
  const lh = px[LM.L_HIP], rh = px[LM.R_HIP];
  if (ls && rs && lh && rh) {
    ctx.strokeStyle = torsoColor;
    ctx.lineWidth = Math.max(2, vw * 0.006);
    ctx.beginPath();
    ctx.moveTo(ls.x, ls.y);
    ctx.lineTo(rs.x, rs.y);
    ctx.lineTo(rh.x, rh.y);
    ctx.lineTo(lh.x, lh.y);
    ctx.closePath();
    ctx.stroke();
  }

  /* both arms — each one gets its own colour, joints and angle arc */
  for (const side of SIDES) {
    const st = track.sides[side];
    if (!st.visible) continue;
    const j = SIDE_JOINTS[side];
    const shoulder = px[j.shoulder], elbow = px[j.elbow], wrist = px[j.wrist];
    if (!shoulder || !elbow || !wrist) continue;

    /* legs of this side */
    const hip = px[j.hip], knee = px[j.knee], ankle = px[j.ankle];
    if (hip && knee && ankle) {
      ctx.strokeStyle = legColor;
      ctx.lineWidth = Math.max(3, vw * 0.008);
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(hip.x, hip.y);
      ctx.lineTo(knee.x, knee.y);
      ctx.lineTo(ankle.x, ankle.y);
      ctx.stroke();
    }

    /* arm of this side — a weakly visible arm is drawn faded, an arm the rep
       machine has given up on (stalled) is drawn in grey so it is obvious
       that the other arm is the one carrying the count */
    const sideState = state.counter.sides[side];
    const isDown = sideState.phase === 'down';
    const alpha = st.approx ? 0.5 : 0.95;
    const armColor = sideState.stalled
      ? `rgba(134,151,171,${alpha * 0.75})`
      : (isDown ? `rgba(255,182,72,${alpha})` : `rgba(46,230,168,${alpha})`);

    ctx.strokeStyle = armColor;
    ctx.lineWidth = Math.max(4, vw * 0.011);
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(shoulder.x, shoulder.y);
    ctx.lineTo(elbow.x, elbow.y);
    ctx.lineTo(wrist.x, wrist.y);
    ctx.stroke();

    /* joints */
    ctx.fillStyle = armColor;
    for (const p of [shoulder, elbow, wrist]) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, Math.max(4, vw * 0.011), 0, Math.PI * 2);
      ctx.fill();
    }

    /* elbow angle arc + label */
    if (st.elbowAngle != null) {
      const a1 = Math.atan2(shoulder.y - elbow.y, shoulder.x - elbow.x);
      const a2 = Math.atan2(wrist.y - elbow.y, wrist.x - elbow.x);
      const r = Math.max(18, vw * 0.05);
      let start = a1, end = a2;
      let diff = end - start;
      while (diff > Math.PI) diff -= Math.PI * 2;
      while (diff < -Math.PI) diff += Math.PI * 2;
      end = start + diff;
      ctx.strokeStyle = 'rgba(255,255,255,0.8)';
      ctx.lineWidth = Math.max(2, vw * 0.005);
      ctx.beginPath();
      ctx.arc(elbow.x, elbow.y, r, start, end, diff < 0);
      ctx.stroke();

      const mid = start + diff / 2;
      const tx = elbow.x + Math.cos(mid) * r * 1.5;
      const ty = elbow.y + Math.sin(mid) * r * 1.5;
      const text = `${st.approx ? '~' : ''}${Math.round(st.elbowAngle)}°`;
      ctx.font = `700 ${Math.round(vw * 0.035)}px system-ui, sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.lineWidth = Math.max(3, vw * 0.009);
      ctx.strokeStyle = 'rgba(0,0,0,0.75)';
      ctx.strokeText(text, tx, ty);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(text, tx, ty);
    }
  }

  ctx.restore();
}

/* --------------------------------------------------------------------------
   6. FEEDBACK — beep, flash, haptics
   -------------------------------------------------------------------------- */
let audioCtx = null;

function ensureAudio() {
  try {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      audioCtx = new AC();
    }
    if (audioCtx.state === 'suspended') audioCtx.resume();
  } catch { /* audio is optional */ }
}

/** Short tone. freq can be an array for a little arpeggio. */
function tone(freqs, duration = 0.14, type = 'sine', gain = 0.32) {
  if (!state.sound || !audioCtx) return;
  const list = Array.isArray(freqs) ? freqs : [freqs];
  const t0 = audioCtx.currentTime;
  list.forEach((f, i) => {
    const osc = audioCtx.createOscillator();
    const g = audioCtx.createGain();
    const t = t0 + i * duration * 0.75;
    osc.type = type;
    osc.frequency.setValueAtTime(f, t);
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(gain, t + 0.012);
    g.gain.exponentialRampToValueAtTime(0.0001, t + duration);
    osc.connect(g); g.connect(audioCtx.destination);
    osc.start(t); osc.stop(t + duration + 0.02);
  });
}

const beepRep   = () => tone([880, 1320], 0.13);
const beepTick  = (n) => tone(n === 3 ? 620 : 900, 0.11);
const beepGo    = () => tone([1046, 1568], 0.16);
const beepEnd   = () => tone([520, 400], 0.22, 'sawtooth', 0.22);

function flashScreen() {
  const f = $('#flash');
  f.classList.remove('go');
  void f.offsetWidth;          // restart the CSS animation
  f.classList.add('go');
}

function vibrate(ms = 55) {
  if (navigator.vibrate) { try { navigator.vibrate(ms); } catch { /* ignore */ } }
}

/* --------------------------------------------------------------------------
   7. ROUND CONTROLLER
   -------------------------------------------------------------------------- */
const state = {
  mode: 'free',            // 'free' | 'timed'
  duration: 60,
  phase: 'setup',          // 'setup' | 'ready' | 'countdown' | 'running' | 'finished'
  counter: new RepCounter(),
  reps: 0,
  elapsed: 0,
  challenge: null,         // { name, reps, duration } when playing a duel
  playerName: '',
  mirror: true,
  sound: true,
  paused: false,
  pauseAt: 0
};

let roundStart = 0;   // performance.now() at round start
let roundEnd   = 0;   // performance.now() at round end (timed mode)

/* ---- HUD refs ---- */
const repsEl     = $('#reps');
const timerEl    = $('#timer');
const timerLabel = $('#timer-label');
const angleLEl   = $('#angle-l');
const angleREl   = $('#angle-r');
const angleLLab  = $('#angle-l-label');
const angleRLab  = $('#angle-r-label');
const stateChip  = $('#state-chip');
const bannerEl   = $('#banner');
const readyAngleL = $('#ready-angle-l');
const readyAngleR = $('#ready-angle-r');
const readyAngleLLab = $('#ready-angle-l-label');
const readyAngleRLab = $('#ready-angle-r-label');
const readyState = $('#ready-state');
const readyReps  = $('#ready-reps');

/** Anatomical name of the elbow shown in a given HUD cell. */
const SIDE_LABEL = { left: 'L ELBOW', right: 'R ELBOW' };

/**
 * The HUD cells are ordered by the position of the arm on screen, so the left
 * cell always holds whatever arm sits on the left of the video.
 * With the mirrored preview the person's left arm is drawn on the left, the
 * raw camera image is flipped the other way round.
 */
function screenSideOrder() {
  return state.mirror ? ['left', 'right'] : ['right', 'left'];
}

let currentBanner = '', currentBannerKind = '';
function setBanner(text, kind) {
  /* avoid touching the DOM every frame when nothing changed */
  if (text === currentBanner && (kind || '') === currentBannerKind) return;
  currentBanner = text;
  currentBannerKind = kind || '';
  if (!text) {
    bannerEl.classList.add('hidden');
    bannerEl.textContent = '';
    return;
  }
  bannerEl.textContent = text;
  bannerEl.className = 'banner ' + currentBannerKind;
  bannerEl.classList.remove('hidden');
}

function setReps(n) {
  state.reps = n;
  repsEl.textContent = n;
  readyReps.textContent = n;
}

/** Begin the actual round (called after the countdown). */
function beginRound() {
  state.phase = 'running';
  state.counter.reset();
  setReps(0);
  roundStart = performance.now();
  roundEnd = state.mode === 'timed' ? roundStart + state.duration * 1000 : Infinity;
  state.elapsed = 0;
  timerEl.classList.remove('urgent');
  $('#ready-overlay').classList.add('hidden');
  $('#results').classList.add('hidden');
  updateModeBadge();
}

/** 3-2-1 countdown with beeps. */
async function runCountdown() {
  state.phase = 'countdown';
  const cd = $('#countdown');
  cd.classList.remove('hidden');
  for (let n = CONFIG.COUNTDOWN_SECS; n > 0; n--) {
    cd.textContent = n;
    cd.classList.remove('pop'); void cd.offsetWidth; cd.classList.add('pop');
    beepTick(n);
    await wait(1000);
    if (state.phase !== 'countdown') { cd.classList.add('hidden'); return; }   // aborted
  }
  cd.textContent = 'GO';
  cd.classList.remove('pop'); void cd.offsetWidth; cd.classList.add('pop');
  beepGo();
  await wait(450);
  cd.classList.add('hidden');
  if (state.phase === 'countdown') beginRound();
}

/** End the round and show the results panel. */
function endRound(manual = false) {
  if (state.phase !== 'running') return;
  state.phase = 'finished';
  const reps = state.counter.reps;
  const elapsed = state.mode === 'timed'
    ? Math.min(state.duration, state.elapsed)
    : state.elapsed;
  const minutes = Math.max(elapsed / 60, 1 / 60);
  const rpm = Math.round(reps / minutes);

  /* personal best (per duration; free sessions have their own record) */
  const pbKey = state.mode === 'timed' ? state.duration : 'free';
  let pb = getPB(pbKey), newPB = false;
  if (reps > pb) { pb = reps; setPB(pbKey, reps); newPB = true; }

  showResults({ reps, elapsed, rpm, pb, newPB, manual });
  beepEnd();
}

/** Populate and display the results panel. */
function showResults(r) {
  $('#res-score').textContent = r.reps;
  $('#res-time').textContent  = state.mode === 'timed' ? `${Math.round(r.elapsed)}s` : formatTime(r.elapsed);
  $('#res-rpm').textContent   = r.rpm;
  $('#res-pb').textContent    = r.pb;
  $('#res-pb-badge').classList.toggle('hidden', !r.newPB);

  const duel = $('#duel');
  const scoreEl = $('#res-score');

  if (state.challenge) {
    /* Duel result */
    const target = state.challenge.reps;
    const mine = r.reps;
    const outcome = mine > target ? 'win' : (mine === target ? 'tie' : 'lose');
    const titles = { win: 'You win!', tie: 'Dead heat!', lose: 'You lost this round' };
    $('#res-title').textContent = titles[outcome];
    $('#res-sub').textContent = outcome === 'win'
      ? `${mine} reps beats ${state.challenge.name}'s ${target}.`
      : outcome === 'tie'
        ? `You both hit ${mine} reps. Go again?`
        : `${state.challenge.name} took ${target}. You need ${target - mine + 1} more to win.`;

    duel.classList.remove('hidden');
    const you = $('#duel-you'), them = $('#duel-them');
    you.querySelector('.n').textContent = state.playerName || 'You';
    you.querySelector('.r').textContent = mine;
    them.querySelector('.n').textContent = state.challenge.name;
    them.querySelector('.r').textContent = target;
    you.className = 'duel-side' + (outcome === 'win' ? ' win' : outcome === 'lose' ? ' lose' : '');
    them.className = 'duel-side' + (outcome === 'lose' ? ' win' : outcome === 'win' ? ' lose' : '');

    scoreEl.className = 'big-score tabular ' + outcome;
    $('#btn-challenge').textContent = 'Rematch — send a new link';
    $('#btn-again').textContent = 'Try again';
  } else {
    duel.classList.add('hidden');
    $('#res-title').textContent = state.mode === 'timed' ? "Time's up!" : 'Round complete';
    $('#res-sub').textContent = r.newPB
      ? 'New personal best — nice work.'
      : (state.mode === 'timed'
          ? `${state.duration} second sprint, done.`
          : 'Free session, done.');
    scoreEl.className = 'big-score tabular';
    $('#btn-challenge').textContent = 'Challenge a friend';
    $('#btn-again').textContent = 'Do it again';
  }

  $('#results').classList.remove('hidden');
  $('#btn-finish').textContent = 'Finish round';
  $('#btn-finish').disabled = false;
}

function formatTime(sec) {
  const s = Math.floor(sec);
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}

function updateModeBadge() {
  $('#mode-badge').textContent = state.mode === 'timed' ? `TIMED ${state.duration}s` : 'FREE';
  timerLabel.textContent = state.mode === 'timed' ? 'SECONDS LEFT' : 'ELAPSED';
}

/* personal best storage — one record per time limit, plus a free-mode record */
function getPB(duration) {
  const all = store.get(CONFIG.PB_KEY, {});
  return Number(all[duration]) || 0;
}
function setPB(duration, reps) {
  const all = store.get(CONFIG.PB_KEY, {});
  all[duration] = reps;
  store.set(CONFIG.PB_KEY, all);
}
function refreshPbLine() {
  const el = $('#pb-line');
  if (state.mode === 'timed') {
    const pb = getPB(state.duration);
    el.innerHTML = pb > 0 ? `Personal best (${state.duration}s): <b>${pb} reps</b>` : `No personal best yet for ${state.duration}s.`;
  } else {
    const pb = getPB('free');
    el.innerHTML = pb > 0 ? `Best free session: <b>${pb} reps</b>` : 'Free mode — no time limit. Reset anytime.';
  }
}

/* --------------------------------------------------------------------------
   8. MAIN LOOP — pose detection + timer
   -------------------------------------------------------------------------- */
function tick() {
  rafId = requestAnimationFrame(tick);

  /* --- timer --- */
  if (state.phase === 'running' && !state.paused) {
    const now = performance.now();
    if (state.mode === 'timed') {
      const remaining = Math.max(0, (roundEnd - now) / 1000);
      state.elapsed = state.duration - remaining;
      timerEl.textContent = remaining >= 1 ? Math.ceil(remaining) : remaining.toFixed(1);
      timerEl.classList.toggle('urgent', remaining <= 10 && remaining > 0);
      if (remaining <= 0) endRound();
    } else {
      state.elapsed = (now - roundStart) / 1000;
      timerEl.textContent = formatTime(state.elapsed);
    }
  }

  /* --- pose detection (only on new video frames) --- */
  if (!poseLandmarker || video.readyState < 2 || !video.videoWidth) return;
  if (video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;

  let result;
  try {
    result = poseLandmarker.detectForVideo(video, performance.now());
  } catch (err) {
    console.warn('detectForVideo failed', err);
    return;
  }
  processPose(result);
}

/** Turn a detection result into angles, a rep decision and overlay data. */
function processPose(result) {
  const lms = result && result.landmarks && result.landmarks[0];

  if (!lms || lms.length < 29) {
    onPoseLost();
    return;
  }

  const vw = video.videoWidth, vh = video.videoHeight;

  /* convert to pixel space so the overlay lines up with the video */
  const px = {};
  for (let i = 0; i < lms.length; i++) {
    px[i] = { x: lms[i].x * vw, y: lms[i].y * vh };
  }

  /* World landmarks are metric and camera independent, so they give the real
     joint angles. The 2D image projection badly distorts them whenever the
     body is foreshortened — a push-up seen from the front is exactly that
     case, and the projected elbow angle never reaches the 90°/160° marks.
     World landmarks are used whenever the model provides them. */
  const wlms = result && result.worldLandmarks && result.worldLandmarks[0];
  const useWorld = !!(wlms && wlms.length >= 29);
  const space = useWorld ? wlms : px;

  /* --- both arms are measured independently --- */
  let anyVisible = false;

  for (const side of SIDES) {
    const j = SIDE_JOINTS[side];
    const st = track.sides[side];

    /* An arm must be at least partly visible — otherwise its angle is noise
       and would poison the state machine. */
    const conf = armConfidence(lms, side);
    updateSideTracking(side, conf);

    if (!st.visible) {
      st.elbowAngle = null;
      st.bodyAngle = null;
      st.formKnown = false;
      st.formOk = true;
      st.bodyUnknownFrames = 0;
      filters[side].elbow.reset();
      filters[side].body.reset();
      continue;
    }
    anyVisible = true;

    const rawElbow = elbowAngleFrom(space, j);
    st.elbowAngle = filters[side].elbow.push(rawElbow);
  }

  /* --- body straightness: one measurement per arm --- */
  const rawBody = bodyAnglesFrom(space, lms, useWorld);
  for (const side of SIDES) {
    const st = track.sides[side];
    const raw = rawBody[side];
    st.bodyAngle = raw == null ? null : filters[side].body.push(raw);
    st.formKnown = st.bodyAngle != null;
    st.formOk = !st.formKnown || st.bodyAngle >= CONFIG.MIN_BODY_ANGLE;

    /* if the body cannot be measured for a while, drop the stale filter value */
    if (!st.formKnown) {
      if (++st.bodyUnknownFrames > 12) { filters[side].body.reset(); st.bodyUnknownFrames = 0; }
    } else {
      st.bodyUnknownFrames = 0;
    }
  }

  track.landmarks = lms;
  track.pixels = px;

  /* Combined body verdict — used for the coaching banner and for the colour
     of the torso on the overlay. A rep itself is judged on the side that
     drove it (see RepCounter.update), so a half-visible arm with a
     meaningless body angle can never spoil the other arm's count. */
  let formOk = true;
  for (const side of SIDES) {
    const st = track.sides[side];
    if (st.tracked && st.formKnown && !st.formOk) formOk = false;
  }
  track.formOk = formOk;

  track.seen = anyVisible;
  track.lastSeenAt = performance.now();

  /* --- rep state machine — both arms feed one rep --- */
  const now = performance.now();
  const trackedSides = SIDES.filter(s => track.sides[s].tracked);
  for (const side of trackedSides) {
    state.counter.updateSide(side, track.sides[side].elbowAngle, track.sides[side].formOk, now);
  }

  /* reps are only credited while a round is running, but the phase keeps
     tracking so the first rep of a round is detected. */
  const counting = state.phase === 'running';
  if (state.counter.update(trackedSides, counting, now)) {
    setReps(state.counter.reps);
    beepRep();
    flashScreen();
    vibrate();
  }

  /* --- readouts --- */
  updateAngleReadouts();

  const chip = state.counter.phase;
  stateChip.textContent = chip === 'up' ? 'UP' : 'DOWN';
  stateChip.className = 'chip ' + chip;
  readyState.textContent = chip === 'up' ? 'UP' : 'DOWN';

  /* --- banners --- */
  if (!anyVisible) setBanner('No arm visible — step back into frame', 'info');
  else if (formOk === false) setBanner('Keep your back straight', 'bad');
  else setBanner('', '');

  drawOverlay();
}

/**
 * Paint the two elbow readouts. The cells are ordered by the position of the
 * arm on screen, so they always match what is drawn in the video, and the
 * L / R labels are rewritten to name the arm that is actually in each cell.
 */
function updateAngleReadouts() {
  const order = screenSideOrder();
  paintAngle(angleLEl, readyAngleL, order[0]);
  paintAngle(angleREl, readyAngleR, order[1]);
  paintSideLabel(order[0], angleLLab, readyAngleLLab);
  paintSideLabel(order[1], angleRLab, readyAngleRLab);
}

/**
 * Write one arm's anatomical name into a HUD cell label (and its twin on the
 * ready panel). The cells swap sides when the preview is un-mirrored, so the
 * labels have to follow the arms rather than stay fixed.
 */
function paintSideLabel(side, el, mirrorEl) {
  const text = SIDE_LABEL[side];
  if (el && el.textContent !== text) el.textContent = text;
  if (mirrorEl && mirrorEl.textContent !== text) mirrorEl.textContent = text;
}

/**
 * Write one elbow reading into the HUD (and its twin on the ready panel).
 *   - a weakly visible arm is still reported, but with a "~" so it is obvious
 *     that the number is an estimate rather than a solid reading,
 *   - an arm the rep machine gave up on (stalled) is greyed out, because the
 *     number is on screen but no longer driving the count.
 */
function paintAngle(el, mirrorEl, side) {
  const st = track.sides[side];
  if (st.elbowAngle == null) {
    el.textContent = '--°';
  } else {
    el.textContent = (st.approx ? '~' : '') + Math.round(st.elbowAngle) + '°';
  }
  mirrorEl.textContent = el.textContent;

  const stalled = !!(state.counter.sides[side] && state.counter.sides[side].stalled);
  const cell = el.parentElement;
  cell.classList.toggle('dim', st.elbowAngle == null);
  cell.classList.toggle('approx', st.approx && st.elbowAngle != null);
  cell.classList.toggle('stalled', stalled && st.elbowAngle != null);
}

/**
 * Elbow angle of one arm, measured in the given space (world or pixels).
 * Returns null when the elbow has collapsed onto the shoulder/wrist — that
 * is a tracking artefact, not a real joint angle.
 */
function elbowAngleFrom(space, j) {
  const a = space[j.shoulder], b = space[j.elbow], c = space[j.wrist];
  if (!a || !b || !c) return null;
  const ang = angleAt(a, b, c);
  if (ang == null || ang < CONFIG.ELBOW_MIN_ANGLE) return null;
  return ang;
}

/**
 * Body straightness, measured separately for every side.
 *
 * The raw shoulder-hip-ankle angle of one side also contains the natural
 * sideways offset between the shoulder and the hip, so a perfectly straight
 * back would read as bent. That offset is removed by projecting the chain
 * onto the body's sagittal plane — the plane that holds the midline and
 * faces the way the body faces. A straight chain stays at 180° in that
 * plane, while a hip that sags on one side only bends that side and not the
 * other, which is exactly what one shared value can never see.
 *
 * Returns { left: number|null, right: number|null }.
 */
function bodyAnglesFrom(space, lms, useWorld) {
  const angles = { left: null, right: null };

  for (const side of SIDES) {
    const j = SIDE_JOINTS[side];
    const shoulder = space[j.shoulder], hip = space[j.hip];
    if (!shoulder || !hip) continue;
    if (landmarkScore(lms[j.shoulder]) < 0.4 || landmarkScore(lms[j.hip]) < 0.4) continue;

    const lower = lowerBodyPoint(space, lms, j);
    if (!lower) continue;

    /* raw angle — used whenever the body axes cannot be trusted */
    angles[side] = angleAt(shoulder, hip, lower);

    if (!useWorld) continue;
    const axes = bodyAxes(space, lms, side);
    if (!axes) continue;

    const a = sagittalCoords(shoulder, hip, axes);
    const b = sagittalCoords(lower, hip, axes);
    if (!a || !b) continue;
    const projected = angle2D(a, b);
    if (projected != null) angles[side] = projected;
  }

  return angles;
}

/** The lower end of the body chain: the ankle, or the knee as a fallback. */
function lowerBodyPoint(space, lms, j) {
  const ankle = space[j.ankle], knee = space[j.knee];
  if (ankle && landmarkScore(lms[j.ankle]) >= 0.45) return ankle;
  if (knee && landmarkScore(lms[j.knee]) >= 0.45) return knee;
  return null;
}

/**
 * The body's own axes, used to project a joint chain onto the sagittal plane.
 *
 *   up       - along the midline, hip to shoulder
 *   lateral  - across the body, shoulder to shoulder
 *   sagittal - the direction the body faces
 *
 * The axes are relative to the body, not to the world, so they hold up both
 * when the camera looks at the side of the body and when it looks at the
 * front of it.
 */
function bodyAxes(space, lms, side) {
  const j = SIDE_JOINTS[side];

  /* lateral: across the shoulders, or across the hips as a fallback */
  let lateral = null;
  if (visible(lms, LM.L_SHOULDER) && visible(lms, LM.R_SHOULDER)) {
    lateral = vdir(space[LM.L_SHOULDER], space[LM.R_SHOULDER]);
  } else if (visible(lms, LM.L_HIP) && visible(lms, LM.R_HIP)) {
    lateral = vdir(space[LM.L_HIP], space[LM.R_HIP]);
  }
  if (!lateral) return null;

  /* up: the midline when both sides can be seen, otherwise the shoulder-to-
     hip line of this very side */
  let up = null;
  if (visible(lms, LM.L_SHOULDER) && visible(lms, LM.R_SHOULDER) &&
      visible(lms, LM.L_HIP) && visible(lms, LM.R_HIP)) {
    up = vdir(midpoint(space[LM.L_HIP], space[LM.R_HIP]),
              midpoint(space[LM.L_SHOULDER], space[LM.R_SHOULDER]));
  }
  if (!up) up = vdir(space[j.hip], space[j.shoulder]);
  if (!up) return null;

  /* make the lateral axis perpendicular to the up axis */
  lateral = vortho(lateral, up);
  if (!lateral) return null;

  const sagittal = vnorm(vcross(lateral, up));
  if (!sagittal) return null;

  return { up, lateral, sagittal };
}

/**
 * Coordinates of a point inside the sagittal plane, relative to an origin.
 * The sideways component is dropped — that is the whole point.
 */
function sagittalCoords(p, origin, axes) {
  const v = vsub(p, origin);
  const u = vdot(v, axes.up);
  const s = vdot(v, axes.sagittal);
  /* a chain that lies almost entirely sideways would collapse to nothing */
  if (Math.hypot(u, s) < 0.25 * vlen(v)) return null;
  return { u, s };
}

/** Interior angle at the origin of two 2D vectors given in (u, s) space. */
function angle2D(a, b) {
  const n1 = Math.hypot(a.u, a.s), n2 = Math.hypot(b.u, b.s);
  if (n1 < 1e-6 || n2 < 1e-6) return null;
  const cos = (a.u * b.u + a.s * b.s) / (n1 * n2);
  return (Math.acos(clamp(cos, -1, 1)) * 180) / Math.PI;
}

/** Is this landmark clear enough to be trusted? */
function visible(lms, idx) {
  return landmarkScore(lms[idx]) >= 0.3;
}

/* --- tiny 3D vector helpers (world landmarks are metric 3D points) --- */
const vsub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: (a.z || 0) - (b.z || 0) });
const vdot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
const vlen = (a) => Math.hypot(a.x, a.y, a.z);
const vcross = (a, b) => ({
  x: a.y * b.z - a.z * b.y,
  y: a.z * b.x - a.x * b.z,
  z: a.x * b.y - a.y * b.x
});
function vnorm(a) {
  const l = vlen(a);
  return l < 1e-6 ? null : { x: a.x / l, y: a.y / l, z: a.z / l };
}
/** Unit vector pointing from a to b. */
function vdir(a, b) {
  if (!a || !b) return null;
  return vnorm(vsub(b, a));
}
/** The part of v that is perpendicular to the unit vector u. */
function vortho(v, u) {
  const d = vdot(v, u);
  return vnorm({ x: v.x - u.x * d, y: v.y - u.y * d, z: v.z - u.z * d });
}

/** Middle point of two landmarks. */
function midpoint(a, b) {
  if (!a || !b) return null;
  return {
    x: (a.x + b.x) / 2,
    y: (a.y + b.y) / 2,
    z: ((a.z || 0) + (b.z || 0)) / 2
  };
}

/** No person (or not enough joints) detected. */
function onPoseLost() {
  track.seen = false;
  track.pixels = null;
  for (const side of SIDES) {
    const st = track.sides[side];
    st.tracked = false;
    st.visible = false;
    st.approx = false;
    st.elbowAngle = null;
    st.bodyAngle = null;
    st.formKnown = false;
    st.formOk = true;
    st.bodyUnknownFrames = 0;
  }
  updateAngleReadouts();
  if (performance.now() - track.lastSeenAt > 700) {
    /* lost for a while: reset the machine so half a rep is never credited */
    state.counter.phase = 'up';
    for (const side of SIDES) state.counter.resetSide(side);
    resetFilters();
    setBanner('No person detected — step into frame', 'info');
  }
  drawOverlay();
}

/* --------------------------------------------------------------------------
   9. CHALLENGE LINKS & SHARING
   -------------------------------------------------------------------------- */
function buildChallengeLink(name, reps, duration) {
  const token = encodeChallenge({ name, reps, duration });
  const base = location.href.split('#')[0];
  return `${base}#c=${token}`;
}

function challengeMessage(name, reps, duration) {
  return `${name} did ${reps} push-ups in ${duration}s. Can you beat it?`;
}

/** Read an incoming challenge from the URL fragment. */
function readIncomingChallenge() {
  const m = /(?:^|[#&])c=([^&]+)/.exec(location.hash || '');
  if (!m) return null;
  try { return decodeChallenge(decodeURIComponent(m[1])); }
  catch { return null; }
}

/** Reflect the current mode in the segmented control (also used by deep links). */
function syncModeSeg() {
  $$('#mode-seg .seg-btn').forEach(b => b.classList.toggle('active', b.dataset.mode === state.mode));
}

/** Build the duration buttons from CONFIG so the list lives in one place. */
function buildDurationSeg() {
  const seg = $('#dur-seg');
  seg.innerHTML = '';
  for (const d of CONFIG.DURATION_CHOICES) {
    const b = document.createElement('button');
    b.className = 'seg-btn' + (d === state.duration ? ' active' : '');
    b.dataset.dur = String(d);
    b.textContent = `${d}s`;
    seg.appendChild(b);
  }
}

/** The duration picker only makes sense in timed mode. */
function applyModeUi() {
  const timed = state.mode === 'timed';
  $('#dur-seg').style.opacity = timed ? '1' : '.45';
  $('#dur-seg').style.pointerEvents = timed ? 'auto' : 'none';
}

/** Apply an incoming challenge from a shared link. */
function applyIncomingChallenge(c) {
  state.challenge = c;
  state.duration = c.duration;
  state.mode = 'timed';
  syncModeSeg();

  /* make sure the duration is selectable even if it is not a standard choice */
  const seg = $('#dur-seg');
  let btn = seg.querySelector(`[data-dur="${c.duration}"]`);
  if (!btn) {
    btn = document.createElement('button');
    btn.className = 'seg-btn';
    btn.dataset.dur = c.duration;
    btn.textContent = `${c.duration}s`;
    seg.appendChild(btn);
  }
  seg.querySelectorAll('.seg-btn').forEach(b => b.classList.toggle('active', b === btn));
  applyModeUi();

  $('#cb-quote').textContent = `“${challengeMessage(c.name, c.reps, c.duration)}”`;
  $('#cb-sub').textContent = `You will have ${c.duration} seconds. Best of luck!`;
  $('#challenge-banner').classList.remove('hidden');
  $('#setup-normal').classList.add('hidden');

  const savedName = store.get(CONFIG.NAME_KEY, '');
  $('#challenger-name').value = savedName;
}

/** Reset the modal back to the "create link" step (link no longer valid). */
function invalidateModalLink() {
  $('#btn-modal-create').classList.remove('hidden');
  $('#btn-modal-share').classList.add('hidden');
  $('#btn-modal-copy').classList.add('hidden');
  $('#modal-link').classList.add('hidden');
  $('#modal-link').value = '';
}

/** Open the challenge composer. */
function openChallengeModal(isRematch) {
  const reps = state.counter.reps;
  const duration = state.mode === 'timed' ? state.duration : Math.max(1, Math.round(state.elapsed));
  $('#modal-title').textContent = isRematch ? 'Rematch — send your score' : 'Challenge a friend';
  $('#modal-sub').textContent = isRematch
    ? 'Your opponent gets a link with your latest score and the same time limit.'
    : 'Generate a link — no account, no server, nothing stored.';
  $('#modal-name').value = state.playerName || store.get(CONFIG.NAME_KEY, '') || '';
  $('#modal-preview').textContent = challengeMessage($('#modal-name').value || 'You', reps, duration);
  invalidateModalLink();
  $('#modal').classList.remove('hidden');
  $('#modal-name').focus();
}

/** Build (or rebuild) the shareable link from the modal inputs. */
function buildModalLink() {
  const name = ($('#modal-name').value || 'Anonymous').trim().slice(0, 24);
  const reps = state.counter.reps;
  const duration = state.mode === 'timed' ? state.duration : Math.max(1, Math.round(state.elapsed));
  const url = buildChallengeLink(name, reps, duration);
  $('#modal-preview').textContent = challengeMessage(name, reps, duration);
  $('#modal-link').value = url;
  $('#modal-link').classList.remove('hidden');
  $('#btn-modal-share').classList.remove('hidden');
  $('#btn-modal-copy').classList.remove('hidden');
  $('#btn-modal-create').classList.add('hidden');
  return { url, name, reps, duration };
}

/** Share via the Web Share API, falling back to the clipboard. */
async function shareChallenge(url) {
  const name = ($('#modal-name').value || 'Anonymous').trim().slice(0, 24);
  const text = challengeMessage(name, state.counter.reps, state.mode === 'timed' ? state.duration : Math.round(state.elapsed));

  if (navigator.share) {
    try {
      await navigator.share({ title: 'PushUp challenge', text, url });
      return;
    } catch (err) {
      if (err && err.name === 'AbortError') return;      // user cancelled
      /* fall through to the clipboard */
    }
  }
  const ok = await copyToClipboard(url);
  showToast(ok ? 'Challenge link copied' : 'Copy the link below');
}

async function copyToClipboard(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch { /* fall through */ }
  try {                                                        // legacy fallback
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    return ok;
  } catch { return false; }
}

/* --------------------------------------------------------------------------
   10. UI WIRING
   -------------------------------------------------------------------------- */
function showScreen(name) {
  $('#setup').classList.toggle('hidden', name !== 'setup');
  $('#stage').classList.toggle('hidden', name !== 'stage');
}

/** Mode / duration segmented controls. */
function wireSegment(sel, onPick) {
  $(sel).addEventListener('click', (ev) => {
    const btn = ev.target.closest('.seg-btn');
    if (!btn) return;
    $$(sel + ' .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
    onPick(btn);
  });
}

function wireUi() {
  /* mode + duration */
  wireSegment('#mode-seg', (btn) => {
    state.mode = btn.dataset.mode;
    applyModeUi();
    refreshPbLine();
  });
  wireSegment('#dur-seg', (btn) => { state.duration = Number(btn.dataset.dur); refreshPbLine(); });

  /* setup: start camera */
  $('#btn-start').addEventListener('click', async () => {
    const errBox = $('#setup-error');
    errBox.classList.add('hidden');
    $('#btn-start').disabled = true;
    $('#setup-status').textContent = 'Loading pose model…';

    try {
      ensureAudio();
      await loadPoseModel((msg) => { $('#setup-status').textContent = msg; });
      $('#setup-status').textContent = 'Requesting camera…';
      await startCamera();
      $('#setup-status').textContent = '';
      enterStage();
    } catch (err) {
      console.error(err);
      errBox.textContent = cameraError(err);
      errBox.classList.remove('hidden');
      $('#setup-status').textContent = '';
      if (videoStream) { videoStream.getTracks().forEach(t => t.stop()); videoStream = null; }
    } finally {
      $('#btn-start').disabled = false;
    }
  });

  /* accept an incoming challenge */
  $('#btn-start-challenge').addEventListener('click', async () => {
    state.playerName = ($('#challenger-name').value || 'Challenger').trim().slice(0, 24);
    store.set(CONFIG.NAME_KEY, state.playerName);
    const errBox = $('#setup-error');
    errBox.classList.add('hidden');
    $('#btn-start-challenge').disabled = true;
    try {
      ensureAudio();
      await loadPoseModel((msg) => { $('#setup-status').textContent = msg; });
      $('#setup-status').textContent = 'Requesting camera…';
      await startCamera();
      $('#setup-status').textContent = '';
      enterStage();
      await wait(300);
      await runCountdown();
    } catch (err) {
      console.error(err);
      errBox.textContent = cameraError(err);
      errBox.classList.remove('hidden');
      $('#setup-status').textContent = '';
    } finally {
      $('#btn-start-challenge').disabled = false;
    }
  });

  /* skip the challenge */
  $('#btn-decline-challenge').addEventListener('click', () => {
    state.challenge = null;
    $('#challenge-banner').classList.add('hidden');
    $('#setup-normal').classList.remove('hidden');
    refreshPbLine();
  });

  /* stage controls */
  $('#btn-go').addEventListener('click', async () => {
    ensureAudio();
    if (state.mode === 'timed') await runCountdown();
    else beginRound();
  });

  $('#btn-reset').addEventListener('click', () => {
    state.counter.reset();
    setReps(0);
    flashScreen();
  });

  $('#btn-finish').addEventListener('click', () => {
    if (state.phase === 'running') endRound(true);
  });

  $('#btn-exit').addEventListener('click', () => {
    stopEverything();
    showScreen('setup');
  });

  $('#btn-mirror').addEventListener('click', () => {
    state.mirror = !state.mirror;
    video.classList.toggle('mirrored', state.mirror);
    $('#btn-mirror').classList.toggle('off', !state.mirror);
    updateAngleReadouts();   // the L / R cells follow the screen position
  });

  $('#btn-sound').addEventListener('click', () => {
    state.sound = !state.sound;
    $('#btn-sound').textContent = state.sound ? 'SFX' : 'OFF';
    $('#btn-sound').classList.toggle('off', !state.sound);
    if (state.sound) { ensureAudio(); tone(660, 0.08); }
  });

  /* results */
  $('#btn-again').addEventListener('click', () => {
    $('#results').classList.add('hidden');
    state.counter.reset();
    setReps(0);
    state.phase = 'ready';
    $('#ready-overlay').classList.remove('hidden');
  });

  $('#btn-challenge').addEventListener('click', () => openChallengeModal(!!state.challenge));

  $('#btn-menu').addEventListener('click', () => {
    stopEverything();
    showScreen('setup');
  });

  /* challenge modal */
  $('#modal-name').addEventListener('input', () => {
    const reps = state.counter.reps;
    const duration = state.mode === 'timed' ? state.duration : Math.max(1, Math.round(state.elapsed));
    $('#modal-preview').textContent = challengeMessage(($('#modal-name').value || 'You').trim() || 'You', reps, duration);
    invalidateModalLink();   // the old link carries the old name
  });

  $('#btn-modal-create').addEventListener('click', () => {
    const built = buildModalLink();
    store.set(CONFIG.NAME_KEY, built.name);
    state.playerName = built.name;
    showToast('Link ready — share it!');
  });

  $('#btn-modal-share').addEventListener('click', () => shareChallenge($('#modal-link').value));

  $('#btn-modal-copy').addEventListener('click', async () => {
    const ok = await copyToClipboard($('#modal-link').value);
    showToast(ok ? 'Link copied' : 'Select the link and copy it');
  });

  $('#btn-modal-close').addEventListener('click', () => $('#modal').classList.add('hidden'));

  /* layout + lifecycle */
  window.addEventListener('resize', syncOverlayRect);
  if (window.ResizeObserver) new ResizeObserver(syncOverlayRect).observe(videoWrap);
  video.addEventListener('loadedmetadata', syncOverlayRect);

  window.addEventListener('hashchange', () => {
    const c = readIncomingChallenge();
    if (c) {
      stopEverything();
      applyIncomingChallenge(c);
      showScreen('setup');
    }
  });

  /* pause the clock when the tab is hidden so a duel stays fair */
  document.addEventListener('visibilitychange', () => {
    if (state.phase !== 'running') return;
    if (document.hidden) { state.paused = true; state.pauseAt = performance.now(); }
    else if (state.paused) {
      const delta = performance.now() - state.pauseAt;
      roundStart += delta;
      if (state.mode === 'timed') roundEnd += delta;
      state.paused = false;
    }
  });
}

/** Move from the setup screen into the live stage. */
function enterStage() {
  showScreen('stage');
  state.phase = 'ready';
  state.counter.reset();
  setReps(0);
  $('#results').classList.add('hidden');
  $('#ready-overlay').classList.remove('hidden');
  $('#ready-title').textContent = state.challenge ? 'Challenge ready' : 'Ready?';
  $('#ready-sub').textContent = state.challenge
    ? `You are up against ${state.challenge.name} — ${state.challenge.duration} seconds.`
    : (state.mode === 'timed'
        ? `${state.duration} second sprint. Get in position.`
        : 'Stand side-on to the camera with your full body visible.');
  updateModeBadge();
  refreshPbLine();
  if (!rafId) tick();
}

/** Release camera + tracking resources. */
function stopEverything() {
  if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
  if (videoStream) { videoStream.getTracks().forEach(t => t.stop()); videoStream = null; }
  video.srcObject = null;
  state.phase = 'setup';
  /* clear every bit of tracking state so the next session starts fresh */
  lastVideoTime = -1;
  resetFilters();
  track.pixels = null;
  track.seen = false;
  for (const side of SIDES) {
    const st = track.sides[side];
    st.tracked = false;
    st.visible = false;
    st.approx = false;
    st.elbowAngle = null;
    st.bodyAngle = null;
    st.formKnown = false;
    st.formOk = true;
    st.bodyUnknownFrames = 0;
  }
  state.counter.reset();
  setReps(0);
  updateAngleReadouts();
  setBanner('', '');
  $('#countdown').classList.add('hidden');
}

/* --------------------------------------------------------------------------
   BOOT
   -------------------------------------------------------------------------- */
(function boot() {
  buildDurationSeg();
  wireUi();
  updateModeBadge();
  applyModeUi();
  refreshPbLine();

  /* read-only hook so the automated tests can inspect the per-side tracking
     state without having to read it back out of the DOM */
  window.__pushup = { track, state };

  video.classList.toggle('mirrored', state.mirror);

  const incoming = readIncomingChallenge();
  if (incoming) {
    applyIncomingChallenge(incoming);
  } else if (!window.isSecureContext) {
    $('#setup-error').textContent =
      'Heads up: this page is not served over HTTPS, so most browsers will block the camera. ' +
      'Serve the file over HTTPS (or open it from localhost) for the camera to work.';
    $('#setup-error').classList.remove('hidden');
  }
})();
