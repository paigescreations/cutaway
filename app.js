import { Input, ALL_FORMATS, BlobSource, CanvasSink, AudioBufferSink, Output, Mp4OutputFormat, BufferTarget,
  CanvasSource, AudioBufferSource, Quality, getFirstEncodableVideoCodec, getFirstEncodableAudioCodec } from './vendor/mediabunny.min.mjs';
import { pyramid, trackMark, moveAt, move } from './track.js';
import { GIFEncoder, quantize, applyPalette } from './vendor/gifenc.esm.js';

const $ = id => document.getElementById(id);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const PREVIEW = 1024;     // longest side of the preview, in pixels
const AI_SIZE = 1024;     // the cutout tools want at least this much detail
const KEY_SIZE = 960;     // longest side for colour matching

const fresh = () => ({
  start: 0, end: 0, speed: 1, crop: { x: 0, y: 0, w: 1, h: 1 }, ratio: 'full',
  mode: 'none', best: false, amount: 1, edge: 0, soft: 0, key: null, tol: .3,
  fill: 'clear', fillColor: '#f4efe6', photo: null, strokes: [],
});
let S = fresh();
let file = null, url = null, dur = 0, vw = 0, vh = 0, tab = 'trim', exporting = false;
let cur = null;           // what the preview shows: { frame, alpha, keep, t }
const brush = { mode: 'erase', size: 10, reach: 'follow' };
const out = { format: 'gif', gif: 480, mp4: 1280, fps: 15 };

const video = document.createElement('video');
video.playsInline = true; video.preload = 'auto';
const view = $('view'), vctx = view.getContext('2d');

const canvasOf = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
const say = (msg, ai = false) => {
  const s = $('status');
  if (ai && !s.hidden && !s.dataset.ai) return; // cutout progress never covers up a problem
  s.hidden = !msg; s.textContent = msg || ''; s.dataset.ai = ai && msg ? '1' : '';
};
const sayAI = msg => say(msg, true);
const clock = t => { const d = Math.round(t * 10); return `${Math.floor(d / 600)}:${(d % 600 / 10).toFixed(1).padStart(4, '0')}`; };
const mb = n => n >= 1e6 ? (n / 1e6).toFixed(1) + ' MB' : Math.max(1, Math.round(n / 1e3)) + ' KB';
// Lets the screen update mid-job. Browsers slow timers down in the background, but not messages.
const pipe = new MessageChannel(), waiting = [];
pipe.port1.onmessage = () => waiting.shift()?.();
const breathe = () => new Promise(r => { waiting.push(r); pipe.port2.postMessage(0); });
const isAI = mode => mode === 'people' || mode === 'object';

/* ---------- AI worker ---------- */
let worker = null, jobs = new Map(), jobId = 0;
let onLoadProgress = sayAI;
function dropWorker(message) {
  worker?.terminate(); worker = null;
  for (const j of jobs.values()) j.reject(new Error(message));
  jobs.clear();
}
function getWorker() {
  if (worker) return worker;
  worker = new Worker('./matte-worker.js', { type: 'module' });
  worker.onmessage = ({ data }) => {
    if (data.type === 'progress') onLoadProgress(data.pct < 100 ? `Getting the cutout tool ready: ${data.pct}%` : 'Starting the cutout tool. The first time takes longest.');
    else {
      const j = jobs.get(data.id); jobs.delete(data.id);
      if (data.type === 'error') j?.reject(new Error(data.message)); else j?.resolve(data);
    }
  };
  worker.onerror = e => { e.preventDefault?.(); dropWorker('worker'); };
  return worker;
}
async function askAI(frame, name, reset, best, quick) {
  const w = getWorker(), bitmap = await createImageBitmap(frame), id = ++jobId;
  return new Promise((resolve, reject) => {
    jobs.set(id, { resolve, reject });
    w.postMessage({ id, name, reset, best, quick, bitmap }, [bitmap]);
  });
}
const aiTrouble = e => e.message === 'download'
  ? "The cutout tool didn't finish downloading. Check your connection, then tap your choice again."
  : "The cutout tool couldn't run. Close other apps and try again, or use Brush or a colour instead.";

/* ---------- working out what to keep ---------- */
// Cb/Cr carry the hue, so shadows on a backdrop still match it.
function colorAlpha(frame, s) {
  const k = Math.min(1, KEY_SIZE / Math.max(frame.width, frame.height));
  const w = Math.max(1, Math.round(frame.width * k)), h = Math.max(1, Math.round(frame.height * k));
  const c = canvasOf(w, h), x = c.getContext('2d', { willReadFrequently: true });
  x.drawImage(frame, 0, 0, w, h);
  const d = x.getImageData(0, 0, w, h).data, a = new Uint8ClampedArray(w * h), { r, g, b } = s.key;
  const near = s.tol * 110, band = 6 + near * .35;
  for (let i = 0, j = 0; i < a.length; i++, j += 4) {
    const dr = d[j] - r, dg = d[j + 1] - g, db = d[j + 2] - b;
    const y = .299 * dr + .587 * dg + .114 * db, cb = -.169 * dr - .331 * dg + .5 * db, cr = .5 * dr - .419 * dg - .081 * db;
    a[i] = (Math.sqrt(cb * cb * 2 + cr * cr * 2 + y * y * .2) - near) / band * 255;
  }
  return { a, w, h };
}
async function findAlpha(frame, s, reset, quick = false) {
  if (s.mode === 'none' || (s.mode === 'color' && !s.key)) return null;
  return s.mode === 'color' ? colorAlpha(frame, s) : askAI(frame, s.mode, reset, s.best, quick);
}
function boxBlur(src, w, h, r) {
  if (r < 1) return src;
  const tmp = new Float32Array(w * h), dst = new Uint8ClampedArray(w * h), n = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    const o = y * w; let sum = src[o] * r;
    for (let i = 0; i <= r; i++) sum += src[o + Math.min(i, w - 1)];
    for (let x = 0; x < w; x++) { tmp[o + x] = sum / n; sum += src[o + Math.min(x + r + 1, w - 1)] - src[o + Math.max(x - r, 0)]; }
  }
  for (let x = 0; x < w; x++) {
    let sum = tmp[x] * r;
    for (let i = 0; i <= r; i++) sum += tmp[Math.min(i, h - 1) * w + x];
    for (let y = 0; y < h; y++) { dst[y * w + x] = sum / n; sum += tmp[Math.min(y + r + 1, h - 1) * w + x] - tmp[Math.max(y - r, 0) * w + x]; }
  }
  return dst;
}
// Turns the raw answer into a mask picture, after the Edge and Softness sliders.
function keepCanvas(alpha, s) {
  const { w, h } = alpha, unit = Math.max(w, h) / 100;
  let k = alpha.a;
  if (s.edge && s.mode !== 'color') {
    const r = Math.max(1, Math.round(Math.abs(s.edge) * 1.6 * unit)), m = boxBlur(k, w, h, r), e = new Uint8ClampedArray(k.length);
    const mid = 127.5 - Math.sign(s.edge) * 100;
    for (let i = 0; i < k.length; i++) { const v = (m[i] - mid) * 5 + 127.5; e[i] = s.edge > 0 ? Math.max(k[i], v) : Math.min(k[i], v); }
    k = e;
  }
  if (s.soft) { const r = Math.max(1, Math.round(s.soft * 1.5 * unit)); k = boxBlur(boxBlur(k, w, h, r), w, h, r); }
  const c = canvasOf(w, h), x = c.getContext('2d'), img = x.createImageData(w, h);
  for (let i = 0, j = 3; i < k.length; i++, j += 4) img.data[j] = k[i];
  x.putImageData(img, 0, 0);
  return c;
}

/* ---------- brush marks that follow movement ---------- */
// Where a mark sits at time t, or null when it doesn't apply.
function placed(k, t) {
  if (!k.follow) return t >= k.from - .001 ? k : null;
  if (!k.track) return k;
  const m = moveAt(k.track, t); if (!m) return null;
  const { w, h } = k.track;
  return { ...k, size: k.size * Math.hypot(m[0], m[1]), pts: k.pts.map(([x, y]) => { const p = move(m, x * w, y * h); return [p[0] / w, p[1] / h]; }) };
}
let greys = null, greyJob = null; // small grey copies of the clip's frames
async function getGreys(note) {
  const key = [openId, S.start, S.end].join();
  if (greys?.key === key) return greys.frames;
  if (greyJob?.key === key) return greyJob.done;
  const { start, end } = S, trk = track, me = file;
  const done = (async () => {
    const k = 360 / Math.max(vw, vh), w = Math.round(vw * k), h = Math.round(vh * k), len = end - start, fps = clamp(500 / len, 4, 15), n = Math.max(2, Math.ceil(len * fps) + 1);
    const first = await trk.getFirstTimestamp(), times = Array.from({ length: n }, (_, i) => Math.max(first, start + len * i / (n - 1)));
    const c = canvasOf(w, h), x = c.getContext('2d', { willReadFrequently: true }), frames = [];
    let i = 0;
    for await (const g of new CanvasSink(trk, { width: w, height: h, fit: 'fill', poolSize: 1 }).canvasesAtTimestamps(times)) {
      if (me !== file) return [];
      if (g) { x.drawImage(g.canvas, 0, 0); frames.push({ t: times[i], pic: pyramid(x.getImageData(0, 0, w, h).data, w, h) }); }
      if (++i % 5 === 0) { note(`Reading the movement: ${Math.round(i / n * 100)}%`); await breathe(); }
    }
    greys = { key, frames };
    return frames;
  })().finally(() => { greyJob = null; });
  greyJob = { key, done };
  return done;
}
const covers = k => k.track && k.track.from <= S.start + .001 && k.track.to >= S.end - .001;
let chasing = null;
// Works out the path of every mark that needs one. Safe to call at any time.
function chase(note = sayAI) {
  return chasing = (chasing || Promise.resolve()).then(async () => {
    const todo = S.strokes.filter(k => k.follow && !covers(k)); if (!todo.length) return;
    const me = file, from = S.start, to = S.end;
    note('Following your brush mark…');
    try {
      const frames = await getGreys(note);
      for (const k of todo) {
        if (me !== file || !frames.length) return;
        if (!S.strokes.includes(k)) continue;
        const { w, h } = frames[0].pic[0], thin = Math.max(1, Math.ceil(k.pts.length / 60));
        const pts = k.pts.filter((_, i) => i % thin === 0 || i === k.pts.length - 1).map(([x, y]) => [x * w, y * h]);
        k.track = { ...await trackMark(frames, k.at, { pts, size: k.size * w }, breathe), from, to };
      }
    } catch (e) { console.warn('following', e); for (const k of todo) { k.follow = false; k.from = -1; } say("That mark couldn't follow the movement, so it will stay put."); }
    note(''); draw();
  });
}

/* ---------- putting a frame together ---------- */
const scratch = { mask: canvasOf(1, 1), mix: canvasOf(1, 1), tiny: canvasOf(1, 1) };
function drawCover(x, img, w, h) {
  const k = Math.max(w / img.width, h / img.height);
  x.drawImage(img, (w - img.width * k) / 2, (h - img.height * k) / 2, img.width * k, img.height * k);
}
function compose(x, w, h, { frame, keep, t }, s, { ghost = false, matte = null } = {}) {
  x.globalCompositeOperation = 'copy'; x.globalAlpha = 1; x.imageSmoothingQuality = 'high';
  x.drawImage(frame, 0, 0, w, h);
  const strokes = s.strokes.map(k => placed(k, t)).filter(Boolean);
  if ((keep || strokes.length) && s.amount > 0) {
    const m = scratch.mask, mw = Math.min(w, 1280), mh = Math.max(1, Math.round(mw * h / w));
    m.width = mw; m.height = mh;                                  // also clears it
    const mx = m.getContext('2d');
    if (keep) mx.drawImage(keep, 0, 0, mw, mh); else mx.fillRect(0, 0, mw, mh);
    const sx = mw / s.crop.w, sy = mh / s.crop.h;
    mx.lineCap = mx.lineJoin = 'round';
    for (const k of strokes) {
      mx.globalCompositeOperation = k.mode === 'erase' ? 'destination-out' : 'source-over';
      mx.lineWidth = k.size * sx;
      mx.beginPath();
      k.pts.forEach(([px, py], i) => mx[i ? 'lineTo' : 'moveTo']((px - s.crop.x) * sx, (py - s.crop.y) * sy));
      if (k.pts.length === 1) mx.lineTo((k.pts[0][0] - s.crop.x) * sx + .01, (k.pts[0][1] - s.crop.y) * sy);
      mx.stroke();
    }
    let use = m;
    if (s.amount < 1) { // keep = 1 - amount * (1 - mask)
      const g = scratch.mix; g.width = mw; g.height = mh;
      const gx = g.getContext('2d');
      gx.globalAlpha = 1 - s.amount; gx.fillRect(0, 0, mw, mh);
      gx.globalCompositeOperation = 'lighter'; gx.globalAlpha = s.amount; gx.drawImage(m, 0, 0);
      use = g;
    }
    x.globalCompositeOperation = 'destination-in'; x.drawImage(use, 0, 0, w, h);
    x.globalCompositeOperation = 'destination-over';
    if (ghost) { x.globalAlpha = .28; x.drawImage(frame, 0, 0, w, h); x.globalAlpha = 1; }
    if (s.fill === 'color') { x.fillStyle = s.fillColor; x.fillRect(0, 0, w, h); }
    else if (s.fill === 'photo' && s.photo) drawCover(x, s.photo, w, h);
    else if (s.fill === 'blur') {
      const b = scratch.tiny, q = 28 / Math.max(w, h);
      b.width = Math.max(2, Math.round(w * q)); b.height = Math.max(2, Math.round(h * q));
      const bx = b.getContext('2d'); bx.imageSmoothingQuality = 'high'; bx.drawImage(frame, 0, 0, b.width, b.height);
      x.imageSmoothingQuality = 'high'; x.drawImage(b, 0, 0, w, h);
    }
  }
  if (matte) { x.globalCompositeOperation = 'destination-over'; x.fillStyle = matte; x.fillRect(0, 0, w, h); }
  x.globalCompositeOperation = 'source-over';
}

/* ---------- preview ---------- */
const FULL = { x: 0, y: 0, w: 1, h: 1 };
function grab() {
  const c = tab === 'crop' ? FULL : S.crop, cw = c.w * vw, ch = c.h * vh, k = Math.min(1, PREVIEW / Math.max(cw, ch));
  const f = canvasOf(Math.max(2, Math.round(cw * k)), Math.max(2, Math.round(ch * k)));
  f.getContext('2d', { willReadFrequently: S.mode === 'color' }).drawImage(video, c.x * vw, c.y * vh, cw, ch, 0, 0, f.width, f.height);
  return f;
}
let busy = false, again = false, aiFailed = false, turn = 0; // turn goes up with each new video, so old work is dropped
async function newFrame(reset = true) {
  if (!file || exporting || video.readyState < 2) return;
  if (busy) { again = true; return; }
  busy = true;
  const mine = turn;
  try {
    do {
      again = false;
      const frame = grab(), t = video.currentTime, crop = tab === 'crop', mode = S.mode, ai = isAI(mode);
      let alpha = null;
      if (!crop && !(aiFailed && ai)) {
        const slow = ai && setTimeout(() => sayAI(mode === 'object' ? 'Finding the object…' : 'Cutting out…'), 350);
        try { alpha = await findAlpha(frame, S, reset || video.paused, playing); if (ai && mine === turn) sayAI(''); }
        catch (e) { if (!exporting && mine === turn) { aiFailed = true; say(aiTrouble(e)); } }
        finally { clearTimeout(slow); }
      }
      if (mine !== turn) return;
      if (mode !== S.mode || crop !== (tab === 'crop')) { again = true; continue; }
      cur = { frame, t, alpha, keep: alpha && keepCanvas(alpha, S) };
      draw();
    } while (again && !exporting);
  } finally { if (mine === turn) busy = false; }
}
function redoMask() { if (cur?.alpha) cur.keep = keepCanvas(cur.alpha, S); draw(); }
function draw() {
  if (!cur) return;
  const { width: w, height: h } = cur.frame;
  if (view.width !== w || view.height !== h) { view.width = w; view.height = h; }
  if (tab === 'crop') vctx.drawImage(cur.frame, 0, 0);
  else compose(vctx, w, h, cur, S, { ghost: tab === 'brush' });
  layout();
}
function layout() {
  if (!cur) return;
  const st = $('stage').getBoundingClientRect(), pad = tab === 'crop' ? 26 : 10, { width: w, height: h } = cur.frame;
  const k = Math.min((st.width - 2 * pad) / w, (st.height - 2 * pad) / h), W = w * k, H = h * k, L = (st.width - W) / 2, T = (st.height - H) / 2;
  Object.assign(view.style, { width: W + 'px', height: H + 'px', left: L + 'px', top: T + 'px' });
  $('cropbox').hidden = tab !== 'crop';
  const c = S.crop;
  Object.assign($('cropbox').style, { left: L + c.x * W + 'px', top: T + c.y * H + 'px', width: c.w * W + 'px', height: c.h * H + 'px' });
}
new ResizeObserver(layout).observe($('stage'));

/* ---------- playing and the timeline ---------- */
let playing = false;
const icon = on => { $('play-icon').setAttribute('d', on ? 'M6 4h4v16H6zM14 4h4v16h-4z' : 'M7 4l13 8-13 8z'); $('play').setAttribute('aria-label', on ? 'Pause' : 'Play'); };
function stop() { const was = playing; playing = false; video.pause(); icon(false); if (was && S.mode === 'people') newFrame(); } // now at full quality
async function play() {
  if (playing) return stop();
  playing = true; icon(true);
  video.playbackRate = S.speed;
  if (video.currentTime < S.start || video.currentTime > S.end - .05) video.currentTime = S.start;
  try { await video.play(); } catch { return stop(); }
  let first = true;
  while (playing) {
    if (video.ended || video.currentTime >= S.end) { video.currentTime = S.start; if (video.paused) await video.play().catch(() => {}); first = true; }
    if (!video.seeking) { await newFrame(first); first = false; }
    heads();
    if (aiFailed && isAI(S.mode)) return stop();
    await new Promise(r => document.hidden ? setTimeout(r, 100) : requestAnimationFrame(r));
  }
}
$('play').onclick = play;
video.addEventListener('seeked', () => { if (!playing) { newFrame(); heads(); } });

function seek(t) { if (playing) stop(); video.currentTime = clamp(t, 0, Math.max(0, dur - .03)); heads(t); }
function heads(t = video.currentTime) { $('head').style.left = clamp(t / dur, 0, 1) * 100 + '%'; }
function marks() {
  const a = S.start / dur * 100, b = S.end / dur * 100;
  $('h-start').style.left = a + '%'; $('h-end').style.left = b + '%';
  $('shade-l').style.width = a + '%'; $('shade-r').style.width = 100 - b + '%';
  Object.assign($('range').style, { left: a + '%', width: b - a + '%' });
  $('t-start').textContent = clock(S.start); $('t-end').textContent = clock(S.end);
  for (const [id, v] of [['h-start', S.start], ['h-end', S.end]]) {
    const h = $(id);
    h.setAttribute('aria-valuemin', 0); h.setAttribute('aria-valuemax', dur.toFixed(1));
    h.setAttribute('aria-valuenow', v.toFixed(1)); h.setAttribute('aria-valuetext', clock(v));
  }
  $('t-len').textContent = ((S.end - S.start) / S.speed).toFixed(1) + ' seconds';
}
function setEdge(which, t) {
  const gap = Math.min(.2, dur);
  if (which === 'start') S.start = clamp(t, 0, S.end - gap); else S.end = clamp(t, S.start + gap, dur);
  marks(); seek(S[which]);
}
function dragStrip(el, fn) {
  el.addEventListener('pointerdown', e => {
    e.stopPropagation(); el.setPointerCapture(e.pointerId);
    const go = ev => { const r = $('strip').getBoundingClientRect(); fn(clamp((ev.clientX - r.left) / r.width, 0, 1) * dur); };
    if (el.id === 'strip') go(e);
    el.onpointermove = go; el.onpointerup = el.onpointercancel = () => { el.onpointermove = null; };
  });
}
dragStrip($('strip'), seek);
for (const w of ['start', 'end']) {
  dragStrip($('h-' + w), t => setEdge(w, t));
  $('h-' + w).addEventListener('keydown', e => { const d = { ArrowLeft: -.1, ArrowRight: .1 }[e.key]; if (d) { e.preventDefault(); setEdge(w, S[w] + d); } });
}
document.querySelectorAll('[data-nudge]').forEach(b => b.onclick = () => { const [w, d] = b.dataset.nudge.split(','); setEdge(w, S[w] + +d); });
document.querySelectorAll('[data-here]').forEach(b => b.onclick = () => setEdge(b.dataset.here, video.currentTime));

/* ---------- controls ---------- */
const paints = [], paintAll = () => { paints.forEach(p => p()); sync(); };
function seg(id, get, set) {
  const el = $(id);
  el.addEventListener('click', e => { const b = e.target.closest('button'); if (b) { set(b.dataset.v); paintAll(); } });
  paints.push(() => el.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.v === String(get()))));
}
seg('tabs', () => tab, v => { const was = tab; tab = v; if (v === 'brush') chase(); if ((was === 'crop') !== (v === 'crop')) newFrame(); else draw(); });
seg('speed', () => S.speed, v => { S.speed = +v; video.playbackRate = S.speed; marks(); });
seg('ratio', () => S.ratio, v => {
  S.ratio = v;
  if (v === 'full') S.crop = { ...FULL };
  else if (v !== 'free') {
    const [a, b] = v.split(':').map(Number), r = a / b * vh / vw; // shape, in fractions of the frame
    const w = Math.min(1, r), h = w / r, cx = S.crop.x + S.crop.w / 2, cy = S.crop.y + S.crop.h / 2;
    S.crop = { w, h, x: clamp(cx - w / 2, 0, 1 - w), y: clamp(cy - h / 2, 0, 1 - h) };
  }
  layout();
});
seg('mode', () => S.mode, v => { S.mode = v; aiFailed = false; say(''); newFrame(); });
seg('quality', () => S.best ? 'best' : 'fast', v => { S.best = v === 'best'; aiFailed = false; say(''); newFrame(); });
seg('fill', () => S.fill, v => { if (v === 'photo') { $('photo').value = ''; $('photo').click(); if (!S.photo) return; } S.fill = v; draw(); });
seg('brush', () => brush.mode, v => { brush.mode = v; });
seg('reach', () => brush.reach, v => { brush.reach = v; });
seg('format', () => out.format, v => { out.format = v; });
seg('gif-size', () => out.gif, v => { out.gif = +v; });
seg('mp4-size', () => out.mp4, v => { out.mp4 = +v; });
seg('fps', () => out.fps, v => { out.fps = +v; });

const NOTES = {
  none: 'Pick what to keep and the rest goes. You can also erase by hand in Brush.',
  people: "Cuts out everyone in the shot. Best is for dark or crowded scenes: it takes about six times longer, with a 179 MB download the first time.",
  object: 'Finds whatever stands out most: a bride, a painting, a pet. Cleaner edges but much slower, with a 179 MB download the first time.',
  color: 'Tap the colour you want gone in the picture.',
};
const REACH = {
  follow: 'Paint over something and the mark follows it. If it leaves the picture, the mark goes too.',
  all: 'The mark stays in this spot for the whole clip.',
  on: 'The mark stays in this spot, starting from this moment.',
};
const cutting = s => s.amount > 0 && (s.strokes.length > 0 || isAI(s.mode) || (s.mode === 'color' && !!s.key));
function sync() {
  document.querySelectorAll('[data-panel]').forEach(p => p.hidden = p.dataset.panel !== tab);
  $('mode-note').textContent = NOTES[S.mode]; $('brush-note').textContent = REACH[brush.reach];
  $('bg-controls').hidden = S.mode === 'none' && !S.strokes.length;
  const kinds = S.mode === 'none' ? [] : ['any', S.mode === 'color' ? 'color' : 'ai', S.mode];
  document.querySelectorAll('[data-for]').forEach(e => e.hidden = !kinds.includes(e.dataset.for));
  $('fill-color').hidden = S.fill !== 'color';
  $('undo').disabled = $('clear').disabled = !S.strokes.length;
  const vals = { amount: S.amount * 100, tol: S.tol * 100, edge: S.edge * 100, soft: S.soft * 100, size: brush.size };
  for (const id in vals) {
    const v = Math.round(vals[id]);
    $(id).value = v;
    $(id).nextElementSibling.textContent = id === 'edge' ? (v ? (v < 0 ? 'Tighter ' : 'Looser ') + Math.abs(v) : 'As found') : id === 'amount' || id === 'size' ? v + '%' : v;
  }
  const gif = out.format === 'gif';
  $('gif-size').hidden = $('fps-row').hidden = !gif; $('mp4-size').hidden = $('sound-row').hidden = gif;
  $('matte-row').hidden = gif || S.fill !== 'clear' || !cutting(S);
  planText();
}
$('amount').oninput = e => { S.amount = e.target.value / 100; sync(); draw(); };
$('edge').oninput = e => { S.edge = e.target.value / 100; sync(); redoMask(); };
$('soft').oninput = e => { S.soft = e.target.value / 100; sync(); redoMask(); };
$('tol').oninput = e => { S.tol = e.target.value / 100; sync(); rekey(); };
$('size').oninput = e => { brush.size = +e.target.value; sync(); };
$('fill-color').oninput = e => { S.fillColor = e.target.value; draw(); };
$('photo').onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  try { S.photo = await createImageBitmap(f); S.fill = 'photo'; say(''); } catch { say("That photo couldn't be opened. Try a JPG or PNG."); }
  paintAll(); draw();
};
$('undo').onclick = () => { S.strokes.pop(); sync(); draw(); };
$('clear').onclick = () => { S.strokes = []; sync(); draw(); };
function rekey() { if (S.mode === 'color' && S.key && cur) { cur.alpha = colorAlpha(cur.frame, S); redoMask(); } }

/* touching the picture: pick a colour, or paint */
const at = e => { const r = view.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; };
view.addEventListener('pointerdown', e => {
  if (!cur || !e.isPrimary) return;
  if (tab === 'bg' && S.mode === 'color') {
    const [u, v] = at(e), { width: w, height: h } = cur.frame, sum = [0, 0, 0];
    const d = cur.frame.getContext('2d').getImageData(clamp(Math.round(u * w) - 2, 0, w - 5), clamp(Math.round(v * h) - 2, 0, h - 5), 5, 5).data;
    for (let i = 0; i < d.length; i += 4) for (let k = 0; k < 3; k++) sum[k] += d[i + k] / 25;
    S.key = { r: sum[0], g: sum[1], b: sum[2] }; rekey(); sync();
  } else if (tab === 'brush') {
    if (playing) stop();
    view.setPointerCapture(e.pointerId);
    const pt = ev => { const [a, b] = at(ev); return [S.crop.x + a * S.crop.w, S.crop.y + b * S.crop.h]; };
    const k = { mode: brush.mode, size: brush.size / 100 * S.crop.w, from: brush.reach === 'on' ? cur.t : -1, follow: brush.reach === 'follow', at: cur.t, pts: [pt(e)] };
    S.strokes.push(k); draw(); sync();
    view.onpointermove = ev => { k.pts.push(pt(ev)); draw(); };
    view.onpointerup = view.onpointercancel = () => { view.onpointermove = view.onpointerup = view.onpointercancel = null; chase(); };
  }
});
$('cropbox').addEventListener('pointerdown', e => {
  const box = $('cropbox'), h = e.target.dataset.h, r = view.getBoundingClientRect(), c0 = { ...S.crop }, x0 = e.clientX, y0 = e.clientY;
  if (S.ratio === 'full') { S.ratio = 'free'; paintAll(); }
  const lock = S.ratio === 'free' ? 0 : c0.w / c0.h, MIN = .08;
  box.setPointerCapture(e.pointerId);
  box.onpointermove = ev => {
    const dx = (ev.clientX - x0) / r.width, dy = (ev.clientY - y0) / r.height;
    if (!h) { S.crop = { ...c0, x: clamp(c0.x + dx, 0, 1 - c0.w), y: clamp(c0.y + dy, 0, 1 - c0.h) }; return layout(); }
    const west = h[1] === 'w', north = h[0] === 'n';
    const ax = west ? c0.x + c0.w : c0.x, ay = north ? c0.y + c0.h : c0.y; // the corner that stays put
    const maxW = west ? ax : 1 - ax, maxH = north ? ay : 1 - ay;
    let w = clamp(c0.w + (west ? -dx : dx), MIN, maxW), hh = clamp(c0.h + (north ? -dy : dy), MIN, maxH);
    if (lock) { w = Math.min(Math.max(w, MIN * Math.max(1, lock)), maxW, maxH * lock); hh = w / lock; }
    S.crop = { w, h: hh, x: west ? ax - w : ax, y: north ? ay - hh : ay }; layout();
  };
  box.onpointerup = box.onpointercancel = () => { box.onpointermove = null; };
});

/* ---------- opening ---------- */
let input = null, track = null, openId = 0;
$('file').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) open(f); };
async function open(f) {
  const id = ++openId;
  const bad = m => { if (id !== openId) return; $('open-error').textContent = m; $('open-error').hidden = false; if (file) say(m); };
  $('open-error').hidden = true;
  if (playing) stop();
  const inp = new Input({ formats: ALL_FORMATS, source: new BlobSource(f) });
  let trk;
  try {
    trk = await inp.getPrimaryVideoTrack();
    if (!trk) return bad('There is no video in that file. Choose another one.');
    if (!await trk.canDecode()) return bad("This browser can't read that type of video. Try a current version of Chrome, or save the video as MP4 (H.264) first.");
  } catch { return bad("That file couldn't be opened as a video. Choose another one."); }
  if (id !== openId) return;
  const old = url, u = URL.createObjectURL(f);
  const ok = await new Promise(r => { video.onloadeddata = () => r(true); video.onerror = () => r(false); video.src = u; video.load(); });
  if (id !== openId) return;
  if (!ok) { URL.revokeObjectURL(u); if (old) video.src = old; return bad("This browser can't play that video. Try saving it as MP4 (H.264) first."); }
  input?.dispose(); if (old) URL.revokeObjectURL(old);
  input = inp; track = trk; url = u; file = f; cur = null; aiFailed = false; greys = null; turn++; busy = again = false;
  dur = Number.isFinite(video.duration) ? video.duration : await inp.computeDuration([trk]);
  vw = video.videoWidth; vh = video.videoHeight;
  S = fresh(); S.end = dur; tab = 'trim'; say('');
  $('welcome').hidden = true; $('editor').hidden = $('another').hidden = $('export-open').hidden = false;
  paintAll(); marks(); heads(0);
  await newFrame(); thumbs();
}
async function thumbs() {
  const me = file;
  const c = $('thumbs'), x = c.getContext('2d'), n = clamp(Math.round(c.width / (96 * vw / vh)), 4, 12), tw = c.width / n;
  x.clearRect(0, 0, c.width, c.height);
  try {
    const sink = new CanvasSink(track, { height: 96, poolSize: 1 });
    for (let i = 0; i < n && me === file && !exporting; i++) {
      const g = await sink.getCanvas(dur * (i + .5) / n);
      if (g && me === file) { const k = Math.max(tw / g.canvas.width, 1), cw = tw / k; x.drawImage(g.canvas, (g.canvas.width - cw) / 2, 0, cw, 96 / k, i * tw, 0, tw, 96); }
    }
  } catch (e) { console.warn('thumbnails', e); }
}

/* ---------- export ---------- */
const plan = () => {
  const gif = out.format === 'gif', cw = S.crop.w * vw, ch = S.crop.h * vh;
  const k = Math.min(1, (gif ? out.gif : out.mp4) / Math.max(cw, ch)), fit = v => gif ? Math.max(1, Math.round(v)) : Math.max(2, Math.round(v / 2) * 2);
  return { gif, w: fit(cw * k), h: fit(ch * k), secs: (S.end - S.start) / S.speed };
};
function planText() {
  if (!file) return;
  const p = plan();
  $('plan').textContent = `${p.w} × ${p.h}, ${p.secs.toFixed(1)} seconds.` + (p.gif && p.secs > 12 ? ' That is long for a GIF, so the file will be large. MP4 will be much smaller.' : '');
}
const show = id => { for (const k of ['opts', 'working', 'done']) $(k).hidden = k !== id; };
let cancelled = false, resultUrl = null;
function clearResult() { $('result').replaceChildren(); if (resultUrl) URL.revokeObjectURL(resultUrl); resultUrl = null; }
$('export-open').onclick = () => { if (playing) stop(); $('export-error').hidden = true; show('opts'); sync(); $('sheet').showModal(); };
$('sheet').addEventListener('cancel', e => { if (exporting) { e.preventDefault(); $('cancel').click(); } });
$('sheet').addEventListener('close', () => {
  if ($('sheet').open) return; // this event arrives late: a new export may already be running
  cancelled = true; clearResult(); newFrame(); });
$('cancel').onclick = () => { cancelled = true; $('work-note').textContent = 'Stopping…'; };
$('back').onclick = () => $('sheet').close();

async function clipAudio(s) { // the trimmed, sped-up sound as one buffer
  const a = await input.getPrimaryAudioTrack();
  if (!a || !await a.canDecode()) return null;
  const sr = await a.getSampleRate(), ch = Math.min(2, await a.getNumberOfChannels()), n = Math.ceil((s.end - s.start) * sr);
  const buf = new AudioBuffer({ length: n, numberOfChannels: ch, sampleRate: sr });
  for await (const { buffer, timestamp } of new AudioBufferSink(a).buffers(s.start, s.end)) {
    if (cancelled) return null;
    const off = Math.round((timestamp - s.start) * sr);
    for (let c = 0; c < ch; c++) { const d = buffer.getChannelData(c).subarray(Math.max(0, -off), Math.max(0, n - off)); if (d.length) buf.copyToChannel(d, c, Math.max(0, off)); }
  }
  const rate = sr === 44100 ? 44100 : 48000, ctx = new OfflineAudioContext(ch, Math.ceil(n / sr / s.speed * rate), rate), src = ctx.createBufferSource();
  src.buffer = buf; src.playbackRate.value = s.speed; src.connect(ctx.destination); src.start();
  return ctx.startRendering();
}

const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map(v => (v + .5) * 16);
function gifWriter(w, h, fps, see, dither) {
  const gif = GIFEncoder({ initialCapacity: 1 << 20 }), n = w * h;
  let last = null, i = 0;
  return {
    size: () => gif.bytesView().length,
    add(rgba) {
      const hide = new Uint8Array(n); let solid = 0;
      for (let p = 0, j = 0; p < n; p++, j += 4) {
        if (see) { // GIF pixels are fully on or off; a fine pattern stands in for part-removed
          hide[p] = rgba[j + 3] < (dither ? BAYER[(Math.floor(p / w) & 3) * 4 + (p % w & 3)] : 128) ? 1 : 0;
        } else if (last) { // unchanged pixels are skipped, which keeps the file small
          hide[p] = Math.abs(rgba[j] - last[j]) < 6 && Math.abs(rgba[j + 1] - last[j + 1]) < 6 && Math.abs(rgba[j + 2] - last[j + 2]) < 6 ? 1 : 0;
          if (!hide[p]) { last[j] = rgba[j]; last[j + 1] = rgba[j + 1]; last[j + 2] = rgba[j + 2]; }
        }
        rgba[j + 3] = 255; solid += 1 - hide[p];
      }
      if (!see && !last) last = rgba.slice();
      const all = new Uint32Array(rgba.buffer, rgba.byteOffset, n), used = new Uint32Array(Math.max(1, solid));
      for (let p = 0, q = 0; p < n; p++) if (!hide[p]) used[q++] = all[p];
      const palette = quantize(new Uint8ClampedArray(used.buffer), 255), index = applyPalette(rgba, palette), clear = palette.length;
      palette.push([0, 0, 0]);
      for (let p = 0; p < n; p++) if (hide[p]) index[p] = clear;
      const delay = (Math.round(100 * (i + 1) / fps) - Math.round(100 * i / fps)) * 10; i++; // GIF time runs in hundredths
      gif.writeFrame(index, w, h, { palette, transparent: true, transparentIndex: clear, delay, dispose: see ? 2 : 1 });
    },
    finish() { gif.finish(); return new Blob([gif.bytesView()], { type: 'image/gif' }); },
  };
}

$('go').onclick = async () => {
  if (exporting) return;
  const s = { ...S, strokes: S.strokes.slice() }, { gif, w, h, secs } = plan(), cut = cutting(s), see = gif && cut && s.fill === 'clear';
  let wake = null, output = null;
  exporting = true; cancelled = false;
  $('export-error').hidden = true; $('bar').value = 0; $('work-title').textContent = gif ? 'Making your GIF' : 'Making your MP4';
  $('work-note').textContent = 'Keep this screen open.'; show('working');
  onLoadProgress = m => { $('work-note').textContent = m; };
  try {
    await chase(m => { if (m) $('work-note').textContent = m; });
    if (cancelled) throw new Error('cancelled');
    wake = await navigator.wakeLock?.request('screen').catch(() => null);
    const native = (await track.computePacketStats(120)).averagePacketRate || 30;
    const fps = gif ? out.fps : clamp(Math.round(native * Math.min(1, s.speed) * 100) / 100, 8, 30);
    const count = Math.max(1, Math.round(secs * fps)), firstT = await track.getFirstTimestamp();
    const times = Array.from({ length: count }, (_, i) => Math.max(firstT, s.start + i / fps * s.speed));
    const fw = await track.getDisplayWidth(), fh = await track.getDisplayHeight(), c = s.crop;
    const crop = { left: Math.round(c.x * fw), top: Math.round(c.y * fh), width: Math.max(2, Math.round(c.w * fw)), height: Math.max(2, Math.round(c.h * fh)) };
    // the cutout tools see the full-quality picture, even when the GIF is small
    const up = isAI(s.mode) ? Math.max(1, Math.min(AI_SIZE, Math.max(crop.width, crop.height)) / Math.max(w, h)) : 1;
    const sink = new CanvasSink(track, { width: Math.round(w * up), height: Math.round(h * up), fit: 'fill', crop, poolSize: 2 });
    const board = canvasOf(w, h), bx = board.getContext('2d', { willReadFrequently: gif });
    let writer, vsrc, asrc, sound = null, sent = 0, lostSound = false;
    if (gif) writer = gifWriter(w, h, fps, see, s.amount < 1);
    else {
      const quality = new Quality('high');
      const codec = await getFirstEncodableVideoCodec(['avc', 'hevc', 'vp9', 'av1'], { width: w, height: h, quality });
      if (!codec) throw new Error('encoder');
      output = new Output({ format: new Mp4OutputFormat(), target: new BufferTarget() });
      vsrc = new CanvasSource(board, { codec, quality }); output.addVideoTrack(vsrc);
      if ($('sound').checked) {
        try {
          sound = await clipAudio(s);
          const ac = sound && await getFirstEncodableAudioCodec(['aac', 'opus'], { numberOfChannels: sound.numberOfChannels, sampleRate: sound.sampleRate, quality });
          if (ac) { asrc = new AudioBufferSource({ codec: ac, quality }); output.addAudioTrack(asrc); } else { lostSound = !!sound; sound = null; }
        } catch (e) { console.warn('sound', e); sound = null; lostSound = true; }
      }
      await output.start();
    }
    const pushSound = async until => { // second by second, alongside the picture
      while (sound && sent < sound.length && sent / sound.sampleRate <= until) {
        const n = Math.min(sound.sampleRate, sound.length - sent), b = new AudioBuffer({ length: n, numberOfChannels: sound.numberOfChannels, sampleRate: sound.sampleRate });
        for (let k = 0; k < sound.numberOfChannels; k++) b.copyToChannel(sound.getChannelData(k).subarray(sent, sent + n), k);
        await asrc.add(b); sent += n;
      }
    };
    let i = 0, began = 0, have = false;
    for await (const got of sink.canvasesAtTimestamps(times)) {
      if (cancelled) throw new Error('cancelled');
      if (got) {
        const alpha = cut ? await findAlpha(got.canvas, s, !have) : null;
        have = true;
        compose(bx, w, h, { frame: got.canvas, keep: alpha && keepCanvas(alpha, s), t: times[i] }, s, { matte: see ? null : gif ? '#000' : $('matte-color').value });
      }
      if (!have) throw new Error('frames');
      if (cancelled) throw new Error('cancelled');
      if (gif) writer.add(bx.getImageData(0, 0, w, h).data);
      else { await pushSound(i / fps); await vsrc.add(i / fps, 1 / fps); }
      i++;
      if (i === 1) began = performance.now();
      $('bar').value = i / count;
      const left = i > 3 ? (performance.now() - began) / (i - 1) * (count - i) / 1000 : 0;
      const eta = left > 90 ? `, about ${Math.round(left / 60)} minutes left` : left > 3 ? `, about ${Math.round(left)} seconds left` : '';
      $('work-note').textContent = `Frame ${i} of ${count}${eta}.` + (gif && i > 3 ? ` Heading for ${mb(writer.size() / i * count)}.` : '');
      if (gif || i % 8 === 0) await breathe();
    }
    let blob;
    if (gif) blob = writer.finish();
    else { await pushSound(Infinity); await output.finalize(); blob = new Blob([output.target.buffer], { type: 'video/mp4' }); output = null; }
    finish(blob, gif, w, h, secs, lostSound);
  } catch (e) {
    try { await output?.cancel(); } catch {}
    show('opts');
    if (e.message !== 'cancelled') {
      console.error(e);
      $('export-error').hidden = false;
      $('export-error').textContent = e.message === 'encoder' ? "This browser can't make MP4s. Make a GIF instead, or open Cutaway in Chrome."
        : isAI(s.mode) && ['download', 'worker'].includes(e.message) ? aiTrouble(e)
        : "That didn't finish. Try a smaller size or a shorter clip.";
    }
  } finally { exporting = false; onLoadProgress = sayAI; wake?.release?.().catch(() => {}); }
};
function finish(blob, gif, w, h, secs, lostSound) {
  clearResult();
  resultUrl = URL.createObjectURL(blob);
  const el = document.createElement(gif ? 'img' : 'video');
  if (gif) el.alt = 'Your finished GIF'; else Object.assign(el, { controls: true, loop: true, playsInline: true });
  el.src = resultUrl; $('result').append(el);
  const name = file.name.replace(/\.[^.]*$/, '') + '-cutaway' + (gif ? '.gif' : '.mp4');
  $('save').href = resultUrl; $('save').download = name;
  $('done-note').textContent = `${mb(blob.size)}, ${w} × ${h}, ${secs.toFixed(1)} seconds.` + (lostSound ? " The sound couldn't be included." : '');
  const f = new File([blob], name, { type: blob.type });
  $('share').hidden = !navigator.canShare?.({ files: [f] });
  $('share').onclick = () => navigator.share({ files: [f] }).catch(() => {});
  show('done');
}

/* ---------- start ---------- */
paintAll();
if ('serviceWorker' in navigator) {
  navigator.serviceWorker.register('sw.js').then(() => navigator.serviceWorker.ready).then(() => {
    // One quick reload on the very first visit, so the AI can use every core.
    if (!crossOriginIsolated && !file && !sessionStorage.reloaded) { sessionStorage.reloaded = 1; location.reload(); }
  }).catch(() => {});
}
