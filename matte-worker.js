// Runs the cutout AI off the main thread. In: a picture. Out: how much of each
// pixel to keep (0 = background, 255 = subject).
import * as ort from './vendor/ort.webgpu.min.mjs';
ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, Math.max(1, (navigator.hardwareConcurrency || 4) >> 1)) : 1;
ort.env.logLevel = 'error';

const FILES = {
  people: { parts: ['models/rvm.onnx'], size: 14975696 },
  object: { parts: ['models/isnet.part0', 'models/isnet.part1', 'models/isnet.part2', 'models/isnet.part3'], size: 178648008 },
};
const T = ort.Tensor;
const models = new Map();  // loaded tools, by name
let memory = {};           // what the people model remembers of earlier frames
const canvas = new OffscreenCanvas(1, 1);
const ctx = canvas.getContext('2d', { willReadFrequently: true });

async function fetchModel(name) {
  const { parts, size } = FILES[name];
  const out = new Uint8Array(size);
  let at = 0, shown = -1;
  for (const p of parts) {
    const res = await fetch(new URL(p, import.meta.url));
    if (!res.ok) throw new Error('download');
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (at + value.length > size) throw new Error('download');
      out.set(value, at); at += value.length;
      const pct = Math.floor(at / size * 100);
      if (pct !== shown) { shown = pct; postMessage({ type: 'progress', name, pct }); }
    }
  }
  if (at !== size) throw new Error('download');
  return out;
}

const create = (bytes, ep) => ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: 'all' });

async function hasGpu() {
  try { return !!(navigator.gpu && await navigator.gpu.requestAdapter()); } catch { return false; }
}

async function load(names) {
  for (const [name, s] of models) if (!names.includes(name)) { models.delete(name); await s.release(); } // phones are short on memory
  for (const name of names) {
    if (models.has(name)) continue;
    const bytes = await fetchModel(name);
    postMessage({ type: 'progress', name, pct: 100 });
    // The people model gives wrong answers on the graphics chip (WebGPU) and is no
    // faster there, so it always runs on the processor. The object model is right on both.
    const order = name === 'object' && await hasGpu() ? ['webgpu', 'wasm'] : ['wasm'];
    let failure;
    for (const ep of order) {
      try { models.set(name, await create(bytes, ep)); break; }
      catch (err) { failure = err; console.warn('engine', ep, err?.message); }
    }
    if (!models.has(name)) throw failure;
  }
}

function read(bitmap, w, h, [x, y, cw, ch] = [0, 0, 1, 1]) { // the last part picks a piece of the picture, as fractions
  canvas.width = w; canvas.height = h;
  ctx.drawImage(bitmap, x * bitmap.width, y * bitmap.height, cw * bitmap.width, ch * bitmap.height, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h).data;
}
function tensor(d, w, h, mean = 0) {
  const n = w * h, out = new Float32Array(3 * n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    out[i] = d[j] / 255 - mean; out[i + n] = d[j + 1] / 255 - mean; out[i + 2 * n] = d[j + 2] / 255 - mean;
  }
  return new T('float32', out, [1, 3, h, w]);
}
const lum = (d, i) => .299 * d[i] + .587 * d[i + 1] + .114 * d[i + 2];
// How much to lift a dark picture: 1 = leave it, smaller = brighter.
function lift(d) {
  let s = 0, n = 0;
  for (let i = 0; i < d.length; i += 16, n++) s += Math.log(1 + lum(d, i));
  return Math.min(1, Math.max(.4, Math.log(.42) / Math.log(Math.min(.99, Math.max(.01, (Math.exp(s / n) - 1) / 255)))));
}
function brighten(d, g) {
  const gain = new Float32Array(256);
  for (let y = 0; y < 256; y++) gain[y] = Math.pow(Math.max(1, y) / 255, g - 1);
  for (let i = 0; i < d.length; i += 4) { const k = gain[lum(d, i) | 0]; d[i] *= k; d[i + 1] *= k; d[i + 2] *= k; }
}

// This model remembers earlier frames, which stops flicker. From a cold start,
// show it the same frame a few times so it settles.
async function people(which, d, w, h, look = h > 700 || w > 700 ? 512 : 416) {
  const key = w + 'x' + h;
  let m = memory[which], passes = 1, pha;
  if (m?.key !== key) { m = memory[which] = { key, r: [0, 1, 2, 3].map(() => new T('float32', new Float32Array(1), [1, 1, 1, 1])) }; passes = 3; }
  const src = tensor(d, w, h), ratio = new T('float32', new Float32Array([Math.min(1, look / Math.max(w, h))]), [1]);
  for (let i = 0; i < passes; i++) {
    const o = await models.get('people').run({ src, r1i: m.r[0], r2i: m.r[1], r3i: m.r[2], r4i: m.r[3], downsample_ratio: ratio });
    pha = o.pha.data; m.r = [o.r1o, o.r2o, o.r3o, o.r4o];
  }
  return pha;
}
const S = 1024;
async function object(bitmap) {
  const s = models.get('object'), o = await s.run({ [s.inputNames[0]]: tensor(read(bitmap, S, S), S, S, .5) });
  const p = await o[s.outputNames[0]].getData();
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < S * S; i++) { if (p[i] < lo) lo = p[i]; if (p[i] > hi) hi = p[i]; }
  const a = new Float32Array(S * S), g = 1 / Math.max(1e-6, hi - lo);
  for (let i = 0; i < a.length; i++) a[i] = (p[i] - lo) * g;
  return a;
}

// Best only: go over the picture in four overlapping close-ups, which finds people
// who are small or far back. Each close-up fades out at its inner edges, so no seams show.
const Z = .6, FADE = .08;
async function closeUps(bitmap, g, w, h, add) {
  const tw = Math.round(w * Z / 8) * 8, th = Math.round(h * Z / 8) * 8;
  const rw = Math.round(tw * 1.25 / 8) * 8, rh = Math.round(th * 1.25 / 8) * 8;
  const fx = new Float32Array(tw), fy = new Float32Array(th);
  for (let t = 0; t < 4; t++) {
    const x0 = t & 1 ? w - tw : 0, y0 = t & 2 ? h - th : 0;
    const d = read(bitmap, rw, rh, [x0 / w, y0 / h, tw / w, th / h]);
    if (g < .85) brighten(d, g);
    const p = await people('zoom' + t, d, rw, rh, 512);
    for (let x = 0; x < tw; x++) fx[x] = Math.min(1, (t & 1 ? x : tw - 1 - x) / (w * FADE));
    for (let y = 0; y < th; y++) fy[y] = Math.min(1, (t & 2 ? y : th - 1 - y) / (h * FADE));
    for (let y = 0; y < th; y++) {
      const sy = Math.min(rh - 1, (y + .5) * rh / th | 0) * rw;
      for (let x = 0; x < tw; x++) add(p[sy + Math.min(rw - 1, (x + .5) * rw / tw | 0)] * Math.min(fx[x], fy[y]), (y + y0) * w + x + x0);
    }
  }
}

// The object model also picks up furniture and signs. Keep only pieces that overlap
// someone already found (a skirt, a bouquet, a guitar).
function attached(obj, keep, w, h) {
  const seen = new Uint8Array(w * h), piece = new Int32Array(w * h);
  for (let s = 0; s < obj.length; s++) {
    if (seen[s] || !(obj[s] > 0)) continue;
    let n = 1, hit = 0;
    const visit = j => { if (!seen[j] && obj[j] > 0) { seen[j] = 1; piece[n++] = j; } };
    piece[0] = s; seen[s] = 1;
    for (let q = 0; q < n; q++) {
      const i = piece[q], x = i % w;
      if (keep[i] > .5) hit++;
      if (x) visit(i - 1);
      if (x < w - 1) visit(i + 1);
      if (i >= w) visit(i - w);
      if (i + w < obj.length) visit(i + w);
    }
    if (hit < n * .1) for (let q = 0; q < n; q++) obj[piece[q]] = 0;
  }
}

// The largest (or smallest) value within r pixels, across then down.
function around(src, w, h, r, pick) {
  const mid = new Float32Array(src.length), out = new Float32Array(src.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = src[y * w + x];
    for (let k = Math.max(0, x - r), e = Math.min(w - 1, x + r); k <= e; k++) v = pick(v, src[y * w + k]);
    mid[y * w + x] = v;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = mid[y * w + x];
    for (let k = Math.max(0, y - r), e = Math.min(h - 1, y + r); k <= e; k++) v = pick(v, mid[k * w + x]);
    out[y * w + x] = v;
  }
  return out;
}

async function matte({ bitmap, name, reset, best, quick }) {
  if (reset) memory = {};
  if (name === 'object') {
    const p = await object(bitmap), a = new Uint8ClampedArray(S * S);
    for (let i = 0; i < a.length; i++) a[i] = p[i] * 255;
    return { a, w: S, h: S };
  }
  // quick = while playing. Otherwise look closer, and in dim light look twice more
  // at a brightened copy, coarse then fine: each look finds people the others miss.
  const k = (quick ? 640 : 1024) / Math.max(bitmap.width, bitmap.height);
  const w = Math.max(32, Math.round(bitmap.width * k / 8) * 8), h = Math.max(32, Math.round(bitmap.height * k / 8) * 8);
  const d = read(bitmap, w, h), g = lift(d);
  const light = new Uint8Array(w * h);
  for (let i = 0; i < light.length; i++) light[i] = lum(d, i * 4);
  const keep = Float32Array.from(await people(quick ? 'quick' : 'plain', d, w, h));
  const add = (x, i) => { if (x > keep[i]) keep[i] = x; };
  if (!quick && g < .85) {
    brighten(d, g);
    for (const [which, look] of [['bright', 512], ['fine', 820]]) { const p = await people(which, d, w, h, look); for (let i = 0; i < keep.length; i++) add(p[i], i); }
  }
  if (!quick && best) {
    await closeUps(bitmap, g, w, h, add);
    // Where the picture is dark it half-sees furniture, so only trust what it is sure
    // of. Where it is light, its half-sure areas are real (a pale skirt).
    const p = await object(bitmap), obj = new Float32Array(w * h);
    for (let y = 0, i = 0; y < h; y++) {
      const fy = Math.min(S - 1.001, Math.max(0, (y + .5) * S / h - .5)), y0 = fy | 0, v = fy - y0;
      for (let x = 0; x < w; x++, i++) {
        const fx = Math.min(S - 1.001, Math.max(0, (x + .5) * S / w - .5)), x0 = fx | 0, u = fx - x0, o = y0 * S + x0;
        const doubt = Math.min(1, Math.max(0, (58 - light[i]) / 25));
        obj[i] = ((p[o] * (1 - u) + p[o + 1] * u) * (1 - v) + (p[o + S] * (1 - u) + p[o + S + 1] * u) * v - .1 - .3 * doubt) / (.45 - .15 * doubt);
      }
    }
    attached(obj, keep, w, h);
    for (let i = 0; i < obj.length; i++) add(Math.min(1, obj[i]), i);
  }
  // Fill small see-through patches inside a person, without growing the outline.
  if (!quick) {
    const reach = Math.max(2, Math.round(Math.max(w, h) / 170));
    const full = around(around(keep, w, h, reach, Math.max), w, h, reach, Math.min);
    for (let i = 0; i < keep.length; i++) if (keep[i] > .06) add(full[i], i);
  }
  // Half-sure areas (a dress in shadow) become solid, faint smudges go.
  const a = new Uint8ClampedArray(w * h);
  for (let i = 0; i < a.length; i++) a[i] = (keep[i] - .12) / .45 * 255;
  return { a, w, h };
}

let queue = Promise.resolve();
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      await load(data.name === 'people' && data.best && !data.quick ? ['people', 'object'] : data.quick && models.has('people') ? [...models.keys()] : [data.name]);
      const t = performance.now();
      const r = await matte(data);
      postMessage({ type: 'matte', id: data.id, ...r, ms: performance.now() - t }, [r.a.buffer]);
    } catch (err) {
      console.error(err);
      postMessage({ type: 'error', id: data.id, message: err?.message === 'download' ? 'download' : String(err?.message || err) });
    } finally { data.bitmap.close(); }
  });
};
