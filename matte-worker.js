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

function read(bitmap, w, h) {
  canvas.width = w; canvas.height = h;
  ctx.drawImage(bitmap, 0, 0, w, h);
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
async function people(which, d, w, h) {
  const key = w + 'x' + h;
  let m = memory[which], passes = 1, pha;
  if (m?.key !== key) { m = memory[which] = { key, r: [0, 1, 2, 3].map(() => new T('float32', new Float32Array(1), [1, 1, 1, 1])) }; passes = 3; }
  const src = tensor(d, w, h), ratio = new T('float32', new Float32Array([Math.min(1, (h > 700 || w > 700 ? 512 : 416) / Math.max(w, h))]), [1]);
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

async function matte({ bitmap, name, reset, best, quick }) {
  if (reset) memory = {};
  if (name === 'object') {
    const p = await object(bitmap), a = new Uint8ClampedArray(S * S);
    for (let i = 0; i < a.length; i++) a[i] = p[i] * 255;
    return { a, w: S, h: S };
  }
  // quick = while playing. Otherwise look closer, and in dim light look again at a
  // brightened copy: each look finds people the other misses.
  const k = (quick ? 640 : 1024) / Math.max(bitmap.width, bitmap.height);
  const w = Math.max(32, Math.round(bitmap.width * k / 8) * 8), h = Math.max(32, Math.round(bitmap.height * k / 8) * 8);
  const d = read(bitmap, w, h), g = lift(d);
  const keep = Float32Array.from(await people(quick ? 'quick' : 'plain', d, w, h));
  const add = (x, i) => { if (x > keep[i]) keep[i] = x; };
  if (!quick && g < .85) { brighten(d, g); const p = await people('bright', d, w, h); for (let i = 0; i < keep.length; i++) add(p[i], i); }
  if (!quick && best) {
    const p = await object(bitmap);
    for (let y = 0, i = 0; y < h; y++) {
      const fy = Math.min(S - 1.001, Math.max(0, (y + .5) * S / h - .5)), y0 = fy | 0, v = fy - y0;
      for (let x = 0; x < w; x++, i++) {
        const fx = Math.min(S - 1.001, Math.max(0, (x + .5) * S / w - .5)), x0 = fx | 0, u = fx - x0, o = y0 * S + x0;
        add((p[o] * (1 - u) + p[o + 1] * u) * (1 - v) + (p[o + S] * (1 - u) + p[o + S + 1] * u) * v, i);
      }
    }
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
