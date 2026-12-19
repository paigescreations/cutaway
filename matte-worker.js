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
let current = null; // { name, session } - one at a time, phones are short on memory
let rec = null;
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
const freshRec = () => [0, 1, 2, 3].map(() => new T('float32', new Float32Array(1), [1, 1, 1, 1]));

async function hasGpu() {
  try { return !!(navigator.gpu && await navigator.gpu.requestAdapter()); } catch { return false; }
}

async function load(name) {
  if (current?.name === name) return;
  if (current) { const s = current.session; current = null; await s.release(); }
  const bytes = await fetchModel(name);
  postMessage({ type: 'progress', name, pct: 100 });
  // The people model gives wrong answers on the graphics chip (WebGPU) and is no
  // faster there, so it always runs on the processor. The object model is right on both.
  const order = name === 'object' && await hasGpu() ? ['webgpu', 'wasm'] : ['wasm'];
  let failure;
  for (const ep of order) {
    try { current = { name, session: await create(bytes, ep) }; rec = null; return; }
    catch (err) { failure = err; console.warn('engine', ep, err?.message); }
  }
  throw failure;
}

async function runPeople(session, px, w, h, r) {
  const inner = Math.min(1, 416 / Math.max(w, h));
  const o = await session.run({
    src: new T('float32', px, [1, 3, h, w]), r1i: r[0], r2i: r[1], r3i: r[2], r4i: r[3],
    downsample_ratio: new T('float32', new Float32Array([inner]), [1]),
  });
  return { pha: await o.pha.getData(), rec: [o.r1o, o.r2o, o.r3o, o.r4o] };
}

function pixels(bitmap, w, h, mean) {
  canvas.width = w; canvas.height = h;
  ctx.drawImage(bitmap, 0, 0, w, h);
  const d = ctx.getImageData(0, 0, w, h).data, n = w * h, out = new Float32Array(3 * n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    out[i] = d[j] / 255 - mean; out[i + n] = d[j + 1] / 255 - mean; out[i + 2 * n] = d[j + 2] / 255 - mean;
  }
  return out;
}

async function matte({ bitmap, name, reset, long }) {
  const { session } = current;
  if (name === 'people') {
    const k = Math.min(1, long / Math.max(bitmap.width, bitmap.height));
    const w = Math.max(32, Math.round(bitmap.width * k / 8) * 8), h = Math.max(32, Math.round(bitmap.height * k / 8) * 8);
    const px = pixels(bitmap, w, h, 0);
    const key = w + 'x' + h;
    // This model remembers earlier frames, which stops flicker. From a cold
    // start, show it the same frame a few times so it settles.
    let passes = 1;
    if (reset || !rec || rec.key !== key) { rec = { key, r: freshRec() }; passes = 3; }
    let pha;
    for (let i = 0; i < passes; i++) { const o = await runPeople(session, px, w, h, rec.r); pha = o.pha; rec.r = o.rec; }
    const a = new Uint8ClampedArray(w * h);
    for (let i = 0; i < a.length; i++) a[i] = pha[i] * 255;
    return { a, w, h };
  }
  const S = 1024;
  const o = await session.run({ [session.inputNames[0]]: new T('float32', pixels(bitmap, S, S, 0.5), [1, 3, S, S]) });
  const p = await o[session.outputNames[0]].getData();
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < S * S; i++) { if (p[i] < lo) lo = p[i]; if (p[i] > hi) hi = p[i]; }
  const a = new Uint8ClampedArray(S * S), g = 255 / Math.max(1e-6, hi - lo);
  for (let i = 0; i < a.length; i++) a[i] = (p[i] - lo) * g;
  return { a, w: S, h: S };
}

let queue = Promise.resolve();
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      await load(data.name);
      const t = performance.now();
      const r = await matte(data);
      postMessage({ type: 'matte', id: data.id, ...r, ms: performance.now() - t }, [r.a.buffer]);
    } catch (err) {
      console.error(err);
      postMessage({ type: 'error', id: data.id, message: err?.message === 'download' ? 'download' : String(err?.message || err) });
    } finally { data.bitmap.close(); }
  });
};
