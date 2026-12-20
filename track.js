// Makes a brush mark follow whatever was painted. Works on small grey copies of
// the frames: pick textured spots under the mark, find each one in the next
// frame, then move the mark the way most of them moved.

// A grey picture plus half-size copies, for finding big movements first.
export function pyramid(rgba, w, h) {
  const g = new Float32Array(w * h);
  let sum = 0;
  for (let i = 0, j = 0; i < g.length; i++, j += 4) sum += g[i] = (.299 * rgba[j] + .587 * rgba[j + 1] + .114 * rgba[j + 2]) / 255;
  // brighten dark frames so there is something to hold on to
  const k = Math.min(1, Math.max(.45, Math.log(.45) / Math.log(Math.max(.02, Math.min(.98, sum / g.length)))));
  for (let i = 0; i < g.length; i++) g[i] = Math.pow(g[i], k) * 255;
  const levels = [{ g, w, h }];
  while (levels.length < 4 && Math.min(levels.at(-1).w, levels.at(-1).h) > 40) {
    const a = levels.at(-1), W = a.w >> 1, H = a.h >> 1, b = new Float32Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const o = 2 * y * a.w + 2 * x;
      b[y * W + x] = (a.g[o] + a.g[o + 1] + a.g[o + a.w] + a.g[o + a.w + 1]) / 4;
    }
    levels.push({ g: b, w: W, h: H });
  }
  return levels;
}

const sample = ({ g, w, h }, x, y) => {
  x = Math.min(w - 1.001, Math.max(0, x)); y = Math.min(h - 1.001, Math.max(0, y));
  const x0 = x | 0, y0 = y | 0, u = x - x0, v = y - y0, o = y0 * w + x0;
  return (g[o] * (1 - u) + g[o + 1] * u) * (1 - v) + (g[o + w] * (1 - u) + g[o + w + 1] * u) * v;
};

const R = 5, N = (2 * R + 1) ** 2;
const patch = new Float32Array(N), gx = new Float32Array(N), gy = new Float32Array(N);
// Where did the spot at (x, y) in frame A go in frame B? (pyramidal Lucas-Kanade)
function follow(A, B, x, y) {
  let dx = 0, dy = 0, err = 0;
  for (let l = A.length - 1; l >= 0; l--) {
    const a = A[l], b = B[l], s = 1 / (1 << l), px = (x + .5) * s - .5, py = (y + .5) * s - .5;
    let xx = 0, xy = 0, yy = 0;
    for (let j = -R, i = 0; j <= R; j++) for (let k = -R; k <= R; k++, i++) {
      patch[i] = sample(a, px + k, py + j);
      const u = gx[i] = (sample(a, px + k + 1, py + j) - sample(a, px + k - 1, py + j)) / 2;
      const v = gy[i] = (sample(a, px + k, py + j + 1) - sample(a, px + k, py + j - 1)) / 2;
      xx += u * u; xy += u * v; yy += v * v;
    }
    const det = xx * yy - xy * xy;
    if (l < A.length - 1) { dx *= 2; dy *= 2; }
    if (det < 1e-3 * N) { if (!l) return null; continue; }
    for (let it = 0; it < 12; it++) {
      let ex = 0, ey = 0; err = 0;
      for (let j = -R, i = 0; j <= R; j++) for (let k = -R; k <= R; k++, i++) {
        const d = patch[i] - sample(b, px + dx + k, py + dy + j);
        ex += d * gx[i]; ey += d * gy[i]; err += Math.abs(d);
      }
      const mx = (yy * ex - xy * ey) / det, my = (xx * ey - xy * ex) / det;
      dx += mx; dy += my;
      if (mx * mx + my * my < 1e-3) break;
    }
  }
  const nx = x + dx, ny = y + dy;
  if (nx < 0 || ny < 0 || nx > A[0].w - 1 || ny > A[0].h - 1 || err / N > 22) return null;
  return [nx, ny];
}

// Moves are stored as [a, b, tx, ty]: turn + scale + slide.
export const move = ([a, b, tx, ty], x, y) => [a * x - b * y + tx, b * x + a * y + ty];
const chain = (n, m) => [n[0] * m[0] - n[1] * m[1], n[1] * m[0] + n[0] * m[1], n[0] * m[2] - n[1] * m[3] + n[2], n[1] * m[2] + n[0] * m[3] + n[3]];

function spots(pic, inside, box) { // the most textured points under the mark
  const { g, w, h } = pic, found = [];
  const step = Math.max(2, Math.sqrt((box[2] - box[0]) * (box[3] - box[1]) / 500));
  for (let y = Math.max(3, box[1]); y < Math.min(h - 3, box[3]); y += step) for (let x = Math.max(3, box[0]); x < Math.min(w - 3, box[2]); x += step) {
    if (!inside(x, y)) continue;
    const X = x | 0, Y = y | 0; let xx = 0, yy = 0, xy = 0;
    for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) {
      const o = Math.min(h - 2, Math.max(1, Y + j)) * w + Math.min(w - 2, Math.max(1, X + i)), u = g[o + 1] - g[o - 1], v = g[o + w] - g[o - w];
      xx += u * u; yy += v * v; xy += u * v;
    }
    found.push([(xx + yy - Math.sqrt((xx - yy) ** 2 + 4 * xy * xy)) / 2, X, Y]);
  }
  found.sort((p, q) => q[0] - p[0]);
  return found.filter(p => p[0] > 40).slice(0, 80);
}

const median = v => v.sort((a, b) => a - b)[v.length >> 1];
function agree(pairs) { // the movement most spots share
  let best = [], tol = 1.6;
  const test = m => pairs.filter(([x, y, u, v]) => { const [p, q] = move(m, x, y); return (p - u) ** 2 + (q - v) ** 2 < tol * tol; });
  const mid = [1, 0, median(pairs.map(p => p[2] - p[0])), median(pairs.map(p => p[3] - p[1]))];
  best = test(mid); let from = mid, seed = 7;
  const rnd = n => (seed = seed * 48271 % 2147483647) % n;
  for (let i = 0; i < 80 && pairs.length > 5; i++) {
    const p = pairs[rnd(pairs.length)], q = pairs[rnd(pairs.length)], x = q[0] - p[0], y = q[1] - p[1], d = x * x + y * y;
    if (d < 36) continue;
    const u = q[2] - p[2], v = q[3] - p[3], a = (x * u + y * v) / d, b = (x * v - y * u) / d, s = Math.hypot(a, b);
    if (s < .85 || s > 1.18 || Math.abs(b) > .2) continue;
    const m = [a, b, p[2] - a * p[0] + b * p[1], p[3] - b * p[0] - a * p[1]], ok = test(m);
    if (ok.length > best.length * 1.1) { best = ok; from = m; }
  }
  if (best.length < Math.max(3, pairs.length * .25)) return null;
  // average over everything that agreed
  const n = best.length, c = [0, 0, 0, 0]; for (const p of best) for (let i = 0; i < 4; i++) c[i] += p[i] / n;
  let a = 0, b = 0, d = 0;
  for (const [x, y, u, v] of best) { const X = x - c[0], Y = y - c[1], U = u - c[2], V = v - c[3]; a += X * U + Y * V; b += X * V - Y * U; d += X * X + Y * Y; }
  if (n < 8 || d < n * 16) return [1, 0, c[2] - c[0], c[3] - c[1]];
  a /= d; b /= d;
  return [a, b, c[2] - a * c[0] + b * c[1], c[3] - b * c[0] - a * c[1]];
}

const HOLD = 4; // frames a mark may coast when its subject is briefly hidden
// frames: [{ t, pic }] in time order. mark: { pts: [[x, y]], size } in small-picture pixels.
export async function trackMark(frames, at, mark, rest = async () => {}) {
  let home = 0;
  frames.forEach((f, i) => { if (Math.abs(f.t - at) < Math.abs(frames[home].t - at)) home = i; });
  const moves = new Array(frames.length).fill(null); moves[home] = [1, 0, 0, 0];
  const { w, h } = frames[home].pic[0];
  for (const dir of [1, -1]) {
    let m = moves[home], lost = 0;
    for (let i = home; i + dir >= 0 && i + dir < frames.length; i += dir) {
      const A = frames[i].pic, B = frames[i + dir].pic, r = mark.size / 2 * Math.hypot(m[0], m[1]);
      const line = mark.pts.map(p => move(m, p[0], p[1])), xs = line.map(p => p[0]), ys = line.map(p => p[1]);
      const box = [Math.min(...xs) - r, Math.min(...ys) - r, Math.max(...xs) + r, Math.max(...ys) + r];
      if (box[2] < 2 || box[3] < 2 || box[0] > w - 2 || box[1] > h - 2) break; // it left the picture
      const inside = (x, y) => {
        for (let k = 0; k < line.length; k++) {
          const p = line[k], q = line[k + 1] || p, dx = q[0] - p[0], dy = q[1] - p[1], d = dx * dx + dy * dy;
          const u = d ? Math.min(1, Math.max(0, ((x - p[0]) * dx + (y - p[1]) * dy) / d)) : 0;
          if ((x - p[0] - u * dx) ** 2 + (y - p[1] - u * dy) ** 2 <= r * r) return true;
        }
        return false;
      };
      const pairs = [];
      for (const [, x, y] of spots(A[0], inside, box)) {
        const to = follow(A, B, x, y); if (!to) continue;
        const back = follow(B, A, to[0], to[1]); // must also lead back to where it started
        if (back && (back[0] - x) ** 2 + (back[1] - y) ** 2 < 1.5) pairs.push([x, y, to[0], to[1]]);
      }
      const step = pairs.length > 2 ? agree(pairs) : null;
      if (step) { m = chain(step, m); lost = 0; }
      else if (++lost > HOLD) { for (let k = 0; k < HOLD; k++) moves[i - k * dir] = i - k * dir === home ? moves[home] : null; break; }
      const size = Math.hypot(m[0], m[1]); if (size < .25 || size > 4) break;
      moves[i + dir] = m;
      if (i % 4 === 0) await rest();
    }
  }
  return { w, h, times: frames.map(f => f.t), moves };
}

// The mark's movement at time t, or null when its subject isn't in view.
export function moveAt({ times, moves }, t) {
  let i = times.findIndex(x => x > t);
  if (i < 0) i = times.length;
  const a = moves[Math.max(0, i - 1)], b = moves[Math.min(times.length - 1, i)];
  if (!a || !b) return a || b;
  const t0 = times[Math.max(0, i - 1)], t1 = times[Math.min(times.length - 1, i)], u = t1 > t0 ? Math.min(1, Math.max(0, (t - t0) / (t1 - t0))) : 0;
  return a.map((v, k) => v + (b[k] - v) * u);
}
