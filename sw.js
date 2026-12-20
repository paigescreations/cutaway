// Keeps the app working offline, and adds the two headers that let the AI use
// every processor core (GitHub Pages can't send them itself).
const CACHE = 'cutaway-v1';
const BIG = /\/(vendor|models)\//; // never change without a new file name
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
const isolate = r => {
  if (!r || r.status === 0) return r;
  const h = new Headers(r.headers);
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  h.set('Cross-Origin-Embedder-Policy', 'require-corp');
  return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h });
};
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.origin !== location.origin || u.pathname.includes('/_test/')) return;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const key = u.origin + u.pathname;
    if (BIG.test(u.pathname)) {
      const hit = await cache.match(key);
      if (hit) return isolate(hit);
    }
    try {
      const res = await fetch(e.request, BIG.test(u.pathname) ? {} : { cache: 'no-cache' }); // always check for an update
      if (res.status === 200) {
        const copy = res.clone();
        e.waitUntil(cache.put(key, copy).catch(() => {}));
      }
      return isolate(res);
    } catch (err) {
      const hit = await cache.match(key);
      if (hit) return isolate(hit);
      throw err;
    }
  })());
});
