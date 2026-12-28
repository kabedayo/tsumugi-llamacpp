// TSUMUGI PWA Service Worker — conservative: never cache conversations or API responses.
// Purpose: enable "Add to Home Screen" (installability) + a friendly offline/warming page.
// v2 (2026-12-28): on UPDATE activation, force-reload open window clients once,
// so a stale live document (frozen/restored PWA page running old JS) self-heals.
const CACHE = "tsumugi-pwa-v2";
const STATIC_ASSETS = ["/pwa/icon-192.png", "/pwa/icon-512.png", "/pwa/icon-maskable-512.png", "/manifest.webmanifest"];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE).then((c) => c.addAll(STATIC_ASSETS)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) => {
      const isUpdate = keys.some((k) => k.startsWith("tsumugi-pwa-") && k !== CACHE);
      return Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)))
        .then(() => self.clients.claim())
        .then(() => {
          if (!isUpdate) return undefined;
          return self.clients.matchAll({ type: "window", includeUncontrolled: true })
            .then((clients) => Promise.all(clients.map((c) => (c.navigate ? c.navigate(c.url).catch(() => {}) : undefined))));
        });
    })
  );
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  // Only handle same-origin GETs for static PWA assets; everything else goes straight to network.
  if (event.request.method !== "GET" || url.origin !== self.location.origin) return;
  if (STATIC_ASSETS.includes(url.pathname)) {
    event.respondWith(caches.match(event.request).then((hit) => hit || fetch(event.request)));
  }
  // Navigations & API: network only (the coordinator serves a wake page while the model loads).
});
