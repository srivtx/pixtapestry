/* Shared utilities across PixTapestry pages: theme, live loom probe, accessible lightbox */
window.PixShared = (() => {
  const MODAL_ENDPOINT =
    window.PIXTAPESTRY_API_BASE ||
    "https://crypticcc101--pixtapestry-api-pixtapestryengine-web.us-east.modal.run";

  // Call the CORS-enabled Modal GPU API directly so cold starts and 1024px PNGs
  // never hit Vercel Hobby's serverless timeout or 4.5 MB payload limit.
  const apiUrl = (path) => `${MODAL_ENDPOINT}${path}`;

  // Theme toggle
  const themeBtn = document.getElementById("theme-toggle");
  const syncTheme = () => {
    if (!themeBtn) return;
    const isDark = document.documentElement.dataset.theme === "dark";
    themeBtn.textContent = isDark ? "Linen" : "Ink";
    themeBtn.setAttribute("aria-pressed", String(isDark));
  };
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      try { localStorage.setItem("pixtapestry-theme", next); } catch (e) {}
      syncTheme();
    });
    syncTheme();
  }

  // Quiet status probe
  const chip = document.getElementById("loom-status");
  const chipText = document.getElementById("loom-status-text");
  async function checkStatus() {
    if (!chip || !chipText) return;
    try {
      const res = await fetch(apiUrl("/health"), { signal: AbortSignal.timeout(12000) });
      if (!res.ok) throw new Error("down");
      chip.dataset.state = "ready";
      chipText.textContent = "Loom online";
    } catch (e) {
      chip.dataset.state = "idle";
      chipText.textContent = "Loom wakes on use";
    }
  }
  checkStatus();

  // Accessible Lightbox (<dialog closedby="any"> + Safari fallback)
  const dialog = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbTitle = document.getElementById("lightbox-title");

  function openLightbox(src, title, alt) {
    if (!dialog || !lbImg) return;
    lbImg.src = src;
    lbImg.alt = alt || title || "Tapestry preview";
    if (lbTitle) lbTitle.textContent = title || "Tapestry";
    dialog.showModal();
  }

  if (dialog && !("closedBy" in HTMLDialogElement.prototype)) {
    dialog.addEventListener("click", (event) => {
      if (event.target !== dialog) return;
      const r = dialog.getBoundingClientRect();
      const inside = r.top <= event.clientY && event.clientY <= r.top + r.height && r.left <= event.clientX && event.clientX <= r.left + r.width;
      if (!inside) dialog.close();
    });
  }

  document.querySelectorAll("[data-full]").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.dataset.full, img.dataset.caption, img.alt));
  });

  // Dominant thread palette extractor from any loaded image (returns 6 clean hex colors)
  function extractPalette(imgEl, count = 6) {
    const c = document.createElement("canvas");
    const size = 48;
    c.width = size;
    c.height = size;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(imgEl, 0, 0, size, size);
    const data = ctx.getImageData(0, 0, size, size).data;
    const buckets = new Map();
    for (let i = 0; i < data.length; i += 4) {
      const r = Math.round(data[i] / 32) * 32;
      const g = Math.round(data[i + 1] / 32) * 32;
      const b = Math.round(data[i + 2] / 32) * 32;
      const key = `${Math.min(255, r)},${Math.min(255, g)},${Math.min(255, b)}`;
      buckets.set(key, (buckets.get(key) || 0) + 1);
    }
    const sorted = Array.from(buckets.entries()).sort((a, b) => b[1] - a[1]);
    const picked = [];
    for (const [key] of sorted) {
      const [r, g, b] = key.split(",").map(Number);
      // Ensure visual separation between picked swatches
      const tooClose = picked.some(([pr, pg, pb]) => Math.hypot(r - pr, g - pg, b - pb) < 58);
      if (!tooClose) picked.push([r, g, b]);
      if (picked.length >= count) break;
    }
    return picked.map(([r, g, b]) => "#" + [r, g, b].map((v) => v.toString(16).padStart(2, "0")).join(""));
  }

  return { apiUrl, openLightbox, extractPalette };
})();
