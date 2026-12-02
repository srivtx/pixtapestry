/* Shared utilities across PixTapestry pages: theme, live loom probe, accessible lightbox */
window.PixShared = (() => {
  const MODAL_ENDPOINT =
    window.PIXTAPESTRY_API_BASE ||
    "https://crypticcc101--pixtapestry-api-pixtapestryengine-web.us-east.modal.run";

  // Call the CORS-enabled Modal GPU API directly so cold starts and 1024px PNGs
  // never hit Vercel Hobby's serverless timeout or 4.5 MB payload limit.
  const apiUrl = (path) => `${MODAL_ENDPOINT}${path}`;

  const MOON_ICON = `<svg class="ui-ico-sm" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13 9.8A5.5 5.5 0 1 1 6.2 3a4.3 4.3 0 0 0 6.8 6.8Z"/></svg>`;
  const SUN_ICON = `<svg class="ui-ico-sm" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="8" cy="8" r="2.8"/><path d="M8 1.8v1.4M8 12.8v1.4M1.8 8h1.4M12.8 8h1.4M3.6 3.6l1 1M11.4 11.4l1 1M12.4 3.6l-1 1M4.6 11.4l-1 1"/></svg>`;

  // Theme toggle
  const themeBtn = document.getElementById("theme-toggle");
  const themeMeta = document.querySelector('meta[name="theme-color"]');
  const syncTheme = () => {
    const isDark = document.documentElement.dataset.theme === "dark";
    if (themeMeta) themeMeta.setAttribute("content", isDark ? "#0f100e" : "#f3efe6");
    if (!themeBtn) return;
    themeBtn.innerHTML = `${isDark ? SUN_ICON : MOON_ICON}<span>${isDark ? "Linen" : "Ink"}</span>`;
    themeBtn.setAttribute("aria-pressed", String(isDark));
  };
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      try { localStorage.setItem("pixtapestry-theme", next); } catch (e) {}
      syncTheme();
      window.dispatchEvent(new CustomEvent("pixtapestry-theme-change", { detail: { theme: next } }));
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
  const lbRemix = document.getElementById("lightbox-remix");

  function openLightbox(src, title, alt, remixPrompt) {
    if (!dialog || !lbImg) return;
    lbImg.src = src;
    lbImg.alt = alt || title || "Tapestry preview";
    if (lbTitle) lbTitle.textContent = title || "Tapestry";
    if (lbRemix) {
      if (remixPrompt) {
        lbRemix.href = `studio.html?prompt=${encodeURIComponent(remixPrompt)}`;
        lbRemix.hidden = false;
      } else {
        lbRemix.hidden = true;
      }
    }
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
    img.addEventListener("click", () => openLightbox(img.dataset.full, img.dataset.caption, img.alt, img.dataset.remix));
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
      const tooClose = picked.some(([pr, pg, pb]) => Math.hypot(r - pr, g - pg, b - pb) < 58);
      if (!tooClose) picked.push([r, g, b]);
      if (picked.length >= count) break;
    }
    return picked.map(([r, g, b]) => "#" + [r, g, b].map((v) => v.toString(16).padStart(2, "0")).join(""));
  }

  return { apiUrl, openLightbox, extractPalette };
})();
