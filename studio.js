/* Studio page controller: live loom generation, A/B compare, thread palette extractor, persistent shelf */
(() => {
  const { apiUrl, openLightbox, extractPalette } = window.PixShared;

  const LOOM_ICON_TAPESTRY = `<svg viewBox="0 0 12 12" shape-rendering="crispEdges" aria-hidden="true">
    <rect width="12" height="12" fill="#1f5f72"/>
    <rect x="0" y="3" width="12" height="3" fill="#d84a24"/>
    <rect x="0" y="6" width="12" height="2" fill="#e2a325"/>
    <rect x="0" y="8" width="12" height="4" fill="#3c7e4a"/>
    <rect x="2" y="1" width="2" height="2" fill="#faf7f0"/>
    <rect x="6" y="1" width="2" height="2" fill="#54a7c0"/>
    <rect x="4" y="4" width="2" height="2" fill="#f59a7a"/>
    <rect x="8" y="3" width="2" height="2" fill="#faf7f0"/>
    <rect x="2" y="9" width="2" height="2" fill="#77c285"/>
    <rect x="7" y="9" width="3" height="2" fill="#faf7f0"/>
  </svg>`;

  const LOOM_ICON_CANVAS = `<svg viewBox="0 0 12 12" shape-rendering="crispEdges" aria-hidden="true">
    <rect width="12" height="12" fill="#f3efe6"/>
    <rect x="1" y="1" width="10" height="10" fill="#faf7f0"/>
    <rect x="3" y="3" width="2" height="2" fill="#d6cebe"/>
    <rect x="7" y="3" width="2" height="2" fill="#d6cebe"/>
    <rect x="5" y="5" width="2" height="2" fill="#b7ae9c"/>
    <rect x="3" y="7" width="2" height="2" fill="#d6cebe"/>
    <rect x="7" y="7" width="2" height="2" fill="#d6cebe"/>
  </svg>`;

  const CHECK_ICON = `<svg width="10" height="10" viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 6.3 5 8.8 9.5 3.5"/></svg>`;

  const FRIENDLY_NAMES = {
    "pixtapestry-sdxl-v1": { title: "Tapestry Loom", desc: "Our signature woven pixel-art style", icon: LOOM_ICON_TAPESTRY },
    "sdxl-base-compare": { title: "Unstyled Canvas", desc: "Plain baseline for side-by-side comparison", icon: LOOM_ICON_CANVAS },
  };

  let models = [
    { id: "pixtapestry-sdxl-v1", family: "sdxl-lora", name: "Tapestry Loom", description: "Our signature woven pixel-art style" },
    { id: "sdxl-base-compare", family: "sdxl-base", name: "Unstyled Canvas", description: "Plain baseline for side-by-side comparison" },
  ];
  let selectedId = "pixtapestry-sdxl-v1";

  const pickerEl = document.getElementById("loom-picker");
  const countEl = document.getElementById("loom-count");

  function renderPicker() {
    pickerEl.innerHTML = "";
    const servable = models.filter((m) => m.family === "sdxl-lora" || m.family === "sdxl-base");
    servable.forEach((m) => {
      const nice = FRIENDLY_NAMES[m.id] || {
        title: m.name,
        desc: m.description,
        icon: m.family === "sdxl-base" ? LOOM_ICON_CANVAS : LOOM_ICON_TAPESTRY,
      };
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "loom-opt";
      btn.setAttribute("aria-pressed", String(m.id === selectedId));
      btn.innerHTML = `
        <span class="loom-opt-icon" aria-hidden="true">${nice.icon}</span>
        <span class="loom-opt-copy"><strong>${nice.title}</strong><small>${nice.desc}</small></span>
        <span class="loom-check" aria-hidden="true">${CHECK_ICON}</span>
      `;
      btn.addEventListener("click", () => {
        selectedId = m.id;
        renderPicker();
      });
      pickerEl.appendChild(btn);
    });
  }
  renderPicker();

  // Pull live model registry dynamically (auto-picks up future looms you add!)
  fetch(apiUrl("/models"), { signal: AbortSignal.timeout(15000) })
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (data && Array.isArray(data.models) && data.models.length) {
        models = data.models;
        renderPicker();
        const activeCount = models.filter((m) => m.family === "sdxl-lora" || m.family === "sdxl-base").length;
        countEl.textContent = activeCount > 2 ? `${activeCount} looms active` : "Ready to swap styles";
      }
    })
    .catch(() => {});

  // Form controls
  const form = document.getElementById("studio-form");
  const promptEl = document.getElementById("studio-prompt");
  const compareEl = document.getElementById("compare-toggle");
  const detailRange = document.getElementById("detail-range");
  const detailVal = document.getElementById("detail-val");
  const guideRange = document.getElementById("guide-range");
  const guideVal = document.getElementById("guide-val");
  const sizeSel = document.getElementById("canvas-size");
  const seedBox = document.getElementById("seed-box");
  const submitBtn = document.getElementById("weave-submit");
  const errorEl = document.getElementById("studio-error");

  const detailLabel = (v) => (v <= 16 ? "Fast" : v <= 24 ? "Balanced" : "Fine Stitch");
  const syncRange = (el) => el.style.setProperty("--progress", `${((el.value - el.min) / (el.max - el.min)) * 100}%`);
  detailRange.addEventListener("input", () => { detailVal.textContent = detailLabel(Number(detailRange.value)); syncRange(detailRange); });
  guideRange.addEventListener("input", () => { guideVal.textContent = guideRange.value; syncRange(guideRange); });
  syncRange(detailRange);
  syncRange(guideRange);

  document.getElementById("roll-seed").addEventListener("click", () => {
    seedBox.value = String(Math.floor(Math.random() * 999999));
  });

  document.querySelectorAll(".chips .pill-btn").forEach((b) => {
    b.addEventListener("click", () => {
      promptEl.value = b.dataset.prompt;
      promptEl.focus();
    });
  });

  const SURPRISES = [
    "red fox curled up sleeping beneath autumn maple leaves",
    "cozy ceramic teapot pouring chamomile tea beside small daisies",
    "tiny sailboat gliding across starry indigo ocean waves",
    "calico kitten peeking out of a terracotta flower pot",
    "red spotted mushrooms glowing softly on a mossy forest floor",
    "japanese torii gate reflected in quiet turquoise water at twilight",
  ];
  document.getElementById("lucky-btn").addEventListener("click", () => {
    promptEl.value = SURPRISES[Math.floor(Math.random() * SURPRISES.length)];
    seedBox.value = "";
    form.requestSubmit();
  });

  // IME-safe Enter-to-submit (with Safari keyCode 229 fallback)
  promptEl.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) return;
      form.requestSubmit();
    }
  });

  // Stage controls
  const frameEl = document.getElementById("canvas-frame");
  const captionEl = document.getElementById("stage-caption");
  const chartBtn = document.getElementById("chart-btn");
  const zoomBtn = document.getElementById("zoom-btn");
  const savePng = document.getElementById("save-png");
  const veilEl = document.getElementById("loading-veil");
  const loadTitle = document.getElementById("loading-title");
  const loadSub = document.getElementById("loading-sub");
  const paletteEl = document.getElementById("palette-swatches");
  const shelfWrap = document.getElementById("quilt-shelf");
  const shelfGrid = document.getElementById("shelf-grid");

  let activeSrc = "results/hero_01_1024.png";
  let activeTitle = "Reference tapestry · Koi Pond";

  function renderThreadPalette(imgEl) {
    try {
      const hexes = extractPalette(imgEl, 6);
      paletteEl.innerHTML = "";
      hexes.forEach((hex) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "thread-chip";
        chip.title = `Copy ${hex}`;
        chip.innerHTML = `<i style="background:${hex}"></i><span>${hex}</span>`;
        chip.addEventListener("click", () => {
          navigator.clipboard?.writeText(hex).catch(() => {});
          const span = chip.querySelector("span");
          span.textContent = "copied";
          chip.classList.add("is-copied");
          setTimeout(() => {
            span.textContent = hex;
            chip.classList.remove("is-copied");
          }, 900);
        });
        paletteEl.appendChild(chip);
      });
    } catch (e) {}
  }

  const initImg = document.getElementById("stage-img");
  if (initImg) {
    initImg.addEventListener("click", () => openLightbox(activeSrc, activeTitle, activeTitle));
    if (initImg.complete) renderThreadPalette(initImg);
    else initImg.addEventListener("load", () => renderThreadPalette(initImg));
  }

  chartBtn.addEventListener("click", () => {
    const on = frameEl.classList.toggle("show-grid");
    chartBtn.setAttribute("aria-pressed", String(on));
  });
  zoomBtn.addEventListener("click", () => openLightbox(activeSrc, activeTitle, activeTitle));

  function showSingle(src, title) {
    frameEl.classList.remove("is-ab");
    frameEl.querySelectorAll(".ab-slot, #stage-img").forEach((el) => el.remove());
    const img = document.createElement("img");
    img.id = "stage-img";
    img.className = "canvas-img";
    img.src = src;
    img.alt = title;
    img.addEventListener("click", () => openLightbox(src, title, title));
    img.addEventListener("load", () => renderThreadPalette(img));
    frameEl.prepend(img);

    activeSrc = src;
    activeTitle = title;
    captionEl.textContent = title;
    savePng.href = src;
    savePng.download = `pixtapestry-${Date.now()}.png`;
  }

  function showCompare(styled, plain) {
    frameEl.classList.add("is-ab");
    frameEl.querySelectorAll(".ab-slot, #stage-img").forEach((el) => el.remove());

    const makeSlot = (res, label) => {
      const slot = document.createElement("div");
      slot.className = "ab-slot";
      const img = document.createElement("img");
      img.src = res.image_base64;
      img.alt = label;
      img.addEventListener("click", () => openLightbox(res.image_base64, `${label} · ${promptEl.value.trim()}`, label));
      if (label === "Tapestry Loom") img.addEventListener("load", () => renderThreadPalette(img));
      const tag = document.createElement("span");
      tag.className = "ab-tag";
      tag.textContent = label;
      slot.append(img, tag);
      return slot;
    };

    frameEl.prepend(makeSlot(plain, "Unstyled Canvas"), makeSlot(styled, "Tapestry Loom"));
    activeSrc = styled.image_base64;
    activeTitle = `Side-by-side · ${promptEl.value.trim().slice(0, 42)}`;
    captionEl.textContent = activeTitle;
    savePng.href = styled.image_base64;
    savePng.download = `pixtapestry-loom-${Date.now()}.png`;
  }

  // Persistent personal shelf (stores compact JPEG thumbnails in localStorage)
  const SHELF_KEY = "pixtapestry-shelf-v1";
  let shelf = [];
  try { shelf = JSON.parse(localStorage.getItem(SHELF_KEY) || "[]"); } catch (e) {}

  function makeThumb(dataUrl) {
    return new Promise((resolve) => {
      const im = new Image();
      im.onload = () => {
        const c = document.createElement("canvas");
        c.width = 256;
        c.height = 256;
        c.getContext("2d").drawImage(im, 0, 0, 256, 256);
        resolve(c.toDataURL("image/jpeg", 0.82));
      };
      im.src = dataUrl;
    });
  }

  function renderShelf() {
    if (!shelf.length) {
      shelfWrap.hidden = true;
      return;
    }
    shelfWrap.hidden = false;
    shelfGrid.innerHTML = "";
    shelf.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "shelf-item";
      btn.title = item.prompt;
      const im = document.createElement("img");
      im.src = item.thumb;
      im.alt = item.prompt;
      btn.appendChild(im);
      btn.addEventListener("click", () => {
        promptEl.value = item.prompt;
        showSingle(item.full || item.thumb, item.label);
      });
      shelfGrid.appendChild(btn);
    });
  }
  renderShelf();

  document.getElementById("clear-shelf").addEventListener("click", () => {
    shelf = [];
    try { localStorage.removeItem(SHELF_KEY); } catch (e) {}
    renderShelf();
  });

  async function saveToShelf(fullDataUrl, promptText, label) {
    const thumb = await makeThumb(fullDataUrl);
    shelf.unshift({ thumb, full: fullDataUrl, prompt: promptText, label });
    if (shelf.length > 8) shelf.pop();
    renderShelf();
    try {
      const compact = shelf.map(({ thumb: t, prompt: p, label: l }) => ({ thumb: t, prompt: p, label: l }));
      localStorage.setItem(SHELF_KEY, JSON.stringify(compact));
    } catch (e) {}
  }

  async function runWeave(payload) {
    const res = await fetch(apiUrl("/generate"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const raw = await res.text();
    let data;
    try {
      data = JSON.parse(raw);
    } catch {
      throw new Error(`Unexpected response from loom (HTTP ${res.status})`);
    }
    if (!res.ok) throw new Error(data.detail || data.error || `Loom returned HTTP ${res.status}`);
    if (!data || typeof data.image_base64 !== "string" || !data.image_base64.startsWith("data:image/")) {
      throw new Error("Loom returned an incomplete image payload");
    }
    return data;
  }

  let working = false;
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (working) return;
    const text = promptEl.value.trim();
    if (!text) return;

    working = true;
    submitBtn.disabled = true;
    errorEl.classList.remove("show");
    veilEl.classList.add("show");
    const isCompare = compareEl.checked;
    loadTitle.textContent = isCompare ? "Weaving side-by-side comparison…" : "Weaving your tapestry…";

    const started = performance.now();
    const tick = setInterval(() => {
      const s = ((performance.now() - started) / 1000).toFixed(1);
      loadSub.textContent = s > 10 ? `Waking loom from sleep (${s}s)` : `Stitching (${s}s)`;
    }, 150);

    const seed = seedBox.value.trim() ? Number(seedBox.value) : Math.floor(Math.random() * 999999);
    const baseReq = {
      prompt: text,
      steps: Number(detailRange.value),
      guidance_scale: Number(guideRange.value),
      size: Number(sizeSel.value),
      seed,
    };

    try {
      if (isCompare) {
        const styled = await runWeave({ ...baseReq, model_id: "pixtapestry-sdxl-v1" });
        loadTitle.textContent = "Finishing unstyled canvas…";
        const plain = await runWeave({ ...baseReq, model_id: "sdxl-base-compare" });
        showCompare(styled, plain);
        await saveToShelf(styled.image_base64, text, `Tapestry Loom · ${text.slice(0, 38)}`);
      } else {
        const out = await runWeave({ ...baseReq, model_id: selectedId });
        const niceName = (FRIENDLY_NAMES[out.model_id] || { title: out.model_name }).title;
        const label = `${niceName} · ${text.slice(0, 42)}`;
        showSingle(out.image_base64, label);
        await saveToShelf(out.image_base64, text, label);
      }
      const chip = document.getElementById("loom-status");
      const chipText = document.getElementById("loom-status-text");
      if (chip && chipText) {
        chip.dataset.state = "ready";
        chipText.textContent = "Loom online";
      }
    } catch (err) {
      errorEl.textContent = `Could not finish weaving (${err.message}). If the loom was asleep, click Weave Tapestry once more.`;
      errorEl.classList.add("show");
    } finally {
      clearInterval(tick);
      veilEl.classList.remove("show");
      submitBtn.disabled = false;
      working = false;
    }
  });

  // Auto-populate prompt if visitor arrived from Home hero bar or Archive Remix button
  const params = new URLSearchParams(location.search);
  const incoming = params.get("prompt");
  if (incoming && incoming.trim()) {
    promptEl.value = incoming.trim();
    if (params.get("autoweave") === "1") {
      setTimeout(() => form.requestSubmit(), 250);
    }
  }
})();
