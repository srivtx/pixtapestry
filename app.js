/* PixTapestry Studio — Interactive Pixel-Loom Wordmark, Specimen Deck & Live Modal L4 Studio */
(() => {
  const FALLBACK_MODAL = "https://crypticcc101--pixtapestry-api-pixtapestryengine-web.us-east.modal.run";
  const USE_VERCEL_PROXY = location.hostname !== "localhost" && location.hostname !== "127.0.0.1" && location.protocol !== "file:";
  const apiUrl = (path) => (USE_VERCEL_PROXY ? `/api${path}` : `${FALLBACK_MODAL}${path}`);

  // ---------------- Theme Toggle ----------------
  const themeBtn = document.getElementById("theme-toggle");
  const syncThemeBtn = () => {
    const isDark = document.documentElement.dataset.theme === "dark";
    themeBtn.textContent = isDark ? "Paper" : "Ink";
    themeBtn.setAttribute("aria-pressed", String(isDark));
  };
  themeBtn.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("pixtapestry-theme", next); } catch (e) {}
    syncThemeBtn();
    drawWordmark(1);
  });
  syncThemeBtn();

  // ---------------- Interactive Pixel-Loom Wordmark Canvas ----------------
  const FONT_5X7 = {
    P: ["11110","10001","10001","11110","10000","10000","10000"],
    I: ["111","010","010","010","010","010","111"],
    X: ["10001","10001","01010","00100","01010","10001","10001"],
    T: ["11111","00100","00100","00100","00100","00100","00100"],
    A: ["01110","10001","10001","11111","10001","10001","10001"],
    E: ["11111","10000","10000","11110","10000","10000","11111"],
    S: ["01111","10000","10000","01110","00001","00001","11110"],
    R: ["11110","10001","10001","11110","10100","10010","10001"],
    Y: ["10001","10001","01010","00100","00100","00100","00100"],
  };

  const wordCanvas = document.getElementById("loom-wordmark");
  const wctx = wordCanvas.getContext("2d");
  const WORD = "PIXTAPESTRY";
  const STITCH_PALETTE = ["#df4e26", "#187a72", "#3e8948", "#d99718", "#e86e42"];
  const cells = [];

  (() => {
    let cursorX = 1;
    const colsPerLetter = WORD.split("").map((ch) => FONT_5X7[ch][0].length);
    const totalCols = colsPerLetter.reduce((a, b) => a + b, 0) + WORD.length + 1;
    const cellSize = Math.floor(wordCanvas.width / totalCols);
    const offsetX = Math.floor((wordCanvas.width - totalCols * cellSize) / 2);
    const offsetY = Math.floor((wordCanvas.height - 9 * cellSize) / 2);

    WORD.split("").forEach((ch, li) => {
      const mat = FONT_5X7[ch];
      for (let r = 0; r < mat.length; r++) {
        for (let c = 0; c < mat[r].length; c++) {
          if (mat[r][c] === "1") {
            const tx = offsetX + (cursorX + c) * cellSize;
            const ty = offsetY + (r + 1) * cellSize;
            const isAccent = li < 3; // "PIX" woven in Koi Vermilion/Teal
            cells.push({
              tx, ty, size: cellSize - 2,
              x: tx + (Math.random() - 0.5) * 90,
              y: ty - 40 - Math.random() * 60,
              vx: 0, vy: 0,
              colorIdx: isAccent ? (li % 2) : -1,
              phase: (cursorX + c) * 0.035 + r * 0.04,
            });
          }
        }
      }
      cursorX += mat[0].length + 1;
    });
  })();

  let weaveProgress = 0;
  let animId = null;

  function drawWordmark(forceComplete) {
    const isDark = document.documentElement.dataset.theme === "dark";
    const bgDot = isDark ? "rgba(242,239,230,0.09)" : "rgba(29,27,23,0.09)";
    const inkColor = isDark ? "#f2efe6" : "#1d1b17";
    wctx.clearRect(0, 0, wordCanvas.width, wordCanvas.height);

    // Subtle canvas loom grid dots
    wctx.fillStyle = bgDot;
    for (let x = 8; x < wordCanvas.width; x += 10) {
      for (let y = 8; y < wordCanvas.height; y += 10) {
        wctx.fillRect(x, y, 2, 2);
      }
    }

    let moving = false;
    for (const c of cells) {
      if (forceComplete) {
        c.x = c.tx; c.y = c.ty; c.vx = 0; c.vy = 0;
      } else {
        const dx = c.tx - c.x;
        const dy = c.ty - c.y;
        c.vx = (c.vx + dx * 0.16) * 0.72;
        c.vy = (c.vy + dy * 0.16) * 0.72;
        c.x += c.vx;
        c.y += c.vy;
        if (Math.abs(dx) > 0.35 || Math.abs(dy) > 0.35 || Math.abs(c.vx) > 0.2) moving = true;
      }
      wctx.fillStyle = c.colorIdx >= 0 ? STITCH_PALETTE[c.colorIdx] : inkColor;
      wctx.fillRect(Math.round(c.x), Math.round(c.y), c.size, c.size);
    }
    if (moving) {
      animId = requestAnimationFrame(() => drawWordmark(false));
    } else {
      animId = null;
    }
  }

  function scatterWordmark(cx, cy) {
    for (const c of cells) {
      const dx = c.tx - cx;
      const dy = c.ty - cy;
      const dist = Math.hypot(dx, dy) + 12;
      const force = Math.min(34, 1400 / dist);
      c.vx += (dx / dist) * force + (Math.random() - 0.5) * 6;
      c.vy += (dy / dist) * force + (Math.random() - 0.5) * 6;
      if (Math.random() < 0.25) c.colorIdx = Math.floor(Math.random() * STITCH_PALETTE.length);
    }
    if (!animId) animId = requestAnimationFrame(() => drawWordmark(false));
  }

  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  drawWordmark(reducedMotion);

  wordCanvas.addEventListener("click", (e) => {
    const r = wordCanvas.getBoundingClientRect();
    const cx = ((e.clientX - r.left) / r.width) * wordCanvas.width;
    const cy = ((e.clientY - r.top) / r.height) * wordCanvas.height;
    scatterWordmark(cx, cy);
  });

  // ---------------- Hero Specimen Switcher (fig. 1 - 4) ----------------
  const HERO_SPECIMENS = [
    {
      fig: "fig. 1",
      title: "koi fish in blue pond",
      meta: "seed 200 · 28 Euler steps",
      prompt: "two orange and white koi fish swimming in blue pond with green lily pads",
    },
    {
      fig: "fig. 2",
      title: "black cat in daisy meadow",
      meta: "seed 201 · 28 Euler steps",
      prompt: "cute black cat surrounded by white daisy flowers on green background",
    },
    {
      fig: "fig. 3",
      title: "red cherries on green gingham",
      meta: "seed 202 · 28 Euler steps",
      prompt: "two bright red cherries on green checkered gingham border",
    },
    {
      fig: "fig. 4",
      title: "great ocean wave at pink sunset",
      meta: "seed 203 · 28 Euler steps",
      prompt: "great ocean wave under pastel pink sunset sky",
    },
  ];

  let activeHero = 0;
  const heroSlides = Array.from(document.querySelectorAll(".specimen-slide"));
  const heroKeys = Array.from(document.querySelectorAll(".fig-key"));
  const heroCaption = document.getElementById("specimen-caption");

  function setHeroSpecimen(idx) {
    activeHero = idx;
    heroSlides.forEach((img, i) => img.classList.toggle("is-active", i === idx));
    heroKeys.forEach((btn, i) => btn.setAttribute("aria-pressed", String(i === idx)));
    const s = HERO_SPECIMENS[idx];
    heroCaption.innerHTML = `${s.fig} · <b>${s.title}</b> · ${s.meta}`;
  }
  heroKeys.forEach((btn) => {
    btn.addEventListener("click", () => setHeroSpecimen(Number(btn.dataset.idx)));
  });

  document.getElementById("try-hero-prompt").addEventListener("click", () => {
    const promptEl = document.getElementById("prompt-input");
    promptEl.value = HERO_SPECIMENS[activeHero].prompt;
    document.getElementById("studio").scrollIntoView({ behavior: "smooth" });
    promptEl.focus();
  });

  // ---------------- Accessible Lightbox Dialog (<dialog closedby="any"> + Safari fallback) ----------------
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxTitle = document.getElementById("lightbox-title");

  function openLightbox(src, title, alt) {
    lightboxImg.src = src;
    lightboxImg.alt = alt || title;
    lightboxTitle.textContent = title || "Tapestry Specimen";
    lightbox.showModal();
  }

  if (!("closedBy" in HTMLDialogElement.prototype)) {
    lightbox.addEventListener("click", (event) => {
      if (event.target !== lightbox) return;
      const rect = lightbox.getBoundingClientRect();
      const inside =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (!inside) lightbox.close();
    });
  }

  document.querySelectorAll("[data-full]").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.dataset.full, img.dataset.caption, img.alt));
  });

  // ---------------- Model Registry & Live Modal L4 Status ----------------
  const DEFAULT_MODELS = [
    {
      id: "pixtapestry-sdxl-v1",
      name: "PixTapestry SDXL v1",
      family: "sdxl-lora",
      description: "44.47 MB Rank-16 LoRA trained on 200 curated Pinterest tapestries.",
      weights_size_mb: 44.47,
    },
    {
      id: "sdxl-base-compare",
      name: "SDXL 1.0 Base (A/B)",
      family: "sdxl-base",
      description: "Unmodified SDXL 1.0 base model without LoRA for side-by-side comparison.",
      weights_size_mb: 0,
    },
  ];

  let selectedModelId = "pixtapestry-sdxl-v1";
  const modelListEl = document.getElementById("model-list");
  const statusPill = document.getElementById("gpu-status");
  const statusText = document.getElementById("gpu-status-text");

  function renderModels(models) {
    const servable = models.filter((m) => m.family === "sdxl-lora" || m.family === "sdxl-base");
    modelListEl.innerHTML = "";
    servable.forEach((m) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "model-option";
      btn.setAttribute("aria-pressed", String(m.id === selectedModelId));
      const badge = m.weights_size_mb > 0 ? `${m.weights_size_mb.toFixed(1)} MB` : "BASE";
      btn.innerHTML = `
        <div>
          <strong>${m.name}</strong>
          <span>${m.description}</span>
        </div>
        <span class="model-pill">${badge}</span>
      `;
      btn.addEventListener("click", () => {
        selectedModelId = m.id;
        renderModels(models);
      });
      modelListEl.appendChild(btn);
    });
  }
  renderModels(DEFAULT_MODELS);

  async function probeBackend() {
    try {
      const res = await fetch(apiUrl("/models"), { signal: AbortSignal.timeout(15000) });
      if (!res.ok) throw new Error("non-200");
      const data = await res.json();
      if (Array.isArray(data.models) && data.models.length) {
        renderModels(data.models);
        document.getElementById("registry-hint").textContent = `${data.models.length} models in live registry`;
      }
      statusPill.dataset.state = "ready";
      statusText.textContent = "L4 · ready";
    } catch (e) {
      statusPill.dataset.state = "waking";
      statusText.textContent = "L4 · scales from 0";
    }
  }
  probeBackend();

  // ---------------- Loom Controls & IME-Safe Submit ----------------
  const form = document.getElementById("loom-form");
  const promptInput = document.getElementById("prompt-input");
  const stepsInput = document.getElementById("steps-input");
  const stepsVal = document.getElementById("steps-val");
  const cfgInput = document.getElementById("cfg-input");
  const cfgVal = document.getElementById("cfg-val");
  const sizeInput = document.getElementById("size-input");
  const seedInput = document.getElementById("seed-input");
  const abCheckbox = document.getElementById("ab-compare");
  const weaveBtn = document.getElementById("weave-btn");
  const errorBanner = document.getElementById("error-banner");

  const syncSliderProgress = (el) => {
    const pct = ((el.value - el.min) / (el.max - el.min)) * 100;
    el.style.setProperty("--progress", `${pct}%`);
  };
  stepsInput.addEventListener("input", () => { stepsVal.textContent = stepsInput.value; syncSliderProgress(stepsInput); });
  cfgInput.addEventListener("input", () => { cfgVal.textContent = cfgInput.value; syncSliderProgress(cfgInput); });
  syncSliderProgress(stepsInput);
  syncSliderProgress(cfgInput);

  document.getElementById("rand-seed").addEventListener("click", () => {
    seedInput.value = String(Math.floor(Math.random() * 999999));
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      promptInput.value = chip.dataset.prompt;
      promptInput.focus();
    });
  });

  const SURPRISE_PROMPTS = [
    "red fox sleeping beneath autumn maple leaves on a cream tapestry grid",
    "vintage turquoise bicycle with a wicker basket of yellow sunflowers",
    "tiny calico cat sitting inside a terracotta flowerpot on a windowsill",
    "japanese torii gate reflected in calm blue water at pink twilight",
    "cluster of blueberries and white blossoms on checkered tablecloth",
    "wooden sailboat gliding across starry midnight waves",
  ];
  document.getElementById("surprise-btn").addEventListener("click", () => {
    promptInput.value = SURPRISE_PROMPTS[Math.floor(Math.random() * SURPRISE_PROMPTS.length)];
    seedInput.value = "";
    form.requestSubmit();
  });

  // IME-safe Enter-to-submit (handles Safari keyCode 229 & isComposing)
  promptInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) return;
      form.requestSubmit();
    }
  });

  // ---------------- Grid Overlay, Zoom & Session Archive ----------------
  const loomFrame = document.getElementById("loom-frame");
  const gridToggle = document.getElementById("grid-toggle");
  const inspectBtn = document.getElementById("inspect-btn");
  const downloadBtn = document.getElementById("download-btn");
  const viewportLabel = document.getElementById("viewport-label");
  const outputMeta = document.getElementById("output-meta");
  const weavingVeil = document.getElementById("weaving-veil");
  const weavingStatus = document.getElementById("weaving-status");
  const weavingSub = document.getElementById("weaving-sub");
  const historyWrap = document.getElementById("history-wrap");
  const historyStrip = document.getElementById("history-strip");
  const historyCount = document.getElementById("history-count");

  let currentImageSrc = "results/hero_01_1024.png";
  let currentCaption = "Reference specimen · Koi pond tapestry";
  const sessionArchive = [];

  gridToggle.addEventListener("click", () => {
    const active = loomFrame.classList.toggle("show-grid");
    gridToggle.setAttribute("aria-pressed", String(active));
  });

  inspectBtn.addEventListener("click", () => openLightbox(currentImageSrc, currentCaption, currentCaption));

  function showSingleOutput(src, metaText, labelText, caption) {
    loomFrame.classList.remove("is-ab");
    // Preserve overlay + veil, replace main content cleanly
    loomFrame.querySelectorAll(".ab-pane, #loom-output-img").forEach((n) => n.remove());
    const img = document.createElement("img");
    img.id = "loom-output-img";
    img.className = "loom-img";
    img.src = src;
    img.alt = caption;
    img.addEventListener("click", () => openLightbox(src, caption, caption));
    loomFrame.prepend(img);

    currentImageSrc = src;
    currentCaption = caption;
    downloadBtn.href = src;
    downloadBtn.download = `pixtapestry-${Date.now()}.png`;
    viewportLabel.textContent = labelText;
    outputMeta.innerHTML = metaText;
  }

  function showABOutput(loraRes, baseRes) {
    loomFrame.classList.add("is-ab");
    loomFrame.querySelectorAll(".ab-pane, #loom-output-img").forEach((n) => n.remove());

    const makePane = (res, badge) => {
      const pane = document.createElement("div");
      pane.className = "ab-pane";
      const img = document.createElement("img");
      img.src = res.image_base64;
      img.alt = `${badge}: ${res.prompt}`;
      img.addEventListener("click", () => openLightbox(res.image_base64, `${badge} · seed ${res.seed}`, res.prompt));
      const tag = document.createElement("span");
      tag.className = "ab-label";
      tag.textContent = badge;
      pane.append(img, tag);
      return pane;
    };

    loomFrame.prepend(makePane(baseRes, "SDXL 1.0 Base"), makePane(loraRes, "PixTapestry LoRA"));
    currentImageSrc = loraRes.image_base64;
    currentCaption = `PixTapestry LoRA · seed ${loraRes.seed}`;
    downloadBtn.href = loraRes.image_base64;
    downloadBtn.download = `pixtapestry-lora-seed-${loraRes.seed}.png`;
    viewportLabel.textContent = `A/B comparison · seed ${loraRes.seed}`;
    outputMeta.innerHTML = `
      <span>LoRA: ${(loraRes.generation_ms / 1000).toFixed(2)}s</span>
      <span>Base: ${(baseRes.generation_ms / 1000).toFixed(2)}s</span>
      <span>${loraRes.size}px · ${loraRes.gpu || "NVIDIA L4"}</span>
    `;
  }

  function pushArchive(res) {
    sessionArchive.unshift(res);
    if (sessionArchive.length > 12) sessionArchive.pop();
    historyWrap.hidden = false;
    historyCount.textContent = `${sessionArchive.length} weave${sessionArchive.length === 1 ? "" : "s"}`;
    historyStrip.innerHTML = "";
    sessionArchive.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "hist-thumb";
      btn.title = `${item.model_name} · seed ${item.seed}`;
      const im = document.createElement("img");
      im.src = item.image_base64;
      im.alt = item.prompt;
      btn.appendChild(im);
      btn.addEventListener("click", () => {
        showSingleOutput(
          item.image_base64,
          `<span>model: ${item.model_id}</span><span>seed: ${item.seed} · ${item.size}px</span><span>${(item.generation_ms / 1000).toFixed(2)}s</span>`,
          `${item.model_name} · archived weave`,
          `${item.model_name} · seed ${item.seed}`
        );
      });
      historyStrip.appendChild(btn);
    });
  }

  async function callGenerate(payload) {
    const res = await fetch(apiUrl("/generate"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || data.error || `Server returned ${res.status}`);
    return data;
  }

  // Click reference image in studio to zoom
  const initOutImg = document.getElementById("loom-output-img");
  if (initOutImg) {
    initOutImg.addEventListener("click", () => openLightbox(currentImageSrc, currentCaption, currentCaption));
  }

  let busy = false;
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (busy) return;
    const prompt = promptInput.value.trim();
    if (!prompt) return;

    busy = true;
    weaveBtn.disabled = true;
    errorBanner.classList.remove("is-visible");
    weavingVeil.classList.add("is-active");
    const abMode = abCheckbox.checked;
    weavingStatus.textContent = abMode ? "Weaving A/B comparison on Modal L4…" : "Weaving tapestry on Modal NVIDIA L4…";

    const t0 = performance.now();
    const timer = setInterval(() => {
      const secs = ((performance.now() - t0) / 1000).toFixed(1);
      weavingSub.textContent = secs > 12 ? `${secs}s elapsed · warming cold L4 GPU container…` : `${secs}s elapsed`;
    }, 100);

    const seed = seedInput.value.trim() ? Number(seedInput.value) : Math.floor(Math.random() * 999999);
    const common = {
      prompt,
      steps: Number(stepsInput.value),
      guidance_scale: Number(cfgInput.value),
      size: Number(sizeInput.value),
      seed,
    };

    try {
      if (abMode) {
        const loraRes = await callGenerate({ ...common, model_id: "pixtapestry-sdxl-v1" });
        weavingStatus.textContent = "LoRA done! Weaving Base SDXL on same seed…";
        const baseRes = await callGenerate({ ...common, model_id: "sdxl-base-compare" });
        showABOutput(loraRes, baseRes);
        pushArchive(loraRes);
      } else {
        const out = await callGenerate({ ...common, model_id: selectedModelId });
        showSingleOutput(
          out.image_base64,
          `<span>model: ${out.model_id}</span><span>seed: ${out.seed} · ${out.size}px</span><span>${(out.generation_ms / 1000).toFixed(2)}s on ${out.gpu || "L4"}</span>`,
          `${out.model_name} · live weave`,
          `${out.model_name} · seed ${out.seed} · ${out.prompt}`
        );
        pushArchive(out);
      }
      statusPill.dataset.state = "ready";
      statusText.textContent = "L4 · warm";
    } catch (err) {
      errorBanner.textContent = `Generation failed: ${err.message}. If the Modal GPU was cold-starting, click Weave Tapestry once more!`;
      errorBanner.classList.add("is-visible");
    } finally {
      clearInterval(timer);
      weavingVeil.classList.remove("is-active");
      weaveBtn.disabled = false;
      busy = false;
    }
  });
})();
