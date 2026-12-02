/* Home page interactions: hero prompt chips + playable 12x12 mini stitch-pad */
(() => {
  // Quick hero prompt chips
  const heroInput = document.getElementById("hero-prompt");
  const heroForm = document.getElementById("hero-loom-form");
  document.querySelectorAll(".hero-prompts .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      heroInput.value = btn.dataset.idea;
      heroInput.focus();
    });
  });
  heroForm.addEventListener("submit", (e) => {
    if (!heroInput.value.trim()) {
      e.preventDefault();
      heroInput.value = "glowing red paper lantern hanging over rainy Kyoto street";
      heroForm.submit();
    }
  });

  // Playable 12x12 Mini Stitch-Pad
  const canvas = document.getElementById("mini-stitch-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const activeNameEl = document.getElementById("swatch-active-name");
  const N = 12;
  const cell = canvas.width / N;

  const THREADS = [
    { name: "Koi Vermilion", hex: "#d84a24" },
    { name: "Blossom Pink", hex: "#ea7ba1" },
    { name: "Saffron", hex: "#e5a823" },
    { name: "Lily Moss", hex: "#3c7e4a" },
    { name: "Pond Indigo", hex: "#1f5f72" },
    { name: "Sky Blue", hex: "#5da9d9" },
    { name: "Espresso Ink", hex: "#1b1814" },
    { name: "Eraser (Linen)", hex: null },
  ];

  let activeColor = THREADS[0].hex;
  let hoverCell = null;
  const grid = Array.from({ length: N }, () => Array(N).fill(null));

  const BLOSSOM = [
    "............",
    "....pppp....",
    "...ppPPpp...",
    "..ppPyyPpp..",
    "..pPyyyyPp..",
    "..ppPyyPpp..",
    "...ppPPpp...",
    "....pppp....",
    ".....gg..g..",
    "....g.g.g...",
    "......gg....",
    "............",
  ];
  const KOI = [
    "bbbbbbbbbbbb",
    "bggbbboobbbb",
    "bggbboowobbb",
    "bbbbboooobbb",
    "bbbbbbboobbb",
    "bbbboobbbggb",
    "bbboowobbggb",
    "bbboooobbbbb",
    "bbbboobbbbbb",
    "bbbbbbwbbbbb",
    "bggbbbbbbggb",
    "bbbbbbbbbbbb",
  ];
  const MAP = { p: "#f4a3bf", P: "#d84a6f", y: "#e5a823", g: "#3c7e4a", b: "#1f5f72", o: "#e85d2a", w: "#faf7f0" };

  function stamp(art) {
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        grid[r][c] = MAP[art[r][c]] || null;
      }
    }
    render();
  }

  function render() {
    const isDark = document.documentElement.dataset.theme === "dark";
    ctx.fillStyle = isDark ? "#171916" : "#faf7f0";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const x = c * cell;
        const y = r * cell;
        if (grid[r][c]) {
          ctx.fillStyle = grid[r][c];
          ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
          ctx.fillStyle = "rgba(255,255,255,0.18)";
          ctx.fillRect(x + 2, y + 2, cell - 4, 3);
        }
        ctx.strokeStyle = isDark ? "rgba(243,239,230,0.09)" : "rgba(27,24,20,0.09)";
        ctx.strokeRect(x + 0.5, y + 0.5, cell - 1, cell - 1);
      }
    }

    if (hoverCell) {
      const { r, c } = hoverCell;
      ctx.strokeStyle = isDark ? "rgba(243,239,230,0.65)" : "rgba(27,24,20,0.55)";
      ctx.lineWidth = 2;
      ctx.strokeRect(c * cell + 2, r * cell + 2, cell - 4, cell - 4);
      ctx.lineWidth = 1;
    }
  }

  // Build color swatches
  const paletteEl = document.getElementById("swatch-palette");
  THREADS.forEach((t, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "swatch-btn";
    btn.title = t.name;
    btn.setAttribute("aria-label", t.name);
    btn.setAttribute("aria-pressed", String(idx === 0));
    btn.style.background = t.hex || "repeating-conic-gradient(#d8d0c0 0% 25%, #faf7f0 0% 50%) 50% / 12px 12px";
    btn.addEventListener("click", () => {
      activeColor = t.hex;
      if (activeNameEl) activeNameEl.textContent = t.name;
      paletteEl.querySelectorAll(".swatch-btn").forEach((b) => b.setAttribute("aria-pressed", "false"));
      btn.setAttribute("aria-pressed", "true");
    });
    paletteEl.appendChild(btn);
  });

  function cellFromEvent(ev) {
    const rect = canvas.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((ev.clientY - rect.top) / rect.height) * canvas.height;
    const c = Math.floor(x / cell);
    const r = Math.floor(y / cell);
    return r >= 0 && r < N && c >= 0 && c < N ? { r, c } : null;
  }

  let painting = false;
  function paintAt(ev) {
    const pos = cellFromEvent(ev);
    if (!pos) return;
    grid[pos.r][pos.c] = activeColor;
    hoverCell = pos;
    render();
  }
  canvas.addEventListener("pointerdown", (e) => { painting = true; canvas.setPointerCapture(e.pointerId); paintAt(e); });
  canvas.addEventListener("pointermove", (e) => {
    if (painting) paintAt(e);
    else {
      hoverCell = cellFromEvent(e);
      render();
    }
  });
  canvas.addEventListener("pointerup", () => { painting = false; });
  canvas.addEventListener("pointerleave", () => { hoverCell = null; render(); });

  window.addEventListener("pixtapestry-theme-change", render);

  document.getElementById("stamp-blossom").addEventListener("click", () => stamp(BLOSSOM));
  document.getElementById("stamp-koi").addEventListener("click", () => stamp(KOI));
  document.getElementById("clear-pad").addEventListener("click", () => {
    for (let r = 0; r < N; r++) grid[r].fill(null);
    render();
  });
  document.getElementById("save-swatch").addEventListener("click", () => {
    hoverCell = null;
    render();
    const link = document.createElement("a");
    link.download = "pixtapestry-swatch.png";
    link.href = canvas.toDataURL("image/png");
    link.click();
  });

  stamp(BLOSSOM);
})();
