/* Archive page: renders all 16 crisp square tapestries with mood filtering and Studio remix links */
(() => {
  const { openLightbox } = window.PixShared;

  const ARROW_SVG = `<svg class="ui-ico-sm arrow-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 8h9M8.5 4l4 4-4 4"/></svg>`;

  const PIECES = [
    { img: "gallery/hero_01.webp", full: "results/hero_01_1024.png", title: "Koi Pond", cat: "creatures", prompt: "two orange and white koi fish swimming in blue pond with green lily pads" },
    { img: "gallery/hero_02.webp", full: "results/hero_02_1024.png", title: "Daisy Cat", cat: "creatures", prompt: "cute black cat surrounded by white daisy flowers on green background" },
    { img: "gallery/hero_03.webp", full: "results/hero_03_1024.png", title: "Gingham Cherries", cat: "patterns", prompt: "two bright red cherries on green checkered gingham border" },
    { img: "gallery/hero_04.webp", full: "results/hero_04_1024.png", title: "Pink Sunset Wave", cat: "scenes", prompt: "great ocean wave under pastel pink sunset sky" },
    { img: "gallery/tile_05.webp", full: "gallery/tile_05.webp", title: "Hillside Sheep", cat: "scenes", prompt: "cozy cottage house with white sheep in green meadow" },
    { img: "gallery/tile_06.webp", full: "gallery/tile_06.webp", title: "Sakura Weave", cat: "botanicals", prompt: "blooming pink cherry blossom flower on cream grid" },
    { img: "gallery/tile_07.webp", full: "gallery/tile_07.webp", title: "Indigo Stars", cat: "patterns", prompt: "golden crescent moon and twinkling stars in dark indigo night sky" },
    { img: "gallery/tile_08.webp", full: "gallery/tile_08.webp", title: "Meadow Frogs", cat: "creatures", prompt: "cute green frog sitting on dark green vintage square tapestry" },
    { img: "gallery/tile_09.webp", full: "gallery/tile_09.webp", title: "Berry Quilt", cat: "botanicals", prompt: "ripe red strawberries and green leaves botanical pattern" },
    { img: "gallery/tile_10.webp", full: "gallery/tile_10.webp", title: "Monarch Linen", cat: "creatures", prompt: "monarch orange butterfly with symmetrical wings on woven linen grid" },
    { img: "gallery/tile_11.webp", full: "gallery/tile_11.webp", title: "Pond Ducklings", cat: "creatures", prompt: "cute yellow ducks swimming with water lilies" },
    { img: "gallery/tile_12.webp", full: "gallery/tile_12.webp", title: "Red Poppies", cat: "botanicals", prompt: "red poppy flowers botanical pixel tapestry" },
    { img: "gallery/tile_13.webp", full: "gallery/tile_13.webp", title: "Pastel Pool", cat: "patterns", prompt: "top down turquoise swimming pool with pink floatie" },
    { img: "gallery/tile_14.webp", full: "gallery/tile_14.webp", title: "Morning Teacup", cat: "scenes", prompt: "cozy ceramic teacup with steaming coffee and tiny red heart" },
    { img: "gallery/tile_15.webp", full: "gallery/tile_15.webp", title: "Forest Toadstools", cat: "botanicals", prompt: "red and white spotted mushrooms in a mossy forest meadow" },
    { img: "gallery/tile_16.webp", full: "gallery/tile_16.webp", title: "Blue Sky Sunflowers", cat: "botanicals", prompt: "bright golden sunflower on deep blue sky" },
  ];

  const gridEl = document.getElementById("archive-grid");
  const filterBar = document.getElementById("filter-bar");
  const countEl = document.getElementById("filter-count");
  let activeCat = "all";

  function render() {
    gridEl.innerHTML = "";
    const shown = activeCat === "all" ? PIECES : PIECES.filter((p) => p.cat === activeCat);
    if (countEl) {
      countEl.textContent = `${shown.length} ${shown.length === 1 ? "piece" : "pieces"}`;
    }
    shown.forEach((p, idx) => {
      const fig = document.createElement("figure");
      fig.className = "art-card";

      const box = document.createElement("div");
      box.className = "square-media";
      const im = document.createElement("img");
      im.src = p.img;
      im.alt = p.title;
      im.width = 384;
      im.height = 384;
      if (idx < 4) im.fetchPriority = idx === 0 ? "high" : "auto";
      else im.loading = "lazy";
      im.addEventListener("click", () => openLightbox(p.full, p.title, p.title, p.prompt));
      box.appendChild(im);

      const meta = document.createElement("figcaption");
      meta.className = "art-meta";
      const remixHref = `studio.html?prompt=${encodeURIComponent(p.prompt)}`;
      meta.innerHTML = `<strong>${p.title}</strong><a class="art-remix" href="${remixHref}"><span>Remix</span>${ARROW_SVG}</a>`;

      fig.append(box, meta);
      gridEl.appendChild(fig);
    });
  }

  filterBar.querySelectorAll(".pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeCat = btn.dataset.cat;
      filterBar.querySelectorAll(".pill-btn").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      render();
    });
  });

  render();
})();
