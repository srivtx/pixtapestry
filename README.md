# PixTapestry — Specialized Pixel-Art Tapestry Generative Models

> Curated from a personal Pinterest pixel-art & alpha-tapestry aesthetic → trained on **NVIDIA A100-40GB (Modal)** → served via a **multi-model serverless L4 GPU backend** (\$0 idle).

![PixTapestry SDXL LoRA 16-Prompt Showcase](results/sdxl_showcase_grid.png)

---

## Highlights (`1024×1024` Native Generations)

| Koi Fish Pond Tapestry | Black Cat in Daisy Meadow | Red Cherries on Gingham | Great Wave Pink Sunset |
| :---: | :---: | :---: | :---: |
| ![Koi Pond](results/hero_01_1024.png) | ![Black Cat](results/hero_02_1024.png) | ![Cherries](results/hero_03_1024.png) | ![Great Wave](results/hero_04_1024.png) |

---

## Two Experiments, One Honest Comparison

We built and benchmarked **two completely different generative approaches** on the exact same curated Pinterest aesthetic dataset on Modal's `NVIDIA A100-SXM4-40GB`:

| Model | Architecture | Weights Size | Dataset | Steps / Time (A100) | Native Res | Final Loss | Visual Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`pixtapestry-sdxl-v1`** *(Production)* | SDXL 1.0 + Rank-16 Attention LoRA (`Min-SNR-5`, `bf16`) | **44.47 MB** | 200 sharpest pins (400 w/ flips) | 800 steps · **12.66 min** | **`1024×1024`** | `0.0651` | Razor-sharp, gallery-grade pixel tapestries with strong prompt fidelity |
| **`pixelflow-10m-scratch`** *(Research Baseline)* | Standalone 10.55M Pixel-Space Rectified Flow UNet (zero VAE, AdaGN + SDPA + Logit-Normal `t`) | **20.18 MB** | 740 curated `64×64` pins | 4,000 steps · **3.44 min** | `64×64` | `0.1218` | Learned color palettes & tapestry framing from scratch, but painterly without pretrained object priors |

![SDXL LoRA Training Loss](results/sdxl_training_loss.png)

---

## Repository Layout

```text
pixtapestry/
├── models.json                      # Central multi-model registry (plug in new LoRAs easily)
├── HOSTING_PLAN.md                  # Vercel + Modal L4 + Modal Volume architecture plan
├── backend/
│   ├── registry.py                  # Validated model registry, trigger prefixing & param bounds
│   ├── modal_api.py                 # Serverless Modal L4 FastAPI backend (/health, /models, /generate)
│   └── upload_weights.py            # Upload .safetensors weights to Modal Volume
├── training/
│   ├── prepare_dataset.py           # Pinterest pin curation, photo-noise filter & dHash dedupe
│   ├── train_sdxl_lora_modal.py     # Rank-16 SDXL LoRA A100 trainer (pre-cached latents + CLIP)
│   ├── train_pixelflow_modal.py     # From-scratch Rectified Flow A100 trainer
│   └── pixelflow_model.py           # PixelFlow-10M UNet + Heun CFG ODE sampler
├── results/                         # Verified showcase grids, 1024px heroes, loss curves & metrics.json
└── tests/
    └── test_registry.py             # Unit tests for registry, prompt formatting & safety bounds
```

---

## Quickstart

### 1. Run Local Registry & Validation Tests
```bash
python3 -m unittest discover -s tests -v
```

### 2. Deploy Serverless GPU Backend on Modal (`L4`, \$0 Idle)
```bash
modal setup
modal run backend/upload_weights.py
modal deploy backend/modal_api.py
```

### 3. Add a New Style Model Later (Multi-Model Testing)
1. Train a new `.safetensors` LoRA with `modal run training/train_sdxl_lora_modal.py`
2. Upload it: `modal run backend/upload_weights.py --local-path <file> --remote-name <name>`
3. Register it in `models.json` and run `modal deploy backend/modal_api.py`
