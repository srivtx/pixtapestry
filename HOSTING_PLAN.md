# Hosting & Multi-Model Architecture Plan

This document lays out the production hosting stack for **PixTapestry Studio** — optimized for **\$0/month idle cost**, **~5–6s `1024×1024` generation**, and **effortless multi-model experimentation**.

---

## 1. Recommended Stack

```text
  [ User Browser ]
         │
         ▼
  ┌──────────────────────────────────────────────────────────┐
  │  Frontend: Vercel (Next.js / React + Tailwind)           │
  │  • Custom domain: pixtapestry.srivtx.xyz                 │
  │  • Cost: $0/mo (Vercel Hobby)                            │
  │  • Auto-deploys on every GitHub push                     │
  │  • /api/generate proxy route (rate limit + API key hide) │
  └─────────────────────────┬────────────────────────────────┘
                            │ HTTPS POST /generate
                            ▼
  ┌──────────────────────────────────────────────────────────┐
  │  GPU Inference: Modal Serverless (NVIDIA L4, 24 GB)      │
  │  • Scales to ZERO after 120s idle → $0/mo idle cost      │
  │  • ~5–6s per 1024x1024 image (~$0.0013 / image)          │
  │  • ~22,000 free images/month inside $30 Modal credits    │
  │  • Hot-swaps multiple LoRA adapters in < 0.2s via PEFT   │
  └─────────────────────────┬────────────────────────────────┘
                            │ Mounted locally at /weights
                            ▼
  ┌──────────────────────────────────────────────────────────┐
  │  Model Weights Storage: Modal Volume + HF Hub Backup     │
  │  • Modal Volume `pixtapestry-weights` (fast local mount) │
  │  • Modal Volume `pixtapestry-hf-cache` (cached SDXL)     │
  │  • Optional Hugging Face Hub mirror for public sharing   │
  └──────────────────────────────────────────────────────────┘
```

---

## 2. Why This Stack Wins for Testing Multiple Models Later

1. **Zero-Rewrite Model Swapping (`models.json` + Modal Volume)**
   - Every new LoRA you train (e.g., *Minecraft Voxel Builds*, *Botanical Woodblock*, *Retro GameBoy Sprites*, *Isometric Rooms*) only needs:
     1. `modal run backend/upload_weights.py --local-path new.safetensors --remote-name new.safetensors`
     2. Add an entry in `models.json`
     3. `modal deploy backend/modal_api.py`
   - The frontend reads `GET /models` dynamically, so new models automatically appear in the Studio model picker!
2. **Built-In A/B Comparison (`sdxl-base-compare`)**
   - On the same warm L4 container, `unet.disable_adapter()` lets users compare **Base SDXL** vs **PixTapestry LoRA** side-by-side on the exact same seed & prompt.
3. **Predictable Economics**
   - **Vercel Frontend**: \$0/mo
   - **Modal Idle**: \$0/mo
   - **Modal Active (`L4`)**: ~\$0.0013 per `1024×1024` generation (~22,000 images within Modal's \$30/mo credit)
   - **Optional Future Speedup**: Stacking a 4-step **SDXL-Lightning** or **Hyper-SD** LoRA cuts generation to **~1.2s** and **~\$0.0004/image**.

---

## 3. Deployment Steps (Run From Your Mac Terminal)

```bash
# Step 1: Upload the 44.47 MB SDXL LoRA into the persistent Modal Volume
modal run backend/upload_weights.py

# Step 2: Deploy the serverless L4 FastAPI backend
modal deploy backend/modal_api.py
# -> Modal prints your live HTTPS URL:
#    https://crypticcc101--pixtapestry-api-pixtapestryengine-web.modal.run

# Step 3: Smoke test the live GPU endpoint
curl https://crypticcc101--pixtapestry-api-pixtapestryengine-web.modal.run/health
curl https://crypticcc101--pixtapestry-api-pixtapestryengine-web.modal.run/models
```

Then set `NEXT_PUBLIC_API_URL` (or server-side `PIXTAPESTRY_MODAL_URL`) in **Vercel** when we deploy the website in Phase 2!
