#!/usr/bin/env python3
"""
Train PixelFlow-10M (10.55M params, 20.1 MB fp16) on Modal GPU (A100 or L4).
Usage:
    modal run train_modal.py
Downloads trained checkpoint (pixelflow_10m_fp16.pt), showcase grids, loss plot,
and metrics.json straight back to ./modal_outputs/.
"""
import io
import json
import math
import time
import zipfile
from pathlib import Path

import modal

APP_NAME = "pixelflow-10m-train"
LOCAL_DIR = Path(__file__).resolve().parent
DATASET_ZIP = LOCAL_DIR / "pixelflow_dataset.zip"
MODEL_PY = LOCAL_DIR / "model.py"
OUT_LOCAL = LOCAL_DIR / "modal_outputs"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.6.0",
        "transformers>=4.44.0",
        "pillow>=10.0.0",
        "matplotlib>=3.8.0",
        "numpy>=1.26.0",
    )
    .add_local_file(str(MODEL_PY), remote_path="/root/model.py")
)

app = modal.App(APP_NAME, image=image)


@app.function(gpu="A100-40GB", timeout=1800)
def train_pixelflow(dataset_bytes: bytes, total_steps: int = 4000, batch_size: int = 64) -> dict:
    import copy
    import sys
    sys.path.insert(0, "/root")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPTokenizer

    from model import PixelFlowUNet, sample_rectified_flow

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"=== Modal GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | PyTorch: {torch.__version__} ===")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # 1. Extract dataset
    data_dir = Path("/tmp/dataset")
    with zipfile.ZipFile(io.BytesIO(dataset_bytes), "r") as zf:
        zf.extractall(data_dir)
    meta = json.loads((data_dir / "metadata.json").read_text())
    print(f"Loaded {len(meta)} curated 64x64 pixel-art images!")

    # 2. Pre-cache CLIP ViT-B/32 text embeddings ONCE, then unload CLIP
    t_clip = time.time()
    clip_id = "openai/clip-vit-base-patch32"
    tokenizer = CLIPTokenizer.from_pretrained(clip_id)
    clip_model = CLIPModel.from_pretrained(clip_id).to(device).eval()

    @torch.no_grad()
    def encode_texts(texts, bs=128):
        embs = []
        for i in range(0, len(texts), bs):
            tok = tokenizer(texts[i:i+bs], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
            feat = clip_model.get_text_features(**tok)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output if hasattr(feat, "pooler_output") else feat[0]
            feat = feat / feat.norm(dim=-1, keepdim=True)
            embs.append(feat.float().cpu())
        return torch.cat(embs, dim=0)

    captions = [m["caption"] for m in meta]
    text_embs = encode_texts(captions)

    SHOWCASE_PROMPTS = [
        "pixel art tapestry, koi fish in blue water pond with lily pads",
        "pixel art tapestry, cute black cat with white flowers on green background",
        "pixel art tapestry, red cherries on green checkered gingham border",
        "pixel art tapestry, blue ocean wave sunset sky",
        "pixel art tapestry, cozy cottage house with sheep in green meadow",
        "pixel art tapestry, pink cherry blossom flower",
        "pixel art tapestry, yellow crescent moon and stars in dark night sky",
        "pixel art tapestry, cute frog on dark green square tapestry",
        "pixel art tapestry, red strawberries and green leaves pattern",
        "pixel art tapestry, orange butterfly with colorful wings",
        "pixel art tapestry, cute yellow duck pixel art",
        "pixel art tapestry, blooming red poppy flowers pattern",
        "pixel art tapestry, swimming pool with pink floatie top view",
        "pixel art tapestry, green four leaf clover pixel pattern",
        "pixel art tapestry, cute pixel mushroom in forest",
        "pixel art tapestry, colorful hummingbird flying",
    ]
    showcase_embs = encode_texts(SHOWCASE_PROMPTS).to(device)

    del clip_model
    torch.cuda.empty_cache()
    print(f"Pre-cached {len(captions)} CLIP embeddings in {time.time() - t_clip:.1f}s and freed VRAM.")

    # 3. Load all 64x64 images straight into GPU VRAM (~30 MB total -> zero dataloader bottleneck!)
    imgs_list = []
    for m in meta:
        im = Image.open(data_dir / "images" / m["file"]).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        imgs_list.append(torch.from_numpy(arr).permute(2, 0, 1))
    all_imgs = torch.stack(imgs_list).to(device)
    all_embs = text_embs.to(device)
    n_samples = all_imgs.shape[0]
    print(f"In-VRAM tensors: images={tuple(all_imgs.shape)}, embs={tuple(all_embs.shape)}")

    # 4. Model + EMA + Rectified Flow training
    model = PixelFlowUNet().to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PixelFlowUNet parameters: {n_params:,} ({n_params * 2 / (1024**2):.2f} MB in fp16)")

    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
    train_model = torch.compile(model) if use_bf16 else model
    print(f"Mixed precision: {amp_dtype} | torch.compile: {use_bf16}")

    lr = 3e-4
    warmup_steps = 150
    ema_decay = 0.995
    cfg_drop = 0.15
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=1e-4)

    def lr_schedule(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_schedule)

    def render_grid_bytes(samples, upscale=4) -> bytes:
        n = samples.shape[0]
        cols = int(math.ceil(math.sqrt(n)))
        rows = int(math.ceil(n / cols))
        imgs = ((samples.clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
        tile = 64 * upscale
        pad = 8
        canvas = Image.new("RGB", (cols * (tile + pad) + pad, rows * (tile + pad) + pad), (18, 18, 22))
        for i, arr in enumerate(imgs):
            r, c = divmod(i, cols)
            im = Image.fromarray(arr).resize((tile, tile), Image.Resampling.NEAREST)
            canvas.paste(im, (pad + c * (tile + pad), pad + r * (tile + pad)))
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        return buf.getvalue()

    losses = []
    artifacts = {}
    t_start = time.time()

    for step in range(1, total_steps + 1):
        idx = torch.randint(0, n_samples, (batch_size,), device=device)
        x1 = all_imgs[idx]
        cond = all_embs[idx].clone()

        # On-the-fly GPU augmentations
        flip_mask = torch.rand(batch_size, device=device) < 0.5
        x1 = torch.where(flip_mask[:, None, None, None], x1.flip(-1), x1)
        jitter = 1.0 + (torch.rand(batch_size, 1, 1, 1, device=device) - 0.5) * 0.08
        x1 = (x1 * jitter).clamp(-1.0, 1.0)

        # CFG unconditional dropout
        drop_mask = torch.rand(batch_size, device=device) < cfg_drop
        cond = torch.where(drop_mask[:, None], model.null_text.expand(batch_size, -1), cond)

        # Rectified Flow with Logit-Normal timestep sampling (SD3/FLUX)
        t = torch.sigmoid(torch.randn(batch_size, device=device))
        x0 = torch.randn_like(x1)
        t_view = t[:, None, None, None]
        xt = (1.0 - t_view) * x0 + t_view * x1
        v_target = x1 - x0

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            v_pred = train_model(xt, t, cond)
            loss = F.mse_loss(v_pred, v_target)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        with torch.no_grad():
            for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                p_ema.lerp_(p, 1.0 - ema_decay)

        losses.append(loss.item())

        if step % 350 == 0 or step == 1:
            elapsed = time.time() - t_start
            avg_loss = sum(losses[-100:]) / min(100, len(losses))
            print(f"Step {step:4d}/{total_steps} | loss={avg_loss:.4f} | lr={sched.get_last_lr()[0]:.2e} | elapsed={elapsed:.1f}s", flush=True)

        if step in (1000, 2000, total_steps):
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                gen = sample_rectified_flow(ema_model, showcase_embs, steps=25, cfg_scale=3.5, seed=42)
            artifacts[f"samples_step_{step}.png"] = render_grid_bytes(gen.float(), upscale=4)

    total_time = time.time() - t_start
    print(f"=== Training complete in {total_time:.1f}s ({total_time/60:.2f} min)! ===")

    # Loss plot
    fig, ax = plt.subplots(figsize=(8, 3.5))
    w = 25
    smooth = [sum(losses[max(0, i-w):i+1]) / min(i+1, w) for i in range(len(losses))]
    ax.plot(smooth, color="#ff6b6b", linewidth=1.8)
    ax.set_title("PixelFlow-10M Rectified Flow Training Loss (Modal A100)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Velocity MSE Loss")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="PNG", dpi=150)
    artifacts["training_loss.png"] = buf.getvalue()

    # Export standalone 20 MB fp16 checkpoint
    state_fp16 = {k: v.half().cpu() for k, v in ema_model.state_dict().items()}
    ckpt_buf = io.BytesIO()
    torch.save({
        "model_state_dict": state_fp16,
        "config": {"in_ch": 3, "base_ch": 64, "ch_mults": (1, 2, 3, 4), "text_dim": 512, "cond_dim": 256},
        "training_steps": total_steps,
        "dataset_size": n_samples,
        "train_seconds": round(total_time, 1),
        "final_loss": round(sum(losses[-100:]) / 100, 4),
        "showcase_prompts": SHOWCASE_PROMPTS,
    }, ckpt_buf)
    ckpt_bytes = ckpt_buf.getvalue()
    artifacts["pixelflow_10m_fp16.pt"] = ckpt_bytes

    # Benchmark GPU & CPU generation speed (1 image, 20 steps)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        torch.cuda.synchronize()
        t0 = time.time()
        _ = sample_rectified_flow(ema_model, showcase_embs[:1], steps=20, cfg_scale=3.5, seed=7)
        torch.cuda.synchronize()
        gpu_ms = (time.time() - t0) * 1000

    cpu_model = PixelFlowUNet().eval()
    cpu_model.load_state_dict({k: v.float() for k, v in state_fp16.items()})
    t0 = time.time()
    _ = sample_rectified_flow(cpu_model, showcase_embs[:1].cpu(), steps=20, cfg_scale=3.5, seed=7)
    cpu_ms = (time.time() - t0) * 1000

    metrics = {
        "parameters": n_params,
        "checkpoint_mb_fp16": round(len(ckpt_bytes) / (1024**2), 2),
        "dataset_size": n_samples,
        "training_steps": total_steps,
        "train_seconds": round(total_time, 1),
        "gpu": gpu_name,
        "final_loss": round(sum(losses[-100:]) / 100, 4),
        "inference_gpu_ms_20steps": round(gpu_ms, 1),
        "inference_cpu_ms_20steps": round(cpu_ms, 1),
    }
    artifacts["metrics.json"] = json.dumps(metrics, indent=2).encode("utf-8")
    print("METRICS:", json.dumps(metrics, indent=2))
    return artifacts


@app.local_entrypoint()
def main(steps: int = 4000):
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    print(f"Uploading {DATASET_ZIP.name} ({DATASET_ZIP.stat().st_size / (1024**2):.2f} MB) to Modal A100...")
    dataset_bytes = DATASET_ZIP.read_bytes()
    artifacts = train_pixelflow.remote(dataset_bytes, total_steps=steps)
    for name, data in artifacts.items():
        p = OUT_LOCAL / name
        p.write_bytes(data)
        print(f"Saved {p} ({len(data) / 1024:.1f} KB)")
    print("All artifacts downloaded locally!")
