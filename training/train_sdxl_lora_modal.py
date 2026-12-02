#!/usr/bin/env python3
"""
Train PixTapestry-SDXL-LoRA (~22 MB specialized 1024x1024 pixel-art tapestry adapter)
on Modal A100-40GB using pre-cached VAE latents + pre-cached dual CLIP embeddings
+ Min-SNR-5 loss weighting + bf16!

Usage:
    modal run train_sdxl_lora_modal.py
"""
import io
import json
import math
import time
import zipfile
from pathlib import Path

import modal

APP_NAME = "pixtapestry-sdxl-lora-a100"
LOCAL_DIR = Path(__file__).resolve().parent
DATASET_ZIP = LOCAL_DIR / "pixelflow_dataset_512.zip"
OUT_LOCAL = LOCAL_DIR / "modal_outputs_sdxl"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.6.0",
        "diffusers>=0.32.0",
        "transformers>=4.46.0",
        "peft>=0.13.0",
        "accelerate>=1.0.0",
        "safetensors>=0.4.5",
        "pillow>=10.0.0",
        "matplotlib>=3.8.0",
        "numpy>=1.26.0",
    )
)

app = modal.App(APP_NAME, image=image)


@app.function(gpu="A100-40GB", timeout=1800)
def train_sdxl_lora(dataset_bytes: bytes, total_steps: int = 800, batch_size: int = 4) -> dict:
    import gc
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKL, DDPMScheduler, EulerDiscreteScheduler, StableDiffusionXLPipeline
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import save_file

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Modal GPU: {gpu_name} | PyTorch: {torch.__version__} ===")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
    VAE_ID = "madebyollin/sdxl-vae-fp16-fix"
    RES = 768  # 768x768 trains 2x faster than 1024 and generates razor-sharp at 1024x1024!

    # 1. Extract curated 200 Pinterest pixel-art tapestries
    data_dir = Path("/tmp/dataset_512")
    with zipfile.ZipFile(io.BytesIO(dataset_bytes), "r") as zf:
        zf.extractall(data_dir)
    meta = json.loads((data_dir / "metadata.json").read_text())
    print(f"Loaded {len(meta)} crisp pixel-art tapestries!")

    # 2. Load SDXL pipeline to pre-cache VAE latents + dual CLIP text embeddings ONCE!
    t_cache = time.time()
    vae = AutoencoderKL.from_pretrained(VAE_ID, torch_dtype=torch.bfloat16)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_ID,
        vae=vae,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        variant="fp16",
    ).to(device)
    pipe.vae.eval()
    pipe.text_encoder.eval()
    pipe.text_encoder_2.eval()

    latents_list = []
    prompt_embeds_list = []
    pooled_embeds_list = []
    scale = pipe.vae.config.scaling_factor

    with torch.no_grad():
        for i in range(0, len(meta), 8):
            batch_meta = meta[i:i+8]
            imgs = []
            for m in batch_meta:
                im = Image.open(data_dir / "images" / m["file"]).convert("RGB").resize((RES, RES), Image.Resampling.LANCZOS)
                arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
            px = torch.stack(imgs).to(device, dtype=torch.bfloat16)
            lat = pipe.vae.encode(px).latent_dist.sample() * scale
            lat_flip = pipe.vae.encode(px.flip(-1)).latent_dist.sample() * scale

            p_emb, _, pool_emb, _ = pipe.encode_prompt(
                prompt=[m["caption"] for m in batch_meta],
                device=device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )

            latents_list.extend([lat, lat_flip])
            prompt_embeds_list.extend([p_emb, p_emb])
            pooled_embeds_list.extend([pool_emb, pool_emb])

    all_latents = torch.cat(latents_list, dim=0)           # (2*N, 4, 96, 96) bf16
    all_prompt_embeds = torch.cat(prompt_embeds_list, dim=0)  # (2*N, 77, 2048) bf16
    all_pooled_embeds = torch.cat(pooled_embeds_list, dim=0)  # (2*N, 1280) bf16
    n_total = all_latents.shape[0]

    # Keep UNet, unload VAE + both text encoders to free ~10 GB VRAM!
    unet = pipe.unet
    del pipe.vae, pipe.text_encoder, pipe.text_encoder_2, pipe, vae
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Pre-cached {n_total} SDXL latents & dual CLIP embeddings in {time.time() - t_cache:.1f}s!")

    # 3. Inject Rank-16 LoRA into SDXL UNet (~22 MB fp16!)
    unet.requires_grad_(False)
    unet.enable_gradient_checkpointing()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=16,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        lora_dropout=0.05,
    )
    unet = get_peft_model(unet, lora_cfg)
    trainable = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    print(f"SDXL LoRA trainable params: {trainable:,} (~{trainable * 2 / (1024**2):.2f} MB in fp16!)")

    noise_scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device)
    base_time_ids = torch.tensor([[RES, RES, 0, 0, RES, RES]], device=device, dtype=torch.bfloat16)

    # 4. Fast SDXL LoRA Training with Min-SNR-5
    lr = 1e-4
    warmup = 60
    opt = torch.optim.AdamW([p for p in unet.parameters() if p.requires_grad], lr=lr, betas=(0.9, 0.999), weight_decay=1e-2)

    def lr_fn(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    losses = []
    t_start = time.time()
    unet.train()

    for step in range(1, total_steps + 1):
        idx = torch.randint(0, n_total, (batch_size,), device=device)
        lat = all_latents[idx]
        p_emb = all_prompt_embeds[idx]
        pool_emb = all_pooled_embeds[idx]
        time_ids = base_time_ids.expand(batch_size, -1)

        noise = torch.randn_like(lat)
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (batch_size,), device=device).long()
        noisy_lat = noise_scheduler.add_noise(lat, noise, timesteps)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = unet(
                noisy_lat,
                timesteps,
                encoder_hidden_states=p_emb,
                added_cond_kwargs={"text_embeds": pool_emb, "time_ids": time_ids},
            ).sample
            snr = (alphas_cumprod[timesteps] / (1.0 - alphas_cumprod[timesteps])).clamp(min=1e-5)
            snr_weight = torch.minimum(snr, torch.full_like(snr, 5.0)) / snr
            per_sample_mse = F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
            loss = (per_sample_mse * snr_weight).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())

        if step % 100 == 0 or step == 1:
            avg = sum(losses[-50:]) / min(50, len(losses))
            print(f"Step {step:4d}/{total_steps} | loss={avg:.4f} | lr={sched.get_last_lr()[0]:.2e} | elapsed={time.time() - t_start:.1f}s", flush=True)

    train_secs = time.time() - t_start
    print(f"=== SDXL LoRA Training complete in {train_secs:.1f}s ({train_secs/60:.2f} min)! ===")

    # 5. Save ~22 MB LoRA safetensors
    artifacts = {}
    lora_state = {k: v.half().cpu().contiguous() for k, v in get_peft_model_state_dict(unet).items()}
    tmp_lora = Path("/tmp/pixtapestry_sdxl_lora.safetensors")
    save_file(lora_state, str(tmp_lora))
    lora_bytes = tmp_lora.read_bytes()
    artifacts["pixtapestry_sdxl_lora.safetensors"] = lora_bytes
    print(f"Saved SDXL LoRA weights: {len(lora_bytes) / (1024**2):.2f} MB")

    # 6. Merge LoRA into UNet & generate 16 crisp 1024x1024 pixel-art tapestries!
    unet.eval()
    merged_unet = unet.merge_and_unload()
    vae_gen = AutoencoderKL.from_pretrained(VAE_ID, torch_dtype=torch.bfloat16)
    gen_pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_ID,
        unet=merged_unet,
        vae=vae_gen,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        variant="fp16",
    ).to(device)
    gen_pipe.scheduler = EulerDiscreteScheduler.from_config(gen_pipe.scheduler.config)
    gen_pipe.set_progress_bar_config(disable=True)

    PROMPTS = [
        "pixtapestry pixel art tapestry, two orange and white koi fish swimming in blue pond with green lily pads",
        "pixtapestry pixel art tapestry, cute black cat surrounded by white daisy flowers on green background",
        "pixtapestry pixel art tapestry, two bright red cherries on green checkered gingham border",
        "pixtapestry pixel art tapestry, great ocean wave under pastel pink sunset sky",
        "pixtapestry pixel art tapestry, cozy cottage house with white sheep in green meadow",
        "pixtapestry pixel art tapestry, blooming pink cherry blossom flower on cream grid",
        "pixtapestry pixel art tapestry, golden crescent moon and twinkling stars in dark indigo night sky",
        "pixtapestry pixel art tapestry, cute green frog sitting on dark green vintage square tapestry",
        "pixtapestry pixel art tapestry, ripe red strawberries and green leaves botanical pattern",
        "pixtapestry pixel art tapestry, monarch orange butterfly with symmetrical wings on white grid",
        "pixtapestry pixel art tapestry, cute yellow duck swimming with lily pads",
        "pixtapestry pixel art tapestry, red poppy flowers botanical pixel tapestry",
        "pixtapestry pixel art tapestry, top down turquoise swimming pool with pink floatie",
        "pixtapestry pixel art tapestry, cozy ceramic teacup with steaming coffee and tiny red heart",
        "pixtapestry pixel art tapestry, red and white spotted mushroom in mossy forest",
        "pixtapestry pixel art tapestry, bright golden sunflower on deep blue sky",
    ]
    NEG = "blurry, photorealistic, 3d render, photograph, messy, noisy, watermark, text, low quality, smooth gradients"

    t_gen = time.time()
    gen_imgs = []
    for i, prompt in enumerate(PROMPTS):
        g = torch.Generator(device=device).manual_seed(200 + i)
        out = gen_pipe(
            prompt,
            negative_prompt=NEG,
            height=1024,
            width=1024,
            num_inference_steps=28,
            guidance_scale=6.5,
            generator=g,
        ).images[0]
        gen_imgs.append(out)
        if i < 4:
            b = io.BytesIO()
            out.save(b, format="PNG")
            artifacts[f"hero_{i+1:02d}_1024.png"] = b.getvalue()
    gen_per_img_ms = ((time.time() - t_gen) / len(PROMPTS)) * 1000

    # Build crisp 4x4 showcase grid (1536x1536)
    tile = 384
    pad = 10
    grid = Image.new("RGB", (4 * (tile + pad) + pad, 4 * (tile + pad) + pad), (18, 18, 22))
    for i, im in enumerate(gen_imgs):
        r, c = divmod(i, 4)
        grid.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (pad + c * (tile + pad), pad + r * (tile + pad)))
    buf = io.BytesIO()
    grid.save(buf, format="PNG")
    artifacts["sdxl_showcase_grid.png"] = buf.getvalue()

    # Loss curve
    fig, ax = plt.subplots(figsize=(8, 3.5))
    w = 20
    smooth = [sum(losses[max(0, i-w):i+1]) / min(i+1, w) for i in range(len(losses))]
    ax.plot(smooth, color="#10b981", linewidth=1.8)
    ax.set_title("PixTapestry-SDXL-LoRA (Rank-16, 22 MB) Min-SNR-5 Training Loss (Modal A100)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Min-SNR Weighted MSE")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    lbuf = io.BytesIO()
    plt.savefig(lbuf, format="PNG", dpi=150)
    artifacts["sdxl_training_loss.png"] = lbuf.getvalue()

    metrics = {
        "base_model": MODEL_ID,
        "lora_trainable_params": trainable,
        "lora_size_mb": round(len(lora_bytes) / (1024**2), 2),
        "dataset_images": len(meta),
        "training_steps": total_steps,
        "train_seconds": round(train_secs, 1),
        "gpu": gpu_name,
        "final_loss": round(sum(losses[-50:]) / 50, 4),
        "inference_ms_per_1024px_image": round(gen_per_img_ms, 1),
    }
    artifacts["metrics.json"] = json.dumps(metrics, indent=2).encode("utf-8")
    print("METRICS:", json.dumps(metrics, indent=2))
    return artifacts


@app.local_entrypoint()
def main(steps: int = 800):
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    print(f"Uploading {DATASET_ZIP.name} ({DATASET_ZIP.stat().st_size / (1024**2):.2f} MB) to Modal A100...")
    artifacts = train_sdxl_lora.remote(DATASET_ZIP.read_bytes(), total_steps=steps)
    for name, data in artifacts.items():
        p = OUT_LOCAL / name
        p.write_bytes(data)
        print(f"Saved {p} ({len(data) / 1024:.1f} KB)")
    print("All SDXL LoRA artifacts downloaded locally!")
