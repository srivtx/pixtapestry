#!/usr/bin/env python3
"""
PixTapestry Serverless GPU API on Modal (NVIDIA L4, scales to zero = $0 idle).

Features:
- Multi-model registry driven by models.json (hot-swaps LoRAs from Modal Volume /weights)
- Zero-cost idle (scales to 0 containers after 120s of inactivity)
- CORS enabled for Vercel frontend (e.g. https://pixtapestry.srivtx.xyz)
- Supports SDXL LoRA models AND Base SDXL A/B comparison on the same warm container

Deploy:
    1. Upload weights once:  modal run backend/upload_weights.py
    2. Deploy serverless API: modal deploy backend/modal_api.py
"""
import base64
import io
import os
import secrets
import time
from pathlib import Path
from typing import Optional

import modal

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_JSON = ROOT_DIR / "models.json"
REGISTRY_PY = ROOT_DIR / "backend" / "registry.py"

VOLUME_NAME = "pixtapestry-weights"
WEIGHTS_MOUNT = "/weights"
HF_CACHE_VOL = "pixtapestry-hf-cache"

weights_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOL, create_if_missing=True)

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
        "fastapi[standard]>=0.115.0",
        "pydantic>=2.7.0",
    )
    .env({"HF_HOME": "/hf-cache"})
    .add_local_file(str(MODELS_JSON), remote_path="/root/models.json")
    .add_local_file(str(REGISTRY_PY), remote_path="/root/registry.py")
)

app = modal.App("pixtapestry-api", image=image)


@app.cls(
    gpu="L4",
    scaledown_window=120,
    timeout=300,
    volumes={
        WEIGHTS_MOUNT: weights_vol,
        "/hf-cache": hf_cache_vol,
    },
)
class PixTapestryEngine:
    @modal.enter()
    def load_base(self):
        import sys
        sys.path.insert(0, "/root")
        import torch
        from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from safetensors.torch import load_file
        from registry import ModelRegistry

        self.registry = ModelRegistry(Path("/root/models.json"))
        self.device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        default_spec = self.registry.get()
        vae = AutoencoderKL.from_pretrained(default_spec.vae_model, torch_dtype=torch.bfloat16)
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            default_spec.base_model,
            vae=vae,
            torch_dtype=torch.bfloat16,
            use_safetensors=True,
            variant="fp16",
        ).to(self.device)
        self.pipe.scheduler = EulerDiscreteScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.set_progress_bar_config(disable=True)

        # Hot-load every ready SDXL LoRA adapter present in /weights
        self.loaded_adapters = set()
        first_peft = True
        for m in self.registry._models.values():
            if m.family != "sdxl-lora" or not m.weights_file:
                continue
            wpath = Path(WEIGHTS_MOUNT) / m.weights_file
            if not wpath.exists():
                print(f"[WARN] Missing weights in volume: {wpath}")
                continue
            cfg = LoraConfig(
                r=m.lora_rank,
                lora_alpha=m.lora_alpha,
                target_modules=list(m.target_modules),
            )
            state = load_file(str(wpath))
            if first_peft:
                self.pipe.unet = get_peft_model(self.pipe.unet, cfg, adapter_name=m.id)
                first_peft = False
            else:
                self.pipe.unet.add_adapter(m.id, cfg)
            set_peft_model_state_dict(self.pipe.unet, state, adapter_name=m.id)
            self.loaded_adapters.add(m.id)
            print(f"[OK] Loaded LoRA adapter '{m.id}' from {wpath}")

        self.pipe.unet.eval()
        hf_cache_vol.commit()

    def _run_generation(
        self,
        prompt: str,
        model_id: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        size: Optional[int] = None,
        seed: Optional[int] = None,
        lora_scale: Optional[float] = None,
    ) -> dict:
        import sys
        sys.path.insert(0, "/root")
        import torch
        from registry import build_prompt, normalize_params

        spec = self.registry.get(model_id)
        if spec.family not in ("sdxl-lora", "sdxl-base"):
            raise ValueError(f"Model '{spec.id}' ({spec.family}) is an offline lab experiment, not served on SDXL endpoint.")

        final_prompt = build_prompt(prompt, spec)
        neg = negative_prompt if negative_prompt is not None else spec.default_negative_prompt
        actual_seed = seed if seed is not None else secrets.randbelow(2**31 - 1)
        params = normalize_params(
            spec,
            steps=steps,
            guidance_scale=guidance_scale,
            size=size,
            seed=actual_seed,
            lora_scale=lora_scale,
        )

        g = torch.Generator(device=self.device).manual_seed(params["seed"])
        t0 = time.time()

        if spec.family == "sdxl-lora" and spec.id in self.loaded_adapters:
            self.pipe.unet.set_adapter(spec.id)
            img = self.pipe(
                prompt=final_prompt,
                negative_prompt=neg,
                height=params["size"],
                width=params["size"],
                num_inference_steps=params["steps"],
                guidance_scale=params["guidance_scale"],
                generator=g,
            ).images[0]
        else:
            # Base SDXL A/B comparison with adapters cleanly disabled
            if hasattr(self.pipe.unet, "disable_adapter"):
                with self.pipe.unet.disable_adapter():
                    img = self.pipe(
                        prompt=final_prompt,
                        negative_prompt=neg,
                        height=params["size"],
                        width=params["size"],
                        num_inference_steps=params["steps"],
                        guidance_scale=params["guidance_scale"],
                        generator=g,
                    ).images[0]
            else:
                img = self.pipe(
                    prompt=final_prompt,
                    negative_prompt=neg,
                    height=params["size"],
                    width=params["size"],
                    num_inference_steps=params["steps"],
                    guidance_scale=params["guidance_scale"],
                    generator=g,
                ).images[0]

        elapsed_ms = round((time.time() - t0) * 1000, 1)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "model_id": spec.id,
            "model_name": spec.name,
            "prompt": final_prompt,
            "seed": params["seed"],
            "steps": params["steps"],
            "guidance_scale": params["guidance_scale"],
            "size": params["size"],
            "generation_ms": elapsed_ms,
            "gpu": torch.cuda.get_device_name(0),
            "image_base64": f"data:image/png;base64,{b64}",
        }

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
        from pydantic import BaseModel

        api = FastAPI(title="PixTapestry Serverless GPU API", version="1.0.0")
        api.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )

        class GenerateRequest(BaseModel):
            prompt: str
            model_id: Optional[str] = None
            negative_prompt: Optional[str] = None
            steps: Optional[int] = None
            guidance_scale: Optional[float] = None
            size: Optional[int] = None
            seed: Optional[int] = None
            lora_scale: Optional[float] = None

        @api.get("/health")
        def health():
            return {
                "status": "ok",
                "default_model": self.registry.default_model_id,
                "loaded_adapters": sorted(self.loaded_adapters),
            }

        @api.get("/models")
        def list_models():
            return {
                "default_model": self.registry.default_model_id,
                "models": self.registry.list_public(),
            }

        @api.post("/generate")
        def generate(req: GenerateRequest):
            try:
                return self._run_generation(
                    prompt=req.prompt,
                    model_id=req.model_id,
                    negative_prompt=req.negative_prompt,
                    steps=req.steps,
                    guidance_scale=req.guidance_scale,
                    size=req.size,
                    seed=req.seed,
                    lora_scale=req.lora_scale,
                )
            except (KeyError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc))

        return api
