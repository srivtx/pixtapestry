#!/usr/bin/env python3
"""
Upload trained LoRA / model weights into the persistent Modal Volume (`pixtapestry-weights`).
Run once after training a new model (no need to rebuild the Modal Docker image!).

Usage:
    modal run backend/upload_weights.py
    modal run backend/upload_weights.py --local-path /path/to/new_lora.safetensors --remote-name new_lora.safetensors
"""
from pathlib import Path
import modal

VOLUME_NAME = "pixtapestry-weights"
DEFAULT_LOCAL = Path(
    "/Users/zen/.gemini/antigravity/brain/9689dc43-5999-4548-9c8a-2db7de1feaf2/scratch/pixelflow/modal_outputs_sdxl/pixtapestry_sdxl_lora.safetensors"
)

app = modal.App("pixtapestry-weights-uploader")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.local_entrypoint()
def main(local_path: str = str(DEFAULT_LOCAL), remote_name: str = "pixtapestry_sdxl_lora.safetensors"):
    src = Path(local_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Weight file not found: {src}")
    size_mb = src.stat().st_size / (1024**2)
    print(f"Uploading {src.name} ({size_mb:.2f} MB) -> Modal Volume '{VOLUME_NAME}:/{remote_name}'...")
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(src), f"/{remote_name}")
    print(f"Uploaded successfully! Ready for `modal deploy backend/modal_api.py`.")
