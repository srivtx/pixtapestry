"""
Central Model Registry & request validation for PixTapestry Studio.
Designed so new trained LoRAs or standalone checkpoints can be plugged in via models.json
without modifying backend routing or frontend code.
"""
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

ALLOWED_SIZES = (512, 768, 1024)
MIN_STEPS = 8
MAX_STEPS = 40
MIN_GUIDANCE = 1.0
MAX_GUIDANCE = 12.0
MAX_PROMPT_CHARS = 400


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    family: str
    status: str
    description: str
    base_model: Optional[str]
    vae_model: Optional[str]
    weights_file: Optional[str]
    weights_size_mb: float
    trigger_prefix: str
    default_negative_prompt: str
    default_steps: int
    default_guidance: float
    default_size: int
    default_lora_scale: float
    lora_rank: int = 16
    lora_alpha: int = 16
    target_modules: tuple = ("to_k", "to_q", "to_v", "to_out.0")
    sample_prompts: tuple = ()

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "family": self.family,
            "status": self.status,
            "description": self.description,
            "weights_size_mb": self.weights_size_mb,
            "trigger_prefix": self.trigger_prefix,
            "defaults": {
                "steps": self.default_steps,
                "guidance_scale": self.default_guidance,
                "size": self.default_size,
                "lora_scale": self.default_lora_scale,
            },
            "sample_prompts": list(self.sample_prompts),
        }


class ModelRegistry:
    def __init__(self, config_path: Path):
        raw = json.loads(Path(config_path).read_text())
        self.default_model_id: str = raw["default_model"]
        self._models: Dict[str, ModelSpec] = {}
        for item in raw["models"]:
            spec = ModelSpec(
                id=item["id"],
                name=item["name"],
                family=item["family"],
                status=item["status"],
                description=item["description"],
                base_model=item.get("base_model"),
                vae_model=item.get("vae_model"),
                weights_file=item.get("weights_file"),
                weights_size_mb=float(item.get("weights_size_mb", 0.0)),
                trigger_prefix=item.get("trigger_prefix", ""),
                default_negative_prompt=item.get("default_negative_prompt", ""),
                default_steps=int(item.get("default_steps", 24)),
                default_guidance=float(item.get("default_guidance", 6.5)),
                default_size=int(item.get("default_size", 1024)),
                default_lora_scale=float(item.get("default_lora_scale", 1.0)),
                lora_rank=int(item.get("lora_rank", 16)),
                lora_alpha=int(item.get("lora_alpha", 16)),
                target_modules=tuple(item.get("target_modules", ("to_k", "to_q", "to_v", "to_out.0"))),
                sample_prompts=tuple(item.get("sample_prompts", ())),
            )
            self._models[spec.id] = spec
        if self.default_model_id not in self._models:
            raise ValueError(f"Default model '{self.default_model_id}' not found in registry")

    def get(self, model_id: Optional[str] = None) -> ModelSpec:
        mid = model_id or self.default_model_id
        if mid not in self._models:
            raise KeyError(f"Unknown model_id '{mid}'. Available: {list(self._models.keys())}")
        return self._models[mid]

    def list_public(self) -> List[Dict[str, Any]]:
        return [m.to_public_dict() for m in self._models.values()]


def build_prompt(user_prompt: str, spec: ModelSpec) -> str:
    clean = " ".join((user_prompt or "").strip().split())
    if not clean:
        raise ValueError("Prompt cannot be empty")
    if len(clean) > MAX_PROMPT_CHARS:
        clean = clean[:MAX_PROMPT_CHARS].rstrip()
    prefix = spec.trigger_prefix.strip()
    if prefix and prefix.lower() not in clean.lower():
        return f"{prefix}, {clean}"
    return clean


def normalize_params(
    spec: ModelSpec,
    steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    size: Optional[int] = None,
    seed: Optional[int] = None,
    lora_scale: Optional[float] = None,
) -> Dict[str, Any]:
    s = spec.default_steps if steps is None else int(steps)
    s = max(MIN_STEPS, min(MAX_STEPS, s))

    g = spec.default_guidance if guidance_scale is None else float(guidance_scale)
    g = max(MIN_GUIDANCE, min(MAX_GUIDANCE, g))

    sz = spec.default_size if size is None else int(size)
    if spec.family != "rectified-flow-scratch" and sz not in ALLOWED_SIZES:
        sz = min(ALLOWED_SIZES, key=lambda x: abs(x - sz))

    ls = spec.default_lora_scale if lora_scale is None else float(lora_scale)
    ls = max(0.0, min(1.5, ls))

    return {
        "steps": s,
        "guidance_scale": round(g, 2),
        "size": sz,
        "seed": seed if seed is not None else 42,
        "lora_scale": round(ls, 2),
    }
