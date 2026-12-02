"""Unit tests for PixTapestry ModelRegistry, prompt formatting, and request validation."""
import ast
from pathlib import Path
import unittest

from backend.registry import ModelRegistry, build_prompt, normalize_params

ROOT = Path(__file__).resolve().parent.parent


class TestModelRegistry(unittest.TestCase):
    def setUp(self):
        self.registry = ModelRegistry(ROOT / "models.json")

    def test_default_model_and_listing(self):
        default = self.registry.get()
        self.assertEqual(default.id, "pixtapestry-sdxl-v1")
        self.assertEqual(default.family, "sdxl-lora")
        self.assertEqual(default.weights_file, "pixtapestry_sdxl_lora.safetensors")

        public_models = self.registry.list_public()
        ids = [m["id"] for m in public_models]
        self.assertIn("pixtapestry-sdxl-v1", ids)
        self.assertIn("sdxl-base-compare", ids)
        self.assertIn("pixelflow-10m-scratch", ids)

    def test_unknown_model_raises(self):
        with self.assertRaises(KeyError):
            self.registry.get("nonexistent-model")

    def test_prompt_trigger_prefixing_and_sanitization(self):
        spec = self.registry.get("pixtapestry-sdxl-v1")
        p1 = build_prompt("  cute orange fox   in snow  ", spec)
        self.assertEqual(p1, "pixtapestry pixel art tapestry, cute orange fox in snow")

        # Should not duplicate trigger prefix if user already typed it
        p2 = build_prompt("pixtapestry pixel art tapestry, red apple", spec)
        self.assertEqual(p2, "pixtapestry pixel art tapestry, red apple")

        with self.assertRaises(ValueError):
            build_prompt("   ", spec)

    def test_parameter_clamping_and_size_snapping(self):
        spec = self.registry.get("pixtapestry-sdxl-v1")
        clamped = normalize_params(
            spec,
            steps=999,
            guidance_scale=50.0,
            size=900,
            seed=123,
            lora_scale=3.0,
        )
        self.assertEqual(clamped["steps"], 40)
        self.assertEqual(clamped["guidance_scale"], 12.0)
        self.assertEqual(clamped["size"], 1024)
        self.assertEqual(clamped["seed"], 123)
        self.assertEqual(clamped["lora_scale"], 1.5)

        low = normalize_params(spec, steps=1, guidance_scale=0.1, size=400, lora_scale=-2.0)
        self.assertEqual(low["steps"], 8)
        self.assertEqual(low["guidance_scale"], 1.0)
        self.assertEqual(low["size"], 512)
        self.assertEqual(low["lora_scale"], 0.0)

    def test_all_python_modules_parse_cleanly(self):
        for py_file in list((ROOT / "backend").glob("*.py")) + list((ROOT / "training").glob("*.py")):
            ast.parse(py_file.read_text(), filename=str(py_file))


if __name__ == "__main__":
    unittest.main()
