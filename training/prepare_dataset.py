#!/usr/bin/env python3
"""
Merge, download, filter, deduplicate, and package Pinterest pixel-art / tapestry pins
into a crisp 64x64 dataset zip ready for PixelFlow-10M training.
"""
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

TMP_DIR = Path("/private/var/folders/lc/r25hfwjs4j963w2f40s9rc5h0000gn/T")
PIN_FILES = [TMP_DIR / "pinterest_pins.json", TMP_DIR / "pinterest_pins_v2.json"]
OUT_DIR = Path("/Users/zen/.gemini/antigravity/brain/9689dc43-5999-4548-9c8a-2db7de1feaf2/scratch/pixelflow")
RAW_DIR = OUT_DIR / "data" / "raw_cache"
CLEAN_DIR = OUT_DIR / "data" / "clean_64_v2"
RAW_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Referer": "https://in.pinterest.com/",
}

PIXEL_KEYWORDS = (
    "pixel", "pattern", "stitch", "grid", "mosaic", "tapestry", "crochet",
    "bead", "knit", "square", "sprite", "flower", "fish", "cat", "frog",
    "cherry", "duck", "wave", "mushroom", "butterfly", "bird", "star", "moon",
)
BAN_KEYWORDS = (
    "iphone", "tattoo", "tax", "system", "screen", "app", "phone", "ui",
    "website", "tutorial", "holding", "hand", "bracelet on", "wrist",
)


def url_key(url: str) -> str:
    return hashlib.md5(url.encode("utf-8")).hexdigest()[:12]


def download_one(item):
    key = url_key(item["url"])
    raw_path = RAW_DIR / f"{key}.png"
    if raw_path.exists():
        try:
            with Image.open(raw_path) as im:
                w, h = im.size
            return {**item, "path": str(raw_path), "w": w, "h": h}
        except Exception:
            raw_path.unlink(missing_ok=True)

    for url in [item["url"], item.get("fallback", "")]:
        if not url:
            continue
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = resp.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img.save(raw_path)
            return {**item, "path": str(raw_path), "w": img.width, "h": img.height}
        except Exception:
            continue
    return None


def dhash(img: Image.Image, hash_size: int = 8) -> int:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    h = 0
    for bit in diff.flatten():
        h = (h << 1) | int(bit)
    return h


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def pixel_art_score(img: Image.Image) -> dict:
    small = img.resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)

    dx = np.abs(arr[:, 1:, :] - arr[:, :-1, :]).mean(axis=2)
    dy = np.abs(arr[1:, :, :] - arr[:-1, :, :]).mean(axis=2)

    flat_ratio = float(((dx < 6.0).mean() + (dy < 6.0).mean()) / 2.0)
    sharp_ratio = float(((dx > 22.0).mean() + (dy > 22.0).mean()) / 2.0)

    q = (arr // 24).astype(np.int32)
    codes = q[:, :, 0] * 121 + q[:, :, 1] * 11 + q[:, :, 2]
    _, counts = np.unique(codes, return_counts=True)
    major_colors = int((counts >= 128 * 128 * 0.005).sum())

    sat = float((arr.max(axis=2) - arr.min(axis=2)).mean())

    is_pixel_like = (
        (flat_ratio >= 0.42 or (flat_ratio >= 0.30 and sharp_ratio >= 0.08))
        and major_colors <= 38
        and sat >= 10.0
    )
    return {
        "flat_ratio": round(flat_ratio, 3),
        "sharp_ratio": round(sharp_ratio, 3),
        "major_colors": major_colors,
        "sat": round(sat, 1),
        "is_pixel_like": is_pixel_like,
    }


def clean_caption(alt: str) -> str:
    text = alt.strip()
    text = re.sub(r"(?i)this may contain:?", "", text)
    text = re.sub(
        r"(?i)\b(pin|pinterest|pattern\s*#\d+|alpha pattern\s*#\d+|braceletbook|free\s+pattern|tutorial|diy|crochet|knitting|cross\s*stitch|perler\s*beads?)\b",
        "",
        text,
    )
    text = re.sub(r"[^a-zA-Z0-9,\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" ,-")
    words = text.split()[:14]
    cleaned = " ".join(words).strip()
    if len(cleaned) < 4:
        return "pixel art tapestry illustration"
    return f"pixel art tapestry, {cleaned.lower()}"


def center_crop_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def main():
    merged = {}
    for pf in PIN_FILES:
        if pf.exists():
            for p in json.loads(pf.read_text()):
                if p["url"] not in merged:
                    merged[p["url"]] = p
    pins = list(merged.values())
    print(f"Merged {len(pins)} unique pin URLs. Downloading in parallel...")

    downloaded = []
    with ThreadPoolExecutor(max_workers=32) as ex:
        futs = [ex.submit(download_one, p) for p in pins]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                downloaded.append(res)

    print(f"Downloaded/cached {len(downloaded)}/{len(pins)} images.")

    # Clear old clean_64_v2
    for f in CLEAN_DIR.glob("*.png"):
        f.unlink()

    kept = []
    seen_hashes = []
    rejected = {"small": 0, "aspect": 0, "ban": 0, "home_non_pixel": 0, "photo_noise": 0, "dup": 0}

    for item in downloaded:
        alt_l = (item.get("alt") or "").lower()
        if any(b in alt_l for b in BAN_KEYWORDS):
            rejected["ban"] += 1
            continue
        if item.get("source") == "home" and not any(k in alt_l for k in PIXEL_KEYWORDS):
            rejected["home_non_pixel"] += 1
            continue

        try:
            img = Image.open(item["path"]).convert("RGB")
        except Exception:
            continue
        w, h = img.size
        if min(w, h) < 128:
            rejected["small"] += 1
            continue
        aspect = w / h
        if aspect < 0.58 or aspect > 1.72:
            rejected["aspect"] += 1
            continue

        sq = center_crop_square(img)
        scores = pixel_art_score(sq)
        if not scores["is_pixel_like"]:
            rejected["photo_noise"] += 1
            continue

        hval = dhash(sq)
        if any(hamming(hval, prev) <= 6 for prev in seen_hashes):
            rejected["dup"] += 1
            continue
        seen_hashes.append(hval)

        img_64 = sq.resize((64, 64), Image.Resampling.BOX)
        out_name = f"pix_{len(kept):04d}.png"
        img_64.save(CLEAN_DIR / out_name)
        kept.append({
            "file": out_name,
            "caption": clean_caption(item.get("alt", "")),
            "source": item.get("source", ""),
        })

    meta_path = OUT_DIR / "data" / "metadata_v2.json"
    meta_path.write_text(json.dumps(kept, indent=2))

    zip_path = OUT_DIR / "pixelflow_dataset.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(meta_path, "metadata.json")
        for m in kept:
            fname = m["file"]
            zf.write(CLEAN_DIR / fname, f"images/{fname}")

    print(f"FINAL CURATED DATASET: {len(kept)} crisp 64x64 pixel-art images!")
    print(f"Rejected breakdown: {rejected}")
    print(f"Saved zip: {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)")

    # Visual contact sheet (8x8)
    sample_count = min(64, len(kept))
    if sample_count > 0:
        cols, tile, pad = 8, 128, 6
        rows = (sample_count + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (tile + pad) + pad, rows * (tile + pad) + pad), (22, 22, 26))
        step = max(1, len(kept) // sample_count)
        for i, rec in enumerate(kept[::step][:sample_count]):
            r, c = divmod(i, cols)
            im = Image.open(CLEAN_DIR / rec["file"]).resize((tile, tile), Image.Resampling.NEAREST)
            sheet.paste(im, (pad + c * (tile + pad), pad + r * (tile + pad)))
        sheet.save(OUT_DIR / "dataset_preview_v2.png")
        print("Saved contact sheet: dataset_preview_v2.png")


if __name__ == "__main__":
    main()
