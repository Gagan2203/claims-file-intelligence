"""Component 8b - Photo / document tamper signals.

Signals, not verdicts: metadata (camera vs editor vs AI generator) and
error level analysis (ELA: re-save the JPEG and look for regions that
recompress differently, a sign of pasted content).
"""
import io

import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS

AI_MARKERS = ["stable diffusion", "sdxl", "midjourney", "dall", "firefly", "steps:", "sampler"]
EDITORS = ["photoshop", "gimp", "lightroom", "snapseed", "picsart"]


def ela_score(img, quality=90, block=32):
    img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    diff = np.abs(np.asarray(img, float) - np.asarray(Image.open(buf), float)).mean(axis=2)
    h, w = diff.shape
    blocks = diff[: h // block * block, : w // block * block].reshape(h // block, block, w // block, block).mean(axis=(1, 3))
    # How far the most unusual block stands out from the typical block
    return round(float((blocks.max() - np.median(blocks)) / (blocks.std() + 1e-6)), 2)


def check(path):
    img = Image.open(path)
    signals = []
    exif = {TAGS.get(k, k): str(v) for k, v in img.getexif().items()}
    text_meta = " ".join(str(v) for v in img.info.values() if isinstance(v, str)).lower()

    if any(m in text_meta for m in AI_MARKERS):
        signals.append("AI image generator parameters embedded in file")
    if any(e in exif.get("Software", "").lower() for e in EDITORS):
        signals.append(f"Edited with {exif['Software']}")
    if not exif.get("Make"):
        signals.append("No camera make/model in metadata")
    score = ela_score(img) if img.format == "JPEG" else None
    if score is not None and score > 6:
        signals.append(f"Error level analysis: one region recompresses unlike the rest (score {score})")

    risk = "high" if any(s.startswith(("AI", "Edited")) for s in signals) else ("medium" if signals else "low")
    return {"file": path.name, "camera": f"{exif.get('Make', '')} {exif.get('Model', '')}".strip() or None,
            "software": exif.get("Software"), "ela_score": score, "signals": signals, "risk": risk}
