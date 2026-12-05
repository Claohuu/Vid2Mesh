"""
View fingerprints for keyframe selection method C: one DINOv2 ViT-S/14 feature per frame.

The pretrained model is used as-is (no training). Each frame becomes 384 numbers (the
CLS token); frames that show the object from similar views get similar vectors, so
keyframe_selector.select_sharp_and_different can spread its picks across views.

    python src/feature_extractor.py data/myobject/candidates feats.npy
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

_models: dict = {}          # (name, device) -> model, so it loads only once

MEAN = (0.485, 0.456, 0.406)    # ImageNet normalization, as DINOv2 was trained
STD = (0.229, 0.224, 0.225)


def load_dinov2(name: str = "dinov2_vits14", device: str | None = None):
    import torch
    if device is None:
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")
    key = (name, device)
    if key not in _models:
        model = torch.hub.load("facebookresearch/dinov2", name)
        _models[key] = model.eval().to(device)
    return _models[key], device


def _preprocess(path, size: int):
    """Resize the short side to `size`, center-crop to size x size, normalize."""
    import torch
    from PIL import Image
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


def extract_features(paths, name: str = "dinov2_vits14", device: str | None = None,
                     size: int = 224, batch_size: int = 16) -> np.ndarray:
    """(N, D) float32 array of DINOv2 CLS features, one row per image in `paths`.
    `size` must be a multiple of the patch size 14 (224 = 16 x 14)."""
    import torch
    if size % 14:
        raise ValueError("size must be a multiple of 14")
    model, device = load_dinov2(name, device)
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            x = torch.stack([_preprocess(p, size) for p in paths[i:i + batch_size]])
            out.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from keyframe_selector import list_images

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images", help="folder of frames, sorted by name = time order")
    ap.add_argument("out", help="output .npy, shape (N, 384)")
    ap.add_argument("--model", default="dinov2_vits14")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    paths = list_images(args.images)
    feats = extract_features(paths, args.model, args.device)
    np.save(args.out, feats)
    print(f"saved {feats.shape} features to {args.out}")


if __name__ == "__main__":
    main()
