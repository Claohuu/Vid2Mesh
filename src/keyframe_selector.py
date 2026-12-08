"""
Keyframe selection: pick K clear frames that together cover every side of the object.

Nothing is trained here. Each candidate frame is scored with a pretrained no-reference
image-quality model from pyiqa (MUSIQ by default; CLIP-IQA, NIQE, BRISQUE as alternatives)
or with the classic variance-of-Laplacian baseline, and then one of three methods picks K:

    A. select_sharpest             the K highest-scoring frames (baseline; they bunch up)
    B. select_time_chunks          the best frame from each of K equal chunks of time
    C. select_sharp_and_different  drop the worst 30%, then farthest-point sampling on
                                   DINOv2 features (features come from feature_extractor.py)

All selectors take scores where higher = clearer and return sorted indices into the
candidate list.

    python src/keyframe_selector.py data/synthetic/images -k 12 --metric musiq --method B
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

METRICS = ("musiq", "clipiqa", "niqe", "brisque", "laplacian")
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
_NEEDS_FLOAT64 = {"niqe"}   # pyiqa computes these in float64, which MPS cannot do

_models: dict = {}          # (metric, device) -> pyiqa model, so it loads only once


def default_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def laplacian_variance(path) -> float:
    """Classic sharpness baseline (not ML): variance of the Laplacian of the gray image."""
    import cv2
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def score_frames(paths, metric: str = "musiq", device: str | None = None) -> np.ndarray:
    """One score per frame, oriented so that higher = clearer for every metric."""
    paths = [str(p) for p in paths]
    if metric == "laplacian":
        return np.array([laplacian_variance(p) for p in paths])
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}, choose from {METRICS}")

    import pyiqa
    import torch
    device = device or default_device()
    if device == "mps" and metric in _NEEDS_FLOAT64:
        device = "cpu"                     # MPS has no float64
    key = (metric, device)
    if key not in _models:
        _models[key] = pyiqa.create_metric(metric, device=device)
    iqa = _models[key]
    with torch.no_grad():
        s = np.array([float(iqa(p).item()) for p in paths])
    return -s if iqa.lower_better else s


# --------------------------------------------------------------------------- selectors

def select_sharpest(scores, k: int) -> list[int]:
    """Method A: the K highest-scoring frames in the whole video."""
    scores = np.asarray(scores)
    k = min(k, len(scores))
    return sorted(np.argsort(scores)[::-1][:k].tolist())


def select_time_chunks(scores, k: int) -> list[int]:
    """Method B: split the video into K equal chunks of time, take the best of each."""
    scores = np.asarray(scores)
    k = min(k, len(scores))
    chunks = np.array_split(np.arange(len(scores)), k)
    return [int(c[np.argmax(scores[c])]) for c in chunks]


def select_sharp_and_different(scores, feats, k: int, drop: float = 0.3) -> list[int]:
    """Method C: drop the lowest-scoring `drop` fraction, start from the sharpest frame,
    then repeatedly add the frame whose feature is farthest (cosine) from all chosen."""
    scores = np.asarray(scores)
    feats = np.asarray(feats, dtype=np.float64)
    if len(feats) != len(scores):
        raise ValueError("scores and feats must have one row per frame")
    ok = np.where(scores >= np.quantile(scores, drop))[0]
    if k >= len(ok):                       # not enough sharp frames to choose from
        return select_sharpest(scores, k)

    f = feats[ok] / np.maximum(np.linalg.norm(feats[ok], axis=1, keepdims=True), 1e-12)
    chosen = [int(np.argmax(scores[ok]))]
    dist = 1.0 - f @ f[chosen[0]]          # cosine distance to the chosen set
    while len(chosen) < k:
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, 1.0 - f @ f[nxt])
    return sorted(ok[chosen].tolist())


METHODS = {"A": select_sharpest, "B": select_time_chunks, "C": select_sharp_and_different}


def select_keyframes(paths, k: int, method: str = "B", metric: str = "musiq",
                     feats=None, device: str | None = None) -> list[int]:
    """Score `paths` (in video order) and return the indices of the K chosen frames."""
    method = method.upper()
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}, choose from {list(METHODS)}")
    scores = score_frames(paths, metric, device)
    if method == "C":
        if feats is None:                  # compute DINOv2 fingerprints on the fly
            from feature_extractor import extract_features
            feats = extract_features([str(p) for p in paths], device=device)
        return select_sharp_and_different(scores, feats, k)
    return METHODS[method](scores, k)


def list_images(folder) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images", help="folder of candidate frames, sorted by name = time order")
    ap.add_argument("-k", type=int, default=12)
    ap.add_argument("--metric", default="musiq", choices=METRICS)
    ap.add_argument("--method", default="B", choices=["A", "B", "C"])
    ap.add_argument("--feats", help=".npy of per-frame features (required for method C)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    paths = list_images(args.images)
    if not paths:
        raise SystemExit(f"no images in {args.images}")
    feats = np.load(args.feats) if args.feats else None
    idx = select_keyframes(paths, args.k, args.method, args.metric, feats, args.device)
    print(f"{len(idx)} of {len(paths)} frames ({args.method}, {args.metric}):")
    for i in idx:
        print(f"  {i:4d}  {paths[i].name}")


if __name__ == "__main__":
    main()
