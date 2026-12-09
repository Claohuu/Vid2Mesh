"""
Sparse-view experiment: how does reconstruction quality change with the number (and the
choice) of frames the Gaussians are trained on?

Camera poses come from SfM on ALL frames (computed once). Every run trains on K selected
frames and is scored on the same held-out frames, so runs are directly comparable.

    python src/frame_count_experiment.py --images data/synthetic/images \
        --out results/frames_synthetic --counts 6 12 24 all --selectors uniform random

Selectors: uniform, random, sharpest, and the keyframe selectors named <method>_<metric>,
with method a, b or c and metric laplacian, musiq, clipiqa, niqe or brisque (b_laplacian,
b_musiq, c_musiq, ...). For example:
    --selectors uniform random a_laplacian b_laplacian b_musiq c_musiq

Add your own selector to SELECTORS (e.g. the learned frame selector): it gets the list
of candidate camera indices and K and returns K of them.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera_estimator import Scene, run_sfm                     # noqa: E402
from gaussian_model import TrainConfig                           # noqa: E402
from reconstruction import reconstruct                           # noqa: E402
import keyframe_selector as ks                                   # noqa: E402


def select_uniform(candidates, k, scene):
    idx = np.linspace(0, len(candidates) - 1, k).round().astype(int)
    return [candidates[i] for i in idx]


def select_random(candidates, k, scene, seed=0):
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(candidates, k, replace=False).tolist())


def select_sharpest(candidates, k, scene):
    """Baseline from the design doc: highest variance-of-Laplacian frames."""
    import cv2
    scores = []
    for i in candidates:
        g = cv2.imread(scene.cameras[i].image_path, cv2.IMREAD_GRAYSCALE)
        scores.append(cv2.Laplacian(g, cv2.CV_64F).var())
    best = np.argsort(scores)[::-1][:k]
    return sorted(candidates[i] for i in best)


SELECTORS = {"uniform": select_uniform, "random": select_random, "sharpest": select_sharpest}


# ---- our keyframe selectors, registered as <method>_<metric>, e.g. b_laplacian ------
_score_cache: dict = {}      # (metric, image path) -> score; every K reuses the same scores
_feat_cache: dict = {}       # image path -> DINOv2 feature (method C only)


def _scores(paths, metric):
    """Scores for `paths`, computing only the ones not seen before (MUSIQ etc. are slow)."""
    todo = [p for p in paths if (metric, p) not in _score_cache]
    if todo:
        for p, v in zip(todo, ks.score_frames(todo, metric)):
            _score_cache[(metric, p)] = float(v)
    return np.array([_score_cache[(metric, p)] for p in paths])


def _features(paths):
    """DINOv2 fingerprints for `paths`, computing only the ones not seen before."""
    from feature_extractor import extract_features
    todo = [p for p in paths if p not in _feat_cache]
    if todo:
        for p, f in zip(todo, extract_features(todo)):
            _feat_cache[p] = f
    return np.stack([_feat_cache[p] for p in paths])


def make_keyframe_selector(method, metric):
    """Build a selector (candidates, k, scene) -> K camera indices from keyframe_selector.

    method: "A", "B" or "C". metric: one of keyframe_selector.METRICS.
    """
    def select(candidates, k, scene):
        candidates = sorted(candidates)
        paths = [scene.cameras[i].image_path for i in candidates]
        scores = _scores(paths, metric)
        if method == "C":
            local = ks.select_sharp_and_different(scores, _features(paths), k)
        else:
            local = ks.METHODS[method](scores, k)
        # `local` are positions within `candidates`; map back to real camera indices
        return sorted(candidates[j] for j in local)
    return select


for _method in "ABC":
    for _metric in ks.METRICS:
        SELECTORS[f"{_method.lower()}_{_metric}"] = make_keyframe_selector(_method, _metric)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--counts", nargs="+", default=["6", "12", "24", "all"])
    ap.add_argument("--selectors", nargs="+", default=["uniform", "random"])
    ap.add_argument("--preset", default="fast")
    ap.add_argument("--mesh", action="store_true", help="also extract a mesh for each run")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "sfm" / "scene.json"
    if cache.exists():
        scene = Scene.load(cache)
    else:
        scene = run_sfm(a.images, out / "sfm")
        scene.save(cache)

    n = len(scene.cameras)
    test_idx = list(range(0, n, 8))                       # fixed held-out frames
    candidates = [i for i in range(n) if i not in set(test_idx)]
    rows = []
    for sel in a.selectors:
        for c in a.counts:
            k = len(candidates) if c == "all" else min(int(c), len(candidates))
            if c == "all" and sel != a.selectors[0]:
                continue                                  # "all" is the same for every selector
            train_idx = SELECTORS[sel](candidates, k, scene)
            run_dir = out / f"{sel}_{k}"
            print(f"\n=== {sel}: {k} frames ===", flush=True)
            rep = reconstruct(a.images, run_dir, train_cfg=TrainConfig.preset(a.preset),
                              scene=scene, train_idx=train_idx, test_idx=test_idx,
                              make_mesh=a.mesh, verbose=True)
            g = rep["gaussians"]
            rows.append({"selector": sel if c != "all" else "all", "frames": k,
                         "test_psnr": g["test_psnr"], "test_ssim": g["test_ssim"],
                         "train_psnr": g["train_psnr"], "gaussians": g["num_gaussians"],
                         "train_time_s": g["train_time_s"]})
            with open(out / "results.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
