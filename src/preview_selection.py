"""
Try frame selection on a real video and look at the result. No reconstruction.

Cuts the video into candidate frames, scores them, runs methods A, B and C with the same
K, and writes into the output folder (default results/preview/<video name>):

    scores.png      quality score over time; each method's picks marked in its own row
    sheet_A.jpg     the frames each method picked, in time order, with time and score
    sheet_B.jpg
    sheet_C.jpg
    scores.csv      one row per candidate: index, time, score, picked by A/B/C
    candidates/     all candidate frames

    python src/preview_selection.py my_video.mov -k 12
    python src/preview_selection.py my_video.mov -k 12 --fps 2 --metric clipiqa
    python src/preview_selection.py data/banana/<seq>/images -k 12   # frame folder
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import keyframe_selector as ks                    # noqa: E402
from feature_extractor import extract_features    # noqa: E402
from frame_extractor import extract_frames        # noqa: E402

COLORS = {"A": "#d1495b", "B": "#5b4bc4", "C": "#2a9d8f"}
NAMES = {"A": "A  sharpest only", "B": "B  sharpest per time chunk",
         "C": "C  sharp and different"}


def contact_sheet(paths, picks, scores, times, out, cols=6, tile_w=320):
    tiles = []
    for i in picks:
        img = cv2.imread(str(paths[i]))
        img = cv2.resize(img, (tile_w, round(img.shape[0] * tile_w / img.shape[1])))
        label = f"#{i}  t={times[i]:.1f}s  {scores[i]:.1f}"
        cv2.rectangle(img, (0, 0), (tile_w, 24), (0, 0, 0), -1)
        cv2.putText(img, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
        tiles.append(img)
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def score_plot(scores, times, picks, metric, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.3]})
    ax.plot(times, scores, color="#888", lw=1.2)
    ax.set_ylabel(f"{metric}\n(higher = clearer)")
    ax.spines[["top", "right"]].set_visible(False)
    for row, (m, idx) in enumerate(picks.items()):
        ax.scatter([times[i] for i in idx], [scores[i] for i in idx], s=18,
                   color=COLORS[m], zorder=3)
        ax2.scatter([times[i] for i in idx], [row] * len(idx), color=COLORS[m], s=30)
    ax2.set_yticks(range(len(picks)), [NAMES[m] for m in picks])
    ax2.set_ylim(len(picks) - 0.5, -0.5)
    ax2.set_xlabel("time in video (s)")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("video", help="video file, or a folder of frames in time order")
    ap.add_argument("-k", type=int, default=12, help="frames to keep")
    ap.add_argument("--fps", type=float, default=3.0, help="candidate frames per second")
    ap.add_argument("--metric", default="musiq", choices=ks.METRICS)
    ap.add_argument("--methods", default="ABC", help="which methods to run, e.g. AB")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--out", help="output folder (default results/preview/<name>)")
    args = ap.parse_args()

    src = Path(args.video)
    out = Path(args.out) if args.out else ROOT / "results" / "preview" / src.stem
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if src.is_dir():
        paths = ks.list_images(src)
        fps = args.fps                     # assume the folder holds frames at --fps
    else:
        paths = extract_frames(src, out / "candidates", args.fps, args.max_side)
        fps = args.fps
    times = [i / fps for i in range(len(paths))]
    print(f"{len(paths)} candidate frames  ({time.time() - t0:.1f}s)")

    t0 = time.time()
    scores = ks.score_frames(paths, args.metric)
    print(f"scored with {args.metric}  ({time.time() - t0:.1f}s)")

    k = min(args.k, len(paths))
    picks = {}
    for m in args.methods.upper():
        if m == "C":
            t0 = time.time()
            feats = extract_features([str(p) for p in paths])
            print(f"DINOv2 features  ({time.time() - t0:.1f}s)")
            picks[m] = ks.select_sharp_and_different(scores, feats, k)
        else:
            picks[m] = ks.METHODS[m](scores, k)

    rank = np.argsort(np.argsort(-scores))          # 0 = sharpest candidate
    print(f"\nK = {k} of {len(paths)}; score median {np.median(scores):.1f}")
    for m, idx in picks.items():
        gaps = np.diff([times[i] for i in idx])
        print(f"{NAMES[m]:28s} mean score {scores[idx].mean():6.1f}   "
              f"in worst 30%: {int((rank[idx] >= 0.7 * len(paths)).sum()):2d}   "
              f"largest time gap {gaps.max() if len(gaps) else 0:5.1f}s")
        contact_sheet(paths, idx, scores, times, out / f"sheet_{m}.jpg")

    score_plot(scores, times, picks, args.metric, out / "scores.png")
    with open(out / "scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "file", "time_s", args.metric] + [f"picked_{m}" for m in picks])
        for i, p in enumerate(paths):
            w.writerow([i, p.name, f"{times[i]:.2f}", f"{scores[i]:.4f}"]
                       + [int(i in picks[m]) for m in picks])
    print(f"\nresults in {out}\n  open {out}")


if __name__ == "__main__":
    main()
