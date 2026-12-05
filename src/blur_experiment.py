"""
Synthetic blur test (experiment E1): which quality score finds blur best?

Takes sharp frames, motion-blurs a known 30% of them with OpenCV, then asks every
quality score to find the blurred ones. Because we did the blurring, the labels are
exact: no hand labeling.

Blur comes in short bursts of 1-3 consecutive frames with one direction per burst, like
a camera jerk; kernel length is random within the chosen --level (real: about 3-5 px at 1600 px,
like the phone shake in our test video; strong: 19-56 px, obvious blur).
Every 8th frame (i % 8 == 0) is never blurred: those are the
frames reconstruct() holds out for testing, so frames/ can be reconstructed directly
and the test views stay clean.

    python src/blur_experiment.py results/preview/banana_test_vid_22_sec/candidates
    python src/blur_experiment.py data/synthetic/images --k 6 12 24
    python src/blur_experiment.py my_video.mov --metrics laplacian musiq

Writes to --out (default results/blur_test/<name>_<level>):
    frames/         the frames with 30% blurred (same file names)
    labels.csv      per frame: blurred or not, kernel length (px), direction
    scores.csv      per frame: every metric's score (higher = clearer)
    summary.csv     per metric: AUC, blur caught in bottom 30%, blurred picks per method/K
    scores.png      score over time per metric, blurred frames marked
    picks.png       blurred frames among the K kept, per metric, method and K
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import keyframe_selector as ks                    # noqa: E402

HOLDOUT_EVERY = 8
# Kernel length range as a fraction of the image's longer side. "real" is calibrated on
# our 5 s banana video: its shaky frames kept 24-43% of a sharp frame's Laplacian
# variance, which a 3-5 px kernel at 1600 px reproduces. "strong" is 19-56 px.
LEVELS = {"real": (0.0018, 0.0032), "strong": (0.012, 0.035)}
SHARP_C, BLUR_C, INK, INK2, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"


# --------------------------------------------------------------------------- blurring

def motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Straight-line motion-blur kernel of `length` px at `angle_deg`, sums to 1."""
    length = max(2, int(length))
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle_deg, 1.0)
    k = cv2.warpAffine(k, rot, (length, length), flags=cv2.INTER_LINEAR)
    return k / k.sum()


def choose_blurred(n: int, frac: float, rng) -> list[list[int]]:
    """Bursts of 1-3 consecutive frames, never touching held-out frames, ~frac of n."""
    eligible = [i for i in range(n) if i % HOLDOUT_EVERY != 0]
    target = round(frac * n)
    taken: set[int] = set()
    bursts = []
    for _ in range(10000):
        if len(taken) >= target:
            break
        start = int(rng.choice(eligible))
        run = [i for i in range(start, start + int(rng.integers(1, 4)))
               if i < n and i % HOLDOUT_EVERY != 0 and i not in taken]
        run = run[:target - len(taken)]
        # keep bursts separate so each one is its own camera jerk
        if run and all(i - 1 not in taken and i + 1 not in taken for i in (run[0], run[-1])):
            bursts.append(run)
            taken.update(run)
    return bursts


def make_blurred_set(paths, out_dir: Path, frac, min_blur, max_blur, seed):
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.iterdir():
        old.unlink()
    labels = [{"index": i, "file": p.name, "blurred": 0, "kernel_px": 0, "angle_deg": ""}
              for i, p in enumerate(paths)]
    for run in choose_blurred(len(paths), frac, rng):
        angle = float(rng.uniform(0, 180))            # one jerk = one direction
        for i in run:
            labels[i].update(blurred=1, angle_deg=f"{angle:.0f}")
    for i, p in enumerate(paths):
        dst = out_dir / p.name
        if labels[i]["blurred"]:
            img = cv2.imread(str(p))
            length = round(rng.uniform(min_blur, max_blur) * max(img.shape[:2]))
            labels[i]["kernel_px"] = length
            k = motion_kernel(length, float(labels[i]["angle_deg"]))
            cv2.imwrite(str(dst), cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            shutil.copy2(p, dst)
    return labels


# --------------------------------------------------------------------------- measures

def auc(scores, blurred) -> float:
    """Chance that a random sharp frame outscores a random blurred one (1 = perfect,
    0.5 = coin flip). Ties count half."""
    s, b = np.asarray(scores), np.asarray(blurred, bool)
    diff = s[~b][:, None] - s[b][None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def caught_in_bottom(scores, blurred, frac=0.3) -> float:
    """Share of blurred frames among the lowest-scoring `frac` (what method C drops)."""
    b = np.asarray(blurred, bool)
    worst = np.argsort(scores)[:max(1, round(frac * len(scores)))]
    return float(b[worst].sum() / max(1, b.sum()))


# --------------------------------------------------------------------------- plots

def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_traces(all_scores, blurred, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    b = np.asarray(blurred, bool)
    x = np.arange(len(b))
    fig, axes = plt.subplots(len(all_scores), 1, figsize=(10, 1.7 * len(all_scores) + 0.6),
                             sharex=True, squeeze=False)
    for ax, (m, s) in zip(axes[:, 0], all_scores.items()):
        _style(ax)
        ax.plot(x, s, color=GRID, lw=2, zorder=1)
        ax.scatter(x[~b], s[~b], s=22, color=SHARP_C, marker="o", zorder=3,
                   edgecolor="white", linewidth=1, label="sharp")
        ax.scatter(x[b], s[b], s=34, color=BLUR_C, marker="X", zorder=3,
                   edgecolor="white", linewidth=0.8, label="blurred (ours)")
        ax.set_ylabel(m, color=INK, fontsize=9)
        ax.text(1.0, 1.0, f"AUC {auc(s, b):.2f}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=8, color=INK2)
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
                      fontsize=8, labelcolor=INK)
    axes[-1, 0].set_xlabel("frame (time order)", color=INK2, fontsize=9)
    fig.suptitle("Quality score per frame (higher = clearer)", x=0.01, ha="left",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_picks(rows, metrics, methods, ks_, blur_frac, out):
    """Grid: one row per metric, one column per method and K; each cell is how many of
    the K kept frames are blurred. Shade runs from white (none) to dark blue (as bad as
    picking at random)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    cols = [(mt, k) for mt in methods for k in ks_]
    get = {(r["metric"], r["method"], r["k"]): r["blurred_picked"] for r in rows}
    share = np.array([[get[(m, mt, k)] / k for mt, k in cols] for m in metrics])
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(cols), 0.9 + 0.42 * len(metrics)))
    ax.imshow(share, cmap=cmap, vmin=0, vmax=blur_frac, aspect="auto")
    for i, m in enumerate(metrics):
        for j, (mt, k) in enumerate(cols):
            n = get[(m, mt, k)]
            dark = share[i, j] > 0.55 * blur_frac
            ax.text(j, i, f"{n}/{k}", ha="center", va="center", fontsize=8,
                    color="white" if dark else (INK if n else INK2))
    ax.set_xticks(range(len(cols)), [f"{mt}\nK={k}" for mt, k in cols], fontsize=8,
                  color=INK)
    ax.set_yticks(range(len(metrics)), metrics, fontsize=9, color=INK)
    ax.tick_params(which="both", length=0)
    ax.set_xticks(np.arange(len(cols) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(metrics) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=2)
    for j in range(len(ks_), len(cols), len(ks_)):        # gap between methods
        ax.axvline(j - 0.5, color="white", lw=6)
    ax.spines[:].set_visible(False)
    ax.set_title(f"Blurred frames among the K kept (random pick: ~{blur_frac:.0%} of K)",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="folder of sharp frames in time order, or a video")
    ap.add_argument("--out", help="output folder (default results/blur_test/<name>)")
    ap.add_argument("--metrics", nargs="+", default=list(ks.METRICS), choices=ks.METRICS)
    ap.add_argument("--methods", default="ABC", help="selection methods to test")
    ap.add_argument("--k", type=int, nargs="+", default=[6, 12, 24])
    ap.add_argument("--blur-frac", type=float, default=0.3)
    ap.add_argument("--level", default="real", choices=list(LEVELS),
                    help="blur strength: real = like phone shake, strong = obvious blur")
    ap.add_argument("--min-blur", type=float, help="override: shortest kernel, fraction "
                    "of the longer image side")
    ap.add_argument("--max-blur", type=float, help="override: longest kernel")
    ap.add_argument("--fps", type=float, default=3.0, help="only for a video source")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    lo, hi = LEVELS[args.level]
    args.min_blur = args.min_blur if args.min_blur is not None else lo
    args.max_blur = args.max_blur if args.max_blur is not None else hi

    src = Path(args.source)
    name = src.parent.name if src.name in ("candidates", "images", "frames") else src.stem
    out = Path(args.out) if args.out else ROOT / "results" / "blur_test" / f"{name}_{args.level}"
    out.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        sharp = ks.list_images(src)
    else:
        from frame_extractor import extract_frames
        sharp = extract_frames(src, out / "sharp", args.fps, max_side=1600)
    if len(sharp) < 2 * HOLDOUT_EVERY:
        raise SystemExit(f"need at least {2 * HOLDOUT_EVERY} frames, got {len(sharp)}")

    labels = make_blurred_set(sharp, out / "frames", args.blur_frac, args.min_blur,
                              args.max_blur, args.seed)
    paths = [out / "frames" / p.name for p in sharp]
    blurred = np.array([r["blurred"] for r in labels], bool)
    kpx = [r["kernel_px"] for r in labels if r["blurred"]]
    print(f"{len(paths)} frames, blurred {blurred.sum()} "
          f"(kernel {min(kpx)}-{max(kpx)} px), held-out frames kept sharp")
    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(labels[0]))
        w.writeheader()
        w.writerows(labels)

    all_scores = {}
    for m in args.metrics:
        t0 = time.time()
        all_scores[m] = ks.score_frames(paths, m)
        print(f"  scored {m:9s} ({time.time() - t0:5.1f}s)")

    feats = None
    if "C" in args.methods.upper():
        from feature_extractor import extract_features
        feats = extract_features([str(p) for p in paths])

    rows = []
    ks_ = sorted({min(k, len(paths)) for k in args.k})
    for m, s in all_scores.items():
        base = {"metric": m, "auc": auc(s, blurred),
                "caught_bottom30": caught_in_bottom(s, blurred)}
        for method in args.methods.upper():
            for k in ks_:
                idx = (ks.select_sharp_and_different(s, feats, k) if method == "C"
                       else ks.METHODS[method](s, k))
                rows.append({**base, "method": method, "k": k,
                             "blurred_picked": int(blurred[idx].sum())})

    with open(out / "scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "file", "blurred"] + list(all_scores))
        for i, p in enumerate(paths):
            w.writerow([i, p.name, int(blurred[i])] + [f"{s[i]:.4f}" for s in all_scores.values()])
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    plot_traces(all_scores, blurred, out / "scores.png")
    plot_picks(rows, list(all_scores), args.methods.upper(), ks_, args.blur_frac,
               out / "picks.png")

    # ---- printed summary
    methods = args.methods.upper()
    head = "".join(f"  {mt}@K={k:<3d}" for mt in methods for k in ks_)
    print(f"\nblurred frames picked (random pick would give ~{args.blur_frac:.0%} of K)")
    print(f"{'metric':10s}  AUC   bottom30%{head}")
    for m in all_scores:
        r = [x for x in rows if x["metric"] == m]
        cells = "".join(f"  {next(x['blurred_picked'] for x in r if x['method'] == mt and x['k'] == k):>2d}/{k:<5d}"
                        for mt in methods for k in ks_)
        print(f"{m:10s}  {r[0]['auc']:.2f}  {r[0]['caught_bottom30']:6.0%}  {cells}")
    print(f"\nAUC: chance a sharp frame outscores a blurred one (1 = perfect, 0.5 = coin flip)")
    print(f"bottom30%: share of blurred frames among the 30% lowest scores")
    print(f"results in {out}")


if __name__ == "__main__":
    main()
