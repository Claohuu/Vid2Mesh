# Testing frame selection

Commands for checking and evaluating the frame-selection half of Vid2Mesh (video →
the K clearest frames that show every side of the object). Run everything from the repo
root with the virtual environment active:

```
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # includes pyiqa, trimesh, pycolmap
```

The first run downloads model weights (MUSIQ, CLIP-IQA and DINOv2, a few hundred MB) into
`~/.cache/torch/hub`, so it needs internet. After that everything works offline.

## 1. Correctness checks (seconds)

```
python tests/test_keyframe_selector.py            # selectors, frame extraction, blur test parts
python tests/test_keyframe_selector.py --models   # also checks that MUSIQ ranks blur correctly
python tests/test_renderer.py                     # Gaussian rasterizer vs brute-force reference
```

Each prints `ok` per check; any failure stops with an `AssertionError`.

## 2. Look at what gets picked from your own video (about a minute)

```
python src/preview_selection.py path/to/video.mov -k 12
open results/preview/video                         # macOS; or open the folder by hand
```

It cuts the video into about 3 frames per second, scores every frame, and runs all three
selection methods with the same K:

| Method | How it picks |
|---|---|
| A | the K highest-scoring frames (baseline; they tend to bunch together) |
| B | the best frame from each of K equal chunks of time |
| C | drops the worst 30%, then picks frames that look as different as possible (DINOv2) |

What to look at in `results/preview/<video>/`:

- `scores.png`: quality score over time; each method's picks in its own row. A's picks
  bunching up while B and C spread out is the expected result.
- `sheet_A.jpg`, `sheet_B.jpg`, `sheet_C.jpg`: the picked frames. Check for blurry frames
  and for sides of the object that are missing.
- `scores.csv`: score per frame and which methods picked it.

Useful options: `--metric laplacian` (or `musiq`, `clipiqa`, `niqe`, `brisque`),
`--fps 2`, `--methods AB`, `--out <folder>`. A folder of frames works in place of a video.

Recording tips: walk slowly around the object for 30–60 s, keep it centered and filling
a good part of the frame. On an iPhone, a trimmed clip is only exported if you choose
"Save Video as New Clip". Check that the first line of output (number of candidate
frames, about 3 per second) matches the clip length.

## 3. Blur experiment, E1: which quality score finds blur best? (about a minute)

Blurs a known 30% of the frames, so we know exactly which frames are bad, then measures
how well each quality score finds them and how many blurred frames each method keeps.

```
# synthetic scene with known ground truth (render it once, about 20 s)
python src/synthetic_scene.py make --out data/synthetic
python src/blur_experiment.py data/synthetic/images --level real
python src/blur_experiment.py data/synthetic/images --level strong

# frames from a real video (e.g. the candidates the preview step saved)
python src/blur_experiment.py results/preview/<video>/candidates --level real
```

`--level real` (the default) uses short motion blur calibrated on real phone shake;
`--level strong` uses obvious blur. Results go to `results/blur_test/<name>_<level>/`:

- the printed table and `summary.csv`: per score, **AUC** (chance a sharp frame scores
  higher than a blurred one; 1 = perfect, 0.5 = coin flip, below 0.5 = backwards),
  **bottom30%** (share of blurred frames among the 30% lowest scores), and the number of
  blurred frames each method keeps at K = 6, 12, 24 (picking at random keeps ~30%).
- `scores.png`: every score over time with the blurred frames marked.
- `picks.png`: blurred frames kept, for every score, method and K.
- `frames/`: the blurred frame set. Every 8th frame (the frames `reconstruct()` holds out
  for testing) is never blurred, so this folder can be reconstructed directly.

Options: `--k 6 12 24`, `--metrics laplacian musiq`, `--methods AB`, `--seed 1`
(a different random blur pattern), `--blur-frac 0.3`.

## 4. Reconstruction check on the synthetic scene

```
python src/reconstruction.py --images data/synthetic/images --out results/synthetic --preset fast
python src/synthetic_scene.py eval --data data/synthetic --result results/synthetic
```

`eval` reports camera pose error, Chamfer distance and F-score against the true mesh.

## Results so far (December 5)

| Test | Laplacian | MUSIQ | CLIP-IQA | NIQE | BRISQUE |
|---|---|---|---|---|---|
| Synthetic scene, real-level blur (AUC) | **1.00** | 0.60 | 0.99 | 0.28 | 0.45 |
| Synthetic scene, strong blur (AUC) | **1.00** | 1.00 | 1.00 | 0.97 | 0.91 |
| Banana video, real-level blur (AUC) | **1.00** | 1.00 | 0.95 | 0.95 | 0.99 |
| Banana 5 s video, real shake (5 blurry frames, judged by eye) | all 5 in bottom 5 | missed 2 | – | – | – |

At K = 24, method B keeps 2–3 blurred frames whatever the score, because some of its
time chunks fall entirely inside a blur burst; method C with the Laplacian keeps none.
