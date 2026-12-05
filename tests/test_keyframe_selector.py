"""
Checks the frame-selection code: frame extraction, the three selection methods, score
orientation and the synthetic blur used in experiment E1. Fast and offline: no pretrained
model is downloaded (pass --models to also check that MUSIQ ranks blur correctly).

    python tests/test_keyframe_selector.py
    python tests/test_keyframe_selector.py --models
"""

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import keyframe_selector as ks                              # noqa: E402
from blur_experiment import auc, choose_blurred, motion_kernel  # noqa: E402
from frame_extractor import extract_frames                  # noqa: E402


def textured_image(seed=0, h=240, w=320):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(0, 256, (h // 4, w // 4, 3), np.uint8), (w, h),
                     interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_selectors():
    s = np.array([1, 9, 8, 2, 3, 7, 1, 5, 6, 4.0])
    assert ks.select_sharpest(s, 3) == [1, 2, 5]
    assert ks.select_time_chunks(s, 3) == [1, 5, 8]          # best of [0-3], [4-6], [7-9]
    assert ks.select_sharpest(s, 50) == list(range(10))       # K > N keeps everything
    assert ks.select_time_chunks(s, 50) == list(range(10))

    # method C: two clusters of views; it must take from both and skip the bad frames
    feats = np.array([[1, 0]] * 5 + [[0, 1]] * 5, float)
    s = np.array([5, 6, 0, 7, 5, 4, 0, 3, 9, 2.0])
    picked = ks.select_sharp_and_different(s, feats, 2)
    assert 8 in picked, picked                                # starts at the sharpest
    assert {p < 5 for p in picked} == {True, False}, picked   # one from each view
    assert 2 not in ks.select_sharp_and_different(s, feats, 6)  # bottom 30% dropped


def test_score_orientation():
    """Higher must mean clearer for every metric: blur lowers the Laplacian score."""
    with tempfile.TemporaryDirectory() as d:
        img = textured_image()
        cv2.imwrite(f"{d}/a_sharp.png", img)
        cv2.imwrite(f"{d}/b_blur.png", cv2.filter2D(img, -1, motion_kernel(9, 30)))
        s = ks.score_frames(ks.list_images(d), "laplacian")
        assert s[0] > s[1], s


def test_frame_extractor():
    with tempfile.TemporaryDirectory() as d:
        vw = cv2.VideoWriter(f"{d}/v.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
        for i in range(90):                                   # 3 s at 30 fps
            vw.write(textured_image(i))
        vw.release()
        paths = extract_frames(f"{d}/v.mp4", f"{d}/out", fps=3)
        assert len(paths) == 9, len(paths)                    # 3 s x 3 fps
        assert [p.name for p in paths] == sorted(p.name for p in paths)
        paths = extract_frames(f"{d}/v.mp4", f"{d}/out", fps=2, max_side=160)
        assert len(list(Path(f"{d}/out").glob("*.jpg"))) == 6  # old frames cleared
        assert max(cv2.imread(str(paths[0])).shape[:2]) == 160


def test_blur_experiment_parts():
    for length in (2, 3, 4, 9):
        k = motion_kernel(length, 37)
        assert abs(k.sum() - 1) < 1e-5
    bursts = choose_blurred(67, 0.3, np.random.default_rng(0))
    blurred = [i for b in bursts for i in b]
    assert len(blurred) == round(0.3 * 67)
    assert not any(i % 8 == 0 for i in blurred)               # held-out frames stay sharp
    assert all(len(b) <= 3 for b in bursts)
    assert auc([5, 6, 1, 2], [0, 0, 1, 1]) == 1.0
    assert auc([1, 2, 5, 6], [0, 0, 1, 1]) == 0.0


def test_musiq_ranks_blur():
    with tempfile.TemporaryDirectory() as d:
        from skimage import data
        img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
        for i, L in enumerate([1, 9, 25]):
            cv2.imwrite(f"{d}/{i}.png", img if L == 1 else cv2.filter2D(img, -1, motion_kernel(L, 0)))
        s = ks.score_frames(ks.list_images(d), "musiq")
        assert s[0] > s[1] > s[2], s


if __name__ == "__main__":
    tests = [test_selectors, test_score_orientation, test_frame_extractor,
             test_blur_experiment_parts]
    if "--models" in sys.argv:
        tests.append(test_musiq_ranks_blur)
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print("all frame-selection checks passed")
