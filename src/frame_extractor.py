"""
Cut a walk-around video into candidate frames for keyframe selection.

Keeps about `fps` frames per second (default 3, i.e. 90-180 candidates for a 30-60 s
video), evenly spaced in time, and saves them as frame_00000.jpg, frame_00001.jpg, ...
so that sorting by name gives time order. Plain OpenCV, no ML.

    python src/frame_extractor.py video.mp4 data/myobject/candidates --fps 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def extract_frames(video, out_dir, fps: float = 3.0, max_side: int | None = None,
                   ext: str = "jpg", quality: int = 95) -> list[Path]:
    """Save about `fps` frames per second of `video` into `out_dir`; return their paths.

    max_side: if set, shrink frames so their longer side is at most this many pixels.
    Old frames in out_dir with the same naming are removed first, so reruns stay clean.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0      # some containers report 0
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))     # an estimate; we read until EOF

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"frame_*.{ext}"):
        old.unlink()

    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in ("jpg", "jpeg") else []
    step = src_fps / fps                     # source frames between two kept frames
    next_keep = 0.0
    paths: list[Path] = []
    i = 0
    while cap.grab():                         # grab() is cheap; decode only kept frames
        if i >= next_keep - 1e-6:
            ok, frame = cap.retrieve()
            if ok:
                if max_side and max(frame.shape[:2]) > max_side:
                    s = max_side / max(frame.shape[:2])
                    frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                p = out_dir / f"frame_{len(paths):05d}.{ext}"
                cv2.imwrite(str(p), frame, params)
                paths.append(p)
            next_keep += step
        i += 1
    cap.release()
    if not paths:
        raise RuntimeError(f"no frames could be read from {video} (reported {n_src})")
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("video")
    ap.add_argument("out_dir")
    ap.add_argument("--fps", type=float, default=3.0, help="frames kept per second (2-4)")
    ap.add_argument("--max-side", type=int, default=None, help="shrink longer side to this")
    ap.add_argument("--ext", default="jpg", choices=["jpg", "png"])
    args = ap.parse_args()
    paths = extract_frames(args.video, args.out_dir, args.fps, args.max_side, args.ext)
    print(f"saved {len(paths)} frames to {args.out_dir}")


if __name__ == "__main__":
    main()
