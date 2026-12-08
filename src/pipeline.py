"""
Video -> 3D mesh: connects frame selection to reconstruction.

    video --extract_frames--> candidate frames (about 3 per second)
          --select_keyframes--> the K clearest frames that cover every side of the object
          --reconstruct------> SfM + 3D Gaussian Splatting + mesh, on ONLY those K frames

Command line:
    python src/pipeline.py path/to/video.mp4 results/job1 -k 12 --preset fast
    python src/pipeline.py path/to/video.mp4 results/job2 -k 12 --metric musiq --method C

From Python (the website backend):
    from pipeline import video_to_mesh
    result = video_to_mesh("video.mp4", "data/jobs/abc123", k=12, progress=callback)
    result["mesh"]        # path to mesh.glb

Everything for one job lands in its own folder:
    candidates/   all extracted frames
    selected/     the K chosen frames (copied, same file names)
    recon/        reconstruction output (mesh.glb, gaussians.ply, report.json, ...)
    pipeline.json summary of this run
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frame_extractor import extract_frames                 # noqa: E402
from keyframe_selector import select_keyframes, METRICS    # noqa: E402
from gaussian_model import TrainConfig                     # noqa: E402
from mesh_extractor import MeshConfig                      # noqa: E402
from reconstruction import reconstruct                     # noqa: E402

MIN_FRAMES = 3                  # run_sfm refuses fewer than 3 images
MIN_REGISTERED_FRACTION = 0.8   # same threshold reconstruct() warns at


def video_to_mesh(video, out_dir, k: int = 12, method: str = "B", metric: str = "laplacian",
                  fps: float = 3.0, preset: str = "default", max_side: int = 1600,
                  progress=None, verbose: bool = True) -> dict:
    """
    Runs the whole Vid2Mesh pipeline on one video and returns a summary dictionary.

    Returns a dict with: "mesh" (path to mesh.glb), "job_dir", "num_candidates", "k",
    "selected" (file names of the chosen frames), "registered_fraction" (share of the chosen
    frames COLMAP could place), "warning" (None, or a message the website should show),
    "timings" (seconds per phase) and "report" (the full reconstruct() report).

    Inputs:
        - video: path to the input video file.
        - out_dir: folder for this job. Use a NEW folder per job: old candidates/, selected/
                   and recon/ inside it are deleted, so nothing from an earlier run is reused.
        - k: how many frames to keep for reconstruction (capped at the number of candidates).
        - method: "A" (sharpest only), "B" (best per time chunk) or "C" (sharp and different).
        - metric: "laplacian", "musiq", "clipiqa", "niqe" or "brisque".
        - fps: candidate frames extracted per second of video.
        - preset: reconstruction quality: "fast", "default" or "quality".
        - max_side: shrink frames so their longer side is at most this many pixels.
        - progress: optional callback progress(stage, fraction) for a web UI. Stages are
                    "frames", "select", then reconstruct()'s "sfm", "gaussians" and "mesh".
        - verbose: if True print progress messages.

    Raises ValueError if too few frames are available for reconstruction.
    """
    say = (lambda m: print(m, flush=True)) if verbose else (lambda m: None)
    prog = progress or (lambda stage, fraction: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    timings = {}

    # ---- 1. cut the video into candidate frames ------------------------------------------
    t = time.time()
    prog("frames", 0.0)
    candidates = extract_frames(video, out / "candidates", fps, max_side)
    timings["frames_s"] = round(time.time() - t, 1)
    say(f"[pipeline] {len(candidates)} candidate frames")
    prog("frames", 1.0)

    # ---- 2. pick the K best frames --------------------------------------------------------
    t = time.time()
    prog("select", 0.0)
    if len(candidates) < MIN_FRAMES:
        raise ValueError(f"only {len(candidates)} frames could be extracted; reconstruction "
                         f"needs at least {MIN_FRAMES}. Try a longer video or a higher fps.")
    if k < MIN_FRAMES:
        raise ValueError(f"k must be at least {MIN_FRAMES}, got {k}")
    k = min(k, len(candidates))        # cannot keep more frames than were extracted
    idx = select_keyframes(candidates, k, method, metric)
    timings["select_s"] = round(time.time() - t, 1)
    say(f"[pipeline] kept {len(idx)} frames with method {method.upper()} / {metric}: {idx}")

    # Copy them into their own folder with the SAME names: run_sfm sorts by file name, and
    # the names are zero-padded, so time order survives.
    selected = out / "selected"
    shutil.rmtree(selected, ignore_errors=True)
    selected.mkdir(parents=True)
    for i in idx:
        shutil.copy2(candidates[i], selected / candidates[i].name)
    prog("select", 1.0)

    # ---- 3. reconstruct from only those frames --------------------------------------------
    # reconstruct() reuses recon/sfm/scene.json if it exists, which would silently use the
    # cameras of an earlier selection. Always start from a clean folder.
    recon = out / "recon"
    shutil.rmtree(recon, ignore_errors=True)

    train_cfg = TrainConfig.preset(preset)
    train_cfg.test_every = 0        # train on every chosen frame; by default every 8th view
                                    # is held out once there are 16 or more
    mesh_cfg = MeshConfig()
    if preset == "fast":
        mesh_cfg.resolution = 192   # same as the reconstruction.py command line
    t = time.time()
    report = reconstruct(selected, recon, train_cfg=train_cfg, mesh_cfg=mesh_cfg,
                         progress=progress, verbose=verbose)
    timings["reconstruct_s"] = round(time.time() - t, 1)

    # ---- 4. summary -----------------------------------------------------------------------
    registered = report.get("sfm", {}).get("registered_fraction", 1.0)
    warning = None
    if registered < MIN_REGISTERED_FRACTION:
        warning = (f"Only {registered:.0%} of the chosen frames could be placed in 3D, so the "
                   f"model may be incomplete. Try a video that circles the object slowly, "
                   f"or a larger K.")
    result = {"mesh": str(recon / "mesh.glb"), "job_dir": str(out),
              "num_candidates": len(candidates), "k": len(idx),
              "selected": [candidates[i].name for i in idx],
              "registered_fraction": registered, "warning": warning,
              "timings": timings, "report": report}
    (out / "pipeline.json").write_text(json.dumps(
        {key: v for key, v in result.items() if key != "report"}, indent=1))
    return result


def main():
    """
    Command-line entry point: run video_to_mesh() on one video.

    Reads the video path, the job folder and the options from the terminal and prints
    where the mesh was written, plus a warning if COLMAP placed few of the chosen frames.
    """
    ap = argparse.ArgumentParser(description="Video -> frame selection -> 3D mesh")
    ap.add_argument("video", help="input video file")
    ap.add_argument("out_dir", help="folder for this job (use a new one each time)")
    ap.add_argument("-k", type=int, default=12, help="frames to reconstruct from")
    ap.add_argument("--method", default="B", choices=["A", "B", "C"])
    ap.add_argument("--metric", default="laplacian", choices=METRICS)
    ap.add_argument("--fps", type=float, default=3.0, help="candidate frames per second")
    ap.add_argument("--preset", default="default", choices=["fast", "default", "quality"])
    a = ap.parse_args()
    r = video_to_mesh(a.video, a.out_dir, a.k, a.method, a.metric, a.fps, a.preset)
    print(f"\nmesh: {r['mesh']}")
    print(f"timings (s): {r['timings']}")
    if r["warning"]:
        print(f"WARNING: {r['warning']}")


if __name__ == "__main__":
    main()