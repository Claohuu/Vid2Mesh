"""
Video -> 3D mesh: connects frame selection to reconstruction.

    video --extract_frames--> candidate frames (3 per second; more for short videos)
          --run_sfm----------> camera poses for ALL candidates (COLMAP)
          --select_keyframes--> the K clearest frames that cover every side of the object
          --reconstruct------> SAM 2 object masks + 3D Gaussian Splatting on ONLY those K
                               frames + mesh (background carved away with the masks)

Why COLMAP runs on all candidates: neighbouring candidates are a third of a second apart,
so COLMAP can match them. The K chosen frames alone are 15-30 degrees apart, and COLMAP
then places almost none of them (2 of 12 on the synthetic scene), which wrecks the mesh.

Command line:
    python src/pipeline.py path/to/video.mp4 results/job1 --preset fast
    python src/pipeline.py path/to/video.mp4 results/job2 -k 12 --metric musiq --method C
    python src/pipeline.py path/to/video.mp4 results/job3 --mask-box 610 380 1010 900 \
        --mask-frame frame_00000.jpg        (box around the object, e.g. from a website click)

From Python (the website backend):
    from pipeline import video_to_mesh
    result = video_to_mesh("video.mp4", "data/jobs/abc123", progress=callback)
    result["mesh"]        # path to mesh.glb

Everything for one job lands in its own folder:
    candidates/   all extracted frames
    selected/     the K chosen frames (copied, same file names)
    recon/        reconstruction output (mesh.glb, gaussians.ply, masks/, report.json, ...)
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
from camera_estimator import run_sfm                       # noqa: E402
from gaussian_model import TrainConfig                     # noqa: E402
from mesh_extractor import MeshConfig                      # noqa: E402
from reconstruction import reconstruct                     # noqa: E402

MIN_FRAMES = 3                  # run_sfm refuses fewer than 3 images
MIN_REGISTERED_FRACTION = 0.8   # same threshold reconstruct() warns at
HOLDOUT_EVERY = 8               # every 8th unchosen frame scores the result (test PSNR)
DEFAULT_FPS = 3.0               # candidate frames per second of video...
MIN_CANDIDATES = 45             # ...raised for short videos to give at least this many frames
MAX_FPS = 10.0                  # (a 5 s clip at 3 fps gives only 15 frames: few views for
                                # COLMAP and the mesh, and nothing left for the methods to choose)


def auto_fps(video) -> float:
    """Frames per second to extract: DEFAULT_FPS, or more (up to MAX_FPS) when the video is
    too short to give MIN_CANDIDATES frames at that rate."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    src_fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if not (src_fps > 0 and n > 0):           # length unknown: keep the default
        return DEFAULT_FPS
    return float(min(MAX_FPS, max(DEFAULT_FPS, MIN_CANDIDATES / (n / src_fps))))


def video_to_mesh(video, out_dir, k: int = 24, method: str = "B", metric: str = "laplacian",
                  fps: float | None = None, preset: str = "default", max_side: int = 1600,
                  masks: bool = True, mask_prompt: dict | None = None,
                  progress=None, verbose: bool = True) -> dict:
    """
    Runs the whole Vid2Mesh pipeline on one video and returns a summary dictionary.

    Returns a dict with: "mesh" (path to mesh.glb), "job_dir", "num_candidates",
    "num_registered", "k", "selected" (file names of the chosen frames),
    "registered_fraction" (share of the candidate frames COLMAP could place), "warning"
    (None, or a message the website should show), "timings" (seconds per phase) and
    "report" (the full reconstruct() report).

    Inputs:
        - video: path to the input video file.
        - out_dir: folder for this job. Use a NEW folder per job: old candidates/, selected/
                   and recon/ inside it are deleted, so nothing from an earlier run is reused.
        - k: how many frames to train the Gaussians on (capped at the registered frames).
        - method: "A" (sharpest only), "B" (best per time chunk) or "C" (sharp and different).
        - metric: "laplacian", "musiq", "clipiqa", "niqe" or "brisque".
        - fps: candidate frames extracted per second of video. None (default): 3, or more
               (up to 10) so that a short video still gives about 45 frames (auto_fps).
        - preset: reconstruction quality: "fast", "default" or "quality".
        - max_side: shrink frames so their longer side is at most this many pixels.
        - masks: if True, track the object with SAM 2 and carve the background out of the mesh.
        - mask_prompt: optional {"box": [x0, y0, x1, y1]} or {"points": [[x, y], ...]} with
                       "frame": the candidate's file name, e.g. from a click on the website.
                       Without it the box around the object is found automatically.
        - progress: optional callback progress(stage, fraction) for a web UI. Stages are
                    "frames", "sfm", "select", then reconstruct()'s "masks", "gaussians" and
                    "mesh".
        - verbose: if True print progress messages.

    Raises ValueError if too few frames are available or COLMAP places too few of them.
    """
    say = (lambda m: print(m, flush=True)) if verbose else (lambda m: None)
    prog = progress or (lambda stage, fraction: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    timings = {}

    # ---- 1. cut the video into candidate frames ------------------------------------------
    t = time.time()
    prog("frames", 0.0)
    fps = fps or auto_fps(video)
    candidates = extract_frames(video, out / "candidates", fps, max_side)
    timings["frames_s"] = round(time.time() - t, 1)
    say(f"[pipeline] {len(candidates)} candidate frames ({fps:g} per second)")
    prog("frames", 1.0)
    if len(candidates) < MIN_FRAMES:
        raise ValueError(f"only {len(candidates)} frames could be extracted; reconstruction "
                         f"needs at least {MIN_FRAMES}. Try a longer video or a higher fps.")
    if k < MIN_FRAMES:
        raise ValueError(f"k must be at least {MIN_FRAMES}, got {k}")

    # ---- 2. camera poses for ALL candidates ------------------------------------------------
    # A clean folder every time: reconstruct() would otherwise reuse an old recon/sfm.
    recon = out / "recon"
    shutil.rmtree(recon, ignore_errors=True)
    t = time.time()
    prog("sfm", 0.0)
    scene = run_sfm(out / "candidates", recon / "sfm", verbose=verbose)
    scene.save(recon / "sfm" / "scene.json")
    timings["sfm_s"] = round(time.time() - t, 1)
    prog("sfm", 1.0)
    pos = {c.name: i for i, c in enumerate(scene.cameras)}
    registered = [p for p in candidates if p.name in pos]          # time order
    reg_frac = len(registered) / len(candidates)
    say(f"[pipeline] COLMAP placed {len(registered)}/{len(candidates)} frames")
    if len(registered) < MIN_FRAMES:
        raise ValueError(f"COLMAP could place only {len(registered)} of {len(candidates)} "
                         f"frames. Film the object slowly all the way around, with some "
                         f"texture (a newspaper, a patterned cloth) under or behind it.")

    # ---- 3. pick the K best frames among the placed ones ---------------------------------
    t = time.time()
    prog("select", 0.0)
    k = min(k, len(registered))
    idx = select_keyframes(registered, k, method, metric)
    timings["select_s"] = round(time.time() - t, 1)
    say(f"[pipeline] kept {len(idx)} frames with method {method.upper()} / {metric}: {idx}")
    train_idx = [pos[registered[i].name] for i in idx]
    chosen = set(train_idx)
    test_idx = [pos[p.name] for j, p in enumerate(registered)
                if j % HOLDOUT_EVERY == HOLDOUT_EVERY // 2 and pos[p.name] not in chosen]

    selected = out / "selected"           # for inspection only
    shutil.rmtree(selected, ignore_errors=True)
    selected.mkdir(parents=True)
    for i in idx:
        shutil.copy2(registered[i], selected / registered[i].name)
    prog("select", 1.0)

    # ---- 4. masks + Gaussians on the chosen frames + mesh --------------------------------
    train_cfg = TrainConfig.preset(preset)
    mesh_cfg = MeshConfig()
    if preset == "fast":
        mesh_cfg.resolution = 192   # same as the reconstruction.py command line
    t = time.time()
    report = reconstruct(out / "candidates", recon, train_cfg=train_cfg, mesh_cfg=mesh_cfg,
                         scene=scene, train_idx=train_idx, test_idx=test_idx,
                         masks="auto" if masks else None, mask_prompt=mask_prompt,
                         progress=progress, verbose=verbose)
    timings["reconstruct_s"] = round(time.time() - t, 1)

    # ---- 5. summary -----------------------------------------------------------------------
    warning = None
    if reg_frac < MIN_REGISTERED_FRACTION:
        warning = (f"Only {reg_frac:.0%} of the video's frames could be placed in 3D, so the "
                   f"model may be incomplete. Try a video that circles the object slowly.")
    result = {"mesh": str(recon / "mesh.glb"), "job_dir": str(out),
              "fps": fps, "num_candidates": len(candidates), "num_registered": len(registered),
              "k": len(idx), "selected": [registered[i].name for i in idx],
              "registered_fraction": reg_frac, "warning": warning,
              "test_psnr": report.get("floater_removal", {}).get("test_psnr"),
              "timings": timings, "report": report}
    (out / "pipeline.json").write_text(json.dumps(
        {key: v for key, v in result.items() if key != "report"}, indent=1))
    return result


def main():
    """
    Command-line entry point: run video_to_mesh() on one video.

    Reads the video path, the job folder and the options from the terminal and prints
    where the mesh was written, plus a warning if COLMAP placed few of the frames.
    """
    ap = argparse.ArgumentParser(description="Video -> frame selection -> 3D mesh")
    ap.add_argument("video", help="input video file")
    ap.add_argument("out_dir", help="folder for this job (use a new one each time)")
    ap.add_argument("-k", type=int, default=24, help="frames to train the Gaussians on")
    ap.add_argument("--method", default="B", choices=["A", "B", "C"])
    ap.add_argument("--metric", default="laplacian", choices=METRICS)
    ap.add_argument("--fps", type=float, default=None,
                    help="candidate frames per second (default: 3, more for short videos "
                         "so there are about 45 frames)")
    ap.add_argument("--preset", default="default", choices=["fast", "default", "quality"])
    ap.add_argument("--no-masks", action="store_true", help="skip SAM 2 object masks")
    ap.add_argument("--mask-box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                    help="box around the object in --mask-frame (default: automatic)")
    ap.add_argument("--mask-frame", help="candidate file name the box refers to")
    a = ap.parse_args()
    prompt = {"box": a.mask_box, "frame": a.mask_frame} if a.mask_box else None
    r = video_to_mesh(a.video, a.out_dir, a.k, a.method, a.metric, a.fps, a.preset,
                      masks=not a.no_masks, mask_prompt=prompt)
    print(f"\nmesh: {r['mesh']}")
    print(f"held-out PSNR: {r['test_psnr']}")
    print(f"timings (s): {r['timings']}")
    if r["warning"]:
        print(f"WARNING: {r['warning']}")


if __name__ == "__main__":
    main()
