"""
Images -> 3D mesh. Runs the whole reconstruction half of Vid2Mesh:

    camera_estimator.py   SfM (COLMAP): camera poses + sparse point cloud
    gaussian_model.py     3D Gaussian Splatting optimisation (our own renderer)
    mesh_extractor.py     TSDF fusion + marching cubes + decimation -> GLB

Command line:
    python src/reconstruction.py --images data/mug/frames --out results/mug
    python src/reconstruction.py --images data/mug/frames --out results/mug --preset fast

From Python (e.g. the website backend or the frame-selection experiments):
    from reconstruction import reconstruct
    report = reconstruct("data/mug/frames", "results/mug", preset="fast")
    report["gaussians"]["test_psnr"]

Outputs in --out:
    sfm/scene.json         cameras, sparse points        (reused on re-runs)
    gaussians.ply          trained 3D Gaussians (standard 3DGS format, web splat viewers)
    mesh.glb / mesh.ply    final decimated, vertex-coloured mesh (y up, ~1 unit tall)
    mesh_master.ply        full-detail mesh before decimation
    renders/               a few held-out views: photo | our render, side by side
    report.json            all metrics and settings
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera_estimator import (Scene, run_sfm, estimate_object_center,  # noqa: E402
                              fit_ground_plane)
from gaussian_model import TrainConfig, train_gaussians, evaluate     # noqa: E402
from mesh_extractor import MeshConfig, object_frame, extract_mesh, export_meshes  # noqa: E402


def reconstruct(image_dir, out_dir, preset: str = "default", train_cfg: TrainConfig | None = None,
                mesh_cfg: MeshConfig | None = None, scene: Scene | None = None,
                train_idx=None, test_idx=None, matcher: str = "auto", make_mesh: bool = True,
                device: str | None = None, progress=None, verbose: bool = True) -> dict:
    """Run SfM -> 3DGS -> mesh and return a report dict (also saved as report.json).

    scene:      pass a camera_estimator.Scene to skip SfM (e.g. known CO3D poses).
    train_idx / test_idx: indices into scene.cameras for frame-selection experiments.
    progress:   optional callback(stage: str, fraction: float) for a web UI.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train_cfg = train_cfg or TrainConfig.preset(preset)
    mesh_cfg = mesh_cfg or MeshConfig()
    report = {"images": str(image_dir), "device": device,
              "train_config": asdict(train_cfg), "mesh_config": asdict(mesh_cfg)}
    timings = {}
    say = (lambda m: print(m, flush=True)) if verbose else (lambda m: None)
    prog = progress or (lambda stage, f: None)

    # ---- 1. camera poses ------------------------------------------------------------
    t = time.time()
    prog("sfm", 0.0)
    if scene is None:
        cache = out / "sfm" / "scene.json"
        if cache.exists():
            say(f"[sfm] reusing {cache}")
            scene = Scene.load(cache)
        else:
            scene = run_sfm(image_dir, out / "sfm", matcher=matcher, verbose=verbose)
            scene.save(cache)
    timings["sfm_s"] = round(time.time() - t, 1)
    report["sfm"] = scene.stats
    if scene.stats.get("registered_fraction", 1.0) < 0.8:
        say("[sfm] WARNING: fewer than 80% of frames registered - consider re-capturing")
    prog("sfm", 1.0)

    # ---- 2. 3D Gaussian Splatting -----------------------------------------------------
    t = time.time()
    res = train_gaussians(scene, train_cfg, device, train_idx, test_idx,
                          progress=lambda f: prog("gaussians", f), verbose=verbose)
    timings["gaussians_s"] = round(time.time() - t, 1)
    report["gaussians"] = res.metrics
    report["split"] = {"train": [scene.cameras[i].name for i in res.train_idx],
                       "test": [scene.cameras[i].name for i in res.test_idx]}

    # where is the object? (pure geometry: camera rays + RANSAC ground plane)
    train_cams_np = [scene.cameras[i] for i in res.train_idx]
    center = estimate_object_center(train_cams_np)
    cam_dist = float(np.mean([np.linalg.norm(c.center - center) for c in train_cams_np]))
    radius = mesh_cfg.region_radius * cam_dist
    plane = fit_ground_plane(scene.points, scene.cameras, center, radius)
    plane = plane[:2] if plane else None
    say(f"[mesh] object center {np.round(center, 3)}, radius {radius:.3f}, "
        f"ground plane {'found' if plane else 'not found'}")

    # anomaly handling (review Sec. 6.1): KNN floater removal near the object, re-evaluate
    removed = res.model.remove_floaters(center, radius * 1.5)
    train_views, test_views = res._images
    after = evaluate(res.model, train_views, test_views, res._bg, res._near)
    report["floater_removal"] = {"removed": removed, "num_gaussians": len(res.model), **after}
    say(f"[3dgs] removed {removed} floaters -> test PSNR {after['test_psnr']}")
    res.model.save_ply(out / "gaussians.ply")
    _save_comparisons(res, out / "renders")

    # ---- 3. mesh -----------------------------------------------------------------------
    if make_mesh:
        t = time.time()
        prog("mesh", 0.0)
        report["mesh"] = _mesh_and_export(res.model, res.train_cams, center, radius, plane,
                                          scene, mesh_cfg, res._near, device, out, verbose)
        timings["mesh_s"] = round(time.time() - t, 1)
        prog("mesh", 1.0)

    report["timings"] = timings
    (out / "report.json").write_text(json.dumps(report, indent=1))
    say(f"done -> {out}")
    return report


def _mesh_and_export(model, cams, center, radius, plane, scene, mesh_cfg, near, device, out,
                     verbose=True) -> dict:
    frame = object_frame(center, plane, scene.cameras)
    master, final, info = extract_mesh(model, cams, center, radius, frame, plane, mesh_cfg,
                                       near, device, verbose)
    info.update(export_meshes(master, final, out))
    # object frame -> COLMAP world, so other tools can map the mesh back
    info["object_to_world"] = {"rotation": frame.tolist(), "center": center.tolist(),
                               "ground_plane": [*plane[0].tolist(), plane[1]] if plane else None}
    if verbose:
        print(f"[mesh] {info['final_triangles']} triangles, watertight={info['watertight']}")
    return info


def remesh(out_dir, mesh_cfg: MeshConfig, max_image_side: int = 800, device=None,
           verbose=True) -> dict:
    """Re-run only the mesh stage from a finished run (new triangle budget, resolution...)."""
    from gaussian_model import load_gaussians_ply, scene_extent
    from gaussian_renderer import RenderCamera
    out = Path(out_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    report = json.loads((out / "report.json").read_text())
    scene = Scene.load(out / "sfm" / "scene.json")
    names = set(report["split"]["train"])
    train = [c for c in scene.cameras if c.name in names]
    model = load_gaussians_ply(out / "gaussians.ply", device)
    side = report["train_config"].get("max_image_side", max_image_side)
    cams = [RenderCamera.from_numpy(c.K, c.R, c.t, c.width, c.height, device,
                                    min(1.0, side / max(c.width, c.height))) for c in train]
    center = estimate_object_center(train)
    radius = mesh_cfg.region_radius * float(np.mean([np.linalg.norm(c.center - center) for c in train]))
    plane = fit_ground_plane(scene.points, scene.cameras, center, radius)
    plane = plane[:2] if plane else None
    near = 0.01 * scene_extent(scene.cameras)[1] / 1.1
    report["mesh"] = _mesh_and_export(model, cams, center, radius, plane, scene, mesh_cfg,
                                      near, device, out, verbose)
    report["mesh_config"] = asdict(mesh_cfg)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


@torch.no_grad()
def _save_comparisons(res, folder: Path, n: int = 4):
    from PIL import Image
    folder.mkdir(parents=True, exist_ok=True)
    views = res._images[1] or res._images[0]
    for k, (cam, gt) in enumerate(views[:: max(1, len(views) // n)][:n]):
        img = res.model.render(cam, None, res._bg, near=res._near).image.clamp(0, 1)
        both = torch.cat([gt, img], 1).cpu().numpy()
        Image.fromarray((both * 255).astype(np.uint8)).save(folder / f"view_{k}.png")


def main():
    ap = argparse.ArgumentParser(description="Vid2Mesh: images of an object -> 3D mesh")
    ap.add_argument("--images", help="folder of frames/photos of one object")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--preset", default="default", choices=["fast", "default", "quality"])
    ap.add_argument("--iterations", type=int, help="override 3DGS iterations")
    ap.add_argument("--max-side", type=int, help="override training resolution")
    ap.add_argument("--triangles", type=int, help="polygon budget of the final mesh")
    ap.add_argument("--mesh-res", type=int, help="TSDF voxels per side")
    ap.add_argument("--region", type=float, help="object box size (x mean camera distance)")
    ap.add_argument("--matcher", default="auto", choices=["auto", "sequential", "exhaustive"])
    ap.add_argument("--no-mesh", action="store_true")
    ap.add_argument("--remesh", action="store_true",
                    help="only redo the mesh from an existing --out folder (no SfM/training)")
    a = ap.parse_args()

    tc = TrainConfig.preset(a.preset)
    if a.iterations:
        tc.iterations = a.iterations
    if a.max_side:
        tc.max_image_side = a.max_side
    mc = MeshConfig()
    if a.preset == "fast":
        mc.resolution = 192
    if a.triangles:
        mc.target_triangles = a.triangles
    if a.mesh_res:
        mc.resolution = a.mesh_res
    if a.region:
        mc.region_radius = a.region
    if a.remesh:
        remesh(a.out, mc)
        return
    reconstruct(a.images, a.out, train_cfg=tc, mesh_cfg=mc, matcher=a.matcher,
                make_mesh=not a.no_mesh)


if __name__ == "__main__":
    main()
