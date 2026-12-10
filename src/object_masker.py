"""
Object masks with SAM 2 (Segment Anything 2, Ravi et al. 2024): a pretrained model, used as-is.

Given the frames of a walk-around video in time order and one prompt (a box around the
object, or clicks on it) on one frame, SAM 2 tracks the object through every frame and
returns one mask per frame: True on the object, False on the background. The mesh step
(mesh_extractor.fuse_tsdf) uses the masks to carve away the table and everything else.

    python src/object_masker.py <frames folder> <masks folder> --box x0 y0 x1 y1
    python src/object_masker.py <frames folder> <masks folder> --click x y [--click x y ...]

Inside the pipeline no prompt is needed: masks_for_scene() builds the box automatically by
projecting the COLMAP points that sit above the table, near the object, into one frame.

Model: SAM 2.1 tiny through Hugging Face transformers (156 MB, downloaded on first use).
A single click tends to select only the clicked part (e.g. one face of a box), so a box
prompt is preferred.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

MODEL_ID = "facebook/sam2.1-hiera-tiny"
_MODELS: dict = {}


def track_object(frames, prompt_frame: int = 0, box=None, points=None, model_id: str = MODEL_ID,
                 device: str | None = None, dilate_px: int = 4, verbose: bool = True):
    """Masks (bool arrays, H x W) for every frame in `frames` (paths, in time order).

    box: [x0, y0, x1, y1] in pixels of frame `prompt_frame`; points: [[x, y], ...] clicks on
    the object. Give one of them. Tracking runs forward and backward from prompt_frame.
    dilate_px grows every mask a little, so the object's edges are never carved off.
    """
    import cv2
    import torch
    from PIL import Image
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    if box is None and not points:
        raise ValueError("give a box or at least one click on the object")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    key = (model_id, device)
    if key not in _MODELS:          # load once per process (retries reuse it)
        _MODELS[key] = (Sam2VideoModel.from_pretrained(model_id).to(device, dtype=dtype).eval(),
                        Sam2VideoProcessor.from_pretrained(model_id))
    model, proc = _MODELS[key]
    imgs = [Image.open(p).convert("RGB") for p in frames]

    sess = proc.init_video_session(video=imgs, inference_device=device,
                                   video_storage_device="cpu", dtype=dtype)
    if box is not None:
        proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=prompt_frame,
                                             obj_ids=1, input_boxes=[[list(map(float, box))]])
    else:
        proc.add_inputs_to_inference_session(
            inference_session=sess, frame_idx=prompt_frame, obj_ids=1,
            input_points=[[[list(map(float, p)) for p in points]]],
            input_labels=[[[1] * len(points)]])

    masks: dict[int, np.ndarray] = {}
    size = [[sess.video_height, sess.video_width]]
    with torch.inference_mode():
        model(inference_session=sess, frame_idx=prompt_frame)
        for reverse in (False, True):
            if reverse and prompt_frame == 0:
                break
            for o in model.propagate_in_video_iterator(sess, start_frame_idx=prompt_frame,
                                                       reverse=reverse):
                m = proc.post_process_masks([o.pred_masks], original_sizes=size,
                                            binarize=True)[0]
                masks[o.frame_idx] = m[0, 0].cpu().numpy().astype(bool)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2)
    out = []
    for i in range(len(frames)):
        m = masks.get(i, np.ones((sess.video_height, sess.video_width), bool))
        if dilate_px > 0:
            m = cv2.dilate(m.astype(np.uint8), kernel).astype(bool)
        out.append(m)
    if verbose:
        frac = np.mean([m.mean() for m in out])
        print(f"[masks] SAM 2 tracked the object through {len(out)} frames "
              f"(object covers {frac:.1%} of a frame on average)", flush=True)
    return out


def auto_prompt(scene, center, radius, plane, min_points: int = 15, pad: float = 0.1,
                obj_points=None):
    """Pick a frame and a prompt for the object from geometry alone.

    Object points = COLMAP points near the object center (horizontally) and clearly above
    the ground plane, minus outliers: wrong matches (common on repetitive patterns such as
    a checkerboard or tiles) float far from the rest, so points much farther from the
    median point than is typical are dropped. The box around the central 90% of the
    remaining points, padded by `pad`, is the prompt. The frame chosen is the one that
    sees the most object points with the box not touching the image border.

    obj_points: the object's SfM points if already known (camera_estimator.locate_object);
    then the selection above is skipped.

    Returns (camera index, box or None, click): box is None when too few object points
    were found; click is the projected object center, the fallback prompt.
    """
    pts = np.asarray(scene.points)
    if plane is not None:
        n, d = plane
        h = pts @ n + d
        foot = pts - np.outer(h, n)                     # drop onto the ground plane
        c_foot = center - (n @ center + d) * n
        keep = (h > 0.03 * radius) & (np.linalg.norm(foot - c_foot, axis=1) < 0.5 * radius)
    else:
        keep = np.linalg.norm(pts - center, axis=1) < 0.5 * radius
    obj = pts[keep]
    core = center
    if obj_points is not None and len(obj_points) >= min_points:
        obj = np.asarray(obj_points)
        core = np.median(obj, axis=0)
    elif len(obj) >= min_points:
        core = np.median(obj, axis=0)
        dist = np.linalg.norm(obj - core, axis=1)
        obj = obj[dist < 2.0 * np.median(dist)]

    best, best_score, best_box = 0, -1.0, None
    for i, c in enumerate(scene.cameras):
        pc = obj @ c.R.T + c.t
        z = pc[:, 2]
        ok = z > 1e-6
        uv = (pc[ok] @ c.K.T)[:, :2] / z[ok, None]
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < c.width) & (uv[:, 1] >= 0) & (uv[:, 1] < c.height)
        uv = uv[inside]
        if len(uv) < min_points:
            continue
        lo, hi = np.percentile(uv, 5, axis=0), np.percentile(uv, 95, axis=0)
        p = pad * (hi - lo)
        lo, hi = lo - p, hi + p
        margin = 0.02 * np.array([c.width, c.height])
        touches = (lo < margin).any() or (hi > np.array([c.width, c.height]) - margin).any()
        score = len(uv) * (0.25 if touches else 1.0)
        if score > best_score:
            lo = np.maximum(lo, 0)
            hi = np.minimum(hi, [c.width - 1, c.height - 1])
            best, best_score = i, score
            best_box = [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]
    if best_box is None:      # too few points: use the frame closest to looking at the center
        best = int(np.argmax([(c.R @ (center - c.center))[2] / np.linalg.norm(center - c.center)
                              for c in scene.cameras]))
    return best, best_box, project(scene.cameras[best], core)


def project(cam, x):
    pc = cam.R @ x + cam.t
    uv = cam.K @ pc
    return [float(uv[0] / uv[2]), float(uv[1] / uv[2])]


def masks_look_valid(masks, prompt_frame: int, min_cover: float = 0.002,
                     max_cover: float = 0.7) -> bool:
    """A usable track: the object is found in the prompt frame and in most frames, and the
    masks do not swallow the whole picture (a sign SAM 2 picked the background)."""
    cover = np.array([m.mean() for m in masks])
    return bool(cover[prompt_frame] > min_cover and np.median(cover) > min_cover
                and np.median(cover) < max_cover)


def masks_for_scene(scene, out_dir, center, radius, plane, box=None, points=None,
                    prompt_name: str | None = None, verbose: bool = True,
                    obj_points=None) -> Path | None:
    """Track the object through every registered (undistorted) frame of `scene` and save
    out_dir/<frame name>.png (white = object). Frames are used in file-name (= time) order.

    box / points / prompt_name: optional user prompt on the frame called prompt_name. Without
    one, auto_prompt() chooses the frame and a box, with a click on the object center as
    the fallback. Returns None (no masks) if no prompt gives a believable track, so a bad
    mask can never carve the object away.
    """
    from PIL import Image

    say = (lambda m: print(m, flush=True)) if verbose else (lambda m: None)
    order = sorted(range(len(scene.cameras)), key=lambda i: scene.cameras[i].name)
    cams = [scene.cameras[i] for i in order]
    names = [c.name for c in cams]
    paths = [c.image_path for c in cams]

    tries = []                       # (frame index in `cams`, box, points, description)
    if box is not None or points:
        k = names.index(prompt_name) if prompt_name in names else 0
        tries.append((k, box, points, "given prompt"))
    else:
        ci, abox, click = auto_prompt(scene, center, radius, plane, obj_points=obj_points)
        k = names.index(scene.cameras[ci].name)
        if abox is not None:
            tries.append((k, abox, None, f"automatic box {np.round(abox).astype(int).tolist()}"))
        tries.append((k, None, [click], f"click on the object center {np.round(click).astype(int).tolist()}"))

    for k, b, p, what in tries:
        say(f"[masks] prompt on {names[k]}: {what}")
        masks = track_object(paths, k, box=b, points=p, verbose=verbose)
        if masks_look_valid(masks, k):
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            for c, m in zip(cams, masks):
                Image.fromarray((m * 255).astype(np.uint8)).save(out / (Path(c.name).stem + ".png"))
            return out
        say("[masks] that track does not look like one object, ignoring it")
    say("[masks] WARNING: no usable object masks; the mesh is built without them")
    return None


def load_masks(cams_np, render_cams, masks_dir, device, min_rel_cover: float = 0.15):
    """Masks for the mesh step: one boolean tensor per camera at its render size, or None
    for "no mask" (carves nothing): a frame without a mask file, or one where SAM 2 lost the
    object (mask much smaller than the typical one, e.g. in dark frames at the start of a
    video). Such a mask would otherwise vote the object itself away."""
    import torch
    import torch.nn.functional as F
    from PIL import Image

    masks = []
    for c, rc in zip(cams_np, render_cams):
        p = Path(masks_dir) / (Path(c.name).stem + ".png")
        if not p.exists():
            masks.append(None)
            continue
        m = torch.from_numpy(np.asarray(Image.open(p).convert("L")) > 127).float()
        m = F.interpolate(m[None, None], size=(rc.height, rc.width), mode="nearest")[0, 0]
        masks.append(m.to(device) > 0.5)
    cover = [float(m.float().mean()) if m is not None else None for m in masks]
    typical = np.median([c for c in cover if c is not None]) if any(
        c is not None for c in cover) else 0.0
    return [None if (c is None or c < min_rel_cover * typical) else m
            for m, c in zip(masks, cover)]


def mask_hull_points(cameras, masks_dir, center, radius, grid: int = 128,
                     min_rel_cover: float = 0.15) -> np.ndarray:
    """Where the object is in 3D according to the SAM 2 masks alone (a visual hull): points
    of a grid around `center` (half-size `radius`) that fall inside the object's outline in
    every camera that frames them (one miss allowed), seen by at least 80% of the cameras.
    Needs no COLMAP points on the object, so it also works for shiny or plain objects.
    Lost masks (much smaller than the typical one) are skipped, as in load_masks."""
    from PIL import Image

    loaded = []
    for c in cameras:
        p = Path(masks_dir) / (Path(c.name).stem + ".png")
        if p.exists():
            m = Image.open(p).convert("L").resize((c.width, c.height), Image.NEAREST)
            loaded.append((c, np.asarray(m) > 127))
    if not loaded:
        return np.zeros((0, 3))
    cover = np.array([m.mean() for _, m in loaded])
    loaded = [cm for cm, cv in zip(loaded, cover) if cv >= min_rel_cover * np.median(cover)]

    lin = np.linspace(-radius, radius, grid)
    pts = np.stack(np.meshgrid(lin, lin, lin, indexing="ij"), -1).reshape(-1, 3) + center
    in_view = np.zeros(len(pts))
    in_mask = np.zeros(len(pts))
    for c, m in loaded:
        pc = pts @ c.R.T + c.t
        z = np.maximum(pc[:, 2], 1e-9)
        u = np.floor(c.K[0, 0] * pc[:, 0] / z + c.K[0, 2]).astype(int)
        v = np.floor(c.K[1, 1] * pc[:, 1] / z + c.K[1, 2]).astype(int)
        ok = np.where((pc[:, 2] > 0) & (u >= 0) & (u < c.width) & (v >= 0) & (v < c.height))[0]
        in_view[ok] += 1
        in_mask[ok[m[v[ok], u[ok]]]] += 1
    return pts[(in_view >= 0.8 * len(loaded)) & (in_mask >= in_view - 1)]


def main():
    ap = argparse.ArgumentParser(description="Track one object through frames with SAM 2")
    ap.add_argument("frames", help="folder of frames (sorted by name = time order)")
    ap.add_argument("out", help="folder for the masks")
    ap.add_argument("--box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--click", type=float, nargs=2, action="append", metavar=("X", "Y"))
    ap.add_argument("--frame", type=int, default=0, help="index of the frame the prompt is on")
    a = ap.parse_args()
    files = sorted(p for p in Path(a.frames).iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    masks = track_object(files, a.frame, box=a.box, points=a.click)
    from PIL import Image
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for f, m in zip(files, masks):
        Image.fromarray((m * 255).astype(np.uint8)).save(Path(a.out) / (f.stem + ".png"))
    print(f"saved {len(masks)} masks to {a.out}")


if __name__ == "__main__":
    main()
