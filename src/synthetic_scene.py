"""
Synthetic test object with known ground truth, for checking the reconstruction code.

    python src/synthetic_scene.py make --out data/synthetic
    python src/reconstruction.py --images data/synthetic/images --out results/synthetic
    python src/synthetic_scene.py eval --data data/synthetic --result results/synthetic

`make` ray-traces a textured box with a ball on top, standing on a textured floor, from
cameras that orbit it twice (like someone walking around an object with a phone).
It writes the images, the true camera poses and the true mesh.

`eval` compares a reconstruction with the truth:
    * camera poses: rotation / position error after aligning the two coordinate systems
      (Umeyama similarity transform, because SfM has unknown scale and origin)
    * mesh: Chamfer distance and F-score against the true surface
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BOX_LO, BOX_HI = np.array([-0.3, 0.0, -0.3]), np.array([0.3, 0.5, 0.3])
SPHERE_C, SPHERE_R = np.array([0.0, 0.78, 0.0]), 0.28
FLOOR_R = 3.0


# ------------------------------------------------------------------ procedural texture
class Noise:
    """Multi-octave 3D value noise (random lattice + trilinear interpolation)."""

    def __init__(self, seed, device, octaves=(6, 12, 24, 48, 96), extent=1.5):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.grids = [torch.rand(1, 3, n, n, n, generator=g).to(device) for n in octaves]
        self.extent = extent

    def __call__(self, p):              # p (N, 3) -> (N, 3) in ~[0, 1]
        q = (p / self.extent).clamp(-1, 1)[None, :, None, None, :]
        out, tot = 0, 0
        for k, g in enumerate(self.grids):
            w = 0.6 ** k
            out = out + w * F.grid_sample(g, q, align_corners=True)[0, :, :, 0, 0].T
            tot += w
        v = out / tot
        return ((v - 0.5) * 2.5 + 0.5).clamp(0, 1)   # boost contrast


def look_at(eye, target, up=np.array([0.0, 1.0, 0.0])):
    """World->camera R, t for an OpenCV camera (x right, y down, z forward)."""
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return R, -R @ eye


@torch.no_grad()
def trace(o, d, tex_obj, tex_floor):
    """Shade rays (o, d): (N, 3) each. Returns (N, 3) colours."""
    n = d.shape[0]
    dev = d.device
    t_best = torch.full((n,), float("inf"), device=dev)
    normal = torch.zeros(n, 3, device=dev)
    kind = torch.zeros(n, dtype=torch.long, device=dev)   # 0 sky, 1 floor, 2 box, 3 ball

    # floor y = 0 (disk)
    t = -o[:, 1] / d[:, 1]
    p = o + t[:, None] * d
    hit = (t > 1e-4) & (p[:, 0] ** 2 + p[:, 2] ** 2 < FLOOR_R ** 2)
    t_best = torch.where(hit, t, t_best)
    kind = torch.where(hit, torch.full_like(kind, 1), kind)
    normal[hit] = torch.tensor([0.0, 1.0, 0.0], device=dev)

    # box (slab method)
    lo = torch.tensor(BOX_LO, dtype=torch.float32, device=dev)
    hi = torch.tensor(BOX_HI, dtype=torch.float32, device=dev)
    inv = 1.0 / torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t0, t1 = (lo - o) * inv, (hi - o) * inv
    tmin = torch.minimum(t0, t1).max(1).values
    tmax = torch.maximum(t0, t1).min(1).values
    hit = (tmax >= tmin) & (tmin > 1e-4) & (tmin < t_best)
    t_best = torch.where(hit, tmin, t_best)
    kind = torch.where(hit, torch.full_like(kind, 2), kind)
    axis = torch.minimum(t0, t1).argmax(1)
    nb = torch.zeros(n, 3, device=dev)
    nb[torch.arange(n, device=dev), axis] = -torch.sign(d[torch.arange(n, device=dev), axis])
    normal[hit] = nb[hit]

    # ball
    c = torch.tensor(SPHERE_C, dtype=torch.float32, device=dev)
    oc = o - c
    b = (oc * d).sum(1)
    disc = b * b - ((oc * oc).sum(1) - SPHERE_R ** 2)
    ts = -b - torch.sqrt(disc.clamp_min(0))
    hit = (disc > 0) & (ts > 1e-4) & (ts < t_best)
    t_best = torch.where(hit, ts, t_best)
    kind = torch.where(hit, torch.full_like(kind, 3), kind)
    ps = o + ts[:, None] * d
    normal[hit] = ((ps - c) / SPHERE_R)[hit]

    p = o + t_best.clamp(max=1e3)[:, None] * d
    light = torch.tensor([0.4, 1.0, 0.3], device=dev)
    light = light / light.norm()
    shade = 0.45 + 0.55 * (normal * light).sum(1).clamp_min(0)

    col = torch.zeros(n, 3, device=dev)
    sky = 0.75 + 0.2 * d[:, 1:2].clamp(0, 1)
    col[:] = sky * torch.tensor([0.75, 0.85, 1.0], device=dev)
    m = kind == 1
    if m.any():
        pf = p[m]
        chk = ((torch.floor(pf[:, 0] / 0.25) + torch.floor(pf[:, 2] / 0.25)) % 2)[:, None]
        nz = tex_floor(pf / 2.0)
        base = 0.35 + 0.3 * chk
        col[m] = (base * (0.55 + 0.9 * nz[:, :1]) * torch.tensor([1.0, 0.95, 0.85], device=dev)
                  ).clamp(0, 1) * shade[m, None]
    for k, tint in ((2, (1.0, 0.65, 0.35)), (3, (0.35, 0.6, 1.0))):
        m = kind == k
        if m.any():
            nz = tex_obj(p[m])
            col[m] = (nz * 0.8 + 0.2) * torch.tensor(tint, device=dev) * shade[m, None] * 1.2
    return col.clamp(0, 1)


def make(out: Path, width=800, height=600, fov_x_deg=55.0, ssaa=2, n_low=36, n_high=24,
         radius=2.2, device=None):
    from PIL import Image
    import trimesh
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    tex_obj, tex_floor = Noise(1, device), Noise(2, device)
    fx = 0.5 * width / math.tan(math.radians(fov_x_deg) / 2)
    K = np.array([[fx, 0, width / 2], [0, fx, height / 2], [0, 0, 1]])
    target = np.array([0.0, 0.45, 0.0])

    # two loops around the object at different heights, like a hand-held orbit
    poses = []
    for n, elev in ((n_low, 20.0), (n_high, 42.0)):
        for i in range(n):
            az = 2 * math.pi * i / n + (0.3 if elev > 30 else 0.0)
            e = math.radians(elev)
            eye = target + radius * np.array([math.cos(e) * math.cos(az), math.sin(e),
                                              math.cos(e) * math.sin(az)])
            poses.append(look_at(eye, target))

    W, H = width * ssaa, height * ssaa
    ys, xs = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device),
                            indexing="ij")
    pix = torch.stack([(xs + 0.5) / ssaa, (ys + 0.5) / ssaa, torch.ones_like(xs)], -1)
    pix = pix.reshape(-1, 3).float()
    Kinv = torch.tensor(np.linalg.inv(K), dtype=torch.float32, device=device)
    cams = []
    for i, (R, t) in enumerate(poses):
        Rt = torch.tensor(R, dtype=torch.float32, device=device)
        d = (pix @ Kinv.T) @ Rt               # camera ray -> world: R^T d  (row form)
        d = d / d.norm(dim=1, keepdim=True)
        o = torch.tensor(-R.T @ t, dtype=torch.float32, device=device).expand_as(d)
        img = trace(o, d, tex_obj, tex_floor).reshape(H, W, 3)
        img = F.avg_pool2d(img.permute(2, 0, 1)[None], ssaa)[0].permute(1, 2, 0)
        name = f"frame_{i:03d}.png"
        Image.fromarray((img.cpu().numpy() * 255).round().astype(np.uint8)).save(out / "images" / name)
        cams.append({"name": name, "K": K.tolist(), "R": R.tolist(), "t": t.tolist(),
                     "width": width, "height": height})
    (out / "gt_cameras.json").write_text(json.dumps(cams, indent=1))

    box = trimesh.creation.box(bounds=np.stack([BOX_LO, BOX_HI]))
    ball = trimesh.creation.icosphere(subdivisions=5, radius=SPHERE_R)
    ball.apply_translation(SPHERE_C)
    trimesh.util.concatenate([box, ball]).export(out / "gt_mesh.ply")
    print(f"wrote {len(cams)} images to {out / 'images'}")


# ------------------------------------------------------------------ evaluation
def umeyama(src, dst):
    """Similarity (s, R, t) minimising ||s R src + t - dst||^2 (Umeyama 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (xs ** 2).sum(1).mean()
    return s, R, mu_d - s * R @ mu_s


def gt_surface_samples(n=200_000, seed=0, with_normals=False):
    """Points on the visible true surface (box without its bottom face + ball)."""
    import trimesh
    box = trimesh.creation.box(bounds=np.stack([BOX_LO, BOX_HI]))
    keep = box.face_normals[:, 1] > -0.5
    box.update_faces(keep)
    ball = trimesh.creation.icosphere(subdivisions=5, radius=SPHERE_R)
    ball.apply_translation(SPHERE_C)
    # (the ball only touches the box top at one point, so nothing is hidden inside)
    both = trimesh.util.concatenate([box, ball])
    pts, face = trimesh.sample.sample_surface(both, n, seed=seed)
    return (pts, both.face_normals[face]) if with_normals else pts


def evaluate(data: Path, result: Path, f_threshold: float = 0.02) -> dict:
    import trimesh
    from scipy.spatial import cKDTree
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from camera_estimator import Scene

    data, result = Path(data), Path(result)
    gt = {c["name"]: c for c in json.loads((data / "gt_cameras.json").read_text())}
    scene = Scene.load(result / "sfm" / "scene.json")
    report = json.loads((result / "report.json").read_text())
    names = [c.name for c in scene.cameras if c.name in gt]
    est_c = np.array([c.center for c in scene.cameras if c.name in gt])
    gt_c = np.array([-np.array(gt[n]["R"]).T @ np.array(gt[n]["t"]) for n in names])
    s, R, t = umeyama(est_c, gt_c)

    pos_err = np.linalg.norm((s * (R @ est_c.T)).T + t - gt_c, axis=1)
    rot_err = []
    for c, n in zip([c for c in scene.cameras if c.name in gt], names):
        Rg = np.array(gt[n]["R"])
        Re = c.R @ R.T                       # estimated world->cam, expressed in GT world
        cosang = (np.trace(Re @ Rg.T) - 1) / 2
        rot_err.append(math.degrees(math.acos(np.clip(cosang, -1, 1))))
    out = {"registered": f"{len(names)}/{len(gt)}",
           "camera_position_error_mean": float(pos_err.mean()),
           "camera_rotation_error_deg_mean": float(np.mean(rot_err))}

    m = report.get("mesh")
    if m:
        mesh = trimesh.load(result / "mesh_master.ply", process=False)
        v = mesh.vertices / m["scale_applied"] + np.array(m["local_offset"])
        frame = np.array(m["object_to_world"]["rotation"])
        center = np.array(m["object_to_world"]["center"])
        v_world = v @ frame.T + center
        mesh.vertices = (s * (R @ v_world.T)).T + t
        pred, pface = trimesh.sample.sample_surface(mesh, 200_000, seed=0)
        pnorm = mesh.face_normals[pface]
        # ignore predicted points on the floor cut (the true object has no bottom face there)
        above = pred[:, 1] > 0.01
        pred, pnorm = pred[above], pnorm[above]
        true, tnorm = gt_surface_samples(with_normals=True)
        d_pt, nn = cKDTree(true).query(pred)   # accuracy: prediction -> truth
        d_tp = cKDTree(pred).query(true)[0]    # completeness: truth -> prediction
        prec = float((d_pt < f_threshold).mean())
        rec = float((d_tp < f_threshold).mean())
        out.update({
            "chamfer_L1": float((d_pt.mean() + d_tp.mean()) / 2),
            "accuracy_mean": float(d_pt.mean()),
            "completeness_mean": float(d_tp.mean()),
            f"precision@{f_threshold}": prec,
            f"recall@{f_threshold}": rec,
            f"fscore@{f_threshold}": 2 * prec * rec / max(prec + rec, 1e-9),
            # smoothness: |cos| between each predicted surface normal and the true normal at
            # the nearest true point (1 = surface directions match; bumps pull it down)
            "normal_consistency": float(np.abs((pnorm * tnorm[nn]).sum(1)).mean()),
            "object_height_units": 1.06,
        })
        aligned = mesh.copy()
        aligned.export(result / "mesh_aligned_to_gt.ply")
    (result / "eval_synthetic.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{k:32s} {v}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make")
    a.add_argument("--out", default="data/synthetic")
    b = sub.add_parser("eval")
    b.add_argument("--data", default="data/synthetic")
    b.add_argument("--result", default="results/synthetic")
    args = ap.parse_args()
    if args.cmd == "make":
        make(args.out)
    else:
        evaluate(args.data, args.result)
