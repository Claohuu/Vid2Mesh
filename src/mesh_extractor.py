"""
Stage 3 of reconstruction: Gaussians -> triangle mesh (the "Outputs" step, Sec. 3.4 of
the review: surface extraction with marching cubes).

    1. render a depth map + colour image of the trained Gaussians from every camera
    2. fuse them into a TSDF voxel grid around the object (truncated signed distance,
       Curless & Levoy 1996). Voxels that no view ever saw through stay "solid", like a
       visual hull, so the result is closed (watertight) even where the camera never looked.
       With object masks (object_masker.py, SAM 2), voxels that views see as background
       are carved away, which removes the table and anything next to the object
    3. cut away the ground plane (found with RANSAC in camera_estimator.py)
    4. marching cubes (Lorensen & Cline 1987) -> triangles; keep the largest piece;
       Taubin smoothing (1995) to remove the remaining small bumps
    5. quadric edge-collapse decimation (Garland & Heckbert 1997) to a triangle budget
    6. colour each vertex from the fused colour grid; export GLB / PLY
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class MeshConfig:
    resolution: int = 256           # voxels along each side of the object box
    region_radius: float = 0.5      # first guess at the object box half-size, as a fraction of
                                     # the camera distance; shrunk to fit the object when it stands
                                     # on a ground plane (camera_estimator.locate_object)
    # TSDF band half-width, in voxels of a 256-voxel grid (so it does not change with
    # `resolution`). It must be wider than the depth noise of the Gaussians, or the surface
    # comes out bumpy or with holes; too wide smears thin parts such as a mug handle. On the
    # synthetic scene with 12 training views, 4 -> 16 raised the F-score from 0.47 to 0.65,
    # and 16 -> 24 (with SAM 2 masks, 60 fused views) from 0.69 to 0.75; 32 was worse again.
    truncation_voxels: float = 24.0
    plane_offset_voxels: float = 1.5  # cut this far above the ground plane
    target_triangles: int = 100_000   # polygon budget for the exported asset
    min_alpha: float = 0.5           # pixels with less accumulated opacity count as empty
    min_view_fraction: float = 0.2   # unseen voxels are solid only if this share of views framed them
    mask_min_votes: int = 2          # with object masks: carve a voxel once this many views see
                                     # background there (2 = one bad mask cannot cut the object)
    mask_min_fraction: float = 0.3   # ...and at least this share of the views that frame it
                                     # (a few bad masks cannot cut the object either)
    tsdf_smooth_sigma: float = 0.0   # Gaussian blur of the TSDF before marching cubes (voxels);
                                     # off: it rounds edges more than it removes bumps
    smooth_iterations: int = 10      # Taubin smoothing passes on the mesh (keeps its volume)
    fuse_all_views: bool = True      # fuse depth from every registered camera, not only the
                                     # training ones: more depth maps average out the noise
    max_fuse_views: int = 90         # cap on the cameras used for fusion (evenly spaced)


def object_frame(center, plane, cameras):
    """Orthonormal frame with +y = up (ground normal or average camera up), origin at center."""
    if plane is not None:
        up = plane[0]
    else:   # camera "up" is -y in OpenCV convention
        up = -np.mean([c.R[1] for c in cameras], axis=0)
    up = up / np.linalg.norm(up)
    ref = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 0, 1.0])
    x = np.cross(up, ref)
    x /= np.linalg.norm(x)
    z = np.cross(x, up)
    return np.stack([x, up, z], 1)   # columns: local x, y(up), z in world coords


@torch.no_grad()
def fuse_tsdf(model, cams, center, radius, frame, plane, cfg: MeshConfig, near, device="cuda",
              verbose=True, masks=None):
    """Returns tsdf (R,R,R), color (R,R,R,3), weight (R,R,R), and grid->world info.

    masks: optional list (one per camera in `cams`) of boolean (H, W) tensors at the render
    size, True on the object (e.g. from object_masker.py). Pixels outside the mask add no
    depth or colour, nor do pixels inside it that the Gaussians render see-through. A voxel is carved away when at least cfg.mask_min_votes views, and at
    least cfg.mask_min_fraction of the views that frame it, see it as background (a visual
    hull that tolerates bad masks). A None entry means no mask for that view.
    """
    R = cfg.resolution
    # box in the local frame: x,z in [-r, r]; y from the ground (or -r) to 2r above it
    y0 = -radius
    if plane is not None:
        n, d = plane
        y0 = -(n @ center + d)            # height of the plane under the center
    lo = np.array([-radius, y0, -radius])
    hi = np.array([radius, y0 + 2 * radius, radius])
    voxel = (hi - lo) / (R - 1)
    trunc = cfg.truncation_voxels * (hi - lo).max() / 255

    lin = [torch.linspace(float(lo[i]), float(hi[i]), R, device=device) for i in range(3)]
    gx, gy, gz = torch.meshgrid(*lin, indexing="ij")
    local = torch.stack([gx, gy, gz], -1).reshape(-1, 3)
    Fm = torch.tensor(frame, dtype=torch.float32, device=device)
    world = local @ Fm.T + torch.tensor(center, dtype=torch.float32, device=device)

    tsdf = -torch.ones(R ** 3, device=device)       # unknown = solid (visual-hull behaviour)
    weight = torch.zeros(R ** 3, device=device)
    in_view = torch.zeros(R ** 3, device=device)    # how many cameras had the voxel in frame
    color = torch.zeros(R ** 3, 3, device=device)
    cweight = torch.zeros(R ** 3, device=device)
    bg_votes = torch.zeros(R ** 3, device=device) if masks is not None else None

    for i, cam in enumerate(cams):
        out = model.render(cam, None, torch.zeros(3, device=device), near=near,
                           want_median_depth=True)
        depth = out.median_depth
        rgb = out.image.clamp(0, 1)
        empty = out.alpha < cfg.min_alpha         # looking through nothing
        pc = world @ cam.R.T + cam.t
        z = pc[:, 2]
        u = (cam.K[0, 0] * pc[:, 0] / z + cam.K[0, 2]).floor().long()
        v = (cam.K[1, 1] * pc[:, 1] / z + cam.K[1, 2]).floor().long()
        inside = (z > near) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        idx = inside.nonzero().squeeze(1)
        in_view[idx] += 1
        uu, vv, zz = u[idx], v[idx], z[idx]
        if masks is not None and masks[i] is not None:   # background pixels: vote, ignore
            bg = ~masks[i][vv, uu]
            bg_votes[idx[bg]] += 1
            # On the object, a pixel the Gaussians render see-through is a model error (e.g. a
            # dark spot the model made transparent), not empty space: it adds nothing, instead
            # of carving a tunnel through the object (39 tunnels -> none visible on a banana)
            keep = ~bg & ~empty[vv, uu] & (depth[vv, uu] > 0)
            idx, uu, vv, zz = idx[keep], uu[keep], vv[keep], zz[keep]
        d = depth[vv, uu]
        sees_through = empty[vv, uu] | (d <= 0)
        sdf = torch.where(sees_through, torch.full_like(zz, trunc), d - zz)
        upd = sdf > -trunc                         # skip voxels far behind the surface
        idx, sdf, uu, vv = idx[upd], sdf[upd], uu[upd], vv[upd]
        val = (sdf / trunc).clamp(max=1.0)
        w_old = weight[idx]
        tsdf[idx] = torch.where(w_old > 0, (tsdf[idx] * w_old + val) / (w_old + 1), val)
        weight[idx] = w_old + 1
        near_surf = sdf.abs() < trunc
        ci = idx[near_surf]
        color[ci] += rgb[vv[near_surf], uu[near_surf]]
        cweight[ci] += 1
        if verbose and (i + 1) % 20 == 0:
            print(f"[mesh] fused {i + 1}/{len(cams)} views", flush=True)

    # A voxel no camera ever saw through is solid only if enough cameras had it in frame
    # (it is hidden inside the object). Voxels outside (almost) every view are just unknown
    # space, e.g. high above the object, and count as empty.
    min_views = max(3, int(cfg.min_view_fraction * len(cams)))
    tsdf[(weight == 0) & (in_view < min_views)] = 1.0
    if bg_votes is not None:      # carve only what enough views agree is background
        tsdf[(bg_votes >= cfg.mask_min_votes)
             & (bg_votes >= cfg.mask_min_fraction * in_view)] = 1.0

    # cut below the ground plane and close the box faces so marching cubes gives a closed mesh
    tsdf = tsdf.reshape(R, R, R)
    if plane is not None:
        cut = int(np.ceil(cfg.plane_offset_voxels))
        tsdf[:, :cut + 1, :] = 1.0
    tsdf[0], tsdf[-1] = 1.0, 1.0
    tsdf[:, 0], tsdf[:, -1] = 1.0, 1.0
    tsdf[:, :, 0], tsdf[:, :, -1] = 1.0, 1.0
    color = (color / cweight.clamp_min(1)[:, None]).reshape(R, R, R, 3)
    cweight = cweight.reshape(R, R, R)
    return tsdf, color, cweight, lo, voxel


def _sample_colors(color_grid, cweight, verts_grid):
    """Trilinear colour lookup at vertex positions given in voxel-index coordinates."""
    R = color_grid.shape[0]
    # fill voxels that never got a colour with the mean colour of those that did
    has = cweight > 0
    filled = color_grid.clone()
    if has.any():
        filled[~has] = color_grid[has].mean(0)
    g = filled.permute(3, 2, 1, 0)[None]                        # (1,3,D=z,H=y,W=x)
    norm = torch.tensor(verts_grid, dtype=torch.float32, device=color_grid.device)
    norm = norm / (R - 1) * 2 - 1                                # to [-1, 1], order (x,y,z)
    out = F.grid_sample(g, norm[None, :, None, None, :], align_corners=True)
    return out[0, :, :, 0, 0].T.cpu().numpy()


def extract_mesh(model, cams, center, radius, frame, plane, cfg: MeshConfig, near,
                 device="cuda", verbose=True, masks=None):
    """Full stage 3. Returns (master_mesh, final_mesh, info) as trimesh objects, both in the
    object frame (y up, origin on the ground under the object). masks: see fuse_tsdf."""
    import trimesh
    from skimage.measure import marching_cubes

    tsdf, color, cweight, lo, voxel = fuse_tsdf(model, cams, center, radius, frame, plane,
                                                cfg, near, device, verbose, masks)
    vol = tsdf.cpu().numpy()
    if cfg.tsdf_smooth_sigma > 0:      # average out depth noise between neighbouring voxels
        from scipy.ndimage import gaussian_filter
        vol = gaussian_filter(vol, cfg.tsdf_smooth_sigma, mode="nearest")
    if vol.min() >= 0:
        raise RuntimeError("TSDF has no surface: object region empty (bad poses or radius?)")
    verts_g, faces, _, _ = marching_cubes(vol, level=0.0)
    verts_local = verts_g * voxel + lo
    if plane is not None:
        verts_local[:, 1] -= lo[1]    # origin on the ground plane

    mesh = trimesh.Trimesh(verts_local, faces, process=True)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        mesh = max(parts, key=lambda m: len(m.faces))
    if mesh.is_watertight and mesh.volume < 0:   # make normals point outward
        mesh.invert()
    if cfg.smooth_iterations > 0:      # Taubin (1995): smooths bumps without shrinking
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53,
                                        iterations=cfg.smooth_iterations)
    info = {"marching_cubes_triangles": int(len(faces)), "components": int(len(parts))}

    def colorize(m):
        vg = m.vertices.copy()
        if plane is not None:
            vg[:, 1] += lo[1]
        vg = (vg - lo) / voxel
        rgb = _sample_colors(color, cweight, vg)
        m.visual.vertex_colors = np.concatenate(
            [np.clip(rgb * 255, 0, 255), np.full((len(rgb), 1), 255)], 1).astype(np.uint8)
        return m

    master = colorize(mesh.copy())
    final = mesh
    if len(mesh.faces) > cfg.target_triangles:
        import fast_simplification
        v, f = fast_simplification.simplify(
            np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int64),
            target_reduction=1.0 - cfg.target_triangles / len(mesh.faces))
        final = trimesh.Trimesh(v, f, process=True)
    final = colorize(final)
    # exported vertex x maps back to world as: frame @ (x / scale + local_offset) + center
    info["local_offset"] = [0.0, float(lo[1]) if plane is not None else 0.0, 0.0]
    info.update({"master_triangles": int(len(master.faces)),
                 "final_triangles": int(len(final.faces)),
                 "watertight": bool(final.is_watertight),
                 "voxel_size": float(voxel.max())})
    return master, final, info


def export_meshes(master, final, out_dir: Path, scale_to_unit: bool = True) -> dict:
    """Write final.glb / final.ply / master.ply; returns the normalisation transform."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s = 1.0
    if scale_to_unit:   # web viewers like ~1 unit objects; real scale comes later (LLM step)
        s = 1.0 / max(float(final.extents.max()), 1e-9)
    for m, name in ((final, "mesh.glb"), (final, "mesh.ply"), (master, "mesh_master.ply")):
        mm = m.copy()
        mm.apply_scale(s)
        mm.export(out_dir / name)
    return {"scale_applied": s}
