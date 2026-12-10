"""
Stage 2 of reconstruction: optimise 3D Gaussians so that their renders match the frames.

Follows the 3DGS pipeline summarised in Sec. 2.2 of the review paper:
  * initialise one Gaussian per SfM point (isotropic, size = distance to its neighbours)
  * render a training view, compare with the photo, step all parameters with Adam
    (loss Eq. 11:  (1 - lambda) * L1 + lambda * D-SSIM,  lambda = 0.2)
  * adaptive density control: clone small Gaussians / split big ones where the screen-space
    position gradient is large, prune transparent ones
and Sec. 6.1 (artifacts): after training, floaters are removed with K-nearest-neighbour
statistics as in GaussianObject (Yang et al. 2024).

All heavy lifting is in gaussian_renderer.py; this file is the optimiser around it.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gaussian_renderer import RenderCamera, render, SH_C0


# =========================================================================== config
@dataclass
class TrainConfig:
    iterations: int = 7000
    max_image_side: int = 800          # training resolution (longest image side, pixels)
    sh_degree: int = 3                 # 0 = plain RGB; 3 = full view-dependent colour
    ssim_weight: float = 0.2           # lambda in Eq. 11
    lr_means: float = 1.6e-4           # times scene extent; decays 100x over training
    lr_sh_dc: float = 2.5e-3
    lr_sh_rest: float = 2.5e-3 / 20
    lr_opacity: float = 0.05
    lr_scales: float = 5e-3
    lr_quats: float = 1e-3
    densify_from: int = 500
    densify_until_frac: float = 0.5    # stop densifying after this fraction of iterations
    densify_every: int = 100
    opacity_reset_every: int = 3000
    grad_threshold: float = 2e-4       # 3DGS default, in NDC units
    dense_percent: float = 0.01        # clone if smaller than this * extent, else split
    min_opacity: float = 0.005
    max_gaussians: int = 400_000       # protects an 8 GB GPU
    background: tuple = (0.0, 0.0, 0.0)  # for evaluation renders
    random_background: bool = True     # train on a new random background colour every step, so
                                       # the model cannot draw dark parts of the object as
                                       # see-through (a fixed black background would show
                                       # through and look right); see-through spots make holes
                                       # in the mesh
    test_every: int = 8                # every 8th view is held out (standard 3DGS protocol)
    log_every: int = 250
    seed: int = 0

    @staticmethod
    def preset(name: str) -> "TrainConfig":
        if name == "fast":       # quick score, e.g. as a reward for the frame selector
            return TrainConfig(iterations=2000, max_image_side=480, sh_degree=1,
                               opacity_reset_every=10**9)
        if name == "default":
            return TrainConfig()
        if name == "quality":
            return TrainConfig(iterations=15000, max_image_side=1000)
        raise ValueError(f"unknown preset {name!r}")


# =========================================================================== image utils
def load_image(path: str, width: int, height: int) -> torch.Tensor:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.size != (width, height):
        im = im.resize((width, height), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0)


def _gauss_window(size=11, sigma=1.5, channels=3, device="cpu"):
    g = torch.exp(-((torch.arange(size, device=device) - size // 2) ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :])[None, None]
    return w.expand(channels, 1, size, size).contiguous()


def ssim(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """Structural similarity (Wang et al. 2004) of two (H, W, 3) images in [0, 1]."""
    x = img1.permute(2, 0, 1)[None]
    y = img2.permute(2, 0, 1)[None]
    w = _gauss_window(device=x.device)
    mu_x = F.conv2d(x, w, padding=5, groups=3)
    mu_y = F.conv2d(y, w, padding=5, groups=3)
    sxx = F.conv2d(x * x, w, padding=5, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, w, padding=5, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, w, padding=5, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return s.mean()


def psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
    mse = torch.mean((img1.clamp(0, 1) - img2) ** 2).item()
    return 10 * math.log10(1.0 / max(mse, 1e-12))


# =========================================================================== model
class GaussianModel:
    PARAM_NAMES = ("means", "log_scales", "quats", "opacity_logits", "sh_dc", "sh_rest")

    def __init__(self, points: np.ndarray, colors: np.ndarray, sh_degree: int, device):
        from scipy.spatial import cKDTree

        self.device = device
        self.max_sh_degree = sh_degree
        n = len(points)
        # initial size = mean distance to the 3 nearest SfM points (3DGS init)
        d, _ = cKDTree(points).query(points, k=4)
        dist = np.clip(d[:, 1:].mean(1), 1e-7, None)
        rgb = colors.astype(np.float32) / 255.0
        k = (sh_degree + 1) ** 2
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
        self.params = {
            "means": t(points),
            "log_scales": t(np.log(dist))[:, None].repeat(1, 3),
            "quats": t(np.tile([1.0, 0, 0, 0], (n, 1))),
            "opacity_logits": torch.full((n, 1), _inv_sigmoid(0.1), device=device),
            "sh_dc": t((rgb - 0.5) / SH_C0)[:, None, :],
            "sh_rest": torch.zeros(n, k - 1, 3, device=device),
        }
        for p in self.params.values():
            p.requires_grad_(True)
        self.optimizer = None
        self._reset_stats()

    # ------------------------------------------------------------------ basics
    def __len__(self):
        return self.params["means"].shape[0]

    @property
    def sh(self):
        return torch.cat([self.params["sh_dc"], self.params["sh_rest"]], 1)

    def render(self, cam: RenderCamera, sh_degree: int | None = None, background=None,
               **kw):
        p = self.params
        bg = background if background is not None else torch.zeros(3, device=self.device)
        return render(p["means"], p["quats"], p["log_scales"], p["opacity_logits"], self.sh,
                      self.max_sh_degree if sh_degree is None else sh_degree, cam, bg, **kw)

    def make_optimizer(self, cfg: TrainConfig, extent: float):
        lrs = {"means": cfg.lr_means * extent, "log_scales": cfg.lr_scales,
               "quats": cfg.lr_quats, "opacity_logits": cfg.lr_opacity,
               "sh_dc": cfg.lr_sh_dc, "sh_rest": cfg.lr_sh_rest}
        self.optimizer = torch.optim.Adam(
            [{"params": [self.params[n]], "lr": lrs[n], "name": n} for n in self.PARAM_NAMES],
            lr=0.0, eps=1e-15)

    def set_means_lr(self, lr: float):
        for g in self.optimizer.param_groups:
            if g["name"] == "means":
                g["lr"] = lr

    # ------------------------------------------------------------------ density control
    def _reset_stats(self):
        n = len(self)
        self.grad_accum = torch.zeros(n, device=self.device)
        self.grad_count = torch.zeros(n, device=self.device)

    @torch.no_grad()
    def add_densify_stats(self, out, width: int, height: int):
        g = out.means2d.grad
        if g is None:
            return
        drawn = out.radii > 0
        g = g[drawn] * torch.tensor([width / 2.0, height / 2.0], device=self.device)
        idx = out.visible_idx[drawn]
        self.grad_accum.index_add_(0, idx, g.norm(dim=-1))
        self.grad_count.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))

    @torch.no_grad()
    def _edit(self, keep: torch.Tensor, extra: dict | None = None):
        """Keep rows where `keep` is True, append `extra` rows; updates Adam state too."""
        for group in self.optimizer.param_groups:
            name = group["name"]
            old = group["params"][0]
            new = old.detach()[keep]
            if extra is not None:
                new = torch.cat([new, extra[name]], 0)
            new = new.requires_grad_(True)
            state = self.optimizer.state.pop(old, None)
            if state:
                for key in ("exp_avg", "exp_avg_sq"):
                    s = state[key][keep]
                    if extra is not None:
                        s = torch.cat([s, torch.zeros_like(extra[name])], 0)
                    state[key] = s
                self.optimizer.state[new] = state
            group["params"][0] = new
            self.params[name] = new

    @torch.no_grad()
    def densify_and_prune(self, cfg: TrainConfig, extent: float, prune_big: bool):
        grads = self.grad_accum / self.grad_count.clamp_min(1)
        big_grad = grads >= cfg.grad_threshold
        max_scale = torch.exp(self.params["log_scales"]).max(1).values
        room = cfg.max_gaussians - len(self)

        clone = big_grad & (max_scale <= cfg.dense_percent * extent)
        split = big_grad & (max_scale > cfg.dense_percent * extent)
        if room <= 0:
            clone[:] = False
            split[:] = False
        elif clone.sum() + split.sum() > room:   # keep the strongest gradients
            score = torch.where(clone | split, grads, torch.zeros_like(grads))
            top = torch.topk(score, int(room)).indices
            keep_mask = torch.zeros_like(clone)
            keep_mask[top] = True
            clone &= keep_mask
            split &= keep_mask

        p = self.params
        extra = {n: p[n].detach()[clone] for n in self.PARAM_NAMES}
        # split: two samples drawn from the Gaussian itself, each 1.6x smaller
        if split.any():
            scales = torch.exp(p["log_scales"][split]).repeat(2, 1)
            rots = _quat_to_rotmat(p["quats"][split]).repeat(2, 1, 1)
            samples = torch.randn_like(scales) * scales
            new_means = (rots @ samples[..., None]).squeeze(-1) + p["means"][split].repeat(2, 1)
            sp = {
                "means": new_means,
                "log_scales": torch.log(scales / 1.6),
                "quats": p["quats"][split].repeat(2, 1),
                "opacity_logits": p["opacity_logits"][split].repeat(2, 1),
                "sh_dc": p["sh_dc"][split].repeat(2, 1, 1),
                "sh_rest": p["sh_rest"][split].repeat(2, 1, 1),
            }
            extra = {n: torch.cat([extra[n], sp[n].detach()], 0) for n in self.PARAM_NAMES}
        self._edit(~split, extra)

        # prune transparent (and, later on, huge) Gaussians
        opac = torch.sigmoid(self.params["opacity_logits"]).squeeze(-1)
        prune = opac < cfg.min_opacity
        if prune_big:
            prune |= torch.exp(self.params["log_scales"]).max(1).values > 0.1 * extent
        if prune.all():
            prune[:] = False
        self._edit(~prune)
        self._reset_stats()

    @torch.no_grad()
    def reset_opacity(self, value: float = 0.01):
        p = self.params["opacity_logits"]
        p.copy_(torch.minimum(p, torch.full_like(p, _inv_sigmoid(value))))
        state = self.optimizer.state.get(p)
        if state:
            state["exp_avg"].zero_()
            state["exp_avg_sq"].zero_()

    # ------------------------------------------------------------------ artifact removal
    @torch.no_grad()
    def remove_floaters(self, center=None, radius=None, k: int = 8, std_mult: float = 3.0,
                        min_opacity: float = 0.02) -> int:
        """Sec. 6.1 of the review (GaussianObject's KNN rule): drop Gaussians whose mean
        distance to their k nearest neighbours is an outlier, plus nearly invisible ones.

        Only Gaussians inside the object region (sphere center/radius) are considered:
        far-away background is naturally sparse and must not be mistaken for floaters."""
        from scipy.spatial import cKDTree
        pts = self.params["means"].detach().cpu().numpy()
        cand = np.ones(len(pts), bool)
        if center is not None:
            cand = np.linalg.norm(pts - center, axis=1) < radius
        idx = np.nonzero(cand)[0]
        if len(idx) <= k + 1:
            return 0
        d, _ = cKDTree(pts[idx]).query(pts[idx], k=k + 1)
        md = d[:, 1:].mean(1)
        opac = torch.sigmoid(self.params["opacity_logits"]).squeeze(-1).cpu().numpy()[idx]
        bad_np = np.zeros(len(pts), bool)
        bad_np[idx] = (md > md.mean() + std_mult * md.std()) | (opac < min_opacity)
        bad = torch.from_numpy(bad_np).to(self.device)
        if self.optimizer is None:
            self.make_optimizer(TrainConfig(), 1.0)
        self._edit(~bad)
        self._reset_stats()
        return int(bad.sum())

    # ------------------------------------------------------------------ export
    @torch.no_grad()
    def save_ply(self, path: Path):
        """Standard 3DGS .ply layout, loadable by common web splat viewers."""
        p = {n: v.detach().cpu().numpy() for n, v in self.params.items()}
        n = len(self)
        rest = p["sh_rest"].transpose(0, 2, 1).reshape(n, -1)   # channel-major, like 3DGS
        cols = [p["means"], np.zeros((n, 3), np.float32), p["sh_dc"].reshape(n, 3), rest,
                p["opacity_logits"], p["log_scales"], p["quats"]]
        names = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
                 + [f"f_rest_{i}" for i in range(rest.shape[1])]
                 + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
        data = np.concatenate(cols, 1).astype(np.float32)
        header = ("ply\nformat binary_little_endian 1.0\n"
                  f"element vertex {n}\n"
                  + "".join(f"property float {nm}\n" for nm in names) + "end_header\n")
        with open(path, "wb") as f:
            f.write(header.encode())
            f.write(data.tobytes())


def load_gaussians_ply(path: Path, device="cuda") -> GaussianModel:
    """Read a .ply written by GaussianModel.save_ply (e.g. to re-mesh without retraining)."""
    with open(path, "rb") as f:
        names, n = [], 0
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                names.append(line.split()[-1])
            elif line == "end_header":
                break
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(n, len(names))
    col = {nm: data[:, i] for i, nm in enumerate(names)}
    n_rest = sum(nm.startswith("f_rest_") for nm in names) // 3
    deg = int(round(math.sqrt(n_rest + 1))) - 1
    m = GaussianModel.__new__(GaussianModel)
    m.device, m.max_sh_degree, m.optimizer = device, deg, None
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)
    stack = lambda keys: np.stack([col[k] for k in keys], 1)
    rest = stack([f"f_rest_{i}" for i in range(3 * n_rest)]).reshape(n, 3, n_rest)
    m.params = {
        "means": t(stack(["x", "y", "z"])),
        "log_scales": t(stack(["scale_0", "scale_1", "scale_2"])),
        "quats": t(stack(["rot_0", "rot_1", "rot_2", "rot_3"])),
        "opacity_logits": t(col["opacity"][:, None]),
        "sh_dc": t(stack(["f_dc_0", "f_dc_1", "f_dc_2"]))[:, None, :],
        "sh_rest": t(rest.transpose(0, 2, 1)),
    }
    m._reset_stats()
    return m


def _inv_sigmoid(x: float) -> float:
    return math.log(x / (1 - x))


def _quat_to_rotmat(q):
    from gaussian_renderer import quat_to_rotmat
    return quat_to_rotmat(q)


# =========================================================================== training
@dataclass
class TrainResult:
    model: GaussianModel
    train_cams: list            # RenderCamera, training views
    test_cams: list             # RenderCamera, held-out views
    train_idx: list
    test_idx: list
    metrics: dict = field(default_factory=dict)


def scene_extent(cameras) -> tuple[np.ndarray, float]:
    """Center and radius of the camera rig (3DGS 'nerf normalization')."""
    centers = np.array([c.center for c in cameras])
    mid = centers.mean(0)
    return mid, 1.1 * float(np.linalg.norm(centers - mid, axis=1).max())


def split_views(n: int, test_every: int):
    if test_every and n >= 2 * test_every:
        test = [i for i in range(n) if i % test_every == 0]
    else:
        test = []
    return [i for i in range(n) if i not in set(test)], test


def train_gaussians(scene, cfg: TrainConfig, device="cuda", train_idx=None, test_idx=None,
                    progress=None, verbose=True) -> TrainResult:
    """Fit 3D Gaussians to `scene` (a camera_estimator.Scene).

    train_idx / test_idx pick which cameras are used for training and for evaluation.
    Leave them None for the standard split (every `test_every`-th view held out).
    This is the hook for frame-selection experiments: give the selected frames as
    train_idx and a fixed set of other frames as test_idx.
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    cams_np = scene.cameras
    if train_idx is None or test_idx is None:
        tr, te = split_views(len(cams_np), cfg.test_every)
        train_idx = tr if train_idx is None else list(train_idx)
        test_idx = te if test_idx is None else list(test_idx)

    def make(i):
        c = cams_np[i]
        s = min(1.0, cfg.max_image_side / max(c.width, c.height))
        rc = RenderCamera.from_numpy(c.K, c.R, c.t, c.width, c.height, device, s)
        return rc, load_image(c.image_path, rc.width, rc.height).to(device)

    train = [make(i) for i in train_idx]
    test = [make(i) for i in test_idx]
    _, extent = scene_extent(cams_np)
    near = 0.01 * extent / 1.1

    model = GaussianModel(scene.points, scene.colors, cfg.sh_degree, device)
    model.make_optimizer(cfg, extent)
    bg = torch.tensor(cfg.background, dtype=torch.float32, device=device)
    densify_until = int(cfg.iterations * cfg.densify_until_frac)
    lr0, lr1 = cfg.lr_means * extent, cfg.lr_means * extent * 0.01

    def log(msg):
        if verbose:
            print(f"[3dgs] {msg}", flush=True)

    log(f"{len(model)} initial Gaussians, {len(train)} train / {len(test)} test views, "
        f"{train[0][0].width}x{train[0][0].height}px")
    t0 = time.time()
    perm = []
    ema_loss = None
    for it in range(1, cfg.iterations + 1):
        frac = (it - 1) / max(cfg.iterations - 1, 1)
        model.set_means_lr(math.exp(math.log(lr0) * (1 - frac) + math.log(lr1) * frac))
        sh_deg = min(cfg.sh_degree, it // 1000)       # add one SH band every 1000 its

        if not perm:
            perm = np.random.permutation(len(train)).tolist()
        cam, gt = train[perm.pop()]
        step_bg = torch.rand(3, device=device) if cfg.random_background else bg
        out = model.render(cam, sh_deg, step_bg, near=near)
        l1 = (out.image - gt).abs().mean()
        loss = (1 - cfg.ssim_weight) * l1 + cfg.ssim_weight * (1 - ssim(out.image, gt))
        loss.backward()

        with torch.no_grad():
            if it <= densify_until:
                model.add_densify_stats(out, cam.width, cam.height)
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)
            if it <= densify_until and it >= cfg.densify_from and it % cfg.densify_every == 0:
                model.densify_and_prune(cfg, extent, prune_big=it > cfg.opacity_reset_every)
            if it % cfg.opacity_reset_every == 0 and it <= densify_until:
                model.reset_opacity()

        ema_loss = loss.item() if ema_loss is None else 0.9 * ema_loss + 0.1 * loss.item()
        if it % cfg.log_every == 0 or it == cfg.iterations:
            el = time.time() - t0
            log(f"it {it:6d}  loss {ema_loss:.4f}  gaussians {len(model):7d}  "
                f"pairs {out.num_pairs/1e6:5.1f}M  {el:6.1f}s")
        if progress is not None:
            progress(it / cfg.iterations)

    train_time = time.time() - t0
    result = TrainResult(model, [c for c, _ in train], [c for c, _ in test],
                         list(train_idx), list(test_idx))
    result.metrics = {
        "train_time_s": round(train_time, 1),
        "num_gaussians": len(model),
        "train_resolution": [train[0][0].width, train[0][0].height],
        **evaluate(model, train, test, bg, near),
    }
    log("eval: " + ", ".join(f"{k}={v}" for k, v in result.metrics.items()))
    result._images = (train, test)   # kept for re-evaluation after floater removal
    result._bg, result._near = bg, near
    return result


@torch.no_grad()
def evaluate(model, train, test, bg, near) -> dict:
    """PSNR / SSIM on held-out views (novel-view quality) and on training views (fit)."""
    def score(views):
        ps, ss = [], []
        for cam, gt in views:
            out = model.render(cam, None, bg, near=near)
            ps.append(psnr(out.image, gt))
            ss.append(ssim(out.image.clamp(0, 1), gt).item())
        return (round(float(np.mean(ps)), 3), round(float(np.mean(ss)), 4)) if views else (None, None)
    tr = score(train[:: max(1, len(train) // 20)])   # subsample train views for speed
    te = score(test)
    return {"train_psnr": tr[0], "train_ssim": tr[1], "test_psnr": te[0], "test_ssim": te[1]}
