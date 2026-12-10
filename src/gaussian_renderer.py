"""
Our own differentiable 3D Gaussian Splatting rasterizer, written in plain PyTorch.

It implements the equations in Sec. 2.2 of the review paper (Liu et al. 2025), which come
from the original 3DGS paper (Kerbl et al. 2023):

    Eq. 2   G(x)  = exp(-1/2 (x - mu)^T Sigma^-1 (x - mu))         one 3D Gaussian
    Eq. 3   Sigma = R S S^T R^T                                     rotation + scale
    Eq. 4   Sigma' = J W Sigma W^T J^T                              projected 2D covariance
    Eq. 5   C = sum_i c_i alpha_i T_i                               alpha blending
    Eq. 6   alpha_i = o_i * exp(-1/2 (x - mu'_i)^T Sigma'^-1 (x - mu'_i))
    Eq. 7   T_i = prod_{j<i} (1 - alpha_j)                          transmittance

The official implementation is a hand-written CUDA kernel (16x16 tiles + radix sort).
We do the same job with ordinary tensor operations so that autograd gives us all the
gradients for free and the code runs anywhere PyTorch runs (CUDA, CPU, Apple MPS):

    1. project every Gaussian to the image (mean, 2D covariance, screen radius)
    2. list every (Gaussian, pixel) pair the Gaussian covers  -> "pairs"
    3. sort pairs by (pixel, depth)                            -> per-pixel front-to-back lists
    4. alpha-blend each pixel's list with a *segmented* cumulative sum of log(1 - alpha)
       (cumsum over all pairs minus the running total where each pixel's list starts)
    5. scatter-add the weighted colours into the image

Steps 2-3 are bookkeeping and run without gradients; steps 4-5 are differentiable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

# --------------------------------------------------------------------------- SH colours
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
         -1.0925484305920792, 0.5462742152960396)
SH_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
         -0.4570457994644658, 1.445305721320277, -0.5900435899266435)


def eval_sh(deg: int, sh: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """View-dependent colour from spherical-harmonic coefficients.

    sh: (N, K, 3) with K >= (deg+1)^2, dirs: (N, 3) unit vectors camera->Gaussian.
    """
    out = SH_C0 * sh[:, 0]
    if deg < 1:
        return out
    x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
    out = out - SH_C1 * y * sh[:, 1] + SH_C1 * z * sh[:, 2] - SH_C1 * x * sh[:, 3]
    if deg < 2:
        return out
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    out = (out + SH_C2[0] * xy * sh[:, 4] + SH_C2[1] * yz * sh[:, 5]
           + SH_C2[2] * (2 * zz - xx - yy) * sh[:, 6] + SH_C2[3] * xz * sh[:, 7]
           + SH_C2[4] * (xx - yy) * sh[:, 8])
    if deg < 3:
        return out
    return (out + SH_C3[0] * y * (3 * xx - yy) * sh[:, 9] + SH_C3[1] * xy * z * sh[:, 10]
            + SH_C3[2] * y * (4 * zz - xx - yy) * sh[:, 11]
            + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
            + SH_C3[4] * x * (4 * zz - xx - yy) * sh[:, 13]
            + SH_C3[5] * z * (xx - yy) * sh[:, 14] + SH_C3[6] * x * (xx - 3 * yy) * sh[:, 15])


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """(N, 4) quaternions (w, x, y, z) -> (N, 3, 3) rotation matrices."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)


# --------------------------------------------------------------------------- camera
@dataclass
class RenderCamera:
    """Pinhole camera as torch tensors on the render device (x_cam = R x_world + t)."""
    K: torch.Tensor   # (3, 3)
    R: torch.Tensor   # (3, 3)
    t: torch.Tensor   # (3,)
    width: int
    height: int

    @property
    def center(self) -> torch.Tensor:
        return -self.R.T @ self.t

    @staticmethod
    def from_numpy(K, R, t, width, height, device, scale: float = 1.0) -> "RenderCamera":
        """`scale` resizes the image (e.g. 0.5 = half resolution) and adjusts K to match."""
        K = torch.as_tensor(K, dtype=torch.float32, device=device).clone()
        w, h = int(round(width * scale)), int(round(height * scale))
        K[0] *= w / width
        K[1] *= h / height
        return RenderCamera(K, torch.as_tensor(R, dtype=torch.float32, device=device),
                            torch.as_tensor(t, dtype=torch.float32, device=device), w, h)


@dataclass
class RenderOutput:
    image: torch.Tensor        # (H, W, 3)
    alpha: torch.Tensor        # (H, W)   accumulated opacity
    depth: torch.Tensor        # (H, W)   expected depth (alpha-weighted, not normalised)
    median_depth: torch.Tensor | None   # (H, W) depth where transmittance crosses 0.5 (0 = none)
    visible_idx: torch.Tensor  # (V,)     indices of Gaussians that were projected
    means2d: torch.Tensor      # (V, 2)   their pixel positions (grad retained for densification)
    radii: torch.Tensor        # (V,)     their screen radii in pixels (0 = not drawn)
    num_pairs: int


_MAX_RADIUS = 4096
_ALPHA_MIN = 1.0 / 255.0
_ALPHA_MAX = 0.99


def render(means: torch.Tensor, quats: torch.Tensor, log_scales: torch.Tensor,
           opacity_logits: torch.Tensor, sh: torch.Tensor, sh_degree: int,
           cam: RenderCamera, background: torch.Tensor, near: float = 0.01,
           want_median_depth: bool = False) -> RenderOutput:
    device = means.device
    W, H = cam.width, cam.height
    fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]

    # ---- 1. projection (Eq. 3, 4) ------------------------------------------------------
    p_cam = means @ cam.R.T + cam.t
    z = p_cam[:, 2]
    tan_x, tan_y = 0.5 * W / fx, 0.5 * H / fy
    with torch.no_grad():
        in_front = z > near
        xz, yz = p_cam[:, 0] / z.clamp_min(near), p_cam[:, 1] / z.clamp_min(near)
        in_frustum = (xz.abs() < 1.5 * tan_x + 0.5) & (yz.abs() < 1.5 * tan_y + 0.5)
        vis = (in_front & in_frustum).nonzero().squeeze(1)

    # NOTE: gathers use index_select: its backward is a fast atomic index_add, while
    # x[idx] backpropagates through a much slower sort-based index_put.
    pc = p_cam.index_select(0, vis)
    zv = pc[:, 2]
    # clamp the point used in the Jacobian to slightly outside the view (as 3DGS does)
    tx = (pc[:, 0] / zv).clamp(-1.3 * tan_x, 1.3 * tan_x) * zv
    ty = (pc[:, 1] / zv).clamp(-1.3 * tan_y, 1.3 * tan_y) * zv
    zero = torch.zeros_like(zv)
    J = torch.stack([fx / zv, zero, -fx * tx / zv ** 2,
                     zero, fy / zv, -fy * ty / zv ** 2], -1).reshape(-1, 2, 3)
    Rg = quat_to_rotmat(quats.index_select(0, vis))
    M = Rg * torch.exp(log_scales.index_select(0, vis))[:, None, :]          # R S
    cov3d = M @ M.transpose(1, 2)                            # R S S^T R^T
    T = J @ cam.R                                            # J W
    cov2d = T @ cov3d @ T.transpose(1, 2)
    a = cov2d[:, 0, 0] + 0.3                                 # low-pass filter (3DGS)
    b = cov2d[:, 0, 1]
    c = cov2d[:, 1, 1] + 0.3
    det = (a * c - b * b).clamp_min(1e-12)
    conic = torch.stack([c / det, -b / det, a / det], -1)    # inverse 2D covariance
    means2d = torch.stack([fx * pc[:, 0] / zv + cx, fy * pc[:, 1] / zv + cy], -1)
    if means2d.requires_grad:
        means2d.retain_grad()
    opac = torch.sigmoid(opacity_logits.index_select(0, vis)).squeeze(-1)

    # view-dependent colour (Gaussians -> camera direction)
    dirs = means.index_select(0, vis) - cam.center
    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    colors = (eval_sh(sh_degree, sh.index_select(0, vis), dirs) + 0.5).clamp_min(0.0)

    # ---- 2. which pixels does each Gaussian touch? (no grad) --------------------------
    with torch.no_grad():
        mid = 0.5 * (a + c)
        lam_max = mid + torch.sqrt((mid * mid - det).clamp_min(0.1))
        # beyond this many std-devs the Gaussian's alpha falls under 1/255
        k = torch.sqrt((2.0 * torch.log((opac * 255.0).clamp_min(1.0))))
        radii = torch.ceil(k * torch.sqrt(lam_max)).clamp(max=_MAX_RADIUS)
        radii = torch.where(opac > _ALPHA_MIN, radii, torch.zeros_like(radii)).long()
        on_screen = ((means2d[:, 0] + radii > 0) & (means2d[:, 0] - radii < W) &
                     (means2d[:, 1] + radii > 0) & (means2d[:, 1] - radii < H))
        radii = torch.where(on_screen, radii, torch.zeros_like(radii))
        # Gaussians in front-to-back order, so pairs come out depth-sorted per Gaussian
        drawn = (radii > 0).nonzero().squeeze(1)
        drawn = drawn[torch.argsort(zv.detach().index_select(0, drawn))]
        gid, pix = _make_pairs(drawn, means2d.detach(), cov=(a.detach(), c.detach()),
                               conic=conic.detach(), opac=opac.detach(), W=W, H=H)

        # ---- 3. sort pairs by pixel; a stable sort keeps the depth order inside a pixel --
        pix, order = torch.sort(pix, stable=True)
        gid = gid.index_select(0, order)
        if pix.numel() > 0:
            # early termination (as in the CUDA rasterizer): once a pixel is opaque
            # (transmittance < 1e-4) the Gaussians behind it cannot change it, so drop them
            seg_start = _segment_starts(pix)
            alpha_ng = _pair_alpha(pix, gid, W, means2d.detach(), conic.detach(), opac.detach())
            log_t = _exclusive_log_transmittance(alpha_ng, seg_start)
            keep = log_t > math.log(1e-4)
            gid, pix = gid[keep], pix[keep]
            seg_start = _segment_starts(pix)

    if pix.numel() == 0:   # nothing visible: plain background
        # built outside no_grad, so a training step on such a view has a (zero) gradient
        # instead of crashing loss.backward()
        img = background.expand(H, W, 3) + 0.0 * means.sum()
        zero = torch.zeros(H, W, device=device)
        return RenderOutput(img, zero, zero, zero if want_median_depth else None,
                            vis, means2d, radii, 0)

    # ---- 4. alpha blending (Eq. 5-7), differentiable ---------------------------------
    alpha = _pair_alpha(pix, gid, W, means2d, conic, opac)
    trans = torch.exp(_exclusive_log_transmittance(alpha, seg_start)).float()
    weight = alpha * trans

    # ---- 5. scatter into the image -----------------------------------------------------
    HW = H * W
    zeros1 = torch.zeros(HW, device=device, dtype=means.dtype)
    rgb = torch.zeros(HW, 3, device=device, dtype=means.dtype).index_add(
        0, pix, weight[:, None] * colors.index_select(0, gid))
    acc = zeros1.index_add(0, pix, weight)
    depth = zeros1.index_add(0, pix, weight * zv.index_select(0, gid))
    rgb = rgb + (1.0 - acc)[:, None] * background

    median = None
    if want_median_depth:
        with torch.no_grad():
            t_after = trans * (1.0 - alpha)
            hit = (trans > 0.5) & (t_after <= 0.5)
            median = torch.zeros(HW, device=device)
            median[pix[hit]] = zv.detach()[gid[hit]]
            median = median.reshape(H, W)

    return RenderOutput(rgb.reshape(H, W, 3), acc.reshape(H, W), depth.reshape(H, W),
                        median, vis, means2d, radii, int(pix.numel()))


def _segment_starts(pix: torch.Tensor) -> torch.Tensor:
    """For pairs sorted by pixel: index of the first pair of the same pixel."""
    P = pix.numel()
    is_start = torch.ones(P, dtype=torch.bool, device=pix.device)
    if P > 1:
        is_start[1:] = pix[1:] != pix[:-1]
    starts = is_start.nonzero().squeeze(1)            # first pair of every pixel
    seg_id = torch.cumsum(is_start, 0) - 1             # which pixel each pair belongs to
    return starts.index_select(0, seg_id)


def _pair_alpha(pix, gid, W, means2d, conic, opac):
    """Eq. 6: alpha of Gaussian gid at the center of pixel pix."""
    px = (pix % W).to(means2d.dtype) + 0.5
    py = torch.div(pix, W, rounding_mode='floor').to(means2d.dtype) + 0.5
    m2 = means2d.index_select(0, gid)
    dx, dy = px - m2[:, 0], py - m2[:, 1]
    con = conic.index_select(0, gid)
    power = -0.5 * (con[:, 0] * dx * dx + con[:, 2] * dy * dy) - con[:, 1] * dx * dy
    return (opac.index_select(0, gid) * torch.exp(power)).clamp(max=_ALPHA_MAX)


def _exclusive_log_transmittance(alpha, seg_start):
    """Eq. 7 in log space: log T_i = sum_{j<i, same pixel} log(1 - alpha_j).

    One cumulative sum over all pairs, minus its value where each pixel's list starts.
    float64 keeps that long running sum exact enough for the subtraction."""
    log1m = torch.log1p(-alpha).double()
    excl = torch.cumsum(log1m, 0) - log1m
    return excl - excl.index_select(0, seg_start)


@torch.no_grad()
def _make_pairs(order, means2d, cov, conic, opac, W, H):
    """Every (Gaussian, pixel) pair where the Gaussian's alpha is at least 1/255.

    Scanline rasterisation of each Gaussian's alpha >= 1/255 ellipse
        (d^T Sigma'^-1 d) <= 2 ln(255 * opacity)
    1. rows: the ellipse spans |dy| <= sqrt(2 ln(255 o) * Sigma'_yy) around the center
    2. for each row, solve the quadratic in dx for the exact span of pixels inside
    3. expand rows into pixels with repeat_interleave
    Gaussians are processed in the given `order` and the output keeps that order.
    Returns int64 Gaussian ids and int32 pixel ids (y * W + x).
    """
    device = means2d.device
    empty = (torch.zeros(0, dtype=torch.long, device=device),
             torch.zeros(0, dtype=torch.int32, device=device))
    if order.numel() == 0:
        return empty
    u, v = means2d[order, 0], means2d[order, 1]
    syy = cov[1][order]
    A, B, C = conic[order, 0], conic[order, 1], conic[order, 2]
    t2 = 2.0 * torch.log((opac[order] * 255.0).clamp_min(1.0))       # 2 ln(255 o)
    dy_max = torch.sqrt(t2 * syy)
    y0 = torch.ceil(v - dy_max - 0.5).clamp(0, H).long()
    y1 = torch.floor(v + dy_max - 0.5).clamp(-1, H - 1).long()
    n_rows = (y1 - y0 + 1).clamp_min(0)
    total_rows = int(n_rows.sum())
    if total_rows == 0:
        return empty

    # one entry per (Gaussian, row)
    g_row = torch.repeat_interleave(torch.arange(order.numel(), device=device), n_rows,
                                    output_size=total_rows)
    first = torch.cumsum(n_rows, 0) - n_rows
    iy = y0[g_row] + (torch.arange(total_rows, device=device) - first[g_row])
    dy = iy.float() + 0.5 - v[g_row]
    a_, b_, c_ = A[g_row], B[g_row], C[g_row]
    disc = (b_ * b_ * dy * dy - a_ * (c_ * dy * dy - t2[g_row])).clamp_min(0)
    root = torch.sqrt(disc)
    x_lo = u[g_row] + (-b_ * dy - root) / a_
    x_hi = u[g_row] + (-b_ * dy + root) / a_
    ix0 = torch.ceil(x_lo - 0.5).clamp(0, W).long()
    ix1 = torch.floor(x_hi - 0.5).clamp(-1, W - 1).long()
    n_px = (ix1 - ix0 + 1).clamp_min(0)
    total = int(n_px.sum())
    if total == 0:
        return empty

    # one entry per (Gaussian, pixel)
    r_pair = torch.repeat_interleave(torch.arange(total_rows, device=device), n_px,
                                     output_size=total)
    first_px = torch.cumsum(n_px, 0) - n_px
    ix = ix0[r_pair] + (torch.arange(total, device=device) - first_px[r_pair])
    gid = order[g_row[r_pair]]
    pix = (iy[r_pair] * W + ix).to(torch.int32)
    return gid, pix
