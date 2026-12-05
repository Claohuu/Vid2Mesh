"""
Checks our fast rasterizer against a brute-force reference that evaluates every Gaussian
at every pixel (Eq. 5-7 written out directly). Both images and gradients must agree.

    python tests/test_renderer.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gaussian_renderer import RenderCamera, render, eval_sh, quat_to_rotmat  # noqa: E402


def reference_render(means, quats, log_scales, opacity_logits, sh, deg, cam, bg):
    """Dense O(N * pixels) version of the same maths, no tricks."""
    W, H = cam.width, cam.height
    fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]
    pc = means @ cam.R.T + cam.t
    z = pc[:, 2]
    tan_x, tan_y = 0.5 * W / fx, 0.5 * H / fy
    tx = (pc[:, 0] / z).clamp(-1.3 * tan_x, 1.3 * tan_x) * z
    ty = (pc[:, 1] / z).clamp(-1.3 * tan_y, 1.3 * tan_y) * z
    zero = torch.zeros_like(z)
    J = torch.stack([fx / z, zero, -fx * tx / z ** 2, zero, fy / z, -fy * ty / z ** 2], -1).reshape(-1, 2, 3)
    M = quat_to_rotmat(quats) * torch.exp(log_scales)[:, None, :]
    T = J @ cam.R
    cov2d = T @ (M @ M.transpose(1, 2)) @ T.transpose(1, 2) + 0.3 * torch.eye(2)
    inv = torch.linalg.inv(cov2d)
    mu = torch.stack([fx * pc[:, 0] / z + cx, fy * pc[:, 1] / z + cy], -1)
    ys, xs = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
    p = torch.stack([xs, ys], -1).reshape(-1, 2)                      # (P, 2)
    d = p[None] - mu[:, None]                                         # (N, P, 2)
    power = -0.5 * torch.einsum("npi,nij,npj->np", d, inv, d)
    alpha = (torch.sigmoid(opacity_logits) * torch.exp(power)).clamp(max=0.99)
    alpha = torch.where(alpha >= 1 / 255, alpha, torch.zeros_like(alpha))
    order = torch.argsort(z)
    alpha = alpha[order]
    dirs = means - cam.center
    col = (eval_sh(deg, sh, dirs / dirs.norm(dim=-1, keepdim=True)) + 0.5).clamp_min(0)[order]
    trans = torch.cumprod(torch.cat([torch.ones(1, alpha.shape[1]), 1 - alpha[:-1]]), 0)
    w = alpha * trans
    img = (w[..., None] * col[:, None]).sum(0) + (1 - w.sum(0))[:, None] * bg
    return img.reshape(H, W, 3)


def main():
    torch.manual_seed(0)
    n, deg = 40, 2
    means = (torch.rand(n, 3) - 0.5) * torch.tensor([2.0, 1.5, 1.0]) + torch.tensor([0, 0, 4.0])
    params = {
        "means": means,
        "quats": torch.randn(n, 4),
        "log_scales": torch.log(torch.rand(n, 3) * 0.25 + 0.05),
        "opacity_logits": torch.randn(n, 1),
        "sh": torch.randn(n, (deg + 1) ** 2, 3) * 0.3,
    }
    for v in params.values():
        v.requires_grad_(True)
    K = torch.tensor([[40.0, 0, 24], [0, 40.0, 16], [0, 0, 1]])
    cam = RenderCamera(K, torch.eye(3), torch.zeros(3), 48, 32)
    bg = torch.tensor([0.2, 0.3, 0.4])
    args = (params["means"], params["quats"], params["log_scales"], params["opacity_logits"],
            params["sh"], deg, cam, bg)

    ours = render(*args).image
    ref = reference_render(*args)
    img_err = (ours - ref).abs().max().item()

    target = torch.rand_like(ref)
    g_ours = torch.autograd.grad(((ours - target) ** 2).sum(), list(params.values()))
    g_ref = torch.autograd.grad(((ref - target) ** 2).sum(), list(params.values()))
    print(f"max image difference: {img_err:.2e}")
    ok = img_err < 2e-3
    for name, a, b in zip(params, g_ours, g_ref):
        rel = ((a - b).norm() / b.norm().clamp_min(1e-12)).item()
        print(f"gradient {name:15s} relative difference {rel:.2e}")
        ok &= rel < 2e-2
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
