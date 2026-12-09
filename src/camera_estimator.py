"""
Stage 1 of reconstruction: camera poses + sparse point cloud (Structure from Motion).

Review paper (Liu et al. 2025), Sec. 4 / Sec. 2.2: "3D GS employs SfM to extract point
clouds from input images". We use COLMAP (through pycolmap) for this, the same tool the
original 3DGS paper uses:

    SIFT features -> feature matching (+ RANSAC geometric verification)
    -> incremental SfM with bundle adjustment -> undistorted pinhole images

Output is a plain-Python `Scene` (numpy arrays only), so every later stage is independent
of COLMAP. If you already know the cameras (e.g. CO3D ships poses), build a `Scene`
yourself and skip this file.

Conventions (same as COLMAP / OpenCV):
    x_cam = R @ x_world + t        camera looks down +z, +x right, +y down
    pixel = K @ x_cam / z          pixel (0, 0) is the top-left corner of the top-left pixel
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class Camera:
    name: str          # image file name
    K: np.ndarray      # 3x3 intrinsics (pinhole, after undistortion)
    R: np.ndarray      # 3x3 world->camera rotation
    t: np.ndarray      # 3   world->camera translation
    width: int
    height: int
    image_path: str    # path to the (undistorted) image

    @property
    def center(self) -> np.ndarray:
        """Camera position in world coordinates."""
        return -self.R.T @ self.t

    @property
    def forward(self) -> np.ndarray:
        """Viewing direction (+z axis of the camera) in world coordinates."""
        return self.R[2]


@dataclass
class Scene:
    cameras: list[Camera]
    points: np.ndarray                 # (N, 3) sparse SfM points
    colors: np.ndarray                 # (N, 3) uint8
    stats: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path = Path(path)
        data = {
            "cameras": [
                {"name": c.name, "K": c.K.tolist(), "R": c.R.tolist(), "t": c.t.tolist(),
                 "width": c.width, "height": c.height, "image_path": c.image_path}
                for c in self.cameras
            ],
            "stats": self.stats,
        }
        path.write_text(json.dumps(data, indent=1))
        np.savez(path.with_suffix(".npz"), points=self.points, colors=self.colors)

    @staticmethod
    def load(path: Path) -> "Scene":
        path = Path(path)
        data = json.loads(path.read_text())
        cams = [Camera(c["name"], np.array(c["K"]), np.array(c["R"]), np.array(c["t"]),
                       c["width"], c["height"], c["image_path"]) for c in data["cameras"]]
        pts = np.load(path.with_suffix(".npz"))
        return Scene(cams, pts["points"], pts["colors"], data.get("stats", {}))


def list_images(image_dir: Path) -> list[Path]:
    return sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in IMAGE_EXTS)


def run_sfm(image_dir: Path, work_dir: Path, matcher: str = "auto",
            max_image_size: int = 1600, verbose: bool = True) -> Scene:
    """Run COLMAP SfM on a folder of images and return the largest reconstruction.

    matcher: "sequential" (video frames, in order), "exhaustive" (unordered photos),
             or "auto" (exhaustive for <= 80 images, else sequential).
    """
    import pycolmap

    image_dir, work_dir = Path(image_dir), Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    images = list_images(image_dir)
    if len(images) < 3:
        raise ValueError(f"need at least 3 images in {image_dir}, found {len(images)}")

    db = work_dir / "database.db"
    if db.exists():
        db.unlink()
    sparse_dir = work_dir / "sparse"
    shutil.rmtree(sparse_dir, ignore_errors=True)
    sparse_dir.mkdir()

    def log(msg):
        if verbose:
            print(f"[sfm] {msg}", flush=True)

    # 1) SIFT features. All frames come from one video -> one shared camera model.
    log(f"extracting SIFT features from {len(images)} images")
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = max_image_size
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    pycolmap.extract_features(
        db, image_dir,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=extraction,
    )

    # 2) Match features between image pairs; RANSAC keeps geometrically consistent matches.
    if matcher == "auto":
        matcher = "exhaustive" if len(images) <= 80 else "sequential"
    log(f"matching ({matcher})")
    if matcher == "exhaustive":
        pycolmap.match_exhaustive(db)
    else:
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = 15
        pairing.quadratic_overlap = True
        pycolmap.match_sequential(db, pairing_options=pairing)

    # 3) Incremental SfM: register images one by one, triangulate, bundle-adjust.
    log("incremental mapping + bundle adjustment")
    recs = pycolmap.incremental_mapping(db, image_dir, sparse_dir)
    if not recs:
        raise RuntimeError("COLMAP could not reconstruct any cameras (too little overlap/texture?)")
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    model_dir = sparse_dir / "best"
    model_dir.mkdir(exist_ok=True)
    rec.write(model_dir)

    # 4) Undistort so that every later stage can assume a plain pinhole camera.
    log("undistorting images")
    undist_dir = work_dir / "undistorted"
    shutil.rmtree(undist_dir, ignore_errors=True)
    pycolmap.undistort_images(undist_dir, model_dir, image_dir)
    rec_u = pycolmap.Reconstruction(undist_dir / "sparse")

    scene = _scene_from_reconstruction(rec_u, undist_dir / "images")
    scene.stats.update({
        "num_input_images": len(images),
        "num_registered": len(scene.cameras),
        "registered_fraction": len(scene.cameras) / len(images),
        "num_points": int(len(scene.points)),
        "mean_reprojection_error_px": float(rec.compute_mean_reprojection_error()),
        "matcher": matcher,
    })
    log(f"registered {len(scene.cameras)}/{len(images)} images, {len(scene.points)} points, "
        f"reproj err {scene.stats['mean_reprojection_error_px']:.3f}px")
    return scene


def _scene_from_reconstruction(rec, image_dir: Path) -> Scene:
    cams = []
    for image_id in sorted(rec.images):
        im = rec.images[image_id]
        if not im.has_pose:
            continue
        cam = rec.cameras[im.camera_id]
        K = np.array(cam.calibration_matrix(), dtype=np.float64)
        pose = im.cam_from_world()
        cams.append(Camera(
            name=im.name,
            K=K,
            R=np.array(pose.rotation.matrix(), dtype=np.float64),
            t=np.array(pose.translation, dtype=np.float64),
            width=int(cam.width), height=int(cam.height),
            image_path=str(Path(image_dir) / im.name),
        ))
    cams.sort(key=lambda c: c.name)  # keep video order
    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64).reshape(-1, 3)
    cols = np.array([p.color for p in rec.points3D.values()], dtype=np.uint8).reshape(-1, 3)
    return Scene(cams, pts, cols)


# ---------------------------------------------------------------------------------------
# Object localisation (pure geometry, no learning) - used to crop the mesh to the object.
# ---------------------------------------------------------------------------------------

def estimate_object_center(cameras: list[Camera]) -> np.ndarray:
    """Point closest (least squares) to all camera viewing rays.

    When someone films an object by walking around it, every camera points at the object,
    so the rays (nearly) meet at its center. Minimises sum_i ||(I - d_i d_i^T)(x - c_i)||^2.
    """
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for cam in cameras:
        d = cam.forward / np.linalg.norm(cam.forward)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ cam.center
    return np.linalg.lstsq(A, b, rcond=None)[0]


def fit_ground_plane(points: np.ndarray, cameras: list[Camera], center: np.ndarray,
                     radius: float, iters: int = 2000, seed: int = 0):
    """RANSAC plane fit (Fischler & Bolles 1981) to the sparse points near the object.

    Returns (normal, offset, inlier_fraction, noise) with the normal pointing toward the
    cameras, so `normal @ x + offset > 0` is the side the cameras (and the object) are on;
    noise is the robust std of the inliers' distances to the plane.
    Returns None when there is no convincing plane (e.g. object held in the air).
    """
    near = points[np.linalg.norm(points - center, axis=1) < 2.5 * radius]
    if len(near) < 50:
        return None
    rng = np.random.default_rng(seed)
    thresh = 0.02 * radius
    best = (None, None, 0)
    for _ in range(iters):
        p = near[rng.choice(len(near), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        d = -n @ p[0]
        inl = np.abs(near @ n + d) < thresh
        if inl.sum() > best[2]:
            best = (n, d, int(inl.sum()))
    n, d, count = best
    if n is None:
        return None
    # refine with least squares on inliers
    inl = near[np.abs(near @ n + d) < thresh]
    c = inl.mean(0)
    n = np.linalg.svd(inl - c, full_matrices=False)[2][-1]   # full U would be N x N
    d = -n @ c
    cam_centers = np.array([cam.center for cam in cameras])
    if np.median(cam_centers @ n + d) < 0:
        n, d = -n, -d
    frac = count / len(near)
    h = inl @ n + d
    noise = 1.4826 * float(np.median(np.abs(h - np.median(h))))
    # The plane must hold a decent share of the points and must not be far above the
    # center. Being a little above is normal: for a flat object filmed from above (a banana
    # on the pavement) the camera rays cross at or even under the ground.
    if frac < 0.15 or (n @ center + d) < -0.5 * radius:
        return None
    return n, float(d), float(frac), noise


def locate_object(points: np.ndarray, cameras: list[Camera], region_radius: float = 0.5,
                  all_cameras: list[Camera] | None = None, min_points: int = 30) -> dict:
    """Where the object is: box center, box half-size, ground plane, object's SfM points.

    First a rough guess: the point the cameras look at (estimate_object_center) and a box
    of region_radius x the camera distance. If there is a ground plane, the object's own
    SfM points are the ones sticking out of it (more than 4x the plane's noise, near the
    rough center, minus outliers). The box is then shrunk around them and set on the
    plane, so the mesh grid spends its voxels on the object, not on the floor around it.

    Returns {"center", "radius", "plane": (normal, offset) or None,
             "object_points": (N, 3) array or None}.
    """
    center = estimate_object_center(cameras)
    cam_dist = float(np.mean([np.linalg.norm(c.center - center) for c in cameras]))
    radius = region_radius * cam_dist
    fit = fit_ground_plane(points, all_cameras or cameras, center, radius)
    if fit is None:
        return {"center": center, "radius": radius, "plane": None, "object_points": None}
    n, d, _, noise = fit
    h = points @ n + d
    foot = points - np.outer(h, n)
    c_foot = center - (n @ center + d) * n
    obj = points[(h > 4 * noise) & (np.linalg.norm(foot - c_foot, axis=1) < radius)]
    if len(obj) >= min_points:
        core = np.median(obj, axis=0)
        dist = np.linalg.norm(obj - core, axis=1)
        obj = obj[dist < 2.5 * np.median(dist)]
    if len(obj) < min_points:     # nothing clearly sticks out: rough box, kept above ground
        if n @ center + d < 0:
            center = c_foot
        return {"center": center, "radius": radius, "plane": (n, d), "object_points": None}
    h_obj = obj @ n + d
    feet = obj - np.outer(h_obj, n)
    mid = np.median(feet, axis=0)
    half_width = float(np.percentile(np.linalg.norm(feet - mid, axis=1), 95))
    height = float(np.percentile(h_obj, 98))
    # the mesh box spans [-r, r] sideways and from the plane to 2r above it
    r = float(np.clip(1.3 * max(half_width, 0.6 * height), 0.1 * cam_dist, radius))
    return {"center": mid + 0.5 * height * n, "radius": r, "plane": (n, d),
            "object_points": obj}
