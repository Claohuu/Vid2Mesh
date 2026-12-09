# Vid2Mesh

## Project Overview

Vid2Mesh is a computer vision project focused on reconstructing 3D scenes and objects from input videos.

The project explores sparse-view 3D reconstruction techniques, with an emphasis on 3D Gaussian Splatting (3DGS) and realistic 3D representations.

## Project Goals

3D Object Reconstruction from Video. Develop a tool that takes a video of an object and creates a 3D mesh asset of that object using 3D Gaussian splatting. Pull detailed surface textures and colors from the video directly onto the 3D object, creating a game-ready asset without the use of traditional modeling software. We will implement a polygon budget, decimating the model to specific triangle limits while preserving the overall geometry.

We want to investigate how different factors in a video (lighting, quality, length) affect the reconstruction quality of the object into a 3D model. We will look into camera video viewpoint coverage, lighting conditions, and object characteristics like geometric complexity and texture. We will also compare our videometry-based reconstruction to traditional photogrammetry-based reconstruction to see how close we can get to the modern technology that’s used to create professional-tier games and animation.

## Milestones
- Week 1:  Create a repository in GitHub. Finish research. Build a keyframe selector from a video file as the source. Use algorithms (Laplacian Variance and Optical Flow) to discard blurry frames and save high-quality, sharp frames that overlap with other frames. Additionally, calculate the camera position in 3D space. 
- Week 2: 3D training with a computer vision framework, using 3D Gaussian Splatting to learn the 3D shape of the object.
- Week 3: Testing and experimenting with our implementation
Running our program with a bunch of different objects and images to adjust and fix bugs
Fully test with various lighting conditions to compare the reconstruction quality
- Week 4: Finished product and presentation
We can fully implement 3D object reconstruction based on videogrammetry
Compare and contrast the strengths and weaknesses of our approach and what we could’ve done better or did well.
- Stretch goal: We can have a feature to decrease the number of polygons on the 3D model for people who want to optimize their models for games, animation, and such.

## Project Structure

Reconstruction half (images of one object -> 3D mesh). It follows the framework of the
review paper we build on (Liu et al. 2025, *A review on 3D Gaussian splatting for sparse
view reconstruction*): sparse inputs -> feature extraction (SfM point cloud) -> 3D Gaussian
optimisation -> anomaly handling (floaters) -> output (marching cubes).

| File | Stage | What it does |
|---|---|---|
| `src/camera_estimator.py` | Feature extraction (paper Sec. 4.1) | COLMAP SfM via pycolmap: SIFT, matching + RANSAC, bundle adjustment -> camera poses and sparse point cloud. Also finds the object center (least-squares ray intersection), the ground plane (our own RANSAC) and the object's own 3D points (those sticking out of the plane), and fits the mesh box tightly around them. |
| `src/gaussian_renderer.py` | 3D Gaussians (Sec. 2.2, Eq. 1-7) | **Our own differentiable Gaussian splatting rasterizer in plain PyTorch** (projection, scanline footprints, depth sort, alpha blending). Runs on CUDA, CPU or Apple MPS. Verified against a brute-force reference by `tests/test_renderer.py`. |
| `src/gaussian_model.py` | 3D Gaussian generation (Sec. 5) + artifacts (Sec. 6.1) | Initialisation from SfM points, Adam training with L1 + D-SSIM loss (Eq. 11), clone/split/prune density control, KNN floater removal, PSNR/SSIM evaluation on held-out frames, `.ply` export. |
| `src/object_masker.py` | Anomaly handling (background) | **SAM 2.1 tiny** (pretrained, used as-is) tracks the object through every frame from one box prompt; the box is found automatically from the COLMAP points above the table, or given by the user. |
| `src/mesh_extractor.py` | Outputs (Sec. 3.4) | Renders depth from the Gaussians from every registered camera, TSDF fusion around the object, background carved away with the object masks, ground-plane cut, marching cubes, largest component, Taubin smoothing, quadric decimation to a triangle budget, vertex colours, GLB export. |
| `src/reconstruction.py` | Orchestrator | Runs everything; command line and `reconstruct()` function for the website / experiments. |
| `src/pipeline.py` | Video -> mesh | Frames -> COLMAP on **all** frames -> pick K frames -> masks -> Gaussians on the K frames -> mesh. `video_to_mesh()` is the website entry point. |
| `src/synthetic_scene.py` | Testing | Ray-traced test object with known cameras and geometry; evaluates pose error, Chamfer distance and F-score. |

Frame-selection half (video -> the K clearest frames that cover every side). Pretrained
models only, nothing is trained.

| File | What it does |
|---|---|
| `src/frame_extractor.py` | Cuts a video into candidate frames, about 3 per second (OpenCV). |
| `src/keyframe_selector.py` | Scores frames (MUSIQ, CLIP-IQA, NIQE, BRISQUE via pyiqa, or variance of the Laplacian) and picks K: A sharpest, B sharpest per time chunk, C sharp and different. |
| `src/feature_extractor.py` | DINOv2 ViT-S/14 view fingerprints for method C. |
| `src/preview_selection.py` | Runs A, B and C on a video and saves contact sheets and a score plot to inspect. |
| `src/blur_experiment.py` | Experiment E1: blurs a known 30% of frames and measures which score finds them. |
| `tests/test_keyframe_selector.py` | Correctness checks for the above. |

How to run the frame-selection tests and experiments: see [TESTING.md](TESTING.md).

## Setup

```
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU
pip install -r requirements.txt
pip install gradio
source .venv/bin/activate
pip install -r requirements.txt
python src/pipeline.py "path/to/video.mov" results/job1 --preset fast --fps 8
```

## Usage

```
# images (frames from the keyframe selector, or photos) -> mesh
python src/reconstruction.py --images data/<object>/frames --out results/<object>
python src/reconstruction.py --images ... --out ... --preset fast        # quick check
python src/reconstruction.py --images ... --out ... --triangles 20000    # polygon budget
python src/reconstruction.py --images ... --out ... --masks              # SAM 2: drop background

# video -> mesh (frame selection + reconstruction + masks)
python src/pipeline.py path/to/video.mp4 results/job1 --preset fast

# synthetic sanity check with ground truth
python src/synthetic_scene.py make --out data/synthetic
python src/reconstruction.py --images data/synthetic/images --out results/synthetic
python src/synthetic_scene.py eval --data data/synthetic --result results/synthetic

# renderer correctness test
python tests/test_renderer.py
```

Outputs in the `--out` folder: `mesh.glb` (open in Blender or any glTF viewer),
`mesh_master.ply` (full detail), `gaussians.ply` (the splat itself, opens in web splat
viewers), `renders/` (held-out photo vs our render), `report.json` (all metrics).

For frame-selection experiments, call `reconstruct(..., scene=scene, train_idx=[...],
test_idx=[...])`: SfM poses are computed once from all frames, the Gaussians are trained
only on the selected frames, and PSNR/SSIM are measured on a fixed set of held-out frames.
Do not run SfM on the selected frames alone: they are too far apart for COLMAP to match
(on the synthetic scene it placed 2 of 12 cameras), and the mesh falls apart.
