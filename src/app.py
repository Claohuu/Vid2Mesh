import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import gradio as gr

REPO_ROOT = Path(__file__).resolve().parent.parent

METHODS = {
    "A": ("A: Sharpest only",
          "Keeps the K sharpest frames in the whole video. This is the baseline: the sharpest frames "
          "tend to bunch up on one side of the object."),
    "B": ("B: Sharpest per time chunk",
          "Splits the video into K equal time chunks and keeps the sharpest frame from each, so the "
          "chosen views spread around the object."),
    "C": ("C: Sharp + different (machine learning)",
          "Drops the blurriest 30%, then uses a pretrained machine-learning model, DINOv2 (ViT-S/14), "
          "to keep adding the frame that looks most different from those already chosen."),
}
MESH_PATTERNS = ("*.glb", "*.obj", "*.ply")      # first match wins; .glb preferred


def reconstruct(video, method, k, preset):
    """Save the upload, run src/pipeline.py on it, and stream progress to the page.

    Yields (status_text, mesh_for_viewer, download_button) after every line the pipeline prints,
    so the Progress box acts as the loading indicator. The mesh is the newest .glb (else .obj, .ply)
    found anywhere under the job's output folder.
    """
    if video is None:
        yield "Please upload a video first.", None, gr.DownloadButton(visible=False)
        return

    # keep every upload permanently under data/uploads (same logic as before)
    upload_folder = REPO_ROOT / "data" / "uploads"
    upload_folder.mkdir(parents=True, exist_ok=True)
    original_file = Path(video)
    new_name = f"{original_file.stem}_{uuid.uuid4().hex[:8]}{original_file.suffix}"
    saved_file = upload_folder / new_name
    shutil.copy2(original_file, saved_file)

    out_dir = REPO_ROOT / "results" / f"web_{saved_file.stem}"      # new folder for every job
    cmd = [sys.executable, str(REPO_ROOT / "src" / "pipeline.py"), str(saved_file), str(out_dir),
           "-k", str(int(k)), "--method", method, "--preset", preset]
    env = {**os.environ, "PYTHONUNBUFFERED": "1",        # so lines stream as they are printed
           "KMP_DUPLICATE_LIB_OK": "TRUE"}               # macOS duplicate-OpenMP workaround

    start = time.time()
    log = [f"✓ Video saved: {new_name}",
           f"Running method {method}, K={int(k)}, preset={preset}. This can take several minutes..."]
    yield "\n".join(log), None, gr.DownloadButton(visible=False)

    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        if line.strip():
            log.append(line.rstrip())
            yield "\n".join(log[-20:]), None, gr.DownloadButton(visible=False)
    proc.wait()

    mesh = None
    for pattern in MESH_PATTERNS:
        mesh = max(out_dir.rglob(pattern), key=lambda p: p.stat().st_mtime, default=None) \
            if out_dir.exists() else None
        if mesh:
            break

    if proc.returncode != 0 or mesh is None:
        log.append("✗ Reconstruction failed or produced no mesh. See the log above.")
        yield "\n".join(log[-20:]), None, gr.DownloadButton(visible=False)
        return

    log.append(f"✓ Done in {(time.time() - start) / 60:.1f} min: {mesh.name}")
    yield ("\n".join(log[-20:]), str(mesh),
           gr.DownloadButton(label=f"Download {mesh.suffix} file", value=str(mesh), visible=True))


custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.gradio-container {
    background: linear-gradient(135deg, #0b1020 0%, #11152b 55%, #17132f 100%) !important;
    font-family: 'Inter', sans-serif !important;
}

.gradio-container,
.gradio-container * {
    font-family: 'Inter', sans-serif;
}

#main-content {
    max-width: 950px;
    margin: auto;
}

#hero {
    text-align: center;
    padding: 55px 20px 35px;
}

#hero h1 {
    font-size: 48px;
    font-weight: 800;
    color: white;
    letter-spacing: -2px;
    margin-bottom: 12px;
}

#hero p {
    color: #a5b4fc;
    font-size: 16px;
}

#upload-card {
    background: rgba(30, 35, 65, 0.75);
    border: 1px solid rgba(139, 120, 255, 0.25);
    border-radius: 22px;
    padding: 25px;
    box-shadow: 0 15px 50px rgba(0, 0, 0, 0.25);
}

#upload-card label {
    color: #e5e7eb !important;
}

#upload-card h3 {
    color: #ffffff !important;
    font-size: 22px !important;
    font-weight: 700 !important;
}

#upload-card [data-testid="block-label"] {
    color: #1e293b !important;
    font-weight: 600 !important;
}

#upload-button {
    background: linear-gradient(90deg, #6655ee, #9670ff) !important;
    border: none !important;
    color: white !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    min-height: 48px;
}

#upload-button:hover {
    filter: brightness(1.12);
}

#download-button {
    background: linear-gradient(90deg, #6655ee, #9670ff) !important;
    border: none !important;
    color: white !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    min-height: 48px;
}

#method-desc p {
    color: #c7d2fe !important;
    font-size: 14px !important;
    line-height: 1.6 !important;
}

#method-radio label {
    background: rgba(99, 102, 241, 0.18) !important;
    border: 1px solid rgba(139, 120, 255, 0.35) !important;
    border-radius: 10px !important;
}

#method-radio label span {
    color: #ffffff !important;
    font-weight: 600 !important;
    font-size: 15px !important;
}

#method-radio label.selected {
    background: linear-gradient(90deg, #6655ee, #9670ff) !important;
    border-color: transparent !important;
}

#status {
    border-radius: 12px;
}

#info-card {
    background: rgba(99, 102, 241, 0.10);
    border: 1px solid rgba(139, 120, 255, 0.2);
    border-radius: 15px;
    padding: 16px;
    color: #c7d2fe;
    margin-top: 20px;
}

#info-card h1,
#info-card h2,
#info-card h3,
#info-card p,
#info-card strong {
    color: #ffffff !important;
}

#info-card p {
    color: #cbd5e1 !important;
    font-size: 15px !important;
    line-height: 1.7 !important;
}

#footer {
    text-align: center;
    color: #cbd5e1 !important;
    font-size: 14px;
    font-weight: 500;
    padding: 30px 0 15px;
}

#footer p {
    color: #cbd5e1 !important;
}
"""

with gr.Blocks(title="Vid2Mesh", css=custom_css, theme=gr.themes.Base()) as demo:
    with gr.Column(elem_id="main-content"):
        with gr.Column(elem_id="hero"):
            gr.Markdown("# Vid2Mesh")
            gr.Markdown("Turn videos into 3D models. Upload a video of an object to get started.")

        with gr.Column(elem_id="upload-card"):
            gr.Markdown("### Upload your video")
            video = gr.Video(
                label="Drop your video here or browse files",
                sources=["upload"]
            )

            method = gr.Radio(
                choices=[(label, key) for key, (label, _) in METHODS.items()],
                value="B",
                label="Frame selection method",
                elem_id="method-radio"
            )
            method_desc = gr.Markdown(METHODS["B"][1], elem_id="method-desc")
            method.change(fn=lambda m: METHODS[m][1], inputs=method, outputs=method_desc)

            k = gr.Slider(6, 60, value=36, step=1, label="Number of frames to keep (K)")
            preset = gr.Dropdown(["fast", "default", "quality"], value="fast",
                                 label="Quality preset (fast is quickest)")

            run_button = gr.Button(
                "Reconstruct 3D model",
                variant="primary",
                elem_id="upload-button"
            )

            status = gr.Textbox(
                label="Progress",
                interactive=False,
                lines=8,
                elem_id="status"
            )
            model = gr.Model3D(label="Result")
            download = gr.DownloadButton("Download .glb", visible=False, elem_id="download-button")

        with gr.Column(elem_id="info-card"):
            gr.Markdown(
                "**Getting started**\n\n"
                "For best results, upload a video that captures your object "
                "from multiple angles."
            )

        with gr.Column(elem_id="footer"):
            gr.Markdown("Vid2Mesh · 3D Reconstruction Project")

    run_button.click(
        fn=reconstruct,
        inputs=[video, method, k, preset],
        outputs=[status, model, download]
    )

demo.queue(default_concurrency_limit=1)      # one reconstruction at a time


if __name__ == "__main__":
    demo.launch()
