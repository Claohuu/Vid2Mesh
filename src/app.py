import inspect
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
    "C": ("C: High quality + different (MUSIQ + DINOv2, machine learning)",
          "Uses two pretrained machine-learning models. MUSIQ, an image-quality transformer, scores "
          "every frame and drops the worst-looking 30%. DINOv2 (ViT-S/14) then keeps adding the frame "
          "that looks most different from those already chosen, so the views spread around the "
          "object. A little slower; the first run downloads MUSIQ."),
}
# Default K per method. C needs K well below the number of frames: it first drops the worst
# 30% and then chooses K from the rest, and with too large a K there is nothing left to choose
# (it then silently falls back to A).
DEFAULT_K = {"A": 36, "B": 36, "C": 16}
# website choice -> (pipeline --method, --metric). The website's C is the pipeline's method C
# scored with MUSIQ; the command line still offers C with the sharpness filter for experiments.
PIPELINE_ARGS = {"A": ("A", "laplacian"), "B": ("B", "laplacian"), "C": ("C", "musiq")}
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
    pipe_method, metric = PIPELINE_ARGS[method]
    cmd = [sys.executable, str(REPO_ROOT / "src" / "pipeline.py"), str(saved_file), str(out_dir),
           "-k", str(int(k)), "--method", pipe_method, "--metric", metric, "--preset", preset]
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


# ---- look: white page, black text, thin grey lines, square corners, no shadows -------------
INK, MUTED, LINE, HOVER = "#111111", "#555555", "#d4d4d4", "#f2f2f2"

theme = gr.themes.Base(
    primary_hue=gr.themes.colors.neutral,
    secondary_hue=gr.themes.colors.neutral,
    neutral_hue=gr.themes.colors.neutral,
    radius_size=gr.themes.sizes.radius_none,
    font=("ui-sans-serif", "system-ui", "Segoe UI", "Helvetica", "Arial", "sans-serif"),
).set(
    body_background_fill="#ffffff",
    body_text_color=INK,
    body_text_color_subdued=MUTED,
    background_fill_primary="#ffffff",
    background_fill_secondary="#ffffff",
    border_color_primary=LINE,
    shadow_drop="none",
    shadow_drop_lg="none",
    shadow_spread="none",
    shadow_inset="none",
    block_border_color=LINE,
    block_border_width="1px",
    block_shadow="none",
    block_label_shadow="none",
    block_label_background_fill="#ffffff",
    block_label_text_color=INK,
    block_title_text_color=INK,
    block_title_text_weight="600",
    input_border_color=LINE,
    input_border_color_hover=INK,
    input_border_color_focus=INK,
    input_shadow="none",
    input_shadow_focus="none",
    checkbox_shadow="none",
    checkbox_label_shadow="none",
    checkbox_label_background_fill="#ffffff",
    checkbox_label_background_fill_hover=HOVER,
    checkbox_label_background_fill_selected=HOVER,
    checkbox_label_border_color=LINE,
    checkbox_label_border_color_hover=INK,
    checkbox_label_border_color_selected=INK,
    checkbox_label_border_width="1px",
    checkbox_label_text_color=INK,
    checkbox_label_text_color_selected=INK,
    button_primary_background_fill=INK,
    button_primary_background_fill_hover="#333333",
    button_primary_border_color=INK,
    button_primary_text_color="#ffffff",
    button_primary_shadow="none",
    button_primary_shadow_hover="none",
    button_primary_shadow_active="none",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_hover=HOVER,
    button_secondary_border_color=INK,
    button_secondary_text_color=INK,
    button_secondary_shadow="none",
    button_secondary_shadow_hover="none",
    button_secondary_shadow_active="none",
)
for _name in list(vars(theme)):          # same look when the browser is in dark mode
    if _name.endswith("_dark") and hasattr(theme, _name[:-5]):
        setattr(theme, _name, getattr(theme, _name[:-5]))

custom_css = """
footer { display: none !important; }              /* Gradio's own links at the bottom */
.gradio-container { max-width: 860px !important; margin: 0 auto !important; }
#header { background: #111111; padding: 0 24px 22px; }   /* black title block */
#header h1 { color: #ffffff !important; font-size: 30px !important; font-weight: 700 !important;
             margin: 28px 0 4px !important; }
#header p { color: #c8c8c8 !important; margin: 0 !important; }
#getting-started { border: 1px solid #d4d4d4; padding: 14px 18px; }
#getting-started p { margin: 0 0 4px !important; }
#method-desc p { color: #555555 !important; font-size: 14px !important; }
"""

# Gradio 6 takes the theme and CSS in launch(), Gradio 5 in Blocks()
_LAUNCH_ARGS = inspect.signature(gr.Blocks.launch).parameters
STYLE = {"theme": theme, "css": custom_css}

with gr.Blocks(title="Vid2Mesh", **({} if "css" in _LAUNCH_ARGS else STYLE)) as demo:
    gr.Markdown("# Vid2Mesh\nTurn a video of an object into a 3D model.", elem_id="header")

    gr.Markdown(
        "**Getting started**\n\n"
        "For best results, upload a video that captures your object "
        "from multiple angles.",
        elem_id="getting-started"
    )

    gr.Markdown("### Upload your video")
    video = gr.Video(
        label="Drop your video here or browse files",
        sources=["upload"]
    )

    method = gr.Radio(
        choices=[(label, key) for key, (label, _) in METHODS.items()],
        value="B",
        label="Frame selection method"
    )
    method_desc = gr.Markdown(METHODS["B"][1], elem_id="method-desc")

    k = gr.Slider(6, 60, value=DEFAULT_K["B"], step=1, label="Number of frames to keep (K)")

    def on_method_change(m, current_k):
        """Show the method's description and move K to its default, unless the user has
        already set K to something other than one of the defaults."""
        if current_k in DEFAULT_K.values():
            return METHODS[m][1], DEFAULT_K[m]
        return METHODS[m][1], current_k

    method.change(fn=on_method_change, inputs=[method, k], outputs=[method_desc, k])
    preset = gr.Dropdown(["fast", "default", "quality"], value="fast",
                         label="Quality preset (fast is quickest)")

    run_button = gr.Button("Reconstruct 3D model", variant="primary")

    status = gr.Textbox(label="Progress", interactive=False, lines=8)
    model = gr.Model3D(label="Result")
    download = gr.DownloadButton("Download .glb", visible=False, variant="secondary")

    run_button.click(
        fn=reconstruct,
        inputs=[video, method, k, preset],
        outputs=[status, model, download]
    )

demo.queue(default_concurrency_limit=1)      # one reconstruction at a time


if __name__ == "__main__":
    launch_args = dict(STYLE) if "css" in _LAUNCH_ARGS else {}
    if "footer_links" in _LAUNCH_ARGS:
        launch_args["footer_links"] = []     # no "Use via API · Built with Gradio · Settings"
    demo.launch(**launch_args)
