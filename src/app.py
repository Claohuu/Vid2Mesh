
import shutil
import uuid
from pathlib import Path

import gradio as gr


def upload_video(video):
    if video is None:
        return "Please upload a video first."

    upload_folder = Path(__file__).resolve().parent.parent / "data" / "uploads"
    upload_folder.mkdir(parents=True, exist_ok=True)

    original_file = Path(video)
    new_name = f"{original_file.stem}_{uuid.uuid4().hex[:8]}{original_file.suffix}"

    saved_file = upload_folder / new_name
    shutil.copy2(original_file, saved_file)

    return f"✓ Video saved successfully!\n\nFilename: {new_name}\nLocation: data/uploads/"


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

            upload_button = gr.Button(
                "Upload Video",
                variant="primary",
                elem_id="upload-button"
            )

            status = gr.Textbox(
                label="Upload Status",
                interactive=False,
                lines=3,
                elem_id="status"
            )

        with gr.Column(elem_id="info-card"):
            gr.Markdown(
                "**Getting started**\n\n"
                "For best results, upload a video that captures your object "
                "from multiple angles."
            )

        with gr.Column(elem_id="footer"):
            gr.Markdown("Vid2Mesh · 3D Reconstruction Project")

    upload_button.click(
        fn=upload_video,
        inputs=video,
        outputs=status
    )


if __name__ == "__main__":
    demo.launch()
