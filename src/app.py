import shutil
import uuid
from pathlib import Path

import gradio as gr


def upload_video(video):
    if video is None:
        return "Please upload a video first."

    # Create the uploads folder if it doesn't exist
    upload_folder = Path(__file__).resolve().parent.parent / "data" / "uploads"
    upload_folder.mkdir(parents=True, exist_ok=True)

    # Get the original filename
    original_file = Path(video)

    # Give the uploaded video a unique filename
    new_name = f"{original_file.stem}_{uuid.uuid4().hex[:8]}{original_file.suffix}"

    # Copy the video into our project
    saved_file = upload_folder / new_name
    shutil.copy2(original_file, saved_file)

    return f"Video saved successfully!\nLocation: data/uploads/{new_name}"


with gr.Blocks(title="Vid2Mesh") as demo:
    gr.Markdown("# Vid2Mesh")
    gr.Markdown("Upload a video of an object to get started.")

    video = gr.Video(label="Upload your video")

    upload_button = gr.Button("Upload Video", variant="primary")

    status = gr.Textbox(
        label="Upload Status",
        interactive=False
    )

    upload_button.click(
        fn=upload_video,
        inputs=video,
        outputs=status
    )


if __name__ == "__main__":
    demo.launch()
