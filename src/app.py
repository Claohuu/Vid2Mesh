
import gradio as gr


def upload_video(video):
    if video is None:
        return "Please upload a video first."

    return f"Video uploaded successfully! File location: {video}"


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
