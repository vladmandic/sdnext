import gradio as gr
from modules import video, scripts_postprocessing, shared
from modules.video_models.video_codecs import get_video_type_choices


class ScriptPostprocessingVideo(scripts_postprocessing.ScriptPostprocessing):
    name = "Create Video"

    def ui(self):
        with gr.Accordion('Create video', open = False, elem_id="postprocess_video_accordion"):
            def video_type_change(video_type):
                return [
                    gr.update(visible=video_type != 'None'),
                    gr.update(visible=video_type == 'GIF' or video_type == 'PNG'),
                    gr.update(visible=video_type not in ['None', 'GIF', 'PNG']),
                    gr.update(visible=video_type not in ['None', 'GIF', 'PNG']),
                    gr.update(visible=video_type not in ['None', 'GIF', 'PNG']),
                    gr.update(visible=video_type not in ['None', 'GIF', 'PNG']),
                ]

            with gr.Row():
                gr.HTML("<span>&nbsp Create video from generated images</span><br>")
            with gr.Row():
                video_type = gr.Dropdown(label='Video codec', choices=get_video_type_choices(), value='None', elem_id="extras_video_type")
                duration = gr.Slider(label='Duration', minimum=0.25, maximum=10, step=0.25, value=2, visible=False, elem_id="extras_video_duration")
            with gr.Row():
                loop = gr.Checkbox(label='Loop', value=True, visible=False, elem_id="extras_video_loop")
                pad = gr.Slider(label='Pad frames', minimum=0, maximum=24, step=1, value=1, visible=False, elem_id="extras_video_pad")
                interpolate = gr.Slider(label='Interpolate frames', minimum=0, maximum=24, step=1, value=0, visible=False, elem_id="extras_video_interpolate")
                scale = gr.Slider(label='Rescale', minimum=0.5, maximum=2, step=0.05, value=1, visible=False, elem_id="extras_video_scale")
                change = gr.Slider(label='Frame change sensitivity', minimum=0, maximum=1, step=0.05, value=0.3, visible=False, elem_id="extras_video_change")
            with gr.Row():
                filename = gr.Textbox(label='Filename', placeholder='enter filename', lines=1, elem_id="extras_video_filename")
            video_type.change(fn=video_type_change, inputs=[video_type], outputs=[duration, loop, pad, interpolate, scale, change])
            return {
                "filename": filename,
                "video_type": video_type,
                "duration": duration,
                "loop": loop,
                "pad": pad,
                "interpolate": interpolate,
                "scale": scale,
                "change": change,
            }

    def postprocess(self, images, filename, video_type, duration, loop, pad, interpolate, scale, change): # pylint: disable=arguments-differ
        filename = filename.strip() if filename is not None else ''
        if video_type == 'None' or len(filename) == 0 or images is None or len(images) < 2:
            return
        jobid = shared.state.begin(self.name)
        try:
            video.save_video(p=None, filename=filename, images=images, video_type=video_type, duration=duration, loop=loop, pad=pad, interpolate=interpolate, scale=scale, change=change)
        finally:
            shared.state.end(jobid)
