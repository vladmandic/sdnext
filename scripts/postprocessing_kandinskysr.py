from typing import TYPE_CHECKING

import gradio as gr

from modules import scripts_postprocessing
from modules.logger import log

if TYPE_CHECKING:
    from modules.postprocess.kansinskysr_model import UpscalerKandinskySR


class ScriptKandinskySR(scripts_postprocessing.ScriptPostprocessing):
    name = "KandinskySR"

    def ui(self):
        from modules.postprocess.kansinskysr_model import MODELS_MAP

        with gr.Accordion(self.name, open=False, elem_id="postprocess_kandinskysr_accordion"):
            with gr.Row():
                enabled = gr.Checkbox(label="Enable KandinskySR", value=False, elem_id="extras_kandinskysr_enabled")
                offload = gr.Checkbox(
                    label="Low VRAM (sequential CPU offload)",
                    value=True,
                    elem_id="extras_kandinskysr_offload",
                )
            with gr.Row():
                selected = gr.Dropdown(
                    label="KandinskySR model",
                    choices=list(MODELS_MAP.keys()),
                    value=list(MODELS_MAP.keys())[0],
                    elem_id="extras_kandinskysr_model",
                )
                scale = gr.Radio(
                    choices=[1, 2, 4],
                    value=2,
                    label="KandinskySR scale",
                    elem_id="extras_kandinskysr_scale",
                )
            with gr.Row():
                creativity = gr.Slider(
                    minimum=0,
                    maximum=8,
                    step=1,
                    value=4,
                    label="KandinskySR creativity",
                    elem_id="extras_kandinskysr_creativity",
                )
                tile_overlap = gr.Slider(
                    minimum=0.05,
                    maximum=0.75,
                    step=0.05,
                    value=0.25,
                    label="KandinskySR tile overlap",
                    elem_id="extras_kandinskysr_tile_overlap",
                )
        return {
            "kandinskysr_enabled": enabled,
            "kandinskysr_selected": selected,
            "kandinskysr_scale": scale,
            "kandinskysr_creativity": creativity,
            "kandinskysr_tile_overlap": tile_overlap,
            "kandinskysr_offload": offload,
        }

    def process(
        self,
        pp: scripts_postprocessing.PostprocessedImage,
        kandinskysr_enabled: bool = False,
        kandinskysr_selected: str = "KandinskySR 2.0",
        kandinskysr_scale: int = 2,
        kandinskysr_creativity: int = 4,
        kandinskysr_tile_overlap: float = 0.25,
        kandinskysr_offload: bool = True,
    ):  # pylint: disable=arguments-differ
        if not kandinskysr_enabled:
            return
        if pp.image is None:
            if pp.video is not None:
                log.warning("KandinskySR supports still images only")
            return

        from modules import modelloader, shared, upscaler

        instance: upscaler.UpscalerData | None = next(
            (item for item in shared.sd_upscalers if item.name == kandinskysr_selected),
            None,
        )
        if instance is None:
            modelloader.load_upscalers()
            instance = next(
                (item for item in shared.sd_upscalers if item.name == kandinskysr_selected),
                None,
            )
        if instance is None or instance.scaler is None:
            log.warning(f"Could not find KandinskySR upscaler: {kandinskysr_selected}")
            return

        scaler: UpscalerKandinskySR = instance.scaler
        jobid = shared.state.begin("KandinskySR")
        try:
            scaler.scale = float(kandinskysr_scale)
            pp.image = scaler.do_upscale(
                pp.image,
                kandinskysr_selected,
                creativity=int(kandinskysr_creativity),
                tile_overlap=float(kandinskysr_tile_overlap),
                offload=bool(kandinskysr_offload),
            )
            pp.info["KandinskySR"] = (
                f"Scale=x{kandinskysr_scale} Creativity={kandinskysr_creativity} "
                f"Tile overlap={kandinskysr_tile_overlap}"
            )
        finally:
            try:
                if shared.opts.upscaler_unload:
                    scaler.unload_model(kandinskysr_selected)
            finally:
                shared.state.end(jobid)
