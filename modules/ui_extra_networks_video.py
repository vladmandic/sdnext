import html
import json
import os
import gradio as gr
from modules import paths, ui_extra_networks
from modules.logger import log


class ExtraNetworksPageVideo(ui_extra_networks.ExtraNetworksPage):
    def __init__(self):
        super().__init__('Video')

    def list_items(self):
        from modules.video_models import models_def

        items = []
        for engine, engine_models in models_def.models.items():
            for model in engine_models:
                if not models_def.is_model(model):
                    continue
                filename = model.repo or model.url or model.custom or model.name
                preview_name = engine.lower().replace(' ', '_') + '.jpg'
                preview = self.find_preview(os.path.join(paths.reference_path, preview_name))
                tags = [engine]
                if model.workflow:
                    tags.append(model.workflow)
                items.append({
                    "type": 'Video',
                    "name": model.name,
                    "filename": filename,
                    "description": model.url or model.repo or model.custom or '',
                    "version": model.workflow or '',
                    "tags": tags,
                    "preview": preview,
                    "metadata": {
                        "engine": engine,
                        "repo": model.repo,
                        "url": model.url,
                        "workflow": model.workflow,
                    },
                    "onclick": '"' + html.escape(f"""return selectVideoModel({json.dumps(engine)}, {json.dumps(model.name)})""") + '"',
                })
        return items

    def allowed_directories_for_previews(self):
        return [paths.reference_path]

    def setup_ui(self, tabname: str):
        model = gr.Textbox(value='{}', visible=False, elem_id=f'{tabname}_extra_video_model')
        load = gr.Button(visible=False, elem_id=f'{tabname}_extra_video_load')
        from modules import call_queue
        load.click(fn=call_queue.wrap_queued_call(self.load_model), inputs=[model], outputs=[])

    def load_model(self, payload: str):
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as e:
            log.error(f'Networks: invalid video model action: {e}')
            return
        if not isinstance(data, dict):
            log.error(f'Networks: invalid video model action: {payload}')
            return
        engine = data.get('engine')
        model_name = data.get('model')
        if not isinstance(engine, str) or not isinstance(model_name, str):
            log.error(f'Networks: invalid video model action: {payload}')
            return

        from modules.video_models import models_def
        selected = models_def.find(engine, model_name)
        if selected is None:
            log.warning(f'Networks: video model not found: engine="{engine}" model="{model_name}"')
            return

        if engine == 'MiniMax':
            from modules.minimax import minimax_video
            result = minimax_video.load_model(model_name)
            if result is None or result is False:
                log.error(f'Networks: video model load failed: engine="{engine}" model="{model_name}"')
            else:
                log.info(f'Networks: video model loaded: engine="{engine}" model="{model_name}"')
        elif engine == 'LTX Video':
            from modules.ltx import ltx_util
            result = ltx_util.load_model(engine, model_name)
            log.info(f'Networks: {result}')
        else:
            from modules.video_models import video_ui
            results = list(video_ui.model_load(engine, model_name))
            result = results[-1] if results else None
            if result:
                log.info(f'Networks: {result}')
