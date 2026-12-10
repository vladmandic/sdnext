import os
import html
import json
import concurrent.futures
from datetime import datetime
from modules import shared, ui_extra_networks, sd_models, modelstats, paths, devices
from modules.concurrency import get_executor
from modules.logger import log
from modules.json_helpers import readfile


version_map = {
    "QwenEdit": "Qwen",
    "QwenEditPlus": "Qwen",
    "Qwen21": "Qwen 2.1",
    "Flux.1 D": "Flux",
    "Flux.1 S": "Flux",
    "FluxKontext": "Flux",
    "SDXL 1.0": "SD XL",
    "SDXL Hyper": "SD XL",
    "StableDiffusion": "SD 1.5",
    "StableDiffusion2": "SD 2.1",
    "SD-v21": "SD 2.1",
    "StableDiffusion3": "SD 3",
    "StableDiffusionXL": "SD XL",
    "Ming": "Ming-Image",
    "WanToVideo": "Wan",
    "WanVACE": "Wan",
    "Glm": "GLM-Image",
    "BriaFibo2": "Bria Fibo 2",
    "Krea2": "Krea 2",
    "AnimaTextTo": "Anima",
    "Ideogram4": "Ideogram 4",
    "Ideogram46": "Ideogram 4.6",
    "MOSSImage": "MOSS-Image",
    "Flux2": "Flux 2",
    "Flux2Klein": "Flux 2 Klein",
    "Flux2KleinKV": "Flux 2 Klein",
    "Flux3": "Flux 3 Klein",
    "Flux3Distilled": "Flux 3 Klein",
    "Flux-3": "Flux 3 Klein",
    "PH3Image": "Pruna H3 Image",
    "MiniMaxH3Image": "MiniMax H3 Image",
    "MiniMaxH3": "MiniMax H3",
    "MiniMax_H3": "MiniMax H3",
    "ZImageTurbo": "Z-Image",
    "ZImage": "Z-Image",
    "Z": "Z-Image",
}

class ExtraNetworksPageCheckpoints(ui_extra_networks.ExtraNetworksPage):
    def __init__(self):
        super().__init__('Model')

    def refresh(self):
        shared.refresh_checkpoints()

    def list_reference(self): # pylint: disable=inconsistent-return-statements
        existing = [model.filename if model.type == 'safetensors' else model.name for model in sd_models.checkpoints_list.values()]

        def reference_downloaded(url):
            url = url.split('@')[0] if '@' in url else 'Diffusers/' + url
            url = url.split('+')[0] if '+' in url else url
            return any(model.endswith(url) for model in existing)

        if not shared.opts.sd_checkpoint_autodownload or not shared.opts.extra_network_reference_enable or shared.opts.offline_mode:
            log.warning(f'Networks: type="reference" autodownload={shared.opts.sd_checkpoint_autodownload} enable={shared.opts.extra_network_reference_enable} online={not shared.opts.offline_mode}')
            return []
        count = { 'total': 0, 'ready': 0, 'hidden': 0, 'experimental': 0, 'base': 0, 'quantized': 0, 'distilled': 0, 'community': 0, 'cloud': 0, 'nunchaku': 0 }

        shared.reference_models = {}
        for tag in count.keys():
            fn = os.path.join('data', f'reference-{tag}.json')
            dct = readfile(fn, as_type="dict", silent=True)
            for k, v in dct.items():
                v['skip'] = 'safetensors' not in v.get('path', '')
                v['tags'] = [tag.capitalize()]
                size = v.get('size', 0)
                if size > 0:
                    v['tags'].append(f'Size: {size} GB')
                shared.reference_models[k] = v

        models = []
        for k, v in shared.reference_models.items():
            count['total'] += 1
            url = v['path']
            if v.get('hidden', False):
                count['hidden'] += 1
                continue
            experimental = v.get('experimental', False)
            if experimental:
                if shared.cmd_opts.experimental:
                    log.debug(f'Networks: experimental model="{k}"')
                    count['experimental'] += 1
                else:
                    continue
            preview = v.get('preview', v['path'])
            preview_file = self.find_preview_file(os.path.join(paths.reference_path, preview))
            name = os.path.normpath(os.path.join(paths.reference_path, k)).replace('\\', '/')
            size = int(float(v.get('size', 0)) * 1024 * 1024 * 1024)
            mtime = v.get('date', None)
            _size, _mtime = modelstats.stat_cached(preview_file)
            if mtime is None:
                mtime = _mtime
            else:
                try:
                    mtime = datetime.strptime(mtime, '%Y %B') # 2025 January
                except Exception:
                    mtime = _mtime
            if size == 0:
                size = _size
            if len(v.get("subfolder", "")) > 0:
                path = f'{v.get("path", "")}+{v.get("subfolder", "")}'
            else:
                path = f'{v.get("path", "")}'

            tag = v.get('tags', [])
            if isinstance(tag, list):
                tag = ', '.join(tag)
            if isinstance(tag, list) and len(tag) > 0:
                primary = tag[0].strip()
            elif isinstance(tag, str):
                primary = tag.split(',')[0].strip() if len(tag) > 0 else ''
            else:
                primary = ''
            primary = primary.lower()

            if ('nunchaku' in tag) and (devices.backend != 'cuda' and not shared.cmd_opts.experimental):
                count['hidden'] += 1
                continue
            if primary in count:
                count[primary] += 1
            elif primary != '':
                count[primary] = 1
            else:
                count['base'] += 1

            ready = reference_downloaded(url)
            version = "ready" if ready else "download"
            if 'cloud' in tag :
                version = 'Cloud'
            if not ready and shared.opts.offline_mode:
                count['hidden'] += 1
                continue
            if ready:
                count['ready'] += 1

            model = {
                "type": 'Model',
                "name": name,
                "title": name,
                "filename": url,
                "preview": self.find_preview(os.path.join(paths.reference_path, preview)),
                "local_preview": preview_file,
                "onclick": '"' + html.escape(f"""return selectReference({json.dumps(path)})""") + '"',
                "hash": None,
                "mtime": mtime,
                "size": size,
                "info": {},
                "metadata": {},
                "description": v.get('desc', ''),
                "version": version,
                "tags": v.get('tags', []),
            }
            models.append(model)
        log.debug(f'Networks: type="reference" {count}')
        return models

    def get_version(self, checkpoint, record):
        info = self.find_version(checkpoint, record['info'])
        if 'baseModel' in info:
            version = info.get("baseModel", "")
        elif '_class_name' in record['info']:
            cls = record['info']['_class_name']
            if isinstance(cls, list):
                cls = cls[-1]
            version = cls.replace('Pipeline', '').replace('Image', '').replace('Modular', '')
        else:
            version = ''
        version = version_map.get(version, version)
        if len(version.strip()) == 0: # no match => check if version is part of the key in version_map
            for key in version_map.keys():
                if key.lower() in record['name'].lower():
                    version = version_map[key]
                    break
        if shared.cmd_opts.test:
            if version:
                log.debug(f'Local model: name="{checkpoint.name}" version="{version}"')
            else:
                log.warning(f'Local model: name="{checkpoint.name}" version="{version}"')
                log.warning(f'Local model: checkpoint="{checkpoint}"')
                log.warning(f'Local model: record="{record}"')
        return version

    def create_item(self, name):
        record = None
        try:
            checkpoint: sd_models.CheckpointInfo = sd_models.checkpoints_list.get(name)
            size, mtime = modelstats.stat_cached(checkpoint.filename)
            record = {
                "type": 'Model',
                "name": checkpoint.name,
                "title": checkpoint.title,
                "filename": checkpoint.filename,
                "hash": checkpoint.shorthash,
                "metadata": checkpoint.metadata,
                "onclick": '"' + html.escape(f"""return selectCheckpoint({json.dumps(name)})""") + '"',
                "mtime": mtime,
                "size": size,
            }
            record['info'] = self.find_info(checkpoint.filename)
            record['description'] = self.find_description(checkpoint.filename, record['info'])
            record['version'] = self.get_version(checkpoint, record)
        except Exception as e:
            log.error(f'Networks error: type=model file="{name}" {e}')
            if os.environ.get('SD_EN_DEBUG', None) is not None:
                from modules import errors
                errors.display(e, 'Networks')
        return record

    def list_items(self):
        items = []
        with get_executor(max_workers=shared.max_workers) as executor:
            future_items = {executor.submit(self.create_item, cp): cp for cp in list(sd_models.checkpoints_list.copy())}
            for future in concurrent.futures.as_completed(future_items):
                item = future.result()
                if item is not None:
                    items.append(item)
        items += self.list_reference()
        self.update_all_previews(items)
        return items

    def allowed_directories_for_previews(self):
        return [v for v in [shared.opts.ckpt_dir, paths.reference_path, sd_models.model_path] if v is not None]
