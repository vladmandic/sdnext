import os
from fastapi.exceptions import HTTPException
from fastapi.responses import Response
from modules import shared
from modules.logger import log
from modules.api import models, helpers
from modules.image import IMAGE_EXTENSIONS


def _format_tags(raw_tags):
    if isinstance(raw_tags, dict):
        return '|'.join(raw_tags.keys()) if raw_tags else None
    if isinstance(raw_tags, str) and raw_tags:
        return raw_tags
    return None


def get_samplers():
    from modules import sd_samplers_diffusers
    all_samplers = [{'name': 'Default', 'options': {}}] # restores the model's own scheduler; first to match the ui dropdown order
    for k, v in sd_samplers_diffusers.config.items():
        if k in ['All', 'Default', 'Res4Lyf']: # remaining keys are shared config templates, not samplers
            continue
        all_samplers.append({'name': k, 'options': v})
    return all_samplers

def get_sampler():
    """Return the active scheduler's class name and configuration for the currently loaded model."""
    if not shared.sd_loaded or shared.sd_model is None:
        return models.ResSampler()
    if hasattr(shared.sd_model, 'scheduler'):
        scheduler = shared.sd_model.scheduler
        config = {k: v for k, v in scheduler.config.items() if not k.startswith('_')}
        return models.ResSampler(
            name=scheduler.__class__.__name__,
            options=config,
        )
    return models.ResSampler()

def get_sd_vaes():
    """List available VAE models with their filenames."""
    from modules.sd_vae import vae_dict
    return [{"model_name": x, "filename": vae_dict[x]} for x in vae_dict.keys()]

def get_upscalers():
    """List available upscaler models with their names, paths, and scale factors."""
    return [{"name": upscaler.name, "model_name": upscaler.scaler.model_name, "model_path": upscaler.data_path, "model_url": None, "scale": upscaler.scale} for upscaler in shared.sd_upscalers]

def get_sd_models():
    """List all registered checkpoint models with title, filename, type, and hash."""
    from modules import sd_checkpoint
    checkpoints = []
    for v in sd_checkpoint.checkpoints_list.values():
        model = models.ItemModel(title=v.title, model_name=v.name, filename=v.filename, type=v.type, hash=v.shorthash, sha256=v.sha256, config=None)
        checkpoints.append(model)
    return checkpoints

def get_controlnets(model_type: str | None = None):
    """List available ControlNet models. Optionally filter by model type."""
    from modules.control.units.controlnet import api_list_models
    return api_list_models(model_type)

def get_detailers():
    """List available detailer (YOLO) models for face/object detection and inpainting."""
    shared.detailer.enumerate()
    return [{"name": k, "path": v} for k, v in shared.detailer.list.items()]

get_restorers = get_detailers  # legacy alias for /sdapi/v1/face-restorers

def get_ip_adapters():
    """
    List available IP-Adapter models.
    Returns adapter names that can be used for image-prompt conditioning during generation.
    """
    from modules import ipadapter
    return ipadapter.get_adapters()

def get_prompt_styles():
    """List all saved prompt styles with their prompt, negative prompt, and preview."""
    return [{ 'name': v.name, 'prompt': v.prompt, 'negative_prompt': v.negative_prompt, 'extra': v.extra, 'filename': v.filename, 'preview': v.preview} for v in shared.prompt_styles.styles.values()]

def get_unets():
    """List available UNet models with their names and filenames."""
    from modules.sd_unet import unet_dict
    return [{"name": k, "filename": v} for k, v in unet_dict.items()]

def get_embeddings():
    """List loaded and skipped textual-inversion embeddings for the current model."""
    db = getattr(shared.sd_model, 'embedding_db', None) if shared.sd_loaded else None
    if db is None:
        return models.ResEmbeddings(loaded=[], skipped=[])
    return models.ResEmbeddings(loaded=list(db.word_embeddings.keys()), skipped=list(db.skipped_embeddings.keys()))

def get_wildcards():
    """List wildcard basenames (relative path with `.txt` stripped) from the configured wildcards directory."""
    from modules import ui_extra_networks_wildcards
    return [{"name": n} for n in ui_extra_networks_wildcards.list_wildcard_names()]

def get_extra_networks(page: str | None = None, name: str | None = None, filename: str | None = None, title: str | None = None, fullname: str | None = None, hash: str | None = None): # pylint: disable=redefined-builtin
    """List extra networks (LoRA, checkpoints, embeddings, etc.) with optional filtering by page, name, filename, title, fullname, or hash."""
    res = []
    for pg in shared.extra_networks:
        if page is not None and pg.name != page.lower():
            continue
        for item in pg.items:
            if name is not None and item.get('name', '') != name:
                continue
            if title is not None and item.get('title', '') != title:
                continue
            if filename is not None and item.get('filename', '') != filename:
                continue
            if fullname is not None and item.get('fullname', '') != fullname:
                continue
            if hash is not None and (item.get('shorthash', None) or item.get('hash')) != hash:
                continue
            res.append({
                'name': item.get('name', ''),
                'type': pg.name,
                'title': item.get('title', None),
                'fullname': item.get('fullname', None),
                'filename': item.get('filename', None),
                'hash': item.get('shorthash', None) or item.get('hash'),
                "preview": item.get('preview', None),
                "version": item.get('version', None),
                "tags": _format_tags(item.get('tags', None)),
            })
    return res

def get_extra_network_detail(page: str, name: str):
    """
    Get detailed metadata for a single extra network item.

    Returns name, filename, hash, alias, file size, modification time, version, tags,
    description, and embedded info dict for the item matching ``page`` and ``name``.
    """
    from datetime import datetime
    for pg in shared.extra_networks:
        if pg.name.lower() != page.lower():
            continue
        for item in pg.items:
            if item.get('name', '').lower() != name.lower():
                continue
            mtime = item.get('mtime', None)
            if isinstance(mtime, datetime):
                mtime = mtime.isoformat()
            elif mtime is not None:
                mtime = str(mtime)
            return {
                'name': item.get('name', ''),
                'type': pg.name,
                'title': item.get('title', None),
                'fullname': item.get('fullname', None),
                'filename': item.get('filename', None),
                'hash': item.get('shorthash', None) or item.get('hash'),
                'preview': item.get('preview', None),
                'alias': item.get('alias', None),
                'size': item.get('size', None),
                'mtime': mtime,
                'version': item.get('version', None),
                'tags': _format_tags(item.get('tags', None)),
                'description': item.get('description', None),
                'info': item.get('info', None) if isinstance(item.get('info'), dict) else None,
            }
    raise HTTPException(status_code=404, detail=f"Extra network '{name}' not found on page '{page}'")

def get_extra_network_details(page: str | None = None, name: str | None = None, filename: str | None = None, title: str | None = None, fullname: str | None = None, hash: str | None = None, offset: int = 0, limit: int = 50): # pylint: disable=redefined-builtin
    """Batch-fetch full detail for extra network items with optional filtering and pagination."""
    from datetime import datetime
    matched = []
    for pg in shared.extra_networks:
        if page is not None and pg.name != page.lower():
            continue
        for item in pg.items:
            if name is not None and item.get('name', '') != name:
                continue
            if title is not None and item.get('title', '') != title:
                continue
            if filename is not None and item.get('filename', '') != filename:
                continue
            if fullname is not None and item.get('fullname', '') != fullname:
                continue
            if hash is not None and (item.get('shorthash', None) or item.get('hash')) != hash:
                continue
            mtime = item.get('mtime', None)
            if isinstance(mtime, datetime):
                mtime = mtime.isoformat()
            elif mtime is not None:
                mtime = str(mtime)
            matched.append({
                'name': item.get('name', ''),
                'type': pg.name,
                'title': item.get('title', None),
                'fullname': item.get('fullname', None),
                'filename': item.get('filename', None),
                'hash': item.get('shorthash', None) or item.get('hash'),
                'preview': item.get('preview', None),
                'alias': item.get('alias', None),
                'size': item.get('size', None),
                'mtime': mtime,
                'version': item.get('version', None),
                'tags': _format_tags(item.get('tags', None)),
                'description': item.get('description', None),
                'info': item.get('info', None) if isinstance(item.get('info'), dict) else None,
            })
    total = len(matched)
    return {
        'items': matched[offset:offset + limit],
        'total': total,
        'offset': offset,
        'limit': limit,
    }

def get_schedulers():
    """List all available schedulers with their class names and options."""
    from modules import sd_samplers_diffusers
    return [
        {
            'name': scheduler.name,
            'cls': scheduler.constructor.__name__,
            'options': scheduler.options,
        }
        for scheduler in sd_samplers_diffusers.samplers_data_diffusers if scheduler.constructor is not None
    ]

def post_unload_checkpoint():
    """Unload the current model and refiner from memory to free VRAM."""
    from modules import sd_models
    sd_models.unload_model_weights(op='model')
    sd_models.unload_model_weights(op='refiner')
    return Response(status_code=204)

def post_reload_checkpoint(force:bool=False):
    """Reload the selected checkpoint. Set ``force=True`` to unload first and do a clean reload."""
    from modules import sd_models
    if force:
        sd_models.unload_model_weights(op='model')
    sd_models.reload_model_weights()
    return Response(status_code=204)

def post_lock_checkpoint(lock:bool=False):
    """Lock or unlock the current model to prevent automatic model swaps."""
    from modules import modeldata
    modeldata.model_data.locked = lock
    return Response(status_code=204)

def post_refresh_unets():
    """Rescan UNet directories and update the available UNet list."""
    import modules.sd_unet
    modules.sd_unet.refresh_unet_list()
    return Response(status_code=204)

def get_checkpoint():
    """Return information about the currently loaded checkpoint including type, class, title, and hash."""
    if not shared.sd_loaded or shared.sd_model is None:
        checkpoint = {
            'type': None,
            'class': None,
        }
    else:
        checkpoint = {
            'type': shared.sd_model_type,
            'class': shared.sd_model.__class__.__name__,
        }
        if hasattr(shared.sd_model, 'sd_model_checkpoint'):
            checkpoint['checkpoint'] = shared.sd_model.sd_model_checkpoint
        if hasattr(shared.sd_model, 'sd_checkpoint_info'):
            checkpoint['title'] = shared.sd_model.sd_checkpoint_info.title
            checkpoint['name'] = shared.sd_model.sd_checkpoint_info.name
            checkpoint['filename'] = shared.sd_model.sd_checkpoint_info.filename
            checkpoint['hash'] = shared.sd_model.sd_checkpoint_info.shorthash
    return checkpoint

def set_checkpoint(req: models.ReqCheckpoint | None = None, sd_model_checkpoint: str | None = None, dtype: str | None = None, force: bool = False):
    """Load a checkpoint by name.

    Accepts a JSON body ({'model_name': ...} or the A1111-style {'sd_model_checkpoint': ...})
    or legacy query parameters; body values take precedence over query values.
    """
    from modules import sd_checkpoint, sd_models, devices
    name = (req.model_name if req else None) or (req.sd_model_checkpoint if req else None) or sd_model_checkpoint
    dtype = dtype or (req.dtype if req else None)
    force = bool(force or (req.force if req else False))
    if not name:
        raise HTTPException(status_code=400, detail="No checkpoint name provided")
    info = None
    if name != 'None' and not shared.cmd_opts.freeze: # frozen settings keep the configured checkpoint
        info = sd_checkpoint.select_checkpoint(sd_model_checkpoint=name)
        if info is None: # unknown name: keep the loaded model and the setting
            return models.ResCheckpoint(ok=False)
    if force:
        sd_models.unload_model_weights(op='model')
    if dtype is not None:
        shared.opts.cuda_dtype = dtype
        devices.set_dtype()
    shared.opts.sd_model_checkpoint = name
    model = sd_models.reload_model_weights(info=info)
    return models.ResCheckpoint(ok=model is not None)

def post_refresh_checkpoints():
    """Rescan checkpoint directories and update the available models list."""
    shared.refresh_checkpoints()
    return Response(status_code=204)

def post_refresh_vae():
    """Rescan VAE directories and update the available VAE list."""
    shared.refresh_vaes()
    return Response(status_code=204)

def get_modules():
    """Analyze the loaded model and return its sub-module breakdown with device, dtype, and parameter info."""
    from modules import modelstats
    model = modelstats.analyze()
    if model is None:
        return {}
    model_obj = {
        'model': model.name,
        'type': model.type,
        'class': model.cls,
        'size': model.size,
        'mtime': str(model.mtime),
        'modules': []
    }
    for m in model.modules:
        model_obj['modules'].append({
            'class': m.cls,
            'params': m.params,
            'modules': m.modules,
            'quant': m.quant,
            'device': str(m.device),
            'dtype': str(m.dtype)
        })
    return model_obj

def get_extensions_list():
    """List installed extensions with their remote URLs, branches, versions, and enabled status."""
    from modules import extensions
    extensions.list_extensions()
    ext_list = []
    for ext in extensions.extensions:
        ext: extensions.Extension
        ext.read_info()
        if ext.remote is not None:
            ext_list.append({
                "name": ext.name,
                "remote": ext.remote,
                "branch": ext.branch,
                "commit_hash":ext.commit_hash,
                "commit_date":ext.commit_date,
                "version":ext.version,
                "enabled":ext.enabled
            })
    return ext_list

def get_file(file: str):
    from starlette.responses import FileResponse
    fn = helpers.validate_path(file)
    if os.path.abspath(fn) == os.path.abspath(shared.secrets_filename): # secrets file holds provider tokens, never served raw
        raise HTTPException(status_code=403, detail=f"file not allowed: {os.path.basename(fn)}")
    return FileResponse(fn, media_type='application/octet-stream', filename=fn)


def delete_file(file: str):
    fn = helpers.validate_path(file, allowed_folder=True)
    try:
        if os.path.isdir(fn):
            import shutil
            shutil.rmtree(fn)
            from modules.sd_hijack_hfhub import prune_hf_cache
            prune_result = prune_hf_cache()
            log.warning(f'Delete: folder="{fn}" prune="{prune_result}"')
        else:
            log.warning(f'Delete: file="{fn}"')
            os.remove(fn)
        return {"deleted": f"{fn}"}
    except Exception as e:
        log.error(f'Delete: file="{fn}" error: {e}')
        raise HTTPException(status_code=500, detail=f"error deleting file {fn}: {str(e)}") from e

def delete_image(file: str):
    fn = helpers.validate_path(file)
    if os.path.splitext(fn)[1].lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=403, detail=f"file {fn}: not an image file")
    try:
        os.remove(fn)
        log.warning(f'Delete: image="{fn}"')
        return {"deleted": f"{fn}"}
    except Exception as e:
        log.error(f'Delete: image="{fn}" error: {e}')
        raise HTTPException(status_code=500, detail=f"error deleting image {fn}: {str(e)}") from e

def get_pnginfo(file: str):
    """Extract generation parameters from a image file path. Returns raw info string and parsed parameters dict."""
    from PIL import Image
    from modules import images, infotext
    fn = helpers.validate_path(file)
    if os.path.splitext(fn)[1].lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=403, detail=f"file {fn}: not an image file")
    image = None
    try:
        image = Image.open(fn)
        image.load()
    except Exception as e:
        raise HTTPException(status_code=403, detail=f"file {fn}: not an image file") from e
    if image is None:
        raise HTTPException(status_code=403, detail=f"file {fn}: not an image file")
    geninfo, items = images.read_info_from_image(image)
    if geninfo is None:
        geninfo = ""
    params = infotext.parse(geninfo)
    return models.ResImageInfo(info=geninfo, items=items, parameters=params)

def post_pnginfo(req: models.ReqImageInfo):
    """Extract generation parameters from a PNG image's metadata. Returns raw info string and parsed parameters dict."""
    from modules import images, script_callbacks, infotext
    if not req.image.strip():
        return models.ResImageInfo(info="", items={}, parameters={})
    image = helpers.decode_base64_to_image(req.image.strip(), convert=False)
    if image is None:
        return models.ResImageInfo(info="", items={}, parameters={})
    geninfo, items = images.read_info_from_image(image)
    if geninfo is None:
        geninfo = ""
    params = infotext.parse(geninfo)
    script_callbacks.infotext_pasted_callback(geninfo, params)
    return models.ResImageInfo(info=geninfo, items=items, parameters=params)

def get_control_models(unit_type: str = "controlnet"):
    """
    List available models for a control unit type.

    Returns model names for the specified ``unit_type``: ``controlnet`` (default),
    ``t2i`` / ``t2i adapter``, ``xs``, ``lite``, or ``reference``.
    """
    if unit_type == "controlnet":
        from modules.control.units.controlnet import api_list_models
        return api_list_models()
    if unit_type in ("t2i", "t2i adapter"):
        from modules.control.units.t2iadapter import list_models
        result = list_models()
        return list(result) if isinstance(result, dict) else result
    if unit_type == "xs":
        from modules.control.units.xs import list_models
        result = list_models()
        return list(result) if isinstance(result, dict) else result
    if unit_type == "lite":
        from modules.control.units.lite import list_models
        result = list_models()
        return list(result) if isinstance(result, dict) else result
    if unit_type == "reference":
        from modules.control.units.reference import list_models
        return list_models()
    return []

def get_control_modes():
    """
    List mode choices for control models that support modes.

    Returns a mapping of model name to available mode choices (e.g., canny, depth, pose).
    Only models with non-default mode options are included.
    """
    from modules.control.unit import Unit
    u = Unit.__new__(Unit)
    u.model_name = None
    u.choices = ['default']
    from modules.control.units import controlnet
    result = {}
    for models_dict in [controlnet.predefined_sd15, controlnet.predefined_sdxl, controlnet.predefined_f1, controlnet.predefined_sd3, getattr(controlnet, 'predefined_qwen', {})]:
        for name in models_dict:
            u.update_choices(name)
            if u.choices != ['default']:
                result[name] = list(u.choices)
    return result

def get_latent_history():
    """List available latent history entries by name."""
    return shared.history.list

def post_latent_history(req: models.ReqLatentHistory):
    """Select a latent history entry by name. Returns the index of the selected entry."""
    index = shared.history.find(req.name)
    if index < 0:
        raise HTTPException(status_code=404, detail=f"Latent '{req.name}' not found")
    shared.history.index = index
    return index

def post_watermark(req: models.ReqWatermark):
    """Apply a watermark to an image or visible image watermark to a video."""
    from modules.image import watermark
    return watermark.post_watermark(
        image=req.image,
        video=req.video,
        video_format=req.video_format,
        wm_text=req.wm_text,
        wm_image=req.wm_image,
        position=req.position,
        fmt=req.image_format,
        mask=req.mask,
        scale=req.scale,
        opacity=req.opacity,
        pad=req.pad,
        verify=req.verify,
        quiet=True,
    )

def get_watermark(req: models.ReqWatermark):
    """Retrieve the watermark from an image."""
    if req.image is None or req.video is not None:
        raise HTTPException(status_code=400, detail="An image is required")
    from modules.image import watermark
    return watermark.get_watermark(
        image=req.image,
        wm_text=req.wm_text,
        quiet=True,
    )
