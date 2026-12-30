import os
from threading import Lock
from secrets import compare_digest
from typing import Optional
from fastapi import FastAPI, APIRouter, Depends, Request, Cookie
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.exceptions import HTTPException
from modules import errors, shared, paths
from modules.logger import log
from modules.api import models, endpoints, script, helpers, server, generate, process, control, video, docs, gpu


errors.install()
auth_map = []


class Api:
    def __init__(self, app: FastAPI, queue_lock: Lock):
        self.credentials = {}
        for auth in (shared.cmd_opts.auth or '').split(","):
            if not auth.strip():
                continue
            if ':' not in auth:
                log.warning("API auth: ignoring malformed entry without separator")
                continue
            user, password = auth.split(":", 1)
            user = user.replace('"', '').strip()
            if len(user) > 0 and len(password.strip()) > 0:
                self.credentials[user] = password.replace('"', '').strip()
        if shared.cmd_opts.auth_file:
            with open(shared.cmd_opts.auth_file, encoding="utf8") as file:
                for i, line in enumerate(file.readlines()):
                    if not line.strip():
                        continue
                    if ':' not in line:
                        log.warning(f"API auth file: ignoring malformed entry without separator: index={i}")
                        continue
                    user, password = line.split(":", 1)
                    user = user.replace('"', '').strip()
                    if len(user) == 0 or len(password.strip()) == 0:
                        log.warning(f"API auth file: ignoring malformed entry: index={i}")
                        continue
                    self.credentials[user] = password.replace('"', '').strip()
        self.router = APIRouter()
        if shared.cmd_opts.docs:
            docs.create_docs(app)
            # docs.create_redocs(app)
        if shared.cmd_opts.listen and not self.credentials:
            log.warning('API server: listening on public address without auth')
        self.app = app
        self.queue_lock = queue_lock
        self.generate = generate.APIGenerate(queue_lock)
        self.process = process.APIProcess(queue_lock)
        self.control = control.APIControl(queue_lock)
        self.video = video.APIVideo(queue_lock)
        # compatibility api
        self.text2imgapi = self.generate.post_text2img
        self.img2imgapi = self.generate.post_img2img

    def register(self):
        # fetch js/css/html
        self.add_api_route("/js", server.get_js, methods=["GET"], auth=False, tags=["Base"])
        self.add_api_route("/html", server.get_html_manifest, methods=["GET"], auth=False, tags=["Base"])
        self.add_api_route("/html/{path:path}", server.get_html, methods=["GET"], auth=False, tags=["Base"])
        self.add_api_route("/manifest", server.get_manifest, methods=["GET"], auth=False, tags=["Base"])
        self.add_api_route("/icon", server.get_icon, methods=["GET"], auth=False, tags=["Base"])

        # server api
        self.add_api_route("/sdapi/v1/motd", server.get_motd, methods=["GET"], response_model=str, tags=["Server"])
        self.add_api_route("/sdapi/v1/log", server.get_log, methods=["GET"], response_model=list[str], tags=["Server"])
        self.add_api_route("/sdapi/v1/log", server.post_log, methods=["POST"], status_code=204, tags=["Server"])
        self.add_api_route("/sdapi/v1/start", self.get_session_start, methods=["GET"], tags=["Server"])
        self.add_api_route("/sdapi/v1/version", server.get_version, methods=["GET"], tags=["Server"])
        self.add_api_route("/sdapi/v1/torch", server.get_torch, methods=["GET"], tags=["Server"])
        self.add_api_route("/sdapi/v1/status", server.get_status, methods=["GET"], response_model=models.ResStatus, tags=["Server"])
        self.add_api_route("/sdapi/v1/platform", server.get_platform, methods=["GET"], tags=["Server"])
        self.add_api_route("/sdapi/v1/progress", server.get_progress, methods=["GET"], response_model=models.ResProgress, tags=["Server"])
        self.add_api_route("/sdapi/v1/interrupt", server.post_interrupt, methods=["POST"], status_code=204, tags=["Server"])
        self.add_api_route("/sdapi/v1/skip", server.post_skip, methods=["POST"], status_code=204, tags=["Server"])
        self.add_api_route("/sdapi/v1/shutdown", server.post_shutdown, methods=["POST"], status_code=204, tags=["Server"])
        self.add_api_route("/sdapi/v1/restart", server.post_restart, methods=["POST"], status_code=204, tags=["Server"])
        self.add_api_route("/sdapi/v1/memory", server.get_memory, methods=["GET"], response_model=models.ResMemory, tags=["Server"])
        self.add_api_route("/sdapi/v1/cmd-flags", server.get_cmd_flags, methods=["GET"], response_model=models.FlagsModel, tags=["Server"])
        self.add_api_route("/sdapi/v1/gpu", gpu.get_gpu, methods=["GET"], tags=["Server"], response_model=list[dict])
        self.add_api_route("/sdapi/v1/gpu-smi", gpu.get_gpu_smi, methods=["GET"], response_model=list[models.ResGPU], tags=["Server"])
        self.add_api_route("/sdapi/v1/history", server.get_history, methods=["GET"], response_model=list[models.ResHistory], tags=["Server"])
        self.add_api_route("/sdapi/v1/storage", server.get_storage, methods=["GET"], response_model=list[models.ResStorage], tags=["Server"])

        # core api using locking
        self.add_api_route("/sdapi/v1/txt2img", self.generate.post_text2img, methods=["POST"], response_model=models.ResTxt2Img, tags=["Generation"])
        self.add_api_route("/sdapi/v1/img2img", self.generate.post_img2img, methods=["POST"], response_model=models.ResImg2Img, tags=["Generation"])
        self.add_api_route("/sdapi/v1/control", self.control.post_control, methods=["POST"], response_model=control.ResControl, tags=["Generation"])
        self.add_api_route("/sdapi/v1/video", self.video.post_video, methods=["POST"], response_model=video.ResVideo, tags=["Generation"])
        self.add_api_route("/sdapi/v1/process", self.process.extras_single_image_api, methods=["POST"], response_model=models.ResProcessImage, tags=["Processing"])
        self.add_api_route("/sdapi/v1/extra-single-image", self.process.extras_single_image_api, methods=["POST"], response_model=models.ResProcessImage, tags=["Processing"])
        self.add_api_route("/sdapi/v1/process-batch", self.process.extras_batch_images_api, methods=["POST"], response_model=models.ResProcessBatch, tags=["Processing"])
        self.add_api_route("/sdapi/v1/extra-batch-images", self.process.extras_batch_images_api, methods=["POST"], response_model=models.ResProcessBatch, tags=["Processing"])
        self.add_api_route("/sdapi/v1/preprocess", self.process.post_preprocess, methods=["POST"], response_model=process.ResPreprocess, tags=["Processing"])
        self.add_api_route("/sdapi/v1/mask", self.process.post_mask, methods=["POST"], response_model=process.ResMask, tags=["Processing"])
        self.add_api_route("/sdapi/v1/detect", self.process.post_detect, methods=["POST"], response_model=process.ResFace, tags=["Processing"])
        self.add_api_route("/sdapi/v1/detail", self.process.post_detail, methods=["POST"], response_model=models.ResDetail, tags=["Processing"])
        self.add_api_route("/sdapi/v1/prompt-enhance", self.process.post_prompt_enhance, methods=["POST"], response_model=models.ResPromptEnhance, tags=["Generation"])

        # api dealing with optional scripts
        self.add_api_route("/sdapi/v1/scripts", script.get_scripts_list, methods=["GET"], response_model=models.ResScripts, tags=["Scripts"])
        self.add_api_route("/sdapi/v1/script-info", script.get_script_info, methods=["GET"], response_model=list[models.ItemScript], tags=["Scripts"])

        # enumerator api
        self.add_api_route("/sdapi/v1/preprocessors", self.process.get_preprocess, methods=["GET"], response_model=list[process.ItemPreprocess], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/masking", self.process.get_mask, methods=["GET"], response_model=process.ItemMask, tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/samplers", endpoints.get_samplers, methods=["GET"], response_model=list[models.ItemSampler], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/schedulers", endpoints.get_schedulers, methods=["GET"], response_model=list[models.ItemScheduler], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/upscalers", endpoints.get_upscalers, methods=["GET"], response_model=list[models.ItemUpscaler], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/sd-models", endpoints.get_sd_models, methods=["GET"], response_model=list[models.ItemModel], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/controlnets", endpoints.get_controlnets, methods=["GET"], response_model=list[str], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/control-models", endpoints.get_control_models, methods=["GET"], response_model=list[str], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/control-modes", endpoints.get_control_modes, methods=["GET"], response_model=dict[str, list[str]], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/face-restorers", endpoints.get_restorers, methods=["GET"], response_model=list[models.ItemDetailer], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/detailers", endpoints.get_detailers, methods=["GET"], response_model=list[models.ItemDetailer], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/prompt-styles", endpoints.get_prompt_styles, methods=["GET"], response_model=list[models.ItemStyle], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/embeddings", endpoints.get_embeddings, methods=["GET"], response_model=models.ResEmbeddings, tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/ip-adapters", endpoints.get_ip_adapters, methods=["GET"], response_model=list[str], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/wildcards", endpoints.get_wildcards, methods=["GET"], response_model=list[dict], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/sd-vae", endpoints.get_sd_vaes, methods=["GET"], response_model=list[models.ItemVae], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/extensions", endpoints.get_extensions_list, methods=["GET"], response_model=list[models.ItemExtension], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/extra-networks", endpoints.get_extra_networks, methods=["GET"], response_model=list[models.ItemExtraNetwork], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/extra-network-detail", endpoints.get_extra_network_detail, methods=["GET"], response_model=models.ItemExtraNetworkFull, tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/extra-network-details", endpoints.get_extra_network_details, methods=["GET"], response_model=models.ResExtraNetworkDetails, tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/unets", endpoints.get_unets, methods=["GET"], response_model=list[models.ItemUNet], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/video/models", self.video.get_video_models, methods=["GET"], response_model=list[video.ItemVideoModel], tags=["Enumerators"])
        self.add_api_route("/sdapi/v1/video/codecs", self.video.get_video_codecs, methods=["GET"], response_model=list[video.ItemVideoCodec], tags=["Enumerators"])

        # functional api
        self.add_api_route("/sdapi/v1/file", endpoints.get_file, methods=["GET"], tags=["Functional"])
        self.add_api_route("/sdapi/v1/video/file", self.video.get_video_file, methods=["GET"], tags=["Functional"])
        self.add_api_route("/sdapi/v1/delete-image", endpoints.delete_image, methods=["DELETE"], tags=["Functional"])
        self.add_api_route("/sdapi/v1/delete-file", endpoints.delete_file, methods=["DELETE"], tags=["Functional"])
        self.add_api_route("/sdapi/v1/png-info", endpoints.get_pnginfo, methods=["GET"], response_model=models.ResImageInfo, tags=["Functional"])
        self.add_api_route("/sdapi/v1/png-info", endpoints.post_pnginfo, methods=["POST"], response_model=models.ResImageInfo, tags=["Functional"])
        self.add_api_route("/sdapi/v1/checkpoint", endpoints.get_checkpoint, methods=["GET"], tags=["Functional"])
        self.add_api_route("/sdapi/v1/checkpoint", endpoints.set_checkpoint, methods=["POST"], response_model=models.ResCheckpoint, tags=["Functional"])
        self.add_api_route("/sdapi/v1/refresh-checkpoints", endpoints.post_refresh_checkpoints, methods=["POST"], status_code=204, tags=["Functional"])
        self.add_api_route("/sdapi/v1/unload-checkpoint", endpoints.post_unload_checkpoint, methods=["POST"], status_code=204, tags=["Functional"])
        self.add_api_route("/sdapi/v1/reload-checkpoint", endpoints.post_reload_checkpoint, methods=["POST"], status_code=204, tags=["Functional"])
        self.add_api_route("/sdapi/v1/lock-checkpoint", endpoints.post_lock_checkpoint, methods=["POST"], status_code=204, tags=["Functional"])
        self.add_api_route("/sdapi/v1/refresh-vae", endpoints.post_refresh_vae, methods=["POST"], status_code=204, tags=["Functional"])
        self.add_api_route("/sdapi/v1/refresh-unets", endpoints.post_refresh_unets, methods=["POST"], status_code=204, tags=["Functional"])
        self.add_api_route("/sdapi/v1/latents", endpoints.get_latent_history, methods=["GET"], response_model=list[str], tags=["Functional"])
        self.add_api_route("/sdapi/v1/latents", endpoints.post_latent_history, methods=["POST"], response_model=int, tags=["Functional"])
        self.add_api_route("/sdapi/v1/modules", endpoints.get_modules, methods=["GET"], tags=["Functional"])
        self.add_api_route("/sdapi/v1/sampler", endpoints.get_sampler, methods=["GET"], response_model=models.ResSampler, tags=["Functional"])
        self.add_api_route("/sdapi/v1/watermark", endpoints.post_watermark, methods=["POST"], tags=["Functional"])
        self.add_api_route("/sdapi/v1/watermark", endpoints.get_watermark, methods=["GET"], tags=["Functional"])

        # options api
        from modules.api import options
        options.register_api(self)

        # caption api
        from modules.api import caption
        caption.register_api(self)

        # lora api
        from modules.api import loras
        loras.register_api(self)

        # autocomplete api
        from modules.api import autocomplete as autocomplete_api
        autocomplete_api.init(getattr(shared.opts, 'autocomplete_dir', '') or os.path.join(paths.models_path, 'autocomplete'))
        autocomplete_api.register_api(self)

        # gallery api
        from modules.api import gallery
        gallery.register_api(self)

        # nudenet api
        from modules.api import nudenet
        nudenet.register_api(self)

        # dlss api
        from modules.api import dlss
        dlss.register_api(self)

        # xyz-grid api
        from modules.api import xyz_grid
        xyz_grid.register_api(self)

        # civitai api
        from modules.civitai import api_civitai
        api_civitai.register_api(self)

        # rembg api
        from modules.rembg import rembg_api
        rembg_api.register_api(self)

        from modules.api import scheduler as scheduler_api
        scheduler_api.register_api(self)

        # framepack api
        from modules.framepack import framepack_api
        framepack_api.register_api(self)

        # chat api
        import modules.chat.api as chat_api
        chat_api.register_api(self, diag=shared.cmd_opts.test)

        # hide trailing-slash duplicates from OpenAPI schema
        from fastapi.routing import APIRoute
        route_paths = {r.path for r in self.app.routes if hasattr(r, 'path')}
        for route in self.app.routes:
            if isinstance(route, APIRoute) and len(route.path) > 1 and route.path.endswith('/') and route.path[:-1] in route_paths:
                route.include_in_schema = False

        # upload api
        from modules.api import upload
        upload.register_api(self)

        # rate limiter
        from modules.api.validate import init_limiter
        init_limiter()


    def add_api_route(self, path: str, fn, auth: bool = True, **kwargs):
        if auth and self.credentials:
            deps = list(kwargs.get('dependencies', []))
            deps.append(Depends(self.auth, use_cache=True))
            kwargs['dependencies'] = deps
        if shared.opts.subpath is not None and len(shared.opts.subpath) > 0:
            self.app.add_api_route(f'{shared.opts.subpath}{path}', endpoint=fn, **kwargs)
        self.app.add_api_route(path, endpoint=fn, **kwargs)

    def add_auth(self, host: str, user: str, method: str):
        msg = f"ip={host} user={user} method={method}"
        if msg in auth_map:
            return
        auth_map.append(msg)
        log.debug(f'Client auth: {msg}')

    def auth(
            self,
            request: Request, # pylint: disable=unused-argument
            credentials: Optional[HTTPBasicCredentials] = Depends(HTTPBasic(auto_error=False)),
            access_token: Optional[str] = Cookie(default=None, alias="access_token"),  # Change alias to your cookie name
            access_token_unsecure: Optional[str] = Cookie(default=None, alias="access-token-unsecure"),
        ):
        if not self.credentials:
            self.add_auth(host=request.client.host, user=credentials.username if credentials else None, method="none")
            return True
        if (credentials is not None) and (credentials.username in self.credentials):
            if compare_digest(credentials.password.encode('utf-8'), self.credentials[credentials.username].encode('utf-8')): # client user + encoded password; str compare_digest rejects non-ascii
                self.add_auth(host=request.client.host, user=credentials.username if credentials else None, method="digest")
                return True
            if hasattr(self.app, 'tokens') and (self.app.tokens is not None): # client sends token as password
                if credentials.password in self.app.tokens.keys():
                    self.add_auth(host=request.client.host, user=credentials.username if credentials else None, method="token")
                    return True
        cookie_token = access_token or access_token_unsecure
        if cookie_token and hasattr(self.app, 'tokens') and (self.app.tokens is not None): # client sets cookie with token
            if cookie_token in self.app.tokens.keys():
                self.add_auth(host=request.client.host, user=None, method="cookie")
                return True
        log.error(f'API authentication: user="{credentials.username if credentials else None}"')
        raise HTTPException(status_code=401, detail="Unauthorized", headers={"WWW-Authenticate": "Basic"})

    def get_session_start(self, req: Request, agent: str | None = None):
        """Log a new browser session with client IP, authenticated user, and user-agent string."""
        token = req.cookies.get("access-token") or req.cookies.get("access-token-unsecure")
        user = self.app.tokens.get(token) if hasattr(self.app, 'tokens') else None
        agent = ' '.join((agent or '').split()) # collapse newlines to keep log lines intact
        log.info(f'Client session: user={user} client={req.client.host} agent={agent}')
        return {}

    def launch(self):
        config = {
            "listen": shared.cmd_opts.listen,
            "port": shared.cmd_opts.port,
            "keyfile": shared.cmd_opts.tls_keyfile,
            "certfile": shared.cmd_opts.tls_certfile,
            "loop": "auto", # auto, asyncio, uvloop
            "http": "auto", # auto, h11, httptools
        }
        from modules.server import UvicornServer
        http_server = UvicornServer(self.app, **config)
        # from modules.server import HypercornServer
        # server = HypercornServer(self.app, **config)
        http_server.start()
        log.info(f'API server: Uvicorn options={config}')
        return http_server


# compatibility items
decode_base64_to_image = helpers.decode_base64_to_image
encode_pil_to_base64 = helpers.encode_pil_to_base64
validate_sampler_name = helpers.validate_sampler_name
