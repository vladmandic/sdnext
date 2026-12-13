import time
from PIL import Image
from modules.logger import log
from modules.upscaler import Upscaler, UpscalerData


class UpscalerAsymmetricVAE(Upscaler):
    def __init__(self, dirname=None): # pylint: disable=unused-argument
        super().__init__(False)
        self.name = "Asymmetric VAE"
        self.vae = None
        self.selected = None
        self.scalers = [
            UpscalerData("Asymmetric VAE 2x v1", None, self),
            UpscalerData("Asymmetric VAE 2x v2", None, self),
        ]

    def load_model(self, path: str):
        if path is None:
            return None
        if self.vae is not None and path != self.selected:
            self.unload_model(path)
        import diffusers
        from modules import shared, devices
        if self.vae is None:
            repo_id = 'Heasterian/AsymmetricAutoencoderKLUpscaler' if 'v1' in path else 'Heasterian/AsymmetricAutoencoderKLUpscaler_v2'
            self.vae = diffusers.AsymmetricAutoencoderKL.from_pretrained(repo_id, cache_dir=shared.opts.hfcache_dir, local_files_only=shared.opts.offline_mode)
            self.vae.requires_grad_(False)
            self.vae = self.vae.to(device=devices.device, dtype=devices.dtype)
            self.vae.eval()
            self.selected = path
            log.debug(f'Upscaler load: selected="{self.selected}" vae="{repo_id}"')
        return self.vae

    def unload_model(self, _: str):
        from modules import devices
        if self.vae is not None:
            self.vae.to(device=devices.cpu)
            self.vae = None
            self.selected = None
            devices.torch_gc(force=True)

    def do_upscale(self, img: Image.Image, selected_model=None): # pylint: disable=arguments-differ
        if selected_model is None:
            return img
        self.load_model(selected_model)
        from modules import devices
        from modules.image import sharpfin, convert
        t0 = time.time()
        img = sharpfin.resize(img, (8 * (img.width // 8), 8 * (img.height // 8))).convert('RGB')
        tensor = convert.to_tensor(img).unsqueeze(0).to(device=devices.device, dtype=devices.dtype)
        self.vae = self.vae.to(device=devices.device)
        tensor = self.vae(tensor).sample
        upscaled = convert.to_pil(tensor.squeeze().clamp(0.0, 1.0).float().cpu())
        self.vae = self.vae.to(device=devices.cpu)
        t1 = time.time()
        log.debug(f'Upscale: name="{self.selected}" input={img.size} output={upscaled.size} time={t1 - t0:.2f}')
        return upscaled


class UpscalerWanUpscale(Upscaler):
    def __init__(self, dirname=None): # pylint: disable=unused-argument
        super().__init__(False)
        self.name = "WAN Upscale"
        self.vae_encode = None
        self.vae_decode = None
        self.selected = None
        self.scalers = [
            UpscalerData("WAN Asymmetric Upscale 2x", None, self),
        ]

    def load_model(self, path: str):
        if path is None:
            return None
        if self.vae_encode is not None and self.vae_decode is not None and path == self.selected:
            return self.vae_encode, self.vae_decode
        if self.vae_encode is not None or self.vae_decode is not None:
            self.unload_model(path)
        from diffusers import AutoencoderKLWan
        from modules import shared, devices
        repo_encode = 'Qwen/Qwen-Image-Edit-2509'
        repo_decode = 'spacepxl/Wan2.1-VAE-upscale2x'
        self.vae_encode = AutoencoderKLWan.from_pretrained(repo_encode, subfolder='vae', cache_dir=shared.opts.hfcache_dir, local_files_only=shared.opts.offline_mode)
        self.vae_encode.requires_grad_(False)
        self.vae_encode = self.vae_encode.to(device=devices.device, dtype=devices.dtype)
        self.vae_encode.eval()
        self.vae_decode = AutoencoderKLWan.from_pretrained(repo_decode, subfolder="diffusers/Wan2.1_VAE_upscale2x_imageonly_real_v1", cache_dir=shared.opts.hfcache_dir, local_files_only=shared.opts.offline_mode)
        self.vae_decode.requires_grad_(False)
        self.vae_decode = self.vae_decode.to(device=devices.device, dtype=devices.dtype)
        self.vae_decode.eval()
        self.selected = path
        log.debug(f'Upscaler load: selected="{self.selected}" encode="{repo_encode}" decode="{repo_decode}"')
        return self.vae_encode, self.vae_decode

    def unload_model(self, _: str):
        from modules import devices
        if self.vae_encode is None and self.vae_decode is None:
            self.selected = None
            return
        if self.vae_encode is not None:
            self.vae_encode.to(device=devices.cpu)
            self.vae_encode = None
        if self.vae_decode is not None:
            self.vae_decode.to(device=devices.cpu)
            self.vae_decode = None
        self.selected = None
        devices.torch_gc(force=True)

    def do_upscale(self, img: Image.Image, selected_model=None): # pylint: disable=arguments-differ
        if selected_model is None:
            return img
        self.load_model(selected_model)
        import torch.nn.functional as FN
        from modules import devices
        from modules.image import convert

        t0 = time.time()
        self.vae_encode = self.vae_encode.to(device=devices.device)
        tensor = convert.to_tensor(img).unsqueeze(0).unsqueeze(2).to(device=devices.device, dtype=devices.dtype)
        tensor = self.vae_encode.encode(tensor).latent_dist.mode()
        self.vae_encode.to(device=devices.cpu)

        self.vae_decode = self.vae_decode.to(device=devices.device)
        tensor = self.vae_decode.decode(tensor).sample
        tensor = FN.pixel_shuffle(tensor.movedim(2, 1), upscale_factor=2).movedim(1, 2) # pixel shuffle needs [..., C, H, W] format
        self.vae_decode.to(device=devices.cpu)

        upscaled = convert.to_pil(tensor.squeeze().clamp(0.0, 1.0).float().cpu())
        t1 = time.time()
        log.debug(f'Upscale: name="{self.selected}" input={img.size} output={upscaled.size} time={t1 - t0:.2f}')
        return upscaled
