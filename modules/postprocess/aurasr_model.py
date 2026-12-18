import torch
from PIL import Image
from modules import shared, devices
from modules.logger import log
from modules.upscaler import Upscaler, UpscalerData


class UpscalerAuraSR(Upscaler):
    def __init__(self, dirname): # pylint: disable=super-init-not-called
        self.name = "AuraSR"
        self.user_path = dirname
        self.model = None
        self.selected = None
        self.scalers = [
            UpscalerData(name="Aura SR 4x", path="stabilityai/sd-x2-latent-upscaler", upscaler=self, model=None, scale=4),
        ]

    def load_model(self, path: str):
        if self.model is None:
            from modules.postprocess.aurasr_arch import AuraSR
            self.model = AuraSR.from_pretrained("vladmandic/aurasr", use_safetensors=False, local_files_only=shared.opts.offline_mode)
        self.selected = path
        return self.model

    def unload_model(self, path: str):
        if self.model is not None:
            self.model.upsampler.to(devices.cpu)
            self.model = None
            self.selected = None
            devices.torch_gc(force=True)

    def callback(self, _step: int, _timestep: int, _latents: torch.FloatTensor):
        pass

    def do_upscale(self, img: Image.Image, selected_model): # pylint: disable=arguments-differ
        self.load_model(selected_model)
        devices.torch_gc()

        self.model.upsampler.to(devices.device)
        image = self.model.upscale_4x(img)
        self.model.upsampler.to(devices.cpu)

        return image
