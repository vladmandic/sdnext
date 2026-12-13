import time
import torch
from PIL import Image
from modules import devices, shared
from modules.logger import log
from modules.upscaler import Upscaler, UpscalerData

MODELS_MAP = {
    "KandinskySR 2.0": "kandinskylab/Kandinsky-ImageSR-2.0",
}


class UpscalerKandinskySR(Upscaler):
    def __init__(self, dirname=None):
        self.name = "KandinskySR"
        super().__init__()
        self.scalers = [
            UpscalerData(name=name, path=None, upscaler=self, scale=2)
            for name in MODELS_MAP
        ]
        self.model = None
        self.model_loaded = None
        self.model_offloaded = None

    def load_model(self, path: str):
        model_name = MODELS_MAP.get(path)
        if model_name is None:
            raise ValueError(f'Upscaler: type="{self.name}" unknown model="{path}"')
        if self.model is not None and self.model_loaded == model_name:
            return self.model
        if self.model is not None:
            self.unload_model(path)

        log.debug(f'Upscaler loading: name="{self.name}" model="{model_name}"')
        t0 = time.time()
        from diffusers import AutoencoderKL
        from modules import model_quant
        from modules.kansinskysr.baked_transformer import KandinskyImageSRBakedTransformer3DModel
        from modules.kansinskysr.pipeline import KandinskyImageSRPipeline

        load_args = {
            "cache_dir": shared.opts.hfcache_dir,
            "local_files_only": shared.opts.offline_mode,
            "torch_dtype": torch.bfloat16,
        }
        token = shared.opts.huggingface_token
        if token:
            load_args["token"] = token
        load_args, quant_args = model_quant.get_dit_args(load_args, module="Aux", modules_to_not_convert=["visual_embeddings"])
        transformer = KandinskyImageSRBakedTransformer3DModel.from_pretrained(
            model_name,
            subfolder="transformer",
            **load_args,
            **quant_args,
        )
        vae = AutoencoderKL.from_pretrained(
            model_name,
            subfolder="vae",
            **load_args,
        )
        self.model = KandinskyImageSRPipeline(transformer=transformer, vae=vae)
        self.model_loaded = model_name
        self.model_offloaded = None
        log.info(f'Upscaler loaded: name="{self.name}" model="{model_name}" time={time.time() - t0:.2f}')
        return self.model

    def unload_model(self, _):
        if self.model is None:
            return
        model = self.model
        model.remove_all_hooks()
        model.to(device=devices.cpu)
        self.model = None
        self.model_loaded = None
        self.model_offloaded = None
        devices.torch_gc(force=True)

    def set_offload(self, offload: bool):
        self.validate_device()
        if self.model is None:
            return

        if self.model_offloaded == offload:
            return
        self.model.remove_all_hooks()
        self.model.to(device=devices.cpu)
        if offload and devices.device.type != "cpu":
            self.model.enable_sequential_cpu_offload(device=devices.device)
        elif not offload:
            self.model.to(device=devices.device)
        self.model_offloaded = offload

    def validate_device(self):
        if devices.device.type not in ("cpu", "cuda", "mps"):
            raise RuntimeError(f'Upscaler: type="{self.name}" does not support device="{devices.device.type}"')
        if devices.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError(f'Upscaler: type="{self.name}" requires a CUDA device with bfloat16 support')

    def do_upscale(
        self,
        img: Image.Image,
        selected_model: str,
        creativity: int = 4,
        tile_overlap: float = 0.25,
        offload: bool = True,
    ):
        if not isinstance(img, Image.Image):
            raise TypeError(f'Upscaler: type="{self.name}" expected a PIL image, got {type(img).__name__}')
        self.validate_device()
        model = self.load_model(selected_model)
        self.set_offload(offload)
        factor = 1 if self.scale <= 1 else 2 if self.scale <= 2 else 4
        log.info(
            f'Upscaler: type="{self.name}" model="{selected_model}" scale=x{factor} '
            f'creativity={creativity} overlap={tile_overlap} offload={offload}'
        )
        with devices.inference_context():
            result = model(
                img,
                upscale_factor=factor,
                creativity=creativity,
                overlap=float(tile_overlap),
            )
        if not offload and shared.opts.upscaler_unload:
            model.to(device=devices.cpu)
            self.model_offloaded = None
        return result.images[0]
