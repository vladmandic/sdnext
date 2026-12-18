import os
import numpy as np
from PIL import Image
from modules.upscaler import Upscaler
from modules.shared import opts, device, log
from modules import devices


class UpscalerRealESRGAN(Upscaler):
    def __init__(self, dirname):
        from modules.postprocess.esrgan_model_arch import RRDBNet
        from modules.postprocess.realesrgan_model_arch import SRVGGNetCompact
        self.name = "RealESRGAN"
        self.user_path = dirname
        super().__init__()
        self.scalers = self.find_scalers()
        self.models = {}
        for scaler in self.scalers:
            if scaler.name == 'RealESRGAN 2x+':
                scaler.model = lambda: RRDBNet(in_nc=12, out_nc=3, nf=64, nb=23, gc=32, upscale=4)
                scaler.scale = 2
            elif scaler.name == 'RealESRGAN 4x+':
                scaler.model = lambda: RRDBNet(in_nc=3, out_nc=3, nf=64, nb=23, gc=32, upscale=4)
                scaler.scale = 4
            elif scaler.name == 'RealESRGAN 4x+ Anime6B':
                scaler.model = lambda: RRDBNet(in_nc=3, out_nc=3, nf=64, nb=6, gc=32, upscale=4)
                scaler.scale = 4
            elif scaler.name == 'RealESRGAN 4x General V3' and SRVGGNetCompact is not None:
                scaler.model = lambda: SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type='prelu')
            elif scaler.name == 'RealESRGAN 4x General WDN V3' and SRVGGNetCompact is not None:
                scaler.model = lambda: SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type='prelu')
            elif scaler.name == 'RealESRGAN 4x AnimeVideo V3' and SRVGGNetCompact is not None:
                scaler.model=lambda: SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4, act_type='prelu')
            # else:
            #     log.error(f"Upscaler unrecognized model: type={self.name} model={scaler.name}")

    def load_model(self, path):
        model = self.find_model(path)
        if (model is None) or (model.model is None) or (not os.path.exists(model.local_data_path)):
            return None
        if self.models.get(model.local_data_path) is not None:
            return self.models[model.local_data_path]
        try:
            from modules.postprocess.realesrgan_model_arch import RealESRGANer
        except Exception as e:
            log.error(f"Error importing Real-ESRGAN: {e}")
            return None
        kwargs = {
            'name': model.name,
            'scale': model.scale,
            'model_path': model.local_data_path,
            'model': model.model(),
            'half': not opts.no_half and not opts.upcast_sampling,
            'tile': opts.upscaler_tile_size,
            'tile_pad': opts.upscaler_tile_overlap,
            'device': device,
        }
        upsampler = RealESRGANer(**kwargs)
        self.models[model.local_data_path] = upsampler
        return upsampler

    def unload_model(self, path):
        model = self.find_model(path, download=False)
        if model is not None:
            upsampler = self.models.pop(model.local_data_path, None)
            if upsampler is not None:
                upsampler.model.to(devices.cpu)
                devices.torch_gc(force=True)

    def do_upscale(self, img, selected_model): # pylint: disable=arguments-differ
        if not self.enable:
            return img
        model = self.find_model(selected_model)
        if (model is None) or (model.model is None) or (not os.path.exists(model.local_data_path)):
            return img
        upsampler = self.load_model(selected_model)
        if upsampler is None:
            return img
        upsampled = upsampler.enhance(np.array(img), outscale=model.scale)[0]

        image = Image.fromarray(upsampled)
        return image
