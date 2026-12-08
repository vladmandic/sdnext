"""Torch Tweak model compile backend for Intel GPUs.

Torch Tweak tunes every new input shape of a module on its first call: it measures XPU graphs, Torch Inductor,
OpenVINO and eager on that shape and keeps the fastest. Later calls with the shape run the selected backend.
The selection is saved under the Torch Tweak cache directory, keyed by the weights, so a restart skips tuning.

Backends serve the weights and the forward they were built on. Changes made without new weights, such as FreeU,
HiDiffusion or a PEFT adapter scale, are not seen by a tuned shape.
"""

import functools
import weakref
import torch
from modules.logger import log


_states = weakref.WeakSet()


class _ClassForward(torch.nn.Module):
    """Calls the forward of the module's class, bypassing the patched forward of the instance."""

    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return type(self.module).forward(self.module, *args, **kwargs)


class TorchTweakState:
    """Serves the calls of one module through Torch Tweak once every weight of the module is on the XPU.

    Calls before that, and calls while offloading moved weights away, run the module unchanged.
    """

    def __init__(self, module: torch.nn.Module, name: str):
        self.module = module
        self.name = name
        self.tuned = None
        self.weights = None

    def reset(self):
        if self.tuned is not None:
            self.tuned.reset()
        self.weights = None

    def __call__(self, original_forward, *args, **kwargs):
        tensors = [*self.module.parameters(), *self.module.buffers()]
        if not tensors or any(t.device.type != "xpu" for t in tensors):
            if self.weights is not None:
                log.debug(f"Model compile: task=torch-tweak component={self.name} weights left the device")
                self.reset()
            return original_forward(*args, **kwargs)
        if self.tuned is None:
            from torch_tweak.torch import OnlineTunedModule
            self.tuned = OnlineTunedModule(_ClassForward(self.module), name=self.name)
            log.info(f"Model compile: task=torch-tweak component={self.name}")
        weights = tuple(t.data_ptr() for t in tensors)
        if self.weights is not None and self.weights != weights:
            log.debug(f"Model compile: task=torch-tweak component={self.name} weights moved, tuning again")
            self.reset()
        self.weights = weights
        return self.tuned(*args, **kwargs)


def tweak_module(module, name: str):
    """Serves the forward of `module` through Torch Tweak in place and returns `module`.

    Accelerate offload hooks move the weights in the forward of the instance and call `_old_forward` after that,
    so the hooked forward stays outside.
    """
    if not isinstance(module, torch.nn.Module) or "_torch_tweak" in module.__dict__:
        return module
    state = TorchTweakState(module, name)
    attribute = "_old_forward" if "_old_forward" in module.__dict__ else "forward"
    original_forward = getattr(module, attribute)

    @functools.wraps(original_forward)
    def forward(*args, **kwargs):
        return state(original_forward, *args, **kwargs)

    setattr(module, attribute, forward)
    module._torch_tweak = state # pylint: disable=protected-access
    _states.add(state)
    return module


def _keep_bfloat16_vae(vae):
    from modules import shared
    if getattr(vae, "dtype", None) != torch.bfloat16 or not getattr(vae.config, "force_upcast", False):
        return
    if shared.opts.diffusers_vae_upcast == 'true':
        log.warning('Model compile: task=torch-tweak vae upcast=true replaces the decoder weights on every image, and Torch Tweak tunes the decoder again for each')
        return
    # The float32 upcast before every decode replaces the weights, and the decoder would be tuned again for every image.
    # bfloat16 has the exponent range of float32, so the upcast does not prevent the overflow it exists for.
    vae.register_to_config(force_upcast=False)
    log.info('Model compile: task=torch-tweak vae dtype=bfloat16 upcast=False')


def torch_tweak_available() -> bool:
    try:
        import torch_tweak.torch # pylint: disable=unused-import
    except Exception as e:
        log.warning(f'Model compile: task=torch-tweak not installed: {e}. Install with: pip install "torch-tweak>=0.5.1"')
        return False
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        log.warning('Model compile: task=torch-tweak requires an Intel GPU')
        return False
    return True


def compile_torch_tweak(sd_model, options, apply_to_components: bool, offload_mode: str):
    if not torch_tweak_available():
        return sd_model
    if offload_mode != 'none':
        # Each move of the weights rebuilds the tuned backends, which costs more than the backends save.
        log.warning(f'Model compile: task=torch-tweak skipped: offload={offload_mode} moves the weights between images. Set model offload mode to none and reload the model, for a model that fits in VRAM')
        return sd_model
    prefix = f"sdnext-{sd_model.__class__.__name__}"
    if not apply_to_components:
        if hasattr(sd_model, "decoder") and hasattr(sd_model, "encoder"):
            _keep_bfloat16_vae(sd_model)
            tweak_module(sd_model.decoder, f"{prefix}-decoder")
            tweak_module(sd_model.encoder, f"{prefix}-encoder")
            return sd_model
        return tweak_module(sd_model, prefix)

    from modules.sd_models_utils import apply_function_to_model
    if "VAE" in options and getattr(sd_model, "vae", None) is not None:
        _keep_bfloat16_vae(sd_model.vae)
    return apply_function_to_model(sd_model, lambda model, op=None, sd_model=None: tweak_module(model, f"{prefix}-{op}"), options, op="compile")


def reset_torch_tweak():
    """Drops the tuned backends of every module, for example after LoRA weights were merged in place."""
    for state in list(_states):
        state.reset()
