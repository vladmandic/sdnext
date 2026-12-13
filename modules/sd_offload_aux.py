import os
import time
import dataclasses
from collections.abc import Callable
import torch
from modules.logger import log
from modules import shared, devices


move_stream = None
debug = os.environ.get('SD_MOVE_DEBUG', None) is not None
verbose = os.environ.get('SD_MOVE_VERBOSE', None) is not None
debug_move = log.trace if debug else lambda *args, **kwargs: None


@dataclasses.dataclass
class AuxModel:
    model: torch.nn.Module | None
    name: str
    size: float  # GB
    offload_callback: Callable[[], None] | None = None
    unload_callback: Callable[[], None] | None = None


aux_models: dict[str, AuxModel] = {}


def register_aux(
    name: str,
    model: torch.nn.Module | None,
    unload_callback: Callable[[], None] | None = None,
    offload_callback: Callable[[], None] | None = None,
) -> None:
    if model is None and unload_callback is None and offload_callback is None:
        return
    size = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**3 if model is not None else 0
    aux_models[name] = AuxModel(model=model, name=name, size=size, offload_callback=offload_callback, unload_callback=unload_callback)
    debug_move(f'Offload: type=aux op=register name={name} size={size:.3f}')


def deregister_aux(name: str) -> None:
    entry = aux_models.pop(name, None)
    if entry:
        debug_move(f'Offload: type=aux op=deregister name={name}')


def _is_on_device(model: torch.nn.Module, device: torch.device) -> bool:
    return all(devices.same_device(tensor.device, device) for tensor in model.parameters()) and all(
        devices.same_device(tensor.device, device) for tensor in model.buffers()
    )


def evict_aux(exclude: str | None = None, reason: str = 'evict') -> None:
    for name, entry in aux_models.items():
        if name == exclude:
            continue
        if entry.model is not None and not _is_on_device(entry.model, devices.cpu):
            _do_move_to_cpu(entry.model, f'aux:{reason}:{name}', entry.size)


def _do_move_to_cpu(model, op_label, size):
    if model is None:
        return
    if shared.opts.diffusers_offload_streams:
        global move_stream  # pylint: disable=global-statement
        if move_stream is None:
            move_stream = devices.create_stream(devices.device)
        with move_stream:
            model.to(devices.cpu)
    else:
        model.to(devices.cpu)
    debug_move(f'Offload: type=aux op={op_label} size={size:.3f}')


def move_aux_to_gpu(name: str) -> float:
    t0 = time.perf_counter()
    entry = aux_models.get(name)
    if entry is None or entry.model is None:
        return 0.0
    if _is_on_device(entry.model, devices.device):
        return 0.0
    # 1. Evict other auxiliary models first
    evict_aux(exclude=name, reason='pre')
    # 2. If balanced offload active, evict diffusers pipeline modules if memory is tight
    if shared.sd_loaded:
        from modules.sd_offload import apply_balanced_offload
        shared.sd_model = apply_balanced_offload(shared.sd_model)
    # 3. Move to GPU (stream + sync)
    if shared.opts.diffusers_offload_streams:
        global move_stream  # pylint: disable=global-statement
        if move_stream is None:
            move_stream = devices.create_stream(devices.device)
        with move_stream:
            entry.model.to(devices.device)
        move_stream.synchronize()
    else:
        entry.model.to(devices.device)
    t1 = time.perf_counter()
    debug_move(f'Offload: type=aux op=to_gpu name={name} size={entry.size:.3f} time={t1-t0:.3f}')
    return t1 - t0


def offload_aux(name: str, force: bool = False) -> float:
    t0 = time.perf_counter()
    if not shared.opts.caption_offload and not force:
        return 0.0
    entry = aux_models.get(name)
    if entry is None:
        return 0.0
    if entry.offload_callback is not None:
        entry.offload_callback()
        t1 = time.perf_counter()
        return t1 - t0
    if entry.model is None:
        return 0.0
    if _is_on_device(entry.model, devices.cpu):
        return 0.0
    _do_move_to_cpu(entry.model, f'post:{name}', entry.size)
    t1 = time.perf_counter()
    return t1 - t0


def offload_aux_all() -> float:
    total_time = 0.0
    for name in list(aux_models.keys()):
        total_time += offload_aux(name, force=True)
    return total_time


def unload_aux(name: str) -> float:
    t0 = time.perf_counter()
    entry = aux_models.get(name)
    if entry is None:
        return 0.0
    model = entry.model
    if entry.unload_callback is not None:
        entry.unload_callback()
    elif model is not None:
        _do_move_to_cpu(model, f'aux:unload:{name}', entry.size)
    entry.model = None
    deregister_aux(name)
    if model is not None:
        del model
        devices.torch_gc(force=True, reason=f'aux-unload:{name}')
    t1 = time.perf_counter()
    return t1 - t0


def unload_aux_all() -> float:
    total_time = 0.0
    for name in list(aux_models.keys()):
        total_time += unload_aux(name)
    return total_time


def get_aux_model(name: str) -> torch.nn.Module | None:
    entry = aux_models.get(name, None)
    if entry is None:
        entry = aux_models.get(name.lower(), None)
    if entry is None:
        # log.warning(f'Model not found: requested="{name}" available={list(aux_models.keys())}')
        return None
    return entry.model
