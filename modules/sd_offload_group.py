import time
import types
import functools
import itertools
import torch
import accelerate.hooks
import accelerate.utils
import accelerate.utils.modeling
from modules.logger import log
from modules import shared, devices, sd_models
from modules.timer import process as process_timer
from modules.sd_offload_utils import get_pipe_variants, get_module_names, get_module_size, set_accelerate, offload_excluded, report_model_stats
import modules.sd_offload_state as s


def group_offload_config(main: bool) -> dict:
    """Effective group offload settings for one component. Components that run once per
    generation take the leaf no-stream policy regardless of the main settings, so their
    weights are never held in pinned host memory."""
    stream = shared.opts.group_offload_stream if main else False
    blocks = max(1, int(shared.opts.group_offload_blocks))
    if stream and blocks != 1:
        blocks = 1 # streamed prefetch supports one block per group; upstream clamps with a warning otherwise
    return {
        'offload_type': shared.opts.group_offload_type if main else 'leaf_level',
        'num_blocks_per_group': blocks,
        'non_blocking': shared.opts.diffusers_offload_nonblocking,
        'use_stream': stream,
        'record_stream': shared.opts.group_offload_record and stream, # record without streams is rejected upstream
        'low_cpu_mem_usage': stream and not shared.opts.group_offload_pin,
    }


def group_tensors(group) -> list:
    """Every parameter and buffer a diffusers group moves, read at call time so a tensor replaced while offloaded is seen."""
    tensors = []
    for module in group.modules:
        tensors.extend(module.parameters())
        tensors.extend(module.buffers())
    tensors.extend(group.parameters)
    tensors.extend(group.buffers)
    return tensors


def loaded_tensors(tensors) -> dict:
    """The cpu tensors held right now, keyed by parameter, to hand back on offload in place of a fresh copy."""
    return {t: t.data for t in tensors if t.data.device.type == 'cpu'}


def restore_tensors(tensors, loaded: dict | None, non_blocking: bool = False):
    """Return tensors to cpu: the tensor each was onloaded from where known, a copy otherwise."""
    for t in tensors:
        if t.data.device.type == 'cpu':
            continue
        source = loaded.get(t) if loaded else None
        t.data = source if source is not None else t.data.to(devices.cpu, non_blocking=non_blocking)


def onload_remember(group):
    group.sdnext_loaded = loaded_tensors(group_tensors(group))
    group.sdnext_onload()


def offload_restore(group):
    restore_tensors(group_tensors(group), getattr(group, 'sdnext_loaded', None))
    group.sdnext_loaded = None # a record lives from one onload to its offload


def keep_loaded_tensors(module) -> int:
    """Groups on the no-stream path copy their weights to fresh cpu memory on every offload; record the cpu
    tensors at onload and hand them back at offload instead. Returns the number of groups patched."""
    from diffusers.hooks.group_offloading import _GROUP_OFFLOADING
    count = 0
    for sub in module.modules():
        registry = getattr(sub, '_diffusers_hook', None)
        hook = registry.get_hook(_GROUP_OFFLOADING) if registry is not None else None
        group = getattr(hook, 'group', None)
        if group is None or group.stream is not None or getattr(group, 'offload_to_disk_path', None) or hasattr(group, 'sdnext_onload'):
            continue
        group.sdnext_onload = group._onload_from_memory # pylint: disable=protected-access
        group._onload_from_memory = types.MethodType(onload_remember, group) # pylint: disable=protected-access
        group._offload_to_memory = types.MethodType(offload_restore, group) # pylint: disable=protected-access
        count += 1
    return count


def no_split_units(module: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
    """Outermost submodules whose class the model lists in transformers `_no_split_modules`."""
    classes = set()
    for sub in module.modules():
        classes.update(getattr(sub, '_no_split_modules', None) or [])
    units = []
    for name, sub in module.named_modules():
        if name and type(sub).__name__ in classes and not any(name.startswith(f'{outer}.') for outer, _unit in units):
            units.append((name, sub))
    return units


def group_no_split_units(module: torch.nn.Module) -> int:
    """Leaf groups split the units a transformers model declares no-split, and unit code may read a child's weight
    without calling the child. Regroup each unit to onload whole on its own forward; leaves outside the units keep
    their groups. Returns the number of units regrouped."""
    from diffusers.hooks.group_offloading import _GROUP_OFFLOADING, _LAYER_EXECUTION_TRACKER, _LAZY_PREFETCH_GROUP_OFFLOADING, GroupOffloadingHook, LazyPrefetchGroupOffloadingHook, ModuleGroup
    from diffusers.hooks.hooks import HookRegistry
    count = 0
    for name, unit in no_split_units(module):
        hooks = [sub._diffusers_hook.get_hook(_GROUP_OFFLOADING) for sub in unit.modules() if getattr(sub, '_diffusers_hook', None) is not None] # pylint: disable=protected-access
        config = next((hook.config for hook in hooks if hook is not None), None)
        if config is None:
            continue
        registry = HookRegistry.check_if_exists_or_initialize(unit)
        registry.remove_hook(_GROUP_OFFLOADING, recurse=True)
        group = ModuleGroup(modules=[unit], offload_device=config.offload_device, onload_device=config.onload_device, offload_leader=unit, onload_leader=unit,
                            non_blocking=config.non_blocking, stream=config.stream, record_stream=config.record_stream, low_cpu_mem_usage=config.low_cpu_mem_usage, group_id=name)
        registry.register_hook(GroupOffloadingHook(group, config=config), _GROUP_OFFLOADING)
        count += 1
    root = HookRegistry.check_if_exists_or_initialize(module)
    if count and root.get_hook(_LAZY_PREFETCH_GROUP_OFFLOADING) is not None: # the stream prefetch tracer registered on the leaf groups at apply time
        root.remove_hook(_LAZY_PREFETCH_GROUP_OFFLOADING, recurse=False)
        root.remove_hook(_LAYER_EXECUTION_TRACKER, recurse=True)
        root.register_hook(LazyPrefetchGroupOffloadingHook(), _LAZY_PREFETCH_GROUP_OFFLOADING)
    return count


def remove_group_offload_component(module) -> bool:
    if getattr(module, 'sdnext_group_offload_sig', None) is None:
        module = getattr(module, 'model', None) # wrapper components carry the hooks on the inner model
        if module is None or getattr(module, 'sdnext_group_offload_sig', None) is None:
            return False
    from diffusers.hooks.group_offloading import _GROUP_OFFLOADING, _LAYER_EXECUTION_TRACKER, _LAZY_PREFETCH_GROUP_OFFLOADING
    from diffusers.hooks.hooks import HookRegistry
    registry = HookRegistry.check_if_exists_or_initialize(module)
    registry.remove_hook(_GROUP_OFFLOADING, recurse=True)
    registry.remove_hook(_LAYER_EXECUTION_TRACKER, recurse=True)
    registry.remove_hook(_LAZY_PREFETCH_GROUP_OFFLOADING, recurse=True)
    bridge = getattr(module, 'sdnext_first_block_bridge', None)
    if bridge is not None:
        bridge.remove()
        module.sdnext_first_block_bridge = None
    module.sdnext_group_offload_sig = None
    return True


def remove_group_offload(sd_model):
    offload_ondemand(sd_model, reason='remove') # a call that raised after its entry hook leaves the module onloaded; its record holds the old parameters through a meta move
    removed = []
    for pipe in get_pipe_variants(sd_model):
        for module_name in get_module_names(pipe):
            module = getattr(pipe, module_name, None)
            if not isinstance(module, torch.nn.Module):
                continue
            module.sdnext_idle_offload = None
            if remove_group_offload_component(module):
                removed.append(module_name)
            if getattr(module, 'sdnext_ondemand', False):
                module.sdnext_ondemand = False
                module.sdnext_loaded = None
                if hasattr(module, '_hf_hook'):
                    accelerate.hooks.remove_hook_from_module(module, recurse=True)
                removed.append(f'{module_name}:ondemand')
        if getattr(pipe, 'sdnext_ondemand_modules', None):
            pipe.sdnext_ondemand_modules = []
    if removed:
        log.debug(f'Offload: type=group op=remove modules={removed}')


def bridge_first_block(module) -> bool:
    """TeaCache calls transformer_blocks[0].norm1 from the denoiser's own forward, outside the block forward that block
    level groups onload on, while the block's weights are still on cpu or mid-copy on the prefetch stream. Onload or wait
    for the first block's group on that call; inside the block forward the group is already in place."""
    from diffusers.hooks.group_offloading import _GROUP_OFFLOADING
    blocks = getattr(module, 'transformer_blocks', None)
    if not isinstance(blocks, torch.nn.ModuleList) or len(blocks) == 0:
        return False
    norm = getattr(blocks[0], 'norm1', None)
    registry = getattr(blocks[0], '_diffusers_hook', None)
    hook = registry.get_hook(_GROUP_OFFLOADING) if registry is not None else None
    if not isinstance(norm, torch.nn.Module) or hook is None:
        return False
    group = hook.group

    @torch.compiler.disable()
    def onload_first_block(norm_module, _args):
        if not getattr(module, 'enable_teacache', False):
            return
        param = next(norm_module.parameters(), None)
        if param is not None and not devices.same_device(param.device, group.onload_device):
            group.onload_()
        if group.stream is not None:
            group.stream.synchronize()

    module.sdnext_first_block_bridge = norm.register_forward_pre_hook(onload_first_block)
    return True


def apply_group_offload_component(module, module_name: str, main: bool) -> bool:
    """Apply group offload to one component. Re-application with unchanged settings is a no-op:
    the hooks silently keep their original config when re-applied and raise before the first
    forward, so a changed config must remove the old hooks first."""
    import transformers
    from diffusers.hooks import apply_group_offloading
    cfg = group_offload_config(main)
    if cfg['use_stream'] and not cfg['low_cpu_mem_usage']:
        size_gb, _params = get_module_size(module)
        pin_ok = getattr(module, 'sdnext_group_offload_pin', None)
        decide = pin_ok is None
        if decide: # decide once per module: a granted pin moves the weights into locked memory, so re-reading available on the next apply would see it lower by the pinned size and revoke its own grant
            from modules import memstats
            avail_gb = memstats.ram_stats().get('avail', 0)
            reserve_gb = max(8.0, 0.25 * shared.cpu_memory) # pinned pages cannot be reclaimed or swapped, so a quarter of the machine, floored at 8 GB, stays pageable for the process and page cache
            limit_gb = (avail_gb - reserve_gb) if avail_gb > 0 else (0.5 * shared.cpu_memory) # budget from memory free right now; total-derived ceiling only when psutil cannot say
            pin_ok = size_gb <= limit_gb
            module.sdnext_group_offload_pin = pin_ok
            module.sdnext_group_offload_pin_limit = limit_gb
        if not pin_ok:
            # unpinned streaming degrades to per-transfer staging and leaf groups make that a per-module cost,
            # so the whole leaf+stream shape goes with the pin: few large synchronous groups instead
            cfg['low_cpu_mem_usage'] = True
            cfg['use_stream'] = False
            cfg['record_stream'] = False
            cfg['offload_type'] = 'block_level'
            cfg['num_blocks_per_group'] = max(4, int(shared.opts.group_offload_blocks))
            if decide: # every pipeline class switch re-applies the hooks
                log.warning(f'Offload: type=group module={module_name} size={size_gb:.3f} limit={getattr(module, "sdnext_group_offload_pin_limit", 0):.3f} pin=denied type=block_level blocks={cfg["num_blocks_per_group"]} expect ~{size_gb:.0f} GB transferred per step')
    sig = f'{devices.device}:{main}:' + ':'.join(str(v) for v in cfg.values())
    if getattr(module, 'sdnext_group_offload_sig', None) == sig:
        return False
    requested_blocks = int(shared.opts.group_offload_blocks)
    if cfg['use_stream'] and requested_blocks > 1:
        log.warning(f'Offload: type=group module={module_name} blocks={requested_blocks} streams=True clamped=1 reason="prefetch with streams runs one block per group"')
    if hasattr(module, '_hf_hook'): # leftover accelerate hooks from a previous offload mode abort the group apply upstream
        module = accelerate.hooks.remove_hook_from_module(module, recurse=True)
    module.sdnext_ondemand = False # group placement replaces any on-demand hook
    remove_group_offload_component(module)
    module.requires_grad_(False)
    s.debug_move(f'Offload: type=group op=apply type={cfg["offload_type"]} module={module_name} pin={cfg["use_stream"] and not cfg["low_cpu_mem_usage"]}') # before the apply: pinning large components takes a while and would otherwise run silently
    module.sdnext_group_offload_sig = 'partial' # a raise below leaves hooks that only a non-empty signature will remove
    apply_group_offloading(module, onload_device=devices.device, offload_device=devices.cpu, **cfg)
    if cfg['offload_type'] == 'leaf_level' and isinstance(module, transformers.PreTrainedModel):
        s.debug_move(f'Offload: type=group op=units module={module_name} units={group_no_split_units(module)}')
    if cfg['offload_type'] == 'block_level':
        s.debug_move(f'Offload: type=group op=bridge module={module_name} first_block={bridge_first_block(module)}')
    if not cfg['use_stream']:
        s.debug_move(f'Offload: type=group op=keep module={module_name} groups={keep_loaded_tensors(module)}')
    module.sdnext_group_offload_sig = sig
    return True


def set_group_resident(module) -> bool:
    """Keep a component on the accelerator with no hooks of any kind."""
    changed = False
    if hasattr(module, '_hf_hook'):
        module = accelerate.hooks.remove_hook_from_module(module, recurse=True)
        changed = True
    if remove_group_offload_component(module):
        changed = True
    module.sdnext_ondemand = False
    module.requires_grad_(False)
    if any(not devices.same_device(t.device, devices.device) for t in itertools.chain(module.parameters(), module.buffers())): # an interrupted generation can leave a group-hooked module split across devices
        module.to(devices.device)
        changed = True
    return changed


def group_offload_role(module_name: str, module) -> str:
    """Placement role for one component: resident to stay put, ondemand for whole-module onload, main for per-step denoisers, aux for the rest."""
    idle_offload = getattr(module, 'sdnext_idle_offload', None)
    if idle_offload == 'ondemand':
        return 'ondemand'
    if idle_offload == 'group':
        return 'main' if module_name in s.group_offload_main else 'aux'
    if offload_excluded(module_name, module):
        return 'resident'
    if has_entry_bridge(module):
        return 'ondemand' # encode and decode bypass the forward that group hooks scope to
    if callable(getattr(module, 'encode', None)) or callable(getattr(module, 'decode', None)):
        s.debug_move(f'Offload: type=group module={module_name} cls={module.__class__.__name__} bridge=missing role=resident') # decorate the entry points with apply_forward_hook to make the component offloadable
        return 'resident' # nothing fires an onload for an undecorated entry point, so any hook placement strands the weights on cpu
    if not getattr(module, '_supports_group_offloading', True):
        return 'ondemand' # upstream marks modules that read submodule weights outside those submodules' forward
    if module_name in s.group_offload_main:
        return 'main'
    return 'aux'


@functools.cache
def entry_bridge_code():
    """Code object every apply_forward_hook wrapper shares; functools.wraps copies the method's name onto the wrapper, never its code."""
    from diffusers.utils.accelerate_utils import apply_forward_hook
    return apply_forward_hook(lambda self: None).__code__


def has_entry_bridge(module) -> bool:
    """Entry points decorated with diffusers' apply_forward_hook fire _hf_hook.pre_forward,
    which is what carries the on-demand onload for encode and decode calls that bypass forward."""
    for name in ('decode', 'encode', 'orig_decode', 'orig_encode'): # sd_hijack_vae keeps the decorated entry points under orig_
        fn = getattr(module, name, None)
        if fn is not None and getattr(fn, '__code__', None) is entry_bridge_code():
            return True
    return False


def bridge_entry_points(module) -> bool:
    """Make encode/decode entry points trigger the component's offload hook."""
    from diffusers.utils.accelerate_utils import apply_forward_hook
    bridges = []
    for name in ('encode', 'decode', 'orig_encode', 'orig_decode'):
        method = getattr(module, name, None)
        if not callable(method) or getattr(method, '__code__', None) is entry_bridge_code():
            continue
        function = getattr(method, '__func__', None)
        if function is None:
            return False
        bridges.append((name, function))
    for name, function in bridges:
        setattr(module, name, types.MethodType(apply_forward_hook(function), module))
    return True


class OnDemandHook(accelerate.hooks.ModelHook):
    """Whole-module onload for components entered through decode or encode rather than forward.
    Tiled calls re-enter inside one entry point, so the module is on device before the first
    tile; the return to cpu happens at the processing seams once outputs are materialized."""
    @property
    def execution_device(self):
        return torch.device(devices.device)

    def pre_forward(self, module, *args, **kwargs):
        param = next(module.parameters(), None)
        if param is not None and not devices.same_device(param.device, devices.device):
            t0 = time.time()
            module.sdnext_loaded = loaded_tensors(list(module.parameters()) + list(module.buffers()))
            module.to(devices.device, non_blocking=shared.opts.diffusers_offload_nonblocking)
            t1 = time.time()
            process_timer.add('onload', t1 - t0)
            s.debug_move(f'Offload: type=ondemand op=onload module={module.__class__.__name__} nonblocking={shared.opts.diffusers_offload_nonblocking} time={t1 - t0:.3f}') # working so no need to log
        args = accelerate.utils.send_to_device(args, devices.device, non_blocking=shared.opts.diffusers_offload_nonblocking)
        kwargs = accelerate.utils.send_to_device(kwargs, devices.device, non_blocking=shared.opts.diffusers_offload_nonblocking)
        return args, kwargs


def apply_group_offload_ondemand(module) -> bool:
    """Placement for components that never take group hooks: they onload whole at their entry point."""
    if getattr(module, 'sdnext_ondemand', False) and hasattr(module, '_hf_hook'):
        return False
    if hasattr(module, '_hf_hook'):
        module = accelerate.hooks.remove_hook_from_module(module, recurse=True)
    remove_group_offload_component(module)
    module.requires_grad_(False)
    accelerate.hooks.add_hook_to_module(module, OnDemandHook(), append=False)
    module.sdnext_ondemand = True
    module.to(devices.cpu)
    return True


def offload_idle_components(sd_model):
    """Place resident group-mode components behind a hook so later forwards can onload them."""
    if sd_model is None:
        return
    for pipe in get_pipe_variants(sd_model):
        ondemand = list(getattr(pipe, 'sdnext_ondemand_modules', None) or [])
        for module_name in get_module_names(pipe):
            module = getattr(pipe, module_name, None)
            if not isinstance(module, torch.nn.Module):
                continue
            signature = getattr(module, 'sdnext_group_offload_sig', None)
            if signature and signature != 'partial':
                continue
            if getattr(module, 'sdnext_ondemand', False):
                module.sdnext_idle_offload = 'ondemand'
                if module_name not in ondemand:
                    ondemand.append(module_name)
                continue
            needs_ondemand = (
                not getattr(module, '_supports_group_offloading', True)
                or callable(getattr(module, 'encode', None))
                or callable(getattr(module, 'decode', None))
            )
            if needs_ondemand:
                if not bridge_entry_points(module):
                    log.warning(f'Offload: type=group op=idle module={module_name} skipped=missing entry bridge')
                    continue
                apply_group_offload_ondemand(module)
                module.sdnext_idle_offload = 'ondemand'
                ondemand.append(module_name)
                continue

            module.sdnext_idle_offload = 'group'
            apply_group_offload_component(module, module_name, main=module_name in s.group_offload_main)
            if getattr(module, 'sdnext_group_offload_sig', None) == 'partial':
                module.sdnext_idle_offload = 'ondemand'
                apply_group_offload_ondemand(module)
                ondemand.append(module_name)
        pipe.sdnext_ondemand_modules = ondemand


def offload_ondemand(sd_model, include=[], exclude=[], reason='', force=False):
    """Return on-demand components to cpu once their outputs are materialized."""
    if sd_model is None:
        return
    moved = []
    for pipe in get_pipe_variants(sd_model):
        names = get_module_names(pipe) if force else (getattr(pipe, 'sdnext_ondemand_modules', None) or []) # force enumerates the pipe rather than the list a load pass left on it
        for module_name in names:
            if include and module_name not in include:
                continue
            if exclude and module_name in exclude:
                continue
            module = getattr(pipe, module_name, None)
            if not isinstance(module, torch.nn.Module) or not getattr(module, 'sdnext_ondemand', False):
                continue # nothing else has an onload to bring it back
            param = next(module.parameters(), None)
            if param is None or devices.same_device(param.device, devices.cpu):
                continue
            try:
                t0 = time.time()
                loaded = getattr(module, 'sdnext_loaded', None)
                if loaded:
                    restore_tensors(list(module.parameters()) + list(module.buffers()), loaded, non_blocking=shared.opts.diffusers_offload_nonblocking)
                    module.sdnext_loaded = None # a record lives from one onload to its offload
                else:
                    module.to(devices.cpu, non_blocking=shared.opts.diffusers_offload_nonblocking)
                dt = time.time() - t0
                process_timer.add('offload', dt)
                moved.append(module_name)
                s.debug_move(f'Offload: type=ondemand op=offload module={module_name} nonblocking={shared.opts.diffusers_offload_nonblocking} reason="{reason}" time={dt:.3f}')
            except Exception as e:
                log.warning(f'Offload: type=ondemand op=offload module={module_name} {e}')
    if moved:
        devices.torch_gc(reason='ondemand')


def offload_all_groups(sd_model):
    """Offload every active group, including groups left onloaded by an interrupted call."""
    if sd_model is None:
        return
    from diffusers.hooks.group_offloading import _GROUP_OFFLOADING
    groups = {}
    for pipe in get_pipe_variants(sd_model):
        for module_name in get_module_names(pipe):
            module = getattr(pipe, module_name, None)
            if not isinstance(module, torch.nn.Module):
                continue
            for submodule in module.modules():
                registry = getattr(submodule, '_diffusers_hook', None)
                hook = registry.get_hook(_GROUP_OFFLOADING) if registry is not None else None
                group = getattr(hook, 'group', None)
                if group is not None:
                    groups[id(group)] = group
    for group in groups.values():
        group.offload_()
    if groups:
        devices.torch_gc(reason='group-idle')


def report_group_stats(sd_model, module_names):
    """Per-component stats block once per loaded component; balanced mode prints its own from the hook map."""
    modules = {name: getattr(sd_model, name, None) for name in module_names}
    modules = {name: module for name, module in modules.items() if isinstance(module, torch.nn.Module)}
    pending = {name: module for name, module in modules.items() if not getattr(module, 'sdnext_stats_reported', False)} # a task switch reuses the modules, a reload brings new ones
    if not pending:
        return
    for module_name, module in pending.items():
        module.sdnext_stats_reported = True
        report_model_stats(module_name, module)
    total = sum(get_module_size(module)[0] for module in modules.values())
    log.info(f'Model class={sd_model.__class__.__name__} modules={len(modules)} size={total:.3f}')


def apply_group_offload(sd_model):
    """Per-component group offload for classic and modular pipelines."""
    changed = False
    placements = []
    module_names = get_module_names(sd_model)
    for module_name in module_names:
        module = getattr(sd_model, module_name, None)
        if not isinstance(module, torch.nn.Module):
            continue
        try:
            role = group_offload_role(module_name, module)
            placements.append(f'{module_name}:{role}')
            if role == 'resident':
                applied = set_group_resident(module)
            elif role == 'ondemand':
                applied = apply_group_offload_ondemand(module)
            else:
                applied = apply_group_offload_component(module, module_name, main=role == 'main')
            changed = changed or applied
        except Exception as e:
            log.error(f'Offload: type=group module={module_name} {e}')
    sd_model.sdnext_ondemand_modules = [name for name in module_names if getattr(getattr(sd_model, name, None), 'sdnext_ondemand', False)]
    if sd_models.get_diffusers_task(sd_model) != sd_models.DiffusersTaskType.MODULAR: # group hooks are not accelerate hooks, so modular pipelines stay unstamped
        set_accelerate(sd_model)
    if changed:
        log.info(f'Offload: type=group modules={placements}')
    else:
        log.debug(f'Offload: type=group modules={placements}')
    report_group_stats(sd_model, module_names)
    return sd_model
