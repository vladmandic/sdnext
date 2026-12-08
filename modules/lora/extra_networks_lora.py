import os
import re
import numpy as np
from modules.lora import networks, lora_overrides, lora_load, lora_diffusers
from modules.lora import lora_common as l
from modules import extra_networks, shared, sd_models, sd_hijack_te
from modules.logger import log


debug = os.environ.get('SD_LORA_DEBUG', None) is not None
debug_log = log.trace if debug else lambda *args, **kwargs: None
warned_components: set = set()
TOWER_TAGS = {'cond': 'transformer', 'uncond': 'unconditional_transformer'} # asymmetric-CFG towers; a bare reference applies to the conditional one only
COMPONENT_TAGS = {'high': 'transformer', 'low': 'transformer_2', **TOWER_TAGS}
COMPONENT_ALIASES = {'te': 'text_encoder'} # module= names as lora_diffusers.load_per_module reads them


def reset_compiled_weights():
    from modules.intel.torch_tweak import reset_torch_tweak # its backends serve the weights they were built on
    reset_torch_tweak()


def get_stepwise(param, step, steps): # from https://github.com/cheald/sd-webui-loractl/blob/master/loractl/lib/utils.py
    def sorted_positions(raw_steps):
        steps = [[float(s.strip()) for s in re.split("[@~]", x)]
                 for x in re.split("[,;]", str(raw_steps))]
        if len(steps[0]) == 1: # If we just got a single number, just return it
            return steps[0][0]
        steps = [[s[0], s[1] if len(s) == 2 else 1] for s in steps] # Add implicit 1s to any steps which don't have a weight
        steps.sort(key=lambda k: k[1]) # Sort by index
        steps = [list(v) for v in zip(*steps, strict=False)]
        return steps

    def calculate_weight(m, step, max_steps, step_offset=2):
        if isinstance(m, list):
            if m[1][-1] <= 1.0:
                step = step / (max_steps - step_offset) if max_steps > 0 else 1.0
            v = np.interp(step, m[1], m[0])
            debug_log(f"LoRA: stepwise step={step} steps={max_steps} v={v}")
            return v
        else:
            return m

    stepwise = calculate_weight(sorted_positions(param), step, steps)
    return stepwise


def trailing_networks_start(text: str) -> int:
    """Start of the extra network references that end a prompt, separated by commas and spaces only; len(text) when it ends in other text."""
    end = len(text)
    for match in reversed(list(extra_networks.re_extra_net.finditer(text))):
        if text[match.end():end].strip(', '):
            break
        end = match.start()
    return end


def add_tags(text, tags: list[str]):
    """Prompt with the tags it lacks, at _tags_ or appended; an extra network reference such as <lora:name:1.0> does not count as a tag.
    Appended tags go before trailing references, so a prompt with references parses to the same text as the batch prompt parsed before tagging."""
    if isinstance(text, list):
        return [add_tags(item, tags) for item in text]
    if not isinstance(text, str):
        return text
    plain, _ = extra_networks.parse_prompt(text)
    missing = ', '.join(t for t in tags if t not in plain)
    if '_tags_' in text:
        return text.replace('_tags_', missing)
    if not missing:
        return text
    cut = trailing_networks_start(text)
    head = text[:cut].rstrip(', ')
    tail = text[len(head):] if cut < len(text) else ''
    return f"{head}, {missing}{tail}" if head else f"{missing}{tail}"


def prompt(p):
    """Add the loaded LoRAs' metadata tags to the prompts; runs on every activation, after the batch's prompts were sliced."""
    if shared.opts.lora_apply_tags == 0:
        return
    all_tags = []
    for loaded in l.loaded_networks:
        page = [en for en in shared.extra_networks if en.name == 'lora'][0]
        item = page.create_item(loaded.name)
        loaded.tags = list((item or {}).get("tags", {}))
        if shared.opts.lora_apply_tags > 0:
            loaded.tags = loaded.tags[:shared.opts.lora_apply_tags]
        all_tags.extend(loaded.tags)
    all_tags = list(dict.fromkeys(all_tags)) # metadata order; a set orders strings by a hash that changes per process
    if len(all_tags) == 0:
        return
    p.extra_generation_params["LoRA tags"] = ', '.join(all_tags)
    batch = getattr(p, 'prompts', None)
    p.prompt = add_tags(p.prompt, all_tags)
    if batch:
        p.prompts = add_tags(batch, all_tags) # the batch being encoded, sliced from all_prompts before activation
        if p.prompts != batch:
            log.debug(f"Network tags: type=LoRA tags={all_tags} max={shared.opts.lora_apply_tags} apply")
    if p.all_prompts:
        p.all_prompts = add_tags(p.all_prompts, all_tags)


def infotext(p):
    names = [i.name for i in l.loaded_networks]
    if len(names) > 0:
        p.extra_generation_params["LoRA networks"] = ", ".join(names)
    if networks.refused_writes > 0: # the model took only part of what was loaded, so the names above do not describe what generated the image
        p.extra_generation_params["LoRA refused"] = networks.refused_writes
    if shared.opts.add_lora_hash:
        network_hashes = []
        for item in l.loaded_networks:
            if not item.network_on_disk.shorthash:
                continue
            network_hashes.append(item.network_on_disk.shorthash)
        if len(network_hashes) > 0:
            p.extra_generation_params["LoRA hashes"] = ", ".join(network_hashes)


def to_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return value


def parse(p, params_list, step=0):
    names = []
    te_multipliers = []
    unet_multipliers = []
    dyn_dims = []
    lora_modules = []
    block_specs = []
    components = [] # explicit tags per kept reference, aligned with names; the native method reads these instead of lora_modules
    for params in params_list:
        name = params.positional[0]

        default_multiplier = params.positional[1] if len(params.positional) > 1 else shared.opts.extra_networks_default_multiplier
        default_multiplier = to_float(default_multiplier)
        if isinstance(default_multiplier, str) and "@" not in default_multiplier:
            default_multiplier = shared.opts.extra_networks_default_multiplier

        te_multiplier = params.named.get("te", default_multiplier)
        if isinstance(te_multiplier, str) and "@" in te_multiplier:
            te_multiplier = get_stepwise(te_multiplier, step, p.steps)
        else:
            te_multiplier = to_float(te_multiplier)

        unet_multiplier = 3 * [params.named.get("unet", te_multiplier)] # fill all 3 with same value
        unet_multiplier[0] = params.named.get("in", unet_multiplier[0])
        unet_multiplier[1] = params.named.get("mid", unet_multiplier[1])
        unet_multiplier[2] = params.named.get("out", unet_multiplier[2])
        for i in range(len(unet_multiplier)):
            if isinstance(unet_multiplier[i], str) and "@" in unet_multiplier[i]:
                unet_multiplier[i] = get_stepwise(unet_multiplier[i], step, p.steps)
            else:
                unet_multiplier[i] = to_float(unet_multiplier[i])

        dyn_dim = int(params.named["dyn"]) if "dyn" in params.named else None

        if (te_multiplier == 0) and all(u == 0 for u in unet_multiplier): # skip lora with strength zero
            continue

        names.append(name)
        te_multipliers.append(te_multiplier)
        unet_multipliers.append(unet_multiplier)
        dyn_dims.append(dyn_dim)
        block_specs.append(params.named.get('lbw', None)) # per-block strength; resolved per layer by lora_blocks
        components.append(explicit_components(params) or None)

        lora_module = []
        name_lower = params.positional[0].lower()
        positional_lower = [str(p).lower() for p in params.positional]
        staged = shared.sd_loaded and hasattr(shared.sd_model, 'transformer_2') # a stage word in the file name names a transformer only on a pipeline with a second stage
        if 'high' in positional_lower or (staged and ('_high' in name_lower or 'high ' in name_lower)):
            lora_module.append('transformer')
        if 'low' in positional_lower or (staged and ('_low' in name_lower or 'low ' in name_lower)):
            lora_module.append('transformer_2')
        lora_module.extend(component for tag, component in TOWER_TAGS.items() if tag in positional_lower)
        if params.named.get('module', None) is not None:
            lora_module.append(params.named['module'].lower())

        if len(lora_module) == 0 and shared.sd_loaded:
            if hasattr(shared.sd_model, 'transformer') and (shared.sd_model.transformer is not None) and hasattr(shared.sd_model, 'transformer_2') and (shared.sd_model.transformer_2 is None):
                lora_module.append('transformer')
            if hasattr(shared.sd_model, 'transformer') and (shared.sd_model.transformer is None) and hasattr(shared.sd_model, 'transformer_2') and (shared.sd_model.transformer_2 is not None):
                lora_module.append('transformer_2')

        lora_modules.append(lora_module)

    return names, te_multipliers, unet_multipliers, dyn_dims, lora_modules, block_specs, components


def explicit_components(params):
    """Components one reference names with a module= argument or a component tag; empty when it names none."""
    given = [COMPONENT_TAGS[str(x).lower()] for x in params.positional[1:] if str(x).lower() in COMPONENT_TAGS]
    if params.named.get('module', None) is not None:
        module = str(params.named['module']).lower()
        given.append(COMPONENT_ALIASES.get(module, module))
    return given


def requested_components(params_list):
    """{name: components} over every reference that names a component, for the missing-component warning."""
    requested = {}
    for params in params_list:
        for component in explicit_components(params):
            listed = requested.setdefault(params.positional[0], [])
            if component not in listed:
                listed.append(component)
    return requested


def warn_missing_components(requested):
    """Report once per network, component and pipeline a requested component the loaded pipeline lacks."""
    sd_model = getattr(shared.sd_model, "pipe", shared.sd_model)
    for name, components in requested.items():
        for component in components:
            key = (name, component, sd_model.__class__.__name__)
            if not hasattr(getattr(sd_model, component, None), 'named_modules') and key not in warned_components:
                warned_components.add(key)
                log.warning(f'Network load: type=LoRA name="{name}" requested={component} missing')


def unload_diffusers():
    if hasattr(shared.sd_model, "unfuse_lora"):
        try:
            shared.sd_model.unfuse_lora()
        except Exception:
            pass
    if hasattr(shared.sd_model, "unload_lora_weights"):
        try:
            shared.sd_model.unload_lora_weights()
        except Exception:
            pass


class ExtraNetworkLora(extra_networks.ExtraNetwork):

    def __init__(self):
        super().__init__('lora')
        self.active = False
        self.model = None
        self.errors = {}
        self.method = (None, None) # load method of the last activation and the checkpoint it ran on

    def switch_method(self, method: str):
        """Take the previous method's sets off the model when this request loads with another; each method removes only its own, and the change cache keys on the tags alone."""
        previous, model = self.method
        self.method = (method, shared.opts.sd_model_checkpoint)
        if previous is None or previous == method or model != shared.opts.sd_model_checkpoint:
            return
        if previous == 'native':
            networks.network_remove()
        elif previous == 'diffusers' and len(lora_diffusers.diffuser_loaded) > 0:
            unload_diffusers()
            lora_diffusers.diffuser_loaded.clear()
            lora_diffusers.diffuser_scales.clear()
            sd_models.set_diffuser_offload(shared.sd_model, op="model") # unload_lora_weights unwraps modules and detaches offload hooks
        sd_model = getattr(shared.sd_model, 'pipe', shared.sd_model)
        if sd_model is not None and hasattr(sd_model, 'loaded_loras'):
            sd_model.loaded_loras.clear()
        log.info(f'Network unload: type=LoRA method={previous} next={method} reason="method changed"')

    def signature(self, names: list[str], te_multipliers: list, unet_multipliers: list, block_specs: list | None = None, components: list | None = None):
        specs = block_specs if block_specs else [None] * len(names)
        components = components if components else [None] * len(names)
        return [f'{name}:{te}:{unet}' + (f':lbw={str(spec).strip().lower()}' if spec else '') + (f':module={",".join(given)}' if given else '')
                for name, te, unet, spec, given in zip(names, te_multipliers, unet_multipliers, specs, components, strict=False)]

    def changed(self, requested: list[str], include: list[str] | None = None, exclude: list[str] | None = None) -> tuple[bool, str]:
        from modules.lora import lora_sdnq, lora_stack
        requested = requested + [f'stack={lora_stack.signature()}{lora_sdnq.signature()}'] # settings-only stack or mechanism changes must re-trigger activation
        if shared.opts.lora_force_reload:
            debug_log(f'LoRA check requested={requested} status="forced"')
            return True, "forced"
        sd_model = shared.sd_model.pipe if hasattr(shared.sd_model, 'pipe') else shared.sd_model
        if sd_model is None:
            return False, "no model"
        if not hasattr(sd_model, 'loaded_loras'):
            sd_model.loaded_loras = {}
        if include is None or len(include) == 0:
            include = ['all']
        if exclude is None or len(exclude) == 0:
            exclude = ['none']
        key = f'include={",".join(include)}:exclude={",".join(exclude)}'
        loaded = sd_model.loaded_loras.get(key, [])
        if len(requested) != len(loaded):
            sd_model.loaded_loras.clear() # single-entry cache: any activation invalidates state recorded under other filter keys
            sd_model.loaded_loras[key] = requested
            debug_log(f'LoRA check key="{key}" requested={requested} loaded={loaded} status="num changed"')
            return True, "num changed"
        for req, load in zip(requested, loaded, strict=False):
            if req != load:
                sd_model.loaded_loras.clear()
                sd_model.loaded_loras[key] = requested
                debug_log(f'LoRA check key="{key}" requested={requested} loaded={loaded} status="content changed"')
                return True, "content changed"
        debug_log(f'LoRA check key="{key}" requested={requested} loaded={loaded} status="same"')
        return False, "none"

    def activate(self, p, params_list, step=0, include=None, exclude=None): # pylint: disable=arguments-differ
        if exclude is None:
            exclude = []
        if include is None:
            include = []
        self.errors.clear()
        if self.active:
            if self.model != shared.opts.sd_model_checkpoint: # reset if model changed
                self.active = False
        if len(params_list) > 0 and not self.active: # activate patches once
            self.active = True
            self.model = shared.opts.sd_model_checkpoint
        names, te_multipliers, unet_multipliers, dyn_dims, lora_modules, block_specs, components = parse(p, params_list, step)
        requested = self.signature(names, te_multipliers, unet_multipliers, block_specs, components)
        reason = ''

        load_method, load_reason = lora_overrides.get_method()
        self.switch_method(load_method)
        from modules.lora import lora_stack
        if load_method != 'native' and lora_stack.mode() != 'sum':
            log.warning(f'Network stack: mode={lora_stack.mode()} method={load_method} fallback=sum')
        if load_method != 'native' and any(block_specs):
            log.warning(f'Network blocks: method={load_method} fallback=none')
        if debug:
            import sys
            fn = f'{sys._getframe(2).f_code.co_name}:{sys._getframe(1).f_code.co_name}' # pylint: disable=protected-access
            debug_log(f'LoRA load: include={include} exclude={exclude} method={load_method} reason="{load_reason}" requested={requested} fn={fn}')

        if load_method == 'diffusers':
            has_changed, reason = self.changed(requested)
            if has_changed:
                jobid = shared.state.begin('LoRA')
                lora_load.network_load(names, te_multipliers, unet_multipliers, dyn_dims, lora_modules) # load only on first call
                if len(names) == 0: # removal disables adapters in place, unload_lora_weights would unwrap modules and detach offload hooks
                    sd_model = getattr(shared.sd_model, "pipe", shared.sd_model)
                    if hasattr(sd_model, 'disable_lora'):
                        try:
                            sd_model.disable_lora()
                            log.info('Network unload: type=LoRA method=diffusers disable')
                        except Exception as e:
                            log.error(f'Network unload: type=LoRA {e}')
                sd_models.set_diffuser_offload(shared.sd_model, op="model")
                shared.state.end(jobid)

        elif load_method == 'nunchaku':
            from modules.lora import lora_nunchaku
            has_changed = lora_nunchaku.load_nunchaku(names, unet_multipliers)

        else: # native
            warn_missing_components(requested_components(params_list))
            lora_load.network_load(names, te_multipliers, unet_multipliers, dyn_dims, lora_modules=components, block_specs=block_specs, activate=False) # load only, activation below honors include/exclude
            has_changed, reason = self.changed(requested, include, exclude)
            if has_changed:
                jobid = shared.state.begin('LoRA')
                if len(l.previously_loaded_networks) > 0:
                    log.info(f'Network unload: type=LoRA networks={[n.name for n in l.previously_loaded_networks]} mode={networks.effective_mode()}')
                    networks.network_deactivate(include, exclude)
                networks.network_activate(include, exclude)
                debug_log(f'LoRA change: previous={[n.name for n in l.previously_loaded_networks]} current={[n.name for n in l.loaded_networks]}')
                if len(include) == 0:
                    l.previously_loaded_networks = l.loaded_networks.copy()
                shared.state.end(jobid)

        if has_changed:
            sd_hijack_te.prompt_cache.cache.clear()
            reset_compiled_weights()

        bound = load_method in ('diffusers', 'nunchaku') or any(len(n.modules) > 0 for n in l.loaded_networks) # not applied_layers: a pass over layers already carrying the set writes none
        if len(l.loaded_networks) > 0 and bound and step == 0:
            infotext(p)
            prompt(p)
            sd_model = shared.sd_model.pipe if hasattr(shared.sd_model, 'pipe') else shared.sd_model
            if len(include) == 0: # print only once
                actual_method = 'native' if any(len(n.bound()) > 0 for n in l.loaded_networks) else load_method
                stack = lora_stack.signature() if actual_method == 'native' else 'sum' # non-native paths always combine as sum
                log.info(f'Network status: type=LoRA networks={[n.name for n in l.loaded_networks]} method={actual_method}({load_reason}) mode={networks.effective_mode()} stack={stack} te={te_multipliers} unet={unet_multipliers} time={l.timer.summary} changed={has_changed} reason="{reason}"')

    def deactivate(self, p, force=False): # pylint: disable=unused-argument
        if len(lora_diffusers.diffuser_loaded) > 0 and (shared.opts.lora_force_reload or force):
            log.debug(f'Network unload: type=LoRA method=diffusers loaded={len(lora_diffusers.diffuser_loaded)} opts={shared.opts.lora_force_reload} force={force}')
            unload_diffusers()
        if force:
            networks.network_deactivate()
            reset_compiled_weights()
            sd_model = getattr(shared.sd_model, 'pipe', shared.sd_model)
            if sd_model is not None and hasattr(sd_model, 'loaded_loras'):
                sd_model.loaded_loras.clear() # the sets came off: the same tags without force reload must apply again
        if self.active and l.debug:
            log.debug(f"Network end: type=LoRA time={l.timer.summary}")
        if self.errors:
            for k, v in self.errors.items():
                log.error(f'Network: type=LoRA name="{k}" errors={v}')
            self.errors.clear()
