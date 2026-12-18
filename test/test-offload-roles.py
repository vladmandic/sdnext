#!/usr/bin/env python
"""
Offline unit tests for group offload placement in modules.sd_offload_group.

Every component takes exactly one role, derived from the component itself:

- ``resident``: named by the never-offload list or the model-type exclusion, or carrying
  an encode/decode entry point with no decorator for hooks to ride.
- ``ondemand``: an encode/decode entry bridge, or ``_supports_group_offloading = False``.
  Group hooks are forward scoped, so these take a whole-module hook instead.
- ``main``: a component name in ``group_offload_main``, entered once per denoising step.
- ``aux``: everything else, entered once per generation.

Covers:

- ``group_offload_role`` over the component names sdnext loads, including the precedence
  cases where an entry bridge or an upstream opt-out overrides a denoiser slot name
- ``apply_group_offload`` dispatching one arm per component, and the hooks landing on the
  wrapper rather than the inner model for wrapper-shaped text encoders
- ``offload_ondemand`` force sweeps moving only stamped components
- a settings change re-placing a previously resident component
- ``apply_group_offload_ondemand`` return contract and idempotency
- leaf group offload moving each transformers ``_no_split_modules`` unit as one group
- block level group offload serving a TeaCache read of the first block's norm from outside the block, with and without streams
- ``get_module_names`` on both pipeline kinds
- the upstream markers the roles read
- an inventory audit deriving the role of every component of every registered pipeline,
  including which components turn resident under the shipped 22 GB never-offload default

No running server required. Nothing is moved to the accelerator.

Usage:
    python test/test-offload-roles.py
"""

import os
import sys
import types
import typing

import torch

script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, script_dir)
os.chdir(script_dir)

os.environ['SD_INSTALL_QUIET'] = '1'

# Bootstrap cmd_args before any module that pulls in shared.py.
import modules.cmd_args  # pylint: disable=wrong-import-position
import installer  # pylint: disable=wrong-import-position
orig_argv = sys.argv
sys.argv = [sys.argv[0]]
try:
    modules.cmd_args.parse_args()
finally:
    sys.argv = orig_argv
installer.add_args(modules.cmd_args.parser)
modules.cmd_args.parsed, _ = modules.cmd_args.parser.parse_known_args([])

from diffusers.utils.accelerate_utils import apply_forward_hook  # pylint: disable=wrong-import-position
from diffusers.utils.torch_utils import get_module_execution_device  # pylint: disable=wrong-import-position
from modules.errors import log                                   # pylint: disable=wrong-import-position
from modules import shared                                       # pylint: disable=wrong-import-position,unused-import
from modules import sd_offload_group, sd_offload_state, sd_offload_utils  # pylint: disable=wrong-import-position


# ============================================================
# Test infrastructure
# ============================================================

results: dict[str, dict] = {}


def category(name: str):
    if name not in results:
        results[name] = {'passed': 0, 'failed': 0, 'tests': []}
    return name


def record(cat: str, passed: bool, name: str, detail: str = ''):
    status = 'PASS' if passed else 'FAIL'
    results[cat]['passed' if passed else 'failed'] += 1
    results[cat]['tests'].append((status, name))
    msg = f'  {status}: {name}'
    if detail:
        msg += f' ({detail})'
    if passed:
        log.info(msg)
    else:
        log.error(msg)


def run_test(cat: str, fn):
    name = fn.__name__
    try:
        ok = fn()
        if ok is False:
            record(cat, False, name)
        else:
            record(cat, True, name)
    except AssertionError as e:
        record(cat, False, name, str(e))
    except Exception as e:  # pylint: disable=broad-except
        record(cat, False, name, f'exception: {e}')
        import traceback
        traceback.print_exc()


# ============================================================
# Stub components
# ============================================================

class PlainModule(torch.nn.Module):
    """Denoiser shape: entered through its own forward, no upstream opt-out."""
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.proj(x)


class BridgeModule(torch.nn.Module):
    """Autoencoder shape: the pipeline enters through encode/decode, never forward."""
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)

    @apply_forward_hook
    def encode(self, x):
        return self.proj(x)

    @apply_forward_hook
    def decode(self, x):
        return self.proj(x)


class UnsupportedModule(torch.nn.Module):
    """Reads submodule weights outside those submodules' forward, so upstream opts out."""
    _supports_group_offloading = False

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)


class WrapperModule(torch.nn.Module):
    """Text encoder shape: an inner model plus a head the inner model does not carry."""
    def __init__(self):
        super().__init__()
        self.model = PlainModule()
        self.lm_head = torch.nn.Linear(4, 4)


class NoBridgeModule(torch.nn.Module):
    """Autoencoder shape without the diffusers entry decorator: no hook can see its entry points."""
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)

    def encode(self, x):
        return self.proj(x)

    def decode(self, x):
        return self.proj(x)


class SweepModule(PlainModule):
    """Reports a non-cpu parameter so the sweep's device gate opens, and records moves instead of running them."""
    def __init__(self):
        super().__init__()
        self.moved = []

    def parameters(self, recurse=True):
        yield types.SimpleNamespace(device=torch.device('meta'))

    def to(self, *args, **kwargs):
        self.moved.append(args)
        return self


class FakePipe:
    """Classic pipeline shape for get_module_names: components plus the config dict."""
    def __init__(self, loaded):
        for name, module in loaded.items():
            setattr(self, name, module)
        self._internal_dict = dict.fromkeys(loaded)


class FakeModularPipe:
    """Modular pipeline shape: components come from the specs, not the config dict."""
    def __init__(self, loaded, spec_only=None):
        for name, module in {**loaded, **(spec_only or {})}.items():
            setattr(self, name, module)
        self._component_specs = dict.fromkeys(list(loaded) + list(spec_only or {}))
        self._internal_dict = dict.fromkeys(list(loaded) + ['canvas_short_edge'])

    @property
    def components(self):
        return {name: getattr(self, name, None) for name in self._component_specs}


# ============================================================
# group_offload_role
# ============================================================

ROLE_CASES = [
    # denoiser slots run once per step
    ('unet', PlainModule, 'main'),
    ('transformer', PlainModule, 'main'),
    ('transformer_2', PlainModule, 'main'),
    ('transformer_ref', PlainModule, 'main'),
    ('unconditional_transformer', PlainModule, 'main'),
    ('prior', PlainModule, 'main'),
    ('prior_prior', PlainModule, 'main'),
    ('decoder', PlainModule, 'main'),
    ('dit_model', PlainModule, 'main'),
    ('model', PlainModule, 'main'),
    ('controlnet', PlainModule, 'main'),
    # everything else runs once per generation
    ('text_encoder', WrapperModule, 'aux'),
    ('text_encoder_2', PlainModule, 'aux'),
    ('text_encoder_3', PlainModule, 'aux'),
    ('prior_text_encoder', PlainModule, 'aux'),
    ('prior_image_encoder', PlainModule, 'aux'),
    ('image_encoder', PlainModule, 'aux'),
    ('safety_checker', PlainModule, 'aux'),
    ('mllm', WrapperModule, 'aux'),
    ('llm_adapter', PlainModule, 'aux'),
    ('connectors', PlainModule, 'aux'),
    ('vocoder', PlainModule, 'aux'),
    ('duration_head', PlainModule, 'aux'),
    ('prompt_enhancer', WrapperModule, 'aux'),
    ('prompt_enhancer_head', PlainModule, 'aux'),
    ('latent_upsampler', PlainModule, 'aux'),
    ('motion_adapter', PlainModule, 'aux'),
    # an entry bridge means whole-module onload whatever the component is called
    ('vae', BridgeModule, 'ondemand'),
    ('audio_vae', BridgeModule, 'ondemand'),
    ('vqvae', BridgeModule, 'ondemand'),
    ('movq', BridgeModule, 'ondemand'),
    ('vqgan', BridgeModule, 'ondemand'),
    # an entry point with no decorator gives hooks nothing to fire on
    ('vae', NoBridgeModule, 'resident'),
]


def test_role_table():
    wrong = []
    for module_name, cls, expected in ROLE_CASES:
        role = sd_offload_group.group_offload_role(module_name, cls())
        if role != expected:
            wrong.append(f'{module_name}/{cls.__name__}: {role} != {expected}')
    assert not wrong, '; '.join(wrong)


def test_role_bridge_overrides_denoiser_slot_name():
    assert sd_offload_group.group_offload_role('decoder', BridgeModule()) == 'ondemand'


def test_role_upstream_optout_overrides_denoiser_slot_name():
    assert sd_offload_group.group_offload_role('transformer', UnsupportedModule()) == 'ondemand'


def test_role_undecorated_entry_points_stay_resident():
    # neither group hooks nor the on-demand hook fire for a plain method call, so residency is the only safe placement
    assert sd_offload_group.group_offload_role('vae', NoBridgeModule()) == 'resident'


def test_role_unknown_component_is_aux():
    # aux is the direction that stays correct when the guess is wrong
    assert sd_offload_group.group_offload_role('some_future_head', PlainModule()) == 'aux'


def role_with_opts(module_name, module, **opts):
    saved = {key: getattr(shared.opts, key) for key in opts}
    for key, value in opts.items():
        setattr(shared.opts, key, value)
    try:
        return sd_offload_group.group_offload_role(module_name, module)
    finally:
        for key, value in saved.items():
            setattr(shared.opts, key, value)


def test_role_never_offload_list_matches_a_class_name():
    role = role_with_opts('vae', BridgeModule(), diffusers_offload_never='BridgeModule')
    assert role == 'resident', role


def test_role_never_offload_list_matches_a_component_name():
    role = role_with_opts('text_encoder', PlainModule(), diffusers_offload_never='text_encoder')
    assert role == 'resident', role


def test_role_excluded_model_type_stays_resident():
    # offline the live model type is the 'none' sentinel; the parser and matcher still round-trip it
    role = role_with_opts('transformer', PlainModule(), models_not_to_offload=shared.sd_model_type)
    assert role == 'resident', role


def test_role_empty_exclusions_match_nothing():
    role = role_with_opts('transformer', PlainModule(), diffusers_offload_never='', models_not_to_offload='')
    assert role == 'main', role


def test_role_main_list_has_no_encoder_names():
    encoders = [n for n in sd_offload_state.group_offload_main if 'encoder' in n or 'vae' in n]
    assert not encoders, f'encoder-shaped names in the per-step list: {encoders}'


# ============================================================
# apply_group_offload dispatch
# ============================================================

def dispatch_calls(pipe):
    """Run one pass with every apply arm replaced by a recorder; return name -> [roles] and the module each arm received."""
    calls: dict[str, list] = {}
    seen: dict[str, object] = {}

    def name_of(module):
        return next((n for n in sd_offload_utils.get_module_names(pipe) if getattr(pipe, n, None) is module), module.__class__.__name__)

    def record(name, role, module):
        calls.setdefault(name, []).append(role)
        seen[name] = module
        return True

    orig_component = sd_offload_group.apply_group_offload_component
    orig_ondemand = sd_offload_group.apply_group_offload_ondemand
    orig_resident = sd_offload_group.set_group_resident
    orig_stats = sd_offload_group.report_group_stats
    sd_offload_group.apply_group_offload_component = lambda module, module_name, main: record(module_name, 'main' if main else 'aux', module)
    sd_offload_group.apply_group_offload_ondemand = lambda module: record(name_of(module), 'ondemand', module)
    sd_offload_group.set_group_resident = lambda module: record(name_of(module), 'resident', module)
    sd_offload_group.report_group_stats = lambda sd_model, module_names: None
    try:
        sd_offload_group.apply_group_offload(pipe)
    finally:
        sd_offload_group.apply_group_offload_component = orig_component
        sd_offload_group.apply_group_offload_ondemand = orig_ondemand
        sd_offload_group.set_group_resident = orig_resident
        sd_offload_group.report_group_stats = orig_stats
    return calls, seen


def test_dispatch_is_one_arm_per_component():
    pipe = FakePipe({
        'transformer': PlainModule(),
        'text_encoder': WrapperModule(),
        'vae': BridgeModule(),
        'scheduler': object(),
    })
    calls, seen = dispatch_calls(pipe)
    assert calls.get('transformer') == ['main'], f'transformer took {calls.get("transformer")}'
    assert calls.get('text_encoder') == ['aux'], f'text_encoder took {calls.get("text_encoder")}'
    assert calls.get('vae') == ['ondemand'], f'vae took {calls.get("vae")}'
    assert all(len(roles) == 1 for roles in calls.values()), f'a component took more than one arm: {calls}'
    assert 'scheduler' not in calls, 'non-module components must not be dispatched'
    assert seen['text_encoder'] is pipe.text_encoder, 'hooks land on the wrapper, not the inner model'


def test_dispatch_skips_non_modules():
    pipe = FakePipe({'transformer': PlainModule(), 'tokenizer': object(), 'scheduler': object()})
    calls, _seen = dispatch_calls(pipe)
    assert list(calls) == ['transformer'], f'dispatched {list(calls)}'


def test_stats_report_once_per_component():
    seen = []
    orig_stats = sd_offload_group.report_model_stats
    sd_offload_group.report_model_stats = lambda module_name, module: seen.append(module_name)
    try:
        transformer, vae = PlainModule(), BridgeModule()
        pipe = FakePipe({'transformer': transformer, 'vae': vae})
        names = sd_offload_utils.get_module_names(pipe)
        sd_offload_group.report_group_stats(pipe, names)
        assert sorted(seen) == ['transformer', 'vae'], f'first report covered {seen}'
        sd_offload_group.report_group_stats(pipe, names)
        assert len(seen) == 2, f'a reapply reported again: {seen}'
        switched = FakePipe({'transformer': transformer, 'vae': vae}) # a task switch rebuilds the pipe around the same components
        sd_offload_group.report_group_stats(switched, names)
        assert len(seen) == 2, f'a task switch reported again: {seen}'
        reloaded = FakePipe({'transformer': PlainModule(), 'vae': vae}) # a reload or a component swap brings a new module
        sd_offload_group.report_group_stats(reloaded, names)
        assert seen[2:] == ['transformer'], f'a new component was not reported on its own: {seen}'
    finally:
        sd_offload_group.report_model_stats = orig_stats


def test_force_sweep_moves_only_stamped_components():
    stamped = SweepModule()
    stamped.sdnext_ondemand = True
    unstamped = SweepModule()
    pipe = FakePipe({'vae': stamped, 'transformer': unstamped})
    sd_offload_group.offload_ondemand(pipe, reason='test', force=True)
    assert stamped.moved, 'the stamped component must be swept to cpu'
    assert not unstamped.moved, 'a component with no onload path must not be swept'


def test_reapply_after_clearing_the_never_list_restores_hooks():
    module = PlainModule()
    pipe = FakePipe({'text_encoder': module})
    saved_never = shared.opts.diffusers_offload_never
    orig_device = sd_offload_group.devices.device
    orig_stats = sd_offload_group.report_group_stats
    sd_offload_group.devices.device = torch.device('cpu') # residency moves to the accelerator, so pin the target to cpu
    sd_offload_group.report_group_stats = lambda sd_model, module_names: None
    try:
        shared.opts.diffusers_offload_never = 'text_encoder'
        sd_offload_group.apply_group_offload(pipe)
        assert getattr(module, 'sdnext_group_offload_sig', None) is None, 'a resident component must carry no group signature'
        shared.opts.diffusers_offload_never = ''
        sd_offload_group.apply_group_offload(pipe)
        assert getattr(module, 'sdnext_group_offload_sig', None) not in (None, 'partial'), 'clearing the exclusion must re-place the component'
    finally:
        shared.opts.diffusers_offload_never = saved_never
        sd_offload_group.devices.device = orig_device
        sd_offload_group.report_group_stats = orig_stats


def test_ondemand_list_tracks_the_stamps():
    pipe = FakePipe({'transformer': PlainModule(), 'vae': BridgeModule()})
    orig_component = sd_offload_group.apply_group_offload_component
    orig_stats = sd_offload_group.report_group_stats
    sd_offload_group.apply_group_offload_component = lambda module, module_name, main: True
    sd_offload_group.report_group_stats = lambda sd_model, module_names: None
    try:
        sd_offload_group.apply_group_offload(pipe)
    finally:
        sd_offload_group.apply_group_offload_component = orig_component
        sd_offload_group.report_group_stats = orig_stats
    assert pipe.sdnext_ondemand_modules == ['vae'], f'on-demand list is {pipe.sdnext_ondemand_modules}'
    assert getattr(pipe.vae, 'sdnext_ondemand', False), 'the vae must carry the on-demand stamp'


# ============================================================
# apply_group_offload_ondemand contract
# ============================================================

def test_ondemand_apply_returns_bool_and_is_idempotent():
    module = BridgeModule()
    first = sd_offload_group.apply_group_offload_ondemand(module)
    second = sd_offload_group.apply_group_offload_ondemand(module)
    assert isinstance(first, bool) and isinstance(second, bool), 'placement must report a bool'
    assert first is True, 'the first placement changes the component'
    assert second is False, 'an unchanged component must report no change'
    assert getattr(module, 'sdnext_ondemand', False), 'stamp must survive the second pass'


def test_ondemand_apply_leaves_weights_on_cpu():
    module = BridgeModule()
    sd_offload_group.apply_group_offload_ondemand(module)
    assert next(module.parameters()).device.type == 'cpu', 'on-demand components rest on cpu'


def test_ondemand_hook_exposes_execution_device():
    module = BridgeModule()
    orig_device = sd_offload_group.devices.device
    target_device = torch.device('cuda:0')
    sd_offload_group.devices.device = target_device
    try:
        sd_offload_group.apply_group_offload_ondemand(module)
        actual_device = get_module_execution_device(module)
    finally:
        sd_offload_group.devices.device = orig_device
    assert actual_device == target_device, f'expected {target_device}, got {actual_device}'


def test_resident_placement_clears_the_ondemand_stamp():
    module = BridgeModule()
    sd_offload_group.apply_group_offload_ondemand(module)
    orig_device = sd_offload_group.devices.device
    sd_offload_group.devices.device = torch.device('cpu') # residency moves to the accelerator, so pin the target to cpu
    try:
        changed = sd_offload_group.set_group_resident(module)
    finally:
        sd_offload_group.devices.device = orig_device
    assert isinstance(changed, bool) and changed is True, 'moving off the on-demand hook is a change'
    assert not getattr(module, 'sdnext_ondemand', False), 'the on-demand stamp must not survive'
    assert not hasattr(module, '_hf_hook'), 'the on-demand hook must be removed'


def accelerator():
    """The restore round trip needs a device that swaps tensor data with cpu both ways; meta cannot, so these two tests take a real accelerator or skip."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    log.warning('  SKIP: no accelerator for the round trip')
    return None


def test_ondemand_offload_hands_back_the_loaded_tensors():
    device = accelerator()
    if device is None:
        return True
    module = BridgeModule()
    sd_offload_group.apply_group_offload_ondemand(module)
    loaded = {name: p.data for name, p in module.named_parameters()}
    pipe = FakePipe({'vae': module})
    orig_device = sd_offload_group.devices.device
    sd_offload_group.devices.device = device
    try:
        module._hf_hook.pre_forward(module, torch.zeros(1, 4)) # pylint: disable=protected-access
        assert next(module.parameters()).device.type == device.type, 'the entry hook must onload the whole module'
        sd_offload_group.offload_ondemand(pipe, force=True)
    finally:
        sd_offload_group.devices.device = orig_device
    for name, param in module.named_parameters():
        assert param.data.data_ptr() == loaded[name].data_ptr(), f'{name} came back as a copy rather than the loaded tensor'
    return True


def test_ondemand_moves_inputs_to_execution_device():
    device = accelerator()
    if device is None:
        return True
    module = PlainModule()
    pipe = FakePipe({'vae': module})
    orig_device = sd_offload_group.devices.device
    sd_offload_group.devices.device = device
    try:
        sd_offload_group.apply_group_offload_ondemand(module)
        output = module(torch.ones(1, 4))
        assert sd_offload_group.devices.same_device(output.device, device), f'input/output remained on {output.device}'
        sd_offload_group.offload_ondemand(pipe, force=True)
        assert next(module.parameters()).device.type == 'cpu', 'the component should return to cpu after its seam'
    finally:
        sd_offload_group.offload_ondemand(pipe, force=True)
        sd_offload_group.devices.device = orig_device
    return True


def test_hook_removal_hands_an_onloaded_module_back():
    device = accelerator()
    if device is None:
        return True
    module = BridgeModule()
    sd_offload_group.apply_group_offload_ondemand(module)
    loaded = {name: p.data for name, p in module.named_parameters()}
    pipe = FakePipe({'vae': module})
    pipe.sdnext_ondemand_modules = ['vae']
    allocated = torch.cuda.memory_allocated(device)
    orig_device = sd_offload_group.devices.device
    sd_offload_group.devices.device = device
    try:
        module._hf_hook.pre_forward(module, torch.zeros(1, 4)) # pylint: disable=protected-access # a decode that raises after its entry hook leaves the module onloaded with its record
        sd_offload_group.remove_group_offload(pipe) # an unload removes the hooks, then moves the module to meta
        module.to('meta')
    finally:
        sd_offload_group.devices.device = orig_device
    leaked = torch.cuda.memory_allocated(device) - allocated
    assert leaked == 0, f'{leaked} bytes stay on the accelerator after the meta move'
    assert getattr(module, 'sdnext_loaded', None) is None, 'the record must not outlive the hook'
    for name, tensor in loaded.items():
        assert tensor.device.type == 'cpu', f'{name} record entry is not the cpu tensor'
    return True


def test_group_offload_hands_back_the_loaded_tensors():
    from diffusers.hooks.group_offloading import _GROUP_OFFLOADING
    device = accelerator()
    if device is None:
        return True
    module = PlainModule()
    orig_device = sd_offload_group.devices.device
    sd_offload_group.devices.device = device
    try:
        assert sd_offload_group.apply_group_offload_component(module, 'text_encoder', main=False) is True
        loaded = {name: p.data for name, p in module.named_parameters()}
        group = module.proj._diffusers_hook.get_hook(_GROUP_OFFLOADING).group # pylint: disable=protected-access
        assert group.stream is None and hasattr(group, 'sdnext_onload'), 'aux components take the no-stream path and must carry the restore patch'
        group.onload_()
        assert next(module.parameters()).device.type == device.type, 'onload must still move the group'
        group.offload_()
    finally:
        sd_offload_group.devices.device = orig_device
    for name, param in module.named_parameters():
        assert param.data.data_ptr() == loaded[name].data_ptr(), f'{name} came back as a copy rather than the loaded tensor'
    assert sd_offload_group.keep_loaded_tensors(module) == 0, 'a second pass must not patch the same groups again'
    return True


class DirectReadLayer(torch.nn.Module):
    """No-split unit that hands its conv weight to a function instead of calling the conv."""
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(4, 4, 3, padding=2, groups=4, bias=False)
        self.proj = torch.nn.Linear(4, 4)

    def forward(self, x):
        x = torch.nn.functional.conv1d(x.transpose(1, 2), self.conv.weight, padding=2, groups=4)[..., :x.shape[1]].transpose(1, 2)
        return self.proj(x)


def tiny_encoder():
    import transformers

    class TinyEncoder(transformers.PreTrainedModel):
        config_class = transformers.PretrainedConfig
        _no_split_modules = ['DirectReadLayer']

        def __init__(self, config):
            super().__init__(config)
            self.embed = torch.nn.Embedding(8, 4)
            self.layers = torch.nn.ModuleList([DirectReadLayer(), DirectReadLayer()])

        def forward(self, ids):
            x = self.embed(ids)
            for layer in self.layers:
                x = layer(x)
            return x

    return TinyEncoder(transformers.PretrainedConfig()).eval()


def test_no_split_units_are_the_outermost_declared_layers():
    names = [name for name, _unit in sd_offload_group.no_split_units(tiny_encoder())]
    assert names == ['layers.0', 'layers.1'], f'got {names}'


def test_group_offload_keeps_no_split_units_whole():
    from diffusers.hooks.group_offloading import _GROUP_OFFLOADING
    device = accelerator()
    if device is None:
        return True
    module = tiny_encoder()
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        expected = module(ids)
    orig_device = sd_offload_group.devices.device
    sd_offload_group.devices.device = device
    try:
        sd_offload_group.apply_group_offload_component(module, 'text_encoder', main=False)
        with torch.no_grad():
            output = module(ids.to(device)).cpu()
        unit = module.layers[0]
        group = unit._diffusers_hook.get_hook(_GROUP_OFFLOADING).group # pylint: disable=protected-access
        assert group.modules == [unit], 'each unit must be one group'
        assert unit.conv._diffusers_hook.get_hook(_GROUP_OFFLOADING) is None, 'leaves inside a unit must not keep their own groups' # pylint: disable=protected-access
        assert module.embed._diffusers_hook.get_hook(_GROUP_OFFLOADING) is not None, 'leaves outside the units keep their groups' # pylint: disable=protected-access
    finally:
        sd_offload_group.remove_group_offload_component(module)
        sd_offload_group.devices.device = orig_device
    assert torch.allclose(output, expected, atol=1e-3), 'the offloaded encode must match the cpu encode'
    assert next(module.parameters()).device.type == 'cpu', 'the units must return to cpu after the forward'
    return True


class TeaCacheBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = torch.nn.Linear(4, 4)
        self.ff = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.ff(self.norm1(x))


class TeaCacheTransformer(torch.nn.Module):
    """Denoiser that reads the first block's norm1 from its own forward, as the TeaCache ports do."""
    def __init__(self):
        super().__init__()
        self.enable_teacache = True
        self.proj_in = torch.nn.Linear(4, 4)
        self.transformer_blocks = torch.nn.ModuleList([TeaCacheBlock(), TeaCacheBlock(), TeaCacheBlock()])
        self.modulated = None

    def forward(self, x):
        x = self.proj_in(x)
        if self.enable_teacache:
            self.modulated = self.transformer_blocks[0].norm1(x)
        for block in self.transformer_blocks:
            x = block(x)
        return x


def block_level_teacache(stream: bool):
    """Two forwards of the TeaCache-shaped denoiser under block level group offload, against the cpu forward."""
    device = accelerator()
    if device is None:
        return True
    torch.manual_seed(0)
    module = TeaCacheTransformer().eval()
    x = torch.randn(2, 4)
    with torch.no_grad():
        expected = module(x)
        expected_modulated = module.modulated
    saved = {k: getattr(shared.opts, k) for k in ('group_offload_type', 'group_offload_blocks', 'group_offload_stream', 'group_offload_pin', 'group_offload_record')}
    orig_device = sd_offload_group.devices.device
    sd_offload_group.devices.device = device
    try:
        shared.opts.data.update(group_offload_type='block_level', group_offload_blocks=1, group_offload_stream=stream, group_offload_pin=True, group_offload_record=False)
        sd_offload_group.apply_group_offload_component(module, 'transformer', main=True)
        with torch.no_grad():
            outputs = [module(x.to(device)).cpu() for _ in range(2)]
        modulated = module.modulated.cpu()
        assert getattr(module, 'sdnext_first_block_bridge', None) is not None, 'block level groups must bridge the first block'
    finally:
        sd_offload_group.remove_group_offload_component(module)
        sd_offload_group.devices.device = orig_device
        shared.opts.data.update(saved)
    assert getattr(module, 'sdnext_first_block_bridge', None) is None, 'removing the hooks must remove the bridge'
    for output in outputs:
        assert torch.allclose(output, expected, atol=1e-5), 'the offloaded forward must match the cpu forward'
    assert torch.allclose(modulated, expected_modulated, atol=1e-5), 'the first block norm read outside the block must see the real weights'
    return True


def test_block_level_teacache_reads_the_first_block():
    return block_level_teacache(stream=False)


def test_block_level_teacache_reads_the_first_block_with_streams():
    return block_level_teacache(stream=True)


# ============================================================
# get_module_names
# ============================================================

def test_module_names_reads_specs_on_modular_pipelines():
    # transformer_2 exists only in the specs, so only the specs branch can find it
    pipe = FakeModularPipe({'transformer': PlainModule(), 'vae': BridgeModule(), 'scheduler': object()}, spec_only={'transformer_2': PlainModule()})
    names = sd_offload_utils.get_module_names(pipe)
    assert names == ['transformer', 'transformer_2', 'vae'], f'got {names}'
    assert 'canvas_short_edge' not in names, 'config scalars must not be enumerated'


def test_prompt_enhancer_components_are_discovered_for_offload():
    import pipelines.model_ideogram46 as ideogram
    from unittest.mock import patch

    class FakeComponent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(block_out_channels=[1, 1])

    class FakeEncoder(FakeComponent):
        def __init__(self):
            super().__init__()
            self.adapters_enabled = False

        def enable_adapters(self):
            self.adapters_enabled = True

        def disable_adapters(self):
            self.adapters_enabled = False

    class FakeUpsampler:
        def __init__(self, text_encoder):
            self.text_encoder = text_encoder
            self.components = {'text_encoder': self.text_encoder, 'tokenizer': FakeComponent()}

        def __call__(self, *, prompt, output):
            assert self.text_encoder.adapters_enabled
            assert output == 'prompt'
            return f'{prompt} enhanced'

    text_encoder = FakeEncoder()
    upsampler = FakeUpsampler(text_encoder)
    component = ideogram.PromptEnhancerModule(upsampler, shared_text_encoder=text_encoder)
    pipe = ideogram.Ideogram46Pipeline(
        scheduler=FakeComponent(),
        vae=FakeComponent(),
        text_encoder=text_encoder,
        tokenizer=FakeComponent(),
        transformer=FakeEncoder(),
        upsampler=component,
    )
    names = sd_offload_utils.get_module_names(pipe)
    assert 'upsampler' in names, f'got {names}'
    assert pipe.components['upsampler'] is component
    assert component.text_encoder is pipe.text_encoder
    assert all(module is not component.text_encoder for module in component.modules()), 'shared encoder must not be registered twice'
    assert sd_offload_group.group_offload_role('upsampler', component) == 'ondemand'
    with patch.object(ideogram, 'shared', types.SimpleNamespace(sd_model=pipe)):
        assert ideogram.prompt_enhance('hello') == 'hello enhanced'
    assert not upsampler.text_encoder.adapters_enabled


def test_prompt_enhancer_routes_quantization_to_text_encoder():
    import pipelines.model_ideogram46 as ideogram
    from unittest.mock import patch

    class FakeComponent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(block_out_channels=[1, 1])

    class FakeEncoder(FakeComponent):
        quantization_method = 'SDNQ'

        def __init__(self):
            super().__init__()
            self.adapter_calls = []

        def load_adapter(self, *args, **kwargs):
            self.adapter_calls.append(kwargs)

    class FakeUpsampler:
        def __init__(self):
            self.text_encoder = None
            self.components = {'text_encoder': None, 'tokenizer': FakeComponent()}
            self.load_calls = []

        def load_components(self, **kwargs):
            self.load_calls.append(kwargs)

        def update_components(self, **components):
            self.components.update(components)
            for name, component in components.items():
                setattr(self, name, component)

    quantization_config = object()
    load_args = {'torch_dtype': torch.float32, 'revision': 'test-revision', 'device_map': 'cpu'}
    upsampler = FakeUpsampler()
    text_encoder = FakeEncoder()
    pipe = ideogram.Ideogram46Pipeline(
        scheduler=FakeComponent(),
        vae=FakeComponent(),
        text_encoder=text_encoder,
        tokenizer=FakeComponent(),
        transformer=FakeEncoder(),
    )

    with (
        patch.object(ideogram.model_quant, 'get_dit_args', return_value=(load_args, {'quantization_config': quantization_config})) as get_dit_args,
        patch.object(ideogram.diffusers.ModularPipeline, 'from_pretrained', return_value=upsampler) as from_pretrained,
        patch('peft.tuners.tuners_utils.cast_adapter_dtype'),
    ):
        ideogram.load_prompt_enhancer(pipe)

    get_dit_args.assert_called_once_with({}, module='TE', device_map=True, allow_quant=False)
    assert 'quantization_config' not in from_pretrained.call_args.kwargs, 'quantization must not be sent to pipeline config loading'
    assert upsampler.text_encoder is pipe.text_encoder, 'enhancer should reuse the main pipeline text encoder'
    assert len(upsampler.load_calls) == 1, f'got {len(upsampler.load_calls)} component-loading calls'
    component_args = upsampler.load_calls[0]
    assert 'quantization_config' not in component_args, 'shared text encoder must not be quantized or loaded a second time'
    assert component_args['dtype'] == ideogram.devices.dtype, f'got dtype={component_args.get("dtype")}'
    assert sd_offload_group.group_offload_role('text_encoder', text_encoder) == 'ondemand', 'autoregressive encoder should load once per prompt, not once per token'
    assert sd_offload_group.group_offload_role('upsampler', pipe.upsampler) == 'ondemand', 'enhancer head should load once per prompt, not once per token'
    assert pipe.after_prompt_encode is ideogram.offload_prompt_enhancer, 'the prompt encode seam should release the on-demand components'
    assert len(text_encoder.adapter_calls) == 2, f'got {len(text_encoder.adapter_calls)} adapter loads'
    assert all(call.get('adapter_kwargs', {}).get('cache_dir') == ideogram.shared.opts.hfcache_dir for call in text_encoder.adapter_calls), 'adapter loads must use the Hugging Face cache'
    assert all('cache_dir' not in call for call in text_encoder.adapter_calls), 'cache_dir must be passed through adapter_kwargs'
    assert text_encoder.adapter_calls[1].get('hotswap') is True, 'the second adapter load should retain hotswap behavior'
    assert pipe.text_encoder.quantization_method == 'SDNQ', 'shared text encoder should retain its quantization marker'


def test_prompt_enhancer_offloads_after_text_encoding():
    import pipelines.model_ideogram46 as ideogram
    from unittest.mock import patch

    pipe = object()
    embeddings = object()
    with (
        patch.object(ideogram, 'shared', types.SimpleNamespace(sd_model=pipe)),
        patch.object(ideogram.sd_models, 'offload_ondemand') as offload,
    ):
        result = ideogram.offload_prompt_enhancer(embeddings)

    assert result is embeddings, 'the callback must preserve encoded embeddings'
    offload.assert_called_once_with(pipe, include=['text_encoder', 'upsampler'], reason='text encode')


def test_module_names_ignores_the_component_registry_on_classic_pipelines():
    # DiffusionPipeline.components raises when its config and signature disagree
    class RaisingPipe(FakePipe):
        @property
        def components(self):
            raise ValueError('config and signature disagree')

    pipe = RaisingPipe({'transformer': PlainModule(), 'vae': BridgeModule()})
    names = sd_offload_utils.get_module_names(pipe)
    assert names == ['transformer', 'vae'], f'got {names}'


# ============================================================
# upstream markers the roles depend on
# ============================================================

def test_autoencoders_carry_the_entry_bridge():
    from diffusers import AutoencoderKL, VQModel
    missing = [cls.__name__ for cls in (AutoencoderKL, VQModel) if not sd_offload_group.has_entry_bridge(cls)]
    assert not missing, f'no entry bridge detected on {missing}'


def test_denoisers_do_not_carry_the_entry_bridge():
    from diffusers import SD3Transformer2DModel, UNet2DConditionModel
    bridged = [cls.__name__ for cls in (UNet2DConditionModel, SD3Transformer2DModel) if sd_offload_group.has_entry_bridge(cls)]
    assert not bridged, f'entry bridge detected on denoisers {bridged}'


def test_upstream_still_opts_hunyuandit_out_of_group_offload():
    from diffusers import HunyuanDiT2DModel
    assert hasattr(HunyuanDiT2DModel, '_supports_group_offloading'), 'upstream renamed the opt-out attribute the roles read'
    assert HunyuanDiT2DModel._supports_group_offloading is False, 'upstream now supports HunyuanDiT group offload, so its ondemand route can go' # pylint: disable=protected-access


def test_mageflow_vae_carries_the_entry_bridge():
    from pipelines.mageflow.autoencoder_mage_vae import AutoencoderMageVAE
    assert sd_offload_group.has_entry_bridge(AutoencoderMageVAE), 'the mageflow vae lost its entry decorators'


# ============================================================
# Inventory audit: what happens to every component sdnext registers
# ============================================================

inventory_cache = None
inventory_aux_only = [] # pipelines that legitimately have no per-step component
inventory_extra_pipelines = ['AnimateDiffPipeline', 'AnimateDiffSDXLPipeline'] # reached through scripts rather than the model registry
never_default_22gb = 'CLIPTextModel, CLIPTextModelWithProjection, AutoencoderKL' # the shipped >=22 GB default from modules/shared_defaults.py


def flatten_annotation(ann):
    origin = typing.get_origin(ann)
    if origin in (typing.Union, types.UnionType):
        flat = []
        for arg in typing.get_args(ann):
            flat.extend(flatten_annotation(arg))
        return flat
    return [ann] if isinstance(ann, type) else []


def pipeline_component_slots(cls):
    """slot -> component classes from the init annotations, or from the component specs on modular pipelines."""
    slots = []
    try:
        hints = typing.get_type_hints(cls.__init__)
    except Exception:
        hints = {}
    for slot, ann in hints.items():
        if slot == 'return':
            continue
        slots.extend((slot, comp) for comp in flatten_annotation(ann) if issubclass(comp, torch.nn.Module))
    if slots:
        return slots
    try: # modular pipelines annotate no components; their specs carry the classes
        specs = cls()._component_specs # pylint: disable=protected-access
    except Exception:
        return []
    for slot, spec in specs.items():
        comp = getattr(spec, 'type_hint', None)
        if isinstance(comp, type) and issubclass(comp, torch.nn.Module):
            slots.append((slot, comp))
    return slots


def collect_inventory():
    """(pipeline class name, slot, component class) for every registered pipeline, plus the entries that cannot be audited statically."""
    import diffusers
    from modules import shared_items
    from modules.video_models import models_def
    classes = {}
    unaudited = []
    for name, cls in shared_items.pipelines.items():
        if name in ('Autodetect', 'AutoPipeline', 'Diffusion'):
            continue
        if not isinstance(cls, type) or cls.__name__ == 'OnlinePipeline':
            unaudited.append(name)
            continue
        classes[cls.__name__] = cls
    for family in models_def.models.values():
        for model in family:
            cls = getattr(diffusers, model.repo_cls, None) if model.repo_cls else None
            if cls is not None:
                classes[cls.__name__] = cls
            elif model.repo_cls:
                unaudited.append(model.repo_cls)
    for name in inventory_extra_pipelines:
        cls = getattr(diffusers, name, None)
        if cls is not None:
            classes[cls.__name__] = cls
        else:
            unaudited.append(name)
    rows = []
    for cls_name, cls in sorted(classes.items()):
        slots = pipeline_component_slots(cls)
        if slots:
            rows.extend((cls_name, slot, comp) for slot, comp in slots)
        else:
            unaudited.append(cls_name)
    return rows, sorted(set(unaudited))


def get_inventory():
    global inventory_cache # pylint: disable=global-statement
    if inventory_cache is None:
        inventory_cache = collect_inventory()
    return inventory_cache


def weightless(cls):
    """Instance with no weights: the role function reads only structure, never parameters."""
    try:
        return cls.__new__(cls)
    except Exception:
        return cls


def inventory_roles(never=''):
    rows, _unaudited = get_inventory()
    saved = (shared.opts.diffusers_offload_never, shared.opts.models_not_to_offload)
    shared.opts.diffusers_offload_never = never
    shared.opts.models_not_to_offload = ''
    try:
        return {(pipe, slot, comp.__name__): sd_offload_group.group_offload_role(slot, weightless(comp)) for pipe, slot, comp in rows}
    finally:
        shared.opts.diffusers_offload_never, shared.opts.models_not_to_offload = saved


def emit_inventory_table():
    _rows, unaudited = get_inventory()
    roles = inventory_roles()
    pipes = {}
    for (pipe, slot, _comp), role in roles.items():
        pipes.setdefault(pipe, set()).add(f'{slot}:{role}')
    for pipe in sorted(pipes):
        log.info(f'  {pipe}: ' + ' '.join(sorted(pipes[pipe])))
    flips = sorted(key for key, role in inventory_roles(never=never_default_22gb).items() if roles[key] != role)
    for pipe, slot, comp in flips:
        log.info(f'  resident under the 22 GB default: {pipe}.{slot} ({comp})')
    log.info(f'  pipelines={len(pipes)} components={len(roles)} flips={len(flips)} unaudited={unaudited}')


def test_inventory_covers_the_registered_pipelines():
    rows, _unaudited = get_inventory()
    covered = {pipe for pipe, _slot, _comp in rows}
    assert len(covered) >= 40, f'inventory shrank to {len(covered)} pipelines'
    assert len(rows) >= 150, f'inventory shrank to {len(rows)} component rows'


def test_inventory_has_no_undecorated_entry_points():
    # with empty exclusion settings, resident can only come from the missing-bridge arm
    stranded = sorted(f'{pipe}.{slot} ({comp})' for (pipe, slot, comp), role in inventory_roles().items() if role == 'resident')
    assert not stranded, f'components with encode or decode but no entry bridge: {stranded}'


def test_inventory_optouts_take_ondemand():
    rows, _unaudited = get_inventory()
    roles = inventory_roles()
    wrong = sorted({f'{pipe}.{slot} ({comp.__name__})' for pipe, slot, comp in rows if getattr(comp, '_supports_group_offloading', True) is False and roles[(pipe, slot, comp.__name__)] != 'ondemand'})
    assert not wrong, f'opted-out classes not routed on-demand: {wrong}'


def test_inventory_every_pipeline_has_a_denoiser():
    # a denoiser placed on-demand by an upstream opt-out counts; a denoiser slot missing from group_offload_main does not
    rows, _unaudited = get_inventory()
    roles = inventory_roles()
    placed = {pipe for pipe, slot, comp in rows if roles[(pipe, slot, comp.__name__)] == 'main' or getattr(comp, '_supports_group_offloading', True) is False}
    missing = sorted({pipe for pipe, _slot, _comp in rows} - placed - set(inventory_aux_only))
    assert not missing, f'no component takes the per-step profile in: {missing}'


# ============================================================
# Runner
# ============================================================

def run_all():
    log.warning('=== group_offload_role ===')
    cat = category('role')
    for fn in [
        test_role_table,
        test_role_bridge_overrides_denoiser_slot_name,
        test_role_upstream_optout_overrides_denoiser_slot_name,
        test_role_undecorated_entry_points_stay_resident,
        test_role_unknown_component_is_aux,
        test_role_never_offload_list_matches_a_class_name,
        test_role_never_offload_list_matches_a_component_name,
        test_role_excluded_model_type_stays_resident,
        test_role_empty_exclusions_match_nothing,
        test_role_main_list_has_no_encoder_names,
    ]:
        run_test(cat, fn)

    log.warning('=== dispatch ===')
    cat = category('dispatch')
    for fn in [
        test_dispatch_is_one_arm_per_component,
        test_dispatch_skips_non_modules,
        test_stats_report_once_per_component,
        test_ondemand_list_tracks_the_stamps,
        test_force_sweep_moves_only_stamped_components,
        test_reapply_after_clearing_the_never_list_restores_hooks,
    ]:
        run_test(cat, fn)

    log.warning('=== on-demand placement ===')
    cat = category('ondemand')
    for fn in [
        test_ondemand_apply_returns_bool_and_is_idempotent,
        test_ondemand_apply_leaves_weights_on_cpu,
        test_ondemand_hook_exposes_execution_device,
        test_resident_placement_clears_the_ondemand_stamp,
        test_ondemand_offload_hands_back_the_loaded_tensors,
        test_ondemand_moves_inputs_to_execution_device,
        test_hook_removal_hands_an_onloaded_module_back,
        test_group_offload_hands_back_the_loaded_tensors,
        test_no_split_units_are_the_outermost_declared_layers,
        test_group_offload_keeps_no_split_units_whole,
        test_block_level_teacache_reads_the_first_block,
        test_block_level_teacache_reads_the_first_block_with_streams,
    ]:
        run_test(cat, fn)

    log.warning('=== enumeration ===')
    cat = category('enumeration')
    for fn in [
        test_module_names_reads_specs_on_modular_pipelines,
        test_prompt_enhancer_components_are_discovered_for_offload,
        test_prompt_enhancer_routes_quantization_to_text_encoder,
        test_prompt_enhancer_offloads_after_text_encoding,
        test_module_names_ignores_the_component_registry_on_classic_pipelines,
    ]:
        run_test(cat, fn)

    log.warning('=== upstream markers ===')
    cat = category('upstream')
    for fn in [
        test_autoencoders_carry_the_entry_bridge,
        test_denoisers_do_not_carry_the_entry_bridge,
        test_upstream_still_opts_hunyuandit_out_of_group_offload,
        test_mageflow_vae_carries_the_entry_bridge,
    ]:
        run_test(cat, fn)

    log.warning('=== inventory audit ===')
    cat = category('inventory')
    try:
        emit_inventory_table()
    except Exception as e:
        record(cat, False, 'emit_inventory_table', f'exception: {e}')
    for fn in [
        test_inventory_covers_the_registered_pipelines,
        test_inventory_has_no_undecorated_entry_points,
        test_inventory_optouts_take_ondemand,
        test_inventory_every_pipeline_has_a_denoiser,
    ]:
        run_test(cat, fn)

    log.warning('=== Results ===')
    total_passed = 0
    total_failed = 0
    for cat_name, info in results.items():
        ok = info['failed'] == 0
        status = 'PASS' if ok else 'FAIL'
        log.info(f"  {cat_name}: {info['passed']} passed, {info['failed']} failed [{status}]")
        total_passed += info['passed']
        total_failed += info['failed']
    log.warning(f'Total: {total_passed} passed, {total_failed} failed')
    return total_failed == 0


if __name__ == '__main__':
    import time
    t0 = time.time()
    ok = run_all()
    log.warning(f'Total time: {time.time() - t0:.2f}s')
    sys.exit(0 if ok else 1)
