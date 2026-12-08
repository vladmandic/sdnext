import importlib.util
import inspect
import unittest
from unittest.mock import patch

import torch
import accelerate.hooks

from modules.intel import torch_tweak


class FakeOnlineTunedModule:
    def __init__(self, module, name):
        self.module = module
        self.name = name
        self.resets = 0

    def __call__(self, *args, **kwargs):
        return "tuned"

    def reset(self):
        self.resets += 1


class Component(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, sample, timestep=None, return_dict=True): # pylint: disable=unused-argument
        return self.linear(sample)


class MoveToXpuHook(accelerate.hooks.ModelHook):
    def pre_forward(self, module, *args, **kwargs):
        module.to("xpu")
        return args, kwargs


TORCH_TWEAK_ON_XPU = importlib.util.find_spec("torch_tweak") is not None and hasattr(torch, "xpu") and torch.xpu.is_available()


@unittest.skipUnless(TORCH_TWEAK_ON_XPU, "needs torch-tweak and an Intel GPU")
class TestTorchTweakModule(unittest.TestCase):
    def setUp(self):
        import torch_tweak.torch
        self.created = []

        def create(module, name):
            self.created.append(FakeOnlineTunedModule(module, name))
            return self.created[-1]

        patcher = patch.object(torch_tweak.torch, "OnlineTunedModule", create)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_tweaked_module_keeps_its_class_and_forward_signature(self):
        component = Component()
        signature = inspect.signature(component.forward)

        tweaked = torch_tweak.tweak_module(component, "unet")

        self.assertEqual((type(tweaked), inspect.signature(tweaked.forward)), (Component, signature))

    def test_calls_with_weights_on_the_xpu_go_through_torch_tweak(self):
        component = torch_tweak.tweak_module(Component().to("xpu"), "unet")

        result = component(torch.zeros(1, 4, device="xpu"))

        self.assertEqual(result, "tuned")

    def test_calls_with_weights_off_the_xpu_run_the_component(self):
        component = torch_tweak.tweak_module(Component(), "unet")

        result = component(torch.zeros(1, 4))

        self.assertEqual((result.shape, self.created), ((1, 4), []))

    def test_torch_tweak_runs_the_forward_of_the_class(self):
        component = torch_tweak.tweak_module(Component().to("xpu"), "unet")
        component(torch.zeros(1, 4, device="xpu"))

        result = self.created[0].module(torch.zeros(1, 4, device="xpu"))

        self.assertEqual(result.shape, (1, 4))

    def test_offload_hook_moves_the_weights_before_torch_tweak_checks_them(self):
        component = Component()
        accelerate.hooks.add_hook_to_module(component, MoveToXpuHook())
        torch_tweak.tweak_module(component, "unet")

        result = component(torch.zeros(1, 4, device="xpu"))

        self.assertEqual(result, "tuned")

    def test_weights_leaving_the_xpu_drop_the_tuned_shapes(self):
        component = torch_tweak.tweak_module(Component().to("xpu"), "unet")
        component(torch.zeros(1, 4, device="xpu"))
        component.to("cpu")

        component(torch.zeros(1, 4))

        self.assertEqual(self.created[0].resets, 1)

    def test_reset_drops_the_tuned_shapes_of_every_tweaked_module(self):
        components = [torch_tweak.tweak_module(Component().to("xpu"), name) for name in ("unet", "vae_decoder")]
        for component in components:
            component(torch.zeros(1, 4, device="xpu"))

        torch_tweak.reset_torch_tweak()

        self.assertEqual([tuned.resets for tuned in self.created], [1, 1])

    def test_tweaking_a_tweaked_module_again_keeps_one_torch_tweak(self):
        component = torch_tweak.tweak_module(Component().to("xpu"), "unet")
        torch_tweak.tweak_module(component, "unet")

        component(torch.zeros(1, 4, device="xpu"))

        self.assertEqual(len(self.created), 1)

    def test_compile_with_offload_leaves_the_component_untuned(self):
        component = Component().to("xpu")

        torch_tweak.compile_torch_tweak(component, ["Model"], apply_to_components=False, offload_mode="balanced")

        self.assertNotIn("_torch_tweak", component.__dict__)

    def test_compile_without_offload_tunes_the_component(self):
        component = Component().to("xpu")

        torch_tweak.compile_torch_tweak(component, ["Model"], apply_to_components=False, offload_mode="none")

        self.assertIn("_torch_tweak", component.__dict__)

    def test_bound_method_is_returned_unchanged(self):
        component = Component()

        self.assertEqual(torch_tweak.tweak_module(component.forward, "vae_decode"), component.forward)


class TestLoraStackFlip(unittest.TestCase):
    def test_lora_flip_between_steps_drops_the_tuned_shapes(self):
        from modules.lora import lora_stack
        flip = {'finalized': True, 'flips': {3: ('layer',)}, 'entries': {}}

        with patch.dict(lora_stack.state, flip), patch.object(torch_tweak, "reset_torch_tweak") as reset:
            lora_stack.on_step(3)

        reset.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
