import unittest
import weakref

import torch

from modules.lora import lora_stack


class TestLoraStack(unittest.TestCase):
    def test_lora_factor_flip_bumps_the_parameter_version(self):
        class FactorModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.svd_up = torch.nn.Parameter(torch.zeros(4, 4))

        module = FactorModule()
        entry = {
            'module': weakref.ref(module),
            'kind': 'factor',
            'segments': ((0, 2), (2, 4), False),
            'stash': (torch.ones(4, 2), torch.ones(4, 2)),
        }
        version = module.svd_up._version # pylint: disable=protected-access
        lora_stack.apply_selection('layer', entry, 1)
        self.assertGreater(module.svd_up._version, version) # pylint: disable=protected-access

    def test_lora_factor_flip_writes_inference_tensor(self):
        with torch.inference_mode():
            module = torch.nn.Module()
            module.svd_up = torch.nn.Parameter(torch.zeros(4, 4), requires_grad=False)

        self.assertTrue(module.svd_up.is_inference())
        entry = {
            'module': weakref.ref(module),
            'kind': 'factor',
            'segments': ((0, 2), (2, 4), False),
            'stash': (torch.ones(4, 2), torch.ones(4, 2)),
        }
        lora_stack.apply_selection('layer', entry, 1)
        expected = torch.zeros(4, 4)
        expected[:, 2:4] = 1
        self.assertTrue(torch.equal(module.svd_up, expected))


if __name__ == '__main__':
    unittest.main()
