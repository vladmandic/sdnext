import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from modules import hidiffusion, modeldata


class FakeUNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidiffusion = True
        self.info = {'hooks': []}


class TestHiDiffusionUnapply(unittest.TestCase):
    def test_unapply_skips_model_without_hidiffusion_info(self):
        pipe = SimpleNamespace(unet=SimpleNamespace(hidiffusion=True), hidiffusion=True)
        with patch.object(modeldata.model_data, 'sd_model', SimpleNamespace(pipe=pipe)):
            hidiffusion.unapply()

        self.assertTrue(pipe.unet.hidiffusion)
        self.assertTrue(pipe.hidiffusion)

    def test_unapply_removes_patch_and_clears_flags(self):
        pipe = SimpleNamespace(unet=FakeUNet(), hidiffusion=True)
        with patch.object(modeldata.model_data, 'sd_model', SimpleNamespace(pipe=pipe)):
            hidiffusion.unapply()

        self.assertFalse(hasattr(pipe.unet, 'info'))
        self.assertFalse(pipe.unet.hidiffusion)
        self.assertFalse(pipe.hidiffusion)


if __name__ == '__main__':
    unittest.main()
