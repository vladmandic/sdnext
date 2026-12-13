import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import torch

from modules import shared
from modules import devices, sd_offload_aux


class TestAuxOffloadMoves(unittest.TestCase):
    def test_move_aux_to_gpu_moves_mixed_device_model(self):
        class MixedDeviceModel(torch.nn.Module):
            @property
            def device(self):
                return torch.device('meta')

            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(2, 2)

        model = MixedDeviceModel()
        entry = sd_offload_aux.AuxModel(model=model, name='test', size=0)

        with (
            patch.dict(sd_offload_aux.aux_models, {'test': entry}),
            patch.object(devices, 'device', torch.device('meta')),
            patch.dict(shared.opts.data, {'diffusers_offload_streams': False}),
            patch.object(type(shared), 'sd_loaded', new_callable=PropertyMock, return_value=False),
        ):
            sd_offload_aux.move_aux_to_gpu('test')
            self.assertTrue(all(parameter.device.type == 'meta' for parameter in model.parameters()))

    def test_unload_aux_calls_owner_callback_and_deregisters(self):
        model = torch.nn.Linear(2, 2)
        owner = type('Owner', (), {'model': model})()

        def unload():
            owner.model.to(devices.cpu)
            owner.model = None

        with (
            patch.dict(sd_offload_aux.aux_models, clear=True),
            patch.object(devices, 'torch_gc'),
        ):
            sd_offload_aux.register_aux('test', model, unload_callback=unload)
            sd_offload_aux.unload_aux_all()

            self.assertIsNone(owner.model)
            self.assertNotIn('test', sd_offload_aux.aux_models)

    def test_unload_aux_fallback_moves_model_before_deregistering(self):
        model = torch.nn.Linear(2, 2)
        with (
            patch.dict(sd_offload_aux.aux_models, clear=True),
            patch.object(sd_offload_aux, '_do_move_to_cpu') as move,
            patch.object(devices, 'torch_gc'),
        ):
            sd_offload_aux.register_aux('test', model)
            entry_size = sd_offload_aux.aux_models['test'].size
            sd_offload_aux.unload_aux('test')

            move.assert_called_once_with(model, 'aux:unload:test', entry_size)
            self.assertNotIn('test', sd_offload_aux.aux_models)

    def test_offload_aux_all_releases_callback_only_resource(self):
        owner = SimpleNamespace(session=object())

        def unload():
            owner.session = None
            sd_offload_aux.deregister_aux('test')

        with patch.dict(sd_offload_aux.aux_models, clear=True):
            sd_offload_aux.register_aux('test', None, unload_callback=unload, offload_callback=unload)
            sd_offload_aux.offload_aux_all()

            self.assertIsNone(owner.session)
            self.assertNotIn('test', sd_offload_aux.aux_models)


if __name__ == '__main__':
    unittest.main()
