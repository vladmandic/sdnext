import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules import shared, sd_models, sd_vae
from modules.api import endpoints
from modules.ui_extra_networks_vae import ExtraNetworksPageVAEs


class TestVaeListing(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model_path = directory / 'models' / 'Stable-diffusion'
        self.model_vae_dir = model_path / 'VAE'
        self.vae_dir = directory / 'custom-vae'
        self.ckpt_dir = directory / 'checkpoints'
        self.enterContext(patch.object(sd_models, 'model_path', str(model_path)))
        self.enterContext(patch.dict(shared.opts.data, vae_dir=str(self.vae_dir), ckpt_dir=str(self.ckpt_dir)))
        self.enterContext(patch.multiple(sd_vae, vae_dict={}, vae_path=str(self.vae_dir)))

    @staticmethod
    def touch(directory, name):
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def test_refresh_lists_configured_vaes(self):
        lower = self.touch(self.vae_dir, 'lower.safetensors')
        upper = self.touch(self.vae_dir, 'UPPER.SAFETENSORS')
        mixed = self.touch(self.vae_dir, 'nested/mixed.SaFeTeNsOrS')
        config = self.touch(self.vae_dir, 'folder/config.JsOn')
        legacy = self.touch(self.vae_dir, 'legacy.vae.pt')

        vaes = sd_vae.refresh_vae_list()

        self.assertEqual(vaes.get(lower.name), str(lower))
        self.assertNotIn(legacy.name, vaes)
        self.assertEqual(vaes.get(upper.name), str(upper))
        self.assertEqual(vaes.get(mixed.name), str(mixed))
        self.assertEqual(vaes.get(config.parent.name), str(config.parent))

    def test_model_vae_and_checkpoint_dirs_require_compound_weight_suffix(self):
        upper = self.touch(self.model_vae_dir, 'UPPER.VAE.SAFETENSORS')
        plain = self.touch(self.model_vae_dir, 'plain.SAFETENSORS')
        mixed = self.touch(self.ckpt_dir, 'mixed.VaE.safetensors')
        checkpoint = self.touch(self.ckpt_dir, 'checkpoint.safetensors')

        vaes = sd_vae.refresh_vae_list()

        self.assertNotIn(plain.name, vaes)
        self.assertNotIn(checkpoint.name, vaes)
        self.assertEqual(vaes.get(mixed.name), str(mixed))
        self.assertEqual(vaes.get(upper.name), str(upper))

    def test_vae_api_lists_added_file_after_refresh(self):
        upper = self.touch(self.vae_dir, 'UPPER.SAFETENSORS')

        self.assertEqual(endpoints.post_refresh_vae().status_code, 204)
        self.assertEqual(endpoints.get_sd_vaes(), [{'model_name': upper.name, 'filename': str(upper)}])

        upper.unlink()
        self.assertEqual(endpoints.post_refresh_vae().status_code, 204)
        self.assertEqual(endpoints.get_sd_vaes(), [])

    def test_extra_network_details_lists_vae_after_refresh(self):
        upper = self.touch(self.vae_dir, 'UPPER.SAFETENSORS')
        page = ExtraNetworksPageVAEs()
        page.refresh()
        page.create_items('txt2img')

        with patch.object(shared, 'extra_networks', [page]):
            result = endpoints.get_extra_network_details(page='vae', name=upper.name)

        self.assertEqual([(item['title'], item['filename']) for item in result['items']], [(upper.name, str(upper))])


if __name__ == '__main__':
    unittest.main()
