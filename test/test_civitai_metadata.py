import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from modules.civitai import metadata_civitai


class TestCivitAIMetadata(unittest.TestCase):
    def test_finetune_uses_unet_hash_cache_key(self):
        item = {'filename': '/models/UNET/example.safetensors', 'name': 'example'}
        self.assertEqual(metadata_civitai.cache_title('finetune', item), 'unet/example')

    def test_existing_sidecar_without_preview_is_not_rescanned(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model = Path(temp_dir) / 'example.safetensors'
            model.touch()
            model.with_suffix('.json').write_text('{}', encoding='utf-8')
            download_module = SimpleNamespace(
                preview_has_parameters=lambda _preview: False,
                resolve_preview_file=lambda _item: None,
            )
            item = {'filename': str(model), 'preview': 'file:///missing.png'}
            with patch.dict(sys.modules, {'modules.civitai.download_civitai': download_module}):
                self.assertFalse(metadata_civitai.needs_metadata(item))

    def test_missing_sidecar_and_preview_parameters_remain_pending(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model = Path(temp_dir) / 'example.safetensors'
            model.touch()
            download_module = SimpleNamespace(
                preview_has_parameters=lambda _preview: False,
                resolve_preview_file=lambda _item: 'preview.png',
            )
            item = {'filename': str(model), 'preview': 'file:///preview.png'}
            with patch.dict(sys.modules, {'modules.civitai.download_civitai': download_module}):
                self.assertTrue(metadata_civitai.needs_metadata(item))
                model.with_suffix('.json').write_text('{}', encoding='utf-8')
                self.assertTrue(metadata_civitai.needs_metadata(item))


if __name__ == '__main__':
    unittest.main()
