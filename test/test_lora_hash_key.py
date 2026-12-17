import hashlib
import os
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from modules import hashes, shared, sd_checkpoint
from modules.civitai.filemanage_civitai import hash_cache_path, hash_cache_stale, hash_cache_title
from modules.lora.network import NetworkOnDisk


MTIME = 1_700_000_000


class TestLoraHashKey(unittest.TestCase):
    lora_dir: Path

    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))  # pylint: disable=consider-using-with
        self.lora_dir = directory / 'lora'
        self.enterContext(patch.multiple(shared.cmd_opts, lora_dir=str(self.lora_dir), no_hashing=False, no_metadata=False))
        self.enterContext(patch.multiple(hashes, cache_filename=str(directory / 'cache.json'), _data=defaultdict(hashes.HashStore)))
        self.enterContext(patch.multiple(sd_checkpoint, sd_metadata={}, sd_metadata_pending=0, sd_metadata_timer=0.0))

    def write_lora(self, name, payload):
        filename = self.lora_dir / name
        filename.parent.mkdir(parents=True, exist_ok=True)
        if filename.suffix == '.safetensors':
            save_file({'weight': torch.tensor(list(payload), dtype=torch.uint8, device='cpu')}, str(filename))
        else:
            filename.write_bytes(payload)
        os.utime(filename, (MTIME, MTIME))
        return filename

    def assert_hashes_survive_reload(self, files):
        expected = [(self.write_lora(name, payload), hashlib.sha256(payload).hexdigest()) for name, payload in files.items()]
        self.assertEqual({filename.stat().st_mtime for filename, _ in expected}, {MTIME})
        entries = [(NetworkOnDisk(filename.stem, str(filename)), digest) for filename, digest in expected]
        for entry, digest in entries:
            with self.subTest(filename=entry.filename, phase='initial read_hash'):
                entry.read_hash()
                self.assertEqual(entry.hash, digest)

        hashes.cache().clear()
        hashes.cache('hashes-addnet').clear()
        hashes.load_cache()
        for filename, digest in expected:
            with self.subTest(filename=filename, phase='cache reload'):
                entry = NetworkOnDisk(filename.stem, str(filename))
                self.assertEqual(entry.hash, digest)
                self.assertEqual(entry.shorthash, digest[:8])

    def test_same_basename_safetensors(self):
        self.assert_hashes_survive_reload({'a/same.safetensors': b'first payload', 'b/same.safetensors': b'second payload'})

    def test_single_file(self):
        self.assert_hashes_survive_reload({'single.safetensors': b'single payload'})

    def test_legacy_basename_is_ignored(self):
        for store in (hashes.cache(), hashes.cache('hashes-addnet')):
            store.add_hash('lora/same', MTIME, hashlib.sha256(b'legacy').hexdigest())
        self.assert_hashes_survive_reload({'same.safetensors': b'new payload', 'same.ckpt': b'checkpoint file'})

    def test_civitai_file_hash(self):
        filename = self.write_lora('a/same.safetensors', b'payload')
        NetworkOnDisk('same', str(filename)).read_hash()
        title = hash_cache_title('lora', str(filename))
        assert title is not None
        digest = hashlib.sha256(filename.read_bytes()).hexdigest()
        hashes.cache().add_hash(title, MTIME, digest)
        self.assertEqual(NetworkOnDisk('same', str(filename)).hash, digest)
        self.assertEqual(title, 'lora/file/a/same.safetensors')
        self.assertEqual(hash_cache_path(title), str(filename))
        self.assertFalse(hash_cache_stale(title))
        self.assertIsNone(hash_cache_path('lora/same'))
        filename.unlink()
        self.assertTrue(hash_cache_stale(title))


if __name__ == '__main__':
    unittest.main()
