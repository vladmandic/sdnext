import hashlib
import os
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from modules import hashes, shared


INITIAL_MTIME = 1_700_000_000
CACHE_KEY = 'checkpoint/models/model.safetensors'


class TestHashCacheMtime(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = directory / 'model.safetensors'
        self.enterContext(patch.object(hashes, 'cache_filename', str(directory / 'cache.json')))
        self.enterContext(patch.object(hashes, '_data', defaultdict(hashes.HashStore)))
        self.enterContext(patch.object(shared.cmd_opts, 'no_hashing', False))

        contents = b'original model'
        self.model.write_bytes(contents)
        os.utime(self.model, (INITIAL_MTIME, INITIAL_MTIME))
        self.initial_hash = hashlib.sha256(contents).hexdigest()
        self.assertEqual(hashes.sha256(str(self.model), CACHE_KEY), self.initial_hash)
        hashes.cache().clear()
        hashes.load_cache()
        self.assertEqual(hashes.sha256_from_cache(str(self.model), CACHE_KEY), self.initial_hash)

    def _assert_rehashes(self, mtime):
        contents = b'replaced model'
        replacement = self.model.with_name('replacement.safetensors')
        replacement.write_bytes(contents)
        os.utime(replacement, (mtime, mtime))
        replacement.replace(self.model)

        cached_before_hashing = hashes.sha256_from_cache(str(self.model), CACHE_KEY)
        expected_hash = hashlib.sha256(contents).hexdigest()
        self.assertEqual(hashes.sha256(str(self.model), CACHE_KEY), expected_hash)
        self.assertIsNone(cached_before_hashing)
        self.assertEqual(hashes.sha256_from_cache(str(self.model), CACHE_KEY), expected_hash)

    def test_older_replacement_rehashes(self):
        self._assert_rehashes(INITIAL_MTIME - 60)

    def test_newer_replacement_rehashes(self):
        self._assert_rehashes(INITIAL_MTIME + 60)

    def test_unchanged_file_hits_cache(self):
        with patch.object(hashes, 'calculate_sha256', wraps=hashes.calculate_sha256) as calculate:
            self.assertEqual(hashes.sha256(str(self.model), CACHE_KEY), self.initial_hash)
            calculate.assert_not_called()

    def test_unet_lookup_by_name(self):
        name = self.model.stem
        title = f'unet/{name}'
        hashes.sha256(str(self.model), title)
        self.assertEqual(hashes.sha256_from_cache(name, title), self.initial_hash)

    def test_snapshot_directory_hits_cache(self):
        snapshot = self.model.parent / 'models--org--repo' / 'snapshots' / 'abc123'
        snapshot.mkdir(parents=True)
        title = 'checkpoint/Diffusers/org/repo'
        self.assertEqual(hashes.sha256(str(snapshot), title), snapshot.name)
        self.assertEqual(hashes.sha256_from_cache(str(snapshot), title), snapshot.name)


if __name__ == '__main__':
    unittest.main()
