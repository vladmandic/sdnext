import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.exceptions import HTTPException

from modules import shared
from modules.api import helpers


class TestAPIValidatePath(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory(suffix='-validate-path')
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name).resolve()
        self.root = root
        self.allowed = root / 'outputs'
        self.allowed.mkdir()

        # symlinked folder registered as an allowed entry itself (gallery folder case)
        self.link_target = root / 'target'
        self.link_target.mkdir()
        (self.link_target / 'image.png').write_bytes(b'x')
        self.linked = root / 'linked'
        self.linked.symlink_to(self.link_target, target_is_directory=True)

        # symlinked child inside a real allowed parent
        self.child_target = root / 'child-target'
        self.child_target.mkdir()
        self.child_link = self.allowed / 'save'
        self.child_link.symlink_to(self.child_target, target_is_directory=True)

        # symlink pointing outside the allowed root
        self.outside = root / 'outside'
        self.outside.mkdir()
        (self.outside / 'secret.txt').write_text('s', encoding='utf-8')
        self.escape = self.allowed / 'escape'
        self.escape.symlink_to(self.outside, target_is_directory=True)

        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(root)

    def test_accepts_allowed_folder_reached_through_symlink(self):
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=['linked'])):
            out = helpers.validate_path('linked', allowed_folder=True)
        self.assertEqual(Path(out), self.link_target)

    def test_accepts_symlinked_child_of_allowed_parent(self):
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])):
            out = helpers.validate_path('outputs/save', allowed_folder=True)
        self.assertEqual(Path(out), self.child_target)

    def test_accepts_symlink_escape_under_allowed_root(self):
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])):
            out = helpers.validate_path('outputs/escape/secret.txt', allowed_file=True)
        self.assertEqual(Path(out), self.outside / 'secret.txt')

    def test_rejects_folder_outside_allowed(self):
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])):
            with self.assertRaises(HTTPException) as ctx:
                helpers.validate_path(str(self.link_target), allowed_folder=True)
        self.assertEqual(ctx.exception.status_code, 403)

    def test_rejects_sibling_path(self):
        # sanitize_filename drops '..' segments, so a path outside the allowed root stays outside
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])):
            with self.assertRaises(HTTPException) as ctx:
                helpers.validate_path('outside/secret.txt', allowed_file=True)
        self.assertEqual(ctx.exception.status_code, 403)


if __name__ == '__main__':
    unittest.main()
