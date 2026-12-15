import unittest
from unittest.mock import Mock, patch

from modules.options import OptionInfo
from modules.options_handler import Options, cmd_opts


class TestOptionsFreeze(unittest.TestCase):
    callback: Mock
    opts: Options

    def setUp(self):
        self.callback = Mock()
        self.enterContext(patch.object(cmd_opts, 'freeze', False))
        info = OptionInfo('jpg', 'Image file format', onchange=self.callback)
        with patch.object(Options, 'load'):
            self.opts = Options({'samples_format': info})

    def test_frozen_write_is_rejected(self):
        with patch.object(cmd_opts, 'freeze', True):
            updated = self.opts.set('samples_format', 'png')

        self.assertEqual(self.opts.samples_format, 'jpg')
        self.assertFalse(updated)
        self.callback.assert_not_called()

    def test_writable_write_runs_callback(self):
        self.assertTrue(self.opts.set('samples_format', 'png'))
        self.assertEqual(self.opts.samples_format, 'png')
        self.callback.assert_called_once_with()

    def test_noop_skips_callback(self):
        self.assertFalse(self.opts.set('samples_format', 'jpg'))
        self.assertEqual(self.opts.samples_format, 'jpg')
        self.callback.assert_not_called()

    def test_forced_writable_noop_runs_callback(self):
        self.assertTrue(self.opts.set('samples_format', 'jpg', force=True))
        self.assertEqual(self.opts.samples_format, 'jpg')
        self.callback.assert_called_once_with()

    def test_forced_frozen_noop_is_rejected(self):
        with patch.object(cmd_opts, 'freeze', True):
            updated = self.opts.set('samples_format', 'jpg', force=True)

        self.assertEqual(self.opts.samples_format, 'jpg')
        self.assertFalse(updated)
        self.callback.assert_not_called()


if __name__ == '__main__':
    unittest.main()
