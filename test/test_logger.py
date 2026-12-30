import json
import logging
import os
import unittest
from contextlib import nullcontext
from io import StringIO
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from rich.console import Console
from tqdm import tqdm

from modules import logger
from modules.logger import TqdmRichHandler


class TestTqdmRichHandler(unittest.TestCase):
    def test_emit_does_not_create_lock_when_no_bars_are_active(self):
        output = StringIO()
        handler = TqdmRichHandler(show_time=False, console=Console(file=output))
        record = logging.LogRecord('test', logging.INFO, '', 0, 'message', (), None)

        with patch.object(tqdm, '_lock', None, create=True), \
                patch.object(tqdm, '_instances', []), \
                patch('tqdm.tqdm.get_lock') as get_lock, \
                patch('tqdm.tqdm.external_write_mode') as external_write_mode:
            handler.emit(record)

        get_lock.assert_not_called()
        external_write_mode.assert_not_called()
        self.assertIn('message', output.getvalue())

    def test_emit_uses_external_write_mode_when_bars_are_active(self):
        output = StringIO()
        handler = TqdmRichHandler(show_time=False, console=Console(file=output))
        record = logging.LogRecord('test', logging.INFO, '', 0, 'message', (), None)

        with patch.object(tqdm, '_instances', [object()]), \
                patch('tqdm.tqdm.external_write_mode', return_value=nullcontext()) as external_write_mode:
            handler.emit(record)

        external_write_mode.assert_called_once_with(file=output, nolock=True)
        self.assertIn('message', output.getvalue())


class TestLogBuffer(unittest.TestCase):
    def setUp(self):
        self.log = logging.Logger('sd')
        directory = self.enterContext(TemporaryDirectory())
        with (
            patch.multiple(logger, log=self.log, log_file=None, console=Console(file=StringIO()), _log_config={'traceback_panel_patched': True},
                           Padding=Mock(), box=Mock(), pretty_install=Mock(), install_traceback=Mock()),
            patch.multiple(logging, getLogger=Mock(side_effect=logging.Logger), basicConfig=Mock(), addLevelName=Mock()),
            patch.multiple(logging, TRACE=None, trace=None, create=True),
            patch.object(logging.Logger, 'trace', create=True),
        ):
            logger.setup_logging(debug=False, trace=False, filename=os.path.join(directory, 'sdnext.log'))
        for handler in self.log.handlers:
            self.addCleanup(handler.close)

    def buffered_record(self):
        try:
            return json.loads(self.log.buffer[-1])
        except json.JSONDecodeError as error:
            self.fail(f'Invalid buffered JSON: {error}')

    def test_buffered_messages_round_trip(self):
        plain = logging.LogRecord('sd', logging.INFO, 'example.py', 1, 'plain message', (), None, 'example')
        plain.created = 1_700_000_000.125
        plain.msecs = 125.0
        self.log.handle(plain)
        asctime = logging.Formatter().formatTime(plain)
        self.assertEqual(
            self.log.buffer[-1],
            f'{{ "asctime":"{asctime}", "created":1700000000.125000, "facility":"sd", "pid":{plain.process}, "tid":{plain.thread}, '
            '"level":"INFO", "module":"example", "func":"example", "msg":"plain message" }',
        )

        messages = {
            'windows path': r'Saved C:\Models\image.png',
            'tab': 'column\tvalue',
            'quote': 'Loaded "model"',
            'newline': 'first line\nsecond line',
            'literal escapes': r'literal \t and \n',
            'control characters': 'binary\x00\b\f\r',
            'unicode with a tab': 'café \U0001f642\tready',
        }
        for case, message in messages.items():
            with self.subTest(case=case):
                self.log.info(message)
                self.assertEqual(self.buffered_record()['msg'], message)

    def test_buffered_exception_keeps_context(self):
        try:
            raise ValueError('invalid "value"')
        except ValueError:
            self.log.exception('x' * 1025)
        message = self.buffered_record()['msg']
        self.assertTrue(message.startswith('x' * 1024 + '...\n'))
        self.assertIn('ValueError: invalid "value"', message)


if __name__ == '__main__':
    unittest.main()
